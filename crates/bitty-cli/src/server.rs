//! `bitty serve`: an HTTP API in the style of OpenAI (`/v1/...`) and Ollama (`/api/...`) whose
//! answers come from the cluster, through the leader. Each connection is served on its own
//! task, so several requests run at once; the ring already works on two of them together.

use crate::logger;
use crate::model_store::{installed_models, resolve_model};
use crate::settings::BittySettings;
use crate::ApiBackend;
use bitty_protocol::pb::{ChatMessage, GenerateRequest, TokenOutput};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};

/// The largest request body the server reads.
const MAX_BODY: usize = 4 * 1024 * 1024;
/// The largest block of headers the server reads.
const MAX_HEAD: usize = 64 * 1024;
/// The temperature of a request that names none, as in OpenAI's API.
const DEFAULT_TEMPERATURE: f32 = 0.7;

struct Server {
    settings: BittySettings,
    backend: Result<ApiBackend, String>,
    key: Option<String>,
}

pub async fn serve(
    settings: BittySettings,
    backend: Result<ApiBackend, String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let key = std::env::var("BITTY_API_KEY")
        .ok()
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty());
    if key.is_none() && !is_loopback(&settings.api_host) {
        return Err(format!(
            "bitty serve on {} is reachable from other machines: set BITTY_API_KEY, or listen on 127.0.0.1",
            settings.api_host
        )
        .into());
    }
    let listener = TcpListener::bind(&settings.api_host).await?;
    logger::log(
        &settings.data_dir,
        format!("api server listening on {}", settings.api_host),
    )?;
    println!("bitty serve listening on http://{}", settings.api_host);
    println!("OpenAI base URL: http://{}/v1", settings.api_host);
    let server = Arc::new(Server {
        settings,
        backend,
        key,
    });
    loop {
        let (stream, _) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(err) => {
                let _ = logger::log(
                    &server.settings.data_dir,
                    format!("api connection failed: {err}"),
                );
                continue;
            }
        };
        let server = server.clone();
        tokio::spawn(async move {
            if let Err(err) = handle(stream, &server).await {
                let _ = logger::log(&server.settings.data_dir, format!("api request: {err}"));
            }
        });
    }
}

fn is_loopback(host: &str) -> bool {
    let name = host.rsplit_once(':').map_or(host, |(name, _)| name);
    let name = name.trim_start_matches('[').trim_end_matches(']');
    name == "localhost"
        || name
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// One HTTP request as the server needs it.
struct Request {
    method: String,
    path: String,
    authorization: Option<String>,
    body: Vec<u8>,
}

async fn read_request(stream: &mut TcpStream) -> Result<Option<Request>, String> {
    let mut data = Vec::new();
    let mut chunk = [0_u8; 16 * 1024];
    let head_end = loop {
        if let Some(at) = data.windows(4).position(|window| window == b"\r\n\r\n") {
            break at;
        }
        if data.len() > MAX_HEAD {
            return Err("headers too large".into());
        }
        let read = stream
            .read(&mut chunk)
            .await
            .map_err(|err| err.to_string())?;
        if read == 0 {
            return Ok(None);
        }
        data.extend_from_slice(&chunk[..read]);
    };
    let head = String::from_utf8_lossy(&data[..head_end]).to_string();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or_default().split_whitespace();
    let method = first.next().unwrap_or_default().to_string();
    let target = first.next().unwrap_or_default();
    let path = target.split('?').next().unwrap_or_default().to_string();
    let mut length = 0_usize;
    let mut authorization = None;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        match name.trim().to_ascii_lowercase().as_str() {
            "content-length" => length = value.parse().map_err(|_| "bad content-length")?,
            "authorization" => authorization = Some(value.to_string()),
            _ => {}
        }
    }
    if length > MAX_BODY {
        return Err("body too large".into());
    }
    let mut body = data[head_end + 4..].to_vec();
    while body.len() < length {
        let read = stream
            .read(&mut chunk)
            .await
            .map_err(|err| err.to_string())?;
        if read == 0 {
            return Err("the body ended early".into());
        }
        body.extend_from_slice(&chunk[..read]);
    }
    body.truncate(length);
    Ok(Some(Request {
        method,
        path,
        authorization,
        body,
    }))
}

async fn handle(mut stream: TcpStream, server: &Arc<Server>) -> Result<(), String> {
    let request = match read_request(&mut stream).await {
        Ok(Some(request)) => request,
        Ok(None) => return Ok(()),
        Err(err) => {
            let _ = write_error(&mut stream, 400, "invalid_request_error", &err).await;
            return Err(err);
        }
    };
    if request.method == "OPTIONS" {
        return write_response(&mut stream, 204, "text/plain", b"").await;
    }
    if let Some(key) = &server.key {
        let given = request
            .authorization
            .as_deref()
            .and_then(|value| value.strip_prefix("Bearer "))
            .map(str::trim);
        if given != Some(key.as_str()) {
            return write_error(
                &mut stream,
                401,
                "invalid_api_key",
                "a valid API key is needed",
            )
            .await;
        }
    }
    let body: Value = if request.body.is_empty() {
        Value::Null
    } else {
        match serde_json::from_slice(&request.body) {
            Ok(body) => body,
            Err(err) => {
                return write_error(
                    &mut stream,
                    400,
                    "invalid_request_error",
                    &format!("the body is not JSON: {err}"),
                )
                .await
            }
        }
    };
    let route = (request.method.as_str(), request.path.trim_end_matches('/'));
    match route {
        ("GET", "/v1/models") => {
            let body = openai_models(&server.settings).to_string();
            write_response(&mut stream, 200, "application/json", body.as_bytes()).await
        }
        ("GET", "/api/tags") => {
            let body = ollama_tags(&server.settings).to_string();
            write_response(&mut stream, 200, "application/json", body.as_bytes()).await
        }
        ("GET", "/api/version") => {
            let body = json!({"version": env!("CARGO_PKG_VERSION")}).to_string();
            write_response(&mut stream, 200, "application/json", body.as_bytes()).await
        }
        ("GET", "") => write_response(&mut stream, 200, "text/plain", b"bitty is running").await,
        ("POST", "/api/show") => {
            let body = show_response(&server.settings, &body).to_string();
            write_response(&mut stream, 200, "application/json", body.as_bytes()).await
        }
        ("POST", path) => match Answer::from_body(path, &body, &server.settings) {
            Some(Ok(_)) if server.backend.is_err() => {
                let err = server.backend.as_ref().err().cloned().unwrap_or_default();
                let message = format!("this machine is in no cluster yet: {err}");
                write_error(&mut stream, 503, "server_error", &message).await
            }
            Some(Ok(answer)) => answer.run(&mut stream, server).await,
            Some(Err(err)) => write_error(&mut stream, 400, "invalid_request_error", &err).await,
            None => write_error(&mut stream, 404, "not_found", "unknown endpoint").await,
        },
        _ => write_error(&mut stream, 404, "not_found", "unknown endpoint").await,
    }
}

/// Which API the answer is written for.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Style {
    OpenAiChat,
    OpenAiCompletion,
    OllamaChat,
    OllamaGenerate,
}

/// A request for text, read from the body of any of the four answer endpoints.
#[derive(Debug)]
struct Answer {
    style: Style,
    model: String,
    request: GenerateRequest,
    stream: bool,
    stop: Vec<String>,
    max_tokens: u32,
}

impl Answer {
    fn from_body(
        path: &str,
        body: &Value,
        settings: &BittySettings,
    ) -> Option<Result<Self, String>> {
        let style = match path {
            "/v1/chat/completions" => Style::OpenAiChat,
            "/v1/completions" => Style::OpenAiCompletion,
            "/api/chat" => Style::OllamaChat,
            "/api/generate" => Style::OllamaGenerate,
            _ => return None,
        };
        Some(Self::read(style, body, settings))
    }

    fn read(style: Style, body: &Value, settings: &BittySettings) -> Result<Self, String> {
        let ollama = matches!(style, Style::OllamaChat | Style::OllamaGenerate);
        // Ollama keeps the sampling settings under "options".
        let options = if ollama { &body["options"] } else { body };
        let number = |names: &[&str]| {
            names
                .iter()
                .find_map(|name| options[*name].as_f64().or_else(|| body[*name].as_f64()))
        };
        let model = body["model"]
            .as_str()
            .filter(|model| !model.is_empty())
            .unwrap_or(&settings.default_model)
            .to_string();
        let max_tokens = number(&["max_completion_tokens", "max_tokens", "num_predict"])
            .filter(|count| *count > 0.0)
            .map_or(0, |count| count.min(u32::MAX as f64) as u32);
        let stop = match &options["stop"] {
            Value::String(stop) => vec![stop.clone()],
            Value::Array(stops) => stops
                .iter()
                .filter_map(|stop| stop.as_str().map(str::to_string))
                .collect(),
            _ => Vec::new(),
        }
        .into_iter()
        .filter(|stop| !stop.is_empty())
        .collect();
        let mut request = GenerateRequest {
            request_id: crate::request_id(),
            max_new_tokens: max_tokens,
            temperature: number(&["temperature"]).map_or(DEFAULT_TEMPERATURE, |t| t as f32),
            top_k: number(&["top_k"]).map_or(0, |k| k.max(0.0) as u32),
            top_p: number(&["top_p"]).map_or(0.0, |p| p as f32),
            seed: number(&["seed"]).map_or(0, |seed| seed.max(0.0) as u64),
            thinking: body["think"].as_bool().unwrap_or(false),
            ..Default::default()
        };
        match style {
            Style::OpenAiChat | Style::OllamaChat => {
                let messages = body["messages"]
                    .as_array()
                    .ok_or("\"messages\" must be a list")?;
                request.messages = messages
                    .iter()
                    .map(|message| ChatMessage {
                        role: message["role"].as_str().unwrap_or("user").to_string(),
                        content: message_text(&message["content"]),
                    })
                    .collect();
                if request.messages.is_empty() {
                    return Err("\"messages\" is empty".into());
                }
            }
            Style::OpenAiCompletion => {
                request.prompt = match &body["prompt"] {
                    Value::String(prompt) => prompt.clone(),
                    Value::Array(parts) => parts
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(""),
                    _ => return Err("\"prompt\" must be text".into()),
                };
                request.raw = true;
            }
            Style::OllamaGenerate => {
                request.prompt = body["prompt"]
                    .as_str()
                    .ok_or("\"prompt\" must be text")?
                    .to_string();
                request.raw = body["raw"].as_bool().unwrap_or(false);
                if let Some(system) = body["system"].as_str().filter(|_| !request.raw) {
                    request.messages = vec![
                        ChatMessage {
                            role: "system".into(),
                            content: system.into(),
                        },
                        ChatMessage {
                            role: "user".into(),
                            content: std::mem::take(&mut request.prompt),
                        },
                    ];
                }
            }
        }
        // OpenAI streams only when asked; Ollama streams unless asked not to.
        let stream = body["stream"].as_bool().unwrap_or(ollama);
        Ok(Self {
            style,
            model,
            request,
            stream,
            stop,
            max_tokens,
        })
    }

    async fn run(self, stream: &mut TcpStream, server: &Arc<Server>) -> Result<(), String> {
        let (sender, mut tokens) = mpsc::unbounded_channel::<TokenOutput>();
        let (done_sender, mut done) = oneshot::channel::<Result<(), String>>();
        let request = self.request.clone();
        let server = server.clone();
        // The answer comes on its own task, so a client that goes away or a stop sequence
        // can end it: aborting the task drops the stream to the leader.
        let task = tokio::spawn(async move {
            let result = match &server.backend {
                Ok(backend) => {
                    backend
                        .generate(request, move |token| {
                            let _ = sender.send(token);
                        })
                        .await
                }
                Err(err) => Err(err.clone()),
            };
            let _ = done_sender.send(result);
        });
        let result = self.relay(stream, &mut tokens, &mut done).await;
        task.abort();
        let _ = task.await;
        result
    }

    async fn relay(
        &self,
        stream: &mut TcpStream,
        tokens: &mut mpsc::UnboundedReceiver<TokenOutput>,
        done: &mut oneshot::Receiver<Result<(), String>>,
    ) -> Result<(), String> {
        let id = format!(
            "{}-{}",
            if self.style == Style::OpenAiChat {
                "chatcmpl"
            } else {
                "cmpl"
            },
            self.request.request_id
        );
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |time| time.as_secs());
        let mut text = Text::new(&self.stop);
        let mut count = 0_u32;
        let mut started = false;
        let mut failure = None;
        let mut ended = false;
        loop {
            let token = if ended {
                tokens.recv().await
            } else {
                tokio::select! {
                    token = tokens.recv() => token,
                    result = &mut *done => {
                        ended = true;
                        if let Ok(Err(err)) = result {
                            failure = Some(err);
                        }
                        // What came before the end is still in the channel.
                        tokens.close();
                        continue;
                    }
                }
            };
            let Some(token) = token else { break };
            if !(token.finished && token.text.is_empty()) {
                count += 1;
            }
            let piece = text.push(&token.text);
            if self.stream && !piece.is_empty() {
                if !started {
                    started = true;
                    self.start_stream(stream).await?;
                }
                let chunk = self.chunk(&id, created, &piece, None);
                self.send_chunk(stream, &chunk).await?;
            }
            if text.stopped || token.finished {
                break;
            }
        }
        if let Some(err) = failure.filter(|_| count == 0) {
            if started {
                return Ok(());
            }
            let message = format!("the cluster could not answer: {err}");
            return write_error(stream, 503, "server_error", &message).await;
        }
        let rest = text.finish();
        let reason = if text.stopped || self.max_tokens == 0 || count < self.max_tokens {
            "stop"
        } else {
            "length"
        };
        let usage = json!({
            "prompt_tokens": 0,
            "completion_tokens": count,
            "total_tokens": count,
        });
        if self.stream {
            if !started {
                self.start_stream(stream).await?;
            }
            if !rest.is_empty() {
                let chunk = self.chunk(&id, created, &rest, None);
                self.send_chunk(stream, &chunk).await?;
            }
            let last = self.chunk(&id, created, "", Some((reason, &usage)));
            self.send_chunk(stream, &last).await?;
            if !self.ollama() {
                stream
                    .write_all(b"data: [DONE]\n\n")
                    .await
                    .map_err(|err| err.to_string())?;
            }
            return stream.flush().await.map_err(|err| err.to_string());
        }
        let body = self
            .whole(&id, created, &text.all, reason, &usage)
            .to_string();
        write_response(stream, 200, "application/json", body.as_bytes()).await
    }

    fn ollama(&self) -> bool {
        matches!(self.style, Style::OllamaChat | Style::OllamaGenerate)
    }

    async fn start_stream(&self, stream: &mut TcpStream) -> Result<(), String> {
        let kind = if self.ollama() {
            "application/x-ndjson"
        } else {
            "text/event-stream"
        };
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: {kind}\r\ncache-control: no-cache\r\naccess-control-allow-origin: *\r\nconnection: close\r\n\r\n"
        );
        stream
            .write_all(head.as_bytes())
            .await
            .map_err(|err| err.to_string())
    }

    async fn send_chunk(&self, stream: &mut TcpStream, chunk: &Value) -> Result<(), String> {
        let line = if self.ollama() {
            format!("{chunk}\n")
        } else {
            format!("data: {chunk}\n\n")
        };
        stream
            .write_all(line.as_bytes())
            .await
            .map_err(|err| err.to_string())?;
        stream.flush().await.map_err(|err| err.to_string())
    }

    /// One piece of a streamed answer; `end` closes it with the reason and the token counts.
    fn chunk(&self, id: &str, created: u64, piece: &str, end: Option<(&str, &Value)>) -> Value {
        let reason = end.map(|(reason, _)| reason);
        let mut chunk = match self.style {
            Style::OpenAiChat => json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model,
                "choices": [{
                    "index": 0,
                    "delta": if end.is_some() { json!({}) } else { json!({"role": "assistant", "content": piece}) },
                    "finish_reason": reason,
                }],
            }),
            Style::OpenAiCompletion => json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": self.model,
                "choices": [{"index": 0, "text": piece, "finish_reason": reason}],
            }),
            Style::OllamaChat => json!({
                "model": self.model,
                "created_at": rfc3339_now(),
                "message": {"role": "assistant", "content": piece},
                "done": end.is_some(),
            }),
            Style::OllamaGenerate => json!({
                "model": self.model,
                "created_at": rfc3339_now(),
                "response": piece,
                "done": end.is_some(),
            }),
        };
        if let Some((reason, usage)) = end {
            if self.ollama() {
                chunk["done_reason"] = json!(reason);
                chunk["eval_count"] = usage["completion_tokens"].clone();
            } else {
                chunk["usage"] = usage.clone();
            }
        }
        chunk
    }

    /// The whole answer in one body, for a request that does not stream.
    fn whole(&self, id: &str, created: u64, text: &str, reason: &str, usage: &Value) -> Value {
        match self.style {
            Style::OpenAiChat => json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": self.model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": reason,
                }],
                "usage": usage,
            }),
            Style::OpenAiCompletion => json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": self.model,
                "choices": [{"index": 0, "text": text, "finish_reason": reason}],
                "usage": usage,
            }),
            Style::OllamaChat | Style::OllamaGenerate => {
                self.chunk(id, created, text, Some((reason, usage)))
            }
        }
    }
}

/// The text of an answer as it grows, cut at the first stop sequence. Text that could still
/// turn into a stop sequence is held back until the next piece shows it does not.
struct Text {
    stops: Vec<String>,
    all: String,
    sent: usize,
    stopped: bool,
}

impl Text {
    fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.to_vec(),
            all: String::new(),
            sent: 0,
            stopped: false,
        }
    }

    /// Adds a piece and returns the text that can be shown now.
    fn push(&mut self, piece: &str) -> String {
        if self.stopped {
            return String::new();
        }
        self.all.push_str(piece);
        if let Some(at) = self
            .stops
            .iter()
            .filter_map(|stop| self.all.find(stop.as_str()))
            .min()
        {
            self.all.truncate(at);
            self.stopped = true;
            return self.take(self.all.len());
        }
        let hold = self
            .stops
            .iter()
            .filter_map(|stop| {
                (1..stop.len())
                    .filter(|end| stop.is_char_boundary(*end))
                    .filter(|end| self.all.ends_with(&stop[..*end]))
                    .max()
            })
            .max()
            .unwrap_or(0);
        self.take(self.all.len() - hold)
    }

    /// What was held back, once the answer is over.
    fn finish(&mut self) -> String {
        self.take(self.all.len())
    }

    fn take(&mut self, until: usize) -> String {
        if until <= self.sent {
            return String::new();
        }
        let piece = self.all[self.sent..until].to_string();
        self.sent = until;
        piece
    }
}

/// The text of a message: a plain string, or the text parts of a list of parts.
fn message_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn rfc3339_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| time.as_secs()) as i64;
    let days = secs.div_euclid(86_400);
    let rest = secs.rem_euclid(86_400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// The model names the server answers with: the cluster's model first, then the ones
/// installed on this machine.
fn model_names(settings: &BittySettings) -> Vec<String> {
    let mut names = vec![settings.default_model.clone()];
    for model in installed_models(settings) {
        if !names.contains(&model.id()) {
            names.push(model.id());
        }
    }
    names
}

fn openai_models(settings: &BittySettings) -> Value {
    let data = model_names(settings)
        .into_iter()
        .map(|id| json!({"id": id, "object": "model", "created": 0, "owned_by": "bitty"}))
        .collect::<Vec<_>>();
    json!({"object": "list", "data": data})
}

fn ollama_tags(settings: &BittySettings) -> Value {
    let models = model_names(settings)
        .into_iter()
        .map(|name| json!({"name": name, "model": name, "size": 0, "details": {"format": "gguf"}}))
        .collect::<Vec<_>>();
    json!({"models": models})
}

fn show_response(settings: &BittySettings, body: &Value) -> Value {
    let name = body["model"]
        .as_str()
        .or(body["name"].as_str())
        .unwrap_or(&settings.default_model)
        .to_string();
    match resolve_model(settings, &name) {
        Some(model) => json!({
            "model": model.id(),
            "details": {
                "format": "gguf",
                "quantization_level": model.quantization,
            },
            "parameters": {
                "temperature": model.temperature,
                "num_predict": model.num_predict,
                "num_ctx": model.num_ctx
            }
        }),
        None => json!({"model": name, "details": {"format": "gguf"}}),
    }
}

async fn write_response(
    stream: &mut TcpStream,
    status: u16,
    kind: &str,
    body: &[u8],
) -> Result<(), String> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        _ => "Service Unavailable",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: {kind}\r\ncontent-length: {}\r\naccess-control-allow-origin: *\r\naccess-control-allow-headers: authorization, content-type\r\naccess-control-allow-methods: GET, POST, OPTIONS\r\nconnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(head.as_bytes())
        .await
        .map_err(|err| err.to_string())?;
    stream
        .write_all(body)
        .await
        .map_err(|err| err.to_string())?;
    stream.flush().await.map_err(|err| err.to_string())
}

/// An error in OpenAI's shape, which Ollama clients also read.
async fn write_error(
    stream: &mut TcpStream,
    status: u16,
    kind: &str,
    message: &str,
) -> Result<(), String> {
    let body = json!({"error": {"message": message, "type": kind, "code": status}}).to_string();
    write_response(stream, status, "application/json", body.as_bytes()).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_store::{write_manifest, ModelSpec};

    fn settings() -> (BittySettings, std::path::PathBuf) {
        let temp = std::env::temp_dir().join(format!(
            "bitty-server-test-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        (BittySettings::defaults(temp.clone()), temp)
    }

    #[test]
    fn v1_models_lists_the_cluster_model_and_installed_ones() {
        let (settings, temp) = settings();
        let spec = ModelSpec {
            name: "demo".into(),
            tag: "latest".into(),
            filename: "demo.gguf".into(),
            backend: "llama-cpp".into(),
            quantization: "q4_k_m".into(),
            ..Default::default()
        };
        write_manifest(&settings, &spec, &temp.join("demo.gguf")).unwrap();
        let response = openai_models(&settings).to_string();
        assert!(response.contains(&format!("\"id\":\"{}\"", settings.default_model)));
        assert!(response.contains("\"id\":\"demo\""));
        let _ = std::fs::remove_dir_all(temp);
    }

    #[test]
    fn a_chat_request_keeps_every_message_and_its_settings() {
        let (settings, _) = settings();
        let body = json!({
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            ],
            "max_tokens": 50,
            "temperature": 0,
            "seed": 7,
            "stop": ["\n\n"],
        });
        let answer = Answer::from_body("/v1/chat/completions", &body, &settings)
            .unwrap()
            .unwrap();
        assert_eq!(answer.request.messages.len(), 2);
        assert_eq!(answer.request.messages[1].content, "Hi");
        assert_eq!(answer.request.max_new_tokens, 50);
        assert_eq!(answer.request.temperature, 0.0);
        assert_eq!(answer.request.seed, 7);
        assert_eq!(answer.stop, vec!["\n\n".to_string()]);
        assert!(!answer.stream);
    }

    #[test]
    fn without_a_limit_the_whole_answer_is_asked_for() {
        let (settings, _) = settings();
        let body = json!({"messages": [{"role": "user", "content": "Hi"}]});
        let answer = Answer::from_body("/v1/chat/completions", &body, &settings)
            .unwrap()
            .unwrap();
        assert_eq!(answer.request.max_new_tokens, 0);
        assert_eq!(answer.request.temperature, DEFAULT_TEMPERATURE);
        assert_eq!(answer.model, settings.default_model);
    }

    #[test]
    fn ollama_streams_unless_told_not_to_and_reads_its_options() {
        let (settings, _) = settings();
        let body = json!({"prompt": "Hi", "options": {"num_predict": 9, "temperature": 0.2}});
        let answer = Answer::from_body("/api/generate", &body, &settings)
            .unwrap()
            .unwrap();
        assert!(answer.stream);
        assert_eq!(answer.request.max_new_tokens, 9);
        assert!((answer.request.temperature - 0.2).abs() < 1e-6);
        assert_eq!(answer.request.prompt, "Hi");
    }

    #[test]
    fn a_stop_sequence_cuts_the_text_even_across_pieces() {
        let stops = vec!["STOP".to_string()];
        let mut text = Text::new(&stops);
        assert_eq!(text.push("hello ST"), "hello ");
        assert_eq!(text.push("OP and more"), "");
        assert!(text.stopped);
        assert_eq!(text.all, "hello ");
        let mut text = Text::new(&stops);
        assert_eq!(text.push("a S"), "a ");
        assert_eq!(text.push("ky"), "Sky");
        assert_eq!(text.finish(), "");
    }

    #[test]
    fn only_loopback_hosts_count_as_local() {
        assert!(is_loopback("127.0.0.1:11435"));
        assert!(is_loopback("localhost:11435"));
        assert!(is_loopback("[::1]:11435"));
        assert!(!is_loopback("0.0.0.0:11435"));
    }

    #[test]
    fn the_date_is_written_as_rfc3339() {
        let now = rfc3339_now();
        assert_eq!(now.len(), 20);
        assert!(now.ends_with('Z'));
    }
}
