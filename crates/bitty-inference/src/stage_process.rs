//! Client side of the `bitty-stage` process: a patched llama.cpp serving one layer range over
//! stdin/stdout. The frame format is documented at the top of `examples/stage-server/stage-server.cpp` in `engine/llama-cpp-stage.patch`.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use thiserror::Error;

const PROTOCOL_VERSION: u32 = 1;
const MAX_PAYLOAD: u32 = 1 << 30;

const OP_DECODE_TOKENS: u32 = 1;
const OP_DECODE_HIDDEN: u32 = 2;
const OP_END: u32 = 3;
const OP_PING: u32 = 4;
const OP_TOKEN_TEXT: u32 = 5;
const OP_TOKENIZE: u32 = 6;
const OP_CHAT_PROMPT: u32 = 7;
const OP_EOG_TOKENS: u32 = 8;
const OP_MARK: u32 = 9;
const OP_ABORT: u32 = 10;
/// Added to a decode op: the final stage answers for every token of the request.
const OP_FLAG_ROWS: u32 = 0x100;
/// Added to a decode op: the request is a guess, which the engine can be told to stop.
const OP_FLAG_GUESS: u32 = 0x200;
/// The payload carries the token ids of its rows, and the final stage answers with the guesses
/// of its MTP head after the logits. Bits 16..23 of the op say how many guesses are wanted.
const OP_FLAG_TOKENS: u32 = 0x400;
/// The status of a guess that was stopped.
const STATUS_STOPPED: u32 = 2;

const KIND_HIDDEN: u32 = 1;
const KIND_LOGITS: u32 = 2;
const KIND_TOP_LOGITS: u32 = 5;
const KIND_TOP_ROWS: u32 = 6;

/// How much of the output of the engine is kept for the report of its death.
const KEPT_OUTPUT_BYTES: usize = 800;

/// The instruction sets the engine is built for, and whether this processor has them. An
/// engine started on a processor without one of them ends at once with an illegal instruction.
fn processor_features() -> String {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let has = |present: bool| if present { "yes" } else { "no" };
        format!(
            "avx={} avx2={} fma={} f16c={}",
            has(std::arch::is_x86_feature_detected!("avx")),
            has(std::arch::is_x86_feature_detected!("avx2")),
            has(std::arch::is_x86_feature_detected!("fma")),
            has(std::arch::is_x86_feature_detected!("f16c")),
        )
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        std::env::consts::ARCH.to_string()
    }
}

#[derive(Debug, Error)]
pub enum StageProcessError {
    #[error("cannot start the stage engine {path}: {source}")]
    Spawn { path: PathBuf, source: io::Error },
    #[error("the stage engine could not be reached: {0}")]
    Io(#[from] io::Error),
    /// The engine went away before it said its weights were loaded. The text says how it
    /// ended, what this processor can do and the last lines the engine wrote.
    #[error("the stage engine exited or closed its pipe: {0}")]
    Died(String),
    #[error("the stage engine sent an invalid handshake")]
    BadHandshake,
    #[error("the stage engine speaks protocol {0}, this build expects {PROTOCOL_VERSION}")]
    Version(u32),
    #[error("stage engine: {0}")]
    Engine(String),
    #[error("the stage engine sent an unexpected reply")]
    BadReply,
    /// A guess was stopped before its answer; callers of the guess calls see `None`.
    #[error("the guess was stopped")]
    Stopped,
}

/// What the engine reported about the model and its range once the weights were loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageInfo {
    pub layer_count: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub start_layer: u32,
    pub end_layer_exclusive: u32,
}

impl StageInfo {
    pub fn is_first(&self) -> bool {
        self.start_layer == 0
    }

    pub fn is_final(&self) -> bool {
        self.end_layer_exclusive == self.layer_count
    }
}

#[derive(Clone, Debug)]
pub struct StageProcessConfig {
    pub engine: PathBuf,
    pub model: PathBuf,
    pub start_layer: u32,
    pub end_layer_exclusive: u32,
    /// 0 lets the engine choose.
    pub threads: u32,
    /// llama.cpp's count: layers from the top of the whole model; 0 keeps everything on the CPU.
    pub gpu_layers: u32,
    /// With `gpu_layers`, keeps the routed experts of a mixture-of-experts model on the CPU
    /// (`--cpu-moe`) except those of the top `k` layers of the range (`--gpu-experts k`): the
    /// rest of a layer is read in full at every token, the experts only a few at a time.
    pub cpu_moe: Option<u32>,
    /// Context length of one session, in tokens.
    pub context: u32,
    /// Sessions the stage keeps state for at the same time.
    pub sessions: u32,
    /// How many logits the final stage answers with, best first; 0 asks for the whole vocabulary.
    pub top_logits: u32,
    /// How many tokens of its last request a session can take back. Each one costs a copy of
    /// the recurrent state of every session.
    pub rollback: u32,
    /// Rounds the residual stream to f16 after every layer (`--round-f16`).
    pub round_f16: bool,
    /// Lets the final stage guess the next tokens with the model's MTP head (`--mtp`), when its
    /// file has one.
    pub mtp: bool,
    /// The last layers without the head (`--no-head`): the hidden state goes on to a head stage.
    pub no_head: bool,
}

/// Output of one decode call.
#[derive(Clone, Debug, PartialEq)]
pub enum StageOutput {
    /// `tokens * hidden_size` values: the residual stream after the last layer of the range.
    Hidden(Vec<f32>),
    /// `vocab_size` logits of the last token; only the final stage returns them.
    Logits(Vec<f32>),
    /// The best logits of the last token in the wire form of
    /// [`crate::sampling::encode_top_logits`]; the final stage returns them when it was started
    /// with a limit.
    TopLogits(Vec<u8>),
    /// The best logits of every token of the request, asked for with `every_row`: for each
    /// token a little-endian u32 count and that many pairs in the form of `TopLogits`.
    TopLogitRows(Vec<u8>),
}

/// One running `bitty-stage` child. Calls block; the process dies with this value.
pub struct StageProcess {
    child: Child,
    wire: Arc<Mutex<Wire>>,
    stdout: ChildStdout,
    info: StageInfo,
    /// The end of what the engine wrote for people, for the error when it dies.
    last_output: Arc<Mutex<Vec<u8>>>,
    /// The token ids of the next decode and the guesses wanted from the MTP head, see
    /// [`StageProcess::with_tokens`].
    next_tokens: Option<(Vec<u32>, u32)>,
    /// The guesses of the MTP head in the answer of the last decode.
    guesses: Vec<(u32, f32)>,
}

/// The way into the engine, shared with the handles that stop a guess.
struct Wire {
    stdin: ChildStdin,
    /// The guess the engine is working on.
    running: Option<u64>,
    /// A guess that was stopped before it reached the engine.
    stopped: Option<u64>,
}

/// Stops a guess of one engine from another thread, while the thread that asked for it waits
/// for the answer.
#[derive(Clone)]
pub struct StageAbort(Arc<Mutex<Wire>>);

impl StageAbort {
    /// Stops the guess with this tag: at once when the engine is working on it, before it
    /// starts when it has not been sent yet. A guess that has already answered is left alone.
    pub fn stop(&self, tag: u64) {
        let mut wire = self.0.lock().unwrap_or_else(|lock| lock.into_inner());
        if wire.running == Some(tag) {
            wire.running = None;
            let mut head = [0u8; 24];
            head[0..4].copy_from_slice(&OP_ABORT.to_le_bytes());
            // an engine that is gone is found by the call that waits for it
            let _ = wire.stdin.write_all(&head).and_then(|_| wire.stdin.flush());
        } else {
            wire.stopped = Some(tag);
        }
    }
}

/// The error for an engine whose pipe closed: how it ended, what the processor has and the
/// last lines it wrote. Waits a moment for the exit status and stops an engine that has none.
fn died(child: &mut Child, last_output: &Mutex<Vec<u8>>, err: &io::Error) -> StageProcessError {
    let mut status = None;
    for _ in 0..20 {
        status = child.try_wait().ok().flatten();
        if status.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let ended = match status {
        Some(status) => status.to_string(),
        None => {
            let _ = child.kill();
            let _ = child.wait();
            format!("still running, stopped ({err})")
        }
    };
    // the thread that keeps the output ends with the pipe: give it the moment it needs
    std::thread::sleep(std::time::Duration::from_millis(100));
    let kept = last_output.lock().unwrap_or_else(|lock| lock.into_inner());
    let output = String::from_utf8_lossy(&kept)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" | ");
    StageProcessError::Died(format!(
        "{ended}; processor: {}; last output: {}",
        processor_features(),
        if output.is_empty() { "none" } else { &output }
    ))
}

/// The MTP head guesses among the first this many tokens of the vocabulary, and the control
/// ones: a smaller share of the output matrix makes each guess cheaper. Token ids of a BPE
/// vocabulary come about in the order of their frequency, so the first ones are the common
/// ones. `BITTY_MTP_VOCAB` changes it, 0 lets the head choose among all.
pub fn mtp_vocab() -> u32 {
    std::env::var("BITTY_MTP_VOCAB")
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_MTP_VOCAB)
}

const DEFAULT_MTP_VOCAB: u32 = 65536;

impl StageProcess {
    /// Starts the engine and waits until its weights are loaded.
    pub fn spawn(config: &StageProcessConfig) -> Result<Self, StageProcessError> {
        let mut command = Command::new(&config.engine);
        command
            .arg("-m")
            .arg(&config.model)
            .arg("--start")
            .arg(config.start_layer.to_string())
            .arg("--end")
            .arg(config.end_layer_exclusive.to_string())
            .arg("--ctx")
            .arg(config.context.to_string())
            .arg("--sessions")
            .arg(config.sessions.to_string());
        if config.gpu_layers > 0 {
            command
                .arg("--gpu-layers")
                .arg(config.gpu_layers.to_string());
        }
        if let Some(gpu_experts) = config.cpu_moe.filter(|_| config.gpu_layers > 0) {
            command.arg("--cpu-moe");
            if gpu_experts > 0 {
                command.arg("--gpu-experts").arg(gpu_experts.to_string());
            }
        }
        if config.threads > 0 {
            command.arg("-t").arg(config.threads.to_string());
        }
        if config.top_logits > 0 {
            command
                .arg("--top-logits")
                .arg(config.top_logits.to_string());
        }
        if config.rollback > 0 {
            command.arg("--rollback").arg(config.rollback.to_string());
        }
        if config.round_f16 {
            command.arg("--round-f16");
        }
        if config.mtp {
            command.arg("--mtp");
            let vocab = mtp_vocab();
            if vocab > 0 {
                command.arg("--mtp-vocab").arg(vocab.to_string());
            }
        }
        if config.no_head {
            command.arg("--no-head");
        }
        Self::start(command, &config.engine)
    }

    /// Starts the engine on the vocabulary alone: no weights are loaded, and only the text calls
    /// (`tokenize`, `token_text`, `chat_prompt`, `eog_tokens`) work.
    pub fn spawn_vocab(engine: &Path, model: &Path) -> Result<Self, StageProcessError> {
        let mut command = Command::new(engine);
        command.arg("-m").arg(model).arg("--vocab-only");
        Self::start(command, engine)
    }

    fn start(mut command: Command, engine: &Path) -> Result<Self, StageProcessError> {
        let show_output = std::env::var_os("BITTY_STAGE_LOG").is_some();
        // An engine that waits for its turn must get out of the way. By default the OpenMP
        // threads of llama.cpp spin for milliseconds after every batch, and on a machine that
        // runs several stages they take the cores from the stage that is working. Sleeping at
        // once (OMP_WAIT_POLICY=passive) is no answer: the threads then also sleep at every
        // barrier inside a batch, which costs about 8 ms per token and stage. A short spin
        // keeps the barriers fast and frees the cores within microseconds.
        if std::env::var_os("OMP_WAIT_POLICY").is_none()
            && std::env::var_os("GOMP_SPINCOUNT").is_none()
        {
            command.env("GOMP_SPINCOUNT", "1000");
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|source| StageProcessError::Spawn {
                path: engine.to_path_buf(),
                source,
            })?;
        let stdin = child.stdin.take().expect("piped stdin");
        let mut stdout = child.stdout.take().expect("piped stdout");

        // The last of what the engine writes is kept: when it dies it is the only account of
        // why. `BITTY_STAGE_LOG` also shows all of it as it comes.
        let last_output = Arc::new(Mutex::new(Vec::<u8>::new()));
        let _reader = child.stderr.take().map(|mut stderr| {
            let last_output = last_output.clone();
            std::thread::spawn(move || {
                let mut chunk = [0u8; 4096];
                // Lines the engine marks with `bitty-stage: ` are for the node's log.
                let mut line = Vec::<u8>::new();
                while let Ok(read) = stderr.read(&mut chunk) {
                    if read == 0 {
                        break;
                    }
                    if show_output {
                        let _ = io::stderr().write_all(&chunk[..read]);
                    }
                    for &byte in &chunk[..read] {
                        if byte != b'\n' {
                            if line.len() < 1024 {
                                line.push(byte);
                            }
                            continue;
                        }
                        if let Some(text) = line.strip_prefix(b"bitty-stage: ") {
                            println!("{}", String::from_utf8_lossy(text).trim_end());
                        }
                        line.clear();
                    }
                    let mut kept = last_output.lock().unwrap_or_else(|lock| lock.into_inner());
                    kept.extend_from_slice(&chunk[..read]);
                    let over = kept.len().saturating_sub(KEPT_OUTPUT_BYTES);
                    kept.drain(..over);
                }
            })
        });

        let mut hello = [0u8; 28];
        if let Err(err) = stdout.read_exact(&mut hello) {
            return Err(died(&mut child, &last_output, &err));
        }
        let word = |index: usize| {
            u32::from_le_bytes(hello[4 + index * 4..8 + index * 4].try_into().unwrap())
        };
        if &hello[..4] != b"BSTG" {
            let _ = child.kill();
            let _ = child.wait();
            return Err(StageProcessError::BadHandshake);
        }
        if word(0) != PROTOCOL_VERSION {
            let _ = child.kill();
            let _ = child.wait();
            return Err(StageProcessError::Version(word(0)));
        }
        let info = StageInfo {
            layer_count: word(1),
            hidden_size: word(2),
            vocab_size: word(3),
            start_layer: word(4),
            end_layer_exclusive: word(5),
        };
        Ok(Self {
            child,
            wire: Arc::new(Mutex::new(Wire {
                stdin,
                running: None,
                stopped: None,
            })),
            stdout,
            info,
            last_output,
            next_tokens: None,
            guesses: Vec::new(),
        })
    }

    pub fn info(&self) -> StageInfo {
        self.info
    }

    /// Runs token ids through the first stage. `position` is where they sit in the session;
    /// 0 opens a new session, and a position before the end of the session takes it back
    /// there first (see `rollback` and [`StageProcess::mark`]). With `every_row` the final
    /// stage answers for every token.
    pub fn decode_tokens(
        &mut self,
        session: u64,
        position: u32,
        tokens: &[u32],
        every_row: bool,
    ) -> Result<StageOutput, StageProcessError> {
        let payload: Vec<u8> = tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        self.decode(
            OP_DECODE_TOKENS | if every_row { OP_FLAG_ROWS } else { 0 },
            session,
            position,
            tokens.len() as u32,
            &payload,
        )
    }

    /// Runs hidden states (`tokens * hidden_size` values) through a later stage.
    pub fn decode_hidden(
        &mut self,
        session: u64,
        position: u32,
        tokens: u32,
        hidden: &[u8],
        every_row: bool,
    ) -> Result<StageOutput, StageProcessError> {
        let op = OP_DECODE_HIDDEN | if every_row { OP_FLAG_ROWS } else { 0 };
        self.decode(op, session, position, tokens, hidden)
    }

    /// Sends the token ids of the rows with the next decode, so a final stage that has an MTP
    /// head keeps it in step, and asks it for up to `want` guesses of the tokens that follow.
    /// Every decode of a final stage should carry its ids, the prompt too, or the head guesses
    /// from less context.
    pub fn with_tokens(&mut self, tokens: Vec<u32>, want: u32) -> &mut Self {
        self.next_tokens = Some((tokens, want.min(255)));
        self
    }

    /// The guesses of the MTP head that came with the last decode, with their probability:
    /// each one follows the most likely token of the last row the head took as right.
    pub fn take_guesses(&mut self) -> Vec<(u32, f32)> {
        std::mem::take(&mut self.guesses)
    }

    /// The op and payload of a decode, with the token ids when [`Self::with_tokens`] asked.
    fn with_ids(&mut self, op: u32, tokens: u32, payload: &[u8]) -> (u32, Vec<u8>, bool) {
        self.guesses.clear();
        match self.next_tokens.take() {
            Some((ids, want)) if ids.len() == tokens as usize => {
                let mut payload = payload.to_vec();
                if op & 0xff == OP_DECODE_HIDDEN {
                    payload.extend(ids.iter().flat_map(|id| id.to_le_bytes()));
                }
                (op | OP_FLAG_TOKENS | (want << 16), payload, true)
            }
            _ => (op, payload.to_vec(), false),
        }
    }

    /// Takes the guesses off the end of a final stage's answer.
    fn split_guesses(
        &mut self,
        (kind, rows, mut bytes): (u32, u32, Vec<u8>),
    ) -> Result<(u32, u32, Vec<u8>), StageProcessError> {
        let main = match kind {
            KIND_TOP_LOGITS => rows as usize * 8,
            KIND_TOP_ROWS => {
                let mut at = 0usize;
                for _ in 0..rows {
                    let count = bytes
                        .get(at..at + 4)
                        .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
                        .ok_or(StageProcessError::BadReply)?;
                    at += 4 + count * 8;
                }
                at
            }
            KIND_LOGITS => rows as usize * self.info.vocab_size as usize * 4,
            _ => return Ok((kind, rows, bytes)),
        };
        let tail = bytes.get(main..).ok_or(StageProcessError::BadReply)?;
        let count = tail
            .get(0..4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
            .ok_or(StageProcessError::BadReply)?;
        if tail.len() != 4 + count * 8 {
            return Err(StageProcessError::BadReply);
        }
        self.guesses = tail[4..]
            .chunks_exact(8)
            .map(|pair| {
                (
                    u32::from_le_bytes(pair[0..4].try_into().unwrap()),
                    f32::from_le_bytes(pair[4..8].try_into().unwrap()),
                )
            })
            .collect();
        bytes.truncate(main);
        Ok((kind, rows, bytes))
    }

    /// The handle that stops the guesses of this engine.
    pub fn abort_handle(&self) -> StageAbort {
        StageAbort(self.wire.clone())
    }

    /// [`StageProcess::decode_tokens`] for tokens that may turn out wrong. The engine keeps a
    /// copy of the session first, so the next request can start at `position` again, and
    /// [`StageAbort::stop`] with the same `tag` ends the work early: the answer is then
    /// `None` and the session is where it was.
    pub fn guess_tokens(
        &mut self,
        session: u64,
        position: u32,
        tokens: &[u32],
        tag: u64,
    ) -> Result<Option<StageOutput>, StageProcessError> {
        let payload: Vec<u8> = tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        self.guess(
            OP_DECODE_TOKENS,
            session,
            position,
            tokens.len() as u32,
            &payload,
            tag,
        )
    }

    /// [`StageProcess::decode_hidden`] for a guess, see [`StageProcess::guess_tokens`].
    pub fn guess_hidden(
        &mut self,
        session: u64,
        position: u32,
        tokens: u32,
        hidden: &[u8],
        tag: u64,
    ) -> Result<Option<StageOutput>, StageProcessError> {
        self.guess(OP_DECODE_HIDDEN, session, position, tokens, hidden, tag)
    }

    fn guess(
        &mut self,
        op: u32,
        session: u64,
        position: u32,
        tokens: u32,
        payload: &[u8],
        tag: u64,
    ) -> Result<Option<StageOutput>, StageProcessError> {
        let (op, payload, with_ids) = self.with_ids(op | OP_FLAG_GUESS, tokens, payload);
        match self.exchange(op, session, position, tokens, &payload, Some(tag)) {
            Ok(reply) => {
                let reply = if with_ids {
                    self.split_guesses(reply)?
                } else {
                    reply
                };
                Self::output(reply, tokens).map(Some)
            }
            Err(StageProcessError::Stopped) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Keeps a copy of the session state at its present position. A later decode may start
    /// from that position again, however many tokens were run in between.
    pub fn mark(&mut self, session: u64) -> Result<(), StageProcessError> {
        self.call(OP_MARK, session, 0, 0, &[]).map(|_| ())
    }

    fn decode(
        &mut self,
        op: u32,
        session: u64,
        position: u32,
        tokens: u32,
        payload: &[u8],
    ) -> Result<StageOutput, StageProcessError> {
        let (op, payload, with_ids) = self.with_ids(op, tokens, payload);
        let reply = self.call(op, session, position, tokens, &payload)?;
        let reply = if with_ids {
            self.split_guesses(reply)?
        } else {
            reply
        };
        Self::output(reply, tokens)
    }

    fn output(
        (kind, rows, bytes): (u32, u32, Vec<u8>),
        tokens: u32,
    ) -> Result<StageOutput, StageProcessError> {
        if kind == KIND_TOP_ROWS {
            return if rows == tokens && crate::sampling::decode_top_logit_rows(&bytes).is_some() {
                Ok(StageOutput::TopLogitRows(bytes))
            } else {
                Err(StageProcessError::BadReply)
            };
        }
        if kind == KIND_TOP_LOGITS {
            return if bytes.len() % 8 == 0 {
                Ok(StageOutput::TopLogits(bytes))
            } else {
                Err(StageProcessError::BadReply)
            };
        }
        let values = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        match kind {
            KIND_HIDDEN => Ok(StageOutput::Hidden(values)),
            KIND_LOGITS => Ok(StageOutput::Logits(values)),
            _ => Err(StageProcessError::BadReply),
        }
    }

    /// Drops the state of a session.
    pub fn end_session(&mut self, session: u64) -> Result<(), StageProcessError> {
        self.call(OP_END, session, 0, 0, &[]).map(|_| ())
    }

    pub fn ping(&mut self) -> Result<(), StageProcessError> {
        self.call(OP_PING, 0, 0, 0, &[]).map(|_| ())
    }

    pub fn token_text(&mut self, tokens: &[u32]) -> Result<Vec<u8>, StageProcessError> {
        let payload: Vec<u8> = tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        self.call(OP_TOKEN_TEXT, 0, 0, 0, &payload)
            .map(|reply| reply.2)
    }

    pub fn tokenize(
        &mut self,
        text: &str,
        add_special: bool,
    ) -> Result<Vec<u32>, StageProcessError> {
        let (_, _, bytes) = self.call(OP_TOKENIZE, 0, 0, add_special as u32, text.as_bytes())?;
        Ok(bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect())
    }

    /// Builds the prompt text for a conversation with the model's chat template, ending with an
    /// open assistant turn. `thinking` lets a reasoning model think before it answers.
    pub fn chat_prompt(
        &mut self,
        messages: &[(&str, &str)],
        thinking: bool,
    ) -> Result<String, StageProcessError> {
        let mut payload = Vec::new();
        for (role, content) in messages {
            for part in [role, content] {
                payload.extend_from_slice(&(part.len() as u32).to_le_bytes());
                payload.extend_from_slice(part.as_bytes());
            }
        }
        let (_, _, bytes) = self.call(OP_CHAT_PROMPT, 0, thinking as u32, 1, &payload)?;
        String::from_utf8(bytes).map_err(|_| StageProcessError::BadReply)
    }

    /// Every token id that ends generation (end of turn, end of text).
    pub fn eog_tokens(&mut self) -> Result<Vec<u32>, StageProcessError> {
        let (_, _, bytes) = self.call(OP_EOG_TOKENS, 0, 0, 0, &[])?;
        Ok(bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect())
    }

    fn call(
        &mut self,
        op: u32,
        session: u64,
        position: u32,
        tokens: u32,
        payload: &[u8],
    ) -> Result<(u32, u32, Vec<u8>), StageProcessError> {
        self.exchange(op, session, position, tokens, payload, None)
    }

    fn exchange(
        &mut self,
        op: u32,
        session: u64,
        position: u32,
        tokens: u32,
        payload: &[u8],
        guess: Option<u64>,
    ) -> Result<(u32, u32, Vec<u8>), StageProcessError> {
        let mut head = [0u8; 24];
        head[0..4].copy_from_slice(&op.to_le_bytes());
        head[4..12].copy_from_slice(&session.to_le_bytes());
        head[12..16].copy_from_slice(&position.to_le_bytes());
        head[16..20].copy_from_slice(&tokens.to_le_bytes());
        head[20..24].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        let mut reply = [0u8; 16];
        let sent = {
            let mut wire = self.wire.lock().unwrap_or_else(|lock| lock.into_inner());
            // only the last guess that was asked for can still be stopped
            let stopped = wire.stopped.take();
            if guess.is_some() && stopped == guess {
                return Err(StageProcessError::Stopped);
            }
            let sent = wire
                .stdin
                .write_all(&head)
                .and_then(|_| wire.stdin.write_all(payload))
                .and_then(|_| wire.stdin.flush());
            wire.running = guess;
            sent
        };
        let answered = sent.and_then(|_| self.stdout.read_exact(&mut reply));
        self.wire
            .lock()
            .unwrap_or_else(|lock| lock.into_inner())
            .running = None;
        if let Err(err) = answered {
            return Err(died(&mut self.child, &self.last_output, &err));
        }
        let word =
            |index: usize| u32::from_le_bytes(reply[index * 4..index * 4 + 4].try_into().unwrap());
        let (status, kind, rows, len) = (word(0), word(1), word(2), word(3));
        if len > MAX_PAYLOAD {
            return Err(StageProcessError::BadReply);
        }
        let mut bytes = vec![0u8; len as usize];
        if let Err(err) = self.stdout.read_exact(&mut bytes) {
            return Err(died(&mut self.child, &self.last_output, &err));
        }
        if status == STATUS_STOPPED && guess.is_some() {
            return Err(StageProcessError::Stopped);
        }
        if status != 0 {
            return Err(StageProcessError::Engine(
                String::from_utf8_lossy(&bytes).into_owned(),
            ));
        }
        Ok((kind, rows, bytes))
    }
}

impl Drop for StageProcess {
    fn drop(&mut self) {
        // closing stdin makes the engine exit on its own; kill covers a stuck one
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Finds the `bitty-stage` binary: `BITTY_STAGE_BIN`, then next to this executable, then `PATH`.
/// A release carries the engine three times, and the one this processor can run is taken:
/// `bitty-stage` needs AVX2, `bitty-stage-avx` only AVX, `bitty-stage-sse` neither. Starting the
/// wrong one ends in an illegal instruction the moment the first layer is computed.
///
/// This is the engine that computes on the processor. The one for graphics cards is found by
/// [`crate::gpu::find_gpu_engine`].
pub fn find_stage_engine() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("BITTY_STAGE_BIN") {
        let path = PathBuf::from(path);
        return path.is_file().then_some(path);
    }
    // the plain name is the fallback of every variant
    find_engine_variant(&[engine_variant(cpu_level()), ""])
}

/// The first of `bitty-stage<variant>` ("bitty-stage<variant>.exe" on Windows) that exists
/// next to this executable or on `PATH`, in the order of `variants`.
pub(crate) fn find_engine_variant(variants: &[&str]) -> Option<PathBuf> {
    let names: Vec<String> = variants
        .iter()
        .map(|variant| format!("bitty-stage{variant}{}", std::env::consts::EXE_SUFFIX))
        .collect();
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        dirs.extend(exe.parent().map(Path::to_path_buf));
    }
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    dirs.iter()
        .flat_map(|dir| names.iter().map(move |name| dir.join(name)))
        .find(|candidate| candidate.is_file())
}

/// What the processor of this machine can run, from the widest instructions down.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuLevel {
    Avx2,
    Avx,
    Sse,
}

pub fn cpu_level() -> CpuLevel {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("bmi2")
        {
            CpuLevel::Avx2
        } else if is_x86_feature_detected!("avx") {
            CpuLevel::Avx
        } else {
            CpuLevel::Sse
        }
    }
    // other processors have one build of the engine
    #[cfg(not(target_arch = "x86_64"))]
    {
        CpuLevel::Avx2
    }
}

fn engine_variant(level: CpuLevel) -> &'static str {
    match level {
        CpuLevel::Avx2 => "",
        CpuLevel::Avx => "-avx",
        CpuLevel::Sse => "-sse",
    }
}
