//! Takes the log reports of bitty nodes that cannot reach their leader, so that a node lost
//! to the cluster can still say what happens to it. It sits behind a web server (plain HTTP on
//! localhost) and keeps only reports signed by an endpoint id of its allowlist: the same ids
//! as the `[access] allowlist` of the cluster relay, read from that file.
//!
//! A report is `POST /bitty-report` with the log as body and three headers:
//! `x-bitty-node` (endpoint id, hex), `x-bitty-time` (unix seconds) and `x-bitty-signature`
//! (hex), the signature by the node's key of `bitty-report\n{time}\n` followed by the body.
//!
//! Usage: bitty-report-server LISTEN_ADDR ALLOWLIST_FILE REPORTS_DIR

use iroh_base::{PublicKey, Signature};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_BODY: usize = 256 * 1024;
const KEEP_PER_NODE: usize = 20;
const MAX_SKEW_SECS: u64 = 600;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: bitty-report-server LISTEN_ADDR ALLOWLIST_FILE REPORTS_DIR");
        std::process::exit(2);
    }
    let listener = TcpListener::bind(&args[1]).expect("cannot listen");
    let allowlist = PathBuf::from(&args[2]);
    let reports = PathBuf::from(&args[3]);
    eprintln!("taking reports on {}", args[1]);
    for stream in listener.incoming().flatten() {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(20)));
        let (status, text) = match handle(&stream, &allowlist, &reports) {
            Ok(saved) => ("200 OK", saved),
            Err((status, why)) => {
                eprintln!("refused: {why}");
                (status, why)
            }
        };
        let mut stream = stream;
        let _ = write!(
            stream,
            "HTTP/1.1 {status}\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}\n",
            text.len() + 1
        );
    }
}

type Refusal = (&'static str, String);

fn handle(stream: &TcpStream, allowlist: &Path, reports: &Path) -> Result<String, Refusal> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|err| ("400 Bad Request", err.to_string()))?;
    if !line.starts_with("POST ") {
        return Err(("405 Method Not Allowed", "only POST".into()));
    }
    let (mut node, mut time, mut signature, mut length) = (None, None, None, None);
    loop {
        line.clear();
        reader
            .read_line(&mut line)
            .map_err(|err| ("400 Bad Request", err.to_string()))?;
        let header = line.trim_end();
        if header.is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':') {
            let value = value.trim().to_string();
            match name.trim().to_ascii_lowercase().as_str() {
                "x-bitty-node" => node = Some(value),
                "x-bitty-time" => time = Some(value),
                "x-bitty-signature" => signature = Some(value),
                "content-length" => length = value.parse::<usize>().ok(),
                _ => {}
            }
        }
    }
    let length = length.ok_or(("411 Length Required", "no length".into()))?;
    if length > MAX_BODY {
        return Err(("413 Payload Too Large", format!("{length} bytes")));
    }
    let mut body = vec![0; length];
    reader
        .read_exact(&mut body)
        .map_err(|err| ("400 Bad Request", err.to_string()))?;

    let node = node.ok_or(("401 Unauthorized", "no node".into()))?;
    let key: PublicKey = node
        .parse()
        .map_err(|_| ("401 Unauthorized", "bad node id".into()))?;
    let allowed = std::fs::read_to_string(allowlist).unwrap_or_default();
    if !allowed.contains(&format!("\"{}\"", key)) {
        return Err(("403 Forbidden", format!("{} is not in the allowlist", short(&key))));
    }
    let time: u64 = time
        .and_then(|time| time.parse().ok())
        .ok_or(("401 Unauthorized", "no time".into()))?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|now| now.as_secs())
        .unwrap_or(0);
    if now.abs_diff(time) > MAX_SKEW_SECS {
        return Err(("401 Unauthorized", format!("time {time} is off by more than {MAX_SKEW_SECS}s")));
    }
    let signature = signature
        .and_then(|hex| decode_hex(&hex))
        .and_then(|bytes| <[u8; 64]>::try_from(bytes).ok())
        .ok_or(("401 Unauthorized", "bad signature".into()))?;
    let mut message = format!("bitty-report\n{time}\n").into_bytes();
    message.extend_from_slice(&body);
    key.verify(&message, &Signature::from_bytes(&signature))
        .map_err(|_| ("401 Unauthorized", format!("signature of {} does not match", short(&key))))?;

    let dir = reports.join(short(&key));
    std::fs::create_dir_all(&dir).map_err(|err| ("500 Internal Server Error", err.to_string()))?;
    let path = dir.join(format!("{time}.log"));
    std::fs::write(&path, &body).map_err(|err| ("500 Internal Server Error", err.to_string()))?;
    prune(&dir);
    eprintln!("report of {} kept: {} bytes", short(&key), body.len());
    Ok(format!("kept {}", path.display()))
}

fn short(key: &PublicKey) -> String {
    key.to_string()[..10].to_string()
}

fn prune(dir: &Path) {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| entries.flatten().map(|entry| entry.path()).collect())
        .unwrap_or_default();
    files.sort();
    let excess = files.len().saturating_sub(KEEP_PER_NODE);
    for path in files.into_iter().take(excess) {
        let _ = std::fs::remove_file(path);
    }
}

fn decode_hex(text: &str) -> Option<Vec<u8>> {
    if text.len() % 2 != 0 {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(text.get(i..i + 2)?, 16).ok())
        .collect()
}
