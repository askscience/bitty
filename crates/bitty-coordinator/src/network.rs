use crate::security::{request_rate_limiter, AuthMode, SharedRateLimiter};
use crate::worker_client::{connect_worker, WorkerRpcClient};
use crate::{Halda, Registry, SchedulerConfig};
use bitty_inference::{
    guess_cache_mode, history_file_name, DraftModel, GuessCacheMode, GuessHistory, GuessTuning,
    RequestGuesses, Sampler, SamplingOptions, StageOptions, TextCodec, TextLookup, TextStream,
    DEFAULT_TOP_K, DEFAULT_TOP_P,
};
#[cfg(test)]
use bitty_inference::{LayerExecutor, LowBitReferenceExecutor};
use bitty_observability::record_halda_run;
use bitty_protocol::endpoint::validate_worker_endpoint_for_dial;
use bitty_protocol::pb::coordinator_service_server::{
    CoordinatorService, CoordinatorServiceServer,
};
use bitty_protocol::pb::{
    ActivationTensor as ProtoActivationTensor, ChainStep, ClusterStatusRequest,
    ClusterStatusResponse, GenerateRequest as ProtoGenerateRequest, HeartbeatRequest,
    HeartbeatResponse, LoadShardRequest, NodeState, RegisterWorkerRequest, RegisterWorkerResponse,
    ShardManifest as ProtoShardManifest, TokenOutput as ProtoTokenOutput,
};
use bitty_protocol::security::BITTY_TOKEN_HEADER;
use bitty_protocol::validation::MAX_ACTIVATION_PAYLOAD_BYTES;
use bitty_protocol::Quantization;
use bitty_protocol::{
    ActivationDType, ActivationTensor, HardwareProfile, Heartbeat, LayerMetadata, NodeId,
    ShardManifestMessage,
};
use futures::stream;
use iroh::Endpoint;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio::sync::Mutex;
use tokio::time::interval;
use tonic::transport::Server;
use tonic::{Request, Response, Status};

#[derive(Clone, Debug)]
pub struct NetworkCoordinator {
    registry: Arc<Mutex<Registry>>,
    layers: Arc<Vec<LayerMetadata>>,
    topology_epoch: Arc<Mutex<String>>,
    auth_mode: AuthMode,
    rate_limiter: SharedRateLimiter,
    model_path: Option<PathBuf>,
    iroh_endpoint: Option<Endpoint>,
    cluster_token: Option<String>,
    shard_cache: Arc<Mutex<HashMap<String, ShardManifestMessage>>>,
    text_codec: Arc<Mutex<Option<Arc<TextCodec>>>>,
    /// Held while shards are being loaded, so a request waits for a running preparation
    /// instead of asking the same workers twice.
    prepare_lock: Arc<Mutex<()>>,
    /// The topology in which the workers could not pass a token to each other. While it
    /// lasts, every worker answers the coordinator instead.
    chain_broken: Arc<Mutex<Option<String>>>,
    /// The time a pass takes on each route, for the plan of this epoch.
    route_times: Arc<std::sync::Mutex<RouteTimes>>,
    /// The small model that guesses tokens for the workers to check, opened on first use.
    draft_path: Option<PathBuf>,
    draft: Arc<Mutex<DraftSlot>>,
    /// The head of the model when the leader finishes the tokens, opened on first use.
    head: Arc<std::sync::Mutex<Option<bitty_inference::HeadModel>>>,
    /// The bytes of the head in the leader's model file, `None` when the file has no head:
    /// looked at once.
    head_file: Arc<std::sync::OnceLock<Option<u64>>>,
    /// The round trip of the link to each worker as the requests found it: what the tokens
    /// cross. The time a worker measures to register can be far off (a machine next door
    /// read 135 ms, its link 3 ms), and the plan keeps near machines together on this.
    link_rtts: Arc<std::sync::Mutex<HashMap<NodeId, f64>>>,
    /// The conversations whose state the workers keep, by the name the client gave them.
    conversations: Arc<std::sync::Mutex<HashMap<String, KeptConversation>>>,
    /// The worker that runs beside this coordinator, on the same machine.
    local_node: Option<NodeId>,
    /// The lower quantizations of the model the nodes can fetch, with their size against the
    /// model file; the planner gives them to the slower nodes.
    low_quantizations: Vec<(Quantization, f64)>,
    first_stage_layers: u32,
    /// Where the answers given before are kept as a source of guesses, and the history
    /// itself, opened on the first request.
    guess_dir: Option<PathBuf>,
    guess_history: Arc<std::sync::Mutex<Option<GuessHistory>>>,
    /// What passes cost by the number of guesses in them, and how often guesses are right:
    /// what decides how many guesses a pass carries.
    guess_tuning: Arc<std::sync::Mutex<GuessTuning>>,
    /// The plan in use. It is kept while it holds, also across a restart of the leader.
    plan: Arc<Mutex<KeptPlan>>,
    /// When the order of the ring was last changed for shorter trips: it moves layers, so
    /// not more than once in `RING_ORDER_PAUSE`.
    ring_reordered: Arc<std::sync::Mutex<Option<Instant>>>,
    /// The shorter order the links ask for, and since when without a break.
    ring_wanted: Arc<std::sync::Mutex<Option<(Vec<NodeId>, Instant)>>>,
    /// The requests that are running: the order of the ring does not change under them.
    requests_running: Arc<std::sync::atomic::AtomicU32>,
    /// The plan before the order of the ring was last changed, until the new one loads.
    ring_before: Arc<std::sync::Mutex<Option<Vec<(NodeId, u32, u32, Quantization)>>>>,
    /// When the leader last said why the order of the ring stays.
    ring_logged: Arc<std::sync::Mutex<Option<Instant>>>,
    /// The model as the nodes can fetch it, told to each node that registers.
    model_name: Option<String>,
    /// What each node last said it holds, and when that was logged.
    holdings: Arc<Mutex<HashMap<NodeId, (String, Instant)>>>,
    /// What the leader asks of its nodes, given out one at a time with the heartbeats.
    orders: Arc<Mutex<HashMap<NodeId, Vec<String>>>>,
    /// The builds each node was already told to leave, so that it is told once.
    update_asked: Arc<Mutex<HashMap<NodeId, String>>>,
    /// Lines `ORDER NODE` a person writes for the leader, taken and removed at a heartbeat.
    orders_file: Option<PathBuf>,
    /// Where the reports of the nodes are written, one file for each node.
    reports_dir: Option<PathBuf>,
    /// Callers the rate limit refuses, with the start of the minute and the count in it.
    refused: Arc<std::sync::Mutex<HashMap<String, (Instant, u64)>>>,
}

/// Who made a request, set by the transport that took it. Requests that come over iroh have
/// no address, and without this every node would share one key of the rate limit.
#[derive(Clone, Debug)]
pub struct PeerKey(pub String);

/// The key a request counts under in the rate limit: the iroh peer, else the address.
fn rate_key<T>(request: &Request<T>) -> String {
    if let Some(PeerKey(peer)) = request.extensions().get::<PeerKey>() {
        return format!("iroh {peer}");
    }
    request
        .remote_addr()
        .map(|addr| addr.ip().to_string())
        .unwrap_or_else(|| "local".into())
}

/// Where the leader keeps a report of a node, and what it is. The answers to `files` and
/// `clean` start with their name and get a file of their own, so the logs the leader asks for
/// by itself do not write over them.
pub fn report_file(dir: &Path, node: &str, report: &str) -> (&'static str, PathBuf) {
    let node = file_safe(node);
    for kind in ["files", "clean"] {
        if report.starts_with(&format!("{kind} of node ")) {
            return (kind, dir.join(format!("node-{node}-{kind}.log")));
        }
    }
    ("logs", dir.join(format!("node-{node}.log")))
}

/// How often the count of refused requests of one caller is logged.
/// How the hidden states go between the workers when neither the request nor `BITTY_WIRE`
/// says: 3 bits a value, a fifth of f16. On a ring through a relay it reads a long prompt
/// about three times faster, and the sentences hold.
/// Tokens in each piece of a long prompt (`BITTY_PREFILL_PIECE`, 0 for the prompt in one
/// pass): small enough that the workers read different pieces at once, large enough that each
/// piece is read as a batch.
fn prefill_piece() -> Option<usize> {
    let piece = std::env::var("BITTY_PREFILL_PIECE")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(64);
    (piece > 0).then_some(piece)
}

/// Tokens of one request on the workers, prompt and answer together: the context the stages
/// start with (`StageOptions::context`).
const REQUEST_CONTEXT: usize = 8192;
/// Room kept free at the end of the context for the guesses of the last passes.
const GUESS_ROOM: usize = 32;

/// The most tokens an answer may have after a prompt of `prompt` tokens.
fn answer_room(prompt: usize) -> u32 {
    REQUEST_CONTEXT
        .saturating_sub(prompt + GUESS_ROOM)
        .clamp(1, u32::MAX as usize) as u32
}

/// A conversation whose state the workers keep, to go on from where they stopped.
#[derive(Debug)]
struct KeptConversation {
    /// The name the workers know it by.
    run_id: String,
    /// The whole text so far, without the end of the last answer.
    tokens: Vec<u32>,
    /// The tokens the workers hold, and whether they hold guesses after them that were wrong.
    held: usize,
    rewind: bool,
    /// The number of the next pass.
    next_step: u32,
    /// The plan of the ring it was read on.
    plan: String,
    used: Instant,
}

/// Whether a worker failed because it does not hold the state of the request: it restarted,
/// or its engine pushed the session out for others.
fn lost_state(message: &str) -> bool {
    message.contains("no state on this stage") || message.contains("session")
}
/// A conversation nobody went on with for this long is dropped.
const CONVERSATION_IDLE: Duration = Duration::from_secs(30 * 60);

/// Conversations kept at most (`BITTY_KEPT_CONVERSATIONS`): each holds a session on every
/// worker, which has four, so requests on their own still have one.
fn kept_conversation_limit() -> usize {
    std::env::var("BITTY_KEPT_CONVERSATIONS")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(3)
}

/// The keys of the pieces of a prompt after the first: far above any pass of a request.
const PREFILL_KEYS: u32 = 1 << 31;

const DEFAULT_WIRE: &str = "q3";
const REFUSED_LOG_EVERY: Duration = Duration::from_secs(60);

/// The orders a node understands.
pub const NODE_ORDERS: [&str; 5] = ["logs", "files", "clean", "restart", "update"];

/// The build of this program, when it is a released one.
const OWN_BUILD: Option<&str> = option_env!("BITTY_GIT_SHA");

/// Whether a node with this build is to be told to update: it runs a released build that is
/// not the one of the leader. Its updater decides; when the node is the newer one nothing
/// happens.
fn runs_another_build(own: Option<&str>, build: &str) -> bool {
    match own {
        Some(own) => !build.is_empty() && build != "local" && build != own,
        None => false,
    }
}

/// How often the progress of a download on a node is logged.
const HOLDINGS_LOG_EVERY: Duration = Duration::from_secs(300);

/// What a node holds without the numbers that move: "fetching 10..34, 512 MiB so far" and
/// "fetching 10..34, 600 MiB so far" are the same state.
fn holdings_kind(holdings: &str) -> String {
    holdings
        .split("; ")
        .map(|part| part.split(", ").next().unwrap_or(part))
        .collect::<Vec<_>>()
        .join("; ")
}

/// The ranges of the last plan, and the file they are written to.
/// The least time between two changes of the order of the ring.
const RING_ORDER_PAUSE: Duration = Duration::from_secs(30 * 60);
/// A shorter order of the ring has to stay the shortest this long before the layers move: a
/// home line that is busy for a minute measures seconds to everybody, and the order that
/// looked better then moved layers in the middle of a request.
const RING_ORDER_HOLD: Duration = Duration::from_secs(10 * 60);

/// `BITTY_RING_ORDER=0` on the leader leaves the order of the ring as the plan made it.
fn ring_order_wanted() -> bool {
    std::env::var("BITTY_RING_ORDER")
        .map(|value| value.trim() != "0")
        .unwrap_or(true)
}

/// Counts a request for as long as it runs.
struct RunningRequest(Arc<std::sync::atomic::AtomicU32>);

impl RunningRequest {
    fn start(counter: &Arc<std::sync::atomic::AtomicU32>) -> Self {
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self(counter.clone())
    }
}

impl Drop for RunningRequest {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The least time between two lines of the log on why the order of the ring stays.
const RING_LOG_PAUSE: Duration = Duration::from_secs(10 * 60);

#[derive(Debug)]
struct KeptPlan {
    /// Node, layers and the quantization the node loads them in.
    ranges: Vec<(NodeId, u32, u32, Quantization)>,
    file: Option<PathBuf>,
    /// Until then a node of the plan that is missing is waited for.
    wait_until: Instant,
}

/// Keeps `ranges` as the plan, in its file too, when they changed.
fn remember_ranges(plan: &mut KeptPlan, ranges: Vec<(NodeId, u32, u32, Quantization)>) {
    if ranges == plan.ranges {
        return;
    }
    if let Some(file) = &plan.file {
        let text = ranges
            .iter()
            .map(|(node, start, end, quantization)| {
                format!("{} {start} {end} {}\n", node.0, quantization.as_str())
            })
            .collect::<String>();
        if let Err(err) = std::fs::write(file, text) {
            eprintln!(
                "bitty-coordinator: the plan was not written to {}: {err}",
                file.display()
            );
        }
    }
    plan.ranges = ranges;
}

/// A node id as part of a file name.
fn file_safe(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Nodes the leader gives no layers to: `BITTY_LEAVE_OUT`, node ids separated by commas.
/// They stay registered. The setting is read when a node registers.
fn left_out_nodes() -> Vec<String> {
    std::env::var("BITTY_LEAVE_OUT")
        .unwrap_or_default()
        .split(',')
        .map(|node| node.trim().to_string())
        .filter(|node| !node.is_empty())
        .collect()
}

/// How long the leader waits for a node of its plan to come back before it plans without
/// it: `BITTY_PLAN_WAIT_SECS`, 600 by default. A node that restarts for an update is back
/// well within that, and its layers stay where they are.
fn plan_wait_time() -> Duration {
    let seconds = std::env::var("BITTY_PLAN_WAIT_SECS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(600);
    Duration::from_secs(seconds)
}

fn read_plan(file: &std::path::Path) -> Vec<(NodeId, u32, u32, Quantization)> {
    let Ok(contents) = std::fs::read_to_string(file) else {
        return Vec::new();
    };
    contents
        .lines()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let node = parts.next()?;
            let start = parts.next()?.parse().ok()?;
            let end = parts.next()?.parse().ok()?;
            // a plan written before quantizations were chosen per node: the model file
            let quantization = parts
                .next()
                .and_then(|name| Quantization::try_from(name).ok())
                .unwrap_or(Quantization::Fp16);
            Some((NodeId::new(node), start, end, quantization))
        })
        .collect()
}

type SharedDraft = Arc<std::sync::Mutex<DraftModel>>;

#[derive(Debug, Default)]
enum DraftSlot {
    #[default]
    NotOpened,
    Open(SharedDraft),
    /// It could not be opened or does not fit the model; not tried again.
    Unusable,
}

/// How many tokens the draft model guesses for one pass when the request does not say:
/// `BITTY_DRAFT_TOKENS`. None by default: whether a draft makes a ring faster depends on
/// how long a pass waits on the network, so it is asked for with the request.
fn default_draft_tokens() -> usize {
    std::env::var("BITTY_DRAFT_TOKENS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0)
}

/// `BITTY_GUESS_COUNT=N` on the leader: every pass with a match carries N guesses from text,
/// whatever the passes cost. For tests and for comparing by hand.
fn fixed_guess_count() -> Option<usize> {
    std::env::var("BITTY_GUESS_COUNT")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
}

/// How many tokens the MTP head of the final stage guesses for the next pass:
/// `BITTY_MTP_GUESSES`, 3 unless set, 0 turns them off. The head stops early on a guess it is
/// not sure of, so this is the most a pass checks.
fn mtp_guess_count() -> u32 {
    std::env::var("BITTY_MTP_GUESSES")
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(3)
        .min(16)
}

/// The token a final stage takes as the model's choice in a row: the highest logit, the
/// lowest id on a tie, as the engine chooses it.
fn most_likely(row: &[(u32, f32)]) -> Option<u32> {
    row.iter()
        .copied()
        .reduce(|best, next| {
            if next.1 > best.1 || (next.1 == best.1 && next.0 < best.0) {
                next
            } else {
                best
            }
        })
        .map(|(token, _)| token)
}

/// Where the head of the model runs (`BITTY_HEAD`): `auto` on the faster of the leader and the
/// machine with the last layers, `leader` on the leader whenever it can, `last` with the last
/// layers.
fn head_mode() -> String {
    std::env::var("BITTY_HEAD")
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_default()
}

/// How fast a machine reads and computes the head, with no regard to the network: the head goes
/// to one of the two ends of the chain, both of which the token passes anyway.
fn head_speed(profile: &bitty_protocol::HardwareProfile) -> f64 {
    let compute = if profile.gpu_tflops > 0.0 {
        profile.gpu_tflops
    } else {
        profile.cpu_tflops * 0.20
    };
    compute * profile.memory_bandwidth_gbps.max(1.0).sqrt()
}

/// When the guesses are found not worth their cost, a pass in this many still carries two,
/// to see whether that has changed.
const PROBE_EVERY_PASSES: u32 = 16;

/// `BITTY_PIPELINE=1` sends a guess for the next token behind every token, for every
/// request (`--pipeline` asks for it with one request).
fn pipeline_wanted() -> bool {
    std::env::var("BITTY_PIPELINE")
        .map(|value| value.trim() == "1")
        .unwrap_or(false)
}

/// `BITTY_RELAYS`: relays of the cluster besides the public ones, as URLs separated by
/// commas. The leader hands them to every node with the heartbeats; each node adds them to
/// its own and sits behind the nearest.
pub fn cluster_relays() -> Vec<String> {
    std::env::var("BITTY_RELAYS")
        .unwrap_or_default()
        .split(',')
        .map(|relay| relay.trim().to_string())
        .filter(|relay| !relay.is_empty())
        .collect()
}

/// `BITTY_GUESS_WIRE=q2` sends the guesses of a pass as q2 behind a q3 token: a third
/// fewer bytes on the slow links, but the tokens chosen after a kept guess come from the
/// lighter state. Off unless asked.
fn guess_wire() -> Option<String> {
    std::env::var("BITTY_GUESS_WIRE")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| value == "q2")
}

/// `BITTY_CHAIN=0` makes every worker answer the coordinator, as it was before the workers
/// learned to pass the result to each other.
fn chain_wanted() -> bool {
    std::env::var("BITTY_CHAIN")
        .map(|value| value.trim() != "0")
        .unwrap_or(true)
}

/// The two ways a token can go round the ring: from worker to worker, or each worker back
/// to the coordinator. Which one is faster depends on the links: on a ring where one machine
/// is slow to send to the next one but quick to answer the leader, the second won (96 tokens
/// in 33 s against 48 to 51 s). The leader times both on the plan it has and keeps the faster,
/// and tries the other one now and then in case the links changed.
#[derive(Debug, Default)]
struct RouteTimes {
    epoch: String,
    /// Milliseconds a pass after the first, worker to worker and through the coordinator.
    chain: Option<f64>,
    direct: Option<f64>,
    /// Requests since the slower route was last tried.
    since_tried: u32,
    /// The route the last request was given, to say in the log when it changes.
    last_chain: Option<bool>,
}

impl RouteTimes {
    /// A request in this many takes the slower route, to keep its time fresh.
    const TRY_EVERY: u32 = 10;
    /// A request with fewer passes after the first one says too little to count.
    const FEWEST_PASSES: u32 = 5;

    /// Whether the next request goes from worker to worker.
    fn chain_next(&mut self, epoch: &str) -> bool {
        if self.epoch != epoch {
            *self = Self {
                epoch: epoch.to_string(),
                ..Self::default()
            };
        }
        let chain = match (self.chain, self.direct) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(chain), Some(direct)) => {
                let faster = chain <= direct;
                self.since_tried += 1;
                if self.since_tried >= Self::TRY_EVERY {
                    self.since_tried = 0;
                    !faster
                } else {
                    faster
                }
            }
        };
        if self.last_chain != Some(chain) {
            if let (Some(chain_ms), Some(direct_ms)) = (self.chain, self.direct) {
                println!(
                    "the tokens go {}: {chain_ms:.0} ms a pass worker to worker, {direct_ms:.0} through the coordinator",
                    if chain {
                        "from worker to worker"
                    } else {
                        "through the coordinator"
                    }
                );
            }
            self.last_chain = Some(chain);
        }
        chain
    }

    /// The time of a request that is done. A new time counts as much as all the old ones.
    fn note(&mut self, epoch: &str, chain: bool, passes: u32, micros: u64) {
        if self.epoch != epoch || passes < Self::FEWEST_PASSES {
            return;
        }
        let ms = micros as f64 / passes as f64 / 1000.0;
        let slot = if chain {
            &mut self.chain
        } else {
            &mut self.direct
        };
        *slot = Some(slot.map_or(ms, |old| (old + ms) / 2.0));
    }
}

/// The request the leader sends through the ring when it is ready (see `warm_up`).
const WARM_UP_REQUEST: &str = "bitty-warm-up";

/// Words of several languages, numbers and code, so that the first token reaches many
/// experts of every layer.
const WARM_UP_TEXT: &str = "Hello! Ciao, come stai? Bonjour, ça va? Hola, ¿qué tal? Guten Tag. \
1, 2, 3, 42, 3.14, 2026. fn main() { println!(\"ok\"); } def f(x): return x * 2. \
The weather is nice today; il gatto dorme sul divano; la capital de Francia es París.";

/// How long the coordinator waits for a token that is going from worker to worker.
/// `BITTY_CHAIN_TIMEOUT_SECS` changes it. It has to cover a long prompt on slow machines.
fn chain_timeout() -> Duration {
    let seconds = std::env::var("BITTY_CHAIN_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|seconds| *seconds > 0)
        .unwrap_or(600);
    Duration::from_secs(seconds)
}

fn is_loopback_endpoint(endpoint: &str) -> bool {
    let rest = endpoint
        .strip_prefix("http://")
        .or_else(|| endpoint.strip_prefix("https://"))
        .unwrap_or(endpoint);
    let authority = rest.split('/').next().unwrap_or(rest);
    let host = match authority.strip_prefix('[') {
        Some(inner) => inner.split(']').next().unwrap_or(inner),
        None => authority
            .rsplit_once(':')
            .map_or(authority, |(host, _)| host),
    };
    host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

/// How long the topology has to stay unchanged before the workers are asked to load their
/// layers. `BITTY_PREPARE_SETTLE_SECS` changes it; 0 turns the early preparation off, and
/// the layers are then loaded by the first request.
fn prepare_settle_time() -> Option<Duration> {
    let seconds = std::env::var("BITTY_PREPARE_SETTLE_SECS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(10);
    (seconds > 0).then(|| Duration::from_secs(seconds))
}

/// How long a worker may stay silent before it is taken out of the plan
/// (`BITTY_EVICT_SECS`). Taking a node out moves the layers of every other node, which costs
/// them a download of several gigabytes, so the time has to cover what a real network does: a
/// heartbeat that crosses a relay while the same line is busy fetching layers can take longer
/// than a quarter of a minute without anything being wrong.
/// The number that follows `key` in a message, as in `free_memory_mb=2700`.
fn number_after(message: &str, key: &str) -> Option<u64> {
    let rest = &message[message.find(key)? + key.len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

fn eviction_time() -> Duration {
    let seconds = std::env::var("BITTY_EVICT_SECS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|seconds| *seconds > 0)
        .unwrap_or(90);
    Duration::from_secs(seconds)
}

impl NetworkCoordinator {
    pub fn new(layers: Vec<LayerMetadata>) -> Self {
        Self {
            registry: Arc::new(Mutex::new(Registry::default())),
            layers: Arc::new(layers),
            topology_epoch: Arc::new(Mutex::new("network-epoch-0".into())),
            auth_mode: AuthMode::InsecureLocal,
            rate_limiter: request_rate_limiter(NonZeroU32::new(100).expect("non-zero quota")),
            model_path: None,
            iroh_endpoint: None,
            cluster_token: None,
            shard_cache: Arc::new(Mutex::new(HashMap::new())),
            text_codec: Arc::new(Mutex::new(None)),
            prepare_lock: Arc::new(Mutex::new(())),
            chain_broken: Arc::new(Mutex::new(None)),
            route_times: Arc::default(),
            draft_path: None,
            draft: Arc::default(),
            head: Arc::default(),
            head_file: Arc::default(),
            link_rtts: Arc::default(),
            ring_reordered: Arc::default(),
            ring_logged: Arc::default(),
            ring_before: Arc::default(),
            ring_wanted: Arc::default(),
            requests_running: Arc::default(),
            conversations: Arc::default(),
            local_node: None,
            low_quantizations: Vec::new(),
            first_stage_layers: 1,
            guess_dir: None,
            guess_history: Arc::default(),
            guess_tuning: Arc::default(),
            plan: Arc::new(Mutex::new(KeptPlan {
                ranges: Vec::new(),
                file: None,
                wait_until: Instant::now(),
            })),
            model_name: None,
            holdings: Arc::default(),
            orders: Arc::default(),
            update_asked: Arc::default(),
            orders_file: None,
            reports_dir: None,
            refused: Arc::default(),
        }
    }

    /// The file of orders for the nodes and the directory their reports go to.
    pub fn with_orders(mut self, file: impl Into<PathBuf>, reports: impl Into<PathBuf>) -> Self {
        self.orders_file = Some(file.into());
        self.reports_dir = Some(reports.into());
        self
    }

    /// Asks something of a node. It is told with its next heartbeat.
    pub async fn order(&self, node: &NodeId, order: &str) {
        let mut orders = self.orders.lock().await;
        let waiting = orders.entry(node.clone()).or_default();
        if !waiting.iter().any(|waiting| waiting == order) {
            waiting.push(order.to_string());
        }
    }

    /// Takes the orders a person wrote into the file, then the next one for this node.
    async fn next_order(&self, node: &NodeId) -> String {
        if let Some(file) = &self.orders_file {
            if let Ok(text) = std::fs::read_to_string(file) {
                let _ = std::fs::remove_file(file);
                for line in text.lines() {
                    let mut words = line.split_whitespace();
                    match (words.next(), words.next()) {
                        (Some(order), Some(target)) if NODE_ORDERS.contains(&order) => {
                            println!("order for {target}: {order}");
                            self.order(&NodeId::new(target), order).await;
                        }
                        (None, _) => {}
                        _ => println!("an order that is not understood: {line}"),
                    }
                }
            }
        }
        let mut orders = self.orders.lock().await;
        match orders.get_mut(node) {
            Some(waiting) if !waiting.is_empty() => waiting.remove(0),
            _ => String::new(),
        }
    }

    /// Writes what a node reported about itself where the person at the leader can read it.
    fn save_report(&self, heartbeat: &Heartbeat) {
        if heartbeat.report.is_empty() {
            return;
        }
        let Some(dir) = &self.reports_dir else {
            return;
        };
        let (kind, file) = report_file(dir, &heartbeat.node_id.0, &heartbeat.report);
        let written = std::fs::create_dir_all(dir)
            .and_then(|()| std::fs::write(&file, heartbeat.report.as_bytes()));
        match written {
            Ok(()) => println!(
                "{} sent its {kind}: {}",
                heartbeat.node_id.0,
                file.display()
            ),
            Err(err) => eprintln!(
                "bitty-coordinator: the logs of {} were not written to {}: {err}",
                heartbeat.node_id.0,
                file.display()
            ),
        }
    }

    /// The name or URL of the model. A node that runs another model takes this one.
    pub fn with_model_name(mut self, name: Option<String>) -> Self {
        self.model_name = name;
        self
    }

    /// Where the plan is written. A leader that starts again finds it there and waits a
    /// while for the nodes it names, so that no layer has to move because of the restart.
    pub fn with_plan_file(self, file: impl Into<PathBuf>) -> Self {
        let file = file.into();
        let ranges = read_plan(&file);
        if let Ok(mut plan) = self.plan.try_lock() {
            if !ranges.is_empty() {
                plan.wait_until = Instant::now() + plan_wait_time();
            }
            plan.ranges = ranges;
            plan.file = Some(file);
        }
        self
    }

    /// A small model with the vocabulary of the served one. It guesses the next tokens and
    /// the workers check several of them in one pass.
    pub fn with_draft_model(mut self, draft_path: impl Into<PathBuf>) -> Self {
        self.draft_path = Some(draft_path.into());
        self
    }

    /// The lower quantizations of the model the nodes can fetch (`Q3`, `Q2`) with the size of
    /// their weights against the model file. Without them every node loads the model file.
    /// The fewest layers the first range can have (see `SchedulerConfig`).
    /// The worker of this machine: the head of the model runs beside it when the leader
    /// finishes the tokens.
    pub fn with_local_node(mut self, node: NodeId) -> Self {
        self.local_node = Some(node);
        self
    }

    pub fn with_first_stage_layers(mut self, layers: u32) -> Self {
        self.first_stage_layers = layers.max(1);
        self
    }

    pub fn with_low_quantizations(mut self, quantizations: Vec<(Quantization, f64)>) -> Self {
        self.low_quantizations = quantizations;
        self
    }

    /// The directory where the answers given before are kept between restarts, as a source
    /// of guesses. Without it they are kept in memory only.
    pub fn with_guess_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.guess_dir = Some(dir.into());
        self
    }

    pub fn with_model_path(mut self, model_path: impl Into<PathBuf>) -> Self {
        self.model_path = Some(model_path.into());
        self
    }

    pub fn with_auth_mode(mut self, auth_mode: AuthMode) -> Self {
        if let AuthMode::PreSharedToken(token) = &auth_mode {
            self.cluster_token = Some(token.clone());
        }
        self.auth_mode = auth_mode;
        self
    }

    pub fn with_iroh_endpoint(
        mut self,
        endpoint: Endpoint,
        cluster_token: impl Into<String>,
    ) -> Self {
        self.iroh_endpoint = Some(endpoint);
        self.cluster_token = Some(cluster_token.into());
        self
    }

    pub async fn serve(self, listen_addr: &str) -> Result<(), Box<dyn std::error::Error>> {
        let addr = listen_addr.parse()?;
        println!("bitty-coordinator: listening on {listen_addr}");
        self.spawn_background_loops();
        let service = CoordinatorServiceServer::new(self)
            .max_decoding_message_size(MAX_ACTIVATION_PAYLOAD_BYTES)
            .max_encoding_message_size(MAX_ACTIVATION_PAYLOAD_BYTES);
        Server::builder().add_service(service).serve(addr).await?;
        Ok(())
    }

    /// Starts the loops that run beside the request handlers: eviction of silent workers and
    /// early preparation of the shards. `serve` calls it; a coordinator reached only through
    /// iroh has to call it itself.
    pub fn spawn_background_loops(&self) {
        self.clone().spawn_eviction_loop(eviction_time());
        if let Some(settle) = prepare_settle_time() {
            self.clone().spawn_prepare_loop(settle);
        }
    }

    /// Asks the workers to load their layers once the topology has stopped changing, so the
    /// download and the load of a stage happen before the first request and not during it.
    /// The wait matters: every node that joins moves the ranges of the others, and a range
    /// that is about to change is not worth a download of several gigabytes.
    fn spawn_prepare_loop(self, settle: Duration) {
        tokio::spawn(async move {
            let mut ticker = interval(Duration::from_secs(1));
            let mut seen = self.epoch().await;
            let mut seen_at = Instant::now();
            let mut prepared = seen.clone();
            loop {
                ticker.tick().await;
                let epoch = self.epoch().await;
                if epoch != seen {
                    seen = epoch;
                    seen_at = Instant::now();
                    continue;
                }
                if seen == prepared || seen_at.elapsed() < settle {
                    continue;
                }
                prepared = seen.clone();
                let Some(model_path) = self.model_path.clone() else {
                    continue;
                };
                let assignments = match self.current_assignments().await {
                    Ok(assignments) if !assignments.is_empty() => assignments,
                    Ok(_) => continue,
                    Err(err) => {
                        println!("no plan for topology_epoch={seen}: {}", err.message());
                        // a plan that waits for a node is asked for again
                        if err.code() == tonic::Code::Unavailable {
                            prepared = String::new();
                            seen_at = Instant::now();
                        }
                        continue;
                    }
                };
                println!(
                    "preparing {} worker(s) for topology_epoch={seen}: {}",
                    assignments.len(),
                    assignments
                        .iter()
                        .map(|assignment| format!(
                            "{} {}..{}{}",
                            assignment.node_id.0,
                            assignment.range.start_layer,
                            assignment.range.end_layer_exclusive,
                            match assignment.range.quantization {
                                Quantization::Fp16 | Quantization::Q4 => String::new(),
                                other => format!(" in {}", other.as_str()),
                            }
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                let started = Instant::now();
                // A node that joins while layers are still being fetched changes every range:
                // waiting for the old ones would only delay the new plan.
                let changed = async {
                    loop {
                        ticker.tick().await;
                        if self.epoch().await != seen {
                            break;
                        }
                    }
                };
                tokio::select! {
                    result = self.prepare_workers(&assignments, &model_path) => match result {
                        Ok(_) => {
                            println!(
                                "workers ready in {:.1}s; topology_epoch={seen}",
                                started.elapsed().as_secs_f64()
                            );
                            // the head on the leader opens now, not with the first request
                            let head_here = assignments
                                .last()
                                .is_some_and(|assignment| assignment.range.head_elsewhere);
                            if head_here {
                                if let Err(err) = self.open_head(&model_path).await {
                                    println!("{}", err.message());
                                }
                            }
                            self.warm_up().await;
                            // the new order loaded: it is the one to go back to from now on
                            *self
                                .ring_before
                                .lock()
                                .unwrap_or_else(|poison| poison.into_inner()) = None;
                        }
                        Err(err) => {
                            println!(
                                "could not prepare the workers: {}; trying again",
                                err.message()
                            );
                            // a new order of the ring that a node cannot load goes back to
                            // the order before it; any other plan is tried again after the
                            // settle time
                            if self.undo_ring_order().await {
                                continue;
                            }
                            prepared = String::new();
                            seen_at = Instant::now();
                        }
                    },
                    _ = changed => println!(
                        "the network changed while preparing topology_epoch={seen}; planning again"
                    ),
                }
            }
        });
    }

    /// Connects to the worker of every assignment and makes it load its layers, unless it
    /// already holds exactly that range. Workers load in parallel.
    async fn prepare_workers(
        &self,
        assignments: &[bitty_protocol::LayerAssignment],
        model_path: &std::path::Path,
    ) -> Result<Vec<WorkerRpcClient>, Status> {
        let _guard = self.prepare_lock.lock().await;
        let jobs = assignments
            .iter()
            .map(|assignment| self.prepare_worker(assignment, model_path));
        futures::future::join_all(jobs).await.into_iter().collect()
    }

    async fn prepare_worker(
        &self,
        assignment: &bitty_protocol::LayerAssignment,
        model_path: &std::path::Path,
    ) -> Result<WorkerRpcClient, Status> {
        let profile = self
            .registry
            .lock()
            .await
            .profile(&assignment.node_id)
            .ok_or_else(|| Status::failed_precondition("assignment references unknown worker"))?;
        if profile.worker_endpoint.is_empty() {
            return Err(Status::failed_precondition(format!(
                "worker {} did not register a reachable endpoint",
                profile.node_id.0
            )));
        }
        let worker_model_path = if profile.model_path.is_empty() {
            model_path.to_string_lossy().into_owned()
        } else {
            profile.model_path.clone()
        };
        let mut client = self.worker_client(&profile.worker_endpoint).await?;
        let manifest = ShardManifestMessage {
            shard_id: format!(
                "{}:{}..{}",
                assignment.node_id.0,
                assignment.range.start_layer,
                assignment.range.end_layer_exclusive
            ),
            node_id: assignment.node_id.clone(),
            range: assignment.range.clone(),
            byte_len: assignment.assigned_weight_bytes,
            sha256_hex: String::new(),
            path: worker_model_path,
        };
        let cache_key = format!("{}@{}", manifest.node_id.0, profile.worker_endpoint);
        let needs_load = self
            .shard_cache
            .lock()
            .await
            .get(&cache_key)
            .map(|cached| cached != &manifest)
            .unwrap_or(true);
        if needs_load {
            let loaded = client
                .load_shard(LoadShardRequest {
                    manifest: Some(ProtoShardManifest::from(&manifest)),
                })
                .await;
            if let Err(err) = &loaded {
                let memory_mb = number_after(err.message(), "free_memory_mb=");
                let disk_mb = number_after(err.message(), "free_disk_mb=");
                if memory_mb.is_some() || disk_mb.is_some() {
                    println!(
                        "worker {} refused layers {}..{}: {}",
                        manifest.node_id.0,
                        manifest.range.start_layer,
                        manifest.range.end_layer_exclusive,
                        err.message()
                    );
                    self.registry
                        .lock()
                        .await
                        .note_free(&manifest.node_id, memory_mb, disk_mb);
                } else if err.message().contains("stage engine exited") {
                    // An engine that dies while it loads most often ran out of memory, and
                    // the node cannot say so: the next plan asks less of it. A second death
                    // is not about the size, and the node is left out.
                    let lowered_mb = manifest.byte_len / (1024 * 1024) * 3 / 4;
                    let left_out = self
                        .registry
                        .lock()
                        .await
                        .engine_died(&manifest.node_id, lowered_mb);
                    println!(
                        "the engine of worker {} died loading layers {}..{}: {}",
                        manifest.node_id.0,
                        manifest.range.start_layer,
                        manifest.range.end_layer_exclusive,
                        if left_out {
                            "it gets no layers until it runs another build".to_string()
                        } else {
                            format!("planning it with at most {lowered_mb} MB free")
                        }
                    );
                }
            }
            if loaded.is_err() {
                // whatever went wrong, the node knows more than the leader does
                self.order(&manifest.node_id, "logs").await;
            }
            loaded.map_err(|err| {
                Status::failed_precondition(format!(
                    "worker {} could not load layers {}..{}: {}",
                    manifest.node_id.0,
                    manifest.range.start_layer,
                    manifest.range.end_layer_exclusive,
                    err.message()
                ))
            })?;
            self.shard_cache.lock().await.insert(cache_key, manifest);
        }
        Ok(client)
    }

    fn spawn_eviction_loop(self, timeout: Duration) {
        tokio::spawn(async move {
            let mut ticker = interval(Duration::from_secs(5));
            loop {
                ticker.tick().await;
                let evicted = self.registry.lock().await.evict_missing(timeout);
                if !evicted.is_empty() {
                    // a node that went away may be restarting: its layers wait for it
                    self.plan.lock().await.wait_until = Instant::now() + plan_wait_time();
                    let epoch = self.advance_epoch().await;
                    println!(
                        "evicted {} missing worker(s); topology_epoch={epoch}",
                        evicted.len()
                    );
                }
            }
        });
    }

    async fn current_assignments(&self) -> Result<Vec<bitty_protocol::LayerAssignment>, Status> {
        let mut assignments = self.planned_assignments().await?;
        let profiles = self.registry.lock().await.profiles();
        self.place_head(&mut assignments, &profiles);
        Ok(assignments)
    }

    /// One token through the ring as soon as it is ready, so that the nodes read their weights
    /// from the disk and the links open before somebody asks: after an update the first
    /// request waited 10 s for that, the next ones 5. The text touches many experts of every
    /// layer. Its answer is not kept with the others, and the time of its passes is not counted.
    async fn warm_up(&self) {
        let started = Instant::now();
        let request = ProtoGenerateRequest {
            request_id: WARM_UP_REQUEST.to_string(),
            prompt: WARM_UP_TEXT.to_string(),
            max_new_tokens: 1,
            draft_tokens: -1,
            ..Default::default()
        };
        match self.remote_generate_tokens(request, None).await {
            Ok(_) => println!(
                "the ring went through a first token in {:.1}s",
                started.elapsed().as_secs_f64()
            ),
            Err(err) => println!("the first token through the ring failed: {}", err.message()),
        }
    }

    /// Opens the head of the model on the leader, once.
    async fn open_head(&self, model_path: &Path) -> Result<(), Status> {
        let (slot, model) = (self.head.clone(), model_path.to_path_buf());
        let layers = self.layers.len() as u32;
        tokio::task::spawn_blocking(move || {
            let mut slot = slot.lock().unwrap_or_else(|poison| poison.into_inner());
            if slot.is_some() {
                return Ok(());
            }
            let engine = bitty_inference::find_stage_engine()
                .ok_or_else(|| "bitty-stage was not found".to_string())?;
            let options = StageOptions::from_env();
            let threads = std::env::var("BITTY_HEAD_THREADS")
                .ok()
                .and_then(|value| value.trim().parse::<u32>().ok())
                .unwrap_or(options.threads);
            let head = bitty_inference::HeadModel::open(
                &engine,
                &model,
                layers,
                threads,
                options.rollback,
                options.round_f16,
                options.mtp,
            )
            .map_err(|err| err.to_string())?;
            println!("the head of the model runs on the leader");
            *slot = Some(head);
            Ok(())
        })
        .await
        .map_err(|err| err.to_string())
        .and_then(|result| result)
        .map_err(|err: String| {
            Status::failed_precondition(format!("the head of the model did not open: {err}"))
        })
    }

    /// The answer of a pass when the last layers sent their hidden state: the head on the
    /// leader gives the logits, and the guesses of its MTP head.
    async fn finish_on_head(
        &self,
        run_id: &str,
        position: u32,
        pending: &[u32],
        guesses: &[u32],
        activation: &ActivationTensor,
        want: u32,
    ) -> Result<ActivationTensor, Status> {
        let hidden = bitty_inference::stage::hidden_to_f32(activation.dtype, &activation.payload)
            .ok_or_else(|| {
            Status::internal("the last layers sent hidden states of a broken shape")
        })?;
        let ids: Vec<u32> = pending.iter().chain(guesses).copied().collect();
        let every_row = !guesses.is_empty();
        let (slot, request) = (self.head.clone(), run_id.to_string());
        let finished = tokio::task::spawn_blocking(move || {
            let mut slot = slot.lock().unwrap_or_else(|poison| poison.into_inner());
            let head = slot
                .as_mut()
                .ok_or_else(|| "the head of the model is not open".to_string())?;
            let result = head.finish(&request, position, &ids, &hidden, every_row, want);
            if let Err(
                bitty_inference::StageProcessError::Died(_)
                | bitty_inference::StageProcessError::Io(_),
            ) = &result
            {
                // a head that died opens again with the next request
                *slot = None;
            }
            result.map_err(|err| err.to_string())
        })
        .await
        .map_err(|err| err.to_string())
        .and_then(|result| result)
        .map_err(|err| Status::internal(format!("the head of the model failed: {err}")))?;
        let (output, head_guesses) = finished;
        let (dtype, shape, payload) = match output {
            bitty_inference::stage_process::StageOutput::TopLogits(pairs) => (
                ActivationDType::TopLogits,
                vec![(pairs.len() / 8) as u32],
                pairs,
            ),
            bitty_inference::stage_process::StageOutput::TopLogitRows(rows) => (
                ActivationDType::TopLogitRows,
                vec![(pending.len() + guesses.len()) as u32],
                rows,
            ),
            bitty_inference::stage_process::StageOutput::Logits(values) => (
                ActivationDType::F32,
                vec![values.len() as u32],
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            ),
            bitty_inference::stage_process::StageOutput::Hidden(_) => {
                return Err(Status::internal("the head of the model gave hidden states"))
            }
        };
        let mut output = ActivationTensor::new(
            activation.request_id.clone(),
            activation.token_position,
            activation.target_layer,
            activation.target_layer,
            shape,
            dtype,
            payload,
        );
        output.mtp_tokens = head_guesses.iter().map(|(token, _)| *token).collect();
        output.mtp_probs = head_guesses.iter().map(|(_, p)| *p).collect();
        Ok(output)
    }

    /// The bytes of the head in the leader's model file, `None` when it has none.
    fn head_file_bytes(&self) -> Option<u64> {
        *self.head_file.get_or_init(|| {
            let model = self.model_path.as_ref()?;
            bitty_inference::head::head_bytes_in(model, self.layers.len() as u32)
        })
    }

    /// Gives the head of the model (the final mixer, the LM head, the MTP block) to the leader
    /// when it is the faster of the two ends of the chain and has the room: the machine with
    /// the last layers then hands their hidden state back instead of the logits. Any other
    /// machine would put one more crossing of the network in every pass.
    fn place_head(
        &self,
        assignments: &mut [bitty_protocol::LayerAssignment],
        profiles: &[bitty_protocol::HardwareProfile],
    ) {
        for assignment in assignments.iter_mut() {
            assignment.range.head_elsewhere = false;
        }
        let mode = head_mode();
        if mode == "last" || assignments.len() < 2 {
            return;
        }
        let Some(leader) = profiles.iter().find(|profile| match &self.local_node {
            Some(local) => &profile.node_id == local,
            None => is_loopback_endpoint(&profile.worker_endpoint),
        }) else {
            return;
        };
        let Some(last) = assignments.last() else {
            return;
        };
        if last.node_id == leader.node_id {
            return;
        }
        let Some(head_bytes) = self.head_file_bytes() else {
            return;
        };
        if mode != "leader" {
            let Some(final_node) = profiles
                .iter()
                .find(|profile| profile.node_id == last.node_id)
            else {
                return;
            };
            // a node on this machine: the head is here already
            if is_loopback_endpoint(&final_node.worker_endpoint) {
                return;
            }
            if head_speed(leader) < head_speed(final_node) {
                return;
            }
            let held: u64 = assignments
                .iter()
                .filter(|assignment| assignment.node_id == leader.node_id)
                .map(|assignment| assignment.assigned_weight_bytes)
                .sum();
            let room = leader.free_memory_bytes(bitty_protocol::MEMORY_RESERVE_FRACTION);
            if held + bitty_protocol::stage_overhead_bytes() + head_bytes > room {
                return;
            }
        }
        if let Some(last) = assignments.last_mut() {
            last.range.head_elsewhere = true;
        }
    }

    fn halda(&self) -> Halda {
        Halda::new(SchedulerConfig {
            low_quantizations: self.low_quantizations.clone(),
            first_stage_layers: self.first_stage_layers,
            ..SchedulerConfig::default()
        })
    }

    /// The profiles of the workers, with the round trips the tokens found.
    async fn measured_profiles(&self) -> Vec<HardwareProfile> {
        let mut profiles = self.registry.lock().await.profiles();
        let rtts = self
            .link_rtts
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for profile in &mut profiles {
            if let Some(rtt) = rtts.get(&profile.node_id) {
                profile.network_rtt_ms = *rtt;
            }
        }
        profiles
    }

    /// Puts the nodes of the plan in the order with the shortest trips between neighbours,
    /// once the nodes have measured their links to each other. Each node keeps its count of
    /// layers; the ranges move, so the nodes fetch other layers, and a new epoch makes the
    /// leader prepare them. Not more than once in `RING_ORDER_PAUSE`.
    async fn order_ring_by_links(&self) {
        if !ring_order_wanted() {
            return;
        }
        {
            let last = self
                .ring_reordered
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if last.is_some_and(|at| at.elapsed() < RING_ORDER_PAUSE) {
                return;
            }
        }
        let profiles = self.measured_profiles().await;
        let links = self.registry.lock().await.ring_links();
        let mut plan = self.plan.lock().await;
        let Some((ranges, now, shortest)) =
            crate::scheduler::shorter_ring(&plan.ranges, &profiles, &links)
        else {
            *self
                .ring_wanted
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()) = None;
            let mut logged = self
                .ring_logged
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if logged.is_none_or(|at| at.elapsed() >= RING_LOG_PAUSE) {
                *logged = Some(Instant::now());
                let order = plan
                    .ranges
                    .iter()
                    .filter_map(|(node, _, _, _)| {
                        profiles.iter().find(|profile| &profile.node_id == node)
                    })
                    .collect::<Vec<_>>();
                let trips = crate::scheduler::ring_trips_ms(&order, &links)
                    .map(|trips| format!("{trips:.0} ms of round trips for a pass"))
                    .unwrap_or_else(|| "a link between neighbours not measured yet".into());
                println!(
                    "the order of the ring stays: {trips}; links between nodes: {}",
                    links.describe()
                );
            }
            return;
        };
        // the same order has to stay the shortest for a while, and no request may be running
        {
            let order = ranges
                .iter()
                .map(|(node, _, _, _)| node.clone())
                .collect::<Vec<_>>();
            let mut wanted = self
                .ring_wanted
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            match wanted.as_ref() {
                Some((seen, since)) if seen == &order => {
                    if since.elapsed() < RING_ORDER_HOLD
                        || self
                            .requests_running
                            .load(std::sync::atomic::Ordering::Relaxed)
                            > 0
                    {
                        return;
                    }
                }
                _ => {
                    println!(
                        "a shorter order of the ring is seen ({shortest:.0} ms of round trips for a pass instead of {now:.0}); it is taken if it holds for {} minutes",
                        RING_ORDER_HOLD.as_secs() / 60
                    );
                    *wanted = Some((order, Instant::now()));
                    return;
                }
            }
            *wanted = None;
        }
        if let Err(err) = self.halda().keep(&ranges, &profiles, &self.layers) {
            println!("a shorter order of the ring does not fit its machines: {err}");
            *self
                .ring_reordered
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()) = Some(Instant::now());
            return;
        }
        println!(
            "the ring takes a shorter order: {:.0} ms of round trips for a pass instead of {:.0}: {}",
            shortest,
            now,
            ranges
                .iter()
                .map(|(node, start, end, _)| format!("{} {start}..{end}", node.0))
                .collect::<Vec<_>>()
                .join(", ")
        );
        *self
            .ring_before
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(plan.ranges.clone());
        remember_ranges(&mut plan, ranges);
        drop(plan);
        *self
            .ring_reordered
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(Instant::now());
        self.advance_epoch().await;
    }

    /// Puts back the order of the ring from before its last change, while the new one has
    /// not loaded. `true` when there was one to put back.
    async fn undo_ring_order(&self) -> bool {
        let before = self
            .ring_before
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        let Some(before) = before else {
            return false;
        };
        println!(
            "the shorter order of the ring could not be loaded: it goes back to the one before"
        );
        remember_ranges(&mut *self.plan.lock().await, before);
        self.advance_epoch().await;
        true
    }

    async fn planned_assignments(&self) -> Result<Vec<bitty_protocol::LayerAssignment>, Status> {
        let profiles = self.measured_profiles().await;
        if profiles.is_empty() {
            return Ok(Vec::new());
        }

        let started = Instant::now();
        let halda = self.halda();
        let fresh = halda.assign(&profiles, &self.layers);
        record_halda_run(started.elapsed().as_secs_f64() * 1000.0);

        let mut plan = self.plan.lock().await;
        if !plan.ranges.is_empty() {
            let missing = plan
                .ranges
                .iter()
                .filter(|(node, _, _, _)| profiles.iter().all(|profile| &profile.node_id != node))
                .map(|(node, _, _, _)| node.0.clone())
                .collect::<Vec<_>>();
            if !missing.is_empty() && Instant::now() < plan.wait_until {
                return Err(Status::unavailable(format!(
                    "waiting {}s more for {} to come back with its layers",
                    plan.wait_until
                        .saturating_duration_since(Instant::now())
                        .as_secs(),
                    missing.join(", ")
                )));
            }
            // The plan stays unless a machine outside it would now get layers, or it no
            // longer fits its own machines. Measured speeds alone do not move layers.
            let no_new_node = fresh.as_ref().map_or(true, |fresh| {
                fresh.iter().all(|assignment| {
                    plan.ranges
                        .iter()
                        .any(|(node, _, _, _)| node == &assignment.node_id)
                })
            });
            let dropped = if !missing.is_empty() {
                format!("{} did not come back", missing.join(", "))
            } else if !no_new_node {
                "a machine outside it can take layers now".to_string()
            } else {
                match halda.keep(&plan.ranges, &profiles, &self.layers) {
                    Ok(kept) => return Ok(kept),
                    Err(err) => format!("it no longer fits its machines: {err}"),
                }
            };
            println!("the kept plan is dropped: {dropped}");
        }

        let assignments = fresh.map_err(|err| Status::failed_precondition(err.to_string()))?;
        let ranges = assignments
            .iter()
            .map(|assignment| {
                (
                    assignment.node_id.clone(),
                    assignment.range.start_layer,
                    assignment.range.end_layer_exclusive,
                    assignment.range.quantization,
                )
            })
            .collect::<Vec<_>>();
        remember_ranges(&mut plan, ranges);
        Ok(assignments)
    }

    async fn advance_epoch(&self) -> String {
        let mut epoch = self.topology_epoch.lock().await;
        let next = epoch
            .rsplit_once('-')
            .and_then(|(_, suffix)| suffix.parse::<u64>().ok())
            .unwrap_or(0)
            + 1;
        *epoch = format!("network-epoch-{next}");
        epoch.clone()
    }

    /// Logs what a node holds when it changes, and the progress of a download now and then.
    async fn note_holdings(&self, heartbeat: &Heartbeat) {
        if heartbeat.holdings.is_empty() {
            return;
        }
        let mut seen = self.holdings.lock().await;
        let fresh = match seen.get(&heartbeat.node_id) {
            Some((last, logged)) => {
                holdings_kind(last) != holdings_kind(&heartbeat.holdings)
                    || (*last != heartbeat.holdings && logged.elapsed() >= HOLDINGS_LOG_EVERY)
            }
            None => true,
        };
        if fresh {
            println!("{}: {}", heartbeat.node_id.0, heartbeat.holdings);
            seen.insert(
                heartbeat.node_id.clone(),
                (heartbeat.holdings.clone(), Instant::now()),
            );
        } else if let Some((last, _)) = seen.get_mut(&heartbeat.node_id) {
            // logged now and then, but `bitty cluster nodes` shows what holds now
            last.clone_from(&heartbeat.holdings);
        }
    }

    async fn epoch(&self) -> String {
        self.topology_epoch.lock().await.clone()
    }

    /// Logs who is being refused: once when it starts, then the count every minute.
    fn note_refused(&self, key: &str) {
        let mut refused = self.refused.lock().unwrap_or_else(|err| err.into_inner());
        let (since, count) = refused
            .entry(key.to_string())
            .or_insert_with(|| (Instant::now(), 0));
        *count += 1;
        if *count == 1 {
            println!("rate limit: refusing requests from {key}");
        } else if since.elapsed() >= REFUSED_LOG_EVERY {
            println!(
                "rate limit: refused {count} requests from {key} in the last {}s",
                since.elapsed().as_secs()
            );
            *since = Instant::now();
            *count = 0;
        }
    }

    fn authorize_status<T>(&self, request: &Request<T>) -> Option<Status> {
        let key = rate_key(request);
        if self.rate_limiter.check_key(&key).is_err() {
            self.note_refused(&key);
            return Some(Status::resource_exhausted(
                "coordinator rate limit exceeded",
            ));
        }
        self.authorize_token(request)
    }

    /// The token alone, for the heartbeats and registrations of the nodes: they come at a
    /// pace the nodes set themselves, and refusing them takes the whole network down.
    fn authorize_token<T>(&self, request: &Request<T>) -> Option<Status> {
        let token = request
            .metadata()
            .get(BITTY_TOKEN_HEADER)
            .and_then(|value| value.to_str().ok());
        if self.auth_mode.accepts(token, request.remote_addr()) {
            None
        } else {
            Some(Status::unauthenticated("missing or invalid x-bitty-token"))
        }
    }

    #[cfg(test)]
    async fn reference_generate_tokens(
        &self,
        request: ProtoGenerateRequest,
    ) -> Result<Vec<ProtoTokenOutput>, Status> {
        let assignments = self.current_assignments().await?;
        let max_new_tokens = request.max_new_tokens.max(1);
        let request_id = if request.request_id.is_empty() {
            "network-generate".to_string()
        } else {
            request.request_id
        };
        let mut prompt_tokens = request.prompt_tokens;
        if prompt_tokens.is_empty() {
            prompt_tokens = request.prompt.bytes().map(u32::from).collect();
        }
        if prompt_tokens.is_empty() {
            prompt_tokens.push(0);
        }

        let executor = LowBitReferenceExecutor;
        let mut outputs = Vec::with_capacity(max_new_tokens as usize);
        let mut history = prompt_tokens;
        for token_position in 0..max_new_tokens {
            let started = Instant::now();
            let payload = history
                .iter()
                .flat_map(|token| token.to_le_bytes())
                .collect::<Vec<_>>();
            let mut activation = ActivationTensor::new(
                request_id.clone(),
                token_position,
                0,
                0,
                vec![history.len() as u32],
                ActivationDType::Fp16,
                payload,
            );

            for assignment in &assignments {
                activation = executor
                    .execute_range(&assignment.range, activation)
                    .await
                    .map_err(|err| Status::internal(err.to_string()))?;
            }

            let token_id = activation
                .payload
                .chunks_exact(4)
                .last()
                .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .unwrap_or(token_position)
                % 32_000;
            history.push(token_id);
            outputs.push(ProtoTokenOutput {
                request_id: request_id.clone(),
                token_position,
                token_id,
                text: format!("<token:{token_id}>"),
                finished: token_position + 1 == max_new_tokens,
                log_prob: 0.0,
                gen_latency_us: started.elapsed().as_micros() as u64,
            });
        }

        Ok(outputs)
    }

    /// The endpoints the workers use to reach each other, in the order of the layers, or
    /// `None` when the tokens have to go through the coordinator.
    async fn chain_route(
        &self,
        assignments: &[bitty_protocol::LayerAssignment],
    ) -> Option<Vec<String>> {
        if !chain_wanted() || assignments.len() < 2 {
            return None;
        }
        let epoch = self.epoch().await;
        if self.chain_broken.lock().await.as_deref() == Some(epoch.as_str()) {
            return None;
        }
        let chain = self
            .route_times
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .chain_next(&epoch);
        if !chain {
            return None;
        }
        let registry = self.registry.lock().await;
        let mut route = Vec::with_capacity(assignments.len());
        for assignment in assignments {
            let endpoint = registry.profile(&assignment.node_id)?.worker_endpoint;
            // the worker beside an iroh coordinator is reached on the loopback address,
            // which is another machine for everybody else: they get the iroh address
            let endpoint = match &self.iroh_endpoint {
                Some(iroh) if is_loopback_endpoint(&endpoint) => {
                    bitty_protocol::iroh_transport::iroh_uri(
                        iroh.id(),
                        self.cluster_token.as_deref().unwrap_or_default(),
                    )
                }
                _ => endpoint,
            };
            route.push(endpoint);
        }
        Some(route)
    }

    /// The worker a token enters the chain by, and the one that keeps its result.
    fn chain_ends(
        worker_clients: &mut [WorkerRpcClient],
    ) -> Result<(&mut WorkerRpcClient, &mut WorkerRpcClient), Status> {
        let (first, rest) = worker_clients
            .split_first_mut()
            .ok_or_else(|| Status::failed_precondition("no workers registered"))?;
        let last = rest
            .last_mut()
            .ok_or_else(|| Status::failed_precondition("a chain needs two workers"))?;
        Ok((first, last))
    }

    /// Hands a token to the first worker of the chain. It comes back as soon as the worker
    /// has it: the workers do their steps in the order they got them.
    async fn chain_send(
        first: &mut WorkerRpcClient,
        route: &[String],
        activation: &ActivationTensor,
    ) -> Result<(), Status> {
        first
            .forward_chain(ChainStep {
                activation: Some(ProtoActivationTensor::from(activation)),
                route: route[1..].to_vec(),
                error: String::new(),
                hop_micros: Vec::new(),
                cancel: false,
                ..Default::default()
            })
            .await
    }

    /// Takes a guess back from every worker: the ones that have not started it never will,
    /// the one that is working on it stops, the ones that finished it are told with the
    /// next token to go back.
    async fn chain_take_back(worker_clients: &mut [WorkerRpcClient], request_id: &str, step: u32) {
        let activation = ActivationTensor::new(
            request_id.to_string(),
            step,
            0,
            0,
            vec![0],
            ActivationDType::Tokens,
            Vec::new(),
        );
        futures::future::join_all(worker_clients.iter_mut().map(|client| {
            client.forward_chain(ChainStep {
                activation: Some(ProtoActivationTensor::from(&activation)),
                route: Vec::new(),
                error: String::new(),
                hop_micros: Vec::new(),
                cancel: true,
                ..Default::default()
            })
        }))
        .await;
    }

    /// Waits on the last worker for the result of a step, with the time each worker spent
    /// on its layers.
    async fn chain_wait(
        last: &mut WorkerRpcClient,
        request_id: &str,
        step: u32,
    ) -> Result<(ActivationTensor, Vec<u64>, Vec<u64>, Vec<String>), Status> {
        let limit = chain_timeout();
        let result = tokio::time::timeout(limit, last.await_chain_result(request_id, step))
            .await
            .unwrap_or_else(|_| {
                Err(Status::deadline_exceeded(format!(
                    "no answer from the workers in {} seconds",
                    limit.as_secs()
                )))
            })?;
        if !result.error.is_empty() {
            return Err(Status::internal(result.error));
        }
        let output = result
            .activation
            .ok_or_else(|| Status::internal("the last worker returned no result"))?;
        let output =
            ActivationTensor::try_from(output).map_err(|err| Status::internal(err.to_string()))?;
        Ok((output, result.hop_micros, result.send_micros, result.links))
    }

    async fn remote_generate_tokens(
        &self,
        request: ProtoGenerateRequest,
        sender: Option<mpsc::Sender<Result<ProtoTokenOutput, Status>>>,
    ) -> Result<Vec<ProtoTokenOutput>, Status> {
        let assignments = self.current_assignments().await?;
        if assignments.is_empty() {
            return Err(Status::failed_precondition("no workers registered"));
        }
        let model_path = self
            .model_path
            .as_ref()
            .ok_or_else(|| Status::failed_precondition("coordinator has no --model path"))?;
        let max_new_tokens = request.max_new_tokens.max(1);
        let request_id = if request.request_id.is_empty() {
            "network-generate".to_string()
        } else {
            request.request_id
        };
        let codec = self.text_codec(model_path).await?;
        let text_error =
            |err: bitty_inference::StageProcessError| Status::internal(err.to_string());
        // A conversation the workers already hold goes on from where they stopped: the text
        // so far, then the end of the last answer and the new message, of which only what
        // they do not hold is read.
        let conversation = request.conversation.trim().to_string();
        let mut resume = if conversation.is_empty() {
            None
        } else {
            self.conversations
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .remove(&conversation)
        };
        let mut current_input = if let Some(kept) = &resume {
            let mut tokens = kept.tokens.clone();
            tokens.extend(
                codec
                    .next_turn_tokens(&request.prompt, request.thinking)
                    .map_err(text_error)?,
            );
            tokens
        } else if !request.prompt_tokens.is_empty() {
            request.prompt_tokens
        } else if !request.messages.is_empty() {
            let bytes: usize = request.messages.iter().map(|m| m.content.len()).sum();
            if bytes > bitty_protocol::validation::MAX_PROMPT_BYTES {
                return Err(Status::invalid_argument(format!(
                    "the conversation exceeds {} bytes",
                    bitty_protocol::validation::MAX_PROMPT_BYTES
                )));
            }
            let messages: Vec<(&str, &str)> = request
                .messages
                .iter()
                .map(|message| (message.role.as_str(), message.content.as_str()))
                .collect();
            codec
                .chat_tokens(&messages, request.thinking)
                .map_err(text_error)?
        } else if request.raw {
            codec.tokenize(&request.prompt).map_err(text_error)?
        } else {
            codec
                .chat_tokens(&[("user", request.prompt.as_str())], request.thinking)
                .map_err(text_error)?
        };
        if current_input.is_empty() {
            return Err(Status::invalid_argument("the prompt is empty"));
        }
        // 0 asks for the whole answer: it ends where the model ends it, or where the context
        // of a request is full
        let max_new_tokens = if request.max_new_tokens == 0 {
            answer_room(current_input.len())
        } else {
            max_new_tokens
        };
        let mut sampler = Sampler::new(SamplingOptions {
            temperature: request.temperature,
            top_k: if request.top_k == 0 {
                DEFAULT_TOP_K
            } else {
                request.top_k
            },
            top_p: if request.top_p <= 0.0 {
                DEFAULT_TOP_P
            } else {
                request.top_p
            },
            seed: request.seed,
        });
        let mut text = TextStream::default();

        let mut worker_clients = self.prepare_workers(&assignments, model_path).await?;
        // the leader finishes every token: the last layers send their hidden state
        let head_here = assignments
            .last()
            .is_some_and(|assignment| assignment.range.head_elsewhere);
        if head_here {
            self.open_head(model_path).await?;
        }
        let mut head_micros = 0u64;

        let _running = RunningRequest::start(&self.requests_running);
        let mut route = self.chain_route(&assignments).await;
        // the name the workers know the request by; it changes when the request starts again
        let mut run_id = resume
            .as_ref()
            .map_or_else(|| request_id.clone(), |kept| kept.run_id.clone());

        let mut outputs = Vec::with_capacity(max_new_tokens as usize);
        let mut failure = None;
        // prompt excluded, BITTY_TIMING=1 prints them: the time of each worker (its own
        // count when the workers pass the token on, else the wait of the coordinator for
        // it), and the whole time of the tokens
        let mut hop_micros = vec![0u64; worker_clients.len()];
        // what each worker took to hand a step to the next one, as they tell it a step
        // late: the prompt, then the sum and count of the passes after it, and the links
        let mut prompt_sends: Vec<u64> = Vec::new();
        let mut send_totals = vec![(0u64, 0u32); worker_clients.len().saturating_sub(1)];
        let mut send_links = vec![String::new(); worker_clients.len().saturating_sub(1)];
        let mut token_micros = 0u64;
        let generation_started = Instant::now();
        // Speculative decoding: a small model guesses the next tokens, the workers run the
        // last certain token and the guesses in one pass and answer for each of them. The
        // guesses are kept as long as the model chooses the same token; at the first other
        // one the workers go back. The text is the one the model would have written alone.
        //
        // The pipeline is the other way to use the draft: its guess for the next token
        // goes out right behind every token, as a pass of its own. While the last worker
        // still works on the token, the first one already works on the guess. A right
        // guess is half done when its turn comes; a wrong one is taken back.
        // not in a kept conversation: a guess still on its way at the end would be in the
        // state the workers keep
        let pipeline = (request.pipeline || pipeline_wanted())
            && request.draft_tokens >= 0
            && worker_clients.len() > 1
            && conversation.is_empty();
        let (mut draft, draft_tokens) = self
            .draft_for(
                if pipeline {
                    request.draft_tokens.max(1)
                } else {
                    request.draft_tokens
                },
                codec.vocab_size(),
            )
            .await;
        // the step of the guess that is on its way through the workers
        let mut flying: Option<u32> = None;
        // BITTY_TIMING=2: one line for every pass
        let trace = std::env::var("BITTY_TIMING").is_ok_and(|value| value.trim() == "2");
        let mut trace_lines = Vec::new();
        // the whole text: the prompt and every token chosen so far
        let mut text_tokens = std::mem::take(&mut current_input);
        let prompt_len = text_tokens.len();
        // Guesses taken from text: the request itself and the answers given before. They
        // cost nothing to make, so they come before the draft model. `--no-draft` turns
        // every guess off.
        let guess_mode = if request.draft_tokens < 0 || pipeline {
            GuessCacheMode::Off
        } else {
            guess_cache_mode()
        };
        if guess_mode == GuessCacheMode::All {
            self.open_guess_history(model_path, codec.vocab_size());
        }
        let take_back_limit = StageOptions::from_env().rollback as usize;
        // how the hidden states of this request go between the workers: the request says,
        // or the leader's BITTY_WIRE, or q3 (a fifth of f16, with sentences that hold); every
        // worker answers the way it was sent to
        let wire = if request.wire.is_empty() {
            std::env::var("BITTY_WIRE")
                .map(|value| value.trim().to_string())
                .ok()
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| DEFAULT_WIRE.to_string())
        } else {
            request.wire.clone()
        };
        let (mut text_guessed, mut text_kept) = (0usize, 0usize);
        // The MTP head of the final stage guesses the tokens after each pass, from the state
        // the model ends in: the next pass checks them along with its token. They hold only
        // when the token chosen is the one the head took for granted.
        let mtp_want = if request.draft_tokens < 0 || pipeline {
            0
        } else {
            mtp_guess_count()
        };
        let mut mtp_next: Vec<(u32, f32)> = Vec::new();
        let (mut mtp_guessed, mut mtp_kept) = (0usize, 0usize);
        let mut text_lookup = TextLookup::new();
        let mut request_guesses = RequestGuesses::default();
        // the earlier answers whose guesses were wrong in this request, and how many times
        let mut history_misses: HashMap<u64, u32> = HashMap::new();
        // the times of the passes belong to this plan of the ring
        let plan_key = assignments
            .iter()
            .map(|assignment| {
                format!(
                    "{} {}..{}",
                    assignment.node_id.0,
                    assignment.range.start_layer,
                    assignment.range.end_layer_exclusive
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        self.tuning().follow_plan(&plan_key);
        // a conversation kept on another plan is read again from its start
        if resume.as_ref().is_some_and(|kept| kept.plan != plan_key) {
            println!("bitty-coordinator: the plan changed since the conversation was kept: it is read again");
            for client in &mut worker_clients {
                let _ = client
                    .cleanup(bitty_protocol::pb::CleanupRequest {
                        request_id: run_id.clone(),
                    })
                    .await;
            }
            resume = None;
            run_id = request_id.clone();
        }
        // how many of them the workers hold
        let mut fed = resume.as_ref().map_or(0, |kept| kept.held);
        // the workers hold guesses after `fed` that were wrong
        let mut rewind = resume.as_ref().is_some_and(|kept| kept.rewind);
        let (mut guessed, mut kept) = (0usize, 0usize);
        let mut first_pass_tokens = 0usize;
        // the passes of a kept conversation go on from its last number
        let mut first_step = resume.as_ref().map_or(0, |kept| kept.next_step);
        let mut step = first_step;
        if let Some(kept) = &resume {
            println!(
                "bitty-coordinator: the conversation goes on: {} tokens held, {} to read",
                kept.held,
                text_tokens.len() - kept.held
            );
        }
        let mut produced = 0u32;
        'passes: while produced < max_new_tokens {
            let started = Instant::now();
            let pending = text_tokens[fed..].to_vec();
            let text_before_pass = text_tokens.len();
            let mut guesses = Vec::new();
            let mut guess_source = "";
            // the earlier answer the guesses come from, to count what it saved, and what
            // their chances promised
            let mut history_answer = None;
            let mut history_promised = 0.0;
            let mtp_ready = std::mem::take(&mut mtp_next);
            if pending.len() == 1 && guess_mode != GuessCacheMode::Off {
                let room = (max_new_tokens - produced).saturating_sub(1) as usize;
                let mut count = {
                    let tuning = self.tuning();
                    tuning.best_count(tuning.chance(request_guesses), take_back_limit.min(room))
                };
                // Without guesses the chance is never seen again: now and then a short guess
                // goes out anyway, so that a text that starts to repeat is noticed.
                if count == 0 && step % PROBE_EVERY_PASSES == 0 {
                    count = 2.min(take_back_limit).min(room);
                }
                if let Some(fixed) = fixed_guess_count() {
                    count = fixed.min(take_back_limit).min(room);
                }
                if let Some(found) = text_lookup.propose(&text_tokens, count) {
                    guesses = found;
                    guess_source = "the request";
                } else if guess_mode == GuessCacheMode::All {
                    // As many as pay, from the chance of each: an answer the history holds in
                    // one version is guessed far, one it holds in several that part ways is
                    // guessed up to where they part.
                    let limit = take_back_limit.min(room);
                    let found = self
                        .guess_history
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner())
                        .as_ref()
                        .and_then(|history| {
                            history.propose_avoiding(&text_tokens, limit, &history_misses)
                        });
                    if let Some(found) = found {
                        let tuning = self.tuning();
                        let chances: Vec<f64> = found
                            .chances
                            .iter()
                            .map(|chance| tuning.history_chance(*chance))
                            .collect();
                        let mut count = tuning.best_count_for(&chances, found.tokens.len());
                        if count == 0 && step % PROBE_EVERY_PASSES == 0 {
                            count = 1;
                        }
                        if let Some(fixed) = fixed_guess_count() {
                            count = fixed.min(found.tokens.len());
                        }
                        if count > 0 {
                            guesses = found.tokens[..count].to_vec();
                            history_answer = Some(found.answer);
                            guess_source = "earlier answers";
                            let mut all_right = 1.0;
                            for chance in &found.chances[..count] {
                                all_right *= f64::from(*chance);
                                history_promised += all_right;
                            }
                        }
                    }
                }
            }
            // The head's guesses unless the text offers more: as many as pay on this ring,
            // from the chance of each and what a pass of each size has cost.
            let mut head_promised = 0.0;
            if pending.len() == 1 && !mtp_ready.is_empty() {
                let room = (max_new_tokens - produced).saturating_sub(1) as usize;
                let limit = take_back_limit.min(room).min(mtp_ready.len());
                let mut count = {
                    let tuning = self.tuning();
                    let chances: Vec<f64> = mtp_ready
                        .iter()
                        .map(|(_, probability)| tuning.head_chance(*probability))
                        .collect();
                    tuning.best_count_for(&chances, limit)
                };
                // a pass with one now and then, so the cost of guesses is still measured
                if count == 0 && step % PROBE_EVERY_PASSES == 0 {
                    count = 1.min(limit);
                }
                if let Some(fixed) = fixed_guess_count() {
                    count = fixed.min(limit);
                }
                if count > guesses.len() {
                    guesses = mtp_ready[..count].iter().map(|(token, _)| *token).collect();
                    guess_source = "the MTP head";
                    let mut all_right = 1.0;
                    for (_, probability) in &mtp_ready[..count] {
                        all_right *= f64::from(*probability);
                        head_promised += all_right;
                    }
                }
            }
            // nothing is worth guessing past the end of the text
            if let Some(end) = guesses.iter().position(|token| codec.is_end(*token)) {
                guesses.truncate(end + 1);
            }
            // The workers can only take back tokens of their last pass, and not its first
            // one: a guess goes with one certain token, not with the prompt.
            // The MTP head guesses better than a small model: where it answered, even with
            // guesses not worth sending, the draft is left to the pipeline.
            if let (Some(model), 1, false, true, true) = (
                &draft,
                pending.len(),
                pipeline,
                guesses.is_empty(),
                mtp_ready.is_empty(),
            ) {
                let count =
                    draft_tokens.min((max_new_tokens - produced).saturating_sub(1) as usize);
                let (model, codec) = (model.clone(), codec.clone());
                let (request, text) = (request_id.clone(), text_tokens.clone());
                let proposed = tokio::task::spawn_blocking(move || {
                    let mut model = model.lock().unwrap_or_else(|poison| poison.into_inner());
                    model.propose(&request, &text, count, |token| codec.is_end(token))
                })
                .await
                .map_err(|err| err.to_string())
                .and_then(|result| result.map_err(|err| err.to_string()));
                match proposed {
                    Ok(tokens) => {
                        guesses = tokens;
                        guess_source = "the draft model";
                    }
                    Err(err) => {
                        eprintln!(
                            "bitty-coordinator: the draft model failed ({err}); the request goes on without it"
                        );
                        draft = None;
                    }
                }
            }
            let payload = pending
                .iter()
                .chain(&guesses)
                .flat_map(|token| token.to_le_bytes())
                .collect::<Vec<_>>();
            let mut activation = ActivationTensor::new(
                run_id.clone(),
                step,
                0,
                0,
                vec![(pending.len() + guesses.len()) as u32],
                ActivationDType::Tokens,
                payload,
            );
            activation.every_row = !guesses.is_empty();
            activation.wire = match guess_wire().filter(|_| !guesses.is_empty() && wire == "q3") {
                Some(lighter) => format!("{wire}/{lighter}"),
                None => wire.clone(),
            };
            activation.mtp_want = mtp_want;
            if rewind {
                activation.rewind_to = fed as u32;
            }

            // A long prompt goes in pieces, one behind the other: the first worker reads the
            // second piece while the next one reads the first, and the bytes of one piece
            // cross the relay while the workers read another. The first piece opens the
            // request; the others have keys no later pass uses. Each piece is where it starts
            // in the text and its tokens, for the head.
            let prompt_parts: Option<Vec<(ActivationTensor, u32, Vec<u32>)>> = prefill_piece()
                .filter(|piece| {
                    step == 0
                        && fed == 0
                        && guesses.is_empty()
                        && route.is_some()
                        && pending.len() >= 2 * piece
                })
                .map(|piece| {
                    pending
                        .chunks(piece)
                        .enumerate()
                        .map(|(index, ids)| {
                            let key = if index == 0 {
                                0
                            } else {
                                PREFILL_KEYS + index as u32
                            };
                            let mut part = ActivationTensor::new(
                                run_id.clone(),
                                key,
                                0,
                                0,
                                vec![ids.len() as u32],
                                ActivationDType::Tokens,
                                ids.iter().flat_map(|token| token.to_le_bytes()).collect(),
                            );
                            part.wire = wire.clone();
                            part.mtp_want = mtp_want;
                            ((part), (index * piece) as u32, ids.to_vec())
                        })
                        .collect()
                });
            // the answers of the pieces before the last, for the head on this machine
            let mut early_parts: Vec<ActivationTensor> = Vec::new();
            if let Some(parts) = &prompt_parts {
                println!(
                    "bitty-coordinator: the prompt of {} tokens goes in {} pieces",
                    pending.len(),
                    parts.len()
                );
            }

            // the token this pass is expected to choose, already sent on as a guess
            let mut ahead = None;
            let mut rode = false;
            let (mut draft_micros, mut wait_micros) = (0u64, 0u64);
            let mut pass_hops = Vec::new();
            let mut pass_sends: Vec<u64> = Vec::new();
            if let Some(endpoints) = &route {
                // a guess that was right is the pass of its token: it went out a pass ago
                let riding = flying.take().is_some();
                rode = riding;
                let result = async {
                    let (first, last) = Self::chain_ends(&mut worker_clients)?;
                    if let Some(parts) = &prompt_parts {
                        for (part, _, _) in parts {
                            Self::chain_send(first, endpoints, part).await?;
                        }
                        let (last_part, early) = parts.split_last().expect("two pieces at least");
                        let wait_started = Instant::now();
                        for (part, _, _) in early {
                            let (output, ..) =
                                Self::chain_wait(last, &run_id, part.token_position).await?;
                            early_parts.push(output);
                        }
                        let result =
                            Self::chain_wait(last, &run_id, last_part.0.token_position).await;
                        wait_micros = wait_started.elapsed().as_micros() as u64;
                        return result;
                    }
                    if !riding {
                        Self::chain_send(first, endpoints, &activation).await?;
                    }
                    // Not behind the prompt: its pass is the one that may start again. And
                    // not when this pass chooses the last token.
                    let model = draft.as_ref().filter(|_| {
                        pipeline && pending.len() == 1 && step > first_step && produced + 1 < max_new_tokens
                    });
                    if let Some(model) = model {
                        let (model, codec) = (model.clone(), codec.clone());
                        let (request, text) = (request_id.clone(), text_tokens.clone());
                        let draft_started = Instant::now();
                        let proposed = tokio::task::spawn_blocking(move || {
                            let mut model =
                                model.lock().unwrap_or_else(|poison| poison.into_inner());
                            let guess = model.propose(&request, &text, 1, |_| false);
                            model.settle(&request, 0);
                            guess.map(|tokens| {
                                tokens.first().copied().filter(|token| !codec.is_end(*token))
                            })
                        })
                        .await;
                        draft_micros = draft_started.elapsed().as_micros() as u64;
                        match proposed {
                            Ok(Ok(Some(token))) => {
                                let mut guess = ActivationTensor::new(
                                    run_id.clone(),
                                    step + 1,
                                    0,
                                    0,
                                    vec![1],
                                    ActivationDType::Tokens,
                                    token.to_le_bytes().to_vec(),
                                );
                                guess.guess = true;
                                guess.wire = wire.clone();
                                Self::chain_send(first, endpoints, &guess).await?;
                                flying = Some(step + 1);
                                ahead = Some(token);
                            }
                            // the end of the text needs no pass
                            Ok(Ok(None)) => {}
                            Ok(Err(err)) => eprintln!(
                                "bitty-coordinator: the draft model failed ({err}); this token goes without a guess"
                            ),
                            Err(err) => eprintln!(
                                "bitty-coordinator: the draft model failed ({err}); this token goes without a guess"
                            ),
                        }
                    }
                    let wait_started = Instant::now();
                    let result = Self::chain_wait(last, &run_id, step).await;
                    wait_micros = wait_started.elapsed().as_micros() as u64;
                    result
                }
                .await;
                match result {
                    Ok((output, micros, sends, links)) => {
                        if trace {
                            pass_hops = micros.clone();
                            pass_sends = sends.clone();
                        }
                        for (slot, link) in send_links.iter_mut().zip(&links) {
                            if !link.is_empty() {
                                *slot = link.clone();
                            }
                        }
                        if step == first_step + 1 {
                            prompt_sends = sends.clone();
                        } else if step > first_step + 1 {
                            for (total, micros) in send_totals.iter_mut().zip(&sends) {
                                if *micros > 0 {
                                    total.0 += micros;
                                    total.1 += 1;
                                }
                            }
                        }
                        if step > first_step {
                            for (total, micros) in hop_micros.iter_mut().zip(micros) {
                                *total += micros;
                            }
                        }
                        activation = output;
                    }
                    // Nothing has been produced yet and no worker is still busy, so the
                    // request can start again the old way. After a timeout a worker may
                    // still be busy, and later in the text the workers hold a state
                    // that cannot be replayed.
                    // the workers no longer hold the conversation (a restart, or a session
                    // pushed out by others): it is read again from its start
                    Err(err)
                        if first_step > 0 && step == first_step && lost_state(err.message()) =>
                    {
                        println!(
                            "bitty-coordinator: the workers no longer hold the conversation ({}); it is read again",
                            err.message()
                        );
                        for client in &mut worker_clients {
                            let _ = client
                                .cleanup(bitty_protocol::pb::CleanupRequest {
                                    request_id: run_id.clone(),
                                })
                                .await;
                        }
                        run_id = format!("{request_id}-again");
                        fed = 0;
                        rewind = false;
                        step = 0;
                        first_step = 0;
                        resume = None;
                        continue;
                    }
                    Err(err) if step == 0 && err.code() != tonic::Code::DeadlineExceeded => {
                        eprintln!(
                            "bitty-coordinator: the workers could not pass the token to each other ({}); every worker answers the coordinator until the cluster changes",
                            bitty_protocol::worker_client::status_text(&err)
                        );
                        *self.chain_broken.lock().await = Some(self.epoch().await);
                        route = None;
                        // a worker may still hold, or still be about to build, the state
                        // of the failed attempt: the new one must not meet it
                        for client in &mut worker_clients {
                            let _ = client
                                .cleanup(bitty_protocol::pb::CleanupRequest {
                                    request_id: run_id.clone(),
                                })
                                .await;
                        }
                        run_id = format!("{request_id}-direct");
                        continue;
                    }
                    Err(err) => {
                        failure = Some(err);
                        break;
                    }
                }
            } else {
                for (index, client) in worker_clients.iter_mut().enumerate() {
                    let hop_started = Instant::now();
                    match client.forward_activation(&activation).await {
                        Ok(output) => {
                            if step > first_step {
                                hop_micros[index] += hop_started.elapsed().as_micros() as u64;
                            }
                            activation = output
                        }
                        Err(err) => {
                            failure = Some(err);
                            break;
                        }
                    }
                }
                if failure.is_some() {
                    break;
                }
            }

            if head_here && activation.shape.len() == 2 {
                let head_started = Instant::now();
                // the pieces of the prompt before the last go through the head first, in order
                let mut head_failed = None;
                if let Some(parts) = &prompt_parts {
                    for ((_, position, ids), output) in parts.iter().zip(&early_parts) {
                        if let Err(err) = self
                            .finish_on_head(&run_id, *position, ids, &[], output, mtp_want)
                            .await
                        {
                            head_failed = Some(err);
                            break;
                        }
                    }
                }
                if let Some(err) = head_failed {
                    failure = Some(err);
                    break;
                }
                let (position, ids) = match prompt_parts.as_ref().and_then(|parts| parts.last()) {
                    Some((_, position, ids)) => (*position, ids.as_slice()),
                    None => (fed as u32, pending.as_slice()),
                };
                match self
                    .finish_on_head(&run_id, position, ids, &guesses, &activation, mtp_want)
                    .await
                {
                    Ok(finished) => activation = finished,
                    Err(err) => {
                        failure = Some(err);
                        break;
                    }
                }
                if step > first_step {
                    head_micros += head_started.elapsed().as_micros() as u64;
                }
            }

            // The final stage answers with the logits of the last token: the best ones, or
            // the whole vocabulary from a worker that was told not to cut them. With guesses
            // in the pass it answers for every token from the last certain one on.
            let rows = match activation.dtype {
                ActivationDType::TopLogitRows => {
                    bitty_inference::sampling::decode_top_logit_rows(&activation.payload)
                }
                ActivationDType::TopLogits => {
                    bitty_inference::sampling::decode_top_logits(&activation.payload)
                        .map(|row| vec![row])
                }
                ActivationDType::F32
                    if activation.payload.len() == codec.vocab_size() as usize * 4 =>
                {
                    Some(vec![activation
                        .payload
                        .chunks_exact(4)
                        .enumerate()
                        .map(|(token, chunk)| {
                            let logit =
                                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            (token as u32, logit)
                        })
                        .collect()])
                }
                _ => None,
            };
            let Some(rows) = rows else {
                failure = Some(Status::internal(
                    "the last worker did not return the logits of the model",
                ));
                break;
            };
            // the guesses the head made follow the most likely token of the first row whose
            // guess the model would not have chosen, or of the last row
            let head_row = rows
                .iter()
                .zip(&guesses)
                .take_while(|(row, guess)| most_likely(row) == Some(**guess))
                .count();
            let head_token = rows.get(head_row).and_then(|row| most_likely(row));
            let head_guesses: Vec<(u32, f32)> = std::mem::take(&mut activation.mtp_tokens)
                .into_iter()
                .zip(
                    std::mem::take(&mut activation.mtp_probs)
                        .into_iter()
                        .chain(std::iter::repeat(1.0)),
                )
                .collect();
            if rows.len() != guesses.len() + 1 {
                failure = Some(Status::internal(if guesses.is_empty() {
                    "the last worker returned the logits of the wrong number of tokens"
                } else {
                    "the workers did not check the tokens of the draft model; a worker may run an older build of bitty"
                }));
                break;
            }

            let mut accepted = 0usize;
            let mut done = false;
            for (index, candidates) in rows.into_iter().enumerate() {
                let Some(sampled) = sampler.sample_candidates(candidates) else {
                    failure = Some(Status::internal("the model returned no usable logits"));
                    break 'passes;
                };
                let ended = codec.is_end(sampled.token);
                let finished = ended || produced + 1 == max_new_tokens;
                let mut piece = if ended {
                    String::new()
                } else {
                    match codec.piece(sampled.token) {
                        Ok(bytes) => text.push(&bytes),
                        Err(err) => {
                            failure = Some(text_error(err));
                            break 'passes;
                        }
                    }
                };
                if finished {
                    piece.push_str(&text.finish());
                }
                let token = ProtoTokenOutput {
                    request_id: request_id.clone(),
                    token_position: produced,
                    token_id: sampled.token,
                    text: piece,
                    finished,
                    log_prob: sampled.log_prob,
                    gen_latency_us: started.elapsed().as_micros() as u64,
                };
                produced += 1;
                text_tokens.push(sampled.token);
                if let Some(sender) = &sender {
                    if sender.send(Ok(token.clone())).await.is_err() {
                        break 'passes;
                    }
                }
                outputs.push(token);
                if finished {
                    done = true;
                    break;
                }
                // the guess was the model's own choice: the next row holds what follows it
                if guesses.get(index) == Some(&sampled.token) {
                    accepted += 1;
                } else {
                    break;
                }
            }
            if step > first_step {
                token_micros += started.elapsed().as_micros() as u64;
            } else {
                first_pass_tokens = outputs.len();
            }
            fed += pending.len() + accepted;
            if !done && accepted == head_row && head_token == text_tokens.last().copied() {
                mtp_next = head_guesses;
            }
            text_lookup.advance(text_tokens.len() - text_before_pass);
            rewind = accepted < guesses.len();
            guessed += guesses.len();
            kept += accepted;
            let checked = (accepted, guesses.len());
            if let (Some(answer), "earlier answers") = (history_answer, guess_source) {
                if let Some(history) = self
                    .guess_history
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .as_mut()
                {
                    history.credit(answer, accepted);
                }
                if !done && accepted < guesses.len() {
                    *history_misses.entry(answer).or_default() += 1;
                }
            }
            if guess_source == "the MTP head" {
                mtp_guessed += guesses.len();
                mtp_kept += accepted;
                let mut tuning = self.tuning();
                if !done {
                    tuning.record_head(head_promised, accepted);
                }
                if step > first_step {
                    tuning.record_pass(guesses.len(), started.elapsed().as_secs_f64() * 1000.0);
                }
            } else if guess_source == "earlier answers" {
                text_guessed += guesses.len();
                text_kept += accepted;
                let mut tuning = self.tuning();
                if !done {
                    tuning.record_history(history_promised, accepted);
                }
                if step > first_step {
                    tuning.record_pass(guesses.len(), started.elapsed().as_secs_f64() * 1000.0);
                }
            } else if guess_source != "the draft model" {
                text_guessed += guesses.len();
                text_kept += accepted;
                // A pass with the last token stopped at the end, not at a wrong guess. The
                // prompt and the passes with the draft model cost something else.
                let mut tuning = self.tuning();
                if !done && !guesses.is_empty() {
                    request_guesses.record(guesses.len(), accepted);
                    tuning.record_outcome(guesses.len(), accepted);
                }
                if step > first_step && (guess_mode != GuessCacheMode::Off || mtp_want > 0) {
                    tuning.record_pass(guesses.len(), started.elapsed().as_secs_f64() * 1000.0);
                }
            }
            if let (Some(model), "the draft model") = (&draft, guess_source) {
                model
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .settle(&request_id, accepted);
            }
            let pass_micros = started.elapsed().as_micros() as u64;
            let pass_step = step;
            step += 1;
            let mut guess_fate = "no guess";
            let mut take_back_micros = 0u64;
            if let (Some(token), false) = (ahead, done) {
                guessed += 1;
                if text_tokens.last() == Some(&token) {
                    // the next pass is the guess: it has the number this one is given now
                    kept += 1;
                    guess_fate = "guess right";
                } else {
                    if let Some(step) = flying.take() {
                        let take_back_started = Instant::now();
                        Self::chain_take_back(&mut worker_clients, &run_id, step).await;
                        take_back_micros = take_back_started.elapsed().as_micros() as u64;
                    }
                    rewind = true;
                    step += 1;
                    guess_fate = "guess wrong";
                }
            }
            if trace {
                let ms = |micros: u64| micros as f64 / 1000.0;
                let hops: Vec<String> = pass_hops
                    .iter()
                    .map(|micros| format!("{:.0}", ms(*micros)))
                    .collect();
                let checked = if checked.1 > 0 {
                    format!(
                        ", {} of {} guesses from {guess_source} kept",
                        checked.0, checked.1
                    )
                } else {
                    String::new()
                };
                let sends = if pass_sends.is_empty() {
                    String::new()
                } else {
                    format!(
                        ", hand-overs of the pass before [{}]",
                        pass_sends
                            .iter()
                            .map(|micros| format!("{:.0}", ms(*micros)))
                            .collect::<Vec<_>>()
                            .join(" ")
                    )
                };
                trace_lines.push(format!(
                    "pass {pass_step}: {} {:.0} ms, draft {:.0}, wait for the answer {:.0}, workers [{}]{sends}, {guess_fate}, take back {:.0}{checked}",
                    if rode { "rode a guess" } else { "sent" },
                    ms(pass_micros),
                    ms(draft_micros),
                    ms(wait_micros),
                    hops.join(" "),
                    ms(take_back_micros),
                ));
            }
            if done {
                break;
            }
        }
        if let Some(step) = flying {
            Self::chain_take_back(&mut worker_clients, &run_id, step).await;
        }
        if let Some(model) = &draft {
            let (model, request) = (model.clone(), request_id.clone());
            let _ = tokio::task::spawn_blocking(move || {
                model
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .end(&request)
            })
            .await;
        }

        {
            let mut rtts = self
                .link_rtts
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            for (assignment, client) in assignments.iter().zip(&worker_clients) {
                if let Some(rtt) = client.link_rtt_ms() {
                    rtts.insert(assignment.node_id.clone(), rtt);
                }
            }
        }
        // A conversation that went well is kept: its text, and where the workers are in it.
        // The least recently used goes past the limit, and one nobody went on with for long.
        let keep = !conversation.is_empty() && failure.is_none();
        let mut dropped = Vec::new();
        if keep {
            let mut tokens = text_tokens.clone();
            // the next turn starts with the end of this answer, in the template's words
            if tokens.last().is_some_and(|token| codec.is_end(*token)) {
                tokens.pop();
            }
            let held = fed.min(tokens.len());
            let mut kept_conversations = self
                .conversations
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            kept_conversations.insert(
                conversation.clone(),
                KeptConversation {
                    run_id: run_id.clone(),
                    tokens,
                    held,
                    rewind: rewind || held < fed,
                    next_step: step + 1,
                    plan: plan_key.clone(),
                    used: Instant::now(),
                },
            );
            kept_conversations.retain(|_, kept| {
                let fresh = kept.used.elapsed() < CONVERSATION_IDLE;
                if !fresh {
                    dropped.push(kept.run_id.clone());
                }
                fresh
            });
            while kept_conversations.len() > kept_conversation_limit() {
                let Some(oldest) = kept_conversations
                    .iter()
                    .min_by_key(|(_, kept)| kept.used)
                    .map(|(name, _)| name.clone())
                else {
                    break;
                };
                if let Some(kept) = kept_conversations.remove(&oldest) {
                    dropped.push(kept.run_id);
                }
            }
        } else if let Some(mut kept) = resume.take() {
            // A turn that failed loses its message, not the conversation: the next one reads
            // the text so far again, since the workers may hold part of this turn.
            kept.plan.clear();
            kept.used = Instant::now();
            self.conversations
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .insert(conversation.clone(), kept);
        }
        for old in &dropped {
            for client in &mut worker_clients {
                let _ = client
                    .cleanup(bitty_protocol::pb::CleanupRequest {
                        request_id: old.clone(),
                    })
                    .await;
            }
        }
        if head_here && !dropped.is_empty() {
            let (head, dropped) = (self.head.clone(), dropped.clone());
            let _ = tokio::task::spawn_blocking(move || {
                if let Some(head) = head
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .as_mut()
                {
                    for old in &dropped {
                        head.end(old);
                    }
                }
            })
            .await;
        }

        if head_here && !keep {
            let (head, request) = (self.head.clone(), run_id.clone());
            let _ = tokio::task::spawn_blocking(move || {
                if let Some(head) = head
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .as_mut()
                {
                    head.end(&request);
                }
            })
            .await;
        }

        if guess_mode == GuessCacheMode::All && text_tokens.len() > prompt_len {
            if request_id != WARM_UP_REQUEST {
                self.remember_answer(&text_tokens[..prompt_len], &text_tokens[prompt_len..])
                    .await;
            }
        }

        for line in &trace_lines {
            println!("{line}");
        }
        if request_id != WARM_UP_REQUEST {
            let epoch = self.epoch().await;
            self.route_times
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .note(
                    &epoch,
                    route.is_some(),
                    (step - first_step) as u32,
                    token_micros,
                );
        }
        if std::env::var_os("BITTY_TIMING").is_some() && outputs.len() > first_pass_tokens {
            let steps = (outputs.len() - first_pass_tokens) as f64;
            let hops: Vec<String> = assignments
                .iter()
                .zip(&hop_micros)
                .map(|(assignment, micros)| {
                    format!(
                        "{} {}..{} {:.1}",
                        assignment.node_id.0,
                        assignment.range.start_layer,
                        assignment.range.end_layer_exclusive,
                        *micros as f64 / steps / 1000.0
                    )
                })
                .collect();
            let in_hops = hop_micros.iter().sum::<u64>() as f64 / steps / 1000.0;
            let hops = if head_here {
                let mut hops = hops;
                hops.push(format!(
                    "head on the leader {:.1}",
                    head_micros as f64 / steps / 1000.0
                ));
                hops
            } else {
                hops
            };
            println!(
                "timing ({}): {} tokens in {:.1}s, {} passes, {} of {} draft tokens kept ({} of {} taken from text, {} of {} from the MTP head); ms per token after the first pass: {:.1}, of which workers {:.1} [{}]",
                if route.is_some() {
                    "worker to worker"
                } else {
                    "through the coordinator"
                },
                outputs.len(),
                generation_started.elapsed().as_secs_f64(),
                step - first_step,
                kept,
                guessed,
                text_kept,
                text_guessed,
                mtp_kept,
                mtp_guessed,
                token_micros as f64 / steps / 1000.0,
                in_hops,
                hops.join(", ")
            );
            if send_totals.iter().any(|(_, count)| *count > 0) || !prompt_sends.is_empty() {
                let links: Vec<String> = assignments
                    .windows(2)
                    .zip(send_totals.iter().zip(&send_links))
                    .enumerate()
                    .map(|(index, (pair, ((total, count), link)))| {
                        let prompt = prompt_sends
                            .get(index)
                            .map(|micros| format!(", the prompt {:.0}", *micros as f64 / 1000.0))
                            .unwrap_or_default();
                        format!(
                            "{} to {} ({}): {:.0}{prompt}",
                            pair[0].node_id.0,
                            pair[1].node_id.0,
                            if link.is_empty() { "?" } else { link },
                            *total as f64 / f64::from((*count).max(1)) / 1000.0
                        )
                    })
                    .collect();
                let last_link = worker_clients
                    .last()
                    .map(|client| client.link_summary())
                    .filter(|link| !link.is_empty())
                    .unwrap_or_else(|| "?".to_string());
                println!(
                    "hand-overs, ms per pass: {}; the last worker answers the leader over {last_link}",
                    links.join(", ")
                );
            }
            if guess_mode != GuessCacheMode::Off || mtp_want > 0 {
                println!("guesses: {}", self.tuning().summary());
            }
        }

        for client in &mut worker_clients {
            if !keep {
                let _ = client
                    .cleanup(bitty_protocol::pb::CleanupRequest {
                        request_id: run_id.clone(),
                    })
                    .await;
            }
            if run_id != request_id && !(keep && resume.is_some()) {
                let _ = client
                    .cleanup(bitty_protocol::pb::CleanupRequest {
                        request_id: request_id.clone(),
                    })
                    .await;
            }
        }

        match failure {
            Some(status) => Err(status),
            None => Ok(outputs),
        }
    }

    fn tuning(&self) -> std::sync::MutexGuard<'_, GuessTuning> {
        self.guess_tuning
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Opens the history of answers on the first request that wants it.
    fn open_guess_history(&self, model: &Path, vocab_size: u32) {
        let mut slot = self
            .guess_history
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if slot.is_some() {
            return;
        }
        let history = match &self.guess_dir {
            Some(dir) => GuessHistory::open(dir.join(history_file_name(model, vocab_size))),
            None => GuessHistory::new(1 << 20),
        };
        if !history.is_empty() {
            println!(
                "bitty-coordinator: {} tokens of earlier answers to guess from",
                history.len()
            );
        }
        *slot = Some(history);
    }

    /// Adds an answer to the history and writes it to disk, off the async threads.
    async fn remember_answer(&self, prompt: &[u32], answer: &[u32]) {
        let (history, prompt, answer) =
            (self.guess_history.clone(), prompt.to_vec(), answer.to_vec());
        let saved = tokio::task::spawn_blocking(move || {
            let mut history = history.lock().unwrap_or_else(|poison| poison.into_inner());
            let Some(history) = history.as_mut() else {
                return Ok(());
            };
            history.add(&prompt, &answer);
            history.save()
        })
        .await;
        if let Ok(Err(err)) = saved {
            eprintln!("bitty-coordinator: the answers to guess from were not saved: {err}");
        }
    }

    /// The draft model and how many tokens it guesses for one pass, or `None` when the
    /// request goes without. `wanted` comes with the request: negative for no draft, 0 for the
    /// default. The workers cannot take back more tokens than their engines keep copies for.
    async fn draft_for(&self, wanted: i32, vocab_size: u32) -> (Option<SharedDraft>, usize) {
        let asked = match wanted {
            wanted if wanted < 0 => 0,
            0 => default_draft_tokens(),
            wanted => wanted as usize,
        };
        let tokens = asked.min(StageOptions::from_env().rollback as usize);
        if tokens < asked {
            println!(
                "a draft of {asked} was asked for, the engines take back {tokens} tokens at most (BITTY_STAGE_ROLLBACK on every node): drafting {tokens}"
            );
        }
        let Some(path) = self.draft_path.clone() else {
            return (None, 0);
        };
        // the file may still be on its way
        if tokens == 0 || !path.is_file() {
            return (None, 0);
        }
        let mut slot = self.draft.lock().await;
        if let DraftSlot::NotOpened = *slot {
            let opened = tokio::task::spawn_blocking(move || {
                let engine = bitty_inference::find_stage_engine()
                    .ok_or_else(|| "bitty-stage was not found".to_string())?;
                let read = |name: &str| {
                    std::env::var(name)
                        .ok()
                        .and_then(|value| value.trim().parse::<u32>().ok())
                };
                let model = DraftModel::open_placed(
                    &engine,
                    &path,
                    read("BITTY_DRAFT_THREADS").unwrap_or(0),
                    read("BITTY_DRAFT_GPU_LAYERS"),
                )
                .map_err(|err| format!("{}: {err}", path.display()))?;
                if model.vocab_size() != vocab_size {
                    return Err(format!(
                        "{} has {} tokens in its vocabulary, the model has {vocab_size}",
                        path.display(),
                        model.vocab_size()
                    ));
                }
                Ok(model)
            })
            .await
            .map_err(|err| err.to_string())
            .and_then(|result| result);
            *slot = match opened {
                Ok(model) => {
                    println!("bitty-coordinator: draft model loaded, {tokens} tokens for one pass");
                    DraftSlot::Open(Arc::new(std::sync::Mutex::new(model)))
                }
                Err(err) => {
                    eprintln!("bitty-coordinator: no draft model: {err}");
                    DraftSlot::Unusable
                }
            };
        }
        match &*slot {
            DraftSlot::Open(model) => (Some(model.clone()), tokens),
            _ => (None, 0),
        }
    }

    /// The vocabulary of the model, opened on first use. Text is handled here, on the machine
    /// that takes the request: workers only see token ids and hidden states.
    async fn text_codec(&self, model_path: &std::path::Path) -> Result<Arc<TextCodec>, Status> {
        let mut slot = self.text_codec.lock().await;
        if let Some(codec) = slot.as_ref() {
            return Ok(codec.clone());
        }
        let path = model_path.to_path_buf();
        let codec = tokio::task::spawn_blocking(move || TextCodec::open(&path))
            .await
            .map_err(|err| Status::internal(err.to_string()))?
            .map_err(|err| {
                Status::failed_precondition(format!(
                    "cannot open the vocabulary of {}: {err}",
                    model_path.display()
                ))
            })?;
        let codec = Arc::new(codec);
        *slot = Some(codec.clone());
        Ok(codec)
    }

    async fn worker_client(&self, endpoint: &str) -> Result<WorkerRpcClient, Status> {
        connect_worker(
            endpoint,
            self.iroh_endpoint.clone(),
            self.cluster_token.clone(),
        )
        .await
    }
}

#[tonic::async_trait]
impl CoordinatorService for NetworkCoordinator {
    type GenerateStream =
        Pin<Box<dyn futures::Stream<Item = Result<ProtoTokenOutput, Status>> + Send + 'static>>;
    type StreamTokensStream =
        Pin<Box<dyn futures::Stream<Item = Result<ProtoTokenOutput, Status>> + Send + 'static>>;

    async fn register_worker(
        &self,
        request: Request<RegisterWorkerRequest>,
    ) -> Result<Response<RegisterWorkerResponse>, Status> {
        if let Some(status) = self.authorize_token(&request) {
            return Err(status);
        }
        let register = request.into_inner();
        bitty_protocol::validate_register_worker(&register)
            .map_err(|err| Status::invalid_argument(err.to_string()))?;
        let profile = register
            .profile
            .ok_or_else(|| Status::invalid_argument("missing worker profile"))?;
        let mut profile = HardwareProfile::try_from(profile)
            .map_err(|err| Status::invalid_argument(err.to_string()))?;
        if !profile.worker_endpoint.is_empty() {
            validate_worker_endpoint_for_dial(&profile.worker_endpoint)
                .map_err(|err| Status::invalid_argument(err.to_string()))?;
        }
        let node_id = profile.node_id.clone();
        let left_out = left_out_nodes().contains(&node_id.0);
        if left_out {
            profile.layer_eligible = false;
        }
        let about = format!(
            "build={} os={} memory={} MB, free {} MB, disk for layers {} MB, at {}{}",
            if profile.build.is_empty() {
                "unknown"
            } else {
                profile.build.as_str()
            },
            profile.os,
            profile.ram_mb,
            profile.available_ram_mb,
            profile.free_disk_mb,
            // the address of an iroh node carries the token of the cluster: not for the log
            match profile.worker_endpoint.split('?').next() {
                Some(address) if !address.is_empty() => address,
                _ => "no address",
            },
            if left_out {
                ", left out by BITTY_LEAVE_OUT"
            } else {
                ""
            }
        );

        // A node that registers again has restarted and holds no layers: it is told to load.
        let cached = format!("{}@", node_id.0);
        self.shard_cache
            .lock()
            .await
            .retain(|key, _| !key.starts_with(&cached));
        let build = profile.build.clone();
        self.registry.lock().await.register(profile);
        if runs_another_build(OWN_BUILD, &build) {
            let first = self
                .update_asked
                .lock()
                .await
                .insert(node_id.clone(), build.clone())
                .as_deref()
                != Some(build.as_str());
            if first {
                println!(
                    "{node_id} runs build {build}, not the one of the leader: asking it to update"
                );
                self.order(&node_id, "update").await;
            }
        }
        let topology_epoch = self.advance_epoch().await;
        // A network that cannot hold the model yet still takes the node: the next one that
        // joins may be what was missing.
        let assignments = self.current_assignments().await.unwrap_or_default();

        println!(
            "registered worker {node_id} ({about}); active_nodes={} assignments={}",
            self.registry.lock().await.profiles().len(),
            assignments.len()
        );

        Ok(Response::new(RegisterWorkerResponse {
            assignments: assignments.iter().map(Into::into).collect(),
            topology_epoch,
            model: self.model_name.clone().unwrap_or_default(),
            relays: cluster_relays(),
        }))
    }

    async fn heartbeat(
        &self,
        request: Request<HeartbeatRequest>,
    ) -> Result<Response<HeartbeatResponse>, Status> {
        if let Some(status) = self.authorize_token(&request) {
            return Err(status);
        }
        let heartbeat = Heartbeat::from(request.into_inner());
        self.note_holdings(&heartbeat).await;
        self.save_report(&heartbeat);
        let node_id = heartbeat.node_id.clone();
        let measured_peers = !heartbeat.peer_rtts.is_empty();
        let (accepted, peers) = {
            let mut registry = self.registry.lock().await;
            let accepted = registry.heartbeat(heartbeat);
            let peers = if accepted {
                registry.peer_links(&node_id)
            } else {
                Vec::new()
            };
            (accepted, peers)
        };
        let order = if accepted {
            self.next_order(&node_id).await
        } else {
            String::new()
        };
        if accepted && measured_peers {
            self.order_ring_by_links().await;
        }

        Ok(Response::new(HeartbeatResponse {
            accepted,
            topology_epoch: self.epoch().await,
            order,
            relays: cluster_relays(),
            peers,
        }))
    }

    async fn generate(
        &self,
        request: Request<ProtoGenerateRequest>,
    ) -> Result<Response<Self::StreamTokensStream>, Status> {
        if let Some(status) = self.authorize_status(&request) {
            return Err(status);
        }
        let request = request.into_inner();
        bitty_protocol::GenerateRequest::try_from(request.clone())
            .map_err(|err| Status::invalid_argument(err.to_string()))?;
        let coordinator = self.clone();
        let (sender, receiver) = mpsc::channel(8);
        tokio::spawn(async move {
            match coordinator
                .remote_generate_tokens(request, Some(sender.clone()))
                .await
            {
                Ok(tokens) => {
                    let _ = tokens;
                }
                Err(err) => {
                    let _ = sender.send(Err(err)).await;
                }
            }
        });
        let tokens = stream::unfold(receiver, |mut receiver| async {
            receiver.recv().await.map(|item| (item, receiver))
        });

        Ok(Response::new(Box::pin(tokens)))
    }

    async fn stream_tokens(
        &self,
        request: Request<ProtoActivationTensor>,
    ) -> Result<Response<Self::StreamTokensStream>, Status> {
        if let Some(status) = self.authorize_status(&request) {
            return Err(status);
        }
        let activation = request.into_inner();
        let token = ProtoTokenOutput {
            request_id: activation.request_id,
            token_position: activation.token_position,
            token_id: 0,
            text: "<network-token-placeholder>".into(),
            finished: true,
            log_prob: 0.0,
            gen_latency_us: 0,
        };

        Ok(Response::new(Box::pin(stream::iter([Ok(token)]))))
    }

    async fn cluster_status(
        &self,
        request: Request<ClusterStatusRequest>,
    ) -> Result<Response<ClusterStatusResponse>, Status> {
        if let Some(status) = self.authorize_status(&request) {
            return Err(status);
        }
        let assignments = self.current_assignments().await?;
        let (profiles, liveness) = {
            let registry = self.registry.lock().await;
            (registry.profiles(), registry.liveness())
        };
        let holdings = self.holdings.lock().await.clone();
        let mut nodes = liveness
            .into_iter()
            .map(|(node_id, heartbeat_age_secs, health)| NodeState {
                holdings: holdings
                    .get(&node_id)
                    .map(|(holds, _)| holds.clone())
                    .unwrap_or_default(),
                node_id: node_id.0,
                heartbeat_age_secs,
                health: match health {
                    crate::registry::NodeHealth::Healthy => "healthy",
                    crate::registry::NodeHealth::Degraded => "degraded",
                    crate::registry::NodeHealth::MissingHeartbeat => "missing heartbeat",
                }
                .into(),
            })
            .collect::<Vec<_>>();
        nodes.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        let active_workers = profiles.len() as u32;
        let model_path = self
            .model_path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok(Response::new(ClusterStatusResponse {
            leader_id: "local-leader".into(),
            topology_epoch: self.epoch().await,
            active_workers,
            assignments: assignments.iter().map(Into::into).collect(),
            model_ready: !model_path.is_empty(),
            model_path,
            profiles: profiles.iter().map(Into::into).collect(),
            nodes,
        }))
    }
}

#[cfg(test)]
mod update_tests {
    use super::{report_file, runs_another_build};
    use std::path::Path;

    #[test]
    fn files_and_clean_reports_get_their_own_file() {
        let dir = Path::new("/logs");
        assert_eq!(
            report_file(dir, "bitty-1", "files of node bitty-1 build x\n"),
            ("files", dir.join("node-bitty-1-files.log"))
        );
        assert_eq!(
            report_file(dir, "bitty-1", "clean of node bitty-1 build x\n"),
            ("clean", dir.join("node-bitty-1-clean.log"))
        );
        assert_eq!(
            report_file(dir, "bitty-1", "node bitty-1 build x\n"),
            ("logs", dir.join("node-bitty-1.log"))
        );
    }

    #[test]
    fn only_a_released_build_that_differs_is_told_to_update() {
        assert!(runs_another_build(Some("aaa"), "bbb"));
        assert!(!runs_another_build(Some("aaa"), "aaa"));
        assert!(!runs_another_build(Some("aaa"), ""));
        assert!(!runs_another_build(Some("aaa"), "local"));
        assert!(!runs_another_build(None, "bbb"));
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_faster_route_is_kept_and_the_other_tried_now_and_then() {
        let mut times = RouteTimes::default();
        // nothing timed: worker to worker first, then through the coordinator once
        assert!(times.chain_next("e1"));
        times.note("e1", true, 50, 50 * 450_000);
        assert!(!times.chain_next("e1"));
        times.note("e1", false, 50, 50 * 320_000);
        let picks = (0..RouteTimes::TRY_EVERY)
            .map(|_| times.chain_next("e1"))
            .collect::<Vec<_>>();
        assert_eq!(picks.iter().filter(|chain| **chain).count(), 1, "{picks:?}");
        assert!(!picks[0]);
        // a new plan times both again
        assert!(times.chain_next("e2"));
    }

    #[test]
    fn a_short_request_or_one_of_another_plan_is_not_counted() {
        let mut times = RouteTimes::default();
        assert!(times.chain_next("e1"));
        times.note("e1", true, 2, 2 * 450_000);
        times.note("e0", true, 50, 50 * 450_000);
        assert!(times.chain_next("e1"));
    }

    use super::*;

    #[test]
    fn the_whole_answer_fills_what_the_context_leaves() {
        assert_eq!(
            answer_room(100) as usize,
            REQUEST_CONTEXT - 100 - GUESS_ROOM
        );
        assert_eq!(answer_room(REQUEST_CONTEXT), 1);
    }

    #[test]
    fn the_progress_of_a_download_is_not_a_new_state() {
        let early = "holds 0..4; fetching 4..10, 512 MiB so far";
        let later = "holds 0..4; fetching 4..10, 900 MiB so far";
        assert_eq!(holdings_kind(early), holdings_kind(later));
        assert_eq!(holdings_kind(early), "holds 0..4; fetching 4..10");
        assert_ne!(
            holdings_kind(later),
            holdings_kind("holds 0..4; holds 4..10")
        );
    }

    #[test]
    fn a_refusal_carries_what_the_node_has_free() {
        let message =
            "these layers need 6300 MB and this machine can give 2430 MB now: free_memory_mb=2700";
        assert_eq!(number_after(message, "free_memory_mb="), Some(2700));
        assert_eq!(number_after(message, "free_disk_mb="), None);
        assert_eq!(
            number_after("no space: free_disk_mb=812, needed 5000", "free_disk_mb="),
            Some(812)
        );
        assert_eq!(number_after("free_memory_mb=", "free_memory_mb="), None);
    }

    #[test]
    fn loopback_endpoints_are_recognised() {
        assert!(is_loopback_endpoint("127.0.0.1:50061"));
        assert!(is_loopback_endpoint("http://localhost:50061"));
        assert!(is_loopback_endpoint("[::1]:50061"));
        assert!(!is_loopback_endpoint("192.168.1.20:50061"));
        assert!(!is_loopback_endpoint("iroh://abc?token=secret"));
    }

    #[tokio::test]
    async fn reference_generate_is_deterministic() {
        let coordinator = NetworkCoordinator::new(vec![LayerMetadata {
            state_bytes: 0,
            layer_id: 0,
            weight_bytes: 128,
            activation_bytes: 8,
            estimated_flops: 1.0,
            precision_critical: true,
        }]);
        let request = ProtoGenerateRequest {
            request_id: "req".into(),
            prompt_tokens: vec![1, 2, 3],
            prompt: String::new(),
            max_new_tokens: 2,
            temperature: 0.0,
            ..Default::default()
        };

        let first = coordinator
            .reference_generate_tokens(request.clone())
            .await
            .unwrap();
        let second = coordinator
            .reference_generate_tokens(request)
            .await
            .unwrap();

        assert_eq!(
            first
                .iter()
                .map(|token| (token.token_id, token.text.as_str(), token.finished))
                .collect::<Vec<_>>(),
            second
                .iter()
                .map(|token| (token.token_id, token.text.as_str(), token.finished))
                .collect::<Vec<_>>()
        );
        assert_eq!(first.len(), 2);
        assert!(first.last().unwrap().finished);
    }

    #[test]
    fn pre_shared_token_rejects_missing_metadata() {
        let coordinator = NetworkCoordinator::new(Vec::new())
            .with_auth_mode(AuthMode::PreSharedToken("secret".into()));
        let request = Request::new(ClusterStatusRequest {});

        let status = coordinator.authorize_status(&request).unwrap();

        assert_eq!(status.code(), tonic::Code::Unauthenticated);
    }

    #[test]
    fn pre_shared_token_accepts_matching_metadata() {
        let coordinator = NetworkCoordinator::new(Vec::new())
            .with_auth_mode(AuthMode::PreSharedToken("secret".into()));
        let mut request = Request::new(ClusterStatusRequest {});
        request
            .metadata_mut()
            .insert(BITTY_TOKEN_HEADER, "secret".parse().unwrap());

        assert!(coordinator.authorize_status(&request).is_none());
    }
}
