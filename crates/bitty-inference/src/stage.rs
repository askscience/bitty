//! Executor for one slice ("stage") of the model: a contiguous range of transformer blocks.
//!
//! The compute engine is a patched llama.cpp running as a child process (`bitty-stage`, see
//! `engine/`). It loads only the tensors of its range, takes token ids (first stage) or hidden
//! states (later stages) and returns hidden states, or logits on the final stage. Without the
//! engine binary every compute call fails with [`ExecutorError::Failed`] instead of returning
//! made-up activations.

use crate::gpu::{
    find_gpu_engine, gpu_is_faster, gpu_lock, gpu_mode, layers_that_fit, probe_gpu_engine,
    time_engine, GpuMode,
};
use crate::stage_process::{
    find_stage_engine, StageOutput, StageProcess, StageProcessConfig, StageProcessError,
};
use crate::{ExecutorError, LayerExecutor};
use async_trait::async_trait;
use bitty_model::{MetadataError, ModelMetadata};
use bitty_protocol::{ActivationDType, ActivationTensor, AssignedLayerRange, Logits, Quantization};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Backend id a node announces when it serves stages through llama.cpp.
pub const STAGE_BACKEND_ID: &str = "llama-cpp";

/// Request id the worker keepalive uses; it never reaches the model.
const KEEPALIVE_REQUEST: &str = "keepalive";

const ENGINE_MISSING: &str = "the llama.cpp stage engine (bitty-stage) was not found: set \
     BITTY_STAGE_BIN or install it next to this binary; no layer range can be executed";

#[derive(Debug, Error)]
pub enum StageError {
    #[error(transparent)]
    Metadata(#[from] MetadataError),
    #[error("model has no transformer blocks")]
    NoLayers,
}

/// Tuning of the engine process.
#[derive(Clone, Copy, Debug)]
pub struct StageOptions {
    /// 0 lets the engine choose.
    pub threads: u32,
    /// Context length of one request, in tokens.
    pub context: u32,
    /// Requests the stage keeps state for at the same time.
    pub sessions: u32,
    /// Layers of the served range to keep on the GPU, counted from the top of the range.
    pub gpu_layers: u32,
    /// Keeps the output layer on the GPU even when no block of the range is there. It is one
    /// large matrix, about a tenth of the work of a token, and needs little video memory.
    pub gpu_output: bool,
    /// Lets bitty choose: when the engine for graphics cards finds a card, as many layers as
    /// fit in its free memory go there, and `gpu_layers` and `gpu_output` are not read.
    pub gpu_auto: bool,
    /// Tokens of its last request a stage can take back: the longest guess of a draft model
    /// that can be checked in one pass. Costs memory: a copy of the state of every recurrent layer for every
    /// request (2.09 MiB a layer and request for Qwen3.5-35B).
    pub rollback: u32,
    /// Rounds the residual stream to f16 after every layer, in every stage alike. The text is
    /// then the same wherever the model is cut, and the hidden states can go to the next stage
    /// as f16 without losing anything. Every node of a ring must do the same.
    pub round_f16: bool,
    /// Sends the hidden states to the next stage as f16, half the bytes of f32. Every stage
    /// reads both. Exact with `round_f16`; without it, on Qwen3.5-0.8B cut in three it moved
    /// the best logits by up to 0.45.
    pub wire_f16: bool,
    /// Sends the hidden states in fewer bits than f16 (`BITTY_WIRE=q8` or `q4`), in blocks of
    /// 32 values with one f16 scale each. Not exact: the text can change with where the model
    /// is cut. Every stage reads every format whatever this says.
    pub wire: Wire,
    /// The final stage guesses the next tokens with the model's MTP head (`BITTY_MTP`, on unless
    /// 0), when its file has one: the leader checks them in the next pass.
    pub mtp: bool,
}

/// How the hidden states go to the next stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Wire {
    /// f16 or f32, as `wire_f16` says.
    #[default]
    Plain,
    Q8,
    Q4,
    Q3,
    Q2,
}

impl StageOptions {
    /// Defaults overridden by `BITTY_STAGE_THREADS`, `BITTY_GPU`, `BITTY_GPU_LAYERS`,
    /// `BITTY_GPU_OUTPUT` and `BITTY_STAGE_ROLLBACK`. Without `BITTY_GPU_LAYERS` the layers
    /// for the graphics card are chosen by bitty; `BITTY_GPU=off` keeps everything on the
    /// processor whatever the others say.
    pub fn from_env() -> Self {
        let read = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.trim().parse::<u32>().ok())
        };
        let mut options = Self::default();
        // One thread for each core: the engine alone picks 4 on any machine, which left half
        // of an 8-core leader idle (13% slower in the ring). The second threads of the cores
        // are not counted, they make it slower.
        options.threads = read("BITTY_STAGE_THREADS")
            .or_else(bitty_model::physical_cores)
            .unwrap_or(0);
        if gpu_mode() != GpuMode::Off {
            match read("BITTY_GPU_LAYERS") {
                Some(gpu_layers) => options.gpu_layers = gpu_layers,
                None => options.gpu_auto = true,
            }
            if let Some(gpu_output) = read("BITTY_GPU_OUTPUT") {
                options.gpu_output = gpu_output > 0;
            }
        }
        if let Some(rollback) = read("BITTY_STAGE_ROLLBACK") {
            options.rollback = rollback;
        }
        // f16 after every layer and between the stages: `BITTY_ROUND_F16=0` keeps f32 all the
        // way, and `BITTY_WIRE_F16` decides the wire alone
        options.round_f16 = read("BITTY_ROUND_F16").is_none_or(|value| value != 0);
        options.wire_f16 = read("BITTY_WIRE_F16").map_or(options.round_f16, |value| value != 0);
        options.wire = match std::env::var("BITTY_WIRE").ok().as_deref().map(str::trim) {
            Some("q8") => Wire::Q8,
            Some("q4") => Wire::Q4,
            Some("q3") => Wire::Q3,
            Some("q2") => Wire::Q2,
            _ => Wire::Plain,
        };
        // the final stage guesses the next tokens with the model's MTP head, when it has one
        options.mtp = read("BITTY_MTP").is_none_or(|value| value != 0);
        options
    }
}

/// Translates "layers of this range on the GPU" into llama.cpp's count, which starts from the
/// top of the whole model and counts the output layer first.
fn engine_gpu_layers(
    gpu_layers: u32,
    gpu_output: bool,
    start: u32,
    end: u32,
    layer_count: u32,
) -> u32 {
    let wanted = gpu_layers.min(end.saturating_sub(start));
    if wanted == 0 {
        // the output layer is the first one llama.cpp counts
        return u32::from(gpu_output && end == layer_count);
    }
    layer_count.saturating_sub(end) + wanted + 1
}

impl Default for StageOptions {
    fn default() -> Self {
        Self {
            threads: 0,
            context: 8192,
            sessions: 4,
            gpu_layers: 0,
            gpu_output: false,
            gpu_auto: false,
            rollback: DEFAULT_ROLLBACK,
            round_f16: false,
            wire_f16: false,
            wire: Wire::Plain,
            mtp: false,
        }
    }
}

/// Tokens a stage can take back unless `BITTY_STAGE_ROLLBACK` says otherwise: the most
/// guesses a pass can check. Each one costs a copy of the state of every recurrent layer for
/// every request, 2.09 MiB a layer and request on Qwen3.5-35B: 8 is about 1.5 GB more than
/// none on a stage of 28 layers, 100 MB on one of 2. The leader counts it in the plan.
pub const DEFAULT_ROLLBACK: u32 = 8;

struct Session {
    id: u64,
    next_position: u32,
}

#[derive(Default)]
struct Engine {
    process: Option<StageProcess>,
    /// The quantization of the layers the process holds.
    quantization: Option<Quantization>,
    /// The process runs the last layers without the head.
    head_elsewhere: bool,
    sessions: HashMap<String, Session>,
    next_session_id: u64,
}

/// Asked while a stage file is being fetched; `true` means the range is no longer wanted.
pub type CancelCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// Returns the model file to open for layers `[start, end)` in a quantization, fetching it first
/// if needed. The fetch gives up when the check answers `true`.
pub type StageSource =
    Arc<dyn Fn(u32, u32, Quantization, CancelCheck) -> Result<PathBuf, String> + Send + Sync>;

fn pack_range(range: &AssignedLayerRange) -> u64 {
    let quantization = match range.quantization {
        Quantization::Fp16 => 0u64,
        Quantization::Q4 => 1,
        Quantization::Q3 => 2,
        Quantization::Q2 => 3,
    };
    (quantization << 60)
        | ((range.head_elsewhere as u64) << 59)
        | ((range.start_layer as u64) << 30)
        | range.end_layer_exclusive as u64
}

#[derive(Clone)]
pub struct StageExecutor {
    metadata: Arc<ModelMetadata>,
    model_path: Option<PathBuf>,
    engine_path: Option<PathBuf>,
    /// The engine was named by the caller: it is never exchanged for the one for graphics cards.
    engine_fixed: bool,
    options: StageOptions,
    stage_source: Option<StageSource>,
    /// The range asked for last. A fetch for any other range is stale and stops, so a node
    /// that was given new layers does not finish downloading the old ones first.
    wanted: Arc<std::sync::atomic::AtomicU64>,
    engine: Arc<Mutex<Engine>>,
    /// Stops a guess of the running engine; reachable while `engine` is locked by the
    /// thread that waits for the guess.
    abort: Arc<Mutex<Option<crate::stage_process::StageAbort>>>,
}

/// Hidden states as little-endian f16, rounded to the nearest. Values past the range of f16
/// (65504) become infinite; the residual stream of the models served stays far below it.
fn f32_to_f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| half::f16::from_f32(*value).to_le_bytes())
        .collect()
}

/// Values in a block of the 8-bit wire format.
const Q8_BLOCK: usize = 32;
/// Bytes of a block: the f16 scale, then one signed byte for each value.
const Q8_BLOCK_BYTES: usize = 2 + Q8_BLOCK;

/// Hidden states in the 8-bit wire format: for each block of 32 values the largest magnitude
/// becomes 127. A large value spoils only the precision of its own block.
fn f32_to_q8_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / Q8_BLOCK * Q8_BLOCK_BYTES);
    for block in values.chunks(Q8_BLOCK) {
        let largest = block.iter().fold(0f32, |most, value| most.max(value.abs()));
        let scale = half::f16::from_f32(largest / 127.0);
        let step = scale.to_f32();
        out.extend_from_slice(&scale.to_le_bytes());
        for value in block {
            let q = if step > 0.0 {
                (value / step).round().clamp(-127.0, 127.0)
            } else {
                0.0
            };
            out.push(q as i8 as u8);
        }
    }
    out
}

fn q8_to_f32_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() / Q8_BLOCK_BYTES * Q8_BLOCK * 4);
    for block in bytes.chunks_exact(Q8_BLOCK_BYTES) {
        let step = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        for q in &block[2..] {
            out.extend_from_slice(&(*q as i8 as f32 * step).to_le_bytes());
        }
    }
    out
}

/// Bytes of a block of the 4-bit wire format: the f16 scale, then two values in each byte.
const Q4_BLOCK_BYTES: usize = 2 + Q8_BLOCK / 2;

/// Hidden states in the 4-bit wire format: for each block of 32 values the largest magnitude
/// becomes 7, the others the nearest of -7..7.
fn f32_to_q4_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / Q8_BLOCK * Q4_BLOCK_BYTES);
    for block in values.chunks(Q8_BLOCK) {
        let largest = block.iter().fold(0f32, |most, value| most.max(value.abs()));
        let scale = half::f16::from_f32(largest / 7.0);
        let step = scale.to_f32();
        out.extend_from_slice(&scale.to_le_bytes());
        let level = |value: f32| -> u8 {
            let q = if step > 0.0 {
                (value / step).round().clamp(-7.0, 7.0)
            } else {
                0.0
            };
            (q as i8 as u8) & 0x0f
        };
        for pair in block.chunks(2) {
            let low = level(pair[0]);
            let high = pair.get(1).map_or(0, |value| level(*value));
            out.push(low | (high << 4));
        }
    }
    out
}

fn q4_to_f32_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() / Q4_BLOCK_BYTES * Q8_BLOCK * 4);
    // a 4-bit two's complement value, -8..7
    let signed = |nibble: u8| -> f32 { (((nibble << 4) as i8) >> 4) as f32 };
    for block in bytes.chunks_exact(Q4_BLOCK_BYTES) {
        let step = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        for byte in &block[2..] {
            out.extend_from_slice(&(signed(byte & 0x0f) * step).to_le_bytes());
            out.extend_from_slice(&(signed(byte >> 4) * step).to_le_bytes());
        }
    }
    out
}

/// Bytes of a block of 32 values of `bits` bits each, after the f16 of the largest magnitude.
fn bits_block_bytes(bits: usize) -> usize {
    2 + Q8_BLOCK * bits / 8
}

/// Hidden states in 3 or 2 bits. With so few levels none is spent on zero: the `2^bits`
/// levels are spread evenly from minus the largest magnitude of the block to plus it.
pub fn f32_to_bits(values: &[f32], bits: usize) -> Vec<u8> {
    let top = ((1u32 << bits) - 1) as f32;
    let mut out = Vec::with_capacity(values.len() / Q8_BLOCK * bits_block_bytes(bits));
    for block in values.chunks(Q8_BLOCK) {
        let largest = half::f16::from_f32(block.iter().fold(0f32, |most, v| most.max(v.abs())));
        out.extend_from_slice(&largest.to_le_bytes());
        let largest = largest.to_f32();
        let start = out.len();
        out.resize(start + Q8_BLOCK * bits / 8, 0);
        for (index, value) in block.iter().enumerate() {
            let q = if largest > 0.0 {
                ((value / largest + 1.0) * top / 2.0)
                    .round()
                    .clamp(0.0, top) as u32
            } else {
                0
            };
            for bit in 0..bits {
                if q >> bit & 1 == 1 {
                    let at = index * bits + bit;
                    out[start + at / 8] |= 1 << (at % 8);
                }
            }
        }
    }
    out
}

fn bits_to_f32_bytes(bytes: &[u8], bits: usize) -> Vec<u8> {
    let top = ((1u32 << bits) - 1) as f32;
    let size = bits_block_bytes(bits);
    let mut out = Vec::with_capacity(bytes.len() / size * Q8_BLOCK * 4);
    for block in bytes.chunks_exact(size) {
        let largest = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        let packed = &block[2..];
        for index in 0..Q8_BLOCK {
            let mut q = 0u32;
            for bit in 0..bits {
                let at = index * bits + bit;
                q |= u32::from(packed[at / 8] >> (at % 8) & 1) << bit;
            }
            let value = (2.0 * q as f32 - top) / top * largest;
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out
}

/// Hidden states in any format a stage sends, as the f32 bytes the engine reads, or `None` for
/// a payload that is not whole blocks of its format. f32 comes back as it is.
pub fn hidden_to_f32(dtype: ActivationDType, payload: &[u8]) -> Option<Vec<u8>> {
    match dtype {
        ActivationDType::F32 => Some(payload.to_vec()),
        ActivationDType::Fp16 if payload.len() % 2 == 0 => Some(f16_to_f32_bytes(payload)),
        ActivationDType::Q8 if payload.len() % Q8_BLOCK_BYTES == 0 => {
            Some(q8_to_f32_bytes(payload))
        }
        ActivationDType::Q4 if payload.len() % Q4_BLOCK_BYTES == 0 => {
            Some(q4_to_f32_bytes(payload))
        }
        ActivationDType::Q3 if payload.len() % bits_block_bytes(3) == 0 => {
            Some(bits_to_f32_bytes(payload, 3))
        }
        ActivationDType::Q2 if payload.len() % bits_block_bytes(2) == 0 => {
            Some(bits_to_f32_bytes(payload, 2))
        }
        ActivationDType::Q3Q2 => {
            let (head, rest) = payload.split_at_checked(4)?;
            let first = u32::from_le_bytes(head.try_into().ok()?) as usize;
            let (certain, guesses) = rest.split_at_checked(first)?;
            if certain.len() % bits_block_bytes(3) != 0 || guesses.len() % bits_block_bytes(2) != 0
            {
                return None;
            }
            let mut out = bits_to_f32_bytes(certain, 3);
            out.extend(bits_to_f32_bytes(guesses, 2));
            Some(out)
        }
        _ => None,
    }
}

fn f16_to_f32_bytes(bytes: &[u8]) -> Vec<u8> {
    bytes
        .chunks_exact(2)
        .flat_map(|pair| {
            half::f16::from_le_bytes([pair[0], pair[1]])
                .to_f32()
                .to_le_bytes()
        })
        .collect()
}

/// The name a guess has for the engine: one request never has two with the same position.
fn guess_tag(request_id: &str, token_position: u32) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (request_id, token_position).hash(&mut hasher);
    hasher.finish()
}

impl std::fmt::Debug for StageExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StageExecutor")
            .field("model_path", &self.model_path)
            .field("engine_path", &self.engine_path)
            .finish_non_exhaustive()
    }
}

/// The parts of a model split in files `NAME-00001-of-00003.gguf`, or the file alone.
fn split_parts(path: &Path) -> Vec<PathBuf> {
    let alone = || vec![path.to_path_buf()];
    let name = path.file_name().and_then(|name| name.to_str()).unwrap_or("");
    let Some(stem) = name.strip_suffix(".gguf") else {
        return alone();
    };
    let mut pieces = stem.rsplitn(3, '-');
    let (Some(count), Some("of"), Some(rest)) = (pieces.next(), pieces.next(), pieces.next())
    else {
        return alone();
    };
    let Some((base, index)) = rest.rsplit_once('-') else {
        return alone();
    };
    let (Ok(total), true) = (count.parse::<u32>(), index.len() == count.len()) else {
        return alone();
    };
    (1..=total)
        .map(|part| {
            path.with_file_name(format!(
                "{base}-{part:0width$}-of-{count}.gguf",
                width = count.len()
            ))
        })
        .collect()
}

impl StageExecutor {
    /// Metadata only: such an executor has no model file and cannot run layers.
    pub fn new(metadata: ModelMetadata) -> Self {
        Self {
            metadata: Arc::new(metadata),
            model_path: None,
            engine_path: None,
            engine_fixed: false,
            options: StageOptions::from_env(),
            stage_source: None,
            wanted: Arc::default(),
            abort: Arc::default(),
            engine: Arc::default(),
        }
    }

    /// Reads the GGUF header only; the engine process starts on the first compute call, once
    /// the layer range is known.
    pub async fn load(model_path: impl AsRef<Path>) -> Result<Self, StageError> {
        let path = model_path.as_ref().to_path_buf();
        let header_path = path.clone();
        let metadata =
            tokio::task::spawn_blocking(move || ModelMetadata::from_gguf_path(header_path))
                .await
                .expect("metadata task panicked")?;
        if metadata.layer_count == 0 {
            return Err(StageError::NoLayers);
        }
        let mut executor = Self::new(metadata);
        executor.model_path = Some(path);
        executor.engine_path = find_stage_engine();
        // said once, so the log of a node tells which build of the engine its processor got
        if let Some(name) = executor
            .engine_path
            .as_ref()
            .and_then(|path| path.file_name())
        {
            eprintln!("bitty: engine {}", name.to_string_lossy());
        }
        Ok(executor)
    }

    pub fn with_engine(mut self, engine_path: impl Into<PathBuf>) -> Self {
        self.engine_path = Some(engine_path.into());
        self.engine_fixed = true;
        self
    }

    /// Opens a file chosen per layer range, for a node that holds stage files and not the whole
    /// model. The file given to [`StageExecutor::load`] then only supplies the metadata.
    pub fn with_stage_source(mut self, source: StageSource) -> Self {
        self.stage_source = Some(source);
        self
    }

    pub fn with_options(mut self, options: StageOptions) -> Self {
        self.options = options;
        self
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Whether this executor can actually run layers.
    pub fn engine_available(&self) -> bool {
        self.model_path.is_some() && self.engine_path.is_some()
    }

    /// Tokenizes text with the model vocabulary. Needs a running stage (any range).
    pub async fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, ExecutorError> {
        let text = text.to_string();
        self.with_running(move |process| process.tokenize(&text, add_special))
            .await
    }

    async fn blocking<T, F>(&self, work: F) -> Result<T, ExecutorError>
    where
        T: Send + 'static,
        F: FnOnce(&StageExecutor, &mut Engine) -> Result<T, ExecutorError> + Send + 'static,
    {
        let this = self.clone();
        tokio::task::spawn_blocking(move || {
            let engine = this.engine.clone();
            let mut engine = engine.lock().unwrap_or_else(|poison| poison.into_inner());
            work(&this, &mut engine)
        })
        .await
        .map_err(|err| ExecutorError::Failed(format!("stage task failed: {err}")))?
    }

    async fn with_running<T, F>(&self, work: F) -> Result<T, ExecutorError>
    where
        T: Send + 'static,
        F: FnOnce(&mut StageProcess) -> Result<T, StageProcessError> + Send + 'static,
    {
        self.blocking(move |_, engine| {
            let process = engine
                .process
                .as_mut()
                .ok_or_else(|| ExecutorError::Failed("no stage is loaded yet".into()))?;
            let result = work(process);
            engine.settle(result)
        })
        .await
    }

    /// Starts the engine for `range`, replacing a process that serves another range.
    fn ensure_process(
        &self,
        engine: &mut Engine,
        range: &AssignedLayerRange,
    ) -> Result<(), ExecutorError> {
        let matches = engine.process.as_ref().is_some_and(|process| {
            let info = process.info();
            info.start_layer == range.start_layer
                && info.end_layer_exclusive == range.end_layer_exclusive
        }) && engine.quantization == Some(range.quantization)
            && engine.head_elsewhere == range.head_elsewhere;
        if matches {
            return Ok(());
        }
        let (Some(model), Some(engine_path)) = (&self.model_path, &self.engine_path) else {
            return Err(ExecutorError::Failed(ENGINE_MISSING.into()));
        };
        engine.process = None;
        engine.sessions.clear();
        let fetched;
        let model = match &self.stage_source {
            Some(source) => {
                let wanted = self.wanted.clone();
                let mine = pack_range(range);
                let stale: CancelCheck =
                    Arc::new(move || wanted.load(std::sync::atomic::Ordering::Relaxed) != mine);
                fetched = source(
                    range.start_layer,
                    range.end_layer_exclusive,
                    range.quantization,
                    stale,
                )
                .map_err(|err| {
                    ExecutorError::Failed(format!("stage file is not available: {err}"))
                })?;
                &fetched
            }
            None => model,
        };
        let process = self
            .start_engine(engine_path, model, range)
            .map_err(|err| ExecutorError::Failed(err.to_string()))?;
        Self::read_ahead(model, range.start_layer, range.end_layer_exclusive);
        *self.abort.lock().unwrap_or_else(|lock| lock.into_inner()) = Some(process.abort_handle());
        engine.process = Some(process);
        engine.quantization = Some(range.quantization);
        engine.head_elsewhere = range.head_elsewhere;
        Ok(())
    }

    /// The engine maps its file and reads a page the first time a token needs it: the first
    /// passes after a load wait on the disk, page by page. Reading the tensors of its layers
    /// once, in the order they lie in the file, behind the engine, puts them in the memory of
    /// the system at the speed of the disk. A node that opens the whole model reads only its
    /// own layers, in every part of a split file. Layers that would take more than 70% of the
    /// memory are left alone: they could not stay in it. `BITTY_READ_AHEAD=0` turns this off.
    fn read_ahead(path: &Path, start: u32, end: u32) {
        if std::env::var("BITTY_READ_AHEAD").is_ok_and(|value| value.trim() == "0") {
            return;
        }
        let path = path.to_path_buf();
        std::thread::spawn(move || {
            let started = std::time::Instant::now();
            let mut spans: Vec<(PathBuf, u64, u64)> = Vec::new();
            for part in split_parts(&path) {
                let Ok(file) = std::fs::File::open(&part) else {
                    continue;
                };
                // SAFETY: the file is only read, and the map is dropped before the next part
                let Ok(bytes) = (unsafe { memmap2::Mmap::map(&file) }) else {
                    continue;
                };
                let Ok(layout) = bitty_model::gguf::parse_gguf_prefix(&bytes, bytes.len() as u64)
                else {
                    continue;
                };
                for tensor in &layout.header.tensors {
                    if tensor
                        .layer_id()
                        .is_some_and(|layer| layer >= start && layer < end)
                    {
                        spans.push((
                            part.clone(),
                            layout.data_start + tensor.offset,
                            tensor.byte_len,
                        ));
                    }
                }
            }
            let total: u64 = spans.iter().map(|(_, _, len)| len).sum();
            if total == 0 {
                return;
            }
            let mut system = sysinfo::System::new();
            system.refresh_memory();
            // Pages the engine already uses count as free memory only once they are read,
            // so the measure is the whole memory: layers that could never stay in it would
            // only push each other out.
            if total > system.total_memory() / 10 * 7 {
                println!(
                    "layers {start}..{end} ({} MiB) are not read ahead: the memory could not hold them",
                    total >> 20
                );
                return;
            }
            spans.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
            let mut buffer = vec![0u8; 8 << 20];
            let mut read = 0u64;
            let mut open: Option<(PathBuf, std::fs::File)> = None;
            for (part, offset, len) in spans {
                use std::io::{Read, Seek, SeekFrom};
                if open.as_ref().is_none_or(|(name, _)| *name != part) {
                    match std::fs::File::open(&part) {
                        Ok(file) => open = Some((part.clone(), file)),
                        Err(_) => continue,
                    }
                }
                let Some((_, file)) = open.as_mut() else {
                    continue;
                };
                if file.seek(SeekFrom::Start(offset)).is_err() {
                    continue;
                }
                let mut left = len;
                while left > 0 {
                    let want = left.min(buffer.len() as u64) as usize;
                    match file.read(&mut buffer[..want]) {
                        Ok(0) | Err(_) => break,
                        Ok(count) => {
                            left -= count as u64;
                            read += count as u64;
                        }
                    }
                }
            }
            println!(
                "read layers {start}..{end} ahead: {} MiB in {:.1}s",
                read >> 20,
                started.elapsed().as_secs_f64()
            );
        });
    }

    /// Starts the engine for `range` on `model`, the file it opens: on a graphics card when
    /// that was asked for, or when bitty may choose and the card proves faster than the
    /// processor.
    fn start_engine(
        &self,
        cpu_engine: &Path,
        model: &Path,
        range: &AssignedLayerRange,
    ) -> Result<StageProcess, StageProcessError> {
        let (start, end) = (range.start_layer, range.end_layer_exclusive);
        let layer_count = self.metadata.layer_count;
        let spawn = |engine: &Path, gpu_layers: u32| {
            StageProcess::spawn(&StageProcessConfig {
                engine: engine.to_path_buf(),
                model: model.to_path_buf(),
                start_layer: start,
                end_layer_exclusive: end,
                threads: self.options.threads,
                gpu_layers,
                context: self.options.context,
                sessions: self.options.sessions,
                top_logits: crate::sampling::top_logits_limit() as u32,
                rollback: self.options.rollback,
                round_f16: self.options.round_f16,
                mtp: self.options.mtp && end == layer_count && !range.head_elsewhere,
                no_head: end == layer_count && range.head_elsewhere,
            })
        };
        if !self.options.gpu_auto {
            let layers = engine_gpu_layers(
                self.options.gpu_layers,
                self.options.gpu_output,
                start,
                end,
                layer_count,
            );
            // Asked for by hand. Without an engine for cards that works here the usual one
            // gets the count as before: it may be a build of one's own.
            let gpu_engine = (layers > 0 && !self.engine_fixed)
                .then(probe_gpu_engine)
                .flatten()
                .map(|gpu| gpu.path);
            return spawn(gpu_engine.as_deref().unwrap_or(cpu_engine), layers);
        }
        if self.engine_fixed || find_gpu_engine().is_none() {
            return spawn(cpu_engine, 0);
        }
        // a verdict of this process for the same range: the card does not change under it
        let verdict_key = (start, end);
        let known = GPU_VERDICTS
            .lock()
            .unwrap_or_else(|lock| lock.into_inner())
            .get(&verdict_key)
            .copied();
        if known == Some(false) {
            return spawn(cpu_engine, 0);
        }
        // from reading the free memory to the end of the load, one node of a machine at a time
        let _lock = gpu_lock();
        let Some((gpu_engine, candidates)) = self.gpu_candidates(model, range) else {
            return spawn(cpu_engine, 0);
        };
        let check = known.is_none()
            && std::env::var("BITTY_GPU_CHECK").map_or(true, |value| value.trim() != "0");
        // The processor first: its time is the one to beat. Its engine goes away before the
        // card is loaded, a machine has no room for the layers twice.
        let cpu_time = if check {
            let mut process = spawn(cpu_engine, 0)?;
            time_engine(&mut process).ok()
        } else {
            None
        };
        for (layers, what) in candidates {
            let loaded = spawn(&gpu_engine, layers).and_then(|mut process| {
                let time = if check {
                    Some(time_engine(&mut process)?)
                } else {
                    None
                };
                Ok((process, time))
            });
            let (process, gpu_time) = match loaded {
                Ok(loaded) => loaded,
                Err(err) => {
                    // the free memory may have gone to another program, or the driver fails
                    eprintln!("bitty: {what} could not be loaded on the graphics card ({err})");
                    continue;
                }
            };
            let faster = match (cpu_time, gpu_time) {
                (Some(cpu), Some(gpu)) => {
                    let faster = gpu_is_faster(cpu, gpu);
                    eprintln!(
                        "bitty: {what} on the graphics card: {:.1} ms a token, {:.1} on the processor alone: {}",
                        gpu.as_secs_f64() * 1000.0,
                        cpu.as_secs_f64() * 1000.0,
                        if faster { "the card is used" } else { "the card is not used" }
                    );
                    faster
                }
                _ => {
                    eprintln!("bitty: {what} on the graphics card");
                    true
                }
            };
            GPU_VERDICTS
                .lock()
                .unwrap_or_else(|lock| lock.into_inner())
                .insert(verdict_key, faster);
            if faster {
                return Ok(process);
            }
            drop(process);
            return spawn(cpu_engine, 0);
        }
        eprintln!("bitty: layers {start}..{end} are computed on the processor");
        spawn(cpu_engine, 0)
    }

    /// What of `range` to try on a graphics card: the engine for it, and llama.cpp's count of
    /// layers for each attempt with a description for the log, the largest first. `None`
    /// when there is no card to use or nothing fits. `model` is the file the engine will open.
    fn gpu_candidates(
        &self,
        model: &Path,
        range: &AssignedLayerRange,
    ) -> Option<(PathBuf, Vec<(u32, String)>)> {
        let (start, end) = (range.start_layer, range.end_layer_exclusive);
        let layer_count = self.metadata.layer_count;
        if self.metadata.architecture == "qwen4exp" && std::env::var_os("BITTY_GPU_QWEN4").is_none()
        {
            // On the Vulkan engine Qwen4 was slower than the processor on an RX 5500M, and a
            // prompt with layers on the card lost the device (2026-12-11): the processor does
            // it until that is understood. `BITTY_GPU_QWEN4=1` tries the card anyway.
            return None;
        }
        let gpu = probe_gpu_engine().filter(|gpu| gpu.usable(gpu_mode()))?;
        // A node that fetches its stages was opened on the vocabulary file, which names no
        // weights: the sizes are in the stage file itself.
        let stage_file;
        let tensors = if self.model_path.as_deref() == Some(model) {
            &self.metadata.tensors
        } else {
            stage_file = ModelMetadata::from_gguf_path(model)
                .map(|metadata| metadata.tensors)
                .unwrap_or_default();
            &stage_file
        };
        // The sizes of the weights are known, what the engine needs on top of them is not:
        // if the load fails with all that should fit, half of it is tried.
        let budget = gpu.weight_budget_bytes();
        let mut candidates: Vec<(u32, String)> = Vec::new();
        for budget in [budget, budget / 2] {
            let fit = layers_that_fit(tensors, start, end, layer_count, budget);
            let layers = engine_gpu_layers(fit.layers, fit.output, start, end, layer_count);
            if layers == 0 || candidates.iter().any(|(tried, _)| *tried == layers) {
                continue;
            }
            candidates.push((
                layers,
                format!(
                    "{} of the {} layers {start}..{end}{} ({} MB of weights)",
                    fit.layers,
                    end.saturating_sub(start),
                    if fit.output {
                        " and the output layer"
                    } else {
                        ""
                    },
                    fit.bytes / 1024 / 1024
                ),
            ));
        }
        if candidates.is_empty() {
            eprintln!(
                "bitty: graphics card found ({}), but no layer of {start}..{end} fits in its free memory",
                gpu.summary()
            );
            return None;
        }
        eprintln!("bitty: graphics card: {}", gpu.summary());
        Some((gpu.path, candidates))
    }
}

/// Whether the card was faster than the processor, for each range this process has timed.
static GPU_VERDICTS: Mutex<std::collections::BTreeMap<(u32, u32), bool>> =
    Mutex::new(std::collections::BTreeMap::new());

impl Engine {
    /// Maps an engine result; a broken pipe means the process is gone, so forget it.
    fn settle<T>(&mut self, result: Result<T, StageProcessError>) -> Result<T, ExecutorError> {
        result.map_err(|err| {
            if !matches!(err, StageProcessError::Engine(_)) {
                self.process = None;
                self.sessions.clear();
            }
            ExecutorError::Failed(err.to_string())
        })
    }
}

#[async_trait]
impl LayerExecutor for StageExecutor {
    async fn prepare_range(&self, range: &AssignedLayerRange) -> Result<(), ExecutorError> {
        let range = range.clone();
        self.wanted
            .store(pack_range(&range), std::sync::atomic::Ordering::Relaxed);
        self.blocking(move |this, engine| this.ensure_process(engine, &range))
            .await
    }

    /// Token ids go into a range that starts at layer 0, hidden states into any other range.
    /// `token_position == 0` opens the request on this stage; later calls continue it in order.
    /// The final range returns the logits of the last token as an `F32` activation whose
    /// `target_layer` is the layer count; [`LayerExecutor::final_logits`] unwraps it.
    async fn execute_range(
        &self,
        range: &AssignedLayerRange,
        activation: ActivationTensor,
    ) -> Result<ActivationTensor, ExecutorError> {
        if !activation.verify_checksum() {
            return Err(ExecutorError::ChecksumFailed);
        }
        let layer_count = self.metadata.layer_count;
        if range.end_layer_exclusive > layer_count || range.start_layer >= range.end_layer_exclusive
        {
            return Err(ExecutorError::Failed(format!(
                "layer range {}..{} is outside the model's {} blocks",
                range.start_layer, range.end_layer_exclusive, layer_count
            )));
        }
        let range = range.clone();
        self.wanted
            .store(pack_range(&range), std::sync::atomic::Ordering::Relaxed);
        if activation.request_id == KEEPALIVE_REQUEST {
            return self
                .blocking(move |this, engine| {
                    this.ensure_process(engine, &range)?;
                    let result = engine.process.as_mut().expect("process started").ping();
                    engine.settle(result)?;
                    Ok(activation)
                })
                .await;
        }

        // the width of the hidden state between stages: with hyper-connections several copies of
        // the model width
        let hidden_size = (self.metadata.activation_bytes / 2) as usize;
        self.blocking(move |this, engine| {
            let mut activation = activation;
            let first = range.start_layer == 0;
            let tokens = if first {
                if activation.payload.is_empty() || activation.payload.len() % 4 != 0 {
                    return Err(ExecutorError::Failed(
                        "the first stage expects u32 token ids".into(),
                    ));
                }
                activation.payload.len() / 4
            } else {
                // the engine reads f32: hidden states that came in fewer bits are widened here
                if activation.dtype != ActivationDType::F32 {
                    if let Some(widened) = hidden_to_f32(activation.dtype, &activation.payload) {
                        activation.payload = widened;
                        activation.dtype = ActivationDType::F32;
                    }
                }
                let row = hidden_size * 4;
                if activation.dtype != ActivationDType::F32
                    || activation.payload.is_empty()
                    || activation.payload.len() % row != 0
                {
                    return Err(ExecutorError::Failed(format!(
                        "stage {}..{} expects f32 or f16 hidden states of width {hidden_size}",
                        range.start_layer, range.end_layer_exclusive
                    )));
                }
                if activation.target_layer != range.start_layer {
                    return Err(ExecutorError::Failed(format!(
                        "hidden states come from layer {}, this stage starts at {}",
                        activation.target_layer, range.start_layer
                    )));
                }
                activation.payload.len() / row
            };

            this.ensure_process(engine, &range)?;

            if activation.token_position == 0 {
                if let Some(old) = engine.sessions.remove(&activation.request_id) {
                    let result = engine
                        .process
                        .as_mut()
                        .expect("process started")
                        .end_session(old.id);
                    engine.settle(result)?;
                }
                engine.next_session_id += 1;
                let id = engine.next_session_id;
                engine.sessions.insert(
                    activation.request_id.clone(),
                    Session {
                        id,
                        next_position: 0,
                    },
                );
            }
            let (session_id, position) = match engine.sessions.get(&activation.request_id) {
                // a guess that was wrong is taken back: the engine goes back by itself when
                // a request starts before the end of the session
                Some(session)
                    if activation.rewind_to != 0
                        && activation.rewind_to <= session.next_position =>
                {
                    (session.id, activation.rewind_to)
                }
                Some(session) if activation.rewind_to != 0 => {
                    return Err(ExecutorError::Failed(format!(
                        "request {} is at position {} and was asked to go back to {}",
                        activation.request_id, session.next_position, activation.rewind_to
                    )))
                }
                Some(session) => (session.id, session.next_position),
                None => {
                    return Err(ExecutorError::Failed(format!(
                        "request {} has no state on this stage",
                        activation.request_id
                    )))
                }
            };
            let every_row = activation.every_row;
            // the token ids of the rows travel with them to the final stage, for its MTP head
            let ids: Vec<u32> = if first {
                activation
                    .payload
                    .chunks_exact(4)
                    .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                    .collect()
            } else {
                std::mem::take(&mut activation.tokens)
            };
            let last = range.end_layer_exclusive == layer_count && !range.head_elsewhere;

            let process = engine.process.as_mut().expect("process started");
            // a request that wants no guesses leaves the head of the MTP alone
            if last && ids.len() == tokens && activation.mtp_want > 0 {
                process.with_tokens(ids.clone(), activation.mtp_want);
            }
            let tag = guess_tag(&activation.request_id, activation.token_position);
            let result = if first {
                if activation.guess {
                    process.guess_tokens(session_id, position, &ids, tag)
                } else {
                    process
                        .decode_tokens(session_id, position, &ids, every_row)
                        .map(Some)
                }
            } else if activation.guess {
                process.guess_hidden(
                    session_id,
                    position,
                    tokens as u32,
                    &activation.payload,
                    tag,
                )
            } else {
                process
                    .decode_hidden(
                        session_id,
                        position,
                        tokens as u32,
                        &activation.payload,
                        every_row,
                    )
                    .map(Some)
            };
            let output = match engine.settle(result) {
                Ok(Some(output)) => output,
                // the engine put the session back where the guess started
                Ok(None) => return Err(ExecutorError::Stopped),
                Err(err) => {
                    // the engine dropped the session with the failed request
                    engine.sessions.remove(&activation.request_id);
                    return Err(err);
                }
            };
            if let Some(session) = engine.sessions.get_mut(&activation.request_id) {
                session.next_position = position + tokens as u32;
            }
            let (mtp_tokens, mtp_probs): (Vec<u32>, Vec<f32>) = if last {
                engine
                    .process
                    .as_mut()
                    .expect("process started")
                    .take_guesses()
                    .into_iter()
                    .unzip()
            } else {
                Default::default()
            };
            let with_guesses = |mut output: ActivationTensor| {
                output.mtp_tokens = mtp_tokens.clone();
                output.mtp_probs = mtp_probs.clone();
                output
            };

            let (values, shape) = match output {
                StageOutput::TopLogits(pairs) => {
                    return Ok(with_guesses(ActivationTensor::new(
                        activation.request_id,
                        activation.token_position,
                        range.start_layer,
                        range.end_layer_exclusive,
                        vec![(pairs.len() / 8) as u32],
                        ActivationDType::TopLogits,
                        pairs,
                    )));
                }
                StageOutput::TopLogitRows(rows) => {
                    return Ok(with_guesses(ActivationTensor::new(
                        activation.request_id,
                        activation.token_position,
                        range.start_layer,
                        range.end_layer_exclusive,
                        vec![tokens as u32],
                        ActivationDType::TopLogitRows,
                        rows,
                    )));
                }
                StageOutput::Hidden(values) => (values, vec![tokens as u32, hidden_size as u32]),
                StageOutput::Logits(_) if every_row => {
                    return Err(ExecutorError::Failed(
                        "the logits of every token need a limit on them (BITTY_TOP_LOGITS is 0)"
                            .into(),
                    ))
                }
                StageOutput::Logits(values) => {
                    let width = values.len() as u32;
                    (values, vec![width])
                }
            };
            let (rewind_to, every_row, guess) =
                (activation.rewind_to, activation.every_row, activation.guess);
            let request_wire = activation.wire.clone();
            let mtp_want = activation.mtp_want;
            // hidden states go to the next stage, logits of the whole vocabulary to the leader
            let hidden = shape.len() == 2;
            let rows_fit_blocks = shape
                .last()
                .is_some_and(|width| *width as usize % Q8_BLOCK == 0);
            let small = hidden && rows_fit_blocks;
            // the request says how, as the leader chose for it; else the setting of this stage
            // "q3/q2": the certain token as q3, the guesses behind it as q2
            let (wire_name, guess_wire) = activation
                .wire
                .split_once('/')
                .unwrap_or((activation.wire.as_str(), ""));
            let wire = match wire_name {
                "q8" => Wire::Q8,
                "q4" => Wire::Q4,
                "q3" => Wire::Q3,
                "q2" => Wire::Q2,
                "f16" => Wire::Plain,
                _ => this.options.wire,
            };
            let f16 = this.options.wire_f16 || wire_name == "f16";
            let width = shape.last().copied().unwrap_or(0) as usize;
            let guess_rows_q2 = small
                && wire == Wire::Q3
                && guess_wire == "q2"
                && every_row
                && width > 0
                && values.len() > width;
            let (dtype, payload) = if guess_rows_q2 {
                let certain = f32_to_bits(&values[..width], 3);
                let mut payload = (certain.len() as u32).to_le_bytes().to_vec();
                payload.extend(certain);
                payload.extend(f32_to_bits(&values[width..], 2));
                (ActivationDType::Q3Q2, payload)
            } else if small && wire == Wire::Q8 {
                (ActivationDType::Q8, f32_to_q8_bytes(&values))
            } else if small && wire == Wire::Q4 {
                (ActivationDType::Q4, f32_to_q4_bytes(&values))
            } else if small && wire == Wire::Q3 {
                (ActivationDType::Q3, f32_to_bits(&values, 3))
            } else if small && wire == Wire::Q2 {
                (ActivationDType::Q2, f32_to_bits(&values, 2))
            } else if hidden && f16 {
                (ActivationDType::Fp16, f32_to_f16_bytes(&values))
            } else {
                let mut payload = Vec::with_capacity(values.len() * 4);
                for value in &values {
                    payload.extend_from_slice(&value.to_le_bytes());
                }
                (ActivationDType::F32, payload)
            };
            let mut output = ActivationTensor::new(
                activation.request_id,
                activation.token_position,
                range.start_layer,
                range.end_layer_exclusive,
                shape,
                dtype,
                payload,
            );
            // the stages that follow must go back and answer in the same way
            output.rewind_to = rewind_to;
            output.every_row = every_row;
            output.guess = guess;
            output.wire = request_wire;
            if hidden {
                output.tokens = ids;
                output.mtp_want = mtp_want;
            }
            Ok(with_guesses(output))
        })
        .await
    }

    async fn decode_token_text(&self, token_id: u32) -> String {
        match self
            .with_running(move |process| process.token_text(&[token_id]))
            .await
        {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(_) => format!("<token:{token_id}>"),
        }
    }

    async fn stop_guess(&self, request_id: &str, token_position: u32) {
        let abort = self
            .abort
            .lock()
            .unwrap_or_else(|lock| lock.into_inner())
            .clone();
        if let Some(abort) = abort {
            abort.stop(guess_tag(request_id, token_position));
        }
    }

    async fn end_request(&self, request_id: &str) {
        let request_id = request_id.to_string();
        let _ = self
            .blocking(move |_, engine| {
                if let (Some(session), Some(process)) =
                    (engine.sessions.remove(&request_id), engine.process.as_mut())
                {
                    let result = process.end_session(session.id);
                    engine.settle(result)?;
                }
                Ok(())
            })
            .await;
    }

    /// Unwraps the logits the final stage returned from [`LayerExecutor::execute_range`].
    async fn final_logits(&self, activation: ActivationTensor) -> Result<Logits, ExecutorError> {
        if !activation.verify_checksum() {
            return Err(ExecutorError::ChecksumFailed);
        }
        if activation.dtype == ActivationDType::TopLogits
            && activation.target_layer == self.metadata.layer_count
        {
            // the logits the stage left out can never be sampled: they stand as minus infinity
            let vocabulary = self
                .blocking(|_, engine| {
                    engine
                        .process
                        .as_ref()
                        .map(|process| process.info().vocab_size as usize)
                        .ok_or_else(|| ExecutorError::Failed("no stage is loaded yet".into()))
                })
                .await?;
            let mut logits = vec![f32::NEG_INFINITY; vocabulary];
            for (token, logit) in
                crate::sampling::decode_top_logits(&activation.payload).unwrap_or_default()
            {
                if let Some(slot) = logits.get_mut(token as usize) {
                    *slot = logit;
                }
            }
            return Ok(Logits::new(
                activation.request_id,
                activation.token_position,
                logits,
            ));
        }
        if activation.dtype != ActivationDType::F32
            || activation.target_layer != self.metadata.layer_count
            || activation.shape.len() != 1
            || activation.payload.len() != activation.shape[0] as usize * 4
        {
            return Err(ExecutorError::Failed(
                "expected the logits activation produced by the final stage".into(),
            ));
        }
        let logits = activation
            .payload
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        Ok(Logits::new(
            activation.request_id,
            activation.token_position,
            logits,
        ))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn q8_wire_keeps_each_value_within_half_a_step_of_its_block() {
        let mut values: Vec<f32> = (0..96).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        values[40] = 900.0; // a large value spoils only its own block
        let bytes = super::f32_to_q8_bytes(&values);
        assert_eq!(bytes.len(), 3 * super::Q8_BLOCK_BYTES);
        let back: Vec<f32> = super::q8_to_f32_bytes(&bytes)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        for (block, (a, b)) in values.chunks(32).zip(back.chunks(32)).enumerate() {
            let step = a.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            for (x, y) in a.iter().zip(b) {
                assert!(
                    (x - y).abs() <= step * 0.51 + 1e-3,
                    "block {block}: {x} came back as {y}"
                );
            }
        }
        assert!(
            (back[0] - values[0]).abs() < 0.02,
            "the first block kept its own scale"
        );
        assert!(super::q8_to_f32_bytes(&super::f32_to_q8_bytes(&[0.0; 32]))
            .iter()
            .all(|b| *b == 0));
    }

    #[test]
    fn the_parts_of_a_split_model_are_found_from_any_of_them() {
        let parts = super::split_parts(std::path::Path::new("/m/Qwen4-UD-Q4_K_M-00002-of-00002.gguf"));
        assert_eq!(
            parts,
            vec![
                std::path::PathBuf::from("/m/Qwen4-UD-Q4_K_M-00001-of-00002.gguf"),
                std::path::PathBuf::from("/m/Qwen4-UD-Q4_K_M-00002-of-00002.gguf"),
            ]
        );
        assert_eq!(
            super::split_parts(std::path::Path::new("/m/stage-0-21.gguf")),
            vec![std::path::PathBuf::from("/m/stage-0-21.gguf")]
        );
    }

    #[test]
    fn a_q3_token_with_q2_guesses_comes_back_row_by_row() {
        let width = 64;
        let values: Vec<f32> = (0..width * 3)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) / 7.0)
            .collect();
        let certain = super::f32_to_bits(&values[..width], 3);
        let mut payload = (certain.len() as u32).to_le_bytes().to_vec();
        payload.extend(&certain);
        payload.extend(super::f32_to_bits(&values[width..], 2));
        let back =
            super::hidden_to_f32(bitty_protocol::ActivationDType::Q3Q2, &payload).expect("decodes");
        let as_q3 =
            super::hidden_to_f32(bitty_protocol::ActivationDType::Q3, &certain).expect("q3");
        let as_q2 = super::hidden_to_f32(
            bitty_protocol::ActivationDType::Q2,
            &super::f32_to_bits(&values[width..], 2),
        )
        .expect("q2");
        assert_eq!(back.len(), values.len() * 4);
        assert_eq!(&back[..width * 4], &as_q3[..]);
        assert_eq!(&back[width * 4..], &as_q2[..]);
        // a count past the end is refused, not read
        let mut broken = payload.clone();
        broken[..4].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        assert!(super::hidden_to_f32(bitty_protocol::ActivationDType::Q3Q2, &broken).is_none());
    }

    #[test]
    fn three_and_two_bit_wires_keep_each_value_within_half_a_level() {
        let mut values: Vec<f32> = (0..96).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        values[40] = -900.0;
        for bits in [3usize, 2] {
            let bytes = super::f32_to_bits(&values, bits);
            assert_eq!(bytes.len(), 3 * super::bits_block_bytes(bits));
            let back: Vec<f32> = super::bits_to_f32_bytes(&bytes, bits)
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let levels = ((1u32 << bits) - 1) as f32;
            for (a, b) in values.chunks(32).zip(back.chunks(32)) {
                let largest = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                let half_level = largest / levels * 1.01 + 1e-2;
                for (x, y) in a.iter().zip(b) {
                    assert!(
                        (x - y).abs() <= half_level,
                        "{bits} bits: {x} came back as {y}"
                    );
                }
            }
            assert!(
                back[40] < -890.0,
                "{bits} bits: the largest value keeps its sign"
            );
        }
    }

    #[test]
    fn q4_wire_keeps_each_value_within_half_a_step_of_its_block() {
        let mut values: Vec<f32> = (0..96).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        values[40] = -900.0;
        let bytes = super::f32_to_q4_bytes(&values);
        assert_eq!(bytes.len(), 3 * super::Q4_BLOCK_BYTES);
        let back: Vec<f32> = super::q4_to_f32_bytes(&bytes)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        for (block, (a, b)) in values.chunks(32).zip(back.chunks(32)).enumerate() {
            let step = a.iter().fold(0f32, |m, v| m.max(v.abs())) / 7.0;
            for (x, y) in a.iter().zip(b) {
                assert!(
                    (x - y).abs() <= step * 0.51 + 1e-2,
                    "block {block}: {x} came back as {y}"
                );
            }
        }
        assert!(back[40] < -890.0, "the largest value keeps its sign");
    }

    use super::engine_gpu_layers;

    #[test]
    fn gpu_layers_count_from_the_top_of_the_model() {
        // nothing asked, nothing offloaded
        assert_eq!(engine_gpu_layers(0, false, 10, 20, 40), 0);
        // the whole middle range: everything from layer 10 up
        assert_eq!(engine_gpu_layers(10, false, 10, 20, 40), 31);
        assert_eq!(engine_gpu_layers(99, false, 10, 20, 40), 31);
        // the top four layers of the range
        assert_eq!(engine_gpu_layers(4, false, 10, 20, 40), 25);
        // the final range: its layers and the output layer
        assert_eq!(engine_gpu_layers(10, false, 30, 40, 40), 11);
        assert_eq!(engine_gpu_layers(3, false, 30, 40, 40), 4);
        // the output layer alone, only where the range holds it
        assert_eq!(engine_gpu_layers(0, true, 30, 40, 40), 1);
        assert_eq!(engine_gpu_layers(0, true, 10, 20, 40), 0);
    }
}
