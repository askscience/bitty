//! The head of the model on the leader: the final mixer, the LM head and the MTP block, with no
//! layer of the trunk.
//!
//! When the leader is a faster machine than the one with the last layers, those layers hand
//! their hidden state on and the leader finishes the token: it chooses among the logits and
//! guesses the next tokens with the MTP head, where both cost least. The chain still ends on
//! the leader, so no machine is crossed twice.

use crate::stage_process::{StageOutput, StageProcess, StageProcessConfig, StageProcessError};
use std::collections::HashMap;
use std::path::Path;

/// Requests the head keeps state for at the same time.
const SESSIONS: u32 = 8;

pub struct HeadModel {
    process: StageProcess,
    sessions: HashMap<String, u64>,
    next_session_id: u64,
}

impl std::fmt::Debug for HeadModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeadModel").finish_non_exhaustive()
    }
}

impl HeadModel {
    /// Loads the head of `model`, a file with `layers` trunk layers that holds the head.
    pub fn open(
        engine: &Path,
        model: &Path,
        layers: u32,
        threads: u32,
        rollback: u32,
        round_f16: bool,
        mtp: bool,
    ) -> Result<Self, StageProcessError> {
        let process = StageProcess::spawn(&StageProcessConfig {
            engine: engine.to_path_buf(),
            model: model.to_path_buf(),
            start_layer: layers,
            end_layer_exclusive: layers,
            threads,
            gpu_layers: 0,
            cpu_moe: None,
            context: 8192,
            sessions: SESSIONS,
            top_logits: crate::sampling::top_logits_limit() as u32,
            rollback,
            round_f16,
            mtp,
            no_head: false,
        })?;
        Ok(Self {
            process,
            sessions: HashMap::new(),
            next_session_id: 0,
        })
    }

    /// The token rows of a pass: `hidden` holds the f32 hidden states the last layers gave for
    /// `ids`, which start at `position` of `request`. Gives the logits the way a final stage
    /// does (every row with `every_row`), and up to `want` guesses of the MTP head.
    pub fn finish(
        &mut self,
        request: &str,
        position: u32,
        ids: &[u32],
        hidden: &[u8],
        every_row: bool,
        want: u32,
    ) -> Result<(StageOutput, Vec<(u32, f32)>), StageProcessError> {
        if position == 0 {
            self.next_session_id += 1;
            self.sessions
                .insert(request.to_string(), self.next_session_id);
        }
        let session = *self.sessions.get(request).ok_or_else(|| {
            StageProcessError::Engine(format!("request {request} has no state on the head"))
        })?;
        // a request that wants no guesses leaves the MTP head alone
        if want > 0 {
            self.process.with_tokens(ids.to_vec(), want);
        }
        let result =
            self.process
                .decode_hidden(session, position, ids.len() as u32, hidden, every_row);
        match result {
            Ok(output) => Ok((output, self.process.take_guesses())),
            Err(err) => {
                // the engine dropped the session with the failed request
                self.sessions.remove(request);
                Err(err)
            }
        }
    }

    /// Drops the state of a request.
    pub fn end(&mut self, request: &str) {
        if let Some(session) = self.sessions.remove(request) {
            let _ = self.process.end_session(session);
        }
    }
}

/// The bytes of the head (the output layers, the token table and the blocks past the `layers`
/// of the trunk) in a model file, its other parts included; `None` when it has no LM head.
pub fn head_bytes_in(model: &std::path::Path, layers: u32) -> Option<u64> {
    let mut total = 0u64;
    let mut has_output = false;
    for part in bitty_model::split_parts(&model.to_string_lossy()) {
        let len = std::fs::metadata(&part).ok()?.len();
        let mut want = 16u64 << 20;
        let layout = loop {
            let mut bytes = vec![0u8; want.min(len) as usize];
            use std::io::Read;
            std::fs::File::open(&part)
                .ok()?
                .read_exact(&mut bytes)
                .ok()?;
            match bitty_model::parse_gguf_prefix(&bytes, len) {
                Ok(layout) => break layout,
                Err(_) if want < len => want *= 4,
                Err(_) => return None,
            }
        };
        let mut offsets: Vec<u64> = layout.header.tensors.iter().map(|t| t.offset).collect();
        offsets.sort_unstable();
        let data_len = len.saturating_sub(layout.data_start);
        for tensor in &layout.header.tensors {
            let end = offsets
                .iter()
                .find(|offset| **offset > tensor.offset)
                .copied()
                .unwrap_or(data_len);
            let block = bitty_model::layer_id_from_tensor_name(&tensor.name);
            let head = tensor.name.starts_with("output")
                || tensor.name == "token_embd.weight"
                || block.is_some_and(|block| block >= layers);
            has_output |= tensor.name == "output.weight";
            if head {
                total += end - tensor.offset;
            }
        }
    }
    has_output.then_some(total)
}
