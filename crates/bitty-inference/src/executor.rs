use async_trait::async_trait;
use bitty_protocol::{ActivationDType, ActivationTensor, AssignedLayerRange, Logits};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExecutorError {
    #[error("activation checksum failed")]
    ChecksumFailed,
    #[error("execution failed: {0}")]
    Failed(String),
    /// A guess was told to stop; the request is where it was before the guess.
    #[error("the guess was stopped")]
    Stopped,
}

#[async_trait]
pub trait LayerExecutor: Send + Sync {
    async fn execute_range(
        &self,
        range: &AssignedLayerRange,
        activation: ActivationTensor,
    ) -> Result<ActivationTensor, ExecutorError>;

    /// UTF-8 fragment for one sampled token id (cluster streaming). Override on real models.
    async fn decode_token_text(&self, token_id: u32) -> String {
        format!("<token:{token_id}>")
    }

    /// Gets ready to serve `range` before the first request: fetch the weights, load them.
    async fn prepare_range(&self, _range: &AssignedLayerRange) -> Result<(), ExecutorError> {
        Ok(())
    }

    /// Drops any per-request state (KV cache, recurrent state) held for `request_id`.
    async fn end_request(&self, _request_id: &str) {}

    /// Stops the guess of `request_id` with this `token_position`, if it is being worked on
    /// or about to be: its `execute_range` then ends with [`ExecutorError::Stopped`].
    async fn stop_guess(&self, _request_id: &str, _token_position: u32) {}

    async fn final_logits(&self, activation: ActivationTensor) -> Result<Logits, ExecutorError> {
        if !activation.verify_checksum() {
            return Err(ExecutorError::ChecksumFailed);
        }
        let token = activation
            .payload
            .chunks_exact(4)
            .last()
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .unwrap_or_default();
        let mut logits = vec![f32::NEG_INFINITY; 32_000];
        let index = (token as usize + 1) % logits.len();
        logits[index] = 0.0;
        Ok(Logits::new(
            activation.request_id,
            activation.token_position,
            logits,
        ))
    }
}

#[async_trait]
pub trait DraftExecutor: Send + Sync {
    async fn propose_tokens(
        &self,
        request_id: &str,
        prefix: &[u32],
        max_tokens: usize,
    ) -> Result<Vec<u32>, ExecutorError>;
}

#[derive(Clone, Debug, Default)]
pub struct FakeLayerExecutor;

#[derive(Clone, Debug, Default)]
pub struct LowBitReferenceExecutor;

#[async_trait]
impl LayerExecutor for FakeLayerExecutor {
    async fn execute_range(
        &self,
        range: &AssignedLayerRange,
        activation: ActivationTensor,
    ) -> Result<ActivationTensor, ExecutorError> {
        if !activation.verify_checksum() {
            return Err(ExecutorError::ChecksumFailed);
        }

        let mut payload = activation.payload;
        let delta = range.len() as u8;
        for byte in &mut payload {
            *byte = byte.wrapping_add(delta);
        }

        Ok(ActivationTensor::new(
            activation.request_id,
            activation.token_position,
            range.start_layer,
            range.end_layer_exclusive,
            activation.shape,
            ActivationDType::Fp16,
            payload,
        ))
    }
}

#[async_trait]
impl LayerExecutor for LowBitReferenceExecutor {
    async fn execute_range(
        &self,
        range: &AssignedLayerRange,
        activation: ActivationTensor,
    ) -> Result<ActivationTensor, ExecutorError> {
        if !activation.verify_checksum() {
            return Err(ExecutorError::ChecksumFailed);
        }

        let scale = range.range_scale();
        let payload = activation
            .payload
            .into_iter()
            .enumerate()
            .map(|(index, byte)| byte.wrapping_add(scale.wrapping_mul(index as u8 + 1)))
            .collect();

        Ok(ActivationTensor::new(
            activation.request_id,
            activation.token_position,
            range.start_layer,
            range.end_layer_exclusive,
            activation.shape,
            activation.dtype,
            payload,
        ))
    }
}

#[async_trait]
impl DraftExecutor for FakeLayerExecutor {
    async fn propose_tokens(
        &self,
        _request_id: &str,
        prefix: &[u32],
        max_tokens: usize,
    ) -> Result<Vec<u32>, ExecutorError> {
        let seed = prefix.last().copied().unwrap_or(0);
        Ok((0..max_tokens)
            .map(|offset| seed + offset as u32 + 1)
            .collect())
    }
}

trait RangeScale {
    fn range_scale(&self) -> u8;
}

impl RangeScale for AssignedLayerRange {
    fn range_scale(&self) -> u8 {
        let quant_scale = self.quantization.bytes_per_weight().max(0.125) * 8.0;
        (self.len() as f64 * quant_scale).round().max(1.0) as u8
    }
}

/// Placeholder for a second inference engine: use with `inference_backend_id: "stub"` on
/// [`bitty_protocol::pb::RegisterWorkerRequest`] so the coordinator rejects unknown backends
/// without coupling workers to one engine.
#[derive(Clone, Debug, Default)]
pub struct StubLayerExecutor;

#[async_trait]
impl LayerExecutor for StubLayerExecutor {
    async fn execute_range(
        &self,
        _range: &AssignedLayerRange,
        _activation: ActivationTensor,
    ) -> Result<ActivationTensor, ExecutorError> {
        Err(ExecutorError::Failed(
            "StubLayerExecutor: second backend not implemented".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitty_protocol::Quantization;

    #[tokio::test]
    async fn fake_executor_advances_activation() {
        let range = AssignedLayerRange {
            start_layer: 0,
            end_layer_exclusive: 2,
            quantization: Quantization::Q4,
            head_elsewhere: false,
        };
        let activation =
            ActivationTensor::new("req", 0, 0, 0, vec![2], ActivationDType::Fp16, vec![1, 2]);
        let output = FakeLayerExecutor
            .execute_range(&range, activation)
            .await
            .unwrap();

        assert_eq!(output.target_layer, 2);
        assert_eq!(output.payload, vec![3, 4]);
    }

    #[tokio::test]
    async fn stub_executor_rejects_execute_range() {
        let range = AssignedLayerRange {
            start_layer: 0,
            end_layer_exclusive: 1,
            quantization: Quantization::Q4,
            head_elsewhere: false,
        };
        let activation =
            ActivationTensor::new("r", 0, 0, 1, vec![1], ActivationDType::Fp16, vec![0u8]);
        let err = StubLayerExecutor
            .execute_range(&range, activation)
            .await
            .unwrap_err();
        assert!(matches!(err, ExecutorError::Failed(_)));
    }
}
