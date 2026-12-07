// @covers: ModelSummary
use mltraining::{ForwardLayerRequest, ForwardLayerResponse, Layer, LayerError, Tensor, model_summary};

struct TestLinear {
    w: Tensor,
    b: Tensor,
}

impl TestLinear {
    fn new(in_f: usize, out_f: usize) -> Self {
        let mut w = Tensor::ones([in_f, out_f]);
        w.set_requires_grad(true);
        let mut b = Tensor::zeros([out_f]);
        b.set_requires_grad(true);
        Self { w, b }
    }
}

impl Layer for TestLinear {
    fn forward(&self, req: &ForwardLayerRequest<'_>) -> Result<ForwardLayerResponse, LayerError> {
        let out = req
            .input()
            .matmul_raw(&self.w)
            .and_then(|m| m.add_raw(&self.b))
            .map_err(|e| LayerError::InvalidConfig(e.to_string()))?;
        Ok(ForwardLayerResponse::new(out))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.w, &self.b]
    }
}

#[test]
fn test_model_summary_contains_total_parameters() {
    let layer = TestLinear::new(3, 2);
    let s = model_summary(&layer);
    assert!(s.contains("Total parameters:     8"), "got: {s}");
}

#[test]
fn test_model_summary_contains_trainable_parameters() {
    let layer = TestLinear::new(4, 1);
    let s = model_summary(&layer);
    assert!(s.contains("Trainable parameters: 5"), "got: {s}");
}

#[test]
fn test_model_summary_contains_memory_estimate() {
    let layer = TestLinear::new(2, 2);
    let s = model_summary(&layer);
    assert!(s.contains("Memory estimate:"), "got: {s}");
}
