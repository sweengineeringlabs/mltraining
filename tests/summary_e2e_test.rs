// @covers: model_summary, ModelSummary::summarize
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

struct TestSequential(Vec<TestLinear>);

impl Layer for TestSequential {
    fn forward(&self, req: &ForwardLayerRequest<'_>) -> Result<ForwardLayerResponse, LayerError> {
        let mut cur = req.input().clone();
        for layer in &self.0 {
            cur = layer.forward(&ForwardLayerRequest::new(&cur))?.output().clone();
        }
        Ok(ForwardLayerResponse::new(cur))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        self.0.iter().flat_map(|l| l.parameters()).collect()
    }
}

#[test]
fn test_free_fn_model_summary_single_linear() {
    let layer = TestLinear::new(4, 3);
    let summary = model_summary(&layer);
    assert!(summary.contains("Total parameters:     15"));
    assert!(summary.contains("Trainable parameters: 15"));
    assert!(summary.contains("60 bytes"));
}

#[test]
fn test_model_summary_summarize_sequential() {
    let model = TestSequential(vec![TestLinear::new(10, 5), TestLinear::new(5, 2)]);
    let summary = model_summary(&model);
    assert!(summary.contains("Total parameters:     67"));
    assert!(summary.contains("Trainable parameters: 67"));
    assert!(summary.contains("268 bytes"));
}
