// @covers: mllayer-api integration via mltraining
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
fn test_linear_forward_produces_correct_output_shape() {
    let layer = TestLinear::new(4, 2);
    let input = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4]).expect("input");
    let output = layer.forward(&ForwardLayerRequest::new(&input)).expect("forward");
    assert_eq!(output.output().shape(), &[1, 2]);
}

#[test]
fn test_sequential_forward_chains_layers() {
    let model = TestSequential(vec![TestLinear::new(4, 3), TestLinear::new(3, 1)]);
    let input = Tensor::from_vec(vec![1.0, 0.5, -1.0, 2.0], vec![1, 4]).expect("input");
    let output = model.forward(&ForwardLayerRequest::new(&input)).expect("forward");
    assert_eq!(output.output().shape(), &[1, 1]);
}

#[test]
fn test_model_summary_via_mllayers_layer() {
    let model = TestLinear::new(3, 2);
    let summary = model_summary(&model);
    assert!(summary.contains("Total parameters:     8"));
    assert!(summary.contains("Trainable parameters: 8"));
}

#[test]
fn test_layer_parameters_count_matches_architecture() {
    let layer = TestLinear::new(5, 3);
    let total: usize = layer.parameters().iter().map(|p| p.numel()).sum();
    assert_eq!(total, 18);
}
