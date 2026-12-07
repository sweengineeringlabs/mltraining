// @covers: CheckpointOps::save_to, CheckpointOps::load_into_model
use mltraining::{Checkpoint, CheckpointOps, ForwardLayerRequest, ForwardLayerResponse, Layer, LayerError, Tensor, TrainableLayer};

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

impl TrainableLayer for TestLinear {
    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.w, &mut self.b]
    }
}

#[test]
fn test_checkpoint_ops_save_to_and_load_into_model() {
    let src = TestLinear::new(2, 1);
    let ckpt = Checkpoint::from_model(&src, 3, 0.25);
    let tmp = std::env::temp_dir().join("test_checkpoint_ops.bin");

    ckpt.save_to(&tmp).expect("save_to");

    let loaded = Checkpoint::load(&tmp).expect("load");
    let mut dst = TestLinear::new(2, 1);
    loaded.load_into_model(&mut dst).expect("load_into_model");

    let src_data: Vec<f32> = src.parameters().iter().flat_map(|p| p.to_vec()).collect();
    let dst_data: Vec<f32> = dst.parameters().iter().flat_map(|p| p.to_vec()).collect();
    assert_eq!(src_data, dst_data, "parameters should match after restore");
    let _ = std::fs::remove_file(&tmp);
}
