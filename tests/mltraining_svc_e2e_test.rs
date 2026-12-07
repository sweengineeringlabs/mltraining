// @covers: save_checkpoint, load_checkpoint, model_summary
use mltraining::{
    ForwardLayerRequest, ForwardLayerResponse, Layer, LayerError, Tensor, TrainableLayer,
    load_checkpoint, model_summary, save_checkpoint,
};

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
fn test_save_and_load_checkpoint_round_trip() {
    let model = TestLinear::new(3, 1);
    let tmp = std::env::temp_dir().join("mltraining_svc_test_ckpt.bin");

    save_checkpoint(&model, &tmp, 1, 0.42).expect("save_checkpoint");
    let mut dst = TestLinear::new(3, 1);
    let ckpt = load_checkpoint(&mut dst, &tmp).expect("load_checkpoint");

    assert_eq!(ckpt.epoch, 1);
    assert!((ckpt.best_val_loss - 0.42).abs() < 1e-6);

    let src_params: Vec<f32> = model.parameters().iter().flat_map(|p| p.to_vec()).collect();
    let dst_params: Vec<f32> = dst.parameters().iter().flat_map(|p| p.to_vec()).collect();
    assert_eq!(src_params, dst_params, "restored params must match original");

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_model_summary_wraps_layer() {
    let layer = TestLinear::new(2, 2);
    let s = model_summary(&layer);
    assert!(s.contains("Total parameters:     6"), "got: {s}");
}
