// @covers: Trainer::new, Trainer::with_grad_clip, Trainer::with_early_stopping,
//          Trainer::with_scheduler, Trainer::with_checkpoint_dir
use mltraining::{
    Adam, AddBackward, ForwardLayerRequest, ForwardLayerResponse, Layer, LayerError, MSELoss,
    MatMulBackward, TapeEntry, Tensor, TrainableLayer, Trainer, TrainerOps, tape,
};

struct TestLinear {
    w: Tensor,
    b: Tensor,
}

impl TestLinear {
    fn new(in_f: usize, out_f: usize) -> Self {
        let mut w = Tensor::zeros([in_f, out_f]);
        w.set_requires_grad(true);
        let mut b = Tensor::zeros([out_f]);
        b.set_requires_grad(true);
        Self { w, b }
    }
}

impl Layer for TestLinear {
    fn forward(&self, req: &ForwardLayerRequest<'_>) -> Result<ForwardLayerResponse, LayerError> {
        let input = req.input();
        let mm = input
            .matmul_raw(&self.w)
            .map_err(|e| LayerError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(MatMulBackward),
                output_id: mm.id(),
                input_ids: vec![input.id(), self.w.id()],
                saved_tensors: vec![input.clone(), self.w.clone()],
            });
        }
        let out = mm
            .add_raw(&self.b)
            .map_err(|e| LayerError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(AddBackward {
                    a_shape: mm.shape().to_vec(),
                    b_shape: self.b.shape().to_vec(),
                }),
                output_id: out.id(),
                input_ids: vec![mm.id(), self.b.id()],
                saved_tensors: vec![],
            });
        }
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

fn make_trainer() -> Trainer<TestLinear, Adam, MSELoss> {
    Trainer::new(TestLinear::new(2, 1), Adam::new(0.01), MSELoss::new())
}

#[test]
fn test_trainer_new_default_options_are_none() {
    let t = make_trainer();
    assert!(t.grad_clip_norm.is_none());
    assert!(t.patience.is_none());
    assert!(t.scheduler.is_none());
    assert!(t.checkpoint_dir.is_none());
}

#[test]
fn test_trainer_with_grad_clip_sets_value() {
    let t = make_trainer().with_grad_clip(0.5);
    assert_eq!(t.grad_clip_norm, Some(0.5));
}

#[test]
fn test_trainer_with_early_stopping_sets_patience() {
    let t = make_trainer().with_early_stopping(10);
    assert_eq!(t.patience, Some(10));
}

#[test]
fn test_trainer_with_checkpoint_dir_sets_path() {
    let t = make_trainer().with_checkpoint_dir("/tmp/test_ckpt");
    assert_eq!(t.checkpoint_dir.as_deref(), Some("/tmp/test_ckpt"));
}

#[test]
fn test_trainer_train_epoch_reduces_loss() {
    let mut trainer = Trainer::new(TestLinear::new(1, 1), Adam::new(0.1), MSELoss::new());
    let input = Tensor::from_vec(vec![1.0], vec![1, 1]).expect("input");
    let target = Tensor::from_vec(vec![2.0], vec![1, 1]).expect("target");
    let batches = vec![(input, target)];

    let loss1 = trainer.train_epoch(&batches).expect("epoch 1");
    let loss2 = trainer.train_epoch(&batches).expect("epoch 2");

    assert!(loss2 <= loss1 + 1e-4, "loss should not increase: {loss1} -> {loss2}");
}
