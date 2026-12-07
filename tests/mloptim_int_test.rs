// @covers: mloptim integration via mltraining
use mloptim::{Adam, AdamW, SGD};
use mltraining::{
    ForwardLayerRequest, ForwardLayerResponse, Layer, LayerError, MSELoss, Tensor,
    TrainableLayer, Trainer, TrainerOps,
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
fn test_adam_optimizer_via_trainer_train_epoch() {
    let mut trainer = Trainer::new(TestLinear::new(2, 1), Adam::new(0.01), MSELoss::new());
    let input = Tensor::from_vec(vec![1.0, 2.0], vec![1, 2]).expect("input");
    let target = Tensor::from_vec(vec![1.0], vec![1, 1]).expect("target");
    let batches = vec![(input, target)];
    let loss = trainer.train_epoch(&batches).expect("train_epoch");
    assert!(loss.is_finite(), "loss should be finite: {loss}");
}

#[test]
fn test_adamw_optimizer_via_trainer() {
    let mut trainer = Trainer::new(TestLinear::new(2, 1), AdamW::new(0.01), MSELoss::new());
    let input = Tensor::from_vec(vec![1.0, 2.0], vec![1, 2]).expect("input");
    let target = Tensor::from_vec(vec![1.0], vec![1, 1]).expect("target");
    let batches = vec![(input, target)];
    let loss = trainer.train_epoch(&batches).expect("train_epoch");
    assert!(loss.is_finite(), "loss should be finite: {loss}");
}

#[test]
fn test_sgd_optimizer_via_trainer() {
    let mut trainer = Trainer::new(TestLinear::new(2, 1), SGD::new(0.01), MSELoss::new());
    let input = Tensor::from_vec(vec![1.0, 2.0], vec![1, 2]).expect("input");
    let target = Tensor::from_vec(vec![1.0], vec![1, 1]).expect("target");
    let batches = vec![(input, target)];
    let loss = trainer.train_epoch(&batches).expect("train_epoch");
    assert!(loss.is_finite(), "loss should be finite: {loss}");
}

#[test]
fn test_trainer_predict_returns_correct_shape() {
    let mut trainer = Trainer::new(TestLinear::new(3, 2), Adam::new(0.01), MSELoss::new());
    let input = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![1, 3]).expect("input");
    let output = trainer.predict(&input).expect("predict");
    assert_eq!(output.shape(), &[1, 2]);
}
