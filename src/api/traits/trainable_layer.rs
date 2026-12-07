use mlautograd::Tensor;
use mllayer_api::Layer;

/// Extension of [`mllayer_api::Layer`] exposing mutable parameter slices for optimizers and checkpoint loading.
pub trait TrainableLayer: Layer {
    /// Return mutable references to trainable parameter tensors.
    fn parameters_mut(&mut self) -> Vec<&mut Tensor>;
}
