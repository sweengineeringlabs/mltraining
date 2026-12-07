use crate::api::traits::trainable_layer::TrainableLayer;
use crate::api::types::checkpoint::Checkpoint;
use crate::api::types::model_summary::ModelSummary;

/// Save a model checkpoint to disk.
pub fn save_checkpoint<P: AsRef<std::path::Path>>(
    model: &dyn mllayer_api::Layer,
    path: P,
    epoch: usize,
    best_val_loss: f32,
) -> mlautograd::MlResult<()> {
    Checkpoint::create_and_save(model, path, epoch, best_val_loss)
}

/// Load a checkpoint from disk and apply it to a model.
pub fn load_checkpoint<P: AsRef<std::path::Path>>(
    model: &mut dyn TrainableLayer,
    path: P,
) -> mlautograd::MlResult<Checkpoint> {
    Checkpoint::load_and_apply(model, path)
}

/// Produce a human-readable summary of a model's parameter budget.
pub fn model_summary(model: &dyn mllayer_api::Layer) -> String {
    ModelSummary::summarize(model)
}
