use crate::api::types::model_summary::ModelSummary;
use mllayer_api::Layer;

impl ModelSummary {
    /// Produce a human-readable summary of a model's parameter budget.
    pub(crate) fn summarize(model: &dyn Layer) -> String {
        let params = model.parameters();

        let total_params: usize = params.iter().map(|p| p.numel()).sum();
        let trainable_params: usize = params.iter()
            .filter(|p| p.requires_grad())
            .map(|p| p.numel())
            .sum();
        let memory_bytes = total_params * std::mem::size_of::<f32>();

        let mut out = String::new();
        out.push_str("===== Model Summary =====\n");
        out.push_str(&format!("Total parameters:     {total_params}\n"));
        out.push_str(&format!("Trainable parameters: {trainable_params}\n"));
        out.push_str(&format!("Memory estimate:      {} bytes", memory_bytes));

        if memory_bytes >= 1024 * 1024 {
            let mb = memory_bytes as f64 / (1024.0 * 1024.0);
            out.push_str(&format!(" ({mb:.2} MB)"));
        } else if memory_bytes >= 1024 {
            let kb = memory_bytes as f64 / 1024.0;
            out.push_str(&format!(" ({kb:.2} KB)"));
        }

        out.push('\n');
        out.push_str("=========================");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlautograd::Tensor;
    use mllayer_api::{ForwardLayerRequest, ForwardLayerResponse, LayerError};

    struct TestLinear(Tensor, Tensor);
    impl TestLinear {
        fn new(in_f: usize, out_f: usize) -> Self {
            let mut w = Tensor::zeros([in_f, out_f]);
            w.set_requires_grad(true);
            let mut b = Tensor::zeros([out_f]);
            b.set_requires_grad(true);
            Self(w, b)
        }
    }
    impl Layer for TestLinear {
        fn forward(&self, req: &ForwardLayerRequest<'_>) -> Result<ForwardLayerResponse, LayerError> {
            let out = req
                .input()
                .matmul_raw(&self.0)
                .and_then(|m| m.add_raw(&self.1))
                .map_err(|e| LayerError::InvalidConfig(e.to_string()))?;
            Ok(ForwardLayerResponse::new(out))
        }
        fn parameters(&self) -> Vec<&Tensor> {
            vec![&self.0, &self.1]
        }
    }

    /// @covers: summarize
    #[test]
    fn test_summarize_contains_total_parameters() {
        let layer = TestLinear::new(4, 3);
        let s = ModelSummary::summarize(&layer);
        assert!(s.contains("Total parameters:     15"), "got: {s}");
        assert!(s.contains("Trainable parameters: 15"));
        assert!(s.contains("60 bytes"));
    }
}
