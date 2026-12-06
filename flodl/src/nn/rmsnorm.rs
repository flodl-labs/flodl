use crate::autograd::Variable;
use crate::tensor::{DType, Device, Result, Tensor, TensorOptions};

use super::Module;
use super::parameter::Parameter;

/// Root Mean Square Layer Normalization.
///
/// Normalizes the last dimension without centering (no bias subtraction),
/// making it cheaper than LayerNorm. Used in LLaMA, Gemma, and other
/// modern architectures.
///
/// Formula: `y = x * rsqrt(mean(x^2) + eps) * weight`, through libtorch's
/// native `rms_norm` for PyTorch numerical parity.
pub struct RMSNorm {
    pub weight: Parameter,
    eps: f64,
}

impl RMSNorm {
    /// Create an RMSNorm normalizing over the last `size` elements on CPU.
    pub fn new(size: i64) -> Result<Self> {
        Self::on_device(size, Device::CPU)
    }

    /// Create an RMSNorm on a specific device.
    pub fn on_device(size: i64, device: Device) -> Result<Self> {
        let opts = TensorOptions {
            dtype: DType::Float32,
            device,
        };
        let weight = Variable::new(Tensor::ones(&[size], opts)?, true);

        Ok(RMSNorm {
            weight: Parameter {
                variable: weight,
                name: "weight".into(),
            },
            eps: 1e-5,
        })
    }

    /// Set epsilon for numerical stability (default: 1e-5).
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }
}

impl Module for RMSNorm {
    fn name(&self) -> &str {
        "rmsnorm"
    }

    fn forward(&self, input: &Variable) -> Result<Variable> {
        let size = self.weight.variable.shape()[0];
        crate::autograd::rms_norm(input, Some(&self.weight.variable), size, self.eps)
    }

    fn parameters(&self) -> Vec<Parameter> {
        vec![self.weight.clone()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::test_device;

    #[test]
    fn the_native_kernel_matches_the_written_out_formula_and_its_gradient() {
        let device = test_device();
        let norm = RMSNorm::on_device(6, device).unwrap().eps(1e-6);
        let data: Vec<f32> = (0..24).map(|i| ((i * 7) % 11) as f32 * 0.3 - 1.4).collect();
        let w: Vec<f32> = (0..6).map(|i| 0.5 + i as f32 * 0.25).collect();
        let wt = Tensor::from_f32(&w, &[6], device).unwrap();
        norm.weight
            .variable
            .data()
            .detach()
            .unwrap()
            .copy_(&wt, false)
            .unwrap();

        let run = |native: bool| {
            let x = Variable::new(Tensor::from_f32(&data, &[2, 2, 6], device).unwrap(), true);
            let y = if native {
                norm.forward(&x).unwrap()
            } else {
                let rms = x
                    .pow_scalar(2.0)
                    .unwrap()
                    .mean_dim(-1, true)
                    .unwrap()
                    .add_scalar(1e-6)
                    .unwrap()
                    .sqrt()
                    .unwrap();
                x.div(&rms).unwrap().mul(&norm.weight.variable).unwrap()
            };
            norm.weight.variable.zero_grad_set_to_none();
            y.pow_scalar(3.0)
                .unwrap()
                .sum()
                .unwrap()
                .backward()
                .unwrap();
            (
                y.data().to_f32_vec().unwrap(),
                x.grad().unwrap().to_f32_vec().unwrap(),
                norm.weight.variable.grad().unwrap().to_f32_vec().unwrap(),
            )
        };
        let (native, written) = (run(true), run(false));
        for (name, a, b) in [
            ("output", &native.0, &written.0),
            ("input gradient", &native.1, &written.1),
            ("weight gradient", &native.2, &written.2),
        ] {
            let worst = a
                .iter()
                .zip(b)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 1e-4, "{name} differs by {worst}");
        }
    }

    #[test]
    fn test_rmsnorm_shape() {
        let device = test_device();
        let norm = RMSNorm::on_device(4, device).unwrap();
        let x = Variable::new(
            Tensor::randn(&[2, 3, 4], crate::tensor::test_opts()).unwrap(),
            false,
        );
        let y = norm.forward(&x).unwrap();
        assert_eq!(y.shape(), vec![2, 3, 4]);
    }

    #[test]
    fn test_rmsnorm_unit_rms() {
        let device = test_device();
        let norm = RMSNorm::on_device(4, device).unwrap();
        // Input with known RMS: [1, 1, 1, 1] → RMS=1 → output ≈ [1, 1, 1, 1]
        let x = Variable::new(
            Tensor::ones(&[1, 4], crate::tensor::test_opts()).unwrap(),
            false,
        );
        let y = norm.forward(&x).unwrap().data().to_f32_vec().unwrap();
        for v in &y {
            assert!((v - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn test_rmsnorm_gradient() {
        let device = test_device();
        let norm = RMSNorm::on_device(4, device).unwrap();
        let x = Variable::new(
            Tensor::randn(&[2, 4], crate::tensor::test_opts()).unwrap(),
            true,
        );
        let y = norm.forward(&x).unwrap();
        let loss = y.sum().unwrap();
        loss.backward().unwrap();

        let grad = x.grad().unwrap();
        assert_eq!(grad.shape(), vec![2, 4]);
        // Weight should also have gradients
        let w_grad = norm.weight.variable.grad().unwrap();
        assert_eq!(w_grad.shape(), vec![4]);
    }

    #[test]
    fn test_rmsnorm_parameters() {
        let norm = RMSNorm::new(8).unwrap();
        let params = norm.parameters();
        assert_eq!(params.len(), 1);
        assert_eq!(params[0].name, "weight");
    }
}
