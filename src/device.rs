use ort::ep;
use ort::session::builder::{AutoDevicePolicy, SessionBuilder};

/// CPU is the reference path. Optional devices depend on the target and runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
#[value(rename_all = "lower")]
pub enum Device {
    #[default]
    Cpu,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    Metal,
    #[cfg(target_os = "macos")]
    CoreMl,
    #[cfg(not(target_os = "macos"))]
    Cuda,
    #[cfg(target_os = "windows")]
    DirectMl,
}

impl Device {
    pub(crate) fn configure(self, builder: SessionBuilder) -> ort::Result<SessionBuilder> {
        let builder = builder.with_auto_device(AutoDevicePolicy::PreferCPU)?;
        let provider = match self {
            Self::Cpu => return Ok(builder),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Self::Metal => return Ok(builder),
            #[cfg(target_os = "macos")]
            Self::CoreMl => ep::CoreML::default()
                .with_model_format(ep::coreml::ModelFormat::NeuralNetwork)
                .with_compute_units(ep::coreml::ComputeUnits::CPUAndGPU)
                .with_low_precision_accumulation_on_gpu(false)
                .build(),
            #[cfg(not(target_os = "macos"))]
            Self::Cuda => ep::CUDA::default().with_tf32(false).build(),
            #[cfg(target_os = "windows")]
            Self::DirectMl => ep::DirectML::default().build(),
        };
        Ok(builder.with_execution_providers([provider.error_on_failure()])?)
    }
}
