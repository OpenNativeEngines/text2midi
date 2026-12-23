use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::device::Device;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::{Tensor, TensorRef};

use crate::graph;
use crate::model::ModelError;

pub(crate) struct Network {
    encoder: Session,
    decoder: Decoder,
}

enum Decoder {
    Onnx(Session),
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    Metal(crate::metal::Metal),
}

fn environment() -> Result<Environment, ModelError> {
    static ENV: Mutex<Option<Environment>> = Mutex::new(None);
    let mut guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = &*guard {
        return Ok(env.clone());
    }
    let path = if let Some(path) = std::env::var_os("ORT_DYLIB_PATH") {
        PathBuf::from(path)
    } else {
        let name =
            std::env::consts::DLL_PREFIX.to_owned() + "onnxruntime" + std::env::consts::DLL_SUFFIX;
        std::env::current_exe()
            .map_err(ModelError::Executable)?
            .with_file_name(name)
    };
    let env = ort::init_from(path)?.with_telemetry(false).build()?;
    *guard = Some(env.clone());
    Ok(env)
}

impl Network {
    pub fn load(checkpoint: Arc<[u8]>, device: Device) -> Result<Self, ModelError> {
        let env = environment()?;
        let session = |graph: Vec<u8>, _accelerate: bool| -> ort::Result<Session> {
            let builder = device.configure(Session::builder(&env)?)?;
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let builder = if _accelerate {
                builder.with_operators(crate::accelerate::domain()?)?
            } else {
                builder
            };
            builder
                .with_intra_threads(4)?
                .with_parallel_execution(false)?
                .with_memory_pattern(false)?
                .with_external_initializer_file_in_memory("pytorch_model.bin", checkpoint.clone())?
                .commit_from_memory(&graph)
        };
        let encoder = session(graph::encoder(), false)?;
        let decoder = match device {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Device::Metal => Decoder::Metal(crate::metal::Metal::load(&checkpoint)?),
            _ => {
                let accelerated = cfg!(all(target_os = "macos", target_arch = "aarch64"))
                    && device == Device::Cpu;
                Decoder::Onnx(session(graph::decoder(accelerated), accelerated)?)
            }
        };
        Ok(Self { encoder, decoder })
    }

    pub fn metal_seconds(&self) -> Option<f64> {
        match &self.decoder {
            Decoder::Onnx(_) => None,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Decoder::Metal(decoder) => Some(decoder.seconds),
        }
    }

    pub fn encode(&mut self, ids: &[i64]) -> ort::Result<Vec<f32>> {
        let output = self.run_encoder(ids)?;
        Ok(output[0].try_extract_tensor::<f32>()?.1.to_vec())
    }

    #[cfg(test)]
    pub fn encode_for_test(&mut self, ids: &[i64]) -> ort::Result<(Vec<f32>, Vec<f32>)> {
        let output = self.run_encoder(ids)?;
        Ok((
            output[0].try_extract_tensor::<f32>()?.1.to_vec(),
            output[1].try_extract_tensor::<f32>()?.1.to_vec(),
        ))
    }

    fn run_encoder(&mut self, ids: &[i64]) -> ort::Result<ort::session::SessionOutputs<'_>> {
        let n = ids.len();
        let indices: Vec<_> = (0..n)
            .flat_map(|i| (0..n).map(move |j| bucket(i, j)))
            .collect();
        let tokens = TensorRef::from_array_view(([n], ids))?;
        let buckets = Tensor::from_array(([n, n], indices))?;
        self.encoder.run(ort::inputs![tokens, buckets])
    }

    pub fn logits(&mut self, prefix: &[i64], memory: &[f32]) -> ort::Result<[f32; 524]> {
        let n = prefix.len();
        self.decode(&prefix[n - active_rows(n)..], n, memory)
    }

    pub(crate) fn decode(
        &mut self,
        tokens: &[i64],
        n: usize,
        memory: &[f32],
    ) -> ort::Result<[f32; 524]> {
        match &mut self.decoder {
            Decoder::Onnx(session) => onnx_logits(session, tokens, n, memory),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Decoder::Metal(decoder) => decoder.logits(tokens, n, memory),
        }
    }
}

/// Scores the next token with the ONNX decoder. `tokens` holds the active suffix
/// of the prefix, `n` the full prefix length that defines the causal mask.
fn onnx_logits(
    session: &mut Session,
    tokens: &[i64],
    n: usize,
    memory: &[f32],
) -> ort::Result<[f32; 524]> {
    let mut mask = vec![0.0_f32; n * n];
    for (i, row) in mask.chunks_exact_mut(n).enumerate() {
        row[i + 1..].fill(f32::NEG_INFINITY);
    }
    let tokens = TensorRef::from_array_view(([tokens.len()], tokens))?;
    let memory = TensorRef::from_array_view(([memory.len() / 1536, 1536], memory))?;
    let mask = Tensor::from_array(([n, n], mask))?;
    let heads = Tensor::from_array(([3], vec![-1_i64, n as i64, 96]))?;
    let output = session.run(ort::inputs![tokens, memory, mask, heads])?;
    output[0]
        .try_extract_tensor::<f32>()?
        .1
        .try_into()
        .map_err(|_| ort::Error::new("Expected 524 REMI scores"))
}

/// Each self-attention head spans n consecutive 96-wide blocks. All other
/// layers operate per 768-wide row. A boundary shared by both layouts separates
/// independent groups, so only the last of gcd(n, 8) groups can affect the score.
fn active_rows(n: usize) -> usize {
    let groups = [8, 4, 2, 1]
        .into_iter()
        .find(|&g| n.is_multiple_of(g))
        .unwrap();
    n / groups
}

/// FLAN-T5 uses 16 buckets per direction, with exact distances below eight.
fn bucket(query: usize, key: usize) -> i64 {
    let direction = if key > query { 16 } else { 0 };
    let distance = query.abs_diff(key);
    direction
        + if distance < 8 {
            distance as i64
        } else {
            (8 + ((distance as f32 / 8.0).log2() * 2.0) as i64).min(15)
        }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_keeps_the_shortest_suffix_of_complete_attention_heads() {
        for length in 1_usize..=2000 {
            let rows = active_rows(length);
            let aligned = (1..=length).find(|r| (r * 8).is_multiple_of(length));
            assert_eq!(Some(rows), aligned, "prefix {length}");
        }
    }
}
