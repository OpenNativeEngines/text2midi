use crate::device::Device;
use crate::network::Network;
use crate::tokenizer::Tokenizer;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("Cannot locate the executable: {0}. Set ORT_DYLIB_PATH to the library file")]
    Executable(std::io::Error),
    #[error("Cannot initialize the tokenizer: {0}")]
    Text(#[from] sentencepiece::SentencePieceError),
    #[error("Cannot load ONNX Runtime: {0}. Set ORT_DYLIB_PATH to the library file")]
    Runtime(#[from] ort::LoadDynamicError),
    #[error("Cannot initialize inference: {0}")]
    Inference(#[from] ort::Error),
    #[error("Cannot read {path}: {source}")]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path} has {actual} bytes, expected {expected}")]
    Size {
        path: PathBuf,
        actual: u64,
        expected: u64,
    },
    #[error("SHA-256 mismatch for {path}. Expected {expected}, got {actual}")]
    Digest {
        path: PathBuf,
        expected: &'static str,
        actual: String,
    },
}

struct Asset(&'static str, u64, &'static str);

const CHECKPOINT: Asset = Asset(
    "pytorch_model.bin",
    901_867_614,
    "d94e8d7dda9207ed734268933629d4a4b7a1a6ce84c77299f610d3470448bfc1",
);
const CONFIG: Asset = Asset(
    "flan-t5-base/config.json",
    1404,
    "7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940",
);
const SPECIAL: Asset = Asset(
    "flan-t5-base/special_tokens_map.json",
    2201,
    "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f",
);
const TOKENIZER: Asset = Asset(
    "flan-t5-base/tokenizer_config.json",
    2537,
    "4c55124402e4ce48c7125d04b9af152a125eda9e7c80829f8f99f2ec69f3f68d",
);
const PIECES: Asset = Asset(
    "flan-t5-base/spiece.model",
    791_656,
    "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
);

impl Asset {
    fn open(&self, root: &Path) -> Result<File, ModelError> {
        let path = root.join(self.0);
        let read_error = |source| ModelError::Read {
            path: path.clone(),
            source,
        };
        let file = File::open(&path).map_err(read_error)?;
        let actual = file.metadata().map_err(read_error)?.len();
        if actual != self.1 {
            return Err(ModelError::Size {
                path,
                actual,
                expected: self.1,
            });
        }
        Ok(file)
    }

    fn verify(&self, root: &Path, mut file: File) -> Result<Arc<[u8]>, ModelError> {
        let path = root.join(self.0);
        // SAFETY: all-zero bytes are valid u8 values. Read into the same allocation
        // ONNX Runtime uses to avoid copying a second 900 MB checkpoint.
        let mut bytes = unsafe { Arc::<[u8]>::new_zeroed_slice(self.1 as usize).assume_init() };
        file.read_exact(Arc::get_mut(&mut bytes).unwrap())
            .map_err(|source| ModelError::Read {
                path: path.clone(),
                source,
            })?;
        let actual = hex::encode(Sha256::digest(&bytes));
        if actual != self.2 {
            return Err(ModelError::Digest {
                path,
                actual,
                expected: self.2,
            });
        }
        Ok(bytes)
    }
}

pub struct Engine {
    verification_time: Duration,
    pub(crate) defaults: crate::preferences::Defaults,
    pub(crate) device: Device,
    pub(crate) network: Network,
    pub(crate) tokenizer: Tokenizer,
}

impl Engine {
    /// Time spent reading and checking the five original files during this load.
    pub fn verification_time(&self) -> Duration {
        self.verification_time
    }

    /// Load the five pinned files under `model_dir/text2midi` for CPU inference.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, ModelError> {
        Self::load_on(model_dir, Device::Cpu)
    }

    /// Load once per device and reuse the engine for successive requests.
    /// The process shares the ONNX Runtime selected at its first successful load.
    pub fn load_on(model_dir: impl AsRef<Path>, device: Device) -> Result<Self, ModelError> {
        let start = Instant::now();
        let root = model_dir.as_ref().join("text2midi");
        let file = CHECKPOINT.open(&root)?;
        for asset in [CONFIG, SPECIAL, TOKENIZER] {
            asset.verify(&root, asset.open(&root)?)?;
        }
        let pieces = PIECES.verify(&root, PIECES.open(&root)?)?;
        let checkpoint = CHECKPOINT.verify(&root, file)?;
        let verification_time = start.elapsed();
        let tokenizer = Tokenizer::new(&pieces)?;
        let network = Network::load(checkpoint, device)?;
        Ok(Self {
            network,
            tokenizer,
            device,
            verification_time,
            defaults: Default::default(),
        })
    }
}
