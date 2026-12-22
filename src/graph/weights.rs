use std::collections::BTreeMap;

use super::{Builder, FLOAT, Tensor};

pub(super) struct Layout {
    offset: i64,
    dims: Vec<i64>,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn decoder_weights(bytes: &[u8]) -> impl Iterator<Item = (&'static str, &[u8])> {
    index()
        .into_iter()
        .filter(|(name, _)| !name.starts_with("encoder."))
        .map(|(name, layout)| {
            let start = layout.offset as usize;
            let length = layout.dims.iter().product::<i64>() as usize * 4;
            (name, &bytes[start..start + length])
        })
}

/// Only the checked-in index is parsed. The checkpoint remains an opaque buffer.
pub(super) fn index() -> BTreeMap<&'static str, Layout> {
    include_str!("../../assets/tensors.tsv")
        .lines()
        .map(|line| {
            let (name, data) = line.split_once('\t').expect("tensor name");
            let mut fields = data
                .split_whitespace()
                .map(|s| s.parse().expect("tensor layout"));
            (
                name,
                Layout {
                    offset: fields.next().expect("offset"),
                    dims: fields.collect(),
                },
            )
        })
        .collect()
}

impl Builder {
    pub(super) fn weight(&mut self, name: &str) -> String {
        self.rows(name, 0, self.layouts[name].dims[0])
    }

    /// Take contiguous rows directly from a packed projection.
    pub(super) fn rows(&mut self, name: &str, start: i64, count: i64) -> String {
        let entry = &self.layouts[name];
        let mut dims = entry.dims.clone();
        let stride = dims[1..].iter().product::<i64>() * 4;
        assert!(start >= 0 && count > 0 && start + count <= dims[0]);
        dims[0] = count;
        let offset = entry.offset + start * stride;
        let length = count * stride;
        self.constant(Tensor {
            dims,
            dtype: FLOAT,
            location: 1,
            external_data: [
                ("location".into(), "pytorch_model.bin".into()),
                ("offset".into(), offset.to_string()),
                ("length".into(), length.to_string()),
            ]
            .into(),
            ..Default::default()
        })
    }
}
