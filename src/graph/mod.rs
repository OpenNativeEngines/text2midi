mod decoder;
mod encoder;
mod proto;
mod weights;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) use weights::decoder_weights;

use std::collections::BTreeMap;

use prost::Message;
use proto::*;
use weights::Layout;

pub use decoder::decoder;
pub use encoder::encoder;

const FLOAT: i32 = 1;
const INT64: i32 = 7;
pub(crate) const DOMAIN: &str = "org.opennativeengines.text2midi";

struct Builder {
    accelerate: bool,
    graph: Graph,
    layouts: BTreeMap<&'static str, Layout>,
}

impl Builder {
    fn new(name: &str, inputs: Vec<Value>) -> Self {
        Self {
            accelerate: false,
            graph: Graph {
                name: name.into(),
                inputs,
                ..Default::default()
            },
            layouts: weights::index(),
        }
    }

    fn build(self) -> Vec<u8> {
        let mut opsets = vec![Opset {
            domain: String::new(),
            version: 17,
        }];
        if self.accelerate {
            opsets.push(Opset {
                domain: DOMAIN.into(),
                version: 1,
            });
        }
        Model {
            ir_version: 9,
            graph: self.graph,
            opsets,
        }
        .encode_to_vec()
    }

    fn node(&mut self, op: &str, inputs: &[&str], attributes: Vec<Attribute>) -> String {
        let [output] = self.outputs(op, inputs, attributes);
        output
    }

    fn outputs<const N: usize>(
        &mut self,
        op: &str,
        inputs: &[&str],
        attributes: Vec<Attribute>,
    ) -> [String; N] {
        let names = std::array::from_fn(|i| format!("v{}_{}", self.graph.nodes.len(), i));
        self.graph.nodes.push(Node {
            domain: if op == "Projection" {
                DOMAIN.into()
            } else {
                String::new()
            },
            op: op.into(),
            inputs: inputs.iter().map(|&s| s.to_owned()).collect(),
            outputs: names.to_vec(),
            attributes,
        });
        names
    }

    fn op(&mut self, op: &str, inputs: &[&str]) -> String {
        self.node(op, inputs, vec![])
    }

    fn constant(&mut self, mut tensor: Tensor) -> String {
        let name = format!("c{}", self.graph.initializers.len());
        tensor.name.clone_from(&name);
        self.graph.initializers.push(tensor);
        name
    }

    fn scalar(&mut self, val: f32) -> String {
        self.constant(Tensor {
            dtype: FLOAT,
            floats: vec![val],
            ..Default::default()
        })
    }

    fn ints(&mut self, vals: &[i64]) -> String {
        self.constant(Tensor {
            dtype: INT64,
            dims: vec![vals.len() as i64],
            ints: vals.to_vec(),
            ..Default::default()
        })
    }

    fn reshape(&mut self, x: &str, dims: &[i64]) -> String {
        let shape = self.ints(dims);
        self.op("Reshape", &[x, &shape])
    }

    fn transpose(&mut self, x: &str, perm: &[i64]) -> String {
        self.node("Transpose", &[x], vec![ints("perm", perm)])
    }

    fn linear(&mut self, x: &str, name: &str, bias: bool) -> String {
        let w = self.weight(&format!("{name}.weight"));
        let b = bias.then(|| self.weight(&format!("{name}.bias")));
        self.gemm(x, &w, b.as_deref())
    }

    fn gemm(&mut self, x: &str, w: &str, bias: Option<&str>) -> String {
        if self.accelerate {
            let y = self.op("Projection", &[x, w]);
            return match bias {
                Some(bias) => self.op("Add", &[&y, bias]),
                None => y,
            };
        }
        let mut inputs = vec![x, w];
        inputs.extend(bias);
        self.node("Gemm", &inputs, vec![int("transB", 1)])
    }
}

fn value(name: &str, dtype: i32, dims: &[i64]) -> Value {
    let dims = dims
        .iter()
        .map(|&n| Dimension {
            value: (n >= 0).then_some(n),
        })
        .collect();
    let tensor = TensorType {
        dtype,
        shape: Shape { dims },
    };
    Value {
        name: name.into(),
        ty: Type { tensor },
    }
}

fn int(name: &str, n: i64) -> Attribute {
    Attribute {
        name: name.into(),
        kind: 2,
        int: Some(n),
        ..Default::default()
    }
}

fn ints(name: &str, ns: &[i64]) -> Attribute {
    Attribute {
        name: name.into(),
        kind: 7,
        ints: ns.to_vec(),
        ..Default::default()
    }
}
