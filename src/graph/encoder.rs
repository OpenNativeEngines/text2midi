use super::{Builder, FLOAT, INT64, int, ints, value};

/// FLAN-T5 Base encoder for one unpadded caption. Every attention mask bit is one.
pub fn encoder() -> Vec<u8> {
    let inputs = vec![
        value("ids", INT64, &[-1]),
        value("buckets", INT64, &[-1, -1]),
    ];
    let mut g = Builder::new("flan-t5", inputs);
    let embedding = g.weight("encoder.shared.weight");
    let mut x = g.op("Gather", &[&embedding, "ids"]);
    let bias =
        g.weight("encoder.encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight");
    let bias = g.op("Gather", &[&bias, "buckets"]);
    let bias = g.transpose(&bias, &[2, 0, 1]);
    for i in 0..12 {
        let block = format!("encoder.encoder.block.{i}.layer");
        let norm = g.rms_norm(&x, &format!("{block}.0.layer_norm.weight"));
        let attention = g.t5_attention(&norm, &bias, &format!("{block}.0.SelfAttention"));
        x = g.op("Add", &[&x, &attention]);
        let norm = g.rms_norm(&x, &format!("{block}.1.layer_norm.weight"));
        let ff = format!("{block}.1.DenseReluDense");
        let gate = g.linear(&norm, &format!("{ff}.wi_0"), false);
        let gate = g.gelu(&gate);
        let up = g.linear(&norm, &format!("{ff}.wi_1"), false);
        let gated = g.op("Mul", &[&up, &gate]);
        let down = g.linear(&gated, &format!("{ff}.wo"), false);
        x = g.op("Add", &[&x, &down]);
    }
    let memory = g.rms_norm(&x, "encoder.encoder.final_layer_norm.weight");
    let projections = g.cross_projections(&memory);
    g.graph
        .outputs
        .push(value(&projections, FLOAT, &[-1, 1536]));
    #[cfg(test)]
    g.graph.outputs.push(value(&memory, FLOAT, &[-1, 768]));
    g.build()
}

impl Builder {
    /// Project the caption once. The decoder only changes the query per step.
    fn cross_projections(&mut self, memory: &str) -> String {
        let layers: Vec<_> = (0..18)
            .map(|i| {
                let name = format!("decoder.layers.{i}.multihead_attn.in_proj");
                let weight = self.rows(&format!("{name}_weight"), 768, 1536);
                let bias = self.rows(&format!("{name}_bias"), 768, 1536);
                self.gemm(memory, &weight, Some(&bias))
            })
            .collect();
        let inputs: Vec<_> = layers.iter().map(String::as_str).collect();
        self.node("Concat", &inputs, vec![int("axis", 0)])
    }

    fn rms_norm(&mut self, x: &str, name: &str) -> String {
        let squared = self.op("Mul", &[x, x]);
        let mean = self.node("ReduceMean", &[&squared], vec![ints("axes", &[-1])]);
        let epsilon = self.scalar(1e-6);
        let variance = self.op("Add", &[&mean, &epsilon]);
        let rms = self.op("Sqrt", &[&variance]);
        let scale = self.op("Reciprocal", &[&rms]);
        let norm = self.op("Mul", &[x, &scale]);
        let weight = self.weight(name);
        self.op("Mul", &[&norm, &weight])
    }

    fn t5_attention(&mut self, x: &str, bias: &str, name: &str) -> String {
        let mut project = |part: &str, axes: &[i64]| {
            let input = self.linear(x, &format!("{name}.{part}"), false);
            let heads = self.reshape(&input, &[-1, 12, 64]);
            self.transpose(&heads, axes)
        };
        let q = project("q", &[1, 0, 2]);
        let k = project("k", &[1, 2, 0]);
        let v = project("v", &[1, 0, 2]);
        let scores = self.op("MatMul", &[&q, &k]);
        let scores = self.op("Add", &[&scores, bias]);
        let attention = self.op("Softmax", &[&scores]);
        let output = self.op("MatMul", &[&attention, &v]);
        let ordered = self.transpose(&output, &[1, 0, 2]);
        let merged = self.reshape(&ordered, &[-1, 768]);
        self.linear(&merged, &format!("{name}.o"), false)
    }

    fn gelu(&mut self, x: &str) -> String {
        let half = self.scalar(0.5);
        let one = self.scalar(1.0);
        let coefficient = self.scalar(0.044715);
        let scale = self.scalar((2.0 / std::f32::consts::PI).sqrt());
        let squared = self.op("Mul", &[x, x]);
        let cubed = self.op("Mul", &[&squared, x]);
        let correction = self.op("Mul", &[&cubed, &coefficient]);
        let corrected = self.op("Add", &[x, &correction]);
        let scaled = self.op("Mul", &[&corrected, &scale]);
        let tanh = self.op("Tanh", &[&scaled]);
        let offset = self.op("Add", &[&tanh, &one]);
        let x_half = self.op("Mul", &[x, &half]);
        self.op("Mul", &[&x_half, &offset])
    }
}
