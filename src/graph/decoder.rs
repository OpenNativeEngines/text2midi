use super::{Builder, FLOAT, INT64, int, value};

pub fn decoder(accelerate: bool) -> Vec<u8> {
    let inputs = vec![
        value("tokens", INT64, &[-1]),
        value("memory", FLOAT, &[-1, 1536]),
        value("mask", FLOAT, &[-1, -1]),
        value("head_shape", INT64, &[3]),
    ];
    let mut g = Builder::new("text2midi", inputs);
    g.accelerate = accelerate;
    let embedding = g.weight("input_emb.weight");
    let scale = g.scalar(768_f32.sqrt());
    let first = g.rows("pos_encoder.pe", 0, 1);
    let position = g.reshape(&first, &[1, 768]);
    let input = g.op("Gather", &[&embedding, "tokens"]);
    let scaled = g.op("Mul", &[&input, &scale]);
    let mut x = g.op("Add", &[&scaled, &position]);
    let projections: [_; 18] = g.outputs("Split", &["memory"], vec![int("axis", 0)]);
    for (layer, kv) in projections.iter().enumerate() {
        let name = format!("decoder.layers.{layer}");
        let self_attn = g.self_attention(&x, &format!("{name}.self_attn"));
        x = g.residual(&x, &self_attn, &format!("{name}.norm1"));
        let cross = g.cross_attention(&x, kv, &format!("{name}.multihead_attn"));
        x = g.residual(&x, &cross, &format!("{name}.norm2"));
        let hidden = g.linear(&x, &format!("{name}.linear1"), true);
        let activated = g.op("Relu", &[&hidden]);
        let ff = g.linear(&activated, &format!("{name}.linear2"), true);
        x = g.residual(&x, &ff, &format!("{name}.norm3"));
    }
    let last = g.ints(&[-1]);
    let row = g.op("Gather", &[&x, &last]);
    let row = g.layer_norm(&row, "decoder.norm");
    let logits = g.linear(&row, "projection", true);
    g.graph.outputs.push(value(&logits, FLOAT, &[1, 524]));
    g.build()
}

impl Builder {
    /// Preserve the reference's direct contiguous view across positions and heads.
    fn self_attention(&mut self, x: &str, name: &str) -> String {
        let qkv = self.linear(x, &format!("{name}.to_qkv"), false);
        let parts = self.outputs("Split", &[&qkv], vec![int("axis", 1)]);
        let [q, k, v] = parts.map(|part| self.op("Reshape", &[&part, "head_shape"]));
        let attention = self.attend(&q, &k, &v, true);
        let merged = self.reshape(&attention, &[-1, 768]);
        self.linear(&merged, &format!("{name}.to_out"), false)
    }

    fn cross_attention(&mut self, x: &str, kv: &str, name: &str) -> String {
        let w = self.rows(&format!("{name}.in_proj_weight"), 0, 768);
        let bias = self.rows(&format!("{name}.in_proj_bias"), 0, 768);
        let query = self.gemm(x, &w, Some(&bias));
        let [key, val] = self.outputs("Split", &[kv], vec![int("axis", 1)]);
        let [q, k, v] = [query, key, val].map(|projection| {
            let split = self.reshape(&projection, &[-1, 8, 96]);
            self.transpose(&split, &[1, 0, 2])
        });
        let attention = self.attend(&q, &k, &v, false);
        let ordered = self.transpose(&attention, &[1, 0, 2]);
        let merged = self.reshape(&ordered, &[-1, 768]);
        self.linear(&merged, &format!("{name}.out_proj"), true)
    }

    fn attend(&mut self, q: &str, k: &str, v: &str, causal: bool) -> String {
        let key = self.transpose(k, &[0, 2, 1]);
        let dot = self.op("MatMul", &[q, &key]);
        let scale = self.scalar(1.0 / 96_f32.sqrt());
        let mut scores = self.op("Mul", &[&dot, &scale]);
        if causal {
            scores = self.op("Add", &[&scores, "mask"]);
        }
        let probabilities = self.op("Softmax", &[&scores]);
        self.op("MatMul", &[&probabilities, v])
    }

    fn residual(&mut self, x: &str, delta: &str, name: &str) -> String {
        let sum = self.op("Add", &[x, delta]);
        self.layer_norm(&sum, name)
    }

    fn layer_norm(&mut self, x: &str, name: &str) -> String {
        let scale = self.weight(&format!("{name}.weight"));
        let bias = self.weight(&format!("{name}.bias"));
        self.op("LayerNormalization", &[x, &scale, &bias])
    }
}
