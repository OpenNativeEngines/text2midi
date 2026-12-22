use rand_mt::Mt;

pub(crate) struct Sampler {
    rng: Mt,
    temperature: f32,
}

impl Sampler {
    pub fn new(seed: u32, temperature: f32) -> Self {
        Self {
            rng: Mt::new(seed),
            temperature,
        }
    }

    /// The reference samples every prefix row and keeps only the last one.
    pub fn next(&mut self, logits: &[f32], prefix_len: usize) -> Option<i64> {
        let max = logits.iter().copied().reduce(f32::max)?;
        if !max.is_finite() {
            return None;
        }
        if self.temperature == 0.0 {
            return logits.iter().position(|&x| x == max).map(|id| id as i64);
        }

        for _ in 0..(prefix_len - 1) * logits.len() {
            self.rng.next_u64();
        }
        let scaled = |x: f32| (x - max) / self.temperature;
        let normalizer = logits.iter().map(|&x| scaled(x).exp()).sum::<f32>().ln();
        let mut winner = None;
        let mut best = 0.0;
        for (id, &logit) in logits.iter().enumerate() {
            let uniform = (self.rng.next_u64() & ((1 << 53) - 1)) as f64 / (1_u64 << 53) as f64;
            let race = -(-uniform).ln_1p() as f32;
            let score = (scaled(logit) - normalizer).exp() / race;
            if score > best {
                best = score;
                winner = Some(id as i64);
            }
        }
        winner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_pytorch_multinomial_across_growing_prefixes() {
        let mut sampler = Sampler::new(133, 1.0);
        let expected = [22, 13, 469, 226, 201, 358, 335, 420, 488, 182];
        for (index, id) in expected.into_iter().enumerate() {
            assert_eq!(sampler.next(&[0.0; 524], index + 1), Some(id));
        }
    }
}
