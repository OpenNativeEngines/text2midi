use sentencepiece::{SentencePieceError, SentencePieceProcessor};

pub(crate) struct Tokenizer(SentencePieceProcessor);

impl Tokenizer {
    pub fn new(data: &[u8]) -> Result<Self, SentencePieceError> {
        SentencePieceProcessor::from_serialized_proto(data).map(Self)
    }

    pub fn encode(&self, prompt: &str) -> Result<Vec<i64>, SentencePieceError> {
        let mut ids = Vec::new();
        let mut start = 0;
        for (i, _) in prompt.match_indices('<') {
            if let Some((id, len)) = special(&prompt[i..]) {
                self.encode_text(&prompt[start..i], &mut ids)?;
                ids.push(id);
                start = i + len;
            }
        }
        self.encode_text(&prompt[start..], &mut ids)?;
        if ids.last() != Some(&1) {
            ids.push(1);
        }
        Ok(ids)
    }

    fn encode_text(&self, text: &str, ids: &mut Vec<i64>) -> Result<(), SentencePieceError> {
        if !text.is_empty() {
            ids.extend(
                self.0
                    .encode(text)?
                    .into_iter()
                    .map(|piece| i64::from(piece.id)),
            );
        }
        Ok(())
    }
}

fn special(text: &str) -> Option<(i64, usize)> {
    for (token, id) in [("<pad>", 0), ("</s>", 1), ("<unk>", 2)] {
        if text.starts_with(token) {
            return Some((id, token.len()));
        }
    }
    let rest = text.strip_prefix("<extra_id_")?;
    let len = rest.as_bytes().iter().take(3).position(|&b| b == b'>')?;
    let digits = &rest[..len];
    let index = digits.parse::<u8>().ok()?;
    (index.to_string() == digits).then_some((32_099 - i64::from(index), 11 + len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires TEXT2MIDI_MODELS"]
    fn matches_legacy_t5_prompt_ids() {
        let root = std::env::var_os("TEXT2MIDI_MODELS").unwrap();
        let data =
            std::fs::read(std::path::Path::new(&root).join("text2midi/flan-t5-base/spiece.model"))
                .unwrap();
        let tokenizer = Tokenizer::new(&data).unwrap();
        for (text, expected) in [
            ("A relaxed jazz session", vec![71, 9904, 9948, 2363, 1]),
            (" weißes Klavier 🎹", vec![7838, 15, 7, 9058, 5144, 3, 2, 1]),
            ("a <extra_id_0> b", vec![3, 9, 32099, 3, 115, 1]),
            ("hello</s>", vec![21820, 1]),
            ("x<pad>z", vec![3, 226, 0, 3, 172, 1]),
            ("<unk>", vec![2, 1]),
            ("<extra_id_99>", vec![32000, 1]),
        ] {
            assert_eq!(tokenizer.encode(text).unwrap(), expected, "{text}");
        }
    }
}
