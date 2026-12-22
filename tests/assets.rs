use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn remi_vocabulary_is_complete_unique_and_in_checkpoint_order() {
    let bytes = include_bytes!("../assets/vocab_remi.json");
    assert_eq!(
        hex::encode(Sha256::digest(bytes)),
        "ba7c3f890496896bd22f67b9be11e645126791c45a8a5b59ff75c3cb3b941843"
    );
    let vocab: serde_json::Value = serde_json::from_slice(bytes).unwrap();
    let tokens = vocab["tokens"].as_array().unwrap();
    assert_eq!(tokens.len(), 524);
    let unique: BTreeSet<_> = tokens.iter().map(|t| t.as_str().unwrap()).collect();
    assert_eq!(unique.len(), 524);
    assert_eq!(tokens[1], "BOS_None");
    assert_eq!(tokens[386], "Program_-1");
    assert_eq!(tokens[523], "TimeSig_4/4");
}

#[test]
fn tensor_ranges_are_aligned_bounded_and_only_share_the_t5_embedding() {
    let table = include_str!("../assets/tensors.tsv");
    assert_eq!(
        hex::encode(Sha256::digest(table.as_bytes())),
        "cd0f1160dc16e17292356832d972a417fb0f5378e02f142cb373353c8e4bf59f"
    );
    let mut ranges: BTreeMap<u64, u64> = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    for row in table.lines() {
        let mut fields = row.split('\t');
        let name = fields.next().unwrap();
        let start = fields.next().unwrap().parse::<u64>().unwrap();
        let dims: Vec<u64> = fields.map(|s| s.parse().unwrap()).collect();
        assert!(!dims.is_empty() && dims.iter().all(|n| *n > 0));
        let end = start + dims.iter().product::<u64>() * 4;
        assert_eq!(start % 64, 0);
        assert!(end <= 901_867_614);
        if let Some(previous) = ranges.insert(start, end) {
            assert_eq!(previous, end);
        }
        assert!(tensors.insert(name, (start, dims)).is_none());
    }
    assert_eq!(tensors.len(), 406);
    assert_eq!(ranges.len(), 405);
    assert_eq!(
        tensors["encoder.shared.weight"],
        tensors["encoder.encoder.embed_tokens.weight"]
    );
    let mut previous = 0;
    for (start, end) in ranges {
        assert!(previous <= start && start < end);
        previous = end;
    }
}
