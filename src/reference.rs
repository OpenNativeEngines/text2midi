use std::path::PathBuf;

use crate::draft::{Device, Engine};
use crate::sampler::Sampler;
use clap::ValueEnum;

#[derive(serde::Deserialize)]
struct Fixture {
    prompt: String,
    ids: Vec<i64>,
    mask: Vec<i64>,
    seed: u32,
    temperature: f32,
    tokens: Vec<i64>,
}

fn reference_dir() -> PathBuf {
    let dir = PathBuf::from(std::env::var_os("TEXT2MIDI_REFERENCE").unwrap());
    let data = std::fs::read(dir.join("runner.json")).expect("Run tools/reference.py on this OS");
    let runner: serde_json::Value = serde_json::from_slice(&data).unwrap();
    let (platform, torch) = match std::env::consts::OS {
        "macos" => ("macOS-", "2.7.1"),
        "windows" => ("Windows-", "2.8.0"),
        "linux" => ("Linux-", "2.8.0"),
        other => panic!("No CPU reference specified for {other}"),
    };
    assert!(
        runner["platform"].as_str().unwrap().starts_with(platform),
        "wrong OS: {runner}"
    );
    assert_eq!(runner["threads"], 4);
    assert_eq!(
        runner["torch"].as_str().unwrap().split('+').next(),
        Some(torch)
    );
    dir
}

fn engine() -> Engine {
    let models = std::env::var_os("TEXT2MIDI_MODELS").unwrap();
    let device = std::env::var("TEXT2MIDI_TEST_DEVICE")
        .map(|name| Device::from_str(&name, false).unwrap())
        .unwrap_or_default();
    Engine::load_on(models, device).unwrap()
}

fn floats(path: PathBuf) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    let (chunks, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty());
    chunks.iter().copied().map(f32::from_le_bytes).collect()
}

fn compare(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    let mut max_delta = 0.0_f32;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let delta = (a - b).abs();
        max_delta = max_delta.max(delta);
        assert!(delta <= 1e-4 + 1e-4 * b.abs(), "{label} at {i}: {a} vs {b}");
    }
    eprintln!("{label} max delta {max_delta}");
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and TEXT2MIDI_REFERENCE from tools/reference.py"]
fn pinned_prefixes_match_the_reference() {
    let dir = reference_dir();
    let mut engine = engine();
    for seed in [133, 337] {
        let path = dir.join(format!("{seed}-1.json"));
        let fixture: Fixture = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let ids = engine.tokenizer.encode(&fixture.prompt).unwrap();
        assert_eq!(ids, fixture.ids);
        assert_eq!(vec![1; ids.len()], fixture.mask);
        let (memory, hidden) = engine.network.encode_for_test(&ids).unwrap();
        let expected = floats(dir.join(format!("{seed}-1-encoder.f32")));
        compare(&hidden, &expected, &format!("{seed}/encoder"));
        let mut sampler = Sampler::new(fixture.seed, fixture.temperature);
        let mut replay = Sampler::new(fixture.seed, fixture.temperature);
        let mut prefix = vec![1];
        for id in fixture.tokens {
            let n = prefix.len();
            if [1, 2, 8, 32, 128, 512].contains(&n) {
                let actual = engine.network.logits(&prefix, &memory).unwrap();
                let expected = floats(dir.join(format!("{seed}-1-{n}.f32")));
                compare(&actual, &expected, &format!("{seed}/{n}"));
                assert_eq!(replay.next(&expected, n), Some(id));
                assert_eq!(sampler.next(&actual, n), Some(id));
            } else {
                sampler.next(&[0.0; 524], n);
                replay.next(&[0.0; 524], n);
            }
            prefix.push(id);
        }
    }
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and ONNX Runtime"]
fn aligned_suffix_matches_full_attention() {
    let mut engine = engine();
    let ids = engine.tokenizer.encode("Piano and drums").unwrap();
    let memory = engine.network.encode(&ids).unwrap();
    let mut prefix = vec![1];
    for n in 1..=512 {
        if n <= 17 || [70, 132, 254, 508, 511, 512].contains(&n) {
            let actual = engine.network.logits(&prefix, &memory).unwrap();
            let full = engine.network.decode(&prefix, n, &memory).unwrap();
            compare(&actual, &full, &format!("full/{n}"));
        }
        prefix.push((n * 53 % 524) as i64);
    }
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and ONNX Runtime"]
fn maximum_prompt_and_music_prefix_produce_finite_scores() {
    let mut engine = engine();
    let ids = engine.tokenizer.encode(&"A ".repeat(511)).unwrap();
    assert_eq!(ids.len(), 512);
    let memory = engine.network.encode(&ids).unwrap();
    let mut prefix = vec![1];
    prefix.extend(
        [4, 523, 149, 366, 387, 44, 112, 136]
            .into_iter()
            .cycle()
            .take(1999),
    );
    for length in [1999, 2000] {
        let scores = engine.network.logits(&prefix[..length], &memory).unwrap();
        assert!(scores.into_iter().all(f32::is_finite));
    }
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and TEXT2MIDI_REFERENCE from tools/reference.py"]
fn full_sequences_match_the_reference() {
    use crate::draft::{Request, Seed, Temperature, TokenBudget};
    let dir = reference_dir();
    let mut engine = engine();
    for temperature in ["1", "0", "0.7"] {
        for seed in [133, 337] {
            let path = dir.join(format!("{seed}-{temperature}.json"));
            let fixture: Fixture = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            assert_eq!(fixture.seed, seed);
            assert_eq!(fixture.temperature, temperature.parse::<f32>().unwrap());
            let request = Request::new(fixture.prompt)
                .temperature(Temperature::Fixed(fixture.temperature))
                .seed(Seed::Fixed(fixture.seed))
                .token_budget(TokenBudget::Exact(512));
            let start = std::time::Instant::now();
            let ids = engine.generate(&request).unwrap().tokens;
            assert_eq!(ids.len(), 512);
            assert_eq!(fixture.tokens.len(), ids.len());
            for (step, (&actual, &expected)) in ids.iter().zip(&fixture.tokens).enumerate() {
                assert_eq!(
                    actual,
                    expected,
                    "seed {seed}, temperature {temperature}, step {}",
                    step + 1
                );
            }
            eprintln!(
                "{seed}/{temperature}: all 512 IDs match in {:.3?}",
                start.elapsed()
            );
        }
    }
}
