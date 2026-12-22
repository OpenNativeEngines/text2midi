use text2midi::draft::{Engine, ModelError};

#[test]
fn missing_model_reports_the_expected_file() {
    let dir = tempfile::tempdir().unwrap();
    let error = Engine::load(dir.path()).err().expect("missing model");
    assert!(error.to_string().contains("pytorch_model.bin"));
}

#[test]
fn truncated_checkpoint_is_rejected_before_metadata_or_inference() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("text2midi");
    std::fs::create_dir(&model).unwrap();
    std::fs::write(model.join("pytorch_model.bin"), b"PK").unwrap();
    let error = Engine::load(dir.path()).err().expect("bad length");
    assert!(error.to_string().contains("901867614"));
}

#[test]
fn corrupt_config_with_the_right_size_fails_its_digest_check() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("text2midi");
    std::fs::create_dir_all(model.join("flan-t5-base")).unwrap();
    std::fs::File::create(model.join("pytorch_model.bin"))
        .unwrap()
        .set_len(901_867_614)
        .unwrap();
    std::fs::write(model.join("flan-t5-base/config.json"), [0; 1404]).unwrap();
    let error = Engine::load(dir.path())
        .err()
        .expect("bad config")
        .to_string();
    assert!(
        error.contains("config.json") && error.contains("SHA-256"),
        "{error}"
    );
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS for the four tokenizer and configuration files"]
fn rejects_a_different_checkpoint_of_the_expected_length() {
    let source = std::path::PathBuf::from(std::env::var_os("TEXT2MIDI_MODELS").unwrap());
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("text2midi");
    let flan = model.join("flan-t5-base");
    std::fs::create_dir_all(&flan).unwrap();
    for name in [
        "config.json",
        "special_tokens_map.json",
        "spiece.model",
        "tokenizer_config.json",
    ] {
        std::fs::copy(
            source.join("text2midi/flan-t5-base").join(name),
            flan.join(name),
        )
        .unwrap();
    }
    let path = model.join("pytorch_model.bin");
    std::fs::File::create(&path)
        .unwrap()
        .set_len(901_867_614)
        .unwrap();
    assert!(matches!(
        Engine::load(dir.path()),
        Err(ModelError::Digest { path: rejected, .. }) if rejected == path
    ));
}
