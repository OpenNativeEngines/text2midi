use std::process::Command;

fn cli() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_text2midi"));
    cmd.arg("draft");
    cmd
}

#[test]
fn capabilities_work_offline_without_models_or_onnx_runtime() {
    let output = cli()
        .env("ORT_DYLIB_PATH", "missing")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["status"], "draft");
    assert_eq!(json["token_budget"]["default"], 512);
    assert_eq!(json["device"]["default"], "cpu");
    assert_eq!(json["meter"]["values"].as_array().unwrap().len(), 9);
    assert_eq!(json["instruments"]["programs"]["max"], 127);
    assert!(json["instrument_mode"]["default"].is_null());
    assert_eq!(json["preference_weight"]["default"], 1);
    assert_eq!(
        json["preference_strategy"]["choices"],
        serde_json::json!(["weighted", "prioritized"])
    );
    assert_eq!(json["tempo"]["unit"], "BPM");
    assert_eq!(json, text2midi::draft::capabilities());
}

#[test]
fn cli_and_library_reject_the_same_ambiguous_request_before_loading() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("request.json");
    let destination = dir.path().join("existing.mid");
    let json = r#"{"prompt":"swing","require":[{"instruments":[{"program":0},"drums"]}]}"#;
    std::fs::write(&input, json).unwrap();
    std::fs::write(&destination, b"preserve").unwrap();
    let request: text2midi::draft::Request = serde_json::from_str(json).unwrap();
    let expected = request.validate().unwrap_err().to_string();
    let output = cli()
        .args(["generate-midi", "--model-dir"])
        .arg(dir.path())
        .arg("--request")
        .arg(input)
        .args(["--json", "--output"])
        .arg(&destination)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let error: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(error["error"], expected);
    assert!(expected.contains("MissingInstrumentMode"));
    assert_eq!(std::fs::read(destination).unwrap(), b"preserve");
}

#[test]
fn malformed_flags_also_produce_machine_readable_errors() {
    let output = cli()
        .args([
            "generate-midi",
            "--prompt",
            "test",
            "--seed",
            "-1",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let error: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
    assert!(error["error"].as_str().unwrap().contains("-1"));
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and ONNX Runtime"]
fn cli_matches_the_library_and_preserves_a_file_on_failure() {
    use text2midi::draft::{Engine, Request, Seed, TokenBudget};

    let models = std::env::var_os("TEXT2MIDI_MODELS").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("Über den Wolken 🎵.mid");
    let prompt = "A relaxed jazz session";
    let run = |budget: &str| {
        cli()
            .args(["generate-midi", "--model-dir"])
            .arg(&models)
            .args([
                "--prompt",
                prompt,
                "--seed",
                "133",
                "--token-budget",
                budget,
                "--json",
                "--output",
            ])
            .arg(&path)
            .output()
            .unwrap()
    };
    let output = run("32");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["seed"], 133);
    let verification = report["verification_seconds"].as_f64().unwrap();
    assert!(verification > 0.0 && verification <= report["load_seconds"].as_f64().unwrap());
    assert!(report["peak_rss_bytes"].as_u64().unwrap() >= 901_867_614);
    let mut engine = Engine::load(&models).unwrap();
    let request = Request::new(prompt)
        .seed(Seed::Fixed(133))
        .token_budget(TokenBudget::Exact(32));
    let result = engine.generate(&request).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), result.midi());
    assert_eq!(result.seed(), 133);
    let output = run("1");
    assert!(!output.status.success());
    assert_eq!(std::fs::read(&path).unwrap(), result.midi());
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and a supported TEXT2MIDI_GPU device"]
fn requested_device_generates_midi() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gpu.mid");
    let device = std::env::var("TEXT2MIDI_GPU").unwrap();
    let output = cli()
        .args(["generate-midi", "--model-dir"])
        .arg(std::env::var_os("TEXT2MIDI_MODELS").unwrap())
        .args([
            "--device",
            &device,
            "--prompt",
            "A jazz trio",
            "--seed",
            "133",
            "--token-budget",
            "32",
            "--json",
            "--output",
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["device"], device);
    if device == "metal" {
        assert!(report["metal_seconds"].as_f64().unwrap() > 0.0);
    }
    assert!(report["note_count"].as_u64().unwrap() > 0);
    midly::Smf::parse(&std::fs::read(path).unwrap()).unwrap();
}
