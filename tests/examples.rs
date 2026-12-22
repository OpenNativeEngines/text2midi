use std::process::Command;

#[test]
#[ignore = "requires TEXT2MIDI_MODELS, ONNX Runtime and Mido in the test environment"]
fn shipped_music_requests_pass_an_independent_reader() {
    let dir = tempfile::tempdir().unwrap();
    let models = std::env::var_os("TEXT2MIDI_MODELS").unwrap();
    let device = std::env::var("TEXT2MIDI_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    let python = std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into());
    for (name, check) in [("trio", "--trio"), ("composition", "--jazz")] {
        let path = dir.path().join(format!("{name}.mid"));
        let output = Command::new(env!("CARGO_BIN_EXE_text2midi"))
            .args(["draft", "generate-midi", "--model-dir"])
            .arg(&models)
            .args(["--device", &device, "--request"])
            .arg(format!("examples/{name}.json"))
            .args(["--json", "--output"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["device"], device);
        assert_eq!(report["tokens"].as_array().unwrap().len(), 512);
        if name == "composition" {
            assert_eq!(
                report["preference_score"],
                serde_json::json!({
                    "strategy": "weighted", "fulfilled": 23, "total": 23
                })
            );
        }
        let status = Command::new(&python)
            .arg("tools/check_midi.py")
            .arg(path)
            .arg(check)
            .status()
            .unwrap();
        assert!(status.success(), "{name}");
    }
}
