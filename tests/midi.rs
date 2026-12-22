use midly::{Format, MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
use text2midi::draft::decode_tokens;

const DUET: &[i64] = &[4, 523, 149, 366, 387, 44, 112, 136, 419, 32, 112, 136];

#[test]
fn the_reference_duet_has_two_simultaneous_quarter_notes() {
    let bytes = decode_tokens(DUET).unwrap();
    let smf = Smf::parse(&bytes).unwrap();
    assert_eq!(smf.header.format, Format::Parallel);
    assert_eq!(smf.tracks.len(), 3);
    let Timing::Metrical(ppq) = smf.header.timing else {
        panic!("expected PPQ")
    };
    let mut notes = Vec::new();
    let mut meters = Vec::new();
    let mut tempos = Vec::new();
    for track in smf.tracks {
        let mut tick = 0;
        let mut program = None;
        for event in track {
            tick += event.delta.as_int();
            match event.kind {
                TrackEventKind::Meta(MetaMessage::TimeSignature(n, d, _, _)) => {
                    meters.push((tick, n, 1 << d))
                }
                TrackEventKind::Meta(MetaMessage::Tempo(t)) => tempos.push((tick, t.as_int())),
                TrackEventKind::Midi {
                    message: MidiMessage::ProgramChange { program: p },
                    ..
                } => program = Some(p.as_int()),
                TrackEventKind::Midi {
                    message: MidiMessage::NoteOn { key, vel },
                    ..
                } => notes.push((tick, program.unwrap(), key.as_int(), vel.as_int())),
                TrackEventKind::Midi {
                    message: MidiMessage::NoteOff { key, .. },
                    ..
                } => notes.push((tick, program.unwrap(), key.as_int(), 0)),
                _ => {}
            }
        }
    }
    let quarter = u32::from(ppq.as_int());
    assert_eq!(meters, [(0, 4, 4)]);
    assert_eq!(tempos, [(0, (60_000_000_f64 / 121.29).round() as u32)]);
    assert_eq!(
        notes,
        [
            (0, 0, 60, 79),
            (quarter, 0, 60, 0),
            (0, 32, 48, 79),
            (quarter, 32, 48, 0)
        ]
    );
}

#[test]
#[ignore = "requires Python with Mido 1.3.3 in the test environment"]
fn mido_reads_edits_and_reopens_the_duet() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("duet.mid");
    std::fs::write(&path, decode_tokens(DUET).unwrap()).unwrap();
    let python = std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into());
    let status = std::process::Command::new(python)
        .arg("tools/check_midi.py")
        .arg(path)
        .arg("--duet")
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
#[ignore = "requires Python with Mido 1.3.3 in the test environment"]
fn mido_matches_reference_events_for_six_fixed_token_streams() {
    #[derive(serde::Deserialize)]
    struct Case {
        seed: u32,
        temperature: f32,
        tokens: Vec<i64>,
        events_sha256: String,
    }

    let cases: Vec<Case> = serde_json::from_str(include_str!("fixtures/remi.json")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("song.mid");
    let python = std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into());
    assert_eq!(cases.len(), 6);
    for case in cases {
        assert_eq!(case.tokens.len(), 512);
        std::fs::write(&path, decode_tokens(&case.tokens).unwrap()).unwrap();
        let status = std::process::Command::new(&python)
            .arg("tools/check_midi.py")
            .arg(&path)
            .arg("--digest")
            .arg(case.events_sha256)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "seed {}, temperature {}",
            case.seed,
            case.temperature
        );
    }
}
