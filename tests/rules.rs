use text2midi::draft::*;

#[test]
fn rejects_empty_intersections_before_inference() {
    let request = Request::new("jazz")
        .require(Tempo::AtLeast(140))
        .require(Tempo::AtMost(100));
    let error = request.validate().unwrap_err().to_string();
    assert!(
        error.contains("tempo") && error.contains("140") && error.contains("100"),
        "{error}"
    );
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and ONNX Runtime"]
fn requested_tempo_conditions_tokens_and_is_exact_in_midi() {
    let mut engine = Engine::load(std::env::var_os("TEXT2MIDI_MODELS").unwrap()).unwrap();
    let request = Request::new("jazz")
        .token_budget(TokenBudget::Exact(48))
        .seed(Seed::Fixed(133))
        .require(Tempo::Exact(120));
    let song = engine.generate(&request).unwrap();
    assert!(song.tokens.contains(&366));
    assert!(song.tempos.iter().all(|t| t.micros_per_quarter == 500_000));
    let smf = midly::Smf::parse(song.midi()).unwrap();
    let tempos: Vec<_> = smf
        .tracks
        .iter()
        .flatten()
        .filter_map(|e| match e.kind {
            midly::TrackEventKind::Meta(midly::MetaMessage::Tempo(t)) => Some(t.as_int()),
            _ => None,
        })
        .collect();
    assert!(!tempos.is_empty() && tempos.iter().all(|&t| t == 500_000));
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and ONNX Runtime"]
fn requested_trio_plays_real_notes_in_three_four() {
    use Instrument::{Drums, Program};
    let mut engine = Engine::load(std::env::var_os("TEXT2MIDI_MODELS").unwrap()).unwrap();
    let trio = vec![Program(0), Program(32), Drums];
    let request = Request::new("A jazz waltz")
        .token_budget(TokenBudget::Exact(72))
        .seed(Seed::Fixed(337))
        .require(Tempo::Between(99..=104))
        .require(TimeSignature::Exact(Meter::ThreeFour))
        .require(Instruments::Exact(trio.clone()));
    let song = engine.generate(&request).unwrap();
    assert!(song.meters.iter().all(|m| m.meter == Meter::ThreeFour));
    assert!(
        song.tempos
            .iter()
            .all(|t| (99.0..=104.0).contains(&t.bpm()))
    );
    let mut instruments = song.instruments.clone();
    instruments.sort();
    assert_eq!(instruments, trio);
    assert_eq!(song.tokens[0..3], [4, 520, 149]);
    assert!(!song.tokens.iter().any(|id| (185..=292).contains(id)));
    let smf = midly::Smf::parse(song.midi()).unwrap();
    let mut channels = Vec::new();
    for track in smf.tracks.iter().skip(1) {
        let note = track.iter().find_map(|e| match e.kind {
            midly::TrackEventKind::Midi {
                channel,
                message: midly::MidiMessage::NoteOn { vel, .. },
            } if vel > 0 => Some(channel.as_int()),
            _ => None,
        });
        channels.push(note.expect("real note"));
    }
    channels.sort();
    assert_eq!(channels, [0, 1, 9]);
}

#[test]
fn missing_policies_are_actionable_and_explicit_modifiers_win() {
    let list = Request::new("jazz").require(Instruments::List(vec![Instrument::Drums]));
    assert!(matches!(
        list.validate(),
        Err(GenerateError::Rule(RuleError::MissingInstrumentMode))
    ));
    list.instrument_mode(InstrumentMode::AtLeast)
        .validate()
        .unwrap();

    let wish = Request::new("jazz").prefer(Tempo::Exact(98));
    assert!(matches!(
        wish.validate(),
        Err(GenerateError::Rule(RuleError::MissingPreferenceStrategy))
    ));
    wish.preference_strategy(PreferenceStrategy::Weighted)
        .validate()
        .unwrap();
    let invalid = Request::new("jazz")
        .prefer(Tempo::Exact(98).weight(0))
        .preference_strategy(PreferenceStrategy::Weighted);
    assert!(matches!(
        invalid.validate(),
        Err(GenerateError::Rule(RuleError::InvalidWeight))
    ));
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and ONNX Runtime"]
fn caller_selects_weighted_or_prioritized_and_can_reuse_the_engine() {
    let mut engine = Engine::load(std::env::var_os("TEXT2MIDI_MODELS").unwrap())
        .unwrap()
        .with_default_preference_strategy(PreferenceStrategy::Weighted)
        .with_default_preference_weight(5)
        .with_default_instrument_mode(InstrumentMode::OnlyFrom);
    let capabilities = engine.capabilities();
    assert_eq!(capabilities["instrument_mode"]["default"], "only_from");
    assert_eq!(capabilities["preference_strategy"]["default"], "weighted");
    assert_eq!(capabilities["preference_weight"]["default"], 5);
    let request = Request::new("jazz")
        .token_budget(TokenBudget::Exact(48))
        .seed(Seed::Fixed(337))
        .require(Instruments::List(vec![Instrument::Program(0)]))
        .require(Tempo::Between(100..=130))
        .prefer(Tempo::Exact(110).weight(10))
        .prefer(Tempo::Exact(120).weight(8))
        .prefer(Tempo::AtLeast(115))
        .prefer(Tempo::Exact(300).weight(100));
    let prioritized = request
        .clone()
        .preference_strategy(PreferenceStrategy::Prioritized);
    let result = engine.generate(&prioritized).unwrap();
    assert_eq!(engine.capabilities(), capabilities);
    assert_eq!(result.tempos[0].micros_per_quarter, 545455);
    assert_eq!(result.fulfilled_preferences().len(), 1);
    let result = engine.generate(&request).unwrap();
    assert_eq!(result.tempos[0].micros_per_quarter, 500000);
    assert_eq!(result.instruments, [Instrument::Program(0)]);
    assert_eq!(result.fulfilled_preferences().len(), 2);
    assert_eq!(result.unfulfilled_preferences().len(), 1);
    assert_eq!(result.unsupported_preferences().len(), 1);
    assert_eq!(
        result.preference_score(),
        Some(&PreferenceScore::Weighted {
            fulfilled: 13,
            total: 23
        })
    );
}
