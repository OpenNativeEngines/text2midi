use text2midi::draft::*;

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and ONNX Runtime"]
fn cancellation_does_not_change_subsequent_requests_or_random_seed_replay() {
    let mut engine = Engine::load(std::env::var_os("TEXT2MIDI_MODELS").unwrap()).unwrap();
    let request = Request::new("Rhythmic acoustic piano")
        .token_budget(TokenBudget::Exact(32))
        .require(Instruments::Exact(vec![Instrument::Program(0)]));
    for stop in [0, 4, 33] {
        let mut polls = 0;
        let result = engine.generate_with_cancel(&request, || {
            polls += 1;
            polls > stop
        });
        assert!(matches!(result, Err(GenerateError::Cancelled)));
        assert_eq!(polls, stop + 1);
    }
    let song = engine.generate(&request).unwrap();
    let replay = engine
        .generate(&request.seed(Seed::Fixed(song.seed())))
        .unwrap();
    assert_eq!(song.tokens, replay.tokens);
    assert_eq!(song.midi(), replay.midi());
}

#[test]
#[ignore = "requires TEXT2MIDI_MODELS and ONNX Runtime"]
fn the_prompt_limit_counts_the_final_eos_separately_from_the_music_budget() {
    let mut engine = Engine::load(std::env::var_os("TEXT2MIDI_MODELS").unwrap()).unwrap();
    let request = |length| {
        Request::new("A ".repeat(length))
            .token_budget(TokenBudget::Exact(4))
            .seed(Seed::Fixed(337))
            .require(Instruments::Exact(vec![Instrument::Drums]))
    };
    assert!(matches!(
        engine.generate(&request(512)),
        Err(GenerateError::TooLong(513))
    ));
    let song = engine.generate(&request(511)).unwrap();
    assert_eq!(song.tokens.len(), 4);
    assert_eq!(song.note_count, 1);
    assert_eq!(song.instruments, [Instrument::Drums]);
}
