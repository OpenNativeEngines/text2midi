use super::*;

fn allows(rules: &Steering, id: usize) -> bool {
    let mut scores = [1.0; 524];
    rules.mask(&mut scores);
    scores[id].is_finite()
}

fn trio() -> Steering {
    let members = vec![
        Instrument::Program(0),
        Instrument::Program(32),
        Instrument::Drums,
    ];
    Steering::new(
        &[
            TimeSignature::Exact(Meter::ThreeFour).into(),
            Instruments::OnlyFrom(members).into(),
        ],
        512,
    )
    .unwrap()
}

fn play(rules: &mut Steering, ids: &[i64]) {
    for &id in ids {
        assert!(allows(rules, id as usize), "expected to allow {id}");
        rules.observe(id);
    }
}

#[test]
fn controlled_bars_advance_and_leave_room_for_chords() {
    let mut rules = trio();
    play(&mut rules, &[4, 520, 149, 161, 387, 44, 112, 136]);
    assert!(!allows(&rules, 155), "cannot rewind within the bar");
    assert!(!allows(&rules, 161), "one position per onset");
    assert!(
        !allows(&rules, 520),
        "a meter belongs at the start of a bar"
    );
    play(&mut rules, &[387]);
    assert!(
        !allows(&rules, 44),
        "piano C is already playing on this tick"
    );
    play(
        &mut rules,
        &[48, 112, 136, 419, 44, 112, 136, 162, 387, 44, 112, 136],
    );
    play(&mut rules, &[4, 520, 149, 387, 44, 112, 136]);
}

#[test]
fn a_full_drum_chord_can_still_progress_to_the_next_tick() {
    let mut rules = trio();
    play(&mut rules, &[4, 520, 149]);
    for pitch in 293..=353 {
        play(&mut rules, &[386, pitch, 112, 136]);
    }
    assert!(!allows(&rules, 386));
    play(&mut rules, &[150, 386, 293, 112, 136]);
}

#[test]
fn no_rules_leave_the_entire_distribution_untouched() {
    let mut rules = Steering::new(&[], 512).unwrap();
    play(&mut rules, &[4, 520, 149, 161, 387, 44, 112, 136, 387]);
    let scores = std::array::from_fn::<_, 524, _>(|i| i as f32 - 200.0);
    let mut actual = scores;
    rules.mask(&mut actual);
    assert_eq!(actual, scores);
}

#[test]
fn tempo_alone_leaves_every_instrument_open_and_reserves_one_playable_note() {
    let rules = [Tempo::Exact(120).into()];
    let mut steering = Steering::new(&rules, 7).unwrap();
    play(&mut steering, &[4, 149, 366]);
    for id in 386..=514 {
        assert!(allows(&steering, id), "program token {id}");
    }
    assert!(!allows(&steering, 4), "another bar would leave no room");
    play(&mut steering, &[386, 312, 112, 136]);
    assert!(matches!(
        Steering::new(&rules, 6),
        Err(RuleError::Budget(7))
    ));
}
