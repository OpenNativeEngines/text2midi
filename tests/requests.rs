use serde_json::json;
use text2midi::draft::*;

#[test]
fn the_json_examples_round_trip_and_validate_without_a_model() {
    for input in [
        include_str!("../examples/trio.json"),
        include_str!("../examples/composition.json"),
    ] {
        let request: Request = serde_json::from_str(input).unwrap();
        request.validate().unwrap();
        let data = serde_json::to_value(&request).unwrap();
        let copy: Request = serde_json::from_value(data.clone()).unwrap();
        copy.validate().unwrap();
        assert_eq!(serde_json::to_value(copy).unwrap(), data);
    }
}

#[test]
fn caller_must_choose_the_meaning_of_a_bare_list() {
    let request: Request = serde_json::from_value(json!({
        "prompt": "swing",
        "require": [{"instruments": [{"program": 0}, "drums"]}]
    }))
    .unwrap();
    assert!(matches!(
        request.validate(),
        Err(GenerateError::Rule(RuleError::MissingInstrumentMode))
    ));
    request
        .instrument_mode(InstrumentMode::Exact)
        .validate()
        .unwrap();
}

#[test]
fn unsupported_rules_round_trip_but_only_wishes_can_be_skipped() {
    let unknown = json!({"key": {"one_of": ["G minor"]}});
    let rule: Rule = serde_json::from_value(unknown.clone()).unwrap();
    assert_eq!(serde_json::to_value(&rule).unwrap(), unknown);
    let request = Request::new("jazz").require(rule.clone());
    assert!(matches!(
        request.validate(),
        Err(GenerateError::Rule(RuleError::Unsupported(_)))
    ));
    Request::new("jazz")
        .preference_strategy(PreferenceStrategy::Weighted)
        .prefer(rule)
        .validate()
        .unwrap();
}

#[test]
fn invalid_inputs_fail_before_model_loading() {
    for temp in [f32::NEG_INFINITY, -0.01, 2.01, f32::NAN] {
        assert!(matches!(
            Request::new("a")
                .temperature(Temperature::Fixed(temp))
                .validate(),
            Err(GenerateError::Temperature)
        ));
    }
    for budget in [0, 2001] {
        assert!(matches!(
            Request::new("a")
                .token_budget(TokenBudget::Exact(budget))
                .validate(),
            Err(GenerateError::Budget)
        ));
    }
    assert!(matches!(
        Request::new(" \t\n ").validate(),
        Err(GenerateError::Empty)
    ));
    assert!(serde_json::from_str::<Request>(r#"{"prompt":"a","temprature":0.2}"#).is_err());
    assert!(matches!(
        Request::new("a").preference_weight(0).validate(),
        Err(GenerateError::Rule(RuleError::InvalidWeight))
    ));
}

#[test]
fn musical_conflicts_are_fatal_even_with_an_extreme_preference_weight() {
    let seed = Request::new("waltz")
        .preference_strategy(PreferenceStrategy::Weighted)
        .prefer(Tempo::Exact(100).weight(u32::MAX));
    let meter = seed
        .clone()
        .require(TimeSignature::OnlyFrom(vec![Meter::ThreeFour]))
        .require(TimeSignature::OneOf(vec![Meter::SixEight, Meter::FourFour]));
    assert!(matches!(
        meter.validate(),
        Err(GenerateError::Rule(RuleError::Conflict("meter", _)))
    ));
    let band = seed
        .clone()
        .require(Instruments::AtLeast(vec![Instrument::Drums]))
        .require(Instruments::Exclude(vec![Instrument::Drums]));
    assert!(matches!(
        band.validate(),
        Err(GenerateError::Rule(RuleError::Conflict("instrument", _)))
    ));
    let tempo = seed
        .require(Tempo::OneOf(vec![100, 120]))
        .require(Tempo::Between(102..=119));
    assert!(matches!(
        tempo.validate(),
        Err(GenerateError::Rule(RuleError::Conflict("tempo", _)))
    ));
}

#[test]
fn a_trio_requires_room_for_three_complete_notes_and_its_header() {
    let mut request: Request = serde_json::from_str(include_str!("../examples/trio.json")).unwrap();
    request.token_budget = TokenBudget::Exact(15);
    assert!(matches!(
        request.validate(),
        Err(GenerateError::Rule(RuleError::Budget(16)))
    ));
    request
        .token_budget(TokenBudget::Exact(16))
        .validate()
        .unwrap();
}
