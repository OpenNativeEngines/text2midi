use super::*;
use crate::draft::*;
use crate::preferences::Defaults;
use crate::remi;

fn assess(request: &Request, tokens: &[i64]) -> Report {
    let rules = Defaults::default().resolve(request).unwrap();
    let score = remi::decode(tokens).unwrap();
    rules.report(&score)
}

const SAX: &[i64] = &[4, 520, 149, 354, 452, 44, 112, 136, 452, 48, 112, 136];
const PIANO: &[i64] = &[4, 523, 149, 366, 387, 44, 112, 136];

fn wishes(strategy: PreferenceStrategy, factor: u32) -> Request {
    Request::new("jazz")
        .preference_strategy(strategy)
        .prefer(Instruments::AtLeast(vec![Instrument::Program(65)]).weight(10 * factor))
        .prefer(Tempo::Between(120..=122).weight(8 * factor))
        .prefer(TimeSignature::Exact(Meter::FourFour).weight(5 * factor))
        .prefer(Tempo::Exact(999).weight(u32::MAX))
}

#[test]
fn weight_scaling_preserves_the_fraction_and_repeated_notes_count_once() {
    for factor in [1, 10, 1000] {
        let request = wishes(PreferenceStrategy::Weighted, factor);
        for (tokens, points) in [(SAX, 10), (PIANO, 13)] {
            let report = assess(&request, tokens);
            assert_eq!(report.unsupported_preferences.len(), 1);
            assert_eq!(
                report.preference_score,
                Some(PreferenceScore::Weighted {
                    fulfilled: u64::from(factor) * points,
                    total: u64::from(factor) * 23,
                })
            );
        }
    }
}

#[test]
fn priorities_count_equal_weights_and_skip_unsupported_rules() {
    let request = wishes(PreferenceStrategy::Prioritized, 1).prefer(Tempo::AtLeast(100).weight(10));
    for (tokens, lower) in [(SAX, 0), (PIANO, 1)] {
        let report = assess(&request, tokens);
        assert_eq!(
            report.preference_score,
            Some(PreferenceScore::Prioritized {
                levels: vec![
                    PriorityLevel {
                        weight: 10,
                        fulfilled: 1,
                        total: 2
                    },
                    PriorityLevel {
                        weight: 8,
                        fulfilled: lower,
                        total: 1
                    },
                    PriorityLevel {
                        weight: 5,
                        fulfilled: lower,
                        total: 1
                    },
                ]
            })
        );
    }
}

#[test]
fn unsupported_wishes_produce_reasons_without_an_empty_fraction() {
    let request = Request::new("jazz")
        .preference_strategy(PreferenceStrategy::Weighted)
        .prefer(Rule::Unsupported(serde_json::json!({"key": "G minor"})));
    let report = assess(&request, PIANO);
    assert_eq!(report.preference_score, None);
    assert!(report.unfulfilled_preferences.is_empty());
    assert!(!report.unsupported_preferences[0].reason.is_empty());
}

#[test]
fn meter_only_from_allows_changes_that_one_of_disallows() {
    let request = Request::new("jazz")
        .preference_strategy(PreferenceStrategy::Weighted)
        .prefer(TimeSignature::OnlyFrom(vec![
            Meter::ThreeFour,
            Meter::FourFour,
        ]))
        .prefer(TimeSignature::OneOf(vec![
            Meter::ThreeFour,
            Meter::FourFour,
        ]));
    let report = assess(&request, &[SAX, PIANO].concat());
    assert_eq!(report.unfulfilled_preferences.len(), 1);
    assert_eq!(report.fulfilled_preferences.len(), 1);
    assert!(matches!(
        report.fulfilled_preferences[0].rule,
        Rule::Meter(TimeSignature::OnlyFrom(_))
    ));
}
