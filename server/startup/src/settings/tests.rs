//! The wire form of a request's settings, word for word.
use super::*;
use coral_frontend_openai::admit::sampling::Settings;

/// Settings with a budget of `max_tokens` for a prompt of 10 tokens, where a request may take 100
/// positions.
fn asked(
    max_tokens: Option<u32>,
    sampling: Settings,
    stop: Vec<u32>,
) -> Result<RuleSettings, RefusedRequest> {
    let of = ClientSettings {
        max_tokens,
        default_max_tokens: None,
        temperature: None,
        top_p: None,
        top_k: None,
        min_p: None,
        seed: sampling.seed,
        stop_token_ids: &[],
        sampling,
        stop,
        prompt_tokens: 10,
        limit: 100,
    };
    token_settings(&[], of)
}

/// Each parameter by its name, with the words of a tensor along one axis.
fn read(made: RuleSettings) -> Vec<(String, Vec<i128>)> {
    let one = |p: NamedTensorWire| {
        let words: Vec<i128> = tensor::words(&p.data).expect("integers").collect();
        assert_eq!(
            p.data,
            tensor::of_u32s(&words.iter().map(|w| *w as u32).collect::<Vec<_>>())
        );
        assert_eq!(p.data.shape, [words.len() as u64]);
        (p.name, words)
    };
    made.params.into_iter().map(one).collect()
}

/// **The names, their order and their words are what the token rules read.** With every setting,
/// and with none: then `stop` and `seed` are left out.
#[test]
fn the_wire_form_of_a_full_and_of_an_empty_set() {
    let full = Settings {
        temperature_bits: 0.5_f32.to_bits(),
        top_k: 40,
        top_p_bits: 0.25_f32.to_bits(),
        min_p_bits: 0.125_f32.to_bits(),
        seed: Some(0x0000_0007_FFFF_FFFE),
    };
    let named = |of: &[(&str, &[i128])]| -> Vec<(String, Vec<i128>)> {
        of.iter()
            .map(|(n, w)| ((*n).to_owned(), w.to_vec()))
            .collect()
    };
    let made = asked(Some(7), full, vec![2, 9]).expect("it fits");
    assert_eq!((made.max_new, made.stop.clone()), (7, vec![2, 9]));
    let sampling: &[i128] = &[0x3F00_0000, 40, 0x3E80_0000, 0x3E00_0000];
    assert_eq!(
        read(made),
        named(&[
            ("max_new", &[7]),
            ("sampling", sampling),
            ("stop", &[2, 9]),
            ("seed", &[0xFFFF_FFFE, 7]),
        ])
    );
    let greedy = Settings {
        temperature_bits: 0,
        top_k: 0,
        top_p_bits: 1.0_f32.to_bits(),
        min_p_bits: 0,
        seed: None,
    };
    let made = asked(None, greedy, vec![]).expect("it fits");
    assert_eq!((made.max_new, made.stop.clone()), (90, vec![]));
    let sampling: &[i128] = &[0, 0, 0x3F80_0000, 0];
    assert_eq!(
        read(made),
        named(&[("max_new", &[90]), ("sampling", sampling)])
    );
    assert_eq!(
        asked(Some(91), greedy, vec![]),
        Err(RefusedRequest::TooLarge {
            asked: 101,
            limit: 100
        })
    );
}

/// **A request is greedy if its temperature is the number 0**, whatever else it asks for. One with
/// another temperature is not, also with top-k 1, nor one that names no settings.
#[test]
fn greedy_is_a_temperature_of_zero() {
    let of = |temperature: f32, top_k: u32| {
        let sampling = Settings {
            temperature_bits: temperature.to_bits(),
            top_k,
            top_p_bits: 1.0_f32.to_bits(),
            min_p_bits: 0,
            seed: Some(7),
        };
        let made = asked(Some(7), sampling, vec![]).expect("it fits");
        is_greedy(&RequestWire {
            inputs: vec![],
            params: made.params,
            rule: 0,
            label: 0,
        })
    };
    assert!(of(0.0, 0) && of(0.0, 40));
    assert!(!of(0.5, 0) && !of(f32::MIN_POSITIVE, 0) && !of(1.0, 1));
    let none = RequestWire {
        inputs: vec![],
        params: vec![],
        rule: 0,
        label: 0,
    };
    assert!(!is_greedy(&none));
}
