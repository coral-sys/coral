//! The Sample op's relation on hand-made rows: each cut inside its band admits the token and 2^-10
//! outside refuses it; a top-k tie group splits by index; -0 and +0 are one key; greedy takes the
//! first largest logit; the no-candidate settings give -1 only. The wrong-oracle control drops
//! top-p. Through `judge_node_by` the pick is judged per row, unclaimed rows skipped.
use super::*;
use crate::judge::relation::Relation;
use crate::judge::stored::Elem;
use crate::oracle::{judge_node_by, Op, Value};

fn bits(x: f32) -> u32 {
    x.to_bits()
}

/// Sampled settings: temperature 1, top-k `k`, top-p and min-p as given.
fn sampled(k: u32, top_p: f32, min_p: f32) -> SampleSettings {
    SampleSettings {
        temperature: bits(1.0),
        top_k: k,
        top_p: bits(top_p),
        min_p: bits(min_p),
    }
}

#[test]
fn the_band_is_the_ops_own() {
    assert_eq!(band(), 2f64.powi(-15));
}

/// Min-p at 1/4: a token whose weight is `min_p (1 + 2^-20)` is allowed, one at `min_p (1 - 2^-10)`
/// is refused.
#[test]
fn min_p_inside_the_band_is_allowed_and_outside_refused() {
    let b = band();
    let s = sampled(0, 1.0, 0.25);
    let inside = [0.0, (0.25 * (1.0 + 2f64.powi(-20))).ln()];
    assert!(allowed(s, &inside, 1, b));
    let outside = [0.0, (0.25 * (1.0 - 2f64.powi(-10))).ln()];
    assert!(!allowed(s, &outside, 1, b));
    assert!(
        allowed(s, &outside, 0, b),
        "the largest always passes min-p"
    );
}

/// Top-k 3 over a tie group of four at the cut key: the two lowest indices of the group are kept,
/// the other two never; -0 and +0 are one key (a tie, split by index).
#[test]
fn top_k_splits_a_tie_group_by_index() {
    let b = band();
    let s = sampled(3, 1.0, 0.0);
    let row = [5.0, 4.0, 4.0, 4.0, 4.0, 1.0];
    let picks: Vec<bool> = (0..6).map(|t| allowed(s, &row, t, b)).collect();
    assert_eq!(picks, vec![true, true, true, false, false, false]);
    let zeros = [1.0, -0.0, 0.0];
    let s1 = sampled(2, 1.0, 0.0);
    assert!(
        allowed(s1, &zeros, 1, b) && !allowed(s1, &zeros, 2, b),
        "-0 at index 1 ranks before +0 at index 2"
    );
}

/// Two tokens of weights 1 and 1/2 (total 3/2): token 1's mass above is 1. Top-p with that mass at
/// `top_p S (1 - 2^-20)` allows it; at `top_p S (1 + 2^-10)` refuses it. Control: dropping top-p
/// allows the refused one.
#[test]
fn top_p_inside_the_band_is_allowed_and_outside_refused() {
    let b = band();
    let row = [0.0, 0.5f64.ln()];
    let inside = (1.0 / (1.5 * (1.0 - 2f64.powi(-20)))) as f32;
    assert!(allowed(sampled(0, inside, 0.0), &row, 1, b));
    let outside = (1.0 / (1.5 * (1.0 + 2f64.powi(-10)))) as f32;
    let s = sampled(0, outside, 0.0);
    assert!(!allowed(s, &row, 1, b), "outside top-p by 2^-10");
    assert!(allowed(s, &row, 0, b), "the top token is always kept");
    // Wrong-oracle control: top-p dropped admits the token the relation refuses.
    assert!(
        allowed(sampled(0, 1.0, 0.0), &row, 1, b),
        "control: without top-p token 1 passes"
    );
}

/// **A token top-p or min-p excludes by just more than the band is refused by the judge**: token 1
/// lies two bands past the cut and is refused; half a band past it, it is admitted. Weights 1 and
/// `w`: min-p 1/4 compares `w` with `1/4 (1 - b)`; with `w` 1/2, top-p compares token 0's share 2/3
/// with `top_p + b`. Control: a relation whose band is four times too wide admits the token two
/// bands past, so a loosened band fails here (the cases at `2^-10`, 32 bands past, let it through).
#[test]
fn a_token_two_bands_past_a_cut_is_refused_and_a_wider_band_admits_it() {
    let b = band();
    let (op, _) = Op::from_attributes("coral/sample", &[2][..]).expect("ok");
    let min_p = |past: f64| (sampled(0, 1.0, 0.25), [0.0, (0.25 * (1.0 - past * b)).ln()]);
    let top_p = |past: f64| {
        (
            sampled(0, (2.0 / 3.0 - past * b) as f32, 0.0),
            [0.0, 0.5f64.ln()],
        )
    };
    let judged = |(s, row): (SampleSettings, [f64; 2])| {
        let words = [s.temperature, s.top_k, s.top_p, s.min_p, 0, 0, 0].map(f64::from);
        let ins: [&[&[f64]]; 3] = [&[&row[..]], &[&words[..]], &[&[0.0][..]]];
        let got = Elem::I64.encode(1.0);
        judge_node_by(
            Relation::Choice,
            &op,
            Elem::I64,
            &got,
            &Value::exact(vec![]),
            &ins,
            None,
        )
        .admissible
    };
    for (cut, near, far) in [
        ("min-p", min_p(0.5), min_p(2.0)),
        ("top-p", top_p(0.5), top_p(2.0)),
    ] {
        assert!(judged(near), "{cut}: half a band past the cut is admitted");
        assert!(!judged(far), "{cut}: two bands past the cut is refused");
        assert!(
            allowed(far.0, &far.1, 1, 4.0 * b),
            "{cut} control: a band four times too wide admits it"
        );
    }
}

/// Greedy (temperature 0, a negative or NaN temperature, or top-k 1): the first of tied maxima
/// only. No candidate (top-p 0 or not finite, min-p above 1): -1 only.
#[test]
fn greedy_and_no_candidate_are_exact() {
    let b = band();
    let row = [1.0, 3.0, -2.0, 3.0];
    for t in [bits(0.0), bits(-1.0), bits(f32::NAN)] {
        let s = SampleSettings {
            temperature: t,
            ..sampled(0, 1.0, 0.0)
        };
        assert!(
            allowed(s, &row, 1, b) && !allowed(s, &row, 3, b),
            "temperature bits {t:#x}"
        );
    }
    assert!(
        allowed(sampled(1, 1.0, 0.0), &row, 1, b),
        "top-k 1 is greedy"
    );
    for s in [
        sampled(0, 0.0, 0.0),
        sampled(0, f32::INFINITY, 0.0),
        sampled(0, 1.0, 1.5),
    ] {
        assert!(allowed(s, &row, NO_PICK, b) && !allowed(s, &row, 1, b));
    }
    assert!(
        !allowed(sampled(0, 1.0, 0.0), &row, NO_PICK, b),
        "-1 with candidates left is refused"
    );
    assert!(
        !allowed(sampled(0, 1.0, 0.0), &row, 4, b),
        "a pick past the vocabulary"
    );
}

/// A positive subnormal min-p reads as 0 (no cut), as the op states.
#[test]
fn a_subnormal_min_p_cuts_nothing() {
    let s = SampleSettings {
        min_p: 1,
        ..sampled(0, 1.0, 0.0)
    };
    assert!(allowed(s, &[0.0, -200.0], 1, band()));
}

/// Through the judge: rows judged one by one by the op's relation; a refused pick names its row; an
/// unclaimed row is skipped; a call without the decoded inputs is refused.
#[test]
fn the_judge_reads_each_rows_logits_and_settings() {
    let (op, fmt) = Op::from_attributes("coral/sample", &[2][..]).expect("ok");
    assert_eq!(fmt, None);
    let logits = [0.0, 0.5f64.ln(), 0.0, 0.5f64.ln()];
    let outside = (1.0 / (1.5 * (1.0 + 2f64.powi(-10)))) as f32;
    let words: Vec<f64> = [sampled(0, 1.0, 0.0), sampled(0, outside, 0.0)]
        .iter()
        .flat_map(|s| [s.temperature, s.top_k, s.top_p, s.min_p, 0, 0, 0].map(f64::from))
        .collect();
    let pos = [0.0, 1.0];
    let ins: [&[&[f64]]; 3] = [&[&logits[..]], &[&words[..]], &[&pos[..]]];
    let picks = |a: i64, b: i64| -> Vec<u8> {
        [a, b]
            .iter()
            .flat_map(|&t| Elem::I64.encode(t as f64))
            .collect()
    };
    let none = Value::exact(vec![]);
    let judge = |got: &[u8], claimed: Option<&[bool]>| {
        judge_node_by(Relation::Choice, &op, Elem::I64, got, &none, &ins, claimed)
    };
    assert!(
        judge(&picks(1, 0), None).admissible,
        "row 0 may pick 1; row 1 keeps only 0"
    );
    let v = judge(&picks(1, 1), None);
    assert!(!v.admissible && v.worst_index == Some(1), "{v:?}");
    assert!(
        judge(&picks(1, 1), Some(&[true, false][..])).admissible,
        "row 1 unclaimed"
    );
    let bare = judge_node_by(
        Relation::Choice,
        &op,
        Elem::I64,
        &picks(1, 0),
        &none,
        &[],
        None,
    );
    assert!(!bare.admissible, "no decoded inputs");
}
