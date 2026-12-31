//! The latent check on a toy meaning (the first argmax): a near-tie inside the allowance passes, a
//! choice farther behind than twice the allowance is refused, an exactly matched row passes only
//! the exact answer, and an output naming no entry is judged on the latent itself.
use super::*;

/// The first index of the largest entry, `-1` for an empty row, `-2` for a non-finite entry.
fn first_argmax(_: usize, w: &[f64]) -> i64 {
    if w.iter().any(|x| !x.is_finite()) {
        return -2;
    }
    let mut best: Option<usize> = None;
    for (j, &x) in w.iter().enumerate() {
        if best.is_none_or(|b| x > w[b]) {
            best = Some(j);
        }
    }
    best.map_or(-1, |j| j as i64)
}

fn row(latent: &[f64], got: i64, a: f64) -> LatentOutput<'_> {
    LatentOutput {
        latent,
        got,
        allow: vec![a; latent.len()],
    }
}

#[test]
fn the_favouring_witness_raises_the_choice_and_lowers_the_rest() {
    let w = favouring_witness(&[1.0, 2.0, 3.0], 1, &[0.5, 0.25, 0.125]);
    assert_eq!(w, vec![0.5, 2.25, 2.875]);
    assert_eq!(
        favouring_witness(&[1.0, 2.0], -1, &[0.5, 0.5]),
        vec![1.0, 2.0],
        "no entry chosen"
    );
    assert_eq!(
        favouring_witness(&[1.0, 2.0], 7, &[0.5, 0.5]),
        vec![1.0, 2.0],
        "an entry past the row"
    );
    assert_eq!(
        disfavouring_witness(&[1.0, 2.0, 3.0], 1, &[0.5, 0.25, 0.125]),
        vec![1.5, 1.75, 3.125]
    );
}

/// Planted control: a choice further behind than twice the allowance is refused, naming the row.
#[test]
fn a_near_tie_inside_the_allowance_passes_and_one_beyond_it_is_refused() {
    let l = [0.0, 1.0, 1.05, -3.0];
    assert!(
        judge_rows(&[row(&l, 2, 0.1)], &first_argmax).admissible,
        "the exact answer"
    );
    assert!(
        judge_rows(&[row(&l, 1, 0.1)], &first_argmax).admissible,
        "0.05 behind, allowance 0.1"
    );
    let v = judge_rows(&[row(&l, 2, 0.02), row(&l, 1, 0.02)], &first_argmax);
    assert!(!v.admissible);
    assert_eq!(v.worst_index, Some(1));
    assert!(v.refusal.unwrap_or_default().contains("gives 2"));
}

#[test]
fn an_exact_row_passes_only_the_exact_answer() {
    let l = [2.0, 5.0, 5.0];
    assert!(
        judge_rows(&[row(&l, 1, 0.0)], &first_argmax).admissible,
        "the first of tied maxima"
    );
    assert!(
        !judge_rows(&[row(&l, 2, 0.0)], &first_argmax).admissible,
        "ties broken to the larger index"
    );
}

#[test]
fn an_output_naming_no_entry_is_judged_on_the_latent() {
    let bad = [0.0, f64::NAN, 1.0];
    assert!(judge_rows(&[row(&bad, -2, 0.0)], &first_argmax).admissible);
    assert!(
        !judge_rows(&[row(&bad, 2, 0.0)], &first_argmax).admissible,
        "a pick from a non-finite row"
    );
    assert!(
        !judge_rows(&[row(&[1.0, 2.0], -2, 0.5)], &first_argmax).admissible,
        "not finite on a finite row"
    );
}

#[test]
fn the_allowance_is_the_relations_formula_at_the_rows_scale() {
    let l = [-8.0, 2.0, f64::INFINITY, 0.5];
    let a = allowance(ToleranceClass::SUMMED, Elem::F32, &l);
    assert_eq!(a[2], 0.0, "a non-finite entry keeps its value");
    for j in [0, 1, 3] {
        assert_eq!(
            a[j],
            crate::judge::relation::allowance(ToleranceClass::SUMMED, Elem::F32, l[j], 8.0)
        );
    }
    assert!(
        a[1] >= 8.0 / 256.0,
        "the row term at the row's largest finite magnitude"
    );
}

#[test]
fn a_mismatched_allowance_is_refused() {
    let l = [1.0, 2.0];
    let r = LatentOutput {
        latent: &l,
        got: 1,
        allow: vec![0.0],
    };
    assert!(!judge_rows(&[r], &first_argmax).admissible);
}
