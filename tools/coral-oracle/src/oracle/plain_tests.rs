//! The plain sums against the exact ones, over long windows, terms that cancel and a planted fault
//! of the sum itself.
use super::super::attention::{attention as judged, Attention, Mask};
use super::super::sum::fsum;
use super::*;

/// A number of 8 significant bits within 1, for a place.
fn number(at: u64) -> f64 {
    let z = (at ^ 0x5DEE_CE66).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((z >> 56) as f64 - 127.5) / 128.0
}

/// `n` rows of 16 numbers, each `of` its place.
fn rows(n: usize, of: impl Fn(u64) -> f64) -> Vec<Vec<f64>> {
    (0..n as u64)
        .map(|t| (0..16).map(|c| of(t * 16 + c)).collect())
        .collect()
}

fn slices(rows: &[Vec<f64>]) -> Vec<&[f64]> {
    rows.iter().map(Vec::as_slice).collect()
}

/// The right sums of `values` by `weights`, each rounded once, and those of their terms' sizes.
fn once(values: &[&[f64]], weights: &[f64]) -> Sums {
    let of = |f: fn(f64) -> f64| {
        (0..values[0].len())
            .map(|c| fsum(values.iter().zip(weights).map(|(v, w)| f(v[c]) * w)).0)
            .collect()
    };
    Sums {
        of: of(|x| x),
        sizes: of(f64::abs),
    }
}

/// Values of either sign, and values that cancel but for the last few of a long window.
fn windows(n: usize) -> [(&'static str, Vec<Vec<f64>>); 2] {
    let pairs = move |at: u64| {
        let t = at / 16;
        let beside = number(t / 2 * 16 + at % 16);
        if t + 3 > n as u64 {
            2f64.powi(-20) * number(at)
        } else if t.is_multiple_of(2) {
            beside
        } else {
            -beside
        }
    };
    [("random", rows(n, number)), ("cancelling", rows(n, pairs))]
}

/// Whether plain sums lie within their share of the terms' sizes.
fn within_share(got: &Sums, want: &Sums, keys: usize) -> bool {
    let share = gamma(keys.div_ceil(4) + 8);
    let near = |((got, want), size): ((&f64, &f64), &f64)| {
        (got - want).abs() <= share * size + U * want.abs()
    };
    got.of.iter().zip(&want.of).zip(&want.sizes).all(near)
}

/// **A plain sum lies within its bound of the right one**, whatever its terms and their number; and
/// one that leaves out a key does not, however long the window: so the bound says something.
#[test]
fn a_plain_sum_that_lost_a_key_is_outside_its_bound() {
    for n in [1, 3, 4, 5, 31, 32, 33, 67, 1000, 20_001] {
        for (what, values) in windows(n) {
            let values = slices(&values);
            let weights: Vec<f64> = (0..n)
                .map(|t| (4.0 * number(t as u64 + 77)).exp())
                .collect();
            let want = once(&values, &weights);
            let of =
                |values: &[&[f64]], weights: &[f64]| weighted(values, &[weights], 16).remove(0);
            assert!(
                within_share(&of(&values, &weights), &want, n),
                "{what}, {n} keys: a right sum is outside"
            );
            for lost in [0, n / 2, n.saturating_sub(4)] {
                let (mut values, mut weights) = (values.clone(), weights.clone());
                values.remove(lost);
                weights.remove(lost);
                assert!(
                    !within_share(&of(&values, &weights), &want, n),
                    "{what}, {n} keys: key {lost} is not missed"
                );
            }
        }
    }
}

/// Over a long window with its largest score near 16,000, as a served model may have it, the plain
/// way answers for every head and stays far below what is asked of it.
#[test]
fn large_scores_over_a_long_window_need_no_exact_sum() {
    let n = 5000;
    let own = 126.5f64;
    let beside = |of: &dyn Fn(u64) -> f64, at: u64| if at % 16 == 15 { own * 2.0 } else { of(at) };
    let keys = rows(n, |at| beside(&|at| number(at + 1), at));
    let q: Vec<f64> = (0..8 * 16)
        .map(|at| beside(&|at| 3.0 * number(at + 5), at))
        .collect();
    let a = Attention {
        places: 1,
        heads: 8,
        kv_heads: 1,
        dim: 16,
        mask: Mask::Causal,
        skip: false,
        divisor: 16,
    };
    for (what, values) in windows(n) {
        let got = judged(&a, &q, &slices(&keys), &slices(&values), None).expect("a value");
        assert_eq!(got.summed_exactly, 0, "{what}: heads on the exact way");
        let widest = got
            .bounds
            .iter()
            .zip(&got.also)
            .map(|(b, also)| b / also)
            .fold(0.0, f64::max);
        assert!(
            widest < 2f64.powi(-24),
            "{what}: the bound is {widest} of what the rule gives"
        );
    }
}

/// With no key, or no query head, there is no score and no sum, and a head without a key has no
/// plain value.
#[test]
fn no_key_and_no_head_give_nothing() {
    let (q, some): (&[f64], &[&[f64]]) = (&[1.0, 2.0], &[&[3.0, 4.0]]);
    assert!(scores(&[q], &[], &|_| 1.0).is_empty() && scores(&[], some, &|_| 1.0).is_empty());
    assert_eq!(scores(&[q, q], some, &|_| 2.0), [22.0, 22.0]);
    assert_eq!(attention(&[q, q], &[], &[], 1.0, 1.0), [None, None]);
    assert!(attention(&[], some, some, 1.0, 1.0).is_empty() && weighted(some, &[], 2).is_empty());
}
