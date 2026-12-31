//! The answers of the published code ([`coral_test_plans::authors::published`]) for the model of
//! each number of dense layers, and how far a row of logits is from another.
use coral_test_plans::authors::published::{deepseek, Published};
use coral_test_plans::deepseek::LAYERS;

/// The answers for the model whose first `dense` layers have no experts.
pub(crate) fn cases(dense: u64) -> Vec<Published> {
    assert!(
        [1, LAYERS].contains(&dense),
        "no answers for {dense} dense layers"
    );
    deepseek(dense == LAYERS).expect("the published answers")
}

/// The largest distance of two rows of logits, in relation to the largest of the second; infinite
/// where a number of either is not finite.
pub(crate) fn distance(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    if got.iter().chain(want).any(|x| !x.is_finite()) {
        return f64::INFINITY;
    }
    let largest = want.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    assert!(largest > 0.0, "a row of zeros has no scale");
    got.iter()
        .zip(want)
        .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()))
        / largest
}

/// `f64::max` passes over what is no number, so a row of them would lie at distance 0.
#[test]
fn a_row_of_no_numbers_is_far() {
    assert_eq!(distance(&[1.0, 2.5], &[1.0, 2.0]), 0.25);
    assert_eq!(distance(&[1.0, f64::NAN], &[1.0, 2.0]), f64::INFINITY);
    assert_eq!(distance(&[f64::NAN; 2], &[1.0, 2.0]), f64::INFINITY);
}
