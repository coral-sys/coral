//! The inner number that a set of [`super::inside`] rests on, over numbers as a model's weights
//! give them.
use super::*;
use crate::inputs::plain;

/// Groups of 128 with a scale as computed.
const OF_128: Groups = Groups { size: 128, form: 0 };

/// `n` numbers about as a sum of products of a model gives them, others for each `seed`.
fn numbers(seed: usize, n: usize) -> Vec<f64> {
    let [a, b, c] = [1, 2, 3].map(|port| plain(seed, port, n));
    a.iter()
        .zip(b)
        .zip(c)
        .map(|((a, b), c)| (a + b + c) / 64.0)
        .collect()
}

/// **One scale for the whole row shows over a smaller first group too**: with a quarter of the
/// others' size there, the numbers behind the first group still get the code of 0 by its scale, in
/// each of 200 rows of a served width.
#[test]
fn one_scale_for_the_row_gives_the_chosen_number_the_code_of_0() {
    for seed in 0..200 {
        let mut all = numbers(seed, 512);
        all[..128].iter_mut().for_each(|x| *x *= FAR / 4.0);
        let moved: Vec<f64> = all.iter().map(|x| x.abs() * ROUNDED * 4.0).collect();
        let at = farthest(&all, &moved, OF_128, &|_| true).expect("a number");
        assert!(at >= 128 && all[at] != 0.0, "row {seed}: {at}");
        assert_eq!(
            rounded(&all, 512, 0).expect("codes")[at],
            0.0,
            "row {seed}, number {at}"
        );
    }
}

/// A number that the last product does not read is not chosen, and where it reads none there is no
/// set.
#[test]
fn a_number_that_no_product_reads_is_not_chosen() {
    let mut all = numbers(7, 512);
    all[..128].iter_mut().for_each(|x| *x *= FAR);
    let moved: Vec<f64> = all.iter().map(|x| x.abs() * ROUNDED * 4.0).collect();
    let first = farthest(&all, &moved, OF_128, &|_| true).expect("a number");
    assert_ne!(
        farthest(&all, &moved, OF_128, &|c| c != first).expect("another"),
        first
    );
    assert!(farthest(&all, &moved, OF_128, &|_| false).is_err());
}
