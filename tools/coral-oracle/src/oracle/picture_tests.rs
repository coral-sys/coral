use super::super::{allowances, evaluate, Op, OpArg, OpNode};
use super::*;
use crate::judge::stored::Elem;

fn exact(values: &[f64]) -> Term<'_> {
    Term {
        values,
        bounds: &[],
    }
}

/// Worked out by hand.
#[test]
fn a_byte_becomes_a_number_between_minus_one_and_one() {
    let got = affine(&exact(&[0.0, 255.0, 128.0, 51.0]), 2, 255, 255).expect("a value");
    let want = [-1.0, 1.0, 1.0 / 255.0, -0.6];
    assert!(got
        .values
        .iter()
        .zip(want)
        .zip(&got.bounds)
        .all(|((x, y), b)| (x - y).abs() <= *b && *b < 1e-14));
    assert!(affine(&exact(&[1.0]), 2, 255, 0).is_err());
}

/// A matrix of 2 rows and 3 columns turned, and the same with runs of two and twice.
#[test]
fn two_axes_change_places_and_the_runs_stay_whole() {
    let x: Vec<f64> = (0..6).map(f64::from).collect();
    assert_eq!(
        swap_axes(&x, [1, 2, 3, 1]).expect("a turn"),
        [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    );
    let x: Vec<f64> = (0..24).map(f64::from).collect();
    let got = swap_axes(&x, [2, 2, 3, 2]).expect("a turn");
    assert_eq!(
        got[..12],
        [0.0, 1.0, 6.0, 7.0, 2.0, 3.0, 8.0, 9.0, 4.0, 5.0, 10.0, 11.0]
    );
    assert_eq!(
        got[12..].iter().map(|x| x - 12.0).collect::<Vec<_>>(),
        got[..12]
    );
    // Exchanged back it is what it was.
    assert_eq!(swap_axes(&got, [2, 3, 2, 2]).expect("a turn"), x);
    assert!(swap_axes(&x, [2, 2, 3, 1]).is_err());
}

/// **Numbers that were rounded and then change places carry what they may be off by to their new
/// places**, through one exchange and through the next, so a planted wrong number lies beyond it.
/// An input that changes places carries nothing.
#[test]
fn a_rounded_number_takes_its_allowance_along() {
    let node = |op, format, arg| OpNode {
        op,
        format,
        args: vec![arg],
    };
    let swap = |words, arg| node(Op::SwapAxes { words }, None, arg);
    let affine = Op::Affine {
        length: 6,
        up: 2,
        less: 255,
        parts: 255,
    };
    let body = [
        node(affine, Some(Elem::Bf16), OpArg::Input(0)),
        swap([1, 2, 3, 1], OpArg::Body(0)),
        swap([1, 3, 2, 1], OpArg::Body(1)),
        swap([1, 2, 3, 1], OpArg::Input(0)),
    ];
    let v = evaluate(&body, &[&[&[0.0, 255.0, 128.0, 51.0, 100.0, 140.0]]]).expect("values");
    let far = allowances(&body[0], &v[0].values, &v[0].also).expect("a rounded step");
    assert!(far.iter().all(|x| *x > 0.0) && far[0] != far[2], "{far:?}");
    assert_eq!(v[1].slack, swap_axes(&far, [1, 2, 3, 1]).expect("a turn"));
    assert_ne!(v[1].slack, far);
    assert_eq!((&v[2].slack, &v[3].slack), (&far, &vec![]));
}

/// The row 1, 3 has the mean 2 and the variance 1.
#[test]
fn a_layer_norm_takes_the_mean_off_and_adds_the_bias() {
    let got = layer_norm(
        &exact(&[1.0, 3.0, 5.0, 5.0]),
        &[2.0, 4.0],
        &[10.0, 20.0],
        2,
        (3, 1),
    )
    .expect("a value");
    // The variance and epsilon make 4, whose root is 2. A row of one number has the bias alone, and
    // that is exact.
    assert_eq!(got.values, [9.0, 22.0, 10.0, 20.0]);
    assert!(got.bounds.iter().all(|b| *b < 1e-13), "{:?}", got.bounds);
    assert!(layer_norm(&exact(&[1.0, 3.0]), &[2.0, 4.0], &[10.0], 2, (3, 1)).is_err());
    // An operand that is off by a little moves the result by no more than its bound says.
    let off = [1e-12, -1e-12];
    let near = layer_norm(
        &exact(&[1.0 + off[0], 3.0 + off[1]]),
        &[2.0, 4.0],
        &[10.0, 20.0],
        2,
        (3, 1),
    )
    .expect("a value");
    let with = layer_norm(
        &Term {
            values: &[1.0, 3.0],
            bounds: &[1e-12; 2],
        },
        &[2.0, 4.0],
        &[10.0, 20.0],
        2,
        (3, 1),
    );
    let with = with.expect("a value");
    assert!(near
        .values
        .iter()
        .zip(&with.values)
        .zip(&with.bounds)
        .all(|((x, y), b)| (x - y).abs() <= *b));
}

/// **A row whose numbers are all one has the bias alone**, also where each is off by a little: the
/// epsilon keeps the root away from 0, so what the row may be off by stays small. One that is off
/// by as much as the epsilon's root has no answer.
#[test]
fn a_flat_row_that_is_off_by_a_little_has_the_bias() {
    let of = |off: f64| {
        let x = Term {
            values: &[2.0; 4],
            bounds: &[off; 4],
        };
        layer_norm(
            &x,
            &[1.0, -1.0, 3.0, 0.5],
            &[10.0, 20.0, 30.0, 40.0],
            4,
            (1, 1_000_000),
        )
    };
    let got = of(1e-14).expect("a value");
    assert_eq!(got.values, [10.0, 20.0, 30.0, 40.0]);
    // Two errors, times the weight 3, over the root 0.001.
    assert!(
        got.bounds.iter().all(|b| (1e-14..7e-11).contains(b)),
        "{:?}",
        got.bounds
    );
    // A right result over numbers that are off by so much lies within it.
    let near = layer_norm(
        &exact(&[2.0 + 1e-14, 2.0, 2.0 - 1e-14, 2.0]),
        &[1.0, -1.0, 3.0, 0.5],
        &got.values,
        4,
        (1, 1_000_000),
    );
    let near = near.expect("a value").values;
    assert!(
        near.iter()
            .zip(&got.values)
            .zip(&got.bounds)
            .all(|((x, y), b)| (x - y).abs() <= *b),
        "{near:?}"
    );
    assert!(of(1e-3).is_err());
}

#[test]
fn the_gelu_is_the_tanh_form() {
    let got = gelu_tanh(&exact(&[0.0, 1.0, -1.0, 40.0, -40.0]))
        .expect("a value")
        .values;
    // `(1 + tanh(0.797884560802865 * 1.044715)) / 2`, worked out in 40 digits.
    assert!(
        (got[1] - 0.841_191_990_608_276_7).abs() < 1e-15,
        "{}",
        got[1]
    );
    assert!((got[1] + got[2] - 0.0).abs() < 1.0 && (got[1] - got[2] - 1.0).abs() < 1e-15);
    assert_eq!((got[0], got[3]), (0.0, 40.0));
    assert!(got[4].abs() < 1e-300);
}

#[test]
fn the_mean_is_of_each_groups_rows() {
    let x: Vec<f64> = (0..8).map(f64::from).collect();
    let got = mean_rows(&exact(&x), 2, 2).expect("a value");
    assert_eq!(
        (got.values, got.bounds),
        (vec![1.0, 2.0, 5.0, 6.0], vec![0.0; 4])
    );
    assert!(mean_rows(&exact(&x), 3, 2).is_err());
}
