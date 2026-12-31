//! A result over a value that is known within a bound says how far it may be off itself: every
//! value inside the bound gives one inside the result's, and the bound is not much wider than that.
use super::{node, Members, Op, Term, Value};
use crate::judge::stored::Elem;

fn over(op: &Op, first: Term<'_>, second: Term<'_>) -> Value {
    node(op, &[Members(vec![first]), Members(vec![second])]).expect("a result")
}

fn exact(values: &[f64]) -> Term<'_> {
    Term {
        values,
        bounds: &[],
    }
}

/// The farthest that a result over `first` and `second`, each moved by its bound times one of
/// `-1, -1/2, 0, 1/2, 1`, lies from `value`, by element.
fn farthest(
    op: &Op,
    (first, by): (&[f64], &[f64]),
    (second, by2): (&[f64], &[f64]),
    value: &Value,
) -> Vec<f64> {
    let mut far = vec![0.0f64; value.values.len()];
    let steps = [-1.0, -0.5, 0.0, 0.5, 1.0];
    // Each element of the first goes its own way: the digits of `k` in base 5.
    for k in 0..5usize.pow(first.len() as u32) {
        let moved: Vec<f64> = first
            .iter()
            .zip(by)
            .enumerate()
            .map(|(i, (x, b))| x + b * steps[k / 5usize.pow(i as u32) % 5])
            .collect();
        for s in steps {
            let other: Vec<f64> = second.iter().zip(by2).map(|(x, b)| x + b * s).collect();
            let got = over(op, exact(&moved), exact(&other));
            far.iter_mut()
                .zip(got.values.iter().zip(&value.values))
                .for_each(|(f, (a, b))| *f = f.max((a - b).abs()));
        }
    }
    far
}

#[test]
fn a_product_carries_the_bound_of_its_rows() {
    let op = Op::Matmul {
        places: 1,
        out: 2,
        inner: 3,
    };
    let (x, by, w) = (
        [1.0, -2.0, 0.5],
        [0.01, 0.0, 0.25],
        [1.0, 2.0, -3.0, 0.5, 0.0, 4.0],
    );
    let value = over(
        &op,
        Term {
            values: &x,
            bounds: &by,
        },
        exact(&w),
    );
    let far = farthest(&op, (&x, &by), (&w, &[0.0; 6]), &value);
    // 0.01 of the first and 0.25 of the third: 0.01 + 0.75, and 0.005 + 1.
    for (i, want) in [0.76, 1.005].into_iter().enumerate() {
        assert!(
            (far[i] - want).abs() < 1e-12 && far[i] <= value.bounds[i],
            "{far:?} {value:?}"
        );
        assert!(value.bounds[i] < want + 1e-12, "{value:?}");
    }
    let alone = over(&op, exact(&x), exact(&w)).bounds;
    assert!(
        alone.iter().all(|b| *b < 1e-13),
        "of exact rows it has the product's own bound: {alone:?}"
    );
}

#[test]
fn a_sigmoid_gate_carries_the_bounds_of_its_two_operands() {
    let op = Op::GatedSigmoid {
        gates: 2,
        each: 2,
        format: Elem::Bf16,
    };
    let up = [3.0, -2.0, 0.0, 1e3];
    for gates in [[0.0, 2.0], [-20.0, 30.0], [-88.0, -700.0]] {
        for (b, b2) in [(1e-3, 0.0), (0.0, 1e-3), (0.5, 0.25), (2.0, 0.0)] {
            let (by, by2) = ([b; 2], [b2; 4]);
            let value = over(
                &op,
                Term {
                    values: &gates,
                    bounds: &by,
                },
                Term {
                    values: &up,
                    bounds: &by2,
                },
            );
            let far = farthest(&op, (&gates, &by), (&up, &by2), &value);
            for (i, far) in far.into_iter().enumerate() {
                // This test's own moved gate is rounded in f64: at -700 by 2^-44, and the sigmoid
                // with it by that share.
                let own = 2f64.powi(-42) * value.values[i].abs();
                assert!(
                    far <= value.bounds[i] + own,
                    "{gates:?} {b} {b2}, {i}: {far} {value:?}"
                );
            }
        }
    }
    // Where the sigmoid underflows to 0 it may still move by much, times the number that it gates.
    for (gate, b, u) in [
        (-750.0, 10.0, 1e3),
        (-746.0, 1.0, 1e38),
        (-750.0, 10.0, 1e38),
    ] {
        let (gates, by, up) = ([gate, 0.0], [b, 0.0], [u, 1.0, 1.0, 1.0]);
        let value = over(
            &op,
            Term {
                values: &gates,
                bounds: &by,
            },
            exact(&up),
        );
        let far = farthest(&op, (&gates, &by), (&up, &[0.0; 4]), &value)[0];
        assert!(
            far > 1e-320 && far <= value.bounds[0],
            "{gate} within {b}, {u}: {far} {value:?}"
        );
    }
    // Far below 0 a gate's bound counts for as little as the gate itself.
    let value = over(
        &op,
        Term {
            values: &[-88.0, 0.0],
            bounds: &[1e-3, 0.0],
        },
        exact(&up),
    );
    assert!(
        value.bounds[0] <= 1.01e-3 * value.values[0].abs() && value.bounds[0] > 0.0,
        "{value:?}"
    );
}
