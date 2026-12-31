//! The two mixings against numbers worked out by hand, and what is said of an operand that moves.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
use super::*;
use crate::oracle::Term;

/// The operands of one item with the small sizes `w`.
fn operands(id: &str, w: &[u64]) -> Vec<Vec<f64>> {
    let (k, n) = (w[0] as usize, w[1] as usize);
    let lens = if id == "coral/hyper-in" {
        vec![k * n, k]
    } else {
        vec![n, k * n, k, k * k]
    };
    lens.into_iter()
        .enumerate()
        .map(|(i, n)| crate::inputs::plain(i, 0, n))
        .collect()
}

fn exact(values: &[f64]) -> Term<'_> {
    Term {
        values,
        bounds: &[],
    }
}

/// The value of operator `id` with these words at these operands.
fn value(id: &str, words: &[u64], args: &[&[f64]]) -> Result<Vec<f64>, String> {
    let (op, _) = HyperOp::of_words(id, words).expect("its own")?;
    op.value(
        &args
            .iter()
            .map(|x| Members(vec![exact(x)]))
            .collect::<Vec<_>>(),
    )
    .map(|v| v.values)
}

/// Worked out by hand: 1 1 + 1 10 + 3 100, 1 2 + 1 20 + 3 200, 2 1 + 2 10 + 4 100, 2 2 + 2 20 +
/// 4 200.
#[test]
fn each_new_copy_goes_by_a_column_of_the_matrix() {
    let (x, old, by) = ([1.0, 2.0], [10.0, 20.0, 100.0, 200.0], [1.0, 2.0]);
    let of = |m: &[f64]| value("coral/hyper-out", &[2, 2, 0], &[&x, &old, &by, m]).expect("copies");
    assert_eq!(of(&[1.0, 2.0, 3.0, 4.0]), [311.0, 622.0, 422.0, 844.0]);
    // Control: the matrix by its rows gives other copies.
    assert_ne!(of(&[1.0, 3.0, 2.0, 4.0]), [311.0, 622.0, 422.0, 844.0]);
}

/// Worked out by hand: 2 1 + 10 3, 2 2 + 10 4.
#[test]
fn the_row_is_the_copies_by_their_weights() {
    let v = value(
        "coral/hyper-in",
        &[2, 2, 0],
        &[&[1.0, 2.0, 3.0, 4.0], &[2.0, 10.0]],
    )
    .expect("a row");
    assert_eq!(v, [32.0, 44.0]);
}

#[test]
fn operands_that_do_not_fit_are_refused() {
    let x = [1.0; 4];
    for id in ["coral/hyper-in", "coral/hyper-out"] {
        assert!(
            HyperOp::of_words(id, &[1 << 40, 1 << 40, 0]).is_some_and(|op| op.is_err()),
            "{id}: too many to count"
        );
    }
    assert!(value("coral/hyper-in", &[2, 2, 0], &[&x, &[1.0; 3]]).is_err());
    assert!(value("coral/hyper-out", &[2, 2, 0], &[&x, &x, &[1.0; 2], &x]).is_err());
    assert!(value("coral/hyper-in", &[2, 2, 0], &[&x]).is_err());
}

/// Moves that do not fit are an error and no zeros, and so is a size of 0 in an operator that
/// nobody read from words.
#[test]
fn moves_that_do_not_fit_are_refused() {
    let (op, _) = HyperOp::of_words("coral/hyper-in", &[2, 2, 0])
        .expect("its own")
        .expect("its words");
    let args = [
        Members(vec![exact(&[1.0, 2.0, 3.0, 4.0])]),
        Members(vec![exact(&[2.0, 10.0])]),
    ];
    let of = |moved: &[Option<&[f64]>]| op.carried(&args, &Value::exact(vec![32.0, 44.0]), moved);
    assert_eq!(
        of(&[Some(&[0.5, 0.0, 0.25, 0.0]), None]).expect("they fit"),
        [3.5, 0.0]
    );
    assert!(
        of(&[Some(&[0.1]), None]).is_err()
            && of(&[None]).is_err()
            && of(&[None, None, None]).is_err()
    );
    let empty = HyperOp::In {
        copies: 1,
        width: 0,
    };
    assert!(empty
        .value(&[Members(vec![exact(&[])]), Members(vec![exact(&[1.0])])])
        .is_err());
}

/// **A move is the move alone**: no rounding of a sum in f64 is added to it, as a judge gives it to
/// a kernel as room. 2 (1/4 - 2^-53) + 10 0 is 1/2 - 2^-52, to the last digit.
#[test]
fn a_move_has_no_rounding_in_it() {
    let (op, _) = HyperOp::of_words("coral/hyper-in", &[2, 2, 0])
        .expect("its own")
        .expect("its words");
    let args = [
        Members(vec![exact(&[1.0, 2.0, 3.0, 4.0])]),
        Members(vec![exact(&[2.0, 10.0])]),
    ];
    let by = [0.25 - 2f64.powi(-53), 0.0, 0.0, 0.0];
    let moved = op
        .carried(&args, &Value::exact(vec![32.0, 44.0]), &[Some(&by), None])
        .expect("they fit");
    assert_eq!(moved, [0.5 - 2f64.powi(-52), 0.0]);
}

/// The bound holds all terms at the two ends of f64: two products whose own rounding is none by
/// itself and one unit of the smallest number together, and a term behind the one at which the sum
/// is beyond all numbers.
#[test]
fn a_bound_holds_every_term_at_the_ends_of_f64() {
    let of = |copies: usize, x: &[f64], by: &[f64]| {
        let (op, _) = HyperOp::of_words("coral/hyper-in", &[copies as u64, 1, 1])
            .expect("its own")
            .expect("its words");
        op.value(&[Members(vec![exact(x)]), Members(vec![exact(by)])])
            .expect("they fit")
    };
    let a = 2f64.powi(-511);
    let least = f64::from_bits(1);
    let v = of(2, &[a, -a], &[a, a]);
    assert_eq!((v.values[0], v.bounds[0]), (0.0, 3.0 * least));
    let v = of(3, &[f64::MAX, f64::MAX, f64::NAN], &[1.0; 3]);
    assert!(v.values[0] == f64::INFINITY && v.bounds[0].is_nan() && v.also[0].is_nan());
}

/// **What is said of a hidden operand holds**: each operand that an earlier step may make is moved
/// a little in many ways, and no result moves farther than [`FamilyOp::carried`] says. Nor is that
/// a loose word: some result moves by a tenth of it.
#[test]
fn no_result_moves_farther_than_a_hidden_operand_carries() {
    for row in OPERATORS {
        let (id, words) = (row.entry.id, row.words);
        let case = operands(id, words);
        let (op, _) = HyperOp::of_words(id, words)
            .expect("its own")
            .expect("its words");
        let value = |case: &[Vec<f64>]| {
            op.value(
                &case
                    .iter()
                    .map(|x| Members(vec![exact(x)]))
                    .collect::<Vec<_>>(),
            )
            .expect(id)
        };
        let whole = value(&case);
        assert!(
            (0..case.len()).any(|i| op.takes_a_bound(i)),
            "{id}: nothing is asked"
        );
        for moving in (0..case.len()).filter(|i| op.takes_a_bound(*i)) {
            let largest = case[moving].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let by: Vec<f64> = (0..case[moving].len())
                .map(|i| largest * 1e-5 * ((i * 7 + 3) % 5) as f64)
                .collect();
            let args: Vec<Members<'_>> = case.iter().map(|x| Members(vec![exact(x)])).collect();
            let moved: Vec<Option<&[f64]>> = (0..case.len())
                .map(|i| (i == moving).then_some(&by[..]))
                .collect();
            let said = op.carried(&args, &whole, &moved).expect(id);
            let mut nearest = 0.0f64;
            for way in 0..24usize {
                let mut other = case.clone();
                for (i, (x, by)) in other[moving].iter_mut().zip(&by).enumerate() {
                    *x += if (i / (way % 6 + 1) + way) % 2 == 0 {
                        *by
                    } else {
                        -by
                    };
                }
                for (i, (y, said)) in value(&other).values.iter().zip(&said).enumerate() {
                    let far = (y - whole.values[i]).abs();
                    let room = said * 1.001 + 1e-13 * whole.values[i].abs();
                    assert!(
                        far <= room,
                        "{id} operand {moving}, result {i} moved by {far}, said {said}"
                    );
                    if *said > 0.0 {
                        nearest = nearest.max(far / said);
                    }
                }
            }
            assert!(nearest > 0.1, "{id} operand {moving}: {nearest}");
        }
    }
}

/// The operands that are said to give a wanted result give it, whatever stands at the places that
/// are not named.
#[test]
fn a_wanted_result_comes_from_the_operands_that_are_named() {
    let result = [1.0, -2.0, 3.0, 0.5, 4.0, 8.0];
    let (op, _) = HyperOp::of_words("coral/hyper-out", &[3, 2, 0])
        .expect("its own")
        .expect("its words");
    let mut args = [
        vec![7.0; 2],
        vec![7.0; 6],
        vec![7.0, 9.0, 11.0],
        vec![7.0; 9],
    ];
    for (i, x) in op.in_front(&result.map(Some)).expect("known") {
        args[i] = x.into_iter().map(|x| x.expect("a number")).collect();
    }
    let args: Vec<Members<'_>> = args.iter().map(|x| Members(vec![exact(x)])).collect();
    assert_eq!(op.value(&args).expect("copies").values, result);
}
