use super::*;
use crate::inputs::plain;
use crate::oracle::{one_tensor, Op};
use coral_operator_values::math::rotate_pairs;

const WORDS: &[u64] = &[3, 8, 0];

fn op() -> TurnedBackOp {
    read(WORDS).expect("words").0
}

/// Three heads of eight numbers, and the cosines and sines of four angles.
fn operands() -> [Vec<f64>; 3] {
    let angles = [0.3, 1.1, 2.0, 5.5];
    [
        plain(2, 0, 24),
        angles.iter().map(|a: &f64| a.cos()).collect(),
        angles.iter().map(|a| a.sin()).collect(),
    ]
}

/// **The value is the one of `coral-operator-values`**, by which the walk of the model's graph is
/// held, and it takes the turn of `coral/rotate-pairs` back.
#[test]
fn it_takes_a_turn_back() {
    let [x, cos, sin] = operands();
    let near = |a: &[f64], b: &[f64]| {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-13)
    };
    let of = |x: &[f64]| {
        let args = [one_tensor(x), one_tensor(&cos), one_tensor(&sin)];
        op().value(&args).expect("a value").values
    };
    assert!(near(&of(&x), &rotate_pairs(&x, 8, &cos, &sin, -1.0)));
    assert!(near(&of(&rotate_pairs(&x, 8, &cos, &sin, 1.0)), &x));
}

/// **How far the result moves** covers what it does when each operand moves by as much, one way or
/// the other.
#[test]
fn it_moves_with_each_operand() {
    let of = operands();
    let off: [Vec<f64>; 3] = [vec![0.01; 24], vec![0.002; 4], vec![0.003; 4]];
    let value = |of: &[Vec<f64>; 3]| {
        op().value(&of.each_ref().map(|x| one_tensor(x)))
            .expect("a value")
    };
    let right = value(&of);
    for at in 0..3 {
        let mut moved = [None; 3];
        moved[at] = Some(&off[at][..]);
        let args = of.each_ref().map(|x| one_tensor(x));
        let far = op().carried(&args, &right, &moved).expect("known");
        let mut other = of.clone();
        for (i, (x, by)) in other[at].iter_mut().zip(&off[at]).enumerate() {
            *x += if i % 2 == 0 { *by } else { -by };
        }
        let other = value(&other).values;
        let by: Vec<f64> = other
            .iter()
            .zip(&right.values)
            .map(|(a, b)| (a - b).abs())
            .collect();
        assert!(
            by.iter().zip(&far).all(|(by, far)| *by <= far + 1e-12),
            "operand {at}"
        );
        assert!(by.iter().any(|by| *by > 0.0), "operand {at}");
    }
}

/// Words that have no pairs, no head, or another number of words.
#[test]
fn other_words_are_none_of_its() {
    for w in [
        &[3, 7, 0][..],
        &[0, 8, 0],
        &[3, 0, 0],
        &[1, 3, 8, 0],
        &[3, 8, 99],
    ] {
        assert!(
            Op::from_attributes("coral/unrotate-pairs", w).is_err(),
            "{w:?}"
        );
    }
    assert!(Op::from_attributes("coral/unrotate-pairs", WORDS).is_ok());
}
