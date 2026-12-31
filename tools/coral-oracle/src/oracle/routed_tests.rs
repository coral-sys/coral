//! The router's values worked out by hand, and what a kernel of 32 bits may do with scores that it
//! cannot tell from 0.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
use super::*;
use crate::judge::ops::relation;
use crate::oracle::{judge_node_by, node, one_tensor, Op};

/// Logits whose softplus is `ln 2`, 1 and 4, so the scores are 0.832555, 1 and 2.
const LOGITS: [f64; 3] = [0.0, 0.541_324_854_612_918_1, 3.981_514_553_174_113_4];

fn choose(bias: [f64; 3], ids: &[f64]) -> Result<(), String> {
    let (op, _) = Op::from_attributes("coral/routed-choice", &[3, 2]).expect("the words");
    let args = [one_tensor(&LOGITS), one_tensor(&bias)];
    let by_op = op.chooses(&args, ids);
    // The judge of what is stored says the same.
    let bytes: Vec<u8> = ids.iter().flat_map(|x| Elem::I32.encode(*x)).collect();
    let right = node(&op, &args).expect("a choice");
    let rel = relation(&op, Elem::I32).expect("a relation");
    let inputs: [&[&[f64]]; 2] = [&[&LOGITS], &[&bias]];
    let said = judge_node_by(rel, &op, Elem::I32, &bytes, &right, &inputs, None);
    assert_eq!(said.refusal.is_none(), by_op.is_ok(), "{said:?}");
    by_op
}

/// With the biases 1.5, 0 and 0.2 the experts are ranked by 2.332555, 1 and 2.2.
#[test]
fn a_choice_worked_out_by_hand() {
    let bias = [1.5, 0.0, 0.2];
    let (op, _) = Op::from_attributes("coral/routed-choice", &[3, 2]).expect("the words");
    let best = node(&op, &[one_tensor(&LOGITS), one_tensor(&bias)]).expect("a choice");
    assert_eq!(best.values, [0.0, 2.0]);
    // In any order.
    assert!(choose(bias, &[0.0, 2.0]).is_ok() && choose(bias, &[2.0, 0.0]).is_ok());
    for ids in [[2.0, 1.0], [0.0, 1.0], [0.0, 0.0], [0.0, 3.0], [-1.0, 0.0]] {
        assert!(choose(bias, &ids).is_err(), "{ids:?}");
    }
    // Two that differ by less than twice 2^-12 may stand for each other, and by a little more they
    // may not.
    for (off, taken) in [(0.000_4, true), (0.000_6, false)] {
        let bias = [1.5, 1.2 - off, 0.2];
        assert_eq!(choose(bias, &[0.0, 1.0]).is_ok(), taken, "{off}");
    }
}

/// The scores 2 and 1 of the third and the second expert, times one and a half: 1 and a half.
#[test]
fn weights_worked_out_by_hand() {
    let (op, _) = Op::from_attributes("coral/routed-weights", &[3, 2, 3, 2, 1]).expect("the words");
    let of = |logits: &[f64], ids: &[f64]| node(&op, &[one_tensor(logits), one_tensor(ids)]);
    let right = of(&LOGITS, &[2.0, 1.0]).expect("weights");
    for (got, want) in right.values.iter().zip([1.0, 0.5]) {
        assert!((got - want).abs() < 1e-12, "{right:?}");
    }
    // A score off by 2^-12 of 3 changes a weight by some 2^-12.
    assert!(
        right.also.iter().all(|x| (0.0001..0.0004).contains(x)),
        "{right:?}"
    );
    assert!(of(&LOGITS, &[2.0, 3.0]).is_err());

    // Where every score is under 2^-12 a kernel of 32 bits gives 0 for each, or any share: then the
    // rule takes all from 0 to the factor, and beside one large score it is as near as ever.
    let faint = [-18.0, -20.0, 3.0];
    let of_faint = of(&faint, &[0.0, 1.0]).expect("weights");
    for (x, also) in of_faint.values.iter().zip(&of_faint.also) {
        assert!((0.0..=1.5).contains(x) && x - also <= 0.0, "{of_faint:?}");
    }
    let beside = of(&faint, &[2.0, 1.0]).expect("weights");
    assert!(beside.also.iter().all(|x| *x < 0.001), "{beside:?}");
}

/// With the limit 10: a gate and a value over it count as 10, a value under -10 as -10, and a gate
/// far below 0 as itself.
#[test]
fn a_cut_gate_worked_out_by_hand() {
    let (op, _) = Op::from_attributes("coral/cut-gated-silu", &[4, 10, 1, 0]).expect("the words");
    let (gate, up) = ([12.0, 10.0, -14.0, 0.0], [20.0, -30.0, 5.0, 7.0]);
    let got = node(&op, &[one_tensor(&gate), one_tensor(&up)])
        .expect("a value")
        .values;
    // silu(10) is 9.999546 and silu(-14) is -1.164140e-5.
    for (got, want) in got.iter().zip([99.995_46, -99.995_46, -5.820_70e-5, 0.0]) {
        assert!((got - want).abs() <= 1e-5 * want.abs(), "{got} for {want}");
    }
    for id in ["coral/routed-choice", "coral/routed-weights"] {
        assert!(Op::from_attributes(
            id,
            &[2, 3, 1, 1, 1][..if id.ends_with("choice") { 2 } else { 5 }]
        )
        .is_err());
    }
}
