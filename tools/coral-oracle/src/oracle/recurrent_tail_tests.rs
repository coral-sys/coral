//! What the judge takes of a convolution far below zero, where the kernels store 0.
use crate::judge::stored::Elem;
use crate::oracle::{evaluate, judge_node_by, Op, OpArg, OpNode};

/// **Where the kernels' `f32` exponential overflows, a stored 0 is taken, and nothing else that is
/// wrong by more than `2^-121`**: one plain product a channel, so that no moved input hides the
/// clause. Just above the floor a number is refused. At -80 the exponential is still a number and
/// the result, about -1.4e-33, is far above the floor: a 0 is refused there.
#[test]
fn a_convolution_may_give_zero_only_where_its_result_is_below_the_floor() {
    let words = Op::from_attributes("coral/conv-step", &[1, 1, 0])
        .expect("right words")
        .0;
    let body = [OpNode::of(words, (0..3).map(OpArg::Input).collect())];
    let op = &body[0].op;
    let rel = crate::judge::ops::entry(op.id())
        .expect("in the table")
        .rule
        .at(Elem::Bf16)
        .expect("a rule");
    let passes = |sum: f64, got: f64| {
        let v = evaluate(&body, &[&[&[1.0]], &[&[sum]], &[&[0.0, 1.0]]]).expect("evaluates");
        judge_node_by(
            rel,
            op,
            Elem::Bf16,
            &Elem::Bf16.encode(got),
            &v[0],
            &[],
            None,
        )
        .admissible
    };
    let kernel = |y: f32| f64::from(y / (1.0 + (-y).exp()));
    let floor = 2f64.powi(-121);
    for sum in [-90.0, -95.0, -103.0] {
        assert_eq!(kernel(sum as f32), 0.0, "{sum}: the exponential overflows");
        assert!(passes(sum, 0.0), "{sum}: a 0");
        for wrong in [1e-30, 2.0 * floor, -2.0 * floor] {
            assert!(!passes(sum, wrong), "{sum}: {wrong}");
        }
    }
    assert!(
        passes(-103.0, -floor) && !passes(-103.0, -1.01 * floor),
        "at the floor, and just above it"
    );
    assert!(
        passes(-80.0, kernel(-80.0)) && !passes(-80.0, 0.0),
        "at -80 the result counts"
    );
}
