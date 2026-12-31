//! **One scale for a whole row in the place of one for each group of it**, at each rounding of
//! FP8's experts' unit. A code has an exponent of its own, so the wrong scale costs a group digits
//! only where it is thousands of times smaller than another one, and there it adds nothing to a
//! result that reads both. Over weights that read the small group alone the mistake shows, by the
//! whole result.
//!
//! In the unit's own rows the mistake at the inner numbers moves a result by no more than a right
//! kernel may: no row there can show it.
use super::fp8_tests::{body, Held, SIZES};
use super::*;
use crate::fused::{kernel, Hidden};
use crate::inputs::shown::{read_from, ItemPorts};
use crate::mistakes::fp8::GROUP;
use crate::mistakes::{Mistake, LISTS};
use crate::oracle::OpNode;
use crate::unit::{judge, UnitInputs, UnitItem, UnitOutput};

fn whole_row() -> &'static Mistake {
    let list = LISTS
        .iter()
        .find(|(id, _)| *id == "coral/quant-fp8-e4m3")
        .expect("a list")
        .1;
    list.iter()
        .find(|m| m.name == "scale-of-the-whole-row")
        .expect("the mistake")
}

/// By row how far the result is off, as a share of what is allowed, and whether it is refused: of a
/// kernel with one scale at rounding `at`, or of a right one.
fn shares(
    own: &[ItemPorts],
    weights: &[Option<Vec<f64>>],
    hidden: Hidden,
    at: Option<usize>,
) -> Vec<(f64, bool)> {
    let steps = body();
    let nodes: Vec<OpNode> = steps.iter().map(|s| s.node().expect("words")).collect();
    let outputs = [UnitOutput {
        of: OpArg::Body(steps.len() - 1),
        elem: Elem::Bf16,
    }];
    let wrong = at.map(|step| (step, whole_row()));
    let bytes =
        kernel(&steps, &outputs, &read_from(own, weights), hidden, wrong).expect("a kernel");
    let one = |(number, inputs): (usize, UnitInputs<'_>)| {
        let stored = bytes[number].0.iter().map(|b| &*b.0).collect();
        let answer = judge(
            &nodes,
            &outputs,
            &[UnitItem {
                number,
                inputs,
                stored,
            }],
        )
        .expect("judged")
        .remove(0);
        (answer.worst.map_or(0.0, |w| w.share), !answer.right())
    };
    read_from(own, weights)
        .into_iter()
        .enumerate()
        .map(one)
        .collect()
}

/// **Weights that read the small group alone**: `x` whose first group is `2^18` times larger than
/// the second and is read by no matrix, or inner numbers like that.
fn resting_on_a_small_group(inner: bool, shared: bool) -> (Vec<ItemPorts>, Vec<Option<Vec<f64>>>) {
    let far = 2f64.powi(18);
    let mut weights = Held::new().0;
    let (h, i) = (SIZES.hidden, SIZES.inner);
    let up = weights[3].as_mut().expect("gate and up");
    for (at, w) in up.iter_mut().enumerate() {
        let (row, column) = (at / h % (2 * i), at % h);
        if !inner {
            *w *= if column < GROUP { 0.0 } else { far };
        } else if (i..i + GROUP).contains(&row) {
            *w *= far;
        }
    }
    if inner {
        let down = weights[4].as_mut().expect("down");
        down.iter_mut()
            .enumerate()
            .filter(|(at, _)| at % i < GROUP)
            .for_each(|(_, w)| *w = 0.0);
    }
    // Over numbers of one size the gates come out as in the unit's own rows.
    let step = {
        let whole = Held(weights.clone());
        let of = Ports::of(&body()).expect("the unit");
        let one = of
            .expert(&whole, if shared { SIZES.experts } else { 0 })
            .expect("matrices");
        let sign = |c: usize| if c.is_multiple_of(3) { -1.0 } else { 1.0 };
        let small = |c: usize| if !inner && c >= GROUP { 1.0 / far } else { 1.0 };
        let x: Vec<f64> = (0..h)
            .map(|c| sign(c) * small(c) * (1.0 + (c % 7) as f64 / 8.0))
            .collect();
        let gates = times(&one.gate, &x);
        let much = GATES / (gates.iter().map(|g| g * g).sum::<f64>() / i as f64).sqrt();
        // A power of two keeps each number as it is.
        let much = 2f64.powi(much.log2().round() as i32);
        x.into_iter().map(|x| x * much).collect::<Vec<f64>>()
    };
    // The gate reads one number and shuts the shared expert, or opens it.
    let mut gate = vec![0.0; h];
    gate[0] = if shared { OPENED } else { SHUT } / step[0];
    let ids: Vec<f64> = (0..SIZES.chosen).map(|e| e as f64).collect();
    let mut routed = vec![0.0; SIZES.chosen];
    routed[0] = f64::from(u8::from(!shared));
    let row: ItemPorts = vec![
        Some(step.clone()),
        Some(ids),
        Some(routed),
        None,
        None,
        Some(gate),
        Some(step),
    ];
    (vec![row], weights)
}

#[test]
fn one_scale_for_a_whole_row_is_refused_where_the_result_rests_on_a_small_group() {
    // The roundings of the body: the row and the inner numbers of the routed experts, then those of
    // the shared one.
    for (at, inner, shared) in [
        (0, false, false),
        (7, true, false),
        (11, false, true),
        (18, true, true),
    ] {
        let (own, weights) = resting_on_a_small_group(inner, shared);
        for hidden in [Hidden::Kept, Hidden::Rounded] {
            let right = shares(&own, &weights, hidden, None);
            println!("FP8 scale: step {at}, small group alone, right {hidden:?}: {right:?}");
            assert!(!right[0].1, "step {at}: a right kernel, {hidden:?}");
        }
        let wrong = shares(&own, &weights, Hidden::Kept, Some(at));
        println!("FP8 scale: step {at}, small group alone, one scale for the row: {wrong:?}");
        assert!(wrong[0].1, "step {at}: {wrong:?}");
    }
}
