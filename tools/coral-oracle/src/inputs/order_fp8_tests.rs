//! **The load by expert over FP8's unit**: a kernel that orders the pairs of a row and an expert
//! and does one block wrong is refused by a judged row, though each inner row is rounded to codes
//! on its way. The unit is that of [`super::fp8_tests`].
//!
//! A block that does not run leaves its pairs out of the sum, as a weight of 0 does; one with
//! another expert's matrices gives what that expert would. So the wrong kernel is the unit over
//! other weights and other experts for just those pairs, judged against the right ones.
use super::fp8_tests::{body, Held, SIZES};
use super::*;
use crate::few::SomeExperts;
use crate::fused::{kernel, Hidden};
use crate::inputs::shown::{laid, read_from, ItemPorts};
use crate::inputs::unit::cases as of_unit;
use crate::inputs::Ports as Item;
use crate::oracle::OpNode;
use crate::unit::{judge, UnitInputs, UnitItem, UnitOutput};

/// The ports of the row, of the experts, of their weights, and of the shared gate's weight.
const ROW: usize = 0;
const IDS: usize = 1;
const WEIGHTS: usize = 2;
const GATE: usize = 5;

/// The sets behind the first one: its judged rows, and how many rows are load alone.
fn loads() -> Vec<(Vec<String>, Vec<ItemPorts>, Vec<Item>)> {
    let held = Held::new();
    let made = of_unit(&body(), &[1; 7], &held).expect("rows");
    assert_eq!(
        made.sets.len(),
        3 + 5 + 6 + 2,
        "the rows, crowd and spread, the loud ones, three sets of one number an expert, and two of one number under the least magnitude"
    );
    let mut out = vec![];
    for set in made.sets.into_iter().skip(1).take(2) {
        let (names, own) = laid(std::slice::from_ref(&set), &held.0);
        out.push((names, own, set.beside));
    }
    out
}

/// By judged row whether it is refused, where the kernel has `other` in the place of `own`.
fn refused(own: &[ItemPorts], other: &[ItemPorts], hidden: Hidden) -> Vec<bool> {
    let (steps, held) = (body(), Held::new());
    let nodes: Vec<OpNode> = steps.iter().map(|s| s.node().expect("words")).collect();
    let outputs = [UnitOutput {
        of: OpArg::Body(steps.len() - 1),
        elem: Elem::Bf16,
    }];
    let bytes =
        kernel(&steps, &outputs, &read_from(other, &held.0), hidden, None).expect("a kernel");
    let one = |(number, inputs): (usize, UnitInputs<'_>)| {
        let stored = bytes[number].0.iter().map(|b| &*b.0).collect();
        !judge(
            &nodes,
            &outputs,
            &[UnitItem {
                number,
                inputs,
                stored,
            }],
        )
        .expect("judged")[0]
            .right()
    };
    read_from(own, &held.0)
        .into_iter()
        .enumerate()
        .map(one)
        .collect()
}

/// `rows` with `change` in the first pairs, `lanes` at the most, that name expert `e`: the place of
/// the pair, the experts and the weights.
fn with(
    rows: &[ItemPorts],
    e: usize,
    lanes: usize,
    change: fn(usize, &mut [f64], &mut [f64]),
) -> Vec<ItemPorts> {
    let (mut out, mut left) = (rows.to_vec(), lanes);
    for row in &mut out {
        let mut ids = row[IDS].take().expect("experts");
        let weights = row[WEIGHTS].as_mut().expect("weights");
        if let Some(j) = ids
            .iter()
            .position(|id| *id == e as f64)
            .filter(|_| left > 0)
        {
            change(j, &mut ids, weights);
            left -= 1;
        }
        row[IDS] = Some(ids);
    }
    assert!(left < lanes, "no judged row takes expert {e}");
    out
}

#[test]
fn a_wrong_block_of_any_expert_is_refused_over_codes_too() {
    for (names, own, beside) in loads() {
        println!(
            "FP8 order, {}: {} judged rows, {} beside",
            names[0],
            own.len(),
            beside.len()
        );
        for hidden in [Hidden::Kept, Hidden::Rounded] {
            assert!(
                refused(&own, &own, hidden).iter().all(|r| !r),
                "a right kernel, {hidden:?}"
            );
        }
        let mut taken: Vec<usize> = own
            .iter()
            .flat_map(|r| r[IDS].clone().expect("experts"))
            .map(|e| e as usize)
            .collect();
        taken.sort_unstable();
        taken.dedup();
        for e in taken {
            for lanes in [1, 4] {
                let left_out = with(&own, e, lanes, |j, _, weights| weights[j] = 0.0);
                let next = with(&own, e, lanes, |j, ids, _| {
                    ids[j] = (ids[j] + 1.0) % SIZES.experts as f64
                });
                for (what, other) in [
                    ("left out", left_out),
                    ("with the next expert's matrices", next),
                ] {
                    let by = refused(&own, &other, Hidden::Rounded)
                        .iter()
                        .filter(|r| **r)
                        .count();
                    println!(
                        "FP8 order, {}: {lanes} pairs of expert {e} {what}: {by} rows",
                        names[0]
                    );
                    assert!(by > 0, "{lanes} pairs of expert {e} {what}");
                }
            }
        }
    }
}

/// Every row has the shared expert, whose blocks come behind all others. Its pair left out is the
/// unit with the gate shut for that row alone: over a gate's weight along the row, which gives
/// [`SHUT`].
#[test]
fn a_block_of_the_shared_expert_that_does_not_run_is_refused_over_codes_too() {
    for (names, own, _) in loads() {
        for lanes in [1, 4] {
            let mut other = own.clone();
            for row in other.iter_mut().rev().take(lanes) {
                let x = row[ROW].clone().expect("the row");
                let much = SHUT / x.iter().map(|x| x * x).sum::<f64>();
                row[GATE] = Some(x.iter().map(|x| x * much).collect());
            }
            let by = refused(&own, &other, Hidden::Rounded);
            println!(
                "FP8 order, {}: the shared expert left out of the last {lanes} rows: {by:?}",
                names[0]
            );
            assert!(
                by.iter().rev().take(lanes).all(|r| *r),
                "{}: {lanes} rows",
                names[0]
            );
        }
    }
}

/// **The unit over the experts that its rows take** is judged as the whole one, right and with a
/// pair left out.
#[test]
fn the_smaller_unit_over_codes_is_told_the_same() {
    let (steps, held) = (body(), Held::new());
    let (_, own, _) = loads().remove(0);
    // The rows of `crowd` take four of the five experts. Two rows of theirs take three.
    let own = &own[1..3];
    let ids = |row: &ItemPorts| row[IDS].clone().expect("experts");
    let taken: Vec<usize> = own.iter().flat_map(ids).map(|e| e as usize).collect();
    let few = SomeExperts::of(&steps, held.0.len(), &taken)
        .expect("experts")
        .expect("fewer");
    println!(
        "FP8 order: {:?} of {} experts stay",
        few.kept(),
        SIZES.experts
    );
    assert!(few.kept().len() < SIZES.experts);
    let cut = |(p, x): (usize, &Option<Vec<f64>>)| match (x, few.numbers(p)) {
        (Some(x), Some(all)) => Some(all.iter().flat_map(|r| x[r.clone()].to_vec()).collect()),
        _ => x.clone(),
    };
    let weights: Vec<Option<Vec<f64>>> = held.0.iter().enumerate().map(cut).chain([None]).collect();
    let less = |row: &ItemPorts| -> ItemPorts {
        row.iter()
            .cloned()
            .chain([Some(few.picks(&ids(row)).expect("picks that stay"))])
            .collect()
    };
    let said = |steps: &[UnitStep],
                rows: &[ItemPorts],
                other: &[ItemPorts],
                weights: &[Option<Vec<f64>>]| {
        let nodes: Vec<OpNode> = steps.iter().map(|s| s.node().expect("words")).collect();
        let outputs = [UnitOutput {
            of: OpArg::Body(steps.len() - 1),
            elem: Elem::Bf16,
        }];
        let bytes = kernel(
            steps,
            &outputs,
            &read_from(other, weights),
            Hidden::Rounded,
            None,
        )
        .expect("a kernel");
        let one = |(number, inputs): (usize, UnitInputs<'_>)| {
            let stored = bytes[number].0.iter().map(|b| &*b.0).collect();
            judge(
                &nodes,
                &outputs,
                &[UnitItem {
                    number,
                    inputs,
                    stored,
                }],
            )
            .expect("judged")
        };
        let answers: Vec<_> = read_from(rows, weights)
            .into_iter()
            .enumerate()
            .map(one)
            .collect();
        (bytes, answers)
    };
    let small: Vec<ItemPorts> = own.iter().map(less).collect();
    assert_eq!(
        said(&steps, own, own, &held.0),
        said(few.steps(), &small, &small, &weights)
    );
    let wrong = with(own, taken[0], 1, |j, _, weights| weights[j] = 0.0);
    let less_wrong: Vec<ItemPorts> = wrong.iter().map(less).collect();
    let [whole, small] = [
        said(&steps, own, &wrong, &held.0),
        said(few.steps(), &small, &less_wrong, &weights),
    ];
    assert!(whole.1.iter().any(|a| !a[0].right()) && whole == small);
}
