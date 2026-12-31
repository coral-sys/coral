//! Llama 3.1 8B's load plan on two MI210s states only whole weights at its entry: a weight part (a
//! slice node, sub `1 + slice row`) is computed, so it cannot be in memory when the first record
//! starts. Each part is cut from the whole weight's host buffer by a host slice unit, whose launch
//! names the slice, and the upload copies the staging slot. The verified startup checks every entry
//! fact of a load plan (`entry_checked` in the engine's loader). This test asks the same of the
//! real plan, with the per-part form as its control.
use crate::plans;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{ArgData, AssertData, DeploymentData, VarData};
use coral_plan_schema::config::reference_of;
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_graph_ir::list;
use coral_plan_ir::plugin::library::formats;
use coral_plan_verifier::formats::check_formats;
use coral_test_plans::config;
use std::collections::BTreeSet;

/// The published settings of Llama 3.1 8B that Coral reads (`std/models/configs/README.md`).
const LLAMA31_8B_CONFIG: &str =
    include_str!("../../../../std/models/configs/llama31_8b.config.json");

/// The host slice kernel's code digest in these plans.
const SLICE_DIGEST: [u8; 32] = [6; 32];

/// The deployment on one device or, with `two`, on two; its load plan's index; and the nodes of the
/// model's weights.
fn load_of(two: bool) -> Result<(DeploymentData, usize, Vec<u64>), String> {
    let r =
        reference_of(&Llama31, &mut config(LLAMA31_8B_CONFIG)?).map_err(|e| format!("{e:?}"))?;
    let leaves: Vec<u64> = r.data.weights.iter().map(|w| w.node.0).collect();
    let p = plans(if two { 2 } else { 1 })?;
    let q = p
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .ok_or("a load plan")?;
    Ok((p.deployment.clone(), q, leaves))
}

/// **The refusal**: every Stores fact of plan `q`'s entry that names something other than a whole
/// weight leaf (a node of `leaves` at sub 0), by name.
fn entry_parts(d: &DeploymentData, q: usize, leaves: &[u64]) -> Vec<String> {
    let mut found = vec![];
    for (i, fact) in d.plans[q].entry.iter().enumerate() {
        let AssertData::Stores { target, .. } = fact else {
            continue;
        };
        let (base, sub) = (target.node.base.0, target.node.sub);
        if sub != 0 || !leaves.contains(&base) {
            found.push(format!(
                "entry fact {i} names node {base} sub {sub}, not a whole weight"
            ));
        }
    }
    found
}

/// Every entry fact of plan `q` that does not read its weight as the file stores it:
/// one item of one member, one cell, element `e` at `width * e` from byte 0, the target's element
/// coordinate 2 and its key (-1, 0).
fn not_plain(d: &DeploymentData, q: usize) -> Vec<usize> {
    let mut found = vec![];
    for (i, fact) in d.plans[q].entry.iter().enumerate() {
        let AssertData::Stores { view, target } = fact else {
            continue;
        };
        let plain = |c: &coral_plan_ir::data::CellData| {
            let live: Vec<_> = c
                .offset
                .linear
                .terms
                .iter()
                .filter(|(k, _)| *k != 0)
                .collect();
            c.offset.words.is_empty()
                && c.offset.linear.constant == 0
                && matches!(live[..], [(w, VarData::Dim(2))] if *w == c.width as i64)
        };
        let ok = view.rank == 3
            && view.guards.is_empty()
            && view.bounds.iter().all(|b| b.terms.is_empty())
            && view.bounds[0].constant == 1
            && view.bounds[1].constant == 1
            && matches!(&view.cells[..], [c] if plain(c))
            && matches!(&target.element.linear.terms[..], [(1, VarData::Dim(2))])
            && target.element.linear.constant == 0
            && target.group.linear.constant == -1
            && target.index.linear.constant == 0;
        if !ok {
            found.push(i);
        }
    }
    found
}

#[test]
fn the_two_gpu_load_plan_states_only_whole_weights() -> Result<(), String> {
    let (d, q, leaves) = load_of(true)?;
    let bad = entry_parts(&d, q, &leaves);
    assert!(
        bad.is_empty(),
        "{} entry facts name a part, first: {:?}",
        bad.len(),
        bad.first()
    );
    let odd = not_plain(&d, q);
    assert!(
        odd.is_empty(),
        "{} entry facts are not plain arrays, first: {:?}",
        odd.len(),
        odd.first()
    );
    // Its exit still hands every serving plan the parts it reads, so parts are
    // there: each made by one host slice unit. The seven products of a layer read their parts in
    // two orders, some plans the file's and some by input; both stand on the card, and the second
    // is stored there from the first.
    let of_part = |f: &AssertData| match f {
        AssertData::Stores { target, .. } if target.node.sub > 0 => {
            Some((target.node.base.0, target.node.sub))
        }
        _ => None,
    };
    let stand: Vec<_> = d.plans[q].exit.iter().filter_map(of_part).collect();
    let parts = stand.iter().collect::<BTreeSet<_>>().len();
    assert!(parts > 0, "two devices read weight parts");
    assert_eq!(
        stand.len() - parts,
        7 * 32 * 2,
        "the parts that stand twice"
    );
    let mut slices = 0;
    for unit in &d.plans[q].units {
        let c = &d.contracts[unit.contract.0 as usize];
        let l = &c.events[0].launches[0];
        if l.digest != SLICE_DIGEST.to_vec() {
            continue;
        }
        slices += 1;
        // The launch names the slice: two pointers, then the op row's four words and the element
        // width.
        let words: Vec<i64> = l.args[2..]
            .iter()
            .filter_map(|a| match a {
                ArgData::Scalar { value, width: 8 } => Some(value.linear.constant),
                _ => None,
            })
            .collect();
        let op = &d.policy.ops[c.body[0].op as usize];
        assert_eq!(op.id, "coral/slice");
        assert_eq!(words.len(), 5);
        assert_eq!(
            words[..4].iter().map(|w| *w as u64).collect::<Vec<_>>(),
            op.attributes
        );
        assert_eq!(unit.binding.outputs[0].node.sub, 1 + c.body[0].op);
        assert_eq!(unit.binding.inputs[0].node.sub, 0);
    }
    assert_eq!(slices, parts, "one host slice unit a part");
    Ok(())
}

#[test]
fn the_one_gpu_load_plan_states_only_whole_weights_too() -> Result<(), String> {
    let (d, q, leaves) = load_of(false)?;
    assert!(entry_parts(&d, q, &leaves).is_empty() && not_plain(&d, q).is_empty());
    let slices = d.plans[q].units.iter().filter(|u| {
        d.contracts[u.contract.0 as usize].events[0].launches[0].digest == SLICE_DIGEST.to_vec()
    });
    assert_eq!(slices.count(), 0, "one device cuts nothing");
    Ok(())
}

/// The control: each part stated at the entry, as if it were in memory from the start, is
/// refused by name.
#[test]
fn a_part_stated_at_the_entry_is_refused() -> Result<(), String> {
    let (mut d, q, leaves) = load_of(true)?;
    let AssertData::Stores { target, .. } = &mut d.plans[q].entry[0] else {
        return Err("a weight fact".into());
    };
    target.node.sub = 1;
    let bad = entry_parts(&d, q, &leaves);
    assert_eq!(bad.len(), 1);
    assert!(
        bad[0].starts_with("entry fact 0 names node")
            && bad[0].ends_with("sub 1, not a whole weight")
    );
    Ok(())
}

/// The control of `not_plain`: an entry fact whose view reads its weight from byte 4 of its image
/// is refused.
#[test]
fn an_entry_fact_that_is_no_plain_array_is_refused() -> Result<(), String> {
    let (mut d, q, _) = load_of(true)?;
    assert!(not_plain(&d, q).is_empty());
    let AssertData::Stores { view, .. } = &mut d.plans[q].entry[0] else {
        return Err("a weight fact".into());
    };
    view.cells[0].offset.linear.constant += 4;
    assert_eq!(not_plain(&d, q), vec![0]);
    Ok(())
}

/// Every port and output of the two-GPU load plan's contracts has the cells its codec decodes, the
/// host slice units' included.
#[test]
fn the_two_gpu_load_plan_passes_formats() -> Result<(), String> {
    let (d, _, _) = load_of(true)?;
    let formats = formats::<(), list![Bf16, F32, I32, I64, U32]>(&d)
        .ok_or("every codec row has its format")?;
    let mut steps = 0;
    check_formats(&d, &formats, &mut steps).map_err(|e| format!("{e:?}"))?;
    Ok(())
}
