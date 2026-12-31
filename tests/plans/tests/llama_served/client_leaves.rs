//! The engine opens every real plan: each client leaf among a plan's entry facts holds one integer
//! word its codec decodes, and no entry fact stores to a copy of a client input. Over the tiny
//! paged plans, Llama 3.1 8B on one MI210 and on two, and the block diffusion plans. The record
//! check (`check_leaves`) reads only plans the opener accepts.
use crate::plans;
use coral_runtime_table_checks::staged_facts::opened::{open_plan, EntryKind};
use coral_plan_dataflow::kept_covers::paged_x;
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_graph_ir::list;
use coral_plan_ir::plugin::library::formats;
use coral_test_plans::tiny::paged::build_paged;
use vstd::prelude::Ghost;

/// Every number format a deployment below names.
type Codecs = list![Bf16, F32, I32, I64, U32];

/// The 8B deployment on one GPU or two.
fn llama_8b_deployment(two: bool) -> Result<DeploymentData, String> {
    Ok(plans(if two { 2 } else { 1 })?.deployment.clone())
}

/// The node a `Stores` fact names, for a refusal message.
fn node_of(a: &AssertData) -> String {
    match a {
        AssertData::Stores { target, .. } => {
            format!(
                " (Stores on node {} sub {})",
                target.node.base.0, target.node.sub
            )
        }
        _ => String::new(),
    }
}

/// Opens every plan of `d`; the number of client leaves among their entry facts.
fn open_all(d: &DeploymentData) -> Result<usize, String> {
    let fs = formats::<(), Codecs>(d).ok_or("a codec row with no format")?;
    let mut leaves = 0;
    for (p, plan) in d.plans.iter().enumerate() {
        let o =
            open_plan(&plan.entry, &d.reference_graph, &fs, Ghost::assume_new()).map_err(|x| {
                format!(
                    "plan {p}: entry fact {x} refused{}",
                    node_of(&plan.entry[x])
                )
            })?;
        leaves += (0..plan.entry.len())
            .filter(|&x| matches!(o.kind(x), EntryKind::ClientLeaf { .. }))
            .count();
    }
    Ok(leaves)
}

#[test]
fn the_tiny_paged_plans_open() -> Result<(), String> {
    let n = open_all(&build_paged()?.deployment)?;
    assert!(n > 0, "no client leaf among the entry facts");
    Ok(())
}

#[test]
fn every_one_gpu_plan_opens() -> Result<(), String> {
    let n = open_all(&llama_8b_deployment(false)?)?;
    assert!(n > 0, "no client leaf among the entry facts");
    Ok(())
}

#[test]
fn every_two_gpu_plan_opens() -> Result<(), String> {
    let n = open_all(&llama_8b_deployment(true)?)?;
    assert!(n > 0, "no client leaf among the entry facts");
    Ok(())
}

#[test]
fn the_block_plans_open() -> Result<(), String> {
    let b = coral_test_plans::block::plans(coral_test_plans::block::config(6))
        .map_err(|e| format!("{e:?}"))?;
    let n = open_all(&b.data)?;
    assert!(n > 0, "no client leaf among the entry facts");
    Ok(())
}

/// The opener judges: a client leaf's view with a second cell is refused.
#[test]
fn a_client_leaf_of_two_cells_is_refused() -> Result<(), String> {
    let mut d = build_paged()?.deployment;
    let fs = formats::<(), Codecs>(&d).ok_or("a codec row with no format")?;
    let (p, x) = d
        .plans
        .iter()
        .enumerate()
        .find_map(|(p, plan)| {
            let o = open_plan(&plan.entry, &d.reference_graph, &fs, Ghost::assume_new()).ok()?;
            (0..plan.entry.len())
                .find(|&x| matches!(o.kind(x), EntryKind::ClientLeaf { .. }))
                .map(|x| (p, x))
        })
        .ok_or("no client leaf")?;
    let AssertData::Stores { view, .. } = &mut d.plans[p].entry[x] else {
        return Err("not a Stores".into());
    };
    view.cells.push(view.cells[0].clone());
    assert_eq!(
        open_plan(
            &d.plans[p].entry,
            &d.reference_graph,
            &fs,
            Ghost::assume_new()
        )
        .err(),
        Some(x)
    );
    Ok(())
}

/// A client's word that a page table finds is no input of the record. At a place that another word
/// names it stays one, and the start then finds no writer for it.
#[test]
fn a_client_word_in_a_page_is_no_input_of_the_record() -> Result<(), String> {
    let mut d = build_paged()?.deployment;
    let fs = formats::<(), Codecs>(&d).ok_or("a codec row with no format")?;
    let (p, x, kept) = d
        .plans
        .iter()
        .enumerate()
        .find_map(|(p, plan)| {
            let o = open_plan(&plan.entry, &d.reference_graph, &fs, Ghost::assume_new()).ok()?;
            let is = |x: &usize| matches!(o.kind(*x), EntryKind::ClientLeaf { .. });
            let word = (0..plan.entry.len()).find(is)?;
            let kept = plan.entry.iter().find(|a| paged_x(a))?.clone();
            Some((p, word, kept))
        })
        .ok_or("no plan with a client leaf and a value in the pages")?;
    let opened = |d: &DeploymentData| {
        let o = open_plan(
            &d.plans[p].entry,
            &d.reference_graph,
            &fs,
            Ghost::assume_new(),
        );
        o.map(|o| matches!(o.kind(x), EntryKind::ClientLeaf { .. }))
    };
    let (AssertData::Stores { view: page, .. }, AssertData::Stores { view, .. }) =
        (&kept, &mut d.plans[p].entry[x])
    else {
        return Err("not a Stores".into());
    };
    // The word lies where the page's own value does.
    let was = view.cells[0].offset.clone();
    view.cells[0].offset = page.cells[0].offset.clone();
    assert_eq!(opened(&d), Ok(false));
    let AssertData::Stores { view, .. } = &mut d.plans[p].entry[x] else {
        return Err("not a Stores".into());
    };
    // Where its request's own row of a table says so, it lies in no page.
    let mut one = was;
    one.words = page.cells[0].offset.words.clone();
    one.words[0].1.index.terms.truncate(1);
    view.cells[0].offset = one;
    assert_eq!(opened(&d), Ok(true));
    Ok(())
}
