//! Planted: a class or an entry that the catalog lacks, a launch that does not wait, a fact that a
//! contract leaves out. Each is refused by its own cause.
use super::{computes, plan_of, plans, refusal_of, CLASSES, PROMPT};
use coral_llama31_h100::H100;
use coral_planner_lm::plan::PARAMS;
use coral_plan_ir::data::{AssertData, DeploymentData, LinearData, VarData};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_test_plans::h100::{plans_of, PAGES};
use coral_test_plans::llama::EIGHT_B;
use coral_plan_schema::token_step::ops::ATTENTION;
use std::collections::BTreeSet;

/// The contracts by which plan `q` of `d` computes attention, one a layer, in the order of its
/// units. The second launch reads the schedule that the first writes. With one row a request the
/// second leaves parts, and a third joins them.
fn attentions(d: &DeploymentData, q: usize) -> Vec<usize> {
    let of = d.plans[q].units.iter().map(|u| u.contract.0 as usize);
    let all: Vec<usize> = of
        .filter(|c| computes(d, &d.contracts[*c], ATTENTION))
        .collect();
    assert_eq!(all.len(), 32, "plan {q}");
    let launches = if q == plan_of(plans().expect("the plans"), PROMPT).expect("a plan") {
        2
    } else {
        3
    };
    assert!(
        all.iter().all(|c| d.contracts[*c].events.len() == launches),
        "plan {q}: {all:?}"
    );
    all
}

/// A list with a class that no entry has a place for: refused at that class and at the plan's first
/// operation, with its sizes.
#[test]
fn a_class_without_an_entry_is_refused() {
    let mut c = (H100.catalog)();
    let list = &mut c
        .batch_buckets
        .iter_mut()
        .find(|l| l.devices == 1)
        .expect("the classes of one GPU")
        .buckets;
    let at = list
        .iter()
        .position(|x| *x == PROMPT)
        .expect("the larger class");
    list[at] = BatchBucketWire {
        requests: 32,
        tokens: 500,
    };
    let why = plans_of(EIGHT_B, &c, PAGES).err().expect("refused");
    println!("{why}");
    for part in [
        format!("Select {{ class: {at}, at: 0,").as_str(),
        "Uncovered(",
        "op: \"coral/lookup\",",
        "tokens: 500",
    ] {
        assert!(why.contains(part), "no {part}: {why}");
    }
}

/// Without any one of its entries a plan is not built, and the refusal names the operation that
/// nothing covers. The add is covered by one more, the all-reduce of a plan on two GPUs: that is
/// refused at the same place, since the add reads two different values.
#[test]
fn an_entry_left_out_is_refused_by_what_it_covers() -> Result<(), String> {
    let used: BTreeSet<&String> = plans()?.plans.iter().flat_map(|p| &p.kernels).collect();
    for id in &used {
        let mut c = (H100.catalog)();
        let gone = c
            .entries
            .iter()
            .position(|e| e.id == **id)
            .ok_or("an entry that is not in the catalog")?;
        let op = c.entries.remove(gone).covers.ops[0].op.clone();
        let why = plans_of(EIGHT_B, &c, PAGES)
            .err()
            .ok_or_else(|| format!("built without {id}"))?;
        let nothing = why.contains("Uncovered(") && why.contains(&format!("op: {op:?},"));
        let of_two_gpus = "NotBuilt(\"coral.h100/nccl_all_reduce_sum_h4096_bf16\", \"the combine does not join the parts of its node\")";
        assert!(
            if op == "coral/add" {
                why.contains(of_two_gpus)
            } else {
                nothing
            },
            "{id}: {why}"
        );
    }
    assert_eq!(used.len(), 20);
    Ok(())
}

/// A launch of the first layer's attention without its wait for the one before it, in one plan at a
/// time: the attention that reads the schedule, and the join that reads the parts.
#[test]
fn a_launch_of_the_attention_that_does_not_wait_is_refused() -> Result<(), String> {
    let cause = "two events of one kernel touch one tile, one of them writing it, and neither lists the other";
    let p = plans()?;
    for class in CLASSES {
        let q = plan_of(p, class)?;
        let c = attentions(&p.deployment, q)[0];
        for launch in 1..p.deployment.contracts[c].events.len() {
            let mut d = p.deployment.clone();
            let before = launch as u64 - 1;
            assert!(
                d.contracts[c].events[launch].preds.contains(&before),
                "{class:?}, launch {launch}"
            );
            d.contracts[c].events[launch].preds.retain(|p| *p != before);
            let why = refusal_of(EIGHT_B, &d)?;
            println!("{class:?}, launch {launch}: {why:?}");
            let Some(Refusal::Failed {
                rule: Rule::Conflicts,
                cause: said,
                site,
                ..
            }) = why
            else {
                return Err(format!("{class:?}, launch {launch}: {why:?}"));
            };
            assert_eq!((said, site.plan), (cause, Some(q as u64)));
        }
    }
    Ok(())
}

/// The first launch of attention is not given the page table, and its contract must state the range
/// of the table's entries all the same: the K and V ports find their pages there. The contract as
/// it stands has it, an entry at least 0 and below the pages; a plan whose contract leaves it out
/// is refused, for its cells may lie anywhere.
#[test]
fn the_page_tables_range_stands_at_the_first_launch() -> Result<(), String> {
    let slots_at = PARAMS
        .iter()
        .position(|role| *role == "slots")
        .ok_or("no slots")? as u64;
    let slots = |l: &LinearData| {
        l.terms
            .iter()
            .any(|(_, v)| matches!(v, VarData::Param(p) if p.0 == slots_at))
    };
    let range = |f: &AssertData| matches!(f, AssertData::AllHold { bounds, .. } if bounds.iter().any(slots));
    let p = plans()?;
    for class in CLASSES {
        let q = plan_of(p, class)?;
        let all = attentions(&p.deployment, q);
        for c in &all {
            let facts = &p.deployment.contracts[*c].events[0].int_pre;
            assert_eq!(
                facts.iter().filter(|f| range(f)).count(),
                2,
                "{class:?}, contract {c}: at least 0, and below the pages"
            );
        }
        let mut d = p.deployment.clone();
        d.contracts[all[0]].events[0].int_pre.retain(|f| !range(f));
        let why = refusal_of(EIGHT_B, &d)?;
        println!("{class:?}: without the table's range: {why:?}");
        assert!(
            matches!(&why, Some(Refusal::Failed { site, .. }) if site.plan == Some(q as u64)),
            "{class:?}: {why:?}"
        );
    }
    Ok(())
}
