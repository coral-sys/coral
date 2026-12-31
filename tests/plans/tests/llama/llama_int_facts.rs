//! Llama 3.1 8B's integer facts across records. Every integer entry fact of any plan (one that is
//! not a stored value) is at the exit of every plan, the load plan included, word for word, buffer
//! and parameter ids included, and every plan gives those buffers the same rank, home and size: so
//! whatever plan ran last, the next record finds each fact it starts from, as the core's `carried`
//! compares it. Each such fact reads a word and names no parameter that can differ between two
//! records (only the page count, fixed for the deployment), so its arguments agree too: the plan
//! verifier's `check_entry_params_fixed` passes, and the test prints the parameters the facts name.
use crate::plans;
use coral_planner_lm::plan::visit::assert_key;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, LinearData, VarData};
use coral_plan_ir::ids::ParamIx;
use coral_plan_analysis::int_params::{check_entry_params_fixed, CAUSE_PARAM_NOT_FIXED};
use coral_plan_ir::refusal::Refusal;
use coral_test_plans::read::ReadPlan;
use coral_test_plans::plain::Plain;
use std::collections::{BTreeMap, BTreeSet};

/// The 8B deployment on one GPU (`two` false) or two, and each plan's homes and role.
fn built(two: bool) -> Result<(DeploymentData, &'static [ReadPlan]), String> {
    let p = plans(if two { 2 } else { 1 })?;
    Ok((p.deployment.clone(), &p.plans))
}

/// The words of every term of `a`.
fn terms(a: &mut AssertData) -> Vec<&mut AffineData> {
    match a {
        AssertData::AllHold {
            guards,
            conclusion: t,
            ..
        }
        | AssertData::Distinct {
            guards, value: t, ..
        } => guards.iter_mut().chain(std::iter::once(t)).collect(),
        AssertData::Apart { left, right } => left
            .guards
            .iter_mut()
            .chain(std::iter::once(&mut left.value))
            .chain(right.guards.iter_mut())
            .chain(std::iter::once(&mut right.value))
            .collect(),
        AssertData::Stores { .. } => vec![],
    }
}

/// The buffers the words of `a` read.
fn buffers(a: &AssertData) -> Vec<u64> {
    let mut a = a.clone();
    terms(&mut a)
        .iter()
        .flat_map(|t| t.words.iter().map(|(_, w)| w.buffer.0))
        .collect()
}

/// Each integer entry fact of any plan that some plan's exit lacks, compared exactly, buffer and
/// parameter ids included (the core's `carried` asks the same assertion); and each buffer such a
/// fact reads that some plan numbers for another rank, home or size.
fn not_carried(d: &DeploymentData, outs: &[ReadPlan]) -> Vec<String> {
    let int = |a: &&AssertData| !matches!(a, AssertData::Stores { .. });
    let entries: BTreeMap<String, &AssertData> = d
        .plans
        .iter()
        .flat_map(|p| p.entry.iter().filter(int))
        .map(|a| (assert_key(&a.plain()), a))
        .collect();
    let mut missing = vec![];
    for (q, plan) in d.plans.iter().enumerate() {
        let exit: BTreeSet<String> = plan
            .exit
            .iter()
            .filter(int)
            .map(|a| assert_key(&a.plain()))
            .collect();
        for f in entries.keys().filter(|f| !exit.contains(*f)) {
            missing.push(format!("plan {q} ({:?}) lacks {f}", outs[q].role));
        }
    }
    // The same id is the same memory: every plan gives each buffer an entry fact reads the same
    // rank, home and tile count.
    let read: BTreeSet<u64> = entries.values().flat_map(|a| buffers(a)).collect();
    for b in read {
        let at: BTreeSet<String> = d
            .plans
            .iter()
            .zip(outs)
            .map(|(p, o)| {
                let home = o
                    .homes
                    .iter()
                    .find(|(_, _, x)| x.0 == b)
                    .map(|(r, h, _)| format!("{r} {h:?}"));
                let tiles = p.frame.buffers.get(b as usize).map(|x| x.count);
                format!("{home:?} {tiles:?} tiles")
            })
            .collect();
        if at.len() > 1 {
            missing.push(format!(
                "buffer {b} is {} different buffers: {at:?}",
                at.len()
            ));
        }
    }
    missing
}

/// The parameters a linear term names, its stride terms' included.
fn linear_params(l: &LinearData, out: &mut Vec<u64>) {
    out.extend(l.terms.iter().filter_map(|(_, v)| {
        if let VarData::Param(p) = v {
            Some(p.0)
        } else {
            None
        }
    }));
    out.extend(l.stride_terms.iter().map(|(_, p)| *p));
}

/// The parameters an integer fact names, in its bounds, guards, conclusion and word indices.
fn fact_params(a: &AssertData) -> Vec<u64> {
    let mut out = vec![];
    let affine = |x: &AffineData, out: &mut Vec<u64>| {
        linear_params(&x.linear, out);
        for (_, w) in &x.words {
            linear_params(&w.index, out);
        }
    };
    match a {
        AssertData::AllHold {
            bounds,
            guards,
            conclusion: t,
            ..
        }
        | AssertData::Distinct {
            bounds,
            guards,
            value: t,
            ..
        } => {
            bounds.iter().for_each(|l| linear_params(l, &mut out));
            guards
                .iter()
                .chain(std::iter::once(t))
                .for_each(|x| affine(x, &mut out));
        }
        AssertData::Apart { left, right } => {
            for f in [left, right] {
                f.bounds.iter().for_each(|l| linear_params(l, &mut out));
                f.guards
                    .iter()
                    .chain(std::iter::once(&f.value))
                    .for_each(|x| affine(x, &mut out));
            }
        }
        AssertData::Stores { .. } => {}
    }
    out
}

/// Each integer entry fact that reads no word: a condition on the arguments alone, which a later
/// record carries only with equal arguments for every parameter it names.
fn facts_without_index_words(d: &DeploymentData) -> Vec<String> {
    let mut found = vec![];
    for (q, plan) in d.plans.iter().enumerate() {
        for a in plan
            .entry
            .iter()
            .filter(|a| !matches!(a, AssertData::Stores { .. }))
        {
            if buffers(a).is_empty() {
                found.push(format!(
                    "plan {q}: reads no word: {}",
                    assert_key(&a.plain())
                ));
            }
        }
    }
    found
}

/// Every parameter an integer entry fact of any plan names, with its range in each plan.
fn named_params(d: &DeploymentData) -> BTreeMap<u64, BTreeSet<Option<(i64, i64)>>> {
    let mut named = BTreeMap::new();
    for plan in &d.plans {
        for a in plan
            .entry
            .iter()
            .filter(|a| !matches!(a, AssertData::Stores { .. }))
        {
            for p in fact_params(a) {
                let ranges = d
                    .plans
                    .iter()
                    .map(|q| q.frame.params.get(p as usize).copied())
                    .collect();
                named.insert(p, ranges);
            }
        }
    }
    named
}

fn carried(two: bool) -> Result<(), String> {
    let (d, outs) = built(two)?;
    let entries = d.plans.iter().map(|p| {
        p.entry
            .iter()
            .filter(|a| !matches!(a, AssertData::Stores { .. }))
            .count()
    });
    assert!(entries.sum::<usize>() > 0, "no integer entry fact to check");
    let no_word = facts_without_index_words(&d);
    assert!(
        no_word.is_empty(),
        "{} entry facts read no word; first: {:?}",
        no_word.len(),
        no_word.first()
    );
    assert_eq!(check_entry_params_fixed(&d, &mut 0), Ok(()));
    let gpus = if two { "two GPUs" } else { "one GPU" };
    println!(
        "{gpus}, {} plans: parameters named by integer entry facts, with their ranges: {:?}",
        d.plans.len(),
        named_params(&d)
    );
    let missing = not_carried(&d, outs);
    let lacking: BTreeSet<&str> = missing
        .iter()
        .filter_map(|m| m.split_once(" lacks ").map(|x| x.0))
        .collect();
    assert!(
        missing.is_empty(),
        "{} facts not carried exactly, in {} plans of {}; first: {:?}",
        missing.len(),
        lacking.len(),
        d.plans.len(),
        missing.first()
    );
    Ok(())
}

#[test]
fn every_plan_carries_every_integer_entry_fact_on_one_gpu() -> Result<(), String> {
    carried(false)
}

#[test]
fn every_plan_carries_every_integer_entry_fact_on_two_gpus() -> Result<(), String> {
    carried(true)
}

/// The plan verifier refuses an entry fact over a live count (the rows parameter), which no earlier
/// record's exit can be counted on to have stated with the same value; this test's own scan finds
/// that it reads no word.
#[test]
fn an_entry_fact_over_a_live_count_is_found() -> Result<(), String> {
    let (mut d, outs) = built(false)?;
    assert!(facts_without_index_words(&d).is_empty());
    let q = outs
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(_)))
        .ok_or("a serving plan")?;
    let rows = LinearData {
        constant: 32,
        terms: vec![(-1, VarData::Param(ParamIx(1)))],
        stride_terms: vec![],
    };
    let fact = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: rows,
            words: vec![],
        },
    };
    d.plans[q].entry.push(fact);
    let no_word = facts_without_index_words(&d);
    assert_eq!(no_word.len(), 1, "{no_word:?}");
    match check_entry_params_fixed(&d, &mut 0) {
        Err(Refusal::Failed { cause, site, .. }) => {
            assert_eq!(cause, CAUSE_PARAM_NOT_FIXED);
            assert_eq!(site.plan, Some(q as u64));
        }
        other => panic!("not refused: {other:?}"),
    }
    Ok(())
}

/// The plan verifier also refuses a live count that sits only in a stride term.
#[test]
fn an_entry_fact_with_a_live_count_in_a_stride_term_is_found() -> Result<(), String> {
    let (mut d, outs) = built(false)?;
    let q = outs
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(_)))
        .ok_or("a serving plan")?;
    let carried = d.plans[q]
        .entry
        .iter()
        .find(|a| !matches!(a, AssertData::Stores { .. }))
        .ok_or("an integer entry fact")?;
    let mut fact = carried.clone();
    if let AssertData::AllHold { conclusion, .. }
    | AssertData::Distinct {
        value: conclusion, ..
    } = &mut fact
    {
        conclusion.linear.stride_terms.push((0, 1));
    }
    d.plans[q].entry.push(fact);
    match check_entry_params_fixed(&d, &mut 0) {
        Err(Refusal::Failed { cause, site, .. }) => {
            assert_eq!(cause, CAUSE_PARAM_NOT_FIXED);
            assert_eq!(site.plan, Some(q as u64));
        }
        other => panic!("not refused: {other:?}"),
    }
    Ok(())
}

/// The check finds a plan whose exit leaves one fact out.
#[test]
fn a_plan_that_drops_an_exit_fact_is_found() -> Result<(), String> {
    let (mut d, outs) = built(false)?;
    let role = PlanRole::Update {
        table: "table".into(),
        rows: 1,
    };
    let q = outs
        .iter()
        .position(|o| o.role == role)
        .ok_or("the update plan of one row")?;
    let plan = &mut d.plans[q];
    let k = plan
        .exit
        .iter()
        .position(|a| !matches!(a, AssertData::Stores { .. }))
        .ok_or("an integer exit fact")?;
    plan.exit.remove(k);
    plan.exit_srcs.remove(k);
    let missing = not_carried(&d, outs);
    assert_eq!(missing.len(), 1, "{missing:?}");
    assert!(
        missing[0].starts_with(&format!("plan {q} (Update {{")),
        "{missing:?}"
    );
    Ok(())
}

/// Every buffer that outlives a record (a weight, a layer's part of the pool, a persistent table)
/// has one id in every plan of a deployment, and that id is the same buffer everywhere: the same
/// homes, rank, allocation number, place in its allocation and tile sizes. So the engine places
/// each of them once, by id, and no name decides where a weight or a page lies.
pub fn outliving_alike(d: &DeploymentData, outs: &[ReadPlan]) -> Result<usize, String> {
    use coral_planner_lm::plan::frame::Home;
    // The weights: the nodes the load plan's exit states (a weight fact names the load key, group
    // -1).
    let weights: BTreeSet<u64> = d
        .plans
        .iter()
        .flat_map(|p| &p.exit)
        .filter_map(|a| match a {
            AssertData::Stores { target, .. } if target.group.linear.constant == -1 => {
                Some(target.node.base.0)
            }
            _ => None,
        })
        .collect();
    // A persistent table is a shared buffer that an integer entry fact reads.
    let outlives = |h: &Home, b: u64, p: &coral_plan_ir::data::PlanData| match h {
        Home::Pool(_) => true,
        Home::Value(n, _) => weights.contains(n),
        Home::Shared(_) => p
            .entry
            .iter()
            .filter(|a| !matches!(a, AssertData::Stores { .. }))
            .any(|a| buffers(a).contains(&b)),
        _ => false,
    };
    let mut ids: BTreeMap<(u64, Home), BTreeSet<String>> = BTreeMap::new();
    for (p, o) in d.plans.iter().zip(outs) {
        for (r, h, b) in &o.homes {
            if !outlives(h, b.0, p) {
                continue;
            }
            let Some(buf) = p.frame.buffers.get(b.0 as usize) else {
                continue;
            };
            let mut homes: Vec<String> = o
                .homes
                .iter()
                .filter(|(_, _, x)| x == b)
                .map(|(r, h, _)| format!("{r} {h:?}"))
                .collect();
            homes.sort();
            let alloc = &p.frame.allocs[buf.alloc as usize];
            let tiles: Vec<i64> = alloc.tiles.iter().map(|t| t.constant).collect();
            let desc = format!(
                "id {} {homes:?} alloc {} dev {} first {} count {} tiles {tiles:?}",
                b.0, buf.alloc, alloc.device, buf.first, buf.count
            );
            ids.entry((*r, h.clone())).or_default().insert(desc);
        }
    }
    let differ: Vec<String> = ids
        .iter()
        .filter(|(_, s)| s.len() > 1)
        .map(|((r, h), s)| format!("rank {r} {h:?}: {s:?}"))
        .collect();
    if differ.is_empty() {
        Ok(ids.len())
    } else {
        Err(format!(
            "{} outliving buffers differ between plans, first: {}",
            differ.len(),
            differ[0]
        ))
    }
}

#[test]
fn every_outliving_buffer_is_one_buffer_on_one_gpu() -> Result<(), String> {
    let (d, outs) = built(false)?;
    assert!(outliving_alike(&d, outs)? > 0);
    Ok(())
}

#[test]
fn every_outliving_buffer_is_one_buffer_on_two_gpus() -> Result<(), String> {
    let (d, outs) = built(true)?;
    assert!(outliving_alike(&d, outs)? > 0);
    Ok(())
}

#[test]
fn every_outliving_buffer_is_one_buffer_in_the_tiny_paged_plans() -> Result<(), String> {
    let p = coral_test_plans::tiny::paged::build_paged()?;
    assert!(outliving_alike(&p.deployment, &p.plans)? > 0);
    Ok(())
}
