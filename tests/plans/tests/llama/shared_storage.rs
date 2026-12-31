//! **One storage a GPU for what a record computes**, on the plans of the real Llama 3.1 8B: how
//! large it is, that the session's check of the homes at open takes one home a GPU for it in every
//! plan, and that the plan verifier refuses a buffer placed over one that is still needed.
use crate::names::ranges_at_open;
use crate::plans;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::libraries::LmLibrary;
use coral_plan_analysis::contract_check::SHARED_STORAGE;
use coral_plan_ir::data::{DeploymentData, PlanData, ViewData};
use coral_plan_ir::ids::UnitIx;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::values_src::CAUSE_WRITER_BETWEEN;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::config;
use coral_test_plans::homes::{allocation_range_list, shared_allocation_ranges, storage};
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::read;
use std::collections::{BTreeMap, BTreeSet};

/// The bytes of tiles `first..first + count` of allocation `a` of `p`, none of which depends on a
/// parameter.
fn bytes(p: &PlanData, a: usize, first: u64, count: u64) -> i64 {
    let tiles = &p.frame.allocs[a].tiles[first as usize..(first + count) as usize];
    assert!(tiles
        .iter()
        .all(|t| t.terms.is_empty() && t.stride_terms.is_empty()));
    tiles.iter().map(|t| t.constant).sum()
}

/// The storage is under 200 MB on one GPU and under 370 MB on each of two (363.7 by a run, for the
/// step of 4,864 rows; with 2,432 it was 218.0, 92.3 of them the scratch of a step whose prompts
/// AMD's kernel reads), where the buffers in it have over 10 GB and 7 GB together. In every serving
/// plan it is on the GPU that its place says, and holds the results of all 32 layers.
#[test]
fn the_values_of_a_record_take_one_small_storage_a_gpu() -> Result<(), String> {
    for (gpus, most, least_held) in [
        (1, 200_000_000, 10_000_000_000),
        (2, 370_000_000, 7_000_000_000),
    ] {
        let all = plans(gpus)?;
        for gpu in 0..gpus {
            let (mut size, mut held) = (0, 0);
            for (p, out) in all.deployment.plans.iter().zip(&all.plans) {
                if !matches!(out.role, PlanRole::Serving(_)) {
                    continue;
                }
                let a = storage(p, gpu + 1).ok_or("no storage")?;
                let in_it: Vec<_> = p
                    .frame
                    .buffers
                    .iter()
                    .filter(|b| b.alloc == a as u64)
                    .collect();
                assert!(in_it.len() > 10 * 32, "{} buffers", in_it.len());
                size = size.max(bytes(p, a, 0, p.frame.allocs[a].tiles.len() as u64));
                held = held.max(in_it.iter().map(|b| bytes(p, a, b.first, b.count)).sum());
            }
            println!("{gpus} GPU(s), GPU {gpu}: {size} bytes hold {held} bytes of buffers");
            assert!(size < most && held > least_held, "{size} bytes hold {held}");
        }
    }
    Ok(())
}

/// The session opens with the engine's placement, which gives the shared storage of every serving
/// plan one home a GPU, as large as the largest needs: so it counts once, however many classes
/// there are.
#[test]
fn startup_takes_one_home_a_gpu_for_it() -> Result<(), String> {
    for gpus in [1, 2] {
        let all = plans(gpus)?;
        let d = &all.deployment;
        assert_eq!(ranges_at_open(d).err(), None, "{gpus} GPU(s)");
        let of = shared_allocation_ranges(d);
        let list = allocation_range_list(d, &of);
        for device in 1..=gpus {
            let serving =
                (0..d.plans.len()).filter(|q| matches!(all.plans[*q].role, PlanRole::Serving(_)));
            let at = serving.map(|q| {
                storage(&d.plans[q], device)
                    .map(|a| of.row(q)[a])
                    .ok_or("no storage")
            });
            let at = at.collect::<Result<BTreeSet<usize>, _>>()?;
            assert_eq!(at.len(), 1, "{gpus} GPU(s), GPU {device}: one home");
            let total: u64 = list
                .iter()
                .filter(|h| h.device == device)
                .map(|h| h.size)
                .sum();
            println!("{gpus} GPU(s), GPU {device}: {total} bytes in all homes");
        }
    }
    Ok(())
}

/// A buffer of plan 0's shared storage: its number, the unit that makes its value, the last one
/// that takes it as an input, and every unit that names it.
#[derive(Clone, Debug)]
struct Value {
    buffer: u64,
    made: usize,
    last: usize,
    named: BTreeSet<usize>,
}

/// The values of plan 0 that one unit makes and a later one takes, in the order of the units.
fn values(d: &DeploymentData) -> Vec<Value> {
    let p = &d.plans[0];
    let Some(a) = storage(p, 1).map(|a| a as u64) else {
        return vec![];
    };
    let cells = |v: &ViewData| {
        v.cells
            .iter()
            .chain(&v.write_units)
            .map(|x| x.buffer.0)
            .collect::<Vec<_>>()
    };
    let mut all: BTreeMap<u64, Value> = BTreeMap::new();
    for (u, unit) in p.units.iter().enumerate() {
        let c = &d.contracts[unit.contract.0 as usize];
        for b in c
            .outputs
            .iter()
            .flat_map(|o| cells(&o.view))
            .filter(|b| p.frame.buffers[*b as usize].alloc == a)
        {
            all.entry(b).or_insert(Value {
                buffer: b,
                made: u,
                last: u,
                named: BTreeSet::new(),
            });
        }
        for b in c.inputs.iter().flat_map(|i| cells(&i.view)) {
            all.entry(b).and_modify(|v| v.last = u);
        }
        for b in c
            .events
            .iter()
            .flat_map(|e| e.reads.iter().chain(&e.writes))
            .flat_map(cells)
        {
            all.entry(b).and_modify(|v| v.named.extend([u]));
        }
    }
    let mut all: Vec<Value> = all.into_values().filter(|v| v.made < v.last).collect();
    all.sort_by_key(|v| v.made);
    all
}

/// The refusal of the one-GPU plans whose plan 0 puts a value over another one, at least as large,
/// that `meets` it: the first two such values.
fn refused(meets: impl Fn(&Value, &Value) -> bool) -> Result<(Value, Value, Refusal), String> {
    let mut d = plans(1)?.deployment.clone();
    let all = values(&d);
    let size = |v: &Value| {
        let b = &d.plans[0].frame.buffers[v.buffer as usize];
        bytes(&d.plans[0], b.alloc as usize, b.first, b.count)
    };
    let mut pairs = all.iter().flat_map(|x| all.iter().map(move |y| (x, y)));
    let (old, new) = pairs
        .find(|(x, y)| size(x) >= size(y) && meets(x, y))
        .ok_or("no two such values")?;
    d.plans[0].frame.buffers[new.buffer as usize] =
        d.plans[0].frame.buffers[old.buffer as usize].clone();
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    let why = verify_plan::<LmLibrary>(&model, &d)
        .err()
        .ok_or("the plan was accepted")?;
    Ok((old.clone(), new.clone(), why))
}

/// Control: a value written over one that a later unit still reads is refused at that reader, by
/// name. No unit names both, so that no rule on one unit refuses it first, and the old one outlives
/// the new one, so that nothing else is on that storage then.
#[test]
fn two_values_needed_at_once_on_one_storage_are_refused() -> Result<(), String> {
    let (old, new, why) =
        refused(|x, y| x.made < y.made && y.last < x.last && x.named.is_disjoint(&y.named))?;
    let Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    } = &why
    else {
        return Err(format!("{old:?} {new:?} {why:?}"));
    };
    assert_eq!(
        (*cause, site.plan, values[0]),
        (CAUSE_WRITER_BETWEEN, Some(0), new.made as i64),
        "{old:?} {new:?}"
    );
    let reader = site.unit.ok_or("no unit")?.0 as usize;
    assert!(
        new.made < reader && reader <= old.last,
        "{old:?} {new:?} refused at {reader}"
    );
    Ok(())
}

/// Control: a buffer taken one unit too early, by the very unit that reads the old value last, is
/// refused at that unit.
#[test]
fn a_buffer_taken_by_its_last_reader_is_refused() -> Result<(), String> {
    let (old, new, why) = refused(|x, y| x.made < y.made && y.made == x.last)?;
    let Refusal::Failed {
        rule: Rule::Contract,
        cause,
        site,
        values,
    } = &why
    else {
        return Err(format!("{old:?} {new:?} {why:?}"));
    };
    assert_eq!(
        (*cause, site.plan, site.unit),
        (SHARED_STORAGE, Some(0), Some(UnitIx(new.made as u64))),
        "{old:?} {new:?}"
    );
    assert_eq!(values[..], [new.buffer as i64, old.buffer as i64]);
    Ok(())
}
