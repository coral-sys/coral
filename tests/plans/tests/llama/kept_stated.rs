//! Every plan of the real Llama 3.1 8B that writes a kept buffer (a weight, the pool's pages)
//! states at its exit what the buffer holds, for whatever plan runs next (`check_kept_stated`). Of
//! the pool's pages it states every row, and a later entry fact reads the rows before that record's
//! own (`check_kept_cells`), each named by its request and position (`check_kept_named`); a serving
//! plan that leaves out one layer's keys, states them of fewer positions, or names them by another
//! key is refused. And every stored entry fact is of a kind that a session has a source for
//! (`check_entry_kinds`): one about the pool's rows that no page table finds is of none.
use coral_plan_ir::each_part::Sequential;
use crate::plans;
use coral_plan_ir::data::{AssertData, DeploymentData, PlanData};
use coral_plan_dataflow::entry_kinds::{check_entry_kinds, CAUSE_NO_KIND};
use coral_plan_dataflow::std_stores::StdStores;
use coral_plan_dataflow::kept_cells_check::{check_kept_cells, CAUSE_CELLS_LEFT, CAUSE_CELLS_READ};
use coral_plan_dataflow::kept_named::{check_kept_named, CAUSE_POSITION_KEY};
use coral_plan_dataflow::kept_buffer_parts::check_kept_buffer_parts;
use coral_plan_dataflow::kept_stated::{check_kept_stated, CAUSE_NOT_STATED};
use coral_plan_units::key_forms::{EdgeCount, KeyParts};
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_test_plans::read::facts_by_word;

/// The first entry fact of a plan that lies in cells a page table finds.
fn first_paged(p: &PlanData) -> Option<usize> {
    let paged = |a: &AssertData| match a {
        AssertData::Stores { view, .. } => view.cells.iter().any(|c| !c.offset.words.is_empty()),
        _ => false,
    };
    p.entry.iter().position(paged)
}

fn stated(gpus: u64) -> Result<(), String> {
    let d: &DeploymentData = &plans(gpus)?.deployment;
    let mut steps = 0;
    check_kept_stated(d, &Sequential, &mut steps).map_err(|e| format!("{e:?}"))?;
    println!("{gpus} GPUs: {} plans, {steps} steps", d.plans.len());
    let (mut covered, at) = (0, std::time::Instant::now());
    check_kept_named(d, &Sequential, &mut covered).map_err(|e| format!("{e:?}"))?;
    println!(
        "{gpus} GPUs: named in {covered} steps, {} ms",
        at.elapsed().as_millis()
    );
    // No value lies in a request's part of a buffer: whatever counts the keys had, there is nothing
    // to pass on.
    let (mut buffer_parts, none) = (
        0,
        KeyParts {
            token_count_param: 0,
            picks: 0,
            load: 0,
            chain: 0,
            back: EdgeCount { edge: 0, count: 0 },
            past: EdgeCount { edge: 0, count: 0 },
            feed: 0,
            prev: 0,
            value: 0,
            per_gpu_counts: (0, 0),
        },
    );
    check_kept_buffer_parts(d, &none, &mut buffer_parts).map_err(|e| format!("{e:?}"))?;
    println!("{gpus} GPUs: requests' parts in {buffer_parts} steps");
    let x = first_paged(&d.plans[0]).ok_or("plan 0 reads the pool")?;
    let (mut kinds, at) = (0, std::time::Instant::now());
    check_entry_kinds::<StdStores>(d, &mut kinds).map_err(|e| format!("{e:?}"))?;
    println!(
        "{gpus} GPUs: kinds in {kinds} steps, {} us",
        at.elapsed().as_micros()
    );
    let found: Vec<_> = d.plans.iter().map(facts_by_word).collect();
    println!("{gpus} GPUs: facts that a word finds, and those about a page: {found:?}");
    assert!(
        found[0].0 > 0 && found.iter().all(|(words, pages)| words == pages),
        "{found:?}"
    );
    // Planted: a page found by its number alone, whatever the batched request. The checks of pages
    // do not speak of it, and no kind takes it.
    let mut any_row = d.clone();
    if let AssertData::Stores { view, .. } = &mut any_row.plans[0].entry[x] {
        view.cells
            .iter_mut()
            .flat_map(|c| &mut c.offset.words)
            .for_each(|w| {
                w.1.index.terms.remove(0);
            });
    }
    match check_entry_kinds::<StdStores>(&any_row, &mut 0) {
        Err(Refusal::Failed { cause, values, .. }) => {
            assert_eq!((cause, values), (CAUSE_NO_KIND, vec![x as i64]))
        }
        r => return Err(format!("a page of any batched request: {r:?}")),
    }
    let mut loose = d.clone();
    if let AssertData::Stores { view, .. } = &mut loose.plans[0].entry[x] {
        view.cells.iter_mut().for_each(|c| c.offset.words.clear());
    }
    match check_entry_kinds::<StdStores>(&loose, &mut 0) {
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            values,
            site,
        }) => {
            assert_eq!(
                (cause, site.plan, values),
                (CAUSE_NO_KIND, Some(0), vec![x as i64])
            );
        }
        r => return Err(format!("rows that no page table finds: {r:?}")),
    }
    let mut less = d.clone();
    let y = less.plans[0]
        .exit
        .iter()
        .position(
            |a| matches!(a, AssertData::Stores { view, .. } if view.cells.iter().any(|c| !c.offset.words.is_empty())),
        )
        .ok_or("plan 0 states the pool")?;
    check_kept_cells(d, &Sequential, &mut 0).map_err(|e| format!("{e:?}"))?;
    let mut own = d.clone();
    if let AssertData::Stores { view, .. } = &mut own.plans[0].entry[x] {
        view.guards[0].words.truncate(1);
    }
    match check_kept_cells(&own, &Sequential, &mut 0) {
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            values,
            ..
        }) => {
            assert_eq!((cause, values), (CAUSE_CELLS_READ, vec![x as i64]));
        }
        r => return Err(format!("an entry fact over the record's own rows: {r:?}")),
    }
    let mut fewer = d.clone();
    if let AssertData::Stores { view, .. } = &mut fewer.plans[0].exit[y] {
        view.bounds[0].constant -= 1;
    }
    match check_kept_cells(&fewer, &Sequential, &mut 0) {
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            values,
            ..
        }) => {
            assert_eq!(
                (cause, values[1..].to_vec()),
                (CAUSE_CELLS_LEFT, vec![0, y as i64])
            );
        }
        r => return Err(format!("fewer positions at the exit: {r:?}")),
    }
    let mut other = d.clone();
    if let AssertData::Stores { target, .. } = &mut other.plans[0].exit[y] {
        target.index.linear.constant += 1;
    }
    match check_kept_named(&other, &Sequential, &mut 0) {
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            values,
            ..
        }) => {
            assert_eq!(
                (cause, values),
                (CAUSE_POSITION_KEY, vec![x as i64, 0, y as i64])
            );
        }
        r => return Err(format!("the next position's name at the exit: {r:?}")),
    }
    less.plans[0].exit.remove(y);
    let site = Site {
        plan: Some(0),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    let want = Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_NOT_STATED,
        site,
        values: vec![x as i64, 0],
    };
    assert_eq!(check_kept_stated(&less, &Sequential, &mut 0), Err(want));
    Ok(())
}

#[test]
fn every_writer_states_what_it_keeps_on_one_gpu() -> Result<(), String> {
    stated(1)
}

#[test]
fn every_writer_states_what_it_keeps_on_two_gpus() -> Result<(), String> {
    stated(2)
}
