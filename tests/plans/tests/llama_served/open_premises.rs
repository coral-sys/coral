//! The premises about the engine's work lists and records' rows that a plan or a batch decides
//! (`coral-premise-checker`), asked of the real plans: Llama 3.1 8B's on one and two GPUs, the tiny
//! ones and block diffusion's. Each has a planted failure that it names. A test, no proof.
use crate::plans;
use coral_runtime_runner::runner::plan_events::work::WorkRefused;
use coral_runtime_runner::runner::plan_events::EventsRefused;
use coral_plan_ir::bounds::CAUSE_NO_CONTRACT;
use coral_plan_ir::data::DeploymentData;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_forms::StageUses;
use coral_plan_units::key_plans::{check_key_forms, KeyForms};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_premise_checker::batches::{
    evaluate_batches, seen, LaidBatch, BatchRun, RecordSeen, RowSeen, BatchCounts,
};
use coral_premise_checker::works::{evaluate_work, work_of_plan, PlanWork};
use coral_test_plans::block;
use coral_test_plans::tiny::paged::{build_paged, PAGES, PAGE_ROWS};

fn failed(v: Vec<(&'static str, Result<(), String>)>) -> Vec<&'static str> {
    v.into_iter()
        .filter(|(_, r)| r.is_err())
        .map(|(n, _)| n)
        .collect()
}

/// Every plan of `d` meets the work premises; returns its plans, items and host reads.
fn check_work_premises(name: &str, d: &DeploymentData) -> Result<(usize, usize, usize), String> {
    let mut n = (d.plans.len(), 0, 0);
    for q in 0..d.plans.len() {
        let w = work_of_plan(d, q).map_err(|e| format!("{name}: plan {q}: {e:?}"))?;
        for (premise, r) in evaluate_work(d, &w) {
            r.map_err(|e| format!("{name}: {premise}: {e}"))?;
        }
        n = (n.0, n.1 + w.list.events.len(), n.2 + w.reads.len());
    }
    eprintln!("{name}: {} plans, {} items, {} host reads", n.0, n.1, n.2);
    Ok(n)
}

#[test]
fn the_work_premises_hold_of_every_plan() -> Result<(), String> {
    let block = block::plans(block::config(6));
    let block = block.map_err(|e| format!("{e:?}"))?.data;
    let all = [
        check_work_premises("llama tp1", &plans(1)?.deployment)?,
        check_work_premises("llama tp2", &plans(2)?.deployment)?,
        check_work_premises("tiny paged", &build_paged()?.deployment)?,
        check_work_premises("block", &block)?,
    ];
    assert!(
        all.iter().all(|n| n.1 > 0 && n.2 > 0),
        "a deployment without items or host reads shows nothing: {all:?}"
    );
    Ok(())
}

/// On two GPUs each device's list has a collective whole, both parts in contract order, as each
/// device packs it.
#[test]
fn a_collective_is_listed_whole_on_each_device() -> Result<(), String> {
    use coral_premise_checker::judge::{hosts_of, lists};
    use coral_premise_checker::matching::Expect;
    let d = &plans(2)?.deployment;
    let parts = |dev: u64| -> Vec<(usize, u32, u32, Vec<u64>)> {
        let all = lists(d, &hosts_of(d), dev).into_iter();
        let of = |p: coral_premise_checker::matching::PlanList| {
            let two = p.events.into_iter().filter_map(|e| match e.expect {
                Expect::Launch(v) if v.len() > 1 => {
                    Some((e.unit, e.local, v.iter().map(|l| l.1).collect::<Vec<_>>()))
                }
                _ => None,
            });
            two.map(move |(u, j, on)| (p.plan, u, j, on))
                .collect::<Vec<_>>()
        };
        all.flat_map(of)
            .filter(|x| x.3.contains(&1) && x.3.contains(&2))
            .collect()
    };
    let (one, two) = (parts(1), parts(2));
    assert!(!one.is_empty(), "two GPUs reduce over both");
    assert_eq!(one, two);
    Ok(())
}

/// The tiny deployment and the work of its first plan with a host read, after `change`: the
/// premises that fail.
fn after(
    change: impl FnOnce(&mut DeploymentData, &mut PlanWork),
) -> Result<Vec<&'static str>, String> {
    let mut d = build_paged()?.deployment;
    let mut w = work_of_plan(&d, 0).map_err(|e| format!("{e:?}"))?;
    assert_eq!(failed(evaluate_work(&d, &w)), [""; 0]);
    change(&mut d, &mut w);
    Ok(failed(evaluate_work(&d, &w)))
}

/// Why plan `q` of the tiny deployment has no work after `change`.
fn no_work(
    q: usize,
    change: impl FnOnce(&mut DeploymentData),
) -> Result<Option<WorkRefused>, String> {
    let mut d = build_paged()?.deployment;
    assert!(
        work_of_plan(&d, 0).is_ok(),
        "the plan has work before the change"
    );
    change(&mut d);
    Ok(work_of_plan(&d, q).err())
}

#[test]
fn work_of_a_plan_that_is_not_there_is_refused() -> Result<(), String> {
    let past = build_paged()?.deployment.plans.len();
    assert_eq!(no_work(past, |_| ())?, Some(WorkRefused::NoPlan));
    Ok(())
}

#[test]
fn work_of_a_deployment_with_an_index_out_of_range_is_refused() -> Result<(), String> {
    let got = no_work(0, |d| {
        d.plans[0].units[0].contract.0 = d.contracts.len() as u64
    })?;
    let Some(WorkRefused::Bounds(why)) = got else {
        panic!("refused for another reason: {got:?}")
    };
    let Refusal::Failed {
        rule: Rule::InputBounds,
        cause,
        ..
    } = *why
    else {
        panic!("another rule: {why:?}")
    };
    assert_eq!(cause, CAUSE_NO_CONTRACT);
    Ok(())
}

#[test]
fn work_with_an_event_without_a_launch_is_refused() -> Result<(), String> {
    let got = no_work(0, |d| {
        let c = d.plans[0].units[0].contract.0 as usize;
        d.contracts[c].events[0].launches.clear();
    })?;
    assert_eq!(
        got,
        Some(WorkRefused::Events(EventsRefused::NoLaunch {
            unit: 0,
            local: 0
        }))
    );
    Ok(())
}

#[test]
fn a_part_without_an_item_is_refused() -> Result<(), String> {
    let without = |_: &mut DeploymentData, w: &mut PlanWork| {
        w.list.events.remove(1);
        // The readback's place in the list moves with it.
        w.list.reads[0].readback -= 1;
    };
    assert_eq!(after(without)?, ["covers_parts", "works_cover_all"]);
    Ok(())
}

#[test]
fn items_out_of_the_plan_s_order_are_refused() -> Result<(), String> {
    assert_eq!(after(|_, w| w.list.events.swap(0, 1))?, ["recs_in_order"]);
    Ok(())
}

/// The list that two GPUs' replays need, each GPU's launches together, meets every premise the
/// plan's own list meets.
#[test]
fn the_list_with_each_gpu_s_launches_together_is_accepted() -> Result<(), String> {
    use coral_runtime_runner::runner::plan_events::grouped::by_gpu;
    let d = &plans(2)?.deployment;
    for q in 0..d.plans.len() {
        let w = work_of_plan(d, q).map_err(|e| format!("plan {q}: {e:?}"))?;
        let list = by_gpu(d, q, vstd::prelude::Ghost::assume_new(), w.list);
        assert_eq!(
            failed(evaluate_work(d, &PlanWork { list, ..w })),
            [""; 0],
            "plan {q}"
        );
    }
    Ok(())
}

/// The contract of unit `u`.
fn contract(d: &DeploymentData, w: &PlanWork, u: usize) -> usize {
    d.plans[w.plan].units[u].contract.0 as usize
}

#[test]
fn a_copy_with_a_part_on_another_row_is_refused() -> Result<(), String> {
    use coral_runtime_runner::runner::plan_events::Doing;
    let got = after(|d, w| {
        let e = w
            .list
            .events
            .iter()
            .find(|e| matches!(e.doing, Doing::Read { .. }))
            .map(|e| (e.unit, e.local));
        let Some((u, j)) = e else {
            panic!("a plan with a host read has a readback")
        };
        let c = contract(d, w, u);
        let launches = &mut d.contracts[c].events[j].launches;
        launches[0].device = 0;
    })?;
    assert!(got.contains(&"dones_single"), "{got:?}");
    Ok(())
}

#[test]
fn another_unit_on_a_host_read_s_row_is_refused() -> Result<(), String> {
    use coral_runtime_runner::runner::plan_events::Doing;
    let got = after(|d, w| {
        let host = w.list.reads[0].owner;
        let fill = w
            .list
            .events
            .iter()
            .find(|e| matches!(e.doing, Doing::Host { .. }))
            .map(|e| (e.unit, e.local));
        let Some((u, j)) = fill else {
            panic!("a serving plan has a host fill")
        };
        let c = contract(d, w, u);
        d.contracts[c].events[j].launches[0].device = host;
    })?;
    assert!(got.contains(&"reads_own_owner"), "{got:?}");
    Ok(())
}

#[test]
fn a_host_read_after_another_readback_is_refused() -> Result<(), String> {
    assert_eq!(
        after(|_, w| w.list.reads[0].readback = 0)?,
        ["reads_wait_named"]
    );
    assert_eq!(after(|_, w| w.list.reads.clear())?, ["reads_wait_named"]);
    Ok(())
}

// ---------------------------------------------------------------- The rows of a run's records
fn forms(d: &DeploymentData) -> KeyForms {
    let (ns, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).unwrap_or_else(|e| panic!("{e:?}"));
    check_key_forms(d, &ns, &t, &mut 0).unwrap_or_else(|e| panic!("{e:?}"))
}

fn row(before: u64, cells: &[u64], emits: &[u32]) -> RowSeen {
    RowSeen {
        before,
        steps: cells.len(),
        cells: cells.to_vec(),
        emits: emits.to_vec(),
        leaves: vec![],
    }
}

fn batch(plan: usize, requests: Vec<RowSeen>) -> RecordSeen {
    let steps: usize = requests.iter().map(|r| r.steps).sum();
    let picks = requests.iter().filter(|r| !r.emits.is_empty()).count();
    let params = vec![
        (1, steps as i64),
        (2, requests.len() as i64),
        (3, picks as i64),
    ];
    RecordSeen {
        plan,
        batch: Some(LaidBatch {
            plan,
            rows: requests,
            block: vec![],
        }),
        params,
        ..RecordSeen::default()
    }
}

/// Two requests over the tiny plans (plan 3 loads, plan 4 writes the page table): one takes its
/// input in over two records, with an empty batch entry between them, then both take a step in one
/// record.
fn records() -> Vec<RecordSeen> {
    let plain = |plan| RecordSeen {
        plan,
        ..RecordSeen::default()
    };
    vec![
        plain(3),
        plain(4),
        batch(
            0,
            vec![
                row(0, &[0, 1, 2], &[]),
                RowSeen::default(),
                row(0, &[4, 5, 6, 7, 12], &[4]),
            ],
        ),
        plain(4),
        batch(0, vec![row(3, &[3, 8, 9], &[2])]),
        plain(4),
        batch(1, vec![row(6, &[10], &[0]), row(5, &[13], &[0])]),
    ]
}

/// The premises about rows that fail of [`records`] after `change`.
fn rows_after(change: impl FnOnce(&mut Vec<RecordSeen>)) -> Result<Vec<&'static str>, String> {
    let d = build_paged()?.deployment;
    let forms = forms(&d);
    let mut records = records();
    change(&mut records);
    let run = BatchRun {
        d: &d,
        forms: &forms,
        shape: BatchCounts {
            counts: [1, 2, 3],
            pages: (PAGE_ROWS, PAGES),
        },
        records,
    };
    Ok(failed(evaluate_batches(&run)))
}

fn rows_of(x: &mut RecordSeen) -> &mut Vec<RowSeen> {
    &mut x.batch.as_mut().unwrap_or_else(|| panic!("a batch")).rows
}

#[test]
fn an_empty_row_and_an_input_over_two_records_meet_the_row_premises() -> Result<(), String> {
    assert_eq!(rows_after(|_| {})?, [""; 0]);
    let d = build_paged()?.deployment;
    let run = BatchRun {
        d: &d,
        forms: &forms(&d),
        shape: BatchCounts {
            counts: [1, 2, 3],
            pages: (PAGE_ROWS, PAGES),
        },
        records: records(),
    };
    let n = seen(&run);
    assert_eq!(
        (n.batches, n.empty, n.several, n.follows, n.hidden, n.counted),
        (3, 1, 3, 3, 0, 3)
    );
    Ok(())
}

#[test]
fn a_row_that_goes_on_from_a_step_nobody_ran_is_refused() -> Result<(), String> {
    // Position 3 lies at place 3 of a page, but of a page whose place 2 no record wrote.
    assert_eq!(
        rows_after(|r| rows_of(&mut r[4])[0].cells[0] = 19)?,
        ["steps_in_turn"]
    );
    Ok(())
}

#[test]
fn a_row_with_one_page_in_two_units_or_past_the_store_is_refused() -> Result<(), String> {
    assert_eq!(
        rows_after(|r| rows_of(&mut r[2])[2].cells[3] = 23)?,
        ["record_batched_requests"]
    );
    // The step after it goes on from the same page, so only the unit is wrong.
    let past = PAGES * PAGE_ROWS;
    let beyond = |r: &mut Vec<RecordSeen>| {
        rows_of(&mut r[4])[0].cells[1..].copy_from_slice(&[past, past + 1]);
        rows_of(&mut r[6])[0].cells[0] = past + 2;
    };
    assert_eq!(rows_after(beyond)?, ["record_batched_requests"]);
    Ok(())
}

#[test]
fn a_count_that_is_not_the_batch_s_and_a_batch_of_an_update_are_refused() -> Result<(), String> {
    assert_eq!(rows_after(|r| r[2].params[1].1 = 2)?, ["records_named"]);
    assert_eq!(rows_after(|r| r[6].batch = None)?, ["records_named"]);
    Ok(())
}

#[test]
fn a_row_without_an_output_in_a_plan_that_samples_every_row_is_refused() -> Result<(), String> {
    let bare = |r: &mut Vec<RecordSeen>| {
        rows_of(&mut r[6])[1].emits.clear();
        r[6].params[2].1 = 1;
    };
    assert_eq!(rows_after(bare)?, ["names_served"]);
    Ok(())
}

/// The premises about rows that fail of [`records`] when plan `plan`'s entry for stage `stage` is
/// changed.
fn forms_after(
    plan: usize,
    stage: usize,
    change: fn(&mut StageUses),
) -> Result<Vec<&'static str>, String> {
    let d = build_paged()?.deployment;
    let mut forms = forms(&d);
    change(&mut forms.plans[plan].stages[stage]);
    let shape = BatchCounts {
        counts: [1, 2, 3],
        pages: (PAGE_ROWS, PAGES),
    };
    Ok(failed(evaluate_batches(&BatchRun {
        d: &d,
        forms: &forms,
        shape,
        records: records(),
    })))
}

#[test]
fn a_step_of_a_stage_without_its_reads_is_refused() -> Result<(), String> {
    // Plan 0 takes inputs in: its input steps are read by the later ones of the same record.
    assert_eq!(forms_after(0, 1, |u| u.kept = false)?, ["names_served"]);
    // Batched request 0's positions are the past of a plan that reads one.
    assert_eq!(forms_after(0, 1, |u| u.past = false)?, ["names_served"]);
    // Plan 2 runs no record here.
    assert_eq!(forms_after(2, 1, |u| u.kept = false)?, [""; 0]);
    Ok(())
}
