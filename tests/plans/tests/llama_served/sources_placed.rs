//! The check at open that a host buffer its plan never writes is homed in an inbox or, in the load
//! plan, in an image (`coral_runtime_execution::session::host_writes::placed`), over the real
//! plans: Llama 3.1 8B on one GPU and on two, the tiny plans and the block-diffusion plans; and its
//! refusal of a load plan whose weights are not marked.
use crate::staged_alone::{deployments, events};
use coral_runtime_runner::runner::plan_events::sources::{plan_sources, PlanSources};
use coral_runtime_execution::session::homes::kept::Ragged;
use coral_runtime_execution::session::homes::{AllocationRangeKind, AllocationRange};
use coral_runtime_execution::session::host_writes::check_sources_unwritten;
use coral_runtime_execution::session::host_writes::placed::check_sources_placed;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_dataflow::kept_stated::weight_file_x;
use coral_test_plans::homes::{allocation_range_list, shared_allocation_ranges};
use vstd::prelude::Ghost;

/// The host buffer that each entry fact of plan `q` states a weight in, or `u64::MAX` for any other
/// fact. Only the load plan has such a fact; what a serving plan's facts state on a host row is the
/// record's own input.
fn weights(d: &DeploymentData, q: usize) -> Vec<u64> {
    let of = |a: &AssertData| match a {
        AssertData::Stores { view, .. } if weight_file_x(d, q, a, &mut 0) => view.cells[0].buffer.0,
        _ => u64::MAX,
    };
    d.plans[q].entry.iter().map(of).collect()
}

/// The plan with weights on a host row: the load plan, if there is one.
pub(crate) fn load_plan(d: &DeploymentData) -> Option<usize> {
    (0..d.plans.len()).find(|&q| weights(d, q).iter().any(|&b| b != u64::MAX))
}

pub(crate) fn sources(d: &DeploymentData, q: usize) -> PlanSources {
    plan_sources(
        d,
        q,
        Ghost::assume_new(),
        &events(d, q).events,
        &weights(d, q),
    )
    .unwrap_or_else(|e| panic!("plan {q}: {e:?}"))
}

/// The homes of all plans, with the inputs' marked as inboxes and, if `weights_too`, the load
/// plan's weights as images.
fn marked(
    d: &DeploymentData,
    load: Option<usize>,
    weights_too: bool,
) -> (Ragged<usize>, Vec<AllocationRange>) {
    let of = shared_allocation_ranges(d);
    let mut list = allocation_range_list(d, &of);
    for q in 0..d.plans.len() {
        let mut mark = |b: u64, kind| {
            list[of.row(q)[d.plans[q].frame.buffers[b as usize].alloc as usize]].kind = kind
        };
        sources(d, q)
            .inputs
            .iter()
            .for_each(|&b| mark(b, AllocationRangeKind::Inbox));
        if load == Some(q) && weights_too {
            weights(d, q)
                .into_iter()
                .filter(|&b| b != u64::MAX)
                .for_each(|b| mark(b, AllocationRangeKind::Weight));
        }
    }
    (of, list)
}

#[test]
fn every_unwritten_host_buffer_of_every_plan_has_a_source_s_home() {
    let mut loads = 0;
    for (name, d) in deployments() {
        let load = load_plan(&d);
        loads += usize::from(load.is_some());
        let (of, list) = marked(&d, load, true);
        assert_eq!(check_sources_placed(&d, &of, &list, load), Ok(()), "{name}");
        assert_eq!(check_sources_unwritten(&d, &of, &list), Ok(()), "{name}");
    }
    assert!(loads >= 2, "the load plans of one and of two GPUs: {loads}");
}

/// A weight's host buffer, which host units read whole or cut, has to be an image's.
#[test]
fn a_weight_that_a_host_unit_reads_needs_an_image_s_home() {
    for (name, d) in deployments() {
        let Some(load) = load_plan(&d) else { continue };
        let (of, list) = marked(&d, Some(load), false);
        let why = check_sources_placed(&d, &of, &list, Some(load)).expect_err(name);
        assert_eq!(why.plan, load, "{name}: {why:?}");
        assert!(
            weights(&d, load).contains(&(why.buffer as u64)),
            "{name}: a weight: {why:?}"
        );
    }
}
