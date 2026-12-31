//! **How the records of a run replay**: each plan's launches captured once at the open, one graph
//! for each GPU's stretch of them in the list that has each GPU's launches together (`by_gpu`), and
//! the slices that `submit_record` takes.
//!
//! Every launch is in a graph: one that is in none refuses the open. What the engine does with such
//! a plan is its path's to decide, and `replay_record.rs` asks that.
use super::memory::{event, top};
use super::Small;
use coral_collections::nested_lists::NestedLists;
use coral_runtime_execution::session::control::record_works::{keep_launches, KeptLaunch};
use coral_runtime_runner::runner::plan_events::grouped::by_gpu;
use coral_runtime_runner::runner::plan_events::sources::{plan_sources, PlanSources};
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvent, PlanEvents, PlanOwner};
use coral_runtime_runner::runner::record::runs_at::RunAt;
use coral_runtime_runner::runner::runs::{capture_run, owner_ends, runs_on};
use coral_runtime_runner::runner::sides::replay::RunGraph;
use coral_runtime_runner::runner::sides::Sides;
use coral_plan_ir::data::LaunchData;
use coral_runtime_plugin::plugin::backend::{Backend, InvocationFrame};
use vstd::prelude::Ghost;

/// How one plan's records replay.
pub(super) struct Replays {
    /// The plan's events, each GPU's launches together, and what a record's work list needs of
    /// them.
    pub(super) events: PlanEvents,
    pub(super) sources: PlanSources,
    pub(super) launches: Vec<Option<KeptLaunch>>,
    /// The slices, in order. None for a plan that launches nothing.
    pub(super) at: Vec<RunAt>,
}

/// **Captures plan `p`** with its buffers at `bases`. Each graph is in `graphs` at once. `weights`
/// are the host buffers of the load plan's weights.
///
/// # Errors
/// The vendor refused a capture, which ends the session (`Sides::capture`); or a launch is in no
/// graph.
pub(super) fn capture<B: Backend>(
    sides: &mut Sides<B>,
    (small, p): (&Small, usize),
    (own, weights): (&PlanEvents, &[u64]),
    bases: &[(u64, u64, u64)],
    graphs: &mut NestedLists<RunGraph<B>>,
) -> Result<Replays, String> {
    let d = small.data();
    let events = by_gpu(
        d,
        p,
        Ghost::assume_new(),
        PlanEvents {
            events: own.events.clone(),
            reads: vec![],
        },
    );
    let sources = plan_sources(d, p, Ghost::assume_new(), &events.events, weights)
        .map_err(|e| format!("plan {p}'s sources: {e:?}"))?;
    let launches =
        keep_launches(d, p, &events).map_err(|e| format!("plan {p}'s launches: {e:?}"))?;
    let evs = &events.events;
    let launch = |e: &PlanEvent| matches!(e.doing, Doing::Launch { .. });
    let whole = InvocationFrame {
        bases: bases.to_vec(),
        params: (0..).zip(top(d, p)).collect(),
    };
    let mut at = vec![];
    for (dev, device) in small.gpus().iter().enumerate() {
        let each: Vec<&[LaunchData]> = evs
            .iter()
            .map(|e| {
                let here = launch(e) && e.owner == PlanOwner::Device(*device);
                if here {
                    &event(d, p, e.unit, e.local).launches[..]
                } else {
                    &[]
                }
            })
            .collect();
        let table = sides.pack_once(dev, &each, bases.to_vec(), &whole);
        let table = table
            .map_err(|(i, f)| format!("plan {p}: GPU {dev} does not take event {i}: {f:?}"))?;
        let packed: Vec<bool> = (0..evs.len()).map(|i| table.packed(i).is_some()).collect();
        for run in runs_on(evs, *device, &packed) {
            let graph = graphs
                .list_len(dev)
                .ok_or(format!("no row of graphs for GPU {dev}"))?;
            let needs = coral_fake_driver::one_after_the_other(run.hi - run.lo);
            let run = capture_run(sides, dev, &table, *device, run, needs.as_ref())
                .map_err(|f| format!("plan {p}: GPU {dev}'s launches were not captured: {f:?}"))?;
            let run = run.ok_or(format!(
                "plan {p}: a stretch of GPU {dev} with a launch that is not packed"
            ))?;
            at.push(RunAt {
                lo: run.lo,
                hi: run.hi,
                dev,
                graph,
                last: owner_ends(evs, *device, run.hi),
            });
            if let Some((first, event)) = run.lost {
                return Err(format!(
                    "plan {p}: GPU {dev}'s graph lets event {event} start before {first} has ended"
                ));
            }
            graphs
                .push(dev, run.graph)
                .map_err(|_| format!("no row of graphs for GPU {dev}"))?;
        }
    }
    at.sort_unstable_by_key(|a| a.lo);
    let left =
        (0..evs.len()).find(|i| launch(&evs[*i]) && !at.iter().any(|a| (a.lo..a.hi).contains(i)));
    match left {
        Some(i) => Err(format!("plan {p}: the launch of event {i} is in no graph")),
        None => Ok(Replays {
            events,
            sources,
            launches,
            at,
        }),
    }
}
