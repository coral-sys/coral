//! Where each event of the real Llama 3.1 8B load plans reads
//! (`coral_runtime_runner::runner::plan_events::sources`), on one and on two GPUs, and the refusals
//! of a changed plan.
use crate::plans;
use coral_runtime_runner::loader::entry::whole_array;
use coral_runtime_runner::runner::plan_events::sources::{
    lengths, plan_sources, PlanSources, HostSource, SourceRefused,
};
use coral_runtime_runner::runner::plan_events::{
    events_of, Doing, EventsRefused, PlanEvents, UploadFrom,
};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{ArgData, DeploymentData};
use vstd::prelude::Ghost;

/// The plans on `gpus` GPUs and the load plan's place.
fn load(gpus: u64) -> (DeploymentData, usize) {
    let all = plans(gpus).expect("the plans");
    let q = all
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .expect("a load plan");
    (all.deployment.clone(), q)
}

/// The host buffer of each entry fact.
fn buffers(d: &DeploymentData, q: usize) -> Vec<u64> {
    d.plans[q]
        .entry
        .iter()
        .map(|f| whole_array(f).expect("a whole weight").buffer)
        .collect()
}

fn sources(
    d: &DeploymentData,
    q: usize,
    pe: &PlanEvents,
    bufs: &[u64],
) -> Result<PlanSources, SourceRefused> {
    plan_sources(d, q, Ghost::assume_new(), &pe.events, bufs)
}

#[test]
fn every_event_of_the_load_plans_reads_a_weight_or_the_zeros_of_a_table_block() {
    // One GPU gets each weight whole. Two get what both hold whole, and a part each of the rest.
    for (gpus, units) in [(1, 292), (2, 134 + 450)] {
        let (d, q) = load(gpus);
        let pe = events_of(&d, q, &[]).expect("the events");
        let bufs = buffers(&d, q);
        let ls = sources(&d, q, &pe, &bufs).expect("the sources");
        let count = |f: fn(&HostSource) -> bool| ls.of.iter().filter(|s| f(s)).count();
        assert_eq!(
            count(|s| matches!(s, HostSource::Host { .. })),
            units + gpus as usize,
            "{gpus} GPUs"
        );
        assert_eq!(ls.inputs.len(), gpus as usize, "a table block a GPU");
        assert_eq!(
            (ls.slots.len(), ls.outboxes.len()),
            (units + gpus as usize, 0)
        );
        // The slots hold every weight, on two GPUs the embedding, the rotary table and the 65 norms
        // twice, and 1 MiB of zeros a GPU.
        let ints: Vec<(u64, i64)> = (0..)
            .zip(d.plans[q].frame.params.iter().map(|p| p.1))
            .collect();
        let n = lengths(&d, q, Ghost::assume_new(), &pe.events, &ls, &ints)
            .expect("each copy moves bytes");
        let rotary = 131_072 * 128;
        let twice = 2 * (128_256 * 4096 + rotary + 65 * 4096);
        assert_eq!(
            n.slots.iter().sum::<u64>(),
            2 * (8_030_261_248 + rotary) + (gpus - 1) * twice + (gpus << 20)
        );
        // Every weight is read by a host unit.
        assert!(bufs
            .iter()
            .all(|&buffer| ls.of.contains(&HostSource::Host { buffer })));
        assert!(ls.slots.iter().all(|&k| matches!(
            pe.events[k].doing,
            Doing::Upload {
                from: UploadFrom::Unit { .. },
                ..
            }
        )));
    }
}

/// The two-GPU load plan with its events and buffers.
fn two() -> (DeploymentData, usize, PlanEvents, Vec<u64>) {
    let (d, q) = load(2);
    let pe = events_of(&d, q, &[]).expect("the events");
    let bufs = buffers(&d, q);
    (d, q, pe, bufs)
}

#[test]
fn a_host_unit_that_reads_no_host_buffer_or_two_is_refused() {
    let (d, q, pe, bufs) = two();
    let ls = sources(&d, q, &pe, &bufs).expect("the sources");
    let k = ls
        .of
        .iter()
        .position(|s| matches!(s, HostSource::Host { .. }))
        .expect("a slice unit");
    let (unit, local) = (pe.events[k].unit, pe.events[k].local);
    let c = d.plans[q].units[unit].contract.0 as usize;
    let mut none = d.clone();
    none.contracts[c].events[local].reads.clear();
    assert_eq!(
        sources(&none, q, &pe, &bufs).err(),
        Some(SourceRefused::ReadsNothing { unit, local })
    );
    let mut other = d.clone();
    let mut view = other.contracts[c].events[local].reads[0].clone();
    let b = view.cells[0].buffer.0;
    view.cells[0].buffer.0 = *bufs.iter().find(|x| **x != b).expect("another weight");
    other.contracts[c].events[local].reads.push(view);
    assert_eq!(
        sources(&other, q, &pe, &bufs).err(),
        Some(SourceRefused::ReadsTwo { unit, local })
    );
}

/// Control: an upload that copies straight from a weight's host buffer, where no host unit staged
/// it, is refused by name. Each of the first three uploads of the one-GPU plan and of the two-GPU
/// plan is changed so.
#[test]
fn an_upload_straight_from_a_weights_buffer_is_refused() {
    for gpus in [1, 2] {
        let (d, q) = load(gpus);
        let pe = events_of(&d, q, &[]).expect("the events");
        let bufs = buffers(&d, q);
        for ev in pe
            .events
            .iter()
            .filter(|e| matches!(e.doing, Doing::Upload { .. }))
            .take(3)
        {
            let Doing::Upload { buffer: slot, .. } = ev.doing else {
                panic!("an upload")
            };
            let mut direct = d.clone();
            let c = direct.plans[q].units[ev.unit].contract.0 as usize;
            let e = &mut direct.contracts[c].events[ev.local];
            e.reads
                .iter_mut()
                .flat_map(|v| &mut v.cells)
                .for_each(|x| x.buffer.0 = bufs[0]);
            for a in &mut e.launches[0].args {
                if let ArgData::Ptr { buffer, .. } = a {
                    if buffer.0 == slot {
                        buffer.0 = bufs[0];
                    }
                }
            }
            let refused = EventsRefused::UploadNotFilled {
                unit: ev.unit,
                local: ev.local,
            };
            assert_eq!(
                events_of(&direct, q, &[]).map(|_| ()),
                Err(refused),
                "{gpus} GPUs"
            );
        }
    }
}
