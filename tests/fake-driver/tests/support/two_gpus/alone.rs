//! **One plan on the fake GPUs without a session** ([`run_alone`]): the deployment is verified and
//! its devices, files and memory open as a session's do, and then the plan's own events go through
//! the engine runner one by one, in the plan's order. For a plan that no session's startup takes
//! yet. No other plan runs, so the weights are not loaded.
use super::memory::{at, give, top, zeros_of, Memory};
use super::Small;
use coral_backend_hip::HipBackend;
use coral_runtime_execution::session::homes::opened::AllocationSourceBytes;
use coral_runtime_runner::host_units::{HostReadContent, PlanRead};
use coral_runtime_runner::runner::event_work::{build_record_event, SessionInput};
use coral_runtime_runner::runner::plan_events::sources::plan_sources;
use coral_runtime_runner::runner::plan_events::{events_of, Doing, PlanEvents};
use coral_runtime_runner::runner::record::{Doing as Work, LogOwner};
use coral_runtime_runner::runner::side_indices::side_indices;
use coral_runtime_runner::runner::sides::{Sides, STEPS};
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_planner_lm::plan::frame::Home;
use coral_plan_ir::data::AssertData;
use coral_plan_devices::host_reads::read_unit_of;
use coral_runtime_plugin::plugin::arena::StartupArena;
use coral_runtime_plugin::plugin::backend::{DeviceMemory, HostKernel, PackIn, Waits};
use coral_runtime_plugin::plugin::open::OpenedDevices;
use vstd::prelude::{Ghost, Tracked};

/// Whatever a device waits for: the fake GPUs do each call as it comes.
fn none<'t>() -> Waits<'t, HipBackend> {
    Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    }
}

/// **Runs plan `p` once**: `given` has the bytes of leaves and tables, each by its home; what it
/// leaves out is zeros. How many events it had.
///
/// # Errors
/// What refused it, and at which event.
pub fn run_alone(small: &Small, p: usize, given: &[(Home, &[u8])]) -> Result<usize, String> {
    let d = small.data();
    let load = small.load()?;
    let verified = small.verified()?;
    let opened = OpenedDevices::open(&verified, small.openers(60)?)
        .map_err(|e| format!("the GPUs: {e:?}"))?;
    let parts = opened.into_parts();
    // The host buffers of the weights, which the entry facts of the load plan name.
    let files: Vec<u64> = d.plans[load].entry.iter().filter_map(in_file).collect();
    let events = |q: usize| {
        events_of(d, q, &reads_of(small, q)).map_err(|e| format!("plan {q}'s events: {e:?}"))
    };
    let events = (0..d.plans.len())
        .map(events)
        .collect::<Result<Vec<PlanEvents>, _>>()?;
    let sources = events.iter().enumerate().map(|(q, evs)| {
        let weights = if q == load { files.clone() } else { vec![] };
        plan_sources(d, q, Ghost::assume_new(), &evs.events, &weights)
            .map_err(|e| format!("plan {q}'s sources: {e:?}"))
    });
    let sources = sources.collect::<Result<Vec<_>, _>>()?;
    let arena = StartupArena::new(
        parts.session,
        (parts.devs, parts.comms),
        parts.hosts,
        1 << 40,
        Ghost::assume_new(),
    );
    let plans: Vec<_> = events.iter().zip(&sources).collect();
    let memory = give::<HipBackend>(
        small,
        arena.map_err(|e| format!("the arena: {e:?}"))?,
        &plans,
    )?;
    let Memory {
        devs,
        comms: _comms,
        hosts,
        sealed,
        mut names,
        mut homes,
        mut sets,
    } = memory;
    let mut sides = Sides::new(devs, hosts, sealed);

    let mut blocks: Vec<(u64, Vec<u8>)> = sources[p]
        .inputs
        .iter()
        .map(|b| (*b, zeros_of(d, p, at(*b))))
        .collect();
    for (home, bytes) in given {
        let staged = small.plans().plans[p]
            .staged
            .iter()
            .find(|(_, h, _, _)| h == home);
        let place = staged.and_then(|(_, _, b, from)| {
            let (_, block) = blocks.iter_mut().find(|(x, _)| *x == b.0)?;
            block.get_mut(at(*from)..)?.get_mut(..bytes.len())
        });
        place
            .ok_or(format!("{home:?}: no place for {} bytes", bytes.len()))?
            .copy_from_slice(bytes);
    }
    let brought: Vec<_> = blocks
        .iter()
        .map(|(b, bytes)| (*b, AllocationSourceBytes::Inbox(bytes)))
        .collect();
    let (mut frame, named) = homes
        .record_frame(&mut names, d, p, &top(d, p), &brought)
        .map_err(|e| format!("the frame: {e:?}"))?;
    let mut set = sets[p].pop().ok_or("no slots")?;
    for x in set.slots.iter().chain(&set.outboxes) {
        frame.bases[x.buffer].2 = x.base;
    }
    let map = side_indices(d.devices.len(), &sides.device_ids(), &sides.host_ids())
        .map_err(|e| format!("rows: {e:?}"))?;

    let kernels = HostKernels {
        first: HostSliceKernel,
        second: FillKernel,
    };
    let evs = &events[p];
    // The fills and the uploads take the plan's slots in one order.
    let (mut filled, mut sent) = (0, 0);
    for (k, ev) in evs.events.iter().enumerate() {
        let item = |extra| {
            build_record_event(d, p, evs, k, (&frame, &map, extra))
                .map_err(|e| format!("event {k}: {e:?}"))
        };
        match ev.doing {
            Doing::Host { .. } => {
                let contract = &d.contracts[at(d.plans[p].units[ev.unit].contract.0)];
                let unit =
                    <_ as HostKernel<HipBackend>>::unit_of(&kernels, contract, &d.plans[p].frame);
                let unit = unit.ok_or(format!("event {k}: no host kernel claims it"))?;
                let to = set
                    .slots
                    .get_mut(filled)
                    .ok_or(format!("event {k}: no slot is left"))?;
                let slot = to
                    .slot
                    .take()
                    .ok_or(format!("event {k}: its slot is out"))?;
                // Every rank's fill reads the one block that the record brings.
                let from = named.first().ok_or("the record brings nothing")?.1;
                let work = item(SessionInput::Host {
                    unit: 0,
                    from,
                    dst: HipBackend::slot_range(&slot),
                })?;
                let (Work::Host { dev, from, .. }, LogOwner::Host(j)) = (work.work, work.owner)
                else {
                    return Err(format!("event {k}: no host work"));
                };
                let ghosts = (Ghost::assume_new(), Ghost::assume_new());
                let (_done, slot) = sides.host_unit(
                    (dev, j),
                    (&kernels, &unit),
                    ghosts,
                    from,
                    slot,
                    Tracked::assume_new(),
                );
                to.slot = Some(slot);
                filled += 1;
            }
            Doing::Upload { .. } => {
                let of = set
                    .slots
                    .get_mut(sent)
                    .ok_or(format!("event {k}: no slot is left"))?;
                let slot = of
                    .slot
                    .take()
                    .ok_or(format!("event {k}: its slot is out"))?;
                let work = item(SessionInput::Slot {
                    from: HipBackend::slot_range(&slot),
                })?;
                let (Work::Upload { dst, .. }, LogOwner::Device(s)) = (work.work, work.owner)
                else {
                    return Err(format!("event {k}: no upload"));
                };
                sides
                    .upload(STEPS, s, Ghost::assume_new(), slot, &dst, none())
                    .map_err(|(f, _)| format!("event {k}: {f:?}"))?;
                sent += 1;
            }
            Doing::Launch { .. } => {
                let work = item(SessionInput::Nothing)?;
                let (Work::Launch(launches), LogOwner::Device(s)) = (work.work, work.owner) else {
                    return Err(format!("event {k}: no launch"));
                };
                let pack = PackIn {
                    launches,
                    frame: &frame,
                };
                sides
                    .launch(s, Ghost::assume_new(), &pack, false, none())
                    .map_err(|f| format!("event {k}: {f:?}"))?;
            }
            Doing::Read { .. } => {
                return Err(format!("event {k}: a plan that gives the host something"))
            }
        }
    }
    Ok(evs.events.len())
}

/// The host buffer that a fact finds a weight in.
fn in_file(fact: &AssertData) -> Option<u64> {
    match fact {
        AssertData::Stores { view, .. } => view.cells.first().map(|c| c.buffer.0),
        _ => None,
    }
}

/// The host's reads of plan `q`'s outputs, as the check of host reads finds them.
fn reads_of(small: &Small, q: usize) -> Vec<PlanRead> {
    let d = small.data();
    let of = |(x, a): (usize, &AssertData)| match a {
        AssertData::Stores { view, .. } => {
            read_unit_of(d, q, view, &mut 0).map(|(u, _)| (u, HostReadContent::Fact(x)))
        }
        _ => None,
    };
    d.plans[q].exit.iter().enumerate().filter_map(of).collect()
}
