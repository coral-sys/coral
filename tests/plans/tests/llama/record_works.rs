//! A record's work list (`coral_runtime_execution::session::control::record_works`) over the real
//! Llama 3.1 8B plans: the serving plans, and the load plan on two GPUs cut to one layer's key
//! projection and one norm, with a checkpoint of those two tensors. The projection is split: the
//! host cuts a part for each GPU. The norm is whole on both, so the host copies it to a slot for
//! each GPU.
use coral_plan_ir::each_part::Sequential;
use coral_test_plans::llama::{plans, EIGHT_B};
use coral_simulated_backend::backend::CpuBackend;
use coral_runtime_runner::host_units::{host_units, HostUnits, HostWork, PlanRead};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_runner::runner::event_work::{build_record_event, SessionInput, SideIndices};
use coral_runtime_runner::runner::plan_events::{
    events_of, Doing as PlanDoing, PlanEvent, PlanEvents, PlanOwner, UploadFrom,
};
use coral_runtime_runner::runner::plan_events::sources::{lengths, plan_sources, HostSource};
use coral_runtime_runner::runner::record::runs_at::RunAt;
use coral_runtime_runner::runner::record::{Doing, EventWork, LogOwner};
use coral_runtime_runner::runner::side_indices::{side_indices, IndicesRefused};
use coral_runtime_execution::session::control::inbox_given::check_inbox_given;
use coral_runtime_execution::session::homes::opened::AllocationSourceBytes;
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
use coral_plan_ir::ids::BufferIx;
use coral_runtime_execution::session::control::record_works::{
    check_given, keep_launches, record_works, WorkListError, InvocationParts,
};
use coral_runtime_execution::session::opened::check_startup;
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::either::{EitherUnit, HostKernels};
use coral_kernel_host::fill::{FillKernel, FillUnit};
use coral_kernel_host::contract::HostSliceUnit;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_ir::data::{AssertData, DeploymentData, ViewData};
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_graph_ir::list;
use coral_plan_ir::model::ModelData;
use coral_test_plans::read;
use coral_runtime_plugin::plugin::backend::{DevRange, InvocationFrame};
use coral_runtime_plugin::plugin::host_sources::{HostAddresses, LiveHostSlice};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use crate::names::names_above;
use coral_test_plans::{config, Codecs, Ops};
use std::collections::BTreeSet;
use vstd::prelude::Ghost;

/// The two tensors.
const KEPT: [&str; 2] = [
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.input_layernorm.weight",
];

const HOST: u64 = 0;

type Kernel = HostKernels<HostSliceKernel, FillKernel>;
type Unit = EitherUnit<HostSliceUnit, FillUnit>;

/// The host units of plan `q` on the submitting host's row.
fn units(d: &DeploymentData, q: usize) -> HostUnits<Unit> {
    check_input_bounds(d, &mut 0).expect("indices in bounds");
    host_units::<Ops, Codecs, CpuBackend, _, _>(&KERNEL, d, q, HOST).expect("the host units")
}

const KERNEL: Kernel = HostKernels {
    first: HostSliceKernel,
    second: FillKernel,
};

/// The model with the rows of `KEPT` only.
fn model() -> ModelData {
    let mut m =
        read::model(&Llama31, config(EIGHT_B).expect("a configuration")).expect("the model");
    m.weights
        .retain(|w| KEPT.contains(&w.tensors[0].name.as_str()));
    assert_eq!(m.weights.len(), KEPT.len());
    m
}

/// The two-GPU plans, their load plan cut to the units that load the model's rows and the table
/// blocks.
fn cut(m: &ModelData) -> (DeploymentData, usize) {
    let all = plans(2).expect("the plans");
    let q = all
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .expect("a load plan");
    let mut d = all.deployment.clone();
    let p = &mut d.plans[q];
    let named = |vs: &[ViewData]| -> BTreeSet<u64> {
        vs.iter()
            .flat_map(|v| &v.cells)
            .map(|c| c.buffer.0)
            .collect()
    };
    let mut dropped = BTreeSet::new();
    p.entry.retain(|f| {
        let AssertData::Stores { view, target } = f else {
            panic!("a weight")
        };
        let keep = m.weights.iter().any(|w| w.node.0 == target.node.base.0);
        if !keep {
            dropped.extend(named(std::slice::from_ref(view)));
        }
        keep
    });
    // A unit that reads what a dropped one wrote goes too: the units are in order.
    p.units.retain_mut(|u| {
        u.waits.clear();
        let e = &d.contracts[u.contract.0 as usize].events[0];
        let keep = named(&e.reads).is_disjoint(&dropped);
        if !keep {
            dropped.extend(named(&e.writes));
        }
        keep
    });
    (d, q)
}

/// Bytes of tensor `n`: no two tensors and no two rows alike, and each number finite (its high byte
/// is below 64).
fn bytes(n: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 31 + (i >> 11) + n * 97) % if i % 2 == 0 { 256 } else { 64 }) as u8)
        .collect()
}

/// The checkpoint of the model's rows, with its digest.
fn checkpoint(m: &ModelData) -> (CheckpointFile<Safetensors>, [u8; 32]) {
    let (mut data, mut listed) = (vec![], vec![]);
    for (n, (t, w)) in m
        .weights
        .iter()
        .flat_map(|w| w.tensors.iter().map(move |t| (t, w)))
        .enumerate()
    {
        let from = data.len();
        data.extend(bytes(n, 2 * t.shape.iter().product::<u64>() as usize));
        let (name, dtype, shape) = (&t.name, &w.dtype, &t.shape);
        listed.push(format!(
            r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{from},{}]}}"#,
            data.len()
        ));
    }
    let text = format!("{{{}}}", listed.join(",")).replace(' ', "");
    let header = [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat();
    let pin = file_digest(&[&header[..], &data[..]].concat());
    (
        CheckpointFile::check(header, data, &pin).expect("the file"),
        pin,
    )
}

/// Buffer `b` starts at `(b + 1) << 32` on its device; the parameters are at the end of their
/// ranges.
fn frame(d: &DeploymentData, q: usize) -> InvocationFrame {
    let f = &d.plans[q].frame;
    let device = |b: usize| f.allocs[f.buffers[b].alloc as usize].device;
    InvocationFrame {
        bases: (0..f.buffers.len())
            .map(|b| (b as u64, device(b), (b as u64 + 1) << 32))
            .collect(),
        params: f
            .params
            .iter()
            .enumerate()
            .map(|(i, r)| (i as u64, r.1))
            .collect(),
    }
}

/// The names of a new session.
fn names() -> HostAddresses {
    names_above(0).expect("names").1
}

/// Buffer `b`'s row.
fn row(d: &DeploymentData, q: usize, b: u64) -> u64 {
    let f = &d.plans[q].frame;
    f.allocs[f.buffers[b as usize].alloc as usize].device
}

/// The bytes of each buffer as a session gives them, before they get their names.
fn sources(inboxes: &[(u64, Vec<u8>)]) -> Vec<(u64, AllocationSourceBytes<'_>)> {
    inboxes
        .iter()
        .map(|x| (x.0, AllocationSourceBytes::Inbox(&x.1)))
        .collect()
}

/// Each buffer given lies in `frame` at the name of its bytes.
fn place(frame: &mut InvocationFrame, given: &[(u64, LiveHostSlice<'_>)]) {
    for (b, s) in given {
        if let Some(base) = frame.bases.get_mut(*b as usize) {
            base.2 = s.at().base_addr();
        }
    }
}

/// The inboxes `x`, each under a name.
fn named<'a>(
    n: &mut HostAddresses,
    d: &DeploymentData,
    q: usize,
    x: &'a [(u64, Vec<u8>)],
) -> Vec<(u64, LiveHostSlice<'a>)> {
    x.iter()
        .map(|(b, v)| {
            (
                *b,
                n.name(row(d, q, *b), v, v.len() as u64).expect("a name"),
            )
        })
        .collect()
}

/// The record's list, when `change` changed the frame and the inputs, checked by `see`.
fn listed(
    change: impl Fn(&mut InvocationFrame, &mut Vec<(u64, Vec<u8>)>),
    see: impl Fn(
        &DeploymentData,
        usize,
        &InvocationFrame,
        &[HostSource],
        &HostUnits<Unit>,
        &[(usize, EventWork<'_>)],
    ),
) -> Result<(), (WorkListError, HostSource)> {
    let m = model();
    let (d, q) = cut(&m);
    let (file, pin) = checkpoint(&m);
    let files = [file];
    let opened = check_startup::<Safetensors, list![Bf16, F32, I32, I64, U32], _>(
        &m,
        &d,
        q,
        &files,
        &[pin],
        &Sequential,
    );
    let opened = opened.expect("the load plan is the checkpoint's");
    let events = events_of(&d, q, &[]).expect("the events");
    let from = plan_sources(
        &d,
        q,
        Ghost::assume_new(),
        &events.events,
        &opened.buffers(),
    )
    .expect("the sources");
    let mut frame = frame(&d, q);
    let mut inputs: Vec<_> = from.inputs.iter().map(|b| (*b, vec![0; 1 << 20])).collect();
    change(&mut frame, &mut inputs);
    let hu = units(&d, q);
    let mut n = names();
    let weights = opened.host_bytes(&files, &[pin]).expect("the tensors");
    let tensors: Vec<_> = weights.iter().map(|(b, t)| (*b, t.pinned())).collect();
    let weight = |(b, t): &(u64, _)| {
        (
            *b,
            n.weight(row(&d, q, *b), t, t.bytes().len() as u64)
                .expect("a name"),
        )
    };
    let mut given: Vec<_> = tensors.iter().map(weight).collect();
    given.extend(named(&mut n, &d, q, &inputs));
    place(&mut frame, &given);
    let launches = keep_launches(&d, q, &events).expect("the launches");
    let x = InvocationParts {
        deployment: &d,
        plan: q,
        events: &events,
        launches: &launches,
        read_sources: &from,
        host_buffer_bytes: &given,
        copies: false,
    };
    // The sides: GPUs 1 and 2 are devices 0 and 1, the submitting host is host row 0.
    let map = side_indices(4, &[1, 2], &[HOST]).expect("each id once");
    match record_works::<CpuBackend, _>((&KERNEL, hu.own()), &hu, &x, (&frame, &map), &[]) {
        Ok(ws) => {
            see(&d, q, &frame, &from.of, &hu, ws.own());
            Ok(())
        }
        Err((i, why)) => Err((why, from.of[i])),
    }
}

/// A range as its row, first byte and length.
fn range(r: &DevRange) -> (u64, u64, u64) {
    (r.device_id(), r.base_addr(), r.length())
}

#[test]
fn each_event_has_its_weight_or_the_zeros() {
    let seen = |d: &DeploymentData,
                q: usize,
                frame: &InvocationFrame,
                of: &[HostSource],
                hu: &HostUnits<Unit>,
                ws: &[(usize, EventWork<'_>)]| {
        let m = model();
        let fact = |x: usize| {
            let AssertData::Stores { view, target } = &d.plans[q].entry[x] else {
                panic!("a weight")
            };
            let n = m
                .weights
                .iter()
                .position(|w| w.node.0 == target.node.base.0)
                .expect("a row");
            let b = view.cells[0].buffer.0;
            (
                bytes(
                    n,
                    2 * m.weights[n].tensors[0].shape.iter().product::<u64>() as usize,
                ),
                frame.bases[b as usize],
            )
        };
        let buffer = |f: &AssertData| {
            if let AssertData::Stores { view, .. } = f {
                view.cells[0].buffer.0
            } else {
                u64::MAX
            }
        };
        let stated = |b: u64| d.plans[q].entry.iter().position(|f| buffer(f) == b);
        let (mut parts, mut wholes, mut zeros) = (vec![], vec![], 0);
        for (s, (_, w)) in of.iter().zip(ws) {
            match (s, &w.work) {
                (
                    HostSource::Host { buffer },
                    Doing::Host {
                        dev,
                        unit,
                        from,
                        dst,
                    },
                ) if stated(*buffer).is_some() => {
                    let x = stated(*buffer).expect("a fact");
                    let (whole, (_, row, first)) = fact(x);
                    assert!(from.bytes().to_vec() == whole, "the bytes of fact {x}");
                    assert_eq!(range(&from.at()), (row, first, whole.len() as u64));
                    match &hu.own()[*unit] {
                        EitherUnit::First(u) => {
                            parts.push((*dev, u.slice.runs[0].first, dst.length()))
                        }
                        EitherUnit::Second(_) => wholes.push((*dev, dst.length())),
                    }
                }
                (HostSource::Host { .. }, Doing::Host { from, .. }) => {
                    assert!(from.bytes().to_vec().iter().all(|b| *b == 0));
                    assert!(matches!(w.owner, LogOwner::Host(0)));
                    zeros += 1;
                }
                (HostSource::Nothing, Doing::Upload { fill, .. }) => {
                    assert!(matches!(ws[*fill].1.work, Doing::Host { .. }));
                }
                _ => panic!("event {} of unit {} does something else", w.local, w.unit),
            }
        }
        // The projection, 1,024 rows of 4,096 columns, is split by its rows: each GPU gets 512. As
        // one row of bytes that is the first or the second half.
        let part = 512 * 4096 * 2;
        assert_eq!(
            parts.iter().map(|p| (p.0, p.2)).collect::<Vec<_>>(),
            [(0, part), (1, part)]
        );
        assert_ne!(parts[0].1, parts[1].1);
        // The norm, 4,096 numbers, goes whole to a slot for each GPU.
        assert_eq!(wholes, [(0, 8192), (1, 8192)]);
        assert_eq!(zeros, 2);
    };
    listed(|_, _| (), seen).expect("the work list");
}

#[test]
fn a_source_without_its_bytes_or_its_base_is_refused_at_its_event() {
    let none = |_: &DeploymentData,
                _: usize,
                _: &InvocationFrame,
                _: &[HostSource],
                _: &HostUnits<Unit>,
                _: &[(usize, EventWork<'_>)]| {};
    // No input for a table block; one byte short.
    let (why, at) = listed(|_, inputs| inputs.clear(), none).expect_err("no zeros");
    assert_eq!(
        (why, matches!(at, HostSource::Host { .. })),
        (WorkListError::NoBytes, true)
    );
    let short = |_: &mut InvocationFrame, inputs: &mut Vec<(u64, Vec<u8>)>| {
        inputs[0].1.pop();
    };
    let (why, at) = listed(short, none).expect_err("a byte short");
    assert_eq!(
        (why, matches!(at, HostSource::Host { .. })),
        (WorkListError::NoBytes, true)
    );
    // A frame with no base for any buffer binds no host unit.
    let (why, _) = listed(|f, _| f.bases.clear(), none).expect_err("no bases");
    assert_ne!(why, WorkListError::NoBytes);
}

/// Each plan but the load plan, on one and on two GPUs, with an inbox whose bytes tell their place:
/// a fill gets the bytes at its range, and the slots and outboxes are as long as the copies that
/// use them.
#[test]
fn a_serving_record_fills_its_slots_from_its_inbox() {
    let (mut swapped, mut replayed, mut moved) = (0, 0, 0);
    for gpus in [1, 2] {
        let all = plans(gpus).expect("the plans");
        let d = &all.deployment;
        check_input_bounds(d, &mut 0).expect("indices in bounds");
        let ids: Vec<u64> = (0..d.devices.len() as u64).collect();
        let map = side_indices(ids.len(), &ids, &ids).expect("each id once");
        for q in (0..all.plans.len()).filter(|&q| all.plans[q].role != PlanRole::Load) {
            let reads: Vec<PlanRead> = (HOST..d.devices.len() as u64)
                .filter(|&h| h > gpus)
                .flat_map(|h| exit_reads(d, q, h))
                .collect();
            let events = events_of(d, q, &reads).expect("the events");
            let from =
                plan_sources(d, q, Ghost::assume_new(), &events.events, &[]).expect("the sources");
            let mut frame = frame(d, q);
            let ints: Vec<i64> = frame.params.iter().map(|p| p.1).collect();
            let spans = frame_sizes(&d.plans[q].frame, &ints)
                .expect("the frame's sizes")
                .spans;
            let whole = |b: u64| (spans[b as usize].1 - spans[b as usize].0) as usize;
            let mut inboxes: Vec<_> = from
                .inputs
                .iter()
                .map(|b| (*b, bytes(*b as usize, whole(*b) + 1)))
                .collect();
            // One byte more than the buffer has is refused.
            assert_eq!(
                check_given(&d.plans[q].frame, &ints, &sources(&inboxes)),
                Err(0)
            );
            inboxes.iter_mut().for_each(|x| x.1.truncate(whole(x.0)));
            assert_eq!(
                check_given(&d.plans[q].frame, &ints, &sources(&inboxes)),
                Ok(())
            );
            let mut n = names();
            let given = named(&mut n, d, q, &inboxes);
            place(&mut frame, &given);
            let hu = units(d, q);
            let mut launches = keep_launches(d, q, &events).expect("the launches");
            let list = |launches: &[_]| {
                let x = InvocationParts {
                    deployment: d,
                    plan: q,
                    events: &events,
                    launches,
                    read_sources: &from,
                    host_buffer_bytes: &given,
                    copies: false,
                };
                record_works::<CpuBackend, _>((&KERNEL, hu.own()), &hu, &x, (&frame, &map), &[])
                    .expect("the work list")
            };
            let ws = list(&launches);
            let ws = ws.own();
            assert_eq!(ws.len(), events.events.len(), "an entry an event");
            // A launch's entry, made from what is kept, is the one that `build_record_event` makes
            // at the record's frame.
            let made = |i| {
                build_record_event(d, q, &events, i, (&frame, &map, SessionInput::Nothing))
                    .expect("the event")
            };
            let of: Vec<usize> = (0..ws.len())
                .filter(|&i| matches!(ws[i].1.work, Doing::Launch(_)))
                .collect();
            assert!(
                of.iter().all(|&i| launches[i].is_some()),
                "{gpus} GPUs, plan {q}"
            );
            // Beside the launches the copies are kept whose ends no record moves: all of a step's,
            // not a table record's.
            let copies: Vec<usize> = (0..ws.len())
                .filter(|&i| matches!(ws[i].1.work, Doing::Upload { .. } | Doing::Read { .. }))
                .collect();
            let kept = copies.iter().filter(|&&i| launches[i].is_some()).count();
            assert_eq!(launches.iter().flatten().count(), of.len() + kept);
            if matches!(all.plans[q].role, PlanRole::Serving(_)) {
                assert!(
                    kept > 0 && kept == copies.len(),
                    "{gpus} GPUs, plan {q}: {kept} of {} copies",
                    copies.len()
                );
            }
            moved += copies.len() - kept;
            assert!(
                of.iter().all(|&i| same_launch(&ws[i].1, &made(i))),
                "{gpus} GPUs, plan {q}"
            );
            // The comparison sees an entry that is another event's.
            if let [first, .., last] = of[..] {
                swapped += 1;
                launches.swap(first, last);
                let other = list(&launches);
                let other = other.own();
                assert!(
                    !same_launch(&other[first].1, &made(first))
                        && !same_launch(&other[last].1, &made(last))
                );
            }
            let n = lengths(
                d,
                q,
                Ghost::assume_new(),
                &events.events,
                &from,
                &frame.params,
            )
            .expect("the lengths");
            let (mut slots, mut outboxes, mut fills) = (vec![], vec![], 0);
            for (s, (_, w)) in from.of.iter().zip(ws) {
                match &w.work {
                    Doing::Upload { dst, .. } => slots.push(dst.length()),
                    Doing::Read { src, .. } => outboxes.push(src.length()),
                    Doing::Host { from: got, .. } => {
                        let src = got.at();
                        let HostSource::Host { buffer } = s else {
                            panic!("a host buffer")
                        };
                        let at = (src.base_addr() - frame.bases[*buffer as usize].2) as usize;
                        let whole = &inboxes.iter().find(|x| x.0 == *buffer).expect("an inbox").1;
                        assert!(
                            got.bytes().to_vec() == whole[at..at + src.length() as usize],
                            "the bytes of a fill"
                        );
                        fills += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!(
                (n.slots, n.outboxes),
                (slots, outboxes),
                "{gpus} GPUs, plan {q}"
            );
            assert!(
                fills > 0 && from.outboxes.len() as u64 <= gpus,
                "{gpus} GPUs, plan {q}"
            );
            replayed += usize::from(fills_after_slices(
                (d, q),
                launches_first(&events),
                &hu,
                (&frame, &map),
                &given,
            ));
        }
    }
    assert!(moved > 0, "a table's record moves its copy");
    assert!(
        swapped >= 2 && replayed == swapped,
        "{replayed} plans with their launches first, {swapped} with launches"
    );
}

/// The plan's list with its launches first, each GPU's together, so that every fill and upload
/// comes after them.
fn launches_first(events: &PlanEvents) -> PlanEvents {
    let old = &events.events;
    let mut order: Vec<usize> = (0..old.len()).collect();
    order.sort_by_key(|&i| match (old[i].doing, old[i].owner) {
        (PlanDoing::Launch { .. }, PlanOwner::Device(x)) => x,
        _ => u64::MAX,
    });
    let mut now = vec![0; old.len()];
    order.iter().enumerate().for_each(|(to, &i)| now[i] = to);
    let moved = |i: &usize| {
        let mut e = old[*i];
        match &mut e.doing {
            PlanDoing::Host { feeds, .. } => *feeds = now[*feeds],
            PlanDoing::Upload {
                from: UploadFrom::Unit { event },
                ..
            } => *event = now[*event],
            _ => {}
        }
        e
    };
    PlanEvents {
        events: order.iter().map(moved).collect(),
        reads: vec![],
    }
}

/// **A record whose launches are replayed before its fills and uploads**: the list has no entry of
/// a launch, every other event has the entry that the whole list has, each upload with its fill,
/// and each inbox is found with the unit that reads it. `false`: the plan launches nothing.
fn fills_after_slices(
    (d, q): (&DeploymentData, usize),
    events: PlanEvents,
    hu: &HostUnits<Unit>,
    at: (&InvocationFrame, &SideIndices),
    given: &[(u64, LiveHostSlice<'_>)],
) -> bool {
    let from = plan_sources(d, q, Ghost::assume_new(), &events.events, &[]).expect("the sources");
    let launches = keep_launches(d, q, &events).expect("the launches");
    let x = InvocationParts {
        deployment: d,
        plan: q,
        events: &events,
        launches: &launches,
        read_sources: &from,
        host_buffer_bytes: given,
        copies: false,
    };
    let list = |skip: &[RunAt]| {
        record_works::<CpuBackend, _>((&KERNEL, hu.own()), hu, &x, at, skip).expect("the list")
    };
    let mut slices: Vec<RunAt> = vec![];
    for (i, e) in events
        .events
        .iter()
        .enumerate()
        .filter(|(_, e)| matches!(e.doing, PlanDoing::Launch { .. }))
    {
        let PlanOwner::Device(row) = e.owner else {
            panic!("a launch on a host row")
        };
        let dev = at.1.devices[row as usize].expect("a device");
        match slices.last_mut() {
            Some(a) if a.dev == dev => a.hi = i + 1,
            _ => slices.push(RunAt {
                lo: i,
                hi: i + 1,
                dev,
                graph: 0,
                last: false,
            }),
        }
    }
    let Some(last) = slices.last() else {
        return false;
    };
    let (whole, short) = (list(&[]), list(&slices));
    assert_eq!(
        (short.len(), whole.own().len()),
        (events.events.len(), events.events.len())
    );
    let rest: Vec<_> = whole
        .own()
        .iter()
        .filter(|(_, w)| !matches!(w.work, Doing::Launch(_)))
        .collect();
    assert!(
        rest[0].0 == last.hi,
        "every other event comes after the slices"
    );
    assert_eq!(
        short.own().iter().map(said).collect::<Vec<_>>(),
        rest.into_iter().map(said).collect::<Vec<_>>()
    );
    let mut end = 0;
    let part = |(b, s): &(u64, LiveHostSlice<'_>)| {
        let start = end;
        end += s.bytes().len();
        InboxPart {
            buffer: BufferIx(*b),
            start,
            end,
        }
    };
    let parts: Vec<InboxPart> = given.iter().map(part).collect();
    let found = check_inbox_given(
        &from.of,
        &short,
        at.0,
        &parts,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(found, Ok(()), "plan {q}");
    true
}

/// An entry in words: its index, its event, its row, and what it does.
fn said((i, w): &(usize, EventWork<'_>)) -> String {
    let row = match w.owner {
        LogOwner::Device(s) => format!("device {s}"),
        LogOwner::Host(s) => format!("host {s}"),
    };
    let work = match &w.work {
        Doing::Launch(ls) => format!("{} launches", ls.len()),
        Doing::Upload { dst, fill } => format!("upload to {:?} of fill {fill}", range(dst)),
        Doing::Read { src, dst } => format!("read of {:?} to {:?}", range(src), range(dst)),
        Doing::Keep { src, dst } => format!("keep of {:?} at {:?}", range(src), range(dst)),
        Doing::RestoreCopy { src, dst } => {
            format!("send back of {:?} to {:?}", range(src), range(dst))
        }
        Doing::Host {
            dev,
            unit,
            from,
            dst,
        } => {
            format!(
                "unit {unit} for device {dev}, {:?} to {:?}",
                range(&from.at()),
                range(dst)
            )
        }
    };
    format!("{i}: {}.{} on {row}, {work}", w.unit, w.local)
}

/// Two launch entries are one: the same event on the same row, with the same launches of the plan.
fn same_launch(a: &EventWork<'_>, b: &EventWork<'_>) -> bool {
    let row = |w: &EventWork<'_>| match w.owner {
        LogOwner::Device(s) => (0, s),
        LogOwner::Host(s) => (1, s),
    };
    let (Doing::Launch(x), Doing::Launch(y)) = (&a.work, &b.work) else {
        return false;
    };
    (a.unit, a.local, row(a)) == (b.unit, b.local, row(b)) && std::ptr::eq(*x, *y)
}

#[test]
fn a_launch_out_of_range_is_refused_at_its_event() {
    let all = plans(1).expect("the plans");
    let d = &all.deployment;
    let q = all
        .plans
        .iter()
        .position(|o| o.role != PlanRole::Load)
        .expect("a serving plan");
    let reads: Vec<PlanRead> = (2..d.devices.len() as u64)
        .flat_map(|h| exit_reads(d, q, h))
        .collect();
    let refused = |change: fn(&mut PlanEvent)| {
        let mut events = events_of(d, q, &reads).expect("the events");
        let at = events
            .events
            .iter()
            .rposition(|e| matches!(e.doing, PlanDoing::Launch { .. }))
            .expect("a launch");
        change(&mut events.events[at]);
        keep_launches(d, q, &events).err() == Some(at)
    };
    assert!(!refused(|_| ()));
    assert!(refused(|e| e.unit = usize::MAX));
    assert!(refused(|e| e.local = usize::MAX));
    assert!(refused(|e| e.doing = PlanDoing::Launch {
        lo: 0,
        hi: usize::MAX
    }));
    assert!(refused(|e| e.doing = PlanDoing::Launch { lo: 0, hi: 0 }));
}

/// The host units of row `h` that read an exit fact of plan `q`, as `events_of` takes them.
fn exit_reads(d: &DeploymentData, q: usize, h: u64) -> Vec<PlanRead> {
    let hu = host_units::<Ops, Codecs, CpuBackend, _, _>(&KERNEL, d, q, h).expect("the host units");
    let read = |u| {
        if let Some(HostWork::Read(x)) = hu.work(u) {
            Some((u, x))
        } else {
            None
        }
    };
    (0..d.plans[q].units.len()).filter_map(read).collect()
}

#[test]
fn an_id_twice_or_past_the_table_has_no_row() {
    let map = side_indices(4, &[2, 1], &[0]).expect("each id once");
    assert_eq!(
        (map.devices, map.hosts),
        (
            vec![None, Some(1), Some(0), None],
            vec![Some(0), None, None, None]
        )
    );
    assert_eq!(
        side_indices(4, &[1, 1], &[0]).err(),
        Some(IndicesRefused::Twice)
    );
    assert_eq!(
        side_indices(4, &[1], &[4]).err(),
        Some(IndicesRefused::PastTable)
    );
}
