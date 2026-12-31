//! **A deployment's records up to their work lists**, for a test that has the plans as data and the
//! session's memory as a table ([`Memory`]): the homes through the check at open, then for each
//! record its frame, a name for each source and what every event does (`record_works`). Two things
//! that no check at open decides are checked here: that there are enough slots and outboxes, and
//! that each upload reads what its own fill left (`uploads_fit`). No device is opened and nothing
//! runs.
use coral_simulated_backend::backend::CpuBackend;
use coral_runtime_execution::session::control::record_works::{
    keep_launches, record_works, InvocationParts,
};
use coral_runtime_execution::session::homes::kept::Ragged;
use coral_runtime_execution::session::homes::opened::{AllocationSourceBytes, SessionAllocations};
use coral_runtime_execution::session::homes::{AllocationRangeKind, AllocationRange};
use coral_runtime_runner::host_units::{host_units, HostWork};
use coral_runtime_runner::runner::plan_events::{events_of, Doing as Copies, PlanOwner};
use coral_runtime_runner::runner::plan_events::sources::{lengths, plan_sources};
use coral_runtime_runner::runner::record::{Doing, EventWork, LogOwner};
use coral_runtime_runner::runner::side_indices::side_indices;
use coral_plan_ir::data::{DeploymentData, DeviceKindData};
use coral_plan_ir::plugin::codec::CodecList;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::backend::{DevRange, HostKernelIn};
use names::names_above;
use std::collections::{BTreeMap, BTreeSet};
use vstd::prelude::Ghost;

#[path = "names.rs"]
mod names;

/// The memory of a session at its open.
pub struct Memory {
    /// Every home: its row, first byte, bytes and kind.
    pub homes: Vec<(u64, u64, u64, AllocationRangeKind)>,
    /// For each plan, the home of each allocation.
    pub of: Vec<Vec<usize>>,
    /// The last address that the session gave out: the names of the records' sources start one past
    /// it.
    pub end: u64,
    /// How many records may be on their way at once.
    pub depth: usize,
}

/// A record: its plan, its parameters and the bytes of its host sources by buffer.
pub struct Record<'a> {
    pub plan: usize,
    pub ints: Vec<i64>,
    pub given: Vec<(u64, AllocationSourceBytes<'a>)>,
}

/// The load plan and the buffers of its weights' facts.
pub type Load<'a> = (usize, &'a [u64]);

fn range(r: &DevRange) -> String {
    format!(
        "row {} at {}, {} bytes",
        r.device_id(),
        r.base_addr(),
        r.length()
    )
}

/// Event `i` of a list in words: its unit, the log its entry goes to and what it does.
fn said(w: &EventWork<'_>) -> String {
    let log = match w.owner {
        LogOwner::Device(d) => format!("device {d}"),
        LogOwner::Host(h) => format!("host row {h}"),
    };
    let does = match &w.work {
        Doing::Launch(ls) => format!(
            "launch of kernel {}{}",
            ls[0].kernel,
            if ls.len() > 1 { ", a part" } else { "" }
        ),
        Doing::Upload { dst, fill } => {
            format!("upload of what event {fill} filled to {}", range(dst))
        }
        Doing::Read { src, dst } => format!("copy {} to {}", range(src), range(dst)),
        Doing::Keep { src, dst } => format!("keep {} at {}", range(src), range(dst)),
        Doing::RestoreCopy { src, dst } => format!("send {} back to {}", range(src), range(dst)),
        Doing::Host { from, dst, .. } => format!("fill {} to {}", range(&from.at()), range(dst)),
    };
    format!("unit {}, {log}: {does}", w.unit)
}

/// Each upload of `ws` reads what its own fill left: the fill is an earlier host unit for the same
/// device, as long, with no other fill for that device and no other upload on it between.
fn uploads_fit(ws: &[&EventWork<'_>]) -> Result<(), String> {
    let fills = |j: usize, on: usize| matches!(&ws[j].work, Doing::Host { dev, .. } if *dev == on);
    let uploads = |j: usize, on: usize| matches!((&ws[j].work, ws[j].owner), (Doing::Upload { .. }, LogOwner::Device(e)) if e == on);
    for (i, w) in ws.iter().enumerate() {
        let (Doing::Upload { dst, fill }, LogOwner::Device(on)) = (&w.work, w.owner) else {
            continue;
        };
        let whole = *fill < i
            && matches!(&ws[*fill].work, Doing::Host { dst: slot, .. } if slot.length() == dst.length())
            && fills(*fill, on);
        if !whole || (fill + 1..i).any(|j| fills(j, on) || uploads(j, on)) {
            return Err(format!(
                "works_fit: upload {i} does not read what fill {fill} left"
            ));
        }
    }
    Ok(())
}

/// **The records, one after another, each up to its work list**: a line for each event. Refused:
/// the first check that does not hold, in words.
pub fn listed<O: OpList, C: CodecList, I, K: HostKernelIn<CpuBackend, O, C, I>>(
    k: &K,
    d: &DeploymentData,
    (load, weights): Load<'_>,
    memory: &Memory,
    records: &[Record<'_>],
) -> Result<Vec<Vec<String>>, String> {
    let home =
        |&(device, first, size, kind): &(u64, u64, u64, AllocationRangeKind)| AllocationRange {
            device,
            first,
            size,
            kind,
        };
    let mut of = Ragged::new();
    memory.of.iter().for_each(|row| of.push_row(row));
    let (_, mut names) = names_above(memory.end).ok_or("no names")?;
    let homes = SessionAllocations::open(d, memory.homes.iter().map(home).collect(), of, &names, 1);
    let mut homes = homes.map_err(|e| format!("the homes: {e:?}"))?;
    let rows = |host: bool| -> Vec<u64> {
        let is = |i: &u64| matches!(d.devices[*i as usize].kind, DeviceKindData::Host) == host;
        (0..d.devices.len() as u64).filter(is).collect()
    };
    let (hosts, devices) = (rows(true), rows(false));
    let map =
        side_indices(d.devices.len(), &devices, &hosts).map_err(|e| format!("the rows: {e:?}"))?;

    // What each plan does, the slots and outboxes that a record of it takes, by device and length,
    // and which device a home serves.
    let (mut plans, mut takes) = (vec![], vec![]);
    let mut serves: BTreeMap<usize, BTreeSet<u64>> = BTreeMap::new();
    for q in 0..d.plans.len() {
        let mut reads = vec![];
        for h in &hosts {
            let hu = host_units::<O, C, CpuBackend, I, K>(k, d, q, *h);
            let hu = hu.map_err(|e| format!("plan {q}, the host units of row {h}: {e:?}"))?;
            let read = |u| {
                if let Some(HostWork::Read(x)) = hu.work(u) {
                    Some((u, x))
                } else {
                    None
                }
            };
            reads.extend((0..d.plans[q].units.len()).filter_map(read));
        }
        let evs = events_of(d, q, &reads).map_err(|e| format!("plan {q}, the events: {e:?}"))?;
        let bufs = if q == load { weights } else { &[] };
        let from = plan_sources(d, q, Ghost::assume_new(), &evs.events, bufs);
        let from = from.map_err(|e| format!("plan {q}, the sources: {e:?}"))?;
        let ps: Vec<(u64, i64)> = (0..)
            .zip(d.plans[q].frame.params.iter().map(|r| r.1))
            .collect();
        let n = lengths(d, q, Ghost::assume_new(), &evs.events, &from, &ps);
        let n = n.map_err(|e| format!("plan {q}: event {e} copies nothing"))?;
        let mut count: BTreeMap<(bool, u64, u64), usize> = BTreeMap::new();
        let staged = from.slots.iter().zip(&n.slots).map(|x| (false, x));
        for (back, (i, len)) in
            staged.chain(from.outboxes.iter().zip(&n.outboxes).map(|x| (true, x)))
        {
            let e = &evs.events[*i];
            let (PlanOwner::Device(x), Copies::Upload { buffer, .. } | Copies::Read { buffer }) =
                (e.owner, e.doing)
            else {
                return Err(format!("plan {q}: event {i} is no copy of a device"));
            };
            *count.entry((back, x, *len)).or_default() += 1;
            let home = memory.of[q][d.plans[q].frame.buffers[buffer as usize].alloc as usize];
            serves.entry(home).or_default().insert(x);
        }
        takes.push(count);
        plans.push((evs, from));
    }

    // Before the load, on each device: for each other plan `depth` groups of slots with the load's
    // own, and one group more of outboxes. A home that no plan names, a second outbox, counts for
    // every device.
    let mine = |h: usize, x: u64| serves.get(&h).is_none_or(|on| on.contains(&x));
    for q in (0..d.plans.len()).filter(|q| *q != load) {
        for key in takes[q].keys().chain(takes[load].keys()) {
            let (back, x, len) = *key;
            let kind = if back {
                AllocationRangeKind::Outbox
            } else {
                AllocationRangeKind::Slot
            };
            let has = (0..)
                .zip(&memory.homes)
                .filter(|(i, h)| h.3 == kind && h.2 == len && mine(*i, x))
                .count();
            let of = |p: usize| takes[p].get(key).copied().unwrap_or(0);
            let needs = if back {
                (memory.depth + 1) * of(q)
            } else {
                memory.depth * of(q) + of(load)
            };
            if has < needs {
                return Err(format!(
                    "slots_enough: plan {q}, {kind:?} of {len} bytes for row {x}: has {has}, needs {needs}"
                ));
            }
        }
    }

    let mut all = vec![];
    for (r, x) in records.iter().enumerate() {
        let (q, (evs, from)) = (x.plan, &plans[x.plan]);
        let framed = homes.record_frame(&mut names, d, q, &x.ints, &x.given);
        let (frame, given) = framed.map_err(|e| format!("record {r}, its frame: {e:?}"))?;
        let launches =
            keep_launches(d, q, evs).map_err(|e| format!("record {r}, the launch of event {e}"))?;
        let hu = host_units::<O, C, CpuBackend, I, K>(k, d, q, hosts[0])
            .map_err(|e| format!("{e:?}"))?;
        let parts = InvocationParts {
            deployment: d,
            plan: q,
            events: evs,
            launches: &launches,
            read_sources: from,
            host_buffer_bytes: &given,
            copies: false,
        };
        let ws = record_works::<CpuBackend, K>((k, hu.own()), &hu, &parts, (&frame, &map), &[]);
        let ws = ws.map_err(|(i, why)| format!("record {r}, event {i}: {why:?}"))?;
        let ws: Vec<_> = ws.own().iter().map(|(_, w)| w).collect();
        uploads_fit(&ws).map_err(|e| format!("record {r}: {e}"))?;
        all.push(ws.into_iter().map(said).collect());
    }
    Ok(all)
}
