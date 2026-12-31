//! **The memory of a run on the fake GPUs**: which pieces the plans ask for ([`Small::homes`]), and
//! each of them given by the session's arena, with the staging slots and outboxes of every record
//! that may be on the way.
use super::run::FLIGHT;
use super::Small;
use coral_runtime_execution::session::homes::kept::Ragged;
use coral_runtime_execution::session::homes::opened::SessionAllocations;
use coral_runtime_execution::session::homes::{AllocationRangeKind, AllocationRange};
use coral_runtime_runner::runner::plan_events::sources::{lengths, PlanSources};
use coral_runtime_runner::runner::plan_events::{PlanEvents, PlanOwner};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{
    AllocData, ArgData, AssertData, DeploymentData, EventData, LinearData, VarData, ViewData,
};
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_runtime_plugin::plugin::arena::{Frozen, StartupArena, SealedArena};
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::host::HostSide;
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_test_plans::homes::shared_allocation_ranges;
use std::collections::btree_map::{BTreeMap, Entry};
use vstd::prelude::Ghost;

/// A piece of memory that the plans ask for: a `AllocationRange` before it has an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    /// Its row of the device table.
    pub device: u64,
    /// The bytes of the largest allocation in it, over all plans, each parameter at the top of its
    /// range.
    pub size: u64,
    /// What it is for.
    pub kind: AllocationRangeKind,
}

impl Small {
    /// **The pieces of memory that the plans ask for**, and which one each allocation of each plan
    /// is (`SessionAllocations::open` takes both, once each piece has an address). Allocations that
    /// several plans number and size alike are one piece
    /// (`coral_test_plans::homes::shared_allocation_ranges`); on a host row a plan has pieces of
    /// its own.
    ///
    /// # Errors
    /// The deployment has no load plan.
    pub fn homes(&self) -> Result<(Vec<Piece>, Ragged<usize>), String> {
        let (d, load, of) = (
            self.data(),
            self.load()?,
            shared_allocation_ranges(self.data()),
        );
        let mut pieces: BTreeMap<usize, Piece> = BTreeMap::new();
        for (p, plan) in d.plans.iter().enumerate() {
            let (ps, kinds) = (top(d, p), host_kinds(self, p, p == load));
            for ((a, x), home) in plan.frame.allocs.iter().enumerate().zip(of.row(p)) {
                let size = size(x, &ps);
                let kind = kinds
                    .get(&a)
                    .copied()
                    .unwrap_or(AllocationRangeKind::Memory);
                let piece = pieces.entry(*home).or_insert(Piece {
                    device: x.device,
                    size,
                    kind,
                });
                piece.size = piece.size.max(size);
            }
        }
        // `shared_allocation_ranges` numbers them from 0 on, each used by some allocation.
        Ok((pieces.into_values().collect(), of))
    }
}

/// What each allocation of plan `p` on a host row is for, by what the plan's units do with it: a
/// GPU copies out of a slot and into an outbox. What is left holds what a record brings, or a
/// weight where an entry fact of the load plan finds one there.
fn host_kinds(small: &Small, p: usize, load: bool) -> BTreeMap<usize, AllocationRangeKind> {
    let (d, gpus) = (small.data(), small.gpus());
    let f = &d.plans[p].frame;
    let on_host = |b: u64| {
        Some(at(f.buffers.get(at(b))?.alloc)).filter(|a| !gpus.contains(&f.allocs[*a].device))
    };
    let stored = |v: &ViewData| {
        v.cells
            .iter()
            .filter_map(|c| on_host(c.buffer.0))
            .collect::<Vec<_>>()
    };
    let mut out = BTreeMap::new();
    let events = d.plans[p]
        .units
        .iter()
        .flat_map(|u| &d.contracts[at(u.contract.0)].events);
    for l in events
        .flat_map(|e| &e.launches)
        .filter(|l| gpus.contains(&l.device))
    {
        for (arg, kind) in l
            .args
            .iter()
            .zip([AllocationRangeKind::Slot, AllocationRangeKind::Outbox])
        {
            if let ArgData::Ptr { buffer, .. } = arg {
                if let Some(a) = on_host(buffer.0) {
                    out.insert(a, kind);
                }
            }
        }
    }
    for fact in d.plans[p].entry.iter().filter(|_| load) {
        if let AssertData::Stores { view, .. } = fact {
            stored(view)
                .into_iter()
                .for_each(|a| _ = out.entry(a).or_insert(AllocationRangeKind::Weight));
        }
    }
    for (a, x) in f
        .allocs
        .iter()
        .enumerate()
        .filter(|(_, x)| !gpus.contains(&x.device))
    {
        let _source = (x.device, out.entry(a).or_insert(AllocationRangeKind::Inbox));
    }
    out
}

/// A staging slot or an outbox: whose copies use it, the buffer of the plan's frame that lies in
/// it, and the memory.
pub(super) struct Copy<S> {
    pub(super) dev: usize,
    pub(super) buffer: usize,
    pub(super) base: u64,
    pub(super) slot: Option<S>,
}

/// The slots and outboxes of one record, in the order of the plan's copies.
pub(super) struct RecordSlots<S> {
    pub(super) slots: Vec<Copy<S>>,
    pub(super) outboxes: Vec<Copy<S>>,
}

/// A run's memory, all given.
pub(super) struct Memory<B: Backend> {
    pub(super) devs: Vec<B>,
    pub(super) comms: SealedCommunicators<B>,
    pub(super) hosts: Vec<HostSide>,
    pub(super) sealed: SealedArena,
    pub(super) names: HostAddresses,
    pub(super) homes: SessionAllocations,
    /// Each plan's, for the records that may be on the way.
    pub(super) sets: Vec<Vec<RecordSlots<B::Slot>>>,
}

/// **Gives every piece its memory**: a buffer for each on a GPU; for each copy of a plan between a
/// GPU and the host, slots or outboxes for [`FLIGHT`] records (one for the load plan), the first of
/// them its piece's home; and addresses above all those for what a record brings. `plans` has each
/// plan's events and sources.
pub(super) fn give<B: Backend>(
    small: &Small,
    mut arena: StartupArena<B>,
    plans: &[(&PlanEvents, &PlanSources)],
) -> Result<Memory<B>, String> {
    let (d, load) = (small.data(), small.load()?);
    let (pieces, of) = small.homes()?;
    let mut list: BTreeMap<usize, AllocationRange> = BTreeMap::new();
    for (i, x) in pieces.iter().enumerate() {
        let Some(dev) = small.gpus().iter().position(|g| *g == x.device) else {
            continue;
        };
        // A product that needs no workspace has one of no byte, and a GPU gives no memory of no
        // byte.
        let (next, r) = arena
            .buffer(dev, x.size.max(256), 0)
            .map_err(|e| format!("piece {i}, {x:?}: {e:?}"))?;
        arena = next;
        list.insert(
            i,
            AllocationRange {
                device: x.device,
                first: r.base_addr(),
                size: r.length(),
                kind: x.kind,
            },
        );
    }
    let mut sets = vec![];
    for (p, (evs, src)) in plans.iter().enumerate() {
        let alloc = |b: usize| at(d.plans[p].frame.buffers[b].alloc);
        let copies = [
            copies(small, p, evs, &src.slots, false)?,
            copies(small, p, evs, &src.outboxes, true)?,
        ];
        let ps: Vec<(u64, i64)> = (0..).zip(top(d, p)).collect();
        let n = lengths(d, p, Ghost::assume_new(), &evs.events, src, &ps)
            .map_err(|i| format!("event {i} of plan {p} copies nothing"))?;
        let mut each = vec![];
        for _ in 0..if p == load { 1 } else { FLIGHT } {
            let mut made = [vec![], vec![]];
            for ((to, copies), lens) in made.iter_mut().zip(&copies).zip([&n.slots, &n.outboxes]) {
                for ((dev, buffer), len) in copies.iter().zip(lens) {
                    let (home, row) = (
                        of.row(p)[alloc(*buffer)],
                        d.plans[p].frame.allocs[alloc(*buffer)].device,
                    );
                    let (next, slot) = arena
                        .slot(*dev, row, *len, false)
                        .map_err(|e| format!("a slot of plan {p}: {e:?}"))?;
                    arena = next;
                    let base = B::slot_range(&slot).base_addr();
                    let kind = pieces[home].kind;
                    list.entry(home).or_insert(AllocationRange {
                        device: row,
                        first: base,
                        size: *len,
                        kind,
                    });
                    to.push(Copy {
                        dev: *dev,
                        buffer: *buffer,
                        base,
                        slot: Some(slot),
                    });
                }
            }
            let [slots, outboxes] = made;
            each.push(RecordSlots { slots, outboxes });
        }
        sets.push(each);
    }
    let Frozen {
        devs,
        comms,
        hosts,
        sealed,
        mut names,
    } = arena
        .freeze(false)
        .map_err(|e| format!("the arena: {e:?}"))?;
    for (i, x) in pieces.iter().enumerate() {
        if let Entry::Vacant(e) = list.entry(i) {
            if !matches!(
                x.kind,
                AllocationRangeKind::Inbox | AllocationRangeKind::Weight
            ) {
                return Err(format!(
                    "piece {i} is {x:?}, and no copy of its plan uses it"
                ));
            }
            let first = names
                .reserve(x.size)
                .ok_or("no address is left for what a record brings")?;
            e.insert(AllocationRange {
                device: x.device,
                first,
                size: x.size,
                kind: x.kind,
            });
        }
    }
    let homes = SessionAllocations::open(d, list.into_values().collect(), of, &names, 1)
        .map_err(|e| format!("the homes: {e:?}"))?;
    Ok(Memory {
        devs,
        comms,
        hosts,
        sealed,
        names,
        homes,
        sets,
    })
}

pub(super) fn at(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// The value of `l` at the parameters `ps`.
fn value(l: &LinearData, ps: &[i64]) -> i64 {
    let term = |(k, v): &(i64, VarData)| match v {
        VarData::Param(p) => k * ps.get(at(p.0)).copied().unwrap_or(0),
        _ => 0,
    };
    l.constant + l.terms.iter().map(term).sum::<i64>()
}

/// Each parameter of plan `p` at the top of its range.
pub(super) fn top(d: &DeploymentData, p: usize) -> Vec<i64> {
    d.plans[p].frame.params.iter().map(|r| r.1).collect()
}

pub(super) fn event(d: &DeploymentData, p: usize, unit: usize, local: usize) -> &EventData {
    &d.contracts[at(d.plans[p].units[unit].contract.0)].events[local]
}

/// Argument `i` of a copy: the buffer it points at, from its first byte on.
fn pointed(e: &EventData, i: usize) -> Result<usize, String> {
    match e.launches.first().and_then(|l| l.args.get(i)) {
        Some(ArgData::Ptr { buffer, offset })
            if offset.linear.constant == 0
                && offset.linear.terms.is_empty()
                && offset.words.is_empty() =>
        {
            Ok(at(buffer.0))
        }
        _ => Err(format!(
            "a copy whose argument {i} is not the start of a buffer"
        )),
    }
}

/// The copies of plan `p` that take a slot (`reads` false) or an outbox, in order: the GPU and the
/// host buffer of each.
fn copies(
    small: &Small,
    p: usize,
    evs: &PlanEvents,
    of: &[usize],
    reads: bool,
) -> Result<Vec<(usize, usize)>, String> {
    let one = |i: &usize| {
        let ev = &evs.events[*i];
        let PlanOwner::Device(row) = ev.owner else {
            return Err(format!("event {i} of plan {p} copies on a host"));
        };
        let dev = small
            .gpus()
            .iter()
            .position(|g| *g == row)
            .ok_or(format!("row {row} is no GPU"))?;
        Ok((
            dev,
            pointed(
                event(small.data(), p, ev.unit, ev.local),
                usize::from(reads),
            )?,
        ))
    };
    of.iter().map(one).collect()
}

/// The bytes of allocation `x` at the parameters `ps`.
fn size(x: &AllocData, ps: &[i64]) -> u64 {
    x.tiles
        .iter()
        .map(|t| u64::try_from(value(t, ps)).unwrap_or(0))
        .sum()
}

/// Zeros for buffer `b` of plan `p`.
pub(super) fn zeros_of(d: &DeploymentData, p: usize, b: usize) -> Vec<u8> {
    let f = &d.plans[p].frame;
    let x = &f.buffers[b];
    let tiles = &f.allocs[at(x.alloc)].tiles[at(x.first)..at(x.first + x.count)];
    vec![
        0;
        tiles
            .iter()
            .map(|t| at(u64::try_from(value(t, &top(d, p))).unwrap_or(0)))
            .sum()
    ]
}

/// The rows that a plan of the role `r` writes of the block table. `None`: it writes none.
pub(super) fn update_rows(r: &PlanRole) -> Option<usize> {
    match r {
        PlanRole::Update { rows, .. } => Some(at(*rows)),
        _ => None,
    }
}

/// The entries of one row of the block table: the words that an update of one row brings.
pub(super) fn table_width(small: &Small, sources: &[PlanSources]) -> Result<usize, String> {
    let p = small
        .plans()
        .plans
        .iter()
        .position(|p| update_rows(&p.role) == Some(1))
        .ok_or("no update of one row")?;
    let inbox = sources[p]
        .inputs
        .first()
        .ok_or("an update that brings nothing")?;
    Ok(zeros_of(small.data(), p, at(*inbox)).len() / 4)
}
