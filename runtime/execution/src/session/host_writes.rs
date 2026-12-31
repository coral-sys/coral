//! **Where the session puts memory, and the check at startup that no written buffer has its home in
//! a source.**
//!
//! [`SessionPlaces`] names what the facts read: each plan's data, each record's homes, the homes of
//! each plan's allocations, the host memory made at open (`mem`: homes on hosts, slots,
//! outboxes) and where the names of inboxes and weights begin.
//! - `records_placed`: each record's arguments place its plan's buffers over that record's homes
//!   (`frame_of`).
//! - `written_ranges_listed`: a written host buffer is inside a range of `mem` in every record.
//! - `src_outside`: every source byte is on a host, not below the first inbox name.
//!
//! From these, `lemma_writes_miss` gives `writes_miss_any`: no event of any record writes a source
//! byte. A host byte that an event may store is in a buffer that it writes
//! (`host_bytes_in_buffers`), that buffer's home is in `mem`, and `mem` ends below the inbox names
//! (`allocation_ranges_below`).
//!
//! Verified startup contributes [`check_sources_unwritten`] to `written_ranges_listed`: no buffer
//! that an event of a plan writes, the load plan included, has its allocation in a home that the
//! list marks as an inbox or a weight (`sources_unwritten`). No proof reads the mark:
//! `written_ranges_listed` itself follows from the homes being inside `mem`. The record writer
//! contributes the rest with `frame_of`: each such home is in `mem` in every record, and a slot is
//! always one made at open.
//!
//! `placed` states the converse: a host buffer that its plan never writes has its home in an inbox
//! or a weight.
pub mod placed;

use super::homes::{kind_is_source, AllocationRange};
#[cfg(verus_keep_ghost)]
use super::homes::{allocation_bytes, allocation_ranges_ok, is_source, lemma_in_home, placed};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::writes_miss_any;
#[cfg(verus_keep_ghost)]
use super::inbox_names::allocation_ranges_below;
use coral_collections::ragged::Ragged;
use coral_plan_ir::data::{ContractData, DeploymentData, EventData, FrameData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{cells_den, views_den};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{host_byte_in_buffer, host_bytes_in_buffers, kept_source};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **Where the session puts host memory**, as the facts below read it: the plan data `frames[q]` of
/// each plan, the homes `invocation_homes(k)` of each record and the allocation homes `ats(q)` of
/// each plan (which `frame_of` reads); `mem`, the homes on hosts, the slots and the outboxes; and
/// `start`, where the inbox names begin.
pub ghost struct SessionPlaces {
    /// The plan data of each plan, by plan.
    pub frames: Seq<FrameData>,
    /// The homes of each record, by record (a record's inbox and slots are its own).
    pub invocation_homes: spec_fn(int) -> Seq<AllocationRange>,
    /// The home of each allocation, by plan.
    pub allocation_homes: spec_fn(int) -> Seq<usize>,
    /// The homes on hosts that are neither an inbox nor a weight, with the slots and the
    /// outboxes, made at open.
    pub host_homes: Seq<AllocationRange>,
    /// Where the inbox names begin.
    pub start: int,
}

/// Some event of plan `q` writes buffer `b`.
#[verifier::opaque]
pub open spec fn buffer_written(d: Deployment, q: nat, b: BufferId) -> bool {
    exists|u: int, j: int|
        plan_event(d, q, u, j) && #[trigger] event_writes_buffer(contract_of(d, q, u).events[j], b)
}

/// Host buffer `b` of plan `q` has its home in memory made at open: the plan writes it, or it is a
/// host cache slot from which the plan's copies restore.
// verus-lint: allow(no-new-open-spec): two cases, the trigger of `written_ranges_listed`
pub open spec fn host_buffer_made_at_open(d: Deployment, q: nat, b: BufferId) -> bool {
    buffer_written(d, q, b) || kept_source(d, q, b)
}

/// **Each record's arguments place its plan's buffers over the record's homes**, each allocation in
/// a home of its own on its device (`allocation_ranges_ok`): record `k` of plan `q` has the plan
/// data `frames[q]` (which denotes the plan's frame), the homes `invocation_homes(k)` and the
/// allocation homes `ats(q)`. The record writer proves it, since it takes a record's arguments from
/// `frame_of`.
#[verifier::opaque]
pub open spec fn records_placed(d: Deployment, r: Run, p: SessionPlaces) -> bool {
    forall|k: int|
        #![trigger r.invocations[k]]
        0 <= k < r.invocations.len() ==> {
            let q = r.invocations[k].plan as int;
            &&& q < p.frames.len()
            &&& p.frames[q].den() == d.plans[q].frame
            &&& placed(
                p.frames[q],
                (p.invocation_homes)(k),
                (p.allocation_homes)(q),
                r.invocations[k].args,
            )
            &&& allocation_ranges_ok(p.frames[q], (p.invocation_homes)(k), (p.allocation_homes)(q))
        }
}

/// **A written host buffer, and a host cache slot that is restored from, is in host memory made at
/// open**: in every record, the home of a host buffer that some event of its plan writes (a staging
/// slot or an outbox), or that is a kept source, is inside a range of `mem` (the homes on hosts,
/// the slots and the outboxes). It follows from startup, which gives no written buffer a
/// home in an inbox or a weight, and from the record writer, which takes slots only from those made
/// at open.
#[verifier::opaque]
pub open spec fn written_ranges_listed(d: Deployment, r: Run, p: SessionPlaces) -> bool {
    forall|k: int, b: int|
        0 <= k < r.invocations.len() && 0 <= b
            < p.frames[r.invocations[k].plan as int].buffers@.len() && is_host(
            d.devices,
            buffer_device(d.plans[r.invocations[k].plan as int].frame, BufferId(b as nat)),
        ) && #[trigger] host_buffer_made_at_open(d, r.invocations[k].plan, BufferId(b as nat))
            ==> exists|l: int|
            0 <= l < p.host_homes.len() && allocation_bytes(
                (p.invocation_homes)(k)[(p.allocation_homes)(
                    r.invocations[k].plan as int,
                )[p.frames[r.invocations[k].plan as int].buffers@[b].alloc as int] as int],
            ).subset_of(allocation_bytes(#[trigger] p.host_homes[l]))
}

/// Address offset `o` is in range `h`, whatever its device.
// verus-lint: allow(no-new-open-spec): two comparisons, the offsets `one_memory_apart` compares
pub open spec fn in_range(h: AllocationRange, o: int) -> bool {
    h.first <= o < h.first + h.size
}

/// **Every source byte is on a host and at or above `start`**, where the inbox names begin.
#[verifier::opaque]
pub open spec fn src_outside(d: Deployment, src: ISet<Addr>, p: SessionPlaces) -> bool {
    forall|a: Addr| #[trigger]
        src.contains(a) ==> is_host(d.devices, a.device) && p.start <= a.offset
}

/// A host byte that event `(u, j)` of record `k` may store, at a memory where its write views reach
/// it, is in a range of `mem`.
proof fn lemma_write_in_mem(d: Deployment, r: Run, p: SessionPlaces, k: int, u: int, j: int, m: Mem)
    requires
        host_bytes_in_buffers(d),
        forall|i: int|
            0 <= i < r.invocations.len() ==> invocation_args_ok(d, #[trigger] r.invocations[i]),
        records_placed(d, r, p),
        written_ranges_listed(d, r, p),
        0 <= k < r.invocations.len(),
        plan_event(d, r.invocations[k].plan, u, j),
    ensures
        forall|x: Addr|
            is_host(d.devices, x.device) && #[trigger] views_write_bytes(
                m,
                r.invocations[k].args,
                contract_of(d, r.invocations[k].plan, u).events[j].writes,
            ).contains(x) ==> exists|l: int|
                0 <= l < p.host_homes.len() && #[trigger] in_range(p.host_homes[l], x.offset),
{
    let q = r.invocations[k].plan;
    let args = r.invocations[k].args;
    let e = contract_of(d, q, u).events[j];
    let f = d.plans[q as int].frame;
    let fd = p.frames[q as int];
    assert(invocation_args_ok(d, r.invocations[k]));
    assert(args_ok(d, q, args));
    reveal(records_placed);
    assert(fd.den() == f);
    assert forall|x: Addr|
        is_host(d.devices, x.device) && #[trigger] views_write_bytes(m, args, e.writes).contains(
            x,
        ) implies exists|l: int|
        0 <= l < p.host_homes.len() && #[trigger] in_range(p.host_homes[l], x.offset) by {
        reveal(host_bytes_in_buffers);
        assert(host_byte_in_buffer(d, q, args, e, m, x));
        reveal(host_byte_in_buffer);
        let b = choose|b: BufferId|
            f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(
                e,
                b,
            ) && #[trigger] buffer_bytes(args, f, b).contains(x) && (views_write_bytes(
                m,
                args,
                e.writes,
            ).contains(x) ==> event_writes_buffer(e, b));
        assert(b.0 < fd.buffers@.len()) by {
            reveal(FrameData::den);
        }
        assert(buffer_written(d, q, b)) by {
            reveal(buffer_written);
        }
        reveal(written_ranges_listed);
        let bi = b.0 as int;
        assert(BufferId(bi as nat) == b && host_buffer_made_at_open(d, q, b));
        let hk = (p.invocation_homes)(k)[(p.allocation_homes)(
            q as int,
        )[fd.buffers@[bi].alloc as int] as int];
        let l = choose|l: int|
            0 <= l < p.host_homes.len() && allocation_bytes(hk).subset_of(
                allocation_bytes(#[trigger] p.host_homes[l]),
            );
        lemma_in_home(fd, (p.invocation_homes)(k), (p.allocation_homes)(q as int), args, bi);
        assert(allocation_bytes(p.host_homes[l]).contains(x));
        assert(in_range(p.host_homes[l], x.offset));
    }
}

/// **No event of any record writes a source byte** (`writes_miss_any`), from where the session puts
/// written buffers.
pub proof fn lemma_writes_miss(d: Deployment, r: Run, src: ISet<Addr>, p: SessionPlaces)
    requires
        host_bytes_in_buffers(d),
        forall|i: int|
            0 <= i < r.invocations.len() ==> invocation_args_ok(d, #[trigger] r.invocations[i]),
        records_placed(d, r, p),
        written_ranges_listed(d, r, p),
        allocation_ranges_below(p.host_homes, p.start),
        src_outside(d, src, p),
    ensures
        writes_miss_any(d, r, src),
        super::host_sources::writes_miss(d, r, src),
{
    reveal(super::host_sources::writes_miss);
    let mem = p.host_homes;
    let start = p.start;
    reveal(writes_miss_any);
    assert forall|k: int, u: int, j: int, m: Mem|
        0 <= k < r.invocations.len() && plan_event(d, r.invocations[k].plan, u, j) implies (
    #[trigger] views_write_bytes(
        m,
        r.invocations[k].args,
        contract_of(d, r.invocations[k].plan, u).events[j].writes,
    )).disjoint(src) by {
        let wb = views_write_bytes(
            m,
            r.invocations[k].args,
            contract_of(d, r.invocations[k].plan, u).events[j].writes,
        );
        assert forall|x: Addr| wb.contains(x) implies !src.contains(x) by {
            if src.contains(x) {
                reveal(src_outside);
                lemma_write_in_mem(d, r, p, k, u, j, m);
                let l = choose|l: int| 0 <= l < mem.len() && #[trigger] in_range(mem[l], x.offset);
                reveal(allocation_ranges_below);
                assert(mem[l].first + mem[l].size <= start);
            }
        }
    }
}

// ---------------------------------------------------------------- The check at open: no written
// buffer is homed in a source
/// **A written buffer has its home in a source**: an event of unit `unit` of plan `plan` writes
/// buffer `buffer`, and the home of its allocation is an inbox or a weight, or is not listed. This
/// is also the refusal if the unit names no contract or `plan` has no list of allocation homes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SourceWritten {
    /// The plan.
    pub plan: usize,
    /// The unit.
    pub unit: usize,
    /// The buffer, or `u64::MAX` when the unit or the plan is at fault as a whole.
    pub buffer: u64,
}

/// The allocation of buffer `b` of `f` has a home in `hs` by `at`, and that home is not a source.
// verus-lint: allow(no-new-open-spec): three lookups, the home a buffer gets and its mark
pub open spec fn range_is_no_source(
    f: FrameData,
    at: Seq<usize>,
    hs: Seq<AllocationRange>,
    b: int,
) -> bool {
    &&& f.buffers@[b].alloc < at.len()
    &&& at[f.buffers@[b].alloc as int] < hs.len()
    &&& !is_source(hs[at[f.buffers@[b].alloc as int] as int])
}

/// For every write unit of view `v` that names a buffer of `f`, that buffer's home is not a source.
#[verifier::opaque]
pub open spec fn view_writes_off(
    f: FrameData,
    at: Seq<usize>,
    hs: Seq<AllocationRange>,
    v: ViewData,
) -> bool {
    forall|k: int|
        0 <= k < v.write_units@.len() && (#[trigger] v.write_units@[k]).buffer.0 < f.buffers@.len()
            ==> range_is_no_source(f, at, hs, v.write_units@[k].buffer.0 as int)
}

/// Every write view of event `e` satisfies `view_writes_off`.
#[verifier::opaque]
pub open spec fn event_writes_off(
    f: FrameData,
    at: Seq<usize>,
    hs: Seq<AllocationRange>,
    e: EventData,
) -> bool {
    forall|i: int| 0 <= i < e.writes@.len() ==> view_writes_off(f, at, hs, #[trigger] e.writes@[i])
}

/// Every event of contract `c` satisfies `event_writes_off`.
#[verifier::opaque]
pub open spec fn contract_writes_off(
    f: FrameData,
    at: Seq<usize>,
    hs: Seq<AllocationRange>,
    c: ContractData,
) -> bool {
    forall|j: int| 0 <= j < c.events@.len() ==> event_writes_off(f, at, hs, #[trigger] c.events@[j])
}

/// Plan `q` has a list of allocation homes, and every unit names a contract that satisfies
/// `contract_writes_off` over it.
#[verifier::opaque]
pub open spec fn plan_writes_off(
    x: DeploymentData,
    ats: Ragged<usize>,
    hs: Seq<AllocationRange>,
    q: int,
) -> bool {
    &&& q < ats@.len()
    &&& forall|u: int|
        0 <= u < x.plans@[q].units@.len() ==> (#[trigger] x.plans@[q].units@[u]).contract.0
            < x.contracts@.len() && contract_writes_off(
            x.plans@[q].frame,
            ats@[q],
            hs,
            x.contracts@[x.plans@[q].units@[u].contract.0 as int],
        )
}

/// **No buffer that an event writes has its home in a source**: for every plan `q` and buffer `b`
/// of its frame that some event of the plan writes, the allocation of `b` has by `ats[q]` a home in
/// `hs` that is neither an inbox nor a weight.
#[verifier::opaque]
pub open spec fn sources_unwritten(
    x: DeploymentData,
    ats: Ragged<usize>,
    hs: Seq<AllocationRange>,
) -> bool {
    forall|q: int, b: int|
        0 <= q < x.plans@.len() && 0 <= b < x.plans@[q].frame.buffers@.len()
            && #[trigger] buffer_written(x.den(), q as nat, BufferId(b as nat)) ==> q < ats@.len()
            && range_is_no_source(x.plans@[q].frame, ats@[q], hs, b)
}

/// An event whose meaning writes buffer `b` has a write unit naming `b` in its data.
proof fn lemma_write_unit_of(e: EventData, b: int)
    requires
        0 <= b,
        event_writes_buffer(e.den(), BufferId(b as nat)),
    ensures
        exists|i: int, k: int|
            0 <= i < e.writes@.len() && 0 <= k < e.writes@[i].write_units@.len() && (
            #[trigger] e.writes@[i].write_units@[k]).buffer.0 == b,
{
    let bb = BufferId(b as nat);
    lemma_event_den(e);
    reveal(event_writes_buffer);
    let i = choose|i: int|
        0 <= i < e.den().writes.len() && cells_in(#[trigger] e.den().writes[i].write_units, bb);
    let v = e.writes@[i];
    assert(views_den(e.writes@)[i] == v.den());
    reveal(ViewData::den);
    assert(v.den().write_units == cells_den(v.write_units@));
    let k = choose|k: int|
        0 <= k < v.den().write_units.len() && (#[trigger] v.den().write_units[k]).buffer == bb;
    assert(cells_den(v.write_units@)[k] == v.write_units@[k].den());
    assert(e.writes@[i].write_units@[k].buffer.0 == b);
}

/// If event `(u, j)` of plan `q` writes buffer `b`, and the plan satisfies `plan_writes_off`, the
/// home of `b` is not a source.
proof fn lemma_written_home(
    x: DeploymentData,
    ats: Ragged<usize>,
    hs: Seq<AllocationRange>,
    q: int,
    b: int,
    u: int,
    j: int,
)
    requires
        0 <= q < x.plans@.len(),
        0 <= b < x.plans@[q].frame.buffers@.len(),
        plan_event(x.den(), q as nat, u, j),
        event_writes_buffer(contract_of(x.den(), q as nat, u).events[j], BufferId(b as nat)),
        plan_writes_off(x, ats, hs, q),
    ensures
        q < ats@.len() && range_is_no_source(x.plans@[q].frame, ats@[q], hs, b),
{
    let dd = x.den();
    let p = x.plans@[q];
    assert(dd.plans[q] == p.den());
    lemma_plan_den(p);
    reveal(plan_writes_off);
    assert(p.units@[u] == x.plans@[q].units@[u]);
    let c = x.contracts@[p.units@[u].contract.0 as int];
    assert(contract_writes_off(p.frame, ats@[q], hs, c));
    lemma_unit_contract(x, q, u);
    lemma_contract_den(c);
    let e = c.events@[j];
    assert(contract_of(dd, q as nat, u).events[j] == e.den());
    lemma_write_unit_of(e, b);
    let (i, k) = choose|i: int, k: int|
        0 <= i < e.writes@.len() && 0 <= k < e.writes@[i].write_units@.len() && (
        #[trigger] e.writes@[i].write_units@[k]).buffer.0 == b;
    reveal(contract_writes_off);
    assert(event_writes_off(p.frame, ats@[q], hs, e));
    reveal(event_writes_off);
    assert(view_writes_off(p.frame, ats@[q], hs, e.writes@[i]));
    reveal(view_writes_off);
    assert(e.writes@[i].write_units@[k].buffer.0 < p.frame.buffers@.len());
}

/// `plan_writes_off` for every plan implies `sources_unwritten`: a written buffer is the buffer of
/// a write unit of some event.
proof fn lemma_sources_unwritten(x: DeploymentData, ats: Ragged<usize>, hs: Seq<AllocationRange>)
    requires
        forall|q: int| 0 <= q < x.plans@.len() ==> plan_writes_off(x, ats, hs, q),
    ensures
        sources_unwritten(x, ats, hs),
{
    reveal(sources_unwritten);
    assert forall|q: int, b: int|
        0 <= q < x.plans@.len() && 0 <= b < x.plans@[q].frame.buffers@.len()
            && #[trigger] buffer_written(x.den(), q as nat, BufferId(b as nat)) implies q
        < ats@.len() && range_is_no_source(x.plans@[q].frame, ats@[q], hs, b) by {
        reveal(buffer_written);
        let (u, j) = choose|u: int, j: int|
            plan_event(x.den(), q as nat, u, j) && #[trigger] event_writes_buffer(
                contract_of(x.den(), q as nat, u).events[j],
                BufferId(b as nat),
            );
        lemma_written_home(x, ats, hs, q, b, u, j);
    }
}

fn check_view_writes_off(f: &FrameData, at: &[usize], hs: &[AllocationRange], v: &ViewData) -> (r:
    bool)
    ensures
        r ==> view_writes_off(*f, at@, hs@, *v),
{
    let mut k: usize = 0;
    while k < v.write_units.len()
        invariant
            k <= v.write_units@.len(),
            forall|k2: int|
                0 <= k2 < k && (#[trigger] v.write_units@[k2]).buffer.0 < f.buffers@.len()
                    ==> range_is_no_source(*f, at@, hs@, v.write_units@[k2].buffer.0 as int),
        decreases v.write_units@.len() - k,
    {
        let b = v.write_units[k].buffer.0;
        if b < f.buffers.len() as u64 {
            let a = f.buffers[b as usize].alloc;
            if a >= at.len() as u64 {
                return false;
            }
            let h = at[a as usize];
            if h >= hs.len() || kind_is_source(hs[h].kind) {
                return false;
            }
        }
        k += 1;
    }
    proof {
        reveal(view_writes_off);
    }
    true
}

fn check_event_writes_off(f: &FrameData, at: &[usize], hs: &[AllocationRange], e: &EventData) -> (r:
    bool)
    ensures
        r ==> event_writes_off(*f, at@, hs@, *e),
{
    let mut i: usize = 0;
    while i < e.writes.len()
        invariant
            i <= e.writes@.len(),
            forall|i2: int| 0 <= i2 < i ==> view_writes_off(*f, at@, hs@, #[trigger] e.writes@[i2]),
        decreases e.writes@.len() - i,
    {
        if !check_view_writes_off(f, at, hs, &e.writes[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(event_writes_off);
    }
    true
}

fn check_contract_writes_off(
    f: &FrameData,
    at: &[usize],
    hs: &[AllocationRange],
    c: &ContractData,
) -> (r: bool)
    ensures
        r ==> contract_writes_off(*f, at@, hs@, *c),
{
    let mut j: usize = 0;
    while j < c.events.len()
        invariant
            j <= c.events@.len(),
            forall|j2: int|
                0 <= j2 < j ==> event_writes_off(*f, at@, hs@, #[trigger] c.events@[j2]),
        decreases c.events@.len() - j,
    {
        if !check_event_writes_off(f, at, hs, &c.events[j]) {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(contract_writes_off);
    }
    true
}

/// The buffer that a refusal names: that of the contract's first write unit whose home is a source
/// or is not listed. `u64::MAX` if there is none.
fn first_source_write(
    f: &FrameData,
    at: &[usize],
    hs: &[AllocationRange],
    c: &ContractData,
) -> u64 {
    let mut j: usize = 0;
    while j < c.events.len()
        decreases c.events@.len() - j,
    {
        let e = &c.events[j];
        let mut i: usize = 0;
        while i < e.writes.len()
            decreases e.writes@.len() - i,
        {
            let v = &e.writes[i];
            let mut k: usize = 0;
            while k < v.write_units.len()
                decreases v.write_units@.len() - k,
            {
                let b = v.write_units[k].buffer.0;
                if b < f.buffers.len() as u64 {
                    let a = f.buffers[b as usize].alloc;
                    if a >= at.len() as u64 || at[a as usize] >= hs.len() || kind_is_source(
                        hs[at[a as usize]].kind,
                    ) {
                        return b;
                    }
                }
                k += 1;
            }
            i += 1;
        }
        j += 1;
    }
    u64::MAX
}

/// **The check at startup that no buffer an event writes has its home in an inbox or a weight**
/// (`sources_unwritten`). `ats[q]` has the home in `hs` of each allocation of plan `q` (which
/// `frame_of` reads), and `hs` has each home's kind. One pass over every write unit of every unit's
/// contract, the load plan included. A refusal names the plan, the unit and the buffer.
pub fn check_sources_unwritten(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    hs: &[AllocationRange],
) -> (r: Result<(), SourceWritten>)
    ensures
        r is Ok ==> sources_unwritten(*d, *ats, hs@),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|q2: int| 0 <= q2 < q ==> plan_writes_off(*d, *ats, hs@, q2),
        decreases d.plans@.len() - q,
    {
        if q >= ats.rows() {
            return Err(SourceWritten { plan: q, unit: usize::MAX, buffer: u64::MAX });
        }
        let p = &d.plans[q];
        let mut u: usize = 0;
        while u < p.units.len()
            invariant
                q < d.plans@.len() && q < ats@.len(),
                *p == d.plans@[q as int],
                u <= p.units@.len(),
                forall|q2: int| 0 <= q2 < q ==> plan_writes_off(*d, *ats, hs@, q2),
                forall|u2: int|
                    0 <= u2 < u ==> (#[trigger] p.units@[u2]).contract.0 < d.contracts@.len()
                        && contract_writes_off(
                        p.frame,
                        ats@[q as int],
                        hs@,
                        d.contracts@[p.units@[u2].contract.0 as int],
                    ),
            decreases p.units@.len() - u,
        {
            let c = p.units[u].contract.0;
            if c >= d.contracts.len() as u64 {
                return Err(SourceWritten { plan: q, unit: u, buffer: u64::MAX });
            }
            if !check_contract_writes_off(&p.frame, ats.row(q), hs, &d.contracts[c as usize]) {
                let buffer = first_source_write(&p.frame, ats.row(q), hs, &d.contracts[c as usize]);
                return Err(SourceWritten { plan: q, unit: u, buffer });
            }
            u += 1;
        }
        assert(plan_writes_off(*d, *ats, hs@, q as int)) by {
            reveal(plan_writes_off);
        }
        q += 1;
    }
    proof {
        lemma_sources_unwritten(*d, *ats, hs@);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests;
