//! **One use a host buffer** (`host_buffers_have_one_use`) and **no inbox address for a driver**
//! (`inboxes_off_drivers`), decided plan by plan in two passes over the units.
//!
//! The first pass keeps a row for each buffer (`HostUse`): who reads it, who writes it, on which
//! host row, and which card copies it. The rows then say which use the buffer has, or that it has
//! two. The second pass looks up each pointer a device launch gets.
//!
//! A buffer that uploads read and nothing in its plan writes is a slot that another plan's
//! readbacks fill (`kept_source`), or an inbox. The first pass lists such buffers, and those that
//! only readbacks name (`Lone`). Once every plan has passed, each of the former must find one of
//! the latter that fits: the same card, host row and size (`check_kept_sources_filled`). A
//! deployment without such a buffer looks up nothing.
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use crate::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_launch_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

pub mod one_writer;
mod runs;
mod sound;
#[cfg(verus_keep_ghost)]
use sound::{lemma_all_lone, lemma_fits, lemma_listed_next, lemma_plan_uses, lemma_uses};

verus! {

/// The refusal cause of an event that names host memory and is neither host code nor a driver copy
/// with a host.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NOT_A_COPY: &'static str =
    "an event names host memory and is neither one launch of host code nor one copy between a device and a host";

/// The refusal cause of host code or a driver copy with a view that loads an index word from host
/// memory.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const HOST_WORD: &'static str =
    "a view of an event that names host memory loads an index word from it";

/// The refusal cause of a fact at an event's end about host memory where the event moves no bytes.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const FACT_ELSEWHERE: &'static str =
    "a copy states a fact about host memory that it neither reads nor writes";

/// The refusal cause of a buffer that the host code of two host rows uses.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const TWO_ROWS: &'static str = "host code uses one buffer from two host rows";

/// The refusal cause of a host buffer whose uses in one plan do not fit together (`one_use`).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const TWO_USES: &'static str =
    "a host buffer has two uses: it is a staging slot, an outbox or an inbox, and only one of them";

/// The refusal cause of a buffer that a driver copy reads and that no host code of its plan and no
/// fitting readback fills.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NOT_FILLED: &'static str =
    "a driver copy reads a host buffer that no host code of its plan fills, nor the readbacks of any plan, from the same card into the same host row, of the same size";

/// The refusal cause of a device launch with a pointer into a host buffer that no unit writes and
/// no driver copy reads.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const INBOX_POINTER: &'static str =
    "a launch on a device gets a pointer into a host buffer that no unit writes";

// ---------------------------------------------------------------- What the pass keeps
/// What the units of a plan do with one buffer. A writer is kept as its unit and event.
#[derive(Clone, Copy)]
pub struct HostUse {
    /// Host code reads it.
    read: bool,
    /// A driver copy reads it.
    copy_reads: bool,
    /// Host code that writes it.
    filled: Option<(usize, usize)>,
    /// A driver copy that writes it.
    landed: Option<(usize, usize)>,
    /// The host row whose code uses it.
    host_device: Option<u64>,
    /// The card of the first driver copy that uses it.
    card: Option<u64>,
    /// Driver copies of a second card use it too.
    several_copy_devices: bool,
    /// A driver copy that writes no buffer of a card reads it: no upload.
    stays: bool,
}

/// A host buffer that only driver copies of one card use, one way: a buffer of a plan, with the
/// card, the host row and the size in bytes, which no argument changes.
#[derive(Clone, Copy)]
struct Lone {
    plan: usize,
    buffer: usize,
    card: u64,
    host_device: u64,
    size: i64,
}

/// Who runs an event that names host memory: host code or a driver copy, the launch's row, and
/// where it is.
#[derive(Clone, Copy)]
struct By {
    host: bool,
    device: u64,
    /// It writes a buffer that is on no host.
    up: bool,
    unit: usize,
    event: usize,
}

/// Row `b` says that host code (`host`) or a driver copy reads or writes the buffer.
spec fn flag(t: Seq<HostUse>, b: int, host: bool, writes: bool) -> bool {
    0 <= b < t.len() && match (host, writes) {
        (true, false) => t[b].read,
        (false, false) => t[b].copy_reads,
        (true, true) => t[b].filled is Some,
        (false, true) => t[b].landed is Some,
    }
}

/// The device that host code uses buffer `b` from.
spec fn host_device_of(t: Seq<HostUse>, b: int) -> Option<u64> {
    if 0 <= b < t.len() {
        t[b].host_device
    } else {
        None
    }
}

/// Row `b` says that card `c` copies the buffer, or that several cards do.
spec fn card_is(t: Seq<HostUse>, b: int, c: u64) -> bool {
    0 <= b < t.len() && (t[b].several_copy_devices || t[b].card == Some(c))
}

/// Row `b` says that a driver copy which is no upload reads the buffer.
spec fn stays_in(t: Seq<HostUse>, b: int) -> bool {
    0 <= b < t.len() && t[b].stays
}

/// The event stores into a buffer that is on no host.
spec fn goes_up(d: DeploymentData, f: FrameData, e: EventData) -> bool {
    exists|v: int, k: int|
        0 <= v < e.writes@.len() && 0 <= k < e.writes@[v].write_units@.len() && off_host(
            d,
            f,
            (#[trigger] e.writes@[v].write_units@[k]).buffer,
        )
}

/// Table `b` says all that table `a` says.
spec fn grows(a: Seq<HostUse>, b: Seq<HostUse>) -> bool {
    &&& a.len() == b.len()
    &&& forall|i: int, h: bool, w: bool| flag(a, i, h, w) ==> #[trigger] flag(b, i, h, w)
    &&& forall|i: int|
        host_device_of(a, i) is Some ==> #[trigger] host_device_of(b, i) == host_device_of(a, i)
    &&& forall|i: int, c: u64| card_is(a, i, c) ==> #[trigger] card_is(b, i, c)
    &&& forall|i: int| stays_in(a, i) ==> #[trigger] stays_in(b, i)
}

/// Who runs the event, when it is one launch of host code or one driver copy.
spec fn side(d: DeploymentData, e: EventData) -> Option<bool> {
    let l = e.launches@[0];
    if e.launches@.len() != 1 {
        None
    } else if is_host(d.den().devices, DeviceId(l.device as nat)) {
        if l.peer is None {
            Some(true)
        } else {
            None
        }
    } else {
        match l.peer {
            Some(p) => if is_host(d.den().devices, DeviceId(p as nat)) {
                Some(false)
            } else {
                None
            },
            None => None,
        }
    }
}

/// A cell of `cs` lies in buffer `b`.
spec fn in_cells(cs: Seq<CellData>, b: BufferIx) -> bool {
    exists|k: int| 0 <= k < cs.len() && (#[trigger] cs[k]).buffer == b
}

/// Event `j` of unit `u` of plan `p`.
spec fn event_at(d: DeploymentData, p: PlanData, u: int, j: int) -> EventData {
    d.contracts@[p.units@[u].contract.0 as int].events@[j]
}

/// Event `(u, j)` of plan `p` exists, is run by `host`, and a write view of it stores into buffer
/// `b`, on a host.
#[verifier::opaque]
spec fn writer_at(d: DeploymentData, p: PlanData, at: (usize, usize), b: int, host: bool) -> bool {
    let e = event_at(d, p, at.0 as int, at.1 as int);
    &&& at.0 < p.units@.len() && p.units@[at.0 as int].contract.0 < d.contracts@.len()
    &&& at.1 < d.contracts@[p.units@[at.0 as int].contract.0 as int].events@.len()
    &&& side(d, e) == Some(host)
    &&& exists|k: int|
        0 <= k < e.writes@.len() && in_cells(
            (#[trigger] e.writes@[k]).write_units@,
            BufferIx(b as u64),
        )
}

/// A cell of the event's views lies in buffer `b`.
spec fn names_cell(e: EventData, b: BufferIx) -> bool {
    ||| exists|k: int|
        0 <= k < e.reads@.len() && (in_cells((#[trigger] e.reads@[k]).cells@, b) || in_cells(
            e.reads@[k].write_units@,
            b,
        ))
    ||| exists|k: int| 0 <= k < e.writes@.len() && in_cells((#[trigger] e.writes@[k]).cells@, b)
}

/// Event `(u, j)` of plan `p` exists, is run by `host`, and a view of it has a cell in buffer `b`.
#[verifier::opaque]
spec fn toucher_at(d: DeploymentData, p: PlanData, at: (usize, usize), b: int, host: bool) -> bool {
    let e = event_at(d, p, at.0 as int, at.1 as int);
    &&& at.0 < p.units@.len() && p.units@[at.0 as int].contract.0 < d.contracts@.len()
    &&& at.1 < d.contracts@[p.units@[at.0 as int].contract.0 as int].events@.len()
    &&& side(d, e) == Some(host)
    &&& names_cell(e, BufferIx(b as u64))
}

/// What the use of buffer `b` names is there.
spec fn host_use_true(d: DeploymentData, p: PlanData, h: HostUse, b: int) -> bool {
    &&& h.copy_reads ==> exists|at: (usize, usize)| #[trigger] toucher_at(d, p, at, b, false)
    &&& h.filled matches Some(at) ==> writer_at(d, p, at, b, true)
    &&& h.landed matches Some(at) ==> writer_at(d, p, at, b, false)
}

/// Each row of the table names what is there.
#[verifier::opaque]
spec fn table_true(d: DeploymentData, p: PlanData, t: Seq<HostUse>) -> bool {
    t.len() == p.frame.buffers@.len() && forall|b: int|
        0 <= b < t.len() ==> host_use_true(d, p, #[trigger] t[b], b)
}

/// The table knows that `by` reads or writes buffer `b`, if the buffer is on a host.
spec fn noted(
    d: DeploymentData,
    f: FrameData,
    t: Seq<HostUse>,
    by: (bool, u64, bool),
    b: BufferIx,
    writes: bool,
) -> bool {
    off_host(d, f, b) || b.0 >= t.len() || (flag(t, b.0 as int, by.0, writes) && (if by.0 {
        host_device_of(t, b.0 as int) == Some(by.1)
    } else {
        card_is(t, b.0 as int, by.1) && (writes || by.2 || stays_in(t, b.0 as int))
    }))
}

/// The table knows of every cell, and no offset loads a host word.
spec fn cells_noted(
    d: DeploymentData,
    f: FrameData,
    t: Seq<HostUse>,
    by: (bool, u64, bool),
    cs: Seq<CellData>,
    writes: bool,
) -> bool {
    forall|k: int|
        0 <= k < cs.len() ==> words_off(d, f, (#[trigger] cs[k]).offset) && noted(
            d,
            f,
            t,
            by,
            cs[k].buffer,
            writes,
        )
}

/// The same of a write view's cells: one in a buffer that the view writes needs no note of its own.
spec fn beside_noted(
    d: DeploymentData,
    f: FrameData,
    t: Seq<HostUse>,
    by: (bool, u64, bool),
    v: ViewData,
) -> bool {
    forall|k: int|
        0 <= k < v.cells@.len() ==> words_off(d, f, (#[trigger] v.cells@[k]).offset) && (in_cells(
            v.write_units@,
            v.cells@[k].buffer,
        ) || noted(d, f, t, by, v.cells@[k].buffer, false))
}

#[verifier::opaque]
spec fn read_noted(
    d: DeploymentData,
    f: FrameData,
    t: Seq<HostUse>,
    by: (bool, u64, bool),
    v: ViewData,
) -> bool {
    terms_off(d, f, v.guards@) && cells_noted(d, f, t, by, v.cells@, false) && cells_noted(
        d,
        f,
        t,
        by,
        v.write_units@,
        false,
    )
}

#[verifier::opaque]
spec fn write_noted(
    d: DeploymentData,
    f: FrameData,
    t: Seq<HostUse>,
    by: (bool, u64, bool),
    v: ViewData,
) -> bool {
    terms_off(d, f, v.guards@) && cells_noted(d, f, t, by, v.write_units@, true) && beside_noted(
        d,
        f,
        t,
        by,
        v,
    )
}

/// A read view's cell or a write unit of the event lies in buffer `b`.
spec fn moves(e: EventData, b: BufferIx) -> bool {
    ||| exists|i: int| 0 <= i < e.reads@.len() && in_cells((#[trigger] e.reads@[i]).cells@, b)
    ||| exists|i: int|
        0 <= i < e.writes@.len() && in_cells((#[trigger] e.writes@[i]).write_units@, b)
}

/// Every word of `a` is off the hosts or in a buffer that the event moves.
spec fn words_own(d: DeploymentData, f: FrameData, e: EventData, a: AffineData) -> bool {
    forall|k: int|
        0 <= k < a.words@.len() ==> off_host(d, f, (#[trigger] a.words@[k]).1.buffer) || moves(
            e,
            a.words@[k].1.buffer,
        )
}

spec fn terms_own(d: DeploymentData, f: FrameData, e: EventData, gs: Seq<AffineData>) -> bool {
    forall|k: int| 0 <= k < gs.len() ==> words_own(d, f, e, #[trigger] gs[k])
}

/// The fact names host memory only where the event moves bytes.
spec fn fact_own(d: DeploymentData, f: FrameData, e: EventData, a: AssertData) -> bool {
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => terms_own(d, f, e, guards@) && words_own(
            d,
            f,
            e,
            conclusion,
        ),
        AssertData::Distinct { guards, value, .. } => terms_own(d, f, e, guards@) && words_own(
            d,
            f,
            e,
            value,
        ),
        AssertData::Apart { left, right } => {
            &&& terms_own(d, f, e, left.guards@) && words_own(d, f, e, left.value)
            &&& terms_own(d, f, e, right.guards@) && words_own(d, f, e, right.value)
        },
    }
}

/// The table knows what event `e` does to host memory, or `e` names none.
#[verifier::opaque]
spec fn event_noted(d: DeploymentData, f: FrameData, t: Seq<HostUse>, e: EventData) -> bool {
    match side(d, e) {
        Some(h) => {
            let by = (h, e.launches@[0].device, goes_up(d, f, e));
            &&& forall|i: int|
                0 <= i < e.reads@.len() ==> read_noted(d, f, t, by, #[trigger] e.reads@[i])
            &&& forall|i: int|
                0 <= i < e.writes@.len() ==> write_noted(d, f, t, by, #[trigger] e.writes@[i])
            &&& forall|i: int|
                0 <= i < e.int_post@.len() ==> fact_off(d, f, #[trigger] e.int_post@[i])
                    || fact_own(d, f, e, e.int_post@[i])
        },
        None => {
            &&& forall|i: int| 0 <= i < e.reads@.len() ==> view_off(d, f, #[trigger] e.reads@[i])
            &&& forall|i: int| 0 <= i < e.writes@.len() ==> view_off(d, f, #[trigger] e.writes@[i])
            &&& facts_off(d, f, e.int_post@)
        },
    }
}

#[verifier::opaque]
spec fn contract_noted(d: DeploymentData, f: FrameData, t: Seq<HostUse>, k: ContractData) -> bool {
    forall|j: int| 0 <= j < k.events@.len() ==> event_noted(d, f, t, #[trigger] k.events@[j])
}

/// A unit writes the buffer.
spec fn is_written(h: HostUse) -> bool {
    h.filled is Some || h.landed is Some
}

/// The buffer has one use.
spec fn one_use(h: HostUse) -> bool {
    &&& !(h.filled is Some && h.landed is Some) && !(h.read && h.filled is Some) && !(h.copy_reads
        && h.landed is Some)
    &&& !(h.read && h.copy_reads)
}

/// Driver copies of one card alone use the buffer, and write it (`out`) or read it.
spec fn host_use_lone(h: HostUse, card: u64, out: bool) -> bool {
    !h.read && h.filled is None && h.copy_reads == !out && h.landed is Some == out && h.card
        == Some(card) && !h.several_copy_devices && !h.stays
}

/// Buffer `b` lies on host row `at.0`, on one tile, of `at.1` bytes at every argument.
#[verifier::opaque]
spec fn placed(d: DeploymentData, f: FrameData, b: int, at: (u64, i64)) -> bool {
    let (x, a) = (f.buffers@[b], f.allocs@[f.buffers@[b].alloc as int]);
    &&& buffer_wf(f, b) && a.device == at.0 && is_host(d.den().devices, DeviceId(at.0 as nat))
    &&& x.count == 1 && a.tiles@[x.first as int].constant == at.1
    &&& a.tiles@[x.first as int].terms@.len() == 0 && a.tiles@[x.first as int].stride_terms@.len()
        == 0
}

/// `x` is what table `t` of plan `q` and the plan's frame say of one of its buffers.
spec fn listed_lone(d: DeploymentData, q: int, t: Seq<HostUse>, x: Lone, out: bool) -> bool {
    x.plan == q && x.buffer < t.len() && host_use_lone(t[x.buffer as int], x.card, out) && placed(
        d,
        d.plans@[q].frame,
        x.buffer as int,
        (x.host_device, x.size),
    )
}

/// In the core's words, `x` is a buffer that only the copies of its card name, and which they write
/// (`out`) or read.
#[verifier::opaque]
spec fn lone(d: DeploymentData, x: Lone, out: bool) -> bool {
    let (dd, b) = (d.den(), BufferId(x.buffer as nat));
    &&& x.plan < dd.plans.len() && copies_only(dd, x.plan as nat, b, DeviceId(x.card as nat), out)
    &&& buffer_device(dd.plans[x.plan as int].frame, b) == DeviceId(x.host_device as nat)
    &&& forall|a: Args| #[trigger]
        args_ok(dd, x.plan as nat, a) ==> (buffer_span(
            a,
            dd.plans[x.plan as int].frame,
            dd.plans[x.plan as int].frame.buffers[b],
        ) matches Some(s) && s.1 - s.0 == x.size)
}

#[verifier::opaque]
spec fn all_lone(d: DeploymentData, xs: Seq<Lone>, out: bool) -> bool {
    forall|i: int| 0 <= i < xs.len() ==> lone(d, #[trigger] xs[i], out)
}

/// The list has every buffer below `n` of plan `q` that uploads read and nothing in the plan
/// writes.
#[verifier::opaque]
spec fn needs_listed_below(q: int, t: Seq<HostUse>, n: int, needs: Seq<Lone>) -> bool {
    forall|b: int|
        0 <= b < n && (#[trigger] t[b]).copy_reads && t[b].filled is None ==> exists|i: int|
            0 <= i < needs.len() && (#[trigger] needs[i]).plan == q && needs[i].buffer == b
}

/// The list has every such buffer of the plan.
spec fn needs_listed(q: int, t: Seq<HostUse>, needs: Seq<Lone>) -> bool {
    needs_listed_below(q, t, t.len() as int, needs)
}

/// Each of the buffers is a kept source.
#[verifier::opaque]
spec fn all_kept(d: Deployment, needs: Seq<Lone>) -> bool {
    forall|i: int|
        0 <= i < needs.len() ==> kept_source(
            d,
            (#[trigger] needs[i]).plan as nat,
            BufferId(needs[i].buffer as nat),
        )
}

/// The table of a plan whose every unit is noted and whose every buffer has one use.
#[verifier::opaque]
spec fn plan_noted(d: DeploymentData, p: PlanData, t: Seq<HostUse>) -> bool {
    &&& table_true(d, p, t)
    &&& forall|u: int|
        0 <= u < p.units@.len() ==> contract_noted(
            d,
            p.frame,
            t,
            d.contracts@[(#[trigger] p.units@[u]).contract.0 as int],
        )
    &&& forall|b: int| 0 <= b < t.len() ==> one_use(#[trigger] t[b])
}

/// The argument is no pointer into an inbox: a unit writes the buffer, or uploads read it (then it
/// is filled, or a kept source).
spec fn arg_good(d: DeploymentData, f: FrameData, t: Seq<HostUse>, a: ArgData) -> bool {
    match a {
        ArgData::Ptr { buffer, .. } => off_host(d, f, buffer) || buffer.0 >= t.len() || is_written(
            t[buffer.0 as int],
        ) || t[buffer.0 as int].copy_reads,
        ArgData::Scalar { .. } | ArgData::Null => true,
    }
}

#[verifier::opaque]
spec fn launch_good(d: DeploymentData, f: FrameData, t: Seq<HostUse>, l: LaunchData) -> bool {
    is_host(d.den().devices, DeviceId(l.device as nat)) || forall|i: int|
        0 <= i < l.args@.len() ==> arg_good(d, f, t, #[trigger] l.args@[i])
}

#[verifier::opaque]
spec fn contract_args_good(
    d: DeploymentData,
    f: FrameData,
    t: Seq<HostUse>,
    k: ContractData,
) -> bool {
    forall|j: int, l: int|
        0 <= j < k.events@.len() && 0 <= l < k.events@[j].launches@.len() ==> launch_good(
            d,
            f,
            t,
            #[trigger] k.events@[j].launches@[l],
        )
}

// ---------------------------------------------------------------- A larger table says no less
proof fn lemma_reads_kept(
    d: DeploymentData,
    f: FrameData,
    by: (bool, u64, bool),
    a: Seq<HostUse>,
    b: Seq<HostUse>,
    vs: Seq<ViewData>,
    n: int,
)
    requires
        forall|i: int| 0 <= i < n ==> read_noted(d, f, a, by, #[trigger] vs[i]),
        grows(a, b),
    ensures
        forall|i: int| 0 <= i < n ==> read_noted(d, f, b, by, #[trigger] vs[i]),
{
    assert forall|i: int| 0 <= i < n implies read_noted(d, f, b, by, #[trigger] vs[i]) by {
        assert(read_noted(d, f, a, by, vs[i]));
        reveal(read_noted);
    }
}

proof fn lemma_writes_kept(
    d: DeploymentData,
    f: FrameData,
    by: (bool, u64, bool),
    a: Seq<HostUse>,
    b: Seq<HostUse>,
    vs: Seq<ViewData>,
    n: int,
)
    requires
        forall|i: int| 0 <= i < n ==> write_noted(d, f, a, by, #[trigger] vs[i]),
        grows(a, b),
    ensures
        forall|i: int| 0 <= i < n ==> write_noted(d, f, b, by, #[trigger] vs[i]),
{
    assert forall|i: int| 0 <= i < n implies write_noted(d, f, b, by, #[trigger] vs[i]) by {
        assert(write_noted(d, f, a, by, vs[i]));
        reveal(write_noted);
    }
}

proof fn lemma_event_kept(
    d: DeploymentData,
    f: FrameData,
    a: Seq<HostUse>,
    b: Seq<HostUse>,
    e: EventData,
)
    requires
        event_noted(d, f, a, e),
        grows(a, b),
    ensures
        event_noted(d, f, b, e),
{
    reveal(event_noted);
    if let Some(h) = side(d, e) {
        let by = (h, e.launches@[0].device, goes_up(d, f, e));
        lemma_reads_kept(d, f, by, a, b, e.reads@, e.reads@.len() as int);
        lemma_writes_kept(d, f, by, a, b, e.writes@, e.writes@.len() as int);
    }
}

proof fn lemma_contract_kept(
    d: DeploymentData,
    f: FrameData,
    a: Seq<HostUse>,
    b: Seq<HostUse>,
    k: ContractData,
)
    requires
        contract_noted(d, f, a, k),
        grows(a, b),
    ensures
        contract_noted(d, f, b, k),
{
    reveal(contract_noted);
    assert forall|j: int| 0 <= j < k.events@.len() implies event_noted(
        d,
        f,
        b,
        #[trigger] k.events@[j],
    ) by {
        lemma_event_kept(d, f, a, b, k.events@[j]);
    }
}

// ---------------------------------------------------------------- Executable: the first pass
/// Note that `by` reads or writes buffer `b`, if it is on a host; false when another host row uses
/// it.
fn note(
    d: &DeploymentData,
    p: &PlanData,
    t: &mut Vec<HostUse>,
    by: By,
    b: BufferIx,
    writes: bool,
) -> (ok: bool)
    requires
        table_true(*d, *p, old(t)@),
        writes ==> writer_at(*d, *p, (by.unit, by.event), b.0 as int, by.host),
        !writes ==> toucher_at(*d, *p, (by.unit, by.event), b.0 as int, by.host),
    ensures
        table_true(*d, *p, final(t)@),
        grows(old(t)@, final(t)@),
        ok ==> noted(*d, p.frame, final(t)@, (by.host, by.device, by.up), b, writes),
{
    if b.0 >= t.len() as u64 || check_buffer_off_host(d, &p.frame, b.0) {
        return true;
    }
    let i = b.0 as usize;
    let mut h = t[i];
    if by.host {
        match h.host_device {
            Some(r) => if r != by.device {
                return false;
            },
            None => h.host_device = Some(by.device),
        }
    } else {
        match h.card {
            Some(c) => if c != by.device {
                h.several_copy_devices = true;
            },
            None => h.card = Some(by.device),
        }
    }
    if by.host && writes {
        h.filled = Some((by.unit, by.event));
    } else if by.host {
        h.read = true;
    } else if writes {
        h.landed = Some((by.unit, by.event));
    } else {
        h.copy_reads = true;
        if !by.up {
            h.stays = true;
        }
    }
    let ghost a = t@;
    t.set(i, h);
    proof {
        reveal(table_true);
        assert(t@ =~= a.update(i as int, h));
        assert(host_use_true(*d, *p, a[i as int], i as int));
        assert(host_use_true(*d, *p, h, i as int));
    }
    true
}

/// Note every cell; else why not.
fn note_cells(
    d: &DeploymentData,
    p: &PlanData,
    t: &mut Vec<HostUse>,
    by: By,
    cs: &[CellData],
    writes: bool,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        table_true(*d, *p, old(t)@),
        forall|k: int|
            0 <= k < cs@.len() ==> if writes {
                writer_at(*d, *p, (by.unit, by.event), (#[trigger] cs@[k]).buffer.0 as int, by.host)
            } else {
                toucher_at(*d, *p, (by.unit, by.event), cs@[k].buffer.0 as int, by.host)
            },
    ensures
        table_true(*d, *p, final(t)@),
        grows(old(t)@, final(t)@),
        r is Ok ==> cells_noted(*d, p.frame, final(t)@, (by.host, by.device, by.up), cs@, writes),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            table_true(*d, *p, t@),
            grows(old(t)@, t@),
            forall|i: int|
                0 <= i < cs@.len() ==> if writes {
                    writer_at(
                        *d,
                        *p,
                        (by.unit, by.event),
                        (#[trigger] cs@[i]).buffer.0 as int,
                        by.host,
                    )
                } else {
                    toucher_at(*d, *p, (by.unit, by.event), cs@[i].buffer.0 as int, by.host)
                },
            forall|i: int|
                0 <= i < k ==> words_off(*d, p.frame, (#[trigger] cs@[i]).offset) && noted(
                    *d,
                    p.frame,
                    t@,
                    (by.host, by.device, by.up),
                    cs@[i].buffer,
                    writes,
                ),
        decreases cs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_words_off_host(d, &p.frame, &cs[k].offset, steps) {
            return Err(HOST_WORD);
        }
        if !note(d, p, t, by, cs[k].buffer, writes) {
            return Err(TWO_ROWS);
        }
        k += 1;
    }
    Ok(())
}

fn check_buffer_in_cells(cs: &[CellData], b: BufferIx, steps: &mut u64) -> (r: bool)
    ensures
        r ==> in_cells(cs@, b),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
        decreases cs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if cs[k].buffer.0 == b.0 {
            assert(cs@[k as int].buffer == b);
            return true;
        }
        k += 1;
    }
    false
}

/// Note the cells of a write view that lie in no buffer it writes.
fn note_beside(
    d: &DeploymentData,
    p: &PlanData,
    t: &mut Vec<HostUse>,
    by: By,
    v: &ViewData,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        table_true(*d, *p, old(t)@),
        forall|k: int|
            0 <= k < v.cells@.len() ==> toucher_at(
                *d,
                *p,
                (by.unit, by.event),
                (#[trigger] v.cells@[k]).buffer.0 as int,
                by.host,
            ),
    ensures
        table_true(*d, *p, final(t)@),
        grows(old(t)@, final(t)@),
        r is Ok ==> beside_noted(*d, p.frame, final(t)@, (by.host, by.device, by.up), *v),
{
    let mut k: usize = 0;
    while k < v.cells.len()
        invariant
            k <= v.cells@.len(),
            table_true(*d, *p, t@),
            grows(old(t)@, t@),
            forall|i: int|
                0 <= i < v.cells@.len() ==> toucher_at(
                    *d,
                    *p,
                    (by.unit, by.event),
                    (#[trigger] v.cells@[i]).buffer.0 as int,
                    by.host,
                ),
            forall|i: int|
                0 <= i < k ==> words_off(*d, p.frame, (#[trigger] v.cells@[i]).offset) && (in_cells(
                    v.write_units@,
                    v.cells@[i].buffer,
                ) || noted(
                    *d,
                    p.frame,
                    t@,
                    (by.host, by.device, by.up),
                    v.cells@[i].buffer,
                    false,
                )),
        decreases v.cells@.len() - k,
    {
        *steps = steps.saturating_add(1);
        let c = &v.cells[k];
        if !check_words_off_host(d, &p.frame, &c.offset, steps) {
            return Err(HOST_WORD);
        }
        if !check_buffer_in_cells(&v.write_units, c.buffer, steps) && !note(
            d,
            p,
            t,
            by,
            c.buffer,
            false,
        ) {
            return Err(TWO_ROWS);
        }
        k += 1;
    }
    Ok(())
}

/// Note every read view.
fn note_reads(
    d: &DeploymentData,
    p: &PlanData,
    t: &mut Vec<HostUse>,
    by: By,
    vs: &[ViewData],
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        table_true(*d, *p, old(t)@),
        by.unit < p.units@.len() && p.units@[by.unit as int].contract.0 < d.contracts@.len(),
        by.event < d.contracts@[p.units@[by.unit as int].contract.0 as int].events@.len(),
        side(*d, event_at(*d, *p, by.unit as int, by.event as int)) == Some(by.host),
        vs@ == event_at(*d, *p, by.unit as int, by.event as int).reads@,
    ensures
        table_true(*d, *p, final(t)@),
        grows(old(t)@, final(t)@),
        r is Ok ==> forall|i: int|
            0 <= i < vs@.len() ==> read_noted(
                *d,
                p.frame,
                final(t)@,
                (by.host, by.device, by.up),
                #[trigger] vs@[i],
            ),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            table_true(*d, *p, t@),
            grows(old(t)@, t@),
            by.unit < p.units@.len() && p.units@[by.unit as int].contract.0 < d.contracts@.len(),
            by.event < d.contracts@[p.units@[by.unit as int].contract.0 as int].events@.len(),
            side(*d, event_at(*d, *p, by.unit as int, by.event as int)) == Some(by.host),
            vs@ == event_at(*d, *p, by.unit as int, by.event as int).reads@,
            forall|x: int|
                0 <= x < i ==> read_noted(
                    *d,
                    p.frame,
                    t@,
                    (by.host, by.device, by.up),
                    #[trigger] vs@[x],
                ),
        decreases vs@.len() - i,
    {
        *steps = steps.saturating_add(1);
        let v = &vs[i];
        if !check_terms_off_host(d, &p.frame, &v.guards, steps) {
            return Err(HOST_WORD);
        }
        proof {
            assert(vs@[i as int] == event_at(
                *d,
                *p,
                by.unit as int,
                by.event as int,
            ).reads@[i as int]);
            assert forall|k: int| 0 <= k < v.cells@.len() implies toucher_at(
                *d,
                *p,
                (by.unit, by.event),
                (#[trigger] v.cells@[k]).buffer.0 as int,
                by.host,
            ) by {
                reveal(toucher_at);
                assert(in_cells(
                    event_at(*d, *p, by.unit as int, by.event as int).reads@[i as int].cells@,
                    v.cells@[k].buffer,
                ));
            }
            assert forall|k: int| 0 <= k < v.write_units@.len() implies toucher_at(
                *d,
                *p,
                (by.unit, by.event),
                (#[trigger] v.write_units@[k]).buffer.0 as int,
                by.host,
            ) by {
                reveal(toucher_at);
                assert(in_cells(
                    event_at(*d, *p, by.unit as int, by.event as int).reads@[i as int].write_units@,
                    v.write_units@[k].buffer,
                ));
            }
        }
        let ghost a = t@;
        note_cells(d, p, t, by, &v.cells, false, steps)?;
        note_cells(d, p, t, by, &v.write_units, false, steps)?;
        proof {
            lemma_reads_kept(*d, p.frame, (by.host, by.device, by.up), a, t@, vs@, i as int);
            assert(read_noted(*d, p.frame, t@, (by.host, by.device, by.up), vs@[i as int])) by {
                reveal(read_noted);
            }
        }
        i += 1;
    }
    Ok(())
}

/// Note every write view of event `(by.unit, by.event)`.
fn note_writes(
    d: &DeploymentData,
    p: &PlanData,
    t: &mut Vec<HostUse>,
    by: By,
    vs: &[ViewData],
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        table_true(*d, *p, old(t)@),
        by.unit < p.units@.len() && p.units@[by.unit as int].contract.0 < d.contracts@.len(),
        by.event < d.contracts@[p.units@[by.unit as int].contract.0 as int].events@.len(),
        side(*d, event_at(*d, *p, by.unit as int, by.event as int)) == Some(by.host),
        vs@ == event_at(*d, *p, by.unit as int, by.event as int).writes@,
    ensures
        table_true(*d, *p, final(t)@),
        grows(old(t)@, final(t)@),
        r is Ok ==> forall|i: int|
            0 <= i < vs@.len() ==> write_noted(
                *d,
                p.frame,
                final(t)@,
                (by.host, by.device, by.up),
                #[trigger] vs@[i],
            ),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            table_true(*d, *p, t@),
            grows(old(t)@, t@),
            by.unit < p.units@.len() && p.units@[by.unit as int].contract.0 < d.contracts@.len(),
            by.event < d.contracts@[p.units@[by.unit as int].contract.0 as int].events@.len(),
            side(*d, event_at(*d, *p, by.unit as int, by.event as int)) == Some(by.host),
            vs@ == event_at(*d, *p, by.unit as int, by.event as int).writes@,
            forall|x: int|
                0 <= x < i ==> write_noted(
                    *d,
                    p.frame,
                    t@,
                    (by.host, by.device, by.up),
                    #[trigger] vs@[x],
                ),
        decreases vs@.len() - i,
    {
        *steps = steps.saturating_add(1);
        let v = &vs[i];
        if !check_terms_off_host(d, &p.frame, &v.guards, steps) {
            return Err(HOST_WORD);
        }
        proof {
            assert forall|k: int| 0 <= k < v.write_units@.len() implies writer_at(
                *d,
                *p,
                (by.unit, by.event),
                (#[trigger] v.write_units@[k]).buffer.0 as int,
                by.host,
            ) by {
                reveal(writer_at);
                assert(in_cells(
                    event_at(
                        *d,
                        *p,
                        by.unit as int,
                        by.event as int,
                    ).writes@[i as int].write_units@,
                    v.write_units@[k].buffer,
                ));
            }
            assert forall|k: int| 0 <= k < v.cells@.len() implies toucher_at(
                *d,
                *p,
                (by.unit, by.event),
                (#[trigger] v.cells@[k]).buffer.0 as int,
                by.host,
            ) by {
                reveal(toucher_at);
                assert(in_cells(
                    event_at(*d, *p, by.unit as int, by.event as int).writes@[i as int].cells@,
                    v.cells@[k].buffer,
                ));
            }
        }
        let ghost a = t@;
        note_cells(d, p, t, by, &v.write_units, true, steps)?;
        note_beside(d, p, t, by, v, steps)?;
        proof {
            lemma_writes_kept(*d, p.frame, (by.host, by.device, by.up), a, t@, vs@, i as int);
            assert(write_noted(*d, p.frame, t@, (by.host, by.device, by.up), vs@[i as int])) by {
                reveal(write_noted);
            }
        }
        i += 1;
    }
    Ok(())
}

fn find_event_runner(d: &DeploymentData, e: &EventData) -> (r: Option<bool>)
    ensures
        r == side(*d, *e),
{
    if e.launches.len() != 1 {
        return None;
    }
    let l = &e.launches[0];
    if check_device_is_host(d, l.device) {
        if l.peer.is_none() {
            Some(true)
        } else {
            None
        }
    } else {
        match l.peer {
            Some(p) => if check_device_is_host(d, p) {
                Some(false)
            } else {
                None
            },
            None => None,
        }
    }
}

/// Every view names no host memory.
fn check_views_off(d: &DeploymentData, f: &FrameData, vs: &[ViewData], steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> forall|i: int| 0 <= i < vs@.len() ==> view_off(*d, *f, #[trigger] vs@[i]),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            forall|x: int| 0 <= x < i ==> view_off(*d, *f, #[trigger] vs@[x]),
        decreases vs@.len() - i,
    {
        *steps = steps.saturating_add(1);
        let v = &vs[i];
        if !check_cells_off_host(d, f, &v.cells, steps) || !check_cells_off_host(
            d,
            f,
            &v.write_units,
            steps,
        ) || !check_terms_off_host(d, f, &v.guards, steps) {
            return false;
        }
        i += 1;
    }
    true
}

fn check_event_moves_buffer(e: &EventData, b: BufferIx, steps: &mut u64) -> (r: bool)
    ensures
        r ==> moves(*e, b),
{
    let mut i: usize = 0;
    while i < e.reads.len()
        invariant
            i <= e.reads@.len(),
        decreases e.reads@.len() - i,
    {
        if check_buffer_in_cells(&e.reads[i].cells, b, steps) {
            assert(in_cells(e.reads@[i as int].cells@, b));
            return true;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < e.writes.len()
        invariant
            i <= e.writes@.len(),
        decreases e.writes@.len() - i,
    {
        if check_buffer_in_cells(&e.writes[i].write_units, b, steps) {
            assert(in_cells(e.writes@[i as int].write_units@, b));
            return true;
        }
        i += 1;
    }
    false
}

fn check_words_moved_by_event(
    d: &DeploymentData,
    f: &FrameData,
    e: &EventData,
    a: &AffineData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> words_own(*d, *f, *e, *a),
{
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|i: int|
                0 <= i < k ==> off_host(*d, *f, (#[trigger] a.words@[i]).1.buffer) || moves(
                    *e,
                    a.words@[i].1.buffer,
                ),
        decreases a.words@.len() - k,
    {
        *steps = steps.saturating_add(1);
        let b = a.words[k].1.buffer;
        if !check_buffer_off_host(d, f, b.0) && !check_event_moves_buffer(e, b, steps) {
            return false;
        }
        k += 1;
    }
    true
}

fn check_terms_moved_by_event(
    d: &DeploymentData,
    f: &FrameData,
    e: &EventData,
    gs: &[AffineData],
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> terms_own(*d, *f, *e, gs@),
{
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
            forall|i: int| 0 <= i < k ==> words_own(*d, *f, *e, #[trigger] gs@[i]),
        decreases gs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_words_moved_by_event(d, f, e, &gs[k], steps) {
            return false;
        }
        k += 1;
    }
    true
}

fn check_fact_moved_by_event(
    d: &DeploymentData,
    f: &FrameData,
    e: &EventData,
    a: &AssertData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> fact_own(*d, *f, *e, *a),
{
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => check_terms_moved_by_event(
            d,
            f,
            e,
            guards,
            steps,
        ) && check_words_moved_by_event(d, f, e, conclusion, steps),
        AssertData::Distinct { guards, value, .. } => check_terms_moved_by_event(
            d,
            f,
            e,
            guards,
            steps,
        ) && check_words_moved_by_event(d, f, e, value, steps),
        AssertData::Apart { left, right } => check_terms_moved_by_event(
            d,
            f,
            e,
            &left.guards,
            steps,
        ) && check_words_moved_by_event(d, f, e, &left.value, steps) && check_terms_moved_by_event(
            d,
            f,
            e,
            &right.guards,
            steps,
        ) && check_words_moved_by_event(d, f, e, &right.value, steps),
    }
}

/// Every fact after the event names host memory only where the event moves bytes.
fn check_posts_moved_by_event(
    d: &DeploymentData,
    f: &FrameData,
    e: &EventData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> forall|i: int|
            0 <= i < e.int_post@.len() ==> fact_off(*d, *f, #[trigger] e.int_post@[i]) || fact_own(
                *d,
                *f,
                *e,
                e.int_post@[i],
            ),
{
    let mut k: usize = 0;
    while k < e.int_post.len()
        invariant
            k <= e.int_post@.len(),
            forall|i: int|
                0 <= i < k ==> fact_off(*d, *f, #[trigger] e.int_post@[i]) || fact_own(
                    *d,
                    *f,
                    *e,
                    e.int_post@[i],
                ),
        decreases e.int_post@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_fact_off_host(d, f, &e.int_post[k], steps) && !check_fact_moved_by_event(
            d,
            f,
            e,
            &e.int_post[k],
            steps,
        ) {
            return false;
        }
        k += 1;
    }
    true
}

/// The event stores into a buffer that is on no host. It ends at the first such cell, the first of
/// all for an upload.
fn check_event_writes_device_buffer(
    d: &DeploymentData,
    f: &FrameData,
    e: &EventData,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r == goes_up(*d, *f, *e),
{
    let mut v: usize = 0;
    while v < e.writes.len()
        invariant
            v <= e.writes@.len(),
            forall|i: int, k: int|
                0 <= i < v && 0 <= k < e.writes@[i].write_units@.len() ==> !off_host(
                    *d,
                    *f,
                    (#[trigger] e.writes@[i].write_units@[k]).buffer,
                ),
        decreases e.writes@.len() - v,
    {
        let cs = &e.writes[v].write_units;
        let mut k: usize = 0;
        while k < cs.len()
            invariant
                v < e.writes@.len(),
                *cs == e.writes@[v as int].write_units,
                k <= cs@.len(),
                forall|i: int| 0 <= i < k ==> !off_host(*d, *f, (#[trigger] cs@[i]).buffer),
            decreases cs@.len() - k,
        {
            *steps = steps.saturating_add(1);
            if check_buffer_off_host(d, f, cs[k].buffer.0) {
                assert(off_host(*d, *f, e.writes@[v as int].write_units@[k as int].buffer));
                return true;
            }
            k += 1;
        }
        v += 1;
    }
    false
}

/// Note event `j` of unit `u`.
fn note_event(
    d: &DeploymentData,
    p: &PlanData,
    t: &mut Vec<HostUse>,
    at: (usize, usize),
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        table_true(*d, *p, old(t)@),
        at.0 < p.units@.len() && p.units@[at.0 as int].contract.0 < d.contracts@.len(),
        at.1 < d.contracts@[p.units@[at.0 as int].contract.0 as int].events@.len(),
    ensures
        table_true(*d, *p, final(t)@),
        grows(old(t)@, final(t)@),
        r is Ok ==> event_noted(*d, p.frame, final(t)@, event_at(*d, *p, at.0 as int, at.1 as int)),
{
    proof {
        reveal(event_noted);
    }
    let listed = d.contracts.len();
    let c = p.units[at.0].contract.0 as usize;
    assert(c < listed && c as int == p.units@[at.0 as int].contract.0 as int);
    let e = &d.contracts[c].events[at.1];
    assert(*e == event_at(*d, *p, at.0 as int, at.1 as int));
    let host = match find_event_runner(d, e) {
        Some(h) => h,
        None => {
            if check_views_off(d, &p.frame, &e.reads, steps) && check_views_off(
                d,
                &p.frame,
                &e.writes,
                steps,
            ) && first_host_fact(d, &p.frame, &e.int_post, steps).is_none() {
                return Ok(());
            }
            return Err(NOT_A_COPY);
        },
    };
    if !check_posts_moved_by_event(d, &p.frame, e, steps) {
        return Err(FACT_ELSEWHERE);
    }
    let up = check_event_writes_device_buffer(d, &p.frame, e, steps);
    let by = By { host, device: e.launches[0].device, up, unit: at.0, event: at.1 };
    note_reads(d, p, t, by, &e.reads, steps)?;
    let ghost a = t@;
    note_writes(d, p, t, by, &e.writes, steps)?;
    proof {
        lemma_reads_kept(
            *d,
            p.frame,
            (by.host, by.device, by.up),
            a,
            t@,
            e.reads@,
            e.reads@.len() as int,
        );
    }
    Ok(())
}

/// The buffer rows of a plan, with nothing noted.
fn build_host_use_table(d: &DeploymentData, p: &PlanData, steps: &mut u64) -> (t: Vec<HostUse>)
    ensures
        table_true(*d, *p, t@),
{
    let none = HostUse {
        read: false,
        copy_reads: false,
        filled: None,
        landed: None,
        host_device: None,
        card: None,
        several_copy_devices: false,
        stays: false,
    };
    let mut t: Vec<HostUse> = Vec::new();
    while t.len() < p.frame.buffers.len()
        invariant
            t@.len() <= p.frame.buffers@.len(),
            forall|b: int| 0 <= b < t@.len() ==> #[trigger] t@[b] == none,
            !none.copy_reads && none.filled is None && none.landed is None,
        decreases p.frame.buffers@.len() - t@.len(),
    {
        *steps = steps.saturating_add(1);
        t.push(none);
    }
    proof {
        reveal(table_true);
    }
    t
}

/// The buffer has one use; else why not.
fn check_one_use(h: &HostUse) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> one_use(*h),
{
    if (h.filled.is_some() && h.landed.is_some()) || (h.read && h.filled.is_some()) || (h.copy_reads
        && h.landed.is_some()) || (h.read && h.copy_reads) {
        return Err(TWO_USES);
    }
    Ok(())
}

/// The host row and the size of buffer `b`, when it lies on a host, on one tile whose size no
/// argument changes.
fn find_host_placement(d: &DeploymentData, f: &FrameData, b: usize) -> (r: Option<(u64, i64)>)
    ensures
        r matches Some(at) ==> placed(*d, *f, b as int, at),
{
    if !buffer_ok(f, b) {
        return None;
    }
    let x = &f.buffers[b];
    let listed = f.allocs.len();
    let i = x.alloc as usize;
    assert(i < listed && i as int == x.alloc as int);
    let a = &f.allocs[i];
    if x.count != 1 || !check_device_is_host(d, a.device) {
        return None;
    }
    let tiles = a.tiles.len();
    let k = x.first as usize;
    assert(k < tiles && k as int == x.first as int);
    let n = &a.tiles[k];
    if !n.terms.is_empty() || !n.stride_terms.is_empty() {
        return None;
    }
    proof {
        reveal(placed);
    }
    Some((a.device, n.constant))
}

/// Buffer `b` of plan `q` as one that only copies of one card use, one way (`out`: they write it).
fn find_single_card_use(d: &DeploymentData, q: usize, t: &[HostUse], b: usize, out: bool) -> (r:
    Option<Lone>)
    requires
        q < d.plans@.len(),
        b < t@.len(),
        one_use(t@[b as int]),
        if out {
            t@[b as int].landed is Some
        } else {
            t@[b as int].copy_reads && t@[b as int].filled is None
        },
    ensures
        r matches Some(x) ==> x.buffer == b && listed_lone(*d, q as int, t@, x, out),
{
    let h = &t[b];
    if h.read || h.several_copy_devices || h.stays {
        return None;
    }
    match (h.card, find_host_placement(d, &d.plans[q].frame, b)) {
        (Some(card), Some((row, size))) => Some(
            Lone { plan: q, buffer: b, card, host_device: row, size },
        ),
        _ => None,
    }
}

/// The table of plan `q`, when each of its units is noted and each buffer has one use. `needs` gets
/// the buffers that the readbacks of some plan have to fill, `outs` those that this plan's
/// readbacks may fill for another.
fn note_plan(
    d: &DeploymentData,
    q: usize,
    needs: &mut Vec<Lone>,
    outs: &mut Vec<Lone>,
    steps: &mut u64,
) -> (r: Result<Vec<HostUse>, Refusal>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        plan_good(*d, q as int),
        all_lone(*d, old(needs)@, false) && all_lone(*d, old(outs)@, true),
    ensures
        r matches Ok(t) ==> {
            &&& plan_noted(*d, d.plans@[q as int], t@)
            &&& needs_listed(q as int, t@, final(needs)@) && old(needs)@.is_prefix_of(final(needs)@)
            &&& all_lone(*d, final(needs)@, false) && all_lone(*d, final(outs)@, true)
        },
{
    let ghost (n0, o0) = (needs@, outs@);
    let p = &d.plans[q];
    let at = Site { plan: Some(q as u64), ..Site::none() };
    let mut t = build_host_use_table(d, p, steps);
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            table_true(*d, *p, t@),
            forall|i: int|
                0 <= i < u ==> contract_noted(
                    *d,
                    p.frame,
                    t@,
                    d.contracts@[(#[trigger] p.units@[i]).contract.0 as int],
                ),
        decreases p.units@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        *steps = steps.saturating_add(1);
        let ghost a = t@;
        if let Err((cause, j)) = note_unit(d, p, &mut t, u, steps) {
            let site = Site { unit: Some(UnitIx(u as u64)), ..at };
            return Err(
                Refusal::Failed { rule: Rule::Devices, cause, site, values: vec![j as i64] },
            );
        }
        proof {
            assert forall|i: int| 0 <= i < u implies contract_noted(
                *d,
                p.frame,
                t@,
                d.contracts@[(#[trigger] p.units@[i]).contract.0 as int],
            ) by {
                lemma_contract_kept(
                    *d,
                    p.frame,
                    a,
                    t@,
                    d.contracts@[p.units@[i].contract.0 as int],
                );
            }
        }
        u += 1;
    }
    proof {
        reveal(needs_listed_below);
    }
    let mut b: usize = 0;
    while b < t.len()
        invariant
            b <= t@.len(),
            q < d.plans@.len(),
            forall|i: int| 0 <= i < b ==> one_use(#[trigger] t@[i]),
            n0.is_prefix_of(needs@) && o0.is_prefix_of(outs@),
            forall|i: int|
                n0.len() <= i < needs@.len() ==> listed_lone(
                    *d,
                    q as int,
                    t@,
                    #[trigger] needs@[i],
                    false,
                ),
            forall|i: int|
                o0.len() <= i < outs@.len() ==> listed_lone(
                    *d,
                    q as int,
                    t@,
                    #[trigger] outs@[i],
                    true,
                ),
            needs_listed_below(q as int, t@, b as int, needs@),
        decreases t@.len() - b,
    {
        *steps = steps.saturating_add(1);
        if let Err(cause) = check_one_use(&t[b]) {
            return Err(
                Refusal::Failed { rule: Rule::Devices, cause, site: at, values: vec![b as i64] },
            );
        }
        if t[b].copy_reads && t[b].filled.is_none() {
            match find_single_card_use(d, q, &t, b, false) {
                Some(x) => {
                    proof {
                        lemma_listed_next(q as int, t@, b as int, needs@, x);
                    }
                    needs.push(x);
                },
                None => return Err(
                    Refusal::Failed {
                        rule: Rule::Devices,
                        cause: NOT_FILLED,
                        site: at,
                        values: vec![b as i64],
                    },
                ),
            }
        } else if t[b].landed.is_some() {
            if let Some(x) = find_single_card_use(d, q, &t, b, true) {
                outs.push(x);
            }
        }
        proof {
            // A buffer that needs no filler adds nothing to the list.
            reveal(needs_listed_below);
        }
        b += 1;
    }
    proof {
        reveal(plan_noted);
        lemma_all_lone(*d, q as int, t@, n0, needs@, false);
        lemma_all_lone(*d, q as int, t@, o0, outs@, true);
    }
    Ok(t)
}

/// Note every event of unit `u`; else why not, and the event.
fn note_unit(
    d: &DeploymentData,
    p: &PlanData,
    t: &mut Vec<HostUse>,
    u: usize,
    steps: &mut u64,
) -> (r: Result<(), (&'static str, usize)>)
    requires
        table_true(*d, *p, old(t)@),
        u < p.units@.len() && p.units@[u as int].contract.0 < d.contracts@.len(),
    ensures
        table_true(*d, *p, final(t)@),
        grows(old(t)@, final(t)@),
        r is Ok ==> contract_noted(
            *d,
            p.frame,
            final(t)@,
            d.contracts@[p.units@[u as int].contract.0 as int],
        ),
{
    let listed = d.contracts.len();
    let c = p.units[u].contract.0 as usize;
    assert(c < listed && c as int == p.units@[u as int].contract.0 as int);
    let k = &d.contracts[c];
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            u < p.units@.len() && p.units@[u as int].contract.0 < d.contracts@.len(),
            *k == d.contracts@[p.units@[u as int].contract.0 as int],
            j <= k.events@.len(),
            table_true(*d, *p, t@),
            grows(old(t)@, t@),
            forall|i: int| 0 <= i < j ==> event_noted(*d, p.frame, t@, #[trigger] k.events@[i]),
        decreases k.events@.len() - j,
    {
        let ghost a = t@;
        if let Err(cause) = note_event(d, p, t, (u, j), steps) {
            return Err((cause, j));
        }
        proof {
            assert forall|i: int| 0 <= i < j implies event_noted(
                *d,
                p.frame,
                t@,
                #[trigger] k.events@[i],
            ) by {
                lemma_event_kept(*d, p.frame, a, t@, k.events@[i]);
            }
        }
        j += 1;
    }
    proof {
        reveal(contract_noted);
    }
    Ok(())
}

// ---------------------------------------------------------------- Executable: the second pass
fn check_argument_host_use(d: &DeploymentData, f: &FrameData, t: &[HostUse], a: &ArgData) -> (r:
    Result<(), &'static str>)
    ensures
        r is Ok ==> arg_good(*d, *f, t@, *a),
{
    match a {
        ArgData::Ptr { buffer, .. } => {
            if buffer.0 >= t.len() as u64 || check_buffer_off_host(d, f, buffer.0) {
                return Ok(());
            }
            let h = &t[buffer.0 as usize];
            if h.filled.is_some() || h.landed.is_some() || h.copy_reads {
                Ok(())
            } else {
                Err(INBOX_POINTER)
            }
        },
        ArgData::Scalar { .. } | ArgData::Null => Ok(()),
    }
}

fn check_launch_host_use(
    d: &DeploymentData,
    f: &FrameData,
    t: &[HostUse],
    l: &LaunchData,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> launch_good(*d, *f, t@, *l),
{
    proof {
        reveal(launch_good);
    }
    if check_device_is_host(d, l.device) {
        return Ok(());
    }
    let mut i: usize = 0;
    while i < l.args.len()
        invariant
            i <= l.args@.len(),
            forall|x: int| 0 <= x < i ==> arg_good(*d, *f, t@, #[trigger] l.args@[x]),
        decreases l.args@.len() - i,
    {
        *steps = steps.saturating_add(1);
        check_argument_host_use(d, f, t, &l.args[i])?;
        i += 1;
    }
    Ok(())
}

/// The pointers of the contract's launches are good; else why not, and the event.
fn check_contract_host_use(
    d: &DeploymentData,
    f: &FrameData,
    t: &[HostUse],
    k: &ContractData,
    steps: &mut u64,
) -> (r: Result<(), (&'static str, usize)>)
    ensures
        r is Ok ==> contract_args_good(*d, *f, t@, *k),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|x: int, l: int|
                0 <= x < j && 0 <= l < k.events@[x].launches@.len() ==> launch_good(
                    *d,
                    *f,
                    t@,
                    #[trigger] k.events@[x].launches@[l],
                ),
        decreases k.events@.len() - j,
    {
        let ls = &k.events[j].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                j < k.events@.len(),
                *ls == k.events@[j as int].launches,
                l <= ls@.len(),
                forall|y: int| 0 <= y < l ==> launch_good(*d, *f, t@, #[trigger] ls@[y]),
            decreases ls@.len() - l,
        {
            *steps = steps.saturating_add(1);
            if let Err(cause) = check_launch_host_use(d, f, t, &ls[l], steps) {
                return Err((cause, j));
            }
            l += 1;
        }
        j += 1;
    }
    proof {
        reveal(contract_args_good);
    }
    Ok(())
}

/// What the two passes show of plan `q`, once the buffers that it needs filled are kept sources.
#[verifier::opaque]
spec fn plan_uses(d: Deployment, q: nat) -> bool {
    &&& forall|b: BufferId| #[trigger] host_buffer_users(d, q, b) && host_buffer_one_use(d, q, b)
    &&& forall|u: int, j: int, l: int|
        #![trigger contract_of(d, q, u).events[j].launches[l]]
        plan_event(d, q, u, j) && 0 <= l < contract_of(d, q, u).events[j].launches.len()
            ==> launch_off_inboxes(d, q, contract_of(d, q, u).events[j].launches[l])
}

fn check_plan_host_use(
    d: &DeploymentData,
    q: usize,
    needs: &mut Vec<Lone>,
    outs: &mut Vec<Lone>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        plan_good(*d, q as int),
        all_lone(*d, old(needs)@, false) && all_lone(*d, old(outs)@, true),
    ensures
        r is Ok ==> {
            &&& all_kept(d.den(), final(needs)@) ==> plan_uses(d.den(), q as nat)
            &&& old(needs)@.is_prefix_of(final(needs)@)
            &&& all_lone(*d, final(needs)@, false) && all_lone(*d, final(outs)@, true)
        },
{
    let t = note_plan(d, q, needs, outs, steps)?;
    let p = &d.plans[q];
    let listed = d.contracts.len();
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            listed == d.contracts@.len(),
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            forall|i: int|
                0 <= i < u ==> contract_args_good(
                    *d,
                    p.frame,
                    t@,
                    d.contracts@[(#[trigger] p.units@[i]).contract.0 as int],
                ),
        decreases p.units@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        *steps = steps.saturating_add(1);
        let c = p.units[u].contract.0 as usize;
        assert(c < listed && c as int == p.units@[u as int].contract.0 as int);
        if let Err((cause, j)) = check_contract_host_use(d, &p.frame, &t, &d.contracts[c], steps) {
            let site = Site { plan: Some(q as u64), unit: Some(UnitIx(u as u64)), ..Site::none() };
            return Err(
                Refusal::Failed { rule: Rule::Devices, cause, site, values: vec![j as i64] },
            );
        }
        u += 1;
    }
    proof {
        if all_kept(d.den(), needs@) {
            lemma_plan_uses(*d, q as int, t@, needs@);
        }
    }
    Ok(())
}

/// Some buffer of `outs` is filled by the card of `x`, on its host row, and has its size, in a plan
/// that can run. `runs` is the last plan of which that was shown.
fn check_kept_source_filled(
    d: &DeploymentData,
    x: Lone,
    outs: &[Lone],
    runs: &mut Option<usize>,
    steps: &mut u64,
) -> (r: bool)
    requires
        lone(*d, x, false),
        all_lone(*d, outs@, true),
        *old(runs) matches Some(q) ==> can_run(d.den(), q as nat),
    ensures
        r ==> kept_source(d.den(), x.plan as nat, BufferId(x.buffer as nat)),
        *final(runs) matches Some(q) ==> can_run(d.den(), q as nat),
{
    let mut i: usize = 0;
    while i < outs.len()
        invariant
            i <= outs@.len(),
            lone(*d, x, false),
            all_lone(*d, outs@, true),
            *runs matches Some(q) ==> can_run(d.den(), q as nat),
        decreases outs@.len() - i,
    {
        *steps = steps.saturating_add(1);
        let y = outs[i];
        if y.card == x.card && y.host_device == x.host_device && y.size == x.size {
            proof {
                reveal(all_lone);
                assert(outs@[i as int] == y);
                assert(y.plan < d.plans@.len()) by {
                    reveal(lone);
                }
            }
            let shown = match *runs {
                Some(q) => q == y.plan,
                None => false,
            };
            if shown || runs::check_can_run(d, y.plan, steps) {
                proof {
                    lemma_fits(*d, x, y);
                }
                *runs = Some(y.plan);
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Each buffer of `needs` is one that the readbacks of some plan fill; else the first that is none.
fn check_kept_sources_filled(
    d: &DeploymentData,
    needs: &[Lone],
    outs: &[Lone],
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        all_lone(*d, needs@, false),
        all_lone(*d, outs@, true),
    ensures
        r is Ok ==> all_kept(d.den(), needs@),
{
    let mut runs: Option<usize> = None;
    let mut i: usize = 0;
    while i < needs.len()
        invariant
            runs matches Some(q) ==> can_run(d.den(), q as nat),
            i <= needs@.len(),
            all_lone(*d, needs@, false),
            all_lone(*d, outs@, true),
            forall|k: int|
                0 <= k < i ==> kept_source(
                    d.den(),
                    (#[trigger] needs@[k]).plan as nat,
                    BufferId(needs@[k].buffer as nat),
                ),
        decreases needs@.len() - i,
    {
        let x = needs[i];
        proof {
            reveal(all_lone);
            assert(needs@[i as int] == x);
        }
        if !check_kept_source_filled(d, x, outs, &mut runs, steps) {
            let site = Site { plan: Some(x.plan as u64), ..Site::none() };
            return Err(
                Refusal::Failed {
                    rule: Rule::Devices,
                    cause: NOT_FILLED,
                    site,
                    values: vec![x.buffer as i64],
                },
            );
        }
        i += 1;
    }
    proof {
        reveal(all_kept);
    }
    Ok(())
}

/// **Every host buffer has one use, and no driver gets an inbox's address.** A refusal names the
/// plan, the unit where one unit is at fault, and as its value the event, or the buffer when the
/// units together are at fault. It builds on `check_host_static`, which runs first.
pub fn check_host_uses(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
        plans_good(*d),
    ensures
        r is Ok ==> host_buffers_have_one_use(d.den()) && inboxes_off_drivers(d.den()),
{
    // The buffers that uploads read and nothing in their plan writes, and those that only readbacks
    // name.
    let (mut needs, mut outs): (Vec<Lone>, Vec<Lone>) = (Vec::new(), Vec::new());
    proof {
        reveal(all_lone);
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            input_bounds_ok(*d),
            plans_good(*d),
            q <= d.plans@.len(),
            all_lone(*d, needs@, false) && all_lone(*d, outs@, true),
            forall|i: nat| i < q && all_kept(d.den(), needs@) ==> #[trigger] plan_uses(d.den(), i),
        decreases d.plans@.len() - q,
    {
        assert(plan_good(*d, q as int));
        let ghost was = needs@;
        check_plan_host_use(d, q, &mut needs, &mut outs, steps)?;
        proof {
            assert(all_kept(d.den(), needs@) ==> all_kept(d.den(), was)) by {
                reveal(all_kept);
                assert forall|i: int|
                    all_kept(d.den(), needs@) && 0 <= i < was.len() implies kept_source(
                    d.den(),
                    (#[trigger] was[i]).plan as nat,
                    BufferId(was[i].buffer as nat),
                ) by {
                    assert(needs@[i] == was[i]);
                }
            }
        }
        q += 1;
    }
    check_kept_sources_filled(d, &needs, &outs, steps)?;
    proof {
        lemma_uses(*d);
    }
    Ok(())
}

} // verus!
