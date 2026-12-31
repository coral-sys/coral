//! The host read: how the bytes a client receives leave the plan.
//!
//! A readback copies the sampled tokens into a buffer of the reading host thread, which has its own
//! row in the device table. The plan's exit states the tokens on that host buffer (a `Stores`
//! fact), and one host unit reads them there. The readback copies the whole buffer, and the host
//! reads the whole block that it copied: a record may have fewer live rows than its plan has places
//! for, and the fact names the live ones only, a part of the block. The engine sends only what that
//! unit loaded. `check_host_reads` decides, for every plan:
//!
//! - every exit fact on host memory lies on one host row, and is found with no guard and no index
//!   word;
//! - its block is read here, or left where a copy put it (below). Read:
//! - one unit on that row reads one plain block of constant length, which holds the fact's view at
//!   every argument the plan admits (`block_holds`), and stores nothing;
//! - the last unit before it that may write into the block is one copy, and it writes exactly the
//!   block;
//! - every unit that may write into the block has a direct edge to it: an earlier unit of its
//!   stream, or one it waits for;
//! - nothing else runs on a row where the host reads such a fact, in any plan, but the reads of a
//!   plan that only proposes (below).
//!
//! **A block that stays where the copy put it.** A plan that takes a request's pages to the host's
//! memory has a fact about each page there, and no reader: a later record copies the page back.
//! Such a fact needs no read if its plan computes nothing, exactly one unit of the plan names the
//! place, and that unit is one copy of the driver from a device to a host which writes one whole
//! block that has every cell of the fact (`left_there`). A plan that makes a word computes
//! something, so its words must be read. Such a fact does not make its row a reading row: no host
//! code of its plan touches the block, so it may lie where another host thread works. The bytes
//! that the fact speaks of are still the ones that the copy brought, all of them, with nothing
//! written after it. What the slot holds once the copy has ended is `readback_bytes` (assumption
//! `record-op`), on which a read rests too; the host does not look at it.
//!
//! **A read that no fact names.** A plan whose calls only propose states no value, so its words
//! come back to the host with no exit fact. Such a read is taken in such a plan alone (`mute`,
//! which the caller decides: `proposes`), and by the same rules: one unit reads one block and
//! stores nothing, the last unit that may write there is one copy of exactly that block, and every
//! such unit comes before the read (`reads_block`). So the bytes that arrive are the ones that the
//! copy brought. **What they mean is said nowhere.**
//!
//! "May write" compares tiles, never addresses. What the read loads at run time, and that the next
//! readback waits for it, is the run's part (the core's `emission_read` and
//! `unordered_invocations_disjoint`).
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::place::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::*;
use crate::copy::holds::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The refusal cause of an exit fact with a cell in a buffer, an allocation or a device that is not
/// listed.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const UNKNOWN_BUFFER: &'static str =
    "an exit fact names a buffer, an allocation or a device that is not listed";

/// The refusal cause of an exit fact that has a cell on a host row and another cell on another row.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const TWO_ROWS: &'static str = "an exit fact on host memory lies on more than one device row";

/// The refusal cause of an exit fact on host memory that has a guard or loads an index word.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NOT_PLAIN_FACT: &'static str =
    "an exit fact on host memory has a guard or loads an index word";

/// The refusal cause of an exit fact on host memory that no unit reads and that no single copy left
/// there (`left_there`).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NO_READ: &'static str =
    "no unit reads one plain block that holds the exit fact's view on its host row and stores nothing, nor did one copy alone leave it there";

/// The refusal cause of a read whose block is not exactly what one copy, the last writer before it,
/// brought.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NOT_COPIED: &'static str =
    "the block the host reads is not exactly what the last unit before it that may write there copies in";

/// The refusal cause of a unit that may write into the block and that the read does not directly
/// follow or wait for.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NOT_ORDERED: &'static str =
    "a unit that may write into the block the host reads has no direct edge to the read";

/// The refusal cause of work on a reading host row that is no read which the plan may have there
/// (`only_reads`).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OTHER_WORK: &'static str =
    "a unit that is not the read of one of its plan's exit facts runs on the reading host row";

// ---------------------------------------------------------------- Statements
/// The view of exit fact `x`, if it states stored values.
spec fn exit_view(p: PlanData, x: int) -> Option<ViewData> {
    match p.exit@[x] {
        AssertData::Stores { view, target: _ } => Some(view),
        _ => None,
    }
}

/// The device row buffer `b` lies on.
spec fn buffer_row(f: FrameData, b: int) -> int {
    f.allocs@[f.buffers@[b].alloc as int].device as int
}

/// Row `r` is a host.
spec fn host_row(d: DeploymentData, r: int) -> bool {
    0 <= r < d.devices@.len() && d.devices@[r].kind is Host
}

/// Cell `c` lies on a host row.
spec fn cell_on_host(d: DeploymentData, f: FrameData, c: CellData) -> bool {
    host_row(d, buffer_row(f, c.buffer.0 as int))
}

/// Some cell of the view lies on a host row.
spec fn on_host(d: DeploymentData, f: FrameData, v: ViewData) -> bool {
    exists|k: int| 0 <= k < v.cells@.len() && cell_on_host(d, f, #[trigger] v.cells@[k])
}

/// The row of the view's first cell.
spec fn view_row(f: FrameData, v: ViewData) -> int {
    buffer_row(f, v.cells@[0].buffer.0 as int)
}

/// Cell `c` names a listed buffer on row `r` and loads no index word.
spec fn cell_on(f: FrameData, c: CellData, r: int) -> bool {
    buffer_wf(f, c.buffer.0 as int) && buffer_row(f, c.buffer.0 as int) == r
        && c.offset.words@.len() == 0
}

/// The view lies on one host row, with no guard and no index word.
spec fn plain_on_row(d: DeploymentData, f: FrameData, v: ViewData) -> bool {
    &&& v.cells@.len() > 0 && v.guards@.len() == 0 && host_row(d, view_row(f, v))
    &&& forall|k: int|
        0 <= k < v.cells@.len() ==> cell_on(f, #[trigger] v.cells@[k], view_row(f, v))
    &&& forall|k: int|
        0 <= k < v.write_units@.len() ==> (#[trigger] v.write_units@[k]).offset.words@.len() == 0
}

/// The two views read the same bytes, whatever the arguments: the same box, guards and cells.
// verus-lint: allow(no-new-open-spec): four field comparisons; readback_covers states it
pub open spec fn same_reads(v: View, w: View) -> bool {
    v.rank == w.rank && v.bounds == w.bounds && v.guards == w.guards && v.cells == w.cells
}

/// The launch's call is its code alone: no argument slot, an empty grid and block, no communicator.
spec fn bare_call(l: LaunchData) -> bool {
    l.args@.len() == 0 && l.grid@.len() == 0 && l.block@.len() == 0 && l.comm is None
}

/// The first view that the contract's first event reads: for a host's read, the block.
spec fn read_of(k: ContractData) -> ViewData {
    k.events@[0].reads@[0]
}

/// The contract is one launch on row `r` that reads one block, which holds `v`, and stores nothing.
/// The launch's call is its code alone (no argument, grid, block or communicator) and the event
/// states nothing at its end. The contract takes no input, computes nothing and gives no output.
spec fn reads_only(f: FrameData, k: ContractData, r: int, v: ViewData) -> bool {
    &&& k.events@.len() == 1 && k.inputs@.len() == 0 && k.body@.len() == 0 && k.outputs@.len() == 0
    &&& k.events@[0].launches@.len() == 1 && k.events@[0].launches@[0].device == r
        && k.events@[0].launches@[0].peer is None
    &&& bare_call(k.events@[0].launches@[0]) && k.events@[0].int_post@.len() == 0
    &&& k.events@[0].writes@.len() == 0
    &&& k.events@[0].reads@.len() == 1 && block_holds(f, read_of(k), v)
}

/// Write unit `c` may share a byte with view `v`: their buffers share a tile.
spec fn cell_meets(f: FrameData, c: CellData, v: ViewData) -> bool {
    exists|k: int|
        0 <= k < v.cells@.len() && !tiles_apart(
            f.den(),
            BufferId(c.buffer.0 as nat),
            BufferId((#[trigger] v.cells@[k]).buffer.0 as nat),
        )
}

/// Some write view of the contract may store into a byte of `v`.
spec fn may_write(f: FrameData, k: ContractData, v: ViewData) -> bool {
    exists|j: int, w: int, u: int|
        0 <= j < k.events@.len() && 0 <= w < k.events@[j].writes@.len() && 0 <= u
            < k.events@[j].writes@[w].write_units@.len() && cell_meets(
            f,
            #[trigger] k.events@[j].writes@[w].write_units@[u],
            v,
        )
}

/// The contract of unit `u`.
spec fn contract_at(d: DeploymentData, p: PlanData, u: int) -> ContractData {
    d.contracts@[p.units@[u].contract.0 as int]
}

/// Unit `u` of plan `p` is a listed unit with a listed contract.
spec fn unit_at(d: DeploymentData, p: PlanData, u: int) -> bool {
    0 <= u < p.units@.len() && p.units@[u].contract.0 < d.contracts@.len()
}

/// The two views have one box, with the same guards, and view `w` stores in the cells of `b`.
spec fn stores_block(w: ViewData, b: ViewData) -> bool {
    let (x, y) = (w.den(), b.den());
    x.rank == y.rank && x.bounds == y.bounds && x.guards == y.guards && x.write_units == y.cells
}

/// The contract is one copy between devices (its one launch names a peer), and all that it writes
/// is block `b`.
spec fn copies(k: ContractData, b: ViewData) -> bool {
    &&& k.events@.len() == 1 && k.events@[0].launches@.len() == 1
        && k.events@[0].launches@[0].peer is Some
    &&& k.events@[0].writes@.len() == 1 && stores_block(k.events@[0].writes@[0], b)
}

/// No unit from `from` up to `u` may write into a byte of `v`.
spec fn none_writes(d: DeploymentData, p: PlanData, from: int, u: int, v: ViewData) -> bool {
    forall|x: int| from <= x < u ==> !may_write(p.frame, #[trigger] contract_at(d, p, x), v)
}

/// Unit `w` is the last before unit `u` that may write into block `b`, and it copies exactly that
/// block.
spec fn copied_in(d: DeploymentData, p: PlanData, w: int, u: int, b: ViewData) -> bool {
    0 <= w < u && unit_at(d, p, w) && copies(contract_at(d, p, w), b) && none_writes(
        d,
        p,
        w + 1,
        u,
        b,
    )
}

/// Unit `u` is the read of view `v`: it reads one block, which holds `v`, and stores nothing; a
/// copy before it wrote exactly that block; and every unit that may write into the block has a
/// direct edge to it.
spec fn is_host_read_of(d: DeploymentData, p: PlanData, u: int, v: ViewData) -> bool {
    &&& unit_at(d, p, u) && reads_only(p.frame, contract_at(d, p, u), view_row(p.frame, v), v)
    &&& exists|w: int| #[trigger] copied_in(d, p, w, u, read_of(contract_at(d, p, u)))
    &&& forall|w: int|
        0 <= w < p.units@.len() ==> {
            ||| !may_write(p.frame, #[trigger] contract_at(d, p, w), read_of(contract_at(d, p, u)))
            ||| direct(p.units@, w as nat, u as nat)
        }
}

/// Some cell or write unit of view `x` may share a byte with view `v`.
spec fn view_meets(f: FrameData, x: ViewData, v: ViewData) -> bool {
    ||| exists|c: int| 0 <= c < x.cells@.len() && cell_meets(f, #[trigger] x.cells@[c], v)
    ||| exists|c: int|
        0 <= c < x.write_units@.len() && cell_meets(f, #[trigger] x.write_units@[c], v)
}

/// Some event of the contract reads or writes where view `v` lies.
spec fn names_place(f: FrameData, k: ContractData, v: ViewData) -> bool {
    exists|j: int, w: int|
        0 <= j < k.events@.len() && ({
            ||| 0 <= w < k.events@[j].reads@.len() && #[trigger] view_meets(
                f,
                k.events@[j].reads@[w],
                v,
            )
            ||| 0 <= w < k.events@[j].writes@.len() && #[trigger] view_meets(
                f,
                k.events@[j].writes@[w],
                v,
            )
        })
}

/// The contract is one copy from a device to a host, and what it writes is one block, whole, that
/// has every cell of `v`.
spec fn copies_view_to_host(d: DeploymentData, f: FrameData, k: ContractData, v: ViewData) -> bool {
    let (e, b) = (k.events@[0], k.events@[0].writes@[0]);
    &&& copies(k, b) && block_has(f, b, v) && !host_row(d, e.launches@[0].device as int)
    &&& e.launches@[0].peer matches Some(h) && host_row(d, h as int)
}

/// **Unit `w` left view `v` where it lies**: it brought the block, no other unit of the plan names
/// the place, and no unit computes anything.
spec fn left_there(d: DeploymentData, p: PlanData, w: int, v: ViewData) -> bool {
    &&& unit_at(d, p, w) && copies_view_to_host(d, p.frame, contract_at(d, p, w), v)
    &&& forall|u: int|
        0 <= u < p.units@.len() ==> (#[trigger] contract_at(d, p, u)).body@.len() == 0
    &&& forall|u: int|
        0 <= u < p.units@.len() && u != w ==> !names_place(
            p.frame,
            #[trigger] contract_at(d, p, u),
            v,
        )
}

/// Every cell of the view names a listed buffer.
spec fn exit_cells_listed(f: FrameData, v: ViewData) -> bool {
    forall|k: int|
        0 <= k < v.cells@.len() ==> buffer_wf(f, (#[trigger] v.cells@[k]).buffer.0 as int)
}

/// Unit `u` of plan `p` reads on row `r` one block that a copy brought there: the read of the block
/// itself (`is_host_read_of`), whatever it means.
spec fn reads_block(d: DeploymentData, p: PlanData, u: int, r: int) -> bool {
    let b = read_of(contract_at(d, p, u));
    plain_on_row(d, p.frame, b) && view_row(p.frame, b) == r && is_host_read_of(d, p, u, b)
}

/// Exit fact `x` of plan `p` names listed buffers; if it states values on host memory, it is plain
/// on one row and has its read, or one copy alone left the values there.
spec fn fact_read(d: DeploymentData, p: PlanData, x: int) -> bool {
    exit_view(p, x) matches Some(v) ==> exit_cells_listed(p.frame, v) && (on_host(d, p.frame, v)
        ==> plain_on_row(d, p.frame, v) && {
        ||| exists|u: int| #[trigger] is_host_read_of(d, p, u, v)
        ||| exists|w: int| #[trigger] left_there(d, p, w, v)
    })
}

/// Exit fact `x` of plan `p` states values on host row `r`.
spec fn fact_on(d: DeploymentData, p: PlanData, x: int, r: int) -> bool {
    0 <= x < p.exit@.len() && (exit_view(p, x) matches Some(v) && on_host(d, p.frame, v)
        && view_row(p.frame, v) == r)
}

/// One copy alone left the values of exit fact `x` where they lie, and no host reads them.
spec fn fact_left(d: DeploymentData, p: PlanData, x: int) -> bool {
    exit_view(p, x) matches Some(v) && exists|w: int| #[trigger] left_there(d, p, w, v)
}

/// Some plan's exit states values on row `r` that the host reads: a reading thread's row.
spec fn reading_row(d: DeploymentData, r: int) -> bool {
    exists|q: int, x: int|
        0 <= q < d.plans@.len() && #[trigger] fact_on(d, d.plans@[q], x, r) && !fact_left(
            d,
            d.plans@[q],
            x,
        )
}

/// Some launch of the contract runs on row `r`.
spec fn runs_on(k: ContractData, r: int) -> bool {
    exists|j: int, l: int|
        0 <= j < k.events@.len() && 0 <= l < k.events@[j].launches@.len()
            && #[trigger] k.events@[j].launches@[l].device == r
}

/// Unit `u` of plan `p` only reads one of the plan's exit facts on row `r`.
spec fn reads_a_fact(d: DeploymentData, p: PlanData, u: int, r: int) -> bool {
    exists|x: int| #[trigger]
        fact_on(d, p, x, r) && reads_only(p.frame, contract_at(d, p, u), r, exit_view(p, x)->Some_0)
}

/// Unit `u` of plan `p` does nothing on row `r`, or only reads there: one of the plan's exit facts,
/// or, in a plan that is `mute`, a block.
spec fn only_reads(d: DeploymentData, p: PlanData, mute: bool, u: int, r: int) -> bool {
    runs_on(contract_at(d, p, u), r) ==> reads_a_fact(d, p, u, r) || mute && reads_block(d, p, u, r)
}

/// **The host reads of every plan are sound** (module doc). `mute`: which plans only propose, by
/// index.
pub closed spec fn host_reads_ok(d: DeploymentData, mute: Seq<bool>) -> bool {
    &&& mute.len() == d.plans@.len()
    &&& forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].exit@.len() ==> #[trigger] fact_read(
            d,
            d.plans@[q],
            x,
        )
    &&& forall|q: int, u: int, r: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() && reading_row(d, r)
            ==> #[trigger] only_reads(d, d.plans@[q], mute[q], u, r)
}

// ---------------------------------------------------------------- Views
/// The row of buffer `b`, if the frame lists it.
fn find_buffer_device(f: &FrameData, b: u64) -> (r: Option<u64>)
    ensures
        r matches Some(x) ==> buffer_wf(*f, b as int) && x == buffer_row(*f, b as int),
{
    if b >= f.buffers.len() as u64 {
        return None;
    }
    let i = b as usize;
    assert(i as int == b as int);
    if !buffer_ok(f, i) {
        return None;
    }
    if f.buffers[i].alloc >= f.allocs.len() as u64 {
        return None;
    }
    Some(f.allocs[f.buffers[i].alloc as usize].device)
}

fn check_is_host_device(d: &DeploymentData, r: u64) -> (ok: bool)
    ensures
        ok == host_row(*d, r as int),
{
    r < d.devices.len() as u64 && matches!(d.devices[r as usize].kind, DeviceKindData::Host)
}

/// No write unit loads an index word: the core counts those words among the bytes a view reads.
fn units_plain(us: &[CellData], steps: &mut u64) -> (r: bool)
    ensures
        r ==> forall|k: int| 0 <= k < us@.len() ==> (#[trigger] us@[k]).offset.words@.len() == 0,
{
    let mut k: usize = 0;
    while k < us.len()
        invariant
            k <= us@.len(),
            forall|i: int| 0 <= i < k ==> (#[trigger] us@[i]).offset.words@.len() == 0,
        decreases us@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !us[k].offset.words.is_empty() {
            return false;
        }
        k += 1;
    }
    true
}

/// The host row of a view that lies on one; `None` for a view on no host row; or why the view is
/// refused.
fn find_view_host(d: &DeploymentData, f: &FrameData, v: &ViewData, steps: &mut u64) -> (r: Result<
    Option<u64>,
    &'static str,
>)
    ensures
        r is Ok ==> exit_cells_listed(*f, *v),
        r matches Ok(None) ==> !on_host(*d, *f, *v),
        r matches Ok(Some(x)) ==> plain_on_row(*d, *f, *v) && on_host(*d, *f, *v) && x == view_row(
            *f,
            *v,
        ),
{
    if v.cells.is_empty() {
        return Ok(None);
    }
    let first = match find_buffer_device(f, v.cells[0].buffer.0) {
        Some(x) => x,
        None => return Err(UNKNOWN_BUFFER),
    };
    let host = check_is_host_device(d, first);
    let mut words = false;
    let mut k: usize = 0;
    while k < v.cells.len()
        invariant
            k <= v.cells@.len(),
            0 < v.cells@.len(),
            first == view_row(*f, *v),
            forall|i: int| 0 <= i < k ==> buffer_wf(*f, (#[trigger] v.cells@[i]).buffer.0 as int),
            host == host_row(*d, first as int),
            host && !words ==> forall|i: int|
                0 <= i < k ==> cell_on(*f, #[trigger] v.cells@[i], first as int),
            !host ==> forall|i: int| 0 <= i < k ==> !cell_on_host(*d, *f, #[trigger] v.cells@[i]),
        decreases v.cells@.len() - k,
    {
        *steps = steps.saturating_add(1);
        let c = &v.cells[k];
        let x = match find_buffer_device(f, c.buffer.0) {
            Some(x) => x,
            None => return Err(UNKNOWN_BUFFER),
        };
        if x != first && (host || check_is_host_device(d, x)) {
            return Err(TWO_ROWS);
        }
        if !c.offset.words.is_empty() {
            words = true;
        }
        k += 1;
    }
    if !host {
        return Ok(None);
    }
    if words || !v.guards.is_empty() || !units_plain(&v.write_units, steps) {
        return Err(NOT_PLAIN_FACT);
    }
    assert(cell_on_host(*d, *f, v.cells@[0]));
    Ok(Some(first))
}

fn cells_same(a: &[CellData], b: &[CellData], steps: &mut u64) -> (r: bool)
    ensures
        r ==> cells_den(a@) == cells_den(b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < a.len()
        invariant
            k <= a@.len() == b@.len(),
            forall|i: int| 0 <= i < k ==> (#[trigger] a@[i]).den() == b@[i].den(),
        decreases a@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if a[k].buffer.0 != b[k].buffer.0 || a[k].width != b[k].width || !affine_eq(
            &a[k].offset,
            &b[k].offset,
        ) {
            return false;
        }
        k += 1;
    }
    assert(cells_den(a@) =~= cells_den(b@));
    true
}

/// `same_reads`, computed.
pub fn check_same_reads(v: &ViewData, w: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> same_reads(v.den(), w.den()),
{
    proof {
        reveal(ViewData::den);
    }
    if v.rank != w.rank || v.bounds.len() != w.bounds.len() || v.guards.len() != w.guards.len() {
        return false;
    }
    if !bounds_guards_eq(&v.bounds, &v.guards, w) || !cells_same(&v.cells, &w.cells, steps) {
        return false;
    }
    assert(linears_den(v.bounds@) =~= linears_den(w.bounds@));
    assert(affines_den(v.guards@) =~= affines_den(w.guards@));
    true
}

// ---------------------------------------------------------------- Units
/// `reads_only`, soundly.
fn check_reads_only(f: &FrameData, k: &ContractData, r: u64, v: &ViewData, steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> reads_only(*f, *k, r as int, *v),
{
    *steps = steps.saturating_add(1);
    let no_body = k.body.is_empty();
    if k.events.len() != 1 || !k.inputs.is_empty() || !no_body || !k.outputs.is_empty() {
        return false;
    }
    let e = &k.events[0];
    if e.launches.len() != 1 || !e.writes.is_empty() || e.reads.len() != 1 {
        return false;
    }
    let l = &e.launches[0];
    let post_ok = e.int_post.is_empty();
    if !l.args.is_empty() || !l.grid.is_empty() || !l.block.is_empty() || l.comm.is_some()
        || !post_ok {
        return false;
    }
    l.device == r && l.peer.is_none() && check_block_holds(f, &e.reads[0], v, steps)
}

fn cell_may_meet_view(f: &FrameData, c: &CellData, v: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        !r ==> !cell_meets(*f, *c, *v),
{
    let mut k: usize = 0;
    while k < v.cells.len()
        invariant
            k <= v.cells@.len(),
            forall|i: int|
                0 <= i < k ==> tiles_apart(
                    f.den(),
                    BufferId(c.buffer.0 as nat),
                    BufferId((#[trigger] v.cells@[i]).buffer.0 as nat),
                ),
        decreases v.cells@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_tiles_apart(f, c.buffer.0, v.cells[k].buffer.0) {
            return true;
        }
        k += 1;
    }
    false
}

/// Some write unit of the event may meet `v`.
fn event_writes(f: &FrameData, e: &EventData, v: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        !r ==> forall|w: int, u: int|
            0 <= w < e.writes@.len() && 0 <= u < e.writes@[w].write_units@.len() ==> !cell_meets(
                *f,
                #[trigger] e.writes@[w].write_units@[u],
                *v,
            ),
{
    let mut w: usize = 0;
    while w < e.writes.len()
        invariant
            w <= e.writes@.len(),
            forall|i: int, u: int|
                0 <= i < w && 0 <= u < e.writes@[i].write_units@.len() ==> !cell_meets(
                    *f,
                    #[trigger] e.writes@[i].write_units@[u],
                    *v,
                ),
        decreases e.writes@.len() - w,
    {
        let us = &e.writes[w].write_units;
        let mut u: usize = 0;
        while u < us.len()
            invariant
                w < e.writes@.len(),
                *us == e.writes@[w as int].write_units,
                u <= us@.len(),
                forall|i: int| 0 <= i < u ==> !cell_meets(*f, #[trigger] us@[i], *v),
            decreases us@.len() - u,
        {
            *steps = steps.saturating_add(1);
            if cell_may_meet_view(f, &us[u], v, steps) {
                return true;
            }
            u += 1;
        }
        w += 1;
    }
    false
}

fn contract_may_write_view(f: &FrameData, k: &ContractData, v: &ViewData, steps: &mut u64) -> (r:
    bool)
    ensures
        !r ==> !may_write(*f, *k, *v),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|i: int, w: int, u: int|
                0 <= i < j && 0 <= w < k.events@[i].writes@.len() && 0 <= u
                    < k.events@[i].writes@[w].write_units@.len() ==> !cell_meets(
                    *f,
                    #[trigger] k.events@[i].writes@[w].write_units@[u],
                    *v,
                ),
        decreases k.events@.len() - j,
    {
        if event_writes(f, &k.events[j], v, steps) {
            return true;
        }
        assert forall|i: int, w: int, u: int|
            0 <= i < j + 1 && 0 <= w < k.events@[i].writes@.len() && 0 <= u
                < k.events@[i].writes@[w].write_units@.len() implies !cell_meets(
            *f,
            #[trigger] k.events@[i].writes@[w].write_units@[u],
            *v,
        ) by {
            if i == j {
                let e = k.events@[j as int];
                assert(!cell_meets(*f, e.writes@[w].write_units@[u], *v));
            }
        }
        j += 1;
    }
    false
}

/// Unit `w` has a direct edge to unit `u`.
fn check_direct_edge(us: &[UnitData], w: usize, u: usize, steps: &mut u64) -> (r: bool)
    requires
        w < us@.len(),
        u < us@.len(),
    ensures
        r ==> direct(us@, w as nat, u as nat),
{
    if w < u && us[w].stream.0 == us[u].stream.0 {
        return true;
    }
    let ws = &us[u].waits;
    let mut i: usize = 0;
    while i < ws.len()
        invariant
            i <= ws@.len(),
            u < us@.len(),
            *ws == us@[u as int].waits,
        decreases ws@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if ws[i].0 == w as u64 {
            proof {
                reveal(waits_for);
                assert(us@[u as int].waits@[i as int].0 == w);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// The first unit that reads one block that holds `v` on row `r` and stores nothing.
fn find_read(d: &DeploymentData, p: &PlanData, r: u64, v: &ViewData, steps: &mut u64) -> (u: Option<
    usize,
>)
    ensures
        u matches Some(x) ==> unit_at(*d, *p, x as int) && reads_only(
            p.frame,
            contract_at(*d, *p, x as int),
            r as int,
            *v,
        ),
{
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            u <= p.units@.len(),
        decreases p.units@.len() - u,
    {
        *steps = steps.saturating_add(1);
        let c = p.units[u].contract.0;
        if c < d.contracts.len() as u64 && check_reads_only(
            &p.frame,
            &d.contracts[c as usize],
            r,
            v,
            steps,
        ) {
            return Some(u);
        }
        u += 1;
    }
    None
}

/// The first unit that may write `v` and has no direct edge to unit `u`, or has no contract.
fn first_unordered(d: &DeploymentData, p: &PlanData, u: usize, v: &ViewData, steps: &mut u64) -> (r:
    Option<usize>)
    requires
        u < p.units@.len(),
    ensures
        r is None ==> forall|w: int|
            0 <= w < p.units@.len() ==> !may_write(p.frame, #[trigger] contract_at(*d, *p, w), *v)
                || direct(p.units@, w as nat, u as nat),
{
    let mut w: usize = 0;
    while w < p.units.len()
        invariant
            w <= p.units@.len(),
            u < p.units@.len(),
            forall|i: int|
                0 <= i < w ==> !may_write(p.frame, #[trigger] contract_at(*d, *p, i), *v) || direct(
                    p.units@,
                    i as nat,
                    u as nat,
                ),
        decreases p.units@.len() - w,
    {
        *steps = steps.saturating_add(1);
        let c = p.units[w].contract.0;
        if c >= d.contracts.len() as u64 {
            return Some(w);
        }
        if contract_may_write_view(&p.frame, &d.contracts[c as usize], v, steps)
            && !check_direct_edge(&p.units, w, u, steps) {
            return Some(w);
        }
        w += 1;
    }
    None
}

/// `stores_block`, soundly.
fn check_stores_block(w: &ViewData, b: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> stores_block(*w, *b),
{
    proof {
        reveal(ViewData::den);
    }
    if w.rank != b.rank || w.bounds.len() != b.bounds.len() || !bounds_guards_eq(
        &w.bounds,
        &w.guards,
        b,
    ) {
        return false;
    }
    if w.guards.len() != b.guards.len() || !cells_same(&w.write_units, &b.cells, steps) {
        return false;
    }
    assert(linears_den(w.bounds@) =~= linears_den(b.bounds@));
    assert(affines_den(w.guards@) =~= affines_den(b.guards@));
    true
}

/// `copies`, soundly.
fn check_copies_block(k: &ContractData, b: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> copies(*k, *b),
{
    if k.events.len() != 1 || k.events[0].launches.len() != 1
        || k.events[0].launches[0].peer.is_none() || k.events[0].writes.len() != 1 {
        return false;
    }
    check_stores_block(&k.events[0].writes[0], b, steps)
}

/// The last unit before unit `u` that may write into a byte of `v`, or `None` when none may.
fn last_write(d: &DeploymentData, p: &PlanData, u: usize, v: &ViewData, steps: &mut u64) -> (r:
    Option<usize>)
    requires
        u < p.units@.len(),
    ensures
        r matches Some(w) ==> w < u && unit_at(*d, *p, w as int) && none_writes(
            *d,
            *p,
            w + 1,
            u as int,
            *v,
        ),
{
    let mut w: usize = u;
    while w > 0
        invariant
            w <= u < p.units@.len(),
            none_writes(*d, *p, w as int, u as int, *v),
        decreases w,
    {
        *steps = steps.saturating_add(1);
        w -= 1;
        let c = p.units[w].contract.0;
        if c >= d.contracts.len() as u64 {
            return None;
        }
        if contract_may_write_view(&p.frame, &d.contracts[c as usize], v, steps) {
            return Some(w);
        }
        assert(!may_write(p.frame, contract_at(*d, *p, w as int), *v));
    }
    None
}

/// The contract of a listed unit.
fn contract_of_unit<'a>(d: &'a DeploymentData, p: &PlanData, u: usize) -> (k: &'a ContractData)
    requires
        unit_at(*d, *p, u as int),
    ensures
        *k == contract_at(*d, *p, u as int),
{
    let (c, n) = (p.units[u].contract.0, d.contracts.len());
    assert(c < n && c as usize as int == c as int);
    &d.contracts[c as usize]
}

/// Some of the cells may meet `v`.
fn any_meets(f: &FrameData, cs: &[CellData], v: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        !r ==> forall|c: int| 0 <= c < cs@.len() ==> !cell_meets(*f, #[trigger] cs@[c], *v),
{
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            c <= cs@.len(),
            forall|i: int| 0 <= i < c ==> !cell_meets(*f, #[trigger] cs@[i], *v),
        decreases cs@.len() - c,
    {
        if cell_may_meet_view(f, &cs[c], v, steps) {
            return true;
        }
        c += 1;
    }
    false
}

/// Some of the views may meet `v`.
fn any_view_meets(f: &FrameData, xs: &[ViewData], v: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        !r ==> forall|w: int| 0 <= w < xs@.len() ==> !#[trigger] view_meets(*f, xs@[w], *v),
{
    let mut w: usize = 0;
    while w < xs.len()
        invariant
            w <= xs@.len(),
            forall|i: int| 0 <= i < w ==> !#[trigger] view_meets(*f, xs@[i], *v),
        decreases xs@.len() - w,
    {
        if any_meets(f, &xs[w].cells, v, steps) || any_meets(f, &xs[w].write_units, v, steps) {
            return true;
        }
        w += 1;
    }
    false
}

fn contract_may_name_place(f: &FrameData, k: &ContractData, v: &ViewData, steps: &mut u64) -> (r:
    bool)
    ensures
        !r ==> !names_place(*f, *k, *v),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|i: int, w: int|
                0 <= i < j && 0 <= w < k.events@[i].reads@.len() ==> !#[trigger] view_meets(
                    *f,
                    k.events@[i].reads@[w],
                    *v,
                ),
            forall|i: int, w: int|
                0 <= i < j && 0 <= w < k.events@[i].writes@.len() ==> !#[trigger] view_meets(
                    *f,
                    k.events@[i].writes@[w],
                    *v,
                ),
        decreases k.events@.len() - j,
    {
        let e = &k.events[j];
        if any_view_meets(f, &e.reads, v, steps) || any_view_meets(f, &e.writes, v, steps) {
            return true;
        }
        j += 1;
    }
    false
}

/// `copies_view_to_host`, soundly.
fn check_copies_view_to_host(
    d: &DeploymentData,
    f: &FrameData,
    k: &ContractData,
    v: &ViewData,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> copies_view_to_host(*d, *f, *k, *v),
{
    if k.events.len() != 1 || k.events[0].launches.len() != 1 || k.events[0].writes.len() != 1 {
        return false;
    }
    let e = &k.events[0];
    let to_host = match e.launches[0].peer {
        Some(h) => check_is_host_device(d, h),
        None => false,
    };
    let l = e.launches[0].device;
    to_host && l < d.devices.len() as u64
        && !matches!(d.devices[l as usize].kind, DeviceKindData::Host) && check_copies_block(
        k,
        &e.writes[0],
        steps,
    ) && check_block_has(f, &e.writes[0], v, steps)
}

/// The one unit that brought `v` to its place, if no other unit names that place (`left_there`).
fn find_left(d: &DeploymentData, p: &PlanData, v: &ViewData, steps: &mut u64) -> (r: Option<usize>)
    ensures
        r matches Some(w) ==> left_there(*d, *p, w as int, *v),
{
    let mut found: Option<usize> = None;
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            u <= p.units@.len(),
            found matches Some(w) ==> w < u && unit_at(*d, *p, w as int) && copies_view_to_host(
                *d,
                p.frame,
                contract_at(*d, *p, w as int),
                *v,
            ),
            forall|i: int|
                0 <= i < u && found != Some(i as usize) ==> !names_place(
                    p.frame,
                    #[trigger] contract_at(*d, *p, i),
                    *v,
                ),
            forall|i: int| 0 <= i < u ==> (#[trigger] contract_at(*d, *p, i)).body@.len() == 0,
        decreases p.units@.len() - u,
    {
        *steps = steps.saturating_add(1);
        if p.units[u].contract.0 >= d.contracts.len() as u64 {
            return None;
        }
        let k = contract_of_unit(d, p, u);
        if !k.body.is_empty() {
            return None;
        }
        if contract_may_name_place(&p.frame, k, v, steps) {
            if found.is_some() || !check_copies_view_to_host(d, &p.frame, k, v, steps) {
                return None;
            }
            found = Some(u);
        }
        u += 1;
    }
    found
}

/// Whether the last unit before unit `u` that may write into block `b` copies exactly that block.
fn check_copied_in(d: &DeploymentData, p: &PlanData, u: usize, b: &ViewData, steps: &mut u64) -> (r:
    bool)
    requires
        u < p.units@.len(),
    ensures
        r ==> exists|w: int| #[trigger] copied_in(*d, *p, w, u as int, *b),
{
    match last_write(d, p, u, b, steps) {
        Some(w) => {
            let ok = check_copies_block(contract_of_unit(d, p, w), b, steps);
            assert(ok ==> copied_in(*d, *p, w as int, u as int, *b));
            ok
        },
        None => false,
    }
}

/// The row on which unit `u` reads one block that a copy brought there (`reads_block`), if it does.
fn find_host_reading_block(d: &DeploymentData, p: &PlanData, u: usize, steps: &mut u64) -> (r:
    Option<u64>)
    requires
        u < p.units@.len(),
    ensures
        r matches Some(h) ==> reads_block(*d, *p, u as int, h as int),
{
    let c = p.units[u].contract.0;
    if c >= d.contracts.len() as u64 {
        return None;
    }
    let k = &d.contracts[c as usize];
    if k.events.len() != 1 || k.events[0].reads.len() != 1 {
        return None;
    }
    let b = &k.events[0].reads[0];
    let device = match find_view_host(d, &p.frame, b, steps) {
        Ok(Some(row)) => row,
        _ => return None,
    };
    if !check_reads_only(&p.frame, k, device, b, steps) || first_unordered(
        d,
        p,
        u,
        b,
        steps,
    ).is_some() || !check_copied_in(d, p, u, b, steps) {
        return None;
    }
    assert(is_host_read_of(*d, *p, u as int, *b));
    Some(device)
}

// ---------------------------------------------------------------- The rule
fn refuse_at(cause: &'static str, q: usize, unit: Option<UnitIx>, x: usize) -> Refusal {
    let site = Site { plan: Some(q as u64), unit, ..Site::none() };
    Refusal::Failed { rule: Rule::Devices, cause, site, values: vec![x as i64] }
}

/// Row `r` is marked, if fact `x` of the plan lies on that host row and is read there.
spec fn marked(d: DeploymentData, p: PlanData, x: int, reading: Seq<bool>) -> bool {
    forall|r: int| #[trigger]
        fact_on(d, p, x, r) && !fact_left(d, p, x) ==> 0 <= r < reading.len() && reading[r]
}

/// What `check_fact` shows of exit fact `x`. Opaque: the loops carry it by name.
#[verifier::opaque]
spec fn fact_done(d: DeploymentData, p: PlanData, x: int, reading: Seq<bool>) -> bool {
    fact_read(d, p, x) && marked(d, p, x, reading)
}

/// A fact whose block one copy left is done, and marks nothing.
proof fn lemma_fact_left(
    d: DeploymentData,
    p: PlanData,
    x: int,
    v: ViewData,
    w: int,
    reading: Seq<bool>,
)
    requires
        exit_view(p, x) == Some(v),
        exit_cells_listed(p.frame, v),
        plain_on_row(d, p.frame, v),
        left_there(d, p, w, v),
    ensures
        fact_done(d, p, x, reading),
{
    reveal(fact_done);
    assert(left_there(d, p, w, v));
    assert(exists|k: int| #[trigger] left_there(d, p, k, v));
    assert(exit_view(p, x)->0 == v);
    assert(fact_left(d, p, x));
}

/// A fact that unit `u` reads is done where its row is marked.
proof fn lemma_fact_read(
    d: DeploymentData,
    p: PlanData,
    x: int,
    v: ViewData,
    u: int,
    reading: Seq<bool>,
)
    requires
        exit_view(p, x) == Some(v),
        exit_cells_listed(p.frame, v),
        plain_on_row(d, p.frame, v),
        is_host_read_of(d, p, u, v),
        0 <= view_row(p.frame, v) < reading.len(),
        reading[view_row(p.frame, v)],
    ensures
        fact_done(d, p, x, reading),
{
    reveal(fact_done);
}

/// The first `n` exit facts of the plan are done.
spec fn facts_done(d: DeploymentData, p: PlanData, n: int, reading: Seq<bool>) -> bool {
    forall|x: int| 0 <= x < n ==> #[trigger] fact_done(d, p, x, reading)
}

/// Marking more rows keeps the facts done.
proof fn lemma_facts_done(d: DeploymentData, p: PlanData, n: int, a: Seq<bool>, b: Seq<bool>)
    requires
        facts_done(d, p, n, a),
        a.len() == b.len(),
        forall|i: int| 0 <= i < a.len() && a[i] ==> #[trigger] b[i],
    ensures
        facts_done(d, p, n, b),
{
    assert forall|x: int| 0 <= x < n implies #[trigger] fact_done(d, p, x, b) by {
        assert(fact_done(d, p, x, a));
        reveal(fact_done);
    }
}

/// Exit fact `x` of plan `q`. If it states values on host memory, it has its read and its row is
/// marked, or one copy left the values there and nothing is marked.
fn check_fact(
    d: &DeploymentData,
    q: usize,
    x: usize,
    reading: &mut Vec<bool>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        x < d.plans@[q as int].exit@.len(),
        old(reading)@.len() == d.devices@.len(),
    ensures
        final(reading)@.len() == d.devices@.len(),
        forall|i: int|
            0 <= i < old(reading)@.len() && old(reading)@[i] ==> #[trigger] final(reading)@[i],
        r is Ok ==> fact_done(*d, d.plans@[q as int], x as int, final(reading)@),
{
    proof {
        reveal(fact_done);
    }
    *steps = steps.saturating_add(1);
    let p = &d.plans[q];
    let v = match &p.exit[x] {
        AssertData::Stores { view, target: _ } => view,
        _ => return Ok(()),
    };
    let device = match find_view_host(d, &p.frame, v, steps) {
        Ok(Some(row)) => row,
        Ok(None) => return Ok(()),
        Err(cause) => return Err(refuse_at(cause, q, None, x)),
    };
    // Never taken: a host row is a listed device. The compare gives the index its range.
    if device >= reading.len() as u64 {
        return Err(refuse_at(UNKNOWN_BUFFER, q, None, x));
    }
    let i = device as usize;
    let u = match find_read(d, p, device, v, steps) {
        Some(u) => u,
        None => {
            if let Some(w) = find_left(d, p, v, steps) {
                proof {
                    lemma_fact_left(*d, *p, x as int, *v, w as int, reading@);
                }
                return Ok(());
            }
            return Err(refuse_at(NO_READ, q, None, x));
        },
    };
    let b = &contract_of_unit(d, p, u).events[0].reads[0];
    if let Some(w) = first_unordered(d, p, u, b, steps) {
        return Err(refuse_at(NOT_ORDERED, q, Some(UnitIx(w as u64)), x));
    }
    if !check_copied_in(d, p, u, b, steps) {
        return Err(refuse_at(NOT_COPIED, q, Some(UnitIx(u as u64)), x));
    }
    reading.set(i, true);
    proof {
        assert(is_host_read_of(*d, *p, u as int, *v));
        lemma_fact_read(*d, *p, x as int, *v, u as int, reading@);
    }
    Ok(())
}

/// Whether unit `u`, whose contract is `k`, only reads one of its plan's exit facts on row `r`.
fn is_fact_read(
    d: &DeploymentData,
    p: &PlanData,
    k: &ContractData,
    u: Ghost<int>,
    r: u64,
    steps: &mut u64,
) -> (ok: bool)
    requires
        *k == contract_at(*d, *p, u@),
    ensures
        ok ==> reads_a_fact(*d, *p, u@, r as int),
{
    let mut x: usize = 0;
    while x < p.exit.len()
        invariant
            x <= p.exit@.len(),
            *k == contract_at(*d, *p, u@),
        decreases p.exit@.len() - x,
    {
        *steps = steps.saturating_add(1);
        if let AssertData::Stores { view, target: _ } = &p.exit[x] {
            if let Ok(Some(row)) = find_view_host(d, &p.frame, view, steps) {
                if row == r && check_reads_only(&p.frame, k, r, view, steps) {
                    assert(fact_on(*d, *p, x as int, r as int));
                    return true;
                }
            }
        }
        x += 1;
    }
    false
}

/// Unit `u` runs nothing on a reading row, or is one of the plan's reads there.
#[verifier::opaque]
spec fn unit_clean(d: DeploymentData, p: PlanData, mute: bool, u: int, reading: Seq<bool>) -> bool {
    forall|r: int| 0 <= r < reading.len() && reading[r] ==> #[trigger] only_reads(d, p, mute, u, r)
}

/// A launch of the contract that runs on row `r`: its event and its place there.
proof fn lemma_runs_at(k: ContractData, r: int) -> (at: (int, int))
    requires
        runs_on(k, r),
    ensures
        0 <= at.0 < k.events@.len() && 0 <= at.1 < k.events@[at.0].launches@.len(),
        k.events@[at.0].launches@[at.1].device == r,
{
    choose|j: int, l: int|
        0 <= j < k.events@.len() && 0 <= l < k.events@[j].launches@.len()
            && #[trigger] k.events@[j].launches@[l].device == r
}

/// `unit_clean` of unit `u`, whose contract is `k`.
fn check_launches(
    d: &DeploymentData,
    p: &PlanData,
    mute: bool,
    u: usize,
    k: &ContractData,
    reading: &[bool],
    steps: &mut u64,
) -> (ok: bool)
    requires
        u < p.units@.len(),
        *k == contract_at(*d, *p, u as int),
    ensures
        ok ==> unit_clean(*d, *p, mute, u as int, reading@),
{
    let ghost good = |r: int|
        reads_a_fact(*d, *p, u as int, r) || mute && reads_block(*d, *p, u as int, r);
    let alone = if mute {
        find_host_reading_block(d, p, u, steps)
    } else {
        None
    };
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            *k == contract_at(*d, *p, u as int),
            alone matches Some(h) ==> good(h as int),
            good == (|r: int|
                reads_a_fact(*d, *p, u as int, r) || mute && reads_block(*d, *p, u as int, r)),
            forall|i: int, l: int|
                0 <= i < j && 0 <= l < k.events@[i].launches@.len() ==> {
                    let r = (#[trigger] k.events@[i].launches@[l]).device as int;
                    r < reading@.len() && reading@[r] ==> good(r)
                },
        decreases k.events@.len() - j,
    {
        let ls = &k.events[j].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                j < k.events@.len(),
                *ls == k.events@[j as int].launches,
                l <= ls@.len(),
                *k == contract_at(*d, *p, u as int),
                alone matches Some(h) ==> good(h as int),
                good == (|r: int|
                    reads_a_fact(*d, *p, u as int, r) || mute && reads_block(*d, *p, u as int, r)),
                forall|i: int|
                    0 <= i < l ==> {
                        let r = (#[trigger] ls@[i]).device as int;
                        r < reading@.len() && reading@[r] ==> good(r)
                    },
            decreases ls@.len() - l,
        {
            *steps = steps.saturating_add(1);
            let r = ls[l].device;
            if r < reading.len() as u64 && reading[r as usize] && alone != Some(r) && !is_fact_read(
                d,
                p,
                k,
                Ghost(u as int),
                r,
                steps,
            ) {
                return false;
            }
            l += 1;
        }
        j += 1;
    }
    proof {
        reveal(unit_clean);
        assert forall|r: int| 0 <= r < reading@.len() && reading@[r] implies #[trigger] only_reads(
            *d,
            *p,
            mute,
            u as int,
            r,
        ) by {
            if runs_on(*k, r) {
                let (i, l) = lemma_runs_at(*k, r);
                assert(good(k.events@[i].launches@[l].device as int));
            }
        }
    }
    true
}

/// Every exit fact of every plan, marking the rows where the host reads one.
fn check_facts(d: &DeploymentData, reading: &mut Vec<bool>, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        old(reading)@.len() == d.devices@.len(),
    ensures
        final(reading)@.len() == d.devices@.len(),
        r is Ok ==> forall|q: int|
            0 <= q < d.plans@.len() ==> facts_done(
                *d,
                #[trigger] d.plans@[q],
                d.plans@[q].exit@.len() as int,
                final(reading)@,
            ),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            reading@.len() == d.devices@.len(),
            forall|i: int|
                0 <= i < q ==> facts_done(
                    *d,
                    #[trigger] d.plans@[i],
                    d.plans@[i].exit@.len() as int,
                    reading@,
                ),
        decreases d.plans@.len() - q,
    {
        let n = d.plans[q].exit.len();
        let mut x: usize = 0;
        while x < n
            invariant
                q < d.plans@.len(),
                n == d.plans@[q as int].exit@.len(),
                x <= n,
                reading@.len() == d.devices@.len(),
                forall|i: int|
                    0 <= i < q ==> facts_done(
                        *d,
                        #[trigger] d.plans@[i],
                        d.plans@[i].exit@.len() as int,
                        reading@,
                    ),
                facts_done(*d, d.plans@[q as int], x as int, reading@),
            decreases n - x,
        {
            let ghost before = reading@;
            check_fact(d, q, x, reading, steps)?;
            proof {
                assert forall|i: int| 0 <= i < q implies facts_done(
                    *d,
                    #[trigger] d.plans@[i],
                    d.plans@[i].exit@.len() as int,
                    reading@,
                ) by {
                    lemma_facts_done(
                        *d,
                        d.plans@[i],
                        d.plans@[i].exit@.len() as int,
                        before,
                        reading@,
                    );
                }
                lemma_facts_done(*d, d.plans@[q as int], x as int, before, reading@);
            }
            x += 1;
        }
        q += 1;
    }
    Ok(())
}

/// Every unit of every plan, against the marked rows.
fn check_rows(d: &DeploymentData, mute: &[bool], reading: &[bool], steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        mute@.len() == d.plans@.len(),
    ensures
        r is Ok ==> forall|q: int, u: int|
            0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_clean(
                *d,
                d.plans@[q],
                mute@[q],
                u,
                reading@,
            ),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() == mute@.len(),
            forall|i: int, u: int|
                0 <= i < q && 0 <= u < d.plans@[i].units@.len() ==> #[trigger] unit_clean(
                    *d,
                    d.plans@[i],
                    mute@[i],
                    u,
                    reading@,
                ),
        decreases d.plans@.len() - q,
    {
        let p = &d.plans[q];
        let mut u: usize = 0;
        while u < p.units.len()
            invariant
                q < d.plans@.len() == mute@.len(),
                *p == d.plans@[q as int],
                u <= p.units@.len(),
                forall|i: int|
                    0 <= i < u ==> #[trigger] unit_clean(*d, *p, mute@[q as int], i, reading@),
            decreases p.units@.len() - u,
        {
            *steps = steps.saturating_add(1);
            let c = p.units[u].contract.0;
            if c >= d.contracts.len() as u64 || !check_launches(
                d,
                p,
                mute[q],
                u,
                &d.contracts[c as usize],
                reading,
                steps,
            ) {
                return Err(refuse_at(OTHER_WORK, q, Some(UnitIx(u as u64)), u));
            }
            u += 1;
        }
        q += 1;
    }
    Ok(())
}

/// The two passes give the rule.
proof fn lemma_host_reads(d: DeploymentData, mute: Seq<bool>, reading: Seq<bool>)
    requires
        mute.len() == d.plans@.len(),
        forall|q: int|
            0 <= q < d.plans@.len() ==> facts_done(
                d,
                #[trigger] d.plans@[q],
                d.plans@[q].exit@.len() as int,
                reading,
            ),
        forall|q: int, u: int|
            0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_clean(
                d,
                d.plans@[q],
                mute[q],
                u,
                reading,
            ),
    ensures
        host_reads_ok(d, mute),
{
    reveal(fact_done);
    assert forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].exit@.len() implies #[trigger] fact_read(
        d,
        d.plans@[q],
        x,
    ) by {
        assert(fact_done(d, d.plans@[q], x, reading));
    }
    assert forall|q: int, u: int, r: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() && reading_row(
            d,
            r,
        ) implies #[trigger] only_reads(d, d.plans@[q], mute[q], u, r) by {
        let (q2, x) = choose|q2: int, x: int|
            0 <= q2 < d.plans@.len() && #[trigger] fact_on(d, d.plans@[q2], x, r) && !fact_left(
                d,
                d.plans@[q2],
                x,
            );
        assert(fact_done(d, d.plans@[q2], x, reading));
        assert(unit_clean(d, d.plans@[q], mute[q], u, reading));
        reveal(unit_clean);
    }
}

/// **Rule::Devices, the host reads**: `host_reads_ok`. `mute`: which plans only propose, by index.
/// A refusal names the plan, the exit fact as its value, and for `NOT_ORDERED` the writing unit,
/// for `NOT_COPIED` the read; for `OTHER_WORK` it names the unit, which is also its value.
pub fn check_host_reads(d: &DeploymentData, mute: &[bool], steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        mute@.len() == d.plans@.len(),
    ensures
        r is Ok ==> host_reads_ok(*d, mute@),
{
    let mut reading: Vec<bool> = Vec::new();
    while reading.len() < d.devices.len()
        invariant
            reading@.len() <= d.devices@.len(),
        decreases d.devices@.len() - reading@.len(),
    {
        reading.push(false);
    }
    check_facts(d, &mut reading, steps)?;
    check_rows(d, mute, &reading, steps)?;
    proof {
        lemma_host_reads(*d, mute@, reading@);
    }
    Ok(())
}

/// Some write view of unit `w` may store into a byte the view's cells name.
#[verifier::opaque]
pub open spec fn unit_may_write(d: Deployment, q: nat, w: int, v: View) -> bool {
    exists|j: int, i: int, c: int, k: int|
        0 <= j < contract_of(d, q, w).events.len() && 0 <= i < contract_of(
            d,
            q,
            w,
        ).events[j].writes.len() && 0 <= c < contract_of(
            d,
            q,
            w,
        ).events[j].writes[i].write_units.len() && 0 <= k < v.cells.len() && !tiles_apart(
            d.plans[q as int].frame,
            (#[trigger] contract_of(d, q, w).events[j].writes[i].write_units[c]).buffer,
            (#[trigger] v.cells[k]).buffer,
        )
}

/// View `r` is one plain block: its cells lie in one buffer, one a coordinate, as many as a
/// constant says, and it has no guard and loads no index word.
#[verifier::opaque]
pub open spec fn plain_block(r: View) -> bool {
    &&& r.rank == 1 && r.bounds.len() == 1 && r.bounds[0] == lin_c(r.bounds[0].constant)
    &&& r.guards.len() == 0 && r.write_units.len() == 0
    &&& r.cells.len() == 1 && r.cells[0].offset.words.len() == 0
}

/// Block `r` holds view `v`: the view's cells are in the block's buffer, and at every argument that
/// plan `q` admits, and at any memory, every byte that `v` reads is one that `r` reads.
#[verifier::opaque]
pub open spec fn holds_view(d: Deployment, q: nat, r: View, v: View) -> bool {
    &&& forall|k: int|
        0 <= k < v.cells.len() ==> (#[trigger] v.cells[k]).buffer == r.cells[0].buffer
    &&& forall|args: Args, m: Mem|
        args_ok(d, q, args) ==> #[trigger] view_footprint(m, args, v).subset_of(
            view_footprint(m, args, r),
        )
}

/// Unit `w` of plan `q` is the last before unit `u` that may store into block `r`, and it is one
/// copy between devices (its one launch names a peer) whose one write view stores exactly the
/// block.
#[verifier::opaque]
pub open spec fn copies_block(d: Deployment, q: nat, w: int, u: int, r: View) -> bool {
    let e = contract_of(d, q, w).events[0];
    &&& last_writer(d, q, w, u, r)
    &&& contract_of(d, q, w).events.len() == 1 && e.launches.len() == 1
        && e.launches[0].peer is Some
    &&& e.writes.len() == 1 && e.writes[0].rank == r.rank && e.writes[0].bounds == r.bounds
        && e.writes[0].guards == r.guards
    &&& e.writes[0].write_units == r.cells
}

/// Unit `u` of plan `q` is the host's read of view `v`: one event with one launch, on host `h`,
/// that reads one plain block and writes nothing. The block holds `v`, a copy before the read wrote
/// exactly the block, and every unit of the plan that may store into the block finishes before the
/// read. The launch's call is its code alone (no argument slot, empty grid and block, no
/// communicator), and the event states nothing at its end. The read's contract takes no input,
/// computes nothing and gives no output.
#[verifier::opaque]
pub open spec fn host_read_unit(d: Deployment, q: nat, u: int, h: DeviceId, v: View) -> bool {
    let e = contract_of(d, q, u).events[0];
    &&& 0 <= u < d.plans[q as int].units.len() && is_host(d.devices, h)
    &&& contract_of(d, q, u).events.len() == 1 && e.launches.len() == 1 && e.launches[0].device == h
        && e.launches[0].peer is None
    &&& contract_of(d, q, u).inputs.len() == 0 && contract_of(d, q, u).body.len() == 0
        && contract_of(d, q, u).outputs.len() == 0
    &&& e.launches[0].slots.len() == 0 && e.launches[0].grid.len() == 0 && e.launches[0].block.len()
        == 0 && e.launches[0].comm is None
    &&& e.int_post.len() == 0
    &&& e.writes.len() == 0 && e.reads.len() == 1 && plain_block(e.reads[0]) && holds_view(
        d,
        q,
        e.reads[0],
        v,
    )
    &&& exists|w: int| #[trigger] copies_block(d, q, w, u, e.reads[0])
    &&& forall|w: int|
        0 <= w < d.plans[q as int].units.len() && #[trigger] unit_may_write(d, q, w, e.reads[0])
            ==> d.plans[q as int].sync.contains((w as nat, u as nat))
}

/// Unit `w` is before unit `u`, and no unit between them may store into view `v`.
#[verifier::opaque]
pub open spec fn last_writer(d: Deployment, q: nat, w: int, u: int, v: View) -> bool {
    0 <= w < u && forall|x: int| w < x < u ==> !#[trigger] unit_may_write(d, q, x, v)
}

/// A unit that may write at the core's level may write at the data's.
proof fn lemma_may_write(d: DeploymentData, q: int, w: int, v: ViewData)
    requires
        0 <= q < d.plans@.len(),
        0 <= w < d.plans@[q].units@.len(),
        unit_at(d, d.plans@[q], w),
        unit_may_write(d.den(), q as nat, w, v.den()),
    ensures
        may_write(d.plans@[q].frame, contract_at(d, d.plans@[q], w), v),
{
    reveal(PlanData::den);
    reveal(ViewData::den);
    reveal(ContractData::den);
    reveal(EventData::den);
    reveal(unit_may_write);
    let (dd, f, k) = (d.den(), d.plans@[q].frame, contract_at(d, d.plans@[q], w));
    let c = contract_of(dd, q as nat, w);
    assert(c == k.den());
    let (j, i, t, x) = choose|j: int, i: int, t: int, x: int|
        0 <= j < c.events.len() && 0 <= i < c.events[j].writes.len() && 0 <= t
            < c.events[j].writes[i].write_units.len() && 0 <= x < v.den().cells.len()
            && !tiles_apart(
            f.den(),
            (#[trigger] c.events[j].writes[i].write_units[t]).buffer,
            (#[trigger] v.den().cells[x]).buffer,
        );
    assert(c.events[j].writes[i] == k.events@[j].writes@[i].den());
    assert(v.den().cells[x].buffer == BufferId(v.cells@[x].buffer.0 as nat));
    assert(cell_meets(f, k.events@[j].writes@[i].write_units@[t], v));
}

/// A unit after which no unit up to `u` may write at the data's level is the last writer at the
/// core's.
proof fn lemma_last_writer(d: DeploymentData, q: int, w: int, u: int, v: ViewData)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        0 <= w < u < d.plans@[q].units@.len(),
        none_writes(d, d.plans@[q], w + 1, u, v),
    ensures
        last_writer(d.den(), q as nat, w, u, v.den()),
{
    reveal(last_writer);
    let p = d.plans@[q];
    assert forall|x: int| w < x < u implies !#[trigger] unit_may_write(
        d.den(),
        q as nat,
        x,
        v.den(),
    ) by {
        assert(!may_write(p.frame, contract_at(d, p, x), v));
        lemma_bounds_unit(d, q, x);
        if unit_may_write(d.den(), q as nat, x, v.den()) {
            lemma_may_write(d, q, x, v);
        }
    }
}

/// The copy before the read, at the core's level.
proof fn lemma_copied_in(d: DeploymentData, q: int, w: int, u: int, b: ViewData)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        u < d.plans@[q].units@.len(),
        copied_in(d, d.plans@[q], w, u, b),
    ensures
        copies_block(d.den(), q as nat, w, u, b.den()),
{
    lemma_last_writer(d, q, w, u, b);
    reveal(copies_block);
    let k = contract_at(d, d.plans@[q], w);
    assert(contract_of(d.den(), q as nat, w) == k.den()) by {
        reveal(PlanData::den);
    }
    reveal(ContractData::den);
    reveal(EventData::den);
    reveal(LaunchData::den);
    assert(k.den().events[0] == k.events@[0].den());
    assert(k.den().events[0].launches[0] == k.events@[0].launches@[0].den());
    assert(k.den().events[0].writes[0] == k.events@[0].writes@[0].den());
}

/// The block that a unit's contract reads holds the view, at the core's level.
proof fn lemma_block_core(d: DeploymentData, q: int, b: ViewData, v: ViewData)
    requires
        0 <= q < d.plans@.len(),
        plain_on_row(d, d.plans@[q].frame, v),
        block_holds(d.plans@[q].frame, b, v),
    ensures
        plain_block(b.den()),
        holds_view(d.den(), q as nat, b.den(), v.den()),
{
    let (dd, f) = (d.den(), d.plans@[q].frame);
    assert(dd.plans[q].frame == f.den()) by {
        reveal(PlanData::den);
    }
    lemma_block_form(f, b, v);
    reveal(plain_block);
    reveal(holds_view);
    assert forall|args: Args, m: Mem| args_ok(dd, q as nat, args) implies #[trigger] view_footprint(
        m,
        args,
        v.den(),
    ).subset_of(view_footprint(m, args, b.den())) by {
        lemma_block_holds(dd, q as nat, f, b, v, args, m);
    }
}

/// A unit that is the read of a plain view is the core-level read unit.
proof fn lemma_read_unit(d: DeploymentData, q: int, u: int, v: ViewData)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        plain_on_row(d, d.plans@[q].frame, v),
        is_host_read_of(d, d.plans@[q], u, v),
    ensures
        host_read_unit(
            d.den(),
            q as nat,
            u,
            DeviceId(view_row(d.plans@[q].frame, v) as nat),
            v.den(),
        ),
{
    let (dd, p) = (d.den(), d.plans@[q]);
    let h = DeviceId(view_row(p.frame, v) as nat);
    let k = contract_at(d, p, u);
    let b = read_of(k);
    let w = choose|w: int| #[trigger] copied_in(d, p, w, u, b);
    lemma_copied_in(d, q, w, u, b);
    lemma_block_core(d, q, b, v);
    reveal(PlanData::den);
    reveal(host_read_unit);
    reveal(ContractData::den);
    reveal(EventData::den);
    reveal(LaunchData::den);
    assert(contract_of(dd, q as nat, u) == k.den());
    assert(k.den().events[0] == k.events@[0].den());
    assert(k.den().events[0].launches[0] == k.events@[0].launches@[0].den());
    assert(k.den().events[0].reads[0] == b.den());
    assert(dd.devices[h.0 as int] == d.devices@[h.0 as int].den());
    assert forall|w: int|
        0 <= w < dd.plans[q].units.len() && #[trigger] unit_may_write(
            dd,
            q as nat,
            w,
            b.den(),
        ) implies dd.plans[q].sync.contains((w as nat, u as nat)) by {
        lemma_bounds_unit(d, q, w);
        lemma_may_write(d, q, w, b);
        assert(may_write(p.frame, contract_at(d, p, w), b));
        reveal(ordered);
        reveal(path);
        assert(path(p.units@, w as nat, u as nat, 0));
    }
}

/// The view has no guard, and no cell or write unit of it loads an index word: its bytes depend on
/// the arguments alone.
#[verifier::opaque]
pub open spec fn view_word_free(v: View) -> bool {
    &&& v.guards.len() == 0
    &&& forall|k: int| 0 <= k < v.cells.len() ==> (#[trigger] v.cells[k]).offset.words.len() == 0
    &&& forall|k: int|
        0 <= k < v.write_units.len() ==> (#[trigger] v.write_units[k]).offset.words.len() == 0
}

/// The read unit of view `v` in plan `q` and the host it runs on, if `v` lies plainly on one host
/// row and has a read (`check_host_reads` has shown so of every exit fact in host memory).
pub fn read_unit_of(d: &DeploymentData, q: usize, v: &ViewData, steps: &mut u64) -> (r: Option<
    (usize, u64),
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r matches Some((u, h)) ==> u < d.plans@[q as int].units@.len() && host_read_unit(
            d.den(),
            q as nat,
            u as int,
            DeviceId(h as nat),
            v.den(),
        ) && view_word_free(v.den()),
{
    let p = &d.plans[q];
    let device = match find_view_host(d, &p.frame, v, steps) {
        Ok(Some(row)) => row,
        _ => return None,
    };
    let u = find_read(d, p, device, v, steps)?;
    let b = &contract_of_unit(d, p, u).events[0].reads[0];
    if first_unordered(d, p, u, b, steps).is_some() || !check_copied_in(d, p, u, b, steps) {
        return None;
    }
    proof {
        assert(is_host_read_of(*d, *p, u as int, *v));
        lemma_read_unit(*d, q as int, u as int, *v);
        reveal(view_word_free);
        reveal(ViewData::den);
        assert forall|k: int| 0 <= k < v.den().cells.len() implies (
        #[trigger] v.den().cells[k]).offset.words.len() == 0 by {
            assert(cell_on(p.frame, v.cells@[k], view_row(p.frame, *v)));
        }
        assert forall|k: int| 0 <= k < v.den().write_units.len() implies (
        #[trigger] v.den().write_units[k]).offset.words.len() == 0 by {
            assert(v.write_units@[k].offset.words@.len() == 0);
        }
    }
    Some((u, device))
}

/// The one block that unit `u` of plan `q` reads: its contract's first event's first view.
// verus-lint: allow(no-new-open-spec): one place in the contract
pub open spec fn block_of(d: Deployment, q: nat, u: int) -> View {
    contract_of(d, q, u).events[0].reads[0]
}

/// The host on which unit `u` of plan `q` reads one block that a copy brought there
/// (`host_read_unit`, of the block itself). `None`: it is no such read. It says which bytes arrive
/// and nothing of what they mean; who takes such a read asks first that the plan only proposes.
pub fn block_read_of(d: &DeploymentData, q: usize, u: usize, steps: &mut u64) -> (r: Option<u64>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
    ensures
        r matches Some(h) ==> host_read_unit(
            d.den(),
            q as nat,
            u as int,
            DeviceId(h as nat),
            block_of(d.den(), q as nat, u as int),
        ),
{
    let device = find_host_reading_block(d, &d.plans[q], u, steps)?;
    proof {
        lemma_block_read(*d, q as int, u as int, device as int);
    }
    Some(device)
}

/// A unit that reads a block is the core-level read unit of that block.
proof fn lemma_block_read(d: DeploymentData, q: int, u: int, r: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        reads_block(d, d.plans@[q], u, r),
    ensures
        host_read_unit(d.den(), q as nat, u, DeviceId(r as nat), block_of(d.den(), q as nat, u)),
{
    let p = d.plans@[q];
    let k = contract_at(d, p, u);
    lemma_read_unit(d, q, u, read_of(k));
    assert(contract_of(d.den(), q as nat, u) == k.den()) by {
        reveal(PlanData::den);
    }
    assert(k.den().events[0].reads[0] == read_of(k).den()) by {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
}

/// The last unit before unit `u` that may store into `v`, or `None` when none may.
pub fn last_writer_of(d: &DeploymentData, q: usize, u: usize, v: &ViewData, steps: &mut u64) -> (r:
    Option<usize>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
    ensures
        r matches Some(w) ==> w < u && last_writer(d.den(), q as nat, w as int, u as int, v.den()),
{
    let w = last_write(d, &d.plans[q], u, v, steps)?;
    proof {
        lemma_last_writer(*d, q as int, w as int, u as int, *v);
    }
    Some(w)
}

/// **A copy of the block writes exactly the bytes that the host's read reads**, at every argument
/// and memory.
pub proof fn lemma_copied_bytes(d: Deployment, q: nat, w: int, u: int, r: View, args: Args, m: Mem)
    requires
        copies_block(d, q, w, u, r),
        plain_block(r),
    ensures
        views_write_bytes(m, args, contract_of(d, q, w).events[0].writes) == view_footprint(
            m,
            args,
            r,
        ),
{
    reveal(copies_block);
    reveal(plain_block);
    let ws = contract_of(d, q, w).events[0].writes;
    let fp = view_footprint(m, args, r);
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m, args, ws).contains(x) == fp.contains(x) by {
        if views_write_bytes(m, args, ws).contains(x) {
            assert(view_write_bytes(m, args, ws[0]).contains(x));
            let pt = choose|pt: Point| #[trigger]
                point_ok(m, args, ws[0], pt) && cells_bytes(
                    m,
                    args,
                    pt,
                    ws[0].write_units,
                ).contains(x);
            assert(in_box(args, pt, r.rank, r.bounds) && guards_hold(m, args, pt, r.guards));
        }
        if fp.contains(x) {
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, r.rank, r.bounds) && (guards_reads(args, pt, r.guards).contains(x)
                    || cells_reads(args, pt, r.cells).contains(x) || cells_reads(
                    args,
                    pt,
                    r.write_units,
                ).contains(x) || (guards_hold(m, args, pt, r.guards) && cells_bytes(
                    m,
                    args,
                    pt,
                    r.cells,
                ).contains(x)));
            assert(cells_bytes(m, args, pt, ws[0].write_units).contains(x));
            assert(point_ok(m, args, ws[0], pt));
            assert(view_write_bytes(m, args, ws[0]).contains(x));
        }
    }
    assert(views_write_bytes(m, args, ws) =~= fp);
}

} // verus!
