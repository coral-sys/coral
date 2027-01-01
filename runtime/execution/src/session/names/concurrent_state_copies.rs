//! **A plan whose steps may run while a copy reads or writes the units of the library's own
//! stores** (`allows_concurrent_state_copies`): what verified startup requires of each plan that
//! runs steps, in addition to what `concurrent_page_copies` requires for the pages. Everything is
//! decided from plan data, and nothing is refused: a plan that does not satisfy it still runs, with
//! the copies on the step queue.
//!
//! The requirements are for each buffer that holds such a store's values, and each event of the
//! plan. Every read of the buffer is in a unit that a word of a live batched request names. The
//! word is in the table of the units that the batched requests read, or in the table of those that
//! they write (a kernel that works in place reads by the second one), in a copy on a GPU that an
//! upload before the event fills. Every write is into a unit that a word of a live batched request
//! names in the second table. Everything else that the event reads is in other tiles than the
//! buffer's.
//!
//! **The statement is about the whole unit, not the value in it**, since a copy moves the whole
//! unit. A write that begins in a unit and ends after it is refused, whatever is stored there.
//!
//! The stores are described by the engine's own tables (`InvocationPlaces`), so this module knows
//! no kind of store. In the table of written units a batched request may have one word or several.
//! Several are side by side if it leaves a value after each of its steps (a plan that takes
//! proposed tokens), or in separate parts if it leaves an intermediate one.
#[cfg(verus_keep_ghost)]
use super::concurrent_page_copies::{pool_alone, other_reads_apart};
use super::concurrent_page_copies::check_pools_alone;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::stands_before;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::record_states::{StoreCopy, StoreTables};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::{DeploymentData, ViewData};
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{
    inside::lemma_frame_params,
    rest_apart::{cells_all_in, event_rest_apart, lemma_rest_apart, loads_in, AroundEvent},
};
use coral_plan_analysis::lists::Tiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::lists::tiles_ok;
use coral_plan_analysis::tiles::tile_bases;
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{cells_den, EventData, FrameData};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{
    contract_check::{contract_safe, event_safe, views_safe},
    view_own::{cell_own, view_own},
};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::accesses_in_frame::contracts_safe;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_state_room;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::pool_reads::{
    cells_elsewhere, point_of_unit, reads_units, unit_bytes, view_by, word_at,
};
use coral_plan_dataflow::pool_reads::{cells_units_x, UnitRead};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::contract_reads;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    page_words::{buffer_word, table_word},
    record_states::{
        lemma_state_words, lemma_unit_words, room, starts_copy, store_words_at, units_say,
        word_place, SpecUnitWords,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_digits;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod_converse,
    mul::{lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_nonnegative},
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The statement
/// A buffer that holds the values of one of the library's own stores.
#[derive(Clone, Copy)]
pub struct StateBuffer {
    /// The store.
    pub store: usize,
    /// The buffer.
    pub buf: BufferIx,
    /// Bytes from one unit to the next.
    pub bytes: i64,
}

/// Table `w` names whole units of the buffer `b`, by words of copy `y` of the store's tables `t`: a
/// part of those that the batched requests write or, without `write`, also the table of those that
/// they read. Each batched request writes one unit, and may write an intermediate one too. One that
/// leaves a value after each of its steps starts from a unit that it neither reads nor writes.
#[verifier::opaque]
pub open spec fn by_copy(
    t: StoreTables,
    y: StoreCopy,
    b: StateBuffer,
    write: bool,
    w: UnitRead,
) -> bool {
    &&& w.pool == b.buf && w.page == b.bytes && w.lo == 0 && w.hi == b.bytes && w.live == t.live
        && w.kind == y.at.kind
    &&& !write && w.words == y.at.from && w.per == 1 || w.per == words_apart(y) && exists|j: int|
     #[trigger]
        written_part(y, w.words, j)
}

/// The distance in words between the entries of two consecutive batched requests in the table of
/// written units (`word_place`). It is 1 if each part of the table has one word for each, and
/// otherwise the number of words that each writes, side by side.
// verus-lint: allow(no-new-open-spec): one of two numbers
pub open spec fn words_apart(y: StoreCopy) -> int {
    if y.at.cut is Some {
        1
    } else {
        y.at.keeps as int
    }
}

/// The words `a` begin at written word `j` of the first batched request. Word `j` of the next one
/// is `words_apart` words further.
// verus-lint: allow(no-new-open-spec): the place of one word a row in a table
pub open spec fn written_part(y: StoreCopy, a: TableAt, j: int) -> bool {
    0 <= j < y.at.keeps && a.buf == y.at.to.buf && a.at == y.at.to.at + if y.at.cut is Some {
        j * y.at.requests
    } else {
        j
    }
}

/// The view by the cells that it loads or, with `write`, by those that it may store into.
// verus-lint: allow(no-new-open-spec): one of two; a name of its own, since no pattern may hold a choice
pub open spec fn seen_by(v: ViewData, write: bool) -> View {
    view_by(
        v,
        if write {
            v.write_units@
        } else {
            v.cells@
        },
    )
}

/// The view has no cell in the buffer, or each of its points is in a unit that a word of a live
/// batched request names, in a copy that an upload before event `at` fills.
#[verifier::opaque]
pub open spec fn view_in_named_units(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
    v: ViewData,
    write: bool,
) -> bool {
    let u = seen_by(v, write);
    cells_elsewhere(u, b.buf) || exists|y: int, w: UnitRead| #[trigger]
        named_by_copy(d, q, po, at, b, (u, write), (y, w))
}

/// The view's units are named by copy `o.0`, with the words `o.1`.
#[verifier::opaque]
pub open spec fn named_by_copy(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
    v: (View, bool),
    o: (int, UnitRead),
) -> bool {
    let ((u, write), (y, w)) = (v, o);
    &&& b.store < po.recurrent_states@.len() && b.store < po.copies@.len()
        && po.recurrent_states@[b.store as int] is Some && 0 <= y < po.copies@[b.store as int].len()
    &&& by_copy(po.recurrent_states@[b.store as int]->0, po.copies@[b.store as int][y], b, write, w)
    &&& stands_before(upload_event_index(po.copies@[b.store as int][y]), at.0, at.1)
    &&& reads_units(d.plans@[q].frame, u, w)
}

/// Event `at.1` of unit `at.0` of plan `q`.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn event_of_plan(d: DeploymentData, q: int, at: (int, int)) -> EventData {
    d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@[at.1]
}

/// Each cell that the view may store into is in the buffer, or in a buffer of another allocation.
/// So a byte of the buffer is stored only through a cell of the buffer.
#[verifier::opaque]
pub open spec fn stores_apart(d: DeploymentData, q: int, v: ViewData, b: BufferIx) -> bool {
    let f = d.plans@[q].frame;
    b.0 < f.buffers@.len() && forall|i: int|
        0 <= i < v.write_units@.len() ==> {
            let x = (#[trigger] v.write_units@[i]).buffer.0;
            x == b.0 || x < f.buffers@.len() && f.buffers@[x as int].alloc
                != f.buffers@[b.0 as int].alloc
        }
}

/// **Each read and each write of the event is in units of the buffer that the record's words name,
/// or not in the buffer.**
#[verifier::opaque]
pub open spec fn event_named(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
) -> bool {
    let e = event_of_plan(d, q, at);
    &&& forall|k: int|
        0 <= k < e.reads@.len() ==> view_in_named_units(
            d,
            q,
            po,
            at,
            b,
            #[trigger] e.reads@[k],
            false,
        )
    &&& forall|k: int|
        0 <= k < e.writes@.len() ==> view_in_named_units(
            d,
            q,
            po,
            at,
            b,
            #[trigger] e.writes@[k],
            true,
        ) && stores_apart(d, q, e.writes@[k], b.buf)
}

/// Every event of plan `q` satisfies `event_named`, and reads nothing else in the buffer.
#[verifier::opaque]
pub open spec fn buffer_allows_concurrent_copies(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    b: StateBuffer,
) -> bool {
    &&& pool_alone(d, q, b.buf)
    &&& forall|u: int, j: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= j
            < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len()
            ==> #[trigger] event_named(d, q, po, (u, j), b)
}

/// **The steps of plan `q`, whose records' tables lie at `po`, may run concurrently with a copy of
/// a unit** of any store of `bs`.
#[verifier::opaque]
pub open spec fn allows_concurrent_state_copies(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    bs: Seq<StateBuffer>,
) -> bool {
    forall|i: int| 0 <= i < bs.len() ==> buffer_allows_concurrent_copies(d, q, po, #[trigger] bs[i])
}

// ---------------------------------------------------------------- What it gives, at one event
/// A word of a live batched request names unit `v`: word `s` of table `w`, in copy `y` of the
/// store's tables.
#[verifier::opaque]
pub open spec fn word_names(
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
    mem: (Mem, Args),
    write: bool,
    v: int,
) -> bool {
    exists|y: int, w: UnitRead, s: int| #[trigger] names_by(po, at, b, mem, write, v, (y, w, s))
}

/// The word given by `o` names unit `v`.
#[verifier::opaque]
pub open spec fn names_by(
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
    mem: (Mem, Args),
    write: bool,
    v: int,
    o: (int, UnitRead, int),
) -> bool {
    let (y, w, s) = o;
    let live = ParamId(w.live as nat);
    &&& b.store < po.recurrent_states@.len() && b.store < po.copies@.len()
        && po.recurrent_states@[b.store as int] is Some && 0 <= y < po.copies@[b.store as int].len()
    &&& by_copy(po.recurrent_states@[b.store as int]->0, po.copies@[b.store as int][y], b, write, w)
    &&& stands_before(upload_event_index(po.copies@[b.store as int][y]), at.0, at.1)
    &&& mem.1.ints.contains_key(live) && 0 <= s < mem.1.ints[live] && word_at(
        mem.0,
        mem.1,
        w.words.buf,
        w.kind,
        w.words.at + w.per * s,
    ) == Some(v)
}

/// All bytes of unit `v` of the buffer, as a copy moves them.
// verus-lint: allow(no-new-open-spec): the fields of the buffer, by the engine's own words for a unit
pub open spec fn unit_of(args: Args, b: StateBuffer, v: int) -> ISet<Addr> {
    kept_state_room::unit_bytes(args, BufferId(b.buf.0 as nat), b.bytes as int, v)
}

/// Two units that share a byte are the same.
proof fn lemma_one_unit(args: Args, b: StateBuffer, w: UnitRead, u: int, v: int, x: Addr)
    requires
        w.pool == b.buf && w.lo == 0 && w.hi == w.page && w.page == b.bytes && unit_bytes(
            args,
            w,
            u,
        ).contains(x) && unit_of(args, b, v).contains(x),
    ensures
        u == v,
{
    let (p, o) = (w.page as int, x.offset - args.base[BufferId(w.pool.0 as nat)].offset);
    assert(p * u <= o < p * u + p && p * v <= o < p * v + p);
    // Both units are the quotient of the byte's offset.
    lemma_mul_is_commutative(p, u);
    lemma_mul_is_commutative(p, v);
    lemma_fundamental_div_mod_converse(o, p, u, o - p * u);
    lemma_fundamental_div_mod_converse(o, p, v, o - p * v);
}

/// If a view satisfies `view_in_named_units` and touches byte `x` of unit `v` by its cell `c.3`, a
/// word names `v`.
proof fn lemma_view_names(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    c: (StateBuffer, ViewData, bool, int),
    mem: (Mem, Args, Point),
    vx: (int, Addr),
)
    requires
        0 <= q < d.plans@.len() && args_ok(d.den(), q as nat, mem.1) && d.den().plans[q].frame
            == d.plans@[q].frame.den(),
        view_in_named_units(d, q, po, at, c.0, c.1, c.2),
        ({
            let u = seen_by(c.1, c.2);
            point_ok(mem.0, mem.1, u, mem.2) && 0 <= c.3 < u.cells.len() && u.cells[c.3].buffer
                == BufferId(c.0.buf.0 as nat) && cell_bytes(
                mem.0,
                mem.1,
                mem.2,
                u.cells[c.3],
            ).contains(vx.1)
        }),
        unit_of(mem.1, c.0, vx.0).contains(vx.1),
    ensures
        word_names(po, at, c.0, (mem.0, mem.1), c.2, vx.0),
{
    let ((m, args, pt), (v, x), b) = (mem, vx, c.0);
    let u = seen_by(c.1, c.2);
    reveal(view_in_named_units);
    let k = c.3;
    assert(cells_bytes(m, args, pt, u.cells).contains(x));
    assert(!cells_elsewhere(u, b.buf)) by {
        reveal(cells_elsewhere);
        assert(u.cells[k].buffer == BufferId(b.buf.0 as nat));
    }
    let (y, w) = choose|y: int, w: UnitRead| #[trigger]
        named_by_copy(d, q, po, at, b, (u, c.2), (y, w));
    reveal(named_by_copy);
    reveal(by_copy);
    lemma_frame_params(d.den(), q as nat, args, d.plans@[q].frame);
    reveal(reads_units);
    let s = choose|s: int| #[trigger] point_of_unit(m, args, w, u, pt, s);
    reveal(point_of_unit);
    let n = word_at(m, args, w.words.buf, w.kind, w.words.at + w.per * s)->Some_0;
    assert(unit_bytes(args, w, n).contains(x));
    lemma_one_unit(args, b, w, n, v, x);
    reveal(word_names);
    assert(names_by(po, at, b, (m, args), c.2, v, (y, w, s))) by {
        reveal(names_by);
    }
}

/// If an event reads a byte of the buffer and does not store it, a read view of the event loads it
/// by cells of the buffer.
proof fn lemma_loaded_there(
    d: DeploymentData,
    q: int,
    at: (int, int),
    b: BufferIx,
    m: (Mem, Mem, Args),
    x: Addr,
) -> (r: Option<(int, Point)>)
    requires
        0 <= q < d.plans@.len() && args_ok(d.den(), q as nat, m.2) && d.den().plans[q].frame
            == d.plans@[q].frame.den(),
        other_reads_apart(d, q, at, b) && ints_hold(
            event_of_plan(d, q, at).den().int_pre,
            m.0,
            m.2,
        ),
        buffer_bytes(m.2, d.plans@[q].frame.den(), BufferId(b.0 as nat)).contains(x),
        contract_reads(event_of_plan(d, q, at).den(), m.2, m.0, m.1).contains(x),
    ensures
        match r {
            Some(k) => loads_in(m.0, m.2, event_of_plan(d, q, at).reads@, b, k.0, k.1, x),
            None => views_write_bytes(m.0, m.2, event_of_plan(d, q, at).den().writes).contains(x),
        },
{
    let (e, f) = (event_of_plan(d, q, at), d.plans@[q].frame);
    reveal(other_reads_apart);
    let run = choose|run: Seq<usize>| #[trigger]
        coral_plan_analysis::tiles::run_listed(f, run, b.0 as int) && event_rest_apart(
            f,
            e,
            run,
            b,
        );
    let o = AroundEvent { d: d.den(), q: q as nat, args: m.2, f, b, run };
    assert(o.has(x));
    lemma_rest_apart(o, (m.0, m.1), e, x)
}

/// If a read `v` loads a byte of a unit there, a word names that unit. `mem` has the point.
proof fn lemma_load_names(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    c: (StateBuffer, ViewData),
    mem: (Mem, Args, Point),
    vx: (int, Addr),
)
    requires
        0 <= q < d.plans@.len() && args_ok(d.den(), q as nat, mem.1) && d.den().plans[q].frame
            == d.plans@[q].frame.den(),
        view_in_named_units(d, q, po, at, c.0, c.1, false) && unit_of(mem.1, c.0, vx.0).contains(
            vx.1,
        ),
        cells_all_in(c.1, c.0.buf) && point_ok(mem.0, mem.1, c.1.den(), mem.2) && cells_bytes(
            mem.0,
            mem.1,
            mem.2,
            c.1.den().cells,
        ).contains(vx.1),
    ensures
        word_names(po, at, c.0, (mem.0, mem.1), false, vx.0),
{
    let ((b, v), (m, args, pt), x) = (c, mem, vx.1);
    let u = seen_by(v, false);
    assert(u == v.den() && v.den().cells == cells_den(v.cells@)) by {
        reveal(ViewData::den);
    }
    let i = choose|i: int|
        0 <= i < v.den().cells.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.den().cells[i],
        ).contains(x);
    assert(u.cells[i] == v.cells@[i].den());
    assert(u.cells[i].buffer == BufferId(b.buf.0 as nat)) by {
        reveal(cells_all_in);
        assert(v.cells@[i].buffer == b.buf);
    }
    assert(seen_by(v, false).cells.len() == v.den().cells.len());
    lemma_view_names(d, q, po, at, (b, v, false, i), mem, vx);
}

/// **An event reads no byte of a unit unless a word of its record names the unit**, and it stores
/// into a unit only if a word for the written units names it. `m`: the memories in which it starts
/// and ends.
pub proof fn lemma_event_named(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
    m: (Mem, Mem, Args),
    vx: (int, Addr),
)
    requires
        input_bounds_ok(d) && contracts_safe(d.den()) && 0 <= q < d.plans@.len() && args_ok(
            d.den(),
            q as nat,
            m.2,
        ),
        buffer_allows_concurrent_copies(d, q, po, b) && 0 <= at.0 < d.plans@[q].units@.len() && 0
            <= at.1 < d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@.len(),
        ints_hold(event_of_plan(d, q, at).den().int_pre, m.0, m.2),
        unit_of(m.2, b, vx.0).contains(vx.1) && buffer_bytes(
            m.2,
            d.plans@[q].frame.den(),
            BufferId(b.buf.0 as nat),
        ).contains(vx.1),
        contract_reads(event_of_plan(d, q, at).den(), m.2, m.0, m.1).contains(vx.1),
    ensures
        word_names(po, at, b, (m.0, m.2), false, vx.0) || word_names(
            po,
            at,
            b,
            (m.0, m.2),
            true,
            vx.0,
        ),
        views_write_bytes(m.0, m.2, event_of_plan(d, q, at).den().writes).contains(vx.1)
            ==> word_names(po, at, b, (m.0, m.2), true, vx.0),
{
    let (e, x) = (event_of_plan(d, q, at), vx.1);
    assert(d.den().plans[q].frame == d.plans@[q].frame.den()) by {
        coral_plan_devices::devices::lemma_plan_den(d.plans@[q]);
        reveal(DeploymentData::den);
    }
    assert(event_named(d, q, po, (at.0, at.1), b) && other_reads_apart(d, q, (at.0, at.1), b.buf))
        by {
        reveal(buffer_allows_concurrent_copies);
        reveal(pool_alone);
    }
    if views_write_bytes(m.0, m.2, e.den().writes).contains(x) {
        lemma_bounds_unit(d, q, at.0);
        lemma_write_names(d, q, po, at, b, (m.0, m.2), vx);
    } else if let Some((k, pt)) = lemma_loaded_there(d, q, at, b.buf, m, x) {
        assert(view_in_named_units(d, q, po, at, b, e.reads@[k], false)) by {
            reveal(event_named);
        }
        lemma_load_names(d, q, po, at, (b, e.reads@[k]), (m.0, m.2, pt), vx);
    }
}

/// The event is one of the deployment's.
proof fn lemma_event_there(d: DeploymentData, q: int, at: (int, int))
    requires
        0 <= q < d.plans@.len() && 0 <= at.0 < d.plans@[q].units@.len()
            && d.plans@[q].units@[at.0].contract.0 < d.contracts@.len() && 0 <= at.1
            < d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@.len(),
    ensures
        d.den().plans.len() == d.plans@.len() && at.0 < d.den().plans[q].units.len() && at.1
            < contract_of(d.den(), q as nat, at.0).events.len() && contract_of(
            d.den(),
            q as nat,
            at.0,
        ).events[at.1] == event_of_plan(d, q, at).den(),
{
    let c = d.contracts@[d.plans@[q].units@[at.0].contract.0 as int];
    coral_plan_devices::devices::lemma_plan_den(d.plans@[q]);
    coral_plan_devices::devices::lemma_unit_contract(d, q, at.0);
    coral_plan_devices::devices::lemma_contract_den(c);
    reveal(DeploymentData::den);
}

/// A cell of the view that stores a byte of the buffer is one of the buffer: the buffer of every
/// other cell is in another allocation.
proof fn lemma_own_cell(
    d: DeploymentData,
    q: int,
    args: Args,
    b: BufferIx,
    vc: (ViewData, int),
    x: Addr,
)
    requires
        0 <= q < d.plans@.len() && args_ok(d.den(), q as nat, args) && d.den().plans[q].frame
            == d.plans@[q].frame.den(),
        stores_apart(d, q, vc.0, b) && 0 <= vc.1 < vc.0.write_units@.len(),
        buffer_bytes(args, d.plans@[q].frame.den(), BufferId(b.0 as nat)).contains(x),
        buffer_bytes(
            args,
            d.plans@[q].frame.den(),
            BufferId(vc.0.write_units@[vc.1].buffer.0 as nat),
        ).contains(x),
    ensures
        vc.0.write_units@[vc.1].buffer.0 == b.0,
{
    let (f, y) = (d.plans@[q].frame, vc.0.write_units@[vc.1].buffer.0);
    reveal(stores_apart);
    if y != b.0 {
        reveal(FrameData::den);
        let (b1, b2) = (BufferId(b.0 as nat), BufferId(y as nat));
        assert(f.den().buffers.contains_key(b1) && f.den().buffers.contains_key(b2));
        assert(f.den().buffers[b1] == f.buffers@[b.0 as int].den() && f.den().buffers[b2]
            == f.buffers@[y as int].den());
        assert(buffer_bytes(args, f.den(), b1).disjoint(buffer_bytes(args, f.den(), b2)));
    }
}

/// If a write view of the event may store a byte of a unit, a word for the written units names that
/// unit.
proof fn lemma_write_names(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
    mem: (Mem, Args),
    vx: (int, Addr),
)
    requires
        contracts_safe(d.den()) && 0 <= q < d.plans@.len() && args_ok(d.den(), q as nat, mem.1)
            && d.den().plans[q].frame == d.plans@[q].frame.den(),
        0 <= at.0 < d.plans@[q].units@.len() && d.plans@[q].units@[at.0].contract.0
            < d.contracts@.len() && 0 <= at.1
            < d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@.len(),
        ints_hold(event_of_plan(d, q, at).den().int_pre, mem.0, mem.1),
        event_named(d, q, po, at, b) && unit_of(mem.1, b, vx.0).contains(vx.1),
        views_write_bytes(mem.0, mem.1, event_of_plan(d, q, at).den().writes).contains(vx.1),
        buffer_bytes(mem.1, d.plans@[q].frame.den(), BufferId(b.buf.0 as nat)).contains(vx.1),
    ensures
        word_names(po, at, b, mem, true, vx.0),
{
    let (e, x) = (event_of_plan(d, q, at), vx.1);
    lemma_event_there(d, q, at);
    // The cell that stores it is of a buffer that has the byte, so of this one.
    let k = lemma_stored_through(d, q, at, mem, x);
    let v = e.writes@[k.0];
    assert(view_in_named_units(d, q, po, at, b, v, true) && stores_apart(d, q, v, b.buf)) by {
        reveal(event_named);
    }
    lemma_own_cell(d, q, mem.1, b.buf, (v, k.1), x);
    let u = seen_by(v, true);
    assert(u.cells == v.den().write_units && u.guards == v.den().guards && u.bounds
        == v.den().bounds && u.rank == v.den().rank) by {
        reveal(ViewData::den);
    }
    assert(u.cells[k.1] == v.write_units@[k.1].den() && u.cells.len() == v.write_units@.len());
    assert(point_ok(mem.0, mem.1, u, k.2));
    lemma_view_names(d, q, po, at, (b, v, true, k.1), (mem.0, mem.1, k.2), vx);
}

/// The write view, its cell and the point by which the event stores byte `x`. The byte is in that
/// cell's buffer.
proof fn lemma_stored_through(
    d: DeploymentData,
    q: int,
    at: (int, int),
    mem: (Mem, Args),
    x: Addr,
) -> (k: (int, int, Point))
    requires
        contracts_safe(d.den()) && 0 <= q < d.plans@.len() && args_ok(d.den(), q as nat, mem.1)
            && d.den().plans[q].frame == d.plans@[q].frame.den() && d.den().plans.len()
            == d.plans@.len(),
        0 <= at.0 < d.den().plans[q].units.len() && 0 <= at.1 < contract_of(
            d.den(),
            q as nat,
            at.0,
        ).events.len() && contract_of(d.den(), q as nat, at.0).events[at.1] == event_of_plan(
            d,
            q,
            at,
        ).den(),
        ints_hold(event_of_plan(d, q, at).den().int_pre, mem.0, mem.1),
        views_write_bytes(mem.0, mem.1, event_of_plan(d, q, at).den().writes).contains(x),
    ensures
        ({
            let e = event_of_plan(d, q, at);
            &&& 0 <= k.0 < e.writes@.len() && 0 <= k.1 < e.writes@[k.0].write_units@.len()
            &&& point_ok(mem.0, mem.1, e.writes@[k.0].den(), k.2) && cell_bytes(
                mem.0,
                mem.1,
                k.2,
                e.writes@[k.0].write_units@[k.1].den(),
            ).contains(x)
            &&& buffer_bytes(
                mem.1,
                d.plans@[q].frame.den(),
                BufferId(e.writes@[k.0].write_units@[k.1].buffer.0 as nat),
            ).contains(x)
        }),
{
    let ((m, args), e, f) = (mem, event_of_plan(d, q, at), d.plans@[q].frame);
    coral_plan_ir::facts::lemma_event_den(e);
    let i = choose|i: int|
        0 <= i < e.den().writes.len() && #[trigger] view_write_bytes(
            m,
            args,
            e.den().writes[i],
        ).contains(x);
    let v = e.writes@[i];
    assert(e.den().writes[i] == v.den());
    assert(view_own(m, args, f.den(), v.den())) by {
        reveal(contracts_safe);
        assert(contract_safe(d.den(), q as nat, at.0 as nat));
        reveal(contract_safe);
        assert(event_safe(
            m,
            args,
            f.den(),
            contract_of(d.den(), q as nat, at.0 as nat as int).events[at.1],
        ));
        reveal(views_safe);
    }
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v.den(), pt) && cells_bytes(m, args, pt, v.den().write_units).contains(x);
    let c = choose|c: int|
        0 <= c < v.den().write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.den().write_units[c],
        ).contains(x);
    assert(v.den().write_units.len() == v.write_units@.len() && v.den().write_units[c]
        == v.write_units@[c].den()) by {
        reveal(ViewData::den);
    }
    assert(cell_own(m, args, f.den(), pt, v.den().write_units[c])) by {
        reveal(view_own);
        assert(in_box(args, pt, v.den().rank, v.den().bounds));
    }
    (i, c, pt)
}

// ---------------------------------------------------------------- What the word is
/// The upload of a copy, as the index of an event in its plan.
// verus-lint: allow(no-new-open-spec): two casts
pub open spec fn upload_event_index(y: StoreCopy) -> (usize, usize) {
    (y.upload.0 as usize, y.upload.1 as usize)
}

/// **The unit is one that the store gave a batched request**: one that it writes or, without
/// `write`, one that it reads or writes. `w`: what the store said, which every copy has that an
/// upload before the event fills. Entries past the live batched requests belong to no request, and
/// none of them is read.
pub proof fn lemma_named_said(
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
    mem: (Mem, Args),
    w: (SpecUnitWords, Seq<BatchedRequest>),
    write: bool,
    v: int,
)
    requires
        word_names(po, at, b, mem, write, v),
        forall|y: int|
            0 <= y < po.copies@[b.store as int].len() && stands_before(
                upload_event_index(#[trigger] po.copies@[b.store as int][y]),
                at.0,
                at.1,
            ) ==> units_say(
                store_words_at(
                    mem.0,
                    mem.1,
                    po.copies@[b.store as int][y].at,
                    starts_copy(
                        po.recurrent_states@[b.store as int]->0,
                        po.copies@[b.store as int][y],
                    ),
                ),
                w.0,
                w.1,
                room(po.copies@[b.store as int][y].at),
            ),
        mem.1.ints[ParamId(po.recurrent_states@[b.store as int]->0.live as nat)] == w.0.reads.len(),
    ensures
        (exists|i: int| 0 <= i < w.0.writes.len() && #[trigger] w.0.writes[i] == v) || !write
            && exists|s: int| 0 <= s < w.0.reads.len() && (#[trigger] w.0.reads[s]).from == v,
{
    reveal(word_names);
    let (w, batch) = w;
    let (y, u, s) = choose|y: int, u: UnitRead, s: int| #[trigger]
        names_by(po, at, b, mem, write, v, (y, u, s));
    reveal(names_by);
    reveal(by_copy);
    let c = po.copies@[b.store as int][y];
    let (m, args, t) = (mem.0, mem.1, c.at);
    let tw = (t, starts_copy(po.recurrent_states@[b.store as int]->0, c));
    assert(stands_before(upload_event_index(c), at.0, at.1));
    assert(0 <= s < w.reads.len() <= t.requests) by {
        reveal(units_say);
    }
    let i0 = u.words.at + u.per * s;
    assert(word_at(m, args, u.words.buf, u.kind, i0) == buffer_word(
        m,
        args,
        BufferIx(u.words.buf),
        u.kind,
        i0,
    ));
    if !write && u.words == t.from && u.per == 1 {
        lemma_mul_basics(s);
        assert(i0 == t.from.at + s);
        lemma_state_words(m, args, tw, w, batch, s);
        assert(table_word(m, args, t.from, t.kind, s) == Some(w.reads[s].from as int));
        assert(w.reads[s].from == v);
    } else {
        let j = choose|j: int| #[trigger] written_part(c, u.words, j);
        let i = s * t.keeps + j;
        lemma_mul_nonnegative(s, t.keeps as int);
        lemma_digits(s as nat, w.reads.len(), j as nat, t.keeps as nat);
        lemma_unit_words(m, args, tw, w, batch, (s, j));
        assert(u.words.buf == t.to.buf && u.kind == t.kind);
        if t.cut is Some {
            lemma_mul_basics(s);
            assert(i0 == t.to.at + (s + j * t.requests));
            assert(word_place(t, s, j) == s + j * t.requests);
        } else {
            lemma_mul_is_commutative(s, t.keeps as int);
            assert(i0 == t.to.at + i);
            assert(word_place(t, s, j) == i);
        }
        assert(w.writes[i] == v);
    }
}

// ---------------------------------------------------------------- The check
/// The table of copy `y` that names units: with `None` those that the batched requests read, with
/// `Some(j)` word `j` of those that each writes. Returns `None` if its index does not fit the
/// number type.
fn find_copy_table(t: &StoreTables, y: &StoreCopy, b: &StateBuffer, part: Option<u32>) -> (r:
    Option<UnitRead>)
    ensures
        r matches Some(w) ==> by_copy(*t, *y, *b, part is Some, w),
{
    let (words, per) = match part {
        None => (y.at.from, 1i64),
        Some(j) => {
            if j >= y.at.keeps {
                return None;
            }
            let (more, per) = if y.at.cut.is_some() {
                ((j as i64).checked_mul(y.at.requests as i64)?, 1i64)
            } else {
                (j as i64, y.at.keeps as i64)
            };
            (TableAt { buf: y.at.to.buf, at: y.at.to.at.checked_add(more)? }, per)
        },
    };
    let r = UnitRead {
        pool: b.buf,
        page: b.bytes,
        lo: 0,
        hi: b.bytes,
        words,
        per,
        kind: y.at.kind,
        live: t.live,
    };
    proof {
        if let Some(j) = part {
            assert(written_part(*y, r.words, j as int));
        } else {
            assert(r.words == y.at.from);
        }
        reveal(by_copy);
        assert(by_copy(*t, *y, *b, part is Some, r));
    }
    Some(r)
}

/// `view_in_named_units`, decided.
fn check_view_in_named_units(
    d: &DeploymentData,
    q: usize,
    po: &InvocationPlaces,
    at: (usize, usize),
    b: &StateBuffer,
    v: &ViewData,
    write: bool,
) -> (ok: bool)
    requires
        q < d.plans@.len(),
    ensures
        ok ==> view_in_named_units(*d, q as int, *po, (at.0 as int, at.1 as int), *b, *v, write),
{
    let cells = if write {
        &v.write_units
    } else {
        &v.cells
    };
    let ghost u = view_by(*v, cells@);
    proof {
        reveal(view_in_named_units);
    }
    let mut k: usize = 0;
    while k < cells.len() && cells[k].buffer.0 != b.buf.0
        invariant
            k <= cells@.len(),
            forall|j: int| 0 <= j < k ==> (#[trigger] cells@[j]).buffer.0 != b.buf.0,
        decreases cells@.len() - k,
    {
        k += 1;
    }
    if k == cells.len() {
        assert(cells_elsewhere(u, b.buf)) by {
            reveal(cells_elsewhere);
            assert forall|j: int| 0 <= j < u.cells.len() implies (#[trigger] u.cells[j]).buffer
                != BufferId(b.buf.0 as nat) by {
                assert(u.cells[j] == cells@[j].den() && cells@[j].buffer.0 != b.buf.0);
            }
        }
        return true;
    }
    if b.store >= po.recurrent_states.len() || b.store >= po.copies.rows() {
        return false;
    }
    let t = match &po.recurrent_states[b.store] {
        Some(t) => t,
        None => return false,
    };
    let ys = po.copies.row(b.store);
    let f = &d.plans[q].frame;
    let mut y: usize = 0;
    while y < ys.len()
        invariant
            q < d.plans@.len() && *f == d.plans@[q as int].frame && u == view_by(*v, cells@)
                && b.store < po.recurrent_states@.len() && b.store < po.copies@.len(),
            po.recurrent_states@[b.store as int] == Some(*t) && ys@ == po.copies@[b.store as int]
                && y <= ys@.len(),
            u == seen_by(*v, write),
        decreases ys@.len() - y,
    {
        let c = &ys[y];
        let by = (c.upload.0 as usize, c.upload.1 as usize);
        if by.0 < at.0 || by.0 == at.0 && by.1 < at.1 {
            if !write {
                if let Some(w) = find_copy_table(t, c, b, None) {
                    if cells_units_x(f, v, cells, &w) {
                        proof {
                            reveal(view_in_named_units);
                            reveal(named_by_copy);
                            assert(named_by_copy(
                                *d,
                                q as int,
                                *po,
                                (at.0 as int, at.1 as int),
                                *b,
                                (seen_by(*v, write), write),
                                (y as int, w),
                            ));
                        }
                        return true;
                    }
                }
            }
            let mut j: u32 = 0;
            while j < c.at.keeps
                invariant
                    q < d.plans@.len() && *f == d.plans@[q as int].frame && u == view_by(*v, cells@)
                        && b.store < po.recurrent_states@.len() && b.store < po.copies@.len(),
                    po.recurrent_states@[b.store as int] == Some(*t) && ys@
                        == po.copies@[b.store as int] && y < ys@.len() && *c == ys@[y as int],
                    u == seen_by(*v, write),
                    stands_before(upload_event_index(*c), at.0 as int, at.1 as int),
                decreases c.at.keeps - j,
            {
                if let Some(w) = find_copy_table(t, c, b, Some(j)) {
                    if cells_units_x(f, v, cells, &w) {
                        proof {
                            reveal(view_in_named_units);
                            reveal(named_by_copy);
                            // A part of the table of written units may also name the units that are
                            // read.
                            assert(by_copy(*t, *c, *b, write, w)) by {
                                reveal(by_copy);
                            }
                            assert(named_by_copy(
                                *d,
                                q as int,
                                *po,
                                (at.0 as int, at.1 as int),
                                *b,
                                (seen_by(*v, write), write),
                                (y as int, w),
                            ));
                        }
                        return true;
                    }
                }
                j += 1;
            }
        }
        y += 1;
    }
    false
}

/// `stores_apart`, decided.
fn check_stores_apart(d: &DeploymentData, q: usize, v: &ViewData, b: BufferIx) -> (ok: bool)
    requires
        q < d.plans@.len(),
    ensures
        ok ==> stores_apart(*d, q as int, *v, b),
{
    let bs = &d.plans[q].frame.buffers;
    let n = bs.len();
    if b.0 >= n as u64 {
        return false;
    }
    let mut i: usize = 0;
    while i < v.write_units.len()
        invariant
            q < d.plans@.len() && *bs == d.plans@[q as int].frame.buffers && n == bs@.len() && b.0
                < n && i <= v.write_units@.len(),
            forall|k: int|
                0 <= k < i ==> {
                    let x = (#[trigger] v.write_units@[k]).buffer.0;
                    x == b.0 || x < bs@.len() && bs@[x as int].alloc != bs@[b.0 as int].alloc
                },
        decreases v.write_units@.len() - i,
    {
        let x = v.write_units[i].buffer.0;
        if x != b.0 && (x >= n as u64 || bs[x as usize].alloc == bs[b.0 as usize].alloc) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(stores_apart);
    }
    true
}

/// `event_named`, decided.
fn check_event_named(
    d: &DeploymentData,
    q: usize,
    po: &InvocationPlaces,
    at: (usize, usize),
    b: &StateBuffer,
) -> (ok: bool)
    requires
        q < d.plans@.len() && at.0 < d.plans@[q as int].units@.len()
            && d.plans@[q as int].units@[at.0 as int].contract.0 < d.contracts@.len(),
        at.1 < d.contracts@[d.plans@[q as int].units@[at.0 as int].contract.0 as int].events@.len(),
    ensures
        ok ==> event_named(*d, q as int, *po, (at.0 as int, at.1 as int), *b),
{
    let n = d.contracts.len();
    assert(d.plans@[q as int].units@[at.0 as int].contract.0 < n);
    let e = &d.contracts[d.plans[q].units[at.0].contract.0 as usize].events[at.1];
    let mut k: usize = 0;
    while k < e.reads.len()
        invariant
            q < d.plans@.len() && k <= e.reads@.len(),
            forall|i: int|
                0 <= i < k ==> view_in_named_units(
                    *d,
                    q as int,
                    *po,
                    (at.0 as int, at.1 as int),
                    *b,
                    #[trigger] e.reads@[i],
                    false,
                ),
        decreases e.reads@.len() - k,
    {
        if !check_view_in_named_units(d, q, po, at, b, &e.reads[k], false) {
            return false;
        }
        k += 1;
    }
    let mut k: usize = 0;
    while k < e.writes.len()
        invariant
            q < d.plans@.len() && k <= e.writes@.len(),
            forall|i: int|
                0 <= i < k ==> view_in_named_units(
                    *d,
                    q as int,
                    *po,
                    (at.0 as int, at.1 as int),
                    *b,
                    #[trigger] e.writes@[i],
                    true,
                ) && stores_apart(*d, q as int, e.writes@[i], b.buf),
        decreases e.writes@.len() - k,
    {
        if !check_view_in_named_units(d, q, po, at, b, &e.writes[k], true) || !check_stores_apart(
            d,
            q,
            &e.writes[k],
            b.buf,
        ) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(event_named);
    }
    true
}

/// **`allows_concurrent_state_copies`, decided** for plan `q`, whose tables lie at `po`.
pub fn check_states(d: &DeploymentData, q: usize, po: &InvocationPlaces, bs: &[StateBuffer]) -> (ok:
    bool)
    requires
        input_bounds_ok(*d) && q < d.plans@.len(),
    ensures
        ok ==> allows_concurrent_state_copies(*d, q as int, *po, bs@),
{
    let t = match tile_bases(&d.plans[q].frame) {
        Some((bases, nt)) => Tiles { bases, nt },
        None => return false,
    };
    proof {
        reveal(tiles_ok);
        reveal(allows_concurrent_state_copies);
    }
    let mut pools: Vec<BufferIx> = Vec::with_capacity(bs.len());
    let mut i: usize = 0;
    while i < bs.len()
        invariant
            i <= bs@.len() && pools@.len() == i,
            forall|k: int| 0 <= k < i ==> pools@[k] == (#[trigger] bs@[k]).buf,
        decreases bs@.len() - i,
    {
        pools.push(bs[i].buf);
        i += 1;
    }
    if !check_pools_alone(d, q, &t, &pools) {
        return false;
    }
    assert forall|k: int| 0 <= k < bs@.len() implies pool_alone(
        *d,
        q as int,
        (#[trigger] bs@[k]).buf,
    ) by {
        assert(pool_alone(*d, q as int, pools@[k]));
    }
    let us = &d.plans[q].units;
    let n = d.contracts.len();
    let mut i: usize = 0;
    while i < bs.len()
        invariant
            forall|k: int| 0 <= k < bs@.len() ==> pool_alone(*d, q as int, (#[trigger] bs@[k]).buf),
            input_bounds_ok(*d) && q < d.plans@.len() && *us == d.plans@[q as int].units && n
                == d.contracts@.len() && i <= bs@.len(),
            forall|k: int|
                0 <= k < i ==> buffer_allows_concurrent_copies(
                    *d,
                    q as int,
                    *po,
                    #[trigger] bs@[k],
                ),
        decreases bs@.len() - i,
    {
        let b = &bs[i];
        let mut u: usize = 0;
        while u < us.len()
            invariant
                input_bounds_ok(*d) && q < d.plans@.len() && *us == d.plans@[q as int].units && n
                    == d.contracts@.len() && u <= us@.len(),
                forall|v: int, j: int|
                    0 <= v < u && 0 <= j < d.contracts@[us@[v].contract.0 as int].events@.len()
                        ==> #[trigger] event_named(*d, q as int, *po, (v, j), *b),
            decreases us@.len() - u,
        {
            proof {
                lemma_bounds_unit(*d, q as int, u as int);
            }
            assert(us@[u as int].contract.0 < n);
            let m = d.contracts[us[u].contract.0 as usize].events.len();
            let mut j: usize = 0;
            while j < m
                invariant
                    q < d.plans@.len() && *us == d.plans@[q as int].units && u < us@.len()
                        && us@[u as int].contract.0 < d.contracts@.len() && m
                        == d.contracts@[us@[u as int].contract.0 as int].events@.len(),
                    forall|x: int|
                        0 <= x < j ==> #[trigger] event_named(*d, q as int, *po, (u as int, x), *b),
                decreases m - j,
            {
                if !check_event_named(d, q, po, (u, j), b) {
                    return false;
                }
                j += 1;
            }
            u += 1;
        }
        assert(buffer_allows_concurrent_copies(*d, q as int, *po, *b)) by {
            reveal(buffer_allows_concurrent_copies);
        }
        i += 1;
    }
    true
}

// ---------------------------------------------------------------- What it refuses, and what it
// lets in
/// **A plan with an event that reads a unit which no word of its record names is refused**: for
/// example one that loads another request's state, or a state by a constant index.
proof fn lemma_silent_unit_refused(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
    m: (Mem, Mem, Args),
    vx: (int, Addr),
)
    requires
        input_bounds_ok(d) && contracts_safe(d.den()) && 0 <= q < d.plans@.len() && args_ok(
            d.den(),
            q as nat,
            m.2,
        ),
        0 <= at.0 < d.plans@[q].units@.len() && 0 <= at.1
            < d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@.len(),
        ints_hold(event_of_plan(d, q, at).den().int_pre, m.0, m.2),
        unit_of(m.2, b, vx.0).contains(vx.1) && buffer_bytes(
            m.2,
            d.plans@[q].frame.den(),
            BufferId(b.buf.0 as nat),
        ).contains(vx.1),
        contract_reads(event_of_plan(d, q, at).den(), m.2, m.0, m.1).contains(vx.1),
        !word_names(po, at, b, (m.0, m.2), false, vx.0) && !word_names(
            po,
            at,
            b,
            (m.0, m.2),
            true,
            vx.0,
        ),
    ensures
        !buffer_allows_concurrent_copies(d, q, po, b),
{
    if buffer_allows_concurrent_copies(d, q, po, b) {
        lemma_event_named(d, q, po, at, b, m, vx);
    }
}

/// **A table read with another stride than its own is refused.** For example, if each batched
/// request has four words side by side, the second word of one is not a word of the next. And no
/// written part starts after the last word of the first batched request.
proof fn lemma_other_step_refused(t: StoreTables, y: StoreCopy, b: StateBuffer, w: UnitRead, j: int)
    requires
        w.per != words_apart(y),
    ensures
        !by_copy(t, y, b, true, w),
        y.at.cut is None && w.words.at == y.at.to.at + y.at.keeps ==> !written_part(y, w.words, j),
{
    reveal(by_copy);
}

/// **A view that has no cell in the buffer is accepted**, whatever tables the plan has, or none. So
/// the load, the updates and a plan without such states are accepted.
proof fn lemma_elsewhere_let_in(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
    v: ViewData,
    write: bool,
)
    requires
        cells_elsewhere(seen_by(v, write), b.buf),
    ensures
        view_in_named_units(d, q, po, at, b, v, write),
{
    reveal(view_in_named_units);
}

} // verus!
