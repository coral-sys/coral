//! **The pool that a storing kernel gives back is the pool with the step's rows stored**
//! (`lemma_called_leaves`): element by element it is what our own store leaves of the same step,
//! so all that is proved behind that store is true here too, in both readings.
//!
//! What the kernel does is believed (`kernel_stores`, asked beside the call's note). It says where
//! a row goes by the tables of the pages, and the contract by the row's slot. That the two are one
//! place is the launch's to say, and [`super::step`] has found that it does.
#[cfg(verus_keep_ghost)]
use super::super::attended::tables::*;
#[cfg(verus_keep_ghost)]
use super::super::note::{LoweringNote, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::called_windowed::{lemma_windowed_leaves, lemma_windowed_numbers};
#[cfg(verus_keep_ghost)]
use super::itself::*;
#[cfg(verus_keep_ghost)]
use super::step::*;
#[cfg(verus_keep_ghost)]
use crate::calls::believed::is_listed_with;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, ops, ops::*, unit::*, HloMeaning, RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::lemma_place_of,
    attended::{lemma_decoded, lemma_flat_five},
    attention::*,
    attention_stores::*,
    member_list::reads_back,
    rows::typed_as,
    store::*,
    stored::*,
    storing_call::*,
    storing_reads::*,
    windowed_storing::{rows_kept, storing_runs},
    windowed_stores::windowed_rows_left,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the call was
/// What the note says that the kernel was given.
pub(crate) open spec fn given_in(note: LoweringNote, f: ModuleValues) -> (
    PinnedCall,
    StoringArrays,
) {
    let v = note.storing_vals();
    (
        note.storing_call(),
        StoringArrays {
            queries: (f.m)(v.queries),
            keys: (f.m)(v.keys),
            values: (f.m)(v.values),
            pool: (f.m)(v.pool),
            pages: (f.m)(v.pages),
            lens: (f.m)(v.lens),
            starts: (f.m)(v.starts),
        },
    )
}

/// The operator's words, and what the module has of the call: the rows and the pool that came back.
spec fn made_in(note: LoweringNote, f: ModuleValues) -> (Seq<nat>, (HloMeaning, HloMeaning)) {
    match note {
        LoweringNote::StoredAndAttended { words, value, left, .. } => (
            attr_words(words@),
            ((f.m)(value), (f.m)(left)),
        ),
        _ => arbitrary(),
    }
}

/// The two halves of the step's rows as the kernel left them on this chip, the keys and the values.
/// In these words the call is a store of rows.
pub(crate) open spec fn halves_left(note: LoweringNote, f: ModuleValues, chip: int) -> (
    HloMeaning,
    HloMeaning,
) {
    let (call, a) = given_in(note, f);
    if note is StoredWindowed {
        let at = storing_runs(call, a, chip);
        (
            windowed_rows_left(at, call.kernel(), rows_kept(call), 0),
            windowed_rows_left(at, call.kernel(), rows_kept(call), 1),
        )
    } else {
        (rows_left(call, a, chip, 0), rows_left(call, a, chip, 1))
    }
}

/// The call has the kernel's types, and its tables and its pool are the module's.
proof fn lemma_call_is_typed(note: LoweringNote, f: ModuleValues, w: RunStart, chip: int)
    requires
        note.holds(f) && note is StoredAndAttended,
    ensures
        ({
            let (call, a) = given_in(note, f);
            let x = storing_at(call, a, w, chip);
            &&& is_storing(call, x.z) && x.typed(call) && x.xs.len() == 7
            &&& x.xs[3] == ops::reshape(w, (a.pool)(w), call.inputs@[3].spec())
            &&& x.xs[4] == (a.pages)(w) && x.xs[5] == (a.lens)(w) && x.xs[6] == (a.starts)(w)
            &&& (a.pool)(w).ty == pool_kept(call)
        }),
{
    let (call, a) = given_in(note, f);
    let x = storing_at(call, a, w, chip);
    reveal(LoweringNote::holds);
    reveal(stores_and_attends);
    lemma_storing_types(call);
    reveal(typed_as);
    assert(x.xs.len() == 7);
    assert((a.pages)(w).ty == call.inputs@[4].spec() && (a.lens)(w).ty == call.inputs@[5].spec()
        && (a.starts)(w).ty == call.inputs@[6].spec() && (a.pool)(w).ty == pool_kept(call));
    assert(x.typed(call)) by {
        reveal(StoringCall::typed);
        assert forall|i: int| 0 <= i < x.xs.len() implies (#[trigger] x.xs[i]).ty
            == call.inputs@[i].spec() by {
            assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5 || i == 6);
        }
    }
}

// ---------------------------------------------------------------- The two orders of the pool
/// Of one head the half counts the same outside it and inside it.
proof fn lemma_half_of_one_head(front: int, half: int, head: int)
    requires
        head == 0,
    ensures
        (front * 2 + half) * 1 + head == (front * 1 + head) * 2 + half,
{
}

/// The module's pool has the halves outside the one head, the kernel's inside it.
proof fn lemma_half_place_back(pages: u64, page: u64, dim: u64, i: HloIndex)
    requires
        inside(seq![pages, page, 2, 1, dim], i),
    ensures
        unflat(seq![pages, page, 1, 2, dim], flat(seq![pages, page, 2, 1, dim], i)) == seq![
            i[0],
            i[1],
            i[3],
            i[2],
            i[4],
        ],
{
    let (own, theirs) = (seq![pages, page, 2, 1, dim], seq![pages, page, 1, 2, dim]);
    let at = seq![i[0], i[1], i[3], i[2], i[4]];
    let front = i[0] * page + i[1];
    assert(i[3] == 0 && 0 <= i[2] < 2 && i.len() == 5 && inside(theirs, at)) by {
        reveal(inside);
        assert(0 <= i[0] < own[0] && 0 <= i[1] < own[1] && 0 <= i[2] < own[2] && 0 <= i[3] < own[3]
            && 0 <= i[4] < own[4]);
        assert forall|d: int| 0 <= d < at.len() implies 0 <= #[trigger] at[d] < theirs[d] by {
            assert(d == 0 || d == 1 || d == 2 || d == 3 || d == 4);
        }
    }
    lemma_flat_five(own, i);
    lemma_flat_five(theirs, at);
    lemma_half_of_one_head(front, i[2], i[3]);
    assert(flat(own, i) == flat(theirs, at));
    lemma_place_of(theirs, at);
}

/// The pool's two shapes.
proof fn lemma_pool_types(note: LoweringNote, f: ModuleValues)
    requires
        note.holds(f) && note is StoredAndAttended,
    ensures
        ({
            let call = given_in(note, f).0;
            let (own, theirs) = (pool_kept(call), call.inputs@[3].spec());
            &&& own.element is U16 && theirs.element is U16 && call.outputs@[1].spec() == theirs
            &&& own.shape == seq![own.shape[0], own.shape[1], 2, 1, own.shape[4]]
            &&& theirs.shape == seq![own.shape[0], own.shape[1], 1, 2, own.shape[4]]
        }),
{
    let call = given_in(note, f).0;
    reveal(LoweringNote::holds);
    reveal(stores_and_attends);
    lemma_storing_types(call);
}

/// What the module has as the pool afterwards is the kernel's, element by element.
proof fn lemma_pool_returned(
    note: LoweringNote,
    f: ModuleValues,
    w: RunStart,
    chip: int,
    i: PoolElement,
)
    requires
        note.holds(f) && note is StoredAndAttended,
        inside(pool_kept(given_in(note, f).0).shape, i.index()),
    ensures
        note matches LoweringNote::StoredAndAttended { left, .. } ==> {
            let (call, a) = given_in(note, f);
            ((f.m)(left)(w).at)(chip, i.index()) == storing_at(call, a, w, chip).left(
                w,
                call.kernel(),
                seq![i.page, i.position, i.head, i.half, i.number],
            )
        },
{
    let (call, a) = given_in(note, f);
    lemma_pool_types(note, f);
    let s = pool_kept(call).shape;
    lemma_half_place_back(s[0], s[1], s[4], i.index());
    reveal(LoweringNote::holds);
    reveal(stores_and_attends);
}

// ---------------------------------------------------------------- The step
/// The step's sizes are the library kernel's.
pub(crate) proof fn lemma_library_step(x: StepSeen, note: LoweringNote, f: ModuleValues)
    requires
        is_step_of(x, note) && note.holds(f) && note is StoredAndAttended,
    ensures
        ({
            let (call, z) = (note.storing_call(), storing_sizes(note.storing_call()));
            &&& is_listed_with(call.kernel(), z.dim) && x.pool_ty() == pool_kept(call)
            &&& x.rows == z.rows && x.dim == z.dim && x.many == z.pages
            &&& x.heads == 1 && x.head == x.dim
            &&& x.t.page == z.page && x.t.requests == z.requests && x.t.listed == z.listed
        }),
{
    reveal(is_step_of);
    lemma_storing_note(note, f);
    vstd::arithmetic::mul::lemma_mul_basics(x.head as int);
}

/// What the reading call behind such a store would be, with the store in front of it.
spec fn read_behind(
    of: (PinnedCall, StoringArrays),
    x: StepSeen,
    s: PoolStore,
    w: RunStart,
    args: Args,
) -> ReadAfterStore {
    ReadAfterStore {
        call: storing_at(of.0, of.1, w, s.chip).behind(w, of.0.kernel()),
        t: x.pool_ty(),
        from: s.kept,
        rows: x.rows,
        live: x.t.live(args),
        served: x.t.on(args),
    }
}

/// It reads the step's tables.
proof fn lemma_reads_the_step(
    p: Program,
    k: KernelContract,
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    (g, chip): (int, int),
    (w, args): (RunStart, Args),
)
    requires
        step_found(p, k, f, x, chip) && is_step_of(x, note),
        note.holds(f) && note is StoredAndAttended,
    ensures
        ({
            let s = x.store(f, (g, chip), halves_left(note, f, chip));
            reads_step(x.tables(f, s), read_behind(given_in(note, f), x, s, w, args), w, args)
        }),
{
    let of = given_in(note, f);
    let s = x.store(f, (g, chip), halves_left(note, f, chip));
    let y = read_behind(of, x, s, w, args);
    lemma_call_is_typed(note, f, w, chip);
    lemma_step_found(p, k, f, x, (g, chip), halves_left(note, f, chip));
    lemma_tables_are_values(p, k, f, x, chip);
    reveal(is_step_of);
    lemma_library_step(x, note, f);
    assert(y.call.xs[2] == (of.1.pages)(w) && y.call.xs[3] == (of.1.lens)(w) && y.call.xs[4] == (
    of.1.starts)(w));
    reveal(reads_step);
}

/// What the rows left are of is one step with that reading.
proof fn lemma_of_the_step(
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    (g, chip): (int, int),
    (w, args): (RunStart, Args),
)
    requires
        is_step_of(x, note) && note.holds(f) && note is StoredAndAttended,
        ({
            let s = x.store(f, (g, chip), halves_left(note, f, chip));
            launch_says(read_behind(given_in(note, f), x, s, w, args), w)
        }),
    ensures
        ({
            let (of, s) = (given_in(note, f), x.store(f, (g, chip), halves_left(note, f, chip)));
            of_one_step(
                storing_at(of.0, of.1, w, chip),
                read_behind(of, x, s, w, args),
                w,
                of.0.kernel(),
            )
        }),
{
    let of = given_in(note, f);
    let s = x.store(f, (g, chip), halves_left(note, f, chip));
    let y = read_behind(of, x, s, w, args);
    let (words, made) = made_in(note, f);
    assert(stores_and_attends(of.0, words, of.1, made)) by {
        reveal(LoweringNote::holds);
    }
    assert(x.pool_ty() == pool_kept(of.0) && (f.m)(x.pool.value) == of.1.pool) by {
        reveal(is_step_of);
        lemma_library_step(x, note, f);
    }
    assert(y.call.tables_right(y.live)) by {
        reveal(launch_says);
    }
    lemma_is_one_step(of.0, words, of.1, made, w, y);
}

/// **An element of the pool that comes back**: that of the row at whose slot it is, as the kernel
/// left it, and where no row has that slot the element that was there. It is what a store of ours
/// says of its pool ([`stored_at`]), in the same run, whichever reading it is of.
proof fn lemma_library_leaves(
    (p, rd, k): (Program, ByteReading, KernelContract),
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    (g, chip): (int, int),
    run: (Args, Mem, bool, RunsOwn),
    i: PoolElement,
)
    requires
        step_found(p, k, f, x, chip) && is_step_of(x, note) && 0 <= chip < p.chips,
        note.holds(f) && note.asks(rd) && note is StoredAndAttended,
        launched(p, k, run.0, run.1),
        inside(x.pool_ty().shape, i.index()),
    ensures
        note matches LoweringNote::StoredAndAttended { left, .. } ==> stored_at(
            x.pool_ty(),
            x.rows,
            x.store(f, (g, chip), halves_left(note, f, chip)).kept,
            (f.m)(left),
            world(p, rd, launch_of(k), run.0, run.1, run.2, run.3),
            chip,
            i,
        ),
{
    let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
    let of = given_in(note, f);
    let s = x.store(f, (g, chip), halves_left(note, f, chip));
    let (c, y) = (storing_at(of.0, of.1, w, chip), read_behind(of, x, s, w, run.0));
    let (t, own) = (x.pool_ty(), own_left(x.pool_ty(), x.rows, s.kept));
    lemma_decoded(p, rd, launch_of(k), (run.0, run.1), run.2, run.3);
    assert(w.chips == p.chips) by {
        reveal(world);
    }
    lemma_call_is_typed(note, f, w, chip);
    lemma_step_found(p, k, f, x, (g, chip), halves_left(note, f, chip));
    lemma_reads_the_step(p, k, f, (note, x), (g, chip), (w, run.0));
    lemma_step_says(p, rd, k, x.tables(f, s), run, y);
    lemma_of_the_step(f, (note, x), (g, chip), (w, run.0));
    lemma_own_left(t, x.rows, s.kept);
    assert(kernel_stores(w, of.0) && is_listed_with(of.0.kernel(), storing_sizes(of.0).dim)) by {
        reveal(is_step_of);
        lemma_library_step(x, note, f);
    }
    lemma_one_element(c, y, w, of.0, own, i);
    assert(pool_kept(of.0) == t) by {
        reveal(is_step_of);
        lemma_library_step(x, note, f);
    }
    lemma_pool_returned(note, f, w, chip, i);
    assert(stored_at(t, x.rows, s.kept, own, w, chip, i)) by {
        reveal(launch_says);
        reveal(stores);
    }
    reveal(stored_at);
}

/// The rows that are stored have the numbers of a row of the pool.
proof fn lemma_library_long(x: StepSeen, note: LoweringNote, f: ModuleValues, w: RunStart)
    requires
        is_step_of(x, note) && note.holds(f) && note is StoredAndAttended,
    ensures
        ({
            let a = given_in(note, f).1;
            (a.keys)(w).ty.shape[1] == x.dim && (a.values)(w).ty.shape[1] == x.dim
        }),
{
    lemma_library_step(x, note, f);
    reveal(LoweringNote::holds);
    reveal(stores_and_attends);
    reveal(typed_as);
}

// ---------------------------------------------------------------- The numbers
/// **A live row's key and value come back as its numbers**: what the kernel left of the row reads
/// back as the numbers that it was given ([`reads_back`]).
proof fn lemma_library_numbers(
    (p, rd, k): (Program, ByteReading, KernelContract),
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    (g, chip): (int, int),
    run: (Args, Mem, bool, RunsOwn),
    (half, t): (int, int),
)
    requires
        step_found(p, k, f, x, chip) && is_step_of(x, note) && 0 <= chip < p.chips,
        note.holds(f) && note.asks(rd) && note is StoredAndAttended && run.2,
        launched(p, k, run.0, run.1),
        0 <= half < 2 && 0 <= t < live_rows(k, run.1, run.0),
    ensures
        ({
            let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
            let (a, kept) = (given_in(note, f).1, halves_left(note, f, chip));
            let (new, left) = if half == 0 {
                (a.keys, kept.0)
            } else {
                (a.values, kept.1)
            };
            reads_back(w, new, left, (chip, t)) && new(w).ty.shape[1] == x.dim
        }),
{
    reveal(reads_back);
    let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
    let of = given_in(note, f);
    let s = x.store(f, (g, chip), halves_left(note, f, chip));
    let y = read_behind(of, x, s, w, run.0);
    let (words, made) = made_in(note, f);
    lemma_decoded(p, rd, launch_of(k), (run.0, run.1), run.2, run.3);
    assert(w.chips == p.chips && w.exact) by {
        reveal(world);
    }
    lemma_step_found(p, k, f, x, (g, chip), halves_left(note, f, chip));
    lemma_reads_the_step(p, k, f, (note, x), (g, chip), (w, run.0));
    lemma_step_says(p, rd, k, x.tables(f, s), run, y);
    lemma_of_the_step(f, (note, x), (g, chip), (w, run.0));
    lemma_live_is(p, k, x.tables(f, s), run.0, run.1);
    assert(y.call.rows_by_request(y.live)) by {
        reveal(launch_says);
        reveal(PagedCall::tables_right);
    }
    assert(t < y.call.start(y.call.z.requests)) by {
        reveal(PagedCall::rows_by_request);
    }
    let r = lemma_whose_row(y.call, y.live, t, y.call.z.requests);
    assert(stores_and_attends(of.0, words, of.1, made)) by {
        reveal(LoweringNote::holds);
    }
    assert(kernel_stores(w, of.0) && is_listed_with(of.0.kernel(), storing_sizes(of.0).dim)) by {
        reveal(is_step_of);
        lemma_library_step(x, note, f);
    }
    lemma_left_reads_back((of.0, words), of.1, made, w, y, (t, r), half);
    lemma_library_long(x, note, f, w);
}

// ---------------------------------------------------------------- Whichever kernel it is
/// **An element of the pool that comes back** is that of the row at whose slot it is, as the kernel
/// left it, and where no row has that slot the element that was there ([`stored_at`]), in the same
/// run, whichever reading it is of and whichever pinned kernel stored the rows.
pub(crate) proof fn lemma_called_leaves(
    of: (Program, ByteReading, KernelContract),
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    at: (int, int),
    run: (Args, Mem, bool, RunsOwn),
    i: PoolElement,
)
    requires
        step_found(of.0, of.2, f, x, at.1) && is_step_of(x, note) && 0 <= at.1 < of.0.chips,
        note.holds(f) && note.asks(of.1) && note.stores_itself(),
        launched(of.0, of.2, run.0, run.1),
        inside(x.pool_ty().shape, i.index()),
    ensures
        stored_at(
            x.pool_ty(),
            x.rows,
            x.store(f, at, halves_left(note, f, at.1)).kept,
            (f.m)(note.storing_vals().left),
            world(of.0, of.1, launch_of(of.2), run.0, run.1, run.2, run.3),
            at.1,
            i,
        ),
{
    if note is StoredWindowed {
        lemma_windowed_leaves(of, f, (note, x), at, run, i);
    } else {
        lemma_library_leaves(of, f, (note, x), at, run, i);
    }
}

/// **A live row's key and value come back as its numbers**, whichever pinned kernel stored them.
pub(crate) proof fn lemma_called_numbers(
    of: (Program, ByteReading, KernelContract),
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    at: (int, int),
    run: (Args, Mem, bool, RunsOwn),
    (half, t): (int, int),
)
    requires
        step_found(of.0, of.2, f, x, at.1) && is_step_of(x, note) && 0 <= at.1 < of.0.chips,
        note.holds(f) && note.asks(of.1) && note.stores_itself() && run.2,
        launched(of.0, of.2, run.0, run.1),
        0 <= half < 2 && 0 <= t < live_rows(of.2, run.1, run.0),
    ensures
        ({
            let w = world(of.0, of.1, launch_of(of.2), run.0, run.1, run.2, run.3);
            let (a, kept) = (given_in(note, f).1, halves_left(note, f, at.1));
            let (new, left) = if half == 0 {
                (a.keys, kept.0)
            } else {
                (a.values, kept.1)
            };
            reads_back(w, new, left, (at.1, t)) && new(w).ty.shape[1] == x.dim
        }),
{
    reveal(reads_back);
    if note is StoredWindowed {
        lemma_windowed_numbers(of, f, (note, x), at, run, (half, t));
    } else {
        lemma_library_numbers(of, f, (note, x), at, run, (half, t));
    }
}

} // verus!
