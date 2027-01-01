//! **The pool that a windowed storing kernel gives back is the pool with the step's rows stored**
//! (`lemma_windowed_leaves`), and a live row's numbers read back as they were given
//! (`lemma_windowed_numbers`): what [`super::called`] says of the library's kernel, for one with
//! key heads, a window and a scale of its own.
//!
//! What it does with the rows is believed (`kernel_stores_windowed`, asked beside the call's note);
//! that the places which it finds by the tables are the contract's slots is
//! [`crate::proofs::windowed_stores`], from what [`super::step`] has found.
#[cfg(verus_keep_ghost)]
use super::super::attended::tables::*;
#[cfg(verus_keep_ghost)]
use super::super::note::{LoweringNote, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::called::{given_in, halves_left};
#[cfg(verus_keep_ghost)]
use super::itself::*;
#[cfg(verus_keep_ghost)]
use super::step::*;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, ops::*, unit::*, HloMeaning, RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::lemma_decoded,
    attention::*,
    attention_stores::*,
    attention_windowed_stores::*,
    member_list::reads_back,
    rows::typed_as,
    store::*,
    stored::*,
    storing_call::StoringArrays,
    storing_reads::{lemma_own_left, own_left},
    windowed_stores::*,
    windowed_storing::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
use vstd::prelude::*;

verus! {

/// The operator's words, and what the module has of the call: the rows and the pool that came back.
pub(crate) open spec fn made_in(note: LoweringNote, f: ModuleValues) -> (
    Seq<nat>,
    (HloMeaning, HloMeaning),
) {
    match note {
        LoweringNote::StoredWindowed(n) => (attr_words(n.words@), ((f.m)(n.value), (f.m)(n.left))),
        _ => arbitrary(),
    }
}

/// What the reading call behind such a store would be, with the store in front of it.
pub(crate) open spec fn left_read(
    of: (PinnedCall, StoringArrays),
    x: StepSeen,
    s: PoolStore,
    (w, args): (RunStart, Args),
) -> ReadAfterStore {
    ReadAfterStore {
        call: storing_in(of.0, of.1, w, s.chip).call.behind(w, of.0.kernel()),
        t: x.pool_ty(),
        from: s.kept,
        rows: x.rows,
        live: x.t.live(args),
        served: x.t.on(args),
    }
}

/// The step is the kernel's by its sizes, and the note says what the call was.
pub(crate) proof fn lemma_windowed_sized(note: LoweringNote, f: ModuleValues, x: StepSeen)
    requires
        is_step_of(x, note) && note.holds(f) && note is StoredWindowed,
    ensures
        ({
            let (of, (words, made)) = (given_in(note, f), made_in(note, f));
            let (call, z) = (of.0, storing_sizes(of.0));
            &&& stores_windowed(call, words, of.1, made) && x.pool_ty() == call.inputs@[3].spec()
            &&& (f.m)(x.pool.value) == of.1.pool && (f.m)(x.pages.value) == of.1.pages
            &&& (f.m)(x.lens.value) == of.1.lens && (f.m)(x.starts.value) == of.1.starts
            &&& x.rows == z.rows && x.many == z.pages && x.t.page == z.page
            &&& x.t.requests == z.requests && x.t.listed == z.listed && x.head == z.dim
            &&& x.dim == x.heads * x.head && x.heads == call.inputs@[3].spec().shape[3]
            &&& forall|w: RunStart, chip: int|
                #![trigger storing_in(call, of.1, w, chip)]
                {
                    let s = storing_in(call, of.1, w, chip);
                    s.window > 0 ==> s.call.z.rows <= s.window
                }
        }),
{
    reveal(is_step_of);
    lemma_storing_note(note, f);
    reveal(LoweringNote::holds);
    let (call, words) = (given_in(note, f).0, made_in(note, f).0);
    assert(fits_storing(call, words)) by {
        reveal(stores_windowed);
    }
    lemma_storing_shapes(call, words);
}

/// **It is one step with the kernel's call**, in a run of the launch, whichever reading it is of:
/// the launch says of the slots what a store asks, and the statement speaks of the call.
pub(crate) proof fn lemma_left_of_the_step(
    (p, rd, k): (Program, ByteReading, KernelContract),
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    (g, chip): (int, int),
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        step_found(p, k, f, x, chip) && is_step_of(x, note) && 0 <= chip < p.chips,
        note.holds(f) && note is StoredWindowed && launched(p, k, run.0, run.1),
    ensures
        ({
            let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
            let of = given_in(note, f);
            let s = x.store(f, (g, chip), halves_left(note, f, chip));
            let y = left_read(of, x, s, (w, run.0));
            &&& reads_left(of.0, of.1, (w, chip), y) && launch_says(y, w)
            &&& windowed_step(storing_in(of.0, of.1, w, chip), y, w, of.0)
            &&& w.chips == p.chips && y.live == live_rows(k, run.1, run.0)
        }),
{
    let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
    let (of, (words, made)) = (given_in(note, f), made_in(note, f));
    let s = x.store(f, (g, chip), halves_left(note, f, chip));
    let y = left_read(of, x, s, (w, run.0));
    assert(w.chips == p.chips) by {
        reveal(world);
    }
    lemma_windowed_sized(note, f, x);
    lemma_storing_typed(of.0, words, of.1, made, w, chip);
    lemma_step_found(p, k, f, x, (g, chip), halves_left(note, f, chip));
    lemma_tables_are_values(p, k, f, x, chip);
    let tables = x.tables(f, s);
    assert(reads_step(tables, y, w, run.0)) by {
        assert(y.call.xs[2] == (of.1.pages)(w) && y.call.xs[3] == (of.1.lens)(w) && y.call.xs[4]
            == (of.1.starts)(w));
        reveal(reads_step);
    }
    lemma_step_says(p, rd, k, tables, run, y);
    lemma_live_is(p, k, tables, run.0, run.1);
    assert(reads_left(of.0, of.1, (w, chip), y));
    lemma_reads_left(of.0, words, of.1, made, (w, chip), y);
}

/// **An element of the pool that comes back**: that of the row at whose slot it is, as the kernel
/// left it, and where no row has that slot the element that was there.
pub(crate) proof fn lemma_windowed_leaves(
    (p, rd, k): (Program, ByteReading, KernelContract),
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    (g, chip): (int, int),
    run: (Args, Mem, bool, RunsOwn),
    i: PoolElement,
)
    requires
        step_found(p, k, f, x, chip) && is_step_of(x, note) && 0 <= chip < p.chips,
        note.holds(f) && note.asks(rd) && note is StoredWindowed,
        launched(p, k, run.0, run.1),
        inside(x.pool_ty().shape, i.index()),
    ensures
        stored_at(
            x.pool_ty(),
            x.rows,
            x.store(f, (g, chip), halves_left(note, f, chip)).kept,
            (f.m)(note.storing_vals().left),
            world(p, rd, launch_of(k), run.0, run.1, run.2, run.3),
            chip,
            i,
        ),
{
    let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
    let (of, (words, made)) = (given_in(note, f), made_in(note, f));
    let s = x.store(f, (g, chip), halves_left(note, f, chip));
    let (t, own) = (x.pool_ty(), own_left(x.pool_ty(), x.rows, s.kept));
    let (c, y) = (storing_in(of.0, of.1, w, chip), left_read(of, x, s, (w, run.0)));
    lemma_decoded(p, rd, launch_of(k), (run.0, run.1), run.2, run.3);
    lemma_windowed_sized(note, f, x);
    lemma_left_of_the_step((p, rd, k), f, (note, x), (g, chip), run);
    lemma_step_found(p, k, f, x, (g, chip), halves_left(note, f, chip));
    assert forall|v: RunStart| (#[trigger] (s.kept.slots)(v)).ty.shape == seq![x.rows] by {
        lemma_first_words(s, v);
    }
    lemma_own_left(t, x.rows, s.kept);
    lemma_windowed_element(c, y, w, of.0, own, i);
    assert(((made.1)(w).at)(chip, i.index()) == c.call.left(w, of.0.kernel(), i.index())) by {
        reveal(stores_windowed);
        lemma_storing_shapes(of.0, words);
    }
    assert(stored_at(t, x.rows, s.kept, own, w, chip, i)) by {
        reveal(launch_says);
        reveal(stores);
    }
    reveal(stored_at);
}

/// **A live row's key and value come back as its numbers.**
pub(crate) proof fn lemma_windowed_numbers(
    (p, rd, k): (Program, ByteReading, KernelContract),
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    (g, chip): (int, int),
    run: (Args, Mem, bool, RunsOwn),
    (half, t): (int, int),
)
    requires
        step_found(p, k, f, x, chip) && is_step_of(x, note) && 0 <= chip < p.chips,
        note.holds(f) && note.asks(rd) && note is StoredWindowed && run.2,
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
    let (of, (words, made)) = (given_in(note, f), made_in(note, f));
    let s = x.store(f, (g, chip), halves_left(note, f, chip));
    let y = left_read(of, x, s, (w, run.0));
    lemma_decoded(p, rd, launch_of(k), (run.0, run.1), run.2, run.3);
    assert(w.exact) by {
        reveal(world);
    }
    lemma_windowed_sized(note, f, x);
    lemma_left_of_the_step((p, rd, k), f, (note, x), (g, chip), run);
    assert(y.call.rows_by_request(y.live)) by {
        reveal(launch_says);
        reveal(PagedCall::tables_right);
    }
    assert(t < y.call.start(y.call.z.requests) && 0 <= y.call.z.requests) by {
        reveal(PagedCall::rows_by_request);
    }
    let r = lemma_whose_row(y.call, y.live, t, y.call.z.requests);
    lemma_windowed_left_back(of.0, words, of.1, made, (w, chip), y, ((t, r), half));
}

} // verus!
