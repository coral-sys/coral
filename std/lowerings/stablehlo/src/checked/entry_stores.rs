//! **A store of entries is the step's** (`lemma_stores_the_step`): what the search of a finished
//! module finds of such a store ([`super::entries_kept`]) is, in each launch of the unit, all that
//! a read behind it rests on ([`crate::proofs::entry_behind`]). The slots are those of the
//! contract's facts, each made row goes by the slot of the row that the host's list names for it,
//! and the list names every row that closes a block.
//!
//! The step is said by the words of memory (`step_of`), whichever of the tables the program is
//! given: a text that finds its entries by the number of closed blocks is given no lengths.
//!
//! **The store's lemma speaks of every run**, also of one whose slots no launch has. Of these
//! nothing has to be shown: `slots_listed` has no slot on such a chip, so none is asked there.
#[cfg(verus_keep_ghost)]
use super::attended::{
    said::word,
    step::{lengths_stand, pages_stand, rows_stand, step_fits},
    tables::{
        call_has, lemma_call_lengths, lemma_call_pages, lemma_call_rows, lemma_flat_two,
        lemma_old_kept, lemma_own_placed, lemma_rise, lemma_row_ends, slots_are,
    },
};
use super::attended::step::TablesSeen;
#[cfg(verus_keep_ghost)]
use super::closing::closing_listed;
use super::closed::ClosedSeen;
use super::closing::ClosingSeen;
use super::ended_places::EndedPlacesNote;
#[cfg(verus_keep_ghost)]
use super::entries_kept::{
    has_both_tables, lemma_ends_listed, lemma_list_names_once, lemma_tables_in_run, says_all,
};
use super::entries_kept::EntriesFound;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use super::pool::{facts::SlotWords, TableSeen};
#[cfg(verus_keep_ghost)]
use super::stored_rows::StoredRowsNote;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, RunStart, RunsOwn};
use crate::meaning::HloMeaning;
use crate::proofs::row_store::RowPool;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attention::*, entry_behind::*, listed_places::*, paged_port::word_of, row_store::*,
    row_store_calls::*, row_store_ends::*, rows_table::*, store::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
use vstd::prelude::*;

verus! {

/// What the search of the module found of a store of entries: the words of the facts, the note of
/// the places, the two tables that the program takes, and the sizes.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct EntryStore {
    /// The step's tables, its closed blocks, and the host's list of the closing rows.
    pub said: (TablesSeen, ClosedSeen, ClosingSeen),
    /// The slots, and by which numbers of the launch they are counted.
    pub words: SlotWords,
    /// The note of the places.
    pub note: EndedPlacesNote,
    /// The slots of all rows, and the list.
    pub tables: (TableSeen, TableSeen),
    /// Rows of the step, pages of the pool, entries of a page.
    pub sizes: (u64, u64, u64),
    /// How many entries the list has, which is how many rows are made.
    pub made: u64,
    /// The chip.
    pub chip: int,
}

/// The pool, and what the store is given, but for the slots.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct EntryPool {
    /// The pool, with one place for each block.
    pub k: RowPool,
    /// The pool as it was.
    pub pool: HloMeaning,
    /// What each made row brings.
    pub new: HloMeaning,
}

// ---------------------------------------------------------------- The step, by memory
/// A table of the launch as a value: integer `flat(i)` of its array at index `i`, on every chip.
pub(crate) open spec fn table_value(
    at: super::bytes::named::Lies,
    shape: Seq<u64>,
    (m, args): (Mem, Args),
) -> HloValue {
    HloValue {
        ty: Ty { element: Element::I32, shape },
        at: |c: int, i: HloIndex| HloNum::Int(word_of(at.array(), m, args, flat(shape, i))),
    }
}

impl EntryStore {
    /// It was found in a module with these values, and the contract says all of it.
    pub(crate) open spec fn found(
        self,
        (p, k): (Program, KernelContract),
        f: ModuleValues,
        of: EntryPool,
    ) -> bool {
        let ((t, c, l), (rows, pages, page), n) = (self.said, self.sizes, self.note);
        &&& has_both_tables((p, k), f, n, self.tables, (rows, self.made, self.chip))
        &&& says_all(k, (t, c, l), (self.words, rows, pages)) && 0 <= self.chip < p.chips
        &&& self.words.table == self.tables.0.at && l.which == self.tables.1.at && l.many
            == self.made
        &&& c.block == n.block && 0 < n.block && 0 < page && self.words.positions == page * n.block
        &&& 0 < pages * self.words.positions <= i32::MAX && 0 < self.made
        &&& of.k.fits() && of.k.block == n.block && of.k.places == pages * page
    }

    /// The tables of the step in one launch, as a read of a pool has them. Only these are said of
    /// it: there is no query, and no pool of keys.
    pub(crate) open spec fn call(self, (m, args): (Mem, Args)) -> PagedCall {
        let (t, (rows, pages, _)) = (self.said.0, self.sizes);
        let none = table_value(t.table, seq![t.requests, t.listed], (m, args));
        PagedCall {
            z: PagedSizes {
                rows: rows as int,
                heads: 1,
                dim: 1,
                pages: pages as int,
                page: t.page as int,
                requests: t.requests as int,
                listed: t.listed as int,
            },
            xs: seq![
                none,
                none,
                table_value(t.table, seq![t.requests, t.listed], (m, args)),
                table_value(t.lens, seq![t.requests], (m, args)),
                table_value(t.starts, seq![(t.requests + 1) as u64], (m, args)),
            ],
            chip: self.chip,
        }
    }

    /// The step: these tables, the slots as the module has them, and how many rows and requests are
    /// live. It is one for all pools that the step stores entries into, so no pool is said here:
    /// of its arrays a read behind a store asks the slots alone.
    pub(crate) open spec fn step_of(
        self,
        f: ModuleValues,
        (m, args): (Mem, Args),
    ) -> ReadAfterStore {
        let (t, slots) = (self.said.0, (f.m)(self.note.slots));
        ReadAfterStore {
            call: self.call((m, args)),
            t: f.ty(self.note.slots),
            from: StoreArrays { pool: slots, slots, keys: slots, values: slots },
            rows: self.sizes.0,
            live: t.live(args),
            served: t.on(args),
        }
    }

    /// The slots of the rows that the list names.
    pub(crate) open spec fn listed(self, f: ModuleValues) -> HloMeaning {
        listed_by(((f.m)(self.note.slots), (f.m)(self.note.which)), self.note.ty(f))
    }

    /// The same on each chip where they are integers of their type, and no slot on any other.
    pub(crate) open spec fn slots_listed(self, f: ModuleValues) -> HloMeaning {
        let listed = self.listed(f);
        |w: RunStart|
            HloValue {
                ty: listed(w).ty,
                at: |c: int, i: HloIndex|
                    if in_their_type(listed(w), c) {
                        (listed(w).at)(c, i)
                    } else {
                        HloNum::Unknown
                    },
            }
    }

    /// **The store and the read behind it**, in one launch.
    pub(crate) open spec fn behind(
        self,
        f: ModuleValues,
        of: EntryPool,
        (m, args): (Mem, Args),
    ) -> EntriesAfterStore {
        EntriesAfterStore {
            steps: self.step_of(f, (m, args)),
            page: self.sizes.2 as int,
            k: of.k,
            a: RowArrays { pool: of.pool, slots: self.slots_listed(f), new: of.new },
            made: self.made,
            which: (f.m)(self.note.which),
        }
    }
}

// ---------------------------------------------------------------- What a module has
/// The pool of a noted store, each place of it standing for a block of so many positions.
pub(crate) open spec fn entry_pool(k: StoredRowsNote, f: ModuleValues, block: int) -> EntryPool {
    EntryPool { k: RowPool { block, ..k.pool_in(f) }, pool: (f.m)(k.pool), new: (f.m)(k.new) }
}

impl EntriesFound {
    /// The store of `made` listed entries on that chip.
    pub(crate) open spec fn store(self, made: u64, chip: int) -> EntryStore {
        EntryStore {
            said: self.said,
            words: self.words,
            note: self.note,
            tables: self.tables,
            sizes: self.sizes,
            made,
            chip,
        }
    }
}

/// **What was found of a noted store is a store of entries**, and its value is what that leaves.
pub(crate) proof fn lemma_found_store(
    (g, what): (EntriesFound, StoredRowsNote),
    (p, k): (Program, KernelContract),
    f: ModuleValues,
    chip: int,
)
    requires
        what.holds(f) && g.note.value == what.slots && 0 < what.rows && 0 <= chip < p.chips,
        g.right((p, k), f, (what.rows, what.places, chip)),
    ensures
        ({
            let of = entry_pool(what, f, g.note.block as int);
            &&& g.store(what.rows, chip).found((p, k), f, of)
            &&& stores_rows(
                of.k,
                what.rows,
                RowArrays {
                    pool: of.pool,
                    slots: g.store(what.rows, chip).slots_listed(f),
                    new: of.new,
                },
                (f.m)(what.value),
            )
        }),
{
    let (e, of) = (g.store(what.rows, chip), entry_pool(what, f, g.note.block as int));
    reveal(StoredRowsNote::holds);
    reveal(numbered);
    assert(of.k.fits()) by {
        reveal(RowPool::fits);
    }
    assert(e.found((p, k), f, of));
    assert(RowPool { block: 1, ..of.k } == what.pool_in(f));
    assert(RowArrays { pool: of.pool, slots: (f.m)(e.note.value), new: of.new } == what.arrays(f));
    lemma_left_by_blocks(e, (p, k), (f, of), (f.m)(what.value));
}

// ---------------------------------------------------------------- The tables
/// The values are the tables that they are made of.
proof fn lemma_call_of_tables(e: EntryStore, (m, args): (Mem, Args))
    requires
        rows_stand(e.said.0, m, args) && lengths_stand(e.said.0, m, args) && pages_stand(
            e.said.0,
            m,
            args,
        ),
        0 <= e.said.0.on(args) <= e.said.0.requests,
    ensures
        call_has(e.said.0, e.call((m, args)), m, args),
{
    let (t, x) = (e.said.0, e.call((m, args)));
    assert forall|q: int| 0 <= q <= t.requests implies #[trigger] x.start(q) == t.first(
        m,
        args,
        q,
    )->0 by {
        lemma_rise(t, m, args, q, q);
        lemma_flat_two((t.requests + 1) as u64, 1, q, 0);
    }
    assert forall|q: int| 0 <= q < t.requests implies #[trigger] x.len(q) == t.len(
        m,
        args,
        q,
    )->0 by {
        reveal(lengths_stand);
        lemma_flat_two(t.requests, 1, q, 0);
        assert(t.len(m, args, q) is Some);
    }
    assert forall|q: int, n: int|
        0 <= q < t.requests && 0 <= n < t.listed implies #[trigger] x.listed(q, n) == t.listing(
        m,
        args,
        q * t.listed + n,
    )->0 by {
        super::attended::tables::lemma_entry_below(t, q, n);
        reveal(pages_stand);
        lemma_flat_two(t.requests, t.listed, q, n);
        assert(t.listing(m, args, q * t.listed + n) is Some);
    }
    reveal(call_has);
}

/// What the facts say of the step's tables holds of the values made of them.
pub(crate) proof fn lemma_step_tables(
    e: EntryStore,
    (p, k): (Program, KernelContract),
    (f, of): (ModuleValues, EntryPool),
    (m, args): (Mem, Args),
)
    requires
        e.found((p, k), f, of) && ints_hold(k.events[0].int_pre, m, args),
    ensures
        call_has(e.said.0, e.call((m, args)), m, args),
        e.call((m, args)).tables_right(e.said.0.live(args)),
        0 <= e.said.0.live(args) <= e.sizes.0,
{
    let ((t, c, l), (rows, pages, _), x) = (e.said, e.sizes, e.call((m, args)));
    lemma_list_names_once(k, (t, c, l), (e.words, rows, pages), (m, args));
    assert(rows_stand(t, m, args) && lengths_stand(t, m, args) && pages_stand(t, m, args));
    lemma_row_ends(t, m, args);
    lemma_rise(t, m, args, 0, t.requests as int);
    assert(TablesSeen::number(t.pages, args) <= pages) by {
        reveal(super::pool::numbers_fit);
    }
    lemma_call_of_tables(e, (m, args));
    lemma_call_rows(t, x, m, args);
    lemma_call_lengths(t, x, m, args);
    lemma_call_pages(t, x, m, args);
    assert(x.tables_known()) by {
        reveal(PagedCall::tables_known);
    }
    reveal(PagedCall::tables_right);
}

// ---------------------------------------------------------------- The list
/// A run of the unit's own, in the words of the store's finder.
pub(crate) open spec fn run_of(
    (p, rd, k): (Program, ByteReading, KernelContract),
    run: (Args, Mem, bool, RunsOwn),
) -> RunStart {
    world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)
}

/// On chip `d` the listed slots are those of the named rows, as a store asks them.
proof fn lemma_listed_on(
    e: EntryStore,
    (p, rd, k): (Program, ByteReading, KernelContract),
    (f, of): (ModuleValues, EntryPool),
    run: (Args, Mem, bool, RunsOwn),
    d: int,
)
    requires
        e.found((p, k), f, of) && launched(p, k, run.0, run.1) && 0 <= d < p.chips,
    ensures
        ({
            let w = run_of((p, rd, k), run);
            let (a, b, listed) = ((f.m)(e.note.slots)(w), (f.m)(e.note.which)(w), e.listed(f)(w));
            &&& listed.ty == e.note.ty(f) && listed.ty.shape == seq![e.made] && in_their_type(
                listed,
                d,
            )
            &&& has_named_slots(listed, (a, b), d) && names_rows_once(b, d, e.sizes.0 as int)
            &&& slots_asked(listed, d, e.made as int, of.k.places * of.k.block)
        }),
{
    let ((t, c, l), (rows, pages, page), n) = (e.said, e.sizes, e.note);
    let w = run_of((p, rd, k), run);
    let both = ((f.m)(n.slots), (f.m)(n.which));
    lemma_tables_in_run(
        (p, k),
        (f, n),
        e.tables,
        (rows, e.made, e.chip),
        (t, c, l),
        (e.words, pages),
        (rd, run, d),
    );
    lemma_listed(both, n.ty(f), (w, d));
    let places = pages * e.words.positions;
    assert(places == of.k.places * of.k.block) by {
        vstd::arithmetic::mul::lemma_mul_is_associative(pages as int, page as int, n.block as int);
    }
    assert(some_live_asked(both.0(w), d, places)) by {
        reveal(slots_asked_everywhere);
    }
    reveal(some_live_asked);
    let live = choose|live: int| #[trigger] slots_asked(both.0(w), d, live, places);
    lemma_listed_asked((both.0(w), both.1(w), e.listed(f)(w)), (d, live), places);
}

/// What a store asks of the slots on a chip it asks of their integers there alone.
proof fn lemma_same_slots((x, y): (HloValue, HloValue), (c, live): (int, int), places: int)
    requires
        x.ty == y.ty && slots_asked(x, c, live, places) && 0 <= live <= x.ty.shape[0],
        forall|r: int| 0 <= r < x.ty.shape[0] ==> #[trigger] index_at(y, c, r) == index_at(x, c, r),
    ensures
        slots_asked(y, c, live, places),
{
    reveal(slots_asked);
    assert(slots_known(y, c)) by {
        reveal(slots_known);
    }
    assert(slots_in_pool(y, c, live, places)) by {
        reveal(slots_in_pool);
        assert forall|r: int| 0 <= r < live && 0 <= #[trigger] slot_of(y, c, r) implies slot_of(
            y,
            c,
            r,
        ) < places by {
            assert(index_at(y, c, r) == index_at(x, c, r));
            assert(0 <= slot_of(x, c, r));
        }
    }
    assert(slots_apart(y, c, live)) by {
        reveal(slots_apart);
        assert forall|r: int, q: int|
            0 <= r < q < live && 0 <= #[trigger] slot_of(y, c, r) implies slot_of(y, c, r)
            != #[trigger] slot_of(y, c, q) by {
            assert(index_at(y, c, r) == index_at(x, c, r) && index_at(y, c, q) == index_at(
                x,
                c,
                q,
            ));
            assert(slot_of(x, c, r) != slot_of(x, c, q));
        }
    }
    assert(none_past(y, c, live)) by {
        reveal(none_past);
        assert forall|r: int| live <= r < y.ty.shape[0] implies #[trigger] slot_of(y, c, r) < 0 by {
            assert(index_at(y, c, r) == index_at(x, c, r));
            assert(slot_of(x, c, r) < 0);
        }
    }
}

/// In such a run the slots are the listed ones on every chip of it, and asked as a store asks them.
proof fn lemma_slots_listed(
    e: EntryStore,
    (p, rd, k): (Program, ByteReading, KernelContract),
    (f, of): (ModuleValues, EntryPool),
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        e.found((p, k), f, of) && launched(p, k, run.0, run.1),
    ensures
        ({
            let w = run_of((p, rd, k), run);
            let slots = e.slots_listed(f)(w);
            &&& w.chips == p.chips && slots.ty.shape == seq![e.made]
            &&& forall|r: int| #[trigger]
                index_at(slots, e.chip, r) == index_at(e.listed(f)(w), e.chip, r)
            &&& of.k.asked(slots, w.chips, (e.chip, e.made as int))
        }),
{
    let w = run_of((p, rd, k), run);
    let (slots, listed, places) = (e.slots_listed(f)(w), e.listed(f)(w), of.k.places * of.k.block);
    assert(w.chips == p.chips) by {
        reveal(world);
    }
    assert forall|d: int| 0 <= d < p.chips implies #[trigger] slots_asked(
        slots,
        d,
        e.made as int,
        places,
    ) by {
        lemma_listed_on(e, (p, rd, k), (f, of), run, d);
        lemma_same_slots((listed, slots), (d, e.made as int), places);
    }
    assert(slots_asked_everywhere(slots, w.chips, places)) by {
        reveal(slots_asked_everywhere);
        assert forall|d: int| 0 <= d < w.chips implies #[trigger] some_live_asked(
            slots,
            d,
            places,
        ) by {
            reveal(some_live_asked);
            assert(slots_asked(slots, d, e.made as int, places));
        }
    }
    lemma_listed_on(e, (p, rd, k), (f, of), run, e.chip);
    assert(slots_asked(slots, e.chip, e.made as int, places));
}

/// **Each made row goes by the slot of the row that the list names for it**, a live one.
proof fn lemma_goes_by_which(
    e: EntryStore,
    (p, rd, k): (Program, ByteReading, KernelContract),
    (f, of): (ModuleValues, EntryPool),
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        e.found((p, k), f, of) && launched(p, k, run.0, run.1),
        ints_hold(k.events[0].int_pre, run.1, run.0),
    ensures
        e.behind(f, of, (run.1, run.0)).goes_by_which(run_of((p, rd, k), run)),
{
    let ((t, c, l), (rows, pages, _)) = (e.said, e.sizes);
    let (w, u, at) = (run_of((p, rd, k), run), e.behind(f, of, (run.1, run.0)), (run.1, run.0));
    let (slots, which) = ((f.m)(e.note.slots)(w), (f.m)(e.note.which)(w));
    lemma_slots_listed(e, (p, rd, k), (f, of), run);
    lemma_listed_on(e, (p, rd, k), (f, of), run, e.chip);
    lemma_list_names_once(k, (t, c, l), (e.words, rows, pages), at);
    lemma_tables_in_run(
        (p, k),
        (f, e.note),
        e.tables,
        (rows, e.made, e.chip),
        (t, c, l),
        (e.words, pages),
        (rd, run, e.chip),
    );
    assert forall|q: int| 0 <= q < u.made implies {
        let n = #[trigger] index_at((u.which)(w), e.chip, q);
        &&& n is Int
        &&& if n->Int_0 >= 0 {
            n->Int_0 < u.steps.live && slot_of((u.a.slots)(w), e.chip, q) == u.steps.slot(
                w,
                n->Int_0,
            )
        } else {
            slot_of((u.a.slots)(w), e.chip, q) < 0
        }
    } by {
        reveal(names_rows_once);
        reveal(has_named_slots);
        reveal(closing_listed);
        assert(index_at(which, e.chip, q) is Int);
        assert(word(l.which.array(), run.1, run.0, q) is Some);
        assert(word(l.which.array(), run.1, run.0, q)->0 == named_row(which, e.chip, q));
    }
    reveal(EntriesAfterStore::goes_by_which);
}

/// **The list names every row that closes a block.**
proof fn lemma_names_the_closing(
    e: EntryStore,
    (p, rd, k): (Program, ByteReading, KernelContract),
    (f, of): (ModuleValues, EntryPool),
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        e.found((p, k), f, of) && launched(p, k, run.0, run.1),
        ints_hold(k.events[0].int_pre, run.1, run.0),
    ensures
        e.behind(f, of, (run.1, run.0)).names_the_closing(run_of((p, rd, k), run)),
{
    let ((t, c, l), (rows, pages, page)) = (e.said, e.sizes);
    let (m, args) = (run.1, run.0);
    let (w, u) = (run_of((p, rd, k), run), e.behind(f, of, (m, args)));
    lemma_list_names_once(k, (t, c, l), (e.words, rows, pages), (m, args));
    lemma_tables_in_run(
        (p, k),
        (f, e.note),
        e.tables,
        (rows, e.made, e.chip),
        (t, c, l),
        (e.words, pages),
        (rd, run, e.chip),
    );
    assert forall|x: int|
        0 <= x < u.steps.live && closed_place(#[trigger] u.steps.slot(w, x), u.k.block)
            >= 0 implies exists|q: int| #[trigger] u.is_made_for(w, (q, x)) by {
        lemma_ends_listed((t, c, l), page as int, (m, args), x);
        assert(index_at((f.m)(e.note.slots)(w), e.chip, x) is Int);
        assert(u.steps.slot(w, x) == t.slot(m, args, x)->0);
        let q = word(l.nth.array(), m, args, x)->0;
        assert(word(l.which.array(), m, args, q) == Some(x));
        assert(index_at((f.m)(e.note.which)(w), e.chip, q) == HloNum::Int(x));
        assert(u.is_made_for(w, (q, x)));
    }
    reveal(EntriesAfterStore::names_the_closing);
}

/// **The store is the step's**, in every launch of the unit: all that a read behind it rests on.
pub(crate) proof fn lemma_stores_the_step(
    e: EntryStore,
    (p, rd, k): (Program, ByteReading, KernelContract),
    (f, of): (ModuleValues, EntryPool),
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        e.found((p, k), f, of) && launched(p, k, run.0, run.1),
        ints_hold(k.events[0].int_pre, run.1, run.0),
    ensures
        e.behind(f, of, (run.1, run.0)).stores_the_step(run_of((p, rd, k), run)),
{
    let ((t, c, l), (rows, pages, page), (m, args)) = (e.said, e.sizes, (run.1, run.0));
    let (w, u) = (run_of((p, rd, k), run), e.behind(f, of, (m, args)));
    let y = u.steps;
    lemma_list_names_once(k, (t, c, l), (e.words, rows, pages), (m, args));
    lemma_step_tables(e, (p, k), (f, of), (m, args));
    lemma_tables_in_run(
        (p, k),
        (f, e.note),
        e.tables,
        (rows, e.made, e.chip),
        (t, c, l),
        (e.words, pages),
        (rd, run, e.chip),
    );
    assert(0 < t.page) by {
        vstd::arithmetic::mul::lemma_mul_strictly_positive(page as int, e.note.block as int);
    }
    assert(slots_are(t, y, w, m, args)) by {
        assert forall|x: int| 0 <= x < t.live(args) implies #[trigger] y.slot(w, x) == t.slot(
            m,
            args,
            x,
        )->0 && t.slot(m, args, x) is Some by {
            assert(index_at((f.m)(e.note.slots)(w), e.chip, x) is Int);
            lemma_ends_listed((t, c, l), page as int, (m, args), x);
        }
        reveal(slots_are);
    }
    lemma_own_placed(t, y, w, m, args);
    lemma_old_kept(t, y, w, m, args);
    assert(y.one_step(w)) by {
        reveal(ReadAfterStore::one_step);
    }
    lemma_slots_listed(e, (p, rd, k), (f, of), run);
    lemma_listed_on(e, (p, rd, k), (f, of), run, e.chip);
    lemma_goes_by_which(e, (p, rd, k), (f, of), run);
    lemma_names_the_closing(e, (p, rd, k), (f, of), run);
    assert(u.k.asked((u.a.slots)(w), w.chips, (y.call.chip, e.made as int)));
    assert(u.k.fits() && 0 < u.page && y.call.z.page == u.page * u.k.block);
    assert(u.k.places == y.call.z.pages * u.page && y.live <= y.rows);
    assert(y.call.tables_right(y.live));
    assert((u.a.slots)(w).ty.shape == seq![u.made]);
    reveal(EntriesAfterStore::stores_the_step);
}

// ---------------------------------------------------------------- What it left
/// **What a store by the places left is what this store leaves**, in every run: where no slots are
/// asked as a store asks them, nothing is said.
pub(crate) proof fn lemma_left_by_blocks(
    e: EntryStore,
    (p, k): (Program, KernelContract),
    (f, of): (ModuleValues, EntryPool),
    out: HloMeaning,
)
    requires
        e.found((p, k), f, of),
        stores_rows(
            RowPool { block: 1, ..of.k },
            e.made,
            RowArrays { pool: of.pool, slots: (f.m)(e.note.value), new: of.new },
            out,
        ),
    ensures
        stores_rows(
            of.k,
            e.made,
            RowArrays { pool: of.pool, slots: e.slots_listed(f), new: of.new },
            out,
        ),
{
    let ty = e.note.ty(f);
    let (slots, ends) = (e.slots_listed(f), (f.m)(e.note.value));
    assert(ty.shape == seq![e.made]);
    assert forall|w: RunStart| (#[trigger] slots(w)).ty == ty by {
        reveal(select);
    }
    assert forall|w: RunStart, c: int, live: int| #[trigger]
        of.k.asked(slots(w), w.chips, (c, live)) implies says_places(of.k, slots(w), ends(w), c)
        && says_places_everywhere(of.k, slots(w), ends(w), w.chips) by {
        let places = of.k.places * of.k.block;
        lemma_places_there(e, f, of.k, (w, c, live));
        assert forall|d: int| 0 <= d < w.chips implies #[trigger] says_places(
            of.k,
            slots(w),
            ends(w),
            d,
        ) by {
            assert(some_live_asked(slots(w), d, places)) by {
                reveal(slots_asked_everywhere);
            }
            reveal(some_live_asked);
            let n = choose|n: int| #[trigger] slots_asked(slots(w), d, n, places);
            lemma_places_there(e, f, of.k, (w, d, n));
        }
        reveal(says_places_everywhere);
    }
    lemma_stores_ended(of.k, e.made, (RowArrays { pool: of.pool, slots, new: of.new }, ends), out);
}

/// Where the slots are asked on a chip they are the listed ones there, and the places are theirs.
proof fn lemma_places_there(
    e: EntryStore,
    f: ModuleValues,
    k: RowPool,
    (w, c, live): (RunStart, int, int),
)
    requires
        e.note.holds(f) && e.note.ty(f).shape == seq![e.made] && 0 < e.made && k.block
            == e.note.block,
        slots_asked(e.slots_listed(f)(w), c, live, k.places * k.block),
    ensures
        says_places(k, e.slots_listed(f)(w), (f.m)(e.note.value)(w), c),
{
    let (ty, block, listed) = (e.note.ty(f), e.note.block as i64, e.listed(f));
    let (slots, ends) = (e.slots_listed(f)(w), (f.m)(e.note.value));
    assert(ends == ended_by(listed, ty, block) && (ty.element is I32 || ty.element is I64) && 0
        < block <= range(ty.element).1 && block as int == k.block) by {
        reveal(EndedPlacesNote::holds);
    }
    assert(listed(w).ty == ty) by {
        reveal(select);
    }
    assert(index_at(slots, c, 0) is Int) by {
        reveal(slots_asked);
        reveal(slots_known);
    }
    assert(in_their_type(listed(w), c));
    lemma_ended_says_places(k, (listed, ty), (w, c));
    assert forall|r: int| #[trigger] index_at(slots, c, r) == index_at(listed(w), c, r) by {}
    reveal(says_places);
}

} // verus!
