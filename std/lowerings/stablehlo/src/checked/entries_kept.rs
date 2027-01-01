//! **The store of the entries that a step makes, as a finished module has it** (`find_entries`):
//! the rows that are stored are those of the host's list, and each goes to the block that its slot
//! ends ([`super::ended_places`]). What it gives is `goes_by_list`, by which an output of entries
//! is held against the store ([`super::outputs::entry_runs`]).
//!
//! The module says which list and which slots. That the list has every row that ends a block, and
//! none twice, the contract says by counts ([`super::closing`], [`super::closed`]), and that a
//! count and a slot say the same follows from where the contract places a request's rows. The
//! tables that only these facts name are taken from the facts themselves, as hints (`hinted`): each
//! is then held against every fact that is needed, and a wrong one is refused there.
use super::asked::{Asked, No};
use super::attended::step::{check_step, TablesSeen};
#[cfg(verus_keep_ghost)]
use super::attended::{
    said::word,
    step::{lemma_position, lengths_stand, pages_stand, rows_stand, step_fits},
};
use super::bytes::named::Lies;
use super::closed::{asks_closed_rows, ClosedSeen};
#[cfg(verus_keep_ghost)]
use super::closed::{closed_are, is_row_of, seen_at};
use super::closing::{asks_closing, ClosingSeen};
#[cfg(verus_keep_ghost)]
use super::closing::{closes, closing_listed, lemma_closes_by_slot, stands_at};
use super::ended_places::EndedPlacesNote;
use super::ending_view::EndsSeen;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
use super::origin::Steps;
#[cfg(verus_keep_ghost)]
use super::outputs::entry_runs::{
    ends_at, entry_is_ended, goes_by_list, item_is_listed, stands_in_list, stores_ended_alone,
};
use super::outputs::Left;
use super::pool::{
    check_numbers,
    facts::{asks_all, SlotWords},
    find_table, find_whole_table,
    flat::is_param,
    TableSeen,
};
#[cfg(verus_keep_ghost)]
use super::pool::{
    first_of, flat::param_sum, is_table, is_whole_table, lemma_items, lemma_store_said, numbers_fit,
};
use super::rows_found::RowsSeen;
#[cfg(verus_keep_ghost)]
use super::rows_found::{table_alone, SlotsSeen};
use super::stored_rows::StoredRowsNote;
use crate::builder::same_element;
use crate::compose::formats::bytes;
use crate::ir::{Element, Module, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, wire::*, RunStart, RunsOwn};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    listed_places::*, module::input, paged_port::word_of, row_store::*, row_store_calls::numbered,
    row_store_ends::in_their_type, rows_left::*, rows_table::*, states_read::is_kept_table,
    store::*, stored::*,
};
use coral_plan_schema::data::{AssertWire, LinearWire, VarWire, ViewWire, WordKindWire, WordWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

// ---------------------------------------------------------------- What is found
/// The list of a store of entries, and where the slots of its rows lie.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct ListSeen {
    /// The list, as a value of the module.
    pub which: HloMeaning,
    /// The program's argument with the slots, and its number among the inputs.
    pub table: (int, int),
    /// The words that it has.
    pub words: u64,
}

/// The two tables of the program, by the module's values.
pub(crate) open spec fn has_both_tables(
    (p, k): (Program, KernelContract),
    f: ModuleValues,
    n: EndedPlacesNote,
    (slots, which): (TableSeen, TableSeen),
    (rows, many, chip): (u64, u64, int),
) -> bool {
    &&& is_table(p, launch_of(k), f, slots, n.slots, rows, chip)
    &&& is_whole_table(p, launch_of(k), which, many, chip) && which.words == many
    &&& which.at.element is I32 && (f.m)(n.which) == input(
        which.value.0 as int,
        Ty { element: Element::I32, shape: seq![many] },
    )
    &&& n.holds(f) && f.ty(n.slots).shape == seq![rows] && f.ty(n.which).shape == seq![many]
    &&& f.ty(n.slots).element == slots.at.element && 0 < rows <= i32::MAX
}

/// All that the contract says of the launch, for blocks of `c.block` positions.
pub(crate) open spec fn says_all(
    k: KernelContract,
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    (s, rows, pages): (SlotWords, u64, u64),
) -> bool {
    let facts = k.events[0].int_pre;
    &&& super::pool::facts::in_live_pages(s, facts) && super::pool::facts::all_apart(s, facts)
    &&& super::pool::facts::past_negative(s, facts, rows as int)
    &&& numbers_fit(facts, s, rows as int, pages as int)
    &&& numbers_fit(facts, SlotWords { pages: t.served, ..s }, rows as int, t.requests as int)
    &&& k.items.words.len() == 0 && k.items.linear == param_sum(s.rows)
    &&& t.slots == s.table && t.rows == s.rows && t.pages == s.pages && t.page == s.positions
    &&& forall|m: Mem, args: Args| #[trigger]
        ints_hold(facts, m, args) && t.has_numbers(args) && t.on(args) <= t.requests ==> step_fits(
            t,
            m,
            args,
        ) && closed_are(t, c, m, args) && closing_listed((t, c, l), m, args)
}

// ---------------------------------------------------------------- One launch: the contract
/// A live row is one of a live request.
proof fn lemma_has_request(t: TablesSeen, (m, args): (Mem, Args), x: int, n: int) -> (r: int)
    requires
        rows_stand(t, m, args) && 0 <= x < t.live(args) && 0 < n <= t.on(args) <= t.requests,
        t.first(m, args, n) matches Some(to) && x < to,
    ensures
        is_row_of(t, m, args, (x, r)),
    decreases n,
{
    reveal(rows_stand);
    assert(t.first(m, args, n - 1) is Some);
    if t.first(m, args, n - 1)->0 <= x {
        assert(t.first(m, args, n - 1 + 1) is Some);
        n - 1
    } else {
        assert(n - 1 > 0);
        lemma_has_request(t, (m, args), x, n - 1)
    }
}

/// A row's position lies in its request's list of pages, and its page there is one of the pool.
pub(crate) proof fn lemma_position_listed(t: TablesSeen, (m, args): (Mem, Args), (x, r): (int, int))
    requires
        step_fits(t, m, args) && is_row_of(t, m, args, (x, r)) && t.on(args) <= t.requests,
        0 < t.page,
    ensures
        ({
            let j = seen_at(t, m, args, (x, r)) - 1;
            &&& 0 <= j < t.listed * t.page
            &&& 0 <= t.listing(m, args, r * t.listed + j / t.page as int)->0
        }),
{
    let j = seen_at(t, m, args, (x, r)) - 1;
    assert(t.len(m, args, r) is Some && t.len(m, args, r)->0 <= t.listed * t.page && 0 <= t.had(
        m,
        args,
        r,
    )) by {
        reveal(lengths_stand);
    }
    lemma_position(t, j);
    let on = j / t.page as int;
    lemma_mul_nonnegative(r, t.listed as int);
    lemma_mul_is_distributive_add_other_way(t.listed as int, r, 1);
    lemma_mul_basics(t.listed as int);
    lemma_mul_inequality(r + 1, t.requests as int, t.listed as int);
    assert(0 <= r * t.listed + on < t.requests * t.listed);
    reveal(pages_stand);
    assert(t.listing(m, args, r * t.listed + on) is Some);
}

/// The slot of a row whose request is known ends a block just where the contract's count says so.
proof fn lemma_slot_ends(
    (t, c): (TablesSeen, ClosedSeen),
    whole: int,
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        step_fits(t, m, args) && closed_are(t, c, m, args) && is_row_of(t, m, args, (x, r)),
        t.on(args) <= t.requests && 0 < c.block && 0 < whole && t.page == whole * c.block,
    ensures
        t.slot(m, args, x) is Some,
        closes((t, c), m, args, (x, r)) == (closed_place(t.slot(m, args, x)->0, c.block as int)
            >= 0),
{
    vstd::arithmetic::mul::lemma_mul_strictly_positive(whole, c.block as int);
    lemma_position_listed(t, (m, args), (x, r));
    lemma_closes_by_slot((t, c), whole, (m, args), (x, r));
}

/// Each live row is of a live request.
proof fn lemma_row_request(t: TablesSeen, (m, args): (Mem, Args), x: int) -> (r: int)
    requires
        rows_stand(t, m, args) && 0 <= t.on(args) <= t.requests && 0 <= x < t.live(args),
    ensures
        is_row_of(t, m, args, (x, r)),
{
    assert(t.first(m, args, t.on(args)) == Some(t.live(args)) && t.first(m, args, 0) == Some(0int)
        && t.on(args) >= 1) by {
        reveal(rows_stand);
    }
    lemma_has_request(t, (m, args), x, t.on(args))
}

/// A row that closes a block stands in the list.
proof fn lemma_stands_listed(
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        closing_listed((t, c, l), m, args) && closes((t, c), m, args, (x, r)),
    ensures
        stands_at(l, m, args, (x, word(l.nth.array(), m, args, x)->0)),
{
    reveal(closing_listed);
}

/// **A live row whose slot ends a block stands in the list.**
pub(crate) proof fn lemma_ends_listed(
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    whole: int,
    (m, args): (Mem, Args),
    x: int,
)
    requires
        step_fits(t, m, args) && closed_are(t, c, m, args) && closing_listed((t, c, l), m, args),
        0 <= t.on(args) <= t.requests && 0 <= x < t.live(args),
        0 < c.block && 0 < whole && t.page == whole * c.block,
    ensures
        t.slot(m, args, x) is Some,
        closed_place(t.slot(m, args, x)->0, c.block as int) >= 0 ==> stands_at(
            l,
            m,
            args,
            (x, word(l.nth.array(), m, args, x)->0),
        ),
{
    let r = lemma_row_request(t, (m, args), x);
    lemma_slot_ends((t, c), whole, (m, args), (x, r));
    if closed_place(t.slot(m, args, x)->0, c.block as int) >= 0 {
        lemma_stands_listed((t, c, l), (m, args), (x, r));
    }
}

/// A word of memory is a number of its type.
proof fn lemma_word_fits(m: Mem, a: Addr, e: Element, n: int)
    requires
        integer_in(m, a, e, n) is Int,
    ensures
        range(e).0 <= integer_in(m, a, e, n)->Int_0 <= range(e).1,
{
    let b = element_bytes(m, a, e, n)->0;
    lemma_patterns(e, b);
}

// ---------------------------------------------------------------- One launch: the program
/// What the two tables are on chip `d` of a run.
pub(crate) proof fn lemma_tables_in_run(
    (p, k): (Program, KernelContract),
    (f, n): (ModuleValues, EndedPlacesNote),
    (slots, which): (TableSeen, TableSeen),
    (rows, many, chip): (u64, u64, int),
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    (s, pages): (SlotWords, u64),
    (rd, run, d): (ByteReading, (Args, Mem, bool, RunsOwn), int),
)
    requires
        has_both_tables((p, k), f, n, (slots, which), (rows, many, chip)),
        says_all(k, (t, c, l), (s, rows, pages)),
        s.table == slots.at && l.which == which.at && l.many == many,
        0 < pages * s.positions <= i32::MAX && launched(p, k, run.0, run.1) && 0 <= d < p.chips,
    ensures
        ({
            let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
            let (a, b) = ((f.m)(n.slots)(w), (f.m)(n.which)(w));
            &&& can_list((a, b), n.ty(f), d)
            &&& a.ty.shape == seq![rows] && b.ty.shape == seq![many]
            &&& forall|i: int|
                0 <= i < rows ==> #[trigger] index_at(a, d, i) == integer_in(
                    run.1,
                    slots.at.array().begins(run.0),
                    slots.at.element,
                    i,
                ) && index_at(a, d, i) is Int
            &&& forall|q: int|
                #![trigger index_at(b, d, q)]
                0 <= q < many ==> index_at(b, d, q) == integer_in(
                    run.1,
                    which.at.array().begins(run.0),
                    which.at.element,
                    q,
                )
            &&& slots_asked_everywhere(a, p.chips, pages * s.positions)
        }),
{
    let (args, m) = (run.0, run.1);
    let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
    let (a, b) = ((f.m)(n.slots)(w), (f.m)(n.which)(w));
    let of_slots = table_alone(SlotsSeen { words: s, table: slots }, (rows, pages), chip);
    let of_list = table_alone(SlotsSeen { words: s, table: which }, (many, pages), chip);
    reveal(is_table);
    reveal(StoredRows::typed);
    reveal(is_pool);
    reveal(table_lies);
    assert(table_lies(p, k, of_slots) && table_lies(p, k, of_list));
    lemma_store_said(k, s, of_slots.at);
    lemma_table_asked_everywhere(p, rd, k, of_slots, run);
    assert(of_slots.at.places() == pages * s.positions);
    assert forall|i: int| 0 <= i < rows implies #[trigger] index_at(a, d, i) == integer_in(
        m,
        slots.at.array().begins(args),
        slots.at.element,
        i,
    ) && index_at(a, d, i) is Int && range(slots.at.element).0 <= slot_of(a, d, i) < range(
        slots.at.element,
    ).1 by {
        lemma_slots_on(p, rd, k, of_slots, run, (d, i));
        lemma_word_fits(m, slots.at.array().begins(args), slots.at.element, i);
        lemma_slot_below(a, (d, p.chips), pages * s.positions, i);
    }
    assert forall|q: int| #![trigger index_at(b, d, q)] 0 <= q < many implies index_at(b, d, q)
        == integer_in(m, which.at.array().begins(args), which.at.element, q) && index_at(
        b,
        d,
        q,
    ) is Int by {
        lemma_slots_on(p, rd, k, of_list, run, (d, q));
    }
    assert(a.ty == (Ty { element: slots.at.element, shape: seq![rows] })) by {
        lemma_slots_on(p, rd, k, of_slots, run, (d, 0));
    }
    assert(b.ty == (Ty { element: Element::I32, shape: seq![many] })) by {
        reveal(world);
    }
    assert(in_their_type(a, d)) by {
        reveal(in_their_type);
    }
    assert(names_rows_once(b, d, rows as int)) by {
        lemma_list_names_once(k, (t, c, l), (s, rows, pages), (m, args));
        reveal(closing_listed);
        reveal(names_rows_once);
        assert(args.base.contains_key(which.at.array().buffer)) by {
            lemma_table_has_buffer((p, k), which, many, chip, (args, m));
        }
        assert forall|q: int| 0 <= q < many implies (#[trigger] index_at(b, d, q)) is Int
            && named_row(b, d, q) < rows && word(l.which.array(), m, args, q) == Some(
            named_row(b, d, q),
        ) by {
            assert(word(l.which.array(), m, args, q) is Some);
        }
        assert forall|q: int, z: int|
            0 <= q < many && 0 <= z < many && q != z && named_row(b, d, q)
                >= 0 implies #[trigger] named_row(b, d, q) != #[trigger] named_row(b, d, z) by {
            assert(index_at(b, d, q) is Int && index_at(b, d, z) is Int);
            let (x, y) = if q < z {
                (q, z)
            } else {
                (z, q)
            };
            if named_row(b, d, q) == named_row(b, d, z) {
                assert(word(l.which.array(), m, args, x) != word(l.which.array(), m, args, y));
            }
        }
    }
}

/// The launch has the buffer of a table that the program takes.
proof fn lemma_table_has_buffer(
    (p, k): (Program, KernelContract),
    t: TableSeen,
    rows: u64,
    chip: int,
    (args, m): (Args, Mem),
)
    requires
        is_whole_table(p, launch_of(k), t, rows, chip) && launched(p, k, args, m),
    ensures
        args.base.contains_key(t.at.array().buffer),
{
    reveal(is_argument);
    assert(taken_at(p, launch_of(k), args, m, t.take as int) is Some) by {
        reveal(placed);
    }
    crate::proofs::array_places::lemma_points_to(
        launch_of(k),
        p.takes[t.take as int].slot,
        t.at.array(),
        args,
        m,
    );
}

/// The facts of the list in one launch, and that no row past the store's is live.
pub(crate) proof fn lemma_list_names_once(
    k: KernelContract,
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    (s, rows, pages): (SlotWords, u64, u64),
    (m, args): (Mem, Args),
)
    requires
        says_all(k, (t, c, l), (s, rows, pages)) && ints_hold(k.events[0].int_pre, m, args),
    ensures
        t.has_numbers(args) && t.live(args) <= rows && 0 <= t.on(args) <= t.requests,
        step_fits(t, m, args) && closed_are(t, c, m, args) && closing_listed((t, c, l), m, args),
        item_count(m, args, k) == t.live(args),
{
    reveal(numbers_fit);
    lemma_items(k, s, m, args);
}

/// A slot that a store asks for is below the pool's positions.
proof fn lemma_slot_below(a: HloValue, (d, chips): (int, nat), places: int, i: int)
    requires
        slots_asked_everywhere(a, chips, places) && 0 <= d < chips && 0 < places <= i32::MAX,
        0 <= i < a.ty.shape[0] && (a.ty.element is I32 || a.ty.element is I64),
    ensures
        slot_of(a, d, i) < range(a.ty.element).1,
{
    assert(some_live_asked(a, d, places)) by {
        reveal(slots_asked_everywhere);
    }
    reveal(some_live_asked);
    let live = choose|live: int| #[trigger] slots_asked(a, d, live, places);
    lemma_all_slots(a, d, live, places);
    reveal(slots_right);
    assert(index_at(a, d, i) is Int);
}

/// One entry in one run.
proof fn lemma_entry_ended(
    (p, k): (Program, KernelContract),
    (f, n, s): (ModuleValues, EndedPlacesNote, RowsLeft),
    (slots, which): (TableSeen, TableSeen),
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    (words, e): (SlotWords, EndsSeen),
    (rows, pages): (u64, u64),
    (rd, run, q): (ByteReading, (Args, Mem, bool, RunsOwn), int),
)
    requires
        has_both_tables((p, k), f, n, (slots, which), (rows, s.rows, s.chip)),
        says_all(k, (t, c, l), (words, rows, pages)) && 0 <= s.chip < p.chips,
        words.table == slots.at && l.which == which.at && l.many == s.rows,
        s.a.slots == (f.m)(n.value),
        e == (EndsSeen {
            slots: slots.at,
            rows: words.rows,
            pages: words.pages,
            page: e.page,
            block: n.block,
        }),
        words.positions == e.page * n.block && e.page > 0,
        0 < pages * words.positions <= i32::MAX,
        launched(p, k, run.0, run.1) && 0 <= q < s.rows,
    ensures
        ({
            let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
            let place = slot_of((s.a.slots)(w), s.chip, q);
            place >= 0 ==> exists|i: int| #[trigger] ends_at(e, (run.1, run.0), (i, place))
        }),
{
    let (ty, block, a) = (n.ty(f), n.block as i64, slots.at.array());
    let both = ((f.m)(n.slots), (f.m)(n.which));
    assert(0 < block <= range(ty.element).1 && (f.m)(n.value) == ended_places_by(both, ty, block)
        && ty.shape == seq![s.rows] && block as int == n.block) by {
        reveal(EndedPlacesNote::holds);
    }
    let (args, m) = (run.0, run.1);
    let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
    let place = slot_of((s.a.slots)(w), s.chip, q);
    lemma_tables_in_run(
        (p, k),
        (f, n),
        (slots, which),
        (rows, s.rows, s.chip),
        (t, c, l),
        (words, pages),
        (rd, run, s.chip),
    );
    lemma_list_names_once(k, (t, c, l), (words, rows, pages), (m, args));
    lemma_ended_place(both, (ty, block), (w, s.chip), q);
    let i = named_row(both.1(w), s.chip, q);
    if place >= 0 {
        assert(0 <= i < rows && index_at(both.1(w), s.chip, q) is Int) by {
            reveal(names_rows_once);
        }
        assert(word(l.which.array(), m, args, q) == Some(i) && i < t.live(args)) by {
            reveal(closing_listed);
            assert(word(l.which.array(), m, args, q) is Some);
        }
        assert(index_at(both.0(w), s.chip, i) is Int);
        assert(super::pool::facts::has_both(words, args)) by {
            reveal(numbers_fit);
        }
        let slot = word_of(a, m, args, i);
        let on = args.ints[ParamId(words.pages as nat)];
        assert(slot < words.positions * on && args.base.contains_key(a.buffer)) by {
            reveal(super::pool::facts::in_live_pages);
            assert(words.slot(m, args, i) is Int);
        }
        lemma_place_below(slot, block as int, e.page as int, on);
        assert(ends_at(e, (m, args), (i, place)));
    }
}

/// **Each entry that is stored is that of a live row which ends its block.**
proof fn lemma_stores_ended_alone(
    (p, k): (Program, KernelContract),
    (f, n, s): (ModuleValues, EndedPlacesNote, RowsLeft),
    (slots, which): (TableSeen, TableSeen),
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    (words, e): (SlotWords, EndsSeen),
    (rows, pages): (u64, u64),
)
    requires
        has_both_tables((p, k), f, n, (slots, which), (rows, s.rows, s.chip)),
        says_all(k, (t, c, l), (words, rows, pages)) && 0 <= s.chip < p.chips,
        words.table == slots.at && l.which == which.at && l.many == s.rows,
        s.a.slots == (f.m)(n.value),
        e == (EndsSeen {
            slots: slots.at,
            rows: words.rows,
            pages: words.pages,
            page: e.page,
            block: n.block,
        }),
        words.positions == e.page * n.block && e.page > 0,
        0 < pages * words.positions <= i32::MAX,
    ensures
        stores_ended_alone((p, k), s, e),
{
    assert forall|rd: ByteReading, run: (Args, Mem, bool, RunsOwn), q: int| #[trigger]
        entry_is_ended((p, k), (s, e), rd, run, q) by {
        reveal(entry_is_ended);
        if launched(p, k, run.0, run.1) && 0 <= q < s.rows {
            lemma_entry_ended(
                (p, k),
                (f, n, s),
                (slots, which),
                (t, c, l),
                (words, e),
                (rows, pages),
                (rd, run, q),
            );
        }
    }
    reveal(stores_ended_alone);
}

/// A slot below so many pages of blocks is in a block below as many pages.
proof fn lemma_place_below(slot: int, block: int, page: int, on: int)
    requires
        0 < block && 0 < page && 0 <= slot < (page * block) * on,
    ensures
        0 <= slot / block < page * on,
{
    vstd::arithmetic::mul::lemma_mul_is_commutative(page, block);
    lemma_mul_is_associative(block, page, on);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(slot, block, page * on);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(slot, block);
}

/// **One item in one run**: it stands in the list, if its slot ends a block.
proof fn lemma_item_listed(
    (p, k): (Program, KernelContract),
    (f, n, s): (ModuleValues, EndedPlacesNote, RowsLeft),
    (slots, which): (TableSeen, TableSeen),
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    (words, e): (SlotWords, EndsSeen),
    (rows, pages): (u64, u64),
    (rd, run, i): (ByteReading, (Args, Mem, bool, RunsOwn), int),
)
    requires
        has_both_tables((p, k), f, n, (slots, which), (rows, s.rows, s.chip)),
        says_all(k, (t, c, l), (words, rows, pages)) && 0 <= s.chip < p.chips,
        words.table == slots.at && l.which == which.at && l.many == s.rows,
        s.a.slots == (f.m)(n.value) && s.k.block == 1 && s.k.fits() && c.block == n.block,
        e.slots == slots.at && e.block == n.block && e.page > 0,
        words.positions == e.page * n.block && s.k.places == pages * e.page,
        0 < pages * words.positions <= i32::MAX,
        launched(p, k, run.0, run.1) && 0 <= i < item_count(run.1, run.0, k),
    ensures
        ({
            let (w, a) = (world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), slots.at.array());
            let place = closed_place(word_of(a, run.1, run.0, i), e.block as int);
            &&& i < slots.words && integer_in(run.1, a.begins(run.0), a.element, i) is Int
            &&& (s.a.slots)(w).ty.shape == seq![s.rows]
            &&& place >= 0 ==> exists|q: int|
                0 <= q < s.rows && #[trigger] stands_in_list(
                    ((f.m)(n.which)(w), (s.a.slots)(w)),
                    s.chip,
                    (q, i, place),
                )
        }),
{
    let (ty, block, a) = (n.ty(f), n.block as i64, slots.at.array());
    let both = ((f.m)(n.slots), (f.m)(n.which));
    assert(0 < block <= range(ty.element).1 && (f.m)(n.value) == ended_places_by(both, ty, block)
        && ty.shape == seq![s.rows] && f.ty(n.value) == ty && block as int == n.block) by {
        reveal(EndedPlacesNote::holds);
    }
    let (args, m) = (run.0, run.1);
    let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
    lemma_tables_in_run(
        (p, k),
        (f, n),
        (slots, which),
        (rows, s.rows, s.chip),
        (t, c, l),
        (words, pages),
        (rd, run, s.chip),
    );
    lemma_list_names_once(k, (t, c, l), (words, rows, pages), (m, args));
    assert(rows <= slots.words) by {
        reveal(is_table);
    }
    assert(index_at(both.0(w), s.chip, i) is Int);
    lemma_ended_type(both, (ty, block), w);
    lemma_ends_listed((t, c, l), e.page as int, (m, args), i);
    let place = closed_place(word_of(a, m, args, i), e.block as int);
    if place >= 0 {
        let q = word(l.nth.array(), m, args, i)->0;
        assert(stands_at(l, m, args, (i, q)));
        assert(index_at(both.1(w), s.chip, q) == HloNum::Int(i));
        lemma_ended_place(both, (ty, block), (w, s.chip), q);
        assert(stands_in_list((both.1(w), (s.a.slots)(w)), s.chip, (q, i, place)));
    }
}

/// **The store goes by the list**, in every launch.
proof fn lemma_goes_by_list(
    (p, k): (Program, KernelContract),
    (f, n, s): (ModuleValues, EndedPlacesNote, RowsLeft),
    (slots, which): (TableSeen, TableSeen),
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    (words, e): (SlotWords, EndsSeen),
    (rows, pages): (u64, u64),
)
    requires
        has_both_tables((p, k), f, n, (slots, which), (rows, s.rows, s.chip)),
        says_all(k, (t, c, l), (words, rows, pages)) && 0 <= s.chip < p.chips,
        words.table == slots.at && l.which == which.at && l.many == s.rows,
        s.a.slots == (f.m)(n.value) && s.k.block == 1 && s.k.fits() && c.block == n.block,
        e.slots == slots.at && e.block == n.block && e.page > 0,
        words.positions == e.page * n.block && s.k.places == pages * e.page,
        0 < pages * words.positions <= i32::MAX,
    ensures
        goes_by_list(
            (p, k),
            s,
            (e, (f.m)(n.which)),
            ((slots.take as int, slots.value.0 as int), slots.words),
        ),
{
    let (ty, block, a) = (n.ty(f), n.block as i64, slots.at.array());
    let both = ((f.m)(n.slots), (f.m)(n.which));
    assert(0 < block <= range(ty.element).1 && (f.m)(n.value) == ended_places_by(both, ty, block)
        && ty.shape == seq![s.rows] && f.ty(n.value) == ty && block as int == n.block) by {
        reveal(EndedPlacesNote::holds);
    }
    lemma_mul_is_associative(pages as int, e.page as int, block as int);
    lemma_mul_basics(s.k.places);
    assert(0 < s.k.places <= u64::MAX) by {
        reveal(RowPool::fits);
        lemma_mul_inequality(1, block as int, s.k.places);
        vstd::arithmetic::mul::lemma_mul_is_commutative(s.k.places, block as int);
    }
    assert forall|rd: ByteReading| #[trigger] slots_fit(p, rd, k, s) by {
        reveal(slots_fit);
        assert forall|run: (Args, Mem, bool, RunsOwn)| #[trigger]
            launched(p, k, run.0, run.1) implies exists|live: int| #[trigger]
            s.k.asked(
                (s.a.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
                p.chips,
                (s.chip, live),
            ) by {
            let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
            assert forall|d: int| 0 <= d < p.chips implies #[trigger] slots_asked(
                (s.a.slots)(w),
                d,
                s.rows as int,
                s.k.places * s.k.block,
            ) by {
                lemma_tables_in_run(
                    (p, k),
                    (f, n),
                    (slots, which),
                    (rows, s.rows, s.chip),
                    (t, c, l),
                    (words, pages),
                    (rd, run, d),
                );
                reveal(slots_asked_everywhere);
                reveal(some_live_asked);
                assert(some_live_asked(both.0(w), d, pages * words.positions));
                let live = choose|live: int| #[trigger]
                    slots_asked(both.0(w), d, live, pages * words.positions);
                lemma_ended_places_asked(both, (ty, block), (w, d, live), s.k.places);
            }
            assert(slots_asked_everywhere((s.a.slots)(w), p.chips, s.k.places * s.k.block)) by {
                reveal(slots_asked_everywhere);
                assert forall|d: int| 0 <= d < p.chips implies #[trigger] some_live_asked(
                    (s.a.slots)(w),
                    d,
                    s.k.places * s.k.block,
                ) by {
                    reveal(some_live_asked);
                    assert(slots_asked((s.a.slots)(w), d, s.rows as int, s.k.places * s.k.block));
                }
            }
            assert(s.k.asked((s.a.slots)(w), p.chips, (s.chip, s.rows as int)));
        }
    }
    assert(is_kept_table(p, k, (slots.take as int, slots.value.0 as int), (a, slots.words), s.chip))
        by {
        reveal(is_table);
        reveal(is_kept_table);
    }
    assert forall|rd: ByteReading, run: (Args, Mem, bool, RunsOwn), i: int| #[trigger]
        item_is_listed((p, k), (s, e, both.1, slots.words), rd, run, i) by {
        reveal(item_is_listed);
        if launched(p, k, run.0, run.1) && 0 <= i < item_count(run.1, run.0, k) {
            lemma_item_listed(
                (p, k),
                (f, n, s),
                (slots, which),
                (t, c, l),
                (words, e),
                (rows, pages),
                (rd, run, i),
            );
        }
    }
    reveal(goes_by_list);
}

// ---------------------------------------------------------------- Where the tables are
/// The array of which the word is the entry that coordinate `d` counts, and how often it is taken.
pub(crate) fn by_coordinate(w: &(i64, WordWire), d: u64) -> Option<Lies> {
    let element = match w.1.kind {
        WordKindWire::I32 => Element::I32,
        WordKindWire::I64 => Element::I64,
        _ => return None,
    };
    if w.1.index.terms.len() != 1 || w.1.index.constant < 0 {
        return None;
    }
    match &w.1.index.terms[0] {
        (1, VarWire::Dim(at)) if *at == d => {},
        _ => return None,
    }
    let first = w.1.index.constant.checked_mul(bytes(element) as i64)?;
    Some(Lies { buffer: w.1.buffer, first, element })
}

/// The two lie at one place.
fn same_place(a: &Lies, b: &Lies) -> bool {
    a.buffer.0 == b.buffer.0 && a.first == b.first
}

/// The bound is this number.
fn constant_of(l: &LinearWire) -> Option<u64> {
    if l.terms.is_empty() && l.stride_terms.is_empty() && l.constant > 0 {
        Some(l.constant as u64)
    } else {
        None
    }
}

/// What the facts say of the tables that no argument of the program is.
#[derive(Clone, Copy)]
struct Hints {
    /// The first row of each request.
    starts: Lies,
    /// The length of each.
    lens: Lies,
    /// Of each row the blocks that are closed at its position.
    closed: Lies,
    /// Of each row its entry in the list.
    nth: Lies,
    /// Which number of the launch counts the requests.
    served: u64,
}

/// The tables of the fact that a row which closes a block of `block` positions has a number: its
/// third guard has the closed blocks, `block` often, the length and the start behind the request.
#[allow(clippy::ptr_arg, reason = "the check hands on the plan's own list, which is a Vec")]
fn closing_hint(facts: &Vec<AssertWire>, block: u64) -> Option<Hints> {
    let mut k = 0;
    while k < facts.len()
        decreases facts.len() - k,
    {
        if let AssertWire::AllHold { bounds, guards, conclusion, .. } = &facts[k] {
            if bounds.len() == 2 && guards.len() == 3 && guards[0].words.len() == 1
                && guards[2].words.len() == 3 && conclusion.words.len() == 1 && guards[2].words[0].0
                > 0 && guards[2].words[0].0 as u64 == block {
                if let (Some(starts), Some(lens), Some(closed), Some(nth), Some(served)) = (
                    by_coordinate(&guards[0].words[0], 1),
                    by_coordinate(&guards[2].words[1], 1),
                    by_coordinate(&guards[2].words[0], 0),
                    by_coordinate(&conclusion.words[0], 0),
                    is_param(&bounds[1]),
                ) {
                    return Some(Hints { starts, lens, closed, nth, served });
                }
            }
        }
        k += 1;
    }
    None
}

/// How many words a fact without a condition counts of the table `at`, each once.
#[allow(clippy::ptr_arg, reason = "the check hands on the plan's own list, which is a Vec")]
fn words_hint(facts: &Vec<AssertWire>, at: &Lies) -> Option<u64> {
    let mut k = 0;
    while k < facts.len()
        decreases facts.len() - k,
    {
        if let AssertWire::AllHold { bounds, guards, conclusion, .. } = &facts[k] {
            if bounds.len() == 1 && guards.is_empty() && conclusion.words.len() == 1 {
                if let (Some(n), Some(own)) = (
                    constant_of(&bounds[0]),
                    by_coordinate(&conclusion.words[0], 0),
                ) {
                    if same_place(&own, at) {
                        return Some(n);
                    }
                }
            }
        }
        k += 1;
    }
    None
}

/// The table of the requests' pages, and how many of each it lists: of the fact that says where the
/// slots of `slots` are.
#[allow(clippy::ptr_arg, reason = "the check hands on the plan's own list, which is a Vec")]
fn pages_hint(facts: &Vec<AssertWire>, slots: &Lies) -> Option<(Lies, u64)> {
    let mut k = 0;
    while k < facts.len()
        decreases facts.len() - k,
    {
        if let AssertWire::AllHold { bounds, conclusion, .. } = &facts[k] {
            if bounds.len() == 4 && conclusion.words.len() == 2 {
                let (a, b) = (&conclusion.words[0], &conclusion.words[1]);
                let other = match (by_coordinate(a, 0), by_coordinate(b, 0)) {
                    (Some(own), _) if same_place(&own, slots) => Some(b),
                    (_, Some(own)) if same_place(&own, slots) => Some(a),
                    _ => None,
                };
                if let (Some(w), Some(listed)) = (other, constant_of(&bounds[2])) {
                    let element = match w.1.kind {
                        WordKindWire::I32 => Element::I32,
                        WordKindWire::I64 => Element::I64,
                        _ => return None,
                    };
                    if w.1.index.constant < 0 {
                        return None;
                    }
                    let first = w.1.index.constant.checked_mul(bytes(element) as i64)?;
                    return Some((Lies { buffer: w.1.buffer, first, element }, listed));
                }
            }
        }
        k += 1;
    }
    None
}

/// The number of the launch that counts the pages of a store of entries, and the entries of a page:
/// the last two bounds of a view that is written there.
#[allow(clippy::ptr_arg, reason = "the check hands on the plan's own list, which is a Vec")]
fn entry_pages(writes: &Vec<ViewWire>, buffer: u64) -> Option<(u64, u64)> {
    let mut n = 0;
    while n < writes.len()
        decreases writes.len() - n,
    {
        let w = &writes[n];
        if w.cells.len() == 1 && w.cells[0].buffer.0 == buffer && w.bounds.len() == 6 {
            return match (is_param(&w.bounds[4]), constant_of(&w.bounds[5])) {
                (Some(pages), Some(page)) => Some((pages, page)),
                _ => None,
            };
        }
        n += 1;
    }
    None
}

// ---------------------------------------------------------------- The finder
/// The note that says that `v` is the places of listed rows, if there is one.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
fn places_noted(notes: &Vec<LoweringNote>, v: Val) -> (r: Option<(usize, EndedPlacesNote)>)
    ensures
        r matches Some((k, n)) ==> n.value == v && k < notes@.len() && notes@[k as int]
            == LoweringNote::EndedPlaces(n),
{
    let mut k = 0;
    while k < notes.len()
        invariant
            k <= notes.len(),
        decreases notes.len() - k,
    {
        if let LoweringNote::EndedPlaces(n) = &notes[k] {
            if n.value.0 == v.0 {
                return Some((k, *n));
            }
        }
        k += 1;
    }
    None
}

/// What that note says is true of the module.
proof fn lemma_places_hold(notes: Seq<LoweringNote>, f: ModuleValues, n: EndedPlacesNote)
    requires
        all_hold(notes, f),
        exists|k: int| 0 <= k < notes.len() && #[trigger] notes[k] == LoweringNote::EndedPlaces(n),
    ensures
        n.holds(f),
{
    let k = choose|k: int|
        0 <= k < notes.len() && #[trigger] notes[k] == LoweringNote::EndedPlaces(n);
    reveal(all_hold);
    assert(notes[k].holds(f));
    reveal(LoweringNote::holds);
}

/// Whether a note says that the store's rows are those of a list.
#[allow(clippy::ptr_arg, reason = "the finder reads the list")]
pub(crate) fn goes_to_ended_blocks(notes: &Vec<LoweringNote>, x: &RowsSeen) -> bool {
    places_noted(notes, x.what.slots).is_some()
}

/// The tables that the contract's facts speak of, for a store of entries of so many rows, `slots`
/// being those of all rows: each found by a hint and then held against every fact.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn find_said(
    asked: Asked<'_>,
    (which, many): (&TableSeen, u64),
    words: &SlotWords,
    (rows, pages, block): (u64, u64, u64),
) -> (r: Result<(TablesSeen, ClosedSeen, ClosingSeen), No>)
    requires
        asked.right(),
    ensures
        r matches Ok(z) ==> {
            let (t, c, l) = z;
            &&& says_all(read_contract(*asked.contract), (t, c, l), (*words, rows, pages))
            &&& l.which == which.at && l.many == many && c.block == block && 0 < block
        },
{
    let facts = asked.facts;
    let Some(h) = closing_hint(facts, block) else {
        return Err("a contract that does not say which rows close a block");
    };
    let (Some((table, listed)), Some(requests), Some(all)) = (
        pages_hint(facts, &words.table),
        words_hint(facts, &h.lens),
        words_hint(facts, &h.nth),
    ) else {
        return Err("a contract that does not count the tables of the requests");
    };
    let t = TablesSeen {
        lens: h.lens,
        starts: h.starts,
        table,
        slots: words.table,
        rows: words.rows,
        served: h.served,
        pages: words.pages,
        requests,
        listed,
        page: words.positions,
    };
    let on = SlotWords {
        table: words.table,
        rows: words.rows,
        pages: h.served,
        positions: words.positions,
    };
    if !check_numbers(asked, words, rows, pages) || !check_numbers(asked, &on, rows, requests) {
        return Err("more rows, requests or pages than the store has");
    }
    if !asks_all(words, facts, rows) {
        return Err("a contract that does not ask of the slots what a store needs");
    }
    if rows > all {
        return Err("more rows than the table of closing rows has");
    }
    let c = ClosedSeen { up_to: h.closed, before: h.closed, block, rows: all };
    let l = ClosingSeen { which: which.at, nth: h.nth, many, rows: all };
    let items = &asked.contract.items;
    let own = match is_param(&items.linear) {
        Some(p) => p == words.rows && items.words.is_empty(),
        None => false,
    };
    if !own {
        return Err("items that are not the live rows");
    }
    check_step(facts, &t, None)?;
    asks_closed_rows(facts, &t, &c)?;
    asks_closing(facts, (&t, &c), &l)?;
    proof {
        asked.lemma_reads();
        let k = read_contract(*asked.contract);
        let all_said = read_asserts(facts@);
        assert(k.items.words.len() == 0);
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(all_said, m, args) && t.has_numbers(args) && t.on(args)
                <= t.requests implies step_fits(t, m, args) && closed_are(t, c, m, args)
            && closing_listed((t, c, l), m, args) by {
            assert(t.live(args) <= rows) by {
                reveal(numbers_fit);
            }
        }
    }
    Ok((t, c, l))
}

/// What is found of a store of entries: its places' note, the tables that the program takes, and
/// the tables that the contract's facts speak of.
#[derive(Clone, Copy)]
pub(crate) struct EntriesFound {
    /// The note of the places.
    pub note: EndedPlacesNote,
    /// The slots of all rows, and the list.
    pub tables: (TableSeen, TableSeen),
    /// The slots, and by which numbers of the launch they are counted.
    pub words: SlotWords,
    /// Rows of the step, pages of the pool, entries of a page.
    pub sizes: (u64, u64, u64),
    /// The step's tables, its closed blocks, and the list of the closing rows.
    pub said: (TablesSeen, ClosedSeen, ClosingSeen),
}

impl EntriesFound {
    /// **The module has the two tables, and the contract says of the launch what a store of `made`
    /// listed entries needs**, of so many places.
    pub(crate) open spec fn right(
        self,
        (p, k): (Program, KernelContract),
        f: ModuleValues,
        (made, places, chip): (u64, u64, int),
    ) -> bool {
        let ((t, c, l), (rows, pages, page), n) = (self.said, self.sizes, self.note);
        &&& has_both_tables((p, k), f, n, self.tables, (rows, made, chip))
        &&& says_all(k, (t, c, l), (self.words, rows, pages))
        &&& self.words.table == self.tables.0.at && l.which == self.tables.1.at && l.many == made
        &&& c.block == n.block && 0 < n.block && 0 < page && self.words.positions == page * n.block
        &&& places == pages * page && 0 < pages * self.words.positions <= i32::MAX
    }
}

/// **What the step says of the store `what`**, whose pool lies in `buffer` of a chip.
///
/// # Errors
/// What of the store or of the contract is another than that of a list of closing rows.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn find_listed(
    asked: Asked<'_>,
    (module, steps, notes): (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    (chip, buffer): (u64, u64),
    what: &StoredRowsNote,
) -> (r: Result<EntriesFound, No>)
    requires
        steps.right() && steps.it() == *module && all_hold(notes@, steps.values()),
        asked.right() && what.holds(steps.values()) && chip < module.chips,
    ensures
        r matches Ok(g) ==> g.note.value == what.slots && g.right(
            (module.program(), read_contract(*asked.contract)),
            steps.values(),
            (what.rows, what.places, chip as int),
        ),
{
    let Some((k, n)) = places_noted(notes, what.slots) else {
        return Err("a store of entries whose places no note knows");
    };
    proof {
        assert(notes@[k as int] == LoweringNote::EndedPlaces(n));
        lemma_places_hold(notes@, steps.values(), n);
        reveal(EndedPlacesNote::holds);
        reveal(StoredRowsNote::holds);
    }
    let rows = match steps.ty(n.slots) {
        Some(t) if t.shape.len() == 1 => t.shape[0],
        _ => return Err("slots that are no list"),
    };
    if rows == 0 || rows > i32::MAX as u64 {
        return Err("a step of no rows, or of more than an i32 counts");
    }
    proof {
        assert(steps.values().ty(n.slots).shape =~= seq![rows]);
        assert(steps.values().ty(n.which).shape == seq![what.rows]);
    }
    let slots = find_table(asked, (module, steps), chip, n.slots, rows)?;
    let same = match steps.ty(n.slots) {
        Some(t) => same_element(t.element, slots.at.element),
        None => false,
    };
    if !same {
        return Err("slots of another type than their table");
    }
    let which = find_whole_table(asked, (module, steps), chip, n.which, what.rows)?;
    if which.words != what.rows || !matches!(which.at.element, Element::I32) {
        return Err("a list of closing rows of another length than the store's");
    }
    let Some((pages, page)) = entry_pages(writes, buffer) else {
        return Err("a store of entries whose pages no number of the launch counts");
    };
    let Some(positions) = page.checked_mul(n.block) else {
        return Err("a page of more positions than 64 bits count");
    };
    if page == 0 || positions == 0 {
        return Err("a page of no entries");
    }
    let many = what.places / page;
    let whole = match (many.checked_mul(page), many.checked_mul(positions)) {
        (Some(all), Some(last)) => all == what.places && 0 < last && last <= i32::MAX as u64,
        _ => false,
    };
    if !whole {
        return Err("a store of entries that is no whole number of pages");
    }
    let Some(live) = is_param(&asked.contract.items.linear) else {
        return Err("items that are not the live rows");
    };
    let words = SlotWords { table: slots.at, rows: live, pages, positions };
    let said = find_said(asked, (&which, what.rows), &words, (rows, many, n.block))?;
    proof {
        asked.lemma_reads();
    }
    Ok(EntriesFound { note: n, tables: (slots, which), words, sizes: (rows, many, page), said })
}

/// The two are one table of the program.
fn same_table(a: &TableSeen, b: &TableSeen) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    a.take == b.take && a.value.0 == b.value.0 && a.words == b.words && same_lies(&a.at, &b.at)
}

/// The two are one array.
pub(crate) fn same_lies(a: &Lies, b: &Lies) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    a.buffer.0 == b.buffer.0 && a.first == b.first && same_element(a.element, b.element)
}

/// **A store beside one that was found, of the same step**: a part of the same entries in another
/// pool, by the same list and the same slots. Its places are a value of their own.
///
/// # Errors
/// What of the two stores is not the same.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn beside_listed(
    asked: Asked<'_>,
    (module, steps, notes): (&Module, &Steps<'_>, &Vec<LoweringNote>),
    (chip, g): (u64, &EntriesFound),
    (what, other): (&StoredRowsNote, &StoredRowsNote),
) -> (r: Result<EntriesFound, No>)
    requires
        steps.right() && steps.it() == *module && all_hold(notes@, steps.values()),
        asked.right() && what.holds(steps.values()) && other.holds(steps.values()) && chip
            < module.chips,
        g.right(
            (module.program(), read_contract(*asked.contract)),
            steps.values(),
            (what.rows, what.places, chip as int),
        ),
    ensures
        r matches Ok(h) ==> {
            let f = steps.values();
            &&& h == (EntriesFound { note: h.note, ..*g }) && h.note.value == other.slots
            &&& h.right(
                (module.program(), read_contract(*asked.contract)),
                f,
                (other.rows, other.places, chip as int),
            )
            &&& other.rows == what.rows && h.note.which == g.note.which && h.note.block
                == g.note.block
            &&& (f.m)(h.note.slots) == (f.m)(g.note.slots) && f.ty(h.note.slots) == f.ty(
                g.note.slots,
            )
        },
{
    let other_list = "the parts of an entry are stored by two lists";
    let Some((k, n)) = places_noted(notes, other.slots) else {
        return Err("a store of entries whose places no note knows");
    };
    proof {
        assert(n.holds(steps.values())) by {
            reveal(all_hold);
            assert(notes@[k as int].holds(steps.values()));
            reveal(LoweringNote::holds);
        }
        reveal(EndedPlacesNote::holds);
    }
    if n.which.0 != g.note.which.0 || n.block != g.note.block || other.rows != what.rows
        || other.places != what.places {
        return Err(other_list);
    }
    let h = EntriesFound { note: n, ..*g };
    if n.slots.0 == g.note.slots.0 {
        return Ok(h);
    }
    let rows = match steps.ty(n.slots) {
        Some(t) if t.shape.len() == 1 && same_element(t.element, g.tables.0.at.element) => {
            t.shape[0]
        },
        _ => return Err(other_list),
    };
    if rows != g.sizes.0 {
        return Err(other_list);
    }
    proof {
        assert(steps.values().ty(n.slots).shape =~= seq![rows]);
    }
    let slots = find_table(asked, (module, steps), chip, n.slots, rows)?;
    if !same_table(&slots, &g.tables.0) {
        return Err(other_list);
    }
    proof {
        let f = steps.values();
        reveal(is_table);
        assert(f.ty(n.slots) == f.ty(g.note.slots));
    }
    Ok(h)
}

/// **The list that a store of entries goes by**, if the contract says of it what the store needs.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn find_entries(
    asked: Asked<'_>,
    (module, steps, notes): (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    (left, x): (&Left<'_>, &RowsSeen),
) -> (r: Result<(EndsSeen, Val, Ghost<ListSeen>), No>)
    requires
        steps.right() && steps.it() == *module && all_hold(notes@, steps.values()),
        asked.right() && x.what.holds(steps.values()) && left.chip < module.chips,
    ensures
        r matches Ok((e, v, z)) ==> 0 < e.block && 0 < e.page && z@.which == (steps.values().m)(v)
            && steps.values().ty(v).shape == seq![x.what.rows] && forall|g: int|
            goes_by_list(
                (module.program(), read_contract(*asked.contract)),
                #[trigger] x.store(steps.values(), *left, g),
                (e, z@.which),
                (z@.table, z@.words),
            ) && stores_ended_alone(
                (module.program(), read_contract(*asked.contract)),
                x.store(steps.values(), *left, g),
                e,
            ),
{
    let what = &x.what;
    let g = find_listed(asked, (module, steps, notes), writes, (left.chip, left.buffer.0), what)?;
    let (n, (slots, which), words, (rows, many, page)) = (g.note, g.tables, g.words, g.sizes);
    let (live, pages) = (words.rows, words.pages);
    let ghost said = g.said;
    let e = EndsSeen { slots: slots.at, rows: live, pages, page, block: n.block };
    let ghost z = ListSeen {
        which: (steps.values().m)(n.which),
        table: (slots.take as int, slots.value.0 as int),
        words: slots.words,
    };
    proof {
        asked.lemma_reads();
        let (k, f) = (read_contract(*asked.contract), steps.values());
        let (p, tables) = (module.program(), (slots, which));
        assert(has_both_tables((p, k), f, n, tables, (rows, what.rows, left.chip as int)));
        assert forall|g: int|
            goes_by_list((p, k), #[trigger] x.store(f, *left, g), (e, z.which), (z.table, z.words))
                && stores_ended_alone((p, k), x.store(f, *left, g), e) by {
            let s = x.store(f, *left, g);
            assert(s.k.fits() && s.k.block == 1 && s.a.slots == (f.m)(n.value)) by {
                reveal(StoredRowsNote::holds);
                reveal(numbered);
            }
            lemma_goes_by_list((p, k), (f, n, s), tables, said, (words, e), (rows, many));
            lemma_stores_ended_alone((p, k), (f, n, s), tables, said, (words, e), (rows, many));
        }
    }
    Ok((e, n.which, Ghost(z)))
}

} // verus!
