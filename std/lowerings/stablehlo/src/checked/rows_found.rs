//! **A pool of rows, as a finished module leaves it** (`find_rows`): which note says what is
//! stored, and that the pool is the argument that the result goes over. What it finds is one
//! `RowsLeft`, of which `proofs/rows_left.rs` has the bytes that come back and
//! `proofs/rows_output.rs` the numbers.
//!
//! Whose slots the rows go by is asked apart: `find_slots` for a store of all rows of the step, by
//! the contract's own table of slots.
use super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::asked::array_at;
use super::bytes::named::Lies;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
use super::origin::Steps;
use super::outputs::Left;
#[cfg(verus_keep_ghost)]
use super::outputs::{is_left, pointer_of};
use super::pool::{
    check_numbers,
    facts::{asks_all, SlotWords},
    find_table,
    flat::is_param,
    TableSeen,
};
#[cfg(verus_keep_ghost)]
use super::pool::{
    first_of, flat::param_sum, is_table, is_whole_table, lemma_result_on, lemma_store_said,
    numbers_fit,
};
use super::stored_rows::StoredRowsNote;
use crate::ir::{Element, Module};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, ops::*, result, unit::*, wire::*, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_points_to, points_to, ArrayIn},
    module::*,
    row_store::*,
    row_store_calls::numbered,
    rows_left::*,
    rows_output::lies_at,
    rows_table::lemma_table_fits,
    states_read::is_kept_table,
    store::{is_pool, StoreArrays},
    stored::*,
};
use coral_plan_schema::data::ViewWire;
use coral_plan_schema::program::ProgramPlaceWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

// ---------------------------------------------------------------- The store
/// A pool of rows that the module leaves.
pub struct RowsSeen {
    /// What its note says.
    pub what: StoredRowsNote,
    /// The number of the note.
    pub note: usize,
    /// Which argument the pool is.
    pub take: usize,
    /// Where it lies.
    pub at: Lies,
}

impl RowsSeen {
    /// The store that it is, as result `g`.
    pub(crate) open spec fn store(self, f: ModuleValues, left: Left<'_>, g: int) -> RowsLeft {
        RowsLeft {
            k: self.what.pool_in(f),
            rows: self.what.rows,
            a: self.what.arrays(f),
            chip: left.chip as int,
            result: g,
            pool: (self.take as int, self.what.pool.0 as int),
        }
    }
}

/// The program has the store there, and its result is the array `a`.
#[verifier::opaque]
pub(crate) open spec fn rows_there(
    p: Program,
    k: KernelContract,
    (s, a): (RowsLeft, ArrayIn),
) -> bool {
    &&& rows_lie(p, s) && outputs_rows(p, s)
    &&& lies_at(p, k, s.result, a) && a.element == s.k.t.element
}

/// If `left` is result `g`, the program has this store there.
#[verifier::opaque]
pub(crate) open spec fn is_store_at(
    (module, steps, k): (Module, &Steps<'_>, KernelContract),
    (left, x): (Left<'_>, RowsSeen),
    g: int,
) -> bool {
    is_left(module, steps.kept_types(), launch_of(k), g, left) ==> rows_there(
        module.program(),
        k,
        (x.store(steps.values(), left, g), x.at.array()),
    )
}

/// What the finder has looked at, of result `left`.
spec fn is_row_store(
    (module, steps): (Module, &Steps<'_>),
    left: Left<'_>,
    notes: Seq<LoweringNote>,
    x: RowsSeen,
) -> bool {
    let (p, f) = (module.program(), steps.values());
    &&& left.array.place is OnChip || left.array.place is Whole && module.chips == 1
    &&& left.over == Some(x.take) && x.take < p.takes.len()
    &&& is_argument(
        p,
        (x.take as int, x.what.pool.0 as int),
        p.takes[x.take as int].array.ty,
        left.chip as int,
    )
    &&& (f.m)(x.what.pool) == input(x.what.pool.0 as int, p.takes[x.take as int].array.ty)
    &&& x.note < notes.len() && notes[x.note as int] == LoweringNote::StoredRows(x.what)
    &&& x.what.value == left.value
    &&& x.at == (Lies { buffer: left.buffer, first: left.first, element: left.array.element })
    &&& left.array.element is U8 || left.array.element is U16 || left.array.element is U32
}

/// **Where the launch has such a result.**
proof fn lemma_result_at(
    module: Module,
    types: Seq<crate::ir::Type>,
    k: KernelContract,
    (left, g): (Left<'_>, int),
)
    requires
        is_left(module, types, launch_of(k), g, left),
    ensures
        lies_at(module.program(), k, g, array_at(left.buffer, left.first, left.array.element)),
{
    let (p, l) = (module.program(), launch_of(k));
    let a = array_at(left.buffer, left.first, left.array.element);
    reveal(is_left);
    reveal(lies_at);
    assert(p.gives[g] == given_of(module.gives@[g]));
    assert forall|args: Args, m0: Mem| #[trigger]
        launched(p, k, args, m0) implies args.base.contains_key(a.buffer) && given_at(
        p,
        l,
        args,
        m0,
        g,
    ) == Some(a.begins(args)) by {
        let there = given_at(p, l, args, m0, g);
        assert(there is Some) by {
            reveal(placed);
        }
        assert(there == pointed(l, args, m0, pointer_of(p, g)));
        lemma_points_to(l, pointer_of(p, g), a, args, m0);
    }
}

/// **From the note and the arrays to the store that the program has.**
proof fn lemma_rows_there(
    (module, steps, k): (Module, &Steps<'_>, KernelContract),
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    x: RowsSeen,
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_row_store((module, steps), left, notes, x),
    ensures
        rows_there(module.program(), k, (x.store(steps.values(), left, g), x.at.array())),
{
    let (p, f) = (module.program(), steps.values());
    let s = x.store(f, left, g);
    let own = Ty { element: left.array.element, shape: left.array.shape@ };
    lemma_result_at(module, steps.kept_types(), k, (left, g));
    reveal(is_left);
    steps.lemma_right();
    lemma_right_gives_back(module);
    assert(goes_back(module.takes@, module.gives@, g));
    assert(p.gives[g] == given_of(module.gives@[g]));
    assert(p.takes[x.take as int] == taken_of(module.takes@[x.take as int]));
    assert(p.takes[x.take as int].array.ty == own);
    assert(s.k.fits() && s.k.t == own && stores_rows(s.k, s.rows, s.a, (f.m)(left.value))) by {
        assert(notes[x.note as int].holds(f)) by {
            reveal(all_hold);
        }
        reveal(LoweringNote::holds);
        reveal(StoredRowsNote::holds);
        reveal(numbered);
        assert(f.ty(left.value) == own);
    }
    assert(lies_alone(p, g, s.chip) && lies_on(p.gives[g].array, s.chip)) by {
        lemma_result_on(module, steps.kept_types(), launch_of(k), g, left);
    }
    assert(outputs_rows(p, s)) by {
        reveal(outputs_rows);
        assert forall|v: int| #[trigger] gives_pool(p, s, v) implies stores_rows(
            s.k,
            s.rows,
            s.a,
            p.outputs[v],
        ) by {
            assert(those_on(given_arrays(p), s.chip)[v] == g);
            assert(module.outputs@[v] == left.value);
            assert(p.outputs[v] == module.m(module.outputs@[v]));
        }
    }
    assert(rows_lie(p, s)) by {
        reveal(rows_lie);
    }
    reveal(rows_there);
}

/// The note that says which rows value `v` has stored, if there is one.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn rows_noted(notes: &Vec<LoweringNote>, v: crate::ir::Val) -> (r: Option<(usize, StoredRowsNote)>)
    ensures
        r matches Some((n, what)) ==> n < notes@.len() && notes@[n as int]
            == LoweringNote::StoredRows(what) && what.value == v,
{
    let mut n = 0;
    while n < notes.len()
        invariant
            n <= notes.len(),
        decreases notes.len() - n,
    {
        if let LoweringNote::StoredRows(x) = &notes[n] {
            if x.value.0 == v.0 {
                let what = StoredRowsNote {
                    rows: x.rows,
                    places: x.places,
                    wide: x.wide,
                    first: x.first,
                    many: x.many,
                    pool: x.pool,
                    slots: x.slots,
                    new: x.new,
                    value: x.value,
                };
                return Some((n, what));
            }
        }
        n += 1;
    }
    None
}

/// Whether a note says that value `v` is a pool with rows stored.
#[allow(clippy::ptr_arg, reason = "the finder reads the list")]
pub(crate) fn has_rows(notes: &Vec<LoweringNote>, v: crate::ir::Val) -> bool {
    rows_noted(notes, v).is_some()
}

/// **The pool of rows that result `left` is**: one that the module has there with rows stored, by a
/// note, over the argument that the result goes into.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn find_rows(
    asked: Asked<'_>,
    (module, steps, notes): (&Module, &Steps<'_>, &Vec<LoweringNote>),
    left: &Left<'_>,
) -> (r: Result<RowsSeen, No>)
    requires
        steps.right() && steps.it() == *module && all_hold(notes@, steps.values()),
        asked.right(),
    ensures
        r matches Ok(x) ==> {
            let (k, f) = (read_contract(*asked.contract), steps.values());
            &&& x.note < notes@.len() && notes@[x.note as int] == LoweringNote::StoredRows(x.what)
            &&& x.what.holds(f) && x.what.value == left.value
            &&& x.at == (Lies {
                buffer: left.buffer,
                first: left.first,
                element: left.array.element,
            })
            &&& forall|g: int| #[trigger] is_store_at((*module, steps, k), (*left, x), g)
        },
{
    let Some((note, what)) = rows_noted(notes, left.value) else {
        return Err("a result that no note calls a pool with rows stored");
    };
    let array = left.array;
    let alone = match &array.place {
        ProgramPlaceWire::OnChip(_) => true,
        ProgramPlaceWire::Whole => module.chips == 1,
        ProgramPlaceWire::Cut { .. } => false,
    };
    if !alone {
        return Err("a pool of rows that several chips have");
    }
    let Some(take) = steps.argument(what.pool, left.chip) else {
        return Err("a pool of rows that is no argument of the program");
    };
    let same = match left.over {
        Some(t) => t == take,
        None => false,
    };
    if !same || take >= module.takes.len() {
        return Err("a pool of rows that does not come back where it was");
    }
    if !matches!(array.element, Element::U8 | Element::U16 | Element::U32) {
        return Err("a pool of rows that are no whole numbers");
    }
    let at = Lies { buffer: left.buffer, first: left.first, element: array.element };
    let x = RowsSeen { what, note, take, at };
    proof {
        asked.lemma_reads();
        let k = read_contract(*asked.contract);
        assert(what.holds(steps.values())) by {
            assert(notes@[note as int].holds(steps.values())) by {
                reveal(all_hold);
            }
            reveal(LoweringNote::holds);
        }
        assert(is_row_store((*module, steps), *left, notes@, x));
        assert forall|g: int| #[trigger] is_store_at((*module, steps, k), (*left, x), g) by {
            reveal(is_store_at);
            if is_left(*module, steps.kept_types(), launch_of(k), g, *left) {
                lemma_rows_there((*module, steps, k), (*left, g), notes@, x);
            }
        }
    }
    Ok(x)
}

// ---------------------------------------------------------------- The slots of all rows
/// The step's table of slots, as the contract and as the program have it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct SlotsSeen {
    /// The contract's words.
    pub words: SlotWords,
    /// The program's argument.
    pub table: TableSeen,
}

/// What the lemmas on a table ask of a store: here the table alone is one, the pool stands for its
/// positions and for nothing else.
pub(crate) open spec fn table_alone(
    t: SlotsSeen,
    (rows, pages): (u64, u64),
    chip: int,
) -> PoolStore {
    let ty = Ty { element: Element::U16, shape: seq![pages, t.words.positions, 2, 1, 1] };
    let table = t.table.at.array();
    let none = input(0, ty);
    PoolStore {
        at: StoredRows {
            pool: ArrayIn { buffer: table.buffer, start: 0, element: Element::U16 },
            t: ty,
            format: Element::Bf16,
            table,
            words: t.table.words,
            rows,
            pages: param_sum(t.words.pages),
        },
        chip,
        result: 0,
        pool: (0, 0),
        table: (t.table.take as int, t.table.value.0 as int),
        kept: StoreArrays { pool: none, slots: first_of(t.table, rows), keys: none, values: none },
    }
}

/// **The rows of store `s` go by the contract's table**, in every launch: the slots fit the store,
/// each is the table's word of its row, and a run leaves the table as it was.
#[verifier::opaque]
pub(crate) open spec fn goes_by_table(
    (p, k): (Program, KernelContract),
    s: RowsLeft,
    t: SlotsSeen,
) -> bool {
    let (a, take) = (t.words.table.array(), (t.table.take as int, t.table.value.0 as int));
    &&& forall|rd: ByteReading| #[trigger] slots_fit(p, rd, k, s)
    &&& is_kept_table(p, k, take, (a, t.table.words), s.chip) && s.rows <= t.table.words
    &&& forall|rd: ByteReading, run: (Args, Mem, bool, RunsOwn), r: int|
        #![trigger index_at(
            (s.a.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
            s.chip,
            r,
        )]
        launched(p, k, run.0, run.1) && 0 <= r < s.rows ==> {
            let slots = (s.a.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3));
            &&& slots.ty.shape == seq![s.rows]
            &&& index_at(slots, s.chip, r) == integer_in(run.1, a.begins(run.0), a.element, r)
        }
}

/// The table's lemmas, of the store that goes by it.
proof fn lemma_goes_by_table(
    (p, k): (Program, KernelContract),
    (s, f): (RowsLeft, ModuleValues),
    (t, slots): (SlotsSeen, crate::ir::Val),
    pages: u64,
)
    requires
        is_table(p, launch_of(k), f, t.table, slots, s.rows, s.chip),
        s.a.slots == (f.m)(slots) && t.words.table == t.table.at,
        ({
            let facts = k.events[0].int_pre;
            &&& super::pool::facts::in_live_pages(t.words, facts)
            &&& super::pool::facts::all_apart(t.words, facts)
            &&& super::pool::facts::past_negative(t.words, facts, s.rows as int)
            &&& numbers_fit(facts, t.words, s.rows as int, pages as int)
        }),
        k.items.words.len() == 0 && k.items.linear == param_sum(t.words.rows),
        0 < pages * t.words.positions <= i32::MAX,
        s.k.block == 1 && s.k.places == pages * t.words.positions,
    ensures
        goes_by_table((p, k), s, t),
{
    let c = table_alone(t, (s.rows, pages), s.chip);
    reveal(is_table);
    assert(c.at.typed()) by {
        reveal(StoredRows::typed);
        reveal(is_pool);
    }
    assert(c.at.places() == s.k.places * s.k.block) by {
        vstd::arithmetic::mul::lemma_mul_basics(s.k.places);
    }
    lemma_store_said(k, t.words, c.at);
    assert(table_lies(p, k, c)) by {
        reveal(table_lies);
    }
    assert forall|rd: ByteReading| #[trigger] slots_fit(p, rd, k, s) by {
        lemma_table_fits(p, rd, k, (c, s));
    }
    assert(is_kept_table(p, k, c.table, (t.words.table.array(), t.table.words), s.chip)) by {
        reveal(is_kept_table);
    }
    let a = t.words.table.array();
    assert forall|rd: ByteReading, run: (Args, Mem, bool, RunsOwn), r: int|
        #![trigger index_at(
            (s.a.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
            s.chip,
            r,
        )]
        launched(p, k, run.0, run.1) && 0 <= r < s.rows implies {
        let slots = (s.a.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3));
        &&& slots.ty.shape == seq![s.rows]
        &&& index_at(slots, s.chip, r) == integer_in(run.1, a.begins(run.0), a.element, r)
    } by {
        lemma_slots_are(p, rd, k, c, run, r);
    }
    reveal(goes_by_table);
}

/// The numbers of the launch that count the pages, and the positions of a page: the last two bounds
/// of a view that is written there. A hint: the check of the view and of the facts holds them.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
#[allow(clippy::manual_map, reason = "Verus has no closure of a promise here")]
fn pages_hinted(writes: &Vec<ViewWire>, buffer: u64) -> Option<(u64, u64)> {
    let mut n = 0;
    while n < writes.len()
        decreases writes.len() - n,
    {
        let w = &writes[n];
        if w.cells.len() == 1 && w.cells[0].buffer.0 == buffer && w.bounds.len() == 5 {
            let positions = w.bounds[4].constant;
            if positions <= 0 {
                return None;
            }
            let pages = is_param(&w.bounds[3])?;
            return Some((pages, positions as u64));
        }
        n += 1;
    }
    None
}

/// **The table whose slots all rows of the store go by**, if the contract asks of it what a store
/// needs, of as many pages as the pool has.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn find_slots(
    asked: Asked<'_>,
    (module, steps): (&Module, &Steps<'_>),
    writes: &Vec<ViewWire>,
    (left, x): (&Left<'_>, &RowsSeen),
) -> (r: Result<(SlotWords, Ghost<SlotsSeen>), No>)
    requires
        steps.right() && steps.it() == *module && asked.right(),
        x.what.holds(steps.values()),
    ensures
        r matches Ok((words, t)) ==> {
            let (k, t) = (read_contract(*asked.contract), t@);
            &&& t.words == words
            &&& k.items.words.len() == 0 && k.items.linear == param_sum(t.words.rows)
            &&& 0 < t.words.positions
            &&& numbers_fit(k.events[0].int_pre, t.words, x.what.rows as int, u64::MAX as int)
            &&& super::pool::facts::in_live_pages(t.words, k.events[0].int_pre)
            &&& super::pool::facts::past_negative(t.words, k.events[0].int_pre, x.what.rows as int)
            &&& forall|g: int|
                goes_by_table(
                    (module.program(), k),
                    #[trigger] x.store(steps.values(), *left, g),
                    t,
                )
        },
{
    let what = &x.what;
    proof {
        reveal(StoredRowsNote::holds);
    }
    let table = find_table(asked, (module, steps), left.chip, what.slots, what.rows)?;
    let items = &asked.contract.items;
    let (Some(rows), Some((pages, positions))) = (
        is_param(&items.linear),
        pages_hinted(writes, left.buffer.0),
    ) else {
        return Err("a store whose rows or pages no number of the launch counts");
    };
    if positions == 0 {
        return Err("a page of no positions");
    }
    let many = what.places / positions;
    let same = match many.checked_mul(positions) {
        Some(all) => all == what.places,
        None => false,
    };
    if !same || what.places == 0 || what.places > i32::MAX as u64 {
        return Err("a pool of rows that is no whole number of pages");
    }
    let words = SlotWords { table: table.at, rows, pages, positions };
    if !items.words.is_empty() || !check_numbers(asked, &words, what.rows, many) {
        return Err("more rows or pages than the store has, or a contract that does not say");
    }
    if !asks_all(&words, asked.facts, what.rows) {
        return Err("a contract that does not ask of the slots what a store needs");
    }
    let ghost t = SlotsSeen { words, table };
    proof {
        asked.lemma_reads();
        let (k, f) = (read_contract(*asked.contract), steps.values());
        assert(k.items.words.len() == 0);
        assert(numbers_fit(k.events[0].int_pre, words, what.rows as int, u64::MAX as int)) by {
            reveal(numbers_fit);
        }
        assert forall|g: int|
            goes_by_table((module.program(), k), #[trigger] x.store(f, *left, g), t) by {
            lemma_goes_by_table(
                (module.program(), k),
                (x.store(f, *left, g), f),
                (t, what.slots),
                many,
            );
        }
    }
    Ok((words, Ghost(t)))
}

} // verus!
