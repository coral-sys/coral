//! **The pool of keys and values, as a finished module leaves it** (`find_pool`): which note says
//! what is stored, which arguments the pool and the table of slots are, and that the contract asks
//! of its launch what a store needs of its slots. What it finds is one `PoolStore`, of which
//! `proofs/stored.rs` has both halves of the statement: `lemma_pool_comes_back`, that every element
//! which no live row's slot names is as it was, to the bit, and `lemma_pool_output`, that a live
//! row's key and value stand at its slot. An output's view is held against it by `check_half`.
use super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::asked::array_at;
#[cfg(verus_keep_ghost)]
use super::bytes::named::lemma_cell_written;
use super::bytes::named::Lies;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
use super::origin::Steps;
use super::outputs::Left;
#[cfg(verus_keep_ghost)]
use super::outputs::is_left;
use crate::builder::same_element;
use crate::compose::dense::same_cell;
use crate::compose::ranges::most_said;
#[cfg(verus_keep_ghost)]
use crate::compose::ranges::at_most;
use crate::ir::{Element, Module, Operation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::*, means, num::*, ops::*, result, unit::*, wire::*, HloMeaning, RunStart, RunsOwn,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::points_to,
    module::*,
    member_list::reads_back,
    store::{is_pool, stored_at, stores, PoolElement, StoreArrays},
    stored::*,
};
use coral_plan_schema::data::{LinearWire, VarWire, ViewWire};
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::program::{ProgramPlaceWire, ProgramResultWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use facts::{asks_all, SlotWords};
#[cfg(verus_keep_ghost)]
use facts::{has_both, lemma_kv_rows, live};
use flat::is_param;
#[cfg(verus_keep_ghost)]
use flat::{lemma_param, lemma_simple, param_sum};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides
use step::find_step;
#[cfg(verus_keep_ghost)]
use step::*;
#[cfg(verus_keep_ghost)]
use called::*;
#[cfg(verus_keep_ghost)]
use itself::*;
use view::PoolBytes;
#[cfg(verus_keep_ghost)]
use view::{is_half, is_of, lemma_point_at_slot, word_there};

pub(crate) mod called;
pub(crate) mod called_windowed;
pub mod facts;
pub mod flat;
pub(crate) mod itself;
pub(crate) mod step;
pub mod view;

verus! {

// ---------------------------------------------------------------- What is found
/// A pool that the module leaves, and what is stored there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PoolSeen {
    /// Where the pool and the slots lie, and the sizes.
    pub bytes: PoolBytes,
    /// The format of the numbers whose bits the pool has.
    pub format: Element,
    /// How many rows the program stores, and how many words the table has.
    pub rows: u64,
    /// How many words the table has.
    pub words: u64,
    /// The pool as it came in: which argument, and the module's value.
    pub pool: (usize, Val),
    /// The table: which argument, and the module's value.
    pub table: (usize, Val),
    /// The number of the note that says what is stored.
    pub note: usize,
    /// The module's values of the slots, the keys and the values, as the note has them, a row an
    /// item: for a store of ours the bits of the keys and of the values, for a pinned kernel that
    /// stores them the numbers, and the table of the slots whole.
    pub slots: Val,
    /// The keys.
    pub keys: Val,
    /// The values.
    pub values: Val,
}

impl PoolSeen {
    /// The arrays, for what the proofs of a store say.
    pub(crate) open spec fn at(self, t: Ty) -> StoredRows {
        StoredRows {
            pool: self.bytes.at.array(),
            t,
            format: self.format,
            table: self.bytes.slots.table.array(),
            words: self.words,
            rows: self.rows,
            pages: param_sum(self.bytes.slots.pages),
        }
    }

    /// The store that it is, as result `g`. Of a pinned kernel's the rows are what it left of each,
    /// at the first words of the table.
    pub(crate) open spec fn store(
        self,
        notes: Seq<LoweringNote>,
        f: ModuleValues,
        left: Left<'_>,
        g: int,
    ) -> PoolStore {
        let at = self.at(Ty { element: left.array.element, shape: left.array.shape@ });
        let note = notes[self.note as int];
        let words = Ty { element: at.table.element, shape: seq![self.words] };
        let kept = if note.stores_itself() {
            StoreArrays {
                pool: (f.m)(self.pool.1),
                slots: first_words(
                    input(self.table.1.0 as int, words),
                    words.element,
                    self.words,
                    self.rows,
                ),
                keys: halves_left(note, f, left.chip as int).0,
                values: halves_left(note, f, left.chip as int).1,
            }
        } else {
            StoreArrays {
                pool: (f.m)(self.pool.1),
                slots: (f.m)(self.slots),
                keys: (f.m)(self.keys),
                values: (f.m)(self.values),
            }
        };
        PoolStore {
            at,
            chip: left.chip as int,
            result: g,
            pool: (self.pool.0 as int, self.pool.1.0 as int),
            table: (self.table.0 as int, self.table.1.0 as int),
            kept,
        }
    }

    /// It is what this note says of the pool `value`.
    pub(crate) open spec fn is_of_note(self, note: LoweringNote, value: Val) -> bool {
        match note {
            LoweringNote::Stored { rows, pool, slots, keys, values, value: left } => {
                &&& rows == self.rows && pool == self.pool.1 && slots == self.slots
                &&& keys == self.keys && values == self.values && left == value
            },
            LoweringNote::StoredAndAttended { .. } | LoweringNote::StoredWindowed(_) => {
                let v = note.storing_vals();
                v.keys == self.keys && v.values == self.values && v.left == value
            },
            _ => false,
        }
    }
}

/// **What a store has to have**: the program has it there, the launch's pointers are to it, and
/// the contract asks the three facts of the slots, of no more rows and pages than there are.
#[verifier::opaque]
pub(crate) open spec fn store_is(p: Program, k: KernelContract, s: PoolStore) -> bool {
    &&& store_lies(p, s) && points_at(p, k, s)
    &&& slots_said(k, s.at) && launch_fits(k, s.at)
}

/// **And the rows are left there**, in each reading in which the kernel of the note, if it names
/// one, keeps to its statement.
#[verifier::opaque]
pub(crate) open spec fn pool_left(
    p: Program,
    k: KernelContract,
    s: PoolStore,
    note: LoweringNote,
) -> bool {
    forall|rd: ByteReading| #[trigger] note.asks(rd) ==> leaves_rows(p, rd, k, s)
}

/// In this run the row `at` = (half, row), if it is a live one, reads back as the numbers that the
/// kernel was given of it.
pub(crate) open spec fn comes_as_given(
    (p, rd, k): (Program, ByteReading, KernelContract),
    s: PoolStore,
    given: (HloMeaning, HloMeaning),
    run: (Args, Mem, bool, RunsOwn),
    at: (int, int),
) -> bool {
    let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
    let (from, kept) = if at.0 == 0 {
        (given.0, s.kept.keys)
    } else {
        (given.1, s.kept.values)
    };
    launched(p, k, run.0, run.1) && run.2 && 0 <= at.0 < 2 && 0 <= at.1 < live_rows(k, run.1, run.0)
        ==> reads_back(w, from, kept, (s.chip, at.1)) && from(w).ty.shape[1] == s.at.long()
}

/// **What a pinned kernel left of the live rows reads back as the numbers that it was given**,
/// wherever the kernel of the note keeps to its statement.
#[verifier::opaque]
pub(crate) open spec fn numbers_left(
    p: Program,
    k: KernelContract,
    s: PoolStore,
    given: (HloMeaning, HloMeaning),
    note: LoweringNote,
) -> bool {
    forall|rd: ByteReading, run: (Args, Mem, bool, RunsOwn), at: (int, int)|
        note.asks(rd) ==> #[trigger] comes_as_given((p, rd, k), s, given, run, at)
}

// ---------------------------------------------------------------- The numbers of a launch
/// The contract's facts say of each launch that it has the two numbers, no more live rows than
/// `rows`, and from 0 to `pages` live pages.
#[verifier::opaque]
pub(crate) open spec fn numbers_fit(
    facts: Seq<MemAssert>,
    s: SlotWords,
    rows: int,
    pages: int,
) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        ints_hold(facts, m, args) ==> {
            &&& has_both(s, args) && args.ints[ParamId(s.rows as nat)] <= rows
            &&& 0 <= args.ints[ParamId(s.pages as nat)] <= pages
        }
}

/// The sum `times` times number `p` of the launch.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn so_many(p: u64, times: i64) -> (r: LinearWire)
    ensures
        r.constant == 0 && r.stride_terms@.len() == 0 && r.terms@.len() == 1 && r.terms@[0].0
            == times && r.terms@[0].1 == VarWire::Param(ParamIxWire(p)),
{
    let mut terms: Vec<(i64, VarWire)> = Vec::new();
    terms.push((times, VarWire::Param(ParamIxWire(p))));
    LinearWire { constant: 0, terms, stride_terms: Vec::new() }
}

/// Its value.
proof fn lemma_so_many(l: LinearWire, p: u64, args: Args, pt: Point)
    requires
        l.constant == 0 && l.stride_terms@.len() == 0 && l.terms@.len() == 1 && l.terms@[0].1
            == VarWire::Param(ParamIxWire(p)),
    ensures
        eval_linear(args, pt, read_linear(l)) == if args.ints.contains_key(ParamId(p as nat)) {
            Some(l.terms@[0].0 * args.ints[ParamId(p as nat)])
        } else {
            None
        },
{
    let ts = read_linear(l).terms;
    assert(ts.len() == 1 && ts[0] == (l.terms@[0].0 as int, Var::Param(ParamId(p as nat))));
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
}

/// Whether the facts keep the live rows and pages inside the arrays.
pub(crate) fn check_numbers(asked: Asked<'_>, s: &SlotWords, rows: u64, pages: u64) -> (r: bool)
    ensures
        r ==> numbers_fit(read_asserts(asked.facts@), *s, rows as int, pages as int),
{
    let (one, all, least) = (so_many(s.rows, 1), so_many(s.pages, 1), so_many(s.pages, -1));
    let (Some(a), Some(b), Some(c)) = (
        most_said(asked.facts, &one),
        most_said(asked.facts, &all),
        most_said(asked.facts, &least),
    ) else {
        return false;
    };
    if a < 0 || a as u64 > rows || b < 0 || b as u64 > pages || c > 0 {
        return false;
    }
    proof {
        let facts = read_asserts(asked.facts@);
        assert forall|m: Mem, args: Args| #[trigger] ints_hold(facts, m, args) implies {
            &&& has_both(*s, args) && args.ints[ParamId(s.rows as nat)] <= rows
            &&& 0 <= args.ints[ParamId(s.pages as nat)] <= pages
        } by {
            let pt: Point = Seq::empty();
            lemma_so_many(one, s.rows, args, pt);
            lemma_so_many(all, s.pages, args, pt);
            lemma_so_many(least, s.pages, args, pt);
            lemma_simple(one.terms@[0].0 as int, args.ints[ParamId(s.rows as nat)]);
            lemma_simple(all.terms@[0].0 as int, args.ints[ParamId(s.pages as nat)]);
            lemma_simple(least.terms@[0].0 as int, args.ints[ParamId(s.pages as nat)]);
            reveal(at_most);
            assert(eval_linear(args, pt, read_linear(one)) is Some);
            assert(eval_linear(args, pt, read_linear(all)) is Some);
            assert(eval_linear(args, pt, read_linear(least)) is Some);
        }
        reveal(numbers_fit);
    }
    true
}

/// The unit's items are the live rows.
pub(crate) proof fn lemma_items(k: KernelContract, s: SlotWords, m: Mem, args: Args)
    requires
        k.items.words.len() == 0 && k.items.linear == param_sum(s.rows),
        args.ints.contains_key(ParamId(s.rows as nat)),
    ensures
        item_count(m, args, k) == args.ints[ParamId(s.rows as nat)],
        live_rows(k, m, args) == live(s, args),
{
    lemma_param(s.rows, args, Seq::empty());
    reveal_with_fuel(sum_words, 1);
}

/// **So the contract says of the store what `proofs/stored.rs` asks of it.**
pub(crate) proof fn lemma_store_said(k: KernelContract, s: SlotWords, at: StoredRows)
    requires
        ({
            let facts = k.events[0].int_pre;
            &&& facts::in_live_pages(s, facts) && facts::all_apart(s, facts)
            &&& facts::past_negative(s, facts, at.rows as int)
            &&& numbers_fit(facts, s, at.rows as int, at.t.shape[0] as int)
        }),
        k.items.words.len() == 0 && k.items.linear == param_sum(s.rows),
        at.table == s.table.array() && at.pages == param_sum(s.pages) && at.t.shape[1]
            == s.positions,
    ensures
        slots_said(k, at) && launch_fits(k, at),
{
    let facts = k.events[0].int_pre;
    assert forall|m: Mem, args: Args| #[trigger] ints_hold(facts, m, args) implies kv_rows_hold(
        at,
        m,
        args,
        live_rows(k, m, args),
    ) && live_fits(at, args, live_rows(k, m, args)) by {
        assert(has_both(s, args) && args.ints[ParamId(s.rows as nat)] <= at.rows && 0
            <= args.ints[ParamId(s.pages as nat)] <= at.t.shape[0]) by {
            reveal(numbers_fit);
        }
        lemma_items(k, s, m, args);
        lemma_kv_rows(s, facts, at, m, args);
        lemma_param(s.pages, args, Seq::empty());
        reveal(live_fits);
    }
    reveal(slots_said);
    reveal(launch_fits);
}

// ---------------------------------------------------------------- The program's half
/// The note that says what value `v` has stored, if there is one.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
pub(crate) fn stored_by(notes: &Vec<LoweringNote>, v: Val) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> n < notes@.len() && (notes@[n as int] matches LoweringNote::Stored {
            value,
            ..
        } && value == v),
{
    let mut n = 0;
    while n < notes.len()
        invariant
            n <= notes.len(),
        decreases notes.len() - n,
    {
        if let LoweringNote::Stored { value, .. } = &notes[n] {
            if value.0 == v.0 {
                return Some(n);
            }
        }
        n += 1;
    }
    None
}

/// The table whose first `rows` words `v` is: the module's value of the whole one.
fn table_of(steps: &Steps<'_>, v: Val) -> (r: Option<Val>)
    requires
        steps.right(),
    ensures
        r matches Some(x) ==> x == v || (steps.values().has(v) && exists|from: Seq<u64>|
            from.len() == 1 && from[0] == 0 && (steps.values().m)(v) == #[trigger] means::slice(
                from,
                (steps.values().m)(x),
                steps.values().ty(v),
            )),
{
    match steps.maker(v) {
        None => Some(v),
        Some((Operation::Slice { from, to: _ }, x)) => {
            if x.len() != 1 || from.len() != 1 || from[0] != 0 {
                return None;
            }
            proof {
                let f = steps.values();
                reveal(result);
                assert((f.m)(v) =~= means::slice(from@, (f.m)(x@[0]), f.ty(v)));
            }
            Some(x[0])
        },
        _ => None,
    }
}

/// Whether no result is written over argument `t`.
pub(crate) fn is_read_alone(module: &Module, t: usize) -> (r: bool)
    ensures
        r ==> forall|g: int|
            0 <= g < module.program().gives.len() ==> (#[trigger] module.program().gives[g]).into
                != ResultPlace::InPlace(t as int),
{
    let mut g = 0;
    while g < module.gives.len()
        invariant
            g <= module.gives.len(),
            forall|h: int|
                0 <= h < g ==> (#[trigger] module.program().gives[h]).into != ResultPlace::InPlace(
                    t as int,
                ),
        decreases module.gives.len() - g,
    {
        proof {
            assert(module.program().gives[g as int] == given_of(module.gives@[g as int]));
        }
        if let ProgramResultWire::InPlace(own) = &module.gives[g].into {
            if *own as usize == t {
                return false;
            }
        }
        g += 1;
    }
    true
}

/// The table of a store, where the program takes it.
#[derive(Clone, Copy)]
pub(crate) struct TableSeen {
    /// Which argument.
    pub take: usize,
    /// The module's value for it.
    pub value: Val,
    /// Its words, and how many of them the program takes.
    pub words: u64,
    /// Where it lies.
    pub at: Lies,
}

/// Whether input `v` of the text is argument `t` on every chip of the run.
pub(crate) fn is_on_every_chip(module: &Module, steps: &Steps<'_>, v: Val, t: usize) -> (r: bool)
    requires
        steps.right() && steps.it() == *module,
        t < module.program().takes.len(),
    ensures
        r ==> forall|c: int|
            0 <= c < module.program().chips ==> #[trigger] is_argument(
                module.program(),
                (t as int, v.0 as int),
                module.program().takes[t as int].array.ty,
                c,
            ),
{
    let mut c: u64 = 0;
    while c < module.chips
        invariant
            c <= module.chips && steps.right() && steps.it() == *module,
            forall|d: int|
                0 <= d < c ==> #[trigger] is_argument(
                    module.program(),
                    (t as int, v.0 as int),
                    module.program().takes[t as int].array.ty,
                    d,
                ),
        decreases module.chips - c,
    {
        match steps.argument(v, c) {
            Some(own) => if own != t {
                return false;
            },
            None => return false,
        }
        c += 1;
    }
    true
}

/// The table is an argument of so many words, no fewer than `rows`, the same input on every chip,
/// and no result is written over it. A store may promise the compiler that no two rows go to one
/// place, and that has to be true on each chip.
pub(crate) open spec fn is_whole_table(
    p: Program,
    l: Launch,
    t: TableSeen,
    rows: u64,
    chip: int,
) -> bool {
    let ty = Ty { element: t.at.element, shape: seq![t.words] };
    &&& is_argument(p, (t.take as int, t.value.0 as int), ty, chip) && rows <= t.words
    &&& forall|c: int|
        0 <= c < p.chips ==> #[trigger] is_argument(p, (t.take as int, t.value.0 as int), ty, c)
    &&& (t.at.element is I32 || t.at.element is I64)
    &&& points_to(l, p.takes[t.take as int].slot, t.at.array())
    &&& forall|g: int|
        0 <= g < p.gives.len() ==> (#[trigger] p.gives[g]).into != ResultPlace::InPlace(
            t.take as int,
        )
}

/// What the first `rows` words of the table are, as a value.
pub(crate) open spec fn first_of(t: TableSeen, rows: u64) -> HloMeaning {
    first_words(
        input(t.value.0 as int, Ty { element: t.at.element, shape: seq![t.words] }),
        t.at.element,
        t.words,
        rows,
    )
}

/// Such a table, of which value `slots` is the first `rows` words.
#[verifier::opaque]
pub(crate) open spec fn is_table(
    p: Program,
    l: Launch,
    f: ModuleValues,
    t: TableSeen,
    slots: Val,
    rows: u64,
    chip: int,
) -> bool {
    is_whole_table(p, l, t, rows, chip) && (f.m)(slots) == first_of(t, rows)
}

/// **The table that input `value` is**, of `rows` words at least.
pub(crate) fn find_whole_table(
    asked: Asked<'_>,
    (module, steps): (&Module, &Steps<'_>),
    chip: u64,
    value: Val,
    rows: u64,
) -> (r: Result<TableSeen, No>)
    requires
        steps.right() && steps.it() == *module,
    ensures
        r matches Ok(t) ==> t.value == value && (steps.values().m)(value) == input(
            value.0 as int,
            Ty { element: t.at.element, shape: seq![t.words] },
        ) && is_whole_table(module.program(), read_launch(*asked.launch), t, rows, chip as int),
{
    let other = "slots that are not the first words of a table";
    let Some(take) = steps.argument(value, chip) else {
        return Err(other);
    };
    if take >= module.takes.len() {
        return Err(other);
    }
    let array = &module.takes[take].array;
    if array.shape.len() != 1 || !matches!(array.element, Element::I32 | Element::I64) {
        return Err("a table of slots that is no row of index words");
    }
    let words = array.shape[0];
    if words < rows {
        return Err(other);
    }
    if !is_read_alone(module, take) {
        return Err("a table of slots that the program writes");
    }
    if !is_on_every_chip(module, steps, value, take) {
        return Err("a table of slots that is not every chip's");
    }
    let (buffer, first) = asked.pointer(module.takes[take].slot)?;
    let t = TableSeen { take, value, words, at: Lies { buffer, first, element: array.element } };
    proof {
        let p = module.program();
        assert(p.takes[take as int] == taken_of(module.takes@[take as int]));
        let ty = Ty { element: array.element, shape: seq![words] };
        assert(array.shape@ =~= seq![words]);
        assert(p.takes[take as int].array.ty == ty);
        assert((steps.values().m)(value) == input(value.0 as int, ty));
        assert(points_to(
            read_launch(*asked.launch),
            p.takes[take as int].slot,
            array_at(buffer, first, array.element),
        ));
    }
    Ok(t)
}

/// A slice from a list of one 0 is the slice from `sliced_from(1, 0, 0)`.
proof fn lemma_cut_from_first(out: HloMeaning, x: HloMeaning, ty: Ty)
    requires
        exists|from: Seq<u64>|
            from.len() == 1 && from[0] == 0 && out == #[trigger] means::slice(from, x, ty),
    ensures
        out == means::slice(crate::builder::sliced_from(1, 0, 0), x, ty),
{
    let from = choose|from: Seq<u64>|
        from.len() == 1 && from[0] == 0 && out == #[trigger] means::slice(from, x, ty);
    assert(from =~= crate::builder::sliced_from(1, 0, 0));
}

/// The table that value `slots` of `rows` words is of.
pub(crate) fn find_table(
    asked: Asked<'_>,
    (module, steps): (&Module, &Steps<'_>),
    chip: u64,
    slots: Val,
    rows: u64,
) -> (r: Result<TableSeen, No>)
    requires
        steps.right() && steps.it() == *module,
        steps.values().ty(slots).shape == seq![rows],
    ensures
        r matches Ok(t) ==> is_table(
            module.program(),
            read_launch(*asked.launch),
            steps.values(),
            t,
            slots,
            rows,
            chip as int,
        ),
{
    let other = "slots that are not the first words of a table";
    let Some(value) = table_of(steps, slots) else {
        return Err(other);
    };
    let t = find_whole_table(asked, (module, steps), chip, value, rows)?;
    let whole = value.0 == slots.0;
    if (t.words == rows) != whole {
        return Err(other);
    }
    let Some(own) = steps.ty(slots) else {
        return Err(other);
    };
    if !same_element(own.element, t.at.element) {
        return Err("slots of another type than their table");
    }
    proof {
        let f = steps.values();
        assert((f.m)(slots) == first_of(t, rows)) by {
            if !whole {
                lemma_cut_from_first((f.m)(slots), (f.m)(value), f.ty(slots));
                assert(f.ty(slots) == (Ty { element: t.at.element, shape: seq![rows] }));
            }
        }
        reveal(is_table);
    }
    Ok(t)
}

/// Result `left` is what a store of ours made of the pool, by its note, with the slots of table
/// `t`.
spec fn is_own_store(
    (module, steps, k): (Module, &Steps<'_>, KernelContract),
    left: Left<'_>,
    notes: Seq<LoweringNote>,
    (seen, t): (PoolSeen, TableSeen),
) -> bool {
    let (p, f) = (module.program(), steps.values());
    &&& left.array.place is OnChip || left.array.place is Whole && module.chips == 1
    &&& left.over == Some(seen.pool.0) && seen.pool.0 < p.takes.len()
    &&& is_argument(
        p,
        (seen.pool.0 as int, seen.pool.1.0 as int),
        p.takes[seen.pool.0 as int].array.ty,
        left.chip as int,
    )
    &&& (f.m)(seen.pool.1) == input(seen.pool.1.0 as int, p.takes[seen.pool.0 as int].array.ty)
    &&& seen.note < notes.len() && notes[seen.note as int] == (LoweringNote::Stored {
        rows: seen.rows,
        pool: seen.pool.1,
        slots: seen.slots,
        keys: seen.keys,
        values: seen.values,
        value: left.value,
    })
    &&& is_table(p, launch_of(k), f, t, seen.slots, seen.rows, left.chip as int)
    &&& seen.table == (t.take, t.value) && seen.words == t.words && seen.bytes.slots.table == t.at
    &&& seen.bytes.at == (Lies {
        buffer: left.buffer,
        first: left.first,
        element: left.array.element,
    })
    &&& float_format(seen.format) && width(seen.format) == width(left.array.element)
}

/// **From the note and the arrays to the store that the program has.**
proof fn lemma_store_there(
    module: Module,
    steps: &Steps<'_>,
    k: KernelContract,
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    seen: PoolSeen,
    t: TableSeen,
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_own_store((module, steps, k), left, notes, (seen, t)),
    ensures
        store_lies(module.program(), seen.store(notes, steps.values(), left, g)),
        points_at(module.program(), k, seen.store(notes, steps.values(), left, g)),
        outputs_store(module.program(), seen.store(notes, steps.values(), left, g)),
        is_pool(Ty { element: left.array.element, shape: left.array.shape@ }),
{
    let (p, f) = (module.program(), steps.values());
    let s = seen.store(notes, f, left, g);
    let own = Ty { element: left.array.element, shape: left.array.shape@ };
    reveal(is_left);
    reveal(is_table);
    steps.lemma_right();
    lemma_right_gives_back(module);
    assert(goes_back(module.takes@, module.gives@, g));
    assert(p.gives[g] == given_of(module.gives@[g]));
    assert(p.takes[seen.pool.0 as int] == taken_of(module.takes@[seen.pool.0 as int]));
    assert(p.takes[seen.pool.0 as int].array.ty == own);
    assert(is_pool(own) && stores(own, seen.rows, s.kept, (f.m)(left.value)) && seen.rows
        <= u64::MAX) by {
        let n = notes[seen.note as int];
        assert(n.holds(f)) by {
            reveal(all_hold);
        }
        reveal(LoweringNote::holds);
        assert(f.ty(left.value) == f.ty(seen.pool.1));
        assert(f.ty(left.value) == own);
    }
    assert(s.at.typed()) by {
        reveal(StoredRows::typed);
    }
    assert(lies_alone(p, g, s.chip) && lies_on(p.gives[g].array, s.chip)) by {
        lemma_result_on(module, steps.kept_types(), launch_of(k), g, left);
    }
    assert forall|v: int|
        0 <= v < p.outputs.len() && v < those_on(given_arrays(p), s.chip).len()
            && #[trigger] those_on(given_arrays(p), s.chip)[v] == s.result implies stores(
        s.at.t,
        s.at.rows,
        s.kept,
        p.outputs[v],
    ) by {
        assert(lies_on(p.gives[g].array, s.chip));
        assert(module.outputs@[v] == left.value);
        assert(p.outputs[v] == module.m(module.outputs@[v]));
    }
    reveal(store_lies);
    reveal(outputs_store);
    reveal(points_at);
}

/// So the store is there, and the pool that it leaves has the rows.
proof fn lemma_own_store(
    (module, steps, k): (Module, &Steps<'_>, KernelContract),
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    (seen, t): (PoolSeen, TableSeen),
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_own_store((module, steps, k), left, notes, (seen, t)),
        ({
            let own = Ty { element: left.array.element, shape: left.array.shape@ };
            slots_said(k, seen.at(own)) && launch_fits(k, seen.at(own)) && is_of(
                seen.bytes,
                seen.at(own),
            )
        }),
    ensures
        ({
            let (p, s) = (module.program(), seen.store(notes, steps.values(), left, g));
            &&& store_is(p, k, s) && is_of(seen.bytes, s.at)
            &&& pool_left(p, k, s, notes[seen.note as int])
        }),
{
    let (p, s) = (module.program(), seen.store(notes, steps.values(), left, g));
    lemma_store_there(module, steps, k, (left, g), notes, seen, t);
    reveal(store_is);
    reveal(pool_left);
    assert forall|rd: ByteReading| #[trigger] notes[seen.note as int].asks(rd) implies leaves_rows(
        p,
        rd,
        k,
        s,
    ) by {
        lemma_store_leaves(p, rd, k, s);
    }
}

/// Result `left` is what the pinned kernel of a note gave back of the pool, in the step `x`.
spec fn is_called_store(
    (module, steps, k): (Module, &Steps<'_>, KernelContract),
    left: Left<'_>,
    notes: Seq<LoweringNote>,
    (seen, x): (PoolSeen, StepSeen),
) -> bool {
    let (p, f, note) = (module.program(), steps.values(), notes[seen.note as int]);
    &&& left.array.place is OnChip || left.array.place is Whole && module.chips == 1
    &&& seen.note < notes.len() && left.over == Some(seen.pool.0)
    &&& note.stores_itself() && seen.is_of_note(note, left.value)
    &&& is_step_of(x, note) && step_found(p, k, f, x, left.chip as int)
    &&& seen.bytes.at == x.pool.at && seen.bytes.slots == x.words() && seen.bytes.long == x.dim
    &&& seen.format is Bf16 && seen.rows == x.rows && seen.words == x.slots.words
    &&& seen.pool == (x.pool.take, x.pool.value) && seen.table == (x.slots.take, x.slots.value)
    &&& x.pool.at == (Lies { buffer: left.buffer, first: left.first, element: left.array.element })
}

/// The store that is imagined for it is there.
proof fn lemma_called_store(
    (module, steps, k): (Module, &Steps<'_>, KernelContract),
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    (seen, x): (PoolSeen, StepSeen),
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_called_store((module, steps, k), left, notes, (seen, x)),
    ensures
        ({
            let (p, f, note) = (module.program(), steps.values(), notes[seen.note as int]);
            let s = seen.store(notes, f, left, g);
            &&& left.chip < p.chips && note.holds(f) && lies_on(p.gives[g].array, s.chip)
            &&& Ty { element: left.array.element, shape: left.array.shape@ } == x.pool_ty()
            &&& s.at == x.at() && is_of(seen.bytes, s.at) && store_is(p, k, s)
            &&& s == x.store(f, (g, s.chip), halves_left(note, f, s.chip))
        }),
{
    let (p, f, note) = (module.program(), steps.values(), notes[seen.note as int]);
    let s = seen.store(notes, f, left, g);
    let own = Ty { element: left.array.element, shape: left.array.shape@ };
    let halves = halves_left(note, f, s.chip);
    reveal(is_left);
    steps.lemma_right();
    assert(note.holds(f)) by {
        reveal(all_hold);
    }
    lemma_storing_note(note, f);
    assert(own == x.pool_ty()) by {
        reveal(is_step_of);
        assert(f.ty(left.value) == own);
    }
    lemma_step_found(p, k, f, x, (g, s.chip), halves);
    assert(x.t.slots == x.slots.at) by {
        reveal(step_found);
    }
    assert(s.at == x.at());
    assert(s == x.store(f, (g, s.chip), halves));
    assert(is_of(seen.bytes, s.at)) by {
        reveal(is_step_of);
    }
    assert(lies_alone(p, g, s.chip) && lies_on(p.gives[g].array, s.chip)) by {
        lemma_result_on(module, steps.kept_types(), launch_of(k), g, left);
    }
    assert(p.gives[g] == given_of(module.gives@[g]));
    assert(f.ty(x.pool.value) == x.pool_ty()) by {
        reveal(is_step_of);
    }
    assert(store_lies(p, s) && points_at(p, k, s)) by {
        reveal(step_found);
        reveal(is_taken);
        reveal(store_lies);
        reveal(points_at);
    }
    assert(store_is(p, k, s)) by {
        reveal(store_is);
    }
}

/// **The same of a pinned kernel that stores the rows itself**, from the step that its note has.
proof fn lemma_called_there(
    (module, steps, k): (Module, &Steps<'_>, KernelContract),
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    (seen, x): (PoolSeen, StepSeen),
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_called_store((module, steps, k), left, notes, (seen, x)),
    ensures
        ({
            let (p, f) = (module.program(), steps.values());
            let own = Ty { element: left.array.element, shape: left.array.shape@ };
            let s = seen.store(notes, f, left, g);
            &&& own == x.pool_ty() && s.at == x.at() && is_of(seen.bytes, s.at)
            &&& store_is(p, k, s) && pool_left(p, k, s, notes[seen.note as int])
            &&& numbers_left(
                p,
                k,
                s,
                ((f.m)(seen.keys), (f.m)(seen.values)),
                notes[seen.note as int],
            )
        }),
{
    let (p, f, note) = (module.program(), steps.values(), notes[seen.note as int]);
    let s = seen.store(notes, f, left, g);
    lemma_called_store((module, steps, k), (left, g), notes, (seen, x));
    reveal(is_left);
    steps.lemma_right();
    assert forall|v: int|
        0 <= v < p.outputs.len() && v < those_on(given_arrays(p), s.chip).len()
            && #[trigger] those_on(given_arrays(p), s.chip)[v] == s.result implies p.outputs[v] == (
    f.m)(left.value) by {
        assert(module.outputs@[v] == left.value);
        assert(p.outputs[v] == module.m(module.outputs@[v]));
    }
    lemma_called_pool((p, k), f, (note, x), s);
    lemma_called_held((p, k), f, (note, x), s);
}

/// The pool that comes back has the rows, wherever the kernel keeps to its statement.
proof fn lemma_called_pool(
    (p, k): (Program, KernelContract),
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    s: PoolStore,
)
    requires
        step_found(p, k, f, x, s.chip) && is_step_of(x, note) && 0 <= s.chip < p.chips,
        note.holds(f) && note.stores_itself(),
        s == x.store(f, (s.result, s.chip), halves_left(note, f, s.chip)),
        forall|v: int|
            0 <= v < p.outputs.len() && v < those_on(given_arrays(p), s.chip).len()
                && #[trigger] those_on(given_arrays(p), s.chip)[v] == s.result ==> (p.outputs[v]
                == (f.m)(note.storing_vals().left)),
    ensures
        pool_left(p, k, s, note),
{
    assert forall|rd: ByteReading| #[trigger] note.asks(rd) implies leaves_rows(p, rd, k, s) by {
        reveal(leaves_rows);
        assert forall|run: (Args, Mem, bool, RunsOwn), v: int, i: PoolElement|
            launched(p, k, run.0, run.1) && inside(s.at.t.shape, i.index()) && 0 <= v
                < p.outputs.len() && v < those_on(given_arrays(p), s.chip).len() && those_on(
                given_arrays(p),
                s.chip,
            )[v] == s.result implies #[trigger] stored_at(
            s.at.t,
            s.at.rows,
            s.kept,
            p.outputs[v],
            world(p, rd, launch_of(k), run.0, run.1, run.2, run.3),
            s.chip,
            i,
        ) by {
            lemma_called_leaves((p, rd, k), f, (note, x), (s.result, s.chip), run, i);
        }
    }
    reveal(pool_left);
}

/// And a live row's numbers come back as the kernel was given them.
proof fn lemma_called_held(
    (p, k): (Program, KernelContract),
    f: ModuleValues,
    (note, x): (LoweringNote, StepSeen),
    s: PoolStore,
)
    requires
        step_found(p, k, f, x, s.chip) && is_step_of(x, note) && 0 <= s.chip < p.chips,
        note.holds(f) && note.stores_itself(),
        s == x.store(f, (s.result, s.chip), halves_left(note, f, s.chip)),
    ensures
        ({
            let a = given_in(note, f).1;
            numbers_left(p, k, s, (a.keys, a.values), note)
        }),
{
    let a = given_in(note, f).1;
    let given = (a.keys, a.values);
    assert(s.at.long() == x.dim) by {
        reveal(is_step_of);
    }
    assert forall|rd: ByteReading, run: (Args, Mem, bool, RunsOwn), at: (int, int)|
        note.asks(rd) implies #[trigger] comes_as_given((p, rd, k), s, given, run, at) by {
        if launched(p, k, run.0, run.1) && run.2 && 0 <= at.0 < 2 && 0 <= at.1 < live_rows(
            k,
            run.1,
            run.0,
        ) {
            lemma_called_numbers((p, rd, k), f, (note, x), (s.result, s.chip), run, at);
        }
    }
    reveal(numbers_left);
}

/// A result lies on the chip that has it, and on no other.
pub(crate) proof fn lemma_result_on(
    module: Module,
    types: Seq<crate::ir::Type>,
    l: Launch,
    g: int,
    left: Left<'_>,
)
    requires
        is_left(module, types, l, g, left),
        left.array.place is OnChip || left.array.place is Whole && module.chips == 1,
        module.right(),
    ensures
        lies_alone(module.program(), g, left.chip as int),
{
    let (p, w) = (module.program(), arbitrary::<RunStart>());
    reveal(is_left);
    assert(p.gives[g] == given_of(module.gives@[g]));
    let arrays = given_arrays(p);
    assert(arrays =~= arrays_given(module.gives@));
    let c = match p.gives[g].array.place {
        ChipPlace::On(c) => c,
        _ => 0,
    };
    reveal(Module::right);
    assert(module.right_in(w));
    reveal(Module::right_in);
    reveal(border_is);
    assert(0 <= c < module.chips) by {
        reveal(all_fit);
        assert(fits_mesh(arrays[g], module.chips as int));
    }
    lemma_those_on(arrays, c);
    assert(lies_on(arrays[g], c));
    let v = choose|v: int| 0 <= v < those_on(arrays, c).len() && those_on(arrays, c)[v] == g;
    assert(module.outputs@.len() == those_on(arrays, c).len()) by {
        reveal(types_on_all);
        reveal(own_types_are);
        assert(own_types_are(arrays, c, module.outputs@.map_values(|v: Val| module.m(v)(w).ty)));
    }
    assert(those_on(given_arrays(p), c)[v] == g);
}

// ---------------------------------------------------------------- The check of a pool
/// The format of the numbers that a pool of such integers has.
fn format_in(e: Element) -> (r: Option<Element>)
    ensures
        r matches Some(f) ==> float_format(f) && width(f) == width(e),
{
    match e {
        Element::U16 => Some(Element::Bf16),
        Element::U32 => Some(Element::F32),
        _ => None,
    }
}

/// The numbers of the launch that the pages of a store are counted by: the fourth bound of a view
/// that is written there.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn pages_of(writes: &Vec<ViewWire>, buffer: u64) -> Option<u64> {
    let mut n = 0;
    while n < writes.len()
        decreases writes.len() - n,
    {
        let w = &writes[n];
        if w.cells.len() == 1 && w.cells[0].buffer.0 == buffer && w.bounds.len() == 5 {
            return is_param(&w.bounds[3]);
        }
        n += 1;
    }
    None
}

/// The pool that result `left` is, if a store of ours left it: by a note of its own, and of whose
/// slots the contract asks what a store needs.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn find_stored(
    asked: Asked<'_>,
    (module, steps, notes): (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
) -> (r: Result<PoolSeen, No>)
    requires
        steps.right() && steps.it() == *module && all_hold(notes@, steps.values()),
        asked.right(),
    ensures
        r is Ok ==> left.array.shape@.len() == 5,
        r matches Ok(seen) ==> notes@[seen.note as int].stores_itself() ==> seen.format is Bf16
            && left.array.element is U16,
        r matches Ok(seen) ==> {
            let k = read_contract(*asked.contract);
            let own = Ty { element: left.array.element, shape: left.array.shape@ };
            &&& seen.note < notes@.len() && seen.is_of_note(notes@[seen.note as int], left.value)
            &&& forall|g: int| #[trigger]
                is_left(*module, steps.kept_types(), launch_of(k), g, *left) ==> {
                    let s = seen.store(notes@, steps.values(), *left, g);
                    &&& store_is(module.program(), k, s) && is_of(seen.bytes, seen.at(own))
                    &&& pool_left(module.program(), k, s, notes@[seen.note as int])
                    &&& notes@[seen.note as int].stores_itself() ==> numbers_left(
                        module.program(),
                        k,
                        s,
                        ((steps.values().m)(seen.keys), (steps.values().m)(seen.values)),
                        notes@[seen.note as int],
                    )
                }
            &&& k.items.words.len() == 0 && k.items.linear == param_sum(seen.bytes.slots.rows)
            &&& numbers_fit(
                k.events[0].int_pre,
                seen.bytes.slots,
                seen.rows as int,
                left.array.shape@[0] as int,
            )
            &&& facts::in_live_pages(seen.bytes.slots, k.events[0].int_pre)
        },
{
    let Some(note) = stored_by(notes, left.value) else {
        return Err("a result that no note calls a pool with its rows stored");
    };
    let LoweringNote::Stored { rows, pool, slots, keys, values, value: _ } = &notes[note] else {
        return Err("a result that no note calls a pool with its rows stored");
    };
    let (rows, pool, slots, keys, values) = (*rows, *pool, *slots, *keys, *values);
    let array = left.array;
    let alone = match &array.place {
        ProgramPlaceWire::OnChip(_) => true,
        ProgramPlaceWire::Whole => module.chips == 1,
        ProgramPlaceWire::Cut { .. } => false,
    };
    if !alone {
        return Err("a pool that several chips have");
    }
    let Some(take) = steps.argument(pool, left.chip) else {
        return Err("a pool that is no argument of the program");
    };
    let same = match left.over {
        Some(t) => t == take,
        None => false,
    };
    if !same || take >= module.takes.len() || array.shape.len() != 5 {
        return Err("a pool that does not come back where it was");
    }
    let Some(format) = format_in(array.element) else {
        return Err("a pool of no float's bits");
    };
    proof {
        // The note says of the slots that they are so many words.
        assert(notes@[note as int].holds(steps.values())) by {
            reveal(all_hold);
        }
        reveal(LoweringNote::holds);
    }
    let table = find_table(asked, (module, steps), left.chip, slots, rows)?;
    let items = &asked.contract.items;
    let (Some(live), Some(pages)) = (
        is_param(&items.linear),
        pages_of(writes, left.buffer.0),
    ) else {
        return Err("a store whose rows or pages no number of the launch counts");
    };
    let Some(long) = array.shape[3].checked_mul(array.shape[4]) else {
        return Err("a pool of more than 64 bits");
    };
    let own = SlotWords { table: table.at, rows: live, pages, positions: array.shape[1] };
    if !items.words.is_empty() || !check_numbers(asked, &own, rows, array.shape[0]) {
        return Err("more rows or pages than the store has, or a contract that does not say");
    }
    if !asks_all(&own, asked.facts, rows) {
        return Err("a contract that does not ask of the slots what a store needs");
    }
    let at = Lies { buffer: left.buffer, first: left.first, element: array.element };
    let seen = PoolSeen {
        bytes: PoolBytes { at, slots: own, long },
        format,
        rows,
        words: table.words,
        pool: (take, pool),
        table: (table.take, table.value),
        note,
        slots,
        keys,
        values,
    };
    proof {
        asked.lemma_reads();
        let k = read_contract(*asked.contract);
        let t = Ty { element: array.element, shape: array.shape@ };
        assert(k.items.words.len() == 0);
        lemma_store_said(k, own, seen.at(t));
        assert(is_own_store((*module, steps, k), *left, notes@, (seen, table)));
        assert(is_of(seen.bytes, seen.at(t)));
        assert forall|g: int| #[trigger]
            is_left(*module, steps.kept_types(), launch_of(k), g, *left) implies store_is(
            module.program(),
            k,
            seen.store(notes@, steps.values(), *left, g),
        ) && is_of(seen.bytes, seen.at(t)) && pool_left(
            module.program(),
            k,
            seen.store(notes@, steps.values(), *left, g),
            notes@[note as int],
        ) by {
            lemma_own_store((*module, steps, k), (*left, g), notes@, (seen, table));
        }
    }
    Ok(seen)
}

/// The note of the pinned kernel that gave the pool `v` back, if there is one.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
fn called_by(notes: &Vec<LoweringNote>, v: Val) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> n < notes@.len() && notes@[n as int].stores_itself()
            && notes@[n as int].storing_vals().left == v,
{
    let mut n = 0;
    while n < notes.len()
        invariant
            n <= notes.len(),
        decreases notes.len() - n,
    {
        if let Some((_, named)) = notes[n].storing() {
            if named.left.0 == v.0 {
                return Some(n);
            }
        }
        n += 1;
    }
    None
}

/// The pool that result `left` is, if the pinned kernel of note `note` gave it back.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn find_called(
    asked: Asked<'_>,
    (module, steps, notes): (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
    note: usize,
) -> (r: Result<PoolSeen, No>)
    requires
        steps.right() && steps.it() == *module && all_hold(notes@, steps.values()),
        asked.right() && note < notes@.len() && notes@[note as int].stores_itself(),
        notes@[note as int].storing_vals().left == left.value,
    ensures
        r is Ok ==> left.array.shape@.len() == 5,
        r matches Ok(seen) ==> notes@[seen.note as int].stores_itself() ==> seen.format is Bf16
            && left.array.element is U16,
        r matches Ok(seen) ==> {
            let k = read_contract(*asked.contract);
            let own = Ty { element: left.array.element, shape: left.array.shape@ };
            &&& seen.note < notes@.len() && seen.is_of_note(notes@[seen.note as int], left.value)
            &&& forall|g: int| #[trigger]
                is_left(*module, steps.kept_types(), launch_of(k), g, *left) ==> {
                    let s = seen.store(notes@, steps.values(), *left, g);
                    &&& store_is(module.program(), k, s) && is_of(seen.bytes, seen.at(own))
                    &&& pool_left(module.program(), k, s, notes@[seen.note as int])
                    &&& notes@[seen.note as int].stores_itself() ==> numbers_left(
                        module.program(),
                        k,
                        s,
                        ((steps.values().m)(seen.keys), (steps.values().m)(seen.values)),
                        notes@[seen.note as int],
                    )
                }
            &&& k.items.words.len() == 0 && k.items.linear == param_sum(seen.bytes.slots.rows)
            &&& numbers_fit(
                k.events[0].int_pre,
                seen.bytes.slots,
                seen.rows as int,
                left.array.shape@[0] as int,
            )
            &&& facts::in_live_pages(seen.bytes.slots, k.events[0].int_pre)
        },
{
    let array = left.array;
    let alone = match &array.place {
        ProgramPlaceWire::OnChip(_) => true,
        ProgramPlaceWire::Whole => module.chips == 1,
        ProgramPlaceWire::Cut { .. } => false,
    };
    if !alone {
        return Err("a pool that several chips have");
    }
    let Some((_, named)) = notes[note].storing() else {
        return Err("a result that no note calls a pool with its rows stored");
    };
    proof {
        reveal(all_hold);
        assert(notes@[note as int].holds(steps.values()));
    }
    let x = find_step(asked, (module, steps), writes, &notes[note], left.chip)?;
    let same = match left.over {
        Some(t) => t == x.pool.take,
        None => false,
    };
    if !matches!(array.element, Element::U16) {
        return Err("a pool of other integers than the pinned kernel's");
    }
    if !same || array.shape.len() != 5 || array.shape[0] != x.many || x.pool.at.buffer.0
        != left.buffer.0 || x.pool.at.first != left.first || !same_element(
        x.pool.at.element,
        array.element,
    ) {
        return Err("a pool that does not come back where it was");
    }
    let own = SlotWords { table: x.t.slots, rows: x.t.rows, pages: x.t.pages, positions: x.t.page };
    let seen = PoolSeen {
        bytes: PoolBytes { at: x.pool.at, slots: own, long: x.dim },
        format: Element::Bf16,
        rows: x.rows,
        words: x.slots.words,
        pool: (x.pool.take, x.pool.value),
        table: (x.slots.take, x.slots.value),
        note,
        slots: named.slots,
        keys: named.keys,
        values: named.values,
    };
    proof {
        asked.lemma_reads();
        let k = read_contract(*asked.contract);
        assert forall|g: int| #[trigger]
            is_left(*module, steps.kept_types(), launch_of(k), g, *left) implies {
            let s = seen.store(notes@, steps.values(), *left, g);
            let t = Ty { element: array.element, shape: array.shape@ };
            &&& store_is(module.program(), k, s) && is_of(seen.bytes, seen.at(t))
            &&& pool_left(module.program(), k, s, notes@[seen.note as int])
            &&& numbers_left(
                module.program(),
                k,
                s,
                ((steps.values().m)(seen.keys), (steps.values().m)(seen.values)),
                notes@[seen.note as int],
            )
        } by {
            lemma_called_there((*module, steps, k), (*left, g), notes@, (seen, x));
        }
        reveal(step_found);
    }
    Ok(seen)
}

/// **The pool that result `left` is**: one that the module has there with the step's rows stored,
/// by a store of our own or by the pinned kernel that attends over it.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn find_pool(
    asked: Asked<'_>,
    (module, steps, notes): (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
) -> (r: Result<PoolSeen, No>)
    requires
        steps.right() && steps.it() == *module && all_hold(notes@, steps.values()),
        asked.right(),
    ensures
        r is Ok ==> left.array.shape@.len() == 5,
        r matches Ok(seen) ==> notes@[seen.note as int].stores_itself() ==> seen.format is Bf16
            && left.array.element is U16,
        r matches Ok(seen) ==> {
            let k = read_contract(*asked.contract);
            let own = Ty { element: left.array.element, shape: left.array.shape@ };
            &&& seen.note < notes@.len() && seen.is_of_note(notes@[seen.note as int], left.value)
            &&& forall|g: int| #[trigger]
                is_left(*module, steps.kept_types(), launch_of(k), g, *left) ==> {
                    let s = seen.store(notes@, steps.values(), *left, g);
                    &&& store_is(module.program(), k, s) && is_of(seen.bytes, seen.at(own))
                    &&& pool_left(module.program(), k, s, notes@[seen.note as int])
                    &&& notes@[seen.note as int].stores_itself() ==> numbers_left(
                        module.program(),
                        k,
                        s,
                        ((steps.values().m)(seen.keys), (steps.values().m)(seen.values)),
                        notes@[seen.note as int],
                    )
                }
            &&& k.items.words.len() == 0 && k.items.linear == param_sum(seen.bytes.slots.rows)
            &&& numbers_fit(
                k.events[0].int_pre,
                seen.bytes.slots,
                seen.rows as int,
                left.array.shape@[0] as int,
            )
            &&& facts::in_live_pages(seen.bytes.slots, k.events[0].int_pre)
        },
{
    if let Some(note) = called_by(notes, left.value) {
        return find_called(asked, (module, steps, notes), writes, left, note);
    }
    find_stored(asked, (module, steps, notes), writes, left)
}

/// **Whether an output's view is half `half` of the pool at each row's slot**: 0 the keys, 1 the
/// values. What it says of the view is `is_half`, and `lemma_names_rows` makes of it what the
/// numbers need.
pub(crate) fn check_half(seen: &PoolSeen, v: &ViewWire, half: u64) -> (r: Result<(), No>)
    requires
        half < 2,
    ensures
        r is Ok ==> is_half(read_view(*v), seen.bytes, half as int),
{
    if view::check_half(v, &seen.bytes, half) {
        Ok(())
    } else {
        Err("no view of a row's key or value at its slot of the pool")
    }
}

// ---------------------------------------------------------------- What the launch says it writes
/// Write view `n` of the event is that half of the pool, and stores no more than its cell.
spec fn writes_half(writes: Seq<View>, n: int, b: PoolBytes, half: int) -> bool {
    0 <= n < writes.len() && is_half(writes[n], b, half) && writes[n].write_units == writes[n].cells
}

/// The write view that is this half.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn written_half(writes: &Vec<ViewWire>, b: &PoolBytes, half: u64) -> (r: Option<usize>)
    requires
        half < 2,
    ensures
        r matches Some(n) ==> writes_half(read_views(writes@), n as int, *b, half as int),
{
    let mut n = 0;
    while n < writes.len()
        invariant
            n <= writes.len() && half < 2,
        decreases writes.len() - n,
    {
        let w = &writes[n];
        if w.write_units.len() == 1 && w.cells.len() == 1 && view::check_half(w, b, half)
            && same_cell(&w.write_units[0], &w.cells[0]) {
            proof {
                let v = read_view(*w);
                assert(read_views(writes@)[n as int] == v);
                assert(v.write_units =~= v.cells) by {
                    reveal(read_view);
                }
            }
            return Some(n);
        }
        n += 1;
    }
    None
}

/// A live row whose slot is not negative has it in memory, below the live pages.
proof fn lemma_live_slot(
    k: KernelContract,
    b: PoolBytes,
    at: StoredRows,
    pages: int,
    (m, args): (Mem, Args),
    r: int,
)
    requires
        is_of(b, at),
        k.items.words.len() == 0 && k.items.linear == param_sum(b.slots.rows),
        numbers_fit(k.events[0].int_pre, b.slots, at.rows as int, pages),
        facts::in_live_pages(b.slots, k.events[0].int_pre),
        ints_hold(k.events[0].int_pre, m, args),
        0 <= r < item_count(m, args, k) && 0 <= at.slot(m, args, r),
    ensures
        has_both(b.slots, args) && r < args.ints[ParamId(b.slots.rows as nat)],
        word_there(b.slots, m, args, r),
        b.slots.slot(m, args, r) == HloNum::Int(at.slot(m, args, r)),
        at.slot(m, args, r) < b.slots.positions * args.ints[ParamId(b.slots.pages as nat)],
{
    assert(has_both(b.slots, args)) by {
        reveal(numbers_fit);
    }
    lemma_items(k, b.slots, m, args);
    reveal(facts::in_live_pages);
    assert(b.slots.slot(m, args, r) is Int);
}

/// The byte of a number of the pool, as the store has it and as the views do.
proof fn lemma_same_byte(
    b: PoolBytes,
    at: StoredRows,
    args: Args,
    (half, s, e): (int, int, int),
    j: int,
)
    requires
        is_of(b, at),
    ensures
        at.byte(args, at.place(half, s, e), j) == addr_plus(
            addr_plus(args.base[b.at.array().buffer], b.byte(half, s, e)),
            j,
        ),
{
}

/// **The write views name each byte of a live row's key and value.**
proof fn lemma_rows_written(
    k: KernelContract,
    b: PoolBytes,
    at: StoredRows,
    by: (int, int),
    pages: int,
)
    requires
        writes_half(k.events[0].writes, by.0, b, 0) && writes_half(k.events[0].writes, by.1, b, 1),
        is_of(b, at) && b.slots.positions > 0,
        k.items.words.len() == 0 && k.items.linear == param_sum(b.slots.rows),
        numbers_fit(k.events[0].int_pre, b.slots, at.rows as int, pages),
        facts::in_live_pages(b.slots, k.events[0].int_pre),
    ensures
        rows_written(k, at),
{
    let (facts, vs) = (k.events[0].int_pre, k.events[0].writes);
    assert forall|m: Mem, args: Args, r: int, half: int, e: int, j: int|
        #![trigger ints_hold(facts, m, args), at.byte(args, at.place(half, at.slot(m, args, r), e), j)]
        ints_hold(facts, m, args) && args.base.contains_key(at.pool.buffer) && 0 <= r < item_count(
            m,
            args,
            k,
        ) && 0 <= at.slot(m, args, r) && 0 <= half < 2 && 0 <= e < at.long() && 0 <= j < width(
            at.t.element,
        ) implies views_write_bytes(m, args, vs).contains(
        at.byte(args, at.place(half, at.slot(m, args, r), e), j),
    ) by {
        let s = at.slot(m, args, r);
        lemma_live_slot(k, b, at, pages, (m, args), r);
        let n = if half == 0 {
            by.0
        } else {
            by.1
        };
        lemma_byte_written(m, args, (vs, n), b, half, (r, e, j), s);
        lemma_same_byte(b, at, args, (half, s, e), j);
    }
    reveal(rows_written);
}

/// One byte of a live row's number.
proof fn lemma_byte_written(
    m: Mem,
    args: Args,
    (vs, n): (Seq<View>, int),
    b: PoolBytes,
    half: int,
    (r, e, j): (int, int, int),
    s: int,
)
    requires
        writes_half(vs, n, b, half),
        has_both(b.slots, args) && 0 <= r < args.ints[ParamId(b.slots.rows as nat)],
        args.base.contains_key(b.at.array().buffer),
        word_there(b.slots, m, args, r) && b.slots.slot(m, args, r) == HloNum::Int(s),
        0 <= s < b.slots.positions * args.ints[ParamId(b.slots.pages as nat)],
        0 <= e < b.long && 0 <= j < width(b.at.element) && b.slots.positions > 0,
    ensures
        views_write_bytes(m, args, vs).contains(
            addr_plus(addr_plus(args.base[b.at.array().buffer], b.byte(half, s, e)), j),
        ),
{
    let v = vs[n];
    let pt = lemma_point_at_slot(v, b, half, m, args, (r, e), s);
    let a = addr_plus(args.base[b.at.array().buffer], b.byte(half, s, e));
    assert(v.cells.len() == 1 && v.cells[0].dtype.width == width(b.at.element) && cell_addr(
        m,
        args,
        pt,
        v.cells[0],
    ) == Some(a)) by {
        reveal(is_half);
    }
    lemma_cell_written(m, args, vs, n, pt, a, j);
}

/// **The launch says that it writes both halves**, so every byte of the pool that it does not name
/// is of a row that nothing is stored in.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn check_written(
    asked: Asked<'_>,
    seen: &PoolSeen,
    writes: &Vec<ViewWire>,
    pages: u64,
) -> (r: Result<(), No>)
    ensures
        r is Ok ==> {
            let k = read_contract(*asked.contract);
            forall|at: StoredRows|
                k.events[0].writes == read_views(writes@) && k.items.words.len() == 0
                    && k.items.linear == param_sum(seen.bytes.slots.rows) && numbers_fit(
                    k.events[0].int_pre,
                    seen.bytes.slots,
                    seen.rows as int,
                    pages as int,
                ) && facts::in_live_pages(seen.bytes.slots, k.events[0].int_pre) && at.rows
                    == seen.rows && #[trigger] is_of(seen.bytes, at) ==> rows_written(k, at)
        },
{
    let b = &seen.bytes;
    let (Some(keys), Some(values)) = (written_half(writes, b, 0), written_half(writes, b, 1)) else {
        return Err("the launch does not say that it writes the keys and values at their slots");
    };
    if b.slots.positions == 0 {
        return Err("a pool of pages without a position");
    }
    proof {
        let k = read_contract(*asked.contract);
        assert forall|at: StoredRows|
            k.events[0].writes == read_views(writes@) && k.items.words.len() == 0 && k.items.linear
                == param_sum(b.slots.rows) && numbers_fit(
                k.events[0].int_pre,
                b.slots,
                seen.rows as int,
                pages as int,
            ) && facts::in_live_pages(b.slots, k.events[0].int_pre) && at.rows == seen.rows
                && #[trigger] is_of(*b, at) implies rows_written(k, at) by {
            lemma_rows_written(k, *b, at, (keys as int, values as int), pages as int);
        }
    }
    Ok(())
}

} // verus!
