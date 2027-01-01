//! **The tables of a step whose pinned kernel stores the rows itself**, read off the call's note:
//! which arguments the pool, the pages, the lengths, the first rows and the slots are, and that the
//! contract asks of its launch what such a call rests on (`find_step`). It is one finding for the
//! pool that comes back and for the rows of the attention.
//!
//! The note names the slots' table and says nothing of it. That it is the one which the contract's
//! facts speak of is held here, against the launch's pointers and the facts themselves.
use super::super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::super::asked::array_at;
use super::super::attended::step::{check_step, TablesSeen};
#[cfg(verus_keep_ghost)]
use super::super::attended::{step::step_fits, tables::*};
#[cfg(verus_keep_ghost)]
use super::super::blocks::{has_types, lemma_has_types};
use super::super::bytes::named::Lies;
use super::super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::super::note::ModuleValues;
use super::super::origin::Steps;
use super::super::paged::window::front_of_port;
use super::facts::{asks_all, SlotWords};
use super::flat::is_param;
#[cfg(verus_keep_ghost)]
use super::flat::param_sum;
use super::itself::check_known;
#[cfg(verus_keep_ghost)]
use super::itself::{lemma_storing_note, sizes_of_step};
use super::{check_numbers, find_whole_table, pages_of, TableSeen};
#[cfg(verus_keep_ghost)]
use super::{first_of, is_whole_table, lemma_store_said, numbers_fit};
use crate::ir::{Element, Module, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, unit::*, wire::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::points_to,
    module::*,
    rows::typed_as,
    store::{is_pool, StoreArrays},
    stored::*,
    storing_call::*,
    windowed_storing::*,
};
use coral_plan_schema::data::{PortWire, ViewWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

// ---------------------------------------------------------------- One array
/// An array that the program takes whole on the chip.
#[derive(Clone, Copy)]
pub(crate) struct Taken {
    /// Which argument.
    pub take: usize,
    /// The module's value for it.
    pub value: Val,
    /// Where it lies.
    pub at: Lies,
}

impl Taken {
    /// The same for what is said of a step's tables.
    pub(crate) open spec fn table(self, f: ModuleValues) -> TableIn {
        TableIn {
            take: self.take as int,
            value: self.value.0 as int,
            at: self.at.array(),
            shape: f.ty(self.value).shape,
        }
    }
}

/// The program takes the value there: it is that argument, whole on the chip, and the launch's
/// pointer is to it.
#[verifier::opaque]
pub(crate) open spec fn is_taken(
    p: Program,
    l: Launch,
    f: ModuleValues,
    x: Taken,
    chip: int,
) -> bool {
    let ty = f.ty(x.value);
    &&& x.take < p.takes.len() && f.has(x.value) && x.at.element == ty.element
    &&& is_argument(p, (x.take as int, x.value.0 as int), ty, chip)
    &&& (f.m)(x.value) == input(x.value.0 as int, ty)
    &&& points_to(l, p.takes[x.take as int].slot, x.at.array())
}

/// **The array that value `v` is on chip `chip`**: an argument, whole there, and where the launch's
/// pointer goes.
pub(crate) fn find_taken(
    asked: Asked<'_>,
    (module, steps): (&Module, &Steps<'_>),
    v: Val,
    chip: u64,
) -> (r: Result<Taken, No>)
    requires
        steps.right() && steps.it() == *module,
    ensures
        r matches Ok(x) ==> x.value == v && is_taken(
            module.program(),
            read_launch(*asked.launch),
            steps.values(),
            x,
            chip as int,
        ),
{
    let other = "an array that is no whole argument of the program";
    let (Some(take), Some(ty)) = (steps.argument(v, chip), steps.ty(v)) else {
        return Err(other);
    };
    if take >= module.takes.len() {
        return Err(other);
    }
    let (buffer, first) = asked.pointer(module.takes[take].slot)?;
    let x = Taken { take, value: v, at: Lies { buffer, first, element: ty.element } };
    proof {
        let (p, f) = (module.program(), steps.values());
        lemma_has_types(steps);
        reveal(has_types);
        assert(p.takes[take as int] == taken_of(module.takes@[take as int]));
        let own = p.takes[take as int].array.ty;
        let w = arbitrary::<RunStart>();
        assert((f.m)(v) == input(v.0 as int, own));
        assert((f.m)(v)(w).ty == f.ty(v) && input(v.0 as int, own)(w).ty == own);
        assert(points_to(
            read_launch(*asked.launch),
            p.takes[take as int].slot,
            array_at(buffer, first, ty.element),
        ));
        reveal(is_taken);
    }
    Ok(x)
}

/// So the program has the table there, if its elements are index words.
pub(crate) proof fn lemma_table_there(
    p: Program,
    k: KernelContract,
    f: ModuleValues,
    x: Taken,
    chip: int,
)
    requires
        is_taken(p, launch_of(k), f, x, chip) && !float_format(x.at.element),
    ensures
        table_there(p, k, x.table(f), chip) && x.table(f).ty() == f.ty(x.value),
{
    reveal(is_taken);
    assert(x.table(f).ty() == f.ty(x.value));
    reveal(table_there);
}

// ---------------------------------------------------------------- The step
/// What is found of such a step.
#[allow(dead_code, reason = "the statements read which arrays they are, no code does")]
#[derive(Clone, Copy)]
pub(crate) struct StepSeen {
    /// The tables, as the contract speaks of them.
    pub t: TablesSeen,
    /// Each request's pages, as the program takes them.
    pub pages: Taken,
    /// Each request's length.
    pub lens: Taken,
    /// Each request's first row.
    pub starts: Taken,
    /// The table of the slots.
    pub slots: TableSeen,
    /// The pool as it comes in.
    pub pool: Taken,
    /// The rows of the call.
    pub rows: u64,
    /// Pages of the pool.
    pub many: u64,
    /// Numbers of a key, and of a value, of all its heads.
    pub dim: u64,
    /// Key heads.
    pub heads: u64,
    /// Numbers of a head.
    pub head: u64,
}

impl StepSeen {
    /// The slots, as the contract speaks of them.
    pub(crate) open spec fn words(self) -> SlotWords {
        SlotWords {
            table: self.t.slots,
            rows: self.t.rows,
            pages: self.t.pages,
            positions: self.t.page,
        }
    }

    /// The type of the pool in the module.
    pub(crate) open spec fn pool_ty(self) -> Ty {
        Ty { element: Element::U16, shape: seq![self.many, self.t.page, 2, self.heads, self.head] }
    }

    /// The arrays, for what the proofs of a store say.
    pub(crate) open spec fn at(self) -> StoredRows {
        StoredRows {
            pool: self.pool.at.array(),
            t: self.pool_ty(),
            format: Element::Bf16,
            table: self.slots.at.array(),
            words: self.slots.words,
            rows: self.rows,
            pages: param_sum(self.t.pages),
        }
    }

    /// The store that the call makes, as result `g`, of these keys and values.
    pub(crate) open spec fn store(
        self,
        f: ModuleValues,
        (g, chip): (int, int),
        (keys, values): (HloMeaning, HloMeaning),
    ) -> PoolStore {
        PoolStore {
            at: self.at(),
            chip,
            result: g,
            pool: (self.pool.take as int, self.pool.value.0 as int),
            table: (self.slots.take as int, self.slots.value.0 as int),
            kept: StoreArrays {
                pool: (f.m)(self.pool.value),
                slots: first_of(self.slots, self.rows),
                keys,
                values,
            },
        }
    }

    /// The step's tables behind such a store.
    pub(crate) open spec fn tables(self, f: ModuleValues, s: PoolStore) -> StepTables {
        StepTables {
            t: self.t,
            pages: self.pages.table(f),
            lens: self.lens.table(f),
            starts: self.starts.table(f),
            store: s,
            many: self.many as int,
            chip: s.chip,
        }
    }
}

/// **It is the step of this note**: its arrays are the note's, its sizes the kernel's, and the
/// kernel is one of the listed ones.
#[verifier::opaque]
pub(crate) open spec fn is_step_of(x: StepSeen, note: LoweringNote) -> bool {
    let (call, v, z) = (note.storing_call(), note.storing_vals(), sizes_of_step(note));
    let tables = call.inputs@[4].spec().shape;
    &&& note.stores_itself() && note.is_known_storing()
    &&& x.pool.value == v.pool && x.pages.value == v.pages && x.lens.value == v.lens
    &&& x.starts.value == v.starts && x.slots.value == v.slots
    &&& x.rows == z.rows && x.many == z.many && x.t.page == z.page
    &&& x.heads == z.heads && x.head == z.head && x.dim == x.heads * x.head
    &&& x.t.requests == tables[0] && x.t.listed == tables[1]
}

/// **The program has all of it there, and the contract asks of it what such a call rests on.**
#[verifier::opaque]
pub(crate) open spec fn step_found(
    p: Program,
    k: KernelContract,
    f: ModuleValues,
    x: StepSeen,
    chip: int,
) -> bool {
    let facts = k.events[0].int_pre;
    let any = (f.m)(x.pool.value);
    &&& is_taken(p, launch_of(k), f, x.pages, chip) && is_taken(p, launch_of(k), f, x.lens, chip)
    &&& is_taken(p, launch_of(k), f, x.starts, chip)
    &&& is_taken(p, launch_of(k), f, x.pool, chip) && is_whole_table(
        p,
        launch_of(k),
        x.slots,
        x.rows,
        chip,
    )
    &&& step_there(p, k, x.tables(f, x.store(f, (0, chip), (any, any))))
    &&& k.items.words.len() == 0 && k.items.linear == param_sum(x.t.rows)
    &&& numbers_fit(facts, x.words(), x.rows as int, x.many as int)
    &&& super::facts::in_live_pages(x.words(), facts) && x.t.slots == x.slots.at
    &&& is_pool(x.pool_ty())
}

/// **So it is behind a store of whatever rows, as whatever result.**
pub(crate) proof fn lemma_step_found(
    p: Program,
    k: KernelContract,
    f: ModuleValues,
    x: StepSeen,
    (g, chip): (int, int),
    kept: (HloMeaning, HloMeaning),
)
    requires
        step_found(p, k, f, x, chip),
    ensures
        step_there(p, k, x.tables(f, x.store(f, (g, chip), kept))),
        slots_said(k, x.at()) && launch_fits(k, x.at()) && x.at().typed(),
{
    reveal(step_found);
    reveal(step_there);
    reveal(table_lies);
}

/// The tables that the step has are the module's values.
pub(crate) proof fn lemma_tables_are_values(
    p: Program,
    k: KernelContract,
    f: ModuleValues,
    x: StepSeen,
    chip: int,
)
    requires
        step_found(p, k, f, x, chip),
    ensures
        x.pages.table(f).m() == (f.m)(x.pages.value),
        x.lens.table(f).m() == (f.m)(x.lens.value),
        x.starts.table(f).m() == (f.m)(x.starts.value),
{
    reveal(step_found);
    reveal(is_taken);
}

/// The types of the tables that the note names are the kernel's.
proof fn lemma_note_types(note: LoweringNote, steps: &Steps<'_>)
    requires
        steps.right(),
        note.holds(steps.values()) && note.stores_itself(),
    ensures
        ({
            let (f, call, v) = (steps.values(), note.storing_call(), note.storing_vals());
            &&& f.ty(v.pages) == call.inputs@[4].spec() && f.ty(v.lens) == call.inputs@[5].spec()
            &&& f.ty(v.starts) == call.inputs@[6].spec()
        }),
{
    let (f, call, v) = (steps.values(), note.storing_call(), note.storing_vals());
    lemma_has_types(steps);
    let w = arbitrary::<RunStart>();
    assert(typed_as((f.m)(v.pages), call.inputs@[4].spec()) && typed_as(
        (f.m)(v.lens),
        call.inputs@[5].spec(),
    ) && typed_as((f.m)(v.starts), call.inputs@[6].spec()) && f.has(v.pages) && f.has(v.lens)
        && f.has(v.starts)) by {
        reveal(LoweringNote::holds);
        reveal(stores_and_attends);
        reveal(stores_windowed);
    }
    reveal(typed_as);
    assert((f.m)(v.pages)(w).ty == f.ty(v.pages) && (f.m)(v.lens)(w).ty == f.ty(v.lens) && (f.m)(
        v.starts,
    )(w).ty == f.ty(v.starts)) by {
        reveal(has_types);
    }
}

/// The port reads one cell a number, in this buffer.
fn reads_pool(port: &PortWire, buffer: u64) -> bool {
    port.view.cells.len() == 1 && port.view.cells[0].buffer.0 == buffer
}

/// Which number of the launch says how many requests are live: one by which the contract counts the
/// keys that it takes from before the step out of the buffer `pool`. Which of these it is the facts
/// decide.
fn find_served(asked: Asked<'_>, bare: TablesSeen, own: &SlotWords, pool: u64, rows: u64) -> (r:
    Result<TablesSeen, No>)
    ensures
        r matches Ok(t) ==> {
            let facts = read_asserts(asked.facts@);
            &&& t == (TablesSeen { served: t.served, ..bare })
            &&& numbers_fit(
                facts,
                SlotWords { pages: t.served, ..*own },
                rows as int,
                bare.requests as int,
            )
            &&& 0 < t.requests < i64::MAX && 0 < t.listed && 0 < t.page
            &&& forall|m: Mem, args: Args| #[trigger]
                ints_hold(facts, m, args) && t.has_numbers(args) && t.on(args) <= t.requests
                    ==> step_fits(t, m, args)
        },
{
    let ports = &asked.contract.inputs;
    let mut why = "a step whose requests no number of the launch counts";
    let mut i: usize = 0;
    while i < ports.len()
        decreases ports.len() - i,
    {
        if let Some(pin) = &ports[i].pin {
            // Another layer's store may have front pages where this one has none.
            let served = if reads_pool(&ports[i], pool) {
                is_param(&pin.count)
            } else {
                None
            };
            if let Some(served) = served {
                let t = TablesSeen { served, ..bare };
                let on = SlotWords {
                    table: own.table,
                    rows: own.rows,
                    pages: served,
                    positions: own.positions,
                };
                if check_numbers(asked, &on, rows, bare.requests) {
                    let front = front_of_port(&ports[i], &t.starts, t.page);
                    match check_step(asked.facts, &t, front) {
                        Ok(()) => return Ok(t),
                        Err(no) => why = no,
                    }
                }
            }
        }
        i += 1;
    }
    Err(why)
}

/// Whether the elements are index words.
pub(crate) fn is_index(e: Element) -> (r: bool)
    ensures
        r ==> e is I32 || e is I64,
{
    matches!(e, Element::I32 | Element::I64)
}

/// How many requests the lists are of, and how many pages each has room for, where the three tables
/// have the shapes and the elements of a step's.
fn table_sizes(steps: &Steps<'_>, (pages, lens, starts): (Val, Val, Val)) -> (r: Result<
    (u64, u64),
    No,
>)
    requires
        steps.right(),
    ensures
        r matches Ok((requests, listed)) ==> {
            let (a, b, c) = (
                steps.values().ty(pages),
                steps.values().ty(lens),
                steps.values().ty(starts),
            );
            &&& a.shape =~= seq![requests, listed] && b.shape =~= seq![requests]
            &&& c.shape =~= seq![(requests + 1) as u64] && requests < u64::MAX
            &&& (a.element is I32 || a.element is I64) && (b.element is I32 || b.element is I64)
            &&& (c.element is I32 || c.element is I64)
        },
{
    let whole = "tables of other shapes than a step's";
    let (Some(a), Some(b), Some(c)) = (steps.ty(pages), steps.ty(lens), steps.ty(starts)) else {
        return Err(whole);
    };
    if a.shape.len() != 2 || b.shape.len() != 1 || c.shape.len() != 1 {
        return Err(whole);
    }
    let (requests, listed) = (a.shape[0], a.shape[1]);
    if requests == u64::MAX || b.shape[0] != requests || c.shape[0] != requests + 1 {
        return Err(whole);
    }
    if !is_index(a.element) || !is_index(b.element) || !is_index(c.element) {
        return Err("tables that are no index words");
    }
    Ok((requests, listed))
}

/// **The step of a storing call**, from its note: the arrays that the program takes there, and that
/// the contract asks of its launch what the call rests on.
///
/// # Errors
/// What of the arrays or of the contract is another, by its name.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn find_step(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>),
    writes: &Vec<ViewWire>,
    note: &LoweringNote,
    chip: u64,
) -> (r: Result<StepSeen, No>)
    requires
        asked.right() && of.1.right() && of.1.it() == *of.0,
        note.holds(of.1.values()),
    ensures
        r matches Ok(x) ==> is_step_of(x, *note) && step_found(
            of.0.program(),
            read_contract(*asked.contract),
            of.1.values(),
            x,
            chip as int,
        ),
{
    let Some((call, v)) = note.storing() else {
        return Err("a step whose rows no pinned kernel stores");
    };
    proof {
        lemma_storing_note(*note, of.1.values());
        lemma_note_types(*note, of.1);
    }
    check_known(note)?;
    let (q, p) = (&call.inputs[0].shape, &call.inputs[3].shape);
    let (rows, many, page, head) = (q[0], p[0], p[1], p[4]);
    let heads = if matches!(note, LoweringNote::StoredWindowed(_)) {
        p[3]
    } else {
        1
    };
    let dim = heads * head;
    let small = match many.checked_mul(page) {
        Some(n) => 0 < n && n <= i32::MAX as u64,
        None => false,
    };
    if !small {
        return Err("a pool of more positions than an i32 numbers");
    }
    let (requests, listed) = table_sizes(of.1, (v.pages, v.lens, v.starts))?;
    let pool_in = find_taken(asked, of, v.pool, chip)?;
    let pages_in = find_taken(asked, of, v.pages, chip)?;
    let lens_in = find_taken(asked, of, v.lens, chip)?;
    let starts_in = find_taken(asked, of, v.starts, chip)?;
    let table = find_whole_table(asked, of, chip, v.slots, rows)?;
    let items = &asked.contract.items;
    let (Some(live), Some(on)) = (
        is_param(&items.linear),
        pages_of(writes, pool_in.at.buffer.0),
    ) else {
        return Err("a store whose rows or pages no number of the launch counts");
    };
    let own = SlotWords { table: table.at, rows: live, pages: on, positions: page };
    if !items.words.is_empty() || !check_numbers(asked, &own, rows, many) {
        return Err("more rows or pages than the store has, or a contract that does not say");
    }
    if !asks_all(&own, asked.facts, rows) {
        return Err("a contract that does not ask of the slots what a store needs");
    }
    let bare = TablesSeen {
        lens: lens_in.at,
        starts: starts_in.at,
        table: pages_in.at,
        slots: table.at,
        rows: live,
        served: 0,
        pages: on,
        requests,
        listed,
        page,
    };
    let t = find_served(asked, bare, &own, pool_in.at.buffer.0, rows)?;
    let x = StepSeen {
        t,
        pages: pages_in,
        lens: lens_in,
        starts: starts_in,
        slots: table,
        pool: pool_in,
        rows,
        many,
        dim,
        heads,
        head,
    };
    proof {
        lemma_seen_is_found(asked, of, *note, x, chip as int);
    }
    Ok(x)
}

/// What was asked one by one is the whole.
proof fn lemma_seen_is_found(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>),
    note: LoweringNote,
    x: StepSeen,
    chip: int,
)
    requires
        asked.right() && of.1.right() && of.1.it() == *of.0,
        note.holds(of.1.values()),
        note.stores_itself() && note.is_known_storing() && {
            let (n, z) = (note.storing_vals(), sizes_of_step(note));
            let (f, l) = (of.1.values(), read_launch(*asked.launch));
            let (p, facts) = (of.0.program(), read_asserts(asked.facts@));
            let t = x.t;
            &&& x.pool.value == n.pool && x.pages.value == n.pages && x.lens.value == n.lens
            &&& x.starts.value == n.starts && x.slots.value == n.slots
            &&& x.rows == z.rows && x.many == z.many && t.page == z.page
            &&& x.heads == z.heads && x.head == z.head && x.dim == x.heads * x.head
            &&& 0 < x.many * t.page <= i32::MAX
            &&& f.ty(n.pages).shape =~= seq![t.requests, t.listed] && f.ty(n.lens).shape =~= seq![
                t.requests,
            ]
            &&& f.ty(n.starts).shape =~= seq![(t.requests + 1) as u64] && t.requests < u64::MAX
            &&& (f.ty(n.pages).element is I32 || f.ty(n.pages).element is I64)
            &&& (f.ty(n.lens).element is I32 || f.ty(n.lens).element is I64)
            &&& (f.ty(n.starts).element is I32 || f.ty(n.starts).element is I64)
            &&& is_taken(p, l, f, x.pool, chip) && is_taken(p, l, f, x.pages, chip)
            &&& is_taken(p, l, f, x.lens, chip) && is_taken(p, l, f, x.starts, chip)
            &&& is_whole_table(p, l, x.slots, x.rows, chip)
            &&& t.table == x.pages.at && t.lens == x.lens.at && t.starts == x.starts.at
            &&& t.slots == x.slots.at
            &&& asked.contract.items.words@.len() == 0 && read_linear(asked.contract.items.linear)
                == param_sum(t.rows)
            &&& numbers_fit(facts, x.words(), x.rows as int, x.many as int)
            &&& numbers_fit(
                facts,
                SlotWords { pages: t.served, ..x.words() },
                x.rows as int,
                t.requests as int,
            )
            &&& super::facts::in_live_pages(x.words(), facts) && super::facts::all_apart(
                x.words(),
                facts,
            ) && super::facts::past_negative(x.words(), facts, x.rows as int)
            &&& 0 < t.requests && 0 < t.listed && 0 < t.page
            &&& forall|m: Mem, args: Args| #[trigger]
                ints_hold(facts, m, args) && t.has_numbers(args) && t.on(args) <= t.requests
                    ==> step_fits(t, m, args)
        },
    ensures
        is_step_of(x, note),
        step_found(of.0.program(), read_contract(*asked.contract), of.1.values(), x, chip),
{
    let (p, k, f) = (of.0.program(), read_contract(*asked.contract), of.1.values());
    let t = x.t;
    asked.lemma_reads();
    lemma_storing_note(note, f);
    lemma_note_types(note, of.1);
    assert(is_step_of(x, note)) by {
        reveal(is_step_of);
    }
    assert(!float_format(x.pages.at.element) && !float_format(x.lens.at.element) && !float_format(
        x.starts.at.element,
    )) by {
        reveal(is_taken);
    }
    lemma_table_there(p, k, f, x.pages, chip);
    lemma_table_there(p, k, f, x.lens, chip);
    lemma_table_there(p, k, f, x.starts, chip);
    assert(is_pool(x.pool_ty())) by {
        reveal(is_pool);
        assert(x.heads * x.head <= u64::MAX);
    }
    assert(x.at().typed()) by {
        assert(x.pool.at.element is U16) by {
            reveal(is_taken);
        }
        reveal(StoredRows::typed);
    }
    lemma_store_said(k, x.words(), x.at());
    let any = (f.m)(x.pool.value);
    let s = x.store(f, (0, chip), (any, any));
    assert(table_lies(p, k, s)) by {
        reveal(table_lies);
    }
    let all = x.tables(f, s);
    assert forall|m: Mem, args: Args| #[trigger]
        ints_hold(k.events[0].int_pre, m, args) implies step_is(all, m, args) by {
        reveal(numbers_fit);
    }
    assert(step_there(p, k, all)) by {
        reveal(is_taken);
        reveal(step_there);
    }
    reveal(step_found);
}

} // verus!
