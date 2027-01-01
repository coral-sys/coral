//! **An operand that is a request's last rows** (`check_kept_lines`): of a contract that goes on
//! from the rows which a pool had before the step with the step's own, and of a text that has
//! stored the step's rows and then reads each row's last positions out of the pool.
//!
//! The pool has a line of integers for each position, and the operand is a run of so many of them
//! from some place on, each read as a number ([`KeptAs`]): as the one whose bits it is, or as the
//! power of two that it names. Whoever reads the pool says what a row reads (`StepLines::is_read`),
//! wherever the step's tables are right. In a launch they are right, by what the contract asks.
//!
//! Here is that the contract's list is that one. It is so by three statements that know nothing of
//! each other: what the port shows ([`crate::proofs::paged_port`]), what the store left
//! ([`crate::proofs::last_rows_behind`]), and that what the store was given stands for the numbers
//! of the node which the operand goes on with (`brings_in`). The last is left to the caller, who
//! knows how the text makes it. A window may be shorter than the step: then the contract counts
//! the old rows by a word of the host, and a row that sees none of them begins with one of the
//! step's own.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
#[cfg(verus_keep_ghost)]
use super::attended::{is_array, node::*, said::*, step::*, tables::*};
#[cfg(verus_keep_ghost)]
use super::closed::{counts_on, is_row_of};
use super::asked::No;
use super::attended::find_array;
#[cfg(verus_keep_ghost)]
use listed::{lemma_list_is, lemma_list_known};
use super::first_rows::find_first_rows;
use super::attended::step::{check_step, Front, TablesSeen};
use super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::held::NodesAsked;
#[cfg(verus_keep_ghost)]
use super::held::*;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
use super::note::LoweringNote;
use super::paged::window::{check_window, window_of};
use super::paged::{check_paged_port, PagedSeen};
#[cfg(verus_keep_ghost)]
use super::pool::flat::param_sum;
use super::pool::flat::is_param;
use super::pool::{check_numbers, find_table, pages_of, TableSeen};
#[cfg(verus_keep_ghost)]
use super::pool::{is_table, lemma_store_said, numbers_fit};
use super::pool::facts::{asks_all, SlotWords};
use super::stored_rows::StoredRowsNote;
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
use crate::builder::same_shape;
use crate::compose::formats::bytes;
use crate::ir::{is_float, Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::*, means, num::*, ops::*, requests::*, unit::*, wire::*, HloMeaning, RunStart,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*, attended::*, attention::*, compose::*, last_rows::*, last_rows_behind::*,
    lists::*, paged_port::*, row_store::*, row_store_calls::numbered, rows::*, rows_stand::*,
    store::*, stored::*, tied_rows::*,
};
use coral_plan_schema::data::{AffineWire, OperandWire};
use coral_spec::execution::memory::Affine;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
use vstd::prelude::*;

pub mod listed;

verus! {

// ---------------------------------------------------------------- The numbers of a pool
/// How the integers of a pool are numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KeptAs {
    /// Each is the bits of a number of this type.
    Bits(Element),
    /// Each is a byte that names a power of two.
    Power,
}

impl KeptAs {
    /// The number that integer `n` of a pool of type `kept` stands for.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn number(self, w: RunStart, kept: Element, n: HloNum) -> HloNum {
        match self {
            KeptAs::Bits(of) => rebitten(w.decode, n, kept, of),
            KeptAs::Power => power_known(n),
        }
    }

    /// The pool that the contract has is read so.
    pub(crate) open spec fn is_of(self, s: PagedSeen) -> bool {
        match self {
            KeptAs::Bits(of) => {
                &&& s.powers is None && s.format == of && float_format(of)
                &&& s.pool.element is U8 || s.pool.element is U16 || s.pool.element is U32
                &&& width(of) == width(s.pool.element)
            },
            KeptAs::Power => s.powers is Some && s.format is U8 && s.pool.element is U8,
        }
    }
}

/// `many` numbers of each row from number `from` on, each read so.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
// verus-lint: allow(no-nested-ghost-seq): a list of rows, as every operand that is a list
pub open spec fn lines_as(
    w: RunStart,
    rows: Seq<TensorNumbers>,
    (from, many): (int, int),
    (kept, by): (Element, KeptAs),
) -> Seq<TensorNumbers> {
    Seq::new(
        rows.len(),
        |m: int| numbers_at(many as nat, |e: int| by.number(w, kept, rows[m].get(from + e))),
    )
}

/// **The pool as the step's store left it, and the step's tables**: what a read of each row's last
/// positions goes by.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StepLines {
    /// Rows of the step.
    pub rows: u64,
    /// Requests that the tables have.
    pub requests: u64,
    /// Pages that the table lists of a request.
    pub listed: u64,
    /// Positions of a page.
    pub page: u64,
    /// Lines of the pool, one a position.
    pub lines: u64,
    /// Numbers of a line.
    pub wide: u64,
    /// The most positions that a row reads.
    pub places: u64,
    /// The first row of each request, and behind the last one's how many rows there are.
    pub starts: Val,
    /// How many positions each request has on the pages that it lists.
    pub lens: Val,
    /// The pages of each request.
    pub lists: Val,
    /// The pool.
    pub array: Val,
}

impl StepLines {
    /// The step's tables on a chip in a run, in the words that a contract's facts are said in.
    pub(crate) open spec fn calls(self, b: ModuleValues) -> spec_fn(RunStart, int) -> PagedCall {
        |w: RunStart, c: int|
            PagedCall {
                z: PagedSizes {
                    rows: self.rows as int,
                    heads: 1,
                    dim: self.wide as int,
                    pages: self.lines as int / self.page as int,
                    page: self.page as int,
                    requests: self.requests as int,
                    listed: self.listed as int,
                },
                xs: seq![
                    (b.m)(self.array)(w),
                    (b.m)(self.array)(w),
                    (b.m)(self.lists)(w),
                    (b.m)(self.lens)(w),
                    (b.m)(self.starts)(w),
                ],
                chip: c,
            }
    }

    /// The sizes are some, and the module has the values, the tables with their types.
    pub(crate) open spec fn there(self, b: ModuleValues) -> bool {
        &&& 0 < self.places && 0 < self.wide && 0 < self.page && self.rows <= i32::MAX
        &&& b.has(self.starts) && b.has(self.lens) && b.has(self.lists) && b.has(self.array)
        &&& self.requests < u64::MAX && typed_as(
            (b.m)(self.starts),
            line_of_i32((self.requests + 1) as u64),
        )
        &&& typed_as((b.m)(self.lens), line_of_i32(self.requests))
        &&& b.ty(self.lists).shape == seq![self.requests, self.listed]
    }

    /// **`read` is what each row of the step reads**: wherever the tables are right, of its
    /// request's last positions up to its own, the oldest first, `many` numbers of each from
    /// number `from` on.
    #[verifier::opaque]
    pub(crate) open spec fn is_read(
        self,
        b: ModuleValues,
        read: ListMeaning,
        run: (int, int),
        by: KeptAs,
    ) -> bool {
        forall|w: RunStart, c: int, i: int, q: int, live: int|
            #![trigger (self.calls(b))(w, c).tables_right(live), (self.calls(b))(w, c).is_row_of(i, q)]
            (self.calls(b))(w, c).tables_right(live) && (self.calls(b))(w, c).is_row_of(i, q)
                ==> read(w, c, i) == lines_as(
                w,
                last_rows_of(
                    (self.calls(b))(w, c),
                    ((b.m)(self.array)(w), self.wide as int),
                    (i, q),
                    self.places as int,
                ),
                run,
                (b.ty(self.array).element, by),
            )
    }
}

/// **The store is given what stands for the node's numbers**, in each launch: of each row whose
/// request is known up to node `b`, number `at + e` of `new` stands for number `e` of `node`, for
/// each of `many`. A text may give the store something else for a row that is made of what is no
/// number, or of more than its rounding takes.
#[verifier::opaque]
pub(crate) open spec fn brings_in(
    u: Lowered,
    (b, chip): (int, int),
    (new, node): (HloMeaning, HloMeaning),
    (at, many): (int, int),
    (kept, by): (Element, KeptAs),
) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) && u.request_known(r, i, b) ==> forall|e: int|
            0 <= e < many ==> by.number(
                u.start(r),
                kept,
                #[trigger] cell(new(u.start(r)), chip, i, at + e),
            ) == cell(node(u.start(r)), chip, i, e)
}

// ---------------------------------------------------------------- What was found
/// **What the check has found of the module and of the contract**, for the proof.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct LinesFound {
    /// The pool as the store left it, and the step's tables.
    pub read: StepLines,
    /// How its integers are numbers.
    pub by: KeptAs,
    /// The store that left what it reads.
    pub kept: StoredRowsNote,
    /// The pool from before the step, and the tables.
    pub s: PagedSeen,
    /// The tables again, with the slots.
    pub t: TablesSeen,
    /// The table of the slots.
    pub table: TableSeen,
    /// Which run of so many numbers of a line the operand is.
    pub half: int,
    /// Its port, its body node and its count.
    pub own: (nat, nat, Affine),
    /// The value of that node, and the type of its numbers.
    pub new: Val,
    /// That type.
    pub of: Element,
}

impl LinesFound {
    /// The pool's shape: pages, their positions, and the numbers of each.
    pub(crate) open spec fn shape(self) -> Seq<u64> {
        seq![self.s.pages, self.s.page, self.read.wide]
    }

    /// The step's store and its tables, as [`super::attended::node`] speaks of them. Of the
    /// statement there only the tables and the slots are used; what is an attention's alone is
    /// left as it comes, and its pool, of which nothing is asked, has 32 bits a number.
    pub(crate) open spec fn at(self, f: ModuleValues, chip: int) -> AttentionAt {
        let old = means::reshape(
            (f.m)(self.kept.pool),
            Ty { element: self.s.pool.element, shape: self.shape() },
        );
        let left = (f.m)(self.read.array);
        AttentionAt {
            z: (self.read.calls(f))(arbitrary(), chip).z,
            calls: |w: RunStart| (self.read.calls(f))(w, chip),
            words: Seq::empty(),
            x: AttentionArrays {
                queries: left,
                pool: left,
                pages: (f.m)(self.read.lists),
                lens: (f.m)(self.read.lens),
                starts: (f.m)(self.read.starts),
            },
            chip,
            s: self.s,
            t: self.t,
            store: PoolStore {
                at: StoredRows {
                    pool: ArrayIn { element: Element::U32, ..self.s.pool.array() },
                    t: Ty {
                        element: Element::U32,
                        shape: seq![self.s.pages, self.s.page, 2, 1, self.s.dim],
                    },
                    format: Element::F32,
                    table: self.table.at.array(),
                    words: self.table.words,
                    rows: self.read.rows,
                    pages: param_sum(self.t.pages),
                },
                chip,
                result: 0,
                pool: (0, self.kept.pool.0 as int),
                table: (self.table.take as int, self.table.value.0 as int),
                kept: StoreArrays {
                    pool: old,
                    slots: (f.m)(self.kept.slots),
                    keys: left,
                    values: left,
                },
            },
            keys: self.own,
            values: self.own,
        }
    }

    /// The contract's list: the port's members, and behind them the step's own rows that the row
    /// sees.
    pub(crate) open spec fn list(self, f: ModuleValues, chip: int) -> ListMeaning {
        let (x, v) = (self.s.rows(self.half), self.at(f, chip).before());
        gone_on(v.old_rows(x), (f.m)(self.new), v.own_from(x, chip))
    }

    /// The first of its numbers.
    pub(crate) open spec fn first(self) -> int {
        self.half * self.s.dim
    }

    /// The notes are of one pool, and the run is one that the store brings.
    pub(crate) open spec fn is_one(self, f: ModuleValues) -> bool {
        let (n, k, s) = (self.read, self.kept, self.s);
        &&& n.there(f) && k.holds(f) && k.value == n.array
        &&& k.rows == n.rows && k.wide == n.wide && k.places == n.lines
        &&& f.ty(k.pool).element == s.pool.element && self.by.is_of(s)
        &&& f.has(self.new) && float_format(self.of) && typed_as(
            (f.m)(self.new),
            Ty { element: self.of, shape: seq![n.rows, s.dim] },
        )
        &&& k.first <= self.first() && self.first() + s.dim <= k.first + k.many
        &&& 0 <= self.half && 0 < s.dim && (self.half + 1) * s.dim <= n.wide
    }

    /// The pool and the tables of the port are those of the read.
    pub(crate) open spec fn is_seen(self) -> bool {
        let (n, s, t) = (self.read, self.s, self.t);
        &&& one_set(s, t) && s.requests == n.requests && s.listed == n.listed && s.page == n.page
        &&& s.pages * s.page == n.lines && s.line == Some(n.wide) && s.heads == 1 && s.head == s.dim
        &&& s.window matches Some(w) && w.size == n.places && 0 < w.size
        &&& t.slots == self.table.at && 0 < t.requests < u64::MAX && 0 < t.listed && 0 < t.page
        &&& (t.table.element is I32 || t.table.element is I64) && (t.lens.element is I32
            || t.lens.element is I64) && (t.starts.element is I32 || t.starts.element is I64)
    }

    /// The slots by the contract's words.
    pub(crate) open spec fn slots(self) -> SlotWords {
        SlotWords {
            table: self.table.at,
            rows: self.t.rows,
            pages: self.t.pages,
            positions: self.s.page,
        }
    }

    /// The contract asks of the tables and of the slots what the store and the read rest on.
    pub(crate) open spec fn is_asked(self, facts: Seq<MemAssert>) -> bool {
        let (own, n) = (self.slots(), self.read);
        &&& numbers_fit(facts, own, n.rows as int, self.s.pages as int) && numbers_fit(
            facts,
            SlotWords { pages: self.t.served, ..own },
            n.rows as int,
            n.requests as int,
        )
        &&& super::pool::facts::in_live_pages(own, facts) && super::pool::facts::all_apart(
            own,
            facts,
        ) && super::pool::facts::past_negative(own, facts, n.rows as int)
        &&& forall|m: Mem, args: Args| #[trigger]
            ints_hold(facts, m, args) && self.t.has_numbers(args) && self.t.on(args)
                <= self.t.requests && self.t.live(args) <= n.rows ==> step_fits(self.t, m, args)
                && window_right(self.s, self.t, m, args)
    }
}

/// The same of one unit: where the arrays lie, and by what the operand is made.
pub(crate) open spec fn lines_lie(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
) -> bool {
    let (n, k, chip) = (g.read, g.kept, u.nodes[b].chip);
    let (p, j, count) = g.own;
    &&& is_array(u, (f.m)(k.pool), g.s.pool, chip, f.ty(k.pool).shape)
    &&& is_array(u, (f.m)(n.lists), g.s.table, chip, f.ty(n.lists).shape)
    &&& is_array(u, (f.m)(n.lens), g.s.lens, chip, f.ty(n.lens).shape)
    &&& is_array(u, (f.m)(n.starts), g.s.starts, chip, f.ty(n.starts).shape)
    &&& 0 <= a < u.k.body[b].args.len() && u.k.body[b].args[a] == goes_on_up_to_reader(
        (p, j, count),
    )
    &&& p < u.k.inputs.len() && j < b && u.nodes[j as int].chip == chip && u.nodes[j as int].m == (
    f.m)(g.new)
    &&& brings_in(
        u,
        (b, chip),
        ((f.m)(k.new), (f.m)(g.new)),
        (g.first() - k.first, g.s.dim as int),
        (g.s.pool.element, g.by),
    )
    &&& shows_pool(u.k.inputs[p as int], u.rd, g.s.rows(g.half)) && counts_own_rows(
        u.k,
        p,
        count,
        g.s.rows(g.half),
    )
    &&& u.rd.codecs == u.sem.codecs && 0 <= chip < u.p.chips
    &&& g.is_asked(u.k.events[0].int_pre) && u.k.items.words.len() == 0 && u.k.items.linear
        == param_sum(g.t.rows)
    &&& is_table(u.p, launch_of(u.k), f, g.table, g.kept.slots, g.read.rows, chip)
}

// ---------------------------------------------------------------- The arrays and the tables
/// How many numbers pages of lines have.
proof fn lemma_volume_of_pages(a: u64, b: u64, c: u64)
    ensures
        volume(seq![a, b, c]) == a * b * c,
{
    let (two, one) = (seq![a, b], seq![a]);
    assert(seq![a, b, c].drop_last() =~= two && two.drop_last() =~= one && one.drop_last()
        =~= Seq::<u64>::empty());
    reveal_with_fuel(volume, 4);
    vstd::arithmetic::mul::lemma_mul_basics(a as int);
}

/// The port's pool is one of lines, for each run of numbers that a line has.
proof fn lemma_line_types(g: LinesFound, f: ModuleValues, half: int)
    requires
        g.is_one(f) && g.is_seen() && 0 <= half && (half + 1) * g.s.dim <= g.read.wide,
    ensures
        paged_types(g.s.rows(half)) && pool_shape(g.s.rows(half)) == g.shape(),
{
    vstd::arithmetic::mul::lemma_mul_basics(g.s.dim as int);
    reveal(paged_types);
}

/// **The pool from before the step and the tables are the arrays of the contract**, the pool looked
/// at as pages of lines.
proof fn lemma_lines_arrays(u: Lowered, (b, a): (int, int), f: ModuleValues, g: LinesFound)
    requires
        g.is_one(f) && g.is_seen() && lines_lie(u, (b, a), f, g) && has_types(f),
    ensures
        ({
            let at = g.at(f, u.nodes[b].chip);
            &&& arrays_there(u, at) && holds_pool(u, g.s.rows(g.half), at.before(), at.chip)
            &&& paged_types(g.s.rows(g.half))
        }),
{
    let (chip, n, k) = (u.nodes[b].chip, g.read, g.kept);
    let (at, own, array) = (g.at(f, chip), f.ty(k.pool).shape, g.s.pool.array());
    let old = (f.m)(k.pool);
    let w = arbitrary::<RunStart>();
    assert(f.has(k.pool) && k.pool_in(f).fits()) by {
        reveal(StoredRowsNote::holds);
        reveal(numbered);
    }
    assert(f.ty(n.lens).shape == seq![n.requests] && f.ty(n.starts).shape == seq![
        (n.requests + 1) as u64,
    ] && f.ty(n.lists).shape == seq![n.requests, n.listed]) by {
        reveal(has_types);
        reveal(typed_as);
        assert((f.m)(n.lens)(w).ty == f.ty(n.lens) && (f.m)(n.starts)(w).ty == f.ty(n.starts));
    }
    lemma_volume_of_pages(g.s.pages, g.s.page, n.wide);
    assert(volume(own) == volume(g.shape())) by {
        reveal(RowPool::fits);
    }
    reveal(is_array);
    assert(numbers_of(old, u, array, chip, own, |i: HloIndex| 0 + flat(own, i))) by {
        reveal(numbers_of);
    }
    lemma_reshaped(old, u, array, chip, own, 0, g.shape());
    assert forall|half: int|
        0 <= half && (half + 1) * g.s.dim <= n.wide implies #[trigger] holds_pool(
        u,
        g.s.rows(half),
        at.before(),
        chip,
    ) && paged_types(g.s.rows(half)) by {
        lemma_line_types(g, f, half);
        reveal(holds_pool);
        reveal(numbers_of);
    }
    vstd::arithmetic::mul::lemma_mul_basics(g.s.dim as int);
    assert(g.s.has_half(0)) by {
        vstd::arithmetic::mul::lemma_mul_inequality(1, g.half + 1, g.s.dim as int);
    }
    assert(holds_pool(u, g.s.rows(g.half), at.before(), chip));
    reveal(arrays_there);
}

/// **What the contract asks of the tables and of the slots**, in the words of the node's proof.
proof fn lemma_lines_said(u: Lowered, (b, a): (int, int), f: ModuleValues, g: LinesFound)
    requires
        g.is_one(f) && g.is_seen() && lines_lie(u, (b, a), f, g),
    ensures
        tables_said(u, g.at(f, u.nodes[b].chip)),
{
    let (at, own) = (g.at(f, u.nodes[b].chip), g.slots());
    let (t, facts) = (at.store.at.t, u.k.events[0].int_pre);
    assert(0 < g.read.lines) by {
        reveal(StoredRowsNote::holds);
        reveal(numbered);
        reveal(RowPool::fits);
    }
    vstd::arithmetic::mul::lemma_mul_basics(g.s.dim as int);
    assert(g.read.lines <= i32::MAX) by {
        reveal(StoredRowsNote::holds);
        reveal(numbered);
    }
    assert(t.shape.len() == 5 && t.shape[0] * t.shape[1] == g.read.lines && t.shape[3] * t.shape[4]
        == g.s.dim);
    assert(is_pool(t)) by {
        reveal(is_pool);
    }
    assert(at.store.at.typed()) by {
        reveal(StoredRows::typed);
        reveal(is_table);
    }
    assert(table_lies(u.p, u.k, at.store)) by {
        reveal(is_table);
        reveal(table_lies);
    }
    lemma_store_said(u.k, own, at.store.at);
    assert forall|m: Mem, args: Args| #[trigger] ints_hold(facts, m, args) implies launch_right(
        at,
        m,
        args,
    ) by {
        reveal(numbers_fit);
    }
    reveal(tables_said);
}

/// **What was found is of this unit**: all that the lemmas below rest on, in one word.
#[verifier::opaque]
pub(crate) open spec fn lines_right(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
) -> bool {
    &&& 0 <= b < u.k.body.len() && has_types(f)
    &&& g.is_one(f) && g.is_seen() && lines_lie(u, (b, a), f, g)
}

/// So the arrays are there and the contract speaks of the tables.
proof fn lemma_lines_ready(u: Lowered, (b, a): (int, int), f: ModuleValues, g: LinesFound)
    requires
        lines_right(u, (b, a), f, g),
    ensures
        ({
            let at = g.at(f, u.nodes[b].chip);
            &&& arrays_there(u, at) && tables_said(u, at)
            &&& holds_pool(u, g.s.rows(g.half), at.before(), at.chip) && paged_types(
                g.s.rows(g.half),
            )
        }),
{
    reveal(lines_right);
    lemma_lines_arrays(u, (b, a), f, g);
    lemma_lines_said(u, (b, a), f, g);
}

/// The sizes of the pool and of the run, as the port, the store and the read have them.
spec fn sizes_agree(f: ModuleValues, g: LinesFound) -> bool {
    let (k, x) = (g.kept.pool_in(f), g.s.rows(g.half));
    &&& k.fits() && k.block == 1 && k.places == x.pages * x.page && k.wide == x.line && k.wide
        == g.read.wide
    &&& 0 < x.page && 0 < g.read.places && x.dim == g.s.dim && 0 < g.s.dim && x.plain && x.half
        == g.half && x.page == g.s.page
    &&& 0 <= g.first() && g.first() + g.s.dim <= g.read.wide && g.first() == x.half * x.dim
    &&& k.first <= g.first() && g.first() + g.s.dim <= k.first + k.many
    &&& x.window is Some && x.window->0.size == g.read.places
}

proof fn lemma_sizes_agree(u: Lowered, (b, a): (int, int), f: ModuleValues, g: LinesFound)
    requires
        lines_right(u, (b, a), f, g),
    ensures
        sizes_agree(f, g),
{
    reveal(lines_right);
    assert(g.kept.pool_in(f).fits()) by {
        reveal(StoredRowsNote::holds);
        reveal(numbered);
    }
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(g.s.dim as int, g.half, 1);
    vstd::arithmetic::mul::lemma_mul_basics(g.s.dim as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(g.half, g.s.dim as int);
}

// ---------------------------------------------------------------- One launch
/// The call of the read has the sizes of the pool and of the tables.
proof fn lemma_lines_call(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    w: RunStart,
)
    requires
        lines_right(u, (b, a), f, g),
    ensures
        ({
            let (at, chip) = (g.at(f, u.nodes[b].chip), u.nodes[b].chip);
            let z = at.z;
            &&& calls_so(at, w) && 0 <= chip < u.p.chips && at.store.chip == chip
            &&& z.requests == at.t.requests && z.listed == at.t.listed && z.page == at.t.page
            &&& z.pages == at.s.pages && z.rows == at.store.at.rows && 0 < z.page == at.s.page
        }),
{
    reveal(lines_right);
    let at = g.at(f, u.nodes[b].chip);
    assert(at.z.pages == g.s.pages) by {
        vstd::arithmetic::div_mod::lemma_div_multiples_vanish(g.s.pages as int, g.s.page as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(g.s.pages as int, g.s.page as int);
    }
    reveal(calls_so);
}

/// The tables of a launch are right, and the store is the step's.
proof fn lemma_lines_store(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    r: ProgramLaunch,
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r),
    ensures
        ({
            let (at, w) = (g.at(f, u.nodes[b].chip), u.start(r));
            let y = at.read(w, r.args);
            &&& tables_are(at, w, r.m0, r.args) && launch_right(at, r.m0, r.args)
            &&& y.call.tables_right(y.live) && stores_the_step(
                y,
                (g.kept.pool_in(f), g.kept.arrays(f)),
                w,
            )
        }),
{
    let (at, w) = (g.at(f, u.nodes[b].chip), u.start(r));
    lemma_lines_ready(u, (b, a), f, g);
    lemma_lines_call(u, (b, a), f, g, w);
    lemma_sizes_agree(u, (b, a), f, g);
    lemma_launch(u, at, r);
    lemma_tables_are(u, at, r);
    lemma_tables_right(at, w, r.m0, r.args);
    lemma_store_right(u, at, r);
    lemma_store_everywhere(u, at, r);
    let y = at.read(w, r.args);
    assert(y.call.z == at.z && y.call.chip == at.chip) by {
        reveal(calls_so);
    }
    vstd::arithmetic::mul::lemma_mul_basics(g.kept.pool_in(f).places);
    reveal(stores_the_step);
}

/// **What a launch has of row `i`**: the store is the step's, and the row is one of a request by
/// tables that are right.
proof fn lemma_lines_run(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
    ensures
        ({
            let (at, w) = (g.at(f, u.nodes[b].chip), u.start(r));
            let (y, q) = (at.read(w, r.args), at.whose(w, i));
            &&& stores_the_step(y, (g.kept.pool_in(f), g.kept.arrays(f)), w)
            &&& y.call.is_row_of(i, q) && 0 <= q < y.served && 0 <= y.had(q)
            &&& y.call.tables_right(y.live) && y.call == (g.read.calls(f))(w, at.chip)
        }),
{
    let (at, w) = (g.at(f, u.nodes[b].chip), u.start(r));
    let (y, q) = (at.read(w, r.args), at.whose(w, i));
    lemma_lines_ready(u, (b, a), f, g);
    lemma_lines_call(u, (b, a), f, g, w);
    lemma_lines_store(u, (b, a), f, g, r);
    lemma_launch(u, at, r);
    lemma_whose(u, at, r, i);
    lemma_starts(at, w, r.m0, r.args, q);
    assert(y.call.is_row_of(i, q));
}

/// What is known of a row's whole request is known of that of a row which is tied to it.
pub(crate) proof fn lemma_request_of_tied(u: Lowered, r: ProgramLaunch, (i, h): (int, int), b: int)
    requires
        u.request_known(r, i, b) && rows_with(u.k, u.unit(r), i, h),
    ensures
        u.item(r, h) && u.request_known(r, h, b),
{
    reveal(Lowered::request_known);
    assert forall|k: int| #[trigger] rows_with(u.k, u.unit(r), h, k) implies rows_with(
        u.k,
        u.unit(r),
        i,
        k,
    ) by {
        reveal(rows_with);
    }
}

/// The rows from `from` to item `i` are numbers of such a value, and each is an item whose request
/// is known up to node `b`.
#[verifier::opaque]
spec fn known_from(
    u: Lowered,
    (new, chip): (HloMeaning, int),
    (r, i, b): (ProgramLaunch, int, int),
    from: int,
) -> bool {
    &&& from <= i
    &&& forall|h: int|
        from <= h <= i ==> #[trigger] is_row(new(u.start(r)), chip, h) && u.item(r, h)
            && u.request_known(r, h, b)
}

/// Each of them.
proof fn lemma_known_row(
    u: Lowered,
    (new, chip): (HloMeaning, int),
    (r, i, b): (ProgramLaunch, int, int),
    (from, h): (int, int),
)
    requires
        known_from(u, (new, chip), (r, i, b), from),
    ensures
        from <= i,
        from <= h <= i ==> is_row(new(u.start(r)), chip, h) && u.item(r, h) && u.request_known(
            r,
            h,
            b,
        ),
{
    reveal(known_from);
}

/// **The rows of this step that the operand goes on with are numbers**: the row takes each of them,
/// and a node may rest on what it takes.
proof fn lemma_lines_own(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
        u.request_known(r, i, b),
    ensures
        ({
            let (at, w) = (g.at(f, u.nodes[b].chip), u.start(r));
            let from = (at.before().own_from(g.s.rows(g.half), at.chip))(w, i);
            known_from(u, ((f.m)(g.new), at.chip), (r, i, b), from)
        }),
{
    let (at, w, ev) = (g.at(f, u.nodes[b].chip), u.start(r), u.unit(r));
    let (x, v, (p, j, count)) = (g.s.rows(g.half), at.before(), g.own);
    let from = (v.own_from(x, at.chip))(w, i);
    lemma_lines_ready(u, (b, a), f, g);
    lemma_fit(u, at, g.half);
    reveal(lines_right);
    lemma_counts_from(u, p, count, x, v, at.chip);
    assert(0 <= from <= i && carry_eval(r.m0, r.args, u.k, p, count, i) == Some(
        member_count(r.m0, r.args, u.k.inputs[p as int], i) + (i + 1 - from),
    )) by {
        reveal(Lowered::counts_from);
    }
    assert(entry(ev) == r.m0 && ev.args == r.args);
    lemma_takes_rows(u.k, ev, i, (b, a), g.own, from);
    assert forall|h: int| from <= h <= i implies #[trigger] is_row((f.m)(g.new)(w), at.chip, h)
        && u.item(r, h) && u.request_known(r, h, b) by {
        assert(rows_with(u.k, ev, i, h)) by {
            if h < i {
                assert(takes_from(u.k, ev, i, h));
            }
            reveal(rows_with);
            reveal(holds_together);
        }
        assert(u.nodes_known(r, h, b)) by {
            reveal(Lowered::request_known);
        }
        lemma_request_of_tied(u, r, (i, h), b);
        assert(u.node_known(r, h, j as int)) by {
            reveal(Lowered::nodes_known);
        }
    }
    reveal(known_from);
}

/// **A row that the program's tables have of a request is one of it by memory's**, whether its
/// numbers are numbers or not.
proof fn lemma_row_in_memory(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    r: ProgramLaunch,
    (i, q): (int, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r),
        (g.read.calls(f))(u.start(r), u.nodes[b].chip).is_row_of(i, q),
    ensures
        ({
            let call = (g.read.calls(f))(u.start(r), u.nodes[b].chip);
            &&& is_row_of(g.t, r.m0, r.args, (i, q))
            &&& call.start(q) == g.t.first(r.m0, r.args, q)->0
        }),
{
    let (at, w, t) = (g.at(f, u.nodes[b].chip), u.start(r), g.t);
    let (m, args) = (r.m0, r.args);
    lemma_lines_ready(u, (b, a), f, g);
    lemma_lines_call(u, (b, a), f, g, w);
    lemma_lines_store(u, (b, a), f, g, r);
    lemma_launch(u, at, r);
    lemma_starts(at, w, m, args, q);
    lemma_row_ends(t, m, args);
    if t.on(args) <= q {
        lemma_rise(t, m, args, t.on(args), q);
    }
    lemma_rise(t, m, args, q, q + 1);
    lemma_rise(t, m, args, q + 1, t.requests as int);
}

/// **All rows of a request of the step are tied by this operand**, whatever numbers they have: so a
/// row that the promise speaks of has each of them numbers.
proof fn lemma_request_tied(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    r: ProgramLaunch,
    (i, h, q): (int, int, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && 1 < g.read.places,
        ({
            let call = (g.read.calls(f))(u.start(r), u.nodes[b].chip);
            call.is_row_of(i, q) && call.is_row_of(h, q)
        }),
    ensures
        rows_with(u.k, u.unit(r), i, h),
{
    let (at, w, t, x) = (g.at(f, u.nodes[b].chip), u.start(r), g.t, g.s.rows(g.half));
    let (m, args) = (r.m0, r.args);
    lemma_lines_ready(u, (b, a), f, g);
    lemma_lines_store(u, (b, a), f, g, r);
    lemma_sizes_agree(u, (b, a), f, g);
    lemma_launch(u, at, r);
    lemma_row_in_memory(u, (b, a), f, g, r, (i, q));
    lemma_row_in_memory(u, (b, a), f, g, r, (h, q));
    assert(one_set(at.s, t) && 0 < t.requests && 0 < t.listed) by {
        reveal(tables_said);
    }
    lemma_row_ends(t, m, args);
    lemma_rise(t, m, args, q, q + 1);
    lemma_rise(t, m, args, q + 1, t.requests as int);
    lemma_sound(at, g.half, m, args);
    let rows = (t.first(m, args, q)->0, t.first(m, args, q + 1)->0 - 1);
    assert(lines_lie(u, (b, a), f, g) && 0 <= b < u.k.body.len()) by {
        reveal(lines_right);
    }
    assert forall|j: int| rows.0 < j <= rows.1 implies #[trigger] sees_the_last(u, g.own, r, j) && 0
        <= j < item_count(m, args, u.k) by {
        assert(x.is_row(m, args, j, q));
        assert(x.first(m, args, q) == rows.0);
        assert(member_count(m, args, u.k.inputs[g.own.0 as int], j) == x.had(m, args, q) - x.from(
            m,
            args,
            j,
            q,
        )) by {
            reveal(shows_pool);
        }
        assert(carry_eval(m, args, u.k, g.own.0, g.own.2, j) == Some(
            x.had(m, args, q) - x.sees(m, args, j, q) + (j + 1 - rows.0),
        )) by {
            reveal(counts_own_rows);
        }
    }
    assert(each_sees_the_last(u, (b, a), g.own, r, rows)) by {
        reveal(each_sees_the_last);
    }
    lemma_rows_tied(u, (b, a), g.own, r, (rows, i, h));
}

/// **So it is the node's operand**, in one unit.
pub(crate) proof fn lemma_lines_operand(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    read: ListMeaning,
)
    requires
        lines_right(u, (b, a), f, g),
        g.read.is_read(f, read, (g.first(), g.s.dim as int), g.by),
    ensures
        u.operand_is(b, a, OperandMeaning::List(g.of, read)),
{
    reveal(tensors_at);
    let at = g.at(f, u.nodes[b].chip);
    let (x, v, own, c) = (g.s.rows(g.half), at.before(), g.own, at.chip);
    lemma_lines_ready(u, (b, a), f, g);
    lemma_fit(u, at, g.half);
    reveal(lines_right);
    lemma_port_lists_as(u, own.0, x, v, c, g.of);
    lemma_counts_from(u, own.0, own.2, x, v, c);
    assert forall|w: RunStart| (#[trigger] (u.nodes[own.1 as int].m)(w)).ty.element == g.of by {
        reveal(typed_as);
    }
    lemma_extended_operand(u, b, a, own, g.of, v.old_rows(x), v.own_from(x, c));
    reveal(Lowered::operand_is);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies u.operand_there((r, i), (b, a), OperandMeaning::List(g.of, read), c) by {
        assert(u.request_known(r, i, b)) by {
            reveal(Lowered::sources_known);
        }
        lemma_list_is(u, (b, a), f, g, (r, i), read);
        assert(u.operand_there((r, i), (b, a), OperandMeaning::List(g.of, g.list(f, c)), c));
    }
}

// ---------------------------------------------------------------- The check
/// Operand `a` of node `b` is `x`, in each unit of these parts.
#[verifier::opaque]
pub(crate) open spec fn operand_shown(h: HeldAgainst, b: int, a: int, x: OperandMeaning) -> bool {
    forall|u: Lowered| #[trigger] h.is_unit(u) ==> u.operand_is(b, a, x)
}

/// The contract's own words for the operand, and where the walk has its node.
spec fn lines_named(x: NodesAsked<'_>, (b, a): (int, int), g: LinesFound) -> bool {
    let (p, j, count) = g.own;
    let (c, f) = (x.asked.contract, x.f.values());
    &&& read_operand(c.body@[b].args@[a]) == goes_on_up_to_reader((p, j, count))
    &&& p < c.inputs@.len() && is_node_before(x, b, j as int, g.new)
    &&& forall|rd: ByteReading| #[trigger]
        reads_codecs(rd, x.asked.codecs@) ==> shows_pool(
            read_port(c.inputs@[p as int]),
            rd,
            g.s.rows(g.half),
        )
    &&& forall|k: KernelContract, n: nat|
        n < k.inputs.len() && #[trigger] k.inputs[n as int] == read_port(c.inputs@[p as int])
            ==> counts_own_rows(k, n, count, g.s.rows(g.half))
    &&& read_linear(c.items.linear) == param_sum(g.t.rows) && c.items.words@.len() == 0
    &&& is_table(
        x.f.it().program(),
        read_launch(*x.asked.launch),
        f,
        g.table,
        g.kept.slots,
        g.read.rows,
        x.who.nodes@[b].chip as int,
    )
}

/// Node `j` stands before node `b` on its chip, and the program has it as value `v`.
pub(crate) open spec fn is_node_before(x: NodesAsked<'_>, b: int, j: int, v: Val) -> bool {
    &&& 0 <= j < b && x.who.nodes@[j].chip == x.who.nodes@[b].chip
    &&& x.who.nodes@[j].at == (ValueSeen { value: v, bits_of: None, of: SeenAs::Itself })
}

/// The four arrays of one unit.
spec fn lines_arrays(x: NodesAsked<'_>, u: Lowered, b: int, g: LinesFound) -> bool {
    let (f, chip, n) = (x.f.values(), x.who.nodes@[b].chip as int, g.read);
    &&& is_array(u, (f.m)(g.kept.pool), g.s.pool, chip, f.ty(g.kept.pool).shape)
    &&& is_array(u, (f.m)(n.lists), g.s.table, chip, f.ty(n.lists).shape)
    &&& is_array(u, (f.m)(n.lens), g.s.lens, chip, f.ty(n.lens).shape)
    &&& is_array(u, (f.m)(n.starts), g.s.starts, chip, f.ty(n.starts).shape)
}

/// **The list has numbers alone for each row whose whole request is known up to node `b`**, so
/// for the rows that are tied to an item too.
#[verifier::opaque]
pub(crate) open spec fn numbers_told(
    h: HeldAgainst,
    (b, chip): (int, int),
    (of, read): (Element, ListMeaning),
) -> bool {
    forall|u: Lowered, r: ProgramLaunch, i: int|
        #![trigger h.is_unit(u), u.item(r, i)]
        h.is_unit(u) && u.happened(r) && u.item(r, i) && u.request_known(r, i, b) ==> is_list(
            of,
            read(u.start(r), chip, i),
        )
}

/// **Whatever such a read says is operand `a` of node `b`**, which is on chip `chip`, its numbers
/// known as ones of type `of`.
#[verifier::opaque]
pub(crate) open spec fn lines_shown(
    (h, f): (HeldAgainst, ModuleValues),
    (b, a, chip): (int, int, int),
    n: StepLines,
    (run, by): ((int, int), KeptAs),
    of: Element,
) -> bool {
    forall|read: ListMeaning| #[trigger]
        n.is_read(f, read, run, by) ==> operand_shown(h, b, a, OperandMeaning::List(of, read))
            && numbers_told(h, (b, chip), (of, read))
}

/// **The step's tables are right in each launch, those of memory say the same of a row, and all
/// rows of a request in the step are tied**: so what the unit's promise says of one row it says
/// with each of them known. They are tied where a row reads two positions or more.
#[verifier::opaque]
pub(crate) open spec fn step_told(
    (h, f): (HeldAgainst, ModuleValues),
    (n, t): (StepLines, TablesSeen),
    chip: int,
) -> bool {
    forall|u: Lowered, r: ProgramLaunch|
        #![trigger h.is_unit(u), u.happened(r)]
        h.is_unit(u) && u.happened(r) ==> {
            let call = (n.calls(f))(u.start(r), chip);
            &&& call.tables_right(item_count(r.m0, r.args, u.k)) && counts_on(t, r.args)
            &&& t.live(r.args) == item_count(r.m0, r.args, u.k)
            &&& forall|i: int, q: int| #[trigger]
                call.is_row_of(i, q) ==> is_row_of(t, r.m0, r.args, (i, q)) && call.start(q)
                    == t.first(r.m0, r.args, q)->0
            &&& 1 < n.places ==> forall|i: int, k: int, q: int|
                #![trigger call.is_row_of(i, q), call.is_row_of(k, q)]
                call.is_row_of(i, q) && call.is_row_of(k, q) ==> rows_with(u.k, u.unit(r), i, k)
        }
}

/// So much of one read.
pub(crate) proof fn lemma_shown_of(
    (h, f): (HeldAgainst, ModuleValues),
    (b, a, chip): (int, int, int),
    n: StepLines,
    (run, by): ((int, int), KeptAs),
    (of, read): (Element, ListMeaning),
)
    requires
        lines_shown((h, f), (b, a, chip), n, (run, by), of) && n.is_read(f, read, run, by),
    ensures
        operand_shown(h, b, a, OperandMeaning::List(of, read)) && numbers_told(
            h,
            (b, chip),
            (of, read),
        ),
{
    reveal(lines_shown);
}

/// And of one launch.
pub(crate) proof fn lemma_told_of(
    (h, f): (HeldAgainst, ModuleValues),
    (n, t): (StepLines, TablesSeen),
    chip: int,
    (u, r): (Lowered, ProgramLaunch),
)
    requires
        step_told((h, f), (n, t), chip) && h.is_unit(u) && u.happened(r),
    ensures
        ({
            let call = (n.calls(f))(u.start(r), chip);
            &&& call.tables_right(item_count(r.m0, r.args, u.k)) && counts_on(t, r.args)
            &&& t.live(r.args) == item_count(r.m0, r.args, u.k)
            &&& forall|i: int, q: int| #[trigger]
                call.is_row_of(i, q) ==> is_row_of(t, r.m0, r.args, (i, q)) && call.start(q)
                    == t.first(r.m0, r.args, q)->0
            &&& 1 < n.places ==> forall|i: int, k: int, q: int|
                #![trigger call.is_row_of(i, q), call.is_row_of(k, q)]
                call.is_row_of(i, q) && call.is_row_of(k, q) ==> rows_with(u.k, u.unit(r), i, k)
        }),
{
    reveal(step_told);
}

/// **Of each unit of these parts the store is given what stands for the node's numbers.**
#[verifier::opaque]
pub(crate) open spec fn store_brings(
    (h, f): (HeldAgainst, ModuleValues),
    (b, chip): (int, int),
    (new, node): (Val, Val),
    run: (int, int),
    kept: (Element, KeptAs),
) -> bool {
    forall|u: Lowered| #[trigger]
        h.is_unit(u) ==> brings_in(u, (b, chip), ((f.m)(new), (f.m)(node)), run, kept)
}

/// The same of what was found.
spec fn found_brings(x: NodesAsked<'_>, b: int, g: LinesFound) -> bool {
    store_brings(
        (x.held(), x.f.values()),
        (b, x.who.nodes@[b].chip as int),
        (g.kept.new, g.new),
        (g.first() - g.kept.first, g.s.dim as int),
        (g.s.pool.element, g.by),
    )
}

/// What was found is of each unit of these parts.
proof fn lemma_right_lines(x: NodesAsked<'_>, u: Lowered, (b, a): (int, int), g: LinesFound)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip < x.f.it().chips,
        0 <= a < x.asked.contract.body@[b].args@.len() && x.held().is_unit(u),
        g.is_one(x.f.values()) && g.is_seen() && g.is_asked(read_asserts(x.asked.facts@)),
        lines_named(x, (b, a), g) && lines_arrays(x, u, b, g) && found_brings(x, b, g),
    ensures
        lines_right(u, (b, a), x.f.values(), g) && u.nodes[b].chip == x.who.nodes@[b].chip,
{
    let (h, f) = (x.held(), x.f.values());
    let (p, j, count) = g.own;
    lemma_has_types(x.steps);
    x.asked.lemma_reads();
    lemma_unit(h, u);
    assert(u.rd.codecs == u.sem.codecs && u.p == x.f.it().program() && reads_codecs(
        u.rd,
        x.asked.codecs@,
    )) by {
        reveal(HeldAgainst::is_unit);
    }
    assert(u.k.body[b] == read_body_node(h.c.body@[b]));
    assert(u.k.inputs[p as int] == read_port(h.c.inputs@[p as int])) by {
        reveal(read_contract);
    }
    assert(u.nodes[j as int].m == (f.m)(g.new));
    assert(launch_of(u.k) == read_launch(*x.asked.launch));
    assert(brings_in(
        u,
        (b, x.who.nodes@[b].chip as int),
        ((f.m)(g.kept.new), (f.m)(g.new)),
        (g.first() - g.kept.first, g.s.dim as int),
        (g.s.pool.element, g.by),
    )) by {
        reveal(store_brings);
    }
    assert(lines_lie(u, (b, a), f, g));
    reveal(lines_right);
}

/// **What was found is the operand**, in each unit of these parts.
proof fn lemma_found_lines(
    x: NodesAsked<'_>,
    (b, a): (int, int),
    g: LinesFound,
    (from, many): (int, int),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip < x.f.it().chips,
        0 <= a < x.asked.contract.body@[b].args@.len(),
        g.is_one(x.f.values()) && g.is_seen() && g.is_asked(read_asserts(x.asked.facts@)),
        from == g.first() && many == g.s.dim && lines_named(x, (b, a), g) && found_brings(x, b, g),
        forall|u: Lowered| #[trigger] x.held().is_unit(u) ==> lines_arrays(x, u, b, g),
    ensures
        lines_shown(
            (x.held(), x.f.values()),
            (b, a, x.who.nodes@[b].chip as int),
            g.read,
            ((from, many), g.by),
            g.of,
        ),
        step_told((x.held(), x.f.values()), (g.read, g.t), x.who.nodes@[b].chip as int),
{
    let (h, f, chip) = (x.held(), x.f.values(), x.who.nodes@[b].chip as int);
    assert forall|u: Lowered| #[trigger] h.is_unit(u) implies lines_right(u, (b, a), f, g)
        && u.nodes[b].chip == chip by {
        assert(lines_arrays(x, u, b, g));
        lemma_right_lines(x, u, (b, a), g);
    }
    assert forall|read: ListMeaning| #[trigger]
        g.read.is_read(f, read, (from, many), g.by) implies operand_shown(
        h,
        b,
        a,
        OperandMeaning::List(g.of, read),
    ) && numbers_told(h, (b, chip), (g.of, read)) by {
        assert(numbers_told(h, (b, chip), (g.of, read))) by {
            assert forall|u: Lowered, r: ProgramLaunch, i: int|
                #![trigger h.is_unit(u), u.item(r, i)]
                h.is_unit(u) && u.happened(r) && u.item(r, i) && u.request_known(
                    r,
                    i,
                    b,
                ) implies is_list(g.of, read(u.start(r), chip, i)) by {
                lemma_list_known(u, (b, a), f, g, (r, i), read);
            }
            reveal(numbers_told);
        }
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies u.operand_is(
            b,
            a,
            OperandMeaning::List(g.of, read),
        ) by {
            lemma_lines_operand(u, (b, a), f, g, read);
        }
        reveal(operand_shown);
    }
    assert(lines_shown((h, f), (b, a, chip), g.read, ((from, many), g.by), g.of)) by {
        reveal(lines_shown);
    }
    assert forall|u: Lowered, r: ProgramLaunch|
        #![trigger h.is_unit(u), u.happened(r)]
        h.is_unit(u) && u.happened(r) implies {
        let call = (g.read.calls(f))(u.start(r), chip);
        &&& call.tables_right(item_count(r.m0, r.args, u.k)) && counts_on(g.t, r.args)
        &&& g.t.live(r.args) == item_count(r.m0, r.args, u.k)
        &&& forall|i: int, q: int| #[trigger]
            call.is_row_of(i, q) ==> is_row_of(g.t, r.m0, r.args, (i, q)) && call.start(q)
                == g.t.first(r.m0, r.args, q)->0
        &&& 1 < g.read.places ==> forall|i: int, k: int, q: int|
            #![trigger call.is_row_of(i, q), call.is_row_of(k, q)]
            call.is_row_of(i, q) && call.is_row_of(k, q) ==> rows_with(u.k, u.unit(r), i, k)
    } by {
        let (call, at) = ((g.read.calls(f))(u.start(r), chip), g.at(f, chip));
        lemma_lines_store(u, (b, a), f, g, r);
        lemma_lines_ready(u, (b, a), f, g);
        lemma_launch(u, at, r);
        assert(at.read(u.start(r), r.args).call == call);
        lemma_row_ends(g.t, r.m0, r.args);
        lemma_rise(g.t, r.m0, r.args, g.t.on(r.args), g.t.on(r.args));
        assert forall|i: int, q: int| #[trigger] call.is_row_of(i, q) implies is_row_of(
            g.t,
            r.m0,
            r.args,
            (i, q),
        ) && call.start(q) == g.t.first(r.m0, r.args, q)->0 by {
            lemma_row_in_memory(u, (b, a), f, g, r, (i, q));
        }
        if 1 < g.read.places {
            assert forall|i: int, k: int, q: int|
                #![trigger call.is_row_of(i, q), call.is_row_of(k, q)]
                call.is_row_of(i, q) && call.is_row_of(k, q) implies rows_with(
                u.k,
                u.unit(r),
                i,
                k,
            ) by {
                lemma_request_tied(u, (b, a), f, g, r, (i, k, q));
            }
        }
    }
    reveal(step_told);
}

/// The note of the rows that were stored into what is read.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
pub(crate) fn rows_kept_in(notes: &Vec<LoweringNote>, array: Val) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> n < notes@.len() && (
        notes@[n as int] matches LoweringNote::StoredRows(k) && k.value == array),
{
    let mut n = 0;
    while n < notes.len()
        invariant
            n <= notes@.len(),
        decreases notes@.len() - n,
    {
        if let LoweringNote::StoredRows(k) = &notes[n] {
            if k.value.0 == array.0 {
                return Some(n);
            }
        }
        n += 1;
    }
    None
}

/// The refusal of a store that was given other rows, for whoever shows what it was given.
pub(crate) const OTHER_ROWS: &str =
    "the store has other rows than those of the node which the contract names";

/// What the store was given and what the operand goes on with.
pub(crate) struct LinesGiven {
    /// The rows that the store was given.
    pub new: Val,
    /// The number of such a row at which the operand's run begins.
    pub at: u64,
    /// The node with which the operand goes on, `[rows, many]`.
    pub node: Val,
    /// Which it is of the contract's.
    pub node_at: u64,
    /// The type of its numbers.
    pub of: Element,
    /// The step's tables, as the contract's facts speak of them.
    pub tables: TablesSeen,
}

/// Whether integers of this type are read so: by a type as wide, or as bytes.
fn reads_as(kept: Element, by: KeptAs) -> (r: bool)
    ensures
        r ==> match by {
            KeptAs::Bits(of) => float_format(of) && width(of) == width(kept) && (kept is U8
                || kept is U16 || kept is U32),
            KeptAs::Power => kept is U8,
        },
{
    let integer = matches!(kept, Element::U8 | Element::U16 | Element::U32);
    match by {
        KeptAs::Bits(of) => integer && is_float(of) && bytes(of) == bytes(kept),
        KeptAs::Power => matches!(kept, Element::U8),
    }
}

/// The pool that is read, as the step's store was given it, and the arrays that the store and the
/// read go by.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "proofs alone read the note"))]
struct LinesStored {
    /// The pool before the step.
    pool: Lies,
    /// The pages of each request.
    table: Lies,
    /// How many positions each request has.
    lens: Lies,
    /// The first row of each request.
    starts: Lies,
    /// The slots of the rows.
    slots: TableSeen,
    /// The rows that the store was given.
    new: Val,
    /// The number of such a row at which the run begins.
    at: u64,
    /// The store's note.
    kept: Ghost<StoredRowsNote>,
}

/// They are so, and the store brings the run.
#[verifier::opaque]
spec fn lines_stored(
    x: NodesAsked<'_>,
    b: int,
    (n, by): (StepLines, KeptAs),
    (from, many): (u64, u64),
    z: LinesStored,
) -> bool {
    let (f, chip, k) = (x.f.values(), x.who.nodes@[b].chip as int, z.kept@);
    &&& k.holds(f) && k.value == n.array && f.has(k.new) && f.ty(k.pool) == f.ty(n.array)
    &&& k.rows == n.rows && k.wide == n.wide && k.places == n.lines && n.lines % n.page == 0
    &&& k.first <= from && from + many <= k.first + k.many
    &&& z.new == k.new && z.at == from - k.first && f.ty(k.pool).element == z.pool.element
    &&& match by {
        KeptAs::Bits(of) => float_format(of) && width(of) == width(z.pool.element) && (
        z.pool.element is U8 || z.pool.element is U16 || z.pool.element is U32),
        KeptAs::Power => z.pool.element is U8,
    }
    &&& (z.table.element is I32 || z.table.element is I64) && (z.lens.element is I32
        || z.lens.element is I64) && (z.starts.element is I32 || z.starts.element is I64)
    &&& is_table(
        x.f.it().program(),
        read_launch(*x.asked.launch),
        f,
        z.slots,
        k.slots,
        n.rows,
        chip,
    )
    &&& forall|u: Lowered| #[trigger]
        x.held().is_unit(u) ==> {
            &&& is_array(u, (f.m)(k.pool), z.pool, chip, f.ty(k.pool).shape)
            &&& is_array(u, (f.m)(n.lists), z.table, chip, f.ty(n.lists).shape)
            &&& is_array(u, (f.m)(n.lens), z.lens, chip, f.ty(n.lens).shape)
            &&& is_array(u, (f.m)(n.starts), z.starts, chip, f.ty(n.starts).shape)
        }
}

/// What the step stored before the read, and by which arrays.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn find_stored_lines(
    x: NodesAsked<'_>,
    b: usize,
    n: &StepLines,
    by: KeptAs,
    (from, many): (u64, u64),
) -> (r: Result<LinesStored, No>)
    requires
        x.right() && b < x.who.nodes@.len() && x.who.nodes@[b as int].chip < x.f.it().chips,
        n.there(x.f.values()),
    ensures
        r matches Ok(z) ==> lines_stored(x, b as int, (*n, by), (from, many), z),
{
    let chip = x.who.nodes[b].chip;
    // What the step stored before the read.

    let notes = x.f.notes();
    let unstored = "a read of a pool that no store of the step left";
    let Some(own) = rows_kept_in(notes, n.array) else {
        return Err(unstored);
    };
    let LoweringNote::StoredRows(k) = &notes[own] else {
        return Err(unstored);
    };
    if k.rows != n.rows || k.wide != n.wide || k.places != n.lines || n.lines % n.page != 0 {
        return Err("a store of another pool than the one that is read");
    }
    proof {
        reveal(all_hold);
        assert(notes@[own as int].holds(x.f.values()));
        reveal(LoweringNote::holds);
        assert(k.holds(x.f.values()));
        assert(x.f.values().ty(k.slots).shape == seq![n.rows] && x.f.values().ty(n.array)
            == x.f.values().ty(k.pool)) by {
            reveal(StoredRowsNote::holds);
        }
    }
    if from < k.first || from - k.first > k.many || many > k.many - (from - k.first) {
        return Err("numbers of a line that the step's store does not bring");
    }
    let (_, pool) = find_array(x, k.pool, chip)?;
    let table = find_first_rows(x, n.lists, chip)?;
    let (_, lens) = find_array(x, n.lens, chip)?;
    let (_, starts) = find_array(x, n.starts, chip)?;
    if !reads_as(pool.element, by) {
        return Err("a pool of another type than its numbers are read by");
    }
    if !is_word(table.element) || !is_word(lens.element) || !is_word(starts.element) {
        return Err("tables that are no index words");
    }
    let slots = find_table(x.asked, (x.steps.whole(), x.steps), chip, k.slots, n.rows)?;
    let z = LinesStored {
        pool,
        table,
        lens,
        starts,
        slots,
        new: k.new,
        at: from - k.first,
        kept: Ghost(*k),
    };
    proof {
        assert(x.f.values().has(k.new)) by {
            reveal(StoredRowsNote::holds);
        }
        reveal(lines_stored);
    }
    Ok(z)
}

/// What was found, in one word. The operand's own parts are `own`: how the contract names it, the
/// node's value and the type of its numbers.
spec fn lines_found(
    (n, by, k): (StepLines, KeptAs, StoredRowsNote),
    (s, t, table): (PagedSeen, TablesSeen, TableSeen),
    half: int,
    own: ((nat, nat, Affine), Val, Element),
) -> LinesFound {
    LinesFound { read: n, by, kept: k, s, t, table, half, own: own.0, new: own.1, of: own.2 }
}

/// **The port shows the rows from before the step in that pool, and the contract asks of the tables
/// what the store and the read rest on.**
#[verifier::opaque]
spec fn step_seen(
    x: NodesAsked<'_>,
    (p, count): (int, Affine),
    (n, by): (StepLines, KeptAs),
    z: LinesStored,
    (half, many): (int, u64),
    (s, t): (PagedSeen, TablesSeen),
) -> bool {
    let (g, c) = (
        lines_found((n, by, z.kept@), (s, t, z.slots), half, arbitrary()),
        x.asked.contract,
    );
    &&& g.is_seen() && g.is_asked(read_asserts(x.asked.facts@)) && by.is_of(s) && s.dim == many
    &&& s.pool == z.pool && s.table == z.table && s.lens == z.lens && s.starts == z.starts
    &&& forall|rd: ByteReading| #[trigger]
        reads_codecs(rd, x.asked.codecs@) ==> shows_pool(read_port(c.inputs@[p]), rd, s.rows(half))
    &&& forall|k: KernelContract, i: nat|
        i < k.inputs.len() && #[trigger] k.inputs[i as int] == read_port(c.inputs@[p])
            ==> counts_own_rows(k, i, count, s.rows(half))
    &&& read_linear(c.items.linear) == param_sum(t.rows) && c.items.words@.len() == 0
}

/// The port's pool and the step's tables, in the contract's own words.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn find_step_seen(
    x: NodesAsked<'_>,
    b: Ghost<int>,
    (init, count): (usize, &AffineWire),
    (n, by): (&StepLines, KeptAs),
    z: &LinesStored,
    (from, half, many): (Ghost<u64>, u64, u64),
) -> (r: Result<(PagedSeen, TablesSeen), No>)
    requires
        x.right() && init < x.asked.contract.inputs@.len() && 0 < many && n.there(x.f.values()),
        lines_stored(x, b@, (*n, by), (from@, many), *z),
    ensures
        r matches Ok(seen) ==> step_seen(
            x,
            (init as int, read_affine(*count)),
            (*n, by),
            *z,
            (half as int, many),
            seen,
        ),
{
    let port = &x.asked.contract.inputs[init];
    let (pool, table, lens, starts, slots) = (z.pool, z.table, z.lens, z.starts, z.slots);
    let other = "a step whose rows, requests or pages no number of the launch counts";
    let contract = x.asked.contract;
    let served = match &port.pin {
        Some(pin) => is_param(&pin.count),
        None => None,
    };
    let (Some(live), Some(served), Some(on)) = (
        is_param(&contract.items.linear),
        served,
        pages_of(&contract.events[0].writes, pool.buffer.0),
    ) else {
        return Err(other);
    };
    if !contract.items.words.is_empty() || n.requests == 0 || n.listed == 0 {
        return Err(other);
    }
    let pages = n.lines / n.page;
    let (format, powers) = match by {
        KeptAs::Bits(of) => (of, None),
        KeptAs::Power => (Element::U8, Some(port.view.codec)),
    };
    let all = PagedSeen {
        pool,
        format,
        powers,
        table,
        lens,
        starts,
        rows: live,
        served,
        requests: n.requests,
        listed: n.listed,
        pages,
        page: n.page,
        dim: many,
        heads: 1,
        head: many,
        line: Some(n.wide),
        window: None,
    };
    let t = TablesSeen {
        lens,
        starts,
        table,
        slots: slots.at,
        rows: live,
        served,
        pages: on,
        requests: n.requests,
        listed: n.listed,
        page: n.page,
    };
    // The contract's own words for the tables.

    let own = SlotWords { table: slots.at, rows: live, pages: on, positions: n.page };
    let requests = SlotWords { pages: served, ..own };
    if !check_numbers(x.asked, &own, n.rows, pages) || !check_numbers(
        x.asked,
        &requests,
        n.rows,
        n.requests,
    ) {
        return Err("more rows, requests or pages than the arrays have");
    }
    if !asks_all(&own, x.asked.facts, n.rows) {
        return Err("a contract that does not ask of the slots what a store needs");
    }
    let through = "rows that are not read through the window of the text's places";
    let Some(window) = window_of(port, &all) else {
        return Err(through);
    };
    if window.size != n.places || window.size == 0 {
        return Err(through);
    }
    let front = Front { whole: window.whole, first: window.first };
    check_step(x.asked.facts, &t, Some(front))?;
    check_window(x.asked.facts, &t, front, &window, n.rows)?;
    let s = PagedSeen { window: Some(window), ..all };
    check_paged_port(x.asked, port, count, &s, half)?;
    proof {
        reveal(lines_stored);
        let own = lines_found((*n, by, z.kept@), (s, t, z.slots), half as int, arbitrary());
        assert(pages * n.page == n.lines) by {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n.lines as int, n.page as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(pages as int, n.page as int);
        }
        assert(own.is_seen());
        assert(own.is_asked(read_asserts(x.asked.facts@)));
        reveal(step_seen);
    }
    Ok((s, t))
}

/// What was found is of one pool, and the contract names the operand so.
proof fn lemma_lines_named(
    x: NodesAsked<'_>,
    (b, a): (int, int),
    (n, by): (StepLines, KeptAs),
    (from, half, many): (u64, int, u64),
    z: LinesStored,
    (s, t): (PagedSeen, TablesSeen),
    own: ((nat, nat, Affine), Val, Element),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.there(x.f.values()),
        0 < many && 0 <= half && from == half * many && from + many <= n.wide,
        read_operand(x.asked.contract.body@[b].args@[a]) == goes_on_up_to_reader(own.0),
        own.0.0 < x.asked.contract.inputs@.len() && is_node_before(x, b, own.0.1 as int, own.1),
        x.f.values().has(own.1) && float_format(own.2) && typed_as(
            (x.f.values().m)(own.1),
            Ty { element: own.2, shape: seq![n.rows, many] },
        ),
        lines_stored(x, b, (n, by), (from, many), z),
        step_seen(x, (own.0.0 as int, own.0.2), (n, by), z, (half, many), (s, t)),
    ensures
        ({
            let g = lines_found((n, by, z.kept@), (s, t, z.slots), half, own);
            &&& g.is_one(x.f.values()) && g.is_seen() && g.is_asked(read_asserts(x.asked.facts@))
            &&& lines_named(x, (b, a), g) && g.first() == from && s.dim == many
        }),
{
    reveal(read_operand);
    reveal(lines_stored);
    reveal(step_seen);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(many as int, half, 1);
    vstd::arithmetic::mul::lemma_mul_basics(many as int);
}

/// **So the read is the operand**, if the store was given what stands for the node's numbers.
proof fn lemma_kept_given(
    x: NodesAsked<'_>,
    (b, a): (int, int),
    (n, by): (StepLines, KeptAs),
    (from, half, many): (u64, int, u64),
    z: LinesStored,
    (s, t): (PagedSeen, TablesSeen),
    own: ((nat, nat, Affine), Val, Element),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.there(x.f.values()),
        x.who.nodes@[b].chip < x.f.it().chips && 0 <= a < x.asked.contract.body@[b].args@.len(),
        0 < many && 0 <= half && from == half * many && from + many <= n.wide,
        read_operand(x.asked.contract.body@[b].args@[a]) == goes_on_up_to_reader(own.0),
        own.0.0 < x.asked.contract.inputs@.len() && is_node_before(x, b, own.0.1 as int, own.1),
        x.f.values().has(own.1) && float_format(own.2) && typed_as(
            (x.f.values().m)(own.1),
            Ty { element: own.2, shape: seq![n.rows, many] },
        ),
        lines_stored(x, b, (n, by), (from, many), z),
        step_seen(x, (own.0.0 as int, own.0.2), (n, by), z, (half, many), (s, t)),
        store_brings(
            (x.held(), x.f.values()),
            (b, x.who.nodes@[b].chip as int),
            (z.new, own.1),
            (z.at as int, many as int),
            (x.f.values().ty(n.array).element, by),
        ),
    ensures
        lines_shown(
            (x.held(), x.f.values()),
            (b, a, x.who.nodes@[b].chip as int),
            n,
            ((from as int, many as int), by),
            own.2,
        ),
        step_told((x.held(), x.f.values()), (n, t), x.who.nodes@[b].chip as int),
{
    reveal(read_operand);
    let g = lines_found((n, by, z.kept@), (s, t, z.slots), half, own);
    lemma_lines_named(x, (b, a), (n, by), (from, half, many), z, (s, t), own);
    assert(found_brings(x, b, g) && forall|u: Lowered| #[trigger]
        x.held().is_unit(u) ==> lines_arrays(x, u, b, g)) by {
        reveal(lines_stored);
        reveal(step_seen);
    }
    lemma_found_lines(x, (b, a), g, (from as int, many as int));
}

/// **Whether operand `a` of node `b` is what a read of the pool `n` has of each row**, the run of
/// `many` numbers from number `from` of a line on: the port shows the rows from before the step in
/// the pool that the step's store was given, by the tables which the text reads by; the contract
/// asks of these tables what a read of them rests on; and the operand goes on with a node. **It is
/// so if the store was given what stands for that node's numbers**, which the caller shows of what
/// is returned.
///
/// # Errors
/// What of the text or of the contract is another, by its name.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub(crate) fn check_kept_lines(
    x: NodesAsked<'_>,
    (b, a): (usize, usize),
    n: &StepLines,
    by: KeptAs,
    (from, many): (u64, u64),
) -> (r: Result<LinesGiven, No>)
    requires
        x.right() && b < x.who.nodes@.len() && x.who.nodes@[b as int].chip < x.f.it().chips,
        a < x.asked.contract.body@[b as int].args@.len() && n.there(x.f.values()),
    ensures
        r matches Ok(k) ==> {
            let f = x.f.values();
            &&& f.has(k.new) && f.has(k.node) && f.ty(k.node) == (Ty {
                element: k.of,
                shape: seq![n.rows, many],
            }) && typed_as((f.m)(k.node), f.ty(k.node))
            &&& store_brings(
                (x.held(), f),
                (b as int, x.who.nodes@[b as int].chip as int),
                (k.new, k.node),
                (k.at as int, many as int),
                (f.ty(n.array).element, by),
            ) ==> lines_shown(
                (x.held(), f),
                (b as int, a as int, x.who.nodes@[b as int].chip as int),
                *n,
                ((from as int, many as int), by),
                k.of,
            ) && step_told((x.held(), f), (*n, k.tables), x.who.nodes@[b as int].chip as int)
            &&& is_node_before(x, b as int, k.node_at as int, k.node)
        },
{
    proof {
        reveal(read_operand);
    }
    let OperandWire::Extended { init, body, count, own } = &x.asked.contract.body[b].args[a] else {
        return Err("rows that do not go on with the step's own");
    };
    if !super::attended::check_up_to_reader(own) {
        return Err("rows that go on with other rows of the step than all up to its own");
    }
    if *init >= x.asked.contract.inputs.len() as u64 || *body >= b as u64 {
        return Err("a port that the contract has not, or a node that comes later");
    }
    if many == 0 || from % many != 0 || many > n.wide || from > n.wide - many {
        return Err("a run of numbers that no line has at that place");
    }
    let half = from / many;
    let chip = x.who.nodes[b].chip;
    let z = find_stored_lines(x, b, n, by, (from, many))?;
    let (s, t) = find_step_seen(
        x,
        Ghost(b as int),
        (*init as usize, count),
        (n, by),
        &z,
        (Ghost(from), half, many),
    )?;
    // The step's own rows.

    let node = &x.who.nodes[*body as usize];
    if node.chip != chip || node.at.bits_of.is_some() || !node.at.is_itself() {
        return Err("rows that another chip has, or that no operation makes");
    }
    let new = node.at.value;
    let (Some(ty), rows) = (x.steps.ty(new), [n.rows, many]) else {
        return Err(OTHER_ROWS);
    };
    if !is_float(ty.element) || !same_shape(&ty.shape, &rows) {
        return Err(OTHER_ROWS);
    }
    let given = LinesGiven {
        new: z.new,
        at: z.at,
        node: new,
        node_at: *body,
        of: ty.element,
        tables: t,
    };
    proof {
        let (f, own) = (
            x.f.values(),
            ((*init as nat, *body as nat, read_affine(*count)), new, given.of),
        );
        assert(rows@ =~= seq![n.rows, many]);
        assert(f.ty(new) == (Ty { element: given.of, shape: seq![n.rows, many] }));
        lemma_has_types(x.steps);
        assert(typed_as((f.m)(new), f.ty(new))) by {
            reveal(has_types);
            reveal(typed_as);
        }
        assert(f.has(z.new)) by {
            reveal(lines_stored);
        }
        assert(from == half * many) by {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(from as int, many as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(half as int, many as int);
        }
        if store_brings(
            (x.held(), f),
            (b as int, x.who.nodes@[b as int].chip as int),
            (z.new, new),
            (z.at as int, many as int),
            (f.ty(n.array).element, by),
        ) {
            lemma_kept_given(
                x,
                (b as int, a as int),
                (*n, by),
                (from, half as int, many),
                z,
                (s, t),
                own,
            );
        }
    }
    Ok(given)
}

/// Whether the elements are index words.
fn is_word(e: Element) -> (r: bool)
    ensures
        r ==> e is I32 || e is I64,
{
    matches!(e, Element::I32 | Element::I64)
}

} // verus!
