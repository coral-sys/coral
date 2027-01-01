//! **The store of keys and values in a unit**: from the facts that a store's contract has of its
//! slots to what the unit leaves in the pool, in the contract's own words.
//!
//! It joins [`crate::proofs::store`], which speaks of the program's values, to the unit's memory.
//! Both halves of the statement take from it:
//! - **the numbers** (`lemma_pool_output`): each output of the store holds its item's row, where
//!   the item's slot names a place;
//! - **the bytes** (`lemma_pool_comes_back`): an element of the pool that no write view names comes
//!   back as the integer that was there. It is what `rest_comes_back` asks of that result.
//!
//! What is not shown here is a condition, each by its name, since the emitter's own checks of a
//! contract's views are not verified: `slots_said`, `live_fits`, `rows_written` and
//! `names_rows` of the contract, `store_lies` and `points_at` of the program, and `row_bits` of the
//! rows that are stored.
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, num::*, ops::*, unit::*, HloMeaning, RunStart, RunsOwn};
use crate::proofs::{array_places::ArrayIn, store::StoreArrays};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_bytes_back, lemma_place_of, lemma_points_to, points_to},
    bytes::*,
    compose::*,
    module::input,
    outputs::*,
    ports::lemma_one_cell,
    rows::*,
    store::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits, lemma_split_digits};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::Linear;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Scalar, Tensor};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The arrays of a store
/// A pool on one chip, and the table that says where each row goes.
pub ghost struct StoredRows {
    /// Where the pool begins; its elements are those of `t`.
    pub pool: ArrayIn,
    /// Its type, `[pages, positions a page, 2, heads, dim]` in integers.
    pub t: Ty,
    /// The format of the numbers whose bits they are.
    pub format: Element,
    /// Where the table begins, one word a row. The tables of a step lie one behind the other in one
    /// buffer, so that is seldom the buffer's first byte.
    pub table: ArrayIn,
    /// How many words it has.
    pub words: u64,
    /// How many of them the program takes, from the first on.
    pub rows: u64,
    /// How many pages are live, a term over the launch's numbers.
    pub pages: Linear,
}

/// Integer `n` of an array that begins at `a`; not known if a byte is missing.
// verus-lint: allow(no-new-open-spec): one number, which each step's proof names
pub open spec fn integer_in(m: Mem, a: Addr, e: Element, n: int) -> HloNum {
    match element_bytes(m, a, e, n) {
        Some(b) => of_pattern(e, little_endian(b)),
        None => HloNum::Unknown,
    }
}

impl StoredRows {
    /// The positions of all pages.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn places(self) -> int {
        self.t.shape[0] * self.t.shape[1]
    }

    /// The numbers of a key, and of a value.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn long(self) -> int {
        self.t.shape[3] * self.t.shape[4]
    }

    /// Which number of the pool is number `e` of the key (`half` 0) or the value (1) at position
    /// `s`.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn place(self, half: int, s: int, e: int) -> int {
        (s * 2 + half) * self.long() + e
    }

    /// Word `r` of the table in memory `m`.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn said(self, m: Mem, args: Args, r: int) -> HloNum {
        integer_in(m, self.table.begins(args), self.table.element, r)
    }

    /// The slot of row `r`, where its word has a value.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn slot(self, m: Mem, args: Args, r: int) -> int {
        self.said(m, args, r)->Int_0
    }

    /// Byte `j` of a number of the pool.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn byte(self, args: Args, n: int, j: int) -> Addr {
        addr_plus(addr_plus(self.pool.begins(args), n * width(self.t.element)), j)
    }

    /// The types are those of a store.
    #[verifier::opaque]
    pub open spec fn typed(self) -> bool {
        &&& is_pool(self.t) && self.pool.element == self.t.element && (self.table.element is I32
            || self.table.element is I64)
        &&& float_format(self.format) && width(self.format) == width(self.t.element)
        &&& self.rows <= self.words
    }
}

// ---------------------------------------------------------------- What is asked of the contract
/// **The three facts of `kv_rows`**, over the words of the table, `live` rows being the step's.
#[verifier::opaque]
pub open spec fn kv_rows_hold(at: StoredRows, m: Mem, args: Args, live: int) -> bool {
    &&& eval_linear(args, Seq::empty(), at.pages) is Some
    &&& forall|r: int|
        0 <= r < live && 0 <= #[trigger] at.slot(m, args, r) ==> at.slot(m, args, r) < at.t.shape[1]
            * eval_linear(args, Seq::empty(), at.pages)->0
    &&& forall|r: int, q: int|
        0 <= r < q < live && 0 <= #[trigger] at.slot(m, args, r) ==> at.slot(m, args, r)
            != #[trigger] at.slot(m, args, q)
    &&& forall|r: int| live <= r < at.rows ==> #[trigger] at.slot(m, args, r) < 0
}

/// The live rows of a launch: the contract's items, none where it counts below 0.
// verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
pub open spec fn live_rows(k: KernelContract, m: Mem, args: Args) -> int {
    let n = item_count(m, args, k);
    if n < 0 {
        0
    } else {
        n
    }
}

/// **The contract asks them of its launch**, with its own items as the live rows.
#[verifier::opaque]
pub open spec fn slots_said(k: KernelContract, at: StoredRows) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        ints_hold(k.events[0].int_pre, m, args) ==> kv_rows_hold(at, m, args, live_rows(k, m, args))
}

/// **The live ones fit the arrays**: no more pages than the pool has, and no more rows than the
/// program takes of the table. `kv_rows` bounds a slot by the live pages alone.
#[verifier::opaque]
pub open spec fn live_fits(at: StoredRows, args: Args, live: int) -> bool {
    &&& eval_linear(args, Seq::empty(), at.pages) matches Some(p) ==> 0 <= p <= at.t.shape[0]
    &&& live <= at.rows
}

/// **The write views name what each live row stores**: all bytes of its key and of its value, at
/// its slot, in a launch that gives the pool a place.
#[verifier::opaque]
pub open spec fn rows_written(k: KernelContract, at: StoredRows) -> bool {
    forall|m: Mem, args: Args, r: int, half: int, e: int, j: int|
        #![trigger ints_hold(k.events[0].int_pre, m, args), at.byte(args, at.place(half, at.slot(m, args, r), e), j)]
        ints_hold(k.events[0].int_pre, m, args) && args.base.contains_key(at.pool.buffer) && 0 <= r
            < item_count(m, args, k) && 0 <= at.slot(m, args, r) && 0 <= half < 2 && 0 <= e
            < at.long() && 0 <= j < width(at.t.element) ==> views_write_bytes(
            m,
            args,
            k.events[0].writes,
        ).contains(at.byte(args, at.place(half, at.slot(m, args, r), e), j))
}

/// **A view names the numbers of `half` at each row's slot**: a point is a row, 0, a number of the
/// row, a page and a position in it that the row's slot is.
#[verifier::opaque]
pub open spec fn names_rows(rd: ByteReading, v: View, at: StoredRows, half: int) -> bool {
    &&& v.cells.len() == 1 && v.cells[0].buffer == at.pool.buffer && v.cells[0].dtype.width
        == width(at.t.element)
    &&& v.codec == (rd.codec)(at.format)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|m: Mem, args: Args, pt: Point| #[trigger]
        point_ok(m, args, v, pt) ==> {
            let s = pt[3] * at.t.shape[1] + pt[4];
            &&& pt.len() == 5 && pt[1] == 0 && 0 <= pt[2] < at.long()
            &&& 0 <= pt[3] && 0 <= pt[4] < at.t.shape[1]
            &&& at.said(m, args, pt[0]) == HloNum::Int(s)
            &&& eval_affine(m, args, pt, v.cells[0].offset) == Some(
                at.pool.start + at.place(half, s, pt[2]) * width(at.t.element),
            )
        }
}

// ---------------------------------------------------------------- What the program has
/// Where a program has a store: on which chip, which of its results the pool is, which arguments
/// the pool and the table are, and as which inputs of the text.
pub ghost struct PoolStore {
    /// The arrays.
    pub at: StoredRows,
    /// The chip.
    pub chip: int,
    /// The result.
    pub result: int,
    /// The argument that is the pool, and its number among the chip's inputs.
    pub pool: (int, int),
    /// The argument that is the table, and its number among them.
    pub table: (int, int),
    /// What is stored, as [`crate::proofs::store`] has it.
    pub kept: StoreArrays,
}

/// The first `rows` of the `words` words of a table.
// verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
pub open spec fn first_words(x: HloMeaning, e: Element, words: u64, rows: u64) -> HloMeaning {
    if words == rows {
        x
    } else {
        means::slice(sliced_from(1, 0, 0), x, Ty { element: e, shape: seq![rows] })
    }
}

/// Argument `x.0` is an array of type `ty`, whole on chip `c`, where it is input `x.1` of the text.
#[verifier::opaque]
pub open spec fn is_argument(p: Program, x: (int, int), ty: Ty, c: int) -> bool {
    &&& 0 <= x.0 < p.takes.len() && p.takes[x.0].array.ty == ty && !(
    p.takes[x.0].array.place is Parts)
    &&& 0 <= c < p.chips && 0 <= x.1 < those_on(taken_arrays(p), 0).len() && those_on(
        taken_arrays(p),
        c,
    )[x.1] == x.0
}

/// One chip alone has result `g`: it lies there, or is whole on a mesh of one.
// verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
pub open spec fn lies_alone(p: Program, g: int, chip: int) -> bool {
    match p.gives[g].array.place {
        ChipPlace::On(c) => c == chip,
        ChipPlace::Everywhere => p.chips == 1 && chip == 0,
        ChipPlace::Parts(..) => false,
    }
}

/// **The program has the store there**: the pool comes back in place, on its own chip alone, and
/// what comes back is the pool with the rows stored; the table is no result's place, and every chip
/// of the run has it at that input: a store may promise the compiler something of the slots, which
/// has to be true on all of them.
#[verifier::opaque]
pub open spec fn store_lies(p: Program, s: PoolStore) -> bool {
    let at = s.at;
    let words = Ty { element: at.table.element, shape: seq![at.words] };
    &&& at.typed() && 0 <= s.result < p.gives.len()
    &&& p.gives[s.result].array.ty == at.t && lies_alone(p, s.result, s.chip)
    &&& p.gives[s.result].into == ResultPlace::InPlace(s.pool.0)
    &&& is_argument(p, s.pool, at.t, s.chip) && s.kept.pool == input(s.pool.1, at.t)
    &&& forall|c: int| 0 <= c < p.chips ==> #[trigger] is_argument(p, s.table, words, c)
    &&& is_argument(p, s.table, words, s.chip) && s.kept.slots == first_words(
        input(s.table.1, words),
        at.table.element,
        at.words,
        at.rows,
    )
    &&& forall|g: int|
        0 <= g < p.gives.len() ==> (#[trigger] p.gives[g]).into != ResultPlace::InPlace(s.table.0)
}

/// What the chip gives for the pool is one of our own stores of these rows.
#[verifier::opaque]
pub open spec fn outputs_store(p: Program, s: PoolStore) -> bool {
    forall|v: int|
        0 <= v < p.outputs.len() && v < those_on(given_arrays(p), s.chip).len()
            && #[trigger] those_on(given_arrays(p), s.chip)[v] == s.result ==> stores(
            s.at.t,
            s.at.rows,
            s.kept,
            p.outputs[v],
        )
}

/// **What a launch of the unit leaves in the pool**: at each element the number of the row that has
/// its slot, and where no row has it the element that was there ([`stored_at`]). It is of launches
/// alone, in either reading, so a store may rest on all that the contract asks of its launch: one
/// of ours needs the slots ([`lemma_store_leaves`]), a pinned kernel that finds the places itself
/// the tables of the pages too.
#[verifier::opaque]
pub open spec fn leaves_rows(p: Program, rd: ByteReading, k: KernelContract, s: PoolStore) -> bool {
    forall|run: (Args, Mem, bool, RunsOwn), v: int, x: PoolElement|
        launched(p, k, run.0, run.1) && inside(s.at.t.shape, x.index()) && 0 <= v < p.outputs.len()
            && v < those_on(given_arrays(p), s.chip).len() && those_on(given_arrays(p), s.chip)[v]
            == s.result ==> #[trigger] stored_at(
            s.at.t,
            s.at.rows,
            s.kept,
            p.outputs[v],
            world(p, rd, launch_of(k), run.0, run.1, run.2, run.3),
            s.chip,
            x,
        )
}

/// **The launch's pointers to the two are to their first bytes**, by their terms alone.
#[verifier::opaque]
pub open spec fn points_at(p: Program, k: KernelContract, s: PoolStore) -> bool {
    &&& points_to(launch_of(k), p.takes[s.pool.0].slot, s.at.pool)
    &&& points_to(launch_of(k), p.takes[s.table.0].slot, s.at.table)
}

/// **The program has the table there**, whole and at that input on every chip of the run, the
/// store's chip one of them, and what it stores by are the table's first words. Of the pool and of
/// a result nothing is said.
#[verifier::opaque]
pub open spec fn table_lies(p: Program, k: KernelContract, s: PoolStore) -> bool {
    let at = s.at;
    let words = Ty { element: at.table.element, shape: seq![at.words] };
    &&& at.typed() && is_argument(p, s.table, words, s.chip)
    &&& forall|c: int| 0 <= c < p.chips ==> #[trigger] is_argument(p, s.table, words, c)
    &&& points_to(launch_of(k), p.takes[s.table.0].slot, at.table)
    &&& s.kept.slots == first_words(input(s.table.1, words), at.table.element, at.words, at.rows)
}

/// A store that the program has has its table there.
pub(crate) proof fn lemma_table_lies(p: Program, k: KernelContract, s: PoolStore)
    requires
        store_lies(p, s) && points_at(p, k, s),
    ensures
        table_lies(p, k, s),
{
    reveal(store_lies);
    reveal(points_at);
    reveal(table_lies);
}

/// So in a launch whose arrays have places the two are there.
#[verifier::opaque]
spec fn stands_there(p: Program, k: KernelContract, s: PoolStore, m: Mem, args: Args) -> bool {
    let l = launch_of(k);
    &&& args.base.contains_key(s.at.pool.buffer) && args.base.contains_key(s.at.table.buffer)
    &&& taken_at(p, l, args, m, s.pool.0) == Some(s.at.pool.begins(args))
    &&& taken_at(p, l, args, m, s.table.0) == Some(s.at.table.begins(args))
}

/// **What holds of every launch that starts**: its live rows and pages fit the store's arrays.
#[verifier::opaque]
pub open spec fn launch_fits(k: KernelContract, at: StoredRows) -> bool {
    forall|args: Args, m: Mem| #[trigger]
        ints_hold(k.events[0].int_pre, m, args) ==> live_fits(at, args, live_rows(k, m, args))
}

// ---------------------------------------------------------------- From memory to the values
/// The two pointers in one launch.
proof fn lemma_stands(p: Program, k: KernelContract, s: PoolStore, args: Args, m: Mem)
    requires
        store_lies(p, s),
        points_at(p, k, s),
        launched(p, k, args, m),
    ensures
        stands_there(p, k, s, m, args),
{
    reveal(points_at);
    reveal(stands_there);
    assert(0 <= s.pool.0 < p.takes.len() && 0 <= s.table.0 < p.takes.len()) by {
        reveal(store_lies);
        reveal(is_argument);
    }
    assert(taken_at(p, launch_of(k), args, m, s.pool.0) is Some && taken_at(
        p,
        launch_of(k),
        args,
        m,
        s.table.0,
    ) is Some) by {
        reveal(placed);
    }
    lemma_points_to(launch_of(k), p.takes[s.pool.0].slot, s.at.pool, args, m);
    lemma_points_to(launch_of(k), p.takes[s.table.0].slot, s.at.table, args, m);
}

/// An argument that lies whole on a chip has there the integers of memory, in both readings.
pub(crate) proof fn lemma_argument_at(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    run: (Args, Mem, bool, RunsOwn),
    x: (int, int),
    (ty, c): (Ty, int),
    i: HloIndex,
)
    requires
        is_argument(p, x, ty, c),
        !float_format(ty.element),
        taken_at(p, launch_of(k), run.0, run.1, x.0) is Some,
        inside(ty.shape, i),
    ensures
        (input(x.1, ty)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)).at)(c, i)
            == integer_in(
            run.1,
            taken_at(p, launch_of(k), run.0, run.1, x.0)->0,
            ty.element,
            flat(ty.shape, i),
        ),
{
    reveal(world);
    reveal(is_argument);
}

/// Each element of an argument has a value when the program is launched.
pub(crate) proof fn lemma_argument_there(
    p: Program,
    k: KernelContract,
    args: Args,
    m: Mem,
    t: int,
    n: int,
)
    requires
        launched(p, k, args, m),
        0 <= t < p.takes.len(),
        0 <= n < volume(p.takes[t].array.ty.shape),
    ensures
        element_bytes(
            m,
            taken_at(p, launch_of(k), args, m, t)->0,
            p.takes[t].array.ty.element,
            n,
        ) is Some,
{
    let ty = p.takes[t].array.ty;
    let (a, w) = (taken_at(p, launch_of(k), args, m, t)->0, width(ty.element) as int);
    assert forall|j: int| 0 <= j < width(ty.element) implies #[trigger] m.bytes.contains_key(
        addr_plus(addr_plus(a, n * width(ty.element)), j),
    ) by {
        lemma_digits(n as nat, volume(ty.shape) as nat, j as nat, w as nat);
        lemma_mul_nonnegative(n, w);
        reveal(filled);
        assert(array_bytes(a, ty).contains(addr_plus(addr_plus(a, n * w), j)));
    }
}

/// The program's slots are the table's words, each of them known, on every chip `c`.
pub(crate) proof fn lemma_slots_on(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: PoolStore,
    run: (Args, Mem, bool, RunsOwn),
    (c, r): (int, int),
)
    requires
        table_lies(p, k, s),
        launched(p, k, run.0, run.1),
        0 <= c < p.chips,
        0 <= r < s.at.rows,
    ensures
        ({
            let slots = (s.kept.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3));
            &&& slots.ty == (Ty { element: s.at.table.element, shape: seq![s.at.rows] })
            &&& index_at(slots, c, r) == s.at.said(run.1, run.0, r)
            &&& s.at.said(run.1, run.0, r) is Int
        }),
{
    let (at, args, m) = (s.at, run.0, run.1);
    let words = Ty { element: at.table.element, shape: seq![at.words] };
    let w = world(p, rd, launch_of(k), args, m, run.2, run.3);
    let whole = input(s.table.1, words);
    reveal(table_lies);
    reveal(StoredRows::typed);
    assert(is_argument(p, s.table, words, c));
    assert(0 <= s.table.0 < p.takes.len()) by {
        reveal(is_argument);
    }
    assert(taken_at(p, launch_of(k), args, m, s.table.0) is Some) by {
        reveal(placed);
    }
    lemma_points_to(launch_of(k), p.takes[s.table.0].slot, at.table, args, m);
    assert(inside(words.shape, seq![r])) by {
        reveal(inside);
    }
    lemma_argument_at(p, rd, k, run, s.table, (words, c), seq![r]);
    lemma_one(at.words, r);
    assert(p.takes[s.table.0].array.ty == words && 0 <= s.table.0 < p.takes.len()) by {
        reveal(is_argument);
    }
    lemma_argument_there(p, k, args, m, s.table.0, r);
    let b = element_bytes(m, at.table.begins(args), at.table.element, r)->0;
    lemma_same_bytes(rd, at.table.element, b, b);
    if at.words != at.rows {
        let from = sliced_from(1, 0, 0);
        assert(Seq::new(seq![r].len(), |d: int| seq![r][d] + from[d]) =~= seq![r]);
        assert((s.kept.slots)(w) == slice(
            w,
            from,
            whole(w),
            Ty { element: at.table.element, shape: seq![at.rows] },
        ));
    }
}

/// The same on the pool's own chip.
pub(crate) proof fn lemma_slots_are(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: PoolStore,
    run: (Args, Mem, bool, RunsOwn),
    r: int,
)
    requires
        table_lies(p, k, s),
        launched(p, k, run.0, run.1),
        0 <= r < s.at.rows,
    ensures
        ({
            let slots = (s.kept.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3));
            &&& slots.ty == (Ty { element: s.at.table.element, shape: seq![s.at.rows] })
            &&& index_at(slots, s.chip, r) == s.at.said(run.1, run.0, r)
            &&& s.at.said(run.1, run.0, r) is Int
        }),
{
    assert(0 <= s.chip < p.chips) by {
        reveal(table_lies);
        reveal(is_argument);
    }
    lemma_slots_on(p, rd, k, s, run, (s.chip, r));
}

/// The place of an index of one number.
pub(crate) proof fn lemma_one(words: u64, r: int)
    requires
        0 <= r < words,
    ensures
        flat(seq![words], seq![r]) == r,
        volume(seq![words]) == words,
{
    reveal_with_fuel(flat, 2);
    reveal_with_fuel(volume, 2);
    assert(seq![words].drop_last() =~= Seq::<u64>::empty());
    assert(seq![r].drop_last() =~= Seq::<int>::empty());
    vstd::arithmetic::mul::lemma_mul_basics(words as int);
}

/// **From the contract's facts to what the store asks**: the words that the program takes are slots
/// as `keep` asks them, the unit's items being the live rows.
pub proof fn lemma_slots_asked(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: PoolStore,
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        store_lies(p, s),
        launched(p, k, run.0, run.1),
        slots_said(k, s.at),
        launch_fits(k, s.at),
        points_at(p, k, s),
    ensures
        slots_asked(
            (s.kept.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
            s.chip,
            live_rows(k, run.1, run.0),
            s.at.places(),
        ),
{
    lemma_table_lies(p, k, s);
    lemma_table_asked(p, rd, k, s, run);
}

/// The same of a table alone, whatever becomes of the pool.
pub proof fn lemma_table_asked(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: PoolStore,
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        table_lies(p, k, s),
        launched(p, k, run.0, run.1),
        slots_said(k, s.at),
        launch_fits(k, s.at),
    ensures
        slots_asked(
            (s.kept.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
            s.chip,
            live_rows(k, run.1, run.0),
            s.at.places(),
        ),
{
    let (at, args, m) = (s.at, run.0, run.1);
    let live = live_rows(k, m, args);
    let slots = (s.kept.slots)(world(p, rd, launch_of(k), args, m, run.2, run.3));
    let c = s.chip;
    assert(live_fits(at, args, live)) by {
        reveal(launch_fits);
    }
    assert(kv_rows_hold(at, m, args, live)) by {
        reveal(slots_said);
    }
    assert(at.typed()) by {
        reveal(table_lies);
    }
    reveal(StoredRows::typed);
    reveal(is_pool);
    assert(at.rows > 0 ==> slots.ty == (Ty { element: at.table.element, shape: seq![at.rows] }))
        by {
        if at.rows > 0 {
            lemma_slots_are(p, rd, k, s, run, 0);
        }
    }
    assert(slots.ty == (Ty { element: at.table.element, shape: seq![at.rows] })) by {
        reveal(table_lies);
    }
    assert forall|r: int| 0 <= r < at.rows implies (#[trigger] index_at(slots, c, r)) is Int
        && slot_of(slots, c, r) == at.slot(m, args, r) by {
        lemma_slots_are(p, rd, k, s, run, r);
    }
    assert(live <= at.rows) by {
        reveal(live_fits);
    }
    let pages = eval_linear(args, Seq::empty(), at.pages)->0;
    assert(at.t.shape[1] * pages <= at.places()) by {
        reveal(live_fits);
        reveal(kv_rows_hold);
        lemma_mul_inequality(pages, at.t.shape[0] as int, at.t.shape[1] as int);
        lemma_mul_is_commutative(pages, at.t.shape[1] as int);
    }
    assert(slots_known(slots, c)) by {
        reveal(slots_known);
    }
    assert(slots_in_pool(slots, c, live, at.places())) by {
        reveal(slots_in_pool);
        reveal(kv_rows_hold);
        assert forall|r: int| 0 <= r < live && 0 <= #[trigger] slot_of(slots, c, r) implies slot_of(
            slots,
            c,
            r,
        ) < at.places() by {
            assert(index_at(slots, c, r) is Int);
            assert(0 <= at.slot(m, args, r));
        }
    }
    assert(slots_apart(slots, c, live)) by {
        reveal(slots_apart);
        reveal(kv_rows_hold);
        assert forall|r: int, q: int|
            0 <= r < q < live && 0 <= #[trigger] slot_of(slots, c, r) implies slot_of(slots, c, r)
            != #[trigger] slot_of(slots, c, q) by {
            assert(index_at(slots, c, r) is Int && index_at(slots, c, q) is Int);
            assert(at.slot(m, args, r) != at.slot(m, args, q));
        }
    }
    assert(none_past(slots, c, live)) by {
        reveal(none_past);
        reveal(kv_rows_hold);
        assert forall|r: int| live <= r < slots.ty.shape[0] implies #[trigger] slot_of(slots, c, r)
            < 0 by {
            if 0 <= r {
                assert(index_at(slots, c, r) is Int);
                assert(at.slot(m, args, r) < 0);
            }
        }
    }
    reveal(slots_asked);
}

/// **The same of every chip of the run**, which all have the one table.
pub proof fn lemma_slots_asked_everywhere(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: PoolStore,
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        store_lies(p, s),
        launched(p, k, run.0, run.1),
        slots_said(k, s.at),
        launch_fits(k, s.at),
        points_at(p, k, s),
    ensures
        slots_asked_everywhere(
            (s.kept.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
            p.chips,
            s.at.places(),
        ),
{
    assert(table_lies(p, k, s)) by {
        reveal(store_lies);
        reveal(points_at);
        reveal(table_lies);
    }
    lemma_table_asked_everywhere(p, rd, k, s, run);
}

/// The same of a table alone, whatever becomes of the pool.
pub proof fn lemma_table_asked_everywhere(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: PoolStore,
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        table_lies(p, k, s),
        launched(p, k, run.0, run.1),
        slots_said(k, s.at),
        launch_fits(k, s.at),
    ensures
        slots_asked_everywhere(
            (s.kept.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
            p.chips,
            s.at.places(),
        ),
{
    let (at, args, m) = (s.at, run.0, run.1);
    let live = live_rows(k, m, args);
    let slots = (s.kept.slots)(world(p, rd, launch_of(k), args, m, run.2, run.3));
    lemma_table_asked(p, rd, k, s, run);
    assert(live_fits(at, args, live)) by {
        reveal(launch_fits);
    }
    assert(live <= at.rows) by {
        reveal(live_fits);
    }
    assert(slots.ty == (Ty { element: at.table.element, shape: seq![at.rows] })) by {
        reveal(table_lies);
    }
    reveal(slots_asked_everywhere);
    assert forall|c: int| 0 <= c < p.chips implies #[trigger] some_live_asked(
        slots,
        c,
        at.places(),
    ) by {
        assert forall|r: int| 0 <= r < at.rows implies #[trigger] index_at(slots, c, r) == index_at(
            slots,
            s.chip,
            r,
        ) by {
            lemma_slots_on(p, rd, k, s, run, (c, r));
            lemma_slots_are(p, rd, k, s, run, r);
        }
        lemma_same_slots(slots, (s.chip, c), live, at.places());
        reveal(some_live_asked);
    }
}

// ---------------------------------------------------------------- The pool that is left
/// Where an element of the pool stands in it.
proof fn lemma_element_place(at: StoredRows, x: PoolElement)
    requires
        is_pool(at.t),
        inside(at.t.shape, x.index()),
    ensures
        flat(at.t.shape, x.index()) == at.place(x.half, x.slot(at.t), x.in_row(at.t)),
        0 <= x.half < 2,
        0 <= x.slot(at.t),
        0 <= x.in_row(at.t) < at.long(),
{
    let (s, i) = (at.t.shape, x.index());
    reveal(is_pool);
    reveal(inside);
    assert(0 <= i[0] < s[0] && 0 <= i[1] < s[1] && 0 <= i[2] < s[2] && 0 <= i[3] < s[3] && 0 <= i[4]
        < s[4]);
    assert(s =~= seq![s[0], s[1], s[2], s[3]].push(s[4]));
    assert(i =~= seq![x.page, x.position, x.half, x.head].push(x.number));
    lemma_flat_four(seq![s[0], s[1], s[2], s[3]], seq![x.page, x.position, x.half, x.head]);
    lemma_flat_more(
        seq![s[0], s[1], s[2], s[3]],
        seq![x.page, x.position, x.half, x.head],
        s[4],
        x.number,
    );
    lemma_digits(x.head as nat, s[3] as nat, x.number as nat, s[4] as nat);
    lemma_mul_nonnegative(x.head, s[4] as int);
    lemma_mul_nonnegative(x.page, s[1] as int);
    let before = x.slot(at.t) * 2 + x.half;
    lemma_mul_is_distributive_add_other_way(s[4] as int, before * s[3], x.head);
    lemma_mul_is_associative(before, s[3] as int, s[4] as int);
}

/// An index into the pool is an element's.
proof fn lemma_element_of(t: Ty, i: HloIndex) -> (x: PoolElement)
    requires
        is_pool(t),
        inside(t.shape, i),
    ensures
        x.index() == i,
{
    reveal(is_pool);
    reveal(inside);
    let x = PoolElement { page: i[0], position: i[1], half: i[2], head: i[3], number: i[4] };
    assert(x.index() =~= i);
    x
}

/// What an output that is our own store says of an element of the pool, in either reading.
proof fn lemma_stored_there(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: PoolStore,
    run: (Args, Mem, bool, RunsOwn),
    v: int,
    x: PoolElement,
)
    requires
        store_lies(p, s) && outputs_store(p, s),
        launched(p, k, run.0, run.1),
        slots_said(k, s.at),
        launch_fits(k, s.at),
        points_at(p, k, s),
        inside(s.at.t.shape, x.index()),
        0 <= v < p.outputs.len() && v < those_on(given_arrays(p), s.chip).len(),
        those_on(given_arrays(p), s.chip)[v] == s.result,
    ensures
        stored_at(
            s.at.t,
            s.at.rows,
            s.kept,
            p.outputs[v],
            world(p, rd, launch_of(k), run.0, run.1, run.2, run.3),
            s.chip,
            x,
        ),
{
    lemma_slots_asked(p, rd, k, s, run);
    lemma_slots_asked_everywhere(p, rd, k, s, run);
    reveal(outputs_store);
    reveal(stores);
    let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
    assert(slots_asked(
        (s.kept.slots)(w),
        s.chip,
        live_rows(k, run.1, run.0),
        s.at.t.shape[0] * s.at.t.shape[1],
    ));
    assert(w.chips == p.chips) by {
        reveal(world);
    }
    assert(slots_asked_everywhere((s.kept.slots)(w), w.chips, s.at.t.shape[0] * s.at.t.shape[1]));
}

/// **A store of ours leaves the rows** in each launch of the unit.
pub proof fn lemma_store_leaves(p: Program, rd: ByteReading, k: KernelContract, s: PoolStore)
    requires
        store_lies(p, s) && outputs_store(p, s),
        slots_said(k, s.at) && launch_fits(k, s.at) && points_at(p, k, s),
    ensures
        leaves_rows(p, rd, k, s),
{
    reveal(leaves_rows);
    assert forall|run: (Args, Mem, bool, RunsOwn), v: int, x: PoolElement|
        launched(p, k, run.0, run.1) && inside(s.at.t.shape, x.index()) && 0 <= v < p.outputs.len()
            && v < those_on(given_arrays(p), s.chip).len() && those_on(given_arrays(p), s.chip)[v]
            == s.result implies #[trigger] stored_at(
        s.at.t,
        s.at.rows,
        s.kept,
        p.outputs[v],
        world(p, rd, launch_of(k), run.0, run.1, run.2, run.3),
        s.chip,
        x,
    ) by {
        lemma_stored_there(p, rd, k, s, run, v, x);
    }
}

/// What one chip's output says of an element of the pool, in either reading.
proof fn lemma_left_at(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: PoolStore,
    run: (Args, Mem, bool, RunsOwn),
    v: int,
    x: PoolElement,
)
    requires
        leaves_rows(p, rd, k, s),
        launched(p, k, run.0, run.1),
        inside(s.at.t.shape, x.index()),
        0 <= v < p.outputs.len() && v < those_on(given_arrays(p), s.chip).len(),
        those_on(given_arrays(p), s.chip)[v] == s.result,
    ensures
        stored_at(
            s.at.t,
            s.at.rows,
            s.kept,
            p.outputs[v],
            world(p, rd, launch_of(k), run.0, run.1, run.2, run.3),
            s.chip,
            x,
        ),
{
    reveal(leaves_rows);
}

/// **The bytes**: an element of the pool that no write view names comes back as the integer that
/// was there. It is what [`UnitBytes::rest_comes_back`] asks of this result.
pub proof fn lemma_pool_comes_back(u: UnitBytes, s: PoolStore, args: Args, m0: Mem, n: int)
    requires
        store_lies(u.p, s) && leaves_rows(u.p, u.rd, u.k, s),
        slots_said(u.k, s.at),
        launch_fits(u.k, s.at),
        points_at(u.p, u.k, s),
        rows_written(u.k, s.at),
        u.starts(args, m0),
        u.has_element(s.result, n),
        !u.is_named(args, m0, s.result, n),
    ensures
        u.p.gives[s.result].into is InPlace,
        u.bytes_in(args, m0, m0, s.result, n) matches Some(b) ==> u.makes_bits(
            args,
            m0,
            s.result,
            n,
            b,
        ),
{
    let (at, g, l) = (s.at, s.result, launch_of(u.k));
    assert(launched(u.p, u.k, args, m0)) by {
        reveal(UnitBytes::starts);
    }
    lemma_stands(u.p, u.k, s, args, m0);
    assert(at.typed() && u.p.gives[g].array.ty == at.t && lies_alone(u.p, g, s.chip)
        && u.p.gives[g].into == ResultPlace::InPlace(s.pool.0)) by {
        reveal(store_lies);
    }
    assert(is_pool(at.t)) by {
        reveal(StoredRows::typed);
    }
    assert(given_at(u.p, l, args, m0, g) == Some(at.pool.begins(args))) by {
        reveal(stands_there);
    }
    let there = u.bytes_in(args, m0, m0, g, n);
    if there is Some {
        let b = there->0;
        assert forall|by: (int, int, HloIndex), own: RunsOwn| #[trigger]
            u.stands_at(g, n, by) && #[trigger] is_own(own) implies (u.p.outputs[by.1](
            u.start(args, m0, own),
        ).at)(by.0, by.2) == element_of(u.rd, at.t.element, b) by {
            lemma_stays_at(u, s, args, m0, n, (by, own));
        }
        reveal(UnitBytes::makes_bits);
        reveal(is_pool);
    }
}

/// One chip's copy of such an element.
proof fn lemma_stays_at(
    u: UnitBytes,
    s: PoolStore,
    args: Args,
    m0: Mem,
    n: int,
    at_own: ((int, int, HloIndex), RunsOwn),
)
    requires
        store_lies(u.p, s) && leaves_rows(u.p, u.rd, u.k, s),
        slots_said(u.k, s.at),
        launch_fits(u.k, s.at),
        points_at(u.p, u.k, s),
        rows_written(u.k, s.at),
        u.starts(args, m0),
        !u.is_named(args, m0, s.result, n),
        u.stands_at(s.result, n, at_own.0),
        u.bytes_in(args, m0, m0, s.result, n) is Some,
    ensures
        (u.p.outputs[at_own.0.1](u.start(args, m0, at_own.1)).at)(at_own.0.0, at_own.0.2)
            == element_of(u.rd, s.at.t.element, u.bytes_in(args, m0, m0, s.result, n)->0),
{
    let (by, own) = at_own;
    let (at, g, l, run) = (s.at, s.result, launch_of(u.k), (args, m0, u.exact, own));
    let w = u.start(args, m0, own);
    let live = live_rows(u.k, m0, args);
    assert(launched(u.p, u.k, args, m0)) by {
        reveal(UnitBytes::starts);
    }
    lemma_stands(u.p, u.k, s, args, m0);
    assert(live_fits(at, args, live)) by {
        reveal(launch_fits);
    }
    assert(at.typed() && u.p.gives[g].array.ty == at.t && lies_alone(u.p, g, s.chip)
        && u.p.gives[g].into == ResultPlace::InPlace(s.pool.0) && is_argument(
        u.p,
        s.pool,
        at.t,
        s.chip,
    ) && s.kept.pool == input(s.pool.1, at.t)) by {
        reveal(store_lies);
    }
    assert(is_pool(at.t)) by {
        reveal(StoredRows::typed);
    }
    assert(by.0 == s.chip && inside(at.t.shape, by.2) && flat(at.t.shape, by.2) == n && 0 <= by.1
        < u.p.outputs.len() && by.1 < those_on(given_arrays(u.p), s.chip).len() && those_on(
        given_arrays(u.p),
        s.chip,
    )[by.1] == g) by {
        reveal(UnitBytes::stands_at);
    }
    let x = lemma_element_of(at.t, by.2);
    lemma_element_place(at, x);
    lemma_left_at(u.p, u.rd, u.k, s, run, by.1, x);
    let here = HloNum::Int(x.slot(at.t));
    lemma_table_lies(u.p, u.k, s);
    assert forall|r: int| 0 <= r < at.rows implies #[trigger] index_at((s.kept.slots)(w), s.chip, r)
        != here by {
        lemma_slots_are(u.p, u.rd, u.k, s, run, r);
        if index_at((s.kept.slots)(w), s.chip, r) == here {
            assert(at.slot(m0, args, r) == x.slot(at.t));
            assert(r < live) by {
                assert(kv_rows_hold(at, m0, args, live)) by {
                    reveal(slots_said);
                }
                reveal(kv_rows_hold);
            }
            lemma_named(u, s, args, m0, r, x);
        }
    }
    assert((u.p.outputs[by.1](w).at)(s.chip, by.2) == ((s.kept.pool)(w).at)(s.chip, by.2)) by {
        reveal(stored_at);
    }
    assert(!float_format(at.t.element)) by {
        reveal(is_pool);
    }
    assert(taken_at(u.p, l, args, m0, s.pool.0) == Some(at.pool.begins(args))) by {
        reveal(stands_there);
    }
    lemma_argument_at(u.p, u.rd, u.k, run, s.pool, (at.t, s.chip), by.2);
}

/// The write views name each byte of an element at a live row's slot.
proof fn lemma_named(u: UnitBytes, s: PoolStore, args: Args, m0: Mem, r: int, x: PoolElement)
    requires
        store_lies(u.p, s),
        stands_there(u.p, u.k, s, m0, args),
        rows_written(u.k, s.at),
        ints_hold(u.k.events[0].int_pre, m0, args),
        0 <= r < item_count(m0, args, u.k),
        inside(s.at.t.shape, x.index()),
        s.at.slot(m0, args, r) == x.slot(s.at.t),
    ensures
        u.is_named(args, m0, s.result, flat(s.at.t.shape, x.index())),
{
    let (at, g) = (s.at, s.result);
    assert(at.typed() && u.p.gives[g].array.ty == at.t && u.p.gives[g].into == ResultPlace::InPlace(
        s.pool.0,
    )) by {
        reveal(store_lies);
    }
    assert(is_pool(at.t)) by {
        reveal(StoredRows::typed);
    }
    lemma_element_place(at, x);
    let n = flat(at.t.shape, x.index());
    assert(given_at(u.p, launch_of(u.k), args, m0, g) == Some(at.pool.begins(args))
        && args.base.contains_key(at.pool.buffer)) by {
        reveal(stands_there);
    }
    assert forall|j: int| 0 <= j < width(u.element(g)) implies views_write_bytes(
        m0,
        args,
        u.k.events[0].writes,
    ).contains(#[trigger] addr_plus(u.at(args, m0, g, n), j)) by {
        reveal(rows_written);
        assert(addr_plus(u.at(args, m0, g, n), j) == at.byte(
            args,
            at.place(x.half, at.slot(m0, args, r), x.in_row(at.t)),
            j,
        ));
    }
    reveal(UnitBytes::is_named);
}

// ---------------------------------------------------------------- The numbers
/// **Row `i` of what is stored has the bits of the numbers `want`**: read in the pool's format they
/// are those.
#[verifier::opaque]
pub open spec fn row_bits(
    w: RunStart,
    given: HloValue,
    c: int,
    i: int,
    of: (Element, Element),
    want: Tensor,
) -> bool {
    forall|e: int|
        0 <= e < want.len() ==> rebitten(w.decode, #[trigger] cell(given, c, i, e), of.0, of.1)
            == HloNum::Real(want[e])
}

/// A row that has the numbers as C3 says it (`has_row`) has their bits.
pub proof fn lemma_row_has_bits(
    w: RunStart,
    given: HloValue,
    c: int,
    i: int,
    of: (Element, Element),
    want: Tensor,
)
    requires
        given.ty.element == of.0 && !float_format(of.0) && float_format(of.1),
        has_row(given, c, i, of.1, want),
    ensures
        row_bits(w, given, c, i, of, want),
{
    reveal(has_row);
    reveal(row_bits);
    reveal(rebitten);
    assert forall|e: int| 0 <= e < want.len() implies rebitten(
        w.decode,
        #[trigger] cell(given, c, i, e),
        of.0,
        of.1,
    ) == HloNum::Real(want[e]) by {
        assert(is_number(cell(given, c, i, e), given.ty.element, of.1, want[e]));
    }
}

/// Bytes that hold an integer whose bits are a number read as that number.
pub(crate) proof fn lemma_bits_read(
    rd: ByteReading,
    w: RunStart,
    of: (Element, Element),
    n: HloNum,
    bytes: Seq<u8>,
    q: real,
)
    requires
        w.decode == (|e: Element, n: int| float_of(rd, e, bytes_of(n, width(e)))),
        of.0 is U16 || of.0 is U32,
        float_format(of.1) && width(of.1) == width(of.0),
        bytes.len() == width(of.0),
        holds_element(rd, of.0, n, bytes),
        rebitten(w.decode, n, of.0, of.1) == HloNum::Real(q),
    ensures
        float_of(rd, of.1, bytes) == HloNum::Real(q),
{
    reveal(rebitten);
    if let HloNum::Int(k) = n {
        lemma_same_bytes(rd, of.0, bytes, bytes);
        lemma_bytes_back(bytes);
        let p = little_endian(bytes);
        assert(element_of(rd, of.0, bytes) == HloNum::Int(k));
        lemma_patterns(of.0, bytes);
        assert(k == p);
        vstd::arithmetic::div_mod::lemma_small_mod(p as nat, patterns(of.0) as nat);
        assert((w.decode)(of.1, pattern(of.0, k)) == float_of(rd, of.1, bytes_of(p, width(of.1))));
    }
}

/// A run changes no word of the table: no result lies over it.
proof fn lemma_table_stays(u: Lowered, r: ProgramLaunch, s: PoolStore, i: int)
    requires
        u.happened(r),
        store_lies(u.p, s),
        stands_there(u.p, u.k, s, r.m0, r.args),
        0 <= i < s.at.rows,
    ensures
        s.at.said(r.m1, r.args, i) == s.at.said(r.m0, r.args, i),
{
    let (at, l) = (s.at, launch_of(u.k));
    let ty = Ty { element: at.table.element, shape: seq![at.words] };
    let (a, n) = (at.table.begins(r.args), width(at.table.element));
    assert(launched(u.p, u.k, r.args, r.m0) && same_outside(
        r.m0,
        r.m1,
        given_bytes(u.p, l, r.args, r.m0),
    )) by {
        reveal(Lowered::happened);
        reveal(ran_by);
    }
    assert(0 <= s.table.0 < u.p.takes.len() && u.p.takes[s.table.0].array.ty == ty && i < at.words)
        by {
        reveal(store_lies);
        reveal(StoredRows::typed);
        reveal(is_argument);
    }
    assert(taken_at(u.p, l, r.args, r.m0, s.table.0) == Some(a)) by {
        reveal(stands_there);
    }
    lemma_one(at.words, i);
    lemma_argument_there(u.p, u.k, r.args, r.m0, s.table.0, i);
    let from = addr_plus(a, i * n);
    assert forall|j: int| 0 <= j < n implies r.m1.bytes.contains_key(#[trigger] addr_plus(from, j))
        && r.m0.bytes.contains_key(addr_plus(from, j)) && r.m1.bytes[addr_plus(from, j)]
        == r.m0.bytes[addr_plus(from, j)] by {
        let y = addr_plus(from, j);
        lemma_digits(i as nat, at.words as nat, j as nat, n);
        lemma_mul_nonnegative(i, n as int);
        assert(array_bytes(a, ty).contains(y));
        assert(!given_bytes(u.p, l, r.args, r.m0).contains(y)) by {
            reveal(given_bytes);
            reveal(placed);
            reveal(store_lies);
            assert forall|g: int|
                0 <= g < u.p.gives.len() && (#[trigger] given_at(
                    u.p,
                    l,
                    r.args,
                    r.m0,
                    g,
                )) is Some implies !array_bytes(
                given_at(u.p, l, r.args, r.m0, g)->0,
                u.p.gives[g].array.ty,
            ).contains(y) by {
                assert(u.p.gives[g].into != ResultPlace::InPlace(s.table.0));
                assert(array_bytes(
                    given_at(u.p, l, r.args, r.m0, g)->0,
                    u.p.gives[g].array.ty,
                ).disjoint(
                    array_bytes(
                        taken_at(u.p, l, r.args, r.m0, s.table.0)->0,
                        u.p.takes[s.table.0].array.ty,
                    ),
                ));
            }
        }
        assert(read_bytes(r.m0, from, n) is Some);
        assert(r.m0.bytes.contains_key(y));
        assert(given_bytes(u.p, l, r.args, r.m0).complement().contains(y));
    }
    assert(read_bytes(r.m1, from, n)->0 =~= read_bytes(r.m0, from, n)->0);
}

/// The element of the pool at a point of an output's view.
proof fn lemma_element_at(at: StoredRows, half: int, pt: Point) -> (x: PoolElement)
    requires
        is_pool(at.t),
        0 <= half < 2,
        pt.len() == 5,
        0 <= pt[2] < at.long(),
        0 <= pt[3] && 0 <= pt[4] < at.t.shape[1],
        pt[3] * at.t.shape[1] + pt[4] < at.places(),
    ensures
        inside(at.t.shape, x.index()),
        x.half == half,
        x.slot(at.t) == pt[3] * at.t.shape[1] + pt[4],
        x.in_row(at.t) == pt[2],
{
    let s = at.t.shape;
    reveal(is_pool);
    let slot = pt[3] * s[1] + pt[4];
    lemma_mul_nonnegative(pt[3], s[1] as int);
    lemma_index_digits(slot as nat, s[0] as nat, s[1] as nat);
    lemma_split_digits(pt[3] as nat, pt[4] as nat, s[1] as nat);
    lemma_index_digits(pt[2] as nat, s[3] as nat, s[4] as nat);
    let x = PoolElement {
        page: pt[3],
        position: pt[4],
        half,
        head: pt[2] / s[4] as int,
        number: pt[2] % s[4] as int,
    };
    reveal(inside);
    x
}

/// One number of item `i`, as the run left it.
proof fn lemma_number_stored(
    u: Lowered,
    r: ProgramLaunch,
    s: PoolStore,
    half: int,
    i: int,
    want: Tensor,
    x: PoolElement,
)
    requires
        u.happened(r),
        store_lies(u.p, s) && leaves_rows(u.p, u.rd, u.k, s),
        slots_said(u.k, s.at),
        launch_fits(u.k, s.at),
        points_at(u.p, u.k, s),
        inside(s.at.t.shape, x.index()),
        x.half == half,
        0 <= i < s.at.rows,
        s.at.said(r.m0, r.args, i) == HloNum::Int(x.slot(s.at.t)),
        want.len() == s.at.long(),
        row_bits(
            u.start(r),
            (if half == 0 {
                s.kept.keys
            } else {
                s.kept.values
            })(u.start(r)),
            s.chip,
            i,
            (s.at.t.element, s.at.format),
            want,
        ),
    ensures
        ({
            let bytes = element_bytes(
                r.m1,
                s.at.pool.begins(r.args),
                s.at.t.element,
                flat(s.at.t.shape, x.index()),
            );
            bytes is Some && float_of(u.rd, s.at.format, bytes->0) == HloNum::Real(
                want[x.in_row(s.at.t)],
            )
        }),
{
    let (at, g, l, w) = (s.at, s.result, launch_of(u.k), u.start(r));
    let (run, n, e) = ((r.args, r.m0, true, r.own), flat(at.t.shape, x.index()), x.in_row(at.t));
    assert(launched(u.p, u.k, r.args, r.m0)) by {
        reveal(Lowered::happened);
    }
    lemma_stands(u.p, u.k, s, r.args, r.m0);
    assert(at.typed() && 0 <= g < u.p.gives.len() && u.p.gives[g].array.ty == at.t && lies_alone(
        u.p,
        g,
        s.chip,
    ) && u.p.gives[g].into == ResultPlace::InPlace(s.pool.0)) by {
        reveal(store_lies);
    }
    assert(is_pool(at.t) && float_format(at.format) && width(at.format) == width(at.t.element)) by {
        reveal(StoredRows::typed);
    }
    assert(given_at(u.p, l, r.args, r.m0, g) == Some(at.pool.begins(r.args))) by {
        reveal(stands_there);
    }
    lemma_element_place(at, x);
    lemma_place_of(at.t.shape, x.index());
    let bytes = element_bytes(
        r.m1,
        given_at(u.p, l, r.args, r.m0, g)->0,
        u.p.gives[g].array.ty.element,
        n,
    );
    assert(bytes is Some && exists|by: (int, int, HloIndex)| #[trigger]
        left_by(u.p, w, u.rd, g, n, bytes->0, by)) by {
        reveal(Lowered::happened);
        reveal(ran_by);
    }
    let by = choose|by: (int, int, HloIndex)| #[trigger] left_by(u.p, w, u.rd, g, n, bytes->0, by);
    let out = (u.p.outputs[by.1](w).at)(by.0, by.2);
    assert(by.0 == s.chip && inside(at.t.shape, by.2) && flat(at.t.shape, by.2) == n && 0 <= by.1
        < u.p.outputs.len() && by.1 < those_on(given_arrays(u.p), s.chip).len() && those_on(
        given_arrays(u.p),
        s.chip,
    )[by.1] == g && holds_element(u.rd, at.t.element, out, bytes->0)) by {
        reveal(left_by);
    }
    lemma_place_of(at.t.shape, by.2);
    assert(by.2 == x.index());
    lemma_left_at(u.p, u.rd, u.k, s, run, by.1, x);
    lemma_table_lies(u.p, u.k, s);
    lemma_slots_are(u.p, u.rd, u.k, s, run, i);
    let given = (if half == 0 {
        s.kept.keys
    } else {
        s.kept.values
    })(w);
    assert(out == cell(given, s.chip, i, e)) by {
        reveal(stored_at);
        assert(index_at((s.kept.slots)(w), s.chip, i) == HloNum::Int(x.slot(at.t)));
    }
    assert(rebitten(w.decode, out, at.t.element, at.format) == HloNum::Real(want[e])) by {
        reveal(row_bits);
    }
    assert(at.t.element is U16 || at.t.element is U32) by {
        reveal(is_pool);
    }
    assert(w.decode == (|e: Element, n: int| float_of(u.rd, e, bytes_of(n, width(e))))) by {
        reveal(world);
    }
    lemma_bits_read(u.rd, w, (at.t.element, at.format), out, bytes->0, want[e]);
}

/// A view of one cell whose point lies at element `n` of an array reads the number that the
/// element's bytes are.
pub(crate) proof fn lemma_reads_element(
    rd: ByteReading,
    v: View,
    (m, args): (Mem, Args),
    pt: Point,
    a: ArrayIn,
    n: int,
    (format, number): (Element, real),
)
    requires
        v.cells.len() == 1 && v.cells[0].buffer == a.buffer && v.cells[0].dtype.width == width(
            a.element,
        ),
        v.codec == (rd.codec)(format),
        eval_linear(args, pt, v.lane) == Some(0int),
        eval_affine(m, args, pt, v.cells[0].offset) == Some(a.start + n * width(a.element)),
        args.base.contains_key(a.buffer),
        ({
            let bytes = element_bytes(m, a.begins(args), a.element, n);
            bytes is Some && float_of(rd, format, bytes->0) == HloNum::Real(number)
        }),
    ensures
        view_scalar(rd.codecs, m, args, v, pt) == Some(Scalar::Finite(number)),
{
    lemma_one_cell(rd.codecs, m, args, v, pt);
}

/// What a point of a view of the store names: item `pt[0]`'s number `pt[2]`, at the item's slot.
proof fn lemma_point_named(
    rd: ByteReading,
    v: View,
    at: StoredRows,
    half: int,
    (m, args): (Mem, Args),
    pt: Point,
)
    requires
        names_rows(rd, v, at, half),
        point_ok(m, args, v, pt),
    ensures
        pt.len() == 5 && pt[1] == 0 && 0 <= pt[2] < at.long(),
        0 <= pt[3] && 0 <= pt[4] < at.t.shape[1],
        at.said(m, args, pt[0]) == HloNum::Int(pt[3] * at.t.shape[1] + pt[4]),
{
    reveal(names_rows);
}

/// And what the view reads there, once the bytes of that element of the pool are known.
proof fn lemma_point_reads(
    rd: ByteReading,
    v: View,
    at: StoredRows,
    half: int,
    (m, args): (Mem, Args),
    pt: Point,
    number: real,
)
    requires
        names_rows(rd, v, at, half),
        point_ok(m, args, v, pt),
        args.base.contains_key(at.pool.buffer),
        at.pool.element == at.t.element,
        ({
            let slot = pt[3] * at.t.shape[1] + pt[4];
            let bytes = element_bytes(
                m,
                at.pool.begins(args),
                at.t.element,
                at.place(half, slot, pt[2]),
            );
            bytes is Some && float_of(rd, at.format, bytes->0) == HloNum::Real(number)
        }),
    ensures
        view_scalar(rd.codecs, m, args, v, pt) == Some(Scalar::Finite(number)),
{
    reveal(names_rows);
    let n = at.place(half, pt[3] * at.t.shape[1] + pt[4], pt[2]);
    lemma_reads_element(rd, v, (m, args), pt, at.pool, n, (at.format, number));
}

/// One point of the view of item `i`: it has the number of the item's row.
proof fn lemma_point_stored(
    u: Lowered,
    r: ProgramLaunch,
    s: PoolStore,
    (half, o): (int, int),
    i: int,
    want: Tensor,
    pt: Point,
)
    requires
        u.happened(r),
        u.item(r, i),
        u.rd.codecs == u.sem.codecs,
        store_lies(u.p, s) && leaves_rows(u.p, u.rd, u.k, s),
        slots_said(u.k, s.at),
        launch_fits(u.k, s.at),
        points_at(u.p, u.k, s),
        0 <= half < 2,
        names_rows(u.rd, u.k.outputs[o].view, s.at, half),
        want.len() == s.at.long(),
        row_bits(
            u.start(r),
            (if half == 0 {
                s.kept.keys
            } else {
                s.kept.values
            })(u.start(r)),
            s.chip,
            i,
            (s.at.t.element, s.at.format),
            want,
        ),
        point_ok(r.m1, r.args, u.k.outputs[o].view, pt) && pt.len() >= 3 && pt[0] == i,
    ensures
        pt[1] == 0 && 0 <= pt[2] < want.len(),
        view_scalar(u.rd.codecs, r.m1, r.args, u.k.outputs[o].view, pt) == Some(
            Scalar::Finite(want[pt[2]]),
        ),
{
    let (at, v, args) = (s.at, u.k.outputs[o].view, r.args);
    let live = live_rows(u.k, r.m0, args);
    assert(launched(u.p, u.k, args, r.m0)) by {
        reveal(Lowered::happened);
    }
    lemma_stands(u.p, u.k, s, args, r.m0);
    assert(live_fits(at, args, live)) by {
        reveal(launch_fits);
    }
    assert(i < at.rows) by {
        reveal(live_fits);
    }
    assert(is_pool(at.t) && at.pool.element == at.t.element) by {
        reveal(store_lies);
        reveal(StoredRows::typed);
    }
    lemma_table_stays(u, r, s, i);
    lemma_slots_asked(u.p, u.rd, u.k, s, (args, r.m0, true, r.own));
    lemma_table_lies(u.p, u.k, s);
    lemma_slots_are(u.p, u.rd, u.k, s, (args, r.m0, true, r.own), i);
    lemma_point_named(u.rd, v, at, half, (r.m1, args), pt);
    let slot = pt[3] * at.t.shape[1] + pt[4];
    assert(at.said(r.m0, args, i) == HloNum::Int(slot));
    lemma_mul_nonnegative(pt[3], at.t.shape[1] as int);
    assert(slot < at.places()) by {
        reveal(slots_asked);
        reveal(slots_in_pool);
        assert(slot_of((s.kept.slots)(u.start(r)), s.chip, i) == slot);
    }
    let x = lemma_element_at(at, half, pt);
    lemma_element_place(at, x);
    lemma_number_stored(u, r, s, half, i, want, x);
    assert(args.base.contains_key(at.pool.buffer)) by {
        reveal(stands_there);
    }
    lemma_point_reads(u.rd, v, at, half, (r.m1, args), pt, want[pt[2]]);
}

/// **The numbers**: output `o` of the store holds item `i`'s row. An item whose slot is negative
/// has no point in the view, and nothing is asked of it.
pub proof fn lemma_pool_output(
    u: Lowered,
    r: ProgramLaunch,
    s: PoolStore,
    half: int,
    o: int,
    i: int,
    want: Tensor,
)
    requires
        u.happened(r),
        u.item(r, i),
        u.rd.codecs == u.sem.codecs,
        store_lies(u.p, s) && leaves_rows(u.p, u.rd, u.k, s),
        slots_said(u.k, s.at),
        launch_fits(u.k, s.at),
        points_at(u.p, u.k, s),
        0 <= half < 2,
        names_rows(u.rd, u.k.outputs[o].view, s.at, half),
        want.len() == s.at.long(),
        wanted(u, r, i, o) == seq![want],
        row_bits(
            u.start(r),
            (if half == 0 {
                s.kept.keys
            } else {
                s.kept.values
            })(u.start(r)),
            s.chip,
            i,
            (s.at.t.element, s.at.format),
            want,
        ),
    ensures
        u.output_holds(r, i, o),
{
    let (v, args, vals) = (u.k.outputs[o].view, r.args, seq![want]);
    assert forall|pt: Point| #[trigger]
        point_ok(r.m1, args, v, pt) && pt.len() >= 3 && pt[0] == i implies 0 <= pt[1] < vals.len()
        && 0 <= pt[2] < vals[pt[1]].len() && view_scalar(u.rd.codecs, r.m1, args, v, pt) == Some(
        Scalar::Finite(vals[pt[1]][pt[2]]),
    ) by {
        lemma_point_stored(u, r, s, (half, o), i, want, pt);
    }
    assert(output_stored(u.sem.codecs, r.m1, args, u.k.outputs[o], i, vals));
    reveal(Lowered::output_holds);
}

} // verus!
