//! **The store of a step's keys and values** ([`crate::emit::pages::keep`]): each row's stand at
//! the row's slot of the pool, and every other element of the pool is the one that was there, to
//! the bit.
//!
//! It is said of integers, so it holds in both readings of a program: over the exact reals, and in
//! the one that says nothing of floats and is true of what a chip does. It is said of each chip
//! alone, with the slots, keys and values that this chip has: a pool that is cut along its heads
//! has on each chip a pool of fewer heads.
//!
//! **What it asks of the slots** (`slots_asked`) are the three facts that a store's contract has of
//! them (`kv_rows` in `coral/std/kernels/contract-parts/src/paged.rs`), each by its own name:
//! `slots_in_pool`, `slots_apart` and `none_past`; and that they are known integers of a signed
//! type (`slots_known`), as those of a table are: a launch gives each byte of an argument a value
//! (`launched`, `lemma_slots_asked` in [`crate::proofs::stored`]). Each is needed: where two rows
//! have one slot the chips may leave either row (`ops::put_rows`), a slot of 64 bits that is no
//! 32-bit number has no known place, and a row past the live ones with a slot is stored.
//!
//! **They are asked of every chip of the run** (`slots_asked_everywhere`), also for what one chip
//! is left with: a store may promise the compiler that no place comes twice, and where that is
//! false on one chip nothing is known of any ([`crate::proofs::store_once`]).
#[cfg(verus_keep_ghost)]
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops, ops::*, RunStart};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::cell;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_digits;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_distributive_add_other_way,
};
#[cfg(verus_keep_ghost)]
use crate::meaning::border::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power::pow;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// The type of a pool: `[pages, positions a page, 2, heads, dim]` in integers of 16 or 32 bits,
/// with positions that an i32 numbers.
#[verifier::opaque]
pub open spec fn is_pool(t: Ty) -> bool {
    &&& (t.element is U16 || t.element is U32)
    &&& t.shape.len() == 5 && t.shape[2] == 2
    &&& 0 < t.shape[0] * t.shape[1] <= i32::MAX
    &&& t.shape[3] * t.shape[4] <= u64::MAX
}

/// The type of the keys, or of the values, of `rows` rows for a pool of type `t`.
// verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
pub open spec fn rows_for(t: Ty, rows: u64) -> Ty {
    Ty { element: t.element, shape: seq![rows, (t.shape[3] * t.shape[4]) as u64] }
}

/// The slot of row `r` on chip `c`; it means something where `slots_known` holds.
// verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
pub open spec fn slot_of(slots: HloValue, c: int, r: int) -> int {
    index_at(slots, c, r)->Int_0
}

/// Each slot is a known integer, of a signed type.
#[verifier::opaque]
pub open spec fn slots_known(slots: HloValue, c: int) -> bool {
    &&& !float_format(slots.ty.element) && range(slots.ty.element).0 < 0
    &&& forall|r: int| 0 <= r < slots.ty.shape[0] ==> (#[trigger] index_at(slots, c, r)) is Int
}

/// The first fact of `kv_rows`: a live row's slot that is not negative is a row of the pool.
#[verifier::opaque]
pub open spec fn slots_in_pool(slots: HloValue, c: int, live: int, places: int) -> bool {
    forall|r: int|
        0 <= r < live && 0 <= #[trigger] slot_of(slots, c, r) ==> slot_of(slots, c, r) < places
}

/// The second: no two live rows have one slot that is not negative.
#[verifier::opaque]
pub open spec fn slots_apart(slots: HloValue, c: int, live: int) -> bool {
    forall|r: int, q: int|
        0 <= r < q < live && 0 <= #[trigger] slot_of(slots, c, r) ==> slot_of(slots, c, r)
            != #[trigger] slot_of(slots, c, q)
}

/// The third: past the live rows each slot is negative.
#[verifier::opaque]
pub open spec fn none_past(slots: HloValue, c: int, live: int) -> bool {
    forall|r: int| live <= r < slots.ty.shape[0] ==> #[trigger] slot_of(slots, c, r) < 0
}

/// **What the store asks of the slots on chip `c`**, of whose rows the first `live` are the step's.
#[verifier::opaque]
pub open spec fn slots_asked(slots: HloValue, c: int, live: int, places: int) -> bool {
    &&& slots_known(slots, c)
    &&& slots_in_pool(slots, c, live, places)
    &&& slots_apart(slots, c, live)
    &&& none_past(slots, c, live)
}

/// Chip `c`'s slots are as asked, for some number of live rows.
#[verifier::opaque]
pub open spec fn some_live_asked(slots: HloValue, c: int, places: int) -> bool {
    exists|live: int| #[trigger] slots_asked(slots, c, live, places)
}

/// **The slots of every chip of the run are as asked**, each with its own number of live rows.
#[verifier::opaque]
pub open spec fn slots_asked_everywhere(slots: HloValue, chips: nat, places: int) -> bool {
    forall|c: int| 0 <= c < chips ==> #[trigger] some_live_asked(slots, c, places)
}

/// The same of all rows alike, as the scatter takes them.
#[verifier::opaque]
pub(crate) open spec fn slots_right(slots: HloValue, c: int, places: int) -> bool {
    let rows = slots.ty.shape[0];
    &&& !float_format(slots.ty.element) && range(slots.ty.element).0 < 0
    &&& forall|r: int|
        0 <= r < rows ==> (#[trigger] index_at(slots, c, r)) is Int && slot_of(slots, c, r) < places
    &&& forall|r: int, q: int|
        0 <= r < rows && 0 <= q < rows && r != q && #[trigger] index_at(slots, c, r)
            == #[trigger] index_at(slots, c, q) ==> slot_of(slots, c, r) < 0
}

/// An element of a pool: which page and position there, the key (0) or the value (1), which head,
/// and which number of the head.
pub ghost struct PoolElement {
    /// The page.
    pub page: int,
    /// The position in the page.
    pub position: int,
    /// 0 for a key, 1 for a value.
    pub half: int,
    /// The head.
    pub head: int,
    /// The number in the head.
    pub number: int,
}

impl PoolElement {
    /// Its index in the pool.
    // verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
    pub open spec fn index(self) -> HloIndex {
        seq![self.page, self.position, self.half, self.head, self.number]
    }

    /// The row of the pool that it is in, as a slot names it.
    // verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
    pub open spec fn slot(self, t: Ty) -> int {
        self.page * t.shape[1] + self.position
    }

    /// Its place in a row of keys or of values.
    // verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
    pub open spec fn in_row(self, t: Ty) -> int {
        self.head * t.shape[4] + self.number
    }
}

/// The arrays that a store reads.
pub ghost struct StoreArrays {
    /// The pool as it was.
    pub pool: HloMeaning,
    /// The slot of each row.
    pub slots: HloMeaning,
    /// The key of each row.
    pub keys: HloMeaning,
    /// The value of each row.
    pub values: HloMeaning,
}

/// Element `x` of the pool that chip `c` is left with: that of the row whose slot it is at, the
/// key's or the value's; and **where no row has that slot, the element that was there**.
#[verifier::opaque]
pub open spec fn stored_at(
    t: Ty,
    rows: u64,
    a: StoreArrays,
    out: HloMeaning,
    w: RunStart,
    c: int,
    x: PoolElement,
) -> bool {
    let left = (out(w).at)(c, x.index());
    let here = HloNum::Int(x.slot(t));
    let given = if x.half == 0 {
        (a.keys)(w)
    } else {
        (a.values)(w)
    };
    &&& forall|r: int|
        0 <= r < rows && #[trigger] index_at((a.slots)(w), c, r) == here ==> left == cell(
            given,
            c,
            r,
            x.in_row(t),
        )
    &&& (forall|r: int| 0 <= r < rows ==> #[trigger] index_at((a.slots)(w), c, r) != here) ==> left
        == ((a.pool)(w).at)(c, x.index())
}

/// **`out` is the pool with the rows stored**, in both readings, in each run in which the slots of
/// every chip are as asked. A negative slot is that of no element, so its row is stored nowhere.
#[verifier::opaque]
pub open spec fn stores(t: Ty, rows: u64, a: StoreArrays, out: HloMeaning) -> bool {
    forall|w: RunStart, c: int, live: int, x: PoolElement| #[trigger]
        slots_asked((a.slots)(w), c, live, t.shape[0] * t.shape[1]) && slots_asked_everywhere(
            (a.slots)(w),
            w.chips,
            t.shape[0] * t.shape[1],
        ) && inside(t.shape, x.index()) ==> #[trigger] stored_at(t, rows, a, out, w, c, x)
}

// ---------------------------------------------------------------- What the calls make
/// The pool with its pages laid one behind the other.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn in_one_list(t: Ty) -> Ty {
    Ty {
        element: t.element,
        shape: seq![(t.shape[0] * t.shape[1]) as u64, 2, t.shape[3], t.shape[4]],
    }
}

/// `many` halves of a position for each of `rows` rows.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn halves_for(t: Ty, rows: u64, many: u64) -> Ty {
    Ty { element: t.element, shape: seq![rows, many, t.shape[3], t.shape[4]] }
}

/// The slots as the scatter takes them: 32 bits, and -1 for each negative one.
#[verifier::opaque]
pub open spec fn places_of(slots: HloMeaning, e: Element, rows: u64) -> HloMeaning {
    let ts = Ty { element: e, shape: seq![rows] };
    let least = means::binary(
        BinaryOperation::Maximum,
        slots,
        means::constant(Number::Int(-1i64), ts),
        ts,
    );
    if e == Element::I32 {
        least
    } else {
        means::convert(least, Ty { element: Element::I32, shape: seq![rows] })
    }
}

/// Each row's key and value, one behind the other.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn paired_rows(t: Ty, rows: u64, a: StoreArrays) -> HloMeaning {
    let one = halves_for(t, rows, 1);
    means::concatenate(
        1,
        seq![means::reshape(a.keys, one), means::reshape(a.values, one)],
        halves_for(t, rows, 2),
    )
}

/// What the calls of `keep` make, for slots of type `e`.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn kept_by_calls(t: Ty, rows: u64, e: Element, a: StoreArrays) -> HloMeaning {
    means::reshape(
        means::put_rows(
            means::reshape(a.pool, in_one_list(t)),
            places_of(a.slots, e, rows),
            paired_rows(t, rows, a),
            in_one_list(t),
        ),
        t,
    )
}

// ---------------------------------------------------------------- Indices
/// One dimension more.
pub proof fn lemma_flat_more(s: Seq<u64>, i: HloIndex, length: u64, e: int)
    ensures
        flat(s.push(length), i.push(e)) == flat(s, i) * length + e,
{
    assert(s.push(length).drop_last() =~= s);
    assert(i.push(e).drop_last() =~= i);
}

/// An index has a place, and the place has that index.
pub(crate) proof fn lemma_back(s: Seq<u64>, i: HloIndex)
    requires
        inside(s, i),
    ensures
        unflat(s, flat(s, i)) == i,
    decreases s.len(),
{
    reveal(inside);
    if s.len() > 0 {
        let (s0, i0, l, e) = (s.drop_last(), i.drop_last(), s.last() as int, i.last());
        assert(i[i.len() - 1] == e);
        assert(inside(s0, i0)) by {
            assert forall|d: int| 0 <= d < i0.len() implies 0 <= #[trigger] i0[d] < s0[d] by {
                assert(i[d] == i0[d]);
            }
        }
        lemma_back(s0, i0);
        lemma_fundamental_div_mod_converse(flat(s, i), l, flat(s0, i0), e);
        assert(i0.push(e) =~= i);
    }
    assert(unflat(s, flat(s, i)) =~= i);
}

/// The place of an index of one number.
pub(crate) proof fn lemma_flat_one(a: u64, i: int)
    ensures
        flat(seq![a], seq![i]) == i,
{
    let none = (Seq::<u64>::empty(), Seq::<int>::empty());
    lemma_flat_more(none.0, none.1, a, i);
    assert(none.0.push(a) =~= seq![a] && none.1.push(i) =~= seq![i]);
    assert(flat(none.0, none.1) == 0);
    lemma_mul_basics(a as int);
}

/// The place of an index of four numbers.
pub proof fn lemma_flat_four(s: Seq<u64>, i: HloIndex)
    requires
        s.len() == 4,
        i.len() == 4,
    ensures
        flat(s, i) == ((i[0] * s[1] + i[1]) * s[2] + i[2]) * s[3] + i[3],
{
    lemma_flat_one(s[0], i[0]);
    lemma_flat_more(seq![s[0]], seq![i[0]], s[1], i[1]);
    lemma_flat_more(seq![s[0], s[1]], seq![i[0], i[1]], s[2], i[2]);
    lemma_flat_more(seq![s[0], s[1], s[2]], seq![i[0], i[1], i[2]], s[3], i[3]);
    assert(seq![s[0]].push(s[1]) =~= seq![s[0], s[1]]);
    assert(seq![i[0]].push(i[1]) =~= seq![i[0], i[1]]);
    assert(seq![s[0], s[1]].push(s[2]) =~= seq![s[0], s[1], s[2]]);
    assert(seq![i[0], i[1]].push(i[2]) =~= seq![i[0], i[1], i[2]]);
    assert(seq![s[0], s[1], s[2]].push(s[3]) =~= s);
    assert(seq![i[0], i[1], i[2]].push(i[3]) =~= i);
}

/// An element of the pool is the element of its row in the one list of all positions, and back.
pub(crate) proof fn lemma_element_in_list(t: Ty, x: PoolElement)
    requires
        is_pool(t),
        inside(t.shape, x.index()),
    ensures
        ({
            let there = seq![x.slot(t), x.half, x.head, x.number];
            &&& 0 <= x.slot(t) < t.shape[0] * t.shape[1]
            &&& unflat(in_one_list(t).shape, flat(t.shape, x.index())) == there
            &&& unflat(t.shape, flat(in_one_list(t).shape, there)) == x.index()
        }),
{
    reveal(is_pool);
    let (s, one, i) = (t.shape, in_one_list(t).shape, x.index());
    let there = seq![x.slot(t), x.half, x.head, x.number];
    reveal(inside);
    assert(0 <= i[0] < s[0] && 0 <= i[1] < s[1] && 0 <= i[2] < s[2] && 0 <= i[3] < s[3] && 0 <= i[4]
        < s[4]);
    lemma_digits(x.page as nat, s[0] as nat, x.position as nat, s[1] as nat);
    assert(s =~= seq![s[0], s[1], s[2], s[3], s[4]]);
    lemma_flat_four(seq![s[0], s[1], s[2], s[3]], seq![x.page, x.position, x.half, x.head]);
    lemma_flat_more(
        seq![s[0], s[1], s[2], s[3]],
        seq![x.page, x.position, x.half, x.head],
        s[4],
        x.number,
    );
    lemma_flat_four(one, there);
    assert(seq![s[0], s[1], s[2], s[3]].push(s[4]) =~= s);
    assert(seq![x.page, x.position, x.half, x.head].push(x.number) =~= i);
    assert(one =~= seq![one[0], one[1], one[2], one[3]]);
    assert(inside(one, there));
    assert(flat(s, i) == flat(one, there));
    lemma_back(s, i);
    lemma_back(one, there);
}

/// One half of a position, as the row that it was given in has it.
proof fn lemma_half(w: RunStart, t: Ty, rows: u64, given: HloValue, c: int, r: int, x: PoolElement)
    requires
        is_pool(t),
        given.ty == rows_for(t, rows),
        0 <= r < rows,
        0 <= x.head < t.shape[3],
        0 <= x.number < t.shape[4],
    ensures
        (ops::reshape(w, given, halves_for(t, rows, 1)).at)(c, seq![r, 0, x.head, x.number])
            == cell(given, c, r, x.in_row(t)),
{
    reveal(is_pool);
    let (heads, dim, head, number) = (t.shape[3], t.shape[4], x.head, x.number);
    let (length, e) = ((heads * dim) as u64, head * dim + number);
    lemma_digits(head as nat, heads as nat, number as nat, dim as nat);
    lemma_flat_four(seq![rows, 1, heads, dim], seq![r, 0, head, number]);
    lemma_flat_one(rows, r);
    lemma_flat_more(seq![rows], seq![r], length, e);
    assert(r * 1 + 0 == r);
    lemma_mul_is_distributive_add_other_way(dim as int, r * heads, head);
    lemma_mul_is_associative(r, heads as int, dim as int);
    assert(seq![rows].push(length) =~= seq![rows, length] && seq![r].push(e) =~= seq![r, e]);
    assert(inside(seq![rows, length], seq![r, e])) by {
        reveal(inside);
    }
    lemma_back(seq![rows, length], seq![r, e]);
}

/// The pair of row `r` has its key and its value.
proof fn lemma_pair(w: RunStart, t: Ty, rows: u64, a: StoreArrays, c: int, r: int, x: PoolElement)
    requires
        is_pool(t),
        (a.keys)(w).ty == rows_for(t, rows),
        (a.values)(w).ty == rows_for(t, rows),
        0 <= r < rows,
        0 <= x.half < 2,
        0 <= x.head < t.shape[3],
        0 <= x.number < t.shape[4],
    ensures
        (paired_rows(t, rows, a)(w).at)(c, seq![r, x.half, x.head, x.number]) == cell(
            if x.half == 0 {
                (a.keys)(w)
            } else {
                (a.values)(w)
            },
            c,
            r,
            x.in_row(t),
        ),
{
    let one = halves_for(t, rows, 1);
    let parts = seq![means::reshape(a.keys, one), means::reshape(a.values, one)];
    let both = means::all_in(parts, w);
    let i = seq![r, x.half, x.head, x.number];
    assert(both[0] == ops::reshape(w, (a.keys)(w), one));
    assert(both.drop_first()[0] == both[1] && both[1] == ops::reshape(w, (a.values)(w), one));
    lemma_half(w, t, rows, (a.keys)(w), c, r, x);
    lemma_half(w, t, rows, (a.values)(w), c, r, x);
    reveal_with_fuel(behind, 3);
    if x.half == 0 {
        assert(behind(both, 1, c, i) == (both[0].at)(c, i));
    } else {
        assert(i.update(1, 0) =~= seq![r, 0, x.head, x.number]);
        assert(behind(both, 1, c, i) == (both[1].at)(c, i.update(1, 0)));
    }
}

// ---------------------------------------------------------------- The scatter
/// The facts of the live rows and of those past them, as one of all rows.
pub(crate) proof fn lemma_all_slots(slots: HloValue, c: int, live: int, places: int)
    requires
        slots_asked(slots, c, live, places),
        0 < places,
    ensures
        slots_right(slots, c, places),
{
    reveal(slots_asked);
    reveal(slots_known);
    reveal(slots_right);
    let rows = slots.ty.shape[0];
    assert forall|r: int| 0 <= r < rows implies (#[trigger] index_at(slots, c, r)) is Int
        && slot_of(slots, c, r) < places by {
        reveal(slots_in_pool);
        reveal(none_past);
        assert(slot_of(slots, c, r) < places);
    }
    assert forall|r: int, q: int|
        0 <= r < rows && 0 <= q < rows && r != q && #[trigger] index_at(slots, c, r)
            == #[trigger] index_at(slots, c, q) implies slot_of(slots, c, r) < 0 by {
        let (first, second) = if r < q {
            (r, q)
        } else {
            (q, r)
        };
        assert(slot_of(slots, c, first) == slot_of(slots, c, second));
        if second < live {
            reveal(slots_apart);
            assert(slot_of(slots, c, first) < 0);
        } else {
            reveal(none_past);
            assert(slot_of(slots, c, second) < 0);
        }
    }
}

/// Two chips with the same slots: what is asked of one holds of the other, for as many live rows
/// and none where that is no number of rows.
pub(crate) proof fn lemma_same_slots(slots: HloValue, (c, d): (int, int), live: int, places: int)
    requires
        slots.ty.shape.len() == 1,
        slots_asked(slots, c, live, places),
        live <= slots.ty.shape[0],
        forall|r: int|
            0 <= r < slots.ty.shape[0] ==> #[trigger] index_at(slots, d, r) == index_at(
                slots,
                c,
                r,
            ),
    ensures
        slots_asked(
            slots,
            d,
            if live < 0 {
                0
            } else {
                live
            },
            places,
        ),
{
    reveal(slots_asked);
    let asked = if live < 0 {
        0
    } else {
        live
    };
    let rows = slots.ty.shape[0];
    assert forall|r: int| 0 <= r < rows implies #[trigger] slot_of(slots, d, r) == slot_of(
        slots,
        c,
        r,
    ) by {
        assert(index_at(slots, d, r) == index_at(slots, c, r));
    }
    assert(slots_known(slots, d)) by {
        reveal(slots_known);
    }
    assert(slots_in_pool(slots, d, asked, places)) by {
        reveal(slots_in_pool);
    }
    assert(slots_apart(slots, d, asked)) by {
        reveal(slots_apart);
    }
    assert(none_past(slots, d, asked)) by {
        reveal(none_past);
    }
}

/// The place of row `r`: its slot, or -1 for a negative one.
pub(crate) proof fn lemma_place(
    slots: HloMeaning,
    e: Element,
    rows: u64,
    places: int,
    w: RunStart,
    c: int,
    r: int,
)
    requires
        slots(w).ty == (Ty { element: e, shape: seq![rows] }),
        slots_right(slots(w), c, places),
        places <= i32::MAX,
        0 <= r < rows,
    ensures
        ({
            let n = index_at(slots(w), c, r)->Int_0;
            index_at(places_of(slots, e, rows)(w), c, r) == HloNum::Int(
                if n < 0 {
                    -1
                } else {
                    n
                },
            )
        }),
{
    reveal(places_of);
    reveal(slots_right);
    reveal(number);
    reveal(two);
    reveal(two_integers);
    reveal(converted);
    let n = index_at(slots(w), c, r)->Int_0;
    assert(index_at(slots(w), c, r) == HloNum::Int(n));
}

/// Which update is the last to entry `row`, and that there is none if none goes there.
proof fn lemma_last(at: HloValue, c: int, row: int, n: int)
    ensures
        last_to(at, c, row, n) matches Some(u) ==> goes_to(at, c, u, row),
        last_to(at, c, row, n) is None ==> forall|u: int|
            u < n ==> !#[trigger] goes_to(at, c, u, row),
    decreases n,
{
    if n > 0 {
        lemma_last(at, c, row, n - 1);
    }
}

/// An entry that one update alone goes to is that update's.
pub(crate) proof fn lemma_put(
    w: RunStart,
    x: HloValue,
    at: HloValue,
    new: HloValue,
    c: int,
    i: HloIndex,
    u: int,
)
    requires
        !float_format(x.ty.element),
        forall|v: int| 0 <= v < at.ty.shape[0] ==> (#[trigger] index_at(at, c, v)) is Int,
        goes_to(at, c, u, i[0]),
        forall|v: int| #[trigger] goes_to(at, c, v, i[0]) ==> v == u,
    ensures
        (ops::put_rows(w, x, at, new, x.ty).at)(c, i) == (new.at)(c, i.update(0, u)),
{
    reveal(ops::put_rows);
    lemma_last(at, c, i[0], at.ty.shape[0] as int);
}

/// An entry that no update goes to stays.
pub(crate) proof fn lemma_put_elsewhere(
    w: RunStart,
    x: HloValue,
    at: HloValue,
    new: HloValue,
    c: int,
    i: HloIndex,
)
    requires
        !float_format(x.ty.element),
        forall|v: int| 0 <= v < at.ty.shape[0] ==> (#[trigger] index_at(at, c, v)) is Int,
        forall|v: int| !#[trigger] goes_to(at, c, v, i[0]),
    ensures
        (ops::put_rows(w, x, at, new, x.ty).at)(c, i) == (x.at)(c, i),
{
    reveal(ops::put_rows);
    lemma_last(at, c, i[0], at.ty.shape[0] as int);
}

// ---------------------------------------------------------------- The store
/// The list names for each row the slot that it has, and for a row without one no row of the pool.
#[verifier::opaque]
pub(crate) open spec fn names_slots(at: HloValue, slots: HloValue, c: int) -> bool {
    &&& at.ty.shape == slots.ty.shape
    &&& forall|r: int| 0 <= r < slots.ty.shape[0] ==> #[trigger] names_slot(at, slots, c, r)
}

/// The same of row `r`.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub(crate) open spec fn names_slot(at: HloValue, slots: HloValue, c: int, r: int) -> bool {
    index_at(at, c, r) matches HloNum::Int(n) && if slot_of(slots, c, r) < 0 {
        n < 0
    } else {
        n == slot_of(slots, c, r)
    }
}

/// An update goes to a row of the pool where its row has that slot.
proof fn lemma_goes_where_named(at: HloValue, slots: HloValue, c: int, places: int, slot: int)
    requires
        slots_right(slots, c, places),
        names_slots(at, slots, c),
        0 <= slot,
    ensures
        forall|r: int|
            0 <= r < slots.ty.shape[0] ==> (#[trigger] index_at(at, c, r)) is Int && (goes_to(
                at,
                c,
                r,
                slot,
            ) <==> index_at(slots, c, r) == HloNum::Int(slot)),
{
    reveal(slots_right);
    reveal(names_slots);
    assert forall|r: int| 0 <= r < slots.ty.shape[0] implies (#[trigger] index_at(at, c, r)) is Int
        && (goes_to(at, c, r, slot) <==> index_at(slots, c, r) == HloNum::Int(slot)) by {
        assert(names_slot(at, slots, c, r));
        assert(index_at(slots, c, r) is Int);
    }
}

/// **One element of the pool**, whichever scatter the program has: `out` has there what the updates
/// at the places `at` leave of the one list of all positions.
pub(crate) proof fn lemma_stored_by(
    t: Ty,
    rows: u64,
    a: StoreArrays,
    (w, c): (RunStart, int),
    at: HloValue,
    out: HloMeaning,
    x: PoolElement,
)
    requires
        is_pool(t),
        (a.pool)(w).ty == t,
        (a.slots)(w).ty.shape == seq![rows],
        (a.keys)(w).ty == rows_for(t, rows),
        (a.values)(w).ty == rows_for(t, rows),
        slots_right((a.slots)(w), c, t.shape[0] * t.shape[1]),
        names_slots(at, (a.slots)(w), c),
        inside(t.shape, x.index()),
        (out(w).at)(c, x.index()) == (ops::put_rows(
            w,
            ops::reshape(w, (a.pool)(w), in_one_list(t)),
            at,
            paired_rows(t, rows, a)(w),
            in_one_list(t),
        ).at)(c, seq![x.slot(t), x.half, x.head, x.number]),
    ensures
        stored_at(t, rows, a, out, w, c, x),
{
    reveal(is_pool);
    let one = in_one_list(t);
    let old = ops::reshape(w, (a.pool)(w), one);
    let new = paired_rows(t, rows, a)(w);
    let left = (out(w).at)(c, x.index());
    let slot = x.slot(t);
    let i = seq![slot, x.half, x.head, x.number];
    lemma_element_in_list(t, x);
    assert(old.ty == one);
    assert(at.ty.shape == seq![rows]) by {
        reveal(names_slots);
    }
    lemma_goes_where_named(at, (a.slots)(w), c, t.shape[0] * t.shape[1], slot);
    reveal(stored_at);
    if exists|r: int|
        0 <= r < rows && #[trigger] index_at((a.slots)(w), c, r) == HloNum::Int(slot) {
        assert forall|r: int|
            0 <= r < rows && #[trigger] index_at((a.slots)(w), c, r) == HloNum::Int(
                slot,
            ) implies left == cell(
            if x.half == 0 {
                (a.keys)(w)
            } else {
                (a.values)(w)
            },
            c,
            r,
            x.in_row(t),
        ) by {
            assert(index_at(at, c, r) is Int);
            assert forall|v: int| #[trigger] goes_to(at, c, v, slot) implies v == r by {
                assert(index_at(at, c, v) is Int);
                reveal(slots_right);
                assert(index_at((a.slots)(w), c, v) == index_at((a.slots)(w), c, r));
            }
            lemma_put(w, old, at, new, c, i, r);
            assert(i.update(0, r) =~= seq![r, x.half, x.head, x.number]);
            reveal(inside);
            assert(0 <= x.index()[2] < t.shape[2] && 0 <= x.index()[3] < t.shape[3] && 0
                <= x.index()[4] < t.shape[4]);
            lemma_pair(w, t, rows, a, c, r, x);
        }
    } else {
        assert forall|v: int| !#[trigger] goes_to(at, c, v, slot) by {
            if goes_to(at, c, v, slot) {
                assert(index_at(at, c, v) is Int);
                assert(index_at((a.slots)(w), c, v) == HloNum::Int(slot));
            }
        }
        lemma_put_elsewhere(w, old, at, new, c, i);
    }
}

/// One element of the pool, by the scatter that promises nothing.
proof fn lemma_stored_at(
    t: Ty,
    rows: u64,
    e: Element,
    a: StoreArrays,
    w: RunStart,
    c: int,
    x: PoolElement,
)
    requires
        is_pool(t),
        (a.pool)(w).ty == t,
        (a.slots)(w).ty == (Ty { element: e, shape: seq![rows] }),
        (a.keys)(w).ty == rows_for(t, rows),
        (a.values)(w).ty == rows_for(t, rows),
        slots_right((a.slots)(w), c, t.shape[0] * t.shape[1]),
        inside(t.shape, x.index()),
    ensures
        stored_at(t, rows, a, kept_by_calls(t, rows, e, a), w, c, x),
{
    reveal(places_of);
    reveal(is_pool);
    let one = in_one_list(t);
    let (slots, at) = ((a.slots)(w), places_of(a.slots, e, rows)(w));
    let old = ops::reshape(w, (a.pool)(w), one);
    let put = ops::put_rows(w, old, at, paired_rows(t, rows, a)(w), one);
    lemma_element_in_list(t, x);
    assert(put.ty == one) by {
        reveal(ops::put_rows);
    }
    assert((kept_by_calls(t, rows, e, a)(w).at)(c, x.index()) == (put.at)(
        c,
        seq![x.slot(t), x.half, x.head, x.number],
    ));
    assert(names_slots(at, slots, c)) by {
        reveal(names_slots);
        assert(at.ty.shape == seq![rows]);
        assert forall|r: int| 0 <= r < rows implies #[trigger] names_slot(at, slots, c, r) by {
            lemma_place(a.slots, e, rows, t.shape[0] * t.shape[1], w, c, r);
        }
    }
    lemma_stored_by(t, rows, a, (w, c), at, kept_by_calls(t, rows, e, a), x);
}

/// **What the calls of `keep` make is the pool with the rows stored.**
pub proof fn lemma_stores(
    b: ModuleBuilder,
    pool: Val,
    slots: Val,
    keys: Val,
    values: Val,
    rows: u64,
)
    requires
        b.wf(),
        b.has(pool) && b.has(slots) && b.has(keys) && b.has(values),
        is_pool(b.type_of(pool)),
        b.type_of(slots).shape == seq![rows],
        b.type_of(keys) == rows_for(b.type_of(pool), rows),
        b.type_of(values) == rows_for(b.type_of(pool), rows),
    ensures
        ({
            let (t, e) = (b.type_of(pool), b.type_of(slots).element);
            let a = StoreArrays {
                pool: b.m(pool),
                slots: b.m(slots),
                keys: b.m(keys),
                values: b.m(values),
            };
            stores(t, rows, a, kept_by_calls(t, rows, e, a))
        }),
{
    reveal(is_pool);
    let (t, e) = (b.type_of(pool), b.type_of(slots).element);
    let a = StoreArrays {
        pool: b.m(pool),
        slots: b.m(slots),
        keys: b.m(keys),
        values: b.m(values),
    };
    reveal(stores);
    assert forall|w: RunStart, c: int, live: int, x: PoolElement| #[trigger]
        slots_asked((a.slots)(w), c, live, t.shape[0] * t.shape[1]) && slots_asked_everywhere(
            (a.slots)(w),
            w.chips,
            t.shape[0] * t.shape[1],
        ) && inside(t.shape, x.index()) implies #[trigger] stored_at(
        t,
        rows,
        a,
        kept_by_calls(t, rows, e, a),
        w,
        c,
        x,
    ) by {
        lemma_all_slots((a.slots)(w), c, live, t.shape[0] * t.shape[1]);
        b.lemma_typed(pool, w);
        b.lemma_typed(slots, w);
        b.lemma_typed(keys, w);
        b.lemma_typed(values, w);
        lemma_stored_at(t, rows, e, a, w, c, x);
    }
}

// ---------------------------------------------------------------- The bytes
/// The number that bytes are has one string of bytes of each length.
pub(crate) proof fn lemma_same_number(a: Seq<u8>, b: Seq<u8>)
    requires
        a.len() == b.len(),
        little_endian(a) == little_endian(b),
    ensures
        a == b,
    decreases a.len(),
{
    if a.len() > 0 {
        assert(a[0] == b[0] && little_endian(a.drop_first()) == little_endian(b.drop_first()));
        lemma_same_number(a.drop_first(), b.drop_first());
        assert(a =~= seq![a[0]] + a.drop_first());
        assert(b =~= seq![b[0]] + b.drop_first());
    }
    assert(a =~= b);
}

/// A number of `n` bytes is below `256^n`.
proof fn lemma_number_below(b: Seq<u8>)
    ensures
        0 <= little_endian(b) < pow(256, b.len()),
    decreases b.len(),
{
    reveal(pow);
    if b.len() > 0 {
        lemma_number_below(b.drop_first());
    }
}

/// How many numbers the bytes of an element are.
pub(crate) proof fn lemma_patterns(e: Element, b: Seq<u8>)
    requires
        b.len() == width(e),
    ensures
        0 <= little_endian(b) < patterns(e),
{
    lemma_number_below(b);
    assert(pow(256, 1) == 0x100 && pow(256, 2) == 0x1_0000 && pow(256, 4) == 0x1_0000_0000 && pow(
        256,
        8,
    ) == 0x1_0000_0000_0000_0000) by (compute);
}

} // verus!
