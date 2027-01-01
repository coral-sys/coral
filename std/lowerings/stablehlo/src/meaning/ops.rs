//! **What each operation makes of whole values**, on all chips at once: one function an operation,
//! in the order of [`crate::ir::Operation`].
//!
//! A value has a type, and for each chip and each index an element (`HloNum`). An index is a list,
//! outermost dimension first. What a function gives outside the value's box means nothing.
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedKernel;
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Number, Order, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::num::HloNum;
use crate::meaning::HloElements;
#[cfg(verus_keep_ghost)]
use crate::meaning::num::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::{RunStart, RunsOwn, SortOrders};
use vstd::prelude::*;

verus! {

/// An index into a value: one number a dimension.
pub type HloIndex = Seq<int>;

/// One value of a program on all its chips. The type is one chip's, and the same on each.
pub ghost struct HloValue {
    /// The type.
    pub ty: Ty,
    /// The element that a chip has at an index.
    pub at: HloElements,
}

/// **The two readings of a program.** One is over the exact real numbers. In the other nothing is
/// said of a float, whatever made it: that one is true of what a chip does, and it still says every
/// integer, so also every bit of a kept array that the program leaves alone.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn said(exact: bool, e: Element, n: HloNum) -> HloNum {
    if float_format(e) && !exact {
        HloNum::Unknown
    } else {
        n
    }
}

/// The value of type `to` with these elements, as far as the reading speaks of them.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn made(w: RunStart, to: Ty, at: spec_fn(int, HloIndex) -> HloNum) -> HloValue {
    HloValue { ty: to, at: |c: int, i: HloIndex| said(w.exact, to.element, at(c, i)) }
}

// ---------------------------------------------------------------- Indices
/// How many elements a shape has.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn volume(shape: Seq<u64>) -> int
    decreases shape.len(),
{
    if shape.len() == 0 {
        1
    } else {
        volume(shape.drop_last()) * shape.last()
    }
}

/// The place of an index in the row-major order.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn flat(shape: Seq<u64>, i: HloIndex) -> int
    decreases shape.len(),
{
    if shape.len() == 0 {
        0
    } else {
        flat(shape.drop_last(), i.drop_last()) * shape.last() + i.last()
    }
}

/// The index at a place in the row-major order.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn unflat(shape: Seq<u64>, k: int) -> HloIndex
    decreases shape.len(),
{
    if shape.len() == 0 {
        Seq::empty()
    } else {
        unflat(shape.drop_last(), k / shape.last() as int).push(k % shape.last() as int)
    }
}

/// The index is one of a value of this shape.
#[verifier::opaque]
pub open spec fn inside(shape: Seq<u64>, i: HloIndex) -> bool {
    i.len() == shape.len() && forall|d: int| 0 <= d < i.len() ==> 0 <= #[trigger] i[d] < shape[d]
}

/// The dimensions below `many` that `used` does not name, ascending.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn left_of(many: nat, used: Seq<usize>) -> Seq<int>
    decreases many,
{
    if many == 0 {
        Seq::empty()
    } else if used.contains((many - 1) as usize) {
        left_of((many - 1) as nat, used)
    } else {
        left_of((many - 1) as nat, used).push(many - 1)
    }
}

/// The lengths of the dimensions `dims` of a shape.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn lengths(shape: Seq<u64>, dims: Seq<usize>) -> Seq<u64> {
    Seq::new(dims.len(), |d: int| shape[dims[d] as int])
}

/// The index of many `many` that has the coordinates `at` in the dimensions `dims`, and `rest` in
/// those left.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn woven(many: nat, dims: Seq<usize>, at: HloIndex, rest: HloIndex) -> HloIndex {
    Seq::new(
        many,
        |d: int|
            if dims.contains(d as usize) {
                at[dims.index_of(d as usize)]
            } else {
                rest[left_of(many, dims).index_of(d)]
            },
    )
}

/// `n` taken to the nearest number of `0 .. rows`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn clamped(n: int, rows: int) -> int {
    if n < 0 {
        0
    } else if n >= rows {
        rows - 1
    } else {
        n
    }
}

// ---------------------------------------------------------------- Making values
/// The same number everywhere.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn constant(w: RunStart, n: Number, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| number(n, to.element))
}

/// Each element's index along `dim`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn iota(w: RunStart, dim: int, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| converted(HloNum::Int(i[dim]), to.element))
}

/// The chip's own number.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn chip_index(w: RunStart, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| HloNum::Int(c))
}

// ---------------------------------------------------------------- Each element alone
/// The same numbers in another type.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn convert(w: RunStart, x: HloValue, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| converted((x.at)(c, i), to.element))
}

/// The same bits in another type.
///
/// **Of a float this is the exact reading alone.** Seen on v6e: a bf16, and an f32 that the program
/// computed, has the bits of 0, with its sign, where the number lies between -2^-126 and 2^-126,
/// and one pattern for every NaN. A comparison takes such a number for 0 as well, so it agrees with
/// a key made of these bits. An f32 that came as an argument keeps its bits, and is still compared
/// as 0.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn bits_as(w: RunStart, x: HloValue, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| rebitten(w.decode, (x.at)(c, i), x.ty.element, to.element))
}

/// An operation on each element.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn unary(w: RunStart, op: UnaryOperation, x: HloValue, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| one(op, to.element, (x.at)(c, i)))
}

/// An operation on the elements at the same place.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn binary(
    w: RunStart,
    op: BinaryOperation,
    x: HloValue,
    y: HloValue,
    to: Ty,
) -> HloValue {
    made(w, to, |c: int, i: HloIndex| two(op, to.element, (x.at)(c, i), (y.at)(c, i)))
}

/// How the elements at the same place compare.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn compare(w: RunStart, order: Order, x: HloValue, y: HloValue, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| compared(order, (x.at)(c, i), (y.at)(c, i)))
}

/// Whether each of the bits `x` is of no number.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn is_none(w: RunStart, x: HloValue, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| none_in((x.at)(c, i), x.ty.element))
}

/// The integers of `x`, each moved between the bounds. Clamp `at` has integers of the run's own
/// where `x` is not known.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn clamp(w: RunStart, at: int, bounds: (int, int), x: HloValue, to: Ty) -> HloValue {
    made(
        w,
        to,
        |c: int, i: HloIndex|
            pressed((x.at)(c, i), (w.own.integers)(at, c, i), x.ty.element, bounds),
    )
}

/// `yes` where `on` is 1, `no` where it is 0.
#[verifier::opaque]
pub open spec fn select(
    w: RunStart,
    on: HloValue,
    yes: HloValue,
    no: HloValue,
    to: Ty,
) -> HloValue {
    made(
        w,
        to,
        |c: int, i: HloIndex|
            match (on.at)(c, i) {
                HloNum::Int(b) => if b == 0 {
                    (no.at)(c, i)
                } else {
                    (yes.at)(c, i)
                },
                _ => HloNum::Unknown,
            },
    )
}

// ---------------------------------------------------------------- Moving elements
/// The same elements in the same order.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn reshape(w: RunStart, x: HloValue, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| (x.at)(c, unflat(x.ty.shape, flat(to.shape, i))))
}

/// The value of its operand, on every chip.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn barrier(w: RunStart, x: HloValue, to: Ty) -> HloValue {
    made(w, to, x.at)
}

/// Dimension `d` of the result is dimension `perm[d]` of the operand.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn transpose(w: RunStart, perm: Seq<usize>, x: HloValue, to: Ty) -> HloValue {
    made(
        w,
        to,
        |c: int, i: HloIndex| (x.at)(c, Seq::new(i.len(), |d: int| i[perm.index_of(d as usize)])),
    )
}

/// Dimension `d` of the operand is dimension `dims[d]` of the result.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn broadcast(w: RunStart, dims: Seq<usize>, x: HloValue, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| (x.at)(c, Seq::new(dims.len(), |d: int| i[dims[d] as int])))
}

/// The indices from `from` on.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn slice(w: RunStart, from: Seq<u64>, x: HloValue, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| (x.at)(c, Seq::new(i.len(), |d: int| i[d] + from[d])))
}

/// The element at `i` of the parts laid one behind the other along `dim`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn behind(parts: Seq<HloValue>, dim: int, c: int, i: HloIndex) -> HloNum
    decreases parts.len(),
{
    if parts.len() == 0 {
        HloNum::Unknown
    } else if i[dim] < parts[0].ty.shape[dim] {
        (parts[0].at)(c, i)
    } else {
        behind(parts.drop_first(), dim, c, i.update(dim, i[dim] - parts[0].ty.shape[dim]))
    }
}

/// The operands one behind the other.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn concatenate(w: RunStart, dim: int, parts: Seq<HloValue>, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| behind(parts, dim, c, i))
}

/// Whole entries of the first dimension of `x`; an index outside is taken to the nearest one
/// inside.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn take_rows(w: RunStart, x: HloValue, at: HloValue, to: Ty) -> HloValue {
    let k = at.ty.shape.len() as int;
    made(
        w,
        to,
        |c: int, i: HloIndex|
            match (at.at)(c, i.take(k)) {
                HloNum::Int(n) => (x.at)(c, seq![clamped(n, x.ty.shape[0] as int)] + i.skip(k)),
                _ => HloNum::Unknown,
            },
    )
}

/// One element a row of `x`, by its index along the last dimension, taken inside as for
/// `take_rows`.
#[verifier::opaque]
pub open spec fn take_along(w: RunStart, x: HloValue, at: HloValue, to: Ty) -> HloValue {
    made(
        w,
        to,
        |c: int, i: HloIndex|
            match (at.at)(c, i) {
                HloNum::Int(n) => (x.at)(
                    c,
                    i.drop_last().push(clamped(n, x.ty.shape.last() as int)),
                ),
                _ => HloNum::Unknown,
            },
    )
}

/// The one index of update `u`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn index_at(at: HloValue, c: int, u: int) -> HloNum {
    (at.at)(c, seq![u])
}

/// Update `u` goes to entry `row`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn goes_to(at: HloValue, c: int, u: int, row: int) -> bool {
    0 <= u < at.ty.shape[0] && index_at(at, c, u) == HloNum::Int(row)
}

/// The last of the first `n` updates that goes to entry `row`; `None` if none does.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn last_to(at: HloValue, c: int, row: int, n: int) -> Option<int>
    decreases n,
{
    if n <= 0 {
        None
    } else if goes_to(at, c, n - 1, row) {
        Some(n - 1)
    } else {
        last_to(at, c, row, n - 1)
    }
}

/// `x` with whole entries replaced. **Where two updates go to one entry either may stand**, so the
/// element is known only if they agree there; an index outside goes to no entry. An index that is
/// not known may be any, and then no element of the result is.
#[verifier::opaque]
pub open spec fn put_rows(
    w: RunStart,
    x: HloValue,
    at: HloValue,
    rows: HloValue,
    to: Ty,
) -> HloValue {
    made(
        w,
        to,
        |c: int, i: HloIndex|
            {
                let new = |u: int| (rows.at)(c, i.update(0, u));
                if exists|u: int|
                    0 <= u < at.ty.shape[0] && !(#[trigger] index_at(at, c, u) is Int) {
                    HloNum::Unknown
                } else {
                    match last_to(at, c, i[0], at.ty.shape[0] as int) {
                        Some(u) => if forall|v: int| #[trigger]
                            goes_to(at, c, v, i[0]) ==> new(v) == new(u) {
                            new(u)
                        } else {
                            HloNum::Unknown
                        },
                        None => (x.at)(c, i),
                    }
                }
            },
    )
}

/// Every entry of the list `at` is a known integer on chip `c`, and no two are equal: also not two
/// that name no entry of the array that is written.
#[verifier::opaque]
pub open spec fn all_differ(at: HloValue, c: int) -> bool {
    &&& forall|t: int| 0 <= t < at.ty.shape[0] ==> (#[trigger] index_at(at, c, t)) is Int
    &&& forall|t: int, u: int|
        0 <= t < u < at.ty.shape[0] ==> #[trigger] index_at(at, c, t) != #[trigger] index_at(
            at,
            c,
            u,
        )
}

/// The same on every chip of the run: what the promise says, which is one line of one program for
/// all of them.
#[verifier::opaque]
pub open spec fn all_differ_on_every_chip(at: HloValue, chips: nat) -> bool {
    forall|c: int| 0 <= c < chips ==> #[trigger] all_differ(at, c)
}

/// `x` with whole entries replaced, by a program that promises the compiler that no two entries of
/// `at` are equal. Where the promise is true on every chip of the run it is [`put_rows`]. **Where
/// it is false on one, nothing is known of any element on any chip**, integers and entries that no
/// update goes to as well: nobody has written down what a compiler does with a false promise. An
/// index that is not known makes it one that nobody can see to be true.
#[verifier::opaque]
pub open spec fn put_rows_all_differ(
    w: RunStart,
    x: HloValue,
    at: HloValue,
    rows: HloValue,
    to: Ty,
) -> HloValue {
    made(
        w,
        to,
        |c: int, i: HloIndex|
            if all_differ_on_every_chip(at, w.chips) {
                (put_rows(w, x, at, rows, to).at)(c, i)
            } else {
                HloNum::Unknown
            },
    )
}

// ---------------------------------------------------------------- Many to one
/// The sum of the products of `x` and `y` over the contracted dimensions, at each index of the
/// batch dimensions, then of those left of `x`, then of those left of `y`.
#[verifier::opaque]
pub open spec fn dot(
    w: RunStart,
    batch: (Seq<usize>, Seq<usize>),
    contract: (Seq<usize>, Seq<usize>),
    x: HloValue,
    y: HloValue,
    to: Ty,
) -> HloValue {
    let (rx, ry) = (x.ty.shape.len(), y.ty.shape.len());
    let (dx, dy) = (batch.0 + contract.0, batch.1 + contract.1);
    let sizes = lengths(x.ty.shape, contract.0);
    let n = batch.0.len() as int;
    let m = n + left_of(rx, dx).len();
    made(
        w,
        to,
        |c: int, i: HloIndex|
            folded(
                Fold::Add,
                to.element,
                |k: int|
                    two(
                        BinaryOperation::Multiply,
                        to.element,
                        (x.at)(c, woven(rx, dx, i.take(n) + unflat(sizes, k), i.subrange(n, m))),
                        (y.at)(c, woven(ry, dy, i.take(n) + unflat(sizes, k), i.skip(m))),
                    ),
                volume(sizes),
            ),
    )
}

/// The dimensions `dims` folded away.
#[verifier::opaque]
pub open spec fn reduce(w: RunStart, f: Fold, dims: Seq<usize>, x: HloValue, to: Ty) -> HloValue {
    let sizes = lengths(x.ty.shape, dims);
    made(
        w,
        to,
        |c: int, i: HloIndex|
            folded(
                f,
                to.element,
                |k: int| (x.at)(c, woven(x.ty.shape.len(), dims, unflat(sizes, k), i)),
                volume(sizes),
            ),
    )
}

/// Key `m` comes before key `k`: it is greater, or equal and stood before it.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn ahead(keys: Seq<HloNum>, m: int, k: int) -> bool {
    ||| compared_keys(Order::Gt, keys[m], keys[k]) == HloNum::Int(1)
    ||| compared_keys(Order::Eq, keys[m], keys[k]) == HloNum::Int(1) && m < k
}

/// How many of the first `n` keys come before key `k`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn many_ahead(keys: Seq<HloNum>, k: int, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else if ahead(keys, n - 1, k) {
        many_ahead(keys, k, n - 1) + 1
    } else {
        many_ahead(keys, k, n - 1)
    }
}

/// Which of the first `n` keys comes to place `j` of the descending order.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn come_to(keys: Seq<HloNum>, j: int, n: int) -> Option<int>
    decreases n,
{
    if n <= 0 {
        None
    } else if many_ahead(keys, n - 1, keys.len() as int) == j {
        Some(n - 1)
    } else {
        come_to(keys, j, n - 1)
    }
}

/// Every two keys can be compared.
#[verifier::opaque]
pub open spec fn comparable(keys: Seq<HloNum>) -> bool {
    forall|m: int, k: int|
        0 <= m < keys.len() && 0 <= k < keys.len() ==> #[trigger] compared_keys(
            Order::Eq,
            keys[m],
            keys[k],
        ) is Int
}

/// The keys of the line through `i` along the last dimension.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn line(keys: HloValue, c: int, i: HloIndex) -> Seq<HloNum> {
    Seq::new(keys.ty.shape.last() as nat, |k: int| (keys.at)(c, i.drop_last().push(k)))
}

/// `o` has the places of a line of `n` in some order, each place once.
#[verifier::opaque]
pub open spec fn is_order(o: Seq<int>, n: nat) -> bool {
    &&& o.len() == n && o.no_duplicates()
    &&& forall|j: int| 0 <= j < n ==> 0 <= #[trigger] o[j] < n
}

/// Each of a run's orders is one of its line.
#[verifier::opaque]
pub open spec fn are_orders(orders: SortOrders) -> bool {
    forall|at: int, c: int, i: HloIndex, n: nat| is_order(#[trigger] orders(at, c, i, n), n)
}

/// What a run has of its own is what a chip may choose. Of the integers nothing is asked, since
/// each clamp moves them between its own bounds (`pressed`), whatever the text is. There is always
/// such a record (`lemma_some_own`), so what is proved for all of them is about something.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn is_own(own: RunsOwn) -> bool {
    are_orders(own.orders)
}

/// **There is something that a run can have of its own, for every text**: each line as it is, and 0
/// for each integer and each number.
pub proof fn lemma_some_own() -> (own: RunsOwn)
    ensures
        is_own(own),
        forall|at: int, c: int, i: HloIndex, n: nat| #[trigger]
            (own.orders)(at, c, i, n) == Seq::new(n, |j: int| j),
{
    reveal(is_order);
    reveal(are_orders);
    let own = RunsOwn {
        orders: |at: int, c: int, i: HloIndex, n: nat| Seq::new(n, |j: int| j),
        integers: |at: int, c: int, i: HloIndex| 0,
        numbers: |at: int, c: int, i: HloIndex| 0real,
    };
    assert forall|at: int, c: int, i: HloIndex, n: nat|
        is_order(#[trigger] (own.orders)(at, c, i, n), n) by {
        assert((own.orders)(at, c, i, n) =~= Seq::new(n, |j: int| j));
    }
    own
}

/// **Which place of its line comes to place `i.last()`** when chip `c` sorts by `keys`. Where every
/// two keys of the line can be compared it is the order that sorts them. By keys that are integers
/// a sort puts the places of each line in some order, each place once, also where the keys are not
/// known: which order is the run's own, by the sort's number `at`, the chip and the line. By floats
/// nothing is said where a key is not known: a NaN compares with nothing.
/// Of a place that the line does not have nothing is said.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn comes_from(w: RunStart, at: int, keys: HloValue, c: int, i: HloIndex) -> Option<
    int,
> {
    let ks = line(keys, c, i);
    if comparable(ks) {
        come_to(ks, i.last(), ks.len() as int)
    } else if float_format(keys.ty.element) || !(0 <= i.last() < ks.len()) {
        None
    } else {
        Some((w.own.orders)(at, c, i.drop_last(), ks.len())[i.last()])
    }
}

/// `x`, each line along the last dimension in the order in which sort `at` puts the same line of
/// `keys`. **All operands of one sort are put in the same order**, which is asked of the keys
/// alone.
#[verifier::opaque]
pub open spec fn sorted(w: RunStart, at: int, keys: HloValue, x: HloValue, to: Ty) -> HloValue {
    made(
        w,
        to,
        |c: int, i: HloIndex|
            match comes_from(w, at, keys, c, i) {
                Some(k) => (x.at)(c, i.drop_last().push(k)),
                None => HloNum::Unknown,
            },
    )
}

/// Result `k` of a pinned kernel: whatever it is, the contract of the kernel's role is assumed
/// where it is used.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn called(
    w: RunStart,
    kernel: PinnedKernel,
    xs: Seq<HloValue>,
    k: int,
    to: Ty,
) -> HloValue {
    made(w, to, (w.kernels)(kernel, xs, k))
}

// ---------------------------------------------------------------- Over the chips
/// The chip that has part `p` of a cut into `parts`, in the group of chip `c`. A part has
/// `chips / parts` copies, on chips that stand beside each other, and a group has each part once.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn holder(chips: int, parts: int, c: int, p: int) -> int {
    p * (chips / parts) + c % (chips / parts)
}

/// The sum over the parts of a cut.
#[verifier::opaque]
pub open spec fn all_reduce(w: RunStart, parts: int, x: HloValue, to: Ty) -> HloValue {
    made(
        w,
        to,
        |c: int, i: HloIndex|
            folded(
                Fold::Add,
                to.element,
                |p: int| (x.at)(holder(w.chips as int, parts, c, p), i),
                parts,
            ),
    )
}

/// The parts of a cut one behind the other.
#[verifier::opaque]
pub open spec fn all_gather(w: RunStart, cut: Cut, x: HloValue, to: Ty) -> HloValue {
    let (axis, parts) = (cut.axis as int, cut.parts as int);
    made(
        w,
        to,
        |c: int, i: HloIndex|
            {
                let own = x.ty.shape[axis] as int;
                (x.at)(
                    holder(w.chips as int, parts, c, i[axis] / own),
                    i.update(axis, i[axis] % own),
                )
            },
    )
}

/// A value that lay cut as `from`, cut along dimension `along` instead. Place `i` of chip `c` holds
/// what the chip with part `i[axis] / n` of the old cut has at `i[axis] % n`, in chip `c`'s part
/// along
/// `along`; `n` is the length that one part of the old cut has.
#[verifier::opaque]
pub open spec fn all_to_all(w: RunStart, from: Cut, along: int, x: HloValue, to: Ty) -> HloValue {
    let (axis, parts) = (from.axis as int, from.parts as int);
    let own = to.shape[along] as int;
    let part = |c: int| c / (w.chips as int / parts);
    made(
        w,
        to,
        |c: int, i: HloIndex|
            {
                let n = x.ty.shape[axis] as int;
                (x.at)(
                    holder(w.chips as int, parts, c, i[axis] / n),
                    i.update(axis, i[axis] % n).update(along, i[along] + part(c) * own),
                )
            },
    )
}

} // verus!
