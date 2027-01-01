//! **Whole values go along** ([`crate::meaning::lines_say`]): where all that is said of an
//! operation's operands is what the lines say of them, the same is true of its result, one lemma
//! for each operation, or for each kind.
#[cfg(verus_keep_ghost)]
use super::follows::*;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Order, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{lines_say::*, num::*, ops::*, RunStart};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Each element alone
/// A number in another type.
pub(crate) proof fn lemma_convert_follows(
    (w, v): (RunStart, RunStart),
    x: HloValue,
    y: HloValue,
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(x, y),
    ensures
        follows(convert(w, x, to), convert(v, y, to)),
{
    let (a, b) = (
        |c: int, i: HloIndex| converted((x.at)(c, i), to.element),
        |c: int, i: HloIndex| converted((y.at)(c, i), to.element),
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            lemma_at(x, y, c, i);
            lemma_converted_follows(to.element, (x.at)(c, i), (y.at)(c, i));
        }
    }
    lemma_made_follows((w, v), to, a, b);
}

/// The same bits in another type.
pub(crate) proof fn lemma_bits_follows(
    (w, v): (RunStart, RunStart),
    x: HloValue,
    y: HloValue,
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(x, y),
    ensures
        follows(bits_as(w, x, to), bits_as(v, y, to)),
{
    lemma_one_type(x, y);
    let (a, b) = (
        |c: int, i: HloIndex| rebitten(w.decode, (x.at)(c, i), x.ty.element, to.element),
        |c: int, i: HloIndex| rebitten(v.decode, (y.at)(c, i), y.ty.element, to.element),
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            lemma_at(x, y, c, i);
            lemma_rebitten_follows(
                w.decode,
                (y.ty.element, to.element),
                (x.at)(c, i),
                (y.at)(c, i),
            );
        }
    }
    lemma_made_follows((w, v), to, a, b);
}

/// An operation on each element.
pub(crate) proof fn lemma_unary_follows(
    (w, v): (RunStart, RunStart),
    op: UnaryOperation,
    x: HloValue,
    y: HloValue,
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(x, y),
    ensures
        follows(unary(w, op, x, to), unary(v, op, y, to)),
{
    let (a, b) = (
        |c: int, i: HloIndex| one(op, to.element, (x.at)(c, i)),
        |c: int, i: HloIndex| one(op, to.element, (y.at)(c, i)),
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            lemma_at(x, y, c, i);
            lemma_one_follows(op, to.element, (x.at)(c, i), (y.at)(c, i));
        }
    }
    lemma_made_follows((w, v), to, a, b);
}

/// An operation on two values.
pub(crate) proof fn lemma_binary_follows(
    (w, v): (RunStart, RunStart),
    op: BinaryOperation,
    has: (HloValue, HloValue),
    said: (HloValue, HloValue),
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(has.0, said.0) && follows(has.1, said.1),
    ensures
        follows(binary(w, op, has.0, has.1, to), binary(v, op, said.0, said.1, to)),
{
    let ((x, p), (y, q)) = (has, said);
    let (a, b) = (
        |c: int, i: HloIndex| two(op, to.element, (x.at)(c, i), (p.at)(c, i)),
        |c: int, i: HloIndex| two(op, to.element, (y.at)(c, i), (q.at)(c, i)),
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            lemma_at(x, y, c, i);
            lemma_at(p, q, c, i);
            lemma_two_follow(
                op,
                to.element,
                ((x.at)(c, i), (p.at)(c, i)),
                ((y.at)(c, i), (q.at)(c, i)),
            );
        }
    }
    lemma_made_follows((w, v), to, a, b);
}

/// A comparison of two.
pub(crate) proof fn lemma_compare_follows(
    (w, v): (RunStart, RunStart),
    order: Order,
    has: (HloValue, HloValue),
    said: (HloValue, HloValue),
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(has.0, said.0) && follows(has.1, said.1),
    ensures
        follows(compare(w, order, has.0, has.1, to), compare(v, order, said.0, said.1, to)),
{
    let ((x, p), (y, q)) = (has, said);
    let (a, b) = (
        |c: int, i: HloIndex| compared(order, (x.at)(c, i), (p.at)(c, i)),
        |c: int, i: HloIndex| compared(order, (y.at)(c, i), (q.at)(c, i)),
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            lemma_at(x, y, c, i);
            lemma_at(p, q, c, i);
            lemma_compared_follows(
                order,
                ((x.at)(c, i), (p.at)(c, i)),
                ((y.at)(c, i), (q.at)(c, i)),
            );
        }
    }
    lemma_made_follows((w, v), to, a, b);
}

// ---------------------------------------------------------------- Moved elements
/// **Each element is taken from a place that both sides name alike**: `from` says which, for
/// reshapes, transposes, broadcasts, slices and parts gathered over the chips.
pub(crate) proof fn lemma_moved_follows(
    (x, y): (HloValue, HloValue),
    (a, b): (HloValue, HloValue),
    exact: bool,
    from: spec_fn(int, HloIndex) -> (int, HloIndex),
)
    requires
        follows(x, y) && a.ty == b.ty && y.ty.element == b.ty.element && !exact,
        forall|c: int, i: HloIndex| #[trigger]
            (a.at)(c, i) == said(exact, b.ty.element, (x.at)(from(c, i).0, from(c, i).1)),
        forall|c: int, i: HloIndex| #[trigger]
            (b.at)(c, i) == said(exact, b.ty.element, (y.at)(from(c, i).0, from(c, i).1)),
    ensures
        follows(a, b),
{
    assert forall|c: int, i: HloIndex| follows_at(#[trigger] (a.at)(c, i), (b.at)(c, i)) by {
        let (p, j) = from(c, i);
        lemma_at(x, y, p, j);
        assert((b.at)(c, i) == said(exact, b.ty.element, (y.at)(p, j)));
    }
    reveal(follows);
}

/// Whole entries by their numbers.
pub(crate) proof fn lemma_take_rows_follows(
    (w, v): (RunStart, RunStart),
    has: (HloValue, HloValue),
    said: (HloValue, HloValue),
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(has.0, said.0) && follows(has.1, said.1),
        said.0.ty.element == to.element,
    ensures
        follows(take_rows(w, has.0, has.1, to), take_rows(v, said.0, said.1, to)),
{
    let ((x, p), (y, q)) = (has, said);
    let k = q.ty.shape.len() as int;
    let n = y.ty.shape[0] as int;
    lemma_one_type(x, y);
    lemma_one_type(p, q);
    let (a, b) = (
        |c: int, i: HloIndex|
            match (p.at)(c, i.take(k)) {
                HloNum::Int(r) => (x.at)(c, seq![clamped(r, n)] + i.skip(k)),
                _ => HloNum::Unknown,
            },
        |c: int, i: HloIndex|
            match (q.at)(c, i.take(k)) {
                HloNum::Int(r) => (y.at)(c, seq![clamped(r, n)] + i.skip(k)),
                _ => HloNum::Unknown,
            },
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            lemma_at(p, q, c, i.take(k));
            if (q.at)(c, i.take(k)) is Int {
                let j = seq![clamped((q.at)(c, i.take(k))->Int_0, n)] + i.skip(k);
                lemma_at(x, y, c, j);
            }
        }
    }
    lemma_made_follows((w, v), to, a, b);
}

/// One element a row, by its number.
pub(crate) proof fn lemma_take_along_follows(
    (w, v): (RunStart, RunStart),
    has: (HloValue, HloValue),
    said: (HloValue, HloValue),
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(has.0, said.0) && follows(has.1, said.1),
        said.0.ty.element == to.element,
    ensures
        follows(take_along(w, has.0, has.1, to), take_along(v, said.0, said.1, to)),
{
    let ((x, p), (y, q)) = (has, said);
    let n = y.ty.shape.last() as int;
    lemma_one_type(x, y);
    lemma_one_type(p, q);
    let (a, b) = (
        |c: int, i: HloIndex|
            match (p.at)(c, i) {
                HloNum::Int(r) => (x.at)(c, i.drop_last().push(clamped(r, n))),
                _ => HloNum::Unknown,
            },
        |c: int, i: HloIndex|
            match (q.at)(c, i) {
                HloNum::Int(r) => (y.at)(c, i.drop_last().push(clamped(r, n))),
                _ => HloNum::Unknown,
            },
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            lemma_at(p, q, c, i);
            if (q.at)(c, i) is Int {
                let j = i.drop_last().push(clamped((q.at)(c, i)->Int_0, n));
                lemma_at(x, y, c, j);
            }
        }
    }
    reveal(take_along);
    lemma_made_follows((w, v), to, a, b);
}

/// One of two, by a truth value.
pub(crate) proof fn lemma_select_follows(
    (w, v): (RunStart, RunStart),
    has: (HloValue, HloValue, HloValue),
    said: (HloValue, HloValue, HloValue),
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(has.0, said.0) && follows(has.1, said.1),
        follows(has.2, said.2),
        said.1.ty.element == to.element,
        said.2.ty.element == to.element,
    ensures
        follows(select(w, has.0, has.1, has.2, to), select(v, said.0, said.1, said.2, to)),
{
    let (a, b) = (
        |c: int, i: HloIndex|
            match (has.0.at)(c, i) {
                HloNum::Int(b) => if b == 0 {
                    (has.2.at)(c, i)
                } else {
                    (has.1.at)(c, i)
                },
                _ => HloNum::Unknown,
            },
        |c: int, i: HloIndex|
            match (said.0.at)(c, i) {
                HloNum::Int(b) => if b == 0 {
                    (said.2.at)(c, i)
                } else {
                    (said.1.at)(c, i)
                },
                _ => HloNum::Unknown,
            },
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            lemma_at(has.0, said.0, c, i);
            lemma_at(has.1, said.1, c, i);
            lemma_at(has.2, said.2, c, i);
        }
    }
    reveal(select);
    lemma_made_follows((w, v), to, a, b);
}

/// The element at an index of the parts laid one behind the other.
proof fn lemma_behind_follows(
    has: Seq<HloValue>,
    said: Seq<HloValue>,
    dim: int,
    e: Element,
    (c, i): (int, HloIndex),
)
    requires
        has.len() == said.len(),
        forall|j: int| 0 <= j < said.len() ==> follows(has[j], #[trigger] said[j]),
        forall|j: int| 0 <= j < said.len() ==> (#[trigger] said[j]).ty.element == e,
    ensures
        follows_at(behind(has, dim, c, i), behind(said, dim, c, i)),
    decreases said.len(),
{
    if said.len() > 0 {
        assert(follows(has[0], said[0]));
        lemma_at(has[0], said[0], c, i);
        let n = said[0].ty.shape[dim];
        if i[dim] < n {
        } else {
            let (p, q) = (has.drop_first(), said.drop_first());
            assert forall|j: int| 0 <= j < q.len() implies follows(p[j], #[trigger] q[j])
                && q[j].ty.element == e by {
                assert(follows(has[j + 1], said[j + 1]));
            }
            lemma_behind_follows(p, q, dim, e, (c, i.update(dim, i[dim] - n)));
        }
    }
}

/// Parts laid one behind the other.
pub(crate) proof fn lemma_concatenate_follows(
    (w, v): (RunStart, RunStart),
    dim: int,
    has: Seq<HloValue>,
    said: Seq<HloValue>,
    to: Ty,
)
    requires
        but_for_own(w, v) && has.len() == said.len(),
        forall|j: int| 0 <= j < said.len() ==> follows(has[j], #[trigger] said[j]),
        forall|j: int| 0 <= j < said.len() ==> (#[trigger] said[j]).ty.element == to.element,
    ensures
        follows(concatenate(w, dim, has, to), concatenate(v, dim, said, to)),
{
    let (a, b) = (
        |c: int, i: HloIndex| behind(has, dim, c, i),
        |c: int, i: HloIndex| behind(said, dim, c, i),
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            lemma_behind_follows(has, said, dim, to.element, (c, i));
        }
    }
    lemma_made_follows((w, v), to, a, b);
}

// ---------------------------------------------------------------- Many to one
/// Dimensions folded away.
pub(crate) proof fn lemma_reduce_follows(
    (w, v): (RunStart, RunStart),
    (f, dims): (Fold, Seq<usize>),
    x: HloValue,
    y: HloValue,
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(x, y) && y.ty.element == to.element,
    ensures
        follows(reduce(w, f, dims, x, to), reduce(v, f, dims, y, to)),
{
    let e = to.element;
    lemma_one_type(x, y);
    let sizes = lengths(y.ty.shape, dims);
    let (g, h) = (reduce(w, f, dims, x, to), reduce(v, f, dims, y, to));
    // Written as the operation writes them, so that they are its own functions.
    let (a, b) = (
        |c: int, i: HloIndex|
            folded(
                f,
                e,
                |k: int| (x.at)(c, woven(x.ty.shape.len(), dims, unflat(sizes, k), i)),
                volume(sizes),
            ),
        |c: int, i: HloIndex|
            folded(
                f,
                e,
                |k: int| (y.at)(c, woven(y.ty.shape.len(), dims, unflat(sizes, k), i)),
                volume(sizes),
            ),
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            let (p, q) = (
                |k: int| (x.at)(c, woven(x.ty.shape.len(), dims, unflat(sizes, k), i)),
                |k: int| (y.at)(c, woven(y.ty.shape.len(), dims, unflat(sizes, k), i)),
            );
            assert forall|k: int| 0 <= k < volume(sizes) implies follows_at(
                #[trigger] p(k),
                q(k),
            ) by {
                let j = woven(y.ty.shape.len(), dims, unflat(sizes, k), i);
                lemma_at(x, y, c, j);
            }
            lemma_folded_follows(f, e, p, q, volume(sizes));
        }
    }
    lemma_made_follows((w, v), to, a, b);
    assert(g == made(w, to, a) && h == made(v, to, b)) by {
        reveal(reduce);
    }
}

/// A sum over the parts of a cut.
pub(crate) proof fn lemma_all_reduce_follows(
    (w, v): (RunStart, RunStart),
    parts: int,
    x: HloValue,
    y: HloValue,
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(x, y) && y.ty.element == to.element,
    ensures
        follows(all_reduce(w, parts, x, to), all_reduce(v, parts, y, to)),
{
    let (e, n) = (to.element, w.chips as int);
    let (a, b) = (
        |c: int, i: HloIndex|
            folded(Fold::Add, e, |p: int| (x.at)(holder(n, parts, c, p), i), parts),
        |c: int, i: HloIndex|
            folded(Fold::Add, e, |p: int| (y.at)(holder(n, parts, c, p), i), parts),
    );
    if !float_format(to.element) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            let (p, q) = (
                |p: int| (x.at)(holder(n, parts, c, p), i),
                |p: int| (y.at)(holder(n, parts, c, p), i),
            );
            assert forall|k: int| 0 <= k < parts implies follows_at(#[trigger] p(k), q(k)) by {
                let j = holder(n, parts, c, k);
                lemma_at(x, y, j, i);
            }
            lemma_folded_follows(Fold::Add, e, p, q, parts);
        }
    }
    lemma_made_follows((w, v), to, a, b);
    assert(all_reduce(w, parts, x, to) == made(w, to, a) && all_reduce(v, parts, y, to) == made(
        v,
        to,
        b,
    )) by {
        reveal(all_reduce);
    }
}

/// The sums of products.
pub(crate) proof fn lemma_dot_follows(
    (w, v): (RunStart, RunStart),
    batch: (Seq<usize>, Seq<usize>),
    contract: (Seq<usize>, Seq<usize>),
    has: (HloValue, HloValue),
    said: (HloValue, HloValue),
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(has.0, said.0) && follows(has.1, said.1),
    ensures
        follows(
            dot(w, batch, contract, has.0, has.1, to),
            dot(v, batch, contract, said.0, said.1, to),
        ),
{
    let (e, (x, p), (y, q)) = (to.element, has, said);
    lemma_one_type(x, y);
    lemma_one_type(p, q);
    let (rx, ry) = (y.ty.shape.len(), q.ty.shape.len());
    let (dx, dy) = (batch.0 + contract.0, batch.1 + contract.1);
    let sizes = lengths(y.ty.shape, contract.0);
    let n = batch.0.len() as int;
    let m = n + left_of(rx, dx).len();
    let (a, b) = (
        |c: int, i: HloIndex|
            folded(
                Fold::Add,
                e,
                |k: int|
                    two(
                        BinaryOperation::Multiply,
                        e,
                        (x.at)(c, woven(rx, dx, i.take(n) + unflat(sizes, k), i.subrange(n, m))),
                        (p.at)(c, woven(ry, dy, i.take(n) + unflat(sizes, k), i.skip(m))),
                    ),
                volume(sizes),
            ),
        |c: int, i: HloIndex|
            folded(
                Fold::Add,
                e,
                |k: int|
                    two(
                        BinaryOperation::Multiply,
                        e,
                        (y.at)(c, woven(rx, dx, i.take(n) + unflat(sizes, k), i.subrange(n, m))),
                        (q.at)(c, woven(ry, dy, i.take(n) + unflat(sizes, k), i.skip(m))),
                    ),
                volume(sizes),
            ),
    );
    if !float_format(e) {
        assert forall|c: int, i: HloIndex| follows_at(#[trigger] a(c, i), b(c, i)) by {
            let (f, g) = (
                |k: int|
                    two(
                        BinaryOperation::Multiply,
                        e,
                        (x.at)(c, woven(rx, dx, i.take(n) + unflat(sizes, k), i.subrange(n, m))),
                        (p.at)(c, woven(ry, dy, i.take(n) + unflat(sizes, k), i.skip(m))),
                    ),
                |k: int|
                    two(
                        BinaryOperation::Multiply,
                        e,
                        (y.at)(c, woven(rx, dx, i.take(n) + unflat(sizes, k), i.subrange(n, m))),
                        (q.at)(c, woven(ry, dy, i.take(n) + unflat(sizes, k), i.skip(m))),
                    ),
            );
            assert forall|k: int| 0 <= k < volume(sizes) implies follows_at(
                #[trigger] f(k),
                g(k),
            ) by {
                let j = woven(rx, dx, i.take(n) + unflat(sizes, k), i.subrange(n, m));
                let l = woven(ry, dy, i.take(n) + unflat(sizes, k), i.skip(m));
                lemma_at(x, y, c, j);
                lemma_at(p, q, c, l);
                lemma_two_follow(
                    BinaryOperation::Multiply,
                    e,
                    ((x.at)(c, j), (p.at)(c, l)),
                    ((y.at)(c, j), (q.at)(c, l)),
                );
            }
            lemma_folded_follows(Fold::Add, e, f, g, volume(sizes));
        }
    }
    lemma_made_follows((w, v), to, a, b);
    assert(dot(w, batch, contract, x, p, to) == made(w, to, a) && dot(v, batch, contract, y, q, to)
        == made(v, to, b)) by {
        reveal(dot);
    }
}

} // verus!
