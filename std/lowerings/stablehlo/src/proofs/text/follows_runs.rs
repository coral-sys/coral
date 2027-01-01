//! **What asks more than its operands** ([`crate::meaning::lines_say`]): rows that are put, where
//! two may go to one entry; a sort, whose order for the module is the one that the line's keys
//! give; and the lines of an abbreviation, where the module's clamp has the integers that the
//! line which reads its operand found there.
#[cfg(verus_keep_ghost)]
use super::follows::*;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{lines_say::*, num::*, ops::*, RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::sorting::{lemma_comparable, lemma_sorting, sorting};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Rows that are put
/// Each index is known.
spec fn all_named(to: HloValue, c: int) -> bool {
    forall|u: int| 0 <= u < to.ty.shape[0] ==> #[trigger] index_at(to, c, u) is Int
}

/// Then both sides have the same ones, and the same row comes last to an entry.
proof fn lemma_same_last(p: HloValue, q: HloValue, (c, row): (int, int), n: int)
    requires
        follows(p, q) && all_named(q, c) && n <= q.ty.shape[0],
    ensures
        all_named(p, c) && last_to(p, c, row, n) == last_to(q, c, row, n),
        forall|u: int| #[trigger] goes_to(p, c, u, row) == goes_to(q, c, u, row),
        last_to(q, c, row, n) matches Some(u) ==> goes_to(q, c, u, row),
    decreases n,
{
    lemma_one_type(p, q);
    assert forall|u: int| 0 <= u < q.ty.shape[0] implies #[trigger] index_at(p, c, u) == index_at(
        q,
        c,
        u,
    ) by {
        assert(index_at(q, c, u) is Int);
        lemma_at(p, q, c, seq![u]);
    }
    if n > 0 {
        lemma_same_last(p, q, (c, row), n - 1);
    }
}

/// All rows that go to entry `i[0]` have one element there.
spec fn one_there(to: HloValue, rows: HloValue, c: int, i: HloIndex, u: int) -> bool {
    forall|v: int| #[trigger]
        goes_to(to, c, v, i[0]) ==> (rows.at)(c, i.update(0, v)) == (rows.at)(c, i.update(0, u))
}

/// An element behind rows that are put, for integers.
proof fn lemma_put_at(
    w: RunStart,
    (x, to, rows): (HloValue, HloValue, HloValue),
    ty: Ty,
    c: int,
    i: HloIndex,
)
    requires
        !float_format(ty.element),
    ensures
        (put_rows(w, x, to, rows, ty).at)(c, i) == if !all_named(to, c) {
            HloNum::Unknown
        } else {
            match last_to(to, c, i[0], to.ty.shape[0] as int) {
                Some(u) => if one_there(to, rows, c, i, u) {
                    (rows.at)(c, i.update(0, u))
                } else {
                    HloNum::Unknown
                },
                None => (x.at)(c, i),
            }
        },
{
    reveal(put_rows);
}

/// Rows put into a value: where the module says something of an entry to which two go, it says one
/// thing of both, and the lines say the same.
pub(crate) proof fn lemma_put_rows_follows(
    (w, v): (RunStart, RunStart),
    has: (HloValue, HloValue, HloValue),
    said: (HloValue, HloValue, HloValue),
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(has.0, said.0) && follows(has.1, said.1),
        follows(has.2, said.2),
        said.0.ty.element == to.element && said.2.ty.element == to.element,
    ensures
        follows(put_rows(w, has.0, has.1, has.2, to), put_rows(v, said.0, said.1, said.2, to)),
{
    let (a, b) = (put_rows(w, has.0, has.1, has.2, to), put_rows(v, said.0, said.1, said.2, to));
    assert(a.ty == to && b.ty == to) by {
        reveal(put_rows);
    }
    assert forall|c: int, i: HloIndex| follows_at(#[trigger] (a.at)(c, i), (b.at)(c, i)) by {
        if float_format(to.element) {
            reveal(put_rows);
        } else {
            lemma_put_follows_at((w, v), has, said, to, c, i);
        }
    }
    reveal(follows);
}

/// One element of it.
proof fn lemma_put_follows_at(
    (w, v): (RunStart, RunStart),
    (x, p, r): (HloValue, HloValue, HloValue),
    (y, q, s): (HloValue, HloValue, HloValue),
    to: Ty,
    c: int,
    i: HloIndex,
)
    requires
        !float_format(to.element) && follows(x, y) && follows(p, q) && follows(r, s),
    ensures
        follows_at((put_rows(w, x, p, r, to).at)(c, i), (put_rows(v, y, q, s, to).at)(c, i)),
{
    lemma_put_at(w, (x, p, r), to, c, i);
    lemma_put_at(v, (y, q, s), to, c, i);
    if all_named(q, c) {
        let n = q.ty.shape[0] as int;
        lemma_one_type(p, q);
        lemma_same_last(p, q, (c, i[0]), n);
        match last_to(q, c, i[0], n) {
            None => lemma_at(x, y, c, i),
            Some(u) => {
                lemma_at(r, s, c, i.update(0, u));
                if one_there(q, s, c, i, u) && (s.at)(c, i.update(0, u)) is Int {
                    assert forall|t: int| #[trigger] goes_to(p, c, t, i[0]) implies (r.at)(
                        c,
                        i.update(0, t),
                    ) == (r.at)(c, i.update(0, u)) by {
                        assert(goes_to(q, c, t, i[0]));
                        lemma_at(r, s, c, i.update(0, t));
                    }
                }
            },
        }
    }
}

/// Rows put by a program that promises that no two go to one entry: where the module knows that the
/// promise is true on every chip, the lines have the same entries, and so it is true there; else
/// the module says nothing.
pub(crate) proof fn lemma_put_rows_all_differ_follows(
    (w, v): (RunStart, RunStart),
    has: (HloValue, HloValue, HloValue),
    said: (HloValue, HloValue, HloValue),
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(has.0, said.0) && follows(has.1, said.1),
        follows(has.2, said.2),
        said.0.ty.element == to.element && said.2.ty.element == to.element,
    ensures
        follows(
            put_rows_all_differ(w, has.0, has.1, has.2, to),
            put_rows_all_differ(v, said.0, said.1, said.2, to),
        ),
{
    let (a, b) = (
        put_rows_all_differ(w, has.0, has.1, has.2, to),
        put_rows_all_differ(v, said.0, said.1, said.2, to),
    );
    let (p, q) = (put_rows(w, has.0, has.1, has.2, to), put_rows(v, said.0, said.1, said.2, to));
    lemma_put_rows_follows((w, v), has, said, to);
    if all_differ_on_every_chip(said.1, v.chips) {
        lemma_promise_kept(has.1, said.1, v.chips);
    }
    assert(a.ty == to && b.ty == to) by {
        reveal(put_rows_all_differ);
    }
    assert forall|c: int, i: HloIndex| follows_at(#[trigger] (a.at)(c, i), (b.at)(c, i)) by {
        lemma_at(p, q, c, i);
        reveal(put_rows_all_differ);
    }
    reveal(follows);
}

/// Entries that are all known and all differ are the ones that the line reads.
proof fn lemma_promise_kept(p: HloValue, q: HloValue, chips: nat)
    requires
        follows(p, q) && all_differ_on_every_chip(q, chips),
    ensures
        all_differ_on_every_chip(p, chips),
{
    lemma_one_type(p, q);
    reveal(all_differ_on_every_chip);
    assert forall|c: int| 0 <= c < chips implies #[trigger] all_differ(p, c) by {
        assert(all_differ(q, c));
        reveal(all_differ);
        assert forall|t: int| 0 <= t < q.ty.shape[0] implies #[trigger] index_at(p, c, t)
            == index_at(q, c, t) by {
            assert(index_at(q, c, t) is Int);
            lemma_at(p, q, c, seq![t]);
        }
    }
}

// ---------------------------------------------------------------- Sorts
/// Each element is an integer.
pub(crate) open spec fn all_whole(x: HloValue) -> bool {
    forall|c: int, i: HloIndex| #[trigger] (x.at)(c, i) is Int
}

/// Integers can be compared.
pub(crate) proof fn lemma_integers_compare(ks: Seq<HloNum>)
    requires
        forall|k: int| 0 <= k < ks.len() ==> #[trigger] ks[k] is Int,
    ensures
        comparable(ks),
{
    reveal(comparable);
    reveal(compared_keys);
    reveal(compared);
}

/// Keys of which every two can be compared are the ones that the line reads.
proof fn lemma_same_keys(x: HloValue, y: HloValue, c: int, i: HloIndex)
    requires
        follows(x, y) && comparable(line(y, c, i)),
    ensures
        line(x, c, i) == line(y, c, i),
{
    let (ks, ls) = (line(x, c, i), line(y, c, i));
    lemma_one_type(x, y);
    assert forall|k: int| 0 <= k < ls.len() implies ks[k] == ls[k] by {
        lemma_at(x, y, c, i.drop_last().push(k));
        assert(compared_keys(Order::Eq, ls[k], ls[k]) is Int) by {
            reveal(comparable);
        }
        reveal(compared_keys);
        reveal(compared);
    }
    assert(ks =~= ls);
}

/// The order that `own` has for sort `at` is the one of `keys`, line by line.
#[verifier::opaque]
pub(crate) open spec fn orders_of(own: RunsOwn, at: int, keys: HloValue) -> bool {
    forall|c: int, i: HloIndex|
        (own.orders)(at, c, #[trigger] i.drop_last(), line(keys, c, i).len()) == sorting(
            #[trigger] line(keys, c, i),
        )
}

/// **A sort**: a line's keys of an integer type are integers, so they can be compared; where the
/// module knows them not, it has the order that they give from its run.
pub(crate) proof fn lemma_sorted_follows(
    (w, v): (RunStart, RunStart),
    (at, to_be): (int, int),
    has: (HloValue, HloValue),
    said: (HloValue, HloValue),
    to: Ty,
)
    requires
        but_for_own(w, v) && follows(has.0, said.0) && follows(has.1, said.1),
        said.1.ty.element == to.element,
        !float_format(has.0.ty.element) ==> orders_of(v.own, to_be, has.0) && all_whole(has.0),
    ensures
        follows(sorted(w, at, has.0, has.1, to), sorted(v, to_be, said.0, said.1, to)),
{
    let ((p, x), (q, y)) = (has, said);
    let (a, b) = (sorted(w, at, p, x, to), sorted(v, to_be, q, y, to));
    lemma_one_type(p, q);
    lemma_one_type(x, y);
    assert(a.ty == to && b.ty == to) by {
        reveal(sorted);
    }
    assert forall|c: int, i: HloIndex| follows_at(#[trigger] (a.at)(c, i), (b.at)(c, i)) by {
        lemma_same_place((w, v), (at, to_be), p, q, c, i);
        let n = comes_from(v, to_be, q, c, i);
        if n is Some {
            lemma_at(x, y, c, i.drop_last().push(n->0));
        }
        reveal(sorted);
    }
    reveal(follows);
}

/// Where the module names a place, the line names the same.
proof fn lemma_same_place(
    (w, v): (RunStart, RunStart),
    (at, to_be): (int, int),
    x: HloValue,
    y: HloValue,
    c: int,
    i: HloIndex,
)
    requires
        follows(x, y),
        !float_format(x.ty.element) ==> orders_of(v.own, to_be, x) && all_whole(x),
    ensures
        comes_from(v, to_be, y, c, i) is Some ==> comes_from(w, at, x, c, i) == comes_from(
            v,
            to_be,
            y,
            c,
            i,
        ),
{
    let (ks, ls) = (line(x, c, i), line(y, c, i));
    lemma_one_type(x, y);
    if comparable(ls) {
        lemma_same_keys(x, y, c, i);
    } else if !float_format(y.ty.element) && 0 <= i.last() < ls.len() {
        assert forall|k: int| 0 <= k < ks.len() implies #[trigger] ks[k] is Int by {
            assert((x.at)(c, i.drop_last().push(k)) is Int);
        }
        lemma_integers_compare(ks);
        lemma_comparable(ks);
        lemma_sorting(ks);
        assert(ks.len() == ls.len());
        assert(come_to(ks, i.last(), ks.len() as int) == Some(sorting(ks)[i.last()]));
        assert((v.own.orders)(to_be, c, i.drop_last(), ks.len()) == sorting(ks)) by {
            reveal(orders_of);
        }
    }
}

// ---------------------------------------------------------------- The lines of an abbreviation
/// **A clamp's four lines**: `x` is the operand as its line reads it, `y` what the module says of
/// it, and the module's run has for this clamp the integers that the line reads. The lines read
/// each other as `p` picks, which matters nowhere: each says an integer.
pub(crate) proof fn lemma_clamp_follows(
    (w, v): (RunStart, RunStart),
    (least, most): (i64, i64),
    of: Ty,
    x: HloValue,
    y: HloValue,
    at: int,
    p: (
        spec_fn(int, HloIndex) -> int,
        spec_fn(int, HloIndex) -> int,
        spec_fn(int, HloIndex) -> int,
    ),
)
    requires
        but_for_own(w, v) && follows(x, y) && y.ty == of,
        !float_format(of.element) ==> forall|c: int, i: HloIndex| #[trigger]
            (x.at)(c, i) is Int && (v.own.integers)(at, c, i) == (x.at)(c, i)->Int_0,
    ensures
        ({
            let a = constant(w, Number::Int(most), of);
            let b = binary(w, BinaryOperation::Minimum, x, read_as(a, p.0), of);
            let c = constant(w, Number::Int(least), of);
            follows(
                binary(w, BinaryOperation::Maximum, read_as(b, p.1), read_as(c, p.2), of),
                clamp(v, at, (least as int, most as int), y, of),
            )
        }),
{
    let (e, ends) = (of.element, (least as int, most as int));
    let a = constant(w, Number::Int(most), of);
    let b = binary(w, BinaryOperation::Minimum, x, read_as(a, p.0), of);
    let l = constant(w, Number::Int(least), of);
    let z = binary(w, BinaryOperation::Maximum, read_as(b, p.1), read_as(l, p.2), of);
    let s = clamp(v, at, ends, y, of);
    lemma_one_type(x, y);
    assert forall|c: int, i: HloIndex| follows_at(#[trigger] (z.at)(c, i), (s.at)(c, i)) by {
        if !are_bounds(e, ends) {
            assert((s.at)(c, i) is Unknown) by {
                reveal(pressed);
            }
        } else {
            assert((x.at)(c, i) is Int);
            let h = (x.at)(c, i)->Int_0;
            assert((a.at)(c, i) == HloNum::Int(ends.1) && (l.at)(c, i) == HloNum::Int(ends.0)) by {
                reveal(number);
            }
            reveal(two);
            reveal(two_integers);
            assert((z.at)(c, i) == HloNum::Int(between(h, ends)));
            lemma_at(x, y, c, i);
            assert((s.at)(c, i) == HloNum::Int(between(h, ends))) by {
                reveal(pressed);
            }
        }
    }
    reveal(follows);
}

/// **"Is no number"** of integers: the module says nothing, whatever the lines say.
pub(crate) proof fn lemma_none_follows(v: RunStart, x: HloValue, y: HloValue, z: HloValue, to: Ty)
    requires
        follows(x, y) && z.ty == to,
    ensures
        follows(z, is_none(v, y, to)),
{
    let s = is_none(v, y, to);
    assert forall|c: int, i: HloIndex| follows_at(#[trigger] (z.at)(c, i), (s.at)(c, i)) by {
        lemma_at(x, y, c, i);
        reveal(none_in);
    }
    reveal(follows);
}

} // verus!
