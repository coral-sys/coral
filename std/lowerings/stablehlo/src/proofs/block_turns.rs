//! **The groups of a step one after the other** (`groups_in_turn` and `after` in
//! `emit/blocks/kept.rs`): each group is read and answered by itself, and the results are laid one
//! behind the other.
//!
//! - **The wait changes nothing** (`lemma_after`): a list that goes through a barrier with one more
//!   number behind it, and is cut out again, has the same numbers at each of its places. Whatever
//!   that one number is, none of the list's hangs on it.
//! - **A group by itself has the group's answers** (`lemma_group_answers`).
//! - **The results behind each other are those of all groups** (`lemma_groups_joined`).
#[cfg(verus_keep_ghost)]
use super::{
    array_places::{lemma_index_of, lemma_place_of},
    block_answers::*,
    block_asks::*,
    block_places::lemma_one_length,
    block_rounds::{at2, is_truth},
    block_step::*,
    block_told::*,
    last_rows::told_at,
    rows::typed_as,
};
#[cfg(verus_keep_ghost)]
use crate::builder::together;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The wait
/// Two arrays of this shape have the same at each of its places.
#[verifier::opaque]
pub(crate) open spec fn same_inside(a: HloMeaning, b: HloMeaning, shape: Seq<u64>) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        inside(shape, i) ==> #[trigger] (a(w).at)(c, i) == (b(w).at)(c, i)
}

/// The whole numbers `x`, of the shape `from`, in the shape `to`: themselves where it is theirs.
pub(crate) open spec fn in_shape(x: HloMeaning, from: Seq<u64>, to: Seq<u64>) -> HloMeaning {
    if from == to {
        x
    } else {
        means::reshape(x, Ty { element: Element::I32, shape: to })
    }
}

/// What `after` makes of a list of `count` numbers, with `word` behind them in the barrier.
pub(crate) open spec fn waited(
    (list, word): (HloMeaning, HloMeaning),
    shape: Seq<u64>,
    (count, all): (u64, u64),
) -> HloMeaning {
    let (whole, line) = (
        Ty { element: Element::I32, shape: seq![all] },
        Ty { element: Element::I32, shape: seq![count] },
    );
    let both = means::concatenate(0, seq![in_shape(list, shape, line.shape), word], whole);
    in_shape(means::slice(seq![0u64], means::barrier(both, whole), line), line.shape, shape)
}

/// **The list is there again, each number at its place.**
pub(crate) proof fn lemma_after(
    (list, word): (HloMeaning, HloMeaning),
    shape: Seq<u64>,
    (count, all): (u64, u64),
)
    requires
        typed_as(list, Ty { element: Element::I32, shape }) && volume(shape) == count,
    ensures
        same_inside(waited((list, word), shape, (count, all)), list, shape),
{
    let (one, whole) = (seq![count], Ty { element: Element::I32, shape: seq![all] });
    let line = Ty { element: Element::I32, shape: one };
    let flat_list = in_shape(list, shape, one);
    let parts = seq![flat_list, word];
    let both = means::concatenate(0, parts, whole);
    let cut = means::slice(seq![0u64], means::barrier(both, whole), line);
    let out = waited((list, word), shape, (count, all));
    assert forall|w: RunStart, c: int, i: HloIndex| inside(shape, i) implies #[trigger] (out(w).at)(
        c,
        i,
    ) == (list(w).at)(c, i) by {
        let j = flat(shape, i);
        lemma_place_of(shape, i);
        lemma_one_length(count, j);
        lemma_index_of(one, j);
        assert(flat(one, seq![j]) == j);
        assert(list(w).ty == (Ty { element: Element::I32, shape })) by {
            reveal(typed_as);
        }
        // In a line, through the barrier, out of it, and back in its shape.
        assert((flat_list(w).at)(c, seq![j]) == (list(w).at)(c, i));
        assert(flat_list(w).ty.shape == one);
        let of = means::all_in(parts, w);
        assert(of[0] == flat_list(w) && of.len() == 2 && seq![j][0] == j);
        assert(behind(of, 0, c, seq![j]) == (of[0].at)(c, seq![j]));
        assert((both(w).at)(c, seq![j]) == (flat_list(w).at)(c, seq![j]));
        let from = seq![j];
        assert(Seq::new(from.len(), |d: int| from[d] + seq![0u64][d]) =~= from);
        assert((cut(w).at)(c, seq![j]) == (both(w).at)(c, seq![j]));
        if shape == one {
            assert(i == seq![j]);
        }
    }
    reveal(same_inside);
}

// ---------------------------------------------------------------- One group by itself
/// `o` is group `k` of `l`, laid by itself.
#[verifier::opaque]
pub(crate) open spec fn is_group(l: RowsLaid, k: int, o: RowsLaid) -> bool {
    &&& o.groups == 1 && o.many == l.many && 0 <= k < l.groups
    &&& forall|w: RunStart, c: int, p: int|
        0 <= p < l.many ==> #[trigger] told_at((o.row)(w), c, (0, p)) == told_at(
            (l.row)(w),
            c,
            (k, p),
        ) && told_at((o.counts)(w), c, (0, p)) == told_at((l.counts)(w), c, (k, p))
}

/// **A group that is cut out, and whose rows have waited, is that group.**
pub(crate) proof fn lemma_is_group(
    l: RowsLaid,
    (k, many): (u64, u64),
    o: RowsLaid,
    (cut_type, truths): (Ty, Ty),
)
    requires
        k < l.groups && l.many == many && o.groups == 1 && o.many == many,
        cut_type == (Ty { element: Element::I32, shape: seq![1u64, many] }),
        truths == (Ty { element: Element::Bool, shape: seq![1u64, many] }),
        same_inside(o.row, means::slice(seq![k, 0u64], l.row, cut_type), cut_type.shape),
        o.counts == means::slice(seq![k, 0u64], l.counts, truths),
    ensures
        is_group(l, k as int, o),
{
    let from = seq![k, 0u64];
    assert forall|w: RunStart, c: int, p: int| 0 <= p < l.many implies #[trigger] told_at(
        (o.row)(w),
        c,
        (0, p),
    ) == told_at((l.row)(w), c, (k as int, p)) && told_at((o.counts)(w), c, (0, p)) == told_at(
        (l.counts)(w),
        c,
        (k as int, p),
    ) by {
        let i = seq![0int, p];
        assert(inside(cut_type.shape, i)) by {
            reveal(inside);
        }
        assert(Seq::new(i.len(), |d: int| i[d] + from[d]) =~= seq![k as int, p]);
        reveal(same_inside);
        assert(((o.row)(w).at)(c, i) == (means::slice(from, l.row, cut_type)(w).at)(c, i));
    }
    reveal(is_group);
}

/// Each place of group `k` that counts has its row's answer in `out`, which is the group's alone.
#[verifier::opaque]
pub(crate) open spec fn group_answers(a: StepAsks, l: RowsLaid, k: int, out: HloMeaning) -> bool {
    forall|at: (RunStart, int), live: int, p: int, r: int, i: int|
        #![trigger of_one_request(l, a.call(at), at, live), a.call(at).is_row_of(l.row_at(at, (k, p)), r), at2(out(at.0), at.1, p, i)]
        at.0.exact && a.lists_right(at, live) && of_one_request(l, a.call(at), at, live) && 0 <= p
            < l.many && l.counts_at(at, (k, p)) && a.call(at).is_row_of(l.row_at(at, (k, p)), r)
            && a.known(at, (l.row_at(at, (k, p)), r)) && 0 <= i < a.count() ==> at2(
            out(at.0),
            at.1,
            p,
            i,
        ) == HloNum::Real(a.owed(at, (l.row_at(at, (k, p)), r), i))
}

/// What holds of the rows of all groups holds of those of one.
proof fn lemma_one_is_of_one_request(
    (l, k, o): (RowsLaid, int, RowsLaid),
    x: crate::proofs::attention::PagedCall,
    at: (RunStart, int),
    live: int,
)
    requires
        is_group(l, k, o) && of_one_request(l, x, at, live),
    ensures
        of_one_request(o, x, at, live),
{
    reveal(is_group);
    reveal(of_one_request);
    assert forall|m: int, p: int| 0 <= m < o.groups && 0 <= p < o.many implies is_truth(
        #[trigger] told_at((o.counts)(at.0), at.1, (m, p)),
    ) && (o.counts_at(at, (m, p)) ==> stands_with_the_first(o, x, at, live, (m, p))) by {
        assert(m == 0);
        assert(told_at((o.row)(at.0), at.1, (0, p)) == told_at((l.row)(at.0), at.1, (k, p)));
        assert(told_at((o.row)(at.0), at.1, (0, 0)) == told_at((l.row)(at.0), at.1, (k, 0)));
        assert(told_at((l.counts)(at.0), at.1, (k, p)) == told_at((o.counts)(at.0), at.1, (0, p)));
        if o.counts_at(at, (m, p)) {
            assert(l.counts_at(at, (k, p)));
            assert(stands_with_the_first(l, x, at, live, (k, p)));
            assert(o.row_at(at, (0, p)) == l.row_at(at, (k, p)));
            assert(o.row_at(at, (0, 0)) == l.row_at(at, (k, 0)));
        }
    }
}

/// **A group by itself has the answers of the group.**
pub(crate) proof fn lemma_group_answers(
    a: StepAsks,
    (l, k, o): (RowsLaid, int, RowsLaid),
    out: HloMeaning,
)
    requires
        is_group(l, k, o) && places_answer(a, o, out),
    ensures
        group_answers(a, l, k, out),
{
    assert forall|at: (RunStart, int), live: int, p: int, r: int, i: int|
        #![trigger of_one_request(l, a.call(at), at, live), a.call(at).is_row_of(l.row_at(at, (k, p)), r), at2(out(at.0), at.1, p, i)]
        at.0.exact && a.lists_right(at, live) && of_one_request(l, a.call(at), at, live) && 0 <= p
            < l.many && l.counts_at(at, (k, p)) && a.call(at).is_row_of(l.row_at(at, (k, p)), r)
            && a.known(at, (l.row_at(at, (k, p)), r)) && 0 <= i < a.count() implies at2(
        out(at.0),
        at.1,
        p,
        i,
    ) == HloNum::Real(a.owed(at, (l.row_at(at, (k, p)), r), i)) by {
        let x = a.call(at);
        lemma_one_is_of_one_request((l, k, o), x, at, live);
        reveal(is_group);
        assert(told_at((o.row)(at.0), at.1, (0, p)) == told_at((l.row)(at.0), at.1, (k, p)));
        assert(o.row_at(at, (0, p)) == l.row_at(at, (k, p)) && o.counts_at(at, (0, p)));
        lemma_mul_basics(o.many);
        reveal(places_answer);
        assert(place_number(o, out, at, (0, p), i) == at2(out(at.0), at.1, p, i));
    }
    reveal(group_answers);
}

// ---------------------------------------------------------------- All groups
/// Number `i` of row `p` of part `k`, where parts of `many` rows lie one behind the other.
pub(crate) open spec fn joined_row(
    out: HloMeaning,
    many: int,
    (w, c): (RunStart, int),
    (k, p): (int, int),
    i: int,
) -> HloNum {
    at2(out(w), c, k * many + p, i)
}

/// Row `p` of part `k` is row `k * many + p` of `out`.
#[verifier::opaque]
pub(crate) open spec fn are_joined(parts: Seq<HloMeaning>, out: HloMeaning, many: int) -> bool {
    forall|w: RunStart, c: int, k: int, p: int, i: int|
        #![trigger joined_row(out, many, (w, c), (k, p), i)]
        w.exact && 0 <= k < parts.len() && 0 <= p < many ==> joined_row(
            out,
            many,
            (w, c),
            (k, p),
            i,
        ) == at2(parts[k](w), c, p, i)
}

/// One part is all.
pub(crate) proof fn lemma_one_part(part: HloMeaning, many: int)
    ensures
        are_joined(seq![part], part, many),
{
    lemma_mul_basics(many);
    reveal(are_joined);
}

/// Row `p` of part `k` of parts that have `many` rows each.
proof fn lemma_in_part(parts: Seq<HloValue>, many: u64, (c, k, p, i): (int, int, int, int))
    requires
        forall|j: int| 0 <= j < parts.len() ==> (#[trigger] parts[j]).ty.shape[0] == many,
        0 <= k < parts.len() && 0 <= p < many,
    ensures
        behind(parts, 0, c, seq![k * many + p, i]) == at2(parts[k], c, p, i),
    decreases k,
{
    let at = seq![k * many + p, i];
    assert(parts[0].ty.shape[0] == many && at[0] == k * many + p);
    if k == 0 {
        lemma_mul_basics(many as int);
        assert(at =~= seq![p, i]);
    } else {
        let rest = parts.drop_first();
        lemma_mul_nonnegative(k - 1, many as int);
        lemma_mul_is_distributive_add_other_way(many as int, k - 1, 1);
        lemma_mul_basics(many as int);
        assert(k * many == (k - 1) * many + many);
        assert(at.update(0, at[0] - many) =~= seq![(k - 1) * many + p, i]);
        assert forall|j: int| 0 <= j < rest.len() implies (#[trigger] rest[j]).ty.shape[0]
            == many by {
            assert(rest[j] == parts[j + 1]);
        }
        assert(rest[k - 1] == parts[k]);
        lemma_in_part(rest, many, (c, k - 1, p, i));
    }
}

/// **Parts that are laid one behind the other are joined so.**
pub(crate) proof fn lemma_parts_joined(parts: Seq<HloMeaning>, tys: Seq<Ty>, many: u64, to: Ty)
    requires
        tys.len() == parts.len(),
        forall|k: int|
            0 <= k < parts.len() ==> typed_as(#[trigger] parts[k], tys[k]) && tys[k].shape[0]
                == many,
    ensures
        are_joined(parts, means::concatenate(0, parts, to), many as int),
{
    let (out, rows) = (means::concatenate(0, parts, to), many as int);
    assert forall|w: RunStart, c: int, k: int, p: int, i: int|
        #![trigger joined_row(out, rows, (w, c), (k, p), i)]
        w.exact && 0 <= k < parts.len() && 0 <= p < many implies joined_row(
        out,
        many as int,
        (w, c),
        (k, p),
        i,
    ) == at2(parts[k](w), c, p, i) by {
        let of = means::all_in(parts, w);
        assert forall|j: int| 0 <= j < of.len() implies (#[trigger] of[j]).ty.shape[0] == many by {
            assert(typed_as(parts[j], tys[j]));
            reveal(typed_as);
        }
        lemma_in_part(of, many, (c, k, p, i));
    }
    reveal(are_joined);
}

/// Parts of `many` rows each have so many together.
pub(crate) proof fn lemma_rows_together(tys: Seq<Ty>, many: u64)
    requires
        forall|k: int| 0 <= k < tys.len() ==> (#[trigger] tys[k]).shape[0] == many,
    ensures
        together(tys, 0) == tys.len() * many,
    decreases tys.len(),
{
    if tys.len() == 0 {
        lemma_mul_basics(many as int);
    } else {
        let before = tys.drop_last();
        assert forall|k: int| 0 <= k < before.len() implies (#[trigger] before[k]).shape[0]
            == many by {
            assert(before[k] == tys[k]);
        }
        lemma_rows_together(before, many);
        assert(tys.last() == tys[tys.len() - 1]);
        lemma_mul_is_distributive_add_other_way(many as int, before.len() as int, 1);
        lemma_mul_basics(many as int);
    }
}

/// **Where each group has its answers, all places have theirs in the joined results.**
pub(crate) proof fn lemma_groups_joined(
    a: StepAsks,
    l: RowsLaid,
    (parts, out): (Seq<HloMeaning>, HloMeaning),
)
    requires
        parts.len() == l.groups && are_joined(parts, out, l.many),
        forall|k: int| 0 <= k < parts.len() ==> group_answers(a, l, k, #[trigger] parts[k]),
    ensures
        places_answer(a, l, out),
{
    assert forall|at: (RunStart, int), live: int, m: int, p: int, r: int, i: int|
        #![trigger of_one_request(l, a.call(at), at, live), a.call(at).is_row_of(l.row_at(at, (m, p)), r), place_number(l, out, at, (m, p), i)]
        at.0.exact && a.lists_right(at, live) && of_one_request(l, a.call(at), at, live) && 0 <= m
            < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && a.call(at).is_row_of(
            l.row_at(at, (m, p)),
            r,
        ) && a.known(at, (l.row_at(at, (m, p)), r)) && 0 <= i < a.count() implies place_number(
        l,
        out,
        at,
        (m, p),
        i,
    ) == HloNum::Real(a.owed(at, (l.row_at(at, (m, p)), r), i)) by {
        assert(group_answers(a, l, m, parts[m]));
        assert(joined_row(out, l.many, at, (m, p), i) == at2(parts[m](at.0), at.1, p, i)) by {
            reveal(are_joined);
        }
        assert(place_number(l, out, at, (m, p), i) == joined_row(out, l.many, at, (m, p), i));
        reveal(group_answers);
    }
    reveal(places_answer);
}

} // verus!
