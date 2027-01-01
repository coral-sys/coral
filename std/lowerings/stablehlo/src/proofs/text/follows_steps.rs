//! **An ordinary step goes along** (`lemma_ordinary_follows`): one lemma over all operations
//! that ask nothing but their operands, each by its own in [`super::follows_values`]. Its line
//! reads as many values as its operation names, of the element types that a text can have
//! (`keeps_elements`).
#[cfg(verus_keep_ghost)]
use super::follows::*;
#[cfg(verus_keep_ghost)]
use super::follows_runs::{lemma_put_rows_all_differ_follows, lemma_put_rows_follows};
#[cfg(verus_keep_ghost)]
use super::follows_values::*;
#[cfg(verus_keep_ghost)]
use crate::builder::lemma_result_typed;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Operation, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{lines::*, lines_say::*, num::*, ops::*, result, text::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::unknown_filled::*;
use vstd::prelude::*;

verus! {

/// Each operand goes along.
pub(crate) open spec fn all_follow(has: Seq<HloValue>, said_so: Seq<HloValue>) -> bool {
    has.len() == said_so.len() && forall|j: int|
        #![trigger has[j]]
        #![trigger said_so[j]]
        0 <= j < said_so.len() ==> follows(has[j], said_so[j])
}

/// The operation is one that asks nothing but its operands, and it has as many as it names.
pub(crate) open spec fn is_ordinary(op: Operation, n: nat) -> bool {
    match op {
        Operation::Clamp { .. }
        | Operation::IsNone
        | Operation::Luck
        | Operation::RankKey { .. }
        | Operation::Front { .. }
        | Operation::PutRows
        | Operation::PutRowsAllDiffer
        | Operation::SortDescending
        | Operation::Call { .. } => false,
        Operation::Constant(_)
        | Operation::Iota { .. }
        | Operation::ChipIndex
        | Operation::Concatenate { .. } => true,
        Operation::DotGeneral { .. }
        | Operation::TakeRows
        | Operation::TakeAlong
        | Operation::Binary(_)
        | Operation::Compare(_) => n == 2,
        Operation::Select => n == 3,
        _ => n == 1,
    }
}

/// The operations that read nothing.
proof fn lemma_makers_follows(
    (w, v): (RunStart, RunStart),
    calls: Seq<PinnedCall>,
    (a, b): (Operation, Operation),
    (has, said_so): (Seq<HloValue>, Seq<HloValue>),
    (at, to_be): ((int, int), (int, int)),
    to: Ty,
)
    requires
        but_for_own(w, v) && a == b,
        a is Constant || a is Iota || a is ChipIndex,
    ensures
        follows(result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to)),
{
    let (x, y) = (result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to));
    lemma_result_typed(w, b, calls, has, at, to);
    lemma_result_typed(v, a, calls, said_so, to_be, to);
    assert forall|c: int, i: HloIndex| follows_at(#[trigger] (x.at)(c, i), (y.at)(c, i)) by {
        reveal(result);
        reveal(number);
        reveal(converted);
    }
    reveal(follows);
}

/// Those that go from element to element.
proof fn lemma_elements_follows(
    (w, v): (RunStart, RunStart),
    calls: Seq<PinnedCall>,
    (a, b): (Operation, Operation),
    (has, said_so): (Seq<HloValue>, Seq<HloValue>),
    (at, to_be): ((int, int), (int, int)),
    to: Ty,
)
    requires
        but_for_own(w, v) && a == b && is_ordinary(b, said_so.len()),
        all_follow(has, said_so),
        keeps_elements(b, said_so.map_values(|x: HloValue| x.ty), seq![to]),
        a is Convert || a is BitcastConvert || a is Unary || a is Binary || a is Compare
            || a is Select,
    ensures
        follows(result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to)),
{
    reveal(keeps_elements);
    let ts = said_so.map_values(|x: HloValue| x.ty);
    reveal(result);
    assert(follows(has[0], said_so[0]));
    assert(ts[0] == said_so[0].ty && seq![to][0] == to);
    match a {
        Operation::Convert => lemma_convert_follows((w, v), has[0], said_so[0], to),
        Operation::BitcastConvert => lemma_bits_follows((w, v), has[0], said_so[0], to),
        Operation::Unary(op) => lemma_unary_follows((w, v), op, has[0], said_so[0], to),
        Operation::Binary(op) => {
            assert(follows(has[1], said_so[1]));
            lemma_binary_follows((w, v), op, (has[0], has[1]), (said_so[0], said_so[1]), to);
        },
        Operation::Compare(order) => {
            assert(follows(has[1], said_so[1]));
            lemma_compare_follows((w, v), order, (has[0], has[1]), (said_so[0], said_so[1]), to);
        },
        _ => {
            assert(follows(has[1], said_so[1]) && follows(has[2], said_so[2]));
            assert(ts[1] == said_so[1].ty && ts[2] == said_so[2].ty);
            lemma_select_follows(
                (w, v),
                (has[0], has[1], has[2]),
                (said_so[0], said_so[1], said_so[2]),
                to,
            );
        },
    }
}

/// Those that move elements on their own chip.
proof fn lemma_movers_follows(
    (w, v): (RunStart, RunStart),
    calls: Seq<PinnedCall>,
    (a, b): (Operation, Operation),
    (has, said_so): (Seq<HloValue>, Seq<HloValue>),
    (at, to_be): ((int, int), (int, int)),
    to: Ty,
)
    requires
        but_for_own(w, v) && same_form(a, b),
        all_follow(has, said_so) && said_so.len() == 1,
        said_so[0].ty.element == to.element,
        b is Reshape || b is Barrier || b is Transpose || b is BroadcastInDim || b is Slice,
    ensures
        follows(result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to)),
{
    reveal(same_form);
    let (x, y) = (has[0], said_so[0]);
    let both = (result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to));
    assert(follows(x, y));
    assert(x.ty == y.ty) by {
        reveal(follows);
    }
    reveal(result);
    match b {
        Operation::Reshape => {
            let from = |c: int, i: HloIndex| (c, unflat(y.ty.shape, flat(to.shape, i)));
            lemma_moved_follows((x, y), both, w.exact, from);
        },
        Operation::Barrier => {
            lemma_moved_follows((x, y), both, w.exact, |c: int, i: HloIndex| (c, i));
        },
        Operation::Transpose { perm } => {
            let p = perm@;
            let from = |c: int, i: HloIndex|
                (c, Seq::new(i.len(), |d: int| i[p.index_of(d as usize)]));
            lemma_moved_follows((x, y), both, w.exact, from);
        },
        Operation::BroadcastInDim { dims } => {
            let q = dims@;
            let from = |c: int, i: HloIndex| (c, Seq::new(q.len(), |d: int| i[q[d] as int]));
            lemma_moved_follows((x, y), both, w.exact, from);
        },
        Operation::Slice { from: first, to: _ } => {
            let f = first@;
            let from = |c: int, i: HloIndex| (c, Seq::new(i.len(), |d: int| i[d] + f[d]));
            lemma_moved_follows((x, y), both, w.exact, from);
        },
        _ => {},
    }
}

/// Those that move elements between chips.
proof fn lemma_across_follows(
    (w, v): (RunStart, RunStart),
    calls: Seq<PinnedCall>,
    (a, b): (Operation, Operation),
    (has, said_so): (Seq<HloValue>, Seq<HloValue>),
    (at, to_be): ((int, int), (int, int)),
    to: Ty,
)
    requires
        but_for_own(w, v) && a == b,
        all_follow(has, said_so) && said_so.len() == 1,
        said_so[0].ty.element == to.element,
        b is AllGather || b is AllToAll || b is AllReduce,
    ensures
        follows(result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to)),
{
    let (x, y, n) = (has[0], said_so[0], w.chips as int);
    let both = (result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to));
    assert(follows(x, y));
    assert(x.ty == y.ty) by {
        reveal(follows);
    }
    reveal(result);
    match b {
        Operation::AllReduce { parts } => lemma_all_reduce_follows((w, v), parts as int, x, y, to),
        Operation::AllGather(cut) => {
            let (axis, parts) = (cut.axis as int, cut.parts as int);
            let own = y.ty.shape[axis] as int;
            let from = |c: int, i: HloIndex|
                (holder(n, parts, c, i[axis] / own), i.update(axis, i[axis] % own));
            reveal(all_gather);
            lemma_moved_follows((x, y), both, w.exact, from);
        },
        Operation::AllToAll { from: cut, to: along } => {
            let (axis, parts, l) = (cut.axis as int, cut.parts as int, along as int);
            let (own, p) = (to.shape[l] as int, y.ty.shape[axis] as int);
            let from = |c: int, i: HloIndex|
                (
                    holder(n, parts, c, i[axis] / p),
                    i.update(axis, i[axis] % p).update(l, i[l] + c / (n / parts) * own),
                );
            reveal(all_to_all);
            lemma_moved_follows((x, y), both, w.exact, from);
        },
        _ => {},
    }
}

/// Those that take entries, lay parts together, or fold many to one.
proof fn lemma_gatherers_follows(
    (w, v): (RunStart, RunStart),
    calls: Seq<PinnedCall>,
    (a, b): (Operation, Operation),
    (has, said_so): (Seq<HloValue>, Seq<HloValue>),
    (at, to_be): ((int, int), (int, int)),
    to: Ty,
)
    requires
        but_for_own(w, v) && same_form(a, b) && is_ordinary(b, said_so.len()),
        all_follow(has, said_so),
        keeps_elements(b, said_so.map_values(|x: HloValue| x.ty), seq![to]),
        b is TakeRows || b is TakeAlong || b is Concatenate || b is DotGeneral || b is Reduce,
    ensures
        follows(result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to)),
{
    reveal(same_form);
    reveal(keeps_elements);
    let ts = said_so.map_values(|x: HloValue| x.ty);
    reveal(result);
    assert(seq![to][0] == to);
    if b is Concatenate {
        assert forall|j: int| 0 <= j < said_so.len() implies (#[trigger] said_so[j]).ty.element
            == to.element by {
            assert(ts[j] == said_so[j].ty);
        }
    } else {
        assert(follows(has[0], said_so[0]));
        assert(ts[0] == said_so[0].ty);
    }
    if b is TakeRows || b is TakeAlong || b is DotGeneral {
        assert(follows(has[1], said_so[1]));
    }
    match (a, b) {
        (Operation::Concatenate { .. }, Operation::Concatenate { dim }) => {
            lemma_concatenate_follows((w, v), dim as int, has, said_so, to);
        },
        (Operation::TakeRows, Operation::TakeRows) => {
            lemma_take_rows_follows((w, v), (has[0], has[1]), (said_so[0], said_so[1]), to);
        },
        (Operation::TakeAlong, Operation::TakeAlong) => {
            lemma_take_along_follows((w, v), (has[0], has[1]), (said_so[0], said_so[1]), to);
        },
        (Operation::DotGeneral { .. }, Operation::DotGeneral { batch, contract }) => {
            lemma_dot_follows(
                (w, v),
                (batch.first@, batch.second@),
                (contract.first@, contract.second@),
                (has[0], has[1]),
                (said_so[0], said_so[1]),
                to,
            );
        },
        (Operation::Reduce { .. }, Operation::Reduce { fold, dims }) => {
            lemma_reduce_follows((w, v), (fold, dims@), has[0], said_so[0], to);
        },
        _ => {},
    }
}

/// Rows that are put at their places, with the promise that these all differ or without.
pub(crate) proof fn lemma_store_follows(
    (w, v): (RunStart, RunStart),
    calls: Seq<PinnedCall>,
    (a, b): (Operation, Operation),
    (has, said_so): (Seq<HloValue>, Seq<HloValue>),
    (at, to_be): ((int, int), (int, int)),
    to: Ty,
)
    requires
        but_for_own(w, v) && same_form(a, b) && (b is PutRows || b is PutRowsAllDiffer),
        all_follow(has, said_so) && said_so.len() == 3,
        ({
            let ts = said_so.map_values(|x: HloValue| x.ty);
            ts[0].element == to.element && ts[2].element == to.element
        }),
    ensures
        follows(result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to)),
{
    reveal(same_form);
    reveal(result);
    let (xs, ys) = ((has[0], has[1], has[2]), (said_so[0], said_so[1], said_so[2]));
    assert(follows(xs.0, ys.0) && follows(xs.1, ys.1) && follows(xs.2, ys.2));
    if b is PutRows {
        lemma_put_rows_follows((w, v), xs, ys, to);
    } else {
        lemma_put_rows_all_differ_follows((w, v), xs, ys, to);
    }
}

/// **An ordinary step goes along.**
pub(crate) proof fn lemma_ordinary_follows(
    (w, v): (RunStart, RunStart),
    calls: Seq<PinnedCall>,
    (a, b): (Operation, Operation),
    (has, said_so): (Seq<HloValue>, Seq<HloValue>),
    (at, to_be): ((int, int), (int, int)),
    to: Ty,
)
    requires
        but_for_own(w, v) && same_form(a, b) && is_ordinary(b, said_so.len()),
        all_follow(has, said_so),
        keeps_elements(b, said_so.map_values(|x: HloValue| x.ty), seq![to]),
    ensures
        follows(result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to)),
{
    reveal(same_form);
    reveal(keeps_elements);
    let (vs, ops, xs, ats) = ((w, v), (a, b), (has, said_so), (at, to_be));
    let ts = said_so.map_values(|x: HloValue| x.ty);
    assert(said_so.len() > 0 ==> ts[0] == said_so[0].ty);
    match b {
        Operation::Constant(_) | Operation::Iota { .. } | Operation::ChipIndex => {
            lemma_makers_follows(vs, calls, ops, xs, ats, to);
        },
        Operation::Convert
        | Operation::BitcastConvert
        | Operation::Unary(_)
        | Operation::Binary(_)
        | Operation::Compare(_)
        | Operation::Select => {
            lemma_elements_follows(vs, calls, ops, xs, ats, to);
        },
        Operation::Reshape
        | Operation::Barrier
        | Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. } => {
            lemma_movers_follows(vs, calls, ops, xs, ats, to);
        },
        Operation::AllGather(_) | Operation::AllToAll { .. } | Operation::AllReduce { .. } => {
            lemma_across_follows(vs, calls, ops, xs, ats, to);
        },
        _ => {
            lemma_gatherers_follows(vs, calls, ops, xs, ats, to);
        },
    }
}

/// **A call goes along, whatever its kernel gives**: the line's operands fill the module's, and the
/// module's run takes of the kernel only what it gives for all that fill them (`known_of`).
pub(crate) proof fn lemma_call_follows(
    (w, v): (RunStart, RunStart),
    calls: Seq<PinnedCall>,
    (a, b): (Operation, Operation),
    (has, said_so): (Seq<HloValue>, Seq<HloValue>),
    (at, to_be): ((int, int), (int, int)),
    to: Ty,
)
    requires
        but_for_own(w, v) && v.kernels == known_of(w.kernels),
        a == b && b is Call && at.1 == to_be.1 && all_follow(has, said_so),
    ensures
        follows(result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to)),
{
    let (x, y) = (result(w, b, calls, has, at, to), result(v, a, calls, said_so, to_be, to));
    lemma_result_typed(w, b, calls, has, at, to);
    lemma_result_typed(v, a, calls, said_so, to_be, to);
    lemma_operands_fill(has, said_so);
    let k = calls[b->call as int].kernel();
    assert forall|c: int, i: HloIndex| follows_at(#[trigger] (x.at)(c, i), (y.at)(c, i)) by {
        lemma_kernel_goes_along(w.kernels, k, (has, said_so), at.1, (c, i));
        reveal(result);
    }
    reveal(follows);
}

/// Operands that go along fill what the module says of them, and that is integers alone.
proof fn lemma_operands_fill(has: Seq<HloValue>, said_so: Seq<HloValue>)
    requires
        all_follow(has, said_so),
    ensures
        fills(has, said_so) && only_integers(said_so),
{
    assert forall|j: int| 0 <= j < said_so.len() implies (#[trigger] has[j]).ty
        == said_so[j].ty by {
        lemma_one_type(has[j], said_so[j]);
    }
    assert forall|j: int, c: int, i: HloIndex|
        0 <= j < said_so.len() && !((said_so[j].at)(c, i) is Unknown) implies #[trigger] (
    has[j].at)(c, i) == (said_so[j].at)(c, i) by {
        lemma_at(has[j], said_so[j], c, i);
    }
    assert(only_integers(said_so)) by {
        reveal(only_integers);
        assert forall|j: int, c: int, i: HloIndex| 0 <= j < said_so.len() implies ({
            let x = #[trigger] (said_so[j].at)(c, i);
            x is Int || x is Unknown
        }) by {
            assert(follows(has[j], said_so[j]));
            lemma_at(has[j], said_so[j], c, i);
        }
    }
    reveal(fills);
}

} // verus!
