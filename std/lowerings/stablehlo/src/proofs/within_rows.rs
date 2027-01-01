//! **The value of a node that rounds a row, for every item** (`exact_within`): the operator's own
//! value where no number of the row is past all floats, and unknown elsewhere. The program has no
//! array of it, as of [`super::exact_rows`]; the one thing more is the limit. The lowering of such
//! a node says nothing of a row past it (`lowers_within`), and the contract asks nothing of one
//! either. So a row that is known here was within the limit, and what the program made of it is the
//! operator's value.
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    exact_rows::*,
    rounding::row::{lowers_within, row_fits},
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The operator's value of item `i`'s operands on chip `c`, if all are known, its row is within the
/// limit, and it has one.
pub(crate) open spec fn within_at<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    w: RunStart,
    c: int,
    i: int,
) -> Option<Tensor> {
    if row_fits(tensors_of(xs, w, c, i)) {
        exact_at::<A>(words, xs, w, c, i)
    } else {
        None
    }
}

/// **The operator's value of each row within the limit**, on each chip of the operands that this
/// chip has.
pub(crate) open spec fn exact_within<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    to: Ty,
) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: to,
            at: |c: int, i: HloIndex| number_of(within_at::<A>(words, xs, w, c, i[0]), i[1]),
        }
}

/// **It is the lowering of its node**, as far as one that rounds says anything.
pub(crate) proof fn lemma_within_lowers<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    rows: u64,
    length: nat,
)
    requires
        is_long::<A>(words, length),
        length <= u64::MAX,
    ensures
        lowers_within::<A>(
            words,
            rows as int,
            xs,
            exact_within::<A>(words, xs, rows_of(rows, length)),
        ),
{
    let out = exact_within::<A>(words, xs, rows_of(rows, length));
    reveal(lowers_within);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows && row_fits(
            tensors_of(xs, w, c, i),
        ) implies #[trigger] lowers_at::<A>(words, xs, out, w, c, i) by {
        reveal(lowers_at);
        reveal(is_long);
        lemma_known_row(out(w), c, i, within_at::<A>(words, xs, w, c, i), length);
    }
}

/// **What is known was made of what is known, and of a row within the limit**; it is the operator's
/// value of it.
pub(crate) proof fn lemma_within_of_known<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    rows: u64,
    length: nat,
    w: RunStart,
    c: int,
    i: int,
)
    requires
        is_long::<A>(words, length),
        0 < length <= u64::MAX,
        is_row(exact_within::<A>(words, xs, rows_of(rows, length))(w), c, i),
    ensures
        all_known(xs, w, c, i) && row_fits(tensors_of(xs, w, c, i)),
        A::exact(words, tensors_of(xs, w, c, i)) == Some(
            row_of(exact_within::<A>(words, xs, rows_of(rows, length))(w), c, i),
        ),
{
    let out = exact_within::<A>(words, xs, rows_of(rows, length));
    reveal(is_long);
    lemma_known_row(out(w), c, i, within_at::<A>(words, xs, w, c, i), length);
}

} // verus!
