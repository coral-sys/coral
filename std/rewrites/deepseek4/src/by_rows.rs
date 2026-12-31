//! **An operator of this model whose numbers are those of its rows works row by row**
//! (`lemma_shaped`). This is what [`RowOp`](coral_rewrite_dense::partition::by_rows::RowOp) asks of
//! each operator that is split so. Beside its sizes, each operator shows one thing: number `i` of
//! its result is number `i % out` of row `i / out`.
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::by_rows::RowWork;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::{one_tensor_each, Meaning, ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, single};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// The operator `M` with the words `rows` and `more` takes inputs of the lengths of `form`, one
/// tensor each, and gives a result of `rows` rows.
pub(crate) open spec fn sized_by<M: Meaning>(
    rows: nat,
    more: Seq<u64>,
    form: RowWork,
    ins: Seq<Seq<Tensor>>,
) -> bool {
    let w = seq![rows] + attr_words(more);
    &&& M::takes(w).len() == form.reads.len()
    &&& forall|i: int|
        0 <= i < form.reads.len() ==> #[trigger] M::takes(w)[i] == form.reads[i].len(rows)
    &&& M::counts(w, ins) == one_tensor_each(ins)
    &&& M::gives(w) == rows * form.out
}

/// Number `i` of the result of `M` is the number that `form` gives there: number `i % out` of row
/// `i / out`.
pub(crate) open spec fn number_of_row<M: Meaning>(
    rows: nat,
    more: Seq<u64>,
    form: RowWork,
    ins: Seq<Seq<Tensor>>,
    i: int,
) -> bool {
    M::at(seq![rows] + attr_words(more), ins, i) == (form.value)(
        form.at(ins, (i / form.out as int) as nat),
    )[i % form.out as int]
}

/// **Such an operator's value is `form`'s**, for any number of rows.
pub(crate) proof fn lemma_shaped<M: Meaning>(
    rows: nat,
    more: Seq<u64>,
    form: RowWork,
    ins: Seq<Seq<Tensor>>,
)
    requires
        sized_by::<M>(rows, more, form, ins),
        form.fits(rows, ins) ==> forall|i: int|
            0 <= i < rows * form.out ==> #[trigger] number_of_row::<M>(rows, more, form, ins, i),
    ensures
        ShapedOp::<M>::exact(seq![rows] + attr_words(more), ins) == form.exact(rows, ins),
{
    let w = seq![rows] + attr_words(more);
    reveal(RowWork::fits);
    reveal(single);
    reveal(one_tensor_each);
    if form.fits(rows, ins) {
        reveal(by_row);
        assert forall|i: int, m: int| 0 <= i < ins.len() && 0 <= m < ins[i].len() implies (
        #[trigger] ins[i][m]).len() == M::takes(w)[i] by {
            assert(m == 0 && ins[i][0].len() == form.reads[i].len(rows));
        }
        let (a, b) = (Seq::new(M::gives(w), |i: int| M::at(w, ins, i)), form.result(rows, ins));
        assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
            assert(number_of_row::<M>(rows, more, form, ins, i));
        }
        assert(a =~= b);
    } else if ShapedOp::<M>::exact(w, ins) is Some {
        assert forall|i: int| 0 <= i < form.reads.len() implies (#[trigger] ins[i])[0].len()
            == form.reads[i].len(rows) by {
            assert(ins[i].len() == 1 && ins[i][0].len() == M::takes(w)[i]);
        }
    }
}

} // verus!
