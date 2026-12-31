//! **What FP8 weights add to a deployment's lists**: the operator that rounds activations, in front
//! of the other operators, and the law that splits it, in front of the other laws. The other
//! operators and laws are parameters, so none of them is listed again here. The number formats are
//! in `coral_format_tensor::lists`.
use crate::law::PartitionQuant;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_quant::fp8::QuantFp8;
use coral_graph_ir::{list, operators};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::IdList;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
use coral_graph_ir::plugin::op::{Holds, PlaceIn, There};
use core::marker::PhantomData;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

operators! {
    /// The operators that FP8 adds. They stand in front of the others, so each has the same
    /// position here and in [`WithFp8Quantizer`].
    pub type AddedOperators = [QuantFp8];
    /// The position of each in that list.
    pub struct AddedPositions;
}

/// The FP8 quantizer, then the operators `O`.
pub type WithFp8Quantizer<O> = list![QuantFp8, ..O];

/// The quantizer's split, then the laws `L`. `P` gives the positions of the operators before the
/// quantizer was added.
pub type WithFp8Partition<P, L> = list![PartitionQuant<PartitionPositions<P>>, ..L];

verus! {

/// The positions in [`WithFp8Quantizer`] of the operators whose positions `P` gives: each is one
/// further.
pub struct WithFp8Positions<P>(PhantomData<P>);

impl<A, P: Holds<A>> Holds<A> for WithFp8Positions<P> {
    type Place = There<PlaceIn<P, A>>;
}

/// The positions in [`WithFp8Quantizer`] of the three operators that the quantizer's law names. It
/// is a type of its own because Rust cannot rule out that `P` has the quantizer too, so
/// [`WithFp8Positions`] cannot implement [`Holds`] for it separately.
pub struct PartitionPositions<P>(PhantomData<P>);

impl<P> Holds<QuantFp8> for PartitionPositions<P> {
    type Place = PlaceIn<AddedPositions, QuantFp8>;
}

impl<P: Holds<Slice>> Holds<Slice> for PartitionPositions<P> {
    type Place = PlaceIn<WithFp8Positions<P>, Slice>;
}

impl<P: Holds<Concat>> Holds<Concat> for PartitionPositions<P> {
    type Place = PlaceIn<WithFp8Positions<P>, Concat>;
}

/// **Every operator of `O` is in [`WithFp8Quantizer`], one position further, with the same id and
/// the same meaning.** This is stated for any list `O`, because for a given long list the solver
/// would unfold every entry.
proof fn lemma_with_fp8_quantizer_keeps_operators<O: OpList>()
    ensures
        WithFp8Quantizer::<O>::len() == O::len() + 1,
        forall|i: int| i > 0 ==> #[trigger] WithFp8Quantizer::<O>::id_at(i) == O::id_at(i - 1),
        forall|i: int, w: Seq<nat>|
            i > 0 ==> #[trigger] WithFp8Quantizer::<O>::wf_at(i, w) == O::wf_at(i - 1, w),
        forall|i: int, w: Seq<nat>|
            i > 0 ==> #[trigger] WithFp8Quantizer::<O>::kind_at(i, w) == O::kind_at(i - 1, w),
        forall|i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>|
            i > 0 ==> #[trigger] WithFp8Quantizer::<O>::exact_at(i, w, ins) == O::exact_at(
                i - 1,
                w,
                ins,
            ),
        forall|i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor|
            i > 0 ==> #[trigger] WithFp8Quantizer::<O>::rel_at(i, w, ins, out) == O::rel_at(
                i - 1,
                w,
                ins,
                out,
            ),
{
}

/// Every law of `L` is in [`WithFp8Partition`], one position further, with the same id.
proof fn lemma_with_fp8_partition_keeps_ids<P, L: IdList>()
    ensures
        WithFp8Partition::<P, L>::len() == L::len() + 1,
        forall|i: int| i > 0 ==> #[trigger] WithFp8Partition::<P, L>::id_at(i) == L::id_at(i - 1),
{
}

} // verus!
