//! **The split law of DeepSeek-V4's operators.** A matrix product, a slice, a join and a rotation
//! are checked as the dense law checks them and proved by its lemmas. The product
//! that gives a raw row, the weight of a step's place in its block and their sum are split by the
//! halves of the row, by the lemmas of the law by sections. The
//! model's own operators are checked by what each says of the rows of its result, and each is
//! proved in its own file.
use crate::cut::{check_shared, Shared};
#[cfg(verus_keep_ghost)]
use crate::cut::lemma_shared_split;
use crate::entry::check_entry;
#[cfg(verus_keep_ghost)]
use crate::entry::lemma_entry_split;
use crate::quant_mx::check_rounding;
#[cfg(verus_keep_ghost)]
use crate::quant_mx::lemma_rounding_split;
use crate::refusal::V4Refusal;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::by_rows::lemma_rows_split;
use coral_rewrite_dense::partition::by_rows::{Dense, RowOp};
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::channels::lemma_channels_split;
use coral_rewrite_dense::partition::channels::{check_channels, ChannelOp};
use coral_rewrite_dense::partition::columns::by_columns;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::columns::lemma_columns_split;
use coral_rewrite_dense::partition::law::{
    check_columns, check_heads, check_products, check_rows, PartitionRefusal,
};
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::products::lemma_products_split;
use coral_rewrite_dense::partition::rotate::check_rotate;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::rotate::lemma_rotate_split;
use coral_rewrite_dense::partition::section_product::check_section_product;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::section_product::lemma_section_product_split;
use coral_rewrite_dense::partition::small_ops::*;
use coral_rewrite_dense::partition::runs::*;
use coral_op_shaped::rms_scale::RmsScale;
use coral_op_sparse_attention::attend::{AttendBlocks, GroupedMatmul, UnrotatePairs};
use coral_op_shaped::cut_gated_silu::CutGatedSilu;
use coral_op_shaped::shaped::ShapedOp;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::rotate::RotatePairs;
use coral_op_dense::sections::{SectionConcat, SectionSlice};
use coral_op_sparse_attention::entry::{BlockEntry, LookupInBlock};
use coral_op_quant::mx::QuantMx;
use coral_graph_ir::data::{AxisData, LawUseData, NodeData, PartUseData, RegisteredSpec};
use coral_graph_ir::plugin::law::LawSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::{At, Holds, PlaceIn};
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// The marker ([`RowOp`]) of what this crate says of operators that belong to another crate.
pub struct V4;

/// The split law over an op list. `H` stands for the list and finds the operators by their types
/// ([`Holds`]): a list without one of them does not compile. `B` is a second attention operator
/// that the list holds and that is split by heads too: `coral/attend-block` in a list that has a
/// drafter's operators. A list without a second one names the first again. `S` says where the list
/// holds `B`, if `H` does not.
pub struct PartitionDeepSeek4<H, B = ShapedOp<AttendBlocks>, S = H>(PhantomData<(H, B, S)>);

/// A refusal that the dense law gives too, as one of this law.
fn partition_refusal(e: PartitionRefusal) -> (r: V4Refusal) {
    V4Refusal::Partition(e)
}

/// Word `at` of every part's operator is `value`.
fn parts_have(x: &SplitAxis, u: &PartUseData, at: usize, value: u64) -> bool {
    let mut k: usize = 0;
    while k < u.ops.len()
        invariant
            k <= u.ops@.len(),
        decreases u.ops@.len() - k,
    {
        if word_of(x.ops, u.ops[k], at) != value {
            return false;
        }
        k += 1;
    }
    true
}

impl<H, B: Shared, S: Holds<B>> PartitionDeepSeek4<H, B, S> where
    H: Holds<Matmul> + Holds<Add> + Holds<Slice> + Holds<Concat> + Holds<RotatePairs> + Holds<
        QuantMx,
    > + Holds<ShapedOp<RmsScale>> + Holds<ShapedOp<UnrotatePairs>> + Holds<
        ShapedOp<GroupedMatmul>,
    > + Holds<ShapedOp<CutGatedSilu>> + Holds<ShapedOp<AttendBlocks>> + Holds<
        ShapedOp<LookupInBlock>,
    > + Holds<SectionSlice> + Holds<SectionConcat> + Holds<ShapedOp<BlockEntry>>,
 {
    /// The split of a matrix product. Its parts have its number format, and so does the sum where
    /// the parts are added.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn product<O>(x: &SplitAxis, u: &PartUseData) -> (r: Result<(), V4Refusal>) where
        O: At<Matmul, PlaceIn<H, Matmul>> + At<Add, PlaceIn<H, Add>> + At<
            Slice,
            PlaceIn<H, Slice>,
        > + At<Concat, PlaceIn<H, Concat>>,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
            u.op < x.ops@.len() && x.ops@[u.op as int].id@ == Matmul::id(),
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if matches!(u.axis, AxisData::Expert) {
            return Err(partition_refusal(PartitionRefusal::UnknownSplit));
        }
        let (z, w) = match check_products::<Matmul>(x, u) {
            Ok(z) => z,
            Err(e) => return Err(partition_refusal(e)),
        };
        let format = word_of(x.ops, u.op, 3);
        if !parts_have(x, u, 3, format) {
            return Err(partition_refusal(PartitionRefusal::Format));
        }
        if matches!(u.axis, AxisData::Reduction) && word_of(x.ops, u.combine, 2) != format {
            return Err(partition_refusal(PartitionRefusal::Format));
        }
        proof {
            if ids_distinct::<O>() {
                lemma_products_split::<
                    O,
                    Matmul,
                    PlaceIn<H, Matmul>,
                    PlaceIn<H, Slice>,
                    PlaceIn<H, Concat>,
                    PlaceIn<H, Add>,
                >(*x, *u, z.rest@, z.out as nat, z.inner as nat, w as nat);
            }
        }
        Ok(())
    }

    /// The split of a product whose result is a raw row: a part has a run of each half of it. The
    /// join by sections says that the product is split so.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn product_by_sections<O>(x: &SplitAxis, u: &PartUseData) -> (r: Result<(), V4Refusal>) where
        O: At<Matmul, PlaceIn<H, Matmul>> + At<SectionSlice, PlaceIn<H, SectionSlice>> + At<
            SectionConcat,
            PlaceIn<H, SectionConcat>,
        >,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Output) {
            return Err(partition_refusal(PartitionRefusal::UnknownSplit));
        }
        match check_section_product(x, u) {
            Ok(s) => {
                proof {
                    if ids_distinct::<O>() {
                        lemma_section_product_split::<
                            O,
                            PlaceIn<H, Matmul>,
                            PlaceIn<H, SectionSlice>,
                            PlaceIn<H, SectionConcat>,
                        >(*x, *u, s.sizes, s.format as nat, attr_words(s.ws@));
                    }
                }
                Ok(())
            },
            Err(e) => Err(V4Refusal::Sections(e)),
        }
    }

    /// The split by rows of an operator that makes its result row by row. `W` is the marker of the
    /// crate that says so of it.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn by_rows<O, F: RowOp<W>, W>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
        (),
        V4Refusal,
    >) where
        H: Holds<F>,
        O: At<F, PlaceIn<H, F>> + At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>>,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
            u.op < x.ops@.len() && x.ops@[u.op as int].id@ == F::id(),
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Output) {
            return Err(partition_refusal(PartitionRefusal::UnknownSplit));
        }
        match check_rows::<F, F, W>(x, u) {
            Ok((places, n, more)) => {
                proof {
                    if ids_distinct::<O>() {
                        lemma_rows_split::<
                            O,
                            F,
                            F,
                            W,
                            PlaceIn<H, F>,
                            PlaceIn<H, F>,
                            PlaceIn<H, Slice>,
                            PlaceIn<H, Concat>,
                        >(*x, *u, more@, places as nat, n as nat);
                    }
                }
                Ok(())
            },
            Err(e) => Err(partition_refusal(e)),
        }
    }

    /// The split of a slice by its columns: each part has a run of the same block of every row.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn columns<O>(x: &SplitAxis, u: &PartUseData) -> (r: Result<(), V4Refusal>) where
        O: At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>>,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
            u.op < x.ops@.len() && x.ops@[u.op as int].id@ == Slice::id(),
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Output) {
            return Err(partition_refusal(PartitionRefusal::UnknownSplit));
        }
        match check_columns(x, u) {
            Ok((b, w)) => {
                proof {
                    if ids_distinct::<O>() {
                        lemma_columns_split::<O, PlaceIn<H, Slice>, PlaceIn<H, Concat>>(
                            *x,
                            *u,
                            b,
                            w as nat,
                        );
                    }
                }
                Ok(())
            },
            Err(e) => Err(partition_refusal(e)),
        }
    }

    /// The split of a rotation by heads: every GPU rotates its heads by the same angles.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn turned<O>(x: &SplitAxis, u: &PartUseData) -> (r: Result<(), V4Refusal>) where
        O: At<RotatePairs, PlaceIn<H, RotatePairs>> + At<Slice, PlaceIn<H, Slice>> + At<
            Concat,
            PlaceIn<H, Concat>,
        >,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        let t = (word_of(x.ops, u.op, 0), word_of(x.ops, u.op, 1), word_of(x.ops, u.op, 2));
        if !matches!(u.axis, AxisData::Output) || !check_rotate::<RotatePairs>(
            x,
            u.op,
            t.0,
            t.1,
            t.2,
        ) {
            return Err(partition_refusal(PartitionRefusal::UnknownSplit));
        }
        // `check_heads` leaves the number format open, since a rotation's exact value does not
        // depend on it.

        if !parts_have(x, u, 3, word_of(x.ops, u.op, 3)) {
            return Err(partition_refusal(PartitionRefusal::PartOp));
        }
        match check_heads::<RotatePairs>(x, u, t) {
            Ok(n) => {
                proof {
                    if ids_distinct::<O>() {
                        lemma_rotate_split::<
                            O,
                            RotatePairs,
                            PlaceIn<H, RotatePairs>,
                            PlaceIn<H, Slice>,
                            PlaceIn<H, Concat>,
                        >(*x, *u, (t.0 as nat, t.1 as nat, t.2 as nat), n as nat);
                    }
                }
                Ok(())
            },
            Err(e) => Err(partition_refusal(e)),
        }
    }

    /// The split of a rounding between groups that share a scale.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn rounded<O>(x: &SplitAxis, u: &PartUseData) -> (r: Result<(), V4Refusal>) where
        O: At<QuantMx, PlaceIn<H, QuantMx>> + At<Slice, PlaceIn<H, Slice>> + At<
            Concat,
            PlaceIn<H, Concat>,
        >,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
            u.op < x.ops@.len() && x.ops@[u.op as int].id@ == QuantMx::id(),
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Output) {
            return Err(partition_refusal(PartitionRefusal::UnknownSplit));
        }
        let (z, places, w) = check_rounding(x, u)?;
        proof {
            if ids_distinct::<O>() {
                lemma_rounding_split::<
                    O,
                    PlaceIn<H, QuantMx>,
                    PlaceIn<H, Slice>,
                    PlaceIn<H, Concat>,
                >(*x, *u, z, places as nat, w as nat);
            }
        }
        Ok(())
    }

    /// The split by rows of an operator that reads some of its inputs whole: attention by heads.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn shared<O, F: Shared, P>(x: &SplitAxis, u: &PartUseData) -> (r: Result<(), V4Refusal>) where
        O: At<F, P> + At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>>,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        match check_shared::<F>(x, u) {
            Ok((more, unit, w)) => {
                proof {
                    if ids_distinct::<O>() {
                        lemma_shared_split::<O, F, P, PlaceIn<H, Slice>, PlaceIn<H, Concat>>(
                            *x,
                            *u,
                            more@,
                            unit as nat,
                            w as nat,
                        );
                    }
                }
                Ok(())
            },
            Err(e) => Err(partition_refusal(e)),
        }
    }

    /// The split of an operator that works channel by channel, by the sections of its row: a part
    /// has a run of each half of a raw row. `M` is the marker of the crate that says so of it.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn by_channels<O, F: ChannelOp<M>, P, M>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
        (),
        V4Refusal,
    >) where
        O: At<F, P> + At<SectionSlice, PlaceIn<H, SectionSlice>> + At<
            SectionConcat,
            PlaceIn<H, SectionConcat>,
        >,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        if !matches!(u.axis, AxisData::Output) {
            return Err(partition_refusal(PartitionRefusal::UnknownSplit));
        }
        match check_channels::<F, M>(x, u) {
            Ok(z) => {
                proof {
                    if ids_distinct::<O>() {
                        lemma_channels_split::<
                            O,
                            F,
                            P,
                            PlaceIn<H, SectionSlice>,
                            PlaceIn<H, SectionConcat>,
                            M,
                        >(*x, *u, z.more@, attr_words(z.ws@));
                    }
                }
                Ok(())
            },
            Err(e) => Err(V4Refusal::Sections(e)),
        }
    }

    /// The split of an entry by its columns: a part has the same run of each half of every row.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn entry<O>(x: &SplitAxis, u: &PartUseData) -> (r: Result<(), V4Refusal>) where
        O: At<ShapedOp<BlockEntry>, PlaceIn<H, ShapedOp<BlockEntry>>> + At<
            SectionSlice,
            PlaceIn<H, SectionSlice>,
        > + At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>>,

        requires
            x.wf(),
            x.extent > 0,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        match check_entry(x, u) {
            Ok((z, w)) => {
                proof {
                    if ids_distinct::<O>() {
                        lemma_entry_split::<
                            O,
                            PlaceIn<H, ShapedOp<BlockEntry>>,
                            PlaceIn<H, SectionSlice>,
                            PlaceIn<H, Slice>,
                            PlaceIn<H, Concat>,
                        >(*x, *u, z, w as nat);
                    }
                }
                Ok(())
            },
            Err(e) => Err(partition_refusal(e)),
        }
    }

    /// The partition is a split of one of these operators, or the first reason it is not.
    pub fn check_partition_use<O>(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r:
        Result<(), V4Refusal>) where
        O: At<Matmul, PlaceIn<H, Matmul>> + At<Add, PlaceIn<H, Add>> + At<
            Slice,
            PlaceIn<H, Slice>,
        > + At<Concat, PlaceIn<H, Concat>> + At<RotatePairs, PlaceIn<H, RotatePairs>> + At<
            QuantMx,
            PlaceIn<H, QuantMx>,
        > + At<ShapedOp<RmsScale>, PlaceIn<H, ShapedOp<RmsScale>>> + At<
            ShapedOp<UnrotatePairs>,
            PlaceIn<H, ShapedOp<UnrotatePairs>>,
        > + At<ShapedOp<GroupedMatmul>, PlaceIn<H, ShapedOp<GroupedMatmul>>> + At<
            ShapedOp<CutGatedSilu>,
            PlaceIn<H, ShapedOp<CutGatedSilu>>,
        > + At<ShapedOp<AttendBlocks>, PlaceIn<H, ShapedOp<AttendBlocks>>> + At<
            ShapedOp<LookupInBlock>,
            PlaceIn<H, ShapedOp<LookupInBlock>>,
        > + At<SectionSlice, PlaceIn<H, SectionSlice>> + At<
            SectionConcat,
            PlaceIn<H, SectionConcat>,
        > + At<ShapedOp<BlockEntry>, PlaceIn<H, ShapedOp<BlockEntry>>> + At<B, PlaceIn<S, B>>,

        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
    {
        if !binds.is_empty() {
            return Err(partition_refusal(PartitionRefusal::LawWords));
        }
        if let Err(e) = check_runs(&u.parts, u.extent) {
            return Err(partition_refusal(PartitionRefusal::Parts(e)));
        }
        let x = SplitAxis { ops, parts: &u.parts, extent: u.extent };
        proof {
            lemma_run_at(u.parts@, u.extent as nat, u.parts@.len() - 1);
        }
        if check_op_family::<Matmul>(ops, u.op) {
            return if check_op_family::<SectionConcat>(ops, u.combine) {
                Self::product_by_sections::<O>(&x, u)
            } else {
                Self::product::<O>(&x, u)
            };
        }
        if check_op_family::<Slice>(ops, u.op) {
            return if by_columns(&x, u) {
                Self::columns::<O>(&x, u)
            } else {
                Self::by_rows::<O, Slice, Dense>(&x, u)
            };
        }
        if check_op_family::<Concat>(ops, u.op) {
            return Self::by_rows::<O, Concat, Dense>(&x, u);
        }
        if check_op_family::<RotatePairs>(ops, u.op) {
            return Self::turned::<O>(&x, u);
        }
        if check_op_family::<QuantMx>(ops, u.op) {
            return Self::rounded::<O>(&x, u);
        }
        if check_op_family::<ShapedOp<RmsScale>>(ops, u.op) {
            return Self::by_rows::<O, ShapedOp<RmsScale>, V4>(&x, u);
        }
        if check_op_family::<ShapedOp<UnrotatePairs>>(ops, u.op) {
            return Self::by_rows::<O, ShapedOp<UnrotatePairs>, V4>(&x, u);
        }
        if check_op_family::<ShapedOp<GroupedMatmul>>(ops, u.op) {
            return Self::by_rows::<O, ShapedOp<GroupedMatmul>, V4>(&x, u);
        }
        if check_op_family::<ShapedOp<CutGatedSilu>>(ops, u.op) {
            return Self::by_rows::<O, ShapedOp<CutGatedSilu>, V4>(&x, u);
        }
        if check_op_family::<ShapedOp<AttendBlocks>>(ops, u.op) {
            return Self::shared::<O, ShapedOp<AttendBlocks>, PlaceIn<H, ShapedOp<AttendBlocks>>>(
                &x,
                u,
            );
        }
        if check_op_family::<Add>(ops, u.op) {
            return Self::by_channels::<O, Add, PlaceIn<H, Add>, Dense>(&x, u);
        }
        if check_op_family::<ShapedOp<LookupInBlock>>(ops, u.op) {
            return Self::by_channels::<
                O,
                ShapedOp<LookupInBlock>,
                PlaceIn<H, ShapedOp<LookupInBlock>>,
                V4,
            >(&x, u);
        }
        if check_op_family::<ShapedOp<BlockEntry>>(ops, u.op) {
            return Self::entry::<O>(&x, u);
        }
        if check_op_family::<B>(ops, u.op) {
            return Self::shared::<O, B, PlaceIn<S, B>>(&x, u);
        }
        Err(partition_refusal(PartitionRefusal::UnknownSplit))
    }
}

impl<H, B, S> Named for PartitionDeepSeek4<H, B, S> {
    open spec fn id() -> Seq<char> {
        "coral/partition-deepseek4"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/partition-deepseek4"
    }
}

impl<O, H, B: Shared, S: Holds<B>> LawSpec<O> for PartitionDeepSeek4<H, B, S> where
    H: Holds<Matmul> + Holds<Add> + Holds<Slice> + Holds<Concat> + Holds<RotatePairs> + Holds<
        QuantMx,
    > + Holds<ShapedOp<RmsScale>> + Holds<ShapedOp<UnrotatePairs>> + Holds<
        ShapedOp<GroupedMatmul>,
    > + Holds<ShapedOp<CutGatedSilu>> + Holds<ShapedOp<AttendBlocks>> + Holds<
        ShapedOp<LookupInBlock>,
    > + Holds<SectionSlice> + Holds<SectionConcat> + Holds<ShapedOp<BlockEntry>>,
    O: At<Matmul, PlaceIn<H, Matmul>> + At<Add, PlaceIn<H, Add>> + At<
        Slice,
        PlaceIn<H, Slice>,
    > + At<Concat, PlaceIn<H, Concat>> + At<RotatePairs, PlaceIn<H, RotatePairs>> + At<
        QuantMx,
        PlaceIn<H, QuantMx>,
    > + At<ShapedOp<RmsScale>, PlaceIn<H, ShapedOp<RmsScale>>> + At<
        ShapedOp<UnrotatePairs>,
        PlaceIn<H, ShapedOp<UnrotatePairs>>,
    > + At<ShapedOp<GroupedMatmul>, PlaceIn<H, ShapedOp<GroupedMatmul>>> + At<
        ShapedOp<CutGatedSilu>,
        PlaceIn<H, ShapedOp<CutGatedSilu>>,
    > + At<ShapedOp<AttendBlocks>, PlaceIn<H, ShapedOp<AttendBlocks>>> + At<
        ShapedOp<LookupInBlock>,
        PlaceIn<H, ShapedOp<LookupInBlock>>,
    > + At<SectionSlice, PlaceIn<H, SectionSlice>> + At<
        SectionConcat,
        PlaceIn<H, SectionConcat>,
    > + At<ShapedOp<BlockEntry>, PlaceIn<H, ShapedOp<BlockEntry>>> + At<B, PlaceIn<S, B>>,
 {
    fn check_part(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r: Result<
        (),
        &'static str,
    >) {
        match Self::check_partition_use::<O>(ops, binds, u) {
            Ok(()) => Ok(()),
            Err(e) => Err(e.cause()),
        }
    }

    fn check_rewrite(ops: &[RegisteredSpec], binds: &[u64], u: &LawUseData, node: &NodeData) -> (r:
        Result<(), &'static str>) {
        Err("partition-deepseek4: this law only splits")
    }
}

} // verus!
