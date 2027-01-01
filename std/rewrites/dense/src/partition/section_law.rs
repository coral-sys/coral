//! The law for splits that cut a row by its sections. It accepts one partition of the graph's
//! partition table, or refuses it with a fixed phrase. The other law,
//! [`Partition`](crate::partition::law::Partition), is for slices that take one run of a row. Each
//! partition names its law, so a library whose models have no such rows need not link this law or
//! its operators.
//!
//! The law is about one op. Whether two ops cut the row between them in the same way is decided in
//! core (`chained`, `core/spec/src/optimization/rewrite.rs`): a part reads its producer's part
//! directly only if both name the same slice ops. Otherwise it reads a slice of the producer's
//! joined result.
use crate::partition::by_rows::Dense;
use crate::partition::channels::*;
use crate::partition::heads::*;
use crate::partition::small_ops::*;
use crate::partition::runs::*;
use crate::partition::section_product::*;
use crate::partition::section_rows::*;
#[cfg(verus_keep_ghost)]
use crate::partition::sections::*;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_dense::linear::Matmul;
use coral_op_dense::recurrent::conv::{ConvShift, ConvStep};
use coral_op_dense::recurrent::delta::{GatedDelta, GatedDeltaRead};
use coral_op_dense::sections::{SectionConcat, SectionSlice};
use coral_graph_ir::data::{AxisData, LawUseData, NodeData, PartUseData, RegisteredSpec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
use coral_graph_ir::plugin::law::LawSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::{At, Holds, PlaceIn};
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// Why this law does not accept a partition as a split by sections.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SectionRefusal {
    /// The parts are not a split of the axis.
    Parts(SplitRefusal),
    /// The law was given words of its own. It takes none, since a partition names all its ops
    /// itself.
    LawWords,
    /// No split of this op by sections is proved, or the op has no value with its words.
    UnknownSplit,
    /// The sections of the join do not add up to the op's row, or a size does not fit in a `u64`.
    Sections,
    /// A part's op is not the op at that part's size, or has another number format.
    PartOp,
    /// The axis does not count whole key heads, each with all its value heads.
    Heads,
    /// The op has another number of inputs, or an input is read whole where the parts need slices
    /// of it, or the other way round.
    InputShape,
    /// An input's slices are not each part's run of every section, or of the value heads.
    InputSlices,
    /// The result's slices are not each part's run of every section, or of the value heads.
    OutputSlices,
    /// The combine does not put the parts back section by section, or head after head.
    Join,
}

impl SectionRefusal {
    /// The phrase that a refusal reports.
    pub fn cause(self) -> &'static str {
        match self {
            SectionRefusal::Parts(_) => "partition-sections: the parts are not runs of the axis",
            SectionRefusal::LawWords => "partition-sections: the law takes no words",
            SectionRefusal::UnknownSplit => "partition-sections: no split of this op by sections is proved",
            SectionRefusal::Sections => "partition-sections: the sections do not add up to the row",
            SectionRefusal::PartOp => "partition-sections: a part's op is not the split op at the part's size",
            SectionRefusal::Heads => "partition-sections: the axis does not count key heads with all their value heads",
            SectionRefusal::InputShape => "partition-sections: the wrong inputs are read sliced",
            SectionRefusal::InputSlices => "partition-sections: an input's slices are not each part's run of every section or of the heads",
            SectionRefusal::OutputSlices => "partition-sections: the output's slices are not each part's run of every section or of the heads",
            SectionRefusal::Join => "partition-sections: the parts are not put back section by section or head after head",
        }
    }
}

/// Checks what every split by sections has beside its parts: the slices of its result, and the
/// join.
pub fn check_section_outputs(x: &SplitAxis, u: &PartUseData, rows: u64, ws: &[u64]) -> (r: Result<
    (),
    SectionRefusal,
>)
    requires
        x.wf(),
        u.axis is Output,
    ensures
        r is Ok ==> section_outputs_ok(*x, *u, sections_of(*x, rows as nat, attr_words(ws@))),
{
    match &u.out_slices {
        None => return Err(SectionRefusal::OutputSlices),
        Some(l) => if !check_section_slices(x, &l.ops, rows, ws) {
            return Err(SectionRefusal::OutputSlices);
        },
    }
    if !check_section_join(x, u.combine, rows, ws) {
        return Err(SectionRefusal::Join);
    }
    proof {
        reveal(section_outputs_ok);
    }
    Ok(())
}

/// The partition law for rows that are cut by sections, over an op list. `H` stands for the list
/// and finds by type ([`Holds`]) the ops that the law splits and the ops that a split uses. A list
/// without one of them does not compile.
pub struct SectionPartition<H>(PhantomData<H>);

impl<H> SectionPartition<H> where
    H: Holds<SectionSlice> + Holds<SectionConcat> + Holds<ConvShift> + Holds<ConvStep> + Holds<
        Matmul,
    > + Holds<Slice> + Holds<Concat> + Holds<GatedDelta> + Holds<GatedDeltaRead>,
 {
    /// `Ok` if the partition is a proved split by sections, or else the first reason why it is not.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    pub fn check_partition_use<O>(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r:
        Result<(), SectionRefusal>) where
        O: At<SectionSlice, PlaceIn<H, SectionSlice>> + At<
            SectionConcat,
            PlaceIn<H, SectionConcat>,
        > + At<ConvShift, PlaceIn<H, ConvShift>> + At<ConvStep, PlaceIn<H, ConvStep>> + At<
            Matmul,
            PlaceIn<H, Matmul>,
        > + At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>> + At<
            GatedDelta,
            PlaceIn<H, GatedDelta>,
        > + At<GatedDeltaRead, PlaceIn<H, GatedDeltaRead>>,

        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
    {
        if !binds.is_empty() {
            return Err(SectionRefusal::LawWords);
        }
        if let Err(e) = check_runs(&u.parts, u.extent) {
            return Err(SectionRefusal::Parts(e));
        }
        let x = SplitAxis { ops, parts: &u.parts, extent: u.extent };
        proof {
            lemma_run_at(u.parts@, u.extent as nat, u.parts@.len() - 1);
        }
        if !matches!(u.axis, AxisData::Output) {
            return Err(SectionRefusal::UnknownSplit);
        }
        if check_op_family::<ConvShift>(ops, u.op) {
            return Self::split_channels::<O, ConvShift, PlaceIn<H, ConvShift>>(&x, u);
        }
        if check_op_family::<ConvStep>(ops, u.op) {
            return Self::split_channels::<O, ConvStep, PlaceIn<H, ConvStep>>(&x, u);
        }
        if check_op_family::<Matmul>(ops, u.op) {
            return Self::split_product::<O>(&x, u);
        }
        if check_op_family::<GatedDelta>(ops, u.op) {
            return Self::split_heads::<O, GatedDelta, PlaceIn<H, GatedDelta>>(&x, u);
        }
        if check_op_family::<GatedDeltaRead>(ops, u.op) {
            return Self::split_heads::<O, GatedDeltaRead, PlaceIn<H, GatedDeltaRead>>(&x, u);
        }
        Err(SectionRefusal::UnknownSplit)
    }

    /// The split by heads of the gated delta rule's step or read.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn split_heads<O, A: HeadOp, F>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
        (),
        SectionRefusal,
    >) where
        O: At<A, F> + At<SectionSlice, PlaceIn<H, SectionSlice>> + At<
            Slice,
            PlaceIn<H, Slice>,
        > + At<Concat, PlaceIn<H, Concat>>,

        requires
            x.wf(),
            x.extent > 0,
            u.axis is Output,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        let s = check_heads::<A>(x, u)?;
        proof {
            if ids_distinct::<O>() {
                lemma_heads_split::<
                    O,
                    A,
                    F,
                    PlaceIn<H, SectionSlice>,
                    PlaceIn<H, Slice>,
                    PlaceIn<H, Concat>,
                >(*x, *u, s.unit);
            }
        }
        Ok(())
    }

    /// The split of a product whose result holds the sections.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn split_product<O>(x: &SplitAxis, u: &PartUseData) -> (r: Result<(), SectionRefusal>) where
        O: At<Matmul, PlaceIn<H, Matmul>> + At<SectionSlice, PlaceIn<H, SectionSlice>> + At<
            SectionConcat,
            PlaceIn<H, SectionConcat>,
        >,

        requires
            x.wf(),
            x.extent > 0,
            u.axis is Output,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        let s = check_section_product(x, u)?;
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
    }

    /// The split of an op that works channel by channel.
    #[allow(clippy::extra_unused_type_parameters, reason = "only the proof names the op list")]
    fn split_channels<O, A: ChannelOp, F>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
        (),
        SectionRefusal,
    >) where
        O: At<A, F> + At<SectionSlice, PlaceIn<H, SectionSlice>> + At<
            SectionConcat,
            PlaceIn<H, SectionConcat>,
        >,

        requires
            x.wf(),
            x.extent > 0,
            u.axis is Output,
            x.parts@ == u.parts@ && x.extent == u.extent,
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(x.ops@), *u),
    {
        let z = check_channels::<A, Dense>(x, u)?;
        proof {
            if ids_distinct::<O>() {
                lemma_channels_split::<
                    O,
                    A,
                    F,
                    PlaceIn<H, SectionSlice>,
                    PlaceIn<H, SectionConcat>,
                    Dense,
                >(*x, *u, z.more@, attr_words(z.ws@));
            }
        }
        Ok(())
    }
}

impl<H> Named for SectionPartition<H> {
    open spec fn id() -> Seq<char> {
        "coral/partition-sections"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/partition-sections"
    }
}

impl<O, H> LawSpec<O> for SectionPartition<H> where
    H: Holds<SectionSlice> + Holds<SectionConcat> + Holds<ConvShift> + Holds<ConvStep> + Holds<
        Matmul,
    > + Holds<Slice> + Holds<Concat> + Holds<GatedDelta> + Holds<GatedDeltaRead>,
    O: At<SectionSlice, PlaceIn<H, SectionSlice>> + At<
        SectionConcat,
        PlaceIn<H, SectionConcat>,
    > + At<ConvShift, PlaceIn<H, ConvShift>> + At<ConvStep, PlaceIn<H, ConvStep>> + At<
        Matmul,
        PlaceIn<H, Matmul>,
    > + At<Slice, PlaceIn<H, Slice>> + At<Concat, PlaceIn<H, Concat>> + At<
        GatedDelta,
        PlaceIn<H, GatedDelta>,
    > + At<GatedDeltaRead, PlaceIn<H, GatedDeltaRead>>,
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
        Err("partition-sections: this law only splits")
    }
}

} // verus!
