//! **The split law for quantized operators.** A row of the partition table is a proved split when
//! every part is the whole operator at that part's width, with the same block size and the same
//! form of the scale, and every cut is between two blocks. Any other partition is refused with a
//! fixed phrase.
//!
//! The law is about exact values alone. A quantizer's kernel rounds (`OpClass::Rounded`), and
//! nothing here says how near its result is to the exact one.
use crate::blocks::*;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::cuts::*;
use coral_rewrite_dense::partition::law::PartitionRefusal;
use coral_rewrite_dense::partition::small_ops::*;
use coral_rewrite_dense::partition::runs::*;
use coral_op_dense::copy::{Concat, Slice};
use coral_op_quant::fp8::{read_words, QuantFp8};
#[cfg(verus_keep_ghost)]
use coral_op_quant::fp8::{quant_exact, quant_shaped};
use coral_graph_ir::data::{AxisData, LawUseData, NodeData, PartUseData, RegisteredSpec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::opt_ops;
use coral_graph_ir::plugin::law::LawSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::{At, Holds, PlaceIn};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// Why a partition is not a split this law proves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QuantPartitionRefusal {
    /// What any split needs is missing.
    Partition(PartitionRefusal),
    /// The whole operator's words describe no quantizer.
    OpWords,
    /// This part begins inside a block: its first numbers would get the scale of a part of their
    /// block.
    CutsBlock(usize),
}

impl QuantPartitionRefusal {
    /// The phrase a refusal reports.
    pub fn cause(self) -> &'static str {
        match self {
            QuantPartitionRefusal::Partition(e) => e.cause(),
            QuantPartitionRefusal::OpWords => "partition-quant: the operator's words are not a quantizer's",
            QuantPartitionRefusal::CutsBlock(
                _,
            ) => "partition-quant: a part begins inside a block, whose scale would be another one",
        }
    }
}

/// The split's ops, for `places` rows of units of `w`: the whole and every part are the quantizer
/// with the blocks `z`, each part reads its run of the row, and every cut is between two blocks.
#[verifier::opaque]
pub open spec fn quant_ops(x: SplitAxis, u: PartUseData, z: Blocks, places: nat, w: nat) -> bool {
    &&& between_blocks(x.cuts(places, w), z.group)
    &&& op_is::<QuantFp8>(x.ops@, OpId(u.op as nat), quant_words(z, places, x.extent as nat * w))
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<QuantFp8>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            quant_words(z, places, x.width(k, w)),
        )
    &&& u.in_slices@.len() == 1
    &&& u.in_slices@[0] matches Some(l) && slices_are(x, l.ops@, places, w)
}

/// Every part begins between two blocks, or else the error names the first that does not.
pub fn check_starts(x: &SplitAxis, w: u64, group: u64) -> (r: Result<(), QuantPartitionRefusal>)
    requires
        x.wf(),
        group > 0,
        (x.extent * w) % group as int == 0,
    ensures
        r is Ok ==> forall|places: nat| #[trigger]
            between_blocks(x.cuts(places, w as nat), group as nat),
        r matches Err(QuantPartitionRefusal::CutsBlock(k)) ==> k < x.parts@.len() && (lo_of(
            x.parts@,
            k as int,
        ) * w) % group as int != 0,
{
    let mut k: usize = 0;
    while k < x.parts.len()
        invariant
            x.wf(),
            group > 0,
            k <= x.parts@.len(),
            forall|i: int| 0 <= i < k ==> (#[trigger] lo_of(x.parts@, i) * w) % group as int == 0,
        decreases x.parts@.len() - k,
    {
        match x.run(k, w) {
            None => return Err(QuantPartitionRefusal::Partition(PartitionRefusal::TooLarge)),
            Some((at, _)) => if at % group != 0 {
                return Err(QuantPartitionRefusal::CutsBlock(k));
            },
        }
        k += 1;
    }
    assert forall|places: nat| #[trigger]
        between_blocks(x.cuts(places, w as nat), group as nat) by {
        let c = x.cuts(places, w as nat);
        assert forall|i: int| 0 <= i <= c.n() implies (#[trigger] c.b[i] * c.w) % group as nat
            == 0 by {
            if i < x.parts@.len() {
                assert(c.b[i] == lo_of(x.parts@, i));
            }
        }
        reveal(between_blocks);
    }
    Ok(())
}

/// Every part is the quantizer at its width.
fn check_parts(
    x: &SplitAxis,
    u: &PartUseData,
    places: u64,
    w: u64,
    group: u64,
    scale_form: u64,
) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> op_is::<QuantFp8>(
                x.ops@,
                OpId(#[trigger] u.ops@[k] as nat),
                quant_words(
                    Blocks { group: group as nat, scale_form: scale_form as nat },
                    places as nat,
                    x.width(k, w as nat),
                ),
            ),
{
    let ghost z = Blocks { group: group as nat, scale_form: scale_form as nat };
    if u.ops.len() != x.parts.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < x.parts.len()
        invariant
            x.wf(),
            u.ops@.len() == x.parts@.len(),
            z == (Blocks { group: group as nat, scale_form: scale_form as nat }),
            k <= x.parts@.len(),
            forall|i: int|
                0 <= i < k ==> op_is::<QuantFp8>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[i] as nat),
                    quant_words(z, places as nat, x.width(i, w as nat)),
                ),
        decreases x.parts@.len() - k,
    {
        let n = match x.run(k, w) {
            Some((_, n)) => n,
            None => return false,
        };
        let words = [places, n, group, scale_form];
        if !check_op_is::<QuantFp8>(x.ops, u.ops[k], &words) {
            return false;
        }
        assert(attr_words(words@) =~= quant_words(z, places as nat, x.width(k as int, w as nat)));
        k += 1;
    }
    true
}

/// The partition is the split of a quantizer. The result is its blocks, its number of rows, and the
/// numbers of a row in a unit.
fn check_quant(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (Ghost<Blocks>, u64, u64),
    QuantPartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
    ensures
        r matches Ok((z, places, w)) ==> quant_ops(*x, *u, z@, places as nat, w as nat)
            && outputs_ok(*x, *u, places as nat, w as nat),
{
    if !matches!(u.axis, AxisData::Output) || !check_op_family::<QuantFp8>(x.ops, u.op) {
        return Err(QuantPartitionRefusal::Partition(PartitionRefusal::UnknownSplit));
    }
    let words = x.ops[u.op as usize].attributes.as_slice();
    if read_words(words).is_err() {
        return Err(QuantPartitionRefusal::OpWords);
    }
    let (places, width, group, scale_form) = (words[0], words[1], words[2], words[3]);
    let ghost z = Blocks { group: group as nat, scale_form: scale_form as nat };
    let w = width / x.extent;
    if product(x.extent, w) != Some(width) {
        return Err(QuantPartitionRefusal::Partition(PartitionRefusal::UnevenUnits));
    }
    check_starts(x, w, group)?;
    if !check_parts(x, u, places, w, group, scale_form) {
        return Err(QuantPartitionRefusal::Partition(PartitionRefusal::PartOp));
    }
    if u.in_slices.len() != 1 {
        return Err(QuantPartitionRefusal::Partition(PartitionRefusal::InputShape));
    }
    match &u.in_slices[0] {
        None => return Err(QuantPartitionRefusal::Partition(PartitionRefusal::InputShape)),
        Some(l) => if !check_slices(x, &l.ops, places, w) {
            return Err(QuantPartitionRefusal::Partition(PartitionRefusal::InputSlices));
        },
    }
    match &u.out_slices {
        None => return Err(QuantPartitionRefusal::Partition(PartitionRefusal::OutputSlices)),
        Some(l) => if !check_slices(x, &l.ops, places, w) {
            return Err(QuantPartitionRefusal::Partition(PartitionRefusal::OutputSlices));
        },
    }
    if !check_join(x, u.combine, places, w) {
        return Err(QuantPartitionRefusal::Partition(PartitionRefusal::OutputCombine));
    }
    proof {
        assert(attr_words(words@) =~= quant_words(z, places as nat, x.extent as nat * w as nat));
        assert(between_blocks(x.cuts(places as nat, w as nat), z.group));
        reveal(quant_ops);
        reveal(outputs_ok);
    }
    Ok((Ghost(z), places, w))
}

/// The value of the whole, and of every part, at one input of the row's shape.
proof fn lemma_quant_at<O: At<QuantFp8, Q> + At<Slice, S>, Q, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Blocks,
    places: nat,
    w: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        quant_ops(x, u, z, places, w),
        cs.len() == 1 && cs[0].len() == 1 && cs[0][0].len() == places * (x.extent * w),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
        cuts_at(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            x.cuts(places, w),
            cs,
        ),
{
    let (p, po, c, t) = (operator_semantics_of::<O>(x.ops@), u.den(), x.cuts(places, w), cs[0][0]);
    reveal(quant_ops);
    lemma_axis_cuts(x, places, w);
    lemma_slices_take::<O, S>(x, u.in_slices@[0]->Some_0.ops@, places, w);
    assert(po.in_slices[0] == opt_ops(u.in_slices@[0]));
    assert(cs =~= seq![seq![t]]) by {
        assert(cs[0] =~= seq![t]);
    }
    lemma_row_means::<O, QuantFp8, Q>(
        x.ops@,
        OpId(u.op as nat),
        quant_words(z, places, c.width()),
        cs,
    );
    lemma_quant_part(c, z, t, 0);
    let y = quant_exact(quant_words(z, places, c.width()), cs)->Some_0;
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
        && part_value(p, po, cs, k) == c.cut(y, k) by {
        assert(po.parts[k] == OpId(u.ops@[k] as nat));
        lemma_part_reads(p, po, cs, k, 0, c);
        assert(part_inputs(p, po, cs, k) =~= seq![seq![c.cut(t, k)]]);
        assert(c.part_width(k) == x.width(k, w));
        lemma_row_means::<O, QuantFp8, Q>(
            x.ops@,
            po.parts[k],
            quant_words(z, places, x.width(k, w)),
            part_inputs(p, po, cs, k),
        );
        lemma_quant_part(c, z, t, k);
        assert(slices_defined(p, po, cs, k));
    }
    lemma_cuts_at(p, OpId(u.op as nat), po, c, cs, y);
}

/// An input at which the whole, or part 0, has a value is one tensor of the row's shape.
proof fn lemma_quant_shape<O: At<QuantFp8, Q> + At<Slice, S>, Q, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Blocks,
    places: nat,
    w: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        quant_ops(x, u, z, places, w),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some || part_defined(
            operator_semantics_of::<O>(x.ops@),
            u.den(),
            cs,
            0,
        ),
    ensures
        cs.len() == 1 && cs[0].len() == 1 && cs[0][0].len() == places * (x.extent * w),
{
    let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), x.cuts(places, w));
    reveal(quant_ops);
    reveal(quant_exact);
    reveal(quant_shaped);
    lemma_axis_cuts(x, places, w);
    if (p.exact)(OpId(u.op as nat), cs) is Some {
        lemma_row_means::<O, QuantFp8, Q>(
            x.ops@,
            OpId(u.op as nat),
            quant_words(z, places, c.width()),
            cs,
        );
    } else {
        let q = part_inputs(p, po, cs, 0);
        assert(po.parts[0] == OpId(u.ops@[0] as nat));
        lemma_row_means::<O, QuantFp8, Q>(
            x.ops@,
            po.parts[0],
            quant_words(z, places, x.width(0, w)),
            q,
        );
        assert(po.in_slices[0] == opt_ops(u.in_slices@[0]));
        assert(q[0].len() == cs[0].len());
        lemma_slices_take::<O, S>(x, u.in_slices@[0]->Some_0.ops@, places, w);
        lemma_part_reads(p, po, cs, 0, 0, c);
        assert((p.exact)(po.in_slices[0]->Some_0[0], seq![seq![cs[0][0]]]) is Some);
    }
}

/// **The split of a quantizer is exact**: core's statement for the partition.
pub proof fn lemma_quant_split<O: At<QuantFp8, Q> + At<Slice, S> + At<Concat, C>, Q, S, C>(
    x: SplitAxis,
    u: PartUseData,
    z: Blocks,
    places: nat,
    w: nat,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        quant_ops(x, u, z, places, w),
        outputs_ok(x, u, places, w),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(places, w),
    );
    assert(parts_are_cuts_of(p, op, po, c)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies cuts_at(
            p,
            op,
            po,
            c,
            cs,
        ) by {
            lemma_quant_shape::<O, Q, S>(x, u, z, places, w, cs);
            lemma_quant_at::<O, Q, S>(x, u, z, places, w, cs);
        }
        reveal(parts_are_cuts_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_quant_shape::<O, Q, S>(x, u, z, places, w, cs);
            lemma_quant_at::<O, Q, S>(x, u, z, places, w, cs);
        }
        reveal(part_implies_whole);
    }
    assert(slices_ok(p, po, seq![c], c, c.b)) by {
        reveal(quant_ops);
        reveal(outputs_ok);
        lemma_slices_take::<O, S>(x, u.in_slices@[0]->Some_0.ops@, places, w);
        lemma_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, places, w);
        assert(po.in_slices[0] == opt_ops(u.in_slices@[0]));
        reveal(slices_ok);
    }
    assert(u.ops@.len() == x.parts@.len()) by {
        reveal(quant_ops);
    }
    lemma_output_closes::<O, S, C>(x, u, places, w, seq![c]);
}

/// The split law for quantized operators over an op list. `H` stands for the list and finds the ops
/// by their types ([`Holds`]): a list without one of them does not compile, so only a library that
/// links the quantizer can hold this law.
pub struct PartitionQuant<H>(PhantomData<H>);

impl<H: Holds<QuantFp8> + Holds<Slice> + Holds<Concat>> PartitionQuant<H> {
    /// The partition is a proved split, or the first reason it is not.
    pub fn check_partition_use<O>(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r:
        Result<(), QuantPartitionRefusal>) where
        O: At<QuantFp8, PlaceIn<H, QuantFp8>> + At<Slice, PlaceIn<H, Slice>> + At<
            Concat,
            PlaceIn<H, Concat>,
        >,

        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
    {
        if !binds.is_empty() {
            return Err(QuantPartitionRefusal::Partition(PartitionRefusal::LawWords));
        }
        if let Err(e) = check_runs(&u.parts, u.extent) {
            return Err(QuantPartitionRefusal::Partition(PartitionRefusal::Parts(e)));
        }
        let x = SplitAxis { ops, parts: &u.parts, extent: u.extent };
        proof {
            lemma_run_at(u.parts@, u.extent as nat, u.parts@.len() - 1);
        }
        let (z, places, w) = check_quant(&x, u)?;
        proof {
            if ids_distinct::<O>() {
                lemma_quant_split::<O, PlaceIn<H, QuantFp8>, PlaceIn<H, Slice>, PlaceIn<H, Concat>>(
                    x,
                    *u,
                    z@,
                    places as nat,
                    w as nat,
                );
            }
        }
        Ok(())
    }
}

impl<H> Named for PartitionQuant<H> {
    open spec fn id() -> Seq<char> {
        "coral/partition-quant"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/partition-quant"
    }
}

impl<O, H: Holds<QuantFp8> + Holds<Slice> + Holds<Concat>> LawSpec<O> for PartitionQuant<H> where
    O: At<QuantFp8, PlaceIn<H, QuantFp8>> + At<Slice, PlaceIn<H, Slice>> + At<
        Concat,
        PlaceIn<H, Concat>,
    >,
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
        Err("partition-quant: this law only splits")
    }
}

} // verus!
