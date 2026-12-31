//! **The split law for whole experts.** A partition is a proved split if every part is the same
//! operator with its own run of the experts, each part reads the matrices of only those experts,
//! and the parts' results are added. Any other partition is refused with a fixed phrase.
use crate::whole::*;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::cuts::*;
use coral_rewrite_dense::partition::law::PartitionRefusal;
use coral_rewrite_dense::partition::small_ops::*;
use coral_rewrite_dense::partition::runs::*;
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, sum_range};
use coral_op_dense::copy::Slice;
use coral_op_dense::experts::product::ExpertProduct;
#[cfg(verus_keep_ghost)]
use coral_op_dense::experts::product::{expert_product_exact, lemma_fits_one_weight};
use coral_op_dense::linear::Add;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{opt_ops, parts_den};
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
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use core::marker::PhantomData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// Why this law does not accept a partition.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExpertRefusal {
    /// A reason that the law shares with the splits of `coral-rewrite-dense`.
    Partition(PartitionRefusal),
    /// The experts' matrices lie in several inputs. A part reads every input, whole or sliced, so
    /// it could not leave out the matrices of other parts' experts.
    SeveralWeights,
    /// The product names experts that the model does not have, or it names none.
    NoSuchExperts,
}

impl ExpertRefusal {
    /// The phrase that a refusal reports.
    pub fn cause(self) -> &'static str {
        match self {
            ExpertRefusal::Partition(
                PartitionRefusal::ReductionSlices,
            ) => "partition-experts: a split by experts gives slices of its result",
            ExpertRefusal::Partition(
                PartitionRefusal::ReductionCombine,
            ) => "partition-experts: the parts are not added up",
            ExpertRefusal::Partition(e) => e.cause(),
            ExpertRefusal::SeveralWeights => "partition-experts: the experts' matrices lie in several weights",
            ExpertRefusal::NoSuchExperts => "partition-experts: the product names experts that the model does not have",
        }
    }
}

/// **The split's ops, for units of `w` experts.** The whole and every part are the same product,
/// each part with its own run of the experts, and all of them are experts of the model. A part
/// reads the rows and the numbers of the taken experts whole, and the matrices of its own experts.
/// The results are added, in the product's number format.
#[verifier::opaque]
pub open spec fn expert_ops(x: SplitAxis, u: PartUseData, z: WholeExperts, w: nat) -> bool {
    &&& z.from + x.extent as nat * w <= z.experts
    &&& op_is::<ExpertProduct>(x.ops@, OpId(u.op as nat), z.words(z.from, x.extent as nat * w))
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<ExpertProduct>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            z.words(z.from + lo_of(x.parts@, k) * w, x.width(k, w)),
        )
    &&& u.in_slices@.len() == 3 && u.in_slices@[0] is None && u.in_slices@[1] is None
    &&& u.in_slices@[2] matches Some(l) && slices_are(x, l.ops@, 1, w * z.matrix())
    &&& u.out_slices is None
    &&& op_is::<Add>(x.ops@, OpId(u.combine as nat), sum_words(x, z.chosen * z.out, z.format))
}

/// The words of an expert product in the op table, without `count`, and without `parts`, which
/// is 1.
struct Words {
    experts: u64,
    chosen: u64,
    inner: u64,
    out: u64,
    own: u64,
    from: u64,
    format: u64,
}

impl Words {
    /// The same words, in the form that the law's statement uses.
    spec fn sizes(self) -> WholeExperts {
        WholeExperts {
            experts: self.experts as nat,
            chosen: self.chosen as nat,
            inner: self.inner as nat,
            out: self.out as nat,
            own: self.own as nat,
            from: self.from as nat,
            format: self.format as nat,
        }
    }
}

/// Every part is the product with its own run of the experts.
fn check_parts(x: &SplitAxis, u: &PartUseData, z: &Words, w: u64) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> op_is::<ExpertProduct>(
                x.ops@,
                OpId(#[trigger] u.ops@[k] as nat),
                z.sizes().words(
                    z.from as nat + lo_of(x.parts@, k) * w as nat,
                    x.width(k, w as nat),
                ),
            ),
{
    if u.ops.len() != x.parts.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < x.parts.len()
        invariant
            x.wf(),
            u.ops@.len() == x.parts@.len(),
            k <= x.parts@.len(),
            forall|i: int|
                0 <= i < k ==> op_is::<ExpertProduct>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[i] as nat),
                    z.sizes().words(
                        z.from as nat + lo_of(x.parts@, i) * w as nat,
                        x.width(i, w as nat),
                    ),
                ),
        decreases x.parts@.len() - k,
    {
        let (at, count) = match x.run(k, w) {
            Some(run) => run,
            None => return false,
        };
        let first = match z.from.checked_add(at) {
            Some(first) => first,
            None => return false,
        };
        let words = [z.experts, z.chosen, z.inner, z.out, z.own, first, count, 1, z.format];
        if !check_op_is::<ExpertProduct>(x.ops, u.ops[k], &words) {
            return false;
        }
        assert(attr_words(words@) =~= z.sizes().words(
            z.from as nat + lo_of(x.parts@, k as int) * w as nat,
            x.width(k as int, w as nat),
        ));
        k += 1;
    }
    true
}

/// Checks that the partition is a split by whole experts. The result is the product's sizes and the
/// number of experts in a unit.
fn check_experts(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (Ghost<WholeExperts>, u64),
    ExpertRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
    ensures
        r matches Ok((z, w)) ==> u.axis is Expert && expert_ops(*x, *u, z@, w as nat),
{
    if !matches!(u.axis, AxisData::Expert) || !check_op_family::<ExpertProduct>(x.ops, u.op) {
        return Err(ExpertRefusal::Partition(PartitionRefusal::UnknownSplit));
    }
    let words = x.ops[u.op as usize].attributes.as_slice();
    if words.len() != 9 {
        return Err(ExpertRefusal::Partition(PartitionRefusal::UnknownSplit));
    }
    if words[7] != 1 {
        return Err(ExpertRefusal::SeveralWeights);
    }
    let count = words[6];
    let z = Words {
        experts: words[0],
        chosen: words[1],
        inner: words[2],
        out: words[3],
        own: words[4],
        from: words[5],
        format: words[8],
    };
    if count == 0 || z.from > z.experts || count > z.experts - z.from {
        return Err(ExpertRefusal::NoSuchExperts);
    }
    let w = count / x.extent;
    if product(x.extent, w) != Some(count) {
        return Err(ExpertRefusal::Partition(PartitionRefusal::UnevenUnits));
    }
    if !check_parts(x, u, &z, w) {
        return Err(ExpertRefusal::Partition(PartitionRefusal::PartOp));
    }
    let (each, len) = match product(z.out, z.inner) {
        Some(one) => match (product(w, one), product(z.chosen, z.out)) {
            (Some(each), Some(len)) => (each, len),
            _ => return Err(ExpertRefusal::Partition(PartitionRefusal::TooLarge)),
        },
        None => return Err(ExpertRefusal::Partition(PartitionRefusal::TooLarge)),
    };
    if u.in_slices.len() != 3 || u.in_slices[0].is_some() || u.in_slices[1].is_some() {
        return Err(ExpertRefusal::Partition(PartitionRefusal::InputShape));
    }
    match &u.in_slices[2] {
        None => return Err(ExpertRefusal::Partition(PartitionRefusal::InputShape)),
        Some(l) => if !check_slices(x, &l.ops, 1, each) {
            return Err(ExpertRefusal::Partition(PartitionRefusal::InputSlices));
        },
    }
    if u.out_slices.is_some() {
        return Err(ExpertRefusal::Partition(PartitionRefusal::ReductionSlices));
    }
    let sum = [len, x.parts.len() as u64, z.format];
    if !check_op_is::<Add>(x.ops, u.combine, &sum) {
        // A sum that is wrong only in its number format is refused for the format.
        return Err(
            ExpertRefusal::Partition(
                if check_sum(x, u.combine, len) {
                    PartitionRefusal::Format
                } else {
                    PartitionRefusal::ReductionCombine
                },
            ),
        );
    }
    proof {
        assert(attr_words(words@) =~= z.sizes().words(z.from as nat, x.extent as nat * w as nat));
        assert(attr_words(sum@) =~= sum_words(
            *x,
            z.sizes().chosen * z.sizes().out,
            z.sizes().format,
        ));
        reveal(expert_ops);
    }
    Ok((Ghost(z.sizes()), w))
}

/// Part `k`'s slices are defined, and its value is that of the product with its own experts on what
/// it reads, if the weight has the length that the axis gives.
proof fn lemma_part_at<O: At<ExpertProduct, E> + At<Slice, S>, E, S>(
    x: SplitAxis,
    u: PartUseData,
    z: WholeExperts,
    w: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        expert_ops(x, u, z, w),
        0 <= k < x.parts@.len(),
        cs.len() == 3 && cs[2].len() == 1,
        cs[2][0].len() == x.cuts(1, w * z.matrix()).width(),
    ensures
        slices_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        (operator_semantics_of::<O>(x.ops@).exact)(
            u.den().parts[k],
            part_inputs(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        ) == expert_product_exact(
            z.part(x.cuts(1, 1).b, w, k),
            part_reads(z, x.cuts(1, 1).b, w, cs, k),
        ),
{
    let (p, po, b, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        x.cuts(1, 1).b,
        x.cuts(1, w * z.matrix()),
    );
    reveal(expert_ops);
    lemma_axis_cuts(x, 1, w * z.matrix());
    lemma_run_at(x.parts@, x.extent as nat, k);
    lemma_slices_take::<O, S>(x, u.in_slices@[2]->Some_0.ops@, 1, w * z.matrix());
    assert forall|i: int| 0 <= i < 3 implies po.in_slices[i] == opt_ops(
        #[trigger] u.in_slices@[i],
    ) by {}
    lemma_mul_basics(c.width() as int);
    lemma_part_reads(p, po, cs, k, 2, c);
    let ins = part_inputs(p, po, cs, k);
    assert(po.in_slices[0] is None && po.in_slices[1] is None);
    assert(ins =~= part_reads(z, b, w, cs, k)) by {
        assert(z.cuts(b, w) == c);
        assert(ins[2] == seq![c.cut(cs[2][0], k)]);
    }
    assert(cs[2] =~= seq![cs[2][0]]);
    assert(slices_defined(p, po, cs, k));
    assert(po.parts[k] == OpId(u.ops@[k] as nat));
    assert(z.part(b, w, k) == z.words(z.from + lo_of(x.parts@, k) * w, x.width(k, w)));
    lemma_row_means::<O, ExpertProduct, E>(x.ops@, po.parts[k], z.part(b, w, k), ins);
}

/// If the whole has a value, the parts' values add up to it.
proof fn lemma_sums<O: At<ExpertProduct, E> + At<Slice, S>, E, S>(
    x: SplitAxis,
    u: PartUseData,
    z: WholeExperts,
    w: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        expert_ops(x, u, z, w),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        sums_at(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            z.chosen * z.out,
            cs,
        ),
{
    let (p, po, op, b) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(1, 1).b,
    );
    let (n, c) = (x.parts@.len() as int, z.cuts(b, w));
    lemma_axis_cuts(x, 1, w * z.matrix());
    assert(c == x.cuts(1, w * z.matrix()));
    assert(u.ops@.len() == n && op_is::<ExpertProduct>(x.ops@, op, z.words(z.from, c.extent() * w)))
        by {
        reveal(expert_ops);
    }
    lemma_row_means::<O, ExpertProduct, E>(x.ops@, op, z.words(z.from, c.extent() * w), cs);
    lemma_whole_shape(z, b, w, cs);
    lemma_experts_add(z, b, w, cs);
    let y = (p.exact)(op, cs)->Some_0;
    let part = |k: int| expert_product_exact(z.part(b, w, k), part_reads(z, b, w, cs, k));
    assert forall|k: int| 0 <= k < n implies #[trigger] part_defined(p, po, cs, k) && part_value(
        p,
        po,
        cs,
        k,
    ) == part(k)->Some_0 && part_value(p, po, cs, k).len() == z.chosen * z.out by {
        lemma_part_at::<O, E, S>(x, u, z, w, cs, k);
        assert(part(k) is Some);
    }
    assert forall|i: int| 0 <= i < y.len() implies #[trigger] y[i] == sum_range(
        |k: int| part_value(p, po, cs, k)[i],
        0,
        n,
    ) by {
        let f = |k: int| part(k)->Some_0[i];
        let g = |k: int| part_value(p, po, cs, k)[i];
        assert forall|k: int| 0 <= k < n implies #[trigger] f(k) == g(k) by {
            assert(part_defined(p, po, cs, k));
        }
        lemma_sum_range_ext(f, g, 0, n);
    }
    reveal(sums_at);
}

/// If the first part has a value, so has the whole.
proof fn lemma_first_part<O: At<ExpertProduct, E> + At<Slice, S>, E, S>(
    x: SplitAxis,
    u: PartUseData,
    z: WholeExperts,
    w: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        expert_ops(x, u, z, w),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    let (p, po, b, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        x.cuts(1, 1).b,
        x.cuts(1, w * z.matrix()),
    );
    let ins = part_inputs(p, po, cs, 0);
    lemma_axis_cuts(x, 1, w * z.matrix());
    lemma_run_at(x.parts@, x.extent as nat, 0);
    assert(cs.len() == 3 && cs[2].len() == 1 && cs[2][0].len() == c.width()) by {
        reveal(expert_ops);
        assert(po.parts[0] == OpId(u.ops@[0] as nat));
        lemma_row_means::<O, ExpertProduct, E>(
            x.ops@,
            po.parts[0],
            z.words(z.from + lo_of(x.parts@, 0) * w, x.width(0, w)),
            ins,
        );
        reveal(expert_product_exact);
        lemma_fits_one_weight(z.words(z.from + lo_of(x.parts@, 0) * w, x.width(0, w)), ins);
        assert(ins.len() == cs.len());
        assert(po.in_slices[2] == opt_ops(u.in_slices@[2]));
        assert(ins[2].len() == cs[2].len());
        lemma_slices_take::<O, S>(x, u.in_slices@[2]->Some_0.ops@, 1, w * z.matrix());
        lemma_mul_basics(c.width() as int);
        lemma_part_reads(p, po, cs, 0, 2, c);
        assert((p.exact)(po.in_slices[2]->Some_0[0], seq![seq![cs[2][0]]]) is Some);
    }
    lemma_part_at::<O, E, S>(x, u, z, w, cs, 0);
    assert(z.cuts(b, w) == c);
    lemma_part_fits(z, b, w, cs, 0);
    assert(op_is::<ExpertProduct>(x.ops@, OpId(u.op as nat), z.words(z.from, c.extent() * w))) by {
        reveal(expert_ops);
    }
    lemma_row_means::<O, ExpertProduct, E>(
        x.ops@,
        OpId(u.op as nat),
        z.words(z.from, c.extent() * w),
        cs,
    );
}

/// **The split by whole experts is exact**: core's statement for the partition.
pub proof fn lemma_expert_split<O: At<ExpertProduct, E> + At<Slice, S> + At<Add, A>, E, S, A>(
    x: SplitAxis,
    u: PartUseData,
    z: WholeExperts,
    w: nat,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        u.axis is Expert,
        expert_ops(x, u, z, w),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, len) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        z.chosen * z.out,
    );
    let (c, any) = (x.cuts(1, w * z.matrix()), x.cuts(1, 1));
    lemma_axis_cuts(x, 1, w * z.matrix());
    lemma_axis_cuts(x, 1, 1);
    assert(u.ops@.len() == x.parts@.len() && u.out_slices is None && is_sum(
        x,
        OpId(u.combine as nat),
        len,
    )) by {
        reveal(expert_ops);
        reveal(is_sum);
    }
    assert(parts_add_to(p, op, po, len)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies sums_at(
            p,
            op,
            po,
            len,
            cs,
        ) by {
            lemma_sums::<O, E, S>(x, u, z, w, cs);
        }
        reveal(parts_add_to);
    }
    lemma_sum_adds::<O, A>(x, po.combine, len);
    lemma_reduction_exact(p, op, po, len);
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_first_part::<O, E, S>(x, u, z, w, cs);
        }
        reveal(part_implies_whole);
    }
    lemma_row_defined(p, op, po);
    assert(slices_ok(p, po, seq![any, any, c], any, any.b)) by {
        reveal(expert_ops);
        lemma_slices_take::<O, S>(x, u.in_slices@[2]->Some_0.ops@, 1, w * z.matrix());
        assert forall|i: int| 0 <= i < 3 implies po.in_slices[i] == opt_ops(
            #[trigger] u.in_slices@[i],
        ) by {}
        reveal(slices_ok);
    }
    lemma_checked_runs(x.parts@, x.extent as nat);
    lemma_row_zero(p, po, u.axis.den(), seq![any, any, c], any, parts_den(u.parts@));
}

/// The split law for whole experts, over an op list. `H` stands for the list and finds the ops by
/// type ([`Holds`]). A list without one of them does not compile, so only a library that has
/// `expert-product` can have this law.
pub struct PartitionExperts<H>(PhantomData<H>);

impl<H: Holds<ExpertProduct> + Holds<Slice> + Holds<Add>> PartitionExperts<H> {
    /// `Ok` if the partition is a proved split, or else the first reason why it is not.
    pub fn check_partition_use<O>(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r:
        Result<(), ExpertRefusal>) where
        O: At<ExpertProduct, PlaceIn<H, ExpertProduct>> + At<Slice, PlaceIn<H, Slice>> + At<
            Add,
            PlaceIn<H, Add>,
        >,

        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
    {
        if !binds.is_empty() {
            return Err(ExpertRefusal::Partition(PartitionRefusal::LawWords));
        }
        if let Err(e) = check_runs(&u.parts, u.extent) {
            return Err(ExpertRefusal::Partition(PartitionRefusal::Parts(e)));
        }
        let x = SplitAxis { ops, parts: &u.parts, extent: u.extent };
        proof {
            lemma_run_at(u.parts@, u.extent as nat, u.parts@.len() - 1);
        }
        let (z, w) = check_experts(&x, u)?;
        proof {
            if ids_distinct::<O>() {
                lemma_expert_split::<
                    O,
                    PlaceIn<H, ExpertProduct>,
                    PlaceIn<H, Slice>,
                    PlaceIn<H, Add>,
                >(x, *u, z@, w as nat);
            }
        }
        Ok(())
    }
}

impl<H> Named for PartitionExperts<H> {
    open spec fn id() -> Seq<char> {
        "coral/partition-experts"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/partition-experts"
    }
}

impl<O, H: Holds<ExpertProduct> + Holds<Slice> + Holds<Add>> LawSpec<O> for PartitionExperts<
    H,
> where
    O: At<ExpertProduct, PlaceIn<H, ExpertProduct>> + At<Slice, PlaceIn<H, Slice>> + At<
        Add,
        PlaceIn<H, Add>,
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
        Err("partition-experts: this law only splits")
    }
}

} // verus!
