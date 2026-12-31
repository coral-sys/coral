//! The split of an op whose parts read every input sliced, each input by its own division. An op's
//! own file states the op's value and each part's value as functions of their inputs' values. It
//! proves that a part, given its parts of the inputs, computes its part of the op's value. What is
//! proved here does not depend on the op: what a part reads, that it is defined, and that the op
//! has a value wherever part 0 has one.
//!
//! The first input may be the state after the previous step. At a request's first step this input
//! has no member, for the whole and for every part, and that means zeros.
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use crate::partition::division::*;
use crate::partition::division::Division;
#[cfg(verus_keep_ghost)]
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::{holds, state_or_zeros};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{parts_den, PartUseData};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::At;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpId, PartitionOps};
use vstd::prelude::*;

verus! {

/// Every input has one member, of the length `lens` gives. With `starts`, the first input is a
/// state and may have no member.
#[verifier::opaque]
pub open spec fn lens_fit(starts: bool, lens: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    ins.len() == lens.len() && forall|i: int|
        0 <= i < lens.len() ==> (starts && i == 0 && ins[0].len() == 0) || holds(
            #[trigger] ins[i],
            lens[i],
        )
}

/// The inputs' values, with zeros for an input that has no member.
// verus-lint: allow(no-new-open-spec): what a missing state means, for every input
pub open spec fn values_of(lens: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Seq<Tensor> {
    Seq::new(lens.len(), |i: int| state_or_zeros(ins[i], lens[i]))
}

/// The value of an op that computes `value` from its inputs' values. It exists only if the inputs
/// have the lengths `lens`.
// verus-lint: allow(no-new-open-spec): the value of an op by a function of its inputs' values
pub open spec fn value_at(
    starts: bool,
    lens: Seq<nat>,
    value: spec_fn(Seq<Tensor>) -> Tensor,
    ins: Seq<Seq<Tensor>>,
) -> Option<Tensor> {
    if lens_fit(starts, lens, ins) {
        Some(value(values_of(lens, ins)))
    } else {
        None
    }
}

// ---------------------------------------------------------------- The split
/// The split of an op whose parts read every input sliced, as the op's own file states it.
pub ghost struct SlicedSplit {
    /// The first input is a state, which may have no member.
    pub starts: bool,
    /// How each input is cut.
    pub reads: Seq<Division>,
    /// How the result is cut.
    pub out: Division,
    /// The op's value, from its inputs' values.
    pub whole: spec_fn(Seq<Tensor>) -> Tensor,
    /// Part `k`'s value, from its own inputs' values.
    pub part: spec_fn(Seq<Tensor>, int) -> Tensor,
}

impl SlicedSplit {
    /// The inputs' lengths.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn lens(self) -> Seq<nat> {
        Seq::new(self.reads.len(), |i: int| self.reads[i].len())
    }

    /// The lengths of part `k`'s inputs.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn part_lens(self, k: int) -> Seq<nat> {
        Seq::new(self.reads.len(), |i: int| self.reads[i].part_len(k))
    }

    /// Part `k` of every input's value.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn cuts(self, ts: Seq<Tensor>, k: int) -> Seq<Tensor> {
        Seq::new(self.reads.len(), |i: int| (self.reads[i].cut)(ts[i], k))
    }

    /// From part `k` of each input value in `ts`, part `k` of the split computes part `k` of the
    /// op's value.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn split_at(self, ts: Seq<Tensor>, k: int) -> bool {
        let y = (self.whole)(ts);
        y.len() == self.out.len() && (self.part)(self.cuts(ts, k), k) == (self.out.cut)(y, k)
    }

    /// `split_at` holds for every part and all values that have the inputs' lengths.
    #[verifier::opaque]
    pub open spec fn splits(self) -> bool {
        forall|ts: Seq<Tensor>, k: int|
            0 <= k < self.out.at.n() && has_lens(self.lens(), ts) ==> #[trigger] self.split_at(
                ts,
                k,
            )
    }

    /// The parts read every input sliced, by its division, and all divisions have the bounds of the
    /// result's.
    #[verifier::opaque]
    pub open spec fn read_by(self, p: OperatorSemantics, po: PartitionOps) -> bool {
        &&& po.in_slices.len() == self.reads.len()
        &&& forall|i: int|
            0 <= i < self.reads.len() ==> {
                let d = #[trigger] self.reads[i];
                &&& d.wf() && cuts_have_lens(d) && d.at.b == self.out.at.b
                &&& po.in_slices[i] matches Some(ops) && takes_parts(p, ops, d)
            }
    }

    /// The op and every part have the values that `whole` and `part` give.
    #[verifier::opaque]
    pub open spec fn values_ok(self, p: OperatorSemantics, op: OpId, po: PartitionOps) -> bool {
        &&& po.parts.len() == self.out.at.n()
        &&& forall|ins: Seq<Seq<Tensor>>| #[trigger]
            (p.exact)(op, ins) == value_at(self.starts, self.lens(), self.whole, ins)
        &&& forall|k: int, ins: Seq<Seq<Tensor>>|
            0 <= k < po.parts.len() ==> #[trigger] (p.exact)(po.parts[k], ins) == value_at(
                self.starts,
                self.part_lens(k),
                |ts: Seq<Tensor>| (self.part)(ts, k),
                ins,
            )
    }
}

/// The values `ts` have the lengths `lens`.
#[verifier::opaque]
pub open spec fn has_lens(lens: Seq<nat>, ts: Seq<Tensor>) -> bool {
    ts.len() == lens.len() && forall|i: int|
        0 <= i < lens.len() ==> (#[trigger] ts[i]).len() == lens[i]
}

/// A part of a value has the part's length.
#[verifier::opaque]
pub open spec fn cuts_have_lens(d: Division) -> bool {
    forall|t: Tensor, k: int|
        0 <= k < d.at.n() && t.len() == d.len() ==> (#[trigger] (d.cut)(t, k)).len() == d.part_len(
            k,
        )
}

/// What a part reads of an input stands for its part of the input's value. If the input has a
/// member, the part reads its part of it. If a state has no member, both values are zeros, and a
/// part of zeros is zeros.
pub proof fn lemma_own_value(d: Division, input: Seq<Tensor>, own: Seq<Tensor>, k: int)
    requires
        d.wf() && cuts_have_lens(d),
        0 <= k < d.at.n(),
        input.len() == 0 || holds(input, d.len()),
        own.len() == input.len(),
        input.len() == 1 ==> own == seq![(d.cut)(input[0], k)],
    ensures
        own.len() == 1 ==> holds(own, d.part_len(k)),
        state_or_zeros(own, d.part_len(k)) == (d.cut)(state_or_zeros(input, d.len()), k),
        state_or_zeros(input, d.len()).len() == d.len(),
{
    if input.len() == 1 {
        reveal(cuts_have_lens);
        assert((d.cut)(input[0], k).len() == d.part_len(k));
    } else {
        reveal(Division::keeps_zeros);
        assert((d.cut)(zero_tensor(d.len()), k) == zero_tensor(d.part_len(k)));
        assert(state_or_zeros(input, d.len()) =~= zero_tensor(d.len()));
        assert(state_or_zeros(own, d.part_len(k)) =~= zero_tensor(d.part_len(k)));
    }
}

/// What part `k` reads of input `i`: it has the right length and value, and its slice is defined.
proof fn lemma_sliced_input(
    s: SlicedSplit,
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    i: int,
    k: int,
)
    requires
        s.read_by(p, po),
        lens_fit(s.starts, s.lens(), cs),
        0 <= i < s.reads.len(),
        0 <= k < s.out.at.n(),
    ensures
        ({
            let ins = part_inputs(p, po, cs, k);
            &&& (s.starts && i == 0 && ins[0].len() == 0) || holds(ins[i], s.part_lens(k)[i])
            &&& values_of(s.part_lens(k), ins)[i] == s.cuts(values_of(s.lens(), cs), k)[i]
            &&& values_of(s.lens(), cs)[i].len() == s.lens()[i]
            &&& cs[i].len() == 0 || (cs[i].len() == 1 && (p.exact)(
                po.in_slices[i]->Some_0[k],
                seq![seq![cs[i][0]]],
            ) is Some)
        }),
{
    reveal(SlicedSplit::read_by);
    reveal(lens_fit);
    let d = s.reads[i];
    assert(d.at.n() == s.out.at.n());
    assert((s.starts && i == 0 && cs[0].len() == 0) || holds(cs[i], s.lens()[i]));
    lemma_part_takes(p, po, cs, k, i, d);
    lemma_own_value(d, cs[i], part_inputs(p, po, cs, k)[i], k);
}

/// Part `k` is defined, and its value is part `k` of the op's value.
proof fn lemma_sliced_part(
    s: SlicedSplit,
    p: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        s.read_by(p, po),
        s.values_ok(p, op, po),
        s.splits(),
        lens_fit(s.starts, s.lens(), cs),
        0 <= k < s.out.at.n(),
    ensures
        part_defined(p, po, cs, k),
        part_value(p, po, cs, k) == (s.out.cut)((s.whole)(values_of(s.lens(), cs)), k),
        (s.whole)(values_of(s.lens(), cs)).len() == s.out.len(),
{
    let (ins, ts) = (part_inputs(p, po, cs, k), values_of(s.lens(), cs));
    assert(cs.len() == s.reads.len()) by {
        reveal(lens_fit);
    }
    assert forall|i: int| 0 <= i < s.reads.len() implies {
        &&& (s.starts && i == 0 && ins[0].len() == 0) || holds(#[trigger] ins[i], s.part_lens(k)[i])
        &&& values_of(s.part_lens(k), ins)[i] == s.cuts(ts, k)[i]
        &&& ts[i].len() == s.lens()[i]
        &&& cs[i].len() == 0 || (cs[i].len() == 1 && (p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][0]]],
        ) is Some)
    } by {
        lemma_sliced_input(s, p, po, cs, i, k);
    }
    assert(slices_defined(p, po, cs, k)) by {
        assert forall|i: int, j: int|
            #![trigger po.in_slices[i], cs[i][j]]
            0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() implies ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some by {
            assert(ins[i] == part_inputs(p, po, cs, k)[i]);
            assert(j == 0);
        }
    }
    assert(lens_fit(s.starts, s.part_lens(k), ins)) by {
        reveal(lens_fit);
    }
    assert(values_of(s.part_lens(k), ins) =~= s.cuts(ts, k));
    assert(has_lens(s.lens(), ts)) by {
        reveal(has_lens);
        assert forall|i: int| 0 <= i < s.lens().len() implies (#[trigger] ts[i]).len()
            == s.lens()[i] by {
            assert(ins[i] == part_inputs(p, po, cs, k)[i]);
        }
    }
    reveal(SlicedSplit::values_ok);
    reveal(SlicedSplit::splits);
    assert(s.split_at(ts, k));
}

/// If part 0 is defined, so is the op.
proof fn lemma_sliced_whole(
    s: SlicedSplit,
    p: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
)
    requires
        s.read_by(p, po),
        s.values_ok(p, op, po),
        s.out.at.n() >= 1,
        part_defined(p, po, cs, 0),
    ensures
        (p.exact)(op, cs) is Some,
{
    reveal(SlicedSplit::values_ok);
    let ins = part_inputs(p, po, cs, 0);
    assert((p.exact)(po.parts[0], ins) is Some);
    assert(lens_fit(s.starts, s.lens(), cs)) by {
        reveal(lens_fit);
        assert(ins.len() == s.reads.len());
        assert forall|i: int| 0 <= i < s.lens().len() implies (s.starts && i == 0 && cs[0].len()
            == 0) || holds(#[trigger] cs[i], s.lens()[i]) by {
            reveal(SlicedSplit::read_by);
            let d = s.reads[i];
            assert((s.starts && i == 0 && ins[0].len() == 0) || holds(ins[i], s.part_lens(0)[i]));
            lemma_part_takes(p, po, cs, 0, i, d);
            if cs[i].len() == 1 {
                assert((p.exact)(po.in_slices[i]->Some_0[0], seq![seq![cs[i][0]]]) is Some);
            }
        }
    }
}

/// **What such a split gives**: every part's value is its part of the op's value, and the op has a
/// value wherever part 0 has one.
pub proof fn lemma_sliced_split(s: SlicedSplit, p: OperatorSemantics, op: OpId, po: PartitionOps)
    requires
        s.read_by(p, po),
        s.values_ok(p, op, po),
        s.splits(),
        s.out.at.n() >= 1,
    ensures
        parts_are_of(p, op, po, s.out),
        part_implies_whole(p, op, po),
{
    assert(po.parts.len() == s.out.at.n()) by {
        reveal(SlicedSplit::values_ok);
    }
    assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies parts_at(
        p,
        po,
        s.out,
        cs,
        (p.exact)(op, cs)->Some_0,
    ) by {
        let y = (s.whole)(values_of(s.lens(), cs));
        assert(lens_fit(s.starts, s.lens(), cs) && (p.exact)(op, cs) == Some(y)) by {
            reveal(SlicedSplit::values_ok);
        }
        lemma_sliced_part(s, p, op, po, cs, 0);
        assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(
            p,
            po,
            cs,
            k,
        ) by {
            lemma_sliced_part(s, p, op, po, cs, k);
        }
        assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_value(p, po, cs, k)
            == (s.out.cut)(y, k) by {
            lemma_sliced_part(s, p, op, po, cs, k);
        }
        reveal(parts_at);
        assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
            && part_value(p, po, cs, k) == (s.out.cut)(y, k) by {
            assert(part_value(p, po, cs, k) == (s.out.cut)(y, k));
        }
    }
    reveal(parts_are_of);
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op, cs)]
        part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
        lemma_sliced_whole(s, p, op, po, cs);
    }
    reveal(part_implies_whole);
}

/// **Such a split is exact if its result is cut in one run of each of `places` rows**: core's
/// statement for the partition.
pub proof fn lemma_sliced_closes<O: At<Slice, S> + At<Concat, C>, S, C>(
    x: SplitAxis,
    u: PartUseData,
    places: nat,
    w: nat,
    s: SlicedSplit,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        outputs_ok(x, u, places, w),
        s.out == one_run(x.cuts(places, w)),
        s.read_by(operator_semantics_of::<O>(x.ops@), u.den()),
        s.values_ok(operator_semantics_of::<O>(x.ops@), OpId(u.op as nat), u.den()),
        s.splits(),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(places, w),
    );
    lemma_axis_cuts(x, places, w);
    lemma_checked_runs(x.parts@, x.extent as nat);
    lemma_sliced_split(s, p, op, po);
    assert(po.parts.len() == c.n()) by {
        reveal(SlicedSplit::values_ok);
    }
    reveal(outputs_ok);
    lemma_join_puts::<O, C>(x, po.combine, places, w);
    lemma_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, places, w);
    lemma_takes_one_run(p, po.out_slices->Some_0, c);
    lemma_joins_one_run(p, po.combine, c);
    lemma_division_exact(p, op, po, s.out);
    lemma_row_defined(p, op, po);
    lemma_one_run(c);
    assert(divided(p, po, s.reads, s.out)) by {
        reveal(SlicedSplit::read_by);
        reveal(divided);
    }
    lemma_division_zero(p, po, u.axis.den(), s.reads, s.out, parts_den(u.parts@));
}

} // verus!
