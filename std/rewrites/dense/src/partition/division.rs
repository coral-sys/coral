//! Core's exactness and zero clauses for an output split, whichever numbers a part holds (the third
//! clause, definedness, is `lemma_row_defined` in `cuts`). A [`Division`] has the lengths of
//! [`Cuts`], and a function that says which numbers part `k` takes. A split whose inputs are cut in
//! different ways, such as one by heads and one by sections, has one division for each input.
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
use crate::partition::cuts::Cuts;
#[cfg(verus_keep_ghost)]
use crate::partition::split::lemma_slice_len;
#[cfg(verus_keep_ghost)]
use coral_math::partition::{lemma_parts_are_runs, parts_are_runs};
#[cfg(verus_keep_ghost)]
use coral_math::runs::lemma_swap;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::single;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::{slice_len, PartitionAxis};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpId, PartitionOps};
use vstd::prelude::*;

verus! {

/// How a value is cut into parts.
pub ghost struct Division {
    /// The lengths: the rows, the units and the bounds of each part.
    pub at: Cuts,
    /// Part `k` of a value of that length.
    pub cut: spec_fn(Tensor, int) -> Tensor,
}

impl Division {
    /// The value's length.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn len(self) -> nat {
        self.at.rows * self.at.width()
    }

    /// Part `k`'s length.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn part_len(self, k: int) -> nat {
        self.at.rows * self.at.part_width(k)
    }

    /// A part of zeros is zeros.
    #[verifier::opaque]
    pub open spec fn keeps_zeros(self) -> bool {
        forall|k: int|
            0 <= k < self.at.n() ==> #[trigger] (self.cut)(zero_tensor(self.len()), k)
                == zero_tensor(self.part_len(k))
    }

    /// The bounds are runs of the axis, and a part of zeros is zeros.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn wf(self) -> bool {
        self.at.wf() && self.keeps_zeros()
    }
}

/// The ops take the parts, in order, and have no value for a tensor of another length.
#[verifier::opaque]
pub open spec fn takes_parts(p: OperatorSemantics, ops: Seq<OpId>, d: Division) -> bool {
    ops.len() == d.at.n() && forall|k: int, t: Tensor|
        0 <= k < ops.len() ==> #[trigger] (p.exact)(ops[k], seq![seq![t]]) == if t.len()
            == d.len() {
            Some((d.cut)(t, k))
        } else {
            None
        }
}

/// Op `o` puts the parts of any value back together.
#[verifier::opaque]
pub open spec fn puts_back(p: OperatorSemantics, o: OpId, d: Division) -> bool {
    forall|t: Tensor, ins: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(o, ins), t.len()]
        t.len() == d.len() && single(ins, d.at.n()) && (forall|k: int|
            0 <= k < d.at.n() ==> (#[trigger] ins[k])[0] == (d.cut)(t, k)) ==> (p.exact)(o, ins)
            == Some(t)
}

/// What the split of an op must prove at inputs `cs`, where the op's value is `y`: part `k`'s value
/// is part `k` of `y`.
#[verifier::opaque]
pub open spec fn parts_at(
    p: OperatorSemantics,
    po: PartitionOps,
    d: Division,
    cs: Seq<Seq<Tensor>>,
    y: Tensor,
) -> bool {
    y.len() == d.len() && forall|k: int|
        0 <= k < po.parts.len() ==> #[trigger] part_defined(p, po, cs, k) && part_value(
            p,
            po,
            cs,
            k,
        ) == (d.cut)(y, k)
}

/// `parts_at` wherever `op` is defined.
#[verifier::opaque]
pub open spec fn parts_are_of(
    p: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    d: Division,
) -> bool {
    forall|cs: Seq<Seq<Tensor>>| #[trigger]
        (p.exact)(op, cs) is Some ==> parts_at(p, po, d, cs, (p.exact)(op, cs)->Some_0)
}

/// What a part reads of an input that is read sliced: its part of the one member, or nothing if the
/// input has no member.
pub proof fn lemma_part_takes(
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    k: int,
    i: int,
    d: Division,
)
    requires
        0 <= i < cs.len() && cs.len() == po.in_slices.len(),
        0 <= k < d.at.n(),
        po.in_slices[i] matches Some(ops) && takes_parts(p, ops, d),
    ensures
        part_inputs(p, po, cs, k)[i].len() == cs[i].len(),
        cs[i].len() == 1 ==> (cs[i][0].len() == d.len() <==> (p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][0]]],
        ) is Some),
        cs[i].len() == 1 && cs[i][0].len() == d.len() ==> part_inputs(p, po, cs, k)[i] == seq![
            (d.cut)(cs[i][0], k),
        ],
        cs[i].len() == 0 ==> part_inputs(p, po, cs, k)[i] == cs[i],
{
    reveal(takes_parts);
    let ops = po.in_slices[i]->Some_0;
    if cs[i].len() == 1 {
        let t = cs[i][0];
        assert((p.exact)(ops[k], seq![seq![t]]) == if t.len() == d.len() {
            Some((d.cut)(t, k))
        } else {
            None
        });
        if t.len() == d.len() {
            assert(part_inputs(p, po, cs, k)[i] =~= seq![(d.cut)(t, k)]);
        }
    }
    if cs[i].len() == 0 {
        assert(part_inputs(p, po, cs, k)[i] =~= cs[i]);
    }
}

/// The parts of a value, put back together by `combine`, are the value.
proof fn lemma_parts_combine(
    p: OperatorSemantics,
    po: PartitionOps,
    d: Division,
    cs: Seq<Seq<Tensor>>,
    y: Tensor,
)
    requires
        po.parts.len() == d.at.n(),
        parts_at(p, po, d, cs, y),
        puts_back(p, po.combine, d),
    ensures
        (p.exact)(po.combine, exact_part_results(p, po, cs)) == Some(y),
{
    reveal(parts_at);
    reveal(single);
    let pc = exact_part_results(p, po, cs);
    assert forall|k: int| 0 <= k < d.at.n() implies (#[trigger] pc[k]).len() == 1 && pc[k][0] == (
    d.cut)(y, k) by {
        assert(part_defined(p, po, cs, k));
        assert(pc[k][0] == part_value(p, po, cs, k));
    }
    assert(single(pc, d.at.n()));
    reveal(puts_back);
    assert(y.len() == d.len());
}

/// **Core's exactness clause for an output split.**
pub proof fn lemma_division_exact(p: OperatorSemantics, op: OpId, po: PartitionOps, d: Division)
    requires
        po.parts.len() == d.at.n(),
        parts_are_of(p, op, po, d),
        puts_back(p, po.combine, d),
        po.out_slices matches Some(outs) && takes_parts(p, outs, d),
    ensures
        partition_exact(p, op, po),
{
    reveal(partition_exact);
    let outs = po.out_slices->Some_0;
    assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies {
        &&& forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) is Some
        &&& (p.exact)(po.combine, exact_part_results(p, po, cs)) == (p.exact)(op, cs)
        &&& forall|k: int|
            0 <= k < po.parts.len() ==> (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) == (p.exact)(outs[k], seq![seq![(p.exact)(op, cs)->Some_0]])
    } by {
        let y = (p.exact)(op, cs)->Some_0;
        assert(parts_at(p, po, d, cs, y)) by {
            reveal(parts_are_of);
        }
        lemma_parts_combine(p, po, d, cs, y);
        reveal(parts_at);
        assert forall|k: int| 0 <= k < po.parts.len() implies slices_defined(p, po, cs, k) && (
        #[trigger] (p.exact)(po.parts[k], part_inputs(p, po, cs, k))) is Some && (p.exact)(
            po.parts[k],
            part_inputs(p, po, cs, k),
        ) == (p.exact)(outs[k], seq![seq![y]]) by {
            assert(part_defined(p, po, cs, k));
            assert((p.exact)(outs[k], seq![seq![y]]) == Some((d.cut)(y, k))) by {
                reveal(takes_parts);
            }
        }
    }
}

/// Every input that is read sliced is read by its division `ds[i]`, and the output by `out`, all
/// over the axis of `out`.
#[verifier::opaque]
pub open spec fn divided(
    p: OperatorSemantics,
    po: PartitionOps,
    ds: Seq<Division>,
    out: Division,
) -> bool {
    &&& ds.len() == po.in_slices.len()
    &&& forall|i: int|
        #![trigger ds[i]]
        0 <= i < ds.len() && po.in_slices[i] is Some ==> ds[i].wf() && ds[i].at.b == out.at.b
            && takes_parts(p, po.in_slices[i]->Some_0, ds[i])
    &&& out.wf()
    &&& po.out_slices is Some ==> takes_parts(p, po.out_slices->Some_0, out)
}

/// One slice op meets core's `slice_zero` at every length.
proof fn lemma_part_zero(
    p: OperatorSemantics,
    ops: Seq<OpId>,
    d: Division,
    parts: Seq<ISet<nat>>,
    k: int,
    n: nat,
)
    requires
        d.wf(),
        takes_parts(p, ops, d),
        parts_are_runs(parts, d.at.b),
        parts.len() == d.at.n(),
        0 <= k < parts.len(),
    ensures
        slice_zero(p, ops[k], n, slice_len(n, d.at.extent(), parts, k)),
{
    reveal(Division::keeps_zeros);
    reveal(takes_parts);
    let (c, z) = (d.at, zero_tensor(n));
    let (e, rows, w) = (c.extent(), c.rows, c.w);
    let m = (c.b[k + 1] - c.b[k]) as nat;
    assert((p.exact)(ops[k], seq![seq![z]]) == if z.len() == d.len() {
        Some((d.cut)(z, k))
    } else {
        None
    });
    lemma_parts_are_runs(parts, c.b);
    lemma_cut_bounds(c, k);
    lemma_slice_len(e, rows * w, parts, k, c.b[k], c.b[k + 1]);
    lemma_swap(e, rows, w);
    lemma_swap(m, rows, w);
    if z.len() == d.len() {
        assert((d.cut)(zero_tensor(d.len()), k) == zero_tensor(d.part_len(k)));
    }
}

/// **Core's zero clause** from the slices' facts.
pub proof fn lemma_division_zero(
    p: OperatorSemantics,
    po: PartitionOps,
    axis: PartitionAxis,
    ds: Seq<Division>,
    out: Division,
    parts: Seq<ISet<nat>>,
)
    requires
        divided(p, po, ds, out),
        parts_are_runs(parts, out.at.b),
        parts.len() == out.at.n(),
        po.out_slices is Some ==> axis is Output,
    ensures
        partition_zero(p, po, axis, out.at.extent(), parts),
{
    reveal(partition_zero);
    reveal(divided);
    let extent = out.at.extent();
    assert forall|i: int, k: int, n: nat|
        #![trigger (p.exact)(po.in_slices[i]->Some_0[k], seq![seq![zero_tensor(n)]])]
        0 <= i < po.in_slices.len() && po.in_slices[i] is Some && 0 <= k
            < parts.len() implies slice_zero(
        p,
        po.in_slices[i]->Some_0[k],
        n,
        slice_len(n, extent, parts, k),
    ) by {
        assert(ds[i].at.b == out.at.b);
        lemma_part_zero(p, po.in_slices[i]->Some_0, ds[i], parts, k, n);
    }
    assert forall|k: int, n: nat|
        #![trigger (p.exact)(po.out_slices->Some_0[k], seq![seq![zero_tensor(n)]])]
        po.out_slices is Some && 0 <= k < parts.len() implies slice_zero(
        p,
        po.out_slices->Some_0[k],
        n,
        slice_len(n, extent, parts, k),
    ) by {
        lemma_part_zero(p, po.out_slices->Some_0, out, parts, k, n);
    }
}

} // verus!
