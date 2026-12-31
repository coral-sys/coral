//! A split node's rewrite: `check_partition` gives the core's `rewrite_ok` for it.
//!
//! The split covers its extent with one ascending interval a part, and the parts table lists for it
//! one part operation a part, a combine, and slice operations for the inputs and the output it
//! reads in slices. None of those operations is a leaf. How long the slices are is checked for the
//! whole certificate at once (`slice_lens`).
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use crate::model_graph::*;
use coral_graph_ir::parts::*;
use coral_graph_ir::refusal::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

fn refuse_at(cause: &'static str, n: usize, value: u64) -> (r: GraphRefusal) {
    refuse_node(cause, Some(NodeIx(n as u64)), value)
}

// ---------------------------------------------------------------- Kinds
/// Operation `op` is one that a rewrite may replace or bring: it has a kind, and is no leaf and no
/// decision.
pub(crate) fn computed(g: &GraphData, op: u64) -> (r: bool)
    ensures
        r == computed_kind(g.den(), OpId(op as nat)),
{
    proof {
        reveal(GraphData::den);
    }
    op < g.kinds.len() as u64 && matches!(g.kinds[op as usize], OpKindData::Continuous)
}

// ---------------------------------------------------------------- Partition
/// Slice operations, if there are any: `n` of them, each continuous.
fn slice_ops_pass(g: &GraphData, slices: &Option<OpListData>, n: usize) -> (r: bool)
    ensures
        r ==> slice_ops_listed(g.den(), opt_ops(*slices), n as nat),
{
    proof {
        reveal(slice_ops_listed);
    }
    match slices {
        None => true,
        Some(list) => {
            let ops = &list.ops;
            if ops.len() != n {
                return false;
            }
            let mut k: usize = 0;
            while k < n
                invariant
                    k <= n,
                    ops@.len() == n,
                    forall|j: int|
                        0 <= j < k ==> computed_kind(g.den(), OpId(#[trigger] ops@[j] as nat)),
                decreases n - k,
            {
                if !computed(g, ops[k]) {
                    return false;
                }
                k += 1;
            }
            proof {
                let os = ops_den(ops@);
                assert forall|j: int| 0 <= j < n implies g.den().kinds.contains_key(
                    #[trigger] os[j],
                ) && g.den().kinds[os[j]] is Continuous by {
                    assert(os[j] == OpId(ops@[j] as nat));
                    assert(computed_kind(g.den(), OpId(ops@[j] as nat)));
                }
            }
            true
        },
    }
}

/// The operations a parts table entry lists meet `part_ops_listed`'s conditions, for a node of
/// `arity` inputs in `n` parts.
spec fn entry_ops_ok(
    g1: OperatorGraph,
    po: PartitionOps,
    axis: PartitionAxis,
    n: nat,
    arity: nat,
) -> bool {
    &&& po.parts.len() == n
    &&& po.in_axes.len() == arity
    &&& po.in_slices.len() == arity
    &&& forall|i: int|
        #![trigger po.in_axes[i]]
        0 <= i < arity ==> (po.in_axes[i] is Some <==> po.in_slices[i] is Some) && slice_ops_listed(
            g1,
            po.in_slices[i],
            n,
        )
    &&& (po.out_slices is Some <==> axis is Output) && slice_ops_listed(g1, po.out_slices, n)
    &&& computed_kind(g1, po.combine)
    &&& forall|k: int| 0 <= k < n ==> computed_kind(g1, #[trigger] po.parts[k])
}

fn check_entry_ops(
    g: &GraphData,
    b: usize,
    e: &PartUseData,
    axis: &AxisData,
    n: usize,
    arity: usize,
) -> (r: Result<(), GraphRefusal>)
    ensures
        r is Ok ==> entry_ops_ok(g.den(), e.den(), axis.den(), n as nat, arity as nat),
{
    let ghost po = e.den();
    if e.ops.len() != n {
        return Err(
            refuse_at(
                "split lists another number of part operations than parts",
                b,
                e.ops.len() as u64,
            ),
        );
    }
    if e.in_axes.len() != arity || e.in_slices.len() != arity {
        return Err(
            refuse_at(
                "split lists another number of inputs than the node has",
                b,
                e.in_axes.len() as u64,
            ),
        );
    }
    let mut i: usize = 0;
    while i < arity
        invariant
            i <= arity,
            e.in_axes@.len() == arity,
            e.in_slices@.len() == arity,
            po == e.den(),
            forall|i2: int|
                #![trigger po.in_axes[i2]]
                0 <= i2 < i ==> (po.in_axes[i2] is Some <==> po.in_slices[i2] is Some)
                    && slice_ops_listed(g.den(), po.in_slices[i2], n as nat),
        decreases arity - i,
    {
        if e.in_axes[i].is_some() != e.in_slices[i].is_some() {
            return Err(
                refuse_at("sliced input without both an axis and slice operations", b, i as u64),
            );
        }
        if !slice_ops_pass(g, &e.in_slices[i], n) {
            return Err(
                refuse_at(
                    "input's slice operations are not one continuous operation a part",
                    b,
                    i as u64,
                ),
            );
        }
        proof {
            assert(po.in_axes[i as int] == opt_axis(e.in_axes@[i as int]));
            assert(po.in_slices[i as int] == opt_ops(e.in_slices@[i as int]));
        }
        i += 1;
    }
    if e.out_slices.is_some() != matches!(axis, AxisData::Output) {
        return Err(
            refuse_at(
                "output slice operations go with a split along the output, and only with it",
                b,
                0,
            ),
        );
    }
    if !slice_ops_pass(g, &e.out_slices, n) {
        return Err(
            refuse_at("output's slice operations are not one continuous operation a part", b, 0),
        );
    }
    if !computed(g, e.combine) {
        return Err(
            refuse_at("combine operation is a leaf, a decision or has no kind", b, e.combine),
        );
    }
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n,
            e.ops@.len() == n,
            po == e.den(),
            forall|k2: int| 0 <= k2 < k ==> computed_kind(g.den(), #[trigger] po.parts[k2]),
        decreases n - k,
    {
        if !computed(g, e.ops[k]) {
            return Err(
                refuse_at("part operation is a leaf, a decision or has no kind", b, e.ops[k]),
            );
        }
        proof {
            assert(po.parts[k as int] == OpId(e.ops@[k as int] as nat));
        }
        k += 1;
    }
    Ok(())
}

/// Use `h` of the parts table is the one the core looks up for node `b`'s split, whose parts are in
/// canonical form.
// verus-lint: allow(no-new-open-spec): the core lookup's answer for a split, unfolded by the lens check that reads the table
pub open spec fn split_use(
    g: GraphData,
    b: int,
    axis: PartitionAxis,
    extent: u64,
    parts: Seq<IntervalsData>,
    h: int,
) -> bool {
    &&& parts_canonical(parts, extent as int)
    &&& 0 <= h < g.parts@.len()
    &&& (g.den().laws.partition)(OpId(g.nodes@[b].op as nat), axis, extent as nat, parts_den(parts))
        == Some(g.parts@[h].den())
}

/// `a` turns of a loop that each cost up to `b`.
fn count_product(steps: &mut u64, a: usize, b: usize) {
    match (a as u64).checked_mul(b as u64) {
        Some(n) => count(steps, n),
        None => count(steps, u64::MAX),
    }
}

/// Node `b` is split. `Ok` holds the parts table's use for it.
pub fn check_partition(
    g: &GraphData,
    b: usize,
    axis: &AxisData,
    extent: u64,
    parts: &[IntervalsData],
    steps: &mut u64,
) -> (r: Result<usize, GraphRefusal>)
    requires
        b < g.nodes@.len(),
        partition_table_canonical(g.parts@),
    ensures
        r is Ok ==> rewrite_ok(
            g.den(),
            reference_node_id(b as u64),
            Rewrite::Partition {
                axis: axis.den(),
                extent: extent as nat,
                parts: parts_den(parts@),
            },
        ),
        r matches Ok(h) ==> split_use(*g, b as int, axis.den(), extent, parts@, h as int),
{
    proof {
        reveal(GraphData::den);
        reveal(laws_den);
        reveal(rewrite_ok);
        reveal(part_ops_listed);
        reveal(parts_canonical);
    }
    let ghost g1 = g.den();
    let ghost id = reference_node_id(b as u64);
    let op = g.nodes[b].op;
    let arity = g.nodes[b].inputs.len();
    // The part list is walked for the part operations and the output slices, and once more for each
    // sliced input.
    count_product(steps, arity.saturating_add(2), parts.len());
    if !check_parts_canonical(parts, extent, steps) {
        return Err(
            refuse_at(
                "split's parts are not one ascending interval each that cover the extent",
                b,
                extent,
            ),
        );
    }
    if !computed(g, op) {
        return Err(refuse_at("split of a client input, a weight or a decision", b, op));
    }
    proof {
        lemma_canon_cover(parts@, extent as int);
        assert(g1.nodes[id] == g.nodes@[b as int].den());
        assert(g1.nodes[id].op == OpId(op as nat));
        assert(g1.nodes[id].inputs.len() == arity);
    }
    match part_lookup(g.parts.as_slice(), op, axis, extent, parts, steps) {
        None => Err(refuse_at("parts table has no entry for the split", b, op)),
        Some(h) => {
            check_entry_ops(g, b, &g.parts[h], axis, parts.len(), arity)?;
            proof {
                let key = (OpId(op as nat), axis.den(), extent as nat, parts_den(parts@));
                assert((g1.laws.partition)(
                    OpId(op as nat),
                    axis.den(),
                    extent as nat,
                    parts_den(parts@),
                ) == find(partition_table(g.parts@), key, partition_table(g.parts@).len()));
                assert(parts_den(parts@).len() == parts@.len());
            }
            Ok(h)
        },
    }
}

} // verus!
