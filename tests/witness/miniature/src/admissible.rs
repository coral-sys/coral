//! The miniature's certificate is admissible (`admissible_data`). The reference graph is well
//! formed (`model::lemma_b1_operator_graph_wf`); each rewrite is of a sub-0 node of the reference
//! graph and passes `rewrite_ok` (`model::lemma_b1_cert_shape`); and the miniature uses no slice
//! and no law, so the slice and law clauses hold trivially (below). The optimized graph's DAG shape
//! (`derive` of the reference graph and the certificate) is the one clause taken as a premise here;
//! `lemma_b1_admissible_given_optimized_graph` names it.
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use crate::model::*;
use vstd::prelude::*;

verus! {

/// **`mlp`'s partition reads no input sliced**: the reference graph's partition environment gives
/// `b1_part_ops()` for `mlp`'s matvec, whose input axes and input slices are all `None` (each part
/// reads both inputs whole).
proof fn lemma_b1_mlp_part_ops()
    ensures
        b1_reference_graph().nodes[b1_n_mlp()].op == b1_op_matvec(),
        (b1_reference_graph().laws.partition)(
            b1_op_matvec(),
            PartitionAxis::Reduction,
            b1_hid(),
            b1_mlp_parts(),
        ) == Some(b1_part_ops()),
        b1_part_ops().in_axes.len() == 2,
        b1_part_ops().in_axes[0] is None,
        b1_part_ops().in_axes[1] is None,
        b1_part_ops().in_slices.len() == 2,
        b1_part_ops().in_slices[0] is None,
        b1_part_ops().in_slices[1] is None,
{
    reveal(b1_node_of);
    lemma_b1_reference_graph_node(b1_n_mlp());
    lemma_b1_reference_graph_laws(LawId(0), IMap::empty(), b1_n_mlp());
}

/// **Slice lengths are exact for the miniature**: the norm's rewrite is a replication, and `mlp`'s
/// partition has extent 2 and reads no input sliced, so the divisibility clause has no case.
pub proof fn lemma_b1_slice_lens_exact()
    ensures
        slice_lens_exact(b1_reference_graph(), b1_cert()),
{
    lemma_b1_mlp_part_ops();
    assert forall|n: GraphNodeId| #[trigger]
        b1_cert().rewrites.contains_key(n) implies match b1_cert().rewrites[n] {
        Rewrite::Partition { axis, extent, parts } => extent > 0 && match (
        b1_reference_graph().laws.partition)(
            b1_reference_graph().nodes[n].op,
            axis,
            extent,
            parts,
        ) {
            Some(po) => forall|s: StepId, i: int, k: int|
                #![trigger po.in_axes[i], parts[k], src_len(b1_reference_graph(), n, s, i)]
                0 <= i < po.in_axes.len() && po.in_axes[i] is Some && 0 <= k < parts.len() && i
                    < b1_reference_graph().nodes[n].inputs.len() ==> ((src_len(
                    b1_reference_graph(),
                    n,
                    s,
                    i,
                ) * parts[k].len()) as int) % (extent as int) == 0,
            None => false,
        },
        _ => true,
    } by {
        lemma_b1_cert_rewrites(n);
        if n == b1_n_mlp() {
            let po = b1_part_ops();
            assert forall|s: StepId, i: int, k: int|
                #![trigger po.in_axes[i], b1_mlp_parts()[k], src_len(b1_reference_graph(), n, s, i)]
                0 <= i < po.in_axes.len() && po.in_axes[i] is Some && 0 <= k < b1_mlp_parts().len()
                    && i < b1_reference_graph().nodes[n].inputs.len() implies ((src_len(
                b1_reference_graph(),
                n,
                s,
                i,
            ) * b1_mlp_parts()[k].len()) as int) % (b1_hid() as int) == 0 by {
                assert(i == 0 || i == 1);
            }
        }
    }
}

/// **No consumer in the miniature reads a slice**: only `mlp` has partition operators, and they
/// slice neither input.
proof fn lemma_b1_no_slice_use(c: GraphNodeId, i: int, k: int, src: GraphNodeId, o: OpId)
    ensures
        !slice_use(b1_reference_graph(), b1_cert(), c, i, k, src, o),
{
    lemma_b1_mlp_part_ops();
    lemma_b1_cert_rewrites(c);
    if c == b1_n_mlp() {
        assert(partition_ops_of(b1_reference_graph(), b1_cert(), c) == Some(b1_part_ops()));
        assert(!sliced(b1_part_ops(), i));
    } else {
        assert(partition_ops_of(b1_reference_graph(), b1_cert(), c) is None);
    }
}

/// **Slice lengths agree** (vacuous on the miniature: no consumer reads a slice).
pub proof fn lemma_b1_slice_lens_agree()
    ensures
        slice_lens_agree(b1_reference_graph(), b1_cert()),
{
    assert forall|
        c1: GraphNodeId,
        i1: int,
        k1: int,
        c2: GraphNodeId,
        i2: int,
        k2: int,
        src: GraphNodeId,
        o: OpId,
    |
        #![trigger slice_use(b1_reference_graph(), b1_cert(), c1, i1, k1, src, o), slice_use(b1_reference_graph(), b1_cert(), c2, i2, k2, src, o)]
        slice_use(b1_reference_graph(), b1_cert(), c1, i1, k1, src, o) && slice_use(
            b1_reference_graph(),
            b1_cert(),
            c2,
            i2,
            k2,
            src,
            o,
        ) implies rewrite_of(b1_cert(), c1)->Partition_parts[k1].len() * rewrite_of(
        b1_cert(),
        c2,
    )->Partition_extent == rewrite_of(b1_cert(), c2)->Partition_parts[k2].len() * rewrite_of(
        b1_cert(),
        c1,
    )->Partition_extent by {
        lemma_b1_no_slice_use(c1, i1, k1, src, o);
    }
}

/// **Every law reads every input it replaces** (vacuous on the miniature: the certificate uses no
/// law).
pub proof fn lemma_b1_laws_cover()
    ensures
        laws_cover(b1_reference_graph(), b1_cert()),
{
    assert forall|b: GraphNodeId| #[trigger]
        law_of(b1_reference_graph(), b1_cert(), b) is Some implies law_covers(
        b,
        b1_reference_graph().nodes[b],
        law_of(b1_reference_graph(), b1_cert(), b)->Some_0.0,
    ) by {
        lemma_b1_cert_rewrites(b);
    }
}

/// **The miniature's certificate is admissible**, given the optimized graph's DAG shape
/// (`optimized_graph_seal` proves the shape and states this with no premise).
pub proof fn lemma_b1_admissible_given_optimized_graph()
    requires
        operator_graph_shape_ok(derive(b1_reference_graph(), b1_cert())),
    ensures
        admissible_data(b1_reference_graph(), b1_cert()),
{
    lemma_b1_operator_graph_wf();
    lemma_b1_cert_shape();
    lemma_b1_slice_lens_exact();
    lemma_b1_slice_lens_agree();
    lemma_b1_laws_cover();
}

} // verus!
