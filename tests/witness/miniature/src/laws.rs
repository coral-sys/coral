//! The miniature's law environment is checked (two premises of `policy_env_ok(b1_pe(eps))`):
//! `law_env_ok` holds because no law applies, and `partition_law_ok` holds for the one partition,
//! `matvec` over its reduction index into two parts (`mlp_part(0)`, `mlp_part(1)`) recombined by
//! `add`, which is exact at the miniature's width 2 (`b1_exact` defines these ops only there). No
//! slice ops, so the zero clause is empty.
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use crate::model::*;
use vstd::prelude::*;

verus! {

/// No law applies.
pub proof fn lemma_b1_law_env_ok(eps: real)
    ensures
        law_env_ok(b1_policy_eps(eps), b1_laws()),
{
    assert forall|law: LawId, nodes: IMap<GraphNodeId, GraphNode>, n: GraphNodeId| #[trigger]
        (b1_laws().apply)(law, nodes, n) is Some implies law_entry_ok(
        b1_policy_eps(eps),
        n,
        nodes[n],
        (b1_laws().apply)(law, nodes, n)->Some_0.0,
    ) by {
        assert((b1_laws().apply)(law, nodes, n) is None);
    }
}

/// A two-element dot product.
proof fn lemma_b1_dot2(a: Seq<real>, b: Seq<real>)
    requires
        a.len() == 2,
        b.len() == 2,
    ensures
        b1_dot(a, b) == a[0] * b[0] + a[1] * b[1],
{
    let a1 = a.drop_first();
    let b1 = b.drop_first();
    assert(a1.len() == 1 && b1.len() == 1 && a1[0] == a[1] && b1[0] == b[1]);
    assert(a1.drop_first().len() == 0);
    assert(b1_dot(a1.drop_first(), b1.drop_first()) == 0real);
    assert(b1_dot(a1, b1) == a1[0] * b1[0] + b1_dot(a1.drop_first(), b1.drop_first()));
}

/// Where `matvec` is defined (width 2), both parts are, and `add` over them is `matvec`.
proof fn lemma_b1_split(cs: Seq<Seq<Tensor>>)
    requires
        b1_exact(b1_op_matvec(), cs) is Some,
    ensures
        b1_exact(b1_op_mlp_part(0), cs) is Some,
        b1_exact(b1_op_mlp_part(1), cs) is Some,
        b1_exact(
            b1_op_add(),
            seq![
                seq![b1_exact(b1_op_mlp_part(0), cs)->Some_0],
                seq![b1_exact(b1_op_mlp_part(1), cs)->Some_0],
            ],
        ) == b1_exact(b1_op_matvec(), cs),
{
    reveal(b1_exact);
    reveal(b1_single_members);
    let x = cs[0][0];
    let w = cs[1][0];
    assert(x.len() == 2 && w.len() % 2 == 0);
    let n = w.len() / 2;
    let p0 = b1_matvec_part(x, w, 0)->Some_0;
    let p1 = b1_matvec_part(x, w, 1)->Some_0;
    assert(b1_exact(b1_op_mlp_part(0), cs) == b1_matvec_part(x, w, 0));
    assert(b1_exact(b1_op_mlp_part(1), cs) == b1_matvec_part(x, w, 1));
    let mv = b1_matvec(x, w)->Some_0;
    assert(p0.len() == n && p1.len() == n && mv.len() == n);
    let ins = seq![seq![p0], seq![p1]];
    assert(b1_single_members(ins, ins[0][0].len()));
    let sum = Seq::new(p0.len(), |i: int| p0[i] + p1[i]);
    assert(b1_exact(b1_op_add(), ins) == Some(sum));
    assert forall|o: int| 0 <= o < n implies sum[o] == mv[o] by {
        assert(0 <= o * 2 && o * 2 + 2 <= w.len());
        let row = w.subrange(o * 2, o * 2 + 2);
        lemma_b1_dot2(row, x);
        assert(row[0] == w[o * 2 + 0] && row[1] == w[o * 2 + 1]);
    }
    assert(sum =~= mv);
}

/// With two inputs, each part reads the inputs whole (no slices).
proof fn lemma_b1_part_ins(eps: real, cs: Seq<Seq<Tensor>>)
    requires
        cs.len() == 2,
    ensures
        part_inputs(b1_policy_eps(eps), b1_part_ops(), cs, 0) == cs,
        part_inputs(b1_policy_eps(eps), b1_part_ops(), cs, 1) == cs,
{
    let po = b1_part_ops();
    assert(po.in_slices.len() == 2 && po.in_slices[0] is None && po.in_slices[1] is None);
    assert(part_inputs(b1_policy_eps(eps), po, cs, 0) =~= cs);
    assert(part_inputs(b1_policy_eps(eps), po, cs, 1) =~= cs);
}

/// The parts' centers are the two part values.
proof fn lemma_b1_centers(eps: real, cs: Seq<Seq<Tensor>>)
    requires
        cs.len() == 2,
    ensures
        exact_part_results(b1_policy_eps(eps), b1_part_ops(), cs) == seq![
            seq![(b1_policy_eps(eps).exact)(b1_op_mlp_part(0), cs)->Some_0],
            seq![(b1_policy_eps(eps).exact)(b1_op_mlp_part(1), cs)->Some_0],
        ],
{
    let po = b1_part_ops();
    lemma_b1_part_ins(eps, cs);
    assert(po.parts.len() == 2 && po.parts[0] == b1_op_mlp_part(0) && po.parts[1] == b1_op_mlp_part(
        1,
    ));
    assert(exact_part_results(b1_policy_eps(eps), po, cs) =~= seq![
        seq![(b1_policy_eps(eps).exact)(b1_op_mlp_part(0), cs)->Some_0],
        seq![(b1_policy_eps(eps).exact)(b1_op_mlp_part(1), cs)->Some_0],
    ]);
}

/// The partition's body at one input tuple where `matvec` is defined: both parts are defined (no
/// slices) and `add` over them is `matvec`.
proof fn lemma_b1_exact_at(eps: real, cs: Seq<Seq<Tensor>>)
    requires
        (b1_policy_eps(eps).exact)(b1_op_matvec(), cs) is Some,
    ensures
        forall|k: int|
            0 <= k < b1_part_ops().parts.len() ==> slices_defined(
                b1_policy_eps(eps),
                b1_part_ops(),
                cs,
                k,
            ) && (#[trigger] (b1_policy_eps(eps).exact)(
                b1_part_ops().parts[k],
                part_inputs(b1_policy_eps(eps), b1_part_ops(), cs, k),
            )) is Some,
        (b1_policy_eps(eps).exact)(
            b1_part_ops().combine,
            exact_part_results(b1_policy_eps(eps), b1_part_ops(), cs),
        ) == (b1_policy_eps(eps).exact)(b1_op_matvec(), cs),
{
    reveal(b1_exact);
    let p = b1_policy_eps(eps);
    let po = b1_part_ops();
    lemma_b1_policy_fields(eps);
    assert(cs.len() == 2);
    lemma_b1_part_ins(eps, cs);
    lemma_b1_centers(eps, cs);
    lemma_b1_split(cs);
    assert(po.parts.len() == 2 && po.parts[0] == b1_op_mlp_part(0) && po.parts[1] == b1_op_mlp_part(
        1,
    ));
    assert(po.in_slices[0] is None && po.in_slices[1] is None && po.combine == b1_op_add());
    assert forall|k: int| 0 <= k < 2 implies slices_defined(p, po, cs, k) by {}
}

/// The one partition is exact.
proof fn lemma_b1_partition_exact(eps: real)
    ensures
        partition_exact(b1_policy_eps(eps), b1_op_matvec(), b1_part_ops()),
{
    assert(b1_part_ops().out_slices is None);
    assert forall|cs: Seq<Seq<Tensor>>| #[trigger]
        (b1_policy_eps(eps).exact)(b1_op_matvec(), cs) is Some implies {
        &&& forall|k: int|
            0 <= k < b1_part_ops().parts.len() ==> slices_defined(
                b1_policy_eps(eps),
                b1_part_ops(),
                cs,
                k,
            ) && (#[trigger] (b1_policy_eps(eps).exact)(
                b1_part_ops().parts[k],
                part_inputs(b1_policy_eps(eps), b1_part_ops(), cs, k),
            )) is Some
        &&& (b1_policy_eps(eps).exact)(
            b1_part_ops().combine,
            exact_part_results(b1_policy_eps(eps), b1_part_ops(), cs),
        ) == (b1_policy_eps(eps).exact)(b1_op_matvec(), cs)
        &&& b1_part_ops().out_slices is Some ==> forall|k: int|
            0 <= k < b1_part_ops().parts.len() ==> (#[trigger] (b1_policy_eps(eps).exact)(
                b1_part_ops().parts[k],
                part_inputs(b1_policy_eps(eps), b1_part_ops(), cs, k),
            )) == (b1_policy_eps(eps).exact)(
                b1_part_ops().out_slices->Some_0[k],
                seq![seq![(b1_policy_eps(eps).exact)(b1_op_matvec(), cs)->Some_0]],
            )
    } by {
        lemma_b1_exact_at(eps, cs);
    }
}

/// Where part 0 is defined, `matvec` is (the same shape conditions).
proof fn lemma_b1_defined_at(eps: real, cs: Seq<Seq<Tensor>>)
    requires
        (b1_policy_eps(eps).exact)(
            b1_part_ops().parts[0],
            part_inputs(b1_policy_eps(eps), b1_part_ops(), cs, 0),
        ) is Some,
    ensures
        (b1_policy_eps(eps).exact)(b1_op_matvec(), cs) is Some,
{
    reveal(b1_exact);
    let p = b1_policy_eps(eps);
    let po = b1_part_ops();
    lemma_b1_policy_fields(eps);
    assert(po.parts[0] == b1_op_mlp_part(0));
    let pi = part_inputs(p, po, cs, 0);
    assert(pi.len() == cs.len());
    assert(b1_exact(b1_op_mlp_part(0), pi) is Some);
    assert(cs.len() == 2);
    assert(po.in_slices[0] is None && po.in_slices[1] is None);
    assert(pi =~= cs);
}

/// The one partition is defined: where both parts are, so is `matvec`.
proof fn lemma_b1_partition_defined(eps: real)
    ensures
        partition_defined(b1_policy_eps(eps), b1_op_matvec(), b1_part_ops()),
{
    assert(b1_part_ops().parts.len() == 2);
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (b1_policy_eps(eps).exact)(b1_op_matvec(), cs)]
        (forall|k: int|
            0 <= k < b1_part_ops().parts.len() ==> slices_defined(
                b1_policy_eps(eps),
                b1_part_ops(),
                cs,
                k,
            ) && (#[trigger] (b1_policy_eps(eps).exact)(
                b1_part_ops().parts[k],
                part_inputs(b1_policy_eps(eps), b1_part_ops(), cs, k),
            )) is Some) implies (b1_policy_eps(eps).exact)(b1_op_matvec(), cs) is Some by {
        assert((b1_policy_eps(eps).exact)(
            b1_part_ops().parts[0],
            part_inputs(b1_policy_eps(eps), b1_part_ops(), cs, 0),
        ) is Some);
        lemma_b1_defined_at(eps, cs);
    }
}

/// The one partition is exact and defined (no slices, so no zero clause).
pub proof fn lemma_b1_partition_law_ok(eps: real)
    ensures
        partition_law_ok(b1_policy_eps(eps), b1_laws()),
{
    lemma_b1_partition_exact(eps);
    lemma_b1_partition_defined(eps);
    assert forall|op: OpId, axis: PartitionAxis, extent: nat, parts: Seq<ISet<nat>>| #[trigger]
        (b1_laws().partition)(op, axis, extent, parts) is Some && parts_cover(
            extent,
            parts,
        ) implies {
        &&& partition_exact(
            b1_policy_eps(eps),
            op,
            (b1_laws().partition)(op, axis, extent, parts)->Some_0,
        )
        &&& partition_defined(
            b1_policy_eps(eps),
            op,
            (b1_laws().partition)(op, axis, extent, parts)->Some_0,
        )
    } by {
        assert(op == b1_op_matvec());
        assert((b1_laws().partition)(op, axis, extent, parts) == Some(b1_part_ops()));
    }
}

} // verus!
