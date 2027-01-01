//! Proofs about what `coral_spec::{model::eval, optimization::preservation}` defines, and what only
//! they name.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

pub mod expand_lemmas;
pub(crate) mod derive_proof;
mod group_examples;
mod law_examples;
mod open_choices;

#[cfg(verus_keep_ghost)]
pub use derive_proof::exact::{
    lemma_filter_from, lemma_filter_same, lemma_group_member, lemma_input_smaller, lemma_lands,
    lemma_lone_whole, lemma_ranked_each, lemma_reads_group, lemma_turn_alone, lemma_turn_late,
    turn, value_definition_rank,
};

verus! {

/// `ext_pos` finds `inp` exactly when some input of `node` is `inp`, and then at an in-range
/// position holding it.
pub proof fn lemma_ext_pos(node: GraphNode, inp: Input)
    ensures
        ext_pos(node, inp) is Some <==> exists|pos: int|
            0 <= pos < node.inputs.len() && node.inputs[pos] == inp,
        ext_pos(node, inp) is Some ==> {
            let pos = ext_pos(node, inp)->Some_0;
            0 <= pos < node.inputs.len() && node.inputs[pos] == inp
        },
{
    node.inputs.index_of_first_ensures(inp);
}

/// The length slice use `(c, k)` gives a slice of a value of `full` elements (`expand_len`'s slice
/// case, at that use).
pub open spec fn slice_use_len(cert: RewriteCert, c: GraphNodeId, k: int, full: nat) -> nat {
    match rewrite_of(cert, c) {
        Rewrite::Partition { extent, parts, .. } => if extent == 0 || k >= parts.len() {
            full
        } else {
            full * parts[k].len() / extent
        },
        _ => full,
    }
}

/// Equal ratios give equal floored lengths: `p1 / e1 == p2 / e2` gives
/// `full * p1 / e1 == full * p2 / e2`.
proof fn lemma_ratio_floor(full: int, p1: int, e1: int, p2: int, e2: int)
    requires
        0 <= full && 0 <= p1 && 0 <= p2 && 0 < e1 && 0 < e2,
        p1 * e2 == p2 * e1,
    ensures
        full * p1 / e1 == full * p2 / e2,
{
    vstd::arithmetic::mul::lemma_mul_nonnegative(full, p1);
    vstd::arithmetic::mul::lemma_mul_nonnegative(full, p2);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish_quotient(e2, full * p1, e1);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish_quotient(e1, full * p2, e2);
    vstd::arithmetic::mul::lemma_mul_is_associative(e2, full, p1);
    vstd::arithmetic::mul::lemma_mul_is_associative(e1, full, p2);
    vstd::arithmetic::mul::lemma_mul_is_commutative(e2, full);
    vstd::arithmetic::mul::lemma_mul_is_commutative(e1, full);
    vstd::arithmetic::mul::lemma_mul_is_associative(full, e2, p1);
    vstd::arithmetic::mul::lemma_mul_is_associative(full, e1, p2);
    vstd::arithmetic::mul::lemma_mul_is_commutative(e2, p1);
    vstd::arithmetic::mul::lemma_mul_is_commutative(e1, p2);
    vstd::arithmetic::mul::lemma_mul_is_commutative(e2, e1);
    assert(e2 * (full * p1) == full * (p1 * e2));
    assert(e1 * (full * p2) == full * (p2 * e1));
}

/// A consumer that reads slice op `o` of `s` is partitioned with `extent > 0` and `k` names one of
/// its parts.
proof fn lemma_slice_use_facts(
    g1: OperatorGraph,
    cert: RewriteCert,
    c: GraphNodeId,
    i: int,
    k: int,
    s: GraphNodeId,
    o: OpId,
)
    requires
        forall|n: GraphNodeId| #[trigger]
            cert.rewrites.contains_key(n) ==> g1.nodes.contains_key(n) && n.sub == 0 && rewrite_ok(
                g1,
                n,
                cert.rewrites[n],
            ),
        slice_lens_exact(g1, cert),
        slice_use(g1, cert, c, i, k, s, o),
    ensures
        rewrite_of(cert, c) is Partition,
        rewrite_of(cert, c)->Partition_extent > 0,
        0 <= k < rewrite_of(cert, c)->Partition_parts.len(),
{
    assert(partition_ops_of(g1, cert, c) is Some);
    assert(rewrite_of(cert, c) is Partition);
    assert(cert.rewrites.contains_key(c));
    let r = cert.rewrites[c];
    assert(rewrite_ok(g1, c, r));
    let po = partition_ops_of(g1, cert, c)->Some_0;
    assert(part_ops_listed(
        g1,
        g1.nodes[c].op,
        r->Partition_axis,
        r->Partition_extent,
        r->Partition_parts,
        g1.nodes[c].inputs.len(),
    ));
    assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
    assert(slice_ops_listed(g1, po.in_slices[i], r->Partition_parts.len()));
}

/// **`expand_len` does not depend on which consumer its `choose` picks**: at every consumer triple
/// that reads the slice op of a slice node, it equals that triple's length. (Under
/// `admissible_data`: its rewrite checks, `slice_lens_exact` and `slice_lens_agree`.)
pub proof fn lemma_expand_len_any(
    g1: OperatorGraph,
    cert: RewriteCert,
    id: ValueId,
    c: GraphNodeId,
    i: int,
    k: int,
)
    requires
        forall|n: GraphNodeId| #[trigger]
            cert.rewrites.contains_key(n) ==> g1.nodes.contains_key(n) && n.sub == 0 && rewrite_ok(
                g1,
                n,
                cert.rewrites[n],
            ),
        slice_lens_exact(g1, cert),
        slice_lens_agree(g1, cert),
        id.node.sub > rewrite_sub_count(cert, base_id(id.node)),
        slice_use(
            g1,
            cert,
            c,
            i,
            k,
            base_id(id.node),
            slice_op_of(cert, base_id(id.node), id.node),
        ),
    ensures
        expand_len(g1, cert, id) == slice_use_len(
            cert,
            c,
            k,
            (g1.lens)(ValueId { step: id.step, node: base_id(id.node) }),
        ),
{
    reveal(expand_len);
    let b = base_id(id.node);
    let o = slice_op_of(cert, b, id.node);
    let full = (g1.lens)(ValueId { step: id.step, node: b });
    assert(slice_wanted(g1, cert, b, o));
    let (c0, i0, k0) = choose|c0: GraphNodeId, i0: int, k0: int|
        slice_use(g1, cert, c0, i0, k0, b, o);
    lemma_slice_use_facts(g1, cert, c0, i0, k0, b, o);
    lemma_slice_use_facts(g1, cert, c, i, k, b, o);
    assert(expand_len(g1, cert, id) == slice_use_len(cert, c0, k0, full));
    let (r0, r) = (rewrite_of(cert, c0), rewrite_of(cert, c));
    assert(r0->Partition_parts[k0].len() * r->Partition_extent == r->Partition_parts[k].len()
        * r0->Partition_extent);
    lemma_ratio_floor(
        full as int,
        r0->Partition_parts[k0].len() as int,
        r0->Partition_extent as int,
        r->Partition_parts[k].len() as int,
        r->Partition_extent as int,
    );
}

/// The control: without `slice_lens_agree`, two consumers of one slice op can give different
/// lengths, and then `expand_len` equals at most one of them (so the lemma's premise is needed).
pub proof fn lemma_expand_len_disagree(
    g1: OperatorGraph,
    cert: RewriteCert,
    id: ValueId,
    c1: GraphNodeId,
    k1: int,
    c2: GraphNodeId,
    k2: int,
)
    requires
        slice_use_len(cert, c1, k1, (g1.lens)(ValueId { step: id.step, node: base_id(id.node) }))
            != slice_use_len(
            cert,
            c2,
            k2,
            (g1.lens)(ValueId { step: id.step, node: base_id(id.node) }),
        ),
    ensures
        !(expand_len(g1, cert, id) == slice_use_len(
            cert,
            c1,
            k1,
            (g1.lens)(ValueId { step: id.step, node: base_id(id.node) }),
        ) && expand_len(g1, cert, id) == slice_use_len(
            cert,
            c2,
            k2,
            (g1.lens)(ValueId { step: id.step, node: base_id(id.node) }),
        )),
{
}

/// The certificate is admissible for the reference graph under policy `p` (what `seal` needs).
pub open spec fn certificate_admissible(
    g1: OperatorGraph,
    cert: RewriteCert,
    p: OperatorSemantics,
) -> bool {
    &&& admissible_data(g1, cert)
    &&& policy_ok(p, g1.laws)
}

/// `partition_exact` for a node of `arity` inputs: said of input lists of that length alone, since
/// past it a partition names no slices.
#[verifier::opaque]
pub open spec fn parts_exact(p: OperatorSemantics, op: OpId, po: PartitionOps, arity: nat) -> bool {
    forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op, cs)]
        cs.len() == arity && (p.exact)(op, cs) is Some ==> {
            &&& forall|k: int|
                0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                    po.parts[k],
                    part_inputs(p, po, cs, k),
                )) is Some
            &&& (p.exact)(po.combine, exact_part_results(p, po, cs)) == (p.exact)(op, cs)
            &&& po.out_slices is Some ==> forall|k: int|
                0 <= k < po.parts.len() ==> (#[trigger] (p.exact)(
                    po.parts[k],
                    part_inputs(p, po, cs, k),
                )) == (p.exact)(po.out_slices->Some_0[k], seq![seq![(p.exact)(op, cs)->Some_0]])
        }
}

/// `partition_defined` for a node of `arity` inputs.
#[verifier::opaque]
pub open spec fn parts_defined(
    p: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    arity: nat,
) -> bool {
    forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op, cs)]
        cs.len() == arity && (forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) is Some) ==> (p.exact)(op, cs) is Some
}

/// The partitions that `cert` makes of the reference graph's nodes are right under `p`: exact,
/// defined where their parts are, and zero on zeros.
#[verifier::opaque]
pub open spec fn partitions_right(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
) -> bool {
    forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) ==> match cert.rewrites[n] {
            Rewrite::Partition { axis, extent, parts } => (g1.laws.partition)(
                g1.nodes[n].op,
                axis,
                extent,
                parts,
            ) matches Some(po) ==> {
                &&& parts_exact(p, g1.nodes[n].op, po, g1.nodes[n].inputs.len())
                &&& parts_defined(p, g1.nodes[n].op, po, g1.nodes[n].inputs.len())
                &&& partition_zero(p, po, axis, extent, parts)
            },
            _ => true,
        }
}

/// The laws that `cert` applies to the reference graph's nodes are right under `p`
/// (`law_entry_ok`).
#[verifier::opaque]
pub open spec fn laws_right(p: OperatorSemantics, g1: OperatorGraph, cert: RewriteCert) -> bool {
    forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) ==> match cert.rewrites[n] {
            Rewrite::ProvedLaw { law, .. } => (g1.laws.apply)(law, g1.nodes, n) matches Some(r)
                ==> law_entry_ok(p, n, g1.nodes[n], r.0),
            _ => true,
        }
}

/// Laws and partitions that are right everywhere are right where a certificate uses them.
pub proof fn lemma_right_where_used(p: OperatorSemantics, g1: OperatorGraph, cert: RewriteCert)
    requires
        admissible_data(g1, cert),
        law_env_ok(p, g1.laws),
        partition_law_ok(p, g1.laws),
    ensures
        partitions_right(p, g1, cert),
        laws_right(p, g1, cert),
{
    reveal(partitions_right);
    reveal(laws_right);
    reveal(parts_exact);
    reveal(parts_defined);
    assert forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) implies match cert.rewrites[n] {
        Rewrite::Partition { axis, extent, parts } => (g1.laws.partition)(
            g1.nodes[n].op,
            axis,
            extent,
            parts,
        ) matches Some(po) ==> {
            &&& parts_exact(p, g1.nodes[n].op, po, g1.nodes[n].inputs.len())
            &&& parts_defined(p, g1.nodes[n].op, po, g1.nodes[n].inputs.len())
            &&& partition_zero(p, po, axis, extent, parts)
        },
        _ => true,
    } by {
        assert(rewrite_ok(g1, n, cert.rewrites[n]));
        if let Rewrite::Partition { axis, extent, parts } = cert.rewrites[n] {
            if let Some(po) = (g1.laws.partition)(g1.nodes[n].op, axis, extent, parts) {
                assert(partition_exact(p, g1.nodes[n].op, po) && partition_defined(
                    p,
                    g1.nodes[n].op,
                    po,
                ));
            }
        }
    }
}

/// Under an exact policy, a clean full value of the optimized graph that a valuation explaining the
/// optimized graph names equals the exact reference at its base (proof in `derive_proof`).
pub proof fn lemma_derive_clean_exact(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    w: ValueId,
)
    requires
        admissible_data(g1, cert),
        partitions_right(p, g1, cert),
        laws_right(p, g1, cert),
        exact_policy(p),
        explains(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, env),
        reference_env(p, g1, step_graph, ingress, weights, ref_env),
        clean(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, w),
        env.contains_key(w),
        full_node(cert, w.node),
        ref_env.contains_key(ValueId { step: w.step, node: base_id(w.node) }),
    ensures
        env[w] == ref_env[(ValueId { step: w.step, node: base_id(w.node) })],
{
    derive_proof::exact3::lemma_derive_clean_exact_core(
        p,
        g1,
        cert,
        step_graph,
        cx,
        ingress,
        weights,
        faults,
        env,
        ref_env,
        w,
    );
}

/// A law's exact value reads only the policy's exact functions.
pub proof fn lemma_law_ex_exact_only(
    p1: OperatorSemantics,
    p2: OperatorSemantics,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
    cs: Seq<Seq<Tensor>>,
    m: GraphNodeId,
)
    requires
        p1.exact == p2.exact,
    ensures
        law_node_exact(p1, node, r, cs, m) == law_node_exact(p2, node, r, cs, m),
    decreases law_top_rank(m), m.sub, 1int, 0int,
{
    if r.contains_key(m) {
        lemma_law_ex_ins_exact_only(p1, p2, node, r, cs, m, r[m].inputs.len() as int);
    }
}

/// A law node's exact inputs read only the policy's exact functions.
pub proof fn lemma_law_ex_ins_exact_only(
    p1: OperatorSemantics,
    p2: OperatorSemantics,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
    cs: Seq<Seq<Tensor>>,
    m: GraphNodeId,
    i: int,
)
    requires
        p1.exact == p2.exact,
    ensures
        law_node_exact_inputs(p1, node, r, cs, m, i) == law_node_exact_inputs(
            p2,
            node,
            r,
            cs,
            m,
            i,
        ),
    decreases law_top_rank(m), m.sub, 0int, i,
{
    if i > 0 {
        lemma_law_ex_ins_exact_only(p1, p2, node, r, cs, m, i - 1);
        let inp = r[m].inputs[i - 1];
        if ext_pos(node, inp) is None && law_internal_ok(m, inp.source) {
            lemma_law_ex_exact_only(p1, p2, node, r, cs, inp.source);
        }
    }
}

/// The policy checks hold for each policy with the same exact functions whose relation accepts the
/// exact results: the law and partition checks read nothing else.
pub proof fn lemma_policy_ok_exact_only(p: OperatorSemantics, q: OperatorSemantics, laws: LawEnv)
    requires
        policy_ok(p, laws),
        q.exact == p.exact && exact_in_rel(q),
    ensures
        policy_ok(q, laws),
{
    assert forall|law: LawId, nodes: IMap<GraphNodeId, GraphNode>, n: GraphNodeId|
        #![trigger (laws.apply)(law, nodes, n)]
        (laws.apply)(law, nodes, n) is Some implies law_entry_ok(
        q,
        n,
        nodes[n],
        (laws.apply)(law, nodes, n)->Some_0.0,
    ) by {
        let r = (laws.apply)(law, nodes, n)->Some_0.0;
        assert(law_entry_ok(p, n, nodes[n], r));
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (q.exact)(nodes[n].op, cs)]
            cs.len() == nodes[n].inputs.len() && (q.exact)(
                nodes[n].op,
                cs,
            ) is Some implies law_node_exact(q, nodes[n], r, cs, n) == (q.exact)(
            nodes[n].op,
            cs,
        ) by {
            lemma_law_ex_exact_only(q, p, nodes[n], r, cs, n);
        }
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger law_node_exact(q, nodes[n], r, cs, n)]
            cs.len() == nodes[n].inputs.len() && law_node_exact(
                q,
                nodes[n],
                r,
                cs,
                n,
            ) is Some implies (q.exact)(nodes[n].op, cs) is Some by {
            lemma_law_ex_exact_only(q, p, nodes[n], r, cs, n);
        }
    }
    assert(law_env_ok(q, laws));
    assert(partition_law_ok(q, laws)) by {
        assert forall|op: OpId, axis: PartitionAxis, extent: nat, parts: Seq<ISet<nat>>|
            #![trigger (laws.partition)(op, axis, extent, parts)]
            (laws.partition)(op, axis, extent, parts) is Some && parts_cover(
                extent,
                parts,
            ) implies {
            &&& partition_exact(q, op, (laws.partition)(op, axis, extent, parts)->Some_0)
            &&& partition_defined(q, op, (laws.partition)(op, axis, extent, parts)->Some_0)
            &&& partition_zero(
                q,
                (laws.partition)(op, axis, extent, parts)->Some_0,
                axis,
                extent,
                parts,
            )
        } by {
            let po = (laws.partition)(op, axis, extent, parts)->Some_0;
            assert(partition_exact(p, op, po) && partition_defined(p, op, po) && partition_zero(
                p,
                po,
                axis,
                extent,
                parts,
            ));
            assert forall|cs: Seq<Seq<Tensor>>, k: int|
                #![trigger part_inputs(q, po, cs, k)]
                part_inputs(q, po, cs, k) == part_inputs(p, po, cs, k) by {
                assert(part_inputs(q, po, cs, k) =~= part_inputs(p, po, cs, k));
            }
            assert forall|cs: Seq<Seq<Tensor>>|
                #![trigger exact_part_results(q, po, cs)]
                exact_part_results(q, po, cs) == exact_part_results(p, po, cs) by {
                assert(exact_part_results(q, po, cs) =~= exact_part_results(p, po, cs));
            }
            assert forall|cs: Seq<Seq<Tensor>>, k: int|
                #![trigger slices_defined(q, po, cs, k)]
                slices_defined(q, po, cs, k) == slices_defined(p, po, cs, k) by {}
            assert forall|o: OpId, n: nat, l: nat|
                #![trigger slice_zero(q, o, n, l)]
                slice_zero(q, o, n, l) == slice_zero(p, o, n, l) by {}
            assert(partition_exact(q, op, po)) by {
                assert forall|cs: Seq<Seq<Tensor>>|
                    #![trigger (q.exact)(op, cs)]
                    (q.exact)(op, cs) is Some implies {
                    &&& forall|k: int|
                        0 <= k < po.parts.len() ==> slices_defined(q, po, cs, k) && (#[trigger] (
                        q.exact)(po.parts[k], part_inputs(q, po, cs, k))) is Some
                    &&& (q.exact)(po.combine, exact_part_results(q, po, cs)) == (q.exact)(op, cs)
                    &&& po.out_slices is Some ==> forall|k: int|
                        0 <= k < po.parts.len() ==> (#[trigger] (q.exact)(
                            po.parts[k],
                            part_inputs(q, po, cs, k),
                        )) == (q.exact)(
                            po.out_slices->Some_0[k],
                            seq![seq![(q.exact)(op, cs)->Some_0]],
                        )
                } by {
                    assert((p.exact)(op, cs) is Some);
                    assert(exact_part_results(q, po, cs) == exact_part_results(p, po, cs));
                    assert forall|k: int| 0 <= k < po.parts.len() implies part_inputs(q, po, cs, k)
                        == part_inputs(p, po, cs, k) && slices_defined(q, po, cs, k)
                        == slices_defined(p, po, cs, k) by {}
                }
            }
            assert(partition_defined(q, op, po)) by {
                assert forall|cs: Seq<Seq<Tensor>>|
                    #![trigger (q.exact)(op, cs)]
                    (forall|k: int|
                        0 <= k < po.parts.len() ==> slices_defined(q, po, cs, k) && (#[trigger] (
                        q.exact)(po.parts[k], part_inputs(q, po, cs, k))) is Some) implies (
                q.exact)(op, cs) is Some by {
                    assert forall|k: int| 0 <= k < po.parts.len() implies slices_defined(
                        p,
                        po,
                        cs,
                        k,
                    ) && (#[trigger] (p.exact)(po.parts[k], part_inputs(p, po, cs, k))) is Some by {
                        assert(part_inputs(q, po, cs, k) == part_inputs(p, po, cs, k));
                        assert(slices_defined(q, po, cs, k) == slices_defined(p, po, cs, k));
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- A reference whose open choices
// are settled
/// At an operator that is no decision `pick` answers nothing, so the settled policy's exact
/// function is the policy's.
proof fn lemma_decided_same(
    p: OperatorSemantics,
    g1: OperatorGraph,
    pick: Choices,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
)
    requires
        choices_valid(p, g1, pick),
        computed_kind(g1, op),
    ensures
        (decided(p, pick).exact)(op, ins) == (p.exact)(op, ins),
{
    reveal(choices_valid);
    if pick(op, ins) is Some {
        assert(g1.kinds[op] is Discrete);
    }
}

/// The value of a law's node reads the exact functions of the law's own operators alone.
proof fn lemma_law_ex_same(
    p: OperatorSemantics,
    q: OperatorSemantics,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
    cs: Seq<Seq<Tensor>>,
    m: GraphNodeId,
)
    requires
        forall|x: GraphNodeId, ins: Seq<Seq<Tensor>>|
            r.contains_key(x) ==> #[trigger] (q.exact)(r[x].op, ins) == (p.exact)(r[x].op, ins),
    ensures
        law_node_exact(q, node, r, cs, m) == law_node_exact(p, node, r, cs, m),
    decreases law_top_rank(m), m.sub, 1int, 0int,
{
    if r.contains_key(m) {
        lemma_law_ex_ins_same(p, q, node, r, cs, m, r[m].inputs.len() as int);
    }
}

/// So do a law node's inputs.
proof fn lemma_law_ex_ins_same(
    p: OperatorSemantics,
    q: OperatorSemantics,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
    cs: Seq<Seq<Tensor>>,
    m: GraphNodeId,
    i: int,
)
    requires
        forall|x: GraphNodeId, ins: Seq<Seq<Tensor>>|
            r.contains_key(x) ==> #[trigger] (q.exact)(r[x].op, ins) == (p.exact)(r[x].op, ins),
    ensures
        law_node_exact_inputs(q, node, r, cs, m, i) == law_node_exact_inputs(p, node, r, cs, m, i),
    decreases law_top_rank(m), m.sub, 0int, i,
{
    if i > 0 {
        lemma_law_ex_ins_same(p, q, node, r, cs, m, i - 1);
        let inp = r[m].inputs[i - 1];
        if ext_pos(node, inp) is None && law_internal_ok(m, inp.source) {
            lemma_law_ex_same(p, q, node, r, cs, inp.source);
        }
    }
}

/// A law application that touches no decision is right for the settled policy too.
proof fn lemma_law_decided(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    pick: Choices,
    n: GraphNodeId,
)
    requires
        choices_valid(p, g1, pick),
        cert.rewrites.contains_key(n) && rewrite_ok(g1, n, cert.rewrites[n]),
        laws_right(p, g1, cert),
        cert.rewrites[n] is ProvedLaw,
    ensures
        (g1.laws.apply)(cert.rewrites[n]->ProvedLaw_law, g1.nodes, n) matches Some(r)
            ==> law_entry_ok(decided(p, pick), n, g1.nodes[n], r.0),
{
    let q = decided(p, pick);
    let node = g1.nodes[n];
    if let Some(r) = (g1.laws.apply)(cert.rewrites[n]->ProvedLaw_law, g1.nodes, n) {
        assert(law_entry_ok(p, n, node, r.0)) by {
            reveal(laws_right);
        }
        assert forall|x: GraphNodeId, ins: Seq<Seq<Tensor>>|
            r.0.contains_key(x) implies #[trigger] (q.exact)(r.0[x].op, ins) == (p.exact)(
            r.0[x].op,
            ins,
        ) by {
            assert(computed_kind(g1, r.0[x].op));
            lemma_decided_same(p, g1, pick, r.0[x].op, ins);
        }
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger]
            law_node_exact(q, node, r.0, cs, n) == law_node_exact(p, node, r.0, cs, n) && (q.exact)(
                node.op,
                cs,
            ) == (p.exact)(node.op, cs) by {
            lemma_law_ex_same(p, q, node, r.0, cs, n);
            lemma_decided_same(p, g1, pick, node.op, cs);
        }
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (q.exact)(node.op, cs)]
            cs.len() == node.inputs.len() && (q.exact)(node.op, cs) is Some implies law_node_exact(
            q,
            node,
            r.0,
            cs,
            n,
        ) == (q.exact)(node.op, cs) by {
            assert(law_node_exact(q, node, r.0, cs, n) == law_node_exact(p, node, r.0, cs, n));
            assert((p.exact)(node.op, cs) is Some);
        }
    }
}

/// The operators of a partition whose exact functions its three rules read.
proof fn lemma_part_ops_same(
    p: OperatorSemantics,
    g1: OperatorGraph,
    pick: Choices,
    n: GraphNodeId,
    rw: Rewrite,
    po: PartitionOps,
)
    requires
        choices_valid(p, g1, pick),
        rw is Partition && rewrite_ok(g1, n, rw),
        (g1.laws.partition)(
            g1.nodes[n].op,
            rw->Partition_axis,
            rw->Partition_extent,
            rw->Partition_parts,
        ) == Some(po),
    ensures
        same_ops(p, decided(p, pick), g1.nodes[n].op, po),
        po.in_slices.len() == g1.nodes[n].inputs.len() && po.parts.len()
            == rw->Partition_parts.len(),
{
    reveal(same_ops);
    let q = decided(p, pick);
    let (op, parts) = (g1.nodes[n].op, rw->Partition_parts);
    assert forall|ins: Seq<Seq<Tensor>>| #[trigger] (q.exact)(op, ins) == (p.exact)(op, ins) by {
        lemma_decided_same(p, g1, pick, op, ins);
    }
    assert forall|ins: Seq<Seq<Tensor>>| #[trigger]
        (q.exact)(po.combine, ins) == (p.exact)(po.combine, ins) by {
        lemma_decided_same(p, g1, pick, po.combine, ins);
    }
    assert forall|k: int, ins: Seq<Seq<Tensor>>| 0 <= k < po.parts.len() implies #[trigger] (
    q.exact)(po.parts[k], ins) == (p.exact)(po.parts[k], ins) by {
        lemma_decided_same(p, g1, pick, po.parts[k], ins);
    }
    assert forall|i: int, k: int, ins: Seq<Seq<Tensor>>|
        0 <= i < po.in_slices.len() && po.in_slices[i] is Some && 0 <= k
            < po.parts.len() implies #[trigger] (q.exact)(po.in_slices[i]->Some_0[k], ins) == (
    p.exact)(po.in_slices[i]->Some_0[k], ins) by {
        assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
        assert(slice_ops_listed(g1, po.in_slices[i], parts.len()));
        lemma_decided_same(p, g1, pick, po.in_slices[i]->Some_0[k], ins);
    }
    assert forall|k: int, ins: Seq<Seq<Tensor>>|
        po.out_slices is Some && 0 <= k < po.parts.len() implies #[trigger] (q.exact)(
        po.out_slices->Some_0[k],
        ins,
    ) == (p.exact)(po.out_slices->Some_0[k], ins) by {
        assert(slice_ops_listed(g1, po.out_slices, parts.len()));
        lemma_decided_same(p, g1, pick, po.out_slices->Some_0[k], ins);
    }
}

/// Two policies have the same exact functions at `op` and at every operator of its partition `po`.
#[verifier::opaque]
pub open spec fn same_ops(
    p: OperatorSemantics,
    q: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
) -> bool {
    &&& forall|ins: Seq<Seq<Tensor>>| #[trigger] (q.exact)(op, ins) == (p.exact)(op, ins)
    &&& forall|ins: Seq<Seq<Tensor>>| #[trigger]
        (q.exact)(po.combine, ins) == (p.exact)(po.combine, ins)
    &&& forall|k: int, ins: Seq<Seq<Tensor>>|
        0 <= k < po.parts.len() ==> #[trigger] (q.exact)(po.parts[k], ins) == (p.exact)(
            po.parts[k],
            ins,
        )
    &&& forall|i: int, k: int, ins: Seq<Seq<Tensor>>|
        0 <= i < po.in_slices.len() && po.in_slices[i] is Some && 0 <= k < po.parts.len()
            ==> #[trigger] (q.exact)(po.in_slices[i]->Some_0[k], ins) == (p.exact)(
            po.in_slices[i]->Some_0[k],
            ins,
        )
    &&& forall|k: int, ins: Seq<Seq<Tensor>>|
        po.out_slices is Some && 0 <= k < po.parts.len() ==> #[trigger] (q.exact)(
            po.out_slices->Some_0[k],
            ins,
        ) == (p.exact)(po.out_slices->Some_0[k], ins)
}

/// On input lists of the node's length, the parts of a partition read the exact functions of its
/// operators alone.
proof fn lemma_parts_same(
    p: OperatorSemantics,
    q: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        same_ops(p, q, op, po),
        cs.len() == po.in_slices.len(),
        0 <= k < po.parts.len(),
    ensures
        part_inputs(q, po, cs, k) == part_inputs(p, po, cs, k),
        slices_defined(q, po, cs, k) == slices_defined(p, po, cs, k),
        (q.exact)(po.parts[k], part_inputs(q, po, cs, k)) == (p.exact)(
            po.parts[k],
            part_inputs(p, po, cs, k),
        ),
{
    reveal(same_ops);
    assert forall|i: int| 0 <= i < cs.len() implies #[trigger] part_inputs(q, po, cs, k)[i]
        =~= part_inputs(p, po, cs, k)[i] by {}
    assert(part_inputs(q, po, cs, k) =~= part_inputs(p, po, cs, k));
}

/// The first two rules of a partition carry over to a policy with the same exact functions at its
/// operators.
proof fn lemma_partition_same(
    p: OperatorSemantics,
    q: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    arity: nat,
)
    requires
        same_ops(p, q, op, po),
        po.in_slices.len() == arity,
        parts_exact(p, op, po, arity) && parts_defined(p, op, po, arity),
    ensures
        parts_exact(q, op, po, arity) && parts_defined(q, op, po, arity),
{
    reveal(same_ops);
    reveal(parts_exact);
    reveal(parts_defined);
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (q.exact)(op, cs)]
        cs.len() == arity && (q.exact)(op, cs) is Some implies {
        &&& forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(q, po, cs, k) && (#[trigger] (q.exact)(
                po.parts[k],
                part_inputs(q, po, cs, k),
            )) is Some
        &&& (q.exact)(po.combine, exact_part_results(q, po, cs)) == (q.exact)(op, cs)
        &&& po.out_slices is Some ==> forall|k: int|
            0 <= k < po.parts.len() ==> (#[trigger] (q.exact)(
                po.parts[k],
                part_inputs(q, po, cs, k),
            )) == (q.exact)(po.out_slices->Some_0[k], seq![seq![(q.exact)(op, cs)->Some_0]])
    } by {
        assert((p.exact)(op, cs) is Some);
        assert forall|k: int| 0 <= k < po.parts.len() implies slices_defined(q, po, cs, k) && (
        #[trigger] (q.exact)(po.parts[k], part_inputs(q, po, cs, k))) == (p.exact)(
            po.parts[k],
            part_inputs(p, po, cs, k),
        ) by {
            lemma_parts_same(p, q, op, po, cs, k);
            assert((p.exact)(po.parts[k], part_inputs(p, po, cs, k)) is Some);
        }
        assert(exact_part_results(q, po, cs) =~= exact_part_results(p, po, cs));
    }
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (q.exact)(op, cs)]
        cs.len() == arity && (forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(q, po, cs, k) && (#[trigger] (q.exact)(
                po.parts[k],
                part_inputs(q, po, cs, k),
            )) is Some) implies (q.exact)(op, cs) is Some by {
        assert forall|k: int| 0 <= k < po.parts.len() implies slices_defined(p, po, cs, k) && (
        #[trigger] (p.exact)(po.parts[k], part_inputs(p, po, cs, k))) is Some by {
            lemma_parts_same(p, q, op, po, cs, k);
            assert((q.exact)(po.parts[k], part_inputs(q, po, cs, k)) is Some);
        }
        assert((p.exact)(op, cs) is Some);
    }
}

/// So does the third.
proof fn lemma_zero_same(
    p: OperatorSemantics,
    q: OperatorSemantics,
    op: OpId,
    po: PartitionOps,
    axis: PartitionAxis,
    extent: nat,
    parts: Seq<ISet<nat>>,
)
    requires
        same_ops(p, q, op, po),
        po.parts.len() == parts.len(),
        partition_zero(p, po, axis, extent, parts),
    ensures
        partition_zero(q, po, axis, extent, parts),
{
    reveal(same_ops);
}

/// **Where the laws are right and touch no decision, they are right for every settled reference.**
pub proof fn lemma_right_decided(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    pick: Choices,
)
    requires
        admissible_data(g1, cert),
        law_env_ok(p, g1.laws),
        partition_law_ok(p, g1.laws),
        choices_valid(p, g1, pick),
    ensures
        partitions_right(decided(p, pick), g1, cert),
        laws_right(decided(p, pick), g1, cert),
{
    reveal(partitions_right);
    reveal(laws_right);
    let q = decided(p, pick);
    lemma_right_where_used(p, g1, cert);
    assert forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) implies match cert.rewrites[n] {
        Rewrite::Partition { axis, extent, parts } => (g1.laws.partition)(
            g1.nodes[n].op,
            axis,
            extent,
            parts,
        ) matches Some(po) ==> {
            &&& parts_exact(q, g1.nodes[n].op, po, g1.nodes[n].inputs.len())
            &&& parts_defined(q, g1.nodes[n].op, po, g1.nodes[n].inputs.len())
            &&& partition_zero(q, po, axis, extent, parts)
        },
        _ => true,
    } by {
        assert(rewrite_ok(g1, n, cert.rewrites[n]));
        if let Rewrite::Partition { axis, extent, parts } = cert.rewrites[n] {
            if let Some(po) = (g1.laws.partition)(g1.nodes[n].op, axis, extent, parts) {
                lemma_part_ops_same(p, g1, pick, n, cert.rewrites[n], po);
                lemma_partition_same(p, q, g1.nodes[n].op, po, g1.nodes[n].inputs.len());
                lemma_zero_same(p, q, g1.nodes[n].op, po, axis, extent, parts);
            }
        }
    }
    assert forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) implies match cert.rewrites[n] {
        Rewrite::ProvedLaw { law, .. } => (g1.laws.apply)(law, g1.nodes, n) matches Some(r)
            ==> law_entry_ok(q, n, g1.nodes[n], r.0),
        _ => true,
    } by {
        assert(rewrite_ok(g1, n, cert.rewrites[n]));
        if cert.rewrites[n] is ProvedLaw {
            lemma_law_decided(p, g1, cert, pick, n);
        }
    }
}

/// The two shape facts hold of every settled reference: a choice has its value's length
/// (`choice_lengths_valid`), and a slice operator is no decision.
pub proof fn lemma_shapes_decided(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    pick: Choices,
)
    requires
        admissible_data(g1, cert),
        exact_lens_all(p, g1),
        pad_slices_all(p, g1, cert),
        choices_valid(p, g1, pick),
    ensures
        exact_lens_all(decided(p, pick), g1),
        pad_slices_all(decided(p, pick), g1, cert),
{
    reveal(choices_valid);
    reveal(choice_lengths_valid);
    let q = decided(p, pick);
    reveal(exact_lens_all);
    reveal(pad_slices_all);
    assert forall|step_graph: StepGraph| #[trigger] step_graph_wf(step_graph) implies exact_lens_ok(
        q,
        g1,
        step_graph,
    ) by {
        assert(exact_lens_ok(p, g1, step_graph));
    }
    assert forall|step_graph: StepGraph| #[trigger] step_graph_wf(step_graph) implies pad_slices_ok(
        q,
        g1,
        cert,
        step_graph,
    ) by {
        assert(pad_slices_ok(p, g1, cert, step_graph));
        assert forall|c: GraphNodeId, i: int, k: int, ins: Seq<Seq<Tensor>>|
            g1.nodes.contains_key(c) && partition_ops_of(g1, cert, c) is Some && 0 <= i
                < g1.nodes[c].inputs.len() && sliced(partition_ops_of(g1, cert, c)->Some_0, i) && 0
                <= k < partition_ops_of(g1, cert, c)->Some_0.parts.len() implies #[trigger] (
        q.exact)(partition_ops_of(g1, cert, c)->Some_0.in_slices[i]->Some_0[k], ins) == (p.exact)(
            partition_ops_of(g1, cert, c)->Some_0.in_slices[i]->Some_0[k],
            ins,
        ) by {
            let po = partition_ops_of(g1, cert, c)->Some_0;
            assert(cert.rewrites.contains_key(c));
            assert(rewrite_ok(g1, c, cert.rewrites[c]));
            assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
            assert(slice_ops_listed(
                g1,
                po.in_slices[i],
                rewrite_of(cert, c)->Partition_parts.len(),
            ));
            lemma_decided_same(p, g1, pick, po.in_slices[i]->Some_0[k], ins);
        }
    }
}

/// (A) for an admissible certificate under an exact policy whose laws and partitions are right
/// where the certificate uses them.
proof fn lemma_rewrites_keep_exact(p: OperatorSemantics, g1: OperatorGraph, cert: RewriteCert)
    requires
        admissible_data(g1, cert),
        partitions_right(p, g1, cert),
        laws_right(p, g1, cert),
        exact_policy(p),
    ensures
        rewrites_keep_exact(p, g1, cert),
{
    reveal(rewrites_keep_exact);
    assert forall|
        step_graph: StepGraph,
        cx: CodecEnv,
        ingress: IMap<ValueId, Tensor>,
        weights: IMap<GraphNodeId, Tensor>,
        faults: ISet<ValueId>,
        env: Env,
        ref_env: Env,
        w: ValueId,
    |
        explains(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, env)
            && reference_env(p, g1, step_graph, ingress, weights, ref_env) && clean(
            optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights),
            faults,
            w,
        ) && env.contains_key(w) && full_node(cert, w.node) && ref_env.contains_key(
            ValueId { step: w.step, node: base_id(w.node) },
        ) implies env[w] == ref_env[ValueId { step: w.step, node: base_id(w.node) }] by {
        lemma_derive_clean_exact(
            p,
            g1,
            cert,
            step_graph,
            cx,
            ingress,
            weights,
            faults,
            env,
            ref_env,
            w,
        );
    }
}

/// (B), under (A)'s premises and the two shape facts of the existence form for every well-formed
/// step graph.
proof fn lemma_exact_names_full(p: OperatorSemantics, g1: OperatorGraph, cert: RewriteCert)
    requires
        admissible_data(g1, cert),
        partitions_right(p, g1, cert),
        laws_right(p, g1, cert),
        exact_policy(p),
        exact_lens_all(p, g1),
        pad_slices_all(p, g1, cert),
    ensures
        exact_names_full(p, g1, cert),
{
    reveal(exact_names_full);
    reveal(exact_lens_all);
    reveal(pad_slices_all);
    expand_lemmas::lemmas::lemma_admissible_rewrites_ok(g1, cert);
    assert forall|
        step_graph: StepGraph,
        cx: CodecEnv,
        ingress: IMap<ValueId, Tensor>,
        weights: IMap<GraphNodeId, Tensor>,
        faults: ISet<ValueId>,
        env: Env,
        w: ValueId,
    |
        step_graph_wf(step_graph) && explains(
            optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights),
            faults,
            env,
        ) && clean(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, w)
            && env.contains_key(w) && full_node(cert, w.node) implies exists|ref_env: Env|
     #[trigger]
        reference_env(p, g1, step_graph, ingress, weights, ref_env) && ref_env.contains_key(
            ValueId { step: w.step, node: base_id(w.node) },
        ) by {
        assert(exact_lens_ok(p, g1, step_graph));
        assert(pad_slices_ok(p, g1, cert, step_graph));
        derive_proof::exists::lemma_clean_value_has_reference(
            p,
            g1,
            cert,
            step_graph,
            cx,
            ingress,
            weights,
            faults,
            env,
            w,
        );
    }
}

/// The settled policy is exact.
proof fn lemma_decided_exact(p: OperatorSemantics, pick: Choices)
    ensures
        exact_policy(decided(p, pick)),
{
}

/// **With no choice taken the clauses are those of the exact reading**: the reference stops at the
/// first open result.
pub proof fn lemma_no_choice(p: OperatorSemantics, g1: OperatorGraph, cert: RewriteCert)
    ensures
        rewrites_keep_reference(p, g1, cert) ==> rewrites_keep_exact(
            exact_only_policy(p),
            g1,
            cert,
        ),
        reference_names_full(p, g1, cert) ==> exact_names_full(exact_only_policy(p), g1, cert),
{
    reveal(choices_valid);
    reveal(choice_lengths_valid);
    let none: Choices = |op: OpId, ins: Seq<Seq<Tensor>>| None;
    let q = decided(p, none);
    assert(choices_valid(p, g1, none));
    assert(q.exact =~= p.exact);
    assert(q.rel =~= exact_only_policy(p).rel);
    assert(q == exact_only_policy(p));
    reveal(rewrites_keep_reference);
    reveal(reference_names_full);
}

/// `q` has `p`'s exact results, and at a decision without one it accepts nothing that `p` refuses.
#[verifier::opaque]
pub open spec fn no_new_choice(
    p: OperatorSemantics,
    q: OperatorSemantics,
    g1: OperatorGraph,
) -> bool {
    &&& q.exact == p.exact
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor|
        #![trigger (q.rel)(op, ins, t)]
        g1.kinds.contains_key(op) && g1.kinds[op] is Discrete && (p.exact)(op, ins) is None && (
        q.rel)(op, ins, t) ==> (p.rel)(op, ins, t)
}

/// **The clauses carry over to a policy that opens no new choice**: each way to settle `q`'s
/// choices is one to settle `p`'s, with the same reference.
pub proof fn lemma_reference_carries(
    p: OperatorSemantics,
    q: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
)
    requires
        no_new_choice(p, q, g1),
    ensures
        rewrites_keep_reference(p, g1, cert) ==> rewrites_keep_reference(q, g1, cert),
        reference_names_full(p, g1, cert) ==> reference_names_full(q, g1, cert),
{
    reveal(no_new_choice);
    reveal(choices_valid);
    assert forall|pick: Choices| #[trigger] choices_valid(q, g1, pick) implies choices_valid(
        p,
        g1,
        pick,
    ) && decided(q, pick) == decided(p, pick) by {
        assert forall|op: OpId, ins: Seq<Seq<Tensor>>| (#[trigger] pick(op, ins)) is Some implies {
            &&& g1.kinds.contains_key(op) && g1.kinds[op] is Discrete
            &&& (p.exact)(op, ins) is None && (p.rel)(op, ins, pick(op, ins)->Some_0)
        } by {
            assert((q.rel)(op, ins, pick(op, ins)->Some_0));
        }
        let (a, b) = (decided(q, pick), decided(p, pick));
        assert(a.exact =~= b.exact);
        assert(a.rel =~= b.rel);
    }
    reveal(rewrites_keep_reference);
    reveal(reference_names_full);
}

/// **(A) for an admissible certificate under sound laws**, however the open choices fall.
pub proof fn lemma_rewrites_keep_reference(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
)
    requires
        admissible_data(g1, cert),
        law_env_ok(p, g1.laws),
        partition_law_ok(p, g1.laws),
    ensures
        rewrites_keep_reference(p, g1, cert),
{
    reveal(rewrites_keep_reference);
    assert forall|pick: Choices| #[trigger] choices_valid(p, g1, pick) implies rewrites_keep_exact(
        decided(p, pick),
        g1,
        cert,
    ) by {
        lemma_right_decided(p, g1, cert, pick);
        lemma_decided_exact(p, pick);
        lemma_rewrites_keep_exact(decided(p, pick), g1, cert);
    }
}

/// **(B)**, under (A)'s premises and the two shape facts of the policy, however the open choices
/// fall.
pub proof fn lemma_reference_names_full(p: OperatorSemantics, g1: OperatorGraph, cert: RewriteCert)
    requires
        admissible_data(g1, cert),
        law_env_ok(p, g1.laws),
        partition_law_ok(p, g1.laws),
        exact_lens_all(p, g1),
        pad_slices_all(p, g1, cert),
    ensures
        reference_names_full(p, g1, cert),
{
    reveal(reference_names_full);
    assert forall|pick: Choices| #[trigger] choices_valid(p, g1, pick) implies exact_names_full(
        decided(p, pick),
        g1,
        cert,
    ) by {
        lemma_right_decided(p, g1, cert, pick);
        lemma_shapes_decided(p, g1, cert, pick);
        lemma_decided_exact(p, pick);
        lemma_exact_names_full(decided(p, pick), g1, cert);
    }
}

} // verus!
