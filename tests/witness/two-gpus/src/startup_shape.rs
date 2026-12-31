//! Two clauses of the startup data check, for the two-GPU deployment: every slice of a weight has
//! one length whoever reads it (`slice_lens_agree`: each slice op here has one reader), and every
//! body node a unit binds is computed, never a client input or a weight (`bodies_not_leaves`).
use crate::deploy::*;
use crate::full::*;
use crate::gather::*;
use crate::head_model::*;
use crate::copy::*;
use crate::head_units::*;
use crate::local::*;
use crate::model::*;
use crate::ranks::*;
use crate::token::*;
use crate::sampler::*;
use crate::units::*;
use crate::uploads::*;
use crate::startup_bind::*;
#[cfg(verus_keep_ghost)]
use crate::record_names::{copy_unit_value, load_shard};
use crate::ingress_copy::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::TargetName;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Slices
/// The certificate reads four slices: rank `k`'s part of the sum reads slice `k` of the weight, and
/// rank `k`'s share reads slice `k` of the head weight.
pub proof fn lemma_slice_use(
    g1: OperatorGraph,
    p: WeightCuts,
    c: GraphNodeId,
    i: int,
    k: int,
    s: GraphNodeId,
    o: OpId,
)
    requires
        is_model(g1, p),
        slice_use(g1, full_cert(p), c, i, k, s, o),
    ensures
        0 <= k < 2,
        (c == n_sum() && s == n_w() && o == op_slice(k as nat)) || (c == n_logits() && s == n_hw()
            && o == op_hslice(k as nat)),
{
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
}

pub proof fn lemma_full_slice_lens_agree(g1: OperatorGraph, p: WeightCuts)
    requires
        is_model(g1, p),
    ensures
        slice_lens_agree(g1, full_cert(p)),
{
    let cert = full_cert(p);
    assert forall|
        c1: GraphNodeId,
        i1: int,
        k1: int,
        c2: GraphNodeId,
        i2: int,
        k2: int,
        s: GraphNodeId,
        o: OpId,
    |
        #![trigger slice_use(g1, cert, c1, i1, k1, s, o), slice_use(g1, cert, c2, i2, k2, s, o)]
        slice_use(g1, cert, c1, i1, k1, s, o) && slice_use(
            g1,
            cert,
            c2,
            i2,
            k2,
            s,
            o,
        ) implies rewrite_of(cert, c1)->Partition_parts[k1].len() * rewrite_of(
        cert,
        c2,
    )->Partition_extent == rewrite_of(cert, c2)->Partition_parts[k2].len() * rewrite_of(
        cert,
        c1,
    )->Partition_extent by {
        lemma_slice_use(g1, p, c1, i1, k1, s, o);
        lemma_slice_use(g1, p, c2, i2, k2, s, o);
        assert(c1 == c2 && k1 == k2);
    }
}

// ---------------------------------------------------------------- Bodies
/// `n` is a node of `g` that a kernel computes.
pub open spec fn computed(g: OperatorGraph, n: GraphNodeId) -> bool {
    &&& g.nodes.contains_key(n)
    &&& g.kinds.contains_key(g.nodes[n].op)
    &&& !(g.kinds[g.nodes[n].op] is ClientInput)
    &&& !(g.kinds[g.nodes[n].op] is Weight)
}

/// `b` names one node for each of `k`'s body nodes, and each is computed.
#[verifier::opaque]
pub open spec fn bodies_computed(g: OperatorGraph, k: KernelContract, b: Binding) -> bool {
    &&& k.body.len() == b.body_nodes.len()
    &&& forall|bi: int| 0 <= bi < b.body_nodes.len() ==> computed(g, #[trigger] b.body_nodes[bi])
}

/// A local unit computes its output's node.
proof fn lemma_local_computed(g: OperatorGraph, l: Local, ln: LocalNames)
    requires
        computed(g, ln.out.node),
    ensures
        bodies_computed(g, local_contract(l), local_binding(ln)),
{
    reveal(bodies_computed);
    lemma_local_contract(l);
    lemma_local_bound(ln);
}

/// Every node of the whole graph but the client inputs and the two weights is computed.
proof fn lemma_full_computed(g: OperatorGraph, n: GraphNodeId)
    requires
        is_full(g),
        is_full_node(n),
        n != n_x() && n != n_words() && n != n_pos() && n != n_w() && n != n_hw(),
    ensures
        computed(g, n),
{
    reveal(is_full);
}

/// A host cut binds its slice, which it computes.
proof fn lemma_cut_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        is_full(g),
        0 <= u < 8,
        host_place(u),
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[load_plan(codec).units[u].contract],
            load_plan(codec).units[u].binding,
        ),
{
    let s = load_shard(lane(u));
    crate::load_table::lemma_load_unit(codec, u);
    assert(load_shard(lane(u)) == crate::load_table::up_shard(lane(u)));
    lemma_load_target(s.part);
    lemma_full_computed(g, s.part);
    lemma_local_computed(g, shard_local(s, codec), shard_names(s));
}

/// A shard's copy to its rank binds no body node.
proof fn lemma_shard_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        0 <= u < 8,
        !host_place(u),
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[load_plan(codec).units[u].contract],
            load_plan(codec).units[u].binding,
        ),
{
    crate::load_table::lemma_load_unit(codec, u);
    assert(load_shard(lane(u)) == crate::load_table::up_shard(lane(u)));
    lemma_copy_computes(
        g,
        shard_copy(load_shard(lane(u)), codec),
        shard_target(load_shard(lane(u))),
    );
}

/// Load unit `u` binds as many body nodes as its contract has, and each is computed.
proof fn lemma_load_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        is_full(g),
        0 <= u < 8,
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[load_plan(codec).units[u].contract],
            load_plan(codec).units[u].binding,
        ),
{
    if host_place(u) {
        lemma_cut_body(g, codec, u);
    } else {
        lemma_shard_body(g, codec, u);
    }
}

/// A copy computes nothing.
proof fn lemma_copy_computes(g: OperatorGraph, c: Copy, t: TargetName)
    ensures
        bodies_computed(g, copy_contract(c), copy_binding(t)),
{
    reveal(bodies_computed);
    lemma_copy_contract(c);
    lemma_copy_bound(t);
}

/// A client's inbox copy computes nothing.
proof fn lemma_inbox_body(codec: CodecId, v: nat, r: nat)
    requires
        v < 3,
        r < 2,
    ensures
        split_contracts(codec)[serve_plan(codec).units[(4 * v + r) as int].contract].body.len()
            == 0,
        serve_plan(codec).units[(4 * v + r) as int].binding.body_nodes.len() == 0,
{
    let f = feed_of(v, codec);
    lemma_serve_plan_ingress(codec);
    lemma_split_ingress_contracts(codec, v, r);
    lemma_copy_bound(item_target(f.node));
    lemma_copy_contract(inbox_copy(f, r));
}

/// A client's stage copy computes nothing.
proof fn lemma_stage_body(codec: CodecId, v: nat, r: nat)
    requires
        v < 3,
        r < 2,
    ensures
        split_contracts(codec)[serve_plan(codec).units[(4 * v + 2 + r) as int].contract].body.len()
            == 0,
        serve_plan(codec).units[(4 * v + 2 + r) as int].binding.body_nodes.len() == 0,
{
    let f = feed_of(v, codec);
    lemma_serve_plan_ingress(codec);
    lemma_split_ingress_contracts(codec, v, r);
    lemma_copy_bound(item_target(f.node));
    lemma_copy_contract(stage_copy(f, r));
    lemma_fact_copy(stage_copy(f, r), feed_facts(client_of(v), b_rank(client_of(v), r)));
}

/// Client-input copy `u` computes nothing.
proof fn lemma_ingress_body(codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        split_contracts(codec)[serve_plan(codec).units[u].contract].body.len() == 0,
        serve_plan(codec).units[u].binding.body_nodes.len() == 0,
{
    let (v, r) = (copy_unit_value(u), (u % 2) as nat);
    if host_place(u) {
        assert(u == 4 * v + r);
        lemma_inbox_body(codec, v, r);
    } else {
        assert(u == 4 * v + 2 + r);
        lemma_stage_body(codec, v, r);
    }
}

/// Serving unit `u` from 12 on, likewise: the permutes bind none, the sampler one token for both
/// ranks.
proof fn lemma_serve_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        is_full(g),
        12 <= u < 27,
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[serve_plan(codec).units[u].contract],
            serve_plan(codec).units[u].binding,
        ),
{
    if u < 21 && u != 16 {
        lemma_serve_local_body(g, codec, u);
    } else {
        lemma_serve_joint_body(g, codec, u);
    }
}

/// The token copies, the sampler and the readback compute only the token.
proof fn lemma_serve_tail_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        is_full(g),
        22 <= u < 27,
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[serve_plan(codec).units[u].contract],
            serve_plan(codec).units[u].binding,
        ),
{
    reveal(bodies_computed);
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    if u < 24 {
        lemma_permute_contract((u - 22) as nat, codec);
        lemma_permute_binding();
    } else if u == 24 {
        lemma_sampler_contract(sample_codecs(codec));
        lemma_sampler_binding();
        lemma_full_computed(g, n_token());
    } else if u == 25 {
        lemma_copy_computes(g, readback_copy(codec), item_target(n_token()));
    } else {
        reveal(read_contract);
        reveal(read_binding);
    }
}

/// The all-reduce, the gather, the permutes, the sampler, the token's readback and the host's read
/// of it.
proof fn lemma_serve_joint_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        is_full(g),
        u == 16 || 21 <= u < 27,
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[serve_plan(codec).units[u].contract],
            serve_plan(codec).units[u].binding,
        ),
{
    reveal(bodies_computed);
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    if u == 16 {
        lemma_reduce_contract(codec);
        lemma_reduce_bound();
        lemma_full_computed(g, n_sum());
    } else if u == 21 {
        lemma_gather_contract(codec);
        lemma_gather_binding();
        lemma_full_computed(g, n_logits());
    } else {
        lemma_serve_tail_body(g, codec, u);
    }
}

/// Rank `r`'s norm.
proof fn lemma_norm_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        is_full(g),
        12 <= u < 14,
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[serve_plan(codec).units[u].contract],
            serve_plan(codec).units[u].binding,
        ),
{
    let r = (u - 12) as nat;
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    lemma_item_target(n_norm(r));
    lemma_full_computed(g, n_norm(r));
    lemma_local_computed(g, norm_local(r, codec), norm_names(r));
}

/// Rank `r`'s part of the sum.
proof fn lemma_part_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        is_full(g),
        14 <= u < 16,
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[serve_plan(codec).units[u].contract],
            serve_plan(codec).units[u].binding,
        ),
{
    let r = (u - 14) as nat;
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    lemma_part_names(r);
    lemma_item_target(n_part(r));
    lemma_full_computed(g, n_part(r));
    lemma_local_computed(g, part_local(r, codec), part_names(r));
}

/// Rank `r`'s final norm.
proof fn lemma_fnorm_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        is_full(g),
        17 <= u < 19,
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[serve_plan(codec).units[u].contract],
            serve_plan(codec).units[u].binding,
        ),
{
    let r = (u - 17) as nat;
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    lemma_fnorm_names(r);
    lemma_item_target(n_fnorm(r));
    lemma_full_computed(g, n_fnorm(r));
    lemma_local_computed(g, fnorm_local(r, codec), fnorm_names(r));
}

/// Rank `r`'s share of the logits.
proof fn lemma_share_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        is_full(g),
        19 <= u < 21,
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[serve_plan(codec).units[u].contract],
            serve_plan(codec).units[u].binding,
        ),
{
    let r = (u - 19) as nat;
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    lemma_share_names(r);
    lemma_item_target(n_hpart(r));
    lemma_full_computed(g, n_hpart(r));
    lemma_local_computed(g, share_local(r, codec), share_names(r));
}

/// The per-rank units of the body and the head: norms, parts, final norms and shares.
proof fn lemma_serve_local_body(g: OperatorGraph, codec: CodecId, u: int)
    requires
        is_full(g),
        12 <= u < 21,
        u != 16,
    ensures
        bodies_computed(
            g,
            split_contracts(codec)[serve_plan(codec).units[u].contract],
            serve_plan(codec).units[u].binding,
        ),
{
    if u < 14 {
        lemma_norm_body(g, codec, u);
    } else if u < 16 {
        lemma_part_body(g, codec, u);
    } else if u < 19 {
        lemma_fnorm_body(g, codec, u);
    } else {
        lemma_share_body(g, codec, u);
    }
}

pub proof fn lemma_split_bodies(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        split_source_ok(g1, p),
    ensures
        bodies_not_leaves(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    reveal(bodies_computed);
    lemma_full_derived(g1, full_cert(p), p);
    lemma_load_plan_units(codec);
    lemma_serve_plan_ingress(codec);
    assert(d.plans[0] == with_frame(load_plan(codec), load_frame(z)));
    assert(d.plans[1] == with_frame(serve_plan(codec), serve_frame(z)));
    assert forall|q: int, u: int, bi: int|
        #![trigger d.plans[q].units[u].binding.body_nodes[bi]]
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= bi < contract_of(
            d,
            q as nat,
            u,
        ).body.len() implies computed(
        optimized_graph(d),
        d.plans[q].units[u].binding.body_nodes[bi],
    ) by {
        if q == 0 {
            assert(d.plans[q].units[u] == load_plan(codec).units[u]);
            lemma_load_body(optimized_graph(d), codec, u);
        } else {
            assert(d.plans[q].units[u] == serve_plan(codec).units[u]);
            if u < 12 {
                lemma_ingress_body(codec, u);
            } else {
                lemma_serve_body(optimized_graph(d), codec, u);
            }
        }
    }
}

} // verus!
