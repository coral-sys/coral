//! **Every unit's binding holds at its entry, on both plans of a real deployment.**
//!
//! The startup binding check (`bindings_static_ok`) means: for every step record of a plan, with
//! the optimized graph as derived, a well-formed step graph and the record's shape, arguments and
//! names valid (`record_ok`), every unit whose events' integer preconditions hold has a valid
//! binding at its entry (`binding_ok`) and writes no index word it evaluates (`words_stable`).
//! `bindings_hold` says that; the core states the same check as `bindings_static_ok`
//! (`lemma_split_bindings_static`).
//!
//! `lemma_split_bindings` proves it for `d_split(g1, p, z, codec)` from the premises on the
//! reference graph (`split_source_ok`), a proper shape (`shape_ok`) and one static premise of the
//! deployment: the optimized graph's value lengths are the shape the frames pin (`shape_lens`).
//!
//! What each unit's binding lemma takes, and where it comes from:
//! - the graph: `is_full(optimized_graph(d))`, from `split_source_ok`;
//! - sizes and buffers: the frame pins every size to the shape and gives every buffer a base on its
//!   device (`serve_args_ok`, `load_args_ok`, from `args_ok`);
//! - names: `invocation_names_ok` names, for every item of rank 0's part of the sum, a step of the
//!   serving stage whose load-edge parent is the named load step (`lemma_part_item`), and for the
//!   load plan a step of the load stage (`lemma_upload_item`); the lengths of their values come
//!   from `shape_lens` (`serve_names_ok`, `load_names_ok`).
mod load;
mod serve;

use crate::copy::*;
use crate::deploy::*;
#[cfg(verus_keep_ghost)]
use crate::expansion::lemma_split_expands;
use crate::full::*;
use crate::gather::*;
use crate::head_model::*;
use crate::head_units::*;
use crate::joint::*;
use crate::ingress_copy::*;
use crate::local::*;
use crate::model::*;
use crate::permute::*;
use crate::ranks::*;
use crate::token::*;
use crate::sampler::*;
use crate::sampler_bind::*;
use crate::step::*;
use crate::table::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use crate::uploads::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use serve::lemma_serve_unit;
#[cfg(verus_keep_ghost)]
pub use serve::{
    lemma_serve_read, lemma_serve_readback, lemma_serve_unit_body, lemma_serve_unit_copies,
    lemma_serve_unit_head,
};

#[cfg(verus_keep_ghost)]
use load::lemma_load_unit;
#[cfg(verus_keep_ghost)]
pub use load::lemma_load_unit_at;

verus! {

// ---------------------------------------------------------------- The check
/// A step record as the core's composition takes it: the optimized graph as derived, a well-formed
/// step graph, and the record's shape, arguments and names valid.
pub open spec fn record_ok(w: EvaluationContext, d: Deployment, st: PlanInvocation) -> bool {
    &&& w.operator_graph == optimized_graph(d)
    &&& step_graph_wf(w.step_graph)
    &&& invocation_shape_ok(d, st)
    &&& invocation_args_ok(d, st)
    &&& invocation_names_ok(w, d, st)
}

/// Unit `u` of the record has a valid binding at its entry, and its writes move no index word it
/// evaluates.
pub open spec fn unit_binds(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
) -> bool {
    &&& binding_ok(
        w,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.args,
        st.names,
        entry(st.units[u]),
    )
    &&& words_stable(contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding, st.units[u])
}

/// The startup binding check's meaning: in every valid record, every unit whose events' integer
/// preconditions hold binds.
pub open spec fn bindings_hold(d: Deployment) -> bool {
    forall|w: EvaluationContext, st: PlanInvocation, u: int|
        record_ok(w, d, st) && 0 <= u < st.units.len() && all_int_pre(
            contract_of(d, st.plan, u),
            st.units[u],
        ) ==> #[trigger] unit_binds(w, d, st, u)
}

// ---------------------------------------------------------------- Sizes
/// The rank units' sizes and the head units' sizes, read off the shape.
pub open spec fn rank_sizes(z: RunShape) -> RankSizes {
    RankSizes { h: z.h, s: z.s, n: z.n, w: z.w }
}

pub open spec fn head_sizes(z: RunShape) -> HeadSizes {
    HeadSizes { n: z.n, hs: z.hs, hw: z.hw, sh: z.share, v: 2 * z.share }
}

/// Every value of step `s` has the shape's length.
pub proof fn lemma_lens_at(g: OperatorGraph, z: RunShape, s: StepId)
    requires
        shape_lens(g, z),
    ensures
        (g.lens)(ValueId { step: s, node: n_x() }) == z.h,
        (g.lens)(ValueId { step: s, node: n_norm(0) }) == z.h,
        (g.lens)(ValueId { step: s, node: n_norm(1) }) == z.h,
        (g.lens)(ValueId { step: s, node: n_part(0) }) == z.n,
        (g.lens)(ValueId { step: s, node: n_part(1) }) == z.n,
        (g.lens)(ValueId { step: s, node: n_sum() }) == z.n,
        (g.lens)(ValueId { step: s, node: n_fnorm(0) }) == z.n,
        (g.lens)(ValueId { step: s, node: n_fnorm(1) }) == z.n,
        (g.lens)(ValueId { step: s, node: n_w() }) == z.w,
        (g.lens)(ValueId { step: s, node: n_slice(0) }) == z.s,
        (g.lens)(ValueId { step: s, node: n_slice(1) }) == z.s,
        (g.lens)(ValueId { step: s, node: n_hw() }) == z.hw,
        (g.lens)(ValueId { step: s, node: n_hslice(0) }) == z.hs,
        (g.lens)(ValueId { step: s, node: n_hslice(1) }) == z.hs,
        (g.lens)(ValueId { step: s, node: n_hpart(0) }) == z.share,
        (g.lens)(ValueId { step: s, node: n_hpart(1) }) == z.share,
        (g.lens)(ValueId { step: s, node: n_logits() }) == 2 * z.share,
        (g.lens)(ValueId { step: s, node: n_token() }) == 1,
        (g.lens)(ValueId { step: s, node: n_words() }) == words(),
        (g.lens)(ValueId { step: s, node: n_pos() }) == 1,
{
    assert((g.lens)(ValueId { step: s, node: n_x() }) == z.h);
}

// ---------------------------------------------------------------- The graph
/// The optimized graph is the whole derived graph, which holds the body, the head and the sampler.
pub proof fn lemma_optimized_graph_full(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
)
    requires
        split_source_ok(g1, p),
    ensures
        is_full(optimized_graph(d_split(g1, p, z, codec))),
        is_split(optimized_graph(d_split(g1, p, z, codec))),
        is_split_head(optimized_graph(d_split(g1, p, z, codec))),
        is_split_sampler(optimized_graph(d_split(g1, p, z, codec))),
{
    lemma_split_expands(g1, p);
    lemma_full_derived(g1, full_cert(p), p);
    lemma_full_parts(optimized_graph(d_split(g1, p, z, codec)));
}

/// A node a stage instantiates is a node of the whole graph, and the stage is the load stage
/// exactly for load nodes.
pub proof fn lemma_full_stage(g: OperatorGraph, s: StageId, n: GraphNodeId)
    requires
        is_full(g),
        g.stages.contains_key(s),
        g.stages[s].contains(n),
    ensures
        is_full_node(n),
        s == split_stage() || s == load_stage(),
        is_full_load(n) <==> s == load_stage(),
{
    reveal(is_full);
}

/// A serving step instantiates every serving node of the whole graph.
pub proof fn lemma_full_serves(g: OperatorGraph, d: StepGraph, s: StepId, n: GraphNodeId)
    requires
        is_full(g),
        s.0 < d.steps.len(),
        d.steps[s.0 as int].stage == split_stage(),
        is_full_node(n),
        !is_full_load(n),
    ensures
        instantiated(g, d, ValueId { step: s, node: n }),
{
    reveal(is_full);
}

// ---------------------------------------------------------------- The plans' units
/// The serving plan's units: the client-input copies, then the body and head units.
pub proof fn lemma_serve_plan_units(codec: CodecId)
    ensures
        serve_plan(codec).units.len() == 27,
        forall|v: nat, r: nat|
            v < 3 && r < 2 ==> #[trigger] serve_plan(codec).units[(4 * v + r) as int] == (Unit {
                contract: c_inbox(v, r),
                binding: copy_binding(item_target(feed_of(v, codec).node)),
                stream: 2,
            }),
        forall|v: nat, r: nat|
            v < 3 && r < 2 ==> #[trigger] serve_plan(codec).units[(4 * v + 2 + r) as int] == (Unit {
                contract: c_stage(v, r),
                binding: copy_binding(item_target(feed_of(v, codec).node)),
                stream: r,
            }),
        serve_plan(codec).units[12] == local_unit(c_norm(0), norm_names(0), 0),
        serve_plan(codec).units[13] == local_unit(c_norm(1), norm_names(1), 1),
        serve_plan(codec).units[14] == local_unit(c_part(0), part_names(0), 0),
        serve_plan(codec).units[15] == local_unit(c_part(1), part_names(1), 1),
        serve_plan(codec).units[16] == reduce_unit(c_reduce()),
        serve_plan(codec).units[17] == local_unit(c_fnorm(0), fnorm_names(0), 0),
        serve_plan(codec).units[18] == local_unit(c_fnorm(1), fnorm_names(1), 1),
        serve_plan(codec).units[19] == local_unit(c_share(0), share_names(0), 0),
        serve_plan(codec).units[20] == local_unit(c_share(1), share_names(1), 1),
        serve_plan(codec).units[21] == (Unit {
            contract: c_gather(),
            binding: gather_binding(),
            stream: 0,
        }),
        serve_plan(codec).units[22] == (Unit {
            contract: c_permute(0),
            binding: permute_binding(),
            stream: 0,
        }),
        serve_plan(codec).units[23] == (Unit {
            contract: c_permute(1),
            binding: permute_binding(),
            stream: 1,
        }),
        serve_plan(codec).units[24] == (Unit {
            contract: c_sample(),
            binding: sampler_binding(),
            stream: 0,
        }),
        serve_plan(codec).units[25] == (Unit {
            contract: c_readback(),
            binding: copy_binding(item_target(n_token())),
            stream: 0,
        }),
        serve_plan(codec).units[26] == (Unit {
            contract: c_read(),
            binding: read_binding(),
            stream: 2,
        }),
{
    lemma_serve_plan_ingress(codec);
    lemma_serve_plan_body(codec);
}

/// The serving plan has twenty-seven units.
pub proof fn lemma_serve_plan_len(codec: CodecId)
    ensures
        serve_plan(codec).units.len() == 27,
{
    reveal(serve_plan);
    reveal(ingress_units);
    reveal(body_units);
}

/// The serving plan's client-input copies (units 0 to 11).
pub proof fn lemma_serve_plan_ingress(codec: CodecId)
    ensures
        serve_plan(codec).units.len() == 27,
        forall|v: nat, r: nat|
            v < 3 && r < 2 ==> #[trigger] serve_plan(codec).units[(4 * v + r) as int] == (Unit {
                contract: c_inbox(v, r),
                binding: copy_binding(item_target(feed_of(v, codec).node)),
                stream: 2,
            }),
        forall|v: nat, r: nat|
            v < 3 && r < 2 ==> #[trigger] serve_plan(codec).units[(4 * v + 2 + r) as int] == (Unit {
                contract: c_stage(v, r),
                binding: copy_binding(item_target(feed_of(v, codec).node)),
                stream: r,
            }),
{
    lemma_serve_plan_host(codec);
    lemma_serve_plan_stage(codec);
}

/// The host's copies.
pub proof fn lemma_serve_plan_host(codec: CodecId)
    ensures
        serve_plan(codec).units.len() == 27,
        forall|v: nat, r: nat|
            v < 3 && r < 2 ==> #[trigger] serve_plan(codec).units[(4 * v + r) as int] == (Unit {
                contract: c_inbox(v, r),
                binding: copy_binding(item_target(feed_of(v, codec).node)),
                stream: 2,
            }),
{
    reveal(serve_plan);
    reveal(ingress_units);
    reveal(body_units);
    let (a, b) = (ingress_units(codec), body_units(codec));
    assert(a.len() == 12 && b.len() == 15);
    assert forall|v: nat, r: nat| v < 3 && r < 2 implies #[trigger] serve_plan(codec).units[(4 * v
        + r) as int] == (Unit {
        contract: c_inbox(v, r),
        binding: copy_binding(item_target(feed_of(v, codec).node)),
        stream: 2,
    }) by {
        assert((a + b)[(4 * v + r) as int] == a[(4 * v + r) as int]);
    }
}

/// The ranks' copies.
pub proof fn lemma_serve_plan_stage(codec: CodecId)
    ensures
        forall|v: nat, r: nat|
            v < 3 && r < 2 ==> #[trigger] serve_plan(codec).units[(4 * v + 2 + r) as int] == (Unit {
                contract: c_stage(v, r),
                binding: copy_binding(item_target(feed_of(v, codec).node)),
                stream: r,
            }),
{
    reveal(serve_plan);
    reveal(ingress_units);
    let (a, b) = (ingress_units(codec), body_units(codec));
    assert(a.len() == 12);
    assert forall|v: nat, r: nat| v < 3 && r < 2 implies #[trigger] serve_plan(codec).units[(4 * v
        + 2 + r) as int] == (Unit {
        contract: c_stage(v, r),
        binding: copy_binding(item_target(feed_of(v, codec).node)),
        stream: r,
    }) by {
        assert((a + b)[(4 * v + 2 + r) as int] == a[(4 * v + 2 + r) as int]);
    }
}

/// The serving plan's body and head units, the readback and the host's read (units 12 to 26).
pub proof fn lemma_serve_plan_body(codec: CodecId)
    ensures
        serve_plan(codec).units[12] == local_unit(c_norm(0), norm_names(0), 0),
        serve_plan(codec).units[13] == local_unit(c_norm(1), norm_names(1), 1),
        serve_plan(codec).units[14] == local_unit(c_part(0), part_names(0), 0),
        serve_plan(codec).units[15] == local_unit(c_part(1), part_names(1), 1),
        serve_plan(codec).units[16] == reduce_unit(c_reduce()),
        serve_plan(codec).units[17] == local_unit(c_fnorm(0), fnorm_names(0), 0),
        serve_plan(codec).units[18] == local_unit(c_fnorm(1), fnorm_names(1), 1),
        serve_plan(codec).units[19] == local_unit(c_share(0), share_names(0), 0),
        serve_plan(codec).units[20] == local_unit(c_share(1), share_names(1), 1),
        serve_plan(codec).units[21] == (Unit {
            contract: c_gather(),
            binding: gather_binding(),
            stream: 0,
        }),
        serve_plan(codec).units[22] == (Unit {
            contract: c_permute(0),
            binding: permute_binding(),
            stream: 0,
        }),
        serve_plan(codec).units[23] == (Unit {
            contract: c_permute(1),
            binding: permute_binding(),
            stream: 1,
        }),
        serve_plan(codec).units[24] == (Unit {
            contract: c_sample(),
            binding: sampler_binding(),
            stream: 0,
        }),
        serve_plan(codec).units[25] == (Unit {
            contract: c_readback(),
            binding: copy_binding(item_target(n_token())),
            stream: 0,
        }),
        serve_plan(codec).units[26] == (Unit {
            contract: c_read(),
            binding: read_binding(),
            stream: 2,
        }),
{
    reveal(serve_plan);
    reveal(body_units);
    let (a, b) = (ingress_units(codec), body_units(codec));
    assert(a.len() == 12) by {
        reveal(ingress_units);
    }
    assert forall|u: int| 12 <= u < 27 implies (a + b)[u] == b[u - 12] by {}
}

pub proof fn lemma_load_plan_units(codec: CodecId)
    ensures
        load_plan(codec).units.len() == 8,
        load_plan(codec).units[0] == local_unit(c_upload(0), shard_names(w_shard(0)), 2),
        load_plan(codec).units[1] == local_unit(c_upload(1), shard_names(w_shard(1)), 2),
        load_plan(codec).units[2] == (Unit {
            contract: c_wcopy(0),
            binding: copy_binding(shard_target(w_shard(0))),
            stream: 0,
        }),
        load_plan(codec).units[3] == (Unit {
            contract: c_wcopy(1),
            binding: copy_binding(shard_target(w_shard(1))),
            stream: 1,
        }),
        load_plan(codec).units[4] == local_unit(c_hupload(0), shard_names(hw_shard(0)), 2),
        load_plan(codec).units[5] == local_unit(c_hupload(1), shard_names(hw_shard(1)), 2),
        load_plan(codec).units[6] == (Unit {
            contract: c_hcopy(0),
            binding: copy_binding(shard_target(hw_shard(0))),
            stream: 0,
        }),
        load_plan(codec).units[7] == (Unit {
            contract: c_hcopy(1),
            binding: copy_binding(shard_target(hw_shard(1))),
            stream: 1,
        }),
{
    reveal(load_plan);
}

/// The record's plan, units and arguments: plan `q`'s units are the plan's, every unit runs with
/// the record's arguments, and the arguments fit the plan's frame.
proof fn lemma_record_plan(
    w: EvaluationContext,
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
)
    requires
        record_ok(w, d_split(g1, p, z, codec), st),
    ensures
        st.plan < 2,
        st.plan == 0 ==> d_split(g1, p, z, codec).plans[0].units == load_plan(codec).units,
        st.plan == 1 ==> d_split(g1, p, z, codec).plans[1].units == serve_plan(codec).units,
        st.units.len() == d_split(g1, p, z, codec).plans[st.plan as int].units.len(),
        forall|u: int| 0 <= u < st.units.len() ==> (#[trigger] st.units[u]).args == st.args,
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), st.plan, st.args),
{
    lemma_split_frames(g1, p, z, codec);
}

// ---------------------------------------------------------------- Words
/// A unit with no index word in its views or names writes no word it evaluates.
pub proof fn lemma_local_words(l: Local, ln: LocalNames, ev: UnitEvent)
    requires
        local_no_index_words(l, ln),
    ensures
        words_stable(local_contract(l), local_binding(ln), ev),
{
    let (j, jn) = (joint_of(l), joint_names(ln));
    lemma_local_of(l, ln);
    assert forall|p: int| 0 <= p < j.ins.len() implies view_words(
        ev.args,
        #[trigger] j.ins[p],
        jn.ins[p],
    ) == ISet::<Addr>::empty() by {
        assert(view_no_index_words(l.ins[p]) && target_no_index_words(ln.ins[p]));
        lemma_view_reads_no_index_words(ev.args, l.ins[p], ln.ins[p]);
    }
    lemma_view_reads_no_index_words(ev.args, l.out, ln.out);
    assert forall|o: int| 0 <= o < j.outs.len() implies view_words(
        ev.args,
        #[trigger] j.outs[o],
        jn.out,
    ) == ISet::<Addr>::empty() by {
        assert(j.outs[o] == l.out);
    }
    lemma_joint_no_index_words(entry(ev), ev.args, j, jn);
    lemma_joint_words(j, jn, ev);
}

// ---------------------------------------------------------------- Names
/// The load-edge window `[1, 2)` of step `s` has one member only when `s` has a load-edge parent,
/// and the member is it.
proof fn lemma_window_parent(d: StepGraph, s: StepId, n: GraphNodeId)
    requires
        window_steps(d, s, loaded(n).window).len() == 1,
    ensures
        parent(d, s, load_edge()) == Some(window_steps(d, s, loaded(n).window)[0]),
{
    reveal_with_fuel(ancestor, 2);
    reveal_with_fuel(depth, 1);
    if parent(d, s, load_edge()) is None {
        assert(depth(d, s, load_edge()) == 0);
    } else {
        assert(depth(d, s, load_edge()) >= 1);
    }
}

/// Part 0's contract and binding, as `invocation_names_ok` reads them at item `i`.
proof fn lemma_part_shape(d: Deployment, st: PlanInvocation, codec: CodecId, i: int)
    requires
        contract_of(d, st.plan, 14) == local_contract(part_local(0, codec)),
        plan_unit(d, st.plan, 14).binding == local_binding(part_names(0)),
        st.args.ints.contains_key(p_b()),
    ensures
        item_count(entry(st.units[14]), st.args, contract_of(d, st.plan, 14))
            == st.args.ints[p_b()],
        contract_of(d, st.plan, 14).body.len() == 1,
        contract_of(d, st.plan, 14).body[0].args.len() == 2,
        contract_of(d, st.plan, 14).body[0].args[0] == Operand::Input(0),
        contract_of(d, st.plan, 14).inputs[0].members == one_member(),
        contract_of(d, st.plan, 14).inputs[0].pin.get() is None,
        plan_unit(d, st.plan, 14).binding.body_nodes[0] == n_part(0),
        plan_unit(d, st.plan, 14).binding.inputs[0] == load_target(n_slice(0)),
        eval_affine(
            entry(st.units[14]),
            st.args,
            seq![i],
            plan_unit(d, st.plan, 14).binding.item_group,
        ) == Some(-2int),
        eval_affine(
            entry(st.units[14]),
            st.args,
            seq![i],
            plan_unit(d, st.plan, 14).binding.item_index,
        ) == Some(i),
{
    let (l, ln) = (part_local(0, codec), part_names(0));
    let (m, args) = (entry(st.units[14]), st.args);
    lemma_part_local(0, codec);
    lemma_part_names(0);
    lemma_local_contract(l);
    lemma_local_bound(ln);
    lemma_local_port(l, 0);
    lemma_item_target(n_part(0));
    lemma_lin_var(args, Seq::empty(), Var::Param(p_b()), args.ints[p_b()]);
    lemma_aff_without_words(m, args, Seq::empty(), param(p_b()));
    lemma_item_key(m, args, seq![i], n_part(0));
}

/// Part 0's item `i` names a step of this record that instantiates the part.
proof fn lemma_part_step(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    codec: CodecId,
    i: int,
)
    requires
        invocation_names_ok(w, d, st),
        14 < st.units.len(),
        contract_of(d, st.plan, 14) == local_contract(part_local(0, codec)),
        plan_unit(d, st.plan, 14).binding == local_binding(part_names(0)),
        st.args.ints.contains_key(p_b()),
        0 <= i < st.args.ints[p_b()],
    ensures
        st.names.contains_key(ItemKey { group: -2, index: i }),
        item_step(entry(st.units[14]), st.args, st.names, plan_unit(d, st.plan, 14).binding, i)
            == Some(st.names[ItemKey { group: -2, index: i }]),
        instantiated(
            w.operator_graph,
            w.step_graph,
            ValueId { step: st.names[ItemKey { group: -2, index: i }], node: n_part(0) },
        ),
{
    let bd = plan_unit(d, st.plan, 14).binding;
    let (m, args, names) = (entry(st.units[14]), st.args, st.names);
    lemma_part_shape(d, st, codec, i);
    assert(match body_value_id(m, args, names, bd, i, 0) {
        Some(id) => st.steps.contains(id.step) && instantiated(w.operator_graph, w.step_graph, id),
        None => false,
    });
}

/// Part 0's item `i`: the slice port's member clause says the load-edge window has one member, the
/// named load step.
proof fn lemma_part_member(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    codec: CodecId,
    i: int,
)
    requires
        w.operator_graph.nodes[n_part(0)].inputs[0] == loaded(n_slice(0)),
        members_exact(
            w,
            contract_of(d, st.plan, 14),
            plan_unit(d, st.plan, 14).binding,
            st.args,
            st.names,
            entry(st.units[14]),
            i,
            0,
            0,
        ),
        contract_of(d, st.plan, 14) == local_contract(part_local(0, codec)),
        plan_unit(d, st.plan, 14).binding == local_binding(part_names(0)),
        st.args.ints.contains_key(p_b()),
        st.names.contains_key(ItemKey { group: -2, index: i }),
        item_step(entry(st.units[14]), st.args, st.names, plan_unit(d, st.plan, 14).binding, i)
            == Some(st.names[ItemKey { group: -2, index: i }]),
    ensures
        st.names.contains_key(load_key()),
        window_steps(
            w.step_graph,
            st.names[ItemKey { group: -2, index: i }],
            loaded(n_slice(0)).window,
        ).len() == 1,
        window_steps(
            w.step_graph,
            st.names[ItemKey { group: -2, index: i }],
            loaded(n_slice(0)).window,
        )[0] == st.names[load_key()],
{
    let (k, bd) = (contract_of(d, st.plan, 14), plan_unit(d, st.plan, 14).binding);
    let (m, args, names) = (entry(st.units[14]), st.args, st.names);
    let s = names[ItemKey { group: -2, index: i }];
    let ws = window_steps(w.step_graph, s, loaded(n_slice(0)).window);
    lemma_part_shape(d, st, codec, i);
    lemma_one_member(m, args, k.inputs[0], i);
    lemma_exact_first(w, k, bd, args, names, m, i, 0, 0, 0, s);
    lemma_load_member_some(m, args, names, n_slice(0), i);
}

/// A load-step name evaluates to a value only when the load key is named, and then to the load
/// step's.
proof fn lemma_load_member_some(m: Mem, args: Args, names: Names, n: GraphNodeId, i: int)
    ensures
        member_id(m, args, names, load_target(n), i, 0) is Some ==> names.contains_key(load_key())
            && member_id(m, args, names, load_target(n), i, 0) == Some(
            ValueId { step: names[load_key()], node: n },
        ),
{
    lemma_load_key(m, args, seq![i, 0], n);
    lemma_load_target(n);
}

/// A port of one member per item.
proof fn lemma_one_member(m: Mem, args: Args, p: Port, i: int)
    requires
        p.members == one_member(),
        p.pin.get() is None,
    ensures
        member_count(m, args, p, i) == 1,
{
    lemma_no_pin();
    lemma_lin_const(args, seq![i], 1);
    lemma_aff_without_words(m, args, seq![i], lin(1, seq![]));
}

/// A port operand whose member count is one: its one member is the first step of the graph input's
/// window, and the window has one step.
proof fn lemma_exact_first(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    bi: int,
    a: int,
    p: nat,
    s: StepId,
)
    requires
        members_exact(w, k, b, args, names, m, i, bi, a),
        k.body[bi].args[a] == Operand::Input(p),
        item_step(m, args, names, b, i) == Some(s),
        member_count(m, args, k.inputs[p as int], i) == 1,
    ensures
        window_steps(
            w.step_graph,
            s,
            w.operator_graph.nodes[b.body_nodes[bi]].inputs[a].window,
        ).len() == 1,
        member_id(m, args, names, b.inputs[p as int], i, 0) == Some(
            ValueId {
                step: window_steps(
                    w.step_graph,
                    s,
                    w.operator_graph.nodes[b.body_nodes[bi]].inputs[a].window,
                )[0],
                node: w.operator_graph.nodes[b.body_nodes[bi]].inputs[a].source,
            },
        ),
{
}

/// Part 0's item `i`: its load-edge parent is the named load step.
proof fn lemma_part_load(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    codec: CodecId,
    i: int,
)
    requires
        is_split(w.operator_graph),
        members_exact(
            w,
            contract_of(d, st.plan, 14),
            plan_unit(d, st.plan, 14).binding,
            st.args,
            st.names,
            entry(st.units[14]),
            i,
            0,
            0,
        ),
        contract_of(d, st.plan, 14) == local_contract(part_local(0, codec)),
        plan_unit(d, st.plan, 14).binding == local_binding(part_names(0)),
        st.args.ints.contains_key(p_b()),
        st.names.contains_key(ItemKey { group: -2, index: i }),
        item_step(entry(st.units[14]), st.args, st.names, plan_unit(d, st.plan, 14).binding, i)
            == Some(st.names[ItemKey { group: -2, index: i }]),
    ensures
        st.names.contains_key(load_key()),
        loads_from(w.step_graph, st.names[ItemKey { group: -2, index: i }], st.names[load_key()]),
{
    hide(members_exact);
    lemma_part_node(w.operator_graph, 0);
    lemma_part_member(w, d, st, codec, i);
    lemma_window_parent(w.step_graph, st.names[ItemKey { group: -2, index: i }], n_slice(0));
}

/// **Part 0's item `i`, in any serving record**: `invocation_names_ok` names a step for it,
/// instantiating the part, whose load-edge parent is the named load step (the slice port's one
/// member).
proof fn lemma_part_item(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    codec: CodecId,
    i: int,
)
    requires
        is_split(w.operator_graph),
        invocation_names_ok(w, d, st),
        14 < st.units.len(),
        contract_of(d, st.plan, 14) == local_contract(part_local(0, codec)),
        plan_unit(d, st.plan, 14).binding == local_binding(part_names(0)),
        st.args.ints.contains_key(p_b()),
        0 <= i < st.args.ints[p_b()],
    ensures
        st.names.contains_key(ItemKey { group: -2, index: i }),
        st.names.contains_key(load_key()),
        instantiated(
            w.operator_graph,
            w.step_graph,
            ValueId { step: st.names[ItemKey { group: -2, index: i }], node: n_part(0) },
        ),
        loads_from(w.step_graph, st.names[ItemKey { group: -2, index: i }], st.names[load_key()]),
{
    lemma_part_step(w, d, st, codec, i);
    lemma_part_shape(d, st, codec, i);
    lemma_names_exact(w, d, st, 14, i, 0, 0);
    lemma_part_load(w, d, st, codec, i);
}

/// One instance of `invocation_names_ok`'s member clause.
proof fn lemma_names_exact(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
    i: int,
    bi: int,
    a: int,
)
    requires
        invocation_names_ok(w, d, st),
        0 <= u < st.units.len(),
        0 <= i < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)),
        0 <= bi < contract_of(d, st.plan, u).body.len(),
        0 <= a < contract_of(d, st.plan, u).body[bi].args.len(),
    ensures
        members_exact(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
            i,
            bi,
            a,
        ),
{
}

/// Part 0's items name different steps.
proof fn lemma_part_distinct(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    codec: CodecId,
    i: int,
    j: int,
)
    requires
        invocation_names_ok(w, d, st),
        14 < st.units.len(),
        contract_of(d, st.plan, 14) == local_contract(part_local(0, codec)),
        plan_unit(d, st.plan, 14).binding == local_binding(part_names(0)),
        st.args.ints.contains_key(p_b()),
        0 <= i < st.args.ints[p_b()],
        0 <= j < st.args.ints[p_b()],
        i != j,
        st.names.contains_key(ItemKey { group: -2, index: i }),
        st.names.contains_key(ItemKey { group: -2, index: j }),
    ensures
        st.names[(ItemKey { group: -2, index: i })] != st.names[(ItemKey { group: -2, index: j })],
{
    let (l, ln) = (part_local(0, codec), part_names(0));
    let (k, bd) = (contract_of(d, st.plan, 14), plan_unit(d, st.plan, 14).binding);
    let (m, args, names) = (entry(st.units[14]), st.args, st.names);
    lemma_part_local(0, codec);
    lemma_part_names(0);
    lemma_local_contract(l);
    lemma_local_bound(ln);
    lemma_lin_var(args, Seq::empty(), Var::Param(p_b()), args.ints[p_b()]);
    lemma_aff_without_words(m, args, Seq::empty(), param(p_b()));
    assert(item_count(m, args, k) == args.ints[p_b()]);
    lemma_item_key(m, args, seq![i], n_part(0));
    lemma_item_key(m, args, seq![j], n_part(0));
    assert(item_step(m, args, names, bd, i) != item_step(m, args, names, bd, j));
}

/// **The load record's one item**: `invocation_names_ok` names a step for the load key,
/// instantiating rank 0's slice.
proof fn lemma_upload_item(w: EvaluationContext, d: Deployment, st: PlanInvocation, codec: CodecId)
    requires
        invocation_names_ok(w, d, st),
        0 < st.units.len(),
        contract_of(d, st.plan, 0) == local_contract(shard_local(w_shard(0), codec)),
        plan_unit(d, st.plan, 0).binding == local_binding(shard_names(w_shard(0))),
    ensures
        st.names.contains_key(load_key()),
        instantiated(
            w.operator_graph,
            w.step_graph,
            ValueId { step: st.names[load_key()], node: n_slice(0) },
        ),
{
    let (l, ln) = (shard_local(w_shard(0), codec), shard_names(w_shard(0)));
    let (k, bd) = (contract_of(d, st.plan, 0), plan_unit(d, st.plan, 0).binding);
    let (m, args, names) = (entry(st.units[0]), st.args, st.names);
    lemma_local_contract(l);
    lemma_local_bound(ln);
    lemma_lin_const(args, Seq::empty(), 1);
    lemma_aff_without_words(m, args, Seq::empty(), lin(1, seq![]));
    assert(item_count(m, args, k) == 1);
    lemma_load_key(m, args, seq![0int], n_slice(0));
    lemma_load_target(n_slice(0));
    assert(match body_value_id(m, args, names, bd, 0, 0) {
        Some(id) => st.steps.contains(id.step) && instantiated(w.operator_graph, w.step_graph, id),
        None => false,
    });
}

/// The serving record's items: serving steps, all different, loading from the named load step, with
/// the shape's lengths.
pub open spec fn serve_names_ok(w: EvaluationContext, names: Names, z: RunShape, b: nat) -> bool {
    &&& serve_ok(w, names, rank_sizes(z), 0, b)
    &&& serve_ok(w, names, rank_sizes(z), 1, b)
    &&& head_ok(w, names, head_sizes(z), b)
    &&& batch_ok(w, names, b, z.n)
    &&& sampler_names_ok(w, names, 2 * z.share, b)
}

/// The load record's key: a load step, with the shape's lengths.
pub open spec fn load_names_ok(w: EvaluationContext, names: Names, z: RunShape) -> bool {
    &&& load_ok(w, names, rank_sizes(z), 0)
    &&& load_ok(w, names, rank_sizes(z), 1)
    &&& head_load_ok(w, names, head_sizes(z))
}

/// One serving item's facts, from its step being a serving step that loads from the named load
/// step.
proof fn lemma_serve_item_facts(w: EvaluationContext, names: Names, z: RunShape, i: int)
    requires
        is_full(w.operator_graph),
        shape_ok(z),
        shape_lens(w.operator_graph, z),
        names.contains_key(ItemKey { group: -2, index: i }),
        names.contains_key(load_key()),
        names[(ItemKey { group: -2, index: i })].0 < w.step_graph.steps.len(),
        w.step_graph.steps[names[(ItemKey { group: -2, index: i })].0 as int].stage
            == split_stage(),
        loads_from(w.step_graph, names[ItemKey { group: -2, index: i }], names[load_key()]),
    ensures
        serve_item(w, names, rank_sizes(z), 0, i),
        serve_item(w, names, rank_sizes(z), 1, i),
        head_item(w, names, head_sizes(z), i),
        (w.operator_graph.lens)(sum_id(names, i)) == z.n,
        (w.operator_graph.lens)(part_value(names, i, 0)) == z.n,
        (w.operator_graph.lens)(part_value(names, i, 1)) == z.n,
        sampler_item(w, names, 2 * z.share, i),
{
    let s = names[ItemKey { group: -2, index: i }];
    lemma_lens_at(w.operator_graph, z, s);
    lemma_lens_at(w.operator_graph, z, names[load_key()]);
    lemma_full_serves(w.operator_graph, w.step_graph, s, n_token());
}

/// **A one-item serving record's names**: item 0 names a serving step that loads from the named
/// load step.
pub proof fn lemma_one_item_serve_names(w: EvaluationContext, names: Names, z: RunShape)
    requires
        is_full(w.operator_graph),
        shape_ok(z),
        shape_lens(w.operator_graph, z),
        names.contains_key(ItemKey { group: -2, index: 0 }),
        names.contains_key(load_key()),
        names[(ItemKey { group: -2, index: 0 })].0 < w.step_graph.steps.len(),
        w.step_graph.steps[names[(ItemKey { group: -2, index: 0 })].0 as int].stage
            == split_stage(),
        loads_from(w.step_graph, names[ItemKey { group: -2, index: 0 }], names[load_key()]),
    ensures
        serve_names_ok(w, names, z, 1),
{
    lemma_serve_item_facts(w, names, z, 0);
}

/// **A load record's names**: the load key names a load step.
pub proof fn lemma_one_item_load_names(w: EvaluationContext, names: Names, z: RunShape)
    requires
        shape_ok(z),
        shape_lens(w.operator_graph, z),
        names.contains_key(load_key()),
        names[load_key()].0 < w.step_graph.steps.len(),
        w.step_graph.steps[names[load_key()].0 as int].stage == load_stage(),
    ensures
        load_names_ok(w, names, z),
{
    lemma_lens_at(w.operator_graph, z, names[load_key()]);
}

/// Every item of a serving record, and two items name two steps: from part 0's names.
proof fn lemma_serve_items(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    codec: CodecId,
    z: RunShape,
)
    requires
        is_full(w.operator_graph),
        shape_ok(z),
        is_split(w.operator_graph),
        shape_lens(w.operator_graph, z),
        invocation_names_ok(w, d, st),
        14 < st.units.len(),
        contract_of(d, st.plan, 14) == local_contract(part_local(0, codec)),
        plan_unit(d, st.plan, 14).binding == local_binding(part_names(0)),
        st.args.ints.contains_key(p_b()),
    ensures
        forall|i: int|
            #![trigger st.names.contains_key(ItemKey { group: -2, index: i })]
            #![trigger serve_item(w, st.names, rank_sizes(z), 0, i)]
            #![trigger serve_item(w, st.names, rank_sizes(z), 1, i)]
            #![trigger head_item(w, st.names, head_sizes(z), i)]
            #![trigger sampler_item(w, st.names, 2 * z.share, i)]
            0 <= i < st.args.ints[p_b()] ==> {
                &&& st.names.contains_key(ItemKey { group: -2, index: i })
                &&& serve_item(w, st.names, rank_sizes(z), 0, i)
                &&& serve_item(w, st.names, rank_sizes(z), 1, i)
                &&& head_item(w, st.names, head_sizes(z), i)
                &&& (w.operator_graph.lens)(sum_id(st.names, i)) == z.n
                &&& (w.operator_graph.lens)(part_value(st.names, i, 0)) == z.n
                &&& (w.operator_graph.lens)(part_value(st.names, i, 1)) == z.n
                &&& sampler_item(w, st.names, 2 * z.share, i)
                &&& st.names[ItemKey { group: -2, index: i }].0 < w.step_graph.steps.len()
                &&& w.step_graph.steps[st.names[ItemKey { group: -2, index: i }].0 as int].stage
                    == split_stage()
            },
        forall|i: int, j: int|
            0 <= i < st.args.ints[p_b()] && 0 <= j < st.args.ints[p_b()] && i != j
                ==> #[trigger] st.names[(ItemKey { group: -2, index: i })] != #[trigger] st.names[(
            ItemKey { group: -2, index: j })],
{
    let names = st.names;
    let b = st.args.ints[p_b()];
    assert forall|i: int|
        #![trigger names.contains_key(ItemKey { group: -2, index: i })]
        #![trigger serve_item(w, names, rank_sizes(z), 0, i)]
        #![trigger serve_item(w, names, rank_sizes(z), 1, i)]
        #![trigger head_item(w, names, head_sizes(z), i)]
        #![trigger sampler_item(w, names, 2 * z.share, i)]
        0 <= i < b implies {
        &&& names.contains_key(ItemKey { group: -2, index: i })
        &&& serve_item(w, names, rank_sizes(z), 0, i)
        &&& serve_item(w, names, rank_sizes(z), 1, i)
        &&& head_item(w, names, head_sizes(z), i)
        &&& (w.operator_graph.lens)(sum_id(names, i)) == z.n
        &&& (w.operator_graph.lens)(part_value(names, i, 0)) == z.n
        &&& (w.operator_graph.lens)(part_value(names, i, 1)) == z.n
        &&& sampler_item(w, names, 2 * z.share, i)
        &&& names[ItemKey { group: -2, index: i }].0 < w.step_graph.steps.len()
        &&& w.step_graph.steps[names[ItemKey { group: -2, index: i }].0 as int].stage
            == split_stage()
    } by {
        let key = ItemKey { group: -2, index: i };
        lemma_part_item(w, d, st, codec, i);
        let id = ValueId { step: names[key], node: n_part(0) };
        lemma_full_stage(w.operator_graph, w.step_graph.steps[id.step.0 as int].stage, n_part(0));
        lemma_serve_item_facts(w, names, z, i);
    }
    assert forall|i: int, j: int|
        0 <= i < b && 0 <= j < b && i != j implies #[trigger] names[ItemKey { group: -2, index: i }]
        != #[trigger] names[ItemKey { group: -2, index: j }] by {
        lemma_part_item(w, d, st, codec, i);
        lemma_part_item(w, d, st, codec, j);
        lemma_part_distinct(w, d, st, codec, i, j);
    }
}

/// **The serving record's names**, from `invocation_names_ok` at part 0.
proof fn lemma_serve_names(
    w: EvaluationContext,
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
)
    requires
        split_source_ok(g1, p),
        shape_ok(z),
        shape_lens(optimized_graph(d_split(g1, p, z, codec)), z),
        record_ok(w, d_split(g1, p, z, codec), st),
        st.plan == 1,
    ensures
        st.args.ints.contains_key(p_b()),
        1 <= st.args.ints[p_b()] <= z.cap,
        serve_names_ok(w, st.names, z, st.args.ints[p_b()] as nat),
{
    let d = d_split(g1, p, z, codec);
    let names = st.names;
    lemma_optimized_graph_full(g1, p, z, codec);
    lemma_record_plan(w, g1, p, z, codec, st);
    lemma_serve_params(g1, p, z, codec, st.args);
    lemma_serve_plan_len(codec);
    lemma_serve_plan_body(codec);
    lemma_split_contract_at(codec, c_part(0));
    let b = st.args.ints[p_b()];
    assert(contract_of(d, 1, 14) == local_contract(part_local(0, codec)));
    assert(plan_unit(d, 1, 14).binding == local_binding(part_names(0)));
    lemma_serve_items(w, d, st, codec, z);
    assert(serve_ok(w, names, rank_sizes(z), 0, b as nat));
    assert(serve_ok(w, names, rank_sizes(z), 1, b as nat));
    assert(head_ok(w, names, head_sizes(z), b as nat));
    assert(batch_ok(w, names, b as nat, z.n));
    assert(sampler_names_ok(w, names, 2 * z.share, b as nat));
}

/// **The load record's names**, from `invocation_names_ok` at the first upload.
proof fn lemma_load_names(
    w: EvaluationContext,
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
)
    requires
        split_source_ok(g1, p),
        shape_ok(z),
        shape_lens(optimized_graph(d_split(g1, p, z, codec)), z),
        record_ok(w, d_split(g1, p, z, codec), st),
        st.plan == 0,
    ensures
        load_names_ok(w, st.names, z),
{
    lemma_load_step(w, g1, p, z, codec, st);
    lemma_one_item_load_names(w, st.names, z);
}

/// The load record's key names a load step: from `invocation_names_ok` at the first upload.
proof fn lemma_load_step(
    w: EvaluationContext,
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
)
    requires
        split_source_ok(g1, p),
        record_ok(w, d_split(g1, p, z, codec), st),
        st.plan == 0,
    ensures
        w.operator_graph == optimized_graph(d_split(g1, p, z, codec)),
        st.names.contains_key(load_key()),
        st.names[load_key()].0 < w.step_graph.steps.len(),
        w.step_graph.steps[st.names[load_key()].0 as int].stage == load_stage(),
{
    let d = d_split(g1, p, z, codec);
    lemma_optimized_graph_full(g1, p, z, codec);
    lemma_record_plan(w, g1, p, z, codec, st);
    lemma_load_first_unit(d, codec);
    lemma_upload_item(w, d, st, codec);
    let s0 = st.names[load_key()];
    lemma_full_stage(w.operator_graph, w.step_graph.steps[s0.0 as int].stage, n_slice(0));
}

/// The load plan's first unit: the host's cut of the weight's slice 0.
proof fn lemma_load_first_unit(d: Deployment, codec: CodecId)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[0].units == load_plan(codec).units,
    ensures
        contract_of(d, 0, 0) == local_contract(shard_local(w_shard(0), codec)),
        plan_unit(d, 0, 0).binding == local_binding(shard_names(w_shard(0))),
{
    lemma_load_plan_units(codec);
    lemma_split_contract_at(codec, c_upload(0));
}

// ---------------------------------------------------------------- Sizes and buffers
/// Rank `r`'s serving tiles fit the arguments: the body's and the head's.
pub open spec fn rank_args_ok(args: Args, z: RunShape, b: nat, r: nat) -> bool {
    &&& rank_body_args_ok(args, z, b, r)
    &&& rank_head_args_ok(args, z, b, r)
}

pub open spec fn rank_body_args_ok(args: Args, z: RunShape, b: nat, r: nat) -> bool {
    &&& tile_ok(args, t_x(r), b, z.h)
    &&& tile_packed(args, t_norm(r), b, z.h)
    &&& tile_ok(args, t_norm(r), b, z.h)
    &&& tile_ok(args, t_slice(r), b, z.s)
    &&& tile_packed(args, t_fnorm(r), b, z.n)
}

pub open spec fn rank_head_args_ok(args: Args, z: RunShape, b: nat, r: nat) -> bool {
    &&& tile_ok(args, t_hslice(r), b, z.hs)
    &&& tile_packed(args, t_share(r), b, z.share)
    &&& permute_ok(args, r, b, z.share, z.cap)
}

/// The serving units' size and buffer premises.
pub open spec fn serve_args_ok(args: Args, z: RunShape, b: nat) -> bool {
    &&& rank_args_ok(args, z, b, 0)
    &&& rank_args_ok(args, z, b, 1)
    &&& crate::units::args_ok(args, b, z.n)
    &&& gather_ok(args, b, z.share, z.cap)
    &&& sampler_args(args, b, 2 * z.share)
    &&& feeds_placed(args, z.h, b)
    &&& table_ok(args, b_readback(), b)
}

/// The load units' size and buffer premises.
pub open spec fn load_args_ok(args: Args, z: RunShape) -> bool {
    &&& shard_placed(args, w_shard(0), z.w, z.s)
    &&& shard_placed(args, w_shard(1), z.w, z.s)
    &&& shard_placed(args, hw_shard(0), z.hw, z.hs)
    &&& shard_placed(args, hw_shard(1), z.hw, z.hs)
}

/// A serving buffer has a base on its device.
proof fn lemma_serve_base(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    k: nat,
)
    requires
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
        is_serve_buffer(BufferId(k)),
    ensures
        args.base.contains_key(BufferId(k)),
        args.base[BufferId(k)].device == crate::deploy::buffer_device(k),
{
    lemma_split_frames(g1, p, z, codec);
    lemma_serve_frame(z);
    assert(serve_frame(z).buffers.contains_key(BufferId(k)));
}

/// A load buffer has a base.
proof fn lemma_load_base(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    k: nat,
)
    requires
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 0, args),
        is_load_buffer(BufferId(k)),
    ensures
        args.base.contains_key(BufferId(k)),
{
    lemma_split_frames(g1, p, z, codec);
    lemma_load_frame(z);
    assert(load_frame(z).buffers.contains_key(BufferId(k)));
}

/// A load parameter has its pinned value.
proof fn lemma_load_value(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    x: ParamId,
)
    requires
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 0, args),
        is_load_param(x) && x != p_b(),
    ensures
        args.ints.contains_key(x),
        args.ints[x] == shape_value(z, x),
{
    lemma_split_frames(g1, p, z, codec);
    lemma_load_frame(z);
    assert(load_frame(z).params.contains_key(x));
}

/// Rank `r`'s serving buffers have bases (the gather buffer's, the accumulator's and the token
/// table's on device `r`).
proof fn lemma_rank_bases(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
        r < 2,
    ensures
        args.base.contains_key(t_x(r).buffer),
        args.base.contains_key(t_norm(r).buffer),
        args.base.contains_key(t_slice(r).buffer),
        args.base.contains_key(t_hslice(r).buffer),
        args.base.contains_key(t_share(r).buffer),
        args.base.contains_key(t_logits(r).buffer),
        args.base.contains_key(t_token(r).buffer),
        args.base.contains_key(b_words(r)),
        args.base.contains_key(b_pos(r)),
        args.base[b_token(r)].device == DeviceId(r),
        args.base.contains_key(b_gather(r)),
        args.base[b_gather(r)].device == DeviceId(r),
        args.base.contains_key(b_acc(r)),
        args.base[b_acc(r)].device == DeviceId(r),
        args.base.contains_key(t_fnorm(r).buffer),
{
    lemma_rank_body_bases(g1, p, z, codec, args, r);
    lemma_rank_head_bases(g1, p, z, codec, args, r);
}

proof fn lemma_rank_body_bases(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
        r < 2,
    ensures
        args.base.contains_key(t_x(r).buffer),
        args.base.contains_key(t_norm(r).buffer),
        args.base.contains_key(t_slice(r).buffer),
        args.base.contains_key(b_acc(r)),
        args.base[b_acc(r)].device == DeviceId(r),
        args.base.contains_key(t_fnorm(r).buffer),
{
    lemma_serve_base(g1, p, z, codec, args, 20 + r);
    lemma_serve_base(g1, p, z, codec, args, 22 + r);
    lemma_serve_base(g1, p, z, codec, args, 24 + r);
    lemma_serve_base(g1, p, z, codec, args, 10 + r);
    lemma_serve_base(g1, p, z, codec, args, 50 + r);
}

proof fn lemma_rank_head_bases(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
        r < 2,
    ensures
        args.base.contains_key(t_hslice(r).buffer),
        args.base.contains_key(t_share(r).buffer),
        args.base.contains_key(t_logits(r).buffer),
        args.base.contains_key(t_token(r).buffer),
        args.base.contains_key(b_words(r)),
        args.base.contains_key(b_pos(r)),
        args.base[b_token(r)].device == DeviceId(r),
        args.base.contains_key(b_gather(r)),
        args.base[b_gather(r)].device == DeviceId(r),
{
    lemma_rank_head_value_bases(g1, p, z, codec, args, r);
    lemma_serve_base(g1, p, z, codec, args, 42 + r);
    lemma_serve_base(g1, p, z, codec, args, 44 + r);
    lemma_serve_base(g1, p, z, codec, args, 46 + r);
}

/// Rank `r`'s head slice, share, gather and logits buffers have bases.
proof fn lemma_rank_head_value_bases(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
        r < 2,
    ensures
        args.base.contains_key(t_hslice(r).buffer),
        args.base.contains_key(t_share(r).buffer),
        args.base.contains_key(t_logits(r).buffer),
        args.base.contains_key(b_gather(r)),
        args.base[b_gather(r)].device == DeviceId(r),
{
    lemma_serve_base(g1, p, z, codec, args, 30 + r);
    lemma_serve_base(g1, p, z, codec, args, 34 + r);
    lemma_serve_base(g1, p, z, codec, args, 36 + r);
    lemma_serve_base(g1, p, z, codec, args, 40 + r);
}

/// Rank `r`'s serving premises.
proof fn lemma_rank_args(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        shape_ok(z),
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
        r < 2,
    ensures
        rank_args_ok(args, z, args.ints[p_b()] as nat, r),
{
    lemma_rank_body_args(g1, p, z, codec, args, r);
    lemma_rank_head_args(g1, p, z, codec, args, r);
}

proof fn lemma_rank_body_args(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        shape_ok(z),
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
        r < 2,
    ensures
        rank_body_args_ok(args, z, args.ints[p_b()] as nat, r),
{
    lemma_serve_params(g1, p, z, codec, args);
    lemma_rank_bases(g1, p, z, codec, args, r);
    assert(args.ints.contains_key(p_h()) && args.ints.contains_key(p_hrow())
        && args.ints.contains_key(p_xrow()) && args.ints.contains_key(p_s()));
    assert(args.ints.contains_key(p_same()) && args.ints.contains_key(p_n())
        && args.ints.contains_key(p_row()));
}

proof fn lemma_rank_head_args(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        shape_ok(z),
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
        r < 2,
    ensures
        rank_head_args_ok(args, z, args.ints[p_b()] as nat, r),
{
    lemma_serve_params(g1, p, z, codec, args);
    lemma_rank_bases(g1, p, z, codec, args, r);
    assert(args.ints.contains_key(p_same()) && args.ints.contains_key(p_hs()));
    assert(args.ints.contains_key(p_share()) && args.ints.contains_key(p_shrow()));
    assert(args.ints.contains_key(p_v()) && args.ints.contains_key(p_vrow())
        && args.ints.contains_key(p_nshare()));
    assert(args.ints.contains_key(p_qstride()) && args.ints.contains_key(p_world()));
}

/// The client values' buffers: inbox, staging and the ranks' own, placed with the batch's rows.
proof fn lemma_feeds_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        shape_ok(z),
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
    ensures
        feeds_placed(args, z.h, args.ints[p_b()] as nat),
{
    reveal(feeds_placed);
    lemma_serve_params(g1, p, z, codec, args);
    lemma_feed_bases(g1, p, z, codec, args);
    lemma_rank_bases(g1, p, z, codec, args, 0);
    lemma_rank_bases(g1, p, z, codec, args, 1);
    assert(args.ints.contains_key(p_h()) && args.ints.contains_key(p_hrow())
        && args.ints.contains_key(p_xrow()));
}

proof fn lemma_feed_bases(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId, args: Args)
    requires
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
    ensures
        forall|k: nat| 74 <= k < 83 ==> #[trigger] args.base.contains_key(BufferId(k)),
{
    assert forall|k: nat| 74 <= k < 83 implies #[trigger] args.base.contains_key(BufferId(k)) by {
        lemma_serve_base(g1, p, z, codec, args, k);
    }
}

/// **The serving arguments' premises**: the frame pins every size and gives every buffer a base on
/// its device.
pub proof fn lemma_serve_args(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        shape_ok(z),
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 1, args),
    ensures
        args.ints.contains_key(p_b()),
        1 <= args.ints[p_b()] <= z.cap,
        serve_args_ok(args, z, args.ints[p_b()] as nat),
{
    lemma_serve_params(g1, p, z, codec, args);
    lemma_rank_args(g1, p, z, codec, args, 0);
    lemma_rank_args(g1, p, z, codec, args, 1);
    lemma_rank_bases(g1, p, z, codec, args, 0);
    lemma_rank_bases(g1, p, z, codec, args, 1);
    assert(args.ints.contains_key(p_n()) && args.ints.contains_key(p_row())
        && args.ints.contains_key(p_share()));
    assert(args.ints.contains_key(p_shrow()) && args.ints.contains_key(p_v())
        && args.ints.contains_key(p_vrow()));
    assert(args.ints.contains_key(p_nshare()) && args.ints.contains_key(p_qstride()));
    lemma_feeds_placed(g1, p, z, codec, args);
    lemma_serve_base(g1, p, z, codec, args, b_readback().0);
}

/// **The load arguments' premises**.
pub proof fn lemma_load_args(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        coral_spec::execution::plan_verifier::args_ok(d_split(g1, p, z, codec), 0, args),
    ensures
        load_args_ok(args, z),
{
    lemma_load_value(g1, p, z, codec, args, p_s());
    lemma_load_value(g1, p, z, codec, args, p_w());
    lemma_load_value(g1, p, z, codec, args, p_same());
    lemma_load_value(g1, p, z, codec, args, p_hs());
    lemma_load_value(g1, p, z, codec, args, p_hw());
    lemma_load_base(g1, p, z, codec, args, 24);
    lemma_load_base(g1, p, z, codec, args, 25);
    lemma_load_base(g1, p, z, codec, args, 26);
    lemma_load_base(g1, p, z, codec, args, 30);
    lemma_load_base(g1, p, z, codec, args, 31);
    lemma_load_base(g1, p, z, codec, args, 32);
    lemma_load_base(g1, p, z, codec, args, 70);
    lemma_load_base(g1, p, z, codec, args, 71);
    lemma_load_base(g1, p, z, codec, args, 72);
    lemma_load_base(g1, p, z, codec, args, 73);
}

// ---------------------------------------------------------------- The serving units
/// What every serving unit's binding takes. Opaque: each unit lemma reveals it.
#[verifier::opaque]
pub open spec fn serve_ctx(
    w: EvaluationContext,
    args: Args,
    names: Names,
    z: RunShape,
    b: nat,
) -> bool {
    &&& shape_ok(z)
    &&& is_split(w.operator_graph) && is_split_head(w.operator_graph) && is_split_sampler(
        w.operator_graph,
    )
    &&& serve_args_ok(args, z, b)
    &&& serve_names_ok(w, names, z, b)
}

proof fn lemma_norm_binds(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
        r < 2,
    ensures
        binding_ok(
            w,
            local_contract(norm_local(r, codec)),
            local_binding(norm_names(r)),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(local_contract(norm_local(r, codec)), local_binding(norm_names(r)), ev),
{
    reveal(serve_ctx);
    assert(rank_args_ok(ev.args, z, b, r));
    assert(serve_ok(w, names, rank_sizes(z), r, b));
    lemma_norm_ok(w, r, codec, ev.args, names, entry(ev), rank_sizes(z), b);
    lemma_local_words(norm_local(r, codec), norm_names(r), ev);
}

proof fn lemma_part_binds(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
        r < 2,
    ensures
        binding_ok(
            w,
            local_contract(part_local(r, codec)),
            local_binding(part_names(r)),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(local_contract(part_local(r, codec)), local_binding(part_names(r)), ev),
{
    reveal(serve_ctx);
    assert(rank_args_ok(ev.args, z, b, r));
    assert(serve_ok(w, names, rank_sizes(z), r, b));
    lemma_part_ok(w, r, codec, ev.args, names, entry(ev), rank_sizes(z), b);
    lemma_local_words(part_local(r, codec), part_names(r), ev);
}

proof fn lemma_reduce_binds(
    w: EvaluationContext,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
    ensures
        binding_ok(w, reduce_contract(codec), reduce_binding(), ev.args, names, entry(ev)),
        words_stable(reduce_contract(codec), reduce_binding(), ev),
{
    reveal(serve_ctx);
    lemma_reduce_binding(w, codec, ev.args, names, entry(ev), b, z.n);
    lemma_reduce_words(codec, ev);
}

proof fn lemma_share_binds(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
        r < 2,
    ensures
        binding_ok(
            w,
            local_contract(share_local(r, codec)),
            local_binding(share_names(r)),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(local_contract(share_local(r, codec)), local_binding(share_names(r)), ev),
{
    reveal(serve_ctx);
    assert(rank_args_ok(ev.args, z, b, r));
    lemma_share_ok(w, r, codec, ev.args, names, entry(ev), head_sizes(z), b);
    lemma_local_words(share_local(r, codec), share_names(r), ev);
}

proof fn lemma_fnorm_binds(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
        r < 2,
    ensures
        binding_ok(
            w,
            local_contract(fnorm_local(r, codec)),
            local_binding(fnorm_names(r)),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(local_contract(fnorm_local(r, codec)), local_binding(fnorm_names(r)), ev),
{
    reveal(serve_ctx);
    assert(rank_args_ok(ev.args, z, b, r));
    lemma_fnorm_ok(w, r, codec, ev.args, names, entry(ev), head_sizes(z), b);
    lemma_local_words(fnorm_local(r, codec), fnorm_names(r), ev);
}

/// A value's names from their three clauses (stated over a plain length, so the definition's type
/// guard holds).
proof fn lemma_feed_names_intro(
    w: EvaluationContext,
    names: Names,
    node: GraphNodeId,
    n: nat,
    b: nat,
)
    requires
        0 < n,
        forall|i: int|
            #![trigger names.contains_key(ItemKey { group: -2, index: i })]
            0 <= i < b ==> names.contains_key(ItemKey { group: -2, index: i }) && (
            w.operator_graph.lens)(step_id(names, i, node)) == n,
        forall|i: int, j: int|
            0 <= i < b && 0 <= j < b && i != j ==> #[trigger] names[(ItemKey {
                group: -2,
                index: i,
            })] != #[trigger] names[(ItemKey { group: -2, index: j })],
    ensures
        feed_names(w, names, node, n, b),
{
    reveal(feed_names);
}

/// Value `v`'s length on each step and the batch's distinct steps, from the serving names.
proof fn lemma_feed_names_of(
    w: EvaluationContext,
    names: Names,
    z: RunShape,
    b: nat,
    v: nat,
    codec: CodecId,
)
    requires
        shape_ok(z),
        serve_names_ok(w, names, z, b),
        v < 3,
    ensures
        feed_names(
            w,
            names,
            feed(client_of(v), z.h, sample_codecs(codec)).node,
            feed(client_of(v), z.h, sample_codecs(codec)).len,
            b,
        ),
{
    let f = feed(client_of(v), z.h, sample_codecs(codec));
    let (node, n): (GraphNodeId, nat) = if v == 0 {
        (n_x(), z.h)
    } else if v == 1 {
        (n_words(), words())
    } else {
        (n_pos(), 1)
    };
    assert(f.node == node && f.len == n);
    assert(serve_ok(w, names, rank_sizes(z), 0, b));
    assert forall|i: int|
        #![trigger names.contains_key(ItemKey { group: -2, index: i })]
        0 <= i < b implies names.contains_key(ItemKey { group: -2, index: i }) && (
    w.operator_graph.lens)(step_id(names, i, node)) == n by {
        assert(serve_item(w, names, rank_sizes(z), 0, i));
        assert(sampler_item(w, names, 2 * z.share, i));
    }
    lemma_feed_names_intro(w, names, node, n, b);
}

/// A feed's copies and node do not depend on the row length it states.
proof fn lemma_feed_len_free(v: nat, r: nat, h: nat, c: SampleCodecs)
    requires
        v < 3,
    ensures
        inbox_contract(client_of(v), r, h, c) == inbox_contract(client_of(v), r, 0, c),
        stage_contract(client_of(v), r, h, c) == stage_contract(client_of(v), r, 0, c),
        inbox_copy(feed(client_of(v), h, c), r) == inbox_copy(feed(client_of(v), 0, c), r),
        stage_copy(feed(client_of(v), h, c), r) == stage_copy(feed(client_of(v), 0, c), r),
        feed(client_of(v), h, c).node == feed(client_of(v), 0, c).node,
{
}

proof fn lemma_inbox_binds(
    w: EvaluationContext,
    v: nat,
    r: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
        v < 3,
        r < 2,
    ensures
        binding_ok(
            w,
            inbox_contract(client_of(v), r, 0, sample_codecs(codec)),
            copy_binding(item_target(feed_of(v, codec).node)),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(
            inbox_contract(client_of(v), r, 0, sample_codecs(codec)),
            copy_binding(item_target(feed_of(v, codec).node)),
            ev,
        ),
{
    reveal(serve_ctx);
    let (c, cv) = (sample_codecs(codec), client_of(v));
    let f = feed(cv, z.h, c);
    lemma_feed_names_of(w, names, z, b, v, codec);
    lemma_feed_len_free(v, r, z.h, c);
    lemma_inbox_copy_ok(w, cv, r, c, ev.args, names, entry(ev), z.h, b);
    lemma_copy_words(inbox_copy(f, r), item_target(f.node), ev);
}

proof fn lemma_stage_binds(
    w: EvaluationContext,
    v: nat,
    r: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
        v < 3,
        r < 2,
    ensures
        binding_ok(
            w,
            stage_contract(client_of(v), r, 0, sample_codecs(codec)),
            copy_binding(item_target(feed_of(v, codec).node)),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(
            stage_contract(client_of(v), r, 0, sample_codecs(codec)),
            copy_binding(item_target(feed_of(v, codec).node)),
            ev,
        ),
{
    reveal(serve_ctx);
    let (c, cv) = (sample_codecs(codec), client_of(v));
    let f = feed(cv, z.h, c);
    lemma_feed_names_of(w, names, z, b, v, codec);
    lemma_feed_len_free(v, r, z.h, c);
    lemma_stage_copy_ok(w, cv, r, c, ev.args, names, entry(ev), z.h, b);
    lemma_fact_words(stage_copy(f, r), feed_facts(cv, b_rank(cv, r)), item_target(f.node), ev);
}

proof fn lemma_gather_binds(
    w: EvaluationContext,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
    ensures
        binding_ok(w, gather_contract(codec), gather_binding(), ev.args, names, entry(ev)),
        words_stable(gather_contract(codec), gather_binding(), ev),
{
    reveal(serve_ctx);
    lemma_gather_binding_ok(w, codec, ev.args, names, entry(ev), head_sizes(z), b, z.share, z.cap);
    lemma_gather_fields(codec);
    lemma_gather_joint(codec);
    lemma_gather_no_index_words(ev.args, codec);
    lemma_joint_no_index_words(entry(ev), ev.args, gather_joint(codec), gather_names());
    lemma_joint_words(gather_joint(codec), gather_names(), ev);
}

proof fn lemma_permute_binds(
    w: EvaluationContext,
    q: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
        q < 2,
    ensures
        binding_ok(w, permute_contract(q, codec), permute_binding(), ev.args, names, entry(ev)),
        words_stable(permute_contract(q, codec), permute_binding(), ev),
{
    reveal(serve_ctx);
    assert(rank_args_ok(ev.args, z, b, q));
    lemma_permute_copy(q, codec);
    lemma_permute_ok(w, q, codec, ev.args, names, entry(ev), head_sizes(z), b, z.share, z.cap);
    lemma_copy_binding(
        w,
        permute_copy(q, codec),
        item_target(n_logits()),
        ev.args,
        names,
        entry(ev),
        b,
    );
    lemma_copy_words(permute_copy(q, codec), item_target(n_logits()), ev);
}

/// The token readback copies rank 0's tokens, one an item, to the host's token buffer.
proof fn lemma_readback_binds(
    w: EvaluationContext,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
    ensures
        binding_ok(
            w,
            copy_contract(readback_copy(codec)),
            copy_binding(item_target(n_token())),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(copy_contract(readback_copy(codec)), copy_binding(item_target(n_token())), ev),
{
    reveal(serve_ctx);
    let (c, sc, m) = (readback_copy(codec), sample_codecs(codec), entry(ev));
    lemma_feed_table(m, ev.args, b_token(0), 8, 1, sc.long, b);
    lemma_feed_table(m, ev.args, b_readback(), 8, 1, sc.long, b);
    assert forall|i: int|
        #![trigger names.contains_key(ItemKey { group: -2, index: i })]
        0 <= i < b implies names.contains_key(ItemKey { group: -2, index: i }) && (
    w.operator_graph.lens)(step_id(names, i, n_token())) == 1 by {
        assert(sampler_item(w, names, 2 * z.share, i));
    }
    lemma_feed_names_intro(w, names, n_token(), 1, b);
    lemma_feed_copy_ok(w, c, n_token(), ev.args, names, m, 1, b);
    lemma_copy_words(c, item_target(n_token()), ev);
}

proof fn lemma_sampler_binds(
    w: EvaluationContext,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
    b: nat,
)
    requires
        serve_ctx(w, ev.args, names, z, b),
    ensures
        binding_ok(
            w,
            sampler_contract(sample_codecs(codec)),
            sampler_binding(),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(sampler_contract(sample_codecs(codec)), sampler_binding(), ev),
{
    reveal(serve_ctx);
    lemma_sampler_ok(w, sample_codecs(codec), ev.args, names, entry(ev), b, 2 * z.share);
    lemma_sampler_words(sample_codecs(codec), ev);
}

/// What a serving unit's lemma takes of the record.
pub open spec fn serve_at(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
) -> bool {
    &&& st.plan == 1
    &&& d.contracts == split_contracts(codec)
    &&& d.plans.len() == 2
    &&& d.plans[1].units == serve_plan(codec).units
    &&& 0 <= u < st.units.len()
    &&& st.units[u].args == st.args
    &&& serve_ctx(w, st.args, st.names, z, st.args.ints[p_b()] as nat)
}

// ---------------------------------------------------------------- The load units
/// What every load unit's binding takes. Opaque: each unit lemma reveals it.
#[verifier::opaque]
pub open spec fn load_ctx(w: EvaluationContext, args: Args, names: Names, z: RunShape) -> bool {
    &&& is_split(w.operator_graph) && is_split_head(w.operator_graph)
    &&& load_args_ok(args, z)
    &&& load_names_ok(w, names, z)
}

/// What a load unit's lemma takes of the record.
pub open spec fn load_at(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
) -> bool {
    &&& st.plan == 0
    &&& d.contracts == split_contracts(codec)
    &&& d.plans.len() == 2
    &&& d.plans[0].units == load_plan(codec).units
    &&& 0 <= u < st.units.len()
    &&& st.units[u].args == st.args
    &&& load_ctx(w, st.args, st.names, z)
}

// ---------------------------------------------------------------- The check holds
/// **The startup binding check holds for the two-GPU deployment**: in every valid record of either
/// plan, every unit's binding is valid at its entry and its writes move no index word it evaluates.
/// Premises: those on the reference graph, a proper shape, and the optimized graph's value lengths
/// being that shape.
pub proof fn lemma_split_bindings(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        split_source_ok(g1, p),
        shape_ok(z),
        shape_lens(optimized_graph(d_split(g1, p, z, codec)), z),
    ensures
        bindings_hold(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    assert forall|w: EvaluationContext, st: PlanInvocation, u: int|
        record_ok(w, d, st) && 0 <= u < st.units.len() && all_int_pre(
            contract_of(d, st.plan, u),
            st.units[u],
        ) implies #[trigger] unit_binds(w, d, st, u) by {
        lemma_record_plan(w, g1, p, z, codec, st);
        if st.plan == 0 {
            lemma_load_unit(w, g1, p, z, codec, st, u);
        } else {
            lemma_serve_unit(w, g1, p, z, codec, st, u);
        }
    }
}

/// **The core's bindings check holds** (`bindings_static_ok`, part of `seal`): it is
/// `bindings_hold` as the core states it.
pub proof fn lemma_split_bindings_static(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
)
    requires
        split_source_ok(g1, p),
        shape_ok(z),
        shape_lens(optimized_graph(d_split(g1, p, z, codec)), z),
    ensures
        bindings_static_ok(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_split_bindings(g1, p, z, codec);
    assert forall|w: EvaluationContext, st: PlanInvocation, u: int|
        #![trigger invocation_names_ok(w, d, st), st.units[u]]
        w.operator_graph == optimized_graph(d) && step_graph_wf(w.step_graph)
            && invocation_shape_ok(d, st) && invocation_args_ok(d, st) && invocation_names_ok(
            w,
            d,
            st,
        ) && 0 <= u < st.units.len() && all_int_pre(
            contract_of(d, st.plan, u),
            st.units[u],
        ) implies {
        &&& binding_ok(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
        )
        &&& words_stable(contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding, st.units[u])
    } by {
        assert(record_ok(w, d, st));
        assert(unit_binds(w, d, st, u));
    }
}

} // verus!
