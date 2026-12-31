//! The concrete runs, the naming half of each record's validity: `invocations_names_ok` for
//! `b1_run_with(clean)`, with no premise (`optimized_graph::lemma_b1_expand_facts` gives the shape
//! of the optimized graph).
//!
//! Per record `k`: every unit's item runs step `k` (the load key at step 0, `(0, pos)` elsewhere)
//! and its body values and port members are values of the optimized graph that the step graph
//! instantiates (`names::b1_bind_members`, per contract); every port is a current-step, load-step
//! or KV-window target with no zero guard; no two units of a plan share a body node (`b1_owner`);
//! and every input of a value the record instantiates is itself instantiated (the optimized graph's
//! table against the step graph's windows). The optimized graph has no history, so no step is a
//! padding step.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use crate::bindings::*;
use crate::chains::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::optimized_graph::*;
use crate::layout::*;
use crate::model::*;
use crate::names::*;
use crate::plans::*;
use crate::run::*;
use crate::run_with::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

/// The world `invocations_names_ok` checks a concrete run's records in.
pub open spec fn b1_nworld(clean: bool) -> EvaluationContext {
    EvaluationContext {
        operator_graph: optimized_graph(b1_deployment()),
        step_graph: b1_run_with(clean).step_graph,
        policy: arbitrary(),
        codecs: b1_codecs(),
        ingress: b1_run_with(clean).ingress,
        weights: b1_run_with(clean).weights,
    }
}

/// The world's graph is the optimized graph with the table's shape and no history, over the
/// miniature's step graph.
pub proof fn lemma_b1_nworld(clean: bool)
    ensures
        b1_expand_facts(),
        b1_optimized_graph_shape(b1_nworld(clean).operator_graph),
        b1_nworld(clean).operator_graph == derive(b1_reference_graph(), b1_cert()),
        b1_nworld(clean).operator_graph.padding.pad is None,
        b1_nworld(clean).step_graph == b1_step_graph(),
{
    reveal(b1_expand_facts);
    lemma_b1_expand_facts();
    lemma_b1_deployment();
    lemma_b1_optimized_graph_shape_from_expand();
    lemma_b1_rw_fields(clean);
    reveal(b1_reference_graph);
}

// --------------------------------------------------------- Nodes and stages of the optimized graph
/// The stage of step `s` holds base node `b`.
pub open spec fn b1_stage_has(s: nat, b: nat) -> bool {
    if s == 0 {
        b1_in_load(b)
    } else if s == 1 {
        b1_in_prefill(b)
    } else {
        b1_in_decode(b)
    }
}

/// A node of the optimized graph is instantiated at step `s` exactly when its base is in step `s`'s
/// stage.
pub proof fn lemma_b1_inst_at(g: OperatorGraph, s: nat, n: GraphNodeId)
    requires
        b1_optimized_graph_shape(g),
        s < 4,
        b1_optimized_graph_id(n),
    ensures
        instantiated(g, b1_step_graph(), ValueId { step: StepId(s), node: n }) == b1_stage_has(
            s,
            n.base,
        ),
{
    reveal(b1_optimized_graph_shape);
    assert(b1_step_graph().steps.len() == 4);
    assert(b1_step_graph().steps[s as int].stage == if s == 0 {
        b1_stage_load()
    } else if s == 1 {
        b1_stage_prefill()
    } else {
        b1_stage_decode()
    });
}

/// Input `inp` read at step `s`: a current-step input of a node of `s`'s stage, a load-step input
/// of a weight or the table, or (at a decode step) the prefix window of a node both prefill and
/// decode run.
pub open spec fn b1_input_at(s: nat, inp: Input) -> bool {
    &&& s >= 1
    &&& b1_optimized_graph_id(inp.source)
    &&& {
        ||| inp == b1_cur(inp.source) && b1_stage_has(s, inp.source.base)
        ||| inp == b1_load(inp.source) && b1_in_load(inp.source.base)
        ||| inp == b1_prefix(inp.source) && s >= 2 && b1_in_prefill(inp.source.base)
            && b1_in_decode(inp.source.base)
    }
}

/// The inputs of the prefill step's nodes.
pub proof fn lemma_b1_inputs_pre(n: GraphNodeId, i: int)
    requires
        b1_optimized_graph_id(n),
        b1_in_prefill(n.base),
        0 <= i < b1_optimized_graph_node(n).inputs.len(),
    ensures
        b1_input_at(1, b1_optimized_graph_node(n).inputs[i]),
{
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
}

/// The inputs of a decode step's nodes, bases below 8.
pub proof fn lemma_b1_inputs_dec_bases_below_8(s: nat, n: GraphNodeId, i: int)
    requires
        2 <= s < 4,
        b1_optimized_graph_id(n),
        b1_in_decode(n.base),
        n.base < 8,
        0 <= i < b1_optimized_graph_node(n).inputs.len(),
    ensures
        b1_input_at(s, b1_optimized_graph_node(n).inputs[i]),
{
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
}

/// The inputs of a decode step's nodes, bases 8 and up.
pub proof fn lemma_b1_inputs_dec_bases_from_8(s: nat, n: GraphNodeId, i: int)
    requires
        2 <= s < 4,
        b1_optimized_graph_id(n),
        b1_in_decode(n.base),
        n.base >= 8,
        0 <= i < b1_optimized_graph_node(n).inputs.len(),
    ensures
        b1_input_at(s, b1_optimized_graph_node(n).inputs[i]),
{
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
}

/// The load step's nodes have no inputs.
pub proof fn lemma_b1_inputs_load(n: GraphNodeId)
    requires
        b1_optimized_graph_id(n),
        b1_in_load(n.base),
    ensures
        b1_optimized_graph_node(n).inputs.len() == 0,
{
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
}

/// Every input of a node of step `s`'s stage in the optimized graph is instantiated at each step of
/// its window.
pub proof fn lemma_b1_node_inputs(g: OperatorGraph, s: nat, n: GraphNodeId, i: int, j: int)
    requires
        b1_optimized_graph_shape(g),
        s < 4,
        b1_optimized_graph_id(n),
        b1_stage_has(s, n.base),
        0 <= i < b1_optimized_graph_node(n).inputs.len(),
        0 <= j < window_steps(
            b1_step_graph(),
            StepId(s),
            b1_optimized_graph_node(n).inputs[i].window,
        ).len(),
    ensures
        instantiated(
            g,
            b1_step_graph(),
            ValueId {
                step: window_steps(
                    b1_step_graph(),
                    StepId(s),
                    b1_optimized_graph_node(n).inputs[i].window,
                )[j],
                node: b1_optimized_graph_node(n).inputs[i].source,
            },
        ),
{
    let inp = b1_optimized_graph_node(n).inputs[i];
    if s == 0 {
        lemma_b1_inputs_load(n);
    } else if s == 1 {
        lemma_b1_inputs_pre(n, i);
    } else if n.base < 8 {
        lemma_b1_inputs_dec_bases_below_8(s, n, i);
    } else {
        lemma_b1_inputs_dec_bases_from_8(s, n, i);
    }
    let src = inp.source;
    if inp == b1_cur(src) {
        lemma_b1_win_cur(s, src);
        lemma_b1_inst_at(g, s, src);
    } else if inp == b1_load(src) {
        lemma_b1_win_load(s, src);
        lemma_b1_inst_at(g, 0, src);
    } else {
        lemma_b1_win_prefix(s, src);
        lemma_b1_inst_at(g, 1, src);
        lemma_b1_inst_at(g, s, src);
    }
}

// ---------------------------------------------------------------- One record's units
/// Record `k`'s fields, and the entry memory of its unit `u`.
pub proof fn lemma_b1_rw_unit_at(clean: bool, k: nat, u: int)
    requires
        k < 4,
        0 <= u < b1_run_with(clean).invocations[k as int].units.len(),
    ensures
        b1_run_with(clean).invocations[k as int].plan == b1_plan_idx(k),
        b1_run_with(clean).invocations[k as int].args == b1_args(k),
        b1_run_with(clean).invocations[k as int].names == b1_names(k),
        b1_run_with(clean).invocations[k as int].steps == seq![StepId(k)],
        b1_run_with(clean).invocations[k as int].units.len() == b1_n_units(k),
        u < b1_n_units(k),
        entry(b1_run_with(clean).invocations[k as int].units[u]) == b1_mem_at(
            clean,
            b1_sidx(k, b1_ev_index(k, u as nat, 0)),
        ),
        b1_run_with(clean).invocations[k as int].units[u].args == b1_args(k),
{
    lemma_b1_rw_step(clean, k as int);
    lemma_b1_run_record_fields(clean, k);
    assert(b1_run_record(clean, k).units[u] == b1_run_unit_event(clean, k, u as nat));
    lemma_b1_run_unit_event(clean, k, u as nat);
}

/// Plan `b1_plan_idx(k)` has `b1_n_units(k)` units; unit `u` has contract `b1_index` and its
/// binding, and that index is one the plan runs (the table only at step 0; the page-table write,
/// norm copy 0 and `kv` at step 1).
pub proof fn lemma_b1_plan_unit(k: nat, u: int)
    requires
        k < 4,
        0 <= u < b1_n_units(k),
    ensures
        b1_deployment().plans.len() == 3,
        b1_deployment().plans[b1_plan_idx(k) as int].units.len() == b1_n_units(k),
        contract_of(b1_deployment(), b1_plan_idx(k), u) == b1_contract_of(
            b1_index(b1_plan_idx(k), u as nat),
        ),
        plan_unit(b1_deployment(), b1_plan_idx(k), u).binding == b1_binding_of(
            b1_index(b1_plan_idx(k), u as nat),
        ),
        b1_index(b1_plan_idx(k), u as nat) < 17,
        k == 0 <==> b1_index(b1_plan_idx(k), u as nat) == 0,
        k == 1 ==> b1_index(b1_plan_idx(k), u as nat) == 14 || b1_index(b1_plan_idx(k), u as nat)
            == 1 || b1_index(b1_plan_idx(k), u as nat) == 3,
{
    lemma_b1_deployment();
    assert(b1_deployment().plans[b1_plan_idx(k) as int].units.len() == b1_n_units(k));
    lemma_unit_at(b1_plan_idx(k), u);
}

/// Contract 0's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_0(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        k == 0,
    ensures
        b1_bind_members(w, b1_contract_of(0), b1_binding_of(0), b1_args(k), b1_names(k), m),
        b1_binding_of(0).body_nodes.len() == b1_contract_of(0).body.len(),
        b1_contract_of(0).items == b1_one(),
        b1_keyed(b1_binding_of(0), k == 0),
{
    reveal(b1_contract_of);
    lemma_b1_k_table();
    lemma_b1_members_table(w, m);
}

/// Contract 1's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_1(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        1 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(1), b1_binding_of(1), b1_args(k), b1_names(k), m),
        b1_binding_of(1).body_nodes.len() == b1_contract_of(1).body.len(),
        b1_contract_of(1).items == b1_one(),
        b1_keyed(b1_binding_of(1), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_norm(0);
    lemma_b1_members_norm(w, k, m, 0);
}

/// Contract 2's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_2(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(2), b1_binding_of(2), b1_args(k), b1_names(k), m),
        b1_binding_of(2).body_nodes.len() == b1_contract_of(2).body.len(),
        b1_contract_of(2).items == b1_one(),
        b1_keyed(b1_binding_of(2), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_norm(1);
    lemma_b1_members_norm(w, k, m, 1);
}

/// Contract 3's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_3(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        1 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(3), b1_binding_of(3), b1_args(k), b1_names(k), m),
        b1_binding_of(3).body_nodes.len() == b1_contract_of(3).body.len(),
        b1_contract_of(3).items == b1_one(),
        b1_keyed(b1_binding_of(3), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_kv();
    lemma_b1_members_kv(w, k, m);
}

/// Contract 4's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_4(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(4), b1_binding_of(4), b1_args(k), b1_names(k), m),
        b1_binding_of(4).body_nodes.len() == b1_contract_of(4).body.len(),
        b1_contract_of(4).items == b1_one(),
        b1_keyed(b1_binding_of(4), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_q();
    lemma_b1_members_q(w, k, m);
}

/// Contract 5's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_5(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(5), b1_binding_of(5), b1_args(k), b1_names(k), m),
        b1_binding_of(5).body_nodes.len() == b1_contract_of(5).body.len(),
        b1_contract_of(5).items == b1_one(),
        b1_keyed(b1_binding_of(5), k == 0),
{
    reveal(b1_copy);
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_copy_q();
    lemma_b1_members_none(w, b1_contract_of(5), b1_binding_of(5), b1_args(k), b1_names(k), m);
}

/// Contract 6's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_6(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(6), b1_binding_of(6), b1_args(k), b1_names(k), m),
        b1_binding_of(6).body_nodes.len() == b1_contract_of(6).body.len(),
        b1_contract_of(6).items == b1_one(),
        b1_keyed(b1_binding_of(6), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_attn();
    lemma_b1_members_attn(w, k, m);
}

/// Contract 7's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_7(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(7), b1_binding_of(7), b1_args(k), b1_names(k), m),
        b1_binding_of(7).body_nodes.len() == b1_contract_of(7).body.len(),
        b1_contract_of(7).items == b1_one(),
        b1_keyed(b1_binding_of(7), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_fused();
    lemma_b1_members_fused(w, k, m);
}

/// Contract 8's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_8(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(8), b1_binding_of(8), b1_args(k), b1_names(k), m),
        b1_binding_of(8).body_nodes.len() == b1_contract_of(8).body.len(),
        b1_contract_of(8).items == b1_one(),
        b1_keyed(b1_binding_of(8), k == 0),
{
    reveal(b1_copy);
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_copy_act();
    lemma_b1_members_none(w, b1_contract_of(8), b1_binding_of(8), b1_args(k), b1_names(k), m);
}

/// Contract 9's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_9(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(9), b1_binding_of(9), b1_args(k), b1_names(k), m),
        b1_binding_of(9).body_nodes.len() == b1_contract_of(9).body.len(),
        b1_contract_of(9).items == b1_one(),
        b1_keyed(b1_binding_of(9), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_mlp_part(0);
    lemma_b1_members_mlp_part(w, k, m, 0);
}

/// Contract 10's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_10(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(10), b1_binding_of(10), b1_args(k), b1_names(k), m),
        b1_binding_of(10).body_nodes.len() == b1_contract_of(10).body.len(),
        b1_contract_of(10).items == b1_one(),
        b1_keyed(b1_binding_of(10), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_mlp_part(1);
    lemma_b1_members_mlp_part(w, k, m, 1);
}

/// Contract 11's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_11(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(11), b1_binding_of(11), b1_args(k), b1_names(k), m),
        b1_binding_of(11).body_nodes.len() == b1_contract_of(11).body.len(),
        b1_contract_of(11).items == b1_one(),
        b1_keyed(b1_binding_of(11), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_allreduce();
    lemma_b1_members_allreduce(w, k, m);
}

/// Contract 12's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_12(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(12), b1_binding_of(12), b1_args(k), b1_names(k), m),
        b1_binding_of(12).body_nodes.len() == b1_contract_of(12).body.len(),
        b1_contract_of(12).items == b1_one(),
        b1_keyed(b1_binding_of(12), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_logits();
    lemma_b1_members_logits(w, k, m);
}

/// Contract 13's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_13(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(13), b1_binding_of(13), b1_args(k), b1_names(k), m),
        b1_binding_of(13).body_nodes.len() == b1_contract_of(13).body.len(),
        b1_contract_of(13).items == b1_one(),
        b1_keyed(b1_binding_of(13), k == 0),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_b1_k_next();
    lemma_b1_members_next(w, k, m);
}

/// Contract 14's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_14(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        1 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(14), b1_binding_of(14), b1_args(k), b1_names(k), m),
        b1_binding_of(14).body_nodes.len() == b1_contract_of(14).body.len(),
        b1_contract_of(14).items == b1_one(),
        b1_keyed(b1_binding_of(14), k == 0),
{
    reveal(b1_contract_of);
    lemma_b1_k_pt();
    lemma_b1_members_none(w, b1_contract_of(14), b1_binding_of(14), b1_args(k), b1_names(k), m);
}

/// Contract 15's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_15(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(15), b1_binding_of(15), b1_args(k), b1_names(k), m),
        b1_binding_of(15).body_nodes.len() == b1_contract_of(15).body.len(),
        b1_contract_of(15).items == b1_one(),
        b1_keyed(b1_binding_of(15), k == 0),
{
    reveal(b1_contract_of);
    lemma_b1_k_readback();
    lemma_b1_members_none(w, b1_contract_of(15), b1_binding_of(15), b1_args(k), b1_names(k), m);
}

/// Contract 16's unit at step `k`: its body values and members, one body node per body entry, one
/// item.
pub proof fn lemma_b1_names_of_contract_16(w: EvaluationContext, k: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= k < 4,
    ensures
        b1_bind_members(w, b1_contract_of(16), b1_binding_of(16), b1_args(k), b1_names(k), m),
        b1_binding_of(16).body_nodes.len() == b1_contract_of(16).body.len(),
        b1_contract_of(16).items == b1_one(),
        b1_keyed(b1_binding_of(16), k == 0),
{
    reveal(b1_contract_of);
    lemma_b1_k_host_read();
    lemma_b1_members_none(w, b1_contract_of(16), b1_binding_of(16), b1_args(k), b1_names(k), m);
}

/// What one contract's unit names at step `k`: its body values and members (`b1_bind_members`), one
/// body node per body entry, one item, and that item runs step `k`.
pub proof fn lemma_b1_contract_names(w: EvaluationContext, k: nat, n: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        k < 4,
        n < 17,
        k == 0 <==> n == 0,
        k == 1 ==> n == 14 || n == 1 || n == 3,
    ensures
        b1_bind_members(w, b1_contract_of(n), b1_binding_of(n), b1_args(k), b1_names(k), m),
        b1_binding_of(n).body_nodes.len() == b1_contract_of(n).body.len(),
        item_count(m, b1_args(k), b1_contract_of(n)) == 1,
        forall|i: int| #[trigger]
            item_step(m, b1_args(k), b1_names(k), b1_binding_of(n), i) == Some(StepId(k)),
{
    if n == 0 {
        lemma_b1_names_of_contract_0(w, k, m);
    } else if n == 1 {
        lemma_b1_names_of_contract_1(w, k, m);
    } else if n == 2 {
        lemma_b1_names_of_contract_2(w, k, m);
    } else if n == 3 {
        lemma_b1_names_of_contract_3(w, k, m);
    } else if n == 4 {
        lemma_b1_names_of_contract_4(w, k, m);
    } else if n == 5 {
        lemma_b1_names_of_contract_5(w, k, m);
    } else if n == 6 {
        lemma_b1_names_of_contract_6(w, k, m);
    } else if n == 7 {
        lemma_b1_names_of_contract_7(w, k, m);
    } else if n == 8 {
        lemma_b1_names_of_contract_8(w, k, m);
    } else if n == 9 {
        lemma_b1_names_of_contract_9(w, k, m);
    } else if n == 10 {
        lemma_b1_names_of_contract_10(w, k, m);
    } else if n == 11 {
        lemma_b1_names_of_contract_11(w, k, m);
    } else if n == 12 {
        lemma_b1_names_of_contract_12(w, k, m);
    } else if n == 13 {
        lemma_b1_names_of_contract_13(w, k, m);
    } else if n == 14 {
        lemma_b1_names_of_contract_14(w, k, m);
    } else if n == 15 {
        lemma_b1_names_of_contract_15(w, k, m);
    } else {
        lemma_b1_names_of_contract_16(w, k, m);
    }
    lemma_b1_one_eval(m, b1_args(k), Seq::empty());
    assert forall|i: int| #[trigger]
        item_step(m, b1_args(k), b1_names(k), b1_binding_of(n), i) == Some(StepId(k)) by {
        lemma_b1_item(m, k, b1_binding_of(n), k == 0, i);
    }
}

/// Unit `u` of record `k`, at its entry memory: `lemma_b1_contract_names` for its contract.
pub proof fn lemma_b1_rw_unit_names(clean: bool, k: nat, u: int)
    requires
        k < 4,
        0 <= u < b1_run_with(clean).invocations[k as int].units.len(),
    ensures
        u < b1_deployment().plans[b1_plan_idx(k) as int].units.len(),
        b1_bind_members(
            b1_nworld(clean),
            contract_of(b1_deployment(), b1_plan_idx(k), u),
            plan_unit(b1_deployment(), b1_plan_idx(k), u).binding,
            b1_args(k),
            b1_names(k),
            entry(b1_run_with(clean).invocations[k as int].units[u]),
        ),
        plan_unit(b1_deployment(), b1_plan_idx(k), u).binding.body_nodes.len() == contract_of(
            b1_deployment(),
            b1_plan_idx(k),
            u,
        ).body.len(),
        item_count(
            entry(b1_run_with(clean).invocations[k as int].units[u]),
            b1_args(k),
            contract_of(b1_deployment(), b1_plan_idx(k), u),
        ) == 1,
        forall|i: int| #[trigger]
            item_step(
                entry(b1_run_with(clean).invocations[k as int].units[u]),
                b1_args(k),
                b1_names(k),
                plan_unit(b1_deployment(), b1_plan_idx(k), u).binding,
                i,
            ) == Some(StepId(k)),
{
    lemma_b1_rw_unit_at(clean, k, u);
    lemma_b1_plan_unit(k, u);
    lemma_b1_nworld(clean);
    lemma_b1_contract_names(
        b1_nworld(clean),
        k,
        b1_index(b1_plan_idx(k), u as nat),
        entry(b1_run_with(clean).invocations[k as int].units[u]),
    );
}

// ---------------------------------------------------------------- Every port member names an
// instantiated value
/// Port target `t` at step `k`: a current-step value of a node of `k`'s stage, a load-step value of
/// a weight or the table, or (at a decode step) the KV window over `b1_kv_members`.
#[verifier::opaque]
pub open spec fn b1_port_kind(k: nat, t: TargetName, p: Port) -> bool {
    &&& k >= 1
    &&& p.zero.len() == 0
    &&& p.pin.get() is None
    &&& {
        ||| t == b1_t_cur(t.node) && p.members == b1_one() && b1_optimized_graph_id(t.node)
            && b1_stage_has(k, t.node.base)
        ||| t == b1_t_load(t.node) && p.members == b1_one() && b1_optimized_graph_id(t.node)
            && b1_in_load(t.node.base)
        ||| k >= 2 && t == b1_t_window(b1_n_kv()) && p.members == b1_kv_members()
    }
}

/// The ports of contract 0's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_0(k: nat, p: int)
    requires
        k == 0,
        0 <= p < b1_contract_of(0).inputs.len(),
    ensures
        p < b1_binding_of(0).inputs.len(),
        b1_port_kind(k, b1_binding_of(0).inputs[p], b1_contract_of(0).inputs[p]),
{
    reveal(b1_contract_of);
    lemma_b1_k_table();
}

/// The ports of contract 1's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_1(k: nat, p: int)
    requires
        1 <= k < 4,
        0 <= p < b1_contract_of(1).inputs.len(),
    ensures
        p < b1_binding_of(1).inputs.len(),
        b1_port_kind(k, b1_binding_of(1).inputs[p], b1_contract_of(1).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_norm(0);
    lemma_b1_t_cur(b1_n_tok());
    lemma_b1_t_load(b1_n_w_norm());
}

/// The ports of contract 2's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_2(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(2).inputs.len(),
    ensures
        p < b1_binding_of(2).inputs.len(),
        b1_port_kind(k, b1_binding_of(2).inputs[p], b1_contract_of(2).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_norm(1);
    lemma_b1_t_cur(b1_n_tok());
    lemma_b1_t_load(b1_n_w_norm());
}

/// The ports of contract 3's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_3(k: nat, p: int)
    requires
        1 <= k < 4,
        0 <= p < b1_contract_of(3).inputs.len(),
    ensures
        p < b1_binding_of(3).inputs.len(),
        b1_port_kind(k, b1_binding_of(3).inputs[p], b1_contract_of(3).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_kv();
    lemma_b1_t_cur(b1_n2_norm(0));
    lemma_b1_t_load(b1_n_w_attn());
}

/// The ports of contract 4's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_4(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(4).inputs.len(),
    ensures
        p < b1_binding_of(4).inputs.len(),
        b1_port_kind(k, b1_binding_of(4).inputs[p], b1_contract_of(4).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_q();
    lemma_b1_t_cur(b1_n2_norm(1));
    lemma_b1_t_load(b1_n_table());
}

/// The ports of contract 5's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_5(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(5).inputs.len(),
    ensures
        p < b1_binding_of(5).inputs.len(),
        b1_port_kind(k, b1_binding_of(5).inputs[p], b1_contract_of(5).inputs[p]),
{
    reveal(b1_copy);
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_copy_q();
    lemma_b1_t_cur(b1_n_q());
}

/// The ports of contract 6's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_6(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(6).inputs.len(),
    ensures
        p < b1_binding_of(6).inputs.len(),
        b1_port_kind(k, b1_binding_of(6).inputs[p], b1_contract_of(6).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_attn();
    lemma_b1_t_cur(b1_n_q());
    lemma_b1_t_window(b1_n_kv());
}

/// The ports of contract 7's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_7(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(7).inputs.len(),
    ensures
        p < b1_binding_of(7).inputs.len(),
        b1_port_kind(k, b1_binding_of(7).inputs[p], b1_contract_of(7).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_fused();
    lemma_b1_t_cur(b1_n_tok());
    lemma_b1_t_cur(b1_n_attn());
}

/// The ports of contract 8's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_8(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(8).inputs.len(),
    ensures
        p < b1_binding_of(8).inputs.len(),
        b1_port_kind(k, b1_binding_of(8).inputs[p], b1_contract_of(8).inputs[p]),
{
    reveal(b1_copy);
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_copy_act();
    lemma_b1_t_cur(b1_n_act());
}

/// The ports of contract 9's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_9(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(9).inputs.len(),
    ensures
        p < b1_binding_of(9).inputs.len(),
        b1_port_kind(k, b1_binding_of(9).inputs[p], b1_contract_of(9).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_mlp_part(0);
    lemma_b1_t_cur(b1_n_act());
    lemma_b1_t_load(b1_n_w_mlp());
}

/// The ports of contract 10's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_10(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(10).inputs.len(),
    ensures
        p < b1_binding_of(10).inputs.len(),
        b1_port_kind(k, b1_binding_of(10).inputs[p], b1_contract_of(10).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_mlp_part(1);
    lemma_b1_t_cur(b1_n_act());
    lemma_b1_t_load(b1_n_w_mlp());
}

/// The ports of contract 11's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_11(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(11).inputs.len(),
    ensures
        p < b1_binding_of(11).inputs.len(),
        b1_port_kind(k, b1_binding_of(11).inputs[p], b1_contract_of(11).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_allreduce();
    lemma_b1_t_cur(b1_n2_mlp(0));
    lemma_b1_t_cur(b1_n2_mlp(1));
}

/// The ports of contract 12's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_12(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(12).inputs.len(),
    ensures
        p < b1_binding_of(12).inputs.len(),
        b1_port_kind(k, b1_binding_of(12).inputs[p], b1_contract_of(12).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_logits();
    lemma_b1_t_cur(b1_n_mlp());
    lemma_b1_t_load(b1_n_w_head());
}

/// The ports of contract 13's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_13(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(13).inputs.len(),
    ensures
        p < b1_binding_of(13).inputs.len(),
        b1_port_kind(k, b1_binding_of(13).inputs[p], b1_contract_of(13).inputs[p]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_next();
    lemma_b1_t_cur(b1_n_logits());
}

/// The ports of contract 14's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_14(k: nat, p: int)
    requires
        1 <= k < 4,
        0 <= p < b1_contract_of(14).inputs.len(),
    ensures
        p < b1_binding_of(14).inputs.len(),
        b1_port_kind(k, b1_binding_of(14).inputs[p], b1_contract_of(14).inputs[p]),
{
    reveal(b1_contract_of);
    lemma_b1_k_pt();
}

/// The ports of contract 15's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_15(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(15).inputs.len(),
    ensures
        p < b1_binding_of(15).inputs.len(),
        b1_port_kind(k, b1_binding_of(15).inputs[p], b1_contract_of(15).inputs[p]),
{
    reveal(b1_contract_of);
    reveal(b1_port_kind);
    lemma_no_pin();
    lemma_b1_k_readback();
    lemma_b1_t_cur(b1_n_next());
}

/// The ports of contract 16's units at step `k`.
pub proof fn lemma_b1_ports_of_contract_16(k: nat, p: int)
    requires
        2 <= k < 4,
        0 <= p < b1_contract_of(16).inputs.len(),
    ensures
        p < b1_binding_of(16).inputs.len(),
        b1_port_kind(k, b1_binding_of(16).inputs[p], b1_contract_of(16).inputs[p]),
{
    reveal(b1_contract_of);
    lemma_b1_k_host_read();
}

/// The ports of contract `n`'s units at step `k`.
pub proof fn lemma_b1_contract_ports(k: nat, n: nat, p: int)
    requires
        k < 4,
        n < 17,
        k == 0 <==> n == 0,
        k == 1 ==> n == 14 || n == 1 || n == 3,
        0 <= p < b1_contract_of(n).inputs.len(),
    ensures
        p < b1_binding_of(n).inputs.len(),
        b1_port_kind(k, b1_binding_of(n).inputs[p], b1_contract_of(n).inputs[p]),
{
    if n == 0 {
        lemma_b1_ports_of_contract_0(k, p);
    } else if n == 1 {
        lemma_b1_ports_of_contract_1(k, p);
    } else if n == 2 {
        lemma_b1_ports_of_contract_2(k, p);
    } else if n == 3 {
        lemma_b1_ports_of_contract_3(k, p);
    } else if n == 4 {
        lemma_b1_ports_of_contract_4(k, p);
    } else if n == 5 {
        lemma_b1_ports_of_contract_5(k, p);
    } else if n == 6 {
        lemma_b1_ports_of_contract_6(k, p);
    } else if n == 7 {
        lemma_b1_ports_of_contract_7(k, p);
    } else if n == 8 {
        lemma_b1_ports_of_contract_8(k, p);
    } else if n == 9 {
        lemma_b1_ports_of_contract_9(k, p);
    } else if n == 10 {
        lemma_b1_ports_of_contract_10(k, p);
    } else if n == 11 {
        lemma_b1_ports_of_contract_11(k, p);
    } else if n == 12 {
        lemma_b1_ports_of_contract_12(k, p);
    } else if n == 13 {
        lemma_b1_ports_of_contract_13(k, p);
    } else if n == 14 {
        lemma_b1_ports_of_contract_14(k, p);
    } else if n == 15 {
        lemma_b1_ports_of_contract_15(k, p);
    } else {
        lemma_b1_ports_of_contract_16(k, p);
    }
}

/// One port member at step `k`: a value of the port's node that the step graph instantiates.
pub proof fn lemma_b1_port_member(
    g: OperatorGraph,
    m: Mem,
    k: nat,
    t: TargetName,
    p: Port,
    i: int,
    j: int,
)
    requires
        b1_optimized_graph_shape(g),
        k < 4,
        b1_port_kind(k, t, p),
        0 <= j < member_count(m, b1_args(k), p, i),
    ensures
        member_id(m, b1_args(k), b1_names(k), t, i, j) is Some,
        instantiated(g, b1_step_graph(), member_id(m, b1_args(k), b1_names(k), t, i, j)->Some_0),
{
    reveal(b1_port_kind);
    if t == b1_t_cur(t.node) && p.members == b1_one() && b1_optimized_graph_id(t.node)
        && b1_stage_has(k, t.node.base) {
        lemma_b1_cur(m, k, b1_bind_fused(), t.node, i, j);
        lemma_b1_inst_at(g, k, t.node);
    } else if t == b1_t_load(t.node) && p.members == b1_one() && b1_optimized_graph_id(t.node)
        && b1_in_load(t.node.base) {
        lemma_b1_load_id(m, k, t.node, i, j);
        lemma_b1_inst_at(g, 0, t.node);
    } else {
        lemma_b1_kv_count(m, k, i);
        lemma_b1_args(k);
        assert(0 <= j <= b1_pos(k));
        lemma_b1_window_id(m, k, b1_n_kv(), i, j);
        lemma_b1_inst_at(g, 1, b1_n_kv());
        lemma_b1_inst_at(g, k, b1_n_kv());
    }
}

/// Port `p` of unit `u` of record `k` is of `b1_port_kind`.
pub proof fn lemma_b1_unit_port(k: nat, u: int, p: int)
    requires
        k < 4,
        0 <= u < b1_n_units(k),
        0 <= p < contract_of(b1_deployment(), b1_plan_idx(k), u).inputs.len(),
    ensures
        b1_port_kind(
            k,
            plan_unit(b1_deployment(), b1_plan_idx(k), u).binding.inputs[p],
            contract_of(b1_deployment(), b1_plan_idx(k), u).inputs[p],
        ),
{
    lemma_b1_plan_unit(k, u);
    lemma_b1_contract_ports(k, b1_index(b1_plan_idx(k), u as nat), p);
}

// ---------------------------------------------------------------- No body node twice in a plan
/// The unit of plan `p` that computes node `n`.
#[verifier::opaque]
pub open spec fn b1_owner(p: nat, n: GraphNodeId) -> int {
    if p == 0 {
        0
    } else if p == 1 {
        if n == b1_n2_norm(0) {
            1
        } else {
            2
        }
    } else if n == b1_n2_norm(0) {
        1
    } else if n == b1_n2_norm(1) {
        2
    } else if n == b1_n_kv() {
        3
    } else if n == b1_n_q() {
        4
    } else if n == b1_n_attn() {
        6
    } else if n == b1_n_add() || n == b1_n_act() {
        7
    } else if n == b1_n2_mlp(0) {
        9
    } else if n == b1_n2_mlp(1) {
        10
    } else if n == b1_n_mlp() {
        11
    } else if n == b1_n_logits() {
        12
    } else {
        13
    }
}

/// Every body node of unit `u` of plan `p` is owned by `u`.
pub proof fn lemma_b1_owner(p: nat, u: int, bi: int)
    requires
        p < 3,
        0 <= u < b1_deployment().plans[p as int].units.len(),
        0 <= bi < plan_unit(b1_deployment(), p, u).binding.body_nodes.len(),
    ensures
        b1_owner(p, plan_unit(b1_deployment(), p, u).binding.body_nodes[bi]) == u,
{
    reveal(b1_decode_binding);
    reveal(b1_owner);
    if p == 0 {
        lemma_b1_load_unit(u);
    } else if p == 1 {
        lemma_b1_prefill_unit(u);
    } else {
        lemma_b1_decode_unit(u);
    }
}

// ---------------------------------------------------------------- The clauses, per record
/// `invocation_names_ok`'s body clause for record `k`: every item's body value is of the record's
/// step, instantiated, and not padding.
pub proof fn lemma_b1_rw_names_body(clean: bool, k: nat, u: int, i: int, bi: int)
    requires
        k < 4,
        0 <= u < b1_run_with(clean).invocations[k as int].units.len(),
        0 <= i < item_count(
            entry(b1_run_with(clean).invocations[k as int].units[u]),
            b1_run_with(clean).invocations[k as int].args,
            contract_of(b1_deployment(), b1_run_with(clean).invocations[k as int].plan, u),
        ),
        0 <= bi < contract_of(
            b1_deployment(),
            b1_run_with(clean).invocations[k as int].plan,
            u,
        ).body.len(),
    ensures
        match body_value_id(
            entry(b1_run_with(clean).invocations[k as int].units[u]),
            b1_run_with(clean).invocations[k as int].args,
            b1_run_with(clean).invocations[k as int].names,
            plan_unit(b1_deployment(), b1_run_with(clean).invocations[k as int].plan, u).binding,
            i,
            bi,
        ) {
            Some(id) => b1_run_with(clean).invocations[k as int].steps.contains(id.step)
                && instantiated(b1_nworld(clean).operator_graph, b1_nworld(clean).step_graph, id)
                && !is_pad(b1_nworld(clean).operator_graph, b1_nworld(clean).step_graph, id.step),
            None => false,
        },
{
    lemma_b1_rw_unit_at(clean, k, u);
    lemma_b1_rw_unit_names(clean, k, u);
    lemma_b1_nworld(clean);
    reveal(b1_bind_members);
    let st = b1_run_with(clean).invocations[k as int];
    let b = plan_unit(b1_deployment(), st.plan, u).binding;
    assert(item_step(entry(st.units[u]), st.args, st.names, b, i) == Some(StepId(k)));
    assert(st.steps[0] == StepId(k));
}

/// `invocation_names_ok`'s port clause for one member: it names an instantiated value.
pub proof fn lemma_b1_rw_names_port(clean: bool, k: nat, u: int, i: int, p: int, j: int)
    requires
        k < 4,
        0 <= u < b1_run_with(clean).invocations[k as int].units.len(),
        0 <= p < contract_of(
            b1_deployment(),
            b1_run_with(clean).invocations[k as int].plan,
            u,
        ).inputs.len(),
        0 <= j < member_count(
            entry(b1_run_with(clean).invocations[k as int].units[u]),
            b1_run_with(clean).invocations[k as int].args,
            contract_of(
                b1_deployment(),
                b1_run_with(clean).invocations[k as int].plan,
                u,
            ).inputs[p],
            i,
        ),
    ensures
        match member_id(
            entry(b1_run_with(clean).invocations[k as int].units[u]),
            b1_run_with(clean).invocations[k as int].args,
            b1_run_with(clean).invocations[k as int].names,
            plan_unit(
                b1_deployment(),
                b1_run_with(clean).invocations[k as int].plan,
                u,
            ).binding.inputs[p],
            i,
            j,
        ) {
            Some(id) => instantiated(
                b1_nworld(clean).operator_graph,
                b1_nworld(clean).step_graph,
                id,
            ),
            None => false,
        },
{
    lemma_b1_rw_unit_at(clean, k, u);
    lemma_b1_nworld(clean);
    let d = b1_deployment();
    let st = b1_run_with(clean).invocations[k as int];
    lemma_b1_unit_port(k, u, p);
    lemma_b1_port_member(
        b1_nworld(clean).operator_graph,
        entry(st.units[u]),
        k,
        plan_unit(d, st.plan, u).binding.inputs[p],
        contract_of(d, st.plan, u).inputs[p],
        i,
        j,
    );
}

/// No port has a zero guard, so `zeros_are_padding` holds vacuously.
pub proof fn lemma_b1_rw_names_zeros(clean: bool, k: nat, u: int, p: int)
    requires
        k < 4,
        0 <= u < b1_run_with(clean).invocations[k as int].units.len(),
        0 <= p < contract_of(
            b1_deployment(),
            b1_run_with(clean).invocations[k as int].plan,
            u,
        ).inputs.len(),
    ensures
        zeros_are_padding(
            b1_nworld(clean),
            contract_of(
                b1_deployment(),
                b1_run_with(clean).invocations[k as int].plan,
                u,
            ).inputs[p],
            plan_unit(
                b1_deployment(),
                b1_run_with(clean).invocations[k as int].plan,
                u,
            ).binding.inputs[p],
            b1_run_with(clean).invocations[k as int].args,
            b1_run_with(clean).invocations[k as int].names,
            entry(b1_run_with(clean).invocations[k as int].units[u]),
        ),
{
    reveal(b1_port_kind);
    lemma_b1_rw_unit_at(clean, k, u);
    lemma_b1_unit_port(k, u, p);
}

/// `invocation_names_ok`'s uniqueness clause for two units of record `k`: no value is defined by
/// both.
pub proof fn lemma_b1_rw_names_unique(clean: bool, k: nat, u1: int, u2: int, id: ValueId)
    requires
        k < 4,
        0 <= u1 < b1_run_with(clean).invocations[k as int].units.len(),
        0 <= u2 < b1_run_with(clean).invocations[k as int].units.len(),
        u1 != u2,
        defines(
            contract_of(b1_deployment(), b1_run_with(clean).invocations[k as int].plan, u1),
            plan_unit(b1_deployment(), b1_run_with(clean).invocations[k as int].plan, u1).binding,
            b1_run_with(clean).invocations[k as int].units[u1],
            b1_run_with(clean).invocations[k as int].names,
            id,
        ),
    ensures
        !defines(
            contract_of(b1_deployment(), b1_run_with(clean).invocations[k as int].plan, u2),
            plan_unit(b1_deployment(), b1_run_with(clean).invocations[k as int].plan, u2).binding,
            b1_run_with(clean).invocations[k as int].units[u2],
            b1_run_with(clean).invocations[k as int].names,
            id,
        ),
{
    let d = b1_deployment();
    let st = b1_run_with(clean).invocations[k as int];
    if defines(
        contract_of(d, st.plan, u2),
        plan_unit(d, st.plan, u2).binding,
        st.units[u2],
        st.names,
        id,
    ) {
        lemma_b1_rw_unit_at(clean, k, u1);
        lemma_b1_rw_unit_at(clean, k, u2);
        lemma_b1_rw_unit_names(clean, k, u1);
        lemma_b1_rw_unit_names(clean, k, u2);
        let (c1, b1) = (contract_of(d, st.plan, u1), plan_unit(d, st.plan, u1).binding);
        let (c2, b2) = (contract_of(d, st.plan, u2), plan_unit(d, st.plan, u2).binding);
        let (e1, e2) = (st.units[u1], st.units[u2]);
        let ib1 = choose|ib: (int, int)|
            0 <= ib.0 < item_count(entry(e1), e1.args, c1) && 0 <= ib.1 < c1.body.len()
                && #[trigger] body_value_id(entry(e1), e1.args, st.names, b1, ib.0, ib.1) == Some(
                id,
            );
        let ib2 = choose|ib: (int, int)|
            0 <= ib.0 < item_count(entry(e2), e2.args, c2) && 0 <= ib.1 < c2.body.len()
                && #[trigger] body_value_id(entry(e2), e2.args, st.names, b2, ib.0, ib.1) == Some(
                id,
            );
        assert(id.node == b1.body_nodes[ib1.1]);
        assert(id.node == b2.body_nodes[ib2.1]);
        lemma_b1_owner(b1_plan_idx(k), u1, ib1.1);
        lemma_b1_owner(b1_plan_idx(k), u2, ib2.1);
    }
}

/// One input value of a value of step `k`.
pub proof fn lemma_b1_rw_input_one(clean: bool, k: nat, id: ValueId, i: int, j: int)
    requires
        k < 4,
        id.step == StepId(k),
        instantiated(b1_nworld(clean).operator_graph, b1_nworld(clean).step_graph, id),
        0 <= i < input_ids(b1_nworld(clean).operator_graph, b1_nworld(clean).step_graph, id).len(),
        0 <= j < input_ids(
            b1_nworld(clean).operator_graph,
            b1_nworld(clean).step_graph,
            id,
        )[i].len(),
    ensures
        instantiated(
            b1_nworld(clean).operator_graph,
            b1_nworld(clean).step_graph,
            input_ids(b1_nworld(clean).operator_graph, b1_nworld(clean).step_graph, id)[i][j],
        ),
{
    lemma_b1_nworld(clean);
    let w = b1_nworld(clean);
    let (g, step_graph) = (w.operator_graph, w.step_graph);
    let n = id.node;
    lemma_b1_deployment();
    lemma_b1_optimized_graph_only(n);
    lemma_b1_optimized_graph_at(g, n);
    lemma_b1_inst_at(g, k, n);
    let inp = g.nodes[n].inputs[i];
    let ws = window_steps(step_graph, id.step, inp.window);
    assert(input_ids(g, step_graph, id)[i] == ws.map_values(
        |s: StepId| ValueId { step: s, node: inp.source },
    ));
    assert(input_ids(g, step_graph, id)[i][j] == ValueId { step: ws[j], node: inp.source });
    lemma_b1_node_inputs(g, k, n, i, j);
}

// ---------------------------------------------------------------- Assembly
/// `invocation_names_ok`'s body clause for record `k` of a concrete run.
pub proof fn lemma_b1_rw_clause_body(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        ({
            let d = b1_deployment();
            let st = b1_run_with(clean).invocations[k as int];
            let w = b1_nworld(clean);
            forall|u: int, i: int, bi: int|
                #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
                0 <= u < st.units.len() && 0 <= i < item_count(
                    entry(st.units[u]),
                    st.args,
                    contract_of(d, st.plan, u),
                ) && 0 <= bi < contract_of(d, st.plan, u).body.len() ==> match body_value_id(
                    entry(st.units[u]),
                    st.args,
                    st.names,
                    plan_unit(d, st.plan, u).binding,
                    i,
                    bi,
                ) {
                    Some(id) => st.steps.contains(id.step) && instantiated(
                        w.operator_graph,
                        w.step_graph,
                        id,
                    ) && !is_pad(w.operator_graph, w.step_graph, id.step),
                    None => false,
                }
        }),
{
    let d = b1_deployment();
    let st = b1_run_with(clean).invocations[k as int];
    let w = b1_nworld(clean);
    assert forall|u: int, i: int, bi: int|
        #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() implies match body_value_id(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding,
        i,
        bi,
    ) {
        Some(id) => st.steps.contains(id.step) && instantiated(w.operator_graph, w.step_graph, id)
            && !is_pad(w.operator_graph, w.step_graph, id.step),
        None => false,
    } by {
        lemma_b1_rw_names_body(clean, k, u, i, bi);
    }
}

/// `invocation_names_ok`'s members clause for record `k` of a concrete run.
pub proof fn lemma_b1_rw_clause_members(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        ({
            let d = b1_deployment();
            let st = b1_run_with(clean).invocations[k as int];
            let w = b1_nworld(clean);
            forall|u: int, i: int, bi: int, a: int|
                0 <= u < st.units.len() && 0 <= i < item_count(
                    entry(st.units[u]),
                    st.args,
                    contract_of(d, st.plan, u),
                ) && 0 <= bi < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
                    d,
                    st.plan,
                    u,
                ).body[bi].args.len() ==> #[trigger] members_exact(
                    w,
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.args,
                    st.names,
                    entry(st.units[u]),
                    i,
                    bi,
                    a,
                )
        }),
{
    let d = b1_deployment();
    let st = b1_run_with(clean).invocations[k as int];
    let w = b1_nworld(clean);
    assert forall|u: int, i: int, bi: int, a: int|
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
            d,
            st.plan,
            u,
        ).body[bi].args.len() implies #[trigger] members_exact(
        w,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.args,
        st.names,
        entry(st.units[u]),
        i,
        bi,
        a,
    ) by {
        lemma_b1_rw_unit_at(clean, k, u);
        lemma_b1_rw_unit_names(clean, k, u);
        reveal(b1_bind_members);
    }
}

/// `invocation_names_ok`'s ports clause for record `k` of a concrete run.
pub proof fn lemma_b1_rw_clause_ports(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        ({
            let d = b1_deployment();
            let st = b1_run_with(clean).invocations[k as int];
            let w = b1_nworld(clean);
            forall|u: int, i: int, p: int, j: int|
                #![trigger member_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding.inputs[p], i, j)]
                0 <= u < st.units.len() && 0 <= i < item_count(
                    entry(st.units[u]),
                    st.args,
                    contract_of(d, st.plan, u),
                ) && 0 <= p < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
                    entry(st.units[u]),
                    st.args,
                    contract_of(d, st.plan, u).inputs[p],
                    i,
                ) ==> match member_id(
                    entry(st.units[u]),
                    st.args,
                    st.names,
                    plan_unit(d, st.plan, u).binding.inputs[p],
                    i,
                    j,
                ) {
                    Some(id) => instantiated(w.operator_graph, w.step_graph, id),
                    None => false,
                }
        }),
{
    let d = b1_deployment();
    let st = b1_run_with(clean).invocations[k as int];
    let w = b1_nworld(clean);
    assert forall|u: int, i: int, p: int, j: int|
        #![trigger member_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding.inputs[p], i, j)]
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= p < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u).inputs[p],
            i,
        ) implies match member_id(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding.inputs[p],
        i,
        j,
    ) {
        Some(id) => instantiated(w.operator_graph, w.step_graph, id),
        None => false,
    } by {
        lemma_b1_rw_names_port(clean, k, u, i, p, j);
    }
}

/// `invocation_names_ok`'s zeros clause for record `k` of a concrete run.
pub proof fn lemma_b1_rw_clause_zeros(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        ({
            let d = b1_deployment();
            let st = b1_run_with(clean).invocations[k as int];
            let w = b1_nworld(clean);
            forall|u: int, p: int|
                0 <= u < st.units.len() && 0 <= p < contract_of(d, st.plan, u).inputs.len()
                    ==> zeros_are_padding(
                    w,
                    #[trigger] contract_of(d, st.plan, u).inputs[p],
                    plan_unit(d, st.plan, u).binding.inputs[p],
                    st.args,
                    st.names,
                    entry(st.units[u]),
                )
        }),
{
    let d = b1_deployment();
    let st = b1_run_with(clean).invocations[k as int];
    let w = b1_nworld(clean);
    assert forall|u: int, p: int|
        0 <= u < st.units.len() && 0 <= p < contract_of(
            d,
            st.plan,
            u,
        ).inputs.len() implies zeros_are_padding(
        w,
        #[trigger] contract_of(d, st.plan, u).inputs[p],
        plan_unit(d, st.plan, u).binding.inputs[p],
        st.args,
        st.names,
        entry(st.units[u]),
    ) by {
        lemma_b1_rw_names_zeros(clean, k, u, p);
    }
}

/// Every unit of record `k` has one item.
pub proof fn lemma_b1_rw_one_item(clean: bool, k: nat, u: int)
    requires
        k < 4,
        0 <= u < b1_run_with(clean).invocations[k as int].units.len(),
    ensures
        item_count(
            entry(b1_run_with(clean).invocations[k as int].units[u]),
            b1_run_with(clean).invocations[k as int].args,
            contract_of(b1_deployment(), b1_run_with(clean).invocations[k as int].plan, u),
        ) == 1,
{
    lemma_b1_rw_unit_at(clean, k, u);
    lemma_b1_rw_unit_names(clean, k, u);
}

/// Where each unit has one item, no two items of a unit are of one step.
proof fn lemma_one_item_each(d: Deployment, st: PlanInvocation)
    requires
        forall|u: int|
            0 <= u < st.units.len() ==> item_count(
                entry(#[trigger] st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) == 1,
    ensures
        forall|u: int, i1: int, i2: int|
            0 <= u < st.units.len() && 0 <= i1 < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= i2 < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && i1
                != i2 ==> #[trigger] item_step(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i1,
            ) != #[trigger] item_step(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i2,
            ),
{
}

/// `invocation_names_ok`'s items clause for record `k` of a concrete run.
pub proof fn lemma_b1_rw_clause_items(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        ({
            let d = b1_deployment();
            let st = b1_run_with(clean).invocations[k as int];
            let w = b1_nworld(clean);
            forall|u: int, i1: int, i2: int|
                0 <= u < st.units.len() && 0 <= i1 < item_count(
                    entry(st.units[u]),
                    st.args,
                    contract_of(d, st.plan, u),
                ) && 0 <= i2 < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u))
                    && i1 != i2 ==> #[trigger] item_step(
                    entry(st.units[u]),
                    st.args,
                    st.names,
                    plan_unit(d, st.plan, u).binding,
                    i1,
                ) != #[trigger] item_step(
                    entry(st.units[u]),
                    st.args,
                    st.names,
                    plan_unit(d, st.plan, u).binding,
                    i2,
                )
        }),
{
    let (d, st) = (b1_deployment(), b1_run_with(clean).invocations[k as int]);
    assert forall|u: int| 0 <= u < st.units.len() implies item_count(
        entry(#[trigger] st.units[u]),
        st.args,
        contract_of(d, st.plan, u),
    ) == 1 by {
        lemma_b1_rw_one_item(clean, k, u);
    }
    lemma_one_item_each(d, st);
}

/// `invocation_names_ok`'s unique clause for record `k` of a concrete run.
pub proof fn lemma_b1_rw_clause_unique(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        ({
            let d = b1_deployment();
            let st = b1_run_with(clean).invocations[k as int];
            let w = b1_nworld(clean);
            forall|u1: int, u2: int, id: ValueId|
                0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2
                    && #[trigger] defines(
                    contract_of(d, st.plan, u1),
                    plan_unit(d, st.plan, u1).binding,
                    st.units[u1],
                    st.names,
                    id,
                ) ==> !(#[trigger] defines(
                    contract_of(d, st.plan, u2),
                    plan_unit(d, st.plan, u2).binding,
                    st.units[u2],
                    st.names,
                    id,
                ))
        }),
{
    let d = b1_deployment();
    let st = b1_run_with(clean).invocations[k as int];
    let w = b1_nworld(clean);
    assert forall|u1: int, u2: int, id: ValueId|
        0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] defines(
            contract_of(d, st.plan, u1),
            plan_unit(d, st.plan, u1).binding,
            st.units[u1],
            st.names,
            id,
        ) implies !(#[trigger] defines(
        contract_of(d, st.plan, u2),
        plan_unit(d, st.plan, u2).binding,
        st.units[u2],
        st.names,
        id,
    )) by {
        lemma_b1_rw_names_unique(clean, k, u1, u2, id);
    }
}

/// `invocation_names_ok`'s inputs clause for record `k` of a concrete run.
pub proof fn lemma_b1_rw_clause_inputs(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        ({
            let d = b1_deployment();
            let st = b1_run_with(clean).invocations[k as int];
            let w = b1_nworld(clean);
            forall|id: ValueId, i: int, j: int|
                #![trigger instantiated(w.operator_graph, w.step_graph, id), input_ids(w.operator_graph, w.step_graph, id)[i][j]]
                instantiated(w.operator_graph, w.step_graph, id) && st.steps.contains(id.step) && 0
                    <= i < input_ids(w.operator_graph, w.step_graph, id).len() && 0 <= j
                    < input_ids(w.operator_graph, w.step_graph, id)[i].len() ==> instantiated(
                    w.operator_graph,
                    w.step_graph,
                    input_ids(w.operator_graph, w.step_graph, id)[i][j],
                )
        }),
{
    let d = b1_deployment();
    let st = b1_run_with(clean).invocations[k as int];
    let w = b1_nworld(clean);
    lemma_b1_rw_step(clean, k as int);
    lemma_b1_run_record_fields(clean, k);
    assert forall|id: ValueId, i: int, j: int|
        #![trigger instantiated(w.operator_graph, w.step_graph, id), input_ids(w.operator_graph, w.step_graph, id)[i][j]]
        instantiated(w.operator_graph, w.step_graph, id) && st.steps.contains(id.step) && 0 <= i
            < input_ids(w.operator_graph, w.step_graph, id).len() && 0 <= j < input_ids(
            w.operator_graph,
            w.step_graph,
            id,
        )[i].len() implies instantiated(
        w.operator_graph,
        w.step_graph,
        input_ids(w.operator_graph, w.step_graph, id)[i][j],
    ) by {
        assert(st.steps[0] == StepId(k));
        lemma_b1_rw_input_one(clean, k, id, i, j);
    }
}

/// `execution::plan_verifier::invocation_names_ok` for record `k` of a concrete run.
pub proof fn lemma_b1_rw_step_names(clean: bool, k: nat)
    requires
        k < 4,
    ensures
        invocation_names_ok(
            b1_nworld(clean),
            b1_deployment(),
            b1_run_with(clean).invocations[k as int],
        ),
{
    lemma_b1_rw_clause_body(clean, k);
    lemma_b1_rw_clause_members(clean, k);
    lemma_b1_rw_clause_ports(clean, k);
    lemma_b1_rw_clause_zeros(clean, k);
    lemma_b1_rw_clause_items(clean, k);
    lemma_b1_rw_clause_unique(clean, k);
    lemma_b1_rw_clause_inputs(clean, k);
}

/// **`execution::run::invocations_names_ok` for the concrete runs**, with no premise.
pub proof fn lemma_b1_rw_invocations_names_ok(clean: bool)
    ensures
        invocations_names_ok(b1_codecs(), b1_deployment(), b1_run_with(clean)),
{
    lemma_b1_run_with(clean);
    let r = b1_run_with(clean);
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_names_ok(
        EvaluationContext {
            operator_graph: optimized_graph(b1_deployment()),
            step_graph: r.step_graph,
            policy: arbitrary(),
            codecs: b1_codecs(),
            ingress: r.ingress,
            weights: r.weights,
        },
        b1_deployment(),
        #[trigger] r.invocations[k],
    ) by {
        lemma_b1_rw_step_names(clean, k as nat);
    }
}

} // verus!
