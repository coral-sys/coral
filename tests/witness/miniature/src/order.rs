//! The miniature's producers come first: `reach_values_order::nodes_ordered(b1_deployment())`, so
//! `lemma_prod_ok` gives `prod_ok`.
//!
//! Each body node has one defining unit per plan (`b1_def_unit`; `-1` for the leaves: the token,
//! the weights, and the table outside the load plan), and every port reads a node whose defining
//! unit comes before the reader. So no unit at or after a reader has the port's node among its body
//! nodes.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use crate::chains::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::layout::*;
use crate::model::*;
use crate::plans::*;
use coral_plan_dataflow::reach_values::*;
use coral_plan_dataflow::reach_values_order::*;
use vstd::prelude::*;

verus! {

/// The unit of plan `q` that has node `n` among its body nodes, or `-1` if none does.
#[verifier::opaque]
pub open spec fn b1_def_unit(q: nat, n: GraphNodeId) -> int {
    if q == 0 {
        if n == b1_n_table() {
            0
        } else {
            -1
        }
    } else if q == 1 {
        if n == b1_n2_norm(0) {
            1
        } else if n == b1_n_kv() {
            2
        } else {
            -1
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
    } else if n == b1_n_next() {
        13
    } else {
        -1
    }
}

/// Every body node of unit `u` of plan `q` is defined by `u`.
pub proof fn lemma_b1_def_body(q: nat, u: int, bi: int)
    requires
        q < 3,
        0 <= u < b1_deployment().plans[q as int].units.len(),
        0 <= bi < contract_of(b1_deployment(), q, u).body.len(),
    ensures
        b1_def_unit(q, plan_unit(b1_deployment(), q, u).binding.body_nodes[bi]) == u,
{
    reveal(b1_contract_of);
    reveal(b1_def_unit);
    if q == 0 {
        lemma_b1_load_unit(u);
        lemma_b1_k_table();
    } else if q == 1 {
        lemma_b1_prefill_unit(u);
        if u == 0 {
            lemma_b1_k_pt();
        } else if u == 1 {
            lemma_b1_k_norm(0);
        } else {
            lemma_b1_k_kv();
        }
    } else {
        lemma_b1_decode_unit(u);
        lemma_b1_def_body_dec(u, bi);
    }
}

/// The decode plan's body nodes.
pub proof fn lemma_b1_def_body_dec(u: int, bi: int)
    requires
        0 <= u < 16,
        0 <= bi < b1_contract_of(b1_decode_contract(u as nat).0).body.len(),
    ensures
        b1_def_unit(2, b1_decode_binding(u as nat).body_nodes[bi]) == u,
{
    reveal(b1_copy);
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_def_unit);
    if u == 0 {
        lemma_b1_k_pt();
    } else if u == 1 || u == 2 {
        lemma_b1_k_norm((u - 1) as nat);
    } else if u == 3 {
        lemma_b1_k_kv();
    } else if u == 4 {
        lemma_b1_k_q();
    } else if u == 5 {
        lemma_b1_k_copy_q();
    } else if u == 6 {
        lemma_b1_k_attn();
    } else if u == 7 {
        lemma_b1_k_fused();
    } else if u == 8 {
        lemma_b1_k_copy_act();
    } else if u == 9 || u == 10 {
        lemma_b1_k_mlp_part((u - 9) as nat);
    } else if u == 11 {
        lemma_b1_k_allreduce();
    } else if u == 12 {
        lemma_b1_k_logits();
    } else if u == 13 {
        lemma_b1_k_next();
    } else if u == 14 {
        lemma_b1_k_readback();
    } else {
        lemma_b1_k_host_read();
    }
}

/// Every port of the prefill plan reads a node defined before its unit.
pub proof fn lemma_b1_port_def_pre(u: int, p: int)
    requires
        0 <= u < b1_deployment().plans[1].units.len(),
        0 <= p < contract_of(b1_deployment(), 1, u).inputs.len(),
    ensures
        b1_def_unit(1, plan_unit(b1_deployment(), 1, u).binding.inputs[p].node) < u,
{
    reveal(b1_contract_of);
    reveal(b1_def_unit);
    lemma_b1_prefill_unit(u);
    if u == 0 {
        lemma_b1_k_pt();
    } else if u == 1 {
        lemma_b1_k_norm(0);
        lemma_b1_t_cur(b1_n_tok());
        lemma_b1_t_load(b1_n_w_norm());
    } else {
        lemma_b1_k_kv();
        lemma_b1_t_cur(b1_n2_norm(0));
        lemma_b1_t_load(b1_n_w_attn());
    }
}

/// Every port of decode units 0 to 3 reads a node defined before its unit.
pub proof fn lemma_b1_port_def_dec_units_0_to_3(u: int, p: int)
    requires
        0 <= u < 4,
        0 <= p < b1_contract_of(b1_decode_contract(u as nat).0).inputs.len(),
    ensures
        b1_def_unit(2, b1_decode_binding(u as nat).inputs[p].node) < u,
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_def_unit);
    if u == 0 {
        lemma_b1_k_pt();
    } else if u == 1 || u == 2 {
        lemma_b1_k_norm((u - 1) as nat);
        lemma_b1_t_cur(b1_n_tok());
        lemma_b1_t_load(b1_n_w_norm());
    } else if u == 3 {
        lemma_b1_k_kv();
        lemma_b1_t_cur(b1_n2_norm(0));
        lemma_b1_t_load(b1_n_w_attn());
    }
}

/// Every port of decode units 4 to 7 reads a node defined before its unit.
pub proof fn lemma_b1_port_def_dec_units_4_to_7(u: int, p: int)
    requires
        4 <= u < 8,
        0 <= p < b1_contract_of(b1_decode_contract(u as nat).0).inputs.len(),
    ensures
        b1_def_unit(2, b1_decode_binding(u as nat).inputs[p].node) < u,
{
    reveal(b1_copy);
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_def_unit);
    if u == 4 {
        lemma_b1_k_q();
        lemma_b1_t_cur(b1_n2_norm(1));
        lemma_b1_t_load(b1_n_table());
    } else if u == 5 {
        lemma_b1_k_copy_q();
        lemma_b1_t_cur(b1_n_q());
    } else if u == 6 {
        lemma_b1_k_attn();
        lemma_b1_t_cur(b1_n_q());
        lemma_b1_t_window(b1_n_kv());
    } else {
        lemma_b1_k_fused();
        lemma_b1_t_cur(b1_n_tok());
        lemma_b1_t_cur(b1_n_attn());
    }
}

/// Every port of decode units 0 to 7 reads a node defined before its unit.
pub proof fn lemma_b1_port_def_dec_units_0_to_7(u: int, p: int)
    requires
        0 <= u < 8,
        0 <= p < b1_contract_of(b1_decode_contract(u as nat).0).inputs.len(),
    ensures
        b1_def_unit(2, b1_decode_binding(u as nat).inputs[p].node) < u,
{
    if u < 4 {
        lemma_b1_port_def_dec_units_0_to_3(u, p);
    } else {
        lemma_b1_port_def_dec_units_4_to_7(u, p);
    }
}

/// Every port of decode units 8 to 15 reads a node defined before its unit.
pub proof fn lemma_b1_port_def_dec_units_8_to_15(u: int, p: int)
    requires
        8 <= u < 16,
        0 <= p < b1_contract_of(b1_decode_contract(u as nat).0).inputs.len(),
    ensures
        b1_def_unit(2, b1_decode_binding(u as nat).inputs[p].node) < u,
{
    reveal(b1_copy);
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_def_unit);
    if u == 8 {
        lemma_b1_k_copy_act();
        lemma_b1_t_cur(b1_n_act());
    } else if u == 9 || u == 10 {
        lemma_b1_k_mlp_part((u - 9) as nat);
        lemma_b1_t_cur(b1_n_act());
        lemma_b1_t_load(b1_n_w_mlp());
    } else if u == 11 {
        lemma_b1_k_allreduce();
        lemma_b1_t_cur(b1_n2_mlp(0));
        lemma_b1_t_cur(b1_n2_mlp(1));
    } else if u == 12 {
        lemma_b1_k_logits();
        lemma_b1_t_cur(b1_n_mlp());
        lemma_b1_t_load(b1_n_w_head());
    } else if u == 13 {
        lemma_b1_k_next();
        lemma_b1_t_cur(b1_n_logits());
    } else if u == 14 {
        lemma_b1_k_readback();
        lemma_b1_t_cur(b1_n_next());
    } else {
        lemma_b1_k_host_read();
    }
}

/// Every port of every plan reads a node defined before its unit.
pub proof fn lemma_b1_port_def(q: nat, u: int, p: int)
    requires
        q < 3,
        0 <= u < b1_deployment().plans[q as int].units.len(),
        0 <= p < contract_of(b1_deployment(), q, u).inputs.len(),
    ensures
        b1_def_unit(q, plan_unit(b1_deployment(), q, u).binding.inputs[p].node) < u,
{
    if q == 0 {
        lemma_b1_load_unit(u);
        lemma_b1_k_table();
    } else if q == 1 {
        lemma_b1_port_def_pre(u, p);
    } else {
        lemma_b1_decode_unit(u);
        if u < 8 {
            lemma_b1_port_def_dec_units_0_to_7(u, p);
        } else {
            lemma_b1_port_def_dec_units_8_to_15(u, p);
        }
    }
}

/// **The miniature's producers come first**: every port meets `port_nodes_before`.
pub proof fn lemma_b1_nodes_ordered()
    ensures
        nodes_ordered(b1_deployment()),
{
    reveal(nodes_ordered);
    let d = b1_deployment();
    lemma_b1_deployment();
    assert forall|q: nat, u: int, p: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= p < contract_of(
            d,
            q,
            u,
        ).inputs.len() implies #[trigger] port_nodes_before(d, q, u, p) by {
        reveal(port_nodes_before);
        lemma_b1_port_def(q, u, p);
        assert forall|u2: int, bi: int|
            u <= u2 < d.plans[q as int].units.len() && 0 <= bi < contract_of(
                d,
                q,
                u2,
            ).body.len() implies #[trigger] plan_unit(d, q, u2).binding.body_nodes[bi] != plan_unit(
            d,
            q,
            u,
        ).binding.inputs[p].node by {
            lemma_b1_def_body(q, u2, bi);
        }
    }
}

/// **`prod_ok` for the miniature.**
pub proof fn lemma_b1_prod_ok()
    ensures
        prod_ok(b1_deployment()),
{
    lemma_b1_nodes_ordered();
    lemma_prod_ok(b1_deployment());
}

} // verus!
