//! `bindings_static_ok` for the miniature: at every valid record, for any arguments the frame
//! admits, any names and any memory, every unit is bound right and leaves its index words alone.
//! `lemma_b1_bindings_static_ok` joins the dense contracts (`bind_dense`), the KV write and the
//! attention (`bind_paged`), and the optimized graph's shape (`optimized_graph`).
#[cfg(verus_keep_ghost)]
use crate::bind_paged::*;
#[cfg(verus_keep_ghost)]
use crate::contracts_table_copy_head::*;
#[cfg(verus_keep_ghost)]
use crate::optimized_graph::*;
#[cfg(verus_keep_ghost)]
use crate::bind_dense::*;
#[cfg(verus_keep_ghost)]
use crate::chains::*;
#[cfg(verus_keep_ghost)]
use crate::contracts::*;
#[cfg(verus_keep_ghost)]
use crate::dense::*;
#[cfg(verus_keep_ghost)]
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::layout::*;
#[cfg(verus_keep_ghost)]
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::unit::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Which contract and binding a
// unit has
/// The binding that every unit of contract `n` has.
pub open spec fn b1_binding_of(n: nat) -> Binding {
    if n == 15 {
        b1_bind_copy(b1_n_next())
    } else if n == 14 || n == 16 {
        b1_bind_pt()
    } else if n == 0 {
        b1_bind_table()
    } else {
        b1_decode_binding(n)
    }
}

/// The contract of unit `u` of plan `q`.
pub open spec fn b1_index(q: nat, u: nat) -> nat {
    if q == 0 {
        0
    } else if q == 1 {
        b1_prefill_contract(u).0
    } else {
        b1_decode_contract(u).0
    }
}

/// Every unit has contract `b1_index` and that contract's one binding, and every plan has the
/// miniature's frame.
pub proof fn lemma_unit_at(q: nat, u: int)
    requires
        q < b1_deployment().plans.len(),
        0 <= u < b1_deployment().plans[q as int].units.len(),
    ensures
        b1_index(q, u as nat) < 17,
        contract_of(b1_deployment(), q, u) == b1_contract_of(b1_index(q, u as nat)),
        plan_unit(b1_deployment(), q, u).binding == b1_binding_of(b1_index(q, u as nat)),
        b1_deployment().plans[q as int].frame == b1_frame(),
{
    reveal(b1_decode_binding);
    lemma_b1_deployment();
}

// -------------------------------------------------------- The body nodes are the optimized graph's
/// One body node `n = op(ports in order)`.
proof fn lemma_fits_one(g: OperatorGraph, k: KernelContract, b: Binding, n: GraphNodeId)
    requires
        b1_optimized_graph_shape(g),
        b1_optimized_graph_id(n),
        k.body.len() == 1 && b.body_nodes == seq![n],
        k.body[0].op == b1_optimized_graph_node(n).op && k.body[0].op.0 < b1_n_ops(),
        b1_kind_of_op(k.body[0].op) is Continuous || b1_kind_of_op(k.body[0].op) is Discrete,
        k.body[0].args.len() == k.inputs.len() && b1_optimized_graph_node(n).inputs.len()
            == k.inputs.len(),
        forall|a: int|
            0 <= a < k.inputs.len() ==> #[trigger] k.body[0].args[a] == Operand::Input(a as nat)
                && b1_optimized_graph_node(n).inputs[a].source == b.inputs[a].node,
    ensures
        graph_fits(g, k, b),
{
    reveal(operand_follows);
    reveal(graph_fits);
    lemma_b1_optimized_graph_at(g, n);
    lemma_b1_optimized_graph_kind(g, k.body[0].op);
    assert(b.body_nodes[0] == n);
    assert forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies #[trigger] operand_follows(
        g,
        k,
        b,
        bi,
        a,
    ) by {
        assert(k.body[0].args[a] == Operand::Input(a as nat));
    }
}

/// The contracts that compute one value over two ports.
pub open spec fn two_ports(n: nat) -> bool {
    n == 1 || n == 2 || n == 3 || n == 4 || n == 6 || n == 9 || n == 10 || n == 11 || n == 12
}

/// The norm's two copies.
proof fn lemma_fits_norm(g: OperatorGraph, n: nat)
    requires
        b1_optimized_graph_shape(g),
        n == 1 || n == 2,
    ensures
        graph_fits(g, b1_contract_of(n), b1_binding_of(n)),
{
    reveal(b1_kind_of_op);
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_node_of);
    reveal(graph_fits);
    let (k, b) = (b1_contract_of(n), b1_binding_of(n));
    let node = b.body_nodes[0];
    lemma_b1_k_norm(0);
    lemma_b1_k_norm(1);
    reveal(b1_optimized_graph_node);
    reveal(b1_t_cur);
    reveal(b1_t_load);
    reveal(b1_t_window);
    assert(b.body_nodes == seq![node]);
    assert(k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1] == Operand::Input(1));
    assert(b1_optimized_graph_node(node).inputs[0].source == b.inputs[0].node
        && b1_optimized_graph_node(node).inputs[1].source == b.inputs[1].node);
    lemma_fits_one(g, k, b, node);
}

/// The KV write, the query and the attention.
proof fn lemma_fits_attention(g: OperatorGraph, n: nat)
    requires
        b1_optimized_graph_shape(g),
        n == 3 || n == 4 || n == 6,
    ensures
        graph_fits(g, b1_contract_of(n), b1_binding_of(n)),
{
    reveal(b1_kind_of_op);
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_node_of);
    let (k, b) = (b1_contract_of(n), b1_binding_of(n));
    let node = b.body_nodes[0];
    lemma_b1_k_kv();
    lemma_b1_k_q();
    lemma_b1_k_attn();
    reveal(b1_optimized_graph_node);
    reveal(b1_t_cur);
    reveal(b1_t_load);
    reveal(b1_t_window);
    assert(b.body_nodes == seq![node]);
    assert(k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1] == Operand::Input(1));
    assert(b1_optimized_graph_node(node).inputs[0].source == b.inputs[0].node
        && b1_optimized_graph_node(node).inputs[1].source == b.inputs[1].node);
    lemma_fits_one(g, k, b, node);
}

/// The MLP's two parts.
proof fn lemma_fits_parts(g: OperatorGraph, n: nat)
    requires
        b1_optimized_graph_shape(g),
        n == 9 || n == 10,
    ensures
        graph_fits(g, b1_contract_of(n), b1_binding_of(n)),
{
    reveal(b1_kind_of_op);
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    let (k, b) = (b1_contract_of(n), b1_binding_of(n));
    let node = b.body_nodes[0];
    lemma_b1_k_mlp_part(0);
    lemma_b1_k_mlp_part(1);
    reveal(b1_optimized_graph_node);
    reveal(b1_t_cur);
    reveal(b1_t_load);
    reveal(b1_t_window);
    assert(b.body_nodes == seq![node]);
    assert(k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1] == Operand::Input(1));
    assert(b1_optimized_graph_node(node).inputs[0].source == b.inputs[0].node
        && b1_optimized_graph_node(node).inputs[1].source == b.inputs[1].node);
    lemma_fits_one(g, k, b, node);
}

/// The parts' sum and the logits.
proof fn lemma_fits_sum(g: OperatorGraph, n: nat)
    requires
        b1_optimized_graph_shape(g),
        n == 11 || n == 12,
    ensures
        graph_fits(g, b1_contract_of(n), b1_binding_of(n)),
{
    reveal(b1_kind_of_op);
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_node_of);
    let (k, b) = (b1_contract_of(n), b1_binding_of(n));
    let node = b.body_nodes[0];
    lemma_b1_k_allreduce();
    lemma_b1_k_logits();
    reveal(b1_optimized_graph_node);
    reveal(b1_t_cur);
    reveal(b1_t_load);
    reveal(b1_t_window);
    assert(b.body_nodes == seq![node]);
    assert(k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1] == Operand::Input(1));
    assert(b1_optimized_graph_node(node).inputs[0].source == b.inputs[0].node
        && b1_optimized_graph_node(node).inputs[1].source == b.inputs[1].node);
    lemma_fits_one(g, k, b, node);
}

/// Those nine.
proof fn lemma_fits_two(g: OperatorGraph, n: nat)
    requires
        b1_optimized_graph_shape(g),
        two_ports(n),
    ensures
        graph_fits(g, b1_contract_of(n), b1_binding_of(n)),
{
    if n <= 2 {
        lemma_fits_norm(g, n);
    } else if n <= 6 {
        lemma_fits_attention(g, n);
    } else if n <= 10 {
        lemma_fits_parts(g, n);
    } else {
        lemma_fits_sum(g, n);
    }
}

/// The fused unit: the sum over the ports, and its activation over the sum.
proof fn lemma_fits_fused(g: OperatorGraph)
    requires
        b1_optimized_graph_shape(g),
    ensures
        graph_fits(g, b1_k_fused(), b1_bind_fused()),
{
    reveal(operand_follows);
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    reveal(graph_fits);
    let (k, b) = (b1_k_fused(), b1_bind_fused());
    lemma_b1_k_fused();
    lemma_b1_optimized_graph_at(g, b1_n_add());
    lemma_b1_optimized_graph_at(g, b1_n_act());
    lemma_b1_optimized_graph_kind(g, b1_op_add());
    lemma_b1_optimized_graph_kind(g, b1_op_relu());
    reveal(b1_optimized_graph_node);
    reveal(b1_t_cur);
    assert(b.body_nodes[0] == b1_n_add() && b.body_nodes[1] == b1_n_act());
    assert(k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1] == Operand::Input(1)
        && k.body[1].args[0] == Operand::Body(0));
    assert forall|bi: int| 0 <= bi < k.body.len() implies {
        &&& g.nodes.contains_key(#[trigger] b.body_nodes[bi])
        &&& g.nodes[b.body_nodes[bi]].op == k.body[bi].op
        &&& g.kinds.contains_key(k.body[bi].op)
        &&& (g.kinds[k.body[bi].op] is Continuous || g.kinds[k.body[bi].op] is Discrete)
        &&& g.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len()
    } by {
        assert(bi == 0 || bi == 1);
    }
    assert forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies #[trigger] operand_follows(
        g,
        k,
        b,
        bi,
        a,
    ) by {
        assert(bi == 0 || bi == 1);
        assert(a == 0 || a == 1);
    }
}

/// Every contract's body nodes are the optimized graph's.
proof fn lemma_fits(g: OperatorGraph, n: nat)
    requires
        b1_optimized_graph_shape(g),
        n < 17,
    ensures
        graph_fits(g, b1_contract_of(n), b1_binding_of(n)),
{
    reveal(b1_kind_of_op);
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_node_of);
    reveal(graph_fits);
    if two_ports(n) {
        lemma_fits_two(g, n);
    } else if n == 7 {
        lemma_fits_fused(g);
    } else if n == 0 {
        lemma_b1_k_table();
        reveal(b1_optimized_graph_node);
        lemma_fits_one(g, b1_k_table(), b1_bind_table(), b1_n_table());
    } else if n == 13 {
        lemma_b1_k_next();
        reveal(b1_optimized_graph_node);
        reveal(b1_t_cur);
        assert(b1_k_next().body[0].args[0] == Operand::Input(0));
        lemma_fits_one(g, b1_k_next(), b1_bind_next(), b1_n_next());
    } else {
        reveal(b1_k_copy_q);
        reveal(b1_k_copy_act);
        lemma_b1_k_pt();
        lemma_b1_k_readback();
        lemma_b1_k_host_read();
    }
}

// ---------------------------------------------------------------- The dense contracts
/// The contracts whose views are all dense.
pub open spec fn is_dense(n: nat) -> bool {
    n < 17 && n != 3 && n != 6
}

/// They are dense units.
proof fn lemma_dense_at(n: nat)
    requires
        is_dense(n),
    ensures
        dense_kind(b1_contract_of(n), b1_binding_of(n)),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_dense_table();
    lemma_dense_norm(0);
    lemma_dense_norm(1);
    lemma_dense_q();
    lemma_dense_copy_q();
    lemma_dense_fused();
    lemma_dense_copy_act();
    lemma_dense_mlp_part(0);
    lemma_dense_mlp_part(1);
    lemma_dense_allreduce();
    lemma_dense_logits();
    lemma_dense_next();
    lemma_dense_pt();
    lemma_dense_readback();
    lemma_dense_host_read();
}

/// Output `o` is a dense vector in one of the miniature's buffers.
#[verifier::opaque]
pub open spec fn out_in(k: KernelContract, o: int, b: BufferId) -> bool {
    b.0 < b1_nbuf() && exists|len: nat| (#[trigger] k.outputs[o]).view == b1_v_vec(b, len)
}

/// The outputs' buffers of contract `n`: one but for the AllReduce, which stores the sum on both
/// ranks.
#[verifier::opaque]
pub open spec fn b1_out_buf(n: nat, o: int) -> BufferId {
    if n == 0 {
        b1_b_table(1)
    } else if n == 1 {
        b1_b_x(0)
    } else if n == 2 {
        b1_b_x(1)
    } else if n == 4 {
        b1_b_q(1)
    } else if n == 5 {
        b1_b_q(0)
    } else if n == 7 {
        b1_b_act(0)
    } else if n == 8 {
        b1_b_act(1)
    } else if n == 9 {
        b1_b_ar(0)
    } else if n == 10 {
        b1_b_ar(1)
    } else if n == 11 {
        b1_b_ar(o as nat)
    } else if n == 12 {
        b1_b_log(0)
    } else if n == 13 {
        b1_b_next(0)
    } else {
        b1_b_next_host()
    }
}

/// Each output of a dense contract lies in its buffer.
proof fn lemma_outs_in(n: nat)
    requires
        is_dense(n),
    ensures
        b1_contract_of(n).outputs.len() <= 2,
        n != 11 ==> b1_contract_of(n).outputs.len() <= 1,
        forall|o: int|
            0 <= o < b1_contract_of(n).outputs.len() ==> #[trigger] out_in(
                b1_contract_of(n),
                o,
                b1_out_buf(n, o),
            ),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_out_buf);
    reveal(out_in);
    let k = b1_contract_of(n);
    lemma_b1_k_table();
    lemma_b1_k_norm(0);
    lemma_b1_k_norm(1);
    lemma_b1_k_q();
    lemma_b1_k_fused();
    lemma_b1_k_mlp_part(0);
    lemma_b1_k_mlp_part(1);
    lemma_b1_k_allreduce();
    lemma_b1_k_logits();
    lemma_b1_k_next();
    lemma_b1_k_pt();
    lemma_b1_k_readback();
    lemma_b1_k_host_read();
    reveal(b1_k_copy_q);
    reveal(b1_k_copy_act);
    let len: nat = if n == 13 || n == 15 {
        1
    } else {
        2
    };
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] out_in(
        k,
        o,
        b1_out_buf(n, o),
    ) by {
        assert(o == 0 || o == 1);
        assert(k.outputs[o].view == b1_v_vec(b1_out_buf(n, o), len));
    }
}

/// Dense vectors in two buffers are stored apart.
proof fn lemma_vecs_apart(m: Mem, args: Args, b1: BufferId, b2: BufferId)
    requires
        buffers_ok(args),
        b1.0 < b1_nbuf() && b2.0 < b1_nbuf() && b1 != b2,
    ensures
        views_separate(m, args, b1_v_vec(b1, 2), b1_v_vec(b2, 2)),
{
    reveal(buffers_ok);
    let (v1, v2) = (b1_v_vec(b1, 2), b1_v_vec(b2, 2));
    lemma_vec_writes(m, args, b1);
    lemma_vec_writes(m, args, b2);
    lemma_b1_v_vec(b1, 2);
    lemma_b1_v_vec(b2, 2);
    assert(room(args, b1).disjoint(room(args, b2)));
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v1.write_units[k1]), cell_bytes(m, args, p2, v2.write_units[k2])]
        point_ok(m, args, v1, p1) && point_ok(m, args, v2, p2) && 0 <= k1 < v1.write_units.len()
            && 0 <= k2 < v2.write_units.len() implies units_separate(
        m,
        args,
        v1,
        p1,
        k1,
        v2,
        p2,
        k2,
    ) by {
        let (c1, c2) = (
            cell_bytes(m, args, p1, v1.write_units[k1]),
            cell_bytes(m, args, p2, v2.write_units[k2]),
        );
        assert forall|x: Addr| c1.contains(x) implies !c2.contains(x) by {
            assert(cells_bytes(m, args, p1, v1.write_units).contains(x));
            assert(view_write_bytes(m, args, v1).contains(x));
            if c2.contains(x) {
                assert(cells_bytes(m, args, p2, v2.write_units).contains(x));
                assert(view_write_bytes(m, args, v2).contains(x));
            }
        }
        assert(c1.disjoint(c2));
    }
}

/// A dense contract's outputs have base addresses.
proof fn lemma_outs_based(args: Args, n: nat)
    requires
        buffers_ok(args),
        is_dense(n),
    ensures
        unit_based(args, b1_contract_of(n)),
{
    reveal(based);
    reveal(buffers_ok);
    reveal(out_in);
    reveal(unit_based);
    let k = b1_contract_of(n);
    lemma_outs_in(n);
    assert forall|o: int| 0 <= o < k.outputs.len() implies based(
        args,
        (#[trigger] k.outputs[o]).view,
    ) by {
        let b = b1_out_buf(n, o);
        assert(out_in(k, o, b));
        let len = choose|len: nat| k.outputs[o].view == b1_v_vec(b, len);
        lemma_b1_v_vec(b, len);
        assert(args.base.contains_key(b));
    }
}

/// The AllReduce's two outputs are stored apart.
// verus-lint: allow(spinoff-prover-cap): rlimit 745949 -> 256835 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
proof fn lemma_sum_apart(m: Mem, args: Args)
    requires
        buffers_ok(args),
    ensures
        outs_apart(m, args, b1_k_allreduce()),
{
    hide(views_separate);
    reveal(outs_apart);
    lemma_b1_k_allreduce();
    lemma_vecs_apart(m, args, b1_b_ar(0), b1_b_ar(1));
    lemma_vecs_apart(m, args, b1_b_ar(1), b1_b_ar(0));
}

/// Where there is at most one output, no two of them meet, in any contract.
proof fn lemma_single_output_apart(m: Mem, args: Args, k: KernelContract)
    requires
        k.outputs.len() <= 1,
    ensures
        outs_apart(m, args, k),
{
    reveal(outs_apart);
}

/// A contract with one output has no two to keep apart.
proof fn lemma_one_apart(m: Mem, args: Args, n: nat)
    requires
        is_dense(n),
        n != 11,
    ensures
        outs_apart(m, args, b1_contract_of(n)),
{
    lemma_outs_in(n);
    lemma_single_output_apart(m, args, b1_contract_of(n));
}

/// A dense contract's outputs have base addresses and are stored apart.
proof fn lemma_outs_placed(m: Mem, args: Args, n: nat)
    requires
        buffers_ok(args),
        is_dense(n),
    ensures
        unit_based(args, b1_contract_of(n)),
        outs_apart(m, args, b1_contract_of(n)),
{
    reveal(b1_contract_of);
    lemma_outs_based(args, n);
    if n == 11 {
        lemma_sum_apart(m, args);
    } else {
        lemma_one_apart(m, args, n);
    }
}

// ---------------------------------------------------------------- Every unit
/// A valid record's unit of contract `n` is bound right.
proof fn lemma_bound_at(w: EvaluationContext, d: Deployment, st: PlanInvocation, u: int, n: nat)
    requires
        n < 17,
        invocation_names_ok(w, d, st),
        invocation_shape_ok(d, st),
        0 <= u < st.units.len(),
        contract_of(d, st.plan, u) == b1_contract_of(n),
        plan_unit(d, st.plan, u).binding == b1_binding_of(n),
        b1_optimized_graph_shape(w.operator_graph),
        lens_are(w.operator_graph, b1_node_len()),
        buffers_ok(st.args),
        all_int_pre(b1_contract_of(n), st.units[u]),
    ensures
        binding_ok(w, b1_contract_of(n), b1_binding_of(n), st.args, st.names, entry(st.units[u])),
        words_stable(b1_contract_of(n), b1_binding_of(n), st.units[u]),
{
    reveal(b1_decode_binding);
    reveal(b1_contract_of);
    lemma_fits(w.operator_graph, n);
    assert(st.units[u].args == st.args);
    if is_dense(n) {
        lemma_dense_at(n);
        lemma_outs_placed(entry(st.units[u]), st.args, n);
        lemma_dense_bound(w, d, st, u, b1_node_len());
    } else {
        lemma_names_fit(w, d, st, u);
        if n == 3 {
            lemma_kv_bound(w, site_of(st, u), st.units[u]);
        } else {
            lemma_attn_bound(w, site_of(st, u), st.units[u]);
        }
    }
}

/// **The miniature's bindings**: `bindings_static_ok`, with no premise left.
pub proof fn lemma_b1_bindings_static_ok()
    ensures
        bindings_static_ok(b1_deployment()),
{
    reveal(b1_expand_facts);
    reveal(lens_are);
    let d = b1_deployment();
    lemma_b1_expand_facts();
    lemma_b1_deployment();
    lemma_b1_optimized_graph_shape_from_expand();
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
        lemma_unit_at(st.plan, u);
        lemma_buffers_ok(d, st.plan, st.args);
        assert(lens_are(w.operator_graph, b1_node_len()));
        lemma_bound_at(w, d, st, u, b1_index(st.plan, u as nat));
    }
}

} // verus!
