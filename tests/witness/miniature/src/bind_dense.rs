//! Every unit of the miniature but the KV write and the attention is a dense unit
//! (`unit::one_item`, `dense::all_dense`), so `dense::lemma_dense_bound` gives its bindings at
//! every valid record. The page-table unit is one too: it has no port, no body value and no output.
#[cfg(verus_keep_ghost)]
use crate::contracts::*;
#[cfg(verus_keep_ghost)]
use crate::contracts_table_copy_head::*;
#[cfg(verus_keep_ghost)]
use crate::chains::*;
#[cfg(verus_keep_ghost)]
use crate::dense::*;
#[cfg(verus_keep_ghost)]
use crate::unit::*;
#[cfg(verus_keep_ghost)]
use crate::layout::*;
#[cfg(verus_keep_ghost)]
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::model::graph::{GraphNodeId, OpId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::BufferId;
use vstd::prelude::*;

verus! {

/// The element count of a node's value.
pub open spec fn b1_node_len() -> spec_fn(GraphNodeId) -> nat {
    |n: GraphNodeId| b1_width_of(n.base)
}

/// Port `p` is boxed and dense, with one member.
pub open spec fn port_dense(k: KernelContract, b: Binding, p: int) -> bool {
    boxed_port(k, b, b1_node_len(), p) && dense(k.inputs[p].view) && k.inputs[p].view.bounds[1]
        == konst(1)
}

/// Output `o` is boxed and dense.
pub open spec fn out_dense(k: KernelContract, b: Binding, o: int) -> bool {
    boxed_out(k, b, b1_node_len(), o) && dense(k.outputs[o].view)
}

/// The two data facts of a dense unit.
pub open spec fn dense_kind(k: KernelContract, b: Binding) -> bool {
    one_item(k, b, b1_node_len()) && all_dense(k)
}

/// The miniature's dense vector is one.
pub proof fn lemma_vec_dense(b: BufferId, len: nat)
    ensures
        boxed(b1_v_vec(b, len), konst(1), len),
        dense(b1_v_vec(b, len)),
        b1_v_vec(b, len).bounds[1] == konst(1),
{
    reveal(params_only);
    reveal(boxed);
    reveal(dense);
    lemma_b1_v_vec(b, len);
}

/// The miniature's targets load no word.
pub proof fn lemma_targets_plain(n: GraphNodeId)
    ensures
        plain_target(b1_t_cur(n)) && b1_t_cur(n).node == n,
        plain_target(b1_t_load(n)) && b1_t_load(n).node == n,
{
    lemma_no_pin();
    reveal(b1_t_cur);
    reveal(b1_t_load);
}

/// Port `p` reads a dense vector of the bound node's length.
proof fn lemma_port(k: KernelContract, b: Binding, p: int, buf: BufferId, len: nat)
    requires
        k.inputs[p] == b1_port(b1_v_vec(buf, len)),
        plain_target(b.inputs[p]),
        b1_width_of(b.inputs[p].node.base) == len,
        len > 0,
    ensures
        port_dense(k, b, p),
{
    lemma_no_pin();
    lemma_vec_dense(buf, len);
}

/// Output `o` stores a dense vector of the bound node's length.
proof fn lemma_out(k: KernelContract, b: Binding, o: int, buf: BufferId, len: nat, src: Operand)
    requires
        k.outputs[o] == out(b1_v_vec(buf, len), src),
        plain_target(b.outputs[o]),
        b1_width_of(b.outputs[o].node.base) == len,
        output_follows(k, b, o),
        src matches Operand::Input(p) ==> k.inputs[p as int].view.bounds[1] == konst(1),
    ensures
        out_dense(k, b, o),
{
    reveal(boxed_out);
    lemma_no_pin();
    lemma_vec_dense(buf, len);
}

/// One body node over every port, or none and one output that copies the one port, reads every
/// port.
pub proof fn lemma_used(k: KernelContract)
    requires
        k.inputs.len() <= 2,
        k.body.len() >= 1 ==> k.body[0].args.len() >= k.inputs.len() && forall|p: int|
            0 <= p < k.inputs.len() ==> #[trigger] k.body[0].args[p] == Operand::Input(p as nat),
        k.body.len() == 0 && k.inputs.len() > 0 ==> k.inputs.len() == 1 && k.outputs.len() >= 1
            && k.outputs[0].source == Operand::Input(0),
    ensures
        ports_used(k),
{
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_used(k, p) by {
        if k.body.len() >= 1 {
            assert(k.body[0].args[p] == Operand::Input(p as nat));
        } else {
            assert(k.outputs[0].source == Operand::Input(p as nat));
        }
    }
}

/// `dense_kind` of a unit, from the facts of its binding, of each port and of each output.
proof fn lemma_unit(k: KernelContract, b: Binding)
    requires
        k.items == b1_one(),
        b.body_nodes.len() == k.body.len() && b.inputs.len() == k.inputs.len() && b.outputs.len()
            == k.outputs.len(),
        b.body_nodes.no_duplicates(),
        b.item_group == b1_item_group() || b.item_group == b1_load_group(),
        b.item_index == b1_item_index() || b.item_index == b1_load_index(),
        forall|bi: int|
            0 <= bi < k.body.len() ==> (#[trigger] k.body[bi]).len == plain(
                konst(b1_width_of(b.body_nodes[bi].base) as int),
            ),
        forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] port_dense(k, b, p),
        forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] out_dense(k, b, o),
        ports_used(k),
        takes_no_other_item(k),
    ensures
        dense_kind(k, b),
{
    let nl = b1_node_len();
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] boxed_port(k, b, nl, p) by {
        assert(port_dense(k, b, p));
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] boxed_out(k, b, nl, o) by {
        assert(out_dense(k, b, o));
    }
    assert(one_item(k, b, nl)) by {
        reveal(one_item);
    }
    assert(all_dense(k)) by {
        reveal(all_dense);
        assert forall|p: int| 0 <= p < k.inputs.len() implies dense((#[trigger] k.inputs[p]).view)
            && k.inputs[p].view.bounds[1] == konst(1) by {
            assert(port_dense(k, b, p));
        }
        assert forall|o: int| 0 <= o < k.outputs.len() implies dense(
            (#[trigger] k.outputs[o]).view,
        ) by {
            assert(out_dense(k, b, o));
        }
    }
}

/// A unit of one body value over two dense ports, stored by one dense output: the operator, the
/// node and its length, each port's buffer and length, and the output's buffer.
pub struct TwoPort {
    /// The operator.
    pub op: OpId,
    /// The node, and its element count.
    pub n: (GraphNodeId, nat),
    /// Each port's buffer and element count.
    pub p: ((BufferId, nat), (BufferId, nat)),
    /// The output's buffer.
    pub out: BufferId,
}

/// Six units of the miniature have that form.
proof fn lemma_two_port(k: KernelContract, b: Binding, t: TwoPort)
    requires
        k.items == b1_one(),
        k.inputs == seq![b1_port(b1_v_vec(t.p.0.0, t.p.0.1)), b1_port(b1_v_vec(t.p.1.0, t.p.1.1))],
        k.body == seq![b1_body(t.op, seq![Operand::Input(0), Operand::Input(1)], t.n.1)],
        k.outputs == seq![out(b1_v_vec(t.out, t.n.1), Operand::Body(0))],
        b.body_nodes == seq![t.n.0] && b.item_group == b1_item_group() && b.item_index
            == b1_item_index(),
        b.inputs.len() == 2 && plain_target(b.inputs[0]) && plain_target(b.inputs[1]),
        b.outputs == seq![b1_t_cur(t.n.0)],
        b1_width_of(t.n.0.base) == t.n.1,
        b1_width_of(b.inputs[0].node.base) == t.p.0.1 && b1_width_of(b.inputs[1].node.base)
            == t.p.1.1,
        t.p.0.1 > 0 && t.p.1.1 > 0,
    ensures
        dense_kind(k, b),
{
    lemma_b1_t_cur(t.n.0);
    lemma_targets_plain(t.n.0);
    assert(k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1] == Operand::Input(1));
    lemma_used(k);
    lemma_port(k, b, 0, t.p.0.0, t.p.0.1);
    lemma_port(k, b, 1, t.p.1.0, t.p.1.1);
    lemma_out(k, b, 0, t.out, t.n.1, Operand::Body(0));
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_dense(k, b, p) by {
        assert(p == 0 || p == 1);
    }
    lemma_unit(k, b);
}

/// The norm on rank `r`.
pub proof fn lemma_dense_norm(r: nat)
    ensures
        dense_kind(b1_k_norm(r), b1_bind_norm(r)),
{
    reveal(b1_width_of);
    lemma_b1_k_norm(r);
    lemma_targets_plain(b1_n_tok());
    lemma_targets_plain(b1_n_w_norm());
    lemma_two_port(
        b1_k_norm(r),
        b1_bind_norm(r),
        TwoPort {
            op: b1_op_mul(),
            n: (b1_n2_norm(r), 2),
            p: ((b1_b_tok(r), 2), (b1_b_w_norm(r), 2)),
            out: b1_b_x(r),
        },
    );
}

/// The query.
pub proof fn lemma_dense_q()
    ensures
        dense_kind(b1_k_q(), b1_bind_q()),
{
    reveal(b1_width_of);
    lemma_b1_k_q();
    lemma_targets_plain(b1_n2_norm(1));
    lemma_targets_plain(b1_n_table());
    lemma_two_port(
        b1_k_q(),
        b1_bind_q(),
        TwoPort {
            op: b1_op_mul(),
            n: (b1_n_q(), 2),
            p: ((b1_b_x(1), 2), (b1_b_table(1), 2)),
            out: b1_b_q(1),
        },
    );
}

/// The MLP's part `k`.
pub proof fn lemma_dense_mlp_part(k: nat)
    ensures
        dense_kind(b1_k_mlp_part(k), b1_bind_mlp_part(k)),
{
    reveal(b1_width_of);
    lemma_b1_k_mlp_part(k);
    lemma_targets_plain(b1_n_act());
    lemma_targets_plain(b1_n_w_mlp());
    lemma_two_port(
        b1_k_mlp_part(k),
        b1_bind_mlp_part(k),
        TwoPort {
            op: b1_op_mlp_part(k),
            n: (b1_n2_mlp(k), 2),
            p: ((b1_b_act(k), 2), (b1_b_w_mlp(k), 4)),
            out: b1_b_ar(k),
        },
    );
}

/// The logits.
pub proof fn lemma_dense_logits()
    ensures
        dense_kind(b1_k_logits(), b1_bind_logits()),
{
    reveal(b1_width_of);
    lemma_b1_k_logits();
    lemma_targets_plain(b1_n_mlp());
    lemma_targets_plain(b1_n_w_head());
    lemma_two_port(
        b1_k_logits(),
        b1_bind_logits(),
        TwoPort {
            op: b1_op_matvec(),
            n: (b1_n_logits(), 2),
            p: ((b1_b_ar(0), 2), (b1_b_w_head(0), 4)),
            out: b1_b_log(0),
        },
    );
}

/// The next token: one port, one element.
pub proof fn lemma_dense_next()
    ensures
        dense_kind(b1_k_next(), b1_bind_next()),
{
    reveal(b1_width_of);
    let (k, b) = (b1_k_next(), b1_bind_next());
    lemma_b1_k_next();
    lemma_targets_plain(b1_n_logits());
    lemma_targets_plain(b1_n_next());
    lemma_b1_t_cur(b1_n_next());
    assert(k.body[0].args[0] == Operand::Input(0));
    lemma_used(k);
    lemma_port(k, b, 0, b1_b_log(0), 2);
    lemma_out(k, b, 0, b1_b_next(0), 1, Operand::Body(0));
    lemma_unit(k, b);
}

/// The startup table: no port.
pub proof fn lemma_dense_table()
    ensures
        dense_kind(b1_k_table(), b1_bind_table()),
{
    reveal(b1_width_of);
    let (k, b) = (b1_k_table(), b1_bind_table());
    lemma_b1_k_table();
    lemma_targets_plain(b1_n_table());
    lemma_b1_t_load(b1_n_table());
    lemma_used(k);
    lemma_out(k, b, 0, b1_b_table(1), 2, Operand::Body(0));
    lemma_unit(k, b);
}

/// The page-table write: no port, no body value, no output.
pub proof fn lemma_dense_pt()
    ensures
        dense_kind(b1_k_pt(), b1_bind_pt()),
{
    lemma_b1_k_pt();
    lemma_used(b1_k_pt());
    lemma_unit(b1_k_pt(), b1_bind_pt());
}

/// The host's read of the token: no port, no body value, no output.
pub proof fn lemma_dense_host_read()
    ensures
        dense_kind(b1_k_host_read(), b1_bind_pt()),
{
    lemma_b1_k_host_read();
    lemma_used(b1_k_host_read());
    lemma_unit(b1_k_host_read(), b1_bind_pt());
}

/// A copy of one value to another buffer.
proof fn lemma_copy(k: KernelContract, n: GraphNodeId, src: BufferId, dst: BufferId, len: nat)
    requires
        k.items == b1_one(),
        k.inputs == seq![b1_port(b1_v_vec(src, len))],
        k.body.len() == 0,
        k.outputs == seq![out(b1_v_vec(dst, len), Operand::Input(0))],
        b1_width_of(n.base) == len,
        len > 0,
    ensures
        dense_kind(k, b1_bind_copy(n)),
{
    let b = b1_bind_copy(n);
    lemma_targets_plain(n);
    lemma_used(k);
    lemma_port(k, b, 0, src, len);
    lemma_vec_dense(src, len);
    lemma_out(k, b, 0, dst, len, Operand::Input(0));
    lemma_unit(k, b);
}

/// The query's copy to rank 0.
pub proof fn lemma_dense_copy_q()
    ensures
        dense_kind(b1_k_copy_q(), b1_bind_copy(b1_n_q())),
{
    reveal(b1_width_of);
    reveal(b1_copy);
    reveal(b1_k_copy_q);
    lemma_copy(b1_k_copy_q(), b1_n_q(), b1_b_q(1), b1_b_q(0), 2);
}

/// The activation's copy to rank 1.
pub proof fn lemma_dense_copy_act()
    ensures
        dense_kind(b1_k_copy_act(), b1_bind_copy(b1_n_act())),
{
    reveal(b1_width_of);
    reveal(b1_copy);
    reveal(b1_k_copy_act);
    lemma_copy(b1_k_copy_act(), b1_n_act(), b1_b_act(0), b1_b_act(1), 2);
}

/// The emitted token's copy to the host.
pub proof fn lemma_dense_readback()
    ensures
        dense_kind(b1_k_readback(), b1_bind_copy(b1_n_next())),
{
    reveal(b1_width_of);
    lemma_b1_k_readback();
    lemma_copy(b1_k_readback(), b1_n_next(), b1_b_next(0), b1_b_next_host(), 1);
}

/// The joint sum: two ports, and the sum stored on both ranks.
pub proof fn lemma_dense_allreduce()
    ensures
        dense_kind(b1_k_allreduce(), b1_bind_allreduce()),
{
    reveal(b1_width_of);
    let (k, b) = (b1_k_allreduce(), b1_bind_allreduce());
    lemma_b1_k_allreduce();
    lemma_targets_plain(b1_n2_mlp(0));
    lemma_targets_plain(b1_n2_mlp(1));
    lemma_targets_plain(b1_n_mlp());
    lemma_b1_t_cur(b1_n_mlp());
    assert(k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1] == Operand::Input(1));
    lemma_used(k);
    lemma_port(k, b, 0, b1_b_ar(0), 2);
    lemma_port(k, b, 1, b1_b_ar(1), 2);
    lemma_out(k, b, 0, b1_b_ar(0), 2, Operand::Body(0));
    lemma_out(k, b, 1, b1_b_ar(1), 2, Operand::Body(0));
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_dense(k, b, p) by {
        assert(p == 0 || p == 1);
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] out_dense(k, b, o) by {
        assert(o == 0 || o == 1);
    }
    lemma_unit(k, b);
}

/// The fused unit: the sum stays in a register, and its activation is stored.
pub proof fn lemma_dense_fused()
    ensures
        dense_kind(b1_k_fused(), b1_bind_fused()),
{
    reveal(b1_width_of);
    let (k, b) = (b1_k_fused(), b1_bind_fused());
    lemma_b1_k_fused();
    lemma_targets_plain(b1_n_tok());
    lemma_targets_plain(b1_n_attn());
    lemma_targets_plain(b1_n_act());
    lemma_b1_t_cur(b1_n_act());
    assert(k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1] == Operand::Input(1));
    lemma_used(k);
    lemma_port(k, b, 0, b1_b_tok(0), 2);
    lemma_port(k, b, 1, b1_b_att(0), 2);
    lemma_out(k, b, 0, b1_b_act(0), 2, Operand::Body(1));
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_dense(k, b, p) by {
        assert(p == 0 || p == 1);
    }
    assert forall|bi: int| 0 <= bi < k.body.len() implies (#[trigger] k.body[bi]).len == plain(
        konst(b1_width_of(b.body_nodes[bi].base) as int),
    ) by {
        assert(bi == 0 || bi == 1);
    }
    lemma_unit(k, b);
}

} // verus!
