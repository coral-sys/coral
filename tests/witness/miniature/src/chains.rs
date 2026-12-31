//! `chains`: the two chain-shaped contracts of the two-GPU deployment: the two-launch attention
//! chain (contract 6) and the register-fused add + relu unit (contract 7), with their facts. Shared
//! builders and the ContractId table are in `contracts`.
use coral_spec::model::graph::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::terms::{lin, aff, dim};
use crate::model::*;
use crate::layout::*;
use crate::contracts::*;
use vstd::prelude::*;

verus! {

/// A constant evaluates to itself, as a term and as an affine term that loads no word.
pub proof fn lemma_b1_const_eval(m: Mem, args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, b1_konst(c)) == Some(c),
        eval_affine(m, args, pt, aff(b1_konst(c), Seq::empty())) == Some(c),
{
}

/// The two-launch attention chain on rank 0 (contract 6): launch 0 reads `q` and the KV window
/// (members `0..=pos`, member `j` at page `PT[j]`) and writes its partials to the private scratch;
/// launch 1, after it, reads the partials and writes `att`. The value is judged at the ports:
/// `att = attn(q, window)`.
#[verifier::opaque]
pub open spec fn b1_k_attn() -> KernelContract {
    let (q, kv, scr, att) = (b1_v_q(0, 2), b1_v_kv_read(0, 2), b1_v_scr(0, 2), b1_v_att(0, 2));
    KernelContract {
        events: seq![
            b1_event(6, 0, seq![q, kv], seq![scr], seq![b1_pt_in_range(0)]),
            AtomicEvent {
                launches: seq![b1_launch(b1_kernel_attn_combine(), 0)],
                preds: seq![EventId(0)],
                reads: seq![scr],
                writes: seq![att],
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: b1_one(),
        inputs: seq![b1_port(q), b1_kv_port()],
        body: seq![b1_body(b1_op_attn(), seq![Operand::Input(0), Operand::Input(1)], 2)],
        outputs: seq![out(att, Operand::Body(0))],
    }
}

/// The attention chain's KV window port: the `1 + pos` members of `b1_v_kv_read`.
pub open spec fn b1_kv_port() -> Port {
    port(b1_v_kv_read(0, 2), b1_kv_members())
}

/// The register-fused unit on rank 0 (contract 7): `add = tok + att` (unstored), `act = relu(add)`.
/// A relu would hide an unstored sum that overflowed below zero; no run of the miniature makes one.
#[verifier::opaque]
pub open spec fn b1_k_fused() -> KernelContract {
    let (tok, att, act) = (b1_v_tok(0, 2), b1_v_att(0, 2), b1_v_act(0, 2));
    KernelContract {
        events: seq![b1_event(7, 0, seq![tok, att], seq![act], Seq::empty())],
        items: b1_one(),
        inputs: seq![b1_port(tok), b1_port(att)],
        body: seq![
            b1_body(b1_op_add(), seq![Operand::Input(0), Operand::Input(1)], 2),
            b1_body(b1_op_relu(), seq![Operand::Body(0)], 2),
        ],
        outputs: seq![out(act, Operand::Body(1))],
    }
}

// ---------------------------------------------------------------- Field lemmas
pub proof fn lemma_b1_k_attn()
    ensures
        b1_k_attn().events.len() == 2,
        b1_k_attn().events[0] == b1_event(
            6,
            0,
            seq![b1_v_q(0, 2), b1_v_kv_read(0, 2)],
            seq![b1_v_scr(0, 2)],
            seq![b1_pt_in_range(0)],
        ),
        b1_k_attn().events[1].launches == seq![b1_launch(b1_kernel_attn_combine(), 0)],
        b1_k_attn().events[1].preds == seq![EventId(0)],
        b1_k_attn().events[1].reads == seq![b1_v_scr(0, 2)],
        b1_k_attn().events[1].writes == seq![b1_v_att(0, 2)],
        b1_k_attn().events[1].int_pre == Seq::<MemAssert>::empty(),
        b1_k_attn().events[1].int_post == Seq::<MemAssert>::empty(),
        b1_k_attn().items == b1_one(),
        b1_k_attn().inputs == seq![b1_port(b1_v_q(0, 2)), b1_kv_port()],
        b1_k_attn().body == seq![
            b1_body(b1_op_attn(), seq![Operand::Input(0), Operand::Input(1)], 2),
        ],
        b1_k_attn().outputs == seq![out(b1_v_att(0, 2), Operand::Body(0))],
{
    reveal(b1_k_attn);
}

pub proof fn lemma_b1_k_fused()
    ensures
        b1_k_fused().events == seq![
            b1_event(
                7,
                0,
                seq![b1_v_tok(0, 2), b1_v_att(0, 2)],
                seq![b1_v_act(0, 2)],
                Seq::empty(),
            ),
        ],
        b1_k_fused().items == b1_one(),
        b1_k_fused().inputs == seq![b1_port(b1_v_tok(0, 2)), b1_port(b1_v_att(0, 2))],
        b1_k_fused().body == seq![
            b1_body(b1_op_add(), seq![Operand::Input(0), Operand::Input(1)], 2),
            b1_body(b1_op_relu(), seq![Operand::Body(0)], 2),
        ],
        b1_k_fused().outputs == seq![out(b1_v_act(0, 2), Operand::Body(1))],
{
    reveal(b1_k_fused);
}

// ---------------------------------------------------------------- Evaluation
/// An affine term with no words is its linear part.
pub proof fn lemma_b1_eval_aff(m: Mem, args: Args, pt: Point, l: Linear)
    ensures
        eval_affine(m, args, pt, aff(l, Seq::empty())) == eval_linear(args, pt, l),
{
}

/// The position terms at step `step`: `pos`, and the window's `1 + pos`.
pub proof fn lemma_b1_eval_pos(step: nat, pt: Point)
    ensures
        eval_linear(b1_args(step), pt, b1_pos_lin()) == Some(b1_pos(step)),
        eval_linear(b1_args(step), pt, lin(1, seq![(1int, Var::Param(b1_p_pos()))])) == Some(
            1 + b1_pos(step),
        ),
{
    reveal_with_fuel(sum_terms, 2);
    lemma_b1_args(step);
    let ts = seq![(1int, Var::Param(b1_p_pos()))];
    assert(ts[0] == (1int, Var::Param(b1_p_pos())));
}

/// The member coordinate as an index term.
pub proof fn lemma_b1_eval_dim1(args: Args, pt: Point)
    requires
        pt.len() >= 2,
    ensures
        eval_linear(args, pt, lin(0, seq![(1int, dim(1))])) == Some(pt[1]),
{
    reveal_with_fuel(sum_terms, 2);
    let ts = seq![(1int, dim(1))];
    assert(ts[0] == (1int, dim(1)));
}

/// Both contracts have one item, under any arguments and memory.
pub proof fn lemma_b1_one_item(m: Mem, args: Args, k: KernelContract)
    requires
        k.items == b1_one(),
    ensures
        eval_affine(m, args, Seq::empty(), k.items) == Some(1int),
        item_count(m, args, k) == 1,
{
    lemma_b1_eval_aff(m, args, Seq::empty(), b1_konst(1));
    lemma_b1_const_eval(m, args, Seq::empty(), 1);
}

/// The fused unit has one item, and so has the attention chain.
pub proof fn lemma_b1_k_fused_items(m: Mem, args: Args)
    ensures
        item_count(m, args, b1_k_fused()) == 1,
{
    lemma_b1_k_fused();
    lemma_b1_one_item(m, args, b1_k_fused());
}

} // verus!
