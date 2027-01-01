//! `contracts`: the kernel contracts of the two-GPU deployment as data, one per unit kind and rank,
//! plus the builders that the contract files share.
//!
//! ContractId `n` is unit kind n: 0 table (r1), 1 norm r0, 2 norm r1, 3 kv (r0), 4 q (r1), 5 copy q
//! r1 -> r0, 6 attention chain (r0), 7 fused add + relu (r0), 8 copy act r0 -> r1, 9 mlp part 0
//! (r0), 10 mlp part 1 (r1), 11 joint AllReduce (r0 + r1), 12 logits (r0), 13 next (r0), 14
//! page-table write (r0), 15 copy of the token to the host, 16 host read of it. This file has 1, 2,
//! 3, 4, 11 and 14 (the page-table write); `chains` has 6 and 7, `contracts_table_copy_head` the
//! rest. Each contract has one item; its views come from `layout` (element counts from
//! `model::b1_width_of`). Every contract literal is opaque, read through its field lemma.
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::terms::{lin, aff};
use crate::model::*;
use crate::layout::*;
use vstd::prelude::*;

verus! {

/// The kernel that combines the attention's scratch (its second launch).
pub open spec fn b1_kernel_attn_combine() -> nat {
    106
}

/// The buffers that rank `r`'s launch of kernel `n` receives a pointer to: every buffer its event
/// touches, on its own device or its peer's. The host's read receives none: it is our own code.
#[verifier::opaque]
pub open spec fn b1_handed(n: nat, r: nat) -> Seq<BufferId> {
    if n == 0 {
        seq![b1_b_table(1)]
    } else if n == 1 || n == 2 {
        seq![b1_b_tok(r), b1_b_w_norm(r), b1_b_x(r)]
    } else if n == 3 {
        seq![b1_b_x(0), b1_b_w_attn(0), b1_b_pt(0), b1_b_kv(0)]
    } else if n == 4 {
        seq![b1_b_x(1), b1_b_table(1), b1_b_q(1)]
    } else if n == 5 {
        seq![b1_b_q(1), b1_b_q(0)]
    } else if n == 6 {
        seq![b1_b_q(0), b1_b_kv(0), b1_b_pt(0), b1_b_scr(0)]
    } else if n == b1_kernel_attn_combine() {
        seq![b1_b_scr(0), b1_b_att(0)]
    } else if n == 7 {
        seq![b1_b_tok(0), b1_b_att(0), b1_b_act(0)]
    } else if n == 8 {
        seq![b1_b_act(0), b1_b_act(1)]
    } else if n == 9 || n == 10 {
        seq![b1_b_act(r), b1_b_w_mlp(r), b1_b_ar(r)]
    } else if n == 11 {
        seq![b1_b_ar(r)]
    } else if n == 12 {
        seq![b1_b_ar(0), b1_b_w_head(0), b1_b_log(0)]
    } else if n == 13 {
        seq![b1_b_log(0), b1_b_next(0)]
    } else if n == 14 {
        seq![b1_b_prefix(), b1_b_pt(0)]
    } else {
        seq![b1_b_next(0), b1_b_next_host()]
    }
}

/// The argument list of that launch: a pointer to the first byte of each of those buffers.
pub open spec fn b1_ptrs(n: nat, r: nat) -> Seq<ArgSlot> {
    Seq::new(
        b1_handed(n, r).len(),
        |s: int|
            ArgSlot::Ptr {
                buffer: b1_handed(n, r)[s],
                offset: aff(lin(0, Seq::empty()), Seq::empty()),
            },
    )
}

/// One launch of kernel `n` on rank (and device) `r`: one block of one thread group (the grid is
/// not modeled further).
#[verifier::opaque]
pub open spec fn b1_launch(n: nat, r: nat) -> Launch {
    Launch {
        kernel: KernelId(n),
        rank: RankId(r),
        device: DeviceId(r),
        // One byte stands for the hash: the instance only needs digests to differ between kernels.
        digest: seq![(n % 256) as u8],
        grid: seq![b1_one()],
        block: seq![b1_one()],
        peer: None,
        slots: b1_ptrs(n, r),
        // The all-reduce's two launches share the ranks' one communicator.
        comm: if n == 11 {
            Some(CommId(0))
        } else {
            None
        },
    }
}

/// The constant 1 (one item; one member).
pub open spec fn b1_one() -> Affine {
    aff(lin(1, Seq::empty()), Seq::empty())
}

/// A port of one member.
pub open spec fn b1_port(v: View) -> Port {
    port(v, b1_one())
}

/// No operand of `k` reads a value of another item.
pub open spec fn takes_no_other_item(k: KernelContract) -> bool {
    forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> !(k.body[bi].args[a] is Carry)
            && !(k.body[bi].args[a] is Extended)
}

/// A body node of `len` elements.
pub open spec fn b1_body(op: OpId, args: Seq<Operand>, len: nat) -> BodyNode {
    BodyNode { op, args, len: aff(lin(len as int, Seq::empty()), Seq::empty()) }
}

/// A copy's launch: kernel `n` on rank (and device) `r`, reading the other rank's device as its
/// peer.
#[verifier::opaque]
pub open spec fn b1_copy_launch(n: nat, r: nat) -> Launch {
    Launch {
        kernel: KernelId(n),
        rank: RankId(r),
        device: DeviceId(r),
        // One byte stands for the hash: the instance only needs digests to differ between kernels.
        digest: seq![(n % 256) as u8],
        grid: seq![b1_one()],
        block: seq![b1_one()],
        peer: Some(DeviceId((1 - r) as nat)),
        slots: b1_ptrs(n, r),
        comm: None,
    }
}

/// One event of one launch of kernel `n` on rank `r`, with no predecessor and no integer
/// postcondition.
pub open spec fn b1_event(
    n: nat,
    r: nat,
    reads: Seq<View>,
    writes: Seq<View>,
    int_pre: Seq<MemAssert>,
) -> AtomicEvent {
    AtomicEvent {
        launches: seq![b1_launch(n, r)],
        preds: Seq::empty(),
        reads,
        writes,
        int_pre,
        int_post: Seq::empty(),
    }
}

// ---------------------------------------------------------------- Contracts
/// Norm copy on rank `r` (contract `1 + r`): `x[r] = tok * w_norm`, elementwise.
#[verifier::opaque]
pub open spec fn b1_k_norm(r: nat) -> KernelContract {
    let (tok, w, x) = (b1_v_tok(r, 2), b1_v_w_norm(r, 2), b1_v_x(r, 2));
    KernelContract {
        events: seq![b1_event(1 + r, r, seq![tok, w], seq![x], Seq::empty())],
        items: b1_one(),
        inputs: seq![b1_port(tok), b1_port(w)],
        body: seq![b1_body(b1_op_mul(), seq![Operand::Input(0), Operand::Input(1)], 2)],
        outputs: seq![out(x, Operand::Body(0))],
    }
}

/// `kv = w_attn . x[0]` on rank 0 (contract 3), stored at the step's own KV position (page
/// `PT[pos]`). Its event reads the page-table row, since the write view's offset loads `PT[pos]`
/// (`cites_its_events`).
#[verifier::opaque]
pub open spec fn b1_k_kv() -> KernelContract {
    let (x, w, kv) = (b1_v_x(0, 2), b1_v_w_attn(0, 4), b1_v_kv_write(0, 2));
    KernelContract {
        events: seq![b1_event(3, 0, seq![x, w, b1_v_pt(0)], seq![kv], seq![b1_pt_in_range(0)])],
        items: b1_one(),
        inputs: seq![b1_port(x), b1_port(w)],
        body: seq![b1_body(b1_op_matvec(), seq![Operand::Input(0), Operand::Input(1)], 2)],
        outputs: seq![out(kv, Operand::Body(0))],
    }
}

/// `q = x[1] * table` on rank 1 (contract 4), the table of the prefix step.
#[verifier::opaque]
pub open spec fn b1_k_q() -> KernelContract {
    let (x, t, q) = (b1_v_x(1, 2), b1_v_table(1, 2), b1_v_q(1, 2));
    KernelContract {
        events: seq![b1_event(4, 1, seq![x, t], seq![q], Seq::empty())],
        items: b1_one(),
        inputs: seq![b1_port(x), b1_port(t)],
        body: seq![b1_body(b1_op_mul(), seq![Operand::Input(0), Operand::Input(1)], 2)],
        outputs: seq![out(q, Operand::Body(0))],
    }
}

/// The joint in-place AllReduce (contract 11): one event with a launch on each rank; both ranks
/// read their partial at entry, and the sum is stored in place on both.
#[verifier::opaque]
pub open spec fn b1_k_allreduce() -> KernelContract {
    let (a0, a1) = (b1_v_ar(0, 2), b1_v_ar(1, 2));
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![b1_launch(11, 0), b1_launch(11, 1)],
                preds: Seq::empty(),
                reads: seq![a0, a1],
                writes: seq![a0, a1],
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: b1_one(),
        inputs: seq![b1_port(a0), b1_port(a1)],
        body: seq![b1_body(b1_op_add(), seq![Operand::Input(0), Operand::Input(1)], 2)],
        outputs: seq![out(a0, Operand::Body(0)), out(a1, Operand::Body(0))],
    }
}

/// The page-table write on rank 0 (contract 14), a kernel here, not host work: no ports, no body,
/// no outputs; it writes the step's page-table row, with entry 0 copied from the prefix's page
/// word, which it needs to be 0, and promises every entry names a page of the pool, entry 0 is the
/// shared prefix page 0, and every later entry is a page other than 0 (so a decode step's own KV
/// write never lands on the prefix page). The promises are trusted, as every contract is.
#[verifier::opaque]
pub open spec fn b1_k_pt() -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![b1_launch(14, 0)],
                preds: Seq::empty(),
                reads: seq![b1_v_prefix()],
                writes: seq![b1_v_pt(0)],
                int_pre: seq![b1_prefix_zero()],
                int_post: seq![b1_pt_in_range(0), b1_pt_prefix_zero(0), b1_pt_tail_nonzero(0)],
            },
        ],
        items: b1_one(),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

// ---------------------------------------------------------------- Field lemmas
pub proof fn lemma_b1_k_norm(r: nat)
    ensures
        b1_k_norm(r).events == seq![
            b1_event(
                1 + r,
                r,
                seq![b1_v_tok(r, 2), b1_v_w_norm(r, 2)],
                seq![b1_v_x(r, 2)],
                Seq::empty(),
            ),
        ],
        b1_k_norm(r).items == b1_one(),
        b1_k_norm(r).inputs == seq![b1_port(b1_v_tok(r, 2)), b1_port(b1_v_w_norm(r, 2))],
        b1_k_norm(r).body == seq![
            b1_body(b1_op_mul(), seq![Operand::Input(0), Operand::Input(1)], 2),
        ],
        b1_k_norm(r).outputs == seq![out(b1_v_x(r, 2), Operand::Body(0))],
{
    reveal(b1_k_norm);
}

pub proof fn lemma_b1_k_kv()
    ensures
        b1_k_kv().events == seq![
            b1_event(
                3,
                0,
                seq![b1_v_x(0, 2), b1_v_w_attn(0, 4), b1_v_pt(0)],
                seq![b1_v_kv_write(0, 2)],
                seq![b1_pt_in_range(0)],
            ),
        ],
        b1_k_kv().items == b1_one(),
        b1_k_kv().inputs == seq![b1_port(b1_v_x(0, 2)), b1_port(b1_v_w_attn(0, 4))],
        b1_k_kv().body == seq![
            b1_body(b1_op_matvec(), seq![Operand::Input(0), Operand::Input(1)], 2),
        ],
        b1_k_kv().outputs == seq![out(b1_v_kv_write(0, 2), Operand::Body(0))],
{
    reveal(b1_k_kv);
}

pub proof fn lemma_b1_k_q()
    ensures
        b1_k_q().events == seq![
            b1_event(4, 1, seq![b1_v_x(1, 2), b1_v_table(1, 2)], seq![b1_v_q(1, 2)], Seq::empty()),
        ],
        b1_k_q().items == b1_one(),
        b1_k_q().inputs == seq![b1_port(b1_v_x(1, 2)), b1_port(b1_v_table(1, 2))],
        b1_k_q().body == seq![b1_body(b1_op_mul(), seq![Operand::Input(0), Operand::Input(1)], 2)],
        b1_k_q().outputs == seq![out(b1_v_q(1, 2), Operand::Body(0))],
{
    reveal(b1_k_q);
}

pub proof fn lemma_b1_k_allreduce()
    ensures
        b1_k_allreduce().events.len() == 1,
        b1_k_allreduce().events[0].launches == seq![b1_launch(11, 0), b1_launch(11, 1)],
        b1_k_allreduce().events[0].preds == Seq::<EventId>::empty(),
        b1_k_allreduce().events[0].reads == seq![b1_v_ar(0, 2), b1_v_ar(1, 2)],
        b1_k_allreduce().events[0].writes == seq![b1_v_ar(0, 2), b1_v_ar(1, 2)],
        b1_k_allreduce().events[0].int_pre == Seq::<MemAssert>::empty(),
        b1_k_allreduce().events[0].int_post == Seq::<MemAssert>::empty(),
        b1_k_allreduce().items == b1_one(),
        b1_k_allreduce().inputs == seq![b1_port(b1_v_ar(0, 2)), b1_port(b1_v_ar(1, 2))],
        b1_k_allreduce().body == seq![
            b1_body(b1_op_add(), seq![Operand::Input(0), Operand::Input(1)], 2),
        ],
        b1_k_allreduce().outputs == seq![
            out(b1_v_ar(0, 2), Operand::Body(0)),
            out(b1_v_ar(1, 2), Operand::Body(0)),
        ],
{
    reveal(b1_k_allreduce);
}

pub proof fn lemma_b1_k_pt()
    ensures
        b1_k_pt().events.len() == 1,
        b1_k_pt().events[0].launches == seq![b1_launch(14, 0)],
        b1_k_pt().events[0].preds == Seq::<EventId>::empty(),
        b1_k_pt().events[0].reads == seq![b1_v_prefix()],
        b1_k_pt().events[0].writes == seq![b1_v_pt(0)],
        b1_k_pt().events[0].int_pre == seq![b1_prefix_zero()],
        b1_k_pt().events[0].int_post == seq![
            b1_pt_in_range(0),
            b1_pt_prefix_zero(0),
            b1_pt_tail_nonzero(0),
        ],
        b1_k_pt().items == b1_one(),
        b1_k_pt().inputs == Seq::<Port>::empty(),
        b1_k_pt().body == Seq::<BodyNode>::empty(),
        b1_k_pt().outputs == Seq::<Output>::empty(),
{
    reveal(b1_k_pt);
}

} // verus!
