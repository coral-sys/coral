//! `contracts_table_copy_head`: the kernel contracts of the two-GPU deployment for unit kinds 0
//! (the table), 5 and 8 (the two cross-rank copies), 9 and 10 (the two `mlp` parts), 12 (logits),
//! 13 (next), 15 (the copy of the token to the host) and 16 (the host's read of it). `contracts`
//! holds the shared builders and kinds 1-4, 11 and 14; `chains` holds 6 and 7. Each contract has
//! one item and one event; its views come from `layout` (element counts from `model::b1_width_of`).
//! Every literal is opaque, read through its field lemma.
//!
//! A copy has an empty body and stores its input exactly (`out(view, Input(0))`, `copies_exact`);
//! it runs on the rank it writes (a peer read of the other rank's buffer). The table is built by a
//! kernel on rank 1 (where `q` reads it) at startup: an event with no input, body `[table]`,
//! accepted at the policy's tolerance.
use crate::contracts::*;
use crate::layout::*;
use crate::model::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Contracts
/// The table, built on rank 1 (contract 0).
#[verifier::opaque]
pub open spec fn b1_k_table() -> KernelContract {
    let t = b1_v_table(1, 2);
    KernelContract {
        events: seq![b1_event(0, 1, Seq::empty(), seq![t], Seq::empty())],
        items: b1_one(),
        inputs: Seq::empty(),
        body: seq![b1_body(b1_op_table(), Seq::empty(), 2)],
        outputs: seq![out(t, Operand::Body(0))],
    }
}

/// An exact copy of the 2-element vector `src` into `dst` (contract `n`, run on rank `r`, reading
/// the other rank as its peer).
#[verifier::opaque]
pub open spec fn b1_copy(n: nat, r: nat, src: View, dst: View) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![b1_copy_launch(n, r)],
                preds: Seq::empty(),
                reads: seq![src],
                writes: seq![dst],
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: b1_one(),
        inputs: seq![b1_port(src)],
        body: Seq::empty(),
        outputs: seq![out(dst, Operand::Input(0))],
    }
}

/// `q` from rank 1 to rank 0 (contract 5), where the attention chain reads it.
#[verifier::opaque]
pub open spec fn b1_k_copy_q() -> KernelContract {
    b1_copy(5, 0, b1_v_q(1, 2), b1_v_q(0, 2))
}

/// `act` from rank 0 to rank 1 (contract 8), where `mlp`'s part 1 reads it.
#[verifier::opaque]
pub open spec fn b1_k_copy_act() -> KernelContract {
    b1_copy(8, 1, b1_v_act(0, 2), b1_v_act(1, 2))
}

/// `mlp`'s part `k` on rank `k` (contract `9 + k`): the matvec over reduction index `k`, from the
/// whole `act` and `w_mlp`, into rank `k`'s AllReduce buffer.
#[verifier::opaque]
pub open spec fn b1_k_mlp_part(k: nat) -> KernelContract {
    let (act, w, ar) = (b1_v_act(k, 2), b1_v_w_mlp(k, 4), b1_v_ar(k, 2));
    KernelContract {
        events: seq![b1_event(9 + k, k, seq![act, w], seq![ar], Seq::empty())],
        items: b1_one(),
        inputs: seq![b1_port(act), b1_port(w)],
        body: seq![b1_body(b1_op_mlp_part(k), seq![Operand::Input(0), Operand::Input(1)], 2)],
        outputs: seq![out(ar, Operand::Body(0))],
    }
}

/// `logits = w_head . mlp` on rank 0 (contract 12), reading the AllReduce's result in place.
#[verifier::opaque]
pub open spec fn b1_k_logits() -> KernelContract {
    let (ar, w, log) = (b1_v_ar(0, 2), b1_v_w_head(0, 4), b1_v_log(0, 2));
    KernelContract {
        events: seq![b1_event(12, 0, seq![ar, w], seq![log], Seq::empty())],
        items: b1_one(),
        inputs: seq![b1_port(ar), b1_port(w)],
        body: seq![b1_body(b1_op_matvec(), seq![Operand::Input(0), Operand::Input(1)], 2)],
        outputs: seq![out(log, Operand::Body(0))],
    }
}

/// `next = argmax(logits)` on rank 0 (contract 13): one element, exact (discrete).
#[verifier::opaque]
pub open spec fn b1_k_next() -> KernelContract {
    let (log, nx) = (b1_v_log(0, 2), b1_v_next(0, 1));
    KernelContract {
        events: seq![b1_event(13, 0, seq![log], seq![nx], Seq::empty())],
        items: b1_one(),
        inputs: seq![b1_port(log)],
        body: seq![b1_body(b1_op_argmax(), seq![Operand::Input(0)], 1)],
        outputs: seq![out(nx, Operand::Body(0))],
    }
}

// ---------------------------------------------------------------- Field lemmas
pub proof fn lemma_b1_k_table()
    ensures
        b1_k_table().events == seq![
            b1_event(0, 1, Seq::empty(), seq![b1_v_table(1, 2)], Seq::empty()),
        ],
        b1_k_table().items == b1_one(),
        b1_k_table().inputs == Seq::<Port>::empty(),
        b1_k_table().body == seq![b1_body(b1_op_table(), Seq::empty(), 2)],
        b1_k_table().outputs == seq![out(b1_v_table(1, 2), Operand::Body(0))],
{
    reveal(b1_k_table);
}

pub proof fn lemma_b1_k_copy_q()
    ensures
        b1_k_copy_q() == b1_copy(5, 0, b1_v_q(1, 2), b1_v_q(0, 2)),
{
    reveal(b1_k_copy_q);
}

pub proof fn lemma_b1_k_copy_act()
    ensures
        b1_k_copy_act() == b1_copy(8, 1, b1_v_act(0, 2), b1_v_act(1, 2)),
{
    reveal(b1_k_copy_act);
}

pub proof fn lemma_b1_k_mlp_part(k: nat)
    ensures
        b1_k_mlp_part(k).events == seq![
            b1_event(
                9 + k,
                k,
                seq![b1_v_act(k, 2), b1_v_w_mlp(k, 4)],
                seq![b1_v_ar(k, 2)],
                Seq::empty(),
            ),
        ],
        b1_k_mlp_part(k).items == b1_one(),
        b1_k_mlp_part(k).inputs == seq![b1_port(b1_v_act(k, 2)), b1_port(b1_v_w_mlp(k, 4))],
        b1_k_mlp_part(k).body == seq![
            b1_body(b1_op_mlp_part(k), seq![Operand::Input(0), Operand::Input(1)], 2),
        ],
        b1_k_mlp_part(k).outputs == seq![out(b1_v_ar(k, 2), Operand::Body(0))],
{
    reveal(b1_k_mlp_part);
}

pub proof fn lemma_b1_k_logits()
    ensures
        b1_k_logits().events == seq![
            b1_event(
                12,
                0,
                seq![b1_v_ar(0, 2), b1_v_w_head(0, 4)],
                seq![b1_v_log(0, 2)],
                Seq::empty(),
            ),
        ],
        b1_k_logits().items == b1_one(),
        b1_k_logits().inputs == seq![b1_port(b1_v_ar(0, 2)), b1_port(b1_v_w_head(0, 4))],
        b1_k_logits().body == seq![
            b1_body(b1_op_matvec(), seq![Operand::Input(0), Operand::Input(1)], 2),
        ],
        b1_k_logits().outputs == seq![out(b1_v_log(0, 2), Operand::Body(0))],
{
    reveal(b1_k_logits);
}

pub proof fn lemma_b1_k_next()
    ensures
        b1_k_next().events == seq![
            b1_event(13, 0, seq![b1_v_log(0, 2)], seq![b1_v_next(0, 1)], Seq::empty()),
        ],
        b1_k_next().items == b1_one(),
        b1_k_next().inputs == seq![b1_port(b1_v_log(0, 2))],
        b1_k_next().body == seq![b1_body(b1_op_argmax(), seq![Operand::Input(0)], 1)],
        b1_k_next().outputs == seq![out(b1_v_next(0, 1), Operand::Body(0))],
{
    reveal(b1_k_next);
}

/// The host readback (contract 15): GPU 0 copies the emitted token into host memory, the host being
/// its peer. The emission names this event (`emission_read`); a launch with a peer has no body
/// (`peers_copy_only`).
#[verifier::opaque]
pub open spec fn b1_k_readback() -> KernelContract {
    let (src, dst) = (b1_v_next(0, 1), b1_v_next_host());
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![b1_readback_launch()],
                preds: Seq::empty(),
                reads: seq![src],
                writes: seq![dst],
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: b1_one(),
        inputs: seq![b1_port(src)],
        body: Seq::empty(),
        outputs: seq![out(dst, Operand::Input(0))],
    }
}

/// The readback's launch: kernel 15 on GPU 0, with the host as its peer.
#[verifier::opaque]
pub open spec fn b1_readback_launch() -> Launch {
    Launch {
        kernel: KernelId(15),
        rank: RankId(0),
        device: DeviceId(0),
        digest: seq![15u8],
        grid: seq![b1_one()],
        block: seq![b1_one()],
        peer: Some(b1_host_dev()),
        slots: b1_ptrs(15, 0),
        comm: None,
    }
}

pub proof fn lemma_b1_k_readback()
    ensures
        b1_k_readback().events.len() == 1,
        b1_k_readback().events[0].launches == seq![b1_readback_launch()],
        b1_k_readback().events[0].preds == Seq::<EventId>::empty(),
        b1_k_readback().events[0].reads == seq![b1_v_next(0, 1)],
        b1_k_readback().events[0].writes == seq![b1_v_next_host()],
        b1_k_readback().events[0].int_pre == Seq::<MemAssert>::empty(),
        b1_k_readback().events[0].int_post == Seq::<MemAssert>::empty(),
        b1_k_readback().items == b1_one(),
        b1_k_readback().inputs == seq![b1_port(b1_v_next(0, 1))],
        b1_k_readback().body == Seq::<BodyNode>::empty(),
        b1_k_readback().outputs == seq![out(b1_v_next_host(), Operand::Input(0))],
{
    reveal(b1_k_readback);
}

/// The host's read of the emitted token (contract 16): the reading host thread loads the one
/// element that the readback copied and stores nothing. The emission names this event
/// (`emission_read`).
#[verifier::opaque]
pub open spec fn b1_k_host_read() -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![b1_host_read_launch()],
                preds: Seq::empty(),
                reads: seq![b1_v_next_host()],
                writes: Seq::empty(),
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: b1_one(),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// The host read's launch: on the reading host thread, with no peer.
#[verifier::opaque]
pub open spec fn b1_host_read_launch() -> Launch {
    Launch {
        kernel: KernelId(16),
        rank: RankId(0),
        device: b1_host_dev(),
        digest: seq![16u8],
        grid: seq![b1_one()],
        block: seq![b1_one()],
        peer: None,
        slots: Seq::empty(),
        comm: None,
    }
}

pub proof fn lemma_b1_k_host_read()
    ensures
        b1_k_host_read().events.len() == 1,
        b1_k_host_read().events[0].launches == seq![b1_host_read_launch()],
        b1_k_host_read().events[0].preds == Seq::<EventId>::empty(),
        b1_k_host_read().events[0].reads == seq![b1_v_next_host()],
        b1_k_host_read().events[0].writes == Seq::<View>::empty(),
        b1_k_host_read().events[0].int_pre == Seq::<MemAssert>::empty(),
        b1_k_host_read().events[0].int_post == Seq::<MemAssert>::empty(),
        b1_k_host_read().items == b1_one(),
        b1_k_host_read().inputs == Seq::<Port>::empty(),
        b1_k_host_read().body == Seq::<BodyNode>::empty(),
        b1_k_host_read().outputs == Seq::<Output>::empty(),
{
    reveal(b1_k_host_read);
}

} // verus!
