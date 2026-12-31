//! **The run as the core reads it**: the records with their arguments, the trace, and what each
//! vendor call received, over the events and the memory of `run`. What the records compute and what
//! the client gives is the token example's; the calls are the builder's kernels'.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::*, super::plan_numbers::*, super::run::*, super::size::*,
    coral_spec::execution::kernel_contract::*, coral_spec::model::graph::*,
    coral_spec::execution::memory::*, coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
pub use super::records::*;
#[cfg(verus_keep_ghost)]
pub use crate::world::{
    back_key, body_of, chain_key, load_key, logits_of, node, peer_of, row_key, run_ingress,
    run_names, run_weights, token_of, unit_shape, value_at,
};
use vstd::prelude::*;

verus! {

/// How many buffers record `k`'s plan has.
pub open spec fn n_buffers(k: nat) -> nat {
    if k == 0 {
        3
    } else {
        7
    }
}

/// The slot that record `k` puts buffer `b` at.
pub open spec fn slot_at(k: nat, b: nat) -> nat {
    if b == TABLE {
        16
    } else if b == SLOT {
        if k == 0 {
            32
        } else {
            33
        }
    } else if b == source_buffer(k) {
        name_slot(k)
    } else if b == BLOCK {
        17
    } else if b == LOGITS {
        19
    } else if b == PICKED {
        18
    } else {
        outbox_of(k)
    }
}

/// Record `k`'s integers: pages, rows, requests, outputs, slots. The load has the one slot and
/// nothing else.
pub open spec fn run_ints(k: nat) -> IMap<ParamId, int> {
    IMap::new(
        |p: ParamId| p.0 < 5,
        |p: ParamId|
            if p.0 == 4 || k > 0 && p.0 > 0 {
                1int
            } else {
                0int
            },
    )
}

/// Record `k`'s arguments. Opaque: `lemma_run_args`.
#[verifier::opaque]
pub open spec fn run_args(k: nat) -> Args {
    Args {
        ints: run_ints(k),
        base: IMap::new(|b: BufferId| b.0 < n_buffers(k), |b: BufferId| slot_addr(slot_at(k, b.0))),
    }
}

/// Record `k`'s integers, and where its buffers are.
pub proof fn lemma_run_args(k: nat)
    ensures
        run_args(k).ints == run_ints(k),
        forall|b: BufferId| #[trigger] run_args(k).base.contains_key(b) <==> b.0 < n_buffers(k),
        forall|b: BufferId|
            b.0 < n_buffers(k) ==> #[trigger] run_args(k).base[b] == slot_addr(slot_at(k, b.0)),
{
    reveal(run_args);
}

// ---------------------------------------------------------------- What an event names
/// Event `j` names buffer `b` of its plan.
pub open spec fn names_buffer(j: nat, b: nat) -> bool {
    if unit_of(j) == 0 {
        b == SLOT || b == source_buffer(record_of(j))
    } else if unit_of(j) == 1 {
        b == SLOT || b == written_buffer(j)
    } else if unit_of(j) == 2 {
        b == TABLE || b == BLOCK || b == LOGITS
    } else if unit_of(j) == 3 {
        b == LOGITS || b == BLOCK || b == PICKED
    } else if unit_of(j) == 4 {
        b == PICKED || b == OUTBOX
    } else {
        b == OUTBOX
    }
}

/// The buffer that event `j` writes, if it writes one.
pub open spec fn written_buffer(j: nat) -> nat {
    if unit_of(j) == 0 {
        SLOT as nat
    } else if j == 1 {
        TABLE as nat
    } else if unit_of(j) == 1 {
        BLOCK as nat
    } else if unit_of(j) == 2 {
        LOGITS as nat
    } else if unit_of(j) == 3 {
        PICKED as nat
    } else {
        OUTBOX as nat
    }
}

/// The buffer from which the host fills record `k`'s slot.
pub open spec fn source_buffer(k: nat) -> nat {
    if k == 0 {
        TABLE_SOURCE as nat
    } else {
        SOURCE as nat
    }
}

/// The staging slot's buffer, which a fill writes and an upload reads.
pub open spec fn staging_buffer() -> nat {
    SLOT as nat
}

// ---------------------------------------------------------------- What the calls received
/// The slot that unit 0, 1 or 4 copies from.
pub open spec fn copies_from(j: nat) -> nat {
    if unit_of(j) == 0 {
        name_slot(record_of(j))
    } else if unit_of(j) == 1 {
        slot_at(record_of(j), SLOT as nat)
    } else {
        18
    }
}

/// A pointer to byte `at` of slot `k`.
pub open spec fn at_byte(k: nat, at: int) -> SlotWord {
    SlotWord::Ptr(Some(addr_plus(slot_addr(k), at)))
}

/// The number `n`, in 8 bytes.
pub open spec fn number_word(n: int) -> SlotWord {
    SlotWord::Scalar(Some(n), 8)
}

/// **What the call of event `j` received**: a copy its two ends and the length, a kernel a pointer
/// a value and its op's numbers, the host's read nothing.
pub open spec fn sent_of(j: nat) -> Sent {
    let u = unit_of(j);
    if u == 2 {
        Sent {
            code: look_code(),
            words: seq![
                at_byte(17, TOKEN_AT as int),
                at_slot(16),
                at_slot(19),
                number_word(2),
                number_word(2),
                number_word(4),
            ],
            grid: unit_shape(),
            block: unit_shape(),
            comm: None,
        }
    } else if u == 3 {
        Sent {
            code: pick_code(),
            words: seq![
                at_slot(19),
                at_byte(17, SETTINGS_AT as int),
                at_byte(17, POSITION_AT as int),
                at_slot(18),
                number_word(2),
            ],
            grid: unit_shape(),
            block: unit_shape(),
            comm: None,
        }
    } else if u == 5 {
        Sent {
            code: code(0xc2),
            words: Seq::empty(),
            grid: Seq::empty(),
            block: Seq::empty(),
            comm: None,
        }
    } else {
        let to = writes_slot(j)->0;
        Sent {
            code: if u == 0 {
                code(0xc1)
            } else {
                code(0xc0)
            },
            words: seq![
                at_slot(copies_from(j)),
                at_slot(to),
                SlotWord::Scalar(Some(slot_size(to) as int), 8),
            ],
            grid: Seq::empty(),
            block: Seq::empty(),
            comm: None,
        }
    }
}

/// The outputs that the session wrote down.
pub open spec fn run_emitted() -> Seq<Emission> {
    seq![run_emission(1), run_emission(2)]
}

} // verus!
