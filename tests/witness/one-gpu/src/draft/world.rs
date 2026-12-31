//! **The run with a rejected draft token as the core reads it**: the records with their arguments,
//! the trace, what each vendor call received, and the values, over the events, the steps and the
//! memory of `run`. A value belongs to a step; `step_record` and `step_row` say where the step ran.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::model::graph::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    super::deploy::{code, look_code, pick_code},
    super::run::*,
};
#[cfg(verus_keep_ghost)]
pub use super::records::*;
#[cfg(verus_keep_ghost)]
pub use crate::world::{
    copies_from, load_key, n_buffers, names_buffer, node, peer_of, run_weights, slot_at,
    source_buffer, staging_buffer, unit_shape, value_at, written_buffer,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Arguments and names
/// Record `k`'s integers: a token record's number of steps.
pub open spec fn run_ints(k: nat) -> IMap<ParamId, int> {
    if k == 0 {
        IMap::empty()
    } else {
        IMap::empty().insert(ParamId(0), n_rows(k) as int)
    }
}

/// Record `k`'s arguments. Opaque: `lemma_run_args`.
#[verifier::opaque]
pub open spec fn run_args(k: nat) -> Args {
    Args {
        ints: run_ints(k),
        base: IMap::new(|b: BufferId| b.0 < n_buffers(k), |b: BufferId| slot_addr(slot_at(k, b.0))),
    }
}

/// Record `k`'s number of steps, and where its buffers are.
pub proof fn lemma_run_args(k: nat)
    ensures
        run_args(k).ints == run_ints(k),
        forall|b: BufferId| #[trigger] run_args(k).base.contains_key(b) <==> b.0 < n_buffers(k),
        forall|b: BufferId|
            b.0 < n_buffers(k) ==> #[trigger] run_args(k).base[b] == slot_addr(slot_at(k, b.0)),
{
    reveal(run_args);
}

/// The key of a record's token row `i`.
pub open spec fn row_key(i: int) -> ItemKey {
    ItemKey { group: -2, index: i }
}

/// The key of place `j` in the chain of batched request `r`.
pub open spec fn chain_at(r: int, j: int) -> ItemKey {
    ItemKey { group: r, index: j }
}

/// The key of the step before token row `i`.
pub open spec fn back_key(i: int) -> ItemKey {
    ItemKey { group: -3, index: i }
}

// ---------------------------------------------------------------- What the calls received
/// **What the call of event `j` received**: a copy its two ends and the length, a kernel its three
/// buffers, the host's read nothing. No call is given the number of steps.
pub open spec fn sent_of(j: nat) -> Sent {
    let u = unit_of(j);
    if u == 2 {
        Sent {
            code: look_code(),
            words: seq![at_slot(16), at_slot(17), at_slot(19)],
            grid: unit_shape(),
            block: unit_shape(),
            comm: None,
        }
    } else if u == 3 {
        Sent {
            code: pick_code(),
            words: seq![at_slot(19), at_slot(17), at_slot(18)],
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

// ---------------------------------------------------------------- What the steps computed
/// The word that step `s` takes in.
pub open spec fn word_of(s: nat) -> Tensor {
    if takes_one(s) {
        seq![1real]
    } else {
        seq![0real]
    }
}

/// Its position: the prompts' is 0, that of the token behind a prompt is 1. The draft token and,
/// where the draft token is rejected, the token in its place have 2.
pub open spec fn position_of(s: nat) -> Tensor {
    if s == 1 || s == 2 {
        seq![0real]
    } else if s == 3 || s == 6 {
        seq![1real]
    } else {
        seq![2real]
    }
}

/// Its settings, seven numbers: all 0 but the fifth, the lower half of the seed. A client that
/// names no seed has its request's number, which is 0 for A and 1 for B.
pub open spec fn settings_of(s: nat) -> Tensor {
    Seq::new(
        7,
        |e: int|
            if e == 4 {
                step_request(s) as real
            } else {
                0real
            },
    )
}

/// The row of the table that step `s` picks from.
pub open spec fn logits_of(s: nat) -> Tensor {
    if takes_one(s) {
        seq![1real, 0real]
    } else {
        seq![0real, 1real]
    }
}

/// The word that step `s` gives: 0 for the word 1, and 1 for the word 0.
pub open spec fn token_of(s: nat) -> Tensor {
    if takes_one(s) {
        seq![0real]
    } else {
        seq![1real]
    }
}

/// What unit `u` of record `k` computed for each of its steps: the lookup the logits, the sampler
/// the token. No other unit computes.
pub open spec fn body_of(k: nat, u: nat) -> IMap<(int, int), Tensor> {
    IMap::new(
        |q: (int, int)| (u == 2 || u == 3) && 0 <= q.0 < n_rows(k) && q.1 == 0,
        |q: (int, int)|
            if u == 2 {
                logits_of(step_at(k, q.0 as nat))
            } else {
                token_of(step_at(k, q.0 as nat))
            },
    )
}

// ---------------------------------------------------------------- The values
/// The client's and the engine's values: at each step but the load's a token (node 0), its position
/// (node 1) and its settings (node 2).
pub open spec fn run_ingress() -> IMap<ValueId, Tensor> {
    IMap::new(
        |id: ValueId| 1 <= id.step.0 < n_steps() && id.node.sub == 0 && id.node.base < 3,
        |id: ValueId|
            if id.node.base == 0 {
                word_of(id.step.0)
            } else if id.node.base == 1 {
                position_of(id.step.0)
            } else {
                settings_of(id.step.0)
            },
    )
}

} // verus!
