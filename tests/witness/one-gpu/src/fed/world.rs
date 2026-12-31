//! **The run as the core reads it**: the records with their arguments and names, the trace, and
//! what each vendor call received, over the events and the memory of `run`. What the calls received
//! is written out, and not read off the plans: that it is what the plans ask for is a lemma's to
//! say.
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
    back_key, chain_key, load_key, node, peer_of, row_key, run_weights, source_buffer,
    staging_buffer, unit_shape, value_at, written_buffer,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Arguments and names
/// How many buffers record `k`'s plan has. The load's plan has 3 and 4 too, which it neither reads
/// nor writes.
pub open spec fn n_buffers(k: nat) -> nat {
    if k == 0 {
        5
    } else {
        7
    }
}

/// The slot that record `k` puts buffer `b` at: the table (0), the staging slot (1), the source or
/// inbox (2), the client's block (3), the token (4), the outbox (5) and the logits (6).
pub open spec fn slot_at(k: nat, b: nat) -> nat {
    if b == 0 {
        16
    } else if b == 1 {
        staging_of(k)
    } else if b == 2 {
        name_slot(k)
    } else if b == 3 {
        18
    } else if b == 4 {
        17
    } else if b == 5 {
        outbox_of(k)
    } else {
        19
    }
}

/// Record `k`'s integers: a token record has one row, and record 2 finds the one output that record
/// 1 left.
pub open spec fn run_ints(k: nat) -> IMap<ParamId, int> {
    if k == 0 {
        IMap::empty()
    } else {
        IMap::empty().insert(ParamId(0), 1int).insert(ParamId(1), k - 1)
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

/// The key of the kept output 0.
pub open spec fn kept_key() -> ItemKey {
    ItemKey { group: -4, index: 0 }
}

/// The steps whose outputs the GPU holds when record `k` starts: record 2 finds step 1's.
pub open spec fn kept_before(k: nat) -> Seq<StepId> {
    if k == 2 {
        seq![StepId(1)]
    } else {
        Seq::empty()
    }
}

/// Record `k`'s names: the load; the step of its one row; the step before it, which record 1 has
/// not; the row's chain, which is steps 1 to `k`; and in record 2 the step whose output record 1
/// left on the GPU.
pub open spec fn run_names(k: nat) -> Names {
    let load = IMap::empty().insert(load_key(), StepId(0));
    if k == 0 {
        load
    } else if k == 1 {
        load.insert(row_key(), StepId(1)).insert(chain_key(0), StepId(1))
    } else {
        load.insert(row_key(), StepId(2)).insert(back_key(), StepId(1)).insert(
            chain_key(0),
            StepId(1),
        ).insert(chain_key(1), StepId(2)).insert(kept_key(), StepId(1))
    }
}

// ---------------------------------------------------------------- What an event names
/// Event `j` names buffer `b` of its plan.
pub open spec fn names_buffer(j: nat, b: nat) -> bool {
    if unit_of(j) == 0 {
        b == 1 || b == 2
    } else if unit_of(j) == 1 {
        b == 1 || b == (if j == 1 {
            0nat
        } else {
            3nat
        })
    } else if unit_of(j) == 2 {
        b == 0 || b == 3 || b == 6 || b == 4
    } else if unit_of(j) == 3 {
        b == 6 || b == 3 || b == 4
    } else if unit_of(j) == 4 {
        b == 4 || b == 5
    } else {
        b == 5
    }
}

// ---------------------------------------------------------------- What the calls received
/// The slot that unit 0, 1 or 4 copies from: where record `k` has buffer 2, 1 or 4.
pub open spec fn copies_from(j: nat) -> nat {
    if unit_of(j) == 0 {
        name_slot(record_of(j))
    } else if unit_of(j) == 1 {
        slot_at(record_of(j), 1)
    } else {
        17
    }
}

/// **What the call of event `j` received**: a copy its two ends and the length, a kernel its
/// buffers, the host's read nothing.
pub open spec fn sent_of(j: nat) -> Sent {
    let u = unit_of(j);
    if u == 2 {
        Sent {
            code: look_code(),
            words: seq![at_slot(16), at_slot(18), at_slot(19), at_slot(17)],
            grid: unit_shape(),
            block: unit_shape(),
            comm: None,
        }
    } else if u == 3 {
        Sent {
            code: pick_code(),
            words: seq![at_slot(19), at_slot(18), at_slot(17)],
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

// ---------------------------------------------------------------- Units, records, trace
/// The token that record `k` computes on: 0, the prompt's token, then 1, the output of record 1.
pub open spec fn word_of(k: nat) -> Tensor {
    if k == 1 {
        seq![0real]
    } else {
        seq![1real]
    }
}

/// The row of the table that record `k` picks from: that word's, `[0, 1]`, then `[1, 0]`.
pub open spec fn logits_of(k: nat) -> Tensor {
    if k == 1 {
        seq![0real, 1real]
    } else {
        seq![1real, 0real]
    }
}

/// The token that record `k` gives: 1, then 0.
pub open spec fn token_of(k: nat) -> Tensor {
    if k == 1 {
        seq![1real]
    } else {
        seq![0real]
    }
}

/// What unit `u` of record `k` computed: the lookup the token and then the logits, the sampler the
/// token. No other unit computes.
pub open spec fn body_of(k: nat, u: nat) -> IMap<(int, int), Tensor> {
    IMap::new(
        |q: (int, int)| q.0 == 0 && (q.1 == 0 && (u == 2 || u == 3) || q.1 == 1 && u == 2),
        |q: (int, int)|
            if u == 2 && q.1 == 0 {
                word_of(k)
            } else if u == 2 {
                logits_of(k)
            } else {
                token_of(k)
            },
    )
}

/// The outputs that the session wrote down.
pub open spec fn run_emitted() -> Seq<Emission> {
    seq![run_emission(1), run_emission(2)]
}

// ---------------------------------------------------------------- The values
/// The number that the leaf of a step has when the step takes its word on the GPU: the filler
/// `0x7fff_ffff`.
pub open spec fn filler() -> int {
    0x7fff_ffff
}

/// The client's and the engine's values: at steps 1 and 2 a token (node 0), its position (node 1)
/// and seven settings of 0 (node 2). Step 2's token is the filler.
pub open spec fn run_ingress() -> IMap<ValueId, Tensor> {
    IMap::new(
        |id: ValueId|
            (id.step == StepId(1) || id.step == StepId(2)) && id.node.sub == 0 && id.node.base < 3,
        |id: ValueId|
            if id.node.base == 0 {
                if id.step == StepId(1) {
                    seq![0real]
                } else {
                    seq![filler() as real]
                }
            } else if id.node.base == 1 {
                if id.step == StepId(1) {
                    seq![0real]
                } else {
                    seq![1real]
                }
            } else {
                Seq::new(7, |e: int| 0real)
            },
    )
}

} // verus!
