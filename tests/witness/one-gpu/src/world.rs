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
    crate::deploy::{code, look_code, pick_code},
    crate::plan_numbers::{SOURCE, TABLE_SOURCE},
    crate::run::*,
};
#[cfg(verus_keep_ghost)]
pub use super::records::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The names of the graph
/// Node `n` of the reference graph, which no rewrite changed.
pub open spec fn node(n: nat) -> GraphNodeId {
    GraphNodeId { base: n, sub: 0 }
}

/// The value of node `n` at step `s`.
pub open spec fn value_at(s: nat, n: nat) -> ValueId {
    ValueId { step: StepId(s), node: node(n) }
}

// ---------------------------------------------------------------- Arguments and names
/// How many buffers record `k`'s plan has.
pub open spec fn n_buffers(k: nat) -> nat {
    if k == 0 {
        3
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
        if k == 0 {
            32
        } else {
            33
        }
    } else if b == 2 {
        name_slot(k)
    } else if b == 3 {
        17
    } else if b == 4 {
        18
    } else if b == 5 {
        outbox_of(k)
    } else {
        19
    }
}

/// Record `k`'s arguments: a token record has one row. Opaque: `lemma_run_args`.
#[verifier::opaque]
pub open spec fn run_args(k: nat) -> Args {
    Args {
        ints: if k == 0 {
            IMap::empty()
        } else {
            IMap::empty().insert(ParamId(0), 1int)
        },
        base: IMap::new(|b: BufferId| b.0 < n_buffers(k), |b: BufferId| slot_addr(slot_at(k, b.0))),
    }
}

/// Record `k`'s row count, and where its buffers are.
pub proof fn lemma_run_args(k: nat)
    ensures
        run_args(k).ints == (if k == 0 {
            IMap::empty()
        } else {
            IMap::empty().insert(ParamId(0), 1int)
        }),
        forall|b: BufferId| #[trigger] run_args(k).base.contains_key(b) <==> b.0 < n_buffers(k),
        forall|b: BufferId|
            b.0 < n_buffers(k) ==> #[trigger] run_args(k).base[b] == slot_addr(slot_at(k, b.0)),
{
    reveal(run_args);
}

/// The key of the load step.
pub open spec fn load_key() -> ItemKey {
    ItemKey { group: -1, index: 0 }
}

/// The key of a record's token row 0.
pub open spec fn row_key() -> ItemKey {
    ItemKey { group: -2, index: 0 }
}

/// The key of step `i` of the chain of batched request 0.
pub open spec fn chain_key(i: int) -> ItemKey {
    ItemKey { group: 0, index: i }
}

/// The step before the record's one row.
pub open spec fn back_key() -> ItemKey {
    ItemKey { group: -3, index: 0 }
}

/// Record `k`'s names: the load; the step of its one row; the step before it, which record 1 has
/// not; and the row's chain, which is steps 1 to `k`.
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
        ).insert(chain_key(1), StepId(2))
    }
}

// ---------------------------------------------------------------- What an event names
/// The host row that the call of event `j` copies from or to. `None`: it is no copy between a host
/// and the GPU.
pub open spec fn peer_of(j: nat) -> Option<DeviceId> {
    if unit_of(j) == 1 {
        Some(DeviceId(0))
    } else if unit_of(j) == 4 {
        Some(DeviceId(2))
    } else {
        None
    }
}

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
        b == 0 || b == 3 || b == 6
    } else if unit_of(j) == 3 {
        b == 6 || b == 3 || b == 4
    } else if unit_of(j) == 4 {
        b == 4 || b == 5
    } else {
        b == 5
    }
}

/// The buffer that event `j` writes, if it writes one.
pub open spec fn written_buffer(j: nat) -> nat {
    if unit_of(j) == 0 {
        1
    } else if j == 1 {
        0
    } else if unit_of(j) == 1 {
        3
    } else if unit_of(j) == 2 {
        6
    } else if unit_of(j) == 3 {
        4
    } else {
        5
    }
}

/// The staging slot's buffer, which a fill writes and an upload reads.
pub open spec fn staging_buffer() -> nat {
    1
}

/// The buffer from which the host fills record `k`'s slot.
pub open spec fn source_buffer(k: nat) -> nat {
    if k == 0 {
        TABLE_SOURCE as nat
    } else {
        SOURCE as nat
    }
}

// ---------------------------------------------------------------- What the calls received
/// One dimension of the kernel's grid and block, three times.
pub open spec fn unit_shape() -> Seq<int> {
    seq![1int, 1int, 1int]
}

/// The slot that unit 0, 1 or 4 copies from: where record `k` has buffer 2, 1 or 4.
pub open spec fn copies_from(j: nat) -> nat {
    if unit_of(j) == 0 {
        name_slot(record_of(j))
    } else if unit_of(j) == 1 {
        slot_at(record_of(j), 1)
    } else {
        18
    }
}

/// **What the call of event `j` received**: a copy its two ends and the length, a kernel its three
/// buffers, the host's read nothing.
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

// ---------------------------------------------------------------- Units, records, trace
/// The row of the table that record `k` picks from, and the token: `[1, 0]` and 0, then `[0, 1]`
/// and 1.
pub open spec fn logits_of(k: nat) -> Tensor {
    if k == 1 {
        seq![1real, 0real]
    } else {
        seq![0real, 1real]
    }
}

/// The token that record `k` gives.
pub open spec fn token_of(k: nat) -> Tensor {
    if k == 1 {
        seq![0real]
    } else {
        seq![1real]
    }
}

/// What unit `u` of record `k` computed: the lookup the logits, the sampler the token. No other
/// unit computes.
pub open spec fn body_of(k: nat, u: nat) -> IMap<(int, int), Tensor> {
    IMap::new(
        |q: (int, int)| (u == 2 || u == 3) && q.0 == 0 && q.1 == 0,
        |q: (int, int)|
            if u == 2 {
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
/// The client's and the engine's values: at steps 1 and 2 a token (node 0), its position (node 1)
/// and seven settings of 0 (node 2).
pub open spec fn run_ingress() -> IMap<ValueId, Tensor> {
    IMap::new(
        |id: ValueId|
            (id.step == StepId(1) || id.step == StepId(2)) && id.node.sub == 0 && id.node.base < 3,
        |id: ValueId|
            if id.node.base == 0 {
                if id.step == StepId(1) {
                    seq![1real]
                } else {
                    seq![0real]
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

/// The table: token 0's row is `[0, 1]`, token 1's is `[1, 0]`.
pub open spec fn run_weights() -> IMap<GraphNodeId, Tensor> {
    IMap::empty().insert(node(3), seq![0real, 1real, 1real, 0real])
}

// ---------------------------------------------------------------- The records replay the trace
} // verus!
