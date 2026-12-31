//! **What an event finds in memory and what it says it leaves there**, where the deployment has
//! none of it: no call decides by a word of memory, and no event states an integer fact after it.
//! The proofs that the examples share read these names. `fed/stated.rs` has the other case.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_plugin::plugin::backend::{copy_sent, staged_mem, DevRange},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::host::holds_at,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    coral_spec::execution::run::past_run::*,
    super::like::*,
    super::plans::*,
    super::run::*,
    super::world::*,
};
use vstd::prelude::*;

verus! {

/// Event `j` decides by words of memory which bytes it reads: none does.
pub open spec fn decides(j: nat) -> bool {
    false
}

/// None decides, so there is nothing to show of what it meets.
pub proof fn lemma_decider_meets(j: nat)
    ensures
        !decides(j),
{
}

/// What event `j` decides by is in memory `m`.
pub open spec fn decides_by(j: nat, m: Mem) -> bool {
    true
}

/// What event `j` says of the bytes it leaves is in memory `m`.
pub open spec fn leaves_there(j: nat, m: Mem) -> bool {
    true
}

/// The run's memory has what each event decides by, and what it says it leaves.
pub proof fn lemma_run_decides(j: nat)
    requires
        j < n_events(),
    ensures
        decides_by(j, run_mem(j)),
        leaves_there(j, run_mem(j + 1)),
{
}

/// On its own past, too, an event finds what it decides by.
pub proof fn lemma_decides_in_past(d: Deployment, r: Run, i: int)
    requires
        runs_on(d) && run_like(r),
        0 <= i < r.trace.ops.len(),
    ensures
        decides_by(i as nat, past_mem(d, r, i)),
{
}

/// What an upload says it leaves is there. `ends`: the staging slot and the slot that it writes.
/// `ms`: the memory before the copy and the one after it.
// verus-lint: allow(bytes): the bytes staged in the slot
pub proof fn lemma_leaves(
    j: nat,
    code: Seq<u8>,
    ends: (DevRange, DevRange),
    bytes: Seq<u8>,
    ms: (Mem, Mem),
)
    requires
        j < n_events() && is_upload_at(j),
        part_sent(j) == seq![copy_sent(code, seq![ends])],
        ends.0.len() == ends.1.len(),
        staged_of(j) == Some(staged_mem(ends.1, bytes)),
        holds_at(ms.0, ends.0@, bytes) && holds_at(ms.1, ends.1@, bytes),
        same_outside(ms.0, ms.1, ends.1.addrs()),
    ensures
        leaves_there(j, ms.1),
{
}

} // verus!
