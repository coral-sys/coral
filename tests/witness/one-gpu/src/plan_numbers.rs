//! **The numbers by which the plans call their parts**: their plans, buffers, parameter and
//! contracts. The proofs that the examples share take them from here, so that they are one text for
//! a deployment that numbers its parts otherwise.
use vstd::prelude::*;

verus! {

/// The plan that loads the table.
pub const LOAD_PLAN: usize = 0;

/// The plan that runs a record's steps.
pub const TOKEN_PLAN: usize = 1;

/// The token plan's parameter that counts a record's rows.
pub const ROWS_PARAM: u64 = 0;

/// The table's buffer, in both plans.
pub const TABLE: u64 = 0;

/// The staging slot, in both plans.
pub const SLOT: u64 = 1;

/// The host's source of the slot in the load plan: the weight's file.
pub const TABLE_SOURCE: u64 = 2;

/// The host's source of the slot in the token plan: the record's inbox.
pub const SOURCE: u64 = 2;

/// The client's values on the GPU, in the token plan.
pub const BLOCK: u64 = 3;

/// The sampled token on the GPU.
pub const PICKED: u64 = 4;

/// The sampled token at the reading host.
pub const OUTBOX: u64 = 5;

/// The logits on the GPU: the token's row of the table, two words.
pub const LOGITS: u64 = 6;

/// Whether the token plan states its output by the view that wrote it, with the bytes written, or
/// by one that reads.
pub const OUT_WRITTEN: bool = false;

/// How many allocations the token plan has.
pub const HOMES: usize = 7;

/// The allocations of the token plan's table, block, inbox, logits and token, in this order.
pub const HOME_OF: (usize, usize, usize, usize, usize) = (0, 3, 2, 6, 4);

/// The token's first byte in its allocation.
pub const PICKED_AT: u64 = 0;

/// The allocation of buffer `b` of plan `q`: each has one of its own, by its number.
pub open spec fn home_no(q: nat, b: nat) -> nat {
    b
}

/// Buffer `b`'s first byte in its allocation.
pub open spec fn home_at(q: nat, b: nat) -> int {
    0
}

/// The contract of unit `u` of plan `q`: the load plan's two come first.
pub open spec fn unit_contract(q: nat, u: nat) -> nat {
    if q == LOAD_PLAN {
        u
    } else {
        2 + u
    }
}

/// The row count's parameter.
pub open spec fn rows_param() -> coral_spec::execution::memory::ParamId {
    coral_spec::execution::memory::ParamId(ROWS_PARAM as nat)
}

} // verus!
