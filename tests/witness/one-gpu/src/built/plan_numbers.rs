//! **The numbers by which the builder's plans call their parts**: `crate::plan_numbers` for the
//! deployment that the servers' own builder makes.
use vstd::prelude::*;

verus! {

/// The plan that runs a record's steps.
pub const TOKEN_PLAN: usize = 0;

/// The plan that loads the table: the builder puts it last.
pub const LOAD_PLAN: usize = 1;

/// The plans' parameter that counts a record's rows. Beside it stand the pages, the requests, the
/// outputs and the slots.
pub const ROWS_PARAM: u64 = 1;

/// The table's buffer, in both plans.
pub const TABLE: u64 = 0;

/// The client's values on the GPU, in the token plan.
pub const BLOCK: u64 = 1;

/// The staging slot, in both plans.
pub const SLOT: u64 = 2;

/// The host's source of the slot in the load plan: the weight's file.
pub const TABLE_SOURCE: u64 = 1;

/// The host's source of the slot in the token plan: the record's inbox.
pub const SOURCE: u64 = 3;

/// The logits on the GPU.
pub const LOGITS: u64 = 4;

/// The sampled token on the GPU.
pub const PICKED: u64 = 5;

/// The sampled token at the reading host.
pub const OUTBOX: u64 = 6;

/// Whether the token plan states its output by the view that wrote it, with the bytes written, or
/// by one that reads.
pub const OUT_WRITTEN: bool = true;

/// How many allocations the token plan has.
pub const HOMES: usize = 6;

/// The allocations of the token plan's table, block, inbox, logits and token, in this order.
pub const HOME_OF: (usize, usize, usize, usize, usize) = (0, 1, 3, 5, 5);

/// The token's first byte in its allocation, which it shares with the logits.
pub const PICKED_AT: u64 = 256;

/// The allocation of buffer `b` of plan `q`. Those of the token plan that keep something or cross
/// to a host come first, and then what a record alone needs on the GPU.
pub open spec fn home_no(q: nat, b: nat) -> nat {
    if q == TOKEN_PLAN && (b == LOGITS || b == PICKED) {
        5
    } else if q == TOKEN_PLAN && b == OUTBOX {
        4
    } else {
        b
    }
}

/// Buffer `b`'s first byte in its allocation.
pub open spec fn home_at(q: nat, b: nat) -> int {
    if q == TOKEN_PLAN && b == PICKED {
        PICKED_AT as int
    } else {
        0
    }
}

/// The contract of unit `u` of plan `q`. The builder numbers the units that compute first, then
/// those that move a record's inputs, then the load plan's.
pub open spec fn unit_contract(q: nat, u: nat) -> nat {
    if q == LOAD_PLAN {
        6 + u
    } else if u < 2 {
        4 + u
    } else {
        (u - 2) as nat
    }
}

/// The row count's parameter.
pub open spec fn rows_param() -> coral_spec::execution::memory::ParamId {
    coral_spec::execution::memory::ParamId(ROWS_PARAM as nat)
}

} // verus!
