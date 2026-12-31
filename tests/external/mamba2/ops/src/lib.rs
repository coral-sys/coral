//! The operators of Mamba-2 that Coral does not have, as a third party's plugin: what each computes
//! over the real numbers, and nothing on how near a kernel comes to it. What Coral asks of an
//! operator is proved once, by the outside RWKV-7's `rwkv7_ops::shaped`; [`meanings`] says what
//! each one computes.
//!
//! | id | words | inputs |
//! |---|---|---|
//! | `external.mamba2/conv` | channels, taps | the last `taps` rows of inputs or none, oldest first; the row; the weight, `channels` rows of `taps + 1`; the bias |
//! | `external.mamba2/state-step` | heads, size, states | the state or none; the row; what it writes to each state; each head's step; the step's bias; the logarithm of the rate |
//! | `external.mamba2/state-read` | heads, size, states | the state after the token; the row; what it reads of each state; each head's direct part |
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod meanings;
