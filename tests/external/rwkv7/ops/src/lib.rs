//! The operators of RWKV-7 that Coral does not have, as a third party's plugin: what each computes
//! over the real numbers, and nothing on how near a kernel comes to it. [`shaped`] proves what
//! Coral asks of an operator once for all of them; [`meanings`] says what each one computes.
//!
//! | id | words | inputs |
//! |---|---|---|
//! | `external.rwkv7/group-norm` | groups, each, epsilon as numerator and denominator | a row; scale; offset |
//! | `external.rwkv7/token-mix` | width | what is mixed in, or none; the row; the share of each number |
//! | `external.rwkv7/low-rank` | in, rank, out, inner, outer | a row; `in` rows of `rank`; `rank` rows of `out`; an offset, unless `outer` is 0 |
//! | `external.rwkv7/state-step` | heads, size | the state or none; decay; key; value; rate; the key's two scales |
//! | `external.rwkv7/state-read` | heads, size | the state after the token; receptance |
//! | `external.rwkv7/time-out` | heads, size | what was read; receptance; key; rate; value; gate; the key's scale; the scale of the token's own part |
//! | `external.rwkv7/square-relu` | length | a row |
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod meanings;
pub mod shaped;
