//! **What the servers of Qwen3.6-35B-A3B on one H100 have in common**, for 16-bit and for FP8
//! weights (plain Rust, no proof): only numbers. The crate names no serving root and no list of
//! kernels, so through it a server of one weight format takes in nothing of the other's.
#![forbid(unsafe_code)]

use coral_kernel_h100::pools::{HEADS_16_2, STATES_113, STATES_241};
use coral_server_startup::{OwnHostCache, WorldConfig};

/// **How many recurrent states a server sets aside**: number 0, which belongs to nobody, one for
/// each of 32 requests, and 80 more. An admitted request holds one until it leaves, whether it runs
/// or still waits; the next request waits until one is free. The 80 keep the states of chats
/// between their turns.
pub const RECURRENT_STATES: u64 = 1 + 32 + 80;

/// The same with speculative decoding, and 128 more. A step over draft tokens writes one state
/// beside those of its requests for each of its rows with a token to verify, up to nine for a
/// request, since any of them may be the last that is accepted. 32 places are set aside for a step,
/// one for each request; the states of chats between their turns share the others with draft
/// tokens, and a draft token that finds no place stays out of the step
/// (`draft_tokens_without_state_slot`).
pub const SPECULATIVE_STATES: u64 = RECURRENT_STATES + 128;

// The kernels are built for stores of exactly these sizes: another number here first needs
// contracts for it.
const _: () =
    assert!(RECURRENT_STATES == STATES_113 as u64 && SPECULATIVE_STATES == STATES_241 as u64);

/// How the model runs on one H100, with `max_pages` KV-cache pages for all requests together. How
/// many fit depends on the weights, so each server gives its own number.
pub const fn on_one_h100(max_pages: u64) -> WorldConfig {
    WorldConfig {
        devices: 1,
        ranks: 1,
        max_pages: Some(max_pages),
        // vLLM's attention for heads of 256 numbers, which runs here, reads pages of 64 rows.
        page_rows: HEADS_16_2.PAGE as u64,
        max_in_flight_batches: 1,
        recurrent_states: Some(RECURRENT_STATES),
        window_kept_pages: None,
        host_cache_pages: OwnHostCache::NONE,
        prompt_ends_offloaded: false,
        // One state in the host cache for each 4,608 tokens of its pages. MEASURED on an H100 with
        // FP8 weights, draft tokens and 72,000 pages of 64 tokens, 24 recorded conversations at
        // once, one start each: requests that go back to an earlier point of their text recomputed
        // 463,000 tokens with 241 states in the host cache, and 74,000 with 1,000. No number
        // between was tried, nor the 16-bit weights.
        tokens_per_host_state: Some(4_608),
    }
}
