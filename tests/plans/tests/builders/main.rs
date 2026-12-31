//! What the plan builders and the kernel library write, given to the checked crates' own checks.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
mod copy_unit;
mod lm_build;
mod lm_rows;
mod many_parts;
mod own_counts;
mod mi210_attention_paged;
mod mi210_attention_read_single;
mod mi210_kv_write_paged;
mod mi210_verify_contract;
mod normal_keys;
mod paged_hints;
mod prompts_go_in;
mod qwen36_states;
mod rope_attributes;
mod served;
mod small;
mod recurrent_norm;
mod draft_states;
mod state_rows;
mod state_runs;
