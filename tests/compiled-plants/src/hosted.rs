//! **One run whose host has work of its own**: it fills a slot with a weight, and it reads a slot
//! that a read-back filled. It is told by a device's story, and the engine kept its duties in it.
//!
//! It is there for the assumptions about the host (`host_memory_truthful`), which are asked of the
//! run that a story writes down. **With the weight in the first memory they can be met. Without it
//! the same run does not meet them** (`red::a_run_without_its_weight_is_refused`):
//! `green::all_ten_hold` shows all ten assumptions of the run with the weight, beside what is
//! believed of its logs, each from its own words and by no theorem about stories: so the formulas
//! are held against a run, and not only against each other. So a history that begins without the
//! host's bytes is no run that the claim's assumptions hold of.
pub(crate) mod duties;
pub(crate) mod green;
pub(crate) mod plan;
pub(crate) mod red;
pub(crate) mod run;
pub(crate) mod rules;
