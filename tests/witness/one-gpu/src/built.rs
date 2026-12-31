//! **A deployment whose plans the servers' plan builder makes** (`coral_planner_lm::plan::build`),
//! over the smallest token model: one table with a row of logits for each of two tokens, and the
//! sampler.
//!
//! | File | What it has that the token example's has not |
//! |---|---|
//! | `plan_numbers`, `size`, `deploy` | plan 0 serves and plan 1 loads; a block of 768 bytes; kernels that get a pointer a value and read its cells alone; two buffers in one allocation |
//! | `data` | the plan data that denotes it, held against the builder's own by `tests/built_data.rs` |
//! | `cells`, `kernels` | what a kernel's event reads, writes and receives, for any arguments: single values, pointers into a buffer, and numbers |
//! | `fits`, `copy_forms`, `block_words`, `stated` | that each event of the run is the plan's: a copy says that its two ends hold the same bytes |
//! | `cell_values`, `copy_runs` | that the table and the logits are `f32`, and how the copies' contracts list the client's values |
//! | `run`, `world`, `slot_places`, `places` | the token example's run in longer slots, with `f32` bytes, five parameters and the calls of the builder's kernels |
//! | `told` | a session's numbers for that block and those parameters, and the one premise: the bytes of a block at which no value stands are 0 |
//! | `policy`, `linked`, `env` | the four number formats that the builder takes; the operators, their words and the step rule are the token example's |
//! | `formats` | what a number's bytes mean in each of the four |
//! | `numbers` | what the bytes of the table and of a word say in the formats that the builder takes for them, `f32` and `i32` |

#[cfg(verus_keep_ghost)]
use crate::host_past;

pub mod block_words;
pub mod cell_values;
pub mod cells;
pub mod copy_forms;
pub mod copy_runs;
pub mod data;
pub mod deploy;
pub mod env;
pub mod fits;
pub mod formats;
pub mod kernels;
pub mod linked;
pub mod numbers;
pub mod places;
pub mod plan_numbers;
pub mod policy;
pub mod run;
pub mod size;
pub mod slot_places;
pub mod stated;
pub mod told;
pub mod world;

// One text with the token example.
#[path = "copies.rs"]
pub mod copies;
#[path = "event_parts.rs"]
pub mod event_parts;
#[path = "host.rs"]
pub mod host;
#[path = "like.rs"]
pub mod like;
#[path = "mem.rs"]
pub mod mem;
#[path = "meaning.rs"]
pub mod meaning;
#[path = "startup.rs"]
pub mod startup;
#[path = "opens.rs"]
pub mod opens;
#[path = "plans.rs"]
pub mod plans;
#[path = "records.rs"]
pub mod records;
#[path = "rules.rs"]
pub mod rules;
#[path = "ops.rs"]
pub mod ops;
#[path = "row_values.rs"]
pub mod row_values;
#[path = "rows.rs"]
pub mod rows;
#[path = "serves.rs"]
pub mod serves;
#[path = "slots_hold.rs"]
pub mod slots_hold;
#[path = "unit_runs.rs"]
pub mod unit_runs;
#[path = "units.rs"]
pub mod units;
#[path = "untainted.rs"]
pub mod untainted;
#[path = "values.rs"]
pub mod values;

// What a state of a real session holds, read as this run.
#[path = "answered.rs"]
pub mod answered;
#[path = "args.rs"]
pub mod args;
#[path = "back_item.rs"]
pub mod back_item;
#[path = "blocks.rs"]
pub mod blocks;
#[path = "chain.rs"]
pub mod chain;
#[path = "checked.rs"]
pub mod checked;
#[path = "claimed.rs"]
pub mod claimed;
#[path = "conditions.rs"]
pub mod conditions;
#[path = "drive.rs"]
pub mod drive;
#[path = "emits.rs"]
pub mod emits;
#[path = "fit.rs"]
pub mod fit;
#[path = "is_run.rs"]
pub mod is_run;
#[path = "kept_list.rs"]
pub mod kept_list;
#[path = "kinds.rs"]
pub mod kinds;
#[path = "outbox.rs"]
pub mod outbox;
#[path = "outbox_item.rs"]
pub mod outbox_item;
#[path = "path_run.rs"]
pub mod path_run;
#[path = "ran.rs"]
pub mod ran;
#[path = "reached.rs"]
pub mod reached;
#[path = "reads.rs"]
pub mod reads;
#[path = "replayed.rs"]
pub mod replayed;
#[path = "replays.rs"]
pub mod replays;
#[path = "sealed.rs"]
pub mod sealed;

// One run of which all that the claim assumes holds.
#[path = "together.rs"]
pub mod together;
