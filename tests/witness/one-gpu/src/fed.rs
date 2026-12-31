//! **A run in which the GPU takes a token from its own memory**: can all that the claim assumes be
//! true of such a run at the same time? Record 2 takes the token of record 1 where record 1 left it
//! on the GPU. What the host put in that word's place is a filler.
//!
//! `together::lemma_one_run` is the token example's own statement and proof, one text, over the
//! names of this folder: every session state of the form `parts_hold` has a run in which all ten
//! assumptions hold, with the conditions that they ask first, and no value in it faulted or missed.
//! `serves::took_on_gpu` says that record 2 took its word on the GPU.
//!
//! **What this does not say.** The events of the run follow one another, so nothing in it overlaps,
//! and all of it is as true of a session that sends record 2 only after the host has read record 1.
//! That a session is ever in a state of this form is not shown either. A test (`tests/fed_run.rs`)
//! sees a real session send record 2 before the host has read any of record 1, at the slots that
//! this run has (`places`).
//!
//! | File | What it has that the token example's has not |
//! |---|---|
//! | `data`, `deploy`, `feed`, `env`, `ops`, `opens` | a lookup that takes its word from the leaf or from the kept output, and the block's two words that say which |
//! | `run`, `world` | two staging slots, three outboxes, and the lookup of record 2 that reads record 1's token |
//! | `stated`, `fits`, `values`, `block_words`, `unit_runs`, `units` | that the lookup reads what its block says, and that the block says it in each memory that the assumptions ask about |
//! | `serves` | that record 2 took its token on the GPU |
#[cfg(verus_keep_ghost)]
use crate::host_past;
// The operators, formats and rule are the token example's, and so is the size of a record.
pub use crate::formats;
pub use crate::linked;
pub use crate::plan_numbers;
pub use crate::size;

pub mod data;
pub mod deploy;
pub mod env;
pub mod feed;
pub mod kernels;
pub mod numbers;
pub mod opens;
pub mod places;
pub mod ops;

pub mod block_words;
pub mod fits;
pub mod run;
pub mod serves;
pub mod stated;
pub mod unit_runs;
pub mod units;
pub mod values;
pub mod world;

// One text with the token example.
#[path = "checked.rs"]
pub mod checked;
#[path = "conditions.rs"]
pub mod conditions;
#[path = "event_parts.rs"]
pub mod event_parts;
#[path = "fit.rs"]
pub mod fit;
#[path = "host.rs"]
pub mod host;
#[path = "is_run.rs"]
pub mod is_run;
#[path = "like.rs"]
pub mod like;
#[path = "mem.rs"]
pub mod mem;
#[path = "slot_places.rs"]
pub mod slot_places;
#[path = "path_run.rs"]
pub mod path_run;
#[path = "plans.rs"]
pub mod plans;
#[path = "ran.rs"]
pub mod ran;
#[path = "records.rs"]
pub mod records;
#[path = "replays.rs"]
pub mod replays;
#[path = "rules.rs"]
pub mod rules;
#[path = "sealed.rs"]
pub mod sealed;
#[path = "together.rs"]
pub mod together;
#[path = "untainted.rs"]
pub mod untainted;
#[path = "plan_parts.rs"]
pub mod plan_parts;
#[path = "views.rs"]
pub mod views;
#[path = "meaning.rs"]
pub mod meaning;
#[path = "copies.rs"]
pub mod copies;
#[path = "copy_forms.rs"]
pub mod copy_forms;
#[path = "startup.rs"]
pub mod startup;
#[path = "slots_hold.rs"]
pub mod slots_hold;
