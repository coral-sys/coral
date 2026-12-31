//! **A deployment whose record may run two steps, the last token's and a draft token's**, under the
//! token rule whose words name four steps a record.
//!
//! It is the token example's text over other sizes (`size`): one plan loads the table, one runs one
//! or two steps of a request. No launch is given the number of steps, so both kernels, the copy and
//! the read do two rows in every record; the plan says that the first `row_count` of them are
//! outputs.
//!
//! `tests/draft_run.rs` opens a real session on it: the client asks for three tokens, and record 2
//! has a rejected draft token.
#[cfg(verus_keep_ghost)]
use crate::host_past;

// The number formats are the token example's.
pub use crate::formats;
pub mod linked;
pub mod size;
pub use crate::plan_numbers;

// One text with the token example.
#[path = "data.rs"]
pub mod data;
#[path = "plan_parts.rs"]
pub mod plan_parts;
#[path = "deploy.rs"]
pub mod deploy;
#[path = "views.rs"]
pub mod views;
#[path = "env.rs"]
pub mod env;
#[path = "meaning.rs"]
pub mod meaning;
#[path = "opens.rs"]
pub mod opens;
#[path = "startup.rs"]
pub mod startup;

// A run on it, written down with its slots and its trace.
pub mod rows_two;
pub mod run;
pub mod world;
#[path = "mem.rs"]
pub mod mem;
#[path = "slot_places.rs"]
pub mod slot_places;
#[path = "records.rs"]
pub mod records;

// What the run serves, and what the deployment's operations say of its values.
pub mod serves;
#[path = "copies.rs"]
pub mod copies;
#[path = "copy_forms.rs"]
pub mod copy_forms;
#[path = "copy_runs.rs"]
pub mod copy_runs;
#[path = "cell_values.rs"]
pub mod cell_values;
#[path = "row_values.rs"]
pub mod row_values;
#[path = "fits.rs"]
pub mod fits;
#[path = "host.rs"]
pub mod host;
#[path = "like.rs"]
pub mod like;
#[path = "ops.rs"]
pub mod ops;
#[path = "plans.rs"]
pub mod plans;
#[path = "rows.rs"]
pub mod rows;
#[path = "rules.rs"]
pub mod rules;
#[path = "slots_hold.rs"]
pub mod slots_hold;
#[path = "stated.rs"]
pub mod stated;
#[path = "unit_runs.rs"]
pub mod unit_runs;
#[path = "units.rs"]
pub mod units;
#[path = "untainted.rs"]
pub mod untainted;
#[path = "values.rs"]
pub mod values;

// What a state of a real session holds, read as this run.
pub mod told;
pub mod told_two;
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
#[path = "conditions.rs"]
pub mod conditions;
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
#[path = "reads.rs"]
pub mod reads;
#[path = "replayed.rs"]
pub mod replayed;
#[path = "replays.rs"]
pub mod replays;
#[path = "sealed.rs"]
pub mod sealed;
#[path = "together.rs"]
pub mod together;

// A real session of two clients that reaches it: the calls, and what the looks between them show.
pub mod chunks;
pub mod drive;
#[path = "reached.rs"]
pub mod reached;
