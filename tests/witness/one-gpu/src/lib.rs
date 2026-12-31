//! One small one-GPU token deployment, as plan data that the plan verifier and the session's
//! startup accept (`tests/accepted.rs`), and what it means to the core.
#![forbid(unsafe_code)]
#![allow(
    clippy::duplicate_mod,
    reason = "one text for the three deployments, compiled over the names of each"
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "beside the plan data every function is a spec or a proof, so a plain build uses none of their imports"
    )
)]
// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod size;
pub mod plan_numbers;
pub mod data;
pub mod plan_parts;
pub mod deploy;
pub mod views;
pub mod env;
pub mod formats;
pub mod meaning;
pub mod made_kernels;
pub mod linked;
pub mod opens;
pub mod startup;
pub mod alone;
pub mod args;
pub mod back_item;
pub mod answered;
pub mod by_model;
pub mod claimed;
pub mod reached;
pub mod reads;
pub mod replayed;
pub mod replays;

// A deployment that feeds on the GPU, and a run of it written down with its slots and its trace.
pub mod fed;

// A deployment whose record may run a draft token beside its token.
pub mod draft;

// A deployment whose plans the servers' plan builder makes.
pub mod built;

// The run and the session's state on this deployment: proofs and specifications only.
pub mod conditions;
pub mod checked;
pub mod emits;
pub mod fit;
pub mod fits;
pub mod copies;
pub mod copy_forms;
pub mod copy_runs;
pub mod cell_values;
pub mod row_values;
pub mod host;
// The general half of the host row's proof, one text for the example crates: a witness crate may
// not depend on another.
#[path = "../../miniature/src/host_past.rs"]
pub mod host_past;
pub mod is_run;
pub mod like;
pub mod mem;
pub mod slot_places;
pub mod ops;
pub mod outbox;
pub mod outbox_item;
pub mod path_run;
pub mod plans;
pub mod ran;
pub mod rules;
pub mod records;
pub mod run;
pub mod sealed;
pub mod serves;
pub mod stated;
pub mod together;
pub mod unit_runs;
pub mod slots_hold;
pub mod units;
pub mod untainted;
pub mod kinds;
pub mod kept_list;
pub mod told;
pub mod drive;
pub mod blocks;
pub mod chain;
pub mod rows;
pub mod values;
pub mod two_outputs;
pub mod reply_rows;
pub mod world;
