//! One small two-GPU deployment and its run, written out in full, with proofs that the premises of
//! the core theorems hold of it together. So those premises do not contradict each other. Proofs
//! only: a plain build of this crate is empty.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "every function is a spec or a proof, so a plain build uses none of the types and imports"
    )
)]
// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

mod add_mirror;
mod bf16;
mod binding_clauses;
mod block;
mod buffers;
mod claim;
mod copy;
mod deploy;
mod e2e;
mod e2e_premises;
mod expansion;
mod flow;
mod full;
mod gather;
mod head_model;
mod head_units;
mod head_view;
// The general half of the host row's proof, one text for all the example crates: a witness crate
// may not depend on another.
#[path = "../../miniature/src/host_past.rs"]
mod host_past;
mod ingress_copy;
mod ingress_meets;
mod instance;
mod joint;
mod launches;
mod load_table;
mod local;
mod log_entries;
mod log_order;
mod meet_table;
mod member_inst;
mod model;
mod one_item;
mod packed_rows;
mod path_premises;
mod path_premises_host;
mod path_premises_host_work;
mod permute;
mod places;
mod plain;
mod ranks;
mod record_names;
mod reference;
mod run_log;
mod rule_from_list;
mod same_text;
mod sampler;
mod sampler_bind;
mod seal;
mod serve_args;
mod serve_check;
mod serve_emit;
mod serve_entry;
mod serve_meets_body;
mod serve_meets_head;
mod serve_meets_head_run;
mod serve_meets_ingress;
mod serve_meets_run;
mod serve_meets_sampler;
mod no_fault_run;
mod past_rows;
mod serve_run;
mod serve_trace;
mod serve_witness;
mod single;
mod startup_bind;
mod startup_conflicts;
mod startup_frames;
mod startup_reach;
mod startup_shape;
mod step;
mod submissions;
mod table;
mod terms;
mod tile;
mod token;
mod unit;
mod units;
mod uploads;
