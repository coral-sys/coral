//! coral-witness-miniature: a small run that meets the premises of the core theorems, written out
//! as data. The deployment, which the comments call the miniature and the code `b1`, has two GPUs
//! and two host threads; two requests share a prefix page; the model has a duplicated norm, a
//! row-split sum over an all-reduce, a register-fused unit and a two-launch attention chain. There
//! are two runs, one clean and one where request 0 overflows. The proofs show that every premise of
//! `theorem_serve` holds of both, and every premise of the end-to-end theorem (`theorem_e2e`) of
//! the clean one (`together`). The runs are serial (README, Limits). Outside the claim: nothing
//! that ships depends on this crate.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec-only imports erased by plain cargo")
)]
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "proof-only witness: lemma docs are written file by file as the port to main lands (README, Open items)"
    )
)]
pub mod terms;
pub mod model;
pub mod layout;
pub mod layout_pages;
pub mod contracts;
pub mod contracts_table_copy_head;
pub mod chains;
pub mod plans;
pub mod unit;
pub mod dense;
pub mod bind_dense;
pub mod deployment;
pub mod bind_paged;
pub mod admissible;
pub mod seal;
pub mod devices;
pub mod launches;
pub mod slots;
pub mod views_any;
pub mod prefix_word;
pub mod laws;
pub mod policy;
pub mod src_ok;
pub mod reach_int;
pub mod cone;
pub mod optimized_graph;
pub mod optimized_graph_seal;
pub mod bindings;
pub mod conflicts;
pub mod conflict_rules;
pub mod meet;
pub mod seal_t1;
pub mod steps;
pub mod run;
pub mod run_vals;
pub mod run_with;
pub mod run_with_wf;
pub mod ownership;
pub mod carry;
pub mod reach_run;
pub mod host_past;
pub mod t1_premises;
pub mod meets_kit;
pub mod meets;
pub mod meets_units;
pub mod meets_run;
pub mod meets_img;
pub mod device;
#[path = "../../one-gpu/src/untainted.rs"]
pub mod untainted;
pub mod emit;
pub mod host;
pub mod t1_witness;
pub mod names;
pub mod values;
pub mod values_late;
pub mod run_names;
pub mod t1_contained;
pub mod order;
pub mod values_kv;
pub mod run_ingress;
pub mod e2e_parts;
pub mod bindings_refused;
pub mod e2e_more;
pub mod log;
pub mod log_rules;
pub mod log_rows;
pub mod log_calls;
pub mod host_use;
pub mod joint;
pub mod rule;
pub mod place;
pub mod claim;
pub mod checkpoint;
pub mod together;
