//! coral-plan-devices: a part of the plan verifier. Devices: the device table, launch arguments,
//! copies, host buffers, captures, and that a contract is an instance of what the target declares;
//! and the reference model's digest. `coral-plan-verifier` holds the entry points and gives the
//! rules their order; its README has the map of the parts.
#![forbid(unsafe_code)]
#![allow(
    clippy::result_large_err,
    reason = "a Refusal is built once, on the error path, and carries the site and values a user reads; boxing it buys nothing"
)]
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for enum variants that carry data; plain cargo still checks every written item"
    )
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec-only imports erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "fields read only by spec functions, erased by plain cargo"
    )
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod aligned;
pub mod argument_multiples;
pub mod boxes;
pub mod capture;
pub mod contract_bytes;
pub mod declared;
pub mod comms_whole;
pub mod copy;
pub mod device_table;
pub mod devices;
pub mod host_one;
pub mod host_reads;
pub mod host_static;
pub mod joints_plain;
pub mod launch_args;
pub mod launch_comm;
pub mod marked_pointers;
pub mod model_bytes;
pub mod outputs;
pub mod post_launch;
pub mod shared_need;
pub mod clusters;
pub mod slot_asks;
pub mod staging;
