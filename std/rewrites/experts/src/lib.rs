//! coral-rewrite-experts: the split of a mixture of experts across GPUs, each expert whole on one
//! GPU. `whole`: the results of GPUs that have some of the experts each add up to the result of one
//! GPU with all of them. `law`: [`law::PartitionExperts`], the check of one row of a deployment's
//! partition table.
#![forbid(unsafe_code)]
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

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod law;
pub mod whole;
