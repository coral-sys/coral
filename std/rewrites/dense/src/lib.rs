//! coral-rewrite-dense: rewrite laws. A law checks one row of a deployment's law or partition table
//! and proves that the rewrite it states is exact. `partition`: operators split across GPUs.
//! `row_of_rows`: a row put together from rows. `first_of_equals`: one number made several times
//! over, of which the first counts.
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

pub mod first_of_equals;
pub mod partition;
pub mod row_of_rows;
