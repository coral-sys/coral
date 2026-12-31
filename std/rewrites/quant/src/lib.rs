//! coral-rewrite-quant: the laws that split quantized operators across GPUs.
//!
//! - [`blocks`]: a row that is cut between blocks and rounded part by part is the row rounded
//!   whole.
//! - [`law`]: [`law::PartitionQuant`], the check of one row of a deployment's partition table.
//! - [`whole_experts`]: with each expert whole on one GPU, the GPUs' results add up to that of all
//!   experts.
//! - [`experts_law`]: the split law for those experts.
//! - [`experts_and_product`]: the split law for the experts plus one more product.
//! - [`fp8`]: a deployment's lists of operators and laws with FP8's in front.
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

pub mod blocks;
pub mod experts_and_product;
pub mod experts_law;
pub mod fp8;
pub mod law;
pub mod whole_experts;
