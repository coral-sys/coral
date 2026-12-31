//! The operators that round activations to a small number format before a linear layer, and the
//! operators that rearrange FP4 weights: what each computes over the real numbers. How close a
//! kernel's result must come is set by the tests and is part of no proof.
//!
//! | id | words | inputs |
//! |---|---|---|
//! | `coral/quant-fp8-e4m3` | places, width, group, scale_form | rows of `width` numbers |
//! | `coral/quant-mx` | length, group, bits, least | numbers |
//! | `coral/rounded-experts` | experts, chosen, width, inner, limit as numerator and denominator, group, least, block, from, count, format, form, shift | a row; the chosen experts; their shares; two weights of FP4 codes, each with its scales |
//! | `coral/rounded-experts-and-product` | those of `coral/rounded-experts`, inner | its inputs; a row of `inner`; a weight of `width` rows of `inner`, whose product with the row is added |
//! | `coral/fp4-tiles` | rows, columns, all, from, count | the FP4 codes of `all` matrices |
//! | `coral/fp4-scales` | rows, groups, all, from, count, shift | the scale bytes of `all` matrices |
//!
//! [`fp8`] has the formula of the first operator, [`grid`] the numbers of the 8-bit format, and
//! [`scale`] the scale of a group. [`edges`] works through one case by hand, in which four
//! plausible mistakes give another result.
//!
//! [`humming`] has the last two operators, and everything else that knows the form in which one
//! library's kernels read FP4 weights.
//!
//! `meaning_exec` returns the digest of the text of an operator's `exact` and `class` and of every
//! definition that they reach. `cargo coral meanings` prints the digest, and with `--check` it
//! refuses a `meaning_exec` that returns another one. After a change of a meaning, copy the new
//! digest from there.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate (publish.py checks
// this guard).
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod edges;
pub mod fp8;
pub mod experts;
pub mod experts_and_product;
pub mod grid;
pub mod humming;
pub mod mx;
pub mod mx_parts;
pub mod scale;
