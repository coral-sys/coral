//! coral-math: the exact mathematics that operator meanings and laws read. Definitions and proofs
//! only: no executable code, no `external_body`, no `assume`, no axiom.
//!
//! - [`sum`]: the one finite sum of reals (`sum_range`, `sum`) and its lemmas, including the
//!   partition sum over `coral_spec`'s `parts_cover`.
//! - [`linalg`]: exact linear algebra on flat matrices (`xdot`, `xmv`, `xcol`, `xmm`, `xwsum`):
//!   transpose, associativity, column-block linearity, and a weighted sum through a linear map.
//! - [`index`]: real scalar identities, `nat` mixed-radix and block facts, and the rows of a flat
//!   tensor (`row`, `rows_of`).
//! - [`blocks`]: blocks of `k` places that keep one row each: the place that closes a block, its
//!   page, and how many blocks are closed.
//! - [`pages`]: the rows of a pool of pages and their bytes: a row is one row of one page, and two
//!   elements of one part of a row share no byte.
//! - [`even_parts`]: a sequence of equal items cut into parts of equally many items: how long a
//!   part is, and in which part a place lies.
//! - [`fractions`]: fractions and decimals of whole numbers: when two are one, and the sign and the
//!   size of products.
//! - [`partition`]: partitions into contiguous runs, and the concatenation of the parts' outputs.
//! - [`runs`]: runs counted in units and in entries, and a sum taken run by run.
//! - [`real`]: roots as the reals define them (`root(n, x)`, the one non-negative `n`-th root,
//!   `None` where there is none), with `lemma_root`. That a number which is not negative has a
//!   square root is assumed (`axiom_square_root` of coral-real-axioms); nothing else about roots
//!   is.
//! - [`field`]: the exact value of a binary floating-point field layout (`field_val`).
//! - [`field_order`]: an integer made of a pattern's bits that stands in the order of the numbers.
//! - [`norm`]: RMS norm over `real::root`, undefined (`None`) where its divisor does not exist or
//!   is not positive.
//! - [`vector`]: row functions over `coral-real-axioms`' functions: SiLU, softmax, the rotation of
//!   rotary embedding and its frequencies with a smooth frequency stretch.
//!
//! Depends on vstd, coral-collections (where a part of a buffer ends), coral-spec (its
//! `Tensor = Seq<real>` and partition vocabulary) and coral-real-axioms (the trusted real functions
//! `exp`, `sin`, `cos`, `pi`); none of them names this crate.
#![forbid(unsafe_code)]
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
pub mod even_parts;
pub mod fractions;
pub mod index;
pub mod sum;
pub mod linalg;
pub mod partition;
pub mod real;
pub mod runs;
pub mod field;
pub mod field_order;
pub mod norm;
pub mod pages;
pub mod vector;
