//! **How large the large numbers are that a kernel is tested with** ([`crate::inputs`]), for the
//! tests that hold every number inside a served model below them.

/// The size of the large numbers of a unit's rows.
pub const LARGE: f64 = crate::inputs::LARGE;

/// The size for a unit whose products feed one another. A score of latent attention has three
/// inputs as factors over 128 by 512 terms, `2^142` at [`LARGE`], and a kernel adds them up in 32
/// bits; here it is `2^58`. A routed expert's result has five factors, over `2^230` at [`LARGE`]
/// and about `2^103` here.
pub const LARGE_OF_SIX: f64 = (1u64 << 14) as f64;
