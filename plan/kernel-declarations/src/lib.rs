//! **What a card's texts declare of a kernel, as the verified startup takes it** (see `README.md`):
//! [`kernel_of`], one for every card. Each card's own table is asked by a crate of its own
//! (`std/kernels/<card>-declarations`).
#![forbid(unsafe_code)]
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
#![allow(
    clippy::ptr_arg,
    clippy::manual_is_multiple_of,
    reason = "a proof speaks of `Vec` by its view, and of `%`"
)]

mod turned;

pub use turned::kernel_of;
