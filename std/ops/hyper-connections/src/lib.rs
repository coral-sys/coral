//! The operators of hyper-connections: each half of a layer works on a weighted sum of several
//! copies of the hidden row, and its result is added to every copy.
//!
//! The formulas are over the real numbers. How close a kernel's result has to be is decided by the
//! kernel tests, and no proof uses it.
//!
//! | id | words | inputs |
//! |---|---|---|
//! | `coral/hyper-weights` | copies, width, rounds, two epsilons as numerator and denominator, format | copies; weight; three scales; offsets |
//! | `coral/hyper-last` | as above, without rounds | copies; weight; one scale; offsets |
//! | `coral/hyper-in` | copies, width, format | copies; a weight each |
//! | `coral/hyper-out` | copies, width, format | a result; the old copies; a weight each; the matrix |
//!
//! Each is a [`Meaning`](coral_op_shaped::shaped::Meaning). What Coral requires of such an operator
//! is proved once, in `coral_op_shaped::shaped`.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod mixing;
