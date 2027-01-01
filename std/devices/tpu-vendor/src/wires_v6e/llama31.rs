//! **What each program of Llama 3.1 8B for v6e takes and gives**, by the digest of its
//! text: the emitter's own words, one row a program, as `wires.rs` has them for `tpu`.
//!
//! Made by `make_wires.py` of this folder. Not edited by hand.
use crate::table::Row;

mod part_1;
mod part_2;
mod part_3;

/// The programs, by name, in parts.
#[rustfmt::skip]
pub(crate) const PROGRAMS: &[&[Row]] = &[part_1::PROGRAMS, part_2::PROGRAMS, part_3::PROGRAMS];
