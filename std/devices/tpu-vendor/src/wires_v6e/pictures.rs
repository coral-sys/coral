//! **What each program of Gemma's pictures for v6e takes and gives**, by the digest of its
//! text: the emitter's own words, one row a program, as `wires.rs` has them for `tpu`.
//!
//! Made by `make_wires.py` of this folder. Not edited by hand.
use crate::table::Row;

mod part_1;
mod part_2;
mod part_3;
mod part_4;
mod part_5;

/// The programs, by name, in parts.
#[rustfmt::skip]
pub(crate) const PROGRAMS: &[&[Row]] = &[part_1::PROGRAMS, part_2::PROGRAMS, part_3::PROGRAMS, part_4::PROGRAMS, part_5::PROGRAMS];
