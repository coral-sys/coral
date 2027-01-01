//! Where a number of a pool of pages lies ([`crate::pools`]), and which page a table names.
use crate::pools::PairedKv;
use coral_plan_contract_builders::{add, mul, num::IntoNum, Buf, Coord, Num};

/// The byte of number `el` of the keys at position `i` of page `page`, or, where `value` is 1, of
/// the values there: number `el` is number `el % HEAD` of head `el / HEAD`.
#[must_use]
pub fn kept<N: IntoNum>(s: PairedKv, page: N, i: Coord, value: usize, el: Coord) -> Num {
    let row = add(mul(s.PAGE_BYTES, page), mul(s.ROW_BYTES, i));
    add(add(row, value * s.KV_BYTES), mul(s.KV_BYTES / s.KV, el))
}

/// The page that entry `p` of request `r`'s row of the table names.
#[must_use]
pub fn listed(s: PairedKv, table: Buf, r: Coord, p: Coord) -> Num {
    table.at(add(mul(r, s.TABLE_ROW), p))
}
