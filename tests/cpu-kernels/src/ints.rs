//! Rows of i64 numbers, for the kernels whose results are ids.
use super::words::cell;
use crate::device::{DeviceMem, OutOfRange};

/// The word a kernel that picks ids stores where a logit it needs is not a finite number.
pub(super) const NOT_FINITE: i64 = -2;

/// Stores `row` as i64 numbers, the first at number `index` of those at `at`.
pub(super) fn store_ints(
    mem: &mut DeviceMem,
    at: u64,
    index: usize,
    row: &[i64],
) -> Result<(), OutOfRange> {
    let bytes: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
    mem.write(cell(at, index.checked_mul(2).ok_or(OutOfRange)?)?, &bytes)
}
