//! `coral/concat` of two inputs in f32, exactly: each result row is the first input's row, then the second's.
use super::words::{cell, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: first rows, second rows, result rows; length of a first row, length of a second row. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (from, y) = ([a.ptr(0)?, a.ptr(1)?], a.ptr(2)?);
    let widths = [a.count(3)?, a.count(4)?];
    let width = widths[0].checked_add(widths[1]).ok_or(OutOfRange)?;
    for t in 0..grid[0] as usize {
        for ((x, len), at) in from.into_iter().zip(widths).zip([0, widths[0]]) {
            let part = mem.read(cell(x, t * len)?, len.checked_mul(4).ok_or(OutOfRange)?)?;
            mem.write(cell(y, t * width + at)?, &part)?;
        }
    }
    Ok(())
}
