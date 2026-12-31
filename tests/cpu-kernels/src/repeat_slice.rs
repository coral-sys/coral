//! `coral/repeat-slice` in f32, exactly: a run of each row, written several times over.
use super::words::{cell, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows, result rows; length of a row, first number of the run, length of the run, how often. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, y) = (a.ptr(0)?, a.ptr(1)?);
    let (width, first, len, times) = (a.count(2)?, a.count(3)?, a.count(4)?, a.count(5)?);
    for t in 0..grid[0] as usize {
        let part = mem.read(
            cell(x, t * width + first)?,
            len.checked_mul(4).ok_or(OutOfRange)?,
        )?;
        mem.write(cell(y, t * len * times)?, &part.repeat(times))?;
    }
    Ok(())
}
