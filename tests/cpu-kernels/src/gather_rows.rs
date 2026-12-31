//! Copies some rows of a value, exactly: row `p` of the result is row `rows[p]`. Every entry of the table is read, an unused one
//! too, so all must name rows.
use super::words::{cell, index, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows, result rows, the table (i32); numbers a row. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, y, table, len) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.count(3)?);
    for p in 0..grid[0] as usize {
        let row = mem.read(
            cell(x, index(mem, table, p)? * len)?,
            len.checked_mul(4).ok_or(OutOfRange)?,
        )?;
        mem.write(cell(y, p * len)?, &row)?;
    }
    Ok(())
}
