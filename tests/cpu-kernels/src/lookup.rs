//! `coral/lookup` in f32: each row is the table row its number names, or zeros for a number outside the table.
use super::words::{cell, floats, number, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: row numbers, table, result; table rows, width, bytes of a row number (4 or 8, signed). Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (ids, table, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (rows, width) = (a.count(3)?, a.count(4)?);
    let bytes = a.scalar(5)?;
    for t in 0..grid[0] as usize {
        let row = match usize::try_from(number(mem, ids, t, bytes)?) {
            Ok(id) if id < rows => floats(mem, cell(table, id * width)?, width)?,
            _ => vec![0.0; width],
        };
        store(mem, cell(out, t * width)?, &row)?;
    }
    Ok(())
}
