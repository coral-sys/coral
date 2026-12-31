//! The first operator of a text whose prompt has words for the rows of a value: a word's row of the table times a fraction, or a kept row as it is.
use crate::words::{cell, floats, number, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: a word a row (i32), the kept rows, the table, result; table rows, kept rows, width, the fraction's two numbers. A word after the table's rows counts through the kept ones. One that names
/// no row of either gives word 0's. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (at, kept, table, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?);
    let (rows, many, width) = (a.count(4)?, a.count(5)?, a.count(6)?);
    let scale = a.scalar(7)? as f64 / a.scalar(8)? as f64;
    for t in 0..grid[0] as usize {
        let word = usize::try_from(number(mem, at, t, 4)?).unwrap_or(0);
        let row = match word.checked_sub(rows) {
            Some(k) if k < many => floats(mem, cell(kept, k * width)?, width)?,
            of => {
                let word = if of.is_none() { word } else { 0 };
                floats(mem, cell(table, word * width)?, width)?
                    .iter()
                    .map(|x| x * scale)
                    .collect()
            }
        };
        store(mem, cell(out, t * width)?, &row)?;
    }
    Ok(())
}
