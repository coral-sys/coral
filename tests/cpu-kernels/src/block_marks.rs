//! `coral/block-marks` in f32: 1 for a place that is not padding, else 0.
use super::words::{cell, int, store, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: rows of ids (i64), result rows; places of a row, padding id. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (ids, out) = (a.ptr(0)?, a.ptr(1)?);
    let (places, pad) = (a.count(2)?, a.scalar(3)? as i64);
    for t in 0..grid[0] as usize {
        let marks = (0..places)
            .map(|j| Ok(f64::from(u8::from(int(mem, ids, t * places + j)? != pad))))
            .collect::<Result<Vec<_>, OutOfRange>>()?;
        store(mem, cell(out, t * places)?, &marks)?;
    }
    Ok(())
}
