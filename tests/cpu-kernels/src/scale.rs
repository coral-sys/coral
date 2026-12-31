//! `coral/scale` in f32: every number times a fraction, as a model scales its embedding.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows, result rows; length of a row, the fraction's numerator and denominator. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, y) = (a.ptr(0)?, a.ptr(1)?);
    let (len, num, den) = (a.count(2)?, a.scalar(3)? as f64, a.scalar(4)? as f64);
    for t in 0..grid[0] as usize {
        let row: Vec<f64> = floats(mem, cell(x, t * len)?, len)?
            .iter()
            .map(|v| v * num / den)
            .collect();
        store(mem, cell(y, t * len)?, &row)?;
    }
    Ok(())
}
