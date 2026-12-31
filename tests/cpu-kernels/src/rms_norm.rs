//! `coral/rms-norm` and `coral/rms-norm-plus-one` in f32: a row times the weight, over the root of the row's mean square plus
//! epsilon. The weight is what the checkpoint stores plus an offset: 0, or 1 for the second op, whose models store each
//! scale's distance from 1.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows, weight, result rows; width, epsilon's numerator, epsilon's denominator, the
/// weight's offset. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, weight, y) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (width, num, den) = (a.count(3)?, a.scalar(4)?, a.scalar(5)?);
    let offset = a.scalar(6)? as f64;
    let weight: Vec<f64> = floats(mem, weight, width)?
        .into_iter()
        .map(|w| offset + w)
        .collect();
    for t in 0..grid[0] as usize {
        let row = floats(mem, cell(x, t * width)?, width)?;
        let mean = row.iter().map(|v| v * v).sum::<f64>() / width as f64;
        let norm = (mean + num as f64 / den as f64).sqrt();
        let scaled: Vec<f64> = row.iter().zip(&weight).map(|(v, w)| v * w / norm).collect();
        store(mem, cell(y, t * width)?, &scaled)?;
    }
    Ok(())
}
