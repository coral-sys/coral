//! `coral/matmul` in f32: number `r` of a result row is the dot product of weight row `r` and the input row.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows of `in`, weight (`out` rows of `in`), result rows; out, in. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, weight, y) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (out, inner) = (a.count(3)?, a.count(4)?);
    let weight = floats(mem, weight, out.checked_mul(inner).ok_or(OutOfRange)?)?;
    for t in 0..grid[0] as usize {
        let row = floats(mem, cell(x, t * inner)?, inner)?;
        let sums: Vec<f64> = weight
            .chunks_exact(inner.max(1))
            .map(|w| w.iter().zip(&row).map(|(p, q)| p * q).sum())
            .collect();
        store(mem, cell(y, t * out)?, &sums)?;
    }
    Ok(())
}
