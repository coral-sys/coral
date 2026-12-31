//! Two `coral/matmul` in f32 with one row, from a weight that has the second matrix after the first.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: the weight, input rows, result rows of the first product, those of the second; numbers of each result, numbers of an input row. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (weight, x, results) = (a.ptr(0)?, a.ptr(1)?, [a.ptr(2)?, a.ptr(3)?]);
    let (outs, inner) = ([a.count(4)?, a.count(5)?], a.count(6)?);
    let mut first = 0;
    for (y, out) in results.into_iter().zip(outs) {
        let count = out.checked_mul(inner).ok_or(OutOfRange)?;
        let matrix = floats(mem, cell(weight, first)?, count)?;
        for t in 0..grid[0] as usize {
            let row = floats(mem, cell(x, t * inner)?, inner)?;
            let sums: Vec<f64> = matrix
                .chunks_exact(inner.max(1))
                .map(|w| w.iter().zip(&row).map(|(p, q)| p * q).sum())
                .collect();
            store(mem, cell(y, t * out)?, &sums)?;
        }
        first += count;
    }
    Ok(())
}
