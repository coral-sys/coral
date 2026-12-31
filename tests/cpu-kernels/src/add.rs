//! `coral/add` in f32, for two tensors.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows, rows, result rows; length of a row. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, y, z) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let len = a.count(3)?;
    for t in 0..grid[0] as usize {
        let (p, q) = (
            floats(mem, cell(x, t * len)?, len)?,
            floats(mem, cell(y, t * len)?, len)?,
        );
        let sums: Vec<f64> = p.iter().zip(&q).map(|(p, q)| p + q).collect();
        store(mem, cell(z, t * len)?, &sums)?;
    }
    Ok(())
}
