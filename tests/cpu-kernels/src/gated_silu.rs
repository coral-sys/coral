//! `coral/gated-silu` in f32: `silu(gate) * up`, with `silu(x) = x / (1 + exp(-x))`.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: gate rows, up rows, result rows; length of a row. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (gate, up, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let len = a.count(3)?;
    for t in 0..grid[0] as usize {
        let (g, u) = (
            floats(mem, cell(gate, t * len)?, len)?,
            floats(mem, cell(up, t * len)?, len)?,
        );
        let row: Vec<f64> = g
            .iter()
            .zip(&u)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        store(mem, cell(out, t * len)?, &row)?;
    }
    Ok(())
}
