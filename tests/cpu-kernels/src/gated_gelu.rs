//! `coral/gated-gelu-tanh` in f32: `gelu(gate) * up`, with GELU's tanh form, `x (1 + tanh(z)) / 2` for
//! `z = sqrt(2 / pi) (x + 0.044715 x^3)`. Half of `1 + tanh(z)` is `1 / (1 + exp(-2 z))`, which keeps its digits where the
//! tanh is near -1.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};
use std::f64::consts::{FRAC_2_SQRT_PI, SQRT_2};

fn gelu(x: f64) -> f64 {
    let z = FRAC_2_SQRT_PI / SQRT_2 * (x + 0.044715 * x * x * x);
    x / (1.0 + (-2.0 * z).exp())
}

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
        let row: Vec<f64> = g.iter().zip(&u).map(|(g, u)| gelu(*g) * u).collect();
        store(mem, cell(out, t * len)?, &row)?;
    }
    Ok(())
}
