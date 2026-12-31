//! One row added to each row, and after it GELU in its tanh form if that is asked.
use crate::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows, the one row, result; numbers of a row, and 1 for GELU of the sum. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, bias, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (width, gelu) = (a.count(3)?, a.scalar(4)? == 1);
    let b = floats(mem, bias, width)?;
    let act = |v: f64| {
        let turned = std::f64::consts::FRAC_2_PI.sqrt() * (v + 0.044_715 * v.powi(3));
        if gelu {
            0.5 * v * (1.0 + turned.tanh())
        } else {
            v
        }
    };
    for t in 0..grid[0] as usize {
        let row = floats(mem, cell(x, t * width)?, width)?;
        let row: Vec<f64> = row.iter().zip(&b).map(|(x, b)| act(x + b)).collect();
        store(mem, cell(out, t * width)?, &row)?;
    }
    Ok(())
}
