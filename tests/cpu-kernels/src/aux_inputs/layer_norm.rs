//! Three terms added, and the layer norm of the sum.
use crate::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows, one row for all of them, rows; the norm's weight and bias; the sum, and its norm; numbers of a row, and the epsilon's two. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, bias, r, w, c) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?, a.ptr(4)?);
    let (sum, out, width) = (a.ptr(5)?, a.ptr(6)?, a.count(7)?);
    let eps = a.scalar(8)? as f64 / a.scalar(9)? as f64;
    let [bias, w, c] = [bias, w, c].map(|p| floats(mem, p, width));
    let (bias, w, c) = (bias?, w?, c?);
    for t in 0..grid[0] as usize {
        let (x, r) = (
            floats(mem, cell(x, t * width)?, width)?,
            floats(mem, cell(r, t * width)?, width)?,
        );
        let all: Vec<f64> = (0..width).map(|i| x[i] + bias[i] + r[i]).collect();
        let mean = all.iter().sum::<f64>() / width as f64;
        let root =
            (all.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / width as f64 + eps).sqrt();
        let norm: Vec<f64> = (0..width)
            .map(|i| (all[i] - mean) / root * w[i] + c[i])
            .collect();
        store(mem, cell(sum, t * width)?, &all)?;
        store(mem, cell(out, t * width)?, &norm)?;
    }
    Ok(())
}
