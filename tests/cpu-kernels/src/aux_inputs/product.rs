//! Rows times one weight.
use crate::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows, weight, result; numbers of a row, of a result row, and whether the weight has a row for each number of a row (1) or of a result (0). Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, weight, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (k, n, turned) = (a.count(3)?, a.count(4)?, a.scalar(5)? == 1);
    let w = floats(mem, weight, k * n)?;
    for t in 0..grid[0] as usize {
        let row = floats(mem, cell(x, t * k)?, k)?;
        let of = |i: usize, j: usize| if turned { w[j * n + i] } else { w[i * k + j] };
        let sums: Vec<f64> = (0..n)
            .map(|i| row.iter().enumerate().map(|(j, v)| v * of(i, j)).sum())
            .collect();
        store(mem, cell(out, t * n)?, &sums)?;
    }
    Ok(())
}
