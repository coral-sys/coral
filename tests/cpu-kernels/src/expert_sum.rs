//! `coral/expert-sum` in f32: the results of the experts a row takes, each times its weight, added.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: weights, the experts' results, result rows; experts a row takes, length of a result. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (weights, results, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (chosen, width) = (a.count(3)?, a.count(4)?);
    for t in 0..grid[0] as usize {
        let mut sum = vec![0.0; width];
        for (j, weight) in floats(mem, cell(weights, t * chosen)?, chosen)?
            .iter()
            .enumerate()
        {
            let result = floats(mem, cell(results, (t * chosen + j) * width)?, width)?;
            sum.iter_mut()
                .zip(result)
                .for_each(|(s, r)| *s += weight * r);
        }
        store(mem, cell(out, t * width)?, &sum)?;
    }
    Ok(())
}
