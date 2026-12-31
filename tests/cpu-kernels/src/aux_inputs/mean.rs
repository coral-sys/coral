//! The mean of each square of a picture's patches.
use crate::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: a row for each patch, by row and column; result, a row for each square; squares a side, patches of a square's side, numbers of a row. Grid: pictures.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, out) = (a.ptr(0)?, a.ptr(1)?);
    let (side, block, width) = (a.count(2)?, a.count(3)?, a.count(4)?);
    let patches = side * block * side * block;
    for n in 0..grid[0] as usize {
        let all = floats(mem, cell(x, n * patches * width)?, patches * width)?;
        let mut rows = Vec::with_capacity(side * side * width);
        for (y, c, e) in
            (0..side * side * width).map(|i| (i / width / side, i / width % side, i % width))
        {
            let at = |dy: usize, dx: usize| {
                ((y * block + dy) * side * block + c * block + dx) * width + e
            };
            let sum: f64 = (0..block * block)
                .map(|d| all[at(d / block, d % block)])
                .sum();
            rows.push(sum / (block * block) as f64);
        }
        store(mem, cell(out, n * side * side * width)?, &rows)?;
    }
    Ok(())
}
