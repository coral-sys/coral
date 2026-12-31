//! The bytes of a picture as one row of numbers for each patch.
use crate::words::{cell, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: the bytes, by channel, row and column; result, by row and column of patches, channel, and row and column in the patch; channels, patches a side, the patch's side, and the three numbers by
/// which byte `p` becomes `(up * p - less) / parts`. Grid: pictures.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (picture, out) = (a.ptr(0)?, a.ptr(1)?);
    let (channels, grid_side, patch) = (a.count(2)?, a.count(3)?, a.count(4)?);
    let (up, less, parts) = (
        a.scalar(5)? as f64,
        a.scalar(6)? as f64,
        a.scalar(7)? as f64,
    );
    let side = grid_side * patch;
    let all = channels * side * side;
    for n in 0..grid[0] as usize {
        let bytes = mem.read(picture + (n * all) as u64, all)?;
        let mut row = Vec::with_capacity(all);
        for (y, x) in (0..grid_side).flat_map(|y| (0..grid_side).map(move |x| (y, x))) {
            for c in 0..channels {
                for (dy, dx) in (0..patch).flat_map(|dy| (0..patch).map(move |dx| (dy, dx))) {
                    let p = bytes[(c * side + y * patch + dy) * side + x * patch + dx];
                    row.push((up * f64::from(p) - less) / parts);
                }
            }
        }
        store(mem, cell(out, n * all)?, &row)?;
    }
    Ok(())
}
