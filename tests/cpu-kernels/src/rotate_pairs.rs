//! `coral/rotate-pairs` in f32: each head's numbers turned two by two, number `2i` with its neighbour `2i + 1`, by angle `i`.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: x, cos rows, sin rows, result rows; heads, length of a head. A row of cos and sin is half a head. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, cos, sin, y) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?);
    let (heads, dim) = (a.count(4)?, a.count(5)?);
    let half = dim / 2;
    for t in 0..grid[0] as usize {
        let (c, s) = (
            floats(mem, cell(cos, t * half)?, half)?,
            floats(mem, cell(sin, t * half)?, half)?,
        );
        for h in 0..heads {
            let at = (t * heads + h) * dim;
            let head = floats(mem, cell(x, at)?, dim)?;
            let turned: Vec<f64> = head
                .chunks_exact(2)
                .zip(c.iter().zip(&s))
                .flat_map(|(p, (c, s))| [p[0] * c - p[1] * s, p[1] * c + p[0] * s])
                .collect();
            store(mem, cell(y, at)?, &turned)?;
        }
    }
    Ok(())
}
