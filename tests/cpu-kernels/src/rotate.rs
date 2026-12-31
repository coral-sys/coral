//! `coral/rotate` in f32: each head turned by its row's angles, number `i` paired with number `i + dim / 2`.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows of heads, cosine rows, sine rows, result rows; heads, dim. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, cosines, sines, y) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?);
    let (heads, dim) = (a.count(4)?, a.count(5)?);
    let (width, half) = (heads.checked_mul(dim).ok_or(OutOfRange)?, dim / 2);
    for t in 0..grid[0] as usize {
        let row = floats(mem, cell(x, t * width)?, width)?;
        let (c, s) = (
            floats(mem, cell(cosines, t * dim)?, dim)?,
            floats(mem, cell(sines, t * dim)?, dim)?,
        );
        let mut turned = Vec::with_capacity(width);
        for h in row.chunks_exact(dim.max(1)) {
            turned.extend((0..dim).map(|i| {
                let pair = if i < half { -h[i + half] } else { h[i - half] };
                h[i] * c[i] + pair * s[i]
            }));
        }
        store(mem, cell(y, t * width)?, &turned)?;
    }
    Ok(())
}
