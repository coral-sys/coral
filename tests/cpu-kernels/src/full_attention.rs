//! `coral/attention` in f32 with a full mask: every place of a row of places sees every other whose mark is not 0.
use super::heads::{attend, Heads};
use super::words::{cell, floats, store, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: queries, keys, values, marks, results; places, heads, key heads, dim. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (q, keys, values, marks, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?, a.ptr(4)?);
    let (places, heads, kv_heads, dim) = (a.count(5)?, a.count(6)?, a.count(7)?, a.count(8)?);
    let (width, kv_width) = (
        heads.checked_mul(dim).ok_or(OutOfRange)?,
        kv_heads.checked_mul(dim).ok_or(OutOfRange)?,
    );
    let share = heads
        .checked_div(kv_heads)
        .filter(|s| *s > 0)
        .ok_or(OutOfRange)?;
    let sizes = Heads {
        heads,
        share,
        dim,
        divisor: dim as u64,
    };
    for t in 0..grid[0] as usize {
        let marked = floats(mem, cell(marks, t * places)?, places)?;
        let seen = (0..places)
            .filter(|j| marked[*j] != 0.0)
            .map(|j| {
                let at = (t * places + j) * kv_width;
                Ok((
                    floats(mem, cell(keys, at)?, kv_width)?,
                    floats(mem, cell(values, at)?, kv_width)?,
                ))
            })
            .collect::<Result<Vec<_>, OutOfRange>>()?;
        for j in 0..places {
            let at = (t * places + j) * width;
            let row = floats(mem, cell(q, at)?, width)?;
            store(mem, cell(out, at)?, &attend(&sizes, &row, &seen))?;
        }
    }
    Ok(())
}
