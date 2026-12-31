//! Attention without an order: each query of an item sees all rows of it.
use crate::heads::{attend, Heads};
use crate::words::{cell, floats, index, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: queries, keys, values, the first row of each item, its rows (both i32), result; heads, dim, the queries of an item. A score is divided by the root of dim. Grid: items.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (q, k, v, first, many, out) = (
        a.ptr(0)?,
        a.ptr(1)?,
        a.ptr(2)?,
        a.ptr(3)?,
        a.ptr(4)?,
        a.ptr(5)?,
    );
    let (heads, dim, own) = (a.count(6)?, a.count(7)?, a.count(8)?);
    let (width, sizes) = (
        heads * dim,
        Heads {
            heads,
            share: 1,
            dim,
            divisor: dim as u64,
        },
    );
    for i in 0..grid[0] as usize {
        let (from, rows) = (index(mem, first, i)?, index(mem, many, i)?);
        let row = |mem: &DeviceMem, p: u64, t: usize| floats(mem, cell(p, t * width)?, width);
        let places: Vec<_> = (from..from + rows)
            .map(|t| Ok((row(mem, k, t)?, row(mem, v, t)?)))
            .collect::<Result<_, OutOfRange>>()?;
        for t in i * own..(i + 1) * own {
            let seen = attend(&sizes, &row(mem, q, t)?, &places);
            store(mem, cell(out, t * width)?, &seen)?;
        }
    }
    Ok(())
}
