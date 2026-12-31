//! The attention over pages (`paged_attention.rs`) from a request's first row on: what stands in the pages in front of it is not read. It is for a network whose kept rows are not all of its request's own text.
use super::heads::{attend, Heads};
use super::pages::Pages;
use super::words::{cell, floats, index, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: query rows, keys, values, result rows, block table, lengths, query starts, first rows (the tables i32); requests, heads, key heads, dim, table entries a request, rows a page, bytes a page, places seen, which is 0 here,
/// and the number whose root divides a score. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (q, keys, values, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?);
    let (starts, first, requests) = (a.ptr(6)?, a.ptr(7)?, a.count(8)?);
    let (heads, kv_heads, dim) = (a.count(9)?, a.count(10)?, a.count(11)?);
    let (pages, window, divisor) = (Pages::of(&a, 4, 8, 12)?, a.count(15)?, a.scalar(16)?);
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
        divisor,
    };
    if window != 0 {
        return Err(OutOfRange);
    }
    for t in 0..grid[0] as usize {
        let mut skipped = 0;
        for s in 0..requests {
            if (index(mem, starts, s)?..index(mem, starts, s + 1)?).contains(&t) {
                skipped = index(mem, first, s)?;
            }
        }
        let kept = |at| {
            Ok((
                pages.row(mem, keys, at, kv_width)?,
                pages.row(mem, values, at, kv_width)?,
            ))
        };
        let places = pages
            .seen(mem, t, window)?
            .into_iter()
            .skip(skipped)
            .map(kept);
        let places = places.collect::<Result<Vec<_>, OutOfRange>>()?;
        let row = floats(mem, cell(q, t * width)?, width)?;
        store(mem, cell(out, t * width)?, &attend(&sizes, &row, &places))?;
    }
    Ok(())
}
