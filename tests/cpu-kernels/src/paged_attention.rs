//! `coral/attention` and `coral/attention-scaled` in f32, causal, for the rows of several requests whose keys and values lie in
//! pages ([`Pages::seen`]). A row of no request gets zeros.
use super::heads::{attend, Heads};
use super::pages::Pages;
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: query rows, keys, values, result rows, block table, lengths, query starts (the tables i32); requests, heads,
/// key heads, dim, table entries a request (`C`), rows a page (`P`), bytes a page, places seen (`window`), the number
/// whose root divides a score. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (q, keys, values, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?);
    let (heads, kv_heads, dim) = (a.count(8)?, a.count(9)?, a.count(10)?);
    let (pages, window, divisor) = (Pages::of(&a, 4, 7, 11)?, a.count(14)?, a.scalar(15)?);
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
    for t in 0..grid[0] as usize {
        let kept = |at| {
            Ok((
                pages.row(mem, keys, at, kv_width)?,
                pages.row(mem, values, at, kv_width)?,
            ))
        };
        let places = pages
            .seen(mem, t, window)?
            .into_iter()
            .map(kept)
            .collect::<Result<Vec<_>, OutOfRange>>()?;
        let row = floats(mem, cell(q, t * width)?, width)?;
        store(mem, cell(out, t * width)?, &attend(&sizes, &row, &places))?;
    }
    Ok(())
}
