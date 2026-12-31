//! `coral/attention-scaled` in f32, causal, for the rows of several requests whose keys lie in the pages of one store and whose values lie in those of
//! another: each store has its own block table, lengths and query starts ([`Pages::seen`]). A row of no request gets zeros.
use super::heads::{attend, Heads};
use super::pages::Pages;
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: query rows, keys, values, result rows, the keys' block table, lengths and query starts (i32); requests, heads, key heads, dim, table entries
/// a request (`C`), rows a page (`P`), bytes a page, places seen (`window`), the number whose root divides a score; the values' block table, lengths and
/// query starts. The pages of both stores have one size. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (q, keys, values, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?);
    let (heads, kv_heads, dim) = (a.count(8)?, a.count(9)?, a.count(10)?);
    let (of_keys, of_values) = (Pages::of(&a, 4, 7, 11)?, Pages::of(&a, 16, 7, 11)?);
    let (window, divisor) = (a.count(14)?, a.scalar(15)?);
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
        let at = (
            of_keys.seen(mem, t, window)?,
            of_values.seen(mem, t, window)?,
        );
        if at.0.len() != at.1.len() {
            return Err(OutOfRange);
        }
        let kept = |(k, v)| {
            Ok((
                of_keys.row(mem, keys, k, kv_width)?,
                of_values.row(mem, values, v, kv_width)?,
            ))
        };
        let places =
            at.0.into_iter()
                .zip(at.1)
                .map(kept)
                .collect::<Result<Vec<_>, OutOfRange>>()?;
        let row = floats(mem, cell(q, t * width)?, width)?;
        store(mem, cell(out, t * width)?, &attend(&sizes, &row, &places))?;
    }
    Ok(())
}
