//! Attention over pages for rows of which some are computed together: a row sees the last places of its request, and all of its own run.
use crate::heads::{attend, Heads};
use crate::words::{cell, floats, index, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: result rows, query rows, keys, values, block table, lengths, query starts, runs (the tables i32); requests, heads, key heads, dim, table entries a request, rows a page, bytes a page, places
/// seen (0: all), runs a request, the number whose root divides a score. Lengths and runs count from the first page that the request's table lists. A run whose last place is not after its first is none.
/// Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (out, q, keys, values) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?);
    let (table, lens, starts, runs) = (a.ptr(4)?, a.ptr(5)?, a.ptr(6)?, a.ptr(7)?);
    let (requests, heads, kv_heads, dim) = (a.count(8)?, a.count(9)?, a.count(10)?, a.count(11)?);
    let (entries, rows, bytes) = (a.count(12)?, a.count(13)?.max(1), a.scalar(14)?);
    let (window, most, divisor) = (a.count(15)?, a.count(16)?, a.scalar(17)?);
    let (width, kv_width) = (heads * dim, kv_heads * dim);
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
        let mut places = vec![];
        for s in 0..requests {
            let end = index(mem, starts, s + 1)?;
            if !(index(mem, starts, s)?..end).contains(&t) {
                continue;
            }
            let own = (index(mem, lens, s)? + t)
                .checked_sub(end)
                .ok_or(OutOfRange)?;
            let mut high = own + 1;
            for i in 0..most {
                let of = |e: usize| index(mem, runs, 2 * (s * most + i) + e);
                let (first, last) = (of(0)?, of(1)?);
                if first < last && first <= own && own <= last {
                    high = last + 1;
                }
            }
            let low = if window == 0 {
                0
            } else {
                (own + 1).saturating_sub(window)
            };
            for j in low..high {
                let page = index(mem, table, entries * s + j / rows)? as u64;
                let row = |pool: u64| {
                    let page = page
                        .checked_mul(bytes)
                        .and_then(|b| b.checked_add(pool))
                        .ok_or(OutOfRange)?;
                    floats(mem, cell(page, j % rows * kv_width)?, kv_width)
                };
                places.push((row(keys)?, row(values)?));
            }
        }
        let row = floats(mem, cell(q, t * width)?, width)?;
        store(mem, cell(out, t * width)?, &attend(&sizes, &row, &places))?;
    }
    Ok(())
}
