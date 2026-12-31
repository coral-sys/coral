//! How many blocks of `k` tokens each row's request has closed, the row's own token counted: what a read of closed blocks takes as its length.
use super::words::{cell, index, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: query starts, lengths, results (all i32); requests, `k`. Row `t` of request `s`, `starts[s] <= t < starts[s + 1]`, is at place
/// `lens[s] - starts[s + 1] + t`, so it gets that place and one, over `k`, rounded down. A row of no request gets 0. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (starts, lens, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (requests, k) = (a.count(3)?, a.count(4)?);
    if k == 0 {
        return Err(OutOfRange);
    }
    for t in 0..grid[0] as usize {
        let mut closed = 0;
        for s in 0..requests {
            let end = index(mem, starts, s + 1)?;
            if (index(mem, starts, s)?..end).contains(&t) {
                closed = (index(mem, lens, s)? + t + 1)
                    .checked_sub(end)
                    .ok_or(OutOfRange)?
                    / k;
            }
        }
        let word = i32::try_from(closed).map_err(|_| OutOfRange)?;
        mem.write(cell(out, t)?, &word.to_le_bytes())?;
    }
    Ok(())
}
