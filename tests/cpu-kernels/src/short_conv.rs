//! One step of the short convolution in f32, for one row of each of several requests. For each channel the result is `silu` of the
//! weighted sum of its last inputs, the row's own the newest. A request keeps the input rows before its own, the oldest first, in a row of a
//! store: the step reads row `from[r]` and writes to row `to[r]` the same inputs without the oldest and with the row's, bit for bit.
//!
//! A request without a state (`started[r]` is 0) starts from zeros and its row `from[r]` is not read. A request whose `to[r]` is 0 is no
//! request: row 0 belongs to nobody, and nothing is written for it.
use super::words::{cell, floats, number, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// One row: `old` are the kept inputs, the oldest first, and `new` the row's own. The inputs that stay after it, and its result.
pub(super) fn step(
    old: &[f64],
    new: &[f64],
    weights: &[f64],
    (dim, taps): (usize, usize),
) -> (Vec<f64>, Vec<f64>) {
    // The inputs by row, the oldest first: number `c` of each row is channel `c`'s.
    let inputs = [old, new].concat();
    let sum = |c: usize| -> f64 {
        (0..=taps)
            .map(|i| inputs[i * dim + c] * weights[c * (taps + 1) + i])
            .sum()
    };
    let y = (0..dim).map(|c| sum(c) / (1.0 + (-sum(c)).exp())).collect();
    (inputs[dim..].to_vec(), y)
}

/// Arguments: input rows; weights, one more than the kept inputs for each channel, the oldest input's first; the store; the tables `from`, `to` and
/// `started`, i32; result rows. Then channels, kept inputs a channel. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, weights, kept) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (from, to, started, out) = (a.ptr(3)?, a.ptr(4)?, a.ptr(5)?, a.ptr(6)?);
    let (dim, taps) = (a.count(7)?, a.count(8)?);
    let times = |a: usize, b: usize| a.checked_mul(b).ok_or(OutOfRange);
    let state = times(dim, taps)?;
    let weights = floats(
        mem,
        weights,
        times(dim, taps.checked_add(1).ok_or(OutOfRange)?)?,
    )?;
    // Every read is made, and every row that will be written looked up, before the first write: a store row may be read by one request and written
    // by another, and a launch that is refused has written nothing.
    let mut done = vec![];
    for r in 0..grid[0] as usize {
        let word = |table| usize::try_from(number(mem, table, r, 4)?).map_err(|_| OutOfRange);
        let write = word(to)?;
        if write == 0 {
            continue;
        }
        let old = match word(started)? {
            0 => vec![0.0; state],
            _ => floats(mem, cell(kept, times(word(from)?, state)?)?, state)?,
        };
        let (row, result) = (
            cell(kept, times(write, state)?)?,
            cell(out, times(r, dim)?)?,
        );
        floats(mem, row, state)?;
        floats(mem, result, dim)?;
        let new = floats(mem, cell(x, times(r, dim)?)?, dim)?;
        let (last, y) = step(&old, &new, &weights, (dim, taps));
        done.push((row, last, result, y));
    }
    for (row, last, result, y) in done {
        store(mem, row, &last)?;
        store(mem, result, &y)?;
    }
    Ok(())
}
