//! The short convolution over a prompt's rows ([`super::runs`]): each row as [`super::short_conv`] has it, on what the row before it left.
use super::runs::Runs;
use super::short_conv::step;
use super::words::{cell, floats, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: input rows; weights; the store; the tables `from`, `to` and `started`; result rows; the tables `starts` and `cut`. Then channels, kept inputs a channel, and the requests that the
/// tables have room for. Grid: rows.
pub fn run(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (x, dim, taps) = (a.ptr(0)?, a.count(9)?, a.count(10)?);
    let times = |a: usize, b: usize| a.checked_mul(b).ok_or(OutOfRange);
    let state = times(dim, taps)?;
    let weights = floats(
        mem,
        a.ptr(1)?,
        times(dim, taps.checked_add(1).ok_or(OutOfRange)?)?,
    )?;
    let runs = Runs {
        store: a.ptr(2)?,
        from: a.ptr(3)?,
        to: a.ptr(4)?,
        started: a.ptr(5)?,
        starts: a.ptr(7)?,
        cut: a.ptr(8)?,
        requests: a.count(11)?,
        state,
    };
    runs.run(mem, (a.ptr(6)?, dim), |mem, t, kept| {
        let new = floats(mem, cell(x, times(t, dim)?)?, dim)?;
        let (last, y) = step(kept, &new, &weights, (dim, taps));
        *kept = last;
        Ok(y)
    })
}
