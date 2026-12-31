//! The gated delta rule over a prompt's rows ([`super::runs`]): each row as [`super::gated_delta`] has it, on what the row before it left.
use super::gated_delta::Rule;
use super::runs::Runs;
use super::words::Slots;
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: the first ten are [`super::gated_delta`]'s, then the tables `starts` and `cut`. Then key heads, value heads, `k`, `v`, epsilon's two words, and the requests that the tables have room for. Grid: rows.
pub fn run(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let rows = [a.ptr(0)?, a.ptr(1)?, a.ptr(2)?];
    let rule = Rule::of(&a, 12, mem)?;
    let runs = Runs {
        store: a.ptr(5)?,
        from: a.ptr(6)?,
        to: a.ptr(7)?,
        started: a.ptr(8)?,
        starts: a.ptr(10)?,
        cut: a.ptr(11)?,
        requests: a.count(18)?,
        state: rule.state(),
    };
    runs.run(mem, (a.ptr(9)?, rule.values()), |mem, t, kept| {
        rule.step(mem, rows, t, kept)
    })
}
