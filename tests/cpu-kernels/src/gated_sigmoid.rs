//! `coral/gated-sigmoid` in f32: `up / (1 + exp(-gate))`, each gate for `each` numbers of the row, one after another.
use super::words::{cell, floats, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: gate rows, up rows, result rows; gates a row, numbers a gate. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (gate, up, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (gates, each) = (a.count(3)?, a.count(4)?);
    if each == 0 {
        return Err(OutOfRange);
    }
    let len = gates.checked_mul(each).ok_or(OutOfRange)?;
    let times = |a: usize, b: usize| a.checked_mul(b).ok_or(OutOfRange);
    // Every row is looked up before the first write, so a launch that is refused has written nothing.
    let mut done = vec![];
    for t in 0..grid[0] as usize {
        let (g, u) = (
            floats(mem, cell(gate, times(t, gates)?)?, gates)?,
            floats(mem, cell(up, times(t, len)?)?, len)?,
        );
        let result = cell(out, times(t, len)?)?;
        floats(mem, result, len)?;
        let row: Vec<f64> = g
            .iter()
            .zip(u.chunks(each))
            .flat_map(|(g, u)| u.iter().map(move |u| u / (1.0 + (-g).exp())))
            .collect();
        done.push((result, row));
    }
    done.into_iter()
        .try_for_each(|(result, row)| store(mem, result, &row))
}
