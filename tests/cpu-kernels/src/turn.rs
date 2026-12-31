//! `coral/turn-cos` and `coral/turn-sin` in f32: the cosines, or the sines, of each row's place times each frequency.
use super::words::{cell, floats, number, store, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: places, frequencies, result rows; frequencies in number, bytes of a place (4 or 8, signed), 1 for the sines.
/// Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (places, frequencies, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (half, bytes, sine) = (a.count(3)?, a.scalar(4)?, a.scalar(5)? == 1);
    let frequencies = floats(mem, frequencies, half)?;
    for t in 0..grid[0] as usize {
        let place = number(mem, places, t, bytes)? as f64;
        let of = |f: &f64| {
            if sine {
                (place * f).sin()
            } else {
                (place * f).cos()
            }
        };
        store(
            mem,
            cell(out, t * half)?,
            &frequencies.iter().map(of).collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}
