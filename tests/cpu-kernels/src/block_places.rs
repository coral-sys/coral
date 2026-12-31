//! `coral/block-places`: the position of each place, counted without the padding. A padded place gets 0.
use super::ints::store_ints;
use super::words::{int, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: rows of ids, result rows, both i64; places of a row, padding id. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (ids, out) = (a.ptr(0)?, a.ptr(1)?);
    let (places, pad) = (a.count(2)?, a.scalar(3)? as i64);
    for t in 0..grid[0] as usize {
        let (mut row, mut next) = (vec![0; places], 0);
        for (j, at) in row.iter_mut().enumerate() {
            if int(mem, ids, t * places + j)? != pad {
                *at = next;
                next += 1;
            }
        }
        store_ints(mem, out, t * places, &row)?;
    }
    Ok(())
}
