//! The two products of a layer's experts in f32, from a weight that has each expert's gate matrix and then its up matrix: for each expert a row takes,
//! `gate * row` and `up * row`. Zeros in both for an expert whose matrices this device does not have.
use super::words::{cell, floats, int, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: the weight, input rows, experts (i64), the gates' result rows, the ups'; experts a row takes, length of a row, numbers inside an
/// expert, the first expert of the weight, experts in it. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (weight, x, ids, results) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, [a.ptr(3)?, a.ptr(4)?]);
    let (chosen, width, inner, first, count) = (
        a.count(5)?,
        a.count(6)?,
        a.count(7)?,
        a.count(8)?,
        a.count(9)?,
    );
    let one = width.checked_mul(inner).ok_or(OutOfRange)?;
    for pick in 0..grid[0] as usize * chosen {
        let input = floats(mem, cell(x, pick / chosen * width)?, width)?;
        let id = usize::try_from(int(mem, ids, pick)?).ok();
        let at = id
            .and_then(|id| id.checked_sub(first))
            .filter(|at| *at < count);
        for (half, out) in results.into_iter().enumerate() {
            let row = match at {
                Some(at) => {
                    let matrix = floats(mem, cell(weight, (2 * at + half) * one)?, one)?;
                    matrix
                        .chunks_exact(width.max(1))
                        .map(|w| w.iter().zip(&input).map(|(p, q)| p * q).sum())
                        .collect()
                }
                None => vec![0.0; inner],
            };
            store(mem, cell(out, pick * inner)?, &row)?;
        }
    }
    Ok(())
}
