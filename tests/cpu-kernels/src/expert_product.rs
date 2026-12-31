//! `coral/expert-product` in f32: for each expert a row takes, that expert's matrix times the row, or times the expert's own
//! row; zeros for an expert whose matrix this device does not have.
use super::words::{cell, floats, int, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: input rows, experts (i64), the parts of the table (one address a part, each with the matrices of the next few
/// experts, `out` rows of `in`), result rows; experts a row takes, in, out, whether each of them has an input row of its own
/// (1 or 0), the first expert of the table, experts in a part. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let parts = args.len().checked_sub(9).ok_or(OutOfRange)?;
    let (x, ids, y) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2 + parts)?);
    let table = (0..parts)
        .map(|p| a.ptr(2 + p))
        .collect::<Result<Vec<u64>, _>>()?;
    let word = |i: usize| a.count(3 + parts + i);
    let (chosen, inner, out, own, first) = (word(0)?, word(1)?, word(2)?, word(3)? != 0, word(4)?);
    let each = word(5)?;
    let one = inner.checked_mul(out).ok_or(OutOfRange)?;
    for pick in 0..grid[0] as usize * chosen {
        let id = usize::try_from(int(mem, ids, pick)?).ok();
        let at = id.and_then(|id| id.checked_sub(first));
        let row = match at.and_then(|at| Some((table.get(at.checked_div(each)?)?, at % each))) {
            Some((part, block)) => {
                let from = if own { pick } else { pick / chosen };
                let input = floats(mem, cell(x, from * inner)?, inner)?;
                let matrix = floats(mem, cell(*part, block * one)?, one)?;
                matrix
                    .chunks_exact(inner.max(1))
                    .map(|w| w.iter().zip(&input).map(|(p, q)| p * q).sum())
                    .collect()
            }
            None => vec![0.0; out],
        };
        store(mem, cell(y, pick * out)?, &row)?;
    }
    Ok(())
}
