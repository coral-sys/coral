//! The first half of a layer's experts in f32, from one weight that has each expert's gate matrix and then its up matrix: for each expert a row takes,
//! `silu(gate * row) * (up * row)`, with `silu(x) = x / (1 + exp(-x))`. Zeros for a number that is no expert's.
use super::words::{cell, floats, int, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: the weight, input rows, experts (i64), result rows; experts a row takes, length of a row, numbers inside an expert, experts in all.
/// Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (weight, x, ids, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?);
    let (chosen, width, inner, experts) = (a.count(4)?, a.count(5)?, a.count(6)?, a.count(7)?);
    let both = width
        .checked_mul(inner)
        .and_then(|one| one.checked_mul(2))
        .ok_or(OutOfRange)?;
    for pick in 0..grid[0] as usize * chosen {
        let input = floats(mem, cell(x, pick / chosen * width)?, width)?;
        let row = match usize::try_from(int(mem, ids, pick)?)
            .ok()
            .filter(|id| *id < experts)
        {
            Some(id) => {
                let matrices = floats(mem, cell(weight, id * both)?, both)?;
                let times = |w: &[f64]| w.iter().zip(&input).map(|(p, q)| p * q).sum::<f64>();
                let products: Vec<f64> = matrices.chunks_exact(width.max(1)).map(times).collect();
                let (gate, up) = products.split_at(inner);
                gate.iter()
                    .zip(up)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect()
            }
            None => vec![0.0; inner],
        };
        store(mem, cell(out, pick * inner)?, &row)?;
    }
    Ok(())
}
