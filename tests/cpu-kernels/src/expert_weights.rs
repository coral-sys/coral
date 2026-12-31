//! `coral/expert-weights` in f32: the softmax of the experts a row takes, times a factor, divided by their sum where the
//! words say so. In a row with a logit that is not finite, taken or not, no weight is a number.
use super::words::{cell, floats, int, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows of logits, experts (i64), weights; experts in all, experts a row takes, whether to divide by their sum
/// (1 or 0), the factor's numerator and denominator. An expert outside the table has the weight 0. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (logits, ids, weights) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (experts, chosen, normalized) = (a.count(3)?, a.count(4)?, a.scalar(5)? != 0);
    let factor = a.scalar(6)? as f64 / a.scalar(7)? as f64;
    for t in 0..grid[0] as usize {
        let row = floats(mem, cell(logits, t * experts)?, experts)?;
        if row.iter().any(|x| !x.is_finite()) {
            store(mem, cell(weights, t * chosen)?, &vec![f64::NAN; chosen])?;
            continue;
        }
        let largest = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let shares: Vec<f64> = row.iter().map(|x| (x - largest).exp()).collect();
        let mut taken = vec![];
        for j in 0..chosen {
            let id = usize::try_from(int(mem, ids, t * chosen + j)?).ok();
            taken.push(id.and_then(|i| shares.get(i)).copied().unwrap_or(0.0));
        }
        let of: f64 = if normalized {
            taken.iter().sum()
        } else {
            shares.iter().sum()
        };
        store(
            mem,
            cell(weights, t * chosen)?,
            &taken.iter().map(|v| factor * v / of).collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}
