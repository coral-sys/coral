//! `coral/expert-choice` over f32 logits: of each row the numbers of the experts with the largest logits, falling, the lower
//! number first where two are equal. The largest logits have the largest softmax, so this is an exact choice. Any row gives
//! different numbers of experts, one with a logit that is not finite too.
use super::ints::store_ints;
use super::words::{cell, floats, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: rows of logits, experts (i64); experts in all, experts a row takes. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (logits, ids, experts, chosen) = (a.ptr(0)?, a.ptr(1)?, a.count(2)?, a.count(3)?);
    if chosen > experts {
        return Err(OutOfRange);
    }
    for t in 0..grid[0] as usize {
        let row = floats(mem, cell(logits, t * experts)?, experts)?;
        let mut order: Vec<usize> = (0..experts).collect();
        // The sort keeps the order of equal ones.
        order.sort_by(|i, j| row[*j].total_cmp(&row[*i]));
        let taken: Vec<i64> = order.iter().take(chosen).map(|i| *i as i64).collect();
        store_ints(mem, ids, t * chosen, &taken)?;
    }
    Ok(())
}
