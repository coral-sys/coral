//! `coral/block-ids`: the prompt's ids, padded on the left, then the block the round before left, or a block of masks.
use super::ints::store_ints;
use super::words::{int, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: the prompt tokens, the block of the round before, result rows, all i64; prompt tokens there are, rounds before
/// (0 or 1), context, block, mask id, padding id. With no round before, it reads nothing at the second address. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (prompt, before, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (words, rounds, context, block) = (a.count(3)?, a.count(4)?, a.count(5)?, a.count(6)?);
    let (mask, pad) = (a.scalar(7)? as i64, a.scalar(8)? as i64);
    let unused = context
        .checked_sub(words)
        .filter(|_| words > 0)
        .ok_or(OutOfRange)?;
    // One request a launch: its words are the ones at the first address.
    for t in 0..grid[0] as usize {
        let mut ids = vec![pad; unused];
        for j in 0..words {
            ids.push(int(mem, prompt, j)?);
        }
        for j in 0..block {
            ids.push(if rounds == 0 {
                mask
            } else {
                int(mem, before, t * block + j)?
            });
        }
        store_ints(mem, out, t * (context + block), &ids)?;
    }
    Ok(())
}
