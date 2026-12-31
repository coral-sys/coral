//! `coral/feed-word`: the token each row computes on, `last[src[t]]` where `has[t]` is 1 and `leaf[t]` elsewhere, or 0 for a word outside
//! the vocabulary.
use super::words::{cell, index, int, number, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: the leaf's tokens (i32), the tokens the last sampler wrote (i64), results (i64), `has` and `src` (i32); vocabulary. It
/// loads neither `src` nor a kept token for a row where `has` is not 1. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (leaf, last, out, has, src) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?, a.ptr(4)?);
    let vocab = a.scalar(5)?;
    for t in 0..grid[0] as usize {
        let word = match number(mem, has, t, 4)? {
            1 => int(mem, last, index(mem, src, t)?)?,
            _ => number(mem, leaf, t, 4)?,
        };
        let word = if u64::try_from(word).is_ok_and(|w| w < vocab) {
            word
        } else {
            0
        };
        mem.write(cell(out, 2 * t)?, &word.to_le_bytes())?;
    }
    Ok(())
}
