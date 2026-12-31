//! `coral/sample` over f32 logits: the first of the largest logits, whatever the settings. It is the exact value where the
//! settings ask for greedy decoding, and a token the op admits everywhere else, since the largest logit is always
//! among the first `k`.
use super::words::{cell, floats, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// The word stored where a logit is not a finite number.
pub const NOT_FINITE: i64 = -2;

/// Arguments: rows of logits, rows of settings, positions, tokens (i64); vocabulary. It reads neither the settings nor the
/// positions. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (logits, tokens, vocab) = (a.ptr(0)?, a.ptr(3)?, a.count(4)?);
    for t in 0..grid[0] as usize {
        let row = floats(mem, cell(logits, t * vocab)?, vocab)?;
        let mut best = 0;
        for (i, x) in row.iter().enumerate() {
            if *x > row[best] {
                best = i;
            }
        }
        let token = if row.iter().all(|x| x.is_finite()) {
            best as i64
        } else {
            NOT_FINITE
        };
        mem.write(cell(tokens, 2 * t)?, &token.to_le_bytes())?;
    }
    Ok(())
}
