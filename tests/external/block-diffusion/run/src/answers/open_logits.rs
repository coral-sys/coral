//! `external.block/open-logits` in f32: the logits, and the least of them at every token of a place
//! whose block is not open.
use super::{at, count, ids_at, is_open};
use coral_simulated_driver::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: rows of logits, rows of ids (i64), result rows; places of a row of ids, logits of a
/// row, 1, places of the prompt, tokens, places of a block, mask id. Grid: rows.
pub(super) fn run(
    grid: [u32; 3],
    _: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (places, all) = (count(args, 3)?, count(args, 4)?);
    let (context, tokens, block) = (count(args, 6)?, count(args, 7)?, count(args, 8)?);
    let mask = at(args, 9)? as i64;
    for t in 0..grid[0] as usize {
        let ids = ids_at(mem, at(args, 1)?, t, places)?;
        let bytes = mem.read(at(args, 0)? + (4 * t * all) as u64, 4 * all)?;
        let logits: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect();
        // A row with a number that is none stays one: `unmask` then gives no token.
        let least =
            logits.iter().copied().fold(
                f32::INFINITY,
                |a, x| if x.is_nan() || x < a { x } else { a },
            );
        let row: Vec<u8> = logits
            .iter()
            .enumerate()
            .flat_map(|(k, x)| {
                let open = is_open(&ids[context..], k / tokens, block, mask);
                (if open { *x } else { least }).to_le_bytes()
            })
            .collect();
        mem.write(at(args, 2)? + (t * row.len()) as u64, &row)?;
    }
    Ok(())
}
