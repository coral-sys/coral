//! `external.block/open-marks` in f32: 1 for a place that the others see, else 0.
use super::{at, count, ids_at, is_open};
use coral_simulated_driver::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: rows of ids (i64), result rows; places of a row, padding id, places of the prompt,
/// places of a block, mask id. Grid: rows.
pub(super) fn run(
    grid: [u32; 3],
    _: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (places, context, block) = (count(args, 2)?, count(args, 4)?, count(args, 5)?);
    let (pad, mask) = (at(args, 3)? as i64, at(args, 6)? as i64);
    for t in 0..grid[0] as usize {
        let ids = ids_at(mem, at(args, 0)?, t, places)?;
        let seen = |j: usize| {
            ids[j] != pad && (j < context || is_open(&ids[context..], j - context, block, mask))
        };
        let row: Vec<u8> = (0..places)
            .flat_map(|j| f32::from(u8::from(seen(j))).to_le_bytes())
            .collect();
        mem.write(at(args, 1)? + (t * row.len()) as u64, &row)?;
    }
    Ok(())
}
