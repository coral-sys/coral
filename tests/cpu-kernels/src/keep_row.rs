//! Copies each row of one value into its place in the pages, exactly. Row `t` goes to row `slots[t] % P` of page `slots[t] / P`; a row with a negative
//! slot is kept nowhere.
use super::words::{cell, int, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: rows, the pages, slots (i64); numbers a row, rows a page (`P`), bytes a page. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (from, to, slots, len) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.count(3)?);
    let (page_rows, page_bytes) = (a.count(4)?.max(1), a.scalar(5)?);
    for t in 0..grid[0] as usize {
        let Ok(slot) = usize::try_from(int(mem, slots, t)?) else {
            continue;
        };
        let bytes = mem.read(cell(from, t * len)?, len.checked_mul(4).ok_or(OutOfRange)?)?;
        let page = page_bytes
            .checked_mul((slot / page_rows) as u64)
            .and_then(|b| b.checked_add(to))
            .ok_or(OutOfRange)?;
        mem.write(cell(page, slot % page_rows * len)?, &bytes)?;
    }
    Ok(())
}
