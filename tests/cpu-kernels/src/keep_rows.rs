//! Copies each row's keys and values into its place in the pages, exactly. Row `t` goes to row `slots[t] % P` of page
//! `slots[t] / P`; a row with a negative slot is kept nowhere. A key row and a value row may differ in length.
use super::words::{cell, int, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// Arguments: key rows, value rows, the pages' keys, the pages' values, slots (i64); numbers a key row, numbers a value row,
/// rows a page (`P`), bytes a page. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (from, to, slots) = ([a.ptr(0)?, a.ptr(1)?], [a.ptr(2)?, a.ptr(3)?], a.ptr(4)?);
    let lens = [a.count(5)?, a.count(6)?];
    let (page_rows, page_bytes) = (a.count(7)?.max(1), a.scalar(8)?);
    for t in 0..grid[0] as usize {
        let Ok(slot) = usize::try_from(int(mem, slots, t)?) else {
            continue;
        };
        for ((from, to), len) in from.into_iter().zip(to).zip(lens) {
            let bytes = mem.read(cell(from, t * len)?, len.checked_mul(4).ok_or(OutOfRange)?)?;
            let page = page_bytes
                .checked_mul((slot / page_rows) as u64)
                .and_then(|b| b.checked_add(to))
                .ok_or(OutOfRange)?;
            mem.write(cell(page, slot % page_rows * len)?, &bytes)?;
        }
    }
    Ok(())
}
