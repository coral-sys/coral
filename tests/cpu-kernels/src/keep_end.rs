//! Copies the rows of one value whose place is the last of a block of `k` into the pages, exactly, one row a block. A row with slot `slots[t]` is at place `slots[t] % P` of page
//! `slots[t] / P`, and its block has row `slots[t] % P / k` of that page. A row with a negative slot is kept nowhere.
use super::words::{cell, int, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: rows, the pages, slots (i64); numbers a row, places a page (`P`, a multiple of `k`), bytes a page, `k`. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (from, to, slots, len) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.count(3)?);
    let (places, page_bytes, k) = (a.count(4)?.max(1), a.scalar(5)?, a.count(6)?.max(1));
    for t in 0..grid[0] as usize {
        let Some(slot) = usize::try_from(int(mem, slots, t)?)
            .ok()
            .filter(|slot| slot % places % k == k - 1)
        else {
            continue;
        };
        let bytes = mem.read(cell(from, t * len)?, len.checked_mul(4).ok_or(OutOfRange)?)?;
        let page = page_bytes
            .checked_mul((slot / places) as u64)
            .and_then(|b| b.checked_add(to))
            .ok_or(OutOfRange)?;
        mem.write(cell(page, slot % places / k * len)?, &bytes)?;
    }
    Ok(())
}
