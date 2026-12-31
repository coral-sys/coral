//! How many numbers of the other cards' lists are not the first card's, in the rows that a request has.
use super::words::{cell, index, number, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments, as the H100's `v4_lists_unlike_i32` takes them: the gathered lists, card behind card, of each its layers, of each its rows; where the requests' rows start; the count; requests, cards,
/// layers, rows, numbers a row. The rows at the start behind the last request and later are not looked at. Grid: 1.
pub fn run(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (lists, starts, unlike) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (requests, cards, layers) = (a.count(3)?, a.count(4)?, a.count(5)?);
    let (rows, top_k) = (a.count(6)?, a.count(7)?);
    let live = index(mem, starts, requests)?.min(rows);
    let mut count = 0i32;
    for (c, l) in (1..cards).flat_map(|c| (0..layers).map(move |l| (c, l))) {
        for i in 0..live * top_k {
            let at = l * rows * top_k + i;
            let other = number(mem, lists, c * layers * rows * top_k + at, 4)?;
            count += i32::from(other != number(mem, lists, at, 4)?);
        }
    }
    mem.write(cell(unlike, 0)?, &count.to_le_bytes())
}
