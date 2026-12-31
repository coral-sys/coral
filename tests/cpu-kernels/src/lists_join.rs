//! Eight lists of 32-bit numbers in one buffer, one behind the other: what a card sends when four cards that chose experts themselves compare their lists.
use super::words::{cell, Slots};
use crate::device::{ArgKind, DeviceMem, KernelArg, OutOfRange};

/// Arguments, as the H100's `v4_lists_join_i32` takes them: the eight lists, each of which may be null, the result; the numbers of a list. Grid: 1.
pub fn run(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (joined, numbers) = (a.ptr(8)?, a.count(9)?);
    for l in 0..8 {
        // Of a null list nothing is read, and nothing is written in its place.
        if args.get(l).is_some_and(|x| x.kind == ArgKind::Null) {
            continue;
        }
        let list = mem.read(a.ptr(l)?, numbers.checked_mul(4).ok_or(OutOfRange)?)?;
        mem.write(cell(joined, l * numbers)?, &list)?;
    }
    Ok(())
}
