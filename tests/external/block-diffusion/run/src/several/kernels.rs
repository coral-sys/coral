//! What runs behind the contracts of this model's own kernels.
use coral_simulated_driver::device::{DeviceMem, KernelArg, OutOfRange};

pub(super) fn at(args: &[KernelArg], i: usize) -> Result<u64, OutOfRange> {
    args.get(i).map(|a| a.word).ok_or(OutOfRange)
}

pub(super) fn count(args: &[KernelArg], i: usize) -> Result<usize, OutOfRange> {
    usize::try_from(at(args, i)?).map_err(|_| OutOfRange)
}

/// Entry `i` of a table of 32-bit numbers.
pub(super) fn entry(mem: &DeviceMem, table: u64, i: usize) -> Result<usize, OutOfRange> {
    let b = mem.read(table + 4 * i as u64, 4)?;
    let n = i32::from_le_bytes(b[..4].try_into().map_err(|_| OutOfRange)?);
    usize::try_from(n).map_err(|_| OutOfRange)
}

/// The bytes of each row that the request of row `t` had before it. `tables`: the argument with the
/// pages, before those with the block table, the lengths and the starts; `sizes`: that with the
/// requests, before those with the numbers of a row, the entries of a request, the rows and the
/// bytes of a page. A number has 4 bytes. `None`: the row is nobody's.
fn earlier(
    args: &[KernelArg],
    mem: &DeviceMem,
    [tables, sizes]: [usize; 2],
    t: usize,
) -> Result<Option<Vec<Vec<u8>>>, OutOfRange> {
    let (pool, table) = (at(args, tables)?, at(args, tables + 1)?);
    let (lens, starts) = (at(args, tables + 2)?, at(args, tables + 3)?);
    let (requests, len) = (count(args, sizes)?, count(args, sizes + 1)?);
    let (entries, rows) = (count(args, sizes + 2)?, count(args, sizes + 3)?.max(1));
    let bytes = count(args, sizes + 4)?;
    for s in 0..requests {
        let end = entry(mem, starts, s + 1)?;
        if !(entry(mem, starts, s)?..end).contains(&t) {
            continue;
        }
        let before = (entry(mem, lens, s)? + t).checked_sub(end);
        let row = |j: usize| {
            let page = entry(mem, table, entries * s + j / rows)?;
            mem.read(pool + (page * bytes + j % rows * 4 * len) as u64, 4 * len)
        };
        return (0..before.ok_or(OutOfRange)?)
            .map(row)
            .collect::<Result<_, _>>()
            .map(Some);
    }
    Ok(None)
}

/// Arguments: the pages with words, the block table, the lengths, the starts; the answers, the unit
/// of each row, whether it has one; the ids. Then the requests, 1, the entries of a request, the
/// rows and the bytes of a page; the places of the prompt and of the answer, the mask's id and the
/// padding's. Grid: rows. A row that is nobody's gets a round without a prompt.
pub(super) fn ids(
    grid: [u32; 3],
    _: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (context, answer) = (count(args, 13)?, count(args, 14)?);
    let (mask, pad) = (at(args, 15)? as i64, at(args, 16)? as i64);
    let mut all = vec![];
    for t in 0..grid[0] as usize {
        let prompt = earlier(args, mem, [0, 8], t)?;
        let live = prompt.is_some();
        let prompt = prompt.unwrap_or_default();
        let unused = context.checked_sub(prompt.len()).ok_or(OutOfRange)?;
        all.extend(vec![pad; unused]);
        for w in prompt {
            let w = w[..4].try_into().map_err(|_| OutOfRange)?;
            all.push(i64::from(i32::from_le_bytes(w)));
        }
        if live && entry(mem, at(args, 6)?, t)? == 1 {
            let unit = entry(mem, at(args, 5)?, t)?;
            let from = at(args, 4)? + (8 * answer * unit) as u64;
            all.extend(crate::words(&mem.read(from, 8 * answer)?));
        } else {
            all.extend(vec![mask; answer]);
        }
    }
    let bytes: Vec<u8> = all.iter().flat_map(|x| x.to_le_bytes()).collect();
    mem.write(at(args, 7)?, &bytes)
}

/// Arguments: a row for each place; the pages with rows, the block table, the lengths, the starts;
/// the result. Then the requests, the numbers of a row, the entries of a request, the rows and the
/// bytes of a page; the places of the prompt and of the answer, and the numbers of a row. Grid:
/// rows.
pub(super) fn kept_rows(
    grid: [u32; 3],
    _: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (context, answer, width) = (count(args, 11)?, count(args, 12)?, count(args, 13)?);
    let bytes = 4 * (context + answer) * width;
    for t in 0..grid[0] as usize {
        let mut rows = mem.read(at(args, 0)? + (t * bytes) as u64, bytes)?;
        let kept = earlier(args, mem, [1, 6], t)?.unwrap_or_default().concat();
        let end = 4 * context * width;
        let first = end.checked_sub(kept.len()).ok_or(OutOfRange)?;
        rows[first..end].copy_from_slice(&kept);
        mem.write(at(args, 5)? + (t * bytes) as u64, &rows)?;
    }
    Ok(())
}

/// Arguments: the answers as they were made, the store, the unit of each row; the places of an
/// answer. Grid: rows. Unit 0 is nobody's.
pub(super) fn keep_answer(
    grid: [u32; 3],
    _: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let bytes = 8 * count(args, 3)?;
    for t in 0..grid[0] as usize {
        let unit = entry(mem, at(args, 2)?, t)?;
        if unit > 0 {
            let made = mem.read(at(args, 0)? + (t * bytes) as u64, bytes)?;
            mem.write(at(args, 1)? + (unit * bytes) as u64, &made)?;
        }
    }
    Ok(())
}
