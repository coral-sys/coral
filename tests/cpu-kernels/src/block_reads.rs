//! The operators of `coral-operator-values` that read what earlier places left in pages, in f32: the entry of a block, and
//! attention over the last rows and entries, and the choice among them.
use super::pages::{row_in, Pages};
use super::words::{cell, floats, index, store, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};
use coral_operator_values::{value, Rows};

/// Of an input with one row a block: the closed blocks of each row, the places of a block, and the block table and the bytes of a page of its store.
type Ends = (u64, usize, u64, u64);

/// Arguments: result rows, block table, lengths, query starts (the tables i32); requests, table entries a request, rows a page, bytes a page; how many
/// inputs there are; how many of its last places a row reads, 0 for all; and for each input its address, how it lies (0: a row of its numbers a row, 1: the same for all, 2: kept, a row a place in pages; 3: kept, a row for each `k` places) and its
/// length, and after a 3 the closed blocks of each row (i32), `k`, and the block table and the bytes of a page of the store that has them; the length of a result; the operator (0: entry, 1: attention, 2: the choice of the index, 3: that of a part) and its words. A row of no request gets zeros. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (out, inputs) = (a.ptr(0)?, a.count(8)?);
    let pages = Pages::of(&a, 1, 4, 5)?;
    let starts = a.ptr(3)?;
    let (requests, entries, rows) = (a.count(4)?, a.count(5)?, a.count(6)?.max(1));
    let window = a.count(9)?;
    let (mut sizes, mut at) = (vec![], 10);
    for _ in 0..inputs {
        let (p, kind, n) = (a.ptr(at)?, a.scalar(at + 1)?, a.count(at + 2)?);
        let own = |at: usize| -> Result<Ends, OutOfRange> {
            Ok((
                a.ptr(at)?,
                a.count(at + 1)?.max(1),
                a.ptr(at + 2)?,
                a.scalar(at + 3)?,
            ))
        };
        let blocks = if kind == 3 { Some(own(at + 3)?) } else { None };
        at += if kind == 3 { 7 } else { 3 };
        sizes.push((p, kind, n, blocks));
    }
    let (len, which) = (a.count(at)?, a.scalar(at + 1)?);
    let id = IDS.get(which as usize).ok_or(OutOfRange)?;
    let words = (at + 2..args.len())
        .map(|i| a.scalar(i))
        .collect::<Result<Vec<_>, _>>()?;
    for t in 0..grid[0] as usize {
        let places = pages.seen(mem, t, window)?;
        if places.is_empty() {
            store(mem, cell(out, t * len)?, &vec![0.0; len])?;
            continue;
        }
        // The request that has the row: there is one, since the row sees a place.
        let holds = |s: &usize| -> Result<bool, OutOfRange> {
            Ok((index(mem, starts, *s)?..index(mem, starts, s + 1)?).contains(&t))
        };
        let request = (0..requests)
            .find(|s| holds(s).unwrap_or(false))
            .ok_or(OutOfRange)?;
        let input = |(p, kind, n, blocks): &(u64, u64, usize, Option<Ends>)| -> Result<Vec<Vec<f64>>, OutOfRange> {
            match kind {
                0 => Ok(vec![floats(mem, cell(*p, t * n)?, *n)?]),
                1 => Ok(vec![floats(mem, *p, *n)?]),
                3 => {
                    let (closed, k, table, bytes) = blocks.ok_or(OutOfRange)?;
                    // Block `j` is row `j % R` of page `table[C s + j / R]`, for `R` blocks a page. The count is taken as it stands: a wrong one reads on, as a kernel of a GPU
                    // would, into a page that another request may own by now.
                    let row = |j: usize| -> Result<Vec<f64>, OutOfRange> {
                        let page = index(mem, table, entries * request + j / (rows / k))? as u64;
                        row_in(mem, *p, bytes, (page, j % (rows / k)), *n)
                    };
                    (0..index(mem, closed, t)?).map(row).collect()
                }
                2 => places.iter().map(|at| pages.row(mem, *p, *at, *n)).collect(),
                _ => Err(OutOfRange),
            }
        };
        let ins = sizes.iter().map(input).collect::<Result<Vec<_>, _>>()?;
        let ins: Vec<Rows> = ins
            .iter()
            .map(|rows| rows.iter().map(|r| &r[..]).collect())
            .collect();
        let row = value(id, &words, &ins)
            .filter(|r| r.len() == len)
            .ok_or(OutOfRange)?;
        store(mem, cell(out, t * len)?, &row)?;
    }
    Ok(())
}

/// The operators, by their numbers.
const IDS: [&str; 7] = [
    "coral/block-entry",
    "coral/attend-blocks",
    "coral/block-choice",
    "coral/block-choice-part",
    "coral/block-scores",
    "coral/attend-taken-blocks",
    "coral/entries-of-part",
];
