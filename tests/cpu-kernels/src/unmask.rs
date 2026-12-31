//! `coral/unmask` over f32 logits. A place's token is the first of its largest logits, the mask left out. The masked place
//! whose token has the largest logit is filled first, the first such place on a tie, until the round's number of places is
//! filled: the first number of the schedule above what was filled when the round began.
use super::ints::{store_ints, NOT_FINITE};
use super::words::{cell, floats, int, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: rows of logits, rows of ids (i64), result rows (i64); numbers in a row of ids, block, vocabulary, mask id,
/// then the schedule. The block is the end of a row of ids. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (logits, ids, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?);
    let (places, block, vocab, mask) = (a.count(3)?, a.count(4)?, a.count(5)?, a.count(6)?);
    let schedule = (7..args.len())
        .map(|i| a.count(i))
        .collect::<Result<Vec<_>, _>>()?;
    let first = places.checked_sub(block).ok_or(OutOfRange)?;
    for t in 0..grid[0] as usize {
        let rows = floats(mem, cell(logits, t * block * vocab)?, block * vocab)?;
        let mut row = (0..block)
            .map(|j| int(mem, ids, t * places + first + j))
            .collect::<Result<Vec<_>, _>>()?;
        if rows.iter().all(|x| x.is_finite()) {
            fill(&rows, &mut row, vocab, mask, &schedule);
        } else {
            row.fill(NOT_FINITE);
        }
        store_ints(mem, out, t * block, &row)?;
    }
    Ok(())
}

/// Fills places of `row`, given the logits of each place, `vocab` a place.
fn fill(logits: &[f64], row: &mut [i64], vocab: usize, mask: usize, schedule: &[usize]) {
    // Each place's token with its logit.
    let tops: Vec<(usize, f64)> = logits
        .chunks_exact(vocab.max(1))
        .map(|l| {
            let mut best: Option<(usize, f64)> = None;
            for (x, v) in l.iter().enumerate() {
                if x != mask && best.is_none_or(|(_, b)| *v > b) {
                    best = Some((x, *v));
                }
            }
            best.unwrap_or((mask, f64::NEG_INFINITY))
        })
        .collect();
    let mut filled = row.iter().filter(|x| **x != mask as i64).count();
    let goal = schedule
        .iter()
        .copied()
        .find(|n| *n > filled)
        .unwrap_or(filled);
    while filled < goal {
        let mut next: Option<usize> = None;
        for (j, x) in row.iter().enumerate() {
            if *x == mask as i64 && next.is_none_or(|n| tops[j].1 > tops[n].1) {
                next = Some(j);
            }
        }
        let Some(j) = next else { return };
        row[j] = tops[j].0 as i64;
        filled += 1;
    }
}
