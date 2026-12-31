//! **Kernels that go wrong**, each in the place of one of this model's own, for a test that has to
//! see it. Each does what a record would do that was given a wrong step: the read is of the right
//! form and of the wrong request, round or row.
use super::{kernels, table_with_instead};
use coral_simulated_driver::device::{DeviceMem, KernelArg, KernelTable, OutOfRange};

/// The ids of each row after the right kernel ran, as `change` makes them of all rows: the prompt's
/// places and the answer's. The rows that are nobody's are left out.
fn changed(
    (grid, block): ([u32; 3], [u32; 3]),
    args: &[KernelArg],
    mem: &mut DeviceMem,
    change: fn(&[Vec<i64>], usize, usize) -> Vec<i64>,
) -> Result<(), OutOfRange> {
    kernels::ids(grid, block, args, mem)?;
    let (context, answer) = (kernels::count(args, 13)?, kernels::count(args, 14)?);
    let (to, bytes) = (kernels::at(args, 7)?, 8 * (context + answer));
    let mut rows = vec![];
    for t in 0..grid[0] as usize {
        if kernels::entry(mem, kernels::at(args, 5)?, t)? > 0 {
            rows.push(crate::words(&mem.read(to + (t * bytes) as u64, bytes)?));
        }
    }
    for t in 0..rows.len() {
        let row = change(&rows, t, context);
        let row: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
        mem.write(to + (t * bytes) as u64, &row)?;
    }
    Ok(())
}

/// The row beside row `t`.
fn beside(rows: &[Vec<i64>], t: usize) -> &[i64] {
    &rows[(t + 1) % rows.len()]
}

/// A round goes on from the answer of the request beside it.
pub fn anothers_round() -> KernelTable {
    table_with_instead(Some(("ids", |g, b, args, mem| {
        changed((g, b), args, mem, |rows, t, context| {
            [&rows[t][..context], &beside(rows, t)[context..]].concat()
        })
    })))
}

/// A round reads the prompt of the request beside it.
pub fn anothers_prompt() -> KernelTable {
    table_with_instead(Some(("ids", |g, b, args, mem| {
        changed((g, b), args, mem, |rows, t, context| {
            [&beside(rows, t)[..context], &rows[t][context..]].concat()
        })
    })))
}

/// Every round begins from masks, as if it followed the root.
pub fn the_root() -> KernelTable {
    table_with_instead(Some(("ids", |g, b, args, mem| {
        let mask = kernels::at(args, 15)? as i64;
        kernels::ids(g, b, args, mem)?;
        let (context, answer) = (kernels::count(args, 13)?, kernels::count(args, 14)?);
        let masks: Vec<u8> = vec![mask; answer]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        for t in 0..g[0] as usize {
            let at = 8 * (t * (context + answer) + context);
            mem.write(kernels::at(args, 7)? + at as u64, &masks)?;
        }
        Ok(())
    })))
}

/// The answer after the second round is not kept, so the third round goes on from the first one's.
pub fn a_stale_round() -> KernelTable {
    table_with_instead(Some(("keep answer", |g, b, args, mem| {
        let places = kernels::count(args, 3)?;
        let filled = coral_test_plans::block::SCHEDULE[1];
        for t in 0..g[0] as usize {
            let from = kernels::at(args, 0)? + (8 * t * places) as u64;
            let made = crate::words(&mem.read(from, 8 * places)?);
            let open = made
                .iter()
                .filter(|x| **x == coral_test_plans::block::MASK)
                .count();
            if places - open != filled {
                let mut one = args.to_vec();
                one[0].word = from;
                one[2].word += 4 * t as u64;
                kernels::keep_answer([1, 1, 1], b, &one, mem)?;
            }
        }
        Ok(())
    })))
}

/// The prompt that a round reads has the round's own row behind it, which holds no word.
pub fn the_own_step() -> KernelTable {
    table_with_instead(Some(("ids", |g, b, args, mem| {
        changed((g, b), args, mem, |rows, t, context| {
            [&rows[t][1..context], &[0], &rows[t][context..]].concat()
        })
    })))
}

/// The kernel of the prompt's words writes a page too: behind its own work it puts the first bytes
/// of its result into the first page of the first request, by the argument that it has to read the
/// pages. Nothing of the record says so, and the rounds behind it read what it wrote.
pub fn writes_the_pages() -> KernelTable {
    table_with_instead(Some(("ids", |g, b, args, mem| {
        kernels::ids(g, b, args, mem)?;
        let bytes = kernels::count(args, 12)?;
        let page = kernels::entry(mem, kernels::at(args, 1)?, 0)?;
        let made = mem.read(kernels::at(args, 7)?, bytes)?;
        mem.write(kernels::at(args, 0)? + (page * bytes) as u64, &made)
    })))
}
