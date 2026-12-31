//! The CPU's kernels, three of them watched: what the session computed ([`sampled`]) and what
//! stands in the rows after a record's live ones ([`places`], [`spoil`]). And one kernel more, a
//! product of the experts that reads how much of its work it may do ([`ASKING`]). A test target
//! takes this file as its `cpu_open`, with `cpu_open.rs` beside it as `cpu_kernels` and
//! `cpu_swapped.rs`.
//!
//! A test's thread runs its session's kernels itself, so each test sees its own launches alone.
pub use crate::cpu_kernels::refused;
use crate::cpu_swapped::{kernel, table_with};
use coral_simulated_driver::device::{DeviceMem, KernelArg, KernelTable, OutOfRange};
use std::cell::{Cell, RefCell};

thread_local! {
    static SAMPLED: RefCell<Vec<Vec<Vec<f32>>>> = const { RefCell::new(vec![]) };
    static PLACES: RefCell<Vec<Vec<i64>>> = const { RefCell::new(vec![]) };
    static ASKED: RefCell<Vec<(u64, i32)>> = const { RefCell::new(vec![]) };
    static SPOILED: Cell<Option<Row>> = const { Cell::new(None) };
}

/// A row of each launch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Row {
    /// The first, which is live.
    First,
    /// The last, which is after the live ones where a record does not fill its class.
    Last,
}

/// The logits that the sampler read since the last call: for each launch all its rows, the live
/// ones first.
pub fn sampled() -> Vec<Vec<Vec<f32>>> {
    SAMPLED.take()
}

/// The places that the cosines were made of since the last call: for each launch all its rows, the
/// live ones first.
pub fn places() -> Vec<Vec<i64>> {
    PLACES.take()
}

/// The products of the experts that [`asking`] was asked for since the last call, and the word that
/// it read, for each launch.
pub fn asked() -> Vec<(u64, i32)> {
    ASKED.take()
}

/// Planted from now on: the embedding of this row holds no numbers, in every launch of more than
/// one row.
pub fn spoil(row: Option<Row>) {
    SPOILED.set(row);
}

type Ran = Result<(), OutOfRange>;

/// The sampler. Its arguments: logits, settings, positions, tokens, the vocabulary.
fn sample(grid: [u32; 3], block: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let [logits, _, _, _, vocab] = args else {
        return Err(OutOfRange);
    };
    let width = 4 * vocab.word as usize;
    let bytes = mem.read(logits.word, grid[0] as usize * width)?;
    let number = |b: &[u8]| f32::from_le_bytes(b.try_into().expect("4 bytes"));
    let rows = bytes
        .chunks_exact(width)
        .map(|row| row.chunks_exact(4).map(number).collect())
        .collect();
    SAMPLED.with_borrow_mut(|all| all.push(rows));
    kernel("sample").1(grid, block, args, mem)
}

/// The cosines and sines. Its arguments: places, frequencies, results, frequencies in number, bytes
/// of a place, 1 for the sines.
fn turn(grid: [u32; 3], block: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let [places, _, _, _, bytes, sine] = args else {
        return Err(OutOfRange);
    };
    if (bytes.word, sine.word) == (8, 0) {
        let all = mem.read(places.word, grid[0] as usize * 8)?;
        let place = |b: &[u8]| i64::from_le_bytes(b.try_into().expect("8 bytes"));
        PLACES.with_borrow_mut(|of| of.push(all.chunks_exact(8).map(place).collect()));
    }
    kernel("turn").1(grid, block, args, mem)
}

/// The embedding. Its arguments: ids, table, results, rows of the table, numbers a row, bytes of an
/// id.
fn lookup(grid: [u32; 3], block: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    kernel("lookup").1(grid, block, args, mem)?;
    let [_, _, out, _, width, _] = args else {
        return Err(OutOfRange);
    };
    let row = match SPOILED.get() {
        Some(Row::First) if grid[0] > 1 => 0,
        Some(Row::Last) if grid[0] > 1 => u64::from(grid[0] - 1),
        _ => return Ok(()),
    };
    mem.write(
        out.word + row * width.word * 4,
        &f32::NAN.to_le_bytes().repeat(width.word as usize),
    )
}

/// The code digest of [`asking`], which is of no source: the kernel is this file's.
pub const ASKING: [u8; 32] = [0xE7; 32];
/// The lanes of a block of [`asking`]. Each product is one block, alone in the first of them.
pub const LANES: u64 = 2;

/// The product of the experts as vLLM's builds for a few rows do it. Its arguments are the plain
/// kernel's, then the address of a word: the lanes in use. A product whose first lane is not below
/// it is not made, and what stood in its place before stays there.
fn asking(grid: [u32; 3], block: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let (word, plain) = args.split_last().ok_or(OutOfRange)?;
    let lanes = i32::from_le_bytes(mem.read(word.word, 4)?.try_into().map_err(|_| OutOfRange)?);
    let parts = plain.len().checked_sub(9).ok_or(OutOfRange)?;
    let (out, each, width) = (
        plain[2 + parts].word,
        plain[3 + parts].word,
        plain[5 + parts].word * 4,
    );
    let all = u64::from(grid[0]) * each;
    ASKED.with_borrow_mut(|of| of.push((all, lanes)));
    let made = u64::try_from(lanes).unwrap_or(0).div_ceil(LANES).min(all);
    let before = match all - made {
        0 => None,
        left => Some(mem.read(out + made * width, (left * width) as usize)?),
    };
    kernel("expert_product").1(grid, block, plain, mem)?;
    before.map_or(Ok(()), |b| mem.write(out + made * width, &b))
}

/// The kernels, three of them watched, and [`asking`].
pub fn table() -> KernelTable {
    table_with(
        &[("sample", sample), ("turn", turn), ("lookup", lookup)],
        &[(ASKING, asking)],
    )
}
