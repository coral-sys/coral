//! The kernels as a test wants them: the logits that the sampler reads are written down, and faults
//! may be planted in the kernels that keep a state. A test's thread runs its session's kernels
//! itself, so each test sees and plants in its own launches alone.
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, OutOfRange};
use rwkv7_kernels::launch::{tables, Ran};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

/// A fault in the kernels that keep a state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fault {
    /// None.
    None,
    /// The record's first two rows find each other's states.
    Exchanged,
    /// A request's first token goes on from what its unit held before.
    LeftOver,
    /// Each token goes on from the state before the last one: one step old.
    StepOld,
    /// The last request of a record is told that its piece has a row less than it has.
    OneTooFew,
    /// A piece of several rows leaves the state after half of them.
    MidPiece,
}

thread_local! {
    static FAULT: Cell<Fault> = const { Cell::new(Fault::None) };
    static PLANTED: Cell<usize> = const { Cell::new(0) };
    static BEFORE: RefCell<BTreeMap<u64, Vec<u8>>> = const { RefCell::new(BTreeMap::new()) };
    static PIECES: RefCell<Vec<Vec<u32>>> = const { RefCell::new(vec![]) };
    static LOGITS: RefCell<Vec<Vec<f32>>> = const { RefCell::new(vec![]) };
}

/// Plants `f` from here on. The launches in which the last one struck.
pub fn plant(f: Fault) -> usize {
    FAULT.set(f);
    BEFORE.take();
    PLANTED.take()
}

/// Of each launch with a state since the last call, the rows of each of its requests.
pub fn pieces() -> Vec<Vec<u32>> {
    PIECES.take()
}

/// The first row of logits of each record that sampled, since the last call.
pub fn logits() -> Vec<Vec<f32>> {
    LOGITS.take()
}

/// Coral's kernel `name`.
pub(crate) fn coral(name: &str, run: CpuKernel) -> CpuKernel {
    if name == "sample" {
        sampled
    } else {
        run
    }
}

/// The model's kernel `name`.
pub(crate) fn own(name: &str, run: CpuKernel) -> CpuKernel {
    match name {
        "norm_and_mix" | "norm_and_six_mixes" => mixed,
        "state" => state,
        _ => run,
    }
}

fn sampled(grid: [u32; 3], block: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let [logits, _, _, _, vocab] = args else {
        return Err(OutOfRange);
    };
    let row = mem.read(logits.word, 4 * vocab.word as usize)?;
    LOGITS.with_borrow_mut(|l| {
        l.push(
            row.chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        )
    });
    let code = coral_cpu_kernels::codes()
        .find(|c| c.name == "sample")
        .ok_or(OutOfRange)?;
    let known = coral_cpu_kernels::table().map_err(|_| OutOfRange)?;
    let run = known.get(&code.digest()).ok_or(OutOfRange)?;
    run(grid, block, args, mem)
}

/// Runs `run`, a kernel with a state (`rwkv7_kernels::launch`), with the fault that is planted.
/// `args` has the store at place `at`, then the units, whether there is a state and, for pieces,
/// where they start; a unit has `bytes`.
pub fn faulty(
    run: CpuKernel,
    grid: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
    at: usize,
    bytes: u64,
) -> Ran {
    let [store, unit, has] = [0, 1, 2].map(|i| args.get(at + i).map_or(0, |a| a.word));
    let rows = grid[0] as usize;
    let table = |mem: &DeviceMem, at, n: usize| -> Result<Vec<u32>, OutOfRange> {
        Ok(mem
            .read(at, 4 * n)?
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    };
    let words = |mem: &DeviceMem, at| table(mem, at, rows);
    let (units, had) = (words(mem, unit)?, mem.read(has, 4 * rows)?);
    let live = units.iter().filter(|u| **u != 0).count();
    let in_pieces = tables(grid) > 0;
    let at_starts = args.get(at + 3).map_or(0, |a| a.word);
    let starts = if in_pieces {
        table(mem, at_starts, rows + 1)?
    } else {
        (0..=rows as u32).collect()
    };
    let long: Vec<u32> = (0..live).map(|r| starts[r + 1] - starts[r]).collect();
    PIECES.with_borrow_mut(|p| p.push(long.clone()));
    let mut struck = false;
    let mut halves = vec![];
    match FAULT.get() {
        Fault::OneTooFew if in_pieces && long.last().is_some_and(|n| *n > 1) => {
            let mut told = starts.clone();
            told[live..].iter_mut().for_each(|end| *end -= 1);
            mem.write(at_starts, &in_bytes(&told))?;
            struck = true;
        }
        Fault::MidPiece if in_pieces => {
            for (r, n) in long.iter().enumerate().filter(|(_, n)| **n > 1) {
                // This request alone, up to the middle of its piece. Then its unit is as it was.
                let cell = store + u64::from(units[r]) * bytes;
                let old = mem.read(cell, bytes as usize)?;
                let (mut alone, mut told) = (vec![0; rows], starts.clone());
                (alone[r], told[r + 1]) = (units[r], starts[r] + n / 2);
                mem.write(unit, &in_bytes(&alone))?;
                mem.write(at_starts, &in_bytes(&told))?;
                run(grid, [1; 3], args, mem)?;
                halves.push((cell, mem.read(cell, bytes as usize)?));
                mem.write(cell, &old)?;
            }
            mem.write(unit, &in_bytes(&units))?;
            mem.write(at_starts, &in_bytes(&starts))?;
            struck = !halves.is_empty();
        }
        Fault::Exchanged if live >= 2 => {
            let [a, b] = [units[0], units[1]].map(|u| store + u64::from(u) * bytes);
            let (first, second) = (mem.read(a, bytes as usize)?, mem.read(b, bytes as usize)?);
            mem.write(a, &second)?;
            mem.write(b, &first)?;
            struck = true;
        }
        Fault::LeftOver => {
            // It strikes where a row without a state has a unit that was used before.
            for (_, u) in words(mem, has)?
                .iter()
                .zip(&units)
                .filter(|(h, u)| **h == 0 && **u != 0)
            {
                struck |= mem
                    .read(store + u64::from(*u) * bytes, bytes as usize)?
                    .iter()
                    .any(|b| *b != 0);
            }
            mem.write(has, &1u32.to_le_bytes().repeat(rows))?;
        }
        Fault::StepOld => {
            for (h, u) in words(mem, has)?
                .iter()
                .zip(&units)
                .filter(|(_, u)| **u != 0)
            {
                let at = store + u64::from(*u) * bytes;
                if *h == 0 {
                    BEFORE.with_borrow_mut(|b| b.remove(&at));
                    continue;
                }
                let now = mem.read(at, bytes as usize)?;
                // Before a request's first token there were zeros.
                let old = BEFORE.with_borrow_mut(|b| b.insert(at, now.clone()));
                let old = old.unwrap_or_else(|| vec![0; bytes as usize]);
                struck |= old != now;
                mem.write(at, &old)?;
            }
        }
        _ => {}
    }
    PLANTED.set(PLANTED.get() + usize::from(struck));
    let ran = run(grid, [1; 3], args, mem);
    mem.write(has, &had)?;
    if in_pieces {
        mem.write(at_starts, &in_bytes(&starts))?;
    }
    halves
        .iter()
        .try_for_each(|(cell, x)| mem.write(*cell, x))?;
    ran
}

fn in_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn mixed(grid: [u32; 3], _: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    // 3 + m inputs, 3 pointers for the state and one for its pieces, m results, then the norm's 4
    // words and one of each mix.
    let more = tables(grid);
    let mixes = args.len().checked_sub(10 + more).ok_or(OutOfRange)? / 3;
    let bytes = 4 * args[6 + more + 2 * mixes].word * args[7 + more + 2 * mixes].word;
    faulty(
        rwkv7_kernels::run::norm_and_mix,
        grid,
        args,
        mem,
        3 + mixes,
        bytes,
    )
}

fn state(grid: [u32; 3], _: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let [heads, size] = [11, 12].map(|i| args.get(i + tables(grid)).map_or(0, |a| a.word));
    faulty(
        rwkv7_kernels::run::state,
        grid,
        args,
        mem,
        7,
        4 * heads * size * size,
    )
}
