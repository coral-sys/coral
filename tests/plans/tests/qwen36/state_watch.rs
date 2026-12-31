//! The CPU's kernels, the two that keep a state watched: a test can have them find two requests'
//! states exchanged ([`exchange`]), and have an old request's state written once more when its unit
//! is another one's ([`late`]). The target takes this file as its `cpu_open`, with
//! `support/cpu_open.rs` beside it as `cpu_kernels`.
//!
//! A test's thread runs its session's kernels itself, so each test plants in its own launches
//! alone.
pub use crate::cpu_kernels::refused;
use crate::cpu_swapped::{kernel, table_with};
use coral_simulated_driver::device::{DeviceMem, KernelArg, KernelTable, OutOfRange};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

/// What was written last to each unit, layer by layer.
type Last = BTreeMap<(usize, u32), Vec<u8>>;

thread_local! {
    static EXCHANGED: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
    static WRITTEN: RefCell<Vec<Vec<u32>>> = const { RefCell::new(vec![]) };
    static LATE: RefCell<Option<Last>> = const { RefCell::new(None) };
}

/// The layers that keep a state. Each launches the convolution once a record.
const LAYERS: usize = 2;

/// The unit that each row of each record wrote its state to, record after record, since the last
/// call. 0: a row without a request.
pub fn written() -> Vec<Vec<u32>> {
    WRITTEN.take().into_iter().step_by(LAYERS).collect()
}

/// Planted while `on`: when a request begins to write a unit, what the one before it wrote there
/// last is written once more after it, as by a row that comes too late. Returns how often since the
/// last call. This is done to the convolution's inputs alone, which are half of a state.
pub fn late(on: bool) -> usize {
    LATE.set(on.then(BTreeMap::new));
    COUNT.take()
}

/// Planted while `on`: before each kernel that keeps a state, the states of a record's first two
/// rows change places. Returns the number of launches in which they did since the last call.
pub fn exchange(on: bool) -> usize {
    EXCHANGED.set(on);
    COUNT.take()
}

type Ran = Result<(), OutOfRange>;

/// Exchanges the states that rows 0 and 1 read: `units` is the table of the rows' units, `store`
/// where unit 0 starts, `bytes` a unit's size.
fn swap(mem: &mut DeviceMem, store: u64, units: u64, bytes: u64) -> Ran {
    if !EXCHANGED.get() {
        return Ok(());
    }
    let words = mem.read(units, 8)?;
    let place =
        |b: &[u8]| store + u64::from(u32::from_le_bytes(b.try_into().expect("4 bytes"))) * bytes;
    let [a, b] = [place(&words[..4]), place(&words[4..])];
    let (first, second) = (mem.read(a, bytes as usize)?, mem.read(b, bytes as usize)?);
    mem.write(a, &second)?;
    mem.write(b, &first)?;
    COUNT.set(COUNT.get() + 1);
    Ok(())
}

/// The memory's step. Of its arguments: 5 the store, 6 the units, 11 to 13 a unit's three sizes.
fn gated_delta(grid: [u32; 3], block: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let [_, _, _, _, _, store, units, _, _, _, _, heads, k, v, ..] = args else {
        return Err(OutOfRange);
    };
    swap(
        mem,
        store.word,
        units.word,
        4 * heads.word * k.word * v.word,
    )?;
    kernel("gated_delta").1(grid, block, args, mem)
}

/// The convolution. Of its arguments: 2 the store, 3 the units, 7 and 8 a unit's two sizes.
fn short_conv(grid: [u32; 3], block: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let [_, _, store, units, to, started, _, dim, taps] = args else {
        return Err(OutOfRange);
    };
    let bytes = 4 * dim.word * taps.word;
    swap(mem, store.word, units.word, bytes)?;
    kernel("short_conv").1(grid, block, args, mem)?;
    let table = |at: u64| -> Result<Vec<u32>, OutOfRange> {
        let words = mem.read(at, 4 * grid[0] as usize)?;
        Ok(words
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .collect())
    };
    let [from, to, started] = [table(units.word)?, table(to.word)?, table(started.word)?];
    let layer = WRITTEN.with_borrow(Vec::len) % LAYERS;
    WRITTEN.with_borrow_mut(|w| w.push(to.clone()));
    LATE.with_borrow_mut(|late| {
        let Some(last) = late else { return Ok(()) };
        for (r, unit) in to.iter().enumerate().filter(|(_, unit)| **unit != 0) {
            let place = store.word + u64::from(*unit) * bytes;
            let begins = started[r] == 0 || from[r] != *unit;
            if let Some(old) = last.get(&(layer, *unit)).filter(|_| begins) {
                mem.write(place, old)?;
                COUNT.set(COUNT.get() + 1);
            }
            last.insert((layer, *unit), mem.read(place, bytes as usize)?);
        }
        Ok(())
    })
}

/// The kernels, these two watched.
pub fn table() -> KernelTable {
    table_with(
        &[("gated_delta", gated_delta), ("short_conv", short_conv)],
        &[],
    )
}
