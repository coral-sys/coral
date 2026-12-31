//! What the small model's tests open the engine's session with: `support/cpu_open.rs`, and one
//! fault that a test can plant: a token whose row of the embedding holds no numbers
//! ([`no_numbers_for`]). Then the step that takes this token in gives no token, though the
//! checkpoint is whole, as startup asks it to be.
#[path = "../support/cpu_open.rs"]
mod plain;
pub use plain::refused;

use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange};
use std::cell::Cell;

thread_local! {
    static WITHOUT: Cell<Option<u32>> = const { Cell::new(None) };
}

/// Planted from now on, in this test's own thread, which runs its session's kernels itself. `None`:
/// nothing.
pub fn no_numbers_for(token: Option<u32>) {
    WITHOUT.set(token);
}

/// The digest of the embedding's code, and the kernel.
fn embedding() -> ([u8; 32], CpuKernel) {
    let code = coral_cpu_kernels::codes()
        .find(|c| c.name == "lookup")
        .expect("the embedding");
    let digest = code.digest();
    (digest, plain::table().get(&digest).expect("the kernel"))
}

/// The tokens of the small model: so many rows has its embedding's table. The table of its
/// positions, which the same kernel reads, has more.
const TOKENS: u64 = 32;

/// The embedding, but for the planted token. Its arguments: ids, table, results, rows of the table,
/// numbers a row, bytes of an id.
fn lookup(
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    embedding().1(grid, block, args, mem)?;
    let Some(token) = WITHOUT.get() else {
        return Ok(());
    };
    let [ids, _, out, rows, width, bytes] = args else {
        return Err(OutOfRange);
    };
    if rows.word != TOKENS {
        return Ok(());
    }
    let (bytes, width) = (bytes.word as usize, width.word as usize * 4);
    let ids = mem.read(ids.word, grid[0] as usize * bytes)?.to_vec();
    for (row, id) in ids.chunks_exact(bytes).enumerate() {
        if id[..4] == token.to_le_bytes() {
            mem.write(
                out.word + (row * width) as u64,
                &f32::NAN.to_le_bytes().repeat(width / 4),
            )?;
        }
    }
    Ok(())
}

/// The CPU's kernels, each under the digest of its code, which its launches name.
pub fn table() -> KernelTable {
    let (plain, embedding) = (plain::table(), embedding().0);
    let mut entries: Vec<([u8; 32], CpuKernel)> = vec![];
    for code in coral_cpu_kernels::codes() {
        let digest = code.digest();
        if entries.iter().all(|(of, _)| *of != digest) {
            let run: CpuKernel = if digest == embedding {
                lookup
            } else {
                plain.get(&digest).expect("the kernel")
            };
            entries.push((digest, run));
        }
    }
    KernelTable::new(entries).expect("the kernels")
}
