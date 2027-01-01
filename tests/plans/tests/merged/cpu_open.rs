//! The device's kernels: the CPU's, and the programs of merged units.
#[path = "../support/cpu_open.rs"]
mod plain;
pub use plain::refused;

use crate::stand_in::{program, PROGRAM};
use coral_simulated_driver::device::{CpuKernel, KernelTable};

/// The kernels by digest.
pub fn table() -> KernelTable {
    let own = plain::table();
    let mut entries: Vec<([u8; 32], CpuKernel)> = vec![(PROGRAM, program)];
    for code in coral_cpu_kernels::codes() {
        let digest = code.digest();
        if entries.iter().all(|(of, _)| *of != digest) {
            entries.push((digest, own.get(&digest).expect("the kernel")));
        }
    }
    KernelTable::new(entries).expect("the kernels")
}
