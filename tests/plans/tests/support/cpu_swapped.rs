//! The CPU's kernels with a test's own function in place of some of them, and kernels that only the
//! test has ([`table_with`]). A test target that takes this file has `cpu_open.rs` as its
//! `cpu_kernels`.
use coral_simulated_driver::device::{CpuKernel, KernelTable};

/// The kernel whose file is `name`, under the digest of its code.
pub fn kernel(name: &str) -> ([u8; 32], CpuKernel) {
    let code = coral_cpu_kernels::codes()
        .find(|c| c.name == name)
        .expect("the kernel's code");
    let digest = code.digest();
    (
        digest,
        crate::cpu_kernels::table()
            .get(&digest)
            .expect("the kernel"),
    )
}

/// The kernels under the digests of their codes, with the test's own function for each name in
/// `own`; and those of `more`, each by the digest of its code.
pub fn table_with(own: &[(&str, CpuKernel)], more: &[([u8; 32], CpuKernel)]) -> KernelTable {
    let mut entries: Vec<([u8; 32], CpuKernel)> = vec![];
    for c in coral_cpu_kernels::codes() {
        let (digest, plain) = kernel(c.name);
        if !entries.iter().any(|e| e.0 == digest) {
            let own = own.iter().find(|w| w.0 == c.name);
            entries.push((digest, own.map_or(plain, |w| w.1)));
        }
    }
    entries.extend_from_slice(more);
    KernelTable::new(entries).unwrap_or_else(|_| panic!("two kernels with one digest"))
}
