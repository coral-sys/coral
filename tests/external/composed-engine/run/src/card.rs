//! The engine's card: Coral's simulated CPU device, with one table of kernels for both models. An
//! author with a real card has the target of that card here.
use coral_simulated_backend::backend::{CpuBackend, CpuComm, CpuOpener, CpuRanges};
use coral_simulated_driver::device::KernelTable;
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use std::sync::atomic::{AtomicU64, Ordering};

/// The host's own kernels, Coral's: they lay the weights out and fill the tables of a record.
pub type Host = HostKernels<HostSliceKernel, FillKernel>;

/// One simulated CPU device, which needs no file.
pub struct OneCpu;

/// Coral's kernels, RWKV-7's and Mamba-2's, each under the digest of its code.
fn kernels() -> KernelTable {
    let known = coral_cpu_kernels::table().unwrap_or_else(|_| panic!("Coral's kernels"));
    let mut all = vec![];
    for digest in coral_cpu_kernels::codes().map(|c| c.digest()) {
        if !all.iter().any(|(d, _)| *d == digest) {
            all.push((digest, known.get(&digest).expect("a kernel of the table")));
        }
    }
    let own = rwkv7_kernels::table()
        .into_iter()
        .chain(mamba2_kernels::table());
    all.extend(own.map(|(digest, _, run)| (digest, run)));
    KernelTable::new(all).unwrap_or_else(|_| panic!("two kernels with one digest"))
}

impl ServedTarget for OneCpu {
    type B = CpuBackend;
    type Comm = CpuComm;
    type Opener = CpuOpener;
    type Join = ();
    type Files = ();

    fn check(
        &self,
        given: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<((), Vec<NamedDigest>), TargetRefused> {
        if given.is_empty() && at == [0] {
            Ok(((), vec![]))
        } else {
            Err(TargetRefused::Device {
                why: "one simulated device, and no file".into(),
                held: None,
            })
        }
    }

    fn openers(
        &self,
        (): (),
        _: &DeploymentData,
        _: &[u32],
        _: u32,
    ) -> Result<Vec<CpuOpener>, TargetRefused> {
        static HANDLES: AtomicU64 = AtomicU64::new(0);
        let ranges = CpuRanges {
            host_first: 1 << 32,
            host_size: 1 << 28,
            dev_first: 1 << 34,
            dev_size: 1 << 28,
        };
        Ok(vec![CpuOpener {
            number: HANDLES.fetch_add(1, Ordering::Relaxed),
            table: kernels(),
            ranges,
        }])
    }

    fn has_code(_: &CpuBackend, l: &LaunchData) -> bool {
        <[u8; 32]>::try_from(l.digest.as_slice()).is_ok_and(|d| kernels().get(&d).is_some())
    }
}
