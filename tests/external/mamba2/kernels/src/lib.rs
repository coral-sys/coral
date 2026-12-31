//! The kernels of Mamba-2 for Coral's simulated CPU device, and the catalog of them beside those of
//! Coral's own that the model uses. How a launch, a contract and a catalog are written is the
//! outside RWKV-7's (`rwkv7_kernels`).
#![forbid(unsafe_code)]
pub mod run;

use coral_simulated_driver::device::CpuKernel;
use coral_plan_schema::kernel::{BuiltWire, KernelCatalogWire, NeedWire, BatchBucketWire};
use mamba2_ops::meanings::{Conv, StateRead, StateStep};
use rwkv7_kernels::contract::Lies::{Before, Row, Shared};
use rwkv7_kernels::listed::{catalog_with, takes, Kernel, Takes};

/// The text of the kernels.
const SOURCE: &[&str] = &[rwkv7_kernels::launch::SOURCE, include_str!("run.rs")];

/// Coral's `coral/conv-shift`: the inputs that the next step's convolution reads. Its words are
/// channels and taps.
const SHIFT: Takes = Takes {
    id: || "coral/conv-shift",
    sizes: shift_sizes,
    words: 2,
    lies: &[Before, Row],
};

fn shift_sizes(w: &[u64]) -> Option<(Vec<u64>, u64)> {
    let [channels, taps] = *w else { return None };
    let kept = channels.checked_mul(taps).filter(|n| *n > 0)?;
    Some((vec![kept, channels], kept))
}

static KERNELS: [Kernel; 2] = [
    Kernel {
        source: SOURCE,
        name: "conv",
        run: run::conv,
        covers: &[SHIFT, takes::<Conv>(2, &[Before, Row, Shared, Shared])],
        build: built::<0>,
    },
    Kernel {
        source: SOURCE,
        name: "state",
        run: run::state,
        covers: &[
            takes::<StateStep>(3, &[Before, Row, Row, Row, Shared, Shared]),
            takes::<StateRead>(3, &[Row, Row, Row, Shared]),
        ],
        build: built::<1>,
    },
];

fn built<const K: usize>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    KERNELS[K].built(need)
}

/// The kernels as the device runs them, by code digest: this crate's own.
pub fn table() -> Vec<([u8; 32], &'static str, CpuKernel)> {
    KERNELS
        .iter()
        .map(|k| (k.digest(), k.name, k.run))
        .collect()
}

/// Coral's own kernels for its operators and this crate's for the model's own. `classes`: the
/// plans' sizes.
pub fn catalog(classes: &[BatchBucketWire]) -> KernelCatalogWire {
    catalog_with(
        coral_cpu_kernels::catalog(),
        "external.mamba2",
        &KERNELS,
        classes,
    )
}
