//! The model's one kernel for Coral's simulated CPU device: the state after the step, and the
//! step's own value out of it. How a launch, a contract and a catalog are written is the outside
//! RWKV-7's.
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg};
use coral_plan_schema::kernel::{BuiltWire, KernelCatalogWire, NeedWire, BatchBucketWire};
use external_state_three::advance::Advance;
use rwkv7_kernels::contract::Lies::{Before, Row, Shared};
use rwkv7_kernels::launch::Lies::{Rows, Shared as One};
use rwkv7_kernels::launch::{args, each_state, Ran};
use rwkv7_kernels::listed::{catalog_with, takes, Kernel, Takes};

/// Coral's slice, of one row: its words are rows, columns, the first column and how many.
const SLICE: Takes = Takes {
    id: || "coral/slice",
    sizes: slice_sizes,
    words: 4,
    lies: &[Row],
};

fn slice_sizes(w: &[u64]) -> Option<(Vec<u64>, u64)> {
    let [1, all, first, n] = *w else { return None };
    (n > 0 && first.checked_add(n)? <= all).then(|| (vec![all], n))
}

static KERNELS: [Kernel; 1] = [Kernel {
    source: &[rwkv7_kernels::launch::SOURCE, include_str!("kernels.rs")],
    name: "advance",
    run: advance,
    covers: &[takes::<Advance>(2, &[Before, Row, Shared, Shared]), SLICE],
    build: built,
}];

fn built(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    KERNELS[0].built(need)
}

/// `advance`, and the last value of its state.
pub fn advance(grid: [u32; 3], _: [u32; 3], all: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let a = args(all)?;
    let [n, d] = a.words()?;
    let last = (d - 1) * n;
    each_state(
        grid,
        &a,
        mem,
        (&[(Rows, n), (One, n), (One, n)][..], d * n),
        |old, x| {
            let [row, near, far] = x else {
                return (vec![], vec![]);
            };
            let own: Vec<f64> = (0..n)
                .map(|c| row[c] + near[c] * old[last + c] + far[c] * old[c])
                .collect();
            ([&old[n..], &own].concat(), vec![own])
        },
    )
}

/// The kernel as the device runs it, by code digest.
pub fn table() -> Vec<([u8; 32], &'static str, CpuKernel)> {
    KERNELS
        .iter()
        .map(|k| (k.digest(), k.name, k.run))
        .collect()
}

/// Coral's own kernels for its operators and this one. `classes`: the plans' sizes.
pub fn catalog(classes: &[BatchBucketWire]) -> KernelCatalogWire {
    catalog_with(
        coral_cpu_kernels::catalog(),
        "external.state",
        &KERNELS,
        classes,
    )
}
