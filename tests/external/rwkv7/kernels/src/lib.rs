//! The kernels of RWKV-7 for Coral's simulated CPU device, and the catalog of them beside those of
//! Coral's own that the model uses.
#![forbid(unsafe_code)]
pub mod contract;
pub mod launch;
pub mod listed;
pub mod run;
#[allow(non_snake_case, reason = "a contract's sizes are its constants")]
pub mod text;

use contract::Lies::{Before, Row, Shared};
use coral_simulated_driver::device::CpuKernel;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::kernel::{
    BuiltWire, KernelCatalogWire, NeedWire, OpPatternWire, BatchBucketWire,
};
use listed::{catalog_with, takes, Kernel, Takes};
use rwkv7_ops::meanings::{GroupNorm, LowRank, SquareRelu, StateRead, StateStep, TimeOut, TokenMix};

/// The text of the kernels.
const SOURCE: &[&str] = &[launch::SOURCE, include_str!("run.rs")];

const NORM: Takes = takes::<GroupNorm>(4, &[Row, Shared, Shared]);
const MIX_BEFORE: Takes = takes::<TokenMix>(1, &[Before, Row, Shared]);

static KERNELS: [Kernel; 8] = [
    Kernel {
        source: SOURCE,
        name: "group_norm",
        run: run::group_norm,
        covers: &[NORM],
        build: built::<0>,
    },
    Kernel {
        source: SOURCE,
        name: "token_mix",
        run: run::token_mix,
        covers: &[takes::<TokenMix>(1, &[Row, Row, Row])],
        build: built::<1>,
    },
    Kernel {
        source: SOURCE,
        name: "low_rank",
        run: run::low_rank,
        covers: &[takes::<LowRank>(5, &[Row, Shared, Shared, Shared])],
        build: built::<2>,
    },
    Kernel {
        source: SOURCE,
        name: "time_out",
        run: run::time_out,
        covers: &[takes::<TimeOut>(
            2,
            &[Row, Row, Row, Row, Row, Row, Shared, Shared],
        )],
        build: built::<3>,
    },
    Kernel {
        source: SOURCE,
        name: "square_relu",
        run: run::square_relu,
        covers: &[takes::<SquareRelu>(1, &[Row])],
        build: built::<4>,
    },
    Kernel {
        source: SOURCE,
        name: "norm_and_mix",
        run: run::norm_and_mix,
        covers: &[NORM, MIX_BEFORE],
        build: built::<5>,
    },
    Kernel {
        source: SOURCE,
        name: "norm_and_six_mixes",
        run: run::norm_and_mix,
        covers: &[
            NORM, MIX_BEFORE, MIX_BEFORE, MIX_BEFORE, MIX_BEFORE, MIX_BEFORE, MIX_BEFORE,
        ],
        build: built::<6>,
    },
    Kernel {
        source: SOURCE,
        name: "state",
        run: run::state,
        covers: &[
            takes::<StateStep>(2, &[Before, Row, Row, Row, Row, Shared, Shared]),
            takes::<StateRead>(2, &[Row, Row]),
        ],
        build: built::<7>,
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

/// Coral's own kernels for its operators, this crate's for the model's own, and for the last norm's
/// emitting rows Coral's kernel that gathers rows, which asks nothing of the operator that made
/// them. `classes`: the plans' sizes.
pub fn catalog(classes: &[BatchBucketWire]) -> KernelCatalogWire {
    let mut all = coral_cpu_kernels::catalog();
    let gather = all
        .entries
        .iter()
        .find(|e| e.id == "coral.cpu/gather-rows-f32")
        .cloned()
        .map(|mut e| {
            e.id = "external.rwkv7/gather-rows".to_string();
            e.covers.ops = vec![OpPatternWire {
                mode: OpModeWire::Gather,
                ..NORM.pattern()
            }];
            e
        });
    all.entries.extend(gather);
    catalog_with(all, "external.rwkv7", &KERNELS, classes)
}
