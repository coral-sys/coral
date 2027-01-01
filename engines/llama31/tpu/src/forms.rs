//! **What a target of this crate has that another has not** ([`Form`]): its sizes, how its steps
//! are merged, where a token comes from, its programs. All else, the start, the mesh, the cut over
//! the chips and the way from a model to its plans, is one for all of them
//! ([`crate::on_the_mesh`]).
use crate::fed::FedLlama;
use crate::{pins, pins_v6e};
use coral_kernel_tpu::catalog::{catalog_ranks, catalog_ranks_v6e};
use coral_kernel_tpu::pools::v6e;
use coral_model_llama31::Llama31;
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire};
use coral_plan_schema::token_step::TokenFamily;
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::PlanRole;
use coral_server_device_tpu::{MeshKind, PinsPrograms};
use coral_server_startup::policy::{ByArrival, SchedulingPolicy, ShortPromptsFirst, UnreadTokens};
use std::time::Duration;

/// One target. Each number of it stands here, or where this names it, and nowhere else.
pub trait Form: PinsPrograms + 'static {
    /// The name on the command line.
    const NAME: &'static str;

    /// The model, with what its steps take from the step before.
    const MODEL: &'static dyn TokenFamily;

    /// Whether a step takes its token on the chips, from the step before. Then the first rank alone
    /// chooses the tokens, by the program of all.
    const FED: bool;

    /// The most requests at once: the lists of the block table.
    const REQUESTS: u64;

    /// The positions of a page: the programs read pages of this length.
    const PAGE_ROWS: u64;

    /// The pages of the pool, for all requests together: the programs are made for this number.
    const PAGES: u64;

    /// The step sizes: the most requests of a step, and its rows. A step costs its whole size
    /// however few rows it has.
    const STEPS: &'static [BatchBucketWire];

    /// Whether each step size has a second plan, whose programs choose the largest logit alone, for
    /// steps in which nobody draws.
    const GREEDY_TWINS: bool;

    /// The most steps under way at once.
    const IN_FLIGHT: u32;

    /// What stands between the target and being served. With one line a start refuses it.
    const STAND_INS: &'static [&'static str];

    /// The kernels that its plans are built from.
    fn catalog() -> KernelCatalogWire;

    /// How far the units of each plan are merged, a program for each merged unit.
    fn merging(role: &PlanRole) -> Merging;

    /// Who is read next, and how many pages a running request takes at once.
    fn policy() -> Box<dyn SchedulingPolicy>;
}

/// **The target `tpu`**: eight v5e chips, up to 32 requests of 8,192 tokens.
pub struct Tpu;

impl PinsPrograms for Tpu {
    const KIND: MeshKind = MeshKind::V5e;
    const KERNEL_MANIFESTS: [u8; 32] = pins::KERNEL_MANIFESTS;
}

impl Form for Tpu {
    const NAME: &'static str = "tpu";
    const MODEL: &'static dyn TokenFamily = &Llama31;
    const FED: bool = false;
    const REQUESTS: u64 = 32;
    const PAGE_ROWS: u64 = 128;
    const PAGES: u64 = 2_048;
    const STEPS: &'static [BatchBucketWire] = &[
        BatchBucketWire {
            requests: 32,
            tokens: 32,
        },
        BatchBucketWire {
            requests: 32,
            tokens: 512,
        },
    ];
    const GREEDY_TWINS: bool = false;
    const IN_FLIGHT: u32 = 1;
    // What is believed of its driver, its programs and the tool that built them has rows in the
    // trust list (`trust/assumptions`), which its page of the claim names
    // (`docs/guarantee/05k-target-tpu.md`).
    const STAND_INS: &'static [&'static str] = &[];

    fn catalog() -> KernelCatalogWire {
        catalog_ranks(Self::STEPS)
    }

    /// A layer is one program for all ranks, since a call of a program costs the host more than
    /// most operators cost the chips.
    fn merging(_: &PlanRole) -> Merging {
        Merging::ONE_LAYER
    }

    fn policy() -> Box<dyn SchedulingPolicy> {
        Box::new(ByArrival)
    }
}

/// **The target `tpu-v6e`**: eight v6e chips, up to 256 requests, each as long as the model's own
/// context. Its numbers are those of the kernels' pool (`coral_kernel_tpu::pools::v6e`).
pub struct TpuV6e;

impl PinsPrograms for TpuV6e {
    const KIND: MeshKind = MeshKind::V6e;
    const KERNEL_MANIFESTS: [u8; 32] = pins_v6e::KERNEL_MANIFESTS;
}

impl Form for TpuV6e {
    const NAME: &'static str = "tpu-v6e";
    const MODEL: &'static dyn TokenFamily = &FedLlama;
    const FED: bool = true;
    const REQUESTS: u64 = v6e::REQUESTS as u64;
    const PAGE_ROWS: u64 = v6e::PAGE as u64;
    const PAGES: u64 = v6e::PAGES as u64;
    const STEPS: &'static [BatchBucketWire] = v6e::STEPS;
    const GREEDY_TWINS: bool = true;
    // A step takes its tokens from the picks of the one before, on the chips, so the next is on its
    // way before the host has read the last.
    const IN_FLIGHT: u32 = 2;
    const STAND_INS: &'static [&'static str] = &[];

    fn catalog() -> KernelCatalogWire {
        catalog_ranks_v6e()
    }

    /// Every step is one program, and one with prompts has the head behind it: two launches, so two
    /// steps under way are four.
    fn merging(role: &PlanRole) -> Merging {
        match role {
            PlanRole::Serving(_) => Merging::WholeStep,
            _ => Merging::ONE_LAYER,
        }
    }

    fn policy() -> Box<dyn SchedulingPolicy> {
        Box::new(SHORT_FIRST)
    }
}

/// **Who is read next on v6e chips.** Each number by a replay of recorded sessions over reckoned
/// step times (simulated), and held against sessions that it was not chosen by; the worst wait of a
/// long prompt grew by 4 % at the most there.
///
/// The pool is small for the requests that a step holds: 256 of them with 6,000 tokens each need 25
/// of its 6,400 pages each, and with eight at once each would hold 32, more than there are.
const SHORT_FIRST: ShortPromptsFirst = ShortPromptsFirst {
    short: UnreadTokens(1_536),
    limit: Duration::from_millis(2_000),
    few_writers: 4,
    rows_beside: 1_024,
    greedy_twins: TpuV6e::GREEDY_TWINS,
};
