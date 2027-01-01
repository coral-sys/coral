//! **The small model served on two fake GPUs**: its target, the settings of a session on it, and
//! the turn that the tests of one process take. For `running_two.rs` and `aborted_read.rs`, each
//! with `driven`, `fill` and `two_gpus` beside it.
#![allow(dead_code, reason = "each test file uses its own part")]

use super::driven::Driven;
use super::fill;
use super::real_host::either::HostKernels;
use super::real_host::kernel::HostSliceKernel;
use super::two_gpus::path::table_width;
use super::two_gpus::run::TABLE_ROWS;
use super::two_gpus::{pick, small_and_config, Small, LAYERS};
use coral_backend_hip::{HipBackend, HipOpener, HipPendingGroupJoin};
use coral_backend_gpu::backend::SimtComm;
use coral_fake_driver::all_without_loader_variables;
use coral_planner_lm::plan::PlanRole;
use coral_device_mi210::Mi210Target;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_schema::open::{OpenConfig, SessionConfig, StoreConfigWire, TableConfigWire};
use coral_policy_prefix_cache::RadixConfig;
use coral_server_worker::Executor;
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use std::sync::{LazyLock, Mutex, PoisonError};

/// The small model and what opens it, made once: its weights are hashed.
pub static TWO: LazyLock<(Small, OpenConfig)> = LazyLock::new(|| {
    let (small, c) = small_and_config(2, LAYERS).unwrap_or_else(|e| panic!("{e}"));
    (small, c)
});

/// The small model's two GPUs, with its own files.
pub struct TwoGpus;

impl ServedTarget for TwoGpus {
    type B = HipBackend;
    type Comm = SimtComm;
    type Opener = HipOpener;
    type Join = HipPendingGroupJoin;
    type Files = ();

    fn check(
        &self,
        _: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<((), Vec<NamedDigest>), TargetRefused> {
        if at == [0, 1] {
            Ok(((), vec![]))
        } else {
            Err(TargetRefused::Device {
                why: format!("{} GPUs", at.len()),
                held: None,
            })
        }
    }

    fn openers(
        &self,
        (): (),
        _: &DeploymentData,
        _: &[u32],
        secs: u32,
    ) -> Result<Vec<HipOpener>, TargetRefused> {
        let at = TWO
            .0
            .openers(secs)
            .map_err(|why| TargetRefused::Device { why, held: None })?;
        Ok(at.into_iter().map(|x| x.opener).collect())
    }

    fn has_code(b: &HipBackend, l: &LaunchData) -> bool {
        Mi210Target::has_code(b, l)
    }
}

pub type Kernel = HostKernels<HostSliceKernel, fill::FillKernel>;

/// The fake GPUs, their calls and their sampler are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs `body`, the body of the test `name`, alone and without the loader's variables.
pub fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        body();
    }
}

/// The plans that write the block table.
pub fn updates() -> Vec<u64> {
    let writes = |r: &PlanRole| matches!(r, PlanRole::Update { .. });
    (0..)
        .zip(&TWO.0.plans().plans)
        .filter(|(_, p)| writes(&p.role))
        .map(|(q, _)| q)
        .collect()
}

/// The settings of a session whose `request_slots` request slots have the pages.
pub fn config(queue: u64, request_slots: u16) -> SessionConfig {
    let width = table_width(&TWO.0).expect("a block table") as u64;
    SessionConfig {
        name: b"small".to_vec(),
        max_request_tokens: width.min(6) * 16,
        // Few pages, so that what a request may take is soon full.
        stores: vec![StoreConfigWire {
            units: 6,
            reserved_pages: 0,
            parts: 1,
            cells_per_unit: 16,
            table: Some(TableConfigWire {
                requests: TABLE_ROWS as u64,
                max_units_per_request: width,
                update_plans: updates(),
            }),
            steps_read: None,
            pass_rows: false,
        }],
        store_by_cache: vec![],
        max_live_requests: 9,
        max_unread_outputs: queue,
        max_submissions_in_flight: 1,
        side_by_side_tokens: 0,
        max_pinned_host_bytes: 1 << 32,
        max_remembered_aux_inputs: 16,
        salt: 5,
        request_slots: request_slots.into(),
        host_cache_sizes: Default::default(),
    }
}

pub fn cache() -> Option<RadixConfig> {
    RadixConfig::try_new(16, 4).ok()
}

pub fn driving<S: Executor>(s: S) -> Driven<S> {
    let class = |r: &PlanRole| {
        if let PlanRole::Serving(c) = r {
            Some(*c)
        } else {
            None
        }
    };
    let classes = TWO.0.plans().plans.iter().map(|p| class(&p.role)).collect();
    Driven::new(
        s,
        classes,
        TWO.0.load().expect("a load plan") as u64,
        updates()[0],
    )
}

pub fn token(step: u64, row: u64) -> i128 {
    pick::token(0, step, row).into()
}
