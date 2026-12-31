//! **The server's session and scheduler on the CPU backend** ([`Server`]), for tests: a deployment
//! is opened as a server opens one, from the bytes of its plans and its checkpoint, and the
//! server's own scheduler drives the session that runs.
//!
//! **A test run, not verified.** The kernels are declared to be what the plans say
//! ([`coral_test_plans::made_up`]): nobody tested one, and each contract is given the ranges of its
//! parameters, which the CPU's kernels leave to whoever builds the plan. There is no HTTP and no
//! thread: a test takes each turn of the loop itself.
use crate::server::{start, How, Server};
use coral_simulated_backend::backend::{CpuBackend, CpuComm, CpuOpener, CpuRanges};
use coral_simulated_driver::device::KernelTable;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_plan_ir::plugin::kernels::NamesKernels;
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::data::{AffineWire, AssertWire, DeploymentWire, LinearWire, SrcWire, VarWire};
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::open::{OpenConfig, WeightBytes};
use coral_policy_prefix_cache::RadixCache;
use coral_runtime_serving::{RunningSession, ServingSession};
use coral_runtime_plugin::plugin::backend::HostKernelIn;
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_runtime_plugin::plugin::StepRule;
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::checkpoint;
use coral_test_plans::made_up::{self, Kernels};
use coral_test_plans::tiny::plan::DEVICE;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// One CPU as a served target. It has no files.
pub struct Cpu {
    /// Its kernels.
    pub table: fn() -> KernelTable,
}

impl ServedTarget for Cpu {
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
        if given.is_empty() && at.len() == 1 {
            Ok(((), vec![]))
        } else {
            Err(TargetRefused::Device {
                why: format!("{} CPUs, {} files", at.len(), given.len()),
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
        /// The next handle's number.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let ranges = CpuRanges {
            host_first: 1 << 32,
            host_size: 1 << 28,
            dev_first: 1 << 34,
            dev_size: 1 << 28,
        };
        Ok(vec![CpuOpener {
            number: NEXT.fetch_add(1, Ordering::Relaxed),
            table: (self.table)(),
            ranges,
        }])
    }

    fn has_code(_: &CpuBackend, _: &LaunchData) -> bool {
        true
    }
}

type Host = HostKernels<HostSliceKernel, FillKernel>;
/// The session that runs, as a root has it.
pub type Running<L, R> = RunningSession<L, R, Safetensors, Cpu, Host, RadixCache>;

/// Adds to each kernel's contract the range of each of its launch's parameters, as
/// `coral_test_plans::tiny::paged::state_ranges` does to the plan that the checked crates read.
fn state_ranges(d: &mut DeploymentWire) {
    let mut ranges: BTreeMap<u64, Vec<(i64, i64)>> = BTreeMap::new();
    for (plan, u) in d
        .plans
        .iter()
        .flat_map(|p| p.units.iter().map(move |u| (p, u)))
    {
        let mine = &plan.frame.params;
        let all = ranges.entry(u.contract.0).or_insert_with(|| mine.clone());
        all.truncate(mine.len());
        all.iter_mut()
            .zip(mine)
            .for_each(|(a, b)| *a = (a.0.min(b.0), a.1.max(b.1)));
    }
    let at_least_0 = |constant: i64, times: i64, p: u64| AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineWire {
            linear: LinearWire {
                constant,
                terms: vec![(times, VarWire::Param(ParamIxWire(p)))],
                stride_terms: vec![],
            },
            words: vec![],
        },
    };
    for (c, of) in ranges {
        let event = &mut d.contracts[c as usize].events[0];
        if !event
            .launches
            .iter()
            .any(|l| l.peer.is_none() && l.device == DEVICE)
        {
            continue;
        }
        let added = 2 * of.len();
        event.int_pre.extend(
            (0..)
                .zip(of)
                .flat_map(|(p, (lo, hi))| [at_least_0(hi, -1, p), at_least_0(-lo, 1, p)]),
        );
        // They hold at every argument that the plan's frame admits.
        for u in d
            .plans
            .iter_mut()
            .flat_map(|p| &mut p.units)
            .filter(|u| u.contract.0 == c)
        {
            u.int_srcs[0].srcs.extend((0..added).map(|_| SrcWire::Args));
        }
    }
}

/// What a server of `plans` is opened from. `weights`: the numbers of a weight, by its name.
fn config(plans: &Plans, model: &ModelWire, weights: &dyn Fn(&str) -> Vec<f32>) -> OpenConfig {
    let mut plan = plans.deployment.clone();
    state_ranges(&mut plan);
    let origins = made_up::origins(&deployment_of(plan.clone()))
        .expect("each contract among the made-up kernels");
    let (header, data) = checkpoint::file_with(&model_of(model.clone()).weights, |_| true, weights);
    let digest = file_digest(&[&header[..], &data[..]].concat());
    let load = plans
        .plans
        .iter()
        .position(|p| matches!(p.role, PlanRole::Load))
        .expect("a load plan");
    OpenConfig {
        model: model.clone(),
        plan,
        declaration_origins: origins,
        weights: vec![WeightBytes {
            name: "tiny.safetensors".into(),
            header,
            data,
            digest,
        }],
        files: vec![],
        load_plan: load as u64,
        input_token_shape: vec![],
        argument_places: vec![],
        devices: vec![0],
        host_memory_bytes: u64::MAX,
        step_limit_secs: 60,
        checkpoint_check_threads: 1,
    }
}

/// **Opens a server** of `plans` for `model` with library `L` and rule `R`.
pub fn open<L, R, I, J: 'static>(
    plans: &Plans,
    model: &ModelWire,
    weights: &dyn Fn(&str) -> Vec<f32>,
    table: fn() -> KernelTable,
    how: &How,
) -> Server<Running<L, R>>
where
    L: SessionLibrary + NamesKernels<Kernels = Kernels> + 'static,
    R: StepRule<L::Ops> + 'static,
    L::Decodes: DecodeAt<L::Ops, R, I>,
    Host: HostKernelIn<CpuBackend, L::Ops, L::Codecs, J>,
{
    let kernel = HostKernels {
        first: HostSliceKernel,
        second: FillKernel,
    };
    let config = config(plans, model, weights);
    let open: Result<ServingSession<L, R, Safetensors, Cpu, Host>, _> =
        ServingSession::open::<I, J>(config, Cpu { table }, kernel);
    start(
        open.unwrap_or_else(|why| panic!("it did not open: {why:?}")),
        plans,
        how,
    )
}
