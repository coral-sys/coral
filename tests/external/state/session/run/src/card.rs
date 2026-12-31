//! One simulated CPU device with Coral's kernels and the model's, and the model opened on it. The
//! harness of the outside RWKV-7 keeps its session to itself, and a scheduler of one's own needs
//! it.
use crate::{model_at, Three};
use coral_simulated_backend::backend::{CpuBackend, CpuComm, CpuOpener, CpuRanges};
use coral_simulated_driver::device::KernelTable;
use coral_format_tensor::safetensors::Safetensors;
use coral_runtime_execution::NoReuse;
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::data::{AffineWire, AssertWire, DeploymentWire, LinearWire, SrcWire, VarWire};
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::open::{OpenConfig, SessionConfig, WeightBytes};
use coral_planner_lm::plan::{PlanOut, PlanRole};
use coral_server_worker::wire::PlanLimits;
use coral_runtime_serving::{RunningSession, ServingSession};
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::{checkpoint, made_up, read};
use external_state_three::Rule;
use rwkv7_run::plans_with;
use rwkv7_run::served::Tiny;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// The host's own kernels, Coral's: they lay the weights out and fill the tables of a record.
type Host = HostKernels<HostSliceKernel, FillKernel>;

/// The device, which needs no file.
pub struct OneCpu;

/// The session of the model on it.
pub type Session =
    RunningSession<<Three as Tiny>::Library, Rule, Safetensors, OneCpu, Host, NoReuse>;

fn table() -> KernelTable {
    let known = coral_cpu_kernels::table().unwrap_or_else(|_| panic!("Coral's kernels"));
    let mut all = vec![];
    for digest in coral_cpu_kernels::codes().map(|c| c.digest()) {
        if !all.iter().any(|(d, _)| *d == digest) {
            all.push((digest, known.get(&digest).expect("a kernel of the table")));
        }
    }
    all.extend(Three::kernels());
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
            table: table(),
            ranges,
        }])
    }

    fn has_code(_: &CpuBackend, l: &LaunchData) -> bool {
        <[u8; 32]>::try_from(l.digest.as_slice()).is_ok_and(|d| table().get(&d).is_some())
    }
}

/// States in the contract of each kernel of `d` the range of each of its parameters over the plans
/// that run it. The plan builder leaves that to the kernels, and a made-up declaration asks for it.
fn state_ranges(d: &mut DeploymentWire) {
    let mut ranges: BTreeMap<u64, Vec<(i64, i64)>> = BTreeMap::new();
    for plan in &d.plans {
        for u in &plan.units {
            let all = ranges
                .entry(u.contract.0)
                .or_insert_with(|| plan.frame.params.clone());
            for (a, b) in all.iter_mut().zip(&plan.frame.params) {
                *a = (a.0.min(b.0), a.1.max(b.1));
            }
        }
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
        // The host's own work and copies have no declaration. The device is row 1 of the plans'
        // table.
        if !event
            .launches
            .iter()
            .any(|l| l.peer.is_none() && l.device == 1)
        {
            continue;
        }
        let said: Vec<_> = (0..)
            .zip(of)
            .flat_map(|(p, (lo, hi))| [at_least_0(hi, -1, p), at_least_0(-lo, 1, p)])
            .collect();
        for u in d
            .plans
            .iter_mut()
            .flat_map(|p| &mut p.units)
            .filter(|u| u.contract.0 == c)
        {
            u.int_srcs[0]
                .srcs
                .extend(said.iter().map(|_| SrcWire::Args));
        }
        event.int_pre.extend(said);
    }
}

/// The model that reads `back` steps back, of the reference's other sizes, with room for `slots`
/// requests, and the size of each plan that serves.
///
/// # Panics
/// Where a part of Coral's start refuses it.
pub fn open(back: u64, slots: u16) -> (Session, Vec<Option<PlanLimits>>) {
    let m = model_at(back).unwrap_or_else(|e| panic!("the model: {e}"));
    let built = plans_with(&m, Three::catalog, slots.into())
        .unwrap_or_else(|e| panic!("the plans: {e}"))
        .built;
    let size = |p: &PlanOut| match &p.role {
        PlanRole::Serving(c) => Some(PlanLimits {
            max_requests: c.requests,
            max_steps: c.tokens,
            takes_silent_steps: p.has_pick_table,
            max_proposed_tokens: p.draft_tokens,
            takes_prompts: p.takes_prompts,
            takes_answers: true,
        }),
        _ => None,
    };
    let sizes = built.plans.iter().map(size).collect();
    let load = built
        .plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .expect("a load plan") as u64;
    let mut plan = built.deployment;
    state_ranges(&mut plan);
    let origins = made_up::origins(&read::checked(&plan))
        .unwrap_or_else(|e| panic!("the made-up kernels: {e}"));
    let sources = model_of(m.reference.data.clone()).weights;
    let long = |name: &str| -> u64 {
        let mut tensors = sources.iter().flat_map(|w| &w.tensors);
        tensors
            .find(|t| t.name == name)
            .expect("a tensor")
            .shape
            .iter()
            .product()
    };
    let (header, data) = checkpoint::file(&sources, |name| Three::numbers(name, long(name)));
    let pin = file_digest(&[&header[..], &data[..]].concat());
    let open = OpenConfig {
        model: m.reference.data,
        plan,
        declaration_origins: origins,
        weights: vec![WeightBytes {
            name: "model.safetensors".into(),
            header,
            data,
            digest: pin,
        }],
        files: vec![],
        load_plan: load,
        input_token_shape: vec![],
        argument_places: vec![],
        devices: vec![0],
        host_memory_bytes: 1 << 30,
        step_limit_secs: 60,
        checkpoint_check_threads: 1,
    };
    let session = SessionConfig {
        name: Three::NAME.as_bytes().to_vec(),
        stores: vec![],
        max_request_tokens: m.max_context_tokens,
        store_by_cache: vec![],
        max_live_requests: 8,
        max_unread_outputs: 64,
        max_submissions_in_flight: 1,
        side_by_side_tokens: 0,
        max_pinned_host_bytes: 1 << 30,
        max_remembered_aux_inputs: 16,
        salt: 3,
        request_slots: slots.into(),
        host_cache_sizes: Default::default(),
    };
    let kernel = Host {
        first: HostSliceKernel,
        second: FillKernel,
    };
    let opened =
        ServingSession::<<Three as Tiny>::Library, Rule, Safetensors, OneCpu, Host>::open::<_, _>(
            open, OneCpu, kernel,
        )
        .unwrap_or_else(|e| panic!("it did not open: {e:?}"));
    let running = opened.running_on_one::<NoReuse>(session, ());
    (
        running.unwrap_or_else(|n| panic!("no start: {:?}", n.why)),
        sizes,
    )
}
