//! **What a start asks of the host and of the weights, over the plans that the target
//! `tpu-deepseek2` is started with**: all 27 layers at the published sizes, each step merged, each
//! merged unit with its program out of the mesh's table. Verified startup takes each contract as
//! one that the mesh's own kernels declare; the host has a kernel, or a read of its own, for every
//! unit that runs on it; and each weight that an operator limits is a weight. No chip, no program
//! and no checkpoint is behind a yes. Beside them `written_deepseek` asks the checks of the plans
//! alone.
//!
//! It goes out when one test asks these gates of all targets with the dense operators.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_cli::DEEPSEEK2_ON_TPU;
use coral_deepseek2_tpu::served_plans;
use coral_device_tpu::{TpuKernels, V6e};
use coral_kernel_host::weights::{weight_kernels, WeightKernels};
use coral_plan_ir::data::{DeploymentData, DeviceKindData};
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_planner_lm::plan::PlanRole;
use coral_runtime_execution::session::opened::weight_limits::{limited_weights, LimitCause};
use coral_runtime_runner::host_units::{host_units, open_host_units, HostRefusal, HostWork};
use coral_simulated_backend::backend::CpuBackend;
use coral_test_plans::libraries::{LmCodecs, LmLibrary};
use coral_test_plans::read::{only, ReadPlan, ReadPlans};
use coral_test_plans::start::started;
use coral_test_plans::Ops;
use std::collections::BTreeSet;
use std::sync::LazyLock;

const LITE: &str = include_str!("../../../std/models/configs/deepseek_v2_lite.config.json");

/// The library of the target's root, with the mesh's own kernels.
type Mesh = LmLibrary<TpuKernels<V6e>>;

/// The model and the plans, as a start builds them.
static STARTED: LazyLock<(ModelData, ReadPlans)> = LazyLock::new(|| {
    let s = started(&DEEPSEEK2_ON_TPU, served_plans, LITE).unwrap_or_else(|e| panic!("{e}"));
    (model_of(s.model.reference.data), ReadPlans::from(s.plans))
});

/// The devices of the plans that are `host`s, or those that are none.
fn devices(d: &DeploymentData, host: bool) -> Vec<u64> {
    (0..)
        .zip(d.devices.iter().map(|x| &x.kind))
        .filter(|(_, kind)| matches!(kind, DeviceKindData::Host) == host)
        .map(|(h, _)| h)
        .collect()
}

/// **The host has its work for every unit that it runs, in every plan**: the load's are kernels,
/// and each step has the read of its tokens. Before it, as in a start, each contract of the plans
/// is one that the mesh's own kernels declare, a merged one with its program.
#[test]
fn the_host_has_its_work_for_every_unit_that_it_runs() {
    let (model, p) = &*STARTED;
    let d = &p.deployment;
    let v = verify_deployment::<Mesh>(model, d, &origins_of(p.built.origins.clone()));
    let v = v.unwrap_or_else(|e| panic!("verified startup: {e:?}"));
    let (hosts, k) = (devices(d, true), weight_kernels());
    println!("HOSTS {hosts:?} of {} plans", d.plans.len());
    assert!(!hosts.is_empty(), "no host");
    for (q, plan) in p.plans.iter().enumerate() {
        let (mut kernels, mut reads) = (0, 0);
        for h in &hosts {
            let opened = open_host_units::<_, CpuBackend, _, WeightKernels>(&k, &v, q, *h);
            let of = format!("plan {q}, {:?}, host {h}", plan.role);
            let opened = opened.unwrap_or_else(|e| panic!("{of}: {e:?}"));
            for u in 0..d.plans[q].units.len() {
                match opened.work(u) {
                    Some(HostWork::Kernel(_)) => kernels += 1,
                    Some(HostWork::Read(_)) => reads += 1,
                    None => {}
                }
            }
        }
        println!(
            "HOST plan {q}, {:?}: {kernels} kernels, {reads} reads",
            plan.role
        );
        match plan.role {
            PlanRole::Load => assert!(kernels > 0, "a load without the host's work"),
            PlanRole::Serving(_) => assert!(reads > 0, "no token is read: plan {q}"),
            _ => {}
        }
    }
}

/// **A unit that the host has no work for is refused by its number**, planted in a step. Its
/// tokens' read is one by the fact that says what lies there: without the plan's facts at its end
/// no kernel of the host knows the unit. And a unit that runs on a chip too is nobody's alone.
#[test]
fn a_unit_without_work_on_the_host_is_refused() {
    let p = &STARTED.1;
    let serves = |o: &ReadPlan| matches!(o.role, PlanRole::Serving(_));
    let q = p.plans.iter().position(serves).expect("a step");
    let d = only(&p.deployment, &[q]);
    // The plans name the one machine twice; where tokens are read is the last.
    let h = *devices(&d, true).last().expect("a host");
    let (chips, k) = (devices(&d, false)[0], weight_kernels());
    let asked = |d: &DeploymentData| {
        host_units::<Ops, LmCodecs, CpuBackend, _, WeightKernels>(&k, d, q, h).map(|_| ())
    };
    assert_eq!(asked(&d), Ok(()));
    let contract = |u: usize| d.plans[q].units[u].contract.0 as usize;
    let on_host = |u: &usize| {
        let mut all = d.contracts[contract(*u)]
            .events
            .iter()
            .flat_map(|e| &e.launches);
        all.any(|l| l.device == h)
    };
    let unit = (0..d.plans[q].units.len()).find(on_host);
    let unit = unit.expect("a unit on the host");
    let mut mute = d.clone();
    mute.plans[q].exit.clear();
    assert_eq!(asked(&mute), Err(HostRefusal::NoHostKernel { unit }));
    let mut mixed = d.clone();
    let launches = &mut mixed.contracts[contract(unit)].events[0].launches;
    let mut other = launches[0].clone();
    other.device = chips;
    launches.push(other);
    assert_eq!(asked(&mixed), Err(HostRefusal::MixedOwners { unit }));
}

/// **The weights that an operator limits are those of the norms**, three of each layer and the last
/// one, each read as a weight. Planted: a norm that takes its own row for its weight is refused by
/// its node.
#[test]
fn each_weight_with_a_limit_is_a_weight() {
    let (m, p) = &*STARTED;
    // The list goes by the graph and its certificate, which stand there whole.
    let d = only(&p.deployment, &[]);
    let limited = |d: &DeploymentData| limited_weights::<Ops>(m, d);
    let list = limited(&d).unwrap_or_else(|e| panic!("{e:?}"));
    let name = |i: usize| m.weights[i].tensors[0].name.as_str();
    let norms = (0..m.weights.len())
        .map(name)
        .filter(|n| n.contains("norm"));
    let norms: BTreeSet<&str> = norms.collect();
    println!("LIMITED {} places, {} weights", list.len(), norms.len());
    assert_eq!(norms.len(), 27 * 3 + 1);
    let named: BTreeSet<&str> = list.iter().map(|x| name(x.weight_index)).collect();
    assert_eq!(named, norms);

    let g = &d.reference_graph;
    let is_norm = |n: &usize| d.policy.ops[g.nodes[*n].op as usize].id == "coral/rms-norm";
    let norm = (0..g.nodes.len()).find(is_norm).expect("a norm");
    let row = g.nodes[norm].inputs[0].source.clone();
    let mut computed = d.clone();
    computed.reference_graph.nodes[norm].inputs[1].source = row.clone();
    let why = limited(&computed).expect_err("a row in the place of a weight");
    assert!(
        matches!(&why, LimitCause::NotAWeight { limited_input: at, base, .. }
            if at.base == norm && at.input == 1 && *base == row.base.0),
        "{why:?}"
    );
}
