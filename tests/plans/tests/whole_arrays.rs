//! **The plans for devices of whole arrays** (`Parallelism::on_whole_arrays`): each buffer has an
//! allocation of its own, no plan is captured, and the plan verifier takes the plans. On a small
//! Llama with the CPU's kernels and on Llama 3.1 8B with the MI210's. The control is the same two
//! questions about the plans made without the setting: every serving plan fails both.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_cpu_kernels::{catalog_for, TARGET};
use coral_model_llama31::Llama31;
use coral_plan_schema::data::PlanWire;
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::config;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::llama::{catalog, placement, EIGHT_B};
use coral_test_plans::made_up::{refusal, Kernels};
use coral_test_plans::read::checked;
use coral_test_plans::tiny::config_of;
use coral_test_plans::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use coral_test_plans::tiny::paged::{state_ranges, PAGES, PAGE_ROWS};
use std::collections::BTreeSet;

/// The classes of the small model.
const CLASSES: [BatchBucketWire; 3] = [
    BatchBucketWire {
        requests: 4,
        tokens: 4,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 32,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 64,
    },
];

/// The plans of `m` on one device, with the setting and without it.
fn both(m: &TokenModel, kernels: &KernelCatalogWire, at: &Placement) -> [Plans; 2] {
    [Parallelism::ONE.on_whole_arrays(), Parallelism::ONE]
        .map(|on| plans_on_gpus(m, &on, kernels, at).unwrap_or_else(|e| panic!("no plans: {e:?}")))
}

fn small() -> (TokenModel, [Plans; 2]) {
    let m = Llama31.read(config_of(2)).expect("a model");
    let at = Placement {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        devices: vec![1],
        rows_per_page: PAGE_ROWS,
        pages: vec![PAGES],
        slots: 32,
        recurrent_states: None,
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        host_slice_digest: vec![6; 32],
    };
    let plans = both(&m, &catalog_for(&CLASSES), &at);
    (m, plans)
}

fn eight_b() -> (TokenModel, [Plans; 2]) {
    let m = Llama31
        .read(config(EIGHT_B).expect("json"))
        .expect("a model");
    let plans = both(&m, &catalog(), &placement(1));
    (m, plans)
}

/// The plans of `all` of which `is` holds, by number.
fn which(all: &Plans, is: impl Fn(&PlanWire) -> bool) -> Vec<usize> {
    let plans = all.deployment.plans.iter().enumerate();
    plans.filter(|(_, p)| is(p)).map(|(q, _)| q).collect()
}

/// Whether two buffers of `p` have an allocation in common.
fn shares(p: &PlanWire) -> bool {
    let mut seen = BTreeSet::new();
    p.frame.buffers.iter().any(|b| !seen.insert(b.alloc))
}

/// With the setting no plan shares or is captured. Without it every serving plan does both, and no
/// other plan does either.
fn told([own, shared]: &[Plans; 2]) {
    let is_serving = |q: &usize| matches!(shared.plans[*q].role, PlanRole::Serving(_));
    let serving: Vec<usize> = (0..shared.plans.len()).filter(is_serving).collect();
    let captured = |p: &PlanWire| p.captured.is_some();
    assert!(!serving.is_empty() && serving.len() < shared.plans.len());
    assert_eq!(
        (which(shared, shares), which(own, shares)),
        (serving.clone(), vec![])
    );
    assert_eq!(
        (which(shared, captured), which(own, captured)),
        (serving, vec![])
    );
    let buffers: Vec<usize> = (own.deployment.plans.iter())
        .map(|p| p.frame.buffers.len())
        .collect();
    println!("buffers of each plan: {buffers:?}");
}

/// The setting changes where buffers lie and whether a plan is captured, and nothing else: the
/// units, the facts, the contracts and each buffer's number are the same.
fn alike_but_for_storage([own, shared]: &[Plans; 2]) {
    let (a, b) = (&own.deployment, &shared.deployment);
    assert_eq!(a.plans.len(), b.plans.len());
    assert!(a.contracts == b.contracts);
    for (q, (x, y)) in a.plans.iter().zip(&b.plans).enumerate() {
        let mut x = x.clone();
        x.frame.allocs.clone_from(&y.frame.allocs);
        x.frame.buffers.clone_from(&y.frame.buffers);
        x.captured.clone_from(&y.captured);
        assert!(x == *y, "plan {q} differs elsewhere");
        assert!(own.plans[q].homes == shared.plans[q].homes, "plan {q}");
    }
}

#[test]
fn the_small_llama_is_accepted_with_an_allocation_a_buffer() {
    let (m, plans) = small();
    told(&plans);
    alike_but_for_storage(&plans);
    let mut d = checked(&plans[0].deployment);
    state_ranges(&mut d);
    let said = refusal::<LmLibrary<Kernels>>(&model_of(m.reference.data), &d);
    assert_eq!(said, Ok(None));
}

#[test]
fn llama_8b_is_accepted_with_an_allocation_a_buffer() {
    let (m, plans) = eight_b();
    told(&plans);
    alike_but_for_storage(&plans);
    let d = checked(&plans[0].deployment);
    let model = model_of(m.reference.data);
    assert_eq!(verify_plan::<LmLibrary>(&model, &d).err(), None);
}
