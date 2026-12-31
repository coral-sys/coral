//! **The four serving plans of Llama 3.1 8B on one H100**: a token of 1, of 8 and of 32 requests,
//! and 32 requests with 512 rows. The builder of the served plans makes them from the H100's own
//! contracts, and the plan verifier takes them, on a CPU: which entries, what each computes, the
//! contracts that run a kernel, and the bytes on the GPU. Nothing runs on a GPU, and each kernel is
//! declared to be what the plans say. `faults.rs` plants what must be refused; `two.rs` has the
//! plans on two H100s.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

mod faults;
#[path = "../support/pool_reads.rs"]
mod pool_reads;
mod two;

use coral_kernel_h100::catalog::by_contract;
use coral_llama31_h100::H100;
use coral_test_plans::contracts::runs_kernel;
use coral_test_plans::libraries::H100LmLibrary as LmLibrary;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_device_h100::constants;
use coral_plan_ir::data::{ContractData, DeploymentData};
use coral_plan_ir::ids::PlanIx;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_devices::contract_bytes::key_bytes;
use coral_plan_devices::declared::no_origin;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::family::KernelChoice;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_test_plans::start::check_placement;
use coral_test_plans::h100::{cut, plans_of, PAGES};
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::read::{self, ReadPlans};
use coral_test_plans::{config, made_up};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

/// The classes of the serving plans: 1, 8 and 32 requests with one row each, and 32 requests with
/// 512 rows. Two GPUs have the first and the last.
const ROW: BatchBucketWire = BatchBucketWire {
    requests: 1,
    tokens: 1,
};
const FEW: BatchBucketWire = BatchBucketWire {
    requests: 8,
    tokens: 8,
};
const EACH: BatchBucketWire = BatchBucketWire {
    requests: 32,
    tokens: 32,
};
const PROMPT: BatchBucketWire = BatchBucketWire {
    requests: 32,
    tokens: 512,
};
const CLASSES: [BatchBucketWire; 4] = [ROW, FEW, EACH, PROMPT];

/// Built once: a control that needs a wrong plan changes a copy.
static PLANS: LazyLock<Result<ReadPlans, String>> =
    LazyLock::new(|| plans_of(EIGHT_B, &(H100.catalog)(), PAGES));

fn plans() -> Result<&'static ReadPlans, String> {
    PLANS.as_ref().map_err(Clone::clone)
}

/// The number of the plan that serves `class`.
fn plan_of(p: &ReadPlans, class: BatchBucketWire) -> Result<usize, String> {
    let serves = |r: &PlanRole| matches!(r, PlanRole::Serving(c) if *c == class);
    p.plans
        .iter()
        .position(|x| serves(&x.role))
        .ok_or_else(|| format!("no plan of {class:?}"))
}

/// `c` computes the operator `id`.
fn computes(d: &DeploymentData, c: &ContractData, id: &str) -> bool {
    c.body.iter().any(|n| d.policy.ops[n.op as usize].id == id)
}

/// What the plan verifier says against `d`, the plans of the model in `text`.
fn refusal_of(text: &str, d: &DeploymentData) -> Result<Option<Refusal>, String> {
    let model = read::model(&Llama31, config(text)?)?;
    Ok(verify_plan::<LmLibrary>(&model, d).err())
}

/// No contract of the crate has a fault in its text: the catalog would leave it out without a word.
#[test]
fn every_contract_gives_its_entries() {
    let sizes = &(H100.catalog)().batch_buckets[0].buckets;
    let faults: Vec<_> = by_contract(KernelChoice::of_sizes(sizes))
        .into_iter()
        .filter_map(|(n, e)| e.err().map(|e| (n, e)))
        .collect();
    assert_eq!(faults, []);
}

/// The kernel units of each plan and how many entries they are of: ten units a layer, and the ends
/// of the step.
#[test]
fn each_plan_has_its_entries() -> Result<(), String> {
    let p = plans()?;
    let mut found = vec![];
    for (built, plan) in p.plans.iter().zip(&p.deployment.plans) {
        let mut each: BTreeMap<&str, usize> = BTreeMap::new();
        built
            .kernels
            .iter()
            .for_each(|k| *each.entry(k).or_default() += 1);
        println!("{:?}: {} units; {each:#?}", built.role, plan.units.len());
        if let PlanRole::Serving(class) = built.role {
            found.push((class, built.kernels.len(), each.len()));
        }
    }
    assert_eq!(
        found,
        [
            (ROW, 325, 14),
            (FEW, 325, 14),
            (EACH, 325, 14),
            (PROMPT, 326, 15)
        ]
    );
    Ok(())
}

/// Every node of the model that reads another is made by each serving plan, by one unit; the others
/// are weights and the step's words. A residual sum stands there twice, as copies 1 and 2 of its
/// node: the norm of the same launch reads the first, before it is rounded, and every later reader
/// the second, which is stored.
#[test]
fn each_node_is_computed_once() -> Result<(), String> {
    let p = plans()?;
    let d = &p.deployment;
    for class in CLASSES {
        let mut made: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for n in d.plans[plan_of(p, class)?]
            .units
            .iter()
            .flat_map(|u| &u.binding.body_nodes)
        {
            made.entry(n.base.0).or_default().push(n.sub);
        }
        let reads = (0u64..)
            .zip(&d.reference_graph.nodes)
            .filter(|(_, n)| !n.inputs.is_empty())
            .map(|(i, _)| i);
        assert_eq!(
            made.keys().copied().collect::<Vec<_>>(),
            reads.collect::<Vec<_>>(),
            "{class:?}"
        );
        println!(
            "{class:?}: {} nodes computed, of {} in the graph",
            made.len(),
            d.reference_graph.nodes.len()
        );
        let (sums, others): (Vec<_>, Vec<_>) = made.iter().partition(|(n, _)| {
            d.policy.ops[d.reference_graph.nodes[**n as usize].op as usize].id == "coral/add"
        });
        assert_eq!(sums.len(), 64, "two residual sums a layer");
        assert!(sums.iter().all(|(_, subs)| **subs == [1, 2]), "{sums:?}");
        assert!(others.iter().all(|(_, subs)| **subs == [0]), "{others:?}");
    }
    Ok(())
}

#[test]
fn the_plan_verifier_accepts_the_plans() -> Result<(), String> {
    assert_eq!(refusal_of(EIGHT_B, &plans()?.deployment)?, None);
    Ok(())
}

/// The same model with one and with two layers, for a startup on a fake driver: the same catalog
/// entries, fewer units.
#[test]
fn a_cut_model_gets_the_same_plans() -> Result<(), String> {
    for layers in [1, 2] {
        let text = cut(layers)?;
        let p = plans_of(&text, &(H100.catalog)(), 64)?;
        for (class, ends) in [(ROW, 5), (FEW, 5), (EACH, 5), (PROMPT, 6)] {
            let (cut, whole) = (
                &p.plans[plan_of(&p, class)?].kernels,
                &plans()?.plans[plan_of(plans()?, class)?].kernels,
            );
            assert_eq!(cut.len(), ends + 10 * layers, "{class:?}");
            assert_eq!(
                cut.iter().collect::<BTreeSet<_>>(),
                whole.iter().collect::<BTreeSet<_>>(),
                "{class:?}"
            );
        }
        assert_eq!(refusal_of(&text, &p.deployment)?, None);
    }
    Ok(())
}

/// The contracts that run a kernel, by class and entry: 14 for each class where every row emits and
/// 15 for the last, none in two. With each declared the deployment is accepted; with none it is
/// refused for that alone.
#[test]
fn the_plans_run_57_contracts() -> Result<(), String> {
    let p = plans()?;
    let d = p.deployment.clone();
    let mut run: BTreeMap<Vec<u8>, (u64, &str)> = BTreeMap::new();
    for (q, (built, plan)) in p.plans.iter().zip(&d.plans).enumerate() {
        let kernels = plan
            .units
            .iter()
            .map(|u| &d.contracts[u.contract.0 as usize])
            .filter(|c| runs_kernel(&d, c));
        let PlanRole::Serving(class) = built.role else {
            assert_eq!(kernels.count(), 0, "{:?} runs a kernel", built.role);
            continue;
        };
        let mut entries = built.kernels.iter();
        for c in kernels {
            let entry = entries.next().ok_or("more kernel units than entries")?;
            let key = key_bytes(&d, PlanIx(q as u64), c).ok_or("no key")?;
            run.entry(key).or_insert((class.tokens, entry.as_str()));
        }
        assert_eq!(entries.next(), None, "an entry without a kernel unit");
    }
    let mut list: Vec<_> = run.into_values().collect();
    list.sort_unstable();
    println!("{list:#?}");
    assert_eq!(
        CLASSES.map(|class| list.iter().filter(|x| x.0 == class.tokens).count()),
        [14, 14, 14, 15]
    );
    assert_eq!(list.len(), 57);
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    {
        let why = made_up::refusal_without_origins::<LmLibrary<made_up::Kernels>>(&model, &d);
        let cause = no_origin();
        assert!(
            matches!(why, Some(Refusal::Failed { rule: Rule::KernelDeclared, cause: c, .. }) if c == cause),
            "{why:?}"
        );
    }
    assert_eq!(
        made_up::refusal::<LmLibrary<made_up::Kernels>>(&model, &d)?,
        None
    );
    Ok(())
}

/// The plans fit into what the target may use of the card, and are refused with one byte less than
/// they need. A page more is 2 MiB more, and nothing else.
#[test]
fn the_plans_fit_the_card() -> Result<(), String> {
    let at = constants();
    let bytes = |built: &Plans, pages: u64, limit| {
        check_placement(
            built,
            &[pages as i64, 0, 0, 0, at.max_requests as i64],
            at.first_gpu,
            limit,
        )
        .map(|m| {
            println!("{:#?}", m.report);
            m.bytes
        })
    };
    let built = &plans()?.built;
    let need = bytes(built, PAGES, at.max_plan_device_bytes)?;
    let why = bytes(built, PAGES, need - 1)
        .err()
        .ok_or("a byte less is taken too")?;
    assert!(why.contains(&format!("need {need} bytes")), "{why}");
    println!(
        "{need} bytes at {PAGES} pages, {} beside the pages",
        need - (PAGES << 21)
    );
    assert_eq!(
        bytes(
            &plans_of(EIGHT_B, &(H100.catalog)(), PAGES + 1)?.built,
            PAGES + 1,
            at.max_plan_device_bytes
        )? - need,
        1 << 21
    );
    Ok(())
}

/// Every read that a serving plan's event declares of a page pool stays on pages which its rows
/// list, whatever a port takes of it.
#[test]
fn every_declared_read_of_a_pool_stays_on_listed_pages() -> Result<(), String> {
    pool_reads::check_all(plans()?);
    Ok(())
}
