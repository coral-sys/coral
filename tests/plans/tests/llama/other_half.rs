//! A GPU never takes the other GPU's half of a weight: planted in the load plan of served Llama on
//! two MI210s, and refused by the plan verifier. A host launch whose words alone cut the other half
//! is refused later, at verified startup (`host_units.rs`).
use coral_test_plans::llama::catalog;
use coral_test_plans::libraries::LmLibrary;
use coral_model_llama31::tp2::HALVES;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::kernel::{BatchBucketListWire, BatchBucketWire};
use coral_plan_schema::token_step::TokenFamily;
use coral_test_plans::llama::{placement, EIGHT_B};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{config, read};

/// The two host units that cut the halves of one weight, and the two uploads that copy their slots:
/// units of the load plan `q`.
fn halves(d: &DeploymentData, q: usize) -> ([usize; 2], [usize; 2]) {
    let units = &d.plans[q].units;
    let cuts = |u: usize| {
        units[u]
            .binding
            .body_nodes
            .first()
            .map(|n| (n.base.0, n.sub))
    };
    let upload =
        |w: usize| (0..units.len()).find(|&x| units[x].waits.iter().any(|y| y.0 as usize == w));
    let pairs = (0..units.len()).filter_map(|u| {
        let (base, sub) = cuts(u)?;
        let v =
            (u + 1..units.len()).find(|&v| cuts(v).is_some_and(|(b, s)| b == base && s != sub))?;
        Some(([u, v], [upload(u)?, upload(v)?]))
    });
    pairs.into_iter().next().expect("a weight in two halves")
}

#[test]
fn a_gpu_never_takes_the_other_half() -> Result<(), String> {
    let mut c = catalog();
    c.batch_buckets = vec![BatchBucketListWire {
        devices: 2,
        buckets: vec![BatchBucketWire {
            requests: 1,
            tokens: 1,
        }],
    }];
    let model = Llama31
        .read(config(EIGHT_B)?)
        .map_err(|e| format!("{e:?}"))?;
    let p: ReadPlans = plans_on_gpus(&model, &Parallelism::of(&[2], &HALVES), &c, &placement(2))
        .map_err(|e| format!("{e:?}"))?
        .into();
    let q = p
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .ok_or("a load plan")?;
    let good = &p.deployment;
    let ([u, v], [a, b]) = halves(good, q);
    let of = |x: usize| good.plans[q].units[x].contract.0 as usize;
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    let refused = |d: &DeploymentData| match verify_plan::<LmLibrary>(&model, d).err() {
        None => None,
        Some(Refusal::Failed { rule, cause, .. }) => Some((rule, cause)),
        Some(e) => panic!("{e:?}"),
    };
    assert_eq!(refused(good), None);

    // The two contracts cut each other's half, launch and operator alike; the units say the nodes
    // of before.
    let mut d = good.clone();
    for (to, from) in [
        (of(u), &good.contracts[of(v)]),
        (of(v), &good.contracts[of(u)]),
    ] {
        d.contracts[to].events[0].launches[0].args[4] = from.events[0].launches[0].args[4].clone();
        d.contracts[to].body[0].op = from.body[0].op;
    }
    let cause =
        "a body node is not a computed node of the derived graph with the contract's op and inputs";
    assert_eq!(refused(&d), Some((Rule::Bindings, cause)));

    // The second GPU's upload copies the first one's slot, once that is filled: its launch, its
    // reads and its port agree.
    let mut d = good.clone();
    let from = good.contracts[of(a)].clone();
    let k = &mut d.contracts[of(b)];
    k.events[0].launches[0].args[0] = from.events[0].launches[0].args[0].clone();
    k.events[0].reads = from.events[0].reads.clone();
    k.inputs = from.inputs;
    d.plans[q].units[b].waits = vec![
        good.plans[q].units[a].waits[0],
        good.plans[q].units[b].waits[0],
    ];
    assert_eq!(
        refused(&d),
        Some((
            Rule::ReachingDefs,
            "no entry fact or earlier output stores the read verbatim"
        ))
    );
    Ok(())
}
