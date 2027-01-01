//! **What a start asks of the plans of the claim**: the plan verifier, and each contract of the
//! mesh's own table (`TpuKernels`) under the name, the row and the sizes that the planner says. And
//! what each of the two refuses.
use crate::Of;
use crate::plans::{model, ClonePlans, Kind, CLASSES, PLANS, RANKS};
use coral_kernel_mi210_declarations::Mi210Kernels;
use coral_kernel_tpu_declarations::TpuKernels;
use coral_llama31_tpu::Form;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::{BufferIx, ContractIx, PlanIx};
use coral_plan_ir::refusal::Refusal;
use coral_plan_devices::declared::{not_as_declared, DeclarationCheck, DeclaredVerdict};
use coral_plan_schema::data::*;
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_plan_schema::token_step::TokenModel;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::moved;
use coral_test_plans::read::checked;
use std::collections::{BTreeMap, BTreeSet};

type Mesh = LmLibrary<TpuKernels<Kind>>;

/// What a start refuses of `p` with the origins `origins`.
fn refused(
    m: &TokenModel,
    p: &Plans,
    origins: Vec<Option<DeclarationOriginWire>>,
) -> Option<Refusal> {
    let (model, d) = (model_of(m.reference.data.clone()), checked(&p.deployment));
    verify_deployment::<Mesh>(&model, &d, &origins_of(origins)).err()
}

/// What the check of declarations says of contract `c` of `d`, as plan `at` runs it.
pub fn declared(
    d: &DeploymentData,
    origins: &[Option<DeclarationOriginWire>],
    (at, c): (usize, usize),
) -> DeclaredVerdict {
    DeclarationCheck::<Mesh>::of(d, &origins_of(origins.to_vec()))
        .contract_verdict(PlanIx(at as u64), ContractIx(c as u64))
}

/// Of each serving plan: its units, and the ranks that each of its programs has results on.
fn units(p: &Plans) -> Vec<(usize, BTreeSet<usize>)> {
    let d = &p.deployment;
    let serving = |o: &coral_planner_lm::plan::PlanOut| matches!(o.role, PlanRole::Serving(_));
    let all = d.plans.iter().zip(&p.plans).filter(|(_, o)| serving(o));
    all.map(|(plan, out)| {
        let rank_of: BTreeMap<_, _> = out.homes.iter().map(|(rank, _, b)| (*b, *rank)).collect();
        let contracts = plan
            .units
            .iter()
            .map(|u| &d.contracts[u.contract.0 as usize]);
        let runs = |c: &&ContractWire| {
            let l = &c.events[0].launches[0];
            let kind = &d.devices[l.device as usize].kind;
            l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
        };
        let ranks = |c: &ContractWire| {
            let cells = c.outputs.iter().flat_map(|o| &o.view.cells);
            cells
                .map(|c| rank_of[&c.buffer])
                .collect::<BTreeSet<u64>>()
                .len()
        };
        (
            plan.units.len(),
            contracts.filter(runs).map(ranks).collect(),
        )
    })
    .collect()
}

#[test]
fn a_start_accepts_the_plans() {
    assert_eq!(crate::faults_of_the_catalog(), Vec::<String>::new());
    let m = model();
    let p = &*PLANS;
    let units = units(p);
    let mut by_name: BTreeMap<&str, usize> = BTreeMap::new();
    for o in p.origins.iter().flatten() {
        *by_name.entry(&o.name).or_default() += 1;
    }
    let said = refused(&m, p, p.origins.clone());
    eprintln!("START units and ranks of a program {units:?}, contracts {by_name:?}: {said:?}");
    assert_eq!(said, None);
    // Every program is of all ranks. Where a step keeps its picks on the chips and each row gives
    // one, the sampler has them alone for a result, and chip 0 has them.
    for ((_, ranks), size) in units.iter().zip(CLASSES) {
        let picks_alone = (Of::FED && size.requests == size.tokens).then_some(1);
        let want = picks_alone.into_iter().chain([RANKS]).collect();
        assert_eq!(*ranks, want, "{size:?}");
    }
    let mut other = p.origins.clone();
    let first = other.iter_mut().flatten().next().expect("an origin");
    first.name = "no_such_kernel".into();
    assert!(
        refused(&m, p, other).is_some(),
        "a kernel that the table has not"
    );
    // The same plans are refused where the table is another card's.
    let (model, d) = (model_of(m.reference.data.clone()), checked(&p.deployment));
    let of_a_card =
        verify_deployment::<LmLibrary<Mi210Kernels>>(&model, &d, &origins_of(p.origins.clone()));
    assert!(of_a_card.is_err(), "another table");
}

/// The buffer that argument `n` of the contract's launch names.
fn argument(c: &ContractWire, n: usize) -> BufferIx {
    match &c.events[0].launches[0].args[n] {
        ArgWire::Ptr { buffer, .. } => BufferIx(buffer.0),
        other => panic!("no address: {other:?}"),
    }
}

/// A fault, by name.
type Fault = (&'static str, fn(&mut ContractWire));

/// What the kernel of a joined product does not do.
const FAULTS: [Fault; 3] = [
    ("a part twice", |c| {
        c.body[8].args[1] = c.body[8].args[0].clone()
    }),
    ("a result left out", |c| drop(c.outputs.pop())),
    ("two weights exchanged at the launch", |c| {
        c.events[0].launches[0].args.swap(8, 9)
    }),
];

/// Faults in a product with its join: what the declaration does not say is refused by its check.
/// Two ranks' weights exchanged throughout is what the kernel does, so there the plan verifier has
/// to see it.
#[test]
fn a_start_refuses_a_wrong_joined_product() {
    let m = model();
    let p = &*PLANS;
    let summed = |o: &Option<DeclarationOriginWire>| {
        o.as_ref().is_some_and(|o| o.name == "all_products_summed")
    };
    let c = p.origins.iter().position(summed).expect("a joined product");
    let runs = |plan: &PlanWire| plan.units.iter().any(|u| u.contract.0 as usize == c);
    let at = p.deployment.plans.iter().position(runs).expect("its plan");
    let mut d = checked(&p.deployment);
    assert_eq!(declared(&d, &p.origins, (at, c)), DeclaredVerdict::Declared);
    for (what, change) in FAULTS {
        let mut bad = p.clone_plans();
        change(&mut bad.deployment.contracts[c]);
        let said = declared(&checked(&bad.deployment), &p.origins, (at, c));
        assert_eq!(said, DeclaredVerdict::Lacks(not_as_declared()), "{what}");
    }
    let of = &p.deployment.contracts[c];
    let to = moved::exchanged(argument(of, 8), argument(of, 9));
    d.contracts[c] = moved::renamed(&d.contracts[c], &to);
    let mut origins = p.origins.clone();
    origins[c] = origins[c].as_ref().map(|o| moved::origin(o, &to));
    assert_eq!(declared(&d, &origins, (at, c)), DeclaredVerdict::Declared);
    let said = verify_plan::<Mesh>(&model_of(m.reference.data.clone()), &d).err();
    eprintln!("START two ranks' weights exchanged throughout: {said:?}");
    assert!(said.is_some());
}
