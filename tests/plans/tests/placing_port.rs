//! **A plan cannot widen what places the other rows of a call.** The experts of DeepSeek V2 and of
//! Qwen3.6, plain and FP8, are sorted by expert on an H100, and each kernel's own declaration names
//! one input for it, `ids`. Here the plans that are served run through verified startup's own
//! check, once as they are and once for each way to put another input there.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_kernel_h100::declared::declared;
use coral_test_plans::libraries::Fp8Library;
use coral_test_plans::libraries::H100LmLibrary;
use coral_device_h100::H100Kernels;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::{ContractIx, PlanIx};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_devices::declared::{not_as_declared, not_made_for, DeclarationCheck, DeclaredVerdict};
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::from_wire::{contract_of, deployment_of, origins_of};
use coral_plan_schema::data::{ContractWire, OperandWire, PlanWire};
use coral_plan_schema::origin::DeclarationOriginWire;
use std::mem;

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "served/declared_kernels.rs asks the models too")]
mod as_started;
use as_started::{started, TARGETS};

/// What the library of a target's root says of contract `c`, which plan `p` runs.
type VerdictOfRoot = fn(&PlacingPlans, (usize, usize)) -> DeclaredVerdict;

/// A family: its target, what that opens with, its kernel, the port of its experts, and a sorting
/// kernel of another one.
type SortingFamily = (&'static str, VerdictOfRoot, &'static str, u64, &'static str);

#[test]
fn deepseek_v2_places_by_its_experts_alone() {
    let says = says::<H100LmLibrary<H100Kernels>>;
    only_the_experts_place((
        "h100-deepseek-v2",
        says,
        "halved_sorted_experts_live",
        1,
        "folded_sorted_experts",
    ));
}

#[test]
fn qwen36_places_by_its_experts_alone() {
    let says = says::<H100LmLibrary<H100Kernels>>;
    only_the_experts_place((
        "h100-qwen36",
        says,
        "folded_sorted_experts",
        1,
        "halved_sorted_experts_live",
    ));
}

#[test]
fn qwen36_fp8_places_by_its_experts_alone() {
    let says = says::<Fp8Library<H100Kernels>>;
    only_the_experts_place((
        "h100-qwen36-fp8",
        says,
        "folded_sorted_experts_fp8",
        2,
        "folded_sorted_experts",
    ));
    only_the_experts_place((
        "h100-qwen36-fp8",
        says,
        "folded_many_experts_fp8",
        2,
        "folded_sorted_experts_fp8",
    ));
}

/// The plans of a target as verified startup has them, and where each contract comes from.
struct PlacingPlans {
    deployment: DeploymentData,
    origins: Vec<Option<OriginData>>,
}

fn says<L: ServedLibrary>(plans: &PlacingPlans, (p, c): (usize, usize)) -> DeclaredVerdict {
    DeclarationCheck::<L>::of(&plans.deployment, &plans.origins)
        .contract_verdict(PlanIx(p as u64), ContractIx(c as u64))
}

impl PlacingPlans {
    /// What `verdict` says with `contract` and `origin` in the place of number `c`, which gets its
    /// own back.
    fn with(
        &mut self,
        verdict: VerdictOfRoot,
        (p, c): (usize, usize),
        contract: ContractWire,
        origin: DeclarationOriginWire,
    ) -> DeclaredVerdict {
        let own = mem::replace(&mut self.deployment.contracts[c], contract_of(contract));
        let from = mem::replace(
            &mut self.origins[c],
            origins_of(vec![Some(origin)]).remove(0),
        );
        let said = verdict(self, (p, c));
        self.deployment.contracts[c] = own;
        self.origins[c] = from;
        said
    }
}

/// Ports 0 and `ids` change places, and all that speaks of them with them: the contract computes
/// what it did, and port `ids` is the row itself.
fn exchanged(k: &mut ContractWire, ids: u64) {
    k.inputs.swap(0, ids as usize);
    let other = |n: &mut u64| {
        if *n == 0 || *n == ids {
            *n = ids - *n;
        }
    };
    k.inputs
        .iter_mut()
        .filter_map(|p| p.mirror.as_mut())
        .for_each(other);
    let operand = |o: &mut OperandWire| match o {
        OperandWire::Input(n)
        | OperandWire::Carry { init: n, .. }
        | OperandWire::Extended { init: n, .. } => other(n),
        OperandWire::Body(_) => {}
    };
    k.body
        .iter_mut()
        .flat_map(|n| &mut n.args)
        .for_each(operand);
    k.outputs.iter_mut().for_each(|o| operand(&mut o.source));
}

/// The plan's buffer that stands for the declaration's `name`.
fn buffer_of(o: &DeclarationOriginWire, name: &str) -> coral_plan_schema::ids::BufferIxWire {
    let d = declared(&o.name, o.variant, &o.sizes).expect("its declaration");
    o.places[d
        .buffers
        .iter()
        .position(|r| r.name.ends_with(name))
        .expect("a buffer of that name")]
    .buffer
}

/// **A family is taken as it is served, and refused with another input where the experts stand**:
/// the two ports exchanged throughout, so that nothing in the plan disagrees; one port more; the
/// port on another table of the step; and an origin that names another kernel that sorts. For each
/// contract of the kernel, at every size.
fn only_the_experts_place((target, verdict, kernel, ids, another): SortingFamily) {
    let (t, config) = TARGETS
        .iter()
        .find(|(t, _)| t.name == target)
        .expect("a served target");
    let built = started(t, config).expect("its plans").plans;
    let of_kernel =
        |o: &Option<DeclarationOriginWire>| o.as_ref().is_some_and(|o| o.name == kernel);
    let mine: Vec<usize> = (0..built.origins.len())
        .filter(|c| of_kernel(&built.origins[*c]))
        .collect();
    assert!(!mine.is_empty(), "{target}: no plan runs {kernel}");
    let runs = |c: usize| {
        let in_plan = |p: &PlanWire| p.units.iter().any(|u| u.contract.0 == c as u64);
        built
            .deployment
            .plans
            .iter()
            .position(in_plan)
            .expect("a plan that runs it")
    };
    let mine: Vec<((usize, usize), ContractWire, DeclarationOriginWire)> = mine
        .into_iter()
        .map(|c| {
            (
                (runs(c), c),
                built.deployment.contracts[c].clone(),
                built.origins[c].clone().expect("its origin"),
            )
        })
        .collect();
    let mut plans = PlacingPlans {
        deployment: deployment_of(built.deployment),
        origins: origins_of(built.origins),
    };
    for (at, k, o) in &mine {
        let what = format!("{target}, contract {}", at.1);
        let d = declared(&o.name, o.variant, &o.sizes).expect("its declaration");
        assert_eq!(d.placement_ports, [ids], "{what}");
        assert!(
            matches!(verdict(&plans, *at), DeclaredVerdict::Declared),
            "{what} as it is served"
        );

        let mut refused =
            |how: &str,
             cause: Option<&str>,
             change: &dyn Fn(&mut ContractWire, &mut DeclarationOriginWire)| {
                let (mut other, mut from) = (k.clone(), o.clone());
                change(&mut other, &mut from);
                let said = plans.with(verdict, *at, other, from);
                assert!(
                    matches!(said, DeclaredVerdict::Lacks(why) if cause.is_none_or(|c| why == c)),
                    "{what}, {how}: it is taken, or for another reason"
                );
            };
        refused(
            "the row in the place of the experts",
            Some(not_as_declared()),
            &|k, _| exchanged(k, ids),
        );
        refused("one port more", Some(not_as_declared()), &|k, _| {
            k.inputs.push(k.inputs[0].clone())
        });
        let starts = buffer_of(o, "starts");
        refused(
            "the experts' port on another table",
            Some(not_as_declared()),
            &|k, _| {
                k.inputs[ids as usize].view.cells[0].buffer = starts;
            },
        );
        refused(
            "an origin that names a kernel that the card does not have",
            Some(not_made_for()),
            &|_, o| {
                o.name = "a_kernel_of_no_card".into();
            },
        );
        refused(
            "an origin that names another family's kernel",
            None,
            &|_, o| o.name = another.into(),
        );
        assert!(
            matches!(verdict(&plans, *at), DeclaredVerdict::Declared),
            "{what}: its own is back"
        );
    }
    println!(
        "{target}: {} contracts of {kernel}, each taken once and refused five times",
        mine.len()
    );
}
