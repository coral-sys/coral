//! What is asked of merged steps over several ranks, for the test programs that build their plans.
use super::plants::{Fault, FAULTS};
use super::stand_in::{is_join, joins, merged_by, not_joins, told};
use coral_kernel_tpu_declarations::{ChipKind, TpuKernels};
use coral_plan_devices::declared::no_program;
use coral_plan_schema::data::{DeploymentWire, OperandWire};
use coral_plan_schema::token_step::TokenModel;
use coral_plan_verifier::model_wire::model_of;
use coral_planner_lm::merge::{in_programs, HowFar};
use coral_planner_lm::plan::Plans;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::made_up::{refusal, undeclared, Kernels};
use coral_test_plans::read::checked;
use std::time::Instant;

/// **The steps of `plans`, each merged as far as `far` says, are the join of their parts**, each
/// step size, and the plan verifier takes them. Printed: how many units, how many operands go on
/// behind the rows from before the step, and for each merged unit whether it is that join.
pub(crate) fn merged_steps_are_joins(
    name: &str,
    (model, plans): (TokenModel, Plans),
    far: HowFar<'_>,
) {
    let old = plans.deployment.clone();
    let m = merged_by(plans, far);
    let units = told(name, &old, &m);
    let all = joins(&old, &m);
    let extended = |a: &&OperandWire| matches!(a, OperandWire::Extended { .. });
    let mut on = 0;
    for j in &all {
        let args = j.contract.body.iter().flat_map(|n| &n.args);
        let goes_on = args.filter(extended).count();
        on += goes_on;
        let (p, at) = j.at;
        println!(
            "WHOLE {name}, {:?}, unit {at} of {}: {} parts, {goes_on} operands go on, {:?}",
            m.plans.plans[p].role,
            m.plans.deployment.plans[p].units.len(),
            j.parts.len(),
            is_join(j, &j.contract),
        );
    }
    let not = not_joins(&all);
    let wrong_ones: usize = not.values().sum();
    println!(
        "WHOLE {name}: units {units:?}, {} of {} merged units are the join of their parts",
        all.len() - wrong_ones,
        all.len()
    );
    let began = Instant::now();
    let model = model_of(model.reference.data);
    let said = refusal::<LmLibrary<Kernels>>(&model, &checked(&m.plans.deployment));
    println!("WHOLE {name}: checked in {:?}: {said:?}", began.elapsed());
    assert_eq!(said, Ok(None), "{name}");
    assert!(not.is_empty(), "{name}: {not:?}");
    assert!(all.len() >= 2 && on > 0, "{name}: nothing is asked");
}

/// **The steps of `plans`, merged as far as `far` says, against the mesh's own declarations, right
/// and wrong.** At least one of them is a whole step. Each names a program that no table has, so
/// the right ones lack that alone. Each of [`FAULTS`] that lies in a contract is refused before a
/// program is looked for: the contract is not the join of its parts.
pub(crate) fn wrong_steps_are_no_joins<K: ChipKind>(name: &str, plans: Plans, far: HowFar<'_>) {
    let plans = in_programs(plans, far, &|_, _| Some([7; 32]));
    let plans = plans.unwrap_or_else(|e| panic!("{e:?}"));
    let right = &plans.deployment;
    let says = |d: &DeploymentWire| {
        undeclared::<LmLibrary<TpuKernels<K>>>(&checked(d), plans.origins.clone())
    };
    assert_eq!(says(right), Some(no_program()), "the right plans");
    let ask = |f: &Fault| {
        let mut d = right.clone();
        (f.plant)(&mut d);
        assert!(d != *right, "{}: nothing is planted", f.name);
        let said = says(&d);
        println!("FAULT of {name}, {}: {said:?}", f.name);
        said == Some(f.declared.map_or_else(no_program, |why| why()))
    };
    let faults: Vec<&Fault> = FAULTS.iter().collect();
    let wrong: Vec<&str> = std::thread::scope(|s| {
        let some = faults.chunks(FAULTS.len().div_ceil(5));
        let asked: Vec<_> = some
            .map(|fs| {
                let ask = &ask;
                let wrong = move || {
                    fs.iter()
                        .filter(|f| !ask(f))
                        .map(|f| f.name)
                        .collect::<Vec<_>>()
                };
                s.spawn(wrong)
            })
            .collect();
        let each = asked.into_iter().map(|a| a.join().expect("an answer"));
        each.flatten().collect()
    });
    println!(
        "{} of {} faults of {name} have their verdict",
        FAULTS.len() - wrong.len(),
        FAULTS.len()
    );
    assert!(wrong.is_empty(), "{wrong:?}");
}
