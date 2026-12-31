//! **A collective's launches stand on the ranks that the plan's group gives them**, on the plans of
//! the real Llama 3.1 8B on two MI210s: with the two halves exchanged each GPU would hand in its
//! part at the other's place, and the gathered halves would lie the wrong way around. The two
//! launches have one form but for their ranks, so the check of the plans may take them.
use crate::plans;
use coral_test_plans::libraries::LmLibrary;
use coral_model_llama31::Llama31;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_test_plans::made_up::Kernels;
use coral_test_plans::admission::{Admission, StartAnswer};
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::{config, read};

/// `right` with `change` made to each launch of its collectives, in the contracts that `of` takes;
/// and how many were changed.
fn changed(
    right: &DeploymentData,
    of: impl Fn(usize) -> bool,
    change: impl Fn(&mut LaunchData),
) -> (DeploymentData, usize) {
    let mut d = right.clone();
    let mut n = 0;
    for (_, c) in d.contracts.iter_mut().enumerate().filter(|(c, _)| of(*c)) {
        for l in c
            .events
            .iter_mut()
            .flat_map(|e| &mut e.launches)
            .filter(|l| l.comm.is_some())
        {
            change(l);
            n += 1;
        }
    }
    (d, n)
}

/// **The halves exchanged are refused**, in every collective of the plans and in one alone; as they
/// are, the same plans open.
#[test]
fn a_collective_with_its_ranks_exchanged_does_not_open() -> Result<(), String> {
    let right = &plans(2)?.deployment;
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    let start = Admission::<LmLibrary<Kernels>>::of(&model, right)?;
    let joins = |c: usize| {
        right.contracts[c]
            .events
            .iter()
            .flat_map(|e| &e.launches)
            .any(|l| l.comm.is_some())
    };
    let one = (0..right.contracts.len())
        .find(|c| joins(*c))
        .ok_or("two GPUs without a collective")?;
    let every: &dyn Fn(usize) -> bool = &|_| true;
    let alone: &dyn Fn(usize) -> bool = &|c| c == one;
    for (what, of) in [("every collective", every), ("one collective", alone)] {
        let (d, n) = changed(right, of, |l| l.rank = 1 - l.rank);
        assert!(n >= 2, "{what}: {n} launches");
        let says = start.says(&d);
        println!("{what}, {n} launches: {says:?}");
        assert_ne!(says, StartAnswer::Opens, "{what}");
    }
    Ok(())
}

/// **A rank's launch that is handed the other rank's buffers is refused**: they lie on the other
/// GPU. Each launch keeps its rank and its GPU, and the two exchange what they are handed.
#[test]
fn a_collective_with_the_other_ranks_buffers_does_not_open() -> Result<(), String> {
    let right = &plans(2)?.deployment;
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    let start = Admission::<LmLibrary<Kernels>>::of(&model, right)?;
    let mut d = right.clone();
    let mut n = 0;
    for e in d.contracts.iter_mut().flat_map(|c| &mut c.events) {
        let mut pair: Vec<&mut LaunchData> =
            e.launches.iter_mut().filter(|l| l.comm.is_some()).collect();
        if let [a, b] = pair.as_mut_slice() {
            std::mem::swap(&mut a.args, &mut b.args);
            n += 1;
        }
    }
    assert!(n > 0, "no collective of two launches in one event");
    let says = start.says(&d);
    println!("{n} collectives with exchanged buffers: {says:?}");
    assert_ne!(says, StartAnswer::Opens);
    Ok(())
}
