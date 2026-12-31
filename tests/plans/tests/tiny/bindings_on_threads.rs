//! `check_static_bindings` asks the plans on threads: of two wrong plans the first is named,
//! whichever thread ends last.
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::each_part::{Sequential, Threaded};
use coral_plan_ir::ids::ContractIx;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_units::static_bindings::{check_static_bindings, NoMore, CAUSE_NO_CONTRACT};
use coral_test_plans::tiny::paged::build_paged;
use std::sync::Arc;

/// Eight times the tiny model's first plan, the second and the seventh with a last unit of a
/// contract that is not there. One of the two has its units thirty times, so its thread ends last.
/// The refusal is that of the second plan all the same, as it is when the plans are asked one
/// behind the other.
#[test]
fn the_first_wrong_plan_is_named_however_the_threads_end() -> Result<(), String> {
    let right = build_paged()?.deployment;
    let (ns, t) = derive_expansions(&right.reference_graph, &right.cert, &mut 0)
        .map_err(|e| format!("{e:?}"))?;
    let (ns, t) = (Arc::new(ns), Arc::new(t));
    for longer in [1, 6] {
        let mut d = right.clone();
        d.plans = (0..8)
            .map(|q| {
                let mut p = right.plans[0].clone();
                if q == longer {
                    p.units = std::iter::repeat_n(&right.plans[0].units, 30)
                        .flatten()
                        .cloned()
                        .collect();
                }
                if q == 1 || q == 6 {
                    let mut last = p.units[0].clone();
                    last.contract = ContractIx(d.contracts.len() as u64);
                    p.units.push(last);
                }
                p
            })
            .collect();
        let d: &'static DeploymentData = Box::leak(Box::new(d));
        let one_by_one = check_static_bindings(d, (&ns, &t), NoMore { d }, &Sequential, &mut 0);
        let Err(Refusal::Failed {
            rule,
            cause,
            site,
            values,
        }) = &one_by_one
        else {
            return Err("two plans are wrong".into());
        };
        assert_eq!(
            (*rule, *cause, site.plan, values),
            (
                Rule::InputBounds,
                CAUSE_NO_CONTRACT,
                Some(1),
                &vec![d.contracts.len() as i64]
            )
        );
        for most in [2, 6, 16] {
            for _ in 0..4 {
                assert_eq!(
                    check_static_bindings(d, (&ns, &t), NoMore { d }, &Threaded { most }, &mut 0),
                    one_by_one
                );
            }
        }
    }
    assert_eq!(
        check_static_bindings(&right, (&ns, &t), NoMore { d: &right }, &Sequential, &mut 0),
        Ok(())
    );
    Ok(())
}
