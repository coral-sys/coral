//! The paged key and value memory of the real Llama 3.1 8B plans, on one and on two MI210s, as the
//! builder writes them: every attention port and every key or value write passes the plan
//! verifier's check. The catalog's contracts alone do not show this, because the builder puts a
//! step's small tables together in one upload block, so none of them starts at word 0.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use crate::plans;
use coral_plan_ir::data::{AffineData, LinearData};
use coral_planner_lm::plan::PlanRole;
use coral_plan_units::unit::StartAnswers;
use coral_plan_units::one_output::check_out_exact;
use coral_plan_units::port_points::UnitAsked;
use coral_plan_units::read_check::find_read;
use coral_test_plans::read::ReadPlans;
use std::collections::BTreeMap;

const LAYERS: usize = 32;

/// How many reads and writes pass, and how many reads load the query starts past word 0; refusals
/// by cause.
#[derive(Default, Debug, PartialEq, Eq)]
struct Verdicts {
    reads: usize,
    inside: usize,
    writes: usize,
    refused: BTreeMap<&'static str, usize>,
}

/// Of every plan but the one that loads the weights: a launch there that stores a weight by input
/// gives an output of five coordinates too, and no page.
fn verdicts(of: &ReadPlans) -> Verdicts {
    let (mut v, d) = (Verdicts::default(), &of.deployment);
    // One member an item: a computed value.
    let one = AffineData {
        linear: LinearData {
            constant: 1,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    for (p, _) in d
        .plans
        .iter()
        .zip(&of.plans)
        .filter(|(_, x)| x.role != PlanRole::Load)
    {
        for u in &p.units {
            let (k, b) = (&d.contracts[u.contract.0 as usize], &u.binding);
            // A paged read has six coordinates, a paged write five.
            for port in k.inputs.iter().filter(|p| p.view.rank == 6) {
                match find_read(
                    port,
                    &k.items,
                    &k.events[0].int_pre,
                    &p.frame.params,
                    &mut 0,
                )
                .map(|x| (x.b, x.n))
                {
                    Ok((starts, _)) => {
                        v.reads += 1;
                        v.inside += usize::from(starts.at > 0);
                    }
                    Err(cause) => *v.refused.entry(cause).or_default() += 1,
                }
            }
            for (o, x) in k.outputs.iter().enumerate().filter(|o| o.1.view.rank == 5) {
                let elems = x.view.bounds[2].constant as u64;
                let mut before = StartAnswers::new();
                let h = before.points.given(&p.frame.params, &k.events[0].int_pre);
                let of = (o, &one, elems);
                match check_out_exact(
                    &p.frame,
                    k,
                    b,
                    of,
                    &mut UnitAsked::new(h),
                    &mut before,
                    &mut 0,
                ) {
                    Ok(()) => v.writes += 1,
                    Err(cause) => *v.refused.entry(cause).or_default() += 1,
                }
            }
        }
    }
    v
}

fn check(p: &ReadPlans, devices: usize) {
    let serving = p
        .plans
        .iter()
        .filter(|x| matches!(x.role, PlanRole::Serving(_)))
        .count();
    // Keys and values, in every layer, on every device.
    let each = 2 * LAYERS * devices * serving;
    let v = verdicts(p);
    assert_eq!(
        (v.refused, v.reads, v.writes),
        (BTreeMap::new(), each, each)
    );
    assert!(
        v.inside > 0,
        "no table lies inside a block: the test no longer covers that case"
    );
}

#[test]
fn every_paged_access_of_the_real_plans_passes() {
    check(plans(1).expect("one device"), 1);
    check(plans(2).expect("two devices"), 2);
}
