//! **`verify_plan` refuses a kernel that was captured for fewer rows than the plan gives it**,
//! whatever the builder says. A record of 32 requests with up to four tokens each may have 64
//! outputs. Each kernel after the table of picks in turn launches for 32 rows, as one captured for
//! one token a request does. The buffers stay as long as the next kernel needs them, so a look at
//! their lengths does not find it: the rows after the 32nd would hold what an earlier record left
//! there.
use coral_plan_ir::data::{ContractData, DeploymentData, VarData};
use coral_plan_ir::ids::ParamIx;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::copy::HOST_COPY_DIGEST;
use coral_test_plans::tiny::model;
use coral_test_plans::tiny::paged::{build_for_rule, Linked, CLASSES};
use std::num::NonZeroU64;

/// The parameter that counts the outputs of a record.
const PICKS: ParamIx = ParamIx(3);

fn refusal(d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<Linked>(&model_of(model().expect("model").data), d).err()
}

/// Whether `c` is a kernel's, and no copy's, and its first output has a row for each pick. The
/// host's copy of the words that a record stages is one launch without another device too.
fn after_picks(c: &ContractData) -> bool {
    let kernel = c.events[0]
        .launches
        .iter()
        .all(|l| l.peer.is_none() && l.digest[..] != HOST_COPY_DIGEST[..]);
    kernel
        && c.outputs
            .first()
            .is_some_and(|o| matches!(o.view.bounds[0].terms[..], [(1, VarData::Param(PICKS))]))
}

#[test]
fn a_kernel_captured_for_fewer_rows_than_its_record_has_is_refused() {
    let width = NonZeroU64::new(4).expect("4");
    let d = ReadPlans::from(build_for_rule(2, width).expect("plans")).deployment;
    let first = &d.plans[0];
    assert_eq!(
        first.frame.params[3],
        (0, 64),
        "a record of the first class may give a word from each of its rows"
    );
    assert_eq!(refusal(&d), None);
    let mut found = 0;
    for k in first.units.iter().map(|u| u.contract.0 as usize) {
        if !after_picks(&d.contracts[k]) {
            continue;
        }
        found += 1;
        let mut small = d.clone();
        for v in &mut small.contracts[k].events[0].writes {
            assert_eq!(
                v.bounds[0].constant, CLASSES[0].tokens as i64,
                "it writes a row for each pick"
            );
            v.bounds[0].constant = CLASSES[0].requests as i64;
        }
        let why = refusal(&small);
        println!("contract {k}: {why:?}");
        assert!(
            matches!(
                &why,
                Some(Refusal::Failed {
                    rule: Rule::Contract,
                    ..
                })
            ),
            "contract {k}: {why:?}"
        );
    }
    assert_eq!(found, 3, "the gather, the head and the sampler");
}
