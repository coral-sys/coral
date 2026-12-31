//! The H100's norm at the end of a recurrent layer, through the plan verifier's `verify_contract`,
//! at several numbers of rows, and refused where the buffer between its two launches is too short.
use crate::mi210_verify_contract::deployment;
use coral_kernel_h100::contracts::rows::gate::recurrent_norm;
use coral_test_plans::contracts::contract_of;
use coral_plan_ir::ids::{PlanIx, UnitIx};
use coral_plan_ir::refusal::Refusal;
use coral_plan_analysis::contract_check::LEAVES_BUFFER;
use coral_plan_verifier::verify::verify_contract;
use coral_plan_schema::ids::ParamIxWire;

/// The check's answer at `rows` rows, with the bytes `short` taken off the dense gate rows: why it
/// is refused, and at which buffer.
fn check(rows: usize, short: i64) -> Result<(), (&'static str, Option<&'static str>)> {
    let variant = recurrent_norm::variant(0, ParamIxWire(0), rows).expect("a row of the table");
    let names: Vec<_> = variant
        .buffers()
        .expect("buffers")
        .into_iter()
        .map(|(_, name, _, _)| name)
        .collect();
    let mut bytes: Vec<_> = variant
        .bytes()
        .expect("sizes")
        .into_iter()
        .map(|(_, n, _)| n.expect("a sized buffer") as i64)
        .collect();
    bytes[names
        .iter()
        .position(|n| *n == "dense")
        .expect("the dense rows")] -= short;
    let d = deployment(
        contract_of(variant.contract().expect("a contract")),
        bytes,
        vec![(1, rows as i64)],
    );
    match verify_contract(&d, PlanIx(0), UnitIx(0)) {
        Ok(_) => Ok(()),
        Err(Refusal::Failed { cause, site, .. }) => {
            Err((cause, site.buffer.map(|b| names[b.0 as usize])))
        }
        Err(e) => panic!("{rows} rows: {e:?}"),
    }
}

#[test]
fn the_norm_passes_the_check_and_not_in_a_short_buffer() {
    for rows in [1, 4, 32, 256] {
        assert_eq!(check(rows, 0), Ok(()), "{rows} rows");
        assert_eq!(
            check(rows, 2),
            Err((LEAVES_BUFFER, Some("dense"))),
            "{rows} rows"
        );
    }
}
