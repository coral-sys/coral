//! Tests of the text of a startup refusal. The sentence that a server puts before it, and the other
//! kinds of refusal, are in coral-runtime-serving's `refused/says_why.rs`.
use super::fed_token::FedOutputRefused;
use super::{GroupInput, VerifiedStartupError, SourceNotHeld};
use coral_plan_ir::ids::UnitIx;
use coral_plan_ir::refusal::Site;
use coral_plan_ir::word_join::{JoinFault, JoinRefusal};

/// A refused window names the stage, the node and the input; a refused join the plan, the unit and
/// the body node; a refused token of a later step the cause and the output. A refusal without such
/// details gives only its own name.
#[test]
fn a_refusal_says_what_the_check_found() {
    let window = VerifiedStartupError::Windows(SourceNotHeld {
        stage: 1,
        node: 40,
        input: 2,
    });
    assert_eq!(
        window.to_string(),
        "SourceNotHeld { stage: 1, node: 40, input: 2 }"
    );
    let join = VerifiedStartupError::Join(JoinRefusal::Unit {
        plan: 4,
        unit: 5,
        why: JoinFault::ReadsBesideJoin { node: 17 },
    });
    assert_eq!(
        join.to_string(),
        "Unit { plan: 4, unit: 5, why: ReadsBesideJoin { node: 17 } }"
    );
    let output = VerifiedStartupError::FedOutput(FedOutputRefused {
        cause: "no number",
        site: Site {
            plan: Some(4),
            unit: Some(UnitIx(5)),
            port: Some(2),
            ..Site::none()
        },
    });
    assert_eq!(
        output.to_string(),
        "FedOutputRefused { cause: \"no number\", site: Site { plan: Some(4), unit: Some(UnitIx(5)), contract: None, buffer: None, port: Some(2), node: None } }"
    );
    let group = VerifiedStartupError::Group(GroupInput { node: 40, input: 1 });
    assert_eq!(group.to_string(), "GroupInput { node: 40, input: 1 }");
    assert_eq!(VerifiedStartupError::Format(1).to_string(), "Format(1)");
    assert_eq!(VerifiedStartupError::Outputs.to_string(), "Outputs");
}
