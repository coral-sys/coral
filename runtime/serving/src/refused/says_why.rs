//! A refused startup says what the engine found, not only which check refused. What a whole startup
//! says over a changed plan is in tests/fake-driver/tests/open_says_why.rs.
use super::startup;
use coral_runtime_execution::session::names::edges::{EdgeFault, EdgeRefused};
use coral_runtime_execution::session::names::every_plan::PlanRefused;
use coral_runtime_execution::session::names::served::{StageRefused, UseFault};
use coral_runtime_execution::session::opened::OpenFault;
use coral_runtime_execution::session::opened_plans::OpenRefusal;
use coral_runtime_execution::session::opened_rule::RuleRefusal;
use coral_runtime_execution::session::startup::VerifiedStartupError;
use coral_runtime_table_checks::staged_facts::record_open::PlanPlacesFault;
use coral_runtime_runner::loader::entry::EntryFactRefusal;
use coral_plan_schema::open::OpenRefusedWire;

/// **Each check's sentence ends with what the check found**: the plan, the unit, the port or the
/// stage, and the engine's reason. A sentence alone fails here. `VerifiedStartupError::Windows`
/// holds a type of a crate that this one does not use, so its text is tested in
/// coral-runtime-execution's `session/startup/says_why.rs`.
#[test]
fn each_refusal_ends_with_what_was_found() {
    let edge = EdgeRefused {
        plan: 3,
        unit: 14,
        port: 2,
        why: EdgeFault::Back,
    };
    let stage = PlanRefused {
        plan: 5,
        why: StageRefused {
            stage: 1,
            why: UseFault::Pick,
        },
    };
    for (refusal, says) in [
        (
            VerifiedStartupError::Plans(OpenRefusal::Places { plan: 0, why: PlanPlacesFault::ExitIndex }),
            "a plan has no form that a record of the session can run (Places { plan: 0, why: ExitIndex })",
        ),
        (VerifiedStartupError::Rule(RuleRefusal::Width), "the decode table gives no rule of this session's kind (Width)"),
        (
            VerifiedStartupError::Edges(edge),
            "a port's key stands for another edge than the rule's (EdgeRefused { plan: 3, unit: 14, port: 2, why: Back })",
        ),
        (
            VerifiedStartupError::Stages(stage),
            "a stage does not serve what a plan's records name with it (PlanRefused { plan: 5, why: StageRefused { stage: 1, why: Pick } })",
        ),
        (
            VerifiedStartupError::Outputs,
            "a leaf has no value from the rule, or a plan's output is not one host read of integer words (Outputs)",
        ),
    ] {
        assert_eq!(startup(refusal), OpenRefusedWire::Session { why: says.to_string() });
    }
}

/// An entry fact of the load plan that is no weight says why, and keeps the fact's number.
#[test]
fn a_fact_that_is_no_weight_says_why() {
    let refusal = VerifiedStartupError::Plans(OpenRefusal::CheckpointLoad(OpenFault::Entry(
        7,
        EntryFactRefusal::Size,
    )));
    let why = "an entry fact of the load plan is no weight as its file stores it (Size): the fact"
        .to_string();
    assert_eq!(
        startup(refusal),
        OpenRefusedWire::Checkpoint {
            why,
            numbers: vec![7]
        }
    );
}
