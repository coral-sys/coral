//! Tests of the text of a startup refusal. The sentence that a server puts before it, and the other
//! kinds of refusal, are in coral-runtime-serving's `refused/says_why.rs`.
use super::{GroupInput, VerifiedStartupError, SourceNotHeld};

/// A refused window names the stage, the node and the input. A refusal without such details gives
/// only its own name.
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
    let group = VerifiedStartupError::Group(GroupInput { node: 40, input: 1 });
    assert_eq!(group.to_string(), "GroupInput { node: 40, input: 1 }");
    assert_eq!(VerifiedStartupError::Format(1).to_string(), "Format(1)");
    assert_eq!(VerifiedStartupError::Outputs.to_string(), "Outputs");
}
