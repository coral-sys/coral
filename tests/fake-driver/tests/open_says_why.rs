//! **A refused start says what the engine found** (compiled only with `--cfg coral_fake_driver`):
//! the whole startup over the small model of `open_mi210.rs`, with one plan changed so that the
//! plan verifier takes it and the engine does not. The text ends with the engine's own reason, the
//! plan's number in it. What each kind of refusal says is in coral-runtime-serving's
//! `refused/says_why.rs`.
#![cfg(coral_fake_driver)]
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire};
use startup::open;

#[path = "support/open_mi210.rs"]
mod startup;

/// Why startup refuses the right config changed by `edit`, before it asks for a GPU.
fn session_refusal(edit: impl FnOnce(&mut OpenConfig)) -> Result<String, String> {
    match open(|c, _| edit(c))? {
        (Some(OpenRefusedWire::Session { why }), 0) => Ok(why),
        other => Err(format!(
            "not a refusal of the session before a GPU opens: {other:?}"
        )),
    }
}

/// Plan 0 brings its output back to the host, and nobody reads it: the unit that did is out, with
/// the fact that it read.
#[test]
fn a_plan_whose_output_nobody_reads_is_named() -> Result<(), String> {
    let why = session_refusal(|c| {
        let plan = &mut c.plan.plans[0];
        (plan.units.pop(), plan.exit.pop(), plan.exit_srcs.pop());
    })?;
    assert_eq!(
        why,
        "a plan has no form that a record of the session can run (Readbacks { plan: 0, have: 1 })"
    );
    Ok(())
}

/// Of all plans only the one that loads the weights is left.
#[test]
fn plans_that_answer_nobody_are_told_so() -> Result<(), String> {
    let why = session_refusal(|c| {
        let load = usize::try_from(c.load_plan).unwrap_or(usize::MAX);
        c.plan.plans = vec![c.plan.plans[load].clone()];
        c.load_plan = 0;
    })?;
    assert_eq!(
        why,
        "a plan has no form that a record of the session can run (NoOutput)"
    );
    Ok(())
}

/// A row of a request's input is one token; of two, the model's input leaf is not as long.
#[test]
fn a_leaf_of_another_length_is_named() -> Result<(), String> {
    let why = session_refusal(|c| c.input_token_shape = vec![2])?;
    assert_eq!(why, "a client leaf is not as long as the values it is given (ClientLeaf(LeafLength(NodeIx(0))))");
    Ok(())
}
