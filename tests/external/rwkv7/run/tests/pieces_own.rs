//! RWKV-7 with prompts in pieces: what a request would hear that went on from the state of another
//! one that has left, or is beside it with a third, and that a plan which lets it is refused. More
//! of both is in `pieces.rs`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_ir::refusal::{Refusal, Rule};
use rwkv7_model::Rwkv7;
use rwkv7_run::reference;
use rwkv7_run::pieces::{cases, Case};
use rwkv7_run::pieces_own::{after_one_left, judged, together_with, Wrong};
use rwkv7_run::served::{start_with, Server};
use rwkv7_run::watch::Fault;

fn server(slots: u32) -> Server<Rwkv7> {
    start_with::<Rwkv7, _, _>(slots, 16, |c| assert!(c.stores.is_empty()))
        .unwrap_or_else(|n| panic!("no start: {:?}", n.why))
}

fn long() -> Vec<Case> {
    cases(&reference(), "long")
}

/// The one of `n` tokens.
fn of(all: &[Case], n: usize) -> &Case {
    all.iter().find(|c| c.prompt.len() == n).expect("a case")
}

/// Planted: in each record the first two of its requests find each other's states. Of three prompts
/// side by side in pieces at least two hear other tokens, and without the fault each its own.
#[test]
fn of_three_side_by_side_the_exchanged_ones_hear_other_tokens() {
    let all = long();
    let three = [of(&all, 65), of(&all, 64), of(&all, 63)];
    assert_eq!(
        together_with(server(3), &three, Fault::None),
        (vec![true; 3], 0)
    );
    let (heard, struck) = together_with(server(3), &three, Fault::Exchanged);
    assert!(struck > 0);
    assert!(heard.iter().filter(|own| !**own).count() >= 2, "{heard:?}");
}

/// Planted: a prompt's first piece goes on from what its unit held before, here the state of a
/// request that left in the middle of its prompt. The next request is a short one, since a long
/// prompt may outlive what was left. The one that answers beside them keeps its own tokens.
#[test]
fn the_state_of_one_that_left_in_its_prompt_gives_other_tokens() {
    let (all, short) = (long(), cases(&reference(), "cases"));
    let run = |fault| {
        let of = [of(&all, 300), of(&all, 2)];
        after_one_left(server(2), &short[4], of, fault)
    };
    assert_eq!(run(Fault::None), ([true; 2], 0));
    let (heard, struck) = run(Fault::LeftOver);
    assert_eq!((heard, struck > 0), ([true, false], true));
}

/// A plan in which a piece finds the state of the next request in the record is refused, also where
/// the plan starts from the same wrong state. By its name: that is not of the first token of the
/// piece. By its place: for the last request the word of the next one is none that the record's
/// facts speak of.
#[test]
fn a_plan_with_the_next_requests_state_is_refused() {
    let (said, units, facts) = judged::<Rwkv7>(Wrong::Nothing);
    assert!(said.is_none() && units > 0 && facts > 0, "{said:?}");
    let name = "the name of a port's member reads more than the item, the member and the item's pinned coordinate, or is not one for all tokens of a request";
    let place = "the points of a port are not shown to be one for each element of its members, or a cell loads an index word that is not shown to be written";
    for (wrong, why) in [
        (Wrong::Name, name),
        (Wrong::NameAgreed, name),
        (Wrong::Place, place),
        (Wrong::PlaceAgreed, place),
    ] {
        let (said, ..) = judged::<Rwkv7>(wrong);
        let by = matches!(&said, Some(Refusal::Failed { rule: Rule::Bindings, cause, .. }) if cause.starts_with(why));
        assert!(by, "{wrong:?}: {said:?}");
    }
}
