//! **Each step of a request is let go once.** The session keeps the name of a step until its caller
//! lets it go: it lets none go by itself, and refuses to let one go twice. So who drives a request
//! has to let its root, its prompt's last step and each round go, each once, however the request
//! ends. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_execution::session::control::{CallErr, CallRefusal};
use coral_runtime_session::execution_state::names::StepName;
use external_block_run::model::Words;
use external_block_run::{cases, rounds, with_session, Client, Live};

/// The step is there, goes, and is there no more: a second time is refused by name.
fn goes_once(live: &mut Live<'_>, what: &str, s: StepName) {
    assert!(live.knows(s), "{what}: gone before anybody let it go");
    assert_eq!(live.let_go(s), Ok(()), "{what}");
    assert!(!live.knows(s), "{what}: still there");
    assert_eq!(
        live.let_go(s),
        Err(CallErr::Refused(CallRefusal::NotLive)),
        "{what}, a second time"
    );
}

/// All that `c` has yet: its root, its prompt's last step and its last round.
fn rest_goes_once(live: &mut Live<'_>, c: &Client) {
    goes_once(live, "the root", c.root);
    goes_once(
        live,
        "the prompt's last step",
        c.input.expect("the prompt went"),
    );
    if let Some(s) = c.rounds.last() {
        goes_once(live, "the last round", *s);
    }
}

/// The next request in slot 0 gets the reference's blocks.
fn next_is_right(live: &mut Live<'_>) {
    let case = &cases()[0];
    let mut c = live.begin(&case.prompt, 0);
    for want in &case.blocks {
        assert_eq!(live.next(&mut c).0, *want);
    }
    assert_eq!(c.heard(), (case.blocks[rounds() - 1].clone(), true));
    live.free(&mut c);
}

/// A round is let go once the next one is there, as a slot does it, and the prompt's last step
/// stays to the end. Red if a round needs an older round than the one before it, or if the session
/// lets a step go as the request ends.
#[test]
fn each_step_is_let_go_once_at_a_normal_end() {
    let case = &cases()[4];
    with_session(Words::Narrow, |mut live| {
        let mut c = live.begin(&case.prompt, 0);
        for (round, want) in case.blocks.iter().enumerate() {
            let before = c.rounds.last().copied();
            assert_eq!(live.next(&mut c), (want.clone(), round + 1 == rounds()));
            if let Some(s) = before {
                goes_once(&mut live, "the round before", s);
            }
        }
        assert!(live.leave_slot(&c));
        rest_goes_once(&mut live, &c);
        assert_eq!(c.heard(), (case.blocks[rounds() - 1].clone(), true));
        next_is_right(&mut live);
        live.close();
    });
}

/// Red if a step cannot go while its record is on its way, if the record's end gives one back or
/// takes one away, or if the slot is spoiled for the next one.
#[test]
fn each_step_is_let_go_once_if_the_client_leaves_with_its_prompt_on_its_way() {
    let case = &cases()[4];
    with_session(Words::Narrow, |mut live| {
        let mut c = live.enter(&case.prompt, 0);
        live.leave(&c);
        rest_goes_once(&mut live, &c);
        live.wait();
        assert!(
            !live.knows(c.root) && !live.knows(c.input.expect("the prompt went")),
            "the record's end brings none back"
        );
        assert!(live.leave_slot(&c));
        assert_eq!(c.heard(), (vec![], false));
        next_is_right(&mut live);
        live.close();
    });
}

/// Red as at a normal end.
#[test]
fn each_step_is_let_go_once_if_the_client_leaves_between_two_rounds() {
    let case = &cases()[4];
    with_session(Words::Narrow, |mut live| {
        let mut c = live.begin(&case.prompt, 0);
        assert_eq!(live.next(&mut c), (case.blocks[0].clone(), false));
        live.leave(&c);
        rest_goes_once(&mut live, &c);
        assert!(live.leave_slot(&c));
        assert_eq!(c.heard(), (vec![], false));
        next_is_right(&mut live);
        live.close();
    });
}

/// The block of the second round comes back for nobody. It is told good all the same: the session
/// judges a whole block by the rule, and asks for no word. Red as with a prompt on its way, and if
/// a block that nobody waits for is called a fault.
#[test]
fn each_step_is_let_go_once_if_the_client_leaves_with_a_round_on_its_way() {
    let case = &cases()[4];
    with_session(Words::Narrow, |mut live| {
        let mut c = live.begin(&case.prompt, 0);
        assert_eq!(live.next(&mut c), (case.blocks[0].clone(), false));
        live.ready(&c);
        let parents = c.follows();
        let sent = live
            .round(&mut c, &parents)
            .unwrap_or_else(|e| panic!("the second round: {e:?}"));
        goes_once(&mut live, "the first round", c.rounds[0]);
        c.rounds.extend(sent.steps[0].steps.last());
        live.leave(&c);
        rest_goes_once(&mut live, &c);
        live.wait();
        assert!(
            live.was_good(&sent),
            "a block that the rule can use, for nobody"
        );
        assert!(live.leave_slot(&c));
        assert_eq!(c.heard(), (vec![], false));
        next_is_right(&mut live);
        live.close();
    });
}

/// **What comes of a prompt's last step that is let go too early**, as a slot would do that keeps
/// one step alone: the first round still ran, and the second is refused. So the tests above are not
/// right by a session that needs that step no more.
#[test]
fn no_second_round_goes_once_the_prompts_last_step_was_let_go() {
    let case = &cases()[4];
    with_session(Words::Narrow, |mut live| {
        let mut c = live.begin(&case.prompt, 0);
        assert_eq!(live.next(&mut c), (case.blocks[0].clone(), false));
        goes_once(
            &mut live,
            "the prompt's last step",
            c.input.expect("the prompt is in"),
        );
        live.ready(&c);
        let parents = c.follows();
        assert_eq!(
            live.round(&mut c, &parents).err(),
            Some(CallErr::Refused(CallRefusal::NotLive))
        );
        live.leave(&c);
        assert!(live.leave_slot(&c));
        next_is_right(&mut live);
        live.close();
    });
}
