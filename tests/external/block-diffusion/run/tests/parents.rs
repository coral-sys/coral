//! **Each wrong parent of a round is refused, by its name**, and after all of them the right one is
//! taken and gives the reference's block. All but one are refused as the round is SENT, and one as
//! its block is DELIVERED. The refusals are those of Coral's session. A test run, not verified.
use coral_runtime_execution::session::control::{CallErr, CallRefusal};
use coral_runtime_session::execution_state::names::StepName;
use coral_model_diffusion::graph::{EDGE_PROMPT, EDGE_ROUND};
use external_block_run::model::Words;
use external_block_run::{cases, rounds, with_session, Client, Live};

/// The parents that a loop could name, and why the session does not take them.
type Wrong = (&'static str, Vec<(u64, StepName)>, CallRefusal);

fn both(before: StepName, input: StepName) -> Vec<(u64, StepName)> {
    vec![(EDGE_PROMPT, input), (EDGE_ROUND, before)]
}

/// The next round of `c` is refused with each of `wrong`. Then it goes with the right parents, and
/// its block is `want`.
fn refused_then_right(live: &mut Live<'_>, c: &mut Client, wrong: Vec<Wrong>, want: &[i64]) {
    live.ready(c);
    for (what, parents, why) in wrong {
        let said = live.round(c, &parents).err();
        println!("round {}, {what}: {said:?}", c.rounds.len() + 1);
        assert_eq!(
            said,
            Some(CallErr::Refused(why)),
            "round {}, {what}",
            c.rounds.len() + 1
        );
    }
    let right = c.follows();
    let sent = live
        .round(c, &right)
        .unwrap_or_else(|e| panic!("the right parents: {e:?}"));
    assert_eq!(live.took(c, &sent).0, want, "round {}", c.rounds.len());
}

#[test]
fn each_wrong_parent_is_refused_by_name_and_the_right_ones_are_taken() {
    let all = cases();
    let (one, other) = (&all[2], &all[3]);
    with_session(Words::Narrow, |mut live| {
        // A request that is over, whose steps are gone.
        let mut gone = live.begin(&all[0].prompt, 2);
        while !live.next(&mut gone).1 {}
        let ended = gone.rounds[0];
        live.free(&mut gone);
        let (mut c, mut b) = (live.begin(&one.prompt, 0), live.begin(&other.prompt, 1));
        assert_eq!(live.next(&mut b).0, other.blocks[0]);
        let (root, input) = (c.root, c.input.expect("the prompt is in"));
        let (its_input, its_round) = (b.input.expect("the prompt is in"), b.rounds[0]);
        let first = vec![
            (
                "no step of the prompt",
                both(root, root),
                CallRefusal::BadBinding,
            ),
            (
                "one parent alone",
                vec![(EDGE_PROMPT, input)],
                CallRefusal::BadBinding,
            ),
        ];
        refused_then_right(&mut live, &mut c, first, &one.blocks[0]);
        let before = c.rounds[0];
        let elsewhere = StepName {
            session: before.session + 1,
            ..before
        };
        let second = vec![
            (
                "the round before alone",
                vec![(EDGE_ROUND, before)],
                CallRefusal::BadBinding,
            ),
            (
                "the round before on both edges",
                both(before, before),
                CallRefusal::BadBinding,
            ),
            (
                "the root in place of the prompt",
                both(before, root),
                CallRefusal::BadBinding,
            ),
            (
                "the edges changed",
                vec![(EDGE_ROUND, before), (EDGE_PROMPT, input)],
                CallRefusal::BadBinding,
            ),
            (
                "another request's prompt",
                both(before, its_input),
                CallRefusal::BadBinding,
            ),
            (
                "another request's round",
                both(its_round, input),
                CallRefusal::BadBinding,
            ),
            (
                "a round of a request that is over",
                both(ended, input),
                CallRefusal::NotLive,
            ),
            (
                "a step of another session",
                both(elsewhere, input),
                CallRefusal::OtherSession,
            ),
        ];
        refused_then_right(&mut live, &mut c, second, &one.blocks[1]);
        let third = vec![(
            "the round before the last one",
            both(before, input),
            CallRefusal::NotStored,
        )];
        refused_then_right(&mut live, &mut c, third, &one.blocks[2]);
        assert_eq!(c.heard(), (one.blocks[rounds() - 1].clone(), true));
        // The other request stood by all the while.
        for (round, block) in other.blocks.iter().enumerate().take(rounds()).skip(1) {
            assert_eq!(live.next(&mut b).0, *block, "round {}", round + 1);
        }
        assert_eq!(b.heard(), (other.blocks[rounds() - 1].clone(), true));
        [&mut c, &mut b].into_iter().for_each(|c| live.free(c));
        live.close();
    });
}

/// A round of a request whose client left is refused, though its steps are still there.
#[test]
fn a_request_that_is_over_gets_no_round() {
    let case = &cases()[1];
    with_session(Words::Narrow, |mut live| {
        let mut c = live.begin(&case.prompt, 0);
        assert_eq!(live.next(&mut c).0, case.blocks[0]);
        live.ready(&c);
        live.leave(&c);
        let parents = c.follows();
        assert_eq!(
            live.round(&mut c, &parents).err(),
            Some(CallErr::Refused(CallRefusal::NotLive))
        );
        live.free(&mut c);
        live.close();
    });
}

/// **The one wrong parent that is not refused as it is sent: the root in place of the round
/// before.** The block begins again from masks. The session marks a request's first round as it is
/// SENT (`first`, held-session submit/notes.rs), and one sent again behind the root has no such
/// mark. So its delivery is refused. It wrote over the first one's block all the same, so the right
/// next round is refused as it is sent. The request does not go on, and its client hears no more.
/// Its slot serves the next one. Here the first round was delivered before.
#[test]
fn no_round_goes_on_once_a_delivered_first_round_began_again() {
    let (case, next) = (&cases()[2], &cases()[0]);
    with_session(Words::Narrow, |mut live| {
        let mut c = live.begin(&case.prompt, 0);
        assert_eq!(live.next(&mut c).0, case.blocks[0]);
        live.ready(&c);
        let again = both(c.root, c.input.expect("the prompt is in"));
        let sent = live
            .round(&mut c, &again)
            .unwrap_or_else(|e| panic!("it is refused as it is sent: {e:?}"));
        let back = live.block(&sent);
        assert_eq!(
            back.block, case.blocks[0],
            "the first round's block once more"
        );
        assert_eq!(
            live.deliver(&c, &back).err(),
            Some(CallErr::Refused(CallRefusal::NotCompleted))
        );
        live.ready(&c);
        let right = c.follows();
        assert_eq!(
            live.round(&mut c, &right).err(),
            Some(CallErr::Refused(CallRefusal::NotStored)),
            "the right second round"
        );
        assert_eq!(c.heard(), (vec![], false), "its client heard nothing");
        live.leave(&c);
        live.free(&mut c);
        let mut n = live.begin(&next.prompt, 0);
        while !live.next(&mut n).1 {}
        assert_eq!(n.heard(), (next.blocks[rounds() - 1].clone(), true));
        live.free(&mut n);
        live.close();
    });
}

/// The same where the first round came back and was not delivered yet, and the other is handed on
/// before it. The one that was sent first counts still.
#[test]
fn a_round_that_begins_again_takes_nobodys_place() {
    let case = &cases()[2];
    with_session(Words::Narrow, |mut live| {
        let mut c = live.begin(&case.prompt, 0);
        let first = both(c.root, c.input.expect("the prompt is in"));
        live.ready(&c);
        let sent = live
            .round(&mut c, &first)
            .unwrap_or_else(|e| panic!("the first round: {e:?}"));
        let one = live.block(&sent);
        c.rounds.extend(sent.steps[0].steps.last());
        live.ready(&c);
        let again = live
            .round(&mut c, &first)
            .unwrap_or_else(|e| panic!("it is refused as it is sent: {e:?}"));
        let two = live.block(&again);
        assert_eq!((&one.block, &two.block), (&case.blocks[0], &case.blocks[0]));
        assert_eq!(
            live.deliver(&c, &two).err(),
            Some(CallErr::Refused(CallRefusal::NotCompleted)),
            "it was not sent first"
        );
        assert_eq!(
            live.deliver(&c, &one),
            Ok(false),
            "the first is handed on behind it"
        );
        live.ready(&c);
        let right = c.follows();
        assert_eq!(
            live.round(&mut c, &right).err(),
            Some(CallErr::Refused(CallRefusal::NotStored)),
            "the right second round"
        );
        assert_eq!(c.heard(), (vec![], false), "its client heard nothing");
        live.leave(&c);
        live.free(&mut c);
        live.close();
    });
}
