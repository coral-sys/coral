//! **Wrong steps by name, where the prompts lie in pages.** Two requests are live and have their
//! prompts in. A loop that names the steps itself gives a round of one of them a step that it does
//! not follow, and the session refuses it by name, as it is sent. After all of them the right round
//! is taken and gives the reference's answer, so no refusal was for another reason. The weights are
//! made up and the device is simulated: a test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_execution::session::control::{CallErr, CallRefusal};
use coral_runtime_session::execution_state::names::StepName;
use external_block_run::answers::kept_answers;
use external_block_run::{with_pages, Client, Live};

/// Each round of `c` behind a wrong pair of steps, the round before and the prompt's last one, is
/// refused with its reason.
fn refused(live: &mut Live<'_>, c: &mut Client, wrong: &[(&str, StepName, StepName, CallRefusal)]) {
    live.ready(c);
    for (what, before, input, why) in wrong {
        let parents = c.on(*before, *input);
        let said = live.round(c, &parents).err();
        println!("SEEN round {}, {what}: {said:?}", c.rounds.len() + 1);
        assert_eq!(said, Some(CallErr::Refused(*why)), "{what}");
    }
}

/// The next round of `c` behind the right steps, whose answer has to be `want`.
fn goes(live: &mut Live<'_>, c: &mut Client, want: &[i64]) {
    let right = c.follows();
    let sent = live
        .round(c, &right)
        .unwrap_or_else(|e| panic!("the right steps: {e:?}"));
    assert_eq!(live.took(c, &sent).0, want, "round {}", c.rounds.len());
}

#[test]
fn each_wrong_step_is_refused_by_name_where_prompts_lie_in_pages() {
    let all = kept_answers(5);
    let (one, other) = (&all[2], &all[3]);
    with_pages(5, 4, |mut live| {
        let (mut c, mut b) = (live.begin(&one.prompt, 0), live.begin(&other.prompt, 1));
        assert_eq!(live.next(&mut b).0, other.after[0]);
        let (input, its_input) = (
            c.input.expect("the prompt is in"),
            b.input.expect("the prompt is in"),
        );
        let bad = CallRefusal::BadBinding;
        let root = c.root;
        let first = [
            ("the root in place of the prompt", root, root, bad),
            ("another request's prompt", root, its_input, bad),
            (
                "the prompt's step in place of the round before",
                input,
                input,
                bad,
            ),
            ("another request's round", b.rounds[0], input, bad),
        ];
        refused(&mut live, &mut c, &first);
        goes(&mut live, &mut c, &one.after[0]);
        let before = c.rounds[0];
        let second = [
            ("the root in place of the prompt", before, root, bad),
            ("the round before on both edges", before, before, bad),
            ("another request's prompt", before, its_input, bad),
            (
                "the prompt's step in place of the round before",
                input,
                input,
                bad,
            ),
            ("another request's round", b.rounds[0], input, bad),
        ];
        refused(&mut live, &mut c, &second);
        goes(&mut live, &mut c, &one.after[1]);
        let stale = [("a stale round", before, input, CallRefusal::NotStored)];
        refused(&mut live, &mut c, &stale);
        goes(&mut live, &mut c, &one.after[2]);
        assert_eq!(live.next(&mut b).0, other.after[1], "the other goes on");
        for x in [&c, &b] {
            live.leave(x);
        }
        [&mut c, &mut b].into_iter().for_each(|x| live.free(x));
        live.close();
    });
}
