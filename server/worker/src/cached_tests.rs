//! Each client gets the number of its own request, in whichever order the answers and the numbers
//! come, and nothing is held for a request that is over.
use super::*;
use std::time::Duration;

fn tokens(tokens: u32) -> First {
    First {
        tokens,
        draft_counts: None,
    }
}

/// The report owed for request `number`, which the session let in for the client of `label`.
fn let_in(c: &CachedPromptTokens, label: u64, number: u64) -> UnreportedTokens {
    c.admitted(label, number);
    c.owes(number)
}

#[test]
fn each_client_gets_the_number_of_its_own_request() {
    let c = CachedPromptTokens::default();
    let [a, b, d] = [0, 1, 2].map(|label| c.asks(label));
    // The session refused the second, and admitted the others as 7 and 8. The last one's number is
    // said before the second client has its answer.
    let (first, last) = (let_in(&c, 0, 7), let_in(&c, 2, 8));
    last.say(tokens(32));
    assert_eq!((a.get(), b.get(), d.get()), (None, None, Some(32)));
    c.refused(1);
    first.say(tokens(0));
    assert_eq!(a.get(), Some(0), "a request that found nothing says so");
    assert_eq!((b.get(), c.held()), (None, 0));
}

/// A request that never ran reports no number.
#[test]
fn one_that_never_ran_says_nothing_and_leaves_nothing() {
    let c = CachedPromptTokens::default();
    let a = c.asks(0);
    drop(let_in(&c, 0, 1));
    assert_eq!((a.get(), c.held()), (None, 0));
}

/// **A client's thread that is suspended while it holds the lock holds up no step**: the engine's
/// thread says all about a request meanwhile, and the client finds it.
#[test]
fn a_client_that_sleeps_in_here_holds_up_no_step() {
    let c = CachedPromptTokens::default();
    let a = c.asks(0);
    let busy = c.0.read();
    std::thread::scope(|t| {
        let steps = t.spawn(|| {
            let_in(&c, 0, 1).say(tokens(48));
        });
        let over = (0..5_000).any(|_| {
            std::thread::sleep(Duration::from_millis(2));
            steps.is_finished()
        });
        drop(busy);
        assert!(over, "it waited for a client");
    });
    assert_eq!((a.get(), c.held()), (Some(48), 0));
}

/// **A client reads its draft token counts in the order of its steps**, whether it has its answer
/// before the request's first batch or after it. A step without a count reads as 0, and the counts
/// can be taken only once.
#[test]
fn a_client_reads_what_its_steps_tried_in_their_order() {
    for early in [false, true] {
        let c = CachedPromptTokens::default();
        let slot = c.asks(0);
        let (owed, (says, draft_counts)) = (let_in(&c, 0, 3), DraftCounts::new());
        if !early {
            assert!(!slot.uses_speculative_decoding() && slot.take_draft_counts().is_none());
        }
        owed.say(First {
            tokens: 0,
            draft_counts: Some(draft_counts),
        });
        assert!(slot.uses_speculative_decoding());
        let of = slot
            .take_draft_counts()
            .expect("speculative decoding is enabled");
        [3, 1]
            .into_iter()
            .for_each(|n| says.send(n).expect("its client is there"));
        assert_eq!([of.read(), of.read(), of.read()], [3, 1, 0]);
        assert!(slot.take_draft_counts().is_none() && slot.get() == Some(0));
    }
}
