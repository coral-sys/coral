//! Every machine of [`Life`](super::Life) driven through every way that it can go, as plain code
//! drives it.
use super::comms::AbortSeen;
use super::health::{AbortFlagsAfter, NotLetThrough};
use super::slots::Slots;
use super::gpu::Plan;
use super::{AbortFlags, Life};

const DOWN: AbortFlags = AbortFlags {
    session: false,
    group: false,
};

fn life() -> Life {
    Life::new(1)
}

/// Each reason not to go on has its own answer, lost work before an abort, as the device has always
/// given them.
#[test]
fn a_call_is_let_through_only_while_nothing_failed() {
    let up = [
        AbortFlags {
            session: true,
            group: false,
        },
        AbortFlags {
            session: false,
            group: true,
        },
    ];
    let mut l = life();
    assert_eq!(l.may_submit(&DOWN), Ok(()));
    for seen in &up {
        assert_eq!(l.may_submit(seen), Err(NotLetThrough::Aborted));
    }
    for seen in up {
        assert_eq!(
            l.may_believe(&AbortFlagsAfter::behind_the_answer(seen)),
            Err(NotLetThrough::Aborted)
        );
    }
    assert_eq!(
        l.may_believe(&AbortFlagsAfter::behind_the_answer(DOWN)),
        Ok(())
    );
    l.lose();
    assert!(l.is_lost() && !l.is_given_up() && l.may_free());
    assert_eq!(l.may_ask(&DOWN), Err(NotLetThrough::GivenUp));
    assert_eq!(
        l.may_ask(&AbortFlags {
            session: true,
            group: true
        }),
        Err(NotLetThrough::GivenUp),
        "lost work is said first"
    );
    let mut l = life();
    l.give_up();
    assert!(l.is_given_up() && !l.may_free());
    assert_eq!(l.may_submit(&DOWN), Err(NotLetThrough::GivenUp));
    assert_eq!(
        l.may_submit(&AbortFlags {
            session: true,
            group: false
        }),
        Err(NotLetThrough::Aborted),
        "giving up raises the session's flag, and its answer stays"
    );
}

/// A GPU goes into another session only before it joined anything.
#[test]
fn a_new_session_is_entered_before_the_first_join_alone() {
    let mut l = life();
    l.aborts_began();
    assert!(l.enters() && l.enters());
    let _c = l.joined();
    assert!(!l.enters());
}

/// A communicator ends once no graph may hold it and its abort ended well, once.
#[test]
fn a_communicator_ends_only_when_nothing_holds_it() {
    let mut l = life();
    let (a, b) = (l.joined(), l.joined());
    let g = l.graph_made(vec![a]);
    let h = l.graph_made(vec![b, a]);
    assert_eq!((l.may_end(a), l.may_end(b)), (Err(2), Err(1)));
    assert!(!l.ends(a, AbortSeen::EndedOk));
    assert!(l.graph_unmade(g));
    assert!(!l.graph_unmade(g), "it is gone already");
    l.gathered();
    assert!(!l.graph_unmade(h), "copies wait, so nothing is at rest");
    assert_eq!((l.may_end(a), l.may_end(b)), (Err(1), Err(1)));
    l.sent();
    assert!(l.graph_unmade(h));
    assert_eq!((l.may_end(a), l.may_end(b)), (Ok(()), Ok(())));
    for abort in [AbortSeen::NotBegun, AbortSeen::Running, AbortSeen::EndedErr] {
        assert!(!l.ends(a, abort), "{abort:?}");
    }
    assert_eq!(l.close_plan(false), Plan::GiveUp);
    assert!(l.ends(a, AbortSeen::EndedOk) && !l.ends(a, AbortSeen::EndedOk));
    assert!(l.ends(b, AbortSeen::EndedOk) && !l.ends(9, AbortSeen::EndedOk));
    assert_eq!(
        (l.close_plan(false), l.close_plan(true)),
        (Plan::Teardown, Plan::GiveUp)
    );
    l.give_up();
    assert_eq!(l.close_plan(false), Plan::GiveUp);
}

/// A capture whose end failed holds its communicators for good.
#[test]
fn an_unsettled_capture_pins_its_communicators() {
    let mut l = life();
    let (a, b) = (l.joined(), l.joined());
    l.capture_unsettled(&[a]);
    l.capture_unsettled(&[a, a]);
    assert_eq!((l.may_end(a), l.may_end(b)), (Err(2), Ok(())));
    assert!(!l.ends(a, AbortSeen::EndedOk) && l.ends(b, AbortSeen::EndedOk));
}

/// A slot goes round once each ticket of it is back, and never while copies wait on it.
#[test]
fn a_slot_is_free_again_once_every_ticket_is_back() {
    let mut s = Slots::new();
    assert_eq!(s.take(), None);
    let a = s.add();
    assert!(!s.recycles(a), "nothing was recorded");
    assert!(s.recorded(a) && !s.recorded(a));
    assert!(s.recycles(a) && !s.recycles(a));
    assert_eq!(s.take(), Some(a));
    assert!(s.gathers(a) && s.gathers(a) && s.gathers(a));
    assert_eq!(s.waits(), Some(a));
    assert!(!s.recycles(a), "its event is not recorded yet");
    let b = s.add();
    assert!(!s.gathers(b), "one list waits at a time");
    s.handed_over(true);
    assert_eq!(s.waits(), None);
    assert!(s.recycles(a) && s.recycles(a));
    assert_eq!(s.take(), None, "one ticket is out");
    assert!(s.recycles(a));
    assert_eq!(s.take(), Some(a));
    assert!(s.gathers(b));
    s.handed_over(false);
    assert!(
        !s.recycles(b) && !s.recorded(9) && !s.gathers(9) && !s.recycles(9),
        "its copies did not go"
    );
}

/// **A real run passes**: the acts that the runtime of an MI210 wrote down
/// (`tests/recorded_mi210.txt`), each said as the device is to say it. Every call is let through,
/// each graph's end is noted, and the close frees everything. That a wait found the GPU at rest is
/// ghost, so the rule on frees is asked here by itself: each free and each graph's end comes behind
/// a rest, with nothing enqueued between.
#[test]
fn a_recorded_run_of_an_mi210_is_allowed() {
    let mut l = life();
    let mut graphs = std::collections::VecDeque::new();
    let (mut at_rest, mut freed, mut ended, mut enqueued) = (false, 0, 0, 0);
    for line in include_str!("../../../tests/recorded_mi210.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let (what, times) = line.split_once(' ').expect("an act and its number");
        for _ in 0..times.parse::<u32>().expect("a number") {
            match what {
                "work" => {
                    assert_eq!(l.may_submit(&DOWN), Ok(()));
                    l.handed();
                    (at_rest, enqueued) = (false, enqueued + 1);
                }
                "sent" => {
                    assert_eq!(l.may_submit(&DOWN), Ok(()));
                    l.gathered();
                    assert!(
                        !graphs.front().is_some_and(|g| l.graph_unmade(*g)),
                        "copies wait"
                    );
                    l.sent();
                    (at_rest, enqueued) = (false, enqueued + 1);
                }
                "open" => {
                    assert_eq!(l.may_submit(&DOWN), Ok(()));
                    l.capture_opened();
                }
                "made" => graphs.push_back(l.graph_made(Vec::new())),
                "rest" => {
                    at_rest = true;
                }
                "unmade" => {
                    let g = graphs.pop_front().expect("a live graph");
                    assert!(at_rest && l.graph_unmade(g));
                    ended += 1;
                }
                "free" => {
                    assert!(at_rest && l.may_free());
                    freed += 1;
                }
                other => panic!("no such act: {other}"),
            }
        }
    }
    assert_eq!((enqueued, ended, freed, graphs.len()), (2994, 31, 1554, 0));
    assert_eq!(l.close_plan(false), Plan::Teardown);
}
