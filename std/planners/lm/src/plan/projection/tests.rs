//! The walk of a small graph on one GPU, two and four, as each rank sees it.
use super::super::all_ranks::tests::{block, walked, LINES};
use super::super::all_ranks::Walked;
use super::super::halves::split;
use super::*;

/// The places in `steps` that rank `rank` has a part in: its own steps and those of all ranks.
fn seen_by(steps: &[WalkStep], rank: u64) -> Vec<usize> {
    let mut at: Vec<usize> = [DoneBy::Rank(rank), DoneBy::AllRanks]
        .iter()
        .flat_map(|who| steps_of(steps, *who))
        .map(|(at, _)| at)
        .collect();
    at.sort_unstable();
    at
}

/// The nodes of the steps that `who` does, from place `from` up to but not including `to`.
fn made_by(walked: &Walked, (from, to): (usize, usize), who: DoneBy) -> Vec<u64> {
    steps_of(&walked.steps[from..to], who)
        .map(|(_, s)| s.item.node().0)
        .collect()
}

/// Every step is one rank's own or done by all, no step is two ranks' own, and a join is one place
/// in the walk that every rank has in its list.
#[test]
fn each_rank_has_its_own_steps_and_every_join() {
    for ranks in [2, 4] {
        let (mut g, [.., down, _, _, _]) = block();
        let steps = split(&mut g, &LINES, ranks)
            .expect("a split")
            .steps(&g)
            .expect("steps");
        let joins: Vec<usize> = steps_of(&steps, DoneBy::AllRanks)
            .map(|(at, _)| at)
            .collect();
        let [join] = joins[..] else {
            panic!("one sum, not {joins:?}")
        };
        assert_eq!(
            (steps[join].item, steps[join].gives_to_all()),
            (Item::Compute(NodeIxWire(down)), None)
        );
        let mut own = 0;
        for rank in 0..ranks {
            let seen = seen_by(&steps, rank);
            assert!(
                seen.contains(&join)
                    && seen.iter().all(|at| *at == join || steps[*at].rank == rank)
            );
            own += seen.len() - 1;
        }
        assert_eq!(own + 1, steps.len(), "each place is one rank's or the join");
    }
}

/// A joint step that gathers gives the value to every rank. A gather by one rank, as of the
/// emitting rows, gives nothing to the others, and a joint sum does not give away one rank's value.
#[test]
fn only_a_joint_gathering_gives_to_all() {
    let (mut g, [norm, ..]) = block();
    let steps = split(&mut g, &LINES, 2)
        .expect("a split")
        .steps(&g)
        .expect("steps");
    let n = NodeIxWire(norm);
    let gathers = |joint| WalkStep {
        item: Item::Gather(n),
        joint,
        ..steps[0].clone()
    };
    assert_eq!(
        (gathers(true).gives_to_all(), gathers(true).done_by()),
        (Some(n), DoneBy::AllRanks)
    );
    assert_eq!(
        (gathers(false).gives_to_all(), gathers(false).done_by()),
        (None, DoneBy::Rank(0))
    );
    let sum = steps_of(&steps, DoneBy::AllRanks).next().expect("a sum").1;
    assert_eq!(sum.gives_to_all(), None);
}

/// **One GPU may have several parts**: all are its own, next to each other and followed by their
/// sum, and nothing passes between GPUs.
#[test]
fn one_card_has_every_part_and_their_sum() {
    let (mut g, _) = block();
    let mut s = split(&mut g, &LINES, 2).expect("a split");
    s.cards = 1;
    let steps = s.steps(&g).expect("steps");
    assert!(
        s.shares == 2
            && steps
                .iter()
                .any(|s| matches!(s.node, super::super::Src::Node(_, 2))),
        "a second part"
    );
    assert_eq!(seen_by(&steps, 0).len(), steps.len());
    assert_eq!(steps_of(&steps, DoneBy::AllRanks).count(), 0);
    assert_eq!(stretch(&steps, 0).count(), steps.len());
}

/// **A rank that has a part in a unit over all ranks does not compute all of it.** In the run from
/// the gate to `last`, the second rank makes its half of four nodes and has a part in the sum. The
/// two nodes that are made once are the first rank's. Without a kernel for the run, each rank has
/// its own copy of these two. The norm is a copy on each rank either way.
#[test]
fn a_part_in_a_unit_of_all_ranks_is_not_all_of_it() {
    let (_, out, [norm, gate, up, act, down, number, last, after]) = walked(1, 6);
    let (at, len) = out
        .runs
        .first_key_value()
        .map(|(at, len)| (*at, *len))
        .expect("a run");
    let run = (at, at + len);
    let half = [gate, up, act, down];
    assert_eq!(
        made_by(&out, run, DoneBy::Rank(0)),
        [&half[..], &[number, last]].concat()
    );
    assert_eq!(made_by(&out, run, DoneBy::Rank(1)), half);
    assert_eq!(made_by(&out, run, DoneBy::AllRanks), [down]);
    let (mut g, _) = block();
    let steps = split(&mut g, &LINES, 2)
        .expect("a split")
        .steps(&g)
        .expect("steps");
    let apart = Walked {
        runs: Default::default(),
        steps,
    };
    let all = |w: &Walked, rank| made_by(w, (0, w.steps.len()), DoneBy::Rank(rank));
    assert_eq!(
        all(&apart, 1),
        [&[norm], &half[..], &[number, last, after]].concat()
    );
    assert_eq!(all(&out, 1), [&[norm], &half[..], &[after]].concat());
}

/// A stretch ends before another rank's step and before a join, and a stretch that begins at a join
/// holds joins only.
#[test]
fn a_stretch_is_one_ranks() {
    let (mut g, _) = block();
    let steps = split(&mut g, &LINES, 2)
        .expect("a split")
        .steps(&g)
        .expect("steps");
    let mut at = 0;
    let mut lengths = vec![];
    while at < steps.len() {
        lengths.push(stretch(&steps, at).count());
        at += lengths[lengths.len() - 1];
    }
    assert_eq!(lengths, [5, 5, 1, 3, 3]);
    assert_eq!(stretch(&steps, 3).count(), 2, "from inside one");
}

/// What a unit waits for that has to wait for none.
const NONE: [u64; 0] = [];

/// Each unit over all ranks comes after the last unit of every rank but the first, and before the
/// next unit of each. The first rank's units are on the same stream, so they need no wait.
#[test]
fn a_unit_of_all_ranks_stands_between_the_units_of_each() {
    let mut order = Order::new(4);
    let mut waits = |unit, who| {
        order
            .waits(unit, who)
            .iter()
            .map(|u| u.0)
            .collect::<Vec<_>>()
    };
    let (own, all) = (DoneBy::Rank, DoneBy::AllRanks);
    assert_eq!(waits(0, own(0)), NONE);
    assert_eq!(waits(1, own(1)), NONE);
    assert_eq!(waits(2, own(3)), NONE);
    assert_eq!(waits(3, own(3)), NONE);
    assert_eq!(waits(4, all), [1, 3], "rank 2 has run nothing yet");
    assert_eq!(waits(5, own(0)), NONE);
    assert_eq!(waits(6, own(1)), [4]);
    assert_eq!(waits(7, own(1)), NONE, "the unit before it waited");
    assert_eq!(waits(8, all), [7, 3]);
    assert_eq!(waits(9, own(1)), [8]);
    assert_eq!(waits(10, own(2)), [8], "the later of two");
    assert_eq!(waits(11, own(3)), [8]);
    assert_eq!(waits(12, all), [9, 10, 11]);
    assert_eq!(
        waits(13, all),
        [9, 10, 11],
        "the one before it is on the same stream, and no other rank's last unit"
    );
    assert_eq!([own(0), own(3), all].map(DoneBy::stream), [0, 3, 0]);
}
