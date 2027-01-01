//! **A second plan of a size, for greedy requests alone.** The made-up session refuses a batch by
//! such a plan if a request for which something is drawn gets a token in it, as the engine does by
//! the range that the plan asks of the settings. [`serve`] holds every answer against the text that
//! its request has to get.
use super::deep::Dice;
use super::*;
use crate::request_notes::RequestNotes;
use crate::GreedyTwins;

/// The full plans that have a twin, and their twins: those for one token of each request.
const TWINS: [(u32, u32); 2] = [(0, 3), (1, 4)];

/// A session with [`TWINS`], whose scheduler is told that `greedy` are greedy, and for which
/// something is drawn for `draws`.
fn with_twins(depth: usize, greedy: &[u64], draws: &[u64]) -> (Made, BatchScheduler<Made>) {
    with_these(&TWINS, depth, greedy, draws)
}

/// The same with the twins `twins`, each behind the plans of [`Made`], in the order of the list.
fn with_these(
    twins: &[(u32, u32)],
    depth: usize,
    greedy: &[u64],
    draws: &[u64],
) -> (Made, BatchScheduler<Made>) {
    let mut h = Made {
        depth,
        draws: draws.iter().copied().collect(),
        greedy_plans: twins.iter().map(|(_, twin)| *twin).collect(),
        ..Made::new(400)
    };
    let requests = RequestNotes::default();
    for q in greedy {
        requests.asks(100 + q);
        requests.admitted(100 + q, *q);
    }
    let of = GreedyTwins {
        plans: twins.to_vec(),
        requests,
    };
    let scheduler = h.scheduler().with_greedy_twins(of).expect("two twins");
    for (full, _) in twins {
        h.plans.push(h.plans[*full as usize]);
    }
    (h, scheduler)
}

/// Whether `plan` is a twin, or a plan that has one.
fn is_twin(plan: u32) -> Option<bool> {
    let of = |(full, twin): &(u32, u32)| match plan {
        p if p == *full => Some(false),
        p if p == *twin => Some(true),
        _ => None,
    };
    TWINS.iter().find_map(of)
}

/// Holds the count of the batches by a twin against those that the session got.
fn is_counted(scheduler: &BatchScheduler<Made>, twins: usize) {
    let counts = scheduler.counts().expect("it counts");
    let said = counts
        .by_greedy_plans
        .load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(said, twins as u64, "the count of batches by a twin");
}

/// How many batches went by a twin, and how many by the plan of one.
fn went(h: &Made) -> (usize, usize) {
    let of = |twin| {
        let went = h.went.iter().filter(|p| is_twin(**p) == Some(twin));
        went.count()
    };
    (of(true), of(false))
}

/// Requests `1 ..`, of 9 prompt tokens and as many output tokens as `outputs` says, one after the
/// other, `apart` iterations between them.
fn load(outputs: &[usize], apart: usize) -> Vec<(usize, Vec<u32>, usize)> {
    let of = |(i, n): (usize, &usize)| (i * apart, tokens(100 * (i as u32 + 1), 9), *n);
    outputs.iter().enumerate().map(of).collect()
}

/// **All are greedy: every batch that can goes by a twin,** also one that was made ready while
/// another ran, and is counted under its size.
#[test]
fn greedy_requests_alone_take_the_twin() {
    for depth in [1, 2] {
        let (mut h, mut scheduler) = with_twins(depth, &[1, 2, 3], &[]);
        serve(&mut h, &mut scheduler, &load(&[12, 7, 9], 2));
        let (twins, full) = went(&h);
        assert!(twins > 8 && full == 0, "{twins} by a twin, {full} not");
        is_counted(&scheduler, twins);
        let counts = scheduler.counts().expect("it counts");
        let small = |size: &str| counts.step_sums.now().get(size).map_or(0, |n| n[0]);
        assert_eq!(small("2x2") + small("8x8"), twins as u64);
    }
}

/// **One that draws takes the full plan for all beside it, and for no longer than it is there.**
#[test]
fn one_that_draws_takes_the_full_plan() {
    for depth in [1, 2] {
        let (mut h, mut scheduler) = with_twins(depth, &[1, 3], &[2]);
        serve(&mut h, &mut scheduler, &load(&[30, 6, 20], 3));
        assert_eq!(h.drawn_in_twins, 0, "nothing was refused");
        for (plan, gives) in &h.gives {
            if let Some(twin) = is_twin(*plan) {
                assert_eq!(twin, !gives.contains(&2), "{gives:?} by plan {plan}");
            }
        }
        let (twins, full) = went(&h);
        assert!(twins > 0 && full > 0, "{twins} by a twin, {full} not");
        is_counted(&scheduler, twins);
    }
}

/// **A note that is wrong costs one refused batch and no answer.** The batch goes by the full plan,
/// and so do those behind it with one of its requests; also with two batches under way, and where
/// every size has a twin, so that the refused batch may be the one with its prompt.
#[test]
fn a_wrong_note_costs_one_refusal() {
    let every = [(0, 3), (1, 4), (2, 5)];
    for (twins, depth) in [(&TWINS[..], 1), (&TWINS, 2), (&every, 1), (&every, 2)] {
        let (mut h, mut scheduler) = with_these(twins, depth, &[1, 2, 3], &[2]);
        serve(&mut h, &mut scheduler, &load(&[30, 9, 20], 3));
        assert_eq!(h.drawn_in_twins, 1, "with {depth} batches under way");
        let by_twin = |(p, _): &(u32, Vec<u64>)| twins.iter().any(|(_, twin)| twin == p);
        assert!(h.gives.iter().any(by_twin), "none went before it");
        let last = h.gives.iter().rposition(by_twin);
        let first = h.gives.iter().position(|(_, gives)| gives.contains(&2));
        assert!(last < first, "a twin went behind the refusal");
    }
}

/// **Two batches under way, one by a twin and one by another plan, in both orders:** each request
/// goes on from the token that the batch before gave it, whichever plan that was. One that draws
/// comes in by a step with its prompt, which has no twin, and when it is gone the full plan is
/// followed by the twin.
#[test]
fn the_plan_changes_between_two_batches_under_way() {
    let (mut h, mut scheduler) = with_twins(2, &[1, 3], &[2]);
    serve(&mut h, &mut scheduler, &load(&[40, 5, 9], 9));
    let changes = |from: &dyn Fn(u32) -> bool, to: &dyn Fn(u32) -> bool| {
        let is = |p: &[(u32, Vec<u64>)]| {
            from(p[0].0) && to(p[1].0) && p[0].1.iter().any(|q| p[1].1.contains(q))
        };
        h.gives.windows(2).filter(|p| is(p)).count()
    };
    let (twin, full) = (|p| is_twin(p) == Some(true), |p| is_twin(p) == Some(false));
    assert!(
        changes(&twin, &|p| p == 2) > 0,
        "from a twin: {:?}",
        h.gives
    );
    assert!(changes(&full, &twin) > 0, "to a twin: {:?}", h.gives);
}

/// **Every size has a twin, and two batches are under way: a request goes on from a greedy plan to
/// the one for any request and back, straight**, with no other plan between them. Nothing is
/// refused and [`serve`] finds every answer right.
#[test]
fn a_twin_and_its_plan_follow_each_other_under_way() {
    let twins = [(0, 3), (1, 4), (2, 5)];
    let (mut h, mut scheduler) = with_these(&twins, 2, &[1, 3], &[2]);
    serve(&mut h, &mut scheduler, &load(&[40, 5, 9], 9));
    assert_eq!(h.drawn_in_twins, 0, "nothing was refused");
    let greedy = |plan: u32| twins.iter().any(|(_, twin)| *twin == plan);
    let changes = |from: bool| {
        let is = |p: &[(u32, Vec<u64>)]| {
            let on = p[0].1.iter().any(|q| p[1].1.contains(q));
            on && greedy(p[0].0) == from && greedy(p[1].0) != from
        };
        h.gives.windows(2).filter(|p| is(p)).count()
    };
    assert!(changes(true) > 0, "from a twin: {:?}", h.gives);
    assert!(changes(false) > 0, "to a twin: {:?}", h.gives);
    for (plan, gives) in &h.gives {
        assert_eq!(greedy(*plan), !gives.contains(&2), "{gives:?} by {plan}");
    }
}

/// **A batch that gives no token goes by the twin if all in it are greedy**: each piece of a long
/// prompt that is read alone, not its last one only. The pieces of one that draws go by the full
/// plan, and nothing is refused, so none is tried twice.
#[test]
fn a_piece_of_a_prompt_goes_by_the_twin() {
    let twins = [(0, 3), (1, 4), (2, 5)];
    let by_twin = |plan: &u32| twins.iter().any(|(_, twin)| twin == plan);
    for depth in [1, 2] {
        for draws in [&[][..], &[1]] {
            let greedy: &[u64] = if draws.is_empty() { &[1] } else { &[] };
            let (mut h, mut scheduler) = with_these(&twins, depth, greedy, draws);
            serve(&mut h, &mut scheduler, &[(0, tokens(100, 55), 5)]);
            let pieces: Vec<_> = h.gives.iter().filter(|(_, to)| to.is_empty()).collect();
            assert!(!pieces.is_empty(), "{:?}", h.gives);
            assert_eq!(h.drawn_in_twins, 0, "nothing was refused");
            let all = h
                .gives
                .iter()
                .all(|(plan, _)| by_twin(plan) == draws.is_empty());
            assert!(all, "draws {draws:?}, {depth} under way: {:?}", h.gives);
        }
    }
}

/// **Whoever draws keeps the full plan for a batch of pieces alone**, also beside one that is
/// greedy, and whoever is only noted as greedy costs one refusal at the most.
#[test]
fn pieces_of_two_prompts_go_by_the_twin_if_both_are_greedy() {
    let twins = [(0, 3), (1, 4), (2, 5)];
    let by_twin = |plan: &u32| twins.iter().any(|(_, twin)| twin == plan);
    for (greedy, draws, most) in [
        (&[1, 2][..], &[][..], 0),
        (&[1], &[2], 0),
        (&[1, 2], &[2], 1),
    ] {
        let (mut h, mut scheduler) = with_these(&twins, 2, greedy, draws);
        // The first is over with its first token, so a piece of the second is read alone.
        let long = |from, outputs| (0, tokens(from, 55), outputs);
        serve(&mut h, &mut scheduler, &[long(100, 1), long(300, 3)]);
        assert!(h.drawn_in_twins <= most, "{greedy:?} {draws:?}");
        let pieces = |twin: bool| {
            let is = |(plan, to): &&(u32, Vec<u64>)| to.is_empty() && by_twin(plan) == twin;
            h.gives.iter().filter(is).count()
        };
        assert!(greedy.len() < 2 || pieces(true) > 0, "{:?}", h.gives);
        assert!(greedy.len() == 2 || pieces(false) > 0, "{:?}", h.gives);
    }
}

/// Loads of up to twelve requests, of which some draw, some are not noted though they are greedy,
/// and some are noted and draw. Every answer is right, no wrong note is paid for twice, and with
/// one batch under way a batch of noted requests alone never goes by a full plan before one of its
/// notes was given up.
#[test]
fn any_mix_of_notes_gives_the_right_answers() {
    let mut refused = 0;
    for seed in 0..60 {
        let mut dice = Dice(seed);
        let n = 3 + dice.pick(10);
        let (mut greedy, mut draws, mut wrong) = (vec![], vec![], 0);
        for q in 1..=n as u64 {
            match dice.pick(8) {
                0..4 => greedy.push(q),
                4..6 => draws.push(q),
                6 => {
                    greedy.push(q);
                    draws.push(q);
                    wrong += 1;
                }
                _ => {}
            }
        }
        let outputs: Vec<_> = (0..n).map(|_| 1 + dice.pick(20)).collect();
        let (mut h, mut scheduler) = with_twins(1 + dice.pick(3), &greedy, &draws);
        serve(&mut h, &mut scheduler, &load(&outputs, dice.pick(4)));
        assert!(h.drawn_in_twins <= wrong, "seed {seed}");
        refused += h.drawn_in_twins;
        let noted = |(plan, gives): &(u32, Vec<u64>)| {
            is_twin(*plan) != Some(true) || gives.iter().all(|q| greedy.contains(q))
        };
        assert!(h.gives.iter().all(noted), "seed {seed}");
    }
    assert!(refused > 10, "only {refused} wrong notes were seen");
}

/// **A twin that is no twin is refused where the scheduler is made**: of a plan that is not there,
/// one that the policy could pick itself, and a second one of a plan.
#[test]
fn what_is_no_twin_is_refused() {
    let said = |plans: &[(u32, u32)]| {
        let of = GreedyTwins {
            plans: plans.to_vec(),
            requests: RequestNotes::default(),
        };
        Made::new(40).scheduler().with_greedy_twins(of).err()
    };
    assert_eq!(said(&TWINS), None);
    let no_batch = "plan 4 is the greedy twin of plan 3, which takes no batch";
    assert_eq!(said(&[(3, 4)]).as_deref(), Some(no_batch));
    let policy = "plan 1 is a greedy twin, and the policy has it as well";
    assert_eq!(said(&[(0, 1)]).as_deref(), Some(policy));
    let twice = "plan 1 or its twin 4 is named twice";
    assert_eq!(said(&[(1, 3), (1, 4)]).as_deref(), Some(twice));
}
