//! **Who goes first where many prompts wait**: who gets the request slot, who finds its text again,
//! and whose prompt is read first.
use super::deep::Dice;
use super::*;
use crate::batch_scheduler::admission_order::says_who_passed;
use crate::recorded_load_tests::sizes_of_plays;
use crate::policies_for_tests::{AsFp8, BegunFirst, MostCached, Order};
use coral_server_scheduling_policy::{SchedulingPolicy, UnreadTokens};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The rule that the tests name.
const MANY: usize = 12;
const BY: Order = Order {
    beyond: MANY,
    short: None,
    max_wait: Duration::from_secs(300),
    turns: false,
    rides: 0,
};
/// The rule whatever number waits, as a target may name it.
const ALWAYS: Order = Order { beyond: 0, ..BY };
/// The same with a number that makes a prompt short, for the prompts of these tests: up to 30
/// tokens.
const TWO_KINDS: Order = Order {
    short: Some(UnreadTokens(30)),
    ..ALWAYS
};

/// More request slots than any load here has requests, though a batch still holds eight: so the
/// line is never longer than the slots, and the target's own order holds in it.
const ROOMY: u16 = 256;

/// Requests that come at an iteration each, with a prompt and the tokens that their client asks
/// for.
type Arrival = (usize, Vec<u32>, usize);

/// All of them are served with the right tokens, by a clock that says at each iteration what `at`
/// says, in seconds. The requests in the order in which they got their request slots, each with the
/// tokens that were found for it.
fn slots_given(h: &mut Made, comes: &[Arrival], at: impl Fn(usize) -> u64) -> Vec<(usize, u32)> {
    slots_given_by(BY, h, comes, at)
}

/// The same by `rule`.
fn slots_given_by(
    rule: Order,
    h: &mut Made,
    comes: &[Arrival],
    at: impl Fn(usize) -> u64,
) -> Vec<(usize, u32)> {
    let scheduler = h.scheduler().with_request_slots(ROOMY);
    let scheduler = scheduler.with_policy(Box::new(rule));
    played(h, scheduler, comes, at)
}

/// All of them come to an end with this `scheduler`: their numbers, in the order of `comes`.
fn plays(
    h: &mut Made,
    scheduler: BatchScheduler<Made>,
    comes: &[Arrival],
    at: impl Fn(usize) -> u64,
) -> Vec<u64> {
    plays_seen(h, scheduler, comes, at, |_, _, _| {})
}

/// The same, and `sees` looks at each iteration once it is over, by its number.
fn plays_seen(
    h: &mut Made,
    scheduler: BatchScheduler<Made>,
    comes: &[Arrival],
    at: impl Fn(usize) -> u64,
    mut sees: impl FnMut(usize, &Made, &BatchScheduler<Made>),
) -> Vec<u64> {
    let now = Arc::new(AtomicU64::new(0));
    let clock = Arc::clone(&now);
    let mut scheduler = scheduler.paced_by(
        move || Duration::from_secs(clock.load(Relaxed)),
        FIRST_COPIES,
    );
    let (clients, mut who) = (Clients::default(), vec![0; comes.len()]);
    for t in 0..20_000 {
        now.store(at(t), Relaxed);
        let mut new = vec![];
        for (i, (_, prompt, outputs)) in comes.iter().enumerate().filter(|(_, c)| c.0 == t) {
            who[i] = h.ask(prompt.clone(), *outputs);
            new.push(root(who[i]));
        }
        h.knocks = comes.iter().any(|c| c.0 == t + 1);
        scheduler
            .schedule(h, &clients, new, &[])
            .expect("the session goes on");
        counts_no_page_too_many(h, &scheduler, "a long line");
        sees(t, h, &scheduler);
        if comes.iter().all(|c| c.0 <= t) && h.asked.values().all(|a| a.ended.is_some()) {
            break;
        }
    }
    who
}

/// The same, and each is answered. The requests as [`slots_given`] says them.
fn played(
    h: &mut Made,
    scheduler: BatchScheduler<Made>,
    comes: &[Arrival],
    at: impl Fn(usize) -> u64,
) -> Vec<(usize, u32)> {
    let who = plays(h, scheduler, comes, at);
    for (q, (_, prompt, outputs)) in who.iter().zip(comes) {
        let a = &h.asked[q];
        assert_eq!(
            (a.ended, &a.heard),
            (Some(EndWire::Done), &story(prompt, *outputs)),
            "request {q}"
        );
    }
    let mut sat: Vec<(usize, u32)> = vec![];
    for d in &h.did {
        // One whose text comes back from the host's memory has its request slot with that.
        let got = match d {
            Did::Begin(q, PrefixReuse::Hit(n)) => Some((q, *n)),
            Did::Begin(q, _) | Did::Fetch(q) => Some((q, 0)),
            _ => None,
        };
        if let Some((q, found)) = got {
            let i = who.iter().position(|w| w == q).expect("one of them");
            match sat.iter_mut().find(|s| s.0 == i) {
                Some(s) => s.1 = s.1.max(found),
                None => sat.push((i, found)),
            }
        }
    }
    sat
}

/// The next question of a chat whose first one was `prompt`, answered with so many tokens.
fn again(prompt: &[u32], outputs: usize) -> Vec<u32> {
    [prompt, &story(prompt, outputs)[..], &tokens(90_000, 3)[..]].concat()
}

/// The place at which request `i` got its request slot.
fn place(sat: &[(usize, u32)], i: usize) -> usize {
    sat.iter().position(|s| s.0 == i).expect("it sat")
}

/// **A chat that comes back gets the next request slot and finds its text**, but for a page or two
/// at its end that went meanwhile, though prompts that nobody knows came before it and wait, with
/// twice the tokens that the store holds. With 12 of them all goes by who came first, and by its
/// turn its text is gone.
#[test]
fn who_comes_back_sits_before_those_with_more_to_read() {
    let first = tokens(1_000, 40);
    for (others, many) in [(16, true), (11, false)] {
        let mut h = Made {
            longest: 100,
            ..Made::new(60)
        };
        let mut comes = vec![(0, first.clone(), 3)];
        comes.extend((0..others).map(|i| (1, tokens(2_000 + 100 * i, 60), 9)));
        comes.push((9, again(&first, 3), 3));
        let last = comes.len() - 1;
        let sat = slots_given(&mut h, &comes, |_| 0);
        println!("SAT {others} others: {sat:?}");
        let found = sat.iter().find(|s| s.0 == last).expect("it sat").1;
        if many {
            assert!(
                place(&sat, last) < last - 4 && found >= 32,
                "{found} tokens found: {sat:?}"
            );
        } else {
            assert_eq!((place(&sat, last), found), (last, 0), "{sat:?}");
        }
    }
}

/// **A conversation whose next turn waits for a request slot keeps its text**: sixteen new prompts
/// that nobody knows stand before it, with twice the tokens that the store holds. The most cached
/// first gives it the next slot while its text is still in the cache, and it is not read whole.
/// **So it is for a target that reads by arrival too, once more wait than there are slots.**
/// Control: where the line counts as short it goes by arrival, sits last, its text is gone by
/// then, and it is read whole.
#[test]
fn who_waits_with_most_in_the_cache_keeps_its_text() {
    let first = tokens(1_000, 40);
    let sat_by = |policy: Option<Box<dyn SchedulingPolicy>>, slots: u16| {
        let mut h = Made {
            longest: 100,
            ..Made::new(60)
        };
        let mut comes = vec![(0, first.clone(), 3)];
        comes.extend((0..16).map(|i| (1, tokens(2_000 + 100 * i, 60), 9)));
        comes.push((9, again(&first, 3), 3));
        let mut scheduler = h.scheduler().with_request_slots(slots);
        if let Some(policy) = policy {
            scheduler = scheduler.with_policy(policy);
        }
        let sat = played(&mut h, scheduler, &comes, |_| 0);
        let last = comes.len() - 1;
        let found = sat.iter().find(|s| s.0 == last).expect("it sat").1;
        (place(&sat, last), found, last, sat)
    };
    for (policy, slots) in [
        (
            Some(Box::new(MostCached) as Box<dyn SchedulingPolicy>),
            ROOMY,
        ),
        (None, 0),
    ] {
        let (at, found, last, sat) = sat_by(policy, slots);
        println!("SAT most cached first: {sat:?}");
        assert!(
            at < last - 4 && found >= 32,
            "{found} tokens found at place {at}: {sat:?}"
        );
    }
    let (at, found, last, sat) = sat_by(None, ROOMY);
    println!("SAT by arrival: {sat:?}");
    assert_eq!((at, found), (last, 0), "{sat:?}");
}

/// How many of `comes` were answered and how many were told that the server is busy, by a target
/// that reads by arrival, where an iteration takes so many seconds; and the seconds in all.
fn answered_and_refused(h: &mut Made, comes: &[Arrival], seconds: u64) -> ([usize; 2], u64) {
    let last = Arc::new(AtomicU64::new(0));
    let scheduler = h.scheduler();
    let counts = scheduler.events.counts();
    let who = plays(h, scheduler, comes, |t| {
        last.store(t as u64 * seconds, Relaxed);
        t as u64 * seconds
    });
    let ended = |end| who.iter().filter(|q| h.asked[q].ended == Some(end)).count();
    let refused = ended(EndWire::Cancelled);
    assert_eq!(counts.refused_as_busy.load(Relaxed), refused as u64);
    assert_eq!(counts.unserved.load(Relaxed), 0);
    ([ended(EndWire::Done), refused], last.load(Relaxed))
}

/// **The clock alone refuses nobody**: 200 at once, with nothing in the cache, for eight request
/// slots that each answer holds for ten minutes and more. The last of them waits for hours, and all
/// are answered.
#[test]
fn many_at_once_are_all_answered_however_long_it_takes() {
    let comes: Vec<Arrival> = (0..200)
        .map(|i| (0, tokens(2_000 + 100 * i, 20), 12))
        .collect();
    let mut h = Made::new(200);
    let (ends, seconds) = answered_and_refused(&mut h, &comes, 60);
    assert_eq!(ends, [200, 0]);
    assert!(seconds > 3 * 3_600, "all was over in {seconds} s");
}

/// The same where two groups come together whose first tokens are in the cache, more of those of
/// one group than of the other: the second one waits until the first is through, and is answered.
#[test]
fn two_groups_with_other_cached_heads_are_all_answered() {
    let heads = [tokens(50_000, 40), tokens(60_000, 16)];
    let mut comes: Vec<Arrival> = heads.iter().map(|head| (0, head.clone(), 2)).collect();
    for i in 0..100 {
        for head in &heads {
            let own = tokens(100_000 + 100 * i, 5);
            comes.push((40, [&head[..], &own[..]].concat(), 12));
        }
    }
    let mut h = Made::new(200);
    let (ends, seconds) = answered_and_refused(&mut h, &comes, 60);
    assert_eq!(ends, [202, 0]);
    assert!(seconds > 3 * 3_600, "all was over in {seconds} s");
}

/// **Whoever would be passed by one that came more than 300 s later is refused, once, and nobody
/// else is**: more come than eight request slots serve, all with a head that the cache has, and one
/// among the first that has nothing there. It hears so in the iteration in which such a one gets
/// its request slot.
#[test]
fn who_is_passed_by_one_much_younger_is_told_that_the_server_is_busy() {
    let head = tokens(50_000, 40);
    let mut comes: Vec<Arrival> = vec![(0, head.clone(), 2)];
    for t in 0..70 {
        for i in 0..2 {
            let own = tokens(100_000 + 1_000 * t + 100 * i, 5);
            comes.push((40 + t as usize, [&head[..], &own[..]].concat(), 9));
        }
    }
    let new = comes.len();
    comes.push((50, tokens(9_000, 45), 9));
    let mut h = Made::new(200);
    let scheduler = h.scheduler();
    let counts = scheduler.events.counts();
    let (mut did, mut told) = (0, false);
    let who = plays_seen(
        &mut h,
        scheduler,
        &comes,
        |t| t as u64 * 20,
        |t, h, scheduler| {
            let began = h.did[did..].iter().filter_map(|d| match d {
                Did::Begin(q, _) => Some(*q),
                _ => None,
            });
            let mut came = began.filter_map(|q| {
                let ones = scheduler.ones.iter().flatten();
                ones.map(|o| (o.req.number, o.arrived_at))
                    .find(|o| o.0 == q)
            });
            if !told && counts.refused_as_busy.load(Relaxed) > 0 {
                told = true;
                assert!(
                    came.any(|o| o.1 > Duration::from_secs(50 * 20 + 300)),
                    "iteration {t}: nobody so young got a request slot in it"
                );
            }
            did = h.did.len();
        },
    );
    let ends: Vec<_> = who.iter().map(|q| h.asked[q].ended).collect();
    assert_eq!(ends[new], Some(EndWire::Cancelled));
    assert!(h.asked[&who[new]].heard.is_empty());
    let others = ends.iter().enumerate().filter(|(i, _)| *i != new);
    assert!(others.clone().all(|(_, end)| *end == Some(EndWire::Done)));
    assert_eq!(counts.refused_as_busy.load(Relaxed), 1);
    // The refused prompt was read by nobody, so it is not counted as one of which nothing was
    // found.
    let read = comes.iter().map(|c| c.1.len()).sum::<usize>() - comes[new].1.len();
    assert_eq!(counts.prompt_tokens.load(Relaxed), read as u64);
}

/// **Nobody is refused for one who stands first and gets no request slot.** One long prompt holds
/// the pages. Twelve that need more than are left came early, and 400 s later one whose text lies
/// in the host's memory. It stands before them all, but there is no room for its copy while others
/// run, so they get the request slots before it. All are answered.
#[test]
fn nobody_is_refused_for_one_who_gets_no_request_slot() {
    const YOUNG: u64 = 14;
    let mut comes = vec![(0, tokens(5_000, 300), 90)];
    comes.extend((0..12).map(|i| (1, tokens(20_000 + 1_000 * i, 200), 3)));
    comes.push((40, tokens(1_000, 202), 3));
    let mut h = Made {
        longest: 400,
        ..Made::new(120)
    };
    h.host.most = 64;
    h.host.has.insert(YOUNG, 200);
    let scheduler = h.scheduler_for(8);
    let counts = scheduler.events.counts();
    let mut stood = 0;
    let who = plays_seen(
        &mut h,
        scheduler,
        &comes,
        |t| t as u64 * 10,
        |_, _, scheduler| {
            let first = scheduler.waiting.front();
            stood += u32::from(first.is_some_and(|o| o.req.number == YOUNG));
        },
    );
    let refused = counts.refused_as_busy.load(Relaxed);
    assert_eq!(refused, 0, "refused, though the young one had no slot");
    assert!(who.iter().all(|q| h.asked[q].ended == Some(EndWire::Done)));
    assert!(stood > 10, "it stood first in {stood} iterations");
}

/// The line of the server at a refusal names both, and how long each waited.
#[test]
fn a_refusal_says_who_passed() {
    let of = |number, ms| (req(number), Duration::from_millis(ms));
    assert_eq!(
        says_who_passed(of(17, 312_340), of(912, 260)),
        "coral: request 17 waited 312.3 s and is told that the server is busy: request 912, which waited 0.3 s, got a request slot"
    );
}

/// **Who has waited for the bound gets the next request slot**, though shorter ones come and come.
/// Until then they pass it.
#[test]
fn long_wait_is_admitted_first() {
    let mut comes: Vec<Arrival> = (0..14)
        .map(|i| (0, tokens(2_000 + 100 * i, 20), 9))
        .collect();
    comes.push((0, tokens(1_000, 90), 3));
    let long = comes.len() - 1;
    comes.extend((0..120).map(|i| (1 + i as usize / 2, tokens(20_000 + 100 * i, 10), 9)));
    // The fourteen that came with it stand before it in any case.
    for rule in [BY, TWO_KINDS] {
        let mut h = Made {
            longest: 100,
            ..Made::new(200)
        };
        let never = place(&slots_given_by(rule, &mut h, &comes, |_| 0), long);
        let mut h = Made {
            longest: 100,
            ..Made::new(200)
        };
        let bound = place(
            &slots_given_by(rule, &mut h, &comes, |t| if t < 30 { 0 } else { 300 }),
            long,
        );
        println!("SAT {rule:?}: behind {never} others without a clock, behind {bound} with the bound at iteration 30");
        assert!(
            never > 60 && (14..40).contains(&bound),
            "{rule:?}: {never} without a clock, {bound} with one"
        );
    }
}

/// **Who lacks pages lets others pass**: its text lies in the host's memory, so it has the fewest
/// unread tokens and stands first, and two that write hold the pages that it needs. Those behind it
/// that find some need not wait.
#[test]
fn who_lacks_pages_lets_others_pass() {
    let mut h = Made {
        longest: 160,
        ..Made::new(60)
    };
    h.host.most = 64;
    // The third to ask.
    h.host.has.insert(3, 120);
    let mut comes = vec![
        (0, tokens(5_000, 60), 60),
        (0, tokens(6_000, 60), 60),
        (10, tokens(1_000, 122), 3),
    ];
    comes.extend((0..24).map(|i| (14, tokens(20_000 + 100 * i, 9), 4)));
    let scheduler = h.scheduler_for(8).with_policy(Box::new(BY));
    let sat = played(&mut h, scheduler, &comes, |_| 0);
    println!("SAT {sat:?}");
    let passed = place(&sat, 2) - 2;
    assert!(passed >= 2, "{passed} passed it: {sat:?}");
}

/// **Who has waited for the bound is passed by nobody while it waits for room for its copy.** Its
/// text lies in the host's memory. One writes all the while, and texts that rest hold the pages
/// here: each page has to be copied out before it is free, one at a time. Short questions come at
/// every iteration. It comes at each of many iterations, so in some of them the room is not there.
/// So it is where many wait and where the line goes by arrival, for too few wait. Control: without
/// a bound they pass it. They come 250 s after it, and not more than 300, or it would be refused.
#[test]
fn who_waited_long_and_waits_for_room_is_passed_by_nobody() {
    let passed = |beyond: usize, max_wait: u64| {
        let passed = (4..34).map(|comes_at| {
            let mut h = Made {
                longest: 160,
                ..Made::new(60)
            };
            h.host.most = 1;
            let mut comes = vec![(0, tokens(1_500, 9), 100)];
            comes.extend((0..5).map(|i| (0, tokens(2_000 + 100 * i, 40), 3)));
            let back = comes.len();
            h.host.has.insert(back as u64 + 1, 120);
            comes.push((comes_at, tokens(1_000, 122), 3));
            comes.extend((0..60).map(|i| {
                (
                    comes_at + 2 + i as usize / 2,
                    tokens(20_000 + 100 * i, 9),
                    4,
                )
            }));
            let rule = Order {
                beyond,
                max_wait: Duration::from_secs(max_wait),
                ..ALWAYS
            };
            let scheduler = h.scheduler().with_request_slots(ROOMY);
            let scheduler = scheduler.with_policy(Box::new(rule));
            let sat = played(&mut h, scheduler, &comes, |t| {
                if t <= comes_at {
                    0
                } else {
                    250
                }
            });
            // Those that came behind it, before it in the order of request slots.
            sat[..place(&sat, back)]
                .iter()
                .filter(|s| s.0 > back)
                .count()
        });
        let passed: Vec<usize> = passed.collect();
        println!("SAT beyond {beyond}, bound {max_wait} s, passed by the iteration at which it came: {passed:?}");
        passed.iter().sum::<usize>()
    };
    // By arrival fewer get ready to pass it: 6 of these loads' requests, and 16 by their unread
    // tokens.
    for (beyond, least) in [(0, 10), (1_000, 4)] {
        let (never, bound) = (passed(beyond, 100_000), passed(beyond, 200));
        assert!(
            never >= least && bound == 0,
            "beyond {beyond}: {never} passed it without a bound, and {bound} with one"
        );
    }
}

/// **Who was preempted in the middle of an answer is passed by nobody either, from the first moment
/// on**, with one that waits as with many, and also where the policy says nothing of who goes
/// first.
#[test]
fn who_was_preempted_holds_the_line_at_once() {
    for by in [Some(0), Some(1_000), None] {
        // Two may come to 16 pages each: the younger one is preempted once the pool is full, and
        // the session says how many tokens its client has.
        let (mut h, clients) = (
            Made {
                anew: Some(true),
                ..Made::new(20)
            },
            Clients::default(),
        );
        let mut scheduler = h.scheduler();
        if let Some(beyond) = by {
            scheduler = scheduler.with_policy(Box::new(Order { beyond, ..BY }));
        }
        let mut new = [9_000, 100].map(|c| root(h.ask(tokens(c, 5), 58))).to_vec();
        while scheduler.went.preemptions == 0 || scheduler.waiting.is_empty() {
            assert!(
                !h.asked.values().all(|a| a.ended.is_some()),
                "nobody was preempted"
            );
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                .expect("the session goes on");
        }
        assert!(scheduler.blocks_admission(&scheduler.waiting[0]), "{by:?}");
    }
}

/// A load of so many first questions, some with the same beginning, half of which come back.
fn load(d: &mut Dice, requests: u32) -> Vec<Arrival> {
    let mut comes: Vec<Arrival> = vec![];
    for i in 0..requests {
        let alike = tokens(500_000 + 1_000 * d.pick(2) as u32, 4 * d.pick(6) as u32);
        let prompt = [alike, tokens(1_000 * (i + 1), 1 + d.pick(60) as u32)].concat();
        let (at, says) = (d.pick(20), 1 + d.pick(20));
        if d.pick(2) == 0 {
            comes.push((at + 20 + d.pick(60), again(&prompt, says), 1 + d.pick(9)));
        }
        comes.push((at, prompt, says));
    }
    comes
}

/// **With as many requests as the target's number not one batch is another**: what the scheduler
/// does, call for call, is what it does for a target that names none. Control: with three times as
/// many it is not.
#[test]
fn as_many_as_the_number_go_as_they_came() {
    let same = |seed: u64, requests: usize| {
        let mut d = Dice(seed * 17 + 9);
        let (states, pages) = (d.pick(2) == 0, 60 + d.pick(60));
        let mut comes = load(&mut d, 12 * requests as u32 / MANY as u32);
        comes.truncate(requests);
        let [named, none] = [Some(BY), None].map(|rule| {
            let mut h = Made {
                longest: 160,
                recurrent_states: states,
                ..Made::new(pages)
            };
            let scheduler = h.scheduler().with_request_slots(ROOMY);
            let scheduler = match rule {
                Some(by) => scheduler.with_policy(Box::new(by)),
                None => scheduler,
            };
            let sat = played(&mut h, scheduler, &comes, |t| 9 * t as u64);
            (h.did, sat)
        });
        named == none
    };
    let other = (0..40).filter(|seed| !same(*seed, 3 * MANY)).count();
    println!("SAT otherwise in {other} of 40 loads of {}", 3 * MANY);
    assert!(
        (0..40).all(|seed| same(seed, MANY)),
        "a server for {MANY} does something else"
    );
    assert!(other > 10, "{other} of 40 loads of three times as many");
}

/// **Whatever comes, everybody ends with the right tokens**: many chats at once, some with the same
/// beginning and some that come back, with a state for each or none, behind a window or not, with
/// one batch on its way or two.
#[test]
fn many_at_once_all_end() {
    let mut early = [0, 0];
    for (rule, seed) in [BY, TWO_KINDS]
        .iter()
        .flat_map(|rule| (0..80).map(move |seed| (rule, seed)))
    {
        let mut d = Dice(seed * 13 + 3);
        let window = if d.pick(3) == 0 { Some(16) } else { None };
        let (states, depth) = (
            window.is_none() && d.pick(2) == 0,
            if window.is_some() { 1 } else { 1 + d.pick(2) },
        );
        let mut h = Made {
            longest: 160,
            recurrent_states: states,
            depth,
            window,
            anew: Some(d.pick(2) == 0),
            ..Made::new(60 + d.pick(60))
        };
        let requests = 14 + d.pick(10) as u32;
        let comes = load(&mut d, requests);
        let slow = 1 + d.pick(9) as u64;
        let sat = slots_given_by(*rule, &mut h, &comes, |t| t as u64 * slow);
        early[usize::from(rule.short.is_some())] += sat
            .windows(2)
            .filter(|w| comes[w[0].0].0 > comes[w[1].0].0)
            .count();
    }
    println!("SAT {early:?} times before one that came sooner");
    assert!(
        early.iter().all(|n| *n > 80),
        "{early:?}: the line went by who came first"
    );
}

/// Of requests that all come at once, the batch behind which each had its first token: `long`
/// tokens, then a short one, then `others` with as many tokens as fit no batch.
fn first_tokens(
    by: impl SchedulingPolicy + 'static,
    long: u32,
    others: u32,
    clock: Option<u64>,
) -> (usize, usize) {
    let mut h = Made {
        longest: 400,
        ..Made::new(400)
    };
    let now = Arc::new(AtomicU64::new(0));
    let says = Arc::clone(&now);
    let mut scheduler = h.scheduler().with_policy(Box::new(by)).paced_by(
        move || Duration::from_secs(says.load(Relaxed)),
        FIRST_COPIES,
    );
    let clients = Clients::default();
    let prompts: Vec<Vec<u32>> = [tokens(1_000, long), tokens(9_000, 9)]
        .into_iter()
        .chain((0..others).map(|i| tokens(10_000 + 1_000 * i, 60)))
        .collect();
    let who: Vec<u64> = prompts.iter().map(|p| h.ask(p.clone(), 4)).collect();
    // The long one has its request slot, and a piece of it is in, when all others come.
    scheduler
        .schedule(&mut h, &clients, vec![root(who[0])], &[])
        .expect("the session goes on");
    scheduler
        .schedule(&mut h, &clients, vec![], &[])
        .expect("the session goes on");
    now.store(clock.unwrap_or(0), Relaxed);
    let (mut new, mut at) = (
        who[1..].iter().map(|q| root(*q)).collect(),
        vec![0; who.len()],
    );
    for _ in 0..5_000 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        for (i, q) in who
            .iter()
            .enumerate()
            .filter(|(_, q)| !h.asked[q].heard.is_empty())
        {
            if at[i] == 0 {
                at[i] = h.went.len();
                println!(
                    "READ {long} beside {others}: request {q} has its first token behind batch {}",
                    at[i]
                );
            }
        }
        if h.asked.values().all(|a| a.ended.is_some()) {
            break;
        }
    }
    for (q, p) in who.iter().zip(&prompts) {
        assert_eq!(
            (h.asked[q].ended, &h.asked[q].heard),
            (Some(EndWire::Done), &story(p, 4)),
            "request {q}"
        );
    }
    (at[0], at[1])
}

/// **A short prompt is read before the rest of a long one**, though that one came first and is half
/// read, while more than 12 prompts wait. With 12 it is read behind it, as they came; by the rules
/// whatever number waits it is read before it with nobody else there.
#[test]
fn a_short_prompt_is_read_before_the_rest_of_a_long_one() {
    for (by, others) in [
        (BY, 12),
        (ALWAYS, 0),
        (ALWAYS, 10),
        (TWO_KINDS, 0),
        (TWO_KINDS, 10),
    ] {
        let (long, short) = first_tokens(by, 300, others, None);
        assert!(
            short + 5 < long,
            "{by:?}, {others}: the short one behind batch {short}, the long one behind {long}"
        );
    }
    // With 300 for a number the long one is short too: it came first, and is read first.
    for by in [
        BY,
        Order {
            short: Some(UnreadTokens(300)),
            ..TWO_KINDS
        },
    ] {
        let (long, short) = first_tokens(by, 300, 10, None);
        assert!(
            long <= short,
            "{by:?}: the short one behind batch {short}, the long one behind {long}"
        );
    }
}

/// **A policy is told how much is still to be read, and how much the last step read**: with one
/// prompt of 300 tokens the first falls to 0, and the second says by how much it fell with the step
/// that is over.
#[test]
fn a_policy_is_told_what_is_unread_and_what_was_read() {
    let mut h = Made {
        longest: 400,
        ..Made::new(400)
    };
    let now = Arc::new(AtomicU64::new(0));
    let clock = Arc::clone(&now);
    let mut scheduler = h
        .scheduler()
        .timing(move || Duration::from_millis(clock.load(Relaxed)));
    let (clients, q) = (Clients::default(), h.ask(tokens(1_000, 300), 3));
    let (mut new, mut told) = (vec![root(q)], vec![(300, 0)]);
    while h.asked[&q].heard.is_empty() {
        assert!(told.len() < 400, "it was never read: {told:?}");
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        now.fetch_add(10, Relaxed);
        let moment = scheduler.moment();
        told.push((moment.unread_tokens, moment.read_tokens));
    }
    println!("TOLD {told:?}");
    // The step that is over as a call returns was made by the call before.
    let steps: Vec<_> = told
        .windows(3)
        .map(|w| (w[0].0 - w[1].0, w[2].1))
        .filter(|(fell, _)| *fell > 0)
        .collect();
    assert!(
        steps.len() > 5 && steps.iter().all(|(fell, read)| fell == read),
        "{told:?}"
    );
    assert!(told.iter().any(|t| t.0 == 0), "{told:?}");
}

/// **A policy is told how long the one who came first has waited**, whether it has a request slot
/// or not, and of nobody once all are read.
#[test]
fn a_policy_is_told_the_longest_wait() {
    let mut h = Made {
        longest: 400,
        ..Made::new(400)
    };
    let now = Arc::new(AtomicU64::new(0));
    let clock = Arc::clone(&now);
    let mut scheduler = h.scheduler().paced_by(
        move || Duration::from_millis(clock.load(Relaxed)),
        FIRST_COPIES,
    );
    // Five for four request slots: the first comes at 0 ms and the others at 10.
    let clients = Clients::default();
    let who: Vec<u64> = (0..5)
        .map(|i| h.ask(tokens(1_000 * (i + 1), 300), 2))
        .collect();
    assert_eq!(
        scheduler.moment().longest_wait,
        Duration::ZERO,
        "nobody is here"
    );
    scheduler
        .schedule(&mut h, &clients, vec![root(who[0])], &[])
        .expect("the session goes on");
    now.store(10, Relaxed);
    let (mut new, mut told) = (who[1..].iter().map(|q| root(*q)).collect(), vec![]);
    for _ in 0..5_000 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        told.push(scheduler.moment().longest_wait.as_millis() as u64);
        now.fetch_add(1, Relaxed);
        if h.asked.values().all(|a| a.ended.is_some()) {
            break;
        }
    }
    println!("TOLD {told:?}");
    let first = told
        .iter()
        .zip(10..)
        .take_while(|(wait, at)| **wait == *at)
        .count();
    assert!(first > 1, "the first one waits since 0 ms: {told:?}");
    assert!(
        told[first..]
            .iter()
            .zip(10 + first as u64..)
            .all(|(wait, at)| *wait == at - 10 || *wait == 0),
        "{told:?}"
    );
    assert_eq!(told.last(), Some(&0), "all are read: {told:?}");
}

/// **A policy is told whose reading has begun**: by one that lets those go first the short prompt
/// waits for the rest of the long one, though it has the fewest tokens; by the fewest alone it goes
/// before it.
#[test]
fn a_prompt_that_is_begun_is_read_to_its_end() {
    for others in [0, 10] {
        let (long, short) = first_tokens(BegunFirst, 300, others, None);
        // The last step of the long one has room for the short one too.
        assert!(
            long <= short,
            "{others}: the short one behind batch {short}, the long one behind {long}"
        );
        let (long, short) = first_tokens(ALWAYS, 300, others, None);
        assert!(
            short < long,
            "{others}: the short one behind batch {short}, the long one behind {long}"
        );
    }
}

/// `decoding` requests decode, and a prompt of 300 tokens comes with `others` more. A batch with
/// prompt tokens takes `read` ms and one of answers alone 10. Of the batches from then on, while
/// all of them decode and somebody reads: how many of answers alone went between each two with
/// prompt tokens. `read: None`: the server has no clock. `alike`: every size of a batch may take
/// prompt tokens, as those of a server whose steps try drafts, so a batch's plan does not say
/// whether it read.
fn steps_between(
    rule: bool,
    decoding: u32,
    others: u32,
    read: Option<u64>,
    alike: bool,
) -> Vec<usize> {
    let mut h = Made {
        longest: 400,
        ..Made::new(1_200)
    };
    // The plans for prompts by their sizes: a batch of answers alone goes by a smaller one.
    let reads: Vec<bool> = h
        .plans
        .iter()
        .map(|p| p.is_some_and(|p| p.takes_prompts))
        .collect();
    if alike {
        h.plans
            .iter_mut()
            .flatten()
            .for_each(|p| (p.takes_prompts, p.takes_silent_steps) = (true, true));
    }
    let now = Arc::new(AtomicU64::new(0));
    let clock = Arc::clone(&now);
    let mut scheduler = h.scheduler();
    if rule {
        // All go by arrival.
        scheduler = scheduler.with_policy(Box::new(Order {
            beyond: usize::MAX,
            turns: true,
            ..BY
        }));
    }
    if read.is_some() {
        scheduler = scheduler.timing(move || Duration::from_millis(clock.load(Relaxed)));
    }
    let clients = Clients::default();
    let who: Vec<u64> = (0..decoding)
        .map(|i| h.ask(tokens(1_000 * (i + 1), 9), 200))
        .collect();
    let all: Vec<u64> = (0..=others)
        .map(|i| h.ask(tokens(20_000 + 10_000 * i, 300), 1))
        .collect();
    let prompts = |plan: u32| reads[plan as usize];
    let (mut new, mut from, mut until) = (who.iter().map(|q| root(*q)).collect(), None, None);
    for _ in 0..5_000 {
        let went = h.went.len();
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        // One batch is on its way at a time, so what went now is what the next call waits for.
        if let Some(plan) = h.went.get(went) {
            now.fetch_add(
                if prompts(*plan) {
                    read.unwrap_or(0)
                } else {
                    10
                },
                Relaxed,
            );
        }
        if from.is_none() && who.iter().all(|q| !h.asked[q].heard.is_empty()) {
            (from, new) = (Some(h.went.len()), all.iter().map(|q| root(*q)).collect());
        }
        let read = all.iter().all(|q| !h.asked[q].heard.is_empty());
        if until.is_none() && (read || who.iter().any(|q| h.asked[q].ended.is_some())) {
            until = Some(h.went.len());
        }
        if h.asked.values().all(|a| a.ended.is_some()) {
            break;
        }
    }
    assert!(
        h.asked.values().all(|a| a.ended == Some(EndWire::Done)),
        "somebody has no end"
    );
    let went = &h.went[from.expect("all of them decode")
        ..until.expect("the prompts are read, or a decoding request has ended")];
    println!("BETWEEN {decoding} decode, {others} more, {read:?} ms: {went:?}");
    let at: Vec<usize> = went
        .iter()
        .enumerate()
        .filter(|(_, p)| prompts(**p))
        .map(|(i, _)| i)
        .collect();
    let mut between: Vec<usize> = at.windows(2).map(|w| w[1] - w[0] - 1).collect();
    // By the last one a request may have had its last decode step: then none decodes, and the
    // prompt goes on at once.
    between.pop();
    between
}

/// **Answers get as much time as reading, while no more prompts wait than answers are being
/// written.** A step that reads as long as eight of answers alone has eight of them behind it, one
/// as long as two has two. With more waiting than writing, without a clock, or by a target that
/// names no such order, prompts are read one step behind the other.
#[test]
fn answers_get_as_much_time_as_reading() {
    for alike in [false, true] {
        for (decoding, others, read, steps) in
            [(1, 0, 80, 8), (1, 0, 20, 2), (1, 0, 75, 8), (3, 2, 80, 8)]
        {
            let own = steps_between(true, decoding, others, Some(read), alike);
            let all = own.len() > 5 && own.iter().all(|n| *n == steps);
            assert!(
                all,
                "sizes alike {alike}: {decoding} decode, {others} more, {read} ms: {own:?}"
            );
        }
    }
    for (rule, others, read) in [(true, 5, Some(80)), (true, 0, None), (false, 0, Some(80))] {
        let none = steps_between(rule, 1, others, read, true);
        assert!(
            none.len() > 5 && none[..5].iter().all(|n| *n == 0),
            "{rule}, {others} more, {read:?} ms: {none:?}"
        );
    }
}

/// **Over the sizes of a real play, somebody who comes to 1, 8 or 31 long decoding requests is read
/// while they decode**: a prompt that takes two of the largest steps, each with no more steps of
/// answers before it than take as long as the last one that read, and one more; and answers get
/// about as much time as reading meanwhile. Every size of such a play takes prompt tokens and
/// drafts, so a rule that asks a step's size whether it read never reads it: the decoding requests
/// end first.
#[test]
fn who_comes_to_long_writers_is_read_while_they_write() {
    for (play, sizes) in sizes_of_plays() {
        // A step of answers has a token and the drafts of each request, and goes by a size of just
        // so many.
        let alone = |size: &PlanLimits| {
            size.max_steps <= size.max_requests * (1 + size.max_proposed_tokens)
        };
        let widest = sizes
            .iter()
            .max_by_key(|(size, _)| size.max_steps)
            .expect("a play has sizes");
        let shortest = sizes
            .iter()
            .map(|(_, ms)| *ms)
            .min()
            .expect("a play has sizes");
        let prompt = u32::try_from(2 * widest.0.max_steps - 192).expect("a small prompt");
        for decoding in [1u32, 8, 31] {
            let mut h = Made {
                longest: prompt + 100,
                ..Made::new(6_000)
            };
            h.plans = sizes.iter().map(|(size, _)| Some(*size)).collect();
            let now = Arc::new(AtomicU64::new(0));
            let clock = Arc::clone(&now);
            let scheduler = h.scheduler_for(32).with_policy(Box::new(Order {
                turns: true,
                ..ALWAYS
            }));
            let mut scheduler =
                scheduler.timing(move || Duration::from_millis(clock.load(Relaxed)));
            let clients = Clients::default();
            let who: Vec<u64> = (0..decoding)
                .map(|i| h.ask(tokens(1_000 * (i + 1), 9), 200))
                .collect();
            let comes = h.ask(tokens(100_000, prompt), 1);
            let (mut new, mut from): (Vec<_>, _) = (who.iter().map(|q| root(*q)).collect(), None);
            while h.asked[&comes].heard.is_empty() {
                let went = h.went.len();
                scheduler
                    .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                    .expect("the session goes on");
                h.went.get(went).into_iter().for_each(|plan| {
                    now.fetch_add(sizes[*plan as usize].1, Relaxed);
                });
                if from.is_none() && who.iter().all(|q| !h.asked[q].heard.is_empty()) {
                    (from, new) = (Some(h.went.len()), vec![root(comes)]);
                }
                assert!(
                    who.iter().all(|q| h.asked[q].ended.is_none()),
                    "{play}, {decoding} write: one ended first"
                );
            }
            let went = &h.went[from.expect("all of them decode")..];
            let of = |reads: bool| {
                went.iter()
                    .map(|p| sizes[*p as usize])
                    .filter(move |v| alone(&v.0) != reads)
            };
            let (steps, read) = (of(true).count(), of(true).map(|v| v.1).sum::<u64>());
            let (answers, wrote) = (of(false).count(), of(false).map(|v| v.1).sum::<u64>());
            println!(
                "COMES, {play}, to {decoding}: {steps} steps of {read} ms read, {answers} of {wrote} ms answers alone"
            );
            let most = 2 * (widest.1 / shortest + 2) + 2;
            assert!(
                steps == 2 && went.len() as u64 <= most,
                "{play}, {decoding} write: {went:?}"
            );
            assert!(
                wrote * 2 > read && wrote < read + read / 4,
                "{play}, {decoding} write: {read} ms read, {wrote} ms of answers"
            );
        }
    }
}

/// What became of a long prompt that is read beside two who write, and of a short one that comes
/// behind the first step that read.
#[derive(Debug, PartialEq, Eq)]
struct Ride {
    /// The size of each step from the first one that read the long prompt on, until both have their
    /// first token: 4 tokens for 10 ms, 64 for 20, 256 for 80.
    steps: Vec<u32>,
    /// Behind how many steps from there on the short one had its first token.
    short: usize,
    /// How long the first turn of answers took, in ms.
    turn: u64,
    /// When the long one had its first token, in ms from the first step.
    long: u64,
}

/// The same where at most `rides` prompt tokens ride along and the short prompt has `short`.
fn a_ride(rides: u32, short: u32) -> Ride {
    const TOOK: [u64; 3] = [10, 20, 80];
    let size = |steps, prompts| {
        Some(PlanLimits {
            max_requests: 4,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: prompts,
            takes_answers: true,
        })
    };
    let mut h = Made {
        longest: 1_400,
        plans: vec![size(4, false), size(64, true), size(256, true)],
        ..Made::new(1_200)
    };
    let now = Arc::new(AtomicU64::new(0));
    let clock = Arc::clone(&now);
    let mut scheduler = h
        .scheduler()
        .with_policy(Box::new(Order {
            beyond: usize::MAX,
            turns: true,
            rides,
            ..BY
        }))
        .timing(move || Duration::from_millis(clock.load(Relaxed)));
    let clients = Clients::default();
    // Two write: with more who wait than who write the answers would have no turn. The long one's
    // last piece leaves room for the whole short one: of one that a full step had begun, the rest
    // could ride.
    let writes = [1_000, 5_000].map(|from| h.ask(tokens(from, 9), 200));
    let [long, comes] =
        [(20_000, 1_160), (40_000, short)].map(|(from, n)| h.ask(tokens(from, n), 1));
    let mut new: Vec<_> = writes.iter().chain([&long]).map(|q| root(*q)).collect();
    let mut came = None;
    let mut heard = [None; 2];
    for _ in 0..400 {
        let went = h.went.len();
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        let Some(plan) = h.went.get(went).copied() else {
            continue;
        };
        now.fetch_add(TOOK[plan as usize], Relaxed);
        if came.is_none() && plan == 2 {
            (came, new) = (Some((went, now.load(Relaxed) - 80)), vec![root(comes)]);
        }
        let Some((first, from)) = came else { continue };
        for (at, q) in heard.iter_mut().zip([comes, long]) {
            if at.is_none() && !h.asked[&q].heard.is_empty() {
                // The step that has just gone is not over.
                *at = Some((went - first, now.load(Relaxed) - from - TOOK[plan as usize]));
            }
        }
        if heard.iter().all(Option::is_some) {
            break;
        }
    }
    assert!(
        writes.iter().all(|q| h.asked[q].ended.is_none()),
        "one writes no more"
    );
    let steps = &h.went[came.expect("the long one is read").0..];
    let ([Some((short, _)), Some((_, long))], Some(turn)) =
        (heard, steps[1..].iter().position(|p| *p == 2))
    else {
        panic!("{heard:?}, {steps:?}")
    };
    Ride {
        steps: steps.iter().map(|p| [4, 64, 256][*p as usize]).collect(),
        short,
        turn: steps[1..=turn].iter().map(|p| TOOK[*p as usize]).sum(),
        long,
    }
}

/// **A short prompt rides in the answers' turn, and the turn gets no longer by it**: it has its
/// first token behind the first step of the turn, the turn takes as long as the step that read, as
/// without it, and the long one has its first token no later.
#[test]
fn a_short_prompt_rides_and_the_long_one_waits_no_longer() {
    let (with, without) = (a_ride(60, 60), a_ride(0, 60));
    println!("RIDES {with:?}\nWAITS {without:?}");
    assert!(
        with.short <= 2 && without.short > 10,
        "{with:?}, {without:?}"
    );
    assert_eq!((with.turn, without.turn), (80, 80));
    assert!(with.long <= without.long, "{with:?}, {without:?}");
}

/// **A prompt with one token more to read than may ride does not**, and no piece of it nor of the
/// long one goes in the turn: each step is as without the rule.
#[test]
fn a_prompt_of_one_token_more_does_not_ride() {
    assert_eq!(a_ride(60, 61), a_ride(0, 61));
}

/// **A step that took far too long costs a prompt no more than that time once more**: behind one of
/// 10 s, a thousand of answers alone would have their turn; the decoding request ends after 200,
/// and the prompt goes on.
#[test]
fn a_slow_step_keeps_no_prompt_out() {
    let own = steps_between(true, 1, 0, Some(10_000), false);
    assert!(own.len() <= 1, "{own:?}");
}

/// **Who has waited for the bound is read before all**: the long one came 300 s before the others,
/// so nobody passes it.
#[test]
fn who_waited_long_is_read_before_all() {
    for (by, others) in [(BY, 12), (ALWAYS, 0)] {
        let (long, short) = first_tokens(by, 300, others, Some(300));
        assert!(
            long <= short,
            "{by:?}, {others}: the short one behind batch {short}, the long one behind {long}"
        );
    }
}

/// **The same in the form of a target with sliding windows and that rule**: always a store behind a
/// window of one page, as tight as a start makes it, no copies from the host's memory, 1 to 32
/// first questions at once of which half come back, and pools of 60 to 119 pages. 120 loads without
/// draft tokens and 120 with them. In each the order of request slots is counted that differs from
/// the order of coming.
#[test]
fn many_behind_a_window_of_one_page_all_end() {
    for passes in [false, true] {
        let (mut ended, mut moved, mut asked, mut found) = (0, 0, 0, 0);
        for seed in 0..120 {
            let mut d = Dice(seed * 29 + 5);
            let mut h = windowed(PAGE as u32, d.pick(12) as u32, 60 + d.pick(60));
            (h.passes, h.sure, h.by_positions, h.anew) = (
                if passes { seed + 1 } else { 0 },
                d.pick(2) == 0,
                passes,
                Some(d.pick(2) == 0),
            );
            // A third of the loads have fewer chats than any number that a target named before.
            let requests = if seed % 3 == 0 {
                1 + d.pick(12)
            } else {
                24 + d.pick(9)
            } as u32;
            let comes = load(&mut d, requests);
            let slow = 1 + d.pick(9) as u64;
            let scheduler = h.scheduler().with_request_slots(ROOMY);
            let scheduler = scheduler.with_policy(Box::new(Order {
                turns: true,
                ..ALWAYS
            }));
            let sat = played(&mut h, scheduler, &comes, |t| t as u64 * slow);
            assert_eq!(sat.len(), comes.len(), "draft passes {passes}, seed {seed}");
            moved += usize::from(sat.windows(2).any(|w| comes[w[0].0].0 > comes[w[1].0].0));
            found += sat.iter().filter(|s| s.1 > 0).count();
            (ended, asked) = (ended + 1, asked + comes.len());
        }
        println!("SAT draft passes {passes}: {ended} of 120 loads ended, {asked} requests, all with their right tokens; the order changed in {moved} loads, {found} requests found tokens");
        assert!(
            moved > 80,
            "draft passes {passes}: the order changed in {moved} loads"
        );
    }
}

/// Prompts of so many tokens as `longs` says come at once, and beside them `others` clients that
/// each send short questions one behind the other, without an end. The cache has filled the pool,
/// and a page of it is free only once it has a copy: `copied` go at once. An iteration takes a
/// second. Of the long ones, the longest wait for a first token and the longest time in a request
/// slot before it; and the longest wait of a short question.
fn long_beside_short_ones(
    rule: impl SchedulingPolicy + 'static,
    others: usize,
    copied: u32,
    longs: &[u32],
) -> [usize; 3] {
    let mut h = Made {
        gives_up: Some(0),
        longest: 160,
        ..Made::new(60)
    };
    (h.host.most, h.host.rests) = (copied, u32::MAX);
    let now = Arc::new(AtomicU64::new(0));
    let clock = || {
        let now = Arc::clone(&now);
        move || Duration::from_secs(now.load(Relaxed))
    };
    let mut scheduler = h
        .scheduler()
        .with_request_slots(ROOMY)
        .with_policy(Box::new(rule))
        .timing(clock())
        .paced_by(clock(), FIRST_COPIES);
    let clients = Clients::default();
    let (mut waits, mut longest) = (BTreeMap::new(), 0);
    // Each long one that has no first token yet, and for how long it has had a request slot.
    let (mut long, mut most) = (BTreeMap::new(), 0);
    // The pool is full of old texts by then.
    let comes = 100;
    for t in 0..1_000 {
        now.store(t as u64, Relaxed);
        let mut new = vec![];
        for n in longs.iter().filter(|_| t == comes) {
            let q = h.ask(tokens(9_000 + 1_000 * long.len() as u32, *n), 2);
            long.insert(q, 0);
            new.push(root(q));
        }
        waits.retain(|q, came| {
            if h.asked[q].heard.is_empty() {
                return true;
            }
            longest = longest.max(t - *came);
            false
        });
        while waits.len() < others {
            let q = h.ask(tokens(100_000 + 100 * h.asked.len() as u32, 12), 2);
            waits.insert(q, t);
            new.push(root(q));
        }
        scheduler
            .schedule(&mut h, &clients, new, &[])
            .expect("the session goes on");
        counts_no_page_too_many(&h, &scheduler, "long ones beside short ones");
        let ended = h
            .asked
            .values()
            .filter(|a| !matches!(a.ended, None | Some(EndWire::Done)));
        assert_eq!(ended.count(), 0, "iteration {t}: somebody was given up");
        for o in scheduler.ones.iter().flatten() {
            if let Some(had_slot) = long.get_mut(&o.req.number) {
                *had_slot += 1;
                most = most.max(*had_slot);
            }
        }
        long.retain(|q, _| h.asked[q].heard.is_empty());
        if t >= comes && long.is_empty() {
            return [t - comes, most, longest];
        }
    }
    [usize::MAX, most, longest]
}

/// **Whoever has waited for the policy's limit is passed by nobody in the taking of pages**: a long
/// prompt that has a request slot reads its next piece with eight pages, and each copy that is over
/// frees fewer. Once it has its slot it has its first token within the limit and the time in which
/// the copies free its text's 15 pages twice, with a copy in two iterations. So it is where the
/// shortest are read first and where all go by arrival. Without the limit the short questions
/// behind it, with three pages each, take what comes free for as long as such come.
#[test]
fn who_waited_long_gets_its_pages_beside_endless_short_ones() {
    for (beyond, limit) in [(0, 30), (usize::MAX, 30), (0, 300), (usize::MAX, 300)] {
        let rule = Order {
            beyond,
            max_wait: Duration::from_secs(limit as u64),
            ..ALWAYS
        };
        for (others, copied) in [(4, 1), (6, 1), (12, 1), (12, 2), (24, 2)] {
            let [long, had_slot, short] = long_beside_short_ones(rule, others, copied, &[60]);
            println!("WAITS limit {limit} s, by arrival {}, beside {others}, {copied} pages a copy: the long one {long} s, {had_slot} of them with a request slot, a short one {short} s at most", beyond > 0);
            assert!(
                long < usize::MAX && had_slot <= limit + 2 * 2 * 15 / copied as usize,
                "limit {limit} s, by arrival {}, beside {others}, {copied} pages a copy: the first token behind {had_slot} s in its request slot",
                beyond > 0
            );
        }
    }
}

/// **The same with the rule of Qwen3.6 on FP8 weights with draft tokens** ([`AsFp8`]): beside few
/// short questions, which go by arrival and ride in the answers' turns, and beside many, of which
/// the shortest is read first. In the answers' turns nothing of the long one is read, so it may
/// take twice the time.
#[test]
fn who_waited_long_gets_its_pages_in_the_order_of_fp8() {
    let limit = AsFp8::MAX_WAIT.as_secs() as usize;
    for rides in [0, 12] {
        for (others, copied) in [(4, 1), (6, 1), (12, 1), (12, 2), (24, 2)] {
            let [long, had_slot, short] =
                long_beside_short_ones(AsFp8 { rides }, others, copied, &[60]);
            println!("WAITS as FP8, {rides} ride, beside {others}, {copied} pages a copy: the long one {long} s, {had_slot} of them with a request slot, a short one {short} s at most");
            assert!(
                long < usize::MAX && had_slot <= limit + 2 * 2 * 2 * 15 / copied as usize,
                "{rides} ride, beside {others}, {copied} pages a copy: the first token behind {had_slot} s in its request slot"
            );
        }
    }
}

/// **Several that waited for the limit at once all get their pages**, each a part at first: three
/// of 18 pages, of which all have a request slot at once in a pool of 60, and three of 36, of which
/// no two fit. The oldest takes first what comes free, and who has a slot counts with its whole
/// text, so what the others hold leaves enough for it.
#[test]
fn several_who_waited_long_all_get_their_pages() {
    let rule = Order {
        max_wait: Duration::from_secs(30),
        ..ALWAYS
    };
    for (longs, others, copied) in [
        ([72; 3], 12, 1),
        ([72; 3], 12, 2),
        ([144; 3], 0, 1),
        ([144; 3], 12, 1),
        ([144; 3], 12, 2),
        ([144, 72, 144], 24, 2),
    ] {
        let [long, had_slot, short] = long_beside_short_ones(rule, others, copied, &longs);
        println!("WAITS {longs:?} at once beside {others}, {copied} pages a copy: the last long one {long} s, {had_slot} s at most in a request slot, a short one {short} s at most");
        assert!(
            long < usize::MAX,
            "{longs:?} beside {others}, {copied} pages a copy: one has no first token"
        );
    }
}
