//! **Which request is preempted when the store is full.** Each request may get as long as the
//! longest text but ends long before that, and the store cannot hold all of them. As on a real
//! server, the scheduler is not told when an answer will end.
use super::deep::Dice;
use super::*;
use std::sync::atomic::Ordering::Relaxed;

/// A request: the iteration at which it arrives, its prompt, and the number of output tokens after
/// which it ends. It may get as long as `BlockOrigin::longest`.
type Arrival = (usize, Vec<u32>, usize);

/// How long the answers of a load stood still.
#[derive(Debug, Default)]
struct Stood {
    /// The most batches that went between two tokens of one answer.
    longest: usize,
    /// How many answers stood still for more than 100 batches.
    over: usize,
    batches: usize,
}

/// Serves the requests and checks that each gets its whole answer: the server ends none early.
fn served_whole(h: &mut Made, scheduler: &mut BatchScheduler<Made>, comes: &[Arrival]) -> Stood {
    let (clients, mut who) = (Clients::default(), vec![0; comes.len()]);
    // For each request, the tokens that it had and the batches that had gone when it got the last
    // one.
    let (mut had, mut stood, mut x) = (
        vec![(0, 0); comes.len()],
        vec![0; comes.len()],
        Stood::default(),
    );
    for t in 0..40_000 {
        let mut new = vec![];
        for (i, (_, prompt, says)) in comes.iter().enumerate().filter(|(_, c)| c.0 == t) {
            who[i] = h.ask(
                prompt.clone(),
                h.longest as usize + 1 - h.past() - prompt.len(),
            );
            h.stops.insert(who[i], *says);
            new.push(root(who[i]));
        }
        h.knocks = comes.iter().any(|c| c.0 == t + 1);
        scheduler
            .schedule(h, &clients, new, &[])
            .expect("the session goes on");
        counts_no_page_too_many(h, scheduler, "who gives way");
        let line: Vec<u64> = scheduler.waiting.iter().map(|o| o.req.number).collect();
        assert!(
            line.is_sorted(),
            "who gave way stands behind who came later: {line:?}"
        );
        x.batches = h.went.len();
        for (i, q) in who.iter().enumerate().filter(|(_, q)| **q > 0) {
            let n = h.asked[q].heard.len();
            if n > had[i].0 {
                stood[i] = if had[i].0 > 0 {
                    stood[i].max(x.batches.saturating_sub(had[i].1 + 1))
                } else {
                    0
                };
                had[i] = (n, x.batches);
            }
        }
        if comes.iter().all(|c| c.0 <= t) && h.asked.values().all(|a| a.ended.is_some()) {
            break;
        }
    }
    for (q, (_, prompt, says)) in who.iter().zip(comes) {
        let a = &h.asked[q];
        assert_eq!(
            (a.ended, &a.heard),
            (Some(EndWire::Done), &story(prompt, *says)),
            "request {q}"
        );
    }
    x.longest = stood.iter().copied().max().unwrap_or(0);
    x.over = stood.iter().filter(|n| **n > 100).count();
    x
}

/// Four chats that begin together. Each may come to 480 tokens but says fewer. When the second one
/// ends, the four hold some 210 pages.
fn four() -> Vec<Arrival> {
    [230, 170, 300, 340]
        .iter()
        .zip(1..)
        .map(|(says, i)| (0, tokens(1_000 * i, 40), *says))
        .collect()
}

/// **In a store of 200 pages, slightly too small for these four, no answer stands still for more
/// than 100 batches.** The request that came last is preempted, and goes on with its next token
/// when it comes back. Where the session takes its earlier output back in one token a step, that
/// takes as many batches as it said tokens, so it stands still for longer: up to 250.
#[test]
fn no_answer_stands_for_long_in_a_store_a_little_too_small() {
    for (pieces, most) in [(true, 100), (false, 250)] {
        let mut h = Made {
            longest: 480,
            anew: Some(pieces),
            ..Made::new(200)
        };
        let mut scheduler = h.scheduler();
        let x = served_whole(&mut h, &mut scheduler, &four());
        println!(
            "STOOD pieces {pieces}: {x:?}, gave way {}",
            scheduler.went.preemptions
        );
        assert!(
            x.longest <= most && scheduler.went.preemptions > 0,
            "pieces {pieces}: {x:?}"
        );
    }
}

/// **Every request ends with the right tokens** in stores that hold the longest text and little
/// more: with or without a recurrent state, with one or two batches in flight, with chats that
/// begin alike, and with clients whose tokens are sometimes held up. Most of the requests that are
/// preempted get new tokens before they are preempted again.
#[test]
fn everybody_ends_in_stores_that_are_too_small() {
    let (mut ways, mut idle) = (0, 0);
    for seed in 0..120 {
        let mut d = Dice(seed * 7 + 1);
        let longest = 160 + 4 * d.pick(60) as u32;
        let pages = longest as usize / PAGE + d.pick(40);
        let (recurrent_states, depth) = (d.pick(2) == 0, 1 + d.pick(2));
        let told = [[0, 2, 3, 7][d.pick(4)], 0];
        let mut h = Made {
            longest,
            recurrent_states,
            depth,
            told,
            anew: Some(d.pick(2) == 0),
            ..Made::new(pages)
        };
        // No more wait than there are slots, so the line goes by arrival.
        let mut scheduler = h.scheduler().with_request_slots(16);
        let comes: Vec<Arrival> = (0..4 + d.pick(6) as u32)
            .map(|i| {
                let alike = tokens(500_000 + 1_000 * d.pick(2) as u32, 4 * d.pick(6) as u32);
                let prompt = [alike, tokens(1_000 * (i + 1), 1 + d.pick(40) as u32)].concat();
                let most = longest as usize - prompt.len();
                (d.pick(60), prompt, 1 + d.pick(most))
            })
            .collect();
        let x = served_whole(&mut h, &mut scheduler, &comes);
        assert_eq!(
            Scheduler::<Made>::counts(&scheduler)
                .expect("counts")
                .unserved
                .load(Relaxed),
            0,
            "seed {seed}: {x:?}"
        );
        (ways, idle) = (ways + h.preemption_counts[0], idle + h.preemption_counts[1]);
    }
    println!("GAVE WAY {ways}, {idle} without a new token since the last time");
    assert!(ways > 100, "{ways}: the stores are not small");
    assert!(
        idle * 5 < ways,
        "{idle} of {ways} gave way again before they gave a token"
    );
}

/// **While the store holds all requests, none is preempted**, so a session that cannot preempt
/// serves them too.
#[test]
fn where_the_store_holds_all_nobody_gives_way() {
    let mut h = Made {
        longest: 480,
        anew: None,
        ..Made::new(400)
    };
    let mut scheduler = h.scheduler();
    let x = served_whole(&mut h, &mut scheduler, &four());
    assert_eq!((x.longest, scheduler.went.preemptions), (0, 0), "{x:?}");
}

/// **Who takes its pages one by one leaves room for the others.** The four need 212 pages when the
/// first of them ends, of 214, and nobody is preempted. With eight at once the first two take what
/// they have no use for yet, the two others lack a page, and the last gives way.
#[test]
fn pages_taken_one_by_one_hold_requests_that_eight_at_once_do_not() {
    let gave_way = |at_once| {
        let mut h = Made {
            longest: 480,
            anew: Some(true),
            ..Made::new(214)
        };
        let mut scheduler = h.scheduler();
        scheduler.knobs.pages_at_once = at_once;
        let _stood = served_whole(&mut h, &mut scheduler, &four());
        scheduler.went.preemptions
    };
    let (one, eight) = (gave_way(1), gave_way(8));
    assert!(
        one == 0 && eight > 0,
        "one by one {one}, eight at once {eight}"
    );
}

/// **That some requests cannot be preempted costs none its answer.** Four chats lack a page in the
/// same step, so nothing runs. The two youngest cannot be preempted, and the third is. The
/// iterations that this takes must not end the first one for having waited.
#[test]
fn some_who_cannot_give_way_cost_nobody_an_answer() {
    let mut h = Made {
        longest: 160,
        stay: [3, 4].into(),
        ..Made::new(40)
    };
    let mut scheduler = h.scheduler();
    let comes: Vec<Arrival> = (1..=4).map(|i| (0, tokens(1_000 * i, 5), 47)).collect();
    let _stood = served_whole(&mut h, &mut scheduler, &comes);
    assert_eq!(scheduler.went.preemptions, 1);
}

/// **A preempted request whose next run the session does not know is ended with a message**, and
/// does not keep its request slot for a run that is over. The others are served. No real session
/// does this; the made-up one is told to.
#[test]
fn who_is_preempted_and_not_known_any_more_is_ended() {
    let mut h = Made {
        longest: 160,
        forgets: [4].into(),
        ..Made::new(40)
    };
    let mut scheduler = h.scheduler();
    let clients = Clients::default();
    let four: Vec<u64> = (1..=4).map(|i| h.ask(tokens(1_000 * i, 5), 60)).collect();
    let mut new: Vec<_> = four.iter().map(|q| root(*q)).collect();
    for _ in 0..2_000 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    let ends: Vec<_> = four.iter().map(|q| h.asked[q].ended).collect();
    let done = Some(EndWire::Done);
    assert_eq!(ends, [done, done, done, Some(EndWire::Unserved)]);
    assert_eq!(
        Scheduler::<Made>::counts(&scheduler)
            .expect("counts")
            .unserved
            .load(Relaxed),
        1
    );
}

/// **In a store that one long prompt nearly fills, fewer short questions run beside it**: a further
/// request gets a slot only if some pages stay free for each request with a slot, more than its
/// short answer may still take. So 24 of 31 short ones have a request slot at once, and seven wait
/// until the first of those have ended, while the long prompt is still being read. The served test
/// of short questions beside a long prompt has a store with room for all: it asks how soon they are
/// read, not how many have a slot.
#[test]
fn a_store_that_a_long_prompt_nearly_fills_seats_fewer_short_questions() {
    let plan = |steps, prompts| {
        Some(PlanLimits {
            max_requests: 32,
            max_steps: steps,
            takes_silent_steps: prompts,
            max_proposed_tokens: 0,
            takes_prompts: prompts,
            takes_answers: true,
        })
    };
    // 800 of 1,024 pages are the long prompt's. A short question needs one, and 8 must stay free
    // for each request with a slot.
    let mut h = Made {
        longest: 3_400,
        plans: vec![plan(32, false), plan(96, true)],
        ..Made::new(1_024)
    };
    let mut scheduler = h
        .scheduler()
        .with_request_slots(32)
        .with_policy(Box::new(crate::policies_for_tests::ShortPass));
    // A batch takes as many requests as there are request slots.
    scheduler.most_requests = 32;
    let clients = Clients::default();
    let long = h.ask(tokens(1_000_000, 3_200), 4);
    let mut new = vec![root(long)];
    new.extend((1..=31).map(|i| root(h.ask(tokens(1_000 * i, 3), 5))));
    scheduler
        .schedule(&mut h, &clients, new, &[])
        .expect("the session goes on");
    assert_eq!(
        (
            scheduler.ones.iter().flatten().count(),
            scheduler.waiting.len()
        ),
        (25, 7)
    );
    let sat = (1..200).find(|_| {
        scheduler
            .schedule(&mut h, &clients, vec![], &[])
            .expect("the session goes on");
        scheduler.waiting.is_empty()
    });
    let reads = scheduler
        .ones
        .iter()
        .flatten()
        .any(|o| o.req.number == long && o.pos < o.prompt);
    println!("THE LAST GOT A REQUEST SLOT {sat:?} iterations later, and the long prompt was still read: {reads}");
    assert!(sat.is_some_and(|n| n <= 12) && reads, "{sat:?}, {reads}");
}

/// **No request is preempted when the batch in flight brings pages back.** Two chats fill the
/// store in the same step, and the older one ends at a stop token, which the scheduler cannot
/// foresee, at each place around that step.
#[test]
fn nobody_gives_way_for_one_who_ends() {
    let gave = |says: usize| {
        let mut h = Made {
            longest: 80,
            ..Made::new(20)
        };
        let mut scheduler = h.scheduler();
        let _stood = served_whole(
            &mut h,
            &mut scheduler,
            &[(0, tokens(1_000, 5), says), (0, tokens(2_000, 5), 60)],
        );
        scheduler.went.preemptions
    };
    // The first one's 36th token is the input of the step that needs its eleventh page, so from 37
    // tokens on a preemption is right.
    let all: Vec<_> = (30..42).map(|says| (says, gave(says))).collect();
    println!("GAVE WAY {all:?}");
    assert!(
        all.iter().all(|(says, n)| *n == u64::from(*says > 36)),
        "{all:?}"
    );
}

/// **No request is preempted for one whose client has no room**, since that one could not run with
/// the page. The first request's client stops reading at some place in its answer, in stores of
/// about the size that the two then hold. The other one decodes on until the store is full, and
/// then waits with what it has.
#[test]
fn nobody_gives_way_for_one_whose_client_does_not_read() {
    let mut full = 0;
    for (pages, stops) in (14..24).flat_map(|pages| (12..30).map(move |stops| (pages, stops))) {
        let mut h = Made {
            longest: 56,
            ..Made::new(pages)
        };
        let mut scheduler = h.scheduler();
        let clients = Clients::default();
        let two = [h.ask(tokens(1_000, 5), 50), h.ask(tokens(2_000, 7), 48)];
        let mut new = two.map(root).to_vec();
        while h.asked[&two[0]].heard.len() < stops && scheduler.went.preemptions == 0 {
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                .expect("the session goes on");
        }
        if scheduler.went.preemptions > 0 {
            continue;
        }
        h.full = Some(two[0]);
        for _ in 0..60 {
            scheduler
                .schedule(&mut h, &clients, vec![], &[])
                .expect("the session goes on");
        }
        assert_eq!(
            scheduler.went.preemptions, 0,
            "{pages} pages, and the client stops at token {stops}"
        );
        full += usize::from(h.asked[&two[1]].ended.is_none());
    }
    assert!(full > 20, "in {full} stores the other one stood for a page");
}
