//! The batch scheduler with any number of batches in flight (as many as one session may hold),
//! over the session that computes nothing ([`crate::fake::batch_session`]).
use crate::fake::{Asked, Did, Fake, AnswerSlot};
use crate::batch_scheduler_tests::{ask, knobs, nth, plans, whole, Run};
use crate::{Clients, BatchScheduler, Scheduler};
use coral_server_scheduling_policy::Knobs;
use coral_runtime_requests::{EndWire, PlanLimits, CallRefusalWire};

/// With this many batches in flight.
fn deep(depth: usize, pages: u32) -> Knobs {
    Knobs {
        depth,
        token_from_gpu: depth > 1,
        ..knobs(pages)
    }
}

/// A row of random numbers that `seed` determines (xorshift).
fn dice(seed: u64) -> impl FnMut(u64) -> u64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move |n| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    }
}

/// **With any number of batches in flight each request gets its tokens and its end**: with stop
/// tokens, faults, clients that leave or read nothing for a while, and pools without room for all.
/// No client gets a token past its last one, no request is ended for want of anything, and every
/// page comes back.
#[test]
fn any_number_of_batches_on_their_way_gives_the_same_tokens() {
    let mut most = [0; 9];
    for (depth, seed) in [1, 2, 3, 4, 8]
        .into_iter()
        .flat_map(|d| (0..300).map(move |s| (d, s)))
    {
        let mut any = dice(seed + 1);
        let asked: Vec<Asked> = (0..3 + any(8))
            .map(|_| {
                let outputs = 1 + any(20) as u32;
                let some = |n: u64, of: u64| (n == 0).then_some(of as u32);
                let (fault_at, stop_at) = (
                    some(any(5), any(outputs.into())),
                    some(any(3), any(outputs.into())),
                );
                let unread = if any(6) == 0 { 1 + any(3) as usize } else { 0 };
                Asked {
                    fault_at,
                    stop_at,
                    unread,
                    ..ask(1 + any(20) as u32, outputs)
                }
            })
            .collect();
        let run = Run::with(plans(), deep(depth, [11, 16, 40][any(3) as usize]), &[]);
        // As many request slots as a batch has requests, or a few more.
        let mut run = Run {
            t: run.t.with_request_slots(4 + any(5) as u16),
            ..run
        };
        let leaves = (any(4) == 0).then(|| any(asked.len() as u64) as usize);
        let mut heard: Vec<(Vec<u32>, Option<EndWire>)> = vec![Default::default(); asked.len()];
        let mut came = vec![];
        for iteration in 0..3_000 {
            if came.len() < asked.len() && any(3) == 0 {
                came.push(run.s.put(asked[came.len()]));
            }
            run.schedule();
            most[depth] = most[depth].max(run.t.out.len());
            for (i, told) in came.iter().enumerate() {
                let Some(Ok(q)) = *told.lock().expect("no panic held it") else {
                    continue;
                };
                if leaves == Some(i) && any(12) == 0 {
                    run.s.leave(q);
                }
                let (tokens, end) = run.s.read(q);
                heard[i].0.extend(tokens);
                heard[i].1 = heard[i].1.or(end);
            }
            if came.len() == asked.len() && run.s.idle() && run.s.lock().is_drained() {
                break;
            }
            assert!(
                iteration < 2_999,
                "depth {depth}, seed {seed}: it comes to no end: {asked:?} {heard:?}"
            );
        }
        let case = format!("depth {depth}, seed {seed}");
        for (i, (a, (tokens, end))) in asked.iter().zip(&heard).enumerate() {
            let stop = a.stop_at.map_or(a.outputs, |k| k + 1);
            let (n, how) = match a.fault_at {
                Some(k) if k < stop => (k, EndWire::Fault),
                _ => (stop, EndWire::Done),
            };
            assert!(
                tokens.iter().copied().eq(0..tokens.len() as u32),
                "{case}, request {i}: {tokens:?}"
            );
            let left =
                leaves == Some(i) && *end == Some(EndWire::Cancelled) && tokens.len() as u32 <= n;
            assert!(
                left || (tokens.len() as u32, *end) == (n, Some(how)),
                "{case}, {a:?}: {tokens:?} {end:?}"
            );
        }
        assert_eq!((run.unserved(), run.t.went().undelivered), (0, 0), "{case}");
        let whys = &run.s.lock().whys;
        assert!(
            whys.iter().all(|w| *w == CallRefusalWire::NotLive),
            "{case}: {whys:?}"
        );
    }
    assert_eq!(
        [1, 2, 3, 4, 8].map(|d| most[d]),
        [1, 2, 3, 4, 8],
        "so many are on their way at once"
    );
}

/// **In a steady run each iteration takes in one batch and sends one**, so as many as may be are
/// in flight all the time, and the devices have the next ones whatever this thread does. Only when
/// the batch that ends a prompt is over is its token told first, and the next batch goes an
/// iteration later.
#[test]
fn a_steady_run_keeps_all_its_batches_on_their_way() {
    for depth in [2, 4, 8] {
        let mut run = Run::with(plans(), deep(depth, 60), &[ask(4, 40), ask(4, 40)]);
        for iteration in 1..=30 {
            run.schedule();
            assert_eq!(
                run.t.out.len(),
                iteration.min(depth) - usize::from(iteration == depth + 1),
                "depth {depth}, iteration {iteration}"
            );
        }
        run.finish();
        assert_eq!([0, 1].map(|i| run.s.read(nth(i))), [40, 40].map(whole));
        // The first token comes with the prompt, and no step runs after the last one.
        let batches = run.s.lock().batches();
        assert_eq!((batches, run.refusals()), (40, 0), "depth {depth}");
    }
}

/// **A first token goes to its client before the next launch**, and every later one behind it. The
/// batch behind the prompt's is under way when that token comes, so the devices have work.
#[test]
fn a_first_token_is_told_before_the_next_batch_goes() {
    for depth in [2, 4] {
        let mut run = Run::with(plans(), deep(depth, 60), &[ask(4, 12)]);
        let mut heard = vec![];
        for _ in 0..depth + 4 {
            run.schedule();
            let sent = usize::try_from(run.s.lock().batches()).expect("few batches");
            heard.push((sent, run.s.read(nth(0)).0.len()));
        }
        // The first `depth` iterations send. The next one brings the first token and sends nothing.
        assert_eq!(heard[depth - 1], (depth, 0), "depth {depth}: {heard:?}");
        assert_eq!(heard[depth], (depth, 1), "depth {depth}: {heard:?}");
        assert_eq!(heard[depth + 1], (depth + 1, 0), "depth {depth}: {heard:?}");
        // From then on each iteration sends one and tells one.
        assert_eq!(heard[depth + 2], (depth + 2, 1), "depth {depth}: {heard:?}");
        assert_eq!(heard[depth + 3], (depth + 3, 1), "depth {depth}: {heard:?}");
        run.finish();
    }
}

/// More than one batch in flight needs plans that the GPU feeds.
#[test]
fn a_depth_without_a_feed_is_refused() {
    let new = |depth, feeds| {
        BatchScheduler::<Fake>::new(
            plans(),
            Knobs {
                depth,
                token_from_gpu: feeds,
                ..knobs(40)
            },
            4,
        )
        .map(drop)
    };
    assert!(new(2, false).is_err_and(|e| e.contains("needs plans that the GPU feeds")));
    assert!(
        new(1, true).is_err()
            && new(0, false).is_err()
            && new(1, false).is_ok()
            && new(8, true).is_ok()
    );
}

/// What a full server did with a given number of batches in flight.
#[derive(Debug)]
struct Full {
    /// The mean number of batches in flight after an iteration.
    out: f64,
    /// The percentage of places for a request, over all batches, that were empty.
    empty: f64,
    /// The percentage of steps that ran for nothing, since their request was over.
    dropped: f64,
    /// The most iterations that a client waited for its first token, once 400 iterations have
    /// passed.
    first: usize,
}

/// `clients` ask at `request_slots` request slots, with up to 32 requests in a batch, each once
/// more as soon as it has its answer, until `total` answers are out. Answers have 20 to 180 tokens.
/// `stops`: they end by a stop token, which nobody knows before it is read.
fn full(depth: usize, (clients, request_slots): (usize, u16), total: usize, stops: bool) -> Full {
    let of = |requests, steps| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let k = Knobs {
        chunk: 64,
        places: 256,
        ..deep(depth, 4_096)
    };
    let s = Fake::new(k.pages);
    let t = BatchScheduler::new(vec![of(1, 1), of(8, 8), of(32, 32), of(32, 128)], k, 32)
        .expect("the plans take input");
    let t = t.with_request_slots(request_slots);
    let mut run = Run {
        s,
        t,
        clients: Clients::default(),
        served: vec![],
    };
    let mut any = dice(7);
    let mut asks = |run: &Run| {
        let outputs = 20 + any(161) as u32;
        let a = if stops {
            Asked {
                stop_at: Some(outputs - 1),
                ..ask(8, 200)
            }
        } else {
            ask(8, outputs)
        };
        (run.s.put(a), outputs, 0, false)
    };
    let mut there: Vec<(AnswerSlot, u32, usize, bool)> = (0..clients).map(|_| asks(&run)).collect();
    let (mut answers, mut out, mut iterations, mut first, mut tokens) = (0, 0, 0, 0, 0);
    while answers < total {
        run.schedule();
        (iterations, out) = (iterations + 1, out + run.t.out.len());
        for c in &mut there {
            c.2 += 1;
            let Some(Ok(q)) = *c.0.lock().expect("no panic held it") else {
                continue;
            };
            let (had, end) = run.s.read(q);
            tokens += had.len();
            if !had.is_empty() && !c.3 {
                (c.3, first) = (
                    true,
                    if iterations > 400 {
                        first.max(c.2)
                    } else {
                        first
                    },
                );
            }
            if end.is_some() {
                assert_eq!(end, Some(EndWire::Done));
                (*c, answers) = (asks(&run), answers + 1);
            }
        }
        assert!(iterations < 200_000, "depth {depth}: it stands");
    }
    let sent_by_batch: Vec<usize> = run
        .s
        .lock()
        .did
        .iter()
        .filter_map(|d| if let Did::Sent(n) = d { Some(*n) } else { None })
        .collect();
    let sent: usize = sent_by_batch.iter().sum();
    let part = |n: usize, of: usize| 100.0 * n as f64 / of as f64;
    assert_eq!((run.unserved(), run.refusals()), (0, 0), "depth {depth}");
    Full {
        out: out as f64 / iterations as f64,
        empty: part(32 * sent_by_batch.len() - sent, 32 * sent_by_batch.len()),
        dropped: part(sent.saturating_sub(tokens), sent),
        first,
    }
}

/// **A full server with one request always waiting has as many batches in flight as one with a free
/// request slot**: 31, 32 and 33 clients at 32 request slots, who ask again at once. The line that
/// this prints shows what more batches cost: steps that ran for nothing after a stop token, and
/// request slots that stay empty until the last step of their request is back.
#[test]
fn a_full_server_keeps_all_its_batches_on_their_way() {
    for (depth, clients, stops) in [1, 2, 4, 8]
        .into_iter()
        .flat_map(|d| [31, 32, 33].map(|c| (d, c)))
        .flat_map(|(d, c)| [(d, c, false), (d, c, true)])
    {
        let x = full(depth, (clients, 32), 600, stops);
        println!(
            "depth {depth}, {clients} clients, stop tokens {stops}: {:.2} on their way, {:.1} % of the places empty, {:.1} % of the steps for nothing, first token after {} iterations at most",
            x.out, x.empty, x.dropped, x.first
        );
        // With one batch in flight, each newcomer joins the next one at the price of an iteration
        // with none in flight. With more, at most one place in flight stays open while a newcomer
        // gets its slot.
        assert!(
            x.out > depth as f64 - 0.5,
            "depth {depth}, {clients} clients, stop tokens {stops}: {x:?}"
        );
    }
}

/// **With a few more request slots than places in a batch, no place stays empty for a request that
/// waits for its last token**: 48 clients, whose answers end by their length. With only as many
/// request slots as places, one place in twenty does at eight batches in flight.
#[test]
fn spare_request_slots_fill_the_places_of_those_whose_last_step_is_in_flight() {
    for depth in [2, 4, 8] {
        let [none, some] =
            [32, 40].map(|request_slots| full(depth, (48, request_slots), 600, false));
        println!("depth {depth}, 48 clients: {none:?} with 32 request slots, {some:?} with 40");
        assert!(
            some.empty < 0.5 && some.dropped < 0.5,
            "depth {depth}: {some:?}"
        );
        assert!(
            none.empty > some.empty + 0.5 * (depth - 1) as f64,
            "depth {depth}: {none:?}, {some:?}"
        );
    }
}

/// The reasons that are counted under `name`, each with its number.
fn reasons(run: &Run, name: &str) -> Vec<(String, u64)> {
    let counts = Scheduler::<Fake>::counts(&run.t).expect("it counts");
    let all = counts.list().into_iter().filter(|c| c.name == name);
    all.filter_map(|c| Some((c.why?.to_string(), c.value)))
        .collect()
}

/// **A session that takes one batch at a time, under a scheduler that may send more**: a batch that
/// has to wait goes once the one before it is over. Every request gets the tokens and the end that
/// it gets without that, none is ended, and each batch that waited was asked for once and counted
/// as put off, not as refused.
#[test]
fn a_batch_that_has_to_wait_goes_later_and_ends_no_request() {
    let asked = [ask(20, 6), ask(3, 9), ask(7, 1), ask(12, 4), ask(5, 5)];
    for depth in [2, 4] {
        let heard = [false, true].map(|one_at_a_time| {
            let mut run = Run::with(plans(), deep(depth, 60), &asked);
            run.s.lock().one_at_a_time = one_at_a_time;
            run.finish();
            assert_eq!(
                (run.unserved(), run.t.went().undelivered),
                (0, 0),
                "depth {depth}: a request was ended, or a token was lost"
            );
            let waited = run.s.lock().told_to_wait;
            let sent = run.batches();
            assert_eq!(waited > 0, one_at_a_time, "depth {depth}");
            assert!(
                u64::from(waited) <= sent,
                "depth {depth}: {waited} batches were told to wait, and {sent} went: nobody tries in a loop"
            );
            let put_off = reasons(&run, "records_put_off");
            let waits = put_off.iter().find(|(why, _)| why == "OneIsOnItsWay");
            assert_eq!(waits.map_or(0, |(_, n)| *n), u64::from(waited), "depth {depth}");
            assert_eq!(reasons(&run, "records_refused"), vec![], "depth {depth}");
            [0, 1, 2, 3, 4].map(|i| run.s.read(nth(i)))
        });
        assert_eq!(heard[0], heard[1], "depth {depth}");
        assert_eq!(heard[0], [6, 9, 1, 4, 5].map(whole), "depth {depth}");
    }
}

/// **What no wait lifts is told as it is, behind a wait too**: the request whose step does not fit
/// its plan is ended, and the others go on.
#[test]
fn behind_a_wait_a_refusal_for_good_ends_its_request_alone() {
    let mut run = Run::with(plans(), deep(2, 60), &[ask(20, 6), ask(9, 6), ask(4, 8)]);
    {
        let mut w = run.s.lock();
        w.one_at_a_time = true;
        w.unmet = Some((nth(1), 0));
    }
    run.finish();
    assert!(run.s.lock().told_to_wait > 0);
    assert_eq!(run.unserved(), 1);
    let heard = [0, 1, 2].map(|i| run.s.read(nth(i)));
    assert_eq!((heard[0].clone(), heard[2].clone()), (whole(6), whole(8)));
    assert_eq!(heard[1].0, Vec::<u32>::new());
    assert!(
        !matches!(heard[1].1, None | Some(EndWire::Done)),
        "{:?}",
        heard[1]
    );
}

/// **A session that tells a wait with nothing in flight, against its contract, keeps nobody waiting
/// for ever**: the requests end one after another, each named as one that was not served.
#[test]
fn a_wait_for_nothing_comes_to_an_end() {
    let mut run = Run::with(plans(), deep(2, 60), &[ask(20, 6), ask(9, 6)]);
    run.s.lock().always_busy = true;
    run.finish();
    assert_eq!((run.unserved(), run.batches()), (2, 0));
    for i in [0, 1] {
        let (tokens, end) = run.s.read(nth(i));
        assert!(
            tokens.is_empty() && !matches!(end, None | Some(EndWire::Done)),
            "{tokens:?} {end:?}"
        );
    }
}

/// **A session that can send no batch any more is not waited for**: it has nothing in flight and
/// refuses for good, by a reason that the scheduler does not take for a full client's list. Each
/// request ends as one that was not served, also those whose next step gives a token.
#[test]
fn a_session_that_can_send_nothing_more_keeps_no_request_waiting() {
    let mut run = Run::with(plans(), deep(2, 60), &[ask(1, 6), ask(9, 6)]);
    run.s.lock().out_of_numbers = true;
    run.finish();
    assert_eq!((run.unserved(), run.batches()), (2, 0));
}
