//! The rules for a loop that keeps its requests by slot, compared with [`pick`] and [`mixed`],
//! which take a queue, and tested for what they promise themselves.
use super::{Dealing, LongPrompts};
use super::{
    fits_whole_pool, preemption_victim, grant, pack_batch, pack_batch_mixed, spare, MixRoom,
    RequestAsk, RequestPageUse, SharedPages,
};
use crate::mix_tests::MEASURED;
use crate::{fits, mixed, pick, plans, Asks, Knobs, Mix, Req};
use coral_runtime_requests::PlanLimits;

/// Pseudo-random numbers, the same for each seed.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % u64::from(n.max(1))) as u32
    }
}

const K: Knobs = Knobs {
    chunk: 2048,
    page: 16,
    grain: 16,
    steps_per_batch: 1,
    pages_at_once: 8,
    token_from_host: true,
    token_from_gpu: false,
    depth: 1,
    places: 131_072,
    pages: 1 << 20,
    window: None,
};

const fn plan(requests: u64, steps: u64, picks: bool, prompts: bool) -> Option<PlanLimits> {
    Some(PlanLimits {
        max_requests: requests,
        max_steps: steps,
        takes_silent_steps: picks,
        max_proposed_tokens: 0,
        takes_prompts: prompts,
        takes_answers: true,
    })
}

/// The plans of Llama on an H100, and those of a server whose plans for decode steps alone take no
/// prompt tokens.
fn served() -> [Vec<Option<PlanLimits>>; 2] {
    let of = |wide: &[u64], prompts: bool| -> Vec<Option<PlanLimits>> {
        let ones = [1, 2, 4, 8, 32].map(|n| plan(n, n, false, prompts));
        ones.into_iter()
            .chain(wide.iter().map(|s| plan(32, *s, true, true)))
            .collect()
    };
    [of(&[512], true), of(&[512, 1024, 2048], false)]
}

/// **A page that several requests read is counted once, for the youngest of them.** Over random
/// lists of pages, compared with a count that looks at each page by itself.
#[test]
fn a_shared_page_is_the_youngest_readers() {
    let (mut r, mut pages, mut shared) = (Rng(11), SharedPages::new(40), 0);
    for _ in 0..5_000 {
        // The youngest first, each with random pages.
        let lists: Vec<Vec<u32>> = (0..r.below(9))
            .map(|_| (0..40).filter(|_| r.below(4) == 0).collect())
            .collect();
        let first = |p: u32| lists.iter().position(|l| l.contains(&p));
        let mut own = vec![0; lists.len()];
        let read = pages.count(lists.iter().map(Vec::as_slice), |i, n| own[i] = n);
        assert_eq!(
            read as usize,
            (0..40).filter(|p| first(*p).is_some()).count(),
            "{lists:?}"
        );
        for (i, n) in own.iter().enumerate() {
            assert_eq!(
                *n as usize,
                (0..40).filter(|p| first(*p) == Some(i)).count(),
                "{lists:?}"
            );
        }
        shared += u32::from(lists.iter().map(Vec::len).sum::<usize>() > read as usize);
    }
    assert!(shared > 1_000, "{shared} states with a shared page");
}

/// **Every request ends, in pools that hold the longest request and little more**, though nobody
/// knows when an answer ends. Requests arrive, get a slot while there is room and some to spare,
/// and take free pages in arrival order. When a request may have no page, the one that arrived last
/// gives all of its pages back and goes to the front of the line. Control: if no request is
/// preempted, many pools get stuck. How many do if the oldest is preempted instead is only printed.
#[test]
fn everybody_comes_to_an_end() {
    /// Which request is preempted.
    #[derive(Clone, Copy, PartialEq)]
    enum Way {
        Last,
        First,
        Nobody,
    }
    // How many preemptions it took until all requests ended. `None`: some had not ended after 4,000
    // turns.
    let run = |seed: u64, way: Way| -> Option<u32> {
        let mut r = Rng(seed);
        let whole = 12 + r.below(30);
        let (each, mut ways) = (spare(16, whole, 8), 0);
        // Each request's number, the pages at which it ends, which no rule is told, and what it
        // holds.
        let mut line: Vec<(u32, u32, RequestPageUse)> = (0..24)
            .map(|i| {
                let ends = 1 + r.below(whole);
                (
                    i,
                    ends,
                    RequestPageUse {
                        input: 1 + r.below(ends),
                        ..RequestPageUse::default()
                    },
                )
            })
            .collect();
        assert!(
            line.iter().all(|x| fits_whole_pool(x.1, whole)) && !fits_whole_pool(whole + 1, whole)
        );
        line.reverse();
        let mut active_requests: Vec<(u32, u32, RequestPageUse)> = Vec::new();
        for _ in 0..4_000 {
            let free = whole - active_requests.iter().map(|x| x.2.pages).sum::<u32>();
            let mut to = vec![0; active_requests.len()];
            let held = active_requests.iter().map(|x| x.2);
            let g = grant(free, held, |_| Some((1, 1 + r.below(3))), |i, n| to[i] = n);
            active_requests
                .iter_mut()
                .zip(&to)
                .for_each(|((_, ends, h), n)| {
                    let n = (*n).min(*ends - h.pages);
                    (h.pages, h.own) = (h.pages + n, h.own + n);
                });
            assert!(
                active_requests.iter().map(|x| x.2.pages).sum::<u32>() <= whole,
                "more pages than there are"
            );
            active_requests.retain(|x| x.2.pages < x.1);
            let who = match way {
                Way::Last => g
                    .denied
                    .and_then(|first| preemption_victim(first, active_requests.len(), |_| true)),
                Way::First => (active_requests.len() > 1).then_some(0),
                Way::Nobody => None,
            };
            if let Some(i) = who.filter(|_| g.denied.is_some() && !to.iter().any(|n| *n > 0)) {
                let (n, ends, h) = active_requests.remove(i);
                // It comes back with all that it had as its input, and one page more.
                line.push((
                    n,
                    ends,
                    RequestPageUse {
                        input: h.input.max(h.pages + 1).min(ends),
                        ..RequestPageUse::default()
                    },
                ));
                ways += 1;
            }
            let more = if active_requests.is_empty() {
                0
            } else {
                (active_requests.len() as i64 + 1) * i64::from(each)
            };
            let promised = |x: &(u32, u32, RequestPageUse)| i64::from(x.2.pages.max(x.2.input));
            let room = i64::from(whole) - active_requests.iter().map(promised).sum::<i64>();
            if g.denied.is_none()
                && active_requests.len() < 8
                && line
                    .last()
                    .is_some_and(|x| i64::from(x.2.input) + more <= room)
            {
                active_requests.extend(line.pop());
                active_requests.sort_by_key(|x| x.0);
            }
            if active_requests.is_empty() && line.is_empty() {
                return Some(ways);
            }
        }
        None
    };
    let last: Vec<_> = (1..400).map(|seed| run(seed, Way::Last)).collect();
    assert!(last.iter().all(Option::is_some), "somebody never ends");
    assert!(
        last.iter().flatten().sum::<u32>() > 100,
        "nobody gives way: the pools are not small"
    );
    let stands = |way| (1..400).filter(|seed| run(*seed, way).is_none()).count();
    assert!(
        stands(Way::Nobody) > 100,
        "the test sees no pool that stands still"
    );
    println!(
        "STOOD STILL first {} nobody {}",
        stands(Way::First),
        stands(Way::Nobody)
    );
}

/// **[`spare`] keeps 256 tokens free for each request slot, and less in a small pool**: all slots
/// together keep no more than a quarter of it.
#[test]
fn what_is_spare_is_a_part_of_a_small_pool() {
    let served = [(16, 37_728, 32), (64, 27_648, 32), (128, 35_840, 32)]
        .map(|(page, whole, request_slots)| spare(page, whole, request_slots));
    assert_eq!(served, [16, 4, 2]);
    assert_eq!(
        [spare(4, 48, 4), spare(4, 15, 4), spare(4, 48, 0)],
        [3, 0, 12]
    );
}

/// **The last request behind the one that lacks a page is preempted**, never the first of all. One
/// that cannot be preempted is passed over.
#[test]
fn who_came_last_gives_way() {
    let all = |_: usize| true;
    assert_eq!(
        [
            preemption_victim(0, 4, all),
            preemption_victim(2, 4, all),
            preemption_victim(0, 4, |i| i < 2)
        ],
        [Some(3), Some(3), Some(1)]
    );
    assert_eq!(
        [
            preemption_victim(3, 4, all),
            preemption_victim(0, 1, all),
            preemption_victim(1, 4, |i| i < 2)
        ],
        [None; 3]
    );
}

fn request(q: &Req) -> RequestAsk<'static> {
    RequestAsk {
        runs: true,
        at: q.pos(),
        len: q.len,
        stop: 0,
        groups: &[],
        draft_tokens: 0,
    }
}

/// **Some plan holds what the batch takes**, also with plans so small that not all requests can
/// run beside a prompt. Some requests are paused then, but never all: the oldest runs whenever a
/// plan holds it alone. No request takes more than it has.
#[test]
fn small_plans_never_hold_less_than_the_batch() {
    let (mut r, mut tight) = (Rng(5), 0);
    let k = Knobs {
        grain: 16,
        chunk: 64,
        ..K
    };
    for _ in 0..40_000 {
        let some = [
            (32, 32, false, false),
            (32, 16, true, true),
            (8, 16, true, true),
            (4, 4, false, false),
            (32, 40, true, true),
            (1, 1, false, false),
            (2, 64, true, true),
        ];
        let plans: Vec<_> = some
            .iter()
            .filter(|_| r.below(2) == 0)
            .map(|p| plan(p.0, p.1, p.2, p.3))
            .collect();
        let n = 1 + r.below(32) as usize;
        let requests: Vec<_> = (0..n)
            .map(|_| {
                let len = 1 + r.below(60);
                let at = if r.below(4) == 0 {
                    16 * r.below(len.div_ceil(16))
                } else {
                    len
                };
                RequestAsk {
                    runs: r.below(8) > 0,
                    at,
                    len,
                    stop: 0,
                    groups: &[],
                    draft_tokens: 0,
                }
            })
            .collect();
        let mut takes = vec![];
        let got = pack_batch(n, |i| requests[i], &plans, k, u32::MAX, &mut takes);
        let any = takes.iter().any(|t| *t > 0);
        assert_eq!(got.is_some(), any, "{plans:?} {requests:?} {takes:?}");
        let mut x = Asks::default();
        for (q, t) in requests.iter().zip(&takes).filter(|(_, t)| **t > 0) {
            assert!(
                q.runs
                    && if q.at < q.len {
                        q.at + t <= q.len
                    } else {
                        *t == 1
                    },
                "{q:?} {t}"
            );
            (x.requests, x.steps) = (x.requests + 1, x.steps + t);
            x.prompts |= q.at < q.len;
            x.answers |= q.at >= q.len;
            x.silent |= q.at + t < q.len || q.at < q.len && *t > 1;
        }
        assert!(
            got.is_none_or(|p| fits(&plans[p as usize].expect("a plan"), x)),
            "{plans:?} {requests:?} {takes:?}"
        );
        // The oldest request that may run does so if any plan holds its next piece alone.
        if let Some((i, q)) = requests.iter().enumerate().find(|(_, q)| q.runs) {
            let (piece, prompt) = (
                if q.at < q.len {
                    (q.len - q.at).min(16)
                } else {
                    1
                },
                q.at < q.len,
            );
            let alone = Asks {
                requests: 1,
                steps: piece,
                draft_tokens: 0,
                prompts: prompt,
                silent: prompt && (piece > 1 || q.at + 1 < q.len),
                answers: !prompt,
            };
            let holds = plans.iter().flatten().any(|p| fits(p, alone));
            assert!(!holds || takes[i] > 0, "{plans:?} {requests:?} {takes:?}");
        }
        tight += u32::from(any && takes.iter().zip(&requests).any(|(t, q)| *t == 0 && q.runs));
    }
    assert!(
        tight > 5_000,
        "{tight} batches in which somebody found no room"
    );
}

/// **Of two plans with equally many rows a step goes by the one for few requests as long as it has
/// no more**, and by the other from one request more on. With a plan for few that is said to take
/// many (planted) it would get more than it holds, which is why a start refuses such a word.
#[test]
fn a_step_of_few_requests_goes_by_the_plan_for_few() {
    let sizes = |few: u64| {
        let of = [
            (32, 32),
            (64, 64),
            (128, 128),
            (256, 256),
            (256, 512),
            (256, 1_024),
            (256, 2_048),
            (few, 512),
            (few, 1_024),
            (few, 2_048),
        ];
        of.map(|(requests, steps)| plan(requests, steps, requests != steps, true))
    };
    // Said to take as many as the others it would lose the tie to them, so one fewer is planted.
    let (right, planted) = (sizes(32), sizes(255));
    let mut wrong = 0;
    for writing in 0..=255 {
        for unread in [16, 496, 1_008, 1_900, 5_000] {
            let one = |at, len| RequestAsk {
                runs: true,
                at,
                len,
                stop: 0,
                groups: &[],
                draft_tokens: 0,
            };
            let ask = |i: usize| {
                if i < writing {
                    one(9, 9)
                } else {
                    one(0, unread)
                }
            };
            let mut takes = vec![];
            let mut by = |plans: &[Option<PlanLimits>]| {
                let q = pack_batch(writing + 1, ask, plans, K, u32::MAX, &mut takes);
                let steps: u32 = takes.iter().sum();
                (
                    q.expect("a plan") as usize,
                    takes.iter().filter(|t| **t > 0).count(),
                    steps,
                )
            };
            let (q, requests, steps) = by(&right);
            let size = right[q].expect("a plan");
            assert_eq!(requests, writing + 1);
            assert!(size.max_requests >= requests as u64 && size.max_steps >= u64::from(steps));
            if size.max_steps > 256 {
                let few = if requests <= 32 { 32 } else { 256 };
                assert_eq!(size.max_requests, few, "{requests} requests, {steps} rows");
            }
            let (q, requests, _) = by(&planted);
            wrong += usize::from(q > 6 && requests > 32);
        }
    }
    assert!(wrong > 0, "the planted word misleads nobody");
}

/// **Where no prompt stands before a running request, [`pack_batch`] gives the batch that [`pick`]
/// gives**: the same steps for each request, and the same plan.
#[test]
fn share_packs_as_pick_does() {
    let (mut r, mut full) = (Rng(3), 0);
    for plans in served() {
        for _ in 0..6_000 {
            let n = 1 + r.below(32);
            let running = r.below(n + 1);
            let q: Vec<Req> = (0..n)
                .map(|i| {
                    let len = 1 + r.below(3_000);
                    let taken = if i < running {
                        len
                    } else {
                        (r.below(150) * K.grain).min(len - 1)
                    };
                    Req {
                        started: true,
                        more: u32::from(i < running),
                        ..Req::new(i.into(), len, taken).at(i)
                    }
                })
                .collect();
            let mut takes = Vec::new();
            let plan = pack_batch(q.len(), |i| request(&q[i]), &plans, K, u32::MAX, &mut takes);
            let old = pick(&q, &plans, K).expect("somebody runs");
            let mut then = vec![0; q.len()];
            old.parts.iter().for_each(|p| then[p.id as usize] = p.steps);
            assert_eq!((plan, &takes), (Some(old.plan), &then), "{q:?}");
            full += u32::from(takes.iter().sum::<u32>() > 500);
        }
    }
    assert!(full > 1_000, "{full} batches of 500 tokens and more");
}

/// What [`pack_batch`] promises, over random requests in any order, some of them paused and some
/// with a stop where a state is kept: each running request gets its step, the oldest prompt goes
/// on, no request runs past its end or its stop, no room is left that a prompt could use, and no
/// smaller plan would do.
#[test]
fn a_batch_gives_a_step_to_each_and_is_filled() {
    let (mut r, mut cut, mut stopped) = (Rng(11), 0, 0);
    for plans_ in served() {
        let most = plans_
            .iter()
            .flatten()
            .map(|p| p.max_steps as u32)
            .max()
            .expect("a plan");
        for _ in 0..8_000 {
            let requests: Vec<RequestAsk> = (0..1 + r.below(32))
                .map(|_| {
                    let len = 1 + r.below(3_000);
                    let at = if r.below(2) == 0 {
                        len + r.below(50)
                    } else {
                        (r.below(150) * K.grain).min(len - 1)
                    };
                    let stop = if r.below(4) == 0 {
                        len - len % K.grain
                    } else {
                        0
                    };
                    RequestAsk {
                        runs: r.below(5) > 0,
                        at,
                        len,
                        stop,
                        groups: &[],
                        draft_tokens: 0,
                    }
                })
                .collect();
            let input = if r.below(4) == 0 {
                16 + r.below(300)
            } else {
                u32::MAX
            };
            let mut takes = vec![9; 3];
            let plan = pack_batch(
                requests.len(),
                |i| requests[i],
                &plans_,
                K,
                input,
                &mut takes,
            );
            assert_eq!(takes.len(), requests.len());
            let all = || requests.iter().zip(&takes);
            assert_eq!(
                plan.is_some(),
                requests.iter().any(|x| x.runs),
                "{requests:?}"
            );
            assert!(
                all().all(|(x, t)| x.runs || *t == 0),
                "one that sits out has a step"
            );
            assert!(
                all().all(|(x, t)| !x.runs || x.at < x.len || *t == 1),
                "a running request has no step: {requests:?} {takes:?}"
            );
            let end = |x: &RequestAsk| if x.stop > x.at { x.stop } else { x.len };
            assert!(
                all().all(|(x, t)| x.at >= x.len || x.at + t <= end(x)),
                "past its end or its stop"
            );
            let mut prompts = all().filter(|(x, _)| x.runs && x.at < x.len);
            assert!(
                prompts.clone().next().is_none_or(|(_, t)| *t > 0),
                "the oldest prompt stands: {requests:?} {takes:?}"
            );
            let (steps, tokens) = (
                takes.iter().sum::<u32>(),
                prompts.clone().map(|(_, t)| *t).sum::<u32>(),
            );
            assert!(steps <= most && tokens <= input);
            if let Some((x, t)) = prompts.find(|(x, t)| x.at + **t < end(x)) {
                let at = x.at + t;
                let next = (at - at % K.grain + K.grain).min(end(x)) - at;
                assert!(
                    steps + next > most || tokens + next > input,
                    "{next} tokens more could go: {requests:?} {takes:?}"
                );
                cut += 1;
            }
            stopped += all()
                .filter(|(x, t)| x.stop > x.at && x.at + **t == x.stop && x.stop < x.len)
                .count();
            let Some(plan) = plan else { continue };
            let x = Asks {
                requests: takes.iter().filter(|t| **t > 0).count() as u32,
                steps,
                draft_tokens: 0,
                silent: all().any(|(x, t)| *t > 0 && x.at < x.len && (*t > 1 || x.at + 1 < x.len)),
                prompts: tokens > 0,
                answers: all().any(|(x, t)| *t > 0 && x.at >= x.len),
            };
            let least = plans(&plans_)
                .filter(|(_, b)| fits(b, x))
                .min_by_key(|(_, b)| (b.max_steps, b.max_requests));
            assert_eq!(least.map(|(i, _)| i), Some(plan), "{x:?}");
        }
    }
    assert!(
        cut > 1_000 && stopped > 100,
        "{cut} prompts were cut, {stopped} went to a stop"
    );
}

/// A long prompt leaves a step for each running request behind it, so it holds back none of their
/// tokens. In [`pick`] it would.
#[test]
fn a_prompt_leaves_a_step_for_those_behind_it() {
    let [plans, _] = served();
    let requests = [
        RequestAsk {
            runs: true,
            at: 0,
            len: 5_000,
            stop: 0,
            groups: &[],
            draft_tokens: 0,
        },
        RequestAsk {
            runs: true,
            at: 9,
            len: 9,
            stop: 0,
            groups: &[],
            draft_tokens: 0,
        },
    ];
    let mut takes = Vec::new();
    assert_eq!(
        pack_batch(2, |i| requests[i], &plans, K, u32::MAX, &mut takes),
        Some(5)
    );
    assert_eq!(takes, [496, 1]);
}

/// Seven decoding requests take the plan for eight without draft tokens, though the one with draft
/// tokens has as many steps and holds fewer requests. That one is taken only if no other holds the
/// batch, or by its size alone if a prompt goes in.
#[test]
fn tokens_alone_take_a_plan_without_draft_tokens() {
    let of = |requests, steps, proposed_tokens| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: requests != steps,
            max_proposed_tokens: proposed_tokens,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let runs = |at, len| RequestAsk {
        runs: true,
        at,
        len,
        ..RequestAsk::default()
    };
    let both = [of(7, 8, 5), of(8, 8, 0), of(32, 48, 5)];
    let mut dealt = vec![];
    let mut plan = |n: usize, prompts: usize, plans: &[Option<PlanLimits>]| {
        pack_batch(
            n,
            |i| if i < prompts { runs(0, 1) } else { runs(9, 9) },
            plans,
            K,
            u32::MAX,
            &mut dealt,
        )
    };
    assert_eq!(plan(7, 0, &both), Some(1));
    assert_eq!(plan(8, 0, &both), Some(1));
    assert_eq!(plan(9, 0, &both), Some(2));
    assert_eq!(plan(7, 0, &both[..1]), Some(0));
    assert_eq!(plan(7, 1, &both), Some(0));
}

/// **No prompt token goes to a plan that takes none**, on a server whose plans for decode steps
/// alone need a state that a request's first tokens do not have yet (Qwen3.6). Tried with a prompt
/// of one token, and with the one token that is left after the prefix cache had all before it,
/// alone and beside others, with the mix and without. Decode steps alone do take the small plans,
/// so a wrong choice is possible here.
#[test]
fn the_last_token_of_a_prompt_goes_where_prompts_go() {
    let [_, plans] = served();
    let ends = [
        (0, 1),
        (K.page, K.page + 1),
        (K.page - 1, K.page),
        (5 * K.page, 5 * K.page + 1),
    ];
    let mut room = MixRoom::default();
    for others in [0, 1, 3, 31] {
        let runs = RequestAsk {
            runs: true,
            at: 9,
            len: 9,
            stop: 0,
            groups: &[],
            draft_tokens: 0,
        };
        for (at, len) in ends {
            for place in [0, others] {
                let request = |i: usize| {
                    if i == place {
                        RequestAsk {
                            runs: true,
                            at,
                            len,
                            stop: 0,
                            groups: &[],
                            draft_tokens: 0,
                        }
                    } else {
                        runs
                    }
                };
                let (n, mut takes, mut cut) = (others + 1, vec![], vec![]);
                let plan = pack_batch(n, request, &plans, K, u32::MAX, &mut takes).expect("a plan");
                let mixed =
                    pack_batch_mixed(n, request, (&plans, K, MEASURED), &mut cut, &mut room)
                        .expect("a plan");
                assert_eq!((&takes, &cut), (&vec![1; n], &vec![1; n]));
                for p in [plan, mixed] {
                    assert!(
                        plans[p as usize].is_some_and(|p| p.takes_prompts),
                        "{at} of {len} beside {others}: plan {p}"
                    );
                }
            }
        }
        let tokens =
            pack_batch(others.max(1), |_| runs, &plans, K, u32::MAX, &mut vec![]).expect("a plan");
        assert!(
            plans[tokens as usize].is_some_and(|p| !p.takes_prompts),
            "{others} tokens alone: plan {tokens}"
        );
    }
}

/// The served plans of one MI210, where the mix is on.
fn mixing() -> Vec<Option<PlanLimits>> {
    let ones = [1, 2, 4, 8, 12, 16, 24, 32].map(|n| plan(n, n, false, true));
    let more = [64, 128, 256, 384, 512, 768, 1024, 1536, 2048].map(|s| plan(32, s, true, true));
    ones.into_iter().chain(more).collect()
}

/// **[`pack_batch_mixed`] gives the batch that [`mixed`] gives**, over random requests and random
/// rules: the same steps for each request and the same plan. Many of the batches are cut, by the
/// cap and by a smaller class.
#[test]
fn a_mix_is_todays_rule() {
    let (mut r, mut cut, mut capped, plans) = (Rng(23), 0, 0, mixing());
    let mut room = MixRoom::default();
    for at in 0..20_000 {
        let n = 1 + r.below(32);
        let running = r.below(n + 1);
        let q: Vec<Req> = (0..n)
            .map(|i| {
                let len = 1 + r.below(if i % 2 == 0 { 1_800 } else { 300 });
                let taken = if i < running {
                    len
                } else {
                    (r.below(20) * K.grain).min(len - 1)
                };
                Req {
                    started: true,
                    more: u32::from(i < running),
                    ..Req::new(i.into(), len, taken).at(i)
                }
            })
            .collect();
        let m = match at % 3 {
            0 => MEASURED,
            1 => Mix {
                most: 256 << r.below(3),
                from: r.below(33),
                saves: r.below(200),
                least: 64 << r.below(4),
            },
            _ => Mix {
                from: u32::MAX,
                saves: 1 + r.below(64),
                least: 64,
                ..MEASURED
            },
        };
        let mut takes = vec![];
        let ask = |i: usize| request(&q[i]);
        let plan = pack_batch_mixed(q.len(), ask, (&plans, K, m), &mut takes, &mut room);
        let old = mixed(&q, &plans, K, m).expect("somebody runs");
        let mut then = vec![0; q.len()];
        old.parts.iter().for_each(|p| then[p.id as usize] = p.steps);
        assert_eq!((plan, &takes), (Some(old.plan), &then), "{m:?}: {q:?}");
        let mut whole = vec![];
        let uncut = pack_batch(q.len(), ask, &plans, K, u32::MAX, &mut whole);
        cut += u32::from(plan != uncut);
        capped += u32::from(plan != uncut && running >= m.from);
    }
    assert!(
        cut > 1_000 && capped > 200,
        "{cut} batches were cut, {capped} of them with enough running requests for the cap"
    );
}

/// In a batch that was cut, each request behind a prompt keeps its step, and the oldest prompt
/// goes on.
#[test]
fn a_cut_batch_leaves_nobody_out() {
    let (mut r, mut cut, plans) = (Rng(41), 0, mixing());
    let mut room = MixRoom::default();
    for _ in 0..10_000 {
        let requests: Vec<RequestAsk> = (0..1 + r.below(32))
            .map(|_| {
                let len = 1 + r.below(1_500);
                let at = if r.below(3) > 0 {
                    len
                } else {
                    (r.below(60) * K.grain).min(len - 1)
                };
                RequestAsk {
                    runs: r.below(6) > 0,
                    at,
                    len,
                    stop: 0,
                    groups: &[],
                    draft_tokens: 0,
                }
            })
            .collect();
        let (mut takes, mut whole) = (vec![], vec![]);
        let plan = pack_batch_mixed(
            requests.len(),
            |i| requests[i],
            (&plans, K, MEASURED),
            &mut takes,
            &mut room,
        );
        let uncut = pack_batch(
            requests.len(),
            |i| requests[i],
            &plans,
            K,
            u32::MAX,
            &mut whole,
        );
        assert_eq!(plan.is_some(), uncut.is_some());
        let first = requests.iter().position(|q| q.runs && q.at < q.len);
        assert!(
            first.is_none_or(|i| takes[i] > 0),
            "the oldest prompt stands: {requests:?} {takes:?}"
        );
        // A short prompt may go in only after the cut, where a longer one before it now ends at a
        // page's end. So only the sum over all prompts is less.
        let tokens = |takes: &[u32]| {
            requests
                .iter()
                .zip(takes)
                .filter(|(q, _)| q.at < q.len)
                .map(|(_, t)| *t)
                .sum::<u32>()
        };
        assert!(
            tokens(&takes) <= tokens(&whole),
            "{requests:?} {takes:?} {whole:?}"
        );
        let runs = |takes: &[u32]| {
            requests
                .iter()
                .zip(takes)
                .filter(|(q, _)| q.at >= q.len)
                .map(|(_, t)| *t)
                .collect::<Vec<_>>()
        };
        assert_eq!(runs(&takes), runs(&whole), "{requests:?}");
        cut += u32::from(takes != whole);
    }
    assert!(cut > 300, "{cut} batches were cut");
}
/// Plans of Llama on one MI210. `more`: with four more sizes.
fn one_mi210(more: bool) -> Vec<Option<PlanLimits>> {
    let ones = [1, 2, 4, 8, 16, 32].map(|n| plan(n, n, false, false));
    let wide = [
        64, 128, 256, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 2048,
    ];
    let has = |s: &u64| more || ![448, 640, 896, 1280].contains(s);
    ones.into_iter()
        .chain(
            wide.into_iter()
                .filter(has)
                .map(|s| plan(32, s, true, true)),
        )
        .collect()
}

/// **[`pack_batch_mixed`] gives exactly the batch of [`mixed`]** where no prompt stands before a
/// running request, by the served rule and by others. Both kinds of cut occur.
#[test]
fn share_mixed_is_the_rule_of_mixed() {
    let (mut r, mut capped, mut cut, mut spare) = (Rng(13), 0, 0, MixRoom::default());
    for (rule, more) in [
        (MEASURED, false),
        (MEASURED, true),
        (
            Mix {
                most: 384,
                from: 8,
                saves: 32,
                least: 128,
            },
            false,
        ),
        (
            Mix {
                most: 1024,
                from: 1,
                saves: 1,
                least: 64,
            },
            true,
        ),
    ] {
        let plans = one_mi210(more);
        for _ in 0..6_000 {
            let n = 1 + r.below(32);
            let running = r.below(n + 1);
            // Mostly one short prompt, as chats bring it; sometimes a long line of them.
            let long = if r.below(3) == 0 { 6_000 } else { 900 };
            let n = if r.below(3) == 0 {
                n
            } else {
                (running + 1).min(32)
            };
            let q: Vec<Req> = (0..n)
                .map(|i| {
                    let len = 1 + r.below(long);
                    let taken = if i < running {
                        len
                    } else {
                        (r.below(150) * K.grain).min((len - 1) / K.grain * K.grain)
                    };
                    Req {
                        started: true,
                        more: u32::from(i < running),
                        ..Req::new(i.into(), len, taken).at(i)
                    }
                })
                .collect();
            let mut takes = Vec::new();
            let plan = pack_batch_mixed(
                q.len(),
                |i| request(&q[i]),
                (&plans, K, rule),
                &mut takes,
                &mut spare,
            );
            let old = mixed(&q, &plans, K, rule).expect("somebody runs");
            let mut then = vec![0; q.len()];
            old.parts.iter().for_each(|p| then[p.id as usize] = p.steps);
            assert_eq!((plan, &takes), (Some(old.plan), &then), "{rule:?} {q:?}");
            let whole = pick(&q, &plans, K).expect("somebody runs");
            let by_most = running >= rule.from && whole.bucket.max_steps > u64::from(rule.most);
            capped += u32::from(by_most && old.bucket.max_steps < whole.bucket.max_steps);
            cut += u32::from(!by_most && old.bucket.max_steps < whole.bucket.max_steps);
        }
    }
    assert!(
        capped > 500 && cut > 500,
        "{capped} batches held to the most, {cut} cut to save steps"
    );
}

/// With the mix too the oldest prompt goes on, wherever it stands among the running requests.
#[test]
fn a_prompt_goes_on_by_the_mix() {
    let (mut r, mut spare, plans) = (Rng(17), MixRoom::default(), one_mi210(false));
    for _ in 0..8_000 {
        let n = 1 + r.below(32) as usize;
        let requests: Vec<_> = (0..n)
            .map(|_| {
                let len = 1 + r.below(3_000);
                let at = if r.below(3) == 0 {
                    K.grain * r.below(len.div_ceil(K.grain))
                } else {
                    len
                };
                RequestAsk {
                    runs: true,
                    at,
                    len,
                    stop: 0,
                    groups: &[],
                    draft_tokens: 0,
                }
            })
            .collect();
        let mut takes = vec![];
        let got = pack_batch_mixed(
            n,
            |i| requests[i],
            (&plans, K, MEASURED),
            &mut takes,
            &mut spare,
        );
        assert!(
            got.is_some()
                && requests
                    .iter()
                    .zip(&takes)
                    .all(|(q, t)| q.at < q.len || *t == 1),
            "{requests:?} {takes:?}"
        );
        if let Some(i) = requests.iter().position(|q| q.at < q.len) {
            assert!(takes[i] > 0, "{requests:?} {takes:?}");
        }
        let steps: u32 = takes.iter().sum();
        assert!(
            got.is_some_and(|p| plans[p as usize].is_some_and(|p| p.max_steps >= u64::from(steps))),
            "{takes:?}"
        );
    }
}

/// A page counts whatever its number is, also one beyond the size that the count was made for.
#[test]
fn a_page_with_a_great_name_is_held_too() {
    let (mut pages, mut own) = (SharedPages::new(4), vec![]);
    let lists: [&[u32]; 2] = [&[1, 900], &[1, 900, 3]];
    assert_eq!(pages.count(lists.into_iter(), |_, n| own.push(n)), 3);
    assert_eq!(own, [2, 1]);
}

/// A request that the tests below run to its end: the tokens of its prompt and how many of them are
/// in, the tokens of its answer and how many of them came.
#[derive(Clone, Copy, Debug)]
struct Goes {
    id: u64,
    len: u32,
    taken: u32,
    answer: u32,
    came: u32,
}

impl Goes {
    fn new(id: u64, len: u32, answer: u32) -> Self {
        Goes {
            id,
            len,
            taken: 0,
            answer,
            came: 0,
        }
    }

    /// It ran `n` steps. The step of its prompt's last token gives the first token of its answer.
    fn ran(&mut self, n: u32) {
        match self.taken < self.len {
            true => {
                self.taken += n;
                self.came += u32::from(self.taken == self.len);
            }
            false => self.came += n,
        }
    }
}

/// The steps of each of `all`, the oldest first, in the next batch by [`pick`].
fn by_pick(all: &[Goes], k: Knobs, plans: &[Option<PlanLimits>]) -> Vec<u32> {
    let queue: Vec<Req> = (0u32..)
        .zip(all)
        .map(|(slot, q)| {
            Req {
                taken: q.taken,
                more: q.came.saturating_sub(1),
                ..Req::new(q.id, q.len, 0)
            }
            .at(slot)
        })
        .collect();
    let picked = pick(&queue, plans, k).map_or(vec![], |c| c.parts);
    all.iter()
        .map(|q| picked.iter().find(|p| p.id == q.id).map_or(0, |p| p.steps))
        .collect()
}

/// The same by [`pack_batch`].
fn by_share(all: &[Goes], k: Knobs, plans: &[Option<PlanLimits>]) -> Vec<u32> {
    let mut takes = vec![];
    let request = |i: usize| RequestAsk {
        runs: true,
        at: all[i].taken,
        len: all[i].len,
        stop: 0,
        groups: &[],
        draft_tokens: 0,
    };
    let _plan = pack_batch(all.len(), request, plans, k, u32::MAX, &mut takes);
    takes
}

/// **[`pick`] can keep a decoding request out of a batch, and [`pack_batch`] does not.** An older
/// prompt of 3,000 tokens is cut at a page's end. Beside one request that is older still it leaves
/// 15 of the 512 steps, and a short prompt behind it begins there. Then the oldest request ends,
/// the long prompt fills each whole batch, and the short request has no step until that prompt is
/// in. Nothing was refused, and nothing counts it.
#[test]
fn an_older_long_prompt_keeps_out_a_running_request_under_pick_and_not_under_share() {
    let (k, [plans, _]) = (Knobs { chunk: 512, ..K }, served());
    let by_both = |all: &[Goes]| [by_pick(all, k, &plans), by_share(all, k, &plans)];
    let first = Goes {
        taken: 9,
        came: 1,
        ..Goes::new(0, 9, 2)
    };
    let before = [first, Goes::new(1, 3_000, 9), Goes::new(2, 3, 20)];
    assert_eq!(by_both(&before), [vec![1, 496, 3], vec![1, 496, 3]]);
    let mut behind = [before[1], before[2]];
    behind[0].ran(496);
    behind[1].ran(3);
    let mut out = 0;
    while behind[0].taken + 512 < 3_000 {
        assert_eq!(by_both(&behind), [vec![512, 0], vec![496, 1]]);
        behind[0].ran(512);
        out += 1;
    }
    assert_eq!(out, 4);
}

/// **With [`pack_batch`] no request that has begun is left out of a batch, whenever the clients
/// come.** The clients are the 32 chats of `fake_serve_h100.rs` with three questions each: the
/// first questions come in any order over some steps, later ones some steps after the answer. For
/// comparison, [`pick`] over the same clients does leave some out, in few of the runs.
#[test]
fn no_running_request_sits_out_under_share() {
    const RUNS: usize = 300;
    let (k, [plans, _]) = (Knobs { chunk: 512, ..K }, served());
    let (mut r, mut red) = (Rng(3), [0, 0]);
    let mut out = [0, 0];
    for _ in 0..RUNS {
        let (over, late) = (1 + r.below(6), r.below(3));
        // For each client the step at which its first question comes.
        let first: Vec<u32> = (0..32).map(|_| r.below(over)).collect();
        let waits: Vec<u32> = (0..96).map(|_| r.below(late + 1)).collect();
        let order: Vec<u32> = (0..32).map(|_| r.below(1_000)).collect();
        for (loop_, takes_of) in [by_pick, by_share].into_iter().enumerate() {
            // For each client its next question, the step at which it comes, and its prompt's
            // length.
            let mut next: Vec<(u32, u32, u32)> = (0..32u32)
                .map(|i| {
                    (
                        0,
                        first[i as usize],
                        [3, 3_000, 700, 40][i as usize % 4] + i,
                    )
                })
                .collect();
            let (mut active_requests, mut id, mut now, mut sat): (
                Vec<(usize, Goes)>,
                u64,
                u32,
                u32,
            ) = (vec![], 0, 0, 0);
            while !active_requests.is_empty() || next.iter().any(|q| q.0 < 3) {
                let mut come: Vec<usize> = (0..32)
                    .filter(|i| {
                        next[*i].0 < 3
                            && next[*i].1 == now
                            && active_requests.iter().all(|s| s.0 != *i)
                    })
                    .collect();
                come.sort_by_key(|i| order[*i]);
                for i in come {
                    let (turn, _, len) = next[i];
                    active_requests.push((i, Goes::new(id, len, 12 + (i as u32 + turn * 5) % 21)));
                    id += 1;
                }
                let all: Vec<Goes> = active_requests.iter().map(|s| s.1).collect();
                let takes = takes_of(&all, k, &plans);
                for ((_, q), n) in active_requests.iter_mut().zip(takes) {
                    sat += u32::from(n == 0 && q.taken > 0);
                    if n > 0 {
                        q.ran(n);
                    }
                }
                now += 1;
                active_requests.retain(|(i, q)| {
                    if q.came == q.answer {
                        let turn = next[*i].0;
                        next[*i] = (
                            turn + 1,
                            now + waits[3 * i + turn as usize],
                            q.len + q.answer + 5,
                        );
                    }
                    q.came < q.answer
                });
                assert!(now < 2_000, "the chats do not end");
            }
            red[loop_] += u32::from(sat > 0);
            out[loop_] += sat;
        }
    }
    println!("of {RUNS} runs somebody who began sat out in {red:?}, {out:?} times in all");
    assert_eq!((red[1], out[1]), (0, 0));
    assert!(red[0] > 0);
}

/// The steps that [`pack_batch`] gives each of `requests`. `shorts_pass`: short prompts may pass
/// longer ones.
fn dealt(requests: &[RequestAsk], shorts_pass: bool, plans: &[Option<PlanLimits>]) -> Vec<u32> {
    let mut takes = vec![];
    let _plan = pack_batch(
        requests.len(),
        |i| requests[i],
        plans,
        Dealing {
            short_pass: shorts_pass,
            ..K.into()
        },
        u32::MAX,
        &mut takes,
    );
    takes
}

/// **Which prompts are short, worked out by hand**, beside two running requests in a step of 2,048.
/// A question of 40 tokens goes in whole behind a prompt of 72,000, which gets all the rest. Of
/// four prompts one of 511 tokens is short, a quarter of the 2,046, and one of 512 is not: it stays
/// in arrival order with the long ones. A prompt that is short up to its stop goes in up to there.
#[test]
fn a_short_question_goes_in_beside_a_long_prompt() {
    let plans = one_mi210(true);
    let prompt = |len| RequestAsk {
        runs: true,
        at: 0,
        len,
        stop: 0,
        groups: &[],
        draft_tokens: 0,
    };
    let token = RequestAsk {
        runs: true,
        at: 9,
        len: 9,
        stop: 0,
        groups: &[],
        draft_tokens: 0,
    };
    let with = |prompts: &[RequestAsk<'static>]| -> Vec<RequestAsk<'static>> {
        [&[token][..], prompts, &[token]].concat()
    };
    let two = with(&[prompt(72_000), prompt(40)]);
    assert_eq!(
        dealt(&two, false, &plans),
        [1, 2_032, 0, 1],
        "in the order of coming the question waits"
    );
    assert_eq!(dealt(&two, true, &plans), [1, 2_000, 40, 1]);
    let four = with(&[prompt(72_000), prompt(9_000), prompt(511), prompt(512)]);
    assert_eq!(dealt(&four, false, &plans), [1, 2_032, 0, 0, 0, 1]);
    assert_eq!(dealt(&four, true, &plans), [1, 1_520, 0, 511, 0, 1]);
    let stops = with(&[
        prompt(72_000),
        RequestAsk {
            stop: 480,
            ..prompt(9_000)
        },
    ]);
    assert_eq!(dealt(&stops, true, &plans), [1, 1_552, 480, 1]);
    // A prompt that may not run does not count. If it did, the 700 tokens would be more than a
    // third.
    let out = with(&[
        prompt(72_000),
        RequestAsk {
            runs: false,
            ..prompt(9_000)
        },
        prompt(700),
    ]);
    assert_eq!(dealt(&out, true, &plans), [1, 1_344, 0, 700, 1]);
}

/// **31 short questions in one step**, as many as can have a request slot beside a long prompt that
/// is half read. Each goes in whole, the long one gets the rest, and the plan holds 32 requests. If
/// the plans hold fewer requests than have a slot, no prompt passes another: each request is tried
/// on its own, the oldest first, as without the rule.
#[test]
fn a_step_of_many_short_questions() {
    let long = RequestAsk {
        runs: true,
        at: 9_600,
        len: 20_000,
        stop: 0,
        groups: &[],
        draft_tokens: 0,
    };
    let requests: Vec<RequestAsk> = std::iter::once(long)
        .chain((0..31).map(|i| RequestAsk {
            runs: true,
            at: 0,
            len: 30 + i,
            stop: 0,
            groups: &[],
            draft_tokens: 0,
        }))
        .collect();
    let tokens: u32 = (30..61).sum();
    for plans in [one_mi210(true), mixing()] {
        for n in [17, 32] {
            let takes = dealt(&requests[..n], true, &plans);
            assert!(
                takes[1..]
                    .iter()
                    .zip(&requests[1..])
                    .all(|(t, r)| *t == r.len),
                "{takes:?}"
            );
            let left = 2_048 - takes[1..].iter().sum::<u32>();
            assert_eq!(takes[0], left / 16 * 16);
        }
        assert_eq!(
            dealt(&requests, true, &plans)[0],
            (2_048 - tokens) / 16 * 16
        );
    }
    let few = [plan(1, 1, false, false), plan(8, 512, true, true)];
    assert_eq!(dealt(&requests, true, &few), dealt(&requests, false, &few));
}

/// **What [`pack_batch`] promises where short prompts pass**, over random requests:
/// - each running request gets a step
/// - a prompt that needs no more than an equal share goes in whole, unless the oldest prompt's next
///   piece needs the room
/// - the oldest prompt gets an equal share or more, to within a grain
/// - no prompt passes its end or its stop, and a piece that ends before that ends at a page's end
/// - prompts that are not short go in arrival order
/// - the batch has as many prompt tokens as without the rule, to within a grain
/// - its plan is the smallest that holds it
#[test]
fn short_prompts_pass_and_all_else_holds() {
    let (mut r, mut passed, mut stopped) = (Rng(29), 0, 0);
    let k = Dealing {
        short_pass: true,
        ..K.into()
    };
    for at in 0..40_000 {
        let plans_ = if at % 2 == 0 {
            one_mi210(true)
        } else {
            mixing()
        };
        let requests: Vec<RequestAsk> = (0..1 + r.below(32))
            .map(|_| {
                let long = r.below(2) == 0;
                let len = 1 + r.below(if long { 9_000 } else { 300 });
                let at = if r.below(2) == 0 {
                    len + r.below(50)
                } else {
                    (r.below(400) * K.grain).min(len - 1)
                };
                // Some continue from inside a page.
                let at = if at < len && r.below(8) == 0 {
                    at.saturating_sub(r.below(16))
                } else {
                    at
                };
                let stop = if r.below(4) == 0 {
                    len - len % K.grain
                } else {
                    0
                };
                RequestAsk {
                    runs: r.below(6) > 0,
                    at,
                    len,
                    stop,
                    groups: &[],
                    draft_tokens: 0,
                }
            })
            .collect();
        let input = if r.below(4) == 0 {
            16 + r.below(900)
        } else {
            u32::MAX
        };
        let (mut takes, mut plain) = (vec![9; 3], vec![]);
        let plan = pack_batch(
            requests.len(),
            |i| requests[i],
            &plans_,
            k,
            input,
            &mut takes,
        );
        let _plan = pack_batch(
            requests.len(),
            |i| requests[i],
            &plans_,
            K,
            input,
            &mut plain,
        );
        let what = format!("{input}: {requests:?} {takes:?}");
        let all = || requests.iter().zip(&takes);
        assert!(
            all().all(|(x, t)| x.runs || *t == 0),
            "one that sits out has a step: {what}"
        );
        assert!(
            all().all(|(x, t)| !x.runs || x.at < x.len || *t == 1),
            "a running request has no step: {what}"
        );
        let end = |x: &RequestAsk| if x.stop > x.at { x.stop } else { x.len };
        let prompts = || all().filter(|(x, _)| x.runs && x.at < x.len);
        for (x, t) in prompts().filter(|(_, t)| **t > 0) {
            let to = x.at + t;
            assert!(
                to == end(x) || to < end(x) && to % K.grain == 0,
                "past its end, or inside a page: {what}"
            );
            stopped += u32::from(to == x.stop && to < x.len);
        }
        let running = all().filter(|(x, _)| x.runs && x.at >= x.len).count() as u32;
        let tokens: u32 = prompts().map(|(_, t)| *t).sum();
        let room = (2_048 - running).min(input);
        let before: u32 = requests
            .iter()
            .zip(&plain)
            .filter(|(x, _)| x.at < x.len)
            .map(|(_, t)| *t)
            .sum();
        assert!(
            tokens <= room && tokens + K.grain > before,
            "{before} tokens without the rule: {what}"
        );
        let Some((x, t)) = prompts().next() else {
            continue;
        };
        let equal = room / prompts().count() as u32;
        assert!(
            *t > 0 && (*t == end(x) - x.at || *t + K.grain > equal),
            "the oldest has less than {equal}: {what}"
        );
        // If an equal share is less than a grain, the oldest prompt's next piece may leave no room
        // for all short ones.
        let short = |x: &RequestAsk| end(x) - x.at <= equal;
        assert!(
            equal < K.grain || prompts().all(|(x, t)| !short(x) || x.at + t == end(x)),
            "a short one waits: {what}"
        );
        // After the first long prompt that is cut, less than a grain is left. It can still take one
        // that began inside a page up to that page's end.
        let mut order = prompts()
            .filter(|(x, _)| !short(x))
            .skip_while(|(x, t)| x.at + **t == end(x));
        order.next();
        assert!(
            equal < K.grain || order.all(|(_, t)| *t < K.grain),
            "a long one passed a longer one: {what}"
        );
        let x = Asks {
            requests: takes.iter().filter(|t| **t > 0).count() as u32,
            steps: takes.iter().sum(),
            draft_tokens: 0,
            silent: all().any(|(x, t)| *t > 0 && x.at < x.len && (*t > 1 || x.at + 1 < x.len)),
            prompts: tokens > 0,
            answers: all().any(|(x, t)| *t > 0 && x.at >= x.len),
        };
        let least = plans(&plans_)
            .filter(|(_, b)| fits(b, x))
            .min_by_key(|(_, b)| (b.max_steps, b.max_requests));
        assert_eq!(least.map(|(i, _)| i), plan, "{what}");
        passed += u32::from(takes != plain);
    }
    assert!(
        passed > 5_000 && stopped > 1_000,
        "{passed} batches with one who passed, {stopped} pieces end at a stop"
    );
}

/// **No prompt waits for ever, whoever comes.** There are 32 request slots, and each request that
/// ends is replaced at once, half of the time by a short question, so that as many pass as can, and
/// with more tokens than a step holds. The oldest prompt gets an equal share of each step or more,
/// so it is in after as many steps as it has such shares. Each prompt becomes the oldest at some
/// time, since those before it end. The first has 72,000 tokens, and long ones come in between.
#[test]
fn the_oldest_prompt_ends_though_short_ones_come_without_end() {
    let (plans, k) = (
        one_mi210(true),
        Dealing {
            short_pass: true,
            ..K.into()
        },
    );
    for seed in 0..4 {
        let mut r = Rng(seed);
        let come = |r: &mut Rng, id: u64| match r.below(40) {
            0 => Goes::new(id, 2_000 + r.below(20_000), 1 + r.below(40)),
            // About as long as a prompt may be to pass.
            1..=20 => Goes::new(id, 60 + r.below(6), 1),
            // Enough tokens that no step takes all of them: a rule that let every shorter prompt
            // pass would leave none for the oldest.
            _ => Goes::new(id, 1 + r.below(1_500), 1 + r.below(3)),
        };
        let mut active_requests = vec![Goes::new(0, 72_000, 3)];
        active_requests.extend((1..32).map(|id| come(&mut r, id)));
        // At most 31 requests run beside it. This is an equal share of what they leave, down to a
        // page's end.
        let least = (2_048 - 31) / 32 / K.grain * K.grain;
        let most = |q: &Goes| (q.len - q.taken).div_ceil(least);
        let (mut id, mut ends, mut over, mut by_hand) = (32, 0, 0, u32::MAX);
        let mut old = (0, most(&active_requests[0]) - 1);
        for step in 0..12_000 {
            let mut takes = vec![];
            let request = |i: usize| RequestAsk {
                runs: true,
                at: active_requests[i].taken,
                len: active_requests[i].len,
                ..RequestAsk::default()
            };
            let _plan = pack_batch(
                active_requests.len(),
                request,
                &plans,
                k,
                u32::MAX,
                &mut takes,
            );
            for (q, n) in active_requests.iter_mut().zip(&takes) {
                if q.id == old.0 && q.taken + n < q.len {
                    by_hand = by_hand.min(*n);
                }
                if *n > 0 {
                    q.ran(*n);
                }
            }
            ends += active_requests
                .iter()
                .filter(|q| q.came == q.answer)
                .count();
            active_requests.retain(|q| q.came < q.answer);
            while active_requests.len() < 32 {
                active_requests.push(come(&mut r, id));
                id += 1;
            }
            match active_requests.iter().find(|q| q.taken < q.len) {
                Some(q) if q.id == old.0 => {
                    let has = format!("{} of {} tokens are in after step {step}", q.taken, q.len);
                    assert!(
                        step < old.1,
                        "request {} is the oldest prompt, and {has}",
                        q.id
                    );
                }
                Some(q) => (old, over) = ((q.id, step + most(q)), over + 1),
                None => old = (u64::MAX, 0),
            }
        }
        assert!(
            by_hand >= least,
            "the oldest prompt had {by_hand} tokens of a step, and an equal share is {least}"
        );
        assert!(
            old.0 != 0 && over > 20 && ends > 20_000,
            "{over} prompts were the oldest, {ends} requests ended"
        );
    }
}

/// **A group that ends within the room goes in, wherever it ends.** A piece is cut at a multiple of
/// `grain`, but not if a group ends just after that. With a step less there is no room for the
/// group, and with more steps the piece goes on.
#[test]
fn a_group_that_ends_beside_the_grain_goes_in() {
    let k = Knobs {
        chunk: 32,
        grain: 4,
        ..K
    };
    let plans = [plan(8, 32, true, true)];
    let token = RequestAsk {
        runs: true,
        at: 9,
        len: 9,
        ..RequestAsk::default()
    };
    let picture = RequestAsk {
        runs: true,
        at: 5,
        len: 38,
        groups: &[(5, 33)],
        ..RequestAsk::default()
    };
    let deals = |tokens: usize| {
        let mut takes = vec![];
        pack_batch(
            tokens + 1,
            |i| if i < tokens { token } else { picture },
            &plans,
            k,
            u32::MAX,
            &mut takes,
        );
        takes[tokens]
    };
    assert_eq!([1, 2, 3, 4, 5].map(deals), [31, 28, 28, 28, 0]);
    // A group of two tokens between two multiples: three steps take the token before it and both of
    // its own.
    let small = RequestAsk {
        runs: true,
        at: 4,
        len: 38,
        groups: &[(5, 7)],
        ..RequestAsk::default()
    };
    assert_eq!([1, 2, 3, 4].map(|room| small.piece(room, k)), [0, 0, 3, 4]);
    // Never past a stop, though the group behind it has room.
    let stops = RequestAsk {
        runs: true,
        at: 4,
        len: 38,
        stop: 8,
        groups: &[(8, 11)],
        ..RequestAsk::default()
    };
    assert_eq!(stops.piece(12, k), 4);
}

/// **A group of tokens goes in whole or not at all**, whatever stands beside it, and the oldest
/// prompt always goes on: its group fits beside the running requests and beside the short prompts
/// that pass it. Without groups the same requests would be cut inside one.
#[test]
#[allow(
    clippy::type_complexity,
    reason = "a test: the pieces of each request, as the case needs them"
)]
fn a_group_goes_in_whole_or_not_at_all() {
    let (mut r, mut whole, mut cuts) = (Rng(23), 0, 0);
    let plans = [
        plan(32, 32, true, true),
        plan(32, 512, true, true),
        plan(32, 1024, true, true),
    ];
    for n in 0..20_000 {
        let k = Dealing {
            short_pass: n % 2 == 0,
            ..Knobs { chunk: 1024, ..K }.into()
        };
        let all: Vec<(u32, u32, Vec<(u32, u32)>)> = (0..1 + r.below(12))
            .map(|_| {
                let (mut to, mut groups) = (0, vec![]);
                for _ in 0..r.below(4) {
                    let first = to + r.below(300);
                    to = first + 256;
                    groups.push((first, to));
                }
                let len = to + 1 + r.below(200);
                // Where its last batch ended: at the prompt's start or end, or before or after its
                // first group.
                let at = match r.below(4) {
                    0 => 0,
                    1 => len,
                    n => groups.first().map_or(0, |g| if n == 2 { g.0 } else { g.1 }),
                };
                (at, len, groups)
            })
            .collect();
        let request = |i: usize| RequestAsk {
            runs: true,
            at: all[i].0,
            len: all[i].1,
            stop: 0,
            groups: &all[i].2,
            draft_tokens: 0,
        };
        let mut takes = vec![];
        let plan =
            pack_batch(all.len(), request, &plans, k, u32::MAX, &mut takes).expect("somebody runs");
        let steps = plans[plan as usize].as_ref().expect("a plan").max_steps;
        assert!(u64::from(takes.iter().sum::<u32>()) <= steps);
        for (i, take) in takes.iter().enumerate() {
            let (from, to) = (all[i].0, all[i].0 + take);
            for (first, behind) in &all[i].2 {
                assert!(
                    to <= *first || from >= *behind || from <= *first && to >= *behind,
                    "{all:?}, {takes:?}"
                );
                whole += u32::from(*take > 0 && from <= *first && to >= *behind);
            }
        }
        let oldest = (0..all.len()).find(|i| all[*i].0 < all[*i].1);
        assert!(
            oldest.is_none_or(|i| takes[i] > 0),
            "the oldest prompt stands still: {all:?}"
        );
        let plain = |i: usize| RequestAsk {
            groups: &[],
            ..request(i)
        };
        pack_batch(all.len(), plain, &plans, k, u32::MAX, &mut takes).expect("somebody runs");
        let cut = |(i, take): (usize, &u32)| {
            let to = all[i].0 + take;
            all[i]
                .2
                .iter()
                .any(|(first, behind)| *first < to && to < *behind)
        };
        cuts += u32::from(takes.iter().enumerate().any(cut));
    }
    assert!(
        whole > 10_000 && cuts > 5_000,
        "{whole} groups went in, and {cuts} batches would have cut one"
    );
}

/// **Short prompts leave the oldest one the room for its group, however many there are.** Twelve
/// prompts share 1,024 steps, so one of 85 tokens is short. Eleven of them would leave 89 steps,
/// and the oldest prompt's group has 256 tokens. So nine pass, and two wait.
#[test]
fn short_prompts_leave_room_for_the_oldest_ones_group() {
    let plans = [plan(32, 512, true, true), plan(32, 1024, true, true)];
    let oldest = RequestAsk {
        runs: true,
        at: 0,
        len: 300,
        stop: 0,
        groups: &[(0, 256)],
        draft_tokens: 0,
    };
    let mut requests = vec![
        RequestAsk {
            len: 85,
            groups: &[],
            ..oldest
        };
        12
    ];
    requests[0] = oldest;
    let mut wants = vec![85; 12];
    (wants[0], wants[10], wants[11]) = (256, 0, 0);
    assert_eq!(dealt(&requests, true, &plans), wants);
}

/// **Running requests and their draft tokens get their steps before a prompt gets more than its
/// next piece**, and while a request is decoding a batch has at most
/// [`Dealing::most_beside_answers`] steps. Control: without draft tokens the prompt takes their
/// steps.
#[test]
fn draft_tokens_have_their_steps_before_a_prompt() {
    let class = |steps, draft_tokens| {
        Some(PlanLimits {
            max_requests: 32,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: draft_tokens,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let plans = [class(512, 3), class(2_048, 3), class(8_192, 3)];
    let k = Dealing::from(Knobs {
        chunk: 8_192,
        grain: 64,
        ..K
    });
    let dealt = |writers: usize, draft_tokens, k: Dealing, plans: &[Option<PlanLimits>]| {
        let request = |i: usize| match i {
            0 => RequestAsk {
                runs: true,
                at: 64,
                len: 100_000,
                stop: 0,
                groups: &[],
                draft_tokens: 0,
            },
            _ => RequestAsk {
                runs: true,
                at: 9,
                len: 9,
                stop: 0,
                groups: &[],
                draft_tokens,
            },
        };
        let mut takes = vec![];
        let plan =
            pack_batch(1 + writers, request, plans, k, u32::MAX, &mut takes).expect("a plan");
        assert!(
            takes[1..].iter().all(|t| *t == 1),
            "each writer has its token: {takes:?}"
        );
        (plan, takes[0])
    };
    for writers in [1, 8, 31] {
        let all = 4 * writers as u32;
        let (plan, piece) = dealt(writers, 3, k, &plans);
        assert!(
            piece + all <= 8_192 && piece + all > 8_192 - 64,
            "{writers} writers: {piece}"
        );
        assert_eq!(plan, 2);
        let (plan, piece) = dealt(
            writers,
            3,
            Dealing {
                most_beside_answers: Some(2_048),
                ..k
            },
            &plans,
        );
        assert!(
            piece + all <= 2_048 && piece + all > 2_048 - 64 && plan <= 1,
            "{writers} writers: {piece} by plan {plan}"
        );
        assert!(
            dealt(writers, 0, k, &plans).1 >= 8_192 - 64 - writers as u32,
            "nobody has a guess"
        );
    }
    // No request is decoding, so the cap does not apply.
    assert_eq!(
        dealt(
            0,
            0,
            Dealing {
                most_beside_answers: Some(2_048),
                ..k
            },
            &plans
        ),
        (2, 8_192)
    );
    // If no plan takes draft tokens beside a prompt, no steps are left free for them.
    let apart = [
        class(512, 0),
        class(8_192, 0),
        Some(PlanLimits {
            max_requests: 32,
            max_steps: 128,
            takes_silent_steps: true,
            max_proposed_tokens: 3,
            takes_prompts: false,
            takes_answers: true,
        }),
    ];
    assert_eq!(dealt(8, 3, k, &apart), dealt(8, 0, k, &apart));
    // A cap below the smallest plan acts as that plan's size. The prompt goes on even beside more
    // draft tokens than there is room for.
    assert!(
        dealt(
            8,
            3,
            Dealing {
                most_beside_answers: Some(1),
                ..k
            },
            &plans
        )
        .1 > 0
    );
    // The cap never leads to a plan in which a decoding request would get no step.
    let few = [class(16, 0), class(512, 0), class(8_192, 0)];
    assert_eq!(
        dealt(
            31,
            0,
            Dealing {
                most_beside_answers: Some(16),
                ..k
            },
            &few
        ),
        (1, 448)
    );
    assert_eq!(dealt(31, 3, k, &[class(128, 3)]).1, 64, "its next piece");
}

/// **In a batch that [`Mix::most`] keeps small the draft tokens have their steps too**: beside a
/// long prompt each of 28 running requests can still take its three. Control: without draft tokens
/// the prompt takes those steps.
#[test]
fn a_small_batch_keeps_the_steps_of_draft_tokens() {
    const WRITERS: u32 = 28;
    let plans = [512, 768, 1_024, 2_048].map(|max_steps| {
        Some(PlanLimits {
            max_requests: 32,
            max_steps,
            takes_silent_steps: true,
            max_proposed_tokens: 3,
            takes_prompts: true,
            takes_answers: true,
        })
    });
    let piece = |draft_tokens| {
        let request = |i: usize| RequestAsk {
            runs: true,
            at: 16,
            len: if i == 0 { 100_000 } else { 16 },
            stop: 0,
            groups: &[],
            draft_tokens: if i == 0 { 0 } else { draft_tokens },
        };
        let mut takes = vec![];
        let plan = pack_batch_mixed(
            1 + WRITERS as usize,
            request,
            (&plans, K, MEASURED),
            &mut takes,
            &mut MixRoom::default(),
        )
        .expect("a plan");
        assert!(takes[1..].iter().all(|t| *t == 1), "{takes:?}");
        (plans[plan as usize].map(|p| p.max_steps), takes[0])
    };
    let left = 768 - WRITERS;
    let (class, with) = piece(3);
    assert_eq!(class, Some(768));
    assert!(
        with <= left - 3 * WRITERS && with > left - 3 * WRITERS - K.grain,
        "{with} tokens of the prompt"
    );
    let (class, without) = piece(0);
    assert_eq!(class, Some(768));
    assert!(without > left - K.grain, "{without} tokens of the prompt");
    // If no plan takes so many draft tokens beside a prompt, no steps are kept for them.
    assert_eq!(piece(30), (class, without));
}

/// **A long prompt waits for a later batch if its text finds no room in the quick form, and the
/// first one never does**: later prompts that fit go in, a short piece takes no room, and none of
/// it is asked of a target that names no such room.
#[test]
fn a_long_prompt_waits_while_others_fill_the_quick_form() {
    let plans = [plan(32, 16_384, true, true)];
    let k = Knobs {
        chunk: 16_384,
        grain: 1,
        ..K
    };
    let how = Dealing {
        long_prompts: Some(LongPrompts {
            room: 40_960,
            over: 512,
            tile: 128,
        }),
        ..k.into()
    };
    let deal = |how: Dealing, asks: &[(u32, u32)]| {
        let mut dealt = vec![];
        let of = |i: usize| RequestAsk {
            runs: true,
            at: asks[i].0,
            len: asks[i].1,
            ..RequestAsk::default()
        };
        pack_batch(asks.len(), of, &plans, how, u32::MAX, &mut dealt);
        dealt
    };
    let three = [
        (16_000, 20_000),
        (16_000, 20_000),
        (16_000, 20_000),
        (19_700, 20_000),
        (0, 700),
    ];
    assert_eq!(deal(k.into(), &three), [4_000, 4_000, 4_000, 300, 700]);
    assert_eq!(
        deal(how, &three),
        [4_000, 4_000, 0, 300, 700],
        "the third waits, a short piece and a short text do not"
    );
    assert_eq!(
        deal(how, &[(44_000, 48_000), (0, 1_000)]),
        [4_000, 1_000],
        "the first goes in though it alone is over the room, and takes none of it"
    );
}

/// The plans of a model whose prompts and whose later steps are of two kinds, such as one that
/// fills a block over a few rounds: one for the prompts of three requests, and one for a later step
/// of each.
fn of_two_kinds() -> [Option<PlanLimits>; 2] {
    let of = |max_steps, prompts| {
        Some(PlanLimits {
            max_requests: 3,
            max_steps,
            takes_silent_steps: prompts,
            max_proposed_tokens: 0,
            takes_prompts: prompts,
            takes_answers: !prompts,
        })
    };
    [of(3, false), of(18, true)]
}

/// **Where no plan takes prompts and answers together, each batch has one kind, and prompts go
/// first.** Also a prompt of one token goes by the plan for prompts, though the other one is
/// smaller; a prompt that may not run holds up no answer.
#[test]
fn prompts_and_answers_that_no_plan_takes_together_go_in_batches_of_their_own() {
    let plans = of_two_kinds();
    let k = Knobs { grain: 1, ..K };
    let deal = |asks: &[(bool, u32, u32)], input: u32| {
        let mut dealt = vec![];
        let of = |i: usize| RequestAsk {
            runs: asks[i].0,
            at: asks[i].1,
            len: asks[i].2,
            ..RequestAsk::default()
        };
        let plan = pack_batch(asks.len(), of, &plans, k, input, &mut dealt);
        (plan, dealt)
    };
    let all = u32::MAX;
    let (rounds, prompts) = (Some(0), Some(1));
    assert_eq!(
        deal(&[(true, 6, 6), (true, 0, 5), (true, 0, 1)], all),
        (prompts, vec![0, 5, 1])
    );
    assert_eq!(
        deal(&[(true, 6, 6), (true, 5, 5), (true, 1, 1)], all),
        (rounds, vec![1, 1, 1])
    );
    assert_eq!(deal(&[(true, 0, 1)], all), (prompts, vec![1]));
    assert_eq!(deal(&[(true, 1, 1)], all), (rounds, vec![1]));
    assert_eq!(
        deal(&[(true, 6, 6), (false, 0, 5), (true, 2, 2)], all),
        (rounds, vec![1, 0, 1]),
        "one that lacks pages, for example"
    );
    assert_eq!(
        deal(&[(true, 6, 6), (true, 0, 5)], 0),
        (rounds, vec![1, 0]),
        "a batch that is for answers alone"
    );
    assert_eq!(deal(&[(false, 6, 6), (false, 0, 5)], all).0, None);
    let mut dealt = vec![];
    let of = |i: usize| RequestAsk {
        runs: true,
        at: 6 * u32::from(i == 0),
        len: 6,
        ..RequestAsk::default()
    };
    assert_eq!(
        (pack_batch(2, of, &plans[..1], k, all, &mut dealt), dealt),
        (rounds, vec![1, 0]),
        "a prompt that no plan at all takes holds up no answer"
    );
}
