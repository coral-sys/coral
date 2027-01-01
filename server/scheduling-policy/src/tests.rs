//! The scheduler's decisions, without a handle.
use super::*;

const fn rb(requests: u64, steps: u64) -> Option<PlanLimits> {
    Some(PlanLimits {
        max_requests: requests,
        max_steps: steps,
        takes_silent_steps: requests != steps,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    })
}

/// One request of one step; four requests of one step each; four requests over 64 steps.
const DECODE: [Option<PlanLimits>; 3] = [rb(1, 1), rb(4, 4), rb(4, 64)];

/// Two requests over 8 steps, and four over 4.
const SPLIT: [Option<PlanLimits>; 2] = [rb(2, 8), rb(4, 4)];

/// A rule of one step that the device feeds.
const KNOBS: Knobs = Knobs {
    chunk: 16,
    page: 1,
    grain: 1,
    steps_per_batch: 1,
    pages_at_once: 8,
    token_from_host: false,
    token_from_gpu: false,
    depth: 2,
    places: 1024,
    pages: 1 << 20,
    window: None,
};

fn k(chunk: u32, width: u32) -> Knobs {
    Knobs {
        chunk,
        steps_per_batch: width,
        ..KNOBS
    }
}

fn ids(p: &Choice) -> Vec<(u64, u32, Option<u32>)> {
    p.parts.iter().map(|x| (x.id, x.steps, x.input)).collect()
}

fn decoding(id: u64) -> Req {
    Req {
        started: true,
        ..Req::new(id, 3, 3).at(id as u32)
    }
}

#[test]
fn full_batch_takes_the_smallest_bucket_that_fits() {
    let q: Vec<Req> = (0..6).map(decoding).collect();
    let p = pick(&q, &DECODE, k(16, 1)).unwrap();
    // No plan holds more than four requests. The first four go in, in order, in the plan of 4
    // steps.
    assert_eq!(
        ids(&p),
        vec![(0, 1, None), (1, 1, None), (2, 1, None), (3, 1, None)]
    );
    assert_eq!(p.plan, 1);
}

/// **A prompt stops at each of its stops**, though the batch has room, and goes on only once that
/// batch has finished, though two batches may be in flight.
#[test]
fn a_prompt_goes_in_up_to_each_of_its_stops() {
    let mut q = [Req {
        stops: vec![10, 20],
        ..Req::new(0, 23, 0).at(0)
    }];
    let next = |q: &[Req]| pick(q, &DECODE, k(16, 1)).map(|p| (p.parts[0].input, p.parts[0].steps));
    for (at, tokens) in [(0, 10), (10, 10), (20, 3)] {
        assert_eq!(next(&q), Some((Some(at), tokens)));
        (q[0].taken, q[0].batch_in_flight) = (at + tokens, Some(1));
        assert_eq!(
            next(&q).is_some(),
            q[0].remaining() == 0,
            "behind token {}",
            at + tokens
        );
        q[0].batch_in_flight = None;
    }
    // A chunk that ends before the stop ends at a multiple of the grain, as any other.
    let q = [Req {
        stops: vec![40],
        ..Req::new(0, 50, 0).at(0)
    }];
    let grain = Knobs {
        grain: 8,
        page: 8,
        ..k(20, 1)
    };
    assert_eq!(pick(&q, &DECODE, grain).map(|p| p.parts[0].steps), Some(16));
}

/// The classes `sizes`, with the most draft tokens that one request may have in each.
fn with_draft_tokens<const N: usize>(
    sizes: [Option<PlanLimits>; N],
    draft_tokens: [u64; N],
) -> Vec<Option<PlanLimits>> {
    sizes
        .into_iter()
        .zip(draft_tokens)
        .map(|(b, draft_tokens)| {
            b.map(|b| PlanLimits {
                max_proposed_tokens: draft_tokens,
                ..b
            })
        })
        .collect()
}

/// Request `id`, with three draft tokens.
fn with_drafts(id: u64) -> Req {
    Req {
        draft_tokens: 3,
        ..decoding(id)
    }
}

/// A rule of four steps that the host feeds.
const FED: Knobs = Knobs {
    token_from_host: true,
    steps_per_batch: 4,
    ..KNOBS
};

/// Draft tokens take what is left once each request has its step. In a class of 8 steps the first
/// of four requests gets its three, the second gets one, and the others none.
#[test]
fn draft_tokens_take_what_is_left() {
    let b = with_draft_tokens([rb(4, 4), rb(4, 8)], [3; 2]);
    let q: Vec<Req> = (0..4).map(with_drafts).collect();
    assert_eq!(
        ids(&pick(&q, &b, FED).unwrap()),
        vec![(0, 4, None), (1, 2, None), (2, 1, None), (3, 1, None)]
    );
    let p = pick(&q[..1], &b, FED).unwrap();
    assert_eq!((ids(&p), p.plan), (vec![(0, 4, None)], 0));
}

/// **Draft tokens go only to a plan that takes as many in one request**, and if there is none the
/// request goes without them. A plan that keeps fewer states than a request has steps could not
/// continue from the last accepted token, and the session refuses the batch.
#[test]
fn draft_tokens_go_only_to_a_plan_that_takes_them() {
    let q: Vec<Req> = (0..2).map(with_drafts).collect();
    let of = |draft_tokens| {
        let p = pick(&q, &with_draft_tokens(DECODE, draft_tokens), FED).unwrap();
        (p.parts.iter().map(|x| x.steps).collect::<Vec<_>>(), p.plan)
    };
    assert_eq!(of([0, 0, 0]), (vec![1, 1], 1));
    assert_eq!(of([3, 0, 0]), (vec![1, 1], 1), "the class of one request");
    assert_eq!(of([0, 0, 3]), (vec![4, 4], 2));
    assert_eq!(of([0, 0, 1]), (vec![2, 2], 2));
    assert_eq!(of([0, 1, 0]), (vec![2, 2], 1));
    assert_eq!(of([0, 3, 0]), (vec![3, 1], 1));
    // Prompt tokens beside them need a plan that takes both.
    let q = [with_drafts(0), Req::new(1, 9, 0).at(1)];
    for (draft_tokens, steps) in [(0, vec![1, 9]), (3, vec![4, 9])] {
        let p = pick(&q, &with_draft_tokens(DECODE, [3, 3, draft_tokens]), FED).unwrap();
        assert_eq!(
            (p.parts.iter().map(|x| x.steps).collect::<Vec<_>>(), p.plan),
            (steps, 2)
        );
    }
}

#[test]
fn one_that_decodes_takes_the_bucket_of_one_request() {
    let p = pick(&[decoding(0)], &DECODE, k(16, 1)).unwrap();
    assert_eq!(p.plan, 0);
    // So does one in any other request slot: the batch's own requests are numbered from 0.
    assert_eq!(pick(&[decoding(31)], &DECODE, k(16, 1)).unwrap().plan, 0);
}

/// A prompt alone takes the class of one request, whose kernels run a prompt faster. Beside another
/// request's step it takes the class of many requests with as many steps. The order of the plans
/// does not matter.
#[test]
fn a_prompt_alone_takes_the_class_of_one_request() {
    let prompt = Req::new(0, 300, 0).at(0);
    let (one, many) = (rb(1, 512), rb(32, 512));
    for buckets in [[one, many], [many, one]] {
        let p = pick(std::slice::from_ref(&prompt), &buckets, k(512, 1)).unwrap();
        assert_eq!((ids(&p), Some(p.bucket)), (vec![(0, 300, Some(0))], one));
        for queue in [[prompt.clone(), decoding(1)], [decoding(1), prompt.clone()]] {
            let p = pick(&queue, &buckets, k(512, 1)).unwrap();
            assert_eq!(
                (ids(&p), Some(p.bucket)),
                (vec![(0, 300, Some(0)), (1, 1, None)], many)
            );
        }
    }
}

#[test]
fn decoding_requests_and_an_input_chunk_share_a_batch() {
    let q = vec![decoding(0), decoding(1), Req::new(2, 100, 0).at(2)];
    let p = pick(&q, &DECODE, k(128, 1)).unwrap();
    // At most 64 steps fit: two decode steps, then the chunk is cut to the 62 steps left.
    assert_eq!(ids(&p), vec![(0, 1, None), (1, 1, None), (2, 62, Some(0))]);
    assert_eq!(p.plan, 2);
}

#[test]
fn first_come_first_served_never_overtakes() {
    // Each decoding request of this rule needs 8 steps, and only 4 are left after the chunk. So
    // both wait.
    let wide = [rb(4, 20)];
    let q = vec![Req::new(0, 16, 0).at(0), decoding(1), decoding(2)];
    let p = pick(&q, &wide, k(16, 8)).unwrap();
    assert_eq!(ids(&p), vec![(0, 16, Some(0))]);
}

#[test]
fn the_step_rule_sets_the_steps_per_batch() {
    // A rule that adds four steps a batch needs a plan with four steps, even for one request.
    let p = pick(&[decoding(0)], &DECODE, k(16, 4)).unwrap();
    assert_eq!(ids(&p), vec![(0, 4, None)]);
    assert_eq!(p.plan, 1);
}

#[test]
fn a_wide_rule_waits_for_delivery_and_a_narrow_one_does_not() {
    let mut busy = decoding(0);
    busy.batch_in_flight = Some(5);
    assert!(pick(std::slice::from_ref(&busy), &DECODE, k(16, 4)).is_none());
    assert!(pick(std::slice::from_ref(&busy), &DECODE, k(16, 1)).is_some());
    // An input chunk follows its submitted parent at any width.
    let mut chunked = Req::new(1, 40, 16).at(1);
    chunked.batch_in_flight = Some(5);
    assert!(pick(&[chunked], &DECODE, k(16, 4)).is_some());
}

#[test]
fn no_bucket_no_batch() {
    assert!(pick(&[decoding(0)], &[], k(16, 1)).is_none());
    assert!(pick(&[], &DECODE, k(16, 1)).is_none());
    let narrow = [rb(4, 2)];
    assert!(pick(&[decoding(0)], &narrow, k(16, 4)).is_none());
}

/// **No batch goes half empty while prompt tokens wait**, since empty steps cost as much as full
/// ones. Over random queues: if the first prompt that may go on was not taken in to its end or its
/// next stop, the widest plan had no room for its next piece.
#[test]
fn a_batch_is_filled_while_prompt_tokens_wait() {
    const GRAIN: u32 = WHOLE.grain;
    let plans = served();
    let mut seed = 0x9e37_79b9_u32;
    let mut below = |n: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) % n
    };
    let mut cut = 0;
    for _ in 0..4_000 {
        let q: Vec<Req> = (0..1 + below(32))
            .map(|i| {
                let (len, pages) = (1 + below(6_000), below(100));
                let taken = (pages * GRAIN).min(len);
                let stops = if below(4) == 0 {
                    vec![len - len % GRAIN]
                } else {
                    Vec::new()
                };
                Req {
                    started: true,
                    stops,
                    ..Req::new(i.into(), len, taken).at(i)
                }
            })
            .collect();
        let p = pick(&q, &plans, WHOLE).expect("somebody can go");
        let steps: u32 = p.parts.iter().map(|x| x.steps).sum();
        // The first prompt that is not all taken in. Those behind it wait their turn and do not
        // pass it to use a small room.
        let rest = q
            .iter()
            .filter(|r| r.remaining() > 0 && !r.at_stop())
            .find_map(|r| {
                let at = r.taken + p.parts.iter().find(|x| x.id == r.id).map_or(0, |x| x.steps);
                let end = r
                    .stops
                    .iter()
                    .copied()
                    .find(|s| *s > r.taken)
                    .unwrap_or(r.len);
                (at < end).then(|| (at - at % GRAIN + GRAIN).min(end) - at)
            });
        if let Some(piece) = rest {
            assert!(
                steps + piece > 2048,
                "{steps} steps, and {piece} tokens more could go"
            );
            cut += 1;
        }
    }
    assert!(cut > 1_000, "only {cut} prompts were cut");
}

#[test]
fn a_bucket_counts_requests_and_steps_whatever_their_kind() {
    let q = vec![decoding(0), Req::new(1, 20, 0).at(1), decoding(2)];
    // Two requests fit in 8 steps. A third needs the plan of four requests, which has only 4 steps.
    let p = pick(&q, &SPLIT, k(16, 1)).unwrap();
    assert_eq!(ids(&p), vec![(0, 1, None), (1, 7, Some(0))]);
    assert_eq!(p.plan, 0);
}

#[test]
fn a_plan_where_every_step_emits_gets_only_emitting_steps() {
    // Plan 0 reads an output from each of its 4 steps; plan 1 takes 8 steps over 2 requests.
    let b = [rb(4, 4), rb(2, 8)];
    // The input's last token gives an output, so it may go into plan 0.
    let p = pick(&[Req::new(0, 5, 4).at(0)], &b, k(16, 1)).unwrap();
    assert_eq!((ids(&p), p.plan), (vec![(0, 1, Some(4))], 0));
    // Two input tokens: the first gives no output, so plan 1.
    let p = pick(&[Req::new(0, 5, 3).at(0)], &b, k(16, 1)).unwrap();
    assert_eq!((ids(&p), p.plan), (vec![(0, 2, Some(3))], 1));
    // Beside two decoding requests a chunk with a silent step finds no plan: plan 0 takes no such
    // step, and plan 1 only two requests. So it waits.
    let q = vec![decoding(0), decoding(1), Req::new(2, 5, 3).at(2)];
    let p = pick(&q, &b, k(16, 1)).unwrap();
    assert_eq!((ids(&p), p.plan), (vec![(0, 1, None), (1, 1, None)], 0));
}

#[test]
fn pages_come_in_runs_as_a_request_grows() {
    // Pages of 16 cells, runs of 8: a decoding request takes 8 pages once every 128 steps.
    assert_eq!(take(0, 1, 16, 8, 64), 8);
    assert_eq!(take(128, 128, 16, 8, 64), 0);
    assert_eq!(take(128, 129, 16, 8, 64), 8);
    // A long chunk takes what it needs when that is more than a run.
    assert_eq!(take(0, 300, 16, 8, 64), 19);
    assert_eq!(take(5, 0, 16, 8, 64), 0);
}

/// **A step that gives no output goes only to a plan that takes such steps**, whatever its size:
/// by another one the engine refuses the batch.
#[test]
fn a_silent_step_needs_a_plan_that_takes_it() {
    for (requests, steps) in [(1, 1), (8, 8), (8, 64)] {
        for picks in [false, true] {
            let b = PlanLimits {
                max_requests: requests,
                max_steps: steps,
                takes_silent_steps: picks,
                max_proposed_tokens: 0,
                takes_prompts: true,
                takes_answers: true,
            };
            let one = Asks {
                requests: 1,
                steps: 1,
                ..Asks::default()
            };
            assert_eq!(
                (
                    fits(
                        &b,
                        Asks {
                            silent: true,
                            ..one
                        }
                    ),
                    fits(&b, one)
                ),
                (picks, true),
                "{b:?}"
            );
        }
    }
}

/// The longest request that the session accepts must fit in the pool: one page less than it needs
/// is refused at start.
#[test]
fn a_pool_smaller_than_the_longest_request_is_refused_at_start() {
    let of = |pages| {
        check_limits(
            &[rb(4, 64)],
            4,
            Knobs {
                page: 4,
                grain: 4,
                places: 30,
                pages,
                ..k(16, 1)
            },
        )
    };
    assert_eq!(of(8), Ok(()));
    assert_eq!(
        of(7),
        Err("the session lets in requests of 30 positions, 8 pages, and the pool has 7".into())
    );
}

/// The same for a store behind a window, by the pages that a request may hold: 4 for a request of
/// 512 positions, beside the one page for prompt tokens. A store of five pages that sets one apart
/// has four; with four pages the start is refused, so that no request is accepted that would wait
/// for a page for ever. With two batches in flight three pages are set apart.
#[test]
fn a_store_behind_a_window_that_holds_no_request_is_refused_at_start() {
    let of = |pages, depth| {
        let window = Window {
            steps: 128,
            cells: 64,
            pages,
            max_listed_pages: 8,
        };
        check_limits(
            &[rb(4, 64)],
            4,
            Knobs {
                page: 64,
                grain: 64,
                places: 512,
                pages: 8,
                window: Some(window),
                token_from_gpu: depth > 1,
                depth,
                ..k(64, 1)
            },
        )
    };
    for (depth, apart) in [(1, 1), (2, 3)] {
        assert_eq!(of(4 + apart, depth), Ok(()));
        let pages = 3 + apart;
        let why = format!("behind a window of 128 steps a request may hold 4 pages beside the {apart} for prompt tokens, and the pool has {pages}");
        assert_eq!(of(pages, depth), Err(why));
    }
}

/// The step classes of the one-device Llama plans: 1 to 32 requests of one step each, then 32
/// requests over more steps.
fn served() -> Vec<Option<PlanLimits>> {
    let ones = [1, 2, 4, 8, 12, 16, 24, 32].map(|n| rb(n, n));
    let more = [64, 128, 256, 384, 512, 768, 1024, 1536, 2048].map(|s| rb(32, s));
    ones.into_iter().chain(more).collect()
}

/// A chunk as long as the largest class: only a batch's room cuts a prompt.
const WHOLE: Knobs = Knobs {
    chunk: 2048,
    page: 16,
    grain: 16,
    steps_per_batch: 1,
    pages_at_once: 8,
    token_from_host: false,
    token_from_gpu: false,
    depth: 1,
    places: 131_072,
    pages: 1 << 20,
    window: None,
};

/// **A start needs a plan for what comes behind the prompts too**, for as many requests as run at
/// once: without one a request would wait for ever once its prompt is in. Two plans, one of each
/// kind, are enough.
#[test]
fn a_start_without_a_plan_behind_the_prompts_is_refused() {
    let of = |requests, steps, prompts, answers| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: prompts,
            max_proposed_tokens: 0,
            takes_prompts: prompts,
            takes_answers: answers,
        })
    };
    let k = Knobs {
        chunk: 18,
        page: 4,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 1,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: 16,
        pages: 16,
        window: None,
    };
    let prompts = of(3, 18, true, false);
    assert_eq!(
        check_limits(&[prompts, of(3, 3, false, true)], 3, k),
        Ok(())
    );
    for lacks in [vec![prompts], vec![prompts, of(2, 2, false, true)]] {
        let why = check_limits(&lacks, 3, k).expect_err("it is refused");
        assert!(why.contains("behind their prompts"), "{why}");
    }
}
