//! The choice of the class of a batch with prompt tokens by time ([`Times`]). The times are those
//! of Gemma 3 27B on two MI210s.
use super::*;
use crate::active_requests::{pack_batch, ByTimes, RequestAsk};
use crate::Req;
use coral_runtime_requests::PlanLimits;

/// Plans of 1, 2, 4 and 8 steps with one step a request, then the prompt classes `wide`, all of
/// those for 8 requests.
fn classes(wide: &[u64]) -> Vec<Option<PlanLimits>> {
    let ones = [1, 2, 4, 8].map(|n| {
        Some(PlanLimits {
            max_requests: n,
            max_steps: n,
            takes_silent_steps: false,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    });
    ones.into_iter()
        .chain(wide.iter().map(|s| {
            Some(PlanLimits {
                max_requests: 8,
                max_steps: *s,
                takes_silent_steps: true,
                max_proposed_tokens: 0,
                takes_prompts: true,
                takes_answers: true,
            })
        }))
        .collect()
}

const ALL: [u64; 4] = [64, 256, 1024, 2048];
/// What a batch of each of [`ALL`] takes, in microseconds.
const US: [u64; 4] = [49_000, 91_000, 284_000, 552_000];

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

/// The classes `of` with their times, each measured often enough to count.
fn timed(of: &[(u64, u64)]) -> Times {
    let mut t = Times::default();
    of.iter()
        .for_each(|(steps, us)| (0..LEAST).for_each(|_| t.observe_step_time(*steps, *us)));
    t
}

fn known() -> Times {
    timed(&ALL.iter().copied().zip(US).collect::<Vec<_>>())
}

/// `runs` running requests, then prompts of these lengths.
fn queue(runs: u32, prompts: &[u32]) -> Vec<Req> {
    let run = |i: u32| Req {
        started: true,
        ..Req::new(u64::from(i), 100, 100).at(i)
    };
    let prompt = |(i, len): (u32, &u32)| Req::new(u64::from(runs + i), *len, 0).at(runs + i);
    (0..runs)
        .map(run)
        .chain((0..).zip(prompts).map(prompt))
        .collect()
}

/// The request `q` as the scheduler's loop describes it.
fn request(q: &Req) -> RequestAsk<'static> {
    RequestAsk {
        runs: true,
        at: q.taken,
        len: q.len,
        stop: 0,
        groups: &[],
        draft_tokens: 0,
    }
}

/// The steps of the class that `pack_batch` takes for `q` without times, with the steps of each
/// request; and the same by `t`.
fn cut(t: &Times, q: &[Req], b: &[Option<PlanLimits>]) -> [(u64, Vec<u32>); 2] {
    let (mut whole, mut less) = (vec![], vec![]);
    let steps = |p: Option<u32>| {
        b[p.expect("somebody runs") as usize]
            .expect("a plan")
            .max_steps
    };
    let first = steps(pack_batch(
        q.len(),
        |i| request(&q[i]),
        b,
        K,
        u32::MAX,
        &mut whole,
    ));
    let then = steps(ByTimes::of(t.clone()).share(q.len(), |i| request(&q[i]), (b, K), &mut less));
    [(first, whole), (then, less)]
}

/// The two classes of [`cut`] alone.
fn both(t: &Times, q: &[Req]) -> (u64, u64) {
    let [whole, less] = cut(t, q, &classes(&ALL));
    (whole.0, less.0)
}

/// Runs prompts of these lengths by the times [`US`]. The first runs alone, and the others arrive
/// together when it is done. Returns the milliseconds to each first token, and the class of each
/// batch. `t`: the times that the server had measured before.
fn served(t: &Times, lens: &[u32]) -> (Vec<u64>, Vec<u64>) {
    let (mut now, mut firsts, mut taken) = (0, vec![0; lens.len()], Vec::new());
    let mut q = vec![Req::new(0, lens[0], 0)];
    while firsts.contains(&0) {
        let [_, (class, takes)] = cut(t, &q, &classes(&ALL));
        now += ALL
            .iter()
            .zip(US)
            .find(|(c, _)| **c == class)
            .map(|(_, us)| us)
            .expect("a class of prompts");
        taken.push(class);
        for (x, n) in q.iter_mut().zip(takes) {
            x.taken = (x.taken + n).min(x.len);
            if x.remaining() == 0 && firsts[x.id as usize] == 0 {
                firsts[x.id as usize] = now;
            }
        }
        if q.len() == 1 && q[0].remaining() == 0 {
            q.extend(
                (1u64..)
                    .zip(&lens[1..])
                    .map(|(id, len)| Req::new(id, *len, 0)),
            );
        }
    }
    (firsts.iter().map(|us| us / 1000).collect(), taken)
}

#[test]
fn eight_short_prompts_do_not_all_wait_for_the_widest_class() {
    let (first, taken) = served(&Times::default(), &[256; 8]);
    assert_eq!(
        (first, taken),
        (vec![91, 643, 643, 643, 643, 643, 643, 643], vec![256, 2048])
    );
    let (first, taken) = served(&known(), &[256; 8]);
    assert_eq!(taken[..2], [256, 1024], "{taken:?}");
    assert!(
        first.iter().sum::<u64>() / 8 < 500 && first[4] < 503,
        "{first:?}"
    );
    let (today, _) = served(&Times::default(), &[1000; 8]);
    let (first, taken) = served(&known(), &[1000; 8]);
    assert_eq!(taken, [1024; 8]);
    assert!(
        first.iter().sum::<u64>() < today.iter().sum(),
        "{first:?} {today:?}"
    );
}

#[test]
fn a_long_prompt_still_goes_in_the_widest_class() {
    assert_eq!(both(&known(), &queue(1, &[8000])), (2048, 2048));
    assert_eq!(both(&known(), &queue(3, &[8000, 8000, 8000])), (2048, 2048));
}

#[test]
fn without_two_measured_classes_nothing_changes() {
    let q = queue(1, &[256; 7]);
    assert_eq!(both(&Times::default(), &q), (2048, 2048));
    assert_eq!(both(&timed(&[(256, US[1])]), &q), (2048, 2048));
    // The widest class is not among them, so nobody knows what a cut would save.
    assert_eq!(both(&timed(&[(64, US[0]), (256, US[1])]), &q), (2048, 2048));
    // A class between two measured ones lies on the line between them.
    let two = timed(&[(256, US[1]), (2048, US[3])]);
    assert_eq!(
        (two.at(1024), both(&two, &q)),
        (Some(288_571), (2048, 1024))
    );
    // A class that was timed twice does not count yet.
    let mut early = timed(&[(256, US[1])]);
    (0..LEAST - 1).for_each(|_| early.observe_step_time(1024, US[2]));
    assert_eq!((early.at(1024), early.all().count()), (None, 1));
}

#[test]
fn a_time_is_measured_or_on_the_line_beside_it() {
    let t = timed(&[(256, 100), (1024, 868), (2048, 1000)]);
    assert_eq!(
        [64, 256, 640, 1024, 1536, 2048].map(|s| t.at(s)),
        [100, 100, 484, 868, 934, 1000].map(Some)
    );
    assert_eq!(t.at(4096), None);
}

#[test]
fn one_batch_that_was_held_up_changes_nothing() {
    let q = queue(1, &[256; 7]);
    for class in ALL.iter().zip(US) {
        let mut t = known();
        t.observe_step_time(*class.0, class.1 * 10);
        assert_eq!(
            (t.all().collect::<Vec<_>>(), both(&t, &q)),
            (known().all().collect(), (2048, 1024))
        );
    }
}

#[test]
fn a_class_that_nobody_took_for_long_is_not_measured_any_more() {
    let mut t = known();
    // Enough batches of the widest class were held up to change its median, and it would never be
    // taken again.
    (0..LAST).for_each(|_| t.observe_step_time(2048, 9 * US[3]));
    let q = queue(1, &[8000, 8000]);
    assert_ne!(both(&t, &q).1, 2048);
    (0..FRESH).for_each(|i| {
        t.observe_step_time(
            if i % 2 == 0 { 1024 } else { 256 },
            if i % 2 == 0 { US[2] } else { US[1] },
        )
    });
    assert_eq!(t.all().map(|(s, _)| s).collect::<Vec<_>>(), [256, 1024]);
    assert_eq!(both(&t, &q).1, 2048);
}

/// A batch cut by time has the same running requests, and tokens of the oldest prompt; later
/// prompts never pass it.
#[test]
fn a_cut_batch_keeps_the_order() {
    let b = classes(&ALL);
    let lens = [30, 256, 1000, 8000, 17];
    for runs in 0..=3 {
        for x in lens {
            for y in lens {
                let [(wide, whole), (class, less)] =
                    cut(&known(), &queue(runs, &[x, y, 256, 1000]), &b);
                let last = less.iter().rposition(|n| *n > 0).expect("somebody runs");
                assert!(class <= wide && last >= runs as usize, "{less:?}");
                assert!(
                    less[..last] == whole[..last] && less[last] <= whole[last],
                    "{less:?} {whole:?}"
                );
            }
        }
    }
}

/// A prompt whose last tokens fill no page is finished in one batch if they fit: four prompts of
/// 250 tokens beside a running request take four batches of 256 steps.
#[test]
fn the_last_tokens_of_a_prompt_fill_no_page() {
    assert_eq!(both(&known(), &queue(1, &[250; 4])), (1024, 256));
}

/// Absurdly long times do not overflow, and a class for fewer requests is not cut to. Neither keeps
/// a batch from being chosen.
#[test]
fn a_time_without_sense_and_a_class_for_fewer_requests_are_harmless() {
    let mut t = known();
    (0..LAST).for_each(|_| t.observe_step_time(2048, u64::MAX));
    (0..LAST).for_each(|_| t.observe_step_time(1024, u64::MAX));
    let long = queue(1, &[u32::MAX / 2; 7]);
    assert_eq!(both(&t, &long), (2048, 256));
    let mut few = classes(&ALL);
    few.iter_mut()
        .flatten()
        .filter(|b| b.max_steps == 1024)
        .for_each(|b| b.max_requests = 2);
    let q = queue(1, &[1000, 1000, 1000]);
    let [whole, less] = cut(&known(), &q, &few);
    assert_eq!((whole.0, less.0), (2048, 2048));
}

/// Short prompts behind a long one would get their tokens sooner in narrow batches. The long one
/// still keeps the widest class until it ends.
#[test]
fn a_long_prompt_does_not_pay_for_those_behind_it() {
    for class in ALL {
        // As if this class was timed behind longer prompts than the others.
        let mut t = known();
        (0..LAST).for_each(|_| t.observe_step_time(class, known().at(class).unwrap() * 11 / 10));
        assert_eq!(
            both(&t, &queue(0, &[1856, 256, 256, 256, 256, 256, 256, 256])),
            (2048, 2048),
            "{class}"
        );
        assert_eq!(both(&t, &queue(0, &[8000])), (2048, 2048), "{class}");
    }
}

/// **Long prompts one behind the other go in by the widest class**, except for their last 4,000
/// tokens, which may come sooner in smaller batches. A batch's time grows with the text before it,
/// here to twice as long behind 210,000 tokens. Control: without the correction for that text,
/// batches of the widest class deep in a prompt are compared with smaller ones from a prompt's
/// beginning, and some full batches are cut, though two of 1,024 steps take longer than one of
/// 2,048.
#[test]
fn the_depth_of_a_long_prompt_cuts_none() {
    let cut = |doubles_at: u32| {
        let b = classes(&ALL);
        let mut t = ByTimes::new(std::num::NonZeroU32::new(doubles_at));
        let plan = |steps: u64| {
            b.iter()
                .position(|p| p.is_some_and(|p| p.max_steps == steps))
                .expect("a class")
        };
        ALL.iter().zip(US).for_each(|(s, us)| {
            (0..LEAST).for_each(|_| t.observe_step_time(&b[plan(*s)].expect("a plan"), us, 0))
        });
        let (mut wide, mut cut) = (0, 0);
        for len in [125_000, 60_000] {
            let mut q = [
                Req {
                    started: true,
                    ..Req::new(0, 100, 100).at(0)
                },
                Req::new(1, len, 0).at(1),
            ];
            while q[1].remaining() > 0 {
                let mut takes = vec![];
                let at = t
                    .share(2, |i| request(&q[i]), (&b[..], K), &mut takes)
                    .expect("somebody runs");
                let (p, before) = (b[at as usize].expect("a plan"), q[1].taken);
                let us = ALL
                    .iter()
                    .zip(US)
                    .find(|x| *x.0 == p.max_steps)
                    .expect("a class of prompts")
                    .1;
                t.observe_step_time(&p, us * (210_000 + u64::from(before)) / 210_000, before);
                if q[1].remaining() > 4_000 {
                    (wide, cut) = (
                        wide + u32::from(p.max_steps == 2048),
                        cut + u32::from(p.max_steps < 2048),
                    );
                }
                q[1].taken += takes[1];
            }
        }
        (wide, cut)
    };
    let (wide, narrow) = cut(210_000);
    assert!(wide > 80 && narrow == 0, "{wide} and {narrow}");
    assert!(cut(u32::MAX).1 > 0, "the control: {:?}", cut(u32::MAX));
}

/// **[`Times::firsts`] predicts the batches that the real choice makes**, one by one, over hundreds
/// of random queues, with prompts of every remainder, up to six running requests, and the prompt
/// classes that are served. The prediction made after a batch agrees with the one made before it.
#[test]
fn the_reckoned_batches_are_the_real_ones() {
    let llama = [64, 128, 256, 384, 512, 768, 1024, 1536, 2048];
    let mut dice = 88_172_645_463_325_252_u64;
    let mut roll = |n: u32| {
        dice ^= dice << 13;
        dice ^= dice >> 7;
        dice ^= dice << 17;
        u32::try_from(dice % u64::from(n)).unwrap()
    };
    let mut batches = 0;
    for turn in 0..600 {
        let wide: &[u64] = [&ALL[..], &ALL[..2], &ALL[1..2], &llama[..]][turn % 4];
        let b = classes(wide);
        // The times are uneven, so that two sums over different classes are not equal by chance.
        let t = timed(
            &wide
                .iter()
                .chain(&[4096])
                .map(|s| (*s, 10_007 * s + 1_000_003 + s * s % 977))
                .collect::<Vec<_>>(),
        );
        let runs = roll(7);
        let most = [20, 300, 3000, 9000][roll(4) as usize];
        let lens: Vec<u32> = (0..=roll(8 - runs)).map(|_| 1 + roll(most)).collect();
        let mut q = queue(runs, &lens);
        // A prompt whose beginning was found in the cache.
        let found = 1 + roll(40);
        q.iter_mut()
            .filter(|q| q.remaining() > 40)
            .take(roll(3) as usize)
            .for_each(|q| q.taken = found);
        let cap = u32::try_from(wide[roll(wide.len() as u32) as usize]).unwrap();
        let reckoned = |q: &[Req]| {
            let wait: Vec<_> = q.iter().filter(|q| q.remaining() > 0).collect();
            let prompts: Vec<Prompt> = wait
                .iter()
                .map(|q| Prompt {
                    taken: q.taken,
                    left: q.remaining(),
                })
                .collect();
            let runs = u32::try_from(q.len() - wait.len()).unwrap();
            (
                t.firsts(&prompts, runs, cap, &b, K.grain),
                wait.len() as u64,
                wait.first().map(|q| q.id),
            )
        };
        while q.iter().any(|q| q.remaining() > 0) {
            let (before, wait, first) = reckoned(&q);
            let running = q.iter().filter(|q| q.remaining() == 0).count() as u32;
            let mut takes = vec![];
            let p = pack_batch(
                q.len(),
                |i| request(&q[i]),
                &b,
                K,
                cap - running,
                &mut takes,
            )
            .expect("somebody runs");
            let c = b[p as usize].expect("a plan").max_steps;
            // A batch in which every step gives a token may go in a class for running requests,
            // which nobody times.
            let us = t.at(c.max(wide[0])).unwrap();
            q.iter_mut()
                .zip(&takes)
                .for_each(|(q, n)| q.taken = (q.taken + n).min(q.len));
            let (after, ..) = reckoned(&q);
            let (before, after) = (before.unwrap(), after.unwrap());
            let case = format!("{lens:?}, {runs} run, {cap} of {wide:?}: {c:?}");
            assert_eq!(before.sum, us * wait + after.sum, "{case}");
            let ended = q.iter().any(|q| Some(q.id) == first && q.remaining() == 0);
            assert_eq!(
                before.first,
                us + if ended { 0 } else { after.first },
                "{case}"
            );
            batches += 1;
        }
    }
    assert!(batches > 2000, "{batches}");
}
