//! **The order of batches over a recorded load, through the scheduler itself**: chats ask, wait for
//! their answer, pause and ask again. A simulated clock advances with each batch by the time that
//! such a batch takes on the hardware. A separate small model of the queue predicted how long each
//! load takes, and the scheduler must come to the same. So an order that keeps somebody waiting
//! shows here, before it runs on a GPU.
//!
//! Each load is in a file that says where it comes from: the questions, the batch sizes, their
//! times, and the predictions.
use crate::batch_scheduler_tests::{knobs, Run, FIRST_COPIES};
use crate::fake::{AnswerSlot, Asked, Fake, SentRequest, PAGE};
use crate::{BatchScheduler, Clients};
use crate::policies_for_tests::Order;
use coral_server_scheduling_policy::Knobs;
use coral_runtime_requests::PlanLimits;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Duration;

/// The loads, by name.
const PLAYS: [(&str, &str); 1] = [(
    "h100-deepseek4",
    include_str!("../../../tests/fixtures/recorded-loads/h100-deepseek4.tsv"),
)];

/// One question: how many tokens of its prompt the cache has, the length of its prompt, the batches
/// that its answer takes, and the microseconds until its chat asks again.
#[derive(Clone, Copy)]
struct Question {
    found: u32,
    prompt: u32,
    steps: u32,
    pause: u64,
}

/// What a load took, or was predicted to take, in seconds: the whole of it, a whole answer on
/// average, a first token on average, and the longest wait for a first token.
#[derive(Clone, Copy, Debug)]
struct Seconds {
    load: f64,
    whole: f64,
    first: f64,
    longest: f64,
}

/// A file of [`PLAYS`].
#[derive(Default)]
struct Recorded {
    requests: u16,
    order: Option<Order>,
    sizes: Vec<Option<PlanLimits>>,
    /// The milliseconds of a full batch of each size.
    full_ms: Vec<u64>,
    /// The microseconds of a batch that has answers, and those added by each answer.
    decode_us: [f64; 2],
    /// The microseconds of a batch that has prompt tokens, those added by each prompt token, and
    /// those added by each pair of a prompt token and a token before it.
    prefill_us: [f64; 3],
    /// Predictions: the number of users at once, whether answers get batches of their own beside
    /// prompts, and the times.
    foretold: Vec<(usize, bool, Seconds)>,
    /// The chats, by the number of users at once.
    chats: BTreeMap<usize, Vec<Vec<Question>>>,
}

/// The batch sizes of each load, and the milliseconds that a full batch of each takes.
pub(crate) fn sizes_of_plays() -> impl Iterator<Item = (&'static str, Vec<(PlanLimits, u64)>)> {
    PLAYS.iter().map(|(name, text)| {
        let play = Recorded::read(text);
        (
            *name,
            play.sizes.into_iter().flatten().zip(play.full_ms).collect(),
        )
    })
}

impl Recorded {
    fn read(text: &str) -> Self {
        let mut all = Recorded::default();
        let mut tokens_a_step = 1.0;
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let words: Vec<&str> = line.split('\t').collect();
            let number = |i: usize| -> f64 {
                words[i]
                    .parse()
                    .unwrap_or_else(|_| panic!("a number: {line}"))
            };
            let small = |i: usize| -> u32 {
                words[i]
                    .parse()
                    .unwrap_or_else(|_| panic!("a small number: {line}"))
            };
            match words[0] {
                "requests" => all.requests = small(1).try_into().expect("so many at once"),
                "order" => {
                    let max_wait = Duration::from_secs(small(2).into());
                    all.order = Some(Order {
                        beyond: small(1) as usize,
                        short: None,
                        max_wait,
                        turns: false,
                        rides: 0,
                    });
                }
                "size" => {
                    all.sizes.push(Some(PlanLimits {
                        max_requests: small(1).into(),
                        max_steps: small(2).into(),
                        takes_silent_steps: true,
                        max_proposed_tokens: small(3).into(),
                        takes_prompts: true,
                        takes_answers: true,
                    }));
                    all.full_ms.push(small(4).into());
                }
                "decode_us" => all.decode_us = [number(1), number(2)],
                "prefill_us" => all.prefill_us = [number(1), number(2), number(3)],
                "tokens_a_step" => tokens_a_step = number(1),
                "foretold" => {
                    let says = Seconds {
                        load: number(3),
                        whole: number(4),
                        first: number(5),
                        longest: number(6),
                    };
                    all.foretold
                        .push((small(1) as usize, words[2] == "yes", says));
                }
                "ask" => {
                    let chats = all.chats.entry(small(1) as usize).or_default();
                    if small(2) as usize == chats.len() {
                        chats.push(vec![]);
                    }
                    let steps = (number(5) / tokens_a_step).ceil() as u32;
                    let pause = u64::from(small(6)) * 1_000;
                    chats[small(2) as usize].push(Question {
                        found: small(3),
                        prompt: small(4),
                        steps,
                        pause,
                    });
                }
                other => panic!("nobody reads {other}"),
            }
        }
        all
    }

    /// The microseconds of a batch. `found` is how many tokens of a request's prompt the cache had.
    fn took(&self, batch: &[SentRequest], found: impl Fn(u64) -> u32) -> u64 {
        let decoding = batch.iter().filter(|r| !r.prefill).count() as f64;
        let [answers, each] = self.decode_us;
        let decode = if decoding > 0.0 {
            answers + each * decoding
        } else {
            0.0
        };
        let [prompts, token, behind] = self.prefill_us;
        let prefill = batch.iter().filter(|r| r.prefill).map(|r| {
            let (n, at) = (
                f64::from(r.tokens),
                f64::from(found(r.request)) + f64::from(r.from),
            );
            n * token + behind * n * (at + n / 2.0)
        });
        let read = if batch.iter().any(|r| r.prefill) {
            prompts + prefill.sum::<f64>()
        } else {
            0.0
        };
        (decode + read) as u64
    }

    /// Runs the load for `users` users, with or without batches of answers alone beside prompts.
    /// `long`: from the start one more user is there, whose answer is longer than the whole load.
    /// That user is in none of the numbers.
    fn play(&self, users: usize, answers_beside: bool, long: bool) -> Seconds {
        let widest = self
            .sizes
            .iter()
            .flatten()
            .map(|p| p.max_steps)
            .max()
            .expect("a size");
        let k = Knobs {
            chunk: widest as u32,
            places: 1 << 19,
            ..knobs((1 << 23) / PAGE)
        };
        let now = Arc::new(AtomicU64::new(0));
        let clock = || {
            let now = Arc::clone(&now);
            move || Duration::from_micros(now.load(Relaxed))
        };
        let scheduler = BatchScheduler::new(self.sizes.clone(), k, self.requests)
            .expect("the sizes take prompts");
        let scheduler = scheduler.paced_by(clock(), FIRST_COPIES).timing(clock());
        let order = self.order.expect("a load names its order");
        let t = scheduler.with_policy(Box::new(Order {
            turns: answers_beside,
            ..order
        }));
        let mut run = Run {
            s: Fake::new(k.pages),
            t,
            clients: Clients::default(),
            served: vec![],
        };
        let mut chats = self.chats[&users].clone();
        let all: usize = chats.iter().map(Vec::len).sum();
        // Who asks when: the time, the chat, and which of its questions. A chat that has ended
        // makes room for the next one.
        let mut coming: Vec<(u64, usize, usize)> = (0..users).map(|c| (0, c, 0)).collect();
        let mut next = users;
        let (last, endless) = (chats.len(), chats.len());
        if long {
            chats.push(vec![Question {
                found: 0,
                prompt: 1_000,
                steps: 100_000,
                pause: 0,
            }]);
            coming.push((0, endless, 0));
        }
        let mut asked: Vec<(AnswerSlot, u64, usize, usize)> = vec![];
        let mut served: BTreeMap<u64, (u64, usize, usize, Option<u64>)> = BTreeMap::new();
        let (mut whole, mut first) = (vec![], vec![]);
        let mut end = 0;
        while whole.len() < all {
            let t = now.load(Relaxed);
            coming.sort_unstable();
            let here = coming.partition_point(|c| c.0 <= t);
            for (at, chat, i) in coming.drain(..here) {
                let q = chats[chat][i];
                let slot = run.s.put(Asked {
                    tokens: q.prompt - q.found,
                    outputs: q.steps,
                    ..Asked::default()
                });
                asked.push((slot, at, chat, i));
            }
            if asked.is_empty() && served.is_empty() {
                now.store(coming.first().expect("somebody comes").0, Relaxed);
                continue;
            }
            let went = run.s.lock().sent_batches.len();
            run.schedule();
            for (slot, at, chat, i) in asked.drain(..) {
                let q = slot
                    .lock()
                    .expect("no panic held it")
                    .take()
                    .expect("it was let in")
                    .expect("it fits");
                served.insert(q, (at, chat, i, None));
            }
            // The tokens of the batch before are here at `t`: this iteration waited for it and sent
            // the next one.
            served.retain(|q, (at, chat, i, begun)| {
                let (tokens, ended) = run.s.read(*q);
                if begun.is_none() && !tokens.is_empty() {
                    *begun = Some(t);
                    first.extend((*chat != endless).then_some(t - *at));
                }
                if ended.is_some() {
                    if *chat == endless {
                        return false;
                    }
                    whole.push(t - *at);
                    end = t;
                    if *i + 1 < chats[*chat].len() {
                        coming.push((t + chats[*chat][*i].pause, *chat, *i + 1));
                    } else if next < last {
                        coming.push((t, next, 0));
                        next += 1;
                    }
                }
                ended.is_none()
            });
            let found = |q: u64| {
                served
                    .get(&q)
                    .map_or(0, |(_, chat, i, _)| chats[*chat][*i].found)
            };
            let step = run
                .s
                .lock()
                .sent_batches
                .get(went)
                .map(|batch| self.took(batch, found));
            now.fetch_add(step.unwrap_or(0), Relaxed);
        }
        assert_eq!(
            (first.len(), run.unserved()),
            (all, 0),
            "each question has its answer"
        );
        let mean = |t: &[u64]| t.iter().sum::<u64>() as f64 / t.len() as f64 / 1e6;
        Seconds {
            load: end as f64 / 1e6,
            whole: mean(&whole),
            first: mean(&first),
            longest: first.iter().max().copied().unwrap_or(0) as f64 / 1e6,
        }
    }
}

/// **The scheduler comes to what the model of the queue predicted**, within 6 %, with and without
/// batches of answers beside prompts: the seconds of the whole load, of a whole answer, of a first
/// token and of the longest wait for one. The answers of a recorded load may be short, and then an
/// order that reads no prompt while an answer goes on comes to nearly the same. The next test is
/// for that.
#[test]
fn the_load_of_a_play_takes_what_was_foretold() {
    let mut off = vec![];
    for (name, text) in PLAYS {
        let all = Recorded::read(text);
        assert!(!all.foretold.is_empty(), "{name}: nothing was foretold");
        for (users, beside, says) in &all.foretold {
            let p = all.play(*users, *beside, false);
            println!("PLAYED {name}, {users} users, answers beside prompts {beside}: {p:?}, foretold {says:?}");
            let each = [
                ("load", p.load, says.load),
                ("whole", p.whole, says.whole),
                ("first", p.first, says.first),
                ("longest", p.longest, says.longest),
            ];
            for (what, is, says) in each
                .into_iter()
                .filter(|(_, is, says)| (is / says - 1.0).abs() > 0.06)
            {
                off.push(format!(
                    "{name}, {users} users, {beside}: {what} {is:.2} s for {says:.2}"
                ));
            }
        }
    }
    assert!(off.is_empty(), "{off:?}");
}

/// **One user with a very long answer keeps nobody else waiting until it ends**: beside that user
/// the same load takes at most half as long again.
#[test]
fn a_very_long_answer_holds_up_nobody() {
    for (name, text) in PLAYS {
        let all = Recorded::read(text);
        for users in all.chats.keys().copied() {
            let (without, beside) = (all.play(users, true, false), all.play(users, true, true));
            println!("LONG {name}, {users} users: {beside:?}, without that user {without:?}");
            let held_up = beside.load > 1.5 * without.load || beside.whole > 1.5 * without.whole;
            assert!(!held_up, "{name}, {users} users: {beside:?}");
        }
    }
}
