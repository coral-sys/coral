//! **Many chats, few places for their states, and a draft model**: the server's own scheduler over
//! the small model with a kept state and a network ([`crate::turns`]), on the CPU. Requests come,
//! stop where a state is to stay, go on from kept ones, take draft tokens, end, and lose their
//! clients, in an order that a fixed seed gives. The store has a place for each request and for few
//! states beside them, so states go while others come.
//!
//! What it shows: each client hears the separate program's tokens to a good end, and no record is
//! refused. No proof says that a request which nothing is wrong with is not ended: this test asks
//! it.
//!
//! **A test run, not verified**: the declarations of its kernels are made up, and so is the kernel
//! of the state.
use crate::carried_drafter::often;
use crate::seen::Event;
use crate::server::Shares;
use crate::turns::{opened_with, prompts, request, seldom, Class, Talk, Turn};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_server_worker::{Executor, Clients, Scheduler};
use coral_test_plans::tiny::carried::{placement, SLOTS};
use coral_test_plans::tiny::drafter::PASSES;
use coral_test_plans::tiny::StoredTensor;
use coral_runtime_requests::{EndWire, ReqIdWire, ServerEndReason, StreamItemWire};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::LazyLock;

/// The requests that the session lets in at once: as many as the kernels' block table has rows.
const LET_IN: u64 = SLOTS;
/// The class in which sixteen requests take three draft tokens each, so draft tokens and a short
/// store meet: with one for more, the store would have places for all of them and never be short.
/// And the one that takes prompts, with room for a whole wave of them in a few records.
const CLASSES: [Class; 2] = [
    (
        BatchBucketWire {
            requests: LET_IN / 2,
            tokens: 2 * LET_IN,
        },
        PASSES,
        3,
    ),
    (
        BatchBucketWire {
            requests: LET_IN,
            tokens: 8 * LET_IN,
        },
        1,
        0,
    ),
];
/// The units that the store needs: one that is nobody's, one for each request, and one for each
/// state that the largest record leaves.
const LEAST: u64 = 1 + LET_IN + CLASSES[0].0.tokens;
/// Pages for all of them: a request has 16 at most.
const PAGES: u64 = 1 + 16 * LET_IN + 64;
/// The chats of a run: enough that the states they leave are more than the places for draft tokens,
/// which they share.
const CHATS: usize = 240;

/// The server, with `beside` units for states beside those that the store needs.
fn server(change: fn(&mut [StoredTensor]), beside: u64, shares: Shares) -> Talk {
    let at = Placement {
        recurrent_states: Some(LEAST + beside),
        pages: vec![PAGES],
        ..placement()
    };
    opened_with(change, &CLASSES, &at, shares)
}

/// Numbers from a seed.
struct Seeded(u64);

impl Seeded {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }
}

/// A turn of a chat with its tokens.
type Known = (Turn, Vec<u32>);

/// Turns of whose tokens the separate program is sure: chats of up to four, each behind the tokens
/// of the one before and two more, with 4 to 24 tokens told. Each prompt begins three chats: as it
/// is, and with two more tokens of two kinds.
fn known() -> Vec<Known> {
    let talk = server(seldom, 1, Shares::Nothing);
    let mut all = vec![];
    let begin = |more: u32| {
        prompts().into_iter().map(move |mut text| {
            text.extend([more, 4].into_iter().filter(|_| more > 0));
            text
        })
    };
    for (c, mut text) in [0, 9, 17].into_iter().flat_map(begin).enumerate() {
        for t in 0..4 {
            let turn = (text.clone(), 4 + (5 * c + 7 * t) % 21);
            let Some(tokens) = talk.tokens(&turn) else {
                break;
            };
            text.extend(tokens.iter().chain(&[(c % 31) as u32, 4]));
            all.push((turn, tokens));
        }
    }
    all
}

/// What a run saw.
#[derive(Debug, Default)]
struct Saw {
    /// The tokens of prompts that kept states saved.
    matched: u64,
    /// How many states stayed.
    stayed: usize,
    /// In how many records states that stay gave their place, since too few were free.
    gave_place: usize,
    /// The draft tokens that went into records, and those that stayed of requests that ran to their
    /// end.
    given: usize,
    kept: usize,
    /// The most requests in one record, and how many clients left.
    most: usize,
    left: usize,
}

/// Serves [`CHATS`] turns of `of` by `seed`, with `beside` units for states beside those that the
/// store needs. `shares`: what later requests find.
fn serve(
    of: &[Known],
    change: fn(&mut [StoredTensor]),
    beside: u64,
    seed: u64,
    shares: Shares,
) -> Saw {
    let mut talk = server(change, beside, shares);
    let s = &mut talk.server;
    s.session.went = Some(0);
    let (wakers, queue) = (Clients::default(), s.session.intake().expect("a queue"));
    let mut r = Seeded(seed);
    // Each with the turn of the loop in which its client leaves, counted from its coming, if it
    // does.
    let chats: Vec<(&Known, Option<usize>)> = (0..CHATS)
        .map(|_| {
            (
                &of[r.below(of.len())],
                (r.below(6) == 0).then(|| r.below(12)),
            )
        })
        .collect();
    let mut heard: Vec<(Vec<u32>, Option<EndWire>)> = (0..CHATS).map(|_| (vec![], None)).collect();
    // The chat of each request, by its number: they are let in in the order in which they ask.
    let (mut asked, mut in_order, mut of_request) =
        (VecDeque::new(), VecDeque::new(), BTreeMap::new());
    let mut streams = vec![];
    let mut served: Vec<ReqIdWire> = vec![];
    let (mut come, mut left) = (0, 0);
    // They come in waves: up to as many as the session has room for, or a few less, and none until
    // twelve are left. So prompts come while the store is short, and between two waves whole
    // records have draft tokens. Never more than there is room for: such a one is answered `Busy`
    // and does not wait.
    let (mut most, mut comes) = (LET_IN as usize, true);
    for turn in 0..20_000usize {
        let there = asked.len() + served.len();
        if there >= most {
            comes = false;
        } else if there <= 12 && !comes {
            (most, comes) = (LET_IN as usize - 6 + r.below(7), true);
        }
        while comes && come < CHATS && asked.len() + served.len() < most && r.below(12) > 0 {
            asked.push_back((come, queue.ask(request(&chats[come].0 .0))));
            in_order.push_back(come);
            come += 1;
        }
        let new = s.session.admit_waiting().roots();
        for root in &new {
            let q = s.session.request_of(*root).expect("the root's request");
            of_request.insert(q.number, in_order.pop_front().expect("one that asked"));
            served.push(q);
        }
        asked.retain_mut(|(c, answer)| match answer.take() {
            Some(stream) => {
                streams.push((*c, turn, stream.expect("it is let in")));
                false
            }
            None => true,
        });
        let there = streams.len();
        streams.retain(|(c, since, _)| chats[*c].1.is_none_or(|leaves| turn < since + leaves));
        left += there - streams.len();
        let (on, gone): (Vec<_>, Vec<_>) = served.drain(..).partition(|q| s.session.is_live(*q));
        for q in &gone {
            let _nobody_sleeps = s.session.end_request(*q, ServerEndReason::Cancelled);
        }
        served = on;
        let _next = s
            .scheduler
            .schedule(&mut s.session, &wakers, new, &gone)
            .expect("the session goes on");
        streams.retain_mut(|(c, _, stream)| {
            while let Some(x) = stream.try_next() {
                match x {
                    StreamItemWire::Chunk(x) => {
                        let tokens = coral_runtime_requests::tensor::words(&x.data).expect("words");
                        heard[*c]
                            .0
                            .extend(tokens.map(|w| u32::try_from(w).expect("a word")));
                    }
                    StreamItemWire::End(e) => heard[*c].1 = Some(e),
                }
            }
            heard[*c].1.is_none()
        });
        if come == CHATS && asked.is_empty() && streams.is_empty() && served.is_empty() {
            break;
        }
    }
    for (c, (((turn, want), leaves), (tokens, end))) in chats.iter().zip(&heard).enumerate() {
        let at =
            || format!("{beside} units beside, seed {seed}, chat {c}: {turn:?}, leaves {leaves:?}");
        match (end, leaves) {
            (Some(end), _) => assert_eq!((tokens, end), (want, &EndWire::Done), "{}", at()),
            (None, Some(_)) => assert!(want.starts_with(tokens), "{}: {tokens:?}", at()),
            (None, None) => panic!("{}: it never ended, behind {tokens:?}", at()),
        }
    }
    // Each judged row brings one token beside the draft tokens that stay.
    let (mut judged, mut largest, mut given) = (vec![0; CHATS], 0, 0);
    for event in &s.session.events {
        match event {
            Event::Judged { request, .. } => judged[of_request[request]] += 1,
            Event::Sent { rows, .. } => {
                largest = largest.max(rows.len());
                given += rows
                    .iter()
                    .map(|(_, r)| r.draft_tokens.len())
                    .sum::<usize>();
            }
            Event::Refused { why, rows } => {
                panic!(
                    "{beside} units beside, seed {seed}: a record is refused: {why:?}: {rows:#?}"
                )
            }
            _ => {}
        }
    }
    let ended = heard
        .iter()
        .zip(&judged)
        .filter(|((_, end), _)| end.is_some());
    let kept = ended
        .map(|((tokens, _), judged)| tokens.len() - judged)
        .sum();
    let went = s.scheduler.went();
    println!("{went:?}");
    assert_eq!(went.undelivered, 0, "a word that reached nobody");
    let refused = |e: &&Event| matches!(e, Event::Passed { said: Err(_) });
    assert_eq!(
        s.session.events.iter().filter(refused).count(),
        0,
        "a pass was refused"
    );
    let n = Scheduler::counts(&s.scheduler).expect("it counts");
    // A client that leaves in the turn in which it is let in has no request any more when the turn
    // looks at it: that one is counted as unserved. No other is.
    let at_once = chats
        .iter()
        .filter(|(_, leaves)| *leaves == Some(0))
        .count() as u64;
    assert_eq!(
        n.unserved.load(Ordering::Relaxed),
        at_once,
        "{beside} units beside, seed {seed}: unserved"
    );
    let [_, stayed] = s.session.holds;
    let gave_place = s.session.went.unwrap_or(0);
    Saw {
        matched: n.cached_prompt_tokens.load(Ordering::Relaxed),
        stayed,
        gave_place,
        given,
        kept,
        most: largest,
        left,
    }
}

/// The turns, made once for the tests of this file.
static KNOWN: LazyLock<Vec<Known>> = LazyLock::new(known);

/// Runs with room for one state beside those that the store needs, for three and for ten. Gives the
/// draft tokens that stayed.
fn over_short_stores(change: fn(&mut [StoredTensor]), seed: u64) -> usize {
    let long = KNOWN.iter().filter(|(turn, _)| turn.0.len() > 8).count();
    println!(
        "{} turns, {long} of them behind two pages and more",
        KNOWN.len()
    );
    assert!(KNOWN.len() > 40 && long > 30);
    let mut kept = 0;
    let all = [1, 3, 10].map(|beside| {
        let saw = serve(&KNOWN, change, beside, seed + 10 * beside, Shares::States);
        println!("{beside} units beside: {saw:?}");
        saw
    });
    for saw in all {
        assert!(
            saw.matched > 0 && saw.stayed > 0,
            "no kept state was read: {saw:?}"
        );
        assert!(
            saw.given > 300 && saw.left > 0 && saw.most > LET_IN as usize / 2,
            "{saw:?}"
        );
        // Without a host's memory the one used the longest ago goes, for draft tokens too.
        assert!(
            saw.gave_place > 10,
            "the store was never short, so this asks nothing: {saw:?}"
        );
        kept += saw.kept;
    }
    kept
}

/// **Every chat hears its tokens to a good end, however short the store of states is**, with a
/// network that is seldom right: nearly each record has draft tokens that are rejected.
#[test]
fn many_chats_with_few_places_hear_their_words_beside_mismatched_drafts() {
    over_short_stores(seldom, 1);
}

/// The same with a network that is often right: requests go on by several tokens at once.
#[test]
fn many_chats_with_few_places_hear_their_words_beside_matching_drafts() {
    assert!(over_short_stores(often, 2) > 0, "no draft token stayed");
}

/// **The same where nothing is shared**, with room for one state beside those that the store needs:
/// 240 chats, some of whose clients leave while their draft tokens are on the way.
#[test]
fn many_chats_that_share_nothing_hear_their_tokens() {
    for (change, seed) in [(seldom as fn(&mut [StoredTensor]), 11), (often, 12)] {
        let saw = serve(&KNOWN, change, 1, seed, Shares::Nothing);
        println!("{saw:?}");
        assert!(
            saw.given > 300 && saw.left > 0 && saw.most > LET_IN as usize / 2 && saw.matched == 0,
            "{saw:?}"
        );
    }
}
