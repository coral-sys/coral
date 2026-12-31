//! **Many chats and few units for their states**: the server's own scheduler over the session of
//! the small Qwen3.6, on the CPU backend. Requests come, wait for a slot, stop where a state is to
//! stay, go on from kept ones, end, and lose their clients, in an order that a fixed seed gives.
//! The store of states has room for the requests and for few states beside them, so states go while
//! others come.
//!
//! What it shows: each client hears the published tokens to a good end, and no record is refused. A
//! proof says that no wrong token goes out. None says that a request which nothing is wrong with is
//! not ended: this test asks it. Planted by hand: without `saved.note` in the store's `save`,
//! requests end as unserved in the first three.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::{late, table, written};
use crate::cpu_server::{open, Running};
use crate::seen::Event;
use crate::server::{How, Server, Shares};
use crate::session::{cases, tiny, Case, ROWS};
use coral_simulated_driver::device::KernelTable;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::token_step::TokenModel;
use coral_server_worker::{Executor, Clients, Scheduler};
use coral_test_plans::qwen36::{classes, kernels, model, plans_in, weights, TinyPart, PAGES, TABLE};
use coral_test_plans::made_up::Kernels;
use coral_runtime_requests::{
    EndWire, NamedTensorWire, ReqIdWire, RequestWire, ServerEndReason, StreamItemWire,
    SubmitErrorWire,
};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering;

/// The server that these tests run.
type Small = Server<Running<LmLibrary<Kernels>, LmRule>>;

/// The requests that the session lets in at once. [`ROWS`] of them run, and the others wait, each
/// with a unit of its own.
pub const LET_IN: u64 = TABLE.0 as u64;
/// The chats of a run, where the store need not be short.
const CHATS: usize = 70;
/// The pages of a pool that keeps the texts of all chats. In a smaller one the pages are short
/// before the states are: a page that goes takes the state after it along.
const MANY: u64 = 4 * PAGES;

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

/// A chat: a published prompt with some of its tokens, and the tokens that come next.
struct Chat {
    prompt: Vec<u32>,
    want: Vec<u32>,
    /// The tokens that it asks for.
    most: usize,
    /// The token that ends it, the last one of `want`.
    stop: Option<u32>,
    /// The turn of the loop in which its client leaves, counted from its coming, if it does.
    leaves: Option<usize>,
}

pub fn request(prompt: &[u32], most: usize, stop: Option<u32>) -> RequestWire {
    let u32s = |name: &str, words: &[u32]| NamedTensorWire {
        name: name.into(),
        data: coral_runtime_requests::tensor::of_u32s(words),
    };
    let mut params = vec![
        u32s("max_new", &[most as u32]),
        u32s("sampling", &[0, 0, 1f32.to_bits(), 0]),
    ];
    params.extend(stop.map(|w| u32s("stop", &[w])));
    RequestWire {
        inputs: vec![u32s("prompt", prompt)],
        params,
        rule: 0,
        label: 0,
    }
}

/// **The published texts, and each seven times more with another first token**, for which the model
/// says its tokens alone, in a store with room for all. A text keeps its last state alone, so the
/// store is short only if there are more texts than places beside the requests that run: 48, where
/// the largest store here has 33. With the six published ones no state ever went for another,
/// however many chats there were.
fn texts() -> Vec<Case> {
    let mut of = cases();
    tiny(|mut live| {
        for (case, by) in (0..6).flat_map(|case| (1..8).map(move |by| (case, by))) {
            let (mut prompt, tokens) = cases().remove(case);
            // The published prompts have tokens up to 30.
            prompt[0] = (prompt[0] + by) % 31;
            let mut alone = [live.admit(&prompt, tokens.len() as u32)];
            live.whole(&mut alone, 1).unwrap_or_else(|e| panic!("{e}"));
            let (tokens, good) = alone[0].heard();
            assert!(good, "{prompt:?}");
            of.push((prompt, tokens));
        }
        live.close();
    });
    of
}

/// A chat by `r`. `stops`: half of them end at a token that `stops` picks.
fn chat(of: &[Case], r: &mut Seeded, stops: Option<&mut Seeded>) -> Chat {
    let (prompt, tokens) = &of[r.below(of.len())];
    let told = r.below(tokens.len());
    let leaves = (r.below(6) == 0).then(|| r.below(25));
    let (mut want, most) = (tokens[told..].to_vec(), tokens.len() - told);
    let stop = stops.and_then(|s| (s.below(2) == 0).then(|| want[s.below(most)]));
    if let Some(end) = want.iter().position(|w| Some(*w) == stop) {
        want.truncate(end + 1);
    }
    Chat {
        prompt: [&prompt[..], &tokens[..told]].concat(),
        want,
        most,
        stop,
        leaves,
    }
}

/// What a run saw: the input rows that were asked for and those that kept states saved, and how
/// many kept states stayed and how many went. Of the requests that a token ended: how many had one
/// row more on its way, how many units those rows wrote that another request had later, and how
/// many requests came later that went on from a kept state after the same first tokens.
#[derive(Debug, Default)]
struct Saw {
    asked: u64,
    matched: u64,
    stayed: usize,
    went: usize,
    too_many: usize,
    taken: usize,
    after: usize,
}

/// The server of the whole model `m`, from its plans for `classes` with `pages` pages and a store
/// of `units` states, on the kernels of `table`.
fn server(
    m: &TokenModel,
    classes: &[BatchBucketWire],
    (pages, units): (u64, u64),
    table: fn() -> KernelTable,
) -> Small {
    let plans = plans_in(m, &kernels(classes), LET_IN, Some(units), pages).expect("plans");
    let stored = weights(TinyPart::Whole).expect("weights");
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let how = How {
        slots: LET_IN,
        width: 1,
        piece: None,
        prompt: m.prompt,
        drafts: false,
        shares: Shares::States,
        values: None,
    };
    open::<LmLibrary<Kernels>, LmRule, _, _>(&plans, &m.reference.data, &numbers, table, &how)
}

/// Serves `n` chats of the texts `of` by `seed`, with `pages` pages and a store of `units` states.
/// `stops`: half of them end at a token.
fn serve(of: &[Case], n: usize, (pages, units): (u64, u64), seed: u64, stops: bool) -> Saw {
    let m = model(TinyPart::Whole).expect("a model");
    let mut s = server(&m, &classes(ROWS), (pages, units), table);
    let (wakers, queue) = (Clients::default(), s.session.intake().expect("a queue"));

    let mut r = Seeded(seed);
    let mut ends = stops.then(|| Seeded(seed + 1000));
    let chats: Vec<Chat> = (0..n).map(|_| chat(of, &mut r, ends.as_mut())).collect();
    let _of_another_run = written();
    s.session.went = Some(0);
    let mut heard: Vec<(Vec<u32>, Option<EndWire>)> = (0..n).map(|_| (vec![], None)).collect();
    // The chat of each request, by its number: they are let in in the order in which they ask.
    let mut chat_of: BTreeMap<u64, usize> = BTreeMap::new();
    let mut asked = VecDeque::new();
    // Each with its chat and the turn in which it was let in.
    let mut streams = vec![];
    let mut served: Vec<ReqIdWire> = vec![];
    // Those that are still to ask, and those that were told that the server is busy: they ask
    // again.
    let mut to_ask: VecDeque<usize> = (0..n).collect();
    // The most that ask at once changes on the way, about as many as are let in: so the store has
    // room for a state or two at times, and for none at others.
    let mut most = 0;
    for turn in 0..20_000usize {
        if turn % 40 == 0 {
            most = LET_IN as usize - 4 + r.below(7);
        }
        while asked.len() + streams.len() < most && r.below(3) > 0 {
            let Some(c) = to_ask.pop_front() else { break };
            asked.push_back((
                c,
                queue.ask(request(&chats[c].prompt, chats[c].most, chats[c].stop)),
            ));
        }
        let new = s.session.admit_waiting().roots();
        let came: Vec<ReqIdWire> = new
            .iter()
            .map(|root| s.session.request_of(*root).expect("the root's request"))
            .collect();
        let mut names = came.iter();
        served.extend(&came);
        asked.retain_mut(|(c, answer)| match answer.take() {
            Some(Ok(stream)) => {
                chat_of.insert(names.next().expect("one that is let in").number, *c);
                streams.push((*c, turn, stream));
                false
            }
            Some(Err(SubmitErrorWire::Busy)) => {
                to_ask.push_back(*c);
                false
            }
            Some(Err(why)) => panic!("chat {c}: {why:?}"),
            None => true,
        });
        streams.retain(|(c, since, _)| chats[*c].leaves.is_none_or(|leaves| turn < since + leaves));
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
        if to_ask.is_empty() && asked.is_empty() && streams.is_empty() && served.is_empty() {
            break;
        }
    }
    let left = to_ask.len() + asked.len() + streams.len() + served.len();
    assert_eq!(
        left, 0,
        "{units} units, seed {seed}: some are still there behind the last turn"
    );
    let at = |c: usize| {
        format!(
            "{units} units, seed {seed}, chat {c} behind {:?}",
            chats[c].prompt
        )
    };
    for (c, Chat { want, leaves, .. }) in chats.iter().enumerate() {
        let (tokens, end) = &heard[c];
        match (end, leaves) {
            (Some(end), _) => assert_eq!((tokens, end), (want, &EndWire::Done), "{}", at(c)),
            (None, Some(_)) => assert!(want.starts_with(tokens), "{}: {tokens:?}", at(c)),
            (None, None) => panic!("{}: it never ended, behind {tokens:?}", at(c)),
        }
    }
    for event in &s.session.events {
        if let Event::Refused { why, rows } = event {
            panic!("{units} units, seed {seed}: a record is refused: {why:?}: {rows:#?}");
        }
    }
    let [too_many, taken, after] = rows_too_many(&s.session.events, &chats, &chat_of);
    let counts = Scheduler::counts(&s.scheduler).expect("it counts");
    let [refused, stayed] = s.session.holds;
    let went = s.session.went.expect("it is counted");
    println!("{refused} states found no place");
    Saw {
        asked: counts.prompt_tokens.load(Ordering::Relaxed),
        matched: counts.cached_prompt_tokens.load(Ordering::Relaxed),
        stayed,
        went,
        too_many,
        taken,
        after,
    }
}

/// Of the requests that ended with a row more on its way than tokens were asked for, since the next
/// record goes before the last token is judged: how many there are, how many of the units that
/// those rows wrote another request wrote later, and how many requests began later after a kept
/// state of tokens that such a one had.
fn rows_too_many(events: &[Event], chats: &[Chat], chat_of: &BTreeMap<u64, usize>) -> [usize; 3] {
    let units = written();
    // The rows of each request that took in a token of its own, its tokens, and where its last row
    // wrote.
    let (mut fed, mut told, mut last) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    let (mut record, mut over) = (0, BTreeMap::new());
    let (mut too_many, mut taken, mut after) = (0, 0, 0);
    let mut gone: Vec<&Chat> = vec![];
    for event in events {
        match event {
            Event::Sent { rows, .. } => {
                for (at, (q, row)) in rows.iter().enumerate() {
                    let unit = units[record][at];
                    taken += usize::from(over.remove(&unit).is_some());
                    let first = last.insert(*q, unit).is_none();
                    match row.input {
                        Some((lo, _)) if lo > 0 && first => {
                            let mine = &chats[chat_of[q]].prompt[..lo as usize];
                            after += usize::from(gone.iter().any(|c| c.prompt.starts_with(mine)));
                        }
                        Some(_) => {}
                        // It takes in the token before.
                        None => *fed.entry(*q).or_insert(0) += 1,
                    }
                }
                record += 1;
            }
            Event::Judged { request, ended, .. } => {
                let tokens = told.entry(*request).or_insert(0);
                *tokens += 1;
                // Each token but the last one was taken in by a row.
                if *ended == Some(EndWire::Done) && fed.get(request) == Some(tokens) {
                    too_many += 1;
                    over.insert(last[request], ());
                    gone.push(&chats[chat_of[request]]);
                }
            }
            _ => {}
        }
    }
    assert_eq!(record, units.len(), "a record's units");
    [too_many, taken, after]
}

/// A run in which kept states were read, and in which more of them stayed than the store has units
/// beside those of the requests that run. That alone does not show that one went for another, for a
/// text's earlier state goes with its next one; so the session is asked how many places are free
/// before each time that it makes room, and there were too few at times.
fn short(n: usize, units: u64, seed: u64) {
    let saw = serve(&texts(), n, (MANY, units), seed, false);
    println!("{units} units, seed {seed}: {saw:?}");
    assert!(
        0 < saw.matched && saw.matched < saw.asked && saw.stayed > 0,
        "no kept state was read: {saw:?}"
    );
    let beside = (units - 1 - ROWS) as usize;
    assert!(
        saw.stayed > beside && saw.went > 0,
        "the store has room for {beside} and was never short: {saw:?}"
    );
}

/// **Every chat hears its tokens to a good end, however short the store of states is.** Here with a
/// unit for each request that is let in and no more.
#[test]
fn a_store_with_a_unit_for_each_request() {
    short(120, LET_IN + 1, 1);
}

/// With one unit more.
#[test]
fn a_store_with_one_unit_more() {
    short(120, LET_IN + 2, 2);
}

/// With two more, by two seeds.
#[test]
fn a_store_with_room_for_one_state() {
    for seed in [3, 13] {
        short(120, LET_IN + 3, seed);
    }
}

/// With five more.
#[test]
fn a_store_with_room_for_four_states() {
    short(120, LET_IN + 6, 4);
}

/// **A request that a token ends leaves nothing of its last row to others**: that row went out
/// before the token was looked at, and wrote the request's state. Half of the chats end so, with a
/// unit for each request and one more. Others get those units later, or go on from kept states
/// behind the same tokens. Each hears its tokens.
#[test]
fn a_row_behind_a_stop_token_leaves_no_trace_in_a_state() {
    for (units, seed) in [(LET_IN + 1, 5), (LET_IN + 3, 6)] {
        let saw = serve(&cases(), CHATS, (PAGES, units), seed, true);
        println!("{units} units, seed {seed}, stop tokens: {saw:?}");
        assert!(
            saw.too_many > 0 && saw.taken > 0 && saw.after > 0,
            "no such row, so this asks nothing: {saw:?}"
        );
    }
}

/// Planted: what the last row of a request wrote is written once more when its unit is another
/// one's. Some client hears another token, so the test above would hear it.
#[test]
#[should_panic(expected = "units, seed 5, chat")]
fn a_state_that_is_written_too_late_is_heard() {
    let _none = late(true);
    let saw = serve(&cases(), CHATS, (PAGES, LET_IN + 1), 5, true);
    println!(
        "{} states written too late, and nobody heard it: {saw:?}",
        late(false)
    );
}
