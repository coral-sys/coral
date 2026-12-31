//! **A chat of two turns on a server with everything on**, on the CPU: a model that keeps a state
//! for each request, a draft model, and the prefix cache. The second turn goes on from the state
//! that the first one left, takes draft tokens, and says the reference's tokens. Each token and
//! each draft token is held against a separate program.
//!
//! What the network keeps for the last token of a shared page is made without the token behind it,
//! since another request may have another token there:
//! [`texts_that_part_at_a_pages_end_have_draft_tokens_of_their_own`] holds such texts' draft tokens
//! against the separate program, whose network saw the one text alone.
//!
//! **A test run, not verified**: the declarations of its kernels are made up, and so is the kernel
//! of the state.
use crate::carried::program::{catalog, table};
use crate::cpu_server::{open, Running};
use crate::carried_drafter::often;
use crate::drafter_serves::{Small, EIGHT, LARGE};
use crate::reference::{greedy_after, Row};
use crate::seen::Event;
use crate::server::{How, Server, Shares};
use crate::wide_rule::{with_steps, Wide, WideRule};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::token_step::PromptForm;
use coral_server_worker::{Executor, Clients, Scheduler};
use coral_plan_schema::planned::Placement;
use coral_test_plans::tiny::carried::{placement, PAGE_ROWS};
use coral_test_plans::tiny::carried_drafter::{both, Both};
use coral_test_plans::tiny::drafter::PASSES;
use coral_test_plans::tiny::{StoredTensor, CLIENTS};
use coral_runtime_requests::{EndWire, NamedTensorWire, RequestWire, ServerEndReason, StreamItemWire};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::atomic::Ordering;

/// The tokens that each turn is told.
const TOKENS: usize = 12;
/// The steps that the rule judges at once.
const WIDTH: u32 = 4;
/// The units of the store of states: those that the requests and a record need, and as many again
/// for states that stay.
const STATES: u64 = 130;
/// The class that takes prompts, with one pass behind it and no draft token, and the one for
/// requests that run.
const CLASSES: [Class; 2] = [(LARGE, 1, 0), (EIGHT, PASSES, 3)];

/// A server of the small model with a state and a network, and the separate program.
pub(crate) struct Talk {
    pub(crate) server: Server<Running<Wide, WideRule>>,
    model: Both,
    /// The numbers of the checkpoint, with which the program computes.
    all: Vec<Row>,
    /// What the program said of each turn: it computes a whole text for each token, so it is asked
    /// once.
    said: RefCell<BTreeMap<Turn, Option<Vec<u32>>>>,
}

/// A server whose network's tensors are changed by `change`, with the prefix cache, kept states and
/// draft tokens on.
fn opened(change: fn(&mut [StoredTensor])) -> Talk {
    opened_with(
        change,
        &CLASSES,
        &Placement {
            recurrent_states: Some(STATES),
            ..placement()
        },
        Shares::States,
    )
}

/// A class of records, with the passes behind it and the most draft tokens in a row of it.
pub(crate) type Class = (BatchBucketWire, u64, u64);

/// The same with the plans of `classes`, of which those without draft tokens take prompts, at the
/// place `at`. `shares`: what later requests find.
pub(crate) fn opened_with(
    change: fn(&mut [StoredTensor]),
    classes: &[Class],
    at: &Placement,
    shares: Shares,
) -> Talk {
    let mut model = both().expect("the model and its network");
    change(&mut model.stored);
    let width = NonZeroU64::new(WIDTH.into()).expect("some steps");
    let of = |f: fn(&Class) -> u64| classes.iter().map(f).collect::<Vec<_>>();
    let (after, draft_tokens) = (of(|c| c.1), of(|c| c.2));
    let classes: Vec<_> = classes.iter().map(|c| c.0).collect();
    let mut plans = model
        .plans_at(&catalog(&classes), &after, width, at)
        .expect("plans");
    for (q, plan) in plans.plans.iter_mut().enumerate().take(classes.len()) {
        (plan.draft_tokens, plan.takes_prompts) = (draft_tokens[q], draft_tokens[q] == 0);
    }
    let mut data = model.model.reference.data.clone();
    for rows in [&mut plans.deployment.policy.decode, &mut data.decode] {
        with_steps(&mut rows[0].attributes);
    }
    let numbers = |name: &str| {
        model
            .stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let how = How {
        slots: 32,
        width: WIDTH,
        piece: Some(16),
        prompt: PromptForm::Pieces,
        drafts: true,
        shares,
        values: None,
    };
    let server = open::<Wide, WideRule, _, _>(&plans, &data, &numbers, table, &how);
    let all = model
        .stored
        .iter()
        .map(|t| t.values.iter().map(|x| f64::from(*x)).collect())
        .collect();
    Talk {
        server,
        model,
        all,
        said: RefCell::default(),
    }
}

/// The tensors of the model without the convolution's, which stands after them.
const MODEL: usize = 22;
/// How far the program's best token has to lead the next one, for its tokens to be asked of a
/// server that computes with 32 bits.
const LEAD: f64 = 1e-3;

impl Talk {
    /// The separate program's tokens for a turn. `None`: it is not sure of them all, or the turn is
    /// longer than a request may be.
    pub(crate) fn tokens(&self, (prompt, tokens): &Turn) -> Option<Vec<u32>> {
        // The session counts the places of the draft tokens too that a record takes behind the last
        // token but one.
        if prompt.len() + tokens + WIDTH as usize - 2 > self.server.session.places() as usize {
            return None;
        }
        let asked = || {
            let all = greedy_after(&self.all[..MODEL], &self.all[MODEL], prompt, *tokens);
            all.iter()
                .all(|w| w.1 > LEAD)
                .then(|| all.iter().map(|w| w.0).collect())
        };
        self.said
            .borrow_mut()
            .entry((prompt.clone(), *tokens))
            .or_insert_with(asked)
            .clone()
    }

    /// Whether it is sure of all these turns' tokens.
    fn is_sure(&self, turns: &[Turn]) -> bool {
        turns.iter().all(|t| self.tokens(t).is_some())
    }
}

/// The network as its numbers are: seldom right, and its draft tokens go by all tokens before them,
/// so a mistake in what it keeps shows.
pub(crate) fn seldom(_: &mut [StoredTensor]) {}

/// A turn of a chat: its prompt, and how many tokens it wants.
pub(crate) type Turn = (Vec<u32>, usize);

/// What became of the turns that were served together.
#[derive(Debug, Default)]
struct Told {
    /// The tokens of each.
    tokens: Vec<Vec<u32>>,
    /// The tokens of their prompts that the cache had.
    hit: u64,
    /// The draft tokens that stayed.
    kept: usize,
    /// The draft tokens that were held against the separate program's.
    compared: usize,
    /// Those that differ: the turn, the token, the draft tokens, and the program's.
    differ: Vec<(usize, usize, Vec<u32>, Vec<u32>)>,
}

pub(crate) fn request((prompt, tokens): &Turn) -> RequestWire {
    let u32s = |name: &str, words: &[u32]| NamedTensorWire {
        name: name.into(),
        data: coral_runtime_requests::tensor::of_u32s(words),
    };
    let params = vec![
        u32s("max_new", &[*tokens as u32]),
        u32s("sampling", &[0, 0, 1f32.to_bits(), 0]),
    ];
    RequestWire {
        inputs: vec![u32s("prompt", prompt)],
        params,
        rule: 0,
        label: 0,
    }
}

/// What the clients of some turns heard: the tokens of each and its end, the turn of each request,
/// and the tokens of their prompts that the cache had.
type Heard = (Vec<(Vec<u32>, Option<EndWire>)>, BTreeMap<u64, usize>, u64);

/// Serves `turns` together to their ends, on a server that may have served others before.
fn heard(talk: &mut Talk, turns: &[Turn]) -> Heard {
    heard_from(talk, turns, &vec![0; turns.len()])
}

/// The same, and each comes to the loop in its turn number `at`.
fn heard_from(talk: &mut Talk, turns: &[Turn], at: &[usize]) -> Heard {
    let s = &mut talk.server;
    let counts = Scheduler::counts(&s.scheduler).expect("it counts");
    let had = || counts.cached_prompt_tokens.load(Ordering::Relaxed);
    let before = had();
    let (wakers, queue) = (Clients::default(), s.session.intake().expect("a queue"));
    let answers: Vec<_> = turns.iter().map(|t| queue.ask(request(t))).collect();
    let new = s.session.admit_waiting().roots();
    let mut streams = vec![];
    for (mut answer, (prompt, tokens)) in answers.into_iter().zip(turns) {
        match answer.take().expect("an answer") {
            Ok(stream) => streams.push(stream),
            Err(why) => panic!(
                "{} words and {tokens} more are not let in: {why:?}",
                prompt.len()
            ),
        }
    }
    let mut served: Vec<_> = new
        .iter()
        .map(|root| s.session.request_of(*root).expect("the root's request"))
        .collect();
    let of: BTreeMap<u64, usize> = served
        .iter()
        .enumerate()
        .map(|(t, q)| (q.number, t))
        .collect();
    let mut heard: Vec<(Vec<u32>, Option<EndWire>)> =
        turns.iter().map(|_| (vec![], None)).collect();
    for now in 0..500 {
        let (on, gone): (Vec<_>, Vec<_>) = served.drain(..).partition(|q| s.session.is_live(*q));
        for q in &gone {
            let _nobody_sleeps = s.session.end_request(*q, ServerEndReason::Cancelled);
        }
        served = on;
        let new: Vec<_> = new
            .iter()
            .zip(at)
            .filter(|(_, at)| **at == now)
            .map(|(root, _)| *root)
            .collect();
        let _next = s
            .scheduler
            .schedule(&mut s.session, &wakers, new, &gone)
            .expect("the session goes on");
        for (stream, heard) in streams.iter_mut().zip(&mut heard) {
            while let Some(x) = stream.try_next() {
                match x {
                    StreamItemWire::Chunk(x) => {
                        let tokens = coral_runtime_requests::tensor::words(&x.data).expect("words");
                        heard
                            .0
                            .extend(tokens.map(|w| u32::try_from(w).expect("a word")));
                    }
                    StreamItemWire::End(e) => heard.1 = Some(e),
                }
            }
        }
        if heard.iter().all(|h| h.1.is_some()) && served.is_empty() {
            break;
        }
    }
    let hit = had() - before;
    (heard, of, hit)
}

/// The same, each token and each draft token held against the separate program.
fn told(talk: &mut Talk, turns: &[Turn]) -> Told {
    let right: Vec<_> = turns
        .iter()
        .map(|t| talk.tokens(t).expect("a turn whose words are sure"))
        .collect();
    let from = talk.server.session.events.len();
    let (heard, of, hit) = heard(talk, turns);
    let Talk {
        server: s,
        model,
        all,
        ..
    } = talk;
    for ((prompt, _), (heard, right)) in turns.iter().zip(heard.iter().zip(right)) {
        assert_eq!(
            *heard,
            (right, Some(EndWire::Done)),
            "the words of {prompt:?}"
        );
    }
    let mut out = Told {
        hit,
        tokens: heard.into_iter().map(|h| h.0).collect(),
        ..Told::default()
    };
    // Each turn's draft tokens on the way, and how many tokens it was told.
    let mut now: Vec<(Vec<u32>, usize)> = vec![(vec![], 0); turns.len()];
    for event in &s.session.events[from..] {
        match event {
            Event::Sent { rows, .. } => {
                for (q, asked) in rows {
                    let t = of[q];
                    now[t].0.clone_from(&asked.draft_tokens);
                    if asked.input.is_some() || asked.draft_tokens.is_empty() {
                        continue;
                    }
                    let sure =
                        model.sure(all, &[&turns[t].0[..], &out.tokens[t][..now[t].1]].concat());
                    let n = sure.len().min(asked.draft_tokens.len());
                    out.compared += n;
                    if asked.draft_tokens[..n] != sure[..n] {
                        out.differ
                            .push((t, now[t].1, asked.draft_tokens.clone(), sure));
                    }
                }
            }
            Event::Judged { request, .. } => {
                let (draft_tokens, told) = &mut now[of[request]];
                let kept = draft_tokens
                    .iter()
                    .zip(&out.tokens[of[request]][*told..])
                    .take_while(|(g, w)| g == w)
                    .count();
                out.kept += kept;
                *told = (*told + kept + 1).min(turns[of[request]].1);
            }
            Event::Refused { why, rows } => panic!("a record is refused: {why:?}: {rows:#?}"),
            Event::Passed { .. } | Event::Left { .. } => {}
        }
    }
    out
}

/// The last whole page of a prompt that leaves a token of it to run: there its state stays.
fn state_at(prompt: &[u32]) -> usize {
    (prompt.len() - 1) / PAGE_ROWS as usize * PAGE_ROWS as usize
}

/// Prompts of more than one page, those of the clients and some more by a fixed rule, of 6 to 40
/// tokens.
pub(crate) fn prompts() -> Vec<Vec<u32>> {
    let made = (0..24u32).map(|k| {
        (0..6 + 3 * k % 35)
            .map(|i| (7 * i * i + 11 * k + 5 * i + i / 3) % 31)
            .collect()
    });
    CLIENTS
        .iter()
        .map(|c| c.prompt.to_vec())
        .chain(made)
        .filter(|p| state_at(p) > 0)
        .collect()
}

/// **The second turn of a chat goes on from the state of the first, takes draft tokens, and says
/// the reference's tokens**: its prompt is the first one with the tokens that it was told, and some
/// more. Every draft token of both turns is the separate program's, whose network saw the whole
/// chat.
#[test]
fn the_second_turn_goes_on_from_the_state_beside_mismatched_drafts() {
    second_turns(seldom);
}

/// The same with a network that is often right.
#[test]
fn the_second_turn_goes_on_from_the_state_beside_matching_drafts() {
    second_turns(often);
}

fn second_turns(change: fn(&mut [StoredTensor])) {
    let (mut chats, mut hit, mut kept, mut compared, mut unsure) = (0, 0, 0, 0, 0);
    let mut s = opened(change);
    for prompt in prompts() {
        let turn = (prompt.clone(), TOKENS);
        let next = s
            .tokens(&turn)
            .map(|tokens| ([&prompt[..], &tokens, &[3, 1, 4]].concat(), TOKENS));
        let Some(next) = next.filter(|t| s.is_sure(std::slice::from_ref(t))) else {
            unsure += 1;
            continue;
        };
        let first = told(&mut s, &[turn]);
        assert_eq!(
            (first.hit, &first.differ),
            (0, &vec![]),
            "nobody was here before"
        );
        let second = told(&mut s, &[next]);
        assert_eq!(
            (second.hit, &second.differ),
            (state_at(&prompt) as u64, &vec![]),
            "after {prompt:?}"
        );
        hit += second.hit;
        kept += second.kept;
        compared += second.compared;
        chats += 1;
    }
    println!(
        "second turns of {chats} chats: {hit} words of prompts found, {kept} draft tokens stayed, {compared} compared; {unsure} chats left out, whose words the program is not sure of"
    );
    assert!(chats >= 8 && hit > 0 && kept > 0 && compared > 0);
}

/// **Several chats side by side**: each second turn finds its own first one, whoever runs beside
/// it.
#[test]
fn chats_side_by_side_go_on_from_their_own_states() {
    let mut s = opened(seldom);
    let mut turns: Vec<Turn> = prompts()
        .into_iter()
        .map(|p| (p, TOKENS))
        .filter(|t| s.is_sure(std::slice::from_ref(t)))
        .take(6)
        .collect();
    let (mut found, mut rounds) = (0, 0);
    for round in 0..3 {
        let round_of = told(&mut s, &turns);
        assert_eq!(round_of.differ, vec![], "round {round}");
        println!(
            "round {round} of {} chats: {} words found",
            turns.len(),
            round_of.hit
        );
        found += round_of.hit;
        rounds += 1;
        for (t, tokens) in turns.iter_mut().zip(&round_of.tokens) {
            t.0.extend(tokens.iter().chain(&[round, 2]));
        }
        // Whose next tokens nobody is sure of leaves.
        turns.retain(|t| s.is_sure(std::slice::from_ref(t)));
        if turns.len() < 2 {
            break;
        }
    }
    println!("side by side: {rounds} rounds, {found} words of prompts found");
    assert!(found > 0 && rounds > 1);
}

/// So many places for states beside those that the request slots and a record need.
const PLACES: u64 = 28;

/// Whether a chat was told the separate program's tokens, or the program is not sure of them.
fn right(s: &Talk, turn: &Turn, told: &[u32]) -> bool {
    s.tokens(turn).is_none_or(|tokens| tokens == told)
}

/// Chats of four rounds, one after another round by round, each with some tokens of its own after
/// what it was told: what is found of their prompts, in percent.
fn found_of_chats(chats: u32) -> f64 {
    let store = 1 + 32 + EIGHT.tokens + PLACES;
    let at = Placement {
        recurrent_states: Some(store),
        pages: vec![1_001],
        ..placement()
    };
    let mut s = opened_with(seldom, &CLASSES, &at, Shares::States);
    let mut texts: Vec<Vec<u32>> = (0..chats)
        .map(|c| {
            (0..9 + c % 5)
                .map(|i| (7 * i * i + 11 * c + 5 * i + c / 31) % 31)
                .collect()
        })
        .collect();
    let (mut asked, mut found) = (0, 0);
    for round in 0..4 {
        for (c, text) in (0..).zip(&mut texts) {
            let turn = (text.clone(), 5);
            let (mut told, _, hit) = heard(&mut s, std::slice::from_ref(&turn));
            let (tokens, end) = told.pop().expect("one client");
            assert_eq!(
                (tokens.len(), end),
                (5, Some(EndWire::Done)),
                "chat {c}, round {round}"
            );
            assert!(
                right(&s, &turn, &tokens),
                "chat {c}, round {round}: {tokens:?}"
            );
            (asked, found) = (asked + text.len() as u64, found + hit);
            text.extend(tokens);
            text.extend([(c + round) % 31, (3 * c + 1) % 31, 7]);
        }
    }
    100.0 * found as f64 / asked as f64
}

/// **The state of a chat's last question stays until the next one leaves its own**, and with no
/// place left the one goes that was used the longest ago. Twelve, twenty-four and thirty-six chats,
/// one after another, over places for twenty-eight beside a unit for each request slot. The
/// thirty-one empty request slots lend theirs. So more than half of their words is found, however
/// many they are.
#[test]
fn chats_over_few_places_find_their_tokens() {
    for (chats, least) in [(12, 54.0), (24, 53.5), (36, 52.5)] {
        let found = found_of_chats(chats);
        println!("{chats} chats, {PLACES} places: {found:.1} of 100 words found");
        assert!(
            found >= least,
            "{chats} chats: {found:.1} of 100 words found, and {least} is the least"
        );
    }
}

/// **Chats that come back together find their own states, though every place is taken and theirs
/// were used the longest ago**: whoever gets a request slot first takes the place of a state that
/// nobody was told of. Thirty chats fill the places that thirty-one empty request slots leave, then
/// the first four ask again at once.
#[test]
fn those_who_come_back_together_find_their_states() {
    let at = Placement {
        recurrent_states: Some(1 + 32 + EIGHT.tokens),
        pages: vec![1_001],
        ..placement()
    };
    let mut s = opened_with(seldom, &CLASSES, &at, Shares::States);
    let first: Vec<Turn> = (0..30u32)
        .map(|c| {
            (
                (0..9 + c % 5)
                    .map(|i| (5 * i * i + c + i / 3) % 31)
                    .collect(),
                5,
            )
        })
        .collect();
    let mut next: Vec<Turn> = vec![];
    for turn in &first {
        let (told, _, _) = heard(&mut s, std::slice::from_ref(turn));
        next.push(([&turn.0[..], &told[0].0, &[3, 1, 4]].concat(), 5));
    }
    let (told, _, hit) = heard(&mut s, &next[..4]);
    assert!(
        told.iter()
            .all(|t| t.0.len() == 5 && t.1 == Some(EndWire::Done)),
        "{told:?}"
    );
    assert!(
        next.iter()
            .zip(&told)
            .all(|(turn, t)| right(&s, turn, &t.0)),
        "{told:?}"
    );
    let all: usize = first[..4].iter().map(|t| state_at(&t.0)).sum();
    assert_eq!(
        hit, all as u64,
        "words found by the chats that came back together"
    );
}

/// **Chats that begin with the same tokens and ask at once find their own states again**: eight of
/// them, with three pages in common, for four rounds. The first one runs the beginning for all.
#[test]
fn chats_with_one_beginning_find_their_own_states() {
    let at = Placement {
        recurrent_states: Some(1 + 32 + EIGHT.tokens + 48),
        pages: vec![1_001],
        ..placement()
    };
    let mut s = opened_with(seldom, &CLASSES, &at, Shares::States);
    let mut texts: Vec<Vec<u32>> = (0..8u32)
        .map(|c| {
            (0..12)
                .map(|i| (3 * i * i + 2) % 31)
                .chain([c, 30 - c, 2 * c + 1])
                .collect()
        })
        .collect();
    let mut hits = vec![];
    for round in 0..4 {
        let turns: Vec<Turn> = texts.iter().map(|t| (t.clone(), 5)).collect();
        let (told, _, hit) = heard(&mut s, &turns);
        hits.push(hit);
        for (((c, text), (tokens, end)), turn) in (0..).zip(&mut texts).zip(told).zip(&turns) {
            assert_eq!(
                (tokens.len(), end),
                (5, Some(EndWire::Done)),
                "chat {c}, round {round}"
            );
            assert!(
                right(&s, turn, &tokens),
                "chat {c}, round {round}: {tokens:?}"
            );
            text.extend(tokens);
            text.extend([(c + round) % 31, 7, 9]);
        }
    }
    println!("words found in each round of eight chats with one beginning: {hits:?}");
    // In the first round seven find the beginning, or run it beside the first one. After it each
    // finds its own tokens.
    assert!(
        hits[1] >= 96 && hits[2] >= 160 && hits[3] >= 224,
        "{hits:?}"
    );
}

/// **Who comes when somebody with the same beginning is past it already finds a state there, and
/// later its own**: the pages of who came first make way for its own up to where the texts part,
/// for a page goes into the cache only after the request slot's own one before it. Who came first
/// reads on, says the same tokens, and begins there at the least with its next question; so does a
/// third one. Of three pages in common and of eight, which take several records; and the second one
/// comes when the first one's tokens are in, or while its first record runs.
#[test]
fn who_comes_later_with_the_same_beginning_finds_its_own_state() {
    for (common, later) in [(12, 5), (32, 5), (12, 1), (32, 1)] {
        let begin: Vec<u32> = (0..common)
            .map(|i| (3 * i * i + 2 * i + i / 5) % 31)
            .collect();
        let text = |c: u32| -> Vec<u32> {
            begin
                .iter()
                .copied()
                .chain((0..6 + c).map(|i| (7 * i * i + 13 * c + i + 5) % 31))
                .collect()
        };
        let mut s = opened(seldom);
        let two = [text(1), text(2)].map(|t| (t, TOKENS));
        let (told, _, _) = heard_from(&mut s, &two, &[0, later]);
        let three = (text(3), TOKENS);
        let (third, _, at_third) = heard(&mut s, std::slice::from_ref(&three));
        let (mut turns, mut tokens, mut hits) = (
            [&two[..], &[three]].concat(),
            [told, third].concat(),
            vec![at_third],
        );
        for c in [1, 0] {
            let next = ([&two[c].0[..], &tokens[c].0, &[c as u32, 1, 4]].concat(), 5);
            let (told, _, hit) = heard(&mut s, std::slice::from_ref(&next));
            turns.push(next);
            hits.push(hit);
            tokens.extend(told);
        }
        for (turn, (told, end)) in turns.iter().zip(&tokens) {
            assert_eq!(
                *end,
                Some(EndWire::Done),
                "{common} in common, {later} turns later"
            );
            assert!(
                right(&s, turn, told),
                "{common} in common, {later} turns later: {told:?} behind {:?}",
                turn.0
            );
        }
        println!("{common} words in common, {later} turns later: the third one, the second and the first again find {hits:?}");
        let least = [common.into(), state_at(&text(2)) as u64, common.into()];
        assert!(
            hits.iter().zip(least).all(|(found, least)| *found >= least),
            "{common}, {later}: {hits:?}"
        );
    }
}

/// **Two texts that part where a page ends share it, and nothing of the one stands in it for the
/// other**: the network's row at that page's last place is told no token behind it, so the second
/// text has the separate program's draft tokens, whose network saw that text alone.
#[test]
fn texts_that_part_at_a_pages_end_have_draft_tokens_of_their_own() {
    let (mut differ, mut asked, mut unsure, mut compared) = (0, 0, 0, 0);
    let mut s = opened(seldom);
    for prompt in prompts().into_iter().take(12) {
        let at = state_at(&prompt);
        for other in (0..31).filter(|w| *w != prompt[at]).step_by(7) {
            let (first, second) = (
                (prompt.clone(), 2),
                ([&prompt[..at], &[other, 5]].concat(), TOKENS),
            );
            if !s.is_sure(&[first.clone(), second.clone()]) {
                unsure += 1;
                continue;
            }
            assert_eq!(told(&mut s, &[first]).differ, vec![]);
            let second = told(&mut s, &[second]);
            assert_eq!(second.hit, at as u64);
            compared += second.compared;
            differ += usize::from(!second.differ.is_empty());
            asked += 1;
        }
    }
    println!(
        "{differ} of {asked} texts had another draft token, {compared} compared; {unsure} left out"
    );
    assert!(
        asked > 0 && compared > 0 && differ == 0,
        "{differ} of {asked} texts have draft tokens of the other's row"
    );
}

/// **A prompt without its passes leaves nothing to others**: the network's rows of its pages hold
/// what was there before. The next turn runs its whole prompt, and its draft tokens are the
/// separate program's.
#[test]
fn a_prompt_without_its_passes_is_found_by_nobody() {
    let mut asked = 0;
    let mut s = opened(seldom);
    for prompt in prompts() {
        // Somebody's rows lie in the pages first.
        let (before, turn) = (
            (prompt.iter().map(|w| 30 - w % 31).collect(), TOKENS),
            (prompt.clone(), TOKENS),
        );
        let Some(tokens) = s.tokens(&turn) else {
            continue;
        };
        let next = ([&prompt[..], &tokens].concat(), TOKENS);
        if !s.is_sure(&[before.clone(), next.clone()]) {
            continue;
        }
        told(&mut s, &[before]);
        s.server.session.no_pass = usize::MAX;
        let first = told(&mut s, &[turn]);
        assert_eq!((first.kept, first.compared), (0, 0), "no pass went");
        s.server.session.no_pass = 0;
        let second = told(&mut s, &[next]);
        assert_eq!((second.hit, second.differ), (0, vec![]));
        asked += 1;
    }
    println!("{asked} prompts without their passes");
    assert!(asked >= 4);
}
