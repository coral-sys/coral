//! **The tiny Gemma 3 by request slots, on the CPU backend**: the server's scheduler drives the
//! session, with the pages that the request slots have, which the prefix cache shares. As served,
//! the layers behind a window have a store of their own, whose old pages leave a request while it
//! runs. The tokens are those that the published code says
//! ([`published`](coral_test_plans::authors::published)).
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::table;
use crate::cpu_server::open;
use crate::server::{How, Shares};
use coral_server_scheduling_policy::{WindowPoolSizing, Window};
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_planner_lm::plan::Plans;
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::token_step::PromptForm;
use coral_server_worker::{Executor, Clients, Scheduler, BatchExecutor};
use coral_test_plans::authors::gemma3::{model, weights};
use coral_test_plans::made_up::Kernels;
use coral_test_plans::authors::published::{gemma3, Published};
use coral_test_plans::gemma3::{build_paged_with, CLASSES, PAGES, PAGE_ROWS, TABLE};
use coral_runtime_requests::{
    EndWire, NamedTensorWire, ReqIdWire, RequestSlot, RequestWire, ServerEndReason, StoreIdWire,
    StreamItemWire,
};
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

/// The clients, who ask for the published prompts one after the other. So many come at once that
/// most of them wait for a request slot: the largest class holds four.
const CLIENTS: usize = 18;
/// This many come in the first turn, and one in each second turn after it.
const AT_ONCE: usize = 9;
/// This one leaves once it has heard three tokens.
const LEAVES: usize = 5;

fn request(prompt: &[u32], tokens: usize) -> RequestWire {
    let u32s = |name: &str, words: &[u32]| NamedTensorWire {
        name: name.into(),
        data: coral_runtime_requests::tensor::of_u32s(words),
    };
    let params = vec![
        u32s("max_new", &[tokens as u32]),
        u32s("sampling", &[0, 0, 1f32.to_bits(), 0]),
    ];
    RequestWire {
        inputs: vec![u32s("prompt", prompt)],
        params,
        rule: 0,
        label: 0,
    }
}

/// The plans, the model as they read it, and the pages of the sliding-window store: those that four
/// request slots may cost, and `kept` beside them.
fn made(kept: u32) -> (Plans, ModelWire, Window) {
    let (steps, cells) = (3, PAGE_ROWS as u32);
    let most = CLASSES
        .iter()
        .map(|c| c.tokens as u32)
        .max()
        .expect("a class");
    let load = WindowPoolSizing {
        request_slots: 4,
        places: TABLE.1 as u32 * cells,
        ahead: 1,
        batches: 1,
        steps: most,
        kept,
    };
    let window = Window::sized(steps, cells, load);
    let plans = build_paged_with([PAGES, window.pages.into()], |_| ())
        .expect("plans")
        .built;
    (plans, model().expect("a model").data, window)
}

/// What the clients of a run heard, each its tokens and its end, and what the turn counted.
struct Heard {
    all: Vec<(Vec<u32>, Option<EndWire>)>,
    found: u64,
    /// The most pages that a request slot had in the sliding-window store at the end of a turn, and
    /// how many a request slot is counted for when a request is let in, with those set apart for
    /// the prompt words of one record.
    near: (usize, usize),
    /// How many pages that the window has passed left requests that went on.
    left: u64,
}

impl Heard {
    /// **No request slot had more pages of the sliding-window store than it is counted for**, at
    /// the end of any turn.
    fn holds_what_is_counted(&self) {
        let (most, counted) = self.near;
        assert!(
            most <= counted,
            "a request slot had {most} pages behind the window, and {counted} are counted"
        );
        assert!(self.left > 0, "no page left");
    }
}

/// Serves so many `clients`, who ask for `all`, one after the other and from the start again, and
/// gives what each heard. `kept`: as in [`made`].
fn run(shares: Shares, kept: u32, all: &[Published], clients: usize) -> Heard {
    let stored = weights().expect("weights");
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let (plans, model, window) = made(kept);
    let slots = TABLE.0 as u64;
    let how = How {
        slots,
        width: 1,
        piece: None,
        prompt: PromptForm::Pieces,
        drafts: false,
        shares,
        values: None,
    };
    let mut s = open::<LmLibrary<Kernels>, LmRule, _, _>(&plans, &model, &numbers, table, &how);
    let (wakers, queue) = (Clients::default(), s.session.intake().expect("a queue"));

    let of = |c: usize| &all[c % all.len()];
    let shape = s.session.shape().expect("it runs");
    let store = shape
        .stores
        .iter()
        .find(|x| x.window.is_some())
        .expect("a store behind a window")
        .store;
    let steps = CLASSES
        .iter()
        .map(|c| c.tokens as u32)
        .max()
        .expect("a class");
    let counted =
        (window.costs(TABLE.1 as u32 * PAGE_ROWS as u32, 1) + window.apart(steps, 1)) as usize;
    let mut near = 0;
    let comes = |c: usize| {
        if c < AT_ONCE {
            0
        } else {
            2 * (c - AT_ONCE) + 1
        }
    };
    let mut streams: Vec<_> = (0..clients).map(|_| None).collect();
    let mut heard: Vec<(Vec<u32>, Option<EndWire>)> =
        (0..clients).map(|_| (vec![], None)).collect();
    let mut served: Vec<ReqIdWire> = vec![];
    for turn in 0..2_000 {
        let come: Vec<usize> = (0..clients).filter(|c| comes(*c) == turn).collect();
        let answers: Vec<_> = come
            .iter()
            .map(|c| queue.ask(request(&of(*c).prompt, of(*c).tokens.len())))
            .collect();
        let new = s.session.admit_waiting().roots();
        assert_eq!(new.len(), come.len(), "all are let in");
        served.extend(
            new.iter()
                .map(|root| s.session.request_of(*root).expect("the root's request")),
        );
        for (c, mut answer) in come.iter().zip(answers) {
            streams[*c] = Some(answer.take().expect("an answer").expect("it is let in"));
        }
        let (on, gone): (Vec<_>, Vec<_>) = served.drain(..).partition(|q| s.session.is_live(*q));
        for q in &gone {
            let _nobody_sleeps = s.session.end_request(*q, ServerEndReason::Cancelled);
        }
        served = on;
        let _next = s
            .scheduler
            .schedule(&mut s.session, &wakers, new, &gone)
            .expect("the session goes on");
        near = (0..4)
            .map(|request_slot| {
                s.session
                    .request_pages(store, RequestSlot(request_slot))
                    .len()
            })
            .fold(near, usize::max);
        for (c, stream) in streams.iter_mut().enumerate() {
            while let Some(x) = stream
                .as_mut()
                .and_then(coral_server_worker::ItemStream::try_next)
            {
                match x {
                    StreamItemWire::Chunk(x) => {
                        let tokens = coral_runtime_requests::tensor::words(&x.data).expect("words");
                        heard[c]
                            .0
                            .extend(tokens.map(|w| u32::try_from(w).expect("a word")));
                    }
                    StreamItemWire::End(e) => heard[c].1 = Some(e),
                }
            }
            if c == LEAVES && heard[c].0.len() >= 3 {
                *stream = None;
            }
        }
        if turn > comes(clients - 1) && served.is_empty() {
            break;
        }
    }
    assert!(
        served.is_empty(),
        "some are still there behind the last turn"
    );
    let went = s.scheduler.went();
    let counts = Scheduler::counts(&s.scheduler).expect("it counts");
    let found = counts.cached_prompt_tokens.load(Ordering::Relaxed);
    println!("{shares:?}: {went:?}, {found} words of prompts found");
    assert_eq!(
        (went.request_slots, went.undelivered),
        (clients.min(4), 0),
        "the largest class is full, and no word is lost"
    );
    assert!(
        s.session.free_page_count(StoreIdWire(0)).is_some(),
        "the request slots have the pages"
    );
    let [left, most] =
        [&counts.window_pages_freed, &counts.window_pages_most].map(|n| n.load(Ordering::Relaxed));
    println!("behind the window: {left} pages left requests that went on, {most} taken at once, of {window:?}");
    assert!(most > 0 && most <= window.pages.into());
    Heard {
        all: heard,
        found,
        near: (near, counted),
        left,
    }
}

/// Serves the clients with the published prompts, with a prefix cache as `shares` says, and holds
/// what each heard against the published tokens. Returns how many tokens of prompts the cache had.
fn serve(shares: Shares, kept: u32) -> u64 {
    let all = gemma3().expect("the published answers");
    let heard = run(shares, kept, &all, CLIENTS);
    heard.holds_what_is_counted();
    for (c, (tokens, end)) in heard.all.iter().enumerate() {
        let said = &all[c % all.len()].tokens;
        if c == LEAVES {
            assert!(
                tokens.len() >= 3 && said.starts_with(tokens),
                "client {c}, who left: {tokens:?}"
            );
        } else {
            assert_eq!((tokens, *end), (said, Some(EndWire::Done)), "client {c}");
        }
    }
    heard.found
}

/// Each client hears the published words: a request writes and reads the pages of its request slot,
/// and the next one there gets others or the same. Its old pages that the window has passed leave:
/// that store has the pages of four short windows.
#[test]
fn each_client_behind_a_window_receives_the_published_tokens() {
    assert_eq!(serve(Shares::Nothing, 0), 0);
}

/// **And with the prefix cache**: the clients ask the same few prompts, so most of them go on after
/// pages that another one wrote. The cache has pages in the store that keeps all and in the one
/// with a sliding window, and gives up its pages there first when a request slot needs one. With
/// none beside those of the request slots it can keep a page only while a request slot needs none,
/// and still nobody hears another word.
#[test]
fn each_client_behind_found_pages_and_a_window_hears_the_published_words() {
    let found = serve(Shares::Pages, 16);
    assert!(found > 0, "nobody found a page");
    serve(Shares::Pages, 0);
}

/// **Prompts of many windows, on a store with a sliding window that holds just what four request
/// slots are counted for**: each prompt is put in over seven records, and with the prefix cache
/// every page of it waits to be offered there. Its old pages leave all the same, so every client
/// hears the tokens that he hears without the cache, to the end. Were they kept while any page
/// waits, the store would be full of pages that nobody reads.
#[test]
fn long_prompts_behind_a_window_are_served_on_the_pages_that_are_counted() {
    let text: Vec<u32> = gemma3()
        .expect("the published answers")
        .into_iter()
        .flat_map(|p| p.prompt)
        .collect();
    let mut tokens = text.into_iter().cycle();
    let ask = |i: usize| {
        let mut prompt: Vec<u32> = tokens.by_ref().take(52 + i % 3).collect();
        // No two begin alike.
        prompt[0] = 1 + i as u32;
        Published {
            prompt,
            tokens: vec![0; 5],
            last: vec![],
        }
    };
    let all: Vec<Published> = (0..CLIENTS).map(ask).collect();
    let [without, with] =
        [Shares::Nothing, Shares::Pages].map(|shares| run(shares, 0, &all, CLIENTS));
    assert!(without
        .all
        .iter()
        .enumerate()
        .all(|(c, (tokens, end))| c == LEAVES || (tokens.len(), *end) == (5, Some(EndWire::Done))));
    let lost: Vec<_> = without
        .all
        .iter()
        .zip(&with.all)
        .enumerate()
        .filter(|(c, (a, b))| *c != LEAVES && a != b)
        .collect();
    assert!(
        lost.is_empty(),
        "{} clients hear other words with the cache, or another end: {lost:?}",
        lost.len()
    );
    without.holds_what_is_counted();
    with.holds_what_is_counted();
}

/// **One client alone, whose prompt has more pages than the whole store with a sliding window**,
/// with the prefix cache: he hears his tokens to the end, as without it. A window of three steps
/// and one record's steps are all that is read there, so old pages must leave while the prompt goes
/// in: were they kept until it is in, the store would fill and the request would get no answer.
#[test]
fn a_prompt_longer_than_the_store_behind_the_window_is_answered() {
    let text: Vec<u32> = gemma3()
        .expect("the published answers")
        .into_iter()
        .flat_map(|p| p.prompt)
        .collect();
    let one = [Published {
        prompt: text[..59].to_vec(),
        tokens: vec![0; 5],
        last: vec![],
    }];
    let (_, _, window) = made(0);
    assert!(
        window.pages < window.filled(59),
        "the store has fewer pages than the prompt: {window:?}"
    );
    let [without, with] = [Shares::Nothing, Shares::Pages].map(|shares| run(shares, 0, &one, 1));
    assert_eq!(
        (without.all[0].0.len(), without.all[0].1),
        (5, Some(EndWire::Done))
    );
    assert_eq!(with.all, without.all, "with the cache, and without it");
    with.holds_what_is_counted();
}

/// **Chats that ask one question after another**, each when the one before is answered: whose chat,
/// and how many tokens it says after all that was said in it. The chats with a capital letter begin
/// with the same `shared` tokens. The pages behind the window are those of the request slots and
/// `kept` more. Returns, for each question, its chat and how many tokens of its prompt the cache
/// had.
fn found_by_turns(kept: u32, shared: u32, asks: &[(char, u32)]) -> Vec<(char, u64)> {
    let stored = weights().expect("weights");
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let (plans, model, _) = made(kept);
    let slots = TABLE.0 as u64;
    let how = How {
        slots,
        width: 1,
        piece: None,
        prompt: PromptForm::Pieces,
        drafts: false,
        shares: Shares::Pages,
        values: None,
    };
    let mut s = open::<LmLibrary<Kernels>, LmRule, _, _>(&plans, &model, &numbers, table, &how);
    let (wakers, queue) = (Clients::default(), s.session.intake().expect("a queue"));
    let matched = |s: &_| {
        Scheduler::counts(s)
            .expect("it counts")
            .cached_prompt_tokens
            .load(Ordering::Relaxed)
    };
    let mut texts: BTreeMap<char, Vec<u32>> = BTreeMap::new();
    let mut all = vec![];
    for (chat, says) in asks {
        let begins = if chat.is_uppercase() { shared } else { 0 };
        let text = texts
            .entry(*chat)
            .or_insert_with(|| (0..begins).map(|k| 3 + k * 5 % 28).collect());
        let said = text.len() as u32;
        text.extend((0..*says).map(|k| 1 + (u32::from(*chat) * 7 + said * 3 + k * 11) % 31));
        let before = matched(&s.scheduler);
        let mut answer = queue.ask(request(text, 2));
        let mut new = s.session.admit_waiting().roots();
        let who = s
            .session
            .request_of(*new.first().expect("it is let in"))
            .expect("the root's request");
        let mut stream = answer.take().expect("an answer").expect("it is let in");
        for _ in 0..400 {
            let gone = if s.session.is_live(who) {
                vec![]
            } else {
                vec![who]
            };
            for q in &gone {
                let _nobody_sleeps = s.session.end_request(*q, ServerEndReason::Cancelled);
            }
            let _next = s
                .scheduler
                .schedule(&mut s.session, &wakers, std::mem::take(&mut new), &gone)
                .expect("the session goes on");
            if !gone.is_empty() {
                break;
            }
        }
        let (asked, mut end) = (text.len(), None);
        while let Some(x) = coral_server_worker::ItemStream::try_next(&mut stream) {
            match x {
                StreamItemWire::Chunk(x) => {
                    let tokens = coral_runtime_requests::tensor::words(&x.data).expect("words");
                    text.extend(tokens.map(|w| u32::try_from(w).expect("a word")));
                }
                StreamItemWire::End(e) => end = Some(e),
            }
        }
        assert_eq!(
            (text.len(), end),
            (asked + 2, Some(EndWire::Done)),
            "chat {chat}"
        );
        all.push((*chat, matched(&s.scheduler) - before));
    }
    println!("{kept} pages more, {shared} words shared: {all:?}");
    all
}

/// Chat A's first question, and two long chats of others behind it, so that the pages of A's
/// beginning have left the store with a sliding window.
const A_IS_OLD: [(char, u32); 3] = [('A', 8), ('f', 50), ('g', 50)];

/// **Two chats with one beginning, the second too late to begin there**: its first question runs
/// whole, and its pages stand beside the older chat's with the same tokens. So the older one goes
/// on after all that it said, as does the newcomer from its next question on. One shared page is as
/// good as many.
#[test]
fn a_chat_that_comes_late_after_a_shared_beginning_keeps_its_text() {
    for shared in [24, 4] {
        let turns = [('B', 8), ('A', 6), ('B', 6), ('A', 6), ('B', 6)];
        let found = found_by_turns(4, shared, &[&A_IS_OLD[..], &turns].concat());
        let s = u64::from(shared);
        assert_eq!(
            found[3..],
            [
                ('B', 0),
                ('A', s + 8),
                ('B', s + 8),
                ('A', s + 16),
                ('B', s + 16)
            ],
            "{shared} shared"
        );
    }
}

/// **A newcomer with the same beginning and long chats of others come before the older one asks
/// again**: its own end is still there, for the newcomer's pages took nothing of it out, and it
/// goes on after all that it said. So does the newcomer.
#[test]
fn the_older_chats_end_stays_until_it_comes_back() {
    let turns = [('B', 8), ('h', 50), ('i', 50), ('A', 6), ('B', 6), ('A', 6)];
    let found = found_by_turns(4, 24, &[&A_IS_OLD[..], &turns].concat());
    assert_eq!(
        found[3..],
        [
            ('B', 0),
            ('h', 0),
            ('i', 0),
            ('A', 32),
            ('B', 32),
            ('A', 40)
        ]
    );
}

/// **Of ten that come late one pays**: the others begin behind the shared tokens, and the older
/// chat goes on after all that it said. The store is larger here, so two more long chats go before
/// them.
#[test]
fn of_many_that_come_late_one_pays() {
    let late: Vec<(char, u32)> = [('h', 50), ('i', 50)]
        .into_iter()
        .chain(('B'..='K').map(|c| (c, 8)))
        .collect();
    let found = found_by_turns(
        16,
        24,
        &[
            &A_IS_OLD[..],
            &late,
            &[('A', 6), ('B', 6), ('K', 6), ('A', 6)],
        ]
        .concat(),
    );
    let begins = ('B'..='K').map(|c| (c, if c == 'B' { 0 } else { 24 }));
    let on = [('A', 32), ('B', 32), ('K', 32), ('A', 40)];
    assert_eq!(found[5..], begins.chain(on).collect::<Vec<_>>());
}

/// **A chat alone, whose own last pages have left the store**: its next question runs whole, for
/// nobody can begin after them, and the one after it finds all again. Its old pages made way for
/// its new ones.
#[test]
fn a_chat_whose_own_end_has_left_keeps_its_next_one() {
    let short: Vec<(char, u32)> = ('h'..='z').map(|c| (c, 6)).collect();
    let found = found_by_turns(
        4,
        24,
        &[&[('A', 8)][..], &short, &[('A', 6), ('A', 6)]].concat(),
    );
    assert_eq!(found[found.len() - 2..], [('A', 0), ('A', 40)]);
}

/// **The shared pages have left once more, and it mends itself again**: so many short chats came
/// that the ends of theirs fill the store. One newcomer runs whole, the older chat reads its own
/// text once, and both find theirs.
#[test]
fn a_shared_beginning_that_left_again_comes_back() {
    let short: Vec<(char, u32)> = ('h'..='z').map(|c| (c, 6)).collect();
    let last = [('C', 8), ('B', 6), ('C', 6), ('B', 6)];
    let found = found_by_turns(
        4,
        24,
        &[&A_IS_OLD[..], &[('B', 8), ('A', 6)], &short, &last].concat(),
    );
    assert_eq!(found[3..5], [('B', 0), ('A', 32)]);
    assert_eq!(
        found[found.len() - 4..],
        [('C', 0), ('B', 24), ('C', 32), ('B', 40)]
    );
}
