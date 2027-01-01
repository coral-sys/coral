//! **More requests than slots, through the server's own scheduler**: the tiny Gemma 3 with its two
//! stores of pages, in the session that a server runs, on the CPU ([`crate::cpu_server`]), with as
//! many request slots and the same step sizes, up to 64 rows, as Gemma 3 27B has on two MI210s.
//! Long prompts come in beside short requests, and some clients leave before their answer is over.
//! That no wrong token goes out is proved; that no request is ended without need is not, and it is
//! what this test asks.
//!
//! The requests share prefixes, since each published answer is also cut: its prompt with some of
//! its tokens is a prompt whose answer is the rest. Their prompts have up to 51 tokens.
//!
//! What it does not show: anything of a GPU, of two devices, of the 27B's kernels, or of its prompt
//! steps of 256 rows and more.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::table;
use crate::cpu_server::open;
use crate::seen::Event;
use crate::server::{How, Shares};
use coral_server_scheduling_policy::{WindowPoolSizing, Window};
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::token_step::PromptForm;
use coral_server_worker::{Executor, Clients, Scheduler};
use coral_test_plans::authors::gemma3::{by_name, greedy, model, weights, CONFIG};
use coral_test_plans::made_up::Kernels;
use coral_test_plans::authors::published::{gemma3, Published};
use coral_test_plans::gemma3::{build_paged_at, PAGE_ROWS, TABLE, WHOLE, WINDOW};
use coral_runtime_requests::{
    EndWire, NamedTensorWire, ReqIdWire, RequestWire, ServerEndReason, StreamItemWire,
};
use std::sync::atomic::Ordering;

const fn class(rows: u64, steps: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: steps,
    }
}
/// The classes of records: those of the MI210's Gemma 3 27B, without its three larger ones for
/// prompts.
const CLASSES: [BatchBucketWire; 7] = [
    class(1, 1),
    class(2, 2),
    class(4, 4),
    class(8, 8),
    class(16, 16),
    class(32, 32),
    class(32, 64),
];
/// The requests that run at once.
const REQUEST_SLOTS: usize = 32;
/// The pages of the longest request: 40 tokens and 12, whose last one takes no row.
const LONGEST: u64 = 51_u64.div_ceil(PAGE_ROWS);
/// The pages of as many of the longest requests as there are request slots.
const MANY: u64 = LONGEST * REQUEST_SLOTS as u64;
/// The steps that a sliding-window layer reads.
const STEPS: u32 = 3;
/// The pages of the sliding-window store that the prefix cache may keep beside those of the request
/// slots.
const KEPT: u32 = 16;
/// How many requests wait or run at once.
const AT_ONCE: usize = 96;
/// So many iterations after they came all requests of a round have a request slot, and none has its
/// answer.
const SEATED: usize = 4;
/// The tokens of a prompt that count as many in one record.
const LONG: u32 = 16;

/// A request: its prompt, and the tokens that the published code says after it.
#[derive(Clone)]
struct Case {
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    /// Its client leaves once it heard so many tokens. `None`: it stays to the end.
    leaves: Option<usize>,
}

/// Every published answer, cut before each of its tokens.
fn requests() -> Vec<Case> {
    let all = gemma3().expect("the published answers");
    let cut = |k: usize, p: &[u32], w: &[u32]| Case {
        prompt: [p, &w[..k]].concat(),
        tokens: w[k..].to_vec(),
        leaves: None,
    };
    all.iter()
        .flat_map(|a| (0..a.tokens.len()).map(|k| cut(k, &a.prompt, &a.tokens)))
        .collect()
}

fn request(c: &Case) -> RequestWire {
    let u32s = |name: &str, words: &[u32]| NamedTensorWire {
        name: name.into(),
        data: coral_runtime_requests::tensor::of_u32s(words),
    };
    let params = vec![
        u32s("max_new", &[c.tokens.len() as u32]),
        u32s("sampling", &[0, 0, 1f32.to_bits(), 0]),
    ];
    RequestWire {
        inputs: vec![u32s("prompt", &c.prompt)],
        params,
        rule: 0,
        label: 0,
    }
}

/// What a run came to.
#[derive(Debug, Default)]
struct Told {
    /// The tokens of prompts that a request found in the prefix cache.
    found: u64,
    /// The clients that left before their answer was over.
    left: usize,
    /// The most requests of a record.
    beside: usize,
    /// The most requests that were let in and had no request slot.
    without_request_slot: usize,
    /// The most requests of a record in which the request that came first took part.
    beside_first: usize,
    /// The records in which a request took [`LONG`] tokens of its prompt or more beside 16 others
    /// or more.
    long_beside: usize,
    /// How often a request gave its pages back for others, and was computed again.
    gave_way: u64,
    /// How often the request that came first began its prompt again behind a token that it had
    /// given.
    first_again: usize,
}

/// How many of the requests that are left come in an iteration, by how many wait or run and how
/// many are left.
type Arrivals<'a> = &'a mut dyn FnMut(usize, usize) -> usize;

/// **Serves the requests `asks`, who come as `arrivals` says, with `pages` pages in the store that
/// keeps all, and behind the window those that the request slots are counted for.** Every request
/// whose client stays hears its tokens to the end, one whose client leaves heard the first of its
/// tokens till then, no record is refused, nobody is ended, and all pages are free after the last
/// one.
fn serve(asks: &[Case], arrivals: Arrivals<'_>, pages: u64) -> Told {
    let at = format!("{pages} pages");
    let (cells, steps) = (
        PAGE_ROWS as u32,
        CLASSES
            .iter()
            .map(|c| c.tokens as u32)
            .max()
            .expect("a class"),
    );
    let load = WindowPoolSizing {
        request_slots: REQUEST_SLOTS as u32,
        places: TABLE.1 as u32 * cells,
        ahead: 1,
        batches: 1,
        steps,
        kept: KEPT,
    };
    let after = u64::from(Window::sized(STEPS, cells, load).pages);
    let plans = build_paged_at([pages, after], &CLASSES)
        .expect("plans")
        .built;
    let model = model().expect("a model").data;
    let stored = weights().expect("weights");
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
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
    let counts = Scheduler::counts(&s.scheduler).expect("it counts");

    let (wakers, queue) = (Clients::default(), s.session.intake().expect("a queue"));
    let mut told = Told::default();
    let mut asked = 0;
    // The request of each stream, with what it heard.
    let mut streams = vec![];
    let mut served: Vec<ReqIdWire> = vec![];
    let mut iterations = 0;
    while asked < asks.len() || !streams.is_empty() || !served.is_empty() {
        iterations += 1;
        assert!(
            iterations < 40 * asks.len(),
            "{at}: nothing goes on: {} requests wait, {asked} are asked",
            streams.len()
        );
        let n = arrivals(streams.len(), asks.len() - asked).min(asks.len() - asked);
        let new = &asks[asked..asked + n];
        asked += n;
        let answers: Vec<_> = new.iter().map(|c| queue.ask(request(c))).collect();
        let roots = s.session.admit_waiting().roots();
        assert_eq!(roots.len(), n, "{at}: all are let in");
        served.extend(
            roots
                .iter()
                .map(|r| s.session.request_of(*r).expect("the root's request")),
        );
        for (c, mut a) in new.iter().zip(answers) {
            streams.push((
                c,
                vec![],
                a.take().expect("an answer").expect("it is let in"),
            ));
        }
        let (on, gone): (Vec<_>, Vec<_>) = served.drain(..).partition(|q| s.session.is_live(*q));
        for q in &gone {
            let _nobody_sleeps = s.session.end_request(*q, ServerEndReason::Cancelled);
        }
        served = on;
        told.without_request_slot = told
            .without_request_slot
            .max(served.len().saturating_sub(REQUEST_SLOTS));
        let _next = s
            .scheduler
            .schedule(&mut s.session, &wakers, roots, &gone)
            .expect("the session goes on");
        streams.retain_mut(|(request, heard, stream)| loop {
            if request.leaves.is_some_and(|n| heard.len() >= n) {
                assert_eq!(
                    heard[..],
                    request.tokens[..heard.len()],
                    "{at}: before the client left"
                );
                told.left += 1;
                return false;
            }
            match stream.try_next() {
                Some(StreamItemWire::Chunk(x)) => {
                    let tokens = coral_runtime_requests::tensor::words(&x.data).expect("tokens");
                    heard.extend(tokens.map(|w| u32::try_from(w).expect("a token")));
                }
                Some(StreamItemWire::End(e)) => {
                    let want = (&request.tokens, EndWire::Done);
                    assert_eq!(
                        (&*heard, e),
                        want,
                        "{at}: a prompt of {} tokens",
                        request.prompt.len()
                    );
                    return false;
                }
                None => return true,
            }
        });
    }
    let (mut first, mut first_said) = (None, false);
    for event in &s.session.events {
        match event {
            Event::Sent { rows, .. } => {
                told.beside = told.beside.max(rows.len());
                let first = *first.get_or_insert(rows[0].0);
                if rows.iter().any(|(q, _)| *q == first) {
                    told.beside_first = told.beside_first.max(rows.len());
                }
                for (_, r) in rows.iter().filter(|(q, _)| *q == first) {
                    told.first_again += usize::from(r.input.is_some() && first_said);
                    first_said = r.input.is_none();
                }
                let many = |r: &Option<(u32, u32)>| r.is_some_and(|(lo, hi)| hi - lo >= LONG);
                told.long_beside +=
                    usize::from(rows.len() > 16 && rows.iter().any(|(_, r)| many(&r.input)));
            }
            Event::Refused { why, .. } => panic!("{at}: a record is refused: {why:?}"),
            _ => {}
        }
    }
    assert_eq!(
        counts.unserved.load(Ordering::Relaxed),
        0,
        "{at}: a request was ended"
    );
    assert_eq!(
        told.left,
        asks.iter().filter(|c| c.leaves.is_some()).count(),
        "{at}: the clients that left"
    );
    told.found = counts.cached_prompt_tokens.load(Ordering::Relaxed);
    told.gave_way = counts.preemptions.load(Ordering::Relaxed);

    let back = [WHOLE, WINDOW].map(|store| s.pages_back_in(store as usize) as u64);
    assert_eq!(
        back,
        [pages, after],
        "{at}: once the cache lets all go every page can be had, and no other"
    );
    println!("{at}: {iterations} iterations, {told:?}");
    told
}

/// `n` requests, any of [`requests`], who come in crowds and one by one, with `pages` pages. The
/// client of about every fourth leaves, some before they hear a token.
fn at_random(n: usize, pages: u64) -> Told {
    let mut seed = pages;
    let mut below = move |n: usize| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    let all = requests();
    let mut any = || {
        let c = all[below(all.len())].clone();
        let leaves = (below(4) == 0).then(|| below(c.tokens.len()));
        Case { leaves, ..c }
    };
    let asks: Vec<Case> = (0..n).map(|_| any()).collect();
    serve(
        &asks,
        &mut |open, left| below((AT_ONCE - open).min(left) + 1),
        pages,
    )
}

/// **Every request slot taken, and more requests than request slots**: each that stays hears its
/// own tokens to the end, though others leave.
#[test]
fn more_requests_than_request_slots_are_all_served() {
    let told = at_random(250, MANY);
    assert!(
        told.beside == REQUEST_SLOTS
            && told.without_request_slot > REQUEST_SLOTS
            && told.found > 100
            && told.left > 40,
        "{told:?}"
    );
}

/// **Nobody is ended for want of a page**, with twice what the longest request takes: a request
/// that runs has a page of its own, so some request slots stay empty, and requests wait for others'
/// pages.
#[test]
fn many_requests_on_few_pages_are_all_served() {
    let told = at_random(150, 2 * LONGEST);
    assert!(told.beside < REQUEST_SLOTS && told.left > 15, "{told:?}");
}

/// The same with one page more than the longest request takes.
#[test]
fn many_requests_on_the_fewest_pages_are_all_served() {
    let told = at_random(80, LONGEST + 1);
    assert!(told.beside < REQUEST_SLOTS && told.left > 8, "{told:?}");
}

/// **Long prompts beside requests in step**: 31 equal requests run in step, so they need a new page
/// in the same record, and prompts of 40 tokens wait for the request slot of one whose client
/// leaves after `k` tokens, for six `k`. **They come once the requests have their request slots**:
/// all begin alike, so the first time the others wait until one has read that beginning, and a long
/// prompt that came with them would take a free request slot and be in before they run.
fn in_step(pages: u64) -> Told {
    let all = gemma3().expect("the published answers");
    let of = |p: usize, leaves| Case {
        prompt: all[p].prompt.clone(),
        tokens: all[p].tokens.clone(),
        leaves,
    };
    // The 21 tokens and the 40, with their answers of 12.
    let round = |k: usize| {
        [
            vec![of(4, None); REQUEST_SLOTS - 1],
            vec![of(4, Some(k))],
            vec![of(5, None); 4],
        ]
        .concat()
    };
    let rounds: Vec<Vec<Case>> = (0..12).step_by(2).map(round).collect();
    let size = rounds[0].len();
    // The iterations since a round's requests came.
    let mut iteration = 0;
    let mut arrivals = |open: usize, _: usize| {
        iteration = if open == 0 { 0 } else { iteration + 1 };
        match iteration {
            0 => REQUEST_SLOTS,
            SEATED => size - REQUEST_SLOTS,
            _ => 0,
        }
    };
    let told = serve(&rounds.concat(), &mut arrivals, pages);
    assert!(
        told.without_request_slot >= size - REQUEST_SLOTS && told.left == rounds.len(),
        "{pages} pages: {told:?}"
    );
    told
}

/// [`in_step`] with pages for all: each request slot is taken, and the long prompts go in beside
/// the requests.
#[test]
fn long_prompts_come_in_beside_requests_in_step() {
    let told = in_step(MANY);
    assert!(
        told.beside == REQUEST_SLOTS && told.long_beside > 0,
        "{told:?}"
    );
}

/// [`in_step`] with so few pages that the 31 cannot all have their next one.
#[test]
fn requests_in_step_wait_for_pages_and_are_all_served() {
    let told = in_step(3 * LONGEST);
    assert!(told.beside < REQUEST_SLOTS, "{told:?}");
}

/// **A request that comes to need every page, and short ones beside it**: as one that names no
/// answer length on a card, where the longest request takes all pages. Nothing is kept free for its
/// end, so the others sit beside it while there is room. It came first, so it has each page that it
/// needs: whoever came later gives way for it, and all are served to the end.
#[test]
fn requests_sit_beside_one_that_comes_to_need_every_page() {
    let pages = TABLE.1 as u64;
    let places = (pages * PAGE_ROWS) as usize;
    let numbers = by_name(&weights().expect("weights"));
    let of = |a: &Published| {
        let n = places - a.prompt.len();
        let (tokens, lead) = greedy(CONFIG, &numbers, &a.prompt, n).expect("the authors' tokens");
        (
            Case {
                prompt: a.prompt.clone(),
                tokens,
                leaves: None,
            },
            lead,
        )
    };
    // Of the published prompts the one whose tokens are the surest, so that rounding to 32 bits
    // changes none.
    let all = gemma3().expect("the published answers");
    let (long, lead) = all
        .iter()
        .map(of)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("a prompt");
    assert!(
        lead > 1e-4,
        "the tokens of the long answer are too close to call: {lead}"
    );
    let asks = [vec![long], requests()].concat();
    // It has its request slot before the others come.
    let mut iteration = 0;
    let mut arrivals = |_: usize, left: usize| {
        iteration += 1;
        match iteration {
            1 => 1,
            2 | 3 => 0,
            _ => left,
        }
    };
    let told = serve(&asks, &mut arrivals, pages);
    assert!(
        told.beside_first > 1 && told.gave_way > 0 && told.without_request_slot > REQUEST_SLOTS,
        "{told:?}"
    );
    assert_eq!(
        told.first_again, 0,
        "the one that came first gave way: {told:?}"
    );
}
