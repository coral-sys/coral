//! **Chats that come back from host memory where one store has a sliding window**: they need room
//! in both stores.
use super::*;
use coral_runtime_requests::{AuxiliaryInputKind, StoreIdWire};

impl Host {
    /// Request `q` is looked up, and its text in host memory counts as used.
    pub(in super::super) fn looks(&mut self, q: u64, now: u64) {
        self.now = self.now.max(now);
        if self.has.contains_key(&q) {
            self.used.insert(q, now);
        }
    }

    /// Whether every resting text has its copy there, or there is no such memory.
    pub(in super::super) fn has_copies(&self) -> bool {
        self.most == 0 || self.rests == 0
    }

    /// One more text takes a place there, which no request asks for.
    pub(super) fn takes_a_place(&mut self) {
        let Some(most) = self.texts else { return };
        self.taken += 1;
        self.used.insert(u64::MAX - self.taken, self.now);
        while self.used.len() > most {
            let (q, _) = self
                .used
                .iter()
                .map(|(q, at)| (*q, *at))
                .min_by_key(|(_, at)| *at)
                .expect("a text");
            self.used.remove(&q);
            self.has.remove(&q);
        }
    }
}

impl Made {
    /// Notes, as a batch goes with `takes` steps of each request, which answers stand still in it
    /// and which prompts a younger one passes.
    pub(in super::super) fn stand(&mut self, s: &MadeActiveRequests, takes: &[u32]) {
        let reads = |o: &ActiveRequest| o.ran < self.asked[&o.q].prompt.len();
        let requests = || {
            s.order
                .iter()
                .zip(takes)
                .filter_map(|(request_slot, take)| {
                    Some((
                        *request_slot,
                        s.active_requests[request_slot.index()].as_ref()?,
                        *take,
                    ))
                })
        };
        let youngest = requests()
            .filter(|(_, o, take)| *take > 0 && reads(o))
            .map(|(_, o, _)| o.q)
            .max();
        for (request_slot, o, take) in requests() {
            let comes = s.comes.iter().any(|c| c.request_slot == request_slot);
            if take == 0 && reads(o) && !comes && youngest.is_some_and(|y| y > o.q) {
                let n = self.host.passed.entry(o.q).or_default();
                *n += 1;
                self.host.passes = self.host.passes.max(*n);
            } else if take > 0 {
                self.host.passed.remove(&o.q);
            }
        }
        for (request_slot, take) in s.order.iter().zip(takes) {
            let Some(o) = &s.active_requests[request_slot.index()] else {
                continue;
            };
            if *take > 0 || o.ran < self.asked[&o.q].prompt.len() {
                self.host.stands.remove(&o.q);
                continue;
            }
            let n = self.host.stands.entry(o.q).or_default();
            *n += 1;
            self.host.stood = self.host.stood.max(*n);
        }
    }
}

/// A session with a window of 16 tokens, whose window store has `near` pages and whose other store
/// has `pages`.
fn behind_a_window(near: usize, pages: usize) -> Made {
    let mut h = Made {
        window: Some(16),
        host: Host {
            most: 4,
            ..Host::default()
        },
        ..Made::new(pages)
    };
    h.pool[1] = vec![Paper::default(); near];
    h
}

/// How often `x` was done.
fn times(h: &Made, x: &Did) -> usize {
    h.did.iter().filter(|d| *d == x).count()
}

/// **A chat that comes back waits for one missing page of the window store, and the others go on.**
/// The first store has room for all. Of the four window pages that it needs at most three are free:
/// the cache has the others, and evicts none before every resting text has its copy. A short text
/// that came later runs meanwhile. In the end the chat comes back and runs none of its old tokens,
/// whether or not the session says what it lacks.
#[test]
fn one_page_short_behind_the_window_is_waited_for_and_the_others_go_on() {
    for silent in [false, true] {
        let mut h = behind_a_window(27, 200);
        h.host.silent = silent;
        let mut scheduler = h.scheduler();
        // Each leaves five pages to the cache there.
        for c in 1..=6 {
            let _rests = serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 17), 4)]);
        }
        let near = |h: &Made| h.free_of(1);
        assert!(
            near(&h) < 4 && h.free_of(0) > 100,
            "{} pages are free behind the window",
            near(&h)
        );
        // No text makes room for the chat before it has its copy.
        h.host.rests = 40;
        let q = h.asked.len() as u64 + 2;
        h.host.has.insert(q, 40);
        let comes = [
            (0, tokens(9_000, 5), 4),
            (0, tokens(5_000, 45), 6),
            (1, tokens(7_000, 5), 2),
        ];
        let who = serve(&mut h, &mut scheduler, &comes);
        assert_eq!(
            (who[1], times(&h, &Did::Fetch(q))),
            (q, 1),
            "silent {silent}: it came back"
        );
        assert!(
            times(&h, &Did::RestoreRoom(q)) > 0,
            "silent {silent}: no room was asked for"
        );
        let at = |x: &Did| h.did.iter().position(|d| d == x).expect("it did");
        let begun = at(&Did::Begin(who[2], PrefixReuse::Hit(0)));
        assert!(
            begun < at(&Did::Fetch(q)),
            "silent {silent}: a short text waited for the chat's window"
        );
    }
}

/// **Room that was made for a chat that comes back is not taken by the running requests.** Three
/// chats write long answers, and in three of four steps one of them takes a page of the window
/// store. The cache has all others there, and every resting text has its copy. The chat gets its
/// slot at once, not only when one of the three has ended.
#[test]
fn who_comes_back_sits_beside_chats_that_take_pages_at_each_step() {
    let mut h = behind_a_window(40, 200);
    let mut scheduler = h.scheduler();
    for c in 1..=9 {
        let _rests = serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 17), 4)]);
    }
    let q = h.asked.len() as u64 + 4;
    h.host.has.insert(q, 40);
    let long = |c: u32| (0, tokens(20_000 + 1_000 * c, 5 + c), 90);
    let _who = serve(
        &mut h,
        &mut scheduler,
        &[long(0), long(1), long(2), (20, tokens(50_000, 45), 6)],
    );
    assert_eq!(times(&h, &Did::Fetch(q)), 1, "it came back");
    let waited = batches_until(&h, q, |d| *d == Did::Fetch(q));
    assert!(
        waited.is_some_and(|n| n <= 3),
        "it sat down {waited:?} batches behind its first look"
    );
}

/// Runs `answers` decoding requests, the first ones at every place in a page. `spare` pages of the
/// window store are free, so that the answers get theirs before the batch that needs them, and the
/// cache has all others. After `wait` more iterations a request with 40 tokens to read comes if
/// `prompt` is given, and `prompt` iterations after that `asks` chats come back at once. Returns
/// how many batches went before each of the chats got its slot.
fn beside_answers_at_every_place(
    (answers, spare): (u32, usize),
    wait: usize,
    prompt: Option<usize>,
    asks: u32,
) -> Vec<Option<u64>> {
    let mut h = behind_a_window(12 * 6 + 8 + 16, 600);
    (h.host.most, h.host.quick) = (64, true);
    h.plans
        .iter_mut()
        .flatten()
        .for_each(|p| p.max_requests = 12);
    let k = h.scheduler().knobs;
    let mut scheduler = BatchScheduler::new(h.plans.clone(), k, 12)
        .expect("a scheduler")
        .with_prefix_cache(h.recurrent_states, kept(h.each));
    scheduler.pace.first = Some(FIRST_COPIES);
    let clients = Clients::default();
    let mut new: Vec<_> = (0..answers)
        .map(|c| root(h.ask(tokens(1_000 * (c + 1), 5 + c), 140)))
        .collect();
    for _ in 0..40 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    let free = |h: &Made, e: usize| {
        (0..h.pool[e].len())
            .filter(|p| h.pool[e][*p].readers == 0 && !h.pool[e][*p].cached)
            .collect::<Vec<_>>()
    };
    for (i, (p, n)) in (0u32..).zip(
        free(&h, 0)
            .into_iter()
            .zip(free(&h, 1).into_iter().skip(spare)),
    ) {
        (h.pool[0][p].cached, h.pool[1][n].cached) = (true, true);
        let mark = Mark {
            pages: [p as u32, n as u32],
            state: false,
            used: 0,
        };
        h.cache.insert(tokens(500_000 + 100 * i, PAGE as u32), mark);
    }
    let before = prompt.unwrap_or(0);
    let mut backs = vec![];
    let mut sat = vec![None; asks as usize];
    let mut from = 0;
    for t in 0..wait + before + 120 {
        if prompt.is_some() && t == wait {
            new.push(root(h.ask(tokens(400_000, 40), 20)));
        }
        if t == wait + before {
            for i in 0..asks {
                let q = h.ask(tokens(50_000 + 1_000 * i, 45), 3);
                h.host.has.insert(q, 40);
                new.push(root(q));
                backs.push(q);
            }
            from = scheduler.went.batches;
        }
        let did = h.did.len();
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        counts_no_page_too_many(&h, &scheduler, "some come back beside answers");
        for (q, sat) in backs.iter().zip(&mut sat) {
            if sat.is_none() && h.did[did..].contains(&Did::Fetch(*q)) {
                *sat = Some(scheduler.went.batches - from);
            }
        }
    }
    sat
}

/// **The room that was made for a chat is not short by what the others take meanwhile.** With
/// answers at every place in a page one begins a page in each batch, and still the chat gets its
/// slot after two batches at the most. That also holds beside a prompt that ends in between, whose
/// answer begins then.
#[test]
fn who_comes_back_waits_for_no_page_twice() {
    let soon = |all: &[Option<u64>]| all.iter().all(|n| n.is_some_and(|n| n <= 2));
    for answers in [4, 7, 11] {
        let alone: Vec<_> = (0..8)
            .map(|wait| beside_answers_at_every_place((answers, 6), wait, None, 1)[0])
            .collect();
        assert!(
            soon(&alone),
            "batches before he sat, beside {answers} answers: {alone:?}"
        );
    }
    for (spare, before) in [6, 14, 24]
        .into_iter()
        .flat_map(|s| (0..5).map(move |b| (s, b)))
    {
        let behind: Vec<_> = (0..3)
            .map(|wait| beside_answers_at_every_place((7, spare), wait, Some(before), 1)[0])
            .collect();
        assert!(
            soon(&behind),
            "with {spare} pages free, and a prompt that came {before} iterations before him: {behind:?}"
        );
    }
}

/// **Three chats that come back at once get their slots one after the other**, and none of them
/// waits for the end of an answer.
#[test]
fn three_that_come_back_at_once_all_sit() {
    let all: Vec<_> = (0..8)
        .map(|wait| beside_answers_at_every_place((7, 6), wait, None, 3))
        .collect();
    assert!(
        all.iter().flatten().all(|n| n.is_some_and(|n| n <= 7)),
        "batches before each sat: {all:?}"
    );
}

/// **A text that a waiting request needs keeps its place in host memory** while other texts go
/// there, each in the place of the one that was unused the longest: the waiting requests are looked
/// up after each copy, so theirs count as used.
#[test]
fn who_waits_for_room_is_not_given_away() {
    let mut h = behind_a_window(27, 200);
    let mut scheduler = h.scheduler();
    for c in 1..=6 {
        let _rests = serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 17), 4)]);
    }
    (h.host.rests, h.host.texts) = (40, Some(2));
    let q = h.asked.len() as u64 + 1;
    h.host.has.insert(q, 40);
    let _who = serve(&mut h, &mut scheduler, &[(0, tokens(5_000, 45), 6)]);
    assert_eq!(
        (
            times(&h, &Did::Fetch(q)),
            times(&h, &Did::Begin(q, PrefixReuse::Hit(0)))
        ),
        (1, 0)
    );
}

/// **If a request finds no page in the window store, a copy goes out**, though the session counts
/// room. Here that is a running prompt, and no chat comes back.
#[test]
fn who_lacks_a_page_behind_the_window_has_a_copy_go() {
    let mut h = behind_a_window(27, 200);
    let mut scheduler = h.scheduler().offload_free_divisor(4);
    for c in 1..=6 {
        let _rests = serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 17), 4)]);
    }
    (h.host.rests, h.host.counts_room) = (4, true);
    // The cached pages there cannot be evicted: another request reads them.
    let held: Vec<usize> = (0..h.pool[1].len())
        .filter(|p| h.pool[1][*p].cached)
        .collect();
    held.iter().for_each(|p| h.pool[1][*p].readers += 1);
    let clients = Clients::default();
    let mut new = vec![root(h.ask(tokens(9_000, 60), 4))];
    for _ in 0..12 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    assert!(
        h.did.iter().any(|d| matches!(d, Did::WindowedRoom(_))),
        "no page was short behind the window"
    );
    assert!(
        !h.did.iter().any(|d| matches!(d, Did::Room(n) if *n > 0)),
        "the other store was short too"
    );
    assert_eq!(h.host.rests, 0, "no copy went");
}

/// **If a chat that comes back lacks a page of the window store alone, a copy goes out**, though
/// the session counts room: one page without a copy may keep there what the chat needs.
#[test]
fn who_comes_back_has_a_copy_go_for_a_page_behind_the_window() {
    let mut h = behind_a_window(27, 200);
    let mut scheduler = h.scheduler().offload_free_divisor(4);
    for c in 1..=6 {
        let _rests = serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 17), 4)]);
    }
    (h.host.rests, h.host.counts_room) = (4, true);
    let q = h.asked.len() as u64 + 1;
    h.host.has.insert(q, 40);
    let _who = serve(&mut h, &mut scheduler, &[(0, tokens(5_000, 45), 6)]);
    assert_eq!(
        (
            times(&h, &Did::Fetch(q)),
            times(&h, &Did::Begin(q, PrefixReuse::Hit(0)))
        ),
        (1, 0)
    );
}

/// Lets a chat come back beside three answers. `near`: the pages of the window store. The cache has
/// 30 of them, and none of those can leave before `rests` pages are copied, one in each batch.
/// Returns how often the chat came back, for how many batches an answer stood still at the most,
/// and how many batches after its first lookup the chat got its slot.
fn beside_three_answers(near: usize, rests: u32) -> (usize, u32, Option<usize>) {
    let mut h = behind_a_window(near, 200);
    h.host.most = 1;
    let mut scheduler = h.scheduler();
    for c in 1..=6 {
        let _rests = serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 17), 4)]);
    }
    h.host.rests = rests;
    let q = h.asked.len() as u64 + 4;
    h.host.has.insert(q, 40);
    let answer = |c: u32| (0, tokens(20_000 + 1_000 * c, 5), 40);
    let _who = serve(
        &mut h,
        &mut scheduler,
        &[answer(0), answer(1), answer(2), (1, tokens(50_000, 45), 6)],
    );
    (
        times(&h, &Did::Fetch(q)),
        h.host.stood,
        batches_until(&h, q, |d| *d == Did::Fetch(q)),
    )
}

/// **A chat that comes back takes no page that an answer needs.** Three answers run, each soon at
/// the end of a page. There is room for the chat, but not for the chat and the next page of each
/// answer. So it waits for the copies and then comes back. If it had got its slot at once, an
/// answer would have stood still until the last copy.
#[test]
fn who_comes_back_takes_no_page_that_an_answer_needs() {
    let (came, stood, sat) = beside_three_answers(42, 8);
    assert!(
        came == 1 && stood <= 1,
        "it came back {came} times, {sat:?} batches behind its first look, and an answer stood still for {stood}"
    );
}

/// **A chat that comes back gets its slot once a long prompt is in**, though nothing reports that
/// there is room now. While that prompt is read each batch may take many pages, which leaves none
/// for the chat. The two answers and the long prompt's own go on for long after that.
#[test]
fn who_comes_back_sits_once_a_long_prompt_is_in() {
    let mut h = behind_a_window(32, 200);
    let mut scheduler = h.scheduler();
    for c in 1..=7 {
        let _rests = serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 17), 4)]);
    }
    let q = h.asked.len() as u64 + 4;
    h.host.has.insert(q, 40);
    let long = |t: usize, from: u32, n: u32| (t, tokens(from, n), if n > 100 { 30 } else { 90 });
    let _who = serve(
        &mut h,
        &mut scheduler,
        &[
            long(0, 20_000, 5),
            long(0, 21_000, 7),
            long(3, 30_000, 130),
            (4, tokens(50_000, 45), 6),
        ],
    );
    assert_eq!(times(&h, &Did::Fetch(q)), 1, "it came back");
    let waited = batches_until(&h, q, |d| *d == Did::Fetch(q));
    assert!(
        waited.is_some_and(|n| n <= 10),
        "it sat down {waited:?} batches behind its first look"
    );
}

/// Fills the cache with `texts` texts of 20 tokens, which no request reads.
fn rest(h: &mut Made, scheduler: &mut BatchScheduler<Made>, texts: u32) {
    for c in 1..=texts {
        let _rests = serve(h, scheduler, &[(0, tokens(1_000 * c, 17), 4)]);
    }
}

/// **No later request passes one whose room is on its way.** The copies of another chat run all the
/// time, so what the cache evicts is free only once the copies that were in flight then are over,
/// and not when request slots are given right after it. Then a request comes that writes a long
/// answer. If it got a slot first, the window store would have no room for the waiting chat until
/// some request ends.
#[test]
fn who_waits_for_pages_on_their_way_is_passed_by_nobody() {
    let mut h = behind_a_window(30, 200);
    h.host.most = 1;
    let mut scheduler = h.scheduler();
    rest(&mut h, &mut scheduler, 7);
    let q = h.asked.len() as u64 + 1;
    h.host.has.extend([(q + 1, 120), (q + 2, 40)]);
    let long = |t: usize, from: u32| (t, tokens(from, 5), 90);
    let comes = [
        long(0, 20_000),
        (0, tokens(30_000, 125), 3),
        (4, tokens(50_000, 45), 6),
        long(5, 60_000),
    ];
    let _who = serve(&mut h, &mut scheduler, &comes);
    let at = |x: Did| h.did.iter().position(|d| *d == x).expect("it sat down");
    let first = at(Did::Fetch(q + 2)) < at(Did::Begin(q + 3, PrefixReuse::Hit(0)));
    let waited = batches_until(&h, q + 2, |d| *d == Did::Fetch(q + 2));
    assert!(
        first && waited.is_some_and(|n| n <= 5),
        "it sat down {waited:?} batches behind its first look, before the one that came later: {first}"
    );
}

/// **No page is evicted for a chat that waits for another one's copy**: it will find its tokens on
/// the device after that. Once the copy is over, the chat is treated as any other again.
#[test]
fn who_waits_for_a_copy_asks_for_no_room() {
    let mut h = behind_a_window(34, 200);
    h.host.most = 1;
    let mut scheduler = h.scheduler();
    rest(&mut h, &mut scheduler, 7);
    let q = h.asked.len() as u64 + 1;
    h.host.has.extend([(q + 1, 120), (q + 2, 120)]);
    let text = tokens(30_000, 120);
    let end = |from: u32| [text.clone(), tokens(from, 5)].concat();
    let comes = [
        (0, tokens(20_000, 5), 90),
        (0, end(40_000), 20),
        (1, end(50_000), 6),
    ];
    let _who = serve(&mut h, &mut scheduler, &comes);
    let at = |x: &Did| h.did.iter().position(|d| d == x).unwrap_or(h.did.len());
    let went = |upto: usize| {
        h.did[at(&Did::Fetch(q + 1))..upto]
            .iter()
            .filter(|d| **d == Did::Go)
            .count()
    };
    // Thirty pages come back, one with each batch.
    let (asked, sat) = (
        went(at(&Did::RestoreRoom(q + 2))),
        went(at(&Did::Fetch(q + 2))),
    );
    assert!(
        asked >= 20 && sat <= 36,
        "room was asked for {asked} batches behind the first one, and it sat down {sat} behind"
    );
}

/// Lets a chat come back beside three answers, with `whole` pages in the store that keeps every
/// page. The cache has 30 of them, which cannot leave before eight pages are copied. Returns for
/// how many batches an answer stood still at the most, and how often the chat came back.
fn beside_answers_in_the_whole_store(whole: usize) -> (u32, usize) {
    let mut h = behind_a_window(90, whole);
    h.host.most = 1;
    let mut scheduler = h.scheduler();
    rest(&mut h, &mut scheduler, 6);
    h.host.rests = 8;
    let q = h.asked.len() as u64 + 4;
    h.host.has.insert(q, 40);
    let answer = |c: u32| (0, tokens(20_000 + 1_000 * c, 5), 24);
    let _who = serve(
        &mut h,
        &mut scheduler,
        &[answer(0), answer(1), answer(2), (1, tokens(50_000, 45), 6)],
    );
    (h.host.stood, times(&h, &Did::Fetch(q)))
}

/// **A chat that comes back takes no page of the other store that an answer needs either**,
/// whatever is free there when it comes: not for what it brings back, and not for its own next
/// tokens, which cannot run before its copies are over.
#[test]
fn who_comes_back_takes_no_whole_page_that_an_answer_needs() {
    let all: Vec<_> = (46..=58)
        .map(|whole| (whole, beside_answers_in_the_whole_store(whole)))
        .collect();
    assert!(
        all.iter()
            .all(|(_, (stood, came))| *stood <= 1 && *came == 1),
        "pages, how long an answer stood still, and how often it came: {all:?}"
    );
}

/// **No chat is told that there will be no room while another one has a slot whose copies are not
/// all over**, though none of them is in flight at that moment: its pages will be free once it is
/// over. Nothing else runs, no other copy can go out, and there is no room beside it.
#[test]
fn no_room_is_not_said_while_a_request_still_comes() {
    let mut h = behind_a_window(34, 40);
    let mut scheduler = h.scheduler();
    h.host.holds = (20, 14);
    h.host.has.extend([(2, 120), (3, 44)]);
    let comes = [
        (0, tokens(20_000, 5), 4),
        (0, tokens(30_000, 125), 3),
        (0, tokens(50_000, 48), 6),
    ];
    let _who = serve(&mut h, &mut scheduler, &comes);
    assert_eq!(h.host.holds.1, 0, "the trip was never held");
    assert_eq!(
        (
            times(&h, &Did::Fetch(3)),
            times(&h, &Did::Begin(3, PrefixReuse::Hit(0)))
        ),
        (1, 0)
    );
}

/// Checks that `requests` prompts with a slot are all served, though each has the four pages of its
/// window and `held` more for tokens that did not go. A slot is counted with six pages, and sixteen
/// are set apart for the tokens of a batch. **The state is built by hand**: a batch that is dealt
/// out again can leave such pages, but no order of requests is known that leaves so many.
fn prompts_that_hold_pages_ahead(requests: u64, held: u32) {
    let mut h = behind_a_window(4 * 6 + 16, 200);
    h.plans[2] = Some(PlanLimits {
        max_requests: 8,
        max_steps: 64,
        takes_silent_steps: true,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    });
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    h.host.has.extend((1..=requests).map(|q| (q, 40)));
    let new = (1..=requests)
        .map(|q| root(h.ask(tokens(1_000 * q as u32, 104), 3)))
        .collect();
    scheduler
        .schedule(&mut h, &clients, new, &[])
        .expect("the session goes on");
    for request_slot in 0..requests as u16 {
        let s = scheduler
            .request_slots
            .as_mut()
            .expect("the active requests");
        assert_eq!(
            h.try_allocate_pages(
                s,
                RequestSlot(request_slot),
                &[StoreIdWire(0), StoreIdWire(1)],
                (held, held)
            ),
            Some(held),
            "so many are free"
        );
        let o = scheduler.ones[usize::from(request_slot)]
            .as_mut()
            .expect("it sits");
        (o.windowed_pages, o.has, o.own) = (o.windowed_pages + held, o.has + held, o.own + held);
    }
    for _ in 0..400 {
        counts_no_page_too_many(&h, &scheduler, "pages ahead");
        scheduler
            .schedule(&mut h, &clients, vec![], &[])
            .expect("the session goes on");
    }
    let ends: Vec<_> = h.asked.values().map(|a| a.ended).collect();
    assert_eq!(
        ends,
        vec![Some(EndWire::Done); requests as usize],
        "each is served"
    );
}

/// **A prompt that has pages for tokens that did not go can run with them.** Four prompts have five
/// each, four pages are free, and the next tokens of each want eleven more. With a smaller piece
/// each goes on. If they were left out, all four would wait for ever.
#[test]
fn prompts_that_hold_pages_ahead_do_not_wait_for_each_other() {
    prompts_that_hold_pages_ahead(4, 5);
}

/// **Pages that prompts hold ahead, beyond those set apart, do not count as free for one more
/// request slot.**
#[test]
fn pages_that_prompts_hold_ahead_are_counted() {
    prompts_that_hold_pages_ahead(3, 8);
}

/// **A request that ends while a batch runs keeps its pages until that is over**, also those for
/// tokens that will never go: they do not count as free for one more request slot.
#[test]
fn pages_of_one_who_was_cancelled_are_counted() {
    let mut h = behind_a_window(4 * 6 + 16 + 2, 200);
    h.host.most = 1;
    h.plans[2] = Some(PlanLimits {
        max_requests: 8,
        max_steps: 64,
        takes_silent_steps: true,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    });
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    h.host.has.extend((2..=4).map(|q| (q, 40)));
    let mut new = vec![root(h.ask(tokens(9_000, 5), 40))];
    new.extend((2..=4).map(|q| root(h.ask(tokens(1_000 * q, 104), 3))));
    scheduler
        .schedule(&mut h, &clients, new, &[])
        .expect("the session goes on");
    // Two requests that wait for their copies have fourteen pages each for tokens that did not go.
    for request_slot in [2, 3] {
        assert_eq!(
            h.try_allocate_pages(
                scheduler
                    .request_slots
                    .as_mut()
                    .expect("the active requests"),
                RequestSlot(request_slot),
                &[StoreIdWire(0), StoreIdWire(1)],
                (14, 14)
            ),
            Some(14),
            "so many are free"
        );
        let o = scheduler.ones[usize::from(request_slot)]
            .as_mut()
            .expect("it sits");
        (o.windowed_pages, o.has, o.own) = (o.windowed_pages + 14, o.has + 14, o.own + 14);
    }
    counts_no_page_too_many(&h, &scheduler, "both sit");
    assert!(!scheduler.out.is_empty(), "a batch runs");
    h.end_request(req(3), ServerEndReason::Cancelled);
    scheduler.left(&mut h, req(3));
    counts_no_page_too_many(&h, &scheduler, "one was cancelled");
    for _ in 0..400 {
        scheduler
            .schedule(&mut h, &clients, vec![], &[])
            .expect("the session goes on");
        counts_no_page_too_many(&h, &scheduler, "behind that");
    }
    assert!(
        [1, 2, 4]
            .iter()
            .all(|q| h.asked[q].ended == Some(EndWire::Done)),
        "the others are served"
    );
}

/// **Runs a random mix**: prompts that begin alike, pictures, whose tokens go in together, requests
/// that are cancelled, and with `back` some that come back from host memory. Both stores are too
/// small for all. It checks that each request that was not cancelled gets its own tokens. After
/// every iteration it checks that no request has pages that it could not run with, and that the
/// scheduler counts no page as free that is not.
fn mixed_run(seed: u64, back: bool) -> Made {
    let mut r = seed;
    let mut below = |n: u32| {
        r = r
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((r >> 33) % u64::from(n)) as u32
    };
    // A request slot costs six pages of the window store, and eight are set apart for the tokens of
    // a batch. A picture takes seven of these.
    let picture = 28;
    let (near, whole) = (14 + below(20) as usize, 40 + below(40) as usize);
    let mut h = behind_a_window(near, whole);
    h.host.most = if back { 1 + below(4) } else { 0 };
    h.host.rests = if back { below(20) } else { 0 };
    let using = vec![None, None, None, None, None, h.plans[2]];
    let mut scheduler = h
        .scheduler()
        .with_values(AuxInputPlans {
            plan: 9,
            kind: AuxiliaryInputKind(0),
            units: 1,
            tokens_per_value: picture,
            reader_plan_sizes: using.clone(),
        })
        .expect("a batch takes a picture");
    h.plans = [&h.plans[..], &using[3..]].concat();
    let mut comes: Vec<_> = (0..14u32)
        .map(|c| {
            let (shared, own) = (
                4 * below(6),
                1 + if below(3) == 0 { below(9) } else { below(100) },
            );
            let prompt = [
                tokens(100_000 * (1 + below(3)), shared),
                tokens(1_000 * (c + 1), own),
            ]
            .concat();
            (
                below(30) as usize,
                prompt,
                1 + below(12) as usize,
                shared,
                below(8) == 0,
            )
        })
        .collect();
    comes.sort_by_key(|c| c.0);
    for (q, (_, prompt, _, shared, _)) in (1u64..).zip(&comes) {
        let (len, mut at, mut groups) = (prompt.len() as u32, shared + below(8), vec![]);
        while at + picture < len && below(3) > 0 {
            groups.push((at, at + picture));
            at += picture + below(6);
        }
        let pages = (len - 1) / PAGE as u32;
        if back && pages > 0 && below(3) > 0 {
            let words = (1 + below(pages)) * PAGE as u32;
            let cut = groups
                .iter()
                .find(|g| g.0 < words && words < g.1)
                .map_or(words, |g| g.0);
            if cut >= PAGE as u32 {
                h.host.has.insert(q, cut / PAGE as u32 * PAGE as u32);
            }
        }
        h.groups.insert(q, groups);
    }
    let clients = Clients::default();
    let mut asked = 0;
    let mut gone_at: BTreeMap<usize, u64> = BTreeMap::new();
    for t in 0..5_000 {
        let mut new = vec![];
        for (_, prompt, outputs, _, leaves) in comes.iter().filter(|c| c.0 == t) {
            let q = h.ask(prompt.clone(), *outputs);
            new.push(root(q));
            if *leaves {
                gone_at.insert(t + 1 + below(9) as usize, q);
            }
        }
        let mut gone = vec![];
        if let Some(q) = gone_at.remove(&t).filter(|q| h.is_live(req(*q))) {
            h.end_request(req(q), ServerEndReason::Cancelled);
            gone.push(req(q));
        }
        let has = |scheduler: &BatchScheduler<Made>| {
            let of = scheduler
                .ones
                .iter()
                .flatten()
                .map(|o| (o.req.number, ([o.has, o.windowed_pages], o.is_restoring())));
            of.collect::<BTreeMap<_, _>>()
        };
        let (next, now, had) = (
            scheduler.next_takes(),
            scheduler.takes_now(),
            has(&scheduler),
        );
        scheduler
            .schedule(&mut h, &clients, new, &gone)
            .expect("the session goes on");
        // Room for a chat that comes back is asked for beside `next` and `now`. What the others
        // took in this iteration, and what is kept for them after it, must be no more, or the chat
        // would lack pages when it gets its slot. Iterations in which a request got a slot, or
        // could run again because its copies ended, are left out. In the window store a batch that
        // was dealt out again may take one batch's tokens more.
        let is = has(&scheduler);
        if scheduler.windowed_stores.is_some()
            && is
                .iter()
                .all(|(q, n)| had.get(q).is_some_and(|was| was.1 == n.1))
        {
            asked += 1;
            let kept = scheduler.next_takes();
            let anew = [
                0,
                scheduler.windowed_stores.as_ref().map_or(0, |n| n.apart()),
            ];
            for e in 0..STORES {
                let took: u32 = is.iter().map(|(q, n)| n.0[e] - had[q].0[e]).sum();
                assert!(
                    took + kept[e] <= next[e] + now[e] + anew[e],
                    "store {e}: {took} pages went and {} are kept, and room was to be asked for beside {} and {}",
                    kept[e],
                    next[e],
                    now[e]
                );
            }
        }
        counts_no_page_too_many(&h, &scheduler, "a mixed order");
        if comes.iter().all(|c| c.0 <= t) && h.asked.values().all(|a| a.ended.is_some()) {
            break;
        }
    }
    for (q, a) in h
        .asked
        .iter()
        .filter(|(_, a)| a.ended != Some(EndWire::Cancelled))
    {
        assert_eq!(
            (a.ended, a.heard.len()),
            (Some(EndWire::Done), a.outputs),
            "request {q}"
        );
        assert_eq!(a.heard, story(&a.prompt, a.outputs), "request {q}");
    }
    assert!(asked > 0, "no iteration was asked what it takes");
    h
}

/// A prompt: the iteration at which it comes, how many tokens it has, and which of them are
/// pictures.
type PromptAt = (usize, u32, Vec<(u32, u32)>);

/// Runs `answers` decoding requests and the prompts `comes`, with batches of 32 steps that take a
/// picture of 28 tokens. Returns how many batches in a row a prompt was passed by a younger one, at
/// the most.
fn passed_before_a_picture(answers: u32, comes: &[PromptAt]) -> u32 {
    let mut h = Made {
        host: Host::default(),
        ..Made::new(600)
    };
    let using = vec![None, None, None, None, None, h.plans[2]];
    let mut scheduler = h
        .scheduler()
        .with_values(AuxInputPlans {
            plan: 9,
            kind: AuxiliaryInputKind(0),
            units: 1,
            tokens_per_value: 28,
            reader_plan_sizes: using.clone(),
        })
        .expect("a batch takes a picture");
    h.plans = [&h.plans[..], &using[3..]].concat();
    let mut all: Vec<_> = (0..answers)
        .map(|i| (0, tokens(1_000 + 1_000 * i, 5), 50))
        .collect();
    for (i, (at, len, groups)) in (0u32..).zip(comes) {
        h.groups.insert(u64::from(answers + i) + 1, groups.clone());
        all.push((*at, tokens(10_000 + 1_000 * i, *len), 1));
    }
    serve(&mut h, &mut scheduler, &all);
    h.host.passes
}

/// **A prompt whose picture has room is passed by no other, however many come after it.** Beside
/// two answers there are 30 steps. The picture ends at token 33, which is not a multiple of a page,
/// where pieces are usually cut. Short texts come after it, one by one.
#[test]
fn a_prompt_before_its_picture_is_not_passed_by_all_that_come_later() {
    let passed = |shorts: usize| {
        let mut comes = vec![(0, 38, vec![(5, 33)])];
        comes.extend((0..shorts).map(|i| (1 + 2 * i, 6, vec![])));
        passed_before_a_picture(2, &comes)
    };
    assert_eq!(
        [1, 4, 8, 16].map(passed),
        [0; 4],
        "with 1, 4, 8 and 16 short ones behind it"
    );
}

/// **Nor is it passed while older prompts leave it no room.** A prompt with two pictures goes
/// first, one picture in each batch. Beside it and an answer three steps are left, too few for the
/// picture of the next prompt. Later short texts would fit there, but do not go in.
#[test]
fn nobody_takes_the_steps_that_are_too_few_for_the_picture_before_him() {
    let pictures = |n: u32| (0..n).map(|i| (28 * i, 28 * i + 28)).collect::<Vec<_>>();
    // A request has 64 places here.
    let mut comes = vec![(0, 57, pictures(2)), (0, 30, pictures(1))];
    comes.extend((0..4).map(|i| (i, 3, vec![])));
    assert_eq!(passed_before_a_picture(1, &comes), 0);
}

/// Every request of such a mix ([`mixed_run`]) that is not cancelled is served.
#[test]
fn random_orders_with_pictures_and_cancelled_requests_are_all_served() {
    for back in [false, true] {
        let (mut cancelled, mut pictures) = (0, 0);
        // The three added seeds reach the case where pages that prompts hold ahead must be counted.
        // Otherwise more pages of the window store would seem free than are.
        let (last, more) = if back {
            (120, &[][..])
        } else {
            (240, &[1_000_064, 1_001_067, 4_000_315][..])
        };
        for seed in (1..=last).chain(more.iter().copied()) {
            let h = mixed_run(seed, back);
            cancelled += h
                .asked
                .values()
                .filter(|a| a.ended == Some(EndWire::Cancelled))
                .count();
            pictures += h.groups.values().map(Vec::len).sum::<usize>();
        }
        assert!(
            cancelled > 60 && pictures > 500,
            "back {back}: {cancelled} requests cancelled, {pictures} pictures"
        );
    }
}

/// Runs random chats. `seed` decides how many pages each store has, too few for all chats at once,
/// when each chat comes, and which ones come back. Returns the session, and how many chats have
/// tokens in host memory.
fn returns_run(seed: u64, window: bool) -> (Made, usize) {
    let mut r = seed;
    let mut below = |n: u32| {
        r = r
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((r >> 33) % u64::from(n)) as u32
    };
    // In the window store a request slot costs six pages, and the prompt tokens of a batch eight.
    // In the other store the longest request that is admitted needs up to `most`.
    let (most, longest) = if window { (40, 130) } else { (16, 50) };
    let (near, pages) = (14 + below(12) as usize, most + below(20) as usize);
    let mut h = if window {
        behind_a_window(near, pages)
    } else {
        Made {
            host: Host {
                most: 4,
                ..Host::default()
            },
            ..Made::new(pages)
        }
    };
    (h.host.silent, h.host.rests) = (below(2) == 0, below(30));
    let mut scheduler = h.scheduler();
    let mut back = 0;
    let mut comes: Vec<_> = (0..16u32)
        .map(|c| {
            (
                below(40) as usize,
                tokens(1_000 * (c + 1), 1 + below(longest)),
                1 + below(14) as usize,
            )
        })
        .collect();
    comes.sort_by_key(|c| c.0);
    for (q, (_, prompt, _)) in (1..).zip(&comes) {
        let pages = (prompt.len() as u32 - 1) / PAGE as u32;
        if pages > 0 && below(3) > 0 {
            h.host.has.insert(q, (1 + below(pages)) * PAGE as u32);
            back += 1;
        }
    }
    serve(&mut h, &mut scheduler, &comes);
    (h, back)
}

/// **Every request is served, whatever comes in whatever order**: chats that come back and others,
/// in pools too small for all of them, with a sliding window and without. Each gets its own tokens,
/// no page is lost, and more than nine in ten of the texts in host memory come back.
#[test]
fn random_chats_that_come_back_are_all_served() {
    for window in [false, true] {
        let (mut came, mut back, mut asked) = (0, 0, 0);
        // The added seeds reach the case where two prompts each have a part of the pages for their
        // next tokens and no page comes free.
        for seed in (1..=100).chain([148, 270, 577, 827, 1_402]) {
            let (h, wanted) = returns_run(seed, window);
            let count = |of: fn(&Did) -> bool| h.did.iter().filter(|d| of(d)).count();
            back += wanted;
            came += count(|d| matches!(d, Did::Fetch(_)));
            asked += count(|d| matches!(d, Did::WindowedRoom(_)));
        }
        assert!(
            came * 10 > back * 9 && (asked > 100) == window,
            "window {window}: {came} of {back} came back, room was asked for {asked} times"
        );
    }
}
