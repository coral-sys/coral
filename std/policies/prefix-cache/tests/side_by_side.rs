//! The prefix cache when equal pages are side by side: which copies and which states it lets go. No
//! contract of the engine promises this, so these tests check it, and what it saves. They use the
//! real tree, the real pools, the real order of the states, and steps of a real run. A request gets
//! a request slot, runs one page at a time, offers it to the cache as the engine does, and leaves.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a test that cannot go on fails"
)]
use coral_runtime_execution::session::control::marks::states::{
    LookBack, MayGive, StateName, StateOrder,
};
use coral_runtime_execution::session::control::marks::PrefixMarks;
use coral_runtime_execution::session::control::prefix_cache::worth::{
    needless_go, evict_states_for_places, PageToOffer, StateUnits, Stores,
};
use coral_runtime_execution::session::control::prefix_cache::{OfferedPage, PrefixCacheCoordinator};
use coral_runtime_execution::session::control::{
    Lineage, StepsToLink, StepInputForm, RuleStages, StepEdge, StepSchema, StepHandle, LinkInputs,
};
use coral_policy_prefix_cache::{mark_tree, MarkTree, StatesByUse};
use coral_spec::serving::request::ReqId;
use coral_spec::model::value::{TensorCodec, WordKindData};
use vstd::prelude::*;

/// The bytes of a page, which holds one token.
const PAGE: usize = 4;

fn bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A run whose requests read their tokens one by one.
fn run() -> Lineage {
    let rule = RuleStages {
        stage: 0,
        input_stage: 2,
        first_stage: 3,
        input_first: true,
        fed: true,
        across: 0,
        within: 0,
        feed: None,
    };
    Lineage::open(
        StepSchema {
            rule,
            edges: vec![StepEdge {
                id: 0,
                chains: true,
                kept: false,
            }],
            input: 0,
            chain: 0,
            windows: Vec::new(),
            load_edge: 1,
            load_stage: 1,
            input_form: StepInputForm {
                codec: TensorCodec::Int(WordKindData::U32),
                shape: Vec::new(),
                width: PAGE,
            },
            values: Vec::new(),
            numbers: coral_runtime_execution::session::control::ledger_for_kinds(&[], 0),
        },
        1,
    )
}

/// The request in a request slot: its tokens, and the step after each of them with its number. A
/// step is taken out when its page is offered to the cache.
struct Chat {
    text: Vec<u32>,
    steps: Vec<Option<(StepHandle, u64)>>,
}

/// One GPU: a store of pages, places for recurrent states if the model has them, and the prefix
/// cache over both.
struct Card {
    line: Lineage,
    s: Stores,
    u: StateUnits,
    prefix_cache: PrefixCacheCoordinator<MarkTree>,
    worth: StatesByUse,
    recurrent_states: bool,
    pages: u32,
    now: u64,
    record: u64,
    chats: Vec<Option<Chat>>,
    /// The number of every step whose state was stored.
    left: Vec<u64>,
}

impl Card {
    fn new(pages: u32, request_slots: usize, units: usize) -> Self {
        let tree = mark_tree(PAGE, 1, Ghost::assume_new()).unwrap();
        let worth = tree.states_order(
            units,
            request_slots,
            0,
            LookBack {
                max_pages_back: 256,
                max_pages_per_call: 768,
                prompt_ends_offloaded: false,
            },
        );
        let units = (units > 0).then_some((units, 0, 0));
        Card {
            line: run(),
            s: Stores::new(&[pages], request_slots, 64),
            u: StateUnits::new(request_slots, units),
            prefix_cache: PrefixCacheCoordinator::new(
                tree,
                pages as usize,
                1,
                false,
                Ghost::assume_new(),
                Ghost::assume_new(),
            ),
            worth,
            recurrent_states: units.is_some(),
            pages,
            now: 0,
            record: 0,
            chats: (0..request_slots).map(|_| None).collect(),
            left: Vec::new(),
        }
    }

    /// Gives request slot `q` to a request with the tokens `text`. It starts after the pages that
    /// the cache has of them. Its last token is not looked up, because the request runs that one
    /// itself. Returns the number of pages found.
    fn admit(&mut self, q: usize, text: &[u32]) -> usize {
        self.now += 1;
        assert!(self.u.allocate(q, false));
        self.s.assign_request_slot(q);
        let w = bytes(text);
        let hit = self.prefix_cache.look(
            &self.s,
            &self.u,
            &w,
            w.len() - PAGE,
            self.now,
            Ghost::assume_new(),
        );
        if let Some(step) = hit.state_step {
            self.worth.used(step);
        }
        if hit.resumable_pages > 0 {
            assert!(self
                .prefix_cache
                .begin(
                    &mut self.s,
                    &mut self.u,
                    &self.line,
                    q,
                    (&hit, false),
                    Ghost::assume_new()
                )
                .is_ok());
        }
        self.worth.begins(q, hit.state_step, text.len() - 2);
        let of = ReqId(self.now);
        let root = self
            .line
            .register(
                of,
                w,
                Ghost::assume_new(),
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .ok()
            .unwrap();
        let marks: Vec<u32> = (0..text.len() as u32 - 1).collect();
        let on = [&root];
        let parents = [(0_u64, &on[..])];
        let take = LinkInputs::Input {
            root: &root,
            lo: 0,
            hi: text.len() as u32,
        };
        let l = StepsToLink {
            parents: &parents,
            take,
            marks: &marks,
        };
        assert!(self.line.check_link(&l).is_ok());
        let tokens = self.line.link(&l);
        let steps = tokens
            .into_iter()
            .map(|t| {
                let n = self.line.step_number(&t).unwrap() as u64;
                Some((t, n))
            })
            .collect();
        self.chats[q] = Some(Chat {
            text: text.to_vec(),
            steps,
        });
        hit.resumable_pages
    }

    /// Request slot `q` runs its next page and offers it to the cache, with the state after it if
    /// `recurrent_state` is set.
    fn page(&mut self, q: usize, recurrent_state: bool) {
        self.now += 1;
        self.record += 1;
        assert!(self.s.grow(0, q), "a page is free");
        let page = self.s.pages_of(0, q).len() - 1;
        let chat = self.chats[q].as_mut().unwrap();
        let (t, number) = chat.steps[page].take().unwrap();
        self.s
            .launch(self.record, &[(q, number)], Ghost::assume_new());
        self.u.launch(self.record, &[(q, number)], &mut vec![]);
        self.s.finish_invocation_in_stores(self.record);
        self.u.finish(self.record);
        let unit = (self.recurrent_states && recurrent_state).then(|| {
            evict_states_for_places(
                &mut self.worth,
                &self.prefix_cache,
                &mut self.u,
                (false, MayGive::Any),
                1,
                Ghost::assume_new(),
                Ghost::assume_new(),
            );
            self.left.push(number);
            self.u
                .offer_slot_state(q, number)
                .expect("a place for the state")
        });
        self.s.judged(q, Ghost::assume_new());
        let at = PageToOffer {
            request_slot: q,
            page_index: page,
        };
        self.s.queue_page_for_cache(at);
        let tail = bytes(&chat.text[page..=page]);
        let new = OfferedPage {
            text: Ghost::assume_new(),
            tail: &tail,
            request_slot: q,
            page,
            number,
            recurrent_state: unit.is_some(),
            diverges: false,
        };
        assert!(self
            .prefix_cache
            .offer(&mut self.s, &mut self.u, &mut self.line, t, &new, self.now)
            .is_ok());
        if let Some(unit) = unit {
            self.worth.came(
                q,
                StateName { step: number, unit },
                self.s.pages_of(0, q),
                page,
                false,
            );
        }
        self.prefix_cache.evict_duplicates(
            &mut self.s,
            &mut self.u,
            PageToOffer {
                request_slot: q,
                page_index: page,
            },
            Ghost::assume_new(),
        );
        needless_go(
            &mut self.worth,
            &self.prefix_cache,
            &mut self.u,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
    }

    /// Runs all pages that request slot `q` does not have yet, except that of its last token. The
    /// state after page `recurrent_state` is stored.
    fn pages(&mut self, q: usize, recurrent_state: Option<usize>) {
        let all = self.chats[q].as_ref().unwrap().text.len() - 1;
        for k in self.s.pages_of(0, q).len()..all {
            self.page(q, recurrent_state == Some(k));
        }
    }

    fn leaves(&mut self, q: usize) {
        self.s.release_whole_request_slot(q);
        self.u.release(q);
        self.chats[q] = None;
    }

    /// Runs `text` as the only request, except its last token, and leaves. Returns its pages.
    fn whole(&mut self, text: &[u32]) -> Vec<u32> {
        self.admit(0, text);
        self.pages(0, None);
        let pages = self.s.pages_of(0, 0).to_vec();
        self.leaves(0);
        pages
    }

    /// For each of these pages, whether the cache has it.
    fn has(&self, pages: &[u32]) -> Vec<bool> {
        pages.iter().map(|p| self.s.in_cache(*p)).collect()
    }

    /// How many pages the cache has.
    fn cached(&self) -> usize {
        (0..self.pages).filter(|p| self.s.in_cache(*p)).count()
    }

    /// How many of the stored states are still there.
    fn kept(&self) -> usize {
        self.left
            .iter()
            .filter(|n| self.u.is_state_offered(**n))
            .count()
    }
}

/// **A copy of a page that serves no request is evicted as soon as the equal page is in the
/// cache**, from the end of its text on. It stays while its request holds it, if another text goes
/// on after it, or if it has a state.
#[test]
fn a_copy_that_serves_nobody_goes() {
    let text = [1, 2, 3, 4, 9];
    for (admitted, has_child, recurrent_state, stay) in [
        (false, false, false, 0),
        (true, false, false, 4),
        (false, true, false, 2),
        (false, false, true, 4),
    ] {
        let mut c = Card::new(32, 3, if recurrent_state { 8 } else { 0 });
        // Two requests that start at the same time: neither finds anything.
        assert_eq!((c.admit(0, &text), c.admit(1, &text)), (0, 0));
        c.pages(1, recurrent_state.then_some(3));
        let copy = c.s.pages_of(0, 1).to_vec();
        if has_child {
            // Another text goes on after the second page.
            assert_eq!(c.admit(2, &[1, 2, 7, 8]), 2);
            c.pages(2, None);
            c.leaves(2);
        }
        if !admitted {
            c.leaves(1);
        }
        c.pages(0, None);
        let own = c.s.pages_of(0, 0).to_vec();
        assert_eq!(c.has(&own), [true; 4], "the pages that went in last stay");
        let want: Vec<bool> = (0..4).map(|k| k < stay).collect();
        assert_eq!(
            c.has(&copy),
            want,
            "held {admitted}, another behind it {has_child}, a state {recurrent_state}"
        );
    }
}

/// **Of all pages that no request holds, those used longest ago are evicted first**, a text from
/// its end on. A text that is asked for again counts as just used, and a page that a request slot
/// holds stays.
#[test]
fn the_longest_unused_goes_first() {
    let texts = [[1, 1, 1, 9], [2, 2, 2, 9], [3, 3, 3, 9]];
    for (held, want) in [(false, [3, 0, 2]), (true, [0, 3, 2])] {
        let mut c = Card::new(9, 1, 0);
        let own: Vec<Vec<u32>> = texts.iter().map(|t| c.whole(t)).collect();
        assert_eq!(c.cached(), 9);
        // The first text is asked for again, or a request slot holds the second one.
        assert_eq!(c.admit(0, &texts[usize::from(held)]), 3);
        if !held {
            c.leaves(0);
        }
        assert!(c
            .prefix_cache
            .make_room(&mut c.s, &mut c.u, 4, Ghost::assume_new()));
        let stay: Vec<Vec<bool>> = own.iter().map(|p| c.has(p)).collect();
        let front: Vec<Vec<bool>> = want
            .iter()
            .map(|n| (0..3).map(|k| k < *n).collect())
            .collect();
        assert_eq!(stay, front, "held {held}");
    }
}

/// **A conversation alone costs the same in its tenth round as in its second**: the same number of
/// states, and one page for each of its tokens. Each round starts after the state before the last
/// answer and runs that answer's tokens again, so for a while there are two copies of its pages. If
/// the copies stayed, each round would leave the pages of one more answer.
#[test]
fn a_chat_alone_keeps_no_more_states_and_pages_in_each_round() {
    let mut c = Card::new(128, 1, 24);
    let (mut text, mut last, mut kept) = (vec![1, 2, 3], 0, vec![]);
    for round in 0..10_u32 {
        let had = c.admit(0, &text);
        assert_eq!(
            had, last,
            "round {round} begins behind the state of the one before"
        );
        last = text.len() - 1;
        c.pages(0, Some(last - 1));
        // Its answer: the prompt's last token and three more are added without a state.
        c.leaves(0);
        text.extend([100 + round, 200 + round, 300 + round, 7]);
        assert_eq!(c.admit(0, &text), last);
        c.pages(0, None);
        c.leaves(0);
        kept.push((c.kept(), c.cached() + 1 - text.len()));
        text.extend([400 + round, 8]);
    }
    assert_eq!(kept, [(1, 0); 10], "states, and pages more than tokens");
}

/// **Texts diverge where their tokens differ, not where two marks follow one mark**: two requests
/// run the same tokens after one state at the same time, so two equal pages follow it. The state
/// from which they started serves no request once a later one is there. If the second request has
/// another token there, that state stays for every request that begins with the same tokens.
#[test]
fn texts_part_by_tokens() {
    for (other, stays) in [(5, false), (6, true)] {
        let mut c = Card::new(32, 2, 12);
        c.admit(0, &[1, 2, 3, 9]);
        c.pages(0, Some(2));
        c.leaves(0);
        let first = c.left[0];
        assert_eq!(
            (
                c.admit(0, &[1, 2, 3, 5, 5, 9]),
                c.admit(1, &[1, 2, 3, other, 5, 9])
            ),
            (3, 3)
        );
        c.page(0, false);
        c.page(1, false);
        assert_eq!(c.cached(), 5, "both pages stand behind the third");
        c.page(0, true);
        assert_eq!(
            (c.u.is_state_offered(first), c.u.is_state_offered(c.left[1])),
            (stays, true),
            "beside it goes {other}"
        );
    }
}
