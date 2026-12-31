//! The tree of a prefix cache that also has pages in the host's memory ([`TieredMarks`]). The tests
//! use the real tree and steps of a real run: random calls compared with a naive list of texts, and
//! one test for each rule.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a test that cannot go on fails"
)]
use coral_runtime_execution::session::control::marks::{
    EvictedPage, CachedPageId, PagePut, PrefixMarks,
};
use coral_runtime_execution::session::control::prefix_cache::tiered_marks::{
    HostOnlyMark, TieredMarks, HostCachePlaces, OffloadCandidate, MarkId,
};
use coral_runtime_execution::session::control::{
    Lineage, StepsToLink, StepInputForm, RuleStages, StepEdge, StepSchema, StepHandle, LinkInputs,
};
use coral_policy_prefix_cache::{mark_tree, MarkTree};
use coral_spec::serving::request::ReqId;
use coral_spec::model::value::{TensorCodec, WordKindData};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use vstd::prelude::*;

/// The bytes of a page, which holds one token.
const PAGE: usize = 4;
/// How many marks the table has room for, and how many in the test of a whole load.
const MARKS: usize = 150;
const LOAD_MARKS: usize = 1_000;

/// The naive list names a mark by the way to it, the tokens from the start of its text. Marks with
/// equal tokens can be side by side. To tell them apart, the second one's last token is larger by
/// this number, the third one's by twice this number. [`tokens`] gives the token itself.
const BESIDE: u32 = 1_000_000;

fn tokens(w: &[u32]) -> Vec<u32> {
    w.iter().map(|x| x % BESIDE).collect()
}

fn bytes(w: &[u32]) -> Vec<u8> {
    tokens(w).iter().flat_map(|x| x.to_le_bytes()).collect()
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

/// What the naive list says of the mark at the end of a way.
#[derive(Clone, Debug, PartialEq)]
struct Kept {
    of: MarkId,
    recurrent_state: bool,
    device_page: Option<u32>,
    host_places: Option<HostCachePlaces>,
}

struct Dice(u64);
impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) % n as u64) as usize
    }
}

/// A position in the tree.
type PlaceOf = <TieredMarks<MarkTree> as PrefixMarks>::Place;

struct Both {
    line: Lineage,
    real: TieredMarks<MarkTree>,
    naive: BTreeMap<Vec<u32>, Kept>,
    /// The free pages of the GPU and of the host cache. The place of a state in the host cache has
    /// the number of its page's place plus 1,000.
    free: [Vec<u32>; 2],
    /// The copies in flight: the mark that is copied, and its places in the host cache.
    copies_in_flight: Vec<(MarkId, HostCachePlaces)>,
    now: u64,
    requests: u64,
    /// How often each of these happened: a page was added; a page left the GPU and its copy stayed
    /// in the host cache; a mark left altogether; a page was restored to the GPU; a copy ended
    /// after its mark had left; a copy was cancelled.
    seen: [usize; 6],
    /// Copies that gave up their place while their page stayed on the GPU.
    gave: usize,
    /// States of former ends of texts that gave up their place in the host cache.
    recurrent_states: usize,
    /// How often, when room was made in the host cache, a copy there had the only state of a page
    /// on the GPU.
    only: usize,
    /// The most pages that were on both sides at once.
    most_both: usize,
    /// Pages that were added next to equal ones.
    beside: usize,
    /// Whether each call is compared with the naive list. The test of a whole load only counts.
    checked: bool,
}

impl Both {
    fn new(device_pages: usize, host_pages: usize) -> Self {
        Self::with(device_pages, host_pages, 0)
    }

    /// As `new`, for texts that keep one intermediate checkpoint in each interval of `each` pages.
    /// 0: none.
    fn with(device_pages: usize, host_pages: usize, each: usize) -> Self {
        let line = run();
        let tree = mark_tree(PAGE, 1, Ghost::assume_new()).unwrap();
        Both {
            line,
            real: TieredMarks::new(tree, MARKS, device_pages, host_pages, each).unwrap(),
            naive: BTreeMap::new(),
            free: [
                (0..device_pages as u32).rev().collect(),
                (0..host_pages as u32).rev().collect(),
            ],
            copies_in_flight: Vec::new(),
            now: 0,
            requests: 0,
            seen: [0; 6],
            gave: 0,
            recurrent_states: 0,
            only: 0,
            most_both: 0,
            beside: 0,
            checked: true,
        }
    }

    /// The steps of a new request that reads `w`: the one after each token, with its number.
    fn steps(&mut self, w: &[u32]) -> Vec<(StepHandle, u64)> {
        let q = ReqId(self.requests);
        self.requests += 1;
        let root = self
            .line
            .register(
                q,
                bytes(w),
                Ghost::assume_new(),
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .ok()
            .unwrap();
        let marks: Vec<u32> = (0..w.len() as u32 - 1).collect();
        let on = [&root];
        let parents = [(0_u64, &on[..])];
        let l = StepsToLink {
            parents: &parents,
            take: LinkInputs::Input {
                root: &root,
                lo: 0,
                hi: w.len() as u32,
            },
            marks: &marks,
        };
        assert!(self.line.check_link(&l).is_ok());
        let tokens = self.line.link(&l);
        tokens
            .into_iter()
            .map(|t| {
                let n = self.line.step_number(&t).unwrap() as u64;
                (t, n)
            })
            .collect()
    }

    /// How many of the first pages of the way `w` are on the GPU, by the naive list.
    fn front(&self, w: &[u32]) -> usize {
        (1..=w.len())
            .take_while(|&d| {
                self.naive
                    .get(&w[..d])
                    .is_some_and(|k| k.device_page.is_some())
            })
            .count()
    }

    /// All ways whose tokens are a prefix of those of `w`.
    fn ways(&self, w: &[u32]) -> Vec<Vec<u32>> {
        let w = tokens(w);
        self.naive
            .keys()
            .filter(|v| w.starts_with(&tokens(v)))
            .cloned()
            .collect()
    }

    /// The way whose first `n` pages are those of `f`.
    fn way_to(&self, f: &PlaceOf, n: usize) -> Vec<u32> {
        let mut pages = Vec::new();
        self.real.way(f, Ghost::assume_new(), n, 0, &mut pages);
        let Some(last) = pages.last() else {
            return Vec::new();
        };
        let (way, _) = self
            .naive
            .iter()
            .find(|(_, k)| k.device_page == Some(*last))
            .expect("a page that is near");
        let want: Vec<u32> = (1..=way.len())
            .map(|d| self.naive[&way[..d]].device_page.unwrap())
            .collect();
        assert_eq!(pages, want, "the pages of {way:?} on the card");
        way.clone()
    }

    /// Adds the pages of `w` that are not on the GPU, as a request that ran them does. Returns
    /// whether all were added.
    fn put(&mut self, w: &[u32], recurrent_state: bool) -> bool {
        self.put_from(w, recurrent_state, 0, w.len())
    }

    /// As `put`, for a request that had stopped after `stop` pages, because other texts go on from
    /// there, and left its state there for all requests that begin with the same tokens. 0: it did
    /// not stop. The request reuses at most `most` pages of what is on the GPU. The pages that it
    /// runs again after them are added next to the equal ones.
    fn put_from(&mut self, w: &[u32], recurrent_state: bool, stop: usize, most: usize) -> bool {
        self.now += 1;
        let (w, text) = (tokens(w), bytes(w));
        let steps = self.steps(&w);
        let r = self
            .real
            .look(&text, most.min(w.len()) * PAGE, self.now, 0, |_, _, _| true);
        let mut way = self.way_to(&r.place, r.matched_bytes / PAGE);
        let mut f = r.place;
        for (d, (t, number)) in steps.into_iter().enumerate().skip(way.len()) {
            let Some(&page) = self.free[0].last() else {
                return false;
            };
            let ahead = (d > 0).then(|| self.naive[&way].device_page.unwrap());
            if let Some(ahead) = ahead {
                f = self
                    .real
                    .place(ahead)
                    .expect("the page that it ran stands there");
            }
            let held = self.line.claim(t).ok().unwrap();
            let new = PagePut {
                tail: &text[d * PAGE..(d + 1) * PAGE],
                number,
                pages: &[page],
                recurrent_state,
                diverges: d + 1 == stop,
                now: self.now,
            };
            if self
                .real
                .put(Ghost::assume_new(), &f, Ghost::assume_new(), held, &new)
                .is_err()
            {
                assert_eq!(
                    self.naive.len(),
                    MARKS,
                    "nothing is in the way of {w:?} at {d}"
                );
                return false;
            }
            self.free[0].pop();
            way.push(w[d]);
            while self.naive.contains_key(&way) {
                *way.last_mut().unwrap() += BESIDE;
                self.beside += 1;
            }
            let of = self.real.mark_of(page).expect("it lies there");
            assert_eq!(of.step, number);
            self.naive.insert(
                way.clone(),
                Kept {
                    of,
                    recurrent_state,
                    device_page: Some(page),
                    host_places: None,
                },
            );
            self.seen[0] += 1;
        }
        self.check();
        true
    }

    /// Removes from the naive list what the last call let go, and checks that each of these may go.
    fn told(&mut self) {
        let mut gone: Vec<EvictedPage> = Vec::new();
        self.real.gone(0, &mut gone, Ghost::assume_new());
        let mut away = 0;
        while self.real.next_evicted_step().is_some() {
            away += 1;
        }
        let (mut freed, mut all) = (BTreeSet::new(), Vec::new());
        while let Some(p) = self.real.next_host_eviction() {
            all.push(p);
        }
        // The places are handed out last one first.
        for p in all.into_iter().rev() {
            if self.state_alone(p) {
                continue;
            }
            assert!(freed.insert(p.page));
            let k = self
                .naive
                .values()
                .find(|k| k.host_places.is_some_and(|x| x.page == p.page))
                .expect("it was far");
            assert_eq!(
                Some(p),
                k.host_places,
                "the state's place goes with its page's"
            );
        }
        let mut left = Vec::new();
        for g in &gone {
            let (w, k) = self
                .naive
                .iter()
                .find(|(_, k)| k.device_page == Some(g.page))
                .map(|(w, k)| (w.clone(), k.clone()))
                .expect("it was near");
            assert_eq!(
                g.state_step,
                k.recurrent_state.then_some(k.of.step),
                "the state behind the step of {w:?}"
            );
            self.free[0].push(g.page);
            if k.host_places.is_none_or(|p| freed.contains(&p.page)) {
                left.push(w);
            } else {
                self.naive.get_mut(&w).unwrap().device_page = None;
                self.seen[1] += 1;
            }
        }
        left.extend(
            self.naive
                .iter()
                .filter(|(_, k)| {
                    k.device_page.is_none()
                        && k.host_places.is_some_and(|p| freed.contains(&p.page))
                })
                .map(|(w, _)| w.clone()),
        );
        assert_eq!(
            left.len(),
            away,
            "a step is let go with its mark, and not before"
        );
        for w in left {
            let k = self.naive.remove(&w).unwrap();
            if let Some(p) = k.host_places {
                self.free[1].push(p.page);
                assert!(freed.remove(&p.page));
            }
            self.seen[2] += 1;
        }
        // What is left are copies of pages that stay on the GPU: they give up their places, and the
        // mark stays.
        for k in self.naive.values_mut() {
            if let Some(p) = k.host_places.filter(|p| freed.remove(&p.page)) {
                assert!(k.device_page.is_some(), "a mark lies somewhere");
                k.host_places = None;
                self.free[1].push(p.page);
                self.gave += 1;
            }
        }
        assert!(freed.is_empty(), "no far place left but a mark's");
        // The copy of a mark that is gone is refused when it ends.
        self.check();
    }

    /// Whether `p` is the place of a state alone that was given up: that of a former end of a text,
    /// because the state at the new end is being copied or is there.
    fn state_alone(&mut self, p: HostCachePlaces) -> bool {
        if p.page != u32::MAX {
            return false;
        }
        let k = self
            .naive
            .values_mut()
            .find(|k| {
                k.host_places
                    .is_some_and(|x| x.recurrent_state == p.recurrent_state)
            })
            .expect("it was there");
        assert!(p.recurrent_state.is_some(), "it had one");
        k.host_places.as_mut().unwrap().recurrent_state = None;
        self.recurrent_states += 1;
        true
    }

    fn check(&mut self) {
        if !self.checked {
            return;
        }
        for (w, k) in &self.naive {
            assert!(
                k.device_page.is_some() || k.host_places.is_some(),
                "{w:?} lies somewhere"
            );
            if w.len() > 1 {
                let before = self
                    .naive
                    .get(&w[..w.len() - 1])
                    .expect("no mark without the one before it");
                assert!(
                    k.device_page.is_none() || before.device_page.is_some(),
                    "what is near is a text's front, and {w:?} is not"
                );
            }
        }
        assert_eq!(
            self.real.counts(),
            (
                self.naive.len(),
                self.naive
                    .values()
                    .filter(|k| k.device_page.is_some())
                    .count()
            )
        );
        let both = self
            .naive
            .values()
            .filter(|k| k.device_page.is_some() && k.host_places.is_some())
            .count();
        // A page leaves only after those that follow it, so one without a copy after it keeps it on
        // the GPU.
        let kept = |w: &[u32]| {
            self.naive.iter().any(|(v, k)| {
                v.starts_with(w) && k.device_page.is_some() && k.host_places.is_none()
            })
        };
        let can = self
            .naive
            .iter()
            .filter(|(w, k)| k.device_page.is_some() && !kept(w))
            .count();
        assert_eq!(
            self.real.lossless_eviction_count(),
            can,
            "pages that can leave with nothing lost"
        );
        self.most_both = self.most_both.max(both);
        let all: Vec<Vec<u32>> = self.naive.keys().cloned().collect();
        for w in all {
            let children = self
                .naive
                .keys()
                .filter(|v| v.len() == w.len() + 1 && v.starts_with(&w))
                .count();
            assert_eq!(
                self.real.order().child_count(self.naive[&w].of.mark) as usize,
                children,
                "the texts that go on behind {w:?}"
            );
            self.look(&w);
        }
    }

    /// Checks that the tree and the naive list say the same of the tokens of `w`, over all ways
    /// that have them.
    fn look(&mut self, w: &[u32]) {
        let text = bytes(w);
        let ways = self.ways(w);
        let device_pages = ways
            .iter()
            .filter(|v| self.naive[*v].device_page.is_some())
            .map(Vec::len)
            .max()
            .unwrap_or(0);
        let r = self
            .real
            .look(&text, text.len(), self.now, 0, |_, _, _| true);
        assert_eq!(
            r.matched_bytes,
            device_pages * PAGE,
            "how much of {w:?} is near"
        );
        assert_eq!(
            r.longest_match_bytes,
            ways.iter().map(Vec::len).max().unwrap_or(0) * PAGE,
            "how far {w:?} is known at all"
        );
        let way = self.way_to(&r.place, device_pages);
        assert!(
            ways.contains(&way) || device_pages == 0,
            "{way:?} has the tokens of {w:?}"
        );
        if device_pages > 0 {
            let (_, number, recurrent_state, page) = self
                .real
                .step(&r.place, Ghost::assume_new(), device_pages)
                .unwrap();
            let k = &self.naive[&way];
            assert_eq!(
                (Some(page), number, recurrent_state),
                (k.device_page, k.of.step, k.recurrent_state),
                "the mark at the end of {way:?}"
            );
        }
        for recurrent_states in [false, true] {
            self.reach(w, recurrent_states, |step| step % 3 == 0);
        }
    }

    /// The next pages to copy, at most `most`, of those that `free` lets go.
    fn next(&mut self, most: usize, free: impl Fn(u32) -> bool) -> Vec<OffloadCandidate> {
        (0..most)
            .map_while(|_| {
                let g = self.real.choose_mark_to_offload(&free)?;
                assert_eq!(
                    self.real.choose_mark_to_offload(&free),
                    Some(g),
                    "a question changes nothing"
                );
                self.real.start_offload(g.mark_id, g.recurrent_state);
                Some(g)
            })
            .collect()
    }

    /// Hands out up to `most` pages to be copied, of those that `free` lets go, and takes their
    /// places in the host cache.
    fn copy_out(&mut self, most: usize, free: impl Fn(u32) -> bool) -> usize {
        let out = self.next(most, &free);
        for g in &out {
            let (w, k) = self
                .naive
                .iter()
                .find(|(_, k)| k.of == g.mark_id)
                .expect("a mark that stands");
            assert_eq!(
                (Some(g.device_page), k.host_places),
                (k.device_page, None),
                "what goes of {w:?}"
            );
            let ends = !self
                .naive
                .keys()
                .any(|v| v.len() > w.len() && v.starts_with(w));
            assert!(
                k.recurrent_state || !g.recurrent_state,
                "{w:?} has no state"
            );
            assert!(
                !ends || g.recurrent_state == k.recurrent_state,
                "the state at the end of {w:?} goes too"
            );
            assert!(
                !self.copies_in_flight.iter().any(|(of, _)| *of == g.mark_id),
                "{w:?} is given out once"
            );
        }
        assert_eq!(
            out.iter()
                .map(|g| g.mark_id.step)
                .collect::<BTreeSet<_>>()
                .len(),
            out.len(),
            "each once"
        );
        if out.is_empty() {
            for (w, k) in &self.naive {
                let waits = k.device_page.is_some_and(&free)
                    && k.host_places.is_none()
                    && !self.copies_in_flight.iter().any(|(of, _)| *of == k.of);
                // A page whose copy gave up its place is copied again when its text ends there on
                // the GPU.
                let ends = !self.naive.iter().any(|(v, k)| {
                    v.len() == w.len() + 1 && v.starts_with(w) && k.device_page.is_some()
                });
                assert!(!waits || !ends, "{w:?} is left out");
            }
        }
        while let Some(p) = self.real.next_host_eviction() {
            assert!(
                self.state_alone(p),
                "a copy that goes takes no page from there"
            );
        }
        for g in &out {
            match self.free[1].pop() {
                Some(p) => self.copies_in_flight.push((
                    g.mark_id,
                    HostCachePlaces {
                        page: p,
                        recurrent_state: g.recurrent_state.then_some(p + 1_000),
                        window: None,
                    },
                )),
                None => self.real.retry_mark_offload(g.mark_id),
            }
        }
        out.len()
    }

    /// The pages on the GPU that one request reads: those at the start of some text. Now and then
    /// no request has a request slot, and there are none.
    fn pages_in_use(&self, d: &mut Dice) -> Vec<u32> {
        let in_use = if d.below(3) == 0 {
            None
        } else {
            self.naive.keys().nth(d.below(self.naive.len().max(1)))
        };
        in_use.map_or(vec![], |w| {
            (1..=w.len())
                .filter_map(|n| self.naive[&w[..n]].device_page)
                .collect()
        })
    }

    /// Whether some page may leave the GPU, because no request reads it, none on the GPU follows
    /// it, and it is not being copied. The first answer is for the pages that are in the host cache
    /// too, the second for all.
    fn may_leave(&self, read: &[u32]) -> (bool, bool) {
        let (mut rest, mut any) = (false, false);
        for (w, k) in &self.naive {
            let end = !self.naive.iter().any(|(v, x)| {
                x.device_page.is_some() && v.len() == w.len() + 1 && v.starts_with(w)
            });
            let sent = self.copies_in_flight.iter().any(|(of, _)| *of == k.of);
            if end && !sent && k.device_page.is_some_and(|p| !read.contains(&p)) {
                (rest, any) = (rest || k.host_places.is_some(), true);
            }
        }
        (rest, any)
    }

    /// Cancels copy number `i` of those in flight.
    fn copy_off(&mut self, i: usize) {
        let (of, places) = self.copies_in_flight.remove(i);
        self.free[1].push(places.page);
        self.real.retry_mark_offload(of);
        self.seen[5] += 1;
        self.check();
    }

    /// Checks how far a request can begin in the tokens of `w`, on the way that takes it farthest.
    /// `stays` says of a step whether the GPU still has the state after it.
    fn reach(&mut self, w: &[u32], recurrent_states: bool, stays: impl Fn(u64) -> bool + Copy) {
        let text = bytes(w);
        let r = self
            .real
            .reach(&text, text.len(), self.now, recurrent_states, stays);
        let host_state = |k: &Kept| k.host_places.and_then(|p| p.recurrent_state);
        let begins = |k: &Kept| {
            !recurrent_states || k.recurrent_state && (stays(k.of.step) || host_state(k).is_some())
        };
        let mut ways = self.ways(w);
        ways.retain(|v| begins(&self.naive[v]));
        let pages = ways.iter().map(Vec::len).max().unwrap_or(0);
        assert_eq!(r.pages, pages, "how far {w:?} reaches");
        let step = self.real.step_of(&r, Ghost::assume_new()).map(|x| x.1);
        if pages == 0 {
            assert!(
                r.device_pages == 0
                    && r.missing.is_empty()
                    && r.recurrent_state.is_none()
                    && step.is_none(),
                "{w:?} begins at 0"
            );
            return;
        }
        // The answer is one of the equal ways that go as far, as a whole.
        let one = |v: &Vec<u32>| {
            let (device_pages, k) = (self.front(v), &self.naive[v]);
            let at = |d: usize| &self.naive[&v[..d]];
            let want: Vec<HostOnlyMark> = (device_pages + 1..=pages)
                .map(|d| HostOnlyMark {
                    mark_id: at(d).of,
                    places: at(d).host_places.unwrap(),
                })
                .collect();
            let fetch = if recurrent_states && !stays(k.of.step) {
                host_state(k)
            } else {
                None
            };
            r.device_pages == device_pages
                && r.missing == want
                && r.recurrent_state == fetch
                && step == Some(k.of.step)
        };
        assert!(
            ways.iter().any(|v| v.len() == pages && one(v)),
            "what {w:?} lacks, its state and its step"
        );
    }

    /// Ends copy number `i` of those in flight.
    fn copy_ends(&mut self, i: usize) -> bool {
        let (of, places) = self.copies_in_flight.remove(i);
        let mine = self
            .naive
            .iter()
            .find(|(_, k)| k.of == of)
            .map(|(w, _)| w.clone());
        let ok = self.real.record_offloaded(of, places);
        assert_eq!(
            ok,
            mine.is_some(),
            "an end counts for the mark that it began with, and for no other"
        );
        match mine {
            Some(w) => {
                self.naive.get_mut(&w).unwrap().host_places = Some(places);
                while let Some(p) = self.real.next_host_eviction() {
                    assert!(
                        self.state_alone(p),
                        "a copy that ends takes no page from there"
                    );
                }
            }
            None => {
                self.free[1].push(places.page);
                self.seen[4] += 1;
            }
        }
        self.check();
        ok
    }

    /// Restores the first `n` pages of `w` that are only in the host cache.
    fn fetch(&mut self, w: &[u32], n: usize) {
        for d in self.front(w) + 1..=w.len().min(self.front(w) + n) {
            let Some(k) = self.naive.get(&w[..d]).cloned() else {
                break;
            };
            let Some(p) = self.free[0].pop() else { break };
            assert!(
                self.real.record_restored(k.of, CachedPageId(p)),
                "it stands behind what is near"
            );
            self.naive.get_mut(&w[..d]).unwrap().device_page = Some(p);
            self.seen[3] += 1;
        }
        self.check();
    }

    fn turn(&mut self, d: &mut Dice) {
        let some = |b: &Both, d: &mut Dice| {
            b.naive
                .keys()
                .nth(d.below(b.naive.len().max(1)))
                .cloned()
                .unwrap_or_default()
        };
        match d.below(13) {
            0..=3 => {
                let mut w = some(self, d);
                w.truncate(d.below(6));
                w.extend((0..=d.below(4)).map(|_| d.below(3) as u32));
                let stop = if d.below(3) == 0 {
                    1 + d.below(w.len())
                } else {
                    0
                };
                let most = if d.below(4) == 0 {
                    d.below(w.len())
                } else {
                    w.len()
                };
                self.put_from(&w, d.below(2) == 0, stop, most);
            }
            4 | 5 => {
                let read = self.pages_in_use(d);
                self.copy_out(1 + d.below(5), |p| !read.contains(&p));
            }
            6 if !self.copies_in_flight.is_empty() && d.below(3) == 0 => {
                let i = d.below(self.copies_in_flight.len());
                self.copy_off(i);
            }
            6 | 7 if !self.copies_in_flight.is_empty() => {
                let i = d.below(self.copies_in_flight.len());
                self.copy_ends(i);
            }
            8 | 9 => {
                let read = self.pages_in_use(d);
                let (rest, any) = self.may_leave(&read);
                let ok = self.real.evict(|p| !read.contains(&p));
                let had = self.naive.len();
                let in_host_cache =
                    |b: &Self| b.naive.values().filter(|k| k.host_places.is_some()).count();
                let had_in_host_cache = in_host_cache(self);
                self.told();
                assert_eq!(ok, any, "a page that nobody reads is found, and no other");
                assert!(
                    !rest || (in_host_cache(self) == had_in_host_cache && self.naive.len() == had),
                    "with a copy there nothing is lost"
                );
            }
            10 if d.below(3) == 0 => {
                let w = some(self, d);
                if let Some(p) = self.naive.get(&w).and_then(|k| k.device_page) {
                    self.real.invalidate(&[p, 7_777]);
                    self.told();
                    assert!(
                        !self.naive.keys().any(|v| v.starts_with(&w)),
                        "with a page goes all behind it, near and far"
                    );
                }
            }
            10 => {
                let alone = |b: &Self| b.naive.values().filter(|k| k.device_page.is_none()).count();
                let had = alone(self);
                let stays = |step: u64| step.is_multiple_of(3);
                let only: Vec<_> = self
                    .naive
                    .iter()
                    .filter(|(_, k)| {
                        k.device_page.is_some()
                            && !stays(k.of.step)
                            && k.host_places.is_some_and(|p| p.recurrent_state.is_some())
                    })
                    .map(|(w, k)| (w.clone(), k.host_places))
                    .collect();
                let ok = self.real.make_host_cache_room(stays);
                self.told();
                assert!(
                    only.iter()
                        .all(|(w, host_places)| self.naive[w].host_places == *host_places),
                    "a copy with the only state stays"
                );
                self.only += only.len();
                for (w, k) in self
                    .naive
                    .iter()
                    .filter(|(_, k)| self.real.order().is_host_only(k.of.mark))
                {
                    let recurrent_state = k.host_places.and_then(|p| p.recurrent_state);
                    assert!(
                        k.device_page.is_some() && recurrent_state.is_some() && !stays(k.of.step),
                        "{w:?} has something to give"
                    );
                }
                assert!(ok || had == 0, "one that lies far alone can go");
            }
            11 => {
                // A conversation goes on and rests, and all that waits is copied, up to its end.
                let mut w = some(self, d);
                w.push(d.below(3) as u32);
                if self.put(&w, true) {
                    self.copy_out(9, |_| true);
                    while !self.copies_in_flight.is_empty() {
                        self.copy_ends(0);
                    }
                }
            }
            _ => {
                // A text with something to restore, if there is one.
                let host_only: Vec<_> = self
                    .naive
                    .iter()
                    .filter(|(_, k)| k.device_page.is_none())
                    .map(|(w, _)| w.clone())
                    .collect();
                let w = if host_only.is_empty() {
                    some(self, d)
                } else {
                    host_only[d.below(host_only.len())].clone()
                };
                self.fetch(&w, 1 + d.below(5));
            }
        }
    }
}

#[test]
fn random_calls_beside_a_naive_list() {
    let (mut seen, mut most, mut gave, mut recurrent_states, mut only, mut beside) =
        ([0; 6], 0, 0, 0, 0, 0);
    for seed in 1..=600_u64 {
        let mut d = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let mut b = Both::new(14, 20);
        for turn in 0..70 {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.turn(&mut d)));
            assert!(r.is_ok(), "seed {seed}, turn {turn}");
        }
        (0..6).for_each(|i| seen[i] += b.seen[i]);
        most = most.max(b.most_both);
        gave += b.gave;
        recurrent_states += b.recurrent_states;
        only += b.only;
        beside += b.beside;
    }
    println!("pages in, rested, left with their text, came back, ends that came late, copies called off: {seen:?}");
    assert!(
        seen.iter().all(|&n| n > 100),
        "each came to pass often: {seen:?}"
    );
    assert!(
        gave > 100 && recurrent_states > 50,
        "copies gave way while their pages stayed: {gave}; states of former ends: {recurrent_states}"
    );
    assert!(only > 100, "a copy had the only state: {only}");
    assert!(
        beside > 1_000,
        "equal pages stood beside each other: {beside}"
    );
    assert!(most > 3, "pages lay on both sides: {most} at the most");
}

/// A conversation of four pages whose copies are done.
fn offloaded_chat(b: &mut Both) -> Vec<u32> {
    let w = vec![1, 2, 3, 4];
    assert!(b.put(&w, true));
    assert_eq!(b.copy_out(9, |_| true), 4);
    while !b.copies_in_flight.is_empty() {
        assert!(b.copy_ends(0));
    }
    w
}

#[test]
fn a_chat_goes_out_and_comes_back_and_its_old_pages_are_anothers() {
    let mut b = Both::new(4, 8);
    let w = offloaded_chat(&mut b);
    for left in (0..4).rev() {
        assert!(b.real.evict(|_| true));
        b.told();
        assert_eq!(b.front(&w), left, "from its end, a page at a time");
    }
    assert!(!b.real.evict(|_| true), "nobody is near");
    b.told();
    assert!(
        b.put(&[9, 9, 9, 9], true),
        "its pages are given to another chat"
    );
    let r = b.real.reach(&bytes(&w), 16, 1, false, |_| false);
    assert_eq!(
        (r.device_pages, r.missing.len()),
        (0, 4),
        "its marks stand, though another has their pages"
    );
    while b.free[0].len() < 4 {
        assert!(b.real.evict(|_| true));
        b.told();
    }
    b.fetch(&w, 4);
    assert_eq!(b.front(&w), 4);
}

#[test]
fn a_late_end_names_nobody_else() {
    let mut b = Both::new(4, 4);
    assert!(b.put(&[1], true));
    assert_eq!(b.copy_out(9, |_| true), 1);
    let (old, places) = b.copies_in_flight[0];
    b.real.invalidate(&[b.naive[&vec![1]].device_page.unwrap()]);
    b.told();
    assert!(b.put(&[2], true));
    let new = b.naive[&vec![2]].of;
    assert_eq!(old.mark, new.mark, "the number is given again");
    assert_ne!(old.step, new.step);
    assert_eq!(b.copy_out(1, |_| true), 1, "that one is on its way too");
    assert!(
        !b.real.record_offloaded(old, places),
        "the copy of the text that is gone says nothing of the one that has its number"
    );
    assert!(!b.real.record_restored(old, CachedPageId(3)));
    b.check();
}

#[test]
fn a_chat_goes_out_from_its_end_and_not_while_it_runs() {
    let mut b = Both::new(8, 8);
    assert!(b.put(&[1, 2, 3], true) && b.put(&[1, 2, 5], false));
    let page = |b: &Both, w: &[u32]| b.naive[w].device_page.unwrap();
    let in_use = page(&b, &[1, 2, 3]);
    let out = b.next(2, |p| p != in_use);
    let device_pages: Vec<u32> = out.iter().map(|g| g.device_page).collect();
    assert_eq!(
        device_pages,
        [page(&b, &[1, 2, 5]), page(&b, &[1, 2])],
        "the text that nobody reads, from its end"
    );
    b.real.retry_mark_offload(out[1].mark_id);
    let out = b.next(9, |_| true);
    assert_eq!(
        out[0].device_page,
        page(&b, &[1, 2]),
        "a copy that came to nothing goes first"
    );
    assert_eq!(
        out.iter()
            .filter(|g| g.device_page == page(&b, &[1, 2]))
            .count(),
        1,
        "and once"
    );
    assert!(b.next(9, |_| true).is_empty());
}

#[test]
fn the_state_alone_is_fetched_when_all_pages_are_on_the_device() {
    let mut b = Both::new(4, 4);
    let w = offloaded_chat(&mut b);
    let r = b.real.reach(&bytes(&w), 16, 1, true, |_| false);
    assert_eq!(
        (r.device_pages, r.pages, r.missing.len(), r.recurrent_state),
        (4, 4, 0, b.naive[&w].host_places.unwrap().recurrent_state)
    );
    assert!(r.recurrent_state.is_some());
}

#[test]
fn the_step_of_a_host_only_page_stays_held() {
    let mut b = Both::new(4, 4);
    let w = offloaded_chat(&mut b);
    for _ in 0..4 {
        assert!(b.real.evict(|_| true));
        assert!(
            b.real.next_evicted_step().is_none(),
            "the step was let go with the near page"
        );
        b.told();
    }
    let r = b.real.reach(&bytes(&w), 16, 1, true, |_| false);
    let (held, number) = b
        .real
        .step_of(&r, Ghost::assume_new())
        .expect("the step that the chat goes on from");
    assert_eq!(
        (r.device_pages, r.pages, number),
        (0, 4, b.naive[&w].of.step)
    );
    // The run still has the step, and by that number: a request goes on from it.
    assert_eq!(
        b.line.step_number(held.step_handle()),
        Some(number as usize)
    );
}

#[test]
fn a_text_that_lost_its_end_is_copied_from_where_it_ends_now() {
    let mut b = Both::new(4, 4);
    assert!(b.put(&[1, 2, 3], true));
    // It grew: the first two pages are no longer ends.
    assert!(b.next(9, |_| false).is_empty());
    b.real
        .invalidate(&[b.naive[&vec![1, 2, 3]].device_page.unwrap()]);
    b.told();
    assert_eq!(b.copy_out(9, |_| true), 2, "the two that are left");
}

/// Evicts every page from the GPU, one by one, and checks that no text in the host cache is lost
/// with them.
fn card_is_emptied(b: &mut Both, texts: usize) {
    while b.real.evict(|_| true) {
        b.told();
        assert_eq!(
            b.naive.len(),
            texts,
            "a text left the host's memory with the card's"
        );
    }
    b.told();
    assert!(
        b.naive.values().all(|k| k.device_page.is_none()),
        "a page is forgotten on the card"
    );
}

#[test]
fn a_chat_that_comes_back_and_rests_again_is_not_lost() {
    let mut b = Both::new(4, 8);
    let w = offloaded_chat(&mut b);
    card_is_emptied(&mut b, 4);
    // It is restored, and evicted from the GPU again, without one more token.
    b.fetch(&w, 4);
    card_is_emptied(&mut b, 4);
    // It has a request slot when room is asked for, and rests afterwards.
    b.fetch(&w, 4);
    assert!(!b.real.evict(|_| false));
    b.told();
    card_is_emptied(&mut b, 4);
}

#[test]
fn a_chat_that_lost_what_it_grew_by_is_not_lost() {
    let mut b = Both::new(5, 8);
    let w = offloaded_chat(&mut b);
    assert!(b.put(&[1, 2, 3, 4, 5], false));
    b.real
        .invalidate(&[b.naive[&vec![1, 2, 3, 4, 5]].device_page.unwrap()]);
    b.told();
    card_is_emptied(&mut b, 4);
    assert_eq!(b.front(&w), 0);
}

#[test]
fn a_chat_that_grew_while_it_was_copied_is_copied_to_its_front() {
    let mut b = Both::new(8, 8);
    assert!(b.put(&[1, 2, 3], true));
    assert_eq!(b.copy_out(1, |_| true), 1, "its end alone");
    assert!(b.put(&[1, 2, 3, 4], true));
    let (first, second) = (b.copy_out(9, |_| true), b.copy_out(9, |_| true));
    assert_eq!(
        first + second,
        3,
        "the new end, and the two that were left when it stopped"
    );
}

/// Copies all that waits, and ends the copies.
fn all_offloaded(b: &mut Both) {
    b.copy_out(99, |_| true);
    while !b.copies_in_flight.is_empty() {
        b.copy_ends(0);
    }
}

/// How many states are in the host's memory.
fn host_states(b: &Both) -> usize {
    b.naive
        .values()
        .filter(|k| k.host_places.is_some_and(|p| p.recurrent_state.is_some()))
        .count()
}

#[test]
fn a_chat_that_runs_its_answer_again_beside_the_old_one_keeps_one_state_in_the_host() {
    let mut b = Both::new(30, 60);
    let mut w = vec![1];
    assert!(b.put(&w, true));
    all_offloaded(&mut b);
    for round in 0..6 {
        let asked = w.len();
        // The answer, with no state after it: the next round runs it again from where the question
        // ended.
        w.push(50 + round);
        assert!(b.put(&w, false));
        w.push(10 + round);
        assert!(b.put_from(&w, true, 0, asked));
        assert_eq!(
            b.beside,
            round as usize + 1,
            "the answer stands there twice"
        );
        all_offloaded(&mut b);
        assert_eq!(
            host_states(&b),
            1,
            "round {round}: the state that the chat came from is of no more use"
        );
    }
    // Texts with other tokens diverge there: the state stays for both.
    let fork = w.len();
    w.push(70);
    assert!(b.put(&w, true));
    w[fork] = 71;
    assert!(b.put(&w, true));
    all_offloaded(&mut b);
    assert_eq!(
        host_states(&b),
        3,
        "the place where they part, and two ends"
    );
}

/// **A conversation whose end is in the host's memory is restored whole, even if a sibling has more
/// of its first tokens on the GPU**: the way that takes it farthest is its own, and what it lacks
/// is counted on that way.
#[test]
fn a_sibling_that_lies_here_keeps_no_chat_in_the_hosts_memory() {
    let mut b = Both::new(20, 20);
    let w: Vec<u32> = (1..=10).collect();
    assert!(b.put(&w, false));
    all_offloaded(&mut b);
    for _ in 0..5 {
        assert!(b.real.evict(|_| true));
        b.told();
    }
    assert_eq!(
        b.front(&w),
        5,
        "its last five pages lie in the host's memory alone"
    );
    // The sibling ran six of these pages itself, and goes on with another token.
    assert!(b.put_from(&[1, 2, 3, 4, 5, 6, 77], false, 0, 0));
    assert_eq!(b.beside, 1, "it parts from the first way at its first page");
    let r = b
        .real
        .reach(&bytes(&w), w.len() * PAGE, b.now, false, |_| false);
    assert_eq!(
        (r.pages, r.device_pages, r.missing.len()),
        (10, 5, 5),
        "how far it goes, what is here on that way, what comes"
    );
}

/// The pages on the GPU that the way `w` has, by the naive list, from its page number `from` on,
/// counted from 1.
fn pages_from(b: &Both, w: &[u32], from: usize) -> Vec<u32> {
    (from..=w.len())
        .filter_map(|d| b.naive[&w[..d]].device_page)
        .collect()
}

/// **Of two ways that go equally far, the one on the GPU is taken**, whichever of the two it is, so
/// nothing has to be restored.
#[test]
fn of_two_equal_ways_the_one_on_the_card_is_taken() {
    let w: Vec<u32> = (1..=10).collect();
    // It is next to the first way from its first page on.
    let second: Vec<u32> = std::iter::once(w[0] + BESIDE)
        .chain(w[1..].iter().copied())
        .collect();
    for (here, gone) in [(&w, &second), (&second, &w)] {
        let mut b = Both::new(20, 20);
        assert!(b.put(&w, false) && b.put_from(&w, false, 0, 0));
        all_offloaded(&mut b);
        let half = pages_from(&b, gone, 6);
        for _ in 0..5 {
            assert!(b.real.evict(|p| half.contains(&p)));
            b.told();
        }
        assert_eq!((b.front(here), b.front(gone)), (10, 5));
        let r = b
            .real
            .reach(&bytes(&w), w.len() * PAGE, b.now, false, |_| false);
        assert_eq!(
            (r.pages, r.device_pages, r.missing.len()),
            (10, 10, 0),
            "{here:?} lies here"
        );
    }
}

/// **A lookup finds the way on the GPU**, even if an equal one that goes farther is only in the
/// host's memory.
#[test]
fn a_look_finds_the_equal_way_that_lies_on_the_card() {
    let mut b = Both::new(20, 20);
    let w: Vec<u32> = (1..=10).collect();
    assert!(b.put(&w, false));
    all_offloaded(&mut b);
    while b.front(&w) > 0 {
        assert!(b.real.evict(|_| true));
        b.told();
    }
    assert!(b.put_from(&w[..6], false, 0, 0));
    let r = b
        .real
        .look(&bytes(&w), w.len() * PAGE, b.now, 0, |_, _, _| true);
    assert_eq!(
        (r.matched_bytes, r.longest_match_bytes),
        (6 * PAGE, 10 * PAGE),
        "what lies here, and how far the text is known at all"
    );
}

/// Runs a random load on `t`, call by call, and returns what each call answered.
fn answers<C: PrefixMarks>(mut t: C, seed: u64) -> Vec<String> {
    let (mut line, mut d, mut log) = (
        run(),
        Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1),
        Vec::new(),
    );
    let (mut texts, mut free): (Vec<Vec<u32>>, Vec<u32>) = (vec![], (0..14).rev().collect());
    for now in 0..60_u64 {
        let mut w = texts
            .get(d.below(texts.len().max(1)))
            .cloned()
            .unwrap_or_default();
        w.truncate(d.below(6));
        w.extend((0..=d.below(3)).map(|_| d.below(3) as u32));
        let text = bytes(&w);
        match d.below(6) {
            0..=2 => {
                let root = line
                    .register(
                        ReqId(now),
                        text.clone(),
                        Ghost::assume_new(),
                        Ghost::assume_new(),
                        Ghost::assume_new(),
                    )
                    .ok()
                    .unwrap();
                let marks: Vec<u32> = (0..w.len() as u32 - 1).collect();
                let on = [&root];
                let parents = [(0_u64, &on[..])];
                let l = StepsToLink {
                    parents: &parents,
                    take: LinkInputs::Input {
                        root: &root,
                        lo: 0,
                        hi: w.len() as u32,
                    },
                    marks: &marks,
                };
                assert!(line.check_link(&l).is_ok());
                for (n, step) in line.link(&l).into_iter().enumerate() {
                    let upto = &text[..(n + 1) * PAGE];
                    let coral_runtime_execution::session::control::marks::MarkLookup {
                        place: f,
                        matched_bytes: len,
                        ..
                    } = t.look(upto, n * PAGE, now, 0, |_, _, _| true);
                    // A page whose tokens are there already is added next to the equal one in one
                    // of three cases.
                    let known = t
                        .look(upto, upto.len(), now, 0, |_, _, _| true)
                        .matched_bytes;
                    if len != n * PAGE || known == upto.len() && d.below(3) > 0 || free.is_empty() {
                        continue;
                    }
                    let page = free.pop().unwrap();
                    let (number, recurrent_state) =
                        (line.step_number(&step).unwrap() as u64, d.below(2) == 0);
                    let held = line.claim(step).ok().unwrap();
                    let new = PagePut {
                        tail: &upto[n * PAGE..],
                        number,
                        pages: &[page],
                        recurrent_state,
                        diverges: false,
                        now,
                    };
                    match t.put(Ghost::assume_new(), &f, Ghost::assume_new(), held, &new) {
                        Ok(()) => log.push(format!("in {page}")),
                        Err(_) => free.push(page),
                    }
                }
                texts.push(w);
            }
            3 => {
                let read = d.below(4) as u32;
                log.push(format!("room {}", t.evict(|p| p % 4 != read || read == 3)));
            }
            4 if d.below(3) == 0 => t.invalidate(&[d.below(14) as u32]),
            _ => {
                let coral_runtime_execution::session::control::marks::MarkLookup {
                    place: f,
                    matched_bytes: len,
                    last,
                    longest_match_bytes: most,
                    diverges: parts,
                } = t.look(&text, text.len(), now, 0, |_, _, _| true);
                let n = t.whole_pages(&f, Ghost::assume_new());
                let mut way = vec![];
                t.way(&f, Ghost::assume_new(), n, 0, &mut way);
                let farthest = t.farthest(&f, Ghost::assume_new(), |s| s % 3 != 0);
                let end = t
                    .step(&f, Ghost::assume_new(), n)
                    .map(|(_, number, recurrent_state, page)| (number, recurrent_state, page));
                log.push(format!(
                    "{w:?}: {len} of {most} {last:?} {way:?} {farthest} {end:?} {parts}"
                ));
            }
        }
        let mut gone = vec![];
        t.gone(0, &mut gone, Ghost::assume_new());
        let mut steps = 0;
        while t.next_evicted_step().is_some() {
            steps += 1;
        }
        if steps > 0 {
            log.push(format!(
                "left {:?}",
                gone.iter()
                    .map(|g| (g.page, g.state_step))
                    .collect::<Vec<_>>()
            ));
            free.extend(gone.iter().map(|g| g.page));
        }
    }
    log
}

#[test]
fn without_a_host_cache_it_is_the_tree_itself() {
    let tree = || -> MarkTree { mark_tree(PAGE, 1, Ghost::assume_new()).unwrap() };
    let (mut calls, mut rooms) = (0, 0);
    for seed in 1..=200 {
        let plain = answers(tree(), seed);
        assert_eq!(
            answers(TieredMarks::new(tree(), 150, 14, 0, 0).unwrap(), seed),
            plain,
            "seed {seed}"
        );
        calls += plain.len();
        rooms += plain.iter().filter(|x| x.starts_with("left")).count();
    }
    println!("the same answers {calls} times, pages left {rooms} times");
    assert!(
        calls > 5_000 && rooms > 500,
        "the load did something: {calls}, {rooms}"
    );
}

#[test]
fn only_what_was_copied_leaves_when_that_is_asked() {
    let mut b = Both::new(6, 8);
    assert!(b.put(&[1, 2], true) && b.put(&[3, 4], true));
    assert!(
        !b.real.evict_offloaded_page(|_| true),
        "nothing lies far yet"
    );
    b.told();
    // The older text's end is copied, and the page before it is still being copied.
    assert_eq!(b.copy_out(2, |_| true), 2);
    assert!(b.copy_ends(0));
    assert!(b.real.evict_offloaded_page(|_| true));
    b.told();
    assert_eq!(
        (b.front(&[1, 2]), b.naive.len()),
        (1, 4),
        "its end left the card, and every text is there"
    );
    assert!(
        !b.real.evict_offloaded_page(|_| true),
        "the next one's copy is not over"
    );
    b.told();
}

#[test]
fn device_pages_are_a_prefix() {
    let mut b = Both::new(4, 4);
    let w = offloaded_chat(&mut b);
    // Another conversation goes on from its second page and is only on the GPU: the prefix that
    // both share stays.
    for _ in 0..2 {
        assert!(b.real.evict(|_| true));
        b.told();
    }
    assert!(b.put(&[1, 2, 7], true));
    assert!(b.real.evict(|_| true));
    b.told();
    assert_eq!(
        (b.front(&w), b.naive.contains_key(&vec![1, 2, 7])),
        (2, false),
        "the second page has a near one behind it, so that one goes first"
    );
    let third = b.naive[&w[..3]].of;
    let fourth = b.naive[&w[..4]].of;
    assert!(
        !b.real.record_restored(fourth, CachedPageId(3)),
        "the page before it is far"
    );
    assert!(b.real.record_restored(third, CachedPageId(3)));
}

#[test]
fn a_host_only_mark_goes_with_all_behind_it() {
    let mut b = Both::new(4, 4);
    let w = offloaded_chat(&mut b);
    for _ in 0..4 {
        assert!(b.real.evict(|_| true));
        b.told();
    }
    // Its last state goes, and no request could go on from the rest.
    assert!(b.real.make_host_cache_room(|_| true));
    b.told();
    assert_eq!(b.naive.len(), 0);
    assert!(!b.real.make_host_cache_room(|_| true));
    b.look(&w);
}

/// A text's end was copied and left the GPU, and the page before it has no copy. No page can be
/// copied, as when the host's memory is full, and one more page is needed on the GPU.
#[test]
fn a_page_with_host_only_ones_behind_it_can_leave_the_device() {
    let mut b = Both::new(3, 8);
    assert!(b.put(&[1, 2, 3], false));
    assert_eq!(b.copy_out(1, |_| true), 1);
    assert!(b.copy_ends(0) && b.real.evict(|_| true));
    b.told();
    assert_eq!(b.front(&[1, 2, 3]), 2, "its end left the card and lies far");
    assert!(
        b.real.evict(|_| true),
        "nobody reads the page before it, and it is not given"
    );
    b.told();
    assert_eq!(
        (b.front(&[1, 2, 3]), b.free[0].len(), b.naive.len()),
        (1, 2, 1),
        "with it went what lay far behind it"
    );
}

/// A small load that runs long: there is room on the GPU, so nothing is copied and no room is asked
/// for. 100,000 pages come and go.
#[test]
fn a_small_load_that_runs_long_leaves_no_longer_lists_than_marks() {
    let mut b = Both::new(16, 8);
    for turn in 0..20_000_u32 {
        let w = [turn, 1, 2, 3, 4];
        assert!(b.put(&w, false));
        b.real.invalidate(&[b.naive[&w[..1]].device_page.unwrap()]);
        b.told();
    }
    assert_eq!(b.seen[0], 100_000);
    assert!(
        b.real.order().waiting() <= MARKS,
        "{} entries for {MARKS} marks",
        b.real.order().waiting()
    );
}

#[test]
fn a_host_place_that_a_mark_has_is_no_others() {
    let mut b = Both::new(4, 4);
    assert!(b.put(&[1], true) && b.put(&[2], true));
    assert_eq!((b.copy_out(1, |_| true), b.copy_out(1, |_| true)), (1, 1));
    let ((one, place), (two, other)) = (b.copies_in_flight[0], b.copies_in_flight[1]);
    assert!(b.real.record_offloaded(one, place));
    assert!(
        !b.real.record_offloaded(two, place),
        "the place is another mark's"
    );
    assert!(
        !b.real.record_offloaded(
            two,
            HostCachePlaces {
                recurrent_state: Some(u32::MAX),
                ..other
            }
        ),
        "there is no such place for a state"
    );
    assert!(b.real.record_offloaded(two, other));
}

#[test]
fn a_copy_that_was_called_off_does_not_end_well() {
    let mut b = Both::new(4, 4);
    assert!(b.put(&[1], true));
    assert_eq!(b.copy_out(1, |_| true), 1);
    let (of, places) = b.copies_in_flight[0];
    b.copy_off(0);
    assert!(
        !b.real.record_offloaded(of, places),
        "its place is given back already"
    );
    assert_eq!(b.copy_out(1, |_| true), 1, "and it goes once more");
    assert!(b.copy_ends(0));
}

/// Room is made from a text without a copy before one whose end is already in the host cache: with
/// the page of that one, more would be lost than the page itself.
#[test]
fn what_was_copied_in_part_leaves_the_card_last() {
    let mut b = Both::new(4, 8);
    assert!(b.put(&[1, 2], false));
    assert_eq!(b.copy_out(1, |_| true), 1);
    assert!(b.copy_ends(0) && b.real.evict(|_| true));
    b.told();
    assert!(b.put(&[5], false) && b.put(&[6], false));
    let mut left = vec![];
    while b.real.evict(|_| true) {
        b.told();
        left.push([&[5][..], &[6], &[1], &[1, 2]].map(|w| b.naive.contains_key(w)));
    }
    b.told();
    let want = [
        [false, true, true, true],
        [false, false, true, true],
        [false; 4],
    ];
    assert_eq!(left, want, "the oldest one without a copy first");
}

/// A text that a request comes back to is the last one to leave the host's memory, its end before
/// its first pages.
#[test]
fn what_is_wanted_leaves_the_hosts_memory_last() {
    [true, false]
        .into_iter()
        .for_each(what_is_wanted_leaves_last);
}

/// `comes`: the copy back to the GPU starts at once, and whoever needs its places waits for it.
/// Otherwise the request waits for a request slot, and nothing waits for it.
fn what_is_wanted_leaves_last(comes: bool) {
    let mut b = Both::new(4, 8);
    for w in [[1, 2], [3, 4]] {
        assert!(b.put(&w, true));
        assert_eq!(b.copy_out(2, |_| true), 2);
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
    }
    card_is_emptied(&mut b, 4);
    let r = b.real.reach(&bytes(&[1, 2]), 2 * PAGE, 9, false, |_| false);
    r.missing
        .iter()
        .rev()
        .for_each(|m| b.real.is_wanted(m.mark_id, comes));
    assert_eq!(b.real.next_removal_is_awaited(), comes);
    let mut left = vec![];
    while b.real.make_host_cache_room(|_| true) {
        b.told();
        left.push(b.naive.len());
        if left.len() == 1 {
            assert!(
                b.naive.keys().all(|w| w[0] == 1),
                "the other text went first"
            );
        }
    }
    assert_eq!(left, [2, 0], "a text at a time, with its last state");
}

#[test]
fn a_state_in_the_middle_of_a_text_does_not_go() {
    let mut b = Both::new(4, 4);
    assert!(b.put(&[1, 2, 3], true));
    let recurrent_states: Vec<_> = b
        .next(9, |_| true)
        .iter()
        .map(|g| (g.place, g.recurrent_state))
        .collect();
    assert_eq!(
        recurrent_states,
        [(2, true), (1, false), (0, false)],
        "the end's alone"
    );
}

/// A text without states leaves the host's memory page by page, from its end.
#[test]
fn a_text_without_states_goes_page_by_page() {
    let mut b = Both::new(3, 4);
    assert!(b.put(&[1, 2, 3], false));
    assert_eq!(b.copy_out(9, |_| true), 3);
    while !b.copies_in_flight.is_empty() {
        assert!(b.copy_ends(0));
    }
    card_is_emptied(&mut b, 3);
    for left in (0..3).rev() {
        assert!(b.real.make_host_cache_room(|_| true));
        b.told();
        assert_eq!(b.naive.len(), left);
    }
}

/// A conversation grew, and the copy of what it grew by is cancelled. The state at its former end
/// stays in the host's memory until the new one is there.
#[test]
fn a_copy_that_was_called_off_costs_no_state() {
    let mut b = Both::new(4, 8);
    let recurrent_states = |b: &Both| {
        b.naive
            .iter()
            .filter(|(_, k)| k.host_places.is_some_and(|p| p.recurrent_state.is_some()))
            .map(|(w, _)| w.len())
            .collect::<Vec<_>>()
    };
    assert!(b.put(&[1, 2], true));
    assert_eq!(b.copy_out(9, |_| true), 2);
    while !b.copies_in_flight.is_empty() {
        assert!(b.copy_ends(0));
    }
    assert!(b.put(&[1, 2, 3, 4], true));
    assert_eq!(b.copy_out(9, |_| true), 2);
    while !b.copies_in_flight.is_empty() {
        b.copy_off(b.copies_in_flight.len() - 1);
    }
    assert_eq!(
        (recurrent_states(&b), b.recurrent_states),
        (vec![2], 0),
        "a copy that did not come took none"
    );
    // Even if the GPU no longer has a state, the conversation goes on from there.
    assert_eq!(
        b.real
            .reach(&bytes(&[1, 2, 3, 4]), 4 * PAGE, 9, true, |_| false)
            .pages,
        2
    );
    assert_eq!(b.copy_out(9, |_| true), 2);
    while !b.copies_in_flight.is_empty() {
        assert!(b.copy_ends(0));
    }
    assert_eq!((recurrent_states(&b), b.recurrent_states), (vec![4], 1));
}

/// A text lost its end in the host's memory, and with it everything that was only there. The rest
/// of it on the GPU, which has no copy and ends one or two pages earlier, is copied with its own
/// last state.
#[test]
fn what_is_left_of_a_text_goes_with_its_own_state() {
    for left_the_card in 1..=2 {
        let mut b = Both::new(4, 4);
        assert!(b.put(&[1, 2, 3], true));
        assert_eq!(b.copy_out(2, |_| true), 2);
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
        for _ in 0..left_the_card {
            assert!(b.real.evict(|_| true));
            b.told();
        }
        assert!(b.real.make_host_cache_room(|_| true));
        b.told();
        assert_eq!(b.naive.len(), 3 - left_the_card);
        let recurrent_states: Vec<_> = b
            .next(9, |_| true)
            .iter()
            .map(|g| (g.place, g.recurrent_state))
            .collect();
        assert_eq!(
            recurrent_states,
            [(0, true)],
            "{left_the_card} pages had left the card"
        );
    }
}

/// Two texts diverge, and one of them has its end only in the host's memory: the state where they
/// diverge is still copied.
#[test]
fn a_host_only_text_counts_where_two_part() {
    let mut b = Both::new(8, 8);
    assert!(b.put(&[1, 2, 3], true) && b.put(&[1, 2, 4], true));
    assert_eq!(b.copy_out(1, |_| true), 1);
    assert!(b.copy_ends(0) && b.real.evict(|_| true));
    b.told();
    assert_eq!(b.front(&[1, 2, 3]), 2, "the first one's end left the card");
    let goes: Vec<_> = b
        .next(1, |_| true)
        .iter()
        .map(|g| (g.place, g.recurrent_state))
        .collect();
    assert_eq!(goes, [(1, true)]);
}

/// Two conversations begin with the same tokens. The state where they diverge is copied too: if one
/// of them loses the state at its own end, it goes on from there, and so does a third one.
#[test]
fn the_state_where_two_texts_part_goes_too() {
    let mut b = Both::new(8, 8);
    assert!(b.put(&[1, 2, 3], true) && b.put(&[1, 2, 4], true));
    let mut recurrent_states: Vec<_> = b
        .next(9, |_| true)
        .iter()
        .map(|g| (g.place, g.recurrent_state))
        .collect();
    recurrent_states.sort_unstable();
    assert_eq!(
        recurrent_states,
        [(0, false), (1, true), (2, true), (2, true)]
    );
}

/// A second conversation begins with the same tokens as the first and stops where the two diverge,
/// because no state is there. It evicts the pages of the first one and leaves its own there, with
/// that state, so only one text follows it. The state is still copied to the host's memory and
/// stays there as the text grows. The first conversation and a third one go on from it, and no
/// other text loses pages.
#[test]
fn the_state_where_a_request_stopped_for_others_goes_and_stays() {
    let mut b = Both::new(8, 12);
    let all_out = |b: &mut Both| {
        while b.copy_out(1, |_| true) > 0 {}
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
    };
    let recurrent_states = |b: &Both| -> Vec<Vec<u32>> {
        b.naive
            .iter()
            .filter(|(_, k)| k.host_places.is_some_and(|p| p.recurrent_state.is_some()))
            .map(|(w, _)| w.clone())
            .collect()
    };
    assert!(b.put(&[1, 2, 3], true));
    all_out(&mut b);
    b.real
        .invalidate(&[b.naive[&vec![1]].device_page.expect("it is on the card")]);
    b.told();
    assert!(
        b.naive.is_empty(),
        "the first one's pages are out, and its copies with them"
    );
    assert!(b.put_from(&[1, 2, 4], true, 2, 3));
    all_out(&mut b);
    assert_eq!(
        recurrent_states(&b),
        [vec![1, 2], vec![1, 2, 4]],
        "the end's, and the one where they part"
    );
    assert!(b.put(&[1, 2, 4, 5, 6], true));
    all_out(&mut b);
    assert_eq!(
        recurrent_states(&b),
        [vec![1, 2], vec![1, 2, 4, 5, 6]],
        "of the text that grew the former end's went alone"
    );
    // Other requests need the room on the GPU. Then the first conversation comes back, and a third
    // one.
    card_is_emptied(&mut b, 5);
    for w in [&[1, 2, 3][..], &[1, 2, 7]] {
        let text = bytes(w);
        let r = b.real.reach(&text, text.len(), b.now, true, |_| false);
        assert_eq!(
            (r.pages, r.recurrent_state.is_some()),
            (2, true),
            "{w:?} goes on from where they part"
        );
        b.fetch(w, 2);
        assert!(b.put(w, true));
        all_out(&mut b);
    }
    assert_eq!(
        recurrent_states(&b),
        [
            vec![1, 2],
            vec![1, 2, 3],
            vec![1, 2, 4, 5, 6],
            vec![1, 2, 7]
        ],
        "nobody else lost any"
    );
}

/// The same when the text ended there as it was copied and grew afterwards: the state is that of
/// its former end, and stays for the other conversations.
#[test]
fn the_state_where_a_request_stopped_stays_as_its_own_text_grows() {
    let mut b = Both::new(8, 8);
    for (w, stop) in [(&[1, 2][..], 2), (&[1, 2, 4], 0)] {
        assert!(b.put_from(w, true, stop, w.len()));
        while b.copy_out(1, |_| true) > 0 {}
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
    }
    let recurrent_states = b
        .naive
        .iter()
        .filter(|(_, k)| k.host_places.is_some_and(|p| p.recurrent_state.is_some()))
        .map(|(w, _)| w.len());
    assert_eq!(recurrent_states.collect::<Vec<_>>(), [2, 3]);
}

/// A text's end was copied to the host's memory with its state and was lost there. The rest of the
/// text on the GPU is copied with the state at its new end: without one, no request could go on
/// from there.
#[test]
fn a_text_that_lost_its_end_goes_with_its_last_state() {
    let mut b = Both::new(4, 4);
    assert!(b.put(&[1, 2], true));
    assert_eq!(b.copy_out(1, |_| true), 1);
    assert!(b.copy_ends(0) && b.real.evict(|_| true));
    b.told();
    assert!(b.real.make_host_cache_room(|_| true));
    b.told();
    let recurrent_states: Vec<_> = b
        .next(9, |_| true)
        .iter()
        .map(|g| (g.place, g.recurrent_state))
        .collect();
    assert_eq!(recurrent_states, [(0, true)]);
}

/// A conversation came back and grew. It had left the GPU first, so its copies give up their places
/// before those of a conversation that left later: all at once. Its pages stay on the GPU, and they
/// are copied again only when its text ends at them there.
#[test]
fn the_copies_of_a_text_that_came_back_go_at_once() {
    let mut b = Both::new(5, 8);
    for w in [[1, 2], [3, 4]] {
        assert!(b.put(&w, true));
        assert_eq!(b.copy_out(2, |_| true), 2);
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
    }
    card_is_emptied(&mut b, 4);
    b.fetch(&[1, 2], 2);
    assert!(b.put(&[1, 2, 5], true));
    let in_host_cache = |b: &Both| {
        b.naive
            .iter()
            .filter(|(_, k)| k.host_places.is_some())
            .map(|(w, _)| w.clone())
            .collect::<Vec<_>>()
    };
    // It rests, and what it grew by is copied.
    assert_eq!(b.copy_out(9, |_| true), 1);
    assert!(b.copy_ends(0));
    assert_eq!(
        in_host_cache(&b),
        [vec![1], vec![1, 2], vec![1, 2, 5], vec![3], vec![3, 4]]
    );
    assert!(b.real.make_host_cache_room(|_| true));
    b.told();
    assert_eq!(
        (in_host_cache(&b), b.front(&[1, 2, 5]), b.gave),
        (vec![vec![1, 2, 5], vec![3], vec![3, 4]], 3, 2),
        "its pages stay"
    );
    assert_eq!(
        b.copy_out(9, |_| true),
        0,
        "what gave way is not copied again at once"
    );
    // Then the conversation that is only in the host cache goes, with its last state.
    assert!(b.real.make_host_cache_room(|_| true));
    b.told();
    assert_eq!(in_host_cache(&b), [vec![1, 2, 5]]);
    // The first one's end leaves the GPU. Its text there ends at the page before, so what is left
    // is copied, each page once.
    assert!(b.real.evict(|_| true));
    b.told();
    assert_eq!(b.copy_out(9, |_| true), 2);
    while !b.copies_in_flight.is_empty() {
        assert!(b.copy_ends(0));
    }
    assert_eq!(b.copy_out(9, |_| true), 0, "and not round and round");
    // These copies are new, and their pages have not left the GPU since: they do not give up their
    // places, even if nothing else is left there.
    while b.real.make_host_cache_room(|_| true) {
        b.told();
    }
    assert_eq!(in_host_cache(&b), [vec![1], vec![1, 2]]);
}

/// A conversation rests, comes back, grows and rests again: of its two ends, the host's memory
/// keeps the state at the last one, and nothing is lost for a request that goes on from there.
#[test]
fn the_state_at_a_former_end_gives_way_to_the_new_one() {
    let mut b = Both::new(8, 8);
    let recurrent_states = |b: &Both| {
        b.naive
            .iter()
            .filter(|(_, k)| k.host_places.is_some_and(|p| p.recurrent_state.is_some()))
            .map(|(w, _)| w.len())
            .collect::<Vec<_>>()
    };
    for (n, w) in [&[1, 2][..], &[1, 2, 3, 4], &[1, 2, 3, 4, 5]]
        .into_iter()
        .enumerate()
    {
        assert!(b.put(w, true));
        assert_eq!(
            b.recurrent_states,
            n.saturating_sub(1),
            "nothing goes before the new end does"
        );
        while b.copy_out(1, |_| true) > 0 {}
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
        assert_eq!(
            (recurrent_states(&b), b.recurrent_states),
            (vec![w.len()], n)
        );
    }
}

/// A conversation is back on the GPU, and the GPU gave the place of its state to another, because
/// the host's memory has that state. Then room is needed there: the copy with the only state stays,
/// with its page's, and the others go. The next text to go gives up the rest, and the first one is
/// not named again before its page leaves the GPU.
#[test]
fn the_only_state_of_a_chat_on_the_card_stays_in_the_hosts_memory() {
    let mut b = Both::new(4, 8);
    for w in [[1, 2], [3, 4]] {
        assert!(b.put(&w, true));
        assert_eq!(b.copy_out(2, |_| true), 2);
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
    }
    card_is_emptied(&mut b, 4);
    b.fetch(&[1, 2], 2);
    let in_host_cache = |b: &Both| {
        b.naive
            .iter()
            .filter(|(_, k)| k.host_places.is_some())
            .map(|(w, _)| w.clone())
            .collect::<Vec<_>>()
    };
    assert!(b.real.make_host_cache_room(|_| false));
    b.told();
    assert_eq!(in_host_cache(&b), [vec![1, 2], vec![3], vec![3, 4]]);
    assert_eq!(
        b.real
            .reach(&bytes(&[1, 2]), 2 * PAGE, 9, true, |_| false)
            .pages,
        2,
        "it goes on from its end"
    );
    assert!(b.real.make_host_cache_room(|_| false));
    b.told();
    assert_eq!(in_host_cache(&b), [vec![1, 2]], "the other text goes whole");
    assert!(
        !b.real.make_host_cache_room(|_| false),
        "nobody else is there"
    );
    // Its page leaves the GPU, and from then on it is like any other text in the host cache.
    assert!(b.real.evict(|_| true));
    b.told();
    assert!(b.real.make_host_cache_room(|_| false));
    b.told();
    assert_eq!(b.naive.keys().cloned().collect::<Vec<_>>(), [vec![1]]);
}

/// The same where two texts diverge, one on the GPU and one only in the host's memory: the state
/// from which both could go on stays as long as the GPU does not have it.
#[test]
fn the_only_state_where_two_part_stays_in_the_hosts_memory() {
    let mut b = Both::new(8, 8);
    assert!(b.put(&[1, 2, 3], true) && b.put(&[1, 2, 4], true));
    while b.copy_out(1, |_| true) > 0 {}
    while !b.copies_in_flight.is_empty() {
        assert!(b.copy_ends(0));
    }
    let recurrent_states = |b: &Both| {
        b.naive
            .iter()
            .filter(|(_, k)| k.host_places.is_some_and(|p| p.recurrent_state.is_some()))
            .map(|(w, _)| w.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        recurrent_states(&b),
        [vec![1, 2], vec![1, 2, 3], vec![1, 2, 4]]
    );
    card_is_emptied(&mut b, 4);
    b.fetch(&[1, 2, 3], 3);
    while b.real.make_host_cache_room(|_| false) {
        b.told();
    }
    assert_eq!(
        recurrent_states(&b),
        [vec![1, 2], vec![1, 2, 3]],
        "the text that lay there alone went"
    );
}

/// Two texts diverge, both ends are in the host's memory with their states, and one of them goes
/// from there. The other one's state is still after the page where they diverged, which is now in
/// the middle of one text: that page is copied without its own state.
#[test]
fn a_state_of_another_text_still_counts() {
    let mut b = Both::new(8, 8);
    assert!(b.put(&[1, 2, 3], true) && b.put(&[1, 2, 4], true));
    let page = b.naive[&vec![1, 2]].device_page.unwrap();
    assert_eq!(
        (b.copy_out(1, |_| true), b.copy_out(1, |p| p != page)),
        (1, 1),
        "both ends"
    );
    while !b.copies_in_flight.is_empty() {
        assert!(b.copy_ends(0));
    }
    assert!(b.real.evict(|_| true));
    b.told();
    assert!(b.real.make_host_cache_room(|_| true));
    b.told();
    assert_eq!(
        b.naive.keys().cloned().collect::<Vec<_>>(),
        [vec![1], vec![1, 2], vec![1, 2, 4]]
    );
    let goes: Vec<_> = b
        .next(9, |_| true)
        .iter()
        .map(|g| (g.place, g.recurrent_state))
        .collect();
    assert_eq!(goes, [(1, false), (0, false)]);
}

/// A mark whose copy had the only state gives up that copy as soon as this is no longer so: the GPU
/// has the state again, or a later page of the text took it over.
#[test]
fn who_had_the_only_state_comes_back_into_the_line() {
    for grows in [false, true] {
        let mut b = Both::new(4, 8);
        assert!(b.put(&[1, 2], true));
        assert_eq!(b.copy_out(2, |_| true), 2);
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
        card_is_emptied(&mut b, 2);
        b.fetch(&[1, 2], 2);
        assert!(b.real.make_host_cache_room(|_| false));
        b.told();
        assert!(
            b.real.order().is_host_only(b.naive[&vec![1, 2]].of.mark)
                && !b.real.make_host_cache_room(|_| false)
        );
        if grows {
            assert!(b.put(&[1, 2, 3], true));
            assert_eq!(b.copy_out(9, |_| true), 1);
            assert!(b.copy_ends(0));
        }
        assert!(
            b.real.make_host_cache_room(|_| !grows),
            "its copy can go now"
        );
        b.told();
        assert!(b.naive[&vec![1, 2]].host_places.is_none() && b.front(&[1, 2]) == 2);
    }
}

/// A text ends in a page whose state the GPU had given up, so the page is in the host's memory
/// without one, and the state before it is the last. The text grows, and that state goes too,
/// although it is not right before the new page.
#[test]
fn a_former_state_goes_from_wherever_it_stands() {
    let mut b = Both::new(8, 8);
    assert!(b.put(&[1, 2], true) && b.put(&[1, 2, 3], false));
    let recurrent_states = |b: &Both| {
        b.naive
            .iter()
            .filter(|(_, k)| k.host_places.is_some_and(|p| p.recurrent_state.is_some()))
            .map(|(w, _)| w.len())
            .collect::<Vec<_>>()
    };
    for (w, want) in [(vec![1, 2, 3], 2), (vec![1, 2, 3, 4], 4)] {
        assert!(b.put(&w, true));
        while b.copy_out(1, |_| true) > 0 {}
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
        assert_eq!(recurrent_states(&b), [want]);
    }
}

/// A request waits only for a text's end, because it lacks none of the pages before it. That end is
/// passed over once, and the page before it does not go in its place, because the end would go with
/// it.
#[test]
fn who_is_passed_over_does_not_go_with_the_page_before_it() {
    let mut b = Both::new(4, 8);
    assert!(b.put(&[1, 2], false) && b.put(&[3], false));
    assert_eq!(b.copy_out(9, |_| true), 3);
    while !b.copies_in_flight.is_empty() {
        assert!(b.copy_ends(0));
    }
    card_is_emptied(&mut b, 3);
    b.real.is_wanted(b.naive[&vec![1, 2]].of, true);
    let mut left = vec![];
    while b.real.make_host_cache_room(|_| true) {
        b.told();
        left.push(b.naive.keys().cloned().collect::<Vec<_>>());
    }
    assert_eq!(left, [vec![vec![1], vec![1, 2]], vec![vec![1]], vec![]]);
}

/// The marks whose state is in the host's memory, each as the number of pages of its text up to
/// there.
fn states_there(b: &Both) -> Vec<usize> {
    b.naive
        .iter()
        .filter(|(_, k)| k.host_places.is_some_and(|p| p.recurrent_state.is_some()))
        .map(|(w, _)| w.len())
        .collect()
}

/// A text with checkpoint intervals of two pages, copied whole: its last state goes to the host's
/// memory, and one intermediate checkpoint from each other interval, the later one of the two.
fn with_checkpoint_intervals(device_pages: usize, host_pages: usize) -> Both {
    let mut b = Both::with(device_pages, host_pages, 2);
    assert!(b.put(&[1, 2, 3, 4, 5, 6], true));
    while b.copy_out(1, |_| true) > 0 {}
    while !b.copies_in_flight.is_empty() {
        assert!(b.copy_ends(0));
    }
    assert_eq!(states_there(&b), [2, 4, 6]);
    b
}

/// **A conversation from which the client cut off the end goes on from the state before the cut**,
/// even if all of it was in the host's memory. Without checkpoint intervals it starts from the
/// beginning.
#[test]
fn a_text_that_was_cut_goes_on_from_an_intermediate_checkpoint() {
    let mut b = with_checkpoint_intervals(8, 8);
    card_is_emptied(&mut b, 6);
    let cut = |b: &mut Both| {
        b.real
            .reach(&bytes(&[1, 2, 3, 4, 5, 9]), 6 * PAGE, 9, true, |_| false)
            .pages
    };
    assert_eq!(cut(&mut b), 4);
    let mut b = Both::new(8, 8);
    assert!(b.put(&[1, 2, 3, 4, 5, 6], true));
    while b.copy_out(1, |_| true) > 0 {}
    while !b.copies_in_flight.is_empty() {
        assert!(b.copy_ends(0));
    }
    card_is_emptied(&mut b, 6);
    assert_eq!((states_there(&b), cut(&mut b)), (vec![6], 0));
}

/// Intermediate checkpoints give up their places first, one at a time, and every page stays. A last
/// state never goes this way.
#[test]
fn intermediate_checkpoints_give_their_places_first() {
    let mut b = with_checkpoint_intervals(8, 8);
    for left in [vec![2, 6], vec![6]] {
        assert!(b.real.state_gives());
        let p = b.real.next_host_eviction().expect("its place");
        assert!(b.state_alone(p) && b.real.next_host_eviction().is_none());
        assert_eq!(
            (
                states_there(&b),
                b.naive.values().filter(|k| k.host_places.is_some()).count()
            ),
            (left, 6)
        );
    }
    assert!(!b.real.state_gives(), "the last one is no such state");
}

/// **An intermediate checkpoint that a waiting request uses is the last of them to give up its
/// place**, and nothing waits for it. Without that use, the one after the fourth page would go
/// first.
#[test]
fn a_state_on_the_way_that_is_looked_at_gives_last() {
    let mut b = with_checkpoint_intervals(8, 8);
    assert_eq!(states_there(&b), [2, 4, 6]);
    b.real.is_wanted(b.naive[&vec![1, 2, 3, 4]].of, false);
    for left in [vec![4, 6], vec![6]] {
        assert!(b.real.state_gives());
        let p = b.real.next_host_eviction().expect("its place");
        assert!(b.state_alone(p));
        assert_eq!(states_there(&b), left);
    }
}

/// **An intermediate checkpoint that a request waits for is passed over once**, also when it is the
/// only one: then none gives up its place. Its page is still waited for in the line of the marks in
/// the host cache, which has not passed over it.
#[test]
fn an_intermediate_checkpoint_that_is_waited_for_is_passed_over() {
    let all = |b: &mut Both| {
        while b.copy_out(1, |_| true) > 0 {}
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
    };
    let mut b = Both::with(8, 8, 2);
    assert!(b.put(&[1, 2], true));
    all(&mut b);
    // It is the first to leave the GPU, so it is the first in the line of the host cache.
    card_is_emptied(&mut b, 2);
    // It comes back and keeps its place in that line, and the conversation goes on.
    b.fetch(&[1, 2], 2);
    assert!(b.put(&[1, 2, 3, 4], true));
    all(&mut b);
    assert_eq!(states_there(&b), [2, 4]);
    b.real.is_wanted(b.naive[&vec![1, 2]].of, true);
    assert!(b.real.next_removal_is_awaited());
    assert!(!b.real.state_gives(), "somebody waits for it");
    assert!(
        b.real.next_removal_is_awaited(),
        "the other line has not passed over it"
    );
    assert!(b.real.state_gives(), "once, not for ever");
    assert_eq!(
        b.real.next_host_eviction().map(|p| b.state_alone(p)),
        Some(true)
    );
    assert_eq!(states_there(&b), [4]);
}

/// A conversation grows. Its former end stays in the host's memory as an intermediate checkpoint if
/// the new end is in another interval. In the same interval it goes.
#[test]
fn a_former_end_in_another_interval_stays_as_an_intermediate_checkpoint() {
    let all = |b: &mut Both| {
        while b.copy_out(1, |_| true) > 0 {}
        while !b.copies_in_flight.is_empty() {
            assert!(b.copy_ends(0));
        }
    };
    for (ends, want) in [(4, vec![4]), (5, vec![3, 5])] {
        let mut b = Both::with(8, 8, 4);
        assert!(b.put(&[1, 2, 3], true));
        all(&mut b);
        // The GPU has a state only after the new end.
        assert!(ends == 4 || b.put(&[1, 2, 3, 4], false));
        assert!(b.put(&[1, 2, 3, 4, 5][..ends], true));
        all(&mut b);
        assert_eq!(states_there(&b), want);
        assert_eq!(b.real.state_gives(), want.len() == 2);
    }
}

/// A text loses its last state in the host's memory. The intermediate checkpoint before it is its
/// last state from then on: the text goes on from there, and that state no longer gives up its
/// place before others.
#[test]
fn an_intermediate_checkpoint_is_the_last_one_when_the_end_is_lost() {
    let mut b = with_checkpoint_intervals(8, 8);
    card_is_emptied(&mut b, 6);
    assert!(b.real.make_host_cache_room(|_| true));
    b.told();
    assert_eq!((b.naive.len(), states_there(&b)), (4, vec![2, 4]));
    assert!(b.real.state_gives());
    assert_eq!(
        b.real.next_host_eviction().map(|p| b.state_alone(p)),
        Some(true)
    );
    assert_eq!((states_there(&b), b.real.state_gives()), (vec![4], false));
}

/// What a conversation of [`small_full_load`] is doing.
#[derive(Clone, Copy, PartialEq)]
enum Chat {
    /// Its client asks nothing: it is in line for its next question, or all its questions are
    /// answered.
    Rests,
    /// It was asked, and lacks room.
    Waits,
    /// It has its room, and its pages are being restored. Then it runs for this long.
    Comes(usize),
    /// It runs until this time.
    Runs(usize),
}

/// **A load of few long conversations that nearly fits on the GPU**, over the real order: eight
/// conversations of about 313 pages with five questions each, on a GPU of 2,048 pages. Four are
/// active at once, and the next one is always the one that has rested longest. A mark is four pages
/// here. One copy is in flight at a time, of at most 16 pages, and copies cost far more than steps:
/// 40 ms a page, against steps of 3 ms. Each text has its state at the end of its prompt, with the
/// answer after it. Time is counted in units of 10 ms, and no clock is read.
///
/// Returns how many marks were restored, and how long all of it took.
fn small_full_load(seed: u64) -> (usize, usize) {
    const CARD: usize = 2_048 / 4;
    const PIECE: usize = 4;
    const COPY: usize = 16;
    let mut dice = Dice(seed * 7_919 + 1);
    let mut b = Both {
        checked: false,
        ..Both::new(CARD, 4_000)
    };
    b.real = TieredMarks::new(
        mark_tree(PAGE, 1, Ghost::assume_new()).unwrap(),
        LOAD_MARKS,
        CARD,
        4_000,
        0,
    )
    .unwrap();
    let mut text: Vec<Vec<u32>> = (1..=8)
        .map(|c| [vec![c], vec![7; 62 + dice.below(31)]].concat())
        .collect();
    let mut chats = [Chat::Rests; 8];
    // For each conversation: how many questions are answered, where in its text the last one left a
    // state, and the room reserved for the current one.
    let (mut answered, mut state_at, mut apart) = ([0; 8], [0; 8], [0; 8]);
    let (mut line, mut waits) = (
        (0..8).collect::<VecDeque<usize>>(),
        VecDeque::<usize>::new(),
    );
    let (mut now, mut copy_ends, mut back, mut asked) = (0, 0, 0, false);
    // There may be more room than at the last check.
    let mut look = true;
    let pages = |b: &Both, text: &[Vec<u32>], c: usize| -> Vec<u32> {
        (1..=text[c].len())
            .map_while(|n| b.naive.get(&text[c][..n])?.device_page)
            .collect()
    };
    let read = |b: &Both, text: &[Vec<u32>], chats: &[Chat], own: Option<usize>| -> BTreeSet<u32> {
        let sits =
            |c: &usize| own == Some(*c) || matches!(chats[*c], Chat::Comes(_) | Chat::Runs(_));
        (0..8)
            .filter(sits)
            .flat_map(|c| pages(b, text, c))
            .collect()
    };
    while answered.iter().any(|n| *n < 5) {
        now += 1;
        assert!(now < 100_000, "somebody waits for ever");
        if now >= copy_ends && !b.copies_in_flight.is_empty() {
            while !b.copies_in_flight.is_empty() {
                b.copy_ends(0);
            }
            (asked, look) = (false, true);
        }
        for c in 0..8 {
            if matches!(chats[c], Chat::Runs(end) if end <= now) {
                let (w, end) = (text[c].clone(), text[c].len() - 1);
                assert!(
                    b.put(&w[..end - 1], false) && b.put(&w[..end], true) && b.put(&w, false),
                    "its room was set apart"
                );
                (chats[c], answered[c], state_at[c], apart[c], asked) =
                    (Chat::Rests, answered[c] + 1, end, 0, false);
                look = true;
                text[c].extend(vec![7; 2 + dice.below(5)]);
                if answered[c] < 5 {
                    line.push_back(c);
                }
            }
        }
        while chats.iter().filter(|c| **c != Chat::Rests).count() < 4 {
            let Some(c) = line.pop_front() else { break };
            chats[c] = Chat::Waits;
            waits.push_back(c);
            look = true;
        }
        // Each waiting conversation that finds room starts, whichever ones are before it.
        for c in if std::mem::take(&mut look) {
            std::mem::take(&mut waits)
        } else {
            VecDeque::new()
        } {
            let here = pages(&b, &text, c).len();
            let need = text[c].len() + 1 - here;
            if b.free[0].len() < apart.iter().sum::<usize>() + need {
                waits.push_back(c);
                continue;
            }
            text[c].push(7);
            (apart[c], asked) = (need, false);
            let kept = if b.naive.contains_key(&text[c][..state_at[c]]) {
                state_at[c]
            } else {
                0
            };
            let runs = 1 + (text[c].len() - kept) / 64 + dice.below(24);
            chats[c] = if kept > here {
                Chat::Comes(runs)
            } else {
                Chat::Runs(now + runs)
            };
        }
        // Makes room for the first one that lacks it.
        if let (Some(&c), false) = (waits.front(), asked) {
            asked = true;
            let stay = read(&b, &text, &chats, Some(c));
            let need = apart.iter().sum::<usize>() + text[c].len() + 1 - pages(&b, &text, c).len();
            while b.free[0].len() < need && b.real.evict_offloaded_page(|p| !stay.contains(&p)) {
                b.told();
                look = true;
            }
            let copies =
                !b.copies_in_flight.is_empty() || chats.iter().any(|x| matches!(x, Chat::Comes(_)));
            if !copies
                && b.real
                    .choose_mark_to_offload(|p| !stay.contains(&p))
                    .is_none()
            {
                while b.free[0].len() < need && b.real.evict(|p| !stay.contains(&p)) {
                    b.told();
                    look = true;
                }
            }
        }
        if now < copy_ends {
            continue;
        }
        // Restores go before copies to the host.
        if let Some(c) = (0..8).find(|c| matches!(chats[*c], Chat::Comes(_))) {
            let w = text[c][..state_at[c]].to_vec();
            b.fetch(&w, 1);
            (back, apart[c], copy_ends) = (back + 1, apart[c] - 1, now + COPY);
            if let (true, Chat::Comes(runs)) = (b.front(&w) == w.len(), chats[c]) {
                chats[c] = Chat::Runs(copy_ends + runs);
            }
            continue;
        }
        let stay = read(&b, &text, &chats, None);
        let mut whose = None;
        for k in 0..PIECE {
            let Some(g) = b.real.choose_mark_to_offload(|p| !stay.contains(&p)) else {
                break;
            };
            let chat = b
                .naive
                .iter()
                .find(|(_, x)| x.of == g.mark_id)
                .map(|(w, _)| w[0]);
            if k > 0 && (g.recurrent_state || chat != whose) {
                break;
            }
            whose = chat;
            b.copy_out(1, |p| !stay.contains(&p));
        }
        copy_ends = now + b.copies_in_flight.len() * COPY;
    }
    (back, now)
}

/// **Room for one conversation costs one conversation its place, not all.** An order that copies
/// the last state of every text first restores 2.4 times as much in these four loads and takes 1.8
/// times as long: no text can leave until all are copied, and then all of them do. The limits are
/// what this order restores and how long it takes, each plus a tenth.
#[test]
fn few_long_chats_come_back_seldom() {
    const BACK: usize = 443 * 11 / 10;
    const TIME: usize = 37_060 * 11 / 10;
    let all: Vec<_> = (3..=6).map(small_full_load).collect();
    let (back, time) = all.iter().fold((0, 0), |sum, x| (sum.0 + x.0, sum.1 + x.1));
    println!("few long chats: marks back {back}, time {time}; each {all:?}");
    assert!(
        back <= BACK && time <= TIME,
        "marks back {back}, {BACK} at the most; time {time}, {TIME} at the most"
    );
}
