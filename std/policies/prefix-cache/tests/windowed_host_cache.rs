//! The pages of the sliding-window store in the host's memory ([`TieredMarks::with_window`]). A
//! model has such a store if steps read it only a fixed number of pages back, its window. The tests
//! use the real tree and steps of a real run: random calls compared with a plain list of which mark
//! has which place, and one test for each rule.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a test that cannot go on fails"
)]
use coral_runtime_execution::session::control::marks::order::LaterReader;
use coral_runtime_execution::session::control::marks::{EvictedPage, MarkLookup, PagePut, PrefixMarks};
use coral_runtime_execution::session::control::prefix_cache::tiered_marks::{
    HostCachePlaces, TieredMarks, ReusablePrefix, OffloadCandidate, MarkId,
};
use coral_runtime_execution::session::control::{
    Lineage, StepsToLink, StepInputForm, RuleStages, StepEdge, StepSchema, StepHandle, LinkInputs,
};
use coral_policy_prefix_cache::{mark_tree, MarkTree};
use coral_spec::serving::request::ReqId;
use coral_spec::model::value::{TensorCodec, WordKindData};
use std::collections::{BTreeMap, BTreeSet};
use vstd::prelude::*;

/// The bytes of a page, which holds one token.
const PAGE: usize = 4;
/// How many pages back a step reads the sliding-window store.
const BACK: usize = 2;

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

struct Dice(u64);
impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) % n as u64) as usize
    }
}

struct Memory {
    line: Lineage,
    real: TieredMarks<MarkTree>,
    /// The free places: the GPU's pages, the host's for pages of the first store, and the host's
    /// for pages of the sliding-window store.
    free: [Vec<u32>; 3],
    /// For the number of a mark's step, the place in the host's memory of its page of the
    /// sliding-window store.
    windows: BTreeMap<u64, u32>,
    /// The marks on the GPU whose page of the sliding-window store is there too, each by its page
    /// of the first store.
    here: BTreeSet<u32>,
    /// For each step, the tokens from the start of its text up to its own.
    words: BTreeMap<u64, Vec<u32>>,
    now: u64,
    /// How often each of these happened: a page was copied out with its page of the sliding-window
    /// store; such a page gave up its place while its mark stayed in the host's memory; one left
    /// with its mark; a lookup found one to restore.
    seen: [usize; 4],
}

impl Memory {
    fn new(near: u32, far: u32, windows: u32) -> Self {
        let tree = mark_tree(PAGE, 1, Ghost::assume_new()).unwrap();
        Memory {
            line: run(),
            real: TieredMarks::new(tree, 60, near as usize, far as usize, 0)
                .unwrap()
                .with_window(windows),
            free: [
                (0..near).collect(),
                (0..far).collect(),
                (0..windows).collect(),
            ],
            windows: BTreeMap::new(),
            here: BTreeSet::new(),
            words: BTreeMap::new(),
            now: 0,
            seen: [0; 4],
        }
    }

    /// The steps of a new request that reads `w`: the one after each token, with its number.
    fn steps(&mut self, w: &[u32]) -> Vec<(StepHandle, u64)> {
        let q = ReqId(self.now);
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

    /// Adds the pages of `w` that are not on the GPU, as a request that ran them does, each with
    /// its page of the sliding-window store. It stops early if the GPU or the table of marks is
    /// full.
    fn put(&mut self, w: &[u32]) {
        self.now += 1;
        for (d, (t, number)) in self.steps(w).into_iter().enumerate() {
            let text = bytes(&w[..=d]);
            let MarkLookup {
                place,
                matched_bytes: found,
                ..
            } = self
                .real
                .look(&text, text.len(), self.now, 0, |_, _, _| true);
            if found == text.len() {
                continue;
            }
            let Some(page) = self.free[0].pop() else {
                return;
            };
            let held = self.line.claim(t).ok().unwrap();
            let new = PagePut {
                tail: &text[d * PAGE..],
                number,
                pages: &[page],
                recurrent_state: false,
                diverges: false,
                now: self.now,
            };
            if self
                .real
                .put(Ghost::assume_new(), &place, Ghost::assume_new(), held, &new)
                .is_err()
            {
                self.free[0].push(page);
                return;
            }
            self.here.insert(page);
            self.words.insert(number, w[..=d].to_vec());
        }
    }

    /// Frees what the last call let go.
    fn told(&mut self) {
        let mut gone: Vec<EvictedPage> = Vec::new();
        self.real.gone(0, &mut gone, Ghost::assume_new());
        for g in gone {
            self.here.remove(&g.page);
            self.free[0].push(g.page);
        }
        while self.real.next_evicted_step().is_some() {}
        self.host_evictions();
    }

    /// Frees the places in the host's memory that marks gave up. Returns how many of them were in
    /// the sliding-window store.
    fn host_evictions(&mut self) -> usize {
        let mut windows = 0;
        while let Some(p) = self.real.next_host_eviction() {
            if p.page != u32::MAX {
                self.free[1].push(p.page);
            }
            if let Some(w) = p.window {
                let step = *self
                    .windows
                    .iter()
                    .find(|x| *x.1 == w)
                    .expect("a mark lay there")
                    .0;
                self.windows.remove(&step);
                self.free[2].push(w);
                windows += 1;
            }
        }
        windows
    }

    /// Copies the next pages of texts that rest to the host's memory, at most `most`. The order
    /// says which of them go with their page of the sliding-window store.
    fn copy_out(&mut self, most: usize) -> Vec<MarkId> {
        self.copy(most, |m| m.choose_mark_to_offload(|_| true), |_| BACK)
    }

    /// Copies the next pages of texts that go on, at most `most`: a copy may read them while a
    /// request does. `ends`: the pages before a prompt's end, each of which goes with its page of
    /// the sliding-window store.
    fn copy_beside_a_reader(&mut self, most: usize, ends: &[u32]) -> Vec<MarkId> {
        self.copy(
            most,
            |m| m.next_beside_a_reader(|_| true),
            |p| if ends.contains(&p) { usize::MAX } else { BACK },
        )
    }

    fn copy(
        &mut self,
        most: usize,
        next: impl Fn(&mut TieredMarks<MarkTree>) -> Option<OffloadCandidate>,
        back: impl Fn(u32) -> usize,
    ) -> Vec<MarkId> {
        let mut out: Vec<OffloadCandidate> = Vec::new();
        while out.len() < most {
            let Some(g) = next(&mut self.real) else { break };
            self.real.start_offload(g.mark_id, false);
            out.push(g);
        }
        for g in &out {
            let Some(page) = self.free[1].pop() else {
                self.real.retry_mark_offload(g.mark_id);
                continue;
            };
            let goes = self.here.contains(&g.device_page)
                && self
                    .real
                    .should_offload_window_page(g.mark_id, back(g.device_page));
            let window = if goes { self.free[2].pop() } else { None };
            if self.real.record_offloaded(
                g.mark_id,
                HostCachePlaces {
                    page,
                    recurrent_state: None,
                    window,
                },
            ) {
                if let Some(p) = window {
                    assert!(
                        self.windows.insert(g.mark_id.step, p).is_none(),
                        "one place a mark"
                    );
                    self.seen[0] += 1;
                }
            } else {
                // Nothing changed, and the places are still the caller's: the mark is to be copied
                // once more.
                self.real.retry_mark_offload(g.mark_id);
                self.free[1].push(page);
                self.free[2].extend(window);
            }
        }
        out.iter().map(|g| g.mark_id).collect()
    }

    /// Looks up how far a request can begin in `w`, and checks what the answer says of its window.
    fn reach(&mut self, w: &[u32]) -> ReusablePrefix<<MarkTree as PrefixMarks>::Place> {
        self.now += 1;
        let (text, here) = (bytes(w), &self.here);
        let r = self
            .real
            .reach_window(&text, text.len(), self.now, BACK, |p| here.contains(&p));
        let x = &r.window;
        assert_eq!(
            (x.from, x.from + x.device_page_count + x.missing.len()),
            (r.pages.saturating_sub(BACK), r.pages)
        );
        assert!(
            x.device_page_count == 0 || x.from + x.device_page_count <= r.device_pages,
            "a window's page is here with its page of the first store"
        );
        for (j, (of, p)) in x.missing.iter().enumerate() {
            assert_eq!(
                self.windows.get(&of.step),
                Some(p),
                "it lies where the list has it"
            );
            assert_eq!(
                self.words[&of.step],
                w[..=x.from + x.device_page_count + j],
                "the mark at that place of the text"
            );
        }
        self.seen[3] += usize::from(!x.missing.is_empty());
        r
    }

    /// Evicts everything from the GPU and from the host's memory.
    fn empties(&mut self) {
        while self.real.evict(|_| true) {
            self.told();
        }
        while self.real.make_host_cache_room(|_| false) {
            self.told();
        }
        self.told();
    }
}

/// **Each place belongs to one mark, and becomes free again**: random texts are added, are copied
/// out with and without their pages of the sliding-window store, are looked up, and lose one such
/// page or everything. At the end every place is free again.
#[test]
fn every_place_of_the_window_is_free_again_once_all_marks_have_left() {
    let mut seen = [0; 4];
    for seed in 1..400 {
        let (mut m, mut d) = (Memory::new(14, 12, 5), Dice(seed * 0x9e37_79b9));
        for _ in 0..200 {
            let w: Vec<u32> = (0..1 + d.below(7))
                .scan(1, |x, i| {
                    *x = if i < 2 { 1 } else { *x * 3 + d.below(2) as u32 };
                    Some(*x)
                })
                .collect();
            match d.below(9) {
                0 | 1 => m.put(&w),
                2 | 3 => {
                    m.copy_out(1 + d.below(4));
                }
                4 => {
                    if m.real.evict_offloaded_page(|_| true) {
                        m.told();
                    }
                }
                5 => {
                    let before = m.real.counts().0;
                    if m.real.window_gives(|_| false) {
                        assert_eq!(
                            (m.host_evictions(), m.real.counts().0),
                            (1, before),
                            "the mark stays"
                        );
                        m.seen[1] += 1;
                    }
                }
                6 => {
                    let had = m.windows.len();
                    if m.real.make_host_cache_room(|_| false) {
                        m.told();
                        m.seen[2] += had - m.windows.len();
                    }
                }
                7 => {
                    // The GPU needs the room: a page of the sliding-window store leaves it alone.
                    let n = d.below(m.here.len().max(1));
                    if let Some(page) = m.here.iter().copied().nth(n) {
                        m.here.remove(&page);
                    }
                }
                _ => {
                    m.reach(&w);
                }
            }
            assert_eq!(
                m.free[2].len() + m.windows.len(),
                5,
                "no place is lost, and none is there twice"
            );
        }
        m.empties();
        assert_eq!(m.real.counts(), (0, 0), "all marks have left");
        let mut free = std::mem::take(&mut m.free[2]);
        free.sort_unstable();
        assert_eq!(
            free,
            [0, 1, 2, 3, 4],
            "every place of the window is free again"
        );
        for (a, b) in seen.iter_mut().zip(m.seen) {
            *a += b;
        }
    }
    assert!(
        seen.iter().all(|n| *n > 100),
        "each of these came often: {seen:?}"
    );
}

/// **The copies of a text that goes on, on the GPU, give up their places**, all at once, and its
/// pages stay where they are. The copies of a text that rests there stay. Otherwise a host with
/// fewer places than the GPU would fill with copies that nothing can evict: the page that has just
/// left the GPU would be the only one with a place to give up, and each new copy would evict the
/// one before it.
#[test]
fn copies_of_a_text_that_goes_on_on_the_card_give_their_places() {
    let used: Vec<u32> = (1..=9).collect();
    for goes_on in [true, false] {
        let mut m = Memory::new(20, 8, 8);
        m.put(&used[..8]);
        assert_eq!(
            (m.copy_out(16).len(), m.free[1].len()),
            (8, 0),
            "the host is full"
        );
        // Another text rests, and needs places.
        m.put(&[21, 22, 23, 24, 25, 26]);
        if goes_on {
            m.put(&used);
        }
        assert_eq!(m.real.make_host_cache_room(|_| false), goes_on);
        m.told();
        assert_eq!(
            m.free[1].len(),
            if goes_on { 8 } else { 0 },
            "the text goes on: {goes_on}"
        );
        let r = m.reach(&used[..8]);
        assert_eq!(
            (r.pages, r.device_pages),
            (8, 8),
            "and is on the card all the same"
        );
    }
}

/// Such copies give up their places after those of texts that left the GPU before their own text
/// went on: the text that has been away longest goes first.
#[test]
fn copies_of_a_text_that_goes_on_give_their_places_by_its_last_use() {
    let mut m = Memory::new(20, 8, 8);
    let (away, used) = ([31, 32, 33, 34], [1, 2, 3, 4, 5]);
    m.put(&away);
    m.copy_out(8);
    while m.real.evict_offloaded_page(|_| true) {
        m.told();
    }
    m.put(&used[..4]);
    m.copy_out(8);
    m.put(&used);
    // The text that is away is not looked up here, because a lookup counts as a use.
    assert_eq!(m.free[1].len(), 0);
    for left in (0..4).rev() {
        assert!(m.real.make_host_cache_room(|_| false));
        m.told();
        assert_eq!(m.reach(&used[..4]).pages, 4);
        assert_eq!(
            m.free[1].len(),
            4 - left,
            "one page of the text that is away"
        );
    }
    assert!(m.real.make_host_cache_room(|_| false));
    m.told();
    assert_eq!(m.free[1].len(), 8, "then those of the one that goes on");
}

/// **If a text's pages of the first store are in the host's memory and those of its window are on
/// the GPU**, a request goes on from its end, and nothing of the window is restored.
#[test]
fn a_window_that_never_left_the_card_is_not_fetched() {
    let mut m = Memory::new(8, 8, 0);
    let w = [1, 2, 3, 4, 5, 6];
    m.put(&w);
    assert_eq!(m.copy_out(8).len(), 6);
    let r = m.reach(&w);
    assert_eq!(
        (
            r.pages,
            r.device_pages,
            r.window.from,
            r.window.device_page_count,
            r.window.missing.len()
        ),
        (6, 6, 4, 2, 0)
    );
}

/// Only the last pages of a text go with their pages of the sliding-window store. A request begins
/// at the text's end as long as these can be had, and no longer once one of them gave up its place.
#[test]
fn a_request_begins_where_its_whole_window_is_to_be_had() {
    let mut m = Memory::new(8, 8, 4);
    let w = [1, 2, 3, 4, 5, 6];
    m.put(&w);
    m.copy_out(8);
    assert_eq!(
        m.windows.len(),
        BACK,
        "a text needs those of its last pages alone"
    );
    m.here.clear();
    let r = m.reach(&w);
    assert_eq!(
        (
            r.pages,
            r.device_pages,
            r.window.device_page_count,
            r.window.missing.len()
        ),
        (6, 6, 0, 2)
    );
    while m.real.evict_offloaded_page(|_| true) {
        m.told();
    }
    let r = m.reach(&w);
    assert_eq!(
        (
            r.pages,
            r.device_pages,
            r.missing.len(),
            r.window.missing.len()
        ),
        (6, 0, 6, 2),
        "all of it is fetched"
    );
    assert!(m.real.window_gives(|_| false));
    assert_eq!(m.host_evictions(), 1);
    assert_eq!(
        m.reach(&w).pages,
        0,
        "each end behind the lost page reads it, and no other window is there"
    );
}

/// Evicts from the GPU all that is in the host's memory too, and every page of the sliding-window
/// store.
fn leaves_the_card(m: &mut Memory) {
    m.here.clear();
    while m.real.evict_offloaded_page(|_| true) {
        m.told();
    }
}

/// **A prompt's end is in the host's memory while its answer is generated**, with its window, and
/// so is the answer's end once the text rests, however short the answer is.
#[test]
fn a_prompts_end_is_at_the_host_before_its_text_rests() {
    let w: Vec<u32> = (1..=12).collect();
    for answer in 1..=5 {
        let mut m = Memory::new(16, 16, 16);
        let (prompt, all) = (6, 6 + answer);
        for k in 0..all {
            m.put(&w[..=k]);
            if k == prompt {
                m.real.grows(15 - (prompt - 1) as u32);
            }
            m.copy_beside_a_reader(8, &[15 - (prompt - 1) as u32, 15 - (prompt - 2) as u32]);
        }
        assert_eq!(
            m.windows.len(),
            BACK,
            "{answer}: those before the prompt's end, while it is written"
        );
        m.copy_out(16);
        leaves_the_card(&mut m);
        let found = [&w[..prompt], &w[..all]].map(|w| {
            let r = m.reach(w);
            (r.pages, r.device_pages)
        });
        assert_eq!(
            found,
            [(prompt, 0), (all, 0)],
            "an answer of {answer} pages"
        );
    }
}

/// **Once a text rests, its end is copied first**, with its window, although a copy might have
/// begun at pages before that while a request read them: the text may rest only for a moment. The
/// copy then goes on from the end to the first page in one run.
#[test]
fn the_end_of_a_text_that_rests_goes_before_what_a_copy_might_have_begun_with() {
    let w: Vec<u32> = (1..=8).collect();
    let ready = || {
        let mut m = Memory::new(16, 16, 16);
        m.put(&w);
        m.real.grows(15 - 3);
        m
    };
    let mut m = ready();
    assert_eq!(
        (m.copy_out(BACK).len(), m.windows.len()),
        (BACK, BACK),
        "the last pages, each with its window"
    );
    let mut m = ready();
    let mut out = vec![];
    while let Some(g) = m.real.choose_mark_to_offload(|_| true) {
        m.real.start_offload(g.mark_id, false);
        out.push(g.device_page);
    }
    assert_eq!(
        out,
        (8..=15).collect::<Vec<u32>>(),
        "from the end to the front"
    );
}

/// **What a copy left while a request read the text is copied in one run once the text rests**,
/// even if another text rests too: from where that copy stopped to the first page, and only then
/// the other text. A copy is of one text, so if the order named the two in turn, each copy would
/// have one page.
#[test]
fn what_a_copy_beside_a_reader_left_goes_in_one_run() {
    let w: Vec<u32> = (1..=9).collect();
    let mut m = Memory::new(16, 16, 16);
    m.put(&w[..8]);
    // Its prompt ends after seven pages, and the last two of those are copied while the answer is
    // generated.
    m.real.grows(15 - 6);
    assert_eq!(m.copy_beside_a_reader(BACK, &[15 - 6, 15 - 5]).len(), BACK);
    m.put(&w);
    assert_eq!(m.copy_out(BACK).len(), 2, "the answer, once the text rests");
    leaves_the_card(&mut m);
    m.put(&[21, 22, 23]);
    let mut out = vec![];
    while let Some(g) = m.real.choose_mark_to_offload(|_| true) {
        m.real.start_offload(g.mark_id, false);
        out.push(g.place);
    }
    assert_eq!(
        out,
        [4, 3, 2, 1, 0, 2, 1, 0],
        "by the page's place in its text"
    );
}

/// A copy that comes to nothing while a request reads the text is named again. One text has one
/// place in the line, and the copy takes a run of its pages.
#[test]
fn a_copy_beside_a_reader_goes_again_and_takes_a_run_of_pages() {
    let mut m = Memory::new(16, 16, 16);
    let w: Vec<u32> = (1..=8).collect();
    m.put(&w);
    (0..6).for_each(|k| m.real.grows(15 - k));
    let all = |m: &mut Memory| -> Vec<u32> {
        let mut out = vec![];
        while let Some(g) = m.real.next_beside_a_reader(|_| true) {
            m.real.start_offload(g.mark_id, false);
            out.push(g);
        }
        out.iter()
            .rev()
            .for_each(|g| m.real.retry_mark_offload(g.mark_id));
        out.iter().map(|g| g.device_page).collect()
    };
    let run: Vec<u32> = (10..=15).collect();
    assert_eq!(
        [all(&mut m), all(&mut m)],
        [run.clone(), run],
        "from the last page that was said, backwards"
    );
}

/// **The prompt's end of a conversation whose answer is still being generated keeps its place in
/// the host's memory**, however many others are copied there meanwhile: five ends for four places,
/// and the first one's request holds its text. Control: if the order is not told so, that end is
/// the one that was there unused the longest, and the conversation's next question finds nothing.
#[test]
fn an_end_whose_answer_is_written_still_gives_its_place_last() {
    let texts: Vec<Vec<u32>> = (1..=5)
        .map(|t| (0..3).map(|k| 10 * t + k).collect())
        .collect();
    for (said, found) in [(true, 3), (false, 0)] {
        let mut m = Memory::new(20, 20, 4 * BACK as u32);
        for w in &texts {
            m.put(w);
            // The GPU's pages are handed out from the last one down, so the first three are the
            // first text's.
            while m.free[2].len() < BACK {
                assert!(m.real.window_gives(|p| said && p >= 17), "a place is given");
                m.host_evictions();
            }
            m.copy_out(8);
        }
        // After an answer longer than the window, no page of the window of any end is on the GPU.
        m.here.clear();
        assert_eq!(
            (m.reach(&texts[0]).pages, m.reach(&texts[4]).pages),
            (found, 3),
            "held: {said}"
        );
    }
}

/// **A conversation finds its whole text again though many others are over and still on the GPU**:
/// eight conversations, one behind the other, and places for the ends of four. Of each, the window
/// before its prompt's end is copied as its answer begins, and the one before the answer's end once
/// it is idle. The last but one comes back with its answer, or, as a client that changed it,
/// without. Control: if the prompt ends of those that are over are passed over as well, they fill
/// the places, and the end of its answer goes as soon as the last one needs a place.
#[test]
fn an_answers_end_stays_beside_many_conversations_that_are_over() {
    const NEAR: u32 = 60;
    let texts: Vec<Vec<u32>> = (1..=8)
        .map(|t| (0..7).map(|k| 10 * t + k).collect())
        .collect();
    let (prompt, places) = (3, 4 * BACK);
    for (only_while_written, found) in [(true, [7, 3]), (false, [3, 3])] {
        let mut m = Memory::new(NEAR, NEAR, places as u32);
        // The GPU's pages are handed out from the last one down, seven for each text.
        let end_of = |t: usize| {
            let last = NEAR - 7 * t as u32 - prompt as u32;
            [last, last + 1]
        };
        let room = |m: &mut Memory, t: usize, written: bool| {
            while m.free[2].len() < BACK {
                let held = |p: u32| {
                    (0..=t).any(|o| {
                        end_of(o).contains(&p) && (!only_while_written || written && o == t)
                    })
                };
                assert!(m.real.window_gives(held), "a place is given");
                m.host_evictions();
            }
        };
        for (t, w) in texts.iter().enumerate() {
            m.put(&w[..=prompt]);
            m.real.grows(end_of(t)[0]);
            room(&mut m, t, true);
            m.copy_beside_a_reader(8, &end_of(t));
            m.put(w);
            let end = NEAR - 7 * t as u32 - 7;
            m.real.window_passed(end, BACK, |p| {
                if end_of(t).contains(&p) {
                    LaterReader::SameConversation
                } else {
                    LaterReader::OtherSequence
                }
            });
            room(&mut m, t, false);
            m.copy_out(8);
        }
        // The window's pages have left the GPU, the others have not.
        m.here.clear();
        let back = &texts[6];
        assert_eq!(
            [m.reach(back).pages, m.reach(&back[..prompt]).pages],
            found,
            "passed over only while the answer is written: {only_while_written}"
        );
    }
}

/// **The age of a prompt's end in the host's memory counts from when its text left the GPU**, not
/// from when it was copied, which is as its answer begins. A long answer is generated while other
/// texts come and go. Then its text is the last one to leave the GPU, and those that left before
/// give up their places first. If the order counted from the copy, the first text copied would go,
/// and its next question would find nothing.
#[test]
fn a_long_answers_prompt_is_the_youngest_once_its_text_leaves_the_card() {
    let texts: Vec<Vec<u32>> = (1..=4)
        .map(|t| (0..3).map(|k| 10 * t + k).collect())
        .collect();
    let mut m = Memory::new(20, 20, 4 * BACK as u32);
    texts.iter().for_each(|w| {
        m.put(w);
        m.copy_out(8);
    });
    // The others leave the GPU first, and then the first text, whose copy is the oldest.
    let first = |p: u32| p >= 17;
    while m.real.evict_offloaded_page(|p| !first(p)) {
        m.told();
    }
    while m.real.evict_offloaded_page(|_| true) {
        m.told();
    }
    for _ in 0..BACK {
        assert!(m.real.window_gives(|_| false), "a place is given");
    }
    m.host_evictions();
    m.here.clear();
    let found = [&texts[0], &texts[1], &texts[3]].map(|w| m.reach(w).pages);
    assert_eq!(
        found,
        [3, 0, 3],
        "the text that left the card first gives its place"
    );
}

/// **After a short turn, a prompt's end needs pages that were copied before the turn**: they stay
/// in the host's memory while the answer is generated, even if it is full, and the next question
/// goes on from that end. The copies of the rest of the text give up their places. Control: if the
/// order is not told that a prompt ends there, all of them give up their places, and nothing is
/// found.
#[test]
fn a_prompts_end_behind_a_short_turn_keeps_what_was_copied_before_it() {
    let w: Vec<u32> = (1..=12).collect();
    for (said, found) in [(true, 7), (false, 0)] {
        let mut m = Memory::new(20, 8, 8);
        m.put(&w[..6]);
        m.copy_out(8);
        // A turn of one page, with the first page of its answer: the end after seven pages reads
        // one page from before the turn.
        m.put(&w[..8]);
        let end = 19 - 6;
        if said {
            m.real.grows(end);
            assert_eq!(
                m.copy_beside_a_reader(1, &[end, end + 1]).len(),
                1,
                "the one page of the turn"
            );
        }
        m.put(&w);
        // Other texts need places as long as there is one to give up, and the text is not looked up
        // meanwhile.
        while m.real.make_host_cache_room(|_| false) {
            m.told();
        }
        m.here.clear();
        let r = m.reach(&w[..7]);
        assert_eq!(
            (r.pages, r.window.missing.len()),
            (found, if said { BACK } else { 0 }),
            "told of the end: {said}"
        );
        assert_eq!(
            m.free[1].len(),
            if said { 8 - 3 } else { 8 },
            "the places given"
        );
    }
}

/// If requests hold every text there, the first one gives up its place all the same: nothing waits
/// for a place.
#[test]
fn where_all_are_held_a_place_is_given_all_the_same() {
    let mut m = Memory::new(8, 8, 4);
    m.put(&[1, 2, 3]);
    m.copy_out(8);
    assert!(m.real.window_gives(|_| true) && m.real.window_gives(|_| true));
    assert_eq!(m.host_evictions(), BACK);
    assert!(!m.real.window_gives(|_| true), "none is left");
}

/// **A place that a mark has is refused to another mark**, and so is a copy that ends late, for a
/// mark whose number is another's by then. The places then stay the caller's.
#[test]
fn a_place_that_is_a_marks_is_no_others() {
    let mut m = Memory::new(8, 8, 2);
    m.put(&[1, 2]);
    let b = m.real.choose_mark_to_offload(|_| true).unwrap();
    m.real.start_offload(b.mark_id, false);
    let c = m.real.choose_mark_to_offload(|_| true).unwrap();
    m.real.start_offload(c.mark_id, false);
    assert!(m.real.record_offloaded(
        b.mark_id,
        HostCachePlaces {
            page: 0,
            recurrent_state: None,
            window: Some(1)
        }
    ));
    assert!(
        !m.real.record_offloaded(
            c.mark_id,
            HostCachePlaces {
                page: 1,
                recurrent_state: None,
                window: Some(1)
            }
        ),
        "the window's place is another mark's"
    );
    assert!(
        !m.real.record_offloaded(
            c.mark_id,
            HostCachePlaces {
                page: 1,
                recurrent_state: None,
                window: Some(2)
            }
        ),
        "there is no such place"
    );
    let late = MarkId {
        step: c.mark_id.step + 100,
        ..c.mark_id
    };
    assert!(
        !m.real.record_offloaded(
            late,
            HostCachePlaces {
                page: 1,
                recurrent_state: None,
                window: Some(0)
            }
        ),
        "that is another mark"
    );
    assert!(
        m.real.record_offloaded(
            c.mark_id,
            HostCachePlaces {
                page: 1,
                recurrent_state: None,
                window: None
            }
        ),
        "its page may lie there without its window"
    );
}
