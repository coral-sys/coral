//! Tests of making room in the host's memory while a restore still reads there. The tree is a
//! stand-in: a list of token sequences of one page each, the least recently used first.
use super::{OutCopies, PrefixCacheCoordinator, PAGE, STATE};
use crate::session::control::marks::order::{
    HostWindowOrder, LaterReader, MarkLocations, PageOrder, StateOffload, WindowedPageOrder,
};
use crate::session::control::marks::states::LookBack;
use crate::session::control::marks::{EvictedPage, MarkLookup, CachedPageId, PagePut, PrefixMarks};
use crate::session::control::prefix_cache::tiered_marks::{TieredMarks, HostCachePlaces};
use crate::session::control::prefix_cache::worth::tests::Names;
use crate::session::control::{
    ClaimedStep, Lineage, StepsToLink, StepInputForm, RuleStages, StepEdge, StepSchema, LinkInputs,
};
use coral_memory_pools::host_cache::HostCachePools;
use coral_memory_pools::request_slots::{PageToOffer, StateUnits, Stores};
use coral_spec::serving::request::ReqId;
use coral_spec::model::value::{TensorCodec, WordKindData};
use std::marker::PhantomData;
use vstd::prelude::{int, Ghost};
use vstd::seq::Seq;

/// The marks by their numbers, each with its step, and the numbers and steps of those that were
/// removed.
pub(in crate::session::control::prefix_cache) struct Texts<O> {
    marks: Vec<(u32, ClaimedStep)>,
    gone: Vec<u32>,
    away: Vec<ClaimedStep>,
    /// Pairs of marks that have the same tokens.
    equal: Vec<(u32, u32)>,
    /// The tokens of each mark. `found`: the mark that the last lookup found.
    token_ids: Vec<(u32, Vec<u8>)>,
    found: Vec<u32>,
    order: PhantomData<O>,
}

/// The stand-in tree with the order `InTurn`.
pub(in crate::session::control::prefix_cache) type List = Texts<InTurn>;

impl<O> Default for Texts<O> {
    fn default() -> Self {
        Texts {
            marks: vec![],
            gone: vec![],
            away: vec![],
            equal: vec![],
            token_ids: vec![],
            found: vec![],
            order: PhantomData,
        }
    }
}

impl<O> Texts<O> {
    /// Adds two marks with the same tokens, each with its step.
    pub(in crate::session::control::prefix_cache) fn stand_equal(
        &mut self,
        a: (u32, ClaimedStep),
        b: (u32, ClaimedStep),
    ) {
        self.equal.push((a.0, b.0));
        self.marks.extend([a, b]);
    }

    /// Which of these marks exist.
    pub(in crate::session::control::prefix_cache) fn stand(&self, of: &[u32]) -> Vec<bool> {
        of.iter()
            .map(|n| self.marks.iter().any(|m| m.0 == *n))
            .collect()
    }
}

#[rustfmt::skip]
impl<O: HostWindowOrder> PrefixMarks for Texts<O> {
    type Place = ();
    type Order = O;
    type WindowedOrder = WindowInTurn;
    type States = Names;
    fn states_order(&self, _: usize, _: usize, _: usize, _: LookBack) -> Names { Names::default() }
    fn only_way_to(&self, _: CachedPageId, _: CachedPageId) -> bool { unreachable!() }
    fn has_offloaded_state(&self, _: CachedPageId) -> bool { unreachable!() }
    fn no_divergence_after(&self, _: u32) -> bool { true }
    fn next_equal(&self, n: u32) -> Option<u32> { self.equal.iter().find_map(|(a, b)| if *a == n { Some(*b) } else if *b == n { Some(*a) } else { None }) }
    /// None of them has a state, so nobody asks for the step's number.
    fn mark(&self, n: u32) -> Option<(&ClaimedStep, u64, bool)> { self.marks.iter().find(|m| m.0 == n).map(|m| (&m.1, 0, false)) }
    /// Each token sequence has one page, so nothing is inserted after another mark.
    fn mark_at_place(&self, (): &(), _: Ghost<Option<int>>) -> Option<u32> { None }
    fn look<F: Fn(u32, u64, bool) -> bool>(&mut self, text: &[u8], upto: usize, _: u64, _: usize, _: F) -> MarkLookup<()> {
        let is = |n: u32| self.token_ids.iter().any(|(m, w)| *m == n && upto >= w.len() && text.starts_with(w));
        self.found = self.marks.iter().map(|m| m.0).find(|n| is(*n)).into_iter().collect();
        let found = 4 * self.found.len();
        MarkLookup { place: (), last: self.found.first().copied(), matched_bytes: found, longest_match_bytes: found, diverges: false }
    }
    fn page_bytes(&self) -> usize { 4 }
    fn pages_in(&self, n: usize) -> usize { n / 4 }
    fn whole_pages(&self, (): &(), _: Ghost<Option<int>>) -> usize { unreachable!() }
    fn root(&self) { unreachable!() }
    fn step(&self, (): &(), _: Ghost<Option<int>>, _: usize) -> Option<(&ClaimedStep, u64, bool, u32)> { unreachable!() }
    fn farthest<F: Fn(u64) -> bool>(&self, (): &(), _: Ghost<Option<int>>, _: F) -> usize { unreachable!() }
    fn way(&self, (): &(), _: Ghost<Option<int>>, n: usize, _: usize, out: &mut Vec<u32>) { out.extend(self.found.iter().take(n)); }
    fn place(&self, n: u32) -> Option<()> { self.marks.iter().any(|m| m.0 == n).then_some(()) }
    fn put(&mut self, _: Ghost<Seq<u8>>, (): &(), _: Ghost<Option<int>>, step: ClaimedStep, page: &PagePut<'_>) -> Result<(), ClaimedStep> {
        self.marks.push((page.pages[0], step));
        self.token_ids.push((page.pages[0], page.tail.to_vec()));
        Ok(())
    }
    fn invalidate(&mut self, _: &[u32]) { unreachable!() }
    fn remove_leaf_mark(&mut self, first: u32) -> bool {
        self.gone.clear();
        let i = self.marks.iter().position(|m| m.0 == first).expect("a mark of the table");
        let (n, step) = self.marks.remove(i);
        self.equal.retain(|(a, b)| *a != n && *b != n);
        self.token_ids.retain(|w| w.0 != n);
        self.gone.push(n);
        self.away.push(step);
        true
    }
    fn evict<F: Fn(u32) -> bool>(&mut self, _: F) -> bool { unreachable!() }
    fn gone(&self, _: usize, out: &mut Vec<EvictedPage>, _: Ghost<Self>) { out.extend(self.gone.iter().map(|n| EvictedPage { page: *n, state_step: None })); }
    fn next_evicted_step(&mut self) -> Option<ClaimedStep> { self.away.pop() }
}

/// An order for token sequences of one page: they are offloaded in the order in which they were
/// added, and freed from the host's memory in the order in which they left the GPU. One that a
/// request waits for is passed over once, and one whose copy has the only state is kept separately.
#[derive(Default)]
pub(in crate::session::control::prefix_cache) struct InTurn {
    came: Vec<u32>,
    host: Vec<u32>,
    kept: Vec<u32>,
    asked: Vec<u32>,
    /// Where a copy may begin although a request still reads the page.
    grown: Vec<u32>,
}

#[rustfmt::skip]
impl PageOrder for InTurn {
    fn new(_: usize, _: usize) -> Self { InTurn::default() }
    fn insert_mark<L: MarkLocations>(&mut self, _: &L, n: u32, _: bool) { self.came.push(n); }
    fn device_page_restored<L: MarkLocations>(&mut self, _: &L, n: u32) { self.asked.retain(|x| *x != n); }
    fn left_card<L: MarkLocations>(&mut self, _: &L, n: u32) { self.host.retain(|x| *x != n); self.host.push(n); }
    fn gone<L: MarkLocations>(&mut self, _: &L, n: u32, _: u32) {
        for l in [&mut self.came, &mut self.host, &mut self.kept, &mut self.asked] { l.retain(|x| *x != n); }
    }
    fn offload_started<L: MarkLocations>(&mut self, _: &L, _: u32, _: bool) {}
    fn offload_cancelled<L: MarkLocations>(&mut self, _: &L, _: u32) {}
    fn offload_finished<L: MarkLocations>(&mut self, _: &L, _: u32) -> Option<u32> { None }
    fn wanted<L: MarkLocations>(&mut self, _: &L, n: u32, comes: bool) { if comes { self.asked.push(n) } else if self.host.contains(&n) { self.host.retain(|x| *x != n); self.host.push(n) } }
    fn next_out<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, at: &L, may: &F) -> Option<(u32, StateOffload)> {
        let n = self.came.iter().copied().find(|n| at.mark_location(*n).is_some_and(|x| !x.in_host_cache && !x.sent) && may(*n))?;
        Some((n, if at.mark_location(n)?.recurrent_state { StateOffload::MakesRoom } else { StateOffload::NotOffloaded }))
    }
    fn grows<L: MarkLocations>(&mut self, _: &L, n: u32) { self.grown.push(n); }
    fn next_begun<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, at: &L, may: &F) -> Option<u32> {
        self.grown.iter().copied().find(|n| at.mark_location(*n).is_some_and(|x| !x.in_host_cache && !x.sent) && may(*n))
    }
    fn next_off<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, at: &L, may: &F, copied: bool) -> Option<u32> {
        self.came.iter().copied().find(|n| at.mark_location(*n).is_some_and(|x| x.in_host_cache == copied) && may(*n))
    }
    fn next_gives<L: MarkLocations, F: Fn(u64) -> bool>(&mut self, _: &L, _: &F) -> Option<u32> {
        if self.next_eviction_is_awaited() {
            let n = self.host.remove(0);
            self.asked.retain(|x| *x != n);
            self.host.push(n);
        }
        self.host.first().copied()
    }
    fn max_evictable_marks(&self) -> usize { self.host.len() + self.kept.len() }
    fn next_eviction_is_awaited(&self) -> bool { self.host.first().is_some_and(|n| self.asked.contains(n)) }
    fn gave<L: MarkLocations>(&mut self, _: &L, n: u32, kept: bool) { self.host.retain(|x| *x != n); if kept { self.kept.push(n); } }
    fn gives_too<L: MarkLocations>(&self, _: &L, _: u32) -> bool { false }
    fn gave_all<L: MarkLocations>(&mut self, _: &L, _: u32) {}
    fn first_dependent_page<L: MarkLocations>(&self, _: &L, n: u32) -> u32 { n }
    fn next_state_gives<L: MarkLocations>(&mut self, _: &L) -> Option<u32> { None }
}

#[rustfmt::skip]
impl HostWindowOrder for InTurn {
    fn should_offload_window_page<L: MarkLocations>(&self, _: &L, _: u32, _: usize) -> bool { true }
    fn window_passed<L: MarkLocations, F: Fn(u32) -> LaterReader>(&mut self, _: &L, n: u32, _: usize, begins: &F) { BEGINS.set(Some(begins(n) != LaterReader::Nobody)); }
    fn next_window_gives<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, at: &L, held: &F) -> Option<u32> {
        HELD.set((0..at.marks() as u32).filter(|n| at.mark_location(*n).is_some() && held(*n)).count());
        None
    }
}

/// An order of windowed pages: those that their token sequence left behind its window go first, and
/// each kind goes in the order in which it was added.
#[derive(Default)]
pub(in crate::session::control::prefix_cache) struct WindowInTurn {
    left: Vec<u32>,
    used: Vec<u32>,
    prompts: Vec<u32>,
    /// The last pages before the end of the last prompt, on the GPU or not.
    before_end: Vec<u32>,
    pub(in crate::session::control::prefix_cache) prompt_ends_offloaded: bool,
}

#[rustfmt::skip]
impl WindowedPageOrder for WindowInTurn {
    fn new(_: usize, prompt_ends_offloaded: bool) -> Option<Self> { Some(WindowInTurn { prompt_ends_offloaded, ..WindowInTurn::default() }) }
    fn evict(&mut self, n: u32) { for l in [&mut self.left, &mut self.used] { l.retain(|x| *x != n); } }
    fn gone(&mut self, n: u32) { self.evict(n); for l in [&mut self.prompts, &mut self.before_end] { l.retain(|x| *x != n); } }
    fn note_mark_used(&mut self, n: u32) { self.evict(n); self.used.push(n); }
    fn passes(&mut self, _: u32) {}
    fn insert(&mut self, list: &[u32], k: usize, back: usize, _: u64, given: bool, _: bool) {
        if given { self.prompts.push(list[k]); }
        if self.ends_a_prompt(list, k) { self.before_end = list[k.saturating_sub(back)..k].to_vec(); }
        self.note_mark_used(list[k]);
        if k >= back && !self.before_end.contains(&list[k - back]) { self.evict(list[k - back]); self.left.push(list[k - back]); }
    }
    fn ends_a_prompt(&self, list: &[u32], k: usize) -> bool { self.prompt_ends_offloaded && k > 0 && !self.prompts.contains(&list[k]) && self.prompts.contains(&list[k - 1]) }
    fn is_before_last_prompt_end(&self, n: u32) -> bool { self.is_wanted(n) && self.is_before_an_end(n) }
    fn is_before_an_end(&self, n: u32) -> bool { self.before_end.contains(&n) }
    fn is_left(&self, n: u32) -> bool { self.left.contains(&n) }
    fn is_wanted(&self, n: u32) -> bool { self.used.contains(&n) }
    fn later_reader(&self, n: u32) -> LaterReader { if self.is_before_an_end(n) { LaterReader::SameConversation } else { LaterReader::Nobody } }
    fn next_in_order(&self, n: u32) -> Option<u32> { let mut all = self.left.iter().chain(&self.used).copied(); all.find(|x| *x == n)?; all.next() }
    fn oldest(&self) -> Option<u32> { self.left.first().or(self.used.first()).copied() }
}

thread_local! {
    /// Whether the order was told that others may begin at the mark of the token sequence that last
    /// became idle.
    pub(in crate::session::control::prefix_cache) static BEGINS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For how many marks the order was told that they should keep their place in the host's
    /// memory, when a windowed page was to be freed.
    pub(in crate::session::control::prefix_cache) static HELD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A run whose requests take in their tokens one at a time.
pub(in crate::session::control::prefix_cache) fn run() -> Lineage {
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
    let row = StepInputForm {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: Vec::new(),
        width: 4,
    };
    let edges = vec![StepEdge {
        id: 0,
        chains: true,
        kept: false,
    }];
    Lineage::open(
        StepSchema {
            rule,
            edges,
            input: 0,
            chain: 0,
            windows: Vec::new(),
            load_edge: 1,
            load_stage: 1,
            input_form: row,
            values: Vec::new(),
            numbers: coral_runtime_session_tables::lineage::keys::ledger_for_kinds(&[], 0),
        },
        1,
    )
}

/// The step of a request that takes in the one token `w`, and its number.
pub(in crate::session::control::prefix_cache) fn step_of(
    line: &mut Lineage,
    w: u32,
) -> (ClaimedStep, u64) {
    let root = line
        .register(
            ReqId(u64::from(w)),
            w.to_le_bytes().to_vec(),
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .expect("a request");
    let on = [&root];
    let parents = [(0_u64, &on[..])];
    let l = StepsToLink {
        parents: &parents,
        take: LinkInputs::Input {
            root: &root,
            lo: 0,
            hi: 1,
        },
        marks: &[],
    };
    assert!(line.check_link(&l).is_ok());
    let t = line.link(&l).pop().expect("a step");
    let n = line.step_number(&t).expect("its number") as u64;
    (line.claim(t).ok().expect("nobody holds it"), n)
}

/// **While a restore reads, one token sequence is freed to make room, and no more.** Four token
/// sequences are only in the host cache and fill the host's memory. The place of the one that is
/// freed for a new page becomes free only after the restore. Until then no other token sequence is
/// freed for it, however often room is asked for. After the restore the place is there.
#[test]
fn a_copy_that_reads_does_not_empty_the_hosts_memory() {
    let (mut line, mut s, mut host_pools) =
        (run(), Stores::new(&[8], 1, 8), HostCachePools::new(&[4]));
    let table = TieredMarks::new(List::default(), 16, 8, 4, 0).expect("so few marks");
    let mut prefix_cache =
        PrefixCacheCoordinator::new(table, 8, 1, false, Ghost::assume_new(), Ghost::assume_new());
    for w in 0..4_u32 {
        let (step, number) = step_of(&mut line, w);
        let tail = w.to_le_bytes();
        let new = PagePut {
            tail: &tail,
            number,
            pages: &[w],
            recurrent_state: false,
            diverges: false,
            now: number,
        };
        assert!(prefix_cache
            .cache
            .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &new)
            .is_ok());
        let out = prefix_cache
            .cache
            .choose_mark_to_offload(|_| true)
            .expect("the text rests");
        prefix_cache
            .cache
            .start_offload(out.mark_id, out.recurrent_state);
        let page = host_pools.take(PAGE).expect("a place in the host cache");
        assert!(host_pools.keep_filled_place(PAGE, page));
        assert!(prefix_cache.cache.record_offloaded(
            out.mark_id,
            HostCachePlaces {
                page,
                recurrent_state: None,
                window: None
            }
        ));
        assert!(
            prefix_cache.cache.evict_offloaded_page(|_| true),
            "its page leaves the card"
        );
    }
    assert_eq!(
        (prefix_cache.cache.counts(), host_pools.free_count(PAGE)),
        ((4, 0), 0)
    );
    // A restore reads there.
    host_pools.launch_copy(9);
    assert!(
        !prefix_cache.make_host_room(
            &mut host_pools,
            &mut s,
            &mut StateUnits::new(1, None),
            PAGE,
            1,
            Ghost::assume_new()
        ),
        "the place waits for the copy"
    );
    assert_eq!(
        (prefix_cache.cache.counts(), host_pools.free_count(PAGE)),
        ((3, 0), 0),
        "one text for one place"
    );
    // Asked again before the restore is over: a place will become free, so no other token sequence
    // is freed.
    assert!(!prefix_cache.make_host_room(
        &mut host_pools,
        &mut s,
        &mut StateUnits::new(1, None),
        PAGE,
        1,
        Ghost::assume_new()
    ));
    assert_eq!(
        (prefix_cache.cache.counts(), host_pools.free_count(PAGE)),
        ((3, 0), 0),
        "and none more, though it was asked again"
    );
    host_pools.finish_copies(9);
    assert!(prefix_cache.make_host_room(
        &mut host_pools,
        &mut s,
        &mut StateUnits::new(1, None),
        PAGE,
        1,
        Ghost::assume_new()
    ));
    assert_eq!(
        (prefix_cache.cache.counts(), host_pools.free_count(PAGE)),
        ((3, 0), 1),
        "the place of the one that went"
    );
    // With no copy in flight, each token sequence that is freed makes a place at once, and no more
    // are freed than needed.
    assert!(prefix_cache.make_host_room(
        &mut host_pools,
        &mut s,
        &mut StateUnits::new(1, None),
        PAGE,
        3,
        Ghost::assume_new()
    ));
    assert_eq!(
        (prefix_cache.cache.counts(), host_pools.free_count(PAGE)),
        ((1, 0), 3)
    );
}

/// **A token sequence that is being restored gives up its own copies, so the next one does not lose
/// its end.** The host's memory is full, the token sequence that left the GPU first is being
/// restored, and an offload wants a place: none is freed before that restore is over. If the
/// restore failed, the next token sequence is freed, and nothing waits forever.
#[test]
fn a_text_on_its_way_back_costs_no_other_one_its_end() {
    for comes in [true, false] {
        let (mut line, mut s, mut host_pools) =
            (run(), Stores::new(&[8], 1, 8), HostCachePools::new(&[2]));
        let table = TieredMarks::new(List::default(), 16, 8, 2, 0).expect("so few marks");
        let mut prefix_cache = PrefixCacheCoordinator::new(
            table,
            8,
            1,
            false,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        let mut marks = vec![];
        for w in 0..2_u32 {
            let (step, number) = step_of(&mut line, w);
            let tail = w.to_le_bytes();
            let new = PagePut {
                tail: &tail,
                number,
                pages: &[w],
                recurrent_state: false,
                diverges: false,
                now: number,
            };
            assert!(prefix_cache
                .cache
                .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &new)
                .is_ok());
            let out = prefix_cache
                .cache
                .choose_mark_to_offload(|_| true)
                .expect("the text rests");
            prefix_cache
                .cache
                .start_offload(out.mark_id, out.recurrent_state);
            let page = host_pools.take(PAGE).expect("a place in the host cache");
            assert!(
                host_pools.keep_filled_place(PAGE, page)
                    && prefix_cache.cache.record_offloaded(
                        out.mark_id,
                        HostCachePlaces {
                            page,
                            recurrent_state: None,
                            window: None
                        }
                    )
            );
            assert!(
                prefix_cache.cache.evict_offloaded_page(|_| true),
                "its page leaves the card"
            );
            marks.push(out.mark_id);
        }
        prefix_cache.cache.is_wanted(marks[0], true);
        host_pools.launch_copy(9);
        assert!(!prefix_cache.make_host_room(
            &mut host_pools,
            &mut s,
            &mut StateUnits::new(1, None),
            PAGE,
            1,
            Ghost::assume_new()
        ));
        assert_eq!(
            (prefix_cache.cache.counts(), host_pools.lacks(PAGE, 1)),
            ((2, 0), 1),
            "nobody went"
        );
        if comes {
            assert!(prefix_cache
                .cache
                .record_restored(marks[0], CachedPageId(5)));
        }
        host_pools.finish_copies(9);
        assert!(prefix_cache.make_host_room(
            &mut host_pools,
            &mut s,
            &mut StateUnits::new(1, None),
            PAGE,
            1,
            Ghost::assume_new()
        ));
        let left = if comes { (2, 1) } else { (1, 0) };
        assert_eq!(
            (prefix_cache.cache.counts(), host_pools.free_count(PAGE)),
            (left, 1),
            "it came back: {comes}"
        );
    }
}

/// **A token sequence that has nothing to free does not block the others.** The first one in the
/// order is on the GPU again, and its copy has the only state. The next one frees its place in the
/// same call.
#[test]
fn a_copy_with_the_only_state_does_not_hold_up_the_line() {
    let (mut line, mut s, mut host_pools) =
        (run(), Stores::new(&[8], 1, 8), HostCachePools::new(&[2, 1]));
    let table = TieredMarks::new(List::default(), 16, 8, 2, 0).expect("so few marks");
    let mut prefix_cache =
        PrefixCacheCoordinator::new(table, 8, 1, false, Ghost::assume_new(), Ghost::assume_new());
    let mut marks = vec![];
    for w in 0..2_u32 {
        let (step, number) = step_of(&mut line, w);
        let tail = w.to_le_bytes();
        let new = PagePut {
            tail: &tail,
            number,
            pages: &[w],
            recurrent_state: w == 0,
            diverges: false,
            now: number,
        };
        assert!(prefix_cache
            .cache
            .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &new)
            .is_ok());
        let out = prefix_cache
            .cache
            .choose_mark_to_offload(|_| true)
            .expect("the text rests");
        prefix_cache
            .cache
            .start_offload(out.mark_id, out.recurrent_state);
        let page = host_pools.take(PAGE).expect("a place in the host cache");
        let recurrent_state = out
            .recurrent_state
            .then(|| host_pools.take(STATE).expect("a place for its state"));
        assert!(
            host_pools.keep_filled_place(PAGE, page)
                && recurrent_state.is_none_or(|p| host_pools.keep_filled_place(STATE, p))
        );
        assert!(prefix_cache.cache.record_offloaded(
            out.mark_id,
            HostCachePlaces {
                page,
                recurrent_state,
                window: None
            }
        ));
        assert!(
            prefix_cache.cache.evict_offloaded_page(|_| true),
            "its page leaves the card"
        );
        marks.push(out.mark_id);
    }
    assert!(prefix_cache
        .cache
        .record_restored(marks[0], CachedPageId(5)));
    assert!(prefix_cache.make_host_room(
        &mut host_pools,
        &mut s,
        &mut StateUnits::new(1, None),
        PAGE,
        1,
        Ghost::assume_new()
    ));
    assert_eq!(
        (
            prefix_cache.cache.counts(),
            host_pools.free_count(PAGE),
            host_pools.free_count(STATE)
        ),
        ((1, 1), 1, 0),
        "the first one keeps both"
    );
}

/// A full device pool of `n` pages. The prefix cache holds each without a host copy, and their
/// requests are over. Batches 1 to `n` wrote one page each, and the pages are returned in that
/// order. `running`: the last batch is not over.
fn pages_without_copy(
    n: u32,
    running: bool,
) -> (PrefixCacheCoordinator<TieredMarks<List>>, Stores, Vec<u32>) {
    pages_of(n, running, false)
}

/// The same. `held`: their requests are still running and hold them.
fn pages_of(
    n: u32,
    running: bool,
    held: bool,
) -> (PrefixCacheCoordinator<TieredMarks<List>>, Stores, Vec<u32>) {
    let (mut line, mut s) = (run(), Stores::new(&[n], n as usize, 8));
    let table = TieredMarks::new(List::default(), 16, n as usize, 1, 0).expect("so few marks");
    let mut prefix_cache = PrefixCacheCoordinator::new(
        table,
        n as usize,
        1,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let mut pages = vec![];
    for token in 0..n {
        let (request_slot, batch) = (token as usize, u64::from(token) + 1);
        s.assign_request_slot(request_slot);
        assert!(s.grow(0, request_slot));
        let page = s.pages_of(0, request_slot)[0];
        pages.push(page);
        s.launch(batch, &[], Ghost::assume_new());
        s.judged(request_slot, Ghost::assume_new());
        s.queue_page_for_cache(PageToOffer {
            request_slot,
            page_index: 0,
        });
        assert!(s.offer(1));
        if !held {
            s.release_whole_request_slot(request_slot);
        }
        if batch < u64::from(n) || !running {
            s.finish_invocation_in_stores(batch);
        }
        let ((step, number), tail) = (step_of(&mut line, token), token.to_le_bytes());
        let new = PagePut {
            tail: &tail,
            number,
            pages: &[page],
            recurrent_state: false,
            diverges: false,
            now: number,
        };
        assert!(prefix_cache
            .cache
            .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &new)
            .is_ok());
    }
    let all = n as usize;
    assert_eq!(
        (prefix_cache.cache.counts(), s.lacks(PAGE, 1, all)),
        ((all, all), all)
    );
    (prefix_cache, s, pages)
}

/// **A page whose last writer still runs is not evicted for lack of a copy**: the copy starts once
/// that batch is over. If it were evicted, its tokens would have to run again. If the host takes no
/// copy, the page is evicted either way.
#[test]
fn a_page_waits_for_its_writer_and_is_not_evicted_without_a_copy() {
    for running in [false, true] {
        for (copies, kept) in [
            (OutCopies::MayGo, true),
            (OutCopies::InFlight, true),
            (OutCopies::Full, false),
        ] {
            let (mut prefix_cache, mut s, _) = pages_without_copy(1, running);
            prefix_cache.makes_room(
                &mut s,
                &mut StateUnits::new(1, None),
                1,
                (None, 0),
                copies,
                Ghost::assume_new(),
            );
            assert_eq!(
                prefix_cache.cache.counts() == (1, 1),
                kept,
                "writer running: {running}, kept: {kept}"
            );
        }
    }
}

/// **The wait ends with the writer.** While the writer runs no copy may start, since a copy may
/// read the page alongside the batches. Once it is over, the page is the next one to copy, so a
/// request that needs room gets it.
#[test]
fn a_page_can_be_copied_once_its_writer_is_over() {
    let (mut prefix_cache, mut s, pages) = pages_without_copy(1, true);
    assert!(
        prefix_cache.next_out(&s, Ghost::assume_new()).is_none(),
        "its writer runs"
    );
    prefix_cache.makes_room(
        &mut s,
        &mut StateUnits::new(1, None),
        1,
        (None, 0),
        OutCopies::MayGo,
        Ghost::assume_new(),
    );
    s.finish_invocation_in_stores(1);
    assert!(
        prefix_cache
            .next_out(&s, Ghost::assume_new())
            .is_some_and(|g| g.device_page == pages[0]),
        "no batch runs, so its copy starts"
    );
}

/// **A copy of a page that is still read makes no room.** The page of a running request may be
/// copied once its writer is over. A caller that lacks room is not offered it, since the page
/// stays: it would wait for one such copy after another.
#[test]
fn a_page_that_is_read_may_be_copied_and_gives_nobody_room() {
    for running in [true, false] {
        let (mut prefix_cache, s, pages) = pages_of(1, running, true);
        assert!(
            prefix_cache
                .next_beside_a_reader(&s, false, &|_| true, Ghost::assume_new())
                .is_none(),
            "nobody said that a copy may begin"
        );
        prefix_cache.copy_may_begin(&s, pages[0], Ghost::assume_new());
        let next = prefix_cache.next_beside_a_reader(&s, false, &|_| true, Ghost::assume_new());
        assert_eq!(
            next.map(|g| g.device_page),
            (!running).then_some(pages[0]),
            "its writer runs: {running}"
        );
        assert!(
            prefix_cache
                .next_without_copy(&s, true, Ghost::assume_new())
                .is_none(),
            "it makes no room"
        );
        assert!(
            prefix_cache.next_out(&s, Ghost::assume_new()).is_none(),
            "it does not rest"
        );
    }
}

/// **The order of the copies is unchanged**: of two idle pages neither is evicted, and the one
/// whose writer is over is copied first.
#[test]
fn the_page_with_a_finished_writer_is_copied_first() {
    let (mut prefix_cache, mut s, pages) = pages_without_copy(2, true);
    prefix_cache.makes_room(
        &mut s,
        &mut StateUnits::new(1, None),
        2,
        (None, 0),
        OutCopies::MayGo,
        Ghost::assume_new(),
    );
    assert_eq!(prefix_cache.cache.counts(), (2, 2), "both stay");
    assert!(
        prefix_cache
            .next_out(&s, Ghost::assume_new())
            .is_some_and(|g| g.device_page == pages[0]),
        "batch 1 is over, batch 2 runs"
    );
    s.finish_invocation_in_stores(2);
    prefix_cache.makes_room(
        &mut s,
        &mut StateUnits::new(1, None),
        2,
        (None, 0),
        OutCopies::Full,
        Ghost::assume_new(),
    );
    assert_eq!(
        (prefix_cache.cache.counts(), s.lacks(PAGE, 1, 2)),
        ((0, 0), 0),
        "the host takes none: both are evicted"
    );
}

/// **Pages that a request slot reads are no room**, even if they are in the host's memory too: none
/// of them can be evicted.
#[test]
fn what_a_request_slot_reads_is_no_room() {
    let mut s = Stores::new(&[8], 2, 8);
    s.assign_request_slot(0);
    assert!(s.grow(0, 0) && s.grow(0, 0) && s.grow(0, 0));
    assert_eq!(s.free_pages_in(0), 5);
    assert!(s.has_room_for(0, 0, 5), "so many are free");
    assert!(
        !s.has_room_for(0, 4, 8),
        "of the four that lie in the host cache too the request slot may read three"
    );
    assert!(s.has_room_for(0, 6, 8), "and three of six can leave");
}

/// The fault of a [`Bad`] order: it says that a page on the GPU should be freed together with one
/// that is only in the host's memory.
const THE_CARDS: usize = 0;
/// The next one that it names to free a place has none there.
const HAS_NONE: usize = 1;
/// It names a number that no mark has.
const NOBODY: usize = 2;
/// It keeps naming one that has nothing to free, and says that as many as a number can count could
/// free something.
const FOR_EVER: usize = 3;

/// An order that is right except for the fault `WHAT`.
struct Bad<const WHAT: usize> {
    right: InTurn,
    asked: usize,
}

#[rustfmt::skip]
impl<const WHAT: usize> PageOrder for Bad<WHAT> {
    fn new(marks: usize, checkpoint_interval_pages: usize) -> Self { Bad { right: InTurn::new(marks, checkpoint_interval_pages), asked: 0 } }
    fn insert_mark<L: MarkLocations>(&mut self, at: &L, n: u32, parts: bool) { self.right.insert_mark(at, n, parts); }
    fn device_page_restored<L: MarkLocations>(&mut self, at: &L, n: u32) { self.right.device_page_restored(at, n); }
    fn left_card<L: MarkLocations>(&mut self, at: &L, n: u32) { self.right.left_card(at, n); }
    fn gone<L: MarkLocations>(&mut self, at: &L, n: u32, before: u32) { self.right.gone(at, n, before); }
    fn offload_started<L: MarkLocations>(&mut self, at: &L, n: u32, recurrent_state: bool) { self.right.offload_started(at, n, recurrent_state); }
    fn offload_cancelled<L: MarkLocations>(&mut self, at: &L, n: u32) { self.right.offload_cancelled(at, n); }
    fn offload_finished<L: MarkLocations>(&mut self, at: &L, n: u32) -> Option<u32> { self.right.offload_finished(at, n) }
    fn wanted<L: MarkLocations>(&mut self, at: &L, n: u32, comes: bool) { self.right.wanted(at, n, comes); }
    fn next_out<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, at: &L, may: &F) -> Option<(u32, StateOffload)> { self.right.next_out(at, may) }
    fn next_off<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, at: &L, may: &F, copied: bool) -> Option<u32> { self.right.next_off(at, may, copied) }
    fn next_gives<L: MarkLocations, F: Fn(u64) -> bool>(&mut self, at: &L, stays: &F) -> Option<u32> {
        self.asked += 1;
        assert!(self.asked <= 100, "asked without end");
        let mut all = 0..at.marks() as u32;
        match WHAT {
            HAS_NONE => all.find(|n| at.mark_location(*n).is_some_and(|x| !x.in_host_cache)),
            NOBODY => all.find(|n| at.mark_location(*n).is_none()),
            FOR_EVER => all.find(|n| at.mark_location(*n).is_some_and(|x| x.on_device && x.in_host_cache)),
            _ => self.right.next_gives(at, stays),
        }
    }
    fn max_evictable_marks(&self) -> usize { usize::MAX }
    fn next_eviction_is_awaited(&self) -> bool { self.right.next_eviction_is_awaited() }
    fn gave<L: MarkLocations>(&mut self, at: &L, n: u32, kept: bool) { self.right.gave(at, n, kept); }
    fn gives_too<L: MarkLocations>(&self, at: &L, n: u32) -> bool { self.right.gives_too(at, n) }
    fn gave_all<L: MarkLocations>(&mut self, at: &L, n: u32) { self.right.gave_all(at, n); }
    fn first_dependent_page<L: MarkLocations>(&self, at: &L, n: u32) -> u32 {
        let on_device = (0..at.marks() as u32).find(|c| at.mark_location(*c).is_some_and(|x| x.on_device));
        if WHAT == THE_CARDS { on_device.expect("a page on the card") } else { n }
    }
    fn next_state_gives<L: MarkLocations>(&mut self, at: &L) -> Option<u32> { self.right.next_state_gives(at) }
}

impl<const WHAT: usize> HostWindowOrder for Bad<WHAT> {}

/// Asks for room for one page in a host's memory with one place. Token sequence 0 has that place,
/// with a state, and left the GPU; `back`: it was restored since. Token sequence 1 is only on the
/// GPU. Returns whether there is room, how often the order was asked, how many marks remain and how
/// many of them are on the GPU, and where on the GPU token sequence 1 is.
fn room_by<const WHAT: usize>(back: bool) -> (bool, usize, (usize, usize), Option<u32>) {
    let (mut line, mut s, mut host_pools) =
        (run(), Stores::new(&[8], 1, 8), HostCachePools::new(&[1, 1]));
    let table = TieredMarks::new(Texts::<Bad<WHAT>>::default(), 16, 8, 1, 0).expect("so few marks");
    let mut prefix_cache =
        PrefixCacheCoordinator::new(table, 8, 1, false, Ghost::assume_new(), Ghost::assume_new());
    let mut marks = vec![];
    for w in 0..2_u32 {
        let (step, number) = step_of(&mut line, w);
        let tail = w.to_le_bytes();
        let new = PagePut {
            tail: &tail,
            number,
            pages: &[w],
            recurrent_state: w == 0,
            diverges: false,
            now: number,
        };
        assert!(prefix_cache
            .cache
            .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &new)
            .is_ok());
        let out = prefix_cache
            .cache
            .choose_mark_to_offload(|_| true)
            .expect("the text rests");
        marks.push(out.mark_id);
        if w == 0 {
            prefix_cache
                .cache
                .start_offload(out.mark_id, out.recurrent_state);
            let (page, recurrent_state) = (
                host_pools.take(PAGE).expect("a place in the host cache"),
                host_pools.take(STATE).expect("a place for its state"),
            );
            assert!(
                host_pools.keep_filled_place(PAGE, page)
                    && host_pools.keep_filled_place(STATE, recurrent_state)
            );
            assert!(prefix_cache.cache.record_offloaded(
                out.mark_id,
                HostCachePlaces {
                    page,
                    recurrent_state: Some(recurrent_state),
                    window: None
                }
            ));
            assert!(
                prefix_cache.cache.evict_offloaded_page(|_| true),
                "its page leaves the card"
            );
        }
    }
    if back {
        assert!(prefix_cache
            .cache
            .record_restored(marks[0], CachedPageId(5)));
    }
    let ok = prefix_cache.make_host_room(
        &mut host_pools,
        &mut s,
        &mut StateUnits::new(1, None),
        PAGE,
        1,
        Ghost::assume_new(),
    );
    (
        ok,
        prefix_cache.cache.order().asked,
        prefix_cache.cache.counts(),
        prefix_cache.cache.device_page_of(marks[1]),
    )
}

/// **An order that names a page on the GPU does not get it freed.** Only the token sequence that is
/// only in the host's memory is freed.
#[test]
fn a_bad_order_takes_no_page_from_the_card() {
    assert_eq!(room_by::<THE_CARDS>(false), (true, 1, (1, 1), Some(1)));
}

/// **An order that names a mark without a place there is not asked again**, and nothing is freed.
#[test]
fn a_bad_order_that_names_nobody_ends_the_call() {
    assert_eq!(
        room_by::<HAS_NONE>(false),
        (false, 1, (2, 1), Some(1)),
        "one that lies on the card alone"
    );
    assert_eq!(
        room_by::<NOBODY>(false),
        (false, 1, (2, 1), Some(1)),
        "a number of no mark"
    );
}

/// **An order is asked at most as often as there are marks**, even if it says that all could free
/// something and keeps naming one that keeps its copy, the only one with its state.
#[test]
fn a_bad_order_is_not_asked_for_ever() {
    assert_eq!(room_by::<FOR_EVER>(true), (false, 16, (2, 2), Some(1)));
}
