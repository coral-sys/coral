//! **A policy by which no request reuses what another one computed** ([`NoReuse`]), and its tree of
//! marks ([`NoMarks`]). No such tree can be made, so none of its calls ever runs.
#[cfg(verus_keep_ghost)]
use super::PrefixMarkFacts;
use super::order::{
    HostWindowOrder, LaterReader, MarkLocations, PageOrder, StateOffload, WindowedPageOrder,
};
use super::states::{LookBack, NoStateOrder};
use super::{MarkLookup, CachedPageId, PagePut, PrefixMarks};
use crate::session::control::policy::PageReusePolicy;
use coral_memory_pools::cached::EvictedPage;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::CachedPages;
use coral_runtime_session_tables::lineage::ClaimedStep;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepFact;
use vstd::pervasive::unreached;
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

/// **No request reuses what another one computed**: a session with this policy keeps no pages for
/// later requests. It has no configuration.
pub struct NoReuse;

impl PageReusePolicy for NoReuse {
    type Config = ();

    type CacheMarks = NoMarks;

    fn fresh(_config: ()) -> (p: Self) {
        NoReuse
    }

    fn marks(&self, _bytes: usize, _run: Ghost<Loc>) -> (t: Option<NoMarks>) {
        None
    }
}

/// The tree of [`NoReuse`]. No value of it is ever made.
pub struct NoMarks(());

impl PrefixMarks for NoMarks {
    type Place = ();

    type Order = NoOrder;

    type WindowedOrder = NoOrder;

    type States = NoStateOrder;

    fn states_order(
        &self,
        _units: usize,
        _request_slots: usize,
        _each: usize,
        _bounds: LookBack,
    ) -> (o: NoStateOrder) {
        NoStateOrder
    }

    open spec fn inv(&self) -> bool {
        false
    }

    open spec fn run(&self) -> Loc {
        arbitrary()
    }

    open spec fn stores_per_mark(&self) -> int {
        0
    }

    open spec fn page_token_bytes(&self) -> nat {
        0
    }

    open spec fn marks_by_page(&self) -> Map<int, PrefixMarkFacts> {
        Map::empty()
    }

    open spec fn kept(&self, f: StepFact) -> bool {
        false
    }

    open spec fn cached(&self, e: int) -> CachedPages {
        Map::empty()
    }

    open spec fn evicted_count(&self) -> nat {
        0
    }

    open spec fn at(&self, f: (), n: Option<int>) -> bool {
        false
    }

    open spec fn same(&self, was: &Self) -> bool {
        false
    }

    open spec fn marks_removed_from(&self, was: &Self) -> bool {
        false
    }

    proof fn lemma_end(&self, n: int) {
    }

    proof fn lemma_page(&self) {
    }

    proof fn lemma_at(&self, f: (), n: int) {
    }

    proof fn lemma_same_on(&self, mid: &Self, was: &Self) {
    }

    proof fn lemma_same_self(&self) {
    }

    proof fn lemma_same(&self, was: &Self) {
    }

    proof fn lemma_left(&self, was: &Self) {
        reveal(crate::session::control::marks::marks_subset);
    }

    proof fn lemma_part(&self, was: &Self, e: int) {
    }

    proof fn lemma_page_end(&self, e: int, p: int) -> (n: int) {
        0
    }

    proof fn lemma_one_end(&self, n: int, k: int, e: int) {
    }

    fn look<F: Fn(u32, u64, bool) -> bool>(
        &mut self,
        _text: &[u8],
        _upto: usize,
        _now: u64,
        _back: usize,
        _can: F,
    ) -> (r: MarkLookup<()>) {
        unreached()
    }

    fn page_bytes(&self) -> (n: usize) {
        unreached()
    }

    fn pages_in(&self, _found: usize) -> (n: usize) {
        unreached()
    }

    fn whole_pages(&self, _f: &(), _at: Ghost<Option<int>>) -> (n: usize) {
        unreached()
    }

    fn root(&self) -> (f: Self::Place) {
        unreached()
    }

    fn step(&self, _f: &(), _at: Ghost<Option<int>>, _n: usize) -> (r: Option<
        (&ClaimedStep, u64, bool, u32),
    >) {
        unreached()
    }

    fn farthest<F: Fn(u64) -> bool>(&self, _f: &(), _at: Ghost<Option<int>>, _stays: F) -> (n:
        usize) {
        unreached()
    }

    fn way(&self, _f: &(), _at: Ghost<Option<int>>, _n: usize, _e: usize, _out: &mut Vec<u32>) {
        unreached()
    }

    fn place(&self, _n: u32) -> (f: Option<()>) {
        unreached()
    }

    fn mark_at_place(&self, _f: &(), _at: Ghost<Option<int>>) -> (n: Option<u32>) {
        unreached()
    }

    fn mark(&self, _n: u32) -> (r: Option<(&ClaimedStep, u64, bool)>) {
        unreached()
    }

    fn only_way_to(&self, _from: CachedPageId, _to: CachedPageId) -> (b: bool) {
        unreached()
    }

    fn no_divergence_after(&self, _n: u32) -> (b: bool) {
        true
    }

    fn next_equal(&self, _n: u32) -> (e: Option<u32>) {
        unreached()
    }

    fn has_offloaded_state(&self, _page: CachedPageId) -> (b: bool) {
        unreached()
    }

    fn put(
        &mut self,
        _text: Ghost<Seq<u8>>,
        _f: &(),
        _ahead: Ghost<Option<int>>,
        _step: ClaimedStep,
        _page: &PagePut<'_>,
    ) -> (r: Result<(), ClaimedStep>) {
        unreached()
    }

    fn invalidate(&mut self, _list: &[u32]) {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        unreached()
    }

    fn remove_leaf_mark(&mut self, _n: u32) -> (ok: bool) {
        unreached()
    }

    fn evict<F: Fn(u32) -> bool>(&mut self, _free: F) -> (ok: bool) {
        unreached()
    }

    fn gone(&self, _e: usize, _gone: &mut Vec<EvictedPage>, _was: Ghost<Self>) {
        unreached()
    }

    fn next_evicted_step(&mut self) -> (s: Option<ClaimedStep>) {
        unreached()
    }
}

/// An order of pages that names none.
pub struct NoOrder;

impl PageOrder for NoOrder {
    fn new(_marks: usize, _stretch: usize) -> (o: Self) {
        NoOrder
    }

    fn insert_mark<L: MarkLocations>(&mut self, _at: &L, _n: u32, _parts: bool) {
    }

    fn device_page_restored<L: MarkLocations>(&mut self, _at: &L, _n: u32) {
    }

    fn left_card<L: MarkLocations>(&mut self, _at: &L, _n: u32) {
    }

    fn gone<L: MarkLocations>(&mut self, _at: &L, _n: u32, _before: u32) {
    }

    fn offload_started<L: MarkLocations>(&mut self, _at: &L, _n: u32, _state: bool) {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
    }

    fn offload_cancelled<L: MarkLocations>(&mut self, _at: &L, _n: u32) {
    }

    fn offload_finished<L: MarkLocations>(&mut self, _at: &L, _n: u32) -> (b: Option<u32>) {
        None
    }

    fn wanted<L: MarkLocations>(&mut self, _at: &L, _n: u32, _comes: bool) {
    }

    fn next_out<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, _at: &L, _may: &F) -> (g: Option<
        (u32, StateOffload),
    >) {
        None
    }

    fn next_off<L: MarkLocations, F: Fn(u32) -> bool>(
        &mut self,
        _at: &L,
        _may: &F,
        _copied: bool,
    ) -> (n: Option<u32>) {
        None
    }

    fn next_gives<L: MarkLocations, F: Fn(u64) -> bool>(&mut self, _at: &L, _stays: &F) -> (n:
        Option<u32>) {
        None
    }

    fn max_evictable_marks(&self) -> (n: usize) {
        0
    }

    fn next_eviction_is_awaited(&self) -> (b: bool) {
        false
    }

    fn gave<L: MarkLocations>(&mut self, _at: &L, _n: u32, _kept: bool) {
    }

    fn gives_too<L: MarkLocations>(&self, _at: &L, _n: u32) -> (b: bool) {
        false
    }

    fn gave_all<L: MarkLocations>(&mut self, _at: &L, _n: u32) {
    }

    fn first_dependent_page<L: MarkLocations>(&self, _at: &L, n: u32) -> (first: u32) {
        n
    }

    fn next_state_gives<L: MarkLocations>(&mut self, _at: &L) -> (n: Option<u32>) {
        None
    }
}

impl HostWindowOrder for NoOrder {

}

impl WindowedPageOrder for NoOrder {
    open spec fn inv(&self) -> bool {
        true
    }

    fn new(_marks: usize, _prompt_ends_offloaded: bool) -> (r: Option<Self>) {
        Some(NoOrder)
    }

    fn evict(&mut self, _n: u32) {
    }

    fn gone(&mut self, _n: u32) {
    }

    fn note_mark_used(&mut self, _n: u32) {
    }

    fn passes(&mut self, _n: u32) {
    }

    fn insert(
        &mut self,
        _list: &[u32],
        _k: usize,
        _back: usize,
        _by: u64,
        _given: bool,
        _others: bool,
    ) {
    }

    fn ends_a_prompt(&self, _list: &[u32], _k: usize) -> (b: bool) {
        false
    }

    fn is_before_last_prompt_end(&self, _n: u32) -> (b: bool) {
        false
    }

    fn is_before_an_end(&self, _n: u32) -> (b: bool) {
        false
    }

    fn is_left(&self, _n: u32) -> (b: bool) {
        false
    }

    fn is_wanted(&self, _n: u32) -> (b: bool) {
        false
    }

    fn later_reader(&self, _n: u32) -> (b: LaterReader) {
        LaterReader::Nobody
    }

    fn next_in_order(&self, _n: u32) -> (m: Option<u32>) {
        None
    }

    fn oldest(&self) -> (n: Option<u32>) {
        None
    }
}

} // verus!
