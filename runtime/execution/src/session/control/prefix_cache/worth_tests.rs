//! Tests of the engine with an order of states that names a fixed state and checks nothing.
use super::super::transfer_requests::tests::List;
use super::{evict_states_for_places, PrefixCacheCoordinator, StateUnits};
use crate::session::control::marks::states::{MayGive, StateName, StateOrder};
use crate::session::control::marks::CachedPageId;
use vstd::prelude::Ghost;

/// It names this one state whenever a place is wanted, whether the state is in use or not.
#[derive(Default)]
pub(in crate::session::control::prefix_cache) struct Names(Option<StateName>);

#[rustfmt::skip]
impl StateOrder for Names {
    fn begins(&mut self, _: usize, _: Option<u64>, _: usize) {}
    fn came(&mut self, _: usize, _: StateName, _: &[u32], _: usize, _: bool) {}
    fn state_not_cached(&mut self, _: StateName) {}
    fn used(&mut self, _: u64) {}
    fn next_needless<F: Fn(CachedPageId, CachedPageId) -> bool>(&mut self, _: bool, _: F) -> Option<StateName> { None }
    fn next_to_give<R: Fn(StateName) -> bool, F: Fn(CachedPageId) -> bool>(&mut self, _: MayGive, _: R, _: F) -> Option<StateName> { self.0 }
    fn forget_removed_states<S: Fn(StateName) -> bool>(&mut self, _: S) {}
    fn alone<S: Fn(StateName) -> bool, F: Fn(CachedPageId) -> bool>(&self, _: S, _: F) -> usize { 0 }
    fn evicted_without_offload(&self) -> u64 { 0 }
}

/// Request slot 0 runs step `step` and leaves its state. Returns the state's name.
fn leaves(s: &mut StateUnits, step: u64) -> StateName {
    let mut words = vec![];
    s.launch(step, &[(0, step)], &mut words);
    s.finish(step);
    let unit = s.offer_slot_state(0, step).expect("a place for the state");
    s.claim_state(step);
    StateName { step, unit }
}

/// **A state that a request slot is about to read is kept even if the order names it again and
/// again**, and the loop ends. The same state is freed once the request slot has a later one.
#[test]
fn a_state_that_a_request_slot_reads_stays_whatever_is_named() {
    let mut s = StateUnits::new(1, Some((9, 0, 0)));
    let prefix_cache = PrefixCacheCoordinator::new(
        List::default(),
        8,
        1,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert!(s.allocate(0, false));
    let first = leaves(&mut s, 10);
    let mut order = Names(Some(first));
    let more = s.state_places(false) + 1;
    evict_states_for_places(
        &mut order,
        &prefix_cache,
        &mut s,
        (false, MayGive::Any),
        more,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert!(
        s.is_state_offered(10),
        "the next step of the request slot reads it"
    );
    let _next = leaves(&mut s, 20);
    let more = s.state_places(false) + 1;
    evict_states_for_places(
        &mut order,
        &prefix_cache,
        &mut s,
        (false, MayGive::Any),
        more,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert!(
        !s.is_state_offered(10) && s.is_state_offered(20),
        "it rests now, and goes"
    );
    assert_eq!(s.state_places(false), more);
}
