//! Which states are evicted, with the real stores and a stand-in for the tree, which only knows
//! from which page a single path leads to which later page.
use super::StatesByUse;
use coral_runtime_execution::session::control::marks::none::NoOrder;
use coral_runtime_execution::session::control::marks::states::{
    LookBack, MayGive, StateName, StateOrder,
};
use coral_runtime_execution::session::control::marks::{
    EvictedPage, MarkLookup, CachedPageId, PagePut, PrefixMarks,
};
use coral_runtime_execution::session::control::prefix_cache::worth::{
    device_only_state_count, needless_go, evict_states_for_places, StateUnits,
};
use coral_runtime_execution::session::control::prefix_cache::PrefixCacheCoordinator;
use coral_runtime_execution::session::control::ClaimedStep;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use vstd::prelude::Ghost;

/// The stand-in for the tree. It holds the pairs of pages of the first store between which only one
/// path leads; how many pages were walked to answer that, where the pages of a token sequence have
/// consecutive numbers; and the pages whose state is in the host cache too.
#[derive(Clone, Default)]
struct Ways(
    Rc<RefCell<Vec<(u32, u32)>>>,
    Rc<Cell<u32>>,
    Rc<RefCell<Vec<u32>>>,
);

#[rustfmt::skip]
impl PrefixMarks for Ways {
    type Place = ();
    type Order = NoOrder;
    type WindowedOrder = NoOrder;
    type States = StatesByUse;
    fn states_order(&self, _: usize, _: usize, _: usize, _: LookBack) -> StatesByUse { unreachable!() }
    fn only_way_to(&self, from: CachedPageId, to: CachedPageId) -> bool {
        self.1.set(self.1.get() + to.0.saturating_sub(from.0));
        self.0.borrow().contains(&(from.0, to.0))
    }
    fn has_offloaded_state(&self, page: CachedPageId) -> bool { self.2.borrow().contains(&page.0) }
    fn no_divergence_after(&self, _: u32) -> bool { unreachable!() }
    fn next_equal(&self, _: u32) -> Option<u32> { unreachable!() }
    fn mark(&self, _: u32) -> Option<(&ClaimedStep, u64, bool)> { unreachable!() }
    fn mark_at_place(&self, (): &(), _: Ghost<Option<vstd::prelude::int>>) -> Option<u32> { unreachable!() }
    fn look<F: Fn(u32, u64, bool) -> bool>(&mut self, _: &[u8], _: usize, _: u64, _: usize, _: F) -> MarkLookup<()> { unreachable!() }
    fn page_bytes(&self) -> usize { unreachable!() }
    fn pages_in(&self, _: usize) -> usize { unreachable!() }
    fn whole_pages(&self, (): &(), _: Ghost<Option<vstd::prelude::int>>) -> usize { unreachable!() }
    fn root(&self) { unreachable!() }
    fn step(&self, (): &(), _: Ghost<Option<vstd::prelude::int>>, _: usize) -> Option<(&ClaimedStep, u64, bool, u32)> { unreachable!() }
    fn farthest<F: Fn(u64) -> bool>(&self, (): &(), _: Ghost<Option<vstd::prelude::int>>, _: F) -> usize { unreachable!() }
    fn way(&self, (): &(), _: Ghost<Option<vstd::prelude::int>>, _: usize, _: usize, _: &mut Vec<u32>) { unreachable!() }
    fn place(&self, _: u32) -> Option<()> { unreachable!() }
    fn put(&mut self, _: Ghost<vstd::seq::Seq<u8>>, (): &(), _: Ghost<Option<vstd::prelude::int>>, _: ClaimedStep, _: &PagePut<'_>) -> Result<(), ClaimedStep> { unreachable!() }
    fn invalidate(&mut self, _: &[u32]) { unreachable!() }
    fn remove_leaf_mark(&mut self, _: u32) -> bool { unreachable!() }
    fn evict<F: Fn(u32) -> bool>(&mut self, _: F) -> bool { unreachable!() }
    fn gone(&self, _: usize, _: &mut Vec<EvictedPage>, _: Ghost<Self>) { unreachable!() }
    fn next_evicted_step(&mut self) -> Option<ClaimedStep> { unreachable!() }
}

/// A state is evicted for a later one within 256 pages, and one call walks at most 768 pages.
const BOUNDS: LookBack = LookBack {
    max_pages_back: 256,
    max_pages_per_call: 768,
    prompt_ends_offloaded: false,
};

/// Random numbers below the given bound, the same ones for the same seed `r`.
fn numbers(mut r: u64) -> impl FnMut(u64) -> u64 {
    move |n| {
        r = r
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (r >> 33) % n
    }
}

/// Those of the states after `steps` that are still kept.
fn stay(s: &StateUnits, steps: &[u64]) -> Vec<u64> {
    steps
        .iter()
        .copied()
        .filter(|step| s.is_state_offered(*step))
        .collect()
}

/// Request slot 0 runs to each of `steps` and leaves a state there, after the page at the given
/// index of `list`. After a step whose number ends in 1, token sequences diverge.
fn leaves(
    prefix_cache: &PrefixCacheCoordinator<Ways>,
    worth: &mut StatesByUse,
    s: &mut StateUnits,
    steps: &[(u64, usize)],
    list: &[u32],
) {
    let mut words = vec![];
    for (step, k) in steps {
        let parts = *step % 10 == 1;
        s.launch(*step, &[(0, *step)], &mut words);
        s.finish(*step);
        evict_states_for_places(
            worth,
            prefix_cache,
            s,
            (false, MayGive::Any),
            1,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        let unit = s
            .offer_slot_state(0, *step)
            .unwrap_or_else(|| panic!("a place for the state behind step {step}"));
        s.claim_state(*step);
        worth.came(0, StateName { step: *step, unit }, list, *k, parts);
        needless_go(
            worth,
            prefix_cache,
            s,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
    }
}

/// **The state before an answer stays until the next prompt leaves a later one**, and a state where
/// two token sequences diverge stays beside both later ones.
#[test]
fn a_state_goes_when_a_later_one_stands_on_its_only_way() {
    let ways = Ways::default();
    let mut s = StateUnits::new(1, Some((9, 0, 0)));
    let prefix_cache = PrefixCacheCoordinator::new(
        ways.clone(),
        8,
        1,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let mut worth = StatesByUse::new(8, 1, 0, BOUNDS);
    assert!(s.allocate(0, false));
    let list = [3, 4, 5, 6, 7, 8];
    // Page 4 belongs to an answer: no state follows it, and the one after page 3 stays.
    leaves(&prefix_cache, &mut worth, &mut s, &[(10, 0)], &list);
    assert_eq!(stay(&s, &[10]), [10]);
    // The next prompt ends with page 5, on the only path from page 3.
    ways.0.borrow_mut().push((3, 5));
    leaves(&prefix_cache, &mut worth, &mut s, &[(20, 2)], &list);
    assert_eq!(stay(&s, &[10, 20]), [20]);
    // Another sequence continues after page 5 too, so its state stays beside the later one. From
    // page 7 the path to page 8 is the only one again.
    leaves(&prefix_cache, &mut worth, &mut s, &[(30, 4)], &list);
    assert_eq!(stay(&s, &[10, 20, 30]), [20, 30]);
    ways.0.borrow_mut().push((7, 8));
    leaves(&prefix_cache, &mut worth, &mut s, &[(40, 5)], &list);
    assert_eq!(
        (stay(&s, &[10, 20, 30, 40]), worth.list.len()),
        (vec![20, 40], 2)
    );
}

/// **A state where token sequences diverge stays, though only one path leads on from it.** The
/// pages of the first sequence were evicted, and the next one that begins alike finds the state.
#[test]
fn a_state_where_texts_part_stays() {
    let ways = Ways(
        Rc::new(RefCell::new(vec![(3, 5), (5, 7)])),
        Rc::default(),
        Rc::default(),
    );
    let mut s = StateUnits::new(1, Some((9, 0, 0)));
    let prefix_cache =
        PrefixCacheCoordinator::new(ways, 8, 1, false, Ghost::assume_new(), Ghost::assume_new());
    let mut worth = StatesByUse::new(8, 1, 0, BOUNDS);
    assert!(s.allocate(0, false));
    leaves(
        &prefix_cache,
        &mut worth,
        &mut s,
        &[(11, 0), (20, 2), (30, 4)],
        &[3, 4, 5, 6, 7],
    );
    assert_eq!(stay(&s, &[11, 20, 30]), [11, 30]);
}

/// One request slot, a store of states with `units` units, two of which hold no cached state, and a
/// tree of token sequences that share no page: page `k` of sequence `t` is `1_000 * t + k`.
struct Texts {
    ways: Ways,
    s: StateUnits,
    prefix_cache: PrefixCacheCoordinator<Ways>,
    worth: StatesByUse,
    steps: u64,
}

impl Texts {
    fn new(units: usize, each: usize) -> Self {
        Self::within(units, each, BOUNDS)
    }

    /// The same with other bounds.
    fn within(units: usize, each: usize, bounds: LookBack) -> Self {
        let ways = Ways::default();
        let mut s = StateUnits::new(1, Some((units, 0, 0)));
        assert!(s.allocate(0, false));
        let prefix_cache = PrefixCacheCoordinator::new(
            ways.clone(),
            8,
            1,
            false,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        Texts {
            ways,
            s,
            prefix_cache,
            worth: StatesByUse::new(units, 1, each, bounds),
            steps: 0,
        }
    }

    /// The request of sequence `t` continues from the state after step `from` and leaves one after
    /// page `k`. Returns its step.
    fn leaves(&mut self, t: u32, from: Option<(u64, usize)>, k: usize) -> u64 {
        if let Some((step, _)) = from {
            self.worth.used(step);
        }
        self.worth.begins(0, from.map(|(step, _)| step), k);
        self.steps += 10;
        let list: Vec<u32> = (0..=k as u32).map(|k| 1_000 * t + k).collect();
        if let Some((_, at)) = from {
            self.ways.0.borrow_mut().push((list[at], list[k]));
        }
        leaves(
            &self.prefix_cache,
            &mut self.worth,
            &mut self.s,
            &[(self.steps, k)],
            &list,
        );
        self.steps
    }
}

/// **A sequence keeps one intermediate state in each stretch, the last one there.** These are
/// evicted before any sequence's last state, the least recently used one first. An intermediate
/// state from which a request continues becomes a last state again.
#[test]
fn a_text_keeps_a_state_in_each_stretch() {
    // Room for five states, and stretches of 8 pages: these ends lie in the stretches 0, 0, 1, 1,
    // 2, 3.
    let mut x = Texts::new(7, 8);
    let (mut from, mut steps) = (None, vec![]);
    for k in [3, 6, 10, 13, 20, 30] {
        let step = x.leaves(1, from, k);
        from = Some((step, k));
        steps.push(step);
    }
    assert_eq!(stay(&x.s, &steps), [20, 40, 50, 60]);
    assert_eq!((x.worth.list.len(), x.worth.way.len()), (1, 3));
    // The sequence was cut after the state of step 40 and continues from there. That state is the
    // last one again until the next one comes, in the same stretch.
    let cut = x.leaves(1, Some((40, 13)), 15);
    assert_eq!(stay(&x.s, &steps), [20, 50, 60]);
    // Four other sequences, and room for one state: the intermediate states make room for three.
    let others: Vec<u64> = (2..=5).map(|t| x.leaves(t, None, 1)).collect();
    assert_eq!(
        stay(&x.s, &steps),
        [0; 0],
        "the last one of the text as it was before the cut was the oldest"
    );
    assert_eq!(stay(&x.s, &others), others);
    assert_eq!(stay(&x.s, &[cut]), [cut]);
}

/// The first piece of a prompt runs past the end of a stretch, so no piece ends before it. The
/// state from which the prompt continued stays there, and a sequence that diverges right after that
/// end continues from it.
#[test]
fn the_state_that_a_prompt_began_after_stays_before_a_stretchs_end() {
    let mut x = Texts::new(7, 512);
    // 1,000 tokens before the end of the first stretch of 32,768, at 64 tokens a page, and 3,000
    // tokens further on.
    let (before, after) = (496, 543);
    let first = x.leaves(1, None, before);
    let second = x.leaves(1, Some((first, before)), after);
    assert_eq!(stay(&x.s, &[first, second]), [first, second]);
    // Within one stretch the earlier state is evicted.
    let third = x.leaves(1, Some((second, after)), after + 40);
    assert_eq!(stay(&x.s, &[first, second, third]), [first, third]);
}

/// An intermediate state that a request uses is a last state again, and the most recently used one:
/// another sequence's last state is evicted before it.
#[test]
fn a_state_on_the_way_that_is_used_is_a_last_one_again() {
    let mut x = Texts::new(5, 8);
    let first = x.leaves(1, None, 3);
    let second = x.leaves(1, Some((first, 3)), 13);
    let other = x.leaves(2, None, 1);
    let steps = |list: &[super::StateAt]| list.iter().map(|x| x.step).collect::<Vec<_>>();
    assert_eq!(
        (steps(&x.worth.way), steps(&x.worth.list)),
        (vec![first], vec![second, other])
    );
    x.worth.used(first);
    assert_eq!(
        (steps(&x.worth.way), steps(&x.worth.list)),
        (vec![], vec![second, other, first])
    );
    evict_states_for_places(
        &mut x.worth,
        &x.prefix_cache,
        &mut x.s,
        (false, MayGive::Any),
        1,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(stay(&x.s, &[first, second, other]), [first, other]);
}

/// **An intermediate state of a prompt is evicted before another conversation's last state**, as
/// soon as its unit would be free: the prompt is still running, and its own last state will be in
/// another stretch.
#[test]
fn a_state_of_a_prompt_under_way_goes_before_anothers_last_one() {
    let mut x = Texts::new(5, 8);
    let others = [x.leaves(1, None, 1), x.leaves(2, None, 1)];
    let list: Vec<u32> = (3_000..3_031).collect();
    x.worth.begins(0, None, 30);
    leaves(&x.prefix_cache, &mut x.worth, &mut x.s, &[(100, 7)], &list);
    x.s.launch(110, &[(0, 110)], &mut vec![]);
    x.s.finish(110);
    evict_states_for_places(
        &mut x.worth,
        &x.prefix_cache,
        &mut x.s,
        (false, MayGive::Any),
        1,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(
        (stay(&x.s, &others), stay(&x.s, &[100])),
        (others.to_vec(), vec![])
    );
}

/// **For draft tokens no conversation loses its last state**: only one that host memory has too is
/// evicted, though an older one without a copy is there. Control: for a state that is to stay that
/// one is evicted as well.
#[test]
fn for_draft_tokens_only_a_copied_state_goes() {
    let mut x = Texts::new(5, 0);
    let chats = [
        x.leaves(1, None, 1),
        x.leaves(2, None, 1),
        x.leaves(3, None, 1),
    ];
    assert_eq!(x.s.state_places(false), 0);
    x.ways.2.borrow_mut().push(2_001);
    let mut stays = |may: MayGive| {
        evict_states_for_places(
            &mut x.worth,
            &x.prefix_cache,
            &mut x.s,
            (false, may),
            3,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        (stay(&x.s, &chats), x.s.state_places(false))
    };
    assert_eq!(stays(MayGive::Copied), (vec![chats[0], chats[2]], 1));
    // The last one is the state that the request in the slot continues from: it is never evicted.
    assert_eq!(stays(MayGive::Any), (vec![chats[2]], 2));
}

/// **A state that a later one made needless is evicted before another sequence's last state, even
/// if nothing was cleaned up in between**: room is asked for right after the page that brought the
/// later state.
#[test]
fn a_needless_state_goes_before_anothers_last_one() {
    let mut x = Texts::new(5, 0);
    let other = x.leaves(1, None, 1);
    let front = x.leaves(2, None, 3);
    x.worth.begins(0, Some(front), 5);
    x.ways.0.borrow_mut().push((2_003, 2_005));
    x.s.launch(100, &[(0, 100)], &mut vec![]);
    x.s.finish(100);
    let unit = x.s.offer_slot_state(0, 100).expect("a place");
    x.s.claim_state(100);
    x.worth.came(
        0,
        StateName { step: 100, unit },
        &(2_000..2_006).collect::<Vec<_>>(),
        5,
        false,
    );
    assert_eq!(x.s.state_places(false), 0);
    evict_states_for_places(
        &mut x.worth,
        &x.prefix_cache,
        &mut x.s,
        (false, MayGive::Any),
        1,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(stay(&x.s, &[other, front, 100]), [other, 100]);
}

/// **The path to a later state is walked only within two stretches**, so a long sequence costs no
/// long walk. A state further ahead stays among the last states.
#[test]
fn a_state_far_in_front_stays_among_the_last_ones() {
    for (k, way) in [(18, 1), (19, 0)] {
        let mut x = Texts::new(7, 8);
        let first = x.leaves(1, None, 2);
        let second = x.leaves(1, Some((first, 2)), k);
        assert_eq!(stay(&x.s, &[first, second]), [first, second]);
        assert_eq!(
            (x.worth.list.len(), x.worth.way.len()),
            (2 - way, way),
            "{k} pages"
        );
    }
}

/// Only a later page of the sequence counts as near, with any setting. With long stretches, no path
/// is walked that is longer than one call may walk.
#[test]
fn near_is_a_later_page_within_the_bound() {
    // Once the first number is the smaller one and once the second, so neither can be used for the
    // other.
    for (back, look) in [(256, 768), (40, 30)] {
        for (each, most) in [
            (0, back),
            (8, 16),
            (512, look),
            (2_048, look),
            (usize::MAX, look),
        ] {
            let worth = StatesByUse::new(
                4,
                1,
                each,
                LookBack {
                    max_pages_back: back,
                    max_pages_per_call: look,
                    prompt_ends_offloaded: false,
                },
            );
            let near = [3, 4, 5, 4 + most, 5 + most].map(|b| worth.near(4, b));
            assert_eq!(
                near,
                [false, false, true, true, false],
                "stretches of {each} within {back} and {look}"
            );
        }
    }
}

/// **The two bounds are advice**: whatever they and the stretches are, each new state gets a unit,
/// the lists have every state that stays, and no call walks more pages than it may.
#[test]
fn with_any_numbers_each_state_has_its_place() {
    const ALL: usize = usize::MAX;
    for (back, look) in [(0, ALL), (ALL, 0), (ALL, ALL), (0, 0), (768, 256)] {
        for each in [0, 1, 8, ALL] {
            let mut below = numbers(11);
            let mut x = Texts::within(
                9,
                each,
                LookBack {
                    max_pages_back: back,
                    max_pages_per_call: look,
                    prompt_ends_offloaded: false,
                },
            );
            let (mut last, mut all) = ([None; 8], vec![]);
            for _ in 0..400 {
                let t = below(8) as usize;
                // A sequence starts anew if its last state was evicted, or before its page numbers
                // reach those of the next sequence.
                let from = last[t].filter(|(step, k)| x.s.is_state_offered(*step) && *k < 900);
                let more = if below(3) == 0 { 90 } else { 20 };
                let k = from.map_or(0, |(_, k)| k + 1) + below(more) as usize;
                let before = x.ways.1.get();
                let step = x.leaves(t as u32, from, k);
                let said = format!("stretches of {each} within {back} and {look}, step {step}");
                assert!((x.ways.1.get() - before) as usize <= look, "{said}");
                last[t] = Some((step, k));
                all.push(step);
                let there = stay(&x.s, &all);
                assert!(
                    there.last() == Some(&step) && there.len() <= 7,
                    "{said}: {there:?}"
                );
                let listed = |step: &u64| {
                    x.worth
                        .list
                        .iter()
                        .chain(&x.worth.way)
                        .any(|at| at.step == *step)
                };
                assert!(there.iter().all(listed), "{said}: {there:?}");
            }
        }
    }
}

/// **A state that is already an intermediate one is not checked again**: for a long prompt that
/// leaves one in each stretch, no page is walked for them. One is still evicted for a later state
/// in its own stretch, and only that path is walked.
#[test]
fn a_state_on_the_way_costs_no_walk() {
    let mut x = Texts::new(8, 8);
    let list: Vec<u32> = (0..31).collect();
    x.ways
        .0
        .borrow_mut()
        .extend([(4, 7), (7, 15), (15, 23), (23, 30)]);
    x.worth.begins(0, None, 30);
    leaves(
        &x.prefix_cache,
        &mut x.worth,
        &mut x.s,
        &[(100, 4), (110, 7)],
        &list,
    );
    assert_eq!((stay(&x.s, &[100, 110]), x.ways.1.get()), (vec![110], 3));
    leaves(
        &x.prefix_cache,
        &mut x.worth,
        &mut x.s,
        &[(120, 15), (130, 23), (140, 30)],
        &list,
    );
    assert_eq!(x.ways.1.get(), 3, "pages looked through");
    assert_eq!(stay(&x.s, &[110, 120, 130, 140]), [110, 120, 130, 140]);
    assert_eq!((x.worth.way.len(), x.worth.list.len()), (3, 1));
}

/// **One call walks a limited number of pages, however many paths wait**, and none waits for the
/// next call: a state whose path is too long for what is left stays, and one with a shorter path
/// after it is still checked.
#[test]
fn many_ways_at_once_are_looked_at_within_the_bound() {
    let mut x = Texts::new(10, 512);
    let fronts: Vec<u64> = (1..=3).map(|t| x.leaves(t, None, 10)).collect();
    // Three conversations leave their next states in one plan invocation, 100, 400 and 400 pages
    // further on, and the last one is checked first.
    for ((t, front), k) in (1..=3).zip(&fronts).zip([110, 410, 410]) {
        let step = 100 + u64::from(t);
        let list: Vec<u32> = (0..=k).map(|k| 1_000 * t + k).collect();
        x.ways.0.borrow_mut().push((list[10], list[k as usize]));
        x.worth.begins(0, Some(*front), k as usize);
        x.s.launch(step, &[(0, step)], &mut vec![]);
        x.s.finish(step);
        let unit = x.s.offer_slot_state(0, step).expect("a place");
        x.s.claim_state(step);
        x.worth
            .came(0, StateName { step, unit }, &list, k as usize, false);
    }
    assert_eq!((x.worth.with_later_state.len(), x.ways.1.get()), (3, 0));
    needless_go(
        &mut x.worth,
        &x.prefix_cache,
        &mut x.s,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(
        (x.ways.1.get(), stay(&x.s, &fronts)),
        (500, vec![fronts[1]])
    );
    needless_go(
        &mut x.worth,
        &x.prefix_cache,
        &mut x.s,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(
        (x.ways.1.get(), stay(&x.s, &[101, 102, 103])),
        (500, vec![101, 102, 103])
    );
}

/// **Of two states after one step the list forgets the one that is named.** One whose page was not
/// inserted is evicted, and the other can still be evicted later to make room.
#[test]
fn of_two_states_after_one_step_one_is_forgotten() {
    let mut s = StateUnits::new(1, Some((6, 0, 0)));
    let prefix_cache = PrefixCacheCoordinator::new(
        Ways::default(),
        8,
        1,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let mut worth = StatesByUse::new(6, 1, 0, BOUNDS);
    assert!(s.allocate(0, false));
    leaves(&prefix_cache, &mut worth, &mut s, &[(10, 0)], &[3]);
    let unit = s.state_unit(10).expect("it stays");
    worth.state_not_cached(StateName {
        step: 10,
        unit: unit + 1,
    });
    needless_go(
        &mut worth,
        &prefix_cache,
        &mut s,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!((stay(&s, &[10]), worth.list.len()), (vec![10], 1));
    worth.state_not_cached(StateName { step: 10, unit });
    needless_go(
        &mut worth,
        &prefix_cache,
        &mut s,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!((stay(&s, &[10]), worth.list.len()), (vec![], 0));
}

/// If only intermediate states may be evicted, no last state is, even the oldest whose unit would
/// be free.
#[test]
fn no_last_state_goes_for_one_on_the_way() {
    let mut x = Texts::new(5, 8);
    let lasts: Vec<u64> = (1..=3).map(|t| x.leaves(t, None, 1)).collect();
    evict_states_for_places(
        &mut x.worth,
        &x.prefix_cache,
        &mut x.s,
        (false, MayGive::Intermediate),
        1,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(
        (stay(&x.s, &lasts), x.s.state_places(false)),
        (lasts.clone(), 0)
    );
    evict_states_for_places(
        &mut x.worth,
        &x.prefix_cache,
        &mut x.s,
        (false, MayGive::Any),
        2,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(
        (stay(&x.s, &lasts), x.s.state_places(false)),
        (vec![lasts[2]], 2)
    );
}

/// **Without stretches, the states that stay are those of a direct rule**: a new state evicts the
/// one that it continues from if that is at most 256 pages before it, and with no unit left the
/// least recently used one is evicted. Over long random runs the same states stay after each call.
#[test]
fn without_stretches_the_same_states_stay_as_by_a_walk() {
    let mut below = numbers(7);
    let (mut x, mut far, mut near) = (Texts::new(9, 0), 0, 0);
    // The states by that rule, the least recently used one first: sequence, page, step.
    let mut recurrent_states: Vec<(u32, usize, u64)> = vec![];
    let mut all = vec![];
    for _ in 0..3_000 {
        let t = below(8) as u32;
        // The request continues from its sequence's last state, or from an earlier one if the
        // sequence was cut.
        let mut of: Vec<_> = recurrent_states
            .iter()
            .filter(|s| s.0 == t)
            .copied()
            .collect();
        of.sort_by_key(|s| s.1);
        let from = if below(4) == 0 { of.first() } else { of.last() }.copied();
        let at = from.map_or(0, |s| s.1);
        let most = if below(3) == 0 { 400 } else { 40 };
        let k = at + 1 + below(most) as usize;
        // Skipped where a page's number would reach the next sequence's. Nothing may stand after
        // the place of a cut.
        if k >= 1_000 || of.iter().any(|s| s.1 > at) {
            continue;
        }
        if let Some(from) = from {
            recurrent_states.retain(|s| *s != from);
            recurrent_states.push(from);
        }
        if recurrent_states.len() == 7 {
            recurrent_states.remove(0);
        }
        let step = x.leaves(t, from.map(|s| (s.2, s.1)), k);
        if let Some(from) = from {
            if k - at <= 256 {
                recurrent_states.retain(|s| *s != from);
                near += 1;
            } else {
                far += 1;
            }
        }
        recurrent_states.push((t, k, step));
        all.push(step);
        let mut want: Vec<u64> = recurrent_states.iter().map(|s| s.2).collect();
        want.sort_unstable();
        assert_eq!(stay(&x.s, &all), want, "text {t} at {k} from {from:?}");
    }
    assert!(far > 20 && near > 20, "{far} far, {near} near");
}

/// **With no unit left, the least recently used state is evicted**, one for each new one, and never
/// one from which a request just continued.
#[test]
fn a_new_state_takes_the_place_of_the_oldest() {
    // One unit belongs to nobody and one to the request slot, so three states may stay.
    let mut s = StateUnits::new(1, Some((5, 0, 0)));
    let prefix_cache = PrefixCacheCoordinator::new(
        Ways::default(),
        8,
        1,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let mut worth = StatesByUse::new(5, 1, 0, BOUNDS);
    assert!(s.allocate(0, false));
    let all = [10, 20, 30, 40, 50, 60];
    // Each state belongs to a sequence of its own.
    let one = |worth: &mut StatesByUse, s: &mut StateUnits, n: u64| {
        leaves(&prefix_cache, worth, s, &[(10 * n, 0)], &[n as u32])
    };
    (1..=3).for_each(|n| one(&mut worth, &mut s, n));
    assert_eq!(stay(&s, &all), [10, 20, 30]);
    worth.used(10);
    one(&mut worth, &mut s, 4);
    assert_eq!(stay(&s, &all), [10, 30, 40]);
    // A state that was evicted with its page has already made room.
    s.withdraw_offered_state(30);
    one(&mut worth, &mut s, 5);
    assert_eq!(stay(&s, &all), [10, 40, 50]);
    one(&mut worth, &mut s, 6);
    assert_eq!(stay(&s, &all), [40, 50, 60]);
}

/// **A state that is in the host cache too is evicted before an older one that is not.** If none of
/// these is left, the oldest is evicted.
#[test]
fn a_state_that_was_copied_goes_before_an_older_one() {
    let ways = Ways::default();
    let mut s = StateUnits::new(1, Some((5, 0, 0)));
    let prefix_cache = PrefixCacheCoordinator::new(
        ways.clone(),
        8,
        1,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let mut worth = StatesByUse::new(5, 1, 0, BOUNDS);
    assert!(s.allocate(0, false));
    let all = [10, 20, 30, 40, 50];
    let one = |worth: &mut StatesByUse, s: &mut StateUnits, n: u64| {
        leaves(&prefix_cache, worth, s, &[(10 * n, 0)], &[n as u32])
    };
    (1..=3).for_each(|n| one(&mut worth, &mut s, n));
    assert_eq!(
        (
            stay(&s, &all),
            device_only_state_count(
                &worth,
                &prefix_cache,
                &s,
                Ghost::assume_new(),
                Ghost::assume_new()
            )
        ),
        (vec![10, 20, 30], 3)
    );
    // The state of page 3 was offloaded, so it is not counted when it is evicted.
    ways.2.borrow_mut().push(3);
    assert_eq!(
        device_only_state_count(
            &worth,
            &prefix_cache,
            &s,
            Ghost::assume_new(),
            Ghost::assume_new()
        ),
        2
    );
    one(&mut worth, &mut s, 4);
    assert_eq!(
        (
            stay(&s, &all),
            device_only_state_count(
                &worth,
                &prefix_cache,
                &s,
                Ghost::assume_new(),
                Ghost::assume_new()
            )
        ),
        (vec![10, 20, 40], 3)
    );
    assert_eq!(worth.evicted_without_offload(), 0);
    one(&mut worth, &mut s, 5);
    assert_eq!(
        (stay(&s, &all), worth.evicted_without_offload()),
        (vec![20, 40, 50], 1)
    );
}

/// **Each state that stays can be evicted, whatever went with its page.** Of three states two leave
/// with their pages, new ones come, and with no unit left the oldest remaining one is evicted. The
/// list hides no state that stays.
#[test]
fn states_that_went_with_their_pages_hide_no_other() {
    let mut s = StateUnits::new(1, Some((5, 0, 0)));
    let prefix_cache = PrefixCacheCoordinator::new(
        Ways::default(),
        8,
        1,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let mut worth = StatesByUse::new(3, 1, 0, BOUNDS);
    assert!(s.allocate(0, false));
    let one = |worth: &mut StatesByUse, s: &mut StateUnits, n: u64| {
        leaves(&prefix_cache, worth, s, &[(10 * n, 0)], &[n as u32])
    };
    (1..=3).for_each(|n| one(&mut worth, &mut s, n));
    for n in 4..40 {
        // The two youngest leave with their pages, so the oldest one stays beside many that left.
        if n % 3 == 0 {
            [n - 1, n - 2]
                .iter()
                .for_each(|n| s.withdraw_offered_state(10 * n));
        }
        one(&mut worth, &mut s, n);
        let there: Vec<u64> = (1..=n)
            .map(|n| 10 * n)
            .filter(|step| s.is_state_offered(*step))
            .collect();
        assert!(
            there
                .iter()
                .all(|step| worth.list.iter().any(|at| at.step == *step)),
            "{there:?} at {n}"
        );
        assert!(worth.list.len() <= 3, "{} at {n}", worth.list.len());
    }
}

/// **The units of empty request slots hold states, and a request that gets a slot takes the oldest
/// state's unit**, but never one that a request is about to read. There are five units for three
/// request slots: one belongs to nobody, and one to the first request slot.
#[test]
fn a_new_request_takes_the_place_of_the_oldest_state() {
    let mut s = StateUnits::new(3, Some((5, 0, 0)));
    let prefix_cache = PrefixCacheCoordinator::new(
        Ways::default(),
        8,
        1,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let mut worth = StatesByUse::new(5, 3, 0, BOUNDS);
    assert!(s.allocate(0, false));
    for n in 1..=3 {
        leaves(
            &prefix_cache,
            &mut worth,
            &mut s,
            &[(10 * n, 0)],
            &[n as u32],
        );
    }
    // One unit stays free for the next request slot, though two slots are empty.
    assert_eq!((stay(&s, &[10, 20, 30]), s.free_units()), (vec![20, 30], 1));
    assert!(s.allocate(1, false));
    // The first request slot is about to read the state after step 30, and the unit of the one
    // after step 20 would be free at once.
    worth.used(20);
    evict_states_for_places(
        &mut worth,
        &prefix_cache,
        &mut s,
        (true, MayGive::Any),
        1,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!((stay(&s, &[10, 20, 30]), s.free_units()), (vec![30], 1));
    assert!(s.allocate(2, false));
    // No unit would be free at once any more: the state stays until the next plan invocation of its
    // reader is over.
    evict_states_for_places(
        &mut worth,
        &prefix_cache,
        &mut s,
        (true, MayGive::Any),
        1,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!((stay(&s, &[30]), s.free_units()), (vec![30], 0));
    s.launch(40, &[(0, 40)], &mut vec![]);
    s.finish(40);
    evict_states_for_places(
        &mut worth,
        &prefix_cache,
        &mut s,
        (true, MayGive::Any),
        1,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!((stay(&s, &[30]), s.free_units()), (vec![], 1));
}

/// A state whose page was not inserted into the tree is evicted, though its request slot continues
/// and nobody asked for its unit.
#[test]
fn a_state_that_nobody_finds_goes() {
    let mut s = StateUnits::new(1, Some((5, 0, 0)));
    let prefix_cache = PrefixCacheCoordinator::new(
        Ways::default(),
        8,
        1,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let (mut worth, mut words) = (StatesByUse::new(5, 1, 0, BOUNDS), vec![]);
    assert!(s.allocate(0, false));
    s.launch(10, &[(0, 10)], &mut words);
    s.finish(10);
    let unit = s.offer_slot_state(0, 10).expect("a place");
    worth.state_not_cached(StateName { step: 10, unit });
    needless_go(
        &mut worth,
        &prefix_cache,
        &mut s,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(stay(&s, &[10]), [0; 0]);
    // The request slot still reads it: its next plan invocation continues from there.
    s.launch(20, &[(0, 20)], &mut words);
    assert!(words[0].has_prior_state);
}

/// **A plan invocation that leaves several states takes the units of as many old ones**, the oldest
/// first, and no more than it lacks. Of seven units for one request slot, one belongs to nobody,
/// one to the request slot, and five hold states. The request slot is about to read the last one,
/// so that one stays.
#[test]
fn a_record_with_several_states_takes_as_many_places() {
    let filled = || {
        let mut s = StateUnits::new(1, Some((7, 0, 0)));
        let prefix_cache = PrefixCacheCoordinator::new(
            Ways::default(),
            8,
            1,
            false,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        let mut worth = StatesByUse::new(7, 1, 0, BOUNDS);
        assert!(s.allocate(0, false));
        // Token sequences diverge after each, so none is needless.
        for n in 1..=5 {
            leaves(
                &prefix_cache,
                &mut worth,
                &mut s,
                &[(10 * n + 1, 0)],
                &[n as u32],
            );
        }
        (s, prefix_cache, worth)
    };
    let all = [11, 21, 31, 41, 51];
    for want in 0..=6 {
        let (mut s, prefix_cache, mut worth) = filled();
        assert_eq!((stay(&s, &all).len(), s.state_places(false)), (5, 0));
        evict_states_for_places(
            &mut worth,
            &prefix_cache,
            &mut s,
            (false, MayGive::Any),
            want,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        let went = want.min(4);
        assert_eq!(
            (stay(&s, &all), s.state_places(false)),
            (all[went..].to_vec(), went),
            "{want}"
        );
        evict_states_for_places(
            &mut worth,
            &prefix_cache,
            &mut s,
            (false, MayGive::Any),
            went,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        assert_eq!(stay(&s, &all).len(), 5 - went, "asked again nothing goes");
    }
}

/// **While a request slot is empty, one more unit is held back for it.** So one more state is
/// evicted when units are asked for, and a plan invocation that needs two finds two.
#[test]
fn a_place_for_a_free_request_slot_is_no_place_for_a_state() {
    let mut s = StateUnits::new(2, Some((6, 0, 0)));
    let prefix_cache = PrefixCacheCoordinator::new(
        Ways::default(),
        8,
        1,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let mut worth = StatesByUse::new(6, 2, 0, BOUNDS);
    assert!(s.allocate(0, false));
    for n in 1..=3 {
        leaves(
            &prefix_cache,
            &mut worth,
            &mut s,
            &[(10 * n + 1, 0)],
            &[n as u32],
        );
    }
    let all = [11, 21, 31];
    assert_eq!(
        (stay(&s, &all).len(), s.free_units(), s.state_places(false)),
        (3, 1, 0)
    );
    evict_states_for_places(
        &mut worth,
        &prefix_cache,
        &mut s,
        (false, MayGive::Any),
        2,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(
        (stay(&s, &all), s.free_units(), s.state_places(false)),
        (vec![31], 3, 2)
    );
}
