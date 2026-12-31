//! Compare the pool with a reference model across randomized request lifetimes.
//! Track the last step in each unit and check for conflicts with unfinished launches.
//! Coverage counters ensure that the run exercises both success and refusal paths.
use super::RecurrentStatePool;

/// Maximum number of speculative steps per request in the randomized test.
const MAX_PROPOSALS: usize = 8;

/// Numbers from a seed.
struct Seeded(u64);

impl Seeded {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }
}

/// The last accepted step of an active request. A new request has none.
#[derive(Clone, Copy)]
struct RequestState {
    last: Option<u64>,
}

/// Events exercised by a randomized run.
#[derive(Default, Debug)]
struct Coverage {
    launched: usize,
    held: usize,
    refused: usize,
    resumed: usize,
    let_go: usize,
    waited: usize,
    /// Speculative batches, partial acceptances, and requests ended before a verdict.
    proposed: usize,
    cut: usize,
    unjudged: usize,
    /// Attempts to cache an intermediate state after partial acceptance.
    partial_offers_rejected: usize,
}

struct Model {
    units: RecurrentStatePool,
    requests: Vec<Option<RequestState>>,
    /// The step whose state each unit holds, when all launched records have run.
    holds: Vec<Option<u64>>,
    /// The uses of units by records: the record, the unit, the request slot, and whether it writes.
    uses: Vec<(u64, usize, usize, bool)>,
    kept: Vec<u64>,
    /// Proposed steps and their storage units, indexed by request slot.
    pending_steps: Vec<Vec<(u64, usize)>>,
    /// The request slot's next record reads a unit that is not its own.
    reads_shared_state: Vec<bool>,
    /// The request accepted only part of the last proposal.
    partially_accepted: Vec<bool>,
    record: u64,
    ended: u64,
    step: u64,
    seen: Coverage,
}

impl Model {
    fn new(units: usize, request_slots: usize) -> Self {
        Model {
            units: RecurrentStatePool::new(units, request_slots, MAX_PROPOSALS, 0),
            requests: vec![None; request_slots],
            holds: vec![None; units],
            uses: vec![],
            kept: vec![],
            pending_steps: vec![vec![]; request_slots],
            reads_shared_state: vec![false; request_slots],
            partially_accepted: vec![false; request_slots],
            record: 0,
            ended: 0,
            step: 0,
            seen: Coverage::default(),
        }
    }

    /// Submit (request slot, proposed step count) pairs together. Zero means one
    /// ordinary step that needs no acceptance decision.
    fn launch(&mut self, batch: &[(usize, usize)]) {
        self.record += 1;
        let mut words = vec![];
        for &(s, n) in batch {
            let request = self.requests[s].expect("the request slot has a unit");
            let steps: Vec<u64> = (1..=n.max(1) as u64).map(|j| self.step + j).collect();
            self.step += steps.len() as u64;
            let (read, has, writes) = if n == 0 {
                let w = self.units.launch(s, steps[0], self.record);
                self.requests[s] = Some(RequestState {
                    last: Some(steps[0]),
                });
                (self.reads_shared_state[s], self.partially_accepted[s]) = (false, false);
                (w.read_unit, w.has_prior_state, vec![w.write_unit])
            } else {
                let w = self.units.launch_proposed_steps(s, &steps, self.record);
                let writes = self.units.unjudged_units_of(s).to_vec();
                assert_eq!(writes.len(), n);
                self.pending_steps[s] = steps.iter().copied().zip(writes.iter().copied()).collect();
                self.seen.proposed += 1;
                (w.unit, w.has_prior_state, writes)
            };
            assert_eq!(has, request.last.is_some());
            if has {
                assert_eq!(
                    self.holds[read], request.last,
                    "request slot {s} reads another state than its own"
                );
            }
            self.seen.launched += 1;
            // A speculative launch can load the input unit even on the first step.
            words.push((s, (has || n > 0).then_some(read), writes, steps));
        }
        for (i, (s, read, writes, _)) in words.iter().enumerate() {
            for (j, w) in writes.iter().enumerate() {
                assert!(*w > 0);
                let other = |u: &&(u64, usize, usize, bool)| {
                    u.0 > self.ended && u.1 == *w && (u.2 != *s || read != &Some(*w))
                };
                assert_eq!(
                    self.uses.iter().find(other),
                    None,
                    "request slot {s} writes what a record on its way uses"
                );
                assert!(
                    !writes[..j].contains(w),
                    "two steps of request slot {s} in one unit"
                );
                assert!(
                    words
                        .iter()
                        .enumerate()
                        .all(|(k, x)| k == i || x.1 != Some(*w) && !x.2.contains(w)),
                    "request slot {s}"
                );
            }
        }
        for (s, read, writes, steps) in words {
            self.uses.extend(read.map(|r| (self.record, r, s, false)));
            for (w, step) in writes.into_iter().zip(steps) {
                self.holds[w] = Some(step);
                self.uses.push((self.record, w, s, true));
            }
        }
    }

    /// Accept the first `m` proposed steps.
    fn judged(&mut self, s: usize, m: usize) {
        self.units.judged(s, m);
        self.partially_accepted[s] = m < self.pending_steps[s].len();
        self.seen.cut += usize::from(self.partially_accepted[s]);
        self.requests[s] = Some(RequestState {
            last: Some(self.pending_steps[s][m - 1].0),
        });
        (self.pending_steps[s], self.reads_shared_state[s]) = (vec![], false);
    }

    /// Every unit but unit 0 is in one place.
    fn check_unit_counts(&self) {
        let u = &self.units;
        let request_slots: usize = u.own.iter().filter(|x| **x > 0).count()
            + u.unjudged_units.iter().map(<[usize]>::len).sum::<usize>();
        assert_eq!(
            u.free.len() + u.going.len() + u.kept.len() + request_slots,
            self.holds.len() - 1
        );
        assert!(u.going.iter().all(|g| g.1 > self.ended));
    }

    fn hold(&mut self, s: usize) {
        let Some(RequestState { last: Some(step) }) = self.requests[s] else {
            return;
        };
        if self.reads_shared_state[s] || !self.pending_steps[s].is_empty() {
            return;
        }
        if self.partially_accepted[s] {
            assert!(
                self.units.offer_last_state(s, step).is_none(),
                "the pool cached a partially accepted proposal"
            );
            self.seen.partial_offers_rejected += 1;
        } else if self.units.offer_last_state(s, step).is_some() {
            self.reads_shared_state[s] = true;
            self.units.claim_state_for_cache(step);
            self.kept.push(step);
            self.seen.held += 1;
        } else {
            self.seen.refused += 1;
        }
    }
}

/// `turns` random moves with `units` units and `request_slots` request slots, two records on their
/// way at the most.
fn walk(units: usize, request_slots: usize, seed: u64, turns: usize) -> Coverage {
    let (mut m, mut r) = (Model::new(units, request_slots), Seeded(seed));
    for _ in 0..turns {
        let s = r.below(request_slots);
        match r.below(12) {
            0..=1 if m.requests[s].is_none() => {
                if m.units.try_allocate(s) {
                    m.requests[s] = Some(RequestState { last: None });
                    if !m.kept.is_empty() && r.below(3) > 0 {
                        let step = m.kept[r.below(m.kept.len())];
                        assert!(
                            m.units.resume_from_state(s, step),
                            "step {step} was said to stay"
                        );
                        (m.requests[s], m.reads_shared_state[s]) =
                            (Some(RequestState { last: Some(step) }), true);
                        m.seen.resumed += 1;
                    }
                }
            }
            2..=5 => {
                let mut room = m.units.free_units();
                let mut some = vec![];
                for s in (0..request_slots)
                    .filter(|s| m.requests[*s].is_some() && m.pending_steps[*s].is_empty())
                {
                    let n = r.below(MAX_PROPOSALS + 1).min(room);
                    if r.below(4) > 0 {
                        some.push((s, n));
                        room -= n;
                    }
                }
                if !some.is_empty() && m.record < m.ended + 2 {
                    m.launch(&some);
                }
            }
            6 => m.hold(s),
            7 | 10 if !m.pending_steps[s].is_empty() => {
                let n = m.pending_steps[s].len();
                m.judged(s, 1 + r.below(n));
            }
            7 => m.hold(s),
            8 if !m.kept.is_empty() => {
                let i = r.below(m.kept.len());
                let before = m.units.kept.len();
                m.units.withdraw_state(m.kept.remove(i));
                m.seen.let_go += 1;
                m.seen.waited += usize::from(m.units.kept.len() == before);
            }
            9 if m.requests[s].is_some() => {
                m.seen.unjudged += usize::from(!m.pending_steps[s].is_empty());
                m.units.end(s);
                (m.requests[s], m.reads_shared_state[s], m.pending_steps[s]) =
                    (None, false, vec![]);
            }
            _ if m.ended < m.record => {
                m.ended += 1;
                m.units.finish_invocations_in_units(m.ended);
            }
            _ => {}
        }
        m.check_unit_counts();
    }
    // Everybody goes, every record ends, and no unit is lost.
    for s in 0..request_slots {
        if m.requests[s].take().is_some() {
            m.units.end(s);
        }
    }
    for step in m.kept.drain(..) {
        m.units.withdraw_state(step);
    }
    m.units.finish_invocations_in_units(m.record);
    assert_eq!(
        (m.units.free.len(), m.units.going.len(), m.units.kept.len()),
        (units - 1, 0, 0)
    );
    m.seen
}

/// Requests must read their own state, avoid conflicting writes and return all units.
#[test]
fn randomized_requests_read_their_own_state_and_release_all_units() {
    for (units, request_slots) in [(5, 2), (6, 2), (8, 3), (11, 4), (24, 5)] {
        let mut all = Coverage::default();
        for seed in 1..=60 {
            let x = walk(units, request_slots, seed, 600);
            all.launched += x.launched;
            all.held += x.held;
            all.refused += x.refused;
            all.resumed += x.resumed;
            all.let_go += x.let_go;
            all.waited += x.waited;
            all.proposed += x.proposed;
            all.cut += x.cut;
            all.unjudged += x.unjudged;
            all.partial_offers_rejected += x.partial_offers_rejected;
        }
        let few = [
            all.launched,
            all.held,
            all.resumed,
            all.let_go,
            all.waited,
            all.proposed,
            all.cut,
            all.unjudged,
            all.partial_offers_rejected,
        ]
        .into_iter()
        .min();
        assert!(
            few > Some(40),
            "{units} units, {request_slots} request slots: {all:?}"
        );
        assert!(
            units > 11 || all.refused > 0,
            "{units} units, {request_slots} request slots: {all:?}"
        );
    }
}

/// Withdrawing a shared state must wait for both readers to finish before reuse.
#[test]
fn a_state_that_two_read_goes_when_both_have_read_it() {
    let mut m = Model::new(5, 3);
    assert!(m.units.try_allocate(0));
    m.requests[0] = Some(RequestState { last: None });
    m.launch(&[(0, 0)]);
    m.hold(0);
    let step = m.step;
    for s in [1, 2] {
        assert!(m.units.try_allocate(s) && m.units.resume_from_state(s, step));
        m.requests[s] = Some(RequestState { last: Some(step) });
    }
    m.units.withdraw_state(step);
    assert_eq!(m.units.kept.len(), 1, "nobody has read it yet");
    assert!(
        !m.units.resume_from_state(0, step),
        "nobody else is told of it"
    );
    m.launch(&[(0, 0), (1, 0)]);
    assert_eq!(m.units.kept.len(), 1, "one has still to read it");
    m.launch(&[(2, 0)]);
    assert_eq!((m.units.kept.len(), m.units.going.len()), (0, 1));
    m.units.finish_invocations_in_units(2);
    assert_eq!((m.units.free.len(), m.units.going.len()), (0, 1));
    m.units.finish_invocations_in_units(3);
    assert_eq!((m.units.free.len(), m.units.going.len()), (1, 0));
}

/// **A state whose page never came into the cache goes with its request slot**, and one that a page
/// leads to stays.
#[test]
fn a_state_that_nobody_claimed_goes_with_its_request() {
    for claimed in [false, true] {
        let mut u = RecurrentStatePool::new(6, 2, 0, 0);
        assert!(u.try_allocate(0));
        let _words = u.launch(0, 7, 1);
        assert!(u.offer_last_state(0, 7).is_some());
        // The request slot that left it holds it alone: nobody begins there yet, though it is
        // offered.
        assert!(u.is_offered(7) && u.try_allocate(1) && !u.resume_from_state(1, 7));
        u.end(1);
        if claimed {
            u.claim_state_for_cache(7);
        }
        let _words = u.launch(0, 8, 2);
        u.end(0);
        u.finish_invocations_in_units(2);
        assert_eq!(u.free.len(), if claimed { 4 } else { 5 });
        assert!(u.try_allocate(1));
        assert_eq!(u.resume_from_state(1, 7), claimed);
    }
}

/// A request slot that ends before its first record gives back its claim on the state that it was
/// to begin after.
#[test]
fn a_request_slot_that_ends_unread_holds_no_state() {
    let mut m = Model::new(4, 2);
    assert!(m.units.try_allocate(0));
    m.requests[0] = Some(RequestState { last: None });
    m.launch(&[(0, 0)]);
    m.hold(0);
    m.launch(&[(0, 0)]);
    assert!(m.units.try_allocate(1) && m.units.resume_from_state(1, 1));
    m.units.withdraw_state(1);
    assert_eq!(m.units.kept.len(), 1);
    m.units.end(1);
    assert!(m.units.kept.is_empty());
}

/// A partial acceptance keeps the selected state. Other speculative units must wait
/// for the launch to finish, and the original cached state remains available.
#[test]
fn the_verdict_takes_one_unit_and_gives_back_the_rest() {
    let mut u = RecurrentStatePool::new(9, 2, 3, 0);
    assert!(u.try_allocate(0));
    let _words = u.launch(0, 5, 1);
    assert!(u.offer_last_state(0, 5).is_some());
    u.claim_state_for_cache(5);
    let w = u.launch_proposed_steps(0, &[6, 7, 8], 2);
    let steps = u.unjudged_units_of(0).to_vec();
    assert_eq!(
        (w.has_prior_state, steps.len(), u.free_units()),
        (true, 3, 3)
    );
    u.judged(0, 2);
    assert!(
        u.offer_last_state(0, 7).is_none(),
        "cached a partially accepted proposal"
    );
    let next = u.launch(0, 9, 3);
    assert_eq!(
        (next.read_unit, next.has_prior_state, next.write_unit),
        (steps[1], true, steps[1])
    );
    // No launch used the new private unit, so only the two spare units wait for record 2.
    assert_eq!((u.free.len(), u.going.len(), u.kept.len()), (4, 2, 1));
    u.finish_invocations_in_units(2);
    assert_eq!((u.free.len(), u.going.len()), (6, 0));
    assert!(u.try_allocate(1) && u.resume_from_state(1, 5));
}

/// The first speculative launch may read the request's unit even without a prior state.
/// Keep it reserved until completion, even if the request ends or a verdict arrives.
#[test]
fn a_first_row_with_steps_that_wait_keeps_the_unit_that_it_names() {
    for leaves in [false, true] {
        let mut u = RecurrentStatePool::new(5, 2, 2, 0);
        assert!(u.try_allocate(0));
        let w = u.launch_proposed_steps(0, &[1, 2], 1);
        assert_eq!((w.has_prior_state, u.free.len()), (false, 1));
        if leaves {
            u.end(0);
        } else {
            u.judged(0, 1);
        }
        assert!(
            u.going.contains(&(w.unit, 1)) && !u.free.contains(&w.unit),
            "a unit that record 1 was told is free"
        );
        u.finish_invocations_in_units(1);
        assert_eq!(
            (u.free.len(), u.going.len()),
            (if leaves { 4 } else { 3 }, 0)
        );
    }
}

/// **States that stay never keep a request out**: chat after chat leaves one, and the units of
/// empty request slots hold some of them. Each new request gets a unit, if need be after the oldest
/// resting state is gone, also when every request slot is taken again. More states stay while
/// request slots are empty than when all are taken.
#[test]
fn many_kept_states_leave_a_unit_for_the_next_request() {
    let (request_slots, mut step, mut record, mut kept, mut most, mut went) =
        (4, 0, 0, vec![], 0, 0);
    let mut u = RecurrentStatePool::new(10, request_slots, 0, 0);
    for round in 0..12 {
        for s in 0..request_slots {
            // One goes at the most, and only where no unit is left.
            if u.available_units_now(true) == 0 {
                assert!(!u.try_allocate(s), "a unit that is not there");
                let oldest = kept
                    .iter()
                    .position(|step| u.unit_of(*step).is_some_and(|at| u.rests_at(*step, at)))
                    .expect("one rests");
                u.withdraw_state(kept.remove(oldest));
                went += 1;
            }
            assert!(u.try_allocate(s), "round {round}: {kept:?} stay");
        }
        record += 1;
        for s in 0..request_slots {
            step += 1;
            let _words = u.launch(s, step, record);
        }
        u.finish_invocations_in_units(record);
        for s in 0..request_slots {
            let earlier = step + 1 + s as u64 - request_slots as u64;
            if u.offer_last_state(s, earlier).is_some() {
                u.claim_state_for_cache(earlier);
                kept.push(earlier);
            }
            u.end(s);
        }
        most = most.max(kept.len());
    }
    // Nine units: with one request slot taken eight may hold states, and one is left for the next
    // request slot; with all four taken five may.
    assert!(
        most > 5 && kept.len() <= 8 && went >= 20,
        "{most} at the most, {} in the end, {went} went",
        kept.len()
    );
}

/// When a second cache offer would exhaust the pool, reject it and let both requests run.
#[test]
fn states_that_stay_leave_the_units_of_a_record() {
    let mut u = RecurrentStatePool::new(8, 2, 2, 4);
    assert!(u.try_allocate(0) && u.try_allocate(1));
    let _words = [u.launch(0, 10, 1), u.launch(1, 20, 1)];
    u.finish_invocations_in_units(1);
    let stays = [
        u.offer_last_state(0, 10).is_some(),
        u.offer_last_state(1, 20).is_some(),
    ];
    assert_eq!((stays, u.free_units()), ([true, false], 4));
    let _rows = [
        u.launch_proposed_steps(0, &[11, 12], 2),
        u.launch_proposed_steps(1, &[21, 22], 2),
    ];
    assert_eq!(u.free_units(), 0);
}

/// An intermediate checkpoint uses a spare unit. It outlives the request only if
/// a cached page claims it. The request continues from its own final state.
#[test]
fn a_state_on_the_way_stays_beside_the_rows_last_one() {
    let mut u = RecurrentStatePool::new(5, 2, 0, 0);
    assert!(u.try_allocate(0) && u.try_allocate(1));
    let (own, next) = (u.read_next_unit_words(0).write_unit, u.next_unit(0));
    let w = u.launch(0, 99, 1);
    assert_eq!(
        (w.has_prior_state, w.write_unit, u.next_unit(0)),
        (false, own, next)
    );
    assert_eq!(u.leave(0, 63, 1), next);
    assert!(u.is_offered(63) && !u.is_offered(99));
    let w = u.read_next_unit_words(0);
    assert_eq!(
        (w.read_unit, w.has_prior_state, w.write_unit),
        (own, true, own),
        "the request must continue from its final state"
    );
    // Another request slot begins after it once its page is in the cache, and reads it while the
    // first one goes on.
    assert!(!u.resume_from_state(1, 63));
    u.claim_state_for_cache(63);
    assert!(u.resume_from_state(1, 63));
    assert_eq!(u.read_next_unit_words(1).read_unit, next);
    // One that nobody claims goes with its request slot, and the claimed one stays.
    u.launch(0, 163, 2);
    u.leave(0, 127, 2);
    u.end(0);
    assert!(u.is_offered(63) && !u.is_offered(127));
}

/// **One state goes by its unit, and another of the same step stays**: two request slots kept the
/// same step, as when copies brought it back to both. A unit's number that is wrong or old says no
/// and moves nothing.
#[test]
fn a_state_goes_by_its_unit_alone() {
    let mut u = RecurrentStatePool::new(8, 2, 0, 0);
    assert!(u.try_allocate(0) && u.try_allocate(1));
    let _words = [u.launch(0, 7, 1), u.launch(1, 7, 1)];
    u.finish_invocations_in_units(1);
    let (a, b) = (
        u.offer_last_state(0, 7).expect("a place"),
        u.offer_last_state(1, 7).expect("another"),
    );
    assert!(
        a != b && !u.rests_at(7, a),
        "its request slot has still to read it"
    );
    let _words = [u.launch(0, 8, 2), u.launch(1, 9, 2)];
    assert!(!u.rests_at(7, a), "a record on its way reads it");
    u.finish_invocations_in_units(2);
    assert!(u.rests_at(7, a) && u.rests_at(7, b));
    for (step, unit) in [(8, a), (7, 0), (7, 99), (9, b)] {
        assert!(
            !u.rests_at(step, unit) && !u.withdraw_state_in_unit(step, unit),
            "step {step}, unit {unit}"
        );
    }
    let free = u.free_units();
    assert!(u.withdraw_state_in_unit(7, a) && !u.rests_at(7, a) && !u.withdraw_state_in_unit(7, a));
    assert_eq!(
        (u.free_units(), u.is_offered(7), u.rests_at(7, b)),
        (free + 1, true, true)
    );
    assert!(u.withdraw_state_in_unit(7, b) && !u.is_offered(7));
}
