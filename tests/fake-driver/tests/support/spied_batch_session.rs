//! **The spy over [`BatchExecutor`]**: wraps [`Running`]'s request slots inside
//! [`SpiedActiveRequests`] so [`Spied`] records every record sent through
//! [`BatchExecutor::submit_batch`] and [`BatchExecutor::wait_and_maybe_submit`], and every output
//! row reported by [`BatchExecutor::deliver_completed_tokens`].
use super::{Running, Spied, While};
use coral_server_worker::{
    PrefixReuse, CopiesInFlight, TransferCounts, PrefixLookup, HowMade, BatchExecutor,
    FollowingSubmission,
};
use coral_runtime_requests::{
    CallErrWire, InvocationIdWire, BatchRefusedWire, PageEndWire, ReqIdWire, RequestSlot,
    RowListsWire, BatchedRequestResultWire, StatesKept, StepIdWire, BatchIndex, StoreIdWire,
    AuxiliaryInputKind,
};
use std::collections::BTreeMap;

/// One record accepted by [`BatchExecutor::submit_batch`] or
/// [`BatchExecutor::wait_and_maybe_submit`], as [`Spied`] recorded it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmittedBatch {
    /// Record number returned by the session.
    pub invocation: InvocationIdWire,
    /// Plan index sent.
    pub plan: u32,
    /// Active rows (`take > 0`) in table-row order: `(request slot, req, pos_before, take)`.
    pub rows: Vec<(RequestSlot, ReqIdWire, u32, u32)>,
    /// Page-end steps reported by the session for this record.
    pub ends: Vec<PageEndWire>,
}

/// [`Running`]'s request slots, with what [`Spied`] keeps of each slot's request to record
/// [`SubmittedBatch`]s.
pub struct SpiedActiveRequests {
    inner: <Running as BatchExecutor>::ActiveRequests,
    who: Vec<Option<ReqIdWire>>,
    pos: Vec<u32>,
}

impl SpiedActiveRequests {
    fn ensure(&mut self, slot: usize) {
        if slot >= self.who.len() {
            let n = slot + 1;
            self.who.resize(n, None);
            self.pos.resize(n, 0);
        }
    }

    fn clear(&mut self, slot: usize) {
        if slot < self.who.len() {
            self.who[slot] = None;
            self.pos[slot] = 0;
        }
    }

    /// The request sitting in `request_slot`, if any.
    pub fn request(&self, request_slot: RequestSlot) -> Option<ReqIdWire> {
        self.who.get(request_slot.index()).copied().flatten()
    }
}

/// The pages of each request slot.
type Lists = BTreeMap<RequestSlot, Vec<u32>>;
/// The rows of a record: the request slot, its request, its steps before and how many it makes.
type Rows = Vec<(RequestSlot, u64, usize, usize)>;

/// What the follower of the pages is told once the tokens of the record before are given out, and
/// not earlier: a row of a record that went after the wait takes in one of those tokens.
#[derive(Default)]
pub(super) struct Owed {
    /// The pages that each request slot had as the record came back.
    back: Lists,
    /// The record that went after the wait: how many went before it, its rows, and the pages then.
    went: Option<(usize, Rows, Lists)>,
}

impl Spied {
    /// Tells the follower of the pages who has a request slot.
    fn set_active_requests(&mut self, s: &SpiedActiveRequests) {
        self.pages.set_active_requests(
            (0..)
                .map(RequestSlot)
                .zip(&s.who)
                .filter_map(|(request_slot, q)| Some((request_slot, (*q)?.number))),
        );
    }

    /// The pages of each request slot now.
    fn lists(&self) -> Lists {
        self.pages.lists(|request_slot| {
            BatchExecutor::request_pages(&self.session, StoreIdWire(0), request_slot).to_vec()
        })
    }

    /// Why a record of these rows is refused without the session being asked: a test planted it.
    fn plants(
        &mut self,
        s: &SpiedActiveRequests,
        order: &[RequestSlot],
        takes: &[u32],
    ) -> Option<BatchRefusedWire> {
        let refused = |why| BatchRefusedWire::Refused(why);
        if let Some(why) = self
            .refuses
            .take_if(|_| self.submitted_batches.len() >= self.refuses_after)
        {
            return Some(refused(why));
        }
        let (q, why) = self.refuses_each?;
        let runs = |(request_slot, take): (&RequestSlot, &u32)| {
            *take > 0 && s.request(*request_slot).is_some_and(|r| r.number == q)
        };
        order.iter().zip(takes).any(runs).then(|| refused(why))
    }

    /// What became of a record that the session was asked for: its plan, what each row makes, and
    /// who had them. Gives how many records went before it, with its rows.
    fn noted(
        &mut self,
        s: &mut SpiedActiveRequests,
        r: Result<InvocationIdWire, BatchRefusedWire>,
        (plan, takes, order): (u32, &[u32], &[RequestSlot]),
        ends: &[PageEndWire],
    ) -> Option<(usize, Rows)> {
        let told = match r {
            Err(BatchRefusedWire::Refused(why)) => Some(CallErrWire::Refused(why)),
            Err(BatchRefusedWire::Stopped(why)) => Some(CallErrWire::Stopped(why)),
            _ => None,
        };
        self.refused.borrow_mut().extend(told);
        let record = r.ok()?;
        let mut rows = Vec::new();
        for (&request_slot, &take) in order.iter().zip(takes).filter(|(_, take)| **take > 0) {
            let slot = request_slot.index();
            if let Some(q) = s.request(request_slot) {
                rows.push((request_slot, q, s.pos[slot], take));
            }
            if let Some(at) = s.pos.get_mut(slot) {
                *at += take;
            }
        }
        let before = self.submitted_batches.len();
        let went = rows
            .iter()
            .map(|(request_slot, q, pos, take)| {
                (*request_slot, q.number, *pos as usize, *take as usize)
            })
            .collect();
        self.submitted_batches.push(SubmittedBatch {
            invocation: record,
            plan,
            rows,
            ends: ends.to_vec(),
        });
        Some((before, went))
    }

    /// Whoever holds the records hears that one went.
    fn launched(&mut self) {
        if let Some(held) = &mut self.held {
            held(While::Launched, self.submitted_batches.len());
        }
    }
}

impl BatchExecutor for Spied {
    type ActiveRequests = SpiedActiveRequests;

    fn row_lists(&self) -> Result<Vec<Option<RowListsWire>>, &'static str> {
        self.session.row_lists()
    }

    fn new_active_requests(
        &self,
        depth: usize,
        rows: usize,
        request_slots: u16,
        page: u32,
    ) -> Option<SpiedActiveRequests> {
        let inner = self
            .session
            .new_active_requests(depth, rows, request_slots, page)?;
        let n = usize::from(request_slots);
        Some(SpiedActiveRequests {
            inner,
            who: vec![None; n],
            pos: vec![0; n],
        })
    }

    fn wait_and_maybe_submit(
        &mut self,
        s: &mut SpiedActiveRequests,
        next: Option<(u32, &[u32])>,
        joins: bool,
        ends: &mut Vec<PageEndWire>,
    ) -> Result<FollowingSubmission, CallErrWire> {
        if let Some(held) = &mut self.held {
            held(While::Waited, self.submitted_batches.len());
        }
        self.set_active_requests(s);
        self.pages_owed = Owed {
            back: self.lists(),
            went: None,
        };
        let order: Vec<RequestSlot> = Running::order(&s.inner);
        let planted = next.and_then(|(_, takes)| self.plants(s, &order, takes));
        let goes = next.filter(|_| planted.is_none());
        let went = BatchExecutor::wait_and_maybe_submit(
            &mut self.session,
            &mut s.inner,
            goes,
            joins,
            ends,
        )?;
        if let Some(why) = planted {
            return Ok(FollowingSubmission::Attempted(Err(why), HowMade::Never));
        }
        if let (FollowingSubmission::Attempted(r, _), Some((plan, takes))) = (&went, next) {
            if let Some((before, rows)) = self.noted(s, *r, (plan, takes, &order), ends) {
                self.pages_owed.went = Some((before, rows, self.lists()));
                self.launched();
            }
        }
        Ok(went)
    }

    fn deliver_completed_tokens(
        &mut self,
        s: &mut SpiedActiveRequests,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> Result<(), CallErrWire> {
        BatchExecutor::deliver_completed_tokens(&mut self.session, &mut s.inner, js)?;
        let Owed { back, went } = std::mem::take(&mut self.pages_owed);
        self.pages.back(js, &back);
        if let Some((before, rows, lists)) = went {
            self.pages.goes(before, &rows, |request_slot| {
                lists.get(&request_slot).cloned().unwrap_or_default()
            });
        }
        self.batch_results.push(js.clone());
        let live = Running::order(&s.inner);
        for j in js
            .iter()
            .filter(|j| j.ended.is_some() && !live.contains(&j.request_slot))
        {
            s.clear(j.request_slot.index());
        }
        Ok(())
    }

    fn submit_batch(
        &mut self,
        s: &mut SpiedActiveRequests,
        plan: u32,
        takes: &[u32],
        ends: &mut Vec<PageEndWire>,
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        let order: Vec<RequestSlot> = Running::order(&s.inner);
        if let Some(why) = self.plants(s, &order, takes) {
            return Err(why);
        }
        let r = BatchExecutor::submit_batch(&mut self.session, &mut s.inner, plan, takes, ends);
        if let Some((before, rows)) = self.noted(s, r, (plan, takes, &order), ends) {
            self.set_active_requests(s);
            let lists = self.lists();
            self.pages.goes(before, &rows, |request_slot| {
                lists.get(&request_slot).cloned().unwrap_or_default()
            });
            self.launched();
        }
        r
    }

    fn try_admit_request(
        &self,
        s: &mut SpiedActiveRequests,
        root: StepIdWire,
        room: u32,
    ) -> Option<RequestSlot> {
        let q = self.session.request_of(root)?;
        let request_slot =
            BatchExecutor::try_admit_request(&self.session, &mut s.inner, root, room)?;
        let slot = request_slot.index();
        s.ensure(slot);
        s.who[slot] = Some(q);
        s.pos[slot] = 0;
        Some(request_slot)
    }

    fn request_tokens(s: &SpiedActiveRequests, request_slot: RequestSlot) -> &[u32] {
        Running::request_tokens(&s.inner, request_slot)
    }

    fn remove_request(&mut self, s: &mut SpiedActiveRequests, request_slot: RequestSlot) -> bool {
        let had = BatchExecutor::remove_request(&mut self.session, &mut s.inner, request_slot);
        s.clear(request_slot.index());
        had
    }

    fn set_output_capacity(s: &mut SpiedActiveRequests, request_slot: RequestSlot, n: u32) {
        Running::set_output_capacity(&mut s.inner, request_slot, n);
    }

    /// No draft tokens here: the spy moves a row's position on by the steps that it runs, which is
    /// wrong for a row with draft tokens.
    fn set_proposed_tokens(_: &mut SpiedActiveRequests, _: RequestSlot, tokens: &[u32]) {
        assert!(
            tokens.is_empty(),
            "draft tokens over a spy that does not count them"
        );
    }

    fn kept_tokens(
        s: &SpiedActiveRequests,
        tokens: &mut Vec<(RequestSlot, u32)>,
        ends: &mut Vec<PageEndWire>,
    ) {
        Running::kept_tokens(&s.inner, tokens, ends);
    }

    fn set_aside(
        &mut self,
        s: &SpiedActiveRequests,
        request_slot: RequestSlot,
    ) -> Option<StepIdWire> {
        BatchExecutor::set_aside(&mut self.session, &s.inner, request_slot)
    }

    fn emitted_token_count(&self, root: StepIdWire) -> Option<u64> {
        BatchExecutor::emitted_token_count(&self.session, root)
    }

    fn swap_batched_requests(s: &mut SpiedActiveRequests, a: BatchIndex, b: BatchIndex) {
        Running::swap_batched_requests(&mut s.inner, a, b)
    }

    fn try_allocate_pages(
        &mut self,
        s: &mut SpiedActiveRequests,
        request_slot: RequestSlot,
        stores: &[StoreIdWire],
        pages: (u32, u32),
    ) -> Option<u32> {
        BatchExecutor::try_allocate_pages(
            &mut self.session,
            &mut s.inner,
            request_slot,
            stores,
            pages,
        )
    }

    /// How texts keep their states reaches the session as a served target says it, each number in
    /// its own place. The model here keeps none, so `each` is 0.
    fn enable_prefix_reuse(
        &mut self,
        s: &mut SpiedActiveRequests,
        how: StatesKept,
    ) -> Result<(), &'static str> {
        assert_eq!(
            how,
            StatesKept {
                tokens_between_states: 0,
                lookback: 256,
                max_pages_searched: 768,
                prompt_ends_offloaded: false
            },
            "how texts keep their states"
        );
        BatchExecutor::enable_prefix_reuse(&mut self.session, &mut s.inner, how)
    }

    fn lookup_prefix(&mut self, root: StepIdWire, now: u64) -> Option<PrefixLookup> {
        BatchExecutor::lookup_prefix(&mut self.session, root, now)
    }

    fn missing_window_pages(&mut self, root: StepIdWire, now: u64) -> Option<usize> {
        BatchExecutor::missing_window_pages(&mut self.session, root, now)
    }

    fn resume_from_prefix(
        &mut self,
        s: &mut SpiedActiveRequests,
        request_slot: RequestSlot,
    ) -> PrefixReuse {
        let said = BatchExecutor::resume_from_prefix(&mut self.session, &mut s.inner, request_slot);
        if let PrefixReuse::Hit(tokens) = said {
            s.pos[request_slot.index()] = tokens;
            self.found += u64::from(tokens);
            self.set_active_requests(s);
            self.pages.begins(
                request_slot,
                tokens as usize,
                BatchExecutor::request_pages(&self.session, StoreIdWire(0), request_slot),
            );
            if tokens > 0 && std::mem::take(&mut self.too_far) {
                return PrefixReuse::Hit(tokens + super::PAGE);
            }
        }
        said
    }

    fn keeps_mid_prompt_state(&self) -> bool {
        BatchExecutor::keeps_mid_prompt_state(&self.session)
    }

    fn set_leaves_recurrent_state(
        &mut self,
        s: &mut SpiedActiveRequests,
        request_slot: RequestSlot,
        may: bool,
    ) {
        BatchExecutor::set_leaves_recurrent_state(
            &mut self.session,
            &mut s.inner,
            request_slot,
            may,
        );
    }

    fn ways_unplaced(&self) -> u64 {
        BatchExecutor::ways_unplaced(&self.session)
    }

    fn states_evicted_without_offload(&self) -> u64 {
        BatchExecutor::states_evicted_without_offload(&self.session)
    }

    fn recurrent_state_places_for(
        &mut self,
        s: &mut SpiedActiveRequests,
        n: u32,
        way: u32,
        drafts: u32,
    ) -> u32 {
        BatchExecutor::recurrent_state_places_for(&mut self.session, &mut s.inner, n, way, drafts)
    }

    fn begin_restore(
        &mut self,
        s: &mut SpiedActiveRequests,
        request_slot: RequestSlot,
    ) -> PrefixReuse {
        let said = BatchExecutor::begin_restore(&mut self.session, &mut s.inner, request_slot);
        if let PrefixReuse::Restoring(tokens) = said {
            s.pos[request_slot.index()] = tokens;
        }
        said
    }

    fn make_room_for_restore(
        &mut self,
        s: &mut SpiedActiveRequests,
        root: StepIdWire,
        want: usize,
    ) -> (usize, usize) {
        BatchExecutor::make_room_for_restore(&mut self.session, &mut s.inner, root, want)
    }

    fn values_for(
        &mut self,
        plan: u32,
        kind: AuxiliaryInputKind,
        units: u32,
        next: &[(ReqIdWire, u32, u32)],
    ) -> Result<Option<InvocationIdWire>, CallErrWire> {
        BatchExecutor::values_for(&mut self.session, plan, kind, units, next)
    }

    fn aux_inputs_ready(&self, q: ReqIdWire, from: u32, to: u32, kind: AuxiliaryInputKind) -> bool {
        BatchExecutor::aux_inputs_ready(&self.session, q, from, to, kind)
    }

    fn piece_end(
        &self,
        q: ReqIdWire,
        from: u32,
        to: u32,
        kind: AuxiliaryInputKind,
        units: u32,
    ) -> u32 {
        BatchExecutor::piece_end(&self.session, q, from, to, kind, units)
    }

    fn submit_offload(
        &mut self,
        s: &mut SpiedActiveRequests,
        most: u32,
        enough: u32,
    ) -> TransferCounts {
        BatchExecutor::submit_offload(&mut self.session, &mut s.inner, most, enough)
    }

    fn submit_restore(&mut self, s: &mut SpiedActiveRequests) -> TransferCounts {
        BatchExecutor::submit_restore(&mut self.session, &mut s.inner)
    }

    fn texts_lost(&self, s: &Self::ActiveRequests) -> u64 {
        BatchExecutor::texts_lost(&self.session, &s.inner)
    }

    fn max_copies(&self) -> u32 {
        BatchExecutor::max_copies(&self.session)
    }

    fn poll_transfers(
        &mut self,
        s: &mut SpiedActiveRequests,
        came: &mut Vec<(RequestSlot, bool)>,
    ) -> CopiesInFlight {
        BatchExecutor::poll_transfers(&mut self.session, &mut s.inner, came)
    }

    fn keep_recurrent_state(
        &mut self,
        s: &mut SpiedActiveRequests,
        request_slot: RequestSlot,
    ) -> bool {
        BatchExecutor::keep_recurrent_state(&mut self.session, &mut s.inner, request_slot)
    }

    fn cache_full_pages(&mut self, s: &mut SpiedActiveRequests, now: u64) -> usize {
        let before = (self.heap)();
        let n = BatchExecutor::cache_full_pages(&mut self.session, &mut s.inner, now);
        if n > 0 {
            self.kept.push((n, (self.heap)() - before));
        }
        n
    }

    fn invalidate_cached_prefix(&mut self, s: &mut SpiedActiveRequests, request_slot: RequestSlot) {
        BatchExecutor::invalidate_cached_prefix(&mut self.session, &mut s.inner, request_slot);
    }

    fn evict_for_room(
        &mut self,
        s: &mut SpiedActiveRequests,
        want: usize,
        near: usize,
    ) -> (usize, (Option<usize>, Option<usize>)) {
        BatchExecutor::evict_for_room(&mut self.session, &mut s.inner, want, near)
    }

    fn common_prefix_len(&self, a: StepIdWire, b: StepIdWire) -> u32 {
        BatchExecutor::common_prefix_len(&self.session, a, b)
    }

    fn request_pages(&self, store: StoreIdWire, request_slot: RequestSlot) -> &[u32] {
        BatchExecutor::request_pages(&self.session, store, request_slot)
    }

    fn free_page_count(&self, store: StoreIdWire) -> Option<usize> {
        BatchExecutor::free_page_count(&self.session, store)
    }

    fn order(s: &SpiedActiveRequests) -> Vec<RequestSlot> {
        Running::order(&s.inner)
    }
}
