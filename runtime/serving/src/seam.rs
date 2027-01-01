//! **A running session behind the seam** (coral-runtime-executor), for a root or a test that makes
//! it concrete: each call is the session's own of the same name, whose contract says what it does.
use crate::intake::{Intake, PendingAnswer};
#[cfg(verus_keep_ghost)]
use crate::convert::end_of;
use crate::convert::end_out;
use crate::names::step_out;
use crate::running::RunningSession;
use crate::stream::RequestStream;
use coral_runtime_execution::session::control::{PageReusePolicy};
use coral_runtime_session::execution_state::marks::PrefixMade;
use coral_runtime_session::execution_state::checked_execution::{
    go::PageEnd,
    marks::ExecutionPrefixReuse,
    active_requests::{follows, ServedActiveRequests},
    BatchedRequestResult,
};
use coral_runtime_executor::{
    PendingAdmission, RequestQueue, PrefixReuse, Executor, CopiesInFlight, TransferCounts,
    PrefixLookup, ItemStream, BatchExecutor, FollowingSubmission,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_executor::{Controller, Engine, Runtime};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::active_requests::wait_and_submit::gives::ends_one;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
use coral_runtime_requests::{
    BatchIndex, StoreIdWire, AuxiliaryInputKind, AdmittedWire, CallErrWire, InvocationIdWire,
    EndWire, FaultWire, ModelInfo, BatchRefusedWire, PageEndWire, PassWire,
    BatchedRequestResultWire, ReqIdWire, RequestSlot, RequestWire, RowListsWire, ServerEndReason,
    StatesKept, StepIdWire, StepSchemaWire, StreamItemWire, SubmitErrorWire, WaitingClient,
};
use vstd::prelude::*;

verus! {

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
> Executor for RunningSession<L, R, F, T, K, P> {
    type Client = Intake;

    type Closed = Closed;

    /// Its state is there.
    closed spec fn whole(&self) -> bool {
        Self::whole(self)
    }

    /// `c` is the close of its devices, each once and in order.
    closed spec fn closed_by(&self, c: Closed) -> bool {
        self.ended_by(c)
    }

    fn intake(&self) -> (r: Option<Intake>) {
        proof {
            reveal(RunningSession::intake_says);
        }
        Self::intake(self)
    }

    fn model_info(&self) -> Option<ModelInfo> {
        Self::model_info(self)
    }

    fn give_up(&mut self) {
        proof {
            reveal(RunningSession::give_up_says);
        }
        Self::give_up(self)
    }

    fn shutdown(&mut self, why: ServerEndReason) -> (r: Vec<WaitingClient>) {
        proof {
            reveal(RunningSession::shutdown_says);
        }
        Self::shutdown(self, why)
    }

    fn close(self) -> (r: Result<Closed, FaultWire>) {
        proof {
            reveal(RunningSession::close_says);
        }
        Self::close(self)
    }

    fn admit_waiting(&mut self) -> AdmittedWire {
        Self::admit_waiting(self)
    }

    fn request_of(&self, step: StepIdWire) -> Option<ReqIdWire> {
        Self::request_of(self, step)
    }

    fn is_live(&self, q: ReqIdWire) -> bool {
        Self::is_live(self, q)
    }

    fn end_request(&mut self, q: ReqIdWire, why: ServerEndReason) -> Option<WaitingClient> {
        Self::end_request(self, q, why)
    }

    fn deliver_tokens(&mut self, wake: &mut Vec<WaitingClient>) -> bool {
        proof {
            reveal(RunningSession::deliver_tokens_says);
        }
        Self::deliver_tokens(self, wake)
    }

    fn broken(&self) -> (r: Option<FaultWire>) {
        proof {
            reveal(RunningSession::broken_says);
        }
        Self::broken(self)
    }

    fn shape(&self) -> Option<StepSchemaWire> {
        Self::shape(self)
    }

    fn propose(&mut self, pass: &PassWire) -> Result<InvocationIdWire, CallErrWire> {
        Self::propose(self, pass)
    }

    fn proposals(&self, invocation: InvocationIdWire) -> Option<Vec<u8>> {
        Self::proposals(self, invocation)
    }

    fn wait_for(&mut self, invocation: InvocationIdWire) -> Result<(), CallErrWire> {
        Self::wait_for(self, invocation)
    }

    fn try_wait_for(&mut self, invocation: InvocationIdWire) -> Result<bool, CallErrWire> {
        Self::try_wait_for(self, invocation)
    }

    fn fitting(&self, tokens: &[u32]) -> usize {
        Self::fitting(self, tokens)
    }

    fn can_reserve(&self, q: ReqIdWire) -> bool {
        Self::can_reserve(self, q)
    }

    fn lists_busy(&self) -> u64 {
        Self::lists_busy(self)
    }

    fn facts_asked(&self) -> Vec<(usize, usize)> {
        Self::facts_asked(self)
    }

    fn input_token_count(&self, root: StepIdWire) -> Option<u64> {
        Self::input_token_count(self, root)
    }

    fn max_places(&self, root: StepIdWire) -> Option<u64> {
        Self::max_places(self, root)
    }

    fn drop_step(&mut self, step: StepIdWire) -> Result<(), CallErrWire> {
        Self::drop_step(self, step)
    }
}

/// The same session by its request slots.
impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
> BatchExecutor for RunningSession<L, R, F, T, K, P> {
    type ActiveRequests = ServedActiveRequests<WaitingClient>;

    fn new_active_requests(&self, depth: usize, rows: usize, request_slots: u16, cells: u32) -> (s:
        Option<ServedActiveRequests<WaitingClient>>)
        ensures
    // On each edge a step follows whom the links of the session's step rule say.

            s matches Some(s) ==> s.there() && s.edges_by(
                R::links(self.execution_state().startup().step_rule().words()),
            ),
    {
        proof {
            reveal(ServedActiveRequests::edges_by);
        }
        let g = Self::shape(self)?;
        let links = self.step_links()?;
        // What is no token the delivery says, so every number passes here. A text is as long as the
        // most places of a request.
        let most = usize::try_from(self.model_info()?.max_request_tokens).ok()?;
        ServedActiveRequests::new(
            depth,
            rows,
            request_slots,
            follows(g.edges.as_slice(), links),
            links,
            cells,
            (u32::MAX, most),
        )
    }

    fn row_lists(&self) -> Result<Vec<Option<RowListsWire>>, &'static str> {
        Self::row_lists(self)
    }

    fn wait_and_maybe_submit(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        next: Option<(u32, &[u32])>,
        joins: bool,
        ends: &mut Vec<PageEndWire>,
    ) -> (r: Result<FollowingSubmission, CallErrWire>)
        ensures
            final(self).wait_and_maybe_submit_says(old(self), *old(s), *final(s), next, r),
    {
        ends.clear();
        let r = Self::wait_and_maybe_submit_batched_requests(self, s, next, joins);
        if let Ok(FollowingSubmission::Attempted(Ok(_), _)) = &r {
            if let Some(all) = s.look() {
                ends_out(all.page_ends(), ends);
            };
        }
        r
    }

    fn deliver_completed_tokens(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> (r: Result<(), CallErrWire>)
        ensures
            final(self).deliver_completed_tokens_says(old(self), *old(s), *final(s), final(js)@, r),
    {
        Self::deliver_completed_tokens(self, s, js)
    }

    fn submit_batch(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        plan: u32,
        takes: &[u32],
        ends: &mut Vec<PageEndWire>,
    ) -> (r: Result<InvocationIdWire, BatchRefusedWire>)
        ensures
            final(self).submit_batch_says(old(self), *old(s), *final(s), plan, takes@, r),
    {
        ends.clear();
        let r = Self::submit_batched_requests(self, s, plan, takes);
        if r.is_ok() {
            if let Some(all) = s.look() {
                ends_out(all.page_ends(), ends);
            }
        }
        r
    }

    fn kept_tokens(
        s: &ServedActiveRequests<WaitingClient>,
        token_ids: &mut Vec<(RequestSlot, u32)>,
        ends: &mut Vec<PageEndWire>,
    ) {
        token_ids.clear();
        ends.clear();
        let Some(all) = s.look() else {
            return;
        };
        let of = all.completed_results();
        let mut i: usize = 0;
        while i < of.len()
            invariant
                i <= of@.len(),
            decreases of@.len() - i,
        {
            let w = of[i].stay();
            let mut k: usize = 0;
            while k < w.len()
                invariant
                    k <= w@.len() && i < of@.len(),
                decreases w@.len() - k,
            {
                token_ids.push((RequestSlot(of[i].request_slot), w[k]));
                k += 1;
            }
            i += 1;
        }
        ends_out(all.kept_ends(), ends);
    }

    fn try_admit_request(
        &self,
        s: &mut ServedActiveRequests<WaitingClient>,
        root: StepIdWire,
        room: u32,
    ) -> Option<RequestSlot> {
        Self::try_admit_request(self, s, root, room)
    }

    fn set_aside(
        &mut self,
        s: &ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> (r: Option<StepIdWire>)
        ensures
            final(self).set_aside_says(old(self), *s, request_slot, r),
    {
        Self::set_aside(self, s, request_slot)
    }

    fn emitted_token_count(&self, root: StepIdWire) -> (r: Option<u64>)
        ensures
            self.said_rows_says(root, r),
    {
        Self::emitted_token_count(self, root)
    }

    fn swap_batched_requests(
        s: &mut ServedActiveRequests<WaitingClient>,
        a: BatchIndex,
        b: BatchIndex,
    ) {
        s.swap_batched_requests(a.0 as usize, b.0 as usize)
    }

    fn try_allocate_pages(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
        stores: &[StoreIdWire],
        pages: (u32, u32),
    ) -> (r: Option<u32>)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        Self::try_allocate_pages(self, s, request_slot, stores, pages)
    }

    fn enable_prefix_reuse(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        how: StatesKept,
    ) -> (r: Result<(), &'static str>)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        match Self::cache_made(self, s, how) {
            PrefixMade::There => Ok(()),
            PrefixMade::NoPages => Err(
                "the request slots of this session have no pages of their own",
            ),
            PrefixMade::OtherStores => Err(
                "the prefix cache needs a first store that keeps every page, and each other one read a window back with pages of the same size",
            ),
            PrefixMade::NoTree => Err(
                "a page of this session is none that the prefix cache can hold",
            ),
            PrefixMade::StoreManaged => Err(
                "a store of the library hands out its own units and has not seen the steps of a kept prefix, so this session keeps none",
            ),
            PrefixMade::Rounds => Err(
                "a block goes on from the last round of its own request, which no kept prefix has, so this session keeps none",
            ),
        }
    }

    fn lookup_prefix(&mut self, root: StepIdWire, now: u64) -> (r: Option<PrefixLookup>)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        let x = Self::owner_lookup_prefix(self, root, now)?;
        Some(
            PrefixLookup {
                reusable_tokens: x.token_count,
                found: x.found,
                reached: x.reached,
                restorable_tokens: x.restorable_tokens,
                device_tokens: x.device_tokens,
            },
        )
    }

    fn missing_window_pages(&mut self, root: StepIdWire, now: u64) -> (n: Option<usize>)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        Self::missing_window_pages(self, root, now)
    }

    fn resume_from_prefix(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> (r: PrefixReuse)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        match Self::owner_resume_from_prefix(self, s, request_slot) {
            ExecutionPrefixReuse::Hit(n) => PrefixReuse::Hit(n),
            ExecutionPrefixReuse::Stale => PrefixReuse::Stale,
            ExecutionPrefixReuse::NotReused => PrefixReuse::NotReused,
        }
    }

    fn recurrent_state_places_for(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        n: u32,
        way: u32,
        proposed: u32,
    ) -> (r: u32)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        Self::recurrent_state_places_for(self, s, n, way, proposed)
    }

    fn begin_restore(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> (r: PrefixReuse)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        match Self::owner_begin_restore(self, s, request_slot) {
            Some(n) => PrefixReuse::Restoring(n),
            None => PrefixReuse::NotReused,
        }
    }

    fn make_room_for_restore(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        root: StepIdWire,
        want: usize,
    ) -> (r: (usize, usize))
        ensures
            final(self).only_step_names_released(old(self)),
    {
        Self::make_room_for_restore(self, s, root, want)
    }

    fn values_for(
        &mut self,
        plan: u32,
        kind: AuxiliaryInputKind,
        units: u32,
        next: &[(ReqIdWire, u32, u32)],
    ) -> (r: Result<Option<InvocationIdWire>, CallErrWire>)
        ensures
            final(self).copies_says(old(self)),
    {
        Self::values_for(self, plan, kind, units, next)
    }

    fn aux_inputs_ready(&self, q: ReqIdWire, from: u32, to: u32, kind: AuxiliaryInputKind) -> bool {
        Self::aux_inputs_ready(self, q, from, to, kind)
    }

    fn piece_end(
        &self,
        q: ReqIdWire,
        from: u32,
        to: u32,
        kind: AuxiliaryInputKind,
        units: u32,
    ) -> u32 {
        Self::piece_end(self, q, from, to, kind, units)
    }

    fn submit_offload(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        most: u32,
        enough: u32,
    ) -> (r: TransferCounts)
        ensures
            final(self).copies_says(old(self)),
    {
        Self::submit_offload(self, s, most, enough)
    }

    fn submit_restore(&mut self, s: &mut ServedActiveRequests<WaitingClient>) -> (r: TransferCounts)
        ensures
            final(self).copies_says(old(self)),
    {
        Self::submit_restore(self, s)
    }

    fn texts_lost(&self, s: &ServedActiveRequests<WaitingClient>) -> u64 {
        s.texts_lost()
    }

    fn max_copies(&self) -> u32 {
        Self::max_copies(self)
    }

    fn poll_transfers(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        came: &mut Vec<(RequestSlot, bool)>,
    ) -> (r: CopiesInFlight)
        ensures
            final(self).copies_says(old(self)),
    {
        Self::poll_transfers(self, s, came)
    }

    fn keep_recurrent_state(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> (r: bool)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        Self::keep_recurrent_state(self, s, request_slot)
    }

    fn cache_full_pages(&mut self, s: &mut ServedActiveRequests<WaitingClient>, now: u64) -> (r:
        usize)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        Self::cache_full_pages(self, s, now)
    }

    fn invalidate_cached_prefix(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    )
        ensures
            final(self).only_step_names_released(old(self)),
    {
        Self::invalidate_cached_prefix(self, s, request_slot)
    }

    fn evict_for_room(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        want: usize,
        windowed_pages: usize,
    ) -> (n: (usize, (Option<usize>, Option<usize>)))
        ensures
            final(self).only_step_names_released(old(self)),
    {
        Self::evict_for_room(self, s, want, windowed_pages)
    }

    fn common_prefix_len(&self, a: StepIdWire, b: StepIdWire) -> u32 {
        Self::common_prefix_len(self, a, b)
    }

    fn request_pages(&self, store: StoreIdWire, request_slot: RequestSlot) -> &[u32] {
        Self::request_pages(self, store, request_slot)
    }

    fn free_page_count(&self, store: StoreIdWire) -> Option<usize> {
        Self::free_page_count(self, store)
    }

    fn keeps_mid_prompt_state(&self) -> bool {
        Self::keeps_mid_prompt_state(self)
    }

    fn set_leaves_recurrent_state(
        &mut self,
        _s: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
        may: bool,
    )
        ensures
            final(self).only_step_names_released(old(self)),
    {
        Self::set_leaves_recurrent_state(self, request_slot, may)
    }

    fn ways_unplaced(&self) -> u64 {
        Self::ways_unplaced(self)
    }

    fn states_evicted_without_offload(&self) -> u64 {
        Self::states_evicted_without_offload(self)
    }

    fn request_tokens(
        s: &ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> &[u32] {
        match s.token_ids_of(request_slot.0) {
            Some(token_ids) => token_ids,
            None => &[],
        }
    }

    fn remove_request(
        &mut self,
        s: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> (r: bool)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        Self::remove_request(self, s, request_slot)
    }

    fn set_output_capacity(
        s: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
        n: u32,
    ) {
        s.has_room(request_slot.0, n)
    }

    fn set_proposed_tokens(
        s: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
        tokens: &[u32],
    ) {
        s.set_proposed_tokens(request_slot.0, tokens)
    }

    fn order(s: &ServedActiveRequests<WaitingClient>) -> Vec<RequestSlot> {
        let Some(all) = s.look() else {
            return Vec::new();
        };
        let of = all.request_slots_in_batch();
        let mut to: Vec<RequestSlot> = Vec::with_capacity(of.len());
        let mut i: usize = 0;
        while i < of.len()
            decreases of@.len() - i,
        {
            to.push(RequestSlot(of[i]));
            i += 1;
        }
        to
    }
}

/// Steps at the ends of pages, in the wire's words.
fn ends_out(of: &[PageEnd], ends: &mut Vec<PageEndWire>) {
    let mut i: usize = 0;
    while i < of.len()
        invariant
            i <= of@.len(),
        decreases of@.len() - i,
    {
        ends.push(
            PageEndWire {
                request_slot: RequestSlot(of[i].request_slot),
                len: of[i].len,
                step: step_out(of[i].step),
            },
        );
        i += 1;
    }
}

/// **`w` says what became of the batched request `j`**: its request slot, how its request ended,
/// whether the request was over before, whom to wake, and whether its request's pages are
/// unspoiled.
// verus-lint: allow(no-new-open-spec): one row, opaque, which the promise of the turn's second call names
#[verifier::opaque]
pub open spec fn request_result_as(
    w: BatchedRequestResultWire,
    j: BatchedRequestResult<WaitingClient>,
) -> bool {
    &&& w.request_slot.0 == j.request_slot && w.over == j.gone && w.good == j.pages_reusable
    &&& match j.delivered {
        // The end that the delivery reports is told, and no other. The client to wake is the one
        // that it names.
        Some(Ok(x)) => w.wake == x.wake && match x.ended {
            Some(e) => w.ended matches Some(y) && end_of(y) == e,
            None => w.ended is None,
        },
        // A delivery that failed is a fault.
        Some(Err(_)) => w.ended == Some(EndWire::Fault) && w.wake is None,
        None => w.ended is None && w.wake is None,
    }
}

/// The list `js` has an entry for each of the results `of`, in their order.
// verus-lint: allow(no-new-open-spec): one line, opaque, which the promise of the turn's second call names
#[verifier::opaque]
pub open spec fn request_results_as(
    js: Seq<BatchedRequestResultWire>,
    of: Seq<BatchedRequestResult<WaitingClient>>,
) -> bool {
    js.len() == of.len() && forall|i: int|
        0 <= i < js.len() ==> request_result_as(#[trigger] js[i], of[i])
}

/// The list `js` of the results `of` says of request `q` that it ended.
// verus-lint: allow(no-new-open-spec): one line, opaque, which the promise of the turn's second call names
#[verifier::opaque]
pub open spec fn end_is_reported(
    js: Seq<BatchedRequestResultWire>,
    of: Seq<BatchedRequestResult<WaitingClient>>,
    q: ReqId,
) -> bool {
    exists|i: int|
        0 <= i < js.len() && i < of.len() && ReqId((#[trigger] of[i]).who.number) == q
            && js[i].request_slot.0 == of[i].request_slot && js[i].ended is Some
}

/// A result that says an end says it over the wire too.
pub(crate) proof fn lemma_end_is_reported(
    js: Seq<BatchedRequestResultWire>,
    of: Seq<BatchedRequestResult<WaitingClient>>,
    q: ReqId,
)
    requires
        request_results_as(js, of) && ends_one(of, q),
    ensures
        end_is_reported(js, of, q),
{
    reveal(ends_one);
    reveal(request_results_as);
    let i = choose|i: int|
        0 <= i < of.len() && ReqId((#[trigger] of[i]).who.number) == q && (
        of[i].delivered matches Some(Ok(x)) && x.ended is Some);
    assert(request_result_as(js[i], of[i]));
    reveal(request_result_as);
    reveal(end_is_reported);
}

/// The results `of`, in the wire's words: an entry each, in their order.
pub(crate) fn request_results_out(
    of: &[BatchedRequestResult<WaitingClient>],
    js: &mut Vec<BatchedRequestResultWire>,
)
    requires
        old(js)@.len() == 0,
    ensures
        request_results_as(final(js)@, of@),
{
    let mut i: usize = 0;
    while i < of.len()
        invariant
            i == js@.len() <= of@.len(),
            forall|k: int| 0 <= k < js@.len() ==> request_result_as(#[trigger] js@[k], of@[k]),
        decreases of@.len() - i,
    {
        js.push(request_result_out(&of[i]));
        i += 1;
    }
    proof {
        reveal(request_results_as);
    }
}

/// What became of a batched request, in the wire's words.
fn request_result_out(j: &BatchedRequestResult<WaitingClient>) -> (w: BatchedRequestResultWire)
    ensures
        request_result_as(w, *j),
{
    proof {
        reveal(request_result_as);
    }
    let token_ids = j.stay();
    let token_id = if token_ids.is_empty() {
        None
    } else {
        Some(token_ids[token_ids.len() - 1])
    };
    let (ended, wake) = match &j.delivered {
        Some(Ok(x)) => {
            let mut ended = None;
            if let Some(e) = x.ended {
                ended = Some(end_out(e));
            }
            (ended, x.wake)
        },
        // It cannot go on: nobody could tell what its tokens were.
        Some(Err(_)) => (Some(EndWire::Fault), None),
        None => (None, None),
    };
    BatchedRequestResultWire {
        request_slot: RequestSlot(j.request_slot),
        token_id,
        ended,
        wake,
        over: j.gone,
        good: j.pages_reusable,
    }
}

impl RequestQueue for Intake {
    type Answer = PendingAnswer;

    fn ask(&self, r: RequestWire) -> PendingAnswer {
        Self::ask(self, r)
    }
}

impl PendingAdmission for PendingAnswer {
    type Stream = RequestStream;

    fn take(&mut self) -> Option<Result<RequestStream, SubmitErrorWire>> {
        Self::take(self)
    }

    fn give_up(self) {
        Self::give_up(self)
    }
}

impl ItemStream for RequestStream {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        Self::try_next(self)
    }

    fn wake_on(&mut self, number: WaitingClient) {
        Self::wake_on(self, number)
    }

    fn stop(self, k: u32) {
        Self::stop(self, k)
    }
}

/// **An engine over this session says what the session's own contracts say**, not the traits'
/// defaults, which say nothing: its state is there, and a close is the close of the session's
/// devices. The session is the one that the engine holds at that moment, which need not be the one
/// that it was made of.
pub proof fn lemma_engine_says<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
    C: Controller<RunningSession<L, R, F, T, K, P>>,
>(e: Runtime<RunningSession<L, R, F, T, K, P>, C>)
    ensures
        e.whole() ==> RunningSession::whole(&e.executor()),
        forall|c: Closed| #[trigger] e.closed_by(c) ==> e.executor().ended_by(c),
{
    e.lemma_says();
}

} // verus!
