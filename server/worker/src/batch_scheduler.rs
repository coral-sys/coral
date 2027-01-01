//! Continuous batching over a session that identifies active requests by slot ([`BatchExecutor`]).
//! Each scheduling iteration admits queued requests, assigns KV-cache pages, and selects prompt and
//! decode tokens for the next batch. The session supplies completed outputs and tracks request
//! ownership.
//!
//! The scheduler can prepare the next batch while an earlier batch is in flight. [`Knobs::depth`]
//! limits the number of in-flight batches. A decoding request can consume a token directly from
//! device memory if the previous batch produced it ([`One::is_fed`]); otherwise it waits until the
//! host has read the token. A request that ends early can have one more step in flight, whose
//! output is not used. Windowed KV stores and speculative decoding each require a single in-flight
//! batch: [`BatchScheduler::new`] refuses more for the first, [`BatchScheduler::opened`] or the
//! first iteration for the second.
//!
//! A *batch* is one submission of a plan that runs steps of requests. A pass and a copy are
//! submissions too, and the session numbers all of them in one order. A request without a slot
//! *waits in line*.
use crate::clients::Clients;
use crate::cached::CachedPromptTokens;
use crate::request_notes::RequestNotes;
use crate::counts::SchedulerMetrics;
use crate::log_lines::Reports;
use crate::scheduler::{NextIteration, Scheduler};
use crate::record_log::RecordLog;
use crate::scheduler_events::SchedulerEvents;
use crate::BatchExecutor;
use coral_server_scheduling_policy::active_requests::{
    Dealing, RequestAsk, RequestPageUse, fits_whole_pool,
};
use coral_server_scheduling_policy::{
    ByArrival, DraftCandidates, CopyPacing, Knobs, Moment, NextStep, SchedulingPolicy,
    AcceptanceCounts, check_limits,
};
use coral_runtime_requests::{
    StoreIdWire, InvocationIdWire, BatchedRequestResultWire, CallErrWire, BatchRefusedWire,
    PageEndWire, PlanLimits, ReqIdWire, RowListsWire, RequestSlot, ServerEndReason, StatesKept,
    StepIdWire, StoreSchema, CallRefusalWire as Why, WaitingClient,
};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

mod admission_order;
mod client_notices;
mod greedy;
mod host_offload;
mod marks;
mod windowed_stores;
mod pace;
mod passes;
mod batch_times;
mod room;
mod row_lists;
mod submits;
mod results;
mod values;
pub use greedy::GreedyTwins;
pub use marks::states_each_fits;
use marks::Marks;
use windowed_stores::WindowedStores;
use passes::Passes;
pub use passes::TextDraftsPerStep;
use batch_times::{BatchTimes, Went};
pub use values::AuxInputPlans;
use values::{For, Values};

/// How long the loop sleeps when every request that could go on waits for its client to read.
const CLIENT_READ_SLEEP: Duration = Duration::from_millis(1);

/// After how many iterations in a row, each [`CLIENT_READ_SLEEP`] apart, in which nothing runs and
/// all wait for a client, the scheduler gives up on those clients. That is at least a minute. By
/// default the server closes the connection of a client that takes no bytes for half of that time,
/// so a request that still waits has a token list that its client's thread took and never gives
/// back.
pub(crate) const STANDS: u32 = 60_000;

/// After how many iterations in a row that find nothing to run the oldest request is ended.
const IDLE: u32 = 3;

/// How many of the first requests in line get pages reserved, and are looked up in the prefix
/// cache, ahead of their request slot.
const AHEAD: usize = 4;

/// The most tokens that a request without prompt tokens is taken to have in a batch: its last token
/// and its draft tokens, with some to spare.
const FEW_TOKENS: u32 = 8;

/// A request that has a slot, or waits for one.
struct One {
    req: ReqIdWire,
    root: StepIdWire,
    /// The tokens of its prompt.
    prompt: u32,
    /// The most pages that it can need.
    most: u32,
    /// The most steps that it can need. 0: its client left before it was queued.
    places: u32,
    /// The pages of its prompt, and of the positions after it where a draft pass writes.
    input: u32,
    /// Its steps so far.
    pos: u32,
    /// The steps of its part in the batch in flight, if that has draft tokens. They are added to
    /// `pos` once the output says how many of them stay.
    open: u32,
    /// How many of its parts from the one with the last token of its prompt on are still to come
    /// back: its next step goes on from the last of them.
    owed: u32,
    /// The batch that ran the last token of its prompt. `None`: that did not go in yet.
    prompt_ended: Option<InvocationIdWire>,
    /// The last batch that it had a part in.
    last: Option<InvocationIdWire>,
    /// The draft tokens to follow its last token in its next batch.
    draft_tokens: Vec<u32>,
    /// Where these came from: the first ones from a draft model, the others from its text.
    drafts_from: DraftCandidates,
    /// For how many of them a prompt leaves room in the next batch. `None`: for all.
    wanted: Option<u32>,
    /// How often its own draft tokens were accepted. `None`: the number of draft tokens does not
    /// depend on it.
    shares: Option<AcceptanceCounts>,
    /// Its client asked for draft tokens from its own text alone, and that none of its answer be
    /// tried for others.
    own_text: bool,
    /// Nothing is drawn for it: each of its tokens is the likeliest one. Only a note, which the
    /// session checks where a plan rests on it.
    greedy: bool,
    /// The last tokens that it was given, including those that the session does not list yet. Used
    /// only where draft tokens come from its text.
    unlisted_tokens: Vec<u32>,
    /// How many pages its request slot has, including those that it found in the prefix cache.
    has: u32,
    /// Those of them that come back when it ends, since no younger request reads them.
    own: u32,
    /// At which change of the prefix cache its prompt was last looked up (`Marks::changes`).
    /// `None`: never.
    looked_at: Option<u64>,
    /// When its pages were last marked as used, by the counter in [`Marks`]. 0: it was never looked
    /// up.
    last_used_at: u64,
    /// A piece of its prompt ends at each of these tokens, so that its state there can be kept for
    /// others: where its text parts from a cached one, at the last page that an equal prompt can
    /// use, and where another request waits for its tokens. 0: no such stop.
    stops: [u32; 3],
    /// The batch that goes past the second of those keeps the state there while it runs on, so no
    /// piece has to end there.
    mid_prompt_state: bool,
    /// The last token whose state is kept, and the batch that makes that state. Others find it once
    /// that batch is over. With several batches in flight the request may have made a later state
    /// already. Then whoever waits for the earlier one waits for the later batch too.
    kept: (u32, Option<InvocationIdWire>),
    /// For each batch that ran tokens of its prompt: how many tokens were in after it, and its
    /// number. Others find the pages of those tokens once the batch is over.
    prefill_batches: Vec<(u32, Option<InvocationIdWire>)>,
    /// The draft model skipped or broke some of its parts, so none of its states is kept any more.
    draft_cache_invalid: bool,
    /// How many tokens of its prompt it need not run, by the last lookup.
    known: u32,
    /// How many of its tokens had pages in the cache at the last lookup but lay behind the last
    /// cached state, on the device or in host memory ([`marks::without_state`]).
    stateless: u32,
    /// The request that it waits for, which is to run tokens for both.
    behind: Option<marks::WaitsFor>,
    /// What host memory has of its text.
    host_prefix: host_offload::HostPrefix,
    /// The steps at the ends of its pages. The session handed them out, and the scheduler drops
    /// them when the request is over.
    ends: Vec<StepIdWire>,
    /// The pages of its prompt are reserved for it, even while it waits for a request slot.
    counted: bool,
    /// Nothing keeps it out of the next batch: it has its pages, and its client has room for a
    /// token.
    runs: bool,
    /// It had a request slot before this run, and gave it up.
    had_slot: bool,
    /// It is being preempted: it gets no further part, and leaves its request slot once nothing of
    /// it is in flight.
    rests: bool,
    /// The session cannot set it aside, so it cannot be preempted.
    stays: bool,
    /// It was preempted, and a new entry comes back by this root. This entry only gives back what
    /// it held.
    preemptions: Option<StepIdWire>,
    /// Its own prompt ends here. After it come tokens that its client already has: they count as
    /// its prompt, and no piece goes across this position. 0: it was not preempted after a token.
    seam: u32,
    /// The tokens that it emitted, recorded only with speculative decoding. After a preemption they
    /// go in with its prompt, and a draft pass receives them from here.
    emitted_tokens: Vec<u32>,
    /// The pages of its text that it was given in the sliding-window stores, including those that
    /// have left it since; and how many of those that left were counted.
    windowed_pages: u32,
    windowed_pages_released: u32,
    /// While the next batch is composed: the last token of its prompt for which there are pages. 0:
    /// no such bound.
    page_bounded_end: u32,
    /// The steps that it makes in the next batch.
    take: u32,
    /// A batch with it was refused, and no other batch with it was accepted since.
    suspect: bool,
    /// When it arrived, by the clock of [`BatchScheduler::paced_by`].
    arrived_at: Duration,
    /// The ranges of its prompt that stand for one of its auxiliary inputs each: from the first
    /// token of the pair up to, but not including, the second.
    groups: Vec<(u32, u32)>,
    /// Its prompt may go in up to here, since the values that all these tokens read are in a unit
    /// of the store. 0: its next piece reads no value, or one that is not there yet.
    aux_ready_end: u32,
}

/// What changes in a request that starts again ([`One::begins_again`]).
struct BeginsAgain {
    root: StepIdWire,
    /// The tokens that it takes in, including those that it emitted.
    prompt: u32,
    /// The pages of these.
    prompt_pages: u32,
    seam: u32,
    counted: bool,
    host_prefix: host_offload::HostPrefix,
}

impl One {
    /// The pages that it has in every store, those that have left it counted too. `windowed`: there
    /// are sliding-window stores.
    fn pages_in_every_store(&self, windowed: bool) -> u32 {
        if windowed {
            self.has.min(self.windowed_pages)
        } else {
            self.has
        }
    }

    /// A request that waits for a slot and has run nothing. The pairs are the tokens of its prompt
    /// with the most steps that it can need, and the most pages that it can need with those of its
    /// prompt.
    fn queued(
        req: ReqIdWire,
        root: StepIdWire,
        (prompt, places): (u32, u32),
        (most, input): (u32, u32),
    ) -> One {
        One {
            req,
            root,
            prompt,
            most,
            places,
            input,
            pos: 0,
            open: 0,
            owed: 0,
            prompt_ended: None,
            last: None,
            draft_tokens: vec![],
            drafts_from: DraftCandidates::default(),
            wanted: None,
            shares: None,
            own_text: false,
            greedy: false,
            unlisted_tokens: vec![],
            has: 0,
            own: 0,
            looked_at: None,
            last_used_at: 0,
            stops: [0; 3],
            mid_prompt_state: false,
            kept: (0, None),
            prefill_batches: vec![],
            draft_cache_invalid: false,
            known: 0,
            stateless: 0,
            behind: None,
            host_prefix: host_offload::HostPrefix::default(),
            ends: vec![],
            counted: false,
            runs: false,
            had_slot: false,
            rests: false,
            stays: false,
            preemptions: None,
            seam: 0,
            emitted_tokens: vec![],
            windowed_pages: 0,
            windowed_pages_released: 0,
            page_bounded_end: 0,
            take: 0,
            suspect: false,
            arrived_at: Duration::ZERO,
            groups: vec![],
            aux_ready_end: 0,
        }
    }

    /// **The request started again**, as `anew` says, waiting for a request slot. What its client
    /// asked for is kept; everything else belonged to the run that is over. The pattern names every
    /// field, so a new field does not compile until somebody decides which of the two it is.
    fn begins_again(&self, anew: BeginsAgain) -> One {
        let One {
            // What the client asked for, and what it was given.
            req,
            places,
            most,
            arrived_at,
            groups,
            emitted_tokens,
            own_text,
            greedy,
            // What belonged to the run.
            root: _,
            prompt: _,
            input: _,
            pos: _,
            open: _,
            owed: _,
            prompt_ended: _,
            last: _,
            draft_tokens: _,
            drafts_from: _,
            wanted: _,
            shares: _,
            unlisted_tokens: _,
            has: _,
            own: _,
            looked_at: _,
            last_used_at: _,
            stops: _,
            mid_prompt_state: _,
            kept: _,
            prefill_batches: _,
            draft_cache_invalid: _,
            known: _,
            stateless: _,
            behind: _,
            host_prefix: _,
            ends: _,
            counted: _,
            runs: _,
            had_slot: _,
            rests: _,
            stays: _,
            preemptions: _,
            seam: _,
            windowed_pages: _,
            windowed_pages_released: _,
            page_bounded_end: _,
            take: _,
            suspect: _,
            aux_ready_end: _,
        } = self;
        let BeginsAgain {
            root,
            prompt,
            prompt_pages: input,
            seam,
            counted,
            host_prefix,
        } = anew;
        let waits = One::queued(*req, root, (prompt, *places), (*most, input));
        One {
            had_slot: true,
            seam,
            counted,
            host_prefix,
            arrived_at: *arrived_at,
            groups: groups.clone(),
            emitted_tokens: emitted_tokens.clone(),
            own_text: *own_text,
            greedy: *greedy,
            ..waits
        }
    }

    /// Its pages, as the rule for the pool sees them. `left`: it is over.
    fn held(&self, left: bool) -> RequestPageUse {
        RequestPageUse {
            input: self.input,
            pages: self.has,
            own: self.own,
            ended: left,
        }
    }

    /// Whether a part of it in batch `ran` is one of those that [`Self::owed`] counts. An earlier
    /// piece of its prompt gives nothing that a step waits for.
    fn is_owed(&self, ran: Option<InvocationIdWire>) -> bool {
        self.prompt_ended.is_some_and(|ended| Some(ended) <= ran)
    }

    /// What its next step goes on from is there: the host has it, or the GPU does, which keeps the
    /// output of the last batch, `last`.
    fn is_fed(&self, last: Option<InvocationIdWire>) -> bool {
        self.owed == 0 || self.last == last
    }

    /// It makes no more steps: the last one of its answer has been submitted.
    fn is_through(&self) -> bool {
        self.is_decoding() && self.pos >= self.places
    }

    /// The request as the rule for the next batch sees it.
    fn asks(&self) -> RequestAsk<'_> {
        let first = |a: u32, b: u32| {
            if a > self.pos && (b == 0 || a < b) {
                a
            } else {
                b
            }
        };
        RequestAsk {
            runs: self.runs,
            at: self.pos,
            len: self.prompt,
            stop: first(self.page_bounded_end, self.next_stop()),
            groups: &[],
            draft_tokens: self
                .wanted
                .unwrap_or(u32::MAX)
                .min(self.draft_tokens.len() as u32),
        }
    }
}

/// What became of the batches, for tests, which check that each goes without delay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerCounts {
    /// Batches of tokens that were submitted.
    pub batches: u64,
    /// Those before whose launch a page was taken, so the devices waited for that.
    pub batches_delayed_by_allocation: u64,
    /// Those that were ready before the previous batch was over, and were submitted right after it.
    pub ready: u64,
    /// Draft tokens submitted for target verification, excluding a request's final batch because
    /// its slot has already been released at accounting time.
    pub submitted_drafts: u64,
    /// Accepted draft tokens among those counted in [`Self::submitted_drafts`].
    pub accepted_drafts: u64,
    /// Requests that were ended because their token could not be handed out. The session should
    /// never cause one.
    pub undelivered: u64,
    /// Requests that ended by a fault of their own: a batch gave them a token that is not in the
    /// vocabulary, or that their decode rule does not take. The other requests went on.
    pub faulted: u64,
    /// Peak number of occupied request slots.
    pub request_slots: usize,
    /// Batches that computed an auxiliary input of a request. [`Self::batches`] does not count
    /// them.
    pub aux_input_batches: u64,
    /// How often a request was preempted for want of a page, to continue later.
    pub preemptions: u64,
}

/// A batch in flight.
pub(crate) struct Out {
    invocation: InvocationIdWire,
    plan: u32,
    /// The prompt tokens that it runs.
    prompt: u64,
    /// How many tokens of the request stand before one of them, on average.
    before: u32,
    /// When it was submitted, if batches are timed.
    sent_at: Option<Went>,
}

/// A request that ended or left while batches were in flight.
struct DepartedRequest {
    request_slot: RequestSlot,
    /// The newest batch in flight when the session released the request slot, which it does once
    /// the last batch with a part of the request is judged. Pages that are given back become free
    /// only once all batches then in flight are over. The slot itself is free sooner, with the
    /// request's last batch, whose part runs for nothing.
    until: Option<InvocationIdWire>,
    one: One,
}

/// Continuous-batching scheduler that tracks active requests by slot.
pub struct BatchScheduler<S: BatchExecutor> {
    plans: Vec<Option<PlanLimits>>,
    knobs: Knobs,
    /// What the target decides of each batch.
    policy: Box<dyn SchedulingPolicy>,
    /// By plan, its lists of rows, as the session says them when it is opened. `None`, or no entry:
    /// it has room for any split of its rows.
    row_lists: Vec<Option<RowListsWire>>,
    /// The times of the batches. `None`: batches are not timed.
    batch_times: Option<BatchTimes>,
    /// The most requests in one batch.
    most_requests: usize,
    /// Request slots. The count can exceed the largest batch size
    /// ([`BatchScheduler::with_request_slots`]).
    slots: u16,
    /// The request slots, created by [`Self::opened`] or at the first iteration.
    request_slots: Option<S::ActiveRequests>,
    /// The stores that a step writes and that keep every page of a request.
    stores: Vec<StoreSchema>,
    /// Their numbers.
    full: Vec<StoreIdWire>,
    /// By the last pick: how many prompts end their piece of the next batch where their state is to
    /// be kept, and how many where one is to be kept inside a long prompt ([`MidPromptStates`]).
    state_save_counts: [u32; 2],
    /// How many parts of the next batch keep their prompt's state while they run past it, by the
    /// last pick; and how many did so in the last submitted batch ([`Self::hold_states`]).
    mid_prompt_saves: u32,
    left: u32,
    /// How many prompts stopped at such a place in the last submitted batch without their states
    /// being kept yet, and the number of that batch ([`Self::sent`]). The next pick may come before
    /// they are kept.
    stopped: (u32, Option<InvocationIdWire>),
    /// The stores that take a request's old pages back. `None`: there is no such store.
    windowed_stores: Option<WindowedStores>,
    /// The request in each request slot.
    ones: Vec<Option<One>>,
    /// What the first in line lacked when it last asked for a request slot, for the counts.
    first_lacks: Option<&'static str>,
    /// The next batch is for this request slot alone. It was in a batch that was refused, and it is
    /// not known which request was the cause.
    alone: Option<RequestSlot>,
    /// Since the last look at which requests may run, some request did not get a page that it asked
    /// for.
    missing_pages: bool,
    /// After the last batch a request was preempted, or turned out not to be preemptible
    /// ([`Self::preempts`]).
    gave_way: bool,
    /// The batches in flight, the oldest first.
    pub(crate) out: VecDeque<Out>,
    /// Requests that are over but whose pages wait for batches that were in flight then.
    departed: Vec<DepartedRequest>,
    /// The plan of the batch that goes once the oldest one is over, if nothing changes until then.
    /// Its requests are those with [`One::take`] above 0.
    next: Option<u32>,
    /// Every token that was read has been delivered to its client.
    shown: bool,
    /// The requests that wait for a slot, in order of arrival or as [`Self::orders_admission`] left
    /// them. **Those whose pages are reserved ([`One::counted`]) are its first ones.** Each is
    /// boxed, so that putting a line of thousands in order moves their addresses alone.
    waiting: VecDeque<Box<One>>,
    /// What the line comes to together. `None`: it changed since that was last added up
    /// ([`Self::adds_up_the_line`]).
    line: Option<admission_order::Line>,
    /// The line stands as the rule for a long one puts it, and nothing that the rule goes by has
    /// changed since ([`Self::orders_admission`]).
    in_order: bool,
    /// Requests that are over and still hold pages.
    over: Vec<One>,
    /// The request slots in use, in order of arrival. **Pages are given out in this order.** If a
    /// request lacks one and none is free, the last request behind it that can be preempted is.
    slots_oldest_first: Vec<RequestSlot>,
    /// Buffers of [`Self::pick_for`]: indices into `age` in the order in which the requests are
    /// served, and what each runs.
    arrival_order: Vec<usize>,
    dealt: Vec<u32>,
    /// The requests that got a slot since the loop asked last.
    begun: Vec<ReqIdWire>,
    /// Iterations in a row in which nothing ran.
    idle: u32,
    /// The same, while a client had to read first ([`STANDS`]).
    stands: u32,
    order: Vec<RequestSlot>,
    /// What each request of `order` runs.
    takes: Vec<u32>,
    /// The same, by `age`.
    shares: Vec<u32>,
    ends: Vec<PageEndWire>,
    back: Vec<BatchedRequestResultWire>,
    /// The clients to wake.
    wakes: Vec<WaitingClient>,
    went: SchedulerCounts,
    /// What the server reports about the scheduler: its record log and its counts.
    events: SchedulerEvents,
    /// Where it reports which requests it had to end, and why.
    reports: Reports,
    /// Where draft tokens come from, and the passes of a draft model. `None`: no speculative
    /// decoding.
    passes: Option<Passes>,
    /// Which requests asked for draft tokens from their own text alone. `None`: nobody can ask.
    own_text: Option<RequestNotes>,
    /// The second plans of some sizes, for greedy requests alone. `None`: there is none.
    greedy: Option<GreedyTwins>,
    /// The copies to host memory and back.
    transfers: host_offload::Transfers,
    /// How many pages are copied in one iteration.
    pace: pace::Pace,
    /// What the policy was told when those who wait were last put in order
    /// ([`Self::orders_admission`]).
    ordered_at: Moment,
    /// The auxiliary inputs of requests.
    values: Values,
    /// The most pages that all requests with a slot, and some to spare for each, may hold for a
    /// further request to get a slot ([`Self::active_request_token_budget`]). No limit if it is at
    /// least the pool's size.
    active_page_budget: u32,
    /// The pages that requests share, and when the prefix cache is asked for what.
    marks: Marks,
}

/// The result of a call to the session. `Err`: the session has stopped, or refused something that a
/// correct scheduler may ask.
fn answer<T>(call: &str, r: Result<T, CallErrWire>) -> Result<T, String> {
    r.map_err(|e| match e {
        CallErrWire::Refused(why) if why != Why::Faulted => format!("{call} was refused: {why:?}"),
        // The session itself says why it stopped.
        _ => call.into(),
    })
}

/// The name under which the counts report a batch that did not go because of `why`. For the first
/// three reasons the engine was not asked.
fn no_go(why: &BatchRefusedWire) -> String {
    match why {
        BatchRefusedWire::Busy => "OneIsOnItsWay".into(),
        BatchRefusedWire::InvalidStepCounts => "InvalidStepCounts".into(),
        BatchRefusedWire::RequestCannotStep(_) => "RowNotReady".into(),
        BatchRefusedWire::Refused(why) => format!("{why:?}"),
        BatchRefusedWire::Stopped(_) => "Stopped".into(),
    }
}

/// Why no batch went.
enum Quiet {
    /// No request could run.
    Nobody,
    /// A request could have run if its client had room.
    Clients,
}

impl<S: BatchExecutor> BatchScheduler<S> {
    /// A scheduler for plans of these sizes and batches of at most `slots` requests, with as many
    /// request slots. `Err`: the settings are not supported, or some request could never be served
    /// under them.
    pub fn new(plans: Vec<Option<PlanLimits>>, knobs: Knobs, slots: u16) -> Result<Self, String> {
        check_limits(&plans, slots.into(), knobs)?;
        if !knobs.token_from_host {
            return Err("a batch scheduler takes its tokens from the host or the GPU".into());
        }
        // Without tokens fed by the GPU no request can be in two batches in flight, so each batch
        // would have only a part of the requests.
        if knobs.depth == 0 || knobs.depth > 1 && !knobs.token_from_gpu {
            return Err(format!(
                "a batch scheduler with {} batches on their way needs plans that the GPU feeds",
                knobs.depth
            ));
        }
        let n = usize::from(slots);
        Ok(BatchScheduler {
            events: SchedulerEvents::new(knobs.pages, knobs.window.map_or(0, |w| w.pages), &plans),
            plans,
            knobs,
            policy: Box::new(ByArrival),
            row_lists: vec![],
            batch_times: None,
            most_requests: n,
            slots,
            request_slots: None,
            stores: vec![],
            full: vec![],
            state_save_counts: [0; 2],
            mid_prompt_saves: 0,
            left: 0,
            stopped: (0, None),
            windowed_stores: None,
            ones: std::iter::repeat_with(|| None).take(n).collect(),
            first_lacks: None,
            alone: None,
            missing_pages: false,
            gave_way: false,
            out: VecDeque::with_capacity(knobs.depth),
            departed: vec![],
            next: None,
            shown: true,
            waiting: VecDeque::new(),
            line: None,
            in_order: false,
            over: Vec::with_capacity(n),
            slots_oldest_first: Vec::with_capacity(n),
            arrival_order: Vec::with_capacity(n),
            dealt: Vec::with_capacity(n),
            begun: vec![],
            idle: 0,
            stands: 0,
            order: Vec::with_capacity(n),
            takes: Vec::with_capacity(n),
            shares: Vec::with_capacity(n),
            ends: vec![],
            back: Vec::with_capacity(n),
            wakes: Vec::with_capacity(n),
            went: SchedulerCounts::default(),
            reports: Reports::default(),
            passes: None,
            own_text: None,
            greedy: None,
            transfers: host_offload::Transfers::default(),
            pace: pace::Pace::default(),
            ordered_at: Moment::default(),
            values: Values::default(),
            active_page_budget: u32::MAX,
            marks: Marks::default(),
        })
    }

    /// Sets a minimum request slot count. A request keeps its slot until its final in-flight batch
    /// completes. Extra slots let new requests take places in the batch in the meantime.
    pub fn with_request_slots(mut self, request_slots: u16) -> Self {
        self.slots = self.slots.max(request_slots);
        self.ones.resize_with(usize::from(self.slots), || None);
        self
    }

    /// Goes by the target's own `policy`, and not by arrival alone ([`ByArrival`]).
    pub fn with_policy(mut self, policy: Box<dyn SchedulingPolicy>) -> Self {
        self.policy = policy;
        self.search_texts_before();
        self
    }

    /// How a batch is dealt out, with the policy's word on those that carry prompt tokens beside
    /// answers.
    fn dealing(&self) -> Dealing {
        Dealing {
            most_beside_answers: self.policy.most_beside_answers(self.writing()),
            long_prompts: self.policy.long_prompts(),
            ..self.knobs.into()
        }
    }

    /// Writes each batch to `log`.
    pub fn with_record_log(mut self, log: RecordLog) -> Self {
        self.events = self.events.with_record_log(log);
        self
    }

    /// Requests that `own` names get draft tokens from their own text alone, and none of their
    /// answers are tried for others, where the answers of all are searched
    /// ([`Self::drafting_from_all_answers`]).
    pub fn own_text_only(mut self, own: RequestNotes) -> Self {
        self.own_text = Some(own);
        self
    }

    /// Reports to `cached` how many tokens of each request the prefix cache had.
    pub fn with_cached_prompt_tokens(mut self, cached: CachedPromptTokens) -> Self {
        self.events = self.events.with_cached_prompt_tokens(cached);
        self
    }

    /// Limits the pages that are copied in one iteration to what part of a step has time for, by
    /// `clock`, which must never go backwards. `first` holds until a step and a page were timed.
    /// Without this call pages come back one by one.
    pub fn paced_by(
        mut self,
        clock: impl Fn() -> Duration + Send + 'static,
        first: CopyPacing,
    ) -> Self {
        self.pace.by(clock, first);
        self
    }

    /// **Gives a further request a slot only while all requests with a slot, its own input
    /// included, hold no more than `tokens` tokens**, even if the pool has more pages. The rest of
    /// the pool stays for the texts in the prefix cache. A request that is alone may be longer.
    /// **Only the assignment of slots is limited**: a request with a slot takes pages as it would
    /// without this, so long answers can exceed the limit. Whole pages are counted; with less than
    /// one page no request gets a slot beside another.
    pub fn active_request_token_budget(mut self, tokens: u64) -> Self {
        self.active_page_budget =
            u32::try_from(tokens / u64::from(self.knobs.page.max(1))).unwrap_or(u32::MAX);
        self
    }

    /// Lets requests share the pages of equal prefixes, in a session whose request slots have
    /// pages. `recurrent_states`: the model keeps a state for each request, which each of its
    /// batches overwrites. A prompt then stops where another request may continue, and the state
    /// there is kept. `how` says how texts keep their states: with a state in each stretch of a
    /// long prompt, a request whose text was cut or rewritten can continue from one of those.
    pub fn with_prefix_cache(mut self, recurrent_states: bool, how: StatesKept) -> Self {
        self.marks = Marks::asked(recurrent_states, how);
        self
    }

    /// How many states the session can keep while no request has a slot, as the start computed. A
    /// session with fewer is refused when it is opened. 0: the start gave no number. Call it after
    /// [`Self::with_prefix_cache`], which resets it.
    pub fn with_places(mut self, recurrent_states: u64) -> Self {
        self.marks.set_recurrent_state_slots(recurrent_states);
        self
    }

    /// Copies no text to host memory while one part in `part` of the pages is free or is in host
    /// memory too, so chats that fit on the device pay for no copies. 0: every text is copied.
    pub fn offload_free_divisor(mut self, part: u32) -> Self {
        self.transfers.free_divisor = part;
        self
    }

    /// What became of the batches so far.
    pub fn went(&self) -> SchedulerCounts {
        self.went
    }

    /// Creates the request slots in `session` before the first request. A session that has none, or
    /// that cannot keep prefixes though this scheduler is to, then refuses the start and not the
    /// first request.
    pub fn opened(mut self, session: &mut S) -> Result<Self, String> {
        self.open(session)?;
        Ok(self)
    }

    /// Creates the request slots, unless they exist. Reads from the session's step schema which
    /// stores the model has, and from its plans how many groups of rows a batch may have.
    fn open(&mut self, h: &mut S) -> Result<(), String> {
        if self.request_slots.is_some() {
            return Ok(());
        }
        // Only the host knows how many draft tokens were accepted.
        if self.knobs.depth > 1 && self.passes.is_some() {
            return Err("with speculative decoding one batch is on its way at a time".into());
        }
        for (plan, facts) in h.facts_asked() {
            self.reports.say(format_args!(
                "coral: plan {plan}: {facts} facts of its block follow from no law of the engine and are worked out at every step"
            ));
        }
        self.go_by(h.row_lists()?)?;
        let g = h.shape().ok_or("the session gave no step schema")?;
        self.stores = g.stores;
        self.open_windowed_stores()?;
        self.full = self.stores.iter().map(|s| s.store).collect();
        // The page count is what the session has free in the store with the fewest. For a model
        // without pages the request slots have only states, and the count never runs short.
        let mut spare = usize::MAX;
        for s in &self.stores {
            let free = h.free_page_count(s.store).ok_or(
                "the request slots of this session have no pages in a store that it lists",
            )?;
            spare = spare.min(free);
        }
        self.knobs.pages = self
            .knobs
            .pages
            .min(u32::try_from(spare).unwrap_or(u32::MAX));
        let request_slots = h.new_active_requests(
            self.knobs.depth,
            self.most_requests,
            self.slots,
            self.knobs.page,
        );
        self.request_slots = Some(request_slots.ok_or("the session gave no request slots")?);
        self.open_cache(h)?;
        Ok(())
    }

    fn pages_for(&self, places: u32) -> u32 {
        places.div_ceil(self.knobs.page.max(1))
    }

    /// Queues a request.
    fn come(&mut self, h: &mut S, clients: &Clients, root: StepIdWire) -> Result<(), String> {
        let u32_of = |n: Option<u64>| n.and_then(|n| u32::try_from(n).ok());
        let (Some(prompt), Some(req)) = (u32_of(h.input_token_count(root)), h.request_of(root))
        else {
            return Err("the session does not know the root of a request that it let in".into());
        };
        // The session does not know this for a request whose client left in the iteration in which
        // it was admitted. Such a request is over, and only gives back its root.
        let places = u32_of(h.max_places(root));
        let most = self.pages_for(places.unwrap_or(0));
        self.events.let_in(req, prompt);
        let input = self.pages_for(prompt + self.past()).min(most);
        let groups = self.groups_of(h, req, prompt);
        if !groups.is_empty() {
            self.release_ended_aux_inputs(h)?;
        }
        let o = One {
            groups,
            arrived_at: self.pace.now(),
            own_text: self.own_text.as_ref().is_some_and(|o| o.take(req.number)),
            greedy: self.takes_greedy_note(req.number),
            ..One::queued(req, root, (prompt, places.unwrap_or(0)), (most, input))
        };
        // A request that the whole pool cannot hold would wait forever, and block those behind it.
        if places.is_some_and(|n| n <= self.knobs.places) && fits_whole_pool(most, self.knobs.pages)
        {
            self.waiting.push_back(Box::new(o));
            self.line_changed(true);
        } else {
            self.tell_unserved(req, "it needs more places or pages than one request gets");
            clients.owe(h.end_request(req, ServerEndReason::Unserved));
            self.over.push(o);
        }
        Ok(())
    }

    /// Request `q` is over or its client left. What it has in flight runs for nothing.
    fn left(&mut self, h: &mut S, q: ReqIdWire) {
        if let Some(i) = self.waiting.iter().position(|o| o.req == q) {
            self.over.extend(self.waiting.remove(i).map(|o| *o));
            self.line = None;
            self.first_lacks = self.first_lacks.filter(|_| i > 0);
        } else if let Some(request_slot) = self
            .ones
            .iter()
            .position(|o| o.as_ref().is_some_and(|o| o.req == q))
        {
            if let Some(s) = &mut self.request_slots {
                let _was_there = h.remove_request(s, RequestSlot(request_slot as u16));
            }
            self.stands_up(request_slot);
        }
    }

    /// No request has a slot and none waits.
    fn nobody(&self) -> bool {
        self.waiting.is_empty() && self.ones.iter().all(Option::is_none)
    }

    /// Whether a request can get a slot once batch `by` is over, or at once if `by` is `None`: a
    /// slot is free, and so is a place in a batch, since fewer requests that can still make a step
    /// have slots than a batch holds.
    fn can_admit_request(&self, by: Option<InvocationIdWire>) -> bool {
        self.free_request_slots(by) > 0 && self.has_place()
    }

    fn has_place(&self) -> bool {
        self.ones
            .iter()
            .flatten()
            .filter(|o| !o.is_through())
            .count()
            < self.most_requests
    }

    /// As [`Self::more`], in every store. **Without its pages in the stores that keep everything it
    /// does not run, and takes none in a sliding-window store**, where it would keep them from
    /// those that run. If pages are short there, the number that it wants is returned too, so that
    /// room is made for them as well.
    fn allocate_all_pages(
        h: &mut S,
        mut request_slots: Option<&mut S::ActiveRequests>,
        request_slot: RequestSlot,
        o: &mut One,
        (full, windowed_stores): (&[StoreIdWire], Option<&WindowedStores>),
        (least, want): (u32, u32),
        late: &mut bool,
    ) -> (bool, u32) {
        if Self::more(
            h,
            request_slots.as_deref_mut(),
            request_slot,
            o,
            full,
            (least, want),
            late,
        ) {
            Self::allocate_windowed_pages(
                h,
                request_slots,
                request_slot,
                o,
                windowed_stores,
                least,
                late,
            )
        } else {
            (
                false,
                Self::missing_windowed_pages(h, o, windowed_stores, least),
            )
        }
    }

    /// Picks a plan among those of `of` for the next batch, and what each request runs
    /// ([`SchedulingPolicy::deal`]). **Tokens are given out in order of arrival, not in the order
    /// in which slots were assigned**: a request that waited for tokens that another ran for it, or
    /// for its pages from host memory, comes before all later arrivals. Request numbers rise in the
    /// order of admission. Where many prompts wait to be read the short ones go first
    /// ([`Self::orders_prompt_reads`]).
    fn pick_for(&mut self, of: For) -> Option<u32> {
        let (mut order, mut dealt) = (
            std::mem::take(&mut self.arrival_order),
            std::mem::take(&mut self.dealt),
        );
        order.clear();
        order.extend(0..self.slots_oldest_first.len());
        order.sort_unstable_by_key(|i| {
            self.ones[self.slots_oldest_first[*i].index()]
                .as_ref()
                .map(One::arrival)
        });
        self.adds_up_the_line();
        self.orders_prompt_reads(&mut order);
        let goes = |s: &RequestSlot| self.alone.is_none_or(|one| one == *s);
        let one = |i: usize| {
            self.ones[self
                .slots_oldest_first
                .get(*order.get(i)?)
                .filter(|s| goes(s))?
                .index()]
            .as_ref()
        };
        // A request whose next token reads a value that is ready was not in a batch of the other
        // kind, and cannot be in one of tokens alone. Requests behind it get no prompt tokens
        // before it continues, or they would pass it forever.
        let waits = |o: &One| of == For::Tokens && o.waits_with_value();
        let last = (0..order.len())
            .find(|i| one(*i).is_some_and(waits))
            .unwrap_or(order.len());
        let goes_on = |i: usize, o: &One| i < last || o.pos >= o.prompt;
        let ask = |i: usize| {
            one(i)
                .filter(|o| goes_on(i, o))
                .map_or(RequestAsk::default(), |o| o.asks_for(of))
        };
        let plans = if of == For::Tokens {
            self.plans.as_slice()
        } else {
            self.values.plans()
        };
        let (n, k) = (self.slots_oldest_first.len(), self.dealing());
        let alone = self.deal_answers_turn(of, (n, ask), (plans, k), &mut dealt);
        if let Some(t) = &mut self.batch_times {
            t.is_answers_turn = alone.is_some();
        }
        let plan = match alone {
            Some(plan) => Some(plan),
            None => self.policy.deal(
                &NextStep {
                    requests: n,
                    request: &ask,
                    plans,
                    dealing: k,
                },
                &mut dealt,
            ),
        };
        row_lists::keep_to(&self.row_lists, plan, &mut dealt, ask, k.knobs);
        self.shares.clear();
        self.shares.resize(n, 0);
        order
            .iter()
            .zip(&dealt)
            .for_each(|(i, take)| self.shares[*i] = *take);
        (self.arrival_order, self.dealt) = (order, dealt);
        plan
    }

    /// Decides what each request of the next batch runs, and its plan ([`Self::pick`]). A prompt
    /// takes the pages of its piece here. One that does not get them is paused, and the others
    /// share the batch anew.
    ///
    /// `smaller`: no request could run otherwise. **A request that finds too few pages then gets a
    /// smaller piece**, as far as its pages and the free ones reach in every store, and is paused
    /// only if it has none. A prompt may hold pages in a sliding-window store for tokens that did
    /// not go, since the batch was composed anew, and it has as many in the other stores. So
    /// whoever has such pages can run, and no two requests wait for each other.
    ///
    /// `more_come`: a batch in flight may bring pages back, or the cache was not asked for any yet.
    /// **Then no request takes pages of the sliding-window store while one before it lacks some
    /// there.**
    fn share(
        &mut self,
        h: &mut S,
        late: &mut bool,
        smaller: bool,
        more_come: bool,
    ) -> Result<Option<u32>, String> {
        let past = self.past();
        self.ones
            .iter_mut()
            .flatten()
            .for_each(|o| o.page_bounded_end = 0);
        // Each round of this loop is another version of the one batch that will go. So the missing
        // pages are those of the version that lacks the most, not the sum of all versions. With
        // many prompts that each lack the same pages in turn, the sum would make the cache evict
        // far more than is needed, such as the ends of all resting chats.
        let (before, mut windowed_short) =
            (self.marks.asked_for(), self.marks.lacks_windowed_pages());
        let mut most = before;
        loop {
            self.marks.asks_for(before);
            let plan = self.pick();
            let (mut all, mut stopping, mut leaving, way) = (true, [0; 2], 0, self.marks.way);
            for (request_slot, take) in self.slots_oldest_first.iter().zip(&self.shares) {
                let Some(o) = &mut self.ones[request_slot.index()] else {
                    continue;
                };
                o.take = *take;
                if *take > 0 && o.pos < o.prompt {
                    let pages = |places: u32| places.div_ceil(self.knobs.page.max(1)).min(o.input);
                    let ends = o.pos + take >= o.prompt;
                    if !ends && o.stops.contains(&(o.pos + take)) {
                        stopping[0] += 1;
                    } else if !ends && way.stays(o, o.pos + take) {
                        stopping[1] += 1;
                    }
                    leaving +=
                        u32::from(o.leaves_mid_prompt_state(self.knobs.page.max(1)).is_some());
                    let (need, far) = (
                        pages(o.pos + take),
                        pages(o.pos + take + if ends { past } else { 0 }),
                    );
                    let want = if far > o.has {
                        far.max(o.has + self.knobs.pages_at_once).min(o.input)
                    } else {
                        o.has
                    };
                    // The free ones are for the oldest request, or two later ones could take them
                    // in turn forever. Room is made for all of them.
                    let waits = more_come && (windowed_short || self.marks.lacks_windowed_pages());
                    let windowed = if waits && need > o.windowed_pages {
                        let _there = Self::more(
                            h,
                            self.request_slots.as_mut(),
                            *request_slot,
                            o,
                            &self.full,
                            (need, want),
                            late,
                        );
                        (false, need - o.windowed_pages)
                    } else {
                        let stores = (&self.full[..], self.windowed_stores.as_ref());
                        Self::allocate_all_pages(
                            h,
                            self.request_slots.as_mut(),
                            *request_slot,
                            o,
                            stores,
                            (need, want),
                            late,
                        )
                    };
                    let all_there = windowed.0;
                    o.runs = all_there;
                    if all_there && ends && past > 0 && !self.marks.waits_for_window_pages() {
                        Self::allocate_windowed_pages_for_pass(
                            h,
                            self.request_slots.as_mut(),
                            *request_slot,
                            o,
                            self.windowed_stores.as_ref(),
                            (o.pos + take + past, self.knobs.page.max(1)),
                            late,
                        );
                    }
                    if let (true, false, Some(windowed_stores)) =
                        (smaller, all_there, &self.windowed_stores)
                    {
                        o.page_bounded_end = Self::reach(
                            h,
                            *request_slot,
                            o,
                            &self.stores,
                            windowed_stores,
                            self.knobs.page.max(1),
                        );
                        o.runs = o.page_bounded_end > o.pos;
                    }
                    self.marks.lacks(
                        need.saturating_sub(o.has),
                        want.saturating_sub(o.has),
                        windowed.1,
                    );
                    self.marks.pass_lacks(far.saturating_sub(o.has.max(need)));
                    all &= all_there;
                    self.missing_pages |= !all_there;
                }
            }
            windowed_short |= self.marks.lacks_windowed_pages();
            for (most, now) in most.iter_mut().zip(self.marks.asked_for()) {
                *most = now.max(*most);
            }
            if all {
                self.marks.asks_for(most);
                self.ones
                    .iter_mut()
                    .flatten()
                    .for_each(|o| o.page_bounded_end = 0);
                (self.state_save_counts, self.mid_prompt_saves) = (stopping, leaving);
                if plan.is_none() && self.shares.iter().any(|t| *t > 0) {
                    return Err("no plan takes the requests of the next batch".into());
                }
                return Ok(plan);
            }
        }
    }

    /// Handles the session's refusal of a batch for `why`, which changed nothing. Requests whose
    /// client left are ended. Otherwise requests whose client has no more room are paused, and the
    /// result is `true`. Otherwise one of the requests may be the cause: each becomes a suspect and
    /// goes alone next ([`Self::alone`]), and one that is refused alone is ended. So a single
    /// refusal ends no request, and none is ended for the fault of another.
    fn refused(&mut self, h: &mut S, clients: &Clients, why: Why) -> bool {
        self.events.refused(&format!("{why:?}"));
        let sat = self.slots_oldest_first.len();
        self.let_go(h, clients);
        if self.slots_oldest_first.len() < sat {
            return false;
        }
        let mut full = false;
        for o in self
            .ones
            .iter_mut()
            .flatten()
            .filter(|o| o.take > 0 && o.pos + o.take >= o.prompt)
        {
            if !h.can_reserve(o.req) {
                (o.runs, full) = (false, true);
            }
        }
        if full {
            return true;
        }
        match self.alone {
            // The session checks the client again when it reserves the place for the token. If the
            // client held its list just then, no room could be seen. The request is paused, as one
            // whose client is full.
            Some(request_slot) if why == Why::Full && self.emits_token(request_slot.index()) => {
                if let Some(o) = &mut self.ones[request_slot.index()] {
                    (o.runs, o.suspect) = (false, false);
                }
                return true;
            }
            Some(request_slot) => {
                self.unserved(
                    h,
                    clients,
                    request_slot.index(),
                    &format!("its batch was refused: {why:?}"),
                );
                self.ones
                    .iter_mut()
                    .flatten()
                    .for_each(|o| o.suspect = false);
            }
            None => self
                .ones
                .iter_mut()
                .flatten()
                .filter(|o| o.take > 0)
                .for_each(|o| o.suspect = true),
        }
        false
    }

    /// Whether the next step of this request slot gives its client a token.
    fn emits_token(&self, request_slot: usize) -> bool {
        self.ones[request_slot]
            .as_ref()
            .is_some_and(|o| o.take > 0 && o.pos + o.take >= o.prompt)
    }

    /// Whether the first in line that does not wait for the tokens of another can get a request
    /// slot as things are. [`Self::assign_request_slots`] goes over the line in the same order.
    /// `None`: there is no such request.
    fn can_admit_first_waiting(&self) -> Option<bool> {
        let mut none = None;
        for (i, o) in self
            .waiting
            .iter()
            .enumerate()
            .take(self.admission_candidates())
        {
            if !self.windowed_stores_fit(o) || o.host_prefix.is_next() {
                return Some(false);
            }
            if !self.has_pages_to_admit(i) {
                none = Some(false);
                if self.may_be_passed(o) {
                    continue;
                }
                return none;
            }
            if !self.is_behind(o) {
                return Some(true);
            }
            if self.blocks_admission(o) {
                return Some(false);
            }
        }
        none
    }

    /// The oldest batch in flight ends the prompt of a request, and another batch is behind it.
    fn brings_a_first_token(&self) -> bool {
        let oldest = self.oldest();
        self.out.len() > 1 && self.ones.iter().flatten().any(|o| o.prompt_ended == oldest)
    }

    /// Prepares the next batch ([`Self::next`]) with its pages while the devices work, as if
    /// nothing changes until the oldest batch is over, and reserves pages for the first requests in
    /// line. So nothing of this is left to do before the launch.
    ///
    /// `without`: the end of the oldest batch brings no page for a request that lacks one, so the
    /// others go on without it until some request ends. Otherwise the batch is picked after the
    /// wait, which may bring the page.
    fn ahead(&mut self, h: &mut S, without: bool) -> Result<(), String> {
        self.next = None;
        let mut in_time = false;
        self.marks.lacks_none();
        // A first token goes to its client before the next launch, which would hold it up. The
        // batch behind this one is under way, so the devices do not wait for that launch.
        if self.brings_a_first_token() {
            return Ok(());
        }
        // A value that is not ready yet goes first, once there is room for a batch.
        if self.look_for_values(h) {
            return Ok(());
        }
        let _full = self.may_run(h, false, &mut in_time)?;
        // A request whose last step is in the oldest batch is over with it, and is in no later one.
        let oldest = self.oldest();
        let any_ends = self
            .ones
            .iter()
            .flatten()
            .any(|o| o.is_through() && o.last <= oldest);
        let plan = self.share(h, &mut in_time, false, true)?;
        // An end frees a request slot and pages, also that of a request that was over earlier and
        // has a part in this batch, but not of one that is in a later batch too.
        let comes_free = any_ends || self.departed.iter().any(|l| l.until <= oldest);
        // Requests in line get their slots before the next batch is picked, and draft tokens are
        // made from the tokens that come back. But one that waits for tokens that another request
        // still has to run gets no slot sooner, nor does one without room beside those that have a
        // slot: these do not hold the batch up.
        let waits = self.can_admit_first_waiting().is_some_and(|can| {
            comes_free && self.has_place() || can && self.can_admit_request(oldest)
        });
        // A request that lacks pages of the sliding-window store is served first when old pages of
        // others come back, which any batch can bring. Otherwise shorter pieces would pass a long
        // one forever.
        let short =
            self.missing_pages && (comes_free || !without || self.marks.lacks_windowed_pages());
        let suspected = self.ones.iter().flatten().any(|o| o.suspect);
        self.next = plan
            .filter(|_| !waits && !suspected && !short && self.passes.is_none())
            .map(|plan| self.or_greedy_twin(plan));
        // Only this thread fills a client's room, and the token in flight already has its place. So
        // a client with room for one more token now has it at the launch too, unless it leaves.
        if self.next.is_some() && !self.clients_read(h, false) {
            self.next = None;
        }
        if self.next.is_some() {
            self.makes_places(h);
        }
        for i in 0..self.waiting.len().min(AHEAD) {
            let (counted, input) = (self.waiting[i].counted, self.waiting[i].input);
            if !counted && !self.has_room(input) {
                return Ok(());
            }
            // Pages can only be given to a request in a slot. Until then they are only kept free.
            self.waiting[i].counted = true;
        }
        Ok(())
    }

    /// **Delivers the tokens of the last batch to their clients** and wakes them. `false`: some
    /// tokens could not be delivered yet.
    fn tell(&mut self, h: &mut S, clients: &Clients) -> bool {
        let all = h.deliver_tokens(&mut self.wakes);
        clients.wake_all(self.wakes.drain(..));
        all
    }

    /// The work after a launch, or without one if nothing could go: delivers the tokens of the
    /// batch before it, and gives back what ended requests held.
    fn behind(&mut self, h: &mut S, clients: &Clients) -> Result<(), String> {
        self.shown = self.tell(h, clients);
        let _woken = clients.wake_owed();
        self.release_ended(h)?;
        self.keep(h);
        self.gave_way = self.preempts(h, clients);
        self.count_windowed_pages(h);
        self.count_room(h);
        self.moves(h);
        self.index_prompts();
        Ok(())
    }

    /// Counts a batch that was prepared ahead and did not go for `why`; the next one is picked
    /// anew. `Err`: the session has stopped.
    fn did_not_go(&self, why: &BatchRefusedWire) -> Result<(), String> {
        match why {
            BatchRefusedWire::Stopped(why) => answer("a batch", Err(CallErrWire::Stopped(*why))),
            BatchRefusedWire::Refused(_) | BatchRefusedWire::InvalidStepCounts => {
                self.events.refused(&no_go(why));
                Ok(())
            }
            // This is no refusal, and the engine was not asked: since the batch was prepared, one
            // part can no longer make its steps. Its request ended during the wait, for example by
            // a faulty token, or its client has no more room, or its draft tokens do not fit behind
            // the token that came. If the part still cannot run when the next batch is picked,
            // [`Self::go`] ends its request.
            //
            // `Busy` is none either: the batch that was waited for is over by the next iteration.
            BatchRefusedWire::RequestCannotStep(_) | BatchRefusedWire::Busy => {
                self.events.put_off(&no_go(why));
                Ok(())
            }
        }
    }
}

impl<S: BatchExecutor> BatchScheduler<S> {
    /// Runs one scheduling iteration (`Scheduler::schedule`).
    fn schedule_iteration(
        &mut self,
        h: &mut S,
        clients: &Clients,
        new: Vec<StepIdWire>,
        gone: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        self.open(h)?;
        self.transfers.moved = false;
        for root in new {
            self.come(h, clients, root)?;
        }
        // A request that came to an end already left its slot when its last token was judged. This
        // is for the others.
        for q in gone {
            self.left(h, *q);
        }
        let mut quiet = None;
        if self.out.len() < self.knobs.depth {
            self.assign_request_slots(h, clients)?;
            quiet = self.go(h, clients)?;
            if quiet.is_none() {
                self.behind(h, clients)?;
                return Ok(NextIteration::Now);
            }
        }
        if !self.out.is_empty() {
            self.read_oldest_batch(h, clients)?;
            return Ok(NextIteration::Now);
        }
        self.behind(h, clients)?;
        if self.nobody() {
            // The session has to release the last step of requests that left before anything else,
            // since the loop may sleep after this iteration.
            self.on(h, clients)?;
        }
        // A request was preempted or turned out not to be preemptible, so something changed in this
        // iteration. Each request does so once, so this comes to an end.
        if std::mem::take(&mut self.gave_way) {
            self.idle = 0;
            return Ok(NextIteration::Now);
        }
        // A request that lacked a page which only the prefix cache has goes on at once, whatever
        // keeps the others.
        if self.makes_room(h) && self.idle < IDLE {
            self.idle += 1;
            return Ok(NextIteration::Now);
        }
        if let Some(next) = self.between_moves().filter(|_| self.shown) {
            self.idle = 0;
            return Ok(next);
        }
        match quiet {
            // A client held its list just then. It is asked again before this thread sleeps for
            // good, and holds up no other request.
            _ if !self.shown => {
                self.stands(h, clients);
                return Ok(NextIteration::After(CLIENT_READ_SLEEP));
            }
            Some(Quiet::Clients) => {
                self.idle = 0;
                self.stands(h, clients);
                return Ok(NextIteration::After(CLIENT_READ_SLEEP));
            }
            _ if self.nobody() => {}
            _ => self.stuck(h, clients),
        }
        Ok(NextIteration::Now)
    }
}

impl<S: BatchExecutor> Scheduler<S> for BatchScheduler<S> {
    fn schedule(
        &mut self,
        h: &mut S,
        clients: &Clients,
        new: Vec<StepIdWire>,
        gone: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        let next = self.schedule_iteration(h, clients, new, gone);
        if next.is_err() {
            self.drop_failed_transfers();
        }
        next
    }

    fn may_have_in_flight_work(&self) -> bool {
        !self.out.is_empty()
    }

    fn has_unfinished_copies(&mut self, h: &mut S) -> bool {
        self.asks_for_ends(h)
    }

    fn counts(&self) -> Option<Arc<SchedulerMetrics>> {
        Some(self.events.counts())
    }

    fn has(&self) -> Option<usize> {
        Some(self.waiting.len() + self.ones.iter().flatten().count())
    }

    fn has_one(&self, q: ReqIdWire) -> bool {
        self.waiting.iter().any(|o| o.req == q) || self.ones.iter().flatten().any(|o| o.req == q)
    }

    fn begun(&mut self) -> Option<Vec<ReqIdWire>> {
        Some(std::mem::take(&mut self.begun))
    }
}
