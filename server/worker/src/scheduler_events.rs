//! **What a [`BatchScheduler`](crate::BatchScheduler) reports**: to its [`RecordLog`], to the
//! clients through [`CachedPromptTokens`], and in its [`SchedulerMetrics`]. It stands apart from
//! `batch_scheduler.rs`, so that the scheduler only says what happened and keeps no logging or
//! reporting state.
use crate::cached::{CachedPromptTokens, First, DraftCounts, UnreportedTokens};
use crate::counts::SchedulerMetrics;
use crate::record_log::RecordLog;
use crate::HowMade;
use coral_server_scheduling_policy::Portion;
use coral_runtime_requests::{InvocationIdWire, PlanLimits, ReqIdWire};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Sender;
use std::sync::Arc;

/// One request's part of a batch, for [`SchedulerEvents::went`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchedRequestWent {
    /// The request's number.
    pub(crate) req: u64,
    /// The position of the first prompt token that it ran, or `None` if it continued from a
    /// generated token (`w` in the record log).
    pub(crate) input: Option<u32>,
    /// How many steps it ran, at least 1.
    pub(crate) steps: u32,
}

impl BatchedRequestWent {
    /// The part of request `req` that runs `take` steps from position `pos`, with a prompt of
    /// `prompt` tokens. `None` if `take` is 0: the request was left out.
    pub(crate) fn of(req: ReqIdWire, pos: u32, prompt: u32, take: u32) -> Option<Self> {
        (take > 0).then(|| BatchedRequestWent {
            req: req.number,
            input: (pos < prompt).then_some(pos),
            steps: take,
        })
    }
}

/// The record log, the cached prompt token reports and the counters of one
/// [`BatchScheduler`](crate::BatchScheduler).
pub(crate) struct SchedulerEvents {
    counts: Arc<SchedulerMetrics>,
    log: Option<RecordLog>,
    cached: Option<CachedPromptTokens>,
    /// Admitted requests that no batch has run yet, so it is not known how many of their prompt
    /// tokens the cache had. Each has the length of its prompt, and the report that it still owes,
    /// if clients are told.
    unreported: HashMap<u64, (u32, Option<UnreportedTokens>)>,
    /// Sends each tracked request's client the number of draft tokens submitted in each of its
    /// steps.
    draft_counts: HashMap<u64, Sender<u32>>,
}

impl SchedulerEvents {
    /// Zero counters and no log, for a pool of `pages` pages, one of `behind` sliding-window pages,
    /// and these plans.
    pub(crate) fn new(pages: u32, behind: u32, plans: &[Option<PlanLimits>]) -> Self {
        let counts = Arc::new(SchedulerMetrics::of(pages, behind, plans));
        SchedulerEvents {
            counts,
            log: None,
            cached: None,
            unreported: HashMap::new(),
            draft_counts: HashMap::new(),
        }
    }

    /// Writes the scheduler's lines to `log`.
    pub(crate) fn with_record_log(mut self, log: RecordLog) -> Self {
        self.log = Some(log);
        self
    }

    /// Reports to `cached` how many prompt tokens of each request were cached, with the request's
    /// first accepted batch.
    pub(crate) fn with_cached_prompt_tokens(mut self, cached: CachedPromptTokens) -> Self {
        self.cached = Some(cached);
        self
    }

    /// Enables the draft metrics, for at most `most` draft tokens in one step. `Err`: the counters
    /// are already shared.
    pub(crate) fn enable_draft_metrics(&mut self, most: u32) -> Result<(), String> {
        let counts = Arc::get_mut(&mut self.counts)
            .ok_or("the counts were given away before speculative decoding was enabled")?;
        counts.configure_draft_width(most);
        Ok(())
    }

    /// Counts the batches of these plans, of which the scheduler heard later, by their sizes too:
    /// those that read an auxiliary input, and greedy twins. `Err`: the counters are already
    /// shared.
    pub(crate) fn count_more_plans(&mut self, plans: &[Option<PlanLimits>]) -> Result<(), String> {
        let counts = Arc::get_mut(&mut self.counts)
            .ok_or("the counts were given away before all plans were told")?;
        counts.step_sums.read_values(plans);
        Ok(())
    }

    /// The counters, for [`Scheduler::counts`](crate::Scheduler::counts).
    pub(crate) fn counts(&self) -> Arc<SchedulerMetrics> {
        Arc::clone(&self.counts)
    }

    /// Request `req` was admitted with `prompt` prompt tokens. Must be called for every admitted
    /// request, also for one that is rejected right after (`fits_whole_pool`).
    pub(crate) fn let_in(&mut self, req: ReqIdWire, prompt: u32) {
        if let Some(log) = &self.log {
            log.let_in(req.number, prompt);
        }
        let owes = self.cached.as_ref().map(|c| c.owes(req.number));
        let _old = self.unreported.insert(req.number, (prompt, owes));
    }

    /// Batch `invocation` of plan `plan` was sent, with the parts `requests` in the order of the
    /// batch. Must be called before the requests' positions advance.
    pub(crate) fn went(
        &mut self,
        invocation: InvocationIdWire,
        plan: u32,
        requests: impl IntoIterator<Item = BatchedRequestWent>,
    ) {
        self.counts.sent.fetch_add(1, Ordering::Relaxed);
        let speculative_decoding = self.counts.uses_speculative_decoding();
        if self.log.is_none() && self.unreported.is_empty() && !speculative_decoding {
            return;
        }
        let mut parts = Vec::new();
        for r in requests {
            if r.steps == 0 {
                continue;
            }
            // Its prompt is counted here, with what of it was found: one that is refused, or whose
            // client leaves, before a batch runs it is in neither number.
            if let Some((prompt, unreported)) = self.unreported.remove(&r.req) {
                self.counts
                    .prompt_tokens
                    .fetch_add(u64::from(prompt), Ordering::Relaxed);
                let cached = r.input.unwrap_or(0);
                if cached > 0 {
                    self.counts
                        .cached_prompt_tokens
                        .fetch_add(u64::from(cached), Ordering::Relaxed);
                }
                if let Some(u) = unreported {
                    let draft_counts = speculative_decoding.then(|| {
                        let (says, draft_counts) = DraftCounts::new();
                        self.draft_counts.insert(r.req, says);
                        draft_counts
                    });
                    u.say(First {
                        tokens: cached,
                        draft_counts,
                    });
                }
            }
            // Every step after the first one of a decoding request takes one draft token.
            if speculative_decoding && r.input.is_none() {
                self.counts.record_submitted_drafts(r.steps - 1);
                // The client may be gone.
                self.draft_counts
                    .get(&r.req)
                    .into_iter()
                    .for_each(|t| _ = t.send(r.steps - 1));
            }
            if self.log.is_some() {
                parts.push(Portion {
                    id: r.req,
                    steps: r.steps,
                    input: r.input,
                    request_slot: 0,
                    pages: 0,
                });
            }
        }
        if let Some(log) = &self.log {
            log.sent(invocation, plan, &parts);
        }
    }

    /// The record log, if there is one.
    pub(crate) fn record_log(&self) -> Option<&RecordLog> {
        self.log.as_ref()
    }

    /// The wait for batch `invocation` has ended. Must be called before the next batch is noted.
    pub(crate) fn back(&self, invocation: InvocationIdWire) {
        if let Some(log) = &self.log {
            log.back(invocation);
        }
    }

    /// Request `req` ended or its client left. If no batch ran for it, its client is told so by
    /// the [`CachedPromptTokens`].
    pub(crate) fn dropped(&mut self, req: ReqIdWire) {
        let _unreported = self.unreported.remove(&req.number);
        let _tried = self.draft_counts.remove(&req.number);
    }

    /// The part of `req` in `invocation` ran for nothing: the request was over before its output
    /// came.
    pub(crate) fn dropped_batched_request(
        &self,
        invocation: Option<InvocationIdWire>,
        req: ReqIdWire,
    ) {
        if let Some(log) = &self.log {
            log.dropped(invocation, req.number);
        }
    }

    /// The batch that was just sent was made in the way `how`.
    pub(crate) fn made(&self, how: HowMade) {
        self.counts.made.add(how);
    }

    /// The batch that was just sent has draft tokens, and no batch without any had been timed.
    pub(crate) fn unpriced_drafts(&self) {
        self.counts.unpriced_drafts.fetch_add(1, Ordering::Relaxed);
    }

    /// A prompt's recurrent state was not kept, since no place was free.
    pub(crate) fn state_not_kept(&self) {
        self.counts.states_not_kept.fetch_add(1, Ordering::Relaxed);
    }

    /// `all` is how many kept states lost their place without a copy in host memory since the
    /// start.
    pub(crate) fn states_evicted_without_offload(&self, all: u64) {
        self.counts
            .states_evicted_without_offload
            .store(all, Ordering::Relaxed);
    }

    /// A request found cached pages for `tokens` of its prompt tokens with no recurrent state
    /// behind them, so it runs them again.
    pub(crate) fn found_without_state(&self, tokens: u32) {
        self.counts
            .tokens_without_state
            .fetch_add(u64::from(tokens), Ordering::Relaxed);
    }

    /// A record with draft tokens wanted `places` for states beyond those set aside for it, and
    /// `drafts` of its draft tokens found none. `without_page` more had no page.
    pub(crate) fn places_for_drafts(&self, places: u32, drafts: u32, without_page: u32) {
        self.counts
            .drafts_without_page
            .fetch_add(without_page.into(), Ordering::Relaxed);
        self.counts
            .state_places_wanted
            .fetch_add(places.into(), Ordering::Relaxed);
        self.counts
            .drafts_without_place
            .fetch_add(drafts.into(), Ordering::Relaxed);
    }

    /// The draft pass after a batch proposes nothing for one of its requests, which lacks the page
    /// that the pass would write into.
    pub(crate) fn not_drafted_without_page(&self) {
        self.counts
            .undrafted_without_page
            .fetch_add(1, Ordering::Relaxed);
    }

    /// So many requests keep no more recurrent states, since no valid draft pass followed one of
    /// their batches.
    pub(crate) fn states_ended_without_pass(&self, requests: usize) {
        self.counts
            .states_ended_without_pass
            .fetch_add(requests as u64, Ordering::Relaxed);
    }

    /// A request could not take part in a batch, or a batch could not go, for `why` (such as
    /// `"ClientsFull"` or `"NoPage"`).
    pub(crate) fn put_off(&self, why: &str) {
        self.counts.put_off.add(why.into());
    }

    /// `times` is how often a client held its token list when the session tried for it, since the
    /// session was opened.
    pub(crate) fn lists_busy(&self, times: u64) {
        self.counts.lists_busy.store(times, Ordering::Relaxed);
    }

    /// How often the session lost the text of a request, since it was opened.
    pub(crate) fn texts_lost(&self, times: u64) {
        self.counts.texts_lost.store(times, Ordering::Relaxed);
    }

    /// The batch that was just sent went by a plan for greedy requests alone.
    pub(crate) fn by_greedy_plan(&self) {
        self.counts.by_greedy_plans.fetch_add(1, Ordering::Relaxed);
    }

    /// At a try to send a batch, a request that had begun was left out until others free pages.
    pub(crate) fn short(&self) {
        self.counts
            .batches_short_of_pages
            .fetch_add(1, Ordering::Relaxed);
    }

    /// `req` was preempted because pages were short, and comes back later. `invocation` is the last
    /// one with a part of it.
    pub(crate) fn preempt(&self, invocation: Option<InvocationIdWire>, req: ReqIdWire) {
        self.counts.preemptions.fetch_add(1, Ordering::Relaxed);
        if let Some(log) = &self.log {
            log.preempt(invocation, req.number);
        }
    }

    /// The session refused a batch for `why`.
    pub(crate) fn refused(&self, why: &str) {
        self.counts.refused.add(why.into());
    }

    /// A draft pass was sent (`None`), or failed for the reason `refused`.
    pub(crate) fn record_draft_pass(&self, refused: Option<String>) {
        match refused {
            Some(why) => self.counts.passes_refused.add(why),
            None => _ = self.counts.passes.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// No draft pass followed a batch, since none of its requests had room for a draft token.
    pub(crate) fn record_no_draft_pass(&self) {
        self.counts
            .passes_for_nobody
            .fetch_add(1, Ordering::Relaxed);
    }

    /// A batch that was refused for `why` is submitted again without its draft tokens.
    pub(crate) fn record_retry_without_drafts(&self, why: &str) {
        self.counts.retried_without_drafts.add(why.into());
    }

    /// The output of a draft pass was invalid for one request.
    pub(crate) fn record_invalid_draft_row(&self) {
        self.counts
            .invalid_draft_positions
            .fetch_add(1, Ordering::Relaxed);
    }

    /// A request was ended because it could not be served, for example because the whole pool is
    /// too small for it (`fits_whole_pool`).
    pub(crate) fn unserved(&self) {
        self.counts.unserved.fetch_add(1, Ordering::Relaxed);
    }

    /// One that came long after this request got a request slot before it, and its client is told
    /// that the server is busy.
    pub(crate) fn refused_as_busy(&self) {
        self.counts.refused_as_busy.fetch_add(1, Ordering::Relaxed);
    }

    /// The microseconds of a batch of each prompt class that was timed, each with the class's
    /// number of steps.
    pub(crate) fn step_us(&self, all: impl Iterator<Item = (u64, u64)>) {
        self.counts
            .step_us
            .are(all.map(|(steps, us)| (steps.to_string(), us)));
    }

    /// A batch of `plan` is over. It took `ns` nanoseconds, ran `prompt` prompt tokens and gave
    /// tokens to `answers` requests.
    pub(crate) fn step_over(&self, plan: u32, ns: u64, prompt: u64, answers: u64) {
        self.counts.step_sums.over(plan, ns, prompt, answers);
    }

    /// A batch that computed an auxiliary input of a request is over, after `ns` nanoseconds.
    pub(crate) fn value_over(&self, ns: u64) {
        self.counts.step_sums.value_over(ns);
    }

    /// The prefix cache evicted `pages` because others were short of them.
    pub(crate) fn pages_evicted(&self, pages: usize) {
        self.counts
            .evicted
            .fetch_add(pages as u64, Ordering::Relaxed);
    }

    /// A copy to host memory with this many pages and states is over.
    pub(crate) fn offload_is_over(&self, pages: u32, recurrent_states: u32) {
        self.counts
            .pages_offloaded
            .fetch_add(u64::from(pages), Ordering::Relaxed);
        self.counts
            .states_offloaded
            .fetch_add(u64::from(recurrent_states), Ordering::Relaxed);
    }

    /// A copy was submitted, and its direction has `pages` pages in flight with it. `behind`: it
    /// was submitted after a launch or while requests go on. If not, nothing ran, and the next
    /// launch may have waited for the submission.
    pub(crate) fn copy_submitted(&self, behind: bool, pages: u32) {
        self.counts
            .max_copy_pages_in_flight
            .fetch_max(u64::from(pages), Ordering::Relaxed);
        let n = if behind {
            &self.counts.copies_after_launch
        } else {
            &self.counts.copies_alone
        };
        n.fetch_add(1, Ordering::Relaxed);
    }

    /// After a launch, with a request waiting, `pages` pages were submitted for restore. `none`
    /// says why, if that is 0.
    pub(crate) fn restored_behind_launch(&self, pages: u32, none: &str) {
        let of = match pages {
            0 => none,
            1..64 => "1",
            64..256 => "64",
            _ => "256",
        };
        self.counts.restores_by_launch.add(of.into());
    }

    /// What a page costs this thread and the GPU, in nanoseconds, by the last measurements.
    pub(crate) fn page_costs(&self, (thread, gpu): (u64, u64)) {
        self.counts.page_thread_ns.store(thread, Ordering::Relaxed);
        self.counts.page_gpu_ns.store(gpu, Ordering::Relaxed);
    }

    /// A request had a slot while `launches` batches were sent before its copies were over.
    pub(crate) fn waited(&self, launches: u64) {
        self.counts
            .waited_most
            .fetch_max(launches, Ordering::Relaxed);
    }

    /// The session stopped with `copies` in flight.
    pub(crate) fn copies_failed(&self, copies: u32) {
        self.counts
            .copies_failed
            .fetch_add(u64::from(copies), Ordering::Relaxed);
    }

    /// The session was asked which copies are over.
    pub(crate) fn asked_for_ends(&self) {
        self.counts.ends_asked.fetch_add(1, Ordering::Relaxed);
    }

    /// A copy from host memory with this many pages and states is over.
    pub(crate) fn restore_is_over(&self, pages: u32, recurrent_states: u32) {
        self.counts
            .pages_restored
            .fetch_add(u64::from(pages), Ordering::Relaxed);
        self.counts
            .states_back
            .fetch_add(u64::from(recurrent_states), Ordering::Relaxed);
    }

    /// Requests held `pages` pages when a batch was sent. The most is kept.
    pub(crate) fn held_most(&self, pages: u32) {
        self.counts
            .held_most
            .fetch_max(u64::from(pages), Ordering::Relaxed);
    }

    /// The pages that are empty now, those that no request holds, and the sliding-window pages left
    /// for waiting requests.
    pub(crate) fn room(&self, [empty, free, behind]: [u64; 3]) {
        let c = &self.counts;
        for (now, n) in [
            (&c.empty_now, empty),
            (&c.free_now, free),
            (&c.behind_free_now, behind),
        ] {
            now.store(n, Ordering::Relaxed);
        }
    }

    /// A batch was sent while the first waiting request had no slot because it lacked `what`.
    pub(crate) fn first_lacks(&self, what: &str) {
        self.counts.first_lacks.add(what.into());
    }

    /// `taken` pages of the sliding-window store are in use now, and `left` more were returned by
    /// running requests.
    pub(crate) fn behind(&self, taken: u32, left: u32) {
        self.counts
            .window_pages_most
            .fetch_max(u64::from(taken), Ordering::Relaxed);
        self.counts
            .window_pages_freed
            .fetch_add(u64::from(left), Ordering::Relaxed);
    }
}

#[cfg(test)]
#[path = "scheduler_events_tests.rs"]
mod tests;
