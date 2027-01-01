//! **The counters of a served engine** ([`EngineCounts`]). `/metrics` reports them while it serves,
//! some under the frontend's own names, and the server's closing line has all of them under the
//! names given here. They say what the scheduler and the server saw; no proof is about them.
use crate::session_handle::SessionHandle;
use crate::HowMade;
use crate::shared::Shared;
use coral_frontend_traits::EngineCount;
use coral_runtime_requests::PlanLimits;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

/// Counts by a reason that is known only when it happens. The engine's thread counts, and whoever
/// asks for `/metrics` reads; neither waits long for the other. The count of a reason is the sum of
/// two halves. Readers take turns and hold one half at a time, so the other half is free to count
/// in.
#[derive(Debug, Default)]
pub struct ByWhy {
    halves: [Shared<BTreeMap<String, u64>>; 2],
    /// Held by the reader whose turn it is.
    reads: Shared<()>,
}

impl ByWhy {
    /// Counts `why` once more.
    pub(crate) fn add(&self, why: String) {
        // Both halves can be locked only for a moment, while a reader goes from one to the other,
        // or if another thread counts here too.
        if let Some(mut half) = self.halves.iter().cycle().find_map(Shared::soon) {
            *half.entry(why).or_default() += 1;
        }
    }

    /// Replaces all numbers by these, each with its reason. If a reader holds them just now,
    /// nothing changes: each call gives every number anew, so the next one makes up for it.
    pub(crate) fn are(&self, all: impl Iterator<Item = (String, u64)>) {
        if let Some(mut half) = self.halves[0].soon() {
            *half = all.collect();
        }
    }

    /// One count called `name` for each reason, in the order of the reasons. If there is none, a
    /// single 0 without a reason.
    fn list(&self, name: &'static str, help: &'static str) -> Vec<EngineCount> {
        let reading = self.reads.wait_for();
        let mut all = BTreeMap::<String, u64>::new();
        for half in &self.halves {
            let half = half.wait_for().clone();
            half.into_iter()
                .for_each(|(why, n)| *all.entry(why).or_default() += n);
        }
        drop(reading);
        if all.is_empty() {
            return vec![one(name, help, 0)];
        }
        all.into_iter()
            .map(|(why, n)| EngineCount {
                why: Some(why),
                ..one(name, help, n)
            })
            .collect()
    }
}

/// How the batch scheduler's batches were made ([`HowMade`]).
/// Batches that compute an auxiliary input are not counted here. This is counted at each launch, so
/// it allocates no text and takes no lock.
#[derive(Debug, Default)]
pub struct ByMade([AtomicU64; HOWS.len()]);

/// Every way, in the order of [`ByMade`].
const HOWS: [HowMade; 6] = [
    HowMade::Closed,
    HowMade::AnewPlan,
    HowMade::AnewValue,
    HowMade::AnewBlock,
    HowMade::Looked,
    HowMade::Never,
];

impl ByMade {
    pub(crate) fn add(&self, how: HowMade) {
        let all = HOWS.iter().zip(&self.0);
        all.filter(|(h, _)| **h == how)
            .for_each(|(_, n)| _ = n.fetch_add(1, Ordering::Relaxed));
    }

    /// How many batches were made in the way `how`.
    pub fn of(&self, how: HowMade) -> u64 {
        HOWS.iter()
            .zip(&self.0)
            .filter(|(h, _)| **h == how)
            .map(|(_, n)| n.load(Ordering::Relaxed))
            .sum()
    }

    /// One count called `name` for each way that some batch was made in. If there is none, a
    /// single 0 without a reason.
    fn list(&self, name: &'static str, help: &'static str) -> Vec<EngineCount> {
        let some = HOWS
            .iter()
            .zip(&self.0)
            .map(|(h, n)| (h, n.load(Ordering::Relaxed)))
            .filter(|(_, n)| *n > 0);
        let all: Vec<_> = some
            .map(|(h, n)| EngineCount {
                why: Some(format!("{h:?}")),
                ..one(name, help, n)
            })
            .collect();
        if all.is_empty() {
            vec![one(name, help, 0)]
        } else {
            all
        }
    }
}

/// Totals over the batches of one kind: how many there were, their nanoseconds, the prompt tokens
/// that they ran, and the requests that got tokens from them.
#[derive(Debug, Default)]
struct Sums([AtomicU64; 4]);

impl Sums {
    fn add(&self, of: [u64; 4]) {
        self.0
            .iter()
            .zip(of)
            .for_each(|(sum, n)| _ = sum.fetch_add(n, Ordering::Relaxed));
    }

    /// The same four totals, with the time in microseconds.
    fn now(&self) -> [u64; 4] {
        let [batches, ns, prompt, answers] =
            [0, 1, 2, 3].map(|i| self.0[i].load(Ordering::Relaxed));
        [batches, ns / 1_000, prompt, answers]
    }
}

/// **Totals over the batches of each plan size.** A batch's time runs from its launch, or from the
/// end of the batch before it if that is later, to its own end. All entries are made before the
/// first batch, so counting takes no lock and allocates no text. The mean over any period is the
/// quotient of two differences.
#[derive(Debug, Default)]
pub struct StepSums {
    /// By plan number: the size as `<requests>x<steps>`, and the totals. `None`: the plan runs no
    /// tokens.
    plans: Vec<Option<(String, Sums)>>,
    /// Totals over the batches that compute an auxiliary input of a request, such as a picture.
    values: Sums,
}

impl StepSums {
    /// Zero totals for these plans.
    fn of(plans: &[Option<PlanLimits>]) -> Self {
        let one = |p: &Option<PlanLimits>| {
            p.as_ref().map(|p| {
                (
                    format!("{}x{}", p.max_requests, p.max_steps),
                    Sums::default(),
                )
            })
        };
        StepSums {
            plans: plans.iter().map(one).collect(),
            values: Sums::default(),
        }
    }

    /// Adds the plans whose batches read an auxiliary input, by the same plan numbers. An entry of
    /// `None` leaves that plan as it is; any other replaces the plan's totals by zeros, so this
    /// must be called before the first batch.
    pub(crate) fn read_values(&mut self, plans: &[Option<PlanLimits>]) {
        if self.plans.len() < plans.len() {
            self.plans.resize_with(plans.len(), || None);
        }
        let new = StepSums::of(plans).plans;
        self.plans
            .iter_mut()
            .zip(new)
            .filter(|(_, new)| new.is_some())
            .for_each(|(one, new)| *one = new);
    }

    /// Counts a finished batch of `plan` that took `ns` nanoseconds, ran `prompt` prompt tokens
    /// and gave tokens to `answers` requests.
    pub(crate) fn over(&self, plan: u32, ns: u64, prompt: u64, answers: u64) {
        if let Some((_, sums)) = self.plans.get(plan as usize).and_then(Option::as_ref) {
            sums.add([1, ns, prompt, answers]);
        }
    }

    /// Counts a finished batch that computed an auxiliary input in `ns` nanoseconds.
    pub(crate) fn value_over(&self, ns: u64) {
        self.values.add([1, ns, 0, 0]);
    }

    /// The four totals of each size that had a batch, ordered by name. Plans of the same size are
    /// added up.
    pub fn now(&self) -> BTreeMap<&str, [u64; 4]> {
        let mut all = BTreeMap::<&str, [u64; 4]>::new();
        let plans = self
            .plans
            .iter()
            .flatten()
            .map(|(size, sums)| (size.as_str(), sums.now()));
        for (size, sums) in plans
            .chain([(PICTURE, self.values.now())])
            .filter(|(_, sums)| sums[0] > 0)
        {
            all.entry(size)
                .or_default()
                .iter_mut()
                .zip(sums)
                .for_each(|(sum, n)| *sum += n);
        }
        all
    }

    fn list(&self) -> Vec<EngineCount> {
        let all = self.now();
        let mut list = vec![];
        for (i, (name, help)) in SUMS.iter().enumerate() {
            list.extend(all.iter().map(|(size, n)| EngineCount {
                why: Some((*size).into()),
                ..one(name, help, n[i])
            }));
            if all.is_empty() {
                list.push(one(name, help, 0));
            }
        }
        list
    }
}

/// The label of the batches that compute an auxiliary input.
const PICTURE: &str = "picture";

/// The counters of [`StepSums`], in the order of [`Sums`].
const SUMS: [(&str, &str); 4] = [
    ("plan_executions_by_size", "Plan executions that are over, by plan size: requests x steps, or picture."),
    (
        "plan_execution_us_by_size",
        "Microseconds of those plan executions, from the end of the one before or the start of their own submission.",
    ),
    ("prefill_tokens_by_size", "Prompt tokens that those plan executions ran."),
    (
        "decode_requests_by_size",
        "Requests that got tokens by those plan executions. Accepted draft tokens are not counted here.",
    ),
];

/// The count `name`, without a reason.
pub(crate) fn one(name: &'static str, help: &'static str, value: u64) -> EngineCount {
    EngineCount {
        name,
        help,
        label: "why",
        why: None,
        value,
    }
}

/// The scheduler's counters, for `/metrics`, the closing line and tests.
#[derive(Debug, Default)]
pub struct SchedulerMetrics {
    /// Batches that the session accepted.
    pub sent: AtomicU64,
    /// How each of them was made, except those that compute an auxiliary input: finished right
    /// after the wait for the batch before it, or built again then. If many were built again, the
    /// devices wait longer than they have to.
    pub made: ByMade,
    /// Recurrent states of prompts that were not kept because no place was free. Later requests
    /// with the same beginning run those tokens again.
    pub states_not_kept: AtomicU64,
    /// Kept states that lost their place to others and had no copy in host memory. A request that
    /// would continue from one runs its tokens again.
    pub states_evicted_without_offload: AtomicU64,
    /// Prompt tokens that ran again although their pages were cached, on the GPU or in host memory,
    /// because no state behind them was. Tokens before a state in host memory that could not be
    /// restored for want of room are not counted.
    pub tokens_without_state: AtomicU64,
    /// Requests that keep no more recurrent states, since no valid draft pass followed one of their
    /// batches: it was refused, no request had room for a draft token, or the request continued
    /// from other tokens than the pass was given. Each request is counted once, so one missing pass
    /// can count all requests of its batch.
    pub states_ended_without_pass: AtomicU64,
    /// Places for states that batches with draft tokens wanted beyond those that are set aside.
    pub state_places_wanted: AtomicU64,
    /// Draft tokens that did not run because no such place was free, nor held by a state that is in
    /// host memory too.
    pub drafts_without_place: AtomicU64,
    /// Draft tokens that did not run because their request lacked the page that they reach into. It
    /// had the one for its next token, so its batch is not counted as short of pages.
    pub drafts_without_page: AtomicU64,
    /// How often a request got no draft tokens because it lacked the page that the draft pass after
    /// its batch would have written into. None was proposed, so none is in `drafts_without_page`.
    pub undrafted_without_page: AtomicU64,
    /// Batches that the session refused, by reason, also those that went at a later try. Refused
    /// batches with draft tokens are counted in `retried_without_drafts` instead. `RowNotReady`: a
    /// request slot did not take its part of a batch that was picked for the current slots, and
    /// its request was ended.
    pub refused: ByWhy,
    /// Refused target batches retried without draft tokens, grouped by refusal reason.
    pub retried_without_drafts: ByWhy,
    /// Draft-model passes accepted by the session.
    pub passes: AtomicU64,
    /// Draft passes that failed, by reason: the session refused them, they did not fit their plan's
    /// buffer, or they left no output (these are in `passes` too). Their requests continue without
    /// draft tokens.
    pub passes_refused: ByWhy,
    /// Batches that no draft pass followed because no request had room for a draft token, for
    /// example when pages are short. The draft model then lacks these positions, so later draft
    /// tokens of these requests may be worse.
    pub passes_for_nobody: AtomicU64,
    /// Requests in draft passes whose output was invalid, for example because of a number that is
    /// not finite; a request counts once for each such pass. If the request goes on, its pages
    /// leave the prefix cache.
    pub invalid_draft_positions: AtomicU64,
    /// Request decode steps that submitted draft tokens for verification.
    pub drafts: AtomicU64,
    /// Draft tokens submitted for verification.
    pub submitted_drafts: AtomicU64,
    /// Batches with draft tokens that were sent before any batch without them had been timed, so
    /// the draft tokens were taken for free. If there are many, draft tokens are chosen blindly and
    /// may cost more time than they save.
    pub unpriced_drafts: AtomicU64,
    /// Accepted draft tokens in output read by clients, indexed by draft position.
    /// Empty when speculative decoding is disabled.
    pub accepted_drafts_read: Box<[AtomicU64]>,
    /// How often a request could not take part in a batch, or a batch could not go, by reason.
    /// `NoPage`: the pool had no page. `ClientsFull`: a client had no room for more output.
    /// `RowNotReady`: the batch was made ahead, and since then a request in it ended, its client
    /// ran out of room, or its draft tokens no longer fit; the batch is then picked anew.
    pub put_off: ByWhy,
    /// How often a client held its token list when the session tried for it
    /// ([`coral_runtime_executor::Executor::lists_busy`]). Its tokens waited then, and its room was
    /// taken from the last look. So up to this many of the `ClientsFull` counts may be for clients
    /// that do read.
    pub lists_busy: AtomicU64,
    /// How often a request went on without its tokens being known to the session
    /// ([`coral_runtime_executor::BatchExecutor::texts_lost`]). No later page of it is reused. 0 is
    /// what to expect.
    pub texts_lost: AtomicU64,
    /// The batches that went by a plan for greedy requests alone
    /// ([`BatchScheduler::with_greedy_twins`](crate::BatchScheduler::with_greedy_twins)). They are
    /// in `sent` too.
    pub by_greedy_plans: AtomicU64,
    /// Tries to send a batch, successful or not, in which a request that had begun was left out
    /// because it has to wait for others to free pages.
    pub batches_short_of_pages: AtomicU64,
    /// How often a request was preempted because pages were short: it left its request slot and
    /// came back later. Its client saw a pause.
    pub preemptions: AtomicU64,
    /// The most pages that requests held when a batch was sent. It leaves out pages that only the
    /// prefix cache holds, and pages of the sliding-window stores.
    pub held_most: AtomicU64,
    /// The pages in the pool, as the scheduler was told when it was made. It does not change.
    pub pool: AtomicU64,
    /// The most pages of the sliding-window store that were in use when a batch was sent: those
    /// that requests held, and those that had left a request and waited for the last batch that
    /// listed them.
    pub window_pages_most: AtomicU64,
    /// The pages in the pool of the sliding-window stores, 0 without such a store. It does not
    /// change.
    pub window_pool: AtomicU64,
    /// How many pages of the stores that keep all positions were empty when the last batch was
    /// sent: held by neither a request nor the prefix cache.
    pub empty_now: AtomicU64,
    /// How many of them no request held then: the empty ones, and those that the prefix cache can
    /// evict.
    pub free_now: AtomicU64,
    /// How many pages of the sliding-window stores were left then for waiting requests.
    pub behind_free_now: AtomicU64,
    /// Batches that were sent while the first waiting request lacked something, by what it lacked:
    /// a request slot, sliding-window pages, pages for its whole prompt, a copy from host memory or
    /// room for it, or the end of a prompt that it shares.
    pub first_lacks: ByWhy,
    /// Pages that running requests returned to the pool once their sliding window had moved past
    /// them.
    pub window_pages_freed: AtomicU64,
    /// Prompt tokens of the requests that a batch has run, each prompt whole from its first batch
    /// on. Those of a request that was refused while it waited are not among them.
    pub prompt_tokens: AtomicU64,
    /// Pages in the completed copies to host memory.
    pub pages_offloaded: AtomicU64,
    /// Recurrent states in the completed copies to host memory.
    pub states_offloaded: AtomicU64,
    /// Copies that were submitted right after a launch, while requests ran.
    pub copies_after_launch: AtomicU64,
    /// Copies that were submitted while no request ran. A request that came just then waited for
    /// the submission.
    pub copies_alone: AtomicU64,
    /// Copies in flight when the session stopped. Their pages and states count as copied nowhere.
    pub copies_failed: AtomicU64,
    /// The most batches that were sent between a request's getting a slot and the end of the copies
    /// that it waited for.
    pub waited_most: AtomicU64,
    /// The most pages in flight at once in one direction, to host memory or back.
    pub max_copy_pages_in_flight: AtomicU64,
    /// Launches while a request waited for a slot or for its pages: by how many pages were
    /// submitted for restore after each, or by why none was.
    pub restores_by_launch: ByWhy,
    /// The time that the scheduler's thread needs to submit the restore of one page, in
    /// nanoseconds, a running mean (`batch_scheduler::pace`). 0: not measured yet.
    pub page_thread_ns: AtomicU64,
    /// The time that the GPU needs to copy one page, in nanoseconds, where copies are measured
    /// (`batch_scheduler::pace`). 0: not measured yet.
    pub page_gpu_ns: AtomicU64,
    /// How often the session was asked which copies are over. It is asked only while a copy is in
    /// flight or a request slot waits for one.
    pub ends_asked: AtomicU64,
    /// Pages in the completed copies from host memory to the GPU.
    pub pages_restored: AtomicU64,
    /// Recurrent states in the completed copies from host memory to the GPU.
    pub states_back: AtomicU64,
    /// Prompt tokens that requests found in the prefix cache and did not run.
    pub cached_prompt_tokens: AtomicU64,
    /// Pages that the prefix cache evicted because others were short of them.
    pub evicted: AtomicU64,
    /// Requests that the scheduler ended because they could not be served. If it is not 0, standard
    /// error has a line for each that says why.
    pub unserved: AtomicU64,
    /// Requests that were told that the server is busy: they waited for a request slot, and one
    /// that came long after them got it (`coral_server_scheduling_policy::slot_line`).
    pub refused_as_busy: AtomicU64,
    /// Requests that the loop ended because the scheduler had lost them. If it is not 0, the server
    /// has a fault, and standard error has a line that names each request.
    pub lost: AtomicU64,
    /// The microseconds of a batch of each prompt class, by the class's number of steps.
    pub step_us: ByWhy,
    /// Totals over the batches of each plan size.
    pub step_sums: StepSums,
}

impl SchedulerMetrics {
    /// Zero counters, for a pool of `pages` pages, one of `behind` sliding-window pages, and these
    /// plans.
    pub(crate) fn of(pages: u32, behind: u32, plans: &[Option<PlanLimits>]) -> Self {
        let [pool, window_pool] = [pages, behind].map(|n| AtomicU64::new(n.into()));
        SchedulerMetrics {
            pool,
            window_pool,
            step_sums: StepSums::of(plans),
            ..Default::default()
        }
    }

    /// Enables speculative decoding with at most `most` draft tokens for a request in one step.
    pub(crate) fn configure_draft_width(&mut self, most: u32) {
        self.accepted_drafts_read = (0..most).map(|_| AtomicU64::new(0)).collect();
    }

    /// Whether this server uses speculative decoding.
    pub(crate) fn uses_speculative_decoding(&self) -> bool {
        !self.accepted_drafts_read.is_empty()
    }

    /// Records a request's decode step that submitted `n` draft tokens.
    pub(crate) fn record_submitted_drafts(&self, n: u32) {
        if n > 0 {
            self.drafts.fetch_add(1, Ordering::Relaxed);
            self.submitted_drafts.fetch_add(n.into(), Ordering::Relaxed);
        }
    }

    /// Counts `n` accepted draft tokens that a client read, one at each of the first `n` draft
    /// positions.
    pub(crate) fn record_accepted_drafts(&self, n: u32) {
        self.accepted_drafts_read
            .iter()
            .take(n as usize)
            .for_each(|x| _ = x.fetch_add(1, Ordering::Release));
    }

    /// The speculative decoding metrics, empty unless drafting is enabled. The frontend can map
    /// their names to vLLM metrics. Submitted draft tokens are counted by the scheduler, accepted
    /// ones when the client reads the output chunk. So accepted draft tokens in a chunk that no
    /// client reads are not counted, and one after a stop string can count here while the reply's
    /// usage reports it as refused.
    fn draft_metrics(&self) -> Vec<EngineCount> {
        if !self.uses_speculative_decoding() {
            return vec![];
        }
        // Clients count from the first position to the last. Reading in the opposite order means
        // that no position shows more than one before it.
        let mut accepted_by_position: Vec<u64> = self
            .accepted_drafts_read
            .iter()
            .rev()
            .map(|x| x.load(Ordering::Acquire))
            .collect();
        accepted_by_position.reverse();
        let mut all = vec![
            one(
                "draft_steps",
                "Steps of a request that took draft tokens as input.",
                self.drafts.load(Ordering::Relaxed),
            ),
            one(
                "draft_tokens_submitted",
                "Draft tokens submitted in those steps.",
                self.submitted_drafts.load(Ordering::Relaxed),
            ),
            one(
                "batches_with_unpriced_drafts",
                "Plan executions with draft tokens chosen by their worth while no time of one without any was known.",
                self.unpriced_drafts.load(Ordering::Relaxed),
            ),
            one(
                "draft_tokens_accepted",
                "Accepted draft tokens in the output that clients read.",
                accepted_by_position.iter().sum(),
            ),
        ];
        const BY_PLACE: &str = "draft_tokens_accepted_at";
        all.extend(
            accepted_by_position
                .iter()
                .enumerate()
                .map(|(i, n)| EngineCount {
                    label: "position",
                    why: Some(i.to_string()),
                    ..one(
                        BY_PLACE,
                        "Accepted draft tokens that clients read, by draft position.",
                        *n,
                    )
                }),
        );
        all
    }

    /// Every count by its name.
    pub fn list(&self) -> Vec<EngineCount> {
        let n = |name, help, x: &AtomicU64| one(name, help, x.load(Ordering::Relaxed));
        let mut all = vec![n(
            "records_sent",
            "Plan executions that the session submitted.",
            &self.sent,
        )];
        all.extend(self.made.list(
            "records_made",
            "Plan executions by how they were built: Closed, before the wait for the previous one and completed after it; Anew.., likewise but then built again; Looked, with only the requests chosen before the wait; Never, wholly after the wait.",
        ));
        all.extend(self.refused.list(
            "records_refused",
            "Plan executions that the session refused, by reason.",
        ));
        all.extend(self.retried_without_drafts.list(
            "batches_retried_without_drafts",
            "Refused plan executions that were submitted again without draft tokens, by reason.",
        ));
        all.push(n(
            "passes_sent",
            "Draft passes that the session submitted.",
            &self.passes,
        ));
        all.extend(self.passes_refused.list(
            "passes_refused",
            "Draft passes that the session refused or that did not fit their plan, by reason.",
        ));
        all.push(n(
            "passes_for_nobody",
            "Plan executions with no draft pass after them, since no request had room for a draft token.",
            &self.passes_for_nobody,
        ));
        all.extend(self.draft_metrics());
        all.push(n(
            "invalid_draft_rows",
            "Requests whose part of a draft pass had a non-finite number, counted once a pass.",
            &self.invalid_draft_positions,
        ));
        all.extend(self.restores_by_launch.list(
            "launches_while_requests_wait",
            "Launches while a request waited for a slot or for its pages, by the pages submitted for restore behind each: 256, 64 and 1 for as many or more, else why none was.",
        ));
        all.extend(self.put_off.list(
            "records_put_off",
            "Attempts to form a batch that left a request out or gave no batch, by reason. NoPage: too few free pages. ClientsFull: a client has unread tokens and no room for more. RowNotReady: the batch was prepared ahead and no longer fits its requests, so another one is formed.",
        ));
        all.extend([
            n(
                "client_lists_busy",
                "Attempts to append to a client's token list while the client held it.",
                &self.lists_busy,
            ),
            n(
                "requests_not_reusable",
                "How often a request went on though the server did not learn a token of it, so that its later pages were not kept for reuse. 0 is expected.",
                &self.texts_lost,
            ),
            n(
                "records_by_greedy_plans",
                "Batches sent by a plan that only takes the likeliest token. records_sent counts them too; the others went by a plan that can draw.",
                &self.by_greedy_plans,
            ),
            n(
                "records_short_of_pages",
                "Attempts to form a batch, whether one was executed or not, in which a request in a slot lacked free pages. It was left out or got fewer tokens.",
                &self.batches_short_of_pages,
            ),
            n(
                "requests_set_aside",
                "How often a request left its request slot for want of pages in the middle of its answer, to go on later.",
                &self.preemptions,
            ),
            n(
                "pages_held_most",
                "The most KV cache pages that requests held at once, in the stores that keep all positions.",
                &self.held_most,
            ),
            n("pages", "KV cache pages in the pool.", &self.pool),
            n(
                "window_pages_held_most",
                "The most pages of sliding-window stores that were allocated at once.",
                &self.window_pages_most,
            ),
            n("window_pages", "Pages in the pool of the sliding-window stores; 0 without such a store.", &self.window_pool),
            n("pages_empty_now", "KV cache pages that neither a request nor the prefix cache had as the last plan execution went.", &self.empty_now),
            n("pages_without_a_request_now", "KV cache pages that no request had then; the prefix cache can evict its own among them.", &self.free_now),
            n("window_pages_free_for_waiting", "Pages of the sliding-window stores that were left then for waiting requests.", &self.behind_free_now),
        ]);
        all.extend(self.first_lacks.list(
            "head_of_line_blocked",
            "Plan executions that went while the first waiting request got no request slot, by what it lacked.",
        ));
        all.extend([
            n("window_pages_given_back", "Pages that running requests freed as their sliding window moved on.", &self.window_pages_freed),
            n(
                "cache_pages_let_go",
                "Pages that the prefix cache evicted because requests needed them, those of sliding-window stores too: by how many more were free or in flight, in the store that has the fewest of those that keep every page.",
                &self.evicted,
            ),
            n("cache_pages_to_host", "Prefix cache pages in the offload copies that completed, from the GPU to host memory.", &self.pages_offloaded),
            n("cache_states_to_host", "Recurrent states in the offload copies that completed.", &self.states_offloaded),
            n("cache_pages_from_host", "Pages in the restore copies that completed, from host memory to the GPU.", &self.pages_restored),
            n("cache_states_from_host", "Recurrent states in the restore copies that completed.", &self.states_back),
            n("cache_copies_behind_a_launch", "Offload and restore copies submitted right after the launch of a plan execution.", &self.copies_after_launch),
            n("cache_copies_with_nothing_running", "Offload and restore copies submitted while no plan execution was in flight.", &self.copies_alone),
            n("cache_copies_failed", "Copies in flight when the session stopped. Their contents are not used.", &self.copies_failed),
            n("cache_launches_waited_most", "The most launches of other requests between the start of a request's restore and the restore's completion.", &self.waited_most),
            n("cache_pages_on_the_way_most", "The most pages in flight at once in one direction, offload or restore. A state alone counts as one.", &self.max_copy_pages_in_flight),
            n("cache_page_thread_ns", "Time the scheduler's thread needs to submit the restore of one page, in nanoseconds, a running mean. 0: not measured yet.", &self.page_thread_ns),
            n("cache_page_gpu_ns", "Time the GPU needs to copy one page, in nanoseconds, a running mean. 0: not measured yet, or copies have a queue of their own without a draft model.", &self.page_gpu_ns),
            n("cache_copies_asked", "Checks for completed copies, after a launch and only while a copy is in flight.", &self.ends_asked),
            n("prompt_tokens", "Prompt tokens of the requests that a batch has run, those found in the prefix cache among them.", &self.prompt_tokens),
            n("prompt_tokens_cached", "Prompt tokens found in the prefix cache.", &self.cached_prompt_tokens),
            n("states_not_kept", "Recurrent states of prompts that were not cached because no state slot was free.", &self.states_not_kept),
            n("states_evicted_without_offload", "Cached recurrent states that gave their place on the GPU to another one without a copy in host memory.", &self.states_evicted_without_offload),
            n("prompt_tokens_recomputed_for_missing_state", "Prompt tokens recomputed although their pages were cached, since no recurrent state was.", &self.tokens_without_state),
            n("requests_stopped_caching_states_without_draft_pass", "Requests that keep no more recurrent state, since no draft pass wrote behind one of their batches.", &self.states_ended_without_pass),
            n("state_slots_wanted_for_draft_tokens", "State slots that batches with draft tokens wanted beyond those set aside for them.", &self.state_places_wanted),
            n("draft_tokens_without_state_slot", "At most so many draft tokens were held back because no state slot was free or held a state with a copy in host memory.", &self.drafts_without_place),
            n("draft_tokens_without_page", "Draft tokens held back because their request lacked the page that they reach into.", &self.drafts_without_page),
            n("draft_requests_without_page", "How often a request got no draft tokens because it lacked the page that the draft pass would have written into.", &self.undrafted_without_page),
            n("requests_unserved", "Requests ended because they could not continue.", &self.unserved),
            n("requests_refused_as_busy", "Requests that waited for a request slot and were told that the server is busy, since one that came long after them got it.", &self.refused_as_busy),
            n("requests_lost", "Requests ended because the scheduler had lost them. Not 0: a fault.", &self.lost),
        ]);
        all.extend(self.step_us.list(
            "step_us",
            "Microseconds of a plan execution of each prompt class, by its number of model steps.",
        ));
        all.extend(self.step_sums.list());
        all
    }
}

/// The counters of one served engine. They outlive the engine, so the server can read them after it
/// is closed.
pub struct EngineCounts(pub(crate) SessionHandle);

impl EngineCounts {
    /// All counts in one line: `name=value` each, or `name[why]=value` where there is a reason, and
    /// last `end`, which says how the server ended, in quotes.
    pub fn line(&self, end: &str) -> String {
        line(&self.0.list(), end)
    }
}

/// The line of [`EngineCounts::line`] for `counts`.
pub fn line(counts: &[EngineCount], end: &str) -> String {
    let mut text = "coral-server: counts".to_string();
    for c in counts {
        // Writing to a `String` never fails.
        let _written = match &c.why {
            Some(why) => write!(text, " {}[{why}]={}", c.name, c.value),
            None => write!(text, " {}={}", c.name, c.value),
        };
    }
    text + &format!(" end={end:?}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn size(requests: u64, steps: u64) -> Option<PlanLimits> {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    }

    /// Checks that the totals of each size are those of `due`. `Err`: the first that is not, by its
    /// counter's name.
    fn sums_are(c: &SchedulerMetrics, due: &[(&str, [u64; 4])]) -> Result<(), String> {
        let now = c.step_sums.now();
        let names = || SUMS.iter().map(|s| s.0).enumerate();
        for (size, want) in due {
            let has = now.get(size).ok_or(format!("no batch of {size}"))?;
            if let Some((i, name)) = names().find(|(i, _)| has[*i] != want[*i]) {
                return Err(format!("{name}[{size}]: {}, due are {}", has[i], want[i]));
            }
        }
        if now.len() == due.len() {
            Ok(())
        } else {
            Err(format!("sums of {:?}", now.keys()))
        }
    }

    /// **Each batch counts once, in the totals of its own size**: one with a prompt and an answer,
    /// two with answers alone, one that computes a picture, and one of the second plan of a size. A
    /// batch that computes a picture counts in no plan's size. The control counts a batch twice,
    /// and its counter shows that.
    #[test]
    fn each_batch_is_in_the_sums_of_its_size() {
        let c = SchedulerMetrics::of(5, 0, &[size(32, 32), None, size(32, 512), size(32, 512)]);
        assert_eq!(sums_are(&c, &[]), Ok(()));
        c.step_sums.over(2, 7_000_000, 480, 1);
        c.step_sums.over(0, 2_000_000, 0, 32);
        c.step_sums.over(0, 1_500_000, 0, 31);
        c.step_sums.value_over(44_000_000);
        let small = ("32x32", [2, 3_500, 0, 63]);
        let picture = ("picture", [1, 44_000, 0, 0]);
        assert_eq!(
            sums_are(&c, &[small, ("32x512", [1, 7_000, 480, 1]), picture]),
            Ok(())
        );
        c.step_sums.over(3, 6_000_000, 100, 0);
        let due = [small, ("32x512", [2, 13_000, 580, 1]), picture];
        assert_eq!(sums_are(&c, &due), Ok(()));
        c.step_sums.over(0, 1_500_000, 0, 31);
        assert_eq!(
            sums_are(&c, &due),
            Err("plan_executions_by_size[32x32]: 3, due are 2".into())
        );
        // A plan that runs no tokens has no size to count under. Plans that read a picture are
        // added later, and the plans before them keep their totals.
        let mut sums = StepSums::of(&[size(32, 32), None]);
        sums.over(1, 1, 1, 1);
        assert!(sums.now().is_empty());
        sums.read_values(&[None, None, size(32, 2_048)]);
        sums.over(0, 1_000, 0, 5);
        sums.over(2, 9_000, 300, 2);
        assert_eq!(
            sums.now(),
            [("32x2048", [1, 9, 300, 2]), ("32x32", [1, 1, 0, 5])].into()
        );
    }

    /// A reader that is suspended while it holds one half does not stop the counting: it goes on in
    /// the other half, and nothing is lost.
    #[test]
    fn a_reader_that_sleeps_holds_up_no_count() {
        for busy in [0, 1] {
            let c = ByWhy::default();
            c.add("Full".into());
            let reader = c.halves[busy].wait_for();
            c.add("Full".into());
            c.add("NoPage".into());
            drop(reader);
            c.add("Full".into());
            let all: Vec<_> = c
                .list("n", "h")
                .into_iter()
                .map(|x| (x.why, x.value))
                .collect();
            assert_eq!(all, [(Some("Full".into()), 3), (Some("NoPage".into()), 1)]);
        }
    }

    /// The draft metrics have a count for each draft position, labeled with it, and each number
    /// here is a different one. Without speculative decoding there are none. A step with more
    /// accepted draft tokens than the configured width counts only at the positions that exist.
    #[test]
    fn draft_metrics_report_submissions_and_acceptance_by_position() {
        let c = SchedulerMetrics::default();
        c.record_submitted_drafts(3);
        assert!(!c.uses_speculative_decoding() && c.draft_metrics().is_empty());
        let mut c = SchedulerMetrics::default();
        c.configure_draft_width(3);
        [3, 0, 2, 1]
            .into_iter()
            .for_each(|n| c.record_submitted_drafts(n));
        c.unpriced_drafts.fetch_add(5, Ordering::Relaxed);
        [9, 0, 1, 1, 2]
            .into_iter()
            .for_each(|n| c.record_accepted_drafts(n));
        let metrics: Vec<_> = c
            .draft_metrics()
            .into_iter()
            .map(|x| (x.name, x.label, x.why, x.value))
            .collect();
        let place = |i: &str, n| {
            (
                "draft_tokens_accepted_at",
                "position",
                Some(i.to_string()),
                n,
            )
        };
        let want = [
            ("draft_steps", "why", None, 3),
            ("draft_tokens_submitted", "why", None, 6),
            ("batches_with_unpriced_drafts", "why", None, 5),
            ("draft_tokens_accepted", "why", None, 7),
            place("0", 4),
            place("1", 2),
            place("2", 1),
        ];
        assert_eq!(metrics, want);
    }

    /// **Each name reports its own field**: every listed field has a different number, so two that
    /// are swapped show.
    #[test]
    fn each_name_has_the_number_of_its_field() {
        let n = AtomicU64::new;
        let c = SchedulerMetrics {
            sent: n(1),
            made: ByMade::default(),
            states_not_kept: n(29),
            states_evicted_without_offload: n(44),
            tokens_without_state: n(45),
            states_ended_without_pass: n(46),
            state_places_wanted: n(50),
            drafts_without_place: n(51),
            drafts_without_page: n(52),
            undrafted_without_page: n(53),
            refused: ByWhy::default(),
            retried_without_drafts: ByWhy::default(),
            passes: n(24),
            passes_refused: ByWhy::default(),
            passes_for_nobody: n(42),
            invalid_draft_positions: n(25),
            drafts: n(31),
            submitted_drafts: n(32),
            unpriced_drafts: n(44),
            accepted_drafts_read: Box::default(),
            put_off: ByWhy::default(),
            restores_by_launch: ByWhy::default(),
            lists_busy: n(30),
            texts_lost: n(54),
            by_greedy_plans: n(55),
            batches_short_of_pages: n(26),
            preemptions: n(43),
            held_most: n(4),
            pool: n(5),
            window_pages_most: n(21),
            window_pool: n(22),
            window_pages_freed: n(23),
            empty_now: n(47),
            free_now: n(48),
            behind_free_now: n(49),
            first_lacks: ByWhy::default(),
            prompt_tokens: n(6),
            pages_offloaded: n(32),
            states_offloaded: n(33),
            copies_after_launch: n(37),
            copies_alone: n(38),
            copies_failed: n(40),
            waited_most: n(39),
            max_copy_pages_in_flight: n(41),
            page_thread_ns: n(70),
            page_gpu_ns: n(71),
            ends_asked: n(36),
            pages_restored: n(34),
            states_back: n(35),
            cached_prompt_tokens: n(8),
            evicted: n(10),
            unserved: n(13),
            refused_as_busy: n(54),
            lost: n(27),
            step_us: ByWhy::default(),
            step_sums: StepSums::of(&[size(32, 32), None, size(32, 512), size(32, 512)]),
        };
        let printed = |c: &SchedulerMetrics| line(&c.list(), "a \"test\"");
        let none = "coral-server: counts records_sent=1 records_made=0 records_refused=0 batches_retried_without_drafts=0 passes_sent=24 passes_refused=0 passes_for_nobody=42 invalid_draft_rows=25 launches_while_requests_wait=0 records_put_off=0 client_lists_busy=30 requests_not_reusable=54 records_by_greedy_plans=55 records_short_of_pages=26 requests_set_aside=43 pages_held_most=4 pages=5 window_pages_held_most=21 \
                    window_pages=22 pages_empty_now=47 pages_without_a_request_now=48 window_pages_free_for_waiting=49 head_of_line_blocked=0 window_pages_given_back=23 cache_pages_let_go=10 cache_pages_to_host=32 cache_states_to_host=33 cache_pages_from_host=34 cache_states_from_host=35 cache_copies_behind_a_launch=37 cache_copies_with_nothing_running=38 cache_copies_failed=40 cache_launches_waited_most=39 cache_pages_on_the_way_most=41 cache_page_thread_ns=70 cache_page_gpu_ns=71 cache_copies_asked=36 prompt_tokens=6 \
                    prompt_tokens_cached=8 states_not_kept=29 states_evicted_without_offload=44 prompt_tokens_recomputed_for_missing_state=45 requests_stopped_caching_states_without_draft_pass=46 state_slots_wanted_for_draft_tokens=50 draft_tokens_without_state_slot=51 draft_tokens_without_page=52 draft_requests_without_page=53 requests_unserved=13 requests_refused_as_busy=54 requests_lost=27 step_us=0 plan_executions_by_size=0 plan_execution_us_by_size=0 prefill_tokens_by_size=0 decode_requests_by_size=0 end=\"a \\\"test\\\"\"";
        assert_eq!(printed(&c), none);
        ["Full", "NotStored", "Full"]
            .iter()
            .for_each(|why| c.refused.add(why.to_string()));
        c.put_off.add("NoPage".into());
        c.restores_by_launch.add("NoRoom".into());
        [
            HowMade::Never,
            HowMade::Closed,
            HowMade::AnewValue,
            HowMade::Closed,
        ]
        .into_iter()
        .for_each(|how| c.made.add(how));
        c.retried_without_drafts.add("StatesUnkept".into());
        c.passes_refused.add("NotLive".into());
        c.first_lacks.add("Pages".into());
        let some = none.replace(
            "records_refused=0",
            "records_refused[Full]=2 records_refused[NotStored]=1",
        );
        let some = some.replace("records_put_off=0", "records_put_off[NoPage]=1");
        let some = some.replace(
            "launches_while_requests_wait=0",
            "launches_while_requests_wait[NoRoom]=1",
        );
        let some = some.replace(
            "batches_retried_without_drafts=0",
            "batches_retried_without_drafts[StatesUnkept]=1",
        );
        let some = some.replace("passes_refused=0", "passes_refused[NotLive]=1");
        let some = some.replace("head_of_line_blocked=0", "head_of_line_blocked[Pages]=1");
        let some = some.replace(
            "records_made=0",
            "records_made[Closed]=2 records_made[AnewValue]=1 records_made[Never]=1",
        );
        assert_eq!(printed(&c), some);
        c.step_us
            .are([("64".to_string(), 7), ("256".to_string(), 9)].into_iter());
        c.step_us
            .are([("256".to_string(), 15), ("1024".to_string(), 16)].into_iter());
        let some = some.replace("step_us=0", "step_us[1024]=16 step_us[256]=15");
        assert_eq!(printed(&c), some);
        c.step_sums.over(2, 7_000, 480, 1);
        c.step_sums.value_over(44_000_000);
        for (name, large, picture) in [
            ("plan_executions", 1, 1),
            ("plan_execution_us", 7, 44_000),
            ("prefill_tokens", 480, 0),
            ("decode_requests", 1, 0),
        ] {
            let all = format!(" {name}_by_size[32x512]={large} {name}_by_size[picture]={picture} ");
            assert!(printed(&c).contains(&all), "{all} in {}", printed(&c));
        }
    }
}
