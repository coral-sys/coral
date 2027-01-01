//! Speculative decoding: draft tokens come from a [draft-model pass](Drafter) after a target-model
//! batch, or from the request's own text ([`TextDrafts`]), or from both. Then those from the text
//! continue behind those of the draft model, or take their place behind a match that is long
//! enough, if the target's policy names a length. The next target batch verifies the proposed token
//! IDs and retains the accepted prefix. The pass is submitted before the batch's tokens are
//! delivered ([`BatchScheduler::launch_draft_pass`]), since the devices wait for it.
//!
//! The scheduler waits for the draft pass before it gives any page to another request or launches
//! the next target batch. Pages of requests that ended with the batch already count as free in the
//! session while the pass runs, but none is handed out in that time.
//!
//! Missing or invalid draft state affects only its own request, with one exception: a request that
//! is over before its pass is read may leave positions that the pass broke in the prefix cache. The
//! first request that continues from them and asks for two tokens or more finds this out by its own
//! draft token, and the pages are removed.
use super::{One, BatchScheduler};
use crate::drafter::{Drafter, DraftOutput, DraftBatch, DraftRequest};
use crate::clients::Clients;
use crate::BatchExecutor;
use crate::text_drafts::{Text, TextDrafts};
use coral_server_scheduling_policy::{
    fits, rank, AcceptancePrior, Asks, DraftCandidates, DraftRule, AcceptanceCounts,
};
use coral_runtime_requests::{
    CallErrWire, InvocationIdWire, PassValue, BEHIND_A_PAGE, PlanLimits, RequestSlot, StepIdWire,
    CallRefusalWire as Why, BatchIndex,
};
use std::sync::Arc;
use std::time::Duration;

/// Where draft tokens come from: at least one of the two. With both, those from the text stand
/// behind those of the draft network, or in their place ([`FromText::before`]).
struct Source {
    /// A draft network, with a pass after each batch.
    network: Option<Arc<dyn Drafter>>,
    /// The text of each request. Nothing runs on the devices for it.
    text: Option<FromText>,
}

/// How many draft tokens a request gets from its text.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TextDraftsPerStep {
    /// At most this many, and only as many as bring more tokens than the longer step costs, by this
    /// server's own times and the request's own counts ([`DraftRule`]). Until a request has counts,
    /// those of the target's recorded sessions are used.
    ByWorth(u32, &'static AcceptancePrior),
    /// Always the first number, after a match of at least the second number of tokens. For speed
    /// tests.
    Fixed(u32, u32),
}

/// Draft tokens from the requests' texts.
struct FromText {
    drafts: TextDrafts,
    /// The most draft tokens from the text behind those of a draft network. 0: none go there.
    behind: u32,
    /// From how long a match on a request takes its draft tokens from its text and none of a draft
    /// network ([`coral_server_scheduling_policy::SchedulingPolicy::text_before_drafter`]). `None`:
    /// never.
    before: Option<u32>,
    /// The rule for how many draft tokens to submit, and what stands for a request's counts until
    /// it has some. `None`: each request submits all that it has.
    rule: Option<(DraftRule, &'static AcceptancePrior)>,
    clock: Box<dyn Fn() -> Duration + Send>,
    /// When the last batch was submitted, and when the one before it was over.
    sent: Duration,
    back: Duration,
    /// Buffers for the rule, and for what a text gives.
    takes: Vec<u32>,
    found: Vec<u32>,
}

impl FromText {
    fn new(how: TextDraftsPerStep, clock: Box<dyn Fn() -> Duration + Send>) -> Self {
        let (most, least, rule) = match how {
            TextDraftsPerStep::ByWorth(most, prior) => {
                (most, 1, Some((DraftRule::default(), prior)))
            }
            TextDraftsPerStep::Fixed(most, least) => (most, least, None),
        };
        FromText {
            drafts: TextDrafts::new(most, least),
            behind: 0,
            before: None,
            rule,
            clock,
            sent: Duration::ZERO,
            back: Duration::ZERO,
            takes: vec![],
            found: vec![],
        }
    }
}

/// A batch that is submitted at most this long after the previous one was over counts as following
/// it at once. Its time is then taken from the end of the previous one, and so includes the host's
/// work between the two.
const AT_ONCE: Duration = Duration::from_millis(5);

impl Source {
    /// Whether this is a draft model, whose passes run on the devices after the steps.
    fn is_network(&self) -> bool {
        self.network.is_some()
    }

    fn needs_next_token(&self) -> bool {
        self.network.as_ref().is_some_and(|d| d.needs_next_token())
    }

    fn drafts_behind_a_page(&self) -> bool {
        self.network
            .as_ref()
            .is_some_and(|d| d.drafts_behind_a_page())
    }
}

/// Where draft tokens come from, and what the last batch ran.
pub(super) struct Passes {
    source: Source,
    /// How many positions a pass writes for a request after the step that it continues from
    /// ([`Drafter::past`]).
    past: u32,
    /// The model keeps a state for each request.
    states: bool,
    /// The batch in flight and its plan, until its pass is done with.
    behind: Option<(InvocationIdWire, u32)>,
    /// Its requests.
    ran: Vec<Ran>,
    batch: DraftBatch,
    /// The tokens that were kept, each with its request slot.
    tokens: Vec<(RequestSlot, u32)>,
    /// The pass after the last batch is over and wrote its positions.
    written: bool,
    /// The pass that was submitted after the last batch, until its output is taken.
    sent: Option<InvocationIdWire>,
    /// The request slots whose cached positions that pass broke.
    broke: Vec<RequestSlot>,
    /// Of the record that is being built: the places for states that it wanted beyond those set
    /// aside, and its draft tokens without one.
    state_places: (u32, u32),
    /// Of the same record: the draft tokens that its requests have no page for.
    drafts_without_page: u32,
    refused: Refusals,
}

impl Passes {
    /// Whether passes of a draft model follow the steps.
    pub(super) fn has_network(&self) -> bool {
        self.source.is_network()
    }

    /// Whether the network's cached positions depend on the next token too
    /// ([`Drafter::needs_next_token`]).
    pub(super) fn needs_next_token(&self) -> bool {
        self.source.needs_next_token()
    }

    /// Whether the draft network proposes nothing from the last position of a page
    /// ([`Drafter::drafts_behind_a_page`]). Then no batch takes draft tokens up to there.
    fn stops_at_a_page(&self) -> bool {
        self.source.is_network() && !self.source.drafts_behind_a_page()
    }
}

/// The reasons for which a pass was refused so far.
#[derive(Default)]
struct Refusals(Vec<String>);

impl Refusals {
    /// The line that reports a refused pass for `requests` requests, the first time for each reason
    /// `why`. `states`: the model keeps states.
    fn first_of(&mut self, why: &str, requests: usize, states: bool) -> Option<String> {
        if self.0.iter().any(|w| w == why) {
            return None;
        }
        self.0.push(why.into());
        let kept = if states {
            ", and keep no recurrent state from here on"
        } else {
            ""
        };
        Some(format!("coral: a draft pass was refused, {why}: its {requests} requests get no draft tokens from it{kept}. Said once for each reason; passes_refused counts them"))
    }
}

/// What one request of the batch ran.
struct Ran {
    request_slot: RequestSlot,
    root: StepIdWire,
    prompt: u32,
    /// The tokens of its own prompt. The tokens from there up to `prompt` are those that the
    /// request emitted before it was preempted.
    input: u32,
    /// The emitted tokens that the draft pass receives: those that follow the steps of this batch,
    /// from position `input` on, or from the one after the first step if that is later.
    emitted_tokens: Vec<u32>,
    /// The position of its first step in the request.
    first: u32,
    steps: u32,
    /// The pages that the batch listed for it, without any that it got while the batch ran: of the
    /// store where it had the fewest, with those that have left it there.
    listed: u32,
    /// Draft tokens submitted for target verification.
    submitted_drafts: Vec<u32>,
    /// Where these came from.
    drafts_from: DraftCandidates,
    /// The tokens that its request continues with: first as [`BatchScheduler::foresee`] predicts
    /// them, then as the decode rule judged.
    stays: Vec<u32>,
    /// Its request still had its slot when the pass was made, so the session knows its tokens.
    known: bool,
    /// Its request goes on: predicted before the tokens are judged; afterwards, that it still has
    /// its slot.
    request_continues: bool,
    /// More than one token is left to it, so a draft token can save it a batch.
    has_room_for_drafts: bool,
    /// Both were predicted right, so the pass ran the right input for this request.
    as_foreseen: bool,
    /// The tokens in `stays` were added to what the scheduler knows of its text, before they were
    /// judged.
    searched: bool,
    /// The draft tokens that it takes from its text in the place of a draft model's, and the length
    /// of their match.
    from_text: (Vec<u32>, u32),
}

impl Ran {
    /// The step after which its last token stands. `None`: its prompt goes on, or its tokens are
    /// not known.
    fn last_step(&self) -> Option<u32> {
        let gives = if self.first < self.prompt {
            1
        } else {
            self.steps
        };
        let stays = self.stays.len() as u32;
        (stays > 0).then(|| self.steps.saturating_sub(gives) + stays - 1)
    }

    /// The step that its request continues from. `None`: its prompt goes on, or it is over.
    fn resume_step(&self) -> Option<u32> {
        self.last_step().filter(|_| self.request_continues)
    }

    /// Whether a page of `page` tokens is full with this batch's tokens.
    fn fills_a_page(&self, page: u32) -> bool {
        let steps = self.last_step().map_or(self.steps, |f| f + 1);
        page > 0 && (self.first + steps) / page > self.first / page
    }

    /// The token after step `j`, also for a request that is over: a later one may find its pages.
    /// 0 if that is none of the request's, or if the request lost its slot while the batch ran.
    fn behind(&self, j: u32) -> PassValue {
        let place = self.first + j + 1;
        match self.last_step() {
            _ if !self.known => PassValue::Number(0),
            _ if place < self.input => PassValue::Input {
                root: self.root,
                token_index: place,
            },
            _ if place < self.prompt => {
                let at = place - self.input.max(self.first + 1);
                PassValue::Number(
                    self.emitted_tokens
                        .get(at as usize)
                        .copied()
                        .unwrap_or(0)
                        .into(),
                )
            }
            Some(f) if j == f => PassValue::Number(self.stays.last().copied().unwrap_or(0).into()),
            // Up to there the draft tokens were accepted.
            Some(f) if j < f => PassValue::Number(
                self.submitted_drafts
                    .get(j as usize)
                    .copied()
                    .unwrap_or(0)
                    .into(),
            ),
            _ => PassValue::Number(0),
        }
    }
}

/// Whether a batch of plan `p` can have prompt tokens beside draft tokens. Under a model that
/// keeps a state for each request, such a plan leaves a state after each step of a request that has
/// a state before it and at most `max_proposed_tokens` + 1 steps. For any other request, which runs
/// a piece of its prompt, it leaves one after the last step only. So the requests of the first kind
/// come before the pieces.
fn mixes(p: &PlanLimits) -> bool {
    p.takes_prompts && p.max_proposed_tokens > 0
}

impl One {
    /// Whether the last of `n` draft tokens in its next step would be a page's last position.
    fn ends_a_page(&self, n: u32, page: u32) -> bool {
        n > 0 && (self.pos + n + 1).is_multiple_of(page.max(1))
    }

    /// Its whole prompt is in, and it continues from a token.
    pub(super) fn is_decoding(&self) -> bool {
        self.pos >= self.prompt
    }

    /// Puts into `found` what its text says after an earlier match of its end, for a request at
    /// `request_slot` that continues from a token: at most `most` tokens, and with the draft tokens
    /// that it has already, behind which they go, at most `judged`. Returns the length of the
    /// match, or 0 without one. `listed`: the session's list of its tokens, which has all but the
    /// last few; `stays`: those kept from the finished batch that [`One::unlisted_tokens`] lacks,
    /// which go to its end. `None`: those two do not make the whole text.
    fn propose_from_text(
        &mut self,
        drafts: &mut TextDrafts,
        request_slot: RequestSlot,
        (listed, stays): (&[u32], &[u32]),
        (judged, most): (u32, u32),
        found: &mut Vec<u32>,
    ) -> Option<u32> {
        found.clear();
        self.unlisted_tokens.extend_from_slice(stays);
        // The request may not be counted on to those tokens yet.
        let pos = self.pos + if self.open > 0 { stays.len() as u32 } else { 0 };
        // There is a token after its last step.
        let whole = pos as usize + 1;
        let listed = listed.get(..listed.len().min(whole)).unwrap_or_default();
        let first = self
            .unlisted_tokens
            .len()
            .checked_sub(whole - listed.len())?;
        self.unlisted_tokens.drain(..first);
        let text = Text {
            listed,
            last: &self.unlisted_tokens,
            draft_tokens: &self.draft_tokens,
        };
        // `places` has room for a whole batch after a request's last token.
        let left = self.places.saturating_sub(pos + 1 + judged).min(judged);
        let room = left
            .saturating_sub(self.draft_tokens.len() as u32)
            .min(most);
        let of = (request_slot, self.req.number);
        Some(match self.own_text {
            true => drafts.propose_from_own(of, text, room, found),
            false => drafts.propose(of, text, room, found),
        })
    }
}

impl Passes {
    /// A batch without tokens is over, so the time of the next one counts from now.
    pub(super) fn completed_without_tokens(&mut self) {
        if let Some(from) = &mut self.source.text {
            from.back = (from.clock)();
        }
    }

    /// Gives the rule for draft tokens from texts the time and the tokens of the finished batch of
    /// plan `plan`.
    fn learns(&mut self, plan: u32) {
        let Some(from) = &mut self.source.text else {
            return;
        };
        let (now, began) = (
            (from.clock)(),
            if from.sent <= from.back + AT_ONCE {
                from.back
            } else {
                from.sent
            },
        );
        from.back = now;
        let Some((rule, _)) = &mut from.rule else {
            return;
        };
        let us = u64::try_from(now.saturating_sub(began).as_micros()).unwrap_or(u64::MAX);
        let tokens = self.ran.iter().map(|r| r.stays.len() as u32).sum();
        rule.observe_step_time(
            plan,
            self.ran.iter().any(|r| r.first < r.prompt),
            us,
            tokens,
        );
    }
}

impl<S: BatchExecutor> BatchScheduler<S> {
    /// Enables speculative decoding with a draft-model pass after each target batch.
    /// `Err`: the decode rule verifies no draft tokens, or the counters are already shared.
    pub fn drafting(self, drafter: Arc<dyn Drafter>, states: bool) -> Result<Self, String> {
        let past = drafter.past(self.knobs.steps_per_batch.saturating_sub(1));
        let source = Source {
            network: Some(drafter),
            text: None,
        };
        self.drafts_from(source, past, states)
    }

    /// **Lets each request's own text go on behind the draft model's tokens**: at most `most` more,
    /// and of all of them as many as are worth the longer batch, by `prior`
    /// ([`DraftRule`]). Without a draft model it changes nothing. `clock` times the batches.
    pub fn with_text_behind_drafter(
        mut self,
        most: u32,
        prior: &'static AcceptancePrior,
        clock: impl Fn() -> Duration + Send + 'static,
    ) -> Self {
        if let Some(p) = self.passes.as_mut().filter(|p| p.source.is_network()) {
            let judged = self.knobs.steps_per_batch - 1;
            p.source.text = Some(FromText {
                behind: most,
                ..FromText::new(TextDraftsPerStep::ByWorth(judged, prior), Box::new(clock))
            });
        }
        self.search_texts_before();
        self
    }

    /// Beside a draft model, searches each request's own text before the pass goes, if the policy
    /// takes draft tokens from there in the model's place
    /// ([`coral_server_scheduling_policy::SchedulingPolicy::text_before_drafter`]).
    pub(super) fn search_texts_before(&mut self) {
        let before = self.policy.text_before_drafter().map(|least| least.max(1));
        let judged = self.knobs.steps_per_batch - 1;
        let Some(p) = self.passes.as_mut().filter(|p| p.source.is_network()) else {
            return;
        };
        if let Some(from) = &mut p.source.text {
            from.before = before;
            if before.is_none() && from.behind == 0 {
                p.source.text = None;
            }
        } else if before.is_some() {
            p.source.text = Some(FromText {
                before,
                ..FromText::new(
                    TextDraftsPerStep::Fixed(judged, 1),
                    Box::new(Duration::default),
                )
            });
        }
    }

    /// Enables speculative decoding with draft tokens from each request's own text and no pass.
    /// `how`: how many. `states`: the model keeps a state for each request. `clock` times the
    /// batches. `Err`: as [`Self::drafting`].
    pub fn drafting_from_text(
        self,
        how: TextDraftsPerStep,
        states: bool,
        clock: impl Fn() -> Duration + Send + 'static,
    ) -> Result<Self, String> {
        let source = Source {
            network: None,
            text: Some(FromText::new(how, Box::new(clock))),
        };
        self.drafts_from(source, 0, states)
    }

    /// **Searches the answers of all requests for draft tokens too**, not each request's own text
    /// alone (`text_drafts/answers.rs`). Only where as many are submitted as are worth it
    /// ([`TextDraftsPerStep::ByWorth`]) and no draft model runs; else it changes nothing.
    pub fn drafting_from_all_answers(mut self) -> Self {
        let source = self.passes.as_mut().map(|p| &mut p.source);
        if let Some(source) = source.filter(|s| !s.is_network()) {
            if let Some(from) = source.text.as_mut().filter(|from| from.rule.is_some()) {
                from.drafts.search_all_answers();
            }
        }
        self
    }

    fn drafts_from(mut self, source: Source, past: u32, states: bool) -> Result<Self, String> {
        if self.knobs.steps_per_batch < 2 {
            return Err(
                "speculative decoding needs a decode rule that verifies draft tokens".into(),
            );
        }
        self.events
            .enable_draft_metrics(self.knobs.steps_per_batch - 1)?;
        self.passes = Some(Passes {
            past,
            source,
            states,
            behind: None,
            ran: vec![],
            // The load's, until a batch that a pass follows names itself here.
            batch: DraftBatch {
                invocation: InvocationIdWire(0),
                requests: vec![],
            },
            tokens: vec![],
            written: false,
            sent: None,
            broke: vec![],
            state_places: (0, 0),
            drafts_without_page: 0,
            refused: Refusals::default(),
        });
        self.search_texts_before();
        Ok(self)
    }

    /// How many positions after the next batch a pass writes for a request.
    pub(super) fn past(&self) -> u32 {
        self.passes.as_ref().map_or(0, |p| p.past)
    }

    /// The most steps that a decoding request may make in one batch.
    pub(super) fn at_once(&self) -> u32 {
        self.passes
            .as_ref()
            .map_or(1, |_| self.knobs.steps_per_batch)
    }

    /// What the next batch needs of its plan, by what each request runs.
    fn asks(&self) -> Asks {
        let mut x = Asks::default();
        for o in self
            .slots_oldest_first
            .iter()
            .filter_map(|s| self.ones[s.index()].as_ref())
            .filter(|o| o.take > 0)
        {
            (x.requests, x.steps) = (x.requests + 1, x.steps + o.take);
            // Each step of a decoding request gives a token; of a prompt only its last token does.
            match o.is_decoding() {
                true => {
                    (x.answers, x.draft_tokens) = (true, x.draft_tokens.max(o.take - 1));
                }
                false => {
                    (x.prompts, x.silent) =
                        (true, x.silent || o.take > 1 || o.pos + o.take < o.prompt)
                }
            }
        }
        x
    }

    /// The most draft tokens that each request of [`Self::slots_oldest_first`] may have in the next
    /// record: those that it has pages for and, where the model keeps a state for each, those whose
    /// states find a place ([`Self::deals_places`]).
    fn most_drafts(&mut self, h: &mut S) -> Vec<u32> {
        let (windowed, page) = (self.windowed_stores.is_some(), self.knobs.page.max(1));
        let runs = |s: &RequestSlot| {
            self.ones[s.index()]
                .as_ref()
                .filter(|o| o.take > 0 && o.is_decoding())
        };
        let has = |o: &One| o.pages_in_every_store(windowed);
        // After a page's last position a request gets no draft tokens, since that position is
        // computed without the token after it (`fill_draft_batch`). So it takes one fewer where all
        // of them would lead it there: that one is worth less than those of the next step.
        let stops = self.passes.as_ref().is_some_and(Passes::stops_at_a_page);
        // A request runs once it has the page for its next token. The page that its draft tokens
        // reach into may lack: those stay out, and are counted.
        let in_pages = |o: &One, pages: u32| {
            (o.draft_tokens.len() as u32).min(pages.saturating_mul(page).saturating_sub(o.pos + 1))
        };
        let most = |o: &One| {
            let n = in_pages(o, has(o));
            n - u32::from(stops && o.ends_a_page(n, page))
        };
        let lacks = |o: &One| in_pages(o, o.most.max(has(o))) - in_pages(o, has(o));
        let without_page: u32 = self
            .slots_oldest_first
            .iter()
            .filter_map(runs)
            .map(lacks)
            .sum();
        let most: Vec<u32> = self
            .slots_oldest_first
            .iter()
            .map(|s| runs(s).map_or(0, most))
            .collect();
        if let Some(p) = &mut self.passes {
            p.drafts_without_page = without_page;
        }
        if !self.keeps_states() {
            return most;
        }
        let mut dealt = self.deals_places(h, &most);
        // A request that gets fewer for want of a place may end there because of that.
        for (n, s) in dealt
            .iter_mut()
            .zip(&self.slots_oldest_first)
            .filter(|_| stops)
        {
            *n -= u32::from(
                self.ones[s.index()]
                    .as_ref()
                    .is_some_and(|o| o.ends_a_page(*n, page)),
            );
        }
        dealt
    }

    /// **`wants` draft tokens for each request, as far as their states find a place.** A record
    /// with draft tokens leaves a state after each of its tokens, in a place of its own, and is
    /// refused if one lacks. One place is set aside for each request of the largest plan. For more,
    /// kept states of conversations are freed if host memory has them too
    /// ([`BatchExecutor::recurrent_state_places_for`]). One that has no copy, as none has without a
    /// host cache, stays: a conversation that lost its state is read anew, and that costs more than
    /// a draft token that stays out. The places are dealt out in rounds, since a request's first
    /// draft token is accepted more often than its second. Prompts whose last tokens lack places
    /// wait for the next record ([`Self::last_pieces_wait`]).
    fn deals_places(&mut self, h: &mut S, wants: &[u32]) -> Vec<u32> {
        // A piece of a prompt that is longer than a request's tokens with drafts keeps only its
        // last state.
        let places = |o: &One| {
            if o.is_decoding() || o.take > self.knobs.steps_per_batch {
                o.take.min(1)
            } else {
                o.take
            }
        };
        let rows: u32 = self
            .slots_oldest_first
            .iter()
            .filter_map(|s| self.ones[s.index()].as_ref())
            .map(places)
            .sum();
        let all: u32 = wants.iter().sum();
        let aside = self
            .plans
            .iter()
            .flatten()
            .filter(|p| p.max_proposed_tokens > 0)
            .map(|p| p.max_requests.min(p.max_steps))
            .max();
        // Without a plan that takes draft tokens a record leaves no state after each token.
        let Some(aside) = aside.map(|n| u32::try_from(n).unwrap_or(u32::MAX)) else {
            return wants.to_vec();
        };
        let beyond = (rows + all).saturating_sub(aside);
        let Some(s) = self.request_slots.as_mut().filter(|_| beyond > 0) else {
            return wants.to_vec();
        };
        // The states that are to stay after this record get their places first, and so do the
        // tokens that run anyway: short pieces of prompts may want more than is set aside, and
        // without a place for each the record is refused.
        let [stops, way] = self.state_save_counts;
        let kept = stops + self.mid_prompt_saves + way;
        let drafts = beyond.min(all);
        let there = h.recurrent_state_places_for(
            s,
            stops + self.mid_prompt_saves + (beyond - drafts),
            way,
            drafts,
        );
        let found = aside + there.saturating_sub(kept);
        let rows = rows - self.last_pieces_wait(rows.saturating_sub(found));
        let mut left = found.saturating_sub(rows);
        if let Some(p) = &mut self.passes {
            p.state_places = (drafts, all.saturating_sub(left));
        }
        if left >= all {
            return wants.to_vec();
        }
        let mut dealt = vec![0; wants.len()];
        while left > 0 {
            for (n, _) in dealt
                .iter_mut()
                .zip(wants)
                .filter(|(n, want)| **n < **want)
                .take(left as usize)
            {
                (*n, left) = (*n + 1, left - 1);
            }
        }
        dealt
    }

    /// Takes the last pieces of the latest prompts out of the next record until `lack` places fewer
    /// are wanted, and returns how many that are. A piece with no more tokens than a request has
    /// with draft tokens leaves a state after each, and a record that lacks a place is refused
    /// whole. Each request has a place set aside, so some always run, the earliest first.
    fn last_pieces_wait(&mut self, lack: u32) -> u32 {
        let (few, mut fewer) = (2..=self.knobs.steps_per_batch, 0);
        for s in self.slots_oldest_first.iter().rev() {
            if fewer >= lack {
                break;
            }
            let o = self.ones[s.index()].as_mut();
            if let Some(o) = o.filter(|o| !o.is_decoding() && few.contains(&o.take)) {
                fewer += std::mem::take(&mut o.take);
            }
        }
        fewer
    }

    /// Gives what is left of the batch's room to draft tokens, as far as a request has pages for
    /// them, so they keep no request out. Returns the plan that holds them, or `plan` if there are
    /// none. Beside a prompt that plan is no wider than
    /// [`coral_server_scheduling_policy::SchedulingPolicy::most_beside_answers`], or than `plan` if
    /// that is wider already.
    pub(super) fn fit_draft_tokens(&mut self, h: &mut S, plan: u32) -> u32 {
        // Plans that take draft tokens take no units, so there are none beside a request that reads
        // a value.
        if self.passes.is_none() || self.reads_a_value() {
            return plan;
        }
        if let Some(p) = &mut self.passes {
            (p.state_places, p.drafts_without_page) = ((0, 0), 0);
        }
        let (most, mut x) = (self.most_drafts(h), self.asks());
        let own = self
            .plans
            .get(plan as usize)
            .copied()
            .flatten()
            .map_or(0, |p| p.max_steps);
        let beside = self
            .policy
            .most_beside_answers(self.writing())
            .filter(|_| x.prompts);
        let widest = beside.map_or(u64::MAX, |n| u64::from(n).max(own));
        if let Some(plan) = self.deal_by_worth(plan, x, widest, &most) {
            return plan;
        }
        let holds = |p: &PlanLimits, x| p.max_steps <= widest && fits(p, x);
        let (stops, page) = (
            self.passes.as_ref().is_some_and(Passes::stops_at_a_page),
            self.knobs.page.max(1),
        );
        let mut submits_drafts = false;
        for (request_slot, most) in self.slots_oldest_first.iter().zip(&most) {
            let Some(o) = self.ones[request_slot.index()]
                .as_mut()
                .filter(|o| o.take > 0 && o.is_decoding())
            else {
                continue;
            };
            let with = |n: u32| Asks {
                steps: x.steps + n,
                draft_tokens: x.draft_tokens.max(n),
                ..x
            };
            let goes = |n: &u32| !(stops && o.ends_a_page(*n, page));
            let fits = |n: &u32| self.plans.iter().flatten().any(|p| holds(p, with(*n)));
            let n = (1..=*most).rev().find(|n| goes(n) && fits(n)).unwrap_or(0);
            (x, o.take, submits_drafts) = (with(n), o.take + n, submits_drafts || n > 0);
        }
        let of = (0u32..)
            .zip(&self.plans)
            .filter_map(|(i, p)| Some((i, p.as_ref()?)));
        let best = of
            .filter(|(_, p)| submits_drafts && holds(p, x))
            .min_by_key(|(_, p)| rank(p, x));
        best.map_or(plan, |(i, _)| i)
    }

    /// [`Self::fit_draft_tokens`] by the rule for draft tokens from texts, and for those of a draft
    /// model that stand before them. `most`: how many each request may have. `None`: none come from
    /// a text, or their number is fixed.
    fn deal_by_worth(&mut self, plan: u32, asks: Asks, widest: u64, most: &[u32]) -> Option<u32> {
        let page = self.knobs.page.max(1);
        let passes = self.passes.as_mut()?;
        let stops = passes.stops_at_a_page();
        let from = passes.source.text.as_mut()?;
        let (rule, prior) = from.rule.as_mut()?;
        rule.next_step();
        for (who, (request_slot, most)) in self.slots_oldest_first.iter().zip(most).enumerate() {
            let o = self.ones[request_slot.index()].as_mut();
            let Some(o) = o.filter(|o| o.take > 0 && o.is_decoding()) else {
                continue;
            };
            rule.set_max_drafts(
                who,
                o.drafts_from.first(*most),
                o.shares.get_or_insert_with(|| AcceptanceCounts::new(prior)),
            );
        }
        let plan = rule.deal(
            (plan, &self.plans),
            (asks, self.slots_oldest_first.len()),
            widest,
            &mut from.takes,
        );
        for (request_slot, n) in self
            .slots_oldest_first
            .iter()
            .zip(&from.takes)
            .filter(|(_, n)| **n > 0)
        {
            if let Some(o) = self.ones[request_slot.index()].as_mut() {
                // The rule may stop before `most`, and so at a page's last position too, after
                // which the draft model proposes nothing.
                o.take += n - u32::from(stops && o.ends_a_page(*n, page));
            }
        }
        Some(plan)
    }

    /// Whether a batch is in flight whose pass was not submitted yet. Draft tokens from the text
    /// need no pass.
    pub(super) fn has_pending_draft_pass(&self) -> bool {
        self.passes
            .as_ref()
            .is_some_and(|p| p.behind.is_some() && p.source.is_network())
    }

    fn keeps_states(&self) -> bool {
        self.passes.as_ref().is_some_and(|p| p.states)
    }

    /// The most steps of the requests that have to come before the longer ones in a batch of plan
    /// `plan` ([`mixes`]). `None`: the order does not matter.
    pub(super) fn short(&self, plan: u32) -> Option<u32> {
        let p = self
            .plans
            .get(self.plan_of_size(plan) as usize)?
            .as_ref()
            .filter(|p| self.keeps_states() && mixes(p))?;
        u32::try_from(p.max_proposed_tokens.saturating_add(1)).ok()
    }

    /// Sets the draft token prefix selected for each decoding request.
    pub(super) fn set_batch_draft_tokens(&mut self) {
        let (Some(_), Some(s)) = (&self.passes, &mut self.request_slots) else {
            return;
        };
        for (request_slot, take) in self.order.iter().zip(&self.takes) {
            if let Some(o) = self.ones[request_slot.index()]
                .as_ref()
                .filter(|o| o.is_decoding())
            {
                S::set_proposed_tokens(
                    s,
                    *request_slot,
                    &o.draft_tokens[..o.draft_tokens.len().min(take.saturating_sub(1) as usize)],
                );
            }
        }
    }

    /// Drops the draft tokens of the next batch, for a retry: a client may have room for one token
    /// and not for four. Returns whether a request had some.
    pub(super) fn discard_batch_drafts(&mut self) -> bool {
        if let Some(p) = &mut self.passes {
            (p.state_places, p.drafts_without_page) = ((0, 0), 0);
        }
        let all = self
            .ones
            .iter_mut()
            .flatten()
            .filter(|o| o.take > 1 && o.is_decoding());
        all.map(|o| o.draft_tokens.clear()).count() > 0
    }

    /// Notes that batch `invocation` of plan `plan` was submitted, and what each request runs in
    /// it.
    pub(super) fn track_draft_batch(&mut self, invocation: InvocationIdWire, plan: u32) {
        let Some(p) = &mut self.passes else { return };
        p.behind = Some((invocation, plan));
        let (places, drafts) = std::mem::take(&mut p.state_places);
        self.events
            .places_for_drafts(places, drafts, std::mem::take(&mut p.drafts_without_page));
        if let Some(from) = &mut p.source.text {
            from.sent = (from.clock)();
            if from.rule.as_ref().is_some_and(|(rule, _)| rule.unpriced()) {
                self.events.unpriced_drafts();
            }
        }
        p.ran.clear();
        for (request_slot, take) in self
            .order
            .iter()
            .zip(&self.takes)
            .filter(|(_, take)| **take > 0)
        {
            let Some(o) = &mut self.ones[request_slot.index()] else {
                continue;
            };
            let mut submitted_drafts = std::mem::take(&mut o.draft_tokens);
            submitted_drafts.truncate(if o.is_decoding() {
                *take as usize - 1
            } else {
                0
            });
            let input = if o.seam > 0 { o.seam } else { o.prompt };
            // The positions after its steps that are in its prompt but not in the session's.
            let (from, to) = (input.max(o.pos + 1), (o.pos + take + 1).min(o.prompt));
            let emitted_tokens = o
                .emitted_tokens
                .get((from - input) as usize..(to.max(from) - input) as usize)
                .unwrap_or(&[])
                .to_vec();
            p.ran.push(Ran {
                request_slot: *request_slot,
                root: o.root,
                prompt: o.prompt,
                input,
                emitted_tokens,
                first: o.pos,
                steps: *take,
                listed: o.pages_in_every_store(self.windowed_stores.is_some()),
                drafts_from: o.drafts_from.first(submitted_drafts.len() as u32),
                submitted_drafts,
                stays: vec![],
                known: false,
                request_continues: false,
                has_room_for_drafts: false,
                as_foreseen: false,
                searched: false,
                from_text: (vec![], 0),
            });
        }
    }

    /// **Submits the pass after the finished batch** before its tokens are delivered: the devices
    /// wait for the pass, and it needs no more than those tokens. What the clients get does not
    /// depend on it. `Err`: the session has stopped. Then these tokens are not delivered and each
    /// client is told of the fault, as when the next batch fails right after the wait.
    pub(super) fn launch_draft_pass(&mut self, h: &mut S) -> Result<(), String> {
        let (Some(p), Some(s)) = (&mut self.passes, &self.request_slots) else {
            return Ok(());
        };
        p.sent = None;
        let (Some(drafter), Some(invocation)) = (&p.source.network, p.behind) else {
            return Ok(());
        };
        let drafter = Arc::clone(drafter);
        S::kept_tokens(s, &mut p.tokens, &mut self.ends);
        let Some(mut p) = self.passes.take() else {
            return Ok(());
        };
        let sent = if self.foresee(&mut p) {
            // The devices wait. But if every request takes its draft tokens from its text, the pass
            // makes none, which saves more than these searches take.
            self.look_up_before(h, &mut p, false);
            self.send_draft_pass(h, (&mut p, &*drafter), invocation)
        } else {
            Ok(None)
        };
        p.sent = sent.as_ref().ok().copied().flatten();
        self.passes = Some(p);
        sent.map(drop)
    }

    /// Predicts what the decode rule will say of the tokens that were read: a draft token stays if
    /// it is the one that the model gave there, and one more token stays after the last of them.
    /// Returns whether the pass is worth its time: some request goes on, as far as that is known
    /// yet, or **a request that is over filled a page that later requests may find**. Without the
    /// pass that page would keep positions that nobody wrote, and a later pass reads nothing in
    /// front of such a position. A model with recurrent states shares no page of an answer. A
    /// request may still end by a token, and then the pass runs its part for nothing.
    fn foresee(&self, p: &mut Passes) -> bool {
        let judged = self.knobs.steps_per_batch - 1;
        let shares = self.marks.keeps() && !p.states;
        let mut tokens = p.tokens.iter().peekable();
        for r in &mut p.ran {
            while let Some((_, w)) =
                tokens.next_if(|(request_slot, _)| *request_slot == r.request_slot)
            {
                r.stays.push(*w);
            }
            let right = r
                .submitted_drafts
                .iter()
                .zip(&r.stays)
                .take_while(|(draft, w)| draft == w)
                .count();
            r.stays.truncate(right + 1);
            let o = self.ones[r.request_slot.index()]
                .as_ref()
                .filter(|o| o.root == r.root);
            // `places` has room for a whole batch after a request's last token, so a request that
            // gets this far is over by its length.
            r.known = o.is_some();
            let left = o.map_or(0, |o| {
                let more = if o.open > 0 { r.stays.len() as u32 } else { 0 };
                o.places.saturating_sub(o.pos + more + judged)
            });
            (r.request_continues, r.has_room_for_drafts) = (left > 0, left > 1);
        }
        p.ran
            .iter()
            .any(|r| r.request_continues || shares && r.known && r.fills_a_page(self.knobs.page))
    }

    /// Applies the target output, and takes the draft tokens of the submitted pass for the next
    /// target batch.
    pub(super) fn finish_speculative_batch(
        &mut self,
        h: &mut S,
        clients: &Clients,
    ) -> Result<(), String> {
        let (Some(mut p), Some(s)) = (self.passes.take(), &self.request_slots) else {
            return Ok(());
        };
        let (behind, sent) = (p.behind.take(), p.sent.take());
        p.written = false;
        p.broke.clear();
        let done = match behind {
            Some((_, plan)) => {
                S::kept_tokens(s, &mut p.tokens, &mut self.ends);
                let drafter = p.source.network.clone();
                self.apply_emitted_tokens(&mut p)
                    .and_then(|()| match (drafter, sent) {
                        (Some(drafter), sent) => {
                            // The devices run the pass meanwhile.
                            self.look_up_before(h, &mut p, true);
                            match sent {
                                Some(sent) => self.take_draft_pass(
                                    h,
                                    clients,
                                    (&mut p, &*drafter),
                                    (sent, plan),
                                ),
                                None => Ok(()),
                            }
                        }
                        (None, _) => Ok(()),
                    })
                    .map(|()| {
                        // The pass is over, so its time counts to its batch's: the next one waited
                        // for both.
                        p.learns(plan);
                        self.look_up_drafts(h, &mut p);
                    })
            }
            None => Ok(()),
        };
        // Without a draft network no pass writes anything, and no copy waits for one.
        let ran = behind.is_some() && p.source.is_network();
        // `One::take` may already be that of the next batch, so the finished batch itself says
        // which requests it ran.
        let unwritten = p
            .ran
            .iter()
            .filter(|r| ran && !(p.written && (r.as_foreseen || !r.request_continues)));
        let ended = unwritten
            .filter(|r| self.unwritten(r.request_slot, r.root))
            .count();
        if p.states {
            self.events.states_ended_without_pass(ended);
        }
        for request_slot in p.broke.drain(..) {
            self.invalidate_pages_with_invalid_drafts(h, request_slot);
        }
        // The copies that were due after the batch waited for its pass. If there is none, they are
        // submitted now.
        if ran && sent.is_none() && done.is_ok() {
            let request_continues = p.ran.iter().any(|r| r.request_continues);
            self.submit_transfers_now(h, request_continues);
        }
        self.passes = Some(p);
        done
    }

    /// Applies the judged tokens of the batch: each request that goes on continues from those that
    /// were kept.
    fn apply_emitted_tokens(&mut self, p: &mut Passes) -> Result<(), String> {
        let mut tokens = p.tokens.iter().peekable();
        for r in &mut p.ran {
            let foreseen = (
                std::mem::take(&mut r.request_continues),
                std::mem::take(&mut r.stays),
            );
            while let Some((_, w)) =
                tokens.next_if(|(request_slot, _)| *request_slot == r.request_slot)
            {
                r.stays.push(*w);
            }
            let Some(o) = self.ones[r.request_slot.index()]
                .as_mut()
                .filter(|o| o.root == r.root)
            else {
                continue;
            };
            r.request_continues = true;
            r.as_foreseen = foreseen.0 && foreseen.1 == r.stays;
            if r.searched && !r.as_foreseen {
                // Its text was searched after other tokens than it has.
                o.unlisted_tokens
                    .truncate(o.unlisted_tokens.len().saturating_sub(foreseen.1.len()));
                r.searched = false;
                r.from_text.0.clear();
            }
            o.emitted_tokens.extend_from_slice(&r.stays);
            if std::mem::take(&mut o.open) > 0 {
                if r.stays.is_empty() {
                    return Err(format!(
                        "none of the steps of request {} stays",
                        o.req.number
                    ));
                }
                o.pos += r.stays.len() as u32;
                self.went.submitted_drafts += r.submitted_drafts.len() as u64;
                self.went.accepted_drafts += r.stays.len() as u64 - 1;
            }
        }
        for e in self.ends.drain(..) {
            if let Some(o) = &mut self.ones[e.request_slot.index()] {
                o.ends.push(e.step);
            }
        }
        Ok(())
    }

    /// Indexes the prompts of all requests that hold a slot for the search of draft tokens
    /// ([`TextDrafts::index`]). The devices work meanwhile, and the clients have their tokens.
    pub(super) fn index_prompts(&mut self) {
        let from = self.passes.as_mut().and_then(|p| p.source.text.as_mut());
        let (Some(from), Some(s)) = (from, &self.request_slots) else {
            return;
        };
        let prompts = (0u16..).zip(&self.ones).filter_map(|(slot, o)| {
            let (slot, o) = (RequestSlot(slot), o.as_ref()?);
            let listed = S::request_tokens(s, slot);
            let prompt = listed.get(..o.prompt as usize).unwrap_or(listed);
            Some((slot, o.req.number, prompt))
        });
        from.drafts.index(prompts);
    }

    /// How many tokens of each slot's request are indexed.
    #[cfg(test)]
    pub(crate) fn indexed_tokens(&self) -> Vec<usize> {
        let from = self.passes.as_ref().and_then(|p| p.source.text.as_ref());
        from.map_or(vec![], |from| from.drafts.indexed_tokens())
    }

    /// Gives each request of the batch that continues from a token the draft tokens of its own
    /// text: those that were found in the place of a draft model's ([`Self::look_up_before`]), or
    /// else those behind what a draft model proposed for it, or all without a draft model.
    fn look_up_drafts(&mut self, h: &S, p: &mut Passes) {
        let network = p.source.is_network();
        let (Some(from), Some(s)) = (&mut p.source.text, &self.request_slots) else {
            return;
        };
        let judged = self.knobs.steps_per_batch - 1;
        let most = if network { from.behind } else { judged };
        let (drafts, found) = (&mut from.drafts, &mut from.found);
        for r in p.ran.iter_mut().filter(|r| r.resume_step().is_some()) {
            let Some(o) = self.ones[r.request_slot.index()].as_mut() else {
                continue;
            };
            if let Some((_, prior)) = &from.rule {
                let shares = o.shares.get_or_insert_with(|| AcceptanceCounts::new(prior));
                if !r.submitted_drafts.is_empty() {
                    shares.record_outcome(r.drafts_from, (r.stays.len() as u32).saturating_sub(1));
                }
            }
            let (before, same) = std::mem::take(&mut r.from_text);
            if before.is_empty() {
                o.drafts_from = DraftCandidates {
                    drafter: if network {
                        o.draft_tokens.len() as u32
                    } else {
                        0
                    },
                    ..DraftCandidates::default()
                };
                let text = (
                    S::request_tokens(s, r.request_slot),
                    if r.searched { &[][..] } else { &r.stays[..] },
                );
                let limits = (judged, most);
                let Some(same) = o.propose_from_text(drafts, r.request_slot, text, limits, found)
                else {
                    continue;
                };
                found.truncate(h.fitting(found));
                (o.drafts_from.text, o.drafts_from.same) = (found.len() as u32, same);
                o.draft_tokens.append(found);
            } else {
                o.drafts_from = DraftCandidates {
                    drafter: 0,
                    text: before.len() as u32,
                    same,
                };
                o.draft_tokens = before;
            }
            let judged_by = from.rule.as_ref().zip(o.shares.as_ref());
            o.wanted = judged_by.map(|((rule, _), shares)| {
                rule.worth_a_prompt_token(o.drafts_from, shares, &self.plans)
            });
        }
    }

    /// **Before the pass of a draft model goes**, searches the text of each request of the batch
    /// that continues from a token, where a match can be long enough to take the model's place
    /// ([`FromText::before`]), and notes the draft tokens of those that take them from there.
    /// `all`: every request that was not searched yet. If not, the search stops at the first one
    /// that takes none, since the pass must run for it anyway. One without room for a draft token
    /// is passed over.
    fn look_up_before(&mut self, h: &S, p: &mut Passes, all: bool) {
        let (Some(from), Some(s)) = (&mut p.source.text, &self.request_slots) else {
            return;
        };
        let Some(least) = from.before else { return };
        let judged = self.knobs.steps_per_batch - 1;
        for r in p
            .ran
            .iter_mut()
            .filter(|r| !r.searched && r.has_room_for_drafts && r.resume_step().is_some())
        {
            let Some(o) = self.ones[r.request_slot.index()]
                .as_mut()
                .filter(|o| o.root == r.root)
            else {
                continue;
            };
            r.searched = true;
            let text = (S::request_tokens(s, r.request_slot), &r.stays[..]);
            let (found, same) = &mut r.from_text;
            *same = o
                .propose_from_text(
                    &mut from.drafts,
                    r.request_slot,
                    text,
                    (judged, judged),
                    found,
                )
                .unwrap_or(0);
            found.truncate(if *same < least { 0 } else { h.fitting(found) });
            if found.is_empty() && !all {
                return;
            }
        }
    }

    /// Counts a refused pass for the requests of `p`, and reports it on stderr the first time for
    /// each reason. The answers are right without the pass, so otherwise only their speed would
    /// show it.
    fn draft_pass_refused(&mut self, p: &mut Passes, why: String) {
        if let Some(line) = p.refused.first_of(&why, p.ran.len(), p.states) {
            self.reports.say(format_args!("{line}"));
        }
        self.events.record_draft_pass(Some(why));
    }

    /// Submits the pass after a batch; `behind` is that batch's number and plan. `None`: there is
    /// no pass, or it was refused. A refused pass costs no token of an answer. But its requests get
    /// no draft tokens, and under a model that keeps states none of their states is kept from there
    /// on ([`BatchScheduler::unwritten`]), so their next questions read those tokens again.
    fn send_draft_pass(
        &mut self,
        h: &mut S,
        (p, drafter): (&mut Passes, &dyn Drafter),
        behind: (InvocationIdWire, u32),
    ) -> Result<Option<InvocationIdWire>, String> {
        let (invocation, plan) = behind;
        self.fill_draft_batch(p, invocation);
        let sent = match drafter.prepare_draft_pass(plan, &p.batch) {
            Ok(Some(pass)) => h.propose(&pass),
            Ok(None) => {
                self.events.record_no_draft_pass();
                return Ok(None);
            }
            Err(why) => {
                self.draft_pass_refused(p, why);
                return Ok(None);
            }
        };
        match sent {
            Ok(sent) => {
                self.pace.pass_went();
                self.events.record_draft_pass(None);
                Ok(Some(sent))
            }
            Err(CallErrWire::Refused(why)) if why != Why::Faulted => {
                self.draft_pass_refused(p, format!("{why:?}"));
                Ok(None)
            }
            // The session itself says why it stopped.
            Err(_) => Err("a draft pass".into()),
        }
    }

    /// Waits for pass `sent`, which followed a batch of plan `plan`, and takes its draft tokens.
    fn take_draft_pass(
        &mut self,
        h: &mut S,
        clients: &Clients,
        (p, drafter): (&mut Passes, &dyn Drafter),
        (sent, plan): (InvocationIdWire, u32),
    ) -> Result<(), String> {
        let _woken = clients.wake_owed();
        // Copies are submitted while the pass runs, since nothing may come between a batch and its
        // pass, and the next batch waits for both alike. By now the session counts the pages of
        // requests that ended as free, though the pass may still use a position there. This
        // scheduler hands none of them out before the wait below. Nor does the pass meet a copy: on
        // a queue of their own copies move no byte that the pass reads or writes
        // (`copy_stream_eligible`). And passes of a page's next owner read none of the positions
        // that were written before it got the page (`PassedPositions::right`).
        self.submit_transfers_beside_pass(h);
        self.pace.pass_waits();
        let waited = h.wait_for(sent);
        self.pace.pass_came();
        // Without its end it is unknown when its pages may be used again.
        if let Err(why) = waited {
            return Err(format!("pass {} did not finish: {why:?}", sent.0));
        }
        let left = match h.proposals(sent) {
            Some(left) => left,
            None if !drafter.proposes_draft_tokens(plan) => vec![],
            None => {
                self.events
                    .record_draft_pass(Some("it left nothing".into()));
                return Ok(());
            }
        };
        p.written = true;
        let judged = self.knobs.steps_per_batch - 1;
        let (ran, batch, broke) = (&p.ran, &p.batch, &mut p.broke);
        drafter.read_draft_outputs(
            plan,
            batch,
            &left,
            &mut |batch_index,
                  DraftOutput {
                      token_ids: mut draft_tokens,
                      has_invalid_output,
                  }| {
                let i = batch_index.index();
                if has_invalid_output {
                    self.events.record_invalid_draft_row();
                    broke.extend(
                        ran.get(i)
                            .filter(|r| r.request_continues)
                            .map(|r| r.request_slot),
                    );
                }
                // A request that is over by these tokens takes no draft tokens, nor does one that
                // continues from other tokens than the pass was given.
                if has_invalid_output
                    || batch.requests[i].resume_step.is_none()
                    || !(ran[i].request_continues && ran[i].as_foreseen)
                {
                    return;
                }
                let Some(o) = &mut self.ones[ran[i].request_slot.index()] else {
                    return;
                };
                // `places` has room for a whole batch after a request's last token.
                let left = o.places.saturating_sub(o.pos + 1 + judged).min(judged);
                draft_tokens.truncate(h.fitting(&draft_tokens).min(left as usize));
                o.draft_tokens = draft_tokens;
            },
        );
        Ok(())
    }

    /// Fills in the finished batch as the input of its pass. **The position in the last place of a
    /// page is made without the token after it**, with [`BEHIND_A_PAGE`] in its place: that token
    /// is in the next page, so a cached page would otherwise depend on text that a later request
    /// which continues from it need not have. The draft tokens behind it are made from the real
    /// one, if the network can ([`Drafter::drafts_behind_a_page`]).
    fn fill_draft_batch(&self, p: &mut Passes, invocation: InvocationIdWire) {
        let k = self.knobs;
        // A network that makes a position from the model's own output there does not depend on the
        // token after it.
        let needs_next = p.needs_next_token();
        let behind_a_page = p.source.drafts_behind_a_page();
        p.batch.invocation = invocation;
        p.batch.requests.resize_with(p.ran.len(), || DraftRequest {
            batch_index: BatchIndex(0),
            first: 0,
            step_inputs: vec![],
            resume_step: None,
            resume_token: PassValue::Number(0),
        });
        for ((n, r), request) in (0u32..).zip(&p.ran).zip(&mut p.batch.requests) {
            (request.batch_index, request.first) = (BatchIndex(n), r.first);
            request.step_inputs.clear();
            let ends_page =
                |j: u32| needs_next && k.page > 0 && (r.first + j + 1).is_multiple_of(k.page);
            request.step_inputs.extend((0..r.steps).map(|j| {
                if ends_page(j) {
                    PassValue::Number(BEHIND_A_PAGE)
                } else {
                    r.behind(j)
                }
            }));
            let room = r.listed.saturating_mul(k.page).min(k.places);
            // It wants no draft token of the pass if its text gave some, or if it has no room for
            // any.
            let wants = r.has_room_for_drafts && r.from_text.0.is_empty();
            let goes_on = r
                .resume_step()
                .filter(|f| wants && (behind_a_page || !ends_page(*f)));
            let reach = |f: u32| r.first + f + 1 + p.past;
            request.resume_step = goes_on.filter(|f| reach(*f) <= room);
            request.resume_token = request
                .resume_step
                .map_or(PassValue::Number(0), |f| r.behind(f));
            // The drafter is not asked for a request without the page that its pass would write
            // into. At the end of its answer a request needs none.
            let may_have = self.ones[r.request_slot.index()]
                .as_ref()
                .map_or(0, |o| o.most.saturating_mul(k.page).min(k.places));
            if goes_on.is_some_and(|f| reach(f) > room && reach(f) <= may_have) {
                self.events.not_drafted_without_page();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Refusals;

    /// **A refused pass is reported once for each reason**, with what it costs, and not at each
    /// step.
    #[test]
    fn each_reason_for_a_refused_pass_is_said_once() {
        let mut said = Refusals::default();
        let line = said
            .first_of("BadBinding", 32, true)
            .expect("the first one is said");
        assert!(
            line.contains("BadBinding")
                && line.contains("32 requests")
                && line.contains("no recurrent state")
        );
        assert_eq!(said.first_of("BadBinding", 32, true), None);
        let other = said
            .first_of("NotLive", 2, false)
            .expect("another reason is said");
        assert!(other.contains("NotLive") && !other.contains("recurrent state"));
    }
}
