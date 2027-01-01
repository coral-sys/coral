//! **Auxiliary inputs of requests in the batch scheduler, such as pictures**: which plan a batch
//! takes, when an auxiliary input is computed, and which request waits for one.
//!
//! Some tokens of a prompt stand for an auxiliary input ([`One::groups`]). A batch of its own
//! computes the input once and leaves the result in a unit of a store; it is ready then, and the
//! tokens that stand for it read it there. All of an input's tokens go into one batch, and only
//! into one of a plan that takes the units' numbers ([`AuxInputPlans::reader_plan_sizes`]). Beside
//! them stand tokens of other requests as in any batch.
//!
//! - **Before the next batch is picked** the session is asked for the inputs that the next pieces
//!   of prompts read, the oldest request first ([`BatchScheduler::values_go`]). A piece reads no
//!   more inputs than there are units, so the first of them always gets all of its own.
//! - **Between two batches that compute an auxiliary input goes one of tokens**, if any request can
//!   run: so a decoding request waits for one input at a time, however many requests have one.
//! - **An input that was computed is read before its unit is given on**, where the piece that reads
//!   it can run. The session gives the unit of a younger request to an older one, and an older one
//!   may ask later: its input lies further on in its prompt than a batch reaches. Then the younger
//!   one's would be computed twice. So the next one is not asked for while every unit holds one
//!   that is still to be read ([`BatchScheduler::all_to_be_read`]).
//! - **A piece goes in up to the first input that is not ready, where that takes fewer steps**:
//!   with two pictures the first one's tokens go in while the second is computed, if the plans for
//!   the two pieces have together fewer steps than the one for both. Else the piece waits until all
//!   of its inputs are ready.
//! - **The next input is computed at once** where every request waits for one that is not ready,
//!   and behind an input of a request whose piece waits for more, though others are decoding: a
//!   batch of tokens between them would delay the piece and bring each decoding request one token.
//!   So those who are decoding wait for the inputs of one piece and the batch that reads them, and
//!   a piece beside them is no longer than
//!   [`coral_server_scheduling_policy::SchedulingPolicy::most_beside_answers`]
//!   ([`BatchScheduler::next_at_once`]).
//! - **Where many requests wait, the inputs of several are computed in a row and one batch reads
//!   them all**, from then on until none of those who waited then is left. Who comes later waits
//!   for its own batch ([`coral_server_scheduling_policy::SchedulingPolicy::inputs_together`]).
//! - **A request that waits for an input holds back no other**: the others go on, by the plans of
//!   tokens if no request of the batch reads an input, or by one that takes the units' numbers
//!   where that has fewer steps and holds them all ([`BatchScheduler::least`]).
//! - **A few decoding requests are left out of a batch that reads an input, where it then takes a
//!   smaller plan**: with 31 of them beside a question of 292 tokens with a picture the plan of 320
//!   steps lacks three. They go on with the next batch ([`BatchScheduler::leaves_out`]).
//! - A server without such plans is asked once an iteration whether it has them, and does all else
//!   as it did.
use super::passes::Passes;
use super::{answer, One, Out, BatchScheduler};
use crate::clients::Clients;
use crate::BatchExecutor;
use coral_server_scheduling_policy::active_requests::RequestAsk;
use coral_runtime_requests::{
    AuxiliaryInputKind, CallErrWire, PlanLimits, ReqIdWire, RequestSlot, CallRefusalWire as Why,
};

/// What the start says of the auxiliary inputs of one kind that requests have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuxInputPlans {
    /// The plan that computes one.
    pub plan: u32,
    /// The kind, by its place in the decode rule's links.
    pub kind: AuxiliaryInputKind,
    /// The units of its store.
    pub units: u32,
    /// So many tokens of a prompt stand for one input.
    pub tokens_per_value: u32,
    /// The plans of batches in which a request reads one, by their numbers, as the scheduler's
    /// other plans are listed.
    pub reader_plan_sizes: Vec<Option<PlanLimits>>,
}

/// Which plans a batch is picked for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum For {
    /// Requests that read no auxiliary input.
    Tokens,
    /// Requests some of which read one.
    Values,
}

/// Its state, kept from iteration to iteration.
#[derive(Default)]
pub(super) struct Values {
    of: Option<AuxInputPlans>,
    /// The next pieces that read an auxiliary input, the oldest request's first.
    next: Vec<(ReqIdWire, u32, u32)>,
    /// The request slots of those whose inputs are not all ready.
    missing_aux_inputs: Vec<RequestSlot>,
    /// The last batch computed an auxiliary input.
    last: bool,
    /// The request slot of the request whose input was computed last.
    of_slot: Option<RequestSlot>,
    /// So many batches in a row computed one, up to the last batch.
    in_a_row: u32,
    /// The next one was not asked for, since each unit holds one that is still to be read
    /// ([`BatchScheduler::all_to_be_read`]).
    held_back: bool,
    /// The requests that waited for their auxiliary inputs at once when they were many, as long as
    /// an input of theirs is missing ([`coral_server_scheduling_policy::InputsTogether`]). Nobody
    /// joins them later.
    aux_burst: Vec<ReqIdWire>,
    /// The request slots of the decoding requests that are left out of the next batch, and of those
    /// that were left out of the last one.
    left_out: Vec<RequestSlot>,
    left_out_last: Vec<RequestSlot>,
}

/// How many of `decoding` requests are left out, so that a batch of `steps` steps goes by a plan of
/// `smaller` steps and not of `size`. `None`: that would be none, or more than there are, or they
/// would lose more than all gain. A batch takes as long as its plan has steps: all decoding
/// requests gain the steps that it is smaller by, and each that is left out loses one such batch.
fn pays(steps: u64, size: u64, smaller: u64, decoding: u64) -> Option<u64> {
    let (out, less) = (steps.checked_sub(smaller)?, size.checked_sub(smaller)?);
    ((1..=decoding).contains(&out) && less * decoding > out * smaller).then_some(out)
}

impl Values {
    pub(super) fn plans(&self) -> &[Option<PlanLimits>] {
        self.of.as_ref().map_or(&[], |v| &v.reader_plan_sizes)
    }

    /// Whether an input was not asked for, since every unit holds one that is still to be read.
    pub(super) fn held_back(&self) -> bool {
        self.held_back
    }

    /// Whether the last batch computed an auxiliary input. Asked once behind each.
    pub(super) fn just_went(&mut self) -> bool {
        std::mem::take(&mut self.last)
    }

    /// A batch of tokens was submitted.
    pub(super) fn tokens_went(&mut self) {
        self.in_a_row = 0;
        self.left_out_last = std::mem::take(&mut self.left_out);
    }

    /// Plan `plan` is one of tokens alone.
    pub(super) fn of_tokens(&self, plan: u32) -> bool {
        !self.of.as_ref().is_some_and(|v| {
            v.plan == plan
                || v.reader_plan_sizes
                    .get(plan as usize)
                    .is_some_and(Option::is_some)
        })
    }
}

impl One {
    /// The tokens that stand for an auxiliary input and did not go in yet.
    fn group(&self) -> Option<(u32, u32)> {
        self.groups
            .iter()
            .copied()
            .find(|(_, behind)| *behind > self.pos)
    }

    /// What the rule for the next batch asks of it, for a batch of the plans `of`.
    pub(super) fn asks_for(&self, of: For) -> RequestAsk<'_> {
        let all = self.asks();
        // In front of the first input that it may not read.
        let lies = if of == For::Values {
            self.aux_ready_end
        } else {
            0
        };
        let end = self
            .groups
            .iter()
            .find(|(first, behind)| *behind > self.pos && *first >= lies);
        let Some((end, _)) = end.copied() else {
            return RequestAsk {
                groups: &self.groups,
                ..all
            };
        };
        let stop = if all.stop > self.pos {
            all.stop.min(end)
        } else {
            end
        };
        RequestAsk {
            runs: all.runs && end > self.pos,
            stop,
            groups: &self.groups,
            ..all
        }
    }

    /// It could run, and its next token reads an input that is ready.
    pub(super) fn waits_with_value(&self) -> bool {
        self.runs
            && self.aux_ready_end > self.pos
            && self.group().is_some_and(|(first, _)| first == self.pos)
    }

    /// Whether one of its next `take` tokens reads an auxiliary input.
    fn reads(&self, take: u32) -> bool {
        self.group()
            .is_some_and(|(first, _)| self.pos + take > first)
    }
}

impl<S: BatchExecutor> BatchScheduler<S> {
    /// Requests have auxiliary inputs, which these plans compute and read. `Err`: no batch could
    /// take all tokens of one beside a running request in every other request slot, so one could
    /// wait until others have ended.
    pub fn with_values(mut self, v: AuxInputPlans) -> Result<Self, String> {
        let request_slots = self.ones.len() as u64;
        let need = u64::from(v.tokens_per_value) + request_slots.saturating_sub(1);
        let takes = |p: &PlanLimits| {
            p.takes_prompts
                && p.takes_answers
                && p.takes_silent_steps
                && p.max_requests >= request_slots
                && p.max_steps >= need
        };
        let widest = v
            .reader_plan_sizes
            .iter()
            .flatten()
            .filter(|p| p.max_requests >= request_slots)
            .map(|p| p.max_steps)
            .max();
        if v.units == 0
            || v.tokens_per_value == 0
            || v.tokens_per_value > self.knobs.chunk
            || !v.reader_plan_sizes.iter().flatten().any(takes)
        {
            return Err(format!(
                "a value of {} tokens needs a unit and a batch that takes all of them beside {request_slots} requests, {need} steps: there are {} units, a piece has at most {} tokens, and the widest plan for them and so many requests {} steps",
                v.tokens_per_value,
                v.units,
                self.knobs.chunk,
                widest.unwrap_or(0)
            ));
        }
        self.events.count_more_plans(&v.reader_plan_sizes)?;
        self.values.of = Some(v);
        Ok(self)
    }

    /// Which tokens of the prompt of `req` stand for an auxiliary input: from the first of each
    /// pair on, before the second.
    pub(super) fn groups_of(&self, h: &S, req: ReqIdWire, prompt: u32) -> Vec<(u32, u32)> {
        let mut groups = vec![];
        let Some(v) = &self.values.of else {
            return groups;
        };
        let mut from = 0;
        while from < prompt {
            // A piece that may read no input ends in front of the next one.
            let first = h.piece_end(req, from, prompt, v.kind, 0);
            if first >= prompt {
                break;
            }
            from = first + v.tokens_per_value;
            groups.push((first, from));
        }
        groups
    }

    /// **The auxiliary inputs of ended requests are released**, asked as a request comes that has
    /// one. The session does it where it is asked for the next input, and nobody asks while every
    /// input is ready: without this, each of many requests with one input would leave its tokens
    /// and its input there. No piece is named, so no batch is submitted. The session keeps the
    /// auxiliary inputs of live requests, and of those that end before the next such request comes.
    pub(super) fn release_ended_aux_inputs(&self, h: &mut S) -> Result<(), String> {
        let Some(v) = &self.values.of else {
            return Ok(());
        };
        answer(
            "the auxiliary inputs of ended requests",
            h.values_for(v.plan, v.kind, v.units, &[]),
        )
        .map(|_| ())
    }

    /// Finds the next pieces that read an auxiliary input, and how far each may go: up to the first
    /// one that is not ready. Whether some lacks one.
    pub(super) fn look_for_values(&mut self, h: &S) -> bool {
        let Some(v) = &self.values.of else {
            return false;
        };
        self.values.next.clear();
        self.values.missing_aux_inputs.clear();
        let widest = v
            .reader_plan_sizes
            .iter()
            .flatten()
            .map(|p| p.max_steps)
            .max()
            .unwrap_or(0);
        // Each decoding request has a step in every batch beside.
        let decoding = self
            .ones
            .iter()
            .flatten()
            .filter(|o| !o.is_through() && o.pos >= o.prompt)
            .count() as u64;
        let sizes = &v.reader_plan_sizes;
        let size = |steps: u32| {
            let all = sizes
                .iter()
                .flatten()
                .filter(|p| p.takes_prompts && p.takes_silent_steps)
                .map(|p| p.max_steps);
            all.filter(|n| *n >= u64::from(steps) + decoding)
                .min()
                .unwrap_or(u64::MAX)
        };
        // A batch beside answers may hold less, but always one input.
        let beside = self
            .policy
            .most_beside_answers(self.writing())
            .filter(|_| decoding > 0)
            .map_or(u32::MAX, |n| n.max(v.tokens_per_value));
        let most = u32::try_from(widest)
            .unwrap_or(u32::MAX)
            .min(self.knobs.chunk)
            .min(beside);
        for request_slot in &self.slots_oldest_first {
            let Some(o) = &mut self.ones[request_slot.index()] else {
                continue;
            };
            o.aux_ready_end = 0;
            let Some((first, _)) = o.group() else {
                continue;
            };
            // As far as one batch goes, but for an input that it would cut.
            let far = o.prompt.min(o.pos.saturating_add(most));
            let far = o
                .groups
                .iter()
                .find(|(a, b)| *a < far && far < *b)
                .map_or(far, |(a, _)| *a);
            if far <= first {
                continue;
            }
            let to = h.piece_end(o.req, o.pos, far, v.kind, v.units);
            self.values.next.push((o.req, o.pos, to));
            // The first token of an input that is not ready. In front of it the piece may go, with
            // the inputs before that one.
            let lacks = o.groups.iter().filter(|(a, b)| *b > o.pos && *a < to);
            let lacks = lacks
                .map(|(a, b)| (*a, *b))
                .find(|(a, b)| !h.aux_inputs_ready(o.req, *a, *b, v.kind));
            match lacks {
                None => o.aux_ready_end = to,
                Some((a, _)) => {
                    // In two pieces only if their plans have together fewer steps than the one for
                    // all of it: an empty step costs as much as a full one.
                    let two = size(a - o.pos).saturating_add(size(to - a));
                    o.aux_ready_end = if a > first && two < size(to - o.pos) {
                        a
                    } else {
                        0
                    };
                    self.values.missing_aux_inputs.push(*request_slot);
                }
            }
        }
        // A burst ends with its last request whose input is missing, also where that request ended
        // by another way.
        let v = &mut self.values;
        let missing = |req: &ReqIdWire| {
            let of = |s: &RequestSlot| self.ones[s.index()].as_ref().map(|o| o.req);
            v.missing_aux_inputs.iter().any(|s| of(s) == Some(*req))
        };
        v.aux_burst.retain(missing);
        !v.missing_aux_inputs.is_empty()
    }

    /// Behind a batch that computed an auxiliary input the next one is computed, with no batch of
    /// tokens between them. Asked behind [`Self::look_for_values`].
    pub(super) fn next_at_once(&mut self) -> bool {
        let burst = self.continue_aux_burst();
        let v = &self.values;
        // Its piece waits for all of its inputs, and the next one that is not ready is its own.
        let its_own = v
            .missing_aux_inputs
            .first()
            .copied()
            .filter(|s| v.of_slot == Some(*s));
        let waits = its_own
            .and_then(|s| self.ones[s.index()].as_ref())
            .is_some_and(|o| o.aux_ready_end == 0);
        waits || burst || self.only_waits()
    }

    /// Many requests waited for a batch that reads their auxiliary inputs, and the next input is
    /// computed too before that batch goes: one batch for several takes less time than one for
    /// each, and the last request of the burst waits for all of them. The burst goes on where fewer
    /// are left than began it, and ends once no input of theirs is missing
    /// ([`Self::look_for_values`]). A request that comes later is none of them: its input beside
    /// theirs would make the batch longer that the last of them waits for.
    fn continue_aux_burst(&mut self) -> bool {
        let Some(together) = self.policy.inputs_together() else {
            return false;
        };
        let v = &self.values;
        let ready = |s: &&RequestSlot| {
            let one = self.ones[s.index()].as_ref();
            !v.missing_aux_inputs.contains(s)
                && one.is_some_and(|o| o.aux_ready_end > 0 && o.group().is_some())
        };
        let wait =
            v.missing_aux_inputs.len() + self.slots_oldest_first.iter().filter(ready).count();
        if v.aux_burst.is_empty() && wait >= together.waiting {
            let of = |s: &RequestSlot| self.ones[s.index()].as_ref().map(|o| o.req);
            self.values.aux_burst = v.missing_aux_inputs.iter().filter_map(of).collect();
        }
        // The oldest request goes first, so a later one has no turn before the last of them.
        !self.values.aux_burst.is_empty() && self.values.in_a_row < together.in_a_row
    }

    /// Every request waits for an auxiliary input that is not ready, and none of its inputs may go
    /// in: nobody is decoding, and no prompt goes on. Which request can run is not known here yet,
    /// so it is asked of all that have steps to make.
    fn only_waits(&self) -> bool {
        let waits = |(s, o): (&RequestSlot, &One)| {
            o.pos < o.prompt && o.aux_ready_end == 0 && self.values.missing_aux_inputs.contains(s)
        };
        let all = self
            .slots_oldest_first
            .iter()
            .filter_map(|s| Some((s, self.ones[s.index()].as_ref()?)));
        !self.values.missing_aux_inputs.is_empty()
            && all.filter(|(_, o)| !o.is_through()).all(waits)
    }

    /// **As many inputs are ready and still to be read as there are units**, each by a piece that
    /// can run. Another one would take the place of one of them. One that several pieces read is
    /// counted for each, so with several units the next may be asked for a batch later than it
    /// could. A piece that lacks pages counts for nothing: whoever waits for the unit may hold
    /// them. Asked behind [`Self::look_for_values`].
    fn all_to_be_read(&self) -> bool {
        let units = self.values.of.as_ref().map_or(0, |v| v.units as usize);
        let to_read = |o: &One| {
            let ready = |g: &&(u32, u32)| g.1 > o.pos && g.0 < o.aux_ready_end;
            o.groups.iter().filter(ready).count()
        };
        let can = self.ones.iter().flatten().filter(|o| o.runs);
        can.map(to_read).sum::<usize>() >= units
    }

    /// **The next auxiliary input that a next piece reads and that is not ready is computed**, by a
    /// batch of its own. `false`: none is, since all are ready, since no unit is free before those
    /// in front ran, or since as many batches are in flight as may be. `over`: also where it takes
    /// the place of one that is still to be read. That is for a batch that could not go otherwise.
    pub(super) fn values_go(
        &mut self,
        h: &mut S,
        clients: &Clients,
        over: bool,
    ) -> Result<bool, String> {
        self.values.held_back = false;
        while self.look_for_values(h) {
            if !over && self.all_to_be_read() {
                self.values.held_back = true;
                return Ok(false);
            }
            let Some(v) = &self.values.of else {
                return Ok(false);
            };
            let (plan, kind, units) = (v.plan, v.kind, v.units);
            let began = self.pace.now();
            match h.values_for(plan, kind, units, &self.values.next) {
                Ok(Some(invocation)) => {
                    self.events.went(invocation, plan, std::iter::empty());
                    self.out.push_back(Out {
                        invocation,
                        plan,
                        prompt: 0,
                        before: 0,
                        sent_at: None,
                    });
                    self.pace.went(plan, false);
                    self.pace.submission_began(began);
                    self.went.aux_input_batches += 1;
                    self.values.last = true;
                    self.values.in_a_row += 1;
                    self.values.of_slot = self.values.missing_aux_inputs.first().copied();
                    (self.idle, self.stands) = (0, 0);
                    return Ok(true);
                }
                Ok(None) | Err(CallErrWire::Refused(Why::Full)) => return Ok(false),
                // The first that lacks one has an auxiliary input that the plan does not take.
                Err(CallErrWire::Refused(why)) if why != Why::Faulted => {
                    self.events.refused(&format!("{why:?}"));
                    let request_slot = self.values.missing_aux_inputs[0];
                    self.unserved(
                        h,
                        clients,
                        request_slot.index(),
                        &format!("one of its auxiliary inputs was refused: {why:?}"),
                    );
                }
                Err(e) => return answer("a batch of a value", Err(e)).map(|()| false),
            }
        }
        Ok(false)
    }

    /// The oldest batch is over, and its time is none of a batch of tokens. The time of the one
    /// behind it counts from now.
    pub(super) fn completed_untimed(&mut self) {
        if let Some(t) = &mut self.batch_times {
            t.completed_untimed();
        }
    }

    /// The oldest batches in flight that compute an auxiliary input are over. They have no tokens,
    /// so the request slots do not hear of them. Whether there was one.
    pub(super) fn values_over(&mut self, h: &mut S) -> Result<bool, String> {
        let Some(own) = self.values.of.as_ref().map(|v| v.plan) else {
            return Ok(false);
        };
        let mut some = false;
        while let Some(invocation) = self
            .out
            .front()
            .filter(|o| o.plan == own)
            .map(|o| o.invocation)
        {
            answer("a wait for a value", h.wait_for(invocation))?;
            self.out.pop_front();
            self.events.back(invocation);
            let ran = self.pace.record_arrival();
            self.events.value_over(ran);
            self.completed_untimed();
            self.passes
                .iter_mut()
                .for_each(Passes::completed_without_tokens);
            for l in self
                .departed
                .extract_if(.., |l| l.until <= Some(invocation))
                .collect::<Vec<_>>()
            {
                self.gets_over(l.one);
            }
            some = true;
        }
        Ok(some)
    }

    /// The plan of the next batch, and what each request runs ([`Self::pick_for`]): one that takes
    /// the units' numbers if some request reads an auxiliary input, else as if nobody had one, but
    /// for [`Self::least`].
    pub(super) fn pick(&mut self) -> Option<u32> {
        self.values.left_out.clear();
        if self.values.of.is_some() && self.ones.iter().flatten().any(|o| o.aux_ready_end > 0) {
            let plan = self.pick_for(For::Values);
            let reads = |(request_slot, take): (&RequestSlot, &u32)| {
                self.ones[request_slot.index()]
                    .as_ref()
                    .is_some_and(|o| o.reads(*take))
            };
            if plan.is_some() && self.slots_oldest_first.iter().zip(&self.shares).any(reads) {
                return plan.map(|p| self.leaves_out(p));
            }
        }
        let plan = self.pick_for(For::Tokens);
        plan.map(|p| self.least(p))
    }

    /// **The next smaller plan for the batch that was picked for `plan`, without a few decoding
    /// requests**, or `plan`. As a batch takes as long as its plan has steps, what all decoding
    /// requests gain by the smaller one is more than what those lose that are left out ([`pays`]).
    /// The youngest are left out, and none of two batches in a row.
    fn leaves_out(&mut self, plan: u32) -> u32 {
        let using = self.values.plans();
        let Some(size) = using
            .get(plan as usize)
            .and_then(Option::as_ref)
            .map(|p| p.max_steps)
        else {
            return plan;
        };
        let steps: u64 = self.shares.iter().map(|n| u64::from(*n)).sum();
        let writes = |s: &RequestSlot| {
            self.ones[s.index()]
                .as_ref()
                .is_some_and(|o| o.pos >= o.prompt)
        };
        let who: Vec<usize> = (0..self.slots_oldest_first.len())
            .filter(|i| self.shares.get(*i) == Some(&1) && writes(&self.slots_oldest_first[*i]))
            .collect();
        let decoding = who.len() as u64;
        let requests = self.shares.iter().filter(|n| **n > 0).count() as u64;
        let smaller = |p: &PlanLimits| {
            let out = pays(steps, size, p.max_steps, decoding)
                .filter(|out| p.max_requests >= requests - out)?;
            (p.takes_prompts && p.takes_silent_steps).then_some(out as usize)
        };
        let plans = (0u32..)
            .zip(using)
            .filter_map(|(i, p)| Some((p.as_ref()?.max_steps, i, smaller(p.as_ref()?)?)));
        let Some((_, least, out)) = plans.max() else {
            return plan;
        };
        let may = |i: &usize| {
            !self
                .values
                .left_out_last
                .contains(&self.slots_oldest_first[*i])
        };
        let leave: Vec<usize> = who.into_iter().rev().filter(may).take(out).collect();
        if leave.len() < out {
            return plan;
        }
        for i in leave {
            self.shares[i] = 0;
            self.values.left_out.push(self.slots_oldest_first[i]);
        }
        least
    }

    /// **The plan with the fewest steps for the batch that was picked for `plan`**, a plan of
    /// tokens: that one, or one that takes the units' numbers and has fewer. A request that reads
    /// no input may go there too, and a plan's empty steps cost as much as full ones. What each
    /// request runs stays as it was picked.
    fn least(&self, plan: u32) -> u32 {
        let at = |i: u32| self.plans.get(i as usize).and_then(Option::as_ref);
        let Some(picked) = at(plan).map(|p| p.max_steps) else {
            return plan;
        };
        let requests = self.shares.iter().filter(|n| **n > 0).count() as u64;
        let steps: u64 = self.shares.iter().map(|n| u64::from(*n)).sum();
        let holds = |p: &PlanLimits| {
            p.takes_prompts
                && p.takes_answers
                && p.takes_silent_steps
                && p.max_requests >= requests
                && (steps..picked).contains(&p.max_steps)
        };
        let told = (0u32..)
            .zip(self.values.plans())
            .filter_map(|(i, p)| Some((p.as_ref().filter(|p| holds(p))?.max_steps, i)));
        told.min().map_or(plan, |(_, i)| i)
    }

    /// The session refused a batch since an input had left its unit: it is asked for again, and no
    /// request is ended for it.
    pub(super) fn value_left(&self, why: Why) -> bool {
        why == Why::NotStored && self.reads_a_value()
    }

    /// Some request of the batch that is picked reads an auxiliary input.
    pub(super) fn reads_a_value(&self) -> bool {
        self.values.of.is_some() && self.ones.iter().flatten().any(|o| o.reads(o.take))
    }
}

#[cfg(test)]
#[path = "values_tests.rs"]
mod tests;
