//! **A scheduler that preempts each request once** ([`Preempting`]): after so many tokens a request
//! loses its request slot and goes to the end of the line, and later it is taken back. The session
//! gives the root of a later run of its text (`BatchExecutor::set_aside`), which takes in the
//! prompt and the tokens that the client has, from the first on.
//!
//! It is as small as one can be: one record at a time, one step a request in it. Coral's session
//! checks each call, so a mistake here is refused or keeps somebody waiting, and gives nobody a
//! wrong token.
use crate::card::{open, Session};
use coral_server_worker::wire::tensor::{of_u32s, words};
use coral_server_worker::wire::{
    EndWire, NamedTensorWire, PlanLimits, ReqIdWire, RequestSlot, RequestWire, ServerEndReason,
    StepIdWire, StreamItemWire, SubmitErrorWire,
};
use coral_server_worker::{
    BatchExecutor, Clients, ItemStream, NextIteration, PendingAdmission, RequestQueue, Scheduler,
};
use std::collections::{BTreeMap, VecDeque};

/// The rows of a page, where the model keeps none: no request comes that far.
const CELLS: u32 = 1 << 15;

/// A request on its way.
struct One {
    /// The root of the run that it has now, and before it those of the runs that are over.
    roots: Vec<StepIdWire>,
    /// The rows that this run takes in from the host: the prompt, and the tokens said before it.
    input: u64,
    /// The steps of this run so far.
    ran: u64,
    /// All tokens so far.
    said: usize,
    /// It was taken out in its prompt.
    taken_out: bool,
}

/// The scheduler, over the session `S`.
pub struct Preempting<S: BatchExecutor> {
    plans: Vec<Option<PlanLimits>>,
    slots: usize,
    /// After how many tokens a request is preempted.
    after: usize,
    line: VecDeque<One>,
    requests_by_slot: BTreeMap<RequestSlot, One>,
    active: S::ActiveRequests,
    /// How many were preempted.
    pub preemptions: usize,
    /// After so many steps of its prompt a request without a token is taken out once, and starts
    /// its prompt again under the number that it has. 0: nobody is.
    pub in_prompt: u64,
}

impl<S: BatchExecutor> Preempting<S> {
    /// For a session without pages, with these plans and so many request slots.
    ///
    /// # Errors
    /// A session with pages, or one that is lost.
    pub fn new(
        session: &S,
        plans: Vec<Option<PlanLimits>>,
        slots: u16,
        after: usize,
    ) -> Result<Self, String> {
        if !session
            .shape()
            .ok_or("the session gave no step schema")?
            .stores
            .is_empty()
        {
            return Err("this scheduler counts no pages".into());
        }
        let active = session
            .new_active_requests(1, slots.into(), slots, CELLS)
            .ok_or("no request slots")?;
        let (line, requests_by_slot) = (VecDeque::new(), BTreeMap::new());
        Ok(Preempting {
            plans,
            slots: slots.into(),
            after,
            line,
            requests_by_slot,
            active,
            preemptions: 0,
            in_prompt: 0,
        })
    }

    /// The smallest plan with `rows` rows of one step each.
    fn plan_for(&self, rows: u64) -> Result<u32, String> {
        let fits = (0u32..)
            .zip(&self.plans)
            .filter_map(|(at, size)| Some((at, size.as_ref()?)));
        let fits = fits.filter(|(_, size)| {
            size.takes_prompts
                && size.takes_silent_steps
                && size.max_requests >= rows
                && size.max_steps >= rows
        });
        fits.min_by_key(|(_, size)| size.max_requests)
            .map(|(at, _)| at)
            .ok_or(format!("no plan has {rows} rows"))
    }

    /// Each free request slot goes to the first in line, with a place for its state.
    fn fill(&mut self, session: &mut S) -> Result<(), String> {
        while self.requests_by_slot.len() < self.slots {
            let Some(one) = self.line.pop_front() else {
                break;
            };
            let root = *one.roots.last().ok_or("a request has a root")?;
            let slot = session
                .try_admit_request(&mut self.active, root, 1)
                .ok_or("no request slot")?;
            if session
                .try_allocate_pages(&mut self.active, slot, &[], (1, 1))
                .is_none()
            {
                return Err("a request slot is free, and no place for a state".into());
            }
            self.requests_by_slot.insert(slot, one);
        }
        Ok(())
    }

    /// One record of all who have a request slot, from its launch to its tokens.
    fn record(&mut self, session: &mut S, clients: &Clients) -> Result<(), String> {
        let order = S::order(&self.active);
        for slot in &order {
            let one = self
                .requests_by_slot
                .get_mut(slot)
                .ok_or("a request slot without a request")?;
            one.ran += 1;
            if one.ran >= one.input {
                S::set_output_capacity(&mut self.active, *slot, 1);
            }
        }
        let plan = self.plan_for(order.len() as u64)?;
        let mut ends = vec![];
        let sent = session.submit_batch(&mut self.active, plan, &vec![1; order.len()], &mut ends);
        sent.map_err(|e| format!("a record: {e:?}"))?;
        let waited = session.wait_and_maybe_submit(&mut self.active, None, false, &mut ends);
        waited.map_err(|e| format!("a wait: {e:?}"))?;
        let mut back = vec![];
        session
            .deliver_completed_tokens(&mut self.active, &mut back)
            .map_err(|e| format!("the tokens: {e:?}"))?;
        for result in back {
            clients.wake_all(result.wake);
            if result.ended.is_some() || result.over {
                let one = self
                    .requests_by_slot
                    .remove(&result.request_slot)
                    .ok_or("an end of nobody")?;
                for root in one.roots {
                    // Refused: the session has no such step any more.
                    let _gone = session.drop_step(root);
                }
            } else if result.token_id.is_some() {
                let one = self
                    .requests_by_slot
                    .get_mut(&result.request_slot)
                    .ok_or("a token of nobody")?;
                one.said += 1;
                if one.said == self.after {
                    self.preempt(session, result.request_slot)?;
                }
            }
        }
        Ok(())
    }

    /// Those who are so far in their prompt leave their request slots, once each. The session is
    /// told no more than that: the request keeps its root and its number.
    fn take_out_of_prompts(&mut self, session: &mut S) {
        let there = |one: &One| {
            one.ran == self.in_prompt && one.ran < one.input && one.said == 0 && !one.taken_out
        };
        let who: Vec<_> = self
            .requests_by_slot
            .iter()
            .filter(|(_, one)| self.in_prompt > 0 && there(one))
            .map(|(slot, _)| *slot)
            .collect();
        for slot in who {
            let _had_a_row = session.remove_request(&mut self.active, slot);
            if let Some(mut one) = self.requests_by_slot.remove(&slot) {
                (one.ran, one.taken_out) = (0, true);
                self.line.push_back(one);
                self.preemptions += 1;
            }
        }
    }

    /// The request at `slot` is preempted, and stands last in line.
    fn preempt(&mut self, session: &mut S, slot: RequestSlot) -> Result<(), String> {
        // It has a token, it is not over, its record is back and read, and the rule feeds tokens:
        // so nothing is left for which the session says no.
        let root = session
            .set_aside(&self.active, slot)
            .ok_or("the session preempts nobody")?;
        let _had_a_row = session.remove_request(&mut self.active, slot);
        let mut one = self
            .requests_by_slot
            .remove(&slot)
            .ok_or("nobody has the request slot")?;
        let (prompt, said) = (
            session.input_token_count(root),
            session.emitted_token_count(root),
        );
        if said != Some(one.said as u64) {
            return Err(format!(
                "its client has {} tokens, and the later run knows {said:?}",
                one.said
            ));
        }
        one.input = prompt.ok_or("a later run without a prompt")? + one.said as u64;
        one.ran = 0;
        one.roots.push(root);
        self.line.push_back(one);
        self.preemptions += 1;
        Ok(())
    }
}

impl<S: BatchExecutor> Scheduler<S> for Preempting<S> {
    fn schedule(
        &mut self,
        session: &mut S,
        clients: &Clients,
        new: Vec<StepIdWire>,
        _gone: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        for root in new {
            let input = session
                .input_token_count(root)
                .ok_or("a request without a prompt")?;
            self.line.push_back(One {
                roots: vec![root],
                input,
                ran: 0,
                said: 0,
                taken_out: false,
            });
        }
        self.fill(session)?;
        if !self.requests_by_slot.is_empty() {
            self.record(session, clients)?;
            self.take_out_of_prompts(session);
        }
        let mut wake = vec![];
        let _all_told = session.deliver_tokens(&mut wake);
        clients.wake_all(wake);
        Ok(NextIteration::Now)
    }

    /// Each record is back before the iteration ends.
    fn may_have_in_flight_work(&self) -> bool {
        false
    }
}

/// Runs, on the model that reads `back` steps back, `asked`, each a prompt and how many tokens it
/// wants, at once with `slots` request slots, and preempts each after `after` tokens. What each
/// client heard, and how many were preempted.
///
/// # Panics
/// Where the session does not start, or a request is refused or does not end as its rule says.
pub fn run(
    back: u64,
    asked: &[(Vec<u32>, u32)],
    slots: u16,
    after: usize,
) -> (Vec<Vec<u32>>, usize) {
    let (session, plans) = open(back, slots);
    let scheduler = Preempting::<Session>::new(&session, plans, slots, after)
        .unwrap_or_else(|e| panic!("the scheduler: {e}"));
    run_on(session, scheduler, asked)
}

/// The same over a session and its scheduler that somebody else made.
///
/// # Panics
/// Where a request is refused or does not end as its rule says.
pub fn run_on<S: BatchExecutor>(
    mut session: S,
    mut scheduler: Preempting<S>,
    asked: &[(Vec<u32>, u32)],
) -> (Vec<Vec<u32>>, usize) {
    let named = |name: &str, w: &[u32]| NamedTensorWire {
        name: name.into(),
        data: of_u32s(w),
    };
    let request = |(prompt, most): &(Vec<u32>, u32)| {
        let params = vec![
            named("max_new", &[*most]),
            named("sampling", &[0, 0, 1f32.to_bits(), 0]),
        ];
        RequestWire {
            inputs: vec![named("prompt", prompt)],
            params,
            rule: 0,
            label: 0,
        }
    };
    let queue = session.intake().expect("a queue");
    let mut answers: Vec<_> = asked.iter().map(|a| queue.ask(request(a))).collect();
    let mut streams: Vec<_> = asked.iter().map(|_| None).collect();
    let mut heard = vec![(vec![], None); asked.len()];
    for _ in 0..2_000 {
        let new = session.admit_waiting().roots();
        let went = scheduler.schedule(&mut session, &Clients::default(), new, &[]);
        went.unwrap_or_else(|e| panic!("an iteration: {e}"));
        for ((answer, stream), one) in answers.iter_mut().zip(&mut streams).zip(asked) {
            // One that waits for a place has no answer yet, and one who came while the session was
            // full asks again.
            if stream.is_none() {
                match answer.take() {
                    None => {}
                    Some(Ok(there)) => *stream = Some(there),
                    Some(Err(SubmitErrorWire::Busy)) => *answer = queue.ask(request(one)),
                    Some(Err(e)) => panic!("a request is refused: {e:?}"),
                }
            }
        }
        for (stream, (all, end)) in streams.iter_mut().zip(&mut heard) {
            let Some(stream) = stream else {
                continue;
            };
            while let Some(item) = stream.try_next() {
                match item {
                    StreamItemWire::Chunk(x) => {
                        all.extend(
                            words(&x.data)
                                .expect("tokens")
                                .map(|w| u32::try_from(w).expect("a token")),
                        );
                    }
                    StreamItemWire::End(e) => *end = Some(e),
                }
            }
        }
        if heard.iter().all(|(_, end)| end.is_some()) {
            break;
        }
    }
    session.shutdown(ServerEndReason::Stopped);
    assert!(session.close().is_ok(), "the close");
    let right = |(all, end): (Vec<u32>, Option<EndWire>)| {
        if end == Some(EndWire::Done) {
            all
        } else {
            panic!("{end:?}")
        }
    };
    (
        heard.into_iter().map(right).collect(),
        scheduler.preemptions,
    )
}
