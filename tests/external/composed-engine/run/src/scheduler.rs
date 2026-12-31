//! **The engine's own scheduler**: a request slot that is free goes to the request that
//! `ShortestFirst` gives, whose choice Verus has proved. All that stands here is plain Rust:
//! Coral's session checks each call, so a mistake here is refused or keeps somebody waiting, and
//! gives nobody a wrong token.
//!
//! It is as small as one can be. One record is on its way at a time, each request that has a slot
//! makes one step in it, and it has all its pages from the start, if the model keeps any.
//!
//! **It does not know the session's cache policy.** It asks for what the cache has of each prompt,
//! whatever cache that is, and goes on from there; a session without one has nothing.
use coral_runtime_executor::PrefixReuse;
use coral_server_worker::wire::{
    CallErrWire, PlanLimits, ReqIdWire, RequestSlot, ServerEndReason, StatesKept, StepIdWire,
    StoreIdWire,
};
use coral_server_worker::{BatchExecutor, SchedulerMetrics, Clients, NextIteration, Scheduler};
use external_composed_engine::shortest::{ShortestFirst, Waiting};
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

/// How soon it looks again where nothing can run.
const SOON: Duration = Duration::from_millis(1);

/// The rows of a page where the model keeps none: the session names the step at each multiple of
/// them, and no request may come that far.
pub const CELLS: u32 = 1 << 15;

/// A request that it has.
struct One {
    req: ReqIdWire,
    root: StepIdWire,
    /// The steps at its pages' ends that the session named. None, where the session has a prefix
    /// cache: they are the cache's.
    named: Vec<StepIdWire>,
    prompt: u64,
    /// The most rows that it can come to.
    rows: u64,
    /// Its steps so far.
    ran: u64,
}

/// The scheduler, over the session `S`.
pub struct ByLength<S: BatchExecutor> {
    plans: Vec<Option<PlanLimits>>,
    slots: u16,
    line: ShortestFirst,
    /// Every request that it was given and that is not over, by its number.
    ones: BTreeMap<u64, One>,
    /// The number of the request in each slot.
    running: BTreeMap<RequestSlot, u64>,
    active: S::ActiveRequests,
    /// The stores of pages, and the rows of a page.
    stores: Vec<StoreIdWire>,
    cells: u32,
    /// The records that went, and the time by which the cache knows what was used last.
    records: u64,
    counts: Arc<SchedulerMetrics>,
}

fn stopped<T>(what: &str, r: Result<T, CallErrWire>) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

impl<S: BatchExecutor> ByLength<S> {
    /// For a session with these plans and so many request slots.
    ///
    /// # Errors
    /// A model whose requests release pages on the way, or that has none and a very long context;
    /// or no plan with a row for each slot.
    pub fn new(
        session: &mut S,
        plans: Vec<Option<PlanLimits>>,
        slots: u16,
    ) -> Result<Self, String> {
        let stores = session
            .shape()
            .ok_or("the session gave no step schema")?
            .stores;
        let cells = stores.first().map_or(CELLS, |s| s.cells);
        if stores
            .iter()
            .any(|s| s.window.is_some() || s.cells != cells)
        {
            return Err(
                "this scheduler knows stores alone that keep every page, all of one size".into(),
            );
        }
        if stores.is_empty()
            && session
                .model_info()
                .ok_or("the session's state is lost")?
                .max_request_tokens
                >= u64::from(CELLS)
        {
            return Err(format!(
                "a request of this model may have {CELLS} rows or more"
            ));
        }
        let mut active = session
            .new_active_requests(1, slots.into(), slots, cells)
            .ok_or("no request slots")?;
        // A session with no prefix cache says no, and all else goes as with one.
        let _cached = session.enable_prefix_reuse(
            &mut active,
            StatesKept {
                tokens_between_states: 0,
                lookback: 0,
                max_pages_searched: 0,
                prompt_ends_offloaded: false,
            },
        );
        let all = ByLength {
            plans,
            slots,
            line: ShortestFirst::empty(),
            ones: BTreeMap::new(),
            running: BTreeMap::new(),
            active,
            stores: stores.iter().map(|s| s.store).collect(),
            cells,
            records: 0,
            counts: Arc::default(),
        };
        all.plan_for(slots.into())?;
        Ok(all)
    }

    /// The smallest plan with `rows` rows of one step each, some of which may be a prompt's and
    /// give no token.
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

    /// A request was let in, and waits.
    fn comes(
        &mut self,
        session: &mut S,
        clients: &Clients,
        root: StepIdWire,
    ) -> Result<(), String> {
        let req = session
            .request_of(root)
            .ok_or("the session does not know a root that it gave")?;
        let one = |prompt, rows| One {
            req,
            root,
            named: vec![],
            prompt,
            rows,
            ran: 0,
        };
        match (session.input_token_count(root), session.max_places(root)) {
            (Some(prompt), Some(rows)) => {
                self.ones.insert(req.number, one(prompt, rows));
                self.line.come(Waiting {
                    number: req.number,
                    rows,
                });
                Ok(())
            }
            // Its client left before its turn to be looked at.
            _ => {
                clients.wake_all(session.end_request(req, ServerEndReason::Cancelled));
                self.ones.insert(req.number, one(0, 0));
                self.over(session, req.number)
            }
        }
    }

    /// Request `number` is over, and the steps that have names for it go.
    fn over(&mut self, session: &mut S, number: u64) -> Result<(), String> {
        let Some(one) = self.ones.remove(&number) else {
            return Ok(());
        };
        for step in one.named.into_iter().chain([one.root]) {
            // Refused: the session has no such step any more.
            if let Err(e @ CallErrWire::Stopped(_)) = session.drop_step(step) {
                return stopped("a step to drop", Err(e));
            }
        }
        Ok(())
    }

    /// Request `number` ended without a last token, or its client left.
    fn leaves(&mut self, session: &mut S, number: u64) -> Result<(), String> {
        let _waited = self.line.leave(number);
        if let Some(slot) = self
            .running
            .iter()
            .find(|(_, n)| **n == number)
            .map(|(slot, _)| *slot)
        {
            self.running.remove(&slot);
            let _had_a_row = session.remove_request(&mut self.active, slot);
        }
        self.over(session, number)
    }

    /// Each free slot goes to the shortest request that waits.
    fn fill(&mut self, session: &mut S, clients: &Clients) -> Result<(), String> {
        while self.running.len() < usize::from(self.slots) {
            let Some(next) = self.line.take_next() else {
                break;
            };
            let Some(one) = self.ones.get(&next.number) else {
                continue;
            };
            let Some(slot) = session.try_admit_request(&mut self.active, one.root, 1) else {
                clients.wake_all(session.end_request(one.req, ServerEndReason::Unserved));
                self.over(session, next.number)?;
                continue;
            };
            let (root, rows) = (one.root, one.rows);
            let cached = self.cached(session, slot, root);
            if !self.room(session, slot, rows, cached) {
                let _had_a_row = session.remove_request(&mut self.active, slot);
                self.line.come(next);
                break;
            }
            self.running.insert(slot, next.number);
            self.counts
                .cached_prompt_tokens
                .fetch_add(cached, Ordering::Relaxed);
            if let Some(one) = self.ones.get_mut(&next.number) {
                one.ran = cached;
            }
        }
        Ok(())
    }

    /// The request at `root`, which has just got `slot`, goes on after what the session's cache has
    /// of its prompt: so many of its tokens need not run.
    fn cached(&mut self, session: &mut S, slot: RequestSlot, root: StepIdWire) -> u64 {
        if session
            .lookup_prefix(root, self.records)
            .is_none_or(|found| found.reusable_tokens == 0)
        {
            return 0;
        }
        match session.resume_from_prefix(&mut self.active, slot) {
            PrefixReuse::Hit(tokens) => tokens.into(),
            _ => 0,
        }
    }

    /// It gets the pages for all its `rows` that it lacks, or, without a store of pages, the place
    /// of its state. `false`: there are not so many.
    fn room(&mut self, session: &mut S, slot: RequestSlot, rows: u64, cached: u64) -> bool {
        let cells = u64::from(self.cells);
        let lacks = u32::try_from(rows.div_ceil(cells).saturating_sub(cached / cells))
            .unwrap_or(u32::MAX)
            .max(1);
        if session
            .try_allocate_pages(&mut self.active, slot, &self.stores, (lacks, lacks))
            .is_some()
        {
            return true;
        }
        let _went = session.evict_for_room(&mut self.active, lacks as usize, 0);
        session
            .try_allocate_pages(&mut self.active, slot, &self.stores, (lacks, lacks))
            .is_some()
    }

    /// One record of all who have a slot, from its launch to its tokens. `false`: a client has no
    /// room for its token, and nothing went.
    fn record(&mut self, session: &mut S, clients: &Clients) -> Result<bool, String> {
        let order = S::order(&self.active);
        for slot in &order {
            let one = self
                .running
                .get(slot)
                .and_then(|n| self.ones.get(n))
                .ok_or("a slot without a request")?;
            if one.ran + 1 >= one.prompt {
                if !session.can_reserve(one.req) {
                    return Ok(false);
                }
                S::set_output_capacity(&mut self.active, *slot, 1);
            }
        }
        let plan = self.plan_for(order.len() as u64)?;
        let mut ends = vec![];
        let sent = session.submit_batch(&mut self.active, plan, &vec![1; order.len()], &mut ends);
        self.records = sent.map_err(|e| format!("a record: {e:?}"))?.0;
        self.counts.sent.fetch_add(1, Ordering::Relaxed);
        for end in ends.drain(..) {
            if let Some(one) = self
                .running
                .get(&end.request_slot)
                .and_then(|n| self.ones.get_mut(n))
            {
                one.named.push(end.step);
            }
        }
        for number in self.running.values() {
            if let Some(one) = self.ones.get_mut(number) {
                one.ran += 1;
            }
        }
        stopped(
            "a wait",
            session.wait_and_maybe_submit(&mut self.active, None, false, &mut ends),
        )?;
        let mut results = vec![];
        stopped(
            "the tokens of a record",
            session.deliver_completed_tokens(&mut self.active, &mut results),
        )?;
        let _new_pages = session.cache_full_pages(&mut self.active, self.records);
        for result in results {
            clients.wake_all(result.wake);
            if result.ended.is_some() || result.over {
                if let Some(number) = self.running.remove(&result.request_slot) {
                    self.over(session, number)?;
                }
            }
        }
        Ok(true)
    }
}

impl<S: BatchExecutor> Scheduler<S> for ByLength<S> {
    fn schedule(
        &mut self,
        session: &mut S,
        clients: &Clients,
        new: Vec<StepIdWire>,
        gone: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        for q in gone {
            self.leaves(session, q.number)?;
        }
        for root in new {
            self.comes(session, clients, root)?;
        }
        // Whose client left since the loop looked would have the whole record refused.
        let gone = |n: &u64| self.ones.get(n).is_some_and(|o| !session.is_live(o.req));
        let left: Vec<u64> = self.running.values().copied().filter(gone).collect();
        for number in left {
            self.leaves(session, number)?;
        }
        self.fill(session, clients)?;
        let ran = !self.running.is_empty() && self.record(session, clients)?;
        let mut wake = vec![];
        let _all_delivered = session.deliver_tokens(&mut wake);
        clients.wake_all(wake);
        Ok(if ran || self.ones.is_empty() {
            NextIteration::Now
        } else {
            NextIteration::After(SOON)
        })
    }

    /// The results of each record are read before the iteration ends.
    fn may_have_in_flight_work(&self) -> bool {
        false
    }

    fn has(&self) -> Option<usize> {
        Some(self.ones.len())
    }

    fn has_one(&self, q: ReqIdWire) -> bool {
        self.ones.contains_key(&q.number)
    }

    /// Of these it counts two: `sent`, its records, and `matched`, the tokens of prompts that the
    /// cache had.
    fn counts(&self) -> Option<Arc<SchedulerMetrics>> {
        Some(self.counts.clone())
    }
}
