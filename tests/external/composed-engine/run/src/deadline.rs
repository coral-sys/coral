//! **A controller of one's own, by deadline**: the request whose deadline is nearest runs next. It
//! is a [`Controller`] of `coral-runtime-executor`, so Coral's standard engine drives a session
//! with it, and no scheduler and no serving loop of Coral's server is in it. Plain Rust: the
//! session checks each call, so a mistake here is refused or keeps somebody waiting, and gives
//! nobody a wrong token.
//!
//! **A deadline is no part of a request.** The client's side keeps it under a label of its own, and
//! the session gives that label back beside the root
//! ([`RequestWire::label`](coral_server_worker::wire::RequestWire::label)).
//!
//! **While a record is on its way it looks**
//! ([`Executor::try_wait_for`](coral_runtime_executor::Executor::try_wait_for)) and lets in who
//! asked meanwhile. An executor need not see an end by a look, so after so many looks it waits
//! ([`ByDeadline::most_looks`]). Nothing promises that a request with a far deadline gets a turn
//! while nearer ones keep coming.
use coral_runtime_executor::{BatchExecutor, Controller, NextPoll};
use coral_server_worker::wire::{
    CallErrWire, InvocationIdWire, PlanLimits, ReqIdWire, RequestSlot, StepIdWire, WaitingClient,
};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How soon it looks again at a record that is on its way.
const LOOKS_AGAIN_US: u64 = 50;

/// The rows of a page where the model keeps none, which is the only kind of model that this
/// controller serves.
const CELLS: u32 = 1 << 15;

/// The deadline of each request, by its label. Whoever asks writes it before the ask.
pub type Deadlines = Arc<Mutex<BTreeMap<u64, Instant>>>;

/// What it did, for a test to count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Looks {
    /// The records that it sent.
    pub sent: u64,
    /// The looks that found one over.
    pub over: u64,
    /// The looks that did not.
    pub not_yet: u64,
    /// The records that it waited for in the end.
    pub waited: u64,
}

/// A request that it has.
struct One {
    deadline: Instant,
    req: ReqIdWire,
    root: StepIdWire,
}

/// How it looks at a record.
pub type Look<E> = fn(&mut E, InvocationIdWire) -> Result<bool, CallErrWire>;

/// The controller, over the session `E`.
pub struct ByDeadline<E: BatchExecutor> {
    plans: Vec<Option<PlanLimits>>,
    slots: u16,
    deadlines: Deadlines,
    line: Vec<One>,
    running: Vec<(RequestSlot, One)>,
    active: Option<E::ActiveRequests>,
    /// The record that is on its way, and how often it was looked at in vain.
    on_its_way: Option<(InvocationIdWire, u32)>,
    look: Look<E>,
    /// After so many looks in vain it waits for the record.
    pub most_looks: u32,
    wake: fn(WaitingClient),
    looks: Arc<Mutex<Looks>>,
}

impl<E: BatchExecutor> ByDeadline<E> {
    /// For a session with these plans and so many request slots. `wake` wakes a client by its
    /// number.
    pub fn new(
        plans: Vec<Option<PlanLimits>>,
        slots: u16,
        deadlines: Deadlines,
        wake: fn(WaitingClient),
    ) -> Self {
        ByDeadline {
            plans,
            slots,
            deadlines,
            line: vec![],
            running: vec![],
            active: None,
            on_its_way: None,
            look: E::try_wait_for,
            most_looks: 20_000,
            wake,
            looks: Arc::default(),
        }
    }

    /// The same, but it looks by `look`: for a test, that has an executor which sees nothing by a
    /// look.
    pub fn looking_by(mut self, look: Look<E>, most_looks: u32) -> Self {
        (self.look, self.most_looks) = (look, most_looks);
        self
    }

    /// What it did so far.
    pub fn looks(&self) -> Arc<Mutex<Looks>> {
        self.looks.clone()
    }

    /// The smallest plan with a row of one step for each of `rows` requests.
    fn plan_for(&self, rows: u64) -> Option<u32> {
        let sizes = (0u32..)
            .zip(&self.plans)
            .filter_map(|(at, size)| Some((at, size.as_ref()?)));
        let fits = sizes.filter(|(_, p)| {
            p.takes_prompts && p.takes_silent_steps && p.max_requests >= rows && p.max_steps >= rows
        });
        fits.min_by_key(|(_, p)| p.max_requests).map(|(at, _)| at)
    }

    /// Who asked is let in. A request without a deadline goes last.
    fn lets_in(&mut self, s: &mut E) -> Option<()> {
        let new = s.admit_waiting();
        new.wake.into_iter().for_each(self.wake);
        let mut known = self.deadlines.lock().ok()?;
        for r in new.requests {
            let never = Instant::now() + Duration::from_secs(1 << 30);
            let deadline = known.remove(&r.label).unwrap_or(never);
            // Its client left before it was looked at.
            let Some(req) = s.request_of(r.root) else {
                continue;
            };
            self.line.push(One {
                deadline,
                req,
                root: r.root,
            });
        }
        // The nearest is at the end, where it is taken from.
        self.line.sort_by_key(|o| std::cmp::Reverse(o.deadline));
        Some(())
    }

    /// Each free slot goes to the nearest deadline that waits.
    fn fills(&mut self, s: &mut E) -> Option<()> {
        let active = self.active.as_mut()?;
        while self.running.len() < usize::from(self.slots) {
            let Some(one) = self.line.pop() else {
                break;
            };
            if !s.is_live(one.req) {
                continue;
            }
            let slot = s.try_admit_request(active, one.root, 1)?;
            // The model keeps no pages: this gives the request the place of its state.
            if s.try_allocate_pages(active, slot, &[], (1, 1)).is_none() {
                return None;
            }
            self.running.push((slot, one));
        }
        Some(())
    }

    /// The record that was on its way is over: its tokens go to their clients.
    fn takes_in(&mut self, s: &mut E) -> Option<()> {
        let active = self.active.as_mut()?;
        let mut results = vec![];
        s.wait_and_maybe_submit(active, None, false, &mut vec![])
            .ok()?;
        s.deliver_completed_tokens(active, &mut results).ok()?;
        for r in results {
            r.wake.into_iter().for_each(self.wake);
            if r.ended.is_some() || r.over {
                if let Some(at) = self.running.iter().position(|(x, _)| *x == r.request_slot) {
                    // Refused: the session has no such step any more.
                    let _dropped = s.drop_step(self.running.swap_remove(at).1.root);
                }
            }
        }
        Some(())
    }

    /// One iteration. `None`: the session refused a call that it should not refuse, or has stopped.
    fn round(&mut self, s: &mut E) -> Option<NextPoll> {
        self.lets_in(s)?;
        if self.active.is_none() {
            let rows = usize::from(self.slots);
            self.active = Some(s.new_active_requests(1, rows, self.slots, CELLS)?);
        }
        if let Some((record, in_vain)) = self.on_its_way {
            let over = (self.look)(s, record).ok()?;
            let waits = !over && in_vain >= self.most_looks;
            {
                let mut looks = self.looks.lock().ok()?;
                looks.over += u64::from(over);
                looks.not_yet += u64::from(!over);
                looks.waited += u64::from(waits);
            }
            if waits {
                s.wait_for(record).ok()?;
            } else if !over {
                self.on_its_way = Some((record, in_vain + 1));
                return Some(NextPoll::After(LOOKS_AGAIN_US));
            }
            self.on_its_way = None;
            self.takes_in(s)?;
        }
        self.fills(s)?;
        let active = self.active.as_mut()?;
        let order = E::order(active);
        for slot in &order {
            E::set_output_capacity(active, *slot, 1);
        }
        let mut wake = vec![];
        let all = s.deliver_tokens(&mut wake);
        wake.into_iter().for_each(self.wake);
        if order.is_empty() {
            return Some(if all {
                NextPoll::Idle
            } else {
                NextPoll::After(LOOKS_AGAIN_US)
            });
        }
        let plan = self.plan_for(order.len() as u64)?;
        let takes = vec![1; order.len()];
        let sent = s
            .submit_batch(self.active.as_mut()?, plan, &takes, &mut vec![])
            .ok()?;
        self.on_its_way = Some((sent, 0));
        self.looks.lock().ok()?.sent += 1;
        Some(NextPoll::Now)
    }
}

impl<E: BatchExecutor> Controller<E> for ByDeadline<E> {
    fn run_iteration(&mut self, executor: &mut E) -> Option<NextPoll> {
        self.round(executor)
    }

    fn pause(&mut self, wake: Vec<WaitingClient>) {
        wake.into_iter().for_each(self.wake);
        std::thread::sleep(Duration::from_millis(1));
    }

    fn ended(&mut self, wake: Vec<WaitingClient>, _all: bool) {
        wake.into_iter().for_each(self.wake);
    }
}
