//! The standard engine: a session driven by a controller that admits requests, wakes the clients
//! that wait for an answer, runs the scheduler, and tells every client when its stream ends. Only
//! this controller and its scheduler call the session ([`Executor`]); the server's loop (`run`)
//! sees just an engine.
use crate::session_handle::SessionHandle;
use crate::log_lines::Reports;
use crate::scheduler::{self, Scheduler};
use crate::stop_reason::words;
use coral_runtime_executor::{runtime, Controller, Engine, Executor, NextPoll};
use coral_runtime_requests::{ReqIdWire, ServerEndReason, WaitingClient};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::Duration;

/// How many of the waiting requests an iteration checks for clients that left, unless it checks
/// all.
const LOOKS: usize = 16;

/// In this many iterations in a row the scheduler must have fewer requests than it was given before
/// those that it does not know are ended.
const MISSED: u32 = 3;

/// After this many microseconds the loop tries again for a client that held its list of tokens,
/// when nothing else is to be done.
const ASKS_AGAIN_US: u64 = 1_000;

/// The controller of the standard engine. It reaches the server and its clients only through the
/// [`SessionHandle`].
struct LoopController<P> {
    handle: SessionHandle,
    scheduler: P,
    /// The requests that the scheduler works on and that are not known to have ended. `waiting`
    /// has those that were given to it and that it has not begun, the one that was checked longest
    /// ago first. One that ended or whose client left stays there until it is checked
    /// ([`LoopController::leavers`]).
    served: Vec<ReqIdWire>,
    waiting: VecDeque<ReqIdWire>,
    /// The loop has just slept, so it has time to check every waiting request.
    slept: bool,
    /// In how many iterations in a row the scheduler had fewer requests than are listed here.
    missed: u32,
    /// Where it reports the requests that the scheduler lost. It does not wait for a reader.
    reports: Reports,
}

/// **The standard engine**: `session`, driven by a controller that admits requests, wakes the
/// clients that wait for an answer, runs `scheduler`, and tells every client when its stream ends.
/// `handle` is the one that [`ServedEngine::start`](crate::ServedEngine::start) gives. If the
/// session holds `handle.most()` requests or more, the controller checks all of them for clients
/// that left in each iteration.
pub fn standard_engine<S, P>(
    session: S,
    scheduler: P,
    handle: SessionHandle,
) -> impl Engine<Client = S::Client, Closed = S::Closed>
where
    S: Executor,
    P: Scheduler<S>,
{
    let (served, waiting) = (Vec::new(), VecDeque::new());
    handle.publish_scheduler_counts(scheduler.counts());
    runtime(
        session,
        LoopController {
            handle,
            scheduler,
            served,
            waiting,
            slept: true,
            missed: 0,
            reports: Reports::default(),
        },
    )
}

impl<P> LoopController<P> {
    fn tell(&self) {
        self.handle.count(self.served.len(), self.waiting.len());
    }

    /// The requests that ended since the last iteration, and those whose client left; the latter
    /// are ended here, so that no more of them runs. It checks all of `served`, and `LOOKS` of
    /// `waiting`, or every one if `all`. So with `n` waiting requests, one whose client left is
    /// found within `n / LOOKS` iterations, rounded up. Until then it counts among the session's
    /// requests, but holds no request slot and no page.
    fn leavers<S: Executor>(&mut self, s: &mut S, all: bool) -> Vec<ReqIdWire> {
        let mut gone = Vec::new();
        self.served.retain(|q| {
            let on = s.is_live(*q);
            if !on {
                gone.push(*q);
            }
            on
        });
        let n = self.waiting.len();
        for _ in 0..if all { n } else { n.min(LOOKS) } {
            let Some(q) = self.waiting.pop_front() else {
                break;
            };
            match s.is_live(q) {
                true => self.waiting.push_back(q),
                false => gone.push(q),
            }
        }
        for q in &gone {
            self.handle
                .clients()
                .wake_all(s.end_request(*q, ServerEndReason::Cancelled));
        }
        gone
    }

    /// **Ends every request that the scheduler does not have.** Nothing would ever run for it, its
    /// client would wait forever, and the loop would never sleep. Its client is told, and a line on
    /// standard error reports it. A correct scheduler loses none. One that the scheduler ended is
    /// not lost, though it stands in `waiting` until it is checked.
    fn end_forgotten<S: Executor>(&mut self, s: &mut S)
    where
        P: Scheduler<S>,
    {
        let all = self.served.len() + self.waiting.len();
        self.missed = if self.scheduler.has().is_some_and(|has| has < all) {
            self.missed + 1
        } else {
            0
        };
        if self.missed < MISSED {
            return;
        }
        self.missed = 0;
        let all = self.served.iter().chain(&self.waiting).copied();
        let lost: Vec<_> = all
            .filter(|q| s.is_live(*q) && !self.scheduler.has_one(*q))
            .collect();
        for q in lost {
            self.reports.say(format_args!(
                "coral: request {} was ended after {MISSED} iterations in which nobody had it: the server lost it",
                q.number
            ));
            if let Some(counts) = self.scheduler.counts() {
                counts.lost.fetch_add(1, Ordering::Relaxed);
            }
            self.handle
                .clients()
                .wake_all(s.end_request(q, ServerEndReason::Unserved));
        }
    }
}

impl<S, P> Controller<S> for LoopController<P>
where
    S: Executor,
    P: Scheduler<S>,
{
    fn run_iteration(&mut self, s: &mut S) -> Option<NextPoll> {
        // Requests whose client left go first, so that no new one is refused because of the room
        // that they take.
        let gone = self.leavers(
            s,
            self.slept || self.served.len() + self.waiting.len() >= self.handle.most(),
        );
        self.end_forgotten(s);
        let admitted = s.admit_waiting();
        let new = admitted.roots();
        let mut numbers = Vec::new();
        for r in &admitted.requests {
            if let Some(q) = s.request_of(r.root) {
                self.handle.labels().admitted(r.label, q.number);
                numbers.push(q);
            }
        }
        self.handle.clients().wake_all(admitted.wake);
        // If the devices are busy, the clients that asked are told now. If not, the devices wait
        // for this iteration's launch, so the clients are told after it.
        let behind = !self.scheduler.may_have_in_flight_work();
        // If a client holds the signals' lock just now, the next iteration tells them. The loop
        // does not go idle before that.
        let _answered = !behind && self.handle.signals().try_notify_answered();
        self.slept = false;
        if s.broken().is_some() {
            let _answered = self.handle.signals().try_notify_answered();
            // The engine asks the session for the reason itself.
            return Some(NextPoll::Now);
        }
        self.waiting.extend(numbers);
        self.tell();
        if new.is_empty() && gone.is_empty() && self.served.is_empty() && self.waiting.is_empty() {
            self.slept = true;
            // Before the loop sleeps, nothing may be left for a client: the last tokens of the last
            // request, an answer, or a wake-up that failed because a client held a lock just then.
            // Nobody would come back for it.
            let mut wake = Vec::new();
            let all = s.deliver_tokens(&mut wake);
            self.handle.clients().wake_all(wake);
            let woken = self.handle.clients().wake_owed();
            // After the answers that went out just now.
            let answered = self.handle.signals().try_notify_answered();
            // Copies of the last request's pages to host memory may still run, and nobody else asks
            // for their end.
            let copies = self.scheduler.has_unfinished_copies(s);
            let sleeps = all && woken && answered && !copies;
            return Some(if sleeps {
                NextPoll::Idle
            } else {
                NextPoll::After(ASKS_AGAIN_US)
            });
        }
        let (next, begun) = (
            self.scheduler
                .schedule(s, self.handle.clients(), new, &gone),
            self.scheduler.begun(),
        );
        let _answered = behind && self.handle.signals().try_notify_answered();
        match begun {
            None => self.served.extend(self.waiting.drain(..)),
            Some(b) => {
                // Only a waiting request can begin, so one that the scheduler names twice is moved
                // once.
                for q in b {
                    if let Some(i) = self.waiting.iter().position(|w| *w == q) {
                        self.served.extend(self.waiting.remove(i));
                    }
                }
            }
        }
        self.tell();
        match next {
            Ok(scheduler::NextIteration::Now) => Some(NextPoll::Now),
            Ok(scheduler::NextIteration::After(t)) => {
                self.slept = true;
                Some(NextPoll::After(
                    u64::try_from(t.as_micros()).unwrap_or(u64::MAX),
                ))
            }
            Err(at) => {
                match s.broken() {
                    Some(why) => self.handle.failed(&format!("{} ({at})", words(why))),
                    None => self.handle.failed(&at),
                }
                None
            }
        }
    }

    fn pause(&mut self, wake: Vec<WaitingClient>) {
        self.handle.clients().wake_all(wake);
        let _woken = self.handle.clients().wake_owed();
        let _answered = self.handle.signals().try_notify_answered();
        std::thread::sleep(Duration::from_micros(ASKS_AGAIN_US));
    }

    fn ended(&mut self, wake: Vec<WaitingClient>, all: bool) {
        if !all {
            // A client's thread held its list all that time, probably suspended by the system. The
            // process ends, and its connection with it.
            Reports::default().say(format_args!(
                "coral-server: some client could not be told that its answer ended; {} still read",
                self.handle.clients().reading()
            ));
        }
        self.handle.clients().wake_all(wake);
        // The scheduler may have noted some clients for its next iteration, which will not come.
        let _woken = self.handle.clients().wake_owed();
        (self.served, self.waiting) = (Vec::new(), VecDeque::new());
        self.tell();
        self.handle.over();
    }
}

#[cfg(test)]
#[path = "step_loop_tests.rs"]
mod tests;
