//! The loop of the thread that owns an engine, whoever wrote that: it runs one iteration after
//! another, and at the end closes the engine.
use crate::session_handle::SessionHandle;
use crate::log_lines::Reports;
use crate::stop_reason::words;
use coral_runtime_executor::{Engine, NextPoll};
use coral_runtime_requests::{FaultWire, ServerEndReason};
use std::time::Duration;

/// How long the loop waits before it tries again to wake a client that it could not wake.
const WAKES_AGAIN: Duration = Duration::from_millis(1);

/// Notes that the thread is done. If the thread unwinds, some clients were not told that their
/// streams ended and would wait forever, so the process aborts and every connection closes. The
/// hook of `guard` aborts before that; this is for the case that another hook has replaced it.
struct Done<'a>(&'a SessionHandle);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            crate::guard::end(format_args!("the session's thread is torn down by a panic"));
        }
        self.0.signals().close();
    }
}

/// Runs iterations of `engine` until it is told to stop or the engine cannot go on, then closes the
/// engine. What went wrong is added to the reason. If the engine cannot go on, a line on standard
/// error says why at once: the server's last line comes only after the close, which may take long,
/// and never if the server is killed.
pub(crate) fn run(mut engine: impl Engine, handle: &SessionHandle) {
    let _done = Done(handle);
    let (signals, reason) = (handle.signals(), handle.reason());
    // A thread of its own writes these lines, so the loop does not wait for whoever reads them.
    let mut says = Reports::default();
    while !signals.stopping() {
        let next = engine.poll();
        // Some clients that the engine woke may still sleep, since another client held the map just
        // then. The loop wakes them here, whoever wrote the engine, and never sleeps long on one.
        let woken = handle.clients().wake_missed();
        let most = |t: Option<Duration>| {
            if woken {
                t
            } else {
                Some(t.map_or(WAKES_AGAIN, |t| t.min(WAKES_AGAIN)))
            }
        };
        match next {
            Ok(NextPoll::Now) => {}
            Ok(NextPoll::After(t)) => drop(signals.sleep(most(Some(Duration::from_micros(t))))),
            Ok(NextPoll::Idle) => drop(signals.sleep(most(None))),
            // A call panicked and the engine's state is lost: nobody can tell the clients that
            // their streams ended.
            Err(FaultWire::Panicked) => crate::guard::end(format_args!(
                "a call of the engine panicked, and its state is lost"
            )),
            Err(why) => {
                // `/health` and the reason report this before any client learns that its stream
                // ended. If the engine knew more, it has already given a reason.
                signals.fail();
                reason.add_if_none(&words(why));
                says.say(format_args!(
                    "coral-server: the session stopped by itself: {}",
                    reason.get().unwrap_or_default()
                ));
                break;
            }
        }
    }
    signals.note_served();
    if let Err(fault) = engine.close(ServerEndReason::Stopped) {
        signals.fail();
        reason.add_not_at_rest(fault);
    }
    // Wakes the clients that the engine forgot to wake. That does not help a client whose stream
    // got no end: ending every stream is the engine's duty (`Engine::close`).
    let _woken = handle.clients().wake_everybody();
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
