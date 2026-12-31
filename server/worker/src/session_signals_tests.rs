//! Each rule about sleeping, and what happens without it: the wrong variant must miss what the
//! right one sees.
use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;

/// Longer than any wake takes. The limit for a sleeper that misses one.
const LONG: Duration = Duration::from_millis(300);
/// A limit that only a missed wake reaches.
const NEVER: Duration = Duration::from_secs(20);

/// Signals for a loop on the thread that calls this.
fn here() -> SessionSignals {
    SessionSignals::new(thread::current())
}

/// The loop sleeps; then a client puts something in its queue, and notifies the loop or forgets to.
/// Returns whether the loop was notified, and whether the queue has the item once the client is
/// done.
fn asked_while_asleep(notifies: bool) -> (bool, bool) {
    let (signals, queue) = (here(), AtomicU64::new(0));
    let (asleep, at) = mpsc::channel();
    thread::scope(|t| {
        let (signals, queue) = (&signals, &queue);
        let client = t.spawn(move || {
            at.recv().expect("the loop runs");
            queue.store(1, Ordering::Release);
            if notifies {
                signals.notify();
            }
        });
        asleep.send(()).expect("the client waits");
        let notified = signals.sleep(Some(if notifies { NEVER } else { LONG }));
        // A busy host may run the client late, so the test waits for its work and does not time it.
        client.join().expect("the client ends");
        (notified, queue.load(Ordering::Acquire) == 1)
    })
}

#[test]
fn a_ring_wakes_the_loop() {
    assert_eq!(asked_while_asleep(true), (true, true));
}

/// Wrong on purpose: the client does not notify the loop. Its request is in the queue, and the loop
/// sleeps on until its limit.
#[test]
fn without_a_ring_the_loop_sleeps_on() {
    assert_eq!(asked_while_asleep(false), (false, true));
}

/// A notification after the loop looked at its queue and before it sleeps ends the next sleep, and
/// only that one.
#[test]
fn a_ring_before_the_sleep_is_not_lost() {
    let signals = here();
    signals.notify();
    assert!(signals.sleep(Some(NEVER)));
    assert!(
        !signals.sleep(Some(LONG)),
        "one notification ended two sleeps"
    );
}

/// Wrong on purpose: a loop that sleeps without first checking whether somebody notified it misses
/// the notification.
#[test]
fn a_sleep_that_does_not_look_again_loses_the_ring() {
    let signals = here();
    signals.notify();
    let since = Instant::now();
    while since.elapsed() < LONG {
        thread::park_timeout(LONG - since.elapsed());
    }
    assert!(
        signals.sleep(Some(NEVER)),
        "it lies there, and nobody looked"
    );
}

/// Being told to stop ends every sleep, also a later one.
#[test]
fn a_stop_ends_the_sleep_for_good() {
    let signals = here();
    thread::scope(|t| {
        t.spawn(|| signals.stop());
        assert!(!signals.sleep(None), "nobody notified it");
    });
    assert!(!signals.sleep(None), "nobody notified it");
    assert!(signals.stopping());
}

/// The answer comes after the client looked and before it sleeps: here, during its first look.
fn answered_between_look_and_sleep(
    signals: &SessionSignals,
    wait: impl FnOnce(&dyn Fn() -> Option<u32>) -> Option<u32>,
) -> Option<u32> {
    let (there, looked) = (AtomicBool::new(false), AtomicBool::new(false));
    wait(&|| {
        if looked.swap(true, Ordering::AcqRel) {
            return there.load(Ordering::Acquire).then_some(7);
        }
        there.store(true, Ordering::Release);
        signals.answered();
        None
    })
}

#[test]
fn an_answer_between_the_look_and_the_sleep_is_not_lost() {
    let signals = here();
    assert_eq!(
        answered_between_look_and_sleep(&signals, |take| signals.wait_answer(take)),
        Some(7)
    );
}

/// Wrong on purpose: a client that looks once, reads the count afterwards and sleeps does not see
/// that answer.
#[test]
fn a_client_that_does_not_look_again_misses_its_answer() {
    let signals = here();
    let got = answered_between_look_and_sleep(&signals, |take| {
        if let Some(x) = take() {
            return Some(x);
        }
        let before = signals.lock().answered;
        let s = signals
            .for_clients
            .wait_timeout_while(signals.lock(), LONG, |s| s.answered == before && !s.over);
        (!s.expect("no panic held it").1.timed_out())
            .then(take)
            .flatten()
    });
    assert_eq!(got, None);
}

/// Thirty-two clients, answered one by one: each gets its own.
#[test]
fn each_client_gets_its_answer() {
    let signals = here();
    let there: Vec<AtomicU64> = (0..32).map(|_| AtomicU64::new(0)).collect();
    thread::scope(|t| {
        let clients: Vec<_> = there
            .iter()
            .map(|a| {
                t.spawn(|| {
                    signals.wait_answer(|| Some(a.load(Ordering::Acquire)).filter(|x| *x > 0))
                })
            })
            .collect();
        for (i, a) in there.iter().enumerate() {
            a.store(i as u64 + 1, Ordering::Release);
            signals.answered();
        }
        for (i, c) in clients.into_iter().enumerate() {
            assert_eq!(c.join().expect("a client"), Some(i as u64 + 1));
        }
    });
}

/// When no more answers come, nobody waits on: a client looks once more and is told that there is
/// none.
#[test]
fn the_end_wakes_every_client() {
    let signals = here();
    thread::scope(|t| {
        let clients: Vec<_> = (0..8)
            .map(|_| t.spawn(|| signals.wait_answer(|| None::<u32>)))
            .collect();
        signals.over();
        for c in clients {
            assert_eq!(c.join().expect("a client"), None);
        }
    });
    assert_eq!(signals.wait_answer(|| None::<u32>), None);
    signals.close();
    signals.wait_closed();
}

/// A client's thread that is suspended with the signals' lock holds up no iteration: the clients
/// are told the next time.
#[test]
fn a_client_that_sleeps_with_the_signals_lock_holds_up_nobody() {
    let signals = here();
    let busy = signals.lock();
    assert!(!signals.try_notify_answered() && !signals.stopping() && busy.answered == 0);
    drop(busy);
    assert!(signals.try_notify_answered() && signals.lock().answered == 1);
}

/// A client's thread that is suspended with the signals' lock holds up neither a notification nor a
/// stop, even of a loop that sleeps without a limit: that sleep takes no lock.
#[test]
fn a_client_that_sleeps_with_the_signals_lock_holds_up_no_notification_and_no_stop() {
    let signals = here();
    let busy = signals.lock();
    let (woke, at) = mpsc::channel();
    thread::scope(|t| {
        let signals = &signals;
        t.spawn(move || {
            for _ in 0..100 {
                signals.notify();
                assert_eq!(at.recv_timeout(NEVER), Ok(true));
            }
            signals.stop();
            assert_eq!(at.recv_timeout(NEVER), Ok(false));
        });
        // The loop ends by what its sleep returns, not by a look at the signals: a stop that comes
        // before the next sleep is told by that sleep.
        loop {
            let notified = signals.sleep(None);
            woke.send(notified).expect("the notifier hears it");
            if !notified {
                break;
            }
        }
    });
    assert!(!busy.over);
}

/// Notifications that come at any moment, before the loop's first sleep too: none is lost.
#[test]
fn no_ring_is_lost_as_the_loop_begins() {
    for _ in 0..300 {
        let signals = here();
        thread::scope(|t| {
            t.spawn(|| signals.notify());
            assert!(signals.sleep(Some(NEVER)), "a notification was lost");
        });
    }
}

/// **A client's thread that is suspended with the signals' lock holds up no end**: the loop's
/// thread says that all is over and done, and whoever waits for that end hears it while the client
/// still has the lock.
#[test]
fn a_client_that_sleeps_with_the_signals_lock_holds_up_no_end() {
    let signals = here();
    let busy = signals.lock();
    thread::scope(|t| {
        let waits = t.spawn(|| signals.wait_closed());
        signals.over();
        assert!(
            !waits.is_finished() && !busy.over,
            "the devices are not closed yet"
        );
        signals.close();
        waits.join().expect("it hears the end");
    });
    drop(busy);
    signals.close();
    assert_eq!(signals.wait_answer(|| None::<u32>), None);
}
