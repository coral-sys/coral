//! The loop under an engine that an outside author wrote: it wakes its clients by the public calls
//! of [`SessionHandle`] alone, and does not know that a wake can be missed.
use super::*;
use crate::clients::Place;
use crate::engine::tests::Refuses;
use coral_runtime_requests::{ModelInfo, WaitingClient};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::task::{Wake, Waker};

/// Longer than any wake takes.
const LONG: Duration = Duration::from_secs(10);

/// When the engine wants its next iteration, and who wakes its client.
#[derive(Clone, Copy, Debug)]
enum Wants {
    Now,
    After,
    Idle,
    /// The loop sleeps, and a thread of the engine's own wakes the client.
    IdleBesideItsThread,
}

/// An engine that wakes one client, in its first iteration, and then says that it did.
struct Outside {
    handle: SessionHandle,
    client: Option<WaitingClient>,
    wants: Wants,
    woke: Sender<()>,
}

impl Engine for Outside {
    type Client = Refuses;
    type Closed = ();

    fn client(&self) -> Result<Refuses, FaultWire> {
        Err(FaultWire::GivenUp)
    }

    fn model_info(&self) -> Option<ModelInfo> {
        None
    }

    fn poll(&mut self) -> Result<NextPoll, FaultWire> {
        if let Some(client) = self.client.take() {
            let (handle, woke) = (self.handle.clone(), self.woke.clone());
            let wake = move || {
                handle.clients().wake(client);
                woke.send(()).expect("the test waits for it");
            };
            match self.wants {
                Wants::IdleBesideItsThread => {
                    let _its_own = std::thread::spawn(move || {
                        // The loop is asleep by then.
                        std::thread::sleep(Duration::from_millis(50));
                        wake();
                    });
                }
                Wants::Now | Wants::After | Wants::Idle => wake(),
            }
        }
        Ok(match self.wants {
            Wants::Now => NextPoll::Now,
            Wants::After => NextPoll::After(3_600_000_000),
            Wants::Idle | Wants::IdleBesideItsThread => NextPoll::Idle,
        })
    }

    fn close(self, _: ServerEndReason) -> Result<(), FaultWire> {
        Ok(())
    }
}

/// Says that its client was woken.
struct Woken(Sender<()>);

impl Wake for Woken {
    fn wake(self: Arc<Self>) {
        // The test may be over.
        let _told = self.0.send(());
    }
}

/// **No wake of an outside engine is lost.** While it wakes a client, another client's thread has
/// the list of those that sleep. Once that thread goes on the client is woken, whenever the engine
/// wants its next iteration, and whichever thread of the engine's woke it. The engine calls nothing
/// for it a second time.
#[test]
fn a_wake_that_an_outside_engine_could_not_give_is_given_by_the_loop() {
    for wants in [
        Wants::Now,
        Wants::After,
        Wants::Idle,
        Wants::IdleBesideItsThread,
    ] {
        let ((give, handle), (begin, begins), (woke, was_missed), (says, woken)) =
            (channel(), channel(), channel(), channel());
        let server = std::thread::spawn(move || {
            let handle = SessionHandle::new(1, std::thread::current(), Default::default());
            give.send(handle.clone()).expect("the test waits for it");
            let client = begins.recv().expect("the test says it");
            run(
                Outside {
                    handle: handle.clone(),
                    client: Some(client),
                    wants,
                    woke,
                },
                &handle,
            );
        });
        let handle = handle.recv().expect("the server's thread is there");
        let (place, mut number) = (Place::new(handle.places()), None);
        place.sleep(Waker::from(Arc::new(Woken(says))), |n| number = Some(n));
        let busy = handle.clients().hold_the_list();
        begin
            .send(number.expect("the client sleeps"))
            .expect("the server's thread waits for it");
        was_missed
            .recv_timeout(LONG)
            .expect("the engine waits for no client");
        assert!(
            woken.try_recv().is_err(),
            "{wants:?}: the list was busy, so the engine could wake nobody"
        );
        drop(busy);
        assert!(
            woken.recv_timeout(LONG).is_ok(),
            "{wants:?}: the client sleeps on, though its output is there"
        );
        handle.signals().stop();
        server.join().expect("the loop ends");
    }
}
