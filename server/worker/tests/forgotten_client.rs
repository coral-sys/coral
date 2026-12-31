//! **A client that its engine forgot is told when the server stops.** Through the public API alone,
//! as someone else's engine would use it.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_runtime_executor::{PendingAdmission, RequestQueue, Engine, ItemStream, NextPoll};
use coral_frontend_traits::{EngineClient, Health, OutputStream, WakeOn};
use coral_server_worker::ServedEngine;
use coral_runtime_requests::{
    EndWire, FaultWire, ModelInfo, RequestWire, ServerEndReason, StreamItemWire, SubmitErrorWire,
    WaitingClient,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::task::{Wake, Waker};
use std::time::Duration;

/// Longer than any answer takes.
const LONG: Duration = Duration::from_secs(20);

/// Wakes whoever waits on the channel.
struct ChannelWaker(mpsc::Sender<()>);

impl Wake for ChannelWaker {
    fn wake(self: Arc<Self>) {
        // The test may be over.
        let _sent = self.0.send(());
    }
}

/// An engine that admits everybody at once and never sends a token. Its close ends every stream and
/// wakes nobody. It is also its own clients' end.
#[derive(Clone, Default)]
struct Forgetful {
    closed: Arc<AtomicBool>,
}

impl Engine for Forgetful {
    type Client = Self;
    type Closed = ();

    fn client(&self) -> Result<Self, FaultWire> {
        Ok(self.clone())
    }

    fn model_info(&self) -> Option<ModelInfo> {
        Some(ModelInfo {
            name: b"m".to_vec(),
            rules: vec![],
            max_request_tokens: 1,
            width: 1,
        })
    }

    fn poll(&mut self) -> Result<NextPoll, FaultWire> {
        Ok(NextPoll::Idle)
    }

    fn close(self, _: ServerEndReason) -> Result<(), FaultWire> {
        self.closed.store(true, Ordering::Release);
        Ok(())
    }
}

impl RequestQueue for Forgetful {
    type Answer = Self;

    fn ask(&self, _: RequestWire) -> Self {
        self.clone()
    }
}

impl PendingAdmission for Forgetful {
    type Stream = Self;

    fn take(&mut self) -> Option<Result<Self, SubmitErrorWire>> {
        Some(Ok(self.clone()))
    }

    fn give_up(self) {}
}

impl ItemStream for Forgetful {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        self.closed
            .load(Ordering::Acquire)
            .then_some(StreamItemWire::End(EndWire::Shutdown))
    }

    fn wake_on(&mut self, _: WaitingClient) {}

    fn stop(self, _: u32) {}
}

/// **A client that the engine forgot is woken when the server stops**, once its stream has its end.
#[test]
fn a_client_that_the_engine_forgot_is_woken_at_the_end() {
    let engine = ServedEngine::start(1, |_| Forgetful::default()).expect("it is served");
    let mut stream = engine
        .submit(RequestWire {
            inputs: vec![],
            params: vec![],
            rule: 0,
            label: 0,
        })
        .expect("it is let in");
    let (wake, woken) = mpsc::channel();
    stream.wake_on(Waker::from(Arc::new(ChannelWaker(wake))));
    assert_eq!(stream.try_next(), None);
    assert_eq!(
        (engine.health(), woken.try_recv()),
        (Health::Serving, Err(mpsc::TryRecvError::Empty))
    );
    engine.shutdown();
    assert_eq!(engine.health(), Health::Draining);
    woken.recv_timeout(LONG).expect("it is woken");
    assert_eq!(
        stream.try_next(),
        Some(StreamItemWire::End(EndWire::Shutdown))
    );
}
