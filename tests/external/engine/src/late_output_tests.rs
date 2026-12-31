//! The console before an engine whose output is never there when it first looks.
use super::Console;
use coral_runtime_executor::{PendingAdmission, RequestQueue, Engine, ItemStream, NextPoll};
use coral_frontend_traits::{Listen, Stopped};
use coral_server_worker::{ServedEngine, SessionHandle};
use coral_runtime_requests::tensor::of_u32s;
use coral_runtime_requests::{
    ChunkWire, EndWire, FaultWire, ModelInfo, RequestWire, ServerEndReason, StreamItemWire,
    SubmitErrorWire, WaitingClient,
};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// How many chunks an answer has.
const CHUNKS: u64 = 3;

/// What the engine and its one client share.
#[derive(Default)]
struct Place {
    item: Option<StreamItemWire>,
    /// The number of the client that sleeps until an item comes.
    sleeper: Option<WaitingClient>,
}

type Shared = Arc<Mutex<Place>>;

fn lock(place: &Shared) -> MutexGuard<'_, Place> {
    place.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An engine with one request. It hands out the next item only once its client sleeps.
struct Late {
    handle: SessionHandle,
    place: Shared,
    sent: u64,
}

struct Sender(Shared);
struct Answer(Option<Shared>);
struct Items(Shared);

impl RequestQueue for Sender {
    type Answer = Answer;

    fn ask(&self, _r: RequestWire) -> Answer {
        Answer(Some(Arc::clone(&self.0)))
    }
}

impl PendingAdmission for Answer {
    type Stream = Items;

    fn take(&mut self) -> Option<Result<Items, SubmitErrorWire>> {
        self.0.take().map(|place| Ok(Items(place)))
    }

    fn give_up(self) {}
}

impl ItemStream for Items {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        lock(&self.0).item.take()
    }

    fn wake_on(&mut self, number: WaitingClient) {
        lock(&self.0).sleeper = Some(number);
    }

    fn stop(self, _k: u32) {}
}

impl Engine for Late {
    type Client = Sender;
    type Closed = ();

    fn client(&self) -> Result<Sender, FaultWire> {
        Ok(Sender(Arc::clone(&self.place)))
    }

    fn model_info(&self) -> Option<ModelInfo> {
        Some(ModelInfo {
            name: Vec::new(),
            rules: Vec::new(),
            max_request_tokens: 0,
            width: 1,
        })
    }

    fn poll(&mut self) -> Result<NextPoll, FaultWire> {
        let mut place = lock(&self.place);
        if let Some(sleeper) = place.sleeper.take_if(|_| self.sent <= CHUNKS) {
            place.item = Some(if self.sent < CHUNKS {
                let word = u32::try_from(self.sent).unwrap_or(u32::MAX);
                StreamItemWire::Chunk(ChunkWire {
                    at: self.sent,
                    data: of_u32s(&[word]),
                    settled: true,
                })
            } else {
                StreamItemWire::End(EndWire::Done)
            });
            self.sent += 1;
            drop(place);
            self.handle.clients().wake(sleeper);
        }
        Ok(NextPoll::After(1_000))
    }

    fn close(self, _why: ServerEndReason) -> Result<(), FaultWire> {
        Ok(())
    }
}

/// **The console has the whole answer of an engine that is never ready at once**: each chunk in its
/// order, though every one of them, and the end, comes after the console has found nothing.
#[test]
fn output_that_comes_late_is_not_lost() {
    let (tell, ended) = mpsc::channel();
    std::thread::spawn(move || {
        let late = |handle| Late {
            handle,
            place: Shared::default(),
            sent: 0,
        };
        let engine = ServedEngine::start(1, late).expect("it is served");
        let (chunk, chunks) = mpsc::channel();
        let console =
            Console(move |c: ChunkWire| chunk.send((c.at, c.data)).expect("the test reads them"));
        let stopped = engine.serve(
            console,
            Listen {
                host: [127, 0, 0, 1],
                port: 0,
            },
        );
        tell.send((stopped, chunks.iter().collect::<Vec<_>>()))
            .expect("the test waits for it");
    });
    let (stopped, chunks) = ended
        .recv_timeout(Duration::from_secs(20))
        .expect("the answer ends");
    let whole: Vec<_> = (0..CHUNKS)
        .zip(0..)
        .map(|(at, word)| (at, of_u32s(&[word])))
        .collect();
    assert_eq!(chunks, whole);
    assert_eq!(stopped, Ok(Stopped::Finished));
}
