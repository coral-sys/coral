//! An engine of another design: no session, no controller and no device. It is plain Rust over the
//! seam, the wire and the server's [`SessionHandle`], as an outside author would write it.
use coral_runtime_executor::{PendingAdmission, RequestQueue, Engine, ItemStream, NextPoll};
use coral_server_worker::SessionHandle;
use coral_runtime_requests::tensor::{of_u32s, words};
use coral_runtime_requests::{
    ChunkWire, EndWire, FaultWire, ModelInfo, RequestWire, RuleInfo, ServerEndReason,
    StreamItemWire, SubmitErrorWire, WaitingClient,
};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The decode rule that it says it serves.
pub const RULE: &str = "example/counting";
/// Its tokens are below this.
pub const VOCAB: u32 = 1 << 20;
/// The tokens that a request may have, its prompt's and its answer's.
pub const PLACES: u64 = 1 << 20;
/// The time between two tokens, in microseconds.
const PAUSE: u64 = 1_000;

/// **An engine that counts down.** A request for `n` tokens gets `n`, `n - 1`, ... 1, one token a
/// turn, with a pause between two turns. It lets a request in at its next turn, so a client waits
/// for its answer and for its tokens.
pub struct Counting {
    /// How its clients are woken.
    handle: SessionHandle,
    asked: Queue,
    /// Those that were let in and have tokens to come, with how many.
    on: Vec<(Request, Left)>,
}

/// The tokens that a request got, and those that it asked for.
struct Left {
    got: u32,
    most: u32,
}

/// The requests that no turn has seen yet, with the tokens that each asks for.
type Queue = Arc<Mutex<Vec<(Request, u32)>>>;

/// What the engine and one client share.
type Request = Arc<Mutex<Place>>;

/// Where the answer and the items of one request lie.
#[derive(Default)]
struct Place {
    let_in: bool,
    items: VecDeque<StreamItemWire>,
    /// The number of the client that sleeps until an item comes.
    sleeper: Option<WaitingClient>,
    /// The client left.
    left: bool,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Its clients' end.
pub struct RequestSender(Queue);

/// An answer to come.
pub struct Answer(Option<Request>);

/// The items of a request.
pub struct Items(Request);

impl RequestQueue for RequestSender {
    type Answer = Answer;

    fn ask(&self, r: RequestWire) -> Answer {
        let most = r
            .params
            .iter()
            .find(|p| p.name == "max_new")
            .and_then(|p| words(&p.data)?.next());
        let request = Request::default();
        let most = most.and_then(|n| u32::try_from(n).ok()).unwrap_or(1);
        lock(&self.0).push((Arc::clone(&request), most));
        Answer(Some(request))
    }
}

impl PendingAdmission for Answer {
    type Stream = Items;

    fn take(&mut self) -> Option<Result<Items, SubmitErrorWire>> {
        let request = self.0.take_if(|r| lock(r).let_in)?;
        Some(Ok(Items(request)))
    }

    fn give_up(self) {
        self.0.iter().for_each(|r| lock(r).left = true);
    }
}

impl ItemStream for Items {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        lock(&self.0).items.pop_front()
    }

    fn wake_on(&mut self, number: WaitingClient) {
        lock(&self.0).sleeper = Some(number);
    }

    // Dropping it ends the request.
    fn stop(self, _k: u32) {}
}

impl Drop for Items {
    fn drop(&mut self) {
        lock(&self.0).left = true;
    }
}

/// That it ended.
pub struct Ended;

impl Counting {
    /// An engine whose clients wait in `handle`.
    pub fn new(handle: SessionHandle) -> Self {
        Counting {
            handle,
            asked: Queue::default(),
            on: Vec::new(),
        }
    }

    /// Puts `item` where the client of `request` reads, and wakes it.
    fn give(&self, request: &Request, item: StreamItemWire) {
        let sleeper = {
            let mut place = lock(request);
            place.items.push_back(item);
            place.sleeper.take()
        };
        self.handle.clients().wake_all(sleeper);
    }
}

impl Engine for Counting {
    type Client = RequestSender;

    type Closed = Ended;

    fn client(&self) -> Result<RequestSender, FaultWire> {
        Ok(RequestSender(Arc::clone(&self.asked)))
    }

    fn model_info(&self) -> Option<ModelInfo> {
        let rule = RuleInfo {
            id: RULE.into(),
            words: vec![VOCAB.into()],
        };
        Some(ModelInfo {
            name: b"counting".to_vec(),
            rules: vec![rule],
            max_request_tokens: PLACES,
            width: 1,
        })
    }

    fn poll(&mut self) -> Result<NextPoll, FaultWire> {
        let new = std::mem::take(&mut *lock(&self.asked));
        if !new.is_empty() {
            for (request, most) in new {
                lock(&request).let_in = true;
                self.on.push((request, Left { got: 0, most }));
            }
            self.handle.answered();
        }
        let mut on = std::mem::take(&mut self.on);
        on.retain_mut(|(request, left)| {
            if lock(request).left {
                return false;
            }
            if left.got < left.most {
                let data = of_u32s(&[left.most - left.got]);
                self.give(
                    request,
                    StreamItemWire::Chunk(ChunkWire {
                        at: left.got.into(),
                        data,
                        settled: true,
                    }),
                );
                left.got += 1;
            }
            let goes_on = left.got < left.most;
            if !goes_on {
                self.give(request, StreamItemWire::End(EndWire::Done));
            }
            goes_on
        });
        self.on = on;
        self.handle.count(self.on.len(), 0);
        Ok(if self.on.is_empty() {
            NextPoll::Idle
        } else {
            NextPoll::After(PAUSE)
        })
    }

    fn close(self, _why: ServerEndReason) -> Result<Ended, FaultWire> {
        for (request, _) in &self.on {
            self.give(request, StreamItemWire::End(EndWire::Shutdown));
        }
        Ok(Ended)
    }
}
