//! **One reply for each request.** hyper hands each request to [`service`] and sends the result on
//! the connection that the request came on (trust assumption `http-library`). [`service`] makes a
//! [`ReplyRight`] for the request and passes both on. Only [`ReplyRight::respond`] makes a reply
//! ([`Replied`]), and it consumes the right. So a route can neither answer a request twice nor make
//! a reply without a request, and a route that gives no reply does not compile.
//!
//! The lint `http-reply-callsite` lets no other file of the frontends name hyper's `Response` or
//! `Frame`.
//!
//! The types do not show that a route answers with the stream of its own request. Each stream is a
//! local value of the call that submitted the request, and the tests in `many_clients_tests` check
//! who gets which reply.
use std::convert::Infallible;
use std::future::{poll_fn, Future};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use coral_frontend_traits::{UsageDetails, OutputStream, WakeOn};
use coral_runtime_requests::{EndWire, StreamItemWire};
use hyper::body::{Body, Bytes, Frame, Incoming, SizeHint};
use hyper::header::{HeaderValue, CACHE_CONTROL, CONNECTION, CONTENT_TYPE, RETRY_AFTER};
use hyper::service::{service_fn, Service};
use hyper::{Request, Response, StatusCode};

use super::reply::{ReplyStep, ReplyStream};
use super::room::ConnectionSlot;
use super::Place;
use crate::render::completion::ReplyMode;
use crate::render::errors::{self, Head, Status, Whole};

/// Marks a connection as having a request in hand, from the request's head until its reply is over.
/// Dropped with the reply, or earlier if the client left.
struct InHand(Arc<ConnectionSlot>);

impl InHand {
    fn new(connection_slot: Arc<ConnectionSlot>) -> Self {
        connection_slot.busy();
        InHand(connection_slot)
    }
}

impl Drop for InHand {
    fn drop(&mut self) {
        self.0.idle();
    }
}

/// **The right to answer one request.** [`service`] makes one when hyper hands the request over. It
/// cannot be cloned and nothing else makes one, so there is at most one reply for each request.
#[must_use]
pub(super) struct ReplyRight {
    in_hand: InHand,
    place: Place,
    last: bool,
}

/// What a request is answered with.
pub(super) enum Answer<S> {
    /// A complete reply.
    Whole(Whole),
    /// A reply that is sent as its stream yields, after the bytes `first`.
    Stream {
        head: Head,
        first: Vec<u8>,
        stream: Box<S>,
        reply: Box<ReplyStream>,
    },
}

/// **A request's reply**, as hyper sends it. Only [`ReplyRight::respond`] makes one.
pub(super) struct Replied<S>(Response<ReplyBody<S>>);

/// The service of the connection that holds `connection_slot`: it passes each request to `handle`
/// with the right to answer it.
pub(super) fn service<S, H, F>(
    connection_slot: Arc<ConnectionSlot>,
    handle: H,
) -> impl Service<Request<Incoming>, Response = Response<ReplyBody<S>>, Error = Infallible, Future: Send>
where
    S: OutputStream + WakeOn<Waker>,
    H: Fn(Request<Incoming>, ReplyRight) -> F,
    F: Future<Output = Replied<S>> + Send,
{
    service_fn(move |req| {
        let right = ReplyRight {
            in_hand: InHand::new(connection_slot.clone()),
            place: None,
            last: false,
        };
        let replied = handle(req, right);
        async move { Ok(replied.await.0) }
    })
}

impl ReplyRight {
    /// Makes the request hold `place` until its reply is over.
    pub(super) fn holding(self, place: Place) -> Self {
        ReplyRight { place, ..self }
    }

    /// Makes the connection close after the reply.
    pub(super) fn last(self) -> Self {
        ReplyRight { last: true, ..self }
    }

    /// Answers with `w`.
    pub(super) fn whole<S>(self, w: Whole) -> Replied<S> {
        self.respond(Answer::Whole(w))
    }

    /// **Answers the request** and consumes the right. This is the only place where a response is
    /// made.
    pub(super) fn respond<S>(self, answer: Answer<S>) -> Replied<S> {
        let ReplyRight {
            in_hand,
            place,
            last,
        } = self;
        let (head, pending, stream, reply) = match answer {
            Answer::Whole(w) => (w.head, w.body, None, None),
            Answer::Stream {
                head,
                first,
                stream,
                reply,
            } => (head, first, Some(stream), Some(reply)),
        };
        let body = ReplyBody {
            pending: nonempty(pending),
            stream,
            reply,
            taken: 0,
            _place: place,
            _in_hand: in_hand,
        };
        let (status, content_type) = match head {
            Head::Json(s) => (s, "application/json"),
            Head::EventStream => (Status::Ok, "text/event-stream"),
            Head::Prometheus => (Status::Ok, "text/plain; version=0.0.4; charset=utf-8"),
        };
        let mut r = Response::new(body);
        *r.status_mut() =
            StatusCode::from_u16(status.code()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let h = r.headers_mut();
        h.insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
        if head == Head::EventStream {
            h.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        }
        if status.retry_after() {
            h.insert(RETRY_AFTER, HeaderValue::from_static("1"));
        }
        let mut r = Replied(r);
        if last {
            r.close();
        }
        r
    }
}

impl<S> Replied<S> {
    /// Tells the client that the connection closes after this reply, and hyper to close it.
    pub(super) fn close(&mut self) {
        self.0
            .headers_mut()
            .insert(CONNECTION, HeaderValue::from_static("close"));
    }
}

/// What `stream` reports in addition to its tokens.
fn said(stream: &impl OutputStream) -> UsageDetails {
    UsageDetails {
        cached: stream.cached(),
        proposed_tokens: stream.proposed_tokens(),
    }
}

impl<S: OutputStream + WakeOn<Waker>> Answer<S> {
    /// The answer that `reply` makes of `stream`, after the bytes `first`. In a streaming mode it
    /// returns with the stream's first item, since an engine that gives the request up before that
    /// is answered as a whole; otherwise it waits until the reply is complete.
    pub(super) async fn of(
        mode: ReplyMode,
        mut reply: ReplyStream,
        stream: S,
        first: Vec<u8>,
    ) -> Self {
        let mut stream = Box::new(stream);
        let mut out = first;
        let mut taken = 0;
        loop {
            let item = poll_fn(|cx| poll_in_turn(&mut *stream, &mut taken, cx)).await;
            if mode.streams() && item == StreamItemWire::End(EndWire::Cancelled) {
                return Answer::Whole(errors::error(Status::Busy, errors::BUSY, None));
            }
            match reply.item(item, &|| said(&*stream), &mut out) {
                ReplyStep::More if mode.streams() => {
                    return Answer::Stream {
                        head: mode.head(),
                        first: out,
                        stream,
                        reply: Box::new(reply),
                    }
                }
                ReplyStep::More => {}
                ReplyStep::Stop(k) => {
                    stream.stop(k);
                    break;
                }
                ReplyStep::Over => break,
                ReplyStep::Failed(status, message) => {
                    return Answer::Whole(errors::error(status, message, None))
                }
            }
        }
        Answer::Whole(Whole {
            head: mode.head(),
            body: out,
        })
    }
}

/// The stream's next item, or `Pending` with the task's waker registered. The stream is checked
/// again after registering, so that an item that arrived in between is not missed.
fn poll_item<S: OutputStream + WakeOn<Waker>>(
    s: &mut S,
    cx: &mut Context<'_>,
) -> Poll<StreamItemWire> {
    if let Some(i) = s.try_next() {
        return Poll::Ready(i);
    }
    s.wake_on(cx.waker().clone());
    match s.try_next() {
        Some(i) => Poll::Ready(i),
        None => Poll::Pending,
    }
}

/// The most items a reply takes from its stream before its task lets the runtime thread's other
/// tasks run. An engine whose items are always ready must not keep the thread on one reply.
const ITEMS_A_TURN: u32 = 64;

/// [`poll_item`], but `Pending` (with the task woken at once) after [`ITEMS_A_TURN`] items in a
/// row; `taken` counts them.
fn poll_in_turn<S: OutputStream + WakeOn<Waker>>(
    s: &mut S,
    taken: &mut u32,
    cx: &mut Context<'_>,
) -> Poll<StreamItemWire> {
    if *taken >= ITEMS_A_TURN {
        *taken = 0;
        cx.waker().wake_by_ref();
        return Poll::Pending;
    }
    let item = poll_item(s, cx);
    *taken = if item.is_ready() { *taken + 1 } else { 0 };
    item
}

/// **A reply body**: bytes ready to send, then, while it streams, the request's stream and its
/// reply in progress. Dropping it (hyper does when the connection closes) drops the stream.
pub(super) struct ReplyBody<S> {
    pending: Option<Bytes>,
    stream: Option<Box<S>>,
    reply: Option<Box<ReplyStream>>,
    /// The items taken from the stream since this body last returned `Pending`.
    taken: u32,
    /// The request's place, given back when the body is dropped.
    _place: Place,
    /// Keeps the connection marked as having a request in hand while the body exists.
    _in_hand: InHand,
}

impl<S: OutputStream + WakeOn<Waker>> Body for ReplyBody<S> {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        let this = self.get_mut();
        if let Some(b) = this.pending.take() {
            return Poll::Ready(Some(Ok(Frame::data(b))));
        }
        let (next, out) = {
            let (Some(stream), Some(reply)) = (this.stream.as_mut(), this.reply.as_mut()) else {
                return Poll::Ready(None);
            };
            let mut out = Vec::new();
            loop {
                let item = match poll_in_turn(&mut **stream, &mut this.taken, cx) {
                    Poll::Ready(i) => i,
                    Poll::Pending => return Poll::Pending,
                };
                let next = reply.item(item, &|| said(&**stream), &mut out);
                if next != ReplyStep::More || !out.is_empty() {
                    break (next, out);
                }
            }
        };
        match next {
            ReplyStep::More => {}
            ReplyStep::Stop(k) => {
                if let Some(s) = this.stream.take() {
                    s.stop(k);
                }
                this.reply = None;
            }
            ReplyStep::Over | ReplyStep::Failed(..) => {
                this.stream = None;
                this.reply = None;
            }
        }
        match nonempty(out) {
            Some(b) => Poll::Ready(Some(Ok(Frame::data(b)))),
            None => Poll::Ready(None),
        }
    }

    fn is_end_stream(&self) -> bool {
        self.pending.is_none() && self.stream.is_none()
    }

    fn size_hint(&self) -> SizeHint {
        match (&self.pending, &self.stream) {
            (Some(b), None) => SizeHint::with_exact(u64::try_from(b.len()).unwrap_or(u64::MAX)),
            (None, None) => SizeHint::with_exact(0),
            _ => SizeHint::default(),
        }
    }
}

fn nonempty(b: Vec<u8>) -> Option<Bytes> {
    (!b.is_empty()).then(|| Bytes::from(b))
}

#[cfg(test)]
mod tests {
    use super::super::room::Room;
    use super::*;
    use coral_runtime_requests::{ChunkWire, EndWire};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// **A right cannot be cloned.** If it were `Clone`, both implementations below would apply to
    /// it and this would not compile.
    #[test]
    fn a_right_is_not_copied() {
        trait Copied<Which> {
            const NO: bool = true;
        }
        impl<T> Copied<()> for T {}
        impl<T: Clone> Copied<u8> for T {}
        const { assert!(<ReplyRight as Copied<_>>::NO) }
    }

    /// A stream that always has another token, which it may still change, so its reply never has a
    /// byte to send. It counts the items taken. It ends after 10,000, so that a reply that does not
    /// yield fails its test instead of hanging it.
    struct Unsettled(u32);

    impl OutputStream for Unsettled {
        fn try_next(&mut self) -> Option<StreamItemWire> {
            self.0 += 1;
            if self.0 > 10_000 {
                return Some(StreamItemWire::End(EndWire::Shutdown));
            }
            Some(StreamItemWire::Chunk(ChunkWire {
                at: 0,
                data: coral_runtime_requests::tensor::of_u32s(&[0]),
                settled: false,
            }))
        }

        fn stop(self, _k: u32) {}
    }

    impl WakeOn<Waker> for Unsettled {
        fn wake_on(&mut self, _w: Waker) {}
    }

    /// Counts its wakes.
    struct Wakes(AtomicUsize);

    impl std::task::Wake for Wakes {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// **One poll of a reply body takes at most [`ITEMS_A_TURN`] items**, then asks to be polled
    /// again; the next poll goes on.
    #[test]
    fn one_poll_of_a_body_is_bounded() {
        let wakes = Arc::new(Wakes(AtomicUsize::new(0)));
        let waker = Waker::from(wakes.clone());
        let mut cx = Context::from_waker(&waker);
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime");
        let connection_slot = rt
            .block_on(Room::new(2, 1).connection_slot())
            .expect("a connection slot");
        let reply = super::super::reply::tests::reply(true, &[], 4);
        let mut body = ReplyBody {
            pending: None,
            stream: Some(Box::new(Unsettled(0))),
            reply: Some(Box::new(reply)),
            taken: 0,
            _place: None,
            _in_hand: InHand::new(Arc::new(connection_slot)),
        };
        for turn in 1..=3u32 {
            assert!(Pin::new(&mut body).poll_frame(&mut cx).is_pending());
            assert_eq!(body.stream.as_ref().map(|s| s.0), Some(turn * ITEMS_A_TURN));
            assert_eq!(
                wakes.0.load(Ordering::SeqCst),
                usize::try_from(turn).expect("a small count")
            );
        }
    }
}
