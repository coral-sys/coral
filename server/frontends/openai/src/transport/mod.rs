//! **The HTTP transport**: hyper over tokio, and the only module that names either. It routes each
//! request by `(method, path)`, reads a bounded body, runs parse, admission and
//! `EngineClient::submit`, and sends the reply as the engine's stream yields it.
//!
//! | route | answer |
//! | --- | --- |
//! | `GET /health` | `{"status":"ok"}`; 503 with `draining` once the server closes, with `faulted` once the engine failed or a step hangs |
//! | `GET /v1/models` | the served model |
//! | `GET /metrics` | the engine's counters as Prometheus text |
//! | `POST /v1/completions`, `POST /v1/chat/completions` | the reply: server-sent events when the request streams, else one JSON body |
//! | `POST /v1/embeddings` | 501 |
//! | a known path with another method | 405; any other path: 404 |
//!
//! Limits ([`ServeLimits`]):
//! - A body longer than [`ServeLimits::max_body`] (at most [`MAX_BODY_CAP`], 64 MiB) is refused
//!   with 413, a head longer than 64 KiB with 431.
//! - A body that takes longer than [`ServeLimits::body_timeout`] to arrive is refused with 400. A
//!   connection on which no whole request head arrives within [`ServeLimits::head_timeout`] is
//!   closed.
//! - A write that the client does not take for [`ServeLimits::write_timeout`] closes the
//!   connection. At most [`ServeLimits::max_unsent`] reply bytes wait in a connection's buffer.
//! - At most [`ServeLimits::max_connections`] connections are open, and at most
//!   [`ServeLimits::max_requests`] requests are served at once. A further request waits, and is
//!   refused with 503 after [`ServeLimits::place_timeout`], or at once when
//!   [`ServeLimits::max_waiting`] wait already. Where the model takes pictures, a request asks for
//!   its place only once its body and its pictures are read (`PictureRoom`).
//!
//! `GET /health`, `GET /metrics` and `GET /v1/models` need no place, so a full server can still be
//! watched: an operator who cannot reach `/health` restarts a healthy server. A request for a path
//! or with a method that is not served needs none either. Requests that are served or wait never
//! take all connections. When few connections are free, one that has had no request in hand for a
//! tenth of a second closes, the longest idle first. That includes one on which nothing was sent
//! yet: before its first line nobody knows whether it is a health check.
//!
//! A closed connection drops its reply and with it the request's stream, which the engine then
//! frees. Each connection is its own task, so a slow client holds up only itself.
//!
//! Closing: on SIGTERM or SIGINT the server calls `EngineClient::shutdown` (every live stream then
//! ends with `Shutdown`, which the finish rule answers `abort` after a token and 503 before any),
//! answers every new request 503 with `Connection: close` while it drains, waits until every
//! connection that was answered has sent its reply's last byte and closed (at most
//! [`ServeLimits::drain_timeout`]), and [`serve`] returns the signal's name for the server to
//! report.

mod files;
mod io;
mod listening;
mod pair;
pub mod reply;
mod room;

use std::future::{poll_fn, Future};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::Waker;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use coral_frontend_traits::{EngineClient, Health, ServeFault, Stopped, WakeOn};
use coral_runtime_requests::{AuxiliaryInputRefusalWire, SubmitErrorWire};
use hyper::body::{Body, Incoming};
use hyper::header::{HeaderMap, CONTENT_LENGTH};
use hyper::server::conn::http1;
use hyper::Method;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::net::TcpListener;
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};

use crate::admit::{self, AdmittedRequest, RefusedRequest, ServedModel};
use crate::parse::chat::{chat as parse_chat, Chat, Segs};
use crate::parse::completion::{completion as parse_completion, Completion, OpenAiRequest, Prompt};
use crate::render::chat::{ChatReply, ChatReq};
use crate::render::completion::{Reply, ReplyMode, ReplyReq};
use crate::render::errors::{self, Status, Whole};
use crate::text::{ChatOwner, Lead};
pub use files::TooFewFiles;
pub use listening::{listen, Listening, NotListening, QUEUE};
use pair::{Answer, Replied, ReplyRight};
use reply::{Asked, ReplyStream, Writer};
use room::{Room, QUIET};

/// The largest request body this server reads: 64 MiB.
pub const MAX_BODY_CAP: usize = 64 << 20;

/// The longest head of a request, its path included: 64 KiB. A longer one is refused with 431. It
/// is bounded because a request that waits keeps its head in memory.
const MAX_HEAD: usize = 64 << 10;

/// The smallest connection buffer hyper accepts.
const MIN_BUF: usize = 8 << 10;

/// **The transport's limits.**
#[derive(Clone, Copy, Debug)]
pub struct ServeLimits {
    /// The largest request body read; a larger one is refused with 413. Capped at [`MAX_BODY_CAP`].
    pub max_body: usize,
    /// The most connections open at once (at least 1). Past it a client is not accepted: it waits
    /// in the listening socket's queue, and each reply sent then closes its connection, so that
    /// clients that keep theirs busy do not shut it out. [`listen`] lowers it to what the process's
    /// limit on open files allows ([`ServeLimits::fitted`]).
    pub max_connections: usize,
    /// The most requests served at once (at least 1). A request counts from when its head was read,
    /// or, where the model takes pictures, from when its body and pictures were read. It counts
    /// until its reply is over, or, if its client left before, until the engine has taken or
    /// refused it. `GET /health`, `/metrics` and `/v1/models` are not counted. Below
    /// `max_connections`, so that connections are left for those.
    pub max_requests: usize,
    /// The most requests that wait to be one of `max_requests`; a further one is refused with 503
    /// at once. Fewer may wait when `max_connections` leaves no room for more, beside
    /// `max_requests` and the connections that are kept free: one in eight, at most 64.
    pub max_waiting: usize,
    /// How long a request may wait to be one of `max_requests` before it is refused with 503. Its
    /// body is not read while it waits, so a client that left is noticed only after the wait, and
    /// counts among `max_waiting` until then. Where the model takes pictures, the body was read
    /// before, and a chat may wait this long for its pictures to be read, too.
    pub place_timeout: Duration,
    /// How long a client may take to send a request's head, counted from when the server could
    /// first read it: from accepting the connection, or from the end of the reply before. So it is
    /// also how long a connection may stay idle.
    pub head_timeout: Duration,
    /// How long a client may take to send a request's body.
    pub body_timeout: Duration,
    /// How long a write may wait on a client that does not read before its connection is closed.
    pub write_timeout: Duration,
    /// The most reply bytes a connection buffers beyond what its socket took (at least 8 KiB).
    /// hyper uses the same number for the part of a request that it reads ahead, also while the
    /// request waits. A connection keeps its buffers, so this should be small.
    pub max_unsent: usize,
    /// How long closing waits for the replies in flight to be sent.
    pub drain_timeout: Duration,
}

impl Default for ServeLimits {
    fn default() -> Self {
        ServeLimits {
            max_body: MAX_BODY_CAP,
            max_connections: 5120,
            max_requests: 4096,
            max_waiting: 4096,
            place_timeout: Duration::from_secs(10),
            head_timeout: Duration::from_secs(30),
            body_timeout: Duration::from_secs(60),
            write_timeout: Duration::from_secs(30),
            max_unsent: 64 << 10,
            drain_timeout: Duration::from_secs(30),
        }
    }
}

/// The most connections that are kept from requests ([`ServeLimits::kept`]).
const KEPT: usize = 64;

impl ServeLimits {
    /// How many connections are kept free of requests that are served or wait.
    fn kept(&self) -> usize {
        (self.max_connections / 8).clamp(1, KEPT)
    }

    /// The most requests that wait: [`ServeLimits::max_waiting`], or as many as the connections
    /// leave room for.
    fn waiting(&self) -> usize {
        self.max_waiting.min(
            self.max_connections
                .saturating_sub(self.max_requests)
                .saturating_sub(self.kept()),
        )
    }
}

/// **Serves the OpenAI routes on `on`** until SIGTERM or SIGINT, then closes (see the module doc)
/// and returns which signal it was. [`listen`] took the signals over, so one that came since then
/// is not lost.
pub fn serve<E>(engine: E, served: ServedModel, on: Listening) -> Result<Stopped, ServeFault>
where
    E: EngineClient + 'static,
    E::Stream: WakeOn<Waker> + 'static,
{
    let Listening {
        rt,
        listener,
        limits,
        stops,
    } = on;
    Ok(run_to_end(rt, async move {
        Stopped::Signal(
            run(
                listener,
                Arc::new(engine),
                Arc::new(served),
                limits,
                stops.first(),
            )
            .await,
        )
    }))
}

/// How long the server's exit waits for work on tokio's blocking threads. By then every reply is
/// sent or given up, so what still runs there (encoding a long prompt, a submit waiting for the
/// engine's answer) is for no client.
const EXIT_WAIT: Duration = Duration::from_secs(1);

/// Runs `f` on `rt`, then ends the runtime within [`EXIT_WAIT`]: dropping it would wait for its
/// blocking threads without limit.
fn run_to_end<T>(rt: tokio::runtime::Runtime, f: impl Future<Output = T>) -> T {
    let r = rt.block_on(f);
    rt.shutdown_timeout(EXIT_WAIT);
    r
}

/// What every connection of one server shares.
struct Shared<E> {
    engine: Arc<E>,
    served: Arc<ServedModel>,
    cfg: ServeLimits,
    /// Numbers the response ids.
    serial: AtomicU64,
    /// Whether the stop signal came: every new request is then answered 503, and each connection is
    /// told to close.
    closing: watch::Sender<bool>,
    /// The connections that closing waits for: each [`Answered`] one still open.
    answered: Arc<AtomicUsize>,
    /// The places of the requests served at once.
    places: Arc<Semaphore>,
    /// How many further requests may wait for a place.
    waits: Semaphore,
    /// The room for bodies and pictures. Used only where the model takes pictures.
    pictures: PictureRoom,
    /// The connections' slots, and which connection closes when few are free.
    room: Arc<Room>,
}

/// **Whether one connection is owed an answer, or had one**: set when the head of its first request
/// has arrived, and counted from then until the connection closes. A reply's last bytes are still
/// in the connection's buffer when its stream is over, and only the connection's end shows they
/// were sent, so closing waits for the connection. One on which no request arrived is owed nothing
/// and is not waited for.
struct Answered {
    count: Arc<AtomicUsize>,
    on: AtomicBool,
}

impl Answered {
    fn new(count: Arc<AtomicUsize>) -> Self {
        Answered {
            count,
            on: AtomicBool::new(false),
        }
    }

    fn begin(&self) {
        if !self.on.swap(true, Ordering::SeqCst) {
            self.count.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn began(&self) -> bool {
        self.on.load(Ordering::SeqCst)
    }
}

impl Drop for Answered {
    fn drop(&mut self) {
        if self.began() {
            self.count.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Serves every connection `listener` accepts, each in its own task, until `stop` gives a reason;
/// then closes and returns it.
pub(crate) async fn run<E, F>(
    listener: TcpListener,
    engine: Arc<E>,
    served: Arc<ServedModel>,
    cfg: ServeLimits,
    stop: F,
) -> F::Output
where
    E: EngineClient + 'static,
    E::Stream: WakeOn<Waker> + 'static,
    F: Future,
{
    run_with(
        listener,
        engine,
        served,
        cfg,
        PictureRoom::new(&cfg, PICTURES_AT_ONCE, BODIES),
        stop,
    )
    .await
}

/// [`run`], with this room for reading pictures.
async fn run_with<E, F>(
    listener: TcpListener,
    engine: Arc<E>,
    served: Arc<ServedModel>,
    cfg: ServeLimits,
    pictures: PictureRoom,
    stop: F,
) -> F::Output
where
    E: EngineClient + 'static,
    E::Stream: WakeOn<Waker> + 'static,
    F: Future,
{
    let shared = Arc::new(Shared {
        engine,
        served,
        cfg,
        serial: AtomicU64::new(0),
        closing: watch::Sender::new(false),
        answered: Arc::new(AtomicUsize::new(0)),
        places: semaphore(cfg.max_requests),
        waits: Semaphore::new(cfg.waiting().min(Semaphore::MAX_PERMITS)),
        pictures,
        room: Room::new(cfg.max_connections, cfg.kept()),
    });
    let acceptor = tokio::spawn(accept(listener, shared.clone()));
    let room = shared.room.clone();
    let keeper = tokio::spawn(async move { room.keep().await });
    let reason = stop.await;
    shared.closing.send_replace(true);
    shared.engine.shutdown();
    let deadline = tokio::time::Instant::now() + cfg.drain_timeout;
    while shared.answered.load(Ordering::SeqCst) > 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    acceptor.abort();
    keeper.abort();
    reason
}

/// A semaphore of `n` permits, at least 1.
fn semaphore(n: usize) -> Arc<Semaphore> {
    Arc::new(Semaphore::new(n.clamp(1, Semaphore::MAX_PERMITS)))
}

/// The accept loop: one task per connection, at most [`ServeLimits::max_connections`] of them open.
async fn accept<E>(listener: TcpListener, shared: Arc<Shared<E>>)
where
    E: EngineClient + 'static,
    E::Stream: WakeOn<Waker> + 'static,
{
    // `connection_slot` waits for a free slot and never gives `None`, so the loop runs until its
    // task is aborted.
    while let Some(connection_slot) = shared.room.connection_slot().await {
        let sock = match listener.accept().await {
            Ok((sock, _)) => sock,
            Err(_) => {
                // Out of descriptors or a connection reset before accept: try again shortly.
                tokio::time::sleep(Duration::from_millis(10)).await;
                continue;
            }
        };
        let address: Option<Arc<str>> = sock.peer_addr().ok().map(|at| at.ip().to_string().into());
        let Ok(io) = io::WriteTimeout::new(sock, shared.cfg.write_timeout) else {
            continue;
        };
        let shared = shared.clone();
        tokio::spawn(async move {
            // Until the head of its first request is there, the connection counts as idle.
            let connection_slot = Arc::new(connection_slot);
            connection_slot.idle();
            let cfg = shared.cfg;
            let io = TokioIo::new(io);
            let mut closing = shared.closing.subscribe();
            let answered = Arc::new(Answered::new(shared.answered.clone()));
            let of_conn = answered.clone();
            let of_reqs = connection_slot.clone();
            let svc = pair::service(of_reqs, move |req, right| {
                let (shared, answered, address) =
                    (shared.clone(), of_conn.clone(), address.clone());
                async move {
                    let mut r = route(&shared, &answered, req, right, address).await;
                    answered.begin();
                    // No slot is free: every connection is open, or the accept loop holds the last
                    // slot while it waits for a client. This connection closes after its reply to
                    // make room for the next client.
                    if *shared.closing.borrow() || shared.room.full() {
                        r.close();
                    }
                    r
                }
            });
            let conn = http1::Builder::new()
                .timer(TokioTimer::new())
                .header_read_timeout(cfg.head_timeout)
                .max_header_size(MAX_HEAD)
                .max_buf_size(cfg.max_unsent.max(MIN_BUF))
                .serve_connection(io, svc);
            let mut conn = std::pin::pin!(conn);
            // An error means the client left, broke the protocol or stopped reading; dropping the
            // connection dropped its reply and stream, so there is nothing more to do.
            let asked_to_close = tokio::select! {
                // A request that has arrived is taken first, before the connection can be closed
                // for others.
                biased;
                Ok(()) | Err(_) = conn.as_mut() => return,
                _ = closing.wait_for(|c| *c) => false,
                () = connection_slot.asked_to_close() => true,
            };
            if asked_to_close {
                if !answered.began() {
                    return;
                }
                // No request is in hand, but the last reply may still be on its way to a slow
                // client. After `QUIET`, this slot is no longer counted as about to be free, and
                // another connection is asked.
                conn.as_mut().graceful_shutdown();
                if tokio::time::timeout(QUIET, conn.as_mut()).await.is_ok() {
                    return;
                }
                connection_slot.slow();
            }
            // An answered connection sends what it owes and closes (at once when it is idle).
            // Another one's first request may be on its way: it is still answered, 503 with
            // `Connection: close`.
            if answered.began() {
                conn.as_mut().graceful_shutdown();
            }
            match conn.await {
                Ok(()) | Err(_) => {}
            }
        });
    }
}

/// The answer to a request once the server closes.
const SHUTTING_DOWN: &str = "the server is shutting down";

/// Which generation route a request took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Completion,
    Chat,
}

/// A request that waits for a place. The engine is told when the wait begins, and when it ends.
struct Waits<'a, E: EngineClient>(&'a E);

impl<'a, E: EngineClient> Waits<'a, E> {
    fn on(engine: &'a E) -> Self {
        engine.waits_outside(true);
        Waits(engine)
    }
}

impl<E: EngineClient> Drop for Waits<'_, E> {
    fn drop(&mut self) {
        self.0.waits_outside(false);
    }
}

async fn route<E>(
    shared: &Shared<E>,
    answered: &Answered,
    req: hyper::Request<Incoming>,
    right: ReplyRight,
    address: Option<Arc<str>>,
) -> Replied<E::Stream>
where
    E: EngineClient + 'static,
    E::Stream: WakeOn<Waker> + 'static,
{
    let closing = *shared.closing.borrow();
    let (engine, served) = (&*shared.engine, &shared.served);
    let (method, path) = (req.method().clone(), req.uri().path().to_owned());
    if method == Method::GET && path == "/health" {
        let health = match engine.health() {
            // The engine is told to stop right after the server closes.
            Health::Serving if closing => Health::Draining,
            other => other,
        };
        return right.whole(errors::health(health, engine.untested_driver()));
    }
    if closing {
        return right.whole(errors::error(Status::Unavailable, SHUTTING_DOWN, None));
    }
    // From here on the request gets an answer in every case, so closing waits for it.
    answered.begin();
    // These read no body and give the engine no work, so they need no place, and a full server
    // still answers them.
    match (&method, path.as_str()) {
        (&Method::GET, "/v1/models") => {
            return right.whole(errors::models(served.name(), served.owner(), now()))
        }
        (&Method::GET, "/metrics") => {
            return right.whole(errors::metrics(
                served.name(),
                &engine.metrics(),
                &engine.counts(),
            ))
        }
        _ => {}
    }
    // A request for what is not served needs no place either, and must not take one from a request
    // that is served. Its body is not read, so if it has one, nothing can follow it on this
    // connection.
    let stray = |right: ReplyRight, answer| match req.body().is_end_stream() {
        true => right.whole(answer),
        false => right.last().whole(answer),
    };
    let kind = match (method, path.as_str()) {
        (Method::POST, "/v1/completions") => Kind::Completion,
        (Method::POST, "/v1/chat/completions") => Kind::Chat,
        (Method::POST, "/v1/embeddings") => return stray(right, errors::embeddings_not_served()),
        (
            _,
            "/health"
            | "/v1/models"
            | "/metrics"
            | "/v1/completions"
            | "/v1/chat/completions"
            | "/v1/embeddings",
        ) => {
            return stray(right, errors::plain(Status::MethodNotAllowed));
        }
        _ => return stray(right, errors::plain(Status::NotFound)),
    };
    let whose = address.map(|a| whose(served, &a, req.headers()));
    // Where the model takes pictures, the place comes later (`PictureRoom`).
    if served.pictures().is_some() {
        return match shared.pictures.inside.clone().try_acquire_owned() {
            Ok(inside) => {
                generate(
                    shared,
                    None,
                    Some(Arc::new(inside)),
                    req,
                    right,
                    kind,
                    whose,
                )
                .await
            }
            Err(_) => right.last().whole(errors::error(Status::Busy, BUSY, None)),
        };
    }
    match take_place(shared, None, Share::default()).await {
        Ok(place) => {
            generate(
                shared,
                place.clone(),
                None,
                req,
                right.holding(place),
                kind,
                whose,
            )
            .await
        }
        // Without a place the request's body is not read, so nothing can follow it on this
        // connection.
        Err(w) => right.last().whole(w),
    }
}

const BUSY: &str = "the server is busy; try again";

/// A place among [`ServeLimits::max_requests`], waited for if none is free, or the answer to a
/// refusal. The place keeps `inside` and `reply` until it is dropped.
async fn take_place<E: EngineClient>(
    shared: &Shared<E>,
    inside: Inside,
    reply: Share,
) -> Result<Place, Whole> {
    let held = |served| {
        Ok(Some(Arc::new(Held {
            _reply: reply,
            _served: served,
            _inside: inside,
        })))
    };
    let refuse = |status, message| Err(errors::error(status, message, None));
    // If a place is free, nobody waits for it: the semaphore gives a place that comes back to the
    // first that waits.
    if let Ok(place) = shared.places.clone().try_acquire_owned() {
        return held(place);
    }
    let Ok(_waits) = shared.waits.try_acquire() else {
        return refuse(Status::Busy, BUSY);
    };
    let _told = Waits::on(&*shared.engine);
    let mut closing = shared.closing.subscribe();
    tokio::select! {
        // Closing first: it frees places, and a request that waited is refused then, not served.
        biased;
        _ = closing.wait_for(|c| *c) => refuse(Status::Unavailable, SHUTTING_DOWN),
        place = shared.places.clone().acquire_owned() => match place {
            Ok(place) => held(place),
            // The semaphore is never closed.
            Err(_) => refuse(Status::Busy, BUSY),
        },
        () = tokio::time::sleep(shared.cfg.place_timeout) => refuse(Status::Busy, BUSY),
    }
}

/// A request body at most this long is parsed and admitted on the connection's worker; a longer one
/// on tokio's blocking pool, since it would hold up the worker's other connections. Encoding takes
/// about 2 us a token (Qwen3.6's tokenizer: 99,001 tokens in 165 to 219 ms, release build), so a
/// body of this size, about 2,000 tokens of plain text, takes under 5 ms.
const INLINE_BODY: usize = 8 << 10;

/// How many chats have their pictures read at once, over the whole server. Each takes one blocking
/// thread, and the resize's threads while that runs. Beside what is counted in [`BODIES`], each
/// takes a file of up to 32 MiB and the decoder's memory ([`crate::picture::decode_bound`]).
const PICTURES_AT_ONCE: usize = 8;

/// The memory for bodies and read pictures, in KiB, on a server whose model takes pictures: 2 GiB.
const BODIES: usize = 2 << 20;

/// **The most memory that reading pictures takes on a server whose model takes them**, in bytes: 2
/// GiB for bodies and read pictures, and for each of the chats whose pictures are read at once a
/// file and the decoder's memory for the largest picture taken, a PNG as wide as a header can say.
/// The pictures of requests that are being served come on top.
pub const READING_TAKES: u64 = {
    let height = (crate::picture::MAX_PIXELS / crate::picture::MAX_SIDE as u64) as u32;
    let each = crate::picture::MAX_FILE as u64
        + crate::picture::decode_bound(true, crate::picture::MAX_SIDE, height);
    ((BODIES as u64) << 10) + PICTURES_AT_ONCE as u64 * each
};

/// The first 256 KiB of a body and of its text (some 60,000 words), and as many of its tokens, are
/// not counted. So a chat of that size is never refused because of other requests' bodies. What is
/// not counted is bounded otherwise, as where the model takes no pictures: at most one such body is
/// read on each connection, and one is encoded on each blocking thread.
const FREE: usize = 256 << 10;

/// What is counted of `n` bytes or tokens.
const fn beyond(n: usize) -> usize {
    n.saturating_sub(FREE)
}

// The most that a request holds at each step, in bytes. `counted_tests.rs` measures each with the
// allocator.

/// Reading and parsing a body, for each byte of its buffer: the body, a string of it, and the
/// parsed strings, each in a buffer that may have just doubled. A completion's token ids take more:
/// four bytes for the two bytes `1,` of a body, and while their buffer grows the old one is there
/// too.
const fn parsing(kind: Kind) -> usize {
    match kind {
        Kind::Completion => 7,
        Kind::Chat => 4,
    }
}

/// Admitting a text, for each of its bytes: rendering it and encoding it. A tokenizer may make a
/// token of each byte.
const ENCODING: usize = 600;

/// Each message of a chat counts as this many bytes of text beside its own: what the template
/// writes around it.
const MESSAGE: usize = 64;

/// Admitting a prompt of token ids, for each id: as it was parsed, as the reply keeps it, and as
/// the engine takes it.
const ADMITTING: usize = 16;

/// An admitted request, for each token of its prompt: what the reply keeps (`REPLY`), and what the
/// engine takes (`REQUEST`).
const REPLY: usize = 8;
const REQUEST: usize = 4;

/// **The room for bodies and pictures on a server whose model takes pictures.** There a request
/// takes none of the places of [`ServeLimits::max_requests`] before its body and its pictures are
/// read, so neither a slow body nor a picture that waits keeps a place from a chat of text. The
/// memory it holds until then is counted here, before it is taken. This is done for every body, so
/// nobody has to know from its first bytes whether it has a picture.
///
/// In two cases a text is worse off than where the model takes no pictures, since there bodies are
/// read and encoded without a bound on their sum. A text longer than [`FREE`] is refused (503)
/// while others fill the room, and one that would need more than the whole room, some 3.8 MB of
/// text, is refused at once (413). Both refusals say why.
#[derive(Clone)]
pub(crate) struct PictureRoom {
    /// The requests that may be in the server at all, from their heads until their replies are
    /// over: as many as there are connections that requests may take, so that they never take all.
    inside: Arc<Semaphore>,
    /// The places of the chats whose pictures are being read.
    reading: Arc<Semaphore>,
    /// How many such places there are.
    at_once: usize,
    /// The memory that is not taken, in KiB.
    memory: Arc<Semaphore>,
    /// The memory in all, in KiB.
    all: usize,
}

/// One of [`PictureRoom::inside`], where the model takes pictures. A request's work on a blocking
/// thread holds it too, so the number of requests that wait for such a thread stays bounded even
/// when their clients leave.
type Inside = Option<Arc<OwnedSemaphorePermit>>;

/// What a request holds of a room's memory, given back when this is dropped. So it is kept together
/// with the memory that it counts and dropped after it, also on the thread that reads the pictures.
#[derive(Default)]
struct Share(Option<OwnedSemaphorePermit>);

impl Share {
    /// Gives back all but `bytes`.
    fn shrink(&mut self, bytes: usize) {
        if let Some(held) = &mut self.0 {
            drop(held.split(held.num_permits().saturating_sub(bytes.div_ceil(1024))));
        }
    }

    /// Splits off `bytes` of it, or all if it holds less.
    fn part(&mut self, bytes: usize) -> Share {
        Share(
            self.0
                .as_mut()
                .and_then(|held| held.split(held.num_permits().min(bytes.div_ceil(1024)))),
        )
    }
}

impl PictureRoom {
    /// Room for reading the pictures of `at_once` chats, and for `kib` KiB of bodies and read
    /// pictures, in a server with the limits `cfg`.
    pub(crate) fn new(cfg: &ServeLimits, at_once: usize, kib: usize) -> Self {
        let inside = semaphore(cfg.max_connections.saturating_sub(cfg.kept()));
        PictureRoom {
            inside,
            reading: semaphore(at_once),
            at_once,
            memory: semaphore(kib),
            all: kib,
        }
    }

    /// Makes `share` at least `bytes`, or returns the refusal when there is no room.
    fn grow(&self, share: &mut Share, bytes: usize) -> Result<(), Whole> {
        const FULL: &str = "the server holds too many long bodies and pictures; try again";
        if bytes.div_ceil(1024) > self.all {
            // Only text can need this much, counting [`MESSAGE`] for each message: whatever else
            // fits in [`MAX_BODY_CAP`] needs less.
            let most = FREE + self.all * 1024 / ENCODING;
            let long = format!(
                "the request's text is too long: this server reads at most about {most} bytes of text a request"
            );
            return Err(errors::error(Status::PayloadTooLarge, &long, None));
        }
        let held = share
            .0
            .as_ref()
            .map_or(0, OwnedSemaphorePermit::num_permits);
        let more = u32::try_from(bytes.div_ceil(1024).saturating_sub(held)).unwrap_or(u32::MAX);
        if more == 0 {
            return Ok(());
        }
        let more = self.memory.clone().try_acquire_many_owned(more);
        let more = more.map_err(|_| errors::error(Status::Busy, FULL, None))?;
        match &mut share.0 {
            Some(held) => held.merge(more),
            None => share.0 = Some(more),
        }
        Ok(())
    }

    /// Reads the pictures in `segs` into the chat `admitted`, once one of the places for reading is
    /// free. The refusal comes when that takes longer than `patience`, when the server closes
    /// (`closing`), when there is no room, or when a picture cannot be read. The share that is
    /// returned covers the read pictures and the prompt.
    async fn read(
        &self,
        segs: Segs,
        admitted: AdmittedRequest,
        mut share: Share,
        inside: Inside,
        patience: Duration,
        closing: &mut watch::Receiver<bool>,
    ) -> Result<(AdmittedRequest, Share), Whole> {
        const LONG: &str = "too many pictures wait to be read; try again";
        let read = admitted.unread.map_or(0, |p| p.bytes())
            + (REPLY + REQUEST) * beyond(admitted.prompt.len());
        // The parsed text is in a buffer that may have just doubled.
        let held = read + 2 * segs.bytes.total();
        share.shrink(held);
        self.grow(&mut share, held)?;
        let turn = tokio::select! {
            biased;
            _ = closing.wait_for(|c| *c) => return Err(errors::error(Status::Unavailable, SHUTTING_DOWN, None)),
            turn = self.reading.clone().acquire_owned() => turn,
            () = tokio::time::sleep(patience) => return Err(errors::error(Status::Busy, LONG, None)),
        };
        // The chats whose pictures are being read share the host's cores.
        let (reading, at_once) = (self.reading.clone(), self.at_once);
        let now = move || at_once.saturating_sub(reading.available_permits());
        // The result is dropped before the share and the turn, also when the client has gone and
        // nobody takes it.
        let done = blocking(inside, move || {
            let done =
                admit::read_pictures(segs, admitted, &now).map_err(|e| refused(e, "messages"));
            (done, share, turn)
        });
        let failed = || {
            errors::error(
                Status::InternalError,
                "reading a picture did not finish",
                None,
            )
        };
        let (done, mut share, _turn) = done.await.ok_or_else(failed)?;
        share.shrink(read);
        Ok((done?, share))
    }
}

/// The headers that tell one client of an address from another: whom the request says it is from,
/// and for whom a proxy says it asks.
const SAYS_WHO: [&str; 6] = [
    "authorization",
    "api-key",
    "x-api-key",
    "forwarded",
    "x-forwarded-for",
    "x-real-ip",
];

/// The client at `address` whose request has the head `head`.
fn whose(served: &ServedModel, address: &str, head: &HeaderMap) -> ChatOwner {
    let says = head
        .iter()
        .filter(|(name, _)| SAYS_WHO.contains(&name.as_str()));
    served.chats().client(
        address,
        says.map(|(name, value)| (name.as_str(), value.as_bytes())),
    )
}

/// A parsed generation request.
enum Parsed {
    Completion(Box<OpenAiRequest>),
    Chat(Box<Chat>),
}

/// Parses and admits a body of route `kind` that `whose` sent: the parsed request and the engine's,
/// or the refusal. The body is dropped once it is parsed, and the parsed prompt once it is
/// admitted, since a reply needs neither. A chat whose pictures are still to be read
/// ([`PictureRoom::read`]) keeps its text until then. With a room in `counted`, the memory that
/// admission takes is counted in `share` before it is taken.
fn prepare(
    kind: Kind,
    served: &ServedModel,
    body: Vec<u8>,
    whose: Option<ChatOwner>,
    counted: Option<&PictureRoom>,
    share: &mut Share,
) -> Result<(Parsed, AdmittedRequest), Whole> {
    let vocab = served.vocab();
    let mut count = |bytes| counted.map_or(Ok(()), |room| room.grow(share, bytes));
    let (parsed, admitted) = match kind {
        Kind::Completion => {
            let mut parsed = match parse_completion(&body, vocab) {
                Ok(Completion::Served(r)) => r,
                Ok(Completion::Unserved(u)) => return Err(errors::unserved(u)),
                Err(_) => return Err(bad("the body is not a valid completion request", None)),
            };
            drop(body);
            count(match &parsed.prompt {
                Prompt::Ids(ids) => ADMITTING * beyond(ids.len()),
                Prompt::Text(text) => ENCODING * beyond(text.len()),
            })?;
            let admitted = admit::completion(served, &parsed).map_err(|e| refused(e, "prompt"))?;
            parsed.prompt = Prompt::Ids(Vec::new());
            (Parsed::Completion(parsed), admitted)
        }
        Kind::Chat => {
            let mut parsed = parse_chat(&body, vocab).map_err(errors::chat_refused)?;
            drop(body);
            let urls: usize = parsed.segs.image_urls().map(<[u8]>::len).sum();
            let text = parsed.segs.bytes.total() - urls + MESSAGE * parsed.segs.msg_roles.len();
            count(2 * urls + ENCODING * beyond(text))?;
            let admitted =
                admit::chat(served, &parsed, whose).map_err(|e| refused(e, "messages"))?;
            if admitted.unread.is_none() {
                parsed.segs = Segs::default();
            }
            (Parsed::Chat(Box::new(parsed)), admitted)
        }
    };
    if admitted.unread.is_none() {
        share.shrink((REPLY + REQUEST) * beyond(admitted.prompt.len()));
    }
    Ok((parsed, admitted))
}

/// A request's place among [`ServeLimits::max_requests`], given back when the last holder drops it:
/// the request's reply, and its work on a blocking thread, which goes on when the client leaves.
type Place = Option<Arc<Held>>;

/// What a request holds while it is served.
struct Held {
    /// The memory that its reply keeps of the prompt, counted where the model takes pictures.
    _reply: Share,
    /// One of [`ServeLimits::max_requests`].
    _served: OwnedSemaphorePermit,
    _inside: Inside,
}

/// Runs `f` on a blocking thread, which holds `held` until `f` is done, even if the client leaves,
/// and also while `f` still waits for a thread. `None` if `f` panicked. If nobody waits for the
/// result any more, it is dropped before `held`.
async fn blocking<T: Send + 'static>(
    held: impl Send + 'static,
    f: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let done = tokio::task::spawn_blocking(move || (f(), held)).await;
    done.ok().map(|(r, _)| r)
}

/// A completion or chat request: read, parse, admit, submit, then reply. It comes with its `place`,
/// or, where the model takes pictures, only with one of [`PictureRoom::inside`]: then the memory it
/// holds is counted there, and it asks for its place once everything is read.
async fn generate<E>(
    shared: &Shared<E>,
    mut place: Place,
    inside: Inside,
    req: hyper::Request<Incoming>,
    mut right: ReplyRight,
    kind: Kind,
    whose: Option<ChatOwner>,
) -> Replied<E::Stream>
where
    E: EngineClient + 'static,
    E::Stream: WakeOn<Waker> + 'static,
{
    let served = &shared.served;
    let mut closing = shared.closing.subscribe();
    // Declared before the memory that it counts, so that it is dropped after it.
    let mut share = Share::default();
    let counted = inside.is_some().then_some(&shared.pictures);
    let read = tokio::select! {
        biased;
        read = read_body(req, shared.cfg, counted.map(|room| (room, parsing(kind))), &mut share) => read,
        // Closing does not wait for the rest of a body: the engine takes no more requests.
        _ = closing.wait_for(|c| *c) => Err(errors::error(Status::Unavailable, SHUTTING_DOWN, None)),
    };
    let body = match read {
        Ok(b) => b,
        // The rest of the body is not read, so nothing can follow it on this connection.
        Err(w) => return right.last().whole(w),
    };
    let prepared = if body.len() > INLINE_BODY {
        let (served, counted, mut held) =
            (served.clone(), counted.cloned(), std::mem::take(&mut share));
        // The share goes along: if the client leaves, the thread still holds the body.
        let work = move || {
            (
                prepare(kind, &served, body, whose, counted.as_ref(), &mut held),
                held,
            )
        };
        match blocking((place.clone(), inside.clone()), work).await {
            Some((p, held)) => {
                share = held;
                p
            }
            None => Err(errors::error(
                Status::InternalError,
                "admission did not finish",
                None,
            )),
        }
    } else {
        prepare(kind, served, body, whose, counted, &mut share)
    };
    let (mut parsed, mut admitted) = match prepared {
        Ok(p) => p,
        Err(w) => return right.whole(w),
    };
    if let (Parsed::Chat(chat), Some(_)) = (&mut parsed, admitted.unread) {
        // The reply needs nothing of the chat's text.
        let segs = std::mem::take(&mut chat.segs);
        let (held, patience) = (std::mem::take(&mut share), shared.cfg.place_timeout);
        let read =
            shared
                .pictures
                .read(segs, admitted, held, inside.clone(), patience, &mut closing);
        (admitted, share) = match read.await {
            Ok(r) => r,
            Err(w) => return right.whole(w),
        };
    }
    if inside.is_some() {
        let reply = share.part(REPLY * beyond(admitted.prompt.len()));
        place = match take_place(shared, inside, reply).await {
            Ok(p) => p,
            Err(w) => return right.whole(w),
        };
        right = right.holding(place.clone());
    }
    let (n, created) = (shared.serial.fetch_add(1, Ordering::Relaxed), now());
    let (stop, max_new) = (admitted.stop.clone(), admitted.max_new);
    let lead = served
        .tokenizer()
        .map_or(Lead::Kept, |t| t.lead_after(&admitted.prompt));
    let prompt_key = match parsed {
        Parsed::Completion(_) => "prompt",
        Parsed::Chat(_) => "messages",
    };
    // `submit` waits for the engine's answer, which may take as long as a device step. On a
    // blocking thread it holds up none of the runtime's few threads, so the server goes on with
    // other requests, and those that arrive meanwhile reach the engine without waiting for this
    // one.
    let (engine, request) = (shared.engine.clone(), admitted.request);
    let own_text = match &parsed {
        Parsed::Completion(p) => p.own_text,
        Parsed::Chat(c) => c.own_text,
    };
    let submits = move || {
        let answer = match own_text {
            true => engine.submit_own_text(request),
            false => engine.submit(request),
        };
        (answer, share).0
    };
    let submitted = match blocking(place, submits).await {
        Some(r) => r,
        None => {
            return right.whole(errors::error(
                Status::InternalError,
                "submission did not finish",
                None,
            ))
        }
    };
    let stream = match submitted {
        Ok(s) => s,
        Err(e) => return right.whole(submit_refused(e, prompt_key)),
    };
    match parsed {
        Parsed::Completion(p) => {
            let asked = Asked {
                stop,
                max_new,
                ignore_eos: p.ignore_eos,
                include_stop: p.include_stop_str,
            };
            let mode = ReplyMode::of(p.stream, p.include_usage);
            let rreq = ReplyReq {
                rid: p.rid.as_deref(),
                model: p.model.as_deref(),
                stream: p.stream,
                include_usage: p.include_usage,
                return_token_ids: p.return_token_ids,
                stop: &p.stop,
            };
            let writer =
                Writer::Completion(Reply::new(rreq, served.name(), admitted.prompt, n, created));
            let reply =
                ReplyStream::new(served.clone(), writer, mode.streams(), &p.stop, asked, lead);
            right.respond(Answer::of(mode, reply, stream, Vec::new()).await)
        }
        Parsed::Chat(c) => {
            let asked = Asked {
                stop,
                max_new,
                ignore_eos: c.ignore_eos,
                include_stop: c.include_stop_str,
            };
            let mode = ReplyMode::of(c.stream, c.include_usage);
            let creq = ChatReq {
                model: c.model.as_deref(),
                stream: c.stream,
                include_usage: c.include_usage,
                return_token_ids: c.return_token_ids,
                stop: &c.stop,
            };
            let mut first = Vec::new();
            let writer = Writer::Chat(ChatReply::new(
                creq,
                served.name(),
                admitted.prompt,
                n,
                created,
                &mut first,
            ));
            let reply =
                ReplyStream::new(served.clone(), writer, mode.streams(), &c.stop, asked, lead);
            right.respond(Answer::of(mode, reply, stream, first).await)
        }
    }
}

/// Reads a request's body. It is refused with 413 past the cap, and with 400 when it cannot be read
/// or does not arrive in time. With a room in `counted`, the buffer is counted in `share` before it
/// grows, times the factor beside the room, for all that parsing will hold; when there is no room,
/// the body is refused with 503.
async fn read_body(
    req: hyper::Request<Incoming>,
    cfg: ServeLimits,
    counted: Option<(&PictureRoom, usize)>,
    share: &mut Share,
) -> Result<Vec<u8>, Whole> {
    let cap = cfg.max_body.min(MAX_BODY_CAP);
    let too_large = || {
        errors::error(
            Status::PayloadTooLarge,
            "the request body is too large",
            None,
        )
    };
    let declared = req
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    if declared.is_some_and(|n| n > u64::try_from(cap).unwrap_or(u64::MAX)) {
        return Err(too_large());
    }
    let mut body = req.into_body();
    let read = async {
        let mut buf: Vec<u8> = Vec::new();
        while let Some(frame) = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await {
            let frame = frame.map_err(|_| bad("the request body could not be read", None))?;
            if let Ok(data) = frame.into_data() {
                if buf.len().saturating_add(data.len()) > cap {
                    return Err(too_large());
                }
                let long = buf.len() + data.len();
                if let Some((room, times)) = counted.filter(|_| long > buf.capacity()) {
                    let grown = long.max(2 * buf.capacity()).min(cap);
                    room.grow(share, times * beyond(grown))?;
                    buf.reserve_exact(grown - buf.len());
                }
                buf.extend_from_slice(&data);
            }
        }
        Ok(buf)
    };
    match tokio::time::timeout(cfg.body_timeout, read).await {
        Ok(r) => r,
        Err(_) => Err(bad("the request body took too long to arrive", None)),
    }
}

fn bad(message: &str, param: Option<&str>) -> Whole {
    errors::error(Status::BadRequest, message, param)
}

/// The answer to an admission refusal; `prompt_key` names the request's prompt (`prompt` or
/// `messages`).
fn refused(e: RefusedRequest, prompt_key: &str) -> Whole {
    match e {
        RefusedRequest::Model => errors::error(Status::NotFound, "the model does not exist", Some("model")),
        RefusedRequest::Key(k) => bad(&format!("`{k}` is not a key this server reads or serves"), Some(&k)),
        RefusedRequest::NoTokenizer => {
            bad("this model has no tokenizer: send the prompt as token ids", Some(prompt_key))
        }
        RefusedRequest::NoTemplate => bad("this model has no chat template", Some(prompt_key)),
        RefusedRequest::Image => errors::no_image_input(),
        RefusedRequest::Pictures { asked, most } => {
            bad(&format!("the chat has {asked} pictures and this server takes {most} a request"), Some(prompt_key))
        }
        RefusedRequest::Picture(i, why) => bad(&format!("picture {} of the chat: {why}", i + 1), Some(prompt_key)),
        RefusedRequest::Text(m) => bad(&m, Some(prompt_key)),
        RefusedRequest::TooLarge { asked, limit } => bad(
            &format!("the prompt and max_tokens need {asked} positions and this server serves {limit} a request: shorten the prompt or max_tokens"),
            Some("max_tokens"),
        ),
    }
}

/// The message for a request whose auxiliary inputs do not fit.
fn aux_input_refused(why: AuxiliaryInputRefusalWire, at: u64) -> String {
    match why {
        AuxiliaryInputRefusalWire::NoPrompt | AuxiliaryInputRefusalWire::NoWords => {
            "the request has no prompt of tokens".into()
        }
        AuxiliaryInputRefusalWire::UnknownName => {
            format!("the model takes no input of the kind of input {at}")
        }
        AuxiliaryInputRefusalWire::OtherForm => {
            format!("input {at} has another format or other dimensions than the model takes")
        }
        AuxiliaryInputRefusalWire::BrokenRun => {
            format!("the places of an input are broken off at position {at} of the prompt")
        }
        AuxiliaryInputRefusalWire::OtherCount => {
            "the prompt has more or fewer places for inputs than the request supplies".into()
        }
        AuxiliaryInputRefusalWire::NoNumber => {
            format!("this server can take no new input like input {at} until it is started again")
        }
    }
}

/// The answer to an engine refusal; `prompt_key` names the request's prompt (`prompt` or
/// `messages`).
fn submit_refused(e: SubmitErrorWire, prompt_key: &str) -> Whole {
    match e {
        SubmitErrorWire::Invalid => bad("the deployment's decode rule does not serve this request", None),
        SubmitErrorWire::TooLarge { asked, limit } => bad(
            &format!("the request may take {asked} steps and the deployment has {limit} places: shorten the prompt or max_tokens"),
            Some("max_tokens"),
        ),
        SubmitErrorWire::OutOfRange { position } => bad(
            &format!("the prompt's token at position {position} (counted from 0) does not fit the model's input format"),
            Some(prompt_key),
        ),
        SubmitErrorWire::AuxiliaryInputRefused { why: why @ AuxiliaryInputRefusalWire::NoNumber, at } => {
            errors::error(Status::Unavailable, &aux_input_refused(why, at), Some(prompt_key))
        }
        SubmitErrorWire::AuxiliaryInputRefused { why, at } => bad(&aux_input_refused(why, at), Some(prompt_key)),
        SubmitErrorWire::Busy => errors::error(Status::Busy, "the server is busy; try again", None),
        SubmitErrorWire::Faulted => errors::error(Status::Unavailable, "the engine faulted", None),
    }
}

/// Seconds since the Unix epoch (`created` in a reply and in the model list).
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod counted_tests;
#[cfg(test)]
mod many_clients_tests;
#[cfg(test)]
mod tests;
