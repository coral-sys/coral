//! **Everything that can fail before the server takes a connection**, apart from serving, so that a
//! server's binary can refuse to start and say why: the process's limit on open files, the runtime,
//! the address, and taking over the signals.

use super::{ServeLimits, TooFewFiles};
use coral_frontend_traits::{Listen, StopSignal};
use std::io;
use tokio::net::{TcpListener, TcpSocket};
use tokio::runtime::{Builder, Runtime};
use tokio::signal::unix::{signal, Signal, SignalKind};

/// **A socket that listens, with the runtime and the limits to serve it.** From here on a client
/// can connect. The system holds the requests of up to [`QUEUE`] clients until [`super::serve`]
/// runs; none of the server's limits bounds that wait. A further client's system tries its connect
/// again by itself. SIGTERM and SIGINT no longer end the process: the server closes on them, at
/// once if one came before it serves. Dropping this closes the socket and resets the waiting
/// connections. Drop it outside async code, since it owns a runtime.
pub struct Listening {
    pub(super) rt: Runtime,
    pub(super) listener: TcpListener,
    pub(super) limits: ServeLimits,
    pub(super) stops: Stops,
}

/// The signals on which the server closes, taken over from the system. One that arrives is kept
/// until [`Stops::first`] asks for it.
pub(super) struct Stops {
    term: Signal,
    int: Signal,
}

impl Stops {
    /// Takes the signals over. Must be called inside a runtime.
    fn take_over() -> io::Result<Self> {
        Ok(Stops {
            term: signal(SignalKind::terminate())?,
            int: signal(SignalKind::interrupt())?,
        })
    }

    /// Waits for the first signal and says which it was.
    pub(super) async fn first(mut self) -> StopSignal {
        tokio::select! {
            _ = self.term.recv() => StopSignal::Terminate,
            _ = self.int.recv() => StopSignal::Interrupt,
        }
    }
}

impl Listening {
    /// The limits it serves with: those asked for, lowered to fit the process's limit on open
    /// files.
    pub fn limits(&self) -> &ServeLimits {
        &self.limits
    }

    /// The most requests that may wait to be served: as many as asked for, or fewer when the
    /// connections leave no more.
    pub fn most_waiting(&self) -> usize {
        self.limits.waiting()
    }

    /// The port it listens on: the one the system chose where port 0 was asked for.
    pub fn port(&self) -> io::Result<u16> {
        self.listener.local_addr().map(|at| at.port())
    }
}

/// **Why the server does not listen.**
#[derive(Debug)]
pub enum NotListening {
    /// The process may open too few files.
    Files(TooFewFiles),
    /// The runtime did not start.
    Runtime(io::Error),
    /// The signals that end the server could not be taken over.
    Signals(io::Error),
    /// The address cannot be listened on, for example because another process does.
    Address {
        /// The address asked for, `a.b.c.d:port`.
        address: String,
        /// The system's answer.
        why: io::Error,
    },
}

impl std::fmt::Display for NotListening {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotListening::Files(e) => e.fmt(f),
            NotListening::Runtime(e) => write!(f, "the HTTP runtime does not start: {e}"),
            NotListening::Signals(e) => write!(f, "SIGTERM and SIGINT cannot be taken over: {e}"),
            NotListening::Address { address, why } => {
                write!(f, "cannot listen on {address}: {why}")
            }
        }
    }
}

impl std::error::Error for NotListening {}

/// How many clients the system holds before they are accepted, if its own limit
/// (`net.core.somaxconn`) allows as many. It drops the connect of a further client, whose system
/// tries again after a second: with a short queue, a burst of clients would delay `GET /health`
/// that long.
pub const QUEUE: u32 = 4096;

/// A socket that listens at `at` (`a.b.c.d:port`) with a queue of [`QUEUE`]. Like tokio's own
/// `bind`, it can take a port while connections of the server that had it before are still closing.
pub(super) fn bind(at: &str) -> io::Result<TcpListener> {
    let at = at
        .parse()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let socket = TcpSocket::new_v4()?;
    socket.set_reuseaddr(true)?;
    socket.bind(at)?;
    socket.listen(QUEUE)
}

/// Listens at `at` with `limits`, lowered to what the process's limit on open files allows now
/// ([`ServeLimits::fitted`]). Call it once the devices and the engine have opened their files, so
/// that they are counted.
pub fn listen(at: &Listen, limits: ServeLimits) -> Result<Listening, NotListening> {
    let limits = limits.fitted().map_err(NotListening::Files)?;
    let rt = Builder::new_multi_thread()
        .enable_io()
        .enable_time()
        .build()
        .map_err(NotListening::Runtime)?;
    let [a, b, c, d] = at.host;
    let at = format!("{a}.{b}.{c}.{d}:{}", at.port);
    let listener = rt
        .block_on(async { bind(&at) })
        .map_err(|why| NotListening::Address { address: at, why })?;
    // Before the caller learns that it listens. Until here a signal ends the process.
    let stops = rt
        .block_on(async { Stops::take_over() })
        .map_err(NotListening::Signals)?;
    Ok(Listening {
        rt,
        listener,
        limits,
        stops,
    })
}
