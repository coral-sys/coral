//! What the clients' threads share with the engine's thread, which runs the batch steps. The system
//! may suspend a client's thread while it holds a lock. If the engine's thread waited for that
//! lock, the step and every other client would wait too. So each side has its own call, and only
//! the clients' call waits.
use std::ops::{Deref, DerefMut};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::Duration;

/// How many times the engine's thread tries for the lock. A client holds it for a few instructions;
/// one that holds it longer was suspended.
const TRIES: u32 = 100;

/// How many times it tries at the server's end, a millisecond apart: about two seconds, as long as
/// an engine's close tries to tell its clients that their streams ended.
#[cfg(not(test))]
const LAST_TRIES: u32 = 2_000;
#[cfg(test)]
const LAST_TRIES: u32 = 50;

/// A value that clients' threads change too.
#[derive(Debug, Default)]
pub(crate) struct Shared<T>(Mutex<T>);

impl<T> Shared<T> {
    /// Holds `value`.
    pub(crate) fn new(value: T) -> Self {
        Shared(Mutex::new(value))
    }

    /// **For the engine's thread**: the value, if it can be locked at once. `None`: a client has
    /// it. Then go on, and come back for it before the thread sleeps.
    pub(crate) fn soon(&self) -> Option<MutexGuard<'_, T>> {
        for _ in 0..TRIES {
            match self.0.try_lock() {
                Ok(x) => return Some(x),
                Err(TryLockError::Poisoned(x)) => return Some(x.into_inner()),
                Err(TryLockError::WouldBlock) => std::hint::spin_loop(),
            }
        }
        None
    }

    /// **For the engine's thread at the server's end**: the value, or `None` after about two
    /// seconds, so that a client's suspended thread holds up the end no longer than that.
    pub(crate) fn at_the_end(&self) -> Option<MutexGuard<'_, T>> {
        for _ in 0..LAST_TRIES {
            if let Some(x) = self.soon() {
                return Some(x);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        None
    }

    /// **For all other threads**, and for the engine's thread where no client takes this lock:
    /// waits for the value.
    pub(crate) fn wait_for(&self) -> MutexGuard<'_, T> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// How the readers of a [`Published`] take in the messages of the engine's thread.
pub(crate) trait Notify {
    type Message;

    /// Takes in the next message, in the order in which they were sent.
    fn notify(&mut self, message: Self::Message);
}

/// **What the engine's thread says and others read.** That thread only sends, so it waits for
/// nobody. The readers have a lock of their own, and each takes in all messages sent so far before
/// it looks or changes anything, so it misses nothing said before.
#[derive(Debug)]
pub(crate) struct Published<H: Notify> {
    /// The channel has no bound, so a send never waits.
    sender: Sender<H::Message>,
    inbox: Mutex<Inbox<H>>,
}

/// What the messages taken in so far say.
#[derive(Debug)]
pub(crate) struct Inbox<H: Notify> {
    /// The messages that are sent and not taken in yet.
    receiver: Receiver<H::Message>,
    known: H,
}

impl<H: Notify> Deref for Inbox<H> {
    type Target = H;

    fn deref(&self) -> &H {
        &self.known
    }
}

impl<H: Notify> DerefMut for Inbox<H> {
    fn deref_mut(&mut self) -> &mut H {
        &mut self.known
    }
}

impl<H: Notify + Default> Default for Published<H> {
    fn default() -> Self {
        let (sender, receiver) = channel();
        Published {
            sender,
            inbox: Mutex::new(Inbox {
                receiver,
                known: H::default(),
            }),
        }
    }
}

impl<H: Notify> Published<H> {
    /// **For the engine's thread**: sends `message`. It never waits.
    pub(crate) fn say(&self, message: H::Message) {
        // The receiver is in this same value, so the send cannot fail.
        let _there = self.sender.send(message);
    }

    /// **For all other threads**: what is known, with all messages that were sent before this call.
    pub(crate) fn read(&self) -> MutexGuard<'_, Inbox<H>> {
        let mut inbox = self.inbox.lock().unwrap_or_else(PoisonError::into_inner);
        while let Ok(message) = inbox.receiver.try_recv() {
            inbox.known.notify(message);
        }
        inbox
    }
}
