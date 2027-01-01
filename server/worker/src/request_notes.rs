//! **What the scheduler has to know of a request that the session does not say**
//! ([`RequestNotes`]): which requests have some property that a client's thread read off them. Two
//! are noted so, each in notes of its own:
//! - the request asked for draft tokens from its own text alone, in a server that searches the
//!   answers of all ([`crate::text_drafts`]). It gets none of another's answer, and its own answer
//!   goes to nobody: one without the other would hide nothing;
//! - its tokens are the likeliest ones, and nothing is drawn for it ([`crate::GreedyTwins`]).
//!
//! A client's thread says so under the request's label before it asks. **The engine's thread never
//! waits here for a client**: clients only send, and that thread alone reads.
use crate::shared::Shared;
use std::collections::HashSet;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

/// What a client says of the request with this label.
enum Note {
    /// It has the property.
    Asks(u64),
    /// It was refused, or its client is gone.
    Refused(u64),
}

/// The notes as the engine's thread has read them.
struct Read {
    notes: Receiver<Note>,
    /// The labels of requests that the session has not let in.
    asked: HashSet<u64>,
    /// The numbers of those that it has, until the scheduler takes them.
    admitted: HashSet<u64>,
}

impl Read {
    fn takes_in(&mut self) {
        while let Ok(note) = self.notes.try_recv() {
            match note {
                Note::Asks(label) => _ = self.asked.insert(label),
                Note::Refused(label) => _ = self.asked.remove(&label),
            }
        }
    }
}

/// The requests of a server that have one property. Clones share one state: the
/// [`ServedEngine`](crate::ServedEngine::start_reporting) puts them in and the
/// [`BatchScheduler`](crate::BatchScheduler) takes them out.
#[derive(Clone)]
pub struct RequestNotes {
    says: Sender<Note>,
    /// Only the engine's thread locks it.
    read: Arc<Shared<Read>>,
}

impl Default for RequestNotes {
    fn default() -> Self {
        let (says, notes) = channel();
        RequestNotes {
            says,
            read: Arc::new(Shared::new(Read {
                notes,
                asked: HashSet::new(),
                admitted: HashSet::new(),
            })),
        }
    }
}

impl RequestNotes {
    /// A client is about to ask with `label`. Must be called before the request is in the session's
    /// queue, so that the note is there when the session lets it in.
    pub(crate) fn asks(&self, label: u64) {
        // `self` holds the other end.
        _ = self.says.send(Note::Asks(label));
    }

    /// The request of `label` was refused, or its client is gone.
    pub(crate) fn refused(&self, label: u64) {
        _ = self.says.send(Note::Refused(label));
    }

    /// **The engine's thread**: the session let in the request of `label` as `number`.
    pub(crate) fn admitted(&self, label: u64, number: u64) {
        let mut read = self.read.wait_for();
        read.takes_in();
        if read.asked.remove(&label) {
            read.admitted.insert(number);
        }
    }

    /// **The engine's thread**: whether request `number` has it. The scheduler asks once.
    pub(crate) fn take(&self, number: u64) -> bool {
        self.read.wait_for().admitted.remove(&number)
    }

    /// How many entries are held, over all requests.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        let mut read = self.read.wait_for();
        read.takes_in();
        read.asked.len() + read.admitted.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A request that asked is told once, by its number, in whatever order clients ask and the
    /// session answers.** One that did not ask is not taken for it, and nothing stays held.
    #[test]
    fn a_request_that_asked_is_told_once_by_its_number() {
        let own = RequestNotes::default();
        let client = own.clone();
        client.asks(5);
        client.asks(7);
        client.asks(9);
        own.admitted(7, 70);
        own.admitted(6, 60);
        own.admitted(5, 50);
        client.refused(9);
        assert_eq!([50, 60, 70].map(|n| own.take(n)), [true, false, true]);
        assert!(!own.take(70), "told twice");
        assert_eq!(own.held(), 0);
    }

    /// **A client that leaves behind the session's yes changes nothing**: its request runs on until
    /// the scheduler ends it, and as it asked.
    #[test]
    fn a_client_that_left_leaves_its_request_as_it_asked() {
        let own = RequestNotes::default();
        own.asks(1);
        own.admitted(1, 10);
        own.refused(1);
        assert!(own.take(10));
        assert_eq!(own.held(), 0);
    }
}
