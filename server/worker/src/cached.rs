//! **How many tokens of each prompt came from the prefix cache**, passed from the scheduler to the
//! client's stream. It is only reported: no batch and no token depends on
//! it. The scheduler says the number once for each request, when the session accepts the request's
//! first batch. The client reads it when its reply ends. The step loop says whose request it is
//! before the scheduler has it, so the number is there before the request's first token.
//! A server that was not asked to report the numbers has none.
//!
//! **The engine's thread never waits here for a client**: it only sends messages ([`Published`]),
//! and the client threads apply them.
use crate::labels::ByLabel;
use crate::shared::{Notify, Shared, Published};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

/// Submitted draft token counts for unread output chunks, oldest first. The scheduler sends each
/// count before the matching output chunk, and sending never blocks.
#[derive(Debug)]
pub(crate) struct DraftCounts(Receiver<u32>);

impl DraftCounts {
    /// The sending end for the scheduler, and the receiving end for the client.
    pub(crate) fn new() -> (Sender<u32>, DraftCounts) {
        let (says, reads) = channel();
        (says, DraftCounts(reads))
    }

    /// Takes the submitted draft token count of the oldest unread output chunk. 0 if none was sent.
    pub(crate) fn read(&self) -> u32 {
        self.0.try_recv().unwrap_or(0)
    }
}

/// What the scheduler reports about a request with its first batch.
#[derive(Debug)]
pub(crate) struct First {
    /// How many tokens of its prompt came from the prefix cache.
    pub(crate) tokens: u32,
    /// Submitted draft token counts, when speculative decoding is enabled.
    pub(crate) draft_counts: Option<DraftCounts>,
}

/// Where the report about one request lies once it is made. Only client threads lock it.
type Place = Arc<Shared<Option<First>>>;

/// A client's access to the report about its request.
#[derive(Clone)]
pub(crate) struct CachedCountReceiver {
    of: CachedPromptTokens,
    place: Place,
}

impl CachedCountReceiver {
    pub(crate) fn get(&self) -> Option<u32> {
        drop(self.of.0.read());
        self.place.wait_for().as_ref().map(|first| first.tokens)
    }

    /// Whether speculative decoding is enabled for this request.
    pub(crate) fn uses_speculative_decoding(&self) -> bool {
        drop(self.of.0.read());
        self.place
            .wait_for()
            .as_ref()
            .is_some_and(|first| first.draft_counts.is_some())
    }

    /// Transfers the draft count receiver to the request's client.
    pub(crate) fn take_draft_counts(&self) -> Option<DraftCounts> {
        drop(self.of.0.read());
        self.place.wait_for().as_mut()?.draft_counts.take()
    }
}

/// The messages of the engine's thread, applied in the order in which they were sent.
enum ReplyEvent {
    /// The session let in the request of this label, under this number.
    Admitted(u64, u64),
    /// The report about the request with this number. `None`: it never ran.
    First(u64, Option<First>),
}

/// The reports about all requests of a server. Clones share one state: the
/// [`BatchScheduler`](crate::BatchScheduler::with_cached_prompt_tokens) makes the reports and the
/// [`ServedEngine`](crate::ServedEngine::start_reporting) gives them to the clients.
#[derive(Clone, Default)]
pub struct CachedPromptTokens(Arc<Published<Who>>);

/// The places of the requests whose report has not come yet.
#[derive(Default)]
struct Who(ByLabel<Place>);

impl Notify for Who {
    type Message = ReplyEvent;

    fn notify(&mut self, event: ReplyEvent) {
        match event {
            ReplyEvent::Admitted(label, number) => self.0.admitted(label, number),
            ReplyEvent::First(number, first) => {
                if let Some(place) = self.0.take(number) {
                    *place.wait_for() = first;
                }
            }
        }
    }
}

/// The report that is still owed for an admitted request. It is sent exactly once: with
/// [`UnreportedTokens::say`], or, when this is dropped without it, as "never ran".
pub(crate) struct UnreportedTokens {
    of: CachedPromptTokens,
    number: u64,
    first: Option<First>,
}

impl UnreportedTokens {
    /// Sends the report. Called when the session accepted the request's first batch.
    pub(crate) fn say(mut self, first: First) {
        self.first = Some(first);
    }
}

impl Drop for UnreportedTokens {
    fn drop(&mut self) {
        self.of
            .0
            .say(ReplyEvent::First(self.number, self.first.take()));
    }
}

impl CachedPromptTokens {
    /// A client is about to ask with `label`. Returns where its report will be.
    pub(crate) fn asks(&self, label: u64) -> CachedCountReceiver {
        let place = Place::default();
        self.0.read().0.asks(label, Arc::clone(&place));
        CachedCountReceiver {
            of: self.clone(),
            place,
        }
    }

    /// The request of `label` was refused, or its client is gone.
    pub(crate) fn refused(&self, label: u64) {
        self.0.read().0.refused(label);
    }

    /// The session let in the request of `label` as `number`.
    pub(crate) fn admitted(&self, label: u64, number: u64) {
        self.0.say(ReplyEvent::Admitted(label, number));
    }

    /// The report that the scheduler owes for request `number`.
    pub(crate) fn owes(&self, number: u64) -> UnreportedTokens {
        UnreportedTokens {
            of: self.clone(),
            number,
            first: None,
        }
    }

    /// How many entries are held, over all requests.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.0.read().0.held()
    }
}

#[cfg(test)]
#[path = "cached_tests.rs"]
mod tests;
