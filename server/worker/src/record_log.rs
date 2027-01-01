//! **A record log**, for comparing runs with one another: which inputs came, and which requests
//! each record (a submitted batch step) ran. It is written only when a server asks for it, and it
//! changes no record.
//!
//! - `REQ <request> <the first 16 hex digits of its input's SHA-256> <input tokens>`: once for each
//!   admitted request.
//! - `REC <record> <plan> <request>:<from>:<steps> ...`: once for each record, when it was sent,
//!   with its requests in the order of the batch. `<from>` is the place of the first input token
//!   that the request takes in, or `w` if it goes on from a token that the model made, whether the
//!   host had read that token yet or not. A record that computes an auxiliary input, such as a
//!   picture, lists no request.
//!
//! - `WIN <record> <request>:<page>,<page>,... ...`: behind the `REC` line of a record with
//!   requests, if the model has a store with a sliding window. For each request, in the same order,
//!   it has the numbers of the pages that the request had in that store when the record was built,
//!   the oldest first. They are all the pages there that the record reads or writes for it. A model
//!   with several such stores has a line for each, with `store<number>` behind `<record>`.
//!
//! - `BACK <record>`: the host's wait for that record has ended, so it reads and writes no page any
//!   more. The line stands before the `REC` line of each record that was sent after that. So the
//!   order of the lines alone says which records were under way when another one was sent.
//!
//! - `DROP <record> <request>`: the request's part of that record ran for nothing, since the
//!   request was over before its output came. That is the price of sending the next record before
//!   the last one's tokens are checked: a request that ends early, as at a stop token, leaves such
//!   a part in each record that has gone out since.
//!
//! - `ASIDE <record> <request>`: the request was preempted for want of pages, and that record was
//!   the last one with a part of it. It comes back in a later record, with the tokens generated so
//!   far as part of its input, and takes in again what the prefix cache does not have.
//!
//! - `LOST <lines>`: this many lines are missing here. The output took them too slowly, or nobody
//!   read it, and no request waits for it.
//!
//! Requests are numbered as they are admitted, an order that no client chooses. So two records of
//! two runs are the same only if the same inputs stand in the same places. Compare runs by the
//! digests, never by the numbers.
use crate::labels::ByLabel;
use crate::log_lines::LogLines;
use coral_server_scheduling_policy::Portion;
use coral_runtime_requests::{InvocationIdWire, RequestWire, StoreIdWire};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// The most bytes of lines that wait to be written: some minutes' worth.
const HELD: usize = 16 << 20;

/// A record log. Clones write to the same place.
#[derive(Clone)]
pub struct RecordLog {
    /// A client holds this lock only for a moment, never while it puts a request in the queue.
    log: Arc<Mutex<Log>>,
    /// The lines that wait to be written. `None`: a log of [`RecordLog::new`], which passes them on
    /// directly.
    lines: Option<Arc<LogLines>>,
}

struct Log {
    /// Computes the SHA-256 of some bytes.
    digest: fn(&[u8]) -> [u8; 32],
    line: Box<dyn FnMut(&str) + Send>,
    /// The digest of each request that has no line yet.
    who: ByLabel<String>,
}

impl RecordLog {
    /// A log that writes each line to `to`, on a thread of its own, so the session's thread waits
    /// for no output. `digest` is SHA-256. A line that `to` refuses is lost.
    pub fn to(digest: fn(&[u8]) -> [u8; 32], to: impl std::io::Write + Send + 'static) -> Self {
        let lines = Arc::new(LogLines::start(HELD, |n| format!("LOST {n}"), to));
        let of_log = Arc::clone(&lines);
        RecordLog {
            lines: Some(lines),
            ..Self::new(digest, Box::new(move |line| of_log.say(line)))
        }
    }

    /// Writes that the server runs on a driver of this `version`, which it was not tested on:
    /// `UNTESTED-DRIVER <version> outside the tested guarantee`. It is called before the engine
    /// starts, so it is the log's first line.
    pub fn untested_driver(&self, version: &str) {
        let said = format!("UNTESTED-DRIVER {version} outside the tested guarantee");
        (self.lock().line)(&said);
    }

    /// How many digests it holds.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.lock().who.held()
    }

    /// Waits until its lines are written, for at most `most`.
    pub(crate) fn flush(&self, most: Duration) {
        if let Some(lines) = &self.lines {
            // If they were not written, nobody reads them, so nobody can be told.
            let _written = lines.flush(most);
        }
    }

    /// A log that gives each line to `line`. `digest` is SHA-256.
    pub(crate) fn new(digest: fn(&[u8]) -> [u8; 32], line: Box<dyn FnMut(&str) + Send>) -> Self {
        let log = Arc::new(Mutex::new(Log {
            digest,
            line,
            who: ByLabel::default(),
        }));
        RecordLog { log, lines: None }
    }

    fn lock(&self) -> MutexGuard<'_, Log> {
        self.log.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes the digest of `r`, which its client is about to ask, under its label.
    pub(crate) fn asks(&self, r: &RequestWire) {
        let digest = self.lock().digest;
        let bytes: Vec<u8> = r
            .inputs
            .iter()
            .flat_map(|t| &t.data.bytes)
            .copied()
            .collect();
        let mut hex = String::new();
        for b in &digest(&bytes)[..8] {
            // Writing to a `String` cannot fail.
            let _ok = write!(hex, "{b:02x}");
        }
        self.lock().who.asks(r.label, hex);
    }

    /// The request of `label` was refused, or its client is gone.
    pub(crate) fn refused(&self, label: u64) {
        self.lock().who.refused(label);
    }

    /// The session let in the request of `label` as `number`.
    pub(crate) fn admitted(&self, label: u64, number: u64) {
        self.lock().who.admitted(label, number);
    }

    /// Writes the line of request `number`, which has `tokens` input tokens.
    pub(crate) fn let_in(&self, number: u64, tokens: u32) {
        let mut log = self.lock();
        if let Some(digest) = log.who.take(number) {
            (log.line)(&format!("REQ {number} {digest} {tokens}"));
        }
    }

    /// Writes that invocation `invocation` of plan `plan` was sent.
    pub(crate) fn sent(&self, invocation: InvocationIdWire, plan: u32, parts: &[Portion]) {
        let mut text = format!("REC {} {plan}", invocation.0);
        for x in parts {
            let from = x.input.map_or("w".to_string(), |first| first.to_string());
            let _ok = write!(text, " {}:{from}:{}", x.id, x.steps);
        }
        (self.lock().line)(&text);
    }

    /// Writes which pages the `requests` of invocation `invocation` have in a store with a sliding
    /// window. `store`: its name, if the model has several.
    pub(crate) fn window_pages<'a>(
        &self,
        invocation: InvocationIdWire,
        store: Option<StoreIdWire>,
        requests: impl Iterator<Item = (u64, &'a [u32])>,
    ) {
        let mut text = format!("WIN {}", invocation.0);
        if let Some(store) = store {
            let _ok = write!(text, " store{}", store.0);
        }
        for (request, pages) in requests {
            let _ok = write!(text, " {request}:");
            for (i, page) in pages.iter().enumerate() {
                let _ok = write!(text, "{}{page}", if i > 0 { "," } else { "" });
            }
        }
        (self.lock().line)(&text);
    }

    /// Writes that the wait for invocation `invocation` has ended.
    pub(crate) fn back(&self, invocation: InvocationIdWire) {
        (self.lock().line)(&format!("BACK {}", invocation.0));
    }
}

/// What a line says of a record. 0: of none.
fn number(invocation: Option<InvocationIdWire>) -> u64 {
    invocation.map_or(0, |r| r.0)
}

impl RecordLog {
    /// Writes that the part of `request` in invocation `invocation` ran for nothing.
    pub(crate) fn dropped(&self, invocation: Option<InvocationIdWire>, request: u64) {
        (self.lock().line)(&format!("DROP {} {request}", number(invocation)));
    }

    /// Writes that `request` was preempted. `invocation` was the last one with a part of it.
    pub(crate) fn preempt(&self, invocation: Option<InvocationIdWire>, request: u64) {
        (self.lock().line)(&format!("ASIDE {} {request}", number(invocation)));
    }
}

#[cfg(test)]
#[path = "record_log_tests.rs"]
mod tests;
