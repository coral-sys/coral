//! The output of a client, said of its stream's lasting record.
//!
//! The emitter is behind the session's lock and the stream is in its client's hands, so nobody ever
//! holds both. What a stream read is kept as a persistent piece of its queue's book
//! (`Stream::lasting_facts`), which its owner can copy and hand over. The claim compares such a
//! record, taken at any time, with the emitter at any later moment between two of its calls. The
//! record also has the request's entry in the list of the emitter that made the stream. So an
//! emitter needs only its own identity in it to know the stream as its own (`Emitter::lemma_made`),
//! however many requests it admitted or ended meanwhile.
use super::Emitter;
#[cfg(verus_keep_ghost)]
use super::items_ok;
#[cfg(verus_keep_ghost)]
use crate::handoff::lemma_read_prefix;
use crate::stream::{StreamKnown, Stream};
#[cfg(verus_keep_ghost)]
use crate::stream::{
    chunk_views, lemma_all_chunks_at, lemma_chunk_views_prefix, lemma_chunk_views_push,
    is_lasting_invocation_of,
};
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{done_in, done_set, log_of, sent, Deliveries};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StreamItem;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::End;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ChunkV, ReqId, ReqInput};
use vstd::prelude::*;

verus! {

/// **The output of one client** by its stream `s`, when `submitted` is what the clients asked for
/// and `h` is what was delivered: the stream is of the request the client submitted; what the
/// client took is a prefix of that request's chunks of the log, in order, none dropped, repeated or
/// of another request; and once it read its `End` it took all of them, and the `End` is `Done`
/// exactly when the history ends the request so.
// verus-lint: allow(no-new-open-spec): what the end-to-end theorem says of a client
pub open spec fn stream_reads_sent_chunks<S, W: Send + Sync>(
    s: Stream<W>,
    submitted: Map<ReqId, ReqInput>,
    h: Deliveries<S>,
) -> bool {
    let log = log_of(sent(h), s.req());
    &&& submitted.contains_key(s.req()) && s.request() == submitted[s.req()]
    &&& s.chunks_read().len() <= log.len() && s.chunks_read() == log.take(
        s.chunks_read().len() as int,
    )
    &&& s.end_was_read() ==> s.chunks_read() == log && (s.end() == Some(End::Done)) == done_set(
        h,
    ).contains(s.req())
}

/// **What stream `s` read, compared with everything sent for its request**: `items` was sent, which
/// are the chunks `log` and then the `End`, if the request ended (`end`). What `s` read is a prefix
/// of `log`, and once it read an `End`, all of it.
proof fn lemma_read_all<W>(s: Stream<W>, items: Seq<StreamItem>, log: Seq<ChunkV>, end: Option<End>)
    requires
        s.items().len() <= items.len() && s.items() == items.take(s.items().len() as int),
        items_ok(items, log, end),
        s.ended_of() ==> s.end() is Some && s.items().len() > 0 && s.items().last()
            == StreamItem::End(s.end()->Some_0),
    ensures
        chunk_views(s.items()).len() <= log.len(),
        chunk_views(s.items()) == log.take(chunk_views(s.items()).len() as int),
        s.ended_of() ==> chunk_views(s.items()) == log && end is Some && end == s.end(),
{
    lemma_chunk_views_prefix(s.items(), items);
    let t = (s.items().len() - 1) as int;
    if s.ended_of() {
        assert(s.items()[t] == items[t]);
    }
    match end {
        None => {
            if s.ended_of() {
                lemma_all_chunks_at(items, t);
            }
        },
        Some(e) => {
            let d = items.drop_last();
            assert(items =~= d.push(StreamItem::End(e)));
            lemma_chunk_views_push(d, StreamItem::End(e));
            if s.ended_of() {
                if t < d.len() {
                    assert(d[t] == items[t]);
                    lemma_all_chunks_at(d, t);
                }
                assert(s.items() =~= items);
            }
        },
    }
}

/// Control: the claim is false of a stream that drops the first chunk of its request and yields the
/// second.
pub proof fn lemma_refuses_dropped_chunk<S, W: Send + Sync>(
    s: Stream<W>,
    submitted: Map<ReqId, ReqInput>,
    h: Deliveries<S>,
    a: ChunkV,
    b: ChunkV,
)
    requires
        log_of(sent(h), s.req()) == seq![a, b],
        s.chunks_read() == seq![b],
        a != b,
    ensures
        !stream_reads_sent_chunks(s, submitted, h),
{
    let log = log_of(sent(h), s.req());
    assert(log.take(1)[0] == a);
    assert(s.chunks_read()[0] == b);
}

/// Control: a stream that another emitter made is not this emitter's, though both may have a
/// request with the same id and input.
pub proof fn lemma_refuses_other_emitter<S, W>(a: Emitter<S, W>, b: Emitter<S, W>, s: Stream<W>)
    requires
        b.made_stream(&s),
        a.emitter_id() != b.emitter_id(),
        a.admitted().contains_key(s.req_of()) && a.admitted()[s.req_of()].input == s.request_of(),
    ensures
        !a.made_stream(&s),
{
}

impl<S, W> Emitter<S, W> {
    /// What was submitted was admitted, as the client asked it.
    pub proof fn lemma_submitted(&self, q: ReqId)
        ensures
            self.submitted().contains_key(q) == self.admitted().contains_key(q),
            self.submitted().contains_key(q) ==> self.submitted()[q] == self.admitted()[q].input,
    {
    }

    /// **A stream that names this emitter was made by it**, by the stream's lasting record `known`,
    /// whatever the emitter admitted, delivered or ended since. The `requires` says which emitter
    /// the stream names, since running code cannot check it. Does nothing at run time.
    // verus-lint: allow(planted-checks-run): it stands behind `RunningSession::claim_for_stream`, which is for a checked caller from outside. No server of ours asks it, and it has no effect when run
    pub fn lemma_made<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        Ghost(s): Ghost<Stream<W>>,
        known: &Tracked<StreamKnown>,
    )
        requires
            self.inv(rule),
            is_lasting_invocation_of(s, known@),
        ensures
            s.ident().session == self.emitter_id() ==> self.made_stream(&s),
    {
        reveal(Emitter::inv);
        reveal(Emitter::book_ok);
        proof {
            if s.ident().session == self.emitter_id() {
                s.lemma_req();
                known.borrow().entry.agree(self.session.borrow());
                assert(self.book_ok(s.req_of()));
            }
        }
    }

    /// **`streams_ok`** for a stream `s`, if this emitter made it, by the lasting record `known` of
    /// what it had read: `s` is its request's stream with the input admission fixed, what it read
    /// is a prefix of the request's chunks of the log (in order, none dropped or repeated), and
    /// once it read its `End`, it read every chunk and the request ended for the reason the `End`
    /// gives. Costs nothing when run.
    pub fn streams_ok<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        Ghost(s): Ghost<Stream<W>>,
        known: &Tracked<StreamKnown>,
    )
        requires
            self.inv(rule),
            is_lasting_invocation_of(s, known@),
        ensures
            s.ident().session == self.emitter_id() ==> {
                &&& self.admitted().contains_key(s.req_of()) && s.request_of()
                    == self.admitted()[s.req_of()].input
                &&& chunk_views(s.items()).len() <= log_of(sent(self.history()), s.req_of()).len()
                &&& chunk_views(s.items()) == log_of(sent(self.history()), s.req_of()).take(
                    chunk_views(s.items()).len() as int,
                )
                &&& s.ended_of() ==> chunk_views(s.items()) == log_of(
                    sent(self.history()),
                    s.req_of(),
                ) && !self.request_is_served(s.req_of()) && self.end_of(s.req_of()) == s.end()
            },
    {
        self.lemma_made(rule, Ghost(s), known);
        reveal(Emitter::inv);
        reveal(Emitter::book_ok);
        proof {
            if s.ident().session == self.emitter_id() {
                let q = s.req_of();
                let items = self.items@[q];
                let log = log_of(sent(self.history@), q);
                assert(self.book_ok(q));
                let tracked book = self.books.borrow().tracked_borrow(q);
                known.borrow().read.agree(book);
                lemma_read_prefix(known@.read@, s.items(), items);
                if self.live_requests@.contains_key(q.0) {
                    assert(self.delivery_state_ok(rule, ReqId(q.0), self.live_requests@[q.0]));
                }
                lemma_read_all(s, items, log, self.end_of(q));
            }
        }
    }
}

impl<S, W: Send + Sync> Emitter<S, W> {
    /// **What the client of stream `s` has read** (`stream_reads_sent_chunks`), if it is a stream
    /// of this emitter, against what this emitter admitted and delivered. That the stream reads at
    /// most one `End` and nothing after it is `Stream::try_read_token`'s own contract. Costs
    /// nothing when run.
    pub fn lemma_client_claim<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        Ghost(s): Ghost<Stream<W>>,
        known: &Tracked<StreamKnown>,
    )
        requires
            self.inv(rule),
            is_lasting_invocation_of(s, known@),
        ensures
            s.ident().session == self.emitter_id() ==> stream_reads_sent_chunks(
                s,
                self.submitted(),
                self.history(),
            ),
    {
        self.streams_ok(rule, Ghost(s), known);
        proof {
            if s.ident().session == self.emitter_id() {
                let q = s.req_of();
                s.lemma_output();
                self.lemma_done(rule, q);
                assert(done_set(self.history()).contains(q) == done_in(self.history(), q));
            }
        }
    }
}

} // verus!
