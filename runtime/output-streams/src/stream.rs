//! **A request's stream**: what the engine logged for one request, read in order, ending at its one
//! `End`.
//!
//! A [`Stream`] is made only by emit's admission, over one of the clients' output queues
//! ([`crate::handoff::output_queues`]) and a new book, which emit keeps (`pair`, private to this
//! crate). Nothing else builds one, and nothing pairs a receiver with a request id later, so a
//! client's stream cannot carry another client's queue.
//!
//! The emitter keeps a list of the requests it admitted: a ghost map that only grows, whose
//! location is the emitter's identity. A stream holds a lasting copy of its request's
//! [`AdmittedEntry`] there. The copy says which emitter made the stream ([`Ident`]), for which
//! request, over which queue's book (`Stream::queue_book_id`) and for which input. So a holder of a
//! stream's lasting record (`Stream::lasting_facts`) can show it to that emitter at any later time
//! and learn that the stream is the emitter's own (`Emitter::lemma_made`), and that what the stream
//! read is a prefix of what the emitter sent for the request (`Emitter::streams_ok`).
#[cfg(verus_keep_ghost)]
use crate::handoff::covers;
use crate::handoff::output_queues::Inbox;
use crate::handoff::{EndsReading, ReaderState, OfBook, OneEach, QueuedItem};
#[cfg(verus_keep_ghost)]
use crate::handoff::TokenOwner;
#[cfg(verus_keep_ghost)]
use crate::release::as_client_items;
use coral_runtime_plugin::plugin::serving::gate::{RecordedRequest, ReleasedToken};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::{entries_of, response_item};
use coral_runtime_plugin::plugin::serving::stream::TokenReader;
use coral_spec::serving::session::ItemV;
use coral_runtime_plugin::plugin::*;
use vstd::prelude::*;
use vstd::resource::map::{GhostPersistentPointsTo, GhostPersistentSubmap};
use vstd::resource::Loc;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ChunkV;
use coral_spec::serving::request::{ReqId, ReqInput};

verus! {

/// Which stream: the emitter that admitted the request, and the request.
pub ghost struct Ident {
    /// The emitter.
    pub session: Loc,
    /// The request.
    pub req: ReqId,
}

/// What an emitter's list of admitted requests says of one request, for good.
pub ghost struct AdmittedEntry {
    /// Its queue's book.
    pub book_id: Loc,
    /// What it asked for.
    pub input: ReqInput,
}

/// **The lasting record of a stream**: what it read, and its request's entry in the list of the
/// emitter that made it. Neither ever changes, and both can be copied (`Stream::lasting_facts`).
pub tracked struct StreamKnown {
    /// A piece of its queue's book with every item it read.
    pub read: GhostPersistentSubmap<nat, StreamItem>,
    /// Its request's entry.
    pub entry: GhostPersistentPointsTo<ReqId, AdmittedEntry>,
}

/// `read` is a piece of the book of stream `s`'s queue with every item that `s` had read, the `End`
/// last if it read one.
// verus-lint: allow(no-new-open-spec): what Stream::known promises, by name
pub open spec fn has_items_read_by<W>(
    s: Stream<W>,
    read: GhostPersistentSubmap<nat, StreamItem>,
) -> bool {
    &&& read.id() == s.queue_book_id()
    &&& covers(read@, s.items())
    &&& s.ended_of() ==> s.end() is Some && s.items().len() > 0 && s.items().last()
        == StreamItem::End(s.end()->Some_0)
}

/// `known` is a lasting record of stream `s`: what `s` had read, and the entry that `s` was made
/// for. `Stream::lasting_facts` gives it.
// verus-lint: allow(no-new-open-spec): what Stream::known promises, by name
pub open spec fn is_lasting_invocation_of<W>(s: Stream<W>, known: StreamKnown) -> bool {
    &&& has_items_read_by(s, known.read)
    &&& known.entry.id() == s.ident().session
    &&& known.entry@ == (
        s.req_of(),
        AdmittedEntry { book_id: s.queue_book_id(), input: s.request_of() },
    )
}

/// The views of the chunks among `items`, in order.
pub closed spec fn chunk_views(items: Seq<StreamItem>) -> Seq<ChunkV>
    decreases items.len(),
{
    if items.len() == 0 {
        Seq::empty()
    } else {
        let rest = chunk_views(items.drop_last());
        match items.last() {
            StreamItem::Chunk(c) => rest.push(c@),
            StreamItem::End(_) => rest,
        }
    }
}

/// Every item is a chunk.
pub closed spec fn all_chunks(items: Seq<StreamItem>) -> bool {
    forall|i: int| 0 <= i < items.len() ==> #[trigger] items[i] is Chunk
}

/// One more item adds its chunk's view, if it is a chunk.
pub proof fn lemma_chunk_views_push(items: Seq<StreamItem>, x: StreamItem)
    ensures
        chunk_views(items.push(x)) == match x {
            StreamItem::Chunk(c) => chunk_views(items).push(c@),
            StreamItem::End(_) => chunk_views(items),
        },
{
    reveal(chunk_views);
    assert(items.push(x).drop_last() =~= items);
}

/// No items: no chunks, and every item is a chunk.
pub proof fn lemma_items_empty()
    ensures
        chunk_views(Seq::<StreamItem>::empty()) == Seq::<ChunkV>::empty(),
        all_chunks(Seq::<StreamItem>::empty()),
{
    reveal(chunk_views);
    reveal(all_chunks);
}

/// One more chunk keeps every item a chunk.
pub proof fn lemma_all_chunks_push(s: Seq<StreamItem>, x: StreamItem)
    requires
        all_chunks(s),
        x is Chunk,
    ensures
        all_chunks(s.push(x)),
{
    reveal(all_chunks);
    assert forall|i: int| 0 <= i < s.push(x).len() implies #[trigger] s.push(x)[i] is Chunk by {
        if i < s.len() {
            assert(s.push(x)[i] == s[i]);
        }
    }
}

/// All but the last of an all-chunk sequence are chunks.
pub proof fn lemma_all_chunks_start(s: Seq<StreamItem>)
    requires
        all_chunks(s),
        s.len() > 0,
    ensures
        all_chunks(s.drop_last()),
{
    reveal(all_chunks);
    assert forall|i: int| 0 <= i < s.len() - 1 implies #[trigger] s.drop_last()[i] is Chunk by {
        assert(s[i] is Chunk);
    }
}

/// Each item of an all-chunk sequence is a chunk.
pub proof fn lemma_all_chunks_at(s: Seq<StreamItem>, i: int)
    requires
        all_chunks(s),
        0 <= i < s.len(),
    ensures
        s[i] is Chunk,
{
    reveal(all_chunks);
}

/// A prefix of the items has a prefix of the chunks.
pub proof fn lemma_chunk_views_prefix(a: Seq<StreamItem>, b: Seq<StreamItem>)
    requires
        a.len() <= b.len(),
        a == b.take(a.len() as int),
    ensures
        chunk_views(a).len() <= chunk_views(b).len(),
        chunk_views(a) == chunk_views(b).take(chunk_views(a).len() as int),
    decreases b.len(),
{
    if a.len() == b.len() {
        assert(a =~= b);
        assert(chunk_views(b).take(chunk_views(b).len() as int) =~= chunk_views(b));
    } else {
        let d = b.drop_last();
        assert(a =~= d.take(a.len() as int));
        lemma_chunk_views_prefix(a, d);
        assert(b =~= d.push(b.last()));
        lemma_chunk_views_push(d, b.last());
        let n = chunk_views(a).len() as int;
        assert(chunk_views(b).take(n) =~= chunk_views(d).take(n));
    }
}

/// **One request's stream**. Its fields are private and it has no `Clone`, so a frontend reads only
/// the streams that it was given.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
pub struct Stream<W> {
    /// The request's queue. Its reader is done once it read the `End`. Its owner's note is the
    /// request's entry in the list of the emitter that made this stream.
    rx: Inbox<StreamItem, ReleasedToken, W, StreamNote>,
}

/// The gate's tokens are what a queue gives its reader: token `n` of a request is the one at place
/// `n` of what the gate gave its client.
impl QueuedItem<StreamItem> for ReleasedToken {
    open spec fn item(&self) -> StreamItem {
        ReleasedToken::item(self)
    }

    open spec fn right(&self, of: TokenOwner, n: nat) -> bool {
        ReleasedToken::gate(self) == of.gate && ReleasedToken::req(self) == of.req
            && ReleasedToken::place(self) == n
    }

    /// Its entry in the gate's record.
    type Entry = GhostPersistentPointsTo<(ReqId, nat), ItemV>;

    open spec fn entry_says(e: Self::Entry, of: TokenOwner, n: nat, x: StreamItem) -> bool {
        e.id() == of.gate && e.key() == (of.req, n) && e.value() == response_item(x)
    }

    proof fn entry(tracked &self, of: TokenOwner, n: nat) -> (tracked e: Self::Entry) {
        ReleasedToken::lemma_said(self);
        ReleasedToken::entry(self)
    }

    fn ends(&self) -> (b: bool) {
        ReleasedToken::ends(self)
    }
}

/// **Whose stream it is**: its request's entry in the list of the emitter that made it, and the
/// gate's note of what was asked. Both are of the same request.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub tracked struct StreamNote {
    entry: GhostPersistentPointsTo<ReqId, AdmittedEntry>,
    asked: RecordedRequest,
}

impl StreamNote {
    /// What the gate was asked, under the request number that the emitter gave, is exactly what the
    /// emitter admitted.
    #[verifier::type_invariant]
    spec fn one_request(&self) -> bool {
        self.asked.req() == self.entry.key() && self.asked.asked() == self.entry.value().input
    }

    /// The emitter's entry.
    pub closed spec fn entry(&self) -> GhostPersistentPointsTo<ReqId, AdmittedEntry> {
        self.entry
    }

    /// The gate's list of what was asked.
    pub closed spec fn asked_list_id(&self) -> Loc {
        self.asked.asks()
    }

    /// The note of a request that was admitted and asked.
    pub(crate) proof fn new(
        tracked entry: GhostPersistentPointsTo<ReqId, AdmittedEntry>,
        tracked asked: RecordedRequest,
    ) -> (tracked n: Self)
        requires
            asked.req() == entry.key() && asked.asked() == entry.value().input,
        ensures
            n.entry() == entry && n.asked_list_id() == asked.asks() && n.noted_book_id()
                == entry.value().book_id,
            forall|of: TokenOwner| of.req == entry.key() ==> #[trigger] n.gives(of),
    {
        StreamNote { entry, asked }
    }

    /// The gate's note.
    proof fn note(tracked &self) -> (tracked a: &RecordedRequest)
        ensures
            a.asks() == self.asked_list_id() && a.req() == self.entry().key() && a.asked()
                == self.entry().value().input,
    {
        use_type_invariant(self);
        &self.asked
    }

    /// The emitter's entry, to copy.
    proof fn entry_ref(tracked &self) -> (tracked e: &GhostPersistentPointsTo<ReqId, AdmittedEntry>)
        ensures
            *e == self.entry(),
    {
        &self.entry
    }
}

/// A note names the book of its request's queue, which gives the tokens of that request.
impl OfBook for StreamNote {
    closed spec fn noted_book_id(&self) -> Loc {
        self.entry.value().book_id
    }

    closed spec fn gives(&self, of: TokenOwner) -> bool {
        of.req == self.entry.key()
    }
}

/// The gate has one note for each request that it was asked, so two streams of its list are of two
/// requests.
impl OneEach for StreamNote {
    type Said = (GhostPersistentPointsTo<ReqId, AdmittedEntry>, Loc);

    closed spec fn says(&self) -> Self::Said {
        (self.entry, self.asked.asks())
    }

    closed spec fn two_of_one(a: Self::Said, b: Self::Said) -> bool {
        a.0.key() != b.0.key()
    }

    closed spec fn one_list(a: Self::Said, b: Self::Said) -> bool {
        a.1 == b.1
    }

    proof fn apart(tracked &mut self, tracked other: &Self) {
        use_type_invariant(&*self);
        use_type_invariant(other);
        self.asked.apart(&other.asked);
    }
}

/// An `End` is the last item a stream reads.
impl EndsReading for StreamItem {
    open spec fn last(&self) -> bool {
        *self is End
    }

    fn is_last(&self) -> (b: bool) {
        match self {
            StreamItem::End(_) => true,
            StreamItem::Chunk(_) => false,
        }
    }
}

impl<W> Stream<W> {
    /// The emitter and the request.
    pub closed spec fn ident(&self) -> Ident {
        Ident {
            session: self.rx.spec_owner_note().entry().id(),
            req: self.rx.spec_owner_note().entry().key(),
        }
    }

    /// The gate whose tokens it reads.
    pub closed spec fn gate(&self) -> Loc {
        self.rx.reads_tokens_of().gate
    }

    /// The gate's list in which its request was asked.
    pub closed spec fn asks(&self) -> Loc {
        self.rx.spec_owner_note().asked_list_id()
    }

    /// The request's queue's book.
    pub closed spec fn queue_book_id(&self) -> Loc {
        self.rx.queue_book_id()
    }

    /// Every item read, the `End` included.
    pub closed spec fn items(&self) -> Seq<StreamItem> {
        self.rx.items_read()
    }

    /// The `End`, once it was read.
    pub closed spec fn end(&self) -> Option<End> {
        if self.rx.done() {
            match self.rx.items_read().last() {
                StreamItem::End(e) => Some(e),
                StreamItem::Chunk(_) => None,
            }
        } else {
            None
        }
    }

    /// The request.
    pub closed spec fn req_of(&self) -> ReqId {
        self.rx.spec_owner_note().entry().key()
    }

    /// What the request asked for.
    pub closed spec fn request_of(&self) -> ReqInput {
        self.rx.spec_owner_note().entry().value().input
    }

    /// The request is the one its identity names.
    pub proof fn lemma_req(&self)
        ensures
            self.req_of() == self.ident().req,
    {
    }

    /// Whether the `End` was read.
    pub closed spec fn ended_of(&self) -> bool {
        self.rx.done()
    }

    /// **The stream at admission**: over the client's end `rx` of a new place, with nothing read.
    pub(crate) fn from_inbox(rx: Inbox<StreamItem, ReleasedToken, W, StreamNote>) -> (s: Self)
        requires
            rx.items_read() == Seq::<StreamItem>::empty() && !rx.done(),
        ensures
            s.gate() == rx.reads_tokens_of().gate && s.asks()
                == rx.spec_owner_note().asked_list_id() && s.queue_book_id() == rx.queue_book_id(),
            s.ident() == (Ident {
                session: rx.spec_owner_note().entry().id(),
                req: rx.spec_owner_note().entry().key(),
            }) && s.req_of() == rx.spec_owner_note().entry().key(),
            s.request_of() == rx.spec_owner_note().entry().value().input && s.items() == Seq::<
                StreamItem,
            >::empty() && !s.ended_of() && s.end() is None,
    {
        Stream { rx }
    }

    /// **The lasting record** of this stream. Costs nothing when run.
    pub fn lasting_facts(&self) -> (k: Tracked<StreamKnown>)
        ensures
            is_lasting_invocation_of(*self, k@),
    {
        let (read, note) = (self.rx.known(), self.rx.owned());
        Tracked(
            StreamKnown {
                read: read.borrow().duplicate(),
                entry: note.borrow().entry_ref().duplicate(),
            },
        )
    }

    /// **Reads the next token.** Never waits. `None`: no further token was let out, or the end was
    /// read. The token is the gate's for this stream's request, at the place after those that were
    /// read.
    pub fn try_read_token(&mut self) -> (i: Option<ReleasedToken>)
        ensures
            final(self).ident() == old(self).ident() && final(self).gate() == old(self).gate()
                && final(self).asks() == old(self).asks(),
            final(self).queue_book_id() == old(self).queue_book_id(),
            final(self).request_of() == old(self).request_of(),
            match i {
                Some(w) => {
                    &&& !old(self).ended_of() && final(self).ended_of() == (ReleasedToken::item(
                        &w,
                    ) is End)
                    &&& final(self).items() == old(self).items().push(ReleasedToken::item(&w))
                    &&& ReleasedToken::gate(&w) == old(self).gate() && ReleasedToken::req(&w)
                        == old(self).req_of()
                    &&& ReleasedToken::place(&w) == old(self).items().len()
                },
                None => final(self).items() == old(self).items() && final(self).ended_of() == old(
                    self,
                ).ended_of(),
            },
    {
        proof {
            self.rx.lemma_gives();
        }
        self.rx.pop()
    }

    /// **Two streams whose requests were asked in one list of a gate are of two requests.** Costs
    /// nothing when run.
    pub fn prove_streams_distinct(&mut self, other: &Self)
        ensures
            final(self).ident() == old(self).ident() && final(self).gate() == old(self).gate()
                && final(self).asks() == old(self).asks(),
            final(self).queue_book_id() == old(self).queue_book_id() && final(self).request_of()
                == old(self).request_of(),
            final(self).items() == old(self).items() && final(self).ended_of() == old(
                self,
            ).ended_of(),
            old(self).asks() == other.asks() ==> final(self).req_of() != other.req_of(),
    {
        self.rx.prove_inboxes_distinct(&other.rx);
    }

    /// Parks waker `w` until the next item; `true`: an item is already queued.
    pub fn park(&self, w: W) -> (ready: bool) {
        self.rx.park(w)
    }

    /// The text completed stop string `k`: the reader leaves.
    pub fn stop(self, k: u32) {
        let mut stream = self;
        stream.rx.leave(ReaderState::Stopped(k));
    }
}

/// **One client's stream**: everything it gives is a token of the gate. No `Clone`. Dropping it
/// ends its request as one whose client left.
impl<W> TokenReader for Stream<W> {
    open spec fn gate(&self) -> Loc {
        Stream::gate(self)
    }

    open spec fn req(&self) -> ReqId {
        self.req_of()
    }

    open spec fn asks(&self) -> Loc {
        Stream::asks(self)
    }

    open spec fn asked(&self) -> ReqInput {
        self.request_of()
    }

    open spec fn read(&self) -> Seq<ItemV> {
        as_client_items(self.items())
    }

    proof fn note(tracked &self) -> (tracked a: &RecordedRequest) {
        self.rx.owned_ref().note()
    }

    proof fn entries(tracked &self) -> (tracked m: &Map<
        nat,
        GhostPersistentPointsTo<(ReqId, nat), ItemV>,
    >) {
        reveal(entries_of);
        self.rx.lemma_gives();
        let tracked m = self.rx.entries();
        assert forall|i: nat|
            i < as_client_items(self.items()).len() implies #[trigger] m.contains_key(i)
            && m[i].id() == Stream::gate(self) && m[i].key() == (self.req_of(), i) && m[i].value()
            == as_client_items(self.items())[i as int] by {
            assert(m.contains_key(i));
            assert(as_client_items(self.items())[i as int] == response_item(
                self.rx.items_read()[i as int],
            ));
        }
        m
    }

    fn try_next(&mut self) -> (r: Option<ReleasedToken>) {
        let ghost before = self.items();
        let w = self.try_read_token();
        proof {
            if w is Some {
                let i = ReleasedToken::item(&w->0);
                ReleasedToken::lemma_said(&w->0);
                assert(as_client_items(before.push(i)) =~= as_client_items(before).push(
                    response_item(i),
                ));
            }
        }
        w
    }

    fn stop(self, k: u32) {
        Stream::stop(self, k)
    }
}

/// What a client sees of its stream. Which client reads which stream is decided by the frontend,
/// which is trusted and audited.
impl<W: Send + Sync> Stream<W> {
    /// The stream's request.
    pub closed spec fn req(&self) -> ReqId {
        self.rx.spec_owner_note().entry().key()
    }

    /// What the request asked for.
    pub closed spec fn request(&self) -> ReqInput {
        self.rx.spec_owner_note().entry().value().input
    }

    /// The chunks read: a prefix of those logged for `req()`.
    pub closed spec fn chunks_read(&self) -> Seq<ChunkV> {
        chunk_views(self.rx.items_read())
    }

    /// The end was read.
    pub closed spec fn end_was_read(&self) -> bool {
        self.rx.done()
    }

    /// These four functions say of the stream what `req_of`, `request_of`, `items` and `ended_of`
    /// say.
    pub proof fn lemma_output(&self)
        ensures
            self.req() == self.req_of(),
            self.request() == self.request_of(),
            self.chunks_read() == chunk_views(self.items()),
            self.end_was_read() == self.ended_of(),
    {
    }
}

} // verus!
impl<W> Drop for Stream<W> {
    /// The reader leaves: the engine stops sending and ends the request as cancelled (no effect
    /// after `stop`). This is outside the verified code and needs no trust. It makes one verified
    /// call (`Inbox::leave`), which asks nothing of its caller and does what any client may do at
    /// any time. No proof of the emitter relies on a reader that stays.
    fn drop(&mut self) {
        self.rx.leave(ReaderState::Dropped);
    }
}
