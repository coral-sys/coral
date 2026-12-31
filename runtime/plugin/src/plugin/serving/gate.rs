//! **The one gate that every token passes.** A client reads [`ReleasedToken`]s, and
//! [`Gate::release_token`] is their only maker. It asks for the whole claim, and for the witnesses
//! that the claim is about these devices and these files. So a server that gives a token out has
//! proved it, whatever the session that it serves is.
//!
//! A token names its gate and its place. So a reader can tell that what it reads is one gate's
//! record, in order, with nothing left out and nothing twice ([`super::stream`]): a server that
//! made two gates of one startup could else give a client the same words again, each time with
//! every contract kept.
//!
//! **What `release_token` asks is gone after the call**: the gate keeps its record and nothing of
//! the claim. That the tokens which went out are what the claim speaks of is for whoever has the
//! gate and the session to say afterwards, of the session's own trace (`CheckedExecution::claims`,
//! coral-runtime-session). A bare "there is a trace" would not do: such a trace could tell of
//! devices that nobody saw.
//!
//! What is not promised here: which reason an unfinished answer is given, that a token comes, or
//! that a client reads what was let out. A client reads only right tokens once two more things are
//! proved, by whoever hands streams out (`handed_out` in stream.rs).
//!
//! Ghost arguments are erased, so plain Rust could call `release_token` with no proof. The lint
//! `no-plain-calls-requires` refuses that of every crate but a trusted one, whose call it only
//! prints. The lint `gate-release-callsite` refuses every caller but one, the release of a
//! request's queue (coral-runtime-output-streams), which lets out what the engine kept back after
//! the call that sent it.
use super::seal::OpenSeal;
use super::seen::DeviceRecordsSeen;
use crate::plugin::{Request, StreamItem};
#[cfg(verus_keep_ghost)]
use crate::plugin::{Chunk, End};
use coral_spec::serving::session::ItemV;
use coral_spec::execution::session::{PinnedStartup, SessionTrace};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::claimed_by_any;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::client_may_have_read;
use coral_spec::serving::request::{ReqId, ReqInput};
use coral_spec::execution::run::SessionId;
use vstd::prelude::*;
use vstd::resource::map::{GhostMapAuth, GhostPersistentPointsTo, GhostPointsTo};
use vstd::resource::Loc;

verus! {

/// What an item says to its client. Of an end it says only whether the rule ended the request.
// verus-lint: allow(no-new-open-spec): what an item says to its client; whoever lets one out compares it with the trace
pub open spec fn response_item(i: StreamItem) -> ItemV {
    match i {
        StreamItem::Chunk(c) => ItemV::Chunk(Chunk::view(&c)),
        StreamItem::End(e) => ItemV::End { done: e == End::Done },
    }
}

/// What a client may have read, any start of it may have been read.
pub proof fn lemma_prefix_may_have_been_read(
    t: SessionTrace,
    q: ReqId,
    a: Seq<ItemV>,
    b: Seq<ItemV>,
)
    requires
        client_may_have_read(t, q, b),
        a.is_prefix_of(b),
    ensures
        client_may_have_read(t, q, a),
{
    reveal(client_may_have_read);
    assert forall|i: int| 0 <= i < a.len() implies #[trigger] a[i] == b[i] by {}
}

/// **A token that may leave the server.** Its fields are private and it has no other constructor
/// than [`Gate::release_token`].
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost fields"))]
pub struct ReleasedToken {
    q: ReqId,
    item: StreamItem,
    /// Its entry in its gate's record, for good.
    entry: Tracked<GhostPersistentPointsTo<(ReqId, nat), ItemV>>,
}

impl ReleasedToken {
    /// It is what its entry says.
    #[verifier::type_invariant]
    spec fn right(&self) -> bool {
        self.entry@.key().0 == self.q && self.entry@.value() == response_item(self.item)
    }

    /// The gate that let it out.
    pub closed spec fn gate(&self) -> Loc {
        self.entry@.id()
    }

    /// Its request.
    pub closed spec fn req(&self) -> ReqId {
        self.q
    }

    /// Its place among what the client of its request was given: 0 for the first.
    pub closed spec fn place(&self) -> nat {
        self.entry@.key().1
    }

    /// What it says.
    pub closed spec fn said(&self) -> ItemV {
        response_item(self.item)
    }

    /// The item itself, as the engine made it.
    pub closed spec fn item(&self) -> StreamItem {
        self.item
    }

    /// What it says is what its item says.
    pub proof fn lemma_said(&self)
        ensures
            ReleasedToken::said(self) == response_item(ReleasedToken::item(self)),
    {
    }

    /// It is the request's end.
    pub fn ends(&self) -> (b: bool)
        ensures
            b == (ReleasedToken::item(self) is End),
    {
        matches!(self.item, StreamItem::End(_))
    }

    /// Its entry in its gate's record, to keep when the token is gone.
    pub proof fn entry(tracked &self) -> (tracked e: GhostPersistentPointsTo<(ReqId, nat), ItemV>)
        ensures
            e.id() == ReleasedToken::gate(self) && e.key() == (
                ReleasedToken::req(self),
                ReleasedToken::place(self),
            ) && e.value() == ReleasedToken::said(self),
    {
        use_type_invariant(self);
        self.entry.borrow().duplicate()
    }

    /// The item, to be written out.
    pub fn open(self) -> (r: (ReqId, StreamItem))
        ensures
            r.0 == ReleasedToken::req(&self) && r.1 == ReleasedToken::item(&self) && response_item(
                r.1,
            ) == ReleasedToken::said(&self),
    {
        (self.q, self.item)
    }
}

/// **What one client asked, as its gate noted it**, for good. [`Gate::ask`] is its only maker. A
/// client has no gate at hand, since the thread that serves owns it: this is what its stream
/// carries instead (`super::stream::TokenReader::asked`). There is one note of a question and
/// nobody copies it, so two notes of one gate are of two questions (`RecordedRequest::apart`). A
/// stream that is dropped takes its note along, and its number stays used: the gate keeps every
/// number that was asked under, and takes none twice ([`Gate::ask`]).
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost fields"))]
pub tracked struct RecordedRequest {
    entry: GhostPointsTo<(ReqId, bool), ReqInput>,
    /// The same question in the entry that may be copied: it says what was asked, and not that
    /// nobody else has a note of it.
    lasting: GhostPersistentPointsTo<(ReqId, bool), ReqInput>,
}

impl RecordedRequest {
    /// The two entries are of one question of one list.
    #[verifier::type_invariant]
    spec fn right(&self) -> bool {
        &&& self.entry.id() == self.lasting.id() && self.entry.value() == self.lasting.value()
        &&& self.entry.key() == (self.lasting.key().0, true) && !self.lasting.key().1
    }

    /// The gate's list of what was asked. Each gate has its own (`Gate::asks`).
    pub closed spec fn asks(&self) -> Loc {
        self.entry.id()
    }

    /// The number it was asked under.
    pub closed spec fn req(&self) -> ReqId {
        self.entry.key().0
    }

    /// What was asked.
    pub closed spec fn asked(&self) -> ReqInput {
        self.entry.value()
    }

    /// Two notes of one gate are of two questions. It is written on for the proof alone: it says
    /// what it said.
    pub proof fn apart(tracked &mut self, tracked other: &RecordedRequest)
        requires
            old(self).asks() == other.asks(),
        ensures
            final(self).asks() == old(self).asks() && final(self).req() == old(self).req()
                && final(self).asked() == old(self).asked(),
            final(self).req() != other.req(),
    {
        use_type_invariant(&*self);
        use_type_invariant(other);
        self.entry.disjoint(&other.entry);
    }
}

/// The entries `m` are the gate `gate`'s own of the items `items` that it gave the client of `q`,
/// each at its place, from the first on.
#[verifier::opaque]
pub open spec fn entries_of(
    m: Map<nat, GhostPersistentPointsTo<(ReqId, nat), ItemV>>,
    gate: Loc,
    q: ReqId,
    items: Seq<ItemV>,
) -> bool {
    forall|i: nat|
        i < items.len() ==> #[trigger] m.contains_key(i) && m[i].id() == gate && m[i].key() == (
            q,
            i,
        ) && m[i].value() == items[i as int]
}

/// **The gate of one server**, for one session. It keeps what it was opened from, what each client
/// asked, and what each client was given.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost fields"))]
pub struct Gate {
    session: Ghost<SessionId>,
    opened: Ghost<PinnedStartup>,
    asked: Ghost<Map<ReqId, ReqInput>>,
    /// The same, each question twice: under `true` for the one note that nobody copies, under
    /// `false` for good. It only grows, and its name is the list's.
    questions: Tracked<GhostMapAuth<(ReqId, bool), ReqInput>>,
    given: Ghost<Map<ReqId, Seq<ItemV>>>,
    /// The same by request and place. It only grows, and its name is the gate's.
    record: Tracked<GhostMapAuth<(ReqId, nat), ItemV>>,
}

impl Gate {
    /// What the record holds was given, at that place; and what the list of questions holds was
    /// asked.
    #[verifier::type_invariant]
    spec fn recorded(&self) -> bool {
        &&& forall|k: (ReqId, bool)| #[trigger]
            self.questions@@.contains_key(k) ==> self.asked@.contains_key(k.0)
                && self.questions@@[k] == self.asked@[k.0]
        &&& forall|k: (ReqId, nat)| #[trigger]
            self.record@@.contains_key(k) ==> self.given@.contains_key(k.0) && k.1
                < self.given@[k.0].len() && self.record@@[k] == self.given@[k.0][k.1 as int]
    }

    /// Which gate: no two have the same name.
    pub closed spec fn id(&self) -> Loc {
        self.record@.id()
    }

    /// The session whose tokens it lets out.
    pub closed spec fn session(&self) -> SessionId {
        self.session@
    }

    /// What the server was opened from.
    pub closed spec fn opened(&self) -> PinnedStartup {
        self.opened@
    }

    /// It is the same gate as `g`, of the same session and the same startup.
    // verus-lint: allow(no-new-open-spec): four equalities, which every caller of the gate reads
    pub open spec fn same_server(&self, g: &Gate) -> bool {
        Gate::id(self) == Gate::id(g) && Gate::asks(self) == Gate::asks(g) && Gate::session(self)
            == Gate::session(g) && Gate::opened(self) == Gate::opened(g)
    }

    /// What each client asked.
    pub closed spec fn asked(&self) -> Map<ReqId, ReqInput> {
        self.asked@
    }

    /// The name of its list of what was asked. No two gates have the same.
    pub closed spec fn asks(&self) -> Loc {
        self.questions@.id()
    }

    /// What the client of `q` was given: every token that this gate let out for it, in order. A
    /// client that left may not have read all of it.
    pub closed spec fn given(&self, q: ReqId) -> Seq<ItemV> {
        if self.given@.contains_key(q) {
            self.given@[q]
        } else {
            Seq::empty()
        }
    }

    /// The gate of the session that `seal` is of, which was opened from what `seal` says. The seal
    /// is used up, and a session has one: so it has one gate.
    pub fn new(Tracked(seal): Tracked<OpenSeal>) -> (g: Gate)
        ensures
            Gate::session(&g) == OpenSeal::session(&seal),
            Gate::opened(&g) == OpenSeal::says(&seal) && Gate::asked(&g) == Map::<
                ReqId,
                ReqInput,
            >::empty(),
            forall|q: ReqId| #[trigger] Gate::given(&g, q) == Seq::<ItemV>::empty(),
    {
        let tracked (questions, _nobody) = GhostMapAuth::<(ReqId, bool), ReqInput>::new(
            Map::empty(),
        );
        let tracked (record, _none) = GhostMapAuth::<(ReqId, nat), ItemV>::new(Map::empty());
        Gate {
            session: Ghost(OpenSeal::session(&seal)),
            opened: Ghost(OpenSeal::says(&seal)),
            asked: Ghost(Map::empty()),
            questions: Tracked(questions),
            given: Ghost(Map::empty()),
            record: Tracked(record),
        }
    }

    /// A client's request comes in under `q`, as the client wrote it. A number is used once. The
    /// note that it gives goes with the client's stream.
    pub fn ask(&mut self, q: ReqId, r: &Request) -> (a: Tracked<RecordedRequest>)
        requires
            !Gate::asked(old(self)).contains_key(q),
        ensures
            Gate::same_server(final(self), old(self)),
            Gate::asked(final(self)) == Gate::asked(old(self)).insert(q, Request::den(r)),
            forall|p: ReqId| #[trigger] Gate::given(final(self), p) == Gate::given(old(self), p),
            a@.asks() == Gate::asks(final(self)) && a@.req() == q && a@.asked() == Request::den(r),
    {
        proof {
            use_type_invariant(&*self);
        }
        self.asked = Ghost(self.asked@.insert(q, Request::den(r)));
        let tracked entry = self.questions.borrow_mut().insert((q, true), Request::den(r));
        let tracked lasting = self.questions.borrow_mut().insert(
            (q, false),
            Request::den(r),
        ).persist();
        Tracked(RecordedRequest { entry, lasting })
    }

    /// **What a note says was asked is asked at its gate**, for good.
    pub proof fn lemma_asked(tracked &self, tracked a: &RecordedRequest)
        requires
            a.asks() == Gate::asks(self),
        ensures
            Gate::asked(self).contains_key(a.req()) && Gate::asked(self)[a.req()] == a.asked(),
    {
        use_type_invariant(self);
        use_type_invariant(a);
        a.entry.agree(self.questions.borrow());
    }

    /// **Lets one item out to the client of `q`.** The claim must hold of `t`, by the served
    /// measure of an acceptable result and by every other that fits; `t` must be of the files that
    /// this server was opened from, of this gate's session and of what its devices were really
    /// given, and of what clients really asked, this one among them; and with this item the client
    /// has a prefix of what `t` says it was told.
    ///
    /// **Why it asks**, though the last sentence of the claim rests on what the gate's owner keeps:
    /// at the moment a word leaves, the claim was shown of a trace that tells this token, and whose
    /// world somebody saw. So a token that is out is covered even if the session's state is lost in
    /// the same call, when no later sentence speaks of it any more. It does not say that no call
    /// was running: the witness may be of an earlier moment, and then the word is covered by the
    /// trace of that one. An owner of another kind has no other bond.
    pub fn release_token(
        &mut self,
        q: ReqId,
        item: StreamItem,
        Ghost(t): Ghost<SessionTrace>,
        Tracked(seen): Tracked<&DeviceRecordsSeen>,
    ) -> (r: ReleasedToken)
        requires
            t.opened == Gate::opened(old(self)),
            t.world == DeviceRecordsSeen::says(seen) && t.world.sid == Gate::session(old(self)),
            t.asked.contains_key(q) && t.asked.submap_of(Gate::asked(old(self))),
            release_claim(t) && claimed_by_any(t),
            client_may_have_read(t, q, Gate::given(old(self), q).push(response_item(item))),
        ensures
            ReleasedToken::gate(&r) == Gate::id(old(self)) && ReleasedToken::req(&r) == q
                && ReleasedToken::said(&r) == response_item(item) && ReleasedToken::item(&r)
                == item,
            ReleasedToken::place(&r) == Gate::given(old(self), q).len(),
            Gate::same_server(final(self), old(self)),
            Gate::asked(final(self)) == Gate::asked(old(self)),
            Gate::given(final(self), q) == Gate::given(old(self), q).push(response_item(item)),
            forall|p: ReqId|
                p != q ==> #[trigger] Gate::given(final(self), p) == Gate::given(old(self), p),
    {
        proof {
            use_type_invariant(&*self);
        }
        let ghost before = self.given(q);
        let ghost k = (q, before.len());
        self.given = Ghost(self.given@.insert(q, before.push(response_item(item))));
        let tracked entry = self.record.borrow_mut().insert(k, response_item(item)).persist();
        ReleasedToken { q, item, entry: Tracked(entry) }
    }

    /// The first `n` of `items`, whose entries are `m`, stand in the record, each at its place.
    proof fn lemma_first(
        tracked &self,
        tracked m: &Map<nat, GhostPersistentPointsTo<(ReqId, nat), ItemV>>,
        q: ReqId,
        items: Seq<ItemV>,
        n: nat,
    )
        requires
            entries_of(*m, Gate::id(self), q, items) && n <= items.len(),
        ensures
            forall|i: int|
                0 <= i < n ==> i < Gate::given(self, q).len() && #[trigger] items[i] == Gate::given(
                    self,
                    q,
                )[i],
        decreases n,
    {
        use_type_invariant(self);
        reveal(entries_of);
        if n > 0 {
            let k = (n - 1) as nat;
            self.lemma_first(m, q, items, k);
            assert(m.contains_key(k));
            let tracked entry = m.tracked_borrow(k);
            entry.agree(self.record.borrow());
        }
    }

    /// **What a client read is the start of what this gate gave it**, by the entries that its
    /// stream kept.
    pub proof fn lemma_read(
        tracked &self,
        tracked m: &Map<nat, GhostPersistentPointsTo<(ReqId, nat), ItemV>>,
        q: ReqId,
        items: Seq<ItemV>,
    )
        requires
            entries_of(*m, Gate::id(self), q, items),
        ensures
            items.is_prefix_of(Gate::given(self, q)),
    {
        let n = items.len();
        self.lemma_first(m, q, items, n);
        if n > 0 {
            assert(items[n - 1] == Gate::given(self, q)[n - 1]);
        }
    }

    /// **What a token says stands in its gate's record for good**, at its place among what its
    /// client was given.
    pub proof fn lemma_given(tracked &self, tracked w: &ReleasedToken)
        requires
            ReleasedToken::gate(w) == Gate::id(self),
        ensures
            ReleasedToken::place(w) < Gate::given(self, ReleasedToken::req(w)).len(),
            Gate::given(self, ReleasedToken::req(w))[ReleasedToken::place(w) as int]
                == ReleasedToken::said(w),
    {
        use_type_invariant(self);
        use_type_invariant(w);
        w.entry.borrow().agree(self.record.borrow());
    }
}

/// **What a gate let out to one client and what that client had asked, for whoever has neither the
/// gate nor the stream at hand**: these items, at the places from the first on, for this question.
/// It is of that gate for good, since a gate takes nothing back, and it can go to another thread. A
/// stream gives one of what it has read (`super::stream::let_out`).
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost fields"))]
pub tracked struct ReleasedToClient {
    ghost gate: Loc,
    ghost items: Seq<ItemV>,
    entries: Map<nat, GhostPersistentPointsTo<(ReqId, nat), ItemV>>,
    question: GhostPersistentPointsTo<(ReqId, bool), ReqInput>,
}

impl ReleasedToClient {
    /// The entries are the gate's own, of the request that the question was asked under.
    #[verifier::type_invariant]
    spec fn there(&self) -> bool {
        entries_of(self.entries, self.gate, self.question.key().0, self.items)
    }

    /// The gate.
    pub closed spec fn gate(&self) -> Loc {
        self.gate
    }

    /// The list of that gate in which the request was asked.
    pub closed spec fn asks(&self) -> Loc {
        self.question.id()
    }

    /// The client's request.
    pub closed spec fn req(&self) -> ReqId {
        self.question.key().0
    }

    /// What the client asked.
    pub closed spec fn asked(&self) -> ReqInput {
        self.question.value()
    }

    /// The items, in order.
    pub closed spec fn items(&self) -> Seq<ItemV> {
        self.items
    }

    /// The items `items` whose entries are `m`, for the question that `note` is of: each entry is
    /// copied, as it may be for good.
    pub(super) proof fn of(
        tracked m: &Map<nat, GhostPersistentPointsTo<(ReqId, nat), ItemV>>,
        tracked note: &RecordedRequest,
        gate: Loc,
        items: Seq<ItemV>,
    ) -> (tracked l: ReleasedToClient)
        requires
            entries_of(*m, gate, note.req(), items),
        ensures
            l.gate() == gate && l.asks() == note.asks() && l.req() == note.req() && l.asked()
                == note.asked() && l.items() == items,
        decreases items.len(),
    {
        use_type_invariant(note);
        let tracked question = note.lasting.duplicate();
        if items.len() == 0 {
            assert(entries_of(Map::empty(), gate, note.req(), items)) by {
                reveal(entries_of);
            }
            ReleasedToClient { gate, items, entries: Map::tracked_empty(), question }
        } else {
            let n = (items.len() - 1) as nat;
            let start = items.drop_last();
            assert(entries_of(*m, gate, note.req(), start) && m.contains_key(n)) by {
                reveal(entries_of);
            }
            let tracked l = ReleasedToClient::of(m, note, gate, start);
            use_type_invariant(&l);
            let tracked ReleasedToClient { entries: mut all, .. } = l;
            all.tracked_insert(n, m.tracked_borrow(n).duplicate());
            assert(entries_of(all, gate, note.req(), items)) by {
                reveal(entries_of);
            }
            ReleasedToClient { gate, items, entries: all, question }
        }
    }

    /// **They are the start of what that gate gave this client**, at any later moment too.
    pub proof fn lemma_given(tracked &self, tracked g: &Gate)
        requires
            self.gate() == Gate::id(g),
        ensures
            self.items().is_prefix_of(Gate::given(g, self.req())),
    {
        use_type_invariant(self);
        g.lemma_read(&self.entries, self.req(), self.items);
    }

    /// **The question is the one that was asked at that gate** under this request's number.
    pub proof fn lemma_question(tracked &self, tracked g: &Gate)
        requires
            self.asks() == Gate::asks(g),
        ensures
            Gate::asked(g).contains_key(self.req()) && Gate::asked(g)[self.req()] == self.asked(),
    {
        use_type_invariant(g);
        self.question.agree(g.questions.borrow());
    }
}

/// **Nothing comes after an end**: once a client was given one, no trace allows another item.
pub proof fn lemma_end_is_last(t: SessionTrace, q: ReqId, items: Seq<ItemV>, more: ItemV)
    requires
        items.len() > 0 && items.last() is End,
    ensures
        !client_may_have_read(t, q, items.push(more)),
{
    reveal(client_may_have_read);
    let all = items.push(more);
    assert(all[items.len() - 1] == items.last());
}

} // verus!
