//! **emit**: admission, the request table, and delivery to each request's stream.
//!
//! [`Emitter::admit`] is the one authority on admission. It refuses what the step rule does not
//! admit (`Invalid`), a request that may take more steps than the deployment has places for
//! (`TooLarge`, with both numbers; the steps are the rule's `max_steps` plus the `width - 1`
//! candidates that a record may run past them), and what has no room at the moment (`Busy`). It
//! gives an admitted request a fresh id and fixes its seed: the client's when the rule finds one
//! (`StepRule::client_seed`), else a number drawn from the id. It makes the request's [`Stream`]
//! and its sender as a pair, over a new queue whose book emit keeps. Ids only grow, so an id is
//! never given twice.
//!
//! [`Emitter`] keeps the delivery history as ghost state and appends one `Delivered` per delivery.
//! It proves the engine's half of it (`delivered_steps`), so that the rule's `log_ok` survives
//! (`StepRule::lemma_append`). A delivery runs in three steps: the rule's `commit`, the gate
//! ([`gate_steps`]) and the rule's `cut` prepare it; the chunk is pushed onto the request's queue;
//! then the entry is appended and the request advanced. If the reader left, nothing is pushed and
//! the history is unchanged: the request ends as `Cancelled`, and its rule state goes with its
//! delivery state.
//!
//! **Room.** The engine reserves a place in a request's queue before it runs a record for it
//! (`Emitter::reserve`), and only while the queue's proved free slots cover every record in flight
//! plus one. A delivery uses the place, so a push for a request holding a place is never refused
//! for room, only because the reader left. Without a place `deliver` changes nothing and returns
//! the candidates (`DeliveryOutcome::Wait`). The engine has no clock: a reader that never reads
//! keeps only its own request waiting, and the frontend's write timeout drops its stream, which
//! ends the request like a client that left.
//!
//! **Ends.** Each request ends once, and its stream says why: `Done` only when the rule's cut ended
//! it; `RequestFaulted` when the gate stopped an output that the rule had kept and what came
//! through was not a whole answer; `Cancelled` when the reader left; `Shutdown` and `Unserved` from
//! `Emitter::end`. No reader sees a chunk before `Emitter::release_pending_items`. `streams_ok` is
//! stated over emit's invariant, which holds between calls.
use crate::release::ReleasedItems;
use crate::handoff::output_queues::Outgoing;
#[cfg(verus_keep_ghost)]
use crate::handoff::output_queues::{active, only_room_changed, GhostOutputQueue};
use crate::handoff::ReaderState;
#[cfg(verus_keep_ghost)]
use crate::handoff::{as_map, lemma_as_map_index, lemma_as_map_push, TokenOwner};
#[cfg(verus_keep_ghost)]
use crate::stream::StreamNote;
use crate::stream::{AdmittedEntry, Stream};
#[cfg(verus_keep_ghost)]
use crate::stream::{Ident, all_chunks, chunk_views, lemma_items_empty};
use coral_graph_ir::plugin::op::OpList;
use coral_graph_ir::ids::NodeIx;
use coral_runtime_plugin::plugin::kept_leaves::KeptLeaves;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::kept_leaves::leaves_asked;
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::response_item;
use coral_runtime_plugin::plugin::serving::gate::{Gate, ReleasedToken};
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ItemV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::in_invocation;
use coral_collections::by_number::NumberMap;
use vstd::prelude::*;
use vstd::resource::map::{GhostMapAuth, GhostPointsTo};
use vstd::resource::Loc;

mod drawn;
mod gate;
mod history;
mod live;
mod max_places;
mod out;
mod over;
mod places;
mod prepare_delivery;
mod room;
mod sent;
mod deliveries;
mod kept;
mod stream_read;
#[cfg(verus_keep_ghost)]
pub use out::named_request;

#[cfg(verus_keep_ghost)]
pub use stream_read::{
    lemma_refuses_dropped_chunk, lemma_refuses_other_emitter, stream_reads_sent_chunks,
};
pub use gate::{gate_steps, same_list};
pub use max_places::places_asked;
#[cfg(verus_keep_ghost)]
pub use history::has_delivery;
#[cfg(verus_keep_ghost)]
pub use history::{lemma_no_delivery, lemma_none, lemma_push};
#[cfg(verus_keep_ghost)]
pub use prepare_delivery::{candidates_ok, first_ok, shape_of, Prepared};
pub use handover::DeliveryOutcome;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ChunkV, RequestMap};
use coral_spec::serving::request::{ReqId, ReqInput};

/// What a delivery did, in a module of its own: Verus generates accessors for its data variants,
/// which carry no documentation, so the module allows that and holds nothing else.
mod handover {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use coral_runtime_plugin::plugin::step_rule::{Branch, Candidates, Commit, Delivered, Few};
    use coral_runtime_plugin::plugin::End;
    use vstd::prelude::*;

    verus! {

/// What a delivery did.
pub enum DeliveryOutcome<'a, S> {
    /// Delivered: `entry` was appended for the request, its chunk (if any) is in its queue, and
    /// `end` says how the request ended with it (`None`: it goes on). `commit` holds the kept
    /// steps' outputs, `gated_candidates` the candidates that the gate left, and `next_branches`
    /// where the request goes on from.
    OutputDelivered {
        commit: Commit<'a>,
        gated_candidates: Few<u32>,
        next_branches: Few<Branch>,
        end: Option<End>,
        entry: Ghost<Delivered<S>>,
    },
    /// Nothing changed: the request held no place in its queue, or had not had its first output.
    /// The candidates come back, to be delivered later.
    Wait(Option<Candidates<'a>>),
    /// Nothing changed: the request is no longer served.
    RequestNotServed,
    /// The reader left before the push: nothing was logged, and the request ended as `Cancelled`.
    Left,
    /// The request ended as `RequestFaulted` with nothing logged: its first output was not one the
    /// rule may keep, or a count would overflow.
    RequestFaulted,
}

} // verus!
}

verus! {

// ---------------------------------------------------------------- The live requests
/// What admission fixed for a request: its input as submitted and its seed.
pub ghost struct AdmissionRecord {
    /// The request as submitted.
    pub input: ReqInput,
    /// The client's seed if the rule found one, else the number drawn at admission.
    pub resolved_seed: u64,
}

/// What admission fixed agrees with the rule: the rule admits the input, and the seed is the
/// client's when the rule finds one.
pub closed spec fn admitted_ok<O: OpList, R: StepRule<O>>(rule: &R, a: AdmissionRecord) -> bool {
    &&& rule.admits_ok(a.input)
    &&& rule.client_seed(a.input) matches Some(x) ==> a.resolved_seed == x
}

/// What the emitter keeps of one live request.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "fields read only by specifications"))]
pub struct RequestDeliveryState<S> {
    /// The request as submitted.
    request: Request,
    /// Its resolved seed.
    seed: u64,
    /// How many output steps were delivered.
    delivered_steps: u64,
    /// Its first output was delivered.
    started: bool,
    /// Places it holds in its queue, one per record in flight.
    held: u32,
    /// The rule's state for it.
    decode_state: S,
    /// What the rule read of it at its admission.
    read: Option<AdmissionValues>,
    /// What the request's own leaves (`Emitter::leaves`) hold at each of its steps.
    kept: KeptLeaves,
    /// The most steps that its chain may have, by the rule. Computed once, at its admission, and
    /// read before each of its steps.
    most: u64,
    /// Its queue's sending side.
    place: usize,
}

/// What a request's queue items say: chunks with the views of `log`, then, once it ended, its one
/// `End`.
pub closed spec fn items_ok(items: Seq<StreamItem>, log: Seq<ChunkV>, end: Option<End>) -> bool {
    match end {
        None => all_chunks(items) && chunk_views(items) == log,
        Some(e) => {
            &&& items.len() > 0
            &&& items.last() == StreamItem::End(e)
            &&& all_chunks(items.drop_last())
            &&& chunk_views(items.drop_last()) == log
        },
    }
}

/// One more item for one request removes nothing from any request's items.
proof fn lemma_items_grow(a: Map<ReqId, Seq<StreamItem>>, q: ReqId, x: StreamItem)
    ensures
        forall|p: ReqId| #[trigger] a[p].is_prefix_of(a.insert(q, a[q].push(x))[p]),
        forall|p: ReqId| #[trigger] a[p].is_prefix_of(a[p]),
{
    let b = a.insert(q, a[q].push(x));
    assert forall|p: ReqId| #[trigger] a[p].is_prefix_of(b[p]) by {
        assert forall|i: int| 0 <= i < a[p].len() implies a[p][i] == b[p][i] by {}
    }
}

/// What `Emitter::push_chunk` returns. `Ok`: the request's state. `Err`: whether the reader left.
pub type PushOutcome<S> = Result<Box<RequestDeliveryState<S>>, bool>;

/// **The emitter**: the state of each live request, the delivery history, and every admitted
/// request's book.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
#[verifier::reject_recursive_types(S)]
#[verifier::reject_recursive_types(W)]
pub struct Emitter<S, W> {
    /// The live requests, by id. Each is boxed: a delivery takes it out and puts it back, and so
    /// moves only its address.
    live_requests: NumberMap<Box<RequestDeliveryState<S>>>,
    /// The next id.
    next: u64,
    /// The most live requests.
    cap: usize,
    /// Each queue's bound.
    qcap: usize,
    /// The places the deployment has for a request's steps (its position table's length).
    limit: u64,
    /// Mixed into drawn seeds.
    salt: u64,
    /// The leaves whose values stay the same at every step of a request. The rule is asked for them
    /// once, at the admission.
    leaves: Vec<NodeIx>,
    /// Every delivery, in order.
    history: Ghost<Deliveries<S>>,
    /// What admission fixed for every request ever admitted.
    admitted: Ghost<Map<ReqId, AdmissionRecord>>,
    /// Every item pushed to each admitted request's queue.
    items: Ghost<Map<ReqId, Seq<StreamItem>>>,
    /// How each ended request ended.
    ends: Ghost<Map<ReqId, End>>,
    /// Each admitted request's book.
    books: Tracked<Map<ReqId, GhostMapAuth<nat, StreamItem>>>,
    /// The list of the requests ever admitted. Its location is this emitter's identity.
    session: Tracked<GhostMapAuth<ReqId, AdmittedEntry>>,
    /// The gate that lets its clients' tokens out.
    gate: Ghost<Loc>,
    /// The clients' output queues, with what was sent to each client and not let out yet.
    out: Outgoing<StreamItem, ReleasedToken, W>,
    /// The name of the ghost variable with each request's released items.
    released_items_ids: Ghost<Map<ReqId, Loc>>,
}

/// **The numbers an emitter was made with.** No call changes one.
pub ghost struct EmitterLimits {
    /// The most live requests.
    pub max_live_requests: usize,
    /// The most outputs that a client may leave unread.
    pub queue_capacity: usize,
    /// The places the deployment has for a request's steps.
    pub max_request_tokens: u64,
    /// Mixed into the seeds drawn for requests that give none.
    pub salt: u64,
}

impl<S, W> Emitter<S, W> {
    /// The numbers it was made with.
    pub closed spec fn numbers(&self) -> EmitterLimits {
        EmitterLimits {
            max_live_requests: self.cap,
            queue_capacity: self.qcap,
            max_request_tokens: self.limit,
            salt: self.salt,
        }
    }

    /// The delivery history.
    pub closed spec fn history(&self) -> Deliveries<S> {
        self.history@
    }

    /// What admission fixed, for every request ever admitted.
    pub closed spec fn admitted(&self) -> Map<ReqId, AdmissionRecord> {
        self.admitted@
    }

    /// The id the next admitted request gets.
    pub closed spec fn next_id(&self) -> u64 {
        self.next
    }

    /// The places the deployment has for a request's steps.
    pub closed spec fn limit(&self) -> u64 {
        self.limit
    }

    /// This emitter's identity.
    pub closed spec fn emitter_id(&self) -> Loc {
        self.session@.id()
    }

    /// The gate that lets its clients' tokens out: one, which no call changes.
    pub closed spec fn gate(&self) -> Loc {
        self.gate@
    }

    /// What was sent to the client of `q` so far, let out or not: its chunks, and its end once it
    /// has one.
    pub closed spec fn sent_to(&self, q: ReqId) -> Seq<ItemV> {
        self.items@[q].map_values(|i: StreamItem| response_item(i))
    }

    /// The name of the ghost variable with the released items of request `q`: what was let out for
    /// it, as the owner of the gate records it.
    pub closed spec fn released_items_id(&self, q: ReqId) -> Loc {
        self.released_items_ids@[q]
    }

    /// Request `q`'s queue's book.
    pub closed spec fn book_id_of(&self, q: ReqId) -> Loc {
        self.books@[q].id()
    }

    /// Request `q` is served.
    pub closed spec fn request_is_served(&self, q: ReqId) -> bool {
        self.live_requests@.contains_key(q.0)
    }

    /// The places request `q` holds in its queue.
    pub closed spec fn reserved_places(&self, q: ReqId) -> nat {
        if self.live_requests@.contains_key(q.0) {
            self.live_requests@[q.0].held as nat
        } else {
            0
        }
    }

    /// How request `q` ended, once it ended.
    pub closed spec fn end_of(&self, q: ReqId) -> Option<End> {
        if self.ends@.contains_key(q) {
            Some(self.ends@[q])
        } else {
            None
        }
    }

    /// Stream `s` is the one this emitter made for its request.
    pub closed spec fn made_stream(&self, s: &Stream<W>) -> bool {
        &&& s.ident() == (Ident { session: self.emitter_id(), req: s.req_of() })
        &&& self.admitted@.contains_key(s.req_of())
        &&& self.book_id_of(s.req_of()) == s.queue_book_id()
        &&& s.request_of() == self.admitted@[s.req_of()].input
    }

    /// `self` is a later state of `old`: the same emitter with the same numbers. It has every
    /// request admitted by then, with what admission fixed and its book, to which items may have
    /// been added; every end that was given by then; and every delivery made by then. A request
    /// admitted since has an id that was not given out then. **No delivery made since is of a
    /// request that had ended by then.**
    #[verifier::opaque]
    pub closed spec fn extends(&self, old: &Self) -> bool {
        &&& self.emitter_id() == old.emitter_id()
        &&& self.numbers() == old.numbers() && self.gate() == old.gate()
        &&& old.next <= self.next
        &&& forall|q: ReqId| #[trigger]
            old.admitted@.contains_key(q) ==> self.admitted@.contains_key(q) && self.admitted@[q]
                == old.admitted@[q] && self.book_id_of(q) == old.book_id_of(q)
                && self.released_items_id(q) == old.released_items_id(q)
                && old.items@[q].is_prefix_of(self.items@[q])
        &&& forall|q: ReqId| #[trigger]
            self.admitted@.contains_key(q) ==> old.admitted@.contains_key(q) || old.next <= q.0
        &&& forall|q: ReqId| #[trigger]
            old.ends@.contains_key(q) ==> self.ends@.contains_key(q) && self.ends@[q]
                == old.ends@[q]
        &&& old.history@.is_prefix_of(self.history@)
        &&& forall|i: int|
            old.history@.len() <= i < self.history@.len() ==> !old.ends@.contains_key(
                (#[trigger] self.history@[i]).req,
            )
    }

    /// Every emitter extends itself.
    pub proof fn lemma_extends_refl(a: &Self)
        ensures
            a.extends(a),
    {
        reveal(Emitter::extends);
    }

    /// What each admitted request was submitted as.
    pub closed spec fn submitted(&self) -> Map<ReqId, ReqInput> {
        self.admitted@.map_values(|a: AdmissionRecord| a.input)
    }

    /// Request table `m` records only admitted requests, each with the input and seed admission
    /// fixed.
    pub closed spec fn invocations_only_admitted(&self, m: RequestMap) -> bool {
        forall|q: ReqId| #[trigger]
            m.contains_key(q) ==> self.admitted@.contains_key(q) && m[q].input
                == self.admitted@[q].input && m[q].resolved_seed == self.admitted@[q].resolved_seed
    }

    /// Delivery state `delivery_state` of request `q` is right: admitted as it says, not ended,
    /// counting what the history delivered, with the rule's state of its latest entry (or its
    /// start), and its sender writing `q`'s book within its places.
    pub closed spec fn delivery_state_ok<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        q: ReqId,
        delivery_state: Box<RequestDeliveryState<S>>,
    ) -> bool {
        &&& self.admitted@.contains_key(q)
        &&& delivery_state.request.den() == self.admitted@[q].input
        &&& delivery_state.seed == self.admitted@[q].resolved_seed
        &&& delivery_state.read matches Some(x) ==> rule.read_ok(delivery_state.request.den(), x)
        &&& delivery_state.kept.right::<O, R>(
            *rule,
            delivery_state.request.den(),
            delivery_state.seed,
        )
        &&& rule.admits_ok(delivery_state.request.den()) && rule.max_steps(
            delivery_state.request.den(),
        ) + rule.width() - 1 <= self.limit
        &&& delivery_state.most == rule.max_steps(delivery_state.request.den())
        &&& !ended(self.history@, q)
        &&& delivery_state.delivered_steps == delivered_steps(self.history@, q)
        &&& delivery_state.started == has_delivery(self.history@, q)
        &&& delivery_state.started ==> state_after(self.history@, q) == Some(
            delivery_state.decode_state,
        )
        &&& !delivery_state.started ==> rule.starts_with(
            delivery_state.request.den(),
            delivery_state.decode_state,
        )
        &&& self.books@.contains_key(q) && self.items@.contains_key(q)
        &&& self.has_open_output_queue(q, delivery_state.place, delivery_state.held)
        &&& !self.ends@.contains_key(q)
    }

    /// Request `q` has output queue `i`, which is open and has room for the places that the request
    /// holds.
    pub closed spec fn has_open_output_queue(&self, q: ReqId, i: usize, held: u32) -> bool {
        i < self.out@.len() && self.out@[i as int].owner.req == q
            && !self.out@[i as int].last_pushed && held <= self.out@[i as int].room
    }

    /// Output queue `p` belongs to an admitted request: what was let out and what waits are
    /// together all that was sent to it.
    pub closed spec fn place_ok(&self, p: GhostOutputQueue<StreamItem>) -> bool {
        let q = p.owner.req;
        &&& p.owner.gate == self.gate@ && self.admitted@.contains_key(q)
            && self.books@.contains_key(q) && self.items@.contains_key(q)
        &&& p.book_id == self.books@[q].id() && p.released_items_id == self.released_items_ids@[q]
            && p.shown + p.pending == self.items@[q]
    }

    /// The output queues are in order, and each one in use is right.
    #[verifier::opaque]
    pub closed spec fn out_ok(&self) -> bool {
        self.out.wf() && forall|i: int|
            0 <= i < self.out@.len() && active(#[trigger] self.out@[i]) ==> self.place_ok(
                self.out@[i],
            )
    }

    /// The list of admitted requests says which book request `q`'s queue has, and what the request
    /// asked for.
    closed spec fn entry_ok(&self, q: ReqId) -> bool {
        self.session@@.contains_pair(
            q,
            AdmittedEntry { book_id: self.books@[q].id(), input: self.admitted@[q].input },
        )
    }

    /// Admitted request `q`'s book matches what was pushed, and what was pushed is its chunks of
    /// the log, then its end once it ended.
    #[verifier::opaque]
    pub closed spec fn book_ok(&self, q: ReqId) -> bool {
        &&& q.0 < self.next
        &&& self.entry_ok(q)
        &&& self.books@.contains_key(q) && self.items@.contains_key(q)
        &&& self.books@[q]@ == as_map(self.items@[q])
        &&& self.live_requests@.contains_key(q.0) || self.ends@.contains_key(q)
        &&& (self.ends@.contains_key(q) && self.ends@[q] is Done) == done_in(self.history@, q)
        &&& items_ok(
            self.items@[q],
            log_of(sent(self.history@), q),
            if self.live_requests@.contains_key(q.0) {
                None
            } else {
                Some(self.ends@[q])
            },
        )
    }

    /// Everything but request `q`, whose delivery state is out of the table: the table's bound,
    /// every entry's request admitted, every other delivery state right, every other book right,
    /// and `q` admitted with a book and not ended.
    #[verifier::opaque]
    pub closed spec fn holds_except<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        q: ReqId,
    ) -> bool {
        &&& self.live_requests@.len() < self.cap
        &&& leaves_asked::<O, R>(*rule, self.leaves@)
        &&& !self.live_requests@.contains_key(q.0)
        &&& self.out_ok()
        &&& forall|i: int|
            0 <= i < self.history@.len() ==> self.admitted@.contains_key(
                (#[trigger] self.history@[i]).req,
            )
        &&& forall|k: u64| #[trigger]
            self.live_requests@.contains_key(k) ==> self.delivery_state_ok(
                rule,
                ReqId(k),
                self.live_requests@[k],
            )
        &&& forall|p: ReqId| #[trigger] self.admitted@.contains_key(p) && p != q ==> self.book_ok(p)
        &&& self.admitted@.contains_key(q) && q.0 < self.next && self.entry_ok(q)
        &&& forall|p: ReqId| #[trigger]
            self.session@@.contains_key(p) ==> self.admitted@.contains_key(p)
        &&& self.books@.contains_key(q) && self.items@.contains_key(q)
        &&& self.books@[q]@ == as_map(self.items@[q])
        &&& !self.ends@.contains_key(q)
        &&& forall|p: ReqId| #[trigger]
            self.ends@.contains_key(p) ==> self.admitted@.contains_key(p)
        &&& forall|p: ReqId| #[trigger]
            self.admitted@.contains_key(p) ==> admitted_ok(rule, self.admitted@[p])
    }

    /// **What the emitter keeps true.**
    #[verifier::opaque]
    pub closed spec fn inv<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R) -> bool {
        &&& self.live_requests@.len() <= self.cap
        &&& leaves_asked::<O, R>(*rule, self.leaves@)
        &&& self.out_ok()
        &&& forall|i: int|
            0 <= i < self.history@.len() ==> self.admitted@.contains_key(
                (#[trigger] self.history@[i]).req,
            )
        &&& forall|k: u64| #[trigger]
            self.live_requests@.contains_key(k) ==> self.delivery_state_ok(
                rule,
                ReqId(k),
                self.live_requests@[k],
            )
        &&& forall|q: ReqId| #[trigger] self.admitted@.contains_key(q) ==> self.book_ok(q)
        &&& forall|q: ReqId| #[trigger]
            self.session@@.contains_key(q) ==> self.admitted@.contains_key(q)
        &&& forall|q: ReqId| #[trigger]
            self.ends@.contains_key(q) ==> self.admitted@.contains_key(q)
        &&& forall|q: ReqId| #[trigger]
            self.admitted@.contains_key(q) ==> admitted_ok(rule, self.admitted@[q])
    }

    /// An emitter of at most `cap` live requests, each with a queue of `qcap` items and at most
    /// `limit` steps, with nothing admitted. The gate named `gate` lets its clients' tokens out.
    /// `steps_salt`: `limit`, and what is mixed into the seeds that it draws. `leaves`: those whose
    /// values stay the same at every step of a request.
    pub fn new<O: OpList, R: StepRule<O, ReqState = S>>(
        rule: &R,
        cap: usize,
        qcap: usize,
        steps_salt: (u64, u64),
        leaves: Vec<NodeIx>,
        Ghost(gate): Ghost<Loc>,
    ) -> (e: Self)
        requires
            leaves_asked::<O, R>(*rule, leaves@),
        ensures
            e.inv(rule) && e.gate() == gate,
            e.limit() == steps_salt.0 && e.numbers() == (EmitterLimits {
                max_live_requests: cap,
                queue_capacity: qcap,
                max_request_tokens: steps_salt.0,
                salt: steps_salt.1,
            }),
            e.history() == Seq::<Delivered<S>>::empty() && e.next_id() == 0,
            e.admitted() == Map::<ReqId, AdmissionRecord>::empty() && e.submitted() == Map::<
                ReqId,
                ReqInput,
            >::empty(),
    {
        let (limit, salt) = steps_salt;
        reveal(Emitter::inv);
        // One more slot is kept for the end, so the largest number of all would be one too many.
        let room = if qcap == usize::MAX {
            qcap - 1
        } else {
            qcap
        };
        let tracked (list, _none) = GhostMapAuth::<ReqId, AdmittedEntry>::new(Map::empty());
        let e = Emitter {
            live_requests: NumberMap::new(),
            next: 0,
            cap,
            qcap,
            limit,
            salt,
            leaves,
            history: Ghost(Seq::empty()),
            admitted: Ghost(Map::empty()),
            items: Ghost(Map::empty()),
            ends: Ghost(Map::empty()),
            books: Tracked(Map::tracked_empty()),
            session: Tracked(list),
            gate: Ghost(gate),
            out: Outgoing::new(cap, room),
            released_items_ids: Ghost(Map::empty()),
        };
        proof {
            reveal(Emitter::out_ok);
            assert(e.submitted() =~= Map::<ReqId, ReqInput>::empty());
        }
        e
    }

    /// Whether a delivery to request `q` can be made at once: the request holds a place in its
    /// queue, or it is no longer served and takes nothing.
    pub fn has_place(&self, q: &ReqId) -> (b: bool)
        ensures
            b == (self.request_is_served(*q) ==> self.reserved_places(*q) >= 1),
    {
        match self.live_requests.get(&q.0) {
            Some(r) => r.held >= 1,
            None => true,
        }
    }

    /// Request `q` is served, executable.
    pub fn is_live(&self, q: &ReqId) -> (b: bool)
        ensures
            b == self.request_is_served(*q),
    {
        self.live_requests.contains_key(&q.0)
    }

    /// Request `q` is served, and its client was still there when this looked. `false`: it is not
    /// served, or its client left. A client may leave at any time, so the contract promises nothing
    /// about the client. A push goes by the last look that was noted (`Emitter::look`), so only a
    /// push after the next one reports `DeliveryOutcome::Left`.
    pub fn has_client(&self, q: &ReqId) -> (b: bool)
        ensures
            b ==> self.request_is_served(*q),
    {
        match self.live_requests.get(&q.0) {
            Some(r) => matches!(self.out.peek_reader_state(r.place), ReaderState::StillReading),
            None => false,
        }
    }

    /// Whether `reserve` would find a place for request `q` now. Its client only frees places and
    /// only this emitter fills them, so a `reserve` right after `true` is not refused for want of
    /// room. The answer is `false` also when the client left, though `reserve` may find a place
    /// then.
    ///
    /// The contract promises only that `q` is served. Another thread may change the room, and no
    /// proof needs it, since `reserve` looks for itself and changes nothing when it refuses.
    pub fn can_reserve(&self, q: &ReqId) -> (b: bool)
        ensures
            b ==> self.request_is_served(*q),
    {
        match self.live_requests.get(&q.0) {
            Some(r) => (r.held as usize) < self.out.room_now(r.place) && r.held < u32::MAX,
            None => false,
        }
    }

    /// How often a client was using its list of tokens when the step's thread tried for it, since
    /// the emitter was made ([`Outgoing::lock_miss_count`]).
    pub fn lists_busy(&self) -> (n: u64) {
        self.out.lock_miss_count()
    }

    /// The id that the next admitted request gets. Every id given out is below it
    /// (`lemma_live_admitted`).
    pub fn peek_next_id(&self) -> (n: u64)
        ensures
            n == self.next_id(),
    {
        self.next
    }

    /// The most steps a request may have.
    pub fn max_request_steps_allowed(&self) -> (n: u64)
        ensures
            n == self.limit(),
    {
        self.limit
    }

    /// **Admits request `r`**: first the rule's admission (`Invalid`, also for a request with a
    /// setting that does not fit 32 bits), then its length (`TooLarge`, with the steps that it may
    /// take and the places there are), then room (`Busy`, only when the emitter is `cannot_admit`).
    /// An admitted request gets a fresh id, its resolved seed, its rule state and its stream. The
    /// stream is made together with its sender and its released items over a new book; it names
    /// this emitter and holds the request's entry in the emitter's list. What is sent waits until
    /// the holder of the released items lets it out.
    ///
    /// **It asks the gate** `gate`, under the id that it gives, for exactly what it admits, and the
    /// stream carries the gate's note of that. For a refused request the gate is not asked.
    pub fn admit<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        r: Request,
        gate: &mut Gate,
    ) -> (res: Result<(ReqId, Stream<W>, Tracked<ReleasedItems>), SubmitError>)
        requires
            old(self).inv(rule),
            Gate::id(old(gate)) == old(self).gate() && Gate::asked(old(gate)) == old(
                self,
            ).submitted(),
        ensures
            Gate::same_server(final(gate), old(gate)) && Gate::asked(final(gate))
                == final(self).submitted(),
            forall|p: ReqId| #[trigger] Gate::given(final(gate), p) == Gate::given(old(gate), p),
            final(self).inv(rule),
            final(self).extends(old(self)),
            final(self).history() == old(self).history(),
            !rule.admits_ok(r.den()) ==> res is Err,
            rule.max_steps(r.den()) + rule.width() - 1 > old(self).limit() ==> res is Err,
            final(self).limit() == old(self).limit(),
            !(res matches Err(SubmitError::Faulted)),
            res matches Err(e) ==> (e is Invalid || e is TooLarge || e is Busy),
            res matches Err(SubmitError::Busy) ==> old(self).cannot_admit(),
            match res {
                Ok((q, _, _)) => q.0 == old(self).next_id() && q.0 < u64::MAX
                    && final(self).next_id() == q.0 + 1,
                Err(_) => final(self).next_id() == old(self).next_id(),
            },
            match res {
                Ok((q, s, d)) => {
                    &&& d@.id() == final(self).released_items_id(q) && d@@ == Seq::<
                        StreamItem,
                    >::empty()
                    &&& s.gate() == final(self).gate() && s.asks() == Gate::asks(old(gate))
                    &&& !old(self).admitted().contains_key(q)
                    &&& final(self).admitted().dom() == old(self).admitted().dom().insert(q)
                    &&& final(self).admitted()[q].input == r.den()
                    &&& rule.client_seed(r.den()) matches Some(x)
                        ==> final(self).admitted()[q].resolved_seed == x
                    &&& final(self).request_is_served(q) && final(self).reserved_places(q) == 0
                    &&& s.ident().session == final(self).emitter_id()
                    &&& s.req_of() == q && s.request_of() == r.den()
                    &&& s.items() == Seq::<StreamItem>::empty() && !s.ended_of()
                    &&& forall|p: ReqId|
                        p != q ==> final(self).reserved_places(p) == old(self).reserved_places(p)
                    &&& forall|p: ReqId|
                        p != q ==> #[trigger] final(self).request_is_served(p) == old(
                            self,
                        ).request_is_served(p)
                },
                Err(_) => {
                    &&& final(self).admitted() == old(self).admitted()
                    &&& forall|p: ReqId|
                        final(self).reserved_places(p) == old(self).reserved_places(p)
                    &&& forall|p: ReqId| #[trigger]
                        final(self).request_is_served(p) == old(self).request_is_served(p)
                },
            },
    {
        hide(Emitter::entry_ok);
        reveal(Emitter::extends);
        reveal(Emitter::inv);
        reveal(Emitter::holds_except);
        reveal(Emitter::book_ok);
        if !rule.admits(&r) {
            return Err(SubmitError::Invalid);
        }
        let limit = self.limit;
        // A count that does not fit 64 bits is refused whatever the limit is; `asked` is then the
        // largest number.
        let Some(asked) = places_asked(rule, &r) else {
            return Err(SubmitError::TooLarge { asked: u64::MAX, limit });
        };
        if asked > limit {
            return Err(SubmitError::TooLarge { asked, limit });
        }
        let most = asked - (rule.width_exec() - 1) as u64;
        if self.live_requests.len_at_least(self.cap) || self.next == u64::MAX {
            proof {
                self.lemma_full();
            }
            return Err(SubmitError::Busy);
        }
        let id = self.next;
        let q = ReqId(id);
        let seed = match rule.client_seed_exec(&r) {
            Some(x) => x,
            None => self.salt ^ id,
        };
        let decode_state = rule.start(&r);
        let read = rule.read_at_admission(&r);
        // One of its settings does not fit 32 bits, so no step could be given it. Only this client
        // is told, and no record of others is affected.
        let Some(kept) = KeptLeaves::at_admission::<O, R>(
            rule,
            self.leaves.as_slice(),
            &r,
            seed,
        ) else {
            return Err(SubmitError::Invalid);
        };
        let ghost input = r.den();
        let tracked (auth, empty) = GhostMapAuth::<nat, StreamItem>::new(Map::empty());
        let tracked known = empty.persist();
        let ghost old_self = *self;
        let ghost entry = AdmittedEntry { book_id: auth.id(), input };
        proof {
            old_self.lemma_next_new(rule);
        }
        let asked = gate.ask(ReqId(id), &r);
        let tracked mine = StreamNote::new(
            self.session.borrow_mut().insert(q, entry).persist(),
            asked.get(),
        );
        let ghost of = TokenOwner { gate: self.gate@, req: q };
        proof {
            old_self.lemma_places_of_others(rule, q);
        }
        let (place, inbox, released_items) = self.out.open(
            ReqId(id),
            Tracked(known),
            Tracked(mine),
            Ghost(of),
        );
        let stream = Stream::from_inbox(inbox);
        let delivery_state = Box::new(
            RequestDeliveryState {
                request: r,
                seed,
                delivered_steps: 0,
                started: false,
                held: 0,
                decode_state,
                read,
                kept,
                most,
                place,
            },
        );
        self.live_requests.insert(id, delivery_state);
        self.next = id + 1;
        proof {
            self.books.borrow_mut().tracked_insert(q, auth);
            self.admitted = Ghost(
                self.admitted@.insert(q, AdmissionRecord { input, resolved_seed: seed }),
            );
            self.items = Ghost(self.items@.insert(q, Seq::empty()));
            self.released_items_ids = Ghost(
                self.released_items_ids@.insert(q, released_items@.id()),
            );
            self.lemma_place_given(&old_self, place, q);
            self.lemma_entry_added(&old_self, q);
            let h = self.history@;
            assert forall|i: int| 0 <= i < h.len() implies (#[trigger] h[i]).req != q by {
                assert(old_self.admitted@.contains_key(h[i].req));
                assert(old_self.book_ok(h[i].req));
            }
            lemma_none(h, q);
            let e = Seq::<StreamItem>::empty();
            assert forall|i: nat| !#[trigger] as_map(e).contains_key(i) by {
                lemma_as_map_index(e, i);
            }
            assert(as_map(e) =~= Map::<nat, StreamItem>::empty());
            lemma_items_empty();
            assert forall|k: u64| #[trigger]
                self.live_requests@.contains_key(k) implies self.delivery_state_ok(
                rule,
                ReqId(k),
                self.live_requests@[k],
            ) by {
                if k != id {
                    assert(old_self.live_requests@.contains_key(k));
                    assert(old_self.delivery_state_ok(rule, ReqId(k), old_self.live_requests@[k]));
                }
            }
            assert forall|p: ReqId| #[trigger] self.admitted@.contains_key(p) implies self.book_ok(
                p,
            ) by {
                if p != q {
                    assert(old_self.admitted@.contains_key(p));
                    assert(old_self.book_ok(p));
                    if !old_self.live_requests@.contains_key(p.0) {
                        assert(p.0 != id);
                    }
                }
            }
            assert forall|i: int| 0 <= i < self.history@.len() implies self.admitted@.contains_key(
                (#[trigger] self.history@[i]).req,
            ) by {
                assert(old_self.admitted@.contains_key(self.history@[i].req));
            }
        }
        proof {
            assert(Gate::asked(&*gate) =~= self.submitted());
        }
        Ok((q, stream, released_items))
    }

    /// What request `q` asked for, its resolved seed, and what its own leaves hold at each of its
    /// steps, while it is served.
    pub fn served_request<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        q: &ReqId,
    ) -> (a: Option<(&Request, u64, &KeptLeaves)>)
        requires
            self.inv(rule),
        ensures
            a matches Some(a) ==> self.request_is_served(*q) && a.0.den()
                == self.admitted()[*q].input && a.1 == self.admitted()[*q].resolved_seed
                && rule.admits_ok(a.0.den()) && a.2.right::<O, R>(*rule, a.0.den(), a.1),
            a is None ==> !self.request_is_served(*q),
    {
        reveal(Emitter::inv);
        match self.live_requests.get(&q.0) {
            Some(delivery_state) => {
                proof {
                    assert(self.live_requests@.contains_key(q.0));
                    assert(self.delivery_state_ok(rule, ReqId(q.0), self.live_requests@[q.0]));
                }
                Some((&delivery_state.request, delivery_state.seed, &delivery_state.kept))
            },
            None => None,
        }
    }

    /// **Reserves one place** in request `q`'s queue for a record in flight: only while the queue's
    /// free slots, read afresh, cover every place held plus this one. `false` changes no place: `q`
    /// is not served, or its queue has no room. A request that appears in a record twice reserves
    /// twice.
    pub fn reserve<O: OpList, R: StepRule<O, ReqState = S>>(&mut self, rule: &R, q: &ReqId) -> (b:
        bool)
        requires
            old(self).inv(rule),
        ensures
            final(self).inv(rule),
            final(self).extends(old(self)),
            final(self).history() == old(self).history(),
            final(self).admitted() == old(self).admitted(),
            final(self).next_id() == old(self).next_id(),
            forall|p: ReqId| #[trigger]
                final(self).request_is_served(p) == old(self).request_is_served(p),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(self).reserved_places(p) == old(self).reserved_places(
                    p,
                ),
            final(self).reserved_places(*q) == old(self).reserved_places(*q) + if b {
                1nat
            } else {
                0nat
            },
            b ==> old(self).request_is_served(*q),
    {
        let ghost e0 = *self;
        // If the room noted at the last look is enough, that is all; otherwise look at the clients
        // again.
        let short = match self.live_requests.get(&q.0) {
            Some(r) => r.held as usize >= self.out.room_of(r.place),
            None => false,
        };
        if short {
            self.look(rule);
        } else {
            proof {
                Self::lemma_extends_refl(&*self);
            }
        }
        let ghost e1 = *self;
        let b = self.reserve_noted(rule, q);
        proof {
            Self::lemma_extends_trans(&e0, &e1, &*self);
            assert forall|p: ReqId| #[trigger]
                self.request_is_served(p) == e0.request_is_served(p) by {
                assert(e1.request_is_served(p) == e0.request_is_served(p));
            }
            assert forall|p: ReqId| p != *q implies #[trigger] self.reserved_places(p)
                == e0.reserved_places(p) by {
                assert(e1.reserved_places(p) == e0.reserved_places(p));
            }
            assert(e1.reserved_places(*q) == e0.reserved_places(*q) && e1.request_is_served(*q)
                == e0.request_is_served(*q));
        }
        b
    }

    /// `reserve` by the room that the last look noted.
    fn reserve_noted<O: OpList, R: StepRule<O, ReqState = S>>(&mut self, rule: &R, q: &ReqId) -> (b:
        bool)
        requires
            old(self).inv(rule),
        ensures
            final(self).inv(rule),
            final(self).extends(old(self)),
            final(self).history() == old(self).history(),
            final(self).admitted() == old(self).admitted(),
            final(self).next_id() == old(self).next_id(),
            forall|p: ReqId| #[trigger]
                final(self).request_is_served(p) == old(self).request_is_served(p),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(self).reserved_places(p) == old(self).reserved_places(
                    p,
                ),
            final(self).reserved_places(*q) == old(self).reserved_places(*q) + if b {
                1nat
            } else {
                0nat
            },
            b ==> old(self).request_is_served(*q),
    {
        reveal(Emitter::extends);
        reveal(Emitter::inv);
        reveal(Emitter::holds_except);
        reveal(Emitter::book_ok);
        let ghost old_self = *self;
        let mut delivery_state = match self.live_requests.remove(&q.0) {
            None => {
                proof {
                    self.lemma_out_same(&old_self);
                }
                return false;
            },
            Some(x) => x,
        };
        proof {
            assert(old_self.live_requests@.contains_key(q.0));
            assert(old_self.delivery_state_ok(rule, *q, delivery_state));
        }
        let ok = (delivery_state.held as usize) < self.out.room(delivery_state.place)
            && delivery_state.held < u32::MAX;
        if ok {
            delivery_state.held += 1;
        }
        self.live_requests.insert(q.0, delivery_state);
        proof {
            self.lemma_out_same(&old_self);
            assert forall|k: u64| #[trigger]
                self.live_requests@.contains_key(k) implies self.delivery_state_ok(
                rule,
                ReqId(k),
                self.live_requests@[k],
            ) by {
                if k != q.0 {
                    assert(old_self.live_requests@.contains_key(k));
                    assert(old_self.delivery_state_ok(rule, ReqId(k), old_self.live_requests@[k]));
                }
            }
            assert forall|p: ReqId| #[trigger] self.admitted@.contains_key(p) implies self.book_ok(
                p,
            ) by {
                assert(old_self.book_ok(p));
            }
        }
        ok
    }

    /// **Gives back one place** of request `q`, for a record that was refused before anything was
    /// queued. No effect when `q` holds none.
    pub fn release<O: OpList, R: StepRule<O, ReqState = S>>(&mut self, rule: &R, q: &ReqId)
        requires
            old(self).inv(rule),
        ensures
            final(self).inv(rule),
            final(self).extends(old(self)),
            final(self).history() == old(self).history(),
            final(self).admitted() == old(self).admitted(),
            final(self).next_id() == old(self).next_id(),
            forall|p: ReqId| #[trigger]
                final(self).request_is_served(p) == old(self).request_is_served(p),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(self).reserved_places(p) == old(self).reserved_places(
                    p,
                ),
            final(self).reserved_places(*q) == if old(self).reserved_places(*q) > 0 {
                (old(self).reserved_places(*q) - 1) as nat
            } else {
                0nat
            },
    {
        reveal(Emitter::extends);
        reveal(Emitter::inv);
        reveal(Emitter::holds_except);
        reveal(Emitter::book_ok);
        let ghost old_self = *self;
        let mut delivery_state = match self.live_requests.remove(&q.0) {
            None => {
                proof {
                    self.lemma_out_same(&old_self);
                }
                return;
            },
            Some(x) => x,
        };
        proof {
            assert(old_self.live_requests@.contains_key(q.0));
            assert(old_self.delivery_state_ok(rule, *q, delivery_state));
        }
        if delivery_state.held > 0 {
            delivery_state.held -= 1;
        }
        self.live_requests.insert(q.0, delivery_state);
        proof {
            self.lemma_out_same(&old_self);
            assert forall|k: u64| #[trigger]
                self.live_requests@.contains_key(k) implies self.delivery_state_ok(
                rule,
                ReqId(k),
                self.live_requests@[k],
            ) by {
                if k != q.0 {
                    assert(old_self.live_requests@.contains_key(k));
                    assert(old_self.delivery_state_ok(rule, ReqId(k), old_self.live_requests@[k]));
                }
            }
            assert forall|p: ReqId| #[trigger] self.admitted@.contains_key(p) implies self.book_ok(
                p,
            ) by {
                assert(old_self.book_ok(p));
            }
        }
    }

    /// Takes request `q`'s delivery state out of the table, leaving everything else right.
    fn take<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        q: ReqId,
    ) -> (delivery_state: Option<Box<RequestDeliveryState<S>>>)
        requires
            old(self).inv(rule),
        ensures
            final(self).history() == old(self).history(),
            final(self).admitted() == old(self).admitted(),
            final(self).extends(old(self)),
            final(self).emitter_id() == old(self).emitter_id(),
            final(self).books@ == old(self).books@,
            final(self).items@ == old(self).items@,
            final(self).ends@ == old(self).ends@,
            final(self).next == old(self).next,
            final(self).cap == old(self).cap,
            final(self).out == old(self).out && final(self).released_items_ids == old(
                self,
            ).released_items_ids,
            final(self).qcap == old(self).qcap,
            match delivery_state {
                None => !old(self).request_is_served(q) && final(self).live_requests@ == old(
                    self,
                ).live_requests@ && final(self).inv(rule),
                Some(x) => {
                    &&& old(self).request_is_served(q)
                    &&& x == old(self).live_requests@[q.0]
                    &&& final(self).live_requests@ == old(self).live_requests@.remove(q.0)
                    &&& final(self).holds_except(rule, q)
                    &&& final(self).delivery_state_ok(rule, q, x)
                    &&& items_ok(final(self).items@[q], log_of(sent(final(self).history@), q), None)
                    &&& !done_in(final(self).history@, q)
                },
            },
    {
        reveal(Emitter::extends);
        reveal(Emitter::inv);
        reveal(Emitter::holds_except);
        reveal(Emitter::book_ok);
        let ghost old_self = *self;
        let delivery_state = self.live_requests.remove(&q.0);
        proof {
            self.lemma_out_same(&old_self);
            if delivery_state is Some {
                assert(old_self.live_requests@.contains_key(q.0));
                assert(old_self.delivery_state_ok(rule, q, old_self.live_requests@[q.0]));
                assert(old_self.book_ok(q));
                assert forall|k: u64| #[trigger]
                    self.live_requests@.contains_key(k) implies self.delivery_state_ok(
                    rule,
                    ReqId(k),
                    self.live_requests@[k],
                ) by {
                    assert(old_self.live_requests@.contains_key(k));
                    assert(old_self.delivery_state_ok(rule, ReqId(k), old_self.live_requests@[k]));
                }
                assert forall|p: ReqId| #[trigger]
                    self.admitted@.contains_key(p) && p != q implies self.book_ok(p) by {
                    assert(old_self.book_ok(p));
                }
            }
        }
        delivery_state
    }

    /// Puts request `q`'s delivery state back, after which everything is right.
    fn put_back<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        q: ReqId,
        delivery_state: Box<RequestDeliveryState<S>>,
    )
        requires
            old(self).holds_except(rule, q),
            old(self).delivery_state_ok(rule, q, delivery_state),
            items_ok(old(self).items@[q], log_of(sent(old(self).history@), q), None),
            !done_in(old(self).history@, q),
        ensures
            final(self).inv(rule),
            final(self).history() == old(self).history(),
            final(self).admitted() == old(self).admitted(),
            final(self).extends(old(self)),
            final(self).live_requests@ == old(self).live_requests@.insert(q.0, delivery_state),
    {
        reveal(Emitter::extends);
        reveal(Emitter::inv);
        reveal(Emitter::holds_except);
        reveal(Emitter::book_ok);
        let ghost old_self = *self;
        self.live_requests.insert(q.0, delivery_state);
        proof {
            self.lemma_out_same(&old_self);
            assert forall|k: u64| #[trigger]
                self.live_requests@.contains_key(k) implies self.delivery_state_ok(
                rule,
                ReqId(k),
                self.live_requests@[k],
            ) by {
                if k != q.0 {
                    assert(old_self.live_requests@.contains_key(k));
                }
            }
            assert forall|p: ReqId| #[trigger] self.admitted@.contains_key(p) implies self.book_ok(
                p,
            ) by {
                if p != q {
                    assert(old_self.book_ok(p));
                    if !old_self.live_requests@.contains_key(p.0) {
                        assert(p.0 != q.0);
                    }
                }
            }
        }
    }

    /// The book entry for the next item `x` of request `q`'s queue.
    fn mark(&mut self, q: ReqId, x: Ghost<StreamItem>) -> (m: Tracked<
        GhostPointsTo<nat, StreamItem>,
    >)
        requires
            old(self).books@.contains_key(q),
            old(self).items@.contains_key(q),
            old(self).books@[q]@ == as_map(old(self).items@[q]),
        ensures
            m@.id() == old(self).books@[q].id(),
            m@.key() == old(self).items@[q].len(),
            m@.value() == x@,
            final(self).books@ == old(self).books@.insert(q, final(self).books@[q]),
            final(self).books@[q].id() == old(self).books@[q].id(),
            final(self).books@[q]@ == as_map(old(self).items@[q].push(x@)),
            final(self).live_requests@ == old(self).live_requests@,
            final(self).history == old(self).history,
            final(self).admitted == old(self).admitted,
            final(self).items == old(self).items,
            final(self).ends == old(self).ends,
            final(self).session == old(self).session,
            final(self).next == old(self).next,
            final(self).cap == old(self).cap,
            final(self).qcap == old(self).qcap,
            final(self).out == old(self).out && final(self).released_items_ids == old(
                self,
            ).released_items_ids,
            final(self).limit == old(self).limit,
            final(self).salt == old(self).salt && final(self).gate == old(self).gate
                && final(self).leaves == old(self).leaves,
    {
        let ghost s = self.items@[q];
        let tracked mut auth = self.books.borrow_mut().tracked_remove(q);
        proof {
            lemma_as_map_index(s, s.len());
            lemma_as_map_push(s, x@);
        }
        let tracked m = auth.insert(s.len(), x@);
        proof {
            self.books.borrow_mut().tracked_insert(q, auth);
            assert(self.books@ =~= old(self).books@.insert(q, self.books@[q]));
        }
        Tracked(m)
    }

    /// **Ends request `q`**, whose delivery state is out of the table, with `e`: pushes `End(e)`
    /// into the slot kept for it. A parked reader is woken by `Emitter::release_pending_items`.
    fn retire<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        q: ReqId,
        delivery_state: RequestDeliveryState<S>,
        e: End,
    )
        requires
            old(self).holds_except(rule, q),
            old(self).has_open_output_queue(q, delivery_state.place, 0),
            items_ok(old(self).items@[q], log_of(sent(old(self).history@), q), None),
            (e is Done) == done_in(old(self).history@, q),
        ensures
            final(self).inv(rule),
            final(self).history() == old(self).history(),
            final(self).admitted() == old(self).admitted(),
            final(self).extends(old(self)),
            final(self).live_requests@ == old(self).live_requests@,
            final(self).end_of(q) == Some(e),
            !final(self).request_is_served(q),
    {
        reveal(Emitter::extends);
        reveal(Emitter::inv);
        reveal(Emitter::holds_except);
        reveal(Emitter::book_ok);
        let ghost ge = e;
        let ghost old_self = *self;
        let m = self.mark(q, Ghost(StreamItem::End(ge)));
        proof {
            old_self.lemma_place_of(delivery_state.place);
        }
        self.out.push_last(delivery_state.place, StreamItem::End(e), m);
        proof {
            let s = old_self.items@[q];
            let s2 = s.push(StreamItem::End(ge));
            lemma_items_grow(old_self.items@, q, StreamItem::End(ge));
            self.items = Ghost(self.items@.insert(q, s2));
            self.ends = Ghost(self.ends@.insert(q, ge));
            self.lemma_place_pushed(&old_self, delivery_state.place, StreamItem::End(ge));
            assert(s2.drop_last() =~= s);
            assert forall|p: ReqId| #[trigger] self.admitted@.contains_key(p) implies self.book_ok(
                p,
            ) by {
                if p != q {
                    assert(old_self.book_ok(p));
                }
            }
            assert forall|k: u64| #[trigger]
                self.live_requests@.contains_key(k) implies self.delivery_state_ok(
                rule,
                ReqId(k),
                self.live_requests@[k],
            ) by {
                assert(old_self.delivery_state_ok(rule, ReqId(k), old_self.live_requests@[k]));
                assert(k != q.0);
            }
        }
    }
}

} // verus!
