//! **What an engine kept back reaches its client through the gate**
//! ([`Emitter::release_pending_items`]).
//!
//! A delivery pushes its chunk for the client while the session is in the middle of a call. Nothing
//! can be said of the session at that moment, so the client must not see the chunk yet. What waits
//! for a client therefore has two parts: what the engine pushed and nobody let out, which only the
//! step's thread has, and what the gate let out, which the client reads and which holds only
//! [`ReleasedToken`]s. When the call that delivers ends, the session's invariant holds again, the
//! claim is proved of it, and then its owner lets the items out.
//!
//! The cost: `Outgoing::release_all_pending` takes the lock of each list that it fills, once a
//! call. The push takes no lock, and no item is copied.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "what is shown for a word is read by proofs alone"
    )
)]
use crate::emit::Emitter;
use crate::handoff::output_queues::{ReleasedItemsOf, LetsOutAll, Shows};
use crate::handoff::LetsOut;
#[cfg(verus_keep_ghost)]
use crate::handoff::TokenOwner;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::{response_item, lemma_prefix_may_have_been_read};
use coral_runtime_plugin::plugin::serving::gate::{Gate, ReleasedToken};
use coral_runtime_plugin::plugin::serving::seen::DeviceRecordsSeen;
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{done_in, log_of, sent};
use coral_runtime_plugin::plugin::StreamItem;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::claimed_by_any;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{client_may_have_read, ItemV};
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

// ---------------------------------------------------------------- What is shown for a token
/// **What the gate is shown for each token of one call**: the request, what the session did, and
/// the witness that its devices did that.
pub struct Showing<'s> {
    /// The request.
    pub request: ReqId,
    /// What the session did.
    pub session_trace: Ghost<SessionTrace>,
    /// What every device id held.
    pub seen: Tracked<&'s DeviceRecordsSeen>,
}

/// The items `s` as a client receives them.
// verus-lint: allow(no-new-open-spec): one map over a list
pub open spec fn as_client_items(s: Seq<StreamItem>) -> Seq<ItemV> {
    s.map_values(|i: StreamItem| response_item(i))
}

/// **The gate makes the tokens of a queue**: each item goes through [`Gate::release_token`]. This
/// is the only place that calls it.
impl<'s> LetsOut<StreamItem, ReleasedToken, Showing<'s>> for Gate {
    closed spec fn of(&self, c: Showing<'s>) -> TokenOwner {
        TokenOwner { gate: Gate::id(self), req: c.request }
    }

    closed spec fn gave(&self, c: Showing<'s>, given: Seq<StreamItem>) -> bool {
        Gate::given(self, c.request) == as_client_items(given)
    }

    closed spec fn may(&self, c: Showing<'s>, sent: Seq<StreamItem>) -> bool {
        let t = c.session_trace@;
        &&& t.opened == Gate::opened(self)
        &&& t.world == DeviceRecordsSeen::says(c.seen@) && t.world.sid == Gate::session(self)
        &&& t.asked.contains_key(c.request) && t.asked.submap_of(Gate::asked(self))
        &&& release_claim(t) && claimed_by_any(t) && client_may_have_read(
            t,
            c.request,
            as_client_items(sent),
        )
    }

    closed spec fn only(&self, old: &Self, c: Showing<'s>) -> bool {
        &&& Gate::same_server(self, old) && Gate::asked(self) == Gate::asked(old)
        &&& forall|p: ReqId|
            p != c.request ==> #[trigger] Gate::given(self, p) == Gate::given(old, p)
    }

    proof fn lemma_only_same(&self, c: Showing<'s>) {
    }

    fn open(
        &mut self,
        x: StreamItem,
        c: &Showing<'s>,
        first: Ghost<Self>,
        given: Ghost<Seq<StreamItem>>,
        sent: Ghost<Seq<StreamItem>>,
    ) -> (u: ReleasedToken) {
        proof {
            let (a, b) = (as_client_items(given@.push(x)), as_client_items(sent@));
            assert(as_client_items(given@).push(response_item(x)) =~= a);
            assert forall|i: int| 0 <= i < a.len() implies #[trigger] a[i] == b[i] by {
                if i < given@.len() {
                    assert(given@[i] == sent@.take(given@.len() as int)[i]);
                }
            }
            assert(a.is_prefix_of(b));
            lemma_prefix_may_have_been_read(c.session_trace@, c.request, a, b);
        }
        let ghost t = c.session_trace@;
        Gate::release_token(self, ReqId(c.request.0), x, Ghost(t), Tracked(*c.seen.borrow()))
    }
}

/// **What the gate is shown for all tokens of one call**: what the session did, and the witness,
/// the same for every request.
pub struct ShowingAll<'s> {
    /// What the session did.
    pub session_trace: Ghost<SessionTrace>,
    /// What every device id held.
    pub seen: Tracked<&'s DeviceRecordsSeen>,
}

impl<'s> Shows<Showing<'s>> for ShowingAll<'s> {
    open spec fn each(&self, q: ReqId) -> Showing<'s> {
        Showing { request: q, session_trace: self.session_trace, seen: self.seen }
    }

    fn show(&self, q: &ReqId) -> (c: Showing<'s>) {
        let ghost t = self.session_trace@;
        Showing { request: ReqId(q.0), session_trace: Ghost(t), seen: Tracked(*self.seen.borrow()) }
    }
}

/// **The tokens of one request leave those of every other request as they are.**
impl<'s> LetsOutAll<StreamItem, ReleasedToken, Showing<'s>> for Gate {
    open spec fn only_those(&self, old: &Self, who: spec_fn(ReqId) -> bool) -> bool {
        &&& Gate::same_server(self, old) && Gate::asked(self) == Gate::asked(old)
        &&& forall|p: ReqId| !who(p) ==> #[trigger] Gate::given(self, p) == Gate::given(old, p)
    }

    proof fn lemma_those_same(&self, who: spec_fn(ReqId) -> bool) {
    }

    proof fn lemma_those_next(
        a: &Self,
        b: &Self,
        first: &Self,
        who: spec_fn(ReqId) -> bool,
        c: Showing<'s>,
    ) {
    }

    proof fn lemma_another(
        a: &Self,
        b: &Self,
        c: Showing<'s>,
        d: Showing<'s>,
        given: Seq<StreamItem>,
        sent: Seq<StreamItem>,
    ) {
    }
}

// ---------------------------------------------------------------- What the emitter says of it
impl<S, W> Emitter<S, W> {
    /// **What was sent to `q` is something that its client may have read**, by any trace whose
    /// outputs are those of the emitter's history.
    pub proof fn lemma_sent_is_client_output<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        t: SessionTrace,
        q: ReqId,
    )
        requires
            self.inv(rule) && self.admitted().contains_key(q),
            t.client_outputs.contains_key(q),
            t.client_outputs[q].chunks == log_of(sent(self.history()), q)
                && t.client_outputs[q].done == done_in(self.history(), q),
        ensures
            client_may_have_read(t, q, self.sent_to(q)),
    {
        reveal(client_may_have_read);
        self.lemma_sent_to(rule, q);
        let (log, x) = (t.client_outputs[q].chunks, self.sent_to(q));
        assert forall|i: int| 0 <= i < x.len() implies match #[trigger] x[i] {
            ItemV::Chunk(c) => i < log.len() && c == log[i],
            ItemV::End { done } => i == log.len() && i == x.len() - 1 && done
                == t.client_outputs[q].done,
        } by {
            if i < log.len() {
                assert(x[i] == ItemV::Chunk(log[i]));
            } else {
                assert(x[i] == x.last());
            }
        }
    }
}

// ---------------------------------------------------------------- The engine's side
/// **The released items of one request**: what the gate let out for its client, in order, whether
/// the client read it or not. It is for the owner of the gate. It is one half of a ghost variable;
/// the request's queue has the other half, so it changes only in
/// [`Emitter::release_pending_items`]. It has no size at run time.
pub type ReleasedItems = ReleasedItemsOf<StreamItem>;

/// **The released items are the gate's**: those of each request are what the gate gave its client,
/// under the name that `e` gave them.
#[verifier::opaque]
pub open spec fn released_items_match_gate<S, W>(
    e: &Emitter<S, W>,
    g: &Gate,
    released_by_request: Map<ReqId, ReleasedItems>,
) -> bool {
    &&& Gate::id(g) == e.gate()
    &&& forall|q: ReqId| #[trigger]
        released_by_request.contains_key(q) <==> e.admitted().contains_key(q)
    &&& forall|q: ReqId| #[trigger]
        released_by_request.contains_key(q) ==> released_by_request[q].id() == e.released_items_id(
            q,
        ) && as_client_items(released_by_request[q]@) == Gate::given(g, q)
}

/// The facts of a trace that the gate asks for, for every request that `e` admitted.
#[verifier::opaque]
pub open spec fn trace_covers_admitted<S, W>(
    e: &Emitter<S, W>,
    g: &Gate,
    t: SessionTrace,
    seen: &DeviceRecordsSeen,
) -> bool {
    &&& t.opened == Gate::opened(g) && t.world == DeviceRecordsSeen::says(seen) && t.world.sid
        == Gate::session(g)
    &&& t.asked.submap_of(Gate::asked(g)) && release_claim(t) && claimed_by_any(t)
    &&& forall|q: ReqId| #[trigger]
        e.admitted().contains_key(q) ==> t.asked.contains_key(q) && client_may_have_read(
            t,
            q,
            e.sent_to(q),
        )
}

/// The gate `new` gave each client what `old` gave, and possibly more of what was sent to it. If
/// `only` names a request, no other client got more.
#[verifier::opaque]
pub open spec fn released_only_sent<S, W>(
    e: &Emitter<S, W>,
    old: &Gate,
    new: &Gate,
    only: Option<ReqId>,
) -> bool {
    &&& Gate::same_server(new, old) && Gate::asked(new) == Gate::asked(old)
    &&& forall|q: ReqId| #[trigger]
        Gate::given(new, q) == Gate::given(old, q) || Gate::given(old, q).is_prefix_of(
            Gate::given(new, q),
        ) && Gate::given(new, q).is_prefix_of(e.sent_to(q)) && e.admitted().contains_key(q) && (
        only matches Some(p) ==> p == q)
}

/// What the gate needs to give the client of `q` all of `sent`, when it already gave `given`:
/// `LetsOut` in the terms of the gate.
pub(crate) proof fn lemma_gate_may(
    g: &Gate,
    all: ShowingAll<'_>,
    q: ReqId,
    given: Seq<StreamItem>,
    sent: Seq<StreamItem>,
)
    requires
        all.session_trace@.opened == Gate::opened(g) && all.session_trace@.world
            == DeviceRecordsSeen::says(all.seen@) && all.session_trace@.world.sid == Gate::session(
            g,
        ),
        all.session_trace@.asked.contains_key(q) && all.session_trace@.asked.submap_of(
            Gate::asked(g),
        ) && release_claim(all.session_trace@) && claimed_by_any(all.session_trace@),
        client_may_have_read(all.session_trace@, q, as_client_items(sent)) && Gate::given(g, q)
            == as_client_items(given),
    ensures
        LetsOut::<StreamItem, ReleasedToken, Showing<'_>>::of(g, all.each(q)) == (TokenOwner {
            gate: Gate::id(g),
            req: q,
        }),
        LetsOut::<StreamItem, ReleasedToken, Showing<'_>>::gave(g, all.each(q), given),
        LetsOut::<StreamItem, ReleasedToken, Showing<'_>>::may(g, all.each(q), sent),
{
}

/// What `LetsOut` says it gave, in the terms of the gate.
pub(crate) proof fn lemma_gate_gave(g: &Gate, all: ShowingAll<'_>, q: ReqId, given: Seq<StreamItem>)
    requires
        LetsOut::<StreamItem, ReleasedToken, Showing<'_>>::gave(g, all.each(q), given),
    ensures
        Gate::given(g, q) == as_client_items(given),
{
}

} // verus!
