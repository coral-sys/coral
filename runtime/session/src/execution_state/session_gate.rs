//! **The gate of a session, with the released items of each request** (`SessionGate`). The
//! session's owner keeps it beside the session.
//!
//! **One gate.** The owner makes it in `open` from the one seal of verified startup, which it uses
//! up, before the session is there. The session's emitter and its clients' queue take the gate's
//! names for good. No call gives the gate out or takes another.
//!
//! **Where a token is let out.** The session sends in the middle of a call, when nothing can be
//! said of it, and the queues keep what it sent. When the call has ended and the session holds
//! again, its owner has the claim (`CheckedExecution::serves`) and the world that was seen
//! (`CheckedExecution::world`), and can let items out. A call about one request
//! (`CheckedExecution::deliver`, `CheckedExecution::end_request`) lets that request's items out
//! before it returns. The tokens of a record that our server's loop judges by request slots wait
//! instead, and one call lets out all that waits (`CheckedExecution::deliver_tokens`). The loop
//! makes that call after the launch of the next record, so that no token keeps the devices waiting.
//! What a client cannot be given at that moment waits for the next such call. An end is an item
//! like any other. A session that stopped still has its claim, so the ends that a stop brings go
//! the same way.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
use coral_runtime_output_streams::release::ReleasedItems;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::release::{
    as_client_items, released_items_match_gate, released_only_sent, trace_covers_admitted,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StreamItem;
#[cfg(verus_keep_ghost)]
use super::grown::lemma_grew_same;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::named_request;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_output_streams::handoff::output_queues::WakerSink;
use coral_runtime_plugin::plugin::serving::gate::{Gate, ReleasedToClient};
use coral_runtime_plugin::plugin::serving::seal::OpenSeal;
use coral_runtime_plugin::plugin::serving::seen::DeviceRecordsSeen;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::{
    gate::lemma_prefix_may_have_been_read,
    stream::{names_of, TokenReader},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::Stream;
#[cfg(verus_keep_ghost)]
use super::clauses::delivery_right;
#[cfg(verus_keep_ghost)]
use super::released::trace_from;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{done_in, done_set};
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::claimed_by_any;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::client_may_have_read;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    groups::lemma_state,
    joins::lemma_joined_groups,
    world_seen::{lemma_world, lemma_world_fields, world_of},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seen::world_is;
use vstd::resource::Loc;

verus! {

/// **The gate is this session's**: what it was opened from and its session are those of the
/// session's trace, on the files that the gate names, and it was asked what the session's clients
/// asked. `Gate::release_token` asks all three of a trace.
// verus-lint: allow(no-new-open-spec): what ties a gate to its session, as its owner keeps it
pub open spec fn gate_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(g: &Gate, s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    let t = s.trace(Gate::opened(g).pins);
    Gate::opened(g) == t.opened && Gate::session(g) == t.world.sid && Gate::asked(g)
        == s.submitted()
}

/// **What the server claims of the token IDs that went out**, by the session's own trace as it is
/// now (`t`), and no other:
/// - it is of what the gate was opened from;
/// - its world is what this session's own handles and host rows hold, field by field, and nothing
///   beside it (`world_is`). A claim about a world that nobody saw would say nothing of the
///   devices, and a name alone (`trace`) would leave a reader free to think of one.
///   `CheckedExecution::claims` gives the witness beside it;
/// - its questions are those of the clients that were let in, all of them and no other. Of a client
///   that waits in the queue, or was refused, it says nothing;
/// - the release claim holds of it, also by every other measure of an acceptable result that fits
///   (`claimed_by_any`), and it tells what each client was given;
/// - the tokens that the session holds of its GPUs' communicators are those GPUs' own
///   (`tokens_held`).
#[verifier::opaque]
pub open spec fn claim_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(g: &Gate, s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    let t = s.trace(Gate::opened(g).pins);
    &&& t.opened == Gate::opened(g) && t.asked == Gate::asked(g)
    &&& world_is(t.world, Gate::session(g), s.devices(), s.host_rows())
    &&& release_claim(t) && claimed_by_any(t) && s.tokens_held()
    &&& forall|q: ReqId| #[trigger]
        Gate::given(g, q).len() > 0 ==> t.asked.contains_key(q) && client_may_have_read(
            t,
            q,
            Gate::given(g, q),
        )
}

/// **What the client of stream `x` read, that same trace tells as its own**, if `x` gives this
/// gate's tokens: it asked there what `x` says, and was told exactly this. It holds from the moment
/// that the client has its stream, also before it read anything.
// verus-lint: allow(no-new-open-spec): the same for one client, as a reader has to see it
pub open spec fn read_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(x: &Stream<W>, g: &Gate, s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    let t = s.trace(Gate::opened(g).pins);
    (x.gate(), x.asks()) == names_of(g) ==> t.asked.contains_key(x.req()) && t.asked[x.req()]
        == x.asked() && client_may_have_read(t, x.req(), x.read())
}

/// **What `read_right` says, for a note**, where the stream itself is not at hand: if `l` is of
/// gate `g`, the trace has the question that `l` notes, and tells that client the items that `l`
/// notes.
// verus-lint: allow(no-new-open-spec): what the claim says of one client, as `read_right`; whoever holds a note has to see it
pub open spec fn note_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(l: &ReleasedToClient, g: &Gate, s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    let t = s.trace(Gate::opened(g).pins);
    (l.gate(), l.asks()) == names_of(g) ==> t.asked.contains_key(l.req()) && t.asked[l.req()]
        == l.asked() && client_may_have_read(t, l.req(), l.items())
}

/// `new` is the gate `old` after it gave the client of `q` more items, or none, and gave nothing to
/// anybody else.
#[verifier::opaque]
pub open spec fn released_only_to(new: &Gate, old: &Gate, q: ReqId) -> bool {
    &&& Gate::same_server(new, old) && Gate::given(old, q).is_prefix_of(Gate::given(new, q))
    &&& forall|p: ReqId| p != q ==> #[trigger] Gate::given(new, p) == Gate::given(old, p)
}

/// `new` is a later state of the gate `old`, which took back nothing that it gave.
#[verifier::opaque]
pub open spec fn released_extends(new: &Gate, old: &Gate) -> bool {
    Gate::same_server(new, old) && forall|p: ReqId|
        Gate::given(old, p).is_prefix_of(#[trigger] Gate::given(new, p))
}

/// **The session's gate and the released items of its requests.** No `Clone`.
pub(super) struct SessionGate {
    /// The server's one gate.
    pub(super) gate: Gate,
    /// The released items of each request that was let in. They take no memory at run time.
    pub(super) by: Tracked<Map<ReqId, ReleasedItems>>,
}

impl SessionGate {
    /// The gate.
    pub(super) open spec fn gate(&self) -> Gate {
        self.gate
    }

    /// The session's emitter made the released items, those of each request that it let in, and
    /// they say what the gate gave (`released_items_match_gate`). Its lists give this gate's
    /// tokens, and the gate was asked what its clients asked.
    pub(super) open spec fn items_match<
        'a,
        P: PageReusePolicy,
        L: SessionLibrary,
        R: StepRule<L::Ops>,
        F: CheckpointFormat,
        B: Backend,
        K: HostKernel<B>,
        W,
    >(&self, s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
        let e = s.delivery.emitter();
        &&& released_items_match_gate(&e, &self.gate, self.by@) && Gate::asked(&self.gate)
            == s.submitted()
        &&& s.intake.gate() == names_of(&self.gate) && e.gate() == Gate::id(
            &self.gate,
        )
        // What went out is a prefix of what was sent.
        &&& forall|q: ReqId| #[trigger]
            Gate::given(&self.gate, q).len() > 0 ==> Gate::asked(&self.gate).contains_key(q)
                && Gate::given(&self.gate, q).is_prefix_of(e.sent_to(q))
    }

    /// **What each client was given is told by the session's trace**, which tells all that was
    /// sent.
    pub(super) proof fn lemma_claims<
        'a,
        P: PageReusePolicy,
        L: SessionLibrary,
        R: StepRule<L::Ops>,
        F: CheckpointFormat,
        B: Backend,
        K: HostKernel<B>,
        W,
    >(&self, s: ExecutionState<'a, P, L, R, F, B, K, W>)
        requires
            self.fit(s) && s.holds() && release_claim(s.trace(Gate::opened(&self.gate).pins))
                && claimed_by_any(s.trace(Gate::opened(&self.gate).pins)),
        ensures
            claim_right(&self.gate, s),
    {
        reveal(claim_right);
        let pins = Gate::opened(&self.gate).pins;
        s.lemma_asked_all(pins);
        s.lemma_trace_world(pins);
        let (p, d) = (s.path.view(), s.path.startup().served().d());
        assert(path_state(p, d)) by {
            reveal(ExecutionState::state_holds);
        }
        lemma_state(p, d);
        lemma_joined_groups(d, p.sides.devices(), p.comms);
        assert forall|q: ReqId| #[trigger] Gate::given(&self.gate, q).len() > 0 implies s.trace(
            pins,
        ).asked.contains_key(q) && client_may_have_read(
            s.trace(pins),
            q,
            Gate::given(&self.gate, q),
        ) by {
            assert(s.submitted().contains_key(q));
            s.lemma_sent_traced(pins, q);
            lemma_prefix_may_have_been_read(
                s.trace(pins),
                q,
                Gate::given(&self.gate, q),
                s.delivery.emitter().sent_to(q),
            );
        }
    }

    /// **The gate and the released items are session `s`'s**, and the gate is of its startup.
    pub(super) open spec fn fit<
        'a,
        P: PageReusePolicy,
        L: SessionLibrary,
        R: StepRule<L::Ops>,
        F: CheckpointFormat,
        B: Backend,
        K: HostKernel<B>,
        W,
    >(&self, s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
        self.items_match(s) && gate_right(&self.gate, s)
    }

    /// **Keeps the released items of request `q`**, which was just let in. `was`: what there was
    /// before it was asked. `before` and `s`: the session before and after.
    pub(super) fn keep<
        'a,
        P: PageReusePolicy,
        L: SessionLibrary,
        R: StepRule<L::Ops>,
        F: CheckpointFormat,
        B: Backend,
        K: HostKernel<B>,
        W,
    >(
        &mut self,
        released_items: Tracked<ReleasedItems>,
        Ghost(q): Ghost<ReqId>,
        Ghost(was): Ghost<Self>,
        Ghost(before): Ghost<ExecutionState<'a, P, L, R, F, B, K, W>>,
        Ghost(s): Ghost<ExecutionState<'a, P, L, R, F, B, K, W>>,
    )
        requires
            was.items_match(before) && old(self).by == was.by && Gate::same_server(
                &old(self).gate,
                &was.gate,
            ),
            forall|p: ReqId| #[trigger]
                Gate::given(&old(self).gate, p) == Gate::given(&was.gate, p),
            Gate::asked(&old(self).gate) == s.submitted(),
            s.delivery.emitter().extends(&before.delivery.emitter()) && s.intake.gate()
                == before.intake.gate(),
            !before.submitted().contains_key(q) && s.delivery.emitter().admitted().dom()
                == before.delivery.emitter().admitted().dom().insert(q),
            released_items@.id() == s.delivery.emitter().released_items_id(q) && released_items@@
                == Seq::<StreamItem>::empty(),
        ensures
            final(self).items_match(s) && final(self).gate == old(self).gate,
    {
        let ghost by0 = self.by@;
        proof {
            self.by.borrow_mut().tracked_insert(q, released_items.get());
            let (e0, e1) = (before.delivery.emitter(), s.delivery.emitter());
            Emitter::lemma_extends_next(&e0, &e1);
            Emitter::lemma_extends_admitted(&e0, &e1);
            Emitter::lemma_released_items_ids_kept(&e0, &e1);
            reveal(released_items_match_gate);
            e0.lemma_submitted(q);
            assert(Gate::given(&was.gate, q).len() == 0);
            assert(as_client_items(Seq::<StreamItem>::empty()) =~= Gate::given(&self.gate, q));
            assert forall|p: ReqId| #[trigger]
                self.by@.contains_key(p) <==> e1.admitted().contains_key(p) by {
                assert(by0.contains_key(p) <==> e0.admitted().contains_key(p));
                assert(e1.admitted().dom().contains(p) <==> e0.admitted().dom().insert(q).contains(
                    p,
                ));
            }
            assert forall|p: ReqId| #[trigger] self.by@.contains_key(p) implies self.by@[p].id()
                == e1.released_items_id(p) && as_client_items(self.by@[p]@) == Gate::given(
                &self.gate,
                p,
            ) by {
                if p != q {
                    assert(by0.contains_key(p) && e0.admitted().contains_key(p));
                }
            }
            assert forall|p: ReqId| #[trigger]
                Gate::given(&self.gate, p).len() > 0 implies Gate::asked(&self.gate).contains_key(p)
                && Gate::given(&self.gate, p).is_prefix_of(e1.sent_to(p)) by {
                assert(Gate::given(&was.gate, p).len() > 0);
                e0.lemma_submitted(p);
                e1.lemma_submitted(p);
                Emitter::lemma_sent_grows(&e0, &e1, p);
                lemma_starts(Gate::given(&self.gate, p), e0.sent_to(p), e1.sent_to(p));
            }
        }
    }

    /// The gate of the verified startup that `seal` is of, before any client asked.
    pub(super) fn new(Tracked(seal): Tracked<OpenSeal>) -> (d: Self)
        ensures
            Gate::opened(&d.gate()) == OpenSeal::says(&seal) && Gate::session(&d.gate())
                == OpenSeal::session(&seal),
            d.none_yet(),
    {
        SessionGate { gate: Gate::new(Tracked(seal)), by: Tracked(Map::tracked_empty()) }
    }

    /// No client asked.
    pub(super) open spec fn none_yet(&self) -> bool {
        &&& self.by@ == Map::<ReqId, ReleasedItems>::empty() && Gate::asked(&self.gate) == Map::<
            ReqId,
            coral_spec::serving::request::ReqInput,
        >::empty()
        &&& forall|q: ReqId| (#[trigger] Gate::given(&self.gate, q)).len() == 0
    }

    /// The names that the session's queues take.
    pub(super) fn names(&self) -> (n: Ghost<(Loc, Loc)>)
        ensures
            n@ == names_of(&self.gate()),
    {
        Ghost(names_of(&self.gate))
    }
}

/// A prefix of a prefix is a prefix.
proof fn lemma_starts<A>(a: Seq<A>, b: Seq<A>, c: Seq<A>)
    requires
        a.is_prefix_of(b) && b.is_prefix_of(c),
    ensures
        a.is_prefix_of(c),
{
    assert forall|i: int| 0 <= i < a.len() implies a[i] == c[i] by {
        assert(a[i] == b[i]);
    }
}

/// **Before any client asked, the gate and the released items are those of a session that was just
/// opened** and whose queues took this gate's names.
pub(super) proof fn lemma_items_match_first<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(d: &SessionGate, s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        d.none_yet() && s.holds() && s.submitted() == Map::<
            ReqId,
            coral_spec::serving::request::ReqInput,
        >::empty(),
        s.intake.gate() == names_of(&d.gate) && s.delivery.emitter().gate() == Gate::id(&d.gate),
    ensures
        d.items_match(s),
{
    reveal(released_items_match_gate);
    let e = s.delivery.emitter();
    assert forall|q: ReqId| #[trigger] d.by@.contains_key(q) <==> e.admitted().contains_key(q) by {
        e.lemma_submitted(q);
    }
}

/// **They remain those of the session when it goes on** and lets nobody in.
pub(super) proof fn lemma_items_match_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    d: &SessionGate,
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
)
    requires
        d.items_match(old),
        old.holds() && s.holds() && s.grew(&old) && s.submitted() == old.submitted(),
    ensures
        d.items_match(s),
{
    let (e0, e1) = (old.delivery.emitter(), s.delivery.emitter());
    Emitter::lemma_extends_next(&e0, &e1);
    Emitter::lemma_extends_admitted(&e0, &e1);
    let (w0, w1) = (old.lemma_a_run(), s.lemma_a_run());
    old.lemma_emit_holds(w0);
    s.lemma_emit_holds(w1);
    Emitter::lemma_released_items_ids_kept(&e0, &e1);
    reveal(released_items_match_gate);
    assert forall|q: ReqId| #[trigger] d.by@.contains_key(q) <==> e1.admitted().contains_key(q) by {
        e0.lemma_submitted(q);
        e1.lemma_submitted(q);
    }
    assert forall|q: ReqId| #[trigger] d.by@.contains_key(q) implies d.by@[q].id()
        == e1.released_items_id(q) by {
        assert(e0.admitted().contains_key(q));
    }
    assert forall|q: ReqId| #[trigger] Gate::given(&d.gate, q).len() > 0 implies Gate::given(
        &d.gate,
        q,
    ).is_prefix_of(e1.sent_to(q)) by {
        e0.lemma_submitted(q);
        Emitter::lemma_sent_grows(&e0, &e1, q);
        lemma_starts(Gate::given(&d.gate, q), e0.sent_to(q), e1.sent_to(q));
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// The emitter keeps its invariant, whatever run `w` is, and its history is the session's.
    pub(super) proof fn lemma_emit_holds(&self, w: Served)
        requires
            self.run_holds(w),
        ensures
            self.delivery.emitter().inv(&self.handle.rule()) && self.delivery.emitter().history()
                == self.delivery.history(),
    {
        reveal(ExecutionState::run_holds);
        reveal(delivery_right);
        self.delivery.lemma_emit::<L::Ops, R>(
            &self.handle.outputs(),
            &self.handle.rule(),
            self.handle.steps().schema(),
            self.stitched(w),
        );
    }

    /// **The trace's world is what this session's handles and host rows hold.**
    pub(super) proof fn lemma_trace_world(&self, pins: PinnedFiles)
        requires
            self.holds(),
        ensures
            world_is(
                self.trace(pins).world,
                self.trace(pins).world.sid,
                self.devices(),
                self.host_rows(),
            ),
    {
        let (p, d) = (self.path.view(), self.path.startup().served().d());
        assert(path_state(p, d)) by {
            reveal(ExecutionState::state_holds);
        }
        lemma_state(p, d);
        lemma_world(p.sides);
        self.lemma_trace_from(pins);
        reveal(trace_from);
        lemma_world_fields(p.sides);
        assert(self.trace(pins).world == world_of(p.sides));
    }

    /// The trace has the question of every client that was let in, and no other.
    proof fn lemma_asked_all(&self, pins: PinnedFiles)
        ensures
            self.trace(pins).asked == self.submitted(),
    {
        self.lemma_trace_from(pins);
        reveal(trace_from);
    }

    /// What was sent to `q` is what the trace says that its client was told, and `q` is one of the
    /// clients that asked.
    proof fn lemma_sent_traced(&self, pins: PinnedFiles, q: ReqId)
        requires
            self.holds() && self.submitted().contains_key(q),
        ensures
            self.trace(pins).asked == self.submitted(),
            client_may_have_read(self.trace(pins), q, self.delivery.emitter().sent_to(q)),
    {
        let w = self.lemma_a_run();
        self.lemma_emit_holds(w);
        self.lemma_trace_from(pins);
        reveal(trace_from);
        let e = self.delivery.emitter();
        e.lemma_submitted(q);
        assert(done_set(e.history()).contains(q) == done_in(e.history(), q));
        e.lemma_sent_is_client_output::<L::Ops, R>(&self.handle.rule(), self.trace(pins), q);
    }

    /// The session is `old`, except for what was let out since. Nothing that a call promises speaks
    /// of that.
    pub(super) open spec fn same_except_released(&self, old: &Self) -> bool {
        *self == (ExecutionState { delivery: self.delivery, ..*old })
            && self.delivery.same_except_released(&old.delivery)
    }

    /// **Letting items out leaves the session whole**, and it is a later state of the same session.
    proof fn lemma_released_holds(&self, old: &Self)
        requires
            old.holds() && self.same_except_released(old),
            forall|w: Served|
                delivery_right(old.delivery, old.handle, w) ==> #[trigger] delivery_right(
                    self.delivery,
                    self.handle,
                    w,
                ),
        ensures
            self.holds() && self.grew(old),
    {
        let (e0, e1) = (old.delivery.emitter(), self.delivery.emitter());
        coral_runtime_execution::session::control::deliver::Delivery::lemma_same_except_released(
            &old.delivery,
            &self.delivery,
        );
        Emitter::lemma_same_except_released(&e0, &e1);
        coral_runtime_execution::session::control::deliver::places::lemma_same_places(e0, e1);
        lemma_grew_same(*old);
        assert(self.grew(old));
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::run_holds);
        reveal(ExecutionState::is_run);
        reveal(begun_right);
        reveal(ends_right);
        reveal(queue_right);
        reveal(places_right);
        reveal(requests_admitted);
        assert(self.state_holds());
        let w0 = choose|w: Served| #[trigger] old.is_run(w);
        assert(self.is_run(w0));
        assert forall|w: Served| #[trigger] self.is_run(w) implies self.run_holds(w) by {
            assert(old.is_run(w) && old.run_holds(w));
            assert(self.stitched(w) == old.stitched(w));
            assert(delivery_right(self.delivery, self.handle, self.stitched(w)));
        }
    }

    /// **Lets out what was sent and waits**, for request `only` or for all of them, through the
    /// gate, and says whether nothing waits any more (`Emitter::release_pending_items`). It is only
    /// for a session that holds, whose claim is at hand. `pins`: the files that the gate names.
    /// `wake` gets the clients to wake.
    pub(super) fn let_out(
        &mut self,
        d: &mut SessionGate,
        only: Option<&ReqId>,
        Ghost(pins): Ghost<PinnedFiles>,
        Tracked(seen): Tracked<&DeviceRecordsSeen>,
        wake: &mut impl WakerSink<W>,
    ) -> (all: bool)
        requires
            old(self).holds() && old(d).fit(*old(self)),
            pins == Gate::opened(&old(d).gate()).pins,
            release_claim(old(self).trace(pins)) && claimed_by_any(old(self).trace(pins)),
            DeviceRecordsSeen::says(seen) == old(self).trace(pins).world,
        ensures
            final(self).holds() && final(self).same_except_released(old(self)) && final(self).grew(
                old(self),
            ),
            final(d).items_match(*final(self)) && Gate::same_server(
                &final(d).gate(),
                &old(d).gate(),
            ),
            forall|p: ReqId|
                Gate::given(&old(d).gate(), p).is_prefix_of(
                    #[trigger] Gate::given(&final(d).gate(), p),
                ),
            only matches Some(q) ==> forall|p: ReqId|
                p != *q ==> #[trigger] Gate::given(&final(d).gate(), p) == Gate::given(
                    &old(d).gate(),
                    p,
                ),
    {
        let ghost (s0, d0, t) = (*self, *d, self.trace(pins));
        let ghost w = self.lemma_a_run();
        proof {
            self.lemma_emit_holds(w);
            assert(delivery_right(self.delivery, self.handle, self.stitched(w))) by {
                reveal(ExecutionState::run_holds);
            }
            reveal(delivery_right);
            assert(trace_covers_admitted(&self.delivery.emitter(), &d.gate, t, seen)) by {
                reveal(trace_covers_admitted);
                self.lemma_asked_all(pins);
                assert forall|q: ReqId| #[trigger]
                    self.delivery.emitter().admitted().contains_key(q) implies t.asked.contains_key(
                    q,
                ) && client_may_have_read(t, q, self.delivery.emitter().sent_to(q)) by {
                    self.delivery.emitter().lemma_submitted(q);
                    self.lemma_sent_traced(pins, q);
                }
            }
        }
        let ghost g = self.handle.steps().schema();
        let all = self.delivery.let_out::<L::Ops, R>(
            &self.handle,
            only,
            &mut d.gate,
            &mut d.by,
            (Ghost(t), Tracked(seen), Ghost((g, s0.stitched(w)))),
            wake,
        );
        proof {
            assert forall|w2: Served|
                delivery_right(s0.delivery, s0.handle, w2) implies #[trigger] delivery_right(
                self.delivery,
                self.handle,
                w2,
            ) by {
                coral_runtime_execution::session::control::deliver::Delivery::lemma_same_except_released_inv::<
                    L::Ops,
                    R,
                >(&s0.delivery, &self.delivery, &self.handle.outputs(), &self.handle.rule(), g, w2);
            }
            self.lemma_released_holds(&s0);
            let (e0, e1) = (s0.delivery.emitter(), self.delivery.emitter());
            coral_runtime_execution::session::control::deliver::Delivery::lemma_same_except_released(
            &s0.delivery, &self.delivery);
            Emitter::lemma_same_except_released(&e0, &e1);
            reveal(released_only_sent);
            assert(e1.gate() == Gate::id(&d.gate)) by {
                reveal(released_items_match_gate);
            }
            assert forall|q: ReqId| #[trigger]
                Gate::given(&d.gate, q).len() > 0 implies Gate::asked(&d.gate).contains_key(q)
                && Gate::given(&d.gate, q).is_prefix_of(e1.sent_to(q)) by {
                if Gate::given(&d0.gate, q).len() == 0 {
                    reveal(released_items_match_gate);
                    e1.lemma_submitted(q);
                    assert(e0.sent_to(q) == e1.sent_to(q));
                }
            }
        }
        all
    }
}

} // verus!
