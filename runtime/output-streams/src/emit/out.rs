//! **What waits goes out through the gate** ([`Emitter::release_pending_items`]): all that one step
//! sent, or what one call sent for one request.
use super::*;
use crate::release::ShowingAll;
#[cfg(verus_keep_ghost)]
use crate::release::{
    as_client_items, released_items_match_gate, released_only_sent, lemma_gate_gave,
    lemma_gate_may, trace_covers_admitted, Showing,
};
#[cfg(verus_keep_ghost)]
use crate::handoff::output_queues::{
    booked, released_items_changed_only_for, has_released_items, kept_or_shown, picked,
    release_allowed, requests_with_pending, released_or_unchanged, LetsOutAll,
};
use crate::handoff::output_queues::WakerSink;
use coral_runtime_plugin::plugin::serving::seen::DeviceRecordsSeen;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::client_may_have_read;

verus! {

/// The request that `only` names, if it names one.
// verus-lint: allow(no-new-open-spec): the ghost form of an argument, which the contracts are written in
pub open spec fn named_request(only: Option<&ReqId>) -> Option<ReqId> {
    match only {
        Some(q) => Some(*q),
        None => None,
    }
}

impl<S, W> Emitter<S, W> {
    /// **Lets out what was kept back**, for request `only` or for all of them: each item by
    /// [`Gate::release_token`], in order, each client's under a lock of its own. The wakers of the
    /// clients that got something go to `wake`. `now`: what the session did; the facts about it are
    /// `Gate::release_token`'s own, and cover all that was sent. It waits for no client: `false`
    /// says that one was using its list at that moment, and what is for that client still waits.
    pub fn release_pending_items<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        only: Option<&ReqId>,
        gate: &mut Gate,
        released_by_request: &mut Tracked<Map<ReqId, ReleasedItems>>,
        now: (Ghost<SessionTrace>, Tracked<&DeviceRecordsSeen>),
        wake: &mut impl WakerSink<W>,
    ) -> (all: bool)
        requires
            old(self).inv(rule) && released_items_match_gate(
                old(self),
                old(gate),
                old(released_by_request)@,
            ) && trace_covers_admitted(old(self), old(gate), now.0@, now.1@),
        ensures
            final(self).inv(rule) && final(self).same_except_released(old(self))
                && released_items_match_gate(final(self), final(gate), final(released_by_request)@),
            released_only_sent(final(self), old(gate), final(gate), named_request(only)),
    {
        proof {
            self.lemma_out_wf(rule);
        }
        let place = match only {
            Some(q) => match self.out.queue_index_of(q) {
                Some(i) => Some(i),
                None => {
                    proof {
                        reveal(released_only_sent);
                    }
                    return true;
                },
            },
            None => None,
        };
        let ghost (e0, g0, d0) = (*self, *gate, released_by_request@);
        let all = ShowingAll { session_trace: now.0, seen: now.1 };
        proof {
            assert forall|i: int|
                #![trigger self.out@[i]]
                0 <= i < self.out@.len() && picked(place, i) && self.out@[i].pending.len()
                    > 0 implies booked(self.books@, self.items@, self.out@[i])
                && has_released_items(released_by_request@, self.out@[i]) && release_allowed(
                *gate,
                all,
                self.items@,
                self.out@[i],
                released_by_request@[self.out@[i].owner.req]@,
            ) by {
                self.lemma_may_show(rule, &*gate, released_by_request@, all, i);
            }
        }
        let ghost sents = self.items@;
        let done = self.out.release_all_pending(
            gate,
            &all,
            (Tracked(self.books.borrow()), Ghost(sents)),
            released_by_request,
            place,
            wake,
        );
        proof {
            self.lemma_let_out(
                rule,
                &e0,
                (&g0, &*gate),
                (d0, released_by_request@),
                all,
                place,
                named_request(only),
            );
        }
        done
    }

    /// `self` is `old`, except for what was let out since: all that it says of its requests is
    /// unchanged.
    pub closed spec fn same_except_released(&self, old: &Self) -> bool {
        *self == (Emitter { out: self.out, ..*old })
    }

    /// What `same_except_released` leaves as it was.
    pub proof fn lemma_same_except_released(a: &Self, b: &Self)
        requires
            b.same_except_released(a),
        ensures
            b.extends(a) && b.history() == a.history() && b.admitted() == a.admitted()
                && b.submitted() == a.submitted() && b.next_id() == a.next_id(),
            b.limit() == a.limit() && b.numbers() == a.numbers() && b.emitter_id() == a.emitter_id()
                && b.gate() == a.gate(),
            forall|q: ReqId| #[trigger] b.request_is_served(q) == a.request_is_served(q),
            forall|q: ReqId| #[trigger] b.reserved_places(q) == a.reserved_places(q),
            forall|q: ReqId| #[trigger] b.end_of(q) == a.end_of(q),
            forall|q: ReqId| #[trigger] b.sent_to(q) == a.sent_to(q),
            forall|q: ReqId| #[trigger] b.book_id_of(q) == a.book_id_of(q),
            forall|q: ReqId| #[trigger] b.released_items_id(q) == a.released_items_id(q),
    {
        reveal(Emitter::extends);
    }

    /// The output queues are in order.
    proof fn lemma_out_wf<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R)
        requires
            self.inv(rule),
        ensures
            self.out.wf(),
    {
        reveal(Emitter::inv);
        reveal(Emitter::out_ok);
    }

    /// What waits in output queue `i` may go out: its request's book and released items are there,
    /// and the trace tells its client all that was sent.
    proof fn lemma_may_show<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        g: &Gate,
        released_by_request: Map<ReqId, ReleasedItems>,
        all: ShowingAll<'_>,
        i: int,
    )
        requires
            self.inv(rule) && released_items_match_gate(self, g, released_by_request)
                && trace_covers_admitted(self, g, all.session_trace@, all.seen@),
            0 <= i < self.out@.len() && self.out@[i].pending.len() > 0,
        ensures
            booked(self.books@, self.items@, self.out@[i]) && has_released_items(
                released_by_request,
                self.out@[i],
            ),
            release_allowed(
                *g,
                all,
                self.items@,
                self.out@[i],
                released_by_request[self.out@[i].owner.req]@,
            ),
    {
        reveal(Emitter::inv);
        reveal(Emitter::out_ok);
        reveal(Emitter::book_ok);
        reveal(released_items_match_gate);
        reveal(trace_covers_admitted);
        let p = self.out@[i];
        let q = p.owner.req;
        assert(active(p) && self.place_ok(p));
        assert(self.admitted().contains_key(q) && self.book_ok(q)
            && released_by_request.contains_key(q));
        assert(self.sent_to(q) =~= as_client_items(self.items@[q]));
        lemma_gate_may(g, all, q, released_by_request[q]@, self.items@[q]);
    }

    /// After a call of `release_pending_items` the emitter is in order, the released items still
    /// match the gate, and the gate gave nobody anything but what was sent to them.
    proof fn lemma_let_out<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        old: &Self,
        g: (&Gate, &Gate),
        released_by_request: (Map<ReqId, ReleasedItems>, Map<ReqId, ReleasedItems>),
        all: ShowingAll<'_>,
        place: Option<usize>,
        only: Option<ReqId>,
    )
        requires
            old.inv(rule) && self.same_except_released(old) && self.out.wf()
                && released_items_match_gate(old, g.0, released_by_request.0),
            self.out@.len() == old.out@.len(),
            forall|i: int|
                0 <= i < old.out@.len() ==> kept_or_shown(
                    old.out@[i],
                    #[trigger] self.out@[i],
                    picked(place, i),
                ),
            LetsOutAll::<StreamItem, ReleasedToken, Showing<'_>>::only_those(
                g.1,
                g.0,
                requests_with_pending(old.out@, place),
            ),
            released_items_changed_only_for(
                released_by_request.0,
                released_by_request.1,
                requests_with_pending(old.out@, place),
            ),
            forall|i: int|
                #![trigger old.out@[i]]
                0 <= i < old.out@.len() && picked(place, i) && old.out@[i].pending.len() > 0 ==> {
                    let q = old.out@[i].owner.req;
                    &&& released_or_unchanged(
                        old.out@[i],
                        self.out@[i],
                        released_by_request.0[q],
                        released_by_request.1[q],
                    )
                    &&& release_allowed(
                        *g.1,
                        all,
                        old.items@,
                        old.out@[i],
                        released_by_request.1[q]@,
                    )
                },
            only matches Some(q) ==> place matches Some(i) && i < old.out@.len()
                && old.out@[i as int].owner.req == q,
        ensures
            self.inv(rule) && released_items_match_gate(self, g.1, released_by_request.1)
                && released_only_sent(self, g.0, g.1, only),
    {
        self.lemma_in_order(rule, old, place);
        Self::lemma_same_except_released(old, self);
        reveal(released_items_match_gate);
        reveal(released_only_sent);
        reveal(requests_with_pending);
        reveal(released_items_changed_only_for);
        let who = requests_with_pending(old.out@, place);
        assert forall|q: ReqId| #[trigger] who(q) implies as_client_items(released_by_request.1[q]@)
            == Gate::given(g.1, q) && old.admitted().contains_key(q) && (only matches Some(p) ==> p
            == q) && (Gate::given(g.1, q) == Gate::given(g.0, q) || Gate::given(
            g.0,
            q,
        ).is_prefix_of(Gate::given(g.1, q)) && Gate::given(g.1, q).is_prefix_of(
            self.sent_to(q),
        )) by {
            let i = choose|i: int|
                0 <= i < old.out@.len() && picked(place, i) && (
                #[trigger] old.out@[i]).pending.len() > 0 && old.out@[i].owner.req == q;
            let p = old.out@[i];
            reveal(Emitter::inv);
            reveal(Emitter::out_ok);
            assert(active(p) && old.place_ok(p));
            lemma_gate_gave(g.1, all, q, released_by_request.1[q]@);
            assert(released_by_request.0.contains_key(q));
            assert(self.sent_to(q) =~= as_client_items(old.items@[q]));
            assert(old.place_ok(p) && released_or_unchanged(
                p,
                self.out@[i],
                released_by_request.0[q],
                released_by_request.1[q],
            ));
            if released_by_request.1[q] != released_by_request.0[q] {
                assert(p.shown + p.pending == old.items@[q]);
                assert(as_client_items(p.shown) =~= as_client_items(p.shown + p.pending).take(
                    p.shown.len() as int,
                ));
            }
        }
        assert forall|q: ReqId| #[trigger]
            released_by_request.1.contains_key(q) implies released_by_request.1[q].id()
            == self.released_items_id(q) && as_client_items(released_by_request.1[q]@)
            == Gate::given(g.1, q) by {
            assert(released_by_request.0.contains_key(q));
        }
        assert forall|q: ReqId| #[trigger]
            released_by_request.1.contains_key(q) <==> self.admitted().contains_key(q) by {
            assert(released_by_request.1.dom().contains(q) == released_by_request.0.dom().contains(
                q,
            ));
            assert(released_by_request.0.contains_key(q) <==> old.admitted().contains_key(q));
        }
    }

    /// The emitter's own invariant after such a call: every output queue still accounts for all
    /// that was sent, and every request that is served has room for the places that it holds.
    proof fn lemma_in_order<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        old: &Self,
        place: Option<usize>,
    )
        requires
            old.inv(rule) && self.same_except_released(old) && self.out.wf() && self.out@.len()
                == old.out@.len(),
            forall|i: int|
                0 <= i < old.out@.len() ==> kept_or_shown(
                    old.out@[i],
                    #[trigger] self.out@[i],
                    picked(place, i),
                ),
        ensures
            self.inv(rule),
    {
        reveal(Emitter::inv);
        reveal(Emitter::out_ok);
        reveal(Emitter::book_ok);
        assert forall|i: int|
            0 <= i < self.out@.len() && active(#[trigger] self.out@[i]) implies self.place_ok(
            self.out@[i],
        ) by {
            let (a, b) = (old.out@[i], self.out@[i]);
            assert(kept_or_shown(a, b, picked(place, i)));
            assert(b.shown + b.pending =~= a.shown + a.pending);
            assert(active(a) && old.place_ok(a));
        }
        assert forall|k: u64| #[trigger]
            self.live_requests@.contains_key(k) implies self.delivery_state_ok(
            rule,
            ReqId(k),
            self.live_requests@[k],
        ) by {
            let delivery_state = old.live_requests@[k];
            assert(old.delivery_state_ok(rule, ReqId(k), delivery_state));
            assert(kept_or_shown(
                old.out@[delivery_state.place as int],
                self.out@[delivery_state.place as int],
                picked(place, delivery_state.place as int),
            ));
        }
        assert forall|q: ReqId| #[trigger] self.admitted@.contains_key(q) implies self.book_ok(
            q,
        ) by {
            assert(old.book_ok(q));
        }
    }
}

} // verus!
