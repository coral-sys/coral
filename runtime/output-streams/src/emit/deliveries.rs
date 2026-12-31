//! **One delivery**: a chunk made ready, pushed onto the request's queue and noted in the history,
//! or the request ended.
#[cfg(verus_keep_ghost)]
use crate::stream::{all_chunks, chunk_views, lemma_all_chunks_push, lemma_chunk_views_push};
#[cfg(verus_keep_ghost)]
use super::{items_ok, lemma_items_grow, prepare_delivery};
#[cfg(verus_keep_ghost)]
use super::history::{has_delivery, lemma_no_delivery, lemma_none, lemma_push};
#[cfg(verus_keep_ghost)]
use super::prepare_delivery::{Prepared, candidates_ok, first_ok, shape_of};
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::step_rule::StepRule;
use coral_spec::model::graph::StepId;
use coral_spec::serving::request::{ReqId, Served};
use crate::handoff::ReaderState;
use super::{Emitter, RequestDeliveryState, PushOutcome};
use super::handover::DeliveryOutcome;
use super::prepare_delivery::{end_for, prepare};
use vstd::prelude::*;

verus! {

impl<S, W> Emitter<S, W> {
    /// Appends entry `s` of request `q`, whose delivery state is out of the table; every other
    /// delivery state and book stays right.
    pub(super) fn append<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        q: ReqId,
        s: Ghost<Delivered<S>>,
    )
        requires
            old(self).holds_except(rule, q),
            s@.req == q,
        ensures
            final(self).holds_except(rule, q),
            final(self).history() == old(self).history().push(s@),
            final(self).admitted() == old(self).admitted(),
            final(self).extends(old(self)),
            final(self).live_requests@ == old(self).live_requests@,
            final(self).items@ == old(self).items@,
            final(self).books@ == old(self).books@,
            final(self).ends@ == old(self).ends@,
            final(self).qcap == old(self).qcap,
            final(self).out == old(self).out && final(self).released_items_ids == old(
                self,
            ).released_items_ids,
            final(self).cap == old(self).cap,
            final(self).next == old(self).next,
    {
        reveal(Emitter::extends);
        reveal(Emitter::holds_except);
        reveal(Emitter::book_ok);
        let ghost old_self = *self;
        let ghost h = self.history@;
        self.history = Ghost(h.push(s@));
        proof {
            self.lemma_out_same(&old_self);
            assert forall|k: u64| #[trigger]
                self.live_requests@.contains_key(k) implies self.delivery_state_ok(
                rule,
                ReqId(k),
                self.live_requests@[k],
            ) by {
                assert(old_self.delivery_state_ok(rule, ReqId(k), old_self.live_requests@[k]));
                lemma_push(h, s@, ReqId(k));
            }
            assert forall|p: ReqId| #[trigger]
                self.admitted@.contains_key(p) && p != q implies self.book_ok(p) by {
                assert(old_self.book_ok(p));
                lemma_log_push(h, s@, p);
                lemma_done_push(h, s@, p);
            }
            assert forall|i: int| 0 <= i < self.history@.len() implies self.admitted@.contains_key(
                (#[trigger] self.history@[i]).req,
            ) by {
                if i < h.len() {
                    assert(self.history@[i] == h[i]);
                }
            }
        }
    }

    /// **Pushes `chunk`**, if any, onto request `q`'s queue, using one of the places that its
    /// delivery state `delivery_state` (out of the table) holds. If the reader left, nothing is
    /// pushed and `q` ends as `Cancelled`.
    pub(super) fn push_chunk<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        q: ReqId,
        delivery_state: Box<RequestDeliveryState<S>>,
        chunk: Option<Chunk>,
    ) -> (r: PushOutcome<S>)
        requires
            old(self).holds_except(rule, q),
            old(self).has_open_output_queue(q, delivery_state.place, delivery_state.held),
            delivery_state.held >= 1,
            items_ok(old(self).items@[q], log_of(sent(old(self).history@), q), None),
            !done_in(old(self).history@, q),
        ensures
            final(self).history() == old(self).history(),
            final(self).admitted() == old(self).admitted(),
            final(self).extends(old(self)),
            match r {
                Ok(row2) => {
                    &&& final(self).holds_except(rule, q)
                    &&& final(self).live_requests@ == old(self).live_requests@
                    &&& final(self).ends@ == old(self).ends@
                    &&& final(self).qcap == old(self).qcap
                    &&& row2.request == delivery_state.request && row2.read == delivery_state.read
                        && row2.kept == delivery_state.kept && row2.most == delivery_state.most
                        && row2.seed == delivery_state.seed && row2.delivered_steps
                        == delivery_state.delivered_steps
                    &&& row2.started == delivery_state.started && row2.decode_state
                        == delivery_state.decode_state && row2.held == delivery_state.held - 1
                    &&& final(self).has_open_output_queue(q, row2.place, row2.held)
                    &&& all_chunks(final(self).items@[q])
                    &&& chunk_views(final(self).items@[q]) == match chunk {
                        Some(c) => chunk_views(old(self).items@[q]).push(c@),
                        None => chunk_views(old(self).items@[q]),
                    }
                },
                Err(left) => {
                    &&& final(self).inv(rule)
                    &&& final(self).live_requests@ == old(self).live_requests@
                    &&& !final(self).request_is_served(q)
                    &&& final(self).end_of(q) == Some(
                        if left {
                            End::Cancelled
                        } else {
                            End::Fault
                        },
                    )
                },
            },
    {
        reveal(Emitter::extends);
        reveal(Emitter::holds_except);
        reveal(Emitter::book_ok);
        let mut delivery_state = delivery_state;
        delivery_state.held -= 1;
        match chunk {
            None => Ok(delivery_state),
            Some(ch) => {
                // Its client left: nobody gets this chunk, so it is not logged, and the request
                // ends.
                if !matches!(self.out.noted_reader_state(delivery_state.place), ReaderState::StillReading) {
                    self.retire(rule, ReqId(q.0), *delivery_state, End::Cancelled);
                    return Err(true);
                }
                let item = StreamItem::Chunk(ch);
                let ghost gi = item;
                let ghost e0 = *self;
                proof {
                    e0.lemma_place_of(delivery_state.place);
                }
                let m = self.mark(ReqId(q.0), Ghost(gi));
                self.out.push(delivery_state.place, item, m);
                proof {
                    let s0 = self.items@[q];
                    lemma_chunk_views_push(s0, gi);
                    lemma_all_chunks_push(s0, gi);
                    lemma_items_grow(self.items@, q, gi);
                    self.items = Ghost(self.items@.insert(q, s0.push(gi)));
                    self.lemma_place_pushed(&e0, delivery_state.place, gi);
                    assert forall|k: u64| #[trigger]
                        self.live_requests@.contains_key(k) implies self.delivery_state_ok(
                        rule,
                        ReqId(k),
                        self.live_requests@[k],
                    ) by {
                        assert(e0.delivery_state_ok(rule, ReqId(k), e0.live_requests@[k]));
                        assert(k != q.0);
                    }
                    assert forall|p: ReqId| #[trigger]
                        self.admitted@.contains_key(p) && p != q implies self.book_ok(p) by {
                        assert(e0.book_ok(p));
                    }
                }
                Ok(delivery_state)
            },
        }
    }

    /// **Appends entry `s`** of request `q`, whose delivery state `delivery_state` (out of the
    /// table) already pushed `s`'s chunk. Then `q` goes on, with its delivery state back in the
    /// table and `n` more steps counted, or, with `end`, ends for that reason.
    pub(super) fn settle<O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        q: ReqId,
        delivery_state: Box<RequestDeliveryState<S>>,
        s: Ghost<Delivered<S>>,
        n: u64,
        end: Option<End>,
    )
        requires
            old(self).holds_except(rule, q),
            s@.req == q,
            old(self).has_open_output_queue(q, delivery_state.place, delivery_state.held),
            delivery_state.request.den() == old(self).admitted@[q].input,
            delivery_state.seed == old(self).admitted@[q].resolved_seed,
            delivery_state.read matches Some(x) ==> rule.read_ok(delivery_state.request.den(), x),
            delivery_state.kept.right::<O, R>(
                *rule,
                delivery_state.request.den(),
                delivery_state.seed,
            ),
            delivery_state.most == rule.max_steps(delivery_state.request.den()),
            rule.admits_ok(delivery_state.request.den()),
            rule.max_steps(delivery_state.request.den()) + rule.width() - 1 <= old(self).limit(),
            delivery_state.delivered_steps + n <= u64::MAX,
            (delivery_state.delivered_steps + n) as nat == delivered_steps(
                old(self).history@.push(s@),
                q,
            ),
            has_delivery(old(self).history@.push(s@), q),
            state_after(old(self).history@.push(s@), q) == Some(delivery_state.decode_state),
            ended(old(self).history@.push(s@), q) == end is Some,
            items_ok(old(self).items@[q], log_of(sent(old(self).history@.push(s@)), q), None),
            !done_in(old(self).history@, q),
            (end matches Some(e) && e is Done) == s@.cut.ending.done(),
        ensures
            final(self).inv(rule),
            final(self).history() == old(self).history().push(s@),
            final(self).admitted() == old(self).admitted(),
            final(self).extends(old(self)),
            final(self).request_is_served(q) == (end is None),
            final(self).live_requests@.remove(q.0) == old(self).live_requests@,
            end is None ==> final(self).reserved_places(q) == delivery_state.held as nat,
            end matches Some(e) ==> final(self).end_of(q) == Some(e),
    {
        reveal(Emitter::holds_except);
        let ghost e0 = *self;
        proof {
            lemma_done_push(e0.history@, s@, q);
        }
        self.append(rule, ReqId(q.0), s);
        let ghost e1 = *self;
        proof {
            Self::lemma_extends_next(&e0, &e1);
        }
        let mut delivery_state = delivery_state;
        delivery_state.delivered_steps += n;
        delivery_state.started = true;
        if let Some(e) = end {
            self.retire(rule, ReqId(q.0), *delivery_state, e);
            proof {
                Self::lemma_extends_trans(&e0, &e1, &*self);
                assert(self.live_requests@.remove(q.0) =~= e0.live_requests@);
            }
        } else {
            self.put_back(rule, ReqId(q.0), delivery_state);
            proof {
                Self::lemma_extends_trans(&e0, &e1, &*self);
                assert(self.live_requests@.remove(q.0) =~= e0.live_requests@);
            }
        }
    }

    /// **Ends request `q`** with `why` (the client left; the engine shuts down; the request cannot
    /// be served), if it is still served. Nothing is logged. Never `Done`: only the rule's cut ends
    /// a request so.
    pub fn end<O: OpList, R: StepRule<O, ReqState = S>>(&mut self, rule: &R, q: &ReqId, why: End)
        requires
            old(self).inv(rule),
            !(why is Done),
        ensures
            final(self).inv(rule),
            final(self).extends(old(self)),
            final(self).history() == old(self).history(),
            final(self).admitted() == old(self).admitted(),
            !final(self).request_is_served(*q),
            old(self).request_is_served(*q) ==> final(self).end_of(*q) == Some(why),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(self).request_is_served(p) == old(
                    self,
                ).request_is_served(p),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(self).reserved_places(p) == old(self).reserved_places(
                    p,
                ),
    {
        let ghost e0 = *self;
        match self.take(rule, ReqId(q.0)) {
            None => {},
            Some(delivery_state) => {
                let ghost e1 = *self;
                self.retire(rule, ReqId(q.0), *delivery_state, why);
                proof {
                    Self::lemma_extends_trans(&e0, &e1, &*self);
                }
            },
        }
    }

    /// **Delivers one record's candidates for one request**, `c.req`: the rule's `commit`, the gate
    /// and the rule's `cut` prepare it, the chunk is pushed, and only then is the entry appended.
    /// `w` is what the session's requests were served with; the candidates' facts are the caller's
    /// (`candidates_ok`).
    pub fn deliver<'a, O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        c: Candidates<'a>,
        Ghost(record): Ghost<nat>,
        Ghost(w): Ghost<Served>,
    ) -> (out: DeliveryOutcome<'a, S>)
        requires
            old(self).inv(rule),
            old(self).invocations_only_admitted(w.m),
            rule.log_ok(w, old(self).history()),
            steps_owned(w.m, old(self).history()),
            candidates_ok(rule, w, old(self).history(), record, c@),
        ensures
            final(self).inv(rule),
            final(self).extends(old(self)),
            final(self).admitted() == old(self).admitted(),
            rule.log_ok(w, final(self).history()),
            steps_owned(w.m, final(self).history()),
            old(self).request_is_served(c@.req) && old(self).reserved_places(c@.req) >= 1
                && has_delivery(old(self).history(), c@.req) ==> !(out is Wait),
            forall|p: ReqId|
                p != c@.req ==> #[trigger] final(self).request_is_served(p) == old(
                    self,
                ).request_is_served(p),
            final(self).request_is_served(c@.req) ==> old(self).request_is_served(c@.req),
            !old(self).request_is_served(c@.req) ==> out is RequestNotServed,
            forall|p: ReqId|
                p != c@.req ==> #[trigger] final(self).reserved_places(p) == old(
                    self,
                ).reserved_places(p),
            match out {
                DeliveryOutcome::OutputDelivered {
                    commit,
                    entry,
                    end: ended,
                    gated_candidates: kept,
                    next_branches: next,
                    ..
                } => {
                    &&& commit@ == entry@.commit
                    &&& entry@.req == c@.req
                    &&& final(self).history() == old(self).history().push(entry@)
                    &&& delivered(shape_of(rule), w, old(self).history(), entry@)
                    &&& final(self).request_is_served(c@.req) == (ended is None)
                    &&& (ended is Some) == (entry@.cut.ending.ends() || entry@.stopped())
                    &&& ended is Some ==> final(self).end_of(c@.req) == ended
                    &&& ended is Some ==> ended == Some(
                        if !entry@.cut.ending.done() {
                            End::Fault
                        } else {
                            End::Done
                        },
                    )
                    &&& ended is None ==> final(self).reserved_places(c@.req) + 1 == old(
                        self,
                    ).reserved_places(c@.req)
                    &&& entry@.judged matches Some(x) && x.c == c@ && x.through == kept@
                        && x.advance.next == next@
                },
                DeliveryOutcome::Wait(back) => back == Some(c) && final(self).history() == old(
                    self,
                ).history() && final(self).request_is_served(c@.req) == old(self).request_is_served(
                    c@.req,
                ),
                DeliveryOutcome::RequestNotServed => !old(self).request_is_served(c@.req)
                    && final(self).history() == old(self).history(),
                DeliveryOutcome::Left => final(self).history() == old(self).history()
                    && !final(self).request_is_served(c@.req) && final(self).end_of(c@.req) == Some(
                    End::Cancelled,
                ),
                DeliveryOutcome::RequestFaulted => final(self).history() == old(self).history()
                    && !final(self).request_is_served(c@.req) && final(self).end_of(c@.req) == Some(
                    End::Fault,
                ),
            },
    {
        let q = ReqId(c.req.0);
        let ghost h0 = self.history@;
        let ghost e0 = *self;
        let delivery_state = match self.take(rule, ReqId(q.0)) {
            None => {
                return DeliveryOutcome::RequestNotServed;
            },
            Some(x) => x,
        };
        let ghost e1 = *self;
        if !delivery_state.started || delivery_state.held == 0 {
            self.put_back(rule, ReqId(q.0), delivery_state);
            proof {
                Self::lemma_extends_trans(&e0, &e1, &*self);
                assert(self.live_requests@ =~= e0.live_requests@);
                Self::lemma_others(&e0, &*self, q);
            }
            return DeliveryOutcome::Wait(Some(c));
        }
        proof {
            assert(old(self).live_requests@.contains_key(q.0));
            assert(w.m.contains_key(q)) by {
                reveal(candidates_ok);
            }
        }
        let out = self.run_delivery(rule, ReqId(q.0), delivery_state, c, Ghost(record), Ghost(w));
        proof {
            Self::lemma_extends_trans(&e0, &e1, &*self);
            Self::lemma_others(&e0, &*self, q);
        }
        out
    }

    /// The delivery itself, for request `q`, whose delivery state `delivery_state` (out of the
    /// table) had its first output and holds a place: prepare, push, then append.
    pub(super) fn run_delivery<'a, O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        q: ReqId,
        delivery_state: Box<RequestDeliveryState<S>>,
        c: Candidates<'a>,
        Ghost(record): Ghost<nat>,
        Ghost(w): Ghost<Served>,
    ) -> (out: DeliveryOutcome<'a, S>)
        requires
            old(self).holds_except(rule, q),
            old(self).delivery_state_ok(rule, q, delivery_state),
            items_ok(old(self).items@[q], log_of(sent(old(self).history@), q), None),
            delivery_state.started,
            delivery_state.held >= 1,
            c@.req == q,
            !old(self).live_requests@.contains_key(q.0),
            !done_in(old(self).history@, q),
            w.m.contains_key(q) && w.m[q].input == old(self).admitted@[q].input,
            rule.log_ok(w, old(self).history()),
            steps_owned(w.m, old(self).history()),
            candidates_ok(rule, w, old(self).history(), record, c@),
        ensures
            final(self).inv(rule),
            final(self).extends(old(self)),
            final(self).admitted() == old(self).admitted(),
            rule.log_ok(w, final(self).history()),
            steps_owned(w.m, final(self).history()),
            final(self).live_requests@.remove(q.0) == old(self).live_requests@,
            match out {
                DeliveryOutcome::OutputDelivered {
                    commit,
                    entry,
                    end: ended,
                    gated_candidates: kept,
                    next_branches: next,
                    ..
                } => {
                    &&& commit@ == entry@.commit
                    &&& entry@.req == q
                    &&& final(self).history() == old(self).history().push(entry@)
                    &&& delivered(shape_of(rule), w, old(self).history(), entry@)
                    &&& final(self).request_is_served(q) == (ended is None)
                    &&& (ended is Some) == (entry@.cut.ending.ends() || entry@.stopped())
                    &&& ended is Some ==> final(self).end_of(q) == ended
                    &&& ended is Some ==> ended == Some(
                        if !entry@.cut.ending.done() {
                            End::Fault
                        } else {
                            End::Done
                        },
                    )
                    &&& ended is None ==> final(self).reserved_places(q) + 1 == delivery_state.held
                    &&& entry@.judged matches Some(x) && x.c == c@ && x.through == kept@
                        && x.advance.next == next@
                },
                DeliveryOutcome::Wait(_) => false,
                DeliveryOutcome::RequestNotServed => false,
                DeliveryOutcome::Left => final(self).history() == old(self).history()
                    && !final(self).request_is_served(q) && final(self).end_of(q) == Some(
                    End::Cancelled,
                ),
                DeliveryOutcome::RequestFaulted => final(self).history() == old(self).history()
                    && !final(self).request_is_served(q) && final(self).end_of(q) == Some(
                    End::Fault,
                ),
            },
    {
        let ghost h0 = self.history@;
        let ghost e1 = *self;
        let mut delivery_state = delivery_state;
        let ghost before = delivery_state.decode_state;
        let ready = match prepare(
            rule,
            &c,
            &mut delivery_state,
            Ghost(w),
            Ghost(h0),
            Ghost(record),
        ) {
            None => {
                self.retire(rule, ReqId(q.0), *delivery_state, End::Fault);
                proof {
                    assert(self.live_requests@.remove(q.0) =~= e1.live_requests@);
                }
                return DeliveryOutcome::RequestFaulted;
            },
            Some(t) => t,
        };
        let (a, next, g, x) = (ready.a, ready.next, ready.g, ready.x);
        let (cut, stopped) = (ready.cut, ready.gate_removed_step);
        let n = g.as_slice().len();
        let ghost cv = cut@;
        let CommitOutput { chunk: piece, ending: how } = cut;
        let ghost p = Prepared {
            record,
            candidates: c@,
            advance: a@,
            gated_steps: g@,
            commit: x@,
            cut: cv,
            before,
            after: delivery_state.decode_state,
        };
        let ghost s = p.entry();
        proof {
            prepare_delivery::lemma_judged(rule, w, h0, p);
        }
        match self.push_chunk(rule, ReqId(q.0), delivery_state, piece) {
            Err(left) => {
                proof {
                    assert(self.live_requests@.remove(q.0) =~= e1.live_requests@);
                }
                if left {
                    DeliveryOutcome::Left
                } else {
                    DeliveryOutcome::RequestFaulted
                }
            },
            Ok(row2) => {
                let ghost e2 = *self;
                proof {
                    Self::lemma_extends_next(&e1, &e2);
                }
                // The cut saw the steps that came through. If they are a whole answer, it is no
                // fault that the gate dropped something after them.
                let end = match end_for(how) {
                    None if stopped => Some(End::Fault),
                    end => end,
                };
                self.settle(rule, ReqId(q.0), row2, Ghost(s), n as u64, end);
                proof {
                    Self::lemma_extends_trans(&e1, &e2, &*self);
                }
                DeliveryOutcome::OutputDelivered {
                    commit: x,
                    gated_candidates: g,
                    next_branches: next,
                    end,
                    entry: Ghost(s),
                }
            },
        }
    }

    /// **Delivers request `q`'s first output** `out`, at its first output step `step`, from a
    /// record that only took in its input: a `Commit::first` of that one step, then the rule's
    /// `cut`. Same order as `deliver`: an output the rule may not keep ends the request as `Fault`
    /// with nothing logged; the entry is appended only after the push.
    pub fn deliver_input<'a, O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        q: ReqId,
        out: TensorRef<'a>,
        Ghost(step): Ghost<StepId>,
        Ghost(record): Ghost<nat>,
        Ghost(w): Ghost<Served>,
    ) -> (res: DeliveryOutcome<'a, S>)
        requires
            old(self).inv(rule),
            old(self).invocations_only_admitted(w.m),
            rule.log_ok(w, old(self).history()),
            steps_owned(w.m, old(self).history()),
            first_ok(rule, w, record, q, step, out@),
        ensures
            final(self).inv(rule),
            final(self).extends(old(self)),
            final(self).admitted() == old(self).admitted(),
            rule.log_ok(w, final(self).history()),
            steps_owned(w.m, final(self).history()),
            old(self).request_is_served(q) && old(self).reserved_places(q) >= 1 && !has_delivery(
                old(self).history(),
                q,
            ) ==> !(res is Wait),
            forall|p: ReqId|
                p != q ==> #[trigger] final(self).request_is_served(p) == old(
                    self,
                ).request_is_served(p),
            final(self).request_is_served(q) ==> old(self).request_is_served(q),
            !old(self).request_is_served(q) ==> res is RequestNotServed,
            forall|p: ReqId|
                p != q ==> #[trigger] final(self).reserved_places(p) == old(self).reserved_places(
                    p,
                ),
            match res {
                DeliveryOutcome::OutputDelivered {
                    commit,
                    entry,
                    end: ended,
                    gated_candidates: kept,
                    next_branches: next,
                    ..
                } => {
                    &&& commit@ == entry@.commit
                    &&& entry@.req == q
                    &&& final(self).history() == old(self).history().push(entry@)
                    &&& delivered(shape_of(rule), w, old(self).history(), entry@)
                    &&& final(self).request_is_served(q) == (ended is None)
                    &&& (ended is Some) == (entry@.cut.ending.ends() || entry@.stopped())
                    &&& ended is Some ==> final(self).end_of(q) == ended
                    &&& ended is Some ==> ended == Some(
                        if !entry@.cut.ending.done() {
                            End::Fault
                        } else {
                            End::Done
                        },
                    )
                    &&& ended is None ==> final(self).reserved_places(q) + 1 == old(
                        self,
                    ).reserved_places(q)
                    &&& kept@.len() == 0 && next@.len() == 0
                    &&& entry@.judged is None
                    &&& entry@.commit == (GhostCommit {
                        req: q,
                        outs: seq![out@],
                        steps: seq![step],
                    })
                },
                DeliveryOutcome::Wait(back) => back is None && final(self).history() == old(
                    self,
                ).history() && final(self).request_is_served(q) == old(self).request_is_served(q),
                DeliveryOutcome::RequestNotServed => !old(self).request_is_served(q)
                    && final(self).history() == old(self).history(),
                DeliveryOutcome::Left => final(self).history() == old(self).history()
                    && !final(self).request_is_served(q) && final(self).end_of(q) == Some(
                    End::Cancelled,
                ),
                DeliveryOutcome::RequestFaulted => final(self).history() == old(self).history()
                    && !final(self).request_is_served(q) && final(self).end_of(q) == Some(
                    End::Fault,
                ),
            },
    {
        reveal(first_ok);
        let ghost h0 = self.history@;
        let ghost e0 = *self;
        let delivery_state = match self.take(rule, ReqId(q.0)) {
            None => {
                return DeliveryOutcome::RequestNotServed;
            },
            Some(x) => x,
        };
        let ghost e1 = *self;
        if delivery_state.started || delivery_state.held == 0 {
            self.put_back(rule, ReqId(q.0), delivery_state);
            proof {
                Self::lemma_extends_trans(&e0, &e1, &*self);
                assert(self.live_requests@ =~= e0.live_requests@);
                Self::lemma_others(&e0, &*self, q);
            }
            return DeliveryOutcome::Wait(None);
        }
        proof {
            assert(old(self).live_requests@.contains_key(q.0));
        }
        let res = self.run_first(
            rule,
            ReqId(q.0),
            delivery_state,
            out,
            Ghost((step, record)),
            Ghost(w),
        );
        proof {
            Self::lemma_extends_trans(&e0, &e1, &*self);
            Self::lemma_others(&e0, &*self, q);
        }
        res
    }

    /// The first delivery itself, for request `q`, whose delivery state `delivery_state` (out of
    /// the table) had no output yet and holds a place.
    pub(super) fn run_first<'a, O: OpList, R: StepRule<O, ReqState = S>>(
        &mut self,
        rule: &R,
        q: ReqId,
        delivery_state: Box<RequestDeliveryState<S>>,
        out: TensorRef<'a>,
        at: Ghost<(StepId, nat)>,
        Ghost(w): Ghost<Served>,
    ) -> (res: DeliveryOutcome<'a, S>)
        requires
            old(self).holds_except(rule, q),
            old(self).delivery_state_ok(rule, q, delivery_state),
            items_ok(old(self).items@[q], log_of(sent(old(self).history@), q), None),
            !delivery_state.started,
            delivery_state.held >= 1,
            !old(self).live_requests@.contains_key(q.0),
            !done_in(old(self).history@, q),
            w.m.contains_key(q) && w.m[q].input == old(self).admitted@[q].input,
            rule.log_ok(w, old(self).history()),
            steps_owned(w.m, old(self).history()),
            first_ok(rule, w, at@.1, q, at@.0, out@),
        ensures
            final(self).inv(rule),
            final(self).extends(old(self)),
            final(self).admitted() == old(self).admitted(),
            rule.log_ok(w, final(self).history()),
            steps_owned(w.m, final(self).history()),
            final(self).live_requests@.remove(q.0) == old(self).live_requests@,
            match res {
                DeliveryOutcome::OutputDelivered {
                    commit,
                    entry,
                    end: ended,
                    gated_candidates: kept,
                    next_branches: next,
                    ..
                } => {
                    &&& commit@ == entry@.commit
                    &&& entry@.req == q
                    &&& final(self).history() == old(self).history().push(entry@)
                    &&& delivered(shape_of(rule), w, old(self).history(), entry@)
                    &&& final(self).request_is_served(q) == (ended is None)
                    &&& (ended is Some) == (entry@.cut.ending.ends() || entry@.stopped())
                    &&& ended is Some ==> final(self).end_of(q) == ended
                    &&& ended is Some ==> ended == Some(
                        if !entry@.cut.ending.done() {
                            End::Fault
                        } else {
                            End::Done
                        },
                    )
                    &&& ended is None ==> final(self).reserved_places(q) + 1 == delivery_state.held
                    &&& kept@.len() == 0 && next@.len() == 0
                    &&& entry@.judged is None
                    &&& entry@.commit == (GhostCommit {
                        req: q,
                        outs: seq![out@],
                        steps: seq![at@.0],
                    })
                },
                DeliveryOutcome::Wait(_) => false,
                DeliveryOutcome::RequestNotServed => false,
                DeliveryOutcome::Left => final(self).history() == old(self).history()
                    && !final(self).request_is_served(q) && final(self).end_of(q) == Some(
                    End::Cancelled,
                ),
                DeliveryOutcome::RequestFaulted => final(self).history() == old(self).history()
                    && !final(self).request_is_served(q) && final(self).end_of(q) == Some(
                    End::Fault,
                ),
            },
    {
        reveal(first_ok);
        let ghost step = at@.0;
        let ghost record = at@.1;
        let ghost h0 = self.history@;
        let ghost e1 = *self;
        proof {
            assert(!has_delivery(h0, q));
        }
        proof {
            lemma_no_delivery(h0, q);
            lemma_none(h0, q);
        }
        if !rule.valid(&out) {
            self.retire(rule, ReqId(q.0), *delivery_state, End::Fault);
            proof {
                assert(self.live_requests@.remove(q.0) =~= e1.live_requests@);
            }
            return DeliveryOutcome::RequestFaulted;
        }
        let x = Commit::first(ReqId(q.0), out, Ghost(step));
        let cut = rule.cut_read(
            &x,
            &delivery_state.request,
            &delivery_state.read,
            delivery_state.delivered_steps,
        );
        let ghost cv = cut@;
        let CommitOutput { chunk: piece, ending: how } = cut;
        let ghost st = delivery_state.decode_state;
        let ghost s = Delivered {
            req: q,
            record,
            judged: None,
            commit: x@,
            cut: cv,
            before: st,
            after: st,
        };
        proof {
            let h = h0;
            reveal(delivered::<()>);
            reveal(commit_ran::<()>);
            reveal(entry_owned::<()>);
            assert(x@.steps[0] == step);
            assert(delivered(shape_of(rule), w, h, s));
            rule.lemma_append(w, h, s);
            lemma_owned_push(shape_of(rule), w, h, s);
            lemma_log_push(h, s, q);
            lemma_push(h, s, q);
        }
        match self.push_chunk(rule, ReqId(q.0), delivery_state, piece) {
            Err(left) => {
                proof {
                    assert(self.live_requests@.remove(q.0) =~= e1.live_requests@);
                }
                if left {
                    DeliveryOutcome::Left
                } else {
                    DeliveryOutcome::RequestFaulted
                }
            },
            Ok(row2) => {
                let ghost e2 = *self;
                proof {
                    Self::lemma_extends_next(&e1, &e2);
                }
                let end = end_for(how);
                self.settle(rule, ReqId(q.0), row2, Ghost(s), 1, end);
                proof {
                    Self::lemma_extends_trans(&e1, &e2, &*self);
                }
                DeliveryOutcome::OutputDelivered {
                    commit: x,
                    gated_candidates: Few::new(),
                    next_branches: Few::new(),
                    end,
                    entry: Ghost(s),
                }
            },
        }
    }
}

} // verus!
