//! **The calls of the engine that the running session uses beside those of the policy.**
//!
//! The handle owns the rule and the outputs that requests may continue from. The emitter's calls
//! that change or read those outputs go through this module: the handle lends them for the call and
//! never gives them away. `only_outputs` says what such a call leaves unchanged in the handle, and
//! `emitter_extended` what it leaves unchanged in the queues.
//!
//! A link that feeds an output which has arrived but is not delivered yet is checked here too
//! (`ReadyLink::check_link_from`).
#[cfg(verus_keep_ghost)]
use super::deliver::candidates::{readout_proved, not_delivered, same_request_and_record, SeenOutputs};
#[cfg(verus_keep_ghost)]
use super::deliver::said::DeliveredTokens;
#[cfg(verus_keep_ghost)]
use super::deliver::places::{each_placed, out_reqs, placed_for, places_cover};
#[cfg(verus_keep_ghost)]
use super::deliver::{request_end_recorded, next_branches_have_outputs};
use super::deliver::{Delivery, DeliveryReport, Readout};
#[cfg(verus_keep_ghost)]
use super::outputs::OpenBranch;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::session::readouts::collect::feed_matches_request;
use crate::session::readouts::collect::{ReadyFeed, ReadyLink};
#[cfg(verus_keep_ghost)]
use crate::session::readouts::early::feeds_ready;
use coral_collections::few::FewOwned;
use coral_runtime_output_streams::emit::Emitter;
use coral_plan_ir::plugin::links::Links;
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{Delivered, Deliveries};
use coral_runtime_plugin::plugin::End;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;

verus! {

/// `new` equals `old` except for the outputs that requests may continue from.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn only_outputs<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    new: EngineHandle<O, R>,
) -> bool {
    &&& new.inv() && new.name() == old.name() && new.states_name() == old.states_name()
        && new.rule() == old.rule() && new.steps() == old.steps() && new.pages() == old.pages()
    &&& new.broken() == old.broken() && new.chain_stores() == old.chain_stores()
        && new.outputs().client_by_later_run() == old.outputs().client_by_later_run()
}

/// `new` is a later state of the emitter `old`: it admitted the same requests, and every end that
/// `old` recorded is unchanged.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn emitter_extended<S, W>(old: Emitter<S, W>, new: Emitter<S, W>) -> bool {
    &&& new.extends(&old) && new.emitter_id() == old.emitter_id() && new.limit() == old.limit()
    &&& new.admitted() == old.admitted() && new.next_id() >= old.next_id()
    &&& forall|p: ReqId| #[trigger] old.end_of(p) is Some ==> new.end_of(p) == old.end_of(p)
}

/// `new` differs from `old` only in the places that requests hold, and in nothing else that a
/// reader sees.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn only_places<S, W>(old: Delivery<S, W>, new: Delivery<S, W>) -> bool {
    &&& emitter_extended(old.emitter(), new.emitter()) && new.history() == old.history()
    &&& new.emitter().next_id() == old.emitter().next_id()
    &&& forall|p: ReqId| #[trigger]
        new.emitter().request_is_served(p) == old.emitter().request_is_served(p)
    &&& forall|p: ReqId| #[trigger] new.emitter().end_of(p) == old.emitter().end_of(p)
}

/// The undelivered output that the caller names for batched request `i` of a record. `None` past
/// the end of the list.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn undelivered_output_at<'a>(back: Seq<Option<ReadyFeed<'a>>>, i: int) -> Option<
    ReadyFeed<'a>,
> {
    if i < back.len() {
        back[i]
    } else {
        None
    }
}

/// A batched request that feeds tokens feeds those of the output `x`, even if only the GPU has it.
/// Without an `x` it feeds those of the output that was delivered at its chain parent.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn batched_request_feeds<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: StepsToLink<'_>,
    x: Option<ReadyFeed<'_>>,
) -> bool {
    l.take is Fed ==> match x {
        Some(ReadyFeed { out: Some(o), .. }) => feeds_ready(h, l, *o),
        Some(ReadyFeed { out: None, .. }) => h.gpu_feed_ok(l),
        None => h.feed_ok(l),
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// The step rule.
    pub fn rule_ref(&self) -> (r: &R)
        ensures
            *r == self.rule(),
    {
        &self.rule
    }

    /// The steps.
    pub fn steps_ref(&self) -> (s: &Lineage)
        ensures
            *s == self.steps(),
            self.inv() ==> s.inv(),
    {
        &self.steps
    }

    /// **The emitter of a new session**, over this handle's rule and outputs (`Delivery::start`).
    /// `None`: the graph lacks an edge that the rule's links name.
    pub fn start_delivery<W>(&self, emit: Emitter<R::ReqState, W>, links: Links) -> (d: Option<
        Delivery<R::ReqState, W>,
    >)
        requires
            emit.inv(&self.rule()),
            emit.history() == Deliveries::<R::ReqState>::empty(),
            emit.admitted() == Map::<
                ReqId,
                coral_runtime_output_streams::emit::AdmissionRecord,
            >::empty(),
            links@ == R::links(self.rule().words()),
            self.outputs().table() == Map::<u64, Vec<OpenBranch>>::empty(),
            self.outputs().said() == Map::<u64, DeliveredTokens>::empty(),
        ensures
            d matches Some(d) ==> d.emitter() == emit && forall|w: Served|
                w.m == Map::<ReqId, coral_spec::serving::request::ReqSpec>::empty()
                    ==> #[trigger] d.inv(&self.outputs(), &self.rule(), self.steps().schema(), w),
    {
        Delivery::start::<O, R>(emit, links, self.steps.step_schema(), &self.outs, &self.rule)
    }

    /// **Registers a later run of the live root `root`** ([`Lineage::register_resumed_run`]) under
    /// the next number, which no request has. The run has the same input, rows and seed as that
    /// root's request, and its root records in `delivered` the tokens, as rows, that the client
    /// already has. No request is admitted, and nothing is delivered. `None`: `root` is no live
    /// root, no number is left, or `delivered` is not whole rows. Then nothing is registered.
    pub fn resume_run<W>(
        &mut self,
        out: &mut Delivery<R::ReqState, W>,
        root: &StepHandle,
        delivered: Vec<u8>,
        Ghost(w): Ghost<Served>,
    ) -> (r: Option<(ReqId, StepHandle)>)
        requires
            old(self).inv(),
            old(out).inv(&old(self).outputs(), &old(self).rule(), old(self).steps().schema(), w),
            old(out).emitter().next_id() >= old(self).steps().next_req(),
        ensures
            final(self).inv(),
            final(self).name() == old(self).name() && final(self).states_name() == old(
                self,
            ).states_name() && final(self).rule() == old(self).rule(),
            final(self).pages() == old(self).pages() && final(self).broken() == old(self).broken()
                && final(self).chain_stores() == old(self).chain_stores() && final(self).issuer()
                == old(self).issuer(),
            final(self).steps().same_steps(old(self).steps()) && final(self).steps().ledger()
                == old(self).steps().ledger() && final(self).steps().names() == old(
                self,
            ).steps().names(),
            final(self).steps().all_steps_unchanged(old(self).steps()),
            final(out).inv(
                &final(self).outputs(),
                &final(self).rule(),
                final(self).steps().schema(),
                w,
            ),
            final(out).history() == old(out).history(),
            final(out).emitter().extends(&old(out).emitter()),
            final(out).emitter().admitted() == old(out).emitter().admitted(),
            final(out).emitter().limit() == old(out).emitter().limit()
                && final(out).emitter().numbers() == old(out).emitter().numbers()
                && final(out).emitter().gate() == old(out).emitter().gate()
                && final(out).emitter().emitter_id() == old(out).emitter().emitter_id(),
            forall|p: ReqId| #[trigger]
                final(out).emitter().request_is_served(p) == old(out).emitter().request_is_served(
                    p,
                ),
            forall|p: ReqId| #[trigger]
                final(out).emitter().reserved_places(p) == old(out).emitter().reserved_places(p),
            forall|p: ReqId| #[trigger]
                final(out).emitter().end_of(p) == old(out).emitter().end_of(p),
            forall|p: ReqId| #[trigger]
                final(out).emitter().sent_to(p) == old(out).emitter().sent_to(p),
            forall|p: ReqId| #[trigger]
                final(out).emitter().released_items_id(p) == old(out).emitter().released_items_id(
                    p,
                ),
            final(out).emitter().next_id() >= final(self).steps().next_req(),
            final(self).outputs().table() == old(self).outputs().table()
                && final(self).outputs().said() == old(self).outputs().said(),
            match r {
                Some((p, t)) => {
                    &&& p.0 < u64::MAX && final(self).steps().next_req() == p.0 + 1
                    &&& p.0 == old(out).emitter().next_id() && !old(
                        out,
                    ).emitter().admitted().contains_key(p)
                    &&& old(self).steps().fact(*root) matches Some(f) && f.step is None && {
                        let x = old(self).steps().requests().reqs[f.req];
                        // The run belongs to the client of the root's own request: no caller names
                        // a client.
                        &&& final(self).outputs().client_by_later_run() == old(
                            self,
                        ).outputs().client_by_later_run().insert(
                            p.0,
                            old(self).outputs().client(f.req).0,
                        )
                        &&& old(self).steps().requests().reqs.contains_key(f.req)
                        &&& final(self).steps().requests() == register_req(
                            old(self).steps().requests(),
                            p,
                            x.tokens,
                            x.input,
                            x.resolved_seed,
                            x.aux_inputs,
                            input_tokens_of(old(self).steps().schema(), delivered@),
                        )
                        &&& is_root_of(final(self).steps(), t, p, f.input)
                            && final(self).steps().fact_of(t).delivered == delivered@
                    }
                },
                None => *final(self) == *old(self),
            },
    {
        proof {
            self.steps.lemma_keeps_self();
            Emitter::lemma_extends_refl(&out.emitter());
        }
        let q = self.steps.request(root)?;
        let c = self.outs.client_at(&q);
        let p = out.draw_number::<O, R>(
            &self.outs,
            &self.rule,
            Ghost(self.steps().schema()),
            Ghost(w),
        )?;
        let t = self.steps.register_resumed_run(ReqId(p.0), root, delivered)?;
        let ghost was = self.outs;
        self.outs.client_by_later_run.insert(p.0, c.0);
        proof {
            self.seen.lemma_run_same(old(self).steps, self.steps, self.pages);
            out.lemma_same_table::<O, R>(&was, &self.outs, &self.rule, self.steps().schema(), w);
        }
        Some((p, t))
    }

    /// A copy of what the client of request `q` was sent, as input tokens, and the step that gave
    /// the last of them. `None`: nothing yet, or no later run can take it in.
    pub fn delivered_tokens_of(&self, q: &ReqId) -> (b: Option<(Vec<u8>, usize)>)
        ensures
            b matches Some(b) ==> self.outputs().said().contains_key(q.0) && b.0@
                == self.outputs().said()[q.0].input_tokens@ && b.1
                == self.outputs().said()[q.0].step,
    {
        let said = self.outs.said.get(&q.0)?;
        let mut b: Vec<u8> = Vec::with_capacity(said.input_tokens.len());
        b.extend_from_slice(said.input_tokens.as_slice());
        assert(b@ =~= said.input_tokens@);
        Some((b, said.step))
    }

    /// Something was delivered to request `q`, and it goes on from one step.
    pub closed spec fn stands_on_a_step(&self, q: ReqId) -> bool {
        self.outputs().table().contains_key(q.0) && self.outputs().table()[q.0]@.len() == 1
    }

    /// **The one step that request `q` continues from** after its latest delivery. `None`: nothing
    /// was delivered to it, or it has several branches.
    pub fn goes_on_from(&self, q: &ReqId) -> (s: Option<usize>)
        requires
            self.inv(),
        ensures
            s matches Some(s) ==> self.outputs().table().contains_key(q.0)
                && self.outputs().table()[q.0]@.len() == 1 && self.outputs().table()[q.0]@[0].step
                == s,
            s is Some == self.stands_on_a_step(*q),
    {
        let open = self.outs.open.get(&q.0)?;
        if open.len() == 1 {
            Some(open[0].step)
        } else {
            None
        }
    }

    /// **Reserves a place** in the queue of request `q` for one more output (`Delivery::reserve`).
    /// `false`: the request is over or its queue is full, and no place is reserved.
    pub fn reserve_output_place<W>(
        &self,
        out: &mut Delivery<R::ReqState, W>,
        q: &ReqId,
        Ghost(w): Ghost<Served>,
    ) -> (b: bool)
        requires
            old(out).inv(&self.outputs(), &self.rule(), self.steps().schema(), w),
        ensures
            final(out).inv(&self.outputs(), &self.rule(), self.steps().schema(), w),
            only_places(*old(out), *final(out)),
            b ==> old(out).emitter().request_is_served(*q),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(out).emitter().reserved_places(p) == old(
                    out,
                ).emitter().reserved_places(p),
            final(out).emitter().reserved_places(*q) == old(out).emitter().reserved_places(*q)
                + if b {
                1nat
            } else {
                0nat
            },
            b ==> forall|m: Multiset<ReqId>| #[trigger]
                each_placed(old(out).emitter(), m) ==> each_placed(
                    final(out).emitter(),
                    m.insert(*q),
                ),
            !b ==> forall|m: Multiset<ReqId>| #[trigger]
                each_placed(old(out).emitter(), m) ==> each_placed(final(out).emitter(), m),
            b ==> forall|m: Multiset<ReqId>| #[trigger]
                places_cover(old(out).emitter(), m) ==> places_cover(
                    final(out).emitter(),
                    m.insert(*q),
                ),
            forall|m: Multiset<ReqId>| #[trigger]
                places_cover(old(out).emitter(), m) ==> places_cover(final(out).emitter(), m),
    {
        let ghost d0 = *out;
        let b = out.reserve::<O, R>(
            &self.outs,
            &self.rule,
            q,
            Ghost(self.steps().schema()),
            Ghost(w),
        );
        proof {
            self.lemma_only_places(d0, *out, w);
        }
        b
    }

    /// **Frees a place of request `q`**, for a record that was refused (`Delivery::release`).
    pub fn return_output_place<W>(
        &self,
        out: &mut Delivery<R::ReqState, W>,
        q: &ReqId,
        Ghost(w): Ghost<Served>,
    )
        requires
            old(out).inv(&self.outputs(), &self.rule(), self.steps().schema(), w),
        ensures
            final(out).inv(&self.outputs(), &self.rule(), self.steps().schema(), w),
            only_places(*old(out), *final(out)),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(out).emitter().reserved_places(p) == old(
                    out,
                ).emitter().reserved_places(p),
            final(out).emitter().reserved_places(*q) == if old(out).emitter().reserved_places(*q)
                > 0 {
                (old(out).emitter().reserved_places(*q) - 1) as nat
            } else {
                0nat
            },
            forall|m: Multiset<ReqId>| #[trigger]
                each_placed(old(out).emitter(), m.insert(*q)) ==> each_placed(
                    final(out).emitter(),
                    m,
                ),
            forall|m: Multiset<ReqId>| #[trigger]
                places_cover(old(out).emitter(), m.insert(*q)) ==> places_cover(
                    final(out).emitter(),
                    m,
                ),
    {
        let ghost d0 = *out;
        out.release::<O, R>(&self.outs, &self.rule, q, Ghost(self.steps().schema()), Ghost(w));
        proof {
            self.lemma_only_places(d0, *out, w);
        }
    }

    /// A call after which the same requests are live has recorded no new end: a request has an end
    /// exactly if it was admitted and is not live.
    proof fn lemma_only_places<W>(
        &self,
        d0: Delivery<R::ReqState, W>,
        d1: Delivery<R::ReqState, W>,
        w: Served,
    )
        requires
            d0.inv(&self.outputs(), &self.rule(), self.steps().schema(), w),
            d1.inv(&self.outputs(), &self.rule(), self.steps().schema(), w),
            d1.emitter().extends(&d0.emitter()),
            d1.emitter().admitted() == d0.emitter().admitted(),
            forall|p: ReqId| #[trigger]
                d1.emitter().request_is_served(p) == d0.emitter().request_is_served(p),
        ensures
            forall|p: ReqId| #[trigger] d1.emitter().end_of(p) == d0.emitter().end_of(p),
    {
        let (e0, e1) = (d0.emitter(), d1.emitter());
        d0.lemma_emit(&self.outputs(), &self.rule(), self.steps().schema(), w);
        d1.lemma_emit(&self.outputs(), &self.rule(), self.steps().schema(), w);
        Emitter::lemma_extends_ends(&e0, &e1);
        assert forall|p: ReqId| #[trigger] e1.end_of(p) == e0.end_of(p) by {
            e0.lemma_ended(&self.rule(), p);
            e1.lemma_ended(&self.rule(), p);
            assert(e1.request_is_served(p) == e0.request_is_served(p));
        }
    }

    /// **Ends request `q`** with `why`, and forgets what it could continue from (`Delivery::end`).
    pub fn end_request_outputs<W>(
        &mut self,
        out: &mut Delivery<R::ReqState, W>,
        q: &ReqId,
        why: End,
        Ghost(w): Ghost<Served>,
    )
        requires
            old(self).inv(),
            old(out).inv(&old(self).outputs(), &old(self).rule(), old(self).steps().schema(), w),
            !(why is Done),
        ensures
            only_outputs(*old(self), *final(self)),
            final(self).outputs().table().remove(q.0) == old(self).outputs().table().remove(q.0),
            final(out).inv(
                &final(self).outputs(),
                &final(self).rule(),
                final(self).steps().schema(),
                w,
            ),
            emitter_extended(old(out).emitter(), final(out).emitter()),
            final(out).history() == old(out).history(),
            !final(out).emitter().request_is_served(*q),
            old(out).emitter().request_is_served(*q) ==> final(out).emitter().end_of(*q) == Some(
                why,
            ),
            forall|p: ReqId|
                p != *q ==> #[trigger] final(out).emitter().request_is_served(p) == old(
                    out,
                ).emitter().request_is_served(p),
            forall|m: Multiset<ReqId>| #[trigger]
                each_placed(old(out).emitter(), m) ==> each_placed(final(out).emitter(), m),
            forall|m: Multiset<ReqId>| #[trigger]
                places_cover(old(out).emitter(), m) ==> places_cover(final(out).emitter(), m),
    {
        let ghost g = self.steps().schema();
        out.end::<O, R>(&mut self.outs, &self.rule, q, why, Ghost(g), Ghost(w));
    }

    /// **Delivers** the outputs of one request in one record (`Delivery::deliver`), given the
    /// outputs that the request may continue from. `Delivery::deliver` says when it refuses; then
    /// nothing changed.
    #[allow(clippy::result_large_err, reason = "a refusal hands the outputs back, and an output lies in the list itself")]
    pub fn deliver_record_outputs<W>(
        &mut self,
        out: &mut Delivery<R::ReqState, W>,
        outs: FewOwned<Readout>,
        Ghost(w): Ghost<Served>,
    ) -> (r: Result<DeliveryReport, Refused<FewOwned<Readout>>>)
        requires
            old(self).inv(),
            old(out).inv(&old(self).outputs(), &old(self).rule(), old(self).steps().schema(), w),
            forall|j: int|
                0 <= j < outs@.len() ==> readout_proved(
                    SeenOutputs {
                        served: w,
                        links: R::links(old(self).rule().words()),
                        schema: old(self).steps().schema(),
                    },
                    #[trigger] outs@[j],
                ),
            placed_for(old(out).emitter(), out_reqs(outs@)),
        ensures
            only_outputs(*old(self), *final(self)),
            final(out).inv(
                &final(self).outputs(),
                &final(self).rule(),
                final(self).steps().schema(),
                w,
            ),
            emitter_extended(old(out).emitter(), final(out).emitter()),
            // Late outputs of a request that is over are accepted, and change nothing.
            outs@.len() > 0 && same_request_and_record(
                outs@,
                outs@[0].note.req,
                outs@[0].invocation,
            ) && !old(out).emitter().request_is_served(outs@[0].note.req) ==> {
                &&& r matches Ok(d) && d.ended && !d.kept && d.next@.len() == 0 && d.end is None
                &&& final(out).history() == old(out).history() && final(out).emitter() == old(
                    out,
                ).emitter()
                &&& final(self).outputs().table() == old(self).outputs().table()
            },
            match r {
                Ok(d) => {
                    let q = outs@[0].note.req;
                    &&& outs@.len() > 0 && same_request_and_record(outs@, q, outs@[0].invocation)
                    &&& final(self).outputs().table().remove(q.0) == old(
                        self,
                    ).outputs().table().remove(q.0)
                    &&& forall|m: Multiset<ReqId>| #[trigger]
                        each_placed(old(out).emitter(), m.add(out_reqs(outs@))) ==> each_placed(
                            final(out).emitter(),
                            m,
                        )
                    &&& forall|m: Multiset<ReqId>| #[trigger]
                        places_cover(old(out).emitter(), m.add(out_reqs(outs@))) ==> places_cover(
                            final(out).emitter(),
                            m,
                        )
                    &&& d.ended == !final(out).emitter().request_is_served(q)
                        && request_end_recorded(old(out).emitter(), final(out).emitter(), q, d)
                    &&& next_branches_have_outputs(final(self).outputs(), q, outs@, d)
                    &&& forall|p: ReqId|
                        p != q ==> #[trigger] final(out).emitter().request_is_served(p) == old(
                            out,
                        ).emitter().request_is_served(p)
                    &&& old(out).history().is_prefix_of(
                        final(out).history(),
                    )
                    // An output of a request that continues is in the history.
                    &&& (d.ended && final(out).history() == old(out).history()) || exists|
                        s: Delivered<R::ReqState>,
                    | #[trigger]
                        old(out).history().push(s) == final(out).history() && s.req == q
                },
                Err(e) => {
                    &&& final(self).outputs().table() == old(self).outputs().table()
                    &&& final(out).history() == old(out).history() && final(out).emitter() == old(
                        out,
                    ).emitter() && e.back == outs
                    &&& not_delivered(e.why)
                },
            },
    {
        let ghost g = self.steps().schema();
        let ghost e0 = out.emitter();
        let r = out.deliver::<O, R>(
            &mut self.outs,
            &self.rule,
            self.steps.step_input_form(),
            outs,
            Ghost(g),
            Ghost(w),
        );
        proof {
            Emitter::lemma_extends_ends(&e0, &out.emitter());
        }
        r
    }

    /// The output `x` is of the request and the step that the link's chain parent names, the rule
    /// adds one step per record, and with the new step the chain stays within the request's limit
    /// (`feeds_ready` without the token). An output that only the GPU has must be of the step that
    /// the link's token names, and that is all of `gpu_feed_ok`.
    fn check_undelivered_output(
        &self,
        l: &StepsToLink<'_>,
        before: &StepHandle,
        x: &ReadyFeed<'_>,
    ) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            feed_matches_request(*self, *x),
        ensures
            r is Ok ==> {
                &&& l.take matches LinkInputs::Fed { token_count: tokens, .. } && tokens == 1
                &&& self.rule().width() == 1
                &&& self.steps().fact(*before) matches Some(f) && {
                    &&& f.req == ReqId(x.req) && match x.out {
                        Some(o) => f.step == Some(StepId(o.note.step as nat)),
                        None => l.take matches LinkInputs::Fed {
                            token_id: FedToken::FromStep(n),
                            ..
                        } && f.step == Some(StepId(n as nat)),
                    }
                    &&& self.steps().requests().reqs.contains_key(f.req) && f.chain.len() + 1
                        <= self.rule().max_steps(self.steps().requests().reqs[f.req].input)
                }
            },
            r matches Err(why) ==> !(why is Faulted),
    {
        let named = match (x.out, &l.take) {
            (Some(o), _) => Some(o.note.step),
            (None, LinkInputs::Fed { token_id: FedToken::FromStep(n), .. }) => Some(*n),
            _ => None,
        };
        let same = match (self.request_of(before), self.step_number(before), named) {
            (Some(q), Some(n), Some(s)) => q.0 == x.req && n == s,
            _ => false,
        };
        if !same {
            return Err(CallRefusal::NotCompleted);
        }
        let narrow = self.rule.width_exec() == 1;
        if !narrow {
            return Err(CallRefusal::OutOfRange);
        }
        // The chain has `position + 1` steps, and gets one more.

        let Some(p) = self.position(before) else {
            return Err(CallRefusal::OutOfRange);
        };
        let fits = (p as u64) < u64::MAX - 2 && p as u64 + 2 <= x.most;
        if !fits {
            return Err(CallRefusal::OutOfRange);
        }
        match &l.take {
            LinkInputs::Fed { token_count: 1, .. } => Ok(()),
            _ => Err(CallRefusal::OutOfRange),
        }
    }
}

impl<O: OpList, R: StepRule<O>> ReadyLink<O, R> for EngineHandle<O, R> {
    open spec fn engine(&self) -> EngineHandle<O, R> {
        *self
    }

    /// If the caller names an output `ready`, a batched request that feeds a token continues from
    /// that one and no other, since the bytes of another output could match by chance. If only the
    /// GPU has the output, no bytes are compared. Without `ready` it continues from the output that
    /// was delivered at its chain parent.
    fn check_link_from(&self, l: &StepsToLink<'_>, ready: Option<&ReadyFeed<'_>>) -> (r: Result<
        (),
        CallRefusal,
    >)
        ensures
            r matches Err(why) ==> !(why is Faulted),
    {
        self.steps.check_link(l)?;
        self.check_fed(l, ready)
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **The tokens that `l` feeds are those it may feed** (`batched_request_feeds`): the half of
    /// `ReadyLink::check_link_from` that reads tokens. The other half has already passed, possibly
    /// before the tokens were there.
    pub fn check_fed(&self, l: &StepsToLink<'_>, ready: Option<&ReadyFeed<'_>>) -> (r: Result<
        (),
        CallRefusal,
    >)
        requires
            self.inv(),
            shape_ok(self.steps().schema(), *l),
            ready matches Some(x) ==> feed_matches_request(*self, *x),
        ensures
            r is Ok && l.take is Fed ==> match ready {
                Some(ReadyFeed { out: Some(o), .. }) => feeds_ready(*self, *l, **o),
                Some(ReadyFeed { out: None, .. }) => self.gpu_feed_ok(*l),
                None => self.feed_ok(*l),
            },
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            Lineage::lemma_shape(self.steps().schema(), *l);
        }
        match &l.take {
            LinkInputs::Fed { .. } => {},
            _ => return Ok(()),
        }
        let Some(x) = ready else {
            return self.check_feed(l);
        };
        let chain = self.schema().chain;
        if chain >= l.parents.len() {
            return Err(CallRefusal::BadBinding);
        }
        self.check_undelivered_output(l, l.parents[chain].1[0], x)?;
        let Some(o) = x.out else {
            return Ok(());
        };
        let fed = self.fed_token_ids(l)?;
        self.check_follows(l, fed, o.out.as_ref())?;
        proof {
            reveal(feeds_ready);
        }
        Ok(())
    }
}

} // verus!
