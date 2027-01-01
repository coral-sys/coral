//! **The clients of a running session**: how requests are let in
//! ([`ExecutionState::admit_waiting`]) and ended ([`ExecutionState::end_request`]), and the
//! shutdown. Each request let in is one turn (`steps::admit::request_admitted`), and each request
//! that ends is one (`steps::deliver::request_ended`).
#[cfg(verus_keep_ghost)]
use super::proved::handed::lemma_left_all;
#[cfg(verus_keep_ghost)]
use super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::deliver::lemma_end_noted;
#[cfg(verus_keep_ghost)]
use super::grown::{lemma_grew_same, lemma_grew_trans};
use super::names::*;
#[cfg(verus_keep_ghost)]
use super::steps::{admit::*, deliver::request_ended, quiet::lemma_small_holds, run::SessionTransition};
use super::*;
use super::calls::CloseAnswer;
#[cfg(verus_keep_ghost)]
use super::session_gate::lemma_items_match_kept;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::release::released_items_match_gate;
use super::session_gate::SessionGate;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::Gate;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    calls::given::lemma_later_devices,
    open::{lemma_closes_same, lemma_rest_closes},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    admission::{answer::terms_of, lemma_registered_root, one_more_asked},
    intake::serves,
    StepHandle,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
use coral_spec::serving::request::ReqId;

verus! {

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
    /// Lets in the oldest waiting request, if there is one. Returns its root and the client to
    /// wake. The gate is asked about the request, and the items that it releases are kept.
    fn admit_one(&mut self, d: &mut SessionGate) -> (r: (Option<LetInRequest>, Option<W>))
        requires
            old(self).holds() && old(self).running() && old(d).items_match(*old(self)),
        ensures
            final(d).items_match(*final(self)) && Gate::same_server(
                &final(d).gate(),
                &old(d).gate(),
            ),
            forall|q: ReqId| #[trigger]
                Gate::given(&final(d).gate(), q) == Gate::given(&old(d).gate(), q),
            final(self).holds() && final(self).grew(&*old(self)) && final(self).running(),
            final(self).no_new_step(&*old(self)) && final(self).history() == old(self).history(),
            forall|q: ReqId| #[trigger] old(self).live(q) ==> final(self).live(q),
            // A live step stays live.
            forall|n: StepName| #[trigger]
                old(self).step(n) is Some ==> final(self).step(n) == old(self).step(n),
            r.0 matches Some(n) ==> (final(self).step(n.root) matches Some(f) && f.step is None
                && final(self).live(f.req)),
    {
        let ghost old = *self;
        let ghost d0 = *d;
        let ghost w = self.lemma_a_run();
        proof {
            reveal(ExecutionState::state_holds);
            reveal(ExecutionState::run_holds);
            reveal(engine_right);
            reveal(delivery_right);
            reveal(requests_admitted);
            reveal(queue_right);
        }
        let ghost (g, z) = (self.handle.steps().schema(), self.stitched(w));
        let ghost c = self.reads.collected() as nat;
        // If one of the library's own stores has no place for one more request, the request keeps
        // waiting.
        if !self.own.has_room() {
            proof {
                lemma_grew_same(old);
            }
            return (None, None);
        }
        let (one, wake) = self.intake.admit_next::<L::Ops, R>(
            &mut self.delivery,
            &mut self.handle,
            &mut d.gate,
            Ghost(g),
            Ghost(z),
        );
        // It takes its places under the number that it got. Nobody was let in if the request taken
        // from the queue was refused, or its client had given up.
        if let Some(x) = &one {
            self.enter_stores(x.0.0, Ghost(c));
        }
        proof {
            assert(own_quiet(old.own, self.own, (c, c)));
            let t = SessionTransition { old, new: *self, w, w2: w };
            let (e0, e1, rule) = (
                old.delivery.emitter(),
                self.delivery.emitter(),
                old.path.startup().spec_rule_index(),
            );
            assert forall|q: ReqId| #[trigger]
                e1.admitted().contains_key(q) && !e0.admitted().contains_key(
                    q,
                ) implies e1.admitted()[q].input.rule == rule by {
                assert(one matches Some(x) && x.0 == q);
                assert(serves::<L::Ops, R>(terms_of(e0, old.handle), rule)(e1.admitted()[q].input));
            }
            assert(request_admitted(t)) by {
                Emitter::lemma_extends_ends(&old.delivery.emitter(), &self.delivery.emitter());
                reveal(one_more_asked);
                reveal(request_admitted);
            }
            lemma_admit_holds::<P, L, R, F, B, K, W>(t);
            self.lemma_steps_stay(old);
        }
        match one {
            Some((q, t, released_items, label)) => {
                let n = self.step_name(&t);
                proof {
                    old.delivery.emitter().lemma_submitted(q);
                    self.delivery.emitter().lemma_submitted(q);
                }
                d.keep::<P, L, R, F, B, K, W>(
                    released_items,
                    Ghost(q),
                    Ghost(d0),
                    Ghost(old),
                    Ghost(*self),
                );
                proof {
                    let asked = self.delivery.emitter().admitted()[q].input;
                    lemma_registered_root(
                        self.handle.steps(),
                        t,
                        q,
                        g.input_form,
                        asked.inputs[0].data,
                    );
                    self.lemma_named(t, n);
                }
                (Some(LetInRequest { root: n, label }), wake)
            },
            None => {
                proof {
                    Emitter::lemma_submitted_same(
                        &old.delivery.emitter(),
                        &self.delivery.emitter(),
                    );
                    assert(d.items_match(old)) by {
                        reveal(released_items_match_gate);
                    }
                    lemma_items_match_kept(&*d, old, *self);
                }
                (None, wake)
            },
        }
    }

    /// Request `q` takes its place in each of the library's stores, which have one. `c`: how many
    /// records were collected.
    pub(super) fn enter_stores(&mut self, q: u64, Ghost(c): Ghost<nat>)
        requires
            old(self).own.right() && old(self).own.room() && forall|n: u64|
                c <= n ==> #[trigger] old(self).own.drivers().frontiers_at_most(n),
        ensures
            *final(self) == (ExecutionState { own: final(self).own, ..*old(self) }) && own_quiet(
                old(self).own,
                final(self).own,
                (c, c),
            ),
            final(self).own.right() && forall|n: u64|
                c <= n ==> #[trigger] final(self).own.drivers().frontiers_at_most(n),
    {
        self.own.enter(q);
    }

    /// Request `q` is over: each store takes its place back, at once or when the records that used
    /// it have ended.
    pub(super) fn release_store_places(&mut self, q: u64, Ghost(c): Ghost<nat>)
        requires
            old(self).own.right() && forall|n: u64|
                c <= n ==> #[trigger] old(self).own.drivers().frontiers_at_most(n),
        ensures
            *final(self) == (ExecutionState { own: final(self).own, ..*old(self) }) && own_quiet(
                old(self).own,
                final(self).own,
                (c, c),
            ),
    {
        self.own.leave(q);
    }

    /// A live step stays the same step under the same name, if the lineage kept all of them.
    proof fn lemma_steps_stay(&self, old: Self)
        requires
            self.session_num == old.session_num && self.handle.steps().all_steps_unchanged(
                old.handle.steps(),
            ),
        ensures
            forall|n: StepName| #[trigger] old.step(n) is Some ==> self.step(n) == old.step(n),
    {
        assert forall|n: StepName| #[trigger] old.step(n) is Some implies self.step(n) == old.step(
            n,
        ) by {
            let t = choose|t: StepHandle| #[trigger] t.place() == (n.slot as nat, n.generation);
            self.handle.steps().lemma_keeps_step(old.handle.steps(), t);
        }
    }

    /// The name `n` of the step token `t` names the step that `t` does.
    pub(in crate::execution_state) proof fn lemma_named(&self, t: StepHandle, n: StepName)
        requires
            self.step_name_right(t, n),
        ensures
            self.step(n) == self.handle.steps().fact(t),
    {
        assert(t.place() == (n.slot as nat, n.generation));
        let u = choose|u: StepHandle| #[trigger] u.place() == (n.slot as nat, n.generation);
        self.handle.steps().lemma_same_place(u, t);
    }

    /// **Lets in the waiting requests**, and answers each with its stream or with why it was
    /// refused. A session that stopped lets nobody in.
    pub(super) fn admit_waiting(&mut self, d: &mut SessionGate) -> (r: LetIn<W>)
        requires
            old(self).holds() && old(d).items_match(*old(self)),
        ensures
            final(d).items_match(*final(self)) && Gate::same_server(
                &final(d).gate(),
                &old(d).gate(),
            ),
            forall|q: ReqId| #[trigger]
                Gate::given(&final(d).gate(), q) == Gate::given(&old(d).gate(), q),
            final(self).admit_waiting_right(&*old(self), r),
    {
        proof {
            reveal(ExecutionState::admit_waiting_right);
        }
        let ghost start = *self;
        let ghost d0 = *d;
        proof {
            lemma_grew_same(start);
        }
        let mut requests: Vec<LetInRequest> = Vec::new();
        let mut wake: Vec<W> = Vec::new();
        let stopped = self.fault.is_some();
        if stopped {
            return LetIn { requests, wake };
        }
        // First the earlier answers that could not be written when they were given, because the
        // readers held their slots.

        let _all = self.intake.late_out(&mut wake);
        let mut left = self.intake.waiting();
        while left > 0
            invariant
                d.items_match(*self) && Gate::same_server(&d.gate(), &d0.gate()),
                forall|q: ReqId| #[trigger] Gate::given(&d.gate(), q) == Gate::given(&d0.gate(), q),
                self.holds() && self.grew(&start) && self.running() && start.running(),
                self.no_new_step(&start) && self.history() == start.history(),
                forall|q: ReqId| #[trigger] start.live(q) ==> self.live(q),
                forall|i: int|
                    0 <= i < requests@.len() ==> (self.step(
                        #[trigger] requests@[i].root,
                    ) matches Some(f) && f.step is None && self.live(f.req)),
            decreases left,
        {
            let ghost before = *self;
            let ghost r0 = requests@;
            let (one, w) = self.admit_one(d);
            proof {
                lemma_grew_trans(start, before, *self);
                assert forall|q: ReqId| #[trigger] start.live(q) implies self.live(q) by {
                    assert(before.live(q));
                }
                assert forall|i: int| 0 <= i < r0.len() implies (self.step(
                    #[trigger] r0[i].root,
                ) matches Some(f) && f.step is None && self.live(f.req)) by {
                    assert(before.step(r0[i].root) is Some);
                }
            }
            if let Some(n) = one {
                requests.push(n);
                assert forall|i: int| 0 <= i < requests@.len() implies (self.step(
                    #[trigger] requests@[i].root,
                ) matches Some(f) && f.step is None && self.live(f.req)) by {
                    if i < r0.len() {
                        assert(requests@[i] == r0[i]);
                    }
                }
            }
            if let Some(w) = w {
                wake.push(w);
            }
            left -= 1;
        }
        LetIn { requests, wake }
    }

    /// How the stream of a request ends that is ended for `why`: with the fault, if the session
    /// stopped.
    fn end_now(&self, why: RequestEndReason) -> (e: End)
        ensures
            e == if self.running() {
                why.end()
            } else {
                End::Fault
            },
            !(e is Done),
    {
        let stopped = self.fault.is_some();
        if stopped {
            return End::Fault;
        }
        match why {
            RequestEndReason::Cancelled => End::Cancelled,
            RequestEndReason::Shutdown => End::Shutdown,
            RequestEndReason::Unserved => End::Unserved,
        }
    }

    /// Ends request `q` with `how`, if it is served.
    fn end_with(&mut self, q: u64, how: End)
        requires
            old(self).holds() && !(how is Done),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).fault == old(
                self,
            ).fault,
            final(self).no_new_step(&*old(self)) && final(self).history() == old(self).history()
                && final(self).submitted() == old(self).submitted(),
            final(self).reads == old(self).reads,
            forall|p: ReqId| p != ReqId(q) ==> #[trigger] final(self).live(p) == old(self).live(p),
            forall|p: ReqId| #[trigger]
                old(self).end_of(p) is Some ==> final(self).end_of(p) == old(self).end_of(p),
            !old(self).live(ReqId(q)) ==> *final(self) == *old(self),
            old(self).live(ReqId(q)) ==> !final(self).live(ReqId(q)) && final(self).end_of(ReqId(q))
                == Some(how),
    {
        let id = ReqId(q);
        if !self.delivery.emit_ref().is_live(&id) {
            proof {
                lemma_grew_same(*self);
            }
            return;
        }
        let ghost old = *self;
        let ghost w = self.lemma_a_run();
        proof {
            reveal(ExecutionState::state_holds);
            reveal(ExecutionState::run_holds);
            reveal(engine_right);
            reveal(delivery_right);
        }
        self.note_end(q, how);
        self.handle.end_request_outputs(&mut self.delivery, &id, how, Ghost(old.stitched(w)));
        // The library's stores know the run and not its client.
        self.release_store_places(self.run_of(q), Ghost(old.reads.collected() as nat));
        proof {
            let t = SessionTransition { old, new: *self, w, w2: w };
            let (e0, e1) = (old.delivery.emitter(), self.delivery.emitter());
            lemma_end_noted(
                (old.ends@, self.ends@),
                (old.begun@, self.begun@),
                e1,
                self.reads,
                id,
                how,
            );
            Emitter::lemma_submitted_same(&e0, &e1);
            assert(request_ended(t, id)) by {
                reveal(request_ended);
            }
            lemma_left_all(t, id);
            lemma_small_holds::<P, L, R, F, B, K, W>(t);
        }
    }

    /// **Ends a request** for a reason that the caller gives. Its client is woken by the next
    /// release.
    pub(super) fn end_request(&mut self, q: ReqName, why: RequestEndReason)
        requires
            old(self).holds(),
        ensures
            final(self).end_request_right(&*old(self), q, why, None),
    {
        proof {
            reveal(ExecutionState::end_request_right);
            lemma_grew_same(*self);
        }
        let other = q.session != self.session_num;
        if other {
            return;
        }
        let how = self.end_now(why);
        self.end_with(q.number, how);
    }

    /// **Ends every open stream** and stops the queue. The reason is set before the first stream
    /// ends.
    pub(super) fn shutdown(&mut self, why: RequestEndReason) -> (wake: Vec<W>)
        requires
            old(self).holds(),
        ensures
            final(self).shutdown_right(&*old(self), why, wake),
    {
        proof {
            reveal(ExecutionState::shutdown_right);
        }
        let ghost start = *self;
        let how = self.end_now(why);
        self.stop(SessionFault::GivenUp);
        proof {
            start.lemma_engine_right();
            start.lemma_path_state();
            reveal(engine_right);
            self.lemma_stopped(start);
        }
        let mut wake: Vec<W> = Vec::new();
        // If a client holds the queue at this moment, the next release of tokens tries again
        // (`CheckedExecution::deliver_tokens`).
        let _done = self.intake.stop(&mut wake);
        let n = self.delivery.emit_ref().peek_next_id();
        proof {
            self.lemma_live_below();
        }
        let mut q: u64 = 0;
        while q < n
            invariant
                self.holds() && self.grew(&start) && !self.running() && !(how is Done),
                self.no_new_step(&start) && self.history() == start.history() && self.submitted()
                    == start.submitted(),
                self.stopped_for() == match start.stopped_for() {
                    Some(why) => Some(why),
                    None => Some(SessionFault::GivenUp),
                },
                q <= n,
                // Every request that is served has a number below the next one
                // (`Emitter::lemma_live_admitted`), and those below `q` are over.
                forall|p: ReqId| #[trigger] self.live(p) ==> q <= p.0 < n && start.live(p),
                forall|p: ReqId| #[trigger]
                    start.live(p) && !self.live(p) ==> self.end_of(p) == Some(how),
            decreases n - q,
        {
            let ghost before = *self;
            self.end_with(q, how);
            proof {
                lemma_grew_trans(start, before, *self);
                assert forall|p: ReqId| #[trigger] self.live(p) implies q + 1 <= p.0 < n
                    && start.live(p) by {
                    assert(p != ReqId(q));
                    assert(before.live(p));
                    assert(ReqId(p.0) == p);
                }
                assert forall|p: ReqId| #[trigger]
                    start.live(p) && !self.live(p) implies self.end_of(p) == Some(how) by {
                    if !before.live(p) {
                        assert(before.end_of(p) == Some(how));
                    } else {
                        assert(p == ReqId(q));
                    }
                }
            }
            q += 1;
        }
        wake
    }

    /// Every request that is served has a number that was given out.
    proof fn lemma_live_below(&self)
        requires
            self.holds(),
        ensures
            forall|p: ReqId| #[trigger] self.live(p) ==> p.0 < self.delivery.emitter().next_id(),
    {
        let w = self.lemma_a_run();
        let (h, e) = (self.handle, self.delivery.emitter());
        assert(e.inv(&h.rule())) by {
            reveal(ExecutionState::run_holds);
            reveal(delivery_right);
            self.delivery.lemma_emit::<L::Ops, R>(
                &h.outputs(),
                &h.rule(),
                h.steps().schema(),
                self.stitched(w),
            );
        }
        assert forall|p: ReqId| #[trigger] self.live(p) implies p.0 < e.next_id() by {
            e.lemma_live_admitted::<L::Ops, R>(&h.rule(), p);
        }
    }

    /// **Closes the devices**, after ending what `shutdown` would have ended. The clients to wake
    /// are dropped: they are gone with the server.
    pub(super) fn close(self) -> (r: CloseAnswer<Self>)
        requires
            self.holds(),
        ensures
            self.close_right(r.1@, r.0),
    {
        proof {
            reveal(ExecutionState::close_right);
        }
        proof {
            reveal(ExecutionState::shutdown_right);
        }
        let mut s = self;
        let _wake = s.shutdown(RequestEndReason::Shutdown);
        let last = Ghost(s);
        proof {
            lemma_later_devices(self.path.view(), s.path.view());
        }
        proof {
            s.lemma_path_inv();
        }
        let ghost devs_held = s.path.view().sides.devices();
        // The clients are gone, so nobody asks for what is still in flight.
        s.path.mark_lost();
        let (ended, _) = s.path.close();
        proof {
            if ended is Ok {
                lemma_rest_closes(devs_held, ended->Ok_0);
            }
        }
        proof {
            if ended is Ok {
                lemma_closes_same(self.devices(), last@.devices(), ended->Ok_0);
            }
        }
        (
            match ended {
                Ok(c) => Ok(c),
                Err(at) => Err(SessionFault::Device(at)),
            },
            last,
        )
    }
}

} // verus!
