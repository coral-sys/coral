//! The calls of a running session that only look ([`ExecutionState`]), the names it gives out, and
//! how it stops. A look changes nothing, so it needs only the clauses of the state (`state_holds`).
//! `give_up` is one turn (`steps::observe::lost`).
#[cfg(verus_keep_ghost)]
use super::proved::{
    learned_kept::{lemma_feeds_linked, lemma_learned_told, lemma_told_before},
    readouts_run::lemma_lost_all,
};
#[cfg(verus_keep_ghost)]
use super::clauses::*;
use super::names::*;
#[cfg(verus_keep_ghost)]
use super::steps::{
    observe::{engine_learned_collected, empty_collected, lost},
    quiet::{engine_and_pages_same, lemma_small_holds},
    run::SessionTransition,
};
use super::*;
use coral_runtime_execution::session::control::admission;
use coral_runtime_table_checks::staged_facts::row_lists::RowLists;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{apart_rows::lemma_pages_same, lemma_input_edge};
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::{
    count_allocatable_units, CallErr, StepSlot, StepHandle, CallRefusal,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{calls::lemma_later_same, groups::lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::lemma_output_waits;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::StepFact;
use coral_spec::serving::request::ReqId;
use coral_runtime_plugin::plugin::out_row::StepOutput;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::u32_bytes;
#[cfg(verus_keep_ghost)]
use super::calls::{describes_chain_store, is_engine_store, single_token};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;

verus! {

/// Four bytes, the lowest first, are the token ID that they encode.
proof fn lemma_token_id_again(b: Seq<u8>, w: u32)
    requires
        b.len() == 4,
        w == b[0] + b[1] * 256 + b[2] * 65536 + b[3] * 16777216,
    ensures
        u32_bytes(w) == b,
{
    let (x, y, z) = (b[1] + b[2] * 256 + b[3] * 65536, b[2] + b[3] * 256, b[3] as int);
    lemma_fundamental_div_mod_converse(w as int, 256, x, b[0] as int);
    lemma_fundamental_div_mod_converse(w as int / 256, 256, y, b[1] as int);
    lemma_fundamental_div_mod_converse(w as int / 256 / 256, 256, z, b[2] as int);
    assert(u32_bytes(w) =~= b);
}

/// The token ID in `b`, if `b` has 32 bits, or 64 bits of which the upper half is zero.
fn read_token_id(b: &[u8]) -> (w: Option<u32>)
    ensures
        w matches Some(w) ==> b@ == u32_bytes(w) || b@ == u32_bytes(w) + seq![0u8, 0u8, 0u8, 0u8],
{
    let n = b.len();
    let high = n == 8 && (b[4] != 0 || b[5] != 0 || b[6] != 0 || b[7] != 0);
    if n != 4 && n != 8 || high {
        return None;
    }
    let w = b[0] as u32 + b[1] as u32 * 256 + b[2] as u32 * 65536 + b[3] as u32 * 16777216;
    proof {
        lemma_token_id_again(b@.take(4), w);
        if n == 4 {
            assert(b@.take(4) =~= b@);
        } else {
            assert(b@ =~= u32_bytes(w) + seq![0u8, 0u8, 0u8, 0u8]);
        }
    }
    Some(w)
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
    /// **A session in which nothing changed** is later than itself, and it also satisfies the
    /// statement that only its engine's part changed.
    pub(super) proof fn lemma_unchanged_session(&self)
        requires
            self.holds(),
        ensures
            self.grew(self) && self.only_engine(self),
            self.no_new_step(self) && self.same_clients(self),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        reveal(ExecutionState::state_holds);
        lemma_state(self.path.view(), self.path.startup().served().d());
        lemma_later_same(self.path.view());
        Emitter::lemma_extends_refl(&self.delivery.emitter());
        reveal(reqs_later);
        reveal(requests_kept);
        reveal(took_later);
    }

    /// Whether a name that carries the number `session` is this session's.
    fn is_ours(&self, session: u64) -> (b: bool)
        ensures
            b == (session == self.session_num),
    {
        session == self.session_num
    }

    /// Refused once the session has stopped.
    pub(super) fn check_runs(&self) -> (r: Result<(), CallErr>)
        ensures
            r == if self.running() {
                Ok::<(), CallErr>(())
            } else {
                Err::<(), CallErr>(CallErr::Refused(CallRefusal::Faulted))
            },
    {
        let stopped = self.fault.is_some();
        if stopped {
            Err(CallErr::Refused(CallRefusal::Faulted))
        } else {
            Ok(())
        }
    }

    /// The live step that `n` names, or why there is none.
    pub(super) fn step_token(&self, n: StepName) -> (r: Result<StepHandle, CallErr>)
        requires
            self.holds(),
        ensures
            self.step_token_right(n, r),
    {
        proof {
            self.lemma_engine_inv();
        }
        self.check_runs()?;
        match self.handle.step_at(n.session, StepSlot(n.slot), n.generation) {
            Ok(t) => {
                proof {
                    self.lemma_step_of(n, t);
                }
                Ok(t)
            },
            Err(why) => Err(CallErr::Refused(why)),
        }
    }

    /// Whether a client asked for something that no call has let in yet.
    pub(super) fn somebody_waits(&self) -> (b: bool) {
        self.intake.waiting() > 0
    }

    /// The clients' end of the queue.
    pub(super) fn intake(&self) -> (f: SubmissionSender<W>)
        requires
            self.holds(),
        ensures
            self.intake_ensures(f),
    {
        proof {
            reveal(ExecutionState::state_holds);
            reveal(queue_right);
        }
        self.intake.front()
    }

    /// Invocation `invocation` has finished, and its outputs are here.
    pub(super) fn is_complete(&self, invocation: InvocationId) -> (b: bool)
        requires
            self.holds(),
        ensures
            self.is_complete_right(invocation, b),
    {
        invocation.0 < ReadoutCalls::collected(&self.reads)
    }

    /// `CheckedExecution::was_good`.
    pub(super) fn was_good(&self, p: PendingOutputName) -> (b: bool)
        requires
            self.holds(),
        ensures
            b ==> self.good_late(p) || self.good_waits(p),
            self.good_late(p) ==> b,
    {
        if !self.is_ours(p.session) {
            return false;
        }
        // An output can wait for a request that is over only if there is a note of how a request
        // ended.

        if !self.ends.is_empty() {
            proof {
                self.lemma_waiting_formed();
            }
            if self.reads.is_good_over(
                p.record,
                p.index,
                self.delivery.emit_ref(),
                self.handle.rule_ref(),
            ) {
                assert((|q: ReqId| self.live(q)) =~= (|q: ReqId|
                    self.delivery.emitter().request_is_served(q)));
                return true;
            }
        }
        let mut i: usize = 0;
        while i < self.late.len()
            invariant
                i <= self.late@.len() && p.session == self.session_num,
                forall|j: int| 0 <= j < i ==> #[trigger] self.late@[j] != (p.record, p.index),
            decreases self.late@.len() - i,
        {
            if self.late[i].0 == p.record && self.late[i].1 == p.index {
                assert(self.late@[i as int] == (p.record, p.index));
                return true;
            }
            i += 1;
        }
        false
    }

    /// **How many of the proposed tokens a batched request may take**: those before the first one
    /// that is not a token of the decode rule. The caller puts these into its batched request and
    /// leaves out the rest, so it knows how many steps the batched request has. A batched request
    /// with a proposed token outside the rule is refused whole (`submit_plan`), whether its caller
    /// asked here or not.
    pub(super) fn fitting(&self, proposed_tokens: &[u32]) -> (n: usize)
        requires
            self.holds(),
        ensures
            self.valid_proposed_prefix_ensures(proposed_tokens@, n),
    {
        proof {
            assert(self.handle.rule() == self.path.startup().step_rule()) by {
                reveal(ExecutionState::state_holds);
                reveal(super::clauses::engine_right);
            }
        }
        let rule = self.handle.rule_ref();
        let mut n: usize = 0;
        while n < proposed_tokens.len()
            invariant
                n <= proposed_tokens@.len(),
                *rule == self.startup().step_rule(),
                forall|i: int|
                    0 <= i < n ==> rule.valid_set().contains(
                        single_token(#[trigger] proposed_tokens@[i]),
                    ),
            decreases proposed_tokens@.len() - n,
        {
            let one = [proposed_tokens[n]];
            // One token needs no allocation. That matters here: this runs between the end of a step
            // and the next launch.
            let t = StepOutput::of_u32s(&one);
            proof {
                assert(one@ =~= seq![proposed_tokens@[n as int]]);
                assert(t@ == single_token(proposed_tokens@[n as int]));
            }
            if !rule.valid(&t.as_ref()) {
                return n;
            }
            n += 1;
        }
        n
    }

    /// Whether request `q` is one of this session's and is not over, also if its client left.
    pub(super) fn serves(&self, q: ReqName) -> (b: bool)
        requires
            self.holds(),
        ensures
            b == (q.session == self.number() && self.live(ReqId(q.number))),
    {
        q.session == self.session_num && self.delivery.emit_ref().is_live(&ReqId(q.number))
    }

    /// The output `n`, if it waits and is one token ID, of 32 or of 64 bits.
    pub(super) fn waiting_token_id(&self, n: HostOutputName) -> (w: Option<u32>)
        requires
            self.holds(),
        ensures
            w matches Some(w) ==> self.undelivered_output_is_token(n, w),
    {
        proof {
            reveal(ExecutionState::state_holds);
        }
        if n.session != self.session_num {
            return None;
        }
        let x = ReadoutCalls::find(&self.reads, n.number)?;
        let t = x.out.as_ref();
        let w = read_token_id(t.bytes)?;
        proof {
            assert(self.reads.output(n.number) == Some(*x) && self.reads.given(n.number));
            assert(x.out@.bytes == t.bytes@);
        }
        Some(w)
    }

    /// The session is `old`, but some of its steps may know their token since.
    pub(super) closed spec fn only_read(&self, old: Self) -> bool {
        &&& *self == (ExecutionState { handle: self.handle, ..old })
        &&& self.handle.only_read(old.handle)
    }

    /// **The session is `a` after a step was told of the output `n`**: that step knows its tokens
    /// now, those of the step that gave `n` and then the token that `n` is. Or no step knows more
    /// than before. Whatever else is told of a step is the same.
    pub(super) closed spec fn learned_from(&self, a: Self, n: HostOutputName) -> bool {
        &&& self.only_read(a)
        &&& (forall|u: StepHandle| #[trigger]
            self.handle.steps().fact(u) == a.handle.steps().fact(u)) || exists|
            t: StepHandle,
            before: StepHandle,
        | #[trigger]
            a.told_of(*self, t, before, n)
    }

    /// The step `t` was told of the output `n`, which `before` gave, and is one step behind it.
    closed spec fn told_of(
        self,
        b: Self,
        t: StepHandle,
        before: StepHandle,
        n: HostOutputName,
    ) -> bool {
        let (x, y) = (self.handle.steps(), b.handle.steps());
        &&& self.waiting(n) is Some && self.reads.output(n.number) is Some
        &&& x.fact(before) is Some && x.fact(t) is Some
        &&& x.fact(before)->0.step == Some(StepId(self.reads.output(n.number)->0.note.step as nat))
            && x.fact(before)->0.token_ids is Some
        &&& ({
            let token_id = self.reads.output(n.number)->0.out@.bytes.take(4);
            y.fact(t) == Some(
                StepFact {
                    token_ids: Some(x.fact(before)->0.token_ids->0 + token_id),
                    fed: Some(token_id),
                    ..x.fact(t)->0
                },
            )
        })
        &&& forall|u: StepHandle| u.place() != t.place() ==> #[trigger] y.fact(u) == x.fact(u)
    }

    /// What does not change when only tokens of steps were read: the requests, what the clients
    /// have had and which of them are served, and each output that waits.
    pub(super) proof fn lemma_only_read(&self, old: Self)
        requires
            self.only_read(old),
        ensures
            self.submitted() == old.submitted() && self.history() == old.history(),
            forall|n: HostOutputName, w: u32| #[trigger]
                self.undelivered_output_is_token(n, w) == old.undelivered_output_is_token(n, w),
            forall|q: ReqId| #[trigger] self.live(q) == old.live(q),
    {
    }

    /// A step that was told of an output is all that changed.
    pub(super) proof fn lemma_learned_from(&self, a: Self, n: HostOutputName)
        requires
            self.learned_from(a, n),
        ensures
            self.only_read(a),
    {
    }

    /// Nothing was read since: and twice is as once.
    pub(super) proof fn lemma_only_read_since(a: Self, b: Self, c: Self)
        ensures
            a.only_read(a),
            b.only_read(a) && c.only_read(b) ==> c.only_read(a),
    {
        a.handle.lemma_only_read_since(b.handle, c.handle);
    }

    /// **The step `t` learns the token that it took on the device**: the output `n`, which the step
    /// `before` gave and which waits for its client. `false`: `t` does not know its token.
    pub(super) fn learn_token(&mut self, t: StepName, before: StepName, n: HostOutputName) -> (b:
        bool)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).learned_from(
                *old(self),
                n,
            ),
            final(self).submitted() == old(self).submitted() && final(self).history() == old(
                self,
            ).history(),
    {
        let ghost old = *self;
        proof {
            old.lemma_unchanged_session();
            old.lemma_engine_inv();
            Self::lemma_only_read_since(old, old, old);
            assert(readouts_holds(old.reads)) by {
                reveal(ExecutionState::state_holds);
            }
        }
        // Nothing is learned once the session has stopped: a stopped run may lack its last steps.
        if self.fault.is_some() {
            return false;
        }
        let Some(token_id) = self.waiting_token_id(n) else {
            return false;
        };
        let (Some(t), Some(before)) = (self.token_of(t), self.token_of(before)) else {
            return false;
        };
        // The output has to be the one that `before` gave, not another request's.
        let Some(x) = ReadoutCalls::find(&self.reads, n.number) else {
            return false;
        };
        let from = x.note.step;
        if self.handle.step_number(&before) != Some(from) {
            return false;
        }
        let bytes = [
            (token_id % 256) as u8,
            (token_id / 256 % 256) as u8,
            (token_id / 256 / 256 % 256) as u8,
            (token_id / 256 / 256 / 256) as u8,
        ];
        proof {
            let whole = old.reads.output(n.number)->0.out@.bytes;
            assert(bytes@ =~= u32_bytes(token_id));
            assert(whole.take(4) =~= bytes@);
        }
        // What the step learns has to mean what the output means, as at a fed link.
        if self.handle.schema().rule.feed.is_none() || !self.handle.reads_as(
            x.out.as_ref(),
            &bytes,
        ) {
            return false;
        }
        let ghost output = *x;
        proof {
            let w = old.lemma_a_run();
            lemma_output_waits(old.reads, n.number);
            lemma_feeds_linked(old, w);
            lemma_told_before(old, w, output, before, bytes@);
        }
        let r = self.handle.learn_token(&t, &before, &bytes);
        proof {
            self.handle.lemma_only_read(old.handle);
            assert forall|w: Served| #[trigger] old.is_run(w) implies learned_right(
                self.handle.steps(),
                w,
                old.links(),
            ) by {
                lemma_learned_told(old, self.handle.steps(), w, output, before, bytes@);
            }
            self.lemma_engine_transition(old);
            assert(self.only_read(old));
            if r is Ok {
                assert(old.told_of(*self, t, before, n));
            }
        }
        r.is_ok()
    }

    /// Whether the output `n` waits and is one that the step rule may keep (`StepRule::valid`),
    /// whatever it is made of.
    pub(super) fn waits_valid(&self, n: HostOutputName) -> (b: bool)
        requires
            self.holds(),
        ensures
            b ==> self.valid_waits(n),
    {
        proof {
            reveal(ExecutionState::state_holds);
            self.lemma_waiting_formed();
        }
        if n.session != self.session_num {
            return false;
        }
        match ReadoutCalls::find(&self.reads, n.number) {
            Some(x) => {
                proof {
                    lemma_output_waits(self.reads, n.number);
                }
                self.handle.rule_ref().valid(&x.out.as_ref())
            },
            None => false,
        }
    }

    /// The request is served and its client is there.
    pub(super) fn is_live(&self, q: ReqName) -> (b: bool)
        requires
            self.holds(),
        ensures
            self.is_live_right(q, b),
    {
        self.is_ours(q.session) && self.delivery.emit_ref().has_client(&ReqId(q.number))
    }

    /// The request's client has room for one more output than those in flight.
    pub(super) fn can_reserve(&self, q: ReqName) -> (b: bool)
        requires
            self.holds(),
        ensures
            self.can_reserve_right(q, b),
    {
        self.is_ours(q.session) && self.delivery.emit_ref().can_reserve(&ReqId(q.number))
    }

    /// How often a client held its list of tokens when the session tried to take it. For statistics
    /// only.
    pub(super) fn lists_busy(&self) -> (n: u64)
        requires
            self.holds(),
    {
        self.delivery.emit_ref().lists_busy()
    }

    /// For each plan whose blocks are asked for facts that no law gives, the plan's index and the
    /// number of such facts. For statistics only.
    pub(super) fn facts_asked(&self) -> (n: Vec<(usize, usize)>)
        requires
            self.holds(),
    {
        self.path.facts_asked()
    }

    /// For each plan the places of its two lists of rows. For the scheduler only: nothing rests on
    /// it, since the session counts each step again before a launch.
    pub(super) fn row_lists(&self) -> (r: Result<Vec<Option<RowLists>>, &'static str>)
        requires
            self.holds(),
    {
        self.path.row_lists()
    }

    /// What linking a step needs of the step schema. `None`: the session has stopped.
    #[allow(clippy::manual_map, reason = "a closure would need a specification of its own")]
    pub(super) fn shape(&self) -> (g: Option<GraphShape>)
        requires
            self.holds(),
        ensures
            self.step_link_interface_ensures(g),
    {
        proof {
            reveal(ExecutionState::step_link_interface_ensures);
            self.lemma_engine_inv();
            self.handle.lemma_schema();
            lemma_input_edge(self.handle.steps().schema());
        }
        if self.fault.is_some() {
            return None;
        }
        let g = self.handle.schema();
        let mut edges: Vec<u64> = Vec::with_capacity(g.edges.len());
        let mut i: usize = 0;
        while i < g.edges.len()
            invariant
                i <= g.edges@.len() && edges@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] edges@[k] == g.edges@[k].id,
            decreases g.edges@.len() - i,
        {
            edges.push(g.edges[i].id);
            i += 1;
        }
        let read = self.handle.chain_stores_ref();
        let mut stores: Vec<StoreRoom> = Vec::with_capacity(read.len());
        i = 0;
        while i < read.len()
            invariant
                read@ == self.handle.chain_stores() && i <= read@.len() && stores@.len() == i,
                forall|k: int|
                    0 <= k < stores@.len() ==> is_engine_store(read@, #[trigger] stores@[k]),
            decreases read@.len() - i,
        {
            let width = if read[i].width > u32::MAX as usize {
                u32::MAX
            } else {
                read[i].width as u32
            };
            let x = StoreRoom {
                store: read[i].store.0,
                cells: read[i].size,
                units: count_allocatable_units(
                    read[i].units as u64,
                    read[i].reserved_pages as u64,
                ) as u32,
                width,
                window: read[i].window,
            };
            let mut at = stores.len();
            while at > 0 && stores[at - 1].store > x.store
                invariant
                    at <= stores@.len(),
                decreases at,
            {
                at -= 1;
            }
            let ghost before = stores@;
            stores.insert(at, x);
            proof {
                assert(describes_chain_store(read@[i as int], x) && is_engine_store(read@, x));
                assert forall|k: int| 0 <= k < stores@.len() implies is_engine_store(
                    read@,
                    #[trigger] stores@[k],
                ) by {
                    if k < at {
                        assert(stores@[k] == before[k]);
                    } else if k > at {
                        assert(stores@[k] == before[k - 1]);
                    }
                }
            }
            i += 1;
        }
        let feed = match &g.rule.feed {
            Some(f) => Some(f.at as u64),
            None => None,
        };
        Some(GraphShape { edges, chain: g.chain as u64, feed, stores })
    }

    /// The request that a step belongs to. For a step of a later run it is the client's request.
    pub(super) fn request_of(&self, n: StepName) -> (q: Option<ReqName>)
        requires
            self.holds(),
        ensures
            self.request_of_right(n, q),
    {
        let t = self.token_of(n)?;
        proof {
            self.lemma_step_of(n, t);
        }
        let q = self.handle.request_of(&t)?;
        // A later run belongs to its client's request: no caller knows the run's own number.
        Some(ReqName { session: self.session_num, number: self.handle.client_of(&q).0 })
    }

    /// The number of tokens in the input of the request that `root` names.
    pub(super) fn input_token_count(&self, root: StepName) -> (n: Option<u64>)
        requires
            self.holds(),
        ensures
            self.input_token_count_ensures(root, n),
    {
        proof {
            self.lemma_engine_inv();
        }
        let t = self.token_of(root)?;
        proof {
            self.lemma_step_of(root, t);
        }
        let token_ids = self.handle.input_token_ids(&t)?;
        let w = self.handle.step_input_bytes();
        if w == 0 {
            return None;
        }
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(token_ids@.len() as int, w as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(
                w as int,
                token_ids@.len() as int / w as int,
            );
        }
        Some((token_ids.len() / w) as u64)
    }

    /// The most tokens that the request that `root` names can come to. `None`: give it no slot.
    pub(super) fn max_places(&self, root: StepName) -> (n: Option<u64>)
        requires
            self.holds(),
        ensures
            self.max_tokens_of_request_ensures(root, n),
    {
        let t = self.token_of(root)?;
        proof {
            self.lemma_step_of(root, t);
            let w = self.lemma_a_run();
            reveal(ExecutionState::run_holds);
            reveal(delivery_right);
            self.delivery.lemma_emit(
                &self.handle.outputs(),
                &self.handle.rule(),
                self.handle.steps().schema(),
                self.stitched(w),
            );
        }
        // A later run may have as many tokens as its client's request.
        let q = self.handle.request_of(&t)?;
        let c = self.client_of(q.0)?;
        admission::max_places::<L::Ops, R, W>(self.delivery.emit_ref(), &self.handle, &ReqId(c))
    }

    /// Why the session cannot go on. `None`: it can.
    pub(super) fn broken(&self) -> (why: Option<SessionFault>)
        requires
            self.holds(),
        ensures
            self.session_stop_reason_ensures(why),
    {
        self.fault
    }

    /// The most steps a request may have.
    pub(super) fn most_places(&self) -> (n: u64)
        requires
            self.holds(),
        ensures
            self.max_request_steps_ensures(n),
    {
        self.delivery.emit_ref().max_request_steps_allowed()
    }

    /// **Stops the session for good**, because the caller cannot go on with it. An earlier reason
    /// is kept.
    pub(super) fn give_up(&mut self)
        requires
            old(self).holds(),
        ensures
            final(self).give_up_ensures(&*old(self)),
    {
        let ghost old = *self;
        proof {
            old.lemma_engine_inv();
        }
        self.stop(SessionFault::GivenUp);
        proof {
            self.lemma_stopped(old);
        }
    }

    /// **A stop between two calls keeps the invariant**: no wait was under way.
    pub(super) proof fn lemma_stopped(&self, old: Self)
        requires
            old.holds(),
            old.fault is Some ==> *self == old,
            old.fault is None ==> *self == (ExecutionState {
                fault: self.fault,
                handle: self.handle,
                ..old
            }) && self.fault is Some && engine_and_pages_same(old.handle, self.handle)
                && self.handle.broken() && self.handle.inv(),
        ensures
            self.holds() && self.grew(&old),
            self.no_new_step(&old) && self.same_clients(&old),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        let w = old.lemma_a_run();
        if old.fault is None {
            let t = SessionTransition { old, new: *self, w, w2: w };
            old.lemma_unchanged_session();
            assert(lost(t)) by {
                reveal(ExecutionState::state_holds);
                reveal(lost);
                reveal(watermark_right);
                let (x, c) = (old.reads, old.reads.collected());
                assert(x.flights().skip(0) =~= x.flights());
                assert(empty_collected(x, x, 0));
                lemma_pages_same(old.handle.pages());
                assert(engine_learned_collected(old.handle, self.handle, c));
            }
            lemma_lost_all(t);
            lemma_small_holds::<P, L, R, F, B, K, W>(t);
        } else {
            old.lemma_unchanged_session();
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::read_token_id;

    /// Every served sampler gives token IDs of 64 bits, and the small graphs of the tests give 32
    /// bits.
    #[test]
    fn a_token_id_has_32_bits_or_64() {
        assert_eq!(read_token_id(&[1, 2, 3, 4]), Some(0x0403_0201));
        assert_eq!(read_token_id(&[1, 2, 3, 4, 0, 0, 0, 0]), Some(0x0403_0201));
        assert_eq!(read_token_id(&[255; 4]), Some(u32::MAX));
        // Such a value is no token of a vocabulary, and neither is one half of it.
        assert_eq!(read_token_id(&[1, 0, 0, 0, 1, 0, 0, 0]), None);
        assert_eq!(read_token_id(&[1, 2, 3]), None);
        assert_eq!(read_token_id(&[]), None);
    }
}
