//! **What a submission holds and notes beside the path's call**: a place in the client's queue for
//! each output (`reserve_all`), the notes that delivery reads (`notes_of`), the requests that begin
//! (`note_begun`), the buffer part used (`note_buffer_use`), the names of the steps (`added`).
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
use super::super::names::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::{parents_moved_to_client, client_note, output_of};
use super::super::preempt::GhostResumptions;
use super::super::*;
use super::checks::BufferPartEntry;
#[cfg(verus_keep_ghost)]
use super::linked::{
    later_batched_requests, lemma_emit_count, lemma_record_below_all, last_of,
    first_outputs_all_noted,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::linked_steps::step_input_taken;
use super::linked::LinkedBatchedRequests;
use super::parts::*;
use super::ready::SentBatchedRequests;
use coral_runtime_execution::session::control::deliver::{NotedToken, StepNote};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{
    each_placed, lemma_cover_less, note_reqs, places_cover,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::for_session::only_places;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{
    lemma_next_first, link_ready, next_are, BatchedRequestNumbers,
};
use coral_runtime_execution::session::control::rows::InvocationPart;
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::ready;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{self, table_whole};
use coral_runtime_execution::session::control::{StepHandle, LinkInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
use coral_collections::few::Few;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{feeds_input_tokens, first_out_ok, parents_known};
use coral_runtime_session_tables::lineage::leaf_bytes;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StageId, StepId};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_inequality;
use vstd::multiset::Multiset;
use vstd::prelude::*;

verus! {

/// One of `notes` is the first output of request `q`.
fn has_first(notes: &[(StepNote, u32)], q: u64) -> (b: bool)
    ensures
        b == has_note(notes@, ReqId(q)),
{
    let mut i: usize = 0;
    while i < notes.len()
        invariant
            i <= notes@.len(),
            forall|j: int|
                0 <= j < i ==> !((#[trigger] notes@[j]).0.is_first_output && notes@[j].0.req.0
                    == q),
        decreases notes@.len() - i,
    {
        if notes[i].0.is_first_output && notes[i].0.req.0 == q {
            assert(notes@[i as int].0.req == ReqId(q));
            return true;
        }
        i += 1;
    }
    false
}

/// `m`, and `k` more of `q`.
pub(in crate::execution_state) open spec fn more_of(
    m: Multiset<ReqId>,
    q: ReqId,
    k: nat,
) -> Multiset<ReqId>
    decreases k,
{
    if k == 0 {
        m
    } else {
        more_of(m, q, (k - 1) as nat).insert(q)
    }
}

/// The client for whom request `q` runs: itself, unless it is a later run of a client's text.
pub(in crate::execution_state) open spec fn client(r: GhostResumptions, q: ReqId) -> ReqId {
    if r.whose.contains_key(q.0) {
        ReqId(r.whose[q.0])
    } else {
        q
    }
}

/// The outputs of the first `n` batched requests, each under its step's client: what `reserve_all`
/// holds a place for.
pub(in crate::execution_state) open spec fn emit_reqs(
    r: GhostResumptions,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    n: int,
) -> Multiset<ReqId>
    decreases n,
{
    if n <= 0 {
        Multiset::empty()
    } else {
        more_of(
            emit_reqs(r, xs, ends, n - 1),
            client(r, xs[n - 1].steps.req),
            ends[n - 1].gives.count as nat,
        )
    }
}

/// The requests of which `notes` marks a first output, each with its step.
pub(in crate::execution_state) open spec fn first_output_steps_in(
    notes: Seq<(StepNote, u32)>,
) -> Map<u64, usize>
    decreases notes.len(),
{
    if notes.len() == 0 {
        Map::empty()
    } else {
        let (m, x) = (first_output_steps_in(notes.drop_last()), notes.last().0);
        if x.is_first_output {
            m.insert(x.req.0, x.step)
        } else {
            m
        }
    }
}

/// How many outputs the first `n` batched requests give.
pub(in crate::execution_state) open spec fn outputs_given_below(
    ends: Seq<BatchedRequestEnds>,
    n: int,
) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        outputs_given_below(ends, n - 1) + ends[n - 1].gives.count
    }
}

/// **The notes are right for the lineage `b`**, in which the batched requests are linked: one for
/// each of their outputs, in order (`sent_notes`), each of a step that is not one of the first
/// `n0`. No two are marked as the first output of one request.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn notes_as(
    b: Lineage,
    at: (LinksV, GhostResumptions),
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    kind: SubmittedAs,
    begun: Map<u64, usize>,
    notes: Seq<(StepNote, u32)>,
) -> bool {
    &&& notes.len() == outputs_of(kind) && note_reqs(notes) == emit_reqs(
        at.1,
        xs,
        ends,
        xs.len() as int,
    )
    &&& forall|i: int|
        0 <= i < notes.len() ==> client_note(b, at.0, at.1, (#[trigger] notes[i]).0) && output_of(
            kind,
            i,
            notes[i].0,
        )
    &&& forall|i: int, j: int|
        0 <= i < j < notes.len() ==> (#[trigger] notes[i]).0.step != (#[trigger] notes[j]).0.step
    &&& forall|i: int|
        0 <= i < notes.len() && (#[trigger] notes[i]).0.is_first_output ==> !begun.contains_key(
            notes[i].0.req.0,
        )
    &&& forall|i: int, j: int|
        0 <= i < j < notes.len() && (#[trigger] notes[i]).0.is_first_output && (
        #[trigger] notes[j]).0.is_first_output ==> notes[i].0.req != notes[j].0.req
}

/// Every note is of a new step: one that is not of the first `n0`.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn notes_new(
    notes: Seq<(StepNote, u32)>,
    n0: nat,
) -> bool {
    forall|i: int| 0 <= i < notes.len() ==> n0 <= (#[trigger] notes[i]).0.step
}

/// **No request that begins is left out** (`sent_begins`). Take a batched request with an output,
/// whose last step may be its request's first output step, of a request that has none before the
/// record: it has a note that is marked as the first output of that request. The end of a later
/// run's prompt gives no output, so no request begins there.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn no_first_output_missing(
    b: Lineage,
    lk: LinksV,
    o: (Ragged<StepHandle>, Seq<BatchedRequestEnds>),
    begun: Map<u64, usize>,
    notes: Seq<(StepNote, u32)>,
) -> bool {
    forall|r: int|
        0 <= r < o.0@.len() && o.1[r].gives.count > 0 ==> (b.fact(
            (#[trigger] o.0@[r]).last(),
        ) matches Some(f) && (f.step is Some && !begun.contains_key(f.req.0)
            && b.requests().reqs[f.req].last is Some && first_out_ok(
            b.requests(),
            b.step_graph(),
            lk,
            f.req,
            b.requests().reqs[f.req].last->0,
            f.step->0,
        ) ==> has_note(notes, f.req)))
}

/// Request `q` has a note that is marked as its first output.
pub(in crate::execution_state) open spec fn has_note(
    notes: Seq<(StepNote, u32)>,
    q: ReqId,
) -> bool {
    exists|i: int|
        0 <= i < notes.len() && (#[trigger] notes[i]).0.is_first_output && notes[i].0.req == q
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
    /// The queues are those of `old` with one more place for each entry of `m`.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn places_held(
        &self,
        old: Self,
        w: Served,
        m: Multiset<ReqId>,
    ) -> bool {
        let (h, d0, d1) = (old.handle, old.delivery, self.delivery);
        &&& d1.inv(&h.outputs(), &h.rule(), h.steps().schema(), old.stitched(w)) && only_places(
            d0,
            d1,
        )
        &&& forall|q: ReqId| #[trigger] m.count(q) > 0 ==> d0.emitter().request_is_served(q)
        &&& forall|q: ReqId| #[trigger]
            d1.emitter().reserved_places(q) == d0.emitter().reserved_places(q) + m.count(q)
        &&& forall|n: Multiset<ReqId>| #[trigger]
            each_placed(d0.emitter(), n) ==> each_placed(d1.emitter(), n.add(m))
        &&& forall|n: Multiset<ReqId>| #[trigger]
            places_cover(d0.emitter(), n) ==> places_cover(d1.emitter(), n) && places_cover(
                d1.emitter(),
                n.add(m),
            )
    }

    // ------------------------------------------------------------ The places
    /// Holds `n` more places in the queue of request `q`. `false`: there was no room for one, and
    /// those held here before it were given back. `m`: the requests for which places were held
    /// since the session `was`.
    fn hold_queue_places(
        &mut self,
        q: &ReqId,
        n: usize,
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
        Ghost(m): Ghost<Multiset<ReqId>>,
    ) -> (b: bool)
        requires
            old(self).handle == was.handle && was.handle.inv() && *old(self) == (ExecutionState {
                delivery: old(self).delivery,
                ..was
            }),
            old(self).places_held(was, w, m),
        ensures
            *final(self) == (ExecutionState { delivery: final(self).delivery, ..was }),
            final(self).places_held(
                was,
                w,
                if b {
                    more_of(m, *q, n as nat)
                } else {
                    m
                },
            ),
    {
        let mut j: usize = 0;
        while j < n
            invariant
                self.handle == was.handle && was.handle.inv() && *self == (ExecutionState {
                    delivery: self.delivery,
                    ..was
                }),
                j <= n,
                self.places_held(was, w, more_of(m, *q, j as nat)),
            decreases n - j,
        {
            let ghost (before, held) = (*self, more_of(m, *q, j as nat));
            if !self.handle.reserve_output_place(&mut self.delivery, q, Ghost(was.stitched(w))) {
                proof {
                    lemma_place_refused(was, before, *self, w, held);
                }
                self.give_back_queue_places(q, j, Ghost(was), Ghost(w), Ghost(m));
                return false;
            }
            proof {
                lemma_place_more(was, before, *self, w, held, *q);
            }
            j += 1;
        }
        true
    }

    /// Gives `n` places of request `q` back.
    fn give_back_queue_places(
        &mut self,
        q: &ReqId,
        n: usize,
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
        Ghost(m): Ghost<Multiset<ReqId>>,
    )
        requires
            old(self).handle == was.handle && was.handle.inv() && *old(self) == (ExecutionState {
                delivery: old(self).delivery,
                ..was
            }),
            old(self).places_held(was, w, more_of(m, *q, n as nat)),
        ensures
            *final(self) == (ExecutionState { delivery: final(self).delivery, ..was }),
            final(self).places_held(was, w, m),
    {
        let mut j = n;
        while j > 0
            invariant
                self.handle == was.handle && was.handle.inv() && *self == (ExecutionState {
                    delivery: self.delivery,
                    ..was
                }),
                self.places_held(was, w, more_of(m, *q, j as nat)),
            decreases j,
        {
            j -= 1;
            let ghost before = *self;
            self.handle.return_output_place(&mut self.delivery, q, Ghost(was.stitched(w)));
            proof {
                lemma_place_back(was, before, *self, w, more_of(m, *q, j as nat), *q);
            }
        }
    }

    /// **Holds a place in its client's queue for each output of the batched requests.** `false`:
    /// one has none, and every place that was held for the others was given back.
    pub(in crate::execution_state) fn reserve_all(
        &mut self,
        x: &ResolvedBatchedRequests,
        ends: &[BatchedRequestEnds],
        Ghost(w): Ghost<Served>,
    ) -> (b: bool)
        requires
            old(self).handle.inv(),
            old(self).delivery.inv(
                &old(self).handle.outputs(),
                &old(self).handle.rule(),
                old(self).handle.steps().schema(),
                old(self).stitched(w),
            ),
            ends@.len() == x.requests@.len(),
        ensures
            *final(self) == (ExecutionState { delivery: final(self).delivery, ..*old(self) }),
            final(self).places_held(
                *old(self),
                w,
                if b {
                    emit_reqs(old(self).resumptions(), x.requests@, ends@, x.requests@.len() as int)
                } else {
                    Multiset::empty()
                },
            ),
    {
        proof {
            self.lemma_none_placed(w);
        }
        let ghost was = *self;
        let mut i: usize = 0;
        while i < x.requests.len() && i < ends.len()
            invariant
                was == *old(self) && self.handle == was.handle && was.handle.inv() && ends@.len()
                    == x.requests@.len(),
                *self == (ExecutionState { delivery: self.delivery, ..was }),
                i <= x.requests@.len(),
                self.places_held(
                    was,
                    w,
                    emit_reqs(was.resumptions(), x.requests@, ends@, i as int),
                ),
            decreases x.requests@.len() - i,
        {
            let c = self.handle.client_of(&x.requests[i].steps.req);
            if !self.hold_queue_places(
                &c,
                ends[i].gives.count,
                Ghost(was),
                Ghost(w),
                Ghost(emit_reqs(was.resumptions(), x.requests@, ends@, i as int)),
            ) {
                while i > 0
                    invariant
                        self.handle == was.handle && was.handle.inv() && ends@.len()
                            == x.requests@.len(),
                        *self == (ExecutionState { delivery: self.delivery, ..was }),
                        i <= x.requests@.len(),
                        self.places_held(
                            was,
                            w,
                            emit_reqs(was.resumptions(), x.requests@, ends@, i as int),
                        ),
                    decreases i,
                {
                    i -= 1;
                    let c = self.handle.client_of(&x.requests[i].steps.req);
                    self.give_back_queue_places(
                        &c,
                        ends[i].gives.count,
                        Ghost(was),
                        Ghost(w),
                        Ghost(emit_reqs(was.resumptions(), x.requests@, ends@, i as int)),
                    );
                }
                return false;
            }
            i += 1;
        }
        true
    }

    /// Nothing is held yet.
    proof fn lemma_none_placed(&self, w: Served)
        requires
            self.delivery.inv(
                &self.handle.outputs(),
                &self.handle.rule(),
                self.handle.steps().schema(),
                self.stitched(w),
            ),
        ensures
            self.places_held(*self, w, Multiset::empty()),
    {
        let e = self.delivery.emitter();
        Emitter::<R::ReqState, W>::lemma_extends_refl(&e);
        assert forall|n: Multiset<ReqId>| #[trigger] n.add(Multiset::empty()) == n by {
            assert(n.add(Multiset::empty()) =~= n);
        }
    }

    /// **Before a record, a request that is served and has no entry in `begun` has no first output
    /// step** (`begun_right`, `table_whole`).
    pub(in crate::execution_state) proof fn lemma_none_begun(
        &self,
        w: Served,
        parts: Seq<InvocationPart>,
        x: ResolvedBatchedRequests,
        ends: Seq<BatchedRequestEnds>,
    )
        requires
            self.holds() && self.is_run(w) && self.fault is None,
            ready(self.handle, parts, x) && ends.len() == parts.len(),
            forall|q: ReqId| #[trigger]
                emit_reqs(self.resumptions(), x.requests@, ends, x.requests@.len() as int).count(q)
                    > 0 ==> self.delivery.emitter().request_is_served(q),
        ensures
            first_outputs_all_noted(
                self.handle.steps(),
                (self.links(), self.resumptions()),
                x.requests@,
                ends,
                self.begun@,
            ),
    {
        let xs = x.requests@;
        let (d, lk) = (self.handle.steps(), self.links());
        self.lemma_begun_known(w);
        reveal(first_outputs_all_noted);
        assert forall|i: int|
            0 <= i < xs.len() && ends[i].gives.count > 0 && !self.begun@.contains_key(
                (#[trigger] xs[i]).steps.req.0,
            ) && !self.resumptions().whose.contains_key(
                xs[i].steps.req.0,
            ) implies !request_table::has_first(
            d.requests(),
            d.step_graph(),
            lk,
            xs[i].steps.req,
        ) by {
            let q = xs[i].steps.req;
            assert(link_ready(d, parts[i].link) && next_are(
                d,
                parts[i].link,
                xs[i].steps.first as int,
                xs[i].steps,
            ));
            lemma_next_first(d, parts[i].link, xs[i].steps.first as int, xs[i].steps);
            d.lemma_linked_request_known(parts[i].link);
            lemma_emit_count(self.resumptions(), xs, ends, xs.len() as int, i);
        }
    }

    /// The same of one request, whether or not the record names it: a request that is registered
    /// and served, and has a first output step, has an entry in `begun`.
    proof fn lemma_begun_known(&self, w: Served)
        requires
            self.holds() && self.is_run(w) && self.fault is None,
        ensures
            self.handle.steps().inv(),
            forall|q: ReqId|
                self.handle.steps().requests().reqs.contains_key(q)
                    && self.delivery.emitter().request_is_served(q)
                    && #[trigger] request_table::has_first(
                    self.handle.steps().requests(),
                    self.handle.steps().step_graph(),
                    self.links(),
                    q,
                ) ==> self.begun@.contains_key(q.0),
    {
        let (d, lk) = (self.handle.steps(), self.links());
        assert(self.handle.inv() && self.ran() == d.step_graph().steps.len() && begun_right(
            self.begun@,
            self.table@,
            self.delivery.emitter(),
            false,
        )) by {
            self.lemma_engine_right();
            self.lemma_caught_up();
            self.lemma_begun_right();
            reveal(engine_right);
            reveal(caught_up);
        }
        self.handle.lemma_steps();
        assert(table_whole(w, lk, d.requests())) by {
            assert(self.run_holds(w));
            reveal(ExecutionState::run_holds);
            reveal(requests_right);
        }
        assert(w.m == self.table@ && w.r.step_graph == d.step_graph()) by {
            reveal(ExecutionState::is_run);
            assert(d.step_graph().steps.take(d.step_graph().steps.len() as int)
                =~= d.step_graph().steps);
        }
        assert forall|q: ReqId|
            d.requests().reqs.contains_key(q) && self.delivery.emitter().request_is_served(q)
                && #[trigger] request_table::has_first(
                d.requests(),
                d.step_graph(),
                lk,
                q,
            ) implies self.begun@.contains_key(q.0) by {
            lemma_record_below_all(d, lk, q);
            reveal(table_whole);
            assert(w.m.contains_key(q));
            reveal(begun_right);
        }
    }

    // ------------------------------------------------------------ The notes
    /// **The parents of a step as the note names them**: those that the step has, `ps`. Where a
    /// later run took in the last token delivered to its client, the step that gave that token
    /// stands in place of each.
    #[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
    fn parents_across_resumption(&self, q: u64, delivered: bool, ps: Few<Option<usize>>) -> (r: Few<
        Option<usize>,
    >)
        requires
            self.handle.inv(),
            delivered && self.resumptions().whose.contains_key(q)
                ==> self.resumptions().now.contains_key(self.resumptions().whose[q]),
        ensures
            r@ == if delivered && self.resumptions().whose.contains_key(q) {
                parents_moved_to_client(
                    ps@,
                    self.resumptions().now[self.resumptions().whose[q]].behind,
                )
            } else {
                ps@
            },
    {
        if !delivered {
            return ps;
        }
        let Some(c) = self.handle.later_for(q) else {
            return ps;
        };
        let Some(x) = self.runs.now.get(&c) else {
            return ps;
        };
        let mut to: Few<Option<usize>> = Few::new();
        let mut k: usize = 0;
        while k < ps.len()
            invariant
                k <= ps@.len() && to@.len() == k,
                to@ =~= parents_moved_to_client(ps@, x.behind).take(k as int),
            decreases ps@.len() - k,
        {
            to.push(
                match ps.as_slice()[k] {
                    Some(_) => Some(x.behind),
                    None => None,
                },
            );
            k += 1;
        }
        assert(to@ =~= parents_moved_to_client(ps@, x.behind));
        to
    }

    /// What delivery reads of one output of a batched request that was just linked. `at`: its step,
    /// which has number `step`.
    fn note_of(
        &self,
        at: &StepHandle,
        step: usize,
        req: u64,
        first: bool,
        fed: Option<NotedToken>,
    ) -> (r: Option<StepNote>)
        requires
            self.handle.inv(),
            self.handle.steps().fact(*at) matches Some(f) && f.step matches Some(s) && s.0 == step,
        ensures
            r is Some,
            r matches Some(n) ==> n.step == step && n.req.0 == req && n.is_first_output == first
                && n.fed == fed && n.stage
                == self.handle.steps().step_graph().steps[step as int].stage.0
                && coral_runtime_session_tables::lineage::parents_known(
                self.handle.steps().step_graph(),
                self.handle.steps().schema(),
                coral_spec::model::graph::StepId(step as nat),
                n.parents@,
            ),
    {
        let parents = self.handle.step_parents(at)?;
        Some(
            StepNote {
                step,
                req: ReqId(req),
                stage: self.handle.step_stage(at)?,
                parents,
                fed,
                is_first_output: first,
            },
        )
    }

    /// Whether request `q` has a first output from a record before this one.
    fn begun_before(&self, q: u64) -> (b: bool)
        ensures
            b == self.begun@.contains_key(q),
    {
        self.begun.contains_key(&q)
    }

    /// The token that output `j` of batched request `k` takes in, read from the request's link
    /// `part`: a fed one, or the last one that its client was given before. `None` inside: the step
    /// takes in none. The engine has the token whenever the link says so.
    fn fed_token(
        &self,
        part: &InvocationPart<'_>,
        j: usize,
        Ghost(c): Ghost<LinkedBatchedRequests<'_>>,
        Ghost(k): Ghost<int>,
        Ghost(notes): Ghost<Seq<(StepNote, u32)>>,
    ) -> (r: Option<Option<NotedToken>>)
        requires
            self.handle.inv() && c.lineage_after == self.handle.steps(),
            0 <= k < c.parts.len() && *part == c.parts[k] && j < c.ends[k].gives.count,
            c.fed_tokens_present(k) && c.batched_request_going(k, j as int, notes),
        ensures
            r is Some,
            match r->Some_0 {
                Some(v) => feeds_input_tokens(part.link) && step_input_taken(
                    c.lineage_before,
                    part.link,
                    c.ends[k].gives.first + j,
                ) == Some(v@),
                None => !feeds_input_tokens(part.link),
            },
    {
        proof {
            c.lemma_row_reads(k, j as int, notes);
        }
        let fed = match &part.link.take {
            LinkInputs::Fed { token_count: tokens, token_id } => {
                let form = self.handle.step_input_form();
                proof {
                    lemma_mul_inequality(j + 1, *tokens as int, form.width as int);
                }
                Some(
                    one_row(
                        form,
                        leaf_bytes(self.handle.schema().filler_bytes(), token_id),
                        j as u32,
                    )?,
                )
            },
            // The last token delivered to the client: the run gives its first token after it.
            LinkInputs::Delivered { root, hi, .. } => {
                let form = self.handle.step_input_form();
                proof {
                    // The root still has the delivered tokens, and there is at least one.
                    lemma_mul_inequality(1, *hi as int, form.width as int);
                    assert((*hi - 1) + 1 == *hi);
                }
                Some(one_row(form, self.handle.delivered_tokens(root)?, *hi - 1)?)
            },
            _ => None,
        };
        proof {
            if let LinkInputs::Delivered { root, lo, hi } = part.link.take {
                assert(lo + (c.ends[k].gives.first + j) == hi - 1);
            }
        }
        Some(fed)
    }

    /// The notes of batched request `i`'s outputs, after those of the batched requests before it.
    /// `known`: the linked batched requests. The token of a fed step is read from the batched
    /// request's link.
    fn push_output_notes(
        &self,
        v: SentBatchedRequests<'_, '_>,
        i: usize,
        o: &Ragged<StepHandle>,
        out: &mut Vec<(StepNote, u32)>,
        Ghost(known): Ghost<LinkedBatchedRequests<'_>>,
    ) -> (r: Option<()>)
        requires
            self.handle.inv() && self.begun@ == known.first_output_steps && self.resumptions()
                == known.runs && known.lineage_after == self.handle.steps(),
            i < v.parts@.len() && v.parts@.len() == v.x.requests@.len() == v.ends@.len()
                == o@.len(),
            known.parts == v.parts@ && known.numbers == v.x.requests@ && known.ends == v.ends@
                && known.added_steps == *o,
            known.rows_known() && known.fed_tokens_present(i as int) && known.noted(
                old(out)@,
                i as int,
                0,
            ),
        ensures
            r is Some,
            known.noted(final(out)@, i + 1, 0),
    {
        let ghost (c, batch_index) = (known, i as int);
        let (part, s, end, own) = (&v.parts[i], &v.x.requests[i].steps, &v.ends[i], o.row(i));
        let many = end.gives.count;
        proof {
            c.lemma_batched_request_goes(batch_index, out@);
            // A later run in a record is its client's newest one, so the client's last step is
            // there to be named.
            assert(c.runs_later(batch_index) ==> c.runs.now.contains_key(c.runs.whose[s.req.0]))
                by {
                reveal(LinkedBatchedRequests::rows_known);
                reveal(later_batched_requests);
                assert(c.numbers[batch_index].steps == *s);
            }
        }
        let mut j: usize = 0;
        while j < many
            invariant
                self.handle.inv() && self.begun@ == c.first_output_steps && self.resumptions()
                    == c.runs && c.lineage_after == self.handle.steps(),
                batch_index == i < c.parts.len() && *part == c.parts[batch_index] && *s
                    == c.numbers[batch_index].steps && *end == c.ends[batch_index] && own@
                    == c.added_steps@[batch_index],
                many == c.ends[batch_index].gives.count && j <= many,
                c.fed_tokens_present(batch_index) && c.batched_request_going(
                    batch_index,
                    j as int,
                    out@,
                ),
                c.runs_later(batch_index) ==> c.runs.now.contains_key(c.runs.whose[s.req.0]),
            decreases many - j,
        {
            proof {
                c.lemma_row_reads(batch_index, j as int, out@);
            }
            let ghost notes = out@;
            let fed = self.fed_token(part, j, Ghost(c), Ghost(batch_index), Ghost(notes))?;
            // The batched request's step tokens are those of its marked steps and then of its last
            // step; the last of them are its outputs'.
            let at = &own[own.len() - many + j];
            let step = s.first + end.gives.first + j;
            let first = end.first && !self.begun_before(s.req.0) && !has_first(
                out.as_slice(),
                s.req.0,
            );
            let note = self.note_of(at, step, s.req.0, first, fed)?;
            let ghost ps = note.parents@;
            let delivered = matches!(&part.link.take, LinkInputs::Delivered { .. });
            let who = self.handle.client_of(&ReqId(s.req.0));
            let note = StepNote {
                req: who,
                parents: self.parents_across_resumption(s.req.0, delivered, note.parents),
                ..note
            };
            proof {
                assert(note.parents@ == c.noted_parents(batch_index, ps));
                assert(c.numbers[batch_index].steps == *s && c.parts[batch_index].link == part.link
                    && c.ends[batch_index] == *end);
                assert(note.step < c.lineage_after.step_graph().steps.len()) by {
                    self.handle.lemma_steps();
                    self.handle.steps().lemma_step_in_run(*at);
                }
                assert(note.step == c.out_of(batch_index, j as int));
                assert(note.req == client(c.runs, c.numbers[batch_index].steps.req));
                assert(c.lineage_after.step_graph().steps[note.step as int].stage == StageId(
                    note.stage as nat,
                ));
                assert(parents_known(
                    c.lineage_after.step_graph(),
                    c.lineage_after.schema(),
                    StepId(note.step as nat),
                    ps,
                ));
                assert(note.is_first_output == (c.ends[batch_index].first
                    && !c.first_output_steps.contains_key(c.numbers[batch_index].steps.req.0)
                    && !has_note(notes, c.numbers[batch_index].steps.req)));
                assert(match note.fed {
                    Some(v) => feeds_input_tokens(part.link) && step_input_taken(
                        c.lineage_before,
                        part.link,
                        end.gives.first + j,
                    ) == Some(v@),
                    None => !feeds_input_tokens(part.link),
                });
                c.lemma_row_on_from(batch_index, j as int, notes, (note, part.batch_index), ps);
            }
            out.push((note, part.batch_index));
            j += 1;
        }
        proof {
            c.lemma_batched_request_done(batch_index, out@);
        }
        Some(())
    }

    /// **The notes of the outputs that the linked batched requests `o` give**, in their order and
    /// in the order of each one's steps, each with its batch index. The engine has the batched
    /// requests; `was` is the session before the links.
    pub(super) fn notes_of(
        &self,
        v: SentBatchedRequests<'_, '_>,
        o: &Ragged<StepHandle>,
        Ghost(was): Ghost<Self>,
        Ghost(kind): Ghost<SubmittedAs>,
    ) -> (r: Option<Vec<(StepNote, u32)>>)
        requires
            self.handle.inv(),
            self.begun == was.begun && self.resumptions() == was.resumptions(),
            (LinkedBatchedRequests {
                lineage_before: was.handle.steps(),
                lineage_after: self.handle.steps(),
                rule_links: was.links(),
                runs: was.resumptions(),
                parts: v.parts@,
                numbers: v.x.requests@,
                ends: v.ends@,
                added_steps: *o,
                kind,
                first_output_steps: was.begun@,
            }).linked(),
            self.handle.steps().schema() == was.handle.steps().schema(),
        ensures
            r is Some,
            r matches Some(n) ==> {
                &&& notes_as(
                    self.handle.steps(),
                    (was.links(), was.resumptions()),
                    v.x.requests@,
                    v.ends@,
                    kind,
                    was.begun@,
                    n@,
                )
                &&& notes_new(n@, was.handle.steps().step_graph().steps.len())
                &&& no_first_output_missing(
                    self.handle.steps(),
                    was.links(),
                    (*o, v.ends@),
                    was.begun@,
                    n@,
                )
            },
    {
        let (parts, x, ends) = (v.parts, v.x, v.ends);
        let ghost c = LinkedBatchedRequests {
            lineage_before: was.handle.steps(),
            lineage_after: self.handle.steps(),
            rule_links: was.links(),
            runs: was.resumptions(),
            parts: parts@,
            numbers: x.requests@,
            ends: ends@,
            added_steps: *o,
            kind,
            first_output_steps: was.begun@,
        };
        let mut out: Vec<(StepNote, u32)> = Vec::with_capacity(parts.len());
        proof {
            c.lemma_known();
            c.lemma_lens();
            c.lemma_fed_tokens_present();
            c.lemma_none_noted(out@);
        }
        let mut i: usize = 0;
        while i < parts.len() && i < x.requests.len() && i < ends.len() && i < o.rows()
            invariant
                self.handle.inv() && self.begun@ == c.first_output_steps && self.resumptions()
                    == c.runs && c.lineage_after == self.handle.steps() && c.lineage_before
                    == was.handle.steps(),
                i <= parts@.len() && parts@.len() == x.requests@.len() == ends@.len() == o@.len(),
                c.parts == parts@ && c.numbers == x.requests@ && c.ends == ends@ && c.added_steps
                    == *o,
                parts == v.parts && x == v.x && ends == v.ends,
                forall|k: int| 0 <= k < parts@.len() ==> #[trigger] c.fed_tokens_present(k),
                c.rows_known() && c.noted(out@, i as int, 0),
            decreases parts@.len() - i,
        {
            assert(c.fed_tokens_present(i as int));
            self.push_output_notes(v, i, o, &mut out, Ghost(c))?;
            i += 1;
        }
        proof {
            c.lemma_all_noted(out@);
        }
        Some(out)
    }

    /// Remembers the requests whose first output step the record runs.
    pub(super) fn note_begun(&mut self, notes: &[(StepNote, u32)])
        ensures
            *final(self) == (ExecutionState { begun: final(self).begun, ..*old(self) }),
            final(self).begun@ == old(self).begun@.union_prefer_right(
                first_output_steps_in(notes@),
            ),
    {
        let mut i: usize = 0;
        while i < notes.len()
            invariant
                i <= notes@.len(),
                *self == (ExecutionState { begun: self.begun, ..*old(self) }),
                self.begun@ == old(self).begun@.union_prefer_right(
                    first_output_steps_in(notes@.take(i as int)),
                ),
            decreases notes@.len() - i,
        {
            let ghost before = self.begun@;
            if notes[i].0.is_first_output {
                self.begun.insert(notes[i].0.req.0, notes[i].0.step);
            }
            proof {
                let (a, b) = (notes@.take(i as int), notes@.take(i + 1));
                assert(b.drop_last() =~= a && b.last() == notes@[i as int]);
                assert(self.begun@ =~= old(self).begun@.union_prefer_right(
                    first_output_steps_in(b),
                ));
            }
            i += 1;
        }
        proof {
            assert(notes@.take(notes@.len() as int) =~= notes@);
        }
    }

    /// Notes that the token record `k` used the buffer part `s`: it is on the path's list, whole or
    /// in part.
    pub(super) fn note_buffer_use(&mut self, s: &BufferPartEntry, q: ReqId, k: u64)
        requires
            old(self).request_buffers.inv() && old(self).request_buffers.is_after_all_uses(k),
            if s.entry.takes_input {
                s.buffer_part < old(self).request_buffers.count() && forall|x: u32|
                    old(self).request_buffers.has_buffer_part(q, x) ==> x == s.buffer_part
            } else {
                old(self).request_buffers.has_buffer_part(q, s.buffer_part)
            },
        ensures
            *final(self) == (ExecutionState {
                request_buffers: final(self).request_buffers,
                ..*old(self)
            }),
            final(self).request_buffers.inv(),
            final(self).request_buffers.uses().len() == old(self).request_buffers.uses().len() + 1
                && old(self).request_buffers.uses().is_prefix_of(
                final(self).request_buffers.uses(),
            ),
            ({
                let u = final(self).request_buffers.uses().last();
                u.buffer_part == s.buffer_part && u.req == q && u.record == k && u.step
                    == if s.entry.takes_input {
                    None
                } else {
                    Some(s.entry.first)
                } && u.input_tokens == if s.entry.takes_input {
                    s.entry.input_tokens as u32
                } else {
                    old(self).request_buffers.assignment(s.buffer_part as int)->0.input_tokens
                }
            }),
    {
        if s.entry.takes_input {
            self.request_buffers.took_in(q, s.buffer_part, s.entry.input_tokens as u32, k);
        } else {
            self.request_buffers.note_output_in_part(q, s.buffer_part, s.entry.first, k);
        }
    }

    /// The names of the steps that record `k` added, and of the outputs that they give.
    pub(super) fn added(&self, k: u64, ends: &[BatchedRequestEnds], o: &Ragged<StepHandle>) -> (r:
        Vec<AddedSteps>)
        requires
            ends@.len() == o@.len() && outputs_given_below(ends@, o@.len() as int) <= u64::MAX,
        ensures
            r@.len() == o@.len() && reads_in_turn(r@, self.session_num, k),
            forall|i: int|
                0 <= i < o@.len() ==> (#[trigger] r@[i]).reads@.len() == ends@[i].gives.count,
            forall|i: int, j: int|
                0 <= i < o@.len() && 0 <= j < o@[i].len() ==> r@[i].steps@.len() == o@[i].len()
                    && self.step_name_right(o@[i][j], #[trigger] r@[i].steps@[j]),
            forall|i: int| 0 <= i < o@.len() ==> (#[trigger] r@[i]).steps@.len() == o@[i].len(),
    {
        let mut out: Vec<AddedSteps> = Vec::with_capacity(o.rows());
        let mut given: u64 = 0;
        let mut i: usize = 0;
        proof {
            lemma_none_added(out@, self.session_num, k);
        }
        while i < o.rows()
            invariant
                i <= o@.len() && out@.len() == i && ends@.len() == o@.len() && outputs_given_below(
                    ends@,
                    o@.len() as int,
                ) <= u64::MAX,
                given == outputs_given_below(ends@, i as int) && given == reads_before(
                    out@,
                    i as int,
                ) && reads_in_turn(out@, self.session_num, k),
                forall|a: int|
                    0 <= a < i ==> (#[trigger] out@[a]).reads@.len() == ends@[a].gives.count,
                forall|a: int, j: int|
                    0 <= a < i && 0 <= j < o@[a].len() ==> out@[a].steps@.len() == o@[a].len()
                        && self.step_name_right(o@[a][j], #[trigger] out@[a].steps@[j]),
                forall|a: int| 0 <= a < i ==> (#[trigger] out@[a]).steps@.len() == o@[a].len(),
            decreases o@.len() - i,
        {
            let row = o.row(i);
            let mut steps: Few<StepName> = Few::new();
            let mut m: usize = 0;
            while m < row.len()
                invariant
                    m <= row@.len() && steps@.len() == m,
                    forall|j: int|
                        0 <= j < m ==> self.step_name_right(row@[j], #[trigger] steps@[j]),
                decreases row@.len() - m,
            {
                steps.push(self.step_name(&row[m]));
                m += 1;
            }
            let mut reads: Few<PendingOutputName> = Few::new();
            let many = ends[i].gives.count;
            let mut j: usize = 0;
            proof {
                lemma_outputs_given_grows(ends@, i as int + 1, o@.len() as int);
            }
            while j < many
                invariant
                    j <= many && reads@.len() == j && given + many <= u64::MAX,
                    forall|x: int|
                        0 <= x < j ==> (#[trigger] reads@[x]) == (PendingOutputName {
                            session: self.session_num,
                            record: k,
                            index: (given + x) as u64,
                        }),
                decreases many - j,
            {
                reads.push(
                    PendingOutputName {
                        session: self.session_num,
                        record: k,
                        index: given + j as u64,
                    },
                );
                j += 1;
            }
            let ghost (before, new) = (out@, steps@);
            out.push(AddedSteps { steps, reads });
            proof {
                lemma_added_next(before, out@, self.session_num, k);
            }
            given += many as u64;
            // The batched requests named before are as they were, and the last is this one.
            assert forall|a: int, j: int|
                0 <= a < i + 1 && 0 <= j < o@[a].len() implies out@[a].steps@.len() == o@[a].len()
                && self.step_name_right(o@[a][j], #[trigger] out@[a].steps@[j]) by {
                assert(out@[a].steps@ == if a < i {
                    before[a].steps@
                } else {
                    new
                });
            }
            i += 1;
        }
        out
    }
}

/// The outputs of the first `i` batched requests are not more than those of the first `n`.
proof fn lemma_outputs_given_grows(ends: Seq<BatchedRequestEnds>, i: int, n: int)
    requires
        0 <= i <= n <= ends.len(),
    ensures
        outputs_given_below(ends, i) <= outputs_given_below(ends, n),
    decreases n - i,
{
    if i < n {
        lemma_outputs_given_grows(ends, i, n - 1);
    }
}

/// A record without a batched request has no output.
proof fn lemma_none_added(a: Seq<AddedSteps>, session: u64, record: u64)
    requires
        a.len() == 0,
    ensures
        reads_before(a, 0) == 0 && reads_in_turn(a, session, record),
{
    reveal(reads_before);
    reveal(reads_in_turn);
}

/// Adding one batched request leaves the numbers of those before it.
proof fn lemma_reads_kept(a: Seq<AddedSteps>, b: Seq<AddedSteps>, i: int)
    requires
        0 <= i <= a.len() <= b.len(),
        forall|x: int| 0 <= x < a.len() ==> #[trigger] b[x] == a[x],
    ensures
        reads_before(b, i) == reads_before(a, i),
    decreases i,
{
    reveal_with_fuel(reads_before, 2);
    if i > 0 {
        lemma_reads_kept(a, b, i - 1);
        assert(b[i - 1] == a[i - 1]);
    }
}

/// **One batched request more, whose outputs are numbered after those of the ones before it**: the
/// outputs are still numbered through all of them.
proof fn lemma_added_next(a: Seq<AddedSteps>, b: Seq<AddedSteps>, session: u64, record: u64)
    requires
        b.len() == a.len() + 1 && forall|x: int| 0 <= x < a.len() ==> #[trigger] b[x] == a[x],
        reads_in_turn(a, session, record),
        forall|j: int|
            0 <= j < b.last().reads@.len() ==> (#[trigger] b.last().reads@[j]) == (
            PendingOutputName {
                session,
                record,
                index: (reads_before(a, a.len() as int) + j) as u64,
            }),
    ensures
        reads_in_turn(b, session, record),
        reads_before(b, b.len() as int) == reads_before(a, a.len() as int) + b.last().reads@.len(),
{
    let n = a.len() as int;
    lemma_reads_kept(a, b, n);
    assert(reads_before(b, n + 1) == reads_before(b, n) + b[n].reads@.len()) by {
        reveal_with_fuel(reads_before, 2);
    }
    reveal(reads_in_turn);
    assert forall|i: int, j: int| 0 <= i < b.len() && 0 <= j < b[i].reads@.len() implies (
    #[trigger] b[i].reads@[j]) == (PendingOutputName {
        session,
        record,
        index: (reads_before(b, i) + j) as u64,
    }) by {
        lemma_reads_kept(a, b, i);
        if i < n {
            assert(b[i] == a[i]);
            assert(a[i].reads@[j] == b[i].reads@[j]);
        } else {
            assert(b.last().reads@[j] == b[i].reads@[j]);
        }
    }
}

// ---------------------------------------------------------------- The places
/// One more place is held, for an output of request `q`.
proof fn lemma_place_more<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    mid: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    m: Multiset<ReqId>,
    q: ReqId,
)
    requires
        mid.places_held(old, w, m),
        new.delivery.inv(
            &old.handle.outputs(),
            &old.handle.rule(),
            old.handle.steps().schema(),
            old.stitched(w),
        ),
        only_places(mid.delivery, new.delivery),
        mid.delivery.emitter().request_is_served(q),
        forall|p: ReqId|
            p != q ==> #[trigger] new.delivery.emitter().reserved_places(p)
                == mid.delivery.emitter().reserved_places(p),
        new.delivery.emitter().reserved_places(q) == mid.delivery.emitter().reserved_places(q) + 1,
        forall|n: Multiset<ReqId>| #[trigger]
            each_placed(mid.delivery.emitter(), n) ==> each_placed(
                new.delivery.emitter(),
                n.insert(q),
            ),
        forall|n: Multiset<ReqId>| #[trigger]
            places_cover(mid.delivery.emitter(), n) ==> places_cover(
                new.delivery.emitter(),
                n.insert(q),
            ),
        forall|n: Multiset<ReqId>| #[trigger]
            places_cover(mid.delivery.emitter(), n) ==> places_cover(new.delivery.emitter(), n),
    ensures
        new.places_held(old, w, m.insert(q)),
{
    let (e0, e1, e2) = (old.delivery.emitter(), mid.delivery.emitter(), new.delivery.emitter());
    Emitter::<R::ReqState, W>::lemma_extends_trans(&e0, &e1, &e2);
    assert forall|n: Multiset<ReqId>| #[trigger] each_placed(e0, n) implies each_placed(
        e2,
        n.add(m.insert(q)),
    ) by {
        assert(each_placed(e1, n.add(m)));
        assert(n.add(m).insert(q) =~= n.add(m.insert(q)));
    }
    assert forall|n: Multiset<ReqId>| #[trigger] places_cover(e0, n) implies places_cover(e2, n)
        && places_cover(e2, n.add(m.insert(q))) by {
        assert(places_cover(e1, n) && places_cover(e1, n.add(m)));
        assert(n.add(m).insert(q) =~= n.add(m.insert(q)));
    }
}

/// A place that was held for request `q` was given back.
proof fn lemma_place_back<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    mid: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    m: Multiset<ReqId>,
    q: ReqId,
)
    requires
        mid.places_held(old, w, m.insert(q)),
        new.delivery.inv(
            &old.handle.outputs(),
            &old.handle.rule(),
            old.handle.steps().schema(),
            old.stitched(w),
        ),
        only_places(mid.delivery, new.delivery),
        forall|p: ReqId|
            p != q ==> #[trigger] new.delivery.emitter().reserved_places(p)
                == mid.delivery.emitter().reserved_places(p),
        mid.delivery.emitter().reserved_places(q) > 0 ==> new.delivery.emitter().reserved_places(q)
            == mid.delivery.emitter().reserved_places(q) - 1,
        forall|n: Multiset<ReqId>| #[trigger]
            each_placed(mid.delivery.emitter(), n.insert(q)) ==> each_placed(
                new.delivery.emitter(),
                n,
            ),
        forall|n: Multiset<ReqId>| #[trigger]
            places_cover(mid.delivery.emitter(), n.insert(q)) ==> places_cover(
                new.delivery.emitter(),
                n,
            ),
    ensures
        new.places_held(old, w, m),
{
    let (e0, e1, e2) = (old.delivery.emitter(), mid.delivery.emitter(), new.delivery.emitter());
    Emitter::<R::ReqState, W>::lemma_extends_trans(&e0, &e1, &e2);
    assert(m.insert(q).count(q) == m.count(q) + 1);
    assert forall|p: ReqId| #[trigger] m.count(p) > 0 implies e0.request_is_served(p) by {
        assert(m.insert(q).count(p) > 0);
    }
    assert forall|p: ReqId| #[trigger]
        e2.reserved_places(p) == e0.reserved_places(p) + m.count(p) by {
        assert(e1.reserved_places(p) == e0.reserved_places(p) + m.insert(q).count(p));
    }
    assert forall|n: Multiset<ReqId>| #[trigger] each_placed(e0, n) implies each_placed(
        e2,
        n.add(m),
    ) by {
        assert(each_placed(e1, n.add(m.insert(q))));
        assert(n.add(m).insert(q) =~= n.add(m.insert(q)));
    }
    assert forall|n: Multiset<ReqId>| #[trigger] places_cover(e0, n) implies places_cover(e2, n)
        && places_cover(e2, n.add(m)) by {
        assert(places_cover(e1, n.add(m.insert(q))));
        assert(n.add(m).insert(q) =~= n.add(m.insert(q)));
        lemma_cover_less(e2, n.add(m), n);
    }
}

/// A place was asked for and none is held for it.
proof fn lemma_place_refused<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    mid: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    m: Multiset<ReqId>,
)
    requires
        mid.places_held(old, w, m),
        new.delivery.inv(
            &old.handle.outputs(),
            &old.handle.rule(),
            old.handle.steps().schema(),
            old.stitched(w),
        ),
        only_places(mid.delivery, new.delivery),
        forall|p: ReqId| #[trigger]
            new.delivery.emitter().reserved_places(p) == mid.delivery.emitter().reserved_places(p),
        forall|n: Multiset<ReqId>| #[trigger]
            each_placed(mid.delivery.emitter(), n) ==> each_placed(new.delivery.emitter(), n),
        forall|n: Multiset<ReqId>| #[trigger]
            places_cover(mid.delivery.emitter(), n) ==> places_cover(new.delivery.emitter(), n),
    ensures
        new.places_held(old, w, m),
{
    let (e0, e1, e2) = (old.delivery.emitter(), mid.delivery.emitter(), new.delivery.emitter());
    Emitter::<R::ReqState, W>::lemma_extends_trans(&e0, &e1, &e2);
    assert forall|n: Multiset<ReqId>| #[trigger] each_placed(e0, n) implies each_placed(
        e2,
        n.add(m),
    ) by {
        assert(each_placed(e1, n.add(m)));
    }
    assert forall|n: Multiset<ReqId>| #[trigger] places_cover(e0, n) implies places_cover(e2, n)
        && places_cover(e2, n.add(m)) by {
        assert(places_cover(e1, n) && places_cover(e1, n.add(m)));
    }
}

} // verus!
