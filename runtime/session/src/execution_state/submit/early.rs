//! **What is looked up of a record's batched requests before their tokens are there** ([`Early`]):
//! the steps that they go on from, the numbers that their new steps get, and their cells. The token
//! of a batched request is an output that is still in flight. Nothing that is looked up here reads
//! it: the lineage asks how many tokens a batched request takes, and the step rule judges them
//! once they are there ([`ExecutionState::take_token_ids`]).
//!
//! It is a value that lives in one call (`CheckedExecution::wait_and_maybe_submit`), between two
//! states of the session that differ in what has finished alone ([`engine_waited`]). So no other
//! call has to keep it.
#[cfg(verus_keep_ghost)]
use super::super::rows_ahead::asked;
use super::super::names::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::observe::{engine_waited, waited};
use super::super::*;
use super::opened::Half;
use super::parts::*;
use coral_runtime_execution::session::control::rows::InvocationPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::BatchedRequestNumbers;
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::by_request_slot::at_each_request_slot;
#[cfg(verus_keep_ghost)]
use super::no_request_slot_twice;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{lemma_ready_stays, ready};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    table_order, EngineHandle, FedToken, OpList, LinkInputs,
};
use coral_runtime_execution::session::control::StepHandle;
use coral_collections::{ragged::Ragged, short::ShortBytes};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{plain_token_ids, StepSchema};
use vstd::prelude::*;

verus! {

/// **The batched requests of a record, looked up before their tokens are there.** With request
/// slots, one that runs a piece of its prompt may go in the same record as one that waits for its
/// token.
pub(in crate::execution_state) struct Early<L: SessionLibrary> {
    /// The parents of each batched request's first step.
    pub(in crate::execution_state) parents: Ragged<(u64, StepHandle)>,
    /// The batched requests' numbers and cells.
    pub(in crate::execution_state) x: ResolvedBatchedRequests,
    /// How each batched request ends, and the record with all but its tokens, where it could be
    /// made.
    pub(in crate::execution_state) half: Option<(Vec<BatchedRequestEnds>, Half<L>)>,
    /// Whether each batched request waits for a token, or has one that was not looked at. The
    /// others take a piece of their prompt, or of what their client was told before.
    pub(in crate::execution_state) fed: Vec<bool>,
}

/// The part `p` has the batch index that the batched request `x` names, goes on from the steps `v`,
/// and takes as many tokens as `x` will: one of an output, and its proposed tokens. Which tokens
/// they are is left open.
pub(in crate::execution_state) open spec fn stands(
    p: InvocationPart<'_>,
    x: NamedBatchedRequest,
    v: Seq<(u64, StepHandle)>,
    width: nat,
) -> bool {
    &&& p.batch_index == x.batch_index && p.link.marks@ == x.marks@
    &&& p.link.parents@.len() == v.len() && forall|k: int|
        0 <= k < v.len() ==> (#[trigger] p.link.parents@[k]).0 == v[k].0
            && p.link.parents@[k].1@.len() == 1 && *p.link.parents@[k].1@[0] == v[k].1
    &&& p.link.take matches LinkInputs::Fed { token_count: tokens, token_id: FedToken::Known(b) }
        && tokens == 1 + x.proposed_tokens@.len() && b@.len() == tokens * width
}

/// The part `p` is the piece of a prompt, or of what a client was told before, that the batched
/// request `x` names, and goes on from the steps `v`.
pub(in crate::execution_state) open spec fn stands_as<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    p: InvocationPart<'_>,
    x: NamedBatchedRequest,
    v: Seq<(u64, StepHandle)>,
) -> bool {
    &&& p.batch_index == x.batch_index && p.link.marks@ == x.marks@
    &&& p.link.parents@.len() == v.len() && forall|k: int|
        0 <= k < v.len() ==> (#[trigger] p.link.parents@[k]).0 == v[k].0
            && p.link.parents@[k].1@.len() == 1 && *p.link.parents@[k].1@[0] == v[k].1
    &&& match x.take {
        InputSource::Input { root, lo, hi } => p.link.take matches LinkInputs::Input {
            root: r,
            lo: a,
            hi: b,
        } && r.place() == (root.slot as nat, root.generation) && a == lo && b == hi,
        InputSource::Delivered { root, lo, hi } => p.link.take matches LinkInputs::Delivered {
            root: r,
            lo: a,
            hi: b,
        } && r.place() == (root.slot as nat, root.generation) && a == lo && b == hi,
        InputSource::Parent => p.link.take is Parent,
        _ => false,
    }
}

/// Every part stands for its batched request of `requests` (`stands`, or `stands_as` for one that
/// is not fed). `v[i]`: the parents of batched request `i`. `fed[i]`: it is fed a token.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn all_stand<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart<'_>>,
    requests: Seq<NamedBatchedRequest>,
    v: Ragged<(u64, StepHandle)>,
    fed: Seq<bool>,
) -> bool {
    &&& parts.len() == requests.len() && v@.len() == requests.len() && fed.len() == requests.len()
    &&& forall|i: int|
        0 <= i < requests.len() ==> if fed[i] {
            stands(
                #[trigger] parts[i],
                requests[i],
                v@[i],
                h.steps().schema().input_form.width as nat,
            )
        } else {
            stands_as(h, parts[i], requests[i], v@[i])
        }
}

/// The part `p` of a row that is fed (`fed`) takes as many tokens as its row gets steps, `n`, each
/// a row of the schema `g`'s input and none a place of a value.
pub(in crate::execution_state) open spec fn has_token_per_step(
    p: InvocationPart<'_>,
    fed: bool,
    n: BatchedRequestNumbers,
    g: StepSchema,
) -> bool {
    fed ==> (p.link.take matches LinkInputs::Fed {
        token_count: tokens,
        token_id: FedToken::Known(b),
    } && tokens == n.steps.count && b@.len() == tokens * g.input_form.width && plain_token_ids(
        g,
        b@,
    ))
}

/// Each part that is fed takes a token for each of its steps (`has_token_per_step`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn all_have_token_per_step(
    parts: Seq<InvocationPart<'_>>,
    fed: Seq<bool>,
    xs: Seq<BatchedRequestNumbers>,
    g: StepSchema,
) -> bool {
    parts.len() == fed.len() && forall|i: int|
        0 <= i < parts.len() ==> has_token_per_step(#[trigger] parts[i], fed[i], xs[i], g)
}

/// **The batched requests `x` are ready for some parts that stand so**, in the engine's own cells,
/// or in the request slots `request_slots`, batched request `i` in `request_slots[i]`: two request
/// slots that begin alike are not each other's.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn found_early<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<NamedBatchedRequest>,
    request_slots: Seq<u16>,
    v: Ragged<(u64, StepHandle)>,
    x: ResolvedBatchedRequests,
    fed: Seq<bool>,
) -> bool {
    &&& exists|parts: Seq<InvocationPart<'static>>| #[trigger]
        ready(h, parts, x) && table_order(parts) && all_stand(h, parts, requests, v, fed)
    &&& at_each_request_slot(x, request_slots)
}

/// The parts of which `found_early` speaks.
pub(in crate::execution_state) proof fn lemma_early_parts<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<NamedBatchedRequest>,
    request_slots: Seq<u16>,
    v: Ragged<(u64, StepHandle)>,
    x: ResolvedBatchedRequests,
    fed: Seq<bool>,
) -> (parts: Seq<InvocationPart<'static>>)
    requires
        found_early(h, requests, request_slots, v, x, fed),
    ensures
        ready(h, parts, x) && table_order(parts) && all_stand(h, parts, requests, v, fed),
{
    reveal(found_early);
    choose|parts: Seq<InvocationPart<'static>>| #[trigger]
        ready(h, parts, x) && table_order(parts) && all_stand(h, parts, requests, v, fed)
}

/// `b` are the batched requests `a` with their tokens named: one that is fed may name another
/// output, and a piece of a prompt is the same.
pub(in crate::execution_state) open spec fn tokens_named(
    a: Seq<NamedBatchedRequest>,
    b: Seq<NamedBatchedRequest>,
    fed: Seq<bool>,
) -> bool {
    a.len() == b.len() == fed.len() && forall|i: int|
        0 <= i < a.len() ==> #[trigger] b[i] == (NamedBatchedRequest { take: b[i].take, ..a[i] })
            && (!fed[i] ==> b[i].take == a[i].take)
}

/// The parts stand for the same batched requests once their tokens are named, and after a wait.
proof fn lemma_stand_named<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
    parts: Seq<InvocationPart<'static>>,
    requests: (Seq<NamedBatchedRequest>, Seq<NamedBatchedRequest>),
    v: Ragged<(u64, StepHandle)>,
    fed: Seq<bool>,
)
    requires
        all_stand(a, parts, requests.0, v, fed) && b.steps() == a.steps() && tokens_named(
            requests.0,
            requests.1,
            fed,
        ),
    ensures
        all_stand(b, parts, requests.1, v, fed),
{
    reveal(all_stand);
    assert forall|i: int| 0 <= i < requests.1.len() implies if fed[i] {
        stands(
            #[trigger] parts[i],
            requests.1[i],
            v@[i],
            b.steps().schema().input_form.width as nat,
        )
    } else {
        stands_as(b, parts[i], requests.1[i], v@[i])
    } by {
        assert(requests.1[i] == (NamedBatchedRequest {
            take: requests.1[i].take,
            ..requests.0[i]
        }));
    }
}

/// What was found stays true while other records finish, and whatever token a batched request
/// names.
pub(in crate::execution_state) proof fn lemma_found_stays<L: SessionLibrary, R: StepRule<L::Ops>>(
    a: EngineHandle<L::Ops, R>,
    b: EngineHandle<L::Ops, R>,
    requests: (Seq<NamedBatchedRequest>, Seq<NamedBatchedRequest>),
    request_slots: Seq<u16>,
    e: Early<L>,
)
    requires
        found_early(a, requests.0, request_slots, e.parents, e.x, e.fed@) && engine_waited(a, b),
        tokens_named(requests.0, requests.1, e.fed@),
    ensures
        found_early(b, requests.1, request_slots, e.parents, e.x, e.fed@),
{
    let parts = lemma_early_parts(a, requests.0, request_slots, e.parents, e.x, e.fed@);
    reveal(found_early);
    lemma_ready_stays(a, b, parts, e.x);
    lemma_stand_named(a, b, parts, requests, e.parents, e.fed@);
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
    /// **`e` is what was found of the batched requests `requests`**, except for their tokens.
    /// `request_slots`: the request slot of each.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn early_right(
        &self,
        requests: Seq<NamedBatchedRequest>,
        request_slots: Seq<u16>,
        e: Early<L>,
    ) -> bool {
        &&& e.parents@.len() == requests.len() && forall|i: int|
            0 <= i < requests.len() ==> self.parents_right(
                (#[trigger] requests[i]).parents@,
                e.parents@[i],
            )
        &&& found_early(self.handle, requests, request_slots, e.parents, e.x, e.fed@)
        &&& e.half matches Some(h) ==> self.holds() && self.half_found(
            requests,
            e.parents,
            e.x,
            e.fed@,
            h.0@,
            h.1,
        )
    }

    /// The record `o` was opened for some parts that the batched requests `requests` had when they
    /// were looked up. `v`: their parents. `x`: their numbers and cells. `fed`: which of them are
    /// fed.
    #[verifier::opaque]
    pub(in crate::execution_state) open(in crate::execution_state) spec fn half_found(
        &self,
        requests: Seq<NamedBatchedRequest>,
        v: Ragged<(u64, StepHandle)>,
        x: ResolvedBatchedRequests,
        fed: Seq<bool>,
        ends: Seq<BatchedRequestEnds>,
        o: Half<L>,
    ) -> bool {
        exists|parts: Seq<InvocationPart<'static>>| #[trigger]
            self.half_right(parts, x, ends, o) && ready(self.handle, parts, x) && table_order(parts)
                && all_stand(self.handle, parts, requests, v, fed)
    }

    /// The record that was found has the block of its plan on this path.
    pub(in crate::execution_state) proof fn lemma_found_block_on_side(
        &self,
        requests: Seq<NamedBatchedRequest>,
        v: Ragged<(u64, StepHandle)>,
        x: ResolvedBatchedRequests,
        fed: Seq<bool>,
        ends: Seq<BatchedRequestEnds>,
        o: Half<L>,
    )
        requires
            self.half_found(requests, v, x, fed, ends, o),
        ensures
            o.record.block_belongs_to_side(self.path.view().kept_sides().0),
    {
        reveal(ExecutionState::half_found);
        let parts = choose|parts: Seq<InvocationPart<'static>>| #[trigger]
            self.half_right(parts, x, ends, o) && ready(self.handle, parts, x) && table_order(parts)
                && all_stand(self.handle, parts, requests, v, fed);
        self.lemma_half_block_on_side(parts, x, ends, o);
    }

    /// The record that was made ahead, if there is one, has the block of its plan on this path, so
    /// it can be given back here.
    // verus-lint: allow(no-new-open-spec): one case of what was made ahead
    pub(in crate::execution_state) open(in crate::execution_state) spec fn half_block_on_side(
        &self,
        e: Option<Early<L>>,
    ) -> bool {
        e matches Some(e) ==> e.half matches Some(h) ==> h.1.record.block_belongs_to_side(
            self.path.view().kept_sides().0,
        )
    }

    /// The same holds where the record was made, and after a wait.
    pub(in crate::execution_state) proof fn lemma_early_block_on_side(
        &self,
        now: Self,
        requests: Seq<NamedBatchedRequest>,
        request_slots: Seq<u16>,
        e: Option<Early<L>>,
    )
        requires
            e matches Some(e) ==> self.early_right(requests, request_slots, e)
                && now.path.view().kept_sides() == self.path.view().kept_sides(),
        ensures
            now.half_block_on_side(e),
    {
        if let Some(e) = e {
            if let Some(h) = e.half {
                self.lemma_found_block_on_side(requests, e.parents, e.x, e.fed@, h.0@, h.1);
            }
        }
    }

    /// The record that was made ahead stays right over a wait, and for the same batched requests
    /// with their tokens named.
    proof fn lemma_half_stays(
        &self,
        old: Self,
        requests: (Seq<NamedBatchedRequest>, Seq<NamedBatchedRequest>),
        of: (Ragged<(u64, StepHandle)>, ResolvedBatchedRequests, Seq<bool>),
        ends: Seq<BatchedRequestEnds>,
        o: Half<L>,
    )
        requires
            old.holds() && self.holds() && old.half_found(requests.0, of.0, of.1, of.2, ends, o)
                && waited(old, *self) && tokens_named(requests.0, requests.1, of.2),
        ensures
            self.half_found(requests.1, of.0, of.1, of.2, ends, o),
    {
        reveal(ExecutionState::half_found);
        let parts = choose|parts: Seq<InvocationPart<'static>>| #[trigger]
            old.half_right(parts, of.1, ends, o) && ready(old.handle, parts, of.1) && table_order(
                parts,
            ) && all_stand(old.handle, parts, requests.0, of.0, of.2);
        self.lemma_half_waits(old, parts, of.1, ends, o);
        lemma_ready_stays(old.handle, self.handle, parts, of.1);
        lemma_stand_named(old.handle, self.handle, parts, requests, of.0, of.2);
    }

    /// **The record is opened for the parts that these batched requests have with their tokens**:
    /// each has the batch index that it had.
    pub(in crate::execution_state) proof fn lemma_half_brought(
        &self,
        parts: Seq<InvocationPart<'_>>,
        tokens: Seq<ResolvedBatchedRequestInput<'_>>,
        requests: Seq<NamedBatchedRequest>,
        of: (Ragged<(u64, StepHandle)>, ResolvedBatchedRequests, Seq<bool>),
        ends: Seq<BatchedRequestEnds>,
        o: Half<L>,
    )
        requires
            self.holds() && self.half_found(requests, of.0, of.1, of.2, ends, o),
            tokens.len() == requests.len() && parts.len() == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> self.tokens_right(#[trigger] requests[i], tokens[i]),
            forall|i: int|
                0 <= i < requests.len() ==> part_is(
                    #[trigger] parts[i],
                    tokens[i],
                    (requests[i].batch_index, requests[i].marks@),
                ),
            forall|i: int| 0 <= i < requests.len() ==> (#[trigger] tokens[i]).parents@ == of.0@[i],
            all_have_token_per_step(parts, of.2, of.1.requests@, self.handle.steps().schema()),
        ensures
            self.half_right(parts, of.1, ends, o),
    {
        reveal(ExecutionState::half_found);
        let had = choose|parts: Seq<InvocationPart<'static>>| #[trigger]
            self.half_right(parts, of.1, ends, o) && ready(self.handle, parts, of.1) && table_order(
                parts,
            ) && all_stand(self.handle, parts, requests, of.0, of.2);
        self.lemma_same_places(had, parts, tokens, requests, of.0, of.1, of.2);
        self.lemma_half_with_tokens(had, parts, of.1, ends, o);
    }

    /// What was found stays right while the session waits, and for the same batched requests with
    /// their tokens named.
    pub(in crate::execution_state) proof fn lemma_early_stays(
        &self,
        old: Self,
        requests: (Seq<NamedBatchedRequest>, Seq<NamedBatchedRequest>),
        request_slots: Seq<u16>,
        e: Early<L>,
    )
        requires
            old.early_right(requests.0, request_slots, e) && waited(old, *self) && self.holds(),
            tokens_named(requests.0, requests.1, e.fed@),
        ensures
            self.early_right(requests.1, request_slots, e),
    {
        lemma_found_stays(old.handle, self.handle, requests, request_slots, e);
        if let Some(h) = e.half {
            self.lemma_half_stays(old, requests, (e.parents, e.x, e.fed@), h.0@, h.1);
        }
        assert forall|i: int| 0 <= i < requests.1.len() implies self.parents_right(
            (#[trigger] requests.1[i]).parents@,
            e.parents@[i],
        ) by {
            assert(old.parents_right(requests.0[i].parents@, e.parents@[i]));
            assert(requests.1[i] == (NamedBatchedRequest {
                take: requests.1[i].take,
                ..requests.0[i]
            }));
        }
    }

    /// **Looks the batched requests up before their tokens are there.** One with `fed` waits for
    /// one token. Its token bytes are zeros that nobody reads, and what its name says of the token
    /// is not looked at. The others take a piece of their prompt, or of what their client was told
    /// before. `request_slots`: the request slot of each. `None`: something is refused, or the
    /// record is not of this kind. Nothing is lost then: the submission looks for itself and says
    /// why.
    ///
    /// `plan`: the plan of the record that they will go in. The record itself is then made, all but
    /// its tokens ([`ExecutionState::open_ahead`]), and it has its plan's block. `None`: only the
    /// batched requests are looked up.
    pub(in crate::execution_state) fn look_early(
        &mut self,
        plan: Option<u32>,
        requests: &[&NamedBatchedRequest],
        fed: Vec<bool>,
        request_slots: &[u16],
    ) -> (r: Option<Early<L>>)
        requires
            old(self).holds(),
            no_request_slot_twice(request_slots@),
        ensures
            final(self).only_lent(*old(self)),
            r matches Some(e) ==> final(self).early_right(asked(requests@), request_slots@, e)
                && e.fed@ == fed@,
            plan is None ==> *final(self) == *old(self),
            r matches Some(e) ==> plan is None ==> e.half is None,
    {
        let ghost all = asked(requests@);
        let ghost was = *self;
        proof {
            self.lemma_lent_none();
        }
        let width = self.handle.step_input_form().width;
        if fed.len() != requests.len() {
            return None;
        }
        let parents = match self.parents_of_batched_requests(requests) {
            Ok(p) => p,
            Err(_) => return None,
        };
        let mut tokens: Vec<ResolvedBatchedRequestInput<'_>> = Vec::with_capacity(requests.len());
        let mut at: Vec<(u32, &[u32])> = Vec::with_capacity(requests.len());
        let mut i: usize = 0;
        while i < requests.len()
            invariant
                *self == was && self.only_lent(was) && self.holds() && all == asked(requests@)
                    && fed@.len() == requests@.len(),
                width == self.handle.steps().schema().input_form.width,
                parents@.len() == requests@.len() && forall|j: int|
                    0 <= j < requests@.len() ==> self.parents_right(
                        #[trigger] all[j].parents@,
                        parents@[j],
                    ),
                i <= requests@.len() && tokens@.len() == i && at@.len() == i,
                forall|j: int|
                    0 <= j < i ==> (#[trigger] tokens@[j]).parents@ == parents@[j] && at@[j].0
                        == all[j].batch_index && at@[j].1@ == all[j].marks@ && self.waits_or_brings(
                        all[j],
                        tokens@[j],
                        fed@[j],
                    ),
            decreases requests@.len() - i,
        {
            assert(all[i as int] == *requests@[i as int]);
            let request = requests[i];
            if self.has_other(request) || request.proposed_tokens.len() >= u32::MAX as usize {
                return None;
            }
            let t = if fed[i] {
                let n = request.proposed_tokens.len() + 1;
                let bytes = n.checked_mul(width)?;
                ResolvedBatchedRequestInput {
                    parents: parents.row(i),
                    take: ResolvedInputSource::Fed {
                        token_count: n as u32,
                        token_ids: ShortBytes::zeros(bytes),
                        ready: None,
                    },
                }
            } else {
                // A token that is there already is one that waits here: after the wait it is asked
                // like all others.
                if !matches!(&request.take, InputSource::Input { .. } | InputSource::Delivered { .. } | InputSource::Parent) {
                    return None;
                }
                match self.tokens_of(request, parents.row(i)) {
                    Ok(t) => t,
                    Err(_) => return None,
                }
            };
            proof {
                reveal(ExecutionState::tokens_right);
            }
            tokens.push(t);
            at.push((request.batch_index, request.marks.as_slice()));
            i += 1;
        }
        let (x, half) = self.resolve_early_inputs(
            plan,
            tokens.as_slice(),
            (&parents, at.as_slice(), fed.as_slice()),
            request_slots,
            Ghost(all),
        )?;
        let e = Early { parents, x, half, fed };
        proof {
            assert forall|j: int| 0 <= j < all.len() implies self.parents_right(
                (#[trigger] all[j]).parents@,
                e.parents@[j],
            ) by {
                assert(was.parents_right(all[j].parents@, parents@[j]));
            }
        }
        Some(e)
    }

    /// The second half of [`ExecutionState::look_early`]: the batched requests' numbers and cells,
    /// from the step tokens that their names stand for, and the record itself where `plan` is
    /// given. `of`: their parents, their batch indices and marks, and which of them are fed.
    #[allow(clippy::type_complexity, reason = "what was found, and the record with how its rows end")]
    fn resolve_early_inputs(
        &mut self,
        plan: Option<u32>,
        tokens: &[ResolvedBatchedRequestInput<'_>],
        of: (&Ragged<(u64, StepHandle)>, &[(u32, &[u32])], &[bool]),
        request_slots: &[u16],
        Ghost(all): Ghost<Seq<NamedBatchedRequest>>,
    ) -> (r: Option<(ResolvedBatchedRequests, Option<(Vec<BatchedRequestEnds>, Half<L>)>)>)
        requires
            old(self).holds(),
            tokens@.len() == all.len() && of.0@.len() == all.len() && of.1@.len() == all.len()
                && of.2@.len() == all.len(),
            forall|j: int|
                0 <= j < all.len() ==> (#[trigger] tokens@[j]).parents@ == of.0@[j] && of.1@[j].0
                    == all[j].batch_index && of.1@[j].1@ == all[j].marks@ && old(
                    self,
                ).waits_or_brings(all[j], tokens@[j], of.2@[j]),
            no_request_slot_twice(request_slots@),
        ensures
            final(self).only_lent(*old(self)),
            r matches Some(o) ==> found_early(
                final(self).handle,
                all,
                request_slots@,
                *of.0,
                o.0,
                of.2@,
            ) && (o.1 matches Some(h) ==> final(self).half_found(
                all,
                *of.0,
                o.0,
                of.2@,
                h.0@,
                h.1,
            )),
            plan is None ==> *final(self) == *old(self),
            r matches Some(o) ==> plan is None ==> o.1 is None,
    {
        let ghost was = *self;
        let (parents, at, fed) = of;
        proof {
            self.lemma_lent_none();
            self.lemma_engine_inv();
        }
        let steps = parent_steps(parents);
        let edges = parent_edges(parents, steps.as_slice());
        let parts = record_parts(tokens, parents, edges.as_slice(), at);
        let page = match plan {
            Some(q) => self.way_page(q as usize),
            None => None,
        };
        let found = match page {
            Some(page) => self.handle.resolve_ways_late(parts.as_slice(), request_slots, page),
            None => self.handle.resolve_batched_requests_in_slots_late(
                parts.as_slice(),
                request_slots,
            ),
        };
        let Ok(x) = found else {
            return None;
        };
        if x.request_slots.unplaced > 0 {
            // A mid-prompt state found no free unit, and the record that runs may give one back. So
            // these batched requests are looked up after the wait.
            return None;
        }
        proof {
            self.lemma_tokens_stand(parts@, tokens@, at@, all, *parents, fed@);
            assert(found_early(self.handle, all, request_slots@, *parents, x, fed@)) by {
                reveal(found_early);
            }
        }
        let mut half: Option<(Vec<BatchedRequestEnds>, Half<L>)> = None;
        if let Some(q) = plan {
            if !parts.is_empty() {
                half = self.open_ahead(q, parts.as_slice(), &x);
            }
        }
        proof {
            assert(self.only_lent(was) && self.handle == was.handle);
            if half is Some {
                let h = half->0;
                assert(self.half_right(parts@, x, h.0@, h.1) && ready(self.handle, parts@, x)
                    && table_order(parts@) && all_stand(self.handle, parts@, all, *parents, fed@));
                assert(self.half_found(all, *parents, x, fed@, h.0@, h.1)) by {
                    reveal(ExecutionState::half_found);
                }
            }
        }
        Some((x, half))
    }

    /// Parts that are made of such step tokens stand for the batched requests.
    proof fn lemma_tokens_stand(
        &self,
        parts: Seq<InvocationPart<'_>>,
        tokens: Seq<ResolvedBatchedRequestInput<'_>>,
        at: Seq<(u32, &[u32])>,
        all: Seq<NamedBatchedRequest>,
        parents: Ragged<(u64, StepHandle)>,
        fed: Seq<bool>,
    )
        requires
            parts.len() == all.len() && tokens.len() == all.len() && parents@.len() == all.len()
                && at.len() == all.len() && fed.len() == all.len(),
            forall|i: int|
                0 <= i < all.len() ==> part_is(#[trigger] parts[i], tokens[i], (at[i].0, at[i].1@)),
            forall|j: int|
                0 <= j < all.len() ==> (#[trigger] tokens[j]).parents@ == parents@[j] && at[j].0
                    == all[j].batch_index && at[j].1@ == all[j].marks@ && self.waits_or_brings(
                    all[j],
                    tokens[j],
                    fed[j],
                ),
        ensures
            all_stand(self.handle, parts, all, parents, fed),
    {
        reveal(all_stand);
        assert forall|i: int| 0 <= i < all.len() implies if fed[i] {
            stands(
                #[trigger] parts[i],
                all[i],
                parents@[i],
                self.handle.steps().schema().input_form.width as nat,
            )
        } else {
            stands_as(self.handle, parts[i], all[i], parents@[i])
        } by {
            assert(part_is(parts[i], tokens[i], (at[i].0, at[i].1@)));
            assert(tokens[i].parents@ == parents@[i] && self.waits_or_brings(
                all[i],
                tokens[i],
                fed[i],
            ));
            reveal(part_is);
        }
    }

    /// What `t` says that the batched request `x` takes in: as many token IDs as `x` will feed,
    /// whichever they are, or the piece of the prompt that `x` names.
    spec fn waits_or_brings(
        &self,
        x: NamedBatchedRequest,
        t: ResolvedBatchedRequestInput<'_>,
        fed: bool,
    ) -> bool {
        if fed {
            t.take matches ResolvedInputSource::Fed { token_count: tokens, token_ids, .. } && tokens
                == 1 + x.proposed_tokens@.len() && token_ids@.len() == tokens
                * self.handle.steps().schema().input_form.width
        } else {
            match x.take {
                InputSource::Input { root, lo, hi } => t.take matches ResolvedInputSource::Input {
                    root: r,
                    lo: a,
                    hi: b,
                } && r.place() == (root.slot as nat, root.generation) && a == lo && b == hi,
                InputSource::Delivered {
                    root,
                    lo,
                    hi,
                } => t.take matches ResolvedInputSource::Delivered { root: r, lo: a, hi: b }
                    && r.place() == (root.slot as nat, root.generation) && a == lo && b == hi,
                InputSource::Parent => t.take is Parent,
                _ => false,
            }
        }
    }
}

} // verus!
