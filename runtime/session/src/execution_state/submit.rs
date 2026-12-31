//! **A record submitted** ([`ExecutionState::submit_plan`]). Everything that can be refused comes
//! first, and changes nothing that a reader sees: the names, the links with their cells and their
//! fed token IDs, the plan, the values, the buffer part (`checks`), the block (`block`), and the
//! places in the clients' queues. Then the steps are linked and the record goes out (`send`). From
//! there on only a device can fail.
//!
//! | File | What it has | Ends in the join |
//! | --- | --- | --- |
//! | `opened` | the record made without its token IDs, closed with them, or given back | `block::built_right` |
//! | `linked` | the rows of a record after the links, for the notes: ghost | - |
//! | `notes` | the places held, the notes, the buffer part used, the names of the steps | - |
//! | `parts` | names as tokens, links over them: no session | - |
//! | `checks` | what is looked up before anything changes | - |
//! | `early` | what is looked up while a row's token ID is still on its way | - |
//! | `runs` | the numbers of token rows as runs, where they lie: what the rule gives, and the token IDs | `runs_from`, `batched_requests_placed` |
//! | `values` | the stages of the new steps, and what they take in | - |
//! | `block` | batch, pages, the checked block | - |
//! | `ready` | what was looked up, and the checked record that may go out | - |
//! | `send` | links, the path's call, notes, ghosts | `steps::submit::lemma_submit_holds` |
//! | `sent`, `cells` | what the call did, part by part; the cells that the block names | - |
//! | here | the order of the refusals | `steps::still::lemma_still_holds`, for a refusal after the block |
use super::names::*;
#[cfg(verus_keep_ghost)]
use super::last_picks::leaves_right;
#[cfg(verus_keep_ghost)]
use super::steps::{
    run::SessionTransition,
    still::{lemma_still_holds, still},
};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::for_session::{
    undelivered_output_at, only_places, batched_request_feeds,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{lemma_next_first, link_ready, next_are};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{each_placed, places_cover};
#[cfg(verus_keep_ghost)]
use super::clauses::delivery_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    EngineHandle, Lineage, StepsToLink, OpList, fed_last, fed_rows, fed_up,
};
use coral_runtime_execution::session::control::{FedToken, LinkInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{schema_ok, same_place};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::staged::gives_as;
use coral_runtime_execution::session::control::rows::InvocationPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{apart_rows::taken_by, table_order};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{lemma_ready_with_tokens, links_of, ready};
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
use coral_collections::ragged::Ragged;
use coral_runtime_execution::session::control::StepHandle;
use coral_runtime_execution::session::control::{CallErr, CallRefusal};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::all_runs;
use coral_runtime_table_checks::staged_facts::record_group::CheckedStepInvocations;
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
use coral_runtime_plugin::plugin::tensor::TensorData;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{given::lemma_build_home, lemma_later_same};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::outs::steps_in_flight;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::step::block_belongs_to_side;
use coral_runtime_execution::session::readouts::collect::ReadyFeed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::{
    collect::feed_matches_request,
    early::{feed_checked, feeds_ready},
    lemma_output_waits,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::kind_has_no_batched_request;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{numel, TensorCodec, TensorDataV};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_equality_converse, lemma_mul_is_associative,
    lemma_mul_is_commutative,
};
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;

pub(super) mod ahead;
pub(super) mod aux_input_words;
pub(super) mod batch_tokens_match_lineage;
pub(super) mod states_by_request_slot;
pub(super) mod block;
pub(super) mod came;
pub(super) mod cells;
pub(super) mod checks;
pub(super) mod early;
pub(super) mod later;
pub(super) mod linked;
pub(super) mod notes;
pub(super) mod owned;
pub(super) mod opened;
pub(super) mod parts;
pub(super) mod places;
pub(super) mod ready;
pub(super) mod runs;
pub(super) mod send;
pub(super) mod sent;
pub(super) mod unread;
pub(super) mod values;
mod went_out;

#[cfg(verus_keep_ghost)]
use super::rows_ahead::asked;
use block::Judged;
use checks::{batched_requests_below, BufferPartEntry};
use early::Early;
use opened::Half;
#[cfg(verus_keep_ghost)]
use early::{
    all_have_token_per_step, all_stand, has_token_per_step, found_early, lemma_early_parts, stands,
    stands_as,
};
#[cfg(verus_keep_ghost)]
use checks::{fed_marked, lemma_token_ids_then_proposed, taken_as, token_ids_match};
#[cfg(verus_keep_ghost)]
use parts::{part_is, row_at, ResolvedInputSource};
#[cfg(verus_keep_ghost)]
use linked::batch_sent;
use parts::{parent_edges, parent_steps, record_parts, BatchedRequestEnds, ResolvedBatchedRequestInput};
#[cfg(verus_keep_ghost)]
use ready::as_lent;
use ready::{Looked, ReadyInvocation};

verus! {

/// Link `l` takes in what the batched request `x` asks: tokens of the input or tokens delivered
/// before, as many fed tokens, or nothing.
spec fn link_matches_input_source(l: StepsToLink<'_>, x: NamedBatchedRequest) -> bool {
    match x.take {
        InputSource::Input { .. } => l.take is Input,
        InputSource::Delivered { lo, hi, .. } => l.take matches LinkInputs::Delivered {
            lo: a,
            hi: b,
            ..
        } && a == lo && b == hi,
        InputSource::Fed { lo, hi, .. } => l.take matches LinkInputs::Fed {
            token_count: tokens,
            ..
        } && tokens == hi - lo + x.proposed_tokens@.len(),
        InputSource::FromStep { .. } => l.take matches LinkInputs::Fed { token_count: tokens, .. }
            && tokens == 1,
        InputSource::Parent => l.take is Parent,
    }
}

/// For the proof: a record's batched requests as they were asked, and the request slot of each.
type SubmittedInputsAndSlots = (Seq<NamedBatchedRequest>, Seq<u16>);

/// The batched requests of a record with their names looked up, and what is right for each as it
/// was asked: three lists of one length.
struct NamedBatchedRequests<'r, 't> {
    tokens: &'r [ResolvedBatchedRequestInput<'t>],
    /// The parents of each batched request, which its tokens borrow.
    parents: &'r Ragged<(u64, StepHandle)>,
    /// The batch index and the marks of each.
    at: &'r [(u32, &'t [u32])],
}

/// **Under a rule that adds one step a record, a batched request can feed one row of an output only
/// if the output has just that row**: what is fed means the same as the whole output.
proof fn lemma_one_row<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    take: LinkInputs<'_>,
    token_ids: Seq<u8>,
    out: TensorDataV,
    lo: int,
    hi: int,
)
    requires
        take matches LinkInputs::Fed { token_count: tokens, token_id: FedToken::Known(b) } && b@
            == token_ids && tokens == 1,
        token_ids_match(h.steps().schema().input_form, token_ids, out, lo, hi) && hi - lo == 1,
        h.steps().schema().input_form.codec is Int,
        h.rule().feed_ok(
            fed_last(out, 1),
            fed_up(1),
            fed_rows(h.steps().schema().input_form, take),
        ),
    ensures
        lo == 0 && hi == 1,
{
    let f = h.steps().schema().input_form;
    reveal(token_ids_match);
    let cx: CodecEnv = arbitrary();
    let fed = fed_rows(f, take);
    assert(fed_last(out, 1)[0] == Some(out) && fed_up(1)[0] is None && fed.len() == 1);
    h.rule().lemma_feed_meaning(fed_last(out, 1), fed_up(1), fed, cx, 0);
    let (a, b) = (out.meaning(cx)->0, fed[0].meaning(cx)->0);
    assert(fed[0].meaning(cx) is Some && out.meaning(cx) == fed[0].meaning(cx));
    lemma_word_values(out, cx);
    lemma_word_values(fed[0], cx);
    assert(b.len() == fed[0].count());
    assert(fed[0].shape == out.shape.subrange(1, out.shape.len() as int));
    lemma_rows_count(out.shape);
    let (n, c) = (out.rows() as int, fed[0].count() as int);
    assert(n * c == c && c > 0);
    lemma_mul_is_commutative(n, c);
    lemma_mul_basics(c);
    lemma_mul_equality_converse(c, n, 1);
}

/// The meaning of a tensor has one value for each element.
proof fn lemma_word_values(t: TensorDataV, cx: CodecEnv)
    requires
        t.meaning(cx) is Some,
    ensures
        t.meaning(cx)->0.len() == t.count(),
{
    match t.codec {
        TensorCodec::Int(_) => {
            assert(t.meaning(cx) == Some(Seq::new(t.count(), |i: int| t.words()[i] as real)));
        },
        TensorCodec::Table(_) => {
            reveal(TensorDataV::table_meaning);
        },
    }
}

/// A tensor has as many elements as its rows have together.
proof fn lemma_rows_count(s: Seq<nat>)
    requires
        s.len() >= 1,
    ensures
        numel(s) == s[0] * numel(s.subrange(1, s.len() as int)),
    decreases s.len(),
{
    let t = s.subrange(1, s.len() as int);
    if s.len() == 1 {
        assert(s.drop_last() =~= Seq::empty() && t =~= Seq::empty() && s.last() == s[0]);
        assert(numel(Seq::<nat>::empty()) == 1);
        assert(numel(s) == 1 * s[0] && s[0] * 1 == 1 * s[0]);
    } else {
        let a = s.drop_last();
        lemma_rows_count(a);
        let (b, x) = (a.subrange(1, a.len() as int), s.last());
        assert(t.drop_last() =~= b && t.last() == x && a[0] == s[0]);
        assert(numel(s) == numel(a) * x && numel(t) == numel(b) * x && numel(a) == a[0] * numel(b));
        lemma_mul_is_associative(a[0] as int, numel(b) as int, x as int);
    }
}

/// No request slot is in the list twice.
// verus-lint: allow(no-new-open-spec): what a caller shows of its list of request slots
pub(in crate::execution_state) open spec fn no_request_slot_twice(s: Seq<u16>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> (#[trigger] s[i]) != (#[trigger] s[j])
}

/// What a submission brings with the names of its batched requests.
#[allow(clippy::large_enum_variant, reason = "a submission has one, and hands it on at once")]
enum Found<'s> {
    /// All that is looked up: this was done while their tokens were in flight.
    Early(ResolvedBatchedRequests, Vec<bool>),
    /// The request slot of each.
    RequestSlots(&'s [u16]),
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
    /// **A submission that was refused after its block was built left the session as it was**
    /// (`still`).
    proof fn lemma_refused(&self, old: Self, w: Served)
        requires
            old.holds() && old.is_run(w),
            *self == (ExecutionState { path: self.path, delivery: self.delivery, ..old }),
            self.path.view() == old.path.view() && self.path.table() == old.path.table()
                && self.path.startup() == old.path.startup() && self.path.inv(),
            self.places_held(old, w, Multiset::empty()),
        ensures
            self.holds() && self.grew(&old) && self.unchanged(&old) && self.same_clients(&old),
    {
        let t = SessionTransition { old, new: *self, w, w2: w };
        let (e0, e1) = (old.delivery.emitter(), self.delivery.emitter());
        assert forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m) implies each_placed(
            e1,
            m,
        ) by {
            assert(m.add(Multiset::empty()) =~= m);
        }
        assert(still(t)) by {
            reveal(ExecutionState::state_holds);
            reveal(still);
            lemma_state(old.path.view(), old.path.startup().served().d());
            lemma_later_same(old.path.view());
        }
        lemma_still_holds::<P, L, R, F, B, K, W>(t);
        Emitter::lemma_submitted_same(&e0, &e1);
        assert forall|q: ReqId| #[trigger] e1.reserved_places(q) == e0.reserved_places(q) by {
            assert(Multiset::<ReqId>::empty().count(q) == 0);
        }
    }

    /// The invariant of the path holds.
    pub(in crate::execution_state) proof fn lemma_path_stands(&self)
        requires
            self.holds(),
        ensures
            self.path.inv(),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The queues are those of the session itself: no place is held.
    proof fn lemma_none_held(&self, w: Served)
        requires
            self.holds() && self.is_run(w),
        ensures
            self.places_held(*self, w, Multiset::empty()),
    {
        assert(self.run_holds(w));
        assert(delivery_right(self.delivery, self.handle, self.stitched(w))) by {
            reveal(ExecutionState::run_holds);
        }
        reveal(delivery_right);
        let (e, m0, h) = (self.delivery.emitter(), Multiset::<ReqId>::empty(), self.handle);
        Emitter::lemma_extends_refl(&e);
        assert(self.delivery.inv(&h.outputs(), &h.rule(), h.steps().schema(), self.stitched(w)));
        assert(only_places(self.delivery, self.delivery));
        assert forall|q: ReqId| #[trigger] m0.count(q) > 0 implies e.request_is_served(q) by {
            assert(m0.count(q) == 0);
        }
        assert forall|q: ReqId| #[trigger]
            e.reserved_places(q) == e.reserved_places(q) + m0.count(q) by {
            assert(m0.count(q) == 0);
        }
        assert forall|m: Multiset<ReqId>| #[trigger] each_placed(e, m) implies each_placed(
            e,
            m.add(m0),
        ) by {
            assert(m.add(m0) =~= m);
        }
        assert forall|m: Multiset<ReqId>| #[trigger] places_cover(e, m) implies places_cover(
            e,
            m.add(m0),
        ) by {
            assert(m.add(m0) =~= m);
        }
        assert(self.places_held(*self, w, m0));
    }

    /// **The answer of a refused submission is right**, if it gives the reason that the session's
    /// own state gives, where the state gives one.
    proof fn lemma_answer(
        &self,
        old: Self,
        w: Served,
        plan: u32,
        requests: Seq<NamedBatchedRequest>,
        why: CallRefusal,
    )
        requires
            old.holds() && old.is_run(w),
            *self == (ExecutionState { path: self.path, delivery: self.delivery, ..old }),
            self.path.view() == old.path.view() && self.path.table() == old.path.table()
                && self.path.startup() == old.path.startup() && self.path.inv(),
            self.places_held(old, w, Multiset::empty()),
            why is Faulted ==> !old.running(),
            old.submit_refusal(plan, requests) matches Some(x) ==> x == why,
        ensures
            self.submit_plan_right(&old, plan, requests, Err(CallErr::Refused(why))),
    {
        self.lemma_refused(old, w);
        reveal(ExecutionState::submit_plan_right);
    }

    /// The same for a submission that changed nothing.
    proof fn lemma_answer_now(
        &self,
        plan: u32,
        requests: Seq<NamedBatchedRequest>,
        why: CallRefusal,
    )
        requires
            self.holds(),
            why is Faulted ==> !self.running(),
            self.submit_refusal(plan, requests) matches Some(x) ==> x == why,
        ensures
            self.submit_plan_right(self, plan, requests, Err(CallErr::Refused(why))),
    {
        let w = self.lemma_a_run();
        self.lemma_none_held(w);
        assert(self.path.inv()) by {
            reveal(ExecutionState::state_holds);
        }
        self.lemma_answer(*self, w, plan, requests, why);
    }

    /// **A batched request that feeds an output feeds the one that it names, and is allowed to.**
    /// This follows from its tokens, its part and what `resolve` found.
    proof fn lemma_batched_request_feeds(
        &self,
        x: NamedBatchedRequest,
        t: ResolvedBatchedRequestInput,
        p: InvocationPart<'_>,
        f: Option<ReadyFeed<'_>>,
    )
        requires
            self.holds() && !self.names_another_session(x),
            self.tokens_right(x, t) && part_is(p, t, (x.batch_index, x.marks@)),
            self.feed_of(t, f) && batched_request_feeds(self.handle, p.link, f),
        ensures
            x.take is Fed ==> self.feeds(x),
            self.unread_named(x, p.link),
            feed_checked(self.handle, p.link, self.reads.ready()),
    {
        let (h, l) = (self.handle, p.link);
        reveal(ExecutionState::tokens_right);
        reveal(part_is);
        reveal(feed_checked);
        assert(readouts_holds(self.reads) && h.steps().schema().input_form.codec is Int) by {
            reveal(ExecutionState::state_holds);
            reveal(super::clauses::engine_right);
        }
        if let Some(y) = f {
            if y.out is Some {
                lemma_output_waits(self.reads, t.take->ready->0);
                assert(self.reads.ready().contains(*y.out->0));
            }
        }
        if x.take is Fed || x.take is FromStep {
            assert(self.links_as(x, l)) by {
                assert forall|k: int| 0 <= k < x.parents@.len() implies (#[trigger] l.parents@[k]).0
                    == x.parents@[k].0 && l.parents@[k].1@.len() == 1 && l.parents@[k].1@[0].place()
                    == (x.parents@[k].1.slot as nat, x.parents@[k].1.generation) by {
                    assert(t.parents@[k].0 == x.parents@[k].0);
                }
            }
        }
        if let InputSource::Fed { readout, lo, hi } = x.take {
            let (n, chain) = (readout.number, h.steps().schema().chain as int);
            let token_ids = t.take->token_ids@;
            let before = t.parents@[chain].1;
            assert(l.parent(chain) == before) by {
                assert(l.parents@[chain].0 == t.parents@[chain].0);
            }
            let out = match self.reads.output(n) {
                Some(o) => o.out@,
                None => h.output(before)->0,
            };
            let g = x.proposed_tokens@;
            lemma_token_ids_then_proposed(
                h.steps().schema().input_form,
                token_ids,
                out,
                lo as int,
                hi as int,
                g,
            );
            assert(self.feeds_tokens(l, out, lo as int, g)) by {
                let fed = fed_rows(h.steps().schema().input_form, l.take);
                assert forall|j: int| 0 <= j < hi - lo implies (#[trigger] fed[j]).words()
                    == out.row(lo + j).words() by {
                    assert(fed[j] == row_at(h.steps().schema().input_form, token_ids, j));
                }
                assert forall|k: int| 0 <= k < g.len() implies fed[hi - lo + k].words() == seq![
                    (#[trigger] g[k]) as int,
                ] by {
                    assert(fed[hi - lo + k] == row_at(
                        h.steps().schema().input_form,
                        token_ids,
                        hi - lo + k,
                    ));
                }
            }
            if h.rule().width() == 1 {
                reveal(feeds_ready);
                lemma_one_row(h, l.take, token_ids, out, lo as int, hi as int);
            }
        }
    }

    /// `lemma_batched_request_feeds` for every batched request.
    proof fn lemma_batched_requests_feed(
        &self,
        requests: Seq<NamedBatchedRequest>,
        tokens: Seq<ResolvedBatchedRequestInput>,
        parts: Seq<InvocationPart<'_>>,
        back: Seq<Option<ReadyFeed<'_>>>,
    )
        requires
            self.holds() && tokens.len() == requests.len() && parts.len() == requests.len()
                && back.len() == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> !self.names_another_session(#[trigger] requests[i]),
            forall|i: int|
                0 <= i < requests.len() ==> self.tokens_right(#[trigger] requests[i], tokens[i]),
            forall|i: int|
                0 <= i < requests.len() ==> part_is(
                    #[trigger] parts[i],
                    tokens[i],
                    (requests[i].batch_index, requests[i].marks@),
                ),
            forall|i: int| 0 <= i < requests.len() ==> self.feed_of(tokens[i], #[trigger] back[i]),
            forall|i: int|
                0 <= i < requests.len() ==> batched_request_feeds(
                    self.handle,
                    (#[trigger] parts[i]).link,
                    undelivered_output_at(back, i),
                ),
        ensures
            forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] requests[i]).take is Fed ==> self.feeds(
                    requests[i],
                ),
            forall|i: int|
                0 <= i < requests.len() ==> self.unread_named(
                    #[trigger] requests[i],
                    parts[i].link,
                ),
            forall|i: int|
                0 <= i < requests.len() ==> feed_checked(
                    self.handle,
                    (#[trigger] parts[i]).link,
                    self.reads.ready(),
                ),
    {
        assert forall|i: int| 0 <= i < requests.len() implies (requests[i].take is Fed
            ==> self.feeds(requests[i])) && self.unread_named(requests[i], parts[i].link)
            && feed_checked(self.handle, parts[i].link, self.reads.ready()) by {
            assert(!self.names_another_session(requests[i]));
            assert(self.feed_of(tokens[i], back[i]));
            assert(part_is(parts[i], tokens[i], (requests[i].batch_index, requests[i].marks@)));
            self.lemma_batched_request_feeds(requests[i], tokens[i], parts[i], back[i]);
        }
    }

    /// Looks up the batched requests of the record: their numbers and cells, and whether each may
    /// feed what it feeds. `request_slots`: the request slot of each batched request.
    ///
    /// A plan may keep several states for each batched request, and there may be too few free units
    /// for them. If a batched request has proposed tokens, the answer is then `StatesUnkept`, and
    /// the same batched requests may be submitted again without those tokens. If none has, the
    /// record waits for those in flight.
    fn resolve_batched_requests(
        &self,
        plan: usize,
        tokens: &[ResolvedBatchedRequestInput<'_>],
        parts: &[InvocationPart<'_>],
        request_slots: &[u16],
        Ghost(requests): Ghost<Seq<NamedBatchedRequest>>,
    ) -> (r: Result<ResolvedBatchedRequests, CallRefusal>)
        requires
            self.holds() && tokens@.len() == requests.len() && parts@.len() == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> !self.names_another_session(#[trigger] requests[i]),
            forall|i: int|
                0 <= i < requests.len() ==> self.tokens_right(#[trigger] requests[i], tokens@[i]),
            forall|i: int|
                0 <= i < requests.len() ==> part_is(
                    #[trigger] parts@[i],
                    tokens@[i],
                    (requests[i].batch_index, requests[i].marks@),
                ),
            no_request_slot_twice(request_slots@),
        ensures
            r matches Ok(x) ==> ready(self.handle, parts@, x) && table_order(parts@),
            r is Ok ==> forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] requests[i]).take is Fed ==> self.feeds(
                    requests[i],
                ),
            r is Ok ==> forall|i: int|
                0 <= i < requests.len() ==> self.unread_named(
                    #[trigger] requests[i],
                    parts@[i].link,
                ),
            r is Ok ==> forall|i: int|
                0 <= i < parts@.len() ==> feed_checked(
                    self.handle,
                    (#[trigger] parts@[i]).link,
                    self.reads.ready(),
                ),
            r matches Err(why) ==> !(why is Faulted),
    {
        let back = self.ready_feeds(tokens)?;
        proof {
            assert(self.handle.inv()) by {
                reveal(ExecutionState::state_holds);
                reveal(super::clauses::engine_right);
            }
            assert forall|i: int| 0 <= i < back@.len() implies ((#[trigger] back@[i]) matches Some(
                f,
            ) ==> feed_matches_request(self.handle, f)) by {
                assert(self.feed_of(tokens@[i], back@[i]));
            }
        }
        let keeps = self.own.states_a_request(plan);
        let x = if let Some(page) = self.way_page(plan) {
            self.handle.resolve_with_intermediate_states(
                parts,
                back.as_slice(),
                request_slots,
                page,
            )?
        } else if states_by_request_slot::proposed_steps::keeps_state_per_step(
            &self.handle,
            keeps,
        ) {
            let places = match keeps {
                Some(k) => k as usize,
                None => 0,
            };
            match self.handle.resolve_steps(parts, back.as_slice(), request_slots, places) {
                Ok(x) => x,
                Err(CallRefusal::StatesUnkept) if ReadoutCalls::on_way(&self.reads) > 0
                    && !states_by_request_slot::proposed_steps::has_proposed_tokens(
                    parts,
                ) => return Err(CallRefusal::NotCompleted),
                Err(why) => return Err(why),
            }
        } else if keeps.is_none() && self.handle.states_follow_rounds() {
            // The plan leaves no state, as that of the prompts.
            self.handle.resolve_without_states(parts, back.as_slice(), request_slots)?
        } else {
            self.handle.resolve_batched_requests_in_slots(parts, back.as_slice(), request_slots)?
        };
        proof {
            self.lemma_batched_requests_feed(requests, tokens@, parts@, back@);
        }
        Ok(x)
    }

    /// **A batched request that has its token is at the place where it was when it waited for that
    /// token.** `a` are the parts that the batched requests had when they were looked up, `b` the
    /// parts with their tokens. Each goes on from the same steps, and one that is fed brings as
    /// many tokens as its place has steps.
    proof fn lemma_same_places(
        &self,
        a: Seq<InvocationPart<'_>>,
        b: Seq<InvocationPart<'_>>,
        tokens: Seq<ResolvedBatchedRequestInput<'_>>,
        requests: Seq<NamedBatchedRequest>,
        v: Ragged<(u64, StepHandle)>,
        x: ResolvedBatchedRequests,
        fed: Seq<bool>,
    )
        requires
            self.holds() && tokens.len() == requests.len() && b.len() == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> self.tokens_right(#[trigger] requests[i], tokens[i]),
            forall|i: int|
                0 <= i < requests.len() ==> part_is(
                    #[trigger] b[i],
                    tokens[i],
                    (requests[i].batch_index, requests[i].marks@),
                ),
            forall|i: int| 0 <= i < requests.len() ==> (#[trigger] tokens[i]).parents@ == v@[i],
            ready(self.handle, a, x) && table_order(a) && all_stand(
                self.handle,
                a,
                requests,
                v,
                fed,
            ),
            all_have_token_per_step(b, fed, x.requests@, self.handle.steps().schema()),
        ensures
            a.len() == b.len() && table_order(b),
            forall|i: int|
                0 <= i < a.len() ==> (#[trigger] b[i]).batch_index == a[i].batch_index
                    && same_place(self.handle.steps().schema(), a[i].link, b[i].link),
    {
        reveal(all_stand);
        self.lemma_engine_inv();
        self.handle.lemma_steps();
        assert forall|i: int| 0 <= i < a.len() implies (#[trigger] b[i]).batch_index
            == a[i].batch_index && same_place(
            self.handle.steps().schema(),
            a[i].link,
            b[i].link,
        ) by {
            let w = self.handle.steps().schema().input_form.width as nat;
            assert(if fed[i] {
                stands(a[i], requests[i], v@[i], w)
            } else {
                stands_as(self.handle, a[i], requests[i], v@[i])
            });
            assert(self.tokens_right(requests[i], tokens[i]) && tokens[i].parents@ == v@[i]);
            lemma_next_first(
                self.handle.steps(),
                a[i].link,
                x.requests@[i].steps.first as int,
                x.requests@[i].steps,
            );
            reveal(all_have_token_per_step);
            reveal(ExecutionState::tokens_right);
            reveal(part_is);
            reveal(same_place);
        }
        assert forall|i: int, j: int| 0 <= i < j < b.len() implies (#[trigger] b[i]).batch_index < (
        #[trigger] b[j]).batch_index by {
            assert(a[i].batch_index < a[j].batch_index);
        }
    }

    /// **Each batched request that feeds a token feeds one that it may**: `back` is what
    /// `ready_feeds` found of each, in their order.
    fn check_feeds(
        &self,
        parts: &[InvocationPart<'_>],
        back: &[Option<ReadyFeed<'_>>],
        Ghost(tokens): Ghost<Seq<ResolvedBatchedRequestInput<'_>>>,
        Ghost(x): Ghost<ResolvedBatchedRequests>,
    ) -> (r: Result<(), CallRefusal>)
        requires
            self.holds() && self.handle.inv() && ready(self.handle, parts@, x),
            tokens.len() == parts@.len() && back@.len() == parts@.len(),
            forall|j: int| 0 <= j < parts@.len() ==> self.feed_of(tokens[j], #[trigger] back@[j]),
        ensures
            r is Ok ==> forall|j: int|
                0 <= j < parts@.len() ==> batched_request_feeds(
                    self.handle,
                    (#[trigger] parts@[j]).link,
                    undelivered_output_at(back@, j),
                ),
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            assert forall|j: int| 0 <= j < parts@.len() implies ((#[trigger] back@[j]) matches Some(
                f,
            ) ==> feed_matches_request(self.handle, f)) by {
                assert(self.feed_of(tokens[j], back@[j]));
            }
        }
        let mut i: usize = 0;
        while i < parts.len()
            invariant
                self.handle.inv() && i <= parts@.len() && back@.len() == parts@.len(),
                forall|j: int|
                    0 <= j < parts@.len() ==> link_ready(
                        self.handle.steps(),
                        (#[trigger] parts@[j]).link,
                    ),
                forall|j: int|
                    0 <= j < parts@.len() ==> ((#[trigger] back@[j]) matches Some(f)
                        ==> feed_matches_request(self.handle, f)),
                forall|j: int|
                    0 <= j < i ==> batched_request_feeds(
                        self.handle,
                        (#[trigger] parts@[j]).link,
                        undelivered_output_at(back@, j),
                    ),
            decreases parts@.len() - i,
        {
            self.handle.check_fed(&parts[i].link, back[i].as_ref())?;
            i += 1;
        }
        Ok(())
    }

    /// Batched requests that were looked up early have a number each and a mark whether they are
    /// fed.
    proof fn lemma_early_sizes(
        &self,
        requests: Seq<NamedBatchedRequest>,
        of: (Ragged<(u64, StepHandle)>, Seq<u16>),
        x: ResolvedBatchedRequests,
        fed: Seq<bool>,
    )
        requires
            found_early(self.handle, requests, of.1, of.0, x, fed),
        ensures
            fed.len() == requests.len() && x.requests@.len() == requests.len(),
    {
        let early = lemma_early_parts(self.handle, requests, of.1, of.0, x, fed);
        reveal(all_stand);
    }

    /// The batched requests are ready with their tokens as they were without them: each part stands
    /// where the early one stood.
    proof fn lemma_tokens_ready(
        &self,
        parts: Seq<InvocationPart<'_>>,
        tokens: Seq<ResolvedBatchedRequestInput<'_>>,
        requests: Seq<NamedBatchedRequest>,
        of: (Ragged<(u64, StepHandle)>, Seq<u16>),
        x: ResolvedBatchedRequests,
        fed: Seq<bool>,
    )
        requires
            self.holds() && tokens.len() == requests.len() && parts.len() == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> self.tokens_right(#[trigger] requests[i], tokens[i]),
            forall|i: int|
                0 <= i < requests.len() ==> part_is(
                    #[trigger] parts[i],
                    tokens[i],
                    (requests[i].batch_index, requests[i].marks@),
                ),
            found_early(self.handle, requests, of.1, of.0, x, fed) && forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] tokens[i]).parents@ == of.0@[i],
            all_have_token_per_step(parts, fed, x.requests@, self.handle.steps().schema()),
        ensures
            ready(self.handle, parts, x) && table_order(parts),
    {
        self.lemma_engine_inv();
        self.handle.lemma_steps();
        self.handle.lemma_schema();
        let early = lemma_early_parts(self.handle, requests, of.1, of.0, x, fed);
        self.lemma_same_places(early, parts, tokens, requests, of.0, x, fed);
        lemma_ready_with_tokens(self.handle, early, parts, x);
    }

    /// **[`resolve_batched_requests`](Self::resolve_batched_requests) of batched requests that were
    /// looked up before their tokens were there** (`x`): only the tokens are left to do. Each
    /// batched request has to bring as many as were foreseen (`fed`: it is fed), and the step rule
    /// judges them here.
    #[allow(clippy::type_complexity, reason = "for the proof: the rows' parents and their request slots")]
    fn take_token_ids(
        &self,
        tokens: &[ResolvedBatchedRequestInput<'_>],
        parts: &[InvocationPart<'_>],
        x: ResolvedBatchedRequests,
        fed: &[bool],
        Ghost(requests): Ghost<Seq<NamedBatchedRequest>>,
        Ghost(of): Ghost<(Ragged<(u64, StepHandle)>, Seq<u16>)>,
    ) -> (r: Result<ResolvedBatchedRequests, CallRefusal>)
        requires
            self.holds() && tokens@.len() == requests.len() && parts@.len() == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> !self.names_another_session(#[trigger] requests[i]),
            forall|i: int|
                0 <= i < requests.len() ==> self.tokens_right(#[trigger] requests[i], tokens@[i]),
            forall|i: int|
                0 <= i < requests.len() ==> part_is(
                    #[trigger] parts@[i],
                    tokens@[i],
                    (requests[i].batch_index, requests[i].marks@),
                ),
            found_early(self.handle, requests, of.1, of.0, x, fed@) && forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] tokens@[i]).parents@ == of.0@[i],
        ensures
            r matches Ok(y) ==> y == x && ready(self.handle, parts@, x) && table_order(parts@)
                && all_have_token_per_step(parts@, fed@, x.requests@, self.handle.steps().schema()),
            r is Ok ==> forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] requests[i]).take is Fed ==> self.feeds(
                    requests[i],
                ),
            r is Ok ==> forall|i: int|
                0 <= i < requests.len() ==> self.unread_named(
                    #[trigger] requests[i],
                    parts@[i].link,
                ),
            r is Ok ==> forall|i: int|
                0 <= i < parts@.len() ==> feed_checked(
                    self.handle,
                    (#[trigger] parts@[i]).link,
                    self.reads.ready(),
                ),
            r matches Err(why) ==> !(why is Faulted),
    {
        let ghost g = self.handle.steps().schema();
        let width = self.handle.step_input_form().width;
        proof {
            self.lemma_engine_inv();
            self.handle.lemma_steps();
            self.handle.lemma_schema();
            self.lemma_early_sizes(requests, of, x, fed@);
        }
        let mut i: usize = 0;
        while i < parts.len()
            invariant
                parts@.len() == requests.len() && fed@.len() == requests.len() && x.requests@.len()
                    == requests.len() && width == g.input_form.width && g
                    == self.handle.steps().schema() && schema_ok(g),
                i <= parts@.len(),
                forall|j: int|
                    0 <= j < i ==> has_token_per_step(
                        #[trigger] parts@[j],
                        fed@[j],
                        x.requests@[j],
                        g,
                    ),
            decreases parts@.len() - i,
        {
            // Tokens of a prompt are those that were looked up: the batched request names them, and
            // names have not changed.
            let brings = !fed[i] || match &parts[i].link.take {
                LinkInputs::Fed { token_count: n, token_id: FedToken::Known(b) } => *n
                    == x.requests[i].steps.count && match (*n as usize).checked_mul(width) {
                    Some(m) => b.len() == m && self.handle.schema().plain_input_token(b),
                    None => false,
                },
                _ => false,
            };
            if !brings {
                return Err(CallRefusal::BadBinding);
            }
            i += 1;
        }
        proof {
            assert(all_have_token_per_step(parts@, fed@, x.requests@, g)) by {
                reveal(all_have_token_per_step);
            }
            self.lemma_tokens_ready(parts@, tokens@, requests, of, x, fed@);
        }
        let back = self.ready_feeds(tokens)?;
        self.check_feeds(parts, back.as_slice(), Ghost(tokens@), Ghost(x))?;
        proof {
            self.lemma_batched_requests_feed(requests, tokens@, parts@, back@);
        }
        Ok(x)
    }

    /// Looks up the rest: how each batched request ends, and the buffer part. `ends`: how each
    /// ends, if that was looked up before.
    fn look(
        &self,
        plan: usize,
        kind: InvocationKind,
        parts: &[InvocationPart<'_>],
        x: ResolvedBatchedRequests,
        ends: Option<Vec<BatchedRequestEnds>>,
    ) -> (r: Result<Looked, CallRefusal>)
        requires
            self.holds() && self.fault is None && parts@.len() > 0,
            plan < self.path.view().opened.0.spec_plans().len() && kind
                == self.path.view().opened.0.spec_plans()[plan as int].spec_plan_invocation_kind(),
            !kind_has_no_batched_request(kind),
            ready(self.handle, parts@, x),
            forall|i: int|
                0 <= i < parts@.len() ==> feed_checked(
                    self.handle,
                    (#[trigger] parts@[i]).link,
                    self.reads.ready(),
                ),
            ends matches Some(e) ==> e@.len() == parts@.len() && forall|i: int|
                0 <= i < parts@.len() ==> parts::stages_match_link(
                    self.handle.steps(),
                    (#[trigger] parts@[i]).link,
                    self.links(),
                    e@[i],
                ),
        ensures
            r matches Ok(v) ==> self.looked_right(plan, parts@, v) && v.x == x && (
            ends matches Some(e) ==> v.ends == e),
            r matches Err(why) ==> !(why is Faulted),
    {
        let ends = match ends {
            Some(e) => e,
            None => {
                let mut ends: Vec<BatchedRequestEnds> = Vec::with_capacity(parts.len());
                let mut i: usize = 0;
                while i < parts.len()
                    invariant
                        self.holds() && ready(self.handle, parts@, x),
                        i <= parts@.len() && ends@.len() == i,
                        forall|j: int|
                            0 <= j < i ==> parts::stages_match_link(
                                self.handle.steps(),
                                (#[trigger] parts@[j]).link,
                                self.links(),
                                ends@[j],
                            ),
                    decreases parts@.len() - i,
                {
                    ends.push(self.ends_of(&parts[i]));
                    i += 1;
                }
                ends
            },
        };
        self.check_plan(plan, kind, parts, ends.as_slice())?;
        if matches!(kind, InvocationKind::Tokens) {
            self.check_row_stages(plan, parts, &x, ends.as_slice())?;
        }
        if x.request_slots.without_state && self.own.states_a_request(plan).is_some() {
            return Err(self.stores_refuse());
        }
        self.newest(parts, x.requests.as_slice())?;
        let one = match kind {
            InvocationKind::TakesInput | InvocationKind::RunsStep => {
                proof {
                    let (l, n) = (parts@[0].link, x.requests@[0].steps);
                    assert(link_ready(self.handle.steps(), l) && next_are(
                        self.handle.steps(),
                        l,
                        n.first as int,
                        n,
                    ));
                    lemma_next_first(self.handle.steps(), l, n.first as int, n);
                }
                Some(
                    self.buffer_part_for(
                        &parts[0],
                        &x.requests[0].steps.req,
                        matches!(kind, InvocationKind::TakesInput),
                    )?,
                )
            },
            _ => None,
        };
        let v = Looked { x, ends, one };
        proof {
            assert(self.looked_right(plan, parts@, v)) by {
                reveal(ExecutionState::looked_right);
            }
        }
        Ok(v)
    }

    /// What was looked up, the block and the places are all that `send` asks.
    proof fn lemma_can_send(&self, old: Self, w: Served, v: ReadyInvocation<'_, '_>, l: Looked)
        requires
            old.holds() && old.is_run(w) && old.fault is None,
            *self == (ExecutionState { path: self.path, delivery: self.delivery, ..old }),
            self.path.view() == old.path.view() && self.path.table() == old.path.table()
                && self.path.startup() == old.path.startup() && self.path.inv(),
            self.places_held(
                old,
                w,
                notes::emit_reqs(
                    old.resumptions(),
                    l.x.requests@,
                    l.ends@,
                    l.x.requests@.len() as int,
                ),
            ),
            old.looked_right(v.plan, v.parts@, l) && old.env_ahead(
                w,
                links_of(v.parts@),
                v.judged@.g.leaves.env@,
            ),
            *v.x == l.x && v.ends@ == l.ends@ && v.one == l.one,
            forall|i: int| 0 <= i < v.parts@.len() ==> fed_marked((#[trigger] v.parts@[i]).link),
            old.judged_right(
                v.plan,
                v.parts@,
                (l.x.requests@, l.ends@),
                as_lent(l.one),
                v.c,
                v.judged@,
            ) && v.judged@.taken == taken_by(old.handle, v.parts@, l.x),
            leaves_right(
                v.left,
                old.path.view().opened.0.spec_plans()[v.plan as int].spec_writes_kept_outputs(),
                v.judged@.kind,
            ),
            old.feed_right(v.plan, v.parts@, l.x.requests@, v.judged@),
            steps_in_flight(old.path.view().in_flight) < old.path.view().depth
                && old.path.view().next + all_runs(v.c.updates()).len() + 1 < u64::MAX,
        ensures
            self.can_send(old, w, v),
    {
        reveal(ExecutionState::looked_right);
        reveal(ExecutionState::can_send);
        old.lemma_later_batched_requests(w, v.parts@, l.x, l.ends@);
    }

    /// `submit_plan`, for batched requests whose names were looked up. For the proof: the batched
    /// requests as they were asked, and their request slots.
    fn submit_tokens(
        &mut self,
        plan: u32,
        kind: InvocationKind,
        named: NamedBatchedRequests<'_, '_>,
        found: Found<'_>,
        half: Option<(Vec<BatchedRequestEnds>, Half<L>)>,
        Ghost(asked): Ghost<SubmittedInputsAndSlots>,
    ) -> (r: Result<SentInvocation, CallErr>)
        requires
            old(self).holds() && old(self).running(),
            old(self).submit_refusal(plan, asked.0) is None,
            plan < old(self).path.view().opened.0.spec_plans().len() && kind == old(
                self,
            ).path.view().opened.0.spec_plans()[plan as int].spec_plan_invocation_kind(),
            steps_in_flight(old(self).path.view().in_flight) < old(self).path.view().depth,
            asked.0.len() > 0 && named.tokens@.len() == asked.0.len() && named.at@.len()
                == asked.0.len(),
            forall|i: int|
                0 <= i < asked.0.len() ==> old(self).tokens_right(
                    #[trigger] asked.0[i],
                    named.tokens@[i],
                ) && named.at@[i].0 == asked.0[i].batch_index && named.at@[i].1@
                    == asked.0[i].marks@,
            named.parents@.len() == asked.0.len(),
            forall|i: int|
                0 <= i < asked.0.len() ==> (#[trigger] named.tokens@[i]).parents@
                    == named.parents@[i],
            found matches Found::Early(x, fed) ==> found_early(
                old(self).handle,
                asked.0,
                asked.1,
                *named.parents,
                x,
                fed@,
            ),
            found matches Found::RequestSlots(s) ==> no_request_slot_twice(s@),
            half matches Some(h) ==> found matches Found::Early(x, fed) && old(self).half_found(
                asked.0,
                *named.parents,
                x,
                fed@,
                h.0@,
                h.1,
            ),
        ensures
            final(self).submit_plan_right(&*old(self), plan, asked.0, r),
            r matches Ok(x) ==> last_record_matches_submission(
                final(self).kinds@,
                asked.0,
                x.steps@,
            ),
    {
        let (tokens, parents, at) = (named.tokens, named.parents, named.at);
        let ghost (requests, v) = (asked.0, *parents);
        let ghost (old, w) = (*self, self.lemma_a_run());
        let steps = parent_steps(parents);
        let edges = parent_edges(parents, steps.as_slice());
        let parts = record_parts(tokens, parents, edges.as_slice(), at);
        let ghost was = found;
        let looked_up = matches!(found, Found::Early(..));
        proof {
            if half is Some {
                let h = half->0;
                old.lemma_found_block_on_side(requests, v, was->Early_0, was->Early_1@, h.0@, h.1);
            }
        }
        let found = match found {
            Found::Early(x, fed) => self.take_token_ids(
                tokens,
                parts.as_slice(),
                x,
                fed.as_slice(),
                Ghost(requests),
                Ghost((v, asked.1)),
            ),
            Found::RequestSlots(s) => self.resolve_batched_requests(
                plan as usize,
                tokens,
                parts.as_slice(),
                s,
                Ghost(requests),
            ),
        };
        let (ends, open) = match half {
            Some((e, o)) => (Some(e), Ok(o)),
            None => (
                None,
                Err(
                    if looked_up {
                        BlockOrigin::Looked
                    } else {
                        BlockOrigin::Never
                    },
                ),
            ),
        };
        proof {
            old.lemma_takes_batched_requests(requests, tokens@, parts@, at@);
            old.lemma_parents_live(plan, requests, tokens@);
            if open is Ok && found is Ok {
                let (e, o, x, fed) = (ends->0@, open->Ok_0, was->Early_0, was->Early_1@);
                self.lemma_half_brought(parts@, tokens@, requests, (v, x, fed), e, o);
                self.lemma_half_ends(parts@, x, e, o);
            }
        }
        let looked = match found {
            Ok(x) => self.look(plan as usize, kind, parts.as_slice(), x, ends),
            Err(why) => Err(why),
        };
        match looked {
            Ok(v) => self.build_and_submit(
                plan,
                parts.as_slice(),
                v,
                open,
                Ghost(w),
                Ghost(requests),
            ),
            Err(why) => {
                proof {
                    old.lemma_none_held(w);
                    self.lemma_path_stands();
                }
                if let Ok(o) = open {
                    self.discard_opened_record(o);
                }
                proof {
                    self.lemma_answer(old, w, plan, requests, why);
                }
                Err(CallErr::Refused(why))
            },
        }
    }

    /// What was built holds the block of its plan on this path.
    proof fn lemma_built_home(
        &self,
        w: Served,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        b: (
            CheckedStepInvocations,
            Option<Vec<usize>>,
            Ghost<Judged>,
            <DriverListOf<L> as StoreDrivers>::Actions,
        ),
    )
        requires
            self.built_right(w, plan, parts, v, b),
        ensures
            block_belongs_to_side(b.0.record(), self.path.view().fixed),
    {
        reveal(ExecutionState::built_right);
        reveal(ExecutionState::judged_right);
        lemma_build_home(
            (self.path.view(), self.path.view()),
            (self.path.table(), self.path.table()),
            b.2@.g,
            b.0,
        );
    }

    /// There are numbers left for the record, for the updates before it and for one more after it.
    fn has_record_numbers_left(&self, c: &CheckedStepInvocations) -> (room: bool)
        requires
            self.path.inv(),
        ensures
            room ==> self.path.view().next + all_runs(c.updates()).len() + 1 < u64::MAX,
    {
        match c.runs() {
            Some(runs) => match self.path.next_record().checked_add(runs) {
                Some(n) => n < u64::MAX - 1,
                None => false,
            },
            None => false,
        }
    }

    /// **Builds the block, holds the places, and sends the record.** From here on a refusal leaves
    /// other values in two fields, but nothing that a reader can see. `open`: the record as it was
    /// made before its tokens were there. It gets them here, and is made anew if it cannot go out
    /// like that. `Err`: nothing was opened, and whether its batched requests were looked up.
    fn build_and_submit(
        &mut self,
        plan: u32,
        parts: &[InvocationPart<'_>],
        v: Looked,
        open: Result<Half<L>, BlockOrigin>,
        Ghost(w): Ghost<Served>,
        Ghost(requests): Ghost<Seq<NamedBatchedRequest>>,
    ) -> (r: Result<SentInvocation, CallErr>)
        requires
            old(self).holds() && old(self).is_run(w) && old(self).running(),
            old(self).looked_right(plan as usize, parts@, v),
            open matches Ok(o) ==> old(self).half_right(parts@, v.x, v.ends@, o),
            steps_in_flight(old(self).path.view().in_flight) < old(self).path.view().depth,
            old(self).submit_refusal(plan, requests) is None && parts@.len() == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] requests[i]).take is Fed ==> old(
                    self,
                ).feeds(requests[i]),
            forall|i: int|
                0 <= i < requests.len() ==> old(self).unread_named(
                    #[trigger] requests[i],
                    parts@[i].link,
                ),
            forall|i: int|
                0 <= i < requests.len() ==> link_matches_input_source(
                    parts@[i].link,
                    #[trigger] requests[i],
                ),
            forall|i: int| 0 <= i < requests.len() ==> fed_marked((#[trigger] parts@[i]).link),
            forall|i: int|
                0 <= i < requests.len() ==> parts@[i].batch_index == (
                #[trigger] requests[i]).batch_index,
            old(self).live_parents(requests),
        ensures
            final(self).submit_plan_right(&*old(self), plan, requests, r),
            r matches Ok(x) ==> last_record_matches_submission(
                final(self).kinds@,
                requests,
                x.steps@,
            ),
    {
        let ghost old = *self;
        proof {
            old.lemma_none_held(w);
        }
        let (built, made) = match open {
            Ok(o) => self.close_or_build(plan as usize, parts, &v, o, Ghost(w)),
            Err(how) => (self.build(plan as usize, parts, &v, Ghost(w)), how),
        };
        let b = match built {
            Ok(b) => b,
            Err(why) => {
                proof {
                    self.lemma_answer(old, w, plan, requests, why);
                }
                return Err(CallErr::Refused(why));
            },
        };
        proof {
            old.lemma_built_says(w, plan as usize, requests, parts@, v, b);
        }
        // The record's number and the one after it must fit the number type. A record that is
        // refused here goes back to the path, which then has its plan's block again.
        if !self.has_record_numbers_left(&b.0) {
            self.path.give_back(b.0);
            proof {
                self.lemma_answer(old, w, plan, requests, CallRefusal::Full);
            }
            return Err(CallErr::Refused(CallRefusal::Full));
        }
        proof {
            old.lemma_can_reserve(w, plan as usize, parts@, v);
        }
        if !self.reserve_all(&v.x, v.ends.as_slice(), Ghost(w)) {
            self.path.give_back(b.0);
            proof {
                self.lemma_answer(old, w, plan, requests, CallRefusal::Full);
            }
            return Err(CallErr::Refused(CallRefusal::Full));
        }
        self.reserve_and_submit(plan, parts, v, (b, made), Ghost((old, w, requests)))
    }

    /// **Sends the record**: places are held for its outputs (`reserve_all`), and `b.0` is what was
    /// built of it. `was`: the session as it was asked, a run of it, and the batched requests.
    #[allow(clippy::type_complexity, reason = "what `build` gives, and for the proof the session as it was, its run and the rows")]
    fn reserve_and_submit(
        &mut self,
        plan: u32,
        parts: &[InvocationPart<'_>],
        v: Looked,
        b: (
            (
                CheckedStepInvocations,
                Option<Vec<usize>>,
                Ghost<Judged>,
                <DriverListOf<L> as StoreDrivers>::Actions,
            ),
            BlockOrigin,
        ),
        Ghost(was): Ghost<(Self, Served, Seq<NamedBatchedRequest>)>,
    ) -> (r: Result<SentInvocation, CallErr>)
        requires
            was.0.holds() && was.0.is_run(was.1) && was.0.running(),
            *old(self) == (ExecutionState {
                path: old(self).path,
                delivery: old(self).delivery,
                ..was.0
            }),
            old(self).path.view() == was.0.path.view() && old(self).path.table()
                == was.0.path.table() && old(self).path.startup() == was.0.path.startup() && old(
                self,
            ).path.inv(),
            old(self).places_held(
                was.0,
                was.1,
                notes::emit_reqs(
                    was.0.resumptions(),
                    v.x.requests@,
                    v.ends@,
                    v.x.requests@.len() as int,
                ),
            ),
            was.0.looked_right(plan as usize, parts@, v) && was.0.built_right(
                was.1,
                plan as usize,
                parts@,
                v,
                b.0,
            ),
            steps_in_flight(was.0.path.view().in_flight) < was.0.path.view().depth
                && was.0.path.view().next + all_runs(b.0.0.updates()).len() + 1 < u64::MAX,
            was.0.submit_refusal(plan, was.2) is None && parts@.len() == was.2.len(),
            forall|i: int|
                0 <= i < was.2.len() ==> (#[trigger] was.2[i]).take is Fed ==> was.0.feeds(
                    was.2[i],
                ),
            forall|i: int|
                0 <= i < was.2.len() ==> (#[trigger] was.2[i]).take is FromStep
                    ==> was.0.feeds_unread(was.2[i]),
            forall|i: int|
                0 <= i < was.2.len() ==> link_matches_input_source(
                    parts@[i].link,
                    #[trigger] was.2[i],
                ),
            forall|i: int| 0 <= i < was.2.len() ==> fed_marked((#[trigger] parts@[i]).link),
            forall|i: int|
                0 <= i < was.2.len() ==> parts@[i].batch_index == (#[trigger] was.2[i]).batch_index,
            was.0.live_parents(was.2),
        ensures
            final(self).submit_plan_right(&was.0, plan, was.2, r),
            r matches Ok(x) ==> last_record_matches_submission(final(self).kinds@, was.2, x.steps@),
    {
        let ghost (old, w, requests) = was;
        let ((c, left, judged, own), made) = b;
        let ghost l = v;
        let Looked { x: numbers, ends: owner_ends, one: buffer_part } = v;
        let v = ReadyInvocation {
            plan: plan as usize,
            parts,
            x: &numbers,
            ends: owner_ends.as_slice(),
            c,
            left,
            one: buffer_part,
            judged,
        };
        proof {
            self.lemma_built_goes(old, w, v, l, own);
            old.lemma_gives_outputs(plan as usize, parts@, l, requests);
        }
        let r = match self.send(v, own, Ghost(old), Ghost(w)) {
            Ok(x) => Ok(SentInvocation { invocation: x.invocation, steps: x.steps, made }),
            Err(e) => Err(e),
        };
        proof {
            self.lemma_went_answer(old, plan, parts@, l.ends@, requests, r);
        }
        r
    }

    /// The parents that the batched requests name were found as live steps, and none is another
    /// session's.
    proof fn lemma_parents_live(
        &self,
        plan: u32,
        requests: Seq<NamedBatchedRequest>,
        tokens: Seq<ResolvedBatchedRequestInput<'_>>,
    )
        requires
            self.submit_refusal(plan, requests) is None && tokens.len() == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> self.tokens_right(#[trigger] requests[i], tokens[i]),
        ensures
            self.live_parents(requests),
    {
        reveal(ExecutionState::live_parents);
        assert forall|i: int, k: int|
            0 <= i < requests.len() && 0 <= k < requests[i].parents@.len() implies self.step(
            (#[trigger] requests[i].parents@[k]).1,
        ) is Some by {
            assert(self.tokens_right(requests[i], tokens[i]) && !self.names_another_session(
                requests[i],
            ));
            reveal(ExecutionState::tokens_right);
            let (n, t) = (requests[i].parents@[k].1, tokens[i].parents@[k].1);
            assert(n.session == self.session_num);
            self.lemma_step_of(n, t);
        }
    }

    /// Each link takes in what its batched request asks, and one that is fed several tokens marks
    /// each of its steps.
    proof fn lemma_takes_batched_requests(
        &self,
        requests: Seq<NamedBatchedRequest>,
        tokens: Seq<ResolvedBatchedRequestInput<'_>>,
        parts: Seq<InvocationPart<'_>>,
        at: Seq<(u32, &[u32])>,
    )
        requires
            tokens.len() == requests.len() && parts.len() == requests.len() && at.len()
                == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> self.tokens_right(#[trigger] requests[i], tokens[i]),
            forall|i: int|
                0 <= i < requests.len() ==> part_is(
                    #[trigger] parts[i],
                    tokens[i],
                    (at[i].0, at[i].1@),
                ),
            forall|i: int|
                0 <= i < requests.len() ==> at[i].0 == (#[trigger] requests[i]).batch_index
                    && at[i].1@ == requests[i].marks@,
        ensures
            forall|i: int|
                0 <= i < requests.len() ==> link_matches_input_source(
                    parts[i].link,
                    #[trigger] requests[i],
                ),
            forall|i: int| 0 <= i < requests.len() ==> fed_marked((#[trigger] parts[i]).link),
            forall|i: int|
                0 <= i < requests.len() ==> parts[i].batch_index == (
                #[trigger] requests[i]).batch_index,
    {
        assert forall|i: int|
            #![trigger requests[i]]
            #![trigger parts[i]]
            0 <= i < requests.len() implies link_matches_input_source(parts[i].link, requests[i])
            && fed_marked(parts[i].link) && parts[i].batch_index == requests[i].batch_index by {
            assert(self.tokens_right(requests[i], tokens[i]) && part_is(
                parts[i],
                tokens[i],
                (at[i].0, at[i].1@),
            ));
            reveal(ExecutionState::tokens_right);
            reveal(part_is);
        }
    }

    /// The batch of the last record gives the outputs of the batched requests that were asked,
    /// since their links do.
    proof fn lemma_rows_sent(
        &self,
        parts: Seq<InvocationPart<'_>>,
        ends: Seq<BatchedRequestEnds>,
        requests: Seq<NamedBatchedRequest>,
        x: Seq<AddedSteps>,
    )
        requires
            batch_sent(self.kinds@, parts, ends) && parts.len() == requests.len() && x.len()
                == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> parts[i].batch_index == (
                #[trigger] requests[i]).batch_index,
            forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] x[i]).reads@.len() == ends[i].gives.count,
        ensures
            last_record_matches_submission(self.kinds@, requests, x),
    {
        reveal(batch_sent);
        reveal(last_record_matches_submission);
        if let SubmittedAs::Tokens(b) = self.kinds@.last() {
            assert forall|i: int| 0 <= i < requests.len() implies (
            #[trigger] requests[i]).batch_index < b.requests@.len()
                && b.requests@[requests[i].batch_index as int].emit_count()
                == x[i].reads@.len() by {
                assert(parts[i].batch_index == requests[i].batch_index && x[i].reads@.len()
                    == ends[i].gives.count);
                b.requests@[requests[i].batch_index as int].lemma_gives();
            }
        }
    }

    /// The outputs that the session found of one batched request before its link are as many as the
    /// batched request gives.
    proof fn lemma_gives_batched_request(
        &self,
        k: StepsToLink,
        x: NamedBatchedRequest,
        e: BatchedRequestEnds,
    )
        requires
            link_ready(self.handle.steps(), k) && parts::stages_match_link(
                self.handle.steps(),
                k,
                self.links(),
                e,
            ) && link_matches_input_source(k, x),
        ensures
            gives_right(x, e.gives.count as int),
    {
        let d = self.handle.steps();
        assert(gives_as(d, k, e.gives)) by {
            reveal(parts::stages_match_link);
        }
        if k.take is Input || k.take is Delivered {
            d.lemma_one_output(k);
        } else {
            d.lemma_word_gives(k);
        }
    }

    /// The outputs that the session found of each batched request before the links are as many as
    /// the batched request gives.
    proof fn lemma_gives_outputs(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        requests: Seq<NamedBatchedRequest>,
    )
        requires
            self.looked_right(plan, parts, v),
            parts.len() == requests.len() && forall|i: int|
                0 <= i < requests.len() ==> link_matches_input_source(
                    parts[i].link,
                    #[trigger] requests[i],
                ),
        ensures
            forall|i: int|
                0 <= i < requests.len() ==> gives_right(
                    #[trigger] requests[i],
                    v.ends@[i].gives.count as int,
                ),
    {
        reveal(ExecutionState::looked_right);
        assert forall|i: int| 0 <= i < requests.len() implies gives_right(
            #[trigger] requests[i],
            v.ends@[i].gives.count as int,
        ) by {
            self.lemma_gives_batched_request(parts[i].link, requests[i], v.ends@[i]);
        }
    }

    /// The link of each batched request adds at least one step.
    proof fn lemma_rows_counted(&self, plan: usize, parts: Seq<InvocationPart<'_>>, v: Looked)
        requires
            self.holds() && self.looked_right(plan, parts, v),
        ensures
            v.x.requests@.len() == parts.len(),
            forall|i: int|
                0 <= i < v.x.requests@.len() ==> (#[trigger] v.x.requests@[i]).steps.count >= 1,
    {
        reveal(ExecutionState::looked_right);
        self.lemma_engine_inv();
        assert forall|i: int| 0 <= i < v.x.requests@.len() implies (
        #[trigger] v.x.requests@[i]).steps.count >= 1 by {
            assert(link_ready(self.handle.steps(), parts[i].link) && next_are(
                self.handle.steps(),
                parts[i].link,
                v.x.requests@[i].steps.first as int,
                v.x.requests@[i].steps,
            ));
            lemma_next_first(
                self.handle.steps(),
                parts[i].link,
                v.x.requests@[i].steps.first as int,
                v.x.requests@[i].steps,
            );
        }
    }

    /// What `reserve_all` asks.
    proof fn lemma_can_reserve(
        &self,
        w: Served,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
    )
        requires
            self.holds() && self.is_run(w) && self.looked_right(plan, parts, v),
        ensures
            self.handle.inv() && self.delivery.inv(
                &self.handle.outputs(),
                &self.handle.rule(),
                self.handle.steps().schema(),
                self.stitched(w),
            ),
            v.ends@.len() == v.x.requests@.len(),
    {
        assert(self.run_holds(w));
        reveal(ExecutionState::looked_right);
        reveal(ExecutionState::run_holds);
        reveal(delivery_right);
        assert(self.handle.inv()) by {
            reveal(ExecutionState::state_holds);
            reveal(super::clauses::engine_right);
        }
    }

    /// **Submits a record**: links the steps of `requests` and has plan `plan` run them, after the
    /// updates that the block table needs. `early`: what was found of the batched requests before
    /// their tokens were there. Without it all is looked up here. `request_slots`: the request slot
    /// of each batched request, if they have some.
    pub(super) fn submit_plan(
        &mut self,
        plan: u32,
        requests: &[&NamedBatchedRequest],
        early: Option<Early<L>>,
        request_slots: &[u16],
    ) -> (r: Result<SentInvocation, CallErr>)
        requires
            old(self).holds(),
            early matches Some(e) ==> old(self).early_right(asked(requests@), request_slots@, e),
            no_request_slot_twice(request_slots@),
        ensures
            final(self).submit_plan_right(&*old(self), plan, asked(requests@), r),
            r matches Ok(x) ==> last_record_matches_submission(
                final(self).kinds@,
                asked(requests@),
                x.steps@,
            ),
    {
        let ghost (old, w) = (*self, self.lemma_a_run());
        let ghost asked_with = early;
        let mut half = None;
        let early = match early {
            Some(Early { parents, x, half: made, fed }) => {
                half = made;
                Some(Early { parents, x, half: None, fed })
            },
            None => None,
        };
        let r = self.submit_rows(plan, requests, early, request_slots, &mut half);
        if let Some((_, o)) = half {
            proof {
                old.lemma_none_held(w);
                self.lemma_path_stands();
                old.lemma_early_block_on_side(old, asked(requests@), request_slots@, asked_with);
            }
            self.discard_opened_record(o);
            proof {
                reveal(ExecutionState::submit_plan_right);
                self.lemma_answer(old, w, plan, asked(requests@), r->Err_0->Refused_0);
            }
        }
        r
    }

    /// `submit_plan`, with the record that was made early in `half`, which is taken once the record
    /// is to be sent. If `half` is still there afterwards, the submission was refused and nothing
    /// changed.
    fn submit_rows(
        &mut self,
        plan: u32,
        requests: &[&NamedBatchedRequest],
        early: Option<Early<L>>,
        request_slots: &[u16],
        half: &mut Option<(Vec<BatchedRequestEnds>, Half<L>)>,
    ) -> (r: Result<SentInvocation, CallErr>)
        requires
            old(self).holds(),
            early matches Some(e) ==> old(self).early_right(asked(requests@), request_slots@, e),
            (*old(half)) matches Some(h) ==> early matches Some(e) && old(self).half_found(
                asked(requests@),
                e.parents,
                e.x,
                e.fed@,
                h.0@,
                h.1,
            ),
            no_request_slot_twice(request_slots@),
        ensures
            final(self).submit_plan_right(&*old(self), plan, asked(requests@), r),
            r matches Ok(x) ==> last_record_matches_submission(
                final(self).kinds@,
                asked(requests@),
                x.steps@,
            ),
            (*final(half)) is Some ==> *final(half) == *old(half) && *final(self) == *old(self)
                && r matches Err(CallErr::Refused(_)),
    {
        let ghost all = asked(requests@);
        let stopped = self.fault.is_some();
        if stopped {
            proof {
                self.lemma_answer_now(plan, all, CallRefusal::Faulted);
            }
            return Err(CallErr::Refused(CallRefusal::Faulted));
        }
        let mut i: usize = 0;
        while i < requests.len()
            invariant
                *self == *old(self) && self.holds() && self.running(),
                all == asked(requests@),
                i <= requests@.len() && forall|j: int|
                    0 <= j < i ==> !self.names_another_session(#[trigger] all[j]),
            decreases requests@.len() - i,
        {
            assert(all[i as int] == *requests@[i as int]);
            if self.has_other(requests[i]) {
                proof {
                    self.lemma_answer_now(plan, all, CallRefusal::OtherSession);
                }
                return Err(CallErr::Refused(CallRefusal::OtherSession));
            }
            i += 1;
        }
        let kind = match self.kind_of(plan) {
            Ok(k) => k,
            Err(why) => {
                proof {
                    self.lemma_answer_now(plan, all, why);
                }
                return Err(CallErr::Refused(why));
            },
        };
        // Without a feed table the plan has no place to say which batched request reads its token
        // on the GPU.
        let table = self.has_table(plan as usize);
        i = 0;
        while i < requests.len()
            invariant
                *self == *old(self) && self.holds() && self.running() && all == asked(requests@),
                plan < self.path.view().opened.0.spec_plans().len() && table == (
                self.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is Some),
                !kind_has_no_batched_request(
                    self.path.view().opened.0.spec_plans()[plan as int].spec_plan_invocation_kind(),
                ),
                forall|j: int|
                    0 <= j < requests@.len() ==> !self.names_another_session(#[trigger] all[j]),
                i <= requests@.len() && (!table ==> forall|j: int|
                    0 <= j < i ==> !((#[trigger] all[j]).take is FromStep)),
            decreases requests@.len() - i,
        {
            let unread = !table && matches!(&requests[i].take, InputSource::FromStep { .. });
            assert(all[i as int] == *requests@[i as int]);
            if unread {
                proof {
                    self.lemma_answer_now(plan, all, CallRefusal::Unsupported);
                }
                return Err(CallErr::Refused(CallRefusal::Unsupported));
            }
            i += 1;
        }
        // This comes before anything is made with a place for each batch index, since a caller may
        // name any number.
        if requests.is_empty() || !batched_requests_below(
            requests,
            self.batched_requests_of_plan(plan as usize, kind, requests.len()),
        ) {
            proof {
                self.lemma_answer_now(plan, all, CallRefusal::BadBinding);
            }
            return Err(CallErr::Refused(CallRefusal::BadBinding));
        }
        let (known, found) = match early {
            Some(e) => (Ok(e.parents), Found::Early(e.x, e.fed)),
            None => (
                self.parents_of_batched_requests(requests),
                Found::RequestSlots(request_slots),
            ),
        };
        let parents = match known {
            Ok(p) => p,
            Err(why) => {
                proof {
                    self.lemma_answer_now(plan, all, why);
                }
                return Err(CallErr::Refused(why));
            },
        };
        assert forall|j: int| 0 <= j < requests@.len() implies self.parents_right(
            requests@[j].parents@,
            #[trigger] parents@[j],
        ) by {
            assert(all[j] == *requests@[j]);
        }
        let mut tokens: Vec<ResolvedBatchedRequestInput> = Vec::with_capacity(requests.len());
        let mut at: Vec<(u32, &[u32])> = Vec::with_capacity(requests.len());
        i = 0;
        while i < requests.len()
            invariant
                *self == *old(self) && self.holds() && self.running() && self.submit_refusal(
                    plan,
                    all,
                ) is None,
                i <= requests@.len() && tokens@.len() == i && at@.len() == i,
                parents@.len() == requests@.len() && forall|j: int|
                    0 <= j < requests@.len() ==> self.parents_right(
                        requests@[j].parents@,
                        #[trigger] parents@[j],
                    ),
                all == asked(requests@),
                forall|j: int|
                    0 <= j < i ==> self.tokens_right(#[trigger] all[j], tokens@[j]) && at@[j].0
                        == all[j].batch_index && at@[j].1@ == all[j].marks@,
                forall|j: int| 0 <= j < i ==> (#[trigger] tokens@[j]).parents@ == parents@[j],
                found matches Found::Early(x, fed) ==> found_early(
                    self.handle,
                    all,
                    request_slots@,
                    parents,
                    x,
                    fed@,
                ),
                found matches Found::RequestSlots(s) ==> no_request_slot_twice(s@),
                *half == *old(half),
                (*half) matches Some(h) ==> found matches Found::Early(x, fed) && self.half_found(
                    all,
                    parents,
                    x,
                    fed@,
                    h.0@,
                    h.1,
                ),
            decreases requests@.len() - i,
        {
            assert(all[i as int] == *requests@[i as int]);
            match self.tokens_of(requests[i], parents.row(i)) {
                Ok(t) => tokens.push(t),
                Err(why) => {
                    proof {
                        self.lemma_answer_now(plan, all, why);
                    }
                    return Err(CallErr::Refused(why));
                },
            }
            at.push((requests[i].batch_index, requests[i].marks.as_slice()));
            i += 1;
        }
        let full = self.path.step_submissions_in_flight() >= self.path.depth();
        if full {
            proof {
                self.lemma_answer_now(plan, all, CallRefusal::Full);
            }
            return Err(CallErr::Refused(CallRefusal::Full));
        }
        let named = NamedBatchedRequests {
            tokens: tokens.as_slice(),
            parents: &parents,
            at: at.as_slice(),
        };
        self.submit_tokens(plan, kind, named, found, half.take(), Ghost((all, request_slots@)))
    }
}

} // verus!
