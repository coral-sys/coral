//! **A record's numbers as runs**: for each batch index of the record and each client input of its
//! plan, the numbers of that batched request's steps, where they lie in memory. No list of single
//! values is made.
//!
//! They come in two parts. What the rule gives, positions and settings ([`rule_runs`]), depends on
//! no token, so a record that is made ahead has it before its tokens are there. The tokens are the
//! other part ([`token_ids_of_batched_requests`]): one run for each batched request, from the
//! request's own text or from the token that came back. The first part is a map that names no token
//! (`rule_env`); the second adds the tokens to it, and changes nothing there (`env_grows`). So what
//! was written ahead still stands after the wait, by proof and without a look.
//!
//! The runs borrow the engine's part of the session and the links, never the path, which is written
//! to while they are lent.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::super::preempt::RequestsByRun;
use super::super::*;
use super::ahead::*;
#[cfg(verus_keep_ghost)]
use super::block::batch_as;
#[cfg(verus_keep_ghost)]
use super::checks::taken_as;
use super::parts::*;
#[cfg(verus_keep_ghost)]
use super::places::{
    inputs_placed, lemma_all_inputs_grow, lemma_inputs_grow, lemma_tied_places_match,
    lemma_ruled_inputs, lemma_token_input_no_place,
};
use super::values::step_inputs_of_link;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::reqs_admitted;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::batched_requests::table_order;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::link_ready;
use coral_runtime_execution::session::control::rows::{InvocationPart, BatchedRequestNumbers};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::taken::batch_len;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::in_turn;
use coral_runtime_execution::session::control::{Lineage, LinkInputs, CallRefusal};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{links_of, ready};
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    numbers::{lemma_inputs_runs, lemma_inputs_token_ids, step_runs, step_late_tokens},
    view::KeptSides,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaf_runs::{
    depth_of, holds_rule, in_steps, batch_index_runs, lemma_due_ruled, lemma_holds_next,
    lemma_holds_none, lemma_rule_stays, lemma_ruled_batched_request, batched_request_ruled,
    rule_env, runs_added, runs_batched_request,
};
use coral_runtime_execution::session::leaf_runs::{
    empty_run, push_runs, token_id_run, RuledBatchedRequest,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::{
    rises_to, values_given, run_has_value, RunLeafValues,
};
use coral_runtime_execution::session::leaves_given::{StepInputs, RuleLeaves, BatchedRequestAddedSteps};
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::{
    kept::late_of,
    leaf::steps_of,
    listed::{
        is_late, lemma_run_there, lemma_runs_grow, number_right, input_run_at, run_right,
        input_runs_right, late_tokens_right,
    },
};
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
use coral_runtime_table_checks::staged_facts::record_writer::LeafWriteSpec;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{value_list::steps_rise, written::block::env_grows};
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{step_graph_links, fed_bytes, schema_links};
use coral_runtime_execution::session::control::StepHandle;
use coral_graph_ir::plugin::op::OpList;
use coral_spec::model::eval::{CodecEnv, Env, Outcome};
use coral_spec::model::graph::ValueId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// **What the tokens of a record rest on**: the batched requests may be linked over the steps of
/// `h`, and `leaves` are the rule's.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn token_ids_from<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    leaves: RuleLeaves,
    c: InvocationBeforeLinks<'_, R>,
) -> bool {
    &&& c.known::<O>() && c.a == h.steps() && c.rule == h.rule() && h.inv() && h.steps().inv()
    &&& leaves.wf(R::links(h.rule().words())) && leaves.graph() == c.w.d.reference_graph
    &&& schema_links(h.steps().schema()) == step_graph_links(R::links(h.rule().words()))
        && h.steps().schema().input_form.codec is Int
}

/// **What a record's runs rest on**: `token_ids_from`, and `emit` has what the batched requests'
/// clients asked.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn runs_from<O: OpList, R: StepRule<O>, W>(
    h: EngineHandle<O, R>,
    emit: RequestsByRun<'_, R::ReqState, W>,
    leaves: RuleLeaves,
    c: InvocationBeforeLinks<'_, R>,
) -> bool {
    token_ids_from(h, leaves, c) && emit.right::<O, R>(h.rule()) && reqs_admitted(
        emit.admitted(),
        h.steps().requests(),
    )
}

/// The batched requests that are numbered `xs` after the steps of `a`, as the rule sees them.
pub(in crate::execution_state) open(in crate::execution_state) spec fn ruled_batched_requests(
    a: Lineage,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
) -> Seq<RuledBatchedRequest> {
    Seq::new(
        xs.len(),
        |i: int|
            {
                let (s, q) = (xs[i].steps, a.requests().reqs[xs[i].steps.req]);
                RuledBatchedRequest {
                    first: s.first as int,
                    count: s.count as int,
                    chain_steps_before: s.previous_step_count as int,
                    inner: ends[i].inner,
                    last: ends[i].last,
                    asked: (q.input, q.resolved_seed),
                }
            },
    )
}

/// **What the rule gives the record's steps**, by step and leaf. It depends on the batched
/// requests' numbers and on how they end, and on no token.
pub(in crate::execution_state) open(in crate::execution_state) spec fn ruled_env<
    O: OpList,
    R: StepRule<O>,
>(
    rule: R,
    a: Lineage,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    leaves: RuleLeaves,
    cx: CodecEnv,
) -> Env {
    rule_env::<O, R>(rule, leaves, ruled_batched_requests(a, xs, ends), cx)
}

/// The record's batched requests stand in the batch `b`, in the order of their batch indices.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn batched_requests_placed<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
) -> bool {
    &&& ends.len() == c.requests.len() && c.xs.len() == c.requests.len() && table_order(c.requests)
        && batch_as(c.a, c.requests, c.xs, ends, b)
    &&& forall|i: int|
        0 <= i < c.requests.len() ==> stages_match_link(
            c.a,
            (#[trigger] c.requests[i]).link,
            R::links(c.rule.words()),
            ends[i],
        )
}

/// The runs of the first `m` batch indices are right.
#[verifier::opaque]
spec fn input_runs_right_below(
    b: Batch,
    inputs: Seq<LeafWriteSpec>,
    late: Option<usize>,
    env: Env,
    runs: Seq<RequestInputWords<'_>>,
    m: int,
) -> bool {
    &&& runs.len() == m * inputs.len()
    &&& forall|r: int, x: int|
        0 <= r < m && 0 <= x < inputs.len() && !is_late(late, x) ==> #[trigger] run_right(
            b,
            inputs[x],
            env,
            input_run_at(runs, inputs.len() as int, x, r),
            r,
        )
}

/// One batch index more.
proof fn lemma_input_runs_right_next(
    b: Batch,
    inputs: Seq<LeafWriteSpec>,
    late: Option<usize>,
    env: Env,
    was: Seq<RequestInputWords<'_>>,
    now: Seq<RequestInputWords<'_>>,
    m: int,
)
    requires
        0 <= m && input_runs_right_below(b, inputs, late, env, was, m) && was.is_prefix_of(now)
            && now.len() == was.len() + inputs.len(),
        forall|x: int|
            0 <= x < inputs.len() && !is_late(late, x) ==> #[trigger] run_right(
                b,
                inputs[x],
                env,
                now[was.len() + x],
                m,
            ),
    ensures
        input_runs_right_below(b, inputs, late, env, now, m + 1),
{
    reveal(input_runs_right_below);
    let n = inputs.len() as int;
    lemma_mul_is_distributive_add_other_way(n, m, 1);
    assert forall|r: int, x: int|
        0 <= r < m + 1 && 0 <= x < n && !is_late(late, x) implies #[trigger] run_right(
        b,
        inputs[x],
        env,
        input_run_at(now, n, x, r),
        r,
    ) by {
        if r < m {
            lemma_mul_nonnegative(r, n);
            lemma_mul_inequality(r + 1, m, n);
            lemma_mul_is_distributive_add_other_way(n, r, 1);
            assert(now.subrange(0, was.len() as int)[r * n + x] == now[r * n + x]);
            assert(run_right(b, inputs[x], env, input_run_at(was, n, x, r), r));
        } else {
            assert(run_right(b, inputs[x], env, now[was.len() + x], m));
        }
    }
}

/// The first `n` batched requests of the record stand at the first `m` batch indices, each of which
/// runs no step or only such as are numbered below `next`; and no batched request after them stands
/// there.
#[verifier::opaque]
spec fn walk_split_valid<R>(
    c: InvocationBeforeLinks<'_, R>,
    b: Batch,
    n: int,
    m: int,
    next: int,
) -> bool {
    &&& 0 <= m <= b.requests@.len() && 0 <= n <= c.requests.len()
    &&& forall|r: int|
        0 <= r < m ==> (#[trigger] b.requests@[r]).count == 0 && b.requests@[r].emit_count() == 0
            || b.requests@[r].first + b.requests@[r].count <= next
    &&& forall|i: int|
        0 <= i < c.requests.len() ==> if i < n {
            (#[trigger] c.requests[i]).batch_index < m
        } else {
            c.requests[i].batch_index >= m
        }
}

/// The step from which on the batched requests from `n` on run.
spec fn next_of<R>(c: InvocationBeforeLinks<'_, R>, n: int) -> int {
    if n < c.xs.len() {
        c.xs[n].steps.first as int
    } else {
        c.xs.last().steps.first + c.xs.last().steps.count
    }
}

/// A batch index that no batched request of the record has runs nothing.
proof fn lemma_nobody<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    n: int,
    m: int,
    next: int,
)
    requires
        batched_requests_placed::<O, R>(c, ends, b) && walk_split_valid(c, b, n, m, next) && m
            < b.requests@.len() && (n < c.requests.len() ==> m < c.requests[n].batch_index),
    ensures
        b.requests@[m].count == 0 && b.requests@[m].emit_count() == 0,
        walk_split_valid(c, b, n, m + 1, next),
{
    reveal(batched_requests_placed);
    reveal(walk_split_valid);
    reveal(batch_as);
    assert forall|i: int| 0 <= i < c.requests.len() implies (#[trigger] c.requests[i]).batch_index
        != m by {
        if n < i {
            assert(c.requests[n].batch_index < c.requests[i].batch_index);
        }
    }
    b.requests@[m].lemma_gives();
}

/// The steps go on from one batched request to the next.
proof fn lemma_next_of<O: OpList, R: StepRule<O>>(c: InvocationBeforeLinks<'_, R>, n: int)
    requires
        c.known::<O>() && 0 <= n < c.requests.len(),
    ensures
        next_of(c, n) == c.xs[n].steps.first && next_of(c, n + 1) == c.xs[n].steps.first
            + c.xs[n].steps.count,
{
    reveal(parts_linkable_in_order);
    if n + 1 < c.xs.len() {
        assert(c.xs[n + 1].steps.first == c.xs[n].steps.first + c.xs[n].steps.count);
    }
}

/// What the batch has at the batch index of batched request `n`, and that those after it have
/// larger ones.
proof fn lemma_placed<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    n: int,
)
    requires
        batched_requests_placed::<O, R>(c, ends, b) && 0 <= n < c.requests.len(),
    ensures
        ({
            let e = b.requests@[c.requests[n].batch_index as int];
            c.requests[n].batch_index < b.requests@.len() && e.first == c.xs[n].steps.first
                && e.count == c.xs[n].steps.count && e.gives == ends[n].gives
        }),
        b.wf() && forall|i: int|
            n < i < c.requests.len() ==> c.requests[n].batch_index < (
            #[trigger] c.requests[i]).batch_index,
{
    reveal(batched_requests_placed);
    reveal(batch_as);
    assert(c.requests[n].batch_index < b.requests@.len());
}

/// Batched request `n` has the next batch index, and its steps end by `at.1`: one batched request
/// more is done.
proof fn lemma_done_next<R>(c: InvocationBeforeLinks<'_, R>, b: Batch, n: int, at: (int, int))
    requires
        0 <= n < c.requests.len() && c.requests[n].batch_index < b.requests@.len()
            && walk_split_valid(c, b, n, c.requests[n].batch_index as int, at.0) && at.0 <= at.1,
        b.requests@[c.requests[n].batch_index as int].first
            + b.requests@[c.requests[n].batch_index as int].count <= at.1,
        forall|i: int|
            n < i < c.requests.len() ==> c.requests[n].batch_index < (
            #[trigger] c.requests[i]).batch_index,
    ensures
        walk_split_valid(c, b, n + 1, c.requests[n].batch_index + 1, at.1),
{
    reveal(walk_split_valid);
}

/// Batch index `w.m` runs the steps of `request`, which is batched request `w.i` of the record.
proof fn lemma_is_batched_request<O: OpList, R: StepRule<O>>(
    w: Walk<'_, R>,
    request: BatchedRequestAddedSteps<'_>,
)
    requires
        batched_requests_placed::<O, R>(w.c, w.ends, w.b) && 0 <= w.i < w.c.requests.len()
            && w.c.requests[w.i].batch_index == w.m,
        request.first == w.c.xs[w.i].steps.first && request.count == w.c.xs[w.i].steps.count,
    ensures
        batch_index_runs(
            w.b,
            w.m,
            request,
            (w.ends[w.i].gives.first as int, w.ends[w.i].gives.count as int),
        ),
        w.ends[w.i].gives.first + w.ends[w.i].gives.count <= request.count,
{
    lemma_placed::<O, R>(w.c, w.ends, w.b, w.i);
    w.b.requests@[w.m].lemma_gives();
    w.b.lemma_batched_request_fits(w.m);
}

/// **Where a walk over the batch indices stands**: the record, how its batched requests end and
/// their batch; `i` of them are done, and `m` batch indices.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
ghost struct Walk<'t, R> {
    c: InvocationBeforeLinks<'t, R>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    i: int,
    m: int,
}

/// A batched request as a walk hands it on: the part, its numbers, and how it ends. `None`: the
/// batch entry is empty.
type Here<'s, 't, 'x> = Option<
    (&'s InvocationPart<'t>, &'x BatchedRequestNumbers, &'x BatchedRequestEnds),
>;

impl<R> Walk<'_, R> {
    /// The walk stands where it says.
    #[verifier::opaque]
    spec fn ok<O: OpList>(self) -> bool where R: StepRule<O> {
        &&& batched_requests_placed::<O, R>(self.c, self.ends, self.b) && self.c.known::<O>()
            && in_steps(self.rows())
        &&& self.ends.len() == self.c.requests.len() && self.c.xs.len() == self.c.requests.len()
            && 0 <= self.i <= self.c.requests.len() && 0 <= self.m <= self.b.requests@.len()
        &&& walk_split_valid(self.c, self.b, self.i, self.m, next_of(self.c, self.i))
    }

    /// The batched requests as the rule sees them.
    spec fn rows(self) -> Seq<RuledBatchedRequest> {
        ruled_batched_requests(self.c.a, self.c.xs, self.ends)
    }

    /// What the rule gives them.
    spec fn ruled<O: OpList>(self, leaves: RuleLeaves) -> Env where R: StepRule<O> {
        ruled_env::<O, R>(self.c.rule, self.c.a, self.c.xs, self.ends, leaves, self.c.w.sem.codecs)
    }

    /// `x` is the batched request at batch index `m`, if there is one.
    spec fn here(self, x: Here<'_, '_, '_>) -> bool {
        self.m < self.b.requests@.len() && match x {
            Some(v) => self.i < self.c.requests.len() && self.c.requests[self.i].batch_index
                == self.m && *v.0 == self.c.requests[self.i] && *v.1 == self.c.xs[self.i] && *v.2
                == self.ends[self.i],
            None => self.i < self.c.requests.len() ==> self.m < self.c.requests[self.i].batch_index,
        }
    }

    /// The walk after that batch index. `some`: it had a batched request.
    spec fn next(self, some: bool) -> Self {
        Walk {
            i: if some {
                self.i + 1
            } else {
                self.i
            },
            m: self.m + 1,
            ..self
        }
    }
}

/// The walk before the first batch index.
proof fn lemma_walk<O: OpList, R: StepRule<O>>(w: Walk<'_, R>)
    requires
        batched_requests_placed::<O, R>(w.c, w.ends, w.b) && w.c.known::<O>() && w.i == 0 && w.m
            == 0,
    ensures
        w.ok::<O>(),
{
    reveal(batched_requests_placed);
    lemma_in_steps::<O, R>(w.c, w.ends);
    reveal(walk_split_valid);
    reveal(Walk::ok);
}

/// The walk goes one batch index on.
proof fn lemma_walk_next<O: OpList, R: StepRule<O>>(w: Walk<'_, R>, x: Here<'_, '_, '_>)
    requires
        w.ok::<O>() && w.here(x),
    ensures
        w.next(x is Some).ok::<O>(),
{
    reveal(Walk::ok);
    if x is Some {
        lemma_next_of::<O, R>(w.c, w.i);
        lemma_placed::<O, R>(w.c, w.ends, w.b, w.i);
        lemma_done_next(w.c, w.b, w.i, (next_of(w.c, w.i), next_of(w.c, w.i + 1)));
    } else {
        lemma_nobody::<O, R>(w.c, w.ends, w.b, w.i, w.m, next_of(w.c, w.i));
    }
}

/// The batched request at the batch index where the walk stands.
fn here<'s, 't, 'x, O: OpList, R: StepRule<O>>(
    parts: &'s [InvocationPart<'t>],
    of: (&'x [BatchedRequestNumbers], &'x [BatchedRequestEnds]),
    i: usize,
    m: usize,
    Ghost(w): Ghost<Walk<'_, R>>,
) -> (x: Here<'s, 't, 'x>)
    requires
        w.ok::<O>() && w.c.requests == parts@ && w.c.xs == of.0@ && w.ends == of.1@ && w.i == i
            && w.m == m && m < w.b.requests@.len(),
    ensures
        w.here(x) && x is Some == (i < parts@.len() && parts@[i as int].batch_index == m) && (
        x is Some ==> i < usize::MAX),
{
    proof {
        reveal(Walk::ok);
        reveal(walk_split_valid);
    }
    if i < parts.len() && parts[i].batch_index as usize == m {
        Some((&parts[i], &of.0[i], &of.1[i]))
    } else {
        None
    }
}

/// The steps of the record's batched requests follow one another, as the rule sees them.
pub(super) proof fn lemma_in_steps<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    ends: Seq<BatchedRequestEnds>,
)
    requires
        c.known::<O>() && ends.len() == c.requests.len(),
    ensures
        in_steps(ruled_batched_requests(c.a, c.xs, ends)),
        c.xs.len() == c.requests.len(),
{
    reveal(parts_linkable_in_order);
    reveal(in_steps);
    let requests = ruled_batched_requests(c.a, c.xs, ends);
    assert forall|i: int, j: int| 0 <= i < j < requests.len() implies (#[trigger] requests[i]).first
        + requests[i].count <= (#[trigger] requests[j]).first by {
        lemma_turn(c.xs, c.a.step_graph().steps.len() as int, i, j);
    }
}

/// Batched requests that are numbered in turn have no step in common.
proof fn lemma_turn(xs: Seq<BatchedRequestNumbers>, n0: int, i: int, j: int)
    requires
        in_turn(xs, n0) && 0 <= i < j < xs.len(),
    ensures
        xs[i].steps.first + xs[i].steps.count <= xs[j].steps.first,
    decreases j,
{
    if i + 1 < j {
        lemma_turn(xs, n0, i, j - 1);
    }
}

/// Adds the runs of an empty batch entry, one for each input.
fn push_empty<'s>(
    out: &mut Vec<RequestInputWords<'s>>,
    inputs: &[LeafWriteSpec],
    Ghost(at): Ghost<(Batch, int)>,
)
    requires
        at.0.requests@[at.1].count == 0 && at.0.requests@[at.1].emit_count() == 0,
    ensures
        old(out)@.is_prefix_of(final(out)@),
        final(out)@.len() == old(out)@.len() + inputs@.len(),
        forall|x: int, env: Env|
            0 <= x < inputs@.len() ==> #[trigger] run_right(
                at.0,
                inputs@[x],
                env,
                final(out)@[old(out)@.len() + x],
                at.1,
            ),
{
    let ghost had = out@;
    let mut x: usize = 0;
    assert(had.is_prefix_of(out@)) by {
        assert(had =~= out@.subrange(0, had.len() as int));
    }
    while x < inputs.len()
        invariant
            x <= inputs@.len() && out@.len() == had.len() + x && had == old(out)@
                && had.is_prefix_of(out@),
            at.0.requests@[at.1].count == 0 && at.0.requests@[at.1].emit_count() == 0,
            forall|y: int, env: Env|
                0 <= y < x ==> #[trigger] run_right(
                    at.0,
                    inputs@[y],
                    env,
                    out@[had.len() + y],
                    at.1,
                ),
        decreases inputs@.len() - x,
    {
        let run = empty_run(&inputs[x]);
        let ghost mid = out@;
        out.push(run);
        proof {
            assert(had =~= out@.subrange(0, had.len() as int)) by {
                assert(mid.subrange(0, had.len() as int) =~= had);
            }
            assert forall|y: int, env: Env| 0 <= y < x + 1 implies #[trigger] run_right(
                at.0,
                inputs@[y],
                env,
                out@[had.len() + y],
                at.1,
            ) by {
                if y < x {
                    assert(out@[had.len() + y] == mid[had.len() + y]);
                }
            }
        }
        x += 1;
    }
}

/// **Adds what the rule gives one batch index**, one run for each input. The run of input `to.1`,
/// which takes the tokens, may hold anything. No token is looked at.
fn rule_row<'s, O: OpList, R: StepRule<O>, W>(
    out: &mut Vec<RequestInputWords<'s>>,
    of: (&'s EngineHandle<O, R>, &RequestsByRun<'s, R::ReqState, W>, &RuleLeaves),
    x: Here<'_, '_, '_>,
    to: (&[LeafWriteSpec], Option<usize>),
    Ghost(w): Ghost<Walk<'_, R>>,
) -> (r: Result<(), CallRefusal>)
    requires
        runs_from(*of.0, *of.1, *of.2, w.c) && w.ok::<O>() && w.here(x) && input_runs_right_below(
            w.b,
            to.0@,
            to.1,
            w.ruled::<O>(*of.2),
            old(out)@,
            w.m,
        ),
    ensures
        r is Ok ==> input_runs_right_below(
            w.b,
            to.0@,
            to.1,
            w.ruled::<O>(*of.2),
            final(out)@,
            w.m + 1,
        ) && old(out)@.is_prefix_of(final(out)@),
        r matches Err(why) ==> !(why is Faulted),
{
    let ((h, emit, leaves), (inputs, hole)) = (of, to);
    let ghost (was, env, c) = (out@, w.ruled::<O>(*leaves), w.c);
    proof {
        reveal(token_ids_from);
        reveal(runs_from);
        reveal(Walk::ok);
    }
    if let Some((_, n, e)) = x {
        let Some(asked) = emit.asked::<O, R>(h.rule_ref(), &n.steps.req) else {
            return Err(CallRefusal::NotLive)
        };
        // The rule reads none of the batched request's tokens, so it is told of none.
        let none = StepInputs {
            form: h.step_input_form(),
            bytes: h.schema().filler_bytes(),
            from: 0,
            count: 0,
        };
        let request = BatchedRequestAddedSteps {
            first: n.steps.first,
            count: n.steps.count as usize,
            chain_steps_before: n.steps.previous_step_count as u64,
            inner: e.inner,
            last: e.last,
            step_inputs: none,
        };
        let ghost at = |k: int| depth_of(request.chain_steps_before + k);
        let ghost want = RunLeafValues { cx: c.w.sem.codecs, env };
        proof {
            assert(request.fits()) by {
                reveal(parts_linkable_in_order);
                assert(link_ready(c.a, c.requests[w.i].link));
            }
            lemma_emitter_asked::<O, R>(c, w.i, emit.admitted());
            lemma_ruled_batched_request::<O, R>(
                c.rule,
                *leaves,
                w.rows(),
                c.w.sem.codecs,
                w.i,
                request,
                (asked.0.den(), asked.1),
            );
            lemma_is_batched_request::<O, R>(w, request);
        }
        let gives = (e.gives.first, e.gives.count);
        if !push_runs::<O, R>(
            out,
            h.rule_ref(),
            leaves,
            asked,
            (&request, gives),
            (inputs, hole),
            Ghost((want, at)),
        ) {
            return Err(CallRefusal::BadBinding);
        }
        proof {
            let g = (gives.0 as int, gives.1 as int);
            assert(runs_added(inputs@, hole, env, out@, was.len() as int, request, g));
            reveal(runs_added);
            assert(batch_index_runs(w.b, w.m, request, g));
            assert forall|x: int|
                0 <= x < inputs@.len() && !is_late(hole, x) implies #[trigger] run_right(
                w.b,
                inputs@[x],
                env,
                out@[was.len() + x],
                w.m,
            ) by {
                assert(runs_batched_request(inputs@[x], env, out@[was.len() + x], request, g));
                reveal(runs_batched_request);
            }
        }
    } else {
        proof {
            lemma_nobody::<O, R>(c, w.ends, w.b, w.i, w.m, next_of(c, w.i));
        }
        push_empty(out, inputs, Ghost((w.b, w.m)));
    }
    proof {
        lemma_input_runs_right_next(w.b, inputs@, hole, env, was, out@, w.m);
    }
    Ok(())
}

/// **What the rule gives each batch index**, one run for each input. The runs of input `to.1`,
/// which takes the tokens, may hold anything. No token is looked at.
pub(in crate::execution_state) fn rule_runs<'s, O: OpList, R: StepRule<O>, W>(
    of: (&'s EngineHandle<O, R>, &RequestsByRun<'s, R::ReqState, W>, &RuleLeaves),
    parts: &[InvocationPart<'_>],
    x: (&[BatchedRequestNumbers], &[BatchedRequestEnds]),
    to: (&[LeafWriteSpec], Option<usize>),
    batch: &Batch,
    Ghost(c): Ghost<InvocationBeforeLinks<'_, R>>,
) -> (r: Result<Vec<RequestInputWords<'s>>, CallRefusal>)
    requires
        runs_from(*of.0, *of.1, *of.2, c) && c.requests == parts@ && c.xs == x.0@
            && batched_requests_placed::<O, R>(c, x.1@, *batch),
    ensures
        r matches Ok(runs) ==> input_runs_right(
            *batch,
            to.0@,
            to.1,
            ruled_env::<O, R>(c.rule, c.a, c.xs, x.1@, *of.2, c.w.sem.codecs),
            runs@,
        ),
        r matches Err(why) ==> !(why is Faulted),
{
    let mut out: Vec<RequestInputWords<'s>> = Vec::with_capacity(
        batch.requests.len().checked_mul(to.0.len()).unwrap_or(0),
    );
    let ghost mut w = Walk { c, ends: x.1@, b: *batch, i: 0, m: 0 };
    let (mut i, mut m): (usize, usize) = (0, 0);
    proof {
        reveal(token_ids_from);
        reveal(runs_from);
        lemma_walk::<O, R>(w);
        reveal(input_runs_right_below);
    }
    while m < batch.requests.len()
        invariant
            m <= batch.requests@.len() && w == (Walk {
                c,
                ends: x.1@,
                b: *batch,
                i: i as int,
                m: m as int,
            }) && w.ok::<O>(),
            runs_from(*of.0, *of.1, *of.2, c) && c.requests == parts@ && c.xs == x.0@,
            input_runs_right_below(*batch, to.0@, to.1, w.ruled::<O>(*of.2), out@, m as int),
        decreases batch.requests@.len() - m,
    {
        let here = here::<O, R>(parts, x, i, m, Ghost(w));
        rule_row(&mut out, of, here, to, Ghost(w))?;
        proof {
            lemma_walk_next::<O, R>(w, here);
            w = w.next(here is Some);
        }
        if here.is_some() {
            i += 1;
        }
        m += 1;
    }
    proof {
        reveal(input_runs_right_below);
        reveal(input_runs_right);
    }
    Ok(out)
}

/// The tokens of the first `m` batch indices are right, one run for each.
#[verifier::opaque]
spec fn token_runs_right_below(
    b: Batch,
    s: LeafWriteSpec,
    env: Env,
    token_ids: Seq<RequestInputWords<'_>>,
    m: int,
) -> bool {
    token_ids.len() == m && forall|r: int|
        0 <= r < m ==> #[trigger] run_right(b, s, env, token_ids[r], r)
}

/// They stay so when the map changes from step `next` on.
proof fn lemma_token_ids_stay<R>(
    c: InvocationBeforeLinks<'_, R>,
    b: Batch,
    s: LeafWriteSpec,
    was: Env,
    env: Env,
    token_ids: Seq<RequestInputWords<'_>>,
    at: (int, int, int),
)
    requires
        b.wf() && token_runs_right_below(b, s, was, token_ids, at.1) && walk_split_valid(
            c,
            b,
            at.0,
            at.1,
            at.2,
        ),
        forall|id: ValueId|
            id.step.0 < at.2 && #[trigger] was.contains_key(id) ==> env.contains_key(id) && env[id]
                == was[id],
    ensures
        token_runs_right_below(b, s, env, token_ids, at.1),
{
    reveal(token_runs_right_below);
    reveal(walk_split_valid);
    assert forall|r: int| 0 <= r < at.1 implies #[trigger] run_right(
        b,
        s,
        env,
        token_ids[r],
        r,
    ) by {
        assert(run_right(b, s, was, token_ids[r], r));
        reveal(run_right);
        b.lemma_batched_request_fits(r);
        assert forall|i: int|
            0 <= i < steps_of(b, s.picked_only, r).1 implies #[trigger] number_right(
            b,
            s,
            env,
            token_ids[r],
            r,
            i,
        ) by {
            assert(number_right(b, s, was, token_ids[r], r, i));
            reveal(number_right);
            assert(b.requests@[r].count != 0);
        }
    }
}

/// The fed token of batched request `i`, one of the first `n + 1`, stands in the wanted map.
proof fn lemma_fed_one<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    was: Env,
    want: RunLeafValues,
    n: int,
    request: BatchedRequestAddedSteps<'_>,
    open: RuleLeaves,
    i: int,
)
    requires
        c.known::<O>() && 0 <= n < c.requests.len() && want.cx == c.w.sem.codecs && open.wf(
            R::links(c.rule.words()),
        ),
        fed_tokens_in_env_below(c.fed_at(R::links(c.rule.words())), c.requests, c.xs, was, n)
            && taken_as(c.a, c.requests[n].link, request.step_inputs@) && request.first
            == c.xs[n].steps.first,
        forall|k: int|
            0 <= k < request.step_inputs@.len() ==> run_has_value(
                want,
                request.at(k, open.input()),
                #[trigger] request.step_inputs@[k],
            ),
        forall|id: ValueId|
            id.step.0 < request.first && #[trigger] was.contains_key(id) ==> want.env.contains_key(
                id,
            ) && want.env[id] == was[id],
        0 <= i <= n && c.requests[i].link.take is Fed,
    ensures
        ({
            let at = c.fed_at(R::links(c.rule.words()));
            want.env.contains_pair(
                fed_leaf(c.xs[i], at.2),
                Outcome::Ok(
                    row_at(at.1, fed_bytes(at.3, c.requests[i].link.take->token_id), 0).meaning(
                        at.0,
                    )->0,
                ),
            )
        }),
{
    let at = c.fed_at(R::links(c.rule.words()));
    let token_id = c.requests[i].link.take->token_id;
    let id = fed_leaf(c.xs[i], at.2);
    reveal(parts_linkable_in_order);
    if i < n {
        assert(was.contains_pair(
            id,
            Outcome::Ok(row_at(at.1, fed_bytes(at.3, token_id), 0).meaning(at.0)->0),
        )) by {
            reveal(fed_tokens_in_env_below);
        }
        lemma_turn(c.xs, c.a.step_graph().steps.len() as int, i, n);
        assert(was.contains_key(id));
    } else {
        reveal(taken_as);
        coral_runtime_execution::session::control::rows::lemma_next_first(
            c.a,
            c.requests[n].link,
            c.xs[n].steps.first as int,
            c.xs[n].steps,
        );
        assert(request.step_inputs@[0] == row_at(at.1, fed_bytes(at.3, token_id), 0));
        assert(request.at(0, open.input()) == id) by {
            reveal(RuleLeaves::wf);
        }
    }
}

/// `fed_tokens_in_env_below` for one batched request more.
proof fn lemma_fed_next_in<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    was: Env,
    want: RunLeafValues,
    n: int,
    request: BatchedRequestAddedSteps<'_>,
    open: RuleLeaves,
)
    requires
        c.known::<O>() && 0 <= n < c.requests.len() && want.cx == c.w.sem.codecs && open.wf(
            R::links(c.rule.words()),
        ),
        fed_tokens_in_env_below(c.fed_at(R::links(c.rule.words())), c.requests, c.xs, was, n)
            && taken_as(c.a, c.requests[n].link, request.step_inputs@) && request.first
            == c.xs[n].steps.first,
        forall|k: int|
            0 <= k < request.step_inputs@.len() ==> run_has_value(
                want,
                request.at(k, open.input()),
                #[trigger] request.step_inputs@[k],
            ),
        forall|id: ValueId|
            id.step.0 < request.first && #[trigger] was.contains_key(id) ==> want.env.contains_key(
                id,
            ) && want.env[id] == was[id],
    ensures
        fed_tokens_in_env_below(
            c.fed_at(R::links(c.rule.words())),
            c.requests,
            c.xs,
            want.env,
            n + 1,
        ),
{
    reveal(fed_tokens_in_env_below);
    let at = c.fed_at(R::links(c.rule.words()));
    assert forall|i: int| 0 <= i < n + 1 implies ((
    #[trigger] c.requests[i]).link.take matches LinkInputs::Fed { token_id, .. }
        ==> want.env.contains_pair(
        fed_leaf(c.xs[i], at.2),
        Outcome::Ok(row_at(at.1, fed_bytes(at.3, token_id), 0).meaning(at.0)->0),
    )) by {
        if c.requests[i].link.take is Fed {
            lemma_fed_one::<O, R>(c, was, want, n, request, open, i);
        }
    }
}

/// **The tokens `token_ids` of the first `w.m` batch indices are right for `env`**, one run for
/// each, and `env` has what the rule gives the batched requests so far, and the fed tokens. For
/// every session that the links may leave, `env` is what the run will hold.
#[verifier::opaque]
spec fn token_ids_walk<O: OpList, R: StepRule<O>>(
    w: Walk<'_, R>,
    leaves: RuleLeaves,
    s: LeafWriteSpec,
    env: Env,
    token_ids: Seq<RequestInputWords<'_>>,
) -> bool {
    &&& token_runs_right_below(w.b, s, env, token_ids, w.m) && holds_rule::<O, R>(
        w.c.rule,
        leaves,
        w.rows(),
        w.c.w.sem.codecs,
        env,
        w.i,
    )
    &&& fed_tokens_in_env_below(
        w.c.fed_at(R::links(w.c.rule.words())),
        w.c.requests,
        w.c.xs,
        env,
        w.i,
    )
    &&& forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
        w.c.leaves(b, o) ==> env == w.c.env_of::<O>(b)
}

/// The walk of the tokens before the first batch index.
proof fn lemma_token_ids_begin<O: OpList, R: StepRule<O>>(
    w: Walk<'_, R>,
    leaves: RuleLeaves,
    s: LeafWriteSpec,
) -> (env: Env)
    requires
        w.c.known::<O>() && w.i == 0 && w.m == 0,
    ensures
        token_ids_walk::<O, R>(w, leaves, s, env, Seq::empty()),
{
    let env = lemma_first_env::<O, R>(w.c);
    lemma_holds_none::<O, R>(w.c.rule, leaves, w.rows(), w.c.w.sem.codecs, env);
    reveal(token_runs_right_below);
    reveal(fed_tokens_in_env_below);
    reveal(token_ids_walk);
    env
}

/// The walk of the tokens after the last batch index: what the rule gives stands in the map as
/// before (`ruled_env`), and all batched requests have their tokens.
proof fn lemma_token_ids_end<O: OpList, R: StepRule<O>>(
    w: Walk<'_, R>,
    leaves: RuleLeaves,
    s: LeafWriteSpec,
    env: Env,
    token_ids: Seq<RequestInputWords<'_>>,
)
    requires
        token_ids_walk::<O, R>(w, leaves, s, env, token_ids) && w.ok::<O>() && w.m
            == w.b.requests@.len(),
    ensures
        late_tokens_right(w.b, s, env, token_ids) && env_grows(w.ruled::<O>(leaves), env),
        forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            w.c.leaves(b, o) ==> env == w.c.env_of::<O>(b),
        fed_tokens_in_env_below(
            w.c.fed_at(R::links(w.c.rule.words())),
            w.c.requests,
            w.c.xs,
            env,
            w.c.requests.len() as int,
        ),
{
    reveal(token_ids_walk);
    reveal(Walk::ok);
    assert(w.i == w.c.requests.len()) by {
        reveal(walk_split_valid);
        reveal(batched_requests_placed);
        reveal(batch_as);
    }
    lemma_rule_stays::<O, R>(w.c.rule, leaves, w.rows(), w.c.w.sem.codecs, env);
    reveal(token_runs_right_below);
    reveal(late_tokens_right);
}

/// **The tokens that a batched request takes in**, and what the leaves hold with them. `t`: the
/// same so far, with the tokens of the batched requests before. The request is not looked up: the
/// lineage says what it asked, for the proof alone.
#[allow(clippy::type_complexity, reason = "the run, and for the proof what the leaves hold with it")]
fn token_ids_of_batched_request<'s, O: OpList, R: StepRule<O>>(
    of: (&'s EngineHandle<O, R>, &RuleLeaves),
    x: Here<'s, '_, '_>,
    s: &LeafWriteSpec,
    Ghost(w): Ghost<Walk<'_, R>>,
    Ghost(t): Ghost<(Env, Seq<RequestInputWords<'s>>)>,
) -> (r: Result<(RequestInputWords<'s>, Ghost<Env>), CallRefusal>)
    requires
        token_ids_from(*of.0, *of.1, w.c) && w.ok::<O>() && w.here(x) && token_ids_walk::<O, R>(
            w,
            *of.1,
            *s,
            t.0,
            t.1,
        ),
        s.node.base.0 == of.1.input().0 && s.node.sub == 0 && !s.picked_only,
    ensures
        r matches Ok(v) ==> token_ids_walk::<O, R>(
            w.next(x is Some),
            *of.1,
            *s,
            v.1@,
            t.1.push(v.0),
        ),
        r matches Err(why) ==> !(why is Faulted),
{
    let (h, leaves) = of;
    let ghost (c, env, token_ids) = (w.c, t.0, t.1);
    proof {
        reveal(token_ids_from);
        reveal(Walk::ok);
        assert(w.b.wf()) by {
            reveal(batched_requests_placed);
            reveal(batch_as);
        }
    }
    let Some((p, n, e)) = x else {
        let run = empty_run(s);
        proof {
            lemma_nobody::<O, R>(c, w.ends, w.b, w.i, w.m, next_of(c, w.i));
            assert(run_right(w.b, *s, env, run, w.m));
            reveal(token_ids_walk);
            lemma_token_ids_push(w.b, *s, env, token_ids, run, w.m);
        }
        return Ok((run, Ghost(env)));
    };
    proof {
        assert(link_ready(h.steps(), p.link)) by {
            reveal(parts_linkable_in_order);
        }
    }
    let step_inputs = step_inputs_of_link(h, p)?;
    let request = BatchedRequestAddedSteps {
        first: n.steps.first,
        count: n.steps.count as usize,
        chain_steps_before: n.steps.previous_step_count as u64,
        inner: e.inner,
        last: e.last,
        step_inputs,
    };
    let ghost mut want: RunLeafValues = arbitrary();
    proof {
        assert(stages_match_link(c.a, p.link, R::links(c.rule.words()), *e)) by {
            reveal(batched_requests_placed);
        }
        lemma_batched_request_matches::<O, R>(c, w.i, *e, request);
        want = lemma_token_id_want::<O, R>(w, *leaves, *s, (env, token_ids), request);
        lemma_is_batched_request::<O, R>(w, request);
    }
    let ghost gives = (e.gives.first as int, e.gives.count as int);
    let Some(run) = token_id_run(&request, s, leaves, Ghost(gives), Ghost(want)) else {
        return Err(CallRefusal::BadBinding)
    };
    proof {
        assert(run_right(w.b, *s, want.env, run, w.m)) by {
            reveal(runs_batched_request);
            assert(batch_index_runs(w.b, w.m, request, gives));
        }
        lemma_token_ids_push(w.b, *s, want.env, token_ids, run, w.m);
        reveal(token_ids_walk);
    }
    Ok((run, Ghost(want.env)))
}

/// The tokens of one batch index more.
proof fn lemma_token_ids_push(
    b: Batch,
    s: LeafWriteSpec,
    env: Env,
    token_ids: Seq<RequestInputWords<'_>>,
    run: RequestInputWords<'_>,
    m: int,
)
    requires
        token_runs_right_below(b, s, env, token_ids, m) && run_right(b, s, env, run, m) && m >= 0,
    ensures
        token_runs_right_below(b, s, env, token_ids.push(run), m + 1),
{
    reveal(token_runs_right_below);
    let now = token_ids.push(run);
    assert forall|r: int| 0 <= r < m + 1 implies #[trigger] run_right(b, s, env, now[r], r) by {
        if r < m {
            assert(now[r] == token_ids[r]);
        }
    }
}

/// **What every leaf holds with the first `n` batched requests**, for the numbers `c` and the ends
/// `ends`: what the rule gives them, and the fed tokens. For every session that the links may
/// leave, `env` is what the run will hold.
#[verifier::opaque]
spec fn values_walk<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    ends: Seq<BatchedRequestEnds>,
    leaves: RuleLeaves,
    env: Env,
    n: int,
) -> bool {
    &&& holds_rule::<O, R>(
        c.rule,
        leaves,
        ruled_batched_requests(c.a, c.xs, ends),
        c.w.sem.codecs,
        env,
        n,
    )
    &&& fed_tokens_in_env_below(c.fed_at(R::links(c.rule.words())), c.requests, c.xs, env, n)
    &&& forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
        c.leaves(b, o) ==> env == c.env_of::<O>(b)
}

/// **What the leaves hold with batched request `i` too**, whose steps are `row`: what they held of
/// the ones before stands.
proof fn lemma_values_next<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    ends: Seq<BatchedRequestEnds>,
    leaves: RuleLeaves,
    env: Env,
    i: int,
    row: BatchedRequestAddedSteps<'_>,
) -> (want: RunLeafValues)
    requires
        c.known::<O>() && in_steps(ruled_batched_requests(c.a, c.xs, ends)) && 0 <= i
            < c.requests.len() && c.xs.len() == c.requests.len(),
        values_walk::<O, R>(c, ends, leaves, env, i),
        leaves.wf(R::links(c.rule.words())) && leaves.graph() == c.w.d.reference_graph,
        c.batched_request_matches::<O>(i, row, c.asked(i)) && ruled_batched_requests(
            c.a,
            c.xs,
            ends,
        )[i].is(row, c.asked(i)) && taken_as(c.a, c.requests[i].link, row.step_inputs@),
        row.first == c.xs[i].steps.first,
    ensures
        forall|k: int|
            0 <= k < row.step_inputs@.len() ==> run_has_value(
                want,
                row.at(k, leaves.input()),
                #[trigger] row.step_inputs@[k],
            ),
        values_walk::<O, R>(c, ends, leaves, want.env, i + 1),
        forall|id: ValueId|
            id.step.0 < row.first && #[trigger] env.contains_key(id) ==> want.env.contains_key(id)
                && want.env[id] == env[id],
{
    let (request, none) = (c.asked(i), Seq::<LeafValue>::empty());
    reveal(values_walk);
    assert(values_given(none, env)) by {
        reveal(values_given);
    }
    assert(rises_to(none, row.first as int)) by {
        reveal(rises_to);
        reveal(steps_rise);
    }
    let (want, at) = lemma_want::<O, R>(c, env, none, i, row, request, leaves);
    lemma_due_ruled::<O, R>(c.rule, leaves, request, row, want, at);
    lemma_holds_next::<O, R>(
        c.rule,
        leaves,
        ruled_batched_requests(c.a, c.xs, ends),
        env,
        want,
        i,
        (row, request, at),
    );
    lemma_fed_next_in::<O, R>(c, env, want, i, row, leaves);
    want
}

/// **What the leaves hold with the tokens of `row`**, which is batched request `w.i`: what they
/// held of the ones before stands, and so do their tokens.
proof fn lemma_token_id_want<O: OpList, R: StepRule<O>>(
    w: Walk<'_, R>,
    leaves: RuleLeaves,
    s: LeafWriteSpec,
    t: (Env, Seq<RequestInputWords<'_>>),
    row: BatchedRequestAddedSteps<'_>,
) -> (want: RunLeafValues)
    requires
        w.ok::<O>() && w.i < w.c.requests.len() && token_ids_walk::<O, R>(w, leaves, s, t.0, t.1)
            && w.b.wf(),
        leaves.wf(R::links(w.c.rule.words())) && leaves.graph() == w.c.w.d.reference_graph,
        w.c.batched_request_matches::<O>(w.i, row, w.c.asked(w.i)) && w.rows()[w.i].is(
            row,
            w.c.asked(w.i),
        ) && taken_as(w.c.a, w.c.requests[w.i].link, row.step_inputs@),
        row.first == w.c.xs[w.i].steps.first,
    ensures
        forall|k: int|
            0 <= k < row.step_inputs@.len() ==> run_has_value(
                want,
                row.at(k, leaves.input()),
                #[trigger] row.step_inputs@[k],
            ),
        token_runs_right_below(w.b, s, want.env, t.1, w.m) && holds_rule::<O, R>(
            w.c.rule,
            leaves,
            w.rows(),
            w.c.w.sem.codecs,
            want.env,
            w.i + 1,
        ),
        fed_tokens_in_env_below(
            w.c.fed_at(R::links(w.c.rule.words())),
            w.c.requests,
            w.c.xs,
            want.env,
            w.i + 1,
        ),
        forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            w.c.leaves(b, o) ==> want.env == w.c.env_of::<O>(b),
{
    let (c, i, env) = (w.c, w.i, t.0);
    reveal(token_ids_walk);
    reveal(Walk::ok);
    reveal(values_walk);
    let want = lemma_values_next::<O, R>(c, w.ends, leaves, env, i, row);
    lemma_next_of::<O, R>(c, i);
    lemma_token_ids_stay(c, w.b, s, env, want.env, t.1, (i, w.m, next_of(c, i)));
    want
}

/// Input `s` takes the tokens that the batched requests take in, one for each step.
fn takes_token_ids(s: &LeafWriteSpec, leaves: &RuleLeaves) -> (r: bool)
    ensures
        r ==> s.node.base.0 == leaves.input().0 && s.node.sub == 0 && !s.picked_only,
{
    s.node.base.0 == leaves.input_node().0 && s.node.sub == 0 && !s.picked_only
}

/// **The tokens that each batched request takes in**, one run for each, for the plan's input `s`,
/// and what every leaf of the record's steps holds with them. What the rule gives stands in it as
/// before (`ruled_env`), and for every session that the links may leave it is what the run will
/// hold.
#[allow(clippy::type_complexity, reason = "the words, and for the proof what the leaves hold with them")]
pub(in crate::execution_state) fn token_ids_of_batched_requests<'s, O: OpList, R: StepRule<O>>(
    of: (&'s EngineHandle<O, R>, &RuleLeaves),
    parts: &'s [InvocationPart<'_>],
    x: (&[BatchedRequestNumbers], &[BatchedRequestEnds]),
    s: &LeafWriteSpec,
    batch: &Batch,
    Ghost(c): Ghost<InvocationBeforeLinks<'_, R>>,
) -> (r: Result<(Vec<RequestInputWords<'s>>, Ghost<Env>), CallRefusal>)
    requires
        token_ids_from(*of.0, *of.1, c) && c.requests == parts@ && c.xs == x.0@
            && batched_requests_placed::<O, R>(c, x.1@, *batch),
    ensures
        r matches Ok(v) ==> {
            &&& late_tokens_right(*batch, *s, v.1@, v.0@) && env_grows(
                ruled_env::<O, R>(c.rule, c.a, c.xs, x.1@, *of.1, c.w.sem.codecs),
                v.1@,
            )
            &&& forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
                c.leaves(b, o) ==> v.1@ == c.env_of::<O>(b)
            &&& fed_tokens_in_env_below(
                c.fed_at(R::links(c.rule.words())),
                c.requests,
                c.xs,
                v.1@,
                c.requests.len() as int,
            )
        },
        r matches Err(why) ==> !(why is Faulted),
{
    if !takes_token_ids(s, of.1) {
        return Err(CallRefusal::BadBinding);
    }
    let mut out: Vec<RequestInputWords<'s>> = Vec::with_capacity(batch.requests.len());
    let ghost mut w = Walk { c, ends: x.1@, b: *batch, i: 0, m: 0 };
    let ghost mut env: Env = arbitrary();
    let (mut i, mut m): (usize, usize) = (0, 0);
    proof {
        reveal(token_ids_from);
        lemma_walk::<O, R>(w);
        env = lemma_token_ids_begin::<O, R>(w, *of.1, *s);
        assert(out@ =~= Seq::empty());
    }
    while m < batch.requests.len()
        invariant
            m <= batch.requests@.len() && w == (Walk {
                c,
                ends: x.1@,
                b: *batch,
                i: i as int,
                m: m as int,
            }) && w.ok::<O>(),
            token_ids_from(*of.0, *of.1, c) && c.requests == parts@ && c.xs == x.0@
                && token_ids_walk::<O, R>(w, *of.1, *s, env, out@),
            s.node.base.0 == of.1.input().0 && s.node.sub == 0 && !s.picked_only,
        decreases batch.requests@.len() - m,
    {
        let here = here::<O, R>(parts, x, i, m, Ghost(w));
        let (run, now) = token_ids_of_batched_request(of, here, s, Ghost(w), Ghost((env, out@)))?;
        out.push(run);
        proof {
            lemma_walk_next::<O, R>(w, here);
            w = w.next(here is Some);
            env = now@;
        }
        if here.is_some() {
            i += 1;
        }
        m += 1;
    }
    proof {
        lemma_token_ids_end::<O, R>(w, *of.1, *s, env, out@);
    }
    Ok((out, Ghost(env)))
}

/// **All numbers of a record that has a batch**, made in one go.
pub(in crate::execution_state) struct TokenNumbers<'s> {
    /// The run of each batch index and each input of the plan.
    pub(in crate::execution_state) runs: Vec<RequestInputWords<'s>>,
    /// The tokens, one run for each batch index, on a plan that takes them late. On another plan
    /// they stand among the other runs.
    pub(in crate::execution_state) late: Vec<RequestInputWords<'s>>,
    /// What the leaves hold.
    pub(in crate::execution_state) env: Ghost<Env>,
}

/// `token_ids` stand as the runs of input `y`, for the first batch indices.
spec fn token_runs_placed(
    runs: Seq<RequestInputWords<'_>>,
    inputs: int,
    y: int,
    token_ids: Seq<RequestInputWords<'_>>,
) -> bool {
    forall|r: int|
        0 <= r < token_ids.len() ==> input_run_at(runs, inputs, y, r) == #[trigger] token_ids[r]
}

/// The tokens of one batch index more, `run`, in the place that the rule left open: `now` is `mid`
/// with it, and `mid` is `was` with the other runs of that batch index.
proof fn lemma_put(
    b: Batch,
    inputs: Seq<LeafWriteSpec>,
    y: int,
    env: Env,
    runs: (Seq<RequestInputWords<'_>>, Seq<RequestInputWords<'_>>, Seq<RequestInputWords<'_>>),
    token_ids: Seq<RequestInputWords<'_>>,
    run: RequestInputWords<'_>,
)
    requires
        0 <= y < inputs.len() && input_runs_right_below(
            b,
            inputs,
            Some(y as usize),
            env,
            runs.1,
            token_ids.len() as int + 1,
        ) && runs.0.is_prefix_of(runs.1) && runs.0.len() == token_ids.len() * inputs.len(),
        token_runs_placed(runs.0, inputs.len() as int, y, token_ids) && runs.2 == runs.1.update(
            token_ids.len() * inputs.len() + y,
            run,
        ),
        y <= usize::MAX,
    ensures
        input_runs_right_below(b, inputs, Some(y as usize), env, runs.2, token_ids.len() as int + 1)
            && token_runs_placed(runs.2, inputs.len() as int, y, token_ids.push(run)),
{
    let ((was, mid, now), n, m) = (runs, inputs.len() as int, token_ids.len() as int);
    reveal(input_runs_right_below);
    lemma_run_there(inputs, mid, m + 1, y, m);
    assert forall|r: int, x: int|
        0 <= r < m + 1 && 0 <= x < n && !is_late(Some(y as usize), x) implies #[trigger] run_right(
        b,
        inputs[x],
        env,
        input_run_at(now, n, x, r),
        r,
    ) by {
        lemma_run_there(inputs, mid, m + 1, x, r);
        assert(run_right(b, inputs[x], env, input_run_at(mid, n, x, r), r));
    }
    let more = token_ids.push(run);
    assert forall|r: int| 0 <= r < more.len() implies input_run_at(now, n, y, r)
        == #[trigger] more[r] by {
        lemma_run_there(inputs, mid, m + 1, y, r);
        if r < m {
            lemma_run_there(inputs, was, m, y, r);
            assert(input_run_at(was, n, y, r) == token_ids[r]);
            assert(mid.subrange(0, was.len() as int)[r * n + y] == mid[r * n + y]);
        }
    }
}

/// With the tokens in, no input is left open.
proof fn lemma_all_put(
    b: Batch,
    inputs: Seq<LeafWriteSpec>,
    y: int,
    env: Env,
    runs: Seq<RequestInputWords<'_>>,
    token_ids: Seq<RequestInputWords<'_>>,
)
    requires
        0 <= y < inputs.len() && y <= usize::MAX && input_runs_right(
            b,
            inputs,
            Some(y as usize),
            env,
            runs,
        ) && late_tokens_right(b, inputs[y], env, token_ids) && token_runs_placed(
            runs,
            inputs.len() as int,
            y,
            token_ids,
        ),
    ensures
        input_runs_right(b, inputs, None, env, runs),
{
    reveal(input_runs_right);
    reveal(late_tokens_right);
    let n = inputs.len() as int;
    assert forall|r: int, x: int|
        0 <= r < b.requests@.len() && 0 <= x < n && !is_late(None, x) implies #[trigger] run_right(
        b,
        inputs[x],
        env,
        input_run_at(runs, n, x, r),
        r,
    ) by {
        if x == y {
            assert(input_run_at(runs, n, y, r) == token_ids[r]);
            assert(run_right(b, inputs[y], env, token_ids[r], r));
        } else {
            assert(!is_late(Some(y as usize), x));
        }
    }
}

/// **All numbers of the record in one walk over its batch**, for a plan none of whose tokens are
/// late. `to.1`: the input that takes the tokens.
#[allow(clippy::type_complexity, reason = "the runs, and for the proof what the leaves hold with them")]
fn whole_runs<'s, O: OpList, R: StepRule<O>, W>(
    of: (&'s EngineHandle<O, R>, &RequestsByRun<'s, R::ReqState, W>, &RuleLeaves),
    parts: &'s [InvocationPart<'_>],
    x: (&[BatchedRequestNumbers], &[BatchedRequestEnds]),
    to: (&[LeafWriteSpec], usize),
    batch: &Batch,
    Ghost(c): Ghost<InvocationBeforeLinks<'_, R>>,
) -> (r: Result<(Vec<RequestInputWords<'s>>, Ghost<Env>), CallRefusal>)
    requires
        runs_from(*of.0, *of.1, *of.2, c) && c.requests == parts@ && c.xs == x.0@
            && batched_requests_placed::<O, R>(c, x.1@, *batch) && to.1 < to.0@.len(),
    ensures
        r matches Ok(v) ==> {
            &&& input_runs_right(*batch, to.0@, None, v.1@, v.0@) && inputs_placed::<O, R>(
                c.rule,
                *batch,
                to.0@,
                None,
                v.1@,
            )
            &&& forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
                c.leaves(b, o) ==> v.1@ == c.env_of::<O>(b)
            &&& fed_tokens_in_env_below(
                c.fed_at(R::links(c.rule.words())),
                c.requests,
                c.xs,
                v.1@,
                c.requests.len() as int,
            )
        },
        r matches Err(why) ==> !(why is Faulted),
{
    let (inputs, y) = to;
    let s = &inputs[y];
    if !takes_token_ids(s, of.2) {
        return Err(CallRefusal::BadBinding);
    }
    let mut out: Vec<RequestInputWords<'s>> = Vec::with_capacity(
        batch.requests.len().checked_mul(inputs.len()).unwrap_or(0),
    );
    let ghost mut w = Walk { c, ends: x.1@, b: *batch, i: 0, m: 0 };
    let ghost mut env: Env = arbitrary();
    let ghost mut token_ids: Seq<RequestInputWords<'s>> = Seq::empty();
    let ghost ruled = w.ruled::<O>(*of.2);
    let (mut i, mut m): (usize, usize) = (0, 0);
    proof {
        reveal(token_ids_from);
        reveal(runs_from);
        lemma_walk::<O, R>(w);
        env = lemma_token_ids_begin::<O, R>(w, *of.2, *s);
        reveal(input_runs_right_below);
    }
    while m < batch.requests.len()
        invariant
            m <= batch.requests@.len() && w == (Walk {
                c,
                ends: x.1@,
                b: *batch,
                i: i as int,
                m: m as int,
            }) && w.ok::<O>() && ruled == w.ruled::<O>(*of.2),
            runs_from(*of.0, *of.1, *of.2, c) && c.requests == parts@ && c.xs == x.0@ && y
                < inputs@.len() && *s == inputs@[y as int],
            s.node.base.0 == of.2.input().0 && s.node.sub == 0 && !s.picked_only,
            input_runs_right_below(*batch, inputs@, Some(y), ruled, out@, m as int)
                && token_ids.len() == m && token_runs_placed(
                out@,
                inputs@.len() as int,
                y as int,
                token_ids,
            ),
            token_ids_walk::<O, R>(w, *of.2, *s, env, token_ids),
        decreases batch.requests@.len() - m,
    {
        let here = here::<O, R>(parts, x, i, m, Ghost(w));
        let ghost was = out@;
        proof {
            reveal(input_runs_right_below);
        }
        rule_row(&mut out, of, here, (inputs, Some(y)), Ghost(w))?;
        proof {
            reveal(runs_from);
        }
        let (run, now) = token_ids_of_batched_request(
            (of.0, of.2),
            here,
            s,
            Ghost(w),
            Ghost((env, token_ids)),
        )?;
        let ghost mid = out@;
        let len = out.len();
        proof {
            lemma_run_there(inputs@, mid, m + 1, y as int, m as int);
        }
        out.set(m * inputs.len() + y, run);
        proof {
            lemma_put(*batch, inputs@, y as int, ruled, (was, mid, out@), token_ids, run);
            lemma_walk_next::<O, R>(w, here);
            w = w.next(here is Some);
            env = now@;
            token_ids = token_ids.push(run);
        }
        if here.is_some() {
            i += 1;
        }
        m += 1;
    }
    proof {
        lemma_token_ids_end::<O, R>(w, *of.2, *s, env, token_ids);
        assert(input_runs_right(*batch, inputs@, Some(y), ruled, out@)) by {
            reveal(input_runs_right_below);
            reveal(input_runs_right);
        }
        reveal(runs_from);
        reveal(token_ids_from);
        lemma_ruled_inputs::<O, R>(c, x.1@, *batch, *of.2, c.w.sem.codecs, inputs@, None);
        lemma_token_input_no_place::<O, R>(c, *of.2, *s);
        lemma_inputs_grow::<O, R>(c.rule, *batch, inputs@, (y, None), (ruled, env), out@);
        lemma_runs_grow(*batch, inputs@, Some(y), (ruled, env), out@);
        lemma_all_put(*batch, inputs@, y as int, env, out@, token_ids);
    }
    Ok((out, Ghost(env)))
}

/// The input that takes the tokens in. `None`: the plan has none.
fn token_id_input(inputs: &[LeafWriteSpec], leaves: &RuleLeaves) -> (y: Option<usize>)
    ensures
        y matches Some(i) ==> i < inputs@.len(),
{
    let mut i: usize = 0;
    while i < inputs.len()
        decreases inputs@.len() - i,
    {
        if inputs[i].node.base.0 == leaves.input_node().0 && inputs[i].node.sub == 0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// **What the leaves hold for a record that takes no token in**: every batched request goes on from
/// its parents alone, as the rounds of a block do. One that takes a token in is refused, also
/// beside others that take none: the plan has no input for it.
fn values_without_tokens<O: OpList, R: StepRule<O>>(
    of: (&EngineHandle<O, R>, &RuleLeaves),
    parts: &[InvocationPart<'_>],
    x: (&[BatchedRequestNumbers], &[BatchedRequestEnds]),
    Ghost(batch): Ghost<Batch>,
    Ghost(c): Ghost<InvocationBeforeLinks<'_, R>>,
) -> (r: Result<Ghost<Env>, CallRefusal>)
    requires
        token_ids_from(*of.0, *of.1, c) && c.requests == parts@ && c.xs == x.0@
            && batched_requests_placed::<O, R>(c, x.1@, batch),
    ensures
        r matches Ok(env) ==> {
            &&& env_grows(ruled_env::<O, R>(c.rule, c.a, c.xs, x.1@, *of.1, c.w.sem.codecs), env@)
            &&& forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
                c.leaves(b, o) ==> env@ == c.env_of::<O>(b)
            &&& fed_tokens_in_env_below(
                c.fed_at(R::links(c.rule.words())),
                c.requests,
                c.xs,
                env@,
                c.requests.len() as int,
            )
            &&& forall|k: int| 0 <= k < parts@.len() ==> (#[trigger] parts@[k]).link.take is Parent
        },
        r matches Err(why) ==> !(why is Faulted),
{
    let (h, leaves) = of;
    let ghost rows = ruled_batched_requests(c.a, c.xs, x.1@);
    let ghost mut env: Env = arbitrary();
    proof {
        reveal(token_ids_from);
        reveal(batched_requests_placed);
        lemma_in_steps::<O, R>(c, x.1@);
        env = lemma_first_env::<O, R>(c);
        lemma_holds_none::<O, R>(c.rule, *leaves, rows, c.w.sem.codecs, env);
        reveal(fed_tokens_in_env_below);
        reveal(values_walk);
    }
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len() && c.requests == parts@ && c.xs == x.0@ && x.0@.len() == parts@.len()
                == x.1@.len() && rows == ruled_batched_requests(c.a, c.xs, x.1@) && in_steps(rows),
            token_ids_from(*h, *leaves, c) && batched_requests_placed::<O, R>(c, x.1@, batch),
            values_walk::<O, R>(c, x.1@, *leaves, env, i as int),
            forall|k: int| 0 <= k < i ==> (#[trigger] parts@[k]).link.take is Parent,
        decreases parts@.len() - i,
    {
        let (p, n, e) = (&parts[i], &x.0[i], &x.1[i]);
        if !matches!(p.link.take, LinkInputs::Parent) {
            return Err(CallRefusal::NoTokenInput);
        }
        proof {
            reveal(token_ids_from);
            assert(link_ready(h.steps(), p.link)) by {
                reveal(parts_linkable_in_order);
            }
            assert(stages_match_link(c.a, p.link, R::links(c.rule.words()), *e)) by {
                reveal(batched_requests_placed);
            }
        }
        let step_inputs = step_inputs_of_link(h, p)?;
        let request = BatchedRequestAddedSteps {
            first: n.steps.first,
            count: n.steps.count as usize,
            chain_steps_before: n.steps.previous_step_count as u64,
            inner: e.inner,
            last: e.last,
            step_inputs,
        };
        proof {
            lemma_batched_request_matches::<O, R>(c, i as int, *e, request);
            env = lemma_values_next::<O, R>(c, x.1@, *leaves, env, i as int, request).env;
        }
        i += 1;
    }
    proof {
        reveal(values_walk);
        lemma_rule_stays::<O, R>(c.rule, *leaves, rows, c.w.sem.codecs, env);
    }
    Ok(Ghost(env))
}

/// **The numbers of a record's batched requests, for a plan with the inputs `to.0`**, of which
/// `to.1` takes its token IDs late: what the rule gives, and the token IDs. For every session that
/// the links may leave, what they say (`env`) is what the run takes in. A plan without an input for
/// token IDs runs only batched requests that take none in ([`values_without_tokens`]).
fn token_numbers<'s, O: OpList, R: StepRule<O>, W>(
    of: (&'s EngineHandle<O, R>, &RequestsByRun<'s, R::ReqState, W>, &RuleLeaves),
    parts: &'s [InvocationPart<'_>],
    x: (&[BatchedRequestNumbers], &[BatchedRequestEnds]),
    to: (&[LeafWriteSpec], Option<usize>),
    batch: &Batch,
    Ghost(c): Ghost<InvocationBeforeLinks<'_, R>>,
) -> (r: Result<TokenNumbers<'s>, CallRefusal>)
    requires
        runs_from(*of.0, *of.1, *of.2, c) && c.requests == parts@ && c.xs == x.0@
            && batched_requests_placed::<O, R>(c, x.1@, *batch),
    ensures
        r matches Ok(v) ==> {
            &&& input_runs_right(*batch, to.0@, to.1, v.env@, v.runs@) && (to.1 matches Some(l)
                ==> l < to.0@.len() && late_tokens_right(*batch, to.0@[l as int], v.env@, v.late@))
            &&& inputs_placed::<O, R>(c.rule, *batch, to.0@, to.1, v.env@)
            &&& forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
                c.leaves(b, o) ==> v.env@ == c.env_of::<O>(b)
            &&& fed_tokens_in_env_below(
                c.fed_at(R::links(c.rule.words())),
                c.requests,
                c.xs,
                v.env@,
                c.requests.len() as int,
            )
        },
        r matches Err(why) ==> !(why is Faulted),
{
    let (inputs, late) = to;
    let Some(y) = late else {
        let Some(y) = token_id_input(inputs, of.2) else {
            proof {
                reveal(runs_from);
            }
            let env = values_without_tokens((of.0, of.2), parts, x, Ghost(*batch), Ghost(c))?;
            let runs = rule_runs(of, parts, x, to, batch, Ghost(c))?;
            proof {
                let ruled = ruled_env::<O, R>(c.rule, c.a, c.xs, x.1@, *of.2, c.w.sem.codecs);
                reveal(token_ids_from);
                lemma_ruled_inputs::<O, R>(c, x.1@, *batch, *of.2, c.w.sem.codecs, inputs@, None);
                lemma_all_inputs_grow::<O, R>(c.rule, *batch, inputs@, (ruled, env@), runs@);
                lemma_runs_grow(*batch, inputs@, None, (ruled, env@), runs@);
            }
            return Ok(TokenNumbers { runs, late: Vec::new(), env });
        };
        let (runs, env) = whole_runs(of, parts, x, (inputs, y), batch, Ghost(c))?;
        return Ok(TokenNumbers { runs, late: Vec::new(), env });
    };
    if y >= inputs.len() {
        return Err(CallRefusal::BadBinding);
    }
    let runs = rule_runs(of, parts, x, to, batch, Ghost(c))?;
    proof {
        reveal(runs_from);
    }
    let (token_ids, env) = token_ids_of_batched_requests(
        (of.0, of.2),
        parts,
        x,
        &inputs[y],
        batch,
        Ghost(c),
    )?;
    proof {
        let ruled = ruled_env::<O, R>(c.rule, c.a, c.xs, x.1@, *of.2, c.w.sem.codecs);
        reveal(runs_from);
        reveal(token_ids_from);
        lemma_ruled_inputs::<O, R>(c, x.1@, *batch, *of.2, c.w.sem.codecs, inputs@, None);
        lemma_inputs_grow::<O, R>(c.rule, *batch, inputs@, (y, late), (ruled, env@), runs@);
        lemma_runs_grow(*batch, inputs@, late, (ruled, env@), runs@);
    }
    Ok(TokenNumbers { runs, late: token_ids, env })
}

/// The numbers of the record `c` are those of plan `at.1`, whose inputs are `to`, and they are what
/// the run takes in.
proof fn lemma_numbers_match_plan<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    c: InvocationBeforeLinks<'_, R>,
    at: (KeptSides, int),
    b: Batch,
    n: TokenNumbers<'_>,
    to: (Seq<LeafWriteSpec>, Option<usize>),
)
    requires
        s.holds() && c.a == s.handle.steps() && c.rule == s.handle.rule() && at.0
            == s.path.view().kept_sides(),
        inputs_placed::<L::Ops, R>(c.rule, b, to.0, to.1, n.env@),
        forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            c.leaves(b, o) ==> n.env@ == c.env_of::<L::Ops>(b),
        0 <= at.1 < at.0.0.len() && at.1 < at.0.1.len(),
        at.0.1[at.1] matches Some(w) && to.0 == w.leaves_plan@,
        at.0.0[at.1] matches Some(p) && to.1 == late_of(p.columns.late),
        input_runs_right(b, to.0, to.1, n.env@, n.runs@) && (to.1 matches Some(l)
            ==> late_tokens_right(b, to.0[l as int], n.env@, n.late@)),
    ensures
        step_runs(at.0, at.1, b, n.env@, n.runs@) && step_late_tokens(
            at.0,
            at.1,
            b,
            n.env@,
            n.late@,
        ) && s.env_ahead(c.w, links_of(c.requests), n.env@),
{
    s.lemma_env_ahead(c, n.env@);
    s.lemma_plan_ties(at.1);
    lemma_tied_places_match::<L::Ops, R>(at.0, at.1, c.rule, b, n.env@);
    lemma_inputs_runs(at.0, at.1, b, n.env@, n.runs@, to);
    lemma_inputs_token_ids(at.0, at.1, b, n.env@, n.late@, to);
}

/// **The numbers of the batched requests `parts` for plan `at.1`** ([`token_numbers`]), of the
/// session `s`. `of`: the parts of the session that the runs borrow. The path, `at.0`, is only read
/// here, so it may be written to while they are lent. `x.0`: the batched requests' numbers, `x.1`:
/// how each ends, `w`: a run of the session.
#[allow(clippy::type_complexity, reason = "the parts of the session, which are borrowed one by one")]
pub(super) fn numbers_for<
    's,
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    of: (&'s EngineHandle<L::Ops, R>, &RequestsByRun<'s, R::ReqState, W>),
    at: (&PathParts<'a, L, R, F, B, K>, usize),
    parts: &'s [InvocationPart<'_>],
    x: (&ResolvedBatchedRequests, &[BatchedRequestEnds]),
    batch: &Batch,
    Ghost(s): Ghost<ExecutionState<'a, P, L, R, F, B, K, W>>,
    Ghost(w): Ghost<Served>,
) -> (r: Result<TokenNumbers<'s>, CallRefusal>)
    requires
        s.handle == *of.0 && s.spec_requests_by_run() == *of.1 && s.path == *at.0 && s.holds()
            && s.fault is None && s.is_run(w),
        ready(s.handle, parts@, *x.0) && table_order(parts@) && batch_as(
            s.handle.steps(),
            parts@,
            x.0.requests@,
            x.1@,
            *batch,
        ),
        x.1@.len() == parts@.len() && forall|i: int|
            0 <= i < parts@.len() ==> stages_match_link(
                s.handle.steps(),
                (#[trigger] parts@[i]).link,
                s.links(),
                x.1@[i],
            ),
    ensures
        r matches Ok(n) ==> {
            &&& step_runs(at.0.view().kept_sides(), at.1 as int, *batch, n.env@, n.runs@)
                && step_late_tokens(at.0.view().kept_sides(), at.1 as int, *batch, n.env@, n.late@)
            &&& s.env_ahead(w, links_of(parts@), n.env@) && fed_tokens_in_env_below(
                s.fed_at(),
                parts@,
                x.0.requests@,
                n.env@,
                parts@.len() as int,
            )
        },
        r matches Err(why) ==> !(why is Faulted),
{
    let (path, plan) = at;
    let Some(to) = path.inputs(plan) else { return Err(CallRefusal::BadBinding) };
    path.startup_ref().facts();
    let facts = path.startup_ref().step_facts();
    let ghost c = s.lemma_runs_from(w, parts@, *x.0, x.1@, *batch);
    let nums = (x.0.requests.as_slice(), x.1);
    let n = token_numbers((of.0, of.1, facts.rule_leaves()), parts, nums, to, batch, Ghost(c))?;
    proof {
        lemma_numbers_match_plan(
            s,
            c,
            (path.view().kept_sides(), plan as int),
            *batch,
            n,
            (to.0@, to.1),
        );
    }
    Ok(n)
}

} // verus!
