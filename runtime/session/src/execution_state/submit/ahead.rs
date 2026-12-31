//! **The values of a record's new steps, before its batched requests are linked**: what the run
//! will take in there, whatever names the tokens get, and that the list that `push_leaves` makes is
//! just that. The checks read the session as it is, and no call has made that run at this point.
//!
//! All sessions that the links may leave have one history (`lemma_turn_same`), so one of them
//! stands for all. There may be none. Then the list promises nothing, and the function that makes
//! the list can still run, with an environment that is made for it one batched request after
//! another (`lemma_free_want`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, dead_code, reason = "only proofs")
)]
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::took_env;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::checks::taken_as;
use super::parts::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::reqs_admitted;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::last_input_tokens_once;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::leaf_row::{
    lemma_batched_request_in_run, row_held, row_says,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{
    lemma_next_first, lemma_ready_kept, link_ready, next_are,
};
use coral_runtime_execution::session::control::rows::{
    InvocationPart, BatchedRequestNumbers, BatchedRequestSteps,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{in_turn, links_of};
use coral_runtime_execution::session::control::{Lineage, StepsToLink, StepHandle, LinkInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::fed_bytes;
use coral_runtime_execution::session::leaves_given::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::table_next;
use coral_runtime_execution::session::steps_took::*;
use coral_collections::ragged::Ragged;
use coral_runtime_output_streams::emit::AdmissionRecord;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::leaves::{find_value, value_id, values_env};
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    linked_steps::step_input_taken, plain_lines::lemma_linked_plain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, schema_links, input_edge, lemma_step_graph_links, lemma_fact_through,
    lemma_grows_through, lemma_linked_in_turn, lemma_turn_same, linked_each, linked_in_turn,
    linked_through, new_steps, record_below, reqs_same, run_matches_log_inputs, same_history,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::lemma_client_leaf_kept;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{is_client_leaf, leaves_covered, links_ok};
use coral_spec::serving::links::{LeafDependence, LinksV};
use coral_graph_ir::plugin::op::OpList;
use coral_spec::serving::request::{Depth, ReqId};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_spec::serving::request::ReqInput;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
use coral_spec::model::eval::{CodecEnv, Env, Outcome};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::is_pad;
use coral_spec::model::graph::{EdgeId, GraphNodeId, StepGraph, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::leaf_env;
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is known before the links
/// What the values of an invocation rest on.
pub(in crate::execution_state) ghost struct InvocationBeforeLinks<'t, R> {
    /// The lineage before the links.
    pub(in crate::execution_state) a: Lineage,
    /// A run of the session.
    pub(in crate::execution_state) w: Served,
    /// The step rule.
    pub(in crate::execution_state) rule: R,
    /// The batched requests.
    pub(in crate::execution_state) requests: Seq<InvocationPart<'t>>,
    /// Their numbers.
    pub(in crate::execution_state) xs: Seq<BatchedRequestNumbers>,
}

/// The record's batched requests may be linked over `a`, one after another, with the numbers `xs`.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn parts_linkable_in_order(
    a: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
) -> bool {
    &&& a.inv() && last_input_tokens_once(a, requests) && xs.len() == requests.len() && in_turn(
        xs,
        a.step_graph().steps.len() as int,
    )
    &&& forall|i: int|
        0 <= i < requests.len() ==> link_ready(a, (#[trigger] requests[i]).link) && next_are(
            a,
            requests[i].link,
            xs[i].steps.first as int,
            xs[i].steps,
        ) && xs[i].steps.first + xs[i].steps.count <= usize::MAX
}

/// What the session keeps of its run and its rule while nothing stopped it: every step that was
/// linked ran, the steps took in what they should, and the rule fits the deployment.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn run_kept<O: OpList, R: StepRule<O>>(
    a: Lineage,
    w: Served,
    rule: R,
) -> bool {
    let l = R::links(rule.words());
    &&& steps_right(a, w, l, leaf_value_rules::<O, R>(rule)) && inputs_below(w.r)
        && w.r.step_graph.steps.len() == a.step_graph().steps.len()
    &&& steps_ground(a.schema(), w.d, l) && a.schema().input_form.codec is Int && askers_admitted::<
        O,
        R,
    >(rule, a.requests())
    &&& links_ok(w.d.reference_graph, l) && links_ok(optimized_graph(w.d), l) && admissible_data(
        w.d.reference_graph,
        w.d.cert,
    ) && optimized_graph(w.d).padding.pad is None
}

impl<'t, R> InvocationBeforeLinks<'t, R> {
    /// What is known of the batched requests, the run and the rule before the links.
    pub(in crate::execution_state) open spec fn known<O: OpList>(self) -> bool where
        R: StepRule<O>,
     {
        parts_linkable_in_order(self.a, self.requests, self.xs) && run_kept::<O, R>(
            self.a,
            self.w,
            self.rule,
        )
    }

    /// `b` is a session that the links may leave.
    pub(in crate::execution_state) open spec fn leaves(
        self,
        b: Lineage,
        o: Ragged<StepHandle>,
    ) -> bool {
        linked_in_turn(self.a, links_of(self.requests), b, o) && b.inv()
    }

    /// There is a session that the links may leave.
    pub(in crate::execution_state) open spec fn some_left(self) -> bool {
        exists|b: Lineage, o: Ragged<StepHandle>| self.leaves(b, o)
    }

    /// What the run has taken in once `b`'s steps ran.
    pub(in crate::execution_state) open spec fn env_of<O: OpList>(self, b: Lineage) -> Env where
        R: StepRule<O>,
     {
        took_env(
            took_next(
                b,
                self.w,
                R::links(self.rule.words()),
                leaf_value_rules::<O, R>(self.rule),
                b.step_graph().steps.len(),
            ),
        )
    }

    /// What the tokens of fed batched requests mean in the leaves, as `ExecutionState::fed_at`.
    pub(in crate::execution_state) open spec fn fed_at(self, l: LinksV) -> FedInputMeaning {
        (self.w.sem.codecs, self.a.schema().input_form, l.input_node, self.a.schema().filler())
    }

    /// What the request of batched request `i` asked, and its seed.
    pub(in crate::execution_state) open spec fn asked(self, i: int) -> (ReqInput, u64) {
        let q = self.a.requests().reqs[self.xs[i].steps.req];
        (q.input, q.resolved_seed)
    }

    /// `request` and `asked` are what `push_leaves` is told of batched request `i`.
    pub(in crate::execution_state) open spec fn batched_request_matches<O: OpList>(
        self,
        i: int,
        request: BatchedRequestAddedSteps,
        asked: (ReqInput, u64),
    ) -> bool where R: StepRule<O> {
        &&& 0 <= i < self.requests.len()
        &&& row_says(
            self.a,
            self.requests[i].link,
            R::links(self.rule.words()),
            self.xs[i].steps,
            request,
        )
        &&& self.rule.admits_ok(asked.0)
        &&& self.a.requests().reqs[self.xs[i].steps.req].input == asked.0
            && self.a.requests().reqs[self.xs[i].steps.req].resolved_seed == asked.1
        &&& forall|k: int|
            0 <= k < request.step_inputs@.len() ==> (
            #[trigger] request.step_inputs@[k]).codec is Int
    }
}

// ---------------------------------------------------------------- The rows on the way
/// The session `m` has the first `n` batched requests linked. The others may still be linked, and
/// their steps will be what they would have been before.
#[verifier::opaque]
pub(super) open spec fn first_parts_linked(
    a: Lineage,
    m: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    n: int,
) -> bool {
    &&& m.schema() == a.schema()
    &&& n < requests.len() ==> m.step_graph().steps.len() == xs[n].steps.first
    &&& forall|k: int|
        n <= k < requests.len() ==> {
            let l = (#[trigger] requests[k]).link;
            &&& link_ready(m, l) && next_are(m, l, xs[k].steps.first as int, xs[k].steps)
                && m.completed_input_request(l) == a.completed_input_request(l)
            &&& forall|j: int| #[trigger] m.stage_after(l, j) == a.stage_after(l, j)
        }
}

/// A later batched request is still ready when batched request `m` is linked.
proof fn lemma_later_ready(
    a: Lineage,
    at: (Lineage, Lineage),
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    o: Seq<StepHandle>,
    m: int,
    k: int,
)
    requires
        last_input_tokens_once(a, requests),
        first_parts_linked(a, at.0, requests, xs, m),
        at.0.inv(),
        at.1.linked(at.0, requests[m].link, o),
        0 <= m < k < requests.len(),
    ensures
        link_ready(at.1, requests[k].link),
        next_are(at.1, requests[k].link, xs[k].steps.first as int, xs[k].steps),
        at.1.completed_input_request(requests[k].link) == a.completed_input_request(
            requests[k].link,
        ),
        forall|j: int| #[trigger]
            at.1.stage_after(requests[k].link, j) == a.stage_after(requests[k].link, j),
{
    let (old, new) = at;
    let (l, l2) = (requests[m].link, requests[k].link);
    reveal(first_parts_linked);
    old.lemma_last_open(l2);
    Lineage::lemma_takes_last_kept(old, new, l, o, l2);
    if let Some(q) = old.completed_input_request(l2) {
        assert(old.completed_input_request(l) != Some(q)) by {
            reveal(last_input_tokens_once);
            assert(a.completed_input_request(l) == old.completed_input_request(l)
                && a.completed_input_request(l2) == old.completed_input_request(l2));
        }
        Lineage::lemma_last_kept(old, new, l, o, q);
    }
    lemma_ready_kept(old, new, l, o, l2, xs[k].steps);
    Lineage::lemma_stage_kept(old, new, l, o, l2);
}

/// `first_parts_linked` after one more batched request is linked.
proof fn lemma_left_next(
    a: Lineage,
    old: Lineage,
    new: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    o: Seq<StepHandle>,
    m: int,
)
    requires
        parts_linkable_in_order(a, requests, xs),
        first_parts_linked(a, old, requests, xs, m),
        old.inv(),
        new.linked(old, requests[m].link, o),
        0 <= m < requests.len(),
    ensures
        first_parts_linked(a, new, requests, xs, m + 1),
{
    reveal(parts_linkable_in_order);
    assert forall|k: int| m + 1 <= k < requests.len() implies {
        let l = (#[trigger] requests[k]).link;
        &&& link_ready(new, l) && next_are(new, l, xs[k].steps.first as int, xs[k].steps)
            && new.completed_input_request(l) == a.completed_input_request(l)
        &&& forall|j: int| #[trigger] new.stage_after(l, j) == a.stage_after(l, j)
    } by {
        lemma_later_ready(a, (old, new), requests, xs, o, m, k);
    }
    reveal(first_parts_linked);
    let l = requests[m].link;
    Lineage::lemma_linked_grows(old, new, l, o);
    Lineage::lemma_linked_len(old, new, l, o);
    lemma_next_first(old, l, xs[m].steps.first as int, xs[m].steps);
    if m + 1 < requests.len() {
        assert(xs[m + 1].steps.first == xs[m].steps.first + xs[m].steps.count);
    }
}

/// `first_parts_linked` for the session after the first `n` links.
pub(super) proof fn lemma_left_through(
    a: Lineage,
    ls: Seq<Lineage>,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    o: Ragged<StepHandle>,
    n: int,
)
    requires
        parts_linkable_in_order(a, requests, xs),
        linked_each(ls, links_of(requests), o),
        ls[0] == a,
        0 <= n <= requests.len(),
    ensures
        first_parts_linked(a, ls[n], requests, xs, n),
    decreases n,
{
    if n == 0 {
        reveal(first_parts_linked);
        reveal(parts_linkable_in_order);
    } else {
        let m = n - 1;
        lemma_left_through(a, ls, requests, xs, o, m);
        assert(links_of(requests)[m] == requests[m].link);
        assert(ls[m].inv() && ls[m + 1].linked(ls[m], links_of(requests)[m], o@[m])) by {
            reveal(linked_each);
        }
        lemma_left_next(a, ls[m], ls[n], requests, xs, o@[m], m);
    }
}

// ---------------------------------------------------------------- What a row is
/// **`ends_of` and `step_inputs_of` say of a batched request what the maker of the list needs.**
pub(in crate::execution_state) proof fn lemma_row_says(
    a: Lineage,
    l: StepsToLink,
    lk: LinksV,
    r: BatchedRequestSteps,
    request: BatchedRequestAddedSteps,
    e: BatchedRequestEnds,
)
    requires
        link_ready(a, l),
        next_are(a, l, r.first as int, r),
        r.first + r.count <= usize::MAX,
        schema_links(a.schema()) == step_graph_links(lk),
        stages_match_link(a, l, lk, e),
        taken_as(a, l, request.step_inputs@) && request.step_inputs.tokens_in_bounds(),
        request.first == r.first && request.count == r.count && request.chain_steps_before
            == r.previous_step_count && request.inner == e.inner && request.last == e.last,
    ensures
        row_says(a, l, lk, r, request),
        a.schema().input_form.codec is Int ==> forall|k: int|
            0 <= k < request.step_inputs@.len() ==> (
            #[trigger] request.step_inputs@[k]).codec is Int,
{
    lemma_next_first(a, l, r.first as int, r);
    a.lemma_input_in(l);
    reveal(taken_as);
    assert forall|j: int| 0 <= j < request.count implies #[trigger] a.stage_after(l, j)
        == request.stage(j).of(lk) by {
        reveal(stages_match_link);
        reveal(schema_links);
        lemma_step_graph_links(lk);
    }
    assert forall|j: int| 0 <= j < request.step_inputs@.len() implies #[trigger] row_held(a, l, j)
        == Some(request.step_inputs@[j]) by {}
}

/// Batched request `i` stays what it is when those before it are linked.
proof fn lemma_says_kept(
    a: Lineage,
    on: (Seq<Lineage>, Ragged<StepHandle>),
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    i: int,
    lk: LinksV,
    request: BatchedRequestAddedSteps,
)
    requires
        parts_linkable_in_order(a, requests, xs),
        linked_each(on.0, links_of(requests), on.1),
        on.0[0] == a,
        0 <= i < requests.len(),
        row_says(a, requests[i].link, lk, xs[i].steps, request),
    ensures
        row_says(on.0[i], requests[i].link, lk, xs[i].steps, request),
{
    let (ls, o) = on;
    let l = requests[i].link;
    lemma_left_through(a, ls, requests, xs, o, i);
    reveal(first_parts_linked);
    assert(link_ready(a, l)) by {
        reveal(parts_linkable_in_order);
    }
    a.lemma_input_in(l);
    a.lemma_delivered_in(l);
    if let LinkInputs::Input { root, .. } = l.take {
        lemma_fact_through(ls, links_of(requests), o, 0, i, *root);
    }
    if let LinkInputs::Delivered { root, .. } = l.take {
        lemma_fact_through(ls, links_of(requests), o, 0, i, *root);
    }
    assert forall|j: int| 0 <= j < request.step_inputs@.len() implies #[trigger] row_held(
        ls[i],
        l,
        j,
    ) == Some(request.step_inputs@[j]) by {
        assert(row_held(a, l, j) == Some(request.step_inputs@[j]) && step_input_taken(ls[i], l, j)
            == step_input_taken(a, l, j));
    }
}

/// **The steps of batched request `i` in a run that has the steps of `b`**, a session that the
/// links may leave.
proof fn lemma_row_there<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    b: Lineage,
    o: Ragged<StepHandle>,
    w2: Served,
    i: int,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
)
    requires
        c.known::<O>(),
        c.leaves(b, o),
        c.batched_request_matches::<O>(i, request, asked),
        w2.d == c.w.d && w2.r.step_graph == b.step_graph(),
    ensures
        batched_request_in_run(w2, R::links(c.rule.words()), b.requests(), request, asked),
        request.first + request.count <= b.requests().steps.len(),
{
    let (a, requests, xs, lk) = (c.a, c.requests, c.xs, R::links(c.rule.words()));
    let (links, l, r) = (links_of(requests), requests[i].link, xs[i].steps);
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    let n = requests.len() as int;
    assert(linked_each(ls, links, o)) by {
        reveal(linked_each);
    }
    assert(ls[0] == a && ls[n] == b);
    assert(links[i] == l);
    assert(ls[i].inv() && ls[i + 1].linked(ls[i], links[i], o@[i]));
    if i + 1 < n {
        assert(ls[i + 1].inv());
    }
    lemma_left_through(a, ls, requests, xs, o, i);
    lemma_left_through(a, ls, requests, xs, o, n);
    lemma_says_kept(a, (ls, o), requests, xs, i, lk, request);
    lemma_grows_through(ls, links, o, i + 1, n);
    lemma_linked_in_turn(a, links, b, o);
    assert(r.req == a.taker(l) && a.requests().reqs.contains_key(r.req)) by {
        reveal(parts_linkable_in_order);
        lemma_next_first(a, l, r.first as int, r);
        a.lemma_linked_request_known(l);
    }
    assert(b.requests().reqs[r.req].input == asked.0 && b.requests().reqs[r.req].resolved_seed
        == asked.1) by {
        reveal(coral_runtime_session_tables::lineage::reqs_later);
    }
    assert(schema_links(a.schema()) == step_graph_links(lk) && links_ok(optimized_graph(w2.d), lk)
        && optimized_graph(w2.d).padding.pad is None) by {
        reveal(run_kept);
        reveal(steps_ground);
    }
    assert(input_edge(a.schema()) == Some(lk.input_edge)) by {
        reveal(parts_linkable_in_order);
        a.lemma_input_edge_at();
        lemma_step_graph_links(lk);
    }
    assert(link_ready(ls[i], l) && next_are(ls[i], l, ls[i].step_graph().steps.len() as int, r)
        && ls[i].schema() == a.schema() && ls[n].schema() == a.schema()) by {
        reveal(first_parts_linked);
    }
    lemma_batched_request_in_run((ls[i], ls[i + 1], b), l, o@[i], r, (w2, lk), request, asked);
    Lineage::lemma_linked_len(ls[i], ls[i + 1], l, o@[i]);
    lemma_next_first(ls[i], l, ls[i].step_graph().steps.len() as int, r);
    b.lemma_lines();
}

// ---------------------------------------------------------------- The run with the record in it
/// The run once the steps of `b` ran.
spec fn run_then<O: OpList, R: StepRule<O>>(c: InvocationBeforeLinks<R>, b: Lineage) -> Served {
    let l = R::links(c.rule.words());
    let n = b.step_graph().steps.len();
    let t = took_next(b, c.w, l, leaf_value_rules::<O, R>(c.rule), n);
    let step_graph = StepGraph { steps: b.step_graph().steps.take(n as int), ..b.step_graph() };
    Served {
        m: table_next(c.w.m, record_below(b.requests(), n), step_graph, l),
        r: Run { step_graph, ingress: t.values, engine_fed: t.fed, ..c.w.r },
        ..c.w
    }
}

/// **It holds what the lines and the rule say.**
proof fn lemma_run_then<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    b: Lineage,
    o: Ragged<StepHandle>,
)
    requires
        c.known::<O>(),
        c.leaves(b, o),
    ensures
        ({
            let (l, w2) = (R::links(c.rule.words()), run_then::<O, R>(c, b));
            &&& w2.d == c.w.d && w2.sem == c.w.sem && w2.r.step_graph == b.step_graph()
            &&& run_matches_log_inputs(w2.r, l, w2.sem.codecs, b.requests())
            &&& run_leaves(w2, l, leaf_value_rules::<O, R>(c.rule), b.requests())
        }),
{
    let (l, v, w, w2, n) = (
        R::links(c.rule.words()),
        leaf_value_rules::<O, R>(c.rule),
        c.w,
        run_then::<O, R>(c, b),
        b.step_graph().steps.len(),
    );
    reveal(run_kept);
    lemma_linked_in_turn(c.a, links_of(c.requests), b, o);
    assert(c.a.inv()) by {
        reveal(parts_linkable_in_order);
    }
    lemma_moved(c.a, b, w, w, l, v);
    assert(askers_admitted::<O, R>(c.rule, b.requests())) by {
        reveal(askers_admitted);
        reveal(reqs_same);
    }
    lemma_values_mean::<O, R>(c.rule, b.requests(), w.sem.codecs);
    assert(settled(b, w, w2, l, v, n)) by {
        reveal(settled);
    }
    assert(w.r.step_graph.steps.len() <= n) by {
        assert(c.a.step_graph().steps.len() <= b.step_graph().steps.len());
    }
    assert(values_meant(b, w, l, n)) by {
        lemma_linked_plain(c.a, links_of(c.requests), b, o);
        c.a.lemma_lines();
        b.lemma_lines();
        reveal(values_meant);
    }
    lemma_settled(b, w, w2, l, v, n);
    lemma_steps_agree(b, w2, l, v);
    b.lemma_lines();
    assert(b.step_graph().steps.take(n as int) =~= b.step_graph().steps);
    assert(b.requests().steps.take(n as int) =~= b.requests().steps);
    reveal(steps_right);
}

/// A client leaf that is in the check's environment is a value that the run took in.
proof fn lemma_client_took(d: Deployment, r: Run, id: ValueId, node: GraphNodeId)
    requires
        admissible_data(d.reference_graph, d.cert),
        optimized_graph(d).padding.pad is None,
        is_client_leaf(d.reference_graph, node),
        id.node == node,
        leaf_env(d, r).contains_key(id),
    ensures
        r.ingress.contains_key(id) && leaf_env(d, r)[id] == Outcome::Ok(r.ingress[id]),
{
    lemma_client_leaf_kept(d.reference_graph, d.cert, node);
    assert(!is_pad(optimized_graph(d), r.step_graph, id.step));
}

/// `batched_request_due` asks for client leaves alone, so it holds for every environment that has
/// those of `was`.
proof fn lemma_due_moved<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    open: RuleLeaves,
    asked: (ReqInput, u64),
    request: BatchedRequestAddedSteps,
    was: Env,
    now: Env,
    at: spec_fn(int) -> Depth,
)
    requires
        links_ok(c.w.d.reference_graph, R::links(c.rule.words())),
        open.wf(R::links(c.rule.words())) && open.graph() == c.w.d.reference_graph,
        batched_request_due::<O, R>(
            c.rule,
            open,
            asked,
            request,
            RunLeafValues { cx: c.w.sem.codecs, env: was },
            at,
        ),
        forall|id: ValueId| #[trigger]
            was.contains_key(id) && is_client_leaf(c.w.d.reference_graph, id.node)
                ==> now.contains_key(id) && now[id] == was[id],
    ensures
        batched_request_due::<O, R>(
            c.rule,
            open,
            asked,
            request,
            RunLeafValues { cx: c.w.sem.codecs, env: now },
            at,
        ),
{
    let (l, g, cx) = (R::links(c.rule.words()), c.w.d.reference_graph, c.w.sem.codecs);
    reveal(batched_request_due);
    reveal(RuleLeaves::wf);
    assert(is_client_leaf(g, l.input_node)) by {
        reveal(links_ok);
        reveal(leaves_covered);
    }
    assert forall|k: int, j: int|
        0 <= k < request.count && 0 <= j < open.all().len() && (#[trigger] open.all()[j]).has(
            #[trigger] request.stage(k),
        ) implies run_has_value(
        RunLeafValues { cx, env: now },
        request.at(k, open.all()[j].node),
        rule_value::<O, R>(c.rule, asked, at(k), open.all()[j]),
    ) by {
        let x = open.all()[j];
        assert(is_client_leaf(g, reference_node_id(x.node.0))) by {
            reveal(RuleLeaf::right);
            assert(x.right(g, l));
        }
        assert(was.contains_key(request.at(k, x.node)));
    }
}

/// What the check's environment has at client leaves, the run took in.
proof fn lemma_env_took<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    b: Lineage,
    w2: Served,
)
    requires
        c.known::<O>(),
        w2 == run_then::<O, R>(c, b),
    ensures
        forall|id: ValueId| #[trigger]
            leaf_env(c.w.d, w2.r).contains_key(id) && is_client_leaf(c.w.d.reference_graph, id.node)
                ==> c.env_of::<O>(b).contains_key(id) && c.env_of::<O>(b)[id] == leaf_env(
                c.w.d,
                w2.r,
            )[id],
{
    let d = c.w.d;
    assert(admissible_data(d.reference_graph, d.cert) && optimized_graph(d).padding.pad is None)
        by {
        reveal(run_kept);
    }
    let (was, now) = (leaf_env(d, w2.r), c.env_of::<O>(b));
    assert forall|id: ValueId| #[trigger]
        was.contains_key(id) && is_client_leaf(d.reference_graph, id.node) implies now.contains_key(
        id,
    ) && now[id] == was[id] by {
        lemma_client_took(d, w2.r, id, id.node);
    }
}

/// **Batched request `i` may get its values, as the run with the record in it has them.**
proof fn lemma_run_want<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
    open: RuleLeaves,
) -> (at: spec_fn(int) -> Depth)
    requires
        c.known::<O>(),
        c.leaves(b, o),
        c.batched_request_matches::<O>(i, request, asked),
        open.wf(R::links(c.rule.words())) && open.graph() == c.w.d.reference_graph,
    ensures
        batched_request_due::<O, R>(
            c.rule,
            open,
            asked,
            request,
            RunLeafValues { cx: c.w.sem.codecs, env: c.env_of::<O>(b) },
            at,
        ),
{
    let (l, w2, d) = (R::links(c.rule.words()), run_then::<O, R>(c, b), c.w.d);
    lemma_run_then::<O, R>(c, b, o);
    lemma_row_there::<O, R>(c, b, o, w2, i, request, asked);
    assert(links_ok(d.reference_graph, l) && admissible_data(d.reference_graph, d.cert)
        && optimized_graph(d).padding.pad is None) by {
        reveal(run_kept);
    }
    lemma_batched_request_due::<O, R>(w2, c.rule, b.requests(), open, request, asked);
    lemma_env_took::<O, R>(c, b, w2);
    lemma_due_moved::<O, R>(
        c,
        open,
        asked,
        request,
        leaf_env(d, w2.r),
        c.env_of::<O>(b),
        batched_request_places(w2, request),
    );
    batched_request_places(w2, request)
}

// ---------------------------------------------------------------- No session is left
/// The depth of the `k`-th step of `request`, the same on every edge.
spec fn free_place(request: BatchedRequestAddedSteps) -> spec_fn(int) -> Depth {
    |k: int| (|e: EdgeId| (request.chain_steps_before + k) as nat)
}

/// The values that `request` is to give where no session is left: those of `env` before its first
/// step, and its own from there on.
spec fn free_env<O: OpList, R: StepRule<O>>(
    rule: R,
    cx: CodecEnv,
    env: Env,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
) -> Env {
    let l = R::links(rule.words());
    IMap::new(
        |id: ValueId| id.step.0 >= request.first || env.contains_key(id),
        |id: ValueId|
            if id.step.0 < request.first {
                env[id]
            } else {
                let k = id.step.0 - request.first;
                let t = if id.node == l.input_node {
                    request.step_inputs@[k]
                } else if l.marks(id.node, LeafDependence::ByPlace) {
                    rule.place_leaf(free_place(request)(k), id.node)
                } else {
                    rule.request_leaf(asked.0, asked.1, free_place(request)(k), id.node)
                };
                Outcome::Ok(t.meaning(cx)->0)
            },
    )
}

/// **Batched request `i` may get its values when no session is left.** The list so far names no
/// step from its first one on, so it may add any.
proof fn lemma_free_want<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    env: Env,
    vs: Seq<LeafValue>,
    i: int,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
    open: RuleLeaves,
)
    requires
        c.known::<O>(),
        c.batched_request_matches::<O>(i, request, asked),
        open.wf(R::links(c.rule.words())) && open.graph() == c.w.d.reference_graph,
        values_given(vs, env),
        rises_to(vs, request.first as int),
    ensures
        ({
            let env2 = free_env::<O, R>(c.rule, c.w.sem.codecs, env, request, asked);
            &&& values_given(vs, env2)
            &&& batched_request_due::<O, R>(
                c.rule,
                open,
                asked,
                request,
                RunLeafValues { cx: c.w.sem.codecs, env: env2 },
                free_place(request),
            )
        }),
{
    let (l, cx) = (R::links(c.rule.words()), c.w.sem.codecs);
    let env2 = free_env::<O, R>(c.rule, cx, env, request, asked);
    let want = RunLeafValues { cx, env: env2 };
    assert(values_given(vs, env2)) by {
        reveal(values_given);
        reveal(rises_to);
        assert forall|j: int| 0 <= j < vs.len() implies env2.contains_key(
            value_id(#[trigger] vs[j]),
        ) && env2[value_id(vs[j])] == env[value_id(vs[j])] by {
            assert(vs[j].step < request.first);
        }
    }
    reveal(batched_request_due);
    reveal(RuleLeaves::wf);
    let at = free_place(request);
    assert forall|k: int| 0 <= k < request.count implies #[trigger] at(k)(l.input_edge)
        == request.chain_steps_before + k by {}
    assert forall|k: int| 0 <= k < request.step_inputs@.len() implies run_has_value(
        want,
        request.at(k, open.input()),
        (#[trigger] request.step_inputs@[k]),
    ) by {
        assert(request.step_inputs@[k].codec is Int);
    }
    assert forall|k: int, j: int|
        0 <= k < request.count && 0 <= j < open.all().len() && (#[trigger] open.all()[j]).has(
            #[trigger] request.stage(k),
        ) implies run_has_value(
        want,
        request.at(k, open.all()[j].node),
        rule_value::<O, R>(c.rule, asked, at(k), open.all()[j]),
    ) by {
        let x = open.all()[j];
        let n = reference_node_id(x.node.0);
        assert(x.right(c.w.d.reference_graph, l));
        assert(l.names(n) && n != l.input_node) by {
            assert(l.leaves[j].0 == n);
            assert(l.names(n)) by {
                reveal(LinksV::names);
            }
            assert(!l.names(l.input_node)) by {
                reveal(run_kept);
                reveal(links_ok);
                reveal(leaves_covered);
            }
        }
        assert(x.by_place == l.marks(n, LeafDependence::ByPlace)) by {
            reveal(RuleLeaf::right);
        }
        c.rule.lemma_leaf_named(asked.0, asked.1, at(k), n);
    }
}

// ---------------------------------------------------------------- What the maker of the list calls
/// **What `push_leaves` is asked for with batched request `i`.** `env`: what the list so far was
/// made for. As long as the links leave some session, `env` is what the run will hold, and it stays
/// that.
pub(in crate::execution_state) proof fn lemma_want<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    env: Env,
    vs: Seq<LeafValue>,
    i: int,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
    open: RuleLeaves,
) -> (r: (RunLeafValues, spec_fn(int) -> Depth))
    requires
        c.known::<O>(),
        c.batched_request_matches::<O>(i, request, asked),
        open.wf(R::links(c.rule.words())) && open.graph() == c.w.d.reference_graph,
        values_given(vs, env),
        rises_to(vs, request.first as int),
        forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            c.leaves(b, o) ==> env == c.env_of::<O>(b),
    ensures
        r.0.cx == c.w.sem.codecs,
        values_given(vs, r.0.env),
        batched_request_due::<O, R>(c.rule, open, asked, request, r.0, r.1),
        forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            c.leaves(b, o) ==> r.0.env == c.env_of::<O>(b),
        // What the environment had for the steps before those of the batched request stays.
        forall|id: ValueId|
            id.step.0 < request.first && #[trigger] env.contains_key(id) ==> r.0.env.contains_key(
                id,
            ) && r.0.env[id] == env[id],
{
    if c.some_left() {
        let (b, o) = choose|b: Lineage, o: Ragged<StepHandle>| c.leaves(b, o);
        let at = lemma_run_want::<O, R>(c, b, o, i, request, asked, open);
        (RunLeafValues { cx: c.w.sem.codecs, env }, at)
    } else {
        lemma_free_want::<O, R>(c, env, vs, i, request, asked, open);
        (
            RunLeafValues {
                cx: c.w.sem.codecs,
                env: free_env::<O, R>(c.rule, c.w.sem.codecs, env, request, asked),
            },
            free_place(request),
        )
    }
}

/// **The environment for which the list is made at first**: what the run will hold, if the links
/// leave a session. All sessions that they may leave agree on it.
pub(in crate::execution_state) proof fn lemma_first_env<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
) -> (env: Env)
    requires
        c.known::<O>(),
    ensures
        forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            c.leaves(b, o) ==> env == c.env_of::<O>(b),
{
    if c.some_left() {
        let (b, o) = choose|b: Lineage, o: Ragged<StepHandle>| c.leaves(b, o);
        assert forall|b2: Lineage, o2: Ragged<StepHandle>| #[trigger]
            c.leaves(b2, o2) implies c.env_of::<O>(b) == c.env_of::<O>(b2) by {
            let links = links_of(c.requests);
            assert forall|k: int|
                0 <= k < links.len() implies coral_runtime_session_tables::lineage::shape_ok(
                c.a.schema(),
                #[trigger] links[k],
            ) && c.a.live_ok(links[k]) by {
                reveal(parts_linkable_in_order);
                assert(links[k] == c.requests[k].link);
            }
            lemma_turn_same(c.a, links, b, o, b2, o2);
        }
        c.env_of::<O>(b)
    } else {
        arbitrary()
    }
}

// ---------------------------------------------------------------- The fed tokens
/// A search that finds a value finds the same one in a longer list.
proof fn lemma_find_more(a: Seq<LeafValue>, b: Seq<LeafValue>, id: ValueId, i: int)
    requires
        a.is_prefix_of(b),
        0 <= i,
        find_value(a, id, i) is Some,
    ensures
        find_value(b, id, i) == find_value(a, id, i),
        i <= find_value(a, id, i)->0 < a.len() && b[find_value(a, id, i)->0] == a[find_value(
            a,
            id,
            i,
        )->0],
    decreases a.len() - i,
{
    assert(a[i] == b.subrange(0, a.len() as int)[i]);
    if value_id(a[i]) != id {
        lemma_find_more(a, b, id, i + 1);
    }
}

/// One more batched request: the list `b` goes on from `a`, and has what `want` has at the first
/// step of that batched request.
pub(in crate::execution_state) proof fn lemma_fed_next<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    lists: (Seq<LeafValue>, Seq<LeafValue>),
    i: int,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
    open: RuleLeaves,
    w: (RunLeafValues, spec_fn(int) -> Depth),
)
    requires
        0 <= i < c.requests.len(),
        fed_tokens_in_env_below(
            (
                w.0.cx,
                c.a.schema().input_form,
                R::links(c.rule.words()).input_node,
                c.a.schema().filler(),
            ),
            c.requests,
            c.xs,
            values_env(lists.0),
            i,
        ),
        lists.0.is_prefix_of(lists.1),
        values_given(lists.1, w.0.env),
        taken_as(c.a, c.requests[i].link, request.step_inputs@),
        request.first == c.xs[i].steps.first && request.count >= 1 && request.count == new_steps(
            c.a.schema(),
            c.requests[i].link,
        ),
        open.wf(R::links(c.rule.words())),
        batched_request_due::<O, R>(c.rule, open, asked, request, w.0, w.1),
        leaves_listed(lists.1, open, request, request.count as int),
    ensures
        fed_tokens_in_env_below(
            (
                w.0.cx,
                c.a.schema().input_form,
                R::links(c.rule.words()).input_node,
                c.a.schema().filler(),
            ),
            c.requests,
            c.xs,
            values_env(lists.1),
            i + 1,
        ),
{
    let (a, b, input) = (lists.0, lists.1, R::links(c.rule.words()).input_node);
    let form = c.a.schema().input_form;
    reveal(fed_tokens_in_env_below);
    assert forall|j: int| 0 <= j < i + 1 implies ((
    #[trigger] c.requests[j]).link.take matches LinkInputs::Fed { token_id, .. } ==> values_env(
        b,
    ).contains_pair(
        fed_leaf(c.xs[j], input),
        Outcome::Ok(row_at(form, fed_bytes(c.a.schema().filler(), token_id), 0).meaning(w.0.cx)->0),
    )) by {
        if let LinkInputs::Fed { token_id, .. } = c.requests[j].link.take {
            let id = fed_leaf(c.xs[j], input);
            if j < i {
                assert(values_env(a).contains_key(id));
                lemma_find_more(a, b, id, 0);
            } else {
                reveal(taken_as);
                assert(request.step_inputs@[0] == row_at(
                    form,
                    fed_bytes(c.a.schema().filler(), token_id),
                    0,
                ));
                assert(request.at(0, open.input()) == id) by {
                    reveal(RuleLeaves::wf);
                }
                assert(run_has_value(w.0, id, request.step_inputs@[0])) by {
                    reveal(batched_request_due);
                }
                assert(value_listed(b, id)) by {
                    reveal(leaves_listed);
                    reveal(step_listed);
                    assert(step_listed(b, open, request, 0, open.all().len() as int));
                }
                lemma_values_given(b, w.0.env);
                assert(values_env(b).contains_key(id));
            }
        }
    }
}

/// **The list `vs` after the first `n` batched requests**, made for `env`. It is right so far, has
/// the token of each fed one, and the values of the next may follow. As long as the links leave
/// some session, `env` is what the run will hold.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn listed<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    env: Env,
    vs: Seq<LeafValue>,
    n: int,
) -> bool {
    &&& n < c.requests.len() ==> rises_to(vs, c.xs[n].steps.first as int) || vs.len() == 0
    &&& values_given(vs, env)
    &&& forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
        c.leaves(b, o) ==> env == c.env_of::<O>(b)
    &&& fed_tokens_in_env_below(
        c.fed_at(R::links(c.rule.words())),
        c.requests,
        c.xs,
        values_env(vs),
        n,
    )
}

/// The empty list, before the first batched request.
pub(in crate::execution_state) proof fn lemma_listed_none<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
) -> (env: Env)
    requires
        c.known::<O>(),
    ensures
        listed::<O, R>(c, env, Seq::empty(), 0),
{
    let env = lemma_first_env::<O, R>(c);
    reveal(listed);
    reveal(values_given);
    reveal(fed_tokens_in_env_below);
    env
}

/// **What `push_leaves` is asked for with batched request `i`**, from the list so far.
pub(in crate::execution_state) proof fn lemma_listed_want<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    env: Env,
    vs: Seq<LeafValue>,
    i: int,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
    open: RuleLeaves,
) -> (r: (RunLeafValues, spec_fn(int) -> Depth))
    requires
        c.known::<O>(),
        c.batched_request_matches::<O>(i, request, asked),
        open.wf(R::links(c.rule.words())) && open.graph() == c.w.d.reference_graph,
        listed::<O, R>(c, env, vs, i),
    ensures
        r.0.cx == c.w.sem.codecs,
        rises_to(vs, request.first as int),
        values_given(vs, r.0.env),
        batched_request_due::<O, R>(c.rule, open, asked, request, r.0, r.1),
        forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            c.leaves(b, o) ==> r.0.env == c.env_of::<O>(b),
{
    reveal(listed);
    lemma_rises_more(vs, request.first as int, request.first as int);
    lemma_want::<O, R>(c, env, vs, i, request, asked, open)
}

/// `listed` after one more batched request.
pub(in crate::execution_state) proof fn lemma_listed_next<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    lists: (Seq<LeafValue>, Env, Seq<LeafValue>),
    i: int,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
    open: RuleLeaves,
    w: (RunLeafValues, spec_fn(int) -> Depth),
)
    requires
        c.known::<O>(),
        c.batched_request_matches::<O>(i, request, asked),
        listed::<O, R>(c, lists.1, lists.0, i),
        lists.0.is_prefix_of(lists.2),
        rises_to(lists.2, request.first + request.count),
        values_given(lists.2, w.0.env),
        taken_as(c.a, c.requests[i].link, request.step_inputs@),
        open.wf(R::links(c.rule.words())),
        w.0.cx == c.w.sem.codecs,
        batched_request_due::<O, R>(c.rule, open, asked, request, w.0, w.1),
        leaves_listed(lists.2, open, request, request.count as int),
        forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            c.leaves(b, o) ==> w.0.env == c.env_of::<O>(b),
    ensures
        listed::<O, R>(c, w.0.env, lists.2, i + 1),
{
    reveal(listed);
    assert(request.count >= 1 && request.count == new_steps(c.a.schema(), c.requests[i].link) && (i
        + 1 < c.requests.len() ==> c.xs[i + 1].steps.first == request.first + request.count)) by {
        reveal(parts_linkable_in_order);
        lemma_next_first(c.a, c.requests[i].link, c.xs[i].steps.first as int, c.xs[i].steps);
    }
    lemma_fed_next::<O, R>(c, (lists.0, lists.2), i, request, asked, open, w);
}

/// **The whole list**, for the check.
pub(in crate::execution_state) proof fn lemma_listed_all<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    env: Env,
    vs: Seq<LeafValue>,
)
    requires
        listed::<O, R>(c, env, vs, c.requests.len() as int),
    ensures
        fed_tokens_in_env_below(
            c.fed_at(R::links(c.rule.words())),
            c.requests,
            c.xs,
            values_env(vs),
            c.requests.len() as int,
        ),
        forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            c.leaves(b, o) ==> values_given(vs, c.env_of::<O>(b)),
{
    reveal(listed);
}

/// The request of batched request `i` is registered, and the rule admits what it asked.
pub(in crate::execution_state) proof fn lemma_asker_known<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    i: int,
)
    requires
        c.known::<O>() && 0 <= i < c.requests.len(),
    ensures
        c.a.requests().reqs.contains_key(c.xs[i].steps.req) && c.rule.admits_ok(c.asked(i).0),
{
    let (l, r) = (c.requests[i].link, c.xs[i].steps);
    reveal(parts_linkable_in_order);
    reveal(run_kept);
    reveal(askers_admitted);
    lemma_next_first(c.a, l, r.first as int, r);
    c.a.lemma_linked_request_known(l);
}

/// The emitter has the same question and seed for that request.
pub(in crate::execution_state) proof fn lemma_emitter_asked<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    i: int,
    m: Map<ReqId, AdmissionRecord>,
)
    requires
        c.known::<O>() && 0 <= i < c.requests.len() && reqs_admitted(m, c.a.requests()),
    ensures
        (m[c.xs[i].steps.req].input, m[c.xs[i].steps.req].resolved_seed) == c.asked(i),
{
    lemma_asker_known::<O, R>(c, i);
    reveal(reqs_admitted);
}

/// **`batched_request_matches` for batched request `i`**, from what its functions answered. What
/// its request asked is in the lineage, and is what was admitted.
pub(in crate::execution_state) proof fn lemma_batched_request_matches<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<R>,
    i: int,
    e: BatchedRequestEnds,
    request: BatchedRequestAddedSteps,
)
    requires
        c.known::<O>(),
        0 <= i < c.requests.len(),
        stages_match_link(c.a, c.requests[i].link, R::links(c.rule.words()), e),
        taken_as(c.a, c.requests[i].link, request.step_inputs@)
            && request.step_inputs.tokens_in_bounds(),
        request.first == c.xs[i].steps.first && request.count == c.xs[i].steps.count
            && request.chain_steps_before == c.xs[i].steps.previous_step_count,
        request.inner == e.inner && request.last == e.last,
    ensures
        c.batched_request_matches::<O>(i, request, c.asked(i)),
        request.fits(),
{
    let (l, r) = (c.requests[i].link, c.xs[i].steps);
    reveal(parts_linkable_in_order);
    assert(schema_links(c.a.schema()) == step_graph_links(R::links(c.rule.words()))
        && c.a.schema().input_form.codec is Int) by {
        reveal(run_kept);
        reveal(steps_ground);
    }
    lemma_next_first(c.a, l, r.first as int, r);
    lemma_asker_known::<O, R>(c, i);
    lemma_row_says(c.a, l, R::links(c.rule.words()), r, request, e);
}

} // verus!
