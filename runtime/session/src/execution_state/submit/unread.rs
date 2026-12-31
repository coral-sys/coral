//! **A token that only the GPU has, through a submission**: the batched request names a step whose
//! output the GPU holds (`left_on_gpu`), and the record's feed table was checked for the step
//! graph's parents and for the list of kept outputs as it stood before the call (`table_linked`).
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::last_picks::{kept_right, up_of_link, fed_steps_kept, fed_steps_below};
use super::super::names::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::{steps_between, Sending};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::ahead::{first_parts_linked, lemma_left_through, parts_linkable_in_order};
#[cfg(verus_keep_ghost)]
use super::block::batch_as;
use super::block::Judged;
#[cfg(verus_keep_ghost)]
use super::checks::BufferPartEntry;
use super::parts::BatchedRequestEnds;
#[cfg(verus_keep_ghost)]
use super::ready::{as_lent, ReadyInvocation};
#[cfg(verus_keep_ghost)]
use super::sent::linked_as;
#[cfg(verus_keep_ghost)]
use super::batch_tokens_match_lineage::{
    lemma_same_schema, lemma_batch_tokens_match_step_graph, lemma_no_kinds_no_tokens,
    batch_tokens_match_lineage,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_aux_inputs::no_value_read;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{lemma_next_first, link_ready, next_are};
use coral_runtime_execution::session::control::rows::{InvocationPart, BatchedRequestNumbers};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{
    in_turn, links_of, ready, steps_before_request,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{FedToken, LinkInputs};
use coral_runtime_execution::session::control::{Lineage, StepsToLink, StepSchema, StepHandle};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::feeds::{
    fed_as_linked, fed_by, none_fed, table_linked, up_step,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_build_judged;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_feed::FeedGiven;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::judged_for;
use coral_runtime_table_checks::staged_facts::record_group::CheckedStepInvocations;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::linked_steps::{lemma_linked_feed, lemma_unread_step};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, schema_links, lemma_step_graph_links, lemma_links_later, lemma_parent_prefix,
    linked_each, linked_in_turn, linked_through, new_steps,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::feed_parent;
use coral_spec::model::graph::{StepGraph, StepId};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The list of the rows, row by row
/// Batched request `i` has a place in the list, and the list says there what its link does.
proof fn lemma_row_listed(
    parts: Seq<InvocationPart<'_>>,
    xs: Seq<BatchedRequestNumbers>,
    n: int,
    i: int,
) -> (t: int)
    requires
        0 <= i < n && xs[i].steps.count >= 1,
    ensures
        0 <= t < fed_steps_below(parts, xs, n).len() && fed_steps_below(parts, xs, n)[t]
            == up_of_link(parts[i].link),
    decreases n,
{
    let before = fed_steps_below(parts, xs, n - 1);
    if i == n - 1 {
        before.len() as int
    } else {
        lemma_row_listed(parts, xs, n - 1, i)
    }
}

/// **Batch token `t` of the first `n` batched requests is new step `r.1` of batched request
/// `r.0`**, by the numbers foreseen, and the list says there what that one's link does.
proof fn lemma_row_of(
    parts: Seq<InvocationPart<'_>>,
    xs: Seq<BatchedRequestNumbers>,
    n0: int,
    n: int,
    t: int,
) -> (r: (int, int))
    requires
        0 <= n <= xs.len() && in_turn(xs, n0),
    ensures
        fed_steps_below(parts, xs, n).len() == steps_before_request(xs, n0, n),
        0 <= t < steps_before_request(xs, n0, n) ==> {
            &&& 0 <= r.0 < n && 0 <= r.1 < xs[r.0].steps.count && xs[r.0].steps.first + r.1 == n0
                + t
            &&& fed_steps_below(parts, xs, n)[t] == up_of_link(parts[r.0].link)
        },
    decreases n,
{
    if n == 0 {
        (0, 0)
    } else {
        let r = lemma_row_of(parts, xs, n0, n - 1, t);
        let c = steps_before_request(xs, n0, n - 1);
        assert(xs[n - 1].steps.first == n0 + c);
        if t < c {
            r
        } else {
            (n - 1, t - c)
        }
    }
}

/// The same of the batched requests that may come after `a`. `in_turn` is not shown outside this
/// lemma: it says where a batched request starts by the one before it, and a solver that has it
/// unfolds it without end.
proof fn lemma_batched_request_coming(
    a: Lineage,
    parts: Seq<InvocationPart<'_>>,
    xs: Seq<BatchedRequestNumbers>,
    t: int,
) -> (r: (int, int))
    requires
        parts_linkable_in_order(a, parts, xs),
    ensures
        xs.len() == parts.len() && steps_before_request(
            xs,
            a.step_graph().steps.len() as int,
            xs.len() as int,
        ) >= 0,
        0 <= t < steps_before_request(xs, a.step_graph().steps.len() as int, xs.len() as int) ==> {
            &&& 0 <= r.0 < parts.len() && 0 <= r.1 < xs[r.0].steps.count && xs[r.0].steps.first
                + r.1 == a.step_graph().steps.len() + t
            &&& t < fed_steps_below(parts, xs, parts.len() as int).len() && fed_steps_below(
                parts,
                xs,
                parts.len() as int,
            )[t] == up_of_link(parts[r.0].link)
        },
{
    reveal(parts_linkable_in_order);
    lemma_row_of(parts, xs, a.step_graph().steps.len() as int, xs.len() as int, t)
}

// ---------------------------------------------------------------- One token row
/// **What the feed edge gives new step `j` of link `l`**, in the session right after the link: the
/// step whose output the link takes in on the GPU, if it does.
proof fn lemma_step_fed(
    old: Lineage,
    new: Lineage,
    l: StepsToLink<'_>,
    o: Seq<StepHandle>,
    lk: LinksV,
    j: int,
)
    requires
        old.inv() && link_ready(old, l) && new.linked(old, l, o),
        schema_links(old.schema()) == step_graph_links(lk),
        0 <= j < new_steps(old.schema(), l),
    ensures
        feed_parent(new.step_graph(), lk, StepId((old.step_graph().steps.len() + j) as nat))
            == match up_of_link(l) {
            Some(n) => Some(StepId(n as nat)),
            None => None,
        },
{
    lemma_linked_feed(old, new, l, o, lk, j);
    if let LinkInputs::Fed { token_id: FedToken::FromStep(n), .. } = l.take {
        lemma_unread_step(old, l, n);
    }
}

/// The names proof reads the feed edge off the schema, lineage off the rule's links: one edge.
proof fn lemma_one_feed_edge(d: StepGraph, g: StepSchema, lk: LinksV, s: StepId)
    requires
        schema_links(g) == step_graph_links(lk),
    ensures
        fed_by(d, g, s) == feed_parent(d, lk, s),
{
    reveal(schema_links);
    lemma_step_graph_links(lk);
}

/// **The list has for batch token `t` of the record the parent that its step got on the feed
/// edge**, once all batched requests are linked. `a`: the lineage before, `b`: after.
proof fn lemma_token_fed(
    a: Lineage,
    parts: Seq<InvocationPart<'_>>,
    xs: Seq<BatchedRequestNumbers>,
    b: Lineage,
    o: Ragged<StepHandle>,
    lk: LinksV,
    t: int,
)
    requires
        parts_linkable_in_order(a, parts, xs),
        linked_in_turn(a, links_of(parts), b, o),
        schema_links(a.schema()) == step_graph_links(lk),
        0 <= t < steps_before_request(xs, a.step_graph().steps.len() as int, xs.len() as int),
    ensures
        up_step(fed_steps_below(parts, xs, parts.len() as int), t) == fed_by(
            b.step_graph(),
            b.schema(),
            StepId((a.step_graph().steps.len() + t) as nat),
        ),
{
    let (n0, n, links) = (a.step_graph().steps.len() as int, parts.len() as int, links_of(parts));
    let (i, j) = lemma_batched_request_coming(a, parts, xs, t);
    let (l, s) = (parts[i].link, StepId((n0 + t) as nat));
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert(linked_through(ls, a, links, b, o)) by {
        reveal(linked_in_turn);
    }
    assert(linked_each(ls, links, o) && ls[0] == a && ls[n] == b) by {
        reveal(linked_through);
        reveal(linked_each);
    }
    assert(links[i] == l);
    let (old, new) = (ls[i], ls[i + 1]);
    assert(old.inv() && new.linked(old, links[i], o@[i])) by {
        reveal(linked_each);
    }
    lemma_left_through(a, ls, parts, xs, o, i);
    assert(link_ready(old, l) && next_are(old, l, xs[i].steps.first as int, xs[i].steps)
        && old.schema() == a.schema() && old.step_graph().steps.len() == xs[i].steps.first) by {
        reveal(first_parts_linked);
    }
    lemma_next_first(old, l, xs[i].steps.first as int, xs[i].steps);
    lemma_step_fed(old, new, l, o@[i], lk, j);
    Lineage::lemma_linked_len(old, new, l, o@[i]);
    // The links after it leave the step as it is.
    lemma_links_later(ls, a, links, b, o, 0, n);
    lemma_links_later(ls, a, links, b, o, i + 1, n);
    assert forall|k: int| 0 <= k < new.step_graph().steps.len() implies b.step_graph().steps[k]
        == new.step_graph().steps[k] by {
        assert(b.step_graph().steps.subrange(0, new.step_graph().steps.len() as int)[k]
            == b.step_graph().steps[k]);
    }
    if let Some(f) = lk.feed {
        lemma_parent_prefix(new.step_graph(), b.step_graph(), s, f.edge);
    }
    lemma_one_feed_edge(b.step_graph(), b.schema(), lk, s);
}

// ---------------------------------------------------------------- The session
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
    /// Where the batched request `x` names a step whose output only the GPU has, its link `l` says
    /// so too, and may take that token.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn unread_named(
        &self,
        x: NamedBatchedRequest,
        l: StepsToLink<'_>,
    ) -> bool {
        x.take is FromStep ==> self.links_as(x, l) && self.handle.gpu_feed_ok(l)
    }

    /// **Each such batched request feeds an output that the GPU holds, and may** (`feeds_unread`),
    /// once the record's feed table was made (`feed_right`): `feed_rows` refused every other.
    pub(in crate::execution_state) proof fn lemma_left_on_gpu(
        &self,
        plan: usize,
        requests: Seq<NamedBatchedRequest>,
        parts: Seq<InvocationPart<'_>>,
        xs: Seq<BatchedRequestNumbers>,
        j: Judged,
    )
        requires
            self.holds() && self.feed_right(plan, parts, xs, j),
            requests.len() == parts.len() && xs.len() == parts.len(),
            forall|i: int|
                0 <= i < requests.len() ==> self.unread_named(
                    #[trigger] requests[i],
                    parts[i].link,
                ),
            // A link adds a step at least.
            forall|i: int| 0 <= i < xs.len() ==> (#[trigger] xs[i]).steps.count >= 1,
        ensures
            forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] requests[i]).take is FromStep
                    ==> self.feeds_unread(requests[i]),
    {
        let (ups, prev) = (fed_steps_below(parts, xs, parts.len() as int), self.last_picks.steps());
        self.lemma_kept_is_now();
        self.last_picks.lemma_named();
        reveal(ExecutionState::feed_right);
        reveal(ExecutionState::gpu_parent_steps_valid);
        assert forall|i: int| 0 <= i < requests.len() implies ((
        #[trigger] requests[i]).take is FromStep ==> self.feeds_unread(requests[i])) by {
            if let InputSource::FromStep { parent } = requests[i].take {
                assert(self.unread_named(requests[i], parts[i].link));
                let n = up_of_link(parts[i].link)->0;
                assert(xs[i].steps.count >= 1);
                let t = lemma_row_listed(parts, xs, parts.len() as int, i);
                assert(prev.contains(n)) by {
                    reveal(fed_steps_kept);
                    assert(ups[t] == Some(n));
                }
                let e = choose|e: int| 0 <= e < prev.len() && prev[e] == n;
                assert(self.kept_now()[e] == StepId(n as nat));
            }
        }
    }

    /// The session's own list is the one that its records left.
    proof fn lemma_kept_is_now(&self)
        requires
            self.holds(),
        ensures
            self.last_picks.named() == self.kept_now(),
    {
        assert(kept_right(
            self.last_picks,
            self.kinds@,
            self.path.view().lists.2,
            self.path.view().opened.0.spec_plans(),
        )) by {
            reveal(ExecutionState::state_holds);
        }
        reveal(kept_right);
    }

    /// **A record of a plan with a feed table was checked for its batched requests' own list and
    /// the session's**, and its steps are the ones after the last.
    proof fn lemma_feed_judged(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        made: (Seq<BatchedRequestNumbers>, Seq<BatchedRequestEnds>),
        one: Option<&BufferPartEntry>,
        c: CheckedStepInvocations,
        j: Judged,
    )
        requires
            self.judged_right(plan, parts, made, one, c, j) && self.feed_right(
                plan,
                parts,
                made.0,
                j,
            ),
        ensures
            c.record().made().feed is Some ==> c.record().made().fed == Some(
                FeedGiven {
                    ups: fed_steps_below(parts, made.0, parts.len() as int),
                    prev: self.last_picks.steps(),
                },
            ),
            c.record().made().feed is None ==> forall|i: int|
                0 <= i < parts.len() ==> up_of_link((#[trigger] parts[i]).link) is None,
            batch_tokens_match_lineage(
                self.handle.steps(),
                parts,
                made.0,
                c.record().made().token_aux_inputs,
            ),
            match c.record().made().batch {
                Some(bt) => batch_as(self.handle.steps(), parts, made.0, made.1, bt),
                None => no_value_read(c.record().made().token_aux_inputs),
            },
            ({
                let n = self.handle.steps().step_graph().steps.len();
                j.g.keys.steps() == steps_between(
                    n,
                    (n + steps_before_request(made.0, n as int, made.0.len() as int)) as nat,
                )
            }),
    {
        let p = self.path.view();
        reveal(ExecutionState::judged_right);
        lemma_build_judged((p, p), (self.path.table(), self.path.table()), j.g, c);
        reveal(judged_for);
        reveal(ExecutionState::feed_right);
        reveal(ExecutionState::gpu_parent_steps_valid);
    }

    /// What the session knows of its engine before the links: the batched requests may come, and
    /// the rule's links are the graph's.
    proof fn lemma_batched_requests_may_come(
        &self,
        old: Self,
        w: Served,
        v: ReadyInvocation<'_, '_>,
    )
        requires
            self.can_send(old, w, v),
        ensures
            old.holds() && parts_linkable_in_order(old.handle.steps(), v.parts@, v.x.requests@),
            schema_links(old.handle.steps().schema()) == step_graph_links(old.links()),
            old.judged_right(
                v.plan,
                v.parts@,
                (v.x.requests@, v.ends@),
                as_lent(v.one),
                v.c,
                v.judged@,
            ),
            old.feed_right(v.plan, v.parts@, v.x.requests@, v.judged@),
    {
        reveal(ExecutionState::can_send);
        old.lemma_engine_known();
        lemma_ready_come(old.handle, v.parts@, *v.x);
    }

    /// What the session keeps of its engine: its steps are a sound lineage, and the rule's links
    /// are the graph's.
    proof fn lemma_engine_known(&self)
        requires
            self.holds(),
        ensures
            self.handle.steps().inv() && schema_links(self.handle.steps().schema())
                == step_graph_links(self.links()),
    {
        let startup = self.path.startup();
        assert(engine_right(
            self.handle,
            self.policy,
            startup.step_rule(),
            startup.opened_from().row_shape,
            self.ran(),
        )) by {
            reveal(ExecutionState::state_holds);
        }
        reveal(engine_right);
        self.handle.lemma_steps();
    }
}

/// The batched requests of a record that is ready may come, one after the other.
proof fn lemma_ready_come<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart<'_>>,
    x: ResolvedBatchedRequests,
)
    requires
        h.steps().inv() && ready(h, parts, x),
    ensures
        parts_linkable_in_order(h.steps(), parts, x.requests@),
{
    reveal(parts_linkable_in_order);
}

/// **The feed table of the token record says what the step graph says**, once its batched requests
/// are linked: batch token `t` has the parent that its step got on the feed edge, and entry `i` is
/// the step of the output that the GPU held. On a plan without a feed table no step has such a
/// parent.
pub(in crate::execution_state) proof fn lemma_feed_linked<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    mid: ExecutionState<'a, P, L, R, F, B, K, W>,
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    v: ReadyInvocation<'_, '_>,
    s: Sending<'t, L::Ops, R>,
)
    requires
        mid.can_send(was, w, v),
        linked_as(was, v, s),
    ensures
        table_linked(
            s.linked.steps().step_graph(),
            s.linked.steps().schema(),
            s.at.steps@.steps,
            was.kept_now(),
            s.c.record().made(),
        ),
        s.linked.steps().schema().values@.len() == 0 ==> s.c.record().made().token_aux_inputs.len()
            == 0,
{
    let (parts, xs, j) = (v.parts@, v.x.requests@, v.judged@);
    let (a, b, lk, made) = (was.handle.steps(), s.linked.steps(), was.links(), s.c.record().made());
    let (n0, steps) = (a.step_graph().steps.len(), s.at.steps@.steps);
    mid.lemma_batched_requests_may_come(was, w, v);
    was.lemma_feed_judged(v.plan, parts, (xs, v.ends@), as_lent(v.one), v.c, j);
    assert(s.c == v.c && steps == j.g.keys.steps() && linked_in_turn(
        a,
        links_of(parts),
        b,
        s.tokens,
    ) && b.inv()) by {
        reveal(linked_as);
        s.linked.lemma_steps();
    }
    lemma_same_schema(a, links_of(parts), b, s.tokens);
    lemma_batched_request_coming(a, parts, xs, 0);
    if made.feed is Some {
        let f = made.fed->0;
        was.lemma_kept_is_now();
        was.last_picks.lemma_named();
        assert(f.prev.map_values(|q: usize| StepId(q as nat)) =~= was.kept_now());
        assert forall|t: int| 0 <= t < steps.len() implies #[trigger] up_step(f.ups, t) == fed_by(
            b.step_graph(),
            b.schema(),
            steps[t],
        ) by {
            assert(steps[t] == StepId((n0 + t) as nat));
            lemma_token_fed(a, parts, xs, b, s.tokens, lk, t);
        }
        reveal(fed_as_linked);
    } else {
        assert forall|t: int| 0 <= t < steps.len() implies fed_by(
            b.step_graph(),
            b.schema(),
            #[trigger] steps[t],
        ) is None by {
            assert(steps[t] == StepId((n0 + t) as nat));
            lemma_token_fed(a, parts, xs, b, s.tokens, lk, t);
            let r = lemma_batched_request_coming(a, parts, xs, t);
            assert(up_of_link(parts[r.0].link) is None);
        }
        reveal(none_fed);
    }
    if b.schema().values@.len() > 0 {
        lemma_batch_tokens_match_step_graph(a, parts, xs, b, s.tokens, steps, made);
    } else {
        lemma_no_kinds_no_tokens(a, parts, xs, b, s.tokens, made.token_aux_inputs);
    }
}

} // verus!
