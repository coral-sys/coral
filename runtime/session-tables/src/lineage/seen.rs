//! **The step graph as the host has read it** ([`seen_step_graph`]): the run's step graph, but a
//! step whose token the host has read since then has no parent on the feed edge. Lineage keeps its
//! facts about steps for this graph, so a step that took its token on the GPU counts, once the
//! token was read, as one that the host fed with it. While no token was learned it is the run's own
//! graph.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::requests::step_graph::*;
use super::requests::learned::*;
use super::requests::*;
use super::*;
use vstd::prelude::*;

verus! {

/// The step graph `d` in which the steps `learned` have no parent on the feed edge.
#[verifier::opaque]
pub open spec fn seen_step_graph(
    d: StepGraph,
    l: StepGraphLinks,
    learned: Set<StepId>,
) -> StepGraph {
    StepGraph {
        steps: Seq::new(
            d.steps.len(),
            |i: int|
                if l.feed is Some && learned.contains(StepId(i as nat)) {
                    Step { parents: d.steps[i].parents.remove(l.feed->0), ..d.steps[i] }
                } else {
                    d.steps[i]
                },
        ),
        ..d
    }
}

/// What [`seen_step_graph`] changes: the feed parent of the steps whose token was learned.
pub proof fn lemma_seen(d: StepGraph, l: StepGraphLinks, learned: Set<StepId>)
    ensures
        ({
            let d2 = seen_step_graph(d, l, learned);
            &&& d2.steps.len() == d.steps.len() && d2.group == d.group
            &&& forall|x: int|
                0 <= x < d.steps.len() ==> (#[trigger] d2.steps[x]).stage == d.steps[x].stage
                    && d2.steps[x].last == d.steps[x].last
            &&& forall|x: StepId, e: EdgeId| #[trigger]
                parent(d2, x, e) == if learned.contains(x) && l.feed == Some(e) {
                    None
                } else {
                    parent(d, x, e)
                }
        }),
{
    reveal(seen_step_graph);
    assert forall|x: StepId, e: EdgeId| #[trigger]
        parent(seen_step_graph(d, l, learned), x, e) == if learned.contains(x) && l.feed == Some(
            e,
        ) {
            None
        } else {
            parent(d, x, e)
        } by {
        if x.0 < d.steps.len() {
            assert(StepId(x.0 as int as nat) == x);
        }
    }
}

/// While no token was learned, and on a graph without a feed edge, it is the run's graph.
pub proof fn lemma_seen_none(d: StepGraph, l: StepGraphLinks, learned: Set<StepId>)
    requires
        learned == Set::<StepId>::empty() || l.feed is None,
    ensures
        seen_step_graph(d, l, learned) == d,
{
    reveal(seen_step_graph);
    assert(seen_step_graph(d, l, learned).steps =~= d.steps);
}

/// One more learned step loses its feed parent.
pub proof fn lemma_seen_insert(d: StepGraph, l: StepGraphLinks, learned: Set<StepId>, s: StepId)
    requires
        s.0 < d.steps.len(),
        !learned.contains(s),
    ensures
        seen_step_graph(d, l, learned.insert(s)) == without_edge(
            seen_step_graph(d, l, learned),
            l,
            s,
        ),
{
    reveal(seen_step_graph);
    reveal(without_edge);
    let (a, b) = (
        seen_step_graph(d, l, learned.insert(s)),
        without_edge(seen_step_graph(d, l, learned), l, s),
    );
    assert forall|i: int| 0 <= i < d.steps.len() implies a.steps[i] == b.steps[i] by {
        if i != s.0 {
            assert(StepId(i as nat) != s);
        }
    }
    assert(a.steps =~= b.steps);
}

/// Steps appended to the run are appended to the seen graph.
pub(super) proof fn lemma_seen_grown(
    d: StepGraph,
    d2: StepGraph,
    l: StepGraphLinks,
    learned: Set<StepId>,
)
    requires
        d.steps.is_prefix_of(d2.steps),
    ensures
        seen_step_graph(d, l, learned).steps.is_prefix_of(seen_step_graph(d2, l, learned).steps),
{
    reveal(seen_step_graph);
    let (a, b) = (seen_step_graph(d, l, learned), seen_step_graph(d2, l, learned));
    assert forall|i: int| 0 <= i < a.steps.len() implies a.steps[i] == b.steps[i] by {
        assert(d.steps[i] == d2.steps[i]);
    }
    assert(a.steps =~= b.steps.subrange(0, a.steps.len() as int));
}

/// The learned steps are among the first `n`.
#[verifier::opaque]
pub(super) open spec fn learned_below(learned: Set<StepId>, n: nat) -> bool {
    forall|s: StepId| #[trigger] learned.contains(s) ==> s.0 < n
}

/// The learned steps stay below the number of steps when steps are added.
pub(super) proof fn lemma_learned_grown(learned: Set<StepId>, n: nat, n2: nat)
    requires
        learned_below(learned, n),
        n <= n2,
    ensures
        learned_below(learned, n2),
{
    reveal(learned_below);
}

/// Step `s` keeps `step_ok` from one graph to another that has the same stages and in which `s` has
/// the same parents.
pub(super) proof fn lemma_step_same(
    d: StepGraph,
    d2: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
)
    requires
        step_ok(d, l, t, s),
        d.steps.len() == d2.steps.len(),
        s.0 < d.steps.len(),
        forall|x: int|
            0 <= x < d.steps.len() ==> (#[trigger] d2.steps[x]).stage == d.steps[x].stage,
        forall|e: EdgeId| #[trigger] parent(d2, s, e) == parent(d, s, e),
    ensures
        step_ok(d2, l, t, s),
{
    reveal(step_ok);
    reveal(step_parents_ok);
    reveal(q_parents_ok);
    reveal(known_input_tokens_ok);
    assert forall|p: StepId| is_load_step_in_log(d, l, t, p) implies #[trigger] is_load_step_in_log(
        d2,
        l,
        t,
        p,
    ) by {}
    if step_parents_ok(d, l, t, s) {
        assert forall|e: EdgeId| (#[trigger] parent(d2, s, e)) is Some implies parent(
            d2,
            s,
            l.input_edge,
        ) == parent(d2, s, e) || e == l.load_edge && is_load_step_in_log(
            d2,
            l,
            t,
            parent(d2, s, e)->0,
        ) || holds_value_for_edge(l, t, e, parent(d2, s, e)->0) by {
            assert(parent(d, s, e) == parent(d2, s, e));
        }
        assert(step_parents_ok(d2, l, t, s));
    }
    let q = line(t.steps, s).req->0;
    if q_parents_ok(d, l, t, q, s) {
        assert forall|e: EdgeId| (#[trigger] parent(d2, s, e)) is Some implies q_parent_ok(
            d2,
            l,
            t,
            q,
            e,
            parent(d2, s, e)->0,
        ) by {
            assert(parent(d, s, e) == parent(d2, s, e));
            assert(q_parent_ok(d, l, t, q, e, parent(d, s, e)->0));
        }
        assert(q_parents_ok(d2, l, t, q, s));
    }
}

impl Lineage {
    /// The step graph as the host has read it.
    // verus-lint: allow(no-new-open-spec): a name for one application of `seen_step_graph`
    pub open spec fn seen(&self) -> StepGraph {
        seen_step_graph(self.step_graph(), schema_links(self.schema()), self.learned())
    }

    /// The seen graph after `l`. The new steps are not in `learned`.
    pub(super) open spec fn seen_after(&self, l: StepsToLink) -> StepGraph {
        seen_step_graph(self.step_graph_after(l), schema_links(self.schema()), self.learned())
    }

    /// **What lineage keeps of its steps**, all of it of the seen graph: every step meets
    /// `step_ok`, the load step's line holds no input token, every other line names a request or
    /// holds a value, and every registered request has an id below the next one. The run's graph
    /// has as many steps, of the same stages.
    pub(super) proof fn lemma_kept(&self)
        requires
            self.inv(),
        ensures
            steps_ok(self.seen(), schema_links(self.schema()), self.known_requests()),
            self.seen().steps.len() == self.step_graph().steps.len(),
            forall|x: int|
                0 <= x < self.step_graph().steps.len() ==> (#[trigger] self.seen().steps[x]).stage
                    == self.step_graph().steps[x].stage,
            self.known_requests().steps.len() > 0 && self.known_requests().steps[0].token is None,
            forall|i: int|
                1 <= i < self.known_requests().steps.len() ==> (
                #[trigger] self.known_requests().steps[i]).req is Some
                    || self.known_requests().steps[i].value is Some,
            forall|q: ReqId| #[trigger]
                self.known_requests().reqs.contains_key(q) ==> q.0 < self.next_req(),
            last_input_is_first_output(self.step_graph(), self.schema(), self.known_requests()),
    {
        lemma_seen(self.step_graph(), schema_links(self.schema()), self.learned());
        lemma_steps_kept_parts(self.seen(), self.schema(), self.known_requests(), self.next_req());
        lemma_last_first_same(self.seen(), self.step_graph(), self.schema(), self.known_requests());
    }

    /// The record is right for the seen graph too: the input edge is not the feed edge.
    pub proof fn lemma_seen_requests(&self)
        requires
            self.inv(),
        ensures
            requests_ok(self.known_requests(), self.seen(), schema_links(self.schema()).input_edge),
            schema_links(self.schema()).feed != Some(schema_links(self.schema()).input_edge),
    {
        let e = schema_links(self.schema()).input_edge;
        self.lemma_input_not_feed();
        self.lemma_input_edge_at();
        lemma_record_reqs_ok(self.slots@, self.known_requests@, self.step_graph@, self.schema);
        lemma_seen(self.step_graph(), schema_links(self.schema()), self.learned());
        lemma_requests_same(self.known_requests(), self.step_graph(), self.seen(), e);
    }

    /// The feed edge is not the input edge.
    pub(super) proof fn lemma_input_not_feed(&self)
        requires
            self.inv(),
        ensures
            schema_links(self.schema()).feed != Some(schema_links(self.schema()).input_edge),
    {
        reveal(schema_links);
        let g = self.schema();
        if let Some(f) = g.rule.feed {
            assert(g.edges@[f.at as int].id != g.edges@[g.input as int].id);
        }
    }

    /// While no token was learned the seen graph is the run's.
    pub proof fn lemma_unlearned(&self)
        requires
            self.learned() == Set::<StepId>::empty(),
        ensures
            self.seen() == self.step_graph(),
    {
        lemma_seen_none(self.step_graph(), schema_links(self.schema()), self.learned());
    }
}

} // verus!
