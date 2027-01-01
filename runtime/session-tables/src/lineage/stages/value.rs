//! **A step that holds a value keeps what lineage keeps of the stages** ([`step_stages_ok`]): it is
//! of its kind's stage, follows the load step alone, and is the last of its own group.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::super::keys::*;
use super::super::requests::value_pushed::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::group_whole;
use vstd::prelude::*;

verus! {

/// The step that holds a value of kind `k`, as step number `n` of the run.
pub(in crate::lineage) open spec fn value_step_of(g: StepSchema, k: int, n: nat) -> Step {
    Step {
        stage: StageId(g.values@[k].stage as nat),
        parents: IMap::empty().insert(EdgeId(g.load_edge as nat), StepId(0)),
        last: StepId(n),
    }
}

/// The parents of a step that holds a value: the load step on the load edge, which is none of the
/// schema's edges, and none on any other edge.
pub(in crate::lineage) proof fn lemma_value_parent(
    d: StepGraph,
    g: StepSchema,
    k: int,
    s: StepId,
    e: EdgeId,
)
    requires
        d.steps.len() >= 1,
    ensures
        s.0 < d.steps.len() ==> parent(step_graph_push(d, value_step_of(g, k, d.steps.len())), s, e)
            == parent(d, s, e),
        s.0 == d.steps.len() ==> parent(
            step_graph_push(d, value_step_of(g, k, d.steps.len())),
            s,
            e,
        ) == if e == EdgeId(g.load_edge as nat) {
            Some(StepId(0))
        } else {
            None
        },
{
}

/// [`steps_follow`] stays true with one more step that holds a value, for a rule whose schema is
/// `g`.
proof fn lemma_value_follows(d: StepGraph, g: StepSchema, k: int, l: LinksV)
    requires
        steps_follow(d, l) && links_of(g, l) && step_graph_wf(d),
        0 <= k < g.values@.len(),
        d.steps.len() >= 1 && d.steps[0].stage == StageId(g.load_stage as nat),
    ensures
        steps_follow(step_graph_push(d, value_step_of(g, k, d.steps.len())), l),
{
    let n = d.steps.len();
    let d2 = step_graph_push(d, value_step_of(g, k, n));
    reveal(steps_follow);
    assert(l.load_edge == EdgeId(g.load_edge as nat) && l.load_stage == StageId(g.load_stage as nat)
        && value_stage(l, d2.steps[n as int].stage)) by {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(l);
        assert(value_links(l) == g.links());
        assert(value_links(l).len() == l.aux_input_kinds.len());
        assert(g.links()[k] == g.values@[k].link());
        assert(value_links(l)[k].stage == l.aux_input_kinds[k].stage);
    }
    assert forall|s: int| 0 <= s < d2.steps.len() implies (#[trigger] d2.steps[s]).stage
        == l.load_stage || rule_stage(l, d2.steps[s].stage) || value_stage(
        l,
        d2.steps[s].stage,
    ) by {
        if s < n {
            assert(d2.steps[s] == d.steps[s]);
        }
    }
    assert forall|s: StepId, e: EdgeId| s.0 < d2.steps.len() implies (#[trigger] parent(
        d2,
        s,
        e,
    ) matches Some(p) ==> if e == l.load_edge {
        d2.steps[p.0 as int].stage == l.load_stage
    } else {
        follows(l, d2.steps[s.0 as int].stage, e, d2.steps[p.0 as int].stage)
    }) by {
        lemma_value_parent(d, g, k, s, e);
        if s.0 < n {
            assert(d2.steps[s.0 as int] == d.steps[s.0 as int]);
            if let Some(p) = parent(d, s, e) {
                assert(d2.steps[p.0 as int] == d.steps[p.0 as int]);
            }
        }
    }
    assert forall|s: int|
        0 <= s < d2.steps.len() && (#[trigger] d2.steps[s]).last.0
            < d2.steps.len() implies d2.steps[d2.steps[s].last.0 as int].stage
        == d2.steps[s].stage by {
        if s < n {
            assert(d2.steps[s] == d.steps[s]);
            assert(d.steps[s].last.0 < n) by {
                reveal(group_whole);
                assert(group_whole(d, StepId(s as nat)));
            }
            assert(d2.steps[d.steps[s].last.0 as int] == d.steps[d.steps[s].last.0 as int]);
        }
    }
}

/// [`step_stages_ok`] with one more step, which holds the value `v` of kind `k`.
pub(in crate::lineage) proof fn lemma_stages_value(
    d: StepGraph,
    g: StepSchema,
    t: LineageLog,
    k: int,
    v: HeldValue,
)
    requires
        step_stages_ok(d, g, t),
        schema_ok(g) && step_graph_wf(d) && load_ok(d, g),
        t.steps.len() == d.steps.len(),
        0 <= k < g.values@.len(),
    ensures
        step_stages_ok(
            step_graph_push(d, value_step_of(g, k, d.steps.len())),
            g,
            value_pushed(t, v),
        ),
{
    let n = d.steps.len();
    let (d2, t2) = (step_graph_push(d, value_step_of(g, k, n)), value_pushed(t, v));
    reveal(step_stages_ok);
    assert forall|s: StepId| s.0 < n implies #[trigger] line(t2.steps, s) == line(t.steps, s)
        && d2.steps[s.0 as int] == d.steps[s.0 as int] by {}
    assert(line(t2.steps, StepId(n)).req is None);
    assert(non_client_steps_give_output(d2, g, t2)) by {
        reveal(non_client_steps_give_output);
    }
    assert(rounds_begin(d2, g, t2)) by {
        reveal(rounds_begin);
        let (across, within, input) = (
            edge(g, g.rule.across as int),
            edge(g, g.rule.within as int),
            edge(g, g.input as int),
        );
        assert forall|s: StepId|
            !g.rule.input_first && s.0 < d2.steps.len() && (#[trigger] line(
                t2.steps,
                s,
            )).req is Some && line(t2.steps, s).token is None && parent(d2, s, across) is None
                && parent(d2, s, within) is None implies parent(d2, s, input) is Some
            && d2.steps[s.0 as int].stage == StageId(g.rule.first_stage as nat) by {
            assert(s.0 != n);
            lemma_value_parent(d, g, k, s, across);
            lemma_value_parent(d, g, k, s, within);
            lemma_value_parent(d, g, k, s, input);
        }
    }
    assert(fillers_given(d2, g, t2)) by {
        reveal(fillers_given);
        reveal(schema_links);
        let l = schema_links(g);
        assert forall|s: StepId| #[trigger] step_graph_feed_parent(d2, l, s) is Some implies line(
            t2.steps,
            s,
        ).fed && line(t2.steps, s).token is Some && fed_from_own_step(d2, g, t2, s) by {
            let f = g.rule.feed->0;
            assert(l.feed == Some(edge(g, f.at as int)));
            assert(g.edges@[f.at as int].id != g.load_edge);
            lemma_value_parent(d, g, k, s, edge(g, f.at as int));
            assert(step_graph_feed_parent(d, l, s) is Some);
            assert(fed_from_own_step(d, g, t, s));
            lemma_value_parent(d, g, k, s, l.input_edge);
            let p = step_graph_feed_parent(d, l, s)->0;
            assert(t2.steps[p.0 as int] == t.steps[p.0 as int]);
        }
    }
    assert forall|l: LinksV| #[trigger] links_of(g, l) implies steps_follow(d2, l) by {
        lemma_value_follows(d, g, k, l);
    }
}

} // verus!
