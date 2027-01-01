//! **What a submission shows of the requests**: how the two lineages relate
//! (`lemma_submit_ground`), what the run took in (`lemma_submit_settled`), and which requests begin
//! (`lemma_submit_begun`). The statements are in `steps`.
//!
//! The third needs one fact about the links: if they add a request's first output step, that step
//! is the last one of a link (`lemma_new_first`). So the session, which looks at the last step of
//! each link, misses no request that begins.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::clients::lemma_submit_admitted;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::all_runs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::reqs_admitted;
use coral_runtime_execution::session::control::{StepsToLink, StepHandle};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::{
    askers_admitted, leaf_value_rules, leaf_ground, lemma_values_mean, values_mean,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_submit_listed;
use coral_runtime_execution::session::path::calls::TokenInvocationTarget;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::submit_gives;
use coral_runtime_execution::session::path::view::{PathTables, PathView};
use coral_runtime_execution::session::path::PathFault;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{
    entry_next, first_lines, first_out_from, has_first, is_first_out, lemma_first_out_from,
    lemma_table_drawn, table_next, table_right, table_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{
    inputs_below, lemma_ran, settled, steps_ground, steps_right,
};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::staged_facts::record_group::CheckedStepInvocations;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::linked_steps::{lemma_linked_step, lemma_row_stage};
use coral_runtime_session_tables::lineage::{Lineage, LineageLog};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, first_out_ok, schema_links, lemma_step_graph_links, line, new_steps,
    lemma_fact_through, lemma_linked_in_turn, lemma_links_of, lemma_prefix_trans, linked_each,
    linked_in_turn, linked_through, links_of, record_below, last_ok, reqs_same, step_owners_ok,
    shape_ok,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, links_ok, stages_ok};
use coral_spec::serving::request::{ReqId, RequestMap};
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::model::graph::{EdgeId, OperatorGraph, StageId, StepGraph, StepId};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The links, one after another
/// Link `l` may be made in `m`.
spec fn may_link(m: Lineage, l: StepsToLink) -> bool {
    shape_ok(m.schema(), l) && m.live_ok(l) && m.inputs_continue_request(l) && m.parents_ok(l)
}

/// No two of the links take in the last input token of the same request.
spec fn last_once(a: Lineage, links: Seq<StepsToLink>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < links.len() && a.completed_input_request(#[trigger] links[i]) is Some
            ==> a.completed_input_request(links[i]) != a.completed_input_request(
            #[trigger] links[j],
        )
}

/// The links from the `i`-th on may be made in `m`, and each completes the input of the same
/// request in `m` as in `a`, or of none.
#[verifier::opaque]
spec fn rest_ready(a: Lineage, m: Lineage, links: Seq<StepsToLink>, i: int) -> bool {
    forall|j: int|
        i <= j < links.len() ==> may_link(m, #[trigger] links[j]) && m.completed_input_request(
            links[j],
        ) == a.completed_input_request(links[j])
}

/// After link `i` is made, those after it may still be made.
proof fn lemma_rest_ready(
    a: Lineage,
    m: Lineage,
    c: Lineage,
    links: Seq<StepsToLink>,
    o: Seq<StepHandle>,
    i: int,
)
    requires
        m.inv(),
        0 <= i < links.len(),
        last_once(a, links),
        rest_ready(a, m, links, i),
        c.linked(m, links[i], o),
    ensures
        rest_ready(a, c, links, i + 1),
{
    reveal(rest_ready);
    let l = links[i];
    assert(may_link(m, l));
    assert forall|j: int| i + 1 <= j < links.len() implies may_link(c, #[trigger] links[j])
        && c.completed_input_request(links[j]) == a.completed_input_request(links[j]) by {
        let l2 = links[j];
        assert(may_link(m, l2));
        Lineage::lemma_takes_last_kept(m, c, l, o, l2);
        m.lemma_last_open(l2);
        if let Some(q) = m.completed_input_request(l2) {
            assert(a.completed_input_request(links[i]) != a.completed_input_request(links[j]));
            Lineage::lemma_last_kept(m, c, l, o, q);
        }
        Lineage::lemma_link_kept(m, c, l, o, l2);
    }
}

/// The states between the links: each has its invariant, and the links after it may be made there.
proof fn lemma_ready_through(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    n: int,
)
    requires
        linked_each(ls, links, o),
        last_once(ls[0], links),
        forall|j: int| 0 <= j < links.len() ==> may_link(ls[0], #[trigger] links[j]),
        0 <= n <= links.len(),
    ensures
        rest_ready(ls[0], ls[n], links, n),
    decreases n,
{
    if n == 0 {
        reveal(rest_ready);
    } else {
        let k = n - 1;
        lemma_ready_through(ls, links, o, k);
        assert(ls[k].inv() && ls[k + 1].linked(ls[k], links[k], o@[k])) by {
            reveal(linked_each);
        }
        lemma_rest_ready(ls[0], ls[k], ls[n], links, o@[k], k);
    }
}

/// The links after the `i`-th keep the schema and every step.
proof fn lemma_step_graph_through(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    k: int,
)
    requires
        linked_each(ls, links, o),
        0 <= i <= k <= links.len(),
    ensures
        ls[k].schema() == ls[i].schema(),
        ls[i].step_graph().steps.is_prefix_of(ls[k].step_graph().steps),
    decreases k - i,
{
    if i < k {
        let m = k - 1;
        lemma_step_graph_through(ls, links, o, i, m);
        assert(ls[m].inv() && ls[m + 1].linked(ls[m], links[m], o@[m])) by {
            reveal(linked_each);
        }
        Lineage::lemma_linked_grows(ls[m], ls[k], links[m], o@[m]);
        lemma_prefix_trans(
            ls[i].step_graph().steps,
            ls[m].step_graph().steps,
            ls[k].step_graph().steps,
        );
    }
}

/// The last step of link `i` is step `x` of request `q`, in `m`.
spec fn ends_at(m: Lineage, o: Ragged<StepHandle>, i: int, q: ReqId, x: StepId) -> bool {
    m.fact(o@[i].last()) matches Some(f) && f.req == q && f.step == Some(x)
}

/// **A request that gets its last input step from the links has it as the last step of one of
/// them**: of the link that took in the last token.
proof fn lemma_last_ends(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    q: ReqId,
    n: int,
)
    requires
        linked_each(ls, links, o),
        ls[links.len() as int].inv(),
        last_once(ls[0], links),
        forall|j: int| 0 <= j < links.len() ==> may_link(ls[0], #[trigger] links[j]),
        ls[0].requests().reqs.contains_key(q) && ls[0].requests().reqs[q].last is None,
        0 <= n <= links.len(),
    ensures
        ls[n].requests().reqs.contains_key(q),
        ls[n].requests().reqs[q].last matches Some(x) ==> exists|i: int|
            0 <= i < n && #[trigger] ends_at(ls[n], o, i, q, x),
    decreases n,
{
    if n > 0 {
        let k = n - 1;
        let (m, c, l) = (ls[k], ls[n], links[k]);
        lemma_last_ends(ls, links, o, q, k);
        lemma_ready_through(ls, links, o, k);
        assert(m.inv() && ls[k + 1].linked(m, links[k], o@[k])) by {
            reveal(linked_each);
        }
        assert(may_link(m, l)) by {
            reveal(rest_ready);
        }
        assert(c.inv()) by {
            if n < links.len() {
                assert(ls[n].inv() && ls[n + 1].linked(ls[n], links[n], o@[n])) by {
                    reveal(linked_each);
                }
            }
        }
        m.lemma_last_open(l);
        if m.completed_input_request(l) == Some(q) {
            Lineage::lemma_linked_input_last(m, c, l, o@[k]);
            assert(ends_at(c, o, k, q, c.requests().reqs[q].last->0));
        } else {
            Lineage::lemma_last_kept(m, c, l, o@[k], q);
            if let Some(x) = m.requests().reqs[q].last {
                let i = choose|i: int| 0 <= i < k && #[trigger] ends_at(m, o, i, q, x);
                Lineage::lemma_fact_kept(m, c, l, o@[k], o@[i].last());
                assert(ends_at(c, o, i, q, x));
            }
        }
    }
}

/// **A new step of a stage that takes in no token is the only step of a link.** `x` is such a step
/// of `ls[n]`.
proof fn lemma_step_ends(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    x: StepId,
    n: int,
) -> (i: int)
    requires
        linked_each(ls, links, o),
        ls[links.len() as int].inv(),
        last_once(ls[0], links),
        forall|j: int| 0 <= j < links.len() ==> may_link(ls[0], #[trigger] links[j]),
        0 <= n <= links.len(),
        ls[0].step_graph().steps.len() <= x.0 < ls[n].step_graph().steps.len(),
        x.0 < ls[links.len() as int].step_graph().steps.len(),
        ({
            let g = schema_links(ls[0].schema());
            !g.input_first && !g.fed && ls[links.len() as int].step_graph().steps[x.0 as int].stage
                != g.input_stage
        }),
    ensures
        0 <= i < n,
        ls[links.len() as int].fact(o@[i].last()) matches Some(f) && f.step == Some(x),
    decreases n,
{
    let k = n - 1;
    if x.0 < ls[k].step_graph().steps.len() {
        lemma_step_ends(ls, links, o, x, k)
    } else {
        let (m, c, l, e) = (ls[k], ls[n], links[k], links.len() as int);
        lemma_ready_through(ls, links, o, k);
        assert(m.inv() && ls[k + 1].linked(m, links[k], o@[k])) by {
            reveal(linked_each);
        }
        assert(may_link(m, l)) by {
            reveal(rest_ready);
        }
        assert(c.inv()) by {
            if n < links.len() {
                assert(ls[n].inv() && ls[n + 1].linked(ls[n], links[n], o@[n])) by {
                    reveal(linked_each);
                }
            }
        }
        lemma_step_graph_through(ls, links, o, 0, n);
        lemma_step_graph_through(ls, links, o, n, e);
        assert(c.step_graph().steps[x.0 as int] == ls[e].step_graph().steps[x.0 as int]);
        Lineage::lemma_linked_len(m, c, l, o@[k]);
        Lineage::lemma_linked_grows(m, c, l, o@[k]);
        let j = x.0 - m.step_graph().steps.len();
        assert(x == StepId((m.step_graph().steps.len() + j) as nat));
        lemma_linked_step(m, c, l, o@[k], j);
        if !(l.take is Parent) {
            lemma_row_stage(c, x);
        }
        Lineage::lemma_linked_last(m, c, l, o@[k]);
        lemma_fact_through(ls, links, o, n, e, o@[k].last());
        k
    }
}

/// What the lemmas here read of the links `lk`: where the first output step takes in no token, a
/// stage of input steps is no output stage, and the engine feeds such a rule nothing.
spec fn stages_apart(lk: LinksV) -> bool {
    !lk.input_first ==> !lk.fed && lk.input_stage != lk.first_stage && lk.input_stage != lk.stage
}

/// Links that fit a graph have their stages apart in this sense, and they are the links of a step
/// schema that has their edges and stages.
proof fn lemma_links_fit(g1: OperatorGraph, a: Lineage, lk: LinksV)
    requires
        links_ok(g1, lk),
        a.inv(),
        schema_links(a.schema()) == step_graph_links(lk),
    ensures
        links_of(a.schema(), lk),
        stages_apart(lk),
{
    reveal(links_ok);
    reveal(stages_ok);
    reveal(device_feed_ok);
    a.lemma_schema();
    lemma_links_of(a.schema(), lk);
}

/// **A request that has a first output step after the links had one before them, or has it as the
/// last step of a link.** With `input_first` that step took in the last input token. Without it,
/// the step is a link of its own that takes in nothing.
proof fn lemma_new_first(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    lk: LinksV,
    q: ReqId,
    f: StepId,
)
    requires
        a.inv() && b.inv(),
        linked_in_turn(a, links, b, o),
        last_once(a, links),
        forall|j: int| 0 <= j < links.len() ==> may_link(a, #[trigger] links[j]),
        links_of(a.schema(), lk) && stages_apart(lk),
        b.requests().reqs.contains_key(q) && b.requests().reqs[q].last is Some,
        first_out_ok(b.requests(), b.step_graph(), lk, q, b.requests().reqs[q].last->0, f),
    ensures
        has_first(a.requests(), a.step_graph(), lk, q) || exists|i: int|
            0 <= i < links.len() && #[trigger] ends_at(b, o, i, q, f),
{
    let (ta, tb, n) = (a.requests(), b.requests(), links.len() as int);
    let x = tb.reqs[q].last->0;
    lemma_linked_in_turn(a, links, b, o);
    a.lemma_lines();
    b.lemma_lines();
    assert(ta.reqs.contains_key(q)) by {
        reveal(reqs_same);
    }
    assert(lk.input_first == a.schema().rule.input_first && lk.first_stage == StageId(
        a.schema().rule.first_stage as nat,
    ) && schema_links(a.schema()) == step_graph_links(lk)) by {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
    }
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert(linked_through(ls, a, links, b, o)) by {
        reveal(linked_in_turn);
    }
    assert(linked_each(ls, links, o) && ls[0] == a && ls[n] == b) by {
        reveal(linked_through);
        reveal(linked_each);
    }
    if lk.input_first {
        if ta.reqs[q].last is Some {
            assert(ta.reqs[q].last == Some(x)) by {
                reveal(reqs_later);
            }
            a.lemma_last_first(q);
            assert(first_out_ok(ta, a.step_graph(), lk, q, x, x));
        } else {
            lemma_last_ends(ls, links, o, q, n);
        }
    } else if f.0 < a.step_graph().steps.len() {
        assert(ta.steps[f.0 as int] == tb.steps[f.0 as int]);
        let g = a.lemma_request_begun(lk, f);
        assert(first_out_ok(ta, a.step_graph(), lk, q, ta.reqs[q].last->0, g));
    } else {
        lemma_step_graph_links(lk);
        let i = lemma_step_ends(ls, links, o, f, n);
        b.lemma_line_of(o@[i].last());
        assert(ends_at(b, o, i, q, f));
    }
}

// ---------------------------------------------------------------- The request table
/// The lineage's record cut after its last step is the whole record.
pub(super) proof fn lemma_upto_whole(s: Lineage)
    requires
        s.inv(),
    ensures
        record_below(s.requests(), s.step_graph().steps.len()) == s.requests(),
{
    let (t, d) = (s.requests(), s.step_graph());
    s.lemma_lines();
    let e = choose|e: EdgeId| #[trigger] step_owners_ok(t, d, e);
    reveal(step_owners_ok);
    let u = record_below(t, d.steps.len());
    assert(u.steps =~= t.steps);
    assert forall|q: ReqId| #[trigger] t.reqs.contains_key(q) implies u.reqs[q] == t.reqs[q] by {
        assert(last_ok(t, q));
    }
    assert(u.reqs =~= t.reqs);
}

/// A request of the table keeps its first output step.
proof fn lemma_entry_stays(m: RequestMap, t: LineageLog, d: StepGraph, lk: LinksV, q: ReqId)
    requires
        m.contains_key(q) && t.reqs.contains_key(q),
    ensures
        table_next(m, t, d, lk).contains_key(q) && table_next(m, t, d, lk)[q].first_out
            == m[q].first_out,
{
    reveal(table_next);
}

/// A request that comes into the table comes with its first output step.
proof fn lemma_entry_comes(
    m: RequestMap,
    t: LineageLog,
    d: StepGraph,
    lk: LinksV,
    q: ReqId,
    f: StepId,
)
    requires
        !m.contains_key(q) && t.reqs.contains_key(q) && t.reqs[q].last is Some,
        is_first_out(t, d, lk, q, t.reqs[q].last->0, f),
    ensures
        table_next(m, t, d, lk).contains_key(q) && table_next(m, t, d, lk)[q].first_out == f.0,
{
    reveal(table_next);
    let l = t.reqs[q].last->0;
    assert(first_out_ok(t, d, lk, q, l, f));
    assert(has_first(t, d, lk, q));
    lemma_first_out_from(t, d, lk, q, l, 0, f);
    let g = StepId(first_out_from(t, d, lk, q, l, 0));
    assert(first_out_ok(t, d, lk, q, l, g));
    assert(entry_next(m, t, d, lk, q).first_out == g.0);
}

/// A request that is new in the table has a first output step.
proof fn lemma_entry_new(m: RequestMap, t: LineageLog, d: StepGraph, lk: LinksV, q: ReqId)
    requires
        !m.contains_key(q) && table_next(m, t, d, lk).contains_key(q),
    ensures
        t.reqs.contains_key(q) && has_first(t, d, lk, q),
{
    reveal(table_next);
}

/// **A request that has a first output step after the links and is not in the table has it as the
/// last step of a link**: if it had had one before the links, the table would have the request.
proof fn lemma_link_begins(
    w: Served,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    lk: LinksV,
    q: ReqId,
) -> (i: int)
    requires
        a.inv() && b.inv(),
        linked_in_turn(a, links, b, o),
        last_once(a, links),
        forall|j: int| 0 <= j < links.len() ==> may_link(a, #[trigger] links[j]),
        links_of(a.schema(), lk) && stages_apart(lk),
        table_whole(w, lk, a.requests()) && w.r.step_graph == a.step_graph() && !w.m.contains_key(
            q,
        ),
        b.requests().reqs.contains_key(q) && has_first(b.requests(), b.step_graph(), lk, q),
    ensures
        0 <= i < links.len(),
        b.fact(o@[i].last()) matches Some(f) && f.req == q && f.step is Some && first_out_ok(
            b.requests(),
            b.step_graph(),
            lk,
            q,
            b.requests().reqs[q].last->0,
            f.step->0,
        ),
{
    let f = choose|f: StepId| #[trigger]
        first_out_ok(b.requests(), b.step_graph(), lk, q, b.requests().reqs[q].last->0, f);
    lemma_new_first(a, links, b, o, lk, q, f);
    assert(!has_first(a.requests(), a.step_graph(), lk, q)) by {
        reveal(table_whole);
        lemma_upto_whole(a);
        lemma_linked_in_turn(a, links, b, o);
        reveal(reqs_same);
    }
    choose|i: int| 0 <= i < links.len() && #[trigger] ends_at(b, o, i, q, f)
}

/// **A request that gets its last input step from the links gets a new step**: the last one of the
/// link that took in the last token.
proof fn lemma_last_new(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    q: ReqId,
    n: int,
)
    requires
        linked_each(ls, links, o),
        ls[links.len() as int].inv(),
        last_once(ls[0], links),
        forall|j: int| 0 <= j < links.len() ==> may_link(ls[0], #[trigger] links[j]),
        ls[0].requests().reqs.contains_key(q) && ls[0].requests().reqs[q].last is None,
        0 <= n <= links.len(),
    ensures
        ls[n].requests().reqs.contains_key(q),
        ls[n].requests().reqs[q].last matches Some(x) ==> ls[0].step_graph().steps.len() <= x.0,
    decreases n,
{
    if n > 0 {
        let k = n - 1;
        let (m, c, l) = (ls[k], ls[n], links[k]);
        lemma_last_new(ls, links, o, q, k);
        lemma_ready_through(ls, links, o, k);
        lemma_step_graph_through(ls, links, o, 0, k);
        assert(m.inv() && ls[k + 1].linked(m, links[k], o@[k])) by {
            reveal(linked_each);
        }
        assert(may_link(m, l)) by {
            reveal(rest_ready);
        }
        assert(c.inv()) by {
            if n < links.len() {
                assert(ls[n].inv() && ls[n + 1].linked(ls[n], links[n], o@[n])) by {
                    reveal(linked_each);
                }
            }
        }
        m.lemma_last_open(l);
        if m.completed_input_request(l) == Some(q) {
            m.lemma_fits(l);
            Lineage::lemma_linked_input_last(m, c, l, o@[k]);
            assert(new_steps(m.schema(), l) >= 1);
        } else {
            Lineage::lemma_last_kept(m, c, l, o@[k], q);
        }
    }
}

// ---------------------------------------------------------------- The three lemmas
/// How many steps the path's list runs after a submission: as many as before it, or the token
/// record's as well. After an `Ok` it is always the second.
proof fn lemma_path_ran<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
    r: Result<(), PathFault>,
    d: Deployment,
)
    requires
        submit_gives(p, tables, c, at, r),
        path_state(p.0, d) && path_state(p.1, d),
    ensures
        ({
            let (n0, n1, more) = (
                steps_ran(p.0.lists.2),
                steps_ran(p.1.lists.2),
                at.steps@.steps.len(),
            );
            (n1 == n0 || n1 == n0 + more) && (r is Ok ==> n1 == n0 + more)
        }),
{
    lemma_submit_listed(p, tables, c, at, r, d);
    lemma_ran(p.0.lists.2, p.1.lists.2, all_runs(c.updates()).len(), at.steps@.steps);
}

/// **How many steps the list runs after a submission**: at least as many as before it and at most
/// all that are linked. After an `Ok`, all of them.
proof fn lemma_ran_after<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        t.old.ran() == t.old.handle.steps().step_graph().steps.len(),
        t.old.ran() <= t.new.ran() <= s.linked.steps().step_graph().steps.len(),
        s.r is Ok ==> t.new.ran() == s.linked.steps().step_graph().steps.len(),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (a, b) = (t.old.handle.steps(), s.linked.steps());
    assert(t.old.fault is None && linked_in_turn(a, s.links, b, s.tokens)) by {
        reveal(sent_links);
    }
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    assert(path_state(p0, d) && t.old.ran() == a.step_graph().steps.len()) by {
        t.old.lemma_path_state();
        t.old.lemma_caught_up();
        reveal(caught_up);
    }
    assert(s.at.steps@.steps == steps_between(
        a.step_graph().steps.len(),
        b.step_graph().steps.len(),
    )) by {
        reveal(sent_record);
    }
    assert(path_state(p1, d) && submit_gives((p0, p1), s.tables, s.c, s.at, s.r)) by {
        reveal(sent_path);
    }
    lemma_path_ran((p0, p1), s.tables, s.c, s.at, s.r, d);
}

/// **What `lemma_moved` and `lemma_settled` ask of the two lineages**: their invariants, that
/// linking only adds, that the graph is the rule's, and that every value that the rule gives an
/// admitted request has a meaning.
pub(in crate::execution_state) proof fn lemma_submit_ground<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        linked_ground(t, s),
{
    let (h, a, b, l, rule) = (
        t.old.handle,
        t.old.handle.steps(),
        s.linked.steps(),
        t.links(),
        t.old.handle.rule(),
    );
    let (e, startup) = (t.new.delivery.emitter(), t.old.path.startup());
    lemma_ran_after(t, s);
    lemma_submit_admitted(t, s);
    assert(t.new.path.startup() == startup) by {
        reveal(sent_path);
    }
    assert(t.new.handle.steps() == b && t.new.handle.rule() == rule && s.linked.inv()
        && linked_in_turn(a, s.links, b, s.tokens)) by {
        reveal(sent_links);
    }
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    // Verified startup's: the graph and the links.
    assert(h.inv() && rule == startup.step_rule() && schema_links(a.schema()) == step_graph_links(l)
        && a.schema().input_form.codec is Int && leaf_ground(startup.served().d(), l)) by {
        t.old.lemma_engine_and_leaf_ground();
        reveal(engine_right);
    }
    assert(t.w.d == startup.served().d() && t.w.r.step_graph.steps.len() == t.old.ran()) by {
        reveal(ExecutionState::is_run);
    }
    assert(steps_ground(a.schema(), t.w.d, l) && steps_ground(b.schema(), t.w.d, l)) by {
        reveal(steps_ground);
    }
    h.lemma_steps();
    s.linked.lemma_steps();
    // The rule admits what each registered request asked for, since the emitter admitted it.
    assert(askers_admitted::<L::Ops, R>(rule, b.requests())) by {
        reveal(sent_notes);
        t.new.delivery.lemma_emit::<L::Ops, R>(
            &h.outputs(),
            &rule,
            a.schema(),
            t.old.stitched(t.w),
        );
        lemma_registered_admitted::<L::Ops, R, W>(e, t.new.handle, t.new.later(), rule);
        reveal(askers_admitted);
    }
    lemma_values_mean::<L::Ops, R>(rule, b.requests(), t.w.sem.codecs);
    assert(steps_right(a, t.w, l, leaf_value_rules::<L::Ops, R>(rule)) && inputs_below(t.w.r)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
    }
    reveal(linked_ground);
}

/// The run after the submission has the steps that the list then runs, and the table and the values
/// that the session noted (`settled`). Each follows from one line of `is_run` and one of
/// `sent_ghosts`.
pub(in crate::execution_state) proof fn lemma_submit_settled<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
    ensures
        settled(
            s.linked.steps(),
            t.w,
            t.w2,
            t.links(),
            leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
            t.new.ran(),
        ),
{
    assert(t.new.path.startup() == t.old.path.startup()) by {
        reveal(sent_path);
    }
    assert(t.new.handle.steps() == s.linked.steps()) by {
        reveal(sent_links);
    }
    reveal(sent_ghosts);
    reveal(ExecutionState::is_run);
    reveal(settled);
}

/// **Each request whose first output step the record runs is noted under that step**, the oldest
/// that it may be, and the table has the same step.
pub(in crate::execution_state) proof fn lemma_submit_begun<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        begun_right(t.new.begun@, t.new.table@, t.new.delivery.emitter(), t.new.fault is Some),
{
    let (a, b, lk, n) = (t.old.handle.steps(), s.linked.steps(), t.links(), t.new.ran());
    let (e0, e1, begun, m) = (
        t.old.delivery.emitter(),
        t.new.delivery.emitter(),
        t.old.begun@,
        t.old.table@,
    );
    let (tn, dn) = (
        record_below(b.requests(), n),
        StepGraph { steps: b.step_graph().steps.take(n as int), ..b.step_graph() },
    );
    lemma_ran_after(t, s);
    lemma_submit_ground(t, s);
    reveal(linked_ground);
    lemma_upto_whole(b);
    assert(t.old.fault is None && linked_in_turn(a, s.links, b, s.tokens) && last_once(a, s.links)
        && forall|j: int| 0 <= j < s.links.len() ==> may_link(a, #[trigger] s.links[j])) by {
        reveal(sent_links);
    }
    assert(begun_right(begun, m, e0, false) && leaf_ground(t.old.path.startup().served().d(), lk))
        by {
        t.old.lemma_begun_right();
        t.old.lemma_leaf_ground();
    }
    assert(t.w.d == t.old.path.startup().served().d() && t.w.m == m && t.w.r.step_graph
        == a.step_graph()) by {
        reveal(ExecutionState::is_run);
        assert(a.step_graph().steps.take(a.step_graph().steps.len() as int)
            =~= a.step_graph().steps);
    }
    assert(links_of(a.schema(), lk) && stages_apart(lk)) by {
        reveal(leaf_ground);
        reveal(steps_ground);
        lemma_links_fit(t.w.d.reference_graph, a, lk);
    }
    // The table before the submission: each of its requests is registered, and it has every request
    // with a first output step.
    assert(table_whole(t.w, lk, a.requests())) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
    }
    assert forall|q: ReqId| #[trigger] m.contains_key(q) implies tn.reqs.contains_key(q) by {
        reveal(steps_right);
        lemma_table_drawn(t.w, lk, a.requests());
        reveal(reqs_later);
    }
    assert(forall|q: ReqId| #[trigger] e1.request_is_served(q) == e0.request_is_served(q)) by {
        reveal(sent_notes);
    }
    assert(t.new.table@ == table_next(m, tn, dn, lk) && (t.new.fault is Some) == (s.r is Err)
        && t.new.begun@ == if s.r is Ok {
        begun.union_prefer_right(s.begins)
    } else {
        begun
    }) by {
        reveal(sent_ghosts);
    }
    if s.r is Ok {
        assert(b.step_graph().steps.take(n as int) =~= b.step_graph().steps);
        assert(tn == b.requests() && dn == b.step_graph());
    }
    reveal(begun_right);
    reveal(sent_begins);
    assert forall|q: u64| #[trigger] t.new.begun@.contains_key(q) implies e1.request_is_served(
        ReqId(q),
    ) && t.new.table@.contains_key(ReqId(q)) && t.new.table@[ReqId(q)].first_out
        == t.new.begun@[q] by {
        if begun.contains_key(q) {
            assert(!s.begins.contains_key(q));
            lemma_entry_stays(m, tn, dn, lk, ReqId(q));
        } else {
            assert(s.r is Ok && s.begins.contains_key(q));
            assert(!m.contains_key(ReqId(q)));
            lemma_entry_comes(m, tn, dn, lk, ReqId(q), StepId(s.begins[q] as nat));
        }
    }
    if s.r is Ok {
        assert forall|q: ReqId| #[trigger]
            t.new.table@.contains_key(q) && e1.request_is_served(
                q,
            ) implies t.new.begun@.contains_key(q.0) by {
            if m.contains_key(q) {
                assert(begun.contains_key(q.0));
            } else {
                lemma_entry_new(m, tn, dn, lk, q);
                let i = lemma_link_begins(t.w, a, s.links, b, s.tokens, lk, q);
                assert(ReqId(q.0) == q);
                assert(!begun.contains_key(q.0));
                assert(b.fact(s.tokens@[i].last()) is Some);
                assert(s.begins.contains_key(q.0));
            }
        }
    }
}

/// **A request that comes into the table with a submission has its first output step among the new
/// steps**: if it had had one before, the table would have had it. This is for a rule whose first
/// output step takes in the last input token, since only such a rule has later runs.
pub(in crate::execution_state) proof fn lemma_submit_new_first<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
        took_in_right(t) && t.links().input_first,
    ensures
        forall|q: ReqId| #[trigger]
            t.w2.m.contains_key(q) && !t.w.m.contains_key(q) ==> t.w.r.step_graph.steps.len()
                <= t.w2.m[q].first_out,
{
    let (a, b, lk, n) = (
        t.old.handle.steps(),
        s.linked.steps(),
        t.links(),
        t.w2.r.step_graph.steps.len(),
    );
    lemma_ran_after(t, s);
    lemma_submit_ground(t, s);
    reveal(linked_ground);
    assert(linked_in_turn(a, s.links, b, s.tokens) && last_once(a, s.links) && forall|j: int|
        0 <= j < s.links.len() ==> may_link(a, #[trigger] s.links[j])) by {
        reveal(sent_links);
    }
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    assert(leaf_ground(t.old.path.startup().served().d(), lk)) by {
        reveal(ExecutionState::state_holds);
    }
    assert(t.w.d == t.old.path.startup().served().d() && t.w.r.step_graph == a.step_graph()) by {
        reveal(ExecutionState::is_run);
        assert(a.step_graph().steps.take(a.step_graph().steps.len() as int)
            =~= a.step_graph().steps);
    }
    assert(links_of(a.schema(), lk) && stages_apart(lk)) by {
        reveal(leaf_ground);
        reveal(steps_ground);
        lemma_links_fit(t.w.d.reference_graph, a, lk);
    }
    assert(table_whole(t.w, lk, a.requests())) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
    }
    reveal(steps_right);
    lemma_table_drawn(t.w2, lk, b.requests());
    a.lemma_lines();
    b.lemma_lines();
    lemma_upto_whole(a);
    assert(lk.input_first == a.schema().rule.input_first && lk.first_stage == StageId(
        a.schema().rule.first_stage as nat,
    )) by {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
    }
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, s.links, b, s.tokens);
    assert(linked_through(ls, a, s.links, b, s.tokens)) by {
        reveal(linked_in_turn);
    }
    assert(linked_each(ls, s.links, s.tokens) && ls[0] == a && ls[s.links.len() as int] == b) by {
        reveal(linked_through);
        reveal(linked_each);
    }
    assert forall|q: ReqId| #[trigger]
        t.w2.m.contains_key(q) && !t.w.m.contains_key(q) implies a.step_graph().steps.len()
        <= t.w2.m[q].first_out by {
        let f = StepId(t.w2.m[q].first_out);
        let last = b.requests().reqs[q].last->0;
        assert(b.requests().reqs[q].last is Some && first_out_ok(
            b.requests(),
            b.step_graph(),
            lk,
            q,
            last,
            f,
        )) by {
            reveal(table_right);
            let (t0, d2) = (first_lines(b.requests(), n), t.w2.r.step_graph);
            assert(first_out_ok(t0, d2, lk, q, last, f));
            assert(line(t0.steps, f) == line(b.requests().steps, f) && d2.steps[f.0 as int]
                == b.step_graph().steps[f.0 as int]);
        }
        assert(f == last);
        if a.requests().reqs.contains_key(q) && a.requests().reqs[q].last is Some {
            assert(a.requests().reqs[q].last == Some(last)) by {
                reveal(reqs_later);
            }
            a.lemma_last_first(q);
            assert(first_out_ok(a.requests(), a.step_graph(), lk, q, last, f));
            assert(has_first(a.requests(), a.step_graph(), lk, q));
            reveal(table_whole);
        } else {
            assert(a.requests().reqs.contains_key(q)) by {
                reveal(reqs_same);
            }
            lemma_last_new(ls, s.links, s.tokens, q, s.links.len() as int);
        }
    }
}

} // verus!
