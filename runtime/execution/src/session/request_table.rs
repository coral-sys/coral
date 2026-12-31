//! **The run's request table**: the requests whose first output step is in the run, each with the
//! place where its own steps begin, its first output step and the steps that are its own
//! (`table_next`). Nobody passes it to a submission: it is computed from the session's request
//! record, for as many steps as the submitted records run. A request keeps its entry from the
//! record that ran its first output step on.
//!
//! The lines of the request record may be ahead of the run: steps are linked before a record runs
//! them, and a call that failed may have submitted none, some or all of its records. So every lemma
//! is about the first lines, as many as the run has steps.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, entry_agrees, first_out_ok, schema_links, last_ok, lemma_step_graph_links,
    line, links_of, map_agrees, step_owners_ok, own_steps_of, record_below, reqs_later,
    steps_asked, Lineage, LineageLog,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::output_stage;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{
    resumption::steps_placed, lemma_chain_extends, lemma_chain_rises,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqSpec, RequestMap, Served, edge_chain};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{requests_kept, same_request};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::owned_once;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{step_graph_wf, parent, EdgeId, StageId, StepGraph, StepId};
use vstd::prelude::*;

verus! {

/// The lines of the request record for the first `n` steps, those that ran.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn first_lines(t: LineageLog, n: nat) -> LineageLog {
    LineageLog { steps: t.steps.take(n as int), reqs: t.reqs }
}

/// **The request table is the one that the lines give** (`map_agrees`). Each of its requests had
/// taken in its whole input in the steps that ran, and is listed with its first output step
/// (`is_first_out`), not with a later one that follows the same input. `t`: the lineage's requests,
/// `l`: the rule's links. A failed record's steps are in the run too, so this also holds after one.
#[verifier::opaque]
pub open spec fn table_right(w: Served, l: LinksV, t: LineageLog) -> bool {
    let n = w.r.step_graph.steps.len();
    &&& map_agrees(w, l, first_lines(t, n))
    &&& forall|q: ReqId| #[trigger]
        w.m.contains_key(q) ==> {
            &&& t.reqs.contains_key(q) && t.reqs[q].last is Some && (t.reqs[q].last->0).0 < n
            &&& is_first_out(
                first_lines(t, n),
                w.r.step_graph,
                l,
                q,
                t.reqs[q].last->0,
                StepId(w.m[q].first_out),
            )
        }
}

/// Request `q` has taken in its input, and one of its steps may be its first output step.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn has_first(t: LineageLog, d: StepGraph, lk: LinksV, q: ReqId) -> bool {
    t.reqs[q].last matches Some(l) && exists|f: StepId| #[trigger] first_out_ok(t, d, lk, q, l, f)
}

/// The last index of `x` in `c` (0 if `x` is not in `c`).
pub closed spec fn place_on(c: Seq<StepId>, x: StepId) -> int
    decreases c.len(),
{
    if c.len() == 0 {
        0
    } else if c.last() == x {
        c.len() - 1
    } else {
        place_on(c.drop_last(), x)
    }
}

/// If step `x` is in `c`, it is at `place_on(c, x)`.
proof fn lemma_place_on(c: Seq<StepId>, x: StepId, i: int)
    requires
        0 <= i < c.len() && c[i] == x,
    ensures
        0 <= place_on(c, x) < c.len() && c[place_on(c, x)] == x,
    decreases c.len(),
{
    if c.last() != x {
        let d = c.drop_last();
        assert(d[i] == c[i]);
        lemma_place_on(d, x, i);
        assert(c[place_on(d, x)] == d[place_on(d, x)]);
    }
}

/// **Step `f` is request `q`'s first output step**: it may be one (`first_out_ok`), and no older
/// step may. If a rule's first round follows the input, two batch tokens of one record may both
/// continue from the last input step; the older one is the first output step. So a later step never
/// changes which one it is (`lemma_first_grows`).
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn is_first_out(
    t: LineageLog,
    d: StepGraph,
    lk: LinksV,
    q: ReqId,
    l: StepId,
    f: StepId,
) -> bool {
    &&& first_out_ok(t, d, lk, q, l, f)
    &&& forall|g: StepId| #[trigger] first_out_ok(t, d, lk, q, l, g) ==> f.0 <= g.0
}

/// The first output step of request `q`, searched for from step `i` on (0 if there is none).
pub closed spec fn first_out_from(
    t: LineageLog,
    d: StepGraph,
    lk: LinksV,
    q: ReqId,
    l: StepId,
    i: nat,
) -> nat
    decreases t.steps.len() - i,
{
    if i >= t.steps.len() {
        0
    } else if first_out_ok(t, d, lk, q, l, StepId(i)) {
        i
    } else {
        first_out_from(t, d, lk, q, l, i + 1)
    }
}

/// The search finds the first output step if some step `f` may be it and none before `i` may.
pub proof fn lemma_first_out_from(
    t: LineageLog,
    d: StepGraph,
    lk: LinksV,
    q: ReqId,
    l: StepId,
    i: nat,
    f: StepId,
)
    requires
        first_out_ok(t, d, lk, q, l, f),
        forall|g: StepId| #[trigger] first_out_ok(t, d, lk, q, l, g) ==> i <= g.0,
    ensures
        is_first_out(t, d, lk, q, l, StepId(first_out_from(t, d, lk, q, l, i))),
    decreases t.steps.len() - i,
{
    if !first_out_ok(t, d, lk, q, l, StepId(i)) {
        assert forall|g: StepId| #[trigger] first_out_ok(t, d, lk, q, l, g) implies i + 1
            <= g.0 by {
            assert(g != StepId(i));
        }
        lemma_first_out_from(t, d, lk, q, l, i + 1, f);
    }
}

/// **More steps do not change the first output step**: the lines and the graph `b` extend `a`. If
/// the first output step in `b` is among the earlier steps, it was already that in `a`.
pub(crate) proof fn lemma_first_grows(
    a: (LineageLog, StepGraph),
    b: (LineageLog, StepGraph),
    lk: LinksV,
    q: ReqId,
    l: StepId,
    f: StepId,
)
    requires
        a.0.steps.is_prefix_of(b.0.steps) && a.1.steps.is_prefix_of(b.1.steps) && a.0.steps.len()
            == a.1.steps.len(),
        f.0 < a.0.steps.len(),
    ensures
        is_first_out(a.0, a.1, lk, q, l, f) == is_first_out(b.0, b.1, lk, q, l, f),
{
    let ((t0, d0), (t, d)) = (a, b);
    assert forall|g: StepId| g.0 < t0.steps.len() implies #[trigger] first_out_ok(
        t0,
        d0,
        lk,
        q,
        l,
        g,
    ) == first_out_ok(t, d, lk, q, l, g) by {
        assert(t0.steps[g.0 as int] == t.steps.subrange(0, t0.steps.len() as int)[g.0 as int]);
        assert(d0.steps[g.0 as int] == d.steps.subrange(0, d0.steps.len() as int)[g.0 as int]);
        assert(line(t0.steps, g) == line(t.steps, g));
    }
    if is_first_out(t0, d0, lk, q, l, f) {
        assert forall|g: StepId| #[trigger] first_out_ok(t, d, lk, q, l, g) implies f.0 <= g.0 by {
            if g.0 < t0.steps.len() {
                assert(first_out_ok(t0, d0, lk, q, l, g));
            }
        }
    }
    if is_first_out(t, d, lk, q, l, f) {
        assert forall|g: StepId| #[trigger] first_out_ok(t0, d0, lk, q, l, g) implies f.0
            <= g.0 by {
            assert(first_out_ok(t, d, lk, q, l, g));
        }
    }
}

/// The entry of request `q`: the one that it has in `m`, with the steps that it owns now, or a new
/// one.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn entry_next(
    m: RequestMap,
    t: LineageLog,
    d: StepGraph,
    lk: LinksV,
    q: ReqId,
) -> ReqSpec {
    let l = t.reqs[q].last->0;
    let c = edge_chain(d, lk.input_edge, l);
    let own = own_steps_of(t, d, lk.input_edge, q, l);
    let first = first_out_from(t, d, lk, q, l, 0);
    if m.contains_key(q) {
        ReqSpec { own, ..m[q] }
    } else {
        ReqSpec {
            input: t.reqs[q].input,
            resolved_seed: t.reqs[q].resolved_seed,
            base: place_on(c, line(t.steps, l).base) as nat,
            first_out: first,
            own,
        }
    }
}

/// The table after a record that brought the run to the steps of `t` and `d`, from the table `m`
/// before it.
#[verifier::opaque]
pub open spec fn table_next(m: RequestMap, t: LineageLog, d: StepGraph, lk: LinksV) -> RequestMap {
    let comes = |q: ReqId| has_first(t, d, lk, q);
    Map::new(
        t.reqs.dom().filter(|q: ReqId| m.contains_key(q) || comes(q)),
        |q: ReqId| entry_next(m, t, d, lk, q),
    )
}

/// An empty table is right for every run.
pub(crate) proof fn lemma_table_empty(w: Served, lk: LinksV, t: LineageLog)
    requires
        w.m == Map::<ReqId, ReqSpec>::empty(),
    ensures
        table_right(w, lk, t),
{
    reveal(table_right);
    reveal(map_agrees);
}

/// Control: a table that names the later of two steps that may be the request's first output step
/// is not right.
proof fn lemma_later_first_refused(w: Served, lk: LinksV, t: LineageLog, q: ReqId, f: StepId)
    requires
        w.m.contains_key(q),
        first_out_ok(
            first_lines(t, w.r.step_graph.steps.len()),
            w.r.step_graph,
            lk,
            q,
            t.reqs[q].last->0,
            f,
        ),
        f.0 < w.m[q].first_out,
    ensures
        !table_right(w, lk, t),
{
    reveal(table_right);
}

/// The requests of the table are the session's, with the input and the seed that those have.
pub proof fn lemma_table_drawn(w: Served, lk: LinksV, t: LineageLog)
    requires
        table_right(w, lk, t),
    ensures
        forall|q: ReqId| #[trigger]
            w.m.contains_key(q) ==> t.reqs.contains_key(q) && w.m[q].input == t.reqs[q].input
                && w.m[q].resolved_seed == t.reqs[q].resolved_seed,
{
    reveal(table_right);
    reveal(map_agrees);
    reveal(entry_agrees);
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies t.reqs.contains_key(q)
        && w.m[q].input == t.reqs[q].input && w.m[q].resolved_seed == t.reqs[q].resolved_seed by {
        assert(entry_agrees(w, lk, first_lines(t, w.r.step_graph.steps.len()), q, w.m[q]));
    }
}

/// `b` agrees with `a` on the first `n` steps, and on every request that had taken in its whole
/// input in them.
#[verifier::opaque]
pub open spec fn says_same(a: LineageLog, b: LineageLog, n: nat) -> bool {
    &&& first_lines(b, n).steps == first_lines(a, n).steps
    &&& forall|q: ReqId| #[trigger]
        a.reqs.contains_key(q) && (a.reqs[q].last matches Some(x) && x.0 < n)
            ==> b.reqs.contains_key(q) && b.reqs[q].input == a.reqs[q].input
            && b.reqs[q].resolved_seed == a.reqs[q].resolved_seed && b.reqs[q].last
            == a.reqs[q].last
}

/// **The table stays right while the run has the same steps**, whatever else the run did, and
/// whatever steps were linked and requests registered since.
pub proof fn lemma_table_stays(w: Served, w2: Served, lk: LinksV, t: LineageLog, t2: LineageLog)
    requires
        table_right(w, lk, t),
        says_same(t, t2, w.r.step_graph.steps.len()),
        w2.m == w.m && w2.r.step_graph == w.r.step_graph,
    ensures
        table_right(w2, lk, t2),
{
    reveal(table_right);
    reveal(map_agrees);
    reveal(entry_agrees);
    reveal(says_same);
    let n = w.r.step_graph.steps.len();
    let (a, b) = (first_lines(t, n), first_lines(t2, n));
    assert forall|q: ReqId| #[trigger] w2.m.contains_key(q) implies entry_agrees(
        w2,
        lk,
        b,
        q,
        w2.m[q],
    ) && t2.reqs.contains_key(q) && t2.reqs[q].last is Some && (t2.reqs[q].last->0).0 < n
        && is_first_out(
        b,
        w2.r.step_graph,
        lk,
        q,
        t2.reqs[q].last->0,
        StepId(w2.m[q].first_out),
    ) by {
        assert(w.m.contains_key(q));
        assert(entry_agrees(w, lk, a, q, w.m[q]));
        assert(t.reqs.contains_key(q));
        assert(own_steps_of(b, w.r.step_graph, lk.input_edge, q, t.reqs[q].last->0)
            =~= own_steps_of(a, w.r.step_graph, lk.input_edge, q, t.reqs[q].last->0));
        // Which step is the first one depends only on the steps, and those are the same.
        let l = t.reqs[q].last->0;
        assert(forall|g: StepId| #[trigger]
            first_out_ok(b, w.r.step_graph, lk, q, l, g) == first_out_ok(
                a,
                w.r.step_graph,
                lk,
                q,
                l,
                g,
            ));
    }
}

/// `table_right` for a request that is already in the table.
proof fn lemma_old_entry(w: Served, w2: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        table_right(w, lk, t),
        w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps),
        t.steps.len() == w2.r.step_graph.steps.len(),
        w.m.contains_key(q),
    ensures
        entry_agrees(w2, lk, t, q, entry_next(w.m, t, w2.r.step_graph, lk, q)),
        is_first_out(t, w2.r.step_graph, lk, q, t.reqs[q].last->0, StepId(w.m[q].first_out)),
        w.m[q].own.subset_of(entry_next(w.m, t, w2.r.step_graph, lk, q).own),
        w.m[q].input == t.reqs[q].input && w.m[q].resolved_seed == t.reqs[q].resolved_seed,
{
    reveal(table_right);
    reveal(map_agrees);
    reveal(entry_agrees);
    let d = w.r.step_graph;
    let d2 = w2.r.step_graph;
    let n = d.steps.len();
    let t0 = first_lines(t, n);
    assert(entry_agrees(w, lk, t0, q, w.m[q]));
    let l = t.reqs[q].last->0;
    lemma_chain_extends(d, d2, lk.input_edge, l);
    assert forall|i: int| 0 <= i < n implies #[trigger] d2.steps[i] == d.steps[i] by {
        assert(d.steps[i] == d2.steps.subrange(0, n as int)[i]);
    }
    assert(line(t.steps, l) == line(t0.steps, l));
    let f = StepId(w.m[q].first_out);
    assert(t0.steps =~= t.steps.subrange(0, n as int));
    lemma_first_grows((t0, d), (t, d2), lk, q, l, f);
    let own = own_steps_of(t0, d, lk.input_edge, q, l);
    let own2 = own_steps_of(t, d2, lk.input_edge, q, l);
    assert forall|s: StepId| own.contains(s) implies own2.contains(s) by {
        assert(line(t.steps, s) == line(t0.steps, s));
    }
}

/// `table_right` for a request that enters the table.
proof fn lemma_new_entry(m: RequestMap, w2: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        step_owners_ok(t, w2.r.step_graph, lk.input_edge),
        t.reqs.contains_key(q),
        !m.contains_key(q),
        has_first(t, w2.r.step_graph, lk, q),
    ensures
        entry_agrees(w2, lk, t, q, entry_next(m, t, w2.r.step_graph, lk, q)),
        is_first_out(
            t,
            w2.r.step_graph,
            lk,
            q,
            t.reqs[q].last->0,
            StepId(entry_next(m, t, w2.r.step_graph, lk, q).first_out),
        ),
{
    reveal(entry_agrees);
    reveal(step_owners_ok);
    let d = w2.r.step_graph;
    let l = t.reqs[q].last->0;
    let c = edge_chain(d, lk.input_edge, l);
    assert(last_ok(t, q));
    coral_runtime_session_tables::lineage::lemma_client_base_on_chain(t, d, lk.input_edge, l);
    let i = choose|i: int| 0 <= i < c.len() && #[trigger] c[i] == line(t.steps, l).base;
    lemma_place_on(c, line(t.steps, l).base, i);
    let f = choose|f: StepId| #[trigger] first_out_ok(t, d, lk, q, l, f);
    lemma_first_out_from(t, d, lk, q, l, 0, f);
}

/// The table for lines that end with the run's last step.
proof fn lemma_table_whole(w: Served, w2: Served, lk: LinksV, t: LineageLog)
    requires
        table_right(w, lk, t),
        step_owners_ok(t, w2.r.step_graph, lk.input_edge),
        w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps),
        w2.m == table_next(w.m, t, w2.r.step_graph, lk),
    ensures
        table_right(w2, lk, t),
        requests_kept(w.m, w2.m),
        forall|q: ReqId| #[trigger]
            w2.m.contains_key(q) ==> t.reqs.contains_key(q) && w2.m[q].input == t.reqs[q].input
                && w2.m[q].resolved_seed == t.reqs[q].resolved_seed,
{
    reveal(table_next);
    reveal(table_right);
    reveal(map_agrees);
    reveal(requests_kept);
    let d = w2.r.step_graph;
    assert(t.steps.len() == d.steps.len()) by {
        reveal(step_owners_ok);
    }
    assert(first_lines(t, d.steps.len()).steps =~= t.steps);
    assert(first_lines(t, d.steps.len()) == t);
    assert forall|q: ReqId| #[trigger] w2.m.contains_key(q) implies {
        &&& entry_agrees(w2, lk, t, q, w2.m[q])
        &&& t.reqs.contains_key(q) && w2.m[q].input == t.reqs[q].input && w2.m[q].resolved_seed
            == t.reqs[q].resolved_seed
        &&& t.reqs[q].last matches Some(l) && l.0 < d.steps.len() && is_first_out(
            t,
            d,
            lk,
            q,
            l,
            StepId(w2.m[q].first_out),
        )
    } by {
        assert(w2.m[q] == entry_next(w.m, t, d, lk, q));
        if w.m.contains_key(q) {
            lemma_old_entry(w, w2, lk, t, q);
        } else {
            lemma_new_entry(w.m, w2, lk, t, q);
            assert(last_ok(t, q)) by {
                reveal(step_owners_ok);
            }
        }
    }
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies w2.m.contains_key(q)
        && same_request(w2.m[q], w.m[q]) && w.m[q].own.subset_of(w2.m[q].own) by {
        lemma_old_entry(w, w2, lk, t, q);
        assert(w2.m[q] == entry_next(w.m, t, d, lk, q));
    }
}

/// **The table after a call is right**, and every request keeps its entry, for a run `w2` that has
/// the first steps of the lines `t`. Some of them may be new since `w`, or none: a call may have
/// submitted less than it was given.
pub proof fn lemma_table_next(w: Served, w2: Served, lk: LinksV, t: LineageLog)
    requires
        table_right(w, lk, t),
        w2.r.step_graph.steps.len() <= t.steps.len(),
        step_owners_ok(
            record_below(t, w2.r.step_graph.steps.len()),
            w2.r.step_graph,
            lk.input_edge,
        ),
        w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps),
        w2.m == table_next(w.m, record_below(t, w2.r.step_graph.steps.len()), w2.r.step_graph, lk),
    ensures
        table_right(w2, lk, t),
        requests_kept(w.m, w2.m),
        table_whole(w2, lk, t),
{
    let (n0, n) = (w.r.step_graph.steps.len(), w2.r.step_graph.steps.len());
    let tn = record_below(t, n);
    assert(says_same(t, tn, n0)) by {
        reveal(says_same);
        assert(first_lines(tn, n0).steps =~= first_lines(t, n0).steps);
    }
    lemma_table_stays(w, w, lk, t, tn);
    lemma_table_whole(w, w2, lk, tn);
    assert(says_same(tn, t, n)) by {
        reveal(says_same);
        assert(first_lines(tn, n).steps =~= first_lines(t, n).steps);
    }
    lemma_table_stays(w2, w2, lk, tn, t);
    assert(table_whole(w2, lk, t)) by {
        reveal(table_whole);
        reveal(table_next);
        assert forall|q: ReqId|
            t.reqs.contains_key(q) && #[trigger] has_first(
                tn,
                w2.r.step_graph,
                lk,
                q,
            ) implies w2.m.contains_key(q) by {}
    }
}

/// **No request is missing from the table**: it contains every one that has taken in its input and
/// whose first output step is in the run. `table_right` does not say this, since it holds of an
/// empty table.
#[verifier::opaque]
pub open spec fn table_whole(w: Served, lk: LinksV, t: LineageLog) -> bool {
    forall|q: ReqId|
        t.reqs.contains_key(q) && #[trigger] has_first(
            record_below(t, w.r.step_graph.steps.len()),
            w.r.step_graph,
            lk,
            q,
        ) ==> w.m.contains_key(q)
}

/// **The request of a step that ran is in the table**, for a step `x` that is not a client's, or
/// that took in the last input row if that is the first output step. `x` is one of its own steps.
/// The first output step in the table is also the first among all the steps that `s` has linked,
/// including those that did not run, so a step noted as the first one is the table's.
pub proof fn lemma_noted_request(s: Lineage, w: Served, lk: LinksV, x: StepId)
    requires
        s.inv() && links_of(s.schema(), lk),
        !lk.input_first ==> lk.input_stage != lk.first_stage && lk.input_stage != lk.stage,
        w.r.step_graph.steps.is_prefix_of(s.step_graph().steps),
        table_right(w, lk, s.requests()),
        table_whole(w, lk, s.requests()),
        x.0 < w.r.step_graph.steps.len(),
        line(s.requests().steps, x).req is Some,
        line(s.requests().steps, x).is_client() ==> lk.input_first && s.requests().reqs[line(
            s.requests().steps,
            x,
        ).req->0].last == Some(x),
    ensures
        ({
            let (t, q) = (s.requests(), line(s.requests().steps, x).req->0);
            &&& t.reqs.contains_key(q) && has_first(
                record_below(t, w.r.step_graph.steps.len()),
                w.r.step_graph,
                lk,
                q,
            )
            &&& w.m.contains_key(q) && w.m[q].own.contains(x)
            &&& is_first_out(t, s.step_graph(), lk, q, t.reqs[q].last->0, StepId(w.m[q].first_out))
        }),
{
    let (t, d, d0, n) = (s.requests(), s.step_graph(), w.r.step_graph, w.r.step_graph.steps.len());
    let (q, t0, tn) = (line(t.steps, x).req->0, first_lines(t, n), record_below(t, n));
    let l = t.reqs[q].last->0;
    let f = s.lemma_request_begun(lk, x);
    s.lemma_lines();
    assert(t0.steps =~= t.steps.subrange(0, n as int));
    assert(tn.steps == t0.steps);
    // The step that the lineage gives is also in the run's lines, so the table has the request.
    assert(d0.steps[f.0 as int] == d.steps.subrange(0, n as int)[f.0 as int]);
    assert(line(tn.steps, f) == line(t.steps, f));
    assert(tn.reqs[q].last == Some(l));
    assert(first_out_ok(tn, d0, lk, q, l, f));
    assert(has_first(tn, d0, lk, q));
    reveal(table_whole);
    assert(w.m.contains_key(q));
    // The table's entry is computed from the same lines.
    reveal(table_right);
    reveal(map_agrees);
    reveal(entry_agrees);
    assert(entry_agrees(w, lk, t0, q, w.m[q]));
    lemma_first_grows((t0, d0), (t, d), lk, q, l, StepId(w.m[q].first_out));
    lemma_chain_extends(d0, d, lk.input_edge, l);
    assert(line(t0.steps, x) == line(t.steps, x) && line(t0.steps, l) == line(t.steps, l));
}

/// **A step belongs to at most one request**: the lines of a request's own steps name it, and a
/// line names at most one request.
pub proof fn lemma_owned_once(w: Served, lk: LinksV, t: LineageLog)
    requires
        table_right(w, lk, t),
    ensures
        owned_once(w.m),
{
    reveal(owned_once);
    reveal(table_right);
    reveal(map_agrees);
    reveal(entry_agrees);
    let t0 = first_lines(t, w.r.step_graph.steps.len());
    assert forall|q1: ReqId, q2: ReqId, s: StepId|
        w.m.contains_key(q1) && w.m.contains_key(q2) && #[trigger] w.m[q1].own.contains(s)
            && #[trigger] w.m[q2].own.contains(s) implies q1 == q2 by {
        assert(entry_agrees(w, lk, t0, q1, w.m[q1]) && entry_agrees(w, lk, t0, q2, w.m[q2]));
        assert(line(t0.steps, s).req == Some(q1) && line(t0.steps, s).req == Some(q2));
    }
}

/// **Each step of the run belongs to at most one request, and a request's first output step is its
/// own.** This holds as soon as the run has the steps of its records, not only once they are
/// collected.
pub proof fn lemma_table_placed(s: Lineage, w: Served, lk: LinksV)
    requires
        s.inv(),
        w.r.step_graph.steps.is_prefix_of(s.step_graph().steps),
        table_right(w, lk, s.requests()),
    ensures
        steps_placed(w),
{
    let (t, d0, n) = (s.requests(), w.r.step_graph, w.r.step_graph.steps.len());
    let t0 = first_lines(t, n);
    s.lemma_lines();
    lemma_owned_once(w, lk, t);
    reveal(table_right);
    reveal(map_agrees);
    reveal(entry_agrees);
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies w.m[q].first_out < n
        && w.m[q].own.contains(StepId(w.m[q].first_out)) by {
        assert(entry_agrees(w, lk, t0, q, w.m[q]));
        let (l, f) = (t.reqs[q].last->0, StepId(w.m[q].first_out));
        let c = edge_chain(d0, lk.input_edge, l);
        assert(last_ok(t, q)) by {
            reveal(step_owners_ok);
        }
        assert(line(t0.steps, l) == line(t.steps, l));
        lemma_chain_rises(d0, lk.input_edge, l);
        let base = w.m[q].base as int;
        assert(c[base].0 <= c[c.len() - 1].0);
        if lk.input_first {
            assert(c.contains(l)) by {
                assert(c[c.len() - 1] == l);
            }
        } else {
            assert(l.0 < f.0);
            assert(!c.contains(f)) by {
                if c.contains(f) {
                    let i = choose|i: int| 0 <= i < c.len() && c[i] == f;
                    assert(c[i].0 <= c[c.len() - 1].0);
                }
            }
        }
    }
    assert forall|q: ReqId, x: StepId|
        w.m.contains_key(q) && #[trigger] w.m[q].own.contains(x) implies x.0 < n by {
        assert(entry_agrees(w, lk, t0, q, w.m[q]));
    }
    reveal(steps_placed);
}

/// **What the line of a request's own step says**: it names the request, whose input and seed are
/// those of the table. If the first output step takes in the last row, that step is the last of its
/// input.
pub proof fn lemma_own_line(w: Served, lk: LinksV, t: LineageLog, q: ReqId, x: StepId)
    requires
        table_right(w, lk, t),
        w.r.step_graph.steps.len() <= t.steps.len(),
        w.m.contains_key(q) && w.m[q].own.contains(x),
    ensures
        x.0 < w.r.step_graph.steps.len() && line(t.steps, x).req == Some(q),
        t.reqs.contains_key(q) && w.m[q].input == t.reqs[q].input && w.m[q].resolved_seed
            == t.reqs[q].resolved_seed,
        lk.input_first ==> t.reqs[q].last == Some(StepId(w.m[q].first_out)),
{
    reveal(table_right);
    reveal(map_agrees);
    reveal(entry_agrees);
    let t0 = first_lines(t, w.r.step_graph.steps.len());
    assert(entry_agrees(w, lk, t0, q, w.m[q]));
    assert(line(t0.steps, x) == line(t.steps, x));
}

/// **A request whose first output step is an old one was in the table before**, if no request got
/// its last input step since.
pub proof fn lemma_first_seen(
    w: (Served, Served),
    lk: LinksV,
    t: LineageLog,
    t2: LineageLog,
    q: ReqId,
)
    requires
        table_whole(w.0, lk, t) && table_right(w.1, lk, t2),
        w.0.r.step_graph.steps.is_prefix_of(w.1.r.step_graph.steps),
        w.0.r.step_graph.steps.len() <= t.steps.len() && w.1.r.step_graph.steps.len()
            <= t2.steps.len(),
        t.steps.is_prefix_of(t2.steps) && t2.reqs == t.reqs,
        w.1.m.contains_key(q) && w.1.m[q].first_out < w.0.r.step_graph.steps.len(),
        forall|x: StepId| #[trigger]
            parent(w.1.r.step_graph, x, lk.input_edge) matches Some(p) ==> p.0 < x.0,
    ensures
        w.0.m.contains_key(q),
{
    let (d, d2, n, n2) = (
        w.0.r.step_graph,
        w.1.r.step_graph,
        w.0.r.step_graph.steps.len(),
        w.1.r.step_graph.steps.len(),
    );
    let (l, f) = (t.reqs[q].last->0, StepId(w.1.m[q].first_out));
    let (tn, t1) = (record_below(t, n), first_lines(t2, n2));
    assert(t2.reqs.contains_key(q) && t2.reqs[q].last is Some && first_out_ok(t1, d2, lk, q, l, f))
        by {
        reveal(table_right);
    }
    assert(l.0 <= f.0);
    assert(d2.steps[f.0 as int] == d.steps[f.0 as int] && t2.steps[f.0 as int]
        == t.steps[f.0 as int]);
    assert(line(tn.steps, f) == line(t1.steps, f));
    assert(tn.reqs[q].last == Some(l));
    assert(first_out_ok(tn, d, lk, q, l, f));
    assert(has_first(tn, d, lk, q));
    reveal(table_whole);
}

/// **No step of the earlier run becomes a request's own later**: a step's line says whose it is,
/// and a request in the table already has its last input step.
pub proof fn lemma_old_owner(w: Served, w2: Served, lk: LinksV, t: LineageLog, t2: LineageLog)
    requires
        table_right(w, lk, t) && table_right(w2, lk, t2),
        w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps),
        w.r.step_graph.steps.len() <= t.steps.len() && w2.r.step_graph.steps.len()
            <= t2.steps.len(),
        t.steps.is_prefix_of(t2.steps) && reqs_later(t, t2),
    ensures
        forall|q: ReqId, s: StepId|
            w.m.contains_key(q) && w2.m.contains_key(q) && s.0 < w.r.step_graph.steps.len()
                && #[trigger] w2.m[q].own.contains(s) ==> w.m[q].own.contains(s),
{
    let (d, d2, n, n2) = (
        w.r.step_graph,
        w2.r.step_graph,
        w.r.step_graph.steps.len(),
        w2.r.step_graph.steps.len(),
    );
    let (t0, t1) = (first_lines(t, n), first_lines(t2, n2));
    reveal(table_right);
    reveal(map_agrees);
    reveal(entry_agrees);
    assert forall|q: ReqId, s: StepId|
        w.m.contains_key(q) && w2.m.contains_key(q) && s.0 < n && #[trigger] w2.m[q].own.contains(
            s,
        ) implies w.m[q].own.contains(s) by {
        assert(entry_agrees(w, lk, t0, q, w.m[q]) && entry_agrees(w2, lk, t1, q, w2.m[q]));
        let l = t.reqs[q].last->0;
        assert(t2.reqs[q].last == Some(l)) by {
            reveal(reqs_later);
        }
        lemma_chain_extends(d, d2, lk.input_edge, l);
        assert(t2.steps[s.0 as int] == t.steps[s.0 as int] && t2.steps[l.0 as int]
            == t.steps[l.0 as int]);
        assert(line(t1.steps, s) == line(t0.steps, s) && line(t1.steps, l) == line(t0.steps, l));
    }
}

/// Control: a table in which step `s` is the own step of two requests is not right.
proof fn lemma_step_shared_refused(
    w: Served,
    lk: LinksV,
    t: LineageLog,
    q1: ReqId,
    q2: ReqId,
    s: StepId,
)
    requires
        q1 != q2 && w.m.contains_key(q1) && w.m.contains_key(q2),
        w.m[q1].own.contains(s) && w.m[q2].own.contains(s),
    ensures
        !table_right(w, lk, t),
{
    if table_right(w, lk, t) {
        reveal(owned_once);
        lemma_owned_once(w, lk, t);
    }
}

/// **Every step that ran depends on the load**: step 0 is the load's, and each later one is of
/// another stage and has step 0 as its parent on the load edge.
pub proof fn lemma_steps_loaded(s: Lineage, w: Served, lk: LinksV)
    requires
        s.inv() && links_of(s.schema(), lk),
        w.r.step_graph.steps.is_prefix_of(s.step_graph().steps) && w.r.step_graph.group
            == s.step_graph().group && s.no_group_crosses(w.r.step_graph.steps.len()),
    ensures
        step_graph_wf(w.r.step_graph) && w.r.step_graph.group == lk.input_edge,
        w.r.step_graph.steps.len() > 0 ==> w.r.step_graph.steps[0].stage == lk.load_stage,
        forall|x: StepId|
            0 < x.0 < w.r.step_graph.steps.len() ==> w.r.step_graph.steps[x.0 as int].stage
                != lk.load_stage && #[trigger] parent(w.r.step_graph, x, lk.load_edge) == Some(
                StepId(0),
            ),
{
    let (d, d0) = (s.step_graph(), w.r.step_graph);
    assert(StageId(s.schema().load_stage as nat) == lk.load_stage && EdgeId(
        s.schema().load_edge as nat,
    ) == lk.load_edge) by {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
    }
    s.lemma_prefix_wf(d0);
    assert(schema_links(s.schema()) == step_graph_links(lk)) by {
        reveal(links_of);
    }
    s.lemma_group_edge(lk);
    if d0.steps.len() > 0 {
        s.lemma_load(StepId(0));
        assert(d0.steps[0] == d.steps.subrange(0, d0.steps.len() as int)[0]);
    }
    assert forall|x: StepId| 0 < x.0 < d0.steps.len() implies d0.steps[x.0 as int].stage
        != lk.load_stage && #[trigger] parent(d0, x, lk.load_edge) == Some(StepId(0)) by {
        s.lemma_load(x);
        assert(d0.steps[x.0 as int] == d.steps.subrange(0, d0.steps.len() as int)[x.0 as int]);
    }
}

/// **Each step that ran at an output stage is the own step of a request in the table whose first
/// output step is no later**, under a rule whose output stages are neither its input stage nor the
/// load's.
pub proof fn lemma_output_owned(s: Lineage, w: Served, lk: LinksV, x: StepId) -> (q: ReqId)
    requires
        s.inv() && links_of(s.schema(), lk),
        lk.input_stage != lk.first_stage && lk.input_stage != lk.stage,
        lk.load_stage != lk.first_stage && lk.load_stage != lk.stage,
        w.r.step_graph.steps.is_prefix_of(s.step_graph().steps),
        table_right(w, lk, s.requests()),
        table_whole(w, lk, s.requests()),
        x.0 < w.r.step_graph.steps.len(),
        output_stage(lk, w.r.step_graph.steps[x.0 as int].stage),
    ensures
        w.m.contains_key(q) && w.m[q].own.contains(x) && w.m[q].first_out <= x.0,
{
    let ln = line(s.requests().steps, x);
    assert(w.r.step_graph.steps[x.0 as int] == s.step_graph().steps.subrange(
        0,
        w.r.step_graph.steps.len() as int,
    )[x.0 as int]);
    // It is not a load step, so it belongs to some request.
    assert(StageId(s.schema().load_stage as nat) == lk.load_stage) by {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
    }
    s.lemma_steps_asked();
    assert(ln.req is Some) by {
        // A step that holds the value of an auxiliary input is of another stage.
        reveal(steps_asked);
        reveal(links_of);
        lemma_step_graph_links(lk);
        reveal(schema_links);
    }
    if ln.is_client() {
        s.lemma_client_output(lk, x);
    }
    lemma_noted_request(s, w, lk, x);
    // Some step no later than `x` may be the request's first output step, and the table's is the
    // first that may.
    let f = s.lemma_request_begun(lk, x);
    let q = ln.req->0;
    assert(first_out_ok(s.requests(), s.step_graph(), lk, q, s.requests().reqs[q].last->0, f));
    q
}

} // verus!
