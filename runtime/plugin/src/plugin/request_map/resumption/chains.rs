//! **From the one chain of the stitched run to the runs' own chains.**
//!
//! In the stitched run the first step that a later run gave comes after the steps that gave the
//! tokens before it (`ResumedRun::before`), and each other step of that run comes after the same
//! step as in the run. So the walk down the one chain from such a step is the walk down that run's
//! own chain, until it is at the place where the run began to give (`lemma_walk`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::stitch::lemma_one_giver;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, lemma_fed_one_edge};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::goes_on;

verus! {

// ---------------------------------------------------------------- Chains on one edge
/// Step `j` of a chain ends the chain's first `j + 1` steps, and it follows the step before it.
proof fn lemma_chain_at(d: StepGraph, e: EdgeId, s: StepId, j: int)
    requires
        0 <= j < edge_chain(d, e, s).len(),
    ensures
        edge_chain(d, e, edge_chain(d, e, s)[j]) == edge_chain(d, e, s).take(j + 1),
        j > 0 ==> parent(d, edge_chain(d, e, s)[j], e) == Some(edge_chain(d, e, s)[j - 1]),
    decreases s.0,
{
    let c = edge_chain(d, e, s);
    lemma_chain_rises(d, e, s);
    match parent(d, s, e) {
        Some(p) => {
            lemma_chain_step(d, e, s, p);
            lemma_chain_rises(d, e, p);
            let cp = edge_chain(d, e, p);
            if j < cp.len() {
                lemma_chain_at(d, e, p, j);
                assert(c.take(j + 1) =~= cp.take(j + 1));
            } else {
                assert(c.take(j + 1) =~= c);
            }
        },
        None => {
            lemma_chain_first(d, e, s);
            assert(c.take(1) =~= c);
        },
    }
}

/// A step whose chain is longer than one step follows another.
proof fn lemma_has_parent(d: StepGraph, e: EdgeId, s: StepId) -> (p: StepId)
    requires
        edge_chain(d, e, s).len() > 1,
    ensures
        parent(d, s, e) == Some(p) && edge_chain(d, e, s) == edge_chain(d, e, p).push(s)
            && edge_chain(d, e, p).last() == p,
{
    if parent(d, s, e) is None {
        lemma_chain_first(d, e, s);
    }
    let p = parent(d, s, e)->0;
    lemma_chain_step(d, e, s, p);
    lemma_chain_rises(d, e, p);
    p
}

// ---------------------------------------------------------------- Whose step it is
/// A step is the own step of one request only.
proof fn lemma_one_owner(w: Served, l: LinksV, p: ReqId, q: ReqId, s: StepId)
    requires
        request_map_ok(w, l) && w.m.contains_key(p) && w.m.contains_key(q) && w.m[p].own.contains(s)
            && w.m[q].own.contains(s),
    ensures
        p == q,
{
    reveal(request_map_ok);
}

/// A request's first output step is its own, and ends the chain of its input.
proof fn lemma_first_step(w: Served, l: LinksV, q: ReqId)
    requires
        request_map_ok(w, l) && l.input_first && w.m.contains_key(q),
    ensures
        w.m[q].own.contains(StepId(w.m[q].first_out)) && input_chain(
            w.r,
            l,
            StepId(w.m[q].first_out),
        ).len() == input_tokens(w.m[q].input).len(),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(took_input_tokens);
    assert(request_ok(w, l, w.m[q]));
}

/// The one later run that gave a step is the one that both readings of the notes find.
proof fn lemma_giver(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, k: int, s: StepId)
    requires
        resumption_premises(w, l, a) && gives(w, l, a, q, k, s),
    ensures
        giver_of(w, l, a, s) == Some((q, k)) && run_of_step(w, l, a, q, s) == k + 1 && 0 <= k
            < later_of(a, q).len(),
{
    lemma_steps_placed(w, l);
    assert(gives(w, l, a, (q, k).0, (q, k).1, s));
    let at = choose|at: (ReqId, int)| #[trigger] gives(w, l, a, at.0, at.1, s);
    lemma_one_giver(w, l, a, s, at, (q, k));
    let k2 = choose|k2: int| #[trigger] gives(w, l, a, q, k2, s);
    lemma_one_giver(w, l, a, s, (q, k2), (q, k));
    reveal(gives);
}

/// The later run that `run_of_step` names gave the step.
proof fn lemma_run_gives(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, s: StepId)
    requires
        run_of_step(w, l, a, q, s) > 0,
    ensures
        gives(w, l, a, q, run_of_step(w, l, a, q, s) - 1, s),
{
    let k = choose|k: int| #[trigger] gives(w, l, a, q, k, s);
    assert(k >= 0) by {
        reveal(gives);
    }
}

/// A step of a client's own run was given by no later run.
proof fn lemma_own_not_given(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, s: StepId)
    requires
        resumption_premises(w, l, a) && w.m.contains_key(q) && !is_later(a, q)
            && w.m[q].own.contains(s),
    ensures
        giver_of(w, l, a, s) is None && run_of_step(w, l, a, q, s) == 0,
{
    assert forall|p: ReqId, k: int| !#[trigger] gives(w, l, a, p, k, s) by {
        if gives(w, l, a, p, k, s) {
            reveal(gives);
            lemma_one_owner(w, l, later_of(a, p)[k].run, q, s);
            reveal(is_later);
            assert(later_of(a, p)[k].run == q);
        }
    }
    assert forall|at: (ReqId, int)| !#[trigger] gives(w, l, a, at.0, at.1, s) by {}
}

/// A step that a request has in the stitched run is its own, or one of its later runs gave it.
proof fn lemma_own_or_given(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, s: StepId)
    requires
        resumption_premises(w, l, a) && w.m.contains_key(q) && !is_later(a, q) && stitched(
            w,
            l,
            a,
        ).m[q].own.contains(s),
    ensures
        run_of_step(w, l, a, q, s) == 0 ==> w.m[q].own.contains(s) && giver_of(w, l, a, s) is None,
{
    if run_of_step(w, l, a, q, s) == 0 {
        assert forall|k: int| !#[trigger] gives(w, l, a, q, k, s) by {
            if gives(w, l, a, q, k, s) {
                lemma_giver(w, l, a, q, k, s);
            }
        }
        assert(stitched(w, l, a).m == stitched_table(w, l, a));
        assert(w.m.dom().filter(|q: ReqId| !is_later(a, q)).contains(q));
        assert(w.m[q].own.contains(s));
        lemma_own_not_given(w, l, a, q, s);
    }
}

// ---------------------------------------------------------------- The parents in the stitched run
/// `across` and `within` are both the input edge: a chain has one edge.
proof fn lemma_one_edge(w: Served, l: LinksV, a: ResumedRuns)
    requires
        resumption_premises(w, l, a),
    ensures
        l.across == l.input_edge && l.within == l.input_edge,
{
    lemma_fed_one_edge(optimized_graph(w.d), l);
}

/// A step that no later run gave has the same parents in the stitched run.
proof fn lemma_same_step(w: Served, l: LinksV, a: ResumedRuns, s: StepId, e: EdgeId)
    requires
        giver_of(w, l, a, s) is None,
    ensures
        parent(stitched(w, l, a).r.step_graph, s, e) == parent(w.r.step_graph, s, e),
{
    if s.0 < w.r.step_graph.steps.len() {
        assert(StepId(s.0 as int as nat) == s);
        assert(stitched(w, l, a).r.step_graph.steps[s.0 as int]
            == w.r.step_graph.steps[s.0 as int]);
    }
}

/// The parent, in the stitched run, of a step that a later run gave.
proof fn lemma_given_step(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    q: ReqId,
    k: int,
    s: StepId,
    e: EdgeId,
)
    requires
        resumption_premises(w, l, a) && gives(w, l, a, q, k, s) && s.0 < w.r.step_graph.steps.len(),
    ensures
        parent(stitched(w, l, a).r.step_graph, s, e) == match stands_behind(
            w,
            l,
            later_of(a, q)[k],
            s,
            e,
        ) {
            Some(p) => if p.0 < s.0 {
                Some(p)
            } else {
                None
            },
            None => None,
        },
{
    lemma_giver(w, l, a, q, k, s);
    assert(StepId(s.0 as int as nat) == s);
    assert(stitched(w, l, a).r.step_graph.steps[s.0 as int] == stitched_step(w, l, a, s));
}

/// **Where a step that a later run gave stands on the chain**: the first one comes after the steps
/// that gave the tokens before it, and each other one after the step that it had as its parent.
proof fn lemma_given_behind(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    q: ReqId,
    k: int,
    s: StepId,
    p: StepId,
)
    requires
        resumption_premises(w, l, a) && gives(w, l, a, q, k, s) && parent(
            stitched(w, l, a).r.step_graph,
            s,
            l.input_edge,
        ) == Some(p),
    ensures
        ({
            let (x, c) = (later_of(a, q)[k], input_chain(w.r, l, s));
            c.len() == x.before.len() + 1 && p == x.before.last() || c.len() > x.before.len() + 1
                && c == input_chain(w.r, l, p).push(s)
        }),
{
    let (x, c, e) = (later_of(a, q)[k], input_chain(w.r, l, s), l.input_edge);
    let b = x.before.len() as int;
    assert(0 <= x.first_at() < b < c.len()) by {
        reveal(gives);
    }
    let t = lemma_has_parent(w.r.step_graph, e, s);
    lemma_given_step(w, l, a, q, k, s, e);
    lemma_chain_rises(w.r.step_graph, e, s);
    let n = c.len() - 2;
    assert(c[n] == t);
    if n < b {
        assert(c[n] == t && 0 <= n < b);
        let i = choose|i: int| 0 <= i < x.before.len() && #[trigger] c[i] == t;
        assert(i == n) by {
            if i < n {
                assert(c[i].0 < c[n].0);
            }
            if n < i {
                assert(c[n].0 < c[i].0);
            }
        }
        assert(stands_behind(w, l, x, s, e) == Some(x.before[n]));
    } else {
        assert forall|i: int| 0 <= i < x.before.len() implies #[trigger] c[i] != t by {
            assert(c[i].0 < c[n].0);
        }
        assert(stands_behind(w, l, x, s, e) == Some(t));
    }
}

// ---------------------------------------------------------------- The one chain
/// Two steps of the one chain, one right after the other.
proof fn lemma_next(w: Served, rule: ClaimRule, a: ResumedRuns, x: GivenChain, i: int)
    requires
        one_chain(w, rule, a, x) && 0 < i < x.steps.len(),
    ensures
        parent(stitched(w, rule.links, a).r.step_graph, x.steps[i], rule.links.input_edge) == Some(
            x.steps[i - 1],
        ) && x.steps[i - 1].0 < x.steps[i].0,
        goes_on(stitched(w, rule.links, a), rule.links, x.steps[i], x.steps[i - 1], x.outs[i - 1]),
{
    lemma_one_edge(w, rule.links, a);
    reveal(chain_ok);
    assert(goes_on(
        stitched(w, rule.links, a),
        rule.links,
        x.steps[i],
        x.steps[i - 1],
        x.outs[i - 1],
    ));
}

/// Each step of the one chain is one that the request has in the stitched run, and the first is the
/// first output step of its own run.
proof fn lemma_on_chain(w: Served, rule: ClaimRule, a: ResumedRuns, x: GivenChain, i: int)
    requires
        one_chain(w, rule, a, x) && 0 <= i < x.steps.len(),
    ensures
        x.steps.len() == x.outs.len() && x.steps[0] == StepId(w.m[x.q].first_out) && run_of_step(
            w,
            rule.links,
            a,
            x.q,
            x.steps[0],
        ) == 0,
        run_of_step(w, rule.links, a, x.q, x.steps[i]) == 0 ==> w.m[x.q].own.contains(x.steps[i])
            && giver_of(w, rule.links, a, x.steps[i]) is None,
        rule.valid.contains(x.outs[i]) && gave(w, rule.links, x.steps[i], x.outs[i]),
{
    let (l, z) = (rule.links, stitched(w, rule.links, a));
    reveal(chain_ok);
    reveal(gave);
    assert(z.m[x.q].own.contains(x.steps[i]) && gave(z, l, x.steps[i], x.outs[i]));
    assert(w.m.dom().filter(|q: ReqId| !is_later(a, q)).contains(x.q));
    lemma_own_or_given(w, l, a, x.q, x.steps[i]);
    lemma_first_step(w, l, x.q);
    lemma_own_not_given(w, l, a, x.q, x.steps[0]);
}

/// **The one chain comes after the input**: before its step `i` stand the input and the `i` steps
/// before it.
proof fn lemma_places(w: Served, rule: ClaimRule, a: ResumedRuns, x: GivenChain, k: int, i: int)
    requires
        one_chain(w, rule, a, x) && 0 <= k < later_of(a, x.q).len() && 0 <= i < x.steps.len(),
    ensures
        ({
            let (f, c) = (
                later_of(a, x.q)[k].first_at(),
                input_chain(stitched(w, rule.links, a).r, rule.links, x.steps[i]),
            );
            f >= 0 && c.len() == f + 1 + i && forall|j: int|
                0 <= j <= i ==> #[trigger] c[f + j] == x.steps[j]
        }),
    decreases i,
{
    let (l, z, b) = (rule.links, stitched(w, rule.links, a), later_of(a, x.q)[k]);
    let (f, d) = (b.first_at(), z.r.step_graph);
    let c = input_chain(z.r, l, x.steps[i]);
    lemma_on_chain(w, rule, a, x, i);
    if i == 0 {
        assert(later_at(w, l, a, x.q, k)) by {
            reveal(later_right);
        }
        reveal(later_at);
        lemma_first_step(w, l, x.q);
        lemma_chain_rises(w.r.step_graph, l.input_edge, x.steps[0]);
        lemma_chain_at(d, l.input_edge, b.before.last(), f);
        assert(c == b.before.take(f + 1));
        assert(c[f + 0] == x.steps[0]);
    } else {
        lemma_places(w, rule, a, x, k, i - 1);
        lemma_next(w, rule, a, x, i);
        lemma_chain_step(d, l.input_edge, x.steps[i], x.steps[i - 1]);
        let c0 = input_chain(z.r, l, x.steps[i - 1]);
        assert forall|j: int| 0 <= j <= i implies #[trigger] c[f + j] == x.steps[j] by {
            if j < i {
                assert(c0[f + j] == x.steps[j]);
            }
        }
    }
}

/// What the notes say of the first output step's place: the same for each later run.
proof fn lemma_noted(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, k: int)
    requires
        resumption_premises(w, l, a) && 0 <= k < later_of(a, q).len(),
    ensures
        later_at(w, l, a, q, k) && later_of(a, q)[k].outs.len() > 0 && later_of(a, q)[k].first_at()
            + 1 == input_tokens(w.m[q].input).len(),
{
    reveal(later_right);
    reveal(later_at);
}

/// **The walk down the one chain is the walk down the later run's own**: from a step `x.steps[j]`
/// whose own chain goes through the first output step of later run `k`, down to where that run
/// began to give. The run began after the tokens that were delivered before, and its first step
/// there comes after the last step that the run was noted with.
proof fn lemma_walk(w: Served, rule: ClaimRule, a: ResumedRuns, x: GivenChain, k: int, j: int)
    requires
        one_chain(w, rule, a, x) && 0 <= k < later_of(a, x.q).len() && 0 <= j < x.steps.len(),
        ({
            let (b, c) = (later_of(a, x.q)[k], input_chain(w.r, rule.links, x.steps[j]));
            w.m.contains_key(b.run) && 0 <= b.first_at() < c.len() && c[b.first_at()] == StepId(
                w.m[b.run].first_out,
            )
        }),
    ensures
        ({
            let (b, c) = (later_of(a, x.q)[k], input_chain(w.r, rule.links, x.steps[j]));
            let m = b.outs.len();
            &&& 0 < m <= j && c.len() == b.first_at() + 1 + j && x.steps[m - 1] == b.before.last()
            &&& forall|i: int| m <= i <= j ==> #[trigger] c[b.first_at() + i] == x.steps[i]
        }),
    decreases j,
{
    let (q, l, b, s) = (x.q, rule.links, later_of(a, x.q)[k], x.steps[j]);
    let (d, e, f) = (w.r.step_graph, l.input_edge, b.first_at());
    let (c, m) = (input_chain(w.r, l, s), b.outs.len());
    let g = StepId(w.m[b.run].first_out);
    lemma_noted(w, l, a, q, k);
    lemma_on_chain(w, rule, a, x, j);
    lemma_first_step(w, l, b.run);
    lemma_first_step(w, l, q);
    lemma_chain_rises(d, e, s);
    // No step of the client's own run is that first output step.
    assert(!w.m[q].own.contains(g)) by {
        if w.m[q].own.contains(g) {
            lemma_one_owner(w, l, b.run, q, g);
            reveal(is_later);
            assert(later_of(a, q)[k].run == q);
        }
    }
    let r = run_of_step(w, l, a, q, s);
    if j == 0 {
        assert(c[f] == s);
    } else {
        let t = x.steps[j - 1];
        let ct = input_chain(w.r, l, t);
        lemma_next(w, rule, a, x, j);
        if r > 0 {
            lemma_run_gives(w, l, a, q, s);
            let k2 = r - 1;
            let b2 = later_of(a, q)[k2];
            assert(k2 == k) by {
                assert(0 <= k2 < later_of(a, q).len()) by {
                    reveal(gives);
                }
                lemma_noted(w, l, a, q, k2);
                assert(w.m.contains_key(b2.run) && c[f] == StepId(w.m[b2.run].first_out)) by {
                    reveal(gives);
                }
                lemma_first_step(w, l, b2.run);
                lemma_one_owner(w, l, b.run, b2.run, g);
                reveal(later_right);
            }
            lemma_given_behind(w, l, a, q, k, s, t);
        } else {
            lemma_same_step(w, l, a, s, e);
            lemma_chain_step(d, e, s, t);
            assert(f < ct.len()) by {
                if f == ct.len() {
                    assert(c[f] == s);
                }
            }
        }
        if r > 0 && c.len() == b.before.len() + 1 {
            assert(input_chain(stitched(w, l, a).r, l, t) == b.before) by {
                reveal(later_at);
            }
            lemma_places(w, rule, a, x, k, j - 1);
            assert(m == j);
            assert(c[f + j] == s);
        } else {
            assert(c == ct.push(s));
            assert(f < ct.len()) by {
                assert(r > 0 ==> f < b.before.len());
            }
            assert(ct[f] == g);
            lemma_walk(w, rule, a, x, k, j - 1);
            assert forall|i: int| m <= i <= j implies #[trigger] c[f + i] == x.steps[i] by {
                if i < j {
                    assert(ct[f + i] == x.steps[i]);
                }
            }
        }
    }
}

/// A step that a later run gave has that run's first output step on its chain.
proof fn lemma_walk_from(w: Served, rule: ClaimRule, a: ResumedRuns, x: GivenChain, j: int) -> (k:
    int)
    requires
        one_chain(w, rule, a, x) && 0 <= j < x.steps.len() && run_of_step(
            w,
            rule.links,
            a,
            x.q,
            x.steps[j],
        ) > 0,
    ensures
        ({
            let (b, c) = (later_of(a, x.q)[k], input_chain(w.r, rule.links, x.steps[j]));
            &&& k == run_of_step(w, rule.links, a, x.q, x.steps[j]) - 1 && 0 <= k < later_of(
                a,
                x.q,
            ).len()
            &&& gives(w, rule.links, a, x.q, k, x.steps[j])
            &&& 0 < b.outs.len() <= j && c.len() == b.first_at() + 1 + j && x.steps[b.outs.len()
                - 1] == b.before.last()
            &&& forall|i: int|
                b.outs.len() <= i <= j ==> #[trigger] c[b.first_at() + i] == x.steps[i]
        }),
{
    let k = run_of_step(w, rule.links, a, x.q, x.steps[j]) - 1;
    lemma_run_gives(w, rule.links, a, x.q, x.steps[j]);
    assert(0 <= k < later_of(a, x.q).len() && w.m.contains_key(later_of(a, x.q)[k].run)) by {
        reveal(gives);
    }
    assert({
        let (b, c) = (later_of(a, x.q)[k], input_chain(w.r, rule.links, x.steps[j]));
        0 <= b.first_at() < c.len() && c[b.first_at()] == StepId(w.m[b.run].first_out)
    }) by {
        reveal(gives);
    }
    lemma_walk(w, rule, a, x, k, j);
    k
}

/// A later run began after no fewer tokens than each run before it.
proof fn lemma_more_words(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, i: int, k: int)
    requires
        resumption_premises(w, l, a) && 0 <= i <= k < later_of(a, q).len(),
    ensures
        later_of(a, q)[i].outs.len() <= later_of(a, q)[k].outs.len(),
    decreases k,
{
    if i < k {
        lemma_more_words(w, l, a, q, i, k - 1);
        lemma_noted(w, l, a, q, k - 1);
        lemma_noted(w, l, a, q, k);
        reveal(later_at);
        assert(later_of(a, q)[k - 1].before.is_prefix_of(later_of(a, q)[k].before));
    }
}

/// **The runs follow one another along the chain**: the first step is of the request's own run.
/// Where run `r` begins, at place `m`, exactly `m` tokens had been delivered when the request was
/// preempted for it, and the step before is of an earlier run.
pub proof fn lemma_runs_follow(
    w: Served,
    rule: ClaimRule,
    a: ResumedRuns,
    x: GivenChain,
    n: int,
) -> (m: int)
    requires
        one_chain(w, rule, a, x) && 0 < n <= x.steps.len(),
    ensures
        ({
            let r = run_of_step(w, rule.links, a, x.q, x.steps[n - 1]);
            &&& 0 <= m < n && r <= later_of(a, x.q).len() && (m == 0 <==> r == 0)
            &&& m > 0 ==> m == later_of(a, x.q)[r - 1].outs.len() && run_of_step(
                w,
                rule.links,
                a,
                x.q,
                x.steps[m - 1],
            ) < r
        }),
{
    let l = rule.links;
    if run_of_step(w, l, a, x.q, x.steps[n - 1]) == 0 {
        0
    } else {
        let k = lemma_walk_from(w, rule, a, x, n - 1);
        let m = later_of(a, x.q)[k].outs.len() as int;
        if run_of_step(w, l, a, x.q, x.steps[m - 1]) > 0 {
            let i = lemma_walk_from(w, rule, a, x, m - 1);
            if k <= i {
                lemma_more_words(w, l, a, x.q, k, i);
            }
        }
        m
    }
}

// ---------------------------------------------------------------- A run's own steps
/// **If an own step of a request comes right after a step that is later than its first output step,
/// that step is its own too**, in a graph without padding.
proof fn lemma_own_behind(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, s: StepId, p: StepId)
    requires
        resumption_premises(w, l, a) && w.m.contains_key(q) && w.m[q].own.contains(s),
        parent(w.r.step_graph, s, l.input_edge) == Some(p) && w.m[q].first_out < p.0,
    ensures
        w.m[q].own.contains(p),
{
    let (e, f, c) = (l.input_edge, StepId(w.m[q].first_out), chain_of(w.r, l, w.m[q]));
    assert(e != l.load_edge && !aux_input_edge(l, e)) by {
        reveal(links_ok);
        reveal(weights_loaded);
        reveal(aux_input_kinds_ok);
    }
    lemma_chain_rises(w.r.step_graph, e, f);
    assert(!c.contains(p)) by {
        if c.contains(p) {
            let i = choose|i: int| 0 <= i < c.len() && c[i] == p;
            assert(c[i].0 <= c.last().0);
        }
    }
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(parents_stay);
    reveal(parents_in);
    assert(request_ok(w, l, w.m[q]));
    assert(parents_in(w, l, w.m[q].input, s, |p: StepId| w.m[q].own.contains(p) || c.contains(p)));
}

/// Each step of an own step's chain, from the first output step on, is the request's own too.
proof fn lemma_own_from(w: Served, l: LinksV, a: ResumedRuns, q: ReqId, s: StepId, f: int, j: int)
    requires
        resumption_premises(w, l, a) && w.m.contains_key(q) && w.m[q].own.contains(s),
        0 <= f <= j < input_chain(w.r, l, s).len() && input_chain(w.r, l, s)[f] == StepId(
            w.m[q].first_out,
        ),
    ensures
        w.m[q].own.contains(input_chain(w.r, l, s)[j]),
    decreases input_chain(w.r, l, s).len(),
{
    let (d, e, c) = (w.r.step_graph, l.input_edge, input_chain(w.r, l, s));
    lemma_chain_rises(d, e, s);
    if j < c.len() - 1 {
        let p = lemma_has_parent(d, e, s);
        let cp = input_chain(w.r, l, p);
        assert(c[c.len() - 2] == p && cp[f] == c[f] && cp[j] == c[j]);
        if f == c.len() - 2 {
            lemma_first_step(w, l, q);
        } else {
            assert(c[f].0 < c[c.len() - 2].0);
            lemma_own_behind(w, l, a, q, s, p);
        }
        lemma_own_from(w, l, a, q, p, f, j);
    }
}

/// The stage of a step of the graph.
spec fn stage_of(w: Served, s: StepId) -> StageId {
    w.r.step_graph.steps[s.0 as int].stage
}

/// A step has its stage in the stitched run.
proof fn lemma_same_stage(w: Served, l: LinksV, a: ResumedRuns, s: StepId)
    ensures
        s.0 < w.r.step_graph.steps.len() ==> stage_of(stitched(w, l, a), s) == stage_of(w, s),
{
    if s.0 < w.r.step_graph.steps.len() {
        assert(StepId(s.0 as int as nat) == s);
        assert(stitched(w, l, a).r.step_graph.steps[s.0 as int] == stitched_step(w, l, a, s));
    }
}

/// The steps of the one chain come in rising order.
proof fn lemma_chain_up(w: Served, rule: ClaimRule, a: ResumedRuns, x: GivenChain, i: int, j: int)
    requires
        one_chain(w, rule, a, x) && 0 <= i < j < x.steps.len(),
    ensures
        x.steps[i].0 < x.steps[j].0,
    decreases j,
{
    lemma_next(w, rule, a, x, j);
    if i < j - 1 {
        lemma_chain_up(w, rule, a, x, i, j - 1);
    }
}

/// Each step before one of the client's own run is of that run.
proof fn lemma_first_run_down(
    w: Served,
    rule: ClaimRule,
    a: ResumedRuns,
    x: GivenChain,
    n: int,
    i: int,
)
    requires
        one_chain(w, rule, a, x) && 0 <= i < n <= x.steps.len() && run_of_step(
            w,
            rule.links,
            a,
            x.q,
            x.steps[n - 1],
        ) == 0,
    ensures
        run_of_step(w, rule.links, a, x.q, x.steps[i]) == 0,
    decreases n - i,
{
    let (l, q) = (rule.links, x.q);
    lemma_on_chain(w, rule, a, x, i);
    if 0 < i < n - 1 {
        let s = x.steps[i + 1];
        lemma_first_run_down(w, rule, a, x, n, i + 1);
        lemma_on_chain(w, rule, a, x, i + 1);
        lemma_next(w, rule, a, x, i + 1);
        lemma_same_step(w, l, a, s, l.input_edge);
        lemma_chain_up(w, rule, a, x, 0, i);
        lemma_own_behind(w, l, a, q, s, x.steps[i]);
        lemma_own_not_given(w, l, a, q, x.steps[i]);
    }
}

/// Two steps that no later run gave have the same parents in the run, on the edges that the rule
/// keeps, if they have in the stitched run.
proof fn lemma_kept_in_run(w: Served, l: LinksV, a: ResumedRuns, s: StepId, p: StepId)
    requires
        giver_of(w, l, a, s) is None && giver_of(w, l, a, p) is None,
        keeps_parents(stitched(w, l, a).r.step_graph, s, p, l.kept),
    ensures
        keeps_parents(w.r.step_graph, s, p, l.kept),
{
    reveal(keeps_parents);
    assert forall|k: int| 0 <= k < l.kept.len() implies parent(
        w.r.step_graph,
        s,
        #[trigger] l.kept[k],
    ) == parent(w.r.step_graph, p, l.kept[k]) by {
        lemma_same_step(w, l, a, s, l.kept[k]);
        lemma_same_step(w, l, a, p, l.kept[k]);
    }
}

/// Before the first later run, each step of the one chain goes on in the run itself from the one
/// before it.
proof fn lemma_first_run_next(
    w: Served,
    rule: ClaimRule,
    a: ResumedRuns,
    x: GivenChain,
    n: int,
    i: int,
)
    requires
        one_chain(w, rule, a, x) && 0 < i < n <= x.steps.len() && run_of_step(
            w,
            rule.links,
            a,
            x.q,
            x.steps[n - 1],
        ) == 0,
    ensures
        goes_on(w, rule.links, x.steps[i], x.steps[i - 1], x.outs[i - 1]),
{
    let (l, z, s, p) = (rule.links, stitched(w, rule.links, a), x.steps[i], x.steps[i - 1]);
    lemma_next(w, rule, a, x, i);
    lemma_first_run_down(w, rule, a, x, n, i);
    lemma_first_run_down(w, rule, a, x, n, i - 1);
    lemma_on_chain(w, rule, a, x, i);
    lemma_on_chain(w, rule, a, x, i - 1);
    assert forall|e: EdgeId| #[trigger]
        parent(z.r.step_graph, s, e) == parent(w.r.step_graph, s, e) by {
        lemma_same_step(w, l, a, s, e);
    }
    lemma_same_stage(w, l, a, s);
    lemma_kept_in_run(w, l, a, s, p);
}

/// **Up to where the first later run begins the stitched chain is one of the run itself.**
pub proof fn lemma_first_run_chain(
    w: Served,
    rule: ClaimRule,
    a: ResumedRuns,
    x: GivenChain,
    n: int,
)
    requires
        one_chain(w, rule, a, x) && 0 <= n <= x.steps.len() && (n > 0 ==> run_of_step(
            w,
            rule.links,
            a,
            x.q,
            x.steps[n - 1],
        ) == 0),
    ensures
        chain_ok(w, rule.links, rule.valid, x.q, x.steps.take(n), x.outs.take(n)),
{
    let (l, c, outs) = (rule.links, x.steps.take(n), x.outs.take(n));
    assert(x.steps.len() == x.outs.len()) by {
        reveal(chain_ok);
    }
    if n > 0 {
        lemma_on_chain(w, rule, a, x, 0);
    }
    assert forall|i: int| 0 <= i < c.len() implies w.m[x.q].own.contains(#[trigger] c[i])
        && rule.valid.contains(outs[i]) && gave(w, l, c[i], outs[i]) by {
        lemma_first_run_down(w, rule, a, x, n, i);
        lemma_on_chain(w, rule, a, x, i);
    }
    assert forall|i: int| 0 < i < c.len() implies goes_on(
        w,
        l,
        #[trigger] c[i],
        c[i - 1],
        outs[i - 1],
    ) by {
        lemma_first_run_next(w, rule, a, x, n, i);
    }
    reveal(chain_ok);
}

/// Two outputs that one step gave have one meaning.
proof fn lemma_gave_one(w: Served, l: LinksV, s: StepId, u: TensorDataV, v: TensorDataV)
    requires
        emitted_once(w.r.emitted) && gave(w, l, s, u) && gave(w, l, s, v),
    ensures
        u.meaning(w.sem.codecs) == v.meaning(w.sem.codecs),
{
    reveal(gave);
    reveal(emitted_once);
}

/// The tokens that later run `k` was noted with are those of the one chain.
proof fn lemma_delivered_same(
    w: Served,
    rule: ClaimRule,
    a: ResumedRuns,
    x: GivenChain,
    k: int,
    i: int,
)
    requires
        one_chain(w, rule, a, x) && 0 <= k < later_of(a, x.q).len() && 0 <= i < later_of(
            a,
            x.q,
        )[k].outs.len() <= x.steps.len(),
        x.steps[later_of(a, x.q)[k].outs.len() - 1] == later_of(a, x.q)[k].before.last(),
    ensures
        later_of(a, x.q)[k].outs[i].meaning(w.sem.codecs) == x.outs[i].meaning(w.sem.codecs),
{
    let (l, b) = (rule.links, later_of(a, x.q)[k]);
    let (f, m) = (b.first_at(), b.outs.len() as int);
    lemma_noted(w, l, a, x.q, k);
    lemma_places(w, rule, a, x, k, m - 1);
    reveal(later_at);
    assert(b.before == input_chain(stitched(w, l, a).r, l, x.steps[m - 1]));
    assert(b.before[f + i] == x.steps[i]);
    lemma_on_chain(w, rule, a, x, i);
    lemma_gave_one(w, l, x.steps[i], b.outs[i], x.outs[i]);
}

/// The feed edge, over which a step takes in its token on the device, is none of the edges that the
/// rule keeps.
proof fn lemma_feed_apart(g: OperatorGraph, l: LinksV)
    requires
        links_ok(g, l),
    ensures
        l.feed matches Some(fd) ==> !l.kept.contains(fd.edge),
{
    reveal(links_ok);
    reveal(device_feed_ok);
}

/// The steps that later run `k` was noted with come before each step that it gave.
proof fn lemma_noted_before(
    w: Served,
    rule: ClaimRule,
    a: ResumedRuns,
    x: GivenChain,
    k: int,
    i: int,
    j: int,
)
    requires
        one_chain(w, rule, a, x) && 0 <= k < later_of(a, x.q).len() && 0 < later_of(
            a,
            x.q,
        )[k].outs.len() <= i < x.steps.len(),
        x.steps[later_of(a, x.q)[k].outs.len() - 1] == later_of(a, x.q)[k].before.last() && 0 <= j
            < later_of(a, x.q)[k].before.len(),
    ensures
        later_of(a, x.q)[k].before[j].0 < x.steps[i].0,
{
    let b = later_of(a, x.q)[k];
    lemma_noted(w, rule.links, a, x.q, k);
    lemma_chain_rises(
        stitched(w, rule.links, a).r.step_graph,
        rule.links.input_edge,
        b.before.last(),
    );
    assert(b.before == input_chain(stitched(w, rule.links, a).r, rule.links, b.before.last())) by {
        reveal(later_at);
    }
    assert(b.before[j].0 <= b.before[b.before.len() - 1].0);
    lemma_chain_up(w, rule, a, x, b.outs.len() - 1, i);
}

/// Two steps of a later run, one right after the other from its first output step on, have the same
/// parents on the edges that the rule keeps.
proof fn lemma_keeps(w: Served, l: LinksV, b: ResumedRun, s: StepId, p: StepId)
    requires
        keeps_first(w, l, b) && w.m.contains_key(b.run) && w.m[b.run].own.contains(s)
            && w.m[b.run].own.contains(p),
        b.first_at() < input_chain(w.r, l, s).len() - 1,
        b.first_at() < input_chain(w.r, l, p).len() - 1 || p == StepId(w.m[b.run].first_out),
    ensures
        keeps_parents(w.r.step_graph, s, p, l.kept),
{
    reveal(keeps_first);
    reveal(keeps_parents);
    let g = StepId(w.m[b.run].first_out);
    assert(keeps_parents(w.r.step_graph, s, g, l.kept) && keeps_parents(
        w.r.step_graph,
        p,
        g,
        l.kept,
    ));
}

/// The feed parent of a step that a later run gave after its first one is the same in the run and
/// in the stitched run.
proof fn lemma_given_feed(w: Served, rule: ClaimRule, a: ResumedRuns, x: GivenChain, k: int, i: int)
    requires
        one_chain(w, rule, a, x) && 0 <= k < later_of(a, x.q).len() && 0 < later_of(
            a,
            x.q,
        )[k].outs.len() < i < x.steps.len(),
        gives(w, rule.links, a, x.q, k, x.steps[i]) && x.steps[later_of(a, x.q)[k].outs.len() - 1]
            == later_of(a, x.q)[k].before.last(),
    ensures
        ({
            let (z, l, s) = (stitched(w, rule.links, a), rule.links, x.steps[i]);
            (feed_parent(w.r.step_graph, l, s) is None <==> feed_parent(
                z.r.step_graph,
                l,
                s,
            ) is None) && (feed_parent(w.r.step_graph, l, s) matches Some(p) ==> feed_parent(
                z.r.step_graph,
                l,
                s,
            ) == Some(p))
        }),
{
    let (l, s, b, z) = (rule.links, x.steps[i], later_of(a, x.q)[k], stitched(w, rule.links, a));
    if let Some(fd) = l.feed {
        lemma_feed_apart(optimized_graph(w.d), l);
        lemma_next(w, rule, a, x, i);
        lemma_given_step(w, l, a, x.q, k, s, fd.edge);
        if let Some(p) = parent(w.r.step_graph, s, fd.edge) {
            let c = input_chain(w.r, l, s);
            if exists|j: int| 0 <= j < b.before.len() && #[trigger] c[j] == p {
                let j = choose|j: int| 0 <= j < b.before.len() && #[trigger] c[j] == p;
                let u = b.before[j];
                lemma_noted_before(w, rule, a, x, k, i - 1, j);
                assert(feed_parent(z.r.step_graph, l, s) == Some(u));
                assert(l.fed);
                assert(u == x.steps[i - 1]);
                assert(false);
            }
        }
    }
}

/// **Step `i` of a later run's own chain goes on from the one before it on the token that the
/// client has**: at the place of a token delivered before as the session notes it, and after these
/// places as the one chain has it.
proof fn lemma_run_goes_on(
    w: Served,
    rule: ClaimRule,
    a: ResumedRuns,
    x: GivenChain,
    k: int,
    n: int,
    i: int,
)
    requires
        one_chain(w, rule, a, x) && 0 <= k < later_of(a, x.q).len() && 0 < i < n <= x.steps.len(),
        ({
            let (b, c) = (later_of(a, x.q)[k], input_chain(w.r, rule.links, x.steps[n - 1]));
            let m = b.outs.len();
            &&& w.m.contains_key(b.run) && 0 <= b.first_at() && 0 < m < n && c.len() == b.first_at()
                + n && c[b.first_at()] == StepId(w.m[b.run].first_out)
            &&& w.m[b.run].own.contains(c[b.first_at() + i]) && w.m[b.run].own.contains(
                c[b.first_at() + i - 1],
            ) && x.steps[m - 1] == b.before.last()
            &&& forall|j: int| m <= j < n ==> #[trigger] c[b.first_at() + j] == x.steps[j]
        }),
    ensures
        ({
            let (b, c) = (later_of(a, x.q)[k], input_chain(w.r, rule.links, x.steps[n - 1]));
            let (s, p) = (c[b.first_at() + i], c[b.first_at() + i - 1]);
            goes_on(w, rule.links, s, p, x.outs[i - 1]) && (i <= b.outs.len()
                ==> coral_spec::serving::session::token_came_from_host(w, rule.links, s))
        }),
{
    let (l, q, b, e) = (rule.links, x.q, later_of(a, x.q)[k], rule.links.input_edge);
    let (f, m, c) = (b.first_at(), b.outs.len() as int, input_chain(w.r, l, x.steps[n - 1]));
    let (s, p, g) = (c[f + i], c[f + i - 1], StepId(w.m[b.run].first_out));
    lemma_one_edge(w, l, a);
    lemma_noted(w, l, a, q, k);
    lemma_chain_at(w.r.step_graph, e, x.steps[n - 1], f + i);
    lemma_chain_at(w.r.step_graph, e, x.steps[n - 1], f + i - 1);
    let (cs, cp) = (input_chain(w.r, l, s), input_chain(w.r, l, p));
    assert(cs.len() == f + i + 1 && cp.len() == f + i && cs[f] == g);
    assert(took_delivered(w, l, b) && keeps_first(w, l, b)) by {
        reveal(later_at);
    }
    assert(keeps_parents(w.r.step_graph, s, p, l.kept)) by {
        lemma_keeps(w, l, b, s, p);
    }
    if i <= m {
        lemma_delivered_same(w, rule, a, x, k, i - 1);
        reveal(took_delivered);
        assert(cs.len() - 1 - f == i);
    } else {
        assert(c[f + i] == x.steps[i] && c[f + (i - 1)] == x.steps[i - 1]);
        assert(gives(w, l, a, q, k, s)) by {
            reveal(gives);
        }
        lemma_next(w, rule, a, x, i);
        lemma_given_feed(w, rule, a, x, k, i);
        lemma_same_stage(w, l, a, s);
    }
}

/// **The last run's steps are a chain of its own**, on the tokens that the client has: the graph
/// and the tokens alone.
pub proof fn lemma_run_chain(
    w: Served,
    rule: ClaimRule,
    a: ResumedRuns,
    x: GivenChain,
    n: int,
    m: int,
)
    requires
        one_chain(w, rule, a, x) && 0 < m < n <= x.steps.len(),
        ({
            let r = run_of_step(w, rule.links, a, x.q, x.steps[n - 1]);
            0 < r <= later_of(a, x.q).len() && m == later_of(a, x.q)[r - 1].outs.len()
        }),
    ensures
        ({
            let (r, s) = (
                run_of_step(w, rule.links, a, x.q, x.steps[n - 1]),
                run_steps_to(w, rule.links, a, x.q, x.steps, n),
            );
            let p = later_of(a, x.q)[r - 1].run;
            &&& same_text(w.m, p, x.q) && s.len() == n && s[0] == StepId(w.m[p].first_out)
            &&& forall|i: int|
                0 <= i < n ==> w.m[p].own.contains(#[trigger] s[i]) && rule.valid.contains(
                    x.outs[i],
                ) && (m <= i ==> gave(w, rule.links, s[i], x.outs[i]))
            &&& forall|i: int|
                0 < i < n ==> coral_spec::serving::session::goes_on(
                    w,
                    rule.links,
                    #[trigger] s[i],
                    s[i - 1],
                    x.outs[i - 1],
                )
            &&& forall|i: int|
                0 < i <= m ==> coral_spec::serving::session::token_came_from_host(
                    w,
                    rule.links,
                    #[trigger] s[i],
                )
        }),
{
    let (l, q, s) = (rule.links, x.q, x.steps[n - 1]);
    let k = lemma_walk_from(w, rule, a, x, n - 1);
    let (b, c) = (later_of(a, q)[k], input_chain(w.r, l, s));
    let (f, t) = (b.first_at(), c.skip(b.first_at()));
    lemma_noted(w, l, a, q, k);
    assert(0 <= f && w.m.contains_key(b.run) && w.m[b.run].own.contains(s) && c[f] == StepId(
        w.m[b.run].first_out,
    )) by {
        reveal(gives);
    }
    assert(same_text(w.m, b.run, q)) by {
        reveal(later_at);
    }
    assert(run_steps_to(w, l, a, q, x.steps, n) == t);
    assert forall|i: int| 0 <= i < n implies w.m[b.run].own.contains(#[trigger] t[i])
        && rule.valid.contains(x.outs[i]) && (m <= i ==> gave(w, l, t[i], x.outs[i])) by {
        assert(t[i] == c[f + i]);
        lemma_own_from(w, l, a, b.run, s, f, f + i);
        lemma_on_chain(w, rule, a, x, i);
    }
    assert forall|i: int| 0 < i < n implies goes_on(w, l, #[trigger] t[i], t[i - 1], x.outs[i - 1])
        && (i <= m ==> coral_spec::serving::session::token_came_from_host(w, l, t[i])) by {
        assert(t[i] == c[f + i] && t[i - 1] == c[f + i - 1]);
        assert(w.m[b.run].own.contains(t[i]) && w.m[b.run].own.contains(t[i - 1]));
        lemma_run_goes_on(w, rule, a, x, k, n, i);
    }
}

} // verus!
