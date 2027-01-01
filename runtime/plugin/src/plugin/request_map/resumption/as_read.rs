//! **What a client was told, of the run as it is read** (`lemma_collecting_keeps_read`). With two
//! steps under way a step takes its token on the device, and the claim reads the run as if the host
//! had given each such token that it has read since (`seen_run`). A page of an answer that another
//! request goes on from has such steps, so its request map holds of the run as it is read alone.
//!
//! A rule keeps its log of the run as it was, and says nothing new. The one chain that it shows
//! there is carried over: **the stitched run, read, is the read run, stitched**
//! (`lemma_stitched_read`). A later run takes each delivered token from the host
//! (`took_delivered`), so its first step that takes one on the device stands behind the seam, and
//! has the step before it as its parent on both sides. What the client's own run did before it was
//! set aside is not moved at all.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::reach::kept::{
    committed_closed, first_kept_steps, goes_on_among, goes_on_kept, kept_steps, lemma_first_alone,
    lemma_output_steps_alone, lemma_pads_alone, pads_alone,
};
#[cfg(verus_keep_ghost)]
use super::client_output::lemma_collecting_keeps_runs;
#[cfg(verus_keep_ghost)]
use super::seen::lemma_given_seen;
#[cfg(verus_keep_ghost)]
use super::stitch::{lemma_one_giver, lemma_stitched_none};
#[cfg(verus_keep_ghost)]
use crate::plugin::serving::seal::rule_served;
#[cfg(verus_keep_ghost)]
use crate::plugin::step_rule::{client_output_of, steps_owned, Deliveries};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{Emission, Run};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, names_edge};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_edge, aux_input_step, step_holds_aux_input};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::follows;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{
    fed_by, feed_edge_apart, is_feed, read_of, read_over, seen_run, seen_step_graph, step_seen,
    word_at, word_out, word_over, word_read, TokenSources,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{every_word, fed_by_own_step_before, goes_on, tokens_from_own_steps};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::{
    lemma_over_is_read, lemma_read_is_out, lemma_seen_leaf, lemma_seen_parent, lemma_seen_rest,
    lemma_seen_unfed, lemma_word_feed, lemma_word_out,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::seen_rule::{
    feed_alone_in, feeds_noted, lemma_brought_same, lemma_seen_wf, reads_so, seen_of,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::segments::lemma_client_output_from_one_chain;

pub mod map;

verus! {

// ---------------------------------------------------------------- Where the tokens go
/// **A step that took its token on the device took it from the step before it** on the input edge.
#[verifier::opaque]
pub open spec fn feed_behind(w: Served, l: LinksV) -> bool {
    forall|s: StepId| #[trigger]
        feed_parent(w.r.step_graph, l, s) is Some ==> feed_parent(w.r.step_graph, l, s) == parent(
            w.r.step_graph,
            s,
            l.input_edge,
        )
}

/// The claim's own clause gives it (`tokens_from_own_steps`), where each request of the table names
/// a rule with these links.
pub proof fn lemma_feed_behind(rules: IMap<int, ClaimRule>, w: Served, l: LinksV, t: TokenSources)
    requires
        tokens_from_own_steps(rules, w, t) && fed_here(l, t),
        forall|q: ReqId| #[trigger]
            w.m.contains_key(q) ==> rules[w.m[q].input.rule.0 as int].links == l,
    ensures
        feed_behind(w, l),
{
    reveal(feed_behind);
    reveal(tokens_from_own_steps);
    reveal(fed_by_own_step_before);
    lemma_place(l, t);
    assert forall|s: StepId| #[trigger]
        feed_parent(w.r.step_graph, l, s) is Some implies feed_parent(w.r.step_graph, l, s)
        == parent(w.r.step_graph, s, l.input_edge) by {
        assert(fed_by(w.r.step_graph, t, s, 0) is Some);
        let p = fed_by(w.r.step_graph, t, s, 0)->0.step;
        let q = choose|q: ReqId| #[trigger]
            w.m.contains_key(q) && w.m[q].own.contains(s) && w.m[q].own.contains(p) && {
                let k = rules[w.m[q].input.rule.0 as int].links;
                &&& k.feed is Some && follows(w.r.step_graph, s, p, k.input_edge)
                &&& follows(w.r.step_graph, s, p, k.across) || follows(
                    w.r.step_graph,
                    s,
                    p,
                    k.within,
                )
            };
        assert(rules[w.m[q].input.rule.0 as int].links == l);
    }
}

/// `t` is the one place where a rule with links `l` takes a token on the device, and that edge has
/// no other use for it.
#[verifier::opaque]
pub open spec fn fed_here(l: LinksV, t: TokenSources) -> bool {
    &&& feed_alone_in(l, t) && t.leaf == l.input_node && t.keeps == every_word()
    &&& t.feeds.len() == 1 && l.feed is Some && t.feeds[0].edge == l.feed->0.edge
        && t.feeds[0].output == l.feed->0.from
}

/// A run that is read by one rule has it so.
pub proof fn lemma_fed_here(w: Served, l: LinksV, t: TokenSources)
    requires
        reads_so(w, l, t),
    ensures
        fed_here(l, t) && feeds_noted(w, l),
{
    reveal(reads_so);
    reveal(fed_here);
}

/// What `fed_here` says of the edges.
proof fn lemma_place(l: LinksV, t: TokenSources)
    requires
        fed_here(l, t),
    ensures
        l.feed is Some && l.fed && l.feed->0.from == l.output,
        t.leaf == l.input_node && t.feeds.len() == 1 && t.feeds[0].output == l.output,
        forall|e: EdgeId| #[trigger] is_feed(t, e) <==> e == l.feed->0.edge,
        t.feeds[0].edge == l.feed->0.edge && !l.kept.contains(l.feed->0.edge),
        l.input_edge != l.feed->0.edge && l.across != l.feed->0.edge && l.within != l.feed->0.edge
            && l.load_edge != l.feed->0.edge,
        forall|k: int|
            0 <= k < l.aux_input_kinds.len() ==> (#[trigger] l.aux_input_kinds[k]).edge
                != l.feed->0.edge && l.aux_input_kinds[k].leaf != l.input_node,
{
    reveal(fed_here);
    reveal(feed_alone_in);
    reveal(feed_edge_apart);
    let e = l.feed->0.edge;
    assert forall|x: EdgeId| #[trigger] is_feed(t, x) <==> x == e by {
        reveal(is_feed);
        assert(t.feeds[0].edge == e);
    }
    if l.kept.contains(e) {
        let k = choose|k: int| 0 <= k < l.kept.len() && l.kept[k] == e;
        assert(!is_feed(t, l.kept[k]));
    }
}

// ---------------------------------------------------------------- Two runs, read
/// The chain on an edge that is no feed edge is the same in the run as it is read.
proof fn lemma_edge_chain_read(r: Run, t: TokenSources, rd: Seq<Emission>, e: EdgeId, s: StepId)
    requires
        !is_feed(t, e),
    ensures
        edge_chain(seen_run(r, t, rd).step_graph, e, s) == edge_chain(r.step_graph, e, s),
    decreases s.0,
{
    let d = seen_run(r, t, rd).step_graph;
    lemma_seen_rest(r, t, rd);
    lemma_seen_parent(r, t, rd, s, e);
    match parent(r.step_graph, s, e) {
        Some(p) => {
            lemma_edge_chain_read(r, t, rd, e, p);
            lemma_chain_step(r.step_graph, e, s, p);
            lemma_chain_step(d, e, s, p);
        },
        None => {
            lemma_chain_first(r.step_graph, e, s);
            lemma_chain_first(d, e, s);
        },
    }
}

/// The input of a request ends at the same step, and has the same chain.
pub proof fn lemma_input_read(w: Served, l: LinksV, t: TokenSources, q: ReqSpec)
    requires
        fed_here(l, t),
    ensures
        chain_of(seen_of(w, t).r, l, q) == chain_of(w.r, l, q),
{
    lemma_place(l, t);
    let rd = w.r.emitted;
    lemma_seen_rest(w.r, t, rd);
    lemma_seen_parent(w.r, t, rd, StepId(q.first_out), l.input_edge);
    if let Some(x) = last_input(w.r, l, q) {
        lemma_edge_chain_read(w.r, t, rd, l.input_edge, x);
    }
}

/// Two runs with the same feed parents and the same outputs read the same token at each step.
proof fn lemma_same_token(r: Run, z: Run, t: TokenSources, rd: Seq<Emission>, s: StepId)
    requires
        t.feeds.len() == 1,
        parent(z.step_graph, s, t.feeds[0].edge) == parent(r.step_graph, s, t.feeds[0].edge),
    ensures
        word_read(z, t, rd, s) == word_read(r, t, rd, s),
{
    reveal(word_read);
    reveal_with_fuel(word_over, 3);
    assert(fed_by(z.step_graph, t, s, 0) == fed_by(r.step_graph, t, s, 0));
    assert(read_over(z, t, rd, s, 0) == read_over(r, t, rd, s, 0));
}

// ---------------------------------------------------------------- The seam moves no feed edge
/// What the lemmas below ask of the run as it was.
#[verifier::opaque]
spec fn told_so(w: Served, l: LinksV, a: ResumedRuns, t: TokenSources) -> bool {
    &&& steps_placed(w) && later_right(w, l, a)
    &&& fed_here(l, t) && feeds_noted(w, l) && feed_behind(w, l)
}

/// **A step that a later run gave has in the stitched run the feed parent that it had.** Its first
/// step behind the seam took its token from the host, and each later one took it from the step
/// before it, which is the run's own too.
proof fn lemma_given_feed_stays(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    t: TokenSources,
    at: (ReqId, int),
    s: StepId,
)
    requires
        told_so(w, l, a, t) && gives(w, l, a, at.0, at.1, s),
    ensures
        feed_parent(stitched(w, l, a).r.step_graph, l, s) == feed_parent(w.r.step_graph, l, s),
{
    reveal(told_so);
    lemma_place(l, t);
    let (e, x) = (l.feed->0.edge, later_of(a, at.0)[at.1]);
    assert(parent(w.r.step_graph, s, e) is Some ==> parent(w.r.step_graph, s, e) == parent(
        w.r.step_graph,
        s,
        l.input_edge,
    )) by {
        reveal(feed_behind);
        assert(feed_parent(w.r.step_graph, l, s) == parent(w.r.step_graph, s, e));
    }
    lemma_given_seen(w, l, a, at, s, e);
    if parent(w.r.step_graph, s, e) is Some && input_chain(w.r, l, s).len() == x.before.len() + 1 {
        assert(took_delivered(w, l, x)) by {
            reveal(gives);
            reveal(later_right);
            assert(later_at(w, l, a, at.0, at.1));
            reveal(later_at);
        }
        reveal(gives);
        reveal(took_delivered);
        assert(w.m[x.run].own.contains(s));
        assert(feed_parent(w.r.step_graph, l, s) is None);
    }
}

/// So has every step.
proof fn lemma_feed_stays(w: Served, l: LinksV, a: ResumedRuns, t: TokenSources, s: StepId)
    requires
        told_so(w, l, a, t),
    ensures
        feed_parent(stitched(w, l, a).r.step_graph, l, s) == feed_parent(w.r.step_graph, l, s),
{
    assert(fed_here(l, t)) by {
        reveal(told_so);
    }
    lemma_place(l, t);
    if s.0 < w.r.step_graph.steps.len() {
        if giver_of(w, l, a, s) is Some {
            let at = giver_of(w, l, a, s)->0;
            assert(gives(w, l, a, at.0, at.1, s));
            lemma_given_feed_stays(w, l, a, t, at, s);
        } else {
            assert(StepId(s.0 as int as nat) == s);
            assert(stitched(w, l, a).r.step_graph.steps[s.0 as int] == stitched_step(w, l, a, s));
        }
    }
}

/// The run as it was, stitched, reads the token at each step that it reads unstitched.
proof fn lemma_token_stays(w: Served, l: LinksV, a: ResumedRuns, t: TokenSources, s: StepId)
    requires
        told_so(w, l, a, t),
    ensures
        word_read(stitched(w, l, a).r, t, w.r.emitted, s) == word_read(w.r, t, w.r.emitted, s),
{
    assert(fed_here(l, t)) by {
        reveal(told_so);
    }
    lemma_place(l, t);
    lemma_feed_stays(w, l, a, t, s);
    lemma_same_token(w.r, stitched(w, l, a).r, t, w.r.emitted, s);
}

/// The same later run gave each step.
proof fn lemma_gives_read(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    t: TokenSources,
    q: ReqId,
    k: int,
    s: StepId,
)
    requires
        fed_here(l, t),
    ensures
        gives(seen_of(w, t), l, a, q, k, s) == gives(w, l, a, q, k, s),
{
    lemma_place(l, t);
    lemma_edge_chain_read(w.r, t, w.r.emitted, l.input_edge, s);
    reveal(gives);
}

/// The giver of a step is the same.
proof fn lemma_giver_read(w: Served, l: LinksV, a: ResumedRuns, t: TokenSources, s: StepId)
    requires
        told_so(w, l, a, t),
    ensures
        giver_of(seen_of(w, t), l, a, s) == giver_of(w, l, a, s),
{
    reveal(told_so);
    let y = seen_of(w, t);
    assert forall|at: (ReqId, int)| #[trigger]
        gives(y, l, a, at.0, at.1, s) == gives(w, l, a, at.0, at.1, s) by {
        lemma_gives_read(w, l, a, t, at.0, at.1, s);
    }
    if giver_of(w, l, a, s) is Some {
        let at = giver_of(w, l, a, s)->0;
        assert(gives(w, l, a, at.0, at.1, s));
        assert(gives(y, l, a, at.0, at.1, s));
        let to = giver_of(y, l, a, s)->0;
        assert(gives(y, l, a, to.0, to.1, s));
        assert(gives(w, l, a, to.0, to.1, s));
        lemma_one_giver(w, l, a, s, at, to);
    } else {
        assert forall|at: (ReqId, int)| !#[trigger] gives(y, l, a, at.0, at.1, s) by {
            assert(!gives(w, l, a, at.0, at.1, s));
        }
    }
}

/// What a step that a later run gave stands behind, in the run as it is read.
proof fn lemma_behind_read(
    w: Served,
    l: LinksV,
    t: TokenSources,
    x: ResumedRun,
    s: StepId,
    e: EdgeId,
)
    requires
        fed_here(l, t),
    ensures
        stands_behind(seen_of(w, t), l, x, s, e) == if is_feed(t, e) && word_read(
            w.r,
            t,
            w.r.emitted,
            s,
        ) is Some {
            None
        } else {
            stands_behind(w, l, x, s, e)
        },
{
    lemma_place(l, t);
    let rd = w.r.emitted;
    lemma_seen_rest(w.r, t, rd);
    lemma_seen_parent(w.r, t, rd, s, e);
    lemma_seen_parent(w.r, t, rd, x.before[x.first_at()], e);
    lemma_edge_chain_read(w.r, t, rd, l.input_edge, s);
    let y = seen_of(w, t);
    assert(input_chain(y.r, l, s) == input_chain(w.r, l, s));
    if l.kept.contains(e) && e != l.input_edge {
        assert(!is_feed(t, e));
        assert(parent(y.r.step_graph, x.before[x.first_at()], e) == parent(
            w.r.step_graph,
            x.before[x.first_at()],
            e,
        ));
    } else if is_feed(t, e) && word_read(w.r, t, rd, s) is Some {
        assert(parent(y.r.step_graph, s, e) is None);
    } else {
        assert(parent(y.r.step_graph, s, e) == parent(w.r.step_graph, s, e));
    }
}

/// **One step: stitched and then read, or read and then stitched.**
proof fn lemma_step_both(w: Served, l: LinksV, a: ResumedRuns, t: TokenSources, s: StepId)
    requires
        told_so(w, l, a, t) && s.0 < w.r.step_graph.steps.len(),
    ensures
        stitched_step(seen_of(w, t), l, a, s) == step_seen(
            stitched(w, l, a).r,
            t,
            w.r.emitted,
            s.0 as int,
        ),
{
    broadcast use vstd::imap::group_imap_lemmas;

    assert(fed_here(l, t)) by {
        reveal(told_so);
    }
    let (y, z, rd, i) = (seen_of(w, t), stitched(w, l, a), w.r.emitted, s.0 as int);
    lemma_place(l, t);
    lemma_seen_rest(w.r, t, rd);
    lemma_token_stays(w, l, a, t, s);
    lemma_giver_read(w, l, a, t, s);
    assert(StepId(i as nat) == s);
    let one = z.r.step_graph.steps[i];
    assert(one == stitched_step(w, l, a, s));
    assert(y.r.step_graph.steps[i] == step_seen(w.r, t, rd, i));
    if let Some(at) = giver_of(w, l, a, s) {
        let x = later_of(a, at.0)[at.1];
        assert forall|e: EdgeId| #[trigger]
            stands_behind(y, l, x, s, e) == if is_feed(t, e) && word_read(w.r, t, rd, s) is Some {
                None
            } else {
                stands_behind(w, l, x, s, e)
            } by {
            lemma_behind_read(w, l, t, x, s, e);
        }
        assert(stitched_step(y, l, a, s).parents =~= step_seen(z.r, t, rd, i).parents);
    }
}

/// The table is the same.
proof fn lemma_table_read(w: Served, l: LinksV, a: ResumedRuns, t: TokenSources)
    requires
        fed_here(l, t),
    ensures
        stitched_table(seen_of(w, t), l, a) == stitched_table(w, l, a),
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    let y = seen_of(w, t);
    let (m, n) = (stitched_table(w, l, a), stitched_table(y, l, a));
    assert forall|q: ReqId| #[trigger] m.contains_key(q) implies n[q] == m[q] by {
        assert forall|s: StepId| #[trigger] n[q].own.contains(s) == m[q].own.contains(s) by {
            if exists|k: int| #[trigger] gives(w, l, a, q, k, s) {
                let k = choose|k: int| #[trigger] gives(w, l, a, q, k, s);
                lemma_gives_read(w, l, a, t, q, k, s);
                assert(gives(y, l, a, q, k, s));
            }
            if exists|k: int| #[trigger] gives(y, l, a, q, k, s) {
                let k = choose|k: int| #[trigger] gives(y, l, a, q, k, s);
                lemma_gives_read(w, l, a, t, q, k, s);
                assert(gives(w, l, a, q, k, s));
            }
        }
        assert(n[q].own =~= m[q].own);
    }
    assert(n =~= m);
}

/// **The read run, stitched, is the stitched run, read.**
proof fn lemma_stitched_read(w: Served, l: LinksV, a: ResumedRuns, t: TokenSources)
    requires
        told_so(w, l, a, t),
    ensures
        stitched(seen_of(w, t), l, a) == seen_of(stitched(w, l, a), t),
{
    broadcast use vstd::imap::group_imap_lemmas;

    assert(fed_here(l, t)) by {
        reveal(told_so);
    }
    let (y, z, rd) = (seen_of(w, t), stitched(w, l, a), w.r.emitted);
    let (p, q) = (stitched(y, l, a), seen_of(z, t));
    lemma_seen_rest(w.r, t, rd);
    lemma_seen_rest(z.r, t, rd);
    lemma_table_read(w, l, a, t);
    assert forall|i: int|
        0 <= i < w.r.step_graph.steps.len() implies #[trigger] p.r.step_graph.steps[i]
        == q.r.step_graph.steps[i] by {
        lemma_step_both(w, l, a, t, StepId(i as nat));
    }
    assert(p.r.step_graph.steps =~= q.r.step_graph.steps);
    assert forall|v: ValueId| #[trigger] w.r.ingress.contains_key(v) implies p.r.ingress[v]
        == q.r.ingress[v] by {
        lemma_token_stays(w, l, a, t, v.step);
        lemma_seen_leaf(w.r, t, rd, v);
        lemma_seen_leaf(z.r, t, rd, v);
    }
    assert(p.r.ingress =~= q.r.ingress);
}

// ---------------------------------------------------------------- The notes and the chain
/// A step without a feed parent holds in its leaf what it held.
proof fn lemma_leaf_stays(w: Served, l: LinksV, t: TokenSources, s: StepId, n: GraphNodeId)
    requires
        fed_here(l, t) && feed_parent(w.r.step_graph, l, s) is None,
    ensures
        ({
            let (y, v) = (seen_of(w, t), ValueId { step: s, node: n });
            &&& feed_parent(y.r.step_graph, l, s) is None && word_read(
                w.r,
                t,
                w.r.emitted,
                s,
            ) is None
            &&& y.r.ingress.contains_key(v) == w.r.ingress.contains_key(v)
            &&& w.r.ingress.contains_key(v) ==> y.r.ingress[v] == w.r.ingress[v]
        }),
{
    let rd = w.r.emitted;
    lemma_place(l, t);
    lemma_seen_rest(w.r, t, rd);
    if word_read(w.r, t, rd, s) is Some {
        let i = lemma_word_feed(w.r, t, rd, s);
        assert(i == 0 && fed_by(w.r.step_graph, t, s, 0) is Some);
    }
    lemma_seen_parent(w.r, t, rd, s, l.feed->0.edge);
    lemma_seen_leaf(w.r, t, rd, ValueId { step: s, node: n });
}

/// **What the session notes of its later runs is right of the run as it is read.**
proof fn lemma_later_read(w: Served, l: LinksV, a: ResumedRuns, t: TokenSources)
    requires
        told_so(w, l, a, t),
    ensures
        later_right(seen_of(w, t), l, a),
{
    let (y, z, rd) = (seen_of(w, t), stitched(w, l, a), w.r.emitted);
    assert(fed_here(l, t) && later_right(w, l, a) && steps_placed(w)) by {
        reveal(told_so);
    }
    lemma_place(l, t);
    lemma_stitched_read(w, l, a, t);
    lemma_seen_rest(w.r, t, rd);
    reveal(later_right);
    assert forall|q: ReqId, k: int| 0 <= k < later_of(a, q).len() implies #[trigger] later_at(
        y,
        l,
        a,
        q,
        k,
    ) by {
        let x = later_of(a, q)[k];
        assert(later_at(w, l, a, q, k));
        lemma_edge_chain_read(z.r, t, rd, l.input_edge, x.before.last());
        reveal(later_at);
        lemma_took_read(w, l, t, x);
        lemma_first_read(w, l, t, x);
        assert forall|i: int| 0 <= i < x.outs.len() implies stitched(y, l, a).m[q].own.contains(
            #[trigger] x.before[x.first_at() + i],
        ) && gave(y, l, x.before[x.first_at() + i], x.outs[i]) by {
            assert(z.m[q].own.contains(x.before[x.first_at() + i]));
            assert(gave(w, l, x.before[x.first_at() + i], x.outs[i]));
            lemma_gave_read(w, l, t, x.before[x.first_at() + i], x.outs[i]);
        }
    }
}

proof fn lemma_gave_read(w: Served, l: LinksV, t: TokenSources, s: StepId, out: TensorDataV)
    ensures
        gave(seen_of(w, t), l, s, out) == gave(w, l, s, out),
{
    lemma_seen_rest(w.r, t, w.r.emitted);
    reveal(gave);
}

/// A later run took in the delivered tokens, as they are read too.
proof fn lemma_took_read(w: Served, l: LinksV, t: TokenSources, x: ResumedRun)
    requires
        fed_here(l, t) && steps_placed(w) && took_delivered(w, l, x),
    ensures
        took_delivered(seen_of(w, t), l, x),
{
    let (y, rd) = (seen_of(w, t), w.r.emitted);
    lemma_place(l, t);
    lemma_seen_rest(w.r, t, rd);
    reveal(took_delivered);
    assert forall|s: StepId| #[trigger]
        y.m[x.run].own.contains(s) && y.m.contains_key(x.run) && x.first_at() < input_chain(
            y.r,
            l,
            s,
        ).len() - 1 <= x.before.len() implies {
        let (i, id) = (input_chain(y.r, l, s).len() - 1 - x.first_at(), input_value(l, s));
        &&& y.r.step_graph.steps[s.0 as int].stage == l.stage && feed_parent(
            y.r.step_graph,
            l,
            s,
        ) is None
        &&& y.r.engine_fed.contains(id) && y.r.ingress.contains_key(id) && x.outs[i - 1].meaning(
            y.sem.codecs,
        ) == Some(y.r.ingress[id])
    } by {
        lemma_edge_chain_read(w.r, t, rd, l.input_edge, s);
        assert(w.m[x.run].own.contains(s));
        lemma_leaf_stays(w, l, t, s, l.input_node);
        lemma_stage_read(w, t, s);
        assert(s.0 < w.r.step_graph.steps.len()) by {
            reveal(steps_placed);
        }
    }
}

/// The stage of a step, there or not.
proof fn lemma_stage_read(w: Served, t: TokenSources, s: StepId)
    ensures
        s.0 < w.r.step_graph.steps.len() ==> seen_of(w, t).r.step_graph.steps[s.0 as int].stage
            == w.r.step_graph.steps[s.0 as int].stage && seen_of(
            w,
            t,
        ).r.step_graph.steps[s.0 as int].last == w.r.step_graph.steps[s.0 as int].last,
        seen_of(w, t).r.step_graph.steps.len() == w.r.step_graph.steps.len(),
{
    lemma_seen_rest(w.r, t, w.r.emitted);
}

/// The steps of a later run keep the parents of its first output step, as they are read too.
proof fn lemma_first_read(w: Served, l: LinksV, t: TokenSources, x: ResumedRun)
    requires
        fed_here(l, t) && keeps_first(w, l, x),
    ensures
        keeps_first(seen_of(w, t), l, x),
{
    let (y, rd) = (seen_of(w, t), w.r.emitted);
    lemma_place(l, t);
    lemma_seen_rest(w.r, t, rd);
    reveal(keeps_first);
    assert forall|s: StepId| #[trigger]
        y.m[x.run].own.contains(s) && y.m.contains_key(x.run) && x.first_at() < input_chain(
            y.r,
            l,
            s,
        ).len() - 1 implies keeps_parents(
        y.r.step_graph,
        s,
        StepId(y.m[x.run].first_out),
        l.kept,
    ) by {
        lemma_edge_chain_read(w.r, t, rd, l.input_edge, s);
        assert(w.m[x.run].own.contains(s));
        lemma_keeps_read(w, l, t, s, StepId(w.m[x.run].first_out));
    }
}

proof fn lemma_keeps_read(w: Served, l: LinksV, t: TokenSources, s: StepId, p: StepId)
    requires
        fed_here(l, t) && keeps_parents(w.r.step_graph, s, p, l.kept),
    ensures
        keeps_parents(seen_of(w, t).r.step_graph, s, p, l.kept),
{
    let (y, rd) = (seen_of(w, t), w.r.emitted);
    lemma_place(l, t);
    lemma_seen_rest(w.r, t, rd);
    reveal(keeps_parents);
    assert forall|k: int| 0 <= k < l.kept.len() implies parent(
        y.r.step_graph,
        s,
        #[trigger] l.kept[k],
    ) == parent(y.r.step_graph, p, l.kept[k]) by {
        assert(l.kept.contains(l.kept[k]));
        lemma_seen_parent(w.r, t, rd, s, l.kept[k]);
        lemma_seen_parent(w.r, t, rd, p, l.kept[k]);
        assert(parent(w.r.step_graph, s, l.kept[k]) == parent(w.r.step_graph, p, l.kept[k]));
    }
}

/// A step that goes on from one whose output was read goes on in the run as it is read, on that
/// very output.
proof fn lemma_goes_on_read(
    w: Served,
    l: LinksV,
    t: TokenSources,
    s: StepId,
    p: StepId,
    out: TensorDataV,
)
    requires
        fed_here(l, t) && feeds_noted(w, l),
        goes_on(w, l, s, p, out) && gave(w, l, p, out),
    ensures
        goes_on(seen_of(w, t), l, s, p, out),
{
    let (y, rd, id) = (seen_of(w, t), w.r.emitted, ValueId { step: s, node: l.input_node });
    lemma_place(l, t);
    lemma_seen_rest(w.r, t, rd);
    lemma_stage_read(w, t, s);
    lemma_seen_parent(w.r, t, rd, s, l.across);
    lemma_seen_parent(w.r, t, rd, s, l.within);
    lemma_keeps_read(w, l, t, s, p);
    if feed_parent(w.r.step_graph, l, s) is None {
        lemma_leaf_stays(w, l, t, s, l.input_node);
    } else {
        let v = ValueId { step: p, node: l.output };
        assert(fed_by(w.r.step_graph, t, s, 0) == Some(v));
        let e = lemma_gave_at(w, l, p, out);
        assert(read_of(rd, t, v, e)) by {
            reveal(fed_here);
        }
        lemma_read_is_out(rd, t, v, e);
        lemma_over_is_read(w.r, t, rd, s, 0);
        let i = lemma_word_feed(w.r, t, rd, s);
        assert(i == 0);
        let k = lemma_word_out(rd, t, v);
        assert(rd[k].out == rd[e].out) by {
            reveal(feeds_noted);
        }
        lemma_seen_parent(w.r, t, rd, s, l.feed->0.edge);
        lemma_seen_leaf(w.r, t, rd, id);
        assert(w.r.engine_fed.contains(id) && w.r.ingress.contains_key(id)) by {
            reveal(feeds_noted);
        }
    }
}

/// Where the run put out what a step gave.
proof fn lemma_gave_at(w: Served, l: LinksV, s: StepId, out: TensorDataV) -> (e: int)
    requires
        gave(w, l, s, out),
    ensures
        0 <= e < w.r.emitted.len() && w.r.emitted[e].value == (ValueId { step: s, node: l.output })
            && TensorDataV::meaning(out, w.sem.codecs) == Some(w.r.emitted[e].out),
{
    reveal(gave);
    choose|e: int|
        0 <= e < w.r.emitted.len() && (#[trigger] w.r.emitted[e]).value == (ValueId {
            step: s,
            node: l.output,
        }) && TensorDataV::meaning(out, w.sem.codecs) == Some(w.r.emitted[e].out)
}

/// **A request's one chain is one in the run as it is read.**
proof fn lemma_chain_read(
    w: Served,
    l: LinksV,
    t: TokenSources,
    valid: ISet<TensorDataV>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        fed_here(l, t) && feeds_noted(w, l),
        chain_ok(w, l, valid, q, c, outs),
    ensures
        chain_ok(seen_of(w, t), l, valid, q, c, outs),
{
    let y = seen_of(w, t);
    reveal(chain_ok);
    assert forall|i: int| 0 <= i < c.len() implies y.m[q].own.contains(#[trigger] c[i])
        && valid.contains(outs[i]) && gave(y, l, c[i], outs[i]) by {
        assert(w.m[q].own.contains(c[i]));
        lemma_gave_read(w, l, t, c[i], outs[i]);
    }
    assert forall|i: int| 0 < i < c.len() implies goes_on(
        y,
        l,
        #[trigger] c[i],
        c[i - 1],
        outs[i - 1],
    ) by {
        assert(goes_on(w, l, c[i], c[i - 1], outs[i - 1]));
        assert(w.m[q].own.contains(c[i - 1]));
        lemma_goes_on_read(w, l, t, c[i], c[i - 1], outs[i - 1]);
    }
}

/// The stitched run has a leaf for each token that a step took on the device, as the run has.
proof fn lemma_noted_stitched(w: Served, l: LinksV, a: ResumedRuns, t: TokenSources)
    requires
        told_so(w, l, a, t),
    ensures
        feeds_noted(stitched(w, l, a), l),
{
    assert(feeds_noted(w, l)) by {
        reveal(told_so);
    }
    reveal(feeds_noted);
    assert forall|s: StepId| #[trigger]
        feed_parent(stitched(w, l, a).r.step_graph, l, s) is Some implies w.r.engine_fed.contains(
        ValueId { step: s, node: l.input_node },
    ) && w.r.ingress.contains_key(ValueId { step: s, node: l.input_node }) by {
        lemma_feed_stays(w, l, a, t, s);
        assert(feed_parent(w.r.step_graph, l, s) is Some);
    }
}

// ---------------------------------------------------------------- What the rule reads of the map
/// A step that holds a value which a request brought, in the run as it is read, held it. It has no
/// parent but on the load's edge, and one that took a token on the device keeps the one on the
/// input edge.
proof fn lemma_brought_back(w: Served, l: LinksV, t: TokenSources, q: ReqInput, s: StepId)
    requires
        fed_here(l, t) && feed_behind(w, l) && links_ok(optimized_graph(w.d), l),
        holds_aux_input(seen_of(w, t), l, q, s),
    ensures
        holds_aux_input(w, l, q, s),
{
    let (y, rd) = (seen_of(w, t), w.r.emitted);
    lemma_place(l, t);
    lemma_seen_rest(w.r, t, rd);
    lemma_stage_read(w, t, s);
    reveal(aux_input_step);
    let (k, j) = choose|k: int, j: int|
        0 <= k < l.aux_input_kinds.len() && 0 < j < q.inputs.len() && (#[trigger] q.inputs[j]).name
            == (#[trigger] l.aux_input_kinds[k]).name && step_holds_aux_input(
            served_step_context(y),
            l,
            l.aux_input_kinds[k],
            s,
            q.inputs[j].data,
        );
    let b = l.aux_input_kinds[k];
    assert(l.input_edge != l.load_edge) by {
        reveal(links_ok);
        reveal(weights_loaded);
    }
    reveal(step_holds_aux_input);
    lemma_seen_leaf(w.r, t, rd, ValueId { step: s, node: b.leaf });
    assert forall|e: EdgeId| e != l.load_edge implies #[trigger] parent(
        w.r.step_graph,
        s,
        e,
    ) is None by {
        lemma_seen_parent(w.r, t, rd, s, e);
        lemma_seen_parent(w.r, t, rd, s, l.input_edge);
        assert(parent(y.r.step_graph, s, e) is None);
        if is_feed(t, e) && parent(w.r.step_graph, s, e) is Some {
            reveal(feed_behind);
            assert(feed_parent(w.r.step_graph, l, s) is Some);
            assert(parent(y.r.step_graph, s, l.input_edge) is None);
        }
    }
    assert(step_holds_aux_input(served_step_context(w), l, b, s, q.inputs[j].data));
}

/// **`starts_placed` goes back from the run as it is read to the run as it was**: no edge that it
/// names is a feed edge.
proof fn lemma_starts_back(w: Served, l: LinksV, t: TokenSources)
    requires
        fed_here(l, t) && feed_behind(w, l) && links_ok(optimized_graph(w.d), l),
        starts_placed(seen_of(w, t), l),
    ensures
        starts_placed(w, l),
{
    let (y, rd) = (seen_of(w, t), w.r.emitted);
    lemma_place(l, t);
    lemma_seen_rest(w.r, t, rd);
    reveal(starts_placed);
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies {
        let f = StepId(w.m[q].first_out);
        &&& f.0 < w.r.step_graph.steps.len() && w.r.step_graph.steps[f.0 as int].stage
            == l.first_stage
        &&& !l.input_first ==> parent(w.r.step_graph, f, l.across) is None && parent(
            w.r.step_graph,
            f,
            l.within,
        ) is None
    } by {
        assert(y.m.contains_key(q));
        let f = StepId(w.m[q].first_out);
        lemma_stage_read(w, t, f);
        lemma_seen_parent(w.r, t, rd, f, l.across);
        lemma_seen_parent(w.r, t, rd, f, l.within);
    }
    assert forall|q: ReqId, s: StepId, e: EdgeId|
        w.m.contains_key(q) && #[trigger] chain_of(w.r, l, w.m[q]).contains(s)
            && #[trigger] aux_input_edge(l, e) implies (parent(w.r.step_graph, s, e) matches Some(p)
        ==> holds_aux_input(w, l, w.m[q].input, p)) by {
        lemma_input_read(w, l, t, w.m[q]);
        assert(y.m.contains_key(q) && chain_of(y.r, l, y.m[q]).contains(s));
        assert(!is_feed(t, e)) by {
            reveal(aux_input_edge);
        }
        lemma_seen_parent(w.r, t, rd, s, e);
        if let Some(p) = parent(w.r.step_graph, s, e) {
            assert(holds_aux_input(y, l, y.m[q].input, p));
            lemma_brought_back(w, l, t, w.m[q].input, p);
        }
    }
}

/// Each step has one owner in the run as it was, since the map of the read run says so.
proof fn lemma_owners_back(w: Served, l: LinksV, t: TokenSources)
    requires
        request_map_ok(seen_of(w, t), l),
    ensures
        steps_placed(w),
{
    lemma_steps_placed(seen_of(w, t), l);
    lemma_seen_rest(w.r, t, w.r.emitted);
    reveal(steps_placed);
}

// ---------------------------------------------------------------- What a client was told
/// **What was delivered to each client is its own, of the run as it is read**, by the rule's log of
/// the stitched run as it was: `lemma_collecting_keeps_runs`, where the request map holds of the
/// run as it is read (`seen_of(w, t)`) and of no other. A rule that takes no token on the device
/// has one run, and this is that lemma.
pub proof fn lemma_collecting_keeps_read<O: OpList, R: StepRule<O>>(
    w: Served,
    t: TokenSources,
    rule: R,
    h: Deliveries<R::ReqState>,
    a: ResumedRuns,
    q: ReqId,
)
    requires
        ({
            let l = R::links(rule.words());
            let z = stitched(w, l, a);
            &&& rule.log_ok(z, h) && steps_owned(z.m, h)
            &&& request_map_ok(seen_of(w, t), l) && links_ok(optimized_graph(w.d), l)
            &&& step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph)
            &&& if l.feed is Some {
                reads_so(w, l, t) && feed_behind(w, l)
            } else {
                t.feeds.len() == 0
            }
            &&& (exists|p: ReqId| #[trigger] later_of(a, p).len() > 0) ==> {
                &&& later_right(w, l, a) && l.fed && l.input_first && step_graph_wf(w.r.step_graph)
                &&& padding_ok(optimized_graph(w.d)) && optimized_graph(w.d).padding.pad is None
                &&& emitted_once(w.r.emitted)
            }
        }),
        w.m.contains_key(q) && !is_later(a, q) ==> rule.admits_ok(w.m[q].input),
    ensures
        client_output_valid(
            seen_of(w, t),
            rule_served::<O, R>(rule, R::links(rule.words())),
            numbers_of(a, q),
            q,
            client_output_of(h, q),
        ),
{
    let l = R::links(rule.words());
    if l.feed is None {
        lemma_seen_unfed(w.r, t, w.r.emitted);
        assert(seen_of(w, t) == w);
        lemma_collecting_keeps_runs::<O, R>(w, rule, h, a, q);
    } else {
        lemma_fed_here(w, l, t);
        lemma_owners_back(w, l, t);
        if exists|p: ReqId| #[trigger] later_of(a, p).len() > 0 {
            lemma_told_again::<O, R>(w, t, rule, h, a, q);
        } else {
            lemma_told_once::<O, R>(w, t, rule, h, a, q);
        }
    }
}

/// What the rule's served form says, and what it shows of the stitched run, carried to that run as
/// it is read.
proof fn lemma_told_chain<O: OpList, R: StepRule<O>>(
    w: Served,
    t: TokenSources,
    rule: R,
    h: Deliveries<R::ReqState>,
    a: ResumedRuns,
    q: ReqId,
) -> (r: (Seq<StepId>, Seq<TensorDataV>))
    requires
        ({
            let l = R::links(rule.words());
            let z = stitched(w, l, a);
            &&& rule.log_ok(z, h) && steps_owned(z.m, h) && told_so(w, l, a, t)
        }),
        w.m.contains_key(q) && !is_later(a, q) ==> rule.admits_ok(w.m[q].input),
        client_output_of(h, q).chunks.len() > 0 || client_output_of(h, q).done,
    ensures
        ({
            let l = R::links(rule.words());
            let (y, v, x) = (seen_of(w, t), rule_served::<O, R>(rule, l), client_output_of(h, q));
            &&& v.links == l && w.m.contains_key(q) && !is_later(a, q)
            &&& chain_ok(stitched(y, l, a), l, v.valid, q, r.0, r.1)
            &&& output_tokens_in_order(x, r.1) && (v.cut)(w.m[q].input, x, r.1)
            &&& first_kept_steps(h, q, r.0)
        }),
{
    let l = R::links(rule.words());
    let (z, v) = (stitched(w, l, a), rule_served::<O, R>(rule, l));
    assert(v.links == l && v.valid == rule.valid_set() && forall|
        x: ReqInput,
        y: ClientOutput,
        outs: Seq<TensorDataV>,
    | #[trigger]
        (v.cut)(x, y, outs) == rule.output_cut_ok(x, y, outs)) by {
        reveal(rule_served);
    }
    assert(z.m.contains_key(q) ==> w.m.contains_key(q) && !is_later(a, q) && z.m[q].input
        == w.m[q].input);
    let (c, outs) = rule.lemma_client_output_ok(z, h, q);
    assert(fed_here(l, t)) by {
        reveal(told_so);
    }
    lemma_noted_stitched(w, l, a, t);
    lemma_chain_read(z, l, t, v.valid, q, c, outs);
    lemma_stitched_read(w, l, a, t);
    (c, outs)
}

/// With a later run in the session: the chain is segments, as in the run as it was.
proof fn lemma_told_again<O: OpList, R: StepRule<O>>(
    w: Served,
    t: TokenSources,
    rule: R,
    h: Deliveries<R::ReqState>,
    a: ResumedRuns,
    q: ReqId,
)
    requires
        ({
            let l = R::links(rule.words());
            let z = stitched(w, l, a);
            &&& rule.log_ok(z, h) && steps_owned(z.m, h)
            &&& request_map_ok(seen_of(w, t), l) && links_ok(optimized_graph(w.d), l)
            &&& step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph)
            &&& reads_so(w, l, t) && feed_behind(w, l) && fed_here(l, t) && feeds_noted(w, l)
            &&& steps_placed(w) && later_right(w, l, a) && l.fed && l.input_first
            &&& step_graph_wf(w.r.step_graph) && padding_ok(optimized_graph(w.d))
            &&& optimized_graph(w.d).padding.pad is None && emitted_once(w.r.emitted)
        }),
        w.m.contains_key(q) && !is_later(a, q) ==> rule.admits_ok(w.m[q].input),
    ensures
        client_output_valid(
            seen_of(w, t),
            rule_served::<O, R>(rule, R::links(rule.words())),
            numbers_of(a, q),
            q,
            client_output_of(h, q),
        ),
{
    let l = R::links(rule.words());
    let (y, v, x) = (seen_of(w, t), rule_served::<O, R>(rule, l), client_output_of(h, q));
    assert(told_so(w, l, a, t)) by {
        reveal(told_so);
    }
    if x.chunks.len() > 0 || x.done {
        let (c, outs) = lemma_told_chain::<O, R>(w, t, rule, h, a, q);
        lemma_later_read(w, l, a, t);
        lemma_pads_alone(optimized_graph(w.d), w.r.step_graph);
        lemma_graph_read(w, l, t);
        lemma_unpadded_read(w, t);
        lemma_seen_rest(w.r, t, w.r.emitted);
        let g = GivenChain { q, steps: c, outs };
        assert(resumption_premises(y, l, a));
        assert(one_chain(y, v, a, g));
        lemma_resumed_client_output(y, v, a, g, x);
    } else {
        reveal(client_output_valid);
    }
}

/// With no later run: one chain.
proof fn lemma_told_once<O: OpList, R: StepRule<O>>(
    w: Served,
    t: TokenSources,
    rule: R,
    h: Deliveries<R::ReqState>,
    a: ResumedRuns,
    q: ReqId,
)
    requires
        ({
            let l = R::links(rule.words());
            let z = stitched(w, l, a);
            &&& rule.log_ok(z, h) && steps_owned(z.m, h)
            &&& request_map_ok(seen_of(w, t), l) && links_ok(optimized_graph(w.d), l)
            &&& step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph)
            &&& reads_so(w, l, t) && feed_behind(w, l) && fed_here(l, t) && feeds_noted(w, l)
            &&& steps_placed(w)
        }),
        forall|p: ReqId| #[trigger] later_of(a, p).len() == 0,
        w.m.contains_key(q) && !is_later(a, q) ==> rule.admits_ok(w.m[q].input),
    ensures
        client_output_valid(
            seen_of(w, t),
            rule_served::<O, R>(rule, R::links(rule.words())),
            numbers_of(a, q),
            q,
            client_output_of(h, q),
        ),
{
    let l = R::links(rule.words());
    let (y, v, x) = (seen_of(w, t), rule_served::<O, R>(rule, l), client_output_of(h, q));
    lemma_stitched_none(w, l, a);
    lemma_stitched_none(y, l, a);
    assert(told_so(w, l, a, t)) by {
        reveal(told_so);
    }
    if x.chunks.len() > 0 || x.done {
        let (c, outs) = lemma_told_chain::<O, R>(w, t, rule, h, a, q);
        lemma_starts_placed(y, l);
        lemma_starts_back(w, l, t);
        rule.lemma_committed_fed(w, h);
        lemma_pads_alone(optimized_graph(w.d), w.r.step_graph);
        lemma_graph_read(w, l, t);
        lemma_closed_read(w, l, t, h);
        lemma_output_steps_alone(y, l, v.valid, q, c, outs);
        lemma_first_alone(y, l, h, q, c);
        assert(numbers_of(a, q) =~= Seq::<ReqId>::empty());
        lemma_client_output_from_one_chain(y, v, q, x);
    } else {
        reveal(client_output_valid);
    }
}

/// The graph of steps, read, is well formed, and padding stands on padding there too.
pub proof fn lemma_graph_read(w: Served, l: LinksV, t: TokenSources)
    requires
        reads_so(w, l, t) && pads_alone(optimized_graph(w.d), w.r.step_graph),
    ensures
        step_graph_wf(seen_of(w, t).r.step_graph),
        pads_alone(optimized_graph(w.d), seen_of(w, t).r.step_graph),
{
    let (g, y, rd) = (optimized_graph(w.d), seen_of(w, t).r.step_graph, w.r.emitted);
    assert(step_graph_wf(w.r.step_graph) && !is_feed(t, w.r.step_graph.group)) by {
        reveal(reads_so);
    }
    lemma_seen_wf(w, t);
    lemma_seen_rest(w.r, t, rd);
    reveal(pads_alone);
    assert forall|s: StepId, e: EdgeId|
        #![trigger parent(y, s, e)]
        s.0 < y.steps.len() && is_pad(g, y, s) implies (parent(y, s, e) matches Some(p) ==> is_pad(
        g,
        y,
        p,
    )) by {
        lemma_seen_parent(w.r, t, rd, s, e);
        lemma_stage_read(w, t, s);
        if let Some(p) = parent(y, s, e) {
            assert(parent(w.r.step_graph, s, e) == Some(p));
            lemma_stage_read(w, t, p);
        }
    }
}

/// In a graph that pads nothing the read run pads right.
proof fn lemma_unpadded_read(w: Served, t: TokenSources)
    requires
        padding_ok(optimized_graph(w.d)) && optimized_graph(w.d).padding.pad is None,
    ensures
        step_graph_pads_ok(optimized_graph(w.d), seen_of(w, t).r.step_graph),
{
    assert forall|e: EdgeId| !#[trigger] optimized_graph(w.d).padding.padded.contains_key(e) by {}
}

/// **What the rule shows of the steps that it keeps holds of the run as it is read**: each goes on
/// from kept steps, as it did.
proof fn lemma_closed_read<S>(w: Served, l: LinksV, t: TokenSources, h: Deliveries<S>)
    requires
        reads_so(w, l, t) && fed_here(l, t) && committed_closed(w, l, h),
    ensures
        committed_closed(seen_of(w, t), l, h),
{
    let (y, g, rd) = (seen_of(w, t), optimized_graph(w.d), w.r.emitted);
    lemma_seen_rest(w.r, t, rd);
    reveal(committed_closed);
    assert forall|i: int, j: int|
        #![trigger h[i].commit.steps[j]]
        0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() implies {
        let (q, s) = (h[i].req, h[i].commit.steps[j]);
        y.m.contains_key(q) && !chain_of(y.r, l, y.m[q]).contains(s) ==> goes_on_kept(y, l, h, q, s)
    } by {
        let (q, s) = (h[i].req, h[i].commit.steps[j]);
        if w.m.contains_key(q) {
            lemma_input_read(w, l, t, w.m[q]);
            if !chain_of(w.r, l, w.m[q]).contains(s) {
                assert(goes_on_kept(w, l, h, q, s));
                lemma_among_read(w, l, t, q, kept_steps(h, q), s);
            }
        }
    }
}

proof fn lemma_among_read(
    w: Served,
    l: LinksV,
    t: TokenSources,
    q: ReqId,
    ks: ISet<StepId>,
    s: StepId,
)
    requires
        reads_so(w, l, t) && fed_here(l, t) && goes_on_among(w, l, q, ks, s),
    ensures
        goes_on_among(seen_of(w, t), l, q, ks, s),
{
    let (y, g, rd) = (seen_of(w, t), optimized_graph(w.d), w.r.emitted);
    lemma_seen_rest(w.r, t, rd);
    lemma_stage_read(w, t, s);
    lemma_input_read(w, l, t, w.m[q]);
    lemma_brought_same(w, l, t, w.m[q].input);
    reveal(goes_on_among);
    assert forall|e: EdgeId| #[trigger] names_edge(l, e) && e != l.load_edge implies (parent(
        y.r.step_graph,
        s,
        e,
    ) matches Some(p) ==> ks.contains(p) || chain_of(y.r, l, y.m[q]).contains(p) || is_pad(
        g,
        y.r.step_graph,
        p,
    ) || aux_input_edge(l, e) && holds_aux_input(y, l, y.m[q].input, p)) by {
        lemma_seen_parent(w.r, t, rd, s, e);
        if let Some(p) = parent(y.r.step_graph, s, e) {
            assert(parent(w.r.step_graph, s, e) == Some(p));
            lemma_stage_read(w, t, p);
        }
    }
}

} // verus!
