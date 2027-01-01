//! **Nothing that a kept step was computed from is of a step that was refused.**
//!
//! A rule that tries several tokens a step puts steps into the run that it then refuses. They stay
//! the request's own (`ReqSpec::own`), so claim `request_dependencies_and_leaves_valid` alone does
//! not say that a later step read none of them. This does: a rule shows that each step it keeps
//! goes on from kept steps (`committed_closed`), and then every value on every path of reads from a
//! kept step is of a kept step, of the request's input chain, of padding, or is a weight
//! (`lemma_kept_reads`). It is about which values are read, in the graph and the step graph.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::plugin::step_rule::Delivered;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    output_chain_reads_own_only, chain_ok, goes_on, group_of_one, load_alone,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{group_whole, step_graph_pads_ok, step_pads_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{in_rule_stage, names_edge, window_ok, windows_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_edge;
#[cfg(verus_keep_ghost)]
use super::{lemma_aux_input_ends, lemma_aux_input_leaf};

verus! {

/// **Padding stands on padding alone**: a padding step has no parent that is none. It is the half
/// of `step_graph_pads_ok` that the lemmas of this file use, and it holds of a run as it is read
/// too, where a step may have lost its parent on a feed edge.
#[verifier::opaque]
pub open spec fn pads_alone(g: OperatorGraph, d: StepGraph) -> bool {
    forall|s: StepId, e: EdgeId|
        #![trigger parent(d, s, e)]
        s.0 < d.steps.len() && is_pad(g, d, s) ==> (parent(d, s, e) matches Some(p) ==> is_pad(
            g,
            d,
            p,
        ))
}

/// A graph that pads as the reference graph says has it.
pub proof fn lemma_pads_alone(g: OperatorGraph, d: StepGraph)
    requires
        step_graph_pads_ok(g, d),
    ensures
        pads_alone(g, d),
{
    reveal(pads_alone);
    assert forall|s: StepId, e: EdgeId|
        #![trigger parent(d, s, e)]
        s.0 < d.steps.len() && is_pad(g, d, s) implies (parent(d, s, e) matches Some(p) ==> is_pad(
        g,
        d,
        p,
    )) by {
        assert(step_pads_ok(g, d, s, e));
    }
}

/// The parent of a padding step, if it has one, is a padding step.
pub(super) proof fn lemma_pad_parent(g: OperatorGraph, d: StepGraph, s: StepId, e: EdgeId)
    requires
        pads_alone(g, d) && is_pad(g, d, s),
    ensures
        parent(d, s, e) matches Some(p) ==> is_pad(g, d, p),
{
    reveal(pads_alone);
}

/// Request `q` keeps step `s`: some entry of the history `h` committed it. Its token may still not
/// have gone out, where a stop token or the budget cut inside the record.
#[verifier::opaque]
pub open spec fn kept_by<S>(h: Deliveries<S>, q: ReqId, s: StepId) -> bool {
    exists|i: int, j: int|
        0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() && h[i].req == q
            && #[trigger] h[i].commit.steps[j] == s
}

/// Step `s` of request `q` goes on from the steps `ks`: it is a going-on step of the rule, or the
/// first output step where that one takes in no input token, and on each edge that the links name
/// its parent is of `ks`, or of the request's input chain, or is padding, or holds an auxiliary
/// input of the request. The load edge is left out: nothing but weights is read over it.
#[verifier::opaque]
pub open spec fn goes_on_among(
    w: Served,
    l: LinksV,
    q: ReqId,
    ks: ISet<StepId>,
    s: StepId,
) -> bool {
    &&& s.0 < w.r.step_graph.steps.len()
    &&& w.r.step_graph.steps[s.0 as int].stage == l.stage || !l.input_first
        && w.r.step_graph.steps[s.0 as int].stage == l.first_stage
    &&& forall|e: EdgeId| #[trigger]
        names_edge(l, e) && e != l.load_edge ==> (parent(w.r.step_graph, s, e) matches Some(p)
            ==> ks.contains(p) || chain_of(w.r, l, w.m[q]).contains(p) || is_pad(
            optimized_graph(w.d),
            w.r.step_graph,
            p,
        ) || aux_input_edge(l, e) && holds_aux_input(w, l, w.m[q].input, p))
}

/// Each of the steps `ks` goes on among them (`goes_on_among`), if it is not one of the request's
/// input chain.
#[verifier::opaque]
pub open spec fn closed_among(w: Served, l: LinksV, q: ReqId, ks: ISet<StepId>) -> bool {
    forall|s: StepId| #[trigger]
        ks.contains(s) && !chain_of(w.r, l, w.m[q]).contains(s) ==> goes_on_among(w, l, q, ks, s)
}

/// Each of the steps `c` is computed alone.
#[verifier::opaque]
pub open spec fn all_alone(d: StepGraph, c: Seq<StepId>) -> bool {
    forall|s: StepId| #[trigger] c.contains(s) ==> group_of_one(d, s)
}

/// `all_alone`, by the steps' places.
proof fn lemma_all_alone(d: StepGraph, c: Seq<StepId>)
    requires
        all_alone(d, c),
    ensures
        forall|i: int| 0 <= i < c.len() ==> #[trigger] group_of_one(d, c[i]),
{
    reveal(all_alone);
    assert forall|i: int| 0 <= i < c.len() implies #[trigger] group_of_one(d, c[i]) by {
        assert(c.contains(c[i]));
    }
}

/// **The steps whose tokens a client was given are each computed alone**: they are the request's
/// own, from its first output step on.
pub proof fn lemma_output_steps_alone(
    w: Served,
    l: LinksV,
    valid: ISet<TensorDataV>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        request_map_ok(w, l) && w.m.contains_key(q),
        chain_ok(w, l, valid, q, c, outs),
    ensures
        all_alone(w.r.step_graph, c),
{
    reveal(all_alone);
    reveal(request_map_ok);
    reveal(groups_stay);
    assert forall|s: StepId| #[trigger] c.contains(s) implies group_of_one(w.r.step_graph, s) by {
        let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
        if i > 0 {
            lemma_chain_below(w, l, valid, q, c, outs, (0, i));
        }
        reveal(chain_ok);
        assert(w.m[q].own.contains(c[i]));
    }
}

/// The steps that request `q` keeps.
// verus-lint: allow(no-new-open-spec): the set of one opaque condition
pub open spec fn kept_steps<S>(h: Deliveries<S>, q: ReqId) -> ISet<StepId> {
    ISet::new(|s: StepId| kept_by(h, q, s))
}

/// Step `s` of request `q` goes on from what the request keeps (`goes_on_among`).
// verus-lint: allow(no-new-open-spec): one name for one case
pub open spec fn goes_on_kept<S>(
    w: Served,
    l: LinksV,
    h: Deliveries<S>,
    q: ReqId,
    s: StepId,
) -> bool {
    goes_on_among(w, l, q, kept_steps(h, q), s)
}

/// **Each kept step goes on from kept steps** (`goes_on_kept`), if it is not one of the request's
/// input chain.
#[verifier::opaque]
pub open spec fn committed_closed<S>(w: Served, l: LinksV, h: Deliveries<S>) -> bool {
    forall|i: int, j: int|
        #![trigger h[i].commit.steps[j]]
        0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() ==> {
            let (q, s) = (h[i].req, h[i].commit.steps[j]);
            w.m.contains_key(q) && !chain_of(w.r, l, w.m[q]).contains(s) ==> goes_on_kept(
                w,
                l,
                h,
                q,
                s,
            )
        }
}

/// The value `v` is none that another step of a request made: it is of one of the steps `ks`, or of
/// `q`'s input chain, or of padding; or it is a weight, or what the load stage made of one.
#[verifier::opaque]
pub open spec fn value_among(w: Served, l: LinksV, q: ReqId, ks: ISet<StepId>, v: ValueId) -> bool {
    ||| ks.contains(v.step)
    ||| chain_of(w.r, l, w.m[q]).contains(v.step)
    ||| is_pad(optimized_graph(w.d), w.r.step_graph, v.step)
    ||| load_alone(w, l, v.node)
    ||| holds_aux_input(w, l, w.m[q].input, v.step)
}

/// A step that an entry committed is kept.
pub proof fn lemma_kept_by<S>(h: Deliveries<S>, i: int, j: int)
    requires
        0 <= i < h.len() && 0 <= j < h[i].commit.steps.len(),
    ensures
        kept_by(h, h[i].req, h[i].commit.steps[j]),
{
    reveal(kept_by);
}

/// `s` is one of the steps `ks`, or a step of `q`'s input chain.
spec fn stays(w: Served, l: LinksV, q: ReqId, ks: ISet<StepId>, s: StepId) -> bool {
    ks.contains(s) || chain_of(w.r, l, w.m[q]).contains(s)
}

/// The parent of a step that `stays`, on an edge that the links name other than the load edge, is
/// again such a step, or padding, or a step that holds an auxiliary input of `q`.
proof fn lemma_parent_kept(w: Served, l: LinksV, q: ReqId, ks: ISet<StepId>, s: StepId, e: EdgeId)
    requires
        request_map_ok(w, l),
        closed_among(w, l, q, ks),
        w.m.contains_key(q),
        stays(w, l, q, ks, s),
        names_edge(l, e) && e != l.load_edge,
    ensures
        parent(w.r.step_graph, s, e) matches Some(p) ==> stays(w, l, q, ks, p) || is_pad(
            optimized_graph(w.d),
            w.r.step_graph,
            p,
        ) || holds_aux_input(w, l, w.m[q].input, p),
{
    let c = chain_of(w.r, l, w.m[q]);
    if c.contains(s) {
        reveal(request_map_ok);
        reveal(request_ok);
        reveal(parents_stay);
        reveal(parents_in);
        assert(request_ok(w, l, w.m[q]));
        let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
        assert(parents_in(w, l, w.m[q].input, c[i], |p: StepId| c.contains(p)));
    } else {
        reveal(closed_among);
        reveal(goes_on_among);
        assert(goes_on_among(w, l, q, ks, s));
    }
}

/// Walking back from a step that `stays`, on an edge that the links name other than the load edge,
/// reaches only such steps, padding and steps that hold an auxiliary input of `q`.
proof fn lemma_kept_back(
    w: Served,
    l: LinksV,
    q: ReqId,
    ks: ISet<StepId>,
    s: StepId,
    e: EdgeId,
    k: nat,
)
    requires
        request_map_ok(w, l),
        closed_among(w, l, q, ks),
        pads_alone(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(q),
        stays(w, l, q, ks, s),
        names_edge(l, e) && e != l.load_edge,
    ensures
        ancestor(w.r.step_graph, s, e, k) matches Some(p) ==> stays(w, l, q, ks, p) || is_pad(
            optimized_graph(w.d),
            w.r.step_graph,
            p,
        ) || holds_aux_input(w, l, w.m[q].input, p),
    decreases k,
{
    reveal_with_fuel(ancestor, 1);
    if k > 0 {
        let k1 = (k - 1) as nat;
        lemma_kept_back(w, l, q, ks, s, e, k1);
        if let Some(t) = ancestor(w.r.step_graph, s, e, k1) {
            if is_pad(optimized_graph(w.d), w.r.step_graph, t) {
                lemma_pad_parent(optimized_graph(w.d), w.r.step_graph, t, e);
            } else if holds_aux_input(w, l, w.m[q].input, t) {
                lemma_aux_input_ends(w, l, w.m[q].input, t, e);
            } else {
                lemma_parent_kept(w, l, q, ks, t, e);
            }
        }
    }
}

/// A step that `stays` is of one of the rule's stages.
proof fn lemma_kept_stage(w: Served, l: LinksV, q: ReqId, ks: ISet<StepId>, v: ValueId)
    requires
        request_map_ok(w, l),
        closed_among(w, l, q, ks),
        w.m.contains_key(q),
        stays(w, l, q, ks, v.step),
        instantiated(optimized_graph(w.d), w.r.step_graph, v),
    ensures
        in_rule_stage(optimized_graph(w.d), l, v.node),
{
    let c = chain_of(w.r, l, w.m[q]);
    if c.contains(v.step) {
        reveal(request_map_ok);
        reveal(request_ok);
        reveal(input_token_step);
        assert(request_ok(w, l, w.m[q]));
        let i = choose|i: int| 0 <= i < c.len() && c[i] == v.step;
        assert(input_token_step(w, l, c[i]));
    } else {
        reveal(closed_among);
        reveal(goes_on_among);
        assert(goes_on_among(w, l, q, ks, v.step));
    }
}

/// What a value of `value_among` reads is again one.
proof fn lemma_input_kept(
    w: Served,
    l: LinksV,
    q: ReqId,
    ks: ISet<StepId>,
    v: ValueId,
    i: int,
    j: int,
)
    requires
        request_map_ok(w, l),
        closed_among(w, l, q, ks),
        forall|s: StepId| #[trigger] ks.contains(s) ==> group_of_one(w.r.step_graph, s),
        links_ok(optimized_graph(w.d), l),
        pads_alone(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(q),
        value_among(w, l, q, ks, v),
        instantiated(optimized_graph(w.d), w.r.step_graph, v),
        0 <= i < input_ids(optimized_graph(w.d), w.r.step_graph, v).len(),
        0 <= j < input_ids(optimized_graph(w.d), w.r.step_graph, v)[i].len(),
    ensures
        value_among(w, l, q, ks, input_ids(optimized_graph(w.d), w.r.step_graph, v)[i][j]),
{
    reveal(value_among);
    let (g, d, s) = (optimized_graph(w.d), w.r.step_graph, v.step);
    let inp = g.nodes[v.node].inputs[i];
    let ws = window_steps(d, s, inp.window);
    assert(input_ids(g, d, v)[i][j] == ValueId { step: ws[j], node: inp.source });
    let k = lemma_member(d, s, inp.window, j);
    let from = if holds_group(d, inp.window) {
        group_end(d, s)
    } else {
        s
    };
    reveal(links_ok);
    reveal(weights_loaded);
    if g.stages[l.load_stage].contains(inp.source) {
        reveal(load_stage_ok);
    } else if holds_aux_input(w, l, w.m[q].input, s) {
        lemma_aux_input_leaf(w, l, w.m[q].input, v, i);
        reveal_with_fuel(ancestor, 1);
    } else {
        assert(!g.stages[l.load_stage].contains(v.node));
        assert(is_pad(g, d, s) ==> from == s) by {
            reveal(request_map_ok);
            reveal(groups_stay);
        }
        if !is_pad(g, d, s) && chain_of(w.r, l, w.m[q]).contains(s) {
            lemma_group_stays(w, l, q, s);
        }
        if is_pad(g, d, s) {
            lemma_pad_back(g, d, s, inp.window.edge, k);
        } else if !holds_group(d, inp.window) && k == 0 {
            reveal_with_fuel(ancestor, 1);
        } else {
            assert(looks_back(inp));
            lemma_kept_stage(w, l, q, ks, v);
            assert(window_ok(inp, l)) by {
                reveal(windows_ok);
            }
            assert(stays(w, l, q, ks, from));
            lemma_kept_back(w, l, q, ks, from, inp.window.edge, k);
        }
    }
}

/// **Every value on a path of reads from a kept step is of a kept step, of the request's input
/// chain, of padding, of a step that holds an auxiliary input of the request, or a weight or what
/// the load stage made of one.** So nothing that a client gets was computed from a step that the
/// rule refused.
pub proof fn lemma_kept_reads(
    w: Served,
    l: LinksV,
    q: ReqId,
    ks: ISet<StepId>,
    p: Seq<ValueId>,
    m: int,
)
    requires
        request_map_ok(w, l),
        closed_among(w, l, q, ks),
        forall|s: StepId| #[trigger] ks.contains(s) ==> group_of_one(w.r.step_graph, s),
        links_ok(optimized_graph(w.d), l),
        pads_alone(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(q),
        read_path(optimized_graph(w.d), w.r.step_graph, p),
        ks.contains(p[0].step),
        0 <= m < p.len(),
    ensures
        value_among(w, l, q, ks, p[m]),
    decreases m,
{
    if m == 0 {
        reveal(value_among);
    } else {
        lemma_kept_reads(w, l, q, ks, p, m - 1);
        reveal(read_path);
        reveal(reads);
        let (g, a) = (optimized_graph(w.d), p[m - 1]);
        assert(reads(g, w.r.step_graph, p[m - 1], p[(m - 1) + 1]));
        let (i, j) = choose|i: int, j: int|
            0 <= i < input_ids(g, w.r.step_graph, a).len() && 0 <= j < input_ids(
                g,
                w.r.step_graph,
                a,
            )[i].len() && #[trigger] input_ids(g, w.r.step_graph, a)[i][j] == p[m];
        lemma_input_kept(w, l, q, ks, a, i, j);
    }
}

/// **The steps that a request keeps are closed**: what a rule shows of its history
/// (`StepRule::lemma_committed_fed`), as the reads use it.
pub proof fn lemma_kept_closed<S>(w: Served, l: LinksV, h: Deliveries<S>, q: ReqId)
    requires
        committed_closed(w, l, h) && w.m.contains_key(q),
    ensures
        closed_among(w, l, q, kept_steps(h, q)),
{
    reveal(closed_among);
    reveal(committed_closed);
    reveal(kept_by);
}

/// **A chain of closed steps computed on nothing outside it** (`output_chain_reads_own_only`), as
/// the release claim asks of the steps that a client's tokens come from.
pub proof fn lemma_chain_alone(w: Served, l: LinksV, q: ReqId, c: Seq<StepId>)
    requires
        request_map_ok(w, l),
        closed_among(w, l, q, ISet::new(|s: StepId| c.contains(s))),
        all_alone(w.r.step_graph, c),
        links_ok(optimized_graph(w.d), l),
        pads_alone(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(q),
    ensures
        output_chain_reads_own_only(w, l, q, c),
{
    reveal(output_chain_reads_own_only);
    lemma_all_alone(w.r.step_graph, c);
    let ks = ISet::new(|s: StepId| c.contains(s));
    assert forall|p: Seq<ValueId>, m: int|
        #![trigger read_path(optimized_graph(w.d), w.r.step_graph, p), p[m]]
        read_path(optimized_graph(w.d), w.r.step_graph, p) && c.contains(p[0].step) && 0 <= m
            < p.len() implies value_among(w, l, q, ks, p[m]) by {
        reveal(all_alone);
        lemma_kept_reads(w, l, q, ks, p, m);
    }
    reveal(value_among);
}

/// **The steps that a rule keeps computed on nothing outside them**
/// (`output_chain_reads_own_only`), by what the rule shows of its history
/// (`StepRule::lemma_committed_fed`).
pub proof fn lemma_kept_alone<S>(w: Served, l: LinksV, h: Deliveries<S>, q: ReqId, c: Seq<StepId>)
    requires
        request_map_ok(w, l) && committed_closed(w, l, h),
        links_ok(optimized_graph(w.d), l),
        step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(q),
        forall|s: StepId| #[trigger] c.contains(s) <==> kept_by(h, q, s),
        all_alone(w.r.step_graph, c),
    ensures
        output_chain_reads_own_only(w, l, q, c),
{
    lemma_kept_closed(w, l, h, q);
    lemma_pads_alone(optimized_graph(w.d), w.r.step_graph);
    assert(kept_steps(h, q) =~= ISet::new(|s: StepId| c.contains(s)));
    lemma_chain_alone(w, l, q, c);
}

// ---------------------------------------------------------------- The first of the kept steps
/// **The steps `c` are the first that request `q` keeps**: it keeps each of them, and a kept step
/// that is none of them was made after them all. So it is of the steps whose tokens a client was
/// given, where the last record kept more than its cut sent.
#[verifier::opaque]
pub open spec fn first_kept_steps<S>(h: Deliveries<S>, q: ReqId, c: Seq<StepId>) -> bool {
    &&& forall|s: StepId| #[trigger] c.contains(s) ==> kept_by(h, q, s)
    &&& forall|s: StepId, t: StepId| #[trigger]
        c.contains(s) && #[trigger] kept_by(h, q, t) && !c.contains(t) ==> s.0 < t.0
}

/// The steps `c` are all that request `q` keeps.
#[verifier::opaque]
pub open spec fn all_kept_steps<S>(h: Deliveries<S>, q: ReqId, c: Seq<StepId>) -> bool {
    forall|t: StepId| #[trigger] kept_by(h, q, t) ==> c.contains(t)
}

/// Each of the steps `c` was made after the one before it.
#[verifier::opaque]
pub open spec fn in_step_order(c: Seq<StepId>) -> bool {
    forall|i: int, j: int| 0 <= i < j < c.len() ==> (#[trigger] c[i]).0 < (#[trigger] c[j]).0
}

/// **The first of the kept steps computed on nothing but themselves and the request's input**
/// (`output_chain_reads_own_only`): no step reads a later one, so none of them reads a kept step
/// that is left out.
pub proof fn lemma_first_alone<S>(w: Served, l: LinksV, h: Deliveries<S>, q: ReqId, c: Seq<StepId>)
    requires
        request_map_ok(w, l) && committed_closed(w, l, h),
        links_ok(optimized_graph(w.d), l),
        pads_alone(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(q),
        first_kept_steps(h, q, c),
        all_alone(w.r.step_graph, c),
    ensures
        output_chain_reads_own_only(w, l, q, c),
{
    lemma_kept_closed(w, l, h, q);
    let (all, few) = (kept_steps(h, q), ISet::new(|s: StepId| c.contains(s)));
    assert(closed_among(w, l, q, few)) by {
        reveal(closed_among);
        reveal(goes_on_among);
        reveal(first_kept_steps);
        assert forall|s: StepId| #[trigger]
            few.contains(s) && !chain_of(w.r, l, w.m[q]).contains(s) implies goes_on_among(
            w,
            l,
            q,
            few,
            s,
        ) by {
            assert(c.contains(s) && all.contains(s));
            assert(goes_on_among(w, l, q, all, s));
            assert forall|e: EdgeId|
                (#[trigger] parent(w.r.step_graph, s, e)) is Some && all.contains(
                    parent(w.r.step_graph, s, e)->0,
                ) implies few.contains(parent(w.r.step_graph, s, e)->0) by {
                let p = parent(w.r.step_graph, s, e)->0;
                assert(p.0 < s.0 && kept_by(h, q, p));
                assert(c.contains(p));
            }
        }
    }
    lemma_chain_alone(w, l, q, c);
}

/// What one more entry adds to the steps that request `q` keeps.
pub proof fn lemma_kept_push<S>(h: Deliveries<S>, s: Delivered<S>, q: ReqId, t: StepId)
    ensures
        kept_by(h.push(s), q, t) <==> kept_by(h, q, t) || s.req == q && s.commit.steps.contains(t),
{
    reveal(kept_by);
    let h2 = h.push(s);
    assert(h2[h.len() as int] == s);
    if kept_by(h2, q, t) {
        let (i, j) = choose|i: int, j: int|
            0 <= i < h2.len() && 0 <= j < h2[i].commit.steps.len() && h2[i].req == q
                && #[trigger] h2[i].commit.steps[j] == t;
        if i < h.len() {
            assert(h[i].commit.steps[j] == t);
        } else {
            assert(s.commit.steps[j] == t);
        }
    }
    if kept_by(h, q, t) {
        let (i, j) = choose|i: int, j: int|
            0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() && h[i].req == q
                && #[trigger] h[i].commit.steps[j] == t;
        assert(h2[i].commit.steps[j] == t);
    }
    if s.req == q && s.commit.steps.contains(t) {
        let j = choose|j: int| 0 <= j < s.commit.steps.len() && s.commit.steps[j] == t;
        assert(h2[h.len() as int].commit.steps[j] == t);
    }
}

/// An entry that keeps no step of `q` changes nothing for it.
pub proof fn lemma_first_same<S>(h: Deliveries<S>, s: Delivered<S>, q: ReqId, c: Seq<StepId>)
    requires
        s.req != q || s.commit.steps.len() == 0,
    ensures
        first_kept_steps(h.push(s), q, c) == first_kept_steps(h, q, c),
        all_kept_steps(h.push(s), q, c) == all_kept_steps(h, q, c),
{
    assert forall|t: StepId|
        #![trigger kept_by(h.push(s), q, t)]
        #![trigger kept_by(h, q, t)]
        kept_by(h.push(s), q, t) == kept_by(h, q, t) by {
        lemma_kept_push(h, s, q, t);
    }
    reveal(first_kept_steps);
    reveal(all_kept_steps);
}

/// **The first `n` steps of one more entry of `q` go after `c`**, which was all that `q` kept: they
/// are then the first of what it keeps, and all of it if the entry has no more.
pub proof fn lemma_first_grows<S>(
    h: Deliveries<S>,
    s: Delivered<S>,
    q: ReqId,
    c: Seq<StepId>,
    n: int,
)
    requires
        s.req == q,
        first_kept_steps(h, q, c) && all_kept_steps(h, q, c),
        in_step_order(c + s.commit.steps),
        0 <= n <= s.commit.steps.len(),
    ensures
        first_kept_steps(h.push(s), q, c + s.commit.steps.take(n)),
        n == s.commit.steps.len() ==> all_kept_steps(h.push(s), q, c + s.commit.steps.take(n)),
{
    reveal(first_kept_steps);
    reveal(all_kept_steps);
    reveal(in_step_order);
    let (h2, whole, few) = (h.push(s), c + s.commit.steps, c + s.commit.steps.take(n));
    assert forall|t: StepId| #[trigger] few.contains(t) implies kept_by(h2, q, t) by {
        lemma_kept_push(h, s, q, t);
        let i = choose|i: int| 0 <= i < few.len() && few[i] == t;
        if i < c.len() {
            assert(c[i] == t);
            assert(c.contains(t));
        } else {
            assert(s.commit.steps[i - c.len()] == t);
        }
    }
    assert forall|t: StepId| #[trigger] kept_by(h2, q, t) && !few.contains(t) implies exists|k: int|

        n <= k < s.commit.steps.len() && s.commit.steps[k] == t by {
        lemma_kept_push(h, s, q, t);
        if kept_by(h, q, t) {
            let i = choose|i: int| 0 <= i < c.len() && c[i] == t;
            assert(few[i] == t);
        } else {
            let k = choose|k: int| 0 <= k < s.commit.steps.len() && s.commit.steps[k] == t;
            if k < n {
                assert(few[c.len() + k] == t);
            }
        }
    }
    assert forall|a: StepId, t: StepId| #[trigger]
        few.contains(a) && #[trigger] kept_by(h2, q, t) && !few.contains(t) implies a.0 < t.0 by {
        let i = choose|i: int| 0 <= i < few.len() && few[i] == a;
        let k = choose|k: int| n <= k < s.commit.steps.len() && s.commit.steps[k] == t;
        assert(whole[i] == a && whole[c.len() + k] == t);
    }
}

/// A request that has no entry keeps no step.
pub proof fn lemma_first_empty<S>(q: ReqId)
    ensures
        first_kept_steps(Seq::<Delivered<S>>::empty(), q, Seq::empty()) && all_kept_steps(
            Seq::<Delivered<S>>::empty(),
            q,
            Seq::empty(),
        ),
{
    reveal(first_kept_steps);
    reveal(all_kept_steps);
    reveal(kept_by);
}

/// All the steps that a request keeps are also the first that it keeps.
pub proof fn lemma_all_is_first<S>(h: Deliveries<S>, q: ReqId, c: Seq<StepId>)
    requires
        all_kept_steps(h, q, c),
        forall|s: StepId| #[trigger] c.contains(s) ==> kept_by(h, q, s),
    ensures
        first_kept_steps(h, q, c),
{
    reveal(all_kept_steps);
    reveal(first_kept_steps);
}

/// **A chain is in step order**: each step has the one before it as a parent.
pub proof fn lemma_chain_in_order(
    w: Served,
    l: LinksV,
    valid: ISet<TensorDataV>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        chain_ok(w, l, valid, q, c, outs),
    ensures
        in_step_order(c),
{
    assert forall|i: int, j: int| 0 <= i < j < c.len() implies (#[trigger] c[i]).0 < (
    #[trigger] c[j]).0 by {
        lemma_chain_below(w, l, valid, q, c, outs, (i, j));
    }
    reveal(in_step_order);
}

proof fn lemma_chain_below(
    w: Served,
    l: LinksV,
    valid: ISet<TensorDataV>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
    at: (int, int),
)
    requires
        chain_ok(w, l, valid, q, c, outs),
        0 <= at.0 < at.1 < c.len(),
    ensures
        c[at.0].0 < c[at.1].0,
    decreases at.1 - at.0,
{
    let (i, j) = at;
    assert(goes_on(w, l, c[j], c[j - 1], outs[j - 1])) by {
        reveal(chain_ok);
    }
    if i < j - 1 {
        lemma_chain_below(w, l, valid, q, c, outs, (i, j - 1));
    }
}

// ---------------------------------------------------------------- A run that serves one request
/// Step 0 is the load, which alone holds the weights, and is read over the load edge alone; every
/// other step is of a stage of the rule, and is of `c` or of `q`'s input chain.
#[verifier::opaque]
pub open spec fn serves_one(w: Served, l: LinksV, q: ReqId, c: Seq<StepId>) -> bool {
    let (d, st) = (w.r.step_graph, |s: StepId| w.r.step_graph.steps[s.0 as int].stage);
    &&& d.steps.len() > 0 && st(StepId(0)) == l.load_stage && !c.contains(StepId(0))
    &&& forall|s: StepId|
        0 < s.0 < d.steps.len() ==> (#[trigger] c.contains(s) || chain_of(w.r, l, w.m[q]).contains(
            s,
        )) && (st(s) == l.input_stage || st(s) == l.first_stage || st(s) == l.stage)
    &&& forall|s: StepId, e: EdgeId| #[trigger]
        parent(d, s, e) == Some(StepId(0)) ==> e == l.load_edge
    &&& all_alone(d, c)
}

/// Walking back from any step but the load step, on an edge other than the load edge, never reaches
/// the load step.
proof fn lemma_back_above(
    w: Served,
    l: LinksV,
    q: ReqId,
    c: Seq<StepId>,
    s: StepId,
    e: EdgeId,
    k: nat,
)
    requires
        serves_one(w, l, q, c),
        0 < s.0 < w.r.step_graph.steps.len() && e != l.load_edge,
    ensures
        ancestor(w.r.step_graph, s, e, k) matches Some(p) ==> 0 < p.0 <= s.0,
    decreases k,
{
    reveal(serves_one);
    reveal_with_fuel(ancestor, 1);
    if k > 0 {
        lemma_back_above(w, l, q, c, s, e, (k - 1) as nat);
        if let Some(t) = ancestor(w.r.step_graph, s, e, (k - 1) as nat) {
            if parent(w.r.step_graph, t, e) == Some(StepId(0)) {
                assert(e == l.load_edge);
            }
        }
    }
}

/// **In a run that serves one request nothing else can be read** (`output_chain_reads_own_only`).
/// This is for a given run whose steps are known.
pub proof fn lemma_one_alone(w: Served, l: LinksV, q: ReqId, c: Seq<StepId>)
    requires
        serves_one(w, l, q, c),
        links_ok(optimized_graph(w.d), l),
    ensures
        output_chain_reads_own_only(w, l, q, c),
{
    let (g, d) = (optimized_graph(w.d), w.r.step_graph);
    reveal(output_chain_reads_own_only);
    assert(all_alone(d, c)) by {
        reveal(serves_one);
    }
    lemma_all_alone(d, c);
    assert forall|p: Seq<ValueId>, m: int|
        #![trigger read_path(g, d, p), p[m]]
        read_path(g, d, p) && c.contains(p[0].step) && 0 <= m < p.len() implies c.contains(
        p[m].step,
    ) || chain_of(w.r, l, w.m[q]).contains(p[m].step) || load_alone(w, l, p[m].node) by {
        if m > 0 {
            reveal(read_path);
            reveal(reads);
            let (v, u) = (p[m - 1], p[(m - 1) + 1]);
            assert(reads(g, d, p[m - 1], p[(m - 1) + 1]));
            let (i, j) = choose|i: int, j: int|
                0 <= i < input_ids(g, d, v).len() && 0 <= j < input_ids(g, d, v)[i].len()
                    && #[trigger] input_ids(g, d, v)[i][j] == u;
            lemma_one_input(w, l, q, c, v, i, j);
        }
    }
}

/// What one input of a value reads: a node of the load stage, or a value of a step of `c` or of the
/// input chain.
proof fn lemma_one_input(w: Served, l: LinksV, q: ReqId, c: Seq<StepId>, v: ValueId, i: int, j: int)
    requires
        serves_one(w, l, q, c),
        links_ok(optimized_graph(w.d), l),
        instantiated(optimized_graph(w.d), w.r.step_graph, v),
        0 <= i < input_ids(optimized_graph(w.d), w.r.step_graph, v).len(),
        0 <= j < input_ids(optimized_graph(w.d), w.r.step_graph, v)[i].len(),
    ensures
        ({
            let u = input_ids(optimized_graph(w.d), w.r.step_graph, v)[i][j];
            c.contains(u.step) || chain_of(w.r, l, w.m[q]).contains(u.step) || load_alone(
                w,
                l,
                u.node,
            )
        }),
{
    let (g, d, s) = (optimized_graph(w.d), w.r.step_graph, v.step);
    let inp = g.nodes[v.node].inputs[i];
    let ws = window_steps(d, s, inp.window);
    assert(input_ids(g, d, v)[i][j] == ValueId { step: ws[j], node: inp.source });
    let k = lemma_member(d, s, inp.window, j);
    let from = if holds_group(d, inp.window) {
        group_end(d, s)
    } else {
        s
    };
    reveal(serves_one);
    reveal(links_ok);
    reveal(weights_loaded);
    reveal(load_stage_ok);
    if !g.stages[l.load_stage].contains(inp.source) {
        assert(!g.stages[l.load_stage].contains(v.node));
        assert(s.0 > 0);
        assert(c.contains(s) || chain_of(w.r, l, w.m[q]).contains(s));
        if !holds_group(d, inp.window) && k == 0 {
            reveal_with_fuel(ancestor, 1);
        } else {
            assert(looks_back(inp));
            assert(s.0 <= from.0 < d.steps.len()) by {
                reveal(group_whole);
            }
            lemma_back_above(w, l, q, c, from, inp.window.edge, k);
            assert(c.contains(ws[j]) || chain_of(w.r, l, w.m[q]).contains(ws[j]));
        }
    }
}

} // verus!
