//! **The batch's valuation cut to what one output was computed from** (`lemma_cut_env`). The cut is
//! the output's cone: every value on a path of reads from it. It holds no fault and no miss when
//! the output is clean, so in it every value has a number and the set of excuses is empty. And each
//! value in it is of a step of this answer up to this output, of the prompt, of one that holds an
//! auxiliary input of the request, or is a weight or what the load made of one.
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::{
    lemma_lands, lemma_reads_group, lemma_turn_alone, lemma_turn_late, value_definition_rank,
};
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::window::lemma_clean_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_step;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::model::eval::{Env, Sem, EvaluationContext};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Outcome, all_ok, ancestor_closed, clean, explains, node_ok, ok_values};
use coral_spec::model::explanation::{OutputExplanation, Reference, SeededRequest};
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::explains_output;
use coral_spec::model::graph::{OperatorGraph, StepGraph, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    GraphNodeId, operator_graph_shape_ok, holds_group, input_ids, instantiated, ranked_by,
    reads_group,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::derive;
use coral_spec::serving::links::LinksV;
use coral_spec::execution::session::ClaimRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    output_chain_reads_own_only, output_chain_valid_from, chain_ok, gave, load_alone,
    put_out_unread,
};
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{chain_of, read_path, reads, served_step_context};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{run_taint, evaluation_context_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
use coral_spec::execution::run::Run;
use coral_spec::model::value::TensorDataV;
use crate::serving::segments::RunChain;
use vstd::prelude::*;

verus! {

/// What `v` was computed from, `v` included: the values on the paths of reads that start at it.
#[verifier::opaque]
pub open spec fn cone(g: OperatorGraph, d: StepGraph, v: ValueId) -> ISet<ValueId> {
    ISet::new(
        |u: ValueId|
            exists|p: Seq<ValueId>| #[trigger] read_path(g, d, p) && p[0] == v && p.last() == u,
    )
}

/// `env`, of the values in `k` alone.
#[verifier::opaque]
pub open spec fn cut_env(env: Env, k: ISet<ValueId>) -> Env {
    IMap::new(|v: ValueId| env.contains_key(v) && k.contains(v), |v: ValueId| env[v])
}

/// The run that a client's rule reads, and the valuation of it that all clients have in common.
pub ghost struct ValuedRun {
    /// The run.
    pub w: Served,
    /// Its values.
    pub all: Env,
}

/// `all` is a valuation as the serving claim has one (`serve_holds`): it explains the run, names
/// each output that came back, and gives a clean one the number that came back.
#[verifier::opaque]
pub open spec fn valued(sem: Sem, d: Deployment, r: Run, all: Env) -> bool {
    &&& explains(evaluation_context_of(sem, d, r), run_taint(sem, d, r), all)
    &&& forall|k: int|
        #![trigger r.emitted[k]]
        0 <= k < r.emitted.len() ==> all.contains_key(r.emitted[k].value) && (clean(
            evaluation_context_of(sem, d, r),
            run_taint(sem, d, r),
            r.emitted[k].value,
        ) ==> all[r.emitted[k].value] == Outcome::Ok(r.emitted[k].out))
}

/// The serving claim has one.
pub proof fn lemma_valued(sem: Sem, d: Deployment, r: Run) -> (all: Env)
    requires
        serve_holds(sem, d, r),
    ensures
        valued(sem, d, r, all),
{
    reveal(serve_holds);
    reveal(valued);
    let (world, taint) = (evaluation_context_of(sem, d, r), run_taint(sem, d, r));
    choose|all: Env| #[trigger]
        explains(world, taint, all) && forall|k: int|
            #![trigger r.emitted[k]]
            0 <= k < r.emitted.len() ==> all.contains_key(r.emitted[k].value) && (clean(
                world,
                taint,
                r.emitted[k].value,
            ) ==> all[r.emitted[k].value] == Outcome::Ok(r.emitted[k].out))
}

/// The value of the output of step `s`.
// verus-lint: allow(no-new-open-spec-theorems): one value's name, written out
pub open spec fn output_of(l: LinksV, s: StepId) -> ValueId {
    ValueId { step: s, node: l.output }
}

/// `u` is of a step of the answer up to output `i`, of the prompt, of one that holds an auxiliary
/// input of the request, or of the load stage alone.
#[verifier::opaque]
pub open spec fn near(w: Served, l: LinksV, q: ReqId, s: Seq<StepId>, i: nat, u: ValueId) -> bool {
    ||| exists|j: int| 0 <= j <= i && j < s.len() && #[trigger] s[j] == u.step
    ||| chain_of(w.r, l, w.m[q]).contains(u.step)
    ||| load_alone(w, l, u.node)
    ||| aux_input_step(served_step_context(w), l, w.m[q].input, u.step)
}

// ---------------------------------------------------------------- The cone
proof fn lemma_cone_self(g: OperatorGraph, d: StepGraph, v: ValueId)
    ensures
        cone(g, d, v).contains(v),
{
    reveal(cone);
    reveal(read_path);
    let p = seq![v];
    assert(read_path(g, d, p) && p[0] == v && p.last() == v);
}

/// What a value of the cone reads is in it.
proof fn lemma_cone_reads(g: OperatorGraph, d: StepGraph, v: ValueId, u: ValueId, i: int, j: int)
    requires
        cone(g, d, v).contains(u) && instantiated(g, d, u),
        0 <= i < input_ids(g, d, u).len() && 0 <= j < input_ids(g, d, u)[i].len(),
    ensures
        cone(g, d, v).contains(input_ids(g, d, u)[i][j]),
{
    reveal(cone);
    reveal(read_path);
    reveal(reads);
    let p = choose|p: Seq<ValueId>| #[trigger] read_path(g, d, p) && p[0] == v && p.last() == u;
    let x = input_ids(g, d, u)[i][j];
    let n = p.push(x);
    assert(reads(g, d, u, x));
    assert forall|m: int| 0 <= m < n.len() - 1 implies #[trigger] reads(g, d, n[m], n[m + 1]) by {
        if m < p.len() - 1 {
            assert(reads(g, d, p[m], p[m + 1]));
        }
    }
    assert(read_path(g, d, n) && n[0] == v && n.last() == x);
}

/// One read: which input it is, and that it goes to a step that stands no later
/// (`value_definition_rank`).
proof fn lemma_read_at(g: OperatorGraph, d: StepGraph, a: ValueId, b: ValueId) -> (at: (int, int))
    requires
        reads(g, d, a, b),
    ensures
        instantiated(g, d, a) && 0 <= at.0 < input_ids(g, d, a).len() && 0 <= at.1 < input_ids(
            g,
            d,
            a,
        )[at.0].len(),
        input_ids(g, d, a)[at.0][at.1] == b,
        value_definition_rank(g, d, b.step) <= value_definition_rank(g, d, a.step),
{
    reveal(reads);
    let (i, j) = choose|i: int, j: int|
        0 <= i < input_ids(g, d, a).len() && 0 <= j < input_ids(g, d, a)[i].len()
            && #[trigger] input_ids(g, d, a)[i][j] == b;
    if holds_group(d, g.nodes[a.node].inputs[i].window) {
        lemma_reads_group(g, a.node, i);
    }
    lemma_lands(reads_group(g, d.group), d, a.step, g.nodes[a.node].inputs[i].window, j);
    (i, j)
}

/// A valuation that explains names every value on a path from one it names, in a graph that pads
/// nothing; an input-closed set holds them all; and none stands later.
proof fn lemma_along(
    w: EvaluationContext,
    faults: ISet<ValueId>,
    env: Env,
    k: ISet<ValueId>,
    p: Seq<ValueId>,
    m: int,
)
    requires
        explains(w, faults, env) && operator_graph_shape_ok(w.operator_graph)
            && w.operator_graph.padding.pad is None,
        ancestor_closed(w, k),
        read_path(w.operator_graph, w.step_graph, p) && env.contains_key(p[0]) && k.contains(p[0]),
        0 <= m < p.len(),
    ensures
        env.contains_key(p[m]) && k.contains(p[m]) && value_definition_rank(
            w.operator_graph,
            w.step_graph,
            p[m].step,
        ) <= value_definition_rank(w.operator_graph, w.step_graph, p[0].step),
    decreases m,
{
    if m > 0 {
        lemma_along(w, faults, env, k, p, m - 1);
        let (a, b) = (p[m - 1], p[m]);
        assert(reads(w.operator_graph, w.step_graph, a, b)) by {
            reveal(read_path);
            assert(reads(w.operator_graph, w.step_graph, p[m - 1], p[(m - 1) + 1]));
        }
        let (i, j) = lemma_read_at(w.operator_graph, w.step_graph, a, b);
        assert(node_ok(w, faults, env, a));
        assert(input_ids(w.operator_graph, w.step_graph, a).len()
            == w.operator_graph.nodes[a.node].inputs.len());
        assert(k.contains(input_ids(w.operator_graph, w.step_graph, a)[i][j]));
        assert(env.contains_key(input_ids(w.operator_graph, w.step_graph, a)[i][j]));
    }
}

// ---------------------------------------------------------------- The cut valuation
/// **Cut to the cone of a clean value, a valuation explains with no excuse**, and gives every value
/// a number.
pub proof fn lemma_cone_explains(w: EvaluationContext, faults: ISet<ValueId>, env: Env, v: ValueId)
    requires
        explains(w, faults, env) && operator_graph_shape_ok(w.operator_graph)
            && w.operator_graph.padding.pad is None,
        env.contains_key(v) && clean(w, faults, v),
    ensures
        ({
            let few = cut_env(env, cone(w.operator_graph, w.step_graph, v));
            &&& explains(w, ISet::empty(), few) && few.contains_key(v)
            &&& forall|u: ValueId| #[trigger]
                few.contains_key(u) ==> few[u] is Ok && few[u] == env[u] && clean(w, faults, u)
                    && cone(w.operator_graph, w.step_graph, v).contains(u)
        }),
{
    let (g, d) = (w.operator_graph, w.step_graph);
    let c = cone(g, d, v);
    let few = cut_env(env, c);
    let k = choose|k: ISet<ValueId>|
        k.contains(v) && ancestor_closed(w, k) && forall|x: ValueId| #[trigger]
            k.contains(x) ==> !faults.contains(x);
    let rank = choose|rank: spec_fn(GraphNodeId) -> nat| #[trigger] ranked_by(g, rank);
    reveal(cut_env);
    lemma_cone_self(g, d, v);
    assert forall|u: ValueId| #[trigger] c.contains(u) implies env.contains_key(u) && k.contains(
        u,
    ) by {
        reveal(cone);
        let p = choose|p: Seq<ValueId>| #[trigger] read_path(g, d, p) && p[0] == v && p.last() == u;
        assert(p.len() >= 1) by {
            reveal(read_path);
        }
        lemma_along(w, faults, env, k, p, p.len() - 1);
    }
    assert forall|u: ValueId| #[trigger] few.contains_key(u) implies few[u] is Ok && few[u]
        == env[u] && clean(w, faults, u) && c.contains(u) by {
        assert(c.contains(u));
        lemma_clean_ok(w, faults, env, k, rank, u);
    }
    assert forall|u: ValueId| #[trigger] few.contains_key(u) implies node_ok(
        w,
        ISet::empty(),
        few,
        u,
    ) by {
        assert(c.contains(u));
        assert(node_ok(w, faults, env, u));
        let ids = input_ids(g, d, u);
        assert forall|i: int, j: int|
            0 <= i < ids.len() && 0 <= j < ids[i].len() implies few.contains_key(
            #[trigger] ids[i][j],
        ) by {
            lemma_cone_reads(g, d, v, u, i, j);
        }
        assert(all_ok(few, ids));
        assert(all_ok(env, ids)) by {
            assert forall|i: int, j: int| 0 <= i < ids.len() && 0 <= j < ids[i].len() implies (
            #[trigger] env[ids[i][j]]) is Ok by {
                assert(few.contains_key(ids[i][j]));
            }
        }
        assert(ok_values(few, ids) =~~= ok_values(env, ids)) by {
            assert forall|i: int, j: int|
                0 <= i < ids.len() && 0 <= j < ids[i].len() implies few[#[trigger] ids[i][j]]
                == env[ids[i][j]] by {
                assert(few.contains_key(ids[i][j]));
            }
        }
    }
}

/// **Clean is a word on the cone alone**: a value that a valuation names is clean of `bad` exactly
/// when nothing that it was computed from is in `bad`. So what missed or faulted at a neighbour's
/// step does not count, since no path of reads leads there; what missed on a step of a shared
/// prefix does, for each request that reads it.
pub proof fn lemma_clean_is_cone(
    w: EvaluationContext,
    faults: ISet<ValueId>,
    env: Env,
    bad: ISet<ValueId>,
    v: ValueId,
)
    requires
        explains(w, faults, env) && operator_graph_shape_ok(w.operator_graph)
            && w.operator_graph.padding.pad is None,
        env.contains_key(v),
    ensures
        clean(w, bad, v) <==> forall|u: ValueId| #[trigger]
            cone(w.operator_graph, w.step_graph, v).contains(u) ==> !bad.contains(u),
{
    let (g, d) = (w.operator_graph, w.step_graph);
    let c = cone(g, d, v);
    let any = ISet::<ValueId>::full();
    lemma_cone_self(g, d, v);
    assert forall|k: ISet<ValueId>, u: ValueId|
        k.contains(v) && #[trigger] ancestor_closed(w, k) && #[trigger] c.contains(
            u,
        ) implies env.contains_key(u) && k.contains(u) by {
        reveal(cone);
        let p = choose|p: Seq<ValueId>| #[trigger] read_path(g, d, p) && p[0] == v && p.last() == u;
        assert(p.len() >= 1) by {
            reveal(read_path);
        }
        lemma_along(w, faults, env, k, p, p.len() - 1);
    }
    assert(ancestor_closed(w, any));
    assert(ancestor_closed(w, c)) by {
        assert forall|x: ValueId, i: int, j: int|
            #![trigger c.contains(x), input_ids(g, d, x)[i][j]]
            c.contains(x) && 0 <= i < input_ids(g, d, x).len() && 0 <= j < input_ids(
                g,
                d,
                x,
            )[i].len() implies c.contains(input_ids(g, d, x)[i][j]) by {
            assert(env.contains_key(x));
            assert(node_ok(w, faults, env, x));
            lemma_cone_reads(g, d, v, x, i, j);
        }
    }
}

/// An explanation has a value for everything that its output was computed from.
pub proof fn lemma_holds_cone(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    v: ValueId,
)
    requires
        explains_output(m, rule, q, y, i, x),
        operator_graph_shape_ok(derive(m.graph, m.cert)) && derive(
            m.graph,
            m.cert,
        ).padding.pad is None,
        cone(
            derive(m.graph, m.cert),
            x.step_graph,
            output_of(rule.links, x.steps[i as int]),
        ).contains(v),
    ensures
        x.env.contains_key(v),
{
    let g = derive(m.graph, m.cert);
    let w = EvaluationContext {
        operator_graph: g,
        step_graph: x.step_graph,
        policy: m.sem.policy,
        codecs: m.sem.codecs,
        ingress: x.ingress,
        weights: m.weights,
    };
    let o = output_of(rule.links, x.steps[i as int]);
    assert(explains(w, ISet::empty(), x.env) && x.env.contains_key(o)) by {
        reveal(explains_output);
    }
    reveal(cone);
    let p = choose|p: Seq<ValueId>| #[trigger]
        read_path(g, x.step_graph, p) && p[0] == o && p.last() == v;
    assert(p.len() >= 1) by {
        reveal(read_path);
    }
    lemma_along(w, ISet::empty(), x.env, ISet::full(), p, p.len() - 1);
}

// ---------------------------------------------------------------- One answer
/// The steps of an answer rise.
pub proof fn lemma_steps_rise(w: Served, rule: ClaimRule, run: RunChain, i: int, j: int)
    requires
        run.right(w, rule),
        0 <= i < j < run.steps.len(),
    ensures
        run.steps[i].0 < run.steps[j].0,
    decreases j - i,
{
    assert(run.steps[j - 1].0 < run.steps[j].0) by {
        reveal(output_chain_valid_from);
        reveal(chain_ok);
        assert(coral_spec::serving::session::goes_on(
            w,
            rule.links,
            run.steps[j],
            run.steps[j - 1],
            run.outs[j - 1],
        ));
    }
    if i < j - 1 {
        lemma_steps_rise(w, rule, run, i, j - 1);
    }
}

/// **What a clean output of an answer was computed from.** `env` has the values of the cone of
/// output `i` and no others; it explains them with no excuse; each has a number and is of a step
/// near this output (`near`); output `i` is among them; and each output of the answer among them is
/// the token that the client got. It is cut out of `all`, the run's valuation. `run`: the run of
/// the text that gave output `i`.
pub proof fn lemma_cut_env(v: ValuedRun, rule: ClaimRule, run: RunChain, i: nat) -> (env: Env)
    requires
        operator_graph_shape_ok(optimized_graph(v.w.d)) && optimized_graph(
            v.w.d,
        ).padding.pad is None,
        valued(v.w.sem, v.w.d, v.w.r, v.all),
        run.right(v.w, rule) && output_chain_reads_own_only(v.w, rule.links, run.q, run.steps),
        run.from <= i < run.steps.len() && clean(
            evaluation_context_of(v.w.sem, v.w.d, v.w.r),
            run_taint(v.w.sem, v.w.d, v.w.r),
            output_of(rule.links, run.steps[i as int]),
        ),
    ensures
        run.steps.len() == run.outs.len() && env.contains_key(
            output_of(rule.links, run.steps[i as int]),
        ),
        explains(evaluation_context_of(v.w.sem, v.w.d, v.w.r), ISet::empty(), env),
        forall|u: ValueId| #[trigger]
            env.contains_key(u) ==> v.all.contains_key(u) && env[u] == v.all[u],
        forall|u: ValueId| #[trigger]
            env.contains_key(u) ==> env[u] is Ok && cone(
                optimized_graph(v.w.d),
                v.w.r.step_graph,
                output_of(rule.links, run.steps[i as int]),
            ).contains(u) && near(v.w, rule.links, run.q, run.steps, i, u),
        forall|j: int|
            0 <= j < run.steps.len() && env.contains_key(
                output_of(rule.links, #[trigger] run.steps[j]),
            ) ==> match run.outs[j].meaning(v.w.sem.codecs) {
                Some(t) => env[output_of(rule.links, run.steps[j])] == Outcome::Ok(t),
                None => false,
            },
{
    let (w, all) = (v.w, v.all);
    let (l, world, taint) = (
        rule.links,
        evaluation_context_of(w.sem, w.d, w.r),
        run_taint(w.sem, w.d, w.r),
    );
    reveal(valued);
    // Each output that this run gave came back from it, and `all` names it.
    assert forall|j: int| run.from <= j < run.steps.len() implies all.contains_key(
        output_of(l, #[trigger] run.steps[j]),
    ) && (clean(world, taint, output_of(l, run.steps[j])) ==> match run.outs[j].meaning(
        w.sem.codecs,
    ) {
        Some(t) => all[output_of(l, run.steps[j])] == Outcome::Ok(t),
        None => false,
    }) by {
        assert(gave(w, l, run.steps[j], run.outs[j])) by {
            reveal(output_chain_valid_from);
            reveal(chain_ok);
            assert(w.m[run.q].own.contains(run.steps[j]));
        }
        reveal(gave);
    }
    assert(run.steps.len() == run.outs.len()) by {
        reveal(output_chain_valid_from);
        reveal(chain_ok);
    }
    let o = output_of(l, run.steps[i as int]);
    lemma_cone_explains(world, taint, all, o);
    let few = cut_env(all, cone(optimized_graph(w.d), w.r.step_graph, o));
    assert(forall|u: ValueId| #[trigger] few.contains_key(u) ==> all.contains_key(u)) by {
        reveal(cut_env);
    }
    assert forall|u: ValueId| #[trigger] few.contains_key(u) implies near(
        w,
        l,
        run.q,
        run.steps,
        i,
        u,
    ) by {
        assert(cone(optimized_graph(w.d), w.r.step_graph, o).contains(u));
        lemma_near(w, rule, run, i, u);
    }
    // What it put out at the place of a token already emitted to the client is not in the cone.
    assert forall|j: int|
        0 <= j < run.steps.len() && few.contains_key(
            output_of(l, #[trigger] run.steps[j]),
        ) implies run.from <= j by {
        let u = output_of(l, run.steps[j]);
        assert(cone(optimized_graph(w.d), w.r.step_graph, o).contains(u));
        lemma_output_place_unread(w, rule, run, i, j);
    }
    few
}

/// No output of the run's own was computed from what it put out at the place of a token already
/// emitted to the client.
proof fn lemma_output_place_unread(w: Served, rule: ClaimRule, run: RunChain, i: nat, j: int)
    requires
        run.right(w, rule) && run.from <= i < run.steps.len() && 0 <= j < run.steps.len(),
        cone(
            optimized_graph(w.d),
            w.r.step_graph,
            output_of(rule.links, run.steps[i as int]),
        ).contains(output_of(rule.links, run.steps[j])),
    ensures
        run.from <= j,
{
    reveal(output_chain_valid_from);
    reveal(chain_ok);
    reveal(put_out_unread);
    reveal(cone);
    let (g, d) = (optimized_graph(w.d), w.r.step_graph);
    let p = choose|p: Seq<ValueId>| #[trigger]
        read_path(g, d, p) && p[0] == output_of(rule.links, run.steps[i as int]) && p.last()
            == output_of(rule.links, run.steps[j]);
    let m = p.len() - 1;
    assert(p.len() >= 1) by {
        reveal(read_path);
    }
    assert(p[m] == output_of(rule.links, run.steps[j]) && run.steps[i as int] == p[0].step);
}

/// A value in the cone of output `i` is near it: no read goes to a step that stands later, and an
/// output's step is in no group, so none goes to a later step of the answer.
pub(super) proof fn lemma_near(w: Served, rule: ClaimRule, run: RunChain, i: nat, u: ValueId)
    requires
        optimized_graph(w.d).padding.pad is None,
        run.right(w, rule) && output_chain_reads_own_only(w, rule.links, run.q, run.steps),
        i < run.steps.len() && cone(
            optimized_graph(w.d),
            w.r.step_graph,
            output_of(rule.links, run.steps[i as int]),
        ).contains(u),
    ensures
        near(w, rule.links, run.q, run.steps, i, u),
{
    let (g, d, l) = (optimized_graph(w.d), w.r.step_graph, rule.links);
    reveal(cone);
    reveal(near);
    let p = choose|p: Seq<ValueId>| #[trigger]
        read_path(g, d, p) && p[0] == output_of(l, run.steps[i as int]) && p.last() == u;
    let m = p.len() - 1;
    assert(p.len() >= 1) by {
        reveal(read_path);
    }
    assert(run.steps.contains(p[0].step));
    lemma_path_older(g, d, p, m);
    reveal(output_chain_reads_own_only);
    assert(p[m] == u);
    assert(coral_spec::serving::session::group_of_one(d, run.steps[i as int]));
    lemma_turn_alone(reads_group(g, d.group), d, run.steps[i as int]);
    lemma_turn_late(reads_group(g, d.group), d, u.step);
    if run.steps.contains(u.step) {
        let j = choose|j: int| 0 <= j < run.steps.len() && run.steps[j] == u.step;
        if j > i {
            lemma_steps_rise(w, rule, run, i as int, j);
        }
        assert(run.steps[j] == u.step);
    }
}

/// No value on a path of reads stands later than the first.
proof fn lemma_path_older(g: OperatorGraph, d: StepGraph, p: Seq<ValueId>, m: int)
    requires
        read_path(g, d, p) && 0 <= m < p.len(),
    ensures
        value_definition_rank(g, d, p[m].step) <= value_definition_rank(g, d, p[0].step),
    decreases m,
{
    if m > 0 {
        lemma_path_older(g, d, p, m - 1);
        assert(reads(g, d, p[m - 1], p[m])) by {
            reveal(read_path);
            assert(reads(g, d, p[m - 1], p[(m - 1) + 1]));
        }
        let _ = lemma_read_at(g, d, p[m - 1], p[m]);
    }
}

} // verus!
