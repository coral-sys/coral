//! The existence form, `lemma_clean_value_has_reference`: under an exact policy, a clean full value
//! of the optimized graph that a valuation names has an exact reference rollout of the reference
//! graph naming its base value. Certificates may use partitions (chained or not), replicas and
//! laws; padded steps are zeros.
//!
//! Part 1: the reference valuations of the reference graph agree wherever two of them name a value
//! (`lemma_ref_unique`), so their union `big` is itself a reference valuation (`lemma_big_ok`), and
//! a value whose inputs it names and whose exact value is defined with the reference graph's length
//! is in it (`lemma_big_extend`). Existence is then membership in `big`. Parts 2 (`invariant`,
//! `kinds`) and 3 (`cone`): an induction over the minimal cone of the value, by the place of the
//! step (`value_definition_rank`), then `optimized_graph_rank`, then the lemma, shows that `big`
//! names each base value: a part through its base's inputs, a chained producer through all its
//! parts, a law top through its law cone (`laws_cover`), with `law_defined_ok` making the replaced
//! op defined.
//!
//! It has two premises of its own, both of `coral_spec::{model::eval, optimization::preservation}`:
//! `exact_lens_ok` (exact results on reference-shaped inputs have the reference graph's lengths)
//! and `pad_slices_ok` (a plan's slice ops keep the zeros of padded sources). The plan verifier
//! establishes them at startup for every well-formed step graph (`exact_lens_all`,
//! `pad_slices_all`). `laws_cover` (a law reads every input of the node it replaces) is a clause of
//! `admissible_data`.
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::derive_proof::exact::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::derive_proof::exact2::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::derive_proof::exact3::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::expand_lemmas::dag::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::expand_lemmas::lemmas::*;
use crate::optimization::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

mod invariant;
mod kinds;
mod cone;
#[cfg(verus_keep_ghost)]
pub use invariant::*;
#[cfg(verus_keep_ghost)]
pub use kinds::*;
#[cfg(verus_keep_ghost)]
pub use cone::*;

verus! {

// ---------------------------------------------------------------- Reference valuations agree
proof fn lemma_ref_unique_rec(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    e1: Env,
    e2: Env,
    r1: spec_fn(GraphNodeId) -> nat,
    v: ValueId,
)
    requires
        operator_graph_wf(g1),
        ranked_by(g1, r1),
        is_reference_env(p, g1, step_graph, ingress, weights, e1),
        is_reference_env(p, g1, step_graph, ingress, weights, e2),
        e1.contains_key(v),
        e2.contains_key(v),
    ensures
        e1[v] == e2[v],
    decreases value_definition_rank(g1, step_graph, v.step), r1(v.node),
{
    lemma_ref_ok(p, g1, step_graph, ingress, weights, e1, v);
    lemma_ref_ok(p, g1, step_graph, ingress, weights, e2, v);
    if is_pad(g1, step_graph, v.step) {
        return;
    }
    lemma_ref_leaf(p, g1, step_graph, ingress, weights, e1, v);
    lemma_ref_leaf(p, g1, step_graph, ingress, weights, e2, v);
    let nd = g1.nodes[v.node];
    if !(g1.kinds[nd.op] is ClientInput) && !(g1.kinds[nd.op] is Weight) {
        lemma_ref_step(p, g1, step_graph, ingress, weights, e1, v);
        lemma_ref_step(p, g1, step_graph, ingress, weights, e2, v);
        let ids = input_ids(g1, step_graph, v);
        assert forall|i: int, j: int|
            0 <= i < ids.len() && 0 <= j < ids[i].len() implies #[trigger] e1[ids[i][j]]
            == e2[ids[i][j]] by {
            lemma_input_smaller(g1, step_graph, r1, v, i, j);
            lemma_ref_unique_rec(p, g1, step_graph, ingress, weights, e1, e2, r1, ids[i][j]);
        }
        assert forall|i: int| 0 <= i < ids.len() implies #[trigger] ok_values(e1, ids)[i]
            =~= ok_values(e2, ids)[i] by {
            assert forall|j: int| 0 <= j < ids[i].len() implies ok_values(e1, ids)[i][j]
                == ok_values(e2, ids)[i][j] by {
                assert(e1[ids[i][j]] == e2[ids[i][j]]);
            }
        }
        assert(ok_values(e1, ids) =~= ok_values(e2, ids));
    }
}

/// Two reference valuations agree on every value both name.
pub proof fn lemma_ref_unique(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    e1: Env,
    e2: Env,
    v: ValueId,
)
    requires
        operator_graph_wf(g1),
        is_reference_env(p, g1, step_graph, ingress, weights, e1),
        is_reference_env(p, g1, step_graph, ingress, weights, e2),
        e1.contains_key(v),
        e2.contains_key(v),
    ensures
        e1[v] == e2[v],
{
    assert(same_step_acyclic(g1));
    let r1 = choose|r: spec_fn(GraphNodeId) -> nat| ranked_by(g1, r);
    lemma_ref_unique_rec(p, g1, step_graph, ingress, weights, e1, e2, r1, v);
}

// ---------------------------------------------------------------- The union of all reference
// valuations
/// Some reference valuation names `v`.
pub open spec fn has_ref(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    v: ValueId,
) -> bool {
    exists|e: Env| #[trigger]
        is_reference_env(p, g1, step_graph, ingress, weights, e) && e.contains_key(v)
}

/// `big` is the union of all reference valuations: it names exactly the values some reference
/// valuation names, each at a value one of them holds there (the value is unique,
/// `lemma_ref_unique`).
#[verifier::opaque]
pub open spec fn is_big(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    big: Env,
) -> bool {
    &&& forall|v: ValueId| #[trigger]
        big.contains_key(v) == has_ref(p, g1, step_graph, ingress, weights, v)
    &&& forall|v: ValueId| #[trigger]
        big.contains_key(v) ==> exists|e: Env| #[trigger]
            is_reference_env(p, g1, step_graph, ingress, weights, e) && e.contains_key(v) && e[v]
                == big[v]
}

/// The union of all reference valuations exists.
pub proof fn lemma_big_exists(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
) -> (big: Env)
    ensures
        is_big(p, g1, step_graph, ingress, weights, big),
{
    let big = IMap::new(
        |v: ValueId| has_ref(p, g1, step_graph, ingress, weights, v),
        |v: ValueId|
            (choose|e: Env| #[trigger]
                is_reference_env(p, g1, step_graph, ingress, weights, e) && e.contains_key(v))[v],
    );
    assert forall|v: ValueId| #[trigger] big.contains_key(v) implies exists|e: Env| #[trigger]
        is_reference_env(p, g1, step_graph, ingress, weights, e) && e.contains_key(v) && e[v]
            == big[v] by {
        let e = choose|e: Env| #[trigger]
            is_reference_env(p, g1, step_graph, ingress, weights, e) && e.contains_key(v);
        assert(e[v] == big[v]);
    }
    reveal(is_big);
    big
}

/// Any reference valuation naming `v` agrees with `big` at `v`.
pub proof fn lemma_big_at(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    e: Env,
    v: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        operator_graph_wf(g1),
        is_reference_env(p, g1, step_graph, ingress, weights, e),
        e.contains_key(v),
    ensures
        big.contains_key(v),
        big[v] == e[v],
{
    reveal(is_big);
    assert(has_ref(p, g1, step_graph, ingress, weights, v));
    assert(big.contains_key(v));
    let e0 = choose|e0: Env| #[trigger]
        is_reference_env(p, g1, step_graph, ingress, weights, e0) && e0.contains_key(v) && e0[v]
            == big[v];
    lemma_ref_unique(p, g1, step_graph, ingress, weights, e0, e, v);
}

/// One value `v` of `e` stays locally valid in `big`: `big` agrees with `e` on `v` and on its
/// inputs.
proof fn lemma_big_node(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    e: Env,
    v: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        operator_graph_wf(g1),
        is_reference_env(p, g1, step_graph, ingress, weights, e),
        e.contains_key(v),
    ensures
        node_ok(
            exact_reference_context(p, g1, step_graph, ingress, weights),
            ISet::empty(),
            big,
            v,
        ),
{
    let w1 = exact_reference_context(p, g1, step_graph, ingress, weights);
    lemma_big_at(p, g1, step_graph, ingress, weights, e, v, big);
    assert(node_ok(w1, ISet::empty(), e, v)) by {
        reveal(is_reference_env);
    }
    let ids = input_ids(g1, step_graph, v);
    let nd = g1.nodes[v.node];
    if !is_pad(g1, step_graph, v.step) && !(g1.kinds[nd.op] is ClientInput) && !(
    g1.kinds[nd.op] is Weight) {
        lemma_ref_step(p, g1, step_graph, ingress, weights, e, v);
        assert forall|i: int, j: int|
            0 <= i < ids.len() && 0 <= j < ids[i].len() implies big.contains_key(
            #[trigger] ids[i][j],
        ) && big[ids[i][j]] == e[ids[i][j]] by {
            lemma_big_at(p, g1, step_graph, ingress, weights, e, ids[i][j], big);
        }
        assert forall|i: int| 0 <= i < ids.len() implies #[trigger] ok_values(big, ids)[i]
            =~= ok_values(e, ids)[i] by {
            assert forall|j: int| 0 <= j < ids[i].len() implies ok_values(big, ids)[i][j]
                == ok_values(e, ids)[i][j] by {
                assert(big[ids[i][j]] == e[ids[i][j]]);
            }
        }
        assert(ok_values(big, ids) =~= ok_values(e, ids));
        lemma_ref_ok_all(p, g1, step_graph, ingress, weights, e, ids);
        assert(all_ok(big, ids));
    }
}

/// **The union of all reference valuations is a reference valuation.**
pub proof fn lemma_big_ok(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        operator_graph_wf(g1),
    ensures
        is_reference_env(p, g1, step_graph, ingress, weights, big),
{
    assert forall|v: ValueId| #[trigger] big.contains_key(v) implies node_ok(
        exact_reference_context(p, g1, step_graph, ingress, weights),
        ISet::empty(),
        big,
        v,
    ) by {
        reveal(is_big);
        let e = choose|e: Env| #[trigger]
            is_reference_env(p, g1, step_graph, ingress, weights, e) && e.contains_key(v) && e[v]
                == big[v];
        lemma_big_node(p, g1, step_graph, ingress, weights, e, v, big);
    }
    reveal(is_reference_env);
}

/// **Extension: a value whose inputs `big` names, with an exact value of the reference graph's
/// length (or a leaf at its ingress value or weight), is in `big` at that value.** `big` with `v`
/// added is a reference valuation.
pub proof fn lemma_big_extend(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    v: ValueId,
    t: Tensor,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        operator_graph_wf(g1),
        instantiated(g1, step_graph, v),
        t.len() == (g1.lens)(v),
        is_pad(g1, step_graph, v.step) ==> t == zero_tensor((g1.lens)(v)),
        !is_pad(g1, step_graph, v.step) && g1.kinds[g1.nodes[v.node].op] is ClientInput
            ==> ingress.contains_key(v) && t == ingress[v],
        !is_pad(g1, step_graph, v.step) && g1.kinds[g1.nodes[v.node].op] is Weight
            ==> weights.contains_key(v.node) && t == weights[v.node],
        !is_pad(g1, step_graph, v.step) && !(g1.kinds[g1.nodes[v.node].op] is ClientInput) && !(
        g1.kinds[g1.nodes[v.node].op] is Weight) ==> {
            let ids = input_ids(g1, step_graph, v);
            &&& forall|i: int, j: int|
                0 <= i < ids.len() && 0 <= j < ids[i].len() ==> big.contains_key(
                    #[trigger] ids[i][j],
                )
            &&& (p.exact)(g1.nodes[v.node].op, ok_values(big, ids)) == Some(t)
        },
    ensures
        big.contains_key(v),
        big[v] == Outcome::Ok(t),
{
    let w1 = exact_reference_context(p, g1, step_graph, ingress, weights);
    lemma_big_ok(p, g1, step_graph, ingress, weights, big);
    let e = big.insert(v, Outcome::Ok(t));
    let ids = input_ids(g1, step_graph, v);
    let nd = g1.nodes[v.node];
    assert(same_step_acyclic(g1));
    let r1 = choose|r: spec_fn(GraphNodeId) -> nat| ranked_by(g1, r);
    // The inputs of `v` are not `v` (earlier step, or smaller rank), so `e` agrees with `big` on
    // them.
    if !is_pad(g1, step_graph, v.step) && !(g1.kinds[nd.op] is ClientInput) && !(
    g1.kinds[nd.op] is Weight) {
        assert forall|i: int, j: int|
            0 <= i < ids.len() && 0 <= j < ids[i].len() implies #[trigger] ids[i][j] != v by {
            lemma_input_smaller(g1, step_graph, r1, v, i, j);
        }
        lemma_ref_ok_all(p, g1, step_graph, ingress, weights, big, ids);
        assert forall|i: int| 0 <= i < ids.len() implies #[trigger] ok_values(e, ids)[i]
            =~= ok_values(big, ids)[i] by {
            assert forall|j: int| 0 <= j < ids[i].len() implies ok_values(e, ids)[i][j]
                == ok_values(big, ids)[i][j] by {
                assert(ids[i][j] != v);
            }
        }
        assert(ok_values(e, ids) =~= ok_values(big, ids));
        assert(all_ok(e, ids));
    }
    assert(node_ok(w1, ISet::empty(), e, v));
    // Every other value of `e` is `big`'s, locally valid there; its inputs are `big`'s too, and
    // `v`, if named, agrees.
    assert forall|x: ValueId| #[trigger] e.contains_key(x) implies node_ok(
        w1,
        ISet::empty(),
        e,
        x,
    ) by {
        if x != v {
            lemma_big_keep(p, g1, step_graph, ingress, weights, v, t, x, big);
        }
    }
    assert(is_reference_env(p, g1, step_graph, ingress, weights, e)) by {
        reveal(is_reference_env);
    }
    lemma_big_at(p, g1, step_graph, ingress, weights, e, v, big);
}

/// If a reference valuation names every value of `ids`, it holds an `Ok` value for each.
proof fn lemma_ref_ok_all(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    e: Env,
    ids: Seq<Seq<ValueId>>,
)
    requires
        operator_graph_wf(g1),
        is_reference_env(p, g1, step_graph, ingress, weights, e),
        forall|i: int, j: int|
            0 <= i < ids.len() && 0 <= j < ids[i].len() ==> e.contains_key(#[trigger] ids[i][j]),
    ensures
        all_ok(e, ids),
{
    assert forall|i: int, j: int| 0 <= i < ids.len() && 0 <= j < ids[i].len() implies (
    #[trigger] e[ids[i][j]]) is Ok by {
        lemma_ref_ok(p, g1, step_graph, ingress, weights, e, ids[i][j]);
    }
}

/// A value `x != v` of `big` stays locally valid after adding `v` at `t`: if `x` reads `v`, `big`
/// already names `v` (it names `x`'s inputs) and holds `Ok(t)` there (`lemma_big_value`), so
/// nothing `x` reads changes.
proof fn lemma_big_keep(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    v: ValueId,
    t: Tensor,
    x: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        operator_graph_wf(g1),
        is_reference_env(p, g1, step_graph, ingress, weights, big),
        node_ok(
            exact_reference_context(p, g1, step_graph, ingress, weights),
            ISet::empty(),
            big.insert(v, Outcome::Ok(t)),
            v,
        ),
        big.contains_key(x),
        x != v,
    ensures
        node_ok(
            exact_reference_context(p, g1, step_graph, ingress, weights),
            ISet::empty(),
            big.insert(v, Outcome::Ok(t)),
            x,
        ),
{
    let w1 = exact_reference_context(p, g1, step_graph, ingress, weights);
    let e = big.insert(v, Outcome::Ok(t));
    assert(node_ok(w1, ISet::empty(), big, x)) by {
        reveal(is_reference_env);
    }
    if big.contains_key(v) {
        lemma_big_value(p, g1, step_graph, ingress, weights, v, t, big);
    }
    let ids = input_ids(g1, step_graph, x);
    let nd = g1.nodes[x.node];
    if !is_pad(g1, step_graph, x.step) && !(g1.kinds[nd.op] is ClientInput) && !(
    g1.kinds[nd.op] is Weight) {
        lemma_ref_step(p, g1, step_graph, ingress, weights, big, x);
        assert forall|i: int, j: int|
            0 <= i < ids.len() && 0 <= j < ids[i].len() implies #[trigger] e[ids[i][j]]
            == big[ids[i][j]] by {
            if ids[i][j] == v {
                assert(big.contains_key(v));
            }
        }
        assert forall|i: int| 0 <= i < ids.len() implies #[trigger] ok_values(e, ids)[i]
            =~= ok_values(big, ids)[i] by {
            assert forall|j: int| 0 <= j < ids[i].len() implies ok_values(e, ids)[i][j]
                == ok_values(big, ids)[i][j] by {
                assert(e[ids[i][j]] == big[ids[i][j]]);
            }
        }
        assert(ok_values(e, ids) =~= ok_values(big, ids));
        lemma_ref_ok_all(p, g1, step_graph, ingress, weights, big, ids);
        assert(all_ok(e, ids));
    }
}

/// If `big` already names `v` and `v` is locally valid at `Ok(t)` with `big`'s inputs, `big` holds
/// `Ok(t)`.
proof fn lemma_big_value(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    v: ValueId,
    t: Tensor,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        operator_graph_wf(g1),
        is_reference_env(p, g1, step_graph, ingress, weights, big),
        node_ok(
            exact_reference_context(p, g1, step_graph, ingress, weights),
            ISet::empty(),
            big.insert(v, Outcome::Ok(t)),
            v,
        ),
        big.contains_key(v),
    ensures
        big[v] == Outcome::Ok(t),
{
    let w1 = exact_reference_context(p, g1, step_graph, ingress, weights);
    let e = big.insert(v, Outcome::Ok(t));
    assert(same_step_acyclic(g1));
    let r1 = choose|r: spec_fn(GraphNodeId) -> nat| ranked_by(g1, r);
    lemma_ref_ok(p, g1, step_graph, ingress, weights, big, v);
    if is_pad(g1, step_graph, v.step) {
        return;
    }
    lemma_ref_leaf(p, g1, step_graph, ingress, weights, big, v);
    let ids = input_ids(g1, step_graph, v);
    let nd = g1.nodes[v.node];
    if !(g1.kinds[nd.op] is ClientInput) && !(g1.kinds[nd.op] is Weight) {
        lemma_ref_step(p, g1, step_graph, ingress, weights, big, v);
        assert forall|i: int, j: int|
            0 <= i < ids.len() && 0 <= j < ids[i].len() implies #[trigger] ids[i][j] != v by {
            lemma_input_smaller(g1, step_graph, r1, v, i, j);
        }
        lemma_ref_ok_all(p, g1, step_graph, ingress, weights, big, ids);
        assert forall|i: int| 0 <= i < ids.len() implies #[trigger] ok_values(e, ids)[i]
            =~= ok_values(big, ids)[i] by {
            assert forall|j: int| 0 <= j < ids[i].len() implies ok_values(e, ids)[i][j]
                == ok_values(big, ids)[i][j] by {
                assert(ids[i][j] != v);
            }
        }
        assert(ok_values(e, ids) =~= ok_values(big, ids));
    }
}

/// **The existence form** of `lemma_derive_clean_exact`: for a certificate passing its data checks,
/// whose laws read every input they replace (`laws_cover`), under an exact policy whose partitions
/// and laws satisfy their exact laws (`partitions_right`, `laws_right`, both with definedness),
/// whose exact results have the reference graph's lengths and whose slice ops keep padded zeros, a
/// clean full optimized-graph value that a valuation names has an exact reference rollout of the
/// reference graph naming its base value.
pub proof fn lemma_clean_value_has_reference(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    w: ValueId,
)
    requires
        rewrites_ok(g1, cert),
        laws_right(p, g1, cert),
        laws_cover(g1, cert),
        operator_graph_shape_ok(derive(g1, cert)),
        exact_policy(p),
        partitions_right(p, g1, cert),
        exact_lens_ok(p, g1, step_graph),
        pad_slices_ok(p, g1, cert, step_graph),
        explains(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, env),
        clean(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, w),
        env.contains_key(w),
        full_node(cert, w.node),
    ensures
        exists|ref_env: Env| #[trigger]
            reference_env(p, g1, step_graph, ingress, weights, ref_env) && ref_env.contains_key(
                base_val(w),
            ),
{
    let w2 = optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights);
    let big = lemma_big_exists(p, g1, step_graph, ingress, weights);
    let a = anc(w2, w);
    assert(same_step_acyclic(g1));
    let r1 = choose|r: spec_fn(GraphNodeId) -> nat| ranked_by(g1, r);
    let s = choose|s: ISet<ValueId>|
        s.contains(w) && ancestor_closed(w2, s) && forall|x: ValueId| #[trigger]
            s.contains(x) ==> !faults.contains(x);
    assert(explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env))
        by {
        reveal(explains_optimized_graph);
    }
    lemma_env_node(p, g1, cert, step_graph, cx, ingress, weights, faults, env, w);
    lemma_full_node_is_no_part(g1, cert, w);
    // The valuation names a set holding `w`, closed past its non-padding values.
    let en = ISet::new(|x: ValueId| env.contains_key(x));
    lemma_derive_fields(g1, cert);
    assert(closed_past_padding(w2, en)) by {
        assert forall|x: ValueId, i: int, j: int|
            #![trigger en.contains(x), input_ids(w2.operator_graph, w2.step_graph, x)[i][j]]
            en.contains(x) && !is_pad(w2.operator_graph, w2.step_graph, x.step) && 0 <= i
                < input_ids(w2.operator_graph, w2.step_graph, x).len() && 0 <= j < input_ids(
                w2.operator_graph,
                w2.step_graph,
                x,
            )[i].len() implies en.contains(
            input_ids(w2.operator_graph, w2.step_graph, x)[i][j],
        ) by {
            assert(is_pad(w2.operator_graph, w2.step_graph, x.step) == is_pad(
                g1,
                step_graph,
                x.step,
            ));
            lemma_env_node(p, g1, cert, step_graph, cx, ingress, weights, faults, env, x);
            if !(g1.kinds[derive(g1, cert).nodes[x.node].op] is ClientInput) && !(g1.kinds[derive(
                g1,
                cert,
            ).nodes[x.node].op] is Weight) {
                lemma_env_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, x);
            } else {
                assert(operator_graph_nodes_ok(derive(g1, cert)));
            }
        }
    }
    lemma_closed_past_padding(w2, s);
    lemma_anc(w2, w, en);
    lemma_anc(w2, w, s);
    lemma_minimal_cone_has_siblings(p, w2, g1, cert, w);
    assert(cone_ok(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a)) by {
        reveal(cone_ok);
    }
    lemma_cone_value_has_image(
        p,
        g1,
        cert,
        step_graph,
        cx,
        ingress,
        weights,
        faults,
        env,
        a,
        r1,
        w,
        big,
    );
    lemma_big_ok(p, g1, step_graph, ingress, weights, big);
    assert(reference_env(p, g1, step_graph, ingress, weights, big)) by {
        reveal(is_reference_env);
    }
}

} // verus!
