//! **What the rule's nodes mean**. The output node's operator is `Sample` (`lemma_op_samples`). A
//! value there that is known and free of faults is one that the operator accepts on what the node
//! reads (`lemma_rel_at`). The joining node gives the same token whether it comes from the input
//! leaf or from the device (`lemma_join_either_at`).
#[cfg(verus_keep_ghost)]
use crate::token::rule::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::feed_token::FeedToken;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{lemma_sample_wf, Sample};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::{ids_distinct, IdList, Named};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{At, OpList, OpSpec, acceptable, attr_words};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// A value of a discrete op that is `Ok` in a valuation that explains the graph, at a step that is
/// not padding, is a result that the op's `rel` accepts on its inputs there.
pub proof fn lemma_rel_at(
    world: EvaluationContext,
    faults: ISet<ValueId>,
    env: Env,
    id: ValueId,
    t: Tensor,
)
    requires
        explains(world, faults, env),
        env.contains_key(id),
        env[id] == Outcome::Ok(t),
        !is_pad(world.operator_graph, world.step_graph, id.step),
        world.operator_graph.kinds.contains_key(world.operator_graph.nodes[id.node].op),
        world.operator_graph.kinds[world.operator_graph.nodes[id.node].op] is Discrete,
    ensures
        (world.policy.rel)(
            world.operator_graph.nodes[id.node].op,
            ok_values(env, input_ids(world.operator_graph, world.step_graph, id)),
            t,
        ),
{
    assert(node_ok(world, faults, env, id));
}

/// If no two entries of the op list share an id, the entry with the id of `A` is the one that `At`
/// names.
proof fn lemma_op_index<A: OpSpec, O: OpList + At<A, S>, S>()
    requires
        ids_distinct::<O>(),
    ensures
        O::index_of(A::id()) == <O as At<A, S>>::pos(),
{
    <O as At<A, S>>::lemma_at();
    O::lemma_index_of(A::id());
    reveal(ids_distinct);
    let p = <O as At<A, S>>::pos();
    if O::index_of(A::id()) > p {
        assert(O::id_at(p as int) != A::id());
    } else if O::index_of(A::id()) < p {
        assert(O::id_at(O::index_of(A::id()) as int) == O::id_at(p as int));
    }
}

/// **The joining node gives the same token from the leaf as from the device**: what
/// `coral/feed-word` gives from the output `y`, whatever the leaf holds (`x`), it also gives from a
/// leaf that holds `y` when there is no output to read.
pub proof fn lemma_join_either_at<O: OpList + At<FeedToken, S>, S>(
    dd: DeploymentData,
    n: nat,
    vocab: nat,
    x: Tensor,
    y: Tensor,
    v: Tensor,
)
    requires
        ids_distinct::<O>(),
        joins_fed_token(dd, n, vocab),
        (operator_semantics_of::<O>(dd.policy.ops@).rel)(
            dd.reference_graph.den().nodes[node(n)].op,
            seq![seq![x], seq![y]],
            v,
        ),
    ensures
        (operator_semantics_of::<O>(dd.policy.ops@).rel)(
            dd.reference_graph.den().nodes[node(n)].op,
            seq![seq![y], Seq::<Tensor>::empty()],
            v,
        ),
{
    lemma_node(n);
    lemma_joins_fed_token(dd, n, vocab);
    reveal(coral_graph_ir::data::GraphData::den);
    reveal(operator_semantics_of);
    lemma_op_index::<FeedToken, O, S>();
    <O as At<FeedToken, S>>::lemma_at();
    let w = attr_words(dd.policy.ops@[dd.reference_graph.nodes@[n as int].op as int].attributes@);
    assert(acceptable::<FeedToken>(w, seq![seq![x], seq![y]], v));
    assert(acceptable::<FeedToken>(w, seq![seq![y], Seq::<Tensor>::empty()], v));
}

/// **The operator of the rule's output node is `Sample`**: in a deployment whose op table means
/// what the op list says, `Sample` accepts whatever the policy accepts at that node.
pub proof fn lemma_op_samples<O: OpList + At<Sample, S>, S>(dd: DeploymentData, n: nat, vocab: nat)
    requires
        ids_distinct::<O>(),
        emits_sample(dd, n, vocab),
    ensures
        ({
            let (g, op) = (dd.den().reference_graph, dd.den().reference_graph.nodes[node(n)].op);
            &&& g.nodes.contains_key(node(n)) && g.kinds.contains_key(op) && g.kinds[op] is Discrete
            &&& forall|ins: Seq<Seq<Tensor>>, t: Tensor| #[trigger]
                (operator_semantics_of::<O>(dd.policy.ops@).rel)(op, ins, t) ==> acceptable::<
                    Sample,
                >(seq![vocab], ins, t)
        }),
{
    lemma_node(n);
    let op = dd.reference_graph.nodes@[n as int].op;
    let row = dd.policy.ops@[op as int];
    reveal(coral_graph_ir::data::GraphData::den);
    reveal(operator_semantics_of);
    lemma_op_index::<Sample, O, S>();
    <O as At<Sample, S>>::lemma_at();
    lemma_emits_sample(dd, n, vocab);
    lemma_sample_wf(attr_words(row.attributes@));
    assert(attr_words(row.attributes@)[0] == row.attributes@[0] as nat);
    assert(attr_words(row.attributes@) =~= seq![vocab]);
    assert(dd.den().reference_graph == dd.reference_graph.den());
    assert(dd.reference_graph.den().kinds[OpId(op as nat)]
        == dd.reference_graph.kinds@[op as int].den());
}

} // verus!
