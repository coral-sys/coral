//! **The served model is the named checkpoint**: the premise that verified startup discharges
//! (`weights_loaded`), and the proof that a client may then rely on `serves_checkpoint`, which is
//! defined in coral-runtime-plugin beside what a row of a weight holds. In `theorem_e2e` it is an
//! implication of its own, so a wrong pin voids this statement and no other.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::GraphData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::{
    operator_graph_matches, is_weight, weight_source_ok, weights_ok, WeightSourceData,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, Deployment};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Scalar, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, OpId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::loader::{
    checkpoint_weights, lemma_weights_from_checkpoint, places::SourceTensorPlaces,
    all_sources_checked, weights_from_checkpoint,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::{
    files_pinned, source_element, source_holds, source_leaf, serves_checkpoint, weight_leaf,
};

verus! {

/// What loading the weights establishes: the files are the pinned ones, the deployment's graph is
/// the model's, each weight leaf has one row, and the run's weights are the tensors of these rows.
/// Verified startup has it from `verify_plan` and `check_weights`.
// verus-lint: allow(no-new-open-spec): theorem_e2e's premise for the checkpoint, which callers read as stated
#[verifier::opaque]
pub open spec fn weights_loaded<F: CheckpointFormat, C: CodecList>(
    d: Deployment,
    r: Run,
    k: Checkpoint<F>,
) -> bool {
    &&& files_pinned(k.files, k.pins)
    &&& operator_graph_matches(d.reference_graph, k.model.graph.den())
    &&& weights_ok(k.model)
    &&& weights_from_checkpoint::<F, C>(k.model, k.files, r.weights)
}

/// **What `verify_plan` and `check_weights` give together**, for a run that starts with the
/// checkpoint's weights. Verified startup chooses the run's `weights`, which are ghost, as
/// `checkpoint_weights`. `check_weights` found that the tensors of every row are in the files
/// (`at`).
pub proof fn lemma_weights_loaded<F: CheckpointFormat, C: CodecList>(
    d: Deployment,
    r: Run,
    k: Checkpoint<F>,
    at: SourceTensorPlaces,
)
    requires
        files_pinned(k.files, k.pins),
        operator_graph_matches(d.reference_graph, k.model.graph.den()),
        weights_ok(k.model),
        all_sources_checked::<F, C>(k.model, k.files, at),
        r.weights == checkpoint_weights::<F, C>(k.model, k.files),
    ensures
        weights_loaded::<F, C>(d, r, k),
{
    reveal(weights_loaded);
    lemma_weights_from_checkpoint::<F, C>(k.model, k.files, at);
}

/// **Each weight has the length that the graph gives its leaf**, in the optimized graph too, since
/// its leaves are those of the reference graph.
pub proof fn lemma_weight_length<F: CheckpointFormat, C: CodecList>(
    d: Deployment,
    r: Run,
    k: Checkpoint<F>,
    id: ValueId,
)
    requires
        weights_loaded::<F, C>(d, r, k),
        weight_leaf(d.reference_graph, id.node),
    ensures
        r.weights[id.node].len() == (optimized_graph(d).lens)(id),
{
    lemma_serves_checkpoint::<F, C>(d, r, k);
    reveal(weights_loaded);
    reveal(serves_checkpoint);
    reveal(operator_graph_matches);
    reveal(GraphData::den);
    reveal(weights_ok);
    reveal(source_holds);
    lemma_derive_fields(d.reference_graph, d.cert);
    let sources = k.model.weights@;
    let i = choose|i: int|
        0 <= i < sources.len() && source_leaf(sources[i]) == id.node && #[trigger] source_holds::<
            F,
            C,
        >(k.files, sources[i], r.weights[id.node]);
    assert(weight_source_ok(k.model.graph, sources[i]));
}

/// At every weight leaf, the loaded weights are those of the checkpoint.
pub(super) proof fn lemma_serves_checkpoint<F: CheckpointFormat, C: CodecList>(
    d: Deployment,
    r: Run,
    k: Checkpoint<F>,
)
    requires
        weights_loaded::<F, C>(d, r, k),
    ensures
        serves_checkpoint::<F, C>(d, r.weights, k),
{
    reveal(weights_loaded);
    reveal(serves_checkpoint);
    reveal(operator_graph_matches);
    reveal(weights_ok);
    reveal(weights_from_checkpoint);
    let (m, g) = (k.model, k.model.graph.den());
    reveal(GraphData::den);
    assert forall|n: GraphNodeId| #[trigger]
        weight_leaf(d.reference_graph, n) implies r.weights.contains_key(n) && exists|i: int|
        0 <= i < m.weights@.len() && source_leaf(m.weights@[i]) == n && #[trigger] source_holds::<
            F,
            C,
        >(k.files, m.weights@[i], r.weights[n]) by {
        assert(g.nodes.contains_key(n));
        assert(g.kinds.contains_key(g.nodes[n].op));
        assert(n.sub == 0 && n.base < m.graph.nodes@.len());
        assert(g.nodes[n].op == OpId(m.graph.nodes@[n.base as int].op as nat));
        assert(is_weight(m.graph, n.base as int));
        let i = choose|i: int|
            0 <= i < m.weights@.len() && (#[trigger] m.weights@[i]).node.0 == n.base;
        assert(source_leaf(m.weights@[i]) == n);
        assert(source_holds::<F, C>(k.files, m.weights@[i], r.weights[n]));
    }
}

/// **The checkpoint leaves no choice**: two runs over one checkpoint have the same value at every
/// weight leaf. So a run whose leaf holds anything else, for example elements of another tensor,
/// does not meet `weights_loaded`.
pub proof fn lemma_one_checkpoint_one_value<F: CheckpointFormat, C: CodecList>(
    d: Deployment,
    r: Run,
    r2: Run,
    k: Checkpoint<F>,
    n: GraphNodeId,
)
    requires
        weights_loaded::<F, C>(d, r, k),
        weights_loaded::<F, C>(d, r2, k),
        weight_leaf(d.reference_graph, n),
    ensures
        r.weights[n] == r2.weights[n],
{
    reveal(weights_loaded);
    reveal(serves_checkpoint);
    reveal(weights_ok);
    lemma_serves_checkpoint::<F, C>(d, r, k);
    lemma_serves_checkpoint::<F, C>(d, r2, k);
    let sources = k.model.weights@;
    let i = choose|i: int|
        0 <= i < sources.len() && source_leaf(sources[i]) == n && #[trigger] source_holds::<F, C>(
            k.files,
            sources[i],
            r.weights[n],
        );
    let i2 = choose|i: int|
        0 <= i < sources.len() && source_leaf(sources[i]) == n && #[trigger] source_holds::<F, C>(
            k.files,
            sources[i],
            r2.weights[n],
        );
    assert(sources[i].node == sources[i2].node);
    assert(i == i2);
    lemma_row_value::<F, C>(k.files, sources[i], r.weights[n], r2.weights[n]);
}

/// The files determine the value of a row: two values that both satisfy `source_holds` are equal.
proof fn lemma_row_value<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    v: Tensor,
    v2: Tensor,
)
    requires
        source_holds::<F, C>(files, source, v),
        source_holds::<F, C>(files, source, v2),
    ensures
        v == v2,
{
    reveal(source_holds);
    assert forall|e: int| 0 <= e < v.len() implies v[e] == v2[e] by {
        assert(source_element::<F, C>(files, source, e) == Scalar::Finite(v[e]));
        assert(source_element::<F, C>(files, source, e) == Scalar::Finite(v2[e]));
    }
    assert(v =~= v2);
}

} // verus!
