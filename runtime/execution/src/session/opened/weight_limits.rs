//! **No op reads a weight that is larger than the op takes** (`weights_within`).
//!
//! For each input an op states what it requires there (`OpSpec::ports`). It may require a weight
//! with no element above `2^exp` in magnitude: with a larger one a kernel may violate the rule by
//! which it is tested, and nothing would notice. Verified startup checks this once, for the weights
//! that are read at such inputs. An input about which the op states nothing refuses the plan
//! (`LimitCause::Unsaid`).
//!
//! The nodes are those of the graph that runs, the optimized one (`derive_expansions`), not the
//! model's, since a rewrite may add a node or give it another input. A kernel that computes several
//! nodes at once hides none of them: its contract lists each, and the plan verifier matches each
//! with a node of this graph, by op and inputs (`bindings_static_ok`).
//!
//! At a limited input the check accepts only a weight leaf. A slice, a copy or a computed value is
//! refused (`LimitCause::NotAWeight`), whatever its elements are, since this check does not follow
//! it.
use super::CheckedLoadPlan;
use coral_runtime_runner::loader::places::SourceTensorPlaces;
use coral_graph_ir::data::{NodeData, NodeIdData, RegisteredSpec};
use coral_plan_ir::data::DeploymentData;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::codec::{CodecList, Within};
use coral_graph_ir::plugin::op::{bound_at_exec, OpList, PortBound};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::{OperatorGraph, GraphNodeId};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_plugin::plugin::checkpoint::served::weight_leaf,
    coral_runtime_runner::loader::{
        checkpoint_weights, lemma_element_found, lemma_places_of, lemma_source_checked,
        lemma_tensor_found, all_sources_checked,
    },
    coral_runtime_plugin::plugin::checkpoint::served::{
        source_element, source_holds, source_leaf, stored_element, tensor_of,
    },
    coral_graph_ir::data::GraphData,
    coral_graph_rewrites::derived::derive_ok,
    coral_plan_ir::model::{
        codecs_match, elements, operator_graph_matches, is_weight, model_matches, weight_source_ok,
        weights_ok, WeightSourceData,
    },
    coral_plan_ir::plugin::codec::{cell_at, cells_within, within},
    coral_graph_ir::plugin::op::{attr_words, bound_at},
    coral_spec::execution::plan_verifier::optimized_graph,
    coral_spec::optimization::preservation::admissible_data,
    coral_spec::model::eval::Scalar,
    coral_spec::model::graph::GraphNode,
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish,
    vstd::arithmetic::mul::lemma_mul_is_commutative,
    vstd::arithmetic::power2::pow2,
};

pub use fault::{LimitCause, LimitedInput};

/// Why a weight limit is not met. It is a module of its own because Verus generates undocumented
/// accessors for variants with data, and only this module allows them.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why a weight limit is not met.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LimitCause {
    /// Element `element` of tensor `tensor` of the model's weight `weight_index` is above `2^exp`
    /// in magnitude, and `at` accepts no such weight.
    Above {
        weight_index: usize,
        tensor: usize,
        element: usize,
        exp: u32,
        limited_input: LimitedInput,
    },
    /// `at` must read a weight, but it reads the value of node `(base, sub)`, which is not one.
    /// A slice or a copy of a weight does not count as one.
    NotAWeight { limited_input: LimitedInput, base: u64, sub: u64 },
    /// The node has no such input.
    NoInput { limited_input: LimitedInput },
    /// The node has an input about which its op states nothing.
    Unsaid { limited_input: LimitedInput },
    /// The number format of weight `weight_index` cannot tell whether an element is above `2^exp`.
    Unsupported { weight_index: usize, exp: u32 },
    /// Weight `weight_index` is stored as codes and scales, and this check only reads weights
    /// without scales.
    Scaled { weight_index: usize },
    /// The optimized graph has no list of its nodes, a row of the op table names no linked op,
    /// or more ops are linked than fit in a machine word. The plan verifier refuses such a
    /// deployment first.
    Tables,
}

/// Input `input` of node `(base, sub)` of the graph that runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LimitedInput {
    /// The node of the model's graph that this node belongs to.
    pub base: usize,
    /// 0 for that node itself, otherwise the number of a node that a rewrite added there.
    pub sub: usize,
    /// The index of the input.
    pub input: u64,
}

} // verus!
}

verus! {

/// What the op in row `op` of the table states about its inputs, from the linked list `O`.
// verus-lint: allow(no-new-open-spec): one lookup in the op table, part of the meaning of `weights_within`
pub open spec fn ports_of<O: OpList>(ops: Seq<RegisteredSpec>, op: nat) -> Option<
    (Seq<PortBound>, Option<PortBound>),
> {
    if op < ops.len() {
        O::ports_at(O::index_of(ops[op as int].id@) as int)
    } else {
        None
    }
}

/// Node `n` of the reference graph `g` is a weight leaf, and no element of its value in `weights`
/// is above `2^exp` in magnitude.
#[verifier::opaque]
pub open spec fn leaf_within(
    g: OperatorGraph,
    weights: IMap<GraphNodeId, Tensor>,
    n: GraphNodeId,
    exp: nat,
) -> bool {
    &&& weight_leaf(g, n)
    &&& weights.contains_key(n)
    &&& forall|e: int|
        0 <= e < weights[n].len() ==> -(pow2(exp) as real) <= #[trigger] weights[n][e] <= pow2(
            exp,
        ) as real
}

/// `x` has every input that its op names, the op states something about each input, and each input
/// that the op limits reads a weight leaf within the limit. The definition is opaque, and only the
/// proof that a session satisfies it needs the body.
///
/// It says nothing about an op without a row, or a row that names no linked op. A session has
/// neither: each node's op has a kind (`operator_graph_nodes_ok`, which `admissible_data` requires
/// of this graph), and each kind has a row that names a linked op (`ops_ok`, by `check_ops`).
// verus-lint: allow(no-new-open-spec): what `weights_within` says of one node, which its readers read as stated
#[verifier::opaque]
pub open spec fn node_within<O: OpList>(
    ops: Seq<RegisteredSpec>,
    g: OperatorGraph,
    weights: IMap<GraphNodeId, Tensor>,
    x: GraphNode,
) -> bool {
    ports_of::<O>(ops, x.op.0) matches Some(p) ==> {
        &&& p.0.len() <= x.inputs.len()
        &&& forall|i: int|
            0 <= i < x.inputs.len() ==> input_within(
                g,
                weights,
                bound_at(p, i as nat),
                (#[trigger] x.inputs[i]).source,
            )
    }
}

/// `bound`, the op's statement about an input that reads `source`, exists and holds.
// verus-lint: allow(no-new-open-spec): what `weights_within` says of one input, which its readers read as stated
pub open spec fn input_within(
    g: OperatorGraph,
    weights: IMap<GraphNodeId, Tensor>,
    bound: Option<PortBound>,
    source: GraphNodeId,
) -> bool {
    match bound {
        Some(PortBound::Unlimited) => true,
        Some(PortBound::AtMost { exp, .. }) => leaf_within(g, weights, source, exp as nat),
        None => false,
    }
}

/// **At each input that its op limits, every node of the graph that runs reads a weight leaf of the
/// model with no element above the limit, and its op states something about every input that it
/// has.** `weights` are the run's weights (`Run::weights`).
#[verifier::opaque]
pub open spec fn weights_within<O: OpList>(
    d: DeploymentData,
    weights: IMap<GraphNodeId, Tensor>,
) -> bool {
    forall|n: GraphNodeId| #[trigger]
        optimized_graph(d.den()).nodes.contains_key(n) ==> node_within::<O>(
            d.policy.ops@,
            d.den().reference_graph,
            weights,
            optimized_graph(d.den()).nodes[n],
        )
}

/// Entry `i` of the list `O` is the op that row `j` names.
spec fn row_entry<O: OpList>(ops: Seq<RegisteredSpec>, j: nat, i: usize) -> bool {
    i < O::len() && ports_of::<O>(ops, j) == O::ports_at(i as int)
}

/// For each row of the table, the entry of the list `O` that it names. `None`: a row names no
/// linked op, or more ops are linked than fit in a machine word.
fn entries_of_rows<O: OpList>(ops: &[RegisteredSpec]) -> (r: Option<Vec<usize>>)
    ensures
        r matches Some(v) ==> v@.len() == ops@.len() && forall|j: int|
            0 <= j < v@.len() ==> row_entry::<O>(ops@, j as nat, #[trigger] v@[j]),
{
    O::len_exec()?;
    let mut r: Vec<usize> = Vec::with_capacity(ops.len());
    let mut j: usize = 0;
    while j < ops.len()
        invariant
            j <= ops@.len(),
            r@.len() == j,
            O::len() <= usize::MAX,
            forall|k: int| 0 <= k < j ==> row_entry::<O>(ops@, k as nat, #[trigger] r@[k]),
        decreases ops@.len() - j,
    {
        r.push(O::find(ops[j].id.as_str())?);
        j += 1;
    }
    Some(r)
}

/// The model's row of weight node `base`, if there is one.
fn row_at(m: &ModelData, base: u64) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < m.weights@.len() && m.weights@[i as int].node.0 == base,
{
    let mut i: usize = 0;
    while i < m.weights.len()
        invariant
            i <= m.weights@.len(),
        decreases m.weights@.len() - i,
    {
        if m.weights[i].node.0 == base {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// A weight that a node accepts only up to a limit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LimitedWeight {
    /// The row of the model that names it.
    pub weight_index: usize,
    /// No element may be above `2^exp` in magnitude.
    pub exp: u32,
    /// Where it is read.
    pub limited_input: LimitedInput,
}

/// What the check reads the weights from: the model's rows, the files, and the places of each row's
/// tensors.
struct Read<'c, F: CheckpointFormat> {
    model: &'c ModelData,
    files: &'c [CheckpointFile<F>],
    weight_places: &'c SourceTensorPlaces,
}

/// The files have the model's weights at the places found, for a deployment whose reference graph
/// `g` is the model's. `w`: the weights of a run.
spec fn read_ok<F: CheckpointFormat, C: CodecList>(
    r: Read<'_, F>,
    g: OperatorGraph,
    w: IMap<GraphNodeId, Tensor>,
) -> bool {
    &&& weights_ok(*r.model)
    &&& operator_graph_matches(g, r.model.graph.den())
    &&& all_sources_checked::<F, C>(*r.model, r.files@, *r.weight_places)
    &&& w == checkpoint_weights::<F, C>(*r.model, r.files@)
}

/// The elements of tensor `p` of row `i` are at most `2^exp` in magnitude.
#[verifier::opaque]
spec fn tensor_within<F: CheckpointFormat, C: CodecList>(
    r: Read<'_, F>,
    i: int,
    p: int,
    exp: nat,
) -> bool {
    let (source, at) = (r.model.weights@[i], r.weight_places.of(i)[p]);
    forall|k: int|
        0 <= k < elements(source.tensors@[p].shape@) ==> within(
            #[trigger] stored_element::<F, C>(r.files@[at.0 as int], source, at.1 as int, k),
            exp,
        )
}

/// If the cells of tensor `p` of row `i` are within `2^exp`, so are its elements.
proof fn lemma_tensor_within<F: CheckpointFormat, C: CodecList>(
    r: Read<'_, F>,
    i: int,
    p: int,
    exp: nat,
)
    requires
        weights_ok(*r.model),
        all_sources_checked::<F, C>(*r.model, r.files@, *r.weight_places),
        0 <= i < r.model.weights@.len(),
        r.model.weights@[i].scales is None,
        0 <= p < r.weight_places.of(i).len(),
        ({
            let (source, at) = (r.model.weights@[i], r.weight_places.of(i)[p]);
            let (file, t) = (r.files@[at.0 as int], at.1 as int);
            cells_within(
                file.tensor_bytes(t),
                file.listing()[t].elem_bytes,
                |c: Seq<u8>|
                    C::decode_at(
                        C::index_of(source.codec.id@) as int,
                        attr_words(source.codec.attributes@),
                        0,
                        seq![c],
                    ),
                exp,
            )
        }),
    ensures
        tensor_within::<F, C>(r, i, p, exp),
{
    let (source, at) = (r.model.weights@[i], r.weight_places.of(i)[p]);
    let (file, t) = (r.files@[at.0 as int], at.1 as int);
    lemma_places_of::<F, C>(*r.model, r.files@, *r.weight_places, i);
    lemma_tensor_found::<F, C>(r.files@, source, r.weight_places.of(i), p);
    reveal(cells_within);
    reveal(tensor_within);
    let (bytes, width, count) = (
        file.tensor_bytes(t),
        file.listing()[t].elem_bytes,
        elements(source.tensors@[p].shape@),
    );
    lemma_div_multiples_vanish(count, width as int);
    lemma_mul_is_commutative(count, width as int);
    let read = |c: Seq<u8>|
        C::decode_at(
            C::index_of(source.codec.id@) as int,
            attr_words(source.codec.attributes@),
            0,
            seq![c],
        );
    assert forall|k: int| 0 <= k < count implies within(
        #[trigger] stored_element::<F, C>(file, source, t, k),
        exp,
    ) by {
        assert(read(cell_at(bytes, width, k)) == stored_element::<F, C>(file, source, t, k));
    }
}

/// **If the stored elements of each tensor of row `i` are within `2^exp`, so is the leaf of that
/// row.**
proof fn lemma_leaf_within<F: CheckpointFormat, C: CodecList>(
    r: Read<'_, F>,
    g: OperatorGraph,
    w: IMap<GraphNodeId, Tensor>,
    i: int,
    exp: nat,
)
    requires
        read_ok::<F, C>(r, g, w),
        0 <= i < r.model.weights@.len(),
        r.model.weights@[i].scales is None,
        forall|p: int|
            0 <= p < r.weight_places.of(i).len() ==> #[trigger] tensor_within::<F, C>(r, i, p, exp),
    ensures
        leaf_within(g, w, source_leaf(r.model.weights@[i]), exp),
{
    let (m, source, n) = (*r.model, r.model.weights@[i], source_leaf(r.model.weights@[i]));
    lemma_source_checked::<F, C>(m, r.files@, *r.weight_places, i);
    lemma_places_of::<F, C>(m, r.files@, *r.weight_places, i);
    reveal(source_holds);
    reveal(leaf_within);
    assert(weight_leaf(g, n)) by {
        reveal(weights_ok);
        reveal(operator_graph_matches);
        reveal(GraphData::den);
        assert(weight_source_ok(m.graph, source));
        assert(is_weight(m.graph, n.base as int));
        let k = m.graph.den();
        assert(k.nodes.contains_key(n));
        assert(k.kinds.contains_key(k.nodes[n].op));
    }
    assert forall|e: int| 0 <= e < w[n].len() implies -(pow2(exp) as real) <= #[trigger] w[n][e]
        <= pow2(exp) as real by {
        assert(source_element::<F, C>(r.files@, source, e) == Scalar::Finite(w[n][e]));
        lemma_element_found::<F, C>(r.files@, source, r.weight_places.of(i), e);
        let (p, k) = tensor_of(source.tensors@, e);
        assert(tensor_within::<F, C>(r, i, p, exp));
        reveal(tensor_within);
        let at = r.weight_places.of(i)[p];
        assert(within(stored_element::<F, C>(r.files@[at.0 as int], source, at.1 as int, k), exp));
    }
}

/// Row `i` of the model names the leaf `source`, and `(i, exp)` is in the list `v`, for some `i`.
#[verifier::opaque]
spec fn leaf_listed(
    sources: Seq<WeightSourceData>,
    v: Seq<LimitedWeight>,
    source: GraphNodeId,
    exp: u32,
) -> bool {
    exists|k: int|
        0 <= k < v.len() && (#[trigger] v[k]).exp == exp && v[k].weight_index < sources.len()
            && source_leaf(sources[v[k].weight_index as int]) == source
}

/// `node_within`, but with a listed leaf at each input that the op of `x` limits.
spec fn node_listed<O: OpList>(
    ops: Seq<RegisteredSpec>,
    sources: Seq<WeightSourceData>,
    v: Seq<LimitedWeight>,
    x: GraphNode,
) -> bool {
    ports_of::<O>(ops, x.op.0) matches Some(p) ==> {
        &&& p.0.len() <= x.inputs.len()
        &&& forall|i: int|
            0 <= i < x.inputs.len() ==> input_listed(
                sources,
                v,
                bound_at(p, i as nat),
                (#[trigger] x.inputs[i]).source,
            )
    }
}

/// `input_within`, but with a listed leaf.
spec fn input_listed(
    sources: Seq<WeightSourceData>,
    v: Seq<LimitedWeight>,
    bound: Option<PortBound>,
    source: GraphNodeId,
) -> bool {
    match bound {
        Some(PortBound::Unlimited) => true,
        Some(PortBound::AtMost { exp, .. }) => leaf_listed(sources, v, source, exp),
        None => false,
    }
}

/// **Every input that an op limits, at any node of the graph that runs, is a weight leaf listed in
/// `v`**, by the row of the model that names it and with the limit. Each op states something about
/// every input.
pub closed spec fn limits_listed<O: OpList>(
    m: ModelData,
    d: DeploymentData,
    v: Seq<LimitedWeight>,
) -> bool {
    &&& forall|k: int| 0 <= k < v.len() ==> (#[trigger] v[k]).weight_index < m.weights@.len()
    &&& forall|n: GraphNodeId| #[trigger]
        optimized_graph(d.den()).nodes.contains_key(n) ==> node_listed::<O>(
            d.policy.ops@,
            m.weights@,
            v,
            optimized_graph(d.den()).nodes[n],
        )
}

/// A leaf that is listed is also in a longer list.
proof fn lemma_input_still_listed(
    sources: Seq<WeightSourceData>,
    v: Seq<LimitedWeight>,
    longer: Seq<LimitedWeight>,
    bound: Option<PortBound>,
    source: GraphNodeId,
)
    requires
        v.is_prefix_of(longer),
        input_listed(sources, v, bound, source),
    ensures
        input_listed(sources, longer, bound, source),
{
    reveal(leaf_listed);
    if let Some(PortBound::AtMost { exp, .. }) = bound {
        let k = choose|k: int|
            0 <= k < v.len() && (#[trigger] v[k]).exp == exp && v[k].weight_index < sources.len()
                && source_leaf(sources[v[k].weight_index as int]) == source;
        assert(longer[k] == v[k]);
    }
}

/// The same for all limited inputs of a node.
proof fn lemma_still_listed<O: OpList>(
    ops: Seq<RegisteredSpec>,
    sources: Seq<WeightSourceData>,
    v: Seq<LimitedWeight>,
    longer: Seq<LimitedWeight>,
    x: GraphNode,
)
    requires
        v.is_prefix_of(longer),
        node_listed::<O>(ops, sources, v, x),
    ensures
        node_listed::<O>(ops, sources, longer, x),
{
    if let Some(p) = ports_of::<O>(ops, x.op.0) {
        assert forall|i: int| 0 <= i < x.inputs.len() implies input_listed(
            sources,
            longer,
            bound_at(p, i as nat),
            (#[trigger] x.inputs[i]).source,
        ) by {
            lemma_input_still_listed(sources, v, longer, bound_at(p, i as nat), x.inputs[i].source);
        }
    }
}

/// Adds to `v` the weight that the input at `place` reads from `source`, if the op limits that
/// input. `bound`: what the op states about it.
fn list_input(
    m: &ModelData,
    bound: Option<PortBound>,
    source: &NodeIdData,
    place: LimitedInput,
    v: &mut Vec<LimitedWeight>,
) -> (r: Result<(), LimitCause>)
    requires
        forall|k: int|
            0 <= k < old(v)@.len() ==> (#[trigger] old(v)@[k]).weight_index < m.weights@.len(),
    ensures
        r is Ok ==> input_listed(m.weights@, final(v)@, bound, source.den()),
        old(v)@.is_prefix_of(final(v)@),
        forall|k: int|
            0 <= k < final(v)@.len() ==> (#[trigger] final(v)@[k]).weight_index < m.weights@.len(),
{
    let exp = match bound {
        Some(PortBound::Unlimited) => return Ok(()),
        Some(PortBound::AtMost { exp, .. }) => exp,
        None => return Err(LimitCause::Unsaid { limited_input: place }),
    };
    let row = if source.sub == 0 {
        row_at(m, source.base.0)
    } else {
        None
    };
    match row {
        Some(i) => {
            v.push(LimitedWeight { weight_index: i, exp, limited_input: place });
            proof {
                reveal(leaf_listed);
                let last = v@[v@.len() - 1];
                assert(source_leaf(m.weights@[last.weight_index as int]) == source.den());
            }
            Ok(())
        },
        None => Err(
            LimitCause::NotAWeight { limited_input: place, base: source.base.0, sub: source.sub },
        ),
    }
}

/// Adds to `v` the weights that node `x` reads at the inputs that its op limits. `at`: where the
/// node is in the graph that runs.
#[allow(clippy::extra_unused_type_parameters, reason = "the contract speaks of the linked ops `O`; plain cargo erases it")]
fn list_node<O: OpList>(
    m: &ModelData,
    entries: &[usize],
    x: &NodeData,
    at: (usize, usize),
    v: &mut Vec<LimitedWeight>,
    ops: Ghost<Seq<RegisteredSpec>>,
) -> (r: Result<(), LimitCause>)
    requires
        entries@.len() == ops@.len(),
        forall|j: int|
            0 <= j < entries@.len() ==> row_entry::<O>(ops@, j as nat, #[trigger] entries@[j]),
        forall|k: int|
            0 <= k < old(v)@.len() ==> (#[trigger] old(v)@[k]).weight_index < m.weights@.len(),
    ensures
        r is Ok ==> node_listed::<O>(ops@, m.weights@, final(v)@, x.den()),
        old(v)@.is_prefix_of(final(v)@),
        forall|k: int|
            0 <= k < final(v)@.len() ==> (#[trigger] final(v)@[k]).weight_index < m.weights@.len(),
{
    if x.op >= entries.len() as u64 {
        return Ok(());
    }
    let entry = entries[x.op as usize];
    assert(row_entry::<O>(ops@, x.op as nat, entry));
    let own = O::ports_at_exec(entry);
    if x.inputs.len() < own.0.len() {
        return Err(
            LimitCause::NoInput {
                limited_input: LimitedInput { base: at.0, sub: at.1, input: x.inputs.len() as u64 },
            },
        );
    }
    let ghost p = (own.0@, own.1);
    let mut i: usize = 0;
    while i < x.inputs.len()
        invariant
            i <= x.inputs@.len(),
            p == (own.0@, own.1),
            old(v)@.is_prefix_of(v@),
            forall|k: int| 0 <= k < v@.len() ==> (#[trigger] v@[k]).weight_index < m.weights@.len(),
            forall|j: int|
                0 <= j < i ==> input_listed(
                    m.weights@,
                    v@,
                    bound_at(p, j as nat),
                    (#[trigger] x.inputs@[j]).source.den(),
                ),
        decreases x.inputs@.len() - i,
    {
        let ghost before = v@;
        let place = LimitedInput { base: at.0, sub: at.1, input: i as u64 };
        list_input(m, bound_at_exec(&own, i), &x.inputs[i].source, place, v)?;
        proof {
            assert forall|j: int| 0 <= j < i + 1 implies input_listed(
                m.weights@,
                v@,
                bound_at(p, j as nat),
                (#[trigger] x.inputs@[j]).source.den(),
            ) by {
                if j < i {
                    lemma_input_still_listed(
                        m.weights@,
                        before,
                        v@,
                        bound_at(p, j as nat),
                        x.inputs@[j].source.den(),
                    );
                }
            }
        }
        i += 1;
    }
    Ok(())
}

/// **The weights that some op of the graph that runs limits**, one entry for each input, so two
/// nodes that read one weight each have their own limit. This reads the plan and no file. `Err`
/// names a node whose limited input is no weight leaf, or an input about which its op states
/// nothing.
pub fn limited_weights<O: OpList>(m: &ModelData, d: &DeploymentData) -> (r: Result<
    Vec<LimitedWeight>,
    LimitCause,
>)
    requires
        admissible_data(d.den().reference_graph, d.den().cert),
    ensures
        r matches Ok(v) ==> limits_listed::<O>(*m, *d, v@),
{
    let ghost (ops, sources) = (d.policy.ops@, m.weights@);
    let entries = match entries_of_rows::<O>(d.policy.ops.as_slice()) {
        Some(v) => v,
        None => return Err(LimitCause::Tables),
    };
    proof {
        reveal(DeploymentData::den);
    }
    let mut steps: u64 = 0;
    let (ns, _lens) = match derive_expansions(&d.reference_graph, &d.cert, &mut steps) {
        Ok(x) => x,
        Err(_) => return Err(LimitCause::Tables),
    };
    let mut v: Vec<LimitedWeight> = Vec::new();
    let mut b: usize = 0;
    while b < ns.expansions.len()
        invariant
            b <= ns.expansions@.len(),
            ops == d.policy.ops@ && sources == m.weights@,
            entries@.len() == ops.len(),
            forall|j: int|
                0 <= j < entries@.len() ==> row_entry::<O>(ops, j as nat, #[trigger] entries@[j]),
            forall|k: int| 0 <= k < v@.len() ==> (#[trigger] v@[k]).weight_index < sources.len(),
            forall|n: GraphNodeId| #[trigger]
                ns.listed(n) && n.base < b ==> node_listed::<O>(ops, sources, v@, ns.den()[n]),
        decreases ns.expansions@.len() - b,
    {
        let subs = &ns.expansions[b].subs;
        let ghost first = v@;
        // What stands where nothing is kept: no node, and one would be listed too.
        if let Some(x) = subs.usual_one() {
            list_node::<O>(m, entries.as_slice(), x, (b, 0), &mut v, Ghost(ops))?;
        }
        let mut s: u64 = 0;
        while s < subs.kept_len()
            invariant
                b < ns.expansions@.len(),
                *subs == ns.expansions@[b as int].subs,
                s <= subs.kept().len(),
                ops == d.policy.ops@ && sources == m.weights@,
                entries@.len() == ops.len(),
                first.is_prefix_of(v@),
                forall|j: int|
                    0 <= j < entries@.len() ==> row_entry::<O>(
                        ops,
                        j as nat,
                        #[trigger] entries@[j],
                    ),
                forall|k: int|
                    0 <= k < v@.len() ==> (#[trigger] v@[k]).weight_index < sources.len(),
                subs.rest() matches Some(x) ==> node_listed::<O>(ops, sources, v@, x.den()),
                forall|k: int|
                    0 <= k < s ==> ((#[trigger] subs.kept()[k]).1 matches Some(x) ==> node_listed::<
                        O,
                    >(ops, sources, v@, x.den())),
            decreases subs.kept().len() - s,
        {
            let ghost before = v@;
            let (place, entry) = subs.kept_at(s);
            if let Some(x) = entry {
                list_node::<O>(m, entries.as_slice(), x, (b, place as usize), &mut v, Ghost(ops))?;
                proof {
                    if let Some(y) = subs.rest() {
                        lemma_still_listed::<O>(ops, sources, before, v@, y.den());
                    }
                    assert forall|k: int| 0 <= k < s implies ((
                    #[trigger] subs.kept()[k]).1 matches Some(y) ==> node_listed::<O>(
                        ops,
                        sources,
                        v@,
                        y.den(),
                    )) by {
                        if let Some(y) = subs.kept()[k].1 {
                            lemma_still_listed::<O>(ops, sources, before, v@, y.den());
                        }
                    }
                }
            }
            s += 1;
        }
        proof {
            assert forall|n: GraphNodeId| #[trigger]
                ns.listed(n) && n.base < b + 1 implies node_listed::<O>(
                ops,
                sources,
                v@,
                ns.den()[n],
            ) by {
                if n.base < b {
                    lemma_still_listed::<O>(ops, sources, first, v@, ns.den()[n]);
                } else {
                    if subs@[n.sub as int] != subs.rest() {
                        let k = subs.lemma_kept(n.sub as int);
                        assert(subs.kept()[k].1 == subs@[n.sub as int]);
                    }
                }
            }
        }
        b += 1;
    }
    proof {
        reveal(derive_ok);
        assert forall|n: GraphNodeId| #[trigger]
            optimized_graph(d.den()).nodes.contains_key(n) implies node_listed::<O>(
            ops,
            sources,
            v@,
            optimized_graph(d.den()).nodes[n],
        ) by {
            assert(ns.den().contains_key(n));
            assert(ns.listed(n));
        }
    }
    Ok(v)
}

/// Checks that the weight `x` is within its limit. `Err` names the first element that is not, or
/// says why the check cannot decide.
fn check_row<F: CheckpointFormat, C: CodecList>(
    r: &Read<'_, F>,
    x: LimitedWeight,
    g: Ghost<OperatorGraph>,
    w: Ghost<IMap<GraphNodeId, Tensor>>,
) -> (ok: Result<(), LimitCause>)
    requires
        read_ok::<F, C>(*r, g@, w@),
        x.weight_index < r.model.weights@.len(),
    ensures
        ok is Ok ==> leaf_within(
            g@,
            w@,
            source_leaf(r.model.weights@[x.weight_index as int]),
            x.exp as nat,
        ),
{
    let (i, exp) = (x.weight_index, x.exp);
    proof {
        lemma_places_of::<F, C>(*r.model, r.files@, *r.weight_places, i as int);
    }
    if r.model.weights[i].scales.is_some() {
        return Err(LimitCause::Scaled { weight_index: i });
    }
    let at = r.weight_places.list(i);
    let codec = &r.model.weights[i].codec;
    let unsupported = LimitCause::Unsupported { weight_index: i, exp };
    if C::len_exec().is_none() {
        return Err(unsupported);
    }
    let c = match C::find(codec.id.as_str()) {
        Some(c) => c,
        None => return Err(unsupported),
    };
    let mut p: usize = 0;
    while p < at.len()
        invariant
            p <= at@.len(),
            read_ok::<F, C>(*r, g@, w@),
            i < r.model.weights@.len(),
            i == x.weight_index && exp == x.exp,
            at@ == r.weight_places.of(i as int),
            codec == r.model.weights@[i as int].codec,
            r.model.weights@[i as int].scales is None,
            c == C::index_of(codec.id@) && c < C::len(),
            unsupported == (LimitCause::Unsupported { weight_index: i, exp }),
            forall|q: int|
                0 <= q < p ==> #[trigger] tensor_within::<F, C>(*r, i as int, q, exp as nat),
        decreases at@.len() - p,
    {
        proof {
            lemma_places_of::<F, C>(*r.model, r.files@, *r.weight_places, i as int);
            lemma_tensor_found::<F, C>(r.files@, r.model.weights@[i as int], at@, p as int);
        }
        let (f, t) = at[p];
        match C::first_above_at(c, codec.attributes.as_slice(), r.files[f].tensor(t), exp) {
            Within::Yes => {},
            Within::Above(element) => return Err(
                LimitCause::Above {
                    weight_index: i,
                    tensor: p,
                    element,
                    exp,
                    limited_input: x.limited_input,
                },
            ),
            Within::Unsupported => return Err(unsupported),
        }
        proof {
            let source = r.model.weights@[i as int];
            let cells = C::cells_at(
                C::index_of(source.codec.id@) as int,
                attr_words(source.codec.attributes@),
            );
            assert(seq![r.files@[f as int].listing()[t as int].elem_bytes][0] == cells[0]);
            lemma_tensor_within::<F, C>(*r, i as int, p as int, exp as nat);
        }
        p += 1;
    }
    proof {
        lemma_leaf_within::<F, C>(*r, g@, w@, i as int, exp as nat);
    }
    Ok(())
}

/// **Checks `weights_within` for the weights that verified startup found**: each weight that
/// `limited_weights` lists is within its limit.
pub fn check_weight_limits<F: CheckpointFormat, O: OpList, C: CodecList>(
    m: &ModelData,
    d: &DeploymentData,
    files: &[CheckpointFile<F>],
    o: &CheckedLoadPlan,
    from: Ghost<(int, Seq<[u8; 32]>)>,
) -> (ok: Result<(), LimitCause>)
    requires
        admissible_data(d.den().reference_graph, d.den().cert),
        model_matches(*m, *d),
        o.checked::<F, C>(*m, *d, from@.0, files@, from@.1),
    ensures
        ok is Ok ==> weights_within::<O>(*d, o.weights()),
{
    let ghost (g, w) = (d.den().reference_graph, o.weights());
    let r = Read { model: m, files, weight_places: &o.weight_places };
    proof {
        reveal(CheckedLoadPlan::checked);
        reveal(codecs_match);
        reveal(DeploymentData::den);
    }
    let v = limited_weights::<O>(m, d)?;
    let mut k: usize = 0;
    while k < v.len()
        invariant
            k <= v@.len(),
            r.model == m,
            read_ok::<F, C>(r, g, w),
            forall|j: int| 0 <= j < v@.len() ==> (#[trigger] v@[j]).weight_index < m.weights@.len(),
            forall|j: int|
                0 <= j < k ==> leaf_within(
                    g,
                    w,
                    source_leaf(m.weights@[(#[trigger] v@[j]).weight_index as int]),
                    v@[j].exp as nat,
                ),
        decreases v@.len() - k,
    {
        check_row::<F, C>(&r, v[k], Ghost(g), Ghost(w))?;
        k += 1;
    }
    proof {
        reveal(weights_within);
        reveal(leaf_listed);
        assert forall|n: GraphNodeId| #[trigger]
            optimized_graph(d.den()).nodes.contains_key(n) implies node_within::<O>(
            d.policy.ops@,
            d.den().reference_graph,
            w,
            optimized_graph(d.den()).nodes[n],
        ) by {
            reveal(node_within);
            let x = optimized_graph(d.den()).nodes[n];
            assert(node_listed::<O>(d.policy.ops@, m.weights@, v@, x));
            if let Some(p) = ports_of::<O>(d.policy.ops@, x.op.0) {
                assert forall|i: int| 0 <= i < x.inputs.len() implies input_within(
                    d.den().reference_graph,
                    w,
                    bound_at(p, i as nat),
                    (#[trigger] x.inputs[i]).source,
                ) by {
                    assert(input_listed(m.weights@, v@, bound_at(p, i as nat), x.inputs[i].source));
                }
            }
        }
    }
    Ok(())
}

} // verus!
