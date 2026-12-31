//! **The run's weights are a given checkpoint's**: model data that says the graph and names four
//! tensors, and one file that has them, pinned to its own digest. The gain is two ones, and each
//! matrix is the identity. That there are such data and such a file is not shown: they hold
//! vectors, which no proof can build.
use crate::deployment::*;
use crate::model::*;
use crate::run_with::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::checkpoint::weights_loaded;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::loader::{
    lemma_elements, lemma_one_tensor, lemma_source_of_one, weights_from_checkpoint,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::{
    files_pinned, names_tensor, listed_as_source_says, source_holds, source_leaf, stored_element,
};
#[cfg(verus_keep_ghost)]
use coral_format_tensor::numeric::{bf16_layout, example_one, lemma_two_bytes};
use coral_format_tensor::numeric::Bf16;
#[cfg(verus_keep_ghost)]
use coral_math::field::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::GraphData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::{elements, operator_graph_matches, is_weight, weight_source_ok, weights_ok};
use coral_plan_ir::model::{ModelData, WeightSourceData};
use coral_plan_ir::plugin::codec::*;
use coral_graph_ir::plugin::list::*;
use coral_graph_ir::plugin::op::*;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::{nats, GhostTensorEntry};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

verus! {

/// The number formats a weight row may name: the served BF16.
pub type MiniNumbers = Cons<Bf16, ()>;

// ---------------------------------------------------------------- What is given
/// The node of weight `t`: the gain, then the three matrices.
pub open spec fn weight_base(t: int) -> nat {
    if t == 0 {
        1
    } else if t == 1 {
        3
    } else if t == 2 {
        10
    } else {
        12
    }
}

/// How many numbers weight `t` has.
pub open spec fn weight_len(t: int) -> nat {
    if t == 0 {
        2
    } else {
        4
    }
}

/// Whether number `e` of weight `t` is a one; else it is a zero.
pub open spec fn weight_one(t: int, e: int) -> bool {
    t == 0 || e == 0 || e == 3
}

/// The two bytes of number `e` of weight `t`.
// verus-lint: allow(bytes): a checkpoint file's tensor bytes, as `CheckpointFile::tensor_bytes` gives them
pub open spec fn weight_cell(t: int, e: int) -> Seq<u8> {
    if weight_one(t, e) {
        seq![0x80u8, 0x3F]
    } else {
        seq![0u8, 0]
    }
}

/// Row `source` names weight `t`: its node, one tensor, its shape and BF16.
pub open spec fn weight_source(source: WeightSourceData, t: int) -> bool {
    &&& source.node.0 == weight_base(t) && source.tensors@.len() == 1 && source.tensors@[0].shape@
        == (if t == 0 {
        seq![2u64]
    } else {
        seq![2u64, 2]
    })
    &&& source.codec.id@ == Bf16::id() && attr_words(source.codec.attributes@) == Seq::<
        nat,
    >::empty()
    &&& source.scales is None
}

/// `m` is the model: its graph, but for the laws, which are the plan's, and a row for each of its
/// four weights.
pub open spec fn says_model(m: ModelData) -> bool {
    &&& m.graph.den() == (OperatorGraph { laws: m.graph.den().laws, ..b1_reference_graph() })
    &&& m.weights@.len() == 4 && forall|t: int|
        0 <= t < 4 ==> weight_source(#[trigger] m.weights@[t], t)
}

/// A listed tensor has the row's name, number format and shape.
pub open spec fn lists_row(e: GhostTensorEntry, source: WeightSourceData) -> bool {
    e.name == encode_utf8(source.tensors@[0].name@) && e.dtype == encode_utf8(source.dtype@)
        && e.shape == nats(source.tensors@[0].shape@)
}

/// `f` lists the rows' tensors, each under a name of its own, with the weight's numbers.
pub open spec fn says_file<F: CheckpointFormat>(f: CheckpointFile<F>, m: ModelData) -> bool {
    &&& f.listing().len() == 4
    &&& forall|t: int, u: int|
        0 <= t < u < 4 ==> (#[trigger] f.listing()[t]).name != (#[trigger] f.listing()[u]).name
    &&& forall|t: int|
        0 <= t < 4 ==> lists_row(#[trigger] f.listing()[t], m.weights@[t])
            && f.listing()[t].elem_bytes == 2
    &&& forall|t: int, e: int|
        0 <= t < 4 && 0 <= e < weight_len(t) ==> #[trigger] cell_at(f.tensor_bytes(t), 2, e)
            == weight_cell(t, e)
}

/// The model and its one file, pinned.
pub open spec fn says_checkpoint<F: CheckpointFormat>(ck: Checkpoint<F>) -> bool {
    &&& says_model(ck.model)
    &&& ck.files.len() == 1 && says_file(ck.files[0], ck.model) && files_pinned(ck.files, ck.pins)
}

// ---------------------------------------------------------------- The numbers
/// Two zero bytes are the number 0.
proof fn lemma_zero_bytes()
    ensures
        Bf16::decode(Seq::empty(), 0, seq![seq![0u8, 0]]) == Scalar::Finite(0real),
{
    let b = seq![0u8, 0];
    assert(b.len() == 2);
    lemma_two_bytes(b);
    lemma2_to64();
    lemma_field_digits(bf16_layout(), 0, 0, 0, 0);
    let y = pow2_real(1 - 127 - 7);
    assert(0real * y == 0real);
    assert(magnitude(bf16_layout(), 0) == 0real);
    assert(seq![b][0] == b);
}

/// Number `e` of weight `t` is what the run holds.
proof fn lemma_weight_number(t: int, e: int)
    requires
        0 <= t < 4,
        0 <= e < weight_len(t),
    ensures
        Bf16::decode(Seq::empty(), 0, seq![weight_cell(t, e)]) == Scalar::Finite(
            b1_weights()[b1_nid(weight_base(t))][e],
        ),
{
    example_one();
    lemma_zero_bytes();
}

/// Weight `t`'s row has its number of numbers.
proof fn lemma_weight_count(t: int)
    requires
        0 <= t < 4,
    ensures
        ({
            let shape = if t == 0 {
                seq![2u64]
            } else {
                seq![2u64, 2]
            };
            numel(nats(shape)) == weight_len(t) && elements(shape) == weight_len(t)
        }),
{
    let shape = if t == 0 {
        seq![2u64]
    } else {
        seq![2u64, 2]
    };
    lemma_two(seq![2u64]);
    if t != 0 {
        assert(shape.drop_last() =~= seq![2u64] && shape.last() == 2);
        assert(nats(shape).drop_last() =~= nats(seq![2u64]) && nats(shape).last() == 2);
        assert(numel(nats(shape)) == numel(nats(shape).drop_last()) * nats(shape).last());
        assert(elements(shape) == elements(shape.drop_last()) * shape.last());
    }
}

/// One axis of two.
proof fn lemma_two(shape: Seq<u64>)
    requires
        shape == seq![2u64],
    ensures
        numel(nats(shape)) == 2 && elements(shape) == 2,
{
    let (before, last) = (elements(shape.drop_last()), shape.last() as int);
    assert(shape.drop_last() =~= Seq::<u64>::empty());
    assert(before == 1 && last == 2 && elements(shape) == before * last);
    vstd::arithmetic::mul::lemma_mul_basics(last);
    lemma_elements(shape);
}

// ---------------------------------------------------------------- The rows
/// Row `t`'s tensor is the only one of its name, in the one format.
proof fn lemma_row_tensor<F: CheckpointFormat>(ck: Checkpoint<F>, t: int)
    requires
        says_checkpoint(ck),
        0 <= t < 4,
    ensures
        names_tensor(ck.files, ck.model.weights@[t].tensors@[0].name@, (0, t)),
        listed_as_source_says(ck.model.weights@[t], 0, ck.files[0].listing()[t]),
        MiniNumbers::index_of(ck.model.weights@[t].codec.id@) == 0 && MiniNumbers::len() == 1,
        MiniNumbers::cells_at(0, attr_words(ck.model.weights@[t].codec.attributes@)) == seq![
            ck.files[0].listing()[t].elem_bytes,
        ],
{
    let (f, sources) = (ck.files[0], ck.model.weights@);
    assert(lists_row(f.listing()[t], sources[t]) && weight_source(sources[t], t));
    assert(MiniNumbers::index_of(sources[t].codec.id@) == 0 && MiniNumbers::len() == 1);
    assert(MiniNumbers::cells_at(0, attr_words(sources[t].codec.attributes@)) == seq![2nat]);
    reveal(names_tensor);
}

/// Row `t`'s tensor has the run's weight.
proof fn lemma_row_holds<F: CheckpointFormat>(ck: Checkpoint<F>, t: int)
    requires
        says_checkpoint(ck),
        0 <= t < 4,
    ensures
        source_holds::<F, MiniNumbers>(
            ck.files,
            ck.model.weights@[t],
            b1_weights()[b1_nid(weight_base(t))],
        ),
{
    let (f, source, v) = (ck.files[0], ck.model.weights@[t], b1_weights()[b1_nid(weight_base(t))]);
    lemma_row_tensor(ck, t);
    lemma_weight_count(t);
    assert(weight_source(source, t) && lists_row(f.listing()[t], source));
    assert(MiniNumbers::index_of(source.codec.id@) == 0);
    assert(v.len() == weight_len(t));
    assert forall|e: int| 0 <= e < v.len() implies stored_element::<F, MiniNumbers>(f, source, t, e)
        == Scalar::Finite(#[trigger] v[e]) by {
        lemma_weight_number(t, e);
        assert(cell_at(f.tensor_bytes(t), 2, e) == weight_cell(t, e));
    }
    lemma_source_of_one::<F, MiniNumbers>(ck.files, source, (0, t), v);
}

/// Node `b` of the model data is a weight exactly when the graph says so, of the graph's length.
proof fn lemma_model_weight(m: ModelData, b: int)
    requires
        says_model(m),
    ensures
        is_weight(m.graph, b) <==> 0 <= b && b1_is_weight(b as nat),
        0 <= b && b1_is_weight(b as nat) ==> b < m.graph.lens@.len() && m.graph.lens@[b]
            == b1_width_of(b as nat),
{
    reveal(GraphData::den);
    reveal(b1_node_of);
    reveal(b1_kind_of_op);
    reveal(b1_width_of);
    lemma_b1_reference_graph_lens();
    let (g, d) = (m.graph, m.graph.den());
    let n = b1_nid(b as nat);
    lemma_b1_reference_graph_node(n);
    if 0 <= b {
        assert(d.nodes.contains_key(n) == (b < b1_n_nodes()));
        assert((d.lens)(ValueId { step: StepId(0), node: n }) == b1_width_of(b as nat));
    }
    if 0 <= b < g.nodes@.len() {
        let op = g.nodes@[b].op;
        assert(d.nodes[n] == g.nodes@[b].den() && d.nodes[n] == b1_node_of(b as nat));
        assert(b1_node_of(b as nat).op == OpId(op as nat));
        lemma_b1_reference_graph_kind(OpId(op as nat));
        assert(d.kinds.contains_key(OpId(op as nat)) && d.kinds[OpId(op as nat)]
            == g.kinds@[op as int].den());
    }
}

/// The four rows are the model's four weights.
proof fn lemma_model_rows(m: ModelData)
    requires
        says_model(m),
    ensures
        weights_ok(m),
{
    reveal(weights_ok);
    reveal(b1_width_of);
    assert forall|i: int| 0 <= i < 4 implies weight_source_ok(
        m.graph,
        #[trigger] m.weights@[i],
    ) by {
        assert(weight_source(m.weights@[i], i));
        lemma_model_weight(m, weight_base(i) as int);
        lemma_weight_count(i);
        lemma_one_tensor(m.weights@[i].tensors@);
    }
    assert forall|i: int, j: int| 0 <= i < j < 4 implies (#[trigger] m.weights@[i]).node != (
    #[trigger] m.weights@[j]).node by {
        assert(weight_source(m.weights@[i], i) && weight_source(m.weights@[j], j));
    }
    assert forall|b: int| #[trigger] is_weight(m.graph, b) implies exists|i: int|
        0 <= i < m.weights@.len() && (#[trigger] m.weights@[i]).node.0 == b by {
        lemma_model_weight(m, b);
        let i: int = if b == 1 {
            0
        } else if b == 3 {
            1
        } else if b == 10 {
            2
        } else {
            3
        };
        assert(weight_source(m.weights@[i], i) && weight_base(i) == b);
    }
}

/// **The run's weights are the given file's**, on either run.
pub proof fn lemma_mini_weights_loaded<F: CheckpointFormat>(ck: Checkpoint<F>, clean: bool)
    requires
        says_checkpoint(ck),
    ensures
        weights_loaded::<F, MiniNumbers>(b1_deployment(), b1_run_with(clean), ck),
{
    let m = ck.model;
    lemma_model_rows(m);
    lemma_b1_deployment();
    lemma_b1_rw_fields(clean);
    let k = m.graph.den();
    assert(operator_graph_matches(b1_reference_graph(), k)) by {
        reveal(operator_graph_matches);
        reveal(b1_node_of);
        assert forall|n: GraphNodeId| #[trigger]
            k.nodes.contains_key(n) implies k.kinds.contains_key(k.nodes[n].op) by {
            lemma_b1_reference_graph_node(n);
            lemma_b1_reference_graph_kind(k.nodes[n].op);
        }
    }
    assert(weights_from_checkpoint::<F, MiniNumbers>(m, ck.files, b1_weights())) by {
        reveal(weights_from_checkpoint);
        assert forall|i: int| 0 <= i < m.weights@.len() implies {
            &&& b1_weights().contains_key(source_leaf(#[trigger] m.weights@[i]))
            &&& source_holds::<F, MiniNumbers>(
                ck.files,
                m.weights@[i],
                b1_weights()[source_leaf(m.weights@[i])],
            )
        } by {
            assert(weight_source(m.weights@[i], i));
            assert(source_leaf(m.weights@[i]) == b1_nid(weight_base(i)));
            lemma_row_holds(ck, i);
        }
    }
    reveal(weights_loaded);
}

} // verus!
