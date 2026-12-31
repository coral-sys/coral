//! **Whose numbers a server's weights are**, as a statement only: what a source of the model reads
//! in files that hash to pinned digests (`source_holds`), and that every weight leaf has them
//! (`serves_checkpoint`). That it is true of a server's weights is checked where the files are
//! read, and proved in the engine. The statement is here because the one maker of a server's seal
//! asks for it (`serving::seal`).
use super::file::CheckpointFile;
use super::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use super::{nats, GhostTensorEntry};
use coral_plan_ir::model::ModelData;
#[cfg(verus_keep_ghost)]
use coral_math::index::blocks_of;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    model::{elements_of, WeightScalesData, CheckpointTensorData, WeightSourceData},
    plugin::codec::{cell_at, CodecList},
};
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_file_digest;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Scalar, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OperatorGraph, GraphNodeId};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

verus! {

/// Each file is the one pinned at its place.
#[verifier::opaque]
pub open spec fn files_pinned<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    pins: Seq<[u8; 32]>,
) -> bool {
    files.len() == pins.len() && forall|f: int|
        0 <= f < files.len() ==> spec_file_digest(#[trigger] files[f].bytes()) == pins[f]@
}

/// Tensor `at.1` of file `at.0` has this name, and no other tensor of any file has it.
#[verifier::opaque]
pub open spec fn names_tensor<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    name: Seq<char>,
    at: (int, int),
) -> bool {
    &&& 0 <= at.0 < files.len() && 0 <= at.1 < files[at.0].listing().len()
    &&& files[at.0].listing()[at.1].name == encode_utf8(name)
    &&& forall|g: int, i: int|
        0 <= g < files.len() && 0 <= i < files[g].listing().len() && (
        #[trigger] files[g].listing()[i]).name == encode_utf8(name) ==> g == at.0 && i == at.1
}

/// Its file and its place there. `lemma_place_of`: it is `at` wherever `names_tensor(files, name,
/// at)`.
// verus-lint: allow(no-new-open-spec): the place of a named tensor, which `source_tensor` and `source_element` read as stated
pub open spec fn place_of<F: CheckpointFormat>(files: Seq<CheckpointFile<F>>, name: Seq<char>) -> (
    int,
    int,
) {
    choose|at: (int, int)| #[trigger] names_tensor(files, name, at)
}

/// The tensor that has element `e` of the list, and the element's number in it. The tensors follow
/// each other, so the elements of the earlier ones come first. It is meant only for `0 <= e <
/// elements_of(tensors)`.
// verus-lint: allow(no-new-open-spec): the place of one element of a weight, which `source_element` reads as stated
pub open spec fn tensor_of(tensors: Seq<CheckpointTensorData>, e: int) -> (int, int)
    decreases tensors.len(),
{
    let before = elements_of(tensors.drop_last());
    if tensors.len() == 0 || e >= before {
        (tensors.len() - 1, e - before)
    } else {
        tensor_of(tensors.drop_last(), e)
    }
}

/// The source's tensor number `p` is in the files: it is the only one of its name, it is stored in
/// the source's number format and in the shape that the source gives it, and each element is one
/// cell of the codec.
#[verifier::opaque]
pub open spec fn source_tensor<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    p: int,
) -> bool {
    let at = place_of(files, source.tensors@[p].name@);
    &&& 0 <= p < source.tensors@.len() && names_tensor(files, source.tensors@[p].name@, at)
    &&& listed_as_source_says(source, p, files[at.0].listing()[at.1])
    &&& C::index_of(source.codec.id@) < C::len()
    &&& C::cells_at(C::index_of(source.codec.id@) as int, attr_words(source.codec.attributes@))
        == seq![files[at.0].listing()[at.1].elem_bytes]
}

/// A listed tensor has the source's number format and the shape of the source's tensor number `p`.
// verus-lint: allow(no-new-open-spec): two equations, part of the opaque `source_tensor`
pub open spec fn listed_as_source_says(
    source: WeightSourceData,
    p: int,
    e: GhostTensorEntry,
) -> bool {
    e.dtype == encode_utf8(source.dtype@) && e.shape == nats(source.tensors@[p].shape@)
}

/// Element `e` of tensor `t` of `file`, as the source's codec reads it.
// verus-lint: allow(no-new-open-spec): the meaning of one stored element, read with `source_holds`
pub open spec fn stored_element<F: CheckpointFormat, C: CodecList>(
    file: CheckpointFile<F>,
    source: WeightSourceData,
    t: int,
    e: int,
) -> Scalar {
    C::decode_at(
        C::index_of(source.codec.id@) as int,
        attr_words(source.codec.attributes@),
        0,
        seq![cell_at(file.tensor_bytes(t), file.listing()[t].elem_bytes, e)],
    )
}

/// The scales `s` of `source`, as a source of tensors of their own.
// verus-lint: allow(no-new-open-spec): the names of stored tensors
pub open spec fn scales_source(source: WeightSourceData, s: WeightScalesData) -> WeightSourceData {
    WeightSourceData {
        node: source.node,
        tensors: s.tensors,
        dtype: s.dtype,
        codec: source.codec,
        scales: None,
    }
}

/// A matrix of codes has columns, and the matrix of its scales has one for each block of it.
// verus-lint: allow(no-new-open-spec): the shapes of a tensor of codes and of its scales, part of `source_holds`
pub open spec fn blocks_fit(codes: Seq<u64>, scales: Seq<u64>, s: WeightScalesData) -> bool {
    &&& codes.len() == 2 && scales.len() == 2 && codes[1] > 0 && s.block_rows > 0 && s.block_cols
        > 0
    &&& scales[0] == blocks_of(codes[0] as nat, s.block_rows as nat) && scales[1] == blocks_of(
        codes[1] as nat,
        s.block_cols as nat,
    )
}

/// Each tensor of codes has a tensor of scales, of the shape that its own rows and columns give.
/// Every tensor of codes except the last ends with a whole block, so the blocks of the tensors, one
/// after another, are the blocks of the whole array.
// verus-lint: allow(no-new-open-spec): the shapes of a weight in codes and scales, part of `source_holds`
#[verifier::opaque]
pub open spec fn scales_fit(source: WeightSourceData, s: WeightScalesData) -> bool {
    &&& s.tensors@.len() == source.tensors@.len()
    &&& forall|p: int|
        0 <= p < source.tensors@.len() ==> blocks_fit(
            (#[trigger] source.tensors@[p]).shape@,
            s.tensors@[p].shape@,
            s,
        )
    &&& forall|p: int|
        0 <= p < source.tensors@.len() - 1 ==> (#[trigger] source.tensors@[p]).shape@[0] as int
            % s.block_rows as int == 0
}

/// The scale of code `k` of the codes' tensor number `p`, both counted row by row in their own
/// tensor: the code at row `i`, column `j` has the scale at row `i / block_rows`, column `j /
/// block_cols`.
// verus-lint: allow(no-new-open-spec): which scale belongs to which code, the meaning of a weight in two tensors
pub open spec fn scale_at(source: WeightSourceData, s: WeightScalesData, p: int, k: int) -> int {
    let (codes, scales) = (source.tensors@[p].shape@, s.tensors@[p].shape@);
    let (i, j) = (k / codes[1] as int, k % codes[1] as int);
    i / s.block_rows as int * scales[1] as int + j / s.block_cols as int
}

/// Tensor number `p` of the codes and that of their scales are in the files, each the only one of
/// its name, stored in the source's number formats and shapes, and the source's codec reads an
/// element in one cell of each.
#[verifier::opaque]
pub open spec fn pair_tensor<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    s: WeightScalesData,
    p: int,
) -> bool {
    let (a, b) = (place_of(files, source.tensors@[p].name@), place_of(files, s.tensors@[p].name@));
    &&& 0 <= p < source.tensors@.len() && names_tensor(files, source.tensors@[p].name@, a)
        && names_tensor(files, s.tensors@[p].name@, b)
    &&& listed_as_source_says(source, p, files[a.0].listing()[a.1]) && listed_as_source_says(
        scales_source(source, s),
        p,
        files[b.0].listing()[b.1],
    )
    &&& C::index_of(source.codec.id@) < C::len()
    &&& C::cells_at(C::index_of(source.codec.id@) as int, attr_words(source.codec.attributes@))
        == seq![files[a.0].listing()[a.1].elem_bytes, files[b.0].listing()[b.1].elem_bytes]
}

/// Element `k` of the codes' tensor number `p`, as the source's codec reads the code and the scale
/// of its block.
// verus-lint: allow(no-new-open-spec): the meaning of one stored element of two cells, read with `source_holds`
pub open spec fn pair_element<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    s: WeightScalesData,
    p: int,
    k: int,
) -> Scalar {
    let (a, b) = (place_of(files, source.tensors@[p].name@), place_of(files, s.tensors@[p].name@));
    let code = cell_at(files[a.0].tensor_bytes(a.1), files[a.0].listing()[a.1].elem_bytes, k);
    let scale = cell_at(
        files[b.0].tensor_bytes(b.1),
        files[b.0].listing()[b.1].elem_bytes,
        scale_at(source, s, p, k),
    );
    C::decode_at(
        C::index_of(source.codec.id@) as int,
        attr_words(source.codec.attributes@),
        0,
        seq![code, scale],
    )
}

/// **Element `e` of the source's weight**: the element of the tensor that has it (`tensor_of`). If
/// the source has scales, it is that code times its scale, as the source's codec reads the two.
// verus-lint: allow(no-new-open-spec): the meaning of one element of a weight, read with `source_holds`
pub open spec fn source_element<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    e: int,
) -> Scalar {
    let (p, k) = tensor_of(source.tensors@, e);
    let at = place_of(files, source.tensors@[p].name@);
    match source.scales {
        None => stored_element::<F, C>(files[at.0], source, at.1, k),
        Some(s) => pair_element::<F, C>(files, source, s, p, k),
    }
}

/// The source names no tensor twice.
#[verifier::opaque]
pub open spec fn names_apart(source: WeightSourceData) -> bool {
    forall|p: int, q: int|
        0 <= p < q < source.tensors@.len() ==> (#[trigger] source.tensors@[p]).name@ != (
        #[trigger] source.tensors@[q]).name@
}

/// The source's tensors are in the files, none of them twice. If the source has scales, each tensor
/// of codes has a tensor of scales that fits it.
#[verifier::opaque]
pub open spec fn tensors_found<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
) -> bool {
    match source.scales {
        None => forall|p: int|
            0 <= p < source.tensors@.len() ==> #[trigger] source_tensor::<F, C>(files, source, p),
        Some(s) => {
            &&& scales_fit(source, s) && names_apart(scales_source(source, s))
            &&& forall|p: int|
                0 <= p < source.tensors@.len() ==> #[trigger] pair_tensor::<F, C>(
                    files,
                    source,
                    s,
                    p,
                )
        },
    }
}

/// `v` is the elements of the source's weight, one tensor after another. That the tensors' shapes
/// differ at most in the outermost dimension is not said here: `weights_ok` asks it of every source
/// of the model (`same_inner`).
#[verifier::opaque]
pub open spec fn source_holds<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    v: Tensor,
) -> bool {
    &&& source.tensors@.len() > 0 && names_apart(source) && tensors_found::<F, C>(files, source)
    &&& v.len() == elements_of(source.tensors@)
    &&& forall|e: int|
        0 <= e < v.len() ==> source_element::<F, C>(files, source, e) == Scalar::Finite(
            #[trigger] v[e],
        )
}

/// The weight leaf the source names.
// verus-lint: allow(no-new-open-spec): the node id of a plan index
pub open spec fn source_leaf(source: WeightSourceData) -> GraphNodeId {
    GraphNodeId { base: source.node.0 as nat, sub: 0 }
}

/// The checkpoint a server names: the model's sources, the files, and the SHA-256 each file is
/// pinned to.
pub ghost struct Checkpoint<F: CheckpointFormat> {
    /// The model, whose weight sources name the tensors of each weight leaf.
    pub model: ModelData,
    /// The files.
    pub files: Seq<CheckpointFile<F>>,
    /// Their digests, in order.
    pub pins: Seq<[u8; 32]>,
}

/// Node `n` of the reference graph is a weight leaf.
// verus-lint: allow(no-new-open-spec): the leaves `serves_checkpoint` speaks of
pub open spec fn weight_leaf(g: OperatorGraph, n: GraphNodeId) -> bool {
    g.nodes.contains_key(n) && g.kinds[g.nodes[n].op] is Weight
}

/// **Every weight leaf of the reference model has in `weights` the decoded elements of the tensors
/// its source names**, one tensor after another in the source's order, in files that hash to the
/// pinned digests. The source gives each tensor its own shape, and it names none twice. Where the
/// source names scales, an element is its code times the scale of its block (`source_element`).
///
/// Two things a reader takes from the server, not from this statement. `F` and `C` are the server's
/// own file format and linked Two things a reader takes from the server and not from this
/// statement. `F` and `C` are the server's own file format and linked number formats: with another
/// codec list the same bytes are other numbers. And `k` says which checkpoint it is: that its pins
/// are those of the published model is for the review of the target that lists them.
// verus-lint: allow(no-new-open-spec): a conclusion of theorem_e2e, which callers read as stated
#[verifier::opaque]
pub open spec fn serves_checkpoint<F: CheckpointFormat, C: CodecList>(
    d: Deployment,
    weights: IMap<GraphNodeId, Tensor>,
    k: Checkpoint<F>,
) -> bool {
    &&& files_pinned(k.files, k.pins)
    &&& forall|n: GraphNodeId| #[trigger]
        weight_leaf(d.reference_graph, n) ==> weights.contains_key(n) && exists|i: int|
            0 <= i < k.model.weights@.len() && source_leaf(k.model.weights@[i]) == n
                && #[trigger] source_holds::<F, C>(k.files, k.model.weights@[i], weights[n])
}

} // verus!
