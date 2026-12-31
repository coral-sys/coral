//! **The run's weights are the checkpoint's.** The model gives one source for each weight leaf: its
//! tensors, each with a name and a shape, their stored number format and codec. Most sources name
//! one tensor; a leaf of several has them one after another, in the source's order.
//! [`check_weights`] finds each tensor in files that hash to the pinned digests. It refuses the
//! source unless every element is a finite number, by the codec's own meaning, and no tensor is
//! named twice. `lemma_weights_from_checkpoint` then gives the run's weights: for each leaf, the
//! decoded elements of those tensors.
//!
//! A weight may be stored as codes and scales, with one tensor of scales for each tensor of codes.
//! Then the source's codec is a format of two cells, and an element is what it reads in a code and
//! the scale of its block (`source_element`). The format also says whether every code with every
//! scale is a number, so each tensor is looked through once. Which codes a scale covers is for the
//! source to say; no format can notice a wrong block size.
//!
//! The sources are the model's, never the plan builder's: a builder that chose the names could swap
//! two tensors of one shape.
//!
//! A weight leaf that no checkpoint holds, such as Llama's rotary table (`rope.cos_sin`), is a
//! tensor in a pinned file of its own, next to the checkpoint's files, with its digest among the
//! pins. Its source is found and checked like any other.
pub use fault::{WeightSourceFault, CheckpointWeightsRefusal};

use crate::loader::{find_tensor, places::SourceTensorPlaces, NameIndex};
#[cfg(verus_keep_ghost)]
use crate::loader::names::files_rise;

use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::model::{ModelData, WeightScalesData, WeightSourceData};
use coral_plan_ir::plugin::codec::{CodecList, Finite, Pairs};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_graph_ir::plugin::op::attr_words,
    coral_plan_ir::{
        model::{
            elements, elements_of, is_weight, same_inner, tensors_alike, weight_source_ok,
            weights_ok, CheckpointTensorData,
        },
        plugin::codec::{cell_at, cells_finite, pairs_finite},
    },
    coral_collections::pieces::{joined, lemma_joined_cell},
    coral_runtime_plugin::plugin::checkpoint::{
        file::{stored, stored_piece},
        nats,
        served::{
            blocks_fit, files_pinned, names_apart, names_tensor, pair_element, pair_tensor,
            place_of, source_element, listed_as_source_says, source_holds, source_leaf,
            source_tensor, scale_at, scales_source, scales_fit, stored_element, tensor_of,
            tensors_found,
        },
    },
    coral_tcb::digest::spec_file_digest,
    coral_spec::model::eval::{Scalar, Tensor},
    coral_spec::model::graph::GraphNodeId,
    vstd::arithmetic::{
        div_mod::{
            lemma_div_multiples_vanish, lemma_fundamental_div_mod, lemma_mod_bound,
            lemma_multiply_divide_lt,
        },
        mul::{
            lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
            lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
        },
    },
    vstd::string::StringSliceAdditionalSpecFns,
    vstd::utf8::encode_utf8,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::{blocks_of, lemma_block_below, lemma_split_digits};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;

/// Why the weights were refused, in a module of its own: Verus generates undocumented accessors for
/// a variant that carries data, so the module allows that and holds nothing else.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::loader::WeightTensorRefusal;
    use vstd::prelude::*;

    verus! {

/// Why the checkpoint's weights were refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CheckpointWeightsRefusal {
    /// There are not as many files as pinned digests.
    FileCount,
    /// This file is not the one pinned at its place.
    File(usize),
    /// This file does not list its tensors in rising order of their names.
    Order(usize),
    /// This weight source of the model was refused, because of the tensor with this number in
    /// its list.
    Source(usize, usize, WeightSourceFault),
    /// The scales of this weight source were refused, because of the tensor with this number in
    /// their list.
    Scales(usize, usize, WeightSourceFault),
}

/// Why one source was refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WeightSourceFault {
    /// The files do not have exactly the tensor that the source names.
    Tensor(WeightTensorRefusal),
    /// No linked number format has the source's codec id and accepts its parameters.
    Codec,
    /// A cell that the codec reads does not have the width of the stored element, or the codec
    /// reads another number of cells.
    Width,
    /// Some element is an infinity or a NaN, or outside the bounds of its format.
    NotFinite,
    /// The codec cannot say whether its elements are finite.
    FinitenessUnknown,
    /// The source names this tensor a second time: the number of the first in its list.
    Repeated(usize),
    /// The scales do not have one tensor for each tensor of codes, with one scale for each
    /// block of it. Or a tensor of codes that is not the last one ends inside a block.
    Blocks,
    /// This element of a tensor of scales is no number, or is larger than the source's codec
    /// allows with a code. It is the first such element.
    Above(usize),
}

} // verus!
}

verus! {

// ---------------------------------------------------------------- The place of an element in a
// list of tensors
/// Two ways to count a shape's elements agree.
pub proof fn lemma_elements(shape: Seq<u64>)
    ensures
        elements(shape) == numel(nats(shape)),
    decreases shape.len(),
{
    if shape.len() > 0 {
        lemma_elements(shape.drop_last());
        assert(nats(shape).drop_last() =~= nats(shape.drop_last()));
    }
}

/// A list of one tensor has that tensor's elements, and its tensors are alike (`tensors_alike`).
pub proof fn lemma_one_tensor(tensors: Seq<CheckpointTensorData>)
    requires
        tensors.len() == 1,
    ensures
        elements_of(tensors) == elements(tensors[0].shape@),
        tensors_alike(tensors),
{
    reveal(tensors_alike);
    reveal(same_inner);
    assert(elements_of(tensors.drop_last()) == 0);
}

/// Tensors have no negative number of elements.
pub(crate) proof fn lemma_elements_of_nonnegative(tensors: Seq<CheckpointTensorData>)
    ensures
        elements_of(tensors) >= 0,
    decreases tensors.len(),
{
    if tensors.len() > 0 {
        lemma_elements_of_nonnegative(tensors.drop_last());
        lemma_elements(tensors.last().shape@);
    }
}

/// **Element `k` of tensor `p` stands after the elements of the tensors before `p`.**
pub proof fn lemma_tensor_of(tensors: Seq<CheckpointTensorData>, p: int, k: int)
    requires
        0 <= p < tensors.len(),
        0 <= k < elements(tensors[p].shape@),
    ensures
        0 <= elements_of(tensors.take(p)) + k < elements_of(tensors),
        tensor_of(tensors, elements_of(tensors.take(p)) + k) == (p, k),
    decreases tensors.len(),
{
    let less = tensors.drop_last();
    lemma_elements_of_nonnegative(less);
    lemma_elements(tensors.last().shape@);
    if p < tensors.len() - 1 {
        assert(less.take(p) =~= tensors.take(p));
        assert(less[p] == tensors[p]);
        lemma_tensor_of(less, p, k);
    } else {
        assert(tensors.take(p) =~= less);
    }
}

/// **Every element of the list is an element of one of its tensors**, after the elements of the
/// tensors before it.
pub proof fn lemma_tensor_at(tensors: Seq<CheckpointTensorData>, e: int)
    requires
        0 <= e < elements_of(tensors),
    ensures
        ({
            let (p, k) = tensor_of(tensors, e);
            &&& 0 <= p < tensors.len() && 0 <= k < elements(tensors[p].shape@)
            &&& e == elements_of(tensors.take(p)) + k
        }),
    decreases tensors.len(),
{
    let less = tensors.drop_last();
    if e >= elements_of(less) {
        assert(tensors.take(tensors.len() - 1) =~= less);
    } else {
        lemma_tensor_at(less, e);
        let p = tensor_of(less, e).0;
        assert(less.take(p) =~= tensors.take(p));
        assert(less[p] == tensors[p]);
    }
}

/// A list of tensors with `n` elements each has `n` times as many elements as tensors.
proof fn lemma_elements_alike(tensors: Seq<CheckpointTensorData>, n: int)
    requires
        forall|p: int| 0 <= p < tensors.len() ==> elements((#[trigger] tensors[p]).shape@) == n,
    ensures
        elements_of(tensors) == tensors.len() * n,
    decreases tensors.len(),
{
    lemma_mul_basics(n);
    if tensors.len() > 0 {
        let less = tensors.drop_last();
        assert forall|p: int| 0 <= p < less.len() implies elements((#[trigger] less[p]).shape@)
            == n by {
            assert(less[p] == tensors[p]);
        }
        lemma_elements_alike(less, n);
        lemma_mul_is_distributive_add_other_way(n, less.len() as int, 1);
    }
}

/// **Where every tensor has `n` elements, element `e` is element `e % n` of tensor `e / n`.**
pub proof fn lemma_one_shape(tensors: Seq<CheckpointTensorData>, n: int, e: int)
    requires
        forall|p: int| 0 <= p < tensors.len() ==> elements((#[trigger] tensors[p]).shape@) == n,
        0 <= e < elements_of(tensors),
    ensures
        elements_of(tensors) == tensors.len() * n,
        n > 0 && tensor_of(tensors, e) == (e / n, e % n),
{
    lemma_elements_alike(tensors, n);
    lemma_tensor_at(tensors, e);
    let (p, k) = tensor_of(tensors, e);
    let less = tensors.take(p);
    assert forall|q: int| 0 <= q < less.len() implies elements((#[trigger] less[q]).shape@)
        == n by {
        assert(less[q] == tensors[q]);
    }
    lemma_elements_alike(less, n);
    lemma_split_digits(p as nat, k as nat, n as nat);
}

// ---------------------------------------------------------------- What a source says of the files
/// Two places of one name are the same place.
proof fn lemma_one_place<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    name: Seq<char>,
    at: (int, int),
    other: (int, int),
)
    requires
        names_tensor(files, name, at),
        names_tensor(files, name, other),
    ensures
        at == other,
{
    reveal(names_tensor);
    assert(files[other.0].listing()[other.1].name == encode_utf8(name));
}

/// **The place of a name is the place that has it.**
pub proof fn lemma_place_of<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    name: Seq<char>,
    at: (int, int),
)
    requires
        names_tensor(files, name, at),
    ensures
        place_of(files, name) == at,
        names_tensor(files, name, place_of(files, name)),
{
    lemma_one_place(files, name, place_of(files, name), at);
}

/// **In a weight without scales, element `k` of tensor `p` stands after the elements of the tensors
/// before `p`**: what `source_holds` says, for one tensor. `k` counts the elements of the tensor in
/// row-major order.
pub proof fn lemma_stacked_element<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    v: Tensor,
    p: int,
    k: int,
)
    requires
        source_holds::<F, C>(files, source, v),
        source.scales is None,
        0 <= p < source.tensors@.len(),
        0 <= k < elements(source.tensors@[p].shape@),
    ensures
        ({
            let (at, e) = (
                place_of(files, source.tensors@[p].name@),
                elements_of(source.tensors@.take(p)) + k,
            );
            &&& names_tensor(files, source.tensors@[p].name@, at)
            &&& 0 <= e < v.len()
            &&& stored_element::<F, C>(files[at.0], source, at.1, k) == Scalar::Finite(v[e])
        }),
{
    reveal(source_holds);
    reveal(tensors_found);
    lemma_tensor_of(source.tensors@, p, k);
    let e = elements_of(source.tensors@.take(p)) + k;
    assert(source_element::<F, C>(files, source, e) == Scalar::Finite(v[e]));
    assert(source_tensor::<F, C>(files, source, p));
    reveal(source_tensor);
}

/// **A source of one tensor and no scales holds what that tensor has.** The numbers of the elements
/// are then the tensor's own.
pub proof fn lemma_source_of_one<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: (int, int),
    v: Tensor,
)
    requires
        source.tensors@.len() == 1 && source.scales is None,
        names_tensor(files, source.tensors@[0].name@, at),
        listed_as_source_says(source, 0, files[at.0].listing()[at.1]),
        C::index_of(source.codec.id@) < C::len(),
        C::cells_at(C::index_of(source.codec.id@) as int, attr_words(source.codec.attributes@))
            == seq![files[at.0].listing()[at.1].elem_bytes],
        v.len() == numel(nats(source.tensors@[0].shape@)),
        forall|e: int|
            0 <= e < v.len() ==> stored_element::<F, C>(files[at.0], source, at.1, e)
                == Scalar::Finite(#[trigger] v[e]),
    ensures
        source_holds::<F, C>(files, source, v),
{
    lemma_place_of(files, source.tensors@[0].name@, at);
    assert(source_tensor::<F, C>(files, source, 0)) by {
        reveal(source_tensor);
    }
    assert(names_apart(source)) by {
        reveal(names_apart);
    }
    let n = elements(source.tensors@[0].shape@);
    lemma_elements(source.tensors@[0].shape@);
    lemma_elements_alike(source.tensors@, n);
    lemma_mul_basics(n);
    assert forall|e: int| 0 <= e < v.len() implies source_element::<F, C>(files, source, e)
        == Scalar::Finite(#[trigger] v[e]) by {
        lemma_one_shape(source.tensors@, n, e);
        lemma_split_digits(0, e as nat, n as nat);
    }
    reveal(tensors_found);
    reveal(source_holds);
}

/// **Every weight leaf of the model has as its value the elements that its source gives it**
/// (`source_holds`). `weights` is the run's (`Run::weights`).
#[verifier::opaque]
pub open spec fn weights_from_checkpoint<F: CheckpointFormat, C: CodecList>(
    m: ModelData,
    files: Seq<CheckpointFile<F>>,
    weights: IMap<GraphNodeId, Tensor>,
) -> bool {
    forall|i: int|
        0 <= i < m.weights@.len() ==> {
            &&& weights.contains_key(source_leaf(#[trigger] m.weights@[i]))
            &&& source_holds::<F, C>(files, m.weights@[i], weights[source_leaf(m.weights@[i])])
        }
}

/// Tensor `at` is the source's tensor number `p`, whole, and every element of it is a finite
/// number.
#[verifier::opaque]
pub open spec fn tensor_checked<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    p: int,
    at: (usize, usize),
) -> bool {
    let (file, t) = (files[at.0 as int], at.1 as int);
    &&& source_tensor::<F, C>(files, source, p)
    &&& names_tensor(files, source.tensors@[p].name@, (at.0 as int, at.1 as int))
    &&& file.tensor_bytes(t).len() == numel(file.listing()[t].shape) * file.listing()[t].elem_bytes
    &&& forall|k: int|
        0 <= k < elements(source.tensors@[p].shape@) ==> #[trigger] stored_element::<F, C>(
            file,
            source,
            t,
            k,
        ) is Finite
}

/// The tensors at `at` are the source's, in its order, each checked, and no two have the same name.
#[verifier::opaque]
pub open spec fn list_checked<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
) -> bool {
    &&& at.len() == source.tensors@.len() && names_apart(source)
    &&& forall|p: int|
        0 <= p < at.len() ==> tensor_checked::<F, C>(files, source, p, #[trigger] at[p])
}

/// Tensor `at` is number `p` of the tensors of codes, whole. Its tensor of scales is whole, and
/// every element is a finite number.
#[verifier::opaque]
pub open spec fn pair_checked<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    s: WeightScalesData,
    p: int,
    at: (usize, usize),
) -> bool {
    let b = place_of(files, s.tensors@[p].name@);
    &&& pair_tensor::<F, C>(files, source, s, p) && names_tensor(
        files,
        source.tensors@[p].name@,
        (at.0 as int, at.1 as int),
    )
    &&& files[at.0 as int].tensor_bytes(at.1 as int).len() == elements(source.tensors@[p].shape@)
        * files[at.0 as int].listing()[at.1 as int].elem_bytes
    &&& files[b.0].tensor_bytes(b.1).len() == elements(s.tensors@[p].shape@)
        * files[b.0].listing()[b.1].elem_bytes
    &&& forall|k: int|
        0 <= k < elements(source.tensors@[p].shape@) ==> #[trigger] pair_element::<F, C>(
            files,
            source,
            s,
            p,
            k,
        ) is Finite
}

/// The tensors at `at` are the source's codes, in its order, each checked with its scales, and then
/// the tensors of scales in the same order. No two tensors of codes have the same name, and no two
/// of scales.
#[verifier::opaque]
pub open spec fn pairs_checked<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    s: WeightScalesData,
    at: Seq<(usize, usize)>,
) -> bool {
    let n = source.tensors@.len();
    &&& at.len() == n + n && scales_fit(source, s) && names_apart(source) && names_apart(
        scales_source(source, s),
    )
    &&& forall|p: int| 0 <= p < n ==> pair_checked::<F, C>(files, source, s, p, #[trigger] at[p])
    &&& forall|p: int|
        0 <= p < n ==> #[trigger] tensor_has_source_name(
            files,
            scales_source(source, s),
            p,
            at[n + p],
        )
}

/// The tensors at `at` are the source's, checked, followed by those of its scales if it has any.
#[verifier::opaque]
pub open spec fn source_checked<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
) -> bool {
    match source.scales {
        None => list_checked::<F, C>(files, source, at),
        Some(s) => pairs_checked::<F, C>(files, source, s, at),
    }
}

/// Every source of the model is checked, source `i` at the places `at.of(i)`.
#[verifier::opaque]
pub open spec fn all_sources_checked<F: CheckpointFormat, C: CodecList>(
    m: ModelData,
    files: Seq<CheckpointFile<F>>,
    at: SourceTensorPlaces,
) -> bool {
    at.len() == m.weights@.len() && forall|i: int|
        0 <= i < at.len() ==> source_checked::<F, C>(files, m.weights@[i], #[trigger] at.of(i))
}

/// What each weight source of the model is asked: its tensors are found in the files, and every
/// element is a finite number.
struct EachSource<'a, F: CheckpointFormat, C: CodecList> {
    m: &'a ModelData,
    /// The pinned files, shared with the threads that ask.
    files: Vec<CheckpointFile<F>>,
    /// The codecs' list, a type alone.
    #[allow(dead_code, reason = "ghost: it names a type")]
    of: Ghost<Option<C>>,
}

impl<'a, F: CheckpointFormat, C: CodecList> PerPartCheck for EachSource<'a, F, C> {
    type Output = Vec<(usize, usize)>;

    type Error = CheckpointWeightsRefusal;

    closed spec fn askable(&self) -> bool {
        files_rise(self.files@)
    }

    closed spec fn parts(&self) -> int {
        self.m.weights@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: Vec<(usize, usize)>) -> bool {
        source_checked::<F, C>(self.files@, self.m.weights@[p], yes@)
    }

    fn ask(&self, p: usize, _steps: &mut u64) -> (r: Result<
        Vec<(usize, usize)>,
        CheckpointWeightsRefusal,
    >) {
        let ix = NameIndex::of_rising(self.files.as_slice());
        let source = &self.m.weights[p];
        let found = match &source.scales {
            None => match check_weight_source::<F, C>(&ix, source) {
                Ok(found) => found,
                Err((t, e)) => return Err(CheckpointWeightsRefusal::Source(p, t, e)),
            },
            Some(s) => check_pairs::<F, C>(&ix, source, s, p)?,
        };
        proof {
            reveal(source_checked);
        }
        Ok(found)
    }
}

/// **Finds and checks every weight of the model in the pinned files**: the places `(file, tensor)`
/// of each source's tensors. Every element of every weight is looked at, source by source, by
/// `hands`; the refusal is that of the first source refused.
pub fn check_weights<'a, F: CheckpointFormat, C: CodecList + 'a, H: CheckExecutor<'a>>(
    m: &'a ModelData,
    files: &[CheckpointFile<F>],
    pins: &[[u8; 32]],
    hands: &H,
) -> (r: Result<SourceTensorPlaces, CheckpointWeightsRefusal>)
    ensures
        r matches Ok(at) ==> files_pinned(files@, pins@) && all_sources_checked::<F, C>(
            *m,
            files@,
            at,
        ),
{
    check_files(files, pins)?;
    let ix = match NameIndex::build(files) {
        Ok(ix) => ix,
        Err(f) => return Err(CheckpointWeightsRefusal::Order(f)),
    };
    ix.rise_facts();
    let mut shared: Vec<CheckpointFile<F>> = Vec::with_capacity(files.len());
    let mut f: usize = 0;
    while f < files.len()
        invariant
            f <= files@.len(),
            shared@ =~= files@.take(f as int),
        decreases files@.len() - f,
    {
        shared.push(files[f].share());
        f += 1;
    }
    let question = EachSource::<'a, F, C> { m, files: shared, of: Ghost(None) };
    assert(question.files@ =~= files@);
    let ghost asked = question;
    let mut found = hands.every(question, m.weights.len(), &mut 0)?;
    proof {
        reveal(all_answered);
    }
    let mut at = SourceTensorPlaces::new();
    let mut i: usize = 0;
    while i < found.len()
        invariant
            i <= found@.len(),
            found@.len() == m.weights@.len(),
            asked.files@ == files@ && asked.m == m,
            at.len() == i,
            forall|k: int| i <= k < found@.len() ==> #[trigger] asked.answered(k, found@[k]),
            forall|k: int|
                0 <= k < i ==> source_checked::<F, C>(files@, m.weights@[k], #[trigger] at.of(k)),
        decreases found@.len() - i,
    {
        assert(asked.answered(i as int, found@[i as int]));
        let mut places: Vec<(usize, usize)> = Vec::new();
        found.set_and_swap(i, &mut places);
        at.push(places);
        i += 1;
    }
    proof {
        reveal(all_sources_checked);
    }
    Ok(at)
}

/// Checks that the files are the pinned ones.
fn check_files<F: CheckpointFormat>(files: &[CheckpointFile<F>], pins: &[[u8; 32]]) -> (r: Result<
    (),
    CheckpointWeightsRefusal,
>)
    ensures
        r is Ok ==> files_pinned(files@, pins@),
{
    if files.len() != pins.len() {
        return Err(CheckpointWeightsRefusal::FileCount);
    }
    let mut f: usize = 0;
    while f < files.len()
        invariant
            f <= files@.len(),
            files@.len() == pins@.len(),
            forall|g: int|
                0 <= g < f ==> spec_file_digest(#[trigger] files@[g].bytes()) == pins@[g]@,
        decreases files@.len() - f,
    {
        if !files[f].is_pinned(&pins[f]) {
            return Err(CheckpointWeightsRefusal::File(f));
        }
        f += 1;
    }
    proof {
        reveal(files_pinned);
    }
    Ok(())
}

/// `blocks_of`, executable.
fn blocks_exec(n: u64, side: u64) -> (r: u64)
    requires
        side > 0,
    ensures
        r == blocks_of(n as nat, side as nat),
{
    let whole = n / side;
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    if n % side == 0 {
        return whole;
    }
    proof {
        // A division with a remainder has a divisor above 1, so its quotient is below `n`.
        lemma_fundamental_div_mod(n as int, side as int);
        lemma_mul_inequality(1, side as int, whole as int);
        lemma_mul_basics(whole as int);
    }
    whole + 1
}

/// Decides `scales_fit`: the number of the first tensor of codes whose scales do not fit it, or
/// that ends inside a block with another tensor after it. It is 0 where the two lists have
/// different lengths.
fn unfit(source: &WeightSourceData, s: &WeightScalesData) -> (r: Option<usize>)
    ensures
        scales_fit(*source, *s) == (r is None),
{
    proof {
        reveal(scales_fit);
    }
    let n = source.tensors.len();
    if s.tensors.len() != n {
        return Some(0);
    }
    let mut p: usize = 0;
    while p < n
        invariant
            p <= n,
            n == source.tensors@.len() && n == s.tensors@.len(),
            forall|q: int|
                0 <= q < p ==> blocks_fit(
                    (#[trigger] source.tensors@[q]).shape@,
                    s.tensors@[q].shape@,
                    *s,
                ),
            forall|q: int|
                0 <= q < p && q < n - 1 ==> (#[trigger] source.tensors@[q]).shape@[0] as int
                    % s.block_rows as int == 0,
        decreases n - p,
    {
        proof {
            reveal(scales_fit);
        }
        if !fits(source.tensors[p].shape.as_slice(), s.tensors[p].shape.as_slice(), s) {
            assert(!blocks_fit(source.tensors@[p as int].shape@, s.tensors@[p as int].shape@, *s));
            return Some(p);
        }
        #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
        if p + 1 < n && source.tensors[p].shape[0] % s.block_rows != 0 {
            return Some(p);
        }
        p += 1;
    }
    None
}

/// Decides `blocks_fit`.
fn fits(codes: &[u64], scales: &[u64], s: &WeightScalesData) -> (ok: bool)
    ensures
        ok == blocks_fit(codes@, scales@, *s),
{
    codes.len() == 2 && scales.len() == 2 && codes[1] > 0 && s.block_rows > 0 && s.block_cols > 0
        && scales[0] == blocks_exec(codes[0], s.block_rows) && scales[1] == blocks_exec(
        codes[1],
        s.block_cols,
    )
}

/// The places of the tensors that the source lists, in its order, none twice. A refusal names the
/// tensor by its number in the list.
fn check_weight_source<F: CheckpointFormat, C: CodecList>(
    ix: &NameIndex<F>,
    source: &WeightSourceData,
) -> (r: Result<Vec<(usize, usize)>, (usize, WeightSourceFault)>)
    ensures
        r matches Ok(at) ==> list_checked::<F, C>(ix.files(), *source, at@),
{
    let mut at: Vec<(usize, usize)> = Vec::with_capacity(source.tensors.len());
    let mut p: usize = 0;
    while p < source.tensors.len()
        invariant
            p <= source.tensors@.len(),
            at@.len() == p,
            forall|q: int|
                0 <= q < p ==> tensor_checked::<F, C>(ix.files(), *source, q, #[trigger] at@[q]),
            forall|q: int, u: int| 0 <= q < u < p ==> #[trigger] at@[q] != #[trigger] at@[u],
        decreases source.tensors@.len() - p,
    {
        let found = match check_tensor::<F, C>(ix, source, p) {
            Ok(found) => found,
            Err(e) => return Err((p, e)),
        };
        if let Some(q) = find_tensor_index(at.as_slice(), found) {
            return Err((p, WeightSourceFault::Repeated(q)));
        }
        at.push(found);
        p += 1;
    }
    proof {
        assert forall|q: int| 0 <= q < at@.len() implies tensor_has_source_name(
            ix.files(),
            *source,
            q,
            #[trigger] at@[q],
        ) by {
            reveal(tensor_checked);
        }
        lemma_names_apart(ix.files(), *source, at@);
        reveal(list_checked);
    }
    Ok(at)
}

/// The places of the tensors of codes of a source with scales `s`, in its order, none twice, and
/// then those of the tensors of scales, none twice. `i` is the source's number.
fn check_pairs<F: CheckpointFormat, C: CodecList>(
    ix: &NameIndex<F>,
    source: &WeightSourceData,
    s: &WeightScalesData,
    i: usize,
) -> (r: Result<Vec<(usize, usize)>, CheckpointWeightsRefusal>)
    ensures
        r matches Ok(at) ==> pairs_checked::<F, C>(ix.files(), *source, *s, at@),
{
    if let Some(p) = unfit(source, s) {
        return Err(CheckpointWeightsRefusal::Source(i, p, WeightSourceFault::Blocks));
    }
    proof {
        reveal(scales_fit);
    }
    let mut at: Vec<(usize, usize)> = Vec::with_capacity(source.tensors.len());
    let mut by: Vec<(usize, usize)> = Vec::with_capacity(source.tensors.len());
    let mut p: usize = 0;
    while p < source.tensors.len()
        invariant
            p <= source.tensors@.len() && scales_fit(*source, *s),
            at@.len() == p && by@.len() == p,
            forall|q: int|
                0 <= q < p ==> pair_checked::<F, C>(ix.files(), *source, *s, q, #[trigger] at@[q]),
            forall|q: int|
                0 <= q < p ==> tensor_has_source_name(
                    ix.files(),
                    scales_source(*source, *s),
                    q,
                    #[trigger] by@[q],
                ),
            forall|q: int, u: int| 0 <= q < u < p ==> #[trigger] at@[q] != #[trigger] at@[u],
            forall|q: int, u: int| 0 <= q < u < p ==> #[trigger] by@[q] != #[trigger] by@[u],
        decreases source.tensors@.len() - p,
    {
        let (a, b) = match check_pair::<F, C>(ix, source, s, p) {
            Ok(found) => found,
            Err((false, e)) => return Err(CheckpointWeightsRefusal::Source(i, p, e)),
            Err((true, e)) => return Err(CheckpointWeightsRefusal::Scales(i, p, e)),
        };
        if let Some(q) = find_tensor_index(at.as_slice(), a) {
            return Err(CheckpointWeightsRefusal::Source(i, p, WeightSourceFault::Repeated(q)));
        }
        if let Some(q) = find_tensor_index(by.as_slice(), b) {
            return Err(CheckpointWeightsRefusal::Scales(i, p, WeightSourceFault::Repeated(q)));
        }
        at.push(a);
        by.push(b);
        p += 1;
    }
    proof {
        assert forall|q: int| 0 <= q < at@.len() implies tensor_has_source_name(
            ix.files(),
            *source,
            q,
            #[trigger] at@[q],
        ) by {
            reveal(pair_checked);
        }
        lemma_names_apart(ix.files(), *source, at@);
        lemma_names_apart(ix.files(), scales_source(*source, *s), by@);
    }
    let ghost (codes, scales) = (at@, by@);
    at.append(&mut by);
    proof {
        let n = source.tensors@.len();
        assert(at@ == codes + scales);
        assert forall|q: int| 0 <= q < n implies pair_checked::<F, C>(
            ix.files(),
            *source,
            *s,
            q,
            #[trigger] at@[q],
        ) by {
            assert(at@[q] == codes[q]);
        }
        assert forall|q: int| 0 <= q < n implies #[trigger] tensor_has_source_name(
            ix.files(),
            scales_source(*source, *s),
            q,
            at@[n + q],
        ) by {
            assert(at@[n + q] == scales[q]);
        }
        reveal(pairs_checked);
    }
    Ok(at)
}

/// A file's number and a tensor's number in it.
type Place = (usize, usize);

/// The places of number `p` of the tensors of codes and of its tensor of scales. A refusal says
/// whether it is about the scales.
fn check_pair<F: CheckpointFormat, C: CodecList>(
    ix: &NameIndex<F>,
    source: &WeightSourceData,
    s: &WeightScalesData,
    p: usize,
) -> (r: Result<(Place, Place), (bool, WeightSourceFault)>)
    requires
        p < source.tensors@.len(),
        scales_fit(*source, *s),
    ensures
        r matches Ok((a, b)) ==> pair_checked::<F, C>(ix.files(), *source, *s, p as int, a)
            && tensor_has_source_name(ix.files(), scales_source(*source, *s), p as int, b),
{
    proof {
        reveal(scales_fit);
    }
    let files = ix.checked();
    let (name, dtype) = (source.tensors[p].name.as_str(), source.dtype.as_str());
    let (f, t) = match find_tensor(
        ix,
        name.as_bytes(),
        dtype.as_bytes(),
        source.tensors[p].shape.as_slice(),
    ) {
        Ok(at) => at,
        Err(e) => return Err((false, WeightSourceFault::Tensor(e))),
    };
    let (scales, scales_dtype) = (s.tensors[p].name.as_str(), s.dtype.as_str());
    let (g, u) = match find_tensor(
        ix,
        scales.as_bytes(),
        scales_dtype.as_bytes(),
        s.tensors[p].shape.as_slice(),
    ) {
        Ok(at) => at,
        Err(e) => return Err((true, WeightSourceFault::Tensor(e))),
    };
    let codec = match linked::<C>(&source.codec) {
        Some(c) => c,
        None => return Err((false, WeightSourceFault::Codec)),
    };
    let words = source.codec.attributes.as_slice();
    let cells = C::cells_at_exec(codec, words);
    if cells.len() != 2 || cells[0] != files[f].entry(t).elem_bytes {
        return Err((false, WeightSourceFault::Width));
    }
    if cells[1] != files[g].entry(u).elem_bytes {
        return Err((true, WeightSourceFault::Width));
    }
    match C::pairs_at(codec, words, files[f].tensor(t), files[g].tensor(u)) {
        Pairs::Yes => {},
        Pairs::Code => return Err((false, WeightSourceFault::NotFinite)),
        Pairs::Scale(e) => return Err((true, WeightSourceFault::Above(e))),
        Pairs::Unsupported => return Err((false, WeightSourceFault::FinitenessUnknown)),
    }
    proof {
        let (a, b) = ((f as int, t as int), (g as int, u as int));
        assert(names_tensor(files@, source.tensors@[p as int].name@, a) && names_tensor(
            files@,
            s.tensors@[p as int].name@,
            b,
        )) by {
            reveal(names_tensor);
        }
        lemma_place_of(files@, source.tensors@[p as int].name@, a);
        lemma_place_of(files@, s.tensors@[p as int].name@, b);
        assert(attr_words(cells@) =~= seq![
            files@[a.0].listing()[a.1].elem_bytes,
            files@[b.0].listing()[b.1].elem_bytes,
        ]);
        assert(pair_tensor::<F, C>(files@, *source, *s, p as int)) by {
            reveal(pair_tensor);
        }
        lemma_elements(source.tensors@[p as int].shape@);
        lemma_elements(s.tensors@[p as int].shape@);
        lemma_pair_finite::<F, C>(files@, *source, *s, p as int);
        reveal(pair_checked);
    }
    Ok(((f, t), (g, u)))
}

/// Every element is finite when every code is finite with every scale.
proof fn lemma_pair_finite<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    s: WeightScalesData,
    p: int,
)
    requires
        scales_fit(source, s),
        0 <= p < source.tensors@.len(),
        ({
            let (a, b) = (
                place_of(files, source.tensors@[p].name@),
                place_of(files, s.tensors@[p].name@),
            );
            let (n, m) = (
                files[a.0].listing()[a.1].elem_bytes,
                files[b.0].listing()[b.1].elem_bytes,
            );
            &&& files[a.0].tensor_bytes(a.1).len() == elements(source.tensors@[p].shape@) * n
            &&& files[b.0].tensor_bytes(b.1).len() == elements(s.tensors@[p].shape@) * m
            &&& pairs_finite(
                files[a.0].tensor_bytes(a.1),
                files[b.0].tensor_bytes(b.1),
                n,
                m,
                |c: Seq<u8>, x: Seq<u8>|
                    C::decode_at(
                        C::index_of(source.codec.id@) as int,
                        attr_words(source.codec.attributes@),
                        0,
                        seq![c, x],
                    ),
            )
        }),
    ensures
        forall|k: int|
            0 <= k < elements(source.tensors@[p].shape@) ==> #[trigger] pair_element::<F, C>(
                files,
                source,
                s,
                p,
                k,
            ) is Finite,
{
    reveal(pairs_finite);
    let (a, b) = (place_of(files, source.tensors@[p].name@), place_of(files, s.tensors@[p].name@));
    let (n, m) = (files[a.0].listing()[a.1].elem_bytes, files[b.0].listing()[b.1].elem_bytes);
    let (count, blocks) = (elements(source.tensors@[p].shape@), elements(s.tensors@[p].shape@));
    lemma_div_multiples_vanish(count, n as int);
    lemma_mul_is_commutative(count, n as int);
    lemma_div_multiples_vanish(blocks, m as int);
    lemma_mul_is_commutative(blocks, m as int);
    let read = |c: Seq<u8>, x: Seq<u8>|
        C::decode_at(
            C::index_of(source.codec.id@) as int,
            attr_words(source.codec.attributes@),
            0,
            seq![c, x],
        );
    assert forall|k: int| 0 <= k < count implies #[trigger] pair_element::<F, C>(
        files,
        source,
        s,
        p,
        k,
    ) is Finite by {
        lemma_scale_at(source, s, p, k);
        assert(read(
            cell_at(files[a.0].tensor_bytes(a.1), n, k),
            cell_at(files[b.0].tensor_bytes(b.1), m, scale_at(source, s, p, k)),
        ) is Finite);
    }
}

/// The number of the linked format that the source's codec names, if it accepts the source's
/// parameters.
pub(crate) fn linked<C: CodecList>(codec: &RegisteredSpec) -> (r: Option<usize>)
    ensures
        r matches Some(c) ==> c == C::index_of(codec.id@) && c < C::len(),
{
    C::len_exec()?;
    let c = C::find(codec.id.as_str())?;
    if C::check_at(c, codec.attributes.as_slice()) {
        Some(c)
    } else {
        None
    }
}

/// The place of `x` in `at`, if it is there.
fn find_tensor_index(at: &[(usize, usize)], x: (usize, usize)) -> (r: Option<usize>)
    ensures
        r is None ==> forall|q: int| 0 <= q < at@.len() ==> #[trigger] at@[q] != x,
{
    let mut q: usize = 0;
    while q < at.len()
        invariant
            q <= at@.len(),
            forall|u: int| 0 <= u < q ==> #[trigger] at@[u] != x,
        decreases at@.len() - q,
    {
        if at[q].0 == x.0 && at[q].1 == x.1 {
            return Some(q);
        }
        q += 1;
    }
    None
}

/// Tensor `at` has the name of the source's tensor number `p`.
// verus-lint: allow(no-new-open-spec): `names_tensor` at a place of the files as it is found
pub open spec fn tensor_has_source_name<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    p: int,
    at: (usize, usize),
) -> bool {
    names_tensor(files, source.tensors@[p].name@, (at.0 as int, at.1 as int))
}

/// Tensors at different places have different names: a name has one place.
proof fn lemma_names_apart<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
)
    requires
        at.len() == source.tensors@.len(),
        forall|p: int|
            0 <= p < at.len() ==> tensor_has_source_name(files, source, p, #[trigger] at[p]),
        forall|p: int, q: int| 0 <= p < q < at.len() ==> #[trigger] at[p] != #[trigger] at[q],
    ensures
        names_apart(source),
{
    reveal(names_apart);
    assert forall|p: int, q: int| 0 <= p < q < source.tensors@.len() implies (
    #[trigger] source.tensors@[p]).name@ != (#[trigger] source.tensors@[q]).name@ by {
        assert(at[p] != at[q]);
        assert(tensor_has_source_name(files, source, p, at[p]) && tensor_has_source_name(
            files,
            source,
            q,
            at[q],
        ));
        if source.tensors@[p].name@ == source.tensors@[q].name@ {
            lemma_one_place(
                files,
                source.tensors@[p].name@,
                (at[p].0 as int, at[p].1 as int),
                (at[q].0 as int, at[q].1 as int),
            );
        }
    }
}

/// The place of the source's tensor number `p`.
fn check_tensor<F: CheckpointFormat, C: CodecList>(
    ix: &NameIndex<F>,
    source: &WeightSourceData,
    p: usize,
) -> (r: Result<(usize, usize), WeightSourceFault>)
    requires
        p < source.tensors@.len(),
    ensures
        r matches Ok(at) ==> tensor_checked::<F, C>(ix.files(), *source, p as int, at),
{
    let files = ix.checked();
    let (name, dtype) = (source.tensors[p].name.as_str(), source.dtype.as_str());
    let found = find_tensor(
        ix,
        name.as_bytes(),
        dtype.as_bytes(),
        source.tensors[p].shape.as_slice(),
    );
    let (f, t) = match found {
        Ok(at) => at,
        Err(e) => return Err(WeightSourceFault::Tensor(e)),
    };
    let codec = match linked::<C>(&source.codec) {
        Some(c) => c,
        None => return Err(WeightSourceFault::Codec),
    };
    let words = source.codec.attributes.as_slice();
    let cells = C::cells_at_exec(codec, words);
    if cells.len() != 1 || cells[0] != files[f].entry(t).elem_bytes {
        return Err(WeightSourceFault::Width);
    }
    let bytes = files[f].tensor(t);
    match C::all_finite_at(codec, words, bytes) {
        Finite::Yes => {},
        Finite::No => return Err(WeightSourceFault::NotFinite),
        Finite::Unsupported => return Err(WeightSourceFault::FinitenessUnknown),
    }
    proof {
        let at = (f as int, t as int);
        assert(attr_words(cells@) =~= seq![files@[f as int].listing()[t as int].elem_bytes]);
        assert(names_tensor(files@, source.tensors@[p as int].name@, at)) by {
            reveal(names_tensor);
        }
        lemma_place_of(files@, source.tensors@[p as int].name@, at);
        assert(source_tensor::<F, C>(files@, *source, p as int)) by {
            reveal(source_tensor);
        }
        lemma_all_finite::<F, C>(files@[f as int], *source, p as int, t as int);
        reveal(tensor_checked);
    }
    Ok((f, t))
}

/// Every element is finite when the whole array is.
proof fn lemma_all_finite<F: CheckpointFormat, C: CodecList>(
    file: CheckpointFile<F>,
    source: WeightSourceData,
    p: int,
    t: int,
)
    requires
        0 <= t < file.listing().len(),
        ({
            let (e, bytes) = (file.listing()[t], file.tensor_bytes(t));
            &&& e.shape == nats(source.tensors@[p].shape@) && bytes.len() == numel(e.shape)
                * e.elem_bytes
            &&& cells_finite(
                bytes,
                e.elem_bytes,
                |c: Seq<u8>|
                    C::decode_at(
                        C::index_of(source.codec.id@) as int,
                        attr_words(source.codec.attributes@),
                        0,
                        seq![c],
                    ),
            )
        }),
    ensures
        forall|k: int|
            0 <= k < elements(source.tensors@[p].shape@) ==> #[trigger] stored_element::<F, C>(
                file,
                source,
                t,
                k,
            ) is Finite,
{
    reveal(cells_finite);
    lemma_elements(source.tensors@[p].shape@);
    let (n, count) = (file.listing()[t].elem_bytes as int, elements(source.tensors@[p].shape@));
    lemma_div_multiples_vanish(count, n);
    vstd::arithmetic::mul::lemma_mul_is_commutative(count, n);
    assert forall|k: int| 0 <= k < count implies #[trigger] stored_element::<F, C>(
        file,
        source,
        t,
        k,
    ) is Finite by {
        let c = cell_at(file.tensor_bytes(t), n as nat, k);
        let read = |c: Seq<u8>|
            C::decode_at(
                C::index_of(source.codec.id@) as int,
                attr_words(source.codec.attributes@),
                0,
                seq![c],
            );
        assert(read(c) is Finite);
    }
}

// ---------------------------------------------------------------- The run's weights
/// The last source that names leaf `n`.
#[verifier::opaque]
spec fn source_index_of(sources: Seq<WeightSourceData>, n: GraphNodeId) -> Option<int>
    decreases sources.len(),
{
    if sources.len() == 0 {
        None
    } else if source_leaf(sources.last()) == n {
        Some(sources.len() - 1)
    } else {
        source_index_of(sources.drop_last(), n)
    }
}

/// What the source's tensors hold, one after another.
spec fn source_value<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
) -> Tensor {
    Seq::new(
        elements_of(source.tensors@) as nat,
        |e: int| source_element::<F, C>(files, source, e)->Finite_0,
    )
}

/// **The weights a run over these files has**: each source's leaf with its tensors' decoded
/// elements.
pub closed spec fn checkpoint_weights<F: CheckpointFormat, C: CodecList>(
    m: ModelData,
    files: Seq<CheckpointFile<F>>,
) -> IMap<GraphNodeId, Tensor> {
    IMap::new(
        |n: GraphNodeId| source_index_of(m.weights@, n) is Some,
        |n: GraphNodeId| source_value::<F, C>(files, m.weights@[source_index_of(m.weights@, n)->0]),
    )
}

/// Where sources name different leaves, a leaf's source is the one that names it.
proof fn lemma_source_index_of(sources: Seq<WeightSourceData>, i: int)
    requires
        0 <= i < sources.len(),
        forall|a: int, b: int|
            0 <= a < b < sources.len() ==> (#[trigger] sources[a]).node != (
            #[trigger] sources[b]).node,
    ensures
        source_index_of(sources, source_leaf(sources[i])) == Some(i),
    decreases sources.len(),
{
    reveal(source_index_of);
    if i < sources.len() - 1 {
        assert(sources[i].node != sources[sources.len() - 1].node);
        lemma_source_index_of(sources.drop_last(), i);
    }
}

/// The source that was found for a leaf names that leaf.
proof fn lemma_source_found(sources: Seq<WeightSourceData>, n: GraphNodeId)
    ensures
        source_index_of(sources, n) matches Some(i) ==> 0 <= i < sources.len() && source_leaf(
            sources[i],
        ) == n,
    decreases sources.len(),
{
    reveal(source_index_of);
    if sources.len() > 0 {
        lemma_source_found(sources.drop_last(), n);
    }
}

/// Every leaf that has a value in `checkpoint_weights` is a source's: the place of that source.
pub proof fn lemma_weight_source<F: CheckpointFormat, C: CodecList>(
    m: ModelData,
    files: Seq<CheckpointFile<F>>,
    n: GraphNodeId,
) -> (i: int)
    requires
        checkpoint_weights::<F, C>(m, files).contains_key(n),
    ensures
        0 <= i < m.weights@.len(),
        source_leaf(m.weights@[i]) == n,
{
    lemma_source_found(m.weights@, n);
    source_index_of(m.weights@, n)->0
}

/// Tensor `p` of a checked list is the one at `at[p]`, whole, with the shape that the source gives
/// it and the width that its codec reads.
proof fn lemma_listed<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
    p: int,
)
    requires
        list_checked::<F, C>(files, source, at),
        0 <= p < at.len(),
    ensures
        at.len() == source.tensors@.len(),
        at[p].0 < files.len() && at[p].1 < files[at[p].0 as int].listing().len(),
        place_of(files, source.tensors@[p].name@) == (at[p].0 as int, at[p].1 as int),
        ({
            let (file, t) = (files[at[p].0 as int], at[p].1 as int);
            &&& file.listing()[t].shape == nats(source.tensors@[p].shape@)
            &&& seq![file.listing()[t].elem_bytes] == C::cells_at(
                C::index_of(source.codec.id@) as int,
                attr_words(source.codec.attributes@),
            )
            &&& file.tensor_bytes(t).len() == elements(source.tensors@[p].shape@)
                * file.listing()[t].elem_bytes
            &&& forall|k: int|
                0 <= k < elements(source.tensors@[p].shape@) ==> #[trigger] stored_element::<F, C>(
                    file,
                    source,
                    t,
                    k,
                ) is Finite
        }),
{
    reveal(list_checked);
    assert(tensor_checked::<F, C>(files, source, p, at[p]));
    reveal(tensor_checked);
    lemma_elements(source.tensors@[p].shape@);
    lemma_place_of(files, source.tensors@[p].name@, (at[p].0 as int, at[p].1 as int));
    reveal(source_tensor);
    reveal(names_tensor);
}

/// Tensor `p` of a checked source without scales is the one at `at[p]`, whole, with the shape that
/// the source gives it and the width that its codec reads.
pub proof fn lemma_tensor_found<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
    p: int,
)
    requires
        source_checked::<F, C>(files, source, at),
        source.scales is None,
        0 <= p < at.len(),
    ensures
        at.len() == source.tensors@.len(),
        at[p].0 < files.len() && at[p].1 < files[at[p].0 as int].listing().len(),
        place_of(files, source.tensors@[p].name@) == (at[p].0 as int, at[p].1 as int),
        ({
            let (file, t) = (files[at[p].0 as int], at[p].1 as int);
            &&& file.listing()[t].shape == nats(source.tensors@[p].shape@)
            &&& seq![file.listing()[t].elem_bytes] == C::cells_at(
                C::index_of(source.codec.id@) as int,
                attr_words(source.codec.attributes@),
            )
            &&& file.tensor_bytes(t).len() == elements(source.tensors@[p].shape@)
                * file.listing()[t].elem_bytes
            &&& forall|k: int|
                0 <= k < elements(source.tensors@[p].shape@) ==> #[trigger] stored_element::<F, C>(
                    file,
                    source,
                    t,
                    k,
                ) is Finite
        }),
{
    reveal(source_checked);
    lemma_listed::<F, C>(files, source, at, p);
}

/// The number of elements of a matrix.
pub(crate) proof fn lemma_matrix(shape: Seq<u64>)
    requires
        shape.len() == 2,
    ensures
        numel(nats(shape)) == shape[0] as nat * shape[1] as nat,
{
    reveal_with_fuel(numel, 3);
    lemma_mul_basics(shape[0] as int);
}

/// The number of a code's scale is below the number of scales.
pub(crate) proof fn lemma_scale_at(source: WeightSourceData, s: WeightScalesData, p: int, k: int)
    requires
        scales_fit(source, s),
        0 <= p < source.tensors@.len(),
        0 <= k < elements(source.tensors@[p].shape@),
    ensures
        0 <= scale_at(source, s, p, k) < elements(s.tensors@[p].shape@),
{
    reveal(scales_fit);
    let (codes, scales) = (source.tensors@[p].shape@, s.tensors@[p].shape@);
    assert(blocks_fit(codes, scales, s));
    let (rows, cols) = (codes[0] as int, codes[1] as int);
    let (up, across) = (scales[0] as int, scales[1] as int);
    lemma_elements(codes);
    lemma_elements(scales);
    lemma_matrix(codes);
    lemma_matrix(scales);
    lemma_mul_basics(rows);
    lemma_mul_is_commutative(rows, cols);
    lemma_multiply_divide_lt(k, cols, rows);
    lemma_mod_bound(k, cols);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(k, cols);
    lemma_block_below(k / cols, rows as nat, s.block_rows as nat);
    lemma_block_below(k % cols, cols as nat, s.block_cols as nat);
    let (a, b) = (k / cols / s.block_rows as int, k % cols / s.block_cols as int);
    lemma_mul_inequality(a + 1, up, across);
    lemma_mul_is_distributive_add(across, a, 1);
    lemma_mul_is_commutative(across, a + 1);
    lemma_mul_is_commutative(across, a);
    lemma_mul_basics(across);
    vstd::arithmetic::mul::lemma_mul_nonnegative(a, across);
}

/// The place of a code's scale among those of the same tensor number (`scale_at`), executable.
pub fn scale_index(source: &WeightSourceData, s: &WeightScalesData, p: usize, k: u64) -> (r: u64)
    requires
        scales_fit(*source, *s),
        p < source.tensors@.len(),
        k < elements(source.tensors@[p as int].shape@),
        elements(s.tensors@[p as int].shape@) <= u64::MAX,
    ensures
        r == scale_at(*source, *s, p as int, k as int),
{
    assert(s.tensors@.len() == source.tensors@.len() && blocks_fit(
        source.tensors@[p as int].shape@,
        s.tensors@[p as int].shape@,
        *s,
    )) by {
        reveal(scales_fit);
    }
    let (codes, scales) = (&source.tensors[p].shape, &s.tensors[p].shape);
    let (cols, across) = (codes[1], scales[1]);
    proof {
        lemma_scale_at(*source, *s, p as int, k as int);
        lemma_elements(codes@);
        lemma_matrix(codes@);
        lemma_mul_basics(codes@[0] as int);
        let (i, j) = (k as int / cols as int, k as int % cols as int);
        lemma_mod_bound(k as int, cols as int);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(j, s.block_cols as int);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(k as int, cols as int);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(i, s.block_rows as int);
        vstd::arithmetic::mul::lemma_mul_nonnegative(i / s.block_rows as int, across as int);
    }
    let (i, j) = (k / cols, k % cols);
    i / s.block_rows * across + j / s.block_cols
}

/// The tensors of a checked source are in the files, none twice. Without scales there are as many
/// as the source names.
proof fn lemma_found<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
)
    requires
        source_checked::<F, C>(files, source, at),
    ensures
        at.len() >= source.tensors@.len() && (source.scales is None ==> at.len()
            == source.tensors@.len()),
        names_apart(source),
        tensors_found::<F, C>(files, source),
{
    reveal(source_checked);
    reveal(tensors_found);
    if let Some(s) = source.scales {
        reveal(pairs_checked);
        assert forall|p: int| 0 <= p < source.tensors@.len() implies #[trigger] pair_tensor::<F, C>(
            files,
            source,
            s,
            p,
        ) by {
            assert(pair_checked::<F, C>(files, source, s, p, at[p]));
            reveal(pair_checked);
        }
    } else {
        reveal(list_checked);
        assert forall|p: int| 0 <= p < source.tensors@.len() implies #[trigger] source_tensor::<
            F,
            C,
        >(files, source, p) by {
            assert(tensor_checked::<F, C>(files, source, p, at[p]));
            reveal(tensor_checked);
        }
    }
}

/// **Every element of a checked source's weight is a finite number.** Where the source has no
/// scales, element `e` is the element of the tensor that has it (`tensor_of`), at that tensor's
/// place.
pub proof fn lemma_element_found<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
    e: int,
)
    requires
        source_checked::<F, C>(files, source, at),
        0 <= e < elements_of(source.tensors@),
    ensures
        ({
            let (p, k) = tensor_of(source.tensors@, e);
            &&& 0 <= p < at.len() && 0 <= k < elements(source.tensors@[p].shape@) && e
                == elements_of(source.tensors@.take(p)) + k
            &&& source.scales is None ==> source_element::<F, C>(files, source, e)
                == stored_element::<F, C>(files[at[p].0 as int], source, at[p].1 as int, k)
            &&& source_element::<F, C>(files, source, e) is Finite
        }),
{
    lemma_tensor_at(source.tensors@, e);
    let (p, k) = tensor_of(source.tensors@, e);
    lemma_found::<F, C>(files, source, at);
    if let Some(s) = source.scales {
        assert(pair_checked::<F, C>(files, source, s, p, at[p])) by {
            reveal(source_checked);
            reveal(pairs_checked);
        }
        reveal(pair_checked);
    } else {
        lemma_tensor_found::<F, C>(files, source, at, p);
    }
}

/// Element `e` of `bytes`, with `width` bytes for each element, as the source's codec reads it.
// verus-lint: allow(bytes, no-new-open-spec): the meaning of one element of the bytes that a host buffer has
pub open spec fn array_element<C: CodecList>(
    source: WeightSourceData,
    bytes: Seq<u8>,
    width: nat,
    e: int,
) -> Scalar {
    C::decode_at(
        C::index_of(source.codec.id@) as int,
        attr_words(source.codec.attributes@),
        0,
        seq![cell_at(bytes, width, e)],
    )
}

/// The first `count` tensors, one after another, have `width` bytes for each of their elements.
proof fn lemma_joined_elements(
    tensors: Seq<CheckpointTensorData>,
    piece: spec_fn(int) -> Seq<u8>,
    width: nat,
    count: nat,
)
    requires
        count <= tensors.len(),
        forall|p: int|
            0 <= p < tensors.len() ==> (#[trigger] piece(p)).len() == elements(tensors[p].shape@)
                * width,
    ensures
        joined(count, piece).len() == elements_of(tensors.take(count as int)) * width,
    decreases count,
{
    let some = tensors.take(count as int);
    lemma_mul_basics(width as int);
    if count > 0 {
        let less = (count - 1) as nat;
        lemma_joined_elements(tensors, piece, width, less);
        assert(some.drop_last() =~= tensors.take(less as int));
        assert(some.last() == tensors[less as int]);
        assert(piece(less as int).len() == elements(tensors[less as int].shape@) * width);
        lemma_mul_is_distributive_add_other_way(
            width as int,
            elements_of(some.drop_last()),
            elements(some.last().shape@),
        );
    }
}

/// **Element `k` of tensor `p` stands in the joined bytes at the place that the elements before it
/// give.**
pub(crate) proof fn lemma_joined_element(
    tensors: Seq<CheckpointTensorData>,
    piece: spec_fn(int) -> Seq<u8>,
    width: nat,
    p: int,
    k: int,
)
    requires
        0 <= p < tensors.len(),
        0 <= k < elements(tensors[p].shape@),
        forall|q: int|
            0 <= q < tensors.len() ==> (#[trigger] piece(q)).len() == elements(tensors[q].shape@)
                * width,
    ensures
        ({
            let e = elements_of(tensors.take(p)) + k;
            &&& 0 <= e < elements_of(tensors) && joined(tensors.len(), piece).len() == elements_of(
                tensors,
            ) * width
            &&& cell_at(joined(tensors.len(), piece), width, e) == cell_at(piece(p), width, k)
        }),
{
    let before = elements_of(tensors.take(p));
    lemma_tensor_of(tensors, p, k);
    lemma_joined_elements(tensors, piece, width, tensors.len());
    assert(tensors.take(tensors.len() as int) =~= tensors);
    assert(piece(p).len() == elements(tensors[p].shape@) * width);
    lemma_joined_elements(tensors, piece, width, p as nat);
    lemma_joined_cell(tensors.len(), piece, elements(tensors[p].shape@) as nat, width, p, k);
    lemma_mul_is_distributive_add(width as int, before, k);
    lemma_mul_is_commutative(width as int, before);
}

/// **The joined bytes of a checked source without scales, read as one array, are the source's
/// elements.** Only here do the bytes of the tensors, their order and the number of the element
/// meet; a reader of the array sees one array.
pub proof fn lemma_source_stored<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
)
    requires
        source_checked::<F, C>(files, source, at),
        source.scales is None,
        at.len() > 0,
    ensures
        ({
            let (n, width) = (
                elements_of(source.tensors@),
                files[at[0].0 as int].listing()[at[0].1 as int].elem_bytes,
            );
            &&& stored(files, at).len() == n * width
            &&& forall|e: int|
                0 <= e < n ==> #[trigger] source_element::<F, C>(files, source, e)
                    == array_element::<C>(source, stored(files, at), width, e)
        }),
{
    let width = files[at[0].0 as int].listing()[at[0].1 as int].elem_bytes;
    let (tensors, piece) = (source.tensors@, stored_piece(files, at));
    lemma_tensor_found::<F, C>(files, source, at, 0);
    assert forall|p: int| 0 <= p < tensors.len() implies (#[trigger] piece(p)).len() == elements(
        tensors[p].shape@,
    ) * width by {
        lemma_tensor_found::<F, C>(files, source, at, p);
        assert(seq![files[at[p].0 as int].listing()[at[p].1 as int].elem_bytes][0] == seq![
            width,
        ][0]);
    }
    lemma_joined_elements(tensors, piece, width, tensors.len());
    assert(tensors.take(tensors.len() as int) =~= tensors);
    assert forall|e: int| 0 <= e < elements_of(tensors) implies #[trigger] source_element::<F, C>(
        files,
        source,
        e,
    ) == array_element::<C>(source, stored(files, at), width, e) by {
        let (p, k) = tensor_of(tensors, e);
        lemma_element_found::<F, C>(files, source, at, e);
        lemma_tensor_found::<F, C>(files, source, at, p);
        assert(seq![files[at[p].0 as int].listing()[at[p].1 as int].elem_bytes][0] == seq![
            width,
        ][0]);
        lemma_joined_element(tensors, piece, width, p, k);
        assert(cell_at(stored(files, at), width, e) == cell_at(
            files[at[p].0 as int].tensor_bytes(at[p].1 as int),
            width,
            k,
        ));
    }
}

/// The places of source `i` are a checked source's.
pub proof fn lemma_places_of<F: CheckpointFormat, C: CodecList>(
    m: ModelData,
    files: Seq<CheckpointFile<F>>,
    at: SourceTensorPlaces,
    i: int,
)
    requires
        weights_ok(m),
        all_sources_checked::<F, C>(m, files, at),
        0 <= i < m.weights@.len(),
    ensures
        at.len() == m.weights@.len(),
        source_checked::<F, C>(files, m.weights@[i], at.of(i)),
        at.of(i).len() > 0 && m.weights@[i].tensors@.len() > 0 && (m.weights@[i].scales is None
            ==> at.of(i).len() == m.weights@[i].tensors@.len()),
{
    reveal(all_sources_checked);
    reveal(weights_ok);
    assert(weight_source_ok(m.graph, m.weights@[i]));
    assert(source_checked::<F, C>(files, m.weights@[i], at.of(i)));
    lemma_found::<F, C>(files, m.weights@[i], at.of(i));
}

/// Source `i`'s leaf has the decoded elements of the tensors found for it.
pub proof fn lemma_source_checked<F: CheckpointFormat, C: CodecList>(
    m: ModelData,
    files: Seq<CheckpointFile<F>>,
    at: SourceTensorPlaces,
    i: int,
)
    requires
        weights_ok(m),
        all_sources_checked::<F, C>(m, files, at),
        0 <= i < m.weights@.len(),
    ensures
        checkpoint_weights::<F, C>(m, files).contains_key(source_leaf(m.weights@[i])),
        source_holds::<F, C>(
            files,
            m.weights@[i],
            checkpoint_weights::<F, C>(m, files)[source_leaf(m.weights@[i])],
        ),
{
    let (source, w) = (m.weights@[i], checkpoint_weights::<F, C>(m, files));
    lemma_places_of::<F, C>(m, files, at, i);
    assert(source_index_of(m.weights@, source_leaf(source)) == Some(i)) by {
        reveal(weights_ok);
        lemma_source_index_of(m.weights@, i);
    }
    let v = w[source_leaf(source)];
    lemma_elements_of_nonnegative(source.tensors@);
    assert forall|e: int| 0 <= e < v.len() implies source_element::<F, C>(files, source, e)
        == Scalar::Finite(#[trigger] v[e]) by {
        lemma_element_found::<F, C>(files, source, at.of(i), e);
    }
    lemma_found::<F, C>(files, source, at.of(i));
    reveal(source_holds);
}

/// **The run's weights are the checkpoint's**, once every source is checked.
pub proof fn lemma_weights_from_checkpoint<F: CheckpointFormat, C: CodecList>(
    m: ModelData,
    files: Seq<CheckpointFile<F>>,
    at: SourceTensorPlaces,
)
    requires
        weights_ok(m),
        all_sources_checked::<F, C>(m, files, at),
    ensures
        weights_from_checkpoint::<F, C>(m, files, checkpoint_weights::<F, C>(m, files)),
{
    reveal(weights_from_checkpoint);
    let w = checkpoint_weights::<F, C>(m, files);
    assert forall|i: int| 0 <= i < m.weights@.len() implies {
        &&& w.contains_key(source_leaf(#[trigger] m.weights@[i]))
        &&& source_holds::<F, C>(files, m.weights@[i], w[source_leaf(m.weights@[i])])
    } by {
        lemma_source_checked::<F, C>(m, files, at, i);
    }
}

} // verus!
#[cfg(test)]
pub mod tests;
