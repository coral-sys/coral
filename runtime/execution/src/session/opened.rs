//! **What a session checks before it loads anything.** The checkpoint files are the pinned ones and
//! have every weight that the model names (`check_weights`). Every entry fact of the load plan is
//! one of those weights, read as its file stores it (`check_entry`). No two of these facts are
//! about the same bytes, so putting one weight in place leaves the others unchanged.
//!
//! The bytes for the device are then taken from the checked files, one host buffer for each entry
//! fact. So no list of a plan builder decides which bytes belong where.
//!
//! At its end the load plan states each value that the plans' entries read and that no request
//! changes (`check_load_states`), so such a value has a source in every later record. What the
//! copies of the load plan state about integers holds for the zeros that they copy (`load_ints`).
//!
//! `check_leaf_lengths` checks that every value which the session gives to a step's leaves (a
//! request's row, and the step rule's values for its other leaves) has the length of its leaf.
//! `check_weight_limits` checks that no op reads a weight larger than it accepts.
//!
//! The run's weights, which are ghost, are those at the checked places
//! (`CheckedLoadPlan::weights`). Since the plan verifier matched the plan with the model, this
//! gives the theorem's premise about the checkpoint (`lemma_opened_weights`).
//!
//! This is one half of the proof that a device's weights are the checkpoint's. The other half
//! belongs to the runner: record 0 runs plan `CheckedLoadPlan::load`, and each buffer has its bytes
//! (`CheckedLoadPlan::image`) when that record starts (`loader::entry::entry_loaded`).
pub use fault::OpenFault;
pub use load_ints::LoadIntsCause;
pub use weight_limits::{LimitCause, LimitedInput};

mod images_sorted;
pub mod load_ints;
pub mod update_ints;
pub mod weight_limits;

use coral_runtime_runner::loader::entry::{check_entry, ArrayLayout};
use coral_runtime_runner::loader::check_weights;
use coral_plan_ir::each_part::CheckExecutor;
use coral_runtime_runner::loader::places::SourceTensorPlaces;
use images_sorted::runs_sorted;
use load_ints::check_load_ints;
#[cfg(verus_keep_ghost)]
use load_ints::load_ints_ok;
use coral_collections::pieces::BytePieces;
use coral_runtime_plugin::plugin::checkpoint::file::{CheckpointFile, StoredWeight};
use coral_plan_ir::data::{DeploymentData, FrameData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_dataflow::kept_whole::{check_load_states, lasting_x, off_host_x};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::codec::CodecList;
use coral_plan_ir::plugin::links::Links;
use coral_spec::serving::links::LeafDependence;
use coral_graph_ir::plugin::op::OpList;
use coral_plan_ir::refusal::Refusal;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::GraphNodeId;
use vstd::prelude::*;
use vstd::slice::slice_subrange;
#[cfg(verus_keep_ghost)]
use {
    images_sorted::{goes_before, lemma_next_run, lemma_runs_apart},
    super::checkpoint::{lemma_weights_loaded, weights_loaded},
    coral_runtime_plugin::plugin::checkpoint::served::Checkpoint,
    coral_runtime_runner::loader::entry::{
        entry_checked, fact_checked, weight_buffer_bytes, verbatim_tensor_places,
    },
    coral_runtime_runner::loader::{checkpoint_weights, all_sources_checked},
    coral_runtime_plugin::plugin::checkpoint::served::files_pinned,
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_dataflow::kept_whole::{lasting, load_states, off_host},
    coral_plan_ir::model::{codecs_match, model_matches},
    coral_plan_ir::place::tiles_apart,
    coral_graph_ir::data::{GraphData, reference_node_id},
    coral_plan_ir::data::{PlanData, asserts_den},
    coral_runtime_plugin::plugin::checkpoint::{file::pieces_are, nats},
    coral_spec::execution::plan_verifier::{Deployment, optimized_graph},
    coral_spec::model::graph::{StepId, ValueId},
    coral_spec::execution::memory::BufferId,
    coral_spec::execution::run::{Run, entry_of, startup_ints_ok},
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::input_value;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;

/// Why a checkpoint or a load plan was refused. It is a module of its own because Verus generates
/// undocumented accessors for variants with data, and only this module allows them.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use coral_runtime_runner::loader::entry::EntryFactRefusal;
    use super::{LimitCause, LoadIntsCause};
    use coral_runtime_runner::loader::CheckpointWeightsRefusal;
    use coral_graph_ir::ids::NodeIx;
    use vstd::prelude::*;

    verus! {

/// Why a checkpoint or a load plan was refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OpenFault {
    /// The files are not the pinned ones, or lack a weight of the model.
    Weights(CheckpointWeightsRefusal),
    /// The deployment has no plan with the load plan's index.
    NoLoadPlan,
    /// An entry fact of the load plan is not a weight as its file stores it: the index of the
    /// fact, and the reason.
    Entry(usize, EntryFactRefusal),
    /// Two entry facts of the load plan may be about the same bytes: their indices.
    Shared(usize, usize),
    /// Entry fact `fact` of plan `plan` is about a value that lasts from the load on, but the
    /// load plan does not state it.
    NotLoaded { plan: u64, fact: i64 },
    /// Entry fact `fact` of plan `plan`, which is not the load plan, is about such a value but
    /// has a cell in host memory.
    LastsOnHost { plan: usize, fact: usize },
    /// Unit `unit` of the load plan copies bytes and states an integer fact about them that
    /// does not follow from zeros (`load_ints`).
    LoadInts { unit: usize, cause: LoadIntsCause },
    /// The length of this client leaf is not the element count of the values that it is given
    /// (`check_leaf_lengths`).
    LeafLength(NodeIx),
    /// At an input that its op limits, a node reads a weight above the limit, or something that
    /// is no weight (`weight_limits::check_weight_limits`).
    Limit(LimitCause),
}

} // verus!
}

verus! {

/// What the checks found.
pub struct CheckedLoadPlan {
    /// The load plan.
    load: usize,
    /// For each weight row of the model, its files and tensors.
    weight_places: SourceTensorPlaces,
    /// The weight row and the layout of each entry fact of the load plan.
    found: Vec<(usize, ArrayLayout)>,
    /// The run's weights.
    weights: Ghost<IMap<GraphNodeId, Tensor>>,
}

/// Any two of the facts `found` have different buffers, on tiles of the frame `f` that are apart.
/// (A buffer without a tile is apart from itself, so the buffers are compared too.)
#[verifier::opaque]
pub open spec fn images_apart(f: FrameData, found: Seq<(usize, ArrayLayout)>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < found.len() ==> (#[trigger] found[i]).1.buffer != (
        #[trigger] found[j]).1.buffer && tiles_apart(
            f.den(),
            BufferId(found[i].1.buffer as nat),
            BufferId(found[j].1.buffer as nat),
        )
}

impl CheckedLoadPlan {
    /// The plan that was checked, which record 0 must run.
    pub closed spec fn plan(&self) -> nat {
        self.load as nat
    }

    /// The run's weights.
    pub closed spec fn weights(&self) -> IMap<GraphNodeId, Tensor> {
        self.weights@
    }

    /// For each weight row, its files and tensors.
    pub closed spec fn places(&self) -> SourceTensorPlaces {
        self.weight_places
    }

    /// The weight row and the layout of each entry fact.
    pub closed spec fn facts(&self) -> Seq<(usize, ArrayLayout)> {
        self.found@
    }

    /// **Every check passed** for model `m`, plan data `d` with load plan `load`, and files `k`
    /// pinned to `pins`; and the run's weights are those at the places found.
    #[verifier::opaque]
    pub open spec fn checked<F: CheckpointFormat, C: CodecList>(
        &self,
        m: ModelData,
        d: DeploymentData,
        load: int,
        k: Seq<CheckpointFile<F>>,
        pins: Seq<[u8; 32]>,
    ) -> bool {
        &&& files_pinned(k, pins)
        &&& all_sources_checked::<F, C>(m, k, self.places())
        &&& 0 <= load < d.plans@.len()
        &&& entry_checked::<F, C>(
            d.plans@[load].entry@,
            m,
            k,
            self.places(),
            d.policy.codecs@,
            self.facts(),
        )
        &&& images_apart(d.plans@[load].frame, self.facts())
        &&& load_states(d, load) && lasting_off_host(d, load) && load_ints_ok(d, load, self.facts())
        &&& self.plan() == load
        &&& self.weights() == checkpoint_weights::<F, C>(m, k)
    }

    /// The plan that was checked, which record 0 must run.
    pub fn load(&self) -> (p: usize)
        ensures
            p == self.plan(),
    {
        self.load
    }

    /// The run's weights, for the session that starts the run.
    pub fn run_weights(&self) -> (r: Ghost<IMap<GraphNodeId, Tensor>>)
        ensures
            r@ == self.weights(),
    {
        self.weights
    }

    /// How many buffers get the bytes of a weight: one for each entry fact.
    pub fn images(&self) -> (n: usize)
        ensures
            n == self.facts().len(),
    {
        self.found.len()
    }

    /// The host buffer of entry fact `i`, and the bytes of its weight (`weight_buffer_bytes`),
    /// which the buffer must hold before the load record. These are the bytes of its tensors in
    /// `files`, one after another; for a weight with scales, the codes and then the scales that the
    /// check of the fact made. The tensors' bytes are borrowed from the files.
    ///
    /// The caller passes the files that were checked and their digests (`checked`): in other files
    /// the same places hold other bytes. `None`: there is no such fact, there is no such place in
    /// `files`, or the digest of a file is not the one in `pins`.
    pub fn image<'f, F: CheckpointFormat>(
        &self,
        files: &'f [CheckpointFile<F>],
        pins: &[[u8; 32]],
        i: usize,
    ) -> (r: Option<(u64, StoredWeight<'f>)>)
        ensures
            r matches Some(x) ==> i < self.facts().len() && x.0 == self.facts()[i as int].1.buffer
                && ({
                let (at, l) = (
                    self.places().of(self.facts()[i as int].0 as int),
                    self.facts()[i as int].1,
                );
                x.1@ == weight_buffer_bytes(files@, at, l) && pieces_are(
                    x.1.pieces(),
                    files@,
                    pins@,
                    verbatim_tensor_places(at, l),
                )
            }),
    {
        if i >= self.found.len() {
            return None;
        }
        let (row, l) = &self.found[i];
        if *row >= self.weight_places.count() {
            return None;
        }
        let at = self.weight_places.list(*row);
        let bytes = match &l.scales {
            None => StoredWeight::of(files, pins, at)?,
            Some(x) => {
                let codes = slice_subrange(at, 0, at.len() / 2);
                assert(codes@ =~= verbatim_tensor_places(at@, *l));
                let mut made: Vec<u8> = Vec::with_capacity(x.bytes.len());
                BytePieces::one(x.bytes.as_slice()).append_to(&mut made);
                assert(made@ =~= x.bytes@);
                StoredWeight::with_made(files, pins, codes, made)?
            },
        };
        Some((l.buffer, bytes))
    }

    /// The host buffer of each entry fact.
    pub fn buffers(&self) -> (r: Vec<u64>)
        ensures
            r@ == self.facts().map_values(|x: (usize, ArrayLayout)| x.1.buffer),
    {
        let mut r: Vec<u64> = Vec::with_capacity(self.found.len());
        let mut i: usize = 0;
        while i < self.found.len()
            invariant
                i <= self.found@.len(),
                r@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] r@[k] == self.found@[k].1.buffer,
            decreases self.found@.len() - i,
        {
            r.push(self.found[i].1.buffer);
            i += 1;
        }
        assert(r@ =~= self.facts().map_values(|x: (usize, ArrayLayout)| x.1.buffer));
        r
    }

    /// **The bytes that the buffer of each entry fact holds before the load record**: the fact's
    /// host buffer, with the bytes of its weight in `files`. `None`: as for `image`.
    pub fn host_bytes<'f, F: CheckpointFormat>(
        &self,
        files: &'f [CheckpointFile<F>],
        pins: &[[u8; 32]],
    ) -> (r: Option<Vec<(u64, StoredWeight<'f>)>>)
        ensures
            r matches Some(v) ==> v@.len() == self.facts().len() && forall|i: int|
                0 <= i < v@.len() ==> {
                    let (at, l) = (self.places().of(self.facts()[i].0 as int), self.facts()[i].1);
                    #[trigger] v@[i].0 == l.buffer && v@[i].1@ == weight_buffer_bytes(files@, at, l)
                        && pieces_are(
                        v@[i].1.pieces(),
                        files@,
                        pins@,
                        verbatim_tensor_places(at, l),
                    )
                },
    {
        let mut v: Vec<(u64, StoredWeight<'f>)> = Vec::with_capacity(self.found.len());
        let mut i: usize = 0;
        while i < self.found.len()
            invariant
                i <= self.found@.len(),
                v@.len() == i,
                forall|k: int|
                    0 <= k < i ==> {
                        let (at, l) = (
                            self.places().of(self.facts()[k].0 as int),
                            self.facts()[k].1,
                        );
                        #[trigger] v@[k].0 == l.buffer && v@[k].1@ == weight_buffer_bytes(
                            files@,
                            at,
                            l,
                        ) && pieces_are(
                            v@[k].1.pieces(),
                            files@,
                            pins@,
                            verbatim_tensor_places(at, l),
                        )
                    },
            decreases self.found@.len() - i,
        {
            v.push(self.image(files, pins, i)?);
            i += 1;
        }
        Some(v)
    }
}

/// Decides `images_apart`, by comparing each fact with the next one in the order of their buffers
/// (`images_sorted`). A refusal names two facts.
fn check_images(f: &FrameData, found: &[(usize, ArrayLayout)]) -> (r: Result<(), OpenFault>)
    ensures
        r is Ok ==> images_apart(*f, found@),
{
    if found.len() < 2 {
        proof {
            reveal(images_apart);
        }
        return Ok(());
    }
    let runs = runs_sorted(f, found)?;
    let mut j: usize = 1;
    while j < runs.len()
        invariant
            1 <= j <= runs@.len(),
            forall|a: int, b: int|
                0 <= a < b < j ==> goes_before(#[trigger] runs@[a], #[trigger] runs@[b]),
        decreases runs@.len() - j,
    {
        let (x, y) = (&runs[j - 1], &runs[j]);
        let other = x.buffer < y.buffer;
        let ends = x.first <= y.first && x.count <= y.first - x.first;
        if !(x.alloc < y.alloc || (x.alloc == y.alloc && ends && (x.first < y.first || x.count
            < y.count || other))) {
            return Err(
                if x.fact < y.fact {
                    OpenFault::Shared(x.fact, y.fact)
                } else {
                    OpenFault::Shared(y.fact, x.fact)
                },
            );
        }
        proof {
            reveal(goes_before);
            lemma_next_run(runs@, j as int);
        }
        j += 1;
    }
    proof {
        lemma_runs_apart(*f, found@, runs@);
    }
    Ok(())
}

/// **Outside the load plan, a value that lasts from the load on is read only from devices**: no
/// cell of such an entry fact lies in host memory. Host memory has a weight only as its file, which
/// the load plan reads, so such a cell would have no source.
#[verifier::opaque]
pub open spec fn lasting_off_host(d: DeploymentData, load: int) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && q != load && 0 <= x < d.plans@[q].entry@.len() && lasting(
            d.den(),
            (#[trigger] d.plans@[q].entry@[x]).den(),
        ) ==> off_host(d, q, d.plans@[q].entry@[x])
}

/// Decides `lasting_off_host`. A refusal names the plan and the fact.
fn check_lasting_off_host(d: &DeploymentData, load: usize) -> (r: Result<(), OpenFault>)
    ensures
        r is Ok ==> lasting_off_host(*d, load as int),
{
    let mut steps: u64 = 0;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|p: int, x: int|
                0 <= p < q && p != load && 0 <= x < d.plans@[p].entry@.len() && lasting(
                    d.den(),
                    (#[trigger] d.plans@[p].entry@[x]).den(),
                ) ==> off_host(*d, p, d.plans@[p].entry@[x]),
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        let mut x: usize = 0;
        while q != load && x < es.len()
            invariant
                q < d.plans@.len(),
                *es == d.plans@[q as int].entry,
                x <= es@.len(),
                forall|y: int|
                    0 <= y < x && lasting(d.den(), (#[trigger] d.plans@[q as int].entry@[y]).den())
                        ==> off_host(*d, q as int, d.plans@[q as int].entry@[y]),
            decreases es@.len() - x,
        {
            if lasting_x(d, &es[x], &mut steps) && !off_host_x(d, q, &es[x], &mut steps) {
                return Err(OpenFault::LastsOnHost { plan: q, fact: x });
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(lasting_off_host);
    }
    Ok(())
}

/// The fact that the load plan does not state, from the refusal of `check_load_states`: the plan at
/// its site, and the fact as the first of its values.
fn not_loaded(e: &Refusal) -> OpenFault {
    match e {
        Refusal::Failed { site, values, .. } => OpenFault::NotLoaded {
            plan: site.plan.unwrap_or(u64::MAX),
            fact: if values.is_empty() {
                -1
            } else {
                values[0]
            },
        },
        _ => OpenFault::NotLoaded { plan: u64::MAX, fact: -1 },
    }
}

/// **The checks of a session at startup.** The files match their pins, and each weight of the model
/// is in them. Each entry fact of plan `load` is a weight, and no two of them share bytes. Plan
/// `load` states every value of the plans' entry facts that lasts from the load on (`load_states`),
/// and no other plan reads such a value from host memory (`lasting_off_host`). What the copies of
/// plan `load` state about integers holds (`load_ints_ok`).
///
/// The files are borrowed, and none of their bytes are copied. `hands` look at the weights'
/// elements, source by source. `F` and `C` are the server's file format and its linked number
/// formats.
pub fn check_startup<'a, F: CheckpointFormat, C: CodecList + 'a, H: CheckExecutor<'a>>(
    m: &'a ModelData,
    d: &DeploymentData,
    load: usize,
    files: &[CheckpointFile<F>],
    pins: &[[u8; 32]],
    hands: &H,
) -> (r: Result<CheckedLoadPlan, OpenFault>)
    requires
        input_bounds_ok(*d),
    ensures
        r matches Ok(o) ==> o.checked::<F, C>(*m, *d, load as int, files@, pins@),
{
    if load >= d.plans.len() {
        return Err(OpenFault::NoLoadPlan);
    }
    let at = match check_weights::<F, C, H>(m, files, pins, hands) {
        Ok(at) => at,
        Err(e) => return Err(OpenFault::Weights(e)),
    };
    let found = match check_entry::<F, C>(
        d.plans[load].entry.as_slice(),
        m,
        files,
        &at,
        d.policy.codecs.as_slice(),
    ) {
        Ok(found) => found,
        Err((i, e)) => return Err(OpenFault::Entry(i, e)),
    };
    check_images(&d.plans[load].frame, found.as_slice())?;
    check_lasting_off_host(d, load)?;
    if let Err((unit, cause)) = check_load_ints(d, load, found.as_slice()) {
        return Err(OpenFault::LoadInts { unit, cause });
    }
    let mut steps: u64 = 0;
    if let Err(e) = check_load_states(d, load, &mut steps) {
        return Err(not_loaded(&e));
    }
    let o = CheckedLoadPlan {
        load,
        weights: Ghost(checkpoint_weights::<F, C>(*m, files@)),
        weight_places: at,
        found,
    };
    proof {
        reveal(CheckedLoadPlan::checked);
    }
    Ok(o)
}

/// The shape of the values that each client leaf is given.
pub type LeafShapes = spec_fn(GraphNodeId) -> Seq<nat>;

/// What the session gives the client leaves of a step of `rule`: at the rule's input node a row of
/// the shape `token_shape`, and at any other leaf the rule's own value.
// verus-lint: allow(no-new-open-spec): one case for each source of a leaf's value
pub open spec fn leaf_shapes<O: OpList, R: StepRule<O>>(
    rule: R,
    token_shape: Seq<nat>,
) -> LeafShapes {
    let l = R::links(rule.words());
    |n: GraphNodeId|
        if n == l.input_node {
            token_shape
        } else {
            rule.leaf_shape(n, l.marks(n, LeafDependence::ByPlace))
        }
}

/// **Every client leaf that the links `l` name has, at every step, as many elements as the values
/// that it is given**, whose shapes are `shape`. These are the input leaf and each leaf to which
/// the rule gives a value. The same holds for the leaf of each kind of auxiliary input, with the
/// dimensions of its kind.
// verus-lint: allow(no-new-open-spec): the check's one fact, which the lemmas about a leaf's value read as stated
#[verifier::opaque]
pub open spec fn leaves_fit(d: Deployment, l: LinksV, shape: LeafShapes) -> bool {
    let named = |n: GraphNodeId| n == l.input_node || l.names(n);
    &&& forall|id: ValueId|
        named(id.node) ==> #[trigger] (optimized_graph(d).lens)(id) == numel(shape(id.node))
    &&& forall|k: int| 0 <= k < l.aux_input_kinds.len() ==> #[trigger] value_fits(d, l, k)
}

/// The leaf of kind `k` has, at every step, as many elements as a value of that kind.
// verus-lint: allow(no-new-open-spec): the clause of leaves_fit
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn value_fits(d: Deployment, l: LinksV, k: int) -> bool {
    forall|id: ValueId|
        id.node == l.aux_input_kinds[k].leaf ==> #[trigger] (optimized_graph(d).lens)(id) == numel(
            l.aux_input_kinds[k].shape,
        )
}

/// `leaves_fit` for the input leaf: a row of the shape `shape`, from a client or for a chosen
/// token, fills the leaf.
// verus-lint: allow(no-new-open-spec): a premise of the request rows' lemmas, which callers read as stated
#[verifier::opaque]
pub open spec fn rows_fit_leaf(d: Deployment, l: LinksV, shape: Seq<nat>) -> bool {
    forall|s: StepId| (optimized_graph(d).lens)(#[trigger] input_value(l, s)) == numel(shape)
}

/// `rows_fit_leaf` is the case of `leaves_fit` for the input leaf.
pub proof fn lemma_rows_fit(d: Deployment, l: LinksV, shape: LeafShapes)
    requires
        leaves_fit(d, l, shape),
    ensures
        rows_fit_leaf(d, l, shape(l.input_node)),
{
    reveal(leaves_fit);
    reveal(rows_fit_leaf);
}

/// The number of elements of a tensor with dimensions `shape`, if it fits in a machine word.
fn count_of(shape: &[u64]) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == numel(nats(shape@)),
{
    let mut n: u64 = 1;
    let mut i: usize = 0;
    assert(nats(shape@.take(0)) =~= Seq::<nat>::empty());
    while i < shape.len()
        invariant
            i <= shape@.len(),
            n == numel(nats(shape@.take(i as int))),
        decreases shape@.len() - i,
    {
        proof {
            let next = nats(shape@.take(i + 1));
            assert(next.drop_last() =~= nats(shape@.take(i as int)));
            assert(next.last() == shape@[i as int] as nat);
        }
        n = n.checked_mul(shape[i])?;
        i += 1;
    }
    assert(shape@.take(i as int) =~= shape@);
    Some(n)
}

/// Whether leaf `n` has as many elements in the plan's graph as a value with dimensions `shape`.
fn fills(d: &DeploymentData, n: NodeIx, shape: &[u64]) -> (b: bool)
    ensures
        b ==> forall|id: ValueId|
            id.node == reference_node_id(n.0) ==> #[trigger] (optimized_graph(d.den()).lens)(id)
                == numel(nats(shape@)),
{
    if n.0 >= d.reference_graph.lens.len() as u64 || count_of(shape) != Some(
        d.reference_graph.lens[n.0 as usize],
    ) {
        return false;
    }
    proof {
        reveal(DeploymentData::den);
        reveal(GraphData::den);
        lemma_derive_fields(d.den().reference_graph, d.den().cert);
    }
    true
}

/// Entry `k` of the links' leaves has, at every step, as many elements as the rule's value under
/// that entry's mark.
spec fn entry_fits<O: OpList, R: StepRule<O>>(d: Deployment, rule: R, l: LinksV, k: int) -> bool {
    let (n, mark) = l.leaves[k];
    forall|id: ValueId|
        id.node == n ==> #[trigger] (optimized_graph(d).lens)(id) == numel(
            rule.leaf_shape(n, mark is ByPlace),
        )
}

/// If the input leaf and every entry of the links' leaves fit, so does every leaf that the links
/// name. A leaf is by place if some entry says so, and then the check of that entry was about the
/// same shape.
proof fn lemma_entries_fit<O: OpList, R: StepRule<O>>(d: Deployment, rule: R, token_shape: Seq<nat>)
    requires
        forall|id: ValueId|
            id.node == R::links(rule.words()).input_node ==> #[trigger] (optimized_graph(d).lens)(
                id,
            ) == numel(token_shape),
        forall|k: int|
            0 <= k < R::links(rule.words()).leaves.len() ==> entry_fits::<O, R>(
                d,
                rule,
                R::links(rule.words()),
                k,
            ),
        forall|k: int|
            0 <= k < R::links(rule.words()).aux_input_kinds.len() ==> #[trigger] value_fits(
                d,
                R::links(rule.words()),
                k,
            ),
    ensures
        leaves_fit(d, R::links(rule.words()), leaf_shapes::<O, R>(rule, token_shape)),
{
    let l = R::links(rule.words());
    let of = leaf_shapes::<O, R>(rule, token_shape);
    reveal(leaves_fit);
    assert forall|id: ValueId| id.node == l.input_node || l.names(id.node) implies #[trigger] (
    optimized_graph(d).lens)(id) == numel(of(id.node)) by {
        let n = id.node;
        if n != l.input_node {
            reveal(LinksV::names);
            let k = if l.marks(n, LeafDependence::ByPlace) {
                choose|k: int|
                    0 <= k < l.leaves.len() && l.leaves[k] == (n, LeafDependence::ByPlace)
            } else {
                choose|k: int| 0 <= k < l.leaves.len() && (#[trigger] l.leaves[k]).0 == n
            };
            assert(l.leaves.contains(l.leaves[k]));
            assert(entry_fits::<O, R>(d, rule, l, k));
        }
    }
}

/// The links name the leaf of each of their entries.
proof fn lemma_entry_named(l: LinksV, k: int)
    requires
        0 <= k < l.leaves.len(),
    ensures
        l.names(l.leaves[k].0),
{
    reveal(LinksV::names);
}

/// **Checks that every client leaf is as long as the values that it is given** (`leaves_fit`): the
/// input leaf fits one row of the shape `token_shape`, and every leaf that the rule's links name
/// fits the rule's value. `Err` names the first leaf that does not fit.
pub fn check_leaf_lengths<O: OpList, R: StepRule<O>>(
    d: &DeploymentData,
    rule: &R,
    l: &Links,
    token_shape: &[u64],
) -> (r: Result<(), OpenFault>)
    requires
        l@ == R::links(rule.words()),
    ensures
        r is Ok ==> leaves_fit(d.den(), l@, leaf_shapes::<O, R>(*rule, nats(token_shape@))),
{
    if !fills(d, l.input_node, token_shape) {
        return Err(OpenFault::LeafLength(l.input_node));
    }
    let mut i: usize = 0;
    while i < l.leaves.len()
        invariant
            i <= l.leaves@.len(),
            l@ == R::links(rule.words()),
            forall|k: int| 0 <= k < i ==> entry_fits::<O, R>(d.den(), *rule, l@, k),
        decreases l.leaves@.len() - i,
    {
        let x = l.leaves[i];
        proof {
            lemma_entry_named(l@, i as int);
        }
        let shape = rule.leaf_shape_exec(x.node, matches!(x.mark, LeafDependence::ByPlace));
        if !fills(d, x.node, shape.as_slice()) {
            return Err(OpenFault::LeafLength(x.node));
        }
        i += 1;
    }
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len(),
            forall|j: int| 0 <= j < k ==> #[trigger] value_fits(d.den(), l@, j),
        decreases l.aux_input_kinds@.len() - k,
    {
        let b = &l.aux_input_kinds[k];
        if !fills(d, b.leaf, b.shape.as_slice()) {
            return Err(OpenFault::LeafLength(b.leaf));
        }
        assert(value_fits(d.den(), l@, k as int)) by {
            assert(l@.aux_input_kinds[k as int] == b@ && b@.shape =~= nats(b.shape@));
        }
        k += 1;
    }
    proof {
        lemma_entries_fit::<O, R>(d.den(), *rule, nats(token_shape@));
    }
    Ok(())
}

/// **The theorem's premise about the checkpoint, from the startup checks**: a run over a plan that
/// the verifier matched with the model has the checkpoint's weights if it starts with the weights
/// that the checks gave.
pub proof fn lemma_opened_weights<F: CheckpointFormat, C: CodecList>(
    o: CheckedLoadPlan,
    m: ModelData,
    d: DeploymentData,
    load: int,
    r: Run,
    k: Checkpoint<F>,
)
    requires
        model_matches(m, d),
        k.model == m,
        o.checked::<F, C>(m, d, load, k.files, k.pins),
        r.weights == o.weights(),
    ensures
        weights_loaded::<F, C>(d.den(), r, k),
{
    reveal(CheckedLoadPlan::checked);
    reveal(codecs_match);
    reveal(DeploymentData::den);
    lemma_weights_loaded::<F, C>(d.den(), r, k, o.places());
}

/// If the run has a first record, all entry facts of its plan state stored values, so there is no
/// integer fact to meet. The startup check shows this for the load plan (`lemma_startup_ints`), and
/// the session shows that record 0 runs that plan.
#[verifier::opaque]
pub open spec fn first_entry_stored(d: Deployment, r: Run) -> bool {
    r.invocations.len() > 0 ==> forall|x: int|
        0 <= x < entry_of(d, r, 0).len() ==> (#[trigger] entry_of(d, r, 0)[x]) is Stores
}

/// A first record whose entry facts are all stored values meets `startup_ints_ok`, since no integer
/// fact is left to show.
pub proof fn lemma_first_entry_stored(d: Deployment, r: Run)
    requires
        first_entry_stored(d, r),
    ensures
        startup_ints_ok(d, r),
{
    reveal(first_entry_stored);
}

/// **The load record has no integer fact to meet at its start** (`startup_ints_ok`): every entry
/// fact of the checked plan is a weight, so if the run's first record runs that plan, none of its
/// entry facts is about an integer.
pub proof fn lemma_startup_ints<F: CheckpointFormat, C: CodecList>(
    o: CheckedLoadPlan,
    m: ModelData,
    d: DeploymentData,
    load: int,
    k: Seq<CheckpointFile<F>>,
    pins: Seq<[u8; 32]>,
    r: Run,
)
    requires
        o.checked::<F, C>(m, d, load, k, pins),
        r.invocations.len() > 0 ==> r.invocations[0].plan == o.plan(),
    ensures
        first_entry_stored(d.den(), r),
        startup_ints_ok(d.den(), r),
{
    reveal(CheckedLoadPlan::checked);
    reveal(entry_checked);
    reveal(first_entry_stored);
    if r.invocations.len() > 0 {
        let entry = d.plans@[load].entry@;
        assert(entry_of(d.den(), r, 0) =~= asserts_den(entry)) by {
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
        assert forall|x: int| 0 <= x < entry.len() implies (#[trigger] entry_of(
            d.den(),
            r,
            0,
        )[x]) is Stores by {
            reveal(fact_checked);
            let f = o.facts()[x];
            assert(fact_checked::<F, C>(
                entry[x],
                m,
                k,
                o.places(),
                d.policy.codecs@,
                (f.0 as int, f.1),
            ));
        }
    }
}

} // verus!
#[cfg(test)]
mod tests;
