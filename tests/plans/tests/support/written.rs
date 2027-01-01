//! A plan opened for its writer's theorem (`written::block::open_written`), as a session opens it,
//! and why one is not, in words. Test code, for each test target that asks it of a model's plans.
#![allow(dead_code, reason = "each test target uses part of the support")]
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_execution::session::opened_plans::left::places_and_left;
use coral_runtime_execution::session::opened_plans::{open_params, buffer_part::buffer_part_param_of};
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::served_list::{cells_of_stores, named_of, tables_of};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::kept_block::kept::BlockColumns;
use coral_runtime_table_checks::staged_facts::FactCause;
use coral_runtime_table_checks::staged_facts::kept_block::step::{BlockBuilder, BlockBuilderFault};
use coral_runtime_table_checks::staged_facts::opened::{open_plan, OpenedPlan};
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::record_leaves::leaf_places;
use coral_runtime_table_checks::staged_facts::record_open_stores::open_stores;
use coral_runtime_table_checks::staged_facts::record_params::{InvocationParams, ParamNames};
use coral_runtime_table_checks::staged_facts::record_states::CellBuffers;
use coral_runtime_table_checks::staged_facts::record_uploads::{
    open_uploads, BlockUpload, BlockUploads, UploadFault,
};
use coral_runtime_table_checks::staged_facts::record_writer::{open_block_writer, PlanBlockWriter};
use coral_runtime_table_checks::staged_facts::written::block::{
    open_written, BlockProofFault, PlanBlockProof,
};
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_test_plans::libraries::LmLibrary;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, LinearData, VarData};
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::list;
use coral_plan_ir::plugin::codec::CodecList;
use coral_plan_ir::plugin::library::formats;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_units::key_plans::check_key_forms;
use coral_plan_dataflow::stores::KeepsStores;
use coral_test_plans::read::{ReadPlan, ReadPlans};
use coral_spec::serving::links::LeafDependence;
use std::fmt::Debug;
use vstd::prelude::Ghost;

/// The codecs of a server with the common library.
pub type Codecs = list![Bf16, F32, I32, I64, U32];

/// The plans that serve, by their place.
pub fn serving(p: &ReadPlans) -> Vec<usize> {
    let served = |(i, o): (usize, &ReadPlan)| matches!(o.role, PlanRole::Serving(_)).then_some(i);
    p.plans.iter().enumerate().filter_map(served).collect()
}

/// What a server finds of the whole deployment once, before it opens the plans one by one. Over the
/// 40 plans of Gemma 3 27B with pictures it is dear, so who asks many plans makes it once.
pub struct OfAllPlans {
    keys: KeyParts,
    cells: CellBuffers,
    buffer_part: Option<u64>,
}

/// [`OfAllPlans`] of `d`, for a server with library `L`.
///
/// # Errors
/// What refused the deployment.
pub fn of_all_plans<L: SessionLibrary>(d: &DeploymentData) -> Result<OfAllPlans, String> {
    let text = |e: &dyn Debug| format!("the deployment: {e:?}");
    let (names, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).map_err(|e| text(&e))?;
    let keys = check_key_forms(d, &names, &t, &mut 0)
        .map_err(|e| text(&e))?
        .parts;
    Ok(OfAllPlans {
        cells: cells_of_stores::<<L as SessionLibrary>::Kinds>(d, &keys),
        buffer_part: buffer_part_param_of(d).map_err(|e| text(&e))?,
        keys,
    })
}

/// In how many of the library's own stores plan `q` keeps states, as verified startup counts them.
/// A plan with states in two is refused ([`places_by`]), since the request slots have the units of
/// one.
///
/// # Errors
/// What refused the plan before that.
pub fn state_stores<L: SessionLibrary>(d: &DeploymentData, q: usize) -> Result<usize, String> {
    let text = |e: &dyn Debug| format!("plan {q}: {e:?}");
    let (names, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).map_err(|e| text(&e))?;
    let keys = check_key_forms(d, &names, &t, &mut 0)
        .map_err(|e| text(&e))?
        .parts;
    Ok(tables_of::<<L as SessionLibrary>::Kinds>(d, &keys, q)
        .iter()
        .flatten()
        .count())
}

/// Plan `q` of `d`, by verified startup's own steps: its places with the tables of its stores, its
/// parameters, its entry facts, its writer and its uploads; and then its writer's theorem.
///
/// # Errors
/// What refused the plan before the theorem was asked.
pub fn opened(
    d: &DeploymentData,
    q: usize,
) -> Result<(PlanBlockWriter, Result<PlanBlockProof, BlockProofFault>), String> {
    opened_by::<LmLibrary, Codecs>(d, q)
}

/// `opened`, for a server with library `L`, whose codecs are `C`. A plan with a fact that no law
/// gives gets no theorem here, and the fault names that fact. A server takes such a plan and
/// evaluates the fact on every block; the plans that are asked here are to have none.
///
/// # Errors
/// What refused the plan before the theorem was asked.
pub fn opened_by<L: SessionLibrary, C: CodecList>(
    d: &DeploymentData,
    q: usize,
) -> Result<(PlanBlockWriter, Result<PlanBlockProof, BlockProofFault>), String> {
    placed_by::<L, C>(d, q).map(|(_, _, writer, r)| (writer, r))
}

/// How many facts of plan `q` no law gives, so that a server evaluates each on every block of it.
///
/// # Errors
/// What refuses the plan, its theorem among it.
pub fn asked_by<L: SessionLibrary, C: CodecList>(
    d: &DeploymentData,
    q: usize,
) -> Result<usize, String> {
    let (.., r) = theorem_by::<L, C>(d, q, &of_all_plans::<L>(d)?)?;
    r.map(|(w, _)| w.asked.len()).map_err(|e| told(d, q, &e))
}

/// The leaves of which the deployment's decode rule says that they are the steps' places: a token
/// rule says it of each that its links mark by place.
fn place_leaves(d: &DeploymentData) -> Vec<NodeIx> {
    let links = token_links_exec(&d.policy.decode[0].attributes);
    links
        .leaves
        .iter()
        .filter(|l| matches!(l.mark, LeafDependence::ByPlace))
        .map(|l| l.node)
        .collect()
}

/// `opened_by`, with the plan's places and parameters.
///
/// # Errors
/// What refused the plan before the theorem was asked.
pub fn placed_by<L: SessionLibrary, C: CodecList>(
    d: &DeploymentData,
    q: usize,
) -> Result<Placed, String> {
    let (places, params, writer, r) = theorem_by::<L, C>(d, q, &of_all_plans::<L>(d)?)?;
    Ok((places, params, writer, r.and_then(by_laws_alone)))
}

/// The theorem, if it leaves no fact to be worked out on every block; else the first such fact.
pub fn by_laws_alone(
    (w, units): (PlanBlockProof, Vec<usize>),
) -> Result<PlanBlockProof, BlockProofFault> {
    match w.asked.first() {
        Some(&(x, fact)) => Err(BlockProofFault::Upload(UploadFault {
            unit: units[x],
            fact,
            cause: FactCause::NotProved,
        })),
        None => Ok(w),
    }
}

/// A plan as a server opens it: its writer, its uploads, its parameters, and what verified startup
/// keeps of it, with the facts that are asked of each block.
pub struct Whole {
    pub writer: PlanBlockWriter,
    pub list: Vec<BlockUpload>,
    pub params: InvocationParams,
    pub places: InvocationPlaces,
    pub plan: Result<PlanBlockProof, BlockProofFault>,
}

/// `opened_by`, with all that it finds. A plan with facts that no law gives is opened.
///
/// # Errors
/// What refused the plan before the theorem was asked.
pub fn opened_whole<L: SessionLibrary, C: CodecList>(
    d: &DeploymentData,
    q: usize,
) -> Result<Whole, String> {
    let (places, params, writer, r) = theorem_by::<L, C>(d, q, &of_all_plans::<L>(d)?)?;
    let list = open_uploads(d, q, &places, &mut CopyChains::of_plan(d, q), &mut 0)
        .map_err(|e| format!("plan {q}: {e:?}"))?;
    Ok(Whole {
        writer,
        list,
        params,
        places,
        plan: r.map(|(w, _)| w),
    })
}

/// What verified startup has of a plan when it asks for its writer.
struct AtWriter<'a> {
    places: &'a InvocationPlaces,
    facts: &'a OpenedPlan,
    entry: &'a [AssertData],
    names: (&'a ParamNames, usize, &'a [NodeIx]),
    leaves: &'a [(u64, usize)],
    uploads: &'a BlockUploads<'a>,
}

/// Plan `q`'s writer and its uploads, and what `ask` says of them as a server asks it.
fn at_writer<C: CodecList, R>(
    d: &DeploymentData,
    q: usize,
    (places, params): (&InvocationPlaces, &InvocationParams),
    ask: impl FnOnce(&mut PlanBlockWriter, &AtWriter<'_>) -> R,
) -> Result<(PlanBlockWriter, Vec<BlockUpload>, R), String> {
    let text = |e: &dyn Debug| format!("plan {q}: {e:?}");
    let entry = &d.plans[q].entry;
    let codecs = formats::<(), C>(d).ok_or("a codec without a format")?;
    let facts =
        open_plan(entry, &d.reference_graph, &codecs, Ghost::assume_new()).map_err(|x| text(&x))?;
    let mut writer = open_block_writer(d, q, places, &facts).map_err(|e| text(&e))?;
    let list =
        open_uploads(d, q, places, &mut CopyChains::of_plan(d, q), &mut 0).map_err(|e| text(&e))?;
    let tied = place_leaves(d);
    let said = ask(
        &mut writer,
        &AtWriter {
            places,
            facts: &facts,
            entry,
            names: (&params.names, d.plans[q].frame.params.len(), &tied),
            leaves: &leaf_places(entry, &facts),
            uploads: &BlockUploads {
                contracts: &d.contracts,
                list: &list,
            },
        },
    );
    Ok((writer, list, said))
}

/// Plan `q`'s writer's theorem as a server asks for it, and the unit of each upload. `all`:
/// [`of_all_plans`] of `d`.
///
/// # Errors
/// What refused the plan before the theorem was asked.
pub fn theorem_by<L: SessionLibrary, C: CodecList>(
    d: &DeploymentData,
    q: usize,
    all: &OfAllPlans,
) -> Result<Asked, String> {
    let (places, params) = places_by::<L>(d, q, all)?;
    let (writer, list, r) = at_writer::<C, _>(d, q, (&places, &params), |w, x| {
        let of = (x.uploads, None);
        open_written::<NoWriter>(w, x.places, x.facts, x.entry, x.names, x.leaves, of)
    })?;
    let units = list.iter().map(|x| x.unit).collect();
    let r = r.map(|w| (w, units));
    Ok((places, params, writer, r))
}

/// **Plan `q` opened for its blocks by the call that a start makes** (`BlockBuilder::open`), with
/// its writer as `change` leaves it. `all`: [`of_all_plans`] of `d`.
///
/// # Errors
/// What refused the plan before that call.
pub fn side_with<L: SessionLibrary, C: CodecList>(
    d: &DeploymentData,
    q: usize,
    all: &OfAllPlans,
    change: impl FnOnce(&mut PlanBlockWriter),
) -> Result<Result<BlockBuilder<NoWriter>, BlockBuilderFault>, String> {
    let (places, params) = places_by::<L>(d, q, all)?;
    let (.., side) = at_writer::<C, _>(d, q, (&places, &params), |w, x| {
        change(w);
        let of = (x.uploads, None);
        BlockBuilder::open(w, x.places, x.facts, x.entry, x.names, x.leaves, of)
    })?;
    Ok(side)
}

/// The places of plan `q`, with the tables of its stores, and its parameters.
///
/// # Errors
/// What refused the plan before.
pub fn places_by<L: SessionLibrary>(
    d: &DeploymentData,
    q: usize,
    OfAllPlans {
        keys,
        cells,
        buffer_part,
    }: &OfAllPlans,
) -> Result<(InvocationPlaces, InvocationParams), String> {
    let text = |e: &dyn Debug| format!("plan {q}: {e:?}");
    let plan = &d.plans[q];
    let places = places_and_left::<<L as KeepsStores>::Stores>(
        d,
        q,
        true,
        &mut CopyChains::of_plan(d, q),
        &mut 0,
    )
    .map_err(|e| text(&e))?;
    let named = named_of::<<L as SessionLibrary>::Kinds>(d, keys, q, cells);
    let recurrent_states = named.tables.iter().flatten().count();
    if recurrent_states > 1 {
        return Err(format!(
            "plan {q}: it keeps states in {recurrent_states} stores, and the request slots have the units of one"
        ));
    }
    let places = open_stores(
        d,
        q,
        places,
        named,
        keys.token_count_param,
        &mut CopyChains::of_plan(d, q),
        &mut 0,
    )
    .map_err(|e| text(&e))?;
    let params = open_params(plan, keys, &places, InvocationKind::Tokens, *buffer_part)
        .map_err(|e| text(&e))?;
    Ok((places, params.ok_or("a plan without steps")?))
}

/// The writer of plan `q`, as a server finds it. `all`: [`of_all_plans`] of `d`.
///
/// # Errors
/// What refused the plan before.
pub fn writer_with<L: SessionLibrary, C: CodecList>(
    d: &DeploymentData,
    q: usize,
    all: &OfAllPlans,
) -> Result<PlanBlockWriter, String> {
    let text = |e: &dyn Debug| format!("plan {q}: {e:?}");
    let (places, _) = places_by::<L>(d, q, all)?;
    let codecs = formats::<(), C>(d).ok_or("a codec without a format")?;
    let entry = &d.plans[q].entry;
    let facts =
        open_plan(entry, &d.reference_graph, &codecs, Ghost::assume_new()).map_err(|x| text(&x))?;
    open_block_writer(d, q, &places, &facts).map_err(|e| text(&e))
}

/// `l` in words: `d` is a coordinate, `p` a parameter.
fn sum(l: &LinearData) -> String {
    let term = |(k, v): &(i64, VarData)| match v {
        VarData::Dim(d) => format!("{k} d{d} + "),
        VarData::Param(p) => format!("{k} p{} + ", p.0),
        _ => format!("{k} ? + "),
    };
    l.terms.iter().map(term).collect::<String>() + &l.constant.to_string()
}

/// `a` in words: `W[..]` is a word of the block.
fn affine(a: &AffineData) -> String {
    a.words.iter().fold(sum(&a.linear), |s, (k, w)| {
        s + &format!(" + {k} W[{}]", sum(&w.index))
    })
}

/// The fault of plan `q`, in words.
pub fn told(d: &DeploymentData, q: usize, e: &BlockProofFault) -> String {
    let BlockProofFault::Upload(UploadFault { unit, fact, .. }) = e else {
        return format!("{e:?}");
    };
    let k = d.plans[q].units[*unit].contract.0 as usize;
    let one = |rank: u64, bounds: &[LinearData], guards: &[AffineData], x: &AffineData| {
        let (b, g) = (
            bounds.iter().map(sum).collect::<Vec<_>>(),
            guards.iter().map(affine).collect::<Vec<_>>(),
        );
        format!("rank {rank}, below {b:?}, where {g:?}: {}", affine(x))
    };
    let said = match &d.contracts[k].events[0].int_post[*fact] {
        AssertData::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } => one(*rank, bounds, guards, conclusion),
        AssertData::Distinct {
            rank,
            bounds,
            guards,
            value,
        } => {
            format!("another each: {}", one(*rank, bounds, guards, value))
        }
        AssertData::Apart { left, right } => format!(
            "apart: {} | {}",
            one(left.rank, &left.bounds, &left.guards, &left.value),
            one(right.rank, &right.bounds, &right.guards, &right.value)
        ),
        AssertData::Stores { .. } => "what a buffer stores".into(),
    };
    format!("unit {unit} fact {fact}: {said}")
}

/// What `w` has that the block written in place has no column for, where it has no columns.
pub fn has_no_columns(w: &PlanBlockWriter) -> Option<String> {
    let (feed, lists) = (w.feed_plan.is_some(), w.runs_plan.tables.len());
    BlockColumns::open(w).is_none().then(|| {
        format!(
            "no columns: feed table {feed}, lists of blocks {lists}; or two tables share a byte"
        )
    })
}

/// The serving plans of `p` whose block cannot be written in place, and what of it has no column.
///
/// # Errors
/// What refused a plan before that.
pub fn without_columns(p: &ReadPlans) -> Result<Vec<String>, String> {
    without_columns_by::<LmLibrary, Codecs>(p)
}

/// `without_columns`, for a server with library `L`, whose codecs are `C`.
///
/// # Errors
/// What refused a plan before that.
pub fn without_columns_by<L: SessionLibrary, C: CodecList>(
    p: &ReadPlans,
) -> Result<Vec<String>, String> {
    let mut why = Vec::new();
    let all = of_all_plans::<L>(&p.deployment)?;
    for q in serving(p) {
        let (_, _, writer, _) = theorem_by::<L, C>(&p.deployment, q, &all)?;
        why.extend(has_no_columns(&writer).map(|e| format!("plan {q}: {e}")));
    }
    Ok(why)
}

/// Where a plan's words lie, its parameters, its writer, and its theorem or why it has none.
pub type Placed = (
    InvocationPlaces,
    InvocationParams,
    PlanBlockWriter,
    Result<PlanBlockProof, BlockProofFault>,
);

/// [`Placed`] as a server asks for it: with the theorem stand the units of the plan's uploads, by
/// which `PlanBlockProof::asked` names a fact.
pub type Asked = (
    InvocationPlaces,
    InvocationParams,
    PlanBlockWriter,
    Result<(PlanBlockProof, Vec<usize>), BlockProofFault>,
);

/// The plans that open, by their place, and a line for each one that does not.
pub type Opened = (Vec<(usize, PlanBlockProof)>, Vec<String>);

/// The serving plans of `p` that open, by their place, and why each other one does not.
///
/// # Errors
/// What refused a plan before that.
pub fn all(p: &ReadPlans) -> Result<Opened, String> {
    all_by::<LmLibrary, Codecs>(p)
}

/// `all`, for a server with library `L`, whose codecs are `C`.
///
/// # Errors
/// What refused a plan before that.
pub fn all_by<L: SessionLibrary, C: CodecList>(p: &ReadPlans) -> Result<Opened, String> {
    let (mut shown, mut why) = (Vec::new(), Vec::new());
    let all = of_all_plans::<L>(&p.deployment)?;
    for q in serving(p) {
        let (.., r) = theorem_by::<L, C>(&p.deployment, q, &all)?;
        match r.and_then(by_laws_alone) {
            Ok(w) => shown.push((q, w)),
            Err(e) => why.push(format!("plan {q}: {}", told(&p.deployment, q, &e))),
        }
    }
    Ok((shown, why))
}
