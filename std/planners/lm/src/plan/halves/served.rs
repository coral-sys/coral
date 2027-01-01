//! **The plans that a server asks for**: on one GPU or more, with steps kept, with auxiliary
//! inputs, with a drafter.
use coral_plan_schema::data::StageWire;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::select::SelectError;
use coral_plan_schema::token_step::{STAGE_VALUE, TokenModel};
use std::collections::BTreeSet;
use super::{
    AuxInputKernels, ForInvocations, Parallelism, kept_whole, laid_out, laid_operators,
    loaded_stands_alone, split_but,
};
use super::super::{
    Beside, BuildError, DrafterSpec, ExtraPlan, PlanLayout, Plans, Survey, Target, build,
    build_proposing, build_with_extra_plans, survey, survey_proposing,
};
use super::super::one_card::{StepsKept, WithNetwork, target};
use coral_plan_schema::planned::Placement;

/// **The plans of `m` on the GPUs of `at`**, one plan for each class of steps that `catalog` lists
/// for that many devices, with the operators cut as the model's lines say ([`super::split`]). On
/// one GPU only the nodes that `on` names are cut. If it names none, only the operators over whole
/// experts are, into a single part. Every computed node that is not split is computed on each GPU,
/// except those that a single GPU computes. The pages of a GPU hold its share of each kept value,
/// and its units its share of each recurrent state, or all of it where the lines say so
/// ([`super::Split::whole`]).
///
/// Refused, before anything else: a number of GPUs that `on` does not serve. Then: a number without
/// a list of classes, what [`super::split`] refuses, a model whose regions do not fit its graph or
/// the devices ([`BuildError`] names each case), and what [`build`] refuses.
pub fn plans_on_gpus(
    m: &TokenModel,
    on: &Parallelism<'_>,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, BuildError> {
    // The rule of these models gives one token a step, and a plan invocation adds one step to a
    // request.
    plans_on_gpus_with_steps_kept(m, on, catalog, at, StepsKept::ONE_STEP)
}

/// [`plans_on_gpus_with_steps_kept`], followed by one more plan for each class that `more` names,
/// with its kernels: a second plan of one size, where neither of two kernels is the faster one for
/// every plan invocation.
pub fn plans_on_gpus_with_extra_plans(
    m: &TokenModel,
    on: &Parallelism<'_>,
    catalog: &KernelCatalogWire,
    at: &Placement,
    kept: StepsKept,
    more: ForInvocations<'_>,
) -> Result<Plans, BuildError> {
    on.serve(at)?;
    let on_these = |whole: &[NodeIxWire]| target(m, catalog, at, kept, None, whole);
    laid_out(m, on, at, &BTreeSet::new(), on_these, |layout, t| {
        let steps = layout.steps.clone();
        let more = more.1.iter().map(|bucket| ExtraPlan {
            steps: &steps,
            kernels: more.0,
            rows: *bucket,
            does: Beside::Serves,
        });
        build_with_extra_plans(layout, catalog, t, &more.collect::<Vec<_>>())
    })
}

/// [`plans_on_gpus`] for a rule that keeps several steps of a request in one plan invocation. A
/// class has room for as many outputs of a request as its kernels keep states for.
pub fn plans_on_gpus_with_steps_kept(
    m: &TokenModel,
    on: &Parallelism<'_>,
    catalog: &KernelCatalogWire,
    at: &Placement,
    kept: StepsKept,
) -> Result<Plans, BuildError> {
    on.serve(at)?;
    laid_out(
        m,
        on,
        at,
        &BTreeSet::new(),
        |whole| target(m, catalog, at, kept, None, whole),
        |layout, t| build(layout, catalog, t),
    )
}

/// Every step of the plans of [`plans_on_gpus`] that no kernel of `catalog` covers, with its class,
/// in the order of the walk and not only the first. None: each step has a kernel.
pub fn uncovered(
    m: &TokenModel,
    on: &Parallelism<'_>,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Vec<(BatchBucketWire, SelectError)>, BuildError> {
    on.serve(at)?;
    laid_out(
        m,
        on,
        at,
        &BTreeSet::new(),
        |whole| target(m, catalog, at, StepsKept::ONE_STEP, None, whole),
        |layout, t| {
            let of = |(class, size): (usize, &BatchBucketWire)| {
                let said = survey(&layout, catalog, t, class).into_iter();
                said.filter_map(|(_, said)| Some((*size, said.err()?)))
                    .collect::<Vec<_>>()
            };
            Ok(t.classes.iter().enumerate().flat_map(of).collect())
        },
    )
}

/// [`plans_on_gpus_with_steps_kept`] on one GPU, for a model whose checkpoint has a network beside
/// it. After those plans comes a draft plan for each class of the catalog's list for which `g` asks
/// for one; it runs after a plan invocation of that class. Its kernels compute the operators of
/// both graphs as they stand. Refused: several GPUs, before anything is built.
pub fn plans_on_one_gpu_with_drafter(
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
    kept: StepsKept,
    g: DrafterSpec<'_>,
) -> Result<Plans, BuildError> {
    plans_on_gpus_with_drafter(m, &Parallelism::ONE, catalog, at, kept, g)
}

/// **[`plans_on_gpus`] for a model whose requests have auxiliary inputs**, with `catalog` for the
/// plan invocations in which no step uses one, followed by the plans of `b`. The steps that hold
/// such a value are those of the graph's stages from [`STAGE_VALUE`] on. Every GPU computes them
/// whole, or its rows of them where `b` says so, and no line of `on` is used for them. Refused,
/// beside what [`plans_on_gpus`] refuses: an `on` with nodes in halves, and a model whose steps
/// read the last tokens on the device, since each plan of `b` counts those by its own class alone.
pub fn plans_on_gpus_with_aux_inputs(
    m: &TokenModel,
    on: &Parallelism<'_>,
    catalog: &KernelCatalogWire,
    at: &Placement,
    kept: StepsKept,
    b: &AuxInputKernels<'_>,
) -> Result<Plans, BuildError> {
    on.serve(at)?;
    if on.halved.is_some() {
        return Err(BuildError::NoSplit(
            "a model that takes auxiliary inputs and one whose nodes one card halves are two"
                .into(),
        ));
    }
    if !m.graph.fed().is_empty() {
        return Err(BuildError::NoSplit(
            "a model that takes auxiliary inputs and one whose steps read the last tokens on the device are two".into(),
        ));
    }
    let t = target(m, catalog, at, kept, None, &[])?;
    let mut graph = m.graph.clone();
    let computed: BTreeSet<u64> = graph.computed().iter().map(|n| n.0).collect();
    let of = |stages: &mut dyn Iterator<Item = &StageWire>| -> BTreeSet<NodeIxWire> {
        stages
            .flat_map(|s| &s.nodes)
            .filter(|n| computed.contains(n))
            .map(|n| NodeIxWire(*n))
            .collect()
    };
    let stages = &m.reference.data.graph.stages;
    let (own, makes) = (
        of(&mut stages.iter().take(STAGE_VALUE as usize)),
        of(&mut stages.iter().skip(STAGE_VALUE as usize)),
    );
    let split = split_but(
        &mut graph,
        on.how,
        &makes,
        b.rows.as_ref(),
        at.devices.len() as u64,
    );
    let layer_of = |n: NodeIxWire| m.region_of.get(n.0 as usize).copied().flatten();
    let mut layout = split
        .and_then(|s| s.layout(m, &graph, &layer_of))
        .map_err(BuildError::NoSplit)?;
    layout.whole_arrays = on.whole_arrays;
    // A node of no stage is one that no step computes.
    let (steps, making): (Vec<_>, Vec<_>) = std::mem::take(&mut layout.steps)
        .into_iter()
        .filter(|s| own.contains(&s.item.node()) || makes.contains(&s.item.node()))
        .partition(|s| own.contains(&s.item.node()));
    layout.steps.clone_from(&steps);
    let making = b.makes.1.iter().map(|bucket| ExtraPlan {
        steps: &making,
        kernels: b.makes.0,
        rows: *bucket,
        does: Beside::Makes,
    });
    let reading = b.reads.1.iter().map(|bucket| ExtraPlan {
        steps: &steps,
        kernels: b.reads.0,
        rows: *bucket,
        does: Beside::Uses,
    });
    build_with_extra_plans(
        layout,
        catalog,
        &t,
        &making.chain(reading).collect::<Vec<_>>(),
    )
}

/// [`plans_on_gpus_with_steps_kept`], followed by draft plans, as [`plans_on_one_gpu_with_drafter`]
/// says. On several GPUs the network is cut by the lines of `on`, as the model is: each GPU has its
/// part of the network's weights, which the load step makes ([`super::with_parts_for`]), and its
/// share of what the network keeps.
pub fn plans_on_gpus_with_drafter(
    m: &TokenModel,
    on: &Parallelism<'_>,
    catalog: &KernelCatalogWire,
    at: &Placement,
    kept: StepsKept,
    g: DrafterSpec<'_>,
) -> Result<Plans, BuildError> {
    laid_out_with(m, on, (catalog, at, kept), g, |layout, t| {
        build_proposing(layout, catalog, t, g, on.how)
    })
}

/// What the kernels say at every step of the plans of [`plans_on_gpus_with_drafter`]: those of the
/// model, by `catalog`, then the draft plans, by the kernels of `g`, each with its class. Every
/// step that no kernel covers is listed, not only the first.
pub fn survey_with_drafter(
    m: &TokenModel,
    on: &Parallelism<'_>,
    catalog: &KernelCatalogWire,
    at: &Placement,
    kept: StepsKept,
    g: DrafterSpec<'_>,
) -> Result<Vec<(BatchBucketWire, Survey)>, BuildError> {
    laid_out_with(m, on, (catalog, at, kept), g, |layout, t| {
        let classes = t.classes.iter().enumerate();
        let mut all: Vec<_> = classes
            .map(|(class, size)| (*size, survey(&layout, catalog, t, class)))
            .collect();
        all.extend(survey_proposing(&layout, t, g, on.how)?);
        Ok(all)
    })
}

/// `laid_out` for a model with the network of `g` beside it.
fn laid_out_with<R>(
    m: &TokenModel,
    on: &Parallelism<'_>,
    (catalog, at, kept): (&KernelCatalogWire, &Placement, StepsKept),
    g: DrafterSpec<'_>,
    then: impl FnOnce(PlanLayout<'_>, &Target) -> Result<R, BuildError>,
) -> Result<R, BuildError> {
    on.serve(at)?;
    loaded_stands_alone(&m.reference.data, &laid_operators(on.how)).map_err(BuildError::NoSplit)?;
    let whole =
        kept_whole(g.network, on.how, at.devices.len() as u64).map_err(BuildError::NoSplit)?;
    let network = WithNetwork {
        network: g.network,
        whole: &whole,
    };
    let on_these = |whole: &[NodeIxWire]| target(m, catalog, at, kept, Some(network), whole);
    // The network goes on from the whole row on each GPU. For a product that is one read of the
    // whole weight, in place of half of it and a join between the GPUs.
    laid_out(
        m,
        on,
        at,
        &BTreeSet::from([g.network.start_node]),
        on_these,
        then,
    )
}
