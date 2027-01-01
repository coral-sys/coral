//! **The plans of Gemma 3 27B with pictures on the mesh** (plain Rust, no proof). The graph is
//! `Gemma3Pictures`: its first operator puts a row of a kept picture where a token stands for one,
//! and a row of a picture sees the whole picture. No step takes its token from the one before on
//! the chips, so one is under way at a time.
//!
//! - **A step without a picture's rows** is one program, as the text's: its attention is the text's
//!   own, since each row sees the rows before it.
//! - **A step that holds a picture's rows** is a program a layer: each ends behind the store of a
//!   layer, so none reads what it has stored itself.
//! - **The encoder** is one program, cut by the picture's patches: chip 0 makes them and hands them
//!   to all, each chip computes its own 512, and the keys and the values are gathered. Behind the
//!   last norm each chip has all rows, and writes the one kept picture.
use crate::plans::{merged, step, twinned, PARTS, REQUESTS, STEP_SIZES};
use coral_kernel_tpu::catalog::{
    catalog_ranks_5376_pictures, catalog_ranks_5376_words, catalog_ranks_picture_cut,
    catalog_without, HeadChoice,
};
use coral_kernel_tpu::declared::declared;
use coral_model_gemma3::pictures::{WithPictures, HALVES_WITH_PICTURES};
use coral_model_gemma3::vision::BY_PATCHES;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::halves::{
    plans_on_gpus_with_aux_inputs, AuxInputKernels, ByRows, Parallelism,
};
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::one_place::point_at_the_one_place;
use coral_planner_lm::plan::{PlanRole, Plans};

/// The pages of the two stores, as [`crate::PAGES`] has them for the text alone. Each chip holds
/// the whole table of the words here, which no law cuts for the first operator, and the encoder: so
/// the store of the whole text is smaller.
pub const PICTURE_PAGES: [u64; 2] = [6_144, 1_408];

/// A batch of the encoder makes one picture's rows.
pub const ONE_PICTURE: BatchBucketWire = step(1, 1);

/// The sizes of the steps that hold a picture's rows, all 256 of them.
pub const STEPS_WITH_PICTURE: &[BatchBucketWire] = &[step(REQUESTS, 512), step(REQUESTS, 1_024)];

/// The kernels of the steps without a picture's rows.
#[must_use]
pub fn kernels_without_picture() -> KernelCatalogWire {
    catalog_ranks_5376_words::<{ PICTURE_PAGES[0] as usize }, { PICTURE_PAGES[1] as usize }>(
        STEP_SIZES,
    )
}

/// The kernels of those that hold one.
#[must_use]
pub fn kernels_with_picture() -> KernelCatalogWire {
    catalog_ranks_5376_pictures::<{ PICTURE_PAGES[0] as usize }, { PICTURE_PAGES[1] as usize }>(
        STEPS_WITH_PICTURE,
    )
}

/// The plans with a unit an operator, from which [`plans_with_pictures`] starts: those of
/// [`picture_plans_that_choose`] with the sampler, and behind them the greedy twin of each plan of
/// steps, with a picture and without ([`crate::GREEDY_TWINS`]). The encoder is there once.
///
/// # Errors
/// Those of [`picture_plans_that_choose`].
pub fn picture_plans(
    source: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let of = |choice| picture_plans_that_choose(choice, source.clone(), model, catalog, at);
    twinned(&of)
}

/// The plans whose tokens are chosen as `choice` says: the serving plans of `catalog`, the
/// encoder's, and those of the steps with a picture. `source`: the configuration of `model`, which
/// says which nodes are the encoder's.
///
/// # Errors
/// Other numbers of pages than [`PICTURE_PAGES`] or of requests than the lists of the tables, and
/// the builder's own word: an operator without a kernel is refused by its name.
pub fn picture_plans_that_choose(
    choice: HeadChoice,
    mut source: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    if at.pages != PICTURE_PAGES || at.slots != REQUESTS {
        return Err(format!(
            "{:?} pages and tables with {} lists: the programs of this target are made for {PICTURE_PAGES:?} and {REQUESTS}, and take no other",
            at.pages, at.slots
        ));
    }
    // Two arrays of this device share no storage, and it has no graphs.
    let cut = Parallelism::of(&[PARTS], &HALVES_WITH_PICTURES).on_whole_arrays();
    let reads = catalog_without(&kernels_with_picture(), choice.other());
    let vision = WithPictures::read(&mut source).map_err(|e| format!("the encoder: {e:?}"))?;
    let (first, own) = (
        vision.vision.before_the_patches(),
        vision.vision.by_patches_with_keys_and_values(),
    );
    let encoder = AuxInputKernels {
        makes: (&catalog_ranks_picture_cut(&[ONE_PICTURE]), &[ONE_PICTURE]),
        rows: Some(ByRows {
            lines: &BY_PATCHES,
            first: &first,
            cut: &own,
        }),
        reads: (&reads, STEPS_WITH_PICTURE),
    };
    let serves = catalog_without(catalog, choice.other());
    let mut made =
        plans_on_gpus_with_aux_inputs(model, &cut, &serves, at, StepsKept::ONE_STEP, &encoder)
            .map_err(|e| format!("plan builder: {e:?}"))?;
    let of = |p: &coral_planner_lm::plan::PlanOut| matches!(p.role, PlanRole::Value(_));
    let encoder = made.plans.iter().position(of);
    let kept = ["all_picture_projections", "all_picture_projections_kept"];
    point_at_the_one_place(
        &mut made,
        encoder.ok_or("no plan of the encoder")?,
        kept,
        &declared,
    )?;
    Ok(made)
}

/// How far the units of a plan are merged: a step with a picture's rows to a program a layer,
/// every other to one.
#[must_use]
pub fn picture_merging(role: &PlanRole) -> Merging {
    match role {
        PlanRole::Using(_) => Merging::ONE_LAYER,
        _ => Merging::WholeStep,
    }
}

/// **The plans that the target is to run**: those of [`picture_plans`] with neighbouring units
/// merged ([`picture_merging`]), by the programs of the mesh's table.
///
/// # Errors
/// Those of [`picture_plans`], and a merged unit for which the table has no program.
pub fn plans_with_pictures(
    source: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    merged(picture_plans(source, model, catalog, at)?, &picture_merging)
}
