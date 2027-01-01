//! **Two fake GPUs that serve a small Llama**: the plans of a small Llama 3.1 for two MI210s
//! ([`small`]), the parts that a session opens from, and a run through the engine runner
//! ([`run::Run`]) whose sampler leaves nonzero tokens that say whose they are ([`pick`]).
//!
//! What a run on it shows is which calls our code makes, in which order, and where each token goes.
//! It shows nothing about a kernel: none runs, the sampler's tokens are made up, the plans name the
//! MI210's kernels at widths that no kernel has ([`widths`]), the weights are zeros, and the
//! kernels are declared to be what the plans say. The files are stand-ins with pins of their own
//! (`coral_fake_driver::stand_in`).
//!
//! The parts and the sampler need no [`run::Run`]: another session type can open and drive them.
#![allow(dead_code, reason = "each test uses part of it")]
use coral_fake_driver::stand_in::{KERNELS, make_with, StandIn, declare, origins_that_may_run};
use coral_backend_gpu_init::Pins;
use coral_fake_driver::small::{a_step_each, keep, A_STEP_EACH, A_STEP_EACH_ON_TWO};
use coral_fake_driver::{fake_collectives_for, fake_device_edited, register_kernels_on};
use coral_backend_hip::{HipGroupJoinRequest, HipOpener};
use coral_driver_ffi::gpu::CollOp;
use coral_driver_ffi::CoreSyms;
use coral_backend_gpu::backend::vendor::one_session;
use coral_backend_gpu::device::comm::RankOf;
use coral_backend_gpu::files::{kernel_files, pick_files, KernelFile, PickFile, ObjectKind};
use coral_runtime_plugin::plugin::pinned::NamedBytes;
use coral_backend_gpu::table::{kernel_digest, pick_parts};
use coral_format_tensor::safetensors::Safetensors;
use coral_contract_scaffold::launch_table::{coll_row, manifest_call};
use coral_model_gemma3::graph::Gemma3Window;
use coral_model_llama31::Llama31;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::{add_moves, PlanOut, PlanRole, Plans};
use coral_device_mi210::constants;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::{ModelData, CheckpointTensorData};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_plan_verifier::verify::{verify_deployment, VerifiedDeployment};
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_planner_lm::plan::visit::view_cells;
use coral_plan_schema::data::{
    AffineWire, ArgWire, AssertWire, DeploymentWire, ProofHintWire, LinearWire, PlanWire, SrcWire,
    ValSrcWire, VarWire,
};
use coral_plan_schema::ids::{ContractIxWire, ParamIxWire};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::open::{FileGroup, NamedFile, OpenConfig, WeightBytes};
use coral_plan_schema::token_step::TokenFamily;
use coral_kernel_manifest::{decode_sha256, parse_manifest};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::open::AtDevice;
use coral_tcb::digest::sha256;
use coral_runtime_plugin::plugin::checkpoint::pieces::digest_of;
use coral_test_plans::config;
use coral_test_plans::made_up;
use coral_test_plans::picture_plan::{model, plans_at, LeafNamed, TextBeside};
use coral_test_plans::read::ReadPlans;
use std::path::Path;
use std::sync::Arc;
use vstd::prelude::Ghost;

pub mod alone;
pub mod held;
pub mod feed;
pub mod four;
pub mod memory;
pub mod path;
pub mod pick;
#[path = "../../../../plans/tests/support/records.rs"]
mod records;
pub mod replays;
pub mod run;
pub mod driven_session;
pub mod story;
pub mod widths;

/// The operators, formats and decode rules that the plans are verified against: the served language
/// model's.
pub type Linked = LmLibrary<made_up::Kernels>;
/// Its decode rule.
pub type Rule = LmRule;

/// The host row that submits, which is both GPUs' home.
pub const HOST: u64 = 0;
/// The rows of the two GPUs, GPU 0 (rank 0) first.
pub const GPUS: [u64; 2] = [1, 2];
/// Pages in the pool.
pub const PAGES: u64 = 128;
/// **The step classes kept of the many that the builder has**, as (requests, steps): opening them
/// all takes three times as long.
pub const CLASSES: [(u64, u64); 8] = [
    (1, 1),
    (2, 2),
    (4, 4),
    (8, 8),
    (16, 16),
    (32, 32),
    (32, 64),
    (1, 256),
];

/// The small model for its GPUs, and all that a session opens it from.
pub struct Small {
    /// How many GPUs it is for.
    gpus: usize,
    plans: ReadPlans,
    model: ModelData,
    /// What names each contract of its plans among the made-up kernels, until a test takes one
    /// away.
    origins: Vec<Option<DeclarationOriginWire>>,
    kernels: Vec<KernelFile>,
    picks: Vec<PickFile>,
    library: Vec<(String, Vec<u8>, [u8; 32])>,
    /// RCCL's pin, and the collectives the plans launch.
    rccl: ([u8; 32], Vec<(u8, i32)>),
    /// The band table that its group opens under.
    bands: &'static str,
    files: Vec<CheckpointFile<Safetensors>>,
    /// Each file's header and how many zeros follow it.
    zeros: Vec<(Vec<u8>, usize)>,
    pins: Vec<[u8; 32]>,
}

/// **The small model for two GPUs.** It takes seconds, most of them for the bytes of the weights:
/// make it once a process.
///
/// # Errors
/// What refused it: the plan builder, a stand-in file.
pub fn small() -> Result<Small, String> {
    small_on(2)
}

/// What the plan builder gives for the small model, and the stand-in files that its launches name.
struct Built {
    reference: ReferenceModelWire,
    plans: Plans,
    made: StandIn,
    /// RCCL's pin, and the collectives of the kernel table.
    rccl: ([u8; 32], Vec<Collective>),
    /// [`widths::Cut::apart`].
    apart: bool,
}

/// The layers of the small model.
pub const LAYERS: u64 = 2;

/// The served plans for `gpus` GPUs. `change` is made to the plans before anything is made for
/// them.
fn built(
    gpus: usize,
    layers: u64,
    change: impl FnOnce(&mut Plans) -> Result<(), String>,
) -> Result<Built, String> {
    built_from(gpus, layers, false, change)
}

/// [`built`], with `TokenModel::fed` where `fed`.
fn built_from(
    gpus: usize,
    layers: u64,
    fed: bool,
    change: impl FnOnce(&mut Plans) -> Result<(), String>,
) -> Result<Built, String> {
    let kept = |plans: &mut Plans| {
        keep(plans, &CLASSES);
        change(plans)
    };
    built_whole(gpus, layers, fed, kept)
}

/// [`built_from`] with every class that the builder has.
fn built_whole(
    gpus: usize,
    layers: u64,
    fed: bool,
    change: impl FnOnce(&mut Plans) -> Result<(), String>,
) -> Result<Built, String> {
    let source = config(&widths::config(layers)?)?;
    let llama = Llama31.read(source.clone()).map_err(|e| format!("{e:?}"))?;
    let llama = if fed { llama.fed()? } else { llama };
    let mut plans = a_step_each(source, &llama, &widths::catalog(), &placed(gpus)?)?;

    change(&mut plans)?;
    with_files(widths::LLAMA, llama.reference, plans)
}

/// Where the MI210's target places a model on `gpus` GPUs, with [`PAGES`] pages.
fn placed(gpus: usize) -> Result<Placement, String> {
    let fixed = constants();
    let of = [A_STEP_EACH, A_STEP_EACH_ON_TWO]
        .into_iter()
        .find(|t| t.config.world.devices == gpus);
    let world = of
        .ok_or("the MI210 does not serve on so many GPUs")?
        .config
        .world;
    Ok(Placement {
        device_kind: fixed.device_kind,
        backend: fixed.backend,
        devices: GPUS[..gpus].to_vec(),
        rows_per_page: world.page_rows,
        pages: vec![PAGES],
        slots: fixed.max_requests,
        recurrent_states: None,
        copy_digest: fixed.copy_digest,
        host_copy_digest: fixed.host_copy_digest.to_vec(),
        host_read_digest: fixed.host_read_digest.to_vec(),
        host_slice_digest: fixed.host_slice_digest.to_vec(),
    })
}

/// The stand-in files for `plans`, whose launches get their digests.
fn with_files(
    by: widths::Cut,
    reference: ReferenceModelWire,
    mut plans: Plans,
) -> Result<Built, String> {
    let mut made = make_with(Path::new(KERNELS), 1, |m| widths::matrices(by, m))?;
    made.bands = by.bands;
    made.rename(&mut plans.deployment);
    Ok(Built {
        reference,
        plans,
        made,
        rccl: collectives()?,
        apart: by.apart,
    })
}

/// **The small Gemma 3 for two GPUs, and what startup opens it from**, as [`small_and_config`] for
/// Llama: the plans of the 27B's configuration with two layers and few tokens ([`widths::GEMMA`]),
/// of the classes [`CLASSES`], under the rule that keeps one step of a request in each record,
/// which [`Linked`] has. The target `mi210-gemma3` judges draft tokens: the programs that start it
/// are named in `served-targets.tsv`. Its checkpoint has 1.7 GB, a file for each tensor, and each
/// startup hashes them side by side.
///
/// # Errors
/// As [`small_on`].
pub fn small_gemma_and_config() -> Result<(Small, OpenConfig), String> {
    let source = config(&widths::gemma_config()?)?;
    let model = Gemma3Window.read(source).map_err(|e| format!("{e:?}"))?;
    // A store for the layers that see all words, and one for the sliding-window ones.
    let at = Placement {
        pages: vec![PAGES; 2],
        ..placed(2)?
    };
    let mut plans =
        widths::gemma_plans_of(&model, &widths::gemma_catalog(), &at, StepsKept::ONE_STEP)?;
    keep(&mut plans, &CLASSES);
    both(2, with_files(widths::GEMMA, model.reference, plans)?)
}

/// **The small Gemma 3 of [`small_gemma_and_config`] with a picture encoder of two layers of the
/// 27B's widths**: the encoder's plan stands after the others', and no step of the text reads what
/// it makes.
///
/// # Errors
/// As [`small_on`].
pub fn small_gemma_with_pictures() -> Result<Small, String> {
    let model = model(
        &widths::gemma_picture_config()?,
        TextBeside::Apart,
        LeafNamed::Named,
    )?;
    let at = Placement {
        pages: vec![PAGES; 2],
        ..placed(2)?
    };
    let mut plans = plans_at(&model, &at, &widths::gemma_catalog())?;
    keep(&mut plans, &CLASSES);
    small_whole(2, with_files(widths::GEMMA, model.text.reference, plans)?)
}

/// The number of the plan that loads the weights.
fn load_of(plans: &[PlanOut]) -> Result<usize, String> {
    plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .ok_or("no load plan".into())
}

/// **What the MI210's own startup opens the small model from**, on GPUs 0 up to `gpus`, whole, with
/// the stand-in files' pins: what `coral serve mi210` hands over, so that a test changes one thing.
///
/// # Errors
/// As [`small_on`].
pub fn open_config(gpus: usize) -> Result<(OpenConfig, Pins), String> {
    let built = built(gpus, LAYERS, |_| Ok(()))?;
    let checkpoint = zeros(&built)?;
    config_of(gpus, &built, checkpoint)
}

/// **The small model for `gpus` GPUs with `layers` layers, and what startup opens it from**:
/// [`small_on`] and [`open_config`] from one build and one checkpoint, for a test that needs both.
/// Every startup hashes the whole checkpoint, and nearly all of it is the layers' own: a test that
/// asks nothing of what one layer hands to the next takes one.
///
/// # Errors
/// As [`small_on`].
pub fn small_and_config(gpus: usize, layers: u64) -> Result<(Small, OpenConfig), String> {
    both(gpus, built(gpus, layers, |_| Ok(()))?)
}

/// [`small_and_config`] with every class that the builder has, not [`CLASSES`] alone: of these one
/// only takes running requests and prompt tokens together.
///
/// # Errors
/// As [`small_on`].
pub fn small_and_config_in_every_class(
    gpus: usize,
    layers: u64,
) -> Result<(Small, OpenConfig), String> {
    both(gpus, built_whole(gpus, layers, false, |_| Ok(()))?)
}

/// [`small_and_config`] of the model that [`small_that_feeds`] is.
///
/// # Errors
/// As [`small_on`].
pub fn small_that_feeds_and_config(
    gpus: usize,
    layers: u64,
) -> Result<(Small, OpenConfig), String> {
    both(gpus, built_from(gpus, layers, true, |_| Ok(()))?)
}

fn both(gpus: usize, built: Built) -> Result<(Small, OpenConfig), String> {
    let checkpoint = zeros(&built)?;
    let (config, _) = config_of(gpus, &built, checkpoint.clone())?;
    Ok((small_of(gpus, built, checkpoint)?, config))
}

fn config_of(
    gpus: usize,
    built: &Built,
    checkpoint: Checkpoint,
) -> Result<(OpenConfig, Pins), String> {
    let Built {
        reference,
        plans,
        made,
        ..
    } = built;
    let load = load_of(&plans.plans)? as u64;
    let group = |name: &str, files: &[NamedFile]| FileGroup {
        name: name.into(),
        files: files.to_vec(),
    };
    let mut files = vec![
        group("kernel manifests", &made.kernel_manifests),
        group("code objects", &made.objects),
        group("pick manifests", &made.pick_manifests),
        group("ROCm closure", &made.runtime_files),
        group("hipBLASLt", &made.matrix_files),
    ];
    if gpus > 1 {
        files.push(group("collective library", &made.collective_files));
    }
    let mut config = OpenConfig {
        model: reference.data.clone(),
        plan: plans.deployment.clone(),
        declaration_origins: plans.origins.clone(),
        checkpoint_check_threads: checkpoint.len().clamp(2, THREADS) as u64,
        weights: checkpoint,
        files,
        load_plan: load,
        input_token_shape: vec![],
        argument_places: vec![],
        devices: (0..).take(gpus).collect(),
        host_memory_bytes: u64::MAX,
        step_limit_secs: 60,
    };
    declare(&mut config)?;
    Ok((config, made.pins()))
}

/// The small model for `gpus` GPUs, as [`small`] makes it for two: on one, the same graph whole.
///
/// # Errors
/// As [`small`], and a number of GPUs that the plan builder has no plans for (it has them for one
/// and for two).
pub fn small_on(gpus: usize) -> Result<Small, String> {
    small_whole(gpus, built(gpus, LAYERS, |_| Ok(()))?)
}

/// The small model for `gpus` GPUs whose steps may take their token from the step before on the GPU
/// (`TokenModel::fed`): each GPU keeps the sampled tokens and joins them itself ([`feed`]).
///
/// # Errors
/// As [`small_on`].
pub fn small_that_feeds(gpus: usize) -> Result<Small, String> {
    small_whole(gpus, built_from(gpus, LAYERS, true, |_| Ok(()))?)
}

/// [`small_that_feeds`] for one GPU with every class that the builder has for it, not [`CLASSES`]
/// alone.
///
/// # Errors
/// As [`small_on`].
pub fn small_that_feeds_in_every_class() -> Result<Small, String> {
    small_whole(1, built_whole(1, LAYERS, true, |_| Ok(()))?)
}

/// [`small_on`] with the plans that copy pages: out to the host's memory, one for each number of
/// pages in `out`, and one of one page back. They stand after all others.
///
/// # Errors
/// As [`small_on`].
pub fn small_that_copies(gpus: usize, out: &[u64]) -> Result<Small, String> {
    let change = |plans: &mut Plans| {
        add_moves(plans, out, &[1]).map_err(|e| format!("the plans that copy: {e:?}"))
    };
    small_whole(gpus, built(gpus, LAYERS, change)?)
}

/// **[`small_on`] with a twin of each step's plan**, after all plans and in their order. A twin
/// differs in one launch of the last GPU: it reads one of its numbers as the record's live rows and
/// the rest. In a step with as many rows as the plan has, it launches what the plan does; with
/// fewer, that number is as much less. Nobody can pack that launch before there is a record, so it
/// is in no graph.
///
/// # Errors
/// As [`small_on`], and a step's plan without such a number.
pub fn small_with_twins(gpus: usize) -> Result<Small, String> {
    small_whole(
        gpus,
        built(gpus, LAYERS, |plans| {
            twins(plans, serving(plans), Some(GPUS[gpus - 1]), true)
        })?,
    )
}

/// [`small_with_twins`], but the twins do not say that their launches may read the live rows.
///
/// # Errors
/// As [`small_with_twins`].
pub fn small_with_unlisted_twins(gpus: usize) -> Result<Small, String> {
    small_whole(
        gpus,
        built(gpus, LAYERS, |plans| {
            twins(plans, serving(plans), Some(GPUS[gpus - 1]), false)
        })?,
    )
}

/// [`small_with_twins`] on two GPUs, but what a twin reads as the live rows and the rest is the
/// count of a call between them, on both alike: so no graph takes that call.
///
/// # Errors
/// As [`small_with_twins`].
pub fn small_with_loose_calls() -> Result<Small, String> {
    small_whole(
        2,
        built(2, LAYERS, |plans| twins(plans, serving(plans), None, true))?,
    )
}

/// **[`small_on`] with an eager twin of each step's plan**, after all plans and in their order: the
/// same plan but that it says of itself that it is not captured.
///
/// # Errors
/// As [`small_on`].
pub fn small_with_eager_twins(gpus: usize) -> Result<Small, String> {
    small_whole(
        gpus,
        built(gpus, LAYERS, |plans| eager_twins(plans, serving(plans)))?,
    )
}

/// **[`small_on`] with both twins of each step's plan**: all plans, then the eager twins, then
/// those of [`small_with_twins`].
///
/// # Errors
/// As [`small_with_twins`].
pub fn small_in_three_forms(gpus: usize) -> Result<Small, String> {
    let change = |plans: &mut Plans| {
        let steps = serving(plans);
        eager_twins(plans, steps.clone())?;
        twins(plans, steps, Some(GPUS[gpus - 1]), true)
    };
    small_whole(gpus, built(gpus, LAYERS, change)?)
}

/// **[`small_on`] with two more forms of each step's plan that can have one fill made late**, after
/// all plans: first eager, then captured. The host fills a slot and a GPU uploads it right before
/// the first unit that takes something from the upload, not before all launches, so a call of the
/// host is between two launches. Nothing else is changed.
///
/// # Errors
/// As [`small_on`], and a model of which every step's plan needs all its uploads for its first
/// launch, as one of a single row does.
pub fn small_with_a_late_fill(gpus: usize) -> Result<Small, String> {
    let change = |plans: &mut Plans| {
        let mut late = vec![];
        for p in serving(plans) {
            late.extend(with_a_late_fill(&plans.deployment, p)?.map(|twin| (p, twin)));
        }
        if late.is_empty() {
            return Err("no step's plan can have a fill between two launches".into());
        }
        for eager in [true, false] {
            for (p, twin) in &late {
                let captured = twin.captured.clone().filter(|_| !eager);
                let twin = PlanWire {
                    captured,
                    ..twin.clone()
                };
                plans.deployment.plans.push(twin);
                let same = plans.plans[*p].clone();
                plans.plans.push(same);
            }
        }
        Ok(())
    };
    small_whole(gpus, built(gpus, LAYERS, change)?)
}

/// Plan `p` with one fill and its upload moved ([`small_with_a_late_fill`]): those that the plan
/// can do without for longest. `None`: there is no launch before the first unit that needs them.
fn with_a_late_fill(d: &DeploymentWire, p: usize) -> Result<Option<PlanWire>, String> {
    let mut twin = d.plans[p].clone();
    let events = |u: usize| &d.contracts[memory::at(twin.units[u].contract.0)].events;
    let cells = |u: usize, both: bool| {
        let views = events(u)
            .iter()
            .flat_map(move |e| e.writes.iter().chain(if both { &e.reads[..] } else { &[] }));
        views.flat_map(view_cells).collect::<Vec<_>>()
    };
    let on_host = |u: usize| {
        events(u)
            .iter()
            .flat_map(|e| &e.launches)
            .all(|l| l.device == HOST)
    };
    let n = twin.units.len();
    let given = |u: usize| twin.units[u].int_srcs.iter().flat_map(|s| &s.srcs);
    // The first unit after an upload that reads or writes what it wrote, waits for it, or takes a
    // fact from it.
    let first = |upload: usize| {
        let wrote = cells(upload, false);
        let takes = |u: &usize| {
            twin.units[*u]
                .waits
                .iter()
                .any(|w| memory::at(w.0) == upload)
                || given(*u)
                    .any(|s| matches!(s, SrcWire::Post { unit, .. } if memory::at(*unit) == upload))
                || cells(*u, true).iter().any(|b| wrote.contains(b))
        };
        (upload + 1..n).find(takes).unwrap_or(n)
    };
    let fills = (0..n - 1).filter(|u| {
        on_host(*u)
            && twin.units[u + 1]
                .waits
                .iter()
                .any(|w| memory::at(w.0) == *u)
    });
    let (to, fill) = fills
        .map(|u| (first(u + 1), u))
        .max()
        .ok_or(format!("plan {p} has no fill"))?;
    let launch = |u: &usize| {
        events(*u)
            .iter()
            .flat_map(|e| &e.launches)
            .any(|l| l.device != HOST && l.peer.is_none())
    };
    if !(fill + 2..to).any(|u| launch(&u)) || !(to..n).any(|u| launch(&u)) {
        return Ok(None);
    }
    // The units in their new order, and each one's new number.
    let order: Vec<usize> = (0..fill)
        .chain(fill + 2..to)
        .chain([fill, fill + 1])
        .chain(to..n)
        .collect();
    let mut now = vec![0; n];
    order
        .iter()
        .zip(0u64..)
        .for_each(|(old, new)| now[*old] = new);
    let source = |s: &mut SrcWire| {
        if let SrcWire::Post { unit, .. } = s {
            *unit = now[memory::at(*unit)];
        }
    };
    twin.units = order.iter().map(|u| twin.units[*u].clone()).collect();
    for u in &mut twin.units {
        u.waits.iter_mut().for_each(|w| w.0 = now[memory::at(w.0)]);
        u.int_srcs
            .iter_mut()
            .flat_map(|s| &mut s.srcs)
            .for_each(source);
    }
    twin.exit_srcs.iter_mut().for_each(source);
    for ProofHintWire::Pieces { unit, pieces, .. } in &mut twin.hints {
        unit.iter_mut().for_each(|u| u.0 = now[memory::at(u.0)]);
        for piece in pieces {
            if let ValSrcWire::Out { unit, .. } = &mut piece.src {
                unit.0 = now[memory::at(unit.0)];
            }
            piece.facts.iter_mut().for_each(source);
        }
    }
    Ok(Some(twin))
}

/// The numbers of the steps' plans.
fn serving(plans: &Plans) -> Vec<usize> {
    (0..plans.plans.len())
        .filter(|p| matches!(plans.plans[*p].role, PlanRole::Serving(_)))
        .collect()
}

fn eager_twins(plans: &mut Plans, steps: Vec<usize>) -> Result<(), String> {
    for p in steps {
        let twin = PlanWire {
            captured: None,
            ..plans.deployment.plans[p].clone()
        };
        plans.deployment.plans.push(twin);
        let same = plans.plans[p].clone();
        plans.plans.push(same);
    }
    Ok(())
}

/// `gpu`: whose launch reads the live rows; `None`: a call between the GPUs does, on each of them.
/// `listed`: a twin names the live rows among the parameters that its launches may read.
fn twins(
    plans: &mut Plans,
    steps: Vec<usize>,
    gpu: Option<u64>,
    listed: bool,
) -> Result<(), String> {
    /// A number that is at least `least`, so that it stays one when it is less by some rows.
    fn number(a: &mut ArgWire, least: i64) -> Option<&mut LinearWire> {
        match a {
            ArgWire::Scalar { value: x, .. }
                if x.linear.terms.is_empty()
                    && x.words.is_empty()
                    && x.linear.constant >= least =>
            {
                Some(&mut x.linear)
            }
            _ => None,
        }
    }
    const ROWS: ParamIxWire = ParamIxWire(1);
    let rows = VarWire::Param(ROWS);
    let d = &mut plans.deployment;
    for p in steps {
        let PlanRole::Serving(class) = plans.plans[p].role else {
            return Err(format!("plan {p} is no step's"));
        };
        let most = i64::try_from(class.tokens).map_err(|e| e.to_string())?;
        let mut twin = d.plans[p].clone();
        if twin.frame.params.get(memory::at(ROWS.0)) != Some(&(1, most)) {
            return Err(format!("plan {p}: parameter 1 is not the live rows"));
        }
        // Each unit with such a launch, and its contract with the number read so.
        let mut each = vec![];
        for (u, unit) in twin.units.iter().enumerate() {
            let mut c = d.contracts[memory::at(unit.contract.0)].clone();
            let launches = c.events.iter_mut().flat_map(|e| &mut e.launches);
            let here = launches.filter(|l| match gpu {
                Some(gpu) => l.device == gpu && l.peer.is_none() && l.comm.is_none(),
                None => l.comm.is_some(),
            });
            let numbers = here.filter_map(|l| l.args.iter_mut().find_map(|a| number(a, most)));
            let mut changed = false;
            for n in numbers.take(if gpu.is_some() { 1 } else { usize::MAX }) {
                n.constant -= most;
                n.terms.push((1, rows.clone()));
                changed = true;
            }
            if changed {
                each.push((u, c));
            }
        }
        // The middle one, so that others of its GPU are before it and after it.
        let middle = each.len() / 2;
        let (u, mut c) = each
            .into_iter()
            .nth(middle)
            .ok_or(format!("plan {p}: no launch of row {gpu:?} has a number"))?;
        // A contract says the bounds of a parameter that it names: at most the plan's rows, and at
        // least one. The plan's frame gives both.
        for (constant, k) in [(most, -1), (-1, 1)] {
            let linear = LinearWire {
                constant,
                terms: vec![(k, rows.clone())],
                stride_terms: vec![],
            };
            let conclusion = AffineWire {
                linear,
                words: vec![],
            };
            c.events[0].int_pre.push(AssertWire::AllHold {
                rank: 0,
                bounds: vec![],
                guards: vec![],
                conclusion,
            });
            twin.units[u].int_srcs[0].srcs.push(SrcWire::Args);
        }
        if listed {
            twin.captured
                .as_mut()
                .ok_or(format!("plan {p} is not captured"))?
                .push(ROWS);
        }
        // It is a contract of the same kernel.
        let kernel = plans.origins[memory::at(twin.units[u].contract.0)].clone();
        plans.origins.push(kernel);
        twin.units[u].contract = ContractIxWire(d.contracts.len() as u64);
        d.contracts.push(c);
        d.plans.push(twin);
        let same = plans.plans[p].clone();
        plans.plans.push(same);
    }
    Ok(())
}

fn small_whole(gpus: usize, built: Built) -> Result<Small, String> {
    let checkpoint = zeros(&built)?;
    small_of(gpus, built, checkpoint)
}

fn small_of(gpus: usize, built: Built, checkpoint: Checkpoint) -> Result<Small, String> {
    let Built {
        reference,
        plans,
        made,
        rccl: (rccl, collectives),
        ..
    } = built;
    let model = model_of(reference.data);
    let launches = plans
        .deployment
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches);
    let named: std::collections::BTreeSet<&[u8]> = launches.map(|l| l.digest.as_slice()).collect();
    let loads = collectives
        .iter()
        .filter(|(_, digest)| named.contains(digest.as_slice()))
        .map(|(load, _)| *load)
        .collect();
    let StandIn {
        kernel_manifests,
        objects,
        pick_manifests,
        matrix_files,
        bands,
        ..
    } = made;
    let mut kernels = kernel_files(
        ObjectKind::Hsaco,
        &bytes(kernel_manifests),
        &[],
        bytes(objects),
    )
    .map_err(|e| format!("{e:?}"))?
    .kernels;
    kernels.retain(|k| kernel_digest(k).is_some_and(|d| named.contains(d.as_slice())));
    let mut picks = pick_files(bytes(pick_manifests), [1; 6]).map_err(|e| format!("{e:?}"))?;
    picks.retain(|p| pick_parts(&p.manifest).is_ok_and(|x| named.contains(x.digest.as_slice())));
    let pins = checkpoint.iter().map(|w| w.digest).collect();
    let zeros = checkpoint
        .iter()
        .map(|w| (w.header.clone(), w.data.len()))
        .collect();
    let files = side_by_side(checkpoint, |w| {
        CheckpointFile::check(w.header, w.data, &w.digest).map_err(|e| format!("{}: {e:?}", w.name))
    })?;
    let origins = origins_that_may_run(&plans.deployment, &plans.origins)?;
    let plans: ReadPlans = plans.into();
    Ok(Small {
        gpus,
        plans,
        model,
        origins,
        kernels,
        picks,
        library: matrix_files
            .into_iter()
            .map(|f| (f.name, sha256(&f.bytes), f.bytes))
            .map(|(n, d, b)| (n, b, d))
            .collect(),
        rccl: (rccl, loads),
        bands: bands.ok_or("the pins name no band table")?,
        files,
        zeros,
        pins,
    })
}

/// A collective as a device is asked to load it (`HipGroupJoinRequest::loads`), and its launch
/// digest.
type Collective = ((u8, i32), [u8; 32]);

/// RCCL's pin and the collectives of the MI210's kernel table, each once. They have no stand-in:
/// the fake RCCL says it is the pinned one.
fn collectives() -> Result<([u8; 32], Vec<Collective>), String> {
    let dir = Path::new(KERNELS).join("rccl/manifests");
    let (mut out, mut pin) = (vec![], [0; 32]);
    for f in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let bytes =
            std::fs::read(f.map_err(|e| e.to_string())?.path()).map_err(|e| e.to_string())?;
        let r = coll_row(&bytes)?;
        let (call, dtype, ranks) = manifest_call(&bytes)?;
        let op = match (call, ranks) {
            (CollOp::AllReduceSum, 2) => 0,
            (CollOp::AllGather, 2) => 1,
            (CollOp::Broadcast { root: 0 }, 2) => 2,
            _ => {
                return Err(format!(
                    "{}: a collective that no device of two is asked to load",
                    r.entry
                ))
            }
        };
        let m = parse_manifest(&bytes).map_err(|e| format!("{}: {e:?}", r.entry))?;
        pin = decode_sha256(&bytes, m.code_sha256).ok_or(format!("{}: no pin", r.entry))?;
        out.push(((op, dtype), r.digest));
    }
    out.sort_unstable();
    out.dedup();
    Ok((pin, out))
}

fn bytes(files: Vec<NamedFile>) -> Vec<NamedBytes> {
    files.into_iter().map(|f| (f.name, f.bytes)).collect()
}

/// The files of a checkpoint.
type Checkpoint = Vec<WeightBytes>;

/// The most files that are hashed at once.
const THREADS: usize = 8;

/// `of` of each, [`THREADS`] at once, in their order.
fn side_by_side<T: Send, U: Send>(
    all: Vec<T>,
    of: impl Fn(T) -> Result<U, String> + Sync,
) -> Result<Vec<U>, String> {
    let (mut all, mut done) = (all.into_iter(), vec![]);
    loop {
        let some: Vec<T> = all.by_ref().take(THREADS).collect();
        if some.is_empty() {
            return Ok(done);
        }
        let more = std::thread::scope(|s| {
            let each: Vec<_> = some.into_iter().map(|x| s.spawn(|| of(x))).collect();
            each.into_iter()
                .map(|t| t.join().unwrap_or_else(|_| Err("a thread panicked".into())))
                .collect::<Vec<_>>()
        });
        for x in more {
            done.push(x?);
        }
    }
}

/// A checkpoint of zeros with the tensors of the model: one file, or one for each where the model's
/// lie apart.
fn zeros(built: &Built) -> Result<Checkpoint, String> {
    let m = model_of(built.reference.data.clone());
    let all: Vec<(&str, &CheckpointTensorData)> = m
        .weights
        .iter()
        .flat_map(|w| w.tensors.iter().map(move |t| (w.dtype.as_str(), t)))
        .collect();
    if !built.apart {
        return Ok(vec![zeros_in("zeros.safetensors".into(), &all)?]);
    }
    side_by_side(all.iter().enumerate().collect(), |(i, t)| {
        zeros_in(format!("{i:03}.safetensors"), &[*t])
    })
}

/// The file `name` with these tensors, each with its type, all zeros.
fn zeros_in(
    name: String,
    tensors: &[(&str, &CheckpointTensorData)],
) -> Result<WeightBytes, String> {
    let (mut listed, mut end) = (vec![], 0);
    for (dtype, CheckpointTensorData { name, shape }) in tensors {
        let from = end;
        end += shape.iter().product::<u64>() * if *dtype == "F32" { 4 } else { 2 };
        let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
        let shape = shape.join(",");
        listed.push(format!(
            r#""{name}":{{"dtype":"{dtype}","shape":[{shape}],"data_offsets":[{from},{end}]}}"#
        ));
    }
    let text = format!("{{{}}}", listed.join(","));
    let header = [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat();
    let data = vec![0; usize::try_from(end).map_err(|e| e.to_string())?];
    let digest = digest_of(&header, &data).ok_or("too long")?;
    Ok(WeightBytes {
        name,
        header,
        data,
        digest,
    })
}

impl Small {
    /// The same with its deployment changed by `edit`, which is also given the load plan's number,
    /// and with the contracts of the changed plans among the made-up kernels.
    ///
    /// # Errors
    /// The deployment has no load plan, or a contract that no made-up kernel can have.
    pub fn changed(
        mut self,
        edit: impl FnOnce(&mut DeploymentData, usize),
    ) -> Result<Self, String> {
        let load = self.load()?;
        edit(&mut self.plans.deployment, load);
        self.origins = made_up::origins(&self.plans.deployment)?;
        Ok(self)
    }

    /// The same with these origins.
    pub fn with_origins(self, origins: Vec<Option<DeclarationOriginWire>>) -> Self {
        Small { origins, ..self }
    }

    /// What names each contract of its plans among the made-up kernels.
    pub fn origins(&self) -> &[Option<DeclarationOriginWire>] {
        &self.origins
    }

    /// The rows of its GPUs, rank 0's first.
    pub fn gpus(&self) -> &'static [u64] {
        &four::FOUR[..self.gpus]
    }

    /// The builder's plans: each one's role and homes, and the deployment.
    pub fn plans(&self) -> &ReadPlans {
        &self.plans
    }

    /// The deployment, as the plan verifier reads it.
    pub fn data(&self) -> &DeploymentData {
        &self.plans.deployment
    }

    /// The plan that loads the weights.
    ///
    /// # Errors
    /// The deployment has none.
    pub fn load(&self) -> Result<usize, String> {
        load_of(&self.plans.built.plans)
    }

    /// The collectives that the plans launch, as a device is asked to load them, in order: found by
    /// the kernel table's manifests.
    pub fn collectives(&self) -> &[(u8, i32)] {
        &self.rccl.1
    }

    /// The files of the checkpoint once more, for a session, which takes them for good.
    ///
    /// # Errors
    /// A file that is not zeros behind its header.
    pub fn own_files(&self) -> Result<Vec<CheckpointFile<Safetensors>>, String> {
        side_by_side(
            self.zeros.iter().zip(&self.pins).collect(),
            |((header, len), pin)| {
                CheckpointFile::check(header.clone(), vec![0; *len], pin)
                    .map_err(|e| format!("{e:?}"))
            },
        )
    }

    /// The files of the checkpoint, all zeros, and their pins.
    pub fn files(&self) -> (&[CheckpointFile<Safetensors>], &[[u8; 32]]) {
        (&self.files, &self.pins)
    }

    /// **The plan verifier's answer** on the plans and the origins of their contracts.
    ///
    /// # Errors
    /// Its refusal.
    pub fn verified(&self) -> Result<VerifiedDeployment<'_, Linked>, String> {
        verify_deployment::<Linked>(&self.model, self.data(), &origins_of(self.origins.clone()))
            .map_err(|e| format!("the plan verifier: {e:?}"))
    }

    /// **Its GPUs, ready for `OpenedDevices::open`**: the stand-in kernels and picks that the plans
    /// launch, and for two GPUs one group with the plans' collectives, all of one session, a step
    /// of which may take `step_limit_secs`. Each call makes new fake GPUs.
    ///
    /// # Errors
    /// A fake that did not open.
    pub fn openers(&self, step_limit_secs: u32) -> Result<Vec<AtDevice<HipOpener>>, String> {
        self.openers_edited(step_limit_secs, |_| {})
    }

    /// [`Small::openers`] with the driver's entry points as `edit` leaves them.
    ///
    /// # Errors
    /// As [`Small::openers`].
    pub fn openers_edited(
        &self,
        step_limit_secs: u32,
        edit: fn(&mut CoreSyms),
    ) -> Result<Vec<AtDevice<HipOpener>>, String> {
        // One GPU has no group; its library stays unused.
        let nranks = u32::try_from(self.gpus.max(2)).map_err(|e| e.to_string())?;
        let library = Arc::new(fake_collectives_for(nranks, self.bands, self.rccl.0)?);
        let id = library
            .unique_id()
            .map_err(|e| format!("no group id: {e:?}"))?
            .to_vec();
        let gpu = |rank: usize| {
            let ordinal = i32::try_from(rank).map_err(|e| e.to_string())?;
            register_kernels_on(ordinal, &self.kernels);
            fake_device_edited(ordinal, &self.library, edit)
        };
        let devs = (0..self.gpus().len())
            .map(gpu)
            .collect::<Result<Vec<_>, String>>()?;
        // One watch over all of them, as a target's startup makes it.
        let (devs, watched) = one_session(devs, step_limit_secs);
        watched.map_err(|code| format!("the session's watch: {code}"))?;
        let opener = |(rank, (dev, row)): (u32, (_, &u64))| {
            let at = RankOf { rank, nranks };
            let group = HipGroupJoinRequest {
                library: Arc::clone(&library),
                id: id.clone(),
                at,
                loads: self.rccl.1.clone(),
            };
            let group = (self.gpus > 1).then_some(group);
            let (kernels, picks) = (self.kernels.clone(), self.picks.clone());
            AtDevice {
                device_id: *row,
                home: HOST,
                opener: HipOpener::new(dev, kernels, picks, group, Ghost::assume_new()),
            }
        };
        Ok((0..)
            .zip(devs.into_iter().zip(self.gpus()))
            .map(opener)
            .collect())
    }
}
