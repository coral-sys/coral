//! **A small whole model for the MI210's startup** ([`config`]): Llama 3.1 8B's configuration with
//! fewer layers, tokens and feed-forward columns, its one-GPU plans for one step of a request in
//! each record ([`A_STEP_EACH`]), and a checkpoint of zeros that holds every weight: 0.2 GB in
//! place of 16 GB.
//!
//! The kernels are compiled for a vocabulary of 128,256 and 14,336 feed-forward columns, and the
//! catalog's entries state both as numbers. `cut_catalog` states `VOCAB` and `FFN` in their place:
//! in what an entry covers, and in the contract it builds. No
//! kernel has these widths, and the fake GPU runs none, so no test on it says anything about one. Nothing here is taken on trust:
//! the plan verifier checks the changed contracts against the small model's graph. The other widths stay the served model's: the
//! rows of 4096, the heads, the pages (of 32 layers, which the kernels are built for), the step classes and the kernels' choice.
use crate::stand_in::{declare, make, make_with, StandIn, KERNELS};
use coral_backend_gpu_init::Pins;
use coral_test_plans::llama::catalog as served;
use coral_planner_lm::plan::frame::Home;
use coral_plan_schema::planned::{CopyPages, Placement, PlannedDeployment};
use coral_planner_lm::plan::{add_moves, PlanRole, Plans};
use coral_plan_schema::data::*;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::kernel::{
    KernelBuild, BuiltWire, KernelCatalogWire, NeedWire, BatchBucketWire, WordRuleWire,
};
use coral_plan_schema::open::{
    FileGroup, OpenConfig, SessionConfig, StoreConfigWire, TableConfigWire, WeightBytes,
};
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::select::SelectError;
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of, TokenModel};
use coral_model_llama31::{tp2::HALVES, Llama31};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_server_startup::{Application, BootConfig, token_settings, DecodeRule, Options};
use coral_llama31_mi210::{MI210, MI210_TWO};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::llama::EIGHT_B;
use std::path::Path;
use std::sync::LazyLock;

/// The small model's tokens and feed-forward columns. Each has a prime that no other number of the
/// plans has (13 and 11), as the served ones do (167 and 7), so a number says which width it was
/// made from.
pub const VOCAB: u64 = 832;
const FFN: u64 = 704;
const SERVED_VOCAB: u64 = 128_256;
const SERVED_FFN: u64 = 14_336;
/// The layers of the small model, and those that a page of the kernels holds.
const LAYERS: u64 = 2;
const SERVED_LAYERS: u64 = 32;

/// **The config that opens, and what its target is held to**: [`config`] over the stand-in files of
/// this checkout.
///
/// # Errors
/// As [`files`], [`config`] and [`declare`].
pub fn right() -> Result<(OpenConfig, Pins), String> {
    let made = make(Path::new(KERNELS))?;
    let mut c = config(&made)?;
    declare(&mut c)?;
    Ok((c, made.pins()))
}

/// **The stand-in files for a session over the small model**: this checkout's, with the small
/// widths in the matrices of each product, and one file of the library. The backend refuses a
/// product whose buffers do not hold its file's matrices, so a session over the served ones
/// ([`right`]) would capture no graph.
///
/// # Errors
/// As [`make_with`].
pub fn files() -> Result<StandIn, String> {
    make_with(Path::new(KERNELS), 1, matrices)
}

/// `manifest`, of a hipBLASLt product, with the small widths in its matrices.
pub(crate) fn matrices(manifest: &str) -> String {
    let word = |w: &str| {
        let mut x = w.parse().ok()?;
        cut(&mut x);
        Some(x.to_string())
    };
    let words = |of: &str| {
        of.split(' ')
            .map(|w| word(w).unwrap_or_else(|| w.to_string()))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let line = |l: &str| match l.strip_prefix("family lt-matrix ") {
        Some(of) => format!("family lt-matrix {}\n", words(of)),
        None => format!("{l}\n"),
    };
    manifest.lines().map(line).collect()
}

/// `text`, the `config.json` of a small Llama, with a token of its own vocabulary as the end of a
/// text, where the published one has 128001. A server refuses an end that its model has not.
///
/// # Errors
/// `text` does not say that token once.
pub fn with_an_end(text: &str) -> Result<String, String> {
    let end = r#""eos_token_id":128001"#;
    match text.matches(end).count() {
        1 => Ok(text.replace(end, &format!(r#""eos_token_id":{}"#, VOCAB - 1))),
        n => Err(format!("the published configuration says {end} {n} times")),
    }
}

/// The small model's configuration with this many layers, a `config.json`.
///
/// # Errors
/// The published one does not say each changed number once.
pub fn text_of(layers: u64) -> Result<String, String> {
    let small = [
        ("num_hidden_layers", SERVED_LAYERS, layers),
        ("vocab_size", SERVED_VOCAB, VOCAB),
        ("intermediate_size", SERVED_FFN, FFN),
    ];
    let mut text = EIGHT_B.to_string();
    for (key, served, small) in small {
        let old = format!("\"{key}\":{served}");
        if text.matches(&old).count() != 1 {
            return Err(format!(
                "the published configuration does not say {old} once"
            ));
        }
        text = text.replace(&old, &format!("\"{key}\":{small}"));
    }
    Ok(text)
}

/// **The config that opens the small model on one GPU**, with the stand-in files `made`: whole, so
/// that a test changes one thing. The weights are zeros, a file for each tensor.
///
/// # Errors
/// The model, or its plans, were not built: why.
pub fn config(made: &StandIn) -> Result<OpenConfig, String> {
    let text = text_of(LAYERS)?;
    Ok(whole(made, &text, None, &[])?.open)
}

/// **The small model with all that a test needs to run it**: what opens, the session over it, and
/// what each of its plans takes.
pub struct SmallModel {
    /// The config that opens.
    pub open: OpenConfig,
    /// What a session over it is started with. Each number is another one, so a test sees which it
    /// was.
    pub session: SessionConfig,
    /// The requests and steps that each plan takes; `None` for one that runs no step of a request.
    pub classes: Vec<Option<BatchBucketWire>>,
    /// Whether each plan has a pick table.
    pub picks: Vec<bool>,
    /// The buffers that the first plan has in the page pool.
    pub pool: Vec<usize>,
}

/// **The step classes kept of the many that the builder has** for a session, as (requests, steps):
/// to open them all takes three times as long.
pub const CLASSES: [(u64, u64); 4] = [(1, 1), (2, 2), (32, 64), (1, 256)];

/// The small model whole, over the stand-in files `made`, with the plans of [`CLASSES`] alone.
///
/// # Errors
/// As [`config`].
pub fn all(made: &StandIn) -> Result<SmallModel, String> {
    whole(made, &text_of(LAYERS)?, Some(&CLASSES), &[])
}

/// **[`all`] with one layer**: half the weights, and every startup hashes them all. For a test that
/// asks nothing of what one layer hands to the next.
///
/// # Errors
/// As [`config`].
pub fn all_of_one_layer(made: &StandIn) -> Result<SmallModel, String> {
    whole(made, &text_of(1)?, Some(&CLASSES), &[])
}

/// **[`all_of_one_layer`] with the plans that copy pages** after all others: out to the host's
/// memory, one for each number of pages in `out`, and one of one page back.
///
/// # Errors
/// As [`config`].
pub fn one_layer_that_copies(made: &StandIn, out: &[u64]) -> Result<SmallModel, String> {
    whole(made, &text_of(1)?, Some(&CLASSES), out)
}

/// The model that `text` describes, with a file of zeros for each weight, and the plans of
/// `classes`, or all; with those that copy as many pages as `out` says, if it says any.
fn whole(
    made: &StandIn,
    text: &str,
    classes: Option<&[(u64, u64)]>,
    out: &[u64],
) -> Result<SmallModel, String> {
    let mut x = of(made, text, &cut_catalog(served(), build), classes, out)?;
    let c = &mut x.open;
    let zeros = |(w, t): (
        &coral_plan_schema::model::WeightSourceWire,
        &coral_plan_schema::model::CheckpointTensorWire,
    )| {
        let bytes = t.shape.iter().product::<u64>() * if w.dtype == "F32" { 4 } else { 2 };
        let data = vec![0; usize::try_from(bytes).map_err(|e| format!("{}: {e}", t.name))?];
        Ok(tensor(&t.name, &w.dtype, &t.shape, data))
    };
    let named = c
        .model
        .weights
        .iter()
        .flat_map(|w| w.tensors.iter().map(move |t| (w, t)));
    c.weights = named.map(zeros).collect::<Result<_, String>>()?;
    Ok(x)
}

/// The served Llama 3.1 8B on one GPU, whole but for its weights, of which it has none. With 16 GB
/// of zeros for them it opens too, but that takes too long for a test.
///
/// # Errors
/// As [`config`].
pub fn served_without_weights(made: &StandIn) -> Result<OpenConfig, String> {
    Ok(of(made, EIGHT_B, &served(), None, &[])?.open)
}

/// Drops the serving plans of every class not in `classes`, and the contracts that only they used,
/// with their origins.
pub fn keep(plans: &mut Plans, classes: &[(u64, u64)]) {
    let kept = |r: &PlanRole| !matches!(r, PlanRole::Serving(c) if !classes.contains(&(c.requests, c.tokens)));
    let kept: Vec<bool> = plans.plans.iter().map(|p| kept(&p.role)).collect();
    let mut each = kept.iter();
    plans.plans.retain(|_| each.next() == Some(&true));
    let mut each = kept.iter();
    let d = &mut plans.deployment;
    d.plans.retain(|_| each.next() == Some(&true));
    let mut number = std::collections::BTreeMap::new();
    for u in d.plans.iter_mut().flat_map(|p| &mut p.units) {
        let next = number.len() as u64;
        u.contract.0 = *number.entry(u.contract.0).or_insert(next);
    }
    let mut old: Vec<_> = std::mem::take(&mut d.contracts)
        .into_iter()
        .map(Some)
        .collect();
    let mut order: Vec<(u64, u64)> = number.into_iter().map(|(was, is)| (is, was)).collect();
    order.sort_unstable();
    d.contracts = order
        .iter()
        .filter_map(|(_, was)| {
            old.get_mut(usize::try_from(*was).ok()?)
                .and_then(Option::take)
        })
        .collect();
    // Each contract's origin goes with it: the start asks the card's table by them.
    let mut old = std::mem::take(&mut plans.origins);
    let mut origin = |was: u64| {
        old.get_mut(usize::try_from(was).ok()?)
            .and_then(Option::take)
    };
    plans.origins = order.iter().map(|(_, was)| origin(*was)).collect();
}

/// The config of the model that `text` describes, with the kernels of `catalog` and no weights; and
/// that of a session over it.
fn of(
    made: &StandIn,
    text: &str,
    catalog: &KernelCatalogWire,
    classes: Option<&[(u64, u64)]>,
    out: &[u64],
) -> Result<SmallModel, String> {
    let built: Planned<Plans> = planned_on(1, &A_STEP_EACH, text, catalog, a_step_each)?;
    let (reference, at, mut plans): (_, _, Plans) = (built.reference, built.at, built.plans);
    if let Some(classes) = classes {
        keep(&mut plans, classes);
    }
    if !out.is_empty() {
        add_moves(&mut plans, out, &[1]).map_err(|e| format!("the plans that copy: {e:?}"))?;
    }
    let session = session_of(&plans, &at)?;
    let class = |r: &PlanRole| {
        if let PlanRole::Serving(c) = r {
            Some(*c)
        } else {
            None
        }
    };
    let classes = plans.plans.iter().map(|p| class(&p.role)).collect();
    let picks = plans.plans.iter().map(|p| p.has_pick_table).collect();
    let first = plans.plans.first().ok_or("no plan")?;
    let pool = first
        .homes
        .iter()
        .filter(|(_, h, _)| matches!(h, Home::Pool(_)));
    let pool = pool
        .map(|(_, _, b)| usize::try_from(b.0).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let load = plans
        .plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .ok_or("no load plan")? as u64;
    let mut plan = plans.deployment;
    // As the server does: the objects that the plan launches, and no other of the table.
    let wanted = A_STEP_EACH
        .card
        .kernels
        .objects_of(&plan, &made.kernel_manifests);
    let objects: Vec<_> = made
        .objects
        .iter()
        .filter(|o| wanted.contains(&o.name))
        .cloned()
        .collect();
    made.rename(&mut plan);
    let group = |name: &str, files: &[_]| FileGroup {
        name: name.into(),
        files: files.to_vec(),
    };
    let open = OpenConfig {
        weights: vec![],
        model: reference.data,
        plan,
        declaration_origins: plans.origins,
        files: vec![
            group("kernel manifests", &made.kernel_manifests),
            group("code objects", &objects),
            group("pick manifests", &made.pick_manifests),
            group("ROCm closure", &made.runtime_files),
            group("hipBLASLt", &made.matrix_files),
        ],
        load_plan: load,
        input_token_shape: vec![],
        argument_places: vec![],
        devices: vec![0],
        host_memory_bytes: u64::MAX,
        step_limit_secs: 60,
        checkpoint_check_threads: 2,
    };
    Ok(SmallModel {
        open,
        session,
        classes,
        picks,
        pool,
    })
}

/// A model's plans, before any file of the GPU is made: those of a planner, or as a start gets
/// them.
pub(crate) struct Planned<P> {
    /// The model.
    pub reference: ReferenceModelWire,
    /// The plans.
    pub plans: P,
    at: Placement,
}

/// The plans of the model that `text` describes on one GPU of `target`, as a start gets them from
/// the target, with the kernels of `catalog`; but for the plans that copy pages to the host's
/// memory, which are left out: the pages here are those of one request.
pub(crate) fn planned(
    target: &Application,
    text: &str,
    catalog: &KernelCatalogWire,
) -> Result<Planned<PlannedDeployment>, String> {
    as_started(1, target, text, catalog)
}

/// [`planned`], on `gpus` GPUs.
pub(crate) fn as_started(
    gpus: usize,
    target: &Application,
    text: &str,
    catalog: &KernelCatalogWire,
) -> Result<Planned<PlannedDeployment>, String> {
    planned_on(gpus, target, text, catalog, |source, m, kernels, at| {
        (target.plans)(source, m, kernels, at, &CopyPages::default())
    })
}

/// The plans that `build` makes of the model that `text` describes, where `target` places it on
/// `gpus` GPUs.
pub(crate) fn planned_on<P>(
    gpus: usize,
    target: &Application,
    text: &str,
    catalog: &KernelCatalogWire,
    build: impl FnOnce(ConfigReader, &TokenModel, &KernelCatalogWire, &Placement) -> Result<P, String>,
) -> Result<Planned<P>, String> {
    let world = target.config.world;
    if world.devices != gpus {
        return Err(format!("the target does not serve on {gpus} GPUs"));
    }
    let options = Options::default();
    let mut sizing = target.sizing(text.as_bytes(), &options, None)?;
    sizing.catalog = catalog.clone();
    // A target whose start counts its pages has no number for a small model: those of the longest
    // request.
    let longest = sizing.model.max_context_tokens.div_ceil(world.page_rows);
    let pages = world.max_pages.map_or(longest, |n| n * gpus as u64);
    let at = sizing.placement(pages, false)?;
    let model = sizing.model;
    let plans = build(sizing.source, &model, catalog, &at)?;
    Ok(Planned {
        reference: model.reference,
        plans,
        at,
    })
}

/// The session that `plans` take, with the pages and rows of `at`. The block table's size is read
/// off the first plan that writes it, whose buffer has 4 bytes for an entry.
fn session_of(plans: &Plans, at: &Placement) -> Result<SessionConfig, String> {
    let [store] = &plans.stores[..] else {
        return Err(format!("{} stores of pages, not one", plans.stores.len()));
    };
    let table = store.table.as_str();
    let writes = |r: &PlanRole| matches!(r, PlanRole::Update { .. });
    let updates: Vec<usize> = (0..)
        .zip(&plans.plans)
        .filter(|(_, p)| writes(&p.role))
        .map(|(q, _)| q)
        .collect();
    let first = *updates.first().ok_or("no plan writes the block table")?;
    let home = Home::Shared(table.into());
    let buffer = plans.plans[first]
        .homes
        .iter()
        .find(|(_, h, _)| *h == home)
        .ok_or("no block table")?
        .2
         .0;
    let index = |x: u64| usize::try_from(x).map_err(|e| e.to_string());
    let frame = &plans.deployment.plans[first].frame;
    let buffer = &frame.buffers[index(buffer)?];
    let from = index(buffer.first)?;
    let tiles = &frame.allocs[index(buffer.alloc)?].tiles[from..from + index(buffer.count)?];
    let bytes =
        u64::try_from(tiles.iter().map(|t| t.constant).sum::<i64>()).map_err(|e| e.to_string())?;
    let (units, width) = (
        *at.pages.first().ok_or("no store of pages")?,
        bytes / 4 / at.slots,
    );
    Ok(SessionConfig {
        name: b"small".to_vec(),
        max_request_tokens: units.min(width) * at.rows_per_page,
        stores: vec![StoreConfigWire {
            units,
            reserved_pages: 0,
            parts: 1,
            cells_per_unit: at.rows_per_page,
            table: Some(TableConfigWire {
                requests: at.slots,
                max_units_per_request: width,
                update_plans: updates.into_iter().map(|q| q as u64).collect(),
            }),
            steps_read: None,
            pass_rows: false,
        }],
        store_by_cache: vec![],
        max_live_requests: 9,
        max_unread_outputs: 65,
        max_submissions_in_flight: 1,
        side_by_side_tokens: 0,
        max_pinned_host_bytes: 1 << 32,
        max_remembered_aux_inputs: 16,
        salt: 5,
        request_slots: at.slots,
        host_cache_sizes: Default::default(),
    })
}

/// A checkpoint file of one tensor, `<name>.safetensors`, cut after its header and pinned as it is.
pub fn tensor(name: &str, dtype: &str, shape: &[u64], data: Vec<u8>) -> WeightBytes {
    // The checked reader takes a header without spaces.
    let shape = format!("{shape:?}").replace(' ', "");
    let head = format!(
        r#"{{"{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[0,{}]}}}}"#,
        data.len()
    );
    let header = [&(head.len() as u64).to_le_bytes()[..], head.as_bytes()].concat();
    let mut file = WeightBytes {
        name: format!("{name}.safetensors"),
        header,
        data,
        digest: [0; 32],
    };
    pin(&mut file);
    file
}

/// Pins `file` as it is now: for a test that changes a weight and not its pin alone.
pub fn pin(file: &mut WeightBytes) {
    file.digest = file_digest(&[&file.header[..], &file.data[..]].concat());
}

/// **Llama 3.1 on the MI210s under the rule that keeps one step of a request in each record**, with
/// plans of its own: what the tests of the engine under that rule open. No server on this card runs
/// that rule: `coral serve mi210` judges draft tokens, by the same list of kernels, and the tests
/// that start it are named in `served-targets.tsv`.
pub const A_STEP_EACH: Application = Application {
    model: &Llama31,
    catalog: served,
    plans: |source, m, kernels, at, copies| a_step_each(source, m, kernels, at)?.planned(copies),
    config: BootConfig {
        rules: &[DecodeRule {
            id: SAMPLE_ONE,
            vocab: vocab_of,
            settings: token_settings,
        }],
        ..MI210.config
    },
    ..MI210
};

/// The same on two of them.
pub const A_STEP_EACH_ON_TWO: Application = Application {
    config: BootConfig {
        world: MI210_TWO.config.world,
        ..A_STEP_EACH.config
    },
    ..A_STEP_EACH
};

/// The planner of [`A_STEP_EACH`].
///
/// # Errors
/// The builder's own word.
pub fn a_step_each(
    _: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    plans_on_gpus(model, &Parallelism::of(&[1, 2], &HALVES), catalog, at)
        .map_err(|e| format!("plan builder: {e:?}"))
}

/// The served number that `x` of the small model stands for.
fn grown(x: u64) -> u64 {
    match x {
        x if x.is_multiple_of(VOCAB) => x / VOCAB * SERVED_VOCAB,
        x if x.is_multiple_of(FFN) => x / FFN * SERVED_FFN,
        x => x,
    }
}

/// `x` is `width` times a number of rows, columns or bytes: these have no prime but 2 and 3. A
/// workspace that is a multiple of a width by chance has another.
fn made_of(x: u64, width: u64) -> bool {
    let mut times = x / width;
    while times > 0 && (times.is_multiple_of(2) || times.is_multiple_of(3)) {
        times /= if times.is_multiple_of(2) { 2 } else { 3 };
    }
    x.is_multiple_of(width) && times == 1
}

/// The small model's number for `x` of a served contract: a multiple of a width, or the last token.
fn cut(x: &mut u64) {
    *x = match *x {
        x if x == SERVED_VOCAB - 1 => VOCAB - 1,
        x if made_of(x, SERVED_VOCAB) => x / SERVED_VOCAB * VOCAB,
        x if made_of(x, SERVED_FFN) => x / SERVED_FFN * FFN,
        x => x,
    };
}

fn cut_int(x: &mut i64) {
    let mut size = x.unsigned_abs();
    cut(&mut size);
    *x = x.signum() * size as i64;
}

fn linear(l: &mut LinearWire) {
    cut_int(&mut l.constant);
    l.terms.iter_mut().for_each(|(k, _)| cut_int(k));
}

fn affine(a: &mut AffineWire) {
    linear(&mut a.linear);
    for (k, w) in &mut a.words {
        cut_int(k);
        linear(&mut w.index);
    }
}

/// The terms of a box: its bounds and its guards.
fn region(bounds: &mut [LinearWire], guards: &mut [AffineWire]) {
    bounds.iter_mut().for_each(linear);
    guards.iter_mut().for_each(affine);
}

fn view(v: &mut ViewWire) {
    region(&mut v.bounds, &mut v.guards);
    v.cells
        .iter_mut()
        .chain(&mut v.write_units)
        .for_each(|c| affine(&mut c.offset));
}

fn pinned(p: &mut Option<PinWire>) {
    if let Some(p) = p {
        p.guards.iter_mut().for_each(affine);
        linear(&mut p.count);
    }
}

fn target(t: &mut TargetWire) {
    [&mut t.group, &mut t.index, &mut t.element]
        .into_iter()
        .for_each(affine);
    pinned(&mut t.pin);
}

fn fact(a: &mut AssertWire) {
    match a {
        AssertWire::Stores { view: v, target: t } => {
            view(v);
            target(t);
        }
        AssertWire::AllHold {
            bounds,
            guards,
            conclusion: x,
            ..
        }
        | AssertWire::Distinct {
            bounds,
            guards,
            value: x,
            ..
        } => {
            region(bounds, guards);
            affine(x);
        }
        AssertWire::Apart { left, right } => {
            for f in [left, right] {
                region(&mut f.bounds, &mut f.guards);
                affine(&mut f.value);
            }
        }
    }
}

/// The widths of `c`, in its views, facts, values and arguments. A launch's grid stays: it is the
/// served kernel's.
fn contract(c: &mut ContractWire) {
    for e in &mut c.events {
        e.reads.iter_mut().chain(&mut e.writes).for_each(view);
        e.int_pre.iter_mut().chain(&mut e.int_post).for_each(fact);
        for a in e.launches.iter_mut().flat_map(|l| &mut l.args) {
            if let ArgWire::Ptr { offset: x, .. } | ArgWire::Scalar { value: x, .. } = a {
                affine(x);
            }
        }
    }
    affine(&mut c.items);
    for p in &mut c.inputs {
        view(&mut p.view);
        affine(&mut p.members);
        p.zero.iter_mut().for_each(affine);
        pinned(&mut p.pin);
    }
    c.body.iter_mut().for_each(|n| affine(&mut n.len));
    for o in &mut c.outputs {
        view(&mut o.view);
        o.live.iter_mut().for_each(affine);
        pinned(&mut o.pin);
    }
}

/// How a catalog's entries answer.
pub(crate) type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;

/// The MI210's answer for the small model.
fn build(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    static SERVED: LazyLock<KernelCatalogWire> = LazyLock::new(served);
    cut_build(&SERVED, need)
}

/// What the entry of `served` for `need` builds, with the small widths: the entry is asked for the
/// served widths, which it covers.
pub(crate) fn cut_build(
    served: &KernelCatalogWire,
    need: &NeedWire<'_>,
) -> Result<BuiltWire, &'static str> {
    let mut policy = need.policy.clone();
    policy
        .ops
        .iter_mut()
        .flat_map(|r| &mut r.attributes)
        .for_each(|w| *w = grown(*w));
    let mut asked = NeedWire {
        policy: &policy,
        ..need.clone()
    };
    asked.ops.iter_mut().for_each(|o| o.len = grown(o.len));
    let mut built = match served.select(&asked) {
        Ok(pick) => pick.built,
        Err(SelectError::NotBuilt(_, why)) => return Err(why),
        Err(_) => return Err("no served entry covers the need at the served widths"),
    };
    let served = built.contract.clone();
    contract(&mut built.contract);
    let b = &mut built.binding;
    affine(&mut b.item_group);
    affine(&mut b.item_index);
    b.inputs.iter_mut().chain(&mut b.outputs).for_each(target);
    cut_buffers(&served, &mut built, cut);
    Ok(built)
}

/// The bytes of `built`'s buffers by `cut`, where a view of one has another width than in the
/// contract `served`, or none speaks of it. A buffer whose views stay keeps its bytes: two rows of
/// values that lie in the rows of a product are 12,288 and 2,048 bytes long, which is the served
/// 14,336 by chance.
pub fn cut_buffers(served: &ContractWire, built: &mut BuiltWire, cut: impl Fn(&mut u64)) {
    let views = |c: &ContractWire| -> Vec<ViewWire> {
        let ports = c
            .inputs
            .iter()
            .map(|p| &p.view)
            .chain(c.outputs.iter().map(|o| &o.view));
        ports
            .chain(
                c.events
                    .iter()
                    .flat_map(|e| e.reads.iter().chain(&e.writes)),
            )
            .cloned()
            .collect()
    };
    let (old, new) = (views(served), views(&built.contract));
    for b in &mut built.buffers {
        let of = |v: &ViewWire| {
            v.cells
                .iter()
                .chain(&v.write_units)
                .any(|c| c.buffer == b.buffer)
        };
        let mut of_it = old.iter().zip(&new).filter(|(v, _)| of(v)).peekable();
        if of_it.peek().is_none() || of_it.any(|(old, new)| old != new) {
            b.bytes.iter_mut().for_each(&cut);
        }
    }
}

/// The catalog `all` for the small model: every entry, in the same order, at the small widths, each
/// answered by `build`.
pub(crate) fn cut_catalog(mut all: KernelCatalogWire, build: Build) -> KernelCatalogWire {
    for e in &mut all.entries {
        for p in &mut e.covers.ops {
            for w in p.words.iter_mut().chain([&mut p.len]) {
                match w {
                    WordRuleWire::Any => {}
                    WordRuleWire::Is(x) => cut(x),
                    WordRuleWire::OneOf(xs) => xs.iter_mut().for_each(cut),
                }
            }
        }
        e.build = KernelBuild::Whole(build);
    }
    all
}
