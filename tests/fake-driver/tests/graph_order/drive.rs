//! **The steps**: the running session of `coral serve` for one card ([`gpu::card`]), over the
//! target whose handles this program shares ([`crate::shared`]), takes one step of every size that
//! its plans have, each once for either of two sets of requests, on one GPU or on two. Every step's
//! calls are kept for each GPU, with where its bytes lie, and [`probe::run`] asks for them again.
#[path = "../support/v4_target.rs"]
#[allow(
    clippy::duplicate_mod,
    dead_code,
    unused_imports,
    reason = "the one path into the plans' tests: of that file only the planners' names are asked here, and the program of its own target has it too"
)]
mod v4_target;

/// How a step's draft tokens are dealt to its requests.
#[path = "dealt.rs"]
mod dealt;
use v4_target::planner_of::planner_of;
use crate::card::Backend;
use coral_runtime_requests::BatchIndex;
use crate::engine::aux_inputs::{kinds, values_made, Kind};
use crate::guard::{self, floats, is_plan, kept_regions, kernels, pool_of_buffer, writes, Asked};
use crate::probe::{self, Case, Kept, Made, Pools};
use crate::shared::{self, locked, Handle, Handles, Shared};
use crate::units::{self, Moves, Tables};
use crate::{gpu, say};
use coral_backend_gpu::device::probe::{ProbeCall, ProbeOp};
use coral_backend_gpu::pack::Slot;
use coral_plan_schema::data::{ArgWire, LaunchWire};
use coral_plan_schema::graph::Reach;
use coral_plan_schema::ids::BufferIxWire;
use coral_driver_ffi::RawAddr;
use coral_format_tensor::safetensors::Safetensors;
use crate::model::{host_kernel, Host, Library, Rule};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::frame::{Home, Side};
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};
use coral_plan_schema::planned::PagedStore;
use coral_plan_ir::data::{AssertData, BufferData, DeploymentData, PlanData};
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_plan_verifier::from_wire::deployment_of;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_units::key_plans::check_key_forms;
use coral_plan_schema::open::{StoreConfigWire, TargetConstants, WeightBytes};
use coral_plan_schema::read_config::read_config;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_server_worker::wire::{
    CallErrWire, InvocationIdWire, EndWire, NamedTensorWire, ReqIdWire, RequestSlot, RequestWire,
    BatchedRequestResultWire, ServerEndReason, StatesKept, StepIdWire, StreamItemWire, StoreIdWire,
    AuxiliaryInputKind,
};
use coral_server_worker::wire::PassValue;
use coral_server_worker::{BatchExecutor, DraftBatch, DraftRequest, Drafter, PrefixReuse};
use coral_server_command::{
    HashOf, NotServed, ServeTarget, Options, Pinned, OpenedServer, Say, TableFile,
};
use coral_runtime_serving::{
    RequestStream, RunningSession, ServingSession, MultiGpuLimits, TensorCodec, WordKindData,
};
use coral_server_startup::Setup;
use coral_test_plans::start::step_sizes;
use coral_runtime_requests::tensor::{of_u32s, words};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

type Session = RunningSession<
    Library<crate::card::Kernels>,
    Rule,
    Safetensors,
    Shared<gpu::Inner>,
    Host,
    RadixCache,
>;

/// The running session, and the request slots of its requests as the serving loop has them: they
/// have the pages, and say what each row reads.
pub(crate) struct Running {
    s: Session,
    request_slots: <Session as BatchExecutor>::ActiveRequests,
    /// The model keeps a state of each request, in a unit that a slot gets with its first page.
    recurrent_states: bool,
    /// For each store of pages, how many steps a step reads of it, if not all: a request gives the
    /// pages behind them back.
    backs: Vec<Option<u64>>,
    /// The most steps of a record.
    steps: usize,
    /// Who keeps the last page of a store until a request takes the last of its own there
    /// ([`Running::last_page_last`]).
    keeps: Vec<Keeps>,
    /// The most rows of a request in its pages, by the session's own config: those of its prompt
    /// and of its answer but for the last token, which no step takes in.
    longest: u32,
    /// Whether [`Running::stand_in`] is called. Only the planted run of its control does without
    /// it.
    stands: bool,
    /// The most tokens that a request asks for: [`TOKENS`] at first. The run of the steps sets
    /// twice that, and [`TOKENS`] more for each draft token that a plan takes behind one token.
    words: u32,
    /// The server's own drafter, where plans of its passes stand behind the steps: it writes each
    /// pass's block.
    drafter: Option<Arc<dyn Drafter>>,
    /// How many places behind a step's rows its passes may write for a request.
    past: u32,
    /// For each plan, how many graphs a record of it launches on each GPU ([`guard::graphs_due`]).
    graphs: Vec<Vec<usize>>,
    /// Whether requests with an equal beginning may share its pages, as the server's may: where a
    /// kernel is asked beside the longest text, of a model without states.
    reuses: bool,
    /// The beginning of the longest text, while it stays in ([`Running::keep_text`]).
    text: Option<KeptText>,
}

/// **The beginning of the longest text, which came in once**: the request that brought it in takes
/// no further step and holds its pages. A later one whose prompt begins so goes on behind it, by
/// the session's prefix cache, as the server lets it: it reads these pages, and takes in only what
/// comes after them.
struct KeptText {
    client: Client,
    tokens: Vec<u32>,
    /// The number of each store's last page.
    last_pages: Vec<u64>,
}

/// One request that takes no step and has a store's last page.
struct Keeps {
    store: usize,
    client: Client,
    /// How long the prompt of the request is that gets the page.
    long: usize,
    /// How many of its rows are in when its step has run. A prompt may go on after them: a value
    /// never ends one.
    rows: usize,
}

/// The request slots of [`Running::two`].
const ASIDE: usize = 2;

/// Tokens of a prompt that is decoded on: with the tokens of up to four decode steps it fits one
/// page.
const PROMPT: u32 = 12;
/// The unit of [`Running::words`], the most tokens that a request asks for, which is more than the
/// steps give. A request that is nearly as long as the session lets it be asks for what is left
/// there, at least one.
const TOKENS: u32 = 8;
/// **By what a request draws its tokens**, as the session takes it: the temperature, the top-k, the
/// top-p and the min-p, all but the top-k by the bits of an f32; and its seed, the lower half
/// first, if it names one. The session draws one for any other.
pub(crate) type Settings = ([u32; 4], Option<[u32; 2]>);
/// Always the most likely token: temperature 0 and top-k 0, top-p the float 1, min-p 0. The sampler
/// looks at no other setting then.
pub(crate) const GREEDY: Settings = ([0, 0, 0x3f80_0000, 0], None);
/// The decode steps, in the order in which they are taken: the first of their requests in a set of
/// 32, and how many. No request takes more than four.
const DECODES: [(usize, usize); 10] = [
    (0, 32),
    (0, 8),
    (8, 1),
    (9, 2),
    (11, 4),
    (15, 12),
    (0, 16),
    (8, 24),
    (27, 3),
    (24, 7),
];
static FOUND: OnceLock<Result<(), String>> = OnceLock::new();

/// What the run came to. `None`: it did not come so far.
pub fn found() -> Option<Result<(), String>> {
    FOUND.get().cloned()
}

fn said<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> String {
    move |e| format!("{what}: {e:?}")
}

/// What the card fixes for a plan.
fn fixed() -> TargetConstants {
    (gpu::card().card.root.constants)()
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

fn to_store(x: usize) -> StoreIdWire {
    StoreIdWire(u32::try_from(x).unwrap_or(u32::MAX))
}

fn to_batch_index(x: usize) -> BatchIndex {
    BatchIndex(u32::try_from(x).unwrap_or(u32::MAX))
}

/// `coral serve` of this card up to the serving loop, and the probe in its place.
pub struct Drive;

impl ServeTarget for Drive {
    fn name(&self) -> &'static str {
        gpu::card().name()
    }
    /// So that it never opens without the test flag.
    fn stand_ins(&self) -> &'static [&'static str] {
        &["a probe in the place of the serving loop, with a share of the GPU's handle"]
    }
    fn rules(&self) -> Vec<&'static str> {
        gpu::card().rules()
    }
    fn options(&self) -> Vec<&'static str> {
        gpu::card().options()
    }
    fn switches(&self) -> Vec<String> {
        gpu::card().switches()
    }
    fn find_device(&self, options: &Options<'_>, say: &mut Say<'_>) -> Result<(), String> {
        gpu::find_device(options, say)
    }
    fn sha256(&self) -> HashOf {
        gpu::card().sha256()
    }
    fn file_digest(&self) -> HashOf {
        gpu::card().file_digest()
    }
    fn tables(&self, dir: &Path) -> Result<Vec<TableFile>, String> {
        gpu::card().tables(dir)
    }
    fn open(
        &self,
        checkpoint: &Pinned,
        options: &Options<'_>,
        say: &mut Say<'_>,
    ) -> Result<Box<dyn OpenedServer>, NotServed> {
        let found = drive(checkpoint, options, say);
        let told = format!("the probe has ended, nothing is served: {found:?}");
        FOUND.set(found).map_err(|_| "a second run")?;
        Err(told.into())
    }
}

/// The plans of `coral serve` for this card, by the target's own function, with what the builder
/// says of them beside the config. `pages`: those of each store.
fn built(json: &[u8], pages: Vec<u64>, page_rows: u64, gpus: usize) -> Result<Plans, String> {
    let (fixed, card) = (fixed(), gpu::card());
    let world = Some(&card.config.world)
        .filter(|w| w.devices == gpus)
        .ok_or("no pair for so many GPUs")?;
    let placed = Placement {
        device_kind: fixed.device_kind,
        backend: fixed.backend,
        devices: (fixed.first_gpu..).take(gpus).collect(),
        rows_per_page: page_rows,
        pages,
        slots: fixed.max_requests,
        recurrent_states: world.recurrent_states,
        copy_digest: fixed.copy_digest,
        host_copy_digest: fixed.host_copy_digest.to_vec(),
        host_read_digest: fixed.host_read_digest.to_vec(),
        host_slice_digest: fixed.host_slice_digest.to_vec(),
    };
    let source =
        read_config(json).map_err(|e| format!("config.json: byte {}: {}", e.at, e.what))?;
    let model = card.model.read(source.clone()).map_err(said("the model"))?;
    planner_of(card)?(source, &model, &(card.catalog)(), &placed)
}

/// The pages of each store of pages, in the order of the model. The session has the stores as its
/// plans first name them, which may be another order: they are told apart by how much of a request
/// each keeps, and those that keep as much have as many pages.
fn pages_of(json: &[u8], stores: &[StoreConfigWire]) -> Result<Vec<u64>, String> {
    let source =
        read_config(json).map_err(|e| format!("config.json: byte {}: {}", e.at, e.what))?;
    let model = gpu::card().model.read(source).map_err(said("the model"))?;
    let paged = model.stores.iter().filter(|s| s.cells.is_none());
    let units = |back: Option<u64>| {
        let of: Vec<u64> = stores
            .iter()
            .filter(|s| s.steps_read == back)
            .map(|s| s.units)
            .collect();
        match of.first() {
            Some(one) if of.iter().all(|n| n == one) => Ok(*one),
            _ => Err(format!("the stores of the session that keep {back:?} steps have {of:?} pages, not one number")),
        }
    };
    paged.map(|s| units(s.steps_read)).collect()
}

/// A region of the pool: how many states it has, or `None` for one of pages; and the store that has
/// it.
type Region = (Option<u64>, u64);

/// For each region of the pool, in the order of the model: how many states it has, by the target's
/// own configuration for so many GPUs, or `None` for a region of pages; and the store that has it.
/// How many bytes a state has on a GPU is its plan's to say ([`probe::held_on`]).
fn regions_of(json: &[u8], states: Option<u64>) -> Result<Vec<Region>, String> {
    let source =
        read_config(json).map_err(|e| format!("config.json: byte {}: {}", e.at, e.what))?;
    let model = gpu::card().model.read(source).map_err(said("the model"))?;
    let state = |r: &coral_plan_schema::token_step::RegionWire| {
        let store = model
            .stores
            .get(to_usize(r.store))
            .ok_or("a region of no store")?;
        let units = store.cells.map(|_| {
            states.ok_or("a store of states, and the target does not say how many states")
        });
        Ok::<_, String>((units.transpose()?, r.store))
    };
    model.regions.iter().map(state).collect()
}

/// Whether a layer's part of a page is K and then V: so where the layers of each store of pages
/// keep as many bytes of a token. By the model, so that it is one answer for every GPU, whatever
/// regions it holds.
fn halves_of(json: &[u8]) -> Result<bool, String> {
    let source =
        read_config(json).map_err(|e| format!("config.json: byte {}: {}", e.at, e.what))?;
    let model = gpu::card().model.read(source).map_err(said("the model"))?;
    let paged = |r: &&coral_plan_schema::token_step::RegionWire| {
        model
            .stores
            .get(to_usize(r.store))
            .is_some_and(|s| s.cells.is_none())
    };
    let of: BTreeSet<(u64, u64)> = model
        .regions
        .iter()
        .filter(paged)
        .map(|r| (r.store, r.cell_bytes))
        .collect();
    let stores: BTreeSet<u64> = of.iter().map(|x| x.0).collect();
    Ok(of.len() == stores.len())
}

/// For each region of the pool, in the order of the model, for how many tokens it has one entry: 1
/// where it has a row of each. Where the graph reads of a value the ends of blocks alone, a step
/// writes one entry behind the last token of a block and nothing behind the others.
fn blocks_of(json: &[u8]) -> Result<Vec<u64>, String> {
    let source =
        read_config(json).map_err(|e| format!("config.json: byte {}: {}", e.at, e.what))?;
    let model = gpu::card().model.read(source).map_err(said("the model"))?;
    let mut out = vec![None; model.regions.len()];
    for (source, reach) in model
        .graph
        .nodes
        .iter()
        .flat_map(|n| &n.inputs)
        .filter(|(_, reach)| reach.reads_many_steps())
    {
        let region = model
            .region_of
            .get(to_usize(source.0))
            .copied()
            .flatten()
            .ok_or("a kept value of no region")?;
        let block = if let Reach::Ends(k) = reach { *k } else { 1 };
        let had = out
            .get_mut(to_usize(region))
            .ok_or("a region past the last")?
            .replace(block);
        if had.is_some_and(|b| b != block) {
            return Err(format!(
                "region {region} has an entry for {had:?} tokens and one for {block}"
            ));
        }
    }
    // A region that no step reads back holds a row of each token.
    Ok(out.into_iter().map(|b| b.unwrap_or(1)).collect())
}

/// A line for each tensor of a file: its name, the type of its numbers and its shape. `TENSORS`
/// asks for them, for whoever makes such a checkpoint.
fn tensors_of(file: &WeightBytes) -> Result<(), String> {
    let text = file
        .header
        .get(8..)
        .ok_or(format!("{}: no header", file.name))?;
    let all: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(text).map_err(|e| format!("{}: {e}", file.name))?;
    for (name, x) in all.iter().filter(|x| x.0 != "__metadata__") {
        say(&format!("TENSOR {name} {} {}", x["dtype"], x["shape"]));
    }
    Ok(())
}

/// A line for each kernel and each library product that the plans launch, once: its entry in the
/// card's table and its launch digest. For whoever holds the files of a start against them. A copy,
/// a host's launch and a collective have none.
fn kernels_of(plans: &Plans) {
    let launches = plans
        .deployment
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches);
    let used: BTreeSet<String> = launches
        .map(|l| l.digest.iter().map(|b| format!("{b:02x}")).collect())
        .collect();
    for (entry, digest) in crate::card::KERNELS.iter().filter(|k| used.contains(k.1)) {
        say(&format!("KERNEL {entry} {digest}"));
    }
}

/// The first part in which the plans `here` are others than `there`.
fn first_other(
    here: &coral_plan_schema::data::DeploymentWire,
    there: &coral_plan_schema::data::DeploymentWire,
) -> String {
    fn at<T: PartialEq>(a: &[T], b: &[T]) -> String {
        let k = a.iter().zip(b).position(|(a, b)| a != b);
        format!(
            "{} here, {} there, the first other one {k:?}",
            a.len(),
            b.len()
        )
    }
    let plan = here
        .plans
        .iter()
        .zip(&there.plans)
        .position(|(a, b)| a != b);
    let of_plan = plan.map(|k| {
        let (a, b) = (&here.plans[k], &there.plans[k]);
        let same = [
            ("units", a.units == b.units),
            ("entry", a.entry == b.entry),
            ("exit", a.exit == b.exit),
            ("frame.params", a.frame.params == b.frame.params),
            ("frame.allocs", a.frame.allocs == b.frame.allocs),
            ("frame.buffers", a.frame.buffers == b.frame.buffers),
        ];
        let other: Vec<&str> = same.iter().filter(|x| !x.1).map(|x| x.0).collect();
        let params: Vec<_> = a
            .frame
            .params
            .iter()
            .zip(&b.frame.params)
            .filter(|(a, b)| a != b)
            .take(4)
            .collect();
        format!("; of that plan {other:?}, parameters {params:?}")
    });
    format!(
        "policy {}, devices {}, graph {}, rewrites {}; contracts: {}; plans: {}{}",
        here.policy == there.policy,
        here.devices == there.devices,
        here.reference_graph == there.reference_graph,
        here.cert == there.cert,
        at(&here.contracts, &there.contracts),
        at(&here.plans, &there.plans),
        of_plan.unwrap_or_default()
    )
}

fn drive(checkpoint: &Pinned, options: &Options<'_>, tell: &mut Say<'_>) -> Result<(), String> {
    let Setup {
        open: mut config,
        mut session,
        batching,
        ..
    } = gpu::card().prepared(checkpoint, options, tell)?;
    let json = checkpoint
        .read_listed("config.json")?
        .ok_or("config.json is not in the pins")?;
    if std::env::var_os("TENSORS").is_some() {
        config.weights.iter().try_for_each(tensors_of)?;
        say(&format!("CONFIG {:?}", String::from_utf8_lossy(&json)));
    }
    let pages = pages_of(&json, &session.stores)?;
    let mut plans = built(&json, pages, batching.page_rows, config.devices.len())?;
    // By their numbers in the model, by which the request slots know them too: the builder has them
    // as its plans first name them.
    plans.stores.sort_by_key(|s| s.store);
    if plans.deployment != config.plan {
        return Err(format!(
            "the plans built here are not the server's: {}",
            first_other(&plans.deployment, &config.plan)
        ));
    }
    if std::env::var_os("TENSORS").is_some() {
        kernels_of(&plans);
    }
    // As many as the target serves on: its own list of them has refused any other number.
    let gpus = config.devices.len();
    let world = Some(&gpu::card().config.world)
        .filter(|w| w.devices == gpus)
        .ok_or(format!("the target has no configuration for {gpus} GPUs"))?;
    let cells = u32::try_from(batching.page_rows).map_err(said("a page"))?;
    let (regions, blocks) = (
        regions_of(&json, world.recurrent_states)?,
        (blocks_of(&json)?, halves_of(&json)?),
    );
    if plans.stores.iter().any(|s| s.cells != batching.page_rows) || plans.stores.is_empty() {
        return Err(format!(
            "the stores {:?}: this program is for some with pages of one length",
            plans.stores
        ));
    }
    if plans.stores.len() > 1
        && !plans
            .stores
            .iter()
            .map(|s| s.store)
            .eq(0..plans.stores.len() as u64)
    {
        return Err(format!(
            "the stores {:?}: the request slots know them by their places",
            plans.stores
        ));
    }
    // As a line of the target's list of compared plans has them.
    let size = |r: &PlanRole| {
        if let PlanRole::Serving(c) = r {
            Some((c.requests, c.tokens))
        } else {
            None
        }
    };
    let sizes: Vec<_> = plans.plans.iter().map(|p| size(&p.role)).collect();
    let longest = sizes
        .iter()
        .flatten()
        .map(|x| to_usize(x.1))
        .max()
        .ok_or("no plan for a step")?;
    // The plans whose steps read auxiliary inputs of requests are captured too, and have a line.
    // Their steps are no steps of words alone, so they are not among `sizes`: [`steps`] has one of
    // its own for each.
    let lined: Vec<_> = step_sizes(&plans);
    let lines = coral_plan_schema::steps::lines(&plans.deployment, &lined, gpu::card().sha256())?;
    lines
        .iter()
        .filter(|l| l.captured)
        .for_each(|l| say(&format!("PLAN {}", l.line)));
    say(&coral_plan_schema::steps::set_line(
        &plans.deployment,
        &lined,
        gpu::card().sha256(),
    )?);
    // A line has a plan's size, and two plans may be of one: the steps below say a plan's number.
    let numbers = (0..lined.len()).filter(|q| lined[*q].is_some());
    numbers
        .zip(&lines)
        .for_each(|(q, l)| say(&format!("plan {q} has the line {}", l.line)));
    if crate::engine::loaded_on::asked().is_some() {
        crate::engine::loaded_on::begin(&config.model);
    }
    let handles = Handles::default();
    let target = gpu::inner(&mut config)?;
    // On the fake GPU each launch goes by its stand-in's digest from here on.
    let plans = Plans {
        deployment: config.plan.clone(),
        ..plans
    };
    let opened = ServingSession::open::<_, _>(
        config,
        Shared::new(target, handles.clone(), |_| ()),
        host_kernel(),
    );
    let opened = opened.map_err(said("the GPUs did not open"))?;
    say("OPENED");
    let pool = session.stores.first().ok_or("the session has no store")?;
    let cache = RadixConfig::try_new(to_usize(pool.cells_per_unit), 4).ok();
    // The server has a request slot for each request of its largest plan. Here two sets of so many
    // have one at once, and [`ASIDE`] more are for who only keeps pages.
    let most = sizes
        .iter()
        .flatten()
        .map(|x| x.0)
        .max()
        .ok_or("no plan for a step")?;
    let request_slots = 2 * to_usize(most) + ASIDE;
    session.request_slots = request_slots as u64;
    let rows_of_one =
        u32::try_from(session.max_request_tokens).map_err(said("the longest request"))?;
    session.max_live_requests = session.max_live_requests.max(session.request_slots);
    let running = opened.running::<RadixCache>(
        session,
        TensorCodec::Int(WordKindData::U32),
        cache,
        MultiGpuLimits {
            depth: 1,
            feed: false,
        },
    );
    let running =
        running.map_err(|n| format!("no session: {:?}; its close: {:?}", n.why, n.closed.err()))?;
    say("RUNNING: the weights are loaded and the graphs are captured");
    let recurrent_states = regions.iter().any(|r| r.0.is_some());
    let mut s = Running::with_request_slots(
        running,
        (to_usize(most), longest, request_slots),
        (cells, rows_of_one),
        (
            recurrent_states,
            plans.stores.iter().map(|s| s.back).collect(),
        ),
    )?;
    let tries = plans
        .plans
        .iter()
        .map(|p| p.draft_tokens)
        .max()
        .unwrap_or(0);
    let tries = u32::try_from(tries).map_err(said("draft tokens"))?;
    s.words = TOKENS * (2 + tries);
    s.drafter = coral_test_plans::start::drafter(&plans)?.map(|d| d.0);
    s.past = s.drafter.as_ref().map_or(0, |d| d.past(tries));
    let rows = fixed().first_gpu..fixed().first_gpu + gpus as u64;
    let due = |q: usize| {
        rows.clone()
            .map(|row| guard::graphs_due(&plans.deployment, q, row, rows.clone()))
            .collect()
    };
    s.graphs = (0..plans.plans.len()).map(due).collect();
    for (q, due) in s
        .graphs
        .iter()
        .enumerate()
        .filter(|x| x.1.iter().any(|n| *n > 1))
    {
        say(&format!(
            "GRAPHS plan {q}: {due:?}, one GPU after the other, by the copies that stand between its launches"
        ));
    }
    let found = gpus_of(&handles, gpus).and_then(|gpus| {
        let Taken { cases, pages, missing, fewer } = steps(&mut s, &plans, &gpus, cells, (&regions, &blocks))?;
        if engine_alone()
            || crate::qualify::asked()
            || crate::engine::first_wrong::asked()
            || crate::engine::loaded_on::asked().is_some()
        {
            return Ok(());
        }
        say(&format!("{} cases go to the probe", cases.len()));
        let ran = probe::run(&gpus, cases, pages);
        for ((q, (requests, steps)), most) in fewer {
            let from = most + 1;
            say(&format!("NOT COMPARED: requests {from} to {requests} of plan {q}, for {requests} requests with {steps} steps: no step had more than {most}"));
        }
        ran?;
        if missing.is_empty() {
            Ok(())
        } else {
            Err(format!("PARTIAL: no step of the plans {missing:?} was taken"))
        }
    });
    if let Err(why) = &found {
        say(&format!("FAILED: {why}"));
    }
    s.s.shutdown(ServerEndReason::Stopped);
    let closed = s.s.close().map(|_at_rest| ()).map_err(said("the close"));
    say(&format!("closed: {closed:?}"));
    // A close that failed is told before anything else: `PARTIAL` must not cover it.
    match closed {
        Ok(()) => found,
        Err(why) => Err(format!("{why}; before it: {found:?}")),
    }
}

/// The handles of the `n` GPUs, in the order of their rows in the plans' device table.
fn gpus_of(handles: &Handles, n: usize) -> Result<Vec<Handle>, String> {
    let mut all = locked(handles).clone();
    all.sort_by_key(|x| x.0);
    let rows: Vec<u64> = all.iter().map(|x| x.0).collect();
    if rows != (fixed().first_gpu..).take(n).collect::<Vec<_>>() {
        return Err(format!(
            "the GPUs of rows {rows:?} were opened, not {n} from the first on"
        ));
    }
    Ok(all.into_iter().map(|x| x.1).collect())
}

/// `f` on the GPU, between two calls of the session.
pub(crate) fn on<T>(
    gpu: &Handle,
    f: impl FnOnce(&mut Backend) -> Result<T, String>,
) -> Result<T, String> {
    f(locked(gpu).as_mut().ok_or("the session gave the GPU up")?)
}

/// A request that has a slot, with what its next row needs.
pub(crate) struct Client {
    pub(crate) name: ReqIdWire,
    root: StepIdWire,
    /// Its steps at the ends of the pages that it filled, which the session gave out.
    ends: Vec<StepIdWire>,
    request_slot: RequestSlot,
    /// The pages that it got in each store, those that it has given back among them.
    got: Vec<usize>,
    /// The rows of its prompt.
    long: u32,
    /// The rows of a page.
    pub(crate) cells: u32,
    pub(crate) place: u32,
    /// The cases that wrote rows into its pages.
    pub(crate) wrote: Vec<usize>,
    pub(crate) stream: RequestStream,
    /// Its prompt is in, and it feeds its last token next.
    pub(crate) fed: bool,
    /// How many tokens it may still get: with the last one it ends.
    left: u32,
    /// How many rows of its prompt the next step takes in, if not all that are left.
    pub(crate) part: Option<u32>,
    /// The draft tokens that its next step takes behind its last token, and the session judges.
    pub(crate) drafts: Vec<u32>,
    /// It has auxiliary inputs, which its next step reads.
    pub(crate) has_aux_inputs: bool,
    /// The unit in which its last step left its state. None before the first one, and for a model
    /// without states.
    state: Option<u64>,
}

impl Running {
    /// `s` with `request_slots` request slots, for records of at most `rows` requests and `steps`
    /// steps, pages of `cells`, and requests of at most `longest` rows.
    fn with_request_slots(
        mut s: Session,
        (rows, steps, request_slots): (usize, usize, usize),
        (cells, longest): (u32, u32),
        (recurrent_states, backs): (bool, Vec<Option<u64>>),
    ) -> Result<Self, String> {
        let count = u16::try_from(request_slots).map_err(said("the request slots"))?;
        let mut request_slots = s
            .new_active_requests(1, rows, count, cells)
            .ok_or("the session gave no request slots")?;
        let no_states = StatesKept {
            tokens_between_states: 0,
            lookback: 0,
            max_pages_searched: 0,
            prompt_ends_offloaded: false,
        };
        let reuses = !recurrent_states
            && crate::qualify::has_long_texts()
            && s.enable_prefix_reuse(&mut request_slots, no_states).is_ok();
        Ok(Self {
            s,
            request_slots,
            recurrent_states,
            backs,
            steps,
            keeps: vec![],
            longest,
            stands: true,
            words: TOKENS,
            drafter: None,
            past: 0,
            graphs: vec![],
            reuses,
            text: None,
        })
    }

    /// How many tokens a request of `long` rows asks for. The last token is taken in by no step, so
    /// there is room for one more than the prompt leaves, less what the draft tokens of a step may
    /// run past it. A longer prompt asks for one, and the session refuses it.
    fn words_behind(&self, long: u32) -> u32 {
        (self
            .longest
            .saturating_sub(long)
            .saturating_sub(DRAFTS_BEHIND)
            + 1)
        .min(self.words)
    }

    /// One request more with `prompt`, on `pages` pages of its own in each store. In a store with a
    /// sliding window it gets no more at once than its window and two steps have room for: the
    /// others come as it goes on, when old ones have gone ([`Running::has_room`]).
    fn admit(&mut self, prompt: &[u32], pages: usize, cells: u32) -> Result<Client, String> {
        let long = u32::try_from(prompt.len()).map_err(said("a prompt"))?;
        self.admit_for_words(
            (prompt, GREEDY, vec![]),
            pages,
            cells,
            self.words_behind(long),
        )
    }

    /// [`Running::admit`], for a request that draws its words by `settings`, ends with its word
    /// number `words` and has the auxiliary inputs `beside`.
    fn admit_for_words(
        &mut self,
        (prompt, settings, beside): (&[u32], Settings, Vec<NamedTensorWire>),
        pages: usize,
        cells: u32,
        words: u32,
    ) -> Result<Client, String> {
        let long = u32::try_from(prompt.len()).map_err(said("a prompt"))?;
        let has_aux_inputs = !beside.is_empty();
        let named = |name: &str, w: &[u32]| NamedTensorWire {
            name: name.into(),
            data: of_u32s(w),
        };
        let mut params = vec![named("max_new", &[words]), named("sampling", &settings.0)];
        params.extend(settings.1.map(|seed| named("seed", &seed)));
        let inputs = std::iter::once(named("prompt", prompt))
            .chain(beside)
            .collect();
        let asked = RequestWire {
            inputs,
            params,
            rule: 0,
            label: 0,
        };
        let mut answer = self.s.intake().ok_or("no queue")?.ask(asked);
        let root = self.s.admit_waiting().roots().first().copied();
        // A request that is not let in has its reason in its answer.
        let stream = answer
            .take()
            .ok_or("the request was not let in, and has no answer")?;
        let stream = stream.map_err(|e| {
            format!(
                "the request was not let in: {e:?}, {long} rows and {words} tokens of {} places",
                self.longest
            )
        })?;
        let root = root.ok_or("the request has a stream and was not let in")?;
        let name = self.s.request_of(root).ok_or("a root without a request")?;
        let request_slot = self
            .s
            .try_admit_request(&mut self.request_slots, root, words)
            .ok_or("no request slot is free")?;
        let mut c = Client {
            name,
            root,
            ends: vec![],
            request_slot,
            got: vec![0; self.backs.len()],
            long,
            cells,
            place: 0,
            wrote: vec![],
            stream,
            fed: false,
            left: words,
            part: None,
            drafts: vec![],
            has_aux_inputs,
            state: None,
        };
        // As the server says it of who asks for more than one token, where its plans can leave a
        // state on a prompt's way: of nobody else the engine leaves one.
        if self.s.keeps_mid_prompt_state() {
            self.s.set_leaves_recurrent_state(c.request_slot, words > 1);
        }
        let goes_on = self
            .text
            .as_ref()
            .filter(|t| prompt.len() > t.tokens.len() && prompt.starts_with(&t.tokens));
        if let Some(rows) = goes_on.map(|t| t.client.place) {
            self.goes_on(&mut c, rows)?;
        }
        for store in 0..self.backs.len() {
            // In a store with a sliding window pages come back while the requests before this one
            // take in their texts. So it begins with what is free, and each step of its own takes
            // what that needs ([`step`]).
            let free = self.backs[store].map_or(usize::MAX, |_| self.spare_of(store));
            let most = self.most_at_once(store, cells).min(free);
            self.has_room(&mut c, store, pages.min(most))?;
        }
        Ok(c)
    }

    /// The most pages that a request gets in store `store` when it comes in.
    fn most_at_once(&self, store: usize, cells: u32) -> usize {
        self.backs[store].map_or(usize::MAX, |b| {
            (to_usize(b) + 2 * self.steps).div_ceil(to_usize(cells.into())) + 2
        })
    }

    /// `c`, which came in just now, goes on behind the text that stays in, of `rows` rows. Of a
    /// store with a sliding window it holds the last pages alone, and the others count as given
    /// back.
    fn goes_on(&mut self, c: &mut Client, rows: u32) -> Result<(), String> {
        let found = self.s.lookup_prefix(c.root, 0).map(|x| x.reusable_tokens);
        match self.s.resume_from_prefix(&mut self.request_slots, c.request_slot) {
            PrefixReuse::Hit(n) if n == rows => {
                c.place = rows;
                c.got.fill(to_usize((rows / c.cells).into()));
                Ok(())
            }
            other => {
                Err(format!("a request that begins with the {rows} rows of the kept text found {found:?}: {other:?}"))
            }
        }
    }

    /// Whether [`Running::keep_text`] may be asked.
    pub(crate) fn reuses(&self) -> bool {
        self.reuses
    }

    /// How many rows the text has that stays in, 0 for none, and how many pages of store `store` it
    /// holds.
    pub(crate) fn text_in(&self, store: usize) -> (usize, usize) {
        self.text.as_ref().map_or((0, 0), |t| {
            (
                to_usize(t.client.place.into()),
                self.s
                    .request_pages(to_store(store), t.client.request_slot)
                    .len(),
            )
        })
    }

    /// **Whether every store has the pages for `requests`, by the rows of each, beside `rows` of a
    /// text that stays in**: of a store with a sliding window each takes no more at once than its
    /// window and two steps.
    pub(crate) fn has_pages_beside(&self, rows: usize, requests: &[usize], cells: u32) -> bool {
        let of = |store: usize, rows: usize| {
            rows.div_ceil(to_usize(cells.into()))
                .min(self.most_at_once(store, cells))
        };
        // One more for who keeps the store's last page, and one for the row behind the text.
        let needs = |store: usize| {
            requests
                .iter()
                .chain([&rows])
                .map(|r| of(store, *r))
                .sum::<usize>()
                + 2
        };
        self.near()
            .into_iter()
            .all(|store| needs(store) <= self.spare_of(store) + self.text_in(store).1)
    }

    /// **`client` stays in with its rows, whose tokens are `tokens`**: from here on a prompt that
    /// begins with them goes on behind it. `last_pages`: the number of each store's last page.
    pub(crate) fn keep_text(&mut self, client: Client, tokens: Vec<u32>, last_pages: Vec<u64>) {
        self.text = Some(KeptText {
            client,
            tokens,
            last_pages,
        });
    }

    /// The text goes, if one stays in, and each store that keeps all rows gives its last page first
    /// again.
    pub(crate) fn drop_text(&mut self) -> Result<(), String> {
        let Some(KeptText {
            client, last_pages, ..
        }) = self.text.take()
        else {
            return Ok(());
        };
        let cells = client.cells;
        leave(self, client)?;
        self.last_pages_next(&last_pages, cells)
    }

    /// [`Running::last_page_next`] of every store that keeps all rows.
    pub(crate) fn last_pages_next(&mut self, last_pages: &[u64], cells: u32) -> Result<(), String> {
        let whole: Vec<(usize, u64)> = last_pages
            .iter()
            .copied()
            .enumerate()
            .filter(|x| self.backs[x.0].is_none())
            .collect();
        whole
            .into_iter()
            .try_for_each(|(store, last)| self.last_page_next(store, last, cells))
    }

    /// **The prefix cache lets every page go that no request holds.** It takes the full pages of
    /// each request, and here only those of the kept text are for another one: so the free pages
    /// are counted as without a cache.
    fn tidy(&mut self) {
        while self.reuses {
            let came = self.s.cache_full_pages(&mut self.request_slots, 0);
            let (went, _) = self
                .s
                .evict_for_room(&mut self.request_slots, usize::MAX, usize::MAX);
            if came + went == 0 {
                break;
            }
        }
    }

    /// `c` gets pages in store `store` until it has got `pages` in all.
    fn has_room(&mut self, c: &mut Client, store: usize, pages: usize) -> Result<(), String> {
        let of = u32::try_from(store).map_err(|e| format!("store {store}: {e}"))?;
        while c.got[store] < pages {
            // The pool gives what came back last first.
            let its_last = |k: &Keeps| {
                k.store == store
                    && k.long == to_usize(c.long.into())
                    && c.got[store] + 1 == k.rows.div_ceil(to_usize(c.cells.into()))
            };
            if let Some(i) = self.keeps.iter().position(its_last) {
                let keeps = self.keeps.remove(i);
                leave(self, keeps.client)?;
            }
            if self
                .s
                .try_allocate_pages(
                    &mut self.request_slots,
                    c.request_slot,
                    &[StoreIdWire(of)],
                    (1, 1),
                )
                .is_none()
            {
                let got = c.got[store];
                return Err(format!(
                    "page {got} of {pages} in store {store}: no page is free, or no place for a state"
                ));
            }
            c.got[store] += 1;
        }
        Ok(())
    }

    /// The pages that `c` has in each store.
    fn pages_of(&self, c: &Client) -> Vec<Vec<u32>> {
        (0..self.backs.len())
            .map(|store| {
                self.s
                    .request_pages(to_store(store), c.request_slot)
                    .to_vec()
            })
            .collect()
    }

    /// **One who takes no step sits where `c` sat, whose request ended in its step.** As it judged
    /// the record the session gave back the request's slot, its pages and its state, and the next
    /// one who comes would write there while the step is still looked at. The pool gives what came
    /// back last first, so whoever gets a request slot now gets just that. `had`: its pages in each
    /// store as the step had them, and these are looked at. The state's unit is not: no call says
    /// which one a request slot has. From here on `c` is the request there, and leaves as any
    /// other.
    fn stand_in(&mut self, c: &mut Client, had: &[Vec<u32>]) -> Result<(), String> {
        // Whose rows go on behind the kept text has its pages too.
        let whole = self.first_whole_store();
        let shares = |t: &&KeptText| {
            let its = self.s.request_pages(to_store(whole), t.client.request_slot);
            had[whole].first().is_some_and(|p| its.first() == Some(p))
        };
        let words = self
            .text
            .as_ref()
            .filter(shares)
            .map(|t| [&t.tokens[..], &t.tokens[..1]].concat());
        let mut now = self.admit(&words.unwrap_or_else(|| prompt(0, 1)), 0, c.cells)?;
        for (store, had) in had.iter().enumerate() {
            // With a prefix cache the pages behind a window come back at the step's end, among the
            // others: then it takes pages until it has each of these.
            while self.reuses && self.backs[store].is_some() {
                let its = self.s.request_pages(to_store(store), now.request_slot);
                if had.iter().all(|p| its.contains(p)) {
                    break;
                }
                let more = now.got[store] + 1;
                self.has_room(&mut now, store, more)?;
            }
            self.has_room(&mut now, store, had.len())?;
        }
        // In a store with a sliding window the oldest ones came back before the others, so they lie
        // in another order.
        let sorted = |mut of: Vec<Vec<u32>>| {
            of.iter_mut().for_each(|x| x.sort_unstable());
            of
        };
        let exact = |of: Vec<Vec<u32>>| -> Vec<Vec<u32>> {
            let whole = of
                .into_iter()
                .zip(&self.backs)
                .filter(|x| !self.reuses || x.1.is_none());
            whole.map(|x| x.0).collect()
        };
        if sorted(exact(self.pages_of(&now))) != sorted(exact(had.to_vec())) {
            return Err(
                "a request ended in its step, and its pages are not the next ones of the pool"
                    .into(),
            );
        }
        c.ends.push(c.root);
        (c.name, c.root, c.request_slot, c.got, c.stream) =
            (now.name, now.root, now.request_slot, now.got, now.stream);
        Ok(())
    }

    /// How many of its first pages `c` has given back in each store.
    fn gone(&self, c: &Client) -> Vec<usize> {
        let has = |store| self.s.request_pages(to_store(store), c.request_slot).len();
        c.got
            .iter()
            .enumerate()
            .map(|(store, got)| got.saturating_sub(has(store)))
            .collect()
    }

    /// Who has a request slot stands first, in this order: they are the rows of the next record.
    fn in_order(&mut self, cs: &[Client]) -> Result<(), String> {
        for (row, c) in cs.iter().enumerate() {
            let now = Session::order(&self.request_slots)
                .iter()
                .position(|s| *s == c.request_slot)
                .ok_or("a request without a request slot")?;
            Session::swap_batched_requests(
                &mut self.request_slots,
                to_batch_index(row),
                to_batch_index(now),
            );
        }
        Ok(())
    }

    /// **Two who take no step get the next pages**: the first one `first` of them, the second one
    /// `then`. The pool gives what came back last first, so with [`change_places`] after it the two
    /// blocks have changed places: at the start its last page is the next one, and after
    /// `two(1, n - 1)` it is the last one of a step that needs `n` pages. `two(n - 1, 1)` undoes
    /// it.
    pub(crate) fn two(
        &mut self,
        first: usize,
        then: usize,
        cells: u32,
    ) -> Result<[Client; 2], String> {
        Ok([
            self.admit(&prompt(0, 1), first, cells)?,
            self.admit(&prompt(0, 1), then, cells)?,
        ])
    }

    /// Waits for the record on its way, if there is one, and gives its tokens out. None goes after
    /// it.
    fn request_results_out(
        &mut self,
        back: &mut Vec<BatchedRequestResultWire>,
    ) -> Result<(), CallErrWire> {
        self.s
            .wait_and_maybe_submit(&mut self.request_slots, None, false, &mut vec![])?;
        self.s
            .deliver_completed_tokens(&mut self.request_slots, back)?;
        self.tidy();
        Ok(())
    }

    /// **The state that `c` stands on stays for others**, as the server keeps that at a page's end
    /// for a chat's next turn: the next step of `c` reads it and writes another unit.
    pub(crate) fn stays(&mut self, c: &Client) -> Result<(), String> {
        if self
            .s
            .keep_recurrent_state(&mut self.request_slots, c.request_slot)
        {
            Ok(())
        } else {
            Err(format!(
                "no place for the state of a request with {} rows, or it was left inside a record's row",
                c.place
            ))
        }
    }

    /// The most rows of a request in its pages.
    pub(crate) fn longest(&self) -> u32 {
        self.longest
    }

    /// How many places behind a step's rows a draft pass may write for each request: 0 without
    /// draft tokens.
    pub(crate) fn past_a_step(&self) -> usize {
        to_usize(self.past.into())
    }

    /// How many pages of the store that keeps every row nobody has.
    pub(crate) fn spare(&self) -> usize {
        self.spare_of(self.first_whole_store())
    }

    /// The first store that keeps all rows of a request.
    pub(crate) fn first_whole_store(&self) -> usize {
        self.backs.iter().position(Option::is_none).unwrap_or(0)
    }

    /// How many pages of store `store` nobody has.
    pub(crate) fn spare_of(&self, store: usize) -> usize {
        self.s.free_page_count(to_store(store)).unwrap_or(0)
    }

    /// The stores with a sliding window.
    pub(crate) fn near(&self) -> Vec<usize> {
        (0..self.backs.len())
            .filter(|store| self.backs[*store].is_some())
            .collect()
    }

    /// **The last page of store `store`, number `last`, is the next one that anybody gets there.**
    /// For a store whose pages come back while a request goes on: they lie in another order after
    /// each long one, so no count says when the last one comes. One request takes pages until it
    /// has that one; then two take the same ones again, the second it alone, and leave in that
    /// order.
    pub(crate) fn last_page_next(
        &mut self,
        store: usize,
        last: u64,
        cells: u32,
    ) -> Result<(), String> {
        let words = prompt(0, 1);
        let mut one = self.admit(&words, 0, cells)?;
        while self
            .s
            .request_pages(to_store(store), one.request_slot)
            .last()
            .is_none_or(|p| u64::from(*p) != last)
        {
            let next = one.got[store] + 1;
            self.has_room(&mut one, store, next)?;
        }
        let before = one.got[store] - 1;
        leave(self, one)?;
        let (mut above, mut it) = (self.admit(&words, 0, cells)?, self.admit(&words, 0, cells)?);
        self.has_room(&mut above, store, before)?;
        self.has_room(&mut it, store, 1)?;
        leave(self, above)?;
        leave(self, it)?;
        // Said of the pool, so asked of it.
        let mut one = self.admit(&words, 0, cells)?;
        self.has_room(&mut one, store, 1)?;
        let next = self
            .s
            .request_pages(to_store(store), one.request_slot)
            .to_vec();
        leave(self, one)?;
        if next.iter().map(|p| u64::from(*p)).eq([last]) {
            Ok(())
        } else {
            Err(format!(
                "the next page of store {store} is {next:?}, not its last one, {last}"
            ))
        }
    }
}

impl Running {
    /// **The last page of store `store`, number `last`, will be the one in which a request with a
    /// prompt of `long` tokens has the last of its first `rows` rows there.** So the rows that its
    /// step writes lie there, however many of its earlier pages came back meanwhile. Until then a
    /// request that takes no step has the page.
    pub(crate) fn last_page_last(
        &mut self,
        store: usize,
        last: u64,
        (long, rows): (usize, usize),
        cells: u32,
    ) -> Result<(), String> {
        self.last_page_next(store, last, cells)?;
        let mut client = self.admit(&prompt(0, 1), 0, cells)?;
        self.has_room(&mut client, store, 1)?;
        self.keeps.push(Keeps {
            store,
            client,
            long,
            rows,
        });
        Ok(())
    }

    /// How many stores have their last page kept still: none after the step for which it was.
    pub(crate) fn kept_back(&self) -> usize {
        self.keeps.len()
    }
}

/// Lets a greedy request for `prompt` in, with pages of its own for its rows, `cells` in each.
pub(crate) fn admit(s: &mut Running, prompt: &[u32], cells: u32) -> Result<Client, String> {
    admit_with(s, (prompt, GREEDY, vec![]), cells, true)
}

/// [`admit`] for a request that draws its words by its settings and has auxiliary inputs. Where its
/// rows are not `paged`, it gets a request slot and no page.
#[allow(
    dead_code,
    reason = "the tests that run a session alone take greedy requests"
)]
pub(crate) fn admit_with(
    s: &mut Running,
    (prompt, settings, beside): (&[u32], Settings, Vec<NamedTensorWire>),
    cells: u32,
    paged: bool,
) -> Result<Client, String> {
    let long = u32::try_from(prompt.len()).map_err(said("a prompt"))?;
    let words = s.words_behind(long);
    let pages = if paged {
        prompt.len().div_ceil(to_usize(cells.into()))
    } else {
        0
    };
    s.admit_for_words((prompt, settings, beside), pages, cells, words)
}

impl Client {
    /// The rows of its prompt.
    pub(crate) fn long(&self) -> u32 {
        self.long
    }

    /// How many of its pages its rows so far lie in.
    fn used(&self) -> usize {
        to_usize(self.place.div_ceil(self.cells).into())
    }
}

/// Ends the request `c`: its request slot, its pages and its state are free for another.
pub(crate) fn leave(s: &mut Running, c: Client) -> Result<(), String> {
    s.s.end_request(c.name, ServerEndReason::Cancelled);
    if !s.s.remove_request(&mut s.request_slots, c.request_slot) {
        return Err("a request without a request slot leaves".into());
    }
    let_go(s, c)
}

/// The session lets the steps of `c` go, who has a request slot nowhere any more.
fn let_go(s: &mut Running, c: Client) -> Result<(), String> {
    for step in c.ends.into_iter().chain([c.root]) {
        // Refused otherwise: the session holds it no longer.
        if let Err(why @ CallErrWire::Stopped(_)) = s.s.drop_step(step) {
            return Err(format!("a step given back: {why:?}"));
        }
    }
    s.tidy();
    Ok(())
}

/// [`leave`] of all, the last one first: so the free pages and units lie as they did before these
/// came.
pub(crate) fn leave_all(
    s: &mut Running,
    cs: impl IntoIterator<Item = Client>,
) -> Result<(), String> {
    let cs: Vec<Client> = cs.into_iter().collect();
    cs.into_iter().rev().try_for_each(|c| leave(s, c))
}

/// The two of [`Running::two`] leave, the first one first, so their pages change places. The state
/// units of a model that keeps states come back in the same order, and they have to go back to how
/// they lay: one request more takes every page, one after it finds none and has only its unit, and
/// they leave in that order too, so no page changes its place.
pub(crate) fn change_places(s: &mut Running, both: [Client; 2]) -> Result<(), String> {
    let units = s.recurrent_states && both.iter().all(|c| c.got.iter().any(|n| *n > 0));
    let cells = both[0].cells;
    both.into_iter().try_for_each(|c| leave(s, c))?;
    if units {
        let all = s.admit(&prompt(0, 1), s.spare(), cells)?;
        let none = s.admit(&prompt(0, 1), 0, cells)?;
        if s.s
            .try_allocate_pages(
                &mut s.request_slots,
                none.request_slot,
                &[StoreIdWire(0)],
                (1, 1),
            )
            .is_some()
        {
            return Err("a page is free behind one who has them all".into());
        }
        [all, none].into_iter().try_for_each(|c| leave(s, c))?;
    }
    Ok(())
}

/// A prompt of `long` tokens, `seed` its own: every prompt is another one, from its second token
/// on.
pub(crate) fn prompt(seed: usize, long: u32) -> Vec<u32> {
    let (first, from, count) = gpu::PROMPT_TOKENS;
    let word = |i: usize| from + u32::try_from((i * 7919 + seed * 104_729) % count).unwrap_or(0);
    std::iter::once(first)
        .chain((1..to_usize(long.into())).map(word))
        .collect()
}

/// What a step was.
struct Step {
    /// What it asked each GPU for.
    made: Vec<Made>,
    /// The calls of each GPU's graph.
    calls: Vec<Vec<Asked>>,
    /// The words that the clients heard, request by request, and of each which request's it is and
    /// behind which of its rows in the record it stands.
    words: Vec<i64>,
    behind: Vec<(usize, u32)>,
    /// How many of each request's rows give a word, its last ones: each of a row over draft tokens,
    /// the last of a prompt's end, or none.
    gives: Vec<u32>,
    /// How many of its first pages each request had given back before it, in each store.
    gone: Vec<Vec<usize>>,
    /// Of each request, how many of its rows stay: all but those of the draft tokens that were
    /// rejected.
    stay: Vec<u32>,
    /// The record's number, and its rows as the server tells them to a drafter.
    ran: (InvocationIdWire, Vec<DraftRequest>),
}

/// From now on GPU `b` keeps what the session asks it for.
fn listen(b: &mut Backend) -> Result<(), String> {
    drop(shared::loose(b));
    let log = b.probe_dev().probe();
    log.ops.clear();
    log.on = true;
    Ok(())
}

/// What GPU `b` kept since [`listen`], and the launches outside a graph among it, of which the
/// device counts as many as the session's handle passed on.
fn heard(b: &mut Backend) -> Result<(Vec<ProbeOp>, Vec<ProbeCall>), String> {
    let log = b.probe_dev().probe();
    log.on = false;
    let ops = std::mem::take(&mut log.ops);
    let counted: usize = ops
        .iter()
        .map(|op| if let ProbeOp::Calls(n) = op { *n } else { 0 })
        .sum();
    let loose = shared::loose(b);
    if loose.len() != counted {
        return Err(format!(
            "the device counts {counted} launches outside a graph, the session's handle {}",
            loose.len()
        ));
    }
    Ok((ops, loose))
}

/// How the launches of a record go.
#[derive(Clone, Copy, Debug)]
enum Goes {
    /// So many graphs on the GPU and nothing beside them: a step of tokens. It is one graph, or two
    /// where the words go home before the last launches ([`guard::graphs_due`]).
    Graphs(usize),
    /// The record of a value, `captured` as its plan says: graphs and the launches that are in
    /// none, or launches alone.
    Value { captured: bool },
}

/// The calls of the record on one GPU in the order in which they were made, as the guard takes
/// them. Refused: a record that does not go as `goes` says.
fn asked(
    b: &mut Backend,
    ops: &[ProbeOp],
    loose: &[ProbeCall],
    goes: Goes,
) -> Result<Vec<Asked>, String> {
    let graphs = ops
        .iter()
        .filter(|op| matches!(op, ProbeOp::Replay(_)))
        .count();
    // Over several GPUs the engine may cut a step once more, right behind a collective, where the
    // GPUs have met anyway (`by_gpu` of the runner). A cut anywhere else is one that the plan does
    // not say.
    let first = ops.iter().find_map(|op| {
        if let ProbeOp::Replay(g) = op {
            Some(*g)
        } else {
            None
        }
    });
    let ends = first.and_then(|g| b.probe_dev().probe().graphs.get(&g)?.last().cloned());
    let right = match goes {
        Goes::Graphs(due) => {
            guard::cut_as_due(graphs, due, matches!(ends, Some(ProbeCall::Coll(_))))
                && loose.is_empty()
        }
        Goes::Value { captured } => (graphs > 0) == captured && graphs + loose.len() > 0,
    };
    if !right {
        let (m, captured) = (
            loose.len(),
            !matches!(goes, Goes::Value { captured: false }),
        );
        return Err(format!(
            "the step launches {graphs} graphs and {m} times beside them, its plan is captured: {captured}, due are {goes:?}"
        ));
    }
    let (mut calls, mut rest) = (vec![], loose.iter());
    for op in ops {
        match op {
            ProbeOp::Replay(g) => {
                calls.extend(
                    b.probe_dev()
                        .probe()
                        .graphs
                        .get(g)
                        .ok_or("a graph without calls")?
                        .iter()
                        .cloned(),
                );
            }
            ProbeOp::Calls(n) => calls.extend(rest.by_ref().take(*n).cloned()),
            ProbeOp::Copy(..) => {}
        }
    }
    let call = |c: &ProbeCall| {
        let code = b
            .probe_code(c)
            .ok_or("a call of no entry of the backend's table")?;
        match c {
            ProbeCall::Kernel(_, slots, grid) => {
                let one = |s: &Slot| match *s {
                    Slot::Ptr(at) => (at, 8),
                    Slot::Scalar { value, width } => (value, u64::from(width)),
                    Slot::Null => (0, 8),
                };
                let args = slots.iter().map(one).collect();
                Ok(Asked {
                    code,
                    product: false,
                    collective: false,
                    args,
                    grid: *grid,
                })
            }
            ProbeCall::Pick(run) => {
                let [weight, x, c, d] = run.addrs;
                if c != d {
                    return Err("a product that adds to something".to_string());
                }
                let args = [weight, x, d, run.m, run.workspace, run.workspace_len]
                    .map(|a| (a, 8))
                    .to_vec();
                Ok(Asked {
                    code,
                    product: true,
                    collective: false,
                    args,
                    grid: [0; 3],
                })
            }
            ProbeCall::Coll(x) => {
                let args = vec![(x.send, 8), (x.recv, 8), (x.count as u64, 8)];
                Ok(Asked {
                    code,
                    product: false,
                    collective: true,
                    args,
                    grid: [0; 3],
                })
            }
        }
    };
    calls.iter().map(call).collect()
}

/// **One step of the requests `cs`, by plan `plan`, through the session**, with the calls that it
/// made on each GPU and the tokens it gave.
fn step(s: &mut Running, gpus: &[Handle], plan: usize, cs: &mut [Client]) -> Result<Step, String> {
    if cs.iter().any(|c| c.left == 0) {
        return Err("a request whose last token is out takes a step".into());
    }
    s.in_order(cs)?;
    // The steps of each row: who has a request slot and is not in this record makes none.
    let mut takes = vec![0; Session::order(&s.request_slots).len()];
    // Which rows give a token: all but those that leave rows of their prompt for a later step.
    let mut gives = vec![];
    let mut rows_that_give: Vec<u32> = vec![];
    let mut stay = vec![];
    let mut ran: Vec<DraftRequest> = vec![];
    // A network that makes a row from the token behind it is told 0 where that one lies in the next
    // page.
    let needs_next = s.drafter.as_ref().is_some_and(|d| d.needs_next_token());
    let behind_a_page = s.drafter.as_ref().is_some_and(|d| d.drafts_behind_a_page());
    for (take, c) in takes.iter_mut().zip(cs.iter_mut()) {
        let part = c.part.take();
        let tries = u32::try_from(c.drafts.len()).map_err(said("draft tokens"))?;
        if tries > 0 && (!c.fed || c.left <= tries + 1) {
            return Err(format!(
                "{tries} draft tokens for a request that may get {} tokens more, its prompt is in: {}",
                c.left, c.fed
            ));
        }
        *take = if c.fed {
            1 + tries
        } else {
            part.map_or(c.long - c.place, |n| n.min(c.long - c.place))
        };
        stay.push(*take);
        // The words behind its steps: the session knows those of its prompt, and the others follow
        // once the record is back.
        let ends_page = |row: u32| needs_next && row.is_multiple_of(c.cells);
        let behind = |j: u32| match c.place + j + 1 {
            at if at < c.long && !ends_page(at) => PassValue::Input {
                root: c.root,
                token_index: at,
            },
            _ => PassValue::Number(0),
        };
        let words = (0..*take).map(behind).collect();
        let batch_index = BatchIndex(u32::try_from(ran.len()).map_err(said("a row"))?);
        ran.push(DraftRequest {
            batch_index,
            first: c.place,
            step_inputs: words,
            resume_step: None,
            resume_token: PassValue::Number(0),
        });
        c.place += *take;
        // A pass behind the step finds no page that the step's record does not have.
        let used = to_usize((c.place + s.past).div_ceil(c.cells).into());
        for store in 0..s.backs.len() {
            s.has_room(c, store, used)?;
        }
        gives.push(c.fed || c.place == c.long);
        rows_that_give.push(if c.fed {
            *take
        } else {
            u32::from(c.place == c.long)
        });
    }
    // Who kept a page for one of them has left by now ([`Running::last_page_last`]): it stood after
    // them.
    takes.truncate(Session::order(&s.request_slots).len());
    for c in cs.iter().filter(|c| !c.drafts.is_empty()) {
        Session::set_proposed_tokens(&mut s.request_slots, c.request_slot, &c.drafts);
    }
    for gpu in gpus {
        on(gpu, listen)?;
    }
    let plan = u32::try_from(plan).map_err(said("a plan"))?;
    let mut ends = vec![];
    let sent =
        s.s.submit_batch(&mut s.request_slots, plan, &takes, &mut ends);
    let sent = sent.map_err(|e| {
        // By request: up to which row it has come, and how many of them are of this step.
        let of = |(c, n): (&Client, &u32)| format!("{n} up to {} of {}", c.place, c.long);
        format!(
            "the record by plan {plan}: {e:?}; its rows: {:?}",
            cs.iter().zip(&takes).map(of).collect::<Vec<_>>()
        )
    })?;
    // A record gives the pages back that lie behind its requests' windows, as it goes: so what a
    // request has now is what the record's tables name.
    let gone = cs.iter().map(|c| s.gone(c)).collect();
    // Of each request that ends with this step's token its pages, before they go back.
    let ending: Vec<Option<Vec<Vec<u32>>>> = cs
        .iter()
        .zip(&gives)
        .map(|(c, gives)| (*gives && c.left == 1).then(|| s.pages_of(c)))
        .collect();
    for c in cs.iter_mut() {
        c.ends.extend(
            ends.iter()
                .filter(|e| e.request_slot == c.request_slot)
                .map(|e| e.step),
        );
    }
    let mut back = vec![];
    s.request_results_out(&mut back)
        .map_err(said("the record's end"))?;
    // Before the next step writes into the same host memory.
    let (mut made, mut calls) = (vec![], vec![]);
    for (gpu, due) in gpus.iter().zip(&s.graphs[to_usize(plan.into())]) {
        let (m, c) = on(gpu, |b| {
            let (ops, loose) = heard(b)?;
            let calls = asked(b, &ops, &loose, Goes::Graphs(*due))?;
            Ok((Made::keep(b.probe_dev(), ops, loose)?, calls))
        })?;
        made.push(m);
        calls.push(c);
    }
    let request_slots: Vec<RequestSlot> = back.iter().map(|b| b.request_slot).collect();
    if s.s.try_wait_for(sent) != Ok(true)
        || !request_slots.iter().eq(cs.iter().map(|c| &c.request_slot))
    {
        return Err(format!(
            "the record came back with the rows of {request_slots:?}"
        ));
    }
    if !s.s.deliver_tokens(&mut vec![]) {
        return Err("a client has its list just now".into());
    }
    let mut got = vec![];
    let mut at_rows = vec![];
    let each = cs
        .iter_mut()
        .zip(gives)
        .zip(&back)
        .zip(&ending)
        .zip(&mut stay)
        .zip(&mut ran)
        .enumerate();
    for (r, (((((c, gives), back), ending), stay), ran)) in each {
        let ends = ending.as_ref().map(|_| EndWire::Done);
        if back.token_id.is_some() != gives || back.ended != ends || back.over {
            return Err(format!(
                "a row that gives a token, {gives}, and ends its request, {ends:?}, came back as {back:?}"
            ));
        }
        if !gives {
            continue;
        }
        match c.stream.try_next() {
            Some(StreamItemWire::Chunk(x)) => {
                let w: Vec<i128> = words(&x.data).ok_or("a chunk without tokens")?.collect();
                // Each draft token up to the first that is not the model's own token, and that one:
                // so the last word of a step is never a draft token, but for one behind all of
                // them.
                let drafts = std::mem::take(&mut c.drafts);
                let right = |(i, d): (usize, &u32)| w.get(i) == Some(&i128::from(*d));
                let accepted = drafts.iter().enumerate().take_while(|x| right(*x)).count();
                if w.len() != accepted + 1 {
                    return Err(format!(
                        "{} tokens of one step, {w:?}, with the draft tokens {drafts:?}",
                        w.len()
                    ));
                }
                // Its words stand behind its first rows that give one.
                let from = *stay - rows_that_give[r];
                for (behind, one) in (from..).zip(&w) {
                    got.push(i64::try_from(*one).map_err(said("a token"))?);
                    at_rows.push((r, behind));
                }
                if !drafts.is_empty() {
                    *stay = u32::try_from(w.len()).map_err(said("the tokens"))?;
                }
                c.left -= u32::try_from(accepted).map_err(said("the tokens"))?;
                // It goes on from the step whose word is no draft token, and behind each before
                // that one stands an accepted one.
                let last = ran.step_inputs.len() - drafts.len() - 1 + accepted;
                let own = i64::try_from(w[accepted]).map_err(said("a token"))?;
                let numbers = drafts[..accepted]
                    .iter()
                    .map(|d| i64::from(*d))
                    .chain([own]);
                let (first, cells) = (to_usize(ran.first.into()), to_usize(c.cells.into()));
                let ends_page = |j: usize| needs_next && (first + j + 1).is_multiple_of(cells);
                for ((j, word), n) in ran
                    .step_inputs
                    .iter_mut()
                    .enumerate()
                    .skip(last - accepted)
                    .zip(numbers)
                {
                    *word = PassValue::Number(if ends_page(j) { 0 } else { n });
                }
                // The row at the last place of a page was not told the token, so nothing comes out
                // of it.
                (ran.resume_step, ran.resume_token) = if ends_page(last) && !behind_a_page {
                    (None, PassValue::Number(0))
                } else {
                    let step = u32::try_from(last).map_err(said("a step"))?;
                    (Some(step), PassValue::Number(own))
                };
            }
            other => return Err(format!("a client heard {other:?}")),
        }
        c.fed = true;
        c.left -= 1;
    }
    // The last one first, as their request slots came back.
    for (c, had) in cs.iter_mut().zip(&ending).rev() {
        if let Some(had) = had.as_ref().filter(|_| s.stands) {
            s.stand_in(c, had)?;
        }
    }
    let ran = (sent, ran);
    Ok(Step {
        made,
        calls,
        words: got,
        behind: at_rows,
        gives: rows_that_give,
        gone,
        stay,
        ran,
    })
}

/// A plan that makes a value of the auxiliary inputs of a request, as the session is asked for a
/// record of it: the plan, the kind of value, the units of its store, and whether the plan is
/// captured.
pub(crate) type Makes = (usize, usize, u32, bool);

/// What a record asked for on each GPU, and its launches there.
pub(crate) type OnEach = (Vec<Made>, Vec<Vec<Asked>>);

/// **A record that makes the next value that rows `from..to` of each of `next` read and that no
/// unit holds**, through the session, waited for. `None`: every one lies in the store. Else, on
/// each GPU, what it asked for and its launches.
pub(crate) fn value_step(
    s: &mut Running,
    gpus: &[Handle],
    (plan, kind, units, captured): Makes,
    next: &[(ReqIdWire, u32, u32)],
) -> Result<Option<OnEach>, String> {
    let number = |n: usize| u32::try_from(n).map_err(said("a number"));
    for gpu in gpus {
        on(gpu, listen)?;
    }
    let went = s.s.values_for(
        number(plan)?,
        AuxiliaryInputKind(number(kind)?),
        units,
        next,
    );
    let record = went.map_err(|e| format!("the record of a value by plan {plan}: {e:?}"))?;
    let went = record.is_some();
    if let Some(record) = record {
        // It has no tokens, so the request slots do not hear of its end: the session is asked for
        // it, and nothing here looks at the memory before that.
        s.s.wait_for(record)
            .map_err(said("the end of a value's record"))?;
    }
    let mut out = (vec![], vec![]);
    for gpu in gpus {
        let of = on(gpu, |b| {
            let (ops, loose) = heard(b)?;
            if !went {
                return Ok(None);
            }
            let calls = asked(b, &ops, &loose, Goes::Value { captured })?;
            Ok(Some((Made::keep(b.probe_dev(), ops, loose)?, calls)))
        })?;
        if let Some((made, calls)) = of {
            out.0.push(made);
            out.1.push(calls);
        }
    }
    Ok(went.then_some(out))
}

/// Where the bytes of a plan's step lie on one GPU.
pub(crate) struct Places {
    /// Every buffer on the GPU, in the order in which the plan's units first use them: what it
    /// holds, its first byte, its end.
    pub(crate) buffers: Vec<(String, u64, u64)>,
    /// The allocations that no other record keeps, address and bytes.
    pub(crate) own: Vec<(u64, usize)>,
    /// Each region of the pool that the GPU holds: its number in the model, and from its first byte
    /// in page 0 to the end of what it lies in.
    pub(crate) pools: Vec<(usize, u64, u64)>,
    /// Those of them that no plan writes on this GPU ([`idle_regions`]).
    pub(crate) idle: BTreeSet<usize>,
    /// Those of these that a drafter's passes write.
    passes: BTreeSet<usize>,
    /// The storage that the load plan names too and that a step writes: what it leaves there a
    /// drafter's passes read.
    pub(crate) handed: Vec<(u64, usize)>,
    /// The parts of the pool that the plan numbers and no launch of it names: a plan that takes no
    /// rows of requests leaves the pages alone.
    pub(crate) alone: Vec<(u64, u64)>,
    /// The store of what the model made of the auxiliary inputs of requests, whole.
    pub(crate) values: Vec<(u64, u64)>,
    /// The block table of each store of pages.
    pub(crate) table: Vec<(u64, u64)>,
    /// The block tables that the plan numbers and no launch of it names, for the reason of `alone`:
    /// every step with rows writes them, so they are no weights.
    pub(crate) idle_tables: Vec<(u64, u64)>,
    /// Each member of the plan's upload blocks: what it is, its first byte, its end.
    pub(crate) tables: Vec<(String, u64, u64)>,
    /// The first byte of each buffer that is on the GPU, by its number.
    pub(crate) by_number: Vec<Option<u64>>,
    /// For each call of the plan's graph, the storage of the buffers that no call before it names:
    /// first byte and end.
    pub(crate) taken: Vec<Vec<(u64, u64)>>,
    /// For each call of the plan's graph, the layers of the pool that it writes by its contract.
    pub(crate) writes: Vec<BTreeSet<usize>>,
    /// For each call of the plan's graph, whether it writes 16-bit floats alone.
    pub(crate) floats: Vec<bool>,
}

/// What no record may take for its own: the pool and the block tables of `stores`, and the store of
/// the values `made` ([`made_values`]). The weights are those that the load plan names.
fn lasts(h: &Home, stores: &[PagedStore], made: &BTreeSet<u64>) -> bool {
    matches!(h, Home::Pool(_))
        || matches!(h, Home::Shared(name) if stores.iter().any(|s| s.table == *name))
        || holds_made(h, made)
}

/// Whether `h` is the store of the values `made`.
fn holds_made(h: &Home, made: &BTreeSet<u64>) -> bool {
    matches!(h, Home::Value(n, _) if made.contains(n))
}

/// The nodes whose values a plan leaves in a store for the auxiliary inputs of a request: what it
/// states at its end and did not find at its start. The weights that every plan passes on are none
/// of them.
fn made_values(d: &DeploymentData, plans: &Plans) -> BTreeSet<u64> {
    let makes = plans
        .plans
        .iter()
        .zip(&d.plans)
        .filter(|(p, _)| matches!(p.role, PlanRole::Value(_)));
    let of = |a: &AssertData| {
        if let AssertData::Stores { target, .. } = a {
            Some(target.node.base.0)
        } else {
            None
        }
    };
    let left = |p: &PlanData| {
        let found: BTreeSet<u64> = p.entry.iter().filter_map(of).collect();
        p.exit
            .iter()
            .filter_map(of)
            .filter(|n| !found.contains(n))
            .collect::<Vec<_>>()
    };
    makes.flat_map(|(_, p)| left(p)).collect()
}

/// Whether plan `q` takes rows of requests, which have pages. One that makes a value of the
/// auxiliary inputs of a request has none.
pub(crate) fn takes_rows(plans: &Plans, q: usize) -> bool {
    !matches!(plans.plans[q].role, PlanRole::Value(_))
}

/// Whether plan `q` reads the pages of store `s` on rank `rank`'s GPU: a step does so in every
/// store, and a drafter's passes in those whose block table some launch of theirs is given.
fn reads_store(plans: &Plans, q: usize, rank: u64, s: &PagedStore) -> bool {
    let out = &plans.plans[q];
    let is_table = |b: &u64| {
        out.homes
            .iter()
            .any(|x| x.0 == rank && x.2 .0 == *b && x.1 == Home::Shared(s.table.clone()))
    };
    let given = |l: &LaunchWire| {
        l.args
            .iter()
            .any(|a| matches!(a, ArgWire::Ptr { buffer, .. } if is_table(&buffer.0)))
    };
    !matches!(out.role, PlanRole::Proposes { .. })
        || kernels(&plans.deployment, q, fixed().first_gpu + rank).any(given)
}

/// How the home of the table `name` of store `store` is printed, by which it is looked up among the
/// homes of `plans`: the tables of the first one have no number, and where each request's rows
/// start is one table for all stores of pages in the plans of some models.
fn table_of(plans: &Plans, name: &str, store: u64) -> String {
    let own = Home::Shared(format!("{name}.{store}"));
    let has = || {
        plans
            .plans
            .iter()
            .any(|p| p.staged.iter().any(|x| x.1 == own))
    };
    if store == 0 || (name == "starts" && !has()) {
        return format!("{:?}", Home::Shared(name.to_string()));
    }
    format!("{own:?}")
}

/// The table by which the kernels of store `s` know how far the rows of each request go. Behind a
/// window it counts from the first page that the request still has.
fn lengths_of(s: &PagedStore) -> &'static str {
    if s.back.is_some() {
        "listed"
    } else {
        "lens"
    }
}

/// The members of plan `q`'s upload blocks on rank `rank`'s GPU: a member lies in the block's
/// buffer there as it does in the block's inbox, and ends where the next one starts. `span` gives a
/// buffer's first byte and its end. The plan names the members of a block that two GPUs share once,
/// so they are looked up by the inbox that both ranks' homes name.
fn members(
    plans: &Plans,
    q: usize,
    rank: u64,
    span: impl Fn(usize) -> Option<(u64, u64)>,
) -> Result<Vec<(String, u64, u64)>, String> {
    let out = &plans.plans[q];
    let mut all = vec![];
    for (_, home, inbox) in out.homes.iter().filter(|x| x.0 == rank) {
        let Home::Block(picks, Side::Inbox) = home else {
            continue;
        };
        let device = out
            .homes
            .iter()
            .find(|x| x.0 == rank && x.1 == Home::Block(*picks, Side::Device));
        let (lo, hi) = device
            .and_then(|x| span(to_usize(x.2 .0)))
            .ok_or(format!("plan {q}: {home:?} has no buffer on GPU {rank}"))?;
        let mut here: Vec<(u64, &Home)> = out
            .staged
            .iter()
            .filter(|x| x.2 == *inbox)
            .map(|x| (x.3, &x.1))
            .collect();
        here.sort_by_key(|a| a.0);
        here.dedup();
        for (k, (off, home)) in here.iter().enumerate() {
            let end = here[k..]
                .iter()
                .map(|x| x.0)
                .find(|x| x > off)
                .map_or(hi, |x| lo + x);
            all.push((format!("{home:?}"), lo + off, end));
        }
    }
    let paged: Vec<&PagedStore> = plans
        .stores
        .iter()
        .filter(|s| takes_rows(plans, q) && reads_store(plans, q, rank, s))
        .collect();
    // A drafter's first pass alone only writes, by a list of the rows' places: it is given no
    // table.
    let named: Vec<&str> = plans.stores.iter().map(|s| s.table.as_str()).collect();
    let row = fixed().first_gpu + rank;
    let lacks = match out.role {
        PlanRole::Proposes { .. } => {
            guard::without_places(&plans.deployment, q, (row, rank), &out.homes, &named)
        }
        _ => vec![],
    };
    if !lacks.is_empty() {
        return Err(format!("plan {q}, GPU {rank}: {lacks:?}"));
    }
    let tables = paged
        .into_iter()
        .flat_map(|s| ["starts", lengths_of(s)].map(|t| table_of(plans, t, s.store)));
    // Of a drafter's passes only what the plan has: V4's first pass alone writes rows into a
    // window's store, and none of its launches or facts asks how many of a request's rows are
    // listed there.
    let has = |t: &String| {
        out.homes
            .iter()
            .any(|x| x.0 == rank && format!("{:?}", x.1) == *t)
    };
    let passes = matches!(out.role, PlanRole::Proposes { .. });
    let mut wanted = tables.into_iter().filter(|t| !passes || has(t));
    if let Some(none) = wanted.find(|t| !all.iter().any(|x| x.0 == *t)) {
        return Err(format!(
            "plan {q}: no upload block of GPU {rank} has {none}"
        ));
    }
    Ok(all)
}

/// For each buffer of plan `q`, when a launch first names it: before all others if none does.
fn first_use(plans: &Plans, q: usize) -> Vec<usize> {
    let d = &plans.deployment;
    let mut first = vec![0; d.plans[q].frame.buffers.len()];
    let events = d.plans[q]
        .units
        .iter()
        .filter_map(|u| d.contracts.get(to_usize(u.contract.0)))
        .flat_map(|c| &c.events);
    for (n, l) in events.flat_map(|e| &e.launches).enumerate() {
        for a in &l.args {
            if let ArgWire::Ptr { buffer, .. } = a {
                if let Some(f @ 0) = first.get_mut(to_usize(buffer.0)) {
                    *f = n + 1;
                }
            }
        }
    }
    first
}

/// The homes in which some plan has memory that it calls by none of the load plan's names: `row`
/// has the home of each allocation of a plan. The load plan's working memory lies in such a home
/// where the steps have theirs too, and what a step leaves there is compared. What outlives a
/// record has one name in every plan.
fn under_other_names(
    d: &DeploymentData,
    plans: &Plans,
    load: usize,
    row: &dyn Fn(usize) -> Vec<usize>,
) -> BTreeSet<usize> {
    let loaded: BTreeSet<(u64, &Home)> = plans.plans[load]
        .homes
        .iter()
        .map(|x| (x.0, &x.1))
        .collect();
    let others = |q: usize| {
        let buffers = &d.plans[q].frame.buffers;
        let named = plans.plans[q]
            .homes
            .iter()
            .filter(|x| loaded.contains(&(x.0, &x.1)));
        let named: BTreeSet<usize> = named
            .map(|x| to_usize(buffers[to_usize(x.2 .0)].alloc))
            .collect();
        row(q)
            .into_iter()
            .enumerate()
            .filter(move |(a, _)| !named.contains(a))
            .map(|(_, h)| h)
    };
    (0..plans.plans.len())
        .filter(|q| *q != load)
        .flat_map(others)
        .collect()
}

/// The regions of the pool that the plans have on the GPU of row `row` and that no step writes
/// there: a planner gives each GPU every region, whether it uses it or not, and a drafter's own
/// store is written by its passes alone. The second set has those of the passes. One that some step
/// writes there is due in every size, and one of these has to stay as it is in each.
fn idle_regions(plans: &Plans, row: u64) -> [BTreeSet<usize>; 2] {
    let rank = row - fixed().first_gpu;
    let (mut here, mut written, mut passes) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for (q, p) in plans.plans.iter().enumerate() {
        let region = |b: &u64| pool_of_buffer(&p.homes, rank, *b);
        here.extend(
            p.homes
                .iter()
                .filter(|x| x.0 == rank)
                .filter_map(|x| region(&x.2 .0)),
        );
        let by = if matches!(p.role, PlanRole::Proposes { .. }) {
            &mut passes
        } else {
            &mut written
        };
        by.extend(
            writes(&plans.deployment, q, row)
                .iter()
                .flatten()
                .filter_map(region),
        );
    }
    [
        here.difference(&written).copied().collect(),
        passes.difference(&written).copied().collect(),
    ]
}

/// For each allocation of plan `q` on the GPU of row `row`, whose homes are `homes`: its home, and
/// the regions of the pool that the plan has there.
fn regions_at(
    d: &DeploymentData,
    plans: &Plans,
    q: usize,
    row: u64,
    homes: &[usize],
) -> Vec<(usize, BTreeSet<usize>)> {
    let (frame, rank) = (&d.plans[q].frame, row - fixed().first_gpu);
    let mut regions: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (_, home, b) in plans.plans[q].homes.iter().filter(|x| x.0 == rank) {
        if let Home::Pool(l) = home {
            regions
                .entry(to_usize(frame.buffers[to_usize(b.0)].alloc))
                .or_default()
                .insert(to_usize(*l));
        }
    }
    let on = |a: &usize| frame.allocs.get(*a).is_some_and(|x| x.device == row);
    let of = homes.iter().enumerate().filter(|(a, _)| on(a));
    of.map(|(a, home)| (*home, regions.get(&a).cloned().unwrap_or_default()))
        .collect()
}

/// The home of each allocation of each plan; the homes on the GPU of row `row`, by their numbers;
/// and which of that GPU's allocations `allocs` is the first of them, the others being the ones
/// behind it.
#[allow(clippy::type_complexity, reason = "three lists for two callers")]
fn homes_here(
    d: &DeploymentData,
    row: u64,
    allocs: &[(u64, usize)],
) -> Result<(coral_collections::ragged::Ragged<usize>, Vec<usize>, usize), String> {
    let (homes, of) = place_allocation_ranges(d).map_err(said("the homes"))?;
    // The homes of this GPU, by their numbers.
    let here: Vec<usize> = (0..homes.len())
        .filter(|h| homes[*h].device == row)
        .collect();
    let same = |k: &usize| {
        here.iter()
            .zip(&allocs[*k..])
            .all(|(h, a)| to_usize(homes[*h].size) == a.1)
    };
    let starts: Vec<usize> = (0..=allocs
        .len()
        .checked_sub(here.len())
        .ok_or("fewer allocations than homes")?)
        .filter(|k| same(k))
        .collect();
    let [from] = starts[..] else {
        return Err(format!(
            "the homes are the GPU's allocations from {starts:?} on, not from one place"
        ));
    };
    Ok((of, here, from))
}

/// Where each buffer of plan `q` lies on the GPU of row `row`, from its first byte to its end;
/// `None` for one that is not there. Of a plan that takes no step too, as the load.
pub(crate) fn buffers_of(
    d: &DeploymentData,
    q: usize,
    row: u64,
    allocs: &[(u64, usize)],
) -> Result<Vec<Option<(u64, u64)>>, String> {
    let (of, here, from) = homes_here(d, row, allocs)?;
    let frame = &d.plans[q].frame;
    let top: Vec<i64> = frame.params.iter().map(|r| r.1).collect();
    let sized = frame_sizes(frame, &top).map_err(said("the frame"))?;
    let one = |(b, x): (&BufferData, &(i64, i64))| {
        let home = of.row(q).get(to_usize(b.alloc))?;
        let k = here.iter().position(|h| h == home)?;
        let first = allocs.get(from + k)?.0;
        let at = |x: i64| u64::try_from(x).ok().map(|x| first + x);
        Some((at(x.0)?, at(x.1)?))
    };
    Ok(frame.buffers.iter().zip(&sized.spans).map(one).collect())
}

/// The places of plan `q`'s bytes on the GPU of row `row`: its frame over the path's homes there,
/// which are that GPU's allocations `allocs` in order.
fn places(
    d: &DeploymentData,
    plans: &Plans,
    q: usize,
    row: u64,
    allocs: &[(u64, usize)],
) -> Result<Places, String> {
    let (of, here, from) = homes_here(d, row, allocs)?;
    let home_of = |q: usize, b: usize| {
        of.row(q)
            .get(to_usize(d.plans[q].frame.buffers[b].alloc))
            .copied()
    };
    let base = |h: usize| {
        here.iter()
            .position(|x| *x == h)
            .and_then(|k| allocs.get(from + k))
            .map(|a| a.0)
    };
    let rank = row - fixed().first_gpu;
    let load = plans
        .plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .ok_or("no load plan")?;
    let (written, made) = (&plans.stores[..], made_values(d, plans));
    let mut kept: Vec<usize> = plans.plans[load]
        .homes
        .iter()
        .filter_map(|x| home_of(load, to_usize(x.2 .0)))
        .collect();
    let scratch = under_other_names(d, plans, load, &|q| of.row(q).to_vec());
    // By the places of every plan: which regions are no more than a step's own memory here.
    let on_each: Vec<Vec<(usize, BTreeSet<usize>)>> = (0..plans.plans.len())
        .map(|p| regions_at(d, plans, p, row, of.row(p)))
        .collect();
    let loose = probe::own_regions(&on_each);
    let here = on_each
        .iter()
        .flatten()
        .flat_map(|x| &x.1)
        .copied()
        .collect();
    probe::agree(rank, &here, &kept_regions(d, plans, rank), &loose)?;
    let lent: BTreeSet<usize> = on_each
        .iter()
        .flatten()
        .filter(|(_, regions)| !regions.is_disjoint(&loose))
        .map(|x| x.0)
        .collect();
    // The load plan names every weight, and also what a step hands to a drafter's passes, which
    // every plan has under one number. A step writes no weight: so what some step writes is
    // compared.
    let stepped = |q: usize| {
        let of = guard::written(&plans.deployment, q, row).into_iter();
        of.filter_map(move |b| home_of(q, to_usize(b)))
    };
    let steps: Vec<usize> = (0..plans.plans.len())
        .filter(|q| {
            let role = &plans.plans[*q].role;
            matches!(
                role,
                PlanRole::Serving(_) | PlanRole::Using(_) | PlanRole::Proposes { .. }
            )
        })
        .collect();
    // The same by name: a target may lay weights and what is handed on side by side in one
    // allocation.
    let by_steps: BTreeSet<&Home> = steps
        .iter()
        .flat_map(|q| {
            let of = guard::written(&plans.deployment, *q, row);
            plans.plans[*q]
                .homes
                .iter()
                .filter(move |x| x.0 == rank && of.contains(&x.2 .0))
                .map(|x| &x.1)
        })
        .collect();
    let stepped: BTreeSet<usize> = steps.into_iter().flat_map(stepped).collect();
    kept.retain(|h| !scratch.contains(h) && !lent.contains(h) && !stepped.contains(h));
    let keeps = |h: &Home| {
        lasts(h, written, &made) && !matches!(h, Home::Pool(l) if loose.contains(&to_usize(*l)))
    };
    kept.extend(
        plans.plans[q]
            .homes
            .iter()
            .filter(|x| keeps(&x.1))
            .filter_map(|x| home_of(q, to_usize(x.2 .0))),
    );

    let loaded: BTreeSet<&Home> = plans.plans[load]
        .homes
        .iter()
        .filter(|x| x.0 == rank)
        .map(|x| &x.1)
        .collect();
    let frame = &d.plans[q].frame;
    let top: Vec<i64> = frame.params.iter().map(|r| r.1).collect();
    let sized = frame_sizes(frame, &top).map_err(said("the frame"))?;
    // Every allocation of the plan on the GPU is the record's own, or is told as one that outlasts
    // it: none is left out without a word.
    let (mut own, mut lasting, mut handed, mut stays) = (vec![], vec![], vec![], vec![]);
    for (a, h) in of
        .row(q)
        .iter()
        .enumerate()
        .filter(|(a, _)| frame.allocs.get(*a).is_some_and(|x| x.device == row))
    {
        let n = usize::try_from(sized.alloc_bytes[a]).map_err(said("an allocation"))?;
        let first = base(*h).ok_or(format!("plan {q}: allocation {a} on the GPU has no place"))?;
        if n > 0 && !kept.contains(h) {
            let here = |x: &&(u64, Home, BufferIxWire)| {
                x.0 == rank && to_usize(frame.buffers[to_usize(x.2 .0)].alloc) == a
            };
            let named: Vec<_> = plans.plans[q]
                .homes
                .iter()
                .filter(here)
                .filter(|x| loaded.contains(&x.1))
                .collect();
            let (names, weights): (Vec<_>, Vec<_>) =
                named.into_iter().partition(|x| by_steps.contains(&x.1));
            if weights.is_empty() {
                own.push((first, n));
                handed.extend((!names.is_empty()).then_some((first, n)));
            } else {
                // Weights lie beside it: a round may fill what the steps write there, and nothing
                // else.
                let other = plans.plans[q]
                    .homes
                    .iter()
                    .filter(here)
                    .find(|x| !loaded.contains(&x.1));
                if let Some((_, home, _)) = other {
                    return Err(format!("plan {q}, GPU {rank}: {home:?} lies beside weights and the load plan does not name it: nobody would compare it"));
                }
                let of = names
                    .iter()
                    .map(|x| sized.spans[to_usize(x.2 .0)])
                    .filter(|x| x.0 < x.1);
                let of: BTreeSet<(i64, i64)> = of.collect();
                let bytes = |x: i64| usize::try_from(x).map_err(said("a buffer"));
                let mut from = 0;
                for (lo, hi) in of {
                    let (lo, hi) = (bytes(lo)?, bytes(hi)?);
                    if lo < from {
                        return Err(format!(
                            "plan {q}: two values that a step hands on overlap in allocation {a}"
                        ));
                    }
                    stays.extend((from < lo).then_some((first + from as u64, first + lo as u64)));
                    own.push((first + lo as u64, hi - lo));
                    handed.push((first + lo as u64, hi - lo));
                    from = hi;
                }
                stays.extend((from < n).then_some((first + from as u64, first + n as u64)));
                let written: usize = own
                    .iter()
                    .filter(|o| o.0 >= first && o.0 < first + n as u64)
                    .map(|o| o.1)
                    .sum();
                lasting.push((true, n - written));
                say(&format!(
                    "BESIDE WEIGHTS plan {q}, GPU {rank}: of {n} bytes with {} weights the steps write {written}",
                    weights.len()
                ));
            }
            if !names.is_empty() {
                let names: Vec<&Home> = names.iter().map(|x| &x.1).collect();
                say(&format!("HANDED ON plan {q}, GPU {rank}: {names:?}, under one name in every plan and written by a step: compared"));
            }
        } else if n > 0 {
            let here = |x: &&(u64, Home, BufferIxWire)| {
                to_usize(frame.buffers[to_usize(x.2 .0)].alloc) == a
            };
            let names: Vec<&Home> = plans.plans[q]
                .homes
                .iter()
                .filter(here)
                .map(|x| &x.1)
                .collect();
            // The load plan names the pool and the block table too, so these are asked for first. A
            // weight goes by the load plan's name for it.
            let table = names.iter().any(|h| keeps(h));
            let weight = !table
                && names
                    .iter()
                    .any(|h| plans.plans[load].homes.iter().any(|x| x.1 == **h));
            if !weight && !table {
                return Err(format!(
                    "plan {q}: {names:?} is kept from the comparison, and is no weight, page or block table"
                ));
            }
            lasting.push((weight, n));
            stays.push((first, first + n as u64));
        }
    }
    // A round fills its own memory with random bytes: a weight there would be gone for every step
    // behind it, and launches and graph would still agree.
    for (_, home, b) in plans.plans[q]
        .homes
        .iter()
        .filter(|x| x.0 == rank && loaded.contains(&x.1))
    {
        let mine = matches!(home, Home::Pool(l) if loose.contains(&to_usize(*l)));
        let outlives = !mine
            && !by_steps.contains(home)
            && !home_of(q, to_usize(b.0)).is_some_and(|h| scratch.contains(&h));
        let (Some(from), (lo, hi)) = (
            home_of(q, to_usize(b.0)).and_then(base),
            sized.spans[to_usize(b.0)],
        ) else {
            continue;
        };
        let place = |x: i64| u64::try_from(x).map(|x| from + x).map_err(said("a buffer"));
        let (lo, hi) = (place(lo)?, place(hi)?);
        if outlives && own.iter().any(|(o, n)| *o < hi && lo < o + *n as u64) {
            return Err(format!(
                "plan {q}, GPU {rank}: {home:?} outlives a record, no step writes it, and a round would fill it"
            ));
        }
    }
    for (what, weight) in [("weights", true), ("the pool and the block table", false)] {
        let of: Vec<usize> = lasting
            .iter()
            .filter(|x| x.0 == weight)
            .map(|x| x.1)
            .collect();
        say(&format!(
            "NOT COMPARED plan {q}, GPU {rank}: {what}: {} allocations, {} bytes",
            of.len(),
            of.iter().sum::<usize>()
        ));
    }
    if !loose.is_empty() {
        say(&format!(
            "OWN plan {q}, GPU {rank}: the regions {loose:?} are this step's own memory here and are compared as that: they have not one place in all plans, so no step finds in them what another one left"
        ));
    }
    let (mut buffers, mut pools, mut table) = (vec![], vec![], vec![None; written.len()]);
    let mut values = vec![];
    let mut by_number = vec![None; frame.buffers.len()];
    for (b, x) in by_number.iter_mut().enumerate() {
        let lo = u64::try_from(sized.spans[b].0).map_err(said("a buffer"))?;
        *x = home_of(q, b).and_then(base).map(|first| first + lo);
    }
    let span = |b: usize| {
        let (lo, hi) = sized.spans[b];
        Some((
            by_number[b]?,
            by_number[b]?.checked_add_signed(hi.checked_sub(lo)?)?,
        ))
    };
    let tables = members(plans, q, rank, span)?;
    if matches!(plans.plans[q].role, PlanRole::Proposes { .. }) {
        // What the passes start from: what outlives a record, what went up for them, and what the
        // step before them left. Planted: without the last some buffer is read that nobody made.
        let handed = handed
            .iter()
            .map(|h: &(u64, usize)| (h.0, h.0 + h.1 as u64));
        let without: Vec<(u64, u64)> = stays
            .iter()
            .copied()
            .chain(tables.iter().map(|t| (t.1, t.2)))
            .collect();
        let with: Vec<(u64, u64)> = without.iter().copied().chain(handed).collect();
        let of = |those: &BTreeSet<u64>| -> Vec<&Home> {
            // A library's workspace holds nothing that is read before the library wrote it.
            let scratch = |h: &Home| {
                crate::card::SCRATCH
                    .iter()
                    .any(|s| probe::has_role(&format!("{h:?}"), s))
            };
            let of = plans.plans[q]
                .homes
                .iter()
                .filter(|x| x.0 == rank && those.contains(&x.2 .0))
                .map(|x| &x.1);
            of.filter(|h| !scratch(h)).collect()
        };
        let found = |there: &[(u64, u64)]| {
            guard::from_nowhere(&plans.deployment, q, row, there, |b| span(to_usize(b)))
        };
        let (found, planted) = (found(&with), of(&found(&without).read));
        // A kernel sets a bit in an error word and nobody reads it: whoever changes another buffer
        // that nobody made leaves an older record's bytes in it.
        let words = |h: &&Home| probe::has_role(&format!("{h:?}"), "err");
        let (changed, sent) = (of(&found.changed), of(&found.sent));
        let none: Vec<&Home> = of(&found.read)
            .into_iter()
            .chain(changed.iter().copied().filter(|h| !words(h)))
            .collect();
        say(&format!(
            "MADE plan {q}, GPU {rank}: read and made by nobody {none:?}; without what the step hands on {planted:?}; changed alone {changed:?}, sent for nobody {sent:?}"
        ));
        let names: BTreeSet<String> = plans.plans[q]
            .homes
            .iter()
            .filter(|x| x.0 == rank)
            .map(|x| format!("{:?}", x.1))
            .collect();
        say(&format!("BUFFERS plan {q}, GPU {rank}: {names:?}"));
        if !none.is_empty() || planted.is_empty() {
            return Err(format!("plan {q}, GPU {rank}: the passes read {none:?}, which nobody made; without what the step hands on {planted:?}"));
        }
    }
    let mut seen = vec![false; frame.buffers.len()];
    let mut news = |a: &ArgWire| match a {
        ArgWire::Ptr { buffer, .. }
            if !std::mem::replace(seen.get_mut(to_usize(buffer.0))?, true) =>
        {
            span(to_usize(buffer.0))
        }
        _ => None,
    };
    let taken = kernels(&plans.deployment, q, row)
        .map(|l| l.args.iter().filter_map(&mut news).collect())
        .collect();
    let layer_of = |b: &u64| pool_of_buffer(&plans.plans[q].homes, rank, *b);
    let writes = writes(&plans.deployment, q, row)
        .iter()
        .map(|w| w.iter().filter_map(layer_of).collect())
        .collect();
    let floats = floats(&plans.deployment, q, row);
    let [idle, passes] = idle_regions(plans, row)
        .map(|of| of.difference(&loose).copied().collect::<BTreeSet<usize>>());
    let of_passes = matches!(plans.plans[q].role, PlanRole::Proposes { .. });
    // One that nobody writes there holds nothing that a launch could read.
    let given = |l: &LaunchWire| {
        let of = |a: &ArgWire| {
            if let ArgWire::Ptr { buffer, .. } = a {
                layer_of(&buffer.0)
            } else {
                None
            }
        };
        // Its own store is the passes' to write, and nobody else's.
        let theirs = |region: &usize| of_passes && passes.contains(region);
        l.args
            .iter()
            .filter_map(of)
            .find(|region| idle.contains(region) && !theirs(region))
    };
    if let Some(region) = kernels(&plans.deployment, q, row).find_map(given) {
        return Err(format!(
            "plan {q}, GPU {rank}: a launch is given region {region}, which no plan writes there"
        ));
    }
    let first = first_use(plans, q);
    let mut named: Vec<_> = plans.plans[q]
        .homes
        .iter()
        .filter(|x| x.0 == rank)
        .collect();
    named.sort_by_key(|x| first[to_usize(x.2 .0)]);
    let (paged, mut alone, mut idle_tables) = (takes_rows(plans, q), vec![], vec![]);
    for (_, home, ix) in named {
        let b = to_usize(ix.0);
        // Every plan numbers all that outlives a record, the pages and the block tables too. One
        // that takes no rows of requests is to have no launch that names them: one with such a
        // launch is refused below.
        let idle = !paged && first[b] == 0;
        let store = |name: &str| written.iter().position(|s| s.table == name);
        let Some(first) = home_of(q, b).and_then(base) else {
            continue;
        };
        let place = |x: i64| {
            u64::try_from(x)
                .map(|x| first + x)
                .map_err(said("a buffer"))
        };
        let (lo, hi) = (place(sized.spans[b].0)?, place(sized.spans[b].1)?);
        match home {
            Home::Pool(_) if idle => {
                alone.push((lo, hi));
                continue;
            }
            Home::Shared(name) if idle && store(name).is_some() => {
                idle_tables.push((lo, hi));
                continue;
            }
            Home::Pool(l) if !loose.contains(&to_usize(*l)) => pools.push((to_usize(*l), lo, hi)),
            Home::Shared(name) => {
                if let Some(s) = store(name) {
                    table[s] = Some((lo, hi));
                }
            }
            home if holds_made(home, &made) => values.push((lo, hi)),
            _ => {}
        }
        buffers.push((format!("{home:?}"), lo, hi));
    }
    pools.sort_unstable();
    pools.dedup();
    // Every region that any plan keeps on this GPU, once: another GPU may hold others.
    let layer = |h: &Home| {
        if let Home::Pool(l) = h {
            Some(to_usize(*l))
        } else {
            None
        }
    };
    let here = plans
        .plans
        .iter()
        .flat_map(|p| &p.homes)
        .filter(|x| x.0 == rank);
    let kept_here: BTreeSet<usize> = here
        .filter_map(|x| layer(&x.1))
        .filter(|l| !loose.contains(l))
        .collect();
    let whole = pools.iter().map(|p| p.0).eq(kept_here.iter().copied());
    let named = table.iter().flatten().count();
    if (paged && !whole) || (!paged && (!pools.is_empty() || named > 0)) || own.is_empty() {
        return Err(format!(
            "plan {q}, GPU {rank}: {} regions of the pool, where the plans keep {kept_here:?} there, {named} block tables, {} allocations of its own",
            pools.len(),
            own.len()
        ));
    }
    let table = if paged { table } else { vec![] };
    let table = table.into_iter().collect::<Option<_>>().ok_or(format!(
        "plan {q}, GPU {rank}: it reads no block table of some store"
    ))?;
    Ok(Places {
        buffers,
        own,
        pools,
        alone,
        values,
        table,
        idle_tables,
        tables,
        by_number,
        taken,
        writes,
        floats,
        idle,
        passes,
        handed,
    })
}

/// The pages in the first rows of the block table at `table`, as the GPU has it now: of each row as
/// many as `counts` says.
fn table_pages(gpu: &Handle, table: (u64, u64), counts: &[usize]) -> Result<Vec<u64>, String> {
    let row = to_usize(table.1 - table.0) / to_usize(fixed().max_requests);
    let got = table_bytes(gpu, table, counts.len() * row)?;
    let word = |r: &[u8]| r.iter().rev().fold(0, |x, b| x << 8 | u64::from(*b));
    Ok(got
        .chunks_exact(row)
        .zip(counts)
        .flat_map(|(r, k)| r.chunks_exact(4).take(*k).map(word))
        .collect())
}

/// The first `n` bytes of the block table at `table`, as the GPU has it now.
fn table_bytes(gpu: &Handle, table: (u64, u64), n: usize) -> Result<Vec<u8>, String> {
    on(gpu, |b| {
        let dev = b.probe_dev();
        let slot = dev.alloc_host(n).map_err(said("a slot"))?;
        let pair = (
            RawAddr::MappedHost(slot.addr()),
            RawAddr::Device(table.0),
            n,
        );
        dev.copy(0, &[pair], false)
            .map_err(said("the table's copy"))?;
        dev.drain().map_err(said("the table's end"))?;
        let mut got = vec![0; n];
        dev.read_host(&slot, 0, &mut got)
            .map_err(said("the table"))?;
        Ok(got)
    })
}

/// More places than the draft tokens of any step run past a request's last token: a page of rows
/// less one.
const DRAFTS_BEHIND: u32 = 15;

/// The smallest plan for `rows` requests with `steps` steps. One of as many requests as steps takes
/// one step a request.
pub(crate) fn plan_for(plans: &Plans, rows: usize, steps: usize) -> Result<usize, String> {
    plan_among(plans, rows, steps, false)
}

/// Whether plan `p` takes requests with a state and draft tokens alone, and no row of a prompt.
pub(crate) fn drafts_alone(p: &PlanOut) -> bool {
    p.draft_tokens > 0 && !p.takes_prompts
}

/// The same; `uses`: among the plans for a record in which some row reads an auxiliary input of its
/// request, and else among the others.
pub(crate) fn plan_among(
    plans: &Plans,
    rows: usize,
    steps: usize,
    uses: bool,
) -> Result<usize, String> {
    let class = |p: &PlanOut| match &p.role {
        PlanRole::Serving(c) if !uses && !drafts_alone(p) => {
            Some((to_usize(c.tokens), to_usize(c.requests)))
        }
        PlanRole::Using(c) if uses => Some((to_usize(c.tokens), to_usize(c.requests))),
        _ => None,
    };
    // `CLASS`: prompts go into a class of so many steps at least, where a smaller one would take
    // them.
    let least = std::env::var("CLASS")
        .ok()
        .and_then(|x| x.parse().ok())
        .filter(|_| rows != steps)
        .unwrap_or(0);
    let fits = |c: &(usize, usize)| {
        c.1 >= rows && c.0 >= steps.max(least) && (rows == steps || c.0 != c.1)
    };
    let all = plans
        .plans
        .iter()
        .enumerate()
        .filter_map(|(q, p)| Some((class(p).filter(fits)?, q)));
    all.min()
        .map(|x| x.1)
        .ok_or(format!("no plan for {rows} requests with {steps} steps"))
}

/// `ENGINE`: the units of one step in the place of the comparison; with `ENGINE=memory` whether
/// each kind of them keeps to its contract's memory.
fn engine_alone() -> bool {
    std::env::var_os("ENGINE").is_some()
}

/// The steps that the session took, in order.
struct Taken {
    cases: Vec<Case>,
    /// The pool on each GPU.
    pages: Vec<Kept>,
    /// The plans of which no step was taken.
    missing: Vec<Numbered>,
    /// The plans whose steps all had fewer requests than the plan takes, with the most that one
    /// had.
    fewer: Vec<(Numbered, usize)>,
}

/// A plan by its number, with its size, (requests, steps). Two plans may be of one size, so the
/// size alone names none.
type Numbered = (usize, (u64, u64));

/// Those of `serving` that are not among the plans `taken`.
fn left_out(serving: &[Numbered], taken: &[usize]) -> Vec<Numbered> {
    serving
        .iter()
        .copied()
        .filter(|x| !taken.contains(&x.0))
        .collect()
}

/// [`left_out`] on three made-up plans, two of them of one size: a step of the first of the two is
/// none of the second.
fn planted_left_out() -> Result<(), String> {
    let three = [(0, (32, 512)), (1, (32, 1024)), (4, (32, 1024))];
    if left_out(&three, &[0, 1]) == [three[2]]
        && left_out(&three, &[0, 4]) == [three[1]]
        && left_out(&three, &[4, 1, 0]).is_empty()
    {
        Ok(())
    } else {
        Err("planted: a plan without a step is not told beside another one of its size".into())
    }
}

/// What stays the same from step to step.
pub(crate) struct Fixed<'a> {
    pub(crate) plans: &'a Plans,
    pub(crate) d: DeploymentData,
    pub(crate) gpus: &'a [Handle],
    /// The GPUs' allocations as the session made them.
    pub(crate) allocs: Vec<Vec<(u64, usize)>>,
    /// The pages of the store that keeps every row, or of the first one.
    pub(crate) count: u64,
    /// The rows of a page.
    pub(crate) cells: u32,
    /// As [`regions_of`].
    pub(crate) regions: &'a [Region],
    /// As [`blocks_of`].
    pub(crate) blocks: &'a [u64],
    /// As [`halves_of`].
    pub(crate) halves: bool,
    /// Which of a plan's numbers is which count, as the plan verifier finds it: the server sets
    /// them by these names.
    pub(crate) names: KeyParts,
}

/// The names of the plans' numbers ([`Fixed::names`]).
///
/// # Errors
/// The plan verifier's.
fn names_of(d: &DeploymentData) -> Result<KeyParts, String> {
    let find = || {
        let (nodes, lens) = derive_expansions(&d.reference_graph, &d.cert, &mut 0)
            .map_err(|e| format!("the plans' graph: {e:?}"))?;
        let forms = check_key_forms(d, &nodes, &lens, &mut 0);
        Ok(forms.map_err(|e| format!("the plans' keys: {e:?}"))?.parts)
    };
    // The graph of a model of many layers is walked in depth.
    std::thread::scope(|s| {
        let found = std::thread::Builder::new()
            .stack_size(1 << 28)
            .spawn_scoped(s, find)
            .map_err(said("a thread for the plans' keys"))?;
        found.join().map_err(|_| "the plans' keys: a panic")?
    })
}

impl Fixed<'_> {
    /// The number of each store's first page among those of all ([`Pools`]).
    fn firsts(&self) -> Vec<u64> {
        let units = self.plans.stores.iter().map(|s| s.units);
        units
            .scan(0, |next, n| Some(std::mem::replace(next, *next + n)))
            .collect()
    }
}

/// Four bytes as a number.
fn word(b: &[u8]) -> u32 {
    b.iter().rev().fold(0, |n, b| n << 8 | u32::from(*b))
}

/// What one set's step was: all that a [`Case`] keeps of it.
#[derive(Default)]
pub(crate) struct Half {
    pub(crate) made: Vec<Made>,
    pub(crate) pages: Vec<u64>,
    pub(crate) words: Vec<i64>,
    /// Where each of these stands among the words that the step gives the host ([`word_places`]).
    pub(crate) word_places: Vec<usize>,
    /// How many requests give one.
    pub(crate) givers: usize,
    /// How many rows give one on the GPU: more than `words`, where draft tokens were rejected.
    pub(crate) outputs: usize,
    /// The pages that the requests should have between them.
    pub(crate) asked: usize,
    /// Of each request, where its rows start in the record and its length after the step, as
    /// uploaded.
    pub(crate) starts: Vec<u32>,
    pub(crate) lengths: Vec<u32>,
    /// The rows that the step writes, each by its page and its place there.
    pub(crate) rows: Vec<(u64, u32)>,
    /// How far a request's length is from the end of its rows in the record: that is what places
    /// its rows in its pages.
    pub(crate) length_offsets: Vec<i64>,
    /// What each request does with the store of states. Empty for a model without.
    pub(crate) units: Vec<Moves>,
    /// The unit in which each request's state is behind the step: that after the last of its rows
    /// that stays.
    pub(crate) stay: Vec<u64>,
    /// Whether each request had no step before.
    pub(crate) fresh: Vec<bool>,
    /// As in [`Step`]. None behind a pass, which has none behind it.
    pub(crate) ran: Option<(InvocationIdWire, Vec<DraftRequest>)>,
    /// As in [`Step`].
    pub(crate) gone: Vec<Vec<usize>>,
    /// Behind a pass the parameters of its plan, and how many rows its first pass has for each
    /// request. Empty for a step.
    pub(crate) of_pass: (Vec<i64>, Vec<i64>),
}

/// The plan for `rows` requests with `steps` rows in all, and where its bytes lie on each GPU.
pub(crate) fn placed(
    f: &Fixed<'_>,
    name: &str,
    rows: usize,
    steps: usize,
) -> Result<(usize, Vec<Places>), String> {
    placed_at(f, name, plan_for(f.plans, rows, steps)?)
}

/// The same of plan `plan`.
pub(crate) fn placed_at(
    f: &Fixed<'_>,
    name: &str,
    plan: usize,
) -> Result<(usize, Vec<Places>), String> {
    let on_each = (fixed().first_gpu..).zip(&f.allocs);
    let ps = on_each
        .map(|(row, a)| places(&f.d, f.plans, plan, row, a))
        .collect::<Result<Vec<Places>, _>>()?;
    let role = &f.plans.plans[plan].role;
    say(&format!("{name}: plan {plan} {role:?}"));
    Ok((plan, ps))
}

/// Where the rows `from..to` of a request lie, whose pages are `own`, each of `cells` rows: page
/// and place. `None` where a row has no page.
fn reached(own: &[u64], from: u32, to: u32, cells: u32) -> Option<Vec<(u64, u32)>> {
    (from..to)
        .map(|row| Some((*own.get(to_usize((row / cells).into()))?, row % cells)))
        .collect()
}

/// The same places reckoned another way, from what the kernels read: the rows of request `r` are
/// those between its start and the next one's in the uploaded table, and they end at its uploaded
/// length; those of a request that has `back` rows before them are taken so many rows earlier.
/// `counts` pages of `pages` are each request's. `None` where a row has no page.
fn by_uploads(
    [starts, lengths]: [&[u32]; 2],
    (counts, pages): (&[usize], &[u64]),
    cells: u32,
    back: u32,
) -> Option<BTreeSet<(u64, u32)>> {
    let (mut out, mut rest) = (BTreeSet::new(), pages);
    for (r, n) in counts.iter().enumerate() {
        let (own, others) = rest.split_at_checked(*n)?;
        rest = others;
        let (rows, end) = (
            starts.get(r + 1)?.checked_sub(*starts.get(r)?)?,
            *lengths.get(r)?,
        );
        let from = end.checked_sub(rows)?;
        let back = if from >= back { back } else { 0 };
        for row in from - back..end - back {
            out.insert((*own.get(to_usize((row / cells).into()))?, row % cells));
        }
    }
    Some(out)
}

/// Whether some request still has a whole page before its rows in a store: `before` are the rows
/// that each had before the step, and `gone` the pages that each has given back there.
fn a_page_before(before: &[u32], gone: impl Iterator<Item = usize>, cells: u32) -> bool {
    let rows = |pages: usize| u32::try_from(pages).map_or(u32::MAX, |n| n.saturating_mul(cells));
    before
        .iter()
        .zip(gone)
        .any(|(b, g)| b.saturating_sub(rows(g)) >= cells)
}

/// [`by_uploads`] on a made-up request of two pages whose two rows are the first of the second one:
/// that page's first two places. A page earlier it is the first page, and a page further on there
/// is none. So the check is not blind in a program whose requests have no page before the step.
fn planted_uploads(cells: u32) -> Result<(), String> {
    let rows = |page: u64| [(page, 0), (page, 1)].into_iter().collect::<BTreeSet<_>>();
    let of = |end: u32, back: u32| by_uploads([&[0, 2], &[end]], (&[2], &[7, 9]), cells, back);
    // A request with rows in its seventh page: with five pages given back it has one before that
    // one, with six none.
    let has = |gone: usize| a_page_before(&[6 * cells + 8], [gone].into_iter(), cells);
    let told = has(0) && has(5) && !has(6) && !a_page_before(&[cells - 1], [0].into_iter(), cells);
    if told
        && of(cells + 2, 0) == Some(rows(9))
        && of(cells + 2, cells) == Some(rows(7))
        && of(2 * cells + 2, 0).is_none()
    {
        Ok(())
    } else {
        Err("planted: the rows of a made-up request lie elsewhere by its uploads".into())
    }
}

/// The table that says which rows of a record give a word, in the order in which the host gets
/// them.
const PICK_ROWS: &str = "Shared(\"pick_rows\")";

/// The rows of the record that give a word, in order: the last `gives` of each request's, whose
/// first one is `starts` and which has `rows`.
fn rows_with_a_word(starts: &[u32], rows: &[u32], gives: &[u32]) -> Vec<u32> {
    starts
        .iter()
        .zip(rows)
        .zip(gives)
        .flat_map(|((s, n), g)| s + n - g..s + n)
        .collect()
}

/// **Where each word that a client heard stands among those that the step gives the host**: `due`
/// are the rows that give one, `behind` by word its request and which of its rows it stands behind.
/// The other words of a step over draft tokens nobody heard, so nothing is asked of them. Planted:
/// the same words, each behind the row after its own, are told apart.
fn word_places(due: &[u32], starts: &[u32], behind: &[(usize, u32)]) -> Result<Vec<usize>, String> {
    let place = |by: u32| {
        let of = |(r, row): &(usize, u32)| due.iter().position(|d| *d == starts[*r] + row + by);
        behind.iter().map(of).collect::<Option<Vec<usize>>>()
    };
    let places = place(0).ok_or("a client heard the token of a row that gives none")?;
    if !places.is_empty() && place(1).as_ref() == Some(&places) {
        return Err("planted: a token behind the next row is not told from the right one".into());
    }
    Ok(places)
}

/// [`rows_with_a_word`] and [`word_places`] on a made-up record of three requests: one with three
/// draft tokens, of which one was accepted, one with its last token alone, and one in the middle of
/// its prompt. Planted: the second one's word at the place of the first one's second, where a count
/// by requests has it, and a table that says two rows the other way round.
fn planted_word_places() -> Result<(), String> {
    let starts = [0, 4, 5];
    let due = rows_with_a_word(&starts, &[4, 1, 7], &[4, 1, 0]);
    let heard = [(0, 0), (0, 1), (1, 0)];
    let places = word_places(&due, &starts, &heard)?;
    let right = due == [0, 1, 2, 3, 4] && places == [0, 1, 4];
    let by_requests: Vec<usize> = heard.iter().map(|h| h.0).collect();
    let told = places != by_requests
        && due != [1, 0, 2, 3, 4]
        && word_places(&due, &starts, &[(2, 6)]).is_err();
    if right && told {
        Ok(())
    } else {
        Err(format!(
            "planted: the tokens of a made-up record stand at {places:?} of the rows {due:?}"
        ))
    }
}

/// One step by the requests `cs` of set `x`. With none, only the other set goes on, and this one
/// asks for nothing.
pub(crate) fn half(
    s: &mut Running,
    f: &Fixed<'_>,
    (name, x): (&str, usize),
    (plan, ps): (usize, &[Places]),
    cs: &mut [Client],
) -> Result<Half, String> {
    if cs.is_empty() {
        return Ok(Half {
            made: ps.iter().map(|_| Made::nothing()).collect(),
            ..Half::default()
        });
    }
    let before: Vec<u32> = cs.iter().map(|c| c.place).collect();
    let mut done = step(s, f.gpus, plan, cs)?;
    for (g, (gpu, p)) in f.gpus.iter().zip(ps).enumerate() {
        for table in &p.table {
            let bytes = table_bytes(gpu, *table, to_usize(table.1 - table.0))?;
            let made = std::mem::replace(&mut done.made[g], Made::nothing());
            done.made[g] = made.with_table(table.0, bytes);
        }
    }
    let fresh = before.iter().map(|b| *b == 0).collect();
    let rows: Vec<u32> = cs.iter().zip(&before).map(|(c, b)| c.place - b).collect();
    let of_each: Vec<(u32, u32)> = before.iter().copied().zip(rows.iter().copied()).collect();
    let had: Vec<Option<u64>> = cs.iter().map(|c| c.state).collect();
    let units = units_of(f, name, plan, (&done.made, ps), (&of_each, &had))?;
    for (((c, m), stay), all) in cs.iter_mut().zip(&units).zip(&done.stay).zip(&rows) {
        let unit = m.after(to_usize((*stay).into()), to_usize((*all).into()));
        c.state = Some(unit.ok_or(format!(
            "{name}: no state after {stay} of the {all} steps of a request"
        ))?);
    }
    // The pages of each request that hold its rows, in each store: those that it has given back are
    // not among them, and its rows count from the first one there.
    let gone = |store: usize| done.gone.iter().map(move |g| g[store]);
    let counts = |store: usize| {
        cs.iter()
            .zip(gone(store))
            .map(|(c, g)| c.used() - g)
            .collect::<Vec<usize>>()
    };
    let counts: Vec<Vec<usize>> = (0..f.plans.stores.len()).map(counts).collect();
    let rows_gone = |g: usize| u32::try_from(g).map_or(u32::MAX, |g| g * f.cells);
    let starts: Vec<u32> = (0..rows.len()).map(|r| rows[..r].iter().sum()).collect();
    let lengths: Vec<u32> = cs.iter().map(|c| c.place).collect();
    let length_offsets = lengths
        .iter()
        .zip(&starts)
        .zip(&rows)
        .map(|((l, s), n)| i64::from(*l) - i64::from(s + n))
        .collect();
    // What the step's uploads hold of both, on every GPU: that is what the kernels read.
    let mut uploads = vec![];
    for (g, (made, p)) in done.made.iter().zip(ps).enumerate() {
        let listed = |i: usize| {
            lengths
                .iter()
                .zip(gone(i))
                .map(|(n, g)| n - rows_gone(g))
                .collect::<Vec<u32>>()
        };
        let stores = f.plans.stores.iter().enumerate();
        let wants = stores.flat_map(|(i, s)| {
            let of = |t: &str| table_of(f.plans, t, s.store);
            [
                (of("starts"), starts.clone()),
                (of(lengths_of(s)), listed(i)),
            ]
        });
        for (key, want) in wants {
            let at = p
                .tables
                .iter()
                .find(|t| t.0 == key)
                .ok_or(format!("{name}: no table {key}"))?;
            let held = made
                .uploaded(at.1, at.2)
                .ok_or(format!("{name}: {key} is not uploaded"))?;
            let whole: Vec<u32> = held.chunks_exact(4).map(word).collect();
            let held = whole.get(..want.len()).unwrap_or(&whole);
            if held != want.as_slice() {
                return Err(format!(
                    "{name} set {x} GPU {g}: the upload of {key} holds {held:?}, the requests have {want:?}"
                ));
            }
            uploads.push(whole);
        }
    }
    // Which rows give the host's words, in their order: by the table that says it, or every row
    // where the plan has none. A GPU that chooses no word may get no such table, but one of them
    // has it.
    let due = rows_with_a_word(&starts, &rows, &done.gives);
    if f.plans.plans[plan].has_pick_table {
        let table = |p: &Places| p.tables.iter().find(|t| t.0 == PICK_ROWS).cloned();
        if ps.iter().all(|p| table(p).is_none()) {
            return Err(format!("{name}: no GPU has a table {PICK_ROWS}"));
        }
        for (g, (made, p)) in done.made.iter().zip(ps).enumerate() {
            let Some(table) = table(p) else { continue };
            let held = made
                .uploaded(table.1, table.2)
                .ok_or(format!("{name}: {PICK_ROWS} is not uploaded"))?;
            let held: Vec<u32> = held.chunks_exact(4).map(word).take(due.len()).collect();
            if held != due {
                return Err(format!("{name} set {x} GPU {g}: the rows that give a token are uploaded as {held:?}, the requests' are {due:?}"));
            }
        }
    }
    let word_places = word_places(&due, &starts, &done.behind)?;
    if std::env::var_os("UPLOADS").is_some() {
        for (g, (made, p)) in done.made.iter().zip(ps).enumerate() {
            tell_uploads(&format!("{name} set {x} GPU {g}"), made, p);
        }
    }
    // What each GPU replayed is the plan, call by call.
    for (g, (calls, p)) in done.calls.iter().zip(ps).enumerate() {
        let row = fixed().first_gpu + g as u64;
        let told = is_plan(f.plans, plan, row, calls, |b| {
            p.by_number.get(to_usize(b)).copied().flatten()
        })?;
        say(&format!("{name} set {x} GPU {g}: {told}"));
    }
    let firsts = f.firsts();
    let tables = f.gpus.iter().zip(ps).map(|(gpu, p)| {
        let of = p
            .table
            .iter()
            .zip(&firsts)
            .zip(&counts)
            .map(|((table, first), counts)| {
                let own = table_pages(gpu, *table, counts)?;
                Ok(own
                    .into_iter()
                    .map(|page| first + page)
                    .collect::<Vec<u64>>())
            });
        Ok::<_, String>(of.collect::<Result<Vec<_>, String>>()?.concat())
    });
    let mut tables = tables.collect::<Result<Vec<_>, _>>()?;
    let pages = tables.pop().ok_or("no GPU")?;
    if tables.iter().any(|t| *t != pages) {
        return Err(format!(
            "{name}: the GPUs' block tables name other pages: {tables:?} and {pages:?}"
        ));
    }
    say(&format!(
        "  rows of each request {rows:?}, tokens {:?}",
        done.words
    ));
    say(&format!("  pages {pages:?}"));
    if done.gone.iter().flatten().any(|g| *g > 0) {
        say(&format!(
            "  pages that each request had given back, by store {:?}",
            done.gone
        ));
    }
    let (mut places, mut rest) = (vec![], &pages[..]);
    for (i, counts) in counts.iter().enumerate() {
        for (((c, from), n), g) in cs.iter().zip(&before).zip(counts).zip(gone(i)) {
            let (own, others) = rest
                .split_at_checked(*n)
                .ok_or(format!("{name}: fewer pages than the requests have"))?;
            let of = reached(own, from - rows_gone(g), c.place - rows_gone(g), f.cells);
            places.extend(of.ok_or(format!("{name}: a row past its request's pages"))?);
            rest = others;
        }
    }
    // Asked on a fake GPU too, where no kernel writes a page: what the step is held to on a card is
    // right by its uploads. Planted: the rows of each request that has a page before them, a page
    // earlier.
    planted_uploads(f.cells)?;
    let has_before = before.iter().any(|b| *b >= f.cells);
    let mut planted = false;
    // A GPU's tables of each store stand one after the other, as the stores' pages do.
    for (i, tables) in uploads.chunks_exact(2).enumerate() {
        let counts = &counts[i % firsts.len()];
        let (first, n) = (firsts[i % firsts.len()], counts.iter().sum::<usize>());
        let from = pages
            .iter()
            .position(|p| *p >= first && *p - first < f.plans.stores[i % firsts.len()].units);
        let own = from
            .and_then(|from| pages.get(from..from + n))
            .ok_or(format!("{name}: a store without pages"))?;
        let due: BTreeSet<_> = places
            .iter()
            .filter(|h| own.contains(&h.0))
            .copied()
            .collect();
        let again = |back| by_uploads([&tables[0], &tables[1]], (counts, own), f.cells, back);
        if again(0).as_ref() != Some(&due) {
            return Err(format!(
                "{name} set {x}: the rows that the step writes lie elsewhere by its uploads"
            ));
        }
        // Planted in every store: each request's length is uploaded as one more, so its rows lie
        // one place further.
        let more: Vec<u32> = tables[1].iter().map(|n| n.saturating_add(1)).collect();
        if by_uploads([&tables[0], &more], (counts, own), f.cells, 0).as_ref() == Some(&due) {
            return Err(format!(
                "{name} set {x}: planted: a length of one more is not told from the right one"
            ));
        }
        // Not in a store that has given back every page before these rows: there is none a page
        // earlier.
        if a_page_before(&before, gone(i % firsts.len()), f.cells) {
            planted = true;
            if again(f.cells).is_none_or(|other| other == due) {
                return Err(format!(
                    "{name} set {x}: planted: the rows a page earlier are not told from the right ones"
                ));
            }
        }
    }
    if has_before && !planted {
        return Err(format!(
            "{name} set {x}: no store has a page before the step's rows, so the fault could not be planted"
        ));
    }
    let asked = counts.iter().flatten().sum();
    // Each request goes on behind the last of its rows that stays.
    for ((c, all), stay) in cs.iter_mut().zip(&rows).zip(&done.stay) {
        c.place -= all - stay;
    }
    let stay = cs.iter().filter_map(|c| c.state).collect();
    if done.stay != rows {
        say(&format!("  rows of each request that stay {:?}", done.stay));
    }
    Ok(Half {
        made: done.made,
        pages,
        words: done.words,
        word_places,
        givers: done.gives.iter().filter(|g| **g > 0).count(),
        outputs: to_usize(done.gives.iter().map(|g| u64::from(*g)).sum()),
        asked,
        starts,
        lengths,
        rows: places,
        length_offsets,
        units,
        stay,
        fresh,
        ran: Some(done.ran),
        gone: done.gone,
        of_pass: Default::default(),
    })
}

/// Which requests of a step want draft tokens behind it, of those that can have some.
#[derive(Clone, Copy)]
pub(crate) enum Wants {
    All,
    /// All but the first, where that leaves one: the further passes have a request fewer.
    AllButTheFirst,
    /// None: a drafter's first pass goes alone.
    Nobody,
}

/// **The drafter's passes behind the step `done` of set `x`, by plan `plan`**, which has to be the
/// session's last record: the server's own drafter writes the block, and the session takes it. The
/// plan of the passes, its places, and what the record asked for. `None`: no pass stands behind
/// such a step.
pub(crate) fn pass(
    s: &mut Running,
    f: &Fixed<'_>,
    (name, x): (&str, usize),
    (plan, wants): (usize, Wants),
    done: &Half,
) -> Result<Option<(usize, Vec<Places>, Half)>, String> {
    let (Some(drafter), Some((record, requests))) = (s.drafter.clone(), &done.ran) else {
        return Ok(None);
    };
    let mut batch = DraftBatch {
        invocation: *record,
        requests: requests.clone(),
    };
    let mut want = (batch.requests.iter_mut()).filter(|r| r.resume_step.is_some());
    match wants {
        Wants::All => {}
        Wants::AllButTheFirst => {
            if let (Some(first), Some(_)) = (want.next(), want.next()) {
                first.resume_step = None;
            }
        }
        Wants::Nobody => want.for_each(|r| r.resume_step = None),
    }
    let of = u32::try_from(plan).map_err(said("a plan"))?;
    let Some(block) = drafter
        .prepare_draft_pass(of, &batch)
        .map_err(|why| format!("{name}: {why}"))?
    else {
        return Ok(None);
    };
    let q = to_usize(block.plan.into());
    for gpu in f.gpus {
        on(gpu, listen)?;
    }
    let sent =
        s.s.propose(&block)
            .map_err(|e| format!("{name}: the passes by plan {q}: {e:?}"))?;
    let (ints, stages) = (block.params.clone(), block.stages.clone());
    drop(block);
    s.s.wait_for(sent).map_err(said("the end of the passes"))?;
    let (_, ps) = placed_at(f, name, q)?;
    let mut made = vec![];
    for (g, (gpu, p)) in f.gpus.iter().zip(&ps).enumerate() {
        let (m, calls) = on(gpu, |b| {
            let (ops, loose) = heard(b)?;
            let calls = asked(b, &ops, &loose, Goes::Graphs(s.graphs[q][g]))?;
            Ok((Made::keep(b.probe_dev(), ops, loose)?, calls))
        })?;
        let row = fixed().first_gpu + g as u64;
        let told = is_plan(f.plans, q, row, &calls, |b| {
            p.by_number.get(to_usize(b)).copied().flatten()
        })?;
        say(&format!("{name} set {x} GPU {g}: {told}"));
        let tables = p
            .table
            .iter()
            .map(|t| Ok((t.0, table_bytes(gpu, *t, to_usize(t.1 - t.0))?)));
        let tables = tables.collect::<Result<Vec<_>, String>>()?;
        made.push(
            tables
                .into_iter()
                .fold(m, |m, (first, bytes)| m.with_table(first, bytes)),
        );
    }
    // Which rows of each request the passes write, from the first to the one behind the last: as
    // the block says it of each pass that keeps something.
    if !matches!(f.plans.plans[q].role, PlanRole::Proposes { .. }) {
        return Err(format!(
            "{name}: plan {q} behind the step is none of a drafter's passes"
        ));
    }
    let passes = stages.len();
    let of = |r: usize| {
        let adds = stages
            .iter()
            .filter_map(|s| s.requests.get(r))
            .filter(|x| x.count > 0);
        let (from, to): (Vec<u32>, Vec<u32>) = adds.map(|x| (x.old, x.old + x.count)).unzip();
        from.into_iter().min().zip(to.into_iter().max())
    };
    let ends = (0..requests.len())
        .map(of)
        .collect::<Option<Vec<(u32, u32)>>>();
    let ends = ends.ok_or(format!(
        "{name}: a request of the step has no row in the passes behind it"
    ))?;
    let (tables, gpu) = ps
        .first()
        .map(|p| &p.table)
        .zip(f.gpus.first())
        .ok_or("no block table")?;
    let (mut places, mut pages) = (vec![], vec![]);
    // In each store of pages, whose table counts from the first page that a request has not given
    // back.
    for (i, (table, first)) in tables.iter().zip(f.firsts()).enumerate() {
        let gone = |r: usize| {
            done.gone
                .get(r)
                .and_then(|g| g.get(i))
                .copied()
                .unwrap_or(0)
        };
        let counts: Vec<usize> = (0..ends.len())
            .map(|r| to_usize(ends[r].1.div_ceil(f.cells).into()) - gone(r))
            .collect();
        let own = table_pages(gpu, *table, &counts)?;
        let mut rest = &own[..];
        for (r, ((from, to), n)) in ends.iter().zip(&counts).enumerate() {
            let (mine, others) = rest
                .split_at_checked(*n)
                .ok_or(format!("{name}: fewer pages than the passes have rows"))?;
            let less = u32::try_from(gone(r)).map_err(said("pages"))? * f.cells;
            let mine: Vec<u64> = mine.iter().map(|page| first + page).collect();
            let of = reached(&mine, from - less, to - less, f.cells);
            places.extend(of.ok_or(format!("{name}: a row of a pass past its pages"))?);
            rest = others;
        }
        pages.extend(own.iter().map(|page| first + page));
    }
    say(&format!(
        "  passes {passes}, rows of each request {ends:?}, pages {pages:?}"
    ));
    let first = stages.first().map_or(vec![], |s| {
        s.requests
            .iter()
            .take(requests.len())
            .map(|r| i64::from(r.count))
            .collect()
    });
    Ok(Some((
        q,
        ps,
        Half {
            made,
            pages,
            rows: places,
            of_pass: (ints, first),
            ..Half::default()
        },
    )))
}

/// The case of both sets' passes behind the case number `behind`, whose storage has what they read.
fn passes_case(
    name: String,
    (plan, ps): (usize, Vec<Places>),
    [zero, one]: [Half; 2],
    rows: usize,
) -> Case {
    let of = |f: &dyn Fn(&Places) -> BTreeSet<usize>| ps.iter().map(f).collect::<Vec<_>>();
    let passes = of(&|p| p.passes.clone());
    let handed = ps.iter().map(|p| p.handed.clone()).collect();
    let tables = ps.iter().map(|p| p.tables.clone()).collect();
    let taken = ps.iter().map(|p| p.taken.clone()).collect();
    let writes = ps.iter().map(|p| p.writes.clone()).collect();
    let floats = ps.iter().map(|p| p.floats.clone()).collect();
    let (buffers, own) = ps.into_iter().map(|p| (p.buffers, p.own)).unzip();
    Case {
        name,
        rows,
        plan,
        goes_on: false,
        brings: false,
        moves: false,
        sets: [zero.made, one.made],
        pages: [zero.pages, one.pages],
        buffers,
        own,
        taken,
        writes,
        floats,
        tables,
        words: [vec![], vec![]],
        several: false,
        after: vec![],
        head: false,
        written: [zero.rows, one.rows],
        units: [vec![], vec![]],
        handed,
        passes,
    }
}

/// **The control of a request that ends in its step** ([`Running::stand_in`]), which a GPU where no
/// kernel runs can show too: a prompt of one token with one token for an answer takes a step, and
/// the next one who comes gets none of its pages while the step is still looked at. Planted: with
/// nobody in its place that one gets them, which has to be seen.
///
/// # Errors
/// The step's own; and that the next one got a page of it, or in the planted run none.
pub(crate) fn ended_keeps_its_pages(s: &mut Running, f: &Fixed<'_>) -> Result<(), String> {
    let size = |p: &PlanOut| match &p.role {
        PlanRole::Serving(c) if p.takes_prompts => Some((to_usize(c.tokens), to_usize(c.requests))),
        _ => None,
    };
    let (steps, rows) = f
        .plans
        .plans
        .iter()
        .filter_map(size)
        .min()
        .ok_or("no plan takes a prompt")?;
    let (plan, ps) = placed(f, "a request that ends in its step", rows, steps)?;
    let words = prompt(0, 1);
    for stands in [true, false] {
        let mut one = s.admit_for_words((&words, GREEDY, vec![]), 1, f.cells, 1)?;
        let had = s.pages_of(&one);
        s.stands = stands;
        let done = half(
            s,
            f,
            ("a request that ends in its step", 0),
            (plan, &ps),
            std::slice::from_mut(&mut one),
        );
        s.stands = true;
        done?;
        let next = s.admit(&words, 1, f.cells)?;
        let taken = s
            .pages_of(&next)
            .iter()
            .zip(&had)
            .any(|(next, had)| next.iter().any(|p| had.contains(p)));
        say(&format!(
            "ENDED in its step, one in its place {stands}: the next request gets its pages {taken}"
        ));
        // Judged before anybody leaves: where the pages went to the next one the first has no
        // request slot to leave.
        match (stands, taken) {
            (true, true) => {
                return Err(
                    "the next request got the pages of one that ended in the step before".into(),
                )
            }
            (false, false) => {
                return Err(
                    "planted: with nobody in its place the next request got no page of it".into(),
                )
            }
            _ => {}
        }
        leave(s, next)?;
        if stands {
            leave(s, one)?;
        } else {
            let_go(s, one)?;
        }
    }
    Ok(())
}

/// `UPLOADS`: each member of the step's upload blocks as it went up, whole, so that the logs of two
/// programs can be held side by side.
fn tell_uploads(what: &str, made: &Made, p: &Places) {
    for (table, lo, hi) in &p.tables {
        let Some(held) = made.uploaded(*lo, *hi) else {
            say(&format!("UPLOAD {what}: {table} did not go up"));
            continue;
        };
        let words: Vec<String> = held.chunks(4).map(|w| format!("{:x}", word(w))).collect();
        say(&format!(
            "UPLOAD {what}: {table} {} bytes: {}",
            held.len(),
            words.join(" ")
        ));
    }
}

/// The case of both sets' steps. What a replay would keep of the other set's step, if it kept any,
/// has to be other in every live row.
fn joined(
    f: &Fixed<'_>,
    name: &str,
    (rows, steps): (usize, usize),
    (plan, ps): (usize, Vec<Places>),
    [zero, one]: [Half; 2],
) -> Result<(Case, Vec<Kept>), String> {
    let same = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(a, b)| a == b).count();
    let two = !zero.fresh.is_empty() && !one.fresh.is_empty();
    if two {
        say(&format!(
            "ROWS {name}, as uploaded: starts {:?} and {:?}; lengths {:?} and {:?}",
            zero.starts, one.starts, zero.lengths, one.lengths
        ));
        let kept = same(&zero.starts[1..], &one.starts[1..]);
        // Where a plan has one row a request, a request that begins has the length 1 in every set.
        let begin = zero
            .fresh
            .iter()
            .zip(&one.fresh)
            .filter(|(a, b)| steps == rows && **a && **b)
            .count();
        if same(&zero.lengths, &one.lengths) > begin || (steps != rows && kept > 0) {
            return Err(format!(
                "{name}: a request has the length or the start of the other set's in its place"
            ));
        }
    }
    // Both sets sit at once, so no two requests have a state between them, wherever they stand.
    // Those after rejected draft tokens are nobody's once their step is over. A round of either set
    // finds its own states as they were in any case: each has an image of its own (`probe.rs`,
    // `before`).
    let every = [&zero.units[..], &one.units].concat();
    let apart = match f.plans.plans[plan].draft_tokens {
        0 => units::apart(&every),
        _ => units::one_behind_the_other(&zero.units, &zero.stay, &one.units),
    };
    apart.map_err(|why| format!("{name}, the requests of set 0 and then those of set 1: {why}"))?;
    let mut all = [&zero.pages[..], &one.pages].concat();
    all.sort_unstable();
    all.dedup();
    let asked = zero.asked + one.asked;
    if all.len() != asked {
        return Err(format!(
            "{name}: {} pages where the requests of both sets have {asked}",
            all.len()
        ));
    }
    let pools = ps.iter().map(|p| kept_of(p, f)).collect::<Result<_, _>>()?;
    let written = |p: &Places| {
        p.pools
            .iter()
            .map(|x| x.0)
            .filter(|l| !p.idle.contains(l))
            .collect()
    };
    let mut on_each: Vec<Vec<usize>> = ps.iter().map(written).collect();
    // What the drafter keeps is no step's to write: its passes do.
    on_each.extend(ps.iter().map(|p| p.passes.iter().copied().collect()));
    probe::all_written(&on_each, f.regions.len()).map_err(|why| format!("{name}: {why}"))?;
    let tables = ps.iter().map(|p| p.tables.clone()).collect();
    let taken = ps.iter().map(|p| p.taken.clone()).collect();
    let writes = ps.iter().map(|p| p.writes.clone()).collect();
    let floats = ps.iter().map(|p| p.floats.clone()).collect();
    let (buffers, own) = ps.into_iter().map(|p| (p.buffers, p.own)).unzip();
    let case = Case {
        name: name.to_string(),
        rows,
        plan,
        goes_on: two && zero.fresh.contains(&false) && one.fresh.contains(&false),
        brings: matches!(f.plans.plans[plan].role, PlanRole::Using(_)),
        moves: two
            && zero
                .length_offsets
                .iter()
                .zip(&one.length_offsets)
                .any(|(a, b)| a != b),
        sets: [zero.made, one.made],
        pages: [zero.pages, one.pages],
        buffers,
        own,
        taken,
        writes,
        floats,
        tables,
        several: zero.givers > 1,
        words: [
            zero.word_places.into_iter().zip(zero.words).collect(),
            one.word_places.into_iter().zip(one.words).collect(),
        ],
        after: vec![],
        head: false,
        written: [zero.rows, one.rows],
        units: [zero.units, one.units],
        handed: vec![],
        passes: vec![],
    };
    Ok((case, pools))
}

/// One step of `steps` rows in all by the requests of `sets`, for one set and then for the other.
fn case(
    s: &mut Running,
    f: &Fixed<'_>,
    name: &str,
    steps: usize,
    [zero, one]: [&mut [Client]; 2],
) -> Result<(Case, Vec<Kept>), String> {
    let rows = one.len();
    let (plan, ps) = placed(f, name, rows, steps)?;
    let halves = [
        half(s, f, (name, 0), (plan, &ps), zero)?,
        half(s, f, (name, 1), (plan, &ps), one)?,
    ];
    joined(f, name, (rows, steps), (plan, ps), halves)
}

/// The tables by which a step of plan `plan` tells its kernels the units of the store, as they went
/// up to the GPU of `p`, with the places of the plan's class. `None` for a model without states.
pub(crate) fn unit_tables(
    f: &Fixed<'_>,
    plan: usize,
    made: &Made,
    p: &Places,
) -> Result<Option<(Tables, usize)>, String> {
    let Some((_, store)) = f.regions.iter().find(|r| r.0.is_some()) else {
        return Ok(None);
    };
    let of = &f.plans.plans[plan];
    let PlanRole::Serving(class) = &of.role else {
        return Err("no plan of a step".into());
    };
    // A plan over draft tokens keeps a state after each of them. Each request has as many units in
    // the table in every such plan, those of the plan that takes the most, also in one with fewer
    // rows.
    let most = f.plans.plans.iter().map(|p| p.draft_tokens).max();
    let each = match of.draft_tokens {
        0 => 1,
        _ => to_usize(most.unwrap_or(0)) + 1,
    };
    let key = |table: &str| format!("Shared({:?})", format!("{table}.{store}"));
    let has = |table: &str| p.tables.iter().any(|t| t.0 == key(table));
    let read = |table: &str, words: usize| -> Result<Vec<u32>, String> {
        let key = key(table);
        let at = p
            .tables
            .iter()
            .find(|t| t.0 == key)
            .ok_or(format!("no table {key}"))?;
        let held: Vec<u32> = made
            .uploaded(at.1, at.2)
            .ok_or(format!("{key} is not uploaded"))?
            .chunks_exact(4)
            .map(word)
            .collect();
        held.get(..words)
            .map(<[u32]>::to_vec)
            .ok_or(format!("{key} has {} words, not {words}", held.len()))
    };
    let places = to_usize(class.requests);
    // The unit that a request reads and the one that it writes, each in a table of its own, or one
    // table for both.
    let (from, to) = if has("to") {
        ("from", "to")
    } else {
        ("unit", "unit")
    };
    let cut = if has("cut") {
        Some(read("cut", places + 1)?)
    } else {
        None
    };
    let written = if cut.is_some() { 2 * places } else { places } * each;
    Ok(Some((
        Tables {
            from: read(from, places)?,
            to: read(to, written)?,
            has: read("has", places)?,
            cut,
            each,
        },
        places,
    )))
}

/// What each request of a step by plan `plan` does with the store of states, as the step uploads it
/// to every GPU ([`units::of_tables`]): each goes on from what its own last step `left`, and `rows`
/// has the rows of each before the step and in it. The faults that this and the look at what a step
/// changes are for are made in the step's own words, and each has to be refused. Empty for a model
/// without states.
fn units_of(
    f: &Fixed<'_>,
    name: &str,
    plan: usize,
    (made, ps): (&[Made], &[Places]),
    (rows, left): (&[(u32, u32)], &[Option<u64>]),
) -> Result<Vec<Moves>, String> {
    let fail = |why: String| format!("{name}: {why}");
    let mut out: Option<Vec<Moves>> = None;
    let mut faults = 0;
    for (made, p) in made.iter().zip(ps) {
        let Some((tables, places)) = unit_tables(f, plan, made, p).map_err(fail)? else {
            return Ok(vec![]);
        };
        let step = units::Step {
            places,
            rows,
            page: f.cells,
        };
        let all = units::of_tables(&tables, &step).map_err(fail)?;
        units::goes_on(&all, left).map_err(fail)?;
        faults += units::planted(&tables, &step, (&all, left)).map_err(fail)?;
        if out.as_ref().is_some_and(|o| *o != all) {
            return Err(format!(
                "{name}: the GPUs name other units: {out:?} and {all:?}"
            ));
        }
        out = Some(all);
    }
    let out = out.ok_or("no GPU")?;
    let before: Vec<u32> = rows.iter().map(|x| x.0).collect();
    if out.iter().any(|m| !m.tried.is_empty()) {
        let tried: Vec<&[u64]> = out.iter().map(|m| &m.tried[..]).collect();
        say(&format!(
            "{name}: units with the states before the last one, by request: {tried:?}"
        ));
    }
    let of = |f: &dyn Fn(&Moves) -> Option<u64>| {
        out.iter()
            .map(|m| f(m).map_or("-".into(), |u| u.to_string()))
            .collect::<Vec<String>>()
            .join(" ")
    };
    say(&format!(
        "{name}: units of the store of states: read {}; on the way {}; left {}; rows before {before:?}; {} in place, {} into another unit; {faults} of {faults} wrong tokens seen",
        of(&|m| m.reads),
        of(&|m| m.keeps),
        of(&|m| Some(m.leaves)),
        out.iter().filter(|m| m.in_place()).count(),
        out.iter().filter(|m| m.reads.is_some_and(|u| u != m.leaves)).count(),
    ));
    Ok(out)
}

/// What a GPU keeps from step to step: the pool of pages, and the regions of the one store of
/// states.
pub(crate) fn kept_of(p: &Places, f: &Fixed<'_>) -> Result<Kept, String> {
    if p.pools.is_empty() && p.table.is_empty() {
        return Ok(Kept {
            pages: Pools(vec![], f.halves),
            recurrent_states: vec![],
        });
    }
    let of: BTreeSet<u64> = f
        .regions
        .iter()
        .filter(|r| r.0.is_some())
        .map(|r| r.1)
        .collect();
    if of.len() > 1 {
        return Err(format!(
            "{} stores of states: this program is for one",
            of.len()
        ));
    }
    let stores: Vec<(u64, u64, u64)> = f
        .plans
        .stores
        .iter()
        .map(|s| (s.store, s.units, s.unit_bytes))
        .collect();
    let model = probe::Model {
        regions: f.regions,
        blocks: f.blocks,
        stores: &stores,
        cells: f.cells,
        halves: f.halves,
    };
    let (pages, recurrent_states) = probe::held_on((&p.pools, &p.idle), &model)?;
    Ok(Kept {
        pages,
        recurrent_states,
    })
}

/// **The steps of a model whose plans have one row a request**: a prompt goes in token by token,
/// and a step may be the first of one request and a later one of another. Its kinds, each with the
/// requests of a set that take it, `most` at least two: all begin; all go on in their prompts; one
/// request is alone; all are fed the token before; the last `n` are, for each size `n` between one
/// and all that has a plan; and one begins beside one that goes on, in the other order in the other
/// set. A set 1 that is two tokens ahead gives each request that goes on another length than set
/// 0's in its place.
fn by_word(
    s: &mut Running,
    f: &Fixed<'_>,
    (most, between): (usize, &BTreeSet<usize>),
    only: &[&str],
) -> Result<(Vec<Case>, Vec<Kept>), String> {
    if most < 2 {
        return Err("no plan for two requests".into());
    }
    let some: Vec<(String, usize)> = between
        .iter()
        .rev()
        .map(|n| (format!("fed{n}"), *n))
        .collect();
    let mut names = vec!["begin", "word", "alone", "fed", "beside"];
    names.extend(some.iter().map(|x| x.0.as_str()));
    if let Some(other) = only.iter().find(|x| !names.contains(x)) {
        return Err(format!("STEPS: {other} is none of {names:?}"));
    }
    // The prompt of request `r` ends with the last step before `fed` that it is in: two steps of
    // set 0, four of set 1, and one more for the request that is alone.
    let last = most - 1;
    let long = |x: u32, r: usize| 2 + 2 * x + u32::from(r == last);
    let mut seed = 0;
    let mut one = |s: &mut Running, long: u32| {
        seed += 1;
        admit(s, &prompt(seed, long), f.cells)
    };
    let mut set = |s: &mut Running, x: u32| {
        (0..most)
            .map(|r| one(s, long(x, r)))
            .collect::<Result<Vec<_>, _>>()
    };
    let (mut zero, mut two) = (set(s, 0)?, set(s, 1)?);
    let (mut cases, mut pages): (Vec<Case>, Vec<Kept>) = (vec![], vec![]);
    let mut take =
        |s: &mut Running, name: &str, head: bool, sets: [&mut [Client]; 2]| -> Result<(), String> {
            let [a, b] = sets;
            let mut after: Vec<usize> = a
                .iter()
                .chain(b.iter())
                .flat_map(|c| c.wrote.iter().copied())
                .collect();
            after.sort_unstable();
            after.dedup();
            let rows = b.len();
            for x in a.iter_mut().chain(b.iter_mut()).filter(|x| !x.fed) {
                x.part = Some(1);
            }
            let (mut c, p) = case(s, f, name, rows, [&mut *a, &mut *b])?;
            (c.after, c.head) = (after, head || !(only.is_empty() || only.contains(&name)));
            for x in a.iter_mut().chain(b.iter_mut()) {
                x.wrote.push(cases.len());
            }
            cases.push(c);
            pages = p;
            Ok(())
        };
    take(s, "begin", false, [&mut zero, &mut two])?;
    take(s, "ahead1", true, [&mut [], &mut two])?;
    take(s, "ahead2", true, [&mut [], &mut two])?;
    take(s, "word", false, [&mut zero, &mut two])?;
    take(s, "alone", false, [&mut zero[last..], &mut two[last..]])?;
    take(s, "fed", false, [&mut zero, &mut two])?;
    for (name, n) in &some {
        take(
            s,
            name,
            false,
            [&mut zero[most - n..], &mut two[most - n..]],
        )?;
    }
    // The request that begins takes the last place in set 0 and the first in set 1.
    leave(s, zero.pop().ok_or("no request")?)?;
    leave(s, two.remove(0))?;
    zero.push(one(s, 3)?);
    two.insert(0, one(s, 3)?);
    take(s, "beside", false, [&mut zero, &mut two])?;
    leave_all(s, zero.into_iter().chain(two))?;
    Ok((cases, pages))
}

/// A step to take, by each set's requests.
struct Ask {
    name: String,
    /// The requests of each set.
    rows: [usize; 2],
    /// The rows of the step in all: they choose the plan, the first of its size.
    steps: usize,
    /// Else the plan's number: a later one of its size.
    plan: Option<usize>,
    of: StepOwner,
    /// As [`Case::head`].
    head: bool,
    /// Whether some request wants draft tokens behind the step. If none does, a drafter's first
    /// pass goes alone.
    wants: bool,
}

/// The requests that fill a plan for a prompt.
struct Fill {
    name: String,
    rows: usize,
    /// The words of each.
    long: u32,
    /// As [`Ask::plan`].
    plan: Option<usize>,
}

impl Fill {
    /// `rows` requests of `long` words each. The steps by a later plan of a size have that plan's
    /// place among those of the size behind their names.
    fn of(rows: usize, long: u32, plan: Option<usize>, place: usize) -> Self {
        Self {
            name: format!("prompt{}", Self::sized(rows, long, place)),
            rows,
            long,
            plan,
        }
    }

    fn sized(rows: usize, long: u32, place: usize) -> String {
        format!(
            "{rows}x{long}{}",
            if place > 1 {
                format!("-{place}")
            } else {
                String::new()
            }
        )
    }
}

/// A step over draft tokens.
struct Try {
    name: String,
    plan: Numbered,
    /// The first of the requests that go on from step to step, how many of them try draft tokens,
    /// and how many each at the most.
    from: usize,
    trying: usize,
    most: u32,
    /// The tokens of the prompt behind them in each set, for a plan that takes one.
    beside: Option<[u32; 2]>,
    /// As [`Ask::wants`].
    wants: bool,
}

impl Try {
    /// Those of the `i`-th plan `p` that takes draft tokens, for a set in which `all` requests go
    /// on: one of these requests alone, and where the plan takes a prompt too and has the rows for
    /// both, one with a prompt over half of its rows and more, but no longer than `texts`. Set 0
    /// fills the plan's rows as far as whole requests go and that prompt may. Where a `drafter`
    /// goes behind the steps, one step of each plan is followed by its first pass alone. `states`:
    /// the units that are free for a step in the store of states, for a model that has one.
    fn of(
        p: &PlanOut,
        plan: Numbered,
        (i, all): (usize, usize),
        (drafter, states): (bool, Option<usize>),
        (texts, cells): (Option<u32>, u32),
    ) -> Result<Vec<Self>, String> {
        let (rows, steps) = (to_usize(plan.1 .0), to_usize(plan.1 .1));
        let most = u32::try_from(p.draft_tokens).map_err(said("draft tokens"))?;
        let each = to_usize(most.into()) + 1;
        if drafts_alone(p) {
            // The last requests that go on, and all where there are many: so none has a turn in
            // every step.
            let from = all.saturating_sub(rows * 2);
            let of = |name: &str, wants| Self {
                name: format!("{name}{rows}x{steps}"),
                plan,
                from,
                trying: rows,
                most,
                beside: None,
                wants,
            };
            let last = drafter.then(|| of("last", false));
            return Ok([of("drafts", true)].into_iter().chain(last).collect());
        }
        // A step keeps a state behind each row of a request with draft tokens: no more of them than
        // have units for theirs, or the session refuses the step.
        let kept = |n: usize| states.map_or(n, |free| n.min(free / each));
        // Each plan by other requests, so that none has a turn in most of the steps.
        let own = kept((steps / each).min(rows.min(all))).max(1);
        let from = i * 7 % (all - own + 1);
        let trying = kept((steps / (2 * each)).min(rows - 1).min(all - 1));
        // The passes behind a step with a prompt beside are all there are, so behind this one the
        // first goes alone.
        let wants = !drafter || trying == 0;
        let name = format!("drafts{rows}x{steps}");
        let alone = Self {
            name,
            plan,
            from,
            trying: own,
            most,
            beside: None,
            wants,
        };
        let long = u32::try_from(steps - trying * each)
            .map_err(said("a prompt"))?
            .min(texts.unwrap_or(u32::MAX));
        // Shorter in set 1 by three: it begins at another row and has another length. Of a long one
        // by a page more, so that a pass that looks back so far begins at another page, too.
        let fewer = if long > 4 * cells { cells + 3 } else { 3 };
        let beside = Some([long, long.saturating_sub(fewer).max(1)]);
        if trying == 0 {
            return Ok(vec![alone]);
        }
        let from = if i % 2 == 0 { 0 } else { all - trying };
        Ok(vec![
            alone,
            Self {
                name: format!("beside{rows}x{steps}"),
                plan,
                from,
                trying,
                most,
                beside,
                wants: true,
            },
        ])
    }

    fn ask(&self) -> Ask {
        let Self {
            from, trying, most, ..
        } = *self;
        let (rows, of) = match self.beside {
            None => (trying, StepOwner::Tries(from, most)),
            Some(long) => (
                trying + 1,
                StepOwner::Beside {
                    from,
                    trying,
                    most,
                    long,
                },
            ),
        };
        let (q, (_, steps)) = self.plan;
        Ask {
            name: self.name.clone(),
            rows: [rows; 2],
            steps: to_usize(steps),
            plan: Some(q),
            of,
            head: false,
            wants: self.wants,
        }
    }
}

/// Whether the kernels of plan `p` can leave a state on a prompt's way: its step has the table that
/// says where.
fn leaves_mid_prompt_state(p: &PlanOut) -> bool {
    p.staged
        .iter()
        .any(|x| matches!(&x.1, Home::Shared(name) if name.starts_with("cut.")))
}

/// Whose step it is.
enum StepOwner {
    /// The requests that go on from step to step, from this one on.
    On(usize),
    /// Those too, each with draft tokens behind its last token, so many at the most.
    Tries(usize, u32),
    /// So many of those, from this one on and each with that many draft tokens at the most, and
    /// behind them in the record a new one, whose prompt has so many tokens in set 0 and so many in
    /// set 1.
    Beside {
        from: usize,
        trying: usize,
        most: u32,
        long: [u32; 2],
    },
    /// New ones, each with a prompt of so many tokens in set 0 and of a few less in set 1.
    New(u32),
    /// New ones, the last with so many values of this kind among its rows, as [`with_a_value`] has
    /// them.
    Brings(Kind, usize),
    /// A new one, for each set the rows that this step takes of its prompt and those that it
    /// leaves.
    Head([(u32, u32); 2]),
    /// The same, and its state after them stays for others.
    Aside([(u32, u32); 2]),
    /// That one, with what is left.
    Rest,
    /// New ones with short prompts, and a last one that takes in the rows before its value alone,
    /// as [`Parted`] has them for each set.
    Front(Kind, [Parted; 2]),
    /// All of those: each of the others with its next token, in set 1 the first with two words of
    /// its prompt, and the last one with what is left, the rows of its value among them.
    Behind(Kind),
}

/// The words of a short prompt beside a [`Parted`] one.
const SHORT: u32 = 9;

/// A prompt with a value that goes in by two steps.
#[derive(Clone, Copy)]
struct Parted {
    /// The rows of the first step, all before the value.
    kept: u32,
    /// The rows of the second step before the word that is before the value.
    before: u32,
    /// All rows of the second step.
    rest: u32,
}

/// The rows of each request of a step but the last and those of the last, and how many of its rows
/// stand before the word that is before its value.
type Bringers = ((u32, u32), usize);

/// **The requests of both sets for a plan of `size` whose rows read an auxiliary input of a
/// request**, which takes `room` rows with the word before it and the one behind it: how many rows
/// each of them has and how many the last one, and how many of its rows stand before the word that
/// is before the value. Set 0 fills the plan. Every request of set 1 has another length, all but
/// the first start at another row, and its value stands a place later in its request: so each table
/// that says where a row reads is another one in the two sets.
fn with_a_value((n, steps): (usize, usize), room: usize) -> Result<[Bringers; 2], String> {
    let each = steps
        .checked_sub(room)
        .zip(n.checked_sub(1).filter(|o| *o > 0))
        .map(|(left, others)| left / others);
    let each = each.filter(|e| *e > 1).ok_or(format!(
        "{steps} rows are too few for a value and {n} requests"
    ))?;
    let own = steps - each * (n - 1);
    let other = if own == room + 1 { room + 2 } else { room + 1 };
    let number = |n: usize| u32::try_from(n).map_err(said("a prompt"));
    Ok([
        ((number(each)?, number(own)?), 0),
        ((number(each - 1)?, number(other)?), 1),
    ])
}

/// One set on its way through the steps.
struct Walk {
    x: usize,
    /// The requests that go on from step to step.
    on: Vec<Client>,
    /// Those of the step before, which take the next one too.
    now: Vec<Client>,
}

impl Walk {
    /// `n` new requests. Set 0's prompts have `long` tokens each. Set 1's are all shorter, each by
    /// another number than its neighbours: so in every step each of its requests has another length
    /// than set 0's in the same place, and in a prompt step each but the first starts at another
    /// row. The prompts that are decoded on are shorter by two or more, as set 0's may be a decode
    /// step behind. Beside a drafter the last one of set 0 is shorter too, by more than any of set
    /// 1's, where `long` tokens end at a page's end: a request whose last token stands there
    /// proposes nothing in that step, and if none did, set 0's first pass would go alone and set
    /// 1's passes all.
    fn new_ones(
        &mut self,
        s: &mut Running,
        cells: u32,
        i: usize,
        n: usize,
        long: u32,
    ) -> Result<Vec<Client>, String> {
        let fewer = |r: usize| match u32::try_from(r).unwrap_or(0) {
            r if long == PROMPT => fewer_than_set_0(r),
            r => 1 + r % 5 % long.saturating_sub(1).max(1),
        };
        let edge = s.drafter.is_some() && long > 6 && long.is_multiple_of(cells);
        let mine = |r: usize| match self.x {
            1 if long > 1 => long - fewer(r),
            0 if edge && r + 1 == n => long - 6,
            _ => long,
        };
        let long: Vec<u32> = (0..n).map(mine).collect();
        self.let_in(s, cells, i, &long)
    }

    /// New requests with prompts of `long` tokens. Every prompt is another one.
    fn let_in(
        &self,
        s: &mut Running,
        cells: u32,
        i: usize,
        long: &[u32],
    ) -> Result<Vec<Client>, String> {
        let seed = |r: usize| 2 + 1000 * (2 * i + self.x) + r;
        long.iter()
            .enumerate()
            .map(|(r, n)| admit(s, &prompt(seed(r), *n), cells))
            .collect()
    }

    /// `n` new requests for a step of `steps` rows, the last with `values` values of `kind`. No two
    /// values of a run are the same.
    fn bringing(
        &self,
        s: &mut Running,
        cells: u32,
        i: usize,
        (kind, values): (&Kind, usize),
        (n, steps): (usize, usize),
    ) -> Result<Vec<Client>, String> {
        let (long, before) = with_a_value((n, steps), kind.room(values))?[self.x];
        let (each, own) = long;
        let mut out = self.let_in(s, cells, i, &vec![each; n - 1])?;
        let tokens = prompt(2 + 1000 * (2 * i + self.x) + n - 1, own);
        let (tokens, beside) = kind.laid(tokens, before)?;
        if beside.len() != values || tokens.len() != to_usize(own.into()) {
            return Err(format!(
                "{} values in a prompt of {} rows",
                beside.len(),
                tokens.len()
            ));
        }
        out.push(admit_with(s, (&tokens, GREEDY, beside), cells, true)?);
        Ok(out)
    }

    /// `n` new requests, the last with a value of `kind` whose rows its first step leaves out. The
    /// others' prompts are short.
    fn parted(
        &mut self,
        s: &mut Running,
        cells: u32,
        i: usize,
        (kind, of, n): (&Kind, Parted, usize),
    ) -> Result<Vec<Client>, String> {
        let mut out = self.new_ones(s, cells, i, n - 1, SHORT)?;
        // In set 1 the first one's last two words wait too, so that no request's rows start where
        // the other set's do.
        if let (1, Some(first)) = (self.x, out.first_mut()) {
            first.part = Some(SHORT - 3);
        }
        let seed = 2 + 1000 * (2 * i + self.x) + n - 1;
        let before = to_usize((of.kept + of.before).into());
        let mut tokens = prompt(seed, of.kept + of.rest);
        let behind = tokens
            .split_at_checked(before + kind.room(1))
            .map(|(_, behind)| behind.to_vec())
            .ok_or("a second step too short for a value")?;
        tokens.truncate(before + kind.room(1));
        let (mut tokens, beside) = kind.laid(tokens, before)?;
        if beside.len() != 1 {
            return Err(format!("{} values in a prompt in two pieces", beside.len()));
        }
        tokens.extend(behind);
        let mut last = admit_with(s, (&tokens, GREEDY, beside), cells, true)?;
        last.part = Some(of.kept);
        out.push(last);
        Ok(out)
    }

    /// Lets the requests in that are new for the step `ask`, the `i`-th of all.
    fn comes(
        &mut self,
        s: &mut Running,
        f: &Fixed<'_>,
        (i, ask, most): (usize, &Ask, usize),
    ) -> Result<(), String> {
        let (x, n) = (self.x, ask.rows[self.x]);
        match &ask.of {
            StepOwner::On(_) | StepOwner::Tries(..) if self.on.is_empty() => {
                self.on = self.new_ones(s, f.cells, i, most, PROMPT)?
            }
            StepOwner::New(long) => self.now = self.new_ones(s, f.cells, i, n, *long)?,
            StepOwner::Beside { long, .. } => {
                if self.on.is_empty() {
                    self.on = self.new_ones(s, f.cells, i, most, PROMPT)?;
                }
                self.now = self.let_in(s, f.cells, i, &[long[x]])?;
            }
            StepOwner::Brings(kind, values) => {
                self.now = self.bringing(s, f.cells, i, (kind, *values), (n, ask.steps))?
            }
            StepOwner::Front(kind, of) => {
                self.now = self.parted(s, f.cells, i, (kind, of[x], n))?;
            }
            StepOwner::Head(of) | StepOwner::Aside(of) => {
                let (head, rest) = of[x];
                self.now = self.let_in(s, f.cells, i, &[head + rest])?;
                self.now.iter_mut().for_each(|c| c.part = Some(head));
            }
            _ => {}
        }
        Ok(())
    }

    /// Takes the step `ask`, the `i`-th of all: what it was, and the earlier ones that wrote into
    /// its requests' pages.
    fn take(
        &mut self,
        s: &mut Running,
        f: &Fixed<'_>,
        (i, ask): (usize, &Ask),
        placed: (usize, &[Places]),
    ) -> Result<(Half, Vec<usize>), String> {
        let (x, n) = (self.x, ask.rows[self.x]);
        // Those that go on stand first in the record, and a new one behind them: they are one list
        // for the step.
        let mut all: Vec<Client> = match ask.of {
            StepOwner::On(from) | StepOwner::Tries(from, _) => {
                self.on.drain(from..from + n).collect()
            }
            StepOwner::Beside { from, trying, .. } => self
                .on
                .drain(from..from + trying)
                .chain(self.now.drain(..))
                .collect(),
            _ => std::mem::take(&mut self.now),
        };
        let cs = &mut all[..];
        if let StepOwner::Tries(_, most) | StepOwner::Beside { most, .. } = ask.of {
            // The rows that the plan has for them: beside a prompt so many that each of them may
            // try the most.
            let going_on = cs.iter().filter(|c| c.fed).count();
            let most = to_usize(most.into());
            let rows = match ask.of {
                StepOwner::Tries(..) => ask.steps,
                _ => going_on * (most + 1),
            };
            let dealt = dealt::tries(x, going_on, rows, most);
            for ((r, c), tries) in cs.iter_mut().filter(|c| c.fed).enumerate().zip(dealt) {
                let tries = u32::try_from(tries).map_err(said("draft tokens"))?;
                c.drafts = prompt(3 + 1000 * (2 * i + x) + r, tries + 1).split_off(1);
            }
        }
        let after = cs.iter().flat_map(|c| c.wrote.iter().copied()).collect();
        let values = match &ask.of {
            StepOwner::Brings(kind, values) => Some((kind, *values)),
            StepOwner::Behind(kind) => Some((kind, 1)),
            _ => None,
        };
        if let Some((kind, values)) = values {
            // The record that makes the value goes before the step and is none of it: what is
            // compared finds the value in its store.
            let made = values_made(s, f.gpus, kind, cs)?;
            say(&format!(
                "BROUGHT {} set {x}: {made} values were made before the step",
                ask.name
            ));
            if to_usize(made.into()) != values {
                return Err(format!(
                    "{}: {made} records for the {values} values of set {x}",
                    ask.name
                ));
            }
        }
        let done = half(s, f, (&ask.name, x), placed, cs)?;
        if matches!(ask.of, StepOwner::Aside(_)) {
            cs.iter().try_for_each(|c| s.stays(c))?;
        }
        match ask.of {
            StepOwner::On(from) | StepOwner::Tries(from, _) => {
                drop(self.on.splice(from..from, all))
            }
            StepOwner::Beside { from, trying, .. } => {
                self.now = all.split_off(trying);
                drop(self.on.splice(from..from, all));
            }
            _ => self.now = all,
        }
        Ok((done, after))
    }

    /// The requests of the step `ask` have rows that the case number `case` wrote.
    fn wrote(&mut self, ask: &Ask, case: usize) {
        let n = ask.rows[self.x];
        let on = match ask.of {
            StepOwner::On(from) | StepOwner::Tries(from, _) => from..from + n,
            StepOwner::Beside { from, trying, .. } => from..from + trying,
            _ => 0..0,
        };
        let new = !matches!(ask.of, StepOwner::On(_) | StepOwner::Tries(..));
        let now = self.now.iter_mut().filter(|_| new);
        self.on[on]
            .iter_mut()
            .chain(now)
            .for_each(|c| c.wrote.push(case));
    }

    /// Ends the requests that take no step any more: those of `ask`, and with `last` those that
    /// went on.
    fn end(&mut self, s: &mut Running, ask: &Ask, last: bool) -> Result<(), String> {
        if matches!(
            ask.of,
            StepOwner::New(_)
                | StepOwner::Brings(..)
                | StepOwner::Beside { .. }
                | StepOwner::Rest
                | StepOwner::Behind(_)
        ) {
            leave_all(s, self.now.drain(..))?;
        }
        if last {
            leave_all(s, self.on.drain(..))?;
        }
        Ok(())
    }
}

/// **`ask` by other requests of those that go on, where its own may all end the step at a page's
/// end in one of the sets.** Behind such a place a drafter that needs the next token proposes
/// nothing, and with nobody who wants a draft token its first pass goes alone: behind the one set's
/// step then, and all passes behind the other's. So the step starts from the next request on with
/// which each set has one that stays off the ends, however many of its draft tokens hold, or else
/// if none of them does: made up, they hardly ever do. Where there is none it stays as it is, and
/// [`taken_by`] refuses the two sets.
fn off_the_page_ends(ask: &mut Ask, walks: &[Walk; 2]) {
    let (StepOwner::On(from) | StepOwner::Tries(from, _)) = ask.of else {
        return;
    };
    let tries = match ask.of {
        StepOwner::Tries(_, most) => most,
        _ => 0,
    };
    let stays_off = |from: usize, tries: u32| {
        walks.iter().zip(ask.rows).all(|(w, n)| {
            let mut own = w.on.iter().skip(from).take(n);
            own.any(|c| c.place % c.cells + 1 + tries < c.cells)
        })
    };
    let all = walks[0].on.len().min(walks[1].on.len());
    let Some(starts) = all.checked_sub(ask.rows[0].max(ask.rows[1])) else {
        return;
    };
    let first = |tries: u32| {
        (0..=starts)
            .map(|k| (from + k) % (starts + 1))
            .find(|x| stays_off(*x, tries))
    };
    let other = first(tries).or_else(|| first(0));
    if let (Some(x), StepOwner::On(from) | StepOwner::Tries(from, _)) = (other, &mut ask.of) {
        *from = x;
    }
}

/// The steps `asks`, of both sets, which take each step by turns. Set 0's requests of a step stay
/// until set 1 has taken it, so no two of the requests have a page or a state between them.
fn taken_by(
    s: &mut Running,
    f: &Fixed<'_>,
    asks: &mut [Ask],
    most: usize,
) -> Result<(Vec<Case>, Vec<Kept>), String> {
    let mut walks = [0, 1].map(|x| Walk {
        x,
        on: vec![],
        now: vec![],
    });
    let of = |a: &Ask| match a.plan {
        Some(q) => placed_at(f, &a.name, q),
        None => placed(f, &a.name, a.rows[1], a.steps),
    };
    let all = asks.iter().map(of).collect::<Result<Vec<_>, _>>()?;
    let last = asks.iter().rposition(|a| {
        matches!(
            a.of,
            StepOwner::On(_) | StepOwner::Tries(..) | StepOwner::Beside { .. }
        )
    });
    let (mut cases, mut pages) = (vec![], vec![]);
    let told_the_next = s.drafter.as_ref().is_some_and(|d| d.needs_next_token());
    for ((i, ask), (plan, ps)) in asks.iter_mut().enumerate().zip(all) {
        if told_the_next && ask.wants {
            off_the_page_ends(ask, &walks);
        }
        let ask = &*ask;
        let [zero, one] = &mut walks;
        // Of a store that keeps only the last rows of a request pages come back after set 0's step,
        // and a request that came then would get them: so set 1's come before it.
        let gives = f.plans.stores.iter().any(|s| s.back.is_some());
        zero.comes(s, f, (i, ask, most))?;
        if gives {
            one.comes(s, f, (i, ask, most))?;
        }
        // A step's passes go right behind it, before the other set's step: they read what it left.
        let case = cases.len();
        let behind = format!(
            "{}-{}",
            ask.name,
            if ask.wants { "passes" } else { "first-pass" }
        );
        // A request fewer in set 0's further passes: their tables go by the number of requests, so
        // a graph that kept set 1's is seen.
        let (of_set_0, of_set_1) = if ask.wants {
            (Wants::AllButTheFirst, Wants::All)
        } else {
            (Wants::Nobody, Wants::Nobody)
        };
        let (first, a) = zero.take(s, f, (i, ask), (plan, &ps))?;
        zero.wrote(ask, case);
        let first_passes = pass(s, f, (&behind, 0), (plan, of_set_0), &first)?;
        if first_passes.is_some() {
            zero.wrote(ask, case + 1);
        }
        if !gives {
            one.comes(s, f, (i, ask, most))?;
        }
        let (second, b) = one.take(s, f, (i, ask), (plan, &ps))?;
        one.wrote(ask, case);
        let second_passes = pass(s, f, (&behind, 1), (plan, of_set_1), &second)?;
        if second_passes.is_some() {
            one.wrote(ask, case + 1);
        }
        one.end(s, ask, last == Some(i))?;
        zero.end(s, ask, last == Some(i))?;
        let (mut c, p) = joined(
            f,
            &ask.name,
            (ask.rows[1], ask.steps),
            (plan, ps),
            [first, second],
        )?;
        c.after = [a, b].concat();
        c.after.sort_unstable();
        c.after.dedup();
        c.head = ask.head;
        let after = [&c.after[..], &[case]].concat();
        cases.push(c);
        pages = p;
        match (first_passes, second_passes) {
            (Some((q, ps, zero)), Some((other, _, one))) if q == other => {
                let mut c = passes_case(behind, (q, ps), [zero, one], ask.rows[1]);
                (c.after, c.head) = (after, ask.head);
                cases.push(c);
            }
            (None, None) => {}
            (a, b) => {
                let of = [a, b].map(|p| p.map(|p| p.0));
                return Err(format!(
                    "{}: the passes behind the two sets' steps are by the plans {of:?}",
                    ask.name
                ));
            }
        }
    }
    Ok((cases, pages))
}

/// How many tokens fewer the decoded prompt of set 1's request `r` has than set 0's.
fn fewer_than_set_0(r: u32) -> u32 {
    2 + r % 4
}

/// **In both sets some request of a step over draft tokens goes on from a place that is not the
/// last of its page**: from there a drafter that reads the next token proposes nothing, so if all
/// requests of one set stood there, its first pass would go alone and the other set's passes all.
/// Such a step takes the next requests in line. `all` requests go on; before these steps request
/// `r` took `taken(r)`, and each step brings it one token, for a draft token of no text is not the
/// model's.
fn away_from_page_ends(
    tries: &mut [Try],
    (all, cells): (usize, u32),
    taken: impl Fn(usize) -> usize,
) {
    for i in 0..tries.len() {
        let (before, rest) = tries.split_at_mut(i);
        let Some(t) = rest.first_mut().filter(|t| t.wants && t.trying <= all) else {
            continue;
        };
        let goes_on = |x: usize, r: usize| {
            let steps = taken(r)
                + before
                    .iter()
                    .filter(|b| (b.from..b.from + b.trying).contains(&r))
                    .count();
            let less = if x == 1 {
                fewer_than_set_0(u32::try_from(r).unwrap_or(0))
            } else {
                0
            };
            let place = PROMPT - less + u32::try_from(steps).unwrap_or(0);
            !(place + 1).is_multiple_of(cells)
        };
        let places = all - t.trying + 1;
        let right = |from: &usize| (0..2).all(|x| (*from..from + t.trying).any(|r| goes_on(x, r)));
        let from = (0..places).map(|k| (t.from + k) % places).find(right);
        t.from = from.unwrap_or(t.from);
    }
}

/// A step of every size of the plans for both sets, or of those that `STEPS` names, with commas
/// between.
fn steps(
    s: &mut Running,
    plans: &Plans,
    gpus: &[Handle],
    cells: u32,
    (regions, (blocks, halves)): (&[Region], &(Vec<u64>, bool)),
) -> Result<Taken, String> {
    let only = std::env::var("STEPS").unwrap_or_default();
    let only: Vec<&str> = only.split(',').filter(|x| !x.is_empty()).collect();
    let asked = |name: &str| only.is_empty() || only.contains(&name);
    let size = |p: &PlanRole| {
        if let PlanRole::Serving(c) = p {
            Some((c.requests, c.tokens))
        } else {
            None
        }
    };
    let serving: Vec<Numbered> = plans
        .plans
        .iter()
        .enumerate()
        .filter_map(|(q, p)| Some((q, size(&p.role)?)))
        .collect();
    let sizes: Vec<(u64, u64)> = serving.iter().map(|x| x.1).collect();
    planted_left_out()?;
    planted_word_places()?;
    // The requests of a set: the most that any plan takes.
    let most = sizes
        .iter()
        .map(|x| to_usize(x.0))
        .max()
        .ok_or("no plan for a step")?;
    let allocs = gpus
        .iter()
        .map(|g| on(g, |b| Ok(b.probe_dev().probe().allocs.clone())))
        .collect::<Result<_, _>>()?;
    let d = deployment_of(plans.deployment.clone());
    let whole = plans
        .stores
        .iter()
        .find(|s| s.back.is_none())
        .or(plans.stores.first());
    let count = whole.ok_or("the plans have no store of pages")?.units;
    let f = Fixed {
        plans,
        names: names_of(&d)?,
        d,
        gpus,
        allocs,
        count,
        cells,
        regions,
        blocks,
        halves: *halves,
    };
    if plans.stores.len() > 1 && engine_alone() {
        return Err("several stores of pages: ENGINE is for one alone".into());
    }
    if let Some(to) = crate::engine::loaded_on::asked() {
        let d = deployment_of(plans.deployment.clone());
        let mut e = crate::engine::Engine::new(s, &f, d, fixed().first_gpu)?;
        crate::engine::loaded_on::ask(&mut e, &to)?;
        return Ok(Taken {
            cases: vec![],
            pages: vec![],
            missing: vec![],
            fewer: vec![],
        });
    }
    if crate::qualify::asked() {
        crate::qualify::run(
            s,
            &f,
            &deployment_of(plans.deployment.clone()),
            fixed().first_gpu,
        )?;
        return Ok(Taken {
            cases: vec![],
            pages: vec![],
            missing: vec![],
            fewer: vec![],
        });
    }
    if crate::engine::first_wrong::asked() {
        let d = deployment_of(plans.deployment.clone());
        crate::engine::first_wrong::look(&mut crate::engine::Engine::new(
            s,
            &f,
            d,
            fixed().first_gpu,
        )?)?;
        return Ok(Taken {
            cases: vec![],
            pages: vec![],
            missing: vec![],
            fewer: vec![],
        });
    }
    if engine_alone() {
        let d = deployment_of(plans.deployment.clone());
        let mut e = crate::engine::Engine::new(s, &f, d, fixed().first_gpu)?;
        let prompts = [prompt(1, 33), prompt(2, 20)];
        if std::env::var("ENGINE").is_ok_and(|x| x == "memory") {
            crate::engine::memory_on::look(&mut e, prompts)?;
        } else {
            crate::engine::look(&mut e, prompts)?;
        }
        return Ok(Taken {
            cases: vec![],
            pages: vec![],
            missing: vec![],
            fewer: vec![],
        });
    }
    if sizes.iter().all(|x| x.0 == x.1) {
        let between = sizes
            .iter()
            .map(|x| to_usize(x.0))
            .filter(|n| (2..most).contains(n))
            .collect();
        let (cases, pages) = by_word(s, &f, (most, &between), &only)?;
        let taken: Vec<_> = cases.iter().filter(|c| !c.head).map(|c| c.plan).collect();
        let missing = left_out(&serving, &taken);
        return Ok(Taken {
            cases,
            pages,
            missing,
            fewer: vec![],
        });
    }
    // A decode step of each size that has a plan of its own: a target may have few. In a smaller
    // set the first request comes round to its start.
    let decodes: Vec<_> = DECODES
        .into_iter()
        .filter(|(_, n)| sizes.contains(&(*n as u64, *n as u64)))
        .map(|(from, n)| (format!("decode{n}"), (from % most).min(most - n), n))
        .collect();
    // `TEXTS`: no request of the run has more rows, as where a kernel's order is free behind so
    // many. Then a wide plan has few rows before its step, and pages that left are asked of the
    // others.
    let texts: Option<u32> = std::env::var("TEXTS").ok().and_then(|x| x.parse().ok());
    // The units of the store of states that are free for a step: all but unit 0, which is nobody's,
    // and one for the last state of each request that sits.
    let states = regions.iter().filter_map(|r| r.0).min().map(|n| {
        let sit = 2 * most + ASIDE;
        to_usize(n).saturating_sub(1 + sit)
    });
    // A step over draft tokens for each plan that takes some: of the requests that go on alone, or
    // beside a new prompt where the plan takes one too.
    let drafting = serving
        .iter()
        .copied()
        .filter(|x| plans.plans[x.0].draft_tokens > 0)
        .enumerate();
    let tries = drafting
        .map(|(i, x)| {
            let behind = (s.drafter.is_some(), states);
            Try::of(&plans.plans[x.0], x, (i, most), behind, (texts, cells))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut tries: Vec<Try> = tries.into_iter().flatten().collect();
    // How many steps a request takes, one token each. Those over draft tokens may bring more, and
    // go over a page's end: there each step gives it the pages that it needs.
    let taken = |r: usize| {
        decodes
            .iter()
            .filter(|(_, from, n)| (*from..from + n).contains(&r))
            .count()
    };
    if let Some(r) = (0..most).find(|r| taken(*r) > to_usize(cells.saturating_sub(PROMPT).into())) {
        return Err(format!(
            "request {r} takes {} decode steps, more than its page holds",
            taken(r)
        ));
    }
    if s.drafter.as_ref().is_some_and(|d| d.needs_next_token()) {
        away_from_page_ends(&mut tries, (most, cells), taken);
    }
    let tried = |r: usize| {
        tries
            .iter()
            .filter(|t| (t.from..t.from + t.trying).contains(&r))
            .count()
    };
    let words = to_usize(s.words.into());
    if let Some((r, n)) = (0..most)
        .map(|r| (r, 1 + taken(r) + tried(r)))
        .find(|x| x.1 + to_usize(TOKENS.into()) > words && tried(x.0) > 0)
    {
        return Err(format!(
            "request {r} takes {n} steps, and it may get {words} tokens"
        ));
    }
    // The place of a plan among those of its size, from 1 on. A decode step is taken by the first
    // one alone, and a later one is told as left out.
    let place = |q: usize, x: (u64, u64)| serving.iter().filter(|s| s.1 == x && s.0 <= q).count();
    // A prompt that fills each plan of more steps than requests, but for the one that the decoded
    // prompts run.
    let mut prompts = vec![];
    for (q, (rows, steps)) in serving.iter().copied() {
        let nth = place(q, (rows, steps));
        // A plan with less than three rows for each request is for draft tokens, and its steps are
        // above: as a plan for a prompt of one request it would keep the larger ones from being
        // asked with a request alone.
        let small = plans.plans[q].draft_tokens > 0 && steps <= 2 * rows;
        if rows == steps
            || small
            || drafts_alone(&plans.plans[q])
            || (nth == 1 && (rows, steps) == (most as u64, most as u64 * u64::from(PROMPT)))
        {
            continue;
        }
        let long = u32::try_from(steps / rows).map_err(said("a prompt"))?;
        prompts.push((
            nth,
            Fill::of(to_usize(rows), long, (nth > 1).then_some(q), nth),
        ));
    }
    // Where every plan for a prompt takes several requests, one request fills it alone, too.
    if prompts.iter().all(|x| x.1.rows > 1) {
        let alone = |(nth, x): &(usize, Fill)| -> Result<(usize, Fill), String> {
            let all = u32::try_from(x.rows)
                .ok()
                .and_then(|n| n.checked_mul(x.long))
                .ok_or("a prompt")?;
            Ok((*nth, Fill::of(1, all, x.plan, *nth)))
        };
        let alone = prompts.iter().map(alone).collect::<Result<Vec<_>, _>>()?;
        prompts.extend(alone);
    }
    // A plan that such a request alone would fill is taken by several, or the run ends with its
    // number (`missing`).
    prompts.retain(|(_, x)| {
        let fits = texts.is_none_or(|n| x.long + 2 <= n);
        if !fits {
            say(&format!(
                "NOT MADE {}: `TEXTS` leaves no room for so many rows with two before them",
                x.name
            ));
        }
        fits
    });
    // Those of the most requests first.
    prompts.sort_by_key(|x| std::cmp::Reverse(x.1.rows));
    let begin = format!("prompt{most}");
    let mut names = vec![begin.as_str()];
    names.extend(tries.iter().map(|x| x.name.as_str()));
    names.extend(
        decodes
            .iter()
            .map(|x| x.0.as_str())
            .chain(prompts.iter().map(|x| x.1.name.as_str())),
    );
    // The same plans of one request, with rows of its prompt before it: there its length is not the
    // number of its rows in the record.
    let continued = prompts.iter().filter(|x| x.1.rows == 1);
    let continued = continued.map(|(nth, x)| Fill {
        name: format!("behind{}", Fill::sized(1, x.long, *nth)),
        ..*x
    });
    let continued: Vec<Fill> = continued.collect();
    names.extend(continued.iter().map(|x| x.name.as_str()));
    // For a model with states, one step more of a request whose state before it stays for others,
    // by the smallest plan that takes a page and a row more: so it reads one unit and writes
    // another, and leaves a third state on its way where the plan's kernels can.
    let recurrent_states = regions.iter().any(|r| r.0.is_some());
    let aside: Option<(String, u32)> = continued
        .iter()
        .map(|x| x.long)
        .filter(|long| recurrent_states && *long > cells + 3)
        .min()
        .map(|n| (format!("aside1x{n}"), n));
    names.extend(aside.iter().map(|x| x.0.as_str()));
    // The plans whose rows read an auxiliary input of a request: a step of words alone takes none
    // of them.
    let using = plans
        .plans
        .iter()
        .enumerate()
        .filter_map(|(q, p)| match &p.role {
            PlanRole::Using(c) => Some((q, (c.requests, c.tokens))),
            _ => None,
        });
    let using: Vec<Numbered> = using.collect();
    let kind = match &kinds(&f)?[..] {
        [one] => Some(one.clone()),
        [] if using.is_empty() => None,
        all => {
            return Err(format!(
                "{} kinds of value, and {} plans whose rows read one",
                all.len(),
                using.len()
            ))
        }
    };
    // Each such plan with one value, and with two where its rows hold them beside the other
    // requests.
    let holds_two = |x: &&Numbered| {
        let (n, steps) = (to_usize(x.1 .0), to_usize(x.1 .1));
        kind.as_ref()
            .is_some_and(|k| with_a_value((n, steps), k.room(2)).is_ok())
    };
    let named = |values: usize, x: &Numbered| {
        let of = if values == 1 { "brought" } else { "two" };
        (format!("{of}{}x{}", x.1 .0, x.1 .1), values, *x)
    };
    let brought: Vec<(String, usize, Numbered)> = using
        .iter()
        .map(|x| named(1, x))
        .chain(using.iter().filter(holds_two).map(|x| named(2, x)))
        .collect();
    names.extend(brought.iter().map(|x| x.0.as_str()));
    // Each such plan behind a step that took in the rows before the value: a chat that goes on,
    // beside answers.
    let parted: Vec<([String; 2], Numbered)> = using
        .iter()
        .filter(|x| x.1 .0 > 1)
        .map(|x| {
            let of = |name: &str| format!("{name}{}x{}", x.1 .0, x.1 .1);
            ([of("front"), of("behind")], *x)
        })
        .collect();
    names.extend(parted.iter().flat_map(|x| x.0.iter().map(String::as_str)));
    // Such a plan, where no other one has its size, serves a step too in which no row reads a
    // value: prompts that fill it.
    let alone = |x: &&Numbered| {
        let other = |y: &Numbered| y.1 == x.1 && y.0 != x.0;
        x.1 .1 > x.1 .0 && x.1 .1.is_multiple_of(x.1 .0) && !serving.iter().any(other)
    };
    let plain: Vec<(String, Numbered)> = using
        .iter()
        .filter(alone)
        .map(|x| (format!("plain{}x{}", x.1 .0, x.1 .1), *x))
        .collect();
    names.extend(plain.iter().map(|x| x.0.as_str()));
    if let Some(other) = only.iter().find(|x| !names.contains(x)) {
        return Err(format!("STEPS: {other} is none of {names:?}"));
    }

    // The steps, in order. The requests that go on: a prompt, then decode steps. Then each prompt
    // by requests of its own.
    let on = |x: &(String, usize, usize)| {
        // A decode step has one row a request, as its plan takes no other, so its live rows start
        // at the same places in either set. Set 0 has one request fewer there: the last row is no
        // request's in one set, and one's in the other.
        Ask {
            name: x.0.clone(),
            rows: [if x.2 > 1 { x.2 - 1 } else { x.2 }, x.2],
            steps: x.2,
            plan: None,
            of: StepOwner::On(x.1),
            head: false,
            wants: true,
        }
    };
    let mut asks = vec![];
    if asked(&begin) || decodes.iter().any(|x| asked(&x.0)) || tries.iter().any(|x| asked(&x.name))
    {
        let steps = most * to_usize(PROMPT.into());
        asks.push(Ask {
            name: begin.clone(),
            rows: [most; 2],
            steps,
            plan: None,
            of: StepOwner::On(0),
            head: false,
            wants: true,
        });
        asks.extend(decodes.iter().filter(|x| asked(&x.0)).map(on));
        asks.extend(tries.iter().filter(|x| asked(&x.name)).map(Try::ask));
    }
    // A plan that takes prompts and no draft tokens: a drafter's first pass goes alone behind the
    // prompt that fills it by itself. Behind the others all passes go.
    let first_alone = |rows: usize, steps: usize| {
        let of = |x: &&Numbered| to_usize(x.1 .1) == steps && plans.plans[x.0].draft_tokens == 0;
        s.drafter.is_some() && rows == 1 && serving.iter().any(|x| of(&x))
    };
    for Fill {
        name,
        rows,
        long,
        plan,
    } in prompts.iter().map(|x| &x.1).filter(|x| asked(&x.name))
    {
        let steps = rows * to_usize((*long).into());
        asks.push(Ask {
            name: name.clone(),
            rows: [*rows; 2],
            steps,
            plan: *plan,
            of: StepOwner::New(*long),
            head: false,
            wants: !first_alone(*rows, steps),
        });
    }
    // Behind a window the rows before are more than it has, so that old pages have gone when the
    // compared step comes.
    let window = plans.stores.iter().filter_map(|s| s.back).max();
    let window = window
        .map(u32::try_from)
        .transpose()
        .map_err(said("a window"))?;
    let before = window.map_or([40, 23], |w| [w + 5 * cells + 8, w + 3 * cells + 7]);
    for Fill {
        name, long, plan, ..
    } in continued.iter().filter(|x| asked(&x.name))
    {
        let room = texts.map_or(u32::MAX, |n| n - long);
        let one = before[0].min(room);
        let other = before[1].min(one - 1);
        let head = StepOwner::Head([(one, *long), (other, long.saturating_sub(3))]);
        let (rows, steps) = ([1; 2], to_usize((*long).into()));
        asks.push(Ask {
            name: format!("head of {name}"),
            rows,
            steps: to_usize(one.into()),
            plan: None,
            of: head,
            head: true,
            wants: true,
        });
        asks.push(Ask {
            name: name.clone(),
            rows,
            steps,
            plan: *plan,
            of: StepOwner::Rest,
            head: false,
            wants: true,
        });
    }
    for (name, long) in aside.iter().filter(|x| asked(&x.0)) {
        // Whole pages before it, more in set 1, so that no length is the other set's.
        let head = StepOwner::Aside([(cells, *long), (2 * cells, long.saturating_sub(3))]);
        asks.push(Ask {
            name: format!("head of {name}"),
            rows: [1; 2],
            steps: to_usize((2 * cells).into()),
            plan: None,
            of: head,
            head: true,
            wants: true,
        });
        let steps = to_usize((*long).into());
        asks.push(Ask {
            name: name.clone(),
            rows: [1; 2],
            steps,
            plan: None,
            of: StepOwner::Rest,
            head: false,
            wants: true,
        });
    }
    for ((name, values, (q, (rows, steps))), kind) in brought
        .iter()
        .filter(|x| asked(&x.0))
        .zip(kind.iter().cycle())
    {
        let (rows, of) = (
            [to_usize(*rows); 2],
            StepOwner::Brings(kind.clone(), *values),
        );
        asks.push(Ask {
            name: name.clone(),
            rows,
            steps: to_usize(*steps),
            plan: Some(*q),
            of,
            head: false,
            wants: true,
        });
    }
    for (name, (q, (rows, steps))) in plain.iter().filter(|x| asked(&x.0)) {
        let long = u32::try_from(steps / rows).map_err(said("a prompt"))?;
        asks.push(Ask {
            name: name.clone(),
            rows: [to_usize(*rows); 2],
            steps: to_usize(*steps),
            plan: Some(*q),
            of: StepOwner::New(long),
            head: false,
            wants: true,
        });
    }
    for (([front, behind], (q, (rows, steps))), kind) in parted
        .iter()
        .filter(|x| x.0.iter().any(|name| asked(name)))
        .zip(kind.iter().cycle())
    {
        let (n, steps) = (to_usize(*rows), to_usize(*steps));
        let rest = u32::try_from(steps + 1 - n).map_err(said("a prompt"))?;
        // Set 1's piece is shorter by three and its value stands four rows later in it.
        let of = [(before[0], 5, rest), (before[1], 9, rest - 3)];
        let of = of.map(|(kept, before, rest)| Parted { kept, before, rest });
        let ask = |name: &String, steps, plan, of| Ask {
            name: name.clone(),
            rows: [n; 2],
            steps,
            plan,
            of,
            head: !asked(name),
            wants: true,
        };
        let first = (n - 1) * to_usize(SHORT.into()) + to_usize(before[0].into());
        asks.push(ask(front, first, None, StepOwner::Front(kind.clone(), of)));
        asks.push(ask(
            behind,
            steps,
            Some(*q),
            StepOwner::Behind(kind.clone()),
        ));
    }
    let (cases, pages) = taken_by(s, &f, &mut asks, most)?;
    let of_passes = |g: usize| idle_regions(plans, fixed().first_gpu + g as u64)[1].clone();
    for (g, of) in (0..pages.len())
        .map(|g| (g, of_passes(g)))
        .filter(|x| !x.1.is_empty())
    {
        say(&format!("OF THE DRAFTER GPU {g}: the regions {of:?}, written by its passes alone; compared here as what every step leaves as it is"));
    }
    for (g, on) in pages.iter().enumerate() {
        for p in &on.pages.0 {
            for (l, part) in p
                .layers
                .iter()
                .zip(&p.part)
                .filter(|x| p.idle.contains(x.0) && !of_passes(g).contains(x.0))
            {
                let writes = |k: &Kept| {
                    k.pages
                        .0
                        .iter()
                        .any(|p| p.written().iter().any(|x| x.0 == *l))
                };
                let by: Vec<usize> = pages
                    .iter()
                    .enumerate()
                    .filter(|x| writes(x.1))
                    .map(|x| x.0)
                    .collect();
                say(&format!("NOT WRITTEN GPU {g}: region {l}, {} bytes, by no plan, and no launch is given it; written by the GPUs {by:?}", part * p.count));
            }
        }
    }
    for (g, p) in pages.iter().enumerate() {
        for p in p.pages.0.iter().filter(|p| !p.layers.is_empty()) {
            say(&format!(
                "pool of GPU {g}: {} layers from {:#x}, a page's parts {:?} bytes, a page with all of them {:?}, pages {} to {}",
                p.at.len(),
                p.at[0],
                p.part,
                p.whole,
                p.first,
                p.first + p.count - 1
            ));
        }
    }
    let taken: BTreeSet<usize> = cases.iter().filter(|c| !c.head).map(|c| c.plan).collect();
    let taken: Vec<usize> = taken.into_iter().collect();
    let serving = [serving, using].concat();
    let missing = left_out(&serving, &taken);
    say(&format!(
        "STEPS TAKEN of {} of {} plans, by number {taken:?}",
        serving.len() - missing.len(),
        serving.len()
    ));
    // With `CLASS` the smaller classes have no step, as asked: the end says so, as with `STEPS`.
    if only.is_empty() && std::env::var("CLASS").is_err() && !missing.is_empty() {
        return Err(format!("no step is by the plans {missing:?}"));
    }
    // A plan whose kernels can leave a state on a prompt's way has to have done it, in both sets:
    // else nothing was asked of that. It takes a whole page with a row behind it. And some state
    // has to go into another unit there.
    let long = |q: usize| size(&plans.plans[q].role).is_some_and(|x| x.1 > cells.into());
    let any = |q: Option<usize>, what: &dyn Fn(&Moves) -> bool| {
        let of = cases
            .iter()
            .filter(|c| !c.head && q.is_none_or(|q| c.plan == q));
        of.into_iter()
            .any(|c| c.units.iter().all(|x| x.iter().any(what)))
    };
    let can =
        (0..plans.plans.len()).filter(|q| long(*q) && leaves_mid_prompt_state(&plans.plans[*q]));
    let unkept = can
        .filter(|q| !any(Some(*q), &|m| m.keeps.is_some()))
        .filter_map(|q| size(&plans.plans[q].role));
    let unkept: Vec<_> = unkept.collect();
    let moved = !recurrent_states || any(None, &|m| m.reads.is_some() && !m.in_place());
    if !unkept.is_empty() || !moved {
        let why = format!("no request left a state on the way in a step of the sizes {unkept:?}, whose plans can; a state that went into another unit was compared: {moved}");
        if only.is_empty() && std::env::var("CLASS").is_err() {
            return Err(why);
        }
        say(&format!("NOT COMPARED: {why}"));
    }
    let of = |q: usize| cases.iter().filter(move |c| !c.head && c.plan == q);
    let fewer = serving
        .iter()
        .copied()
        .filter_map(|x| Some((x, of(x.0).map(|c| c.rows).max()?)));
    let fewer = fewer.filter(|(x, n)| *n < to_usize(x.1 .0)).collect();
    Ok(Taken {
        cases,
        pages,
        missing,
        fewer,
    })
}
