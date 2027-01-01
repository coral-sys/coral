//! **A session of a user's own at work**: a model of one table and a sampler ([`model`]), three
//! kernels ([`kernels`]) and a device ([`device`]), all of them the user's own, in Coral's session.
//! [`run`] opens it and has it answer requests side by side.
//!
//! Plain Rust, and none of it is proved. What the start promises is proved in `external-session`,
//! above this folder.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::panic, reason = "an example fails loudly")]
pub mod device;
pub mod kernels;
pub mod model;
pub mod pages;
pub mod with_pages;

use coral::author::session::{
    BatchScheduler, Clients, Knobs, OpenConfig, PlanLimits, RequestStream, Scheduler,
    SessionConfig, StoreConfigWire, TableConfigWire, WeightBytes, file_digest,
};
use coral::plan::catalog::{KernelCatalogWire, PolicyWire};
use coral::graph::NodeIxWire;
use coral::model::{ReferenceModelWire, TokenModel};
use coral::plan::{
    Parallelism, Placement, PlanLayout, PlanRole, StepsKept, order, plans_on_gpus, survey, target,
};
use coral::request::{
    EndWire, NamedTensorWire, ReqIdWire, RequestWire, ServerEndReason, StreamItemWire, of_u32s,
    words,
};
use coral::author::device::ServedTarget;
use coral::author::kernel::KernelDeclarations;
use device::OneSmall;
use external_session::{start, Refused, Running};
use kernels::{Declared, Work, ROWS, TARGET};
use model::LONGEST;

/// The session that runs here.
pub type Session = Running<OneSmall, Declared>;

/// The digests by which a plan names the host's own work. They only tell its three kinds apart: the
/// host's kernels are Coral's, and it knows them by what the plan says of them.
const HOST: [[u8; 32]; 3] = [[1; 32], [2; 32], [3; 32]];

/// What a session is opened from.
pub struct Opens {
    /// The model, the plans, which declaration each kernel is, and the weights.
    pub open: OpenConfig,
    /// The session's settings.
    pub settings: SessionConfig,
    /// The sizes of each plan that serves, for the scheduler. `None`: the one that loads the
    /// weights.
    pub sizes: Vec<Option<PlanLimits>>,
}

/// The rows of a page.
pub const PAGE: u64 = 4;

/// The pages of a store: more than two requests at their longest, so that those of an ended one
/// stay for a while.
const PAGES: u64 = 2 * ROWS * LONGEST / PAGE;

/// Where the plans run: on the one device, for as many requests as a record has rows. `stores`: how
/// many stores of pages the model has.
fn placement(stores: usize) -> Placement {
    let [host_copy, host_read, host_slice] = HOST.map(Vec::from);
    Placement {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        devices: vec![1],
        rows_per_page: PAGE,
        pages: vec![PAGES; stores],
        slots: ROWS,
        recurrent_states: None,
        copy_digest: device::COPY.to_vec(),
        host_copy_digest: host_copy,
        host_read_digest: host_read,
        host_slice_digest: host_slice,
    }
}

/// **What `catalog` lacks for `model`**: a line for each step of the model that none of its kernels
/// takes, at each size of a record that a session has plans for. It says the node, what is to be
/// done with it and for which steps.
///
/// # Panics
/// Where the model has no plans, whatever the kernels.
pub fn gaps(model: &TokenModel, catalog: &KernelCatalogWire) -> Vec<String> {
    let place = placement(model.stores.len());
    let at = target(model, catalog, &place, StepsKept::ONE_STEP, None, &[]);
    let at = at.unwrap_or_else(|e| panic!("the device: {e:?}"));
    let ReferenceModelWire { data, codecs } = model.reference.clone();
    let policy = PolicyWire {
        ops: data.ops,
        codecs,
        decode: data.decode,
        laws: vec![],
        parts: vec![],
    };
    let region = |n: NodeIxWire| model.region_of[n.0 as usize];
    let layout = PlanLayout::one_device(&model.graph, data.graph, policy, data.leaves, &region);
    let layout = layout.unwrap_or_else(|e| panic!("the graph: {e:?}"));
    let walk = order(&model.graph);
    let mut missing = vec![];
    for (class, rows) in at.classes.iter().enumerate() {
        for (step, answer) in survey(&layout, catalog, &at, class) {
            let Err(why) = answer else { continue };
            let item = walk[step];
            let steps = if model.graph.emitting.contains(&item.node()) {
                "the steps that give a token"
            } else {
                "every step"
            };
            missing.push(format!("{rows:?}, {item:?} for {steps}: {why:?}"));
        }
    }
    missing
}

/// The model of one table.
///
/// # Panics
/// Where the builder refuses the model.
pub fn opens() -> Opens {
    opens_for(model::model(), &kernels::catalog(), model::checkpoint())
}

/// The model that keeps pages.
///
/// # Panics
/// Where the builder refuses the model.
pub fn opens_with_pages() -> Opens {
    let catalog = kernels::catalog_with_pages();
    opens_for(with_pages::model(), &catalog, with_pages::checkpoint())
}

/// Has Coral's plan builder make the plans. Nobody believes them: the start checks each from
/// scratch.
fn opens_for(
    model: Result<TokenModel, String>,
    catalog: &KernelCatalogWire,
    (header, data): (Vec<u8>, Vec<u8>),
) -> Opens {
    let model = model.unwrap_or_else(|e| panic!("the model: {e}"));
    let missing = gaps(&model, catalog);
    assert!(
        missing.is_empty(),
        "the kernels do not cover the model:\n{}",
        missing.join("\n")
    );
    let place = placement(model.stores.len());
    let built = plans_on_gpus(&model, &Parallelism::ONE, catalog, &place);
    let built = built.unwrap_or_else(|e| panic!("the plans: {e:?}"));
    let load = built
        .plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .expect("a plan that loads") as u64;
    let size = |role: &PlanRole, picks, prompts| match role {
        PlanRole::Serving(c) => Some(PlanLimits {
            max_requests: c.requests,
            max_steps: c.tokens,
            takes_silent_steps: picks,
            max_proposed_tokens: 0,
            takes_prompts: prompts,
            takes_answers: true,
        }),
        _ => None,
    };
    let sizes = built
        .plans
        .iter()
        .map(|p| size(&p.role, p.has_pick_table, p.takes_prompts))
        .collect();
    // A store's block table has a row for each request, and plans of its own that write it.
    let writes =
        |role: &PlanRole, of: &str| matches!(role, PlanRole::Update { table, .. } if table == of);
    let of_table = |of: &str| {
        let plans = (0..).zip(&built.plans);
        plans
            .filter(|(_, p)| writes(&p.role, of))
            .map(|(at, _)| at)
            .collect()
    };
    let stores = built.stores.iter().map(|s| StoreConfigWire {
        units: s.units,
        reserved_pages: s.reserved_pages,
        parts: 1,
        cells_per_unit: s.cells,
        table: Some(TableConfigWire {
            requests: ROWS,
            max_units_per_request: s.table_bytes / (4 * ROWS),
            update_plans: of_table(&s.table),
        }),
        steps_read: s.back,
        pass_rows: false,
    });
    let stores: Vec<StoreConfigWire> = stores.collect();
    let mut plan = built.deployment;
    // The builder asks for a graph of each plan that serves, and this device has none: each launch
    // goes by itself.
    plan.plans.iter_mut().for_each(|p| p.captured = None);
    let pin = file_digest(&[&header[..], &data[..]].concat());
    let open = OpenConfig {
        model: model.reference.data,
        plan,
        declaration_origins: built.origins,
        weights: vec![WeightBytes {
            name: "model.safetensors".into(),
            header,
            data,
            digest: pin,
        }],
        files: vec![],
        load_plan: load,
        input_token_shape: vec![],
        argument_places: vec![],
        devices: vec![0],
        host_memory_bytes: 1 << 30,
        step_limit_secs: 60,
        checkpoint_check_threads: 1,
    };
    let settings = SessionConfig {
        name: b"one-table".to_vec(),
        stores,
        max_request_tokens: LONGEST,
        store_by_cache: built.store_of,
        max_live_requests: 8,
        max_unread_outputs: 64,
        max_submissions_in_flight: 1,
        side_by_side_tokens: 0,
        max_pinned_host_bytes: 1 << 28,
        max_remembered_aux_inputs: 16,
        salt: 1,
        request_slots: ROWS,
        host_cache_sizes: Default::default(),
    };
    Opens {
        open,
        settings,
        sizes,
    }
}

/// How Coral's scheduler is set here for a session with `settings`: it takes in one token of each
/// request a record.
pub fn knobs(settings: &SessionConfig) -> Knobs {
    // Without a store of pages the scheduler counts some all the same, so it gets as many as it can
    // come to ask for.
    let free = |s: &StoreConfigWire| s.units - s.reserved_pages;
    let pages = settings.stores.first().map_or(ROWS * LONGEST / PAGE, free);
    Knobs {
        chunk: 1,
        page: PAGE as u32,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 1,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: LONGEST as u32,
        pages: pages as u32,
        window: None,
    }
}

/// One request: its prompt, and how many tokens it asks for.
#[derive(Clone, Debug)]
pub struct Ask {
    /// The prompt.
    pub prompt: Vec<u32>,
    /// The most tokens of the answer.
    pub most: u32,
}

impl Ask {
    /// It as a session takes it.
    pub fn request(&self) -> RequestWire {
        let named = |name: &str, w: &[u32]| NamedTensorWire {
            name: name.into(),
            data: of_u32s(w),
        };
        // The likeliest token each time.
        let params = vec![
            named("max_new", &[self.most]),
            named("sampling", &[0, 0, 1f32.to_bits(), 0]),
        ];
        RequestWire {
            inputs: vec![named("prompt", &self.prompt)],
            params,
            rule: 0,
            label: 0,
        }
    }
}

/// A request's stream, and what came out of it.
pub struct Client {
    stream: RequestStream,
    /// The tokens so far.
    pub tokens: Vec<u32>,
    /// How it ended.
    pub end: Option<EndWire>,
}

impl Client {
    /// Who has read nothing yet.
    pub fn of(stream: RequestStream) -> Client {
        Client {
            stream,
            tokens: vec![],
            end: None,
        }
    }

    /// Reads what is there.
    pub fn read(&mut self) {
        while let Some(item) = self.stream.try_next() {
            match item {
                StreamItemWire::Chunk(x) => {
                    let all = words(&x.data).expect("tokens");
                    self.tokens
                        .extend(all.map(|w| u32::try_from(w).expect("a token")));
                }
                StreamItemWire::End(e) => self.end = Some(e),
            }
        }
    }
}

/// **Opens a session for `opens` on the device whose look-up is `lookup`, and answers `asked` side
/// by side**, all of them asked before the first step. The tokens of each, in the order of `asked`.
///
/// # Errors
/// What the start refuses.
///
/// # Panics
/// Where a request is refused, ends otherwise than its rule says, or has no end.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, when the session starts, and ends it"
)]
pub fn run(opens: Opens, lookup: Work, asked: &[Ask]) -> Result<Vec<Vec<u32>>, Refused> {
    run_on::<_, Declared>(OneSmall { lookup }, opens, asked)
}

/// The same on `target`, whose kernels are declared by `D`.
///
/// # Errors
/// What the start refuses.
///
/// # Panics
/// As [`run`].
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, when the session starts, and ends it"
)]
pub fn run_on<T: ServedTarget, D: KernelDeclarations>(
    target: T,
    opens: Opens,
    asked: &[Ask],
) -> Result<Vec<Vec<u32>>, Refused> {
    let knobs = knobs(&opens.settings);
    let mut session: Running<T, D> = start(target, opens.open, opens.settings)?;
    let scheduler = BatchScheduler::new(opens.sizes, knobs, ROWS as u16);
    let mut scheduler = scheduler
        .and_then(|s| s.opened(&mut session))
        .unwrap_or_else(|e| panic!("the scheduler: {e}"));
    let queue = session.intake().expect("a session that runs");
    let answers: Vec<_> = asked.iter().map(|a| queue.ask(a.request())).collect();
    let (nobody_sleeps, mut live) = (Clients::default(), Vec::<ReqIdWire>::new());
    // The session lets them in at once, so each has its answer before anything runs.
    let mut new = session.admit_waiting().roots();
    live.extend(
        new.iter()
            .map(|root| session.request_of(*root).expect("the root's request")),
    );
    let clients = answers.into_iter().map(|mut answer| {
        let stream = answer
            .take()
            .expect("an answer")
            .unwrap_or_else(|e| panic!("a request is refused: {e:?}"));
        Client::of(stream)
    });
    let mut clients: Vec<Client> = clients.collect();
    // Each iteration sends a record or takes one in, and a record gives each request a token of its
    // prompt or of its answer.
    for _ in 0..4 * LONGEST * asked.len() as u64 {
        let (on, gone): (Vec<_>, Vec<_>) = live.into_iter().partition(|q| session.is_live(*q));
        live = on;
        let roots = std::mem::take(&mut new);
        scheduler
            .schedule(&mut session, &nobody_sleeps, roots, &gone)
            .unwrap_or_else(|e| panic!("a step: {e}"));
        clients.iter_mut().for_each(Client::read);
        if clients.iter().all(|c| c.end.is_some()) {
            break;
        }
    }
    session.shutdown(ServerEndReason::Stopped);
    assert!(session.close().is_ok(), "the device comes to rest");
    let tokens = |c: Client| {
        assert_eq!(
            c.end,
            Some(EndWire::Done),
            "the request ends as its rule says"
        );
        c.tokens
    };
    Ok(clients.into_iter().map(tokens).collect())
}
