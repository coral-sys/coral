//! **A server without its loop** ([`Server`]), for tests: the session of an opened target, started
//! as a server starts it, and the server's own scheduler over it. A test takes each iteration
//! itself.
#![allow(dead_code, reason = "each test uses part of it")]
use crate::seen::Seen;
use coral_server_worker::wire::StoreIdWire;
use coral_server_scheduling_policy::{Knobs, Window};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_plan_schema::planned::PagedStore;
use coral_plan_schema::open::{SessionConfig, StoreConfigWire, TableConfigWire};
use coral_plan_schema::token_step::PromptForm;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_server_worker::{Executor, BatchExecutor, BatchScheduler};
use coral_runtime_serving::{RunningSession, ServingSession, MultiGpuLimits, TensorCodec, WordKindData};
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
use coral_server_startup::{piece, request_slots, states_kept};
use coral_test_plans::start::{sizes, value_plans};

/// A server without its loop: the session that runs, and the scheduler over it.
pub struct Server<S: BatchExecutor + 'static> {
    /// The session, which takes down what the scheduler asks of it.
    pub session: Seen<S>,
    /// The scheduler, whose request slots have the pages.
    pub scheduler: BatchScheduler<Seen<S>>,
}

impl<S: BatchExecutor + 'static> Server<S> {
    /// How many pages of the first store are free once the prefix cache has let all go that nobody
    /// reads, asked when nobody has a request slot any more.
    pub fn pages_back(&mut self) -> usize {
        self.pages_back_in(0)
    }

    /// The same of the store `store`.
    pub fn pages_back_in(&mut self, store: usize) -> usize {
        // A look at the pool alone: no request ever sits there.
        let mut nobody = self
            .session
            .new_active_requests(1, 1, 1, 1)
            .expect("request slots");
        let _all = self
            .session
            .evict_for_room(&mut nobody, usize::MAX, usize::MAX);
        self.session
            .free_page_count(StoreIdWire(store as u32))
            .expect("the request slots have the pages")
    }
}

/// What later requests find of those before them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shares {
    /// Nothing: there is no prefix cache.
    Nothing,
    /// The pages of equal beginnings.
    Pages,
    /// The same in a model that keeps a state for each request: where a state was kept.
    States,
}

/// How a server is started, beside what its plans say.
pub struct How {
    /// The rows of the block table.
    pub slots: u64,
    /// The steps of a request that the decode rule judges at once.
    pub width: u32,
    /// The most tokens of a prompt that a request takes in one record. `None`: as a server's start
    /// says it.
    pub piece: Option<u32>,
    /// How a prompt goes in.
    pub prompt: PromptForm,
    /// The plans' own draft model proposes tokens, by the server's writer.
    pub drafts: bool,
    /// What the prefix cache keeps.
    pub shares: Shares,
    /// So many words of a prompt stand for an auxiliary input of a request beside them. `None`:
    /// requests have none.
    pub values: Option<u32>,
}

/// **Starts the session of `open`**, whose plans are `plans`, with the scheduler over it.
pub fn start<L, R, F, T, K>(
    open: ServingSession<L, R, F, T, K>,
    plans: &Plans,
    how: &How,
) -> Server<RunningSession<L, R, F, T, K, RadixCache>>
where
    L: SessionLibrary + 'static,
    R: StepRule<L::Ops> + 'static,
    F: CheckpointFormat + 'static,
    T: ServedTarget + 'static,
    K: HostKernel<T::B> + 'static,
{
    // The one that keeps every page says how long a request may be.
    let store = plans
        .stores
        .iter()
        .find(|s| s.back.is_none())
        .expect("a store that keeps every page");
    let width = |s: &PagedStore| s.table_bytes / (4 * how.slots);
    let of = |s: &PagedStore| {
        let writes =
            |r: &PlanRole| matches!(r, PlanRole::Update { table, .. } if *table == s.table);
        let updates = (0..)
            .zip(&plans.plans)
            .filter(|(_, p)| writes(&p.role))
            .map(|(q, _)| q)
            .collect();
        let table = Some(TableConfigWire {
            requests: how.slots,
            max_units_per_request: width(s),
            update_plans: updates,
        });
        StoreConfigWire {
            units: s.units,
            reserved_pages: s.reserved_pages,
            parts: 1,
            cells_per_unit: s.cells,
            table,
            steps_read: s.back,
            pass_rows: s.pass_rows,
        }
    };
    let c = SessionConfig {
        name: b"tiny".to_vec(),
        stores: plans.stores.iter().map(of).collect(),
        max_request_tokens: store.units.min(width(store)) * store.cells,
        store_by_cache: plans.store_of.clone(),
        // As many as may ask: those without a request slot wait in the scheduler.
        max_live_requests: 128,
        max_unread_outputs: 128,
        max_submissions_in_flight: 1,
        side_by_side_tokens: 0,
        max_pinned_host_bytes: 1 << 30,
        max_remembered_aux_inputs: 16,
        salt: 3,
        request_slots: how.slots,
        host_cache_sizes: Default::default(),
    };
    let (page, pages) = (store.cells as u32, store.units as u32);
    let cache = RadixConfig::try_new(page as usize, 4).ok();
    let codec = TensorCodec::Int(WordKindData::U32);
    let session = open
        .running::<RadixCache>(
            c,
            codec,
            cache,
            MultiGpuLimits {
                depth: 1,
                feed: false,
            },
        )
        .unwrap_or_else(|n| panic!("no session: {:?}, closed: {:?}", n.why, n.closed.err()));
    let mut session = Seen::new(session);
    let sizes = sizes(plans).expect("the plans' sizes");
    let (chunk, grain) = piece(how.prompt, &sizes, store.cells);
    let chunk = how.piece.unwrap_or(chunk as u32);
    let places = session.places();
    let knobs = Knobs {
        chunk,
        page,
        grain: grain as u32,
        steps_per_batch: how.width,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places,
        pages,
        window: Window::of(&session.shape().expect("a new session").stores, page)
            .expect("one window"),
    };
    let active_requests = request_slots(&sizes, how.slots) as u16;
    let mut scheduler =
        BatchScheduler::new(sizes, knobs, active_requests).expect("the plans take input");
    if how.shares != Shares::Nothing {
        scheduler =
            scheduler.with_prefix_cache(how.shares == Shares::States, states_kept(0, false));
    }
    if how.drafts {
        let drafter = coral_test_plans::start::drafter(plans)
            .expect("every table is known")
            .expect("draft plans");
        scheduler = scheduler
            .drafting(drafter.0, how.shares == Shares::States)
            .expect("a rule that verifies draft tokens");
    }
    if let Some(rows) = how.values {
        scheduler = scheduler
            .with_values(value_plans(plans, rows).expect("plans for values"))
            .expect("they fit the scheduler");
    }
    let scheduler = scheduler
        .opened(&mut session)
        .expect("the session has request slots, and keeps prefixes if it is to");
    Server { session, scheduler }
}
