//! **The whole session on one fake GPU or two, for the server's scheduler** ([`open`]):
//! `coral-runtime-serving`, the engine and the radix cache as a root puts them together, over a
//! small model, with what the scheduler asked of the session ([`Spied`]). A test names the real
//! host kernels' crate `real_host` at its root, and has the modules `fill` and `two_gpus` there.
#![allow(dead_code, reason = "each test uses part of it")]
use crate::two_gpus::run::TABLE_ROWS;
use crate::two_gpus::{pick, Linked, Rule, Small};
use crate::{fill, real_host};
use coral_backend_hip::{HipBackend, HipOpener, HipPendingGroupJoin};
use coral_backend_gpu::backend::SimtComm;
use coral_format_tensor::safetensors::Safetensors;
use coral_planner_lm::plan::PlanRole;
use coral_device_mi210::Mi210Target;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_schema::open::{OpenConfig, SessionConfig, StoreConfigWire, TableConfigWire};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_server_worker::{RequestQueue, Executor};
use coral_runtime_serving::{
    Closed, Intake, RunningSession, ServingSession, MultiGpuLimits, TensorCodec, WordKindData,
};
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_runtime_requests::{
    AdmittedWire, CallErrWire, InvocationIdWire, FaultWire, ModelInfo, NamedTensorWire, PassWire,
    PlanLimits, ReqIdWire, RequestWire, BatchedRequestResultWire, ServerEndReason, StepIdWire,
    StepSchemaWire, CallRefusalWire, WaitingClient,
};
use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[path = "spied_batch_session.rs"]
mod spied_batch_session;
#[path = "followed_pages.rs"]
pub mod followed;
use followed::Follows;
pub use spied_batch_session::SubmittedBatch;

/// The rows of a page.
pub const PAGE: u32 = 16;

/// The small model's GPUs, with its own files.
pub struct Gpus(&'static Small);

impl ServedTarget for Gpus {
    type B = HipBackend;
    type Comm = SimtComm;
    type Opener = HipOpener;
    type Join = HipPendingGroupJoin;
    type Files = ();

    fn check(
        &self,
        _: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<((), Vec<NamedDigest>), TargetRefused> {
        if (0..).zip(at).all(|(d, row)| d == *row) && at.len() == self.0.gpus().len() {
            Ok(((), vec![]))
        } else {
            Err(TargetRefused::Device {
                why: format!("{} GPUs", at.len()),
                held: None,
            })
        }
    }

    fn openers(
        &self,
        (): (),
        _: &DeploymentData,
        _: &[u32],
        secs: u32,
    ) -> Result<Vec<HipOpener>, TargetRefused> {
        let at = self
            .0
            .openers(secs)
            .map_err(|why| TargetRefused::Device { why, held: None })?;
        Ok(at.into_iter().map(|x| x.opener).collect())
    }

    fn has_code(b: &HipBackend, l: &LaunchData) -> bool {
        Mi210Target::has_code(b, l)
    }
}

pub type Kernel =
    real_host::either::HostKernels<real_host::kernel::HostSliceKernel, fill::FillKernel>;
/// The session of the small model.
pub type Running = RunningSession<Linked, Rule, Safetensors, Gpus, Kernel, RadixCache>;

/// The session, with what the scheduler asked of it.
pub struct Spied {
    /// How many tokens requests did not run again, since the prefix cache had their pages.
    pub found: u64,
    session: Running,
    /// Records sent through `BatchExecutor::submit_batch` and
    /// `BatchExecutor::wait_and_maybe_submit`.
    pub submitted_batches: Vec<SubmittedBatch>,
    /// Rows returned by `BatchExecutor::deliver_completed_tokens`.
    pub batch_results: Vec<Vec<BatchedRequestResultWire>>,
    /// The next record is refused for this, and the session is not asked.
    pub refuses: Option<CallRefusalWire>,
    /// Each record that runs this request, by its number, is refused for this.
    pub refuses_each: Option<(u64, CallRefusalWire)>,
    /// [`Spied::refuses`] waits until so many records went.
    pub refuses_after: usize,
    /// As if some client had its list whenever the tokens go out: the call says that some still
    /// wait.
    pub busy: bool,
    /// Called while a record runs, with how many records went. What a test does until it is back
    /// happens while that record runs.
    pub held: Option<Held>,
    /// How many requests lie or lay in its queue.
    pub asked: Arc<AtomicUsize>,
    /// Once more records than this went, the client of this request is told to have no room, for
    /// ever.
    pub full: Option<(u64, usize)>,
    /// How many bytes this thread has asked of the heap so far, and of each call that took pages
    /// into the cache how many came in and what it asked for.
    pub heap: fn() -> usize,
    pub kept: Vec<(usize, usize)>,
    /// Whose tokens each page holds.
    pub pages: Follows,
    /// What the next tokens that are given out have to say to it.
    pages_owed: spied_batch_session::Owed,
    /// The next request that goes on after something found is said to be a page further than it is.
    pub too_far: bool,
    /// Why the session refused a record or a row.
    pub refused: RefCell<Vec<CallErrWire>>,
}

/// The session's queue, which counts who asked.
pub struct RequestSender {
    queue: Intake,
    asked: Arc<AtomicUsize>,
}

impl RequestQueue for RequestSender {
    type Answer = <Intake as RequestQueue>::Answer;

    fn ask(&self, r: RequestWire) -> Self::Answer {
        let answer = self.queue.ask(r);
        self.asked.fetch_add(1, Ordering::SeqCst);
        answer
    }
}

/// What [`Spied::held`] calls.
pub type Held = Box<dyn FnMut(While, usize) + Send>;

/// Where the server's thread stands while a record runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum While {
    /// Right after the launch: the loop has yet to look who came and who left.
    Launched,
    /// Where it waits for the record: the loop has looked.
    Waited,
}

impl Executor for Spied {
    type Client = RequestSender;
    type Closed = Closed;
    fn propose(&mut self, pass: &PassWire) -> Result<InvocationIdWire, CallErrWire> {
        self.session.propose(pass)
    }
    fn proposals(&self, invocation: InvocationIdWire) -> Option<Vec<u8>> {
        self.session.proposals(invocation)
    }
    fn wait_for(&mut self, invocation: InvocationIdWire) -> Result<(), CallErrWire> {
        self.session.wait_for(invocation)
    }
    fn close(self) -> Result<Closed, FaultWire> {
        self.session.close()
    }
    fn broken(&self) -> Option<FaultWire> {
        self.session.broken()
    }
    fn intake(&self) -> Option<Self::Client> {
        Some(RequestSender {
            queue: self.session.intake()?,
            asked: Arc::clone(&self.asked),
        })
    }
    fn model_info(&self) -> Option<ModelInfo> {
        self.session.model_info()
    }
    fn give_up(&mut self) {
        self.session.give_up()
    }
    fn shutdown(&mut self, why: ServerEndReason) -> Vec<WaitingClient> {
        self.session.shutdown(why)
    }
    fn admit_waiting(&mut self) -> AdmittedWire {
        self.session.admit_waiting()
    }
    fn request_of(&self, step: StepIdWire) -> Option<ReqIdWire> {
        self.session.request_of(step)
    }
    fn is_live(&self, q: ReqIdWire) -> bool {
        self.session.is_live(q)
    }
    fn end_request(&mut self, q: ReqIdWire, why: ServerEndReason) -> Option<WaitingClient> {
        self.session.end_request(q, why)
    }
    fn deliver_tokens(&mut self, wake: &mut Vec<WaitingClient>) -> bool {
        self.session.deliver_tokens(wake) && !self.busy
    }
    fn shape(&self) -> Option<StepSchemaWire> {
        self.session.shape()
    }
    fn try_wait_for(&mut self, invocation: InvocationIdWire) -> Result<bool, CallErrWire> {
        self.session.try_wait_for(invocation)
    }
    fn fitting(&self, draft_tokens: &[u32]) -> usize {
        self.session.fitting(draft_tokens)
    }
    fn can_reserve(&self, q: ReqIdWire) -> bool {
        let full = self
            .full
            .is_some_and(|(of, went)| of == q.number && self.submitted_batches.len() > went);
        !full && self.session.can_reserve(q)
    }
    fn lists_busy(&self) -> u64 {
        self.session.lists_busy()
    }
    fn facts_asked(&self) -> Vec<(usize, usize)> {
        self.session.facts_asked()
    }
    fn input_token_count(&self, root: StepIdWire) -> Option<u64> {
        self.session.input_token_count(root)
    }
    fn max_places(&self, root: StepIdWire) -> Option<u64> {
        self.session.max_places(root)
    }
    fn drop_step(&mut self, step: StepIdWire) -> Result<(), CallErrWire> {
        self.session.drop_step(step)
    }
}

impl Deref for Spied {
    type Target = Running;
    fn deref(&self) -> &Running {
        &self.session
    }
}

impl DerefMut for Spied {
    fn deref_mut(&mut self) -> &mut Running {
        &mut self.session
    }
}

/// How a session is opened, beside what the server's own scheduler sets.
pub struct Settings {
    /// Outputs that a client may leave unread.
    pub queue: u64,
    /// Requests that the session takes in at once.
    pub live: u64,
    /// The request slots, which have the pages between them.
    pub request_slots: u64,
}

fn u32_tensor(name: &str, words: &[u32]) -> NamedTensorWire {
    NamedTensorWire {
        name: name.into(),
        data: coral_runtime_requests::tensor::of_u32s(words),
    }
}

/// A greedy request for `prompt` with at most `most` tokens, that ends after the token `stop`.
pub fn request(prompt: &[u32], most: u32, stop: Option<u32>) -> RequestWire {
    let mut params = vec![
        u32_tensor("max_new", &[most]),
        u32_tensor("sampling", &[0, 0, 0x3f80_0000, 0]),
    ];
    params.extend(stop.map(|w| u32_tensor("stop", &[w])));
    RequestWire {
        inputs: vec![u32_tensor("prompt", prompt)],
        params,
        rule: 0,
        label: 0,
    }
}

/// What each plan of `small` has room for. None: one that serves no request.
pub fn sizes(small: &Small) -> Vec<Option<PlanLimits>> {
    small
        .plans()
        .built
        .plans
        .iter()
        .map(|p| match &p.role {
            PlanRole::Serving(c) => Some(PlanLimits {
                max_requests: c.requests,
                max_steps: c.tokens,
                takes_silent_steps: p.has_pick_table,
                max_proposed_tokens: p.draft_tokens,
                takes_prompts: p.takes_prompts,
                takes_answers: true,
            }),
            _ => None,
        })
        .collect()
}

/// The session of `small`, which `config` opens, under `how`, with one record on its way at a time.
pub fn open(small: &'static Small, config: OpenConfig, how: &Settings) -> Spied {
    open_at(small, config, how, 1)
}

/// The same with at most `depth` records on their way.
pub fn open_at(small: &'static Small, config: OpenConfig, how: &Settings, depth: u64) -> Spied {
    let plans = &small.plans().built;
    // Every store of pages with its own block table, as a target's start names them.
    let stores: Vec<StoreConfigWire> = plans
        .stores
        .iter()
        .map(|s| {
            let writes =
                |r: &PlanRole| matches!(r, PlanRole::Update { table, .. } if *table == s.table);
            StoreConfigWire {
                units: s.units,
                reserved_pages: s.reserved_pages,
                parts: 1,
                cells_per_unit: s.cells,
                table: Some(TableConfigWire {
                    requests: TABLE_ROWS as u64,
                    max_units_per_request: s.table_bytes / (4 * TABLE_ROWS as u64),
                    update_plans: (0..)
                        .zip(&plans.plans)
                        .filter(|(_, p)| writes(&p.role))
                        .map(|(q, _)| q)
                        .collect(),
                }),
                steps_read: s.back,
                pass_rows: s.pass_rows,
            }
        })
        .collect();
    let room = |s: &StoreConfigWire| {
        s.table
            .as_ref()
            .map_or(0, |t| t.max_units_per_request)
            .min(s.units)
            * s.cells_per_unit
    };
    let c = SessionConfig {
        name: b"small".to_vec(),
        // A store whose old pages leave bounds no request.
        max_request_tokens: stores
            .iter()
            .filter(|s| s.steps_read.is_none())
            .map(room)
            .min()
            .expect("a store that keeps every page"),
        stores,
        store_by_cache: plans.store_of.clone(),
        max_live_requests: how.live,
        max_unread_outputs: how.queue,
        max_submissions_in_flight: depth,
        side_by_side_tokens: 0,
        max_pinned_host_bytes: 1 << 32,
        max_remembered_aux_inputs: 16,
        salt: 5,
        request_slots: how.request_slots,
        host_cache_sizes: Default::default(),
    };
    pick::install();
    let cache = RadixConfig::try_new(PAGE as usize, 4).ok();
    let kernel = Kernel {
        first: real_host::kernel::HostSliceKernel,
        second: fill::FillKernel,
    };
    let open = ServingSession::open::<_, _>(config, Gpus(small), kernel);
    let open: ServingSession<Linked, Rule, Safetensors, Gpus, Kernel> =
        open.unwrap_or_else(|why| panic!("it did not open: {why:?}"));
    let session = open.running::<RadixCache>(
        c,
        TensorCodec::Int(WordKindData::U32),
        cache,
        // A card's server sets this by what was tried on its cards. A fake GPU has no collective
        // that a second record could abort, so here the test chooses.
        MultiGpuLimits {
            depth: usize::try_from(depth).expect("some records"),
            feed: depth > 1,
        },
    );
    let session =
        session.unwrap_or_else(|n| panic!("no session: {:?}, closed: {:?}", n.why, n.closed.err()));
    Spied {
        found: 0,
        session,
        submitted_batches: vec![],
        batch_results: vec![],
        refuses: None,
        refuses_each: None,
        refuses_after: 0,
        busy: false,
        held: None,
        asked: Arc::default(),
        full: None,
        heap: || 0,
        kept: vec![],
        pages: Follows::default(),
        pages_owed: spied_batch_session::Owed::default(),
        too_far: false,
        refused: RefCell::default(),
    }
}
