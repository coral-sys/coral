//! **The checked execution on the fake GPUs** ([`Served`]): the engine's own `CheckedExecution`,
//! opened, asked and closed as `coral-runtime-serving`'s session does it, on one GPU or two.
//! [`super::driven_session`] drives it.
//!
//! The tokens are the fake sampler's ([`super::pick`]): each step and row has its own, so a
//! client's stream says which step and row every one of its tokens came from. They are no model's
//! tokens, and nothing here is proved.
use coral_fake_driver::{told, Says};
use super::path::table_width;
use super::run::TABLE_ROWS;
use super::{pick, Linked, Rule, Small, PAGES};
use coral_backend_hip::HipBackend;
use coral_runtime_execution::session::control::intake::{AnswerReader, SubmissionSender};
use coral_runtime_execution::session::control::{
    CallErr, SessionFault, SessionNumber, StoreShape, CallRefusal,
};
use coral_runtime_session::execution_state::calls::{SessionOptions, SessionRefused};
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_runtime_session::execution_state::names::{RequestEndReason, ReqName, StepName};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_execution::session::path::open::{PathSizes, TableSizes};
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_runtime_execution::session::path::PathFault;
use coral_runtime_execution::session::control::Stream;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_planner_lm::plan::PlanRole;
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::open::OpenedDevices;
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::serving::gate::ReleasedToken;
use coral_runtime_plugin::plugin::{End, NamedTensor, Request, StreamItem};
use vstd::prelude::Ghost;

type Kernel = HostKernels<HostSliceKernel, FillKernel>;
/// The session under test. A client is woken by a number that it leaves, here a `u64`.
pub type Execution<'a> =
    CheckedExecution<'a, RadixCache, Linked, Rule, Safetensors, HipBackend, Kernel, u64>;

/// A session that a test drives.
pub struct Served<'a> {
    /// None after a call that did not come to its end, and after the close.
    owner: Option<Execution<'a>>,
    front: SubmissionSender<u64>,
}

/// A request that a test serves.
pub struct Client {
    /// Its name.
    pub name: ReqName,
    /// Its root.
    pub root: StepName,
    /// Its stream. None once the client left.
    pub stream: Option<Stream<u64>>,
}

fn u32_tensor(name: &str, words: &[u32]) -> NamedTensor {
    NamedTensor {
        name: name.into(),
        data: TensorData::of_u32s(words),
    }
}

/// A greedy request for `prompt`, with at most `most` tokens, that ends after the token `stop`.
pub fn request(prompt: &[u32], most: u32, stop: Option<u32>) -> Request {
    let mut params = vec![
        u32_tensor("max_new", &[most]),
        u32_tensor("sampling", &[0, 0, 0x3f80_0000, 0]),
    ];
    params.extend(stop.map(|w| u32_tensor("stop", &[w])));
    Request {
        inputs: vec![u32_tensor("prompt", prompt)],
        params,
        rule: RuleIx(0),
    }
}

/// What a client has read of its stream: its tokens, and its end.
pub fn heard(s: &mut Stream<u64>) -> (Vec<i64>, Option<&'static str>) {
    let mut tokens = vec![];
    while let Some((_, x)) = s.try_read_token().map(ReleasedToken::open) {
        match x {
            StreamItem::Chunk(c) => {
                let token = |w: &[u8]| w.iter().rev().fold(0, |n, b| n << 8 | i64::from(*b));
                let of = c.data.as_ref().words().map_or(1, |w| w.len().max(1));
                let bytes = c.data.as_ref().bytes;
                tokens.extend(bytes.chunks_exact(bytes.len() / of).map(token));
            }
            StreamItem::End(e) => return (tokens, Some(end_name(&e))),
        }
    }
    (tokens, None)
}

/// How a request ended, in words.
pub fn end_name(e: &End) -> &'static str {
    match e {
        End::Done => "done",
        End::Cancelled => "cancelled",
        End::Shutdown => "shutdown",
        End::Unserved => "unserved",
        End::Fault => "fault",
    }
}

impl<'a> Served<'a> {
    /// The most places of a request that runs alone: the pages of the pool, or of its row of the
    /// block table if those are fewer.
    ///
    /// # Errors
    /// The block table has no width.
    pub fn most_places(small: &Small) -> Result<u64, String> {
        let width = u64::try_from(table_width(small)?).map_err(|e| e.to_string())?;
        Ok(width.min(PAGES) * 16)
    }

    /// **Opens a session on `small`'s GPUs**, whose requests may have `places` places and whose
    /// `request_slots` request slots have the pages; the load has run when it answers.
    ///
    /// # Errors
    /// What refused it.
    pub fn open(small: &'a Small, places: u64, request_slots: usize) -> Result<Self, String> {
        let (files, pins) = small.files();
        let from = Sources {
            load_plan: small.load()?,
            files,
            pins,
            row_shape: &[],
            arguments: &[],
        };
        let verified = small.verified()?;
        let devices =
            OpenedDevices::open(&verified, small.openers(60)?).map_err(|e| format!("{e:?}"))?;
        pick::install();
        let kernel = HostKernels {
            first: HostSliceKernel,
            second: FillKernel,
        };
        let options = SessionOptions {
            remembered_aux_inputs: 16,
            session: SessionNumber::next().ok_or("no session number is left")?,
            codec: TensorCodec::Int(WordKindData::U32),
            max_request_tokens: places,
            live: 8,
            queue: 32,
            sizes: sizes(small, 1)?,
            salt: 3,
            request_slots,
            multi_gpu_limits: MultiGpuLimits {
                depth: 1,
                feed: false,
            },
            retained_steps_by_store: Vec::new(),
        };
        let startup = VerifiedStartup::open::<_, _>(verified, kernel, &from)
            .map_err(|e| format!("verified startup: {e:?}"))?;
        let cache = RadixConfig::try_new(16, 4).map_err(|_| "the cache's sizes")?;
        // The seal comes from the devices' own right.
        let mut parts = devices.into_parts();
        let seal = seal_of(&startup, files, &mut parts);
        let devices = parts.whole(Ghost::assume_new());
        let opened = Execution::open(startup, small.own_files()?, devices, cache, options, seal);
        let (owner, front, _asked) = opened.map_err(|(e, _closed)| refused_name(&e))?;
        Ok(Served {
            owner: Some(owner),
            front,
        })
    }

    /// The session, to look at.
    ///
    /// # Panics
    /// After the close.
    #[allow(clippy::expect_used, reason = "a test's harness: it fails loudly")]
    pub fn look(&self) -> &Execution<'a> {
        self.owner.as_ref().expect("the session was closed")
    }

    /// One call, which takes the owner and gives it back. **After every call nothing is kept
    /// back**: what it sent to a client was let out in it.
    #[allow(clippy::expect_used, reason = "a test's harness: it fails loudly")]
    pub fn call<T>(&mut self, f: impl FnOnce(Execution<'a>) -> (Execution<'a>, T)) -> T {
        let r = self.call_kept(f);
        assert!(
            !self.look().keeps_back(),
            "a call left an item that was not let out"
        );
        r
    }

    /// The same for a call behind which tokens may wait for the caller to hand them out.
    #[allow(clippy::expect_used, reason = "a test's harness: it fails loudly")]
    pub fn call_kept<T>(&mut self, f: impl FnOnce(Execution<'a>) -> (Execution<'a>, T)) -> T {
        let (o, r) = f(self.owner.take().expect("the session was closed"));
        self.owner = Some(o);
        r
    }

    /// The clients' queue.
    pub fn ask(&self, r: Request) -> AnswerReader<u64> {
        self.front.ask(r, 0)
    }

    /// Lets one request in.
    ///
    /// # Errors
    /// It was not let in.
    pub fn admit(&mut self, r: Request) -> Result<Client, String> {
        let a = self.front.ask(r, 0);
        self.let_in(a)
    }

    /// Lets in the request that `a` answers, the next one of the queue.
    ///
    /// # Errors
    /// It was not let in.
    pub fn let_in(&mut self, mut a: AnswerReader<u64>) -> Result<Client, String> {
        let let_in = self.call(CheckedExecution::admit_waiting);
        let stream = a
            .take()
            .ok_or("no answer")?
            .map_err(|_| "the request was refused")?;
        let root = let_in.requests.first().ok_or("no root")?.root;
        let name = self
            .look()
            .request_of(root)
            .ok_or("the root names no request")?;
        Ok(Client {
            name,
            root,
            stream: Some(stream),
        })
    }

    /// Ends every stream.
    pub fn shutdown(&mut self) -> usize {
        self.call(|o| o.shutdown(RequestEndReason::Shutdown)).len()
    }

    /// Takes the devices down.
    ///
    /// # Errors
    /// They did not come to rest.
    pub fn close(mut self) -> Result<(), SessionFault> {
        self.owner
            .take()
            .map_or(Ok(()), |o| o.close().0.map(|_closed| ()))
    }
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

fn said<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> String {
    move |e| format!("{what}: {e:?}")
}

/// A path fault in words. It is needed since the fault holds the runner's refusal of a record,
/// which has no `Debug` form.
pub fn fault_name(f: &PathFault) -> (&'static str, Option<Says>) {
    use coral_runtime_runner::runner::record::InvocationRefused;
    match f {
        PathFault::Ended => ("ended", None),
        PathFault::OutOfTurn => ("out of turn", None),
        PathFault::Frame(_) => ("frame", None),
        PathFault::WorkListRefused => ("works", None),
        PathFault::LooseCollective { .. } => ("loose collective", None),
        PathFault::Numbers => ("numbers", None),
        PathFault::HostCacheSlot { .. } => ("far slot", None),
        PathFault::ReadLength { .. } => ("read: another length than the outbox's", None),
        PathFault::Observe { fault, .. } => ("observe", Some(told(fault))),
        PathFault::Submit { refused, .. } => match refused {
            InvocationRefused::Faulted(x) | InvocationRefused::NothingQueued(Some(x)) => {
                ("submit", Some(told(&x.fault)))
            }
            InvocationRefused::NothingQueued(None) => ("submit: nothing queued", None),
            InvocationRefused::OutOfSlots => ("submit: out of slots", None),
            InvocationRefused::WrongSlot(_) => ("submit: wrong slot", None),
            InvocationRefused::SlotLength(_) => ("submit: slot length", None),
        },
    }
}

/// The sizes of a path of depth `depth` over `small`'s plans.
///
/// # Errors
/// A size without a value.
pub fn sizes(small: &Small, depth: usize) -> Result<PathSizes, String> {
    let d = small.data();
    let (homes, of) = place_allocation_ranges(d).map_err(said("the homes"))?;
    let updates = |r: &PlanRole| matches!(r, PlanRole::Update { .. });
    let plans: Vec<usize> = (0..)
        .zip(&small.plans().plans)
        .filter(|(_, p)| updates(&p.role))
        .map(|(q, _)| q)
        .collect();
    let width = table_width(small)?;
    let pages = u32::try_from(PAGES).map_err(|e| e.to_string())?;
    let table = TableSizes {
        plans,
        page_count: pages,
        size: (TABLE_ROWS, width),
    };
    let caches = caches_of(d, &mut 0).map_err(said("the caches"))?.len();
    let store = StoreShape {
        units: pages,
        reserved_pages: 0,
        parts: 1,
        rows: TABLE_ROWS,
        width,
        cells: 16,
        table: Some(0),
        pass_rows: false,
    };
    Ok(PathSizes {
        side_by_side_tokens: 0,
        homes,
        allocation_homes: of,
        limit: 1 << 40,
        tables: vec![table],
        stores: (vec![store], vec![0; caches]),
        depth,
        host_cache: None,
    })
}

/// Why no session was opened, in words.
fn refused_name(e: &SessionRefused) -> String {
    match e {
        SessionRefused::Path(w) => format!("the path: {w:?}"),
        SessionRefused::Weights => "the weights".into(),
        SessionRefused::LoadReadsBack => "a load that reads back".into(),
        SessionRefused::Load(w) => format!("the load: {:?}", fault_name(w)),
        SessionRefused::Schema(why) => format!("the step schema: {why:?}"),
        SessionRefused::Window { plan, store } => {
            format!("plan {plan} and store {store} differ on whether old pages leave")
        }
        SessionRefused::RequestExceedsPlanRange {
            plan,
            store,
            max_request_tokens: places,
            most,
        } => {
            format!("a request of {places} rows, and plan {plan} speaks of {most} in store {store}")
        }
        SessionRefused::WindowElsewhere { store } => {
            format!("store {store} is not where the graph names it")
        }
        SessionRefused::WindowReads { store, back, reads } => {
            format!("store {store} keeps {back} steps, and the graph reads {reads:?}")
        }
        SessionRefused::WindowUnsaid { store, reads } => {
            format!("store {store} keeps all, and the graph reads its last {reads} steps")
        }
        SessionRefused::WindowsUnlike { first, store } => {
            format!("stores {first} and {store} keep other steps")
        }
        SessionRefused::WindowRoom { store, back, lacks } => {
            format!("store {store} has too few pages for {back} steps: {lacks:?}")
        }
        SessionRefused::StoresNotOpened => "a store of the library".into(),
        SessionRefused::OfferedUnitsMissing => "a store offers units and has none".into(),
        SessionRefused::MixedStores => "stores of both kinds".into(),
        SessionRefused::StoreManagedInFlight { submissions } => {
            format!("{submissions} submissions in flight, and a store has its own units")
        }
        SessionRefused::NoSparePlace { kind, live, places } => {
            format!("{kind} has {places} places for {live} live requests and one more")
        }
        SessionRefused::PlanLacksStore { plan, store } => {
            format!("plan {plan} lacks store {store}")
        }
        SessionRefused::NoRequestSlots => "no request slot".into(),
        SessionRefused::PlanHasSeveralStores { plan, stores } => {
            format!("plan {plan} has {stores} stores")
        }
        SessionRefused::RoundsLeaveSeveral { units } => {
            format!("{units} states a request, and an answer is written in rounds")
        }
        SessionRefused::RoundsNeedRequestSlots => {
            "a store that hands out its own units, and an answer is written in rounds".into()
        }
        SessionRefused::RoundsBesidePass { plan } => {
            format!("plan {plan} only proposes tokens, and an answer is written in rounds")
        }
        SessionRefused::PromptLeavesState { plan } => {
            format!(
                "plan {plan} leaves a state behind a prompt, and an answer is written in rounds"
            )
        }
        SessionRefused::RequestLeaf { plan, leaf, why } => {
            format!("plan {plan}, leaf {leaf} by the request: {why:?}")
        }
        SessionRefused::StoreRoom {
            kind,
            record,
            places,
        } => {
            format!("a store of {kind} for {places} requests, and records of {record}")
        }
        SessionRefused::NoStatePerStep { kind } => {
            format!("a store of {kind} with one state a request")
        }
        SessionRefused::StepInputForm => "the row's form".into(),
        SessionRefused::Filler(w) => format!("the filler: {w:?}"),
        SessionRefused::DepthOnSeveral => "a depth over the root's on several GPUs".into(),
        SessionRefused::FeedOnSeveral => "a word taken on the GPU, on several GPUs".into(),
        SessionRefused::Values(why) => format!("the values: {why:?}"),
    }
}

/// A refusal's name.
pub fn why(r: Result<impl Sized, CallErr>) -> Option<CallRefusal> {
    match r {
        Err(CallErr::Refused(w)) => Some(w),
        _ => None,
    }
}
