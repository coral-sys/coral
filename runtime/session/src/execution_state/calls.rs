//! **The calls of a running session**, as contracts: `<call>_right` of [`ExecutionState`] says what
//! each promises, once. The session's own functions and the calls of
//! [`checked_execution::CheckedExecution`] name it. The bodies are beside this file, by call:
//! `open`, `looks`, `slices`, `clients`, `submit`, `wait_for`, `deliver`.
//!
//! **What a call answers when it does not do its work** (`CallErr::right`). `Refused`: a reader
//! sees no difference from before the call. `Stopped`: the session has stopped, and what it had
//! logged stays. Where the session's own state decides a refusal, a function here gives the one
//! reason, in the order in which the calls test (`drop_step_refusal` and the others). The contract
//! says that the call is refused exactly then and with that reason. So no reason can be left out,
//! and none can be given in place of an earlier one.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "contracts and clauses: plain cargo strips what reads them"
    )
)]
use coral_runtime_execution::session::path::open::PathSizes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::TableSizes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::view::TableNotes;
use super::names::*;
#[cfg(verus_keep_ghost)]
use super::rooms;
use super::several::MultiGpuLimits;
#[cfg(verus_keep_ghost)]
use super::several::as_allowed;
use super::*;
use coral_runtime_execution::session::control::deliver::Readout;
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::SessionNumber;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::ChainStore;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    rows::reads_from_request_start, StepSchema, StoreId, StoreShape,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{asked_shapes, fed_rows, given, FedToken, LinkInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::u32_bytes;
use coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::u32s_bytes;
use coral_runtime_execution::session::control::{
    CallErr, StepsToLink, StepFact, StepHandle, CallRefusal,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::given_same;
use coral_runtime_execution::session::opened_rule::FillerRefusal;
use coral_runtime_execution::session::startup::VerifiedStartup;
use coral_runtime_execution::session::opened_plans::PlanOpened;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::StoreCells;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::kept_before::prev_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::{closed_or_fault, closes, same_devices};
use coral_runtime_execution::session::path::open::PathRefused;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_later_devices, lemma_later_parts};
use coral_runtime_execution::session::path::PathFault;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::collect::{collected_more, observed, swept};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::late::good_over;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::early::feeds_ready;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
use super::passes::PassLeft;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::kind_has_no_batched_request;
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_plan_verifier::verify::VerifiedDeployment;
use coral_runtime_plugin::plugin::host::HostSide;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::tokens_right;
use coral_runtime_plugin::plugin::backend::{FaultAt, HostKernelIn};
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::kept_leaves::LeafUnkept;
use coral_runtime_plugin::plugin::open::OpenedDevices;
use coral_runtime_plugin::plugin::step_rule::Deliveries;
use coral_runtime_plugin::plugin::End;
use coral_spec::serving::request::{ReqId, ReqInput};
use coral_spec::model::graph::StepId;
use vstd::resource::Loc;
pub use refusal::{StepSchemaRefused, SessionRefused};

mod refusal {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::*;

    verus! {

/// What of the step schema or its stores no engine can keep (`SessionRefused::Schema`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepSchemaRefused {
    /// The deployment has no decode program at this place.
    NoDecode {
        /// The place.
        at: u64,
    },
    /// There is more than one store, and the plans' facts about the caches cannot be read as
    /// facts about pages.
    Caches,
    /// The graph reads a value of another step, and the rule names no such edge, the window is
    /// past 32 bits, or the value is not kept by exactly one store.
    Read {
        /// The node that reads, by its place in the graph.
        node: usize,
        /// Which of its inputs.
        input: usize,
    },
    /// The rule goes on over an edge that the graph does not have.
    Edge {
        /// The edge.
        edge: u64,
    },
    /// One token of a request's input is too wide to count its bytes.
    RowWidth,
    /// The rule's links name a kind of auxiliary input whose places are not marked by a token,
    /// or by one past 32 bits.
    Places,
    /// The engine's own check of the graph with its stores refused.
    Engine {
        /// How many stores.
        stores: usize,
        /// How many reads across steps.
        reads: usize,
        /// How many kinds of value the steps read.
        kinds: usize,
    },
    /// A cache takes its pages from a store that has no block table, or whose table is another
    /// store's.
    Cache {
        /// The cache.
        cache: usize,
        /// The store.
        store: usize,
    },
    /// A plan's caches are not those of the stores that the graph reads: their number differs,
    /// or the cells of a page do.
    Cells {
        /// The plan.
        plan: usize,
        /// How many caches it has.
        cells: usize,
        /// How many stores the graph reads.
        stores: usize,
    },
    /// The options say how much is kept for more stores than there are.
    Backs {
        /// For how many stores they say it.
        said: usize,
        /// How many there are.
        stores: usize,
    },
    /// This store was said to keep only the last steps, and it has no block table, or its pages
    /// have no cells.
    NoTable {
        /// The store.
        store: usize,
    },
    /// The rule, or the request slots' states, had already been taken from verified startup.
    Taken,
    /// Later steps go on from a step over an edge that the graph does not have.
    Delivery {
        /// How many such edges the rule names.
        delivery_edge_count: usize,
    },
}

/// Why no session was opened. The devices were taken down each time; [`SessionCreation`] has
/// how that went.
pub enum SessionRefused {
    /// The plans do not fit the sizes, the devices or their memory: the path says which.
    Path(PathRefused),
    /// The load record.
    Load(PathFault),
    /// The files do not have a weight of the load plan.
    Weights,
    /// The load record brings something back, which nobody reads. The path refuses such a plan by
    /// name before it asks a device (`PathRefused::LoadReads`), so this comes only if a finished
    /// load leaves an outbox against its plan.
    LoadReadsBack,
    /// The step schema or its stores: no engine can keep them.
    Schema(StepSchemaRefused),
    /// The graph reads this store of pages a window back, so its old pages leave, and the plan's
    /// block has no word that says from which page on it lists a request; or the reverse. A request
    /// would end at the first record whose pages had left.
    Window {
        /// The plan.
        plan: usize,
        /// The store, by its place among the stores of pages.
        store: usize,
    },
    /// A request may have more tokens than this plan's facts speak of, for a store of pages
    /// whose old ones leave (`plan_covers_request_length`). The request would be refused in the
    /// middle of its answer.
    RequestExceedsPlanRange {
        /// The plan.
        plan: usize,
        /// The store, by its place among the stores of pages.
        store: usize,
        /// The most tokens of a request.
        max_request_tokens: u64,
        /// The most tokens that the plan speaks of.
        most: u64,
    },
    /// This store of pages was said to keep only the last steps of a request
    /// (`SessionOptions::retained_steps_by_store`), but its block table is not at the place where
    /// the graph's reads name the store. Either no step reads it across steps, or the tables are in
    /// another order.
    WindowElsewhere {
        /// The store.
        store: usize,
    },
    /// The graph reads this store of pages farther back than it was said to keep.
    WindowReads {
        /// The store.
        store: usize,
        /// How many of a request's last steps it was said to keep.
        back: u32,
        /// How far back the graph reads it. `None`: to the first step.
        reads: Option<u32>,
    },
    /// This store of pages was said to keep every page of a request, but the graph reads only
    /// the last steps of it, so its old pages could leave.
    WindowUnsaid {
        /// The store.
        store: usize,
        /// How far back the graph reads it.
        reads: u32,
    },
    /// Two stores whose old pages leave keep different numbers of steps, or have pages of
    /// different sizes. A record names one number of pages that left, for all such stores.
    WindowsUnlike {
        /// The first of them.
        first: usize,
        /// One that differs from it.
        store: usize,
    },
    /// This store of pages, whose old ones leave, has too little room for the steps that it was
    /// said to keep.
    WindowRoom {
        /// The store.
        store: usize,
        /// How many of a request's last steps it was said to keep.
        back: u32,
        /// What has too little room: the store for one request, or a row of the block table for
        /// the steps of a record.
        lacks: super::rooms::Unfit,
    },
    /// A store of a kind that the library brings itself could not be opened: the plans disagree
    /// about its size, or it has room for no request.
    StoresNotOpened,
    /// A store of the library offers its units to the request slots, and has none
    /// (`RequestStore::unit_total`). No request could keep anything there.
    OfferedUnitsMissing,
    /// The session was asked for with no request slot. Every request needs one: what a request
    /// keeps belongs to its request slot.
    NoRequestSlots,
    /// Some of the library's own stores give out their units themselves, and another one offers its
    /// units to the request slots. A session takes stores of one kind.
    MixedStores,
    /// A store of the library hands out its own units, and the session was asked for with more than
    /// one submission in flight. Two at a time over such a store have not been run yet.
    StoreManagedInFlight {
        /// The submissions that were asked for.
        submissions: usize,
    },
    /// A store of the library hands out its own units, and has no place beside those of the live
    /// requests. A preempted request goes on under a new number, which needs a place before the old
    /// one comes back, so nobody could be preempted.
    NoSparePlace {
        /// The id of the store's kind.
        kind: &'static str,
        /// The most live requests.
        live: u64,
        /// The requests that the store holds.
        places: u64,
    },
    /// This plan runs steps and does not have a store that another plan has. No later record of its
    /// requests would find there the step that it goes on from.
    PlanLacksStore {
        /// The plan.
        plan: usize,
        /// The store, by its number in the library's list of its own kinds.
        store: usize,
    },
    /// This plan runs steps and has more than one store. The request slots have words for one store
    /// of a plan, and the check of a record knows one number of units.
    PlanHasSeveralStores {
        /// The plan.
        plan: usize,
        /// How many stores it has.
        stores: usize,
    },
    /// The answers of the rule are blocks that rounds write, and a plan keeps several states a
    /// request. A round goes on from the one round before it, so a request has one state.
    RoundsLeaveSeveral {
        /// The most states that a plan keeps for a request.
        units: usize,
    },
    /// The answers of the rule are blocks that rounds write, and the library's store hands out its
    /// units itself. Such a store follows the pages' chain, where a round is not behind the one
    /// before it. Only the request slots know a request's last round.
    RoundsNeedRequestSlots,
    /// The answers of the rule are blocks that rounds write, and this plan only proposes tokens. A
    /// proposed token stands behind the last one of an answer, and a round has none there.
    RoundsBesidePass {
        /// The plan.
        plan: usize,
    },
    /// The answers of the rule are blocks that rounds write, and this plan leaves a state behind a
    /// request's prompt. The first round goes on from no state, so the request would never go on.
    PromptLeavesState {
        /// The plan.
        plan: usize,
    },
    /// One record of the plans holds more requests than a store of a kind that the library
    /// brings itself. Some of them would wait for a place in the store although the batcher
    /// counts on them.
    StoreRoom {
        /// The id of the store's kind.
        kind: &'static str,
        /// The requests that the largest record holds.
        record: u64,
        /// Those that the store holds.
        places: u64,
    },
    /// A record of the rule may add several steps to a request, but no plan keeps a state after
    /// each of them in a store of a kind that the library brings itself
    /// (`StoresWithHistories::first_narrow`). After a rejected proposed token no later record
    /// would find the state that it goes on from.
    NoStatePerStep {
        /// The id of the store's kind.
        kind: &'static str,
    },
    /// This batch plan reads a leaf whose value the rule gives by the request, and that value
    /// cannot be kept from the request's admission on (`take_leaf`). Every record of the plan
    /// would be refused.
    RequestLeaf {
        /// The plan.
        plan: usize,
        /// The leaf's node in the graph.
        leaf: u64,
        /// Why it cannot.
        why: LeafUnkept,
    },
    /// The rule takes auxiliary inputs of requests, and the session could not serve them.
    Values(super::values::ValuesRefused),
    /// One token of a request's input is not an integer.
    StepInputForm,
    /// The filler that a step's input leaf holds while only the GPU has its token is unusable:
    /// it is a token of the rule, or its two readers read it as two different numbers.
    Filler(FillerRefusal),
    /// More submissions may be in flight, on more than one GPU, than the root allows
    /// (`several::as_allowed`).
    DepthOnSeveral,
    /// The rule's steps may take their token on the GPU, on more than one GPU, and the root
    /// does not allow that.
    FeedOnSeveral,
}

} // verus!
}

verus! {

/// What a session is opened with beside the deployment and its devices.
pub struct SessionOptions {
    /// The number that its names carry. No other session of the process has it.
    pub session: SessionNumber,
    /// The number format of one token of a request's input. Only integers are served.
    pub codec: TensorCodec,
    /// The most steps a request may have, its input tokens counted.
    pub max_request_tokens: u64,
    /// The most live requests.
    pub live: usize,
    /// The most outputs that a client may leave unread.
    pub queue: usize,
    /// What the plans do not say of the path's memory, and how many submissions may be in flight at
    /// once.
    pub sizes: PathSizes,
    /// Mixed into the seeds drawn for requests that give none.
    pub salt: u64,
    /// How many request slots share the pages of the stores. With 0 the session is refused
    /// (`SessionRefused::NoRequestSlots`).
    pub request_slots: usize,
    /// What the checked root allows on more than one GPU.
    pub multi_gpu_limits: MultiGpuLimits,
    /// For each store, how many of a request's last steps it was said to keep: its older pages may
    /// leave. `None`: it was said to keep all of them until the request ends. For a store after the
    /// end of the list nothing was said, and nothing is checked.
    pub retained_steps_by_store: Vec<Option<u32>>,
    /// How many auxiliary inputs of requests are remembered after their requests ended
    /// (`ValueNumbers::new`).
    pub remembered_aux_inputs: usize,
}

/// The sizes of a block table: its rows, the entries of a row, and the pages of the pool that its
/// words name.
pub ghost struct TableNumbers {
    /// Its rows.
    pub rows: int,
    /// The entries of a row.
    pub entries: int,
    /// The pages that its words may name.
    pub pool: int,
}

/// The table sizes that the options ask for.
// verus-lint: allow(no-new-open-spec): one map, which the serving side compares its config with
pub open spec fn numbers_asked(ts: Seq<TableSizes>) -> Seq<TableNumbers> {
    ts.map_values(
        |t: TableSizes|
            TableNumbers {
                rows: t.size.0 as int,
                entries: t.size.1 as int,
                pool: t.page_count as int,
            },
    )
}

/// The table sizes that a path has.
// verus-lint: allow(no-new-open-spec): one map
pub open spec fn numbers_kept(ts: Seq<TableNotes>) -> Seq<TableNumbers> {
    ts.map_values(
        |t: TableNotes| TableNumbers { rows: t.shape.0, entries: t.shape.1, pool: t.page_count },
    )
}

/// **With which options a session runs**, each by the name that [`SessionOptions`] has for it. No
/// call changes one (`ExecutionState::lemma_grew`). `ExecutionState::settings` says which options
/// are not here.
pub ghost struct SessionSettings {
    /// The number that its names carry.
    pub session: u64,
    /// The number format of one token of a request's input.
    pub codec: TensorCodec,
    /// The most steps a request may have.
    pub places: u64,
    /// The most live requests.
    pub live: usize,
    /// The most outputs that a client may leave unread.
    pub queue: usize,
    /// Mixed into the seeds drawn for requests that give none.
    pub salt: u64,
    /// How many submissions may be in flight at once.
    pub depth: nat,
    /// The most bytes of host memory that may be pinned, the places in the host cache included.
    pub host_limit: nat,
    /// The block tables, in the order in which the stores name them. Empty: the deployment has
    /// none.
    pub tables: Seq<TableNumbers>,
    /// For each store of the engine its units and the cells of one unit, and for each kept cache of
    /// the plans the store that its pages come from.
    pub stores: (Seq<(nat, nat)>, Seq<int>),
}

impl SessionOptions {
    /// The settings that these options ask for.
    // verus-lint: allow(no-new-open-spec): the serving side compares its config with each field
    pub open spec fn asked(self) -> SessionSettings {
        SessionSettings {
            session: self.session.value(),
            codec: self.codec,
            places: self.max_request_tokens,
            live: self.live,
            queue: self.queue,
            salt: self.salt,
            depth: self.sizes.depth as nat,
            host_limit: self.sizes.limit as nat,
            tables: numbers_asked(self.sizes.tables@),
            stores: (
                asked_shapes(self.sizes.stores.0@),
                self.sizes.stores.1@.map_values(|s: usize| s as int),
            ),
        }
    }
}

impl RequestEndReason {
    /// How the request's stream ends.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn end(self) -> End {
        match self {
            RequestEndReason::Cancelled => End::Cancelled,
            RequestEndReason::Shutdown => End::Shutdown,
            RequestEndReason::Unserved => End::Unserved,
        }
    }

    /// **No reason that a caller gives says that the request was served, or that the session
    /// faulted.** Each reason has its own end.
    pub proof fn lemma_end(self)
        ensures
            !(self.end() is Done) && !(self.end() is Fault),
            self is Cancelled ==> self.end() is Cancelled,
            self is Shutdown ==> self.end() is Shutdown,
            self is Unserved ==> self.end() is Unserved,
    {
    }
}

/// What `open` answers: the session and the clients' end of its queue.
pub type SessionCreation<S, W> = Result<
    (S, SubmissionSender<W>),
    (SessionRefused, Result<Closed, FaultAt>),
>;

/// What `close` answers: `Err` when the devices did not come to rest. For the proof it also gives
/// the last state before the devices went, and the claim is about that state. `close_right` says
/// whose devices the `Closed` is of.
pub type CloseAnswer<S> = (Result<Closed, SessionFault>, Ghost<S>);

/// Batch index `batch_index` is past those of plan `po`: a plan of one request has one, and another
/// has as many as its cell tables. Tested before any work as large as the batch, since the caller
/// gives the number. It looks at the first store's tables; the record check compares every store's.
/// A batch plan without cell tables gives no limit here; the record check refuses there.
pub(crate) open spec fn batch_index_out_of_range<U>(po: PlanOpened<U>, batch_index: u32) -> bool {
    if po.spec_plan_invocation_kind() is TakesInput || po.spec_plan_invocation_kind() is RunsStep {
        batch_index >= 1
    } else {
        po.spec_table_places().cells@.len() > 0 && batch_index
            >= po.spec_table_places().cells@[0].at.requests
    }
}

/// No name occurs twice in `ids`.
// verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
pub open(super) spec fn names_apart(ids: Seq<HostOutputName>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < ids.len() ==> (#[trigger] ids[i]).number != (#[trigger] ids[j]).number
}

/// What a contract reads of an output that waits for its delivery.
pub ghost struct UndeliveredOutput {
    /// Its request.
    pub req: ReqId,
    /// The record that ran its step.
    pub record: nat,
    /// Which of the record's outputs it is, in batch order.
    pub place: nat,
}

/// The token `g` alone, as an output of one integer.
// verus-lint: allow(no-new-open-spec): one tensor, which a call's promise names
pub open spec fn single_token(g: u32) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: seq![1],
        bytes: u32s_bytes(seq![g]),
    }
}

/// The places `next` in the list `ids` are those of the outputs `numbers`, in the same order.
// verus-lint: allow(no-new-open-spec): what a delivery's answer means, read as stated by its body and its callers
pub open spec fn indices_name_outputs(
    next: Seq<u32>,
    ids: Seq<HostOutputName>,
    numbers: Seq<u64>,
) -> bool {
    &&& next.len() == numbers.len()
    &&& forall|i: int|
        0 <= i < next.len() ==> (#[trigger] next[i]) < ids.len() && ids[next[i] as int].number
            == numbers[i]
}

/// `x` describes chain store `c` of the engine: its cells, the units that a request can have, and
/// the most units that a row of its block table lists.
// verus-lint: allow(no-new-open-spec): five equations
pub open spec fn describes_chain_store(c: ChainStore, x: StoreRoom) -> bool {
    x.store == c.store.0 && x.cells == c.size && x.units == given(
        c.units as int,
        c.reserved_pages as int,
    ) && x.window == c.window && (c.width <= u32::MAX ==> x.width == c.width)
}

/// `x` describes one of the engine's stores.
// verus-lint: allow(no-new-open-spec): the store that a told one is
pub open spec fn is_engine_store(s: Seq<ChainStore>, x: StoreRoom) -> bool {
    exists|e: int| 0 <= e < s.len() && describes_chain_store(#[trigger] s[e], x)
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    // ------------------------------------------------------------ What a contract reads
    /// The verified startup.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn startup(&self) -> VerifiedStartup<'a, L, R, F, B, K> {
        self.path.startup()
    }

    /// Its devices' handles, in the order of the deployment's table.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn devices(&self) -> Seq<B> {
        self.path.view().sides.devices()
    }

    /// **The communicator tokens that the session holds are its own GPUs'**, one for each
    /// communicator that a GPU joined and no other. Such a token is only for ending a communicator;
    /// no launch takes one. The release claim names no backend's type, so this stands beside it.
    // verus-lint: allow(no-new-open-spec): one fact of the session's state, which the last sentence of the claim is written in
    pub open(super) spec fn tokens_held(&self) -> bool {
        tokens_right::<B>(self.path.view().comms, self.devices())
    }

    /// Its host rows, with what each logged and did.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the last sentence of the claim is written in
    pub open(super) spec fn host_rows(&self) -> Seq<HostSide> {
        self.path.view().sides.hosts()
    }

    /// **What a caller may take from `grew`**, which only this crate can open: the session is the
    /// same one, no answer is gone, and a session that stopped stays stopped for the same reason.
    pub proof fn lemma_grew(&self, old: &Self)
        requires
            self.grew(old),
        ensures
            self.startup() == old.startup() && self.number() == old.number() && self.settings()
                == old.settings(),
            same_devices(old.devices(), self.devices()),
            old.history().is_prefix_of(self.history()),
            !old.running() ==> self.stopped_for() == old.stopped_for(),
            self.clients_at() == old.clients_at(),
            forall|q: ReqId| #[trigger]
                old.submitted().contains_key(q) ==> self.submitted().contains_key(q)
                    && self.submitted()[q] == old.submitted()[q],
    {
        Emitter::lemma_extends_admitted(&old.delivery.emitter(), &self.delivery.emitter());
        lemma_later_devices(old.path.view(), self.path.view());
        Emitter::lemma_extends_next(&old.delivery.emitter(), &self.delivery.emitter());
        lemma_later_parts(old.path.view(), self.path.view());
        assert(numbers_kept(self.path.view().tables) =~= numbers_kept(old.path.view().tables));
    }

    /// **With which options it runs** (`SessionOptions::asked`), read off what holds them: the
    /// emitter, the step schema and the path. Not here, since no clause of the session says them in
    /// the words of the options: the sizes of the GPUs' homes and the home of each allocation; the
    /// plans of the block table's records; and of each store how many holders its table has and how
    /// many units one lists (`StoreShape::{rows, width}`).
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn settings(&self) -> SessionSettings {
        let (e, p) = (self.delivery.emitter(), self.path.view());
        SessionSettings {
            session: self.session_num,
            codec: self.handle.steps().schema().input_form.codec,
            places: e.limit(),
            live: e.numbers().max_live_requests,
            queue: e.numbers().queue_capacity,
            salt: e.numbers().salt,
            depth: p.depth,
            host_limit: p.sides.arena().limit(),
            tables: numbers_kept(p.tables),
            stores: (asked_shapes(p.stores.0), p.stores.1),
        }
    }

    /// The bytes of host memory that it pinned, for its slots and its places in the host cache.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn pinned(&self) -> nat {
        self.path.view().sides.arena().pinned()
    }

    /// **It pinned no more than the limit that it was opened with**: by `settings`, that of the
    /// options that `open` was given.
    pub proof fn lemma_pinned(&self)
        requires
            self.holds(),
        ensures
            self.pinned() <= self.settings().host_limit,
    {
        reveal(ExecutionState::state_holds);
        lemma_state(self.path.view(), self.path.startup().served().d());
        self.path.view().sides.arena().lemma_pinned();
    }

    /// **The settings are what the other contracts speak of**, for a reader outside this crate.
    pub proof fn lemma_settings(&self)
        ensures
            self.settings().session == self.number() && self.settings().places
                == self.spec_max_request_steps(),
            self.settings().codec == self.engine().steps().schema().input_form.codec,
    {
    }

    /// **What a call other than a delivery does to the clients**, for a reader outside this crate:
    /// none was given anything, let in or ended.
    pub proof fn lemma_clients_kept(&self, old: &Self)
        requires
            self.same_clients(old) || self.only_engine(old) || self.unchanged(old) || exists|
                gone: ISet<u64>,
            | #[trigger]
                self.unchanged_but(old, gone),
        ensures
            self.history() == old.history() && self.submitted() == old.submitted(),
            forall|q: ReqId| #[trigger] self.live(q) == old.live(q),
    {
        if !self.same_clients(old) && !self.only_engine(old) {
            // A refused call admitted nobody, and what each request asked for is kept with its
            // admission.
            Emitter::lemma_submitted_same(&old.delivery.emitter(), &self.delivery.emitter());
        }
    }

    /// The number that this session's names carry.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn number(&self) -> u64 {
        self.session_num
    }

    /// The session has not stopped.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn running(&self) -> bool {
        self.fault is None
    }

    /// Why the session stopped.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn stopped_for(&self) -> Option<SessionFault> {
        self.fault
    }

    /// The engine's part.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn engine(&self) -> EngineHandle<L::Ops, R> {
        self.handle
    }

    /// What the clients got, in order.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn history(&self) -> Deliveries<R::ReqState> {
        self.delivery.history()
    }

    /// Every request ever admitted, with what it asked for.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn submitted(&self) -> Map<ReqId, ReqInput> {
        self.delivery.emitter().submitted()
    }

    /// The identity of the emitter that makes the clients' streams. A stream names it
    /// (`Stream::ident`), and so does the clients' end of the queue.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn clients_at(&self) -> Loc {
        self.delivery.emitter().emitter_id()
    }

    /// The clients' end of this session's queue names the same maker as its streams, for a reader
    /// outside this crate.
    pub proof fn lemma_served_by(&self, f: SubmissionSender<W>)
        requires
            self.served_by(f),
        ensures
            f.session() == self.clients_at(),
    {
    }

    /// Request `q` is served.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn live(&self, q: ReqId) -> bool {
        self.delivery.emitter().request_is_served(q)
    }

    /// The last `poll` or `wait_for` that returned `Ok` dropped the output that `p` names, because
    /// its request was over, and found no fault in it.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn good_late(&self, p: PendingOutputName) -> bool {
        p.session == self.session_num && self.late@.contains((p.record, p.index))
    }

    /// The output `n` waits, and it is the token `w`: its four bytes, the lowest first, followed by
    /// four zero bytes where the graph's tokens have 64 bits.
    pub(super) open(super) spec fn undelivered_output_is_token(
        &self,
        n: HostOutputName,
        w: u32,
    ) -> bool {
        self.waiting(n) is Some && (self.reads.output(n.number) matches Some(x) && (x.out@.bytes
            == u32_bytes(w) || x.out@.bytes == u32_bytes(w) + seq![0u8, 0u8, 0u8, 0u8]))
    }

    /// **The client of the run that `root` begins has an output**: one on its way, one that came
    /// back and waits, or a delivered one that its steps go on from.
    #[verifier::opaque]
    pub open(super) spec fn has_output(&self, root: StepName) -> bool {
        self.step(root) matches Some(f) && (self.reads.waits().count(self.client(f.req)) > 0
            || self.handle.stands_on_a_step(self.client(f.req)))
    }

    /// The output `n` waits, and the step rule may keep it.
    pub(super) open(super) spec fn valid_waits(&self, n: HostOutputName) -> bool {
        self.waiting(n) is Some && (self.reads.output(n.number) matches Some(x)
            && self.path.startup().step_rule().valid_set().contains(x.out@))
    }

    /// The output that `p` names still waits, though its request is over, and the step rule may
    /// keep it.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn good_waits(&self, p: PendingOutputName) -> bool {
        p.session == self.session_num && good_over(
            self.reads,
            |q: ReqId| self.live(q),
            self.path.startup().step_rule().valid_set(),
            p.record,
            p.index,
        )
    }

    /// The outputs that were dropped are good ones of `mid`, whose requests are over.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub(super) open(super) spec fn late_of(&self, mid: Readouts) -> bool {
        forall|i: int|
            0 <= i < self.late@.len() ==> good_over(
                mid,
                |q: ReqId| self.live(q),
                self.path.startup().step_rule().valid_set(),
                (#[trigger] self.late@[i]).0,
                self.late@[i].1,
            )
    }

    /// How request `q` ended.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn end_of(&self, q: ReqId) -> Option<End> {
        self.delivery.emitter().end_of(q)
    }

    /// The most steps a request may have.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn spec_max_request_steps(&self) -> u64 {
        self.delivery.emitter().limit()
    }

    /// The number of the first record that was not collected.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn collected(&self) -> nat {
        self.reads.collected()
    }

    /// The number that the next noted record gets.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn next_record(&self) -> nat {
        self.reads.next_record()
    }

    /// How many submissions are in flight.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn in_flight(&self) -> nat {
        self.path.view().in_flight.len()
    }

    /// The live step that `n` names. A name of another session names none.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn step(&self, n: StepName) -> Option<StepFact> {
        if n.session == self.session_num && exists|t: StepHandle| #[trigger]
            t.place() == (n.slot as nat, n.generation) {
            self.handle.steps().fact(
                choose|t: StepHandle| #[trigger] t.place() == (n.slot as nat, n.generation),
            )
        } else {
            None
        }
    }

    /// The output that `n` names, from its `readback` until its delivery.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn waiting(&self, n: HostOutputName) -> Option<UndeliveredOutput> {
        if n.session == self.session_num && self.reads.given(n.number) {
            match self.reads.output(n.number) {
                Some(x) => Some(
                    UndeliveredOutput {
                        req: x.note.req,
                        record: x.invocation.0 as nat,
                        place: self.reads.notes()[x.note.step as nat].place,
                    },
                ),
                None => None,
            }
        } else {
            None
        }
    }

    /// The number of the output that `p` names, as long as no caller has asked for it.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn named(&self, p: PendingOutputName) -> Option<u64> {
        if p.session == self.session_num {
            self.reads.number_at_place(p.record, p.index as nat)
        } else {
            None
        }
    }

    /// The policy holds the step that `n` names.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn step_claimed(&self, n: StepName) -> bool {
        &&& exists|t: StepHandle| #[trigger] t.place() == (n.slot as nat, n.generation)
        &&& self.handle.steps().is_claimed(
            choose|t: StepHandle| #[trigger] t.place() == (n.slot as nat, n.generation),
        )
    }

    /// Front `f` is the clients' end of this session's queue.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn served_by(&self, f: SubmissionSender<W>) -> bool {
        f.serves() == self.intake.serves() && f.session() == self.delivery.emitter().emitter_id()
            && f.gate() == self.intake.gate()
    }

    // ------------------------------------------------------------ What a row feeds
    /// **The steps whose outputs the GPU holds at the moment**, in the order of their entries: the
    /// picks of the last record whose plan writes them.
    pub(crate) open(super) spec fn kept_now(&self) -> Seq<StepId> {
        prev_in(
            self.kinds@,
            self.path.view().lists.2,
            self.path.view().opened.0.spec_plans(),
            self.kinds@.len() as int,
        )
    }

    /// Plan `plan` has a feed table: its records can say which batch token is one that only the GPU
    /// has.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn takes_unread(&self, plan: u32) -> bool {
        self.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is Some
    }

    /// The GPU holds the output of the step that `parent` names.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn left_on_gpu(&self, parent: StepName) -> bool {
        self.step(parent) matches Some(f) && f.step matches Some(s) && self.kept_now().contains(s)
    }

    /// Link `l` is what the batched request `x` says: the steps that it names, and for one that
    /// feeds an output, tokens that the host has.
    pub(crate) open(super) spec fn links_as(
        &self,
        x: NamedBatchedRequest,
        l: StepsToLink<'_>,
    ) -> bool {
        &&& l.parents@.len() == x.parents@.len() && l.marks@ == x.marks@
        &&& forall|k: int|
            0 <= k < x.parents@.len() ==> (#[trigger] l.parents@[k]).0 == x.parents@[k].0
                && l.parents@[k].1@.len() == 1 && l.parents@[k].1@[0].place() == (
                x.parents@[k].1.slot as nat,
                x.parents@[k].1.generation,
            )
        &&& match x.take {
            InputSource::Input { root, lo, hi } => l.take matches LinkInputs::Input {
                root: t,
                lo: a,
                hi: b,
            } && t.place() == (root.slot as nat, root.generation) && a == lo && b == hi,
            InputSource::Delivered { root, lo, hi } => l.take matches LinkInputs::Delivered {
                root: t,
                lo: a,
                hi: b,
            } && t.place() == (root.slot as nat, root.generation) && a == lo && b == hi,
            InputSource::Fed { readout, lo, hi } => lo <= hi && (l.take matches LinkInputs::Fed {
                token_count: tokens,
                token_id: FedToken::Known(_),
            } && tokens == hi - lo + x.proposed_tokens@.len()),
            InputSource::FromStep { parent } => l.take matches LinkInputs::Fed {
                token_count: tokens,
                token_id: FedToken::FromStep(n),
            } && tokens == 1 && (self.step(parent) matches Some(f) && f.step == Some(
                StepId(n as nat),
            )),
            InputSource::Parent => l.take is Parent,
        }
    }

    /// The output with number `n`, of step `s`, is one that request `q` may go on from after a
    /// delivery.
    pub(crate) open(super) spec fn gave_at(&self, q: ReqId, n: u64, s: StepId) -> bool {
        self.gave@.contains_key(q.0) && exists|i: int|
            0 <= i < self.gave@[q.0]@.len() && #[trigger] self.gave@[q.0]@[i] == (n, s.0 as usize)
    }

    /// The outputs that request `q` may go on from, by their numbers.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn gave_numbers(&self, q: ReqId) -> Seq<u64> {
        if self.gave@.contains_key(q.0) {
            self.gave@[q.0]@.map_values(|x: (u64, usize)| x.0)
        } else {
            Seq::empty()
        }
    }

    /// The input tokens that link `l` feeds have the words of the output `out`, from its row `lo`
    /// on, and the last ones are the tokens `proposed_tokens`, one each.
    pub(crate) open(super) spec fn feeds_tokens(
        &self,
        l: StepsToLink<'_>,
        out: TensorDataV,
        lo: int,
        proposed_tokens: Seq<u32>,
    ) -> bool {
        let input_tokens = fed_rows(self.handle.steps().schema().input_form, l.take);
        let n = input_tokens.len() - proposed_tokens.len();
        &&& 0 <= n && lo + n <= out.rows()
        &&& forall|j: int|
            0 <= j < n ==> (#[trigger] input_tokens[j]).words() == out.row(lo + j).words()
        &&& forall|k: int|
            0 <= k < proposed_tokens.len() ==> input_tokens[n + k].words() == seq![
                (#[trigger] proposed_tokens[k]) as int,
            ]
    }

    /// Each of the proposed tokens `proposed_tokens` is a token of the decode rule.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub(crate) open(super) spec fn valid_token_ids(&self, proposed_tokens: Seq<u32>) -> bool {
        forall|k: int|
            0 <= k < proposed_tokens.len() ==> self.startup().step_rule().valid_set().contains(
                single_token(#[trigger] proposed_tokens[k]),
            )
    }

    /// **No output of the request of step `t` waits for its verdict**, under a rule that judges
    /// several steps at once: none is in flight, and none came back that was not delivered. The
    /// delivery is the verdict. So no record is sent while proposed tokens of the request are not
    /// judged.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub(crate) open(super) spec fn no_unjudged_outputs(&self, t: StepHandle) -> bool {
        self.handle.rule().width() > 1 ==> (self.handle.steps().fact(t) matches Some(f)
            && self.reads.waits().count(self.handle.outputs().client(f.req)) == 0)
    }

    /// **The batched request `x` feeds the output that it names, and may**: a delivered one at its
    /// chain parent (`EngineHandle::feed_ok`), or one that is back and not delivered yet
    /// (`feeds_ready`). An output of a step or request other than the chain parent's is neither.
    /// The tokens that go in are rows `lo..hi` of that output, in whatever number format the input
    /// has, and then the proposed tokens, one by one, each a token of the rule. Proposed tokens may
    /// follow only a single row of an output, and under a rule that judges several steps no other
    /// output of the request waits (`no_unjudged_outputs`).
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn feeds(&self, x: NamedBatchedRequest) -> bool {
        x.take matches InputSource::Fed { readout, lo, hi } && readout.session == self.session_num
            && (self.handle.rule().width() == 1 ==> lo == 0 && hi == 1 && x.proposed_tokens@.len()
            == 0) && (x.proposed_tokens@.len() > 0 ==> hi == lo + 1) && self.valid_token_ids(
            x.proposed_tokens@,
        ) && exists|l: StepsToLink<'_>|
            {
                &&& #[trigger] self.links_as(x, l)
                &&& self.no_unjudged_outputs(
                    *l.parents@[self.handle.steps().schema().chain as int].1@[0],
                )
                &&& match self.reads.output(readout.number) {
                    Some(o) => self.reads.given(readout.number) && feeds_ready(self.handle, l, o)
                        && self.feeds_tokens(l, o.out@, lo as int, x.proposed_tokens@),
                    None => self.handle.feed_ok(l) && (self.handle.steps().fact(
                        l.parent(self.handle.steps().schema().chain as int),
                    ) matches Some(f) && f.step matches Some(s) && self.gave_at(
                        self.handle.outputs().client(f.req),
                        readout.number,
                        s,
                    )) && (self.handle.output(
                        l.parent(self.handle.steps().schema().chain as int),
                    ) matches Some(o) && self.feeds_tokens(l, o, lo as int, x.proposed_tokens@)),
                }
            }
    }

    /// **The batched request `x` takes a token that only the GPU has, and may**: the output of its
    /// own chain parent, which the GPU holds, for a step that the rule still allows
    /// (`EngineHandle::gpu_feed_ok`). An output of another step or request does not qualify.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn feeds_unread(&self, x: NamedBatchedRequest) -> bool {
        x.take matches InputSource::FromStep { parent } && self.left_on_gpu(parent) && exists|
            l: StepsToLink<'_>,
        | #[trigger]
            self.links_as(x, l) && self.handle.gpu_feed_ok(l)
    }

    // ------------------------------------------------------------ Why a call is refused
    /// The first reason for refusing any call that names a thing: the session has stopped, or the
    /// name is another session's.
    // verus-lint: allow(no-new-open-spec): the one reason of a refusal, which the call's body gives and its contract states
    pub open(super) spec fn common_refusal(&self, session: u64) -> Option<CallRefusal> {
        if !self.running() {
            Some(CallRefusal::Faulted)
        } else if session != self.session_num {
            Some(CallRefusal::OtherSession)
        } else {
            None
        }
    }

    /// Why a step is not dropped. A live step is refused only if the policy holds it.
    // verus-lint: allow(no-new-open-spec): the one reason of a refusal, which the call's body gives and its contract states
    pub open(super) spec fn drop_step_refusal(&self, n: StepName) -> Option<CallRefusal> {
        match self.common_refusal(n.session) {
            Some(why) => Some(why),
            None => if self.step(n) is None {
                Some(CallRefusal::NotLive)
            } else if self.step_claimed(n) {
                Some(CallRefusal::StepClaimed)
            } else {
                None
            },
        }
    }

    /// Why an output is not given a name.
    // verus-lint: allow(no-new-open-spec): the one reason of a refusal, which the call's body gives and its contract states
    pub open(super) spec fn readback_refusal(&self, p: PendingOutputName) -> Option<CallRefusal> {
        match self.common_refusal(p.session) {
            Some(why) => Some(why),
            None => if p.record >= self.reads.next_record() {
                Some(CallRefusal::NotLive)
            } else if p.record >= self.reads.collected() {
                Some(CallRefusal::NotCompleted)
            } else if self.named(p) is None {
                Some(CallRefusal::NotLive)
            } else {
                None
            },
        }
    }

    /// Some name of `ids` is another session's.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn other_ids(&self, ids: Seq<HostOutputName>) -> bool {
        exists|i: int| 0 <= i < ids.len() && (#[trigger] ids[i]).session != self.session_num
    }

    /// Why the outputs `ids` are not delivered to `q`, as far as their names say. The checks of the
    /// step rule and of the request's steps come after. Under a rule that judges several steps at
    /// once all outputs of a record come together (`BadBinding`): the rule decides over all of them
    /// which stay, so after a part of them the rest could not be judged.
    // verus-lint: allow(no-new-open-spec): the one reason of a refusal, which the call's body gives and its contract states
    pub open(super) spec fn deliver_refusal(&self, q: ReqName, ids: Seq<HostOutputName>) -> Option<
        CallRefusal,
    > {
        if !self.running() {
            Some(CallRefusal::Faulted)
        } else if q.session != self.session_num || self.other_ids(ids) {
            Some(CallRefusal::OtherSession)
        } else if !names_apart(ids) {
            Some(CallRefusal::OutputNamedTwice)
        } else if exists|i: int| 0 <= i < ids.len() && self.waiting(#[trigger] ids[i]) is None {
            Some(CallRefusal::NotLive)
        } else if ids.len() == 0 {
            Some(CallRefusal::Empty)
        } else if exists|i: int|
            0 <= i < ids.len() && (self.waiting(#[trigger] ids[i])->0.req != ReqId(q.number)
                || self.waiting(ids[i])->0.record != self.waiting(ids[0])->0.record) {
            Some(CallRefusal::MixedOutputs)
        } else if self.handle.rule().width() > 1 && self.reads.waits().count(ReqId(q.number))
            != ids.len() {
            Some(CallRefusal::BadBinding)
        } else {
            None
        }
    }

    /// Some name in the batched request `x` is another session's.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn names_another_session(&self, x: NamedBatchedRequest) -> bool {
        ||| exists|k: int|
            0 <= k < x.parents@.len() && (#[trigger] x.parents@[k]).1.session != self.session_num
        ||| match x.take {
            InputSource::Input { root, .. } | InputSource::Delivered { root, .. } => root.session
                != self.session_num,
            InputSource::Fed { readout, .. } => readout.session != self.session_num,
            InputSource::FromStep { parent } => parent.session != self.session_num,
            InputSource::Parent => false,
        }
    }

    /// Why a record is not submitted, as far as the session and its batched requests say, in this
    /// order: the session stopped; a name is another session's; there is no such plan; the plan's
    /// records have no batched request (the load plan, one that updates the block table, one that
    /// only proposes, one that copies, and one that computes the values of auxiliary inputs, which
    /// `values_for` sends); a token that only the GPU has, on a plan without a feed table to take
    /// it by; and a batch index past the plan's own (`batch_index_out_of_range`). What linking, the
    /// plan, the clients' queues and the record check refuse comes after.
    // verus-lint: allow(no-new-open-spec): the one reason of a refusal, which the call's body gives and its contract states
    pub open(super) spec fn submit_refusal(
        &self,
        plan: u32,
        requests: Seq<NamedBatchedRequest>,
    ) -> Option<CallRefusal> {
        if !self.running() {
            Some(CallRefusal::Faulted)
        } else if exists|i: int|
            0 <= i < requests.len() && self.names_another_session(#[trigger] requests[i]) {
            Some(CallRefusal::OtherSession)
        } else if plan >= self.path.view().opened.0.spec_plans().len() {
            Some(CallRefusal::OutOfRange)
        } else if kind_has_no_batched_request(
            self.path.view().opened.0.spec_plans()[plan as int].spec_plan_invocation_kind(),
        ) {
            Some(CallRefusal::BadBinding)
        } else if !self.takes_unread(plan) && exists|i: int|
            0 <= i < requests.len() && (#[trigger] requests[i]).take is FromStep {
            Some(CallRefusal::Unsupported)
        } else if exists|i: int|
            0 <= i < requests.len() && batch_index_out_of_range(
                self.path.view().opened.0.spec_plans()[plan as int],
                (#[trigger] requests[i]).batch_index,
            ) {
            Some(CallRefusal::BadBinding)
        } else {
            None
        }
    }

    // ------------------------------------------------------------ What a call left as it was
    /// **A refused call left nothing different to read.** This is not equality of the state: a
    /// refused delivery takes its outputs out and puts them back, and a refused submission does the
    /// same with the places in the clients' queues.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn unchanged(&self, old: &Self) -> bool {
        self.unchanged_but(old, ISet::empty())
    }

    /// Nothing is different to read, except that the names (`PendingOutputName`) of the outputs
    /// with the numbers `gone` were used up.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn unchanged_but(&self, old: &Self, gone: ISet<u64>) -> bool {
        let (e, e0) = (self.delivery.emitter(), old.delivery.emitter());
        &&& self.session_num == old.session_num && self.policy == old.policy && self.intake
            == old.intake
        // Not equality of the path: a refused submission may return a different spare buffer.
        &&& self.path.view() == old.path.view() && self.path.table() == old.path.table()
            && self.path.startup() == old.path.startup()
        &&& self.request_buffers == old.request_buffers && self.last_picks == old.last_picks
            && self.gave@ == old.gave@ && self.begun@ == old.begun@ && self.fault == old.fault
            && self.ends == old.ends
        &&& self.passes == old.passes
        &&& self.kinds == old.kinds && self.table == old.table && self.took == old.took
        &&& self.handle.steps() == old.handle.steps() && self.handle.taken() == old.handle.taken()
            && self.handle.finished_record_count() == old.handle.finished_record_count()
            && self.handle.rule() == old.handle.rule()
        &&& self.handle.outputs().table() == old.handle.outputs().table()
            && self.handle.outputs().client_by_later_run()
            == old.handle.outputs().client_by_later_run()
        &&& self.handle.broken() == old.handle.broken()
        &&& self.history() == old.history() && e.admitted() == e0.admitted() && e.extends(&e0)
            && e.next_id() == e0.next_id()
        &&& forall|q: ReqId| #[trigger] e.request_is_served(q) == e0.request_is_served(q)
        &&& forall|q: ReqId| #[trigger] e.reserved_places(q) == e0.reserved_places(q)
        &&& self.reads.emitted() == old.reads.emitted() && self.reads.notes() == old.reads.notes()
            && self.reads.waits() == old.reads.waits()
        &&& self.reads.collected() == old.reads.collected() && self.reads.flights()
            == old.reads.flights() && self.reads.owed() == old.reads.owed()
        &&& forall|n: u64| #[trigger] self.reads.output(n) == old.reads.output(n)
        &&& self.reads.next_number() == old.reads.next_number() && (forall|n: u64| #[trigger]
            self.reads.given(n) == old.reads.given(n) || (gone.contains(n) && self.reads.given(n)))
        &&& self.handle.name() == old.handle.name() && self.handle.states_name()
            == old.handle.states_name() && self.recurrent_states == old.recurrent_states
        &&& forall|record: u64, place: nat|
            (#[trigger] self.reads.number_at_place(record, place)) == old.reads.number_at_place(
                record,
                place,
            ) || (old.reads.number_at_place(record, place) matches Some(n) && gone.contains(n)
                && self.reads.number_at_place(record, place) is None)
    }

    /// A call that changed only the engine's part: no record, no request, no delivery, no output,
    /// and it did not stop the session. The library's own stores may have been told what stays for
    /// later requests (`own_quiet`), but no record did anything there.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn only_engine(&self, old: &Self) -> bool {
        self.only_engine_or_read(old) && self.handle.steps().same_run(old.handle.steps())
    }

    /// `only_engine`, but some steps may know their token since: the steps and the requests are the
    /// same as they were given (`given_same`).
    // verus-lint: allow(no-new-open-spec): only_engine without its last part
    pub open(super) spec fn only_engine_or_read(&self, old: &Self) -> bool {
        &&& self.session_num == old.session_num && self.path == old.path && self.reads == old.reads
            && self.delivery == old.delivery
        &&& self.recurrent_states == old.recurrent_states && self.last_picks == old.last_picks
            && own_quiet(
            old.own,
            self.own,
            (old.reads.collected() as nat, old.reads.collected() as nat),
        )
        &&& self.intake == old.intake && self.request_buffers == old.request_buffers && self.gave
            == old.gave && self.begun == old.begun && self.fault == old.fault && self.ends
            == old.ends && self.passes == old.passes
        &&& self.kinds == old.kinds && self.table == old.table && self.took == old.took
            && self.copying == old.copying && self.runs == old.runs
        &&& self.handle.same_except_copies(old.handle) && given_same(
            self.handle.steps(),
            old.handle.steps(),
        )
    }

    /// What `only_engine` says, for the proofs outside this module.
    pub(in crate::execution_state) proof fn lemma_only_engine(&self, old: &Self)
        requires
            self.only_engine(old),
        ensures
            self.session_num == old.session_num && self.path == old.path && self.reads == old.reads
                && self.delivery == old.delivery,
            self.recurrent_states == old.recurrent_states && self.last_picks == old.last_picks
                && own_quiet(
                old.own,
                self.own,
                (old.reads.collected() as nat, old.reads.collected() as nat),
            ) && self.passes == old.passes,
            self.intake == old.intake && self.request_buffers == old.request_buffers && self.gave
                == old.gave && self.begun == old.begun && self.fault == old.fault && self.ends
                == old.ends,
            self.kinds == old.kinds && self.table == old.table && self.took == old.took
                && self.copying == old.copying && self.runs == old.runs,
            self.handle.same_except_copies(old.handle) && self.handle.steps().same_run(
                old.handle.steps(),
            ),
    {
    }

    /// A call that submitted nothing and linked nothing: the run is the same except for what was
    /// seen of it.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn no_new_step(&self, old: &Self) -> bool {
        &&& self.path.view().lists.0 == old.path.view().lists.0 && self.path.view().lists.2
            == old.path.view().lists.2
        &&& self.handle.steps().step_graph() == old.handle.steps().step_graph() && self.table
            == old.table && self.took == old.took
        &&& self.kinds == old.kinds
    }

    /// Nothing was admitted, delivered or ended.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn same_clients(&self, old: &Self) -> bool {
        &&& self.history() == old.history() && self.submitted() == old.submitted()
        &&& forall|q: ReqId| #[trigger] self.live(q) == old.live(q)
    }

    /// Records were collected, and the outputs that waited keep their numbers (`collected_more`).
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn collected_since(&self, old: &Self) -> bool {
        collected_more(old.reads, self.reads)
    }

    /// Records were collected as in `collected_since`, and no output of a request that is over
    /// waits (`observed`).
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn observed_since(&self, old: &Self) -> bool {
        observed(old.reads, self.reads, |q: ReqId| self.live(q))
    }
}

/// **What each call that may fail promises of its answer** `e`, from the state `old` to the state
/// `new`. The call that stops a session answers with the reason that the session keeps, whole, and
/// the session went on until then; so with `grew`, by which a stopped session keeps its reason,
/// that is the first one that the session saw. When two devices fail together, it does not say
/// which of them failed first.
// verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
pub open spec fn err_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: &ExecutionState<'a, P, L, R, F, B, K, W>,
    new: &ExecutionState<'a, P, L, R, F, B, K, W>,
    e: CallErr,
) -> bool {
    &&& e.right(new.unchanged(old), new.running(), new.grew(old))
    &&& e matches CallErr::Stopped(why) ==> old.running() && new.stopped_for() == Some(why)
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    // ------------------------------------------------------------ What each call promises
    /// What `intake` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn intake_ensures(&self, f: SubmissionSender<W>) -> bool {
        &&& (self.served_by(f))
    }

    /// What `admit_waiting` promises from the state `old`.
    #[verifier::opaque]
    pub open spec fn admit_waiting_right(&self, old: &Self, r: LetIn<W>) -> bool {
        &&& (self.holds() && self.grew(old))
        &&& (self.no_new_step(old) && self.history() == old.history())
        &&& (self.running() == old.running() && (!old.running() ==> r.requests@.len() == 0))
        &&& (forall|q: ReqId| #[trigger] old.live(q) ==> self.live(q))
        &&& (forall|i: int|
            0 <= i < r.requests@.len() ==> (self.step(#[trigger] r.requests@[i].root) matches Some(
                f,
            ) && f.step is None && self.live(f.req)))
    }

    /// **The names of the steps that a record added are new**: from the state `old`, none of them
    /// named a step or a root before, and no two of them are the same.
    #[verifier::opaque]
    pub open spec fn new_names(old: &Self, steps: Seq<AddedSteps>) -> bool {
        &&& forall|i: int, j: int|
            0 <= i < steps.len() && 0 <= j < steps[i].steps@.len() ==> old.step(
                #[trigger] steps[i].steps@[j],
            ) is None
        &&& forall|i: int, j: int, k: int, m: int|
            0 <= i < steps.len() && 0 <= j < steps[i].steps@.len() && 0 <= k < steps.len() && 0 <= m
                < steps[k].steps@.len() && #[trigger] steps[i].steps@[j]
                == #[trigger] steps[k].steps@[m] ==> i == k && j == m
    }

    /// **Each parent that the rows name is a live step of this state**, or a live root.
    #[verifier::opaque]
    pub open spec fn live_parents(&self, requests: Seq<NamedBatchedRequest>) -> bool {
        forall|i: int, k: int|
            0 <= i < requests.len() && 0 <= k < requests[i].parents@.len() ==> self.step(
                (#[trigger] requests[i].parents@[k]).1,
            ) is Some
    }

    /// What `submit_plan` promises from the state `old`.
    #[verifier::opaque]
    pub open spec fn submit_plan_right(
        &self,
        old: &Self,
        plan: u32,
        requests: Seq<NamedBatchedRequest>,
        r: Result<SentInvocation, CallErr>,
    ) -> bool {
        &&& (self.holds() && self.grew(old) && self.same_clients(old))
        &&& (self.collected() == old.collected())
        &&& (old.submit_refusal(plan, requests) matches Some(why) ==> r == Err::<
            SentInvocation,
            CallErr,
        >(
            CallErr::Refused(why),
        ))
        // A token that only the GPU has is refused on a plan without a feed table, and where the
        // GPU does not hold that output any more.
        &&& (forall|i: int|
            0 <= i < requests.len() && (#[trigger] requests[i]).take is FromStep
                && !old.takes_unread(plan) ==> r matches Err(CallErr::Refused(_)))
        &&& (forall|i: int|
            0 <= i < requests.len() ==> ((
            #[trigger] requests[i]).take matches InputSource::FromStep { parent }
                ==> !old.left_on_gpu(parent) ==> r matches Err(CallErr::Refused(_))))
        &&& (r matches Err(CallErr::Refused(why)) ==> (why is Faulted ==> !old.running()))
        &&& (match r {
            Ok(x) => {
                &&& old.running() && self.running()
                &&& x.invocation.0 >= old.next_record() && self.next_record() == x.invocation.0 + 1
                &&& self.in_flight() == old.in_flight() + 1
                &&& x.steps@.len() == requests.len() && reads_in_turn(
                    x.steps@,
                    self.number(),
                    x.invocation.0,
                )
                &&& forall|i: int, j: int|
                    0 <= i < requests.len() && 0 <= j < x.steps@[i].steps@.len() ==> self.step(
                        #[trigger] x.steps@[i].steps@[j],
                    ) is Some
                &&& Self::new_names(old, x.steps@) && old.live_parents(requests)
                &&& forall|i: int|
                    0 <= i < requests.len() ==> gives_right(
                        #[trigger] requests[i],
                        x.steps@[i].reads@.len() as int,
                    )
                &&& forall|i: int|
                    0 <= i < requests.len() ==> (#[trigger] requests[i]).take is Fed ==> old.feeds(
                        requests[i],
                    )
                &&& forall|i: int|
                    0 <= i < requests.len() ==> (#[trigger] requests[i]).take is FromStep
                        ==> old.feeds_unread(requests[i])
            },
            Err(e) => err_right(old, self, e),
        })
    }

    /// **What a call that takes finished records in promises** from the state `old`, `poll` and
    /// `wait_for` alike. An error leaves what was taken in before it.
    #[verifier::opaque]
    pub open spec fn collect_records_ensures(&self, old: &Self, r: Result<(), CallErr>) -> bool {
        &&& (self.holds() && self.grew(old))
        &&& (self.no_new_step(old) && self.same_clients(old))
        &&& (match r {
            Ok(_) => {
                &&& old.running() && self.running() && self.observed_since(old)
                &&& self.in_flight() <= old.in_flight()
                &&& self.in_flight() == 0 ==> self.collected() == self.next_record()
            },
            Err(e) => {
                &&& err_right(old, self, e) && self.collected_since(old)
                &&& e matches CallErr::Refused(why) ==> why is Faulted && !old.running()
            },
        })
    }

    /// What `poll` promises from the state `old`: the number that it gives is that of the first
    /// record which is not over.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn poll_right(
        &self,
        old: &Self,
        r: Result<CompletedInvocations, CallErr>,
    ) -> bool {
        &&& self.holds() && self.grew(old) && self.same_clients(old)
        &&& match r {
            Ok(n) => self.collect_records_ensures(old, Ok(())) && n.0 == self.collected(),
            Err(e) => self.collect_records_ensures(old, Err(e)),
        }
    }

    /// **What `wait_for` promises** from the state `old`: on `Ok` invocation `invocation` itself is
    /// over, whatever else ended before it. A record that was never sent is refused, and nothing
    /// changes.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn wait_for_ensures(
        &self,
        old: &Self,
        invocation: InvocationId,
        r: Result<(), CallErr>,
    ) -> bool {
        &&& self.holds() && self.grew(old) && self.same_clients(old)
        &&& if old.running() && invocation.0 >= old.next_record() {
            r == Err::<(), CallErr>(CallErr::Refused(CallRefusal::NotLive)) && self.unchanged(old)
        } else {
            self.collect_records_ensures(old, r) && (r is Ok ==> self.collected() > invocation.0)
        }
    }

    /// **What `poll` and `wait_for` promise of the outputs that they dropped**, on `Ok`: each that
    /// it calls good (`good_late`) had come back, was of a request that was over by the drop, and
    /// is one that the step rule may keep. `mid` is what waited just before the drop. That it calls
    /// every such output good is not said.
    #[verifier::opaque]
    pub open(super) spec fn late_right(&self, old: &Self) -> bool {
        forall|p: PendingOutputName| #[trigger]
            self.good_late(p) ==> exists|mid: Readouts| #[trigger]
                collected_more(old.reads, mid) && swept(mid, self.reads, |q: ReqId| self.live(q))
                    && good_over(
                    mid,
                    |q: ReqId| self.live(q),
                    self.path.startup().step_rule().valid_set(),
                    p.record,
                    p.index,
                )
    }

    /// What `is_complete` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn is_complete_right(&self, invocation: InvocationId, b: bool) -> bool {
        &&& (b == (invocation.0 < self.collected()))
    }

    /// Invocation `invocation` was submitted, and its plan only proposes.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn is_pass(&self, record: u64) -> bool {
        only_proposes(self.path.view().lists.2, self.path.startup().served().raw(), record as int)
    }

    /// Invocation `invocation` is a pass (`is_pass`) of plan `plan`.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contracts below are written in
    pub open(super) spec fn is_pass_of(&self, record: u64, plan: u32) -> bool {
        self.is_pass(record) && self.path.view().lists.2[record as int].plan == plan
    }

    /// What `proposals` promises: `invocation` has finished, and it is a pass. So the bytes are of
    /// no record that serves, and no token of an answer is among them that its client was not
    /// given. **Of the tokens it promises nothing**, nor how long they are kept: the next passes
    /// that a `poll` or a `wait_for` takes in put them out.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn proposals_right(
        &self,
        invocation: InvocationId,
        p: Option<&PassLeft>,
    ) -> bool {
        p matches Some(p) ==> p.of() == invocation.0 && invocation.0 < self.collected()
            && self.is_pass(invocation.0)
    }

    /// What `readback` promises from the state `old`.
    #[verifier::opaque]
    pub open spec fn readback_right(
        &self,
        old: &Self,
        p: PendingOutputName,
        r: Result<HostOutputName, CallErr>,
    ) -> bool {
        &&& (self.holds() && self.grew(old) && self.unchanged_but(
            old,
            match old.named(p) {
                Some(n) if old.readback_refusal(p) is None => iset![n],
                _ => ISet::empty(),
            },
        ))
        &&& (match (old.readback_refusal(p), r) {
            (Some(why), Err(e)) => e == CallErr::Refused(why) && self.named(p) == old.named(p),
            (None, Ok(n)) => {
                &&& n.session == old.number() && Some(n.number) == old.named(p)
                &&& self.named(p) is None
                &&& self.waiting(n) matches Some(x) && x.record == p.record && x.place == p.index
            },
            _ => false,
        })
    }

    /// What `fitting` promises: the first `n` of the proposed tokens are tokens of the decode rule,
    /// and the next one, if there is one, is not. So no valid token is left out before the first
    /// invalid one.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn valid_proposed_prefix_ensures(
        &self,
        proposed_tokens: Seq<u32>,
        n: usize,
    ) -> bool {
        &&& n <= proposed_tokens.len()
        &&& forall|i: int|
            0 <= i < n ==> self.startup().step_rule().valid_set().contains(
                single_token(#[trigger] proposed_tokens[i]),
            )
        &&& n < proposed_tokens.len() ==> !self.startup().step_rule().valid_set().contains(
            single_token(proposed_tokens[n as int]),
        )
    }

    /// What `deliver` promises from the state `old`.
    #[verifier::opaque]
    pub open spec fn deliver_right(
        &self,
        old: &Self,
        q: ReqName,
        ids: Seq<HostOutputName>,
        r: Result<Handed<W>, CallErr>,
    ) -> bool {
        &&& (self.holds() && self.grew(old))
        &&& (self.no_new_step(old) && self.running() == old.running())
        &&& (self.submitted() == old.submitted())
        &&& (old.deliver_refusal(q, ids) matches Some(why) ==> r == Err::<Handed<W>, CallErr>(
            CallErr::Refused(why),
        ))
        &&& (match r {
            Ok(d) => {
                let id = ReqId(q.number);
                &&& forall|j: int| 0 <= j < ids.len() ==> self.waiting(#[trigger] ids[j]) is None
                &&& forall|n: HostOutputName|
                    !ids.contains(n) ==> #[trigger] self.waiting(n) == old.waiting(n)
                &&& d.ended == self.end_of(id) && (d.ended is None) == self.live(
                    id,
                )
                // The answer names what the request may go on from (`gave_at`, which `feeds`
                // reads), all of it and nothing else.
                &&& if d.ended is None {
                    indices_name_outputs(d.next@, ids, self.gave_numbers(id))
                } else {
                    d.next@.len() == 0
                }
                &&& forall|p: ReqId| p != id ==> #[trigger] self.live(p) == old.live(p)
                &&& self.history().len() <= old.history().len() + 1
                &&& !old.live(id) ==> self.history()
                    == old.history()
                // The one entry that a delivery writes is of its own request.
                &&& self.history().len() == old.history().len() + 1 ==> self.history().last().req
                    == id
            },
            Err(e) => {
                &&& self.unchanged(old)
                &&& e matches CallErr::Refused(why) && (old.deliver_refusal(q, ids) is None
                    ==> why is OutOfRange || why is TokensDiffer || why is BadBinding
                    || why is NotCompleted)
            },
        })
    }

    /// What `end_request` promises from the state `old`.
    #[verifier::opaque]
    pub open spec fn end_request_right(
        &self,
        old: &Self,
        q: ReqName,
        why: RequestEndReason,
        wake: Option<W>,
    ) -> bool {
        &&& (self.holds() && self.grew(old))
        &&& (self.no_new_step(old) && self.history() == old.history())
        &&& (self.running() == old.running() && self.submitted() == old.submitted())
        &&& (forall|p: ReqId| p != ReqId(q.number) ==> #[trigger] self.live(p) == old.live(p))
        &&& (forall|n: HostOutputName| #[trigger] self.waiting(n) == old.waiting(n))
        &&& (q.session != old.number() || !old.live(ReqId(q.number)) ==> self == old
            && wake is None)
        &&& (q.session == old.number() && old.live(ReqId(q.number)) ==> !self.live(ReqId(q.number))
            && self.end_of(ReqId(q.number)) == Some(
            if old.running() {
                why.end()
            } else {
                End::Fault
            },
        ))
    }

    /// What `is_live` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn is_live_right(&self, q: ReqName, b: bool) -> bool {
        &&& (b ==> q.session == self.number() && self.live(ReqId(q.number)))
    }

    /// What `can_reserve` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn can_reserve_right(&self, q: ReqName, b: bool) -> bool {
        &&& (b ==> q.session == self.number() && self.live(ReqId(q.number)))
    }

    /// What `shape` promises.
    #[verifier::opaque]
    pub open spec fn step_link_interface_ensures(&self, s: Option<GraphShape>) -> bool {
        &&& (s is Some <==> self.running())
        &&& (s matches Some(s) ==> {
            let g = self.engine().steps().schema();
            &&& s.chain == g.chain && s.chain < s.edges@.len() && s.edges@.len() == g.edges@.len()
            &&& forall|i: int| 0 <= i < s.edges@.len() ==> #[trigger] s.edges@[i] == g.edges@[i].id
            &&& (s.feed is Some <==> g.rule.feed is Some) && (s.feed matches Some(at) ==> at
                == g.rule.feed->0.at)
            &&& s.stores@.len() == self.engine().chain_stores().len() && forall|i: int|
                0 <= i < s.stores@.len() ==> is_engine_store(
                    self.engine().chain_stores(),
                    #[trigger] s.stores@[i],
                )
        })
    }

    /// What `request_of` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn request_of_right(&self, n: StepName, q: Option<ReqName>) -> bool {
        &&& (match q {
            Some(q) => q.session == self.number() && (self.step(n) matches Some(f) && self.client(
                f.req,
            ) == ReqId(q.number)),
            None => self.step(n) is None,
        })
    }

    /// What `input_token_count` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn input_token_count_ensures(&self, root: StepName, n: Option<u64>) -> bool {
        &&& (n matches Some(n) ==> (self.step(root) matches Some(f) && f.step is None
            && f.input.len() == n * self.engine().steps().schema().input_form.width))
    }

    /// What `delivered_token_count` promises: so many tokens of the request's text were delivered
    /// to its client before the run of root `root`.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn delivered_token_count_ensures(&self, root: StepName, n: Option<u64>) -> bool {
        n matches Some(n) ==> self.step(root) matches Some(f) && f.step is None && f.delivered.len()
            == n * self.engine().steps().schema().input_form.width
    }

    /// What `max_tokens_of_request` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn max_tokens_of_request_ensures(&self, root: StepName, n: Option<u64>) -> bool {
        &&& (n matches Some(n) ==> n <= self.spec_max_request_steps() && (self.step(
            root,
        ) matches Some(f) && exists|c: ReqId| #[trigger] self.live(c) && self.run_for(c) == f.req))
    }

    /// What `drop_step` promises from the state `old`.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn drop_step_right(
        &self,
        old: &Self,
        n: StepName,
        r: Result<(), CallErr>,
    ) -> bool {
        &&& (self.holds() && self.grew(old) && self.only_engine(old))
        &&& (match (old.drop_step_refusal(n), r) {
            (Some(why), Err(e)) => e == CallErr::Refused(why) && self == old,
            (None, Ok(_)) => self.step(n) is None,
            _ => false,
        })
    }

    /// What `broken` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn session_stop_reason_ensures(&self, why: Option<SessionFault>) -> bool {
        &&& (why == self.stopped_for())
    }

    /// What `give_up` promises from the state `old`.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn give_up_ensures(&self, old: &Self) -> bool {
        &&& (self.holds() && self.grew(old))
        &&& (self.no_new_step(old) && self.same_clients(old))
        &&& (self.stopped_for() == match old.stopped_for() {
            Some(why) => Some(why),
            None => Some(SessionFault::GivenUp),
        })
    }

    /// What `shutdown` promises from the state `old`.
    #[verifier::opaque]
    pub open spec fn shutdown_right(
        &self,
        old: &Self,
        why: RequestEndReason,
        wake: Vec<W>,
    ) -> bool {
        &&& (self.stopped_for() == match old.stopped_for() {
            Some(why) => Some(why),
            None => Some(SessionFault::GivenUp),
        })
        &&& (self.holds() && self.grew(old))
        &&& (!self.running() && self.no_new_step(old))
        &&& (self.history() == old.history() && self.submitted() == old.submitted())
        &&& (forall|q: ReqId| !#[trigger] self.live(q))
        &&& (forall|q: ReqId| #[trigger]
            old.live(q) ==> self.end_of(q) == Some(
                if old.running() {
                    why.end()
                } else {
                    End::Fault
                },
            ))
    }

    /// What `max_request_tokens` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn max_request_steps_ensures(&self, n: u64) -> bool {
        &&& (n == self.spec_max_request_steps())
    }

    /// What `step_token` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn step_token_right(&self, n: StepName, r: Result<StepHandle, CallErr>) -> bool {
        match r {
            Ok(t) => self.common_refusal(n.session) is None && self.step(n) is Some && t.place()
                == (n.slot as nat, n.generation),
            Err(e) => e == CallErr::Refused(
                match self.common_refusal(n.session) {
                    Some(why) => why,
                    None => CallRefusal::NotLive,
                },
            ) && (self.common_refusal(n.session) is None ==> self.step(n) is None),
        }
    }

    /// What `step_name` promises.
    // verus-lint: allow(no-new-open-spec): what this call promises, read as stated by its body and its callers
    pub open spec fn step_name_right(&self, t: StepHandle, n: StepName) -> bool {
        n.session == self.number() && (n.slot as nat, n.generation) == t.place()
    }

    /// What `close` promises: of `last`, the last state before the devices went, from this one;
    /// that a `Closed` is of this session's devices, each once; and that a failure is of a call to
    /// a device, the close's own. Why the session had stopped before is `last`'s to say.
    #[verifier::opaque]
    pub open spec fn close_right(&self, last: Self, r: Result<Closed, SessionFault>) -> bool {
        &&& (last.holds() && last.grew(self) && !last.running())
        &&& (last.history() == self.history() && last.no_new_step(self) && last.submitted()
            == self.submitted())
        &&& (forall|q: ReqId| !#[trigger] last.live(q))
        &&& (r matches Ok(c) ==> closes(self.devices(), c))
        &&& (r matches Err(why) ==> why is Device)
    }
}

/// **A plan with the stores `cells` speaks of every token that a request may have**, `places` of
/// them, in each store whose old pages leave: its facts about the pages that a record still lists
/// go no further than `most`. A longer request would be refused in the middle of its answer. A plan
/// without cells has no such facts, and nothing is asked of it.
// verus-lint: allow(no-new-open-spec): what verified startup promises of each plan, read as stated
#[verifier::opaque]
pub open spec fn plan_covers_request_length(cells: Seq<StoreCells>, places: u64) -> bool {
    forall|e: int|
        0 <= e < cells.len() ==> ((#[trigger] cells[e]).at.window matches Some(x) ==> places
            <= x.most)
}

/// What `backs` says of store `t`.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn declared_retention(backs: Seq<Option<u32>>, t: int) -> Option<u32> {
    if 0 <= t < backs.len() {
        backs[t]
    } else {
        None
    }
}

/// No step of a schema `g` reads store `t` farther back than its last `back` steps, itself among
/// them.
// verus-lint: allow(no-new-open-spec): part of what verified startup promises, read as stated
pub open spec fn reads_back(g: StepSchema, t: int, back: u32) -> bool {
    forall|i: int|
        0 <= i < g.windows@.len() && (#[trigger] g.windows@[i]).store.0 == t ==> (
        g.windows@[i].hi matches Some(hi) && hi <= back)
}

/// Some step of `g` reads store `t` across steps.
// verus-lint: allow(no-new-open-spec): part of what verified startup promises, read as stated
pub open spec fn reads_store(g: StepSchema, t: int) -> bool {
    exists|i: int| 0 <= i < g.windows@.len() && (#[trigger] g.windows@[i]).store.0 == t
}

/// **A store that was said to keep only the last steps of a request keeps enough, and one that was
/// said to keep all does.**
///
/// - Of the first kind, no step reads farther back. A request that goes on ONE step a record lists
///   no more pages than the store and its row of the block table have, at any position
///   (`coral_math::index::lemma_window_blocks`), if its old pages leave as soon as they may, which
///   the caller of a record decides. Each plan that has the store in its cells reads from the block
///   from which page on a record lists a request, so a page may be left out. All such stores keep
///   the same number of steps, on pages of the same size: a record names ONE number of pages that
///   left, for all of them.
/// - A store that `backs` names with `None`: if any step reads it, some step reads it back to the
///   first one, so no page of it may leave before its request ends. For a store after the end of
///   `backs` nothing is said.
///
/// A record that adds `c` steps, as a piece of a prompt does, lists at most `ceil((back + c - 1) /
/// cells) + 1` pages, and a request beside others may have to wait. Nothing is said of that here.
// verus-lint: allow(no-new-open-spec): what verified startup promises, read as stated
#[verifier::opaque]
pub open spec fn retention_windows_valid<U>(
    g: StepSchema,
    shapes: Seq<StoreShape>,
    backs: Seq<Option<u32>>,
    plans: Seq<PlanOpened<U>>,
) -> bool {
    &&& forall|t: int|
        0 <= t < shapes.len() ==> (#[trigger] declared_retention(backs, t) matches Some(back) ==> {
            &&& reads_back(g, t, back) && rooms::one_fits(shapes[t], back as int)
            &&& shapes[t].table matches Some(at) && forall|q: int|
                0 <= q < plans.len() ==> states_first_listed_page(#[trigger] plans[q], at as int)
        })
    &&& forall|t: int, u: int|
        0 <= t < shapes.len() && 0 <= u < shapes.len() && (#[trigger] declared_retention(
            backs,
            t,
        )) is Some && (#[trigger] declared_retention(backs, u)) is Some ==> declared_retention(
            backs,
            t,
        ) == declared_retention(backs, u) && shapes[t].cells == shapes[u].cells
    &&& forall|t: int|
        0 <= t < backs.len() && (#[trigger] backs[t]) is None && reads_store(g, t)
            ==> reads_from_request_start(g, StoreId(t as u32))
}

/// The plan `po` takes from the block from which page on a record lists a request in the store at
/// place `at`, or it has no cells at all. A plan that only proposes takes no such page from its
/// block. The session counts for it: each number that it writes for a pass is counted from the
/// first page that the last record lists (`ExecutionState::held_from`).
// verus-lint: allow(no-new-open-spec): part of what verified startup promises, read as stated
pub open spec fn states_first_listed_page<U>(po: PlanOpened<U>, at: int) -> bool {
    let cells = po.spec_table_places().cells@;
    cells.len() == 0 || po.spec_plan_invocation_kind() is Proposes || (0 <= at < cells.len()
        && cells[at].at.window is Some)
}

/// `retention_windows_valid` speaks of what a plan's block has and of what its records do, and of
/// nothing else of it.
pub(super) proof fn lemma_windows_kept_of<U>(
    g: StepSchema,
    shapes: Seq<StoreShape>,
    backs: Seq<Option<u32>>,
    p: (Seq<PlanOpened<U>>, Seq<PlanOpened<U>>),
)
    requires
        retention_windows_valid(g, shapes, backs, p.0),
        p.1.len() == p.0.len() && forall|q: int|
            0 <= q < p.1.len() ==> (#[trigger] p.1[q]).spec_table_places()
                == p.0[q].spec_table_places() && p.1[q].spec_plan_invocation_kind()
                == p.0[q].spec_plan_invocation_kind(),
    ensures
        retention_windows_valid(g, shapes, backs, p.1),
{
    reveal(retention_windows_valid);
    assert forall|t: int, q: int|
        0 <= t < shapes.len() && declared_retention(backs, t) is Some && 0 <= q
            < p.1.len() implies #[trigger] states_first_listed_page(
        p.1[q],
        shapes[t].table->0 as int,
    ) by {
        assert(declared_retention(backs, t) is Some && states_first_listed_page(
            p.0[q],
            shapes[t].table->0 as int,
        ));
    }
}

/// What `open` promises, over the devices `devs`: a session has these; and after a refusal these
/// were closed, or a fault came back for them. The session's startup is the given one, but that the
/// path took the kernel's units out of it.
#[verifier::opaque]
pub open spec fn open_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    o: VerifiedStartup<'a, L, R, F, B, K>,
    devs: Seq<B>,
    options: SessionOptions,
    r: SessionCreation<ExecutionState<'a, P, L, R, F, B, K, W>, W>,
) -> bool {
    &&& (r matches Ok(x) ==> {
        let s = x.0;
        &&& s.holds() && s.running() && s.served_by(x.1) && s.number() == options.session.value()
        &&& s.startup().served() == o.served() && s.startup().host_kernel() == o.host_kernel()
            && s.startup().opened_from() == o.opened_from()
        &&& s.startup().step_rule() == o.step_rule() && s.startup().spec_rule_index()
            == o.spec_rule_index()
        &&& s.startup().spec_opened_plans().spec_checked_checkpoint()
            == o.spec_opened_plans().spec_checked_checkpoint()
        &&& s.history().len() == 0 && s.submitted() == Map::<ReqId, ReqInput>::empty()
            && s.spec_max_request_steps() == options.max_request_tokens
        &&& s.in_flight() == 0 && s.collected() == 1 && s.settings() == options.asked()
        &&& options.codec is Int && s.engine().steps().schema().input_form.codec == options.codec
        &&& same_devices(devs, s.devices())
        &&& as_allowed(
            o.served().raw().devices@,
            options.sizes.depth as nat,
            R::links(o.step_rule().words()),
            options.multi_gpu_limits,
        )
        &&& forall|q: int|
            0 <= q < o.spec_opened_plans().spec_plans().len() ==> plan_covers_request_length(
                (#[trigger] o.spec_opened_plans().spec_plans()[q]).spec_table_places().cells@,
                options.max_request_tokens,
            )
        &&& retention_windows_valid(
            s.engine().steps().schema(),
            options.sizes.stores.0@,
            options.retained_steps_by_store@,
            s.startup().spec_opened_plans().spec_plans(),
        )
    })
    &&& (r matches Err(e) ==> closed_or_fault(devs, e.1))
    &&& (!(options.codec is Int) <==> (r matches Err(e) && e.0 is StepInputForm))
}

} // verus!
