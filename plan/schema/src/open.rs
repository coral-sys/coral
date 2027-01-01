//! What a served target is opened from, as plain data. The files are bytes: checked code hashes the
//! bytes it is given and uses those same bytes, so nothing is read twice. What a target fixes (its
//! pins) is not here: the target's checked startup holds it.
use crate::data::DeploymentWire;
use crate::model::ModelWire;
use crate::origin::DeclarationOriginWire;

/// One file: its name (a path under the root its list names), and its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedFile {
    /// The name.
    pub name: String,
    /// The bytes.
    pub bytes: Vec<u8>,
}

/// One checkpoint file, cut into its header and its data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightBytes {
    /// Its name.
    pub name: String,
    /// The file's first bytes: the 8-byte length word, then the header it counts.
    pub header: Vec<u8>,
    /// All bytes after the header.
    pub data: Vec<u8>,
    /// The digest that the operator pinned for the file: the SHA-256 of the SHA-256s of its pieces.
    pub digest: [u8; 32],
}

/// The files that one name stands for. A target says which names it takes and holds the pin of
/// each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileGroup {
    /// The group's name, one of the target's.
    pub name: String,
    /// Its files, in their list's order.
    pub files: Vec<NamedFile>,
}

/// A group of files and its digest: the SHA-256 of its list, a line `<name> <sha256 in hex>` for
/// each file, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupDigest {
    /// The group's name.
    pub name: String,
    /// Its digest.
    pub digest: [u8; 32],
}

/// **Where some arguments of one code object stand**, among all that a launch of it has, each by
/// the name that the writer of the kernel's own tables has for it. The kernels' crate says it
/// beside the contract, from the build's own names. A hint: startup holds the arguments of each
/// such launch against its contract, so a wrong place ends in a refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArgumentPlaces {
    /// The code object's digest, as a launch names it.
    pub digest: [u8; 32],
    /// Each argument's name and place.
    pub places: &'static [(&'static str, usize)],
}

/// **What a served target opens from.**
#[derive(Clone)]
pub struct OpenConfig {
    /// The reference model: what the claim is about.
    pub model: ModelWire,
    /// The plan: a proposal, checked from scratch.
    pub plan: DeploymentWire,
    /// Which declaration of the target's kernels each contract of the plan is, in its order: a
    /// proposal, compared whole. `None`: a copy, the host's own work, or a kernel that nobody
    /// declares, which is refused.
    pub declaration_origins: Vec<Option<DeclarationOriginWire>>,
    /// The checkpoint's files.
    pub weights: Vec<WeightBytes>,
    /// The target's own files, by group.
    pub files: Vec<FileGroup>,
    /// The number of the plan that loads the weights: a proposal, checked.
    pub load_plan: u64,
    /// The shape of one row of a request's input: a proposal, checked against the graph's input
    /// leaf.
    pub input_token_shape: Vec<u64>,
    /// Where the arguments stand of the kernels that the library's writer of tables knows. A
    /// proposal, held against the launches of the plan; empty for a library without one.
    pub argument_places: Vec<ArgumentPlaces>,
    /// The devices' ordinals: rank `i` runs on `devices[i]`.
    pub devices: Vec<u32>,
    /// The bytes of host memory that the load may take, counted before `weights` was read. Startup
    /// compares them with the sum of all that the load plan holds on the host at once: the
    /// checkpoint's own bytes, and the pinned buffers that the uploads read. The other plans' slots
    /// and the kept plan are not in the sum, small beside the weights. A proposal: a number too
    /// large costs a late failure, one too small a refusal, and neither a wrong answer. How much
    /// may be pinned is `SessionConfig::max_pinned_host_bytes`.
    pub host_memory_bytes: u64,
    /// How long a step may take, in seconds: 1 to 600, else the target refuses. A proposal of the
    /// target's own settings: a wrong one ends a session early or late, and gives no wrong answer.
    pub step_limit_secs: u32,
    /// The most threads that check the checkpoint's files at once, and one at least. It changes how
    /// long startup takes, never what it finds.
    pub checkpoint_check_threads: u64,
}

/// **What a session needs beside its open target**: numbers that the plans do not say. A proposal:
/// the session checks what its safety needs of it, and refuses by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionConfig {
    /// The model's name, for clients.
    pub name: Vec<u8>,
    /// The stores of what outlives a step, each with a block table, in the order in which the
    /// plans' caches first name their tables. None: the model keeps no pages.
    pub stores: Vec<StoreConfigWire>,
    /// The most rows of one request, its prompt and its answer together. Every store that keeps all
    /// of a request's pages has room for so many. What else a request keeps is not held against it.
    pub max_request_tokens: u64,
    /// For each cache of the plans, in the order in which the plan verifier lists them, its store.
    /// Empty: every cache is that of the one store, or there is no cache.
    pub store_by_cache: Vec<u64>,
    /// The most live requests.
    pub max_live_requests: u64,
    /// The most outputs that a client may leave unread.
    pub max_unread_outputs: u64,
    /// The most submissions on their way at once.
    pub max_submissions_in_flight: u64,
    /// Launches may run at one time in the captured graphs of the plans whose records have at most
    /// so many batch tokens. 0: every graph is a chain. It changes how fast a step is and nothing
    /// that is proved: each graph keeps the plan's order.
    pub side_by_side_tokens: u64,
    /// The most bytes of host memory that may be pinned, the places of `host_cache_sizes` included.
    /// How much the load may take in all is `OpenConfig::host_memory_bytes`.
    pub max_pinned_host_bytes: u64,
    /// Mixed into the seeds drawn for requests that give none.
    pub salt: u64,
    /// How many request slots have the pages of the stores between them, each for one request at a
    /// time: at most 65,535. 0: no request slot has any, and a request's pages are slices of the
    /// engine's own.
    pub request_slots: u64,
    /// The places in the host's memory for what chats keep. They are pinned, so
    /// `max_pinned_host_bytes` counts them too.
    pub host_cache_sizes: HostCacheSizesWire,
    /// How many auxiliary inputs of requests, such as pictures, the host remembers after the
    /// requests that had them, so that one that is sent again is not computed again
    /// ([`KEPT_VALUES`] by default). Their memory is taken as they come and is not in
    /// `host_memory_bytes`. Past this number the one that nobody asked for the longest is
    /// forgotten, and nothing is refused for it. A model that takes no such value keeps none.
    pub max_remembered_aux_inputs: u64,
}

/// How many places in the host's memory a session gets for what chats keep.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostCacheSizesWire {
    /// The pages of each of [`SessionConfig::stores`], in that order. Empty: no places at all, and
    /// nothing is pinned for them.
    pub pages: Vec<u64>,
    /// The states.
    pub recurrent_states: u64,
    /// The most pages that may be on their way at once in each direction.
    pub max_copies_in_flight: u64,
}

/// `SessionConfig::max_remembered_aux_inputs` where a start says nothing else.
pub const KEPT_VALUES: u64 = 256;

/// One store: numbered units of GPU memory, which requests get and give back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreConfigWire {
    /// The units: the pages of a page pool.
    pub units: u64,
    /// The first `reserved_pages` of them are given to no request, 0 or 1: a kernel of the plans
    /// loads them whatever its list says.
    pub reserved_pages: u64,
    /// In how many equal parts their memory lies, a part on each chip of a mesh: pages are given
    /// out from each part in turn, so that a step reads as many on one chip as on another. 1: it is
    /// one piece. The checked start refuses units that are no multiple of it.
    pub parts: u64,
    /// The cells of a unit: the rows of a page.
    pub cells_per_unit: u64,
    /// The block table by which the GPU finds a request's units, if it looks them up. The checked
    /// start refuses a store without one.
    pub table: Option<TableConfigWire>,
    /// `Some(w)`: a step reads the last `w` steps alone, itself among them, so a request gives back
    /// the units behind them, and its length is not bounded by this store. `None`: a request keeps
    /// all of its units. This is the plan builder's word, and the boot refuses it where the session
    /// reads further back. Said wrongly, it would let in a request that is too long, whose answer
    /// then ends for want of a unit: no token of it is wrong.
    pub steps_read: Option<u64>,
    /// A network that proposes tokens keeps its rows in the pages of this store, so its passes find
    /// them by this store's table. Of one store at the most. The checked start refuses plans whose
    /// passes go by another table.
    pub pass_rows: bool,
}

/// The block table of a store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableConfigWire {
    /// Its rows: the most requests in one record.
    pub requests: u64,
    /// The entries of a row: the most units of a request.
    pub max_units_per_request: u64,
    /// The plans that write it, in the order of their numbers.
    pub update_plans: Vec<u64>,
}

/// **What a plan for a served target names**, fixed by the target: plain data for the plan builder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetConstants {
    /// The device kind of the plans' device table.
    pub device_kind: String,
    /// The backend id: the target the GPU reports for itself.
    pub backend: String,
    /// The first GPU's row in the device table; the host is row 0, and the other GPUs follow.
    pub first_gpu: u64,
    /// The most requests a step holds.
    pub max_requests: u64,
    /// The memory of one GPU in bytes, as its driver tells it, for which
    /// [`Self::max_plan_device_bytes`] is set.
    pub device_memory_bytes: u64,
    /// The most device memory that the plans may need on a GPU with `device_memory_bytes`. The rest
    /// is for what lies beside the plans. A GPU with less or more memory keeps as much beside them,
    /// and the plans get the difference.
    pub max_plan_device_bytes: u64,
    /// The code of a copy on the GPU's streams, the backend's own.
    pub copy_digest: Vec<u8>,
    /// The host copy kernel's code.
    pub host_copy_digest: [u8; 32],
    /// The host slice kernel's code.
    pub host_slice_digest: [u8; 32],
    /// The host's read code.
    pub host_read_digest: [u8; 32],
}

/// **What an open target was opened with**: digests that checked code computed from the bytes it
/// was given and uses, never a config's word. A set's digest is the SHA-256 of its list, a line
/// `<name> <sha256 in hex>` for each file, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenedWith {
    /// The reference model, converted: the SHA-256 of its bytes. Different models have different
    /// bytes.
    pub model: [u8; 32],
    /// Each checkpoint file's own SHA-256, in the config's order.
    pub weights: Vec<[u8; 32]>,
    /// Each group of the target's files.
    pub files: Vec<GroupDigest>,
    /// The devices' ordinals.
    pub devices: Vec<u32>,
    /// The operators of the checked plan that no node of the model's graph computes: a law put them
    /// there, for a node of the model or for a split over several GPUs. A law keeps the exact
    /// value, and nothing of the claim says how near to it a result is. Operators, not places: one
    /// that the model computes at another node is none.
    pub other_operators: Vec<OtherOperator>,
    /// Where the copies between the GPU and the host's memory go.
    pub copies: HostCopyQueue,
}

/// Which queue of the GPU the copies of pages and states to the host's memory and back go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostCopyQueue {
    /// No plan copies any: the start asked for no places in the host's memory.
    Unused,
    /// One of their own, the copy stream.
    Own,
    /// The steps' own, since the condition that `why` names failed, of plan `plan` where it is of
    /// one.
    Steps {
        /// The condition in words, behind "since".
        why: &'static str,
        /// The plan.
        plan: Option<usize>,
    },
}

/// An operator that no node of the model's graph computes. An operator is its id and its words: the
/// words hold sizes and the result's number format, so they can change its exact value as the id
/// can.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OtherOperator {
    /// Its id.
    pub id: String,
    /// Its words.
    pub words: Vec<u64>,
    /// Whether a node of the model's graph computes an operator of this id, with other words.
    pub id_in_model: bool,
}

/// Where in a plan a check failed: the numbers of what it names, as the plan counts them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteWire {
    /// The plan.
    pub plan: Option<u64>,
    /// The unit.
    pub unit: Option<u64>,
    /// The contract.
    pub contract: Option<u64>,
    /// The buffer.
    pub buffer: Option<u64>,
    /// The contract's port.
    pub port: Option<u64>,
    /// The node.
    pub node: Option<u64>,
}

/// One piece of the host memory that a plan takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostPieceWire {
    /// Its bytes.
    pub bytes: u64,
    /// What it holds.
    pub holds: String,
    /// The graph node or unit that `holds` is about.
    pub number: Option<u64>,
}

/// **Why a target did not open**: words for the operator, with the numbers they are about. Nothing
/// is decided by it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenRefusedWire {
    /// The config names no device.
    NoDevice,
    /// A checkpoint file is off its pin, or is cut wrongly.
    Weight {
        /// Its name.
        name: String,
        /// What is wrong with it.
        why: String,
    },
    /// A group of the target's files is missing, unknown, or wrong.
    Files {
        /// The group's name.
        group: String,
        /// What is wrong with it.
        why: String,
    },
    /// The checkpoint does not hold the model's weights, every element a finite number, as the load
    /// plan reads them.
    Checkpoint {
        /// What is wrong.
        why: String,
        /// The rows, files and facts it is about; `why` says which.
        numbers: Vec<u64>,
    },
    /// The plan failed a check.
    Plan {
        /// The check.
        rule: String,
        /// What it found.
        why: String,
        /// Where.
        site: Box<SiteWire>,
        /// The numbers it compared.
        values: Vec<i64>,
    },
    /// The library that the plan is certified against refused a table of the plan.
    Library {
        /// What it found.
        why: String,
        /// The kind of the table's rows.
        kind: String,
        /// The plugin's id, or no text.
        id: String,
        /// The rows and counts it is about.
        numbers: Vec<u64>,
    },
    /// The host has less memory than the load plan takes.
    HostMemory {
        /// The bytes that the plan takes.
        needs: u64,
        /// The bytes that the config says are there.
        has: u64,
        /// The plan's largest pieces, largest first.
        largest: Vec<HostPieceWire>,
    },
    /// The session needs more pinned host memory than the server allows itself to pin.
    PinnedMemory {
        /// The bytes that it needs.
        needs: u64,
        /// The bytes that may be pinned: `SessionConfig::max_pinned_host_bytes`.
        may: u64,
    },
    /// The driver did not give the pinned host memory that the session needs.
    PinnedRefused {
        /// Why.
        why: String,
        /// The driver's code, if it was the driver that refused.
        code: Option<i32>,
    },
    /// A device did not give the memory that the session needs on it. What it has free is not
    /// known: where `code` says that it has no room, that lies between `gave` and `gave + refused`.
    DeviceMemory {
        /// The device's row in the plans' device table, which is not the number that its driver
        /// gives it.
        device: u64,
        /// The bytes that the session needs there in all.
        needs: u64,
        /// The bytes that it gave before.
        gave: u64,
        /// The bytes of the buffer that it refused.
        refused: u64,
        /// Why.
        why: String,
        /// The driver's code, if it was the driver that refused.
        code: Option<i32>,
    },
    /// The plans pass the plan verifier but serve no session of this rule.
    Session {
        /// Which check refused.
        why: String,
    },
    /// The plan's device table has no host, or not one device row for each device.
    Table,
    /// A device or one of its libraries did not open.
    Device {
        /// The device's words.
        why: String,
    },
    /// A check of startup refused: of the devices, the stores or the session.
    Startup {
        /// What it found.
        why: String,
        /// The rows, places, contracts or codes it is about; `why` says which.
        numbers: Vec<i64>,
    },
    /// A launch of the plan names code that nothing loaded has.
    NoCode {
        /// Its contract.
        contract: u64,
        /// Its event there.
        event: u64,
        /// Its place in the event.
        launch: u64,
    },
}
