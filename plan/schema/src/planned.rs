//! **What a plan builder says of the plans that it made** ([`PlannedDeployment`]), and what it is
//! asked for ([`Placement`], [`CopyPages`]). A server's start reads this and names no planner: what
//! each plan runs for, which buffers outlive a plan invocation, and which stores of pages there
//! are. Nothing here is trusted. The plan verifier judges the plans by their own data, and the
//! start refuses uses that do not fit them.
use crate::data::{AffineWire, AssertWire, DeploymentWire, FamilyWire};
use crate::ids::BufferIxWire;
use crate::origin::DeclarationOriginWire;
use crate::token_step::ProposingPlanLayout;

/// Where the plans run and what room they have there: the devices, the rows of a page, the pages,
/// and the request slots.
#[derive(Clone, Debug)]
pub struct Placement {
    /// The device kind the catalog matches, for example `hip:gfx90a:64`.
    pub device_kind: String,
    /// The backend's long id for the device table, for example `hip:gfx90a`.
    pub backend: String,
    /// The devices, in rank order.
    pub devices: Vec<u64>,
    /// Rows a page holds.
    pub rows_per_page: u64,
    /// The pages of each store of pages, in the order in which the model lists those stores.
    pub pages: Vec<u64>,
    /// The engine's request slots: the most requests held at once.
    pub slots: u64,
    /// The units of each store of states, if the target keeps more than its plan invocations need.
    /// `None`: as many as they need.
    pub recurrent_states: Option<u64>,
    /// The digest of the backend's copy code, for the upload unit.
    pub copy_digest: Vec<u8>,
    /// The digest of the host's copy code, for the host unit that fills the staging slot.
    pub host_copy_digest: Vec<u8>,
    /// The digest of the reading host's code, for the host unit that reads an output copied back.
    pub host_read_digest: Vec<u8>,
    /// The digest of the host's slice kernel, for the host unit that cuts a device's part out of a
    /// weight.
    pub host_slice_digest: Vec<u8>,
}

/// The plans that copy pages between the GPUs and host memory, by how many pages one of them
/// copies. Both lists are empty for a server without such memory.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct CopyPages {
    /// One plan to the host for each of these numbers.
    pub offload: Vec<u64>,
    /// One plan back for each of these. One of them has to be 1.
    pub restore: Vec<u64>,
}

/// A deployment, with what its builder says of it.
#[derive(Clone)]
pub struct PlannedDeployment {
    /// The plans.
    pub deployment: DeploymentWire,
    /// The declaration that each contract of the deployment is an instance of, in the deployment's
    /// order. `None` for a copy, for the host's own work and for a kernel without a declaration.
    pub origins: Vec<Option<DeclarationOriginWire>>,
    /// What the plans are for.
    pub uses: PlanUses,
}

/// What the plans of a deployment, their buffers and their stores of pages are for. Plans go by
/// their index in the deployment.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PlanUses {
    /// The plan that runs once at the start and loads the weights.
    pub load_plan: u64,
    /// Each plan, in the deployment's order.
    pub plans: Vec<PlanUse>,
    /// The stores of pages, in the order in which the plans' entry facts first name their tables.
    pub stores: Vec<PagedStore>,
    /// For each cache of the plans, in the plan verifier's order, the index of its store in
    /// `stores`.
    pub store_of: Vec<u64>,
    /// The plans that propose tokens. `None`: the deployment has none, and then no plan is a
    /// [`PlanPurpose::RunsAfter`].
    pub proposing: Option<Vec<ProposingPlanLayout>>,
}

/// What one plan is for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PlanUse {
    /// When it runs, and what for.
    pub purpose: PlanPurpose,
    /// Its buffers that outlive a plan invocation or take host memory of the start's own. Every
    /// buffer of a GPU that an entry fact names is among them.
    pub buffers: Vec<PlannedBuffer>,
}

/// When a plan runs, and what for. The plan's data has no word for it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlanPurpose {
    /// It runs steps of requests.
    Steps(StepLimits),
    /// It runs steps of requests, some of which read an auxiliary input.
    StepsWithAuxiliaryInput(StepLimits),
    /// It computes the value of an auxiliary input of a request.
    MakesAuxiliaryInput,
    /// It runs after a plan invocation of the plan with this index, which runs steps, and reads
    /// what that one left. It states no value.
    RunsAfter(u64),
    /// It runs no step of a request: it loads weights, writes a table or copies. Which of these,
    /// its units say by the buffers that they write.
    BetweenSteps,
}

/// The most that one execution of a plan may hold.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StepLimits {
    /// The most requests.
    pub requests: u64,
    /// The most steps of all requests together.
    pub steps: u64,
    /// Whether some of its steps may give no output, such as a prompt's before its last: a pick
    /// table names those that give one, or no step of the plan does. `false`: every step gives one.
    pub takes_silent_steps: bool,
    /// The most proposed tokens of one request, after its last accepted token.
    pub proposed_tokens: u64,
    /// Whether a request may take in tokens of its input.
    pub takes_prompts: bool,
    /// Whether a request whose input is in may have a step.
    pub takes_answers: bool,
}

/// A buffer of a plan. How large it is and where it lies, the plan's frame says.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PlannedBuffer {
    /// The buffer.
    pub buffer: BufferIxWire,
    /// What it is called in messages. Two buffers of two plans, on one device, with one name are
    /// one piece of memory.
    pub name: String,
    /// What is in it. The plan's facts say which value lies there, not that it is a weight or a
    /// page.
    pub holds: BufferContent,
    /// A later plan invocation reads it, and no fact says so.
    pub read_later: bool,
}

/// What a buffer has in it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BufferContent {
    /// A piece of every page of the model's store with this number.
    Pages(u64),
    /// A piece of every recurrent state of the model's store with this number.
    States(u64),
    /// The table that names each request's pages in the model's store with this number.
    BlockTable(u64),
    /// A weight on a GPU, or its part there, that a copy of the load plan fills.
    Weight,
    /// Anything else that a later plan invocation finds on its device.
    Kept,
    /// The whole weight of this node in host memory, from which the load plan copies.
    WholeWeight(u64),
    /// Host memory that one copy to a GPU reads, filled just before it.
    UploadSlot,
    /// A piece of a page or of a recurrent state in host memory.
    HostCache,
}

/// One store of pages, as the plans use it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PagedStore {
    /// The store's number in the model.
    pub store: u64,
    /// The role of the table that names each request's pages in it.
    pub table: String,
    /// The bytes of that table on one device.
    pub table_bytes: u64,
    /// The number of its pages.
    pub units: u64,
    /// How many of them, from page 0 on, no request is given: 1 where a kernel loads that page
    /// whatever its list says, else 0.
    pub reserved_pages: u64,
    /// In how many equal parts their memory lies, a part on each chip of a mesh, 1 where it is one
    /// piece.
    pub parts: u64,
    /// The rows of a page.
    pub cells: u64,
    /// The bytes of a page on one device, in all regions of the store.
    pub unit_bytes: u64,
    /// How many steps of it a step reads, itself among them. `None`: all.
    pub back: Option<u64>,
    /// Whether a network that proposes tokens keeps its rows in its pages.
    pub pass_rows: bool,
}

/// The buffers that a fact names: those of a stored value's cells and of every word.
pub fn fact_buffers(a: &AssertWire) -> Vec<BufferIxWire> {
    let words = |a: &AffineWire| a.words.iter().map(|(_, w)| w.buffer).collect::<Vec<_>>();
    let family = |f: &FamilyWire| {
        f.guards
            .iter()
            .chain([&f.value])
            .flat_map(words)
            .collect::<Vec<_>>()
    };
    match a {
        AssertWire::Stores { view, .. } => {
            let cells = view.cells.iter().map(|c| c.buffer);
            cells
                .chain(
                    view.guards
                        .iter()
                        .chain(view.cells.iter().map(|c| &c.offset))
                        .flat_map(words),
                )
                .collect()
        }
        AssertWire::AllHold {
            guards,
            conclusion: value,
            ..
        }
        | AssertWire::Distinct { guards, value, .. } => {
            guards.iter().chain([value]).flat_map(words).collect()
        }
        AssertWire::Apart { left, right } => [left, right].into_iter().flat_map(family).collect(),
    }
}
