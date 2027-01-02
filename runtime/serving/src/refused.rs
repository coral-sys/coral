//! Why something was refused, in words for the operator: the checked crates' refusals as text and
//! numbers. Nothing is decided by these, so no contract says what they hold. Beside
//! them [`TargetNotOpened`]: whether the GPUs of a refused startup came to rest, by which a server
//! chooses how its process ends.
use crate::names::{device_fault_out, fault_at_out};
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{BufferIx, ContractIx, UnitIx};
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::{not_waited, nothing_filled, OriginData};
use coral_plan_schema::open::{HostPieceWire, OpenRefusedWire, SiteWire};
use coral_runtime_plugin::plugin::backend::{place_at, Fault, FaultAt};
use coral_runtime_plugin::plugin::checkpoint::file::FileError;
use coral_runtime_plugin::plugin::checkpoint::FormatError;
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::joined::{CommsRefusal, GroupRefusal};
use coral_runtime_plugin::plugin::open::{DevicesRefused, UnclosedDevice, HeldWhy, DeviceInitError};
use coral_runtime_plugin::plugin::open_check::DeviceRefusal;
use coral_runtime_plugin::plugin::target::TargetRefused;
use coral_runtime_execution::session::opened::{LimitCause, LoadIntsCause, OpenFault};
use coral_runtime_execution::session::opened_plans::OpenRefusal;
use coral_runtime_execution::session::startup::VerifiedStartupError;
use coral_runtime_runner::host_memory::{piece_name, HostFull};
use coral_runtime_requests::FaultWire;
use vstd::prelude::*;
use vstd::string::StringExecFns;

verus! {

/// **Why a target did not open, and whether every GPU that was open came to rest.** Its fields are
/// private and there is no conversion from a refusal's words, so each refusal says what became of
/// the GPUs: none was asked for yet (`before_any_gpu`), all were closed at once (`after_close`), or
/// some are held, which startup of the GPUs alone says (`with_held`, private to this file).
#[derive(Debug)]
pub struct TargetNotOpened {
    why: Box<OpenRefusedWire>,
    closed: Result<(), FaultWire>,
}

impl TargetNotOpened {
    /// `Ok`: no GPU was open, or each that was has been closed and came to rest. `Err`: one did
    /// not, or nobody knows it.
    pub closed spec fn closed(&self) -> Result<(), FaultWire> {
        self.closed
    }

    /// The refusal `why` of a startup that has not asked for a GPU yet: called before
    /// `ServedTarget::openers` alone.
    pub(crate) fn before_any_gpu(why: OpenRefusedWire) -> (n: TargetNotOpened)
        ensures
            n.closed() is Ok,
    {
        TargetNotOpened { why: Box::new(why), closed: Ok(()) }
    }

    /// The refusal `why` once every GPU was open; `r` is the close of all of them.
    pub(crate) fn after_close(why: OpenRefusedWire, r: Result<Closed, FaultAt>) -> (n:
        TargetNotOpened)
        ensures
            n.closed() is Ok <==> r is Ok,
    {
        let closed = match r {
            Ok(_closed) => Ok(()),
            Err(f) => Err(fault_at_out(f)),
        };
        TargetNotOpened { why: Box::new(why), closed }
    }

    /// The refusal `why` of a startup that closed its GPUs itself. `held`: what is known of one
    /// that did not come to rest; `None`: each did. Private to this file: `devices` and `target`
    /// alone know it, by what verified startup says is held.
    fn with_held(why: OpenRefusedWire, held: Option<FaultWire>) -> (n: TargetNotOpened)
        ensures
            n.closed() is Ok <==> held is None,
    {
        let closed = match held {
            None => Ok(()),
            Some(fault) => Err(fault),
        };
        TargetNotOpened { why: Box::new(why), closed }
    }

    /// Why, and what became of the GPUs.
    pub fn into_parts(self) -> (r: (OpenRefusedWire, Result<(), FaultWire>))
        ensures
            r.1 == self.closed(),
    {
        (*self.why, self.closed)
    }
}

/// `v` with `x` at its end. Lists are pushed, because the check of this crate refuses `vec![x]`: it
/// calls a function of Rust with a `requires`.
pub(crate) fn with<T>(v: Vec<T>, x: T) -> Vec<T> {
    let mut v = v;
    v.push(x);
    v
}

/// A list of one.
pub(crate) fn one<T>(x: T) -> Vec<T> {
    with(Vec::new(), x)
}

/// A list of two.
pub(crate) fn two<T>(x: T, y: T) -> Vec<T> {
    with(one(x), y)
}

/// `why`, then what fault `f` says, and its numbers after `numbers`: the launch or copy pair that
/// it is about, and the driver's code.
pub(crate) fn with_fault(why: &str, numbers: Vec<i64>, f: &Fault) -> (String, Vec<i64>) {
    let mut numbers = numbers;
    let mut said = why.to_owned().concat(": ").concat(f.reason);
    if let Some(at) = f.index {
        said = said.concat(", its place in the call");
        numbers.push(at as i64);
    }
    if let Some(code) = f.code() {
        said = said.concat(", the driver's code");
        numbers.push(code as i64);
    }
    (said, numbers)
}

/// What is wrong with a checkpoint file.
pub(crate) fn file_text(e: &FileError) -> &'static str {
    match e {
        FileError::Digest => "its digest is not the pinned one",
        FileError::Format(
            FormatError::Header,
        ) => "its header does not read, or does not end where the file was cut",
        FileError::Format(FormatError::DuplicateName) => "it lists a tensor twice",
        FileError::Format(FormatError::Layout) => "its tensors do not fill its data exactly",
    }
}

/// The name of a check of the plan.
fn rule_text(r: &Rule) -> &'static str {
    match r {
        Rule::Model => "Model",
        Rule::InputBounds => "InputBounds",
        Rule::Admissible => "Admissible",
        Rule::LawsMatch => "LawsMatch",
        Rule::Order => "Order",
        Rule::Devices => "Devices",
        Rule::Capture => "Capture",
        Rule::BodiesNotLeaves => "BodiesNotLeaves",
        Rule::Bindings => "Bindings",
        Rule::ReachingDefs => "ReachingDefs",
        Rule::ExactLens => "ExactLens",
        Rule::PadSlices => "PadSlices",
        Rule::Conflicts => "Conflicts",
        Rule::Contract => "Contract",
        Rule::KeyForms => "KeyForms",
        Rule::KernelDeclared => "KernelDeclared",
    }
}

/// The kind of a policy table's specs.
fn kind_text(k: &SpecKind) -> &'static str {
    match k {
        SpecKind::Op => "op",
        SpecKind::Codec => "number format",
        SpecKind::Law => "rewrite law",
        SpecKind::Partition => "partition law",
        SpecKind::Decode => "decode rule",
    }
}

/// A library's refusal.
fn library_out(
    why: &'static str,
    kind: &'static str,
    id: String,
    numbers: Vec<u64>,
) -> OpenRefusedWire {
    OpenRefusedWire::Library { why: why.to_owned(), kind: kind.to_owned(), id, numbers }
}

/// What a library refused.
fn library(e: LibraryRefusal) -> OpenRefusedWire {
    let no_id = String::new();
    match e {
        LibraryRefusal::TooManyPlugins(k) => library_out(
            "more plugins than a word counts",
            kind_text(&k),
            no_id,
            Vec::new(),
        ),
        LibraryRefusal::RepeatedId(k, id) => library_out(
            "two plugins with one id",
            kind_text(&k),
            id,
            Vec::new(),
        ),
        LibraryRefusal::SpecCount { kind, specs, named } => {
            library_out(
                "the table has another length than what it names",
                kind_text(&kind),
                no_id,
                two(specs as u64, named as u64),
            )
        },
        LibraryRefusal::UnknownId(k, row, id) => library_out(
            "no plugin has the spec's id",
            kind_text(&k),
            id,
            one(row as u64),
        ),
        LibraryRefusal::WordsRefused(k, row, id) => library_out(
            "the plugin refuses the spec's words",
            kind_text(&k),
            id,
            one(row as u64),
        ),
        LibraryRefusal::OpKindDiffers(row, id) => library_out(
            "the op's kind is not the graph's",
            "op",
            id,
            one(row as u64),
        ),
        LibraryRefusal::RepeatedKey(k, a, b) => library_out(
            "two specs with one key",
            kind_text(&k),
            no_id,
            two(a as u64, b as u64),
        ),
        LibraryRefusal::NoSuchNode(row) => library_out(
            "the law's node is not in the graph",
            "rewrite law",
            no_id,
            one(row as u64),
        ),
        LibraryRefusal::LawRefused(k, row, id, cause) => library_out(
            cause,
            kind_text(&k),
            id,
            one(row as u64),
        ),
        LibraryRefusal::NoDecodeRule => library_out(
            "the deployment lists none",
            "decode rule",
            no_id,
            Vec::new(),
        ),
        LibraryRefusal::DecodeMismatch(row, id, cause) => library_out(
            cause,
            "decode rule",
            id,
            one(row as u64),
        ),
    }
}

/// The unit's number.
fn unit_number(x: Option<UnitIx>) -> Option<u64> {
    Some(x?.0)
}

/// The contract's number.
fn contract_number(x: Option<ContractIx>) -> Option<u64> {
    Some(x?.0)
}

/// The buffer's number.
fn buffer_number(x: Option<BufferIx>) -> Option<u64> {
    Some(x?.0)
}

/// The node's number.
fn node_number(x: Option<NodeIx>) -> Option<u64> {
    Some(x?.0)
}

/// `cause`, with the name of the kernel whose declaration contract `contract` comes from where the
/// cause is what the kernel reads, or a fault of the declaration itself (`declared`): its author
/// knows it by that name.
fn with_kernel(
    cause: &'static str,
    declared: bool,
    contract: Option<ContractIx>,
    origins: &[Option<OriginData>],
) -> String {
    let mut why = cause.to_owned();
    if !declared && !same_text(cause, nothing_filled()) && !same_text(cause, not_waited()) {
        return why;
    }
    if let Some(c) = contract {
        if c.0 < origins.len() as u64 {
            if let Some(o) = &origins[c.0 as usize] {
                why.append(" (kernel `");
                why.append(o.name.as_str());
                why.append("`)");
            }
        }
    }
    why
}

/// What the plan verifier refused. `origins`: where each contract of the plan comes from.
pub(crate) fn plan(e: Refusal, origins: &[Option<OriginData>]) -> OpenRefusedWire {
    match e {
        Refusal::Failed { rule, cause, site, values } => {
            let why = with_kernel(
                cause,
                matches!(rule, Rule::KernelDeclared),
                site.contract,
                origins,
            );
            let site = SiteWire {
                plan: site.plan,
                unit: unit_number(site.unit),
                contract: contract_number(site.contract),
                buffer: buffer_number(site.buffer),
                port: site.port,
                node: node_number(site.node),
            };
            OpenRefusedWire::Plan {
                rule: rule_text(&rule).to_owned(),
                why,
                site: Box::new(site),
                values,
            }
        },
        Refusal::Unsupported(cause) => {
            let site = SiteWire {
                plan: None,
                unit: None,
                contract: None,
                buffer: None,
                port: None,
                node: None,
            };
            OpenRefusedWire::Plan {
                rule: "Unsupported".to_owned(),
                why: cause.to_owned(),
                site: Box::new(site),
                values: Vec::new(),
            }
        },
        Refusal::Library(e) => library(e),
    }
}

/// Plan `q` of `d` takes more memory than the host has.
pub(crate) fn host_memory(d: &DeploymentData, q: usize, full: HostFull) -> OpenRefusedWire
    requires
        q < d.plans@.len(),
{
    let mut largest: Vec<HostPieceWire> = Vec::new();
    let mut i: usize = 0;
    while i < full.largest.len()
        invariant
            q < d.plans@.len(),
            i <= full.largest@.len(),
        decreases full.largest@.len() - i,
    {
        let p = full.largest[i];
        let (holds, number) = piece_name(d, q, p.alloc);
        largest.push(HostPieceWire { bytes: p.bytes, holds: holds.to_owned(), number });
        i += 1;
    }
    OpenRefusedWire::HostMemory { needs: full.needs, has: full.has, largest }
}

/// The places whose device is held until the process ends, by what its own close said or failed to
/// say: each of `held`, in its order.
fn may_be_held(x: &DeviceInitError) -> (r: Vec<i64>)
    ensures
        r@.len() == x.held@.len(),
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] r@[i] == x.held@[i].at as i64,
{
    let mut r: Vec<i64> = Vec::new();
    let mut i: usize = 0;
    while i < x.held.len()
        invariant
            i <= x.held@.len() && r@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] r@[k] == x.held@[k].at as i64,
        decreases x.held@.len() - i,
    {
        r.push(x.held[i].at as i64);
        i += 1;
    }
    r
}

/// What the wire says of a held device: `device` is its place, where it is known that the fault is
/// its own.
fn held_fault_out(why: HeldWhy, device: Option<u32>) -> FaultWire {
    match why {
        HeldWhy::Failed(Some(f)) => device_fault_out(f, device),
        HeldWhy::Failed(None) => FaultWire::Device { cause: None },
        HeldWhy::Panicked => FaultWire::Panicked,
    }
}

/// What is told of `held`, the devices that did not come to rest: that a thread panicked, if one
/// did, else the first one's fault. Its place is told when it is the only one: a close of several
/// devices together does not say whose fault it gives.
#[allow(clippy::len_zero, reason = "vstd says nothing of a slice's is_empty")]
fn fault_of(held: &[UnclosedDevice]) -> (f: Option<FaultWire>)
    ensures
        f is None <==> held@.len() == 0,
{
    if held.len() == 0 {
        return None;
    }
    let mut i: usize = 0;
    while i < held.len()
        decreases held@.len() - i,
    {
        if let HeldWhy::Panicked = held[i].why {
            return Some(FaultWire::Panicked);
        }
        i += 1;
    }
    let device = if held.len() == 1 {
        place_at(held[0].at)
    } else {
        None
    };
    Some(held_fault_out(held[0].why, device))
}

/// The GPUs at `places` of `at`, their ordinals, for the operator: ` (GPU 0, GPU 3)`.
fn named(places: &[UnclosedDevice], at: &[u32]) -> String {
    let mut text = " (".to_owned();
    let mut i: usize = 0;
    while i < places.len()
        decreases places@.len() - i,
    {
        if i > 0 {
            text = text.concat(", ");
        }
        if places[i].at < at.len() {
            text = text.concat("GPU ").concat(at[places[i].at].to_string().as_str());
        }
        i += 1;
    }
    text.concat(")")
}

/// What startup of the devices `at` refused, the fault of the close of those that had joined, if
/// there was one, and which are held: their places among the numbers, and their ordinals in the
/// words. The words end with the file that the refusal is about.
pub(crate) fn devices(x: DeviceInitError, at: &[u32]) -> (r: TargetNotOpened)
    ensures
        r.closed() is Ok <==> x.held@.len() == 0,
{
    let mut held = may_be_held(&x);
    let fault_held = fault_of(x.held.as_slice());
    let fault = match x.start {
        Some(s) => {
            let end = *s;
            end.closed.err()
        },
        None => None,
    };
    let (why, numbers): (&'static str, Vec<i64>) = match x.why {
        DevicesRefused::Device { why, at } => {
            let why = match why {
                DeviceRefusal::UnknownDevice => "the deployment registers no such device id: the id",
                DeviceRefusal::NotADevice => "the id is no device's: the id",
                DeviceRefusal::OtherTarget => "the plan's device is for another target than the device reports: its id",
                DeviceRefusal::NotAHost => "the id is no host's: the id",
                DeviceRefusal::OtherCopyCode => "a contract copies between devices with other code than the backend's: the contract",
            };
            (why, one(at as i64))
        },
        DevicesRefused::RegisteredTwice { device_id } => (
            "the device id is registered already: the id",
            one(device_id as i64),
        ),
        DevicesRefused::Group { why } => match why {
            GroupRefusal::OpenedTwice { first, second } => (
                "two opened devices are one device of the plan: their places",
                two(first as i64, second as i64),
            ),
            GroupRefusal::NotOpened { device_id } => (
                "a device of the plan was not opened: its id",
                one(device_id as i64),
            ),
            GroupRefusal::Comms { why } => match why {
                CommsRefusal::Handles => (
                    "there are not as many opened devices as devices of the plan",
                    Vec::new(),
                ),
                CommsRefusal::NotWhole { comm } => (
                    "the devices that joined a communicator are not one whole group, each at its own rank: the communicator",
                    one(comm as i64),
                ),
                CommsRefusal::SharedId { comm, other } => (
                    "two communicators are one vendor group: the communicators",
                    two(comm as i64, other as i64),
                ),
                CommsRefusal::NoHandle { comm, device } => (
                    "a collective runs on a device that was not opened: its communicator, the device",
                    two(comm as i64, device as i64),
                ),
                CommsRefusal::NotJoined { comm, device } => (
                    "a collective runs on a communicator that its device did not join: the communicator, the device",
                    two(comm as i64, device as i64),
                ),
                CommsRefusal::OtherRank { comm, device } => (
                    "a collective names another rank than its device joined at: its communicator, the device",
                    two(comm as i64, device as i64),
                ),
                CommsRefusal::IdleRank { comm } => (
                    "a collective does not have one launch for each rank of its communicator: the communicator",
                    one(comm as i64),
                ),
            },
        },
        DevicesRefused::Vendor { at, code } => match fault {
            None => ("the vendor's call failed: place, code", two(at as i64, code as i64)),
            Some(_) => (
                "the vendor's call failed, and then the close of the devices that had joined failed too: place, code",
                two(at as i64, code as i64),
            ),
        },
        DevicesRefused::Panicked { at } => match fault {
            None => ("startup panicked: the place", one(at as i64)),
            Some(_) => (
                "startup panicked, and then the close of the devices that had joined failed: the place",
                one(at as i64),
            ),
        },
    };
    let (mut why, mut numbers) = match &fault {
        Some(f) => with_fault(why, numbers, f),
        None => (why.to_owned(), numbers),
    };
    if !held.is_empty() {
        why =
        why.concat(", and each place whose device is held until the process ends").concat(
            named(x.held.as_slice(), at).as_str(),
        );
        numbers.append(&mut held);
    }
    if let Some(name) = &x.file {
        why = why.concat("; it was loading ").concat(name.as_str());
    }
    TargetNotOpened::with_held(OpenRefusedWire::Startup { why, numbers }, fault_held)
}

/// What a target refused, and whether a device that it had opened is held.
pub(crate) fn target(e: TargetRefused) -> (r: TargetNotOpened)
    ensures
        r.closed() is Ok <==> (match e {
            TargetRefused::Files { held, .. } => held is None,
            TargetRefused::Device { held, .. } => held is None,
        }),
{
    let (why, held) = match e {
        TargetRefused::Files { group, why, held } => (OpenRefusedWire::Files { group, why }, held),
        TargetRefused::Device { why, held } => (OpenRefusedWire::Device { why }, held),
    };
    match held {
        Some(x) => TargetNotOpened::with_held(why, Some(held_fault_out(x.why, place_at(x.at)))),
        None => TargetNotOpened::with_held(why, None),
    }
}

/// What the check of the checkpoint against the model and the load plan refused.
fn checkpoint(e: OpenFault) -> OpenRefusedWire {
    use coral_runtime_runner::loader::{WeightSourceFault, CheckpointWeightsRefusal};
    let (why, numbers): (&'static str, Vec<u64>) = match e {
        OpenFault::Weights(CheckpointWeightsRefusal::FileCount) => (
            "not as many files as pins",
            Vec::new(),
        ),
        OpenFault::Weights(CheckpointWeightsRefusal::File(f)) => (
            "a file is not the one pinned at its place: the file",
            one(f as u64),
        ),
        OpenFault::Weights(CheckpointWeightsRefusal::Order(f)) => (
            "a file does not list its tensors in rising order of their names: the file",
            one(f as u64),
        ),
        OpenFault::Weights(CheckpointWeightsRefusal::Source(i, p, why)) => (
            match why {
                WeightSourceFault::Tensor(
                    _,
                ) => "no one tensor is the one that the model names: the weight source and the place in its list",
                WeightSourceFault::Codec => "no linked number format reads the weight: the weight source and the place in its list",
                WeightSourceFault::Width => "the number format does not read one stored cell: the weight source and the place in its list",
                WeightSourceFault::NotFinite => "a weight has an element that is an infinity or a NaN, or that its number format does not have: the weight source and the place in its list",
                WeightSourceFault::FinitenessUnknown => "the number format cannot say whether an element is finite: the weight source and the place in its list",
                WeightSourceFault::Blocks => "the scales are not one tensor for each tensor of codes with a scale a block, or a codes' tensor is empty: the weight source and the place in its list",
                WeightSourceFault::Above(
                    _,
                ) => "a weight has an element that is too large: the weight source and the place in its list",
                WeightSourceFault::Repeated(
                    _,
                ) => "a weight source names one tensor twice: the weight source and the two places in its list",
            },
            match why {
                WeightSourceFault::Repeated(q) => with(two(i as u64, q as u64), p as u64),
                _ => two(i as u64, p as u64),
            },
        ),
        OpenFault::Weights(CheckpointWeightsRefusal::Scales(i, p, _)) => (
            "a tensor of scales was refused (no one tensor, named twice, no format that reads it, or a scale too large or no number): the weight source and the place in its list of scales",
            two(i as u64, p as u64),
        ),
        OpenFault::NoLoadPlan => (
            "the deployment has no plan of the load plan's number",
            Vec::new(),
        ),
        OpenFault::Entry(i, cause) => {
            let why =
                "an entry fact of the load plan is no weight as its file stores it (".to_owned().concat(
            cause.to_string().as_str()).concat("): the fact");
            return OpenRefusedWire::Checkpoint { why, numbers: one(i as u64) };
        },
        OpenFault::Shared(i, j) => (
            "two entry facts of the load plan may share bytes: the facts",
            two(i as u64, j as u64),
        ),
        OpenFault::NotLoaded { plan, .. } => (
            "a value that lasts from the load on is not stated by the load plan: the plan that reads it",
            one(plan),
        ),
        OpenFault::LastsOnHost { plan, fact } => (
            "a value that lasts from the load on is read from host memory: the plan and the fact",
            two(plan as u64, fact as u64),
        ),
        OpenFault::LoadInts { unit, cause } => (
            match cause {
                LoadIntsCause::Shape => "a unit of the load plan states integers of a copy that does not copy one buffer whole: the unit",
                LoadIntsCause::Fill => "a unit of the load plan states integers of a copy, and nothing says what fills its source: the unit",
                LoadIntsCause::Weight => "a unit of the load plan states integers of a copy of a weight: the unit",
                LoadIntsCause::Fact => "a unit of the load plan states an integer of a copy that zeros do not give: the unit",
            },
            one(unit as u64),
        ),
        OpenFault::Limit(LimitCause::Above { weight_index: row, tensor, element, .. }) => (
            "a weight has an element that is larger than an operator takes: the weight source, the tensor's place in its list and the element",
            with(two(row as u64, tensor as u64), element as u64),
        ),
        OpenFault::Limit(LimitCause::NotAWeight { limited_input: at, .. }) => (
            "an operator takes only a weight at an input that is another value: the node, two numbers",
            two(at.base as u64, at.sub as u64),
        ),
        OpenFault::Limit(LimitCause::NoInput { limited_input: at }) => (
            "a node lacks an input that its operator names: the node, two numbers",
            two(at.base as u64, at.sub as u64),
        ),
        OpenFault::Limit(LimitCause::Unsaid { limited_input: at }) => (
            "a node has an input of which its operator says nothing: the node, two numbers",
            two(at.base as u64, at.sub as u64),
        ),
        OpenFault::Limit(LimitCause::Unsupported { weight_index: row, .. }) => (
            "the number format cannot say how large a weight is that an operator limits: the weight source",
            one(row as u64),
        ),
        OpenFault::Limit(LimitCause::Scaled { weight_index: row }) => (
            "an operator limits a weight that is stored as codes and scales: the weight source",
            one(row as u64),
        ),
        OpenFault::Limit(LimitCause::Tables) => (
            "the rewritten graph or the operator table cannot be read",
            Vec::new(),
        ),
        OpenFault::LeafLength(n) => ("a leaf is not as long as its values: the node", one(n.0)),
    };
    OpenRefusedWire::Checkpoint { why: why.to_owned(), numbers }
}

/// What the engine's startup refused: which check in words, and after it what the check found, as
/// the engine names it.
pub(crate) fn startup(e: VerifiedStartupError) -> OpenRefusedWire {
    let why: &'static str = match e {
        VerifiedStartupError::Plans(OpenRefusal::CheckpointLoad(f)) => return checkpoint(f),
        VerifiedStartupError::Plans(
            OpenRefusal::ClientLeaf(_),
        ) => "a client leaf is not as long as the values it is given",
        VerifiedStartupError::Plans(_) => "a plan has no form that a record of the session can run",
        VerifiedStartupError::Rule(_) => "the decode table gives no rule of this session's kind",
        VerifiedStartupError::Group(
            _,
        ) => "a node reads its step's whole group, and the decode rule names no kind of input whose places are one",
        VerifiedStartupError::Format(_) => "a kind of value may have bytes that mean nothing",
        VerifiedStartupError::Windows(
            _,
        ) => "a node reads over a window what an earlier step may not hold",
        VerifiedStartupError::Edges(_) => "a port's key stands for another edge than the rule's",
        VerifiedStartupError::Stages(
            _,
        ) => "a stage does not serve what a plan's records name with it",
        VerifiedStartupError::Outputs => "a leaf has no value from the rule, or a plan's output is not one host read of integer words",
        VerifiedStartupError::Counts(
            _,
        ) => "several GPUs each make one decision, and the host would not hear that they decided differently",
    };
    OpenRefusedWire::Session {
        why: why.to_owned().concat(" (").concat(e.to_string().as_str()).concat(")"),
    }
}

} // verus!
#[cfg(test)]
mod says_why;

#[cfg(test)]
mod tests {
    use super::{fault_of, UnclosedDevice, HeldWhy};
    use coral_runtime_plugin::plugin::backend::{Fault, FaultKind};
    use coral_runtime_requests::FaultWire;

    /// A panic is told before any fault, wherever it stands; else the first one's fault is, also
    /// when none was kept. A device is named when it is the only one that is held.
    #[test]
    fn a_panic_is_told_before_a_fault() {
        use HeldWhy::{Failed, Panicked};
        let held_fault_out = |whys: &[HeldWhy]| {
            fault_of(
                &whys
                    .iter()
                    .enumerate()
                    .map(|(i, why)| UnclosedDevice {
                        at: i + 2,
                        why: *why,
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let lost = |code| Failed(Some(Fault::driver(FaultKind::Device, code)));
        let of = |whys: &[HeldWhy]| match held_fault_out(whys) {
            Some(FaultWire::Device { cause: Some(c) }) => (c.device, c.code),
            other => panic!("no device's cause: {other:?}"),
        };
        assert_eq!(held_fault_out(&[]), None);
        assert_eq!(of(&[lost(719)]), (Some(2), Some(719)));
        assert_eq!(of(&[lost(719), lost(999)]), (None, Some(719)));
        assert_eq!(
            held_fault_out(&[Failed(None), lost(999)]),
            Some(FaultWire::Device { cause: None })
        );
        for one in [[Panicked, lost(719)], [lost(719), Panicked]] {
            assert_eq!(held_fault_out(&one), Some(FaultWire::Panicked), "{one:?}");
        }
    }
}
