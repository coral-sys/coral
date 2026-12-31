//! **A certified deployment of a device table and no plan**, and its devices opened
//! ([`open_table`]), for tests that open devices and serve nothing. A test of a crate below this
//! one takes this file in with `#[path]`: it names the plan verifier, coral-runtime-plugin, and
//! coral-plan-dataflow for the library's empty list of kept state.
use coral_graph_ir::list;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound};
use coral_spec::model::graph::OpKind;
use coral_graph_ir::data::{
    GraphData, PaddingSpecData, InputData, NodeData, NodeIdData, OpKindData, PickData,
    RegisteredSpec,
};
use coral_plan_ir::data::{DeploymentData, DeviceData, DeviceKindData, PolicyData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::model::{LeafCodecData, ModelData};
use coral_plan_ir::plugin::kernels::{NamesKernels, NoKernels};
use coral_plan_ir::plugin::library::FormatData;
use coral_plan_ir::plugin::Library;
use coral_plan_ir::refusal::Refusal;
use coral_plan_dataflow::stores::KeepsStores;
use coral_plan_verifier::verify::{verify_deployment, VerifiedDeployment};
use coral_runtime_plugin::plugin::joined::{begin_all, GpuCommunicators};
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_runtime_plugin::plugin::arena::{Frozen, StartupArena, ArenaRefusedAndClosed, SealedArena};
use coral_runtime_plugin::plugin::backend::{Backend, DevRange};
use coral_runtime_plugin::plugin::host::HostSide;
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_runtime_plugin::plugin::open::{
    BackendOpener, DevicesRefused, OpenedDevices, OpenedParts, AtDevice, DeviceInitError,
};
use coral_runtime_plugin::plugin::registration::RegisteredSession;
use vstd::prelude::Ghost;

/// Op 1 of the table's model: it keeps its input's length, and says no more. No proof reads it.
pub struct SameLength;

impl Named for SameLength {
    fn id_exec() -> &'static str {
        "test/same-length"
    }
}

impl OpSpec for SameLength {
    fn ports_exec() -> (Vec<PortBound>, Option<PortBound>) {
        (vec![PortBound::Unlimited], None)
    }

    fn class_exec(_: &[u64]) -> Option<OpClass> {
        Some(OpClass::Rounded)
    }

    fn meaning_exec() -> [u8; 32] {
        [0; 32]
    }

    fn out_len(_: &[u64], lens: &[u64]) -> Option<u64> {
        lens.first().copied()
    }

    fn check(_: &[u64]) -> Option<OpKind> {
        Some(OpKind::Continuous)
    }
}

/// The row that names it.
fn same_length() -> RegisteredSpec {
    RegisteredSpec {
        id: "test/same-length".to_string(),
        attributes: vec![],
    }
}

/// The library of the table's model: op 0 is the client's input; op 1 keeps its input's length.
pub struct TableLibrary;

impl KeepsStores for TableLibrary {
    type Stores = ();
}

impl NamesKernels for TableLibrary {
    type Kernels = NoKernels;
}

impl Library for TableLibrary {
    type Ops = list![SameLength];
    type Laws = ();
    type Codecs = ();
    type Decodes = ();

    fn formats(_: &DeploymentData) -> Option<Vec<FormatData>> {
        Some(vec![])
    }

    fn check(_: &DeploymentData) -> Result<(), Refusal> {
        Ok(())
    }
}

/// The deployment of the table `rows`: one machine, a graph of the client's input and one op, no
/// contract and no plan.
fn table(rows: &[Option<&str>]) -> DeploymentData {
    let spec = || RegisteredSpec {
        id: String::new(),
        attributes: vec![],
    };
    let input = InputData {
        source: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![spec(), same_length()],
            codecs: vec![],
            decode: vec![spec()],
            laws: vec![],
            parts: vec![],
        },
        devices: (rows.iter().enumerate())
            .map(|(i, r)| DeviceData {
                node: 0,
                kind: r.map_or(DeviceKindData::Host, |b| DeviceKindData::Device {
                    backend: b.to_string(),
                }),
                ordinal: rows[..i].iter().filter(|x| *x == r).count() as u64,
            })
            .collect(),
        reference_graph: GraphData {
            nodes: vec![
                NodeData {
                    op: 0,
                    inputs: vec![],
                },
                NodeData {
                    op: 1,
                    inputs: vec![input],
                },
            ],
            kinds: vec![OpKindData::ClientInput, OpKindData::Continuous],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![8, 8],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    }
}

/// A table of `rows` rows whose devices, all of target `target`, are at `devices`; every other row
/// is a host.
pub fn devices_at<'t>(target: &'t str, devices: &[u64], rows: u64) -> Vec<Option<&'t str>> {
    (0..rows)
        .map(|r| devices.contains(&r).then_some(target))
        .collect()
}

/// Gives `use_it` the certified deployment of the device table `rows` (`None`: a host; `Some(t)`: a
/// device of target `t`), which has no plan.
///
/// # Panics
/// The table is no deployment's (a node without a host, say).
#[allow(
    clippy::expect_used,
    reason = "a test helper: a table that is not certified fails the test"
)]
pub fn with_table<R>(
    rows: &[Option<&str>],
    use_it: impl FnOnce(&VerifiedDeployment<'_, TableLibrary>) -> R,
) -> R {
    let d = table(rows);
    let m = ModelData {
        graph: table(rows).reference_graph,
        ops: table(rows).policy.ops,
        decode: table(rows).policy.decode,
        weights: vec![],
        leaves: vec![LeafCodecData {
            node: NodeIx(0),
            codec: RegisteredSpec {
                id: String::new(),
                attributes: vec![],
            },
        }],
    };
    let v = verify_deployment::<TableLibrary>(&m, &d, &[]).expect("a certified table");
    use_it(&v)
}

/// **Opens the devices `openers` as a session would, any number of them**, for the device table
/// `rows`. What it opens has no plan: nothing can be served from it.
///
/// # Errors
/// Verified startup's own refusal; [`open_table_with_refusal`] has the end of the devices that had
/// joined too.
pub fn open_table<B, O>(
    rows: &[Option<&str>],
    openers: Vec<AtDevice<O>>,
) -> Result<OpenedParts<B>, DevicesRefused>
where
    B: Backend + Send + 'static,
    B::Comm: Send,
    O: BackendOpener<B = B> + Send + 'static,
    O::Join: Send,
{
    open_table_with_refusal(rows, openers).map_err(|x| x.why)
}

/// [`open_table`], with all that verified startup's refusal says.
///
/// # Errors
/// Verified startup's own refusal, and what became of each device of a refused start.
pub fn open_table_with_refusal<B, O>(
    rows: &[Option<&str>],
    openers: Vec<AtDevice<O>>,
) -> Result<OpenedParts<B>, DeviceInitError>
where
    B: Backend + Send + 'static,
    B::Comm: Send,
    O: BackendOpener<B = B> + Send + 'static,
    O::Join: Send,
{
    with_table(rows, |v| {
        OpenedDevices::open(v, openers).map(OpenedDevices::into_parts)
    })
}

/// A session after its arena closed: what `freeze` gives back, and the memory given before.
pub struct FrozenSession<B: Backend> {
    /// The handles, as opened.
    pub devs: Vec<B>,
    /// Each one's communicator tokens.
    pub comms: SealedCommunicators<B>,
    /// The host rows' sides, as opened.
    pub sides: Vec<HostSide>,
    /// What the arena says it gave.
    pub sealed: SealedArena,
    /// The session's names of host bytes.
    pub names: HostAddresses,
    /// The device buffers, in the order asked for.
    pub buffers: Vec<DevRange>,
    /// The slots, in the order asked for.
    pub slots: Vec<B::Slot>,
}

/// **The memory of a test's session, all given before anything runs**: only the arena can ask a
/// handle for memory. A buffer is asked for by (handle, length), a slot by (handle, host row,
/// length).
///
/// # Errors
/// The arena's own refusal; the devices were closed.
pub fn given<B: Backend>(
    session: RegisteredSession,
    (devs, comms, hosts): (Vec<B>, SealedCommunicators<B>, Vec<HostSide>),
    buffers: &[(usize, u64)],
    slots: &[(usize, u64, u64)],
) -> Result<FrozenSession<B>, ArenaRefusedAndClosed> {
    let mut arena =
        StartupArena::new(session, (devs, comms), hosts, u64::MAX, Ghost::assume_new())?;
    let (mut bs, mut ss) = (Vec::new(), Vec::new());
    for &(d, len) in buffers {
        let (next, b) = arena.buffer(d, len, 0)?;
        arena = next;
        bs.push(b);
    }
    for &(d, row, len) in slots {
        let (next, s) = arena.slot(d, row, len, false)?;
        arena = next;
        ss.push(s);
    }
    let Frozen {
        devs,
        comms,
        hosts: sides,
        sealed,
        names,
    } = arena.freeze(false)?;
    Ok(FrozenSession {
        devs,
        comms,
        sides,
        sealed,
        names,
        buffers: bs,
        slots: ss,
    })
}

/// Each handle's row of `comms`, out of the seal with no abort begun. **Only an unchecked test can
/// do this**: `open` asks that every one of the handles was asked to abort, and here none was.
///
/// # Panics
/// Only if beginning to abort no handle at all fails, which it cannot.
#[allow(
    clippy::expect_used,
    dead_code,
    reason = "a test helper, which not every test crate uses"
)]
pub fn token_rows<B: Backend>(comms: SealedCommunicators<B>) -> Vec<GpuCommunicators<B>> {
    comms.open(begin_all::<B>(Vec::new()).1.expect("no handle was asked"))
}

/// [`token_rows`], each as its tokens.
#[allow(dead_code, reason = "a test helper, which not every test crate uses")]
pub fn unsealed<B: Backend>(comms: SealedCommunicators<B>) -> Vec<Vec<B::Comm>> {
    token_rows(comms)
        .into_iter()
        .map(GpuCommunicators::into_all)
        .collect()
}

/// `rows` under one seal again.
#[allow(dead_code, reason = "a test helper, which not every test crate uses")]
pub fn sealed<B: Backend>(rows: Vec<GpuCommunicators<B>>) -> SealedCommunicators<B> {
    let mut all = SealedCommunicators::<B>::none();
    rows.into_iter().for_each(|row| all.push(row));
    all
}

/// The `N` items of `v`.
///
/// # Panics
/// It has another number of items.
#[allow(
    clippy::panic,
    reason = "a test helper: another number of items fails the test"
)]
pub fn all<T, const N: usize>(v: Vec<T>) -> [T; N] {
    let n = v.len();
    <[T; N]>::try_from(v).unwrap_or_else(|_| panic!("{n} items, not {N}"))
}
