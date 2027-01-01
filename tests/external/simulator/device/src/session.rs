//! **A session on a machine, opened through Coral's own start**: a deployment that Coral's verifier
//! accepted, `OpenedDevices::open` for the handles, `StartupArena` for the memory. Nobody else can
//! make a handle's row or the right to ask it for memory.
//!
//! The deployment is a table of devices and no plan, and its library is this file's: so the session
//! says nothing of any model.
use crate::backend::{Opener, Slot, Whole, TARGET};
use crate::kernels::{bytes_of, words_of};
use crate::machine::Machine;
use coral_graph_ir::list;
use coral_op_dense::gelu::GeluTanh;
use coral_graph_ir::data::{
    GraphData, PaddingSpecData, InputData, NodeData, NodeIdData, OpKindData, PickData,
    RegisteredSpec,
};
use coral_plan_ir::data::{
    AffineData, ArgData, ContractData, DeploymentData, DeviceData, DeviceKindData, FrameData,
    LaunchData, LinearData, PolicyData,
};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::model::{LeafCodecData, ModelData};
use coral_plan_ir::plugin::kernels::{NamesKernels, NoKernels};
use coral_plan_ir::plugin::library::FormatData;
use coral_plan_ir::plugin::Library;
use coral_plan_ir::refusal::Refusal;
use coral_plan_dataflow::stores::KeepsStores;
use coral_plan_verifier::verify::verify_deployment;
use coral_runtime_plugin::plugin::arena::{Frozen, StartupArena};
use coral_runtime_plugin::plugin::backend::{DevRange, FaultAt, HostKernel, InvocationFrame};
use coral_runtime_plugin::plugin::close::close_devices;
use coral_runtime_plugin::plugin::fill::FillSlot;
use coral_runtime_plugin::plugin::host::{HostCall, HostRead, HostSide};
use coral_runtime_plugin::plugin::host_sources::{HostAddresses, LiveHostSlice};
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_runtime_plugin::plugin::open::{AtDevice, DeviceInitError, DevicesRefused, OpenedDevices};
use coral_spec::execution::memory::Args;
use coral_runtime_plugin::plugin::eager::{EagerBackend, EagerOpener, OpensEager};
use external_simulator_client::tokens::nothing_seen;
use vstd::prelude::Ghost;

/// The host's row in every table here. The devices have the rows after it.
pub const HOST: u64 = 0;

/// The row of the device that is number `device` in its machine.
pub fn row_of(device: usize) -> u64 {
    device as u64 + 1
}

/// The library of a model that nobody serves: node 0 is the client's input, node 1 is as long as
/// its input.
struct Unserved;

impl KeepsStores for Unserved {
    type Stores = ();
}

impl NamesKernels for Unserved {
    type Kernels = NoKernels;
}

impl Library for Unserved {
    type Ops = list![GeluTanh];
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

fn spec() -> RegisteredSpec {
    RegisteredSpec {
        id: String::new(),
        attributes: vec![],
    }
}

/// The model's one operator besides its input: it gives one element for each element of its input,
/// which has one.
fn same_length() -> RegisteredSpec {
    RegisteredSpec {
        id: "coral/gelu-tanh".to_string(),
        attributes: vec![1, 0],
    }
}

fn graph() -> GraphData {
    let source = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    let input = InputData {
        source,
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    GraphData {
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
        lens: vec![1, 1],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    }
}

/// One host and `devices` devices of target `target`, in one node.
pub fn table(target: &str, devices: usize) -> DeploymentData {
    let host = DeviceData {
        node: 0,
        kind: DeviceKindData::Host,
        ordinal: 0,
    };
    let device = |i| DeviceData {
        node: 0,
        kind: DeviceKindData::Device {
            backend: target.to_string(),
        },
        ordinal: i as u64,
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![spec(), same_length()],
            codecs: vec![],
            decode: vec![spec()],
            laws: vec![],
            parts: vec![],
        },
        devices: std::iter::once(host)
            .chain((0..devices).map(device))
            .collect(),
        reference_graph: graph(),
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    }
}

/// Opens the devices of `openers`, one for each of the machine's numbers beside it, for a table
/// that says `devices` devices of target `target`.
///
/// # Errors
/// The refusal of Coral's start.
#[allow(
    clippy::expect_used,
    reason = "a table that Coral's verifier refuses is a fault of this file"
)]
pub fn open_or_say<O>(
    target: &str,
    devices: usize,
    openers: Vec<(usize, O)>,
) -> Result<OpenedDevices<EagerBackend<O::D>>, DeviceInitError>
where
    O: OpensEager + Send + 'static,
    O::D: Send + 'static,
{
    let d = table(target, devices);
    let leaf = LeafCodecData {
        node: NodeIx(0),
        codec: spec(),
    };
    let m = ModelData {
        graph: graph(),
        ops: vec![spec(), same_length()],
        decode: vec![spec()],
        weights: vec![],
        leaves: vec![leaf],
    };
    let v = verify_deployment::<Unserved>(&m, &d, &[]).expect("a table of devices");
    let at = |(device, opener)| AtDevice {
        device_id: row_of(device),
        home: HOST,
        opener: EagerOpener { opener },
    };
    OpenedDevices::open(&v, openers.into_iter().map(at).collect())
}

/// [`open_or_say`], with the first cause alone.
///
/// # Errors
/// The refusal of Coral's start.
pub fn open_with<O>(
    target: &str,
    devices: usize,
    openers: Vec<(usize, O)>,
) -> Result<OpenedDevices<EagerBackend<O::D>>, DevicesRefused>
where
    O: OpensEager + Send + 'static,
    O::D: Send + 'static,
{
    open_or_say(target, devices, openers).map_err(|e| e.why)
}

/// [`open_with`] for the devices `open` of `machine`.
///
/// # Errors
/// The refusal of Coral's start.
pub fn open_as(
    machine: &Machine,
    target: &str,
    devices: usize,
    open: &[usize],
) -> Result<OpenedDevices<Whole>, DevicesRefused> {
    let opener = |device: &usize| {
        (
            *device,
            Opener {
                machine: machine.clone(),
                device: *device,
            },
        )
    };
    open_with(target, devices, open.iter().map(opener).collect())
}

/// A session, all its memory given.
pub struct Session {
    /// The machine.
    pub machine: Machine,
    /// Its devices' handles, in the machine's order.
    pub devices: Vec<Whole>,
    /// The device buffers, in the order asked for.
    pub buffers: Vec<DevRange>,
    /// The slots that are free, in the order asked for.
    pub slots: Vec<Slot>,
    comms: SealedCommunicators<Whole>,
    hosts: Vec<HostSide>,
    names: HostAddresses,
}

/// Opens a session on every device of `machine`, `devices` in all. A buffer and a slot are asked
/// for by (device, words).
#[allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a session that a test needs fails the test when it does not open"
)]
pub fn session(
    machine: &Machine,
    devices: usize,
    buffers: &[(usize, u64)],
    slots: &[(usize, u64)],
) -> Session {
    let all: Vec<usize> = (0..devices).collect();
    let p = open_as(machine, TARGET, devices, &all)
        .unwrap_or_else(|e| panic!("the devices: {e:?}"))
        .into_parts();
    let mut arena = StartupArena::new(
        p.session,
        (p.devs, p.comms),
        p.hosts,
        u64::MAX,
        Ghost::assume_new(),
    )
    .expect("an arena");
    let (mut given, mut free) = (vec![], vec![]);
    for &(device, words) in buffers {
        let (next, b) = arena.buffer(device, 4 * words, 0).expect("a buffer");
        arena = next;
        given.push(b);
    }
    for &(device, words) in slots {
        let (next, s) = arena.slot(device, HOST, 4 * words, false).expect("a slot");
        arena = next;
        free.push(s);
    }
    let Frozen {
        devs,
        comms,
        hosts,
        names,
        ..
    } = arena.freeze(false).expect("the end of the start");
    Session {
        machine: machine.clone(),
        devices: devs,
        buffers: given,
        slots: free,
        comms,
        hosts,
        names,
    }
}

/// The host kernel that fills a slot with the bytes it is given.
struct Fill;

impl HostKernel<Whole> for Fill {
    type Unit = ();

    fn unit_of(&self, _: &ContractData, _: &FrameData) -> Option<()> {
        None
    }

    fn is_contract(&self, _: &(), _: &ContractData) -> bool {
        false
    }

    fn bind(&self, _: &(), _: &InvocationFrame) -> Option<(DevRange, DevRange)> {
        None
    }

    fn run(
        &self,
        _: &Whole,
        _: &(),
        from: &LiveHostSlice<'_>,
        _: Ghost<Args>,
        dst: FillSlot<'_, Whole>,
    ) {
        dst.fill(from.bytes().to_vec().as_slice());
    }
}

impl Session {
    /// The host writes `words` into `slot`, which device `device` gave.
    #[allow(clippy::expect_used, reason = "a test needs the name")]
    pub fn fill(&mut self, device: usize, slot: Slot, words: &[u32]) -> Slot {
        let bytes = bytes_of(words);
        let from = self
            .names
            .name(HOST, &bytes, bytes.len() as u64)
            .expect("a name for the bytes");
        let call = HostCall {
            at: Ghost::assume_new(),
            from,
            args: Ghost::assume_new(),
            dones: nothing_seen(),
        };
        self.hosts[0]
            .run_host_unit(&self.devices[device], &Fill, &(), call, slot)
            .1
    }

    /// The host reads the words of `slot`, which device `device` gave.
    #[allow(clippy::panic, reason = "a read that a test needs")]
    pub fn read(&mut self, device: usize, slot: Slot) -> Vec<u32> {
        let call = HostRead {
            at: Ghost::assume_new(),
            code: Ghost::assume_new(),
            dones: nothing_seen(),
        };
        match self.hosts[0].run_host_read(&self.devices[device], call, slot) {
            Ok((_, (bytes, _))) => words_of(bytes.as_slice()),
            Err((f, _)) => panic!("the host's read: {f:?}"),
        }
    }

    /// Coral's own close: every device comes to rest, and then each handle ends.
    ///
    /// # Errors
    /// The first device that did not come to rest.
    pub fn close(self) -> Result<(), FaultAt> {
        close_devices(self.devices, self.comms).map(|_| ())
    }
}

/// One argument of a launch as a plan writes it.
pub enum Arg {
    /// The byte `offset` of buffer `buffer` of the frame.
    At(u64, i64),
    /// A 32-bit number.
    Word(i64),
}

/// A launch of kernel `digest` on row `row`.
pub fn launch(row: u64, digest: &[u8; 32], args: &[Arg]) -> LaunchData {
    let number = |constant| AffineData {
        linear: LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let arg = |a: &Arg| match *a {
        Arg::At(buffer, offset) => ArgData::Ptr {
            buffer: BufferIx(buffer),
            offset: number(offset),
        },
        Arg::Word(value) => ArgData::Scalar {
            value: number(value),
            width: 4,
        },
    };
    LaunchData {
        kernel: 0,
        rank: 0,
        device: row,
        digest: digest.to_vec(),
        grid: vec![],
        block: vec![],
        peer: None,
        args: args.iter().map(arg).collect(),
        comm: None,
    }
}

/// The frame that gives each of `buffers` its address, by its place.
pub fn frame(buffers: &[DevRange]) -> InvocationFrame {
    let bases = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| (i as u64, b.device_id(), b.base_addr()))
        .collect();
    InvocationFrame {
        bases,
        params: vec![],
    }
}
