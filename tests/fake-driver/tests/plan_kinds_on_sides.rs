//! **Every kind of work in the real plans, run once through the engine runner's `Sides` on the fake
//! driver** (compiled only with `--cfg coral_fake_driver`). For each deployment (the served Llama
//! 3.1 8B on one MI210 and on two, and the block-diffusion plans), the engine's `events_of` lists
//! the events of every plan, and the code here sorts each event into its kind: a launch is a
//! kernel, a collective's part or a copy between GPUs, by its launches; an upload is of a host
//! unit's fill or of a weight; then a readback, a host unit (the slice or the copy kernel, by which
//! kernel claims its contract) and the host's read of an emitted value. `PATHS` names the `Sides`
//! method that runs each kind; a kind the plans produce with no row fails the test by name, and a
//! new `Doing` or `UploadFrom` variant does not compile here. Then one real event of each kind (the
//! first launch, the smallest copy that moves bytes at the plan's lowest parameters) runs through
//! its method over SIMT handles on fake GPUs (two joined to the fake RCCL, with the served
//! collectives loaded, where the deployment has two) and must be accepted. What each call is given
//! is the engine's own item for the entry, `build_record_event` (the record path's builder), never
//! a list of the test's: a launch entry packs exactly the launches its item carries; an upload, a
//! readback and a host unit run the ranges, slot and bytes their item names (the test picks the
//! allocations and puts the frame's buffers there). The host's read of an emitted value is no entry
//! of the event list, so it keeps its own path. Code objects are not in the repository, so a kernel
//! event's launches run fake code objects of the same parameter sizes and block: their digests are
//! rewritten in a copy of the plans before `build_record_event` reads it, and everything else
//! (devices, ranks, arguments, grid, communicator) is the plan's. A kind that the runner refuses is
//! a finding: it is listed in `REFUSED_TODAY` with its refusal, and is checked to stay refused that
//! way until its row goes. The list is empty.
//!
//! **A collective is packed from every rank's launch.** `pack` refuses a collective whose event
//! does not have one launch for each rank (`NotOneARank`, from `parts_refusal`). So the item that
//! `build_record_event` gives each device carries the event's whole launch list, not only that
//! device's (`lo..hi`), and `pack` keeps its own.
//!
//! The kinds that the plans produce, found by the code below, and their paths:
//! - Llama on one GPU: kernel (`launch`), upload of a fill (`upload`), readback
//!   (`submit_readback`), host copy unit (`host_unit`), host read (`host_read`).
//! - Llama on two GPUs: the same, plus collective parts (`launch`: the all-reduce
//!   `rccl_all_reduce_sum_h2048_bf16` and the all-gather `rccl_all_gather_w2_vh124160_bf16`) and
//!   host slice units (`host_unit`).
//! - Block diffusion: kernel, upload of a fill, readback, a host unit the slice kernel claims (a
//!   whole row, its copy form), host read.
//!
//! No plan has a launch that is a copy between GPUs: every copy is an upload or a readback.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::collections::BTreeMap;
use std::ffi::c_int;
use std::sync::{Arc, LazyLock, Mutex};

use coral_backend_hip::{HipBackend, HipCollectives, HipGroupJoinRequest};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::device::comm::RankOf;
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::table::{coll_digest, kernel_digest};
use coral_runtime_runner::host_units::{PlanRead, HostReadContent};
use coral_runtime_runner::runner::plan_events::{
    events_of, Doing, PlanEvent, PlanEvents, PlanOwner, UploadFrom,
};
use coral_runtime_runner::runner::event_work::{build_record_event, SessionInput, SideIndices};
use coral_runtime_runner::runner::record::{Doing as Work, EventWork, LogOwner};
use coral_runtime_runner::runner::sides::{Sides, STEPS};
use coral_fake_driver::{fake_collectives_as, fake_device_beside};
use coral_driver_ffi::Handle;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_kernel_host::either::{EitherUnit, HostKernels};
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_plan_ir::data::{
    AffineData, ArgData, AssertData, ContractData, DeploymentData, DeviceKindData, EventData,
    VarData,
};
use coral_plan_devices::host_reads::read_unit_of;
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::arena::{Frozen, StartupArena};
use coral_runtime_plugin::plugin::backend::{
    Device, DeviceMemory, Fault, HostKernel, PackIn, InvocationFrame, Waits,
};
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use vstd::prelude::{Ghost, Tracked};
use support::{opened, ready};

mod support;

/// A kind of work, by what runs it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Tag {
    /// A launch of kernels on one GPU.
    Kernel,
    /// A collective's part on one GPU.
    Collective,
    /// A launch that is a copy between two GPUs (or within one).
    GpuCopy,
    /// An upload of a staging slot a host unit filled.
    UploadOfFill,
    /// A copy from a GPU into a host buffer.
    Readback,
    /// A host unit that fills a staging slot.
    HostUnit,
    /// The host's read of an emitted value.
    HostRead,
}

/// The `Sides` method that runs each kind. A kind found in the plans with no row here fails the
/// test.
const PATHS: &[(Tag, &str)] = &[
    (Tag::Kernel, "Sides::launch"),
    (Tag::Collective, "Sides::launch"),
    (Tag::GpuCopy, "Sides::launch"),
    (Tag::UploadOfFill, "Sides::upload"),
    (Tag::Readback, "Sides::submit_readback"),
    (Tag::HostUnit, "Sides::host_unit"),
    (Tag::HostRead, "Sides::host_read"),
];

/// The kinds the runner refuses today, each a finding: (deployment, kind, label, the refusal's
/// text). Each must still be refused so; a kind that runs must not be listed.
const REFUSED_TODAY: &[(&str, Tag, &str, &str)] = &[];

/// A kind: its tag and a label (a collective's RCCL entry, a host unit's kernel, a copy's two
/// rows).
type Kind = (Tag, String);

/// One deployment: its plans, its GPU rows and its host rows, in row order.
struct Dep {
    name: &'static str,
    d: DeploymentData,
    gpus: Vec<u64>,
    hosts: Vec<u64>,
}

impl Dep {
    fn new(name: &'static str, d: DeploymentData) -> Dep {
        let rows = |host: bool| {
            (0..d.devices.len() as u64)
                .filter(|&x| matches!(d.devices[to_usize(x)].kind, DeviceKindData::Host) == host)
                .collect::<Vec<u64>>()
        };
        let (gpus, hosts) = (rows(false), rows(true));
        Dep {
            name,
            d,
            gpus,
            hosts,
        }
    }

    /// The SIMT handle index of GPU row `row`.
    fn dev(&self, row: u64) -> usize {
        self.gpus
            .iter()
            .position(|&x| x == row)
            .unwrap_or_else(|| panic!("{}: row {row} is no GPU", self.name))
    }

    /// The sides' row of each device of the table: GPU rows to their handles, host rows to their
    /// sides.
    fn row_map(&self) -> SideIndices {
        let n = self.d.devices.len();
        let at = |rows: &[u64]| {
            (0..n as u64)
                .map(|x| rows.iter().position(|&y| y == x))
                .collect()
        };
        SideIndices {
            devices: at(&self.gpus),
            hosts: at(&self.hosts),
        }
    }

    /// The host side index of host row `row`.
    fn host(&self, row: u64) -> usize {
        self.hosts
            .iter()
            .position(|&x| x == row)
            .unwrap_or_else(|| panic!("{}: row {row} is no host", self.name))
    }

    /// The contract event of plan entry `ev` of plan `q`.
    fn event(&self, q: usize, ev: &PlanEvent) -> &EventData {
        &self.contract(q, ev).events[ev.local]
    }

    /// The contract of plan entry `ev`'s unit in plan `q`.
    fn contract(&self, q: usize, ev: &PlanEvent) -> &ContractData {
        &self.d.contracts[to_usize(self.d.plans[q].units[ev.unit].contract.0)]
    }

    /// The row whose memory holds buffer `b` of plan `q`.
    fn row_of(&self, q: usize, b: BufferIx) -> u64 {
        let f = &self.d.plans[q].frame;
        f.allocs[to_usize(f.buffers[to_usize(b.0)].alloc)].device
    }

    /// The rank GPU row `row` has in the plans' collectives (its index when it has none).
    fn rank(&self, row: u64) -> u32 {
        let ls = self
            .d
            .contracts
            .iter()
            .flat_map(|c| &c.events)
            .flat_map(|e| &e.launches);
        let r = ls
            .filter(|l| l.device == row && l.comm.is_some())
            .map(|l| l.rank)
            .next();
        u32::try_from(r.unwrap_or(self.dev(row) as u64)).expect("a rank")
    }
}

/// A plan index as a `usize`.
fn to_usize(x: u64) -> usize {
    usize::try_from(x).expect("an index")
}

/// The host units of plan `q` that read an exit fact, as the host read check finds them:
/// `(unit, fact)`.
fn host_reads(d: &DeploymentData, q: usize) -> Vec<PlanRead> {
    let mut out = Vec::new();
    for (x, a) in d.plans[q].exit.iter().enumerate() {
        if let AssertData::Stores { view, .. } = a {
            if let Some((u, _)) = read_unit_of(d, q, view, &mut 0) {
                out.push((u, HostReadContent::Fact(x)));
            }
        }
    }
    out
}

/// Each parameter of plan `q` at its lowest value that is at least 1 (within its range).
fn params(d: &DeploymentData, q: usize) -> Vec<(u64, i64)> {
    d.plans[q]
        .frame
        .params
        .iter()
        .enumerate()
        .map(|(p, &(lo, hi))| (p as u64, lo.max(1).min(hi)))
        .collect()
}

/// `a` at the parameters `ps`, when it reads no word, stride, coordinate or item digit.
fn eval(a: &AffineData, ps: &[(u64, i64)]) -> Option<i64> {
    if !a.words.is_empty() || !a.linear.stride_terms.is_empty() {
        return None;
    }
    let mut v = a.linear.constant;
    for (c, var) in &a.linear.terms {
        let VarData::Param(p) = var else { return None };
        let x = ps.iter().find(|(q, _)| *q == p.0)?.1;
        v = v.checked_add(c.checked_mul(x)?)?;
    }
    Some(v)
}

/// A copy's source and destination, each (buffer, byte offset), and its length.
type CopyWords = ((BufferIx, u64), (BufferIx, u64), u64);

/// A copy launch's source and destination (buffer, offset) and length, at `ps`.
fn copy_parts(args: &[ArgData], ps: &[(u64, i64)]) -> Option<CopyWords> {
    let ptr = |a: &ArgData| match a {
        ArgData::Ptr { buffer, offset } => Some((*buffer, u64::try_from(eval(offset, ps)?).ok()?)),
        _ => None,
    };
    let [s, t, ArgData::Scalar { value, .. }] = args else {
        return None;
    };
    Some((ptr(s)?, ptr(t)?, u64::try_from(eval(value, ps)?).ok()?))
}

/// The parameter sizes a kernel of these slots registers.
fn sizes(args: &[ArgData]) -> Option<Vec<usize>> {
    args.iter()
        .map(|a| match a {
            ArgData::Ptr { .. } | ArgData::Null => Some(8),
            ArgData::Scalar { width, .. } => usize::try_from(*width).ok(),
        })
        .collect()
}

/// The sizes the next kernel registers (the fake runtime asks the parameter callback once, at the
/// load).
static SIZES: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The fake runtime's parameter callback: the sizes in [`SIZES`], each at an offset aligned to its
/// size (up to 8).
unsafe extern "C" fn sized(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    let Ok(s) = SIZES.lock() else { return 1 };
    let Some(&n) = s.get(i) else { return 1 };
    let up = |at: usize, n: usize| at.next_multiple_of(n.clamp(1, 8));
    let at = up(s[..i].iter().fold(0, |at, &p| up(at, p) + p), n);
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*off, *size) = (at, n) };
    0
}

/// RCCL's pin, as the all-reduce's manifest states it: the fake RCCL claims it, so the plans'
/// collective digests are the fake's.
fn rccl_pin() -> [u8; 32] {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../std/kernels/mi210/kernels/rccl/manifests/rccl_all_reduce_sum_h4096_bf16.manifest"
    );
    let text = std::fs::read_to_string(path).expect("the all-reduce's manifest");
    let hex = text
        .lines()
        .find_map(|l| l.strip_prefix("code-sha256 "))
        .expect("a code-sha256 line");
    let mut pin = [0u8; 32];
    for (i, b) in pin.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex");
    }
    pin
}

/// The MI210 launch table's rows (read once).
static ROWS: LazyLock<Vec<coral_contract_scaffold::launch_table::Row>> = LazyLock::new(|| {
    let kernels = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../std/kernels/mi210/kernels"
    );
    coral_contract_scaffold::launch_table::table(std::path::Path::new(kernels))
        .expect("the launch table")
});

/// The RCCL entry whose launch digest is `digest`, or its first bytes in hex.
fn coll_name(digest: &[u8]) -> String {
    ROWS.iter()
        .find(|r| r.digest.as_slice() == digest)
        .map_or_else(
            || digest.iter().take(6).map(|b| format!("{b:02x}")).collect(),
            |r| r.entry.clone(),
        )
}

/// The two host kernels the plans' host units run.
fn host_kernels() -> HostKernels<HostSliceKernel, FillKernel> {
    HostKernels {
        first: HostSliceKernel,
        second: FillKernel,
    }
}

/// The kind of plan entry `ev` of plan `q`.
fn kind(dep: &Dep, q: usize, ev: &PlanEvent) -> Kind {
    let e = dep.event(q, ev);
    match ev.doing {
        Doing::Launch { lo, hi } => {
            let ls = &e.launches[lo..hi];
            if let Some(l) = ls.iter().find(|l| l.comm.is_some()) {
                (Tag::Collective, coll_name(&l.digest))
            } else if let Some(l) = ls.iter().find(|l| l.peer.is_some()) {
                let rows = l.args.iter().filter_map(|a| match a {
                    ArgData::Ptr { buffer, .. } => Some(dep.row_of(q, *buffer)),
                    _ => None,
                });
                let rows: Vec<u64> = rows.collect();
                (Tag::GpuCopy, format!("rows {rows:?}"))
            } else {
                (Tag::Kernel, String::new())
            }
        }
        Doing::Upload { from, .. } => match from {
            UploadFrom::Unit { .. } => (Tag::UploadOfFill, String::new()),
            UploadFrom::Nothing => panic!("{}: plan {q}: an upload paired with nothing", dep.name),
        },
        Doing::Read { .. } => (Tag::Readback, String::new()),
        Doing::Host { .. } => {
            let c = dep.contract(q, ev);
            let label = match <_ as HostKernel<HipBackend>>::unit_of(
                &host_kernels(),
                c,
                &dep.d.plans[q].frame,
            ) {
                Some(EitherUnit::First(_)) => "slice",
                Some(EitherUnit::Second(_)) => "copy",
                None => "claimed by no host kernel",
            };
            (Tag::HostUnit, label.to_string())
        }
    }
}

/// How many bytes a run of entry `ev` moves, so that the smallest copy of each kind is the one run.
/// An entry that moves none, as a launch, counts as almost the largest.
fn cost(dep: &Dep, q: usize, ev: &PlanEvent) -> u64 {
    let e = dep.event(q, ev);
    let ps = params(&dep.d, q);
    let n = match ev.doing {
        Doing::Launch { .. } => 0,
        Doing::Host { .. } => {
            let c = dep.contract(q, ev);
            match <_ as HostKernel<HipBackend>>::unit_of(&host_kernels(), c, &dep.d.plans[q].frame)
            {
                Some(EitherUnit::First(u)) => {
                    (u.slice.rows * u.slice.columns * u.slice.width) as u64
                }
                _ => copy_parts(&e.launches[0].args, &ps).map_or(u64::MAX, |p| p.2),
            }
        }
        _ => copy_parts(&e.launches[0].args, &ps).map_or(u64::MAX, |p| p.2),
    };
    // A copy of no bytes at the parameters chosen is a poor instance: one that moves bytes is
    // preferred.
    if n == 0 {
        u64::MAX - 1
    } else {
        n
    }
}

/// A copy launch's source, destination and length at `ps`; refused when it moves no bytes there
/// (the length's terms are shown).
fn copy_len(args: &[ArgData], ps: &[(u64, i64)]) -> Result<CopyWords, String> {
    let p = copy_parts(args, ps).ok_or("a copy's words do not resolve at the parameters chosen")?;
    if p.2 > 0 {
        return Ok(p);
    }
    let shown = match args.get(2) {
        Some(ArgData::Scalar { value, .. }) => {
            let terms = value.linear.terms.iter().map(|(c, v)| match v {
                VarData::Param(x) => {
                    format!("{c} p{} = {c} * {:?}", x.0, ps.iter().find(|y| y.0 == x.0))
                }
                _ => format!("{c} (a coordinate)"),
            });
            format!(
                "{} + {}",
                value.linear.constant,
                terms.collect::<Vec<_>>().join(" + ")
            )
        }
        _ => String::new(),
    };
    Err(format!(
        "the copy moves no bytes at the parameters chosen: {shown}"
    ))
}

/// One deployment's handles on fake GPUs, opened afresh for one case: the runner's sides and the
/// bases of the device allocations and the slot asked for.
struct Rig {
    sides: Sides<HipBackend>,
    names: HostAddresses,
    bases: Vec<u64>,
    slot: Option<<HipBackend as Device>::Slot>,
}

/// Opens the rig: a SIMT handle per GPU row (joined to one communicator of `coll` when there are
/// two, with both served collectives loaded), `kernels` loaded on their handles, `allocs` (handle,
/// bytes) and `slot` (handle, host row, bytes) given by the arena, a side per host row.
fn rig(
    dep: &Dep,
    coll: Option<&Arc<HipCollectives>>,
    kernels: &[(usize, KernelFile)],
    allocs: &[(usize, u64)],
    slot: Option<(usize, u64, u64)>,
) -> Rig {
    let id = coll.map(|c| c.unique_id().expect("a unique id"));
    let world = u32::try_from(dep.gpus.len()).expect("a world");
    // The served collectives (all-reduce, all-gather) over bf16, i32 and f32; a pair the backend
    // does not take is skipped.
    let loads: Vec<_> = coll.map_or_else(Vec::new, |c| {
        let has =
            |op, dtype| coll_digest(c.library_set_digest(), op, dtype, c.settings()).is_some();
        let ops = [(0, CollOp::AllReduceSum), (1, CollOp::AllGather)];
        let pairs = ops
            .into_iter()
            .flat_map(|(code, op)| [9, 2, 7].map(|dtype| (code, op, dtype)));
        pairs
            .filter(|&(_, op, dtype)| has(op, dtype))
            .map(|(code, _, dtype)| (code, dtype))
            .collect()
    });
    assert!(
        coll.is_none() || !loads.is_empty(),
        "{}: no collective to load",
        dep.name
    );
    let gpus = dep.gpus.iter().enumerate().map(|(i, &row)| {
        let dev = fake_device_beside(i32::try_from(i).expect("an ordinal"), |s| {
            s.func_get_param_info = Some(sized)
        })
        .expect("a fake device");
        let group = coll.zip(id.as_ref()).map(|(c, id)| HipGroupJoinRequest {
            library: Arc::clone(c),
            id: id.to_vec(),
            at: RankOf {
                rank: dep.rank(row),
                nranks: world,
            },
            loads: loads.clone(),
        });
        (row, ready(dev, group))
    });
    let p = opened(gpus.collect(), dep.hosts[0], dep.d.devices.len() as u64);
    let mut p = p.unwrap_or_else(|why| panic!("{}: not opened: {why:?}", dep.name));
    for (i, b) in p.devs.iter_mut().enumerate() {
        for (_, k) in kernels.iter().filter(|(d, _)| *d == i) {
            *SIZES.lock().expect("the sizes") = k.abi_sizes.clone();
            b.load_kernel(k)
                .unwrap_or_else(|c| panic!("{}: a fake kernel did not load: {c}", dep.name));
        }
    }
    let mut arena = StartupArena::new(
        p.session,
        (p.devs, p.comms),
        p.hosts,
        1 << 40,
        Ghost::assume_new(),
    )
    .expect("a device");
    let mut bases = Vec::new();
    for &(i, len) in allocs {
        let (a, x) = arena
            .buffer(i, len.max(256), 0)
            .expect("a device allocation");
        arena = a;
        bases.push(x.base_addr());
    }
    let mut given = None;
    if let Some((i, row, len)) = slot {
        let (a, x) = arena.slot(i, row, len, false).expect("a slot");
        arena = a;
        given = Some(x);
    }
    let Frozen {
        devs,
        hosts,
        sealed,
        names,
        ..
    } = arena.freeze(false).expect("names");
    Rig {
        sides: Sides::new(devs, hosts, sealed),
        names,
        bases,
        slot: given,
    }
}

fn none<'t>() -> Waits<'t, HipBackend> {
    Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    }
}

/// The refusal `f`, by its own words.
fn refused(f: &Fault) -> String {
    format!("refused: {f:?}")
}

/// The engine's own item for entry `i` of plan `q` (`build_record_event`), or why it gave none.
fn item<'a>(
    d: &'a DeploymentData,
    q: usize,
    pe: &PlanEvents,
    i: usize,
    x: (&InvocationFrame, &SideIndices, SessionInput<'a>),
) -> Result<EventWork<'a>, String> {
    build_record_event(d, q, pe, i, x).map_err(|w| format!("work_of refused entry {i}: {w:?}"))
}

/// Runs entry `k` of plan `q` (of kind `kind`) through its `Sides` method on a fresh rig: what ran,
/// or the refusal.
fn run(
    dep: &Dep,
    coll: Option<&Arc<HipCollectives>>,
    q: usize,
    pe: &PlanEvents,
    k: usize,
    kind: &Kind,
) -> Result<String, String> {
    let ev = &pe.events[k];
    let e = dep.event(q, ev);
    let ps = params(&dep.d, q);
    let at = Ghost::assume_new;
    let map = dep.row_map();
    match ev.doing {
        Doing::Launch { .. } => {
            // The kernels' digests are the fake code objects', in a copy of the plans, so the items
            // work_of gives carry them; everything else is the plan's.
            let mut d = dep.d.clone();
            let c = to_usize(d.plans[q].units[ev.unit].contract.0);
            let launches = &mut d.contracts[c].events[ev.local].launches;
            let mut kernels = Vec::new();
            if kind.0 == Tag::Kernel {
                for (n, l) in launches.iter_mut().enumerate() {
                    let abi = sizes(&l.args).ok_or("a slot kind with no size")?;
                    let block = l
                        .block
                        .iter()
                        .filter_map(|a| u32::try_from(eval(a, &ps)?).ok())
                        .collect::<Vec<u32>>();
                    let code = format!("a fake code object {n}\0").into_bytes();
                    let f = KernelFile {
                        code_sha256: coral_tcb::digest::sha256(&code),
                        code,
                        symbol: format!("k{n}").into_bytes(),
                        smem: 0,
                        block: <[u32; 3]>::try_from(block).unwrap_or([1; 3]),
                        slots: vec![],
                        unread: None,
                        need: None,
                        manifest: "the kernel".into(),
                        abi_sizes: abi,
                        by_value: vec![],
                        cluster: [1; 3],
                        pdl: None,
                    };
                    l.digest = kernel_digest(&f).expect("a digest").to_vec();
                    kernels.push((dep.dev(l.device), f));
                }
            }
            let launches = &d.contracts[c].events[ev.local].launches;
            let mut named: Vec<BufferIx> = Vec::new();
            for a in launches.iter().flat_map(|l| &l.args) {
                if let ArgData::Ptr { buffer, .. } = a {
                    if !named.contains(buffer) {
                        named.push(*buffer);
                    }
                }
            }
            let gpu = |b: &BufferIx| dep.gpus.contains(&dep.row_of(q, *b));
            // Room for what a launch may touch at its pointers: the fake RCCL checks a collective's
            // operands lie inside live allocations (a count's elements at up to 4 bytes, a gather's
            // receive buffer for every rank).
            let most = launches
                .iter()
                .flat_map(|l| &l.args)
                .filter_map(|a| match a {
                    ArgData::Scalar { value, .. } => u64::try_from(eval(value, &ps)?).ok(),
                    _ => None,
                });
            let room = |b: &BufferIx| {
                let off = launches
                    .iter()
                    .flat_map(|l| &l.args)
                    .filter_map(|a| match a {
                        ArgData::Ptr { buffer, offset } if buffer == b => {
                            u64::try_from(eval(offset, &ps)?).ok()
                        }
                        _ => None,
                    });
                let world = dep.gpus.len() as u64;
                off.max().unwrap_or(0)
                    + if kind.0 == Tag::Collective {
                        most.clone().max().unwrap_or(0) * 4 * world
                    } else {
                        256
                    }
            };
            let allocs: Vec<(usize, u64)> = named
                .iter()
                .filter(|b| gpu(b))
                .map(|b| (dep.dev(dep.row_of(q, *b)), room(b)))
                .collect();
            let mut r = rig(dep, coll, &kernels, &allocs, None);
            let mut on_gpu = r.bases.iter();
            let bases = named.iter().map(|b| {
                let base = if gpu(b) {
                    *on_gpu.next().expect("a base")
                } else {
                    0x1000
                };
                (b.0, dep.row_of(q, *b), base)
            });
            let frame = InvocationFrame {
                bases: bases.collect(),
                params: ps.clone(),
            };
            take_calls();
            // Every device entry of the event, each packed with exactly the launches work_of gives
            // it.
            let entries: Vec<usize> = (0..pe.events.len())
                .filter(|&x| (pe.events[x].unit, pe.events[x].local) == (ev.unit, ev.local))
                .collect();
            for &x in &entries {
                let w = item(&d, q, pe, x, (&frame, &map, SessionInput::Nothing))?;
                let (Work::Launch(ls), LogOwner::Device(s)) = (w.work, w.owner) else {
                    return Err(format!("work_of gave entry {x} no launch on a device"));
                };
                let pack = PackIn {
                    launches: ls,
                    frame: &frame,
                };
                r.sides
                    .launch(s, at(), &pack, false, none())
                    .map_err(|f| format!("entry {x}: {}", refused(&f)))?;
            }
            let made = take_calls();
            let launched = made
                .iter()
                .filter(|c| matches!(c, Call::Launch { .. }))
                .count();
            let colls = made.iter().filter(|c| matches!(c, Call::Coll(_))).count();
            Ok(format!(
                "{} entries; the fake saw {launched} kernel launches, {colls} RCCL calls",
                entries.len()
            ))
        }
        Doing::Upload { .. } => {
            let PlanOwner::Device(row) = ev.owner else {
                return Err("an upload on a host row".into());
            };
            let ((sb, s_off), (db, d_off), len) = copy_len(&e.launches[0].args, &ps)?;
            let i = dep.dev(row);
            let mut r = rig(
                dep,
                coll,
                &[],
                &[(i, len)],
                Some((i, dep.row_of(q, sb), len)),
            );
            let slot = r.slot.take().ok_or("no slot")?;
            // The frame gives each buffer the base at which the copy's range begins where an
            // allocation does: the device range at the device allocation, the host range at the
            // slot.
            let at_start = |base: u64, off: u64| {
                base.checked_sub(off)
                    .ok_or("an offset past the allocation's address")
            };
            let (host, dev_base) = (
                <HipBackend as DeviceMemory>::slot_range(&slot).base_addr(),
                r.bases[0],
            );
            let frame = InvocationFrame {
                bases: vec![
                    (sb.0, dep.row_of(q, sb), at_start(host, s_off)?),
                    (db.0, row, at_start(dev_base, d_off)?),
                ],
                params: ps.clone(),
            };
            let from = <HipBackend as DeviceMemory>::slot_range(&slot);
            let w = item(
                &dep.d,
                q,
                pe,
                k,
                (&frame, &map, SessionInput::Slot { from }),
            )?;
            let (Work::Upload { dst, .. }, LogOwner::Device(s)) = (w.work, w.owner) else {
                return Err("work_of gave the upload no copy on a device".into());
            };
            r.sides
                .upload(STEPS, s, at(), slot, &dst, none())
                .map_err(|(f, _)| refused(&f))?;
            Ok(format!("{len} bytes from a staging slot"))
        }
        Doing::Read { .. } => {
            let PlanOwner::Device(row) = ev.owner else {
                return Err("a readback on a host row".into());
            };
            let ((sb, s_off), (tb, t_off), len) = copy_len(&e.launches[0].args, &ps)?;
            let i = dep.dev(row);
            let mut r = rig(
                dep,
                coll,
                &[],
                &[(i, len)],
                Some((i, dep.row_of(q, tb), len)),
            );
            let slot = r.slot.take().ok_or("no slot")?;
            let at_start = |base: u64, off: u64| {
                base.checked_sub(off)
                    .ok_or("an offset past the allocation's address")
            };
            let into = <HipBackend as DeviceMemory>::slot_range(&slot);
            let frame = InvocationFrame {
                bases: vec![
                    (sb.0, row, at_start(r.bases[0], s_off)?),
                    (tb.0, into.device_id(), at_start(into.base_addr(), t_off)?),
                ],
                params: ps.clone(),
            };
            let w = item(&dep.d, q, pe, k, (&frame, &map, SessionInput::Nothing))?;
            let (Work::Read { src, dst }, LogOwner::Device(s)) = (w.work, w.owner) else {
                return Err("work_of gave the readback no copy on a device".into());
            };
            if (dst.device_id(), dst.base_addr(), dst.length())
                != (into.device_id(), into.base_addr(), into.length())
            {
                return Err("work_of's readback lands outside the outbox slot".into());
            }
            r.sides
                .submit_readback(STEPS, s, at(), &src, slot, none())
                .map_err(|(f, _)| refused(&f))?;
            Ok(format!("{len} bytes into an outbox slot"))
        }
        Doing::Host { .. } => {
            let PlanOwner::Host(h) = ev.owner else {
                return Err("a host unit on a GPU row".into());
            };
            let c = dep.contract(q, ev);
            let ks = host_kernels();
            let u = <_ as HostKernel<HipBackend>>::unit_of(&ks, c, &dep.d.plans[q].frame)
                .ok_or("no host kernel claims the unit")?;
            let (from, len) = match &u {
                EitherUnit::First(s) => {
                    let kept = s
                        .slice
                        .fits()
                        .map_err(|e| format!("the slice of a unit: {e:?}"))?;
                    (
                        s.slice.rows * s.slice.columns * s.slice.width,
                        s.slice.rows * kept * s.slice.width,
                    )
                }
                EitherUnit::Second(_) => {
                    let (_, _, len) = copy_len(&e.launches[0].args, &ps)?;
                    let n = usize::try_from(len).map_err(|_| "a length past usize")?;
                    (n, n)
                }
            };
            let mut r = rig(dep, coll, &[], &[], Some((0, h, len as u64)));
            let slot = r.slot.take().ok_or("no slot")?;
            let bytes = vec![7u8; from];
            let named = r
                .names
                .name(h, &bytes, from as u64)
                .ok_or("no name for the source")?;
            let extra = SessionInput::Host {
                unit: 0,
                from: named,
                dst: <HipBackend as DeviceMemory>::slot_range(&slot),
            };
            let frame = InvocationFrame {
                bases: vec![],
                params: ps.clone(),
            };
            let w = item(&dep.d, q, pe, k, (&frame, &map, extra))?;
            let (
                Work::Host {
                    dev, from: given, ..
                },
                LogOwner::Host(j),
            ) = (w.work, w.owner)
            else {
                return Err("work_of gave the host unit no host work".into());
            };
            let held = Tracked::assume_new();
            let (_done, _slot) = r.sides.host_unit(
                (dev, j),
                (&ks, &u),
                (at(), Ghost::assume_new()),
                given,
                slot,
                held,
            );
            Ok(format!("{from} bytes into a {len}-byte slot"))
        }
    }
}

/// The host's read of emitted value `x` of plan `q`, on a fresh rig.
fn run_read(
    dep: &Dep,
    coll: Option<&Arc<HipCollectives>>,
    q: usize,
    pe: &PlanEvents,
    x: usize,
) -> Result<String, String> {
    let read = &pe.reads[x];
    let rb = dep.event(q, &pe.events[read.readback]);
    let (_, _, len) =
        copy_parts(&rb.launches[0].args, &params(&dep.d, q)).ok_or("the readback's words")?;
    let mut r = rig(dep, coll, &[], &[], Some((0, read.owner, len)));
    let slot = r.slot.take().ok_or("no slot")?;
    let held = Tracked::assume_new();
    let got = r.sides.host_read(
        (0, dep.host(read.owner)),
        (Ghost::assume_new(), Ghost::assume_new()),
        Ghost::assume_new(),
        slot,
        held,
    );
    let (_done, (bytes, _slot)) = got.map_err(|(f, ..)| format!("the read: {f:?}"))?;
    Ok(format!("{} bytes read", bytes.as_slice().len()))
}

/// One test at a time: the fakes record every call of the process in one list, and the parameter
/// sizes are shared.
static ALONE: Mutex<()> = Mutex::new(());

/// Every kind of work in `dep`'s plans, found by code, through its `Sides` method once; checked
/// against `PATHS` and `REFUSED_TODAY`.
fn every_kind_runs(dep: &Dep) {
    let _alone = ALONE.lock();
    let coll = (dep.gpus.len() > 1)
        .then(|| Arc::new(fake_collectives_as(rccl_pin()).expect("the fake RCCL")));
    // Each kind's chosen entry: (plan, entry index or emitted read index, bytes moved), the
    // smallest of its kind.
    let mut chosen: BTreeMap<Kind, (usize, usize, u64)> = BTreeMap::new();
    let mut found: BTreeMap<Kind, usize> = BTreeMap::new();
    let mut lists = Vec::new();
    for q in 0..dep.d.plans.len() {
        let pe = events_of(&dep.d, q, &host_reads(&dep.d, q))
            .unwrap_or_else(|e| panic!("{}: plan {q}: {e:?}", dep.name));
        for (k, ev) in pe.events.iter().enumerate() {
            let kd = kind(dep, q, ev);
            let c = cost(dep, q, ev);
            *found.entry(kd.clone()).or_default() += 1;
            if chosen.get(&kd).is_none_or(|x| c < x.2) {
                chosen.insert(kd, (q, k, c));
            }
        }
        for x in 0..pe.reads.len() {
            let kd = (Tag::HostRead, String::new());
            *found.entry(kd.clone()).or_default() += 1;
            chosen.entry(kd).or_insert((q, x, 0));
        }
        lists.push(pe);
    }
    let mut wrong = Vec::new();
    for (kd, &(q, k, _)) in &chosen {
        let Some((_, path)) = PATHS.iter().find(|(t, _)| *t == kd.0) else {
            wrong.push(format!("{:?} {}: no runner path", kd.0, kd.1));
            continue;
        };
        let r = if kd.0 == Tag::HostRead {
            run_read(dep, coll.as_ref(), q, &lists[q], k)
        } else {
            run(dep, coll.as_ref(), q, &lists[q], k, kd)
        };
        let line = match &r {
            Ok(m) => format!("accepted: {m}"),
            Err(m) => m.clone(),
        };
        println!(
            "{}: {:?} {} ({} in the plans; plan {q} entry {k}) via {path}: {line}",
            dep.name, kd.0, kd.1, found[kd]
        );
        let known = REFUSED_TODAY
            .iter()
            .find(|(n, t, l, _)| *n == dep.name && *t == kd.0 && *l == kd.1);
        match (&r, known) {
            (Ok(_), None) => {}
            (Err(m), Some((_, _, _, why))) if m.contains(why) => {}
            (Ok(_), Some(_)) => wrong.push(format!(
                "{:?} {}: runs now; take its REFUSED_TODAY row out",
                kd.0, kd.1
            )),
            (Err(m), _) => wrong.push(format!("{:?} {} ({path}): {m}", kd.0, kd.1)),
        }
    }
    for (n, t, l, _) in REFUSED_TODAY.iter().filter(|r| r.0 == dep.name) {
        if !chosen.contains_key(&(*t, l.to_string())) {
            wrong.push(format!(
                "{n}: {t:?} {l}: listed in REFUSED_TODAY, not in the plans"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}:\n{}", dep.name, wrong.join("\n"));
}

#[test]
fn every_kind_of_work_in_the_one_gpu_llama_plans_runs_through_sides() {
    let p = coral_test_plans::llama::plans(1).expect("the plans");
    every_kind_runs(&Dep::new("llama tp1", p.deployment.clone()));
}

#[test]
fn every_kind_of_work_in_the_two_gpu_llama_plans_runs_through_sides() {
    let p = coral_test_plans::llama::plans(2).expect("the plans");
    every_kind_runs(&Dep::new("llama tp2", p.deployment.clone()));
}

#[test]
fn every_kind_of_work_in_the_block_diffusion_plans_runs_through_sides() {
    let b = coral_test_plans::block::plans(coral_test_plans::block::config(6))
        .expect("the block plans");
    every_kind_runs(&Dep::new("block", b.data));
}
