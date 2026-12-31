//! **Hardware probe of `coral-backend-gpu`'s capture path on one MI210** (a test of code, not a
//! claim).
//!
//! Four launches of the RMS-norm kernel `ind_86034d73` (hidden 4096, bf16, 4 rows), built by the
//! MI210 catalog's own norm contract: ops A, B and C read disjoint inputs and write disjoint
//! outputs; op D reads A's output. With `--blaslt` a fifth op, the hipBLASLt pick
//! `lt_l31_tp1_o_m4_8c4e3458` (x = A's output), runs between C and D, so the captured chain holds
//! library nodes. The ops run eagerly through the `Backend` trait (pack, launch on stream 0, read
//! back), then the same packed ops are captured once (`Backend::capture`) and the graph is replayed
//! (`Backend::replay`), every output poisoned before each replay and compared bit for bit after it:
//! - by default 10 replays on the first inputs, each against the one eager run;
//! - with `--varied [N]`, N replays (1,000 by default), each after new seeded inputs and norm
//!   weights are written into the same buffers, each against an eager run on those inputs.
//!
//! Then `Backend::destroy_graph`. The ops are data (a buffer [`Layout`] and a list of [`Op`]s);
//! [`Probe`] runs any such list, so a real plan's launches can take the place of [`build`].
//!
//! Inputs (a flag wins over its variable): `--repo` / `CORAL_REPO` the repository root (manifests
//! and pinned lists), `--objects` / `CORAL_OBJECTS` the code objects (`<entry>.hsaco`),
//! `--rocm-root` / `CORAL_ROCM_ROOT` the ROCm closure's root, `--lt-root` / `CORAL_LT_ROOT` the
//! root of the hipBLASLt list's paths (only with `--blaslt`). `--dry-run` does everything but open
//! the device.
//!
//! Exit: 0 pass, 1 a replay differs from its eager run, 2 an error or a backend fault, 4 refused
//! (no GPU lease).
use coral_backend_hip::{HipBackend, HipOpener};
use coral_backend_gpu::backend::{refusal, SimtGraph, SimtPacked, SimtSlot, SimtTicket};
use coral_backend_gpu::device::libs::read_pinned;
use coral_backend_gpu::files::{kernel_files, pick_files, KernelFile, PickFile, ObjectKind};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_backend_gpu::device::{MatrixLibraryFiles, JOB_ENV, LEASE_ENV};
use coral_backend_gpu::table::{kernel_digest, pick_parts};
use coral_kernel_host::contract::HostSliceUnit;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_kernel_host::slice::HostSlice;
use coral_kernel_mi210::contracts::products::matmul::matmul1;
use coral_kernel_mi210::contracts::rows::norm::norm;
use coral_kernel_mi210::declared::table_digest_of;
use coral_plan_ir::data::{AffineData, ArgData, ContractData, LaunchData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::data::{ArgWire, ContractWire, DeploymentWire};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_test_plans::read::{checked, nothing};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_runtime_plugin::plugin::arena::StartupArena;
use coral_runtime_plugin::plugin::backend::{
    Device, DeviceMemory, DeviceStream, DeviceGraph, DevRange, Fault, PackIn, InvocationFrame,
    Waits,
};
use coral_runtime_plugin::plugin::host::{HostCall, HostRead, HostSide};
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_runtime_plugin::plugin::open::{AtDevice, DevicesRefused, OpenedDevices, DeviceInitError};
use coral_test_plans::{block, made_up, one_after_the_other};
use coral_runtime_plugin::plugin::joined::JoinedCommunicators;
use coral_runtime_plugin::plugin::resolve::{resolve, ResolvedWord};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use vstd::prelude::{Ghost, Tracked};

/// The device's id in the probe's (one-device) deployment, and the host's.
const DEV: u64 = 1;
const HOST: u64 = 0;
/// Token rows a launch: the row class of the norm and of the pick's bucket `(2, 4]`.
const ROWS: u64 = 4;
/// Elements a row.
const WIDTH: usize = 4096;
/// Bytes of one bf16 row block (`ROWS x WIDTH`).
const ROW_BYTES: u64 = ROWS * WIDTH as u64 * 2;
/// The norm entry and the pick entry. No plan launches the pick at 4 rows, where plans run
/// wvSplitK: it is here for its workspace, which the library writes and reads back.
const NORM: &str = "ind_86034d73";
const PICK: &str = "lt_l31_tp1_o_m4_8c4e3458";
/// The poison byte outputs hold before each run (0xffff is a bf16 NaN, never a finite output).
const POISON: u8 = 0xff;
/// The seed of the first inputs.
const SEED: u64 = 0x5eed_c0de;

// ---------------------------------------------------------------- the command line

/// What runs after the capture.
#[derive(Debug, PartialEq, Eq)]
enum Mode {
    /// Replays on the first inputs, each compared with the one eager run.
    Fixed(u32),
    /// Replays each after new inputs in the same buffers, each compared with an eager run on those
    /// inputs.
    Varied(u32),
}

/// The command line and environment.
#[derive(Debug, PartialEq, Eq)]
struct Opts {
    dry: bool,
    blaslt: bool,
    mode: Mode,
    repo: PathBuf,
    objects: PathBuf,
    rocm: PathBuf,
    lt_root: Option<PathBuf>,
}

/// The path flags and the variable each falls back to.
const PATHS: [(&str, &str); 4] = [
    ("--repo", "CORAL_REPO"),
    ("--objects", "CORAL_OBJECTS"),
    ("--rocm-root", "CORAL_ROCM_ROOT"),
    ("--lt-root", "CORAL_LT_ROOT"),
];

/// **The options of `args`** (without the program's name), `env` reading a variable.
fn parse(
    args: impl IntoIterator<Item = String>,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Opts, String> {
    let (mut dry, mut blaslt) = (false, false);
    let (mut fixed, mut varied): (Option<u32>, Option<u32>) = (None, None);
    let mut paths: [Option<PathBuf>; 4] = Default::default();
    let mut args = args.into_iter().peekable();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dry-run" => dry = true,
            "--blaslt" => blaslt = true,
            "--replays" => {
                fixed = Some(
                    args.next()
                        .and_then(|v| v.parse().ok())
                        .ok_or("--replays takes a number")?,
                )
            }
            "--varied" => {
                varied = Some(
                    args.next_if(|v| v.parse::<u32>().is_ok())
                        .map_or(Ok(1000), |v| v.parse())
                        .map_err(|_| "--varied N")?,
                )
            }
            flag => {
                let i = PATHS
                    .iter()
                    .position(|p| p.0 == flag)
                    .ok_or_else(|| format!("unknown argument {flag}"))?;
                paths[i] = Some(PathBuf::from(
                    args.next().ok_or_else(|| format!("{flag} takes a path"))?,
                ));
            }
        }
    }
    let mode = match (fixed, varied) {
        (Some(_), Some(_)) => return Err("--replays and --varied are two modes; give one".into()),
        (_, Some(n)) => Mode::Varied(n),
        (n, None) => Mode::Fixed(n.unwrap_or(10)),
    };
    let [repo, objects, rocm, lt_root] = paths;
    let or_env = |v: Option<PathBuf>, i: usize| v.or_else(|| env(PATHS[i].1).map(PathBuf::from));
    let need = |v: Option<PathBuf>, i: usize| {
        or_env(v, i).ok_or_else(|| format!("{} or {} is not set", PATHS[i].0, PATHS[i].1))
    };
    let (repo, objects, rocm, lt_root) = (
        need(repo, 0)?,
        need(objects, 1)?,
        need(rocm, 2)?,
        or_env(lt_root, 3),
    );
    if blaslt && lt_root.is_none() {
        return Err("--blaslt needs --lt-root or CORAL_LT_ROOT".into());
    }
    Ok(Opts {
        dry,
        blaslt,
        mode,
        repo,
        objects,
        rocm,
        lt_root,
    })
}

// ---------------------------------------------------------------- the ops, as data

/// What a buffer holds before the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// Activation rows: seeded, rewritten before each varied replay.
    Input,
    /// A norm weight: seeded, rewritten before each varied replay.
    Weight,
    /// A matmul weight: seeded once (32 MiB: too large to rewrite a thousand times).
    BigWeight,
    /// An op's output: poisoned before every run.
    Output,
    /// A workspace: zero.
    Zero,
}

/// The probe's device buffers: name, length and role; a buffer's index here is its `BufferIx`.
#[derive(Default)]
struct Layout {
    bufs: Vec<(String, u64, Role)>,
}

impl Layout {
    fn add(&mut self, name: &str, len: u64, role: Role) -> BufferIx {
        self.bufs.push((name.to_string(), len, role));
        BufferIx(self.bufs.len() as u64 - 1)
    }

    fn name(&self, b: BufferIx) -> &str {
        &self.bufs[b.0 as usize].0
    }

    /// The buffers of roles `roles`.
    fn with(&self, roles: &[Role]) -> Vec<BufferIx> {
        (0..self.bufs.len())
            .filter(|&i| roles.contains(&self.bufs[i].2))
            .map(|i| BufferIx(i as u64))
            .collect()
    }
}

/// One op: its name, its entry, its launch (from the catalog's contract), its output and its host
/// reference.
struct Op {
    name: String,
    entry: &'static str,
    launch: LaunchData,
    out: BufferIx,
    reference: Reference,
}

/// The host reference of an op's output, from the bytes it reads.
enum Reference {
    /// `rms_norm(x, w)` over `ROWS` rows.
    Norm { x: BufferIx, w: BufferIx },
    /// `d[t, n] = sum_k x[t, k] * W[n, k]`.
    Gemm { x: BufferIx, w: BufferIx },
}

/// The kernel library's contract, as the checked crates read it.
fn read_contract(contract: ContractWire) -> ContractData {
    checked(&DeploymentWire {
        contracts: vec![contract],
        ..nothing()
    })
    .contracts
    .remove(0)
}

/// The one launch of contract `c`, which is `entry`'s: on the probe's device, with the catalog's
/// launch digest, and with the probe's buffer `mine[i]` for the contract's buffer `i`.
fn only_launch(entry: &str, mut c: ContractWire, mine: &[BufferIx]) -> Result<LaunchData, String> {
    let digest = table_digest_of(entry)
        .ok_or_else(|| format!("{entry}: the catalog has no launch digest for it"))?;
    for l in c.events.iter_mut().flat_map(|e| &mut e.launches) {
        (l.device, l.digest) = (DEV, digest.to_vec());
        for a in &mut l.args {
            if let ArgWire::Ptr { buffer, .. } = a {
                *buffer = BufferIxWire(mine[buffer.0 as usize].0);
            }
        }
    }
    let l = read_contract(c)
        .events
        .into_iter()
        .next()
        .and_then(|e| e.launches.into_iter().next());
    l.ok_or_else(|| format!("{entry}: the contract has no launch"))
}

/// A norm op `n` reading `x` (a new input buffer when `None`), with its own weight and output.
fn norm_op(lay: &mut Layout, n: &str, x: Option<BufferIx>) -> Result<Op, String> {
    let x = x.unwrap_or_else(|| lay.add(&format!("x_{n}"), ROW_BYTES, Role::Input));
    let w = lay.add(&format!("w_{n}"), WIDTH as u64 * 2, Role::Weight);
    let y = lay.add(&format!("y_{n}"), ROW_BYTES, Role::Output);
    let c = norm::variant(0, ParamIxWire(0), ROWS as usize)?.contract()?;
    // The contract's buffers: x 0, w 1, y 2.
    let launch = only_launch(NORM, c, &[x, w, y])?;
    Ok(Op {
        name: n.to_string(),
        entry: NORM,
        launch,
        out: y,
        reference: Reference::Norm { x, w },
    })
}

/// The pick op `n` reading `x`, with its own weight, output and workspace: the catalog's product at
/// `ROWS` rows, which takes `PICK` of its list.
fn pick_op(lay: &mut Layout, n: &str, x: BufferIx) -> Result<Op, String> {
    let row = matmul1::variant(0, ParamIxWire(0), ROWS as usize, ParamIxWire(1))?;
    if row.entries()? != [PICK] {
        return Err(format!("{ROWS} rows take {:?}, not {PICK}", row.entries()?));
    }
    // The contract's buffers: x 0, w 1, d 2, workspace 3.
    let bytes = row
        .bytes()?
        .iter()
        .find(|(b, _, _)| b.0 == 3)
        .and_then(|(_, bytes, _)| *bytes);
    let w = lay.add(
        &format!("W_{n}"),
        (WIDTH * WIDTH * 2) as u64,
        Role::BigWeight,
    );
    let d = lay.add(&format!("d_{n}"), ROW_BYTES, Role::Output);
    let workspace = lay.add(
        &format!("ws_{n}"),
        bytes.ok_or("the pick has no workspace")?,
        Role::Zero,
    );
    let launch = only_launch(PICK, row.contract()?, &[x, w, d, workspace])?;
    Ok(Op {
        name: n.to_string(),
        entry: PICK,
        launch,
        out: d,
        reference: Reference::Gemm { x, w },
    })
}

/// **The probe's ops**: norms A, B, C and D (D reads A's output), and with `blaslt` the pick P (x =
/// A's output) between C and D.
fn build(blaslt: bool) -> Result<(Layout, Vec<Op>), String> {
    let mut lay = Layout::default();
    let a = norm_op(&mut lay, "A", None)?;
    let y_a = a.out;
    let mut ops = vec![
        a,
        norm_op(&mut lay, "B", None)?,
        norm_op(&mut lay, "C", None)?,
    ];
    if blaslt {
        ops.push(pick_op(&mut lay, "P", y_a)?);
    }
    ops.push(norm_op(&mut lay, "D", Some(y_a))?);
    Ok((lay, ops))
}

/// An op's words as the catalog gives them (buffer names, scalar values), grid and block.
fn words_of(lay: &Layout, l: &LaunchData) -> String {
    let konst = |a: &AffineData| a.linear.constant;
    let w: Vec<String> = l
        .args
        .iter()
        .map(|a| match a {
            ArgData::Ptr { buffer, offset } => format!("&{}+{}", lay.name(*buffer), konst(offset)),
            ArgData::Scalar { value, width } => format!("{}(i{})", konst(value), width * 8),
            ArgData::Null => "null".into(),
        })
        .collect();
    let g: Vec<i64> = l.grid.iter().map(konst).collect();
    let b: Vec<i64> = l.block.iter().map(konst).collect();
    format!("[{}] grid {g:?} block {b:?}", w.join(", "))
}

/// The record frame of buffers at `ranges` (index = `BufferIx`), with the live-row parameter at
/// `ROWS`.
fn frame_of(ranges: &[DevRange]) -> InvocationFrame {
    InvocationFrame {
        bases: ranges
            .iter()
            .enumerate()
            .map(|(i, r)| (i as u64, DEV, r.base_addr()))
            .collect(),
        params: vec![(0, ROWS as i64)],
    }
}

/// Made-up ranges for `lay`, 4 KiB apart past each buffer: the dry run's frame.
fn made_up(lay: &Layout) -> Vec<DevRange> {
    let mut at = 1u64 << 32;
    lay.bufs
        .iter()
        .map(|(_, len, _)| {
            let r = DevRange::new(DEV, at, *len);
            at += len.next_multiple_of(4096);
            r
        })
        .collect()
}

/// The resolved words pack hands the vendor for `op` at `frame`.
fn resolved(op: &Op, frame: &InvocationFrame) -> Result<String, String> {
    let x = PackIn {
        launches: std::slice::from_ref(&op.launch),
        frame,
    };
    let calls = resolve(&x, DEV, &JoinedCommunicators::none())
        .map_err(|u| format!("op {}: resolve: launch {} {:?}", op.name, u.launch, u.why))?;
    let w: Vec<String> = calls
        .iter()
        .flat_map(|c| c.words.iter())
        .map(|w| match w {
            ResolvedWord::Ptr { device, offset } => format!("dev{device}:{offset:#x}"),
            ResolvedWord::Scalar { value, width } => format!("{value}/{width}B"),
            ResolvedWord::Null => "0".into(),
        })
        .collect();
    Ok(w.join(" "))
}

// ---------------------------------------------------------------- the files the device opens

/// The pinned files list `list` names under `root`, with no file off its pin.
fn pinned(list: &Path, root: &Path) -> Result<Vec<PinnedFile>, String> {
    let text = std::fs::read_to_string(list).map_err(|e| format!("{}: {e}", list.display()))?;
    read_pinned(&text, root).map_err(|e| format!("{}: {e}", list.display()))
}

/// What the device opens, read and checked on the host: the kernel file, the ROCm closure, and with
/// `--blaslt` the hipBLASLt tree and the pick file.
struct Files {
    kernel: KernelFile,
    closure: Vec<PinnedFile>,
    lt: Option<(Vec<PinnedFile>, PickFile)>,
}

/// The kernel of manifest `manifest`, its object read from `objects` and checked against its pin.
fn kernel_at(manifest: &Path, entry: &str, objects: &Path) -> Result<KernelFile, String> {
    let object = format!("{entry}.hsaco");
    let read = |p: &Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
    let files = vec![(object.clone(), read(&objects.join(object))?)];
    let read = kernel_files(
        ObjectKind::Hsaco,
        &[(entry.to_string(), read(manifest)?)],
        &[],
        files,
    )
    .map_err(|e| format!("{e:?}"))?;
    read.kernels
        .into_iter()
        .next()
        .ok_or_else(|| format!("{entry}: no kernel's manifest"))
}

/// **The files, checked**: the object against its manifest's `code-sha256`, its launch digest
/// against the catalog's, every pinned file against its pin, and the pick's digest against the
/// catalog's.
fn files(o: &Opts) -> Result<Files, String> {
    let kernels = o.repo.join("coral/std/kernels/mi210/kernels");
    let manifest = kernels.join(format!("gfx90a/manifests/{NORM}.manifest"));
    let kernel = kernel_at(&manifest, NORM, &o.objects)?;
    println!("kernel {NORM}: object matches its manifest's code-sha256");
    if kernel_digest(&kernel)
        .zip(table_digest_of(NORM))
        .is_none_or(|(d, t)| d != t)
    {
        return Err(format!(
            "{NORM}: the opened object's launch digest is not the catalog's"
        ));
    }
    println!("kernel {NORM}: launch digest equals the catalog's");
    let closure = pinned(&kernels.join("rocm/closure-files"), &o.rocm)?;
    println!("ROCm closure: {} files, all on their pin", closure.len());
    let lt = match (&o.lt_root, o.blaslt) {
        (Some(root), true) => {
            let manifest = kernels.join(format!("hipblaslt/manifests/{PICK}.manifest"));
            let bytes =
                std::fs::read(&manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
            let picks = pick_files(vec![(PICK.to_string(), bytes)], [1; 6])
                .map_err(|e| format!("{e:?}"))?;
            let pick = picks.into_iter().next().ok_or("no pick file")?;
            if Some(pick_parts(&pick.manifest)?.digest) != table_digest_of(PICK) {
                return Err(format!(
                    "{PICK}: the manifest's launch digest is not the catalog's"
                ));
            }
            let files = pinned(&kernels.join("hipblaslt/library-files"), root)?;
            println!(
                "hipBLASLt: {} files, all on their pin; pick {PICK} digest equals the catalog's",
                files.len()
            );
            Some((files, pick))
        }
        _ => None,
    };
    Ok(Files {
        kernel,
        closure,
        lt,
    })
}

// ---------------------------------------------------------------- host values

/// Seeded bf16 values in `[-scale, scale)`.
struct Lcg(u64);

impl Lcg {
    fn bytes(&mut self, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
            out.extend_from_slice(&to_bf16((u * 2.0 - 1.0) * scale).to_le_bytes());
        }
        out
    }
}

/// `v` rounded to bf16, to nearest even (`v` finite).
fn to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn decode_bf16s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
        .collect()
}

/// The bytes a buffer of `role` and `len` holds before a run (seeded ones from `rng`).
fn bytes_for(role: Role, len: u64, rng: &mut Lcg) -> Vec<u8> {
    let n = len as usize;
    match role {
        Role::Input | Role::Weight => rng.bytes(n / 2, 1.0),
        Role::BigWeight => rng.bytes(n / 2, 1.0 / 64.0),
        Role::Output => vec![POISON; n],
        Role::Zero => vec![0; n],
    }
}

/// The host reference of an op, in f32, from every buffer's bytes (`host[ix]`).
fn reference(r: &Reference, host: &[Vec<u8>]) -> Vec<f32> {
    match r {
        Reference::Norm { x, w } => {
            let (x, w) = (
                decode_bf16s(&host[x.0 as usize]),
                decode_bf16s(&host[w.0 as usize]),
            );
            x.chunks_exact(WIDTH)
                .flat_map(|row| {
                    let ss: f32 = row.iter().map(|v| v * v).sum();
                    let inv = 1.0 / (ss / WIDTH as f32 + 1e-5).sqrt();
                    row.iter()
                        .zip(&w)
                        .map(move |(v, w)| v * inv * w)
                        .collect::<Vec<_>>()
                })
                .collect()
        }
        Reference::Gemm { x, w } => {
            let (x, w) = (
                decode_bf16s(&host[x.0 as usize]),
                decode_bf16s(&host[w.0 as usize]),
            );
            x.chunks_exact(WIDTH)
                .flat_map(|row| {
                    w.chunks_exact(WIDTH)
                        .map(|wn| row.iter().zip(wn).map(|(a, b)| a * b).sum::<f32>())
                        .collect::<Vec<_>>()
                })
                .collect()
        }
    }
}

/// The non-finite bf16 values of `b` (poison left in an output is one).
fn non_finite(b: &[u8]) -> usize {
    decode_bf16s(b).iter().filter(|v| !v.is_finite()).count()
}

/// The elements of `got` (bf16) off `want` by more than 2^-6 relative (two bf16 steps) plus a small
/// floor.
fn off_reference(got: &[u8], want: &[f32]) -> usize {
    decode_bf16s(got)
        .iter()
        .zip(want)
        .filter(|(g, w)| (*g - *w).abs() > w.abs() / 64.0 + 1e-3)
        .count()
}

/// The first output where `got` and `want` differ, named by op, byte and values.
fn first_difference(ops: &[Op], got: &[Vec<u8>], want: &[Vec<u8>]) -> Option<String> {
    ops.iter()
        .zip(got.iter().zip(want))
        .find_map(|(op, (g, w))| {
            let at = g
                .iter()
                .zip(w)
                .position(|(x, y)| x != y)
                .or((g.len() != w.len()).then(|| g.len().min(w.len())))?;
            let byte = |v: &[u8]| {
                v.get(at)
                    .map_or("none".to_string(), |b| format!("{b:#04x}"))
            };
            Some(format!(
                "op {} byte {at}: replay {} eager {}",
                op.name,
                byte(g),
                byte(w)
            ))
        })
}

// ---------------------------------------------------------------- the device

/// A backend fault, in its own words.
fn fault(what: &str, f: &Fault) -> String {
    format!("{what}: {f:?}")
}

/// A vendor code from a table call.
fn code(what: &str, c: i32) -> String {
    format!("{what}: vendor {c} ({:?})", refusal(c))
}

/// Nothing to wait for (every call is on stream 0, in order); the ghost parts are erased by plain
/// cargo.
fn none<'t>() -> Waits<'t, HipBackend> {
    Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    }
}

/// **Staging slots, reused by length**: one pinned allocation per size for the whole run instead of
/// one per transfer, all given at open.
struct Slots {
    free: Vec<SimtSlot>,
    made: usize,
}

impl Slots {
    /// The free slot of `len` bytes.
    fn take(&mut self, len: u64, what: &str) -> Result<SimtSlot, String> {
        let i = self
            .free
            .iter()
            .position(|s| HipBackend::slot_range(s).length() == len);
        Ok(self
            .free
            .swap_remove(i.ok_or_else(|| format!("no free slot of {len} bytes for {what}"))?))
    }

    /// A waited ticket's end: its event slot back to the device, a staging slot it held back here.
    fn finish(&mut self, b: &mut HipBackend, t: SimtTicket) {
        if let Some(s) = b.recycle_event(t, Tracked::assume_new()) {
            self.free.push(s);
        }
    }
}

/// **One MI210 behind the `Backend` trait**, with the probe's buffers allocated (`ranges[ix]`).
struct Probe {
    /// Declared before the backend, so the slots drop first.
    slots: Slots,
    b: HipBackend,
    side: HostSide,
    names: HostAddresses,
    ranges: Vec<DevRange>,
}

/// `slot` once a host unit of the session's host row wrote `bytes` into it.
fn filled(
    b: &HipBackend,
    host: (&mut HostSide, &mut HostAddresses),
    slot: SimtSlot,
    bytes: &[u8],
) -> Result<SimtSlot, String> {
    let (side, names) = host;
    let from = names
        .name(HOST, bytes, bytes.len() as u64)
        .ok_or("a name for the bytes")?;
    let call = HostCall {
        at: Ghost::assume_new(),
        from,
        args: Ghost::assume_new(),
        dones: Tracked::assume_new(),
    };
    let at = (BufferIx(0), 0);
    // One row, kept whole: a copy of the bytes.
    let unit = HostSliceUnit {
        slice: HostSlice::copy(bytes.len(), 1),
        op: None,
        kernel: 0,
        rank: 0,
        host: HOST,
        codec: 0,
        out_codec: 0,
        digest: [0; 32],
        src: at,
        dst: at,
        more: vec![],
    };
    Ok(side.run_host_unit(b, &HostSliceKernel, &unit, call, slot).1)
}

impl Probe {
    /// Open device 0 from the closure, load the kernel (and the pick), allocate `lay`'s buffers and
    /// a staging slot of each length.
    fn open(f: &Files, lay: &Layout) -> Result<Probe, String> {
        let mut dev = coral_backend_hip::vendor::open_device(
            0,
            &f.closure,
            coral_device_mi210::pins::MOST_COPIES,
        )
        .map_err(|e| format!("device open: {e:?}"))?;
        if let Some((files, _)) = &f.lt {
            let files: Vec<(&str, &[u8], [u8; 32])> = files
                .iter()
                .map(|(path, bytes, pin)| (path.as_str(), bytes.as_slice(), *pin))
                .collect();
            dev.open_blaslt(MatrixLibraryFiles::Tree {
                files: &files,
                so: "libhipblaslt.so.1",
            })
            .map_err(|e| format!("open_blaslt: {e:?}"))?;
        }
        let picks = f.lt.iter().map(|(_, pick)| pick.clone()).collect();
        let opener = HipOpener::new(
            dev,
            vec![f.kernel.clone()],
            picks,
            None,
            Ghost::assume_new(),
        );
        // Startup takes a certified deployment. This small one has made-up kernels and the probe
        // runs none of its plans: it needs its device table, a host at row 0 and an MI210 at row 1.
        let (model, plans) = block::without_layers("hip:gfx90a", HipBackend::copy_digest())?;
        let against = origins_of(made_up::origins(&plans)?);
        let certified =
            verify_deployment::<block::BlockLibrary<made_up::Kernels>>(&model, &plans, &against)
                .map_err(|e| format!("{e:?}"))?;
        let opened = OpenedDevices::open(
            &certified,
            vec![AtDevice {
                device_id: DEV,
                home: HOST,
                opener,
            }],
        );
        // One GPU that asks for no group: a refusal has no joined device to close.
        let refused = |x: DeviceInitError| match x.why {
            DevicesRefused::Vendor { code: c, .. } => code("open (the kernel, then the pick)", c),
            why => format!("the device did not open: {why:?}"),
        };
        let p = opened.map_err(refused)?.into_parts();
        let arena = StartupArena::new(
            p.session,
            (p.devs, p.comms),
            p.hosts,
            u64::MAX,
            Ghost::assume_new(),
        );
        let mut arena = arena.map_err(|e| format!("the arena: {e:?}"))?;
        let mut ranges = Vec::with_capacity(lay.bufs.len());
        for (name, len, _) in &lay.bufs {
            let (next, range) = arena
                .buffer(0, *len, 0)
                .map_err(|e| format!("alloc {name}: {e:?}"))?;
            arena = next;
            ranges.push(range);
        }
        let mut free = Vec::new();
        for len in lay
            .bufs
            .iter()
            .map(|(_, len, _)| *len)
            .collect::<BTreeSet<u64>>()
        {
            let (next, slot) = arena
                .slot(0, HOST, len, false)
                .map_err(|e| format!("a slot of {len} bytes: {e:?}"))?;
            arena = next;
            free.push(slot);
        }
        let mut x = arena
            .freeze(false)
            .map_err(|e| format!("the names: {e:?}"))?;
        let (b, side, names) = (x.devs.remove(0), x.hosts.remove(0), x.names);
        Ok(Probe {
            slots: Slots {
                made: free.len(),
                free,
            },
            b,
            side,
            names,
            ranges,
        })
    }

    /// Host bytes into buffer `ix` (named `what`) through a staging slot, waited.
    fn put(&mut self, ix: BufferIx, bytes: &[u8], what: &str) -> Result<(), String> {
        let dst = self.ranges[ix.0 as usize];
        if bytes.len() as u64 != dst.length() {
            return Err(format!(
                "upload of {} bytes into {what} of {}",
                bytes.len(),
                dst.length()
            ));
        }
        let s = self.slots.take(dst.length(), what)?;
        let s = filled(&self.b, (&mut self.side, &mut self.names), s, bytes)?;
        let t = self
            .b
            .upload(0, Ghost::assume_new(), s, &dst, &none())
            .map_err(|(f, _)| fault(&format!("upload {what}"), &f))?;
        self.b
            .host_wait(&t)
            .map_err(|f| fault(&format!("host_wait (upload {what})"), &f))?;
        self.slots.finish(&mut self.b, t);
        Ok(())
    }

    /// Buffer `ix` (named `what`) read back through a staging slot, waited.
    fn get(&mut self, ix: BufferIx, what: &str) -> Result<Vec<u8>, String> {
        let src = self.ranges[ix.0 as usize];
        let s = self.slots.take(src.length(), what)?;
        let t = self
            .b
            .read_into(0, Ghost::assume_new(), &src, s, &none())
            .map_err(|(f, _)| fault(&format!("read_into {what}"), &f))?;
        self.b
            .host_wait(&t)
            .map_err(|f| fault(&format!("host_wait (readback {what})"), &f))?;
        let s = self
            .b
            .recycle_event(t, Tracked::assume_new())
            .ok_or("a readback ticket without its slot")?;
        let read = HostRead {
            at: Ghost::assume_new(),
            code: Ghost::assume_new(),
            dones: Tracked::assume_new(),
        };
        let (_done, (v, s)) = self
            .side
            .run_host_read(&self.b, read, s)
            .map_err(|(f, _)| fault(&format!("the host's read of {what}"), &f))?;
        self.slots.free.push(s);
        Ok(v.as_slice().to_vec())
    }

    /// Each of `bufs` written with what its role holds before a run.
    fn fill(&mut self, lay: &Layout, bufs: &[BufferIx], rng: &mut Lcg) -> Result<(), String> {
        for &ix in bufs {
            let (name, len, role) = &lay.bufs[ix.0 as usize];
            self.put(ix, &bytes_for(*role, *len, rng), name)?;
        }
        Ok(())
    }

    /// Each of `bufs` read back.
    fn read_buffers(&mut self, lay: &Layout, bufs: &[BufferIx]) -> Result<Vec<Vec<u8>>, String> {
        bufs.iter().map(|&ix| self.get(ix, lay.name(ix))).collect()
    }

    /// Every op packed at the buffers' real addresses.
    fn pack(&mut self, ops: &[Op]) -> Result<Vec<SimtPacked>, String> {
        let frame = frame_of(&self.ranges);
        let mut packed = Vec::with_capacity(ops.len());
        for op in ops {
            let x = PackIn {
                launches: std::slice::from_ref(&op.launch),
                frame: &frame,
            };
            packed.push(
                self.b
                    .pack(&x)
                    .map_err(|e| fault(&format!("pack {}", op.name), &e))?,
            );
        }
        Ok(packed)
    }

    /// The packed ops call by call on stream 0, in order, waited (a ticket after the last).
    fn eager(&mut self, ops: &[Op], packed: &[SimtPacked]) -> Result<(), String> {
        let mut last = None;
        for (i, (op, p)) in ops.iter().zip(packed).enumerate() {
            let record = i + 1 == packed.len();
            let t = self
                .b
                .launch(0, Ghost::assume_new(), p, &none(), record)
                .map_err(|e| fault(&format!("launch {}", op.name), &e))?;
            last = t.or(last);
        }
        let t = last.ok_or("the last eager launch gave no ticket")?;
        self.b
            .host_wait(&t)
            .map_err(|e| fault("host_wait (eager)", &e))?;
        self.slots.finish(&mut self.b, t);
        Ok(())
    }

    /// One replay of `g` on stream 0, waited.
    fn replay(&mut self, g: &SimtGraph, i: u32) -> Result<(), String> {
        let t = self
            .b
            .replay(0, g, Ghost::assume_new(), &none(), true)
            .map_err(|e| fault(&format!("replay {i}"), &e))?
            .ok_or("a replay gave no ticket")?;
        self.b
            .host_wait(&t)
            .map_err(|e| fault(&format!("host_wait (replay {i})"), &e))?;
        self.slots.finish(&mut self.b, t);
        Ok(())
    }
}

// ---------------------------------------------------------------- the run

/// What the run found.
enum Verdict {
    Pass,
    Mismatch,
}

/// The eager outputs checked on the host: all finite, and each op against its host reference
/// (printed only).
fn check_eager(p: &mut Probe, lay: &Layout, ops: &[Op]) -> Result<Vec<Vec<u8>>, String> {
    let all: Vec<BufferIx> = (0..lay.bufs.len() as u64).map(BufferIx).collect();
    let host = p.read_buffers(lay, &all)?;
    let mut bad = 0;
    for op in ops {
        let got = &host[op.out.0 as usize];
        let off = off_reference(got, &reference(&op.reference, &host));
        let nf = non_finite(got);
        println!(
            "eager {}: {nf} non-finite, {off} of {} off the host reference",
            op.name,
            got.len() / 2
        );
        bad += nf;
    }
    if bad > 0 {
        return Err(
            "an eager output holds a non-finite value (poison left or a kernel fault)".into(),
        );
    }
    Ok(ops
        .iter()
        .map(|op| host[op.out.0 as usize].clone())
        .collect())
}

/// `n` replays on the first inputs, outputs poisoned before each, each compared with `eager`.
fn fixed(
    p: &mut Probe,
    lay: &Layout,
    ops: &[Op],
    g: &SimtGraph,
    eager: &[Vec<u8>],
    n: u32,
) -> Result<bool, String> {
    let outs: Vec<BufferIx> = ops.iter().map(|op| op.out).collect();
    let mut all = true;
    for i in 0..n {
        p.fill(lay, &outs, &mut Lcg(0))?;
        p.replay(g, i)?;
        match first_difference(ops, &p.read_buffers(lay, &outs)?, eager) {
            None => println!("replay {i}: outputs equal eager: yes"),
            Some(d) => {
                all = false;
                println!("replay {i}: outputs equal eager: no (first differing byte: {d})");
            }
        }
    }
    Ok(all)
}

/// `n` replays, each after new inputs and norm weights in the same buffers, each compared with an
/// eager run on them.
fn varied(
    p: &mut Probe,
    lay: &Layout,
    ops: &[Op],
    packed: &[SimtPacked],
    g: &SimtGraph,
    rng: &mut Lcg,
    n: u32,
) -> Result<bool, String> {
    let outs: Vec<BufferIx> = ops.iter().map(|op| op.out).collect();
    let fresh = lay.with(&[Role::Input, Role::Weight]);
    let (mut equal, mut first) = (0u32, None);
    for i in 0..n {
        p.fill(lay, &fresh, rng)?;
        p.fill(lay, &outs, rng)?;
        p.eager(ops, packed)?;
        let want = p.read_buffers(lay, &outs)?;
        if let Some((op, _)) = ops.iter().zip(&want).find(|(_, w)| non_finite(w) > 0) {
            return Err(format!(
                "varied {i}: eager output of op {} holds a non-finite value",
                op.name
            ));
        }
        p.fill(lay, &outs, rng)?;
        p.replay(g, i)?;
        match first_difference(ops, &p.read_buffers(lay, &outs)?, &want) {
            None => equal += 1,
            Some(d) => {
                first.get_or_insert_with(|| format!("varied replay {i}: {d}"));
            }
        }
    }
    println!("varied replays: {equal}/{n} equal eager");
    if let Some(d) = &first {
        println!("first mismatch: {d}");
    }
    Ok(equal == n)
}

fn run(o: &Opts) -> Result<Verdict, String> {
    let (lay, ops) = build(o.blaslt)?;
    let frame = frame_of(&made_up(&lay));
    for op in &ops {
        println!(
            "op {}: {} {}",
            op.name,
            op.entry,
            words_of(&lay, &op.launch)
        );
        resolved(op, &frame)?;
    }
    println!("every op's words resolve on device {DEV}");
    let f = files(o)?;
    if o.dry {
        println!("DRY RUN OK");
        return Ok(Verdict::Pass);
    }
    let mut p = Probe::open(&f, &lay)?;
    let real = frame_of(&p.ranges);
    for op in &ops {
        println!("op {} resolved words: {}", op.name, resolved(op, &real)?);
    }
    let packed = p.pack(&ops)?;
    let mut rng = Lcg(SEED);
    let all: Vec<BufferIx> = (0..lay.bufs.len() as u64).map(BufferIx).collect();
    p.fill(&lay, &all, &mut rng)?;
    p.eager(&ops, &packed)?;
    let eager = check_eager(&mut p, &lay, &ops)?;
    let refs: Vec<&SimtPacked> = packed.iter().collect();
    // Each op behind all before it: the graph runs them one after the other, as the eager run does.
    let needs = one_after_the_other(refs.len());
    let (g, _) =
        p.b.capture(&refs, needs.as_ref())
            .map_err(|e| fault("capture", &e))?;
    println!(
        "capture: ok ({} ops; the backend checked the vendor's read-back nodes and edges against them in order)",
        refs.len()
    );
    println!(
        "read-back: not given to the caller (coral-backend-gpu's SimtGraph has no accessor for its nodes or edges)"
    );
    let pass = match o.mode {
        Mode::Fixed(n) => fixed(&mut p, &lay, &ops, &g, &eager, n)?,
        Mode::Varied(n) => varied(&mut p, &lay, &ops, &packed, &g, &mut rng, n)?,
    };
    p.b.drain().map_err(|e| fault("drain", &e))?;
    p.b.destroy_graph(g)
        .map_err(|e| fault("destroy_graph", &e))?;
    println!(
        "destroy_graph: ok; staging slots allocated: {}",
        p.slots.made
    );
    Ok(if pass {
        Verdict::Pass
    } else {
        Verdict::Mismatch
    })
}

fn main() {
    let o = match parse(std::env::args().skip(1), |v| std::env::var(v).ok()) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("simt_capture: {e}");
            std::process::exit(2);
        }
    };
    if !o.dry {
        let (lease, job) = (std::env::var(LEASE_ENV).ok(), std::env::var(JOB_ENV).ok());
        if lease.as_deref().is_none_or(str::is_empty) || lease != job {
            println!(
                "REFUSED: {LEASE_ENV} ({lease:?}) must equal {JOB_ENV} ({job:?}) to open a GPU"
            );
            std::process::exit(4);
        }
    }
    let code = match run(&o) {
        Ok(Verdict::Pass) if o.dry => 0,
        Ok(Verdict::Pass) => {
            println!("RESULT PASS");
            0
        }
        Ok(Verdict::Mismatch) => {
            println!("RESULT FAIL");
            1
        }
        Err(e) => {
            println!("ERROR: {e}");
            println!("RESULT FAIL");
            2
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_kernel_mi210::binaries::matmul::LT_L31_TP1_O_M4_8C4E3458;
    use coral_plan_schema::binary::constant;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_string).collect()
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    const REQUIRED_PATH_ARGS: &str = "--repo r --objects o --rocm-root c";

    /// The default mode is 10 fixed replays; `--varied` alone is 1,000 varied ones; a number after
    /// it sets the count.
    #[test]
    fn modes_parse() {
        assert_eq!(
            parse(args(REQUIRED_PATH_ARGS), no_env).unwrap().mode,
            Mode::Fixed(10)
        );
        assert_eq!(
            parse(args(&format!("{REQUIRED_PATH_ARGS} --replays 3")), no_env)
                .unwrap()
                .mode,
            Mode::Fixed(3)
        );
        assert_eq!(
            parse(args(&format!("--varied {REQUIRED_PATH_ARGS}")), no_env)
                .unwrap()
                .mode,
            Mode::Varied(1000)
        );
        let o = parse(
            args(&format!("--varied 5 --dry-run {REQUIRED_PATH_ARGS}")),
            no_env,
        )
        .unwrap();
        assert_eq!((o.mode, o.dry), (Mode::Varied(5), true));
    }

    /// Paths fall back to their variables, a flag wins over its variable; negative controls: both
    /// modes, `--blaslt` without a hipBLASLt root, a missing path and an unknown flag are refused.
    #[test]
    fn paths_and_refusals() {
        let env = |v: &str| Some(format!("env-{v}"));
        let o = parse(args("--repo r --blaslt"), env).unwrap();
        assert_eq!(o.repo, PathBuf::from("r"));
        assert_eq!(o.objects, PathBuf::from("env-CORAL_OBJECTS"));
        assert_eq!(o.lt_root, Some(PathBuf::from("env-CORAL_LT_ROOT")));
        assert!(parse(
            args(&format!("{REQUIRED_PATH_ARGS} --replays 3 --varied")),
            no_env
        )
        .is_err());
        assert!(parse(args(&format!("{REQUIRED_PATH_ARGS} --blaslt")), no_env).is_err());
        assert!(parse(args("--repo r --objects o"), no_env).is_err());
        assert!(parse(args(&format!("{REQUIRED_PATH_ARGS} --bogus")), no_env).is_err());
    }

    /// bf16 rounds to nearest even; the seeded fill is deterministic, finite and inside its scale.
    #[test]
    fn seeded_fill() {
        assert_eq!(to_bf16(1.0), 0x3f80);
        assert_eq!(
            to_bf16(1.0 + 1.0 / 256.0),
            0x3f80,
            "a tie goes to the even neighbor"
        );
        assert_eq!(
            to_bf16(1.0 + 3.0 / 256.0),
            0x3f82,
            "a tie goes to the even neighbor, upward"
        );
        let (a, b) = (Lcg(7).bytes(1000, 0.5), Lcg(7).bytes(1000, 0.5));
        assert_eq!(a, b);
        assert_ne!(a, Lcg(8).bytes(1000, 0.5));
        assert!(decode_bf16s(&a)
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 0.5));
        assert_eq!(non_finite(&[POISON; 8]), 4, "the poison is non-finite");
    }

    /// The bucket, the workspace and the digest that the catalog has for the pick are those of the
    /// manifest startup reads.
    #[test]
    fn the_picks_facts_are_its_manifests() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../std/kernels/mi210/kernels/hipblaslt/manifests");
        let parts =
            pick_parts(&std::fs::read(dir.join(format!("{PICK}.manifest"))).unwrap()).unwrap();
        let of = &LT_L31_TP1_O_M4_8C4E3458;
        assert_eq!(of.entry, PICK);
        let [lo, hi, workspace] =
            ["ROWS_LO", "ROWS_HI", "WORKSPACE_MAX"].map(|n| constant(of, n) as u64);
        assert_eq!((parts.rows, parts.max_workspace), ((lo, hi), workspace));
        let (lay, _) = build(true).unwrap();
        assert_eq!(
            lay.bufs
                .iter()
                .find(|(name, _, _)| name == "ws_P")
                .map(|b| b.1),
            Some(workspace)
        );
        assert_eq!(Some(parts.digest), table_digest_of(PICK));
    }

    /// The ops, host-side: D (and P) read A's output, every output is its own buffer, every launch
    /// has its catalog digest and resolves on a made-up frame (what the dry run checks before any
    /// file).
    #[test]
    fn ops_build_and_resolve() {
        for blaslt in [false, true] {
            let (lay, ops) = build(blaslt).unwrap();
            assert_eq!(ops.len(), if blaslt { 5 } else { 4 });
            let y_a = ops[0].out;
            let last = ops.last().unwrap();
            assert!(
                matches!(last.reference, Reference::Norm { x, .. } if x == y_a),
                "D reads A's output"
            );
            let mut outs: Vec<u64> = ops.iter().map(|o| o.out.0).collect();
            outs.sort_unstable();
            outs.dedup();
            assert_eq!(outs.len(), ops.len());
            let frame = frame_of(&made_up(&lay));
            for op in &ops {
                assert_eq!(op.launch.digest.len(), 32);
                resolved(op, &frame).unwrap();
            }
        }
    }

    /// The first difference names the op and the byte; equal outputs give none.
    #[test]
    fn first_difference_names_the_byte() {
        let (_, ops) = build(false).unwrap();
        let want = vec![vec![1u8, 2, 3]; ops.len()];
        assert_eq!(first_difference(&ops, &want, &want), None);
        let mut got = want.clone();
        got[3][2] = 9;
        assert_eq!(
            first_difference(&ops, &got, &want).unwrap(),
            "op D byte 2: replay 0x09 eager 0x03"
        );
    }
}
