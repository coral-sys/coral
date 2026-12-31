//! **graph-readback**: capture one whole served step (every launch of one step class of a served
//! program: kernels, hipBLASLt products, the in-place all-reduces and the all-gather) as one graph
//! per GPU through the HIP FFI, read its nodes and edges back before the first launch and compare
//! them with the launch list (controls: a node and an edge removed from the expected list must each
//! be reported), then measure it against the same launches run eagerly: bit equality, step latency
//! under the 1% rule, depth 2, re-captures, capture time and memory, and a clean communicator
//! teardown.
//!
//! ```text
//! graph-readback dry --kernels DIR --objs DIR --program F [--program G]
//! graph-readback run --kernels DIR --objs DIR --lt-tree DIR --program F [--program G] [--rccl FILE --rccl-sha HEX]
//!                    --out DIR [--steps N] [--recaptures R] [--depth2 N] [--diag | --slots [--chain]]
//! ```
//! One `--program` per rank, in rank order (`program::parse`). `--kernels` is
//! `coral/std/kernels/mi210/kernels`; `--objs` holds `<entry>.hsaco`, each checked against its
//! manifest's digest; `--lt-tree` is the pinned hipBLASLt tree. The other modes are `refusals`
//! ([`refusals`]), `lt-query` and `lt-time` ([`hipblaslt`]). `dry` makes no GPU call. `run`,
//! `lt-query` and `lt-time` refuse to start (exit 4) unless `CORAL_GPU_LEASE` equals
//! `SLURM_JOB_ID`. Exit: 0 pass, 1 a check failed, 2 an error, 3 a hang (120 s start-up, then 10 s
//! without progress), 4 refused.

mod check;
mod diag;
mod family;
mod hipblaslt;
mod manifest;
mod program;
mod refusals;
mod slots;

use std::collections::BTreeMap;
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use coral_driver_hip::closure::name_refused;
use coral_driver_hip::hipblaslt::HipblasLt;
use coral_driver_hip::{
    DeviceBuffer, EventHandle, KernelArgs, LiveHipFfi, NodeKind, PinnedBytes, RocmClosure,
    RCCL_BFLOAT16,
};
use coral_driver_ffi::blaslt::{LtHandle, LtPick};
use coral_driver_ffi::coll_lib::{CollComm, CollLibrary};
use coral_driver_ffi::gpu::{CollCall, CollOp, RankOf};
use coral_driver_ffi::{GraphHandle, KernelHandle, LibRun, MappedHostAlloc, RawAddr};

use manifest::Manifest;
use program::{Arg, Kind as CallKind, Program, Word};

static PROGRESS: AtomicU64 = AtomicU64::new(0);
static STARTING: AtomicBool = AtomicBool::new(true);
/// Each rank's stage, printed on a hang (index = rank; see `STAGES`).
static STAGE: [std::sync::atomic::AtomicUsize; 2] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];
const STAGES: [&str; 9] = [
    "start-up",
    "measuring",
    "measured",
    "reporting",
    "teardown barrier",
    "dropping the runtime (its graphs)",
    "communicator barrier",
    "aborting communicator",
    "teardown done",
];

fn stage(k: usize, s: usize) {
    if let Some(a) = STAGE.get(k) {
        a.store(s, Ordering::Relaxed);
    }
    tick();
}

fn stages() -> String {
    STAGE
        .iter()
        .enumerate()
        .map(|(k, a)| format!("rank {k}: {}", STAGES[a.load(Ordering::Relaxed).min(8)]))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Set by any rank whose free memory falls under the re-capture floor: every rank stops
/// re-capturing together.
static LOW_MEMORY: AtomicBool = AtomicBool::new(false);

fn tick() {
    PROGRESS.fetch_add(1, Ordering::Relaxed);
}

fn err<T: std::fmt::Debug>(what: &str) -> impl Fn(T) -> String + '_ {
    move |x| format!("{what}: {x:?}")
}

/// The options.
struct Opts {
    mode: String,
    kernels: PathBuf,
    objs: PathBuf,
    lt_tree: Option<PathBuf>,
    rocm_root: PathBuf,
    programs: Vec<PathBuf>,
    rccl: Option<PathBuf>,
    rccl_sha: Option<String>,
    tuner: Option<PathBuf>,
    out: PathBuf,
    steps: usize,
    recaptures: usize,
    depth2: usize,
    pick: Option<String>,
    query_rows: Vec<u64>,
    diag: bool,
    slots: bool,
    chain: bool,
    table: Option<PathBuf>,
}

fn parse_opts() -> Result<Opts, String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mode = a
        .first()
        .cloned()
        .ok_or("usage: graph-readback dry|run --kernels DIR --objs DIR --program F ...")?;
    let get = |k: &str| a.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let all = |k: &str| {
        a.windows(2)
            .filter(|w| w[0] == k)
            .map(|w| PathBuf::from(&w[1]))
            .collect::<Vec<_>>()
    };
    let num = |k: &str, d: usize| -> Result<usize, String> {
        get(k).map_or(Ok(d), |v| {
            v.parse().map_err(|_| format!("{k}: not a number: {v}"))
        })
    };
    Ok(Opts {
        mode,
        kernels: get("--kernels")
            .map(PathBuf::from)
            .ok_or("--kernels DIR is required")?,
        objs: get("--objs")
            .map(PathBuf::from)
            .ok_or("--objs DIR is required")?,
        lt_tree: get("--lt-tree").map(PathBuf::from),
        rocm_root: get("--rocm-root").map_or_else(|| PathBuf::from("/opt"), PathBuf::from),
        programs: all("--program"),
        rccl: get("--rccl").map(PathBuf::from),
        rccl_sha: get("--rccl-sha"),
        tuner: get("--tuner").map(PathBuf::from),
        out: get("--out").map_or_else(|| PathBuf::from("."), PathBuf::from),
        steps: num("--steps", 10_000)?,
        recaptures: num("--recaptures", 100)?,
        depth2: num("--depth2", 1_000)?,
        pick: get("--pick"),
        query_rows: get("--rows").map_or(Ok(Vec::new()), |v| {
            v.split(',')
                .map(|x| {
                    x.parse::<u64>()
                        .map_err(|_| format!("--rows: not a number: {x}"))
                })
                .collect()
        })?,
        diag: a.iter().any(|x| x == "--diag"),
        slots: a.iter().any(|x| x == "--slots"),
        chain: a.iter().any(|x| x == "--chain"),
        table: get("--table").map(PathBuf::from),
    })
}

/// The lease guard: 0 inside the lease job, else 4 after printing why.
fn lease_guard() -> i32 {
    let lease = std::env::var("CORAL_GPU_LEASE").unwrap_or_default();
    let job = std::env::var("SLURM_JOB_ID").ok();
    if lease.is_empty() {
        println!(
            "graph-readback: REFUSED: CORAL_GPU_LEASE is unset: no GPU call outside a lease job"
        );
        return 4;
    }
    if job.as_deref() != Some(lease.as_str()) {
        println!(
            "graph-readback: REFUSED: CORAL_GPU_LEASE={lease} is not this Slurm job (SLURM_JOB_ID={})",
            job.as_deref().unwrap_or("unset")
        );
        return 4;
    }
    println!("graph-readback: lease {lease} = Slurm job {lease}");
    0
}

/// The manifests and objects the programs name.
struct Catalog {
    families: BTreeMap<String, Vec<family::Param>>,
    manifests: BTreeMap<String, Manifest>,
    objects: BTreeMap<String, (Vec<u8>, [u8; 32])>,
}

/// The catalog of `progs`, with every problem the dry check finds.
fn load_catalog(o: &Opts, progs: &[Program]) -> Result<(Catalog, Vec<String>), String> {
    let mut texts = Vec::new();
    let dir = o.kernels.join("gfx90a");
    for ent in std::fs::read_dir(&dir).map_err(|x| format!("{}: {x}", dir.display()))? {
        let path = ent.map_err(|x| format!("{}: {x}", dir.display()))?.path();
        if path.extension().and_then(|x| x.to_str()) == Some("family") {
            texts.push(
                std::fs::read_to_string(&path).map_err(|x| format!("{}: {x}", path.display()))?,
            );
        }
    }
    let mut c = Catalog {
        families: family::parse(&texts),
        manifests: BTreeMap::new(),
        objects: BTreeMap::new(),
    };
    let mut problems = Vec::new();
    for p in progs {
        for call in &p.calls {
            if c.manifests.contains_key(&call.entry)
                || matches!(call.kind, CallKind::AllReduce | CallKind::AllGather)
            {
                continue;
            }
            let lt = call.kind == CallKind::HipBlasLt;
            let dir = if lt {
                "hipblaslt/manifests"
            } else {
                "gfx90a/manifests"
            };
            let m = manifest::read(&o.kernels.join(dir).join(format!("{}.manifest", call.entry)))?;
            if !lt {
                let path = o.objs.join(format!("{}.hsaco", call.entry));
                let bytes = std::fs::read(&path).map_err(|x| format!("{}: {x}", path.display()))?;
                let whole = manifest::sha256(&bytes);
                let ok = match &m.text_sha {
                    Some(t) => {
                        manifest::text_sha(&bytes)
                            .map(|d| manifest::hex(&d))
                            .as_deref()
                            == Some(t.as_str())
                    }
                    None => manifest::hex(&whole) == m.code_sha,
                };
                if !ok {
                    problems.push(format!(
                        "object {}: digest {} does not match its manifest",
                        call.entry,
                        manifest::hex(&whole)
                    ));
                }
                c.objects.insert(call.entry.clone(), (bytes, whole));
            }
            c.manifests.insert(call.entry.clone(), m);
        }
        for x in program::check(p, &c.manifests) {
            problems.push(format!("rank {}: {x}", p.rank));
        }
    }
    Ok((c, problems))
}

/// One GPU: its runtime, hipBLASLt handle, regions, kernels, picks, and the step's outputs.
struct Rank {
    k: usize,
    prog: Program,
    hip: LiveHipFfi,
    lt: LtHandle<HipblasLt>,
    regions: BTreeMap<u32, DeviceBuffer>,
    kern: BTreeMap<String, KernelHandle>,
    /// Each pick, admitted at the step's row count as a server admits it.
    picks: BTreeMap<String, LtPick>,
    args: Vec<Option<Vec<Arg>>>,
    meta: Vec<u8>,
    outs: Vec<(u32, u64, u64)>,
    reference: Vec<u8>,
    stage: Stage,
    /// The stream the staging copies run on (0; the two-slot run refills and reads on 1).
    copy_stream: u32,
    comm: Option<CollComm>,
    rccl: Option<Arc<CollLibrary>>,
}

const CHUNK: usize = 64 << 20;

/// The host's side of every copy: mapped pinned memory, copied by address as a server copies, each
/// copy waited for by its own event.
pub(crate) struct Stage {
    host: MappedHostAlloc,
    ev: EventHandle,
}

impl Stage {
    pub(crate) fn new(rt: &mut LiveHipFfi) -> Result<Stage, String> {
        let host = rt.host_alloc_mapped(CHUNK).map_err(err("host memory"))?;
        let ev = rt.event_create(0).map_err(err("event_create"))?;
        Ok(Stage { host, ev })
    }

    /// One copy on stream `s`, and the host's wait for it alone.
    fn copy(
        &self,
        rt: &mut LiveHipFfi,
        s: u32,
        to: RawAddr,
        from: RawAddr,
        len: usize,
    ) -> Result<(), String> {
        rt.copy_raw(s, to, from, len).map_err(err("copy"))?;
        rt.event_record_on(s, self.ev)
            .map_err(err("event_record"))?;
        rt.event_sync(self.ev).map_err(err("event_sync"))?;
        tick();
        Ok(())
    }

    /// `n` bytes made by `fill(chunk_offset, chunk)` to device address `to`.
    pub(crate) fn put(
        &mut self,
        rt: &mut LiveHipFfi,
        s: u32,
        to: u64,
        n: u64,
        fill: &mut dyn FnMut(u64, &mut [u8]),
    ) -> Result<(), String> {
        let mut buf = vec![0u8; CHUNK.min(usize::try_from(n).map_err(|_| "size")?)];
        let mut done = 0u64;
        while done < n {
            let len = (n - done).min(CHUNK as u64) as usize;
            fill(done, &mut buf[..len]);
            self.host.write(0, &buf[..len]);
            let from = RawAddr::MappedHost(self.host.dev_addr());
            self.copy(rt, s, RawAddr::Device(to + done), from, len)?;
            done += len as u64;
        }
        Ok(())
    }

    /// Visits the `n` bytes at device address `from`, chunk by chunk.
    pub(crate) fn get(
        &mut self,
        rt: &mut LiveHipFfi,
        s: u32,
        from: u64,
        n: u64,
        visit: &mut dyn FnMut(&[u8]),
    ) -> Result<(), String> {
        let mut buf = vec![0u8; CHUNK.min(usize::try_from(n).map_err(|_| "size")?)];
        let mut done = 0u64;
        while done < n {
            let len = (n - done).min(CHUNK as u64) as usize;
            let to = RawAddr::MappedHost(self.host.dev_addr());
            self.copy(rt, s, to, RawAddr::Device(from + done), len)?;
            self.host
                .read(0, &mut buf[..len])
                .map_err(err("a read of the host's memory"))?;
            visit(&buf[..len]);
            done += len as u64;
        }
        Ok(())
    }
}

impl Rank {
    fn addr(&self, r: u32, off: u64) -> Result<u64, String> {
        Ok(self.regions.get(&r).ok_or("no region")?.addr() + off)
    }

    /// The address and the length of word `w`'s bytes, which lie inside its region.
    fn place(&self, w: Word) -> Result<(u64, u64), String> {
        let (r, off, n) = self.prog.range(w).ok_or("range")?;
        let of = self.regions.get(&r).ok_or("region")?;
        let end = off.checked_add(n).ok_or("range")?;
        (end <= of.len() as u64)
            .then_some((of.addr() + off, n))
            .ok_or_else(|| format!("{w:?} ends behind its region"))
    }

    /// Copy `n` bytes made by `fill(chunk_offset, chunk)` to region `r` at `off`, through the
    /// staging buffer.
    fn upload_with(
        &mut self,
        r: u32,
        off: u64,
        n: u64,
        fill: &mut dyn FnMut(u64, &mut [u8]),
    ) -> Result<(), String> {
        let to = self.regions.get(&r).ok_or("no region")?.addr() + off;
        self.stage.put(&mut self.hip, self.copy_stream, to, n, fill)
    }

    /// Visit region `r`'s bytes `[off, off + n)` chunk by chunk.
    fn download_with(
        &mut self,
        r: u32,
        off: u64,
        n: u64,
        visit: &mut dyn FnMut(&[u8]),
    ) -> Result<(), String> {
        let from = self.regions.get(&r).ok_or("no region")?.addr() + off;
        self.stage
            .get(&mut self.hip, self.copy_stream, from, n, visit)
    }

    /// Zero every output range (before a compared step).
    fn clear(&mut self) -> Result<(), String> {
        for (r, off, n) in self.outs.clone() {
            self.upload_with(r, off, n, &mut |_, c| c.fill(0))?;
        }
        Ok(())
    }

    /// Every output range's bytes, concatenated (the reference run).
    fn read_outputs(&mut self) -> Result<Vec<u8>, String> {
        let mut v = Vec::new();
        for (r, off, n) in self.outs.clone() {
            self.download_with(r, off, n, &mut |c| v.extend_from_slice(c))?;
        }
        Ok(v)
    }

    /// Whether every output byte equals the reference's, and how many activation values are not
    /// finite.
    fn equal(&mut self) -> Result<(bool, usize), String> {
        let reference = std::mem::take(&mut self.reference);
        let mut at = 0usize;
        let (mut same, mut nonfinite) = (true, 0usize);
        let mut res = Ok(());
        for (r, off, n) in self.outs.clone() {
            let act = self.prog.regions.get(&r).map(|x| x.0.as_str()) == Some("Activation");
            res = self.download_with(r, off, n, &mut |c| {
                same &= reference.get(at..at + c.len()) == Some(c);
                if act {
                    nonfinite += count_nonfinite(c);
                }
                at += c.len();
            });
            if res.is_err() {
                break;
            }
        }
        let whole = at == reference.len();
        self.reference = reference;
        res.map(|()| (same && whole, nonfinite))
    }

    /// Issue every call of the step on stream 0 (into the open capture, or eagerly).
    fn issue(&mut self) -> Result<(), String> {
        for n in 0..self.prog.calls.len() {
            self.issue_one(n)?;
        }
        Ok(())
    }

    /// Issue call `n` of the step on stream 0.
    fn issue_one(&mut self, n: usize) -> Result<(), String> {
        {
            // Progress per call: a long capture (hundreds of calls, each diffing the node list) is
            // not a hang; a stuck call marks nothing.
            tick();
            let c = &self.prog.calls[n];
            match c.kind {
                CallKind::Kernel => {
                    let id = *self.kern.get(&c.entry).ok_or("kernel not registered")?;
                    let mut ka = KernelArgs::new();
                    for a in self.args[n].as_ref().ok_or("no arguments")? {
                        let went = match *a {
                            Arg::Ptr(w) => {
                                let (r, off, _) = self.prog.range(w).ok_or("range")?;
                                ka.add_address(self.addr(r, off)?)
                            }
                            Arg::Null => ka.add_number(0, 8),
                            Arg::I64(v) => ka.add_number(v.cast_unsigned(), 8),
                            Arg::I32(v) => ka.add_number(u64::from(v.cast_unsigned()), 4),
                            Arg::F32(b) => ka.add_number(u64::from(b), 4),
                        };
                        if !went {
                            return Err("more arguments than a launch takes".into());
                        }
                    }
                    let grid = c.grid;
                    self.hip
                        .launch_with_args_on(0, id, &ka, Some(grid))
                        .map_err(|x| format!("call {n} {}: {x:?}", c.entry))?;
                }
                CallKind::HipBlasLt => {
                    let pick = self.picks.get(&c.entry).ok_or("no pick")?;
                    let w = &c.words;
                    let (a, b, d, ws) = (
                        self.place(w[0])?.0,
                        self.place(w[1])?.0,
                        self.place(w[2])?.0,
                        self.place(w[4])?,
                    );
                    let run = LibRun {
                        pick: pick.index(),
                        m: self.prog.rows as u64,
                        addrs: [a, b, d, d],
                        workspace: ws.0,
                        workspace_len: ws.1,
                    };
                    self.lt
                        .matmul_call(true, pick, &run, &self.hip)
                        .map_err(|x| format!("call {n} {}: {x:?}", c.entry))?;
                }
                CallKind::AllReduce | CallKind::AllGather => {
                    let (Some(comm), Some(rccl)) = (&self.comm, &self.rccl) else {
                        return Err(format!("call {n}: a collective without a communicator"));
                    };
                    let at = |x: Word| -> Result<u64, String> {
                        let (r, off, _) = self.prog.range(x).ok_or("range")?;
                        self.addr(r, off)
                    };
                    let (op, send, recv, count) = match (c.kind, c.words.as_slice()) {
                        (CallKind::AllReduce, [b, Word::C(n)]) => {
                            (CollOp::AllReduceSum, at(*b)?, at(*b)?, *n)
                        }
                        (CallKind::AllGather, [s, r, Word::C(n)]) => {
                            (CollOp::AllGather, at(*s)?, at(*r)?, *n)
                        }
                        _ => return Err(format!("call {n}: bad collective words")),
                    };
                    let count = usize::try_from(count).map_err(|_| "count")?;
                    let a = CollCall {
                        op,
                        send,
                        recv,
                        count,
                        dtype: RCCL_BFLOAT16,
                    };
                    rccl.run_coll(comm, true, &a, &self.hip)
                        .map_err(|x| format!("call {n} {}: {x:?}", c.entry))?;
                }
            }
        }
        Ok(())
    }

    /// Capture the step: (graph, recording ms, instantiation ms).
    fn capture(&mut self) -> Result<(GraphHandle, f64, f64), String> {
        let t0 = Instant::now();
        self.hip.begin_capture().map_err(err("begin_capture"))?;
        if let Err(x) = self.issue() {
            return Err(match self.hip.end_capture() {
                Ok(_) => x,
                Err(c) => format!("{x}; end_capture: {c:?}"),
            });
        }
        let t1 = Instant::now();
        let exec = self.hip.end_capture().map_err(err("end_capture"))?;
        let t2 = Instant::now();
        tick();
        Ok((exec, elapsed_ms(t0, t1), elapsed_ms(t1, t2)))
    }
}

/// bf16 values in `c` (little-endian pairs) whose exponent is all ones: infinities and NaNs.
fn count_nonfinite(c: &[u8]) -> usize {
    c.chunks_exact(2)
        .filter(|p| u16::from_le_bytes([p[0], p[1]]) & 0x7f80 == 0x7f80)
        .count()
}

fn elapsed_ms(a: Instant, b: Instant) -> f64 {
    (b - a).as_secs_f64() * 1e3
}

fn pct(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s.get(((s.len().max(1) - 1) as f64 * p).round() as usize)
        .copied()
        .unwrap_or(0.0)
}

/// Deterministic bf16 values in [2^-7, 2^-6), seeded by (rank, region) and the byte offset.
fn bf16_fill(seed: u64, at: u64, c: &mut [u8]) {
    let mut x =
        (seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ at.wrapping_mul(0xbf58_476d_1ce4_e5b9)) | 1;
    for pair in c.chunks_mut(2) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let h = (0x3c00u16 | (x as u16 & 0x03ff)).to_le_bytes();
        for (d, s) in pair.iter_mut().zip(h) {
            *d = s;
        }
    }
}

/// The integer at word `at` of a manifest line.
fn int(w: &[String], at: usize) -> Result<i64, String> {
    w.get(at)
        .ok_or("short line")?
        .parse::<i64>()
        .map_err(|_| "not a number".to_string())
}

fn i32_of(v: i64) -> Result<i32, String> {
    i32::try_from(v).map_err(|_| "out of range".to_string())
}

/// Open GPU `k` for its program: runtime, hipBLASLt handle, regions (weights and the KV pool
/// filled, the metadata written), kernels, picks and the output ranges.
fn open_rank(cat: &Catalog, library: &Arc<HipblasLt>, prog: Program) -> Result<Rank, String> {
    let k = prog.rank;
    let mut rt = LiveHipFfi::open_on_device(i32::try_from(k).map_err(|_| "rank")?)
        .map_err(err("open runtime"))?;
    rt.bind_device().map_err(err("bind"))?;
    let lt = LtHandle::blas_on(Arc::clone(library), rt.device_bind())
        .map_err(err("hipBLASLt handle"))?;
    let stage = Stage::new(&mut rt)?;
    let meta = program::metadata(&prog)?;
    let mut r = Rank {
        k,
        prog,
        hip: rt,
        lt,
        regions: BTreeMap::new(),
        kern: BTreeMap::new(),
        picks: BTreeMap::new(),
        args: Vec::new(),
        meta,
        outs: Vec::new(),
        reference: Vec::new(),
        stage,
        copy_stream: 0,
        comm: None,
        rccl: None,
    };
    let regions = r.prog.regions.clone();
    for (&i, (kind, bytes)) in &regions {
        let n = usize::try_from(*bytes).map_err(|_| "region size")?;
        r.regions.insert(i, r.hip.malloc(n).map_err(err("malloc"))?);
        let seed = (k as u64 + 1) * 1000 + u64::from(i);
        match kind.as_str() {
            "Weights" | "State" => {
                r.upload_with(i, 0, *bytes, &mut |at, c| bf16_fill(seed, at, c))?
            }
            "Meta" => {
                let m = r.meta.clone();
                r.upload_with(i, 0, *bytes, &mut |at, c| {
                    let a = at as usize;
                    c.copy_from_slice(&m[a..a + c.len()]);
                })?;
            }
            _ => r.upload_with(i, 0, *bytes, &mut |_, c| c.fill(0))?,
        }
        println!("graph-readback: rank {k} region {i} {kind} {bytes} bytes ready");
        tick();
    }
    r.outs = program::outputs(&r.prog, &r.meta);
    for (entry, (bytes, digest)) in &cat.objects {
        if !r.prog.calls.iter().any(|c| &c.entry == entry) {
            continue;
        }
        let m = cat.manifests.get(entry).ok_or("no manifest")?;
        let code = PinnedBytes::check(bytes, digest).map_err(|_| format!("{entry}: pin"))?;
        let sym = CString::new(m.symbol.clone()).map_err(|_| "symbol")?;
        let id = r
            .hip
            .register_pinned(&code, &sym, [1, 1, 1], [m.block, 1, 1], m.shared, false)
            .map_err(err("register"))?;
        r.kern.insert(entry.clone(), id);
    }
    let rows = r.prog.rows as u64;
    for c in r.prog.calls.clone() {
        if c.kind == CallKind::Kernel {
            let m = cat.manifests.get(&c.entry).ok_or("no manifest")?;
            r.args.push(Some(program::kernel_args(&r.prog, &c, m)?));
            continue;
        }
        r.args.push(None);
        if c.kind != CallKind::HipBlasLt || r.picks.contains_key(&c.entry) {
            continue;
        }
        let m = cat.manifests.get(&c.entry).ok_or("no lt manifest")?;
        let pick = hipblaslt::admit(&r.lt, m, rows, &r.hip)?;
        r.picks.insert(c.entry.clone(), pick);
    }
    Ok(r)
}

/// The read-back, in the check's form.
type ReadBack = (Vec<check::Node>, Vec<(u64, u64)>);

fn read_back(r: &mut Rank, exec: GraphHandle) -> Result<ReadBack, String> {
    let ns = r.hip.graph_nodes(exec).map_err(err("graph_nodes"))?;
    let es = r.hip.graph_edges(exec).map_err(err("graph_edges"))?;
    let nodes = ns
        .iter()
        .map(|n| {
            let kernel = n.kind == NodeKind::Kernel;
            check::Node {
                kind: match n.kind {
                    NodeKind::Kernel => check::Kind::Kernel,
                    NodeKind::Lib(_) => check::Kind::Lib,
                    other => check::Kind::Other(format!("{other:?}")),
                },
                call: n.call,
                func: if kernel { n.func } else { 0 },
                shape: if kernel {
                    (n.grid, n.block, n.shared_mem)
                } else {
                    ([0; 3], [0; 3], 0)
                },
            }
        })
        .collect();
    Ok((nodes, es.iter().map(|x| (x.from, x.to)).collect()))
}

/// The expected calls of the step.
fn expected_calls(r: &Rank, cat: &Catalog) -> Result<Vec<check::Call>, String> {
    let mut v = Vec::new();
    for (n, c) in r.prog.calls.iter().enumerate() {
        v.push(match c.kind {
            CallKind::Kernel => {
                let id = *r.kern.get(&c.entry).ok_or("kernel")?;
                let (func, _, _, _) = r.hip.kernel_launch(id).ok_or("kernel_launch")?;
                let m = cat.manifests.get(&c.entry).ok_or("manifest")?;
                check::Call::Kernel(check::Node {
                    kind: check::Kind::Kernel,
                    call: Some(n as u64),
                    func,
                    shape: (c.grid, [m.block, 1, 1], m.shared),
                })
            }
            _ => check::Call::Lib,
        });
    }
    Ok(v)
}

/// The expected parameter bytes of kernel call `n`.
fn param_bytes(r: &Rank, n: usize) -> Result<Vec<u8>, String> {
    let mut v = Vec::new();
    for a in r.args[n].as_ref().ok_or("no arguments")? {
        match *a {
            Arg::Ptr(w) => {
                let (reg, off, _) = r.prog.range(w).ok_or("range")?;
                v.extend_from_slice(&r.addr(reg, off)?.to_le_bytes());
            }
            Arg::Null => v.extend_from_slice(&0u64.to_le_bytes()),
            Arg::I64(x) => v.extend_from_slice(&x.to_le_bytes()),
            Arg::I32(x) => v.extend_from_slice(&x.to_le_bytes()),
            Arg::F32(b) => v.extend_from_slice(&b.to_le_bytes()),
        }
    }
    Ok(v)
}

/// What one rank measured.
#[derive(Default)]
struct Measured {
    pass: bool,
    /// The most non-finite activation values any compared run held (the eager reference included).
    nonfinite: usize,
    eager: [Vec<f64>; 2],
    captured: Vec<f64>,
    submit: [Vec<f64>; 2],
    eager_starts: Vec<Instant>,
    captured_starts: Vec<Instant>,
}

/// The read-back check of graph `exec` (nodes, edges, parameter bytes, controls); writes the node
/// and edge list and returns whether it matched with every control passing, and the milliseconds
/// the read-back and comparison took.
fn check_graph(
    r: &mut Rank,
    cat: &Catalog,
    o: &Opts,
    exec: GraphHandle,
    times: (f64, f64),
) -> Result<(bool, f64), String> {
    let tag = format!("rows={} rank={}", r.prog.rows, r.k);
    let t = Instant::now();
    let (nodes, edges) = read_back(r, exec)?;
    let calls = expected_calls(r, cat)?;
    let exp = check::expected(&calls, &nodes, &edges);
    let mut diffs = check::diff(&exp, &nodes, &edges);
    for (j, nd) in nodes.iter().enumerate() {
        let Some(c) = nd.call else { continue };
        if nd.kind != check::Kind::Kernel
            || r.prog.calls.get(c as usize).map(|x| x.kind) != Some(CallKind::Kernel)
        {
            continue;
        }
        let (_, bytes) = r
            .hip
            .graph_node_params(exec, j as u64)
            .map_err(err("graph_node_params"))?;
        if bytes != param_bytes(r, c as usize)? {
            diffs.push(format!(
                "node {j} (call {c} {}): parameter bytes differ from the launch",
                r.prog.calls[c as usize].entry
            ));
        }
    }
    let rb_ms = elapsed_ms(t, Instant::now());
    // The controls' place: the first kernel call with a call before and after it (an edge in and an
    // edge out).
    let n_calls = r.prog.calls.len();
    let place = (1..n_calls.saturating_sub(1)).find(|&c| r.prog.calls[c].kind == CallKind::Kernel);
    let (ctl, ctl_ok) = match place {
        Some(drop_call) => check::controls(&calls, &nodes, &edges, drop_call),
        None => (
            vec!["controls REFUSED: no kernel call with a call before and after it".to_string()],
            false,
        ),
    };
    let mut text = String::new();
    for (j, n) in nodes.iter().enumerate() {
        text.push_str(&format!("node {j} {n:?}\n"));
    }
    for (a, b) in &edges {
        text.push_str(&format!("edge {a} -> {b}\n"));
    }
    for d in &diffs {
        text.push_str(&format!("DIFF {d}\n"));
    }
    let file = o
        .out
        .join(format!("readback-rows{}-rank{}.txt", r.prog.rows, r.k));
    std::fs::write(&file, text).map_err(|x| format!("{}: {x}", file.display()))?;
    for d in diffs.iter().take(50) {
        println!("DIFF {tag} {d}");
    }
    for c in &ctl {
        println!("CONTROL {tag} {c}");
    }
    println!(
        "READBACK {tag} calls={} nodes={} edges={} implied_extra_edges={} differences={} controls={} record_ms={:.1} instantiate_ms={:.1} readback_ms={rb_ms:.1}",
        calls.len(),
        nodes.len(),
        edges.len(),
        check::redundant(&exp, &edges),
        diffs.len(),
        if ctl_ok { "CAUGHT" } else { "MISSED" },
        times.0,
        times.1
    );
    Ok((diffs.is_empty() && ctl_ok, rb_ms))
}

/// One write of the step: the bytes a call writes, their element type, and the call (index, entry,
/// word).
struct Write {
    region: u32,
    off: u64,
    end: u64,
    ty: String,
    call: usize,
    word: usize,
}

/// Every write of the step in call order: kernel buffer parameters the family marks write or
/// readwrite, each product's D (bf16), each all-reduce's buffer (bf16, in place), each all-gather's
/// receive buffer (bf16).
fn writes(p: &Program, fams: &BTreeMap<String, Vec<family::Param>>) -> Vec<Write> {
    let mut v = Vec::new();
    for (c, call) in p.calls.iter().enumerate() {
        let marked: Vec<(usize, String)> = match call.kind {
            CallKind::Kernel => fams
                .get(&call.entry)
                .map(|ps| {
                    ps.iter()
                        .enumerate()
                        .filter_map(|(j, q)| match q {
                            family::Param::Buf { write: true, ty } => Some((j, ty.clone())),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default(),
            CallKind::HipBlasLt => vec![(2, "bf16".into())],
            CallKind::AllReduce => vec![(0, "bf16".into())],
            CallKind::AllGather => vec![(1, "bf16".into())],
        };
        for (j, ty) in marked {
            if let Some(Word::B { region, off, bytes }) = call.words.get(j).copied() {
                v.push(Write {
                    region,
                    off,
                    end: off + bytes,
                    ty,
                    call: c,
                    word: j,
                });
            }
        }
    }
    v
}

/// **The typed non-finite diagnostic** over the eager reference's activation bytes: each byte typed
/// by the launch that last wrote it (`writes`, painted in call order), non-finite values counted
/// per writing buffer in that type, bytes no launch writes reported apart, and the whole-region
/// bf16 count broken down by the type its bytes really have. Returns the typed count.
fn typed_report(r: &Rank, cat: &Catalog, tag: &str) -> usize {
    let ws = writes(&r.prog, &cat.families);
    let mut base = 0u64;
    let mut typed = 0usize;
    let mut per: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    let mut old_by: BTreeMap<String, usize> = BTreeMap::new();
    let (mut unwritten, mut unwritten_nonzero) = (0u64, 0u64);
    let mut cells = Vec::new();
    for &(reg, off0, n) in &r.outs {
        if r.prog.regions.get(&reg).map(|x| x.0.as_str()) != Some("Activation") {
            continue;
        }
        // Paint: the last write covering each byte. Segments are (start, end, write index), sorted,
        // disjoint.
        let mut segs: Vec<(u64, u64, usize)> = Vec::new();
        for (wi, w) in ws.iter().enumerate().filter(|(_, w)| w.region == reg) {
            let mut next = Vec::new();
            for &(a, b, x) in &segs {
                if b <= w.off || a >= w.end {
                    next.push((a, b, x));
                    continue;
                }
                if a < w.off {
                    next.push((a, w.off, x));
                }
                if b > w.end {
                    next.push((w.end, b, x));
                }
            }
            next.push((w.off, w.end, wi));
            next.sort_unstable();
            segs = next;
        }
        let byte = |o: u64| -> Option<&[u8]> {
            let i = usize::try_from(base + o - off0).ok()?;
            r.reference.get(i..i + 1)
        };
        // Bytes no write covers.
        let mut at = off0;
        for &(a, b, _) in segs
            .iter()
            .chain(std::iter::once(&(off0 + n, off0 + n, usize::MAX)))
        {
            if a > at {
                unwritten += a - at;
                unwritten_nonzero += (at..a)
                    .filter(|&o| byte(o).is_some_and(|x| x[0] != 0))
                    .count() as u64;
            }
            at = at.max(b);
        }
        for &(a, b, wi) in &segs {
            let w = &ws[wi];
            let key = format!(
                "call {} {} word {} ({})",
                w.call, r.prog.calls[w.call].entry, w.word, w.ty
            );
            let sz = family::size(&w.ty).unwrap_or(2);
            let mut o = a;
            while o + sz <= b {
                let i = usize::try_from(base + o - off0).unwrap_or(usize::MAX);
                let Some(v) = r.reference.get(i..i + sz as usize) else {
                    break;
                };
                if family::nonfinite(&w.ty, v) == Some(true) {
                    typed += 1;
                    let e = per.entry(key.clone()).or_default();
                    e.0 += 1;
                    if e.1.len() < 3 {
                        e.1.push(format!("{o}:{}", manifest::hex(v)));
                    }
                    if cells.len() < 10 {
                        let first = ws
                            .iter()
                            .find(|x| x.region == reg && x.off <= o && o < x.end)
                            .map_or_else(
                                || "none".to_string(),
                                |x| {
                                    format!(
                                        "call {} {} word {}",
                                        x.call, r.prog.calls[x.call].entry, x.word
                                    )
                                },
                            );
                        cells.push(format!(
                            "offset {o} bytes {} buffer [{a}, {b}) type {} last-writer call {} {} word {} first-writer {first} written=yes",
                            manifest::hex(v),
                            w.ty,
                            w.call,
                            r.prog.calls[w.call].entry,
                            w.word
                        ));
                    }
                }
                o += sz;
            }
            // The whole-region count's pairs in this segment, by the segment's real type.
            let mut q = a & !1;
            while q + 2 <= b {
                let i = usize::try_from(base + q - off0).unwrap_or(usize::MAX);
                if let Some(v) = r.reference.get(i..i + 2) {
                    if u16::from_le_bytes([v[0], v[1]]) & 0x7f80 == 0x7f80 {
                        *old_by.entry(w.ty.clone()).or_default() += 1;
                    }
                }
                q += 2;
            }
        }
        base += n;
    }
    println!(
        "NONFINITE_TYPED {tag} typed_nonfinite={typed} unwritten_bytes={unwritten} unwritten_nonzero_bytes={unwritten_nonzero} old_bf16_count_by_real_type={old_by:?}"
    );
    for (k, (c, ex)) in &per {
        println!("NONFINITE_BUF {tag} {k}: {c} non-finite; first offset:bytes {ex:?}");
    }
    for c in &cells {
        println!("NONFINITE_CELL {tag} {c}");
    }
    typed
}

fn run_rank(r: &mut Rank, cat: &Catalog, o: &Opts, bar: &Barrier) -> Result<Measured, String> {
    let tag = format!("rows={} rank={}", r.prog.rows, r.k);
    let mut m = Measured::default();
    // The eager reference; its error word must stay 0.
    r.clear()?;
    bar.wait();
    r.issue()?;
    r.hip.stream_sync().map_err(err("sync"))?;
    tick();
    r.reference = r.read_outputs()?;
    // Every compared activation value must be finite, since two equal NaNs show nothing. This first
    // count reads every byte as bf16 (exponent all ones); the verdict takes the typed count below.
    let act: u64 = r
        .outs
        .iter()
        .filter(|(i, _, _)| r.prog.regions.get(i).map(|x| x.0.as_str()) == Some("Activation"))
        .map(|x| x.2)
        .sum();
    let act = usize::try_from(act)
        .map_err(|_| "size")?
        .min(r.reference.len());
    m.nonfinite = count_nonfinite(&r.reference[..act]);
    println!(
        "NONFINITE {tag} eager reference, every activation byte read as bf16 (not the verdict): activation_values={} nonfinite={}",
        act / 2,
        m.nonfinite
    );
    if m.nonfinite > 0 {
        // Where they are: each non-finite pair's (region, offset), and the calls whose buffer words
        // cover it, grouped by the first call that writes there (its entry and word index), with
        // the first few offsets.
        let mut at = 0u64;
        let mut groups: BTreeMap<String, (usize, Vec<u64>)> = BTreeMap::new();
        for &(reg, off, n) in &r.outs {
            if r.prog.regions.get(&reg).map(|x| x.0.as_str()) != Some("Activation") {
                continue;
            }
            for j in (0..n).step_by(2) {
                let i = usize::try_from(at + j).unwrap_or(usize::MAX);
                let Some(p) = r.reference.get(i..i + 2) else {
                    break;
                };
                if u16::from_le_bytes([p[0], p[1]]) & 0x7f80 != 0x7f80 {
                    continue;
                }
                let cell = off + j;
                let owner = r
                    .prog
                    .calls
                    .iter()
                    .enumerate()
                    .find_map(|(c, call)| {
                        call.words.iter().position(|w| {
                            matches!(*w, Word::B { region, off: o, bytes } if region == reg && o <= cell && cell < o + bytes)
                        })
                        .map(|wi| format!("call {c} {} word {wi}", call.entry))
                    })
                    .unwrap_or_else(|| "no call word covers it".to_string());
                let g = groups.entry(owner).or_default();
                g.0 += 1;
                if g.1.len() < 4 {
                    g.1.push(cell);
                }
            }
            at += n;
        }
        for (owner, (count, cells)) in &groups {
            println!("NONFINITE_AT {tag} {count} pair(s) first covered by {owner}; region offsets {cells:?}");
        }
    }
    let meta_r = program::meta_region(&r.prog).ok_or("meta")?;
    let mut pass = true;
    if let Some(off) = r
        .prog
        .meta
        .values()
        .find(|f| f.kind == "ErrorWord")
        .map(|f| f.offset)
    {
        let mut w = Vec::new();
        r.download_with(meta_r, off, 4, &mut |c| w.extend_from_slice(c))?;
        if w.iter().any(|&b| b != 0) {
            println!(
                "ERRWORD {tag} the eager run set the error word: {}",
                manifest::hex(&w)
            );
            pass = false;
        }
    }
    // Capture, and the read-back before the first launch.
    bar.wait();
    let typed = typed_report(r, cat, &tag);
    // The verdict counts each byte in the type of its last writer: the whole-region bf16 count
    // above reads f32 partials as bf16. Every compared run equals the reference byte for byte, so
    // it has the same count.
    m.nonfinite = typed;
    pass &= typed == 0;
    let (exec, rec_ms, inst_ms) = r.capture()?;
    let (ok, rb_ms) = check_graph(r, cat, o, exec, (rec_ms, inst_ms))?;
    pass &= ok;
    if o.diag {
        return diag::run(r, cat, &tag, typed, ok, m);
    }
    if o.slots {
        // The two-slot run alone: no timed blocks, depth 2 of one slot or re-captures.
        m.pass = pass && slots::run(r, cat, o, bar, &tag)?;
        return Ok(m);
    }
    println!(
        "CAPTURE {tag} total_ms={:.1} record_ms={rec_ms:.1} instantiate_ms={inst_ms:.1} readback_ms={rb_ms:.1}",
        rec_ms + inst_ms + rb_ms
    );
    // Alternating blocks E C E C ..., B steps each; outputs cleared before each block's last step,
    // compared after it.
    let blocks = 10usize;
    let b = (o.steps / blocks).max(1);
    let mut blocks_equal = 0;
    for blk in 0..2 * blocks {
        let captured = blk % 2 == 1;
        for s in 0..b {
            if s == b - 1 {
                r.hip.stream_sync().map_err(err("sync"))?;
                r.clear()?;
            }
            bar.wait();
            let t0 = Instant::now();
            if captured {
                r.hip.graph_launch(exec).map_err(err("graph_launch"))?;
            } else {
                r.issue()?;
            }
            let t1 = Instant::now();
            r.hip.stream_sync().map_err(err("sync"))?;
            let t2 = Instant::now();
            tick();
            if captured {
                m.captured.push(elapsed_ms(t0, t2));
                m.submit[1].push(elapsed_ms(t0, t1));
                m.captured_starts.push(t0);
            } else {
                m.eager[(blk / 2) % 2].push(elapsed_ms(t0, t2));
                m.submit[0].push(elapsed_ms(t0, t1));
                m.eager_starts.push(t0);
            }
        }
        let (same, _) = r.equal()?;
        blocks_equal += usize::from(same);
    }
    println!(
        "BLOCKS {tag} steps={} blocks_bit_equal={blocks_equal}/{}",
        2 * blocks * b,
        2 * blocks
    );
    pass &= blocks_equal == 2 * blocks;
    // Depth 2: step k + 1 launched before step k is synchronized; the last two run on cleared
    // outputs.
    let ev = [
        r.hip.event_create(0).map_err(err("event"))?,
        r.hip.event_create(0).map_err(err("event"))?,
    ];
    let n2 = o.depth2.max(2);
    let t0 = Instant::now();
    for s in 0..n2 {
        if s == n2 - 2 {
            r.hip.stream_sync().map_err(err("sync"))?;
            r.clear()?;
        }
        if s != n2 - 1 {
            bar.wait();
        }
        r.hip.graph_launch(exec).map_err(err("graph_launch"))?;
        r.hip.event_record(ev[s % 2]).map_err(err("event_record"))?;
        if s >= 1 {
            r.hip
                .event_sync(ev[(s + 1) % 2])
                .map_err(err("event_sync"))?;
        }
        tick();
    }
    r.hip.stream_sync().map_err(err("sync"))?;
    let d2_ms = elapsed_ms(t0, Instant::now()) / n2 as f64;
    let (d2_ok, _) = r.equal()?;
    println!("DEPTH2 {tag} steps={n2} ms_per_step={d2_ms:.3} bit_equal={d2_ok}");
    pass &= d2_ok;
    // Re-captures, each kept live, read back, replayed once on cleared outputs.
    let before = r.hip.mem_info().map_err(err("mem_info"))?.free;
    let (mut recs, mut insts, mut rbs) = (Vec::new(), Vec::new(), Vec::new());
    let (mut rec_equal, mut made, mut rec_graph_diff) = (0, 0, 0);
    for _ in 0..o.recaptures {
        let free = r.hip.mem_info().map_err(err("mem_info"))?.free;
        if free < (6u64 << 30) {
            LOW_MEMORY.store(true, Ordering::Relaxed);
        }
        bar.wait();
        if LOW_MEMORY.load(Ordering::Relaxed) {
            println!(
                "RECAPTURE {tag} stopped at {made}: a rank's free memory fell under 6 GiB (this rank {free} bytes)"
            );
            break;
        }
        let (x, rec, inst) = r.capture()?;
        let t = Instant::now();
        let (rn, re) = read_back(r, x)?;
        rbs.push(elapsed_ms(t, Instant::now()));
        // Each re-capture's nodes and edges against the launch list too (parameter bytes are
        // checked on the first).
        let calls = expected_calls(r, cat)?;
        let d = check::diff(&check::expected(&calls, &rn, &re), &rn, &re);
        if let Some(first) = d.first() {
            println!(
                "DIFF {tag} re-capture {made}: {} differences, first: {first}",
                d.len()
            );
            rec_graph_diff += 1;
        }
        recs.push(rec);
        insts.push(inst);
        r.clear()?;
        bar.wait();
        r.hip.graph_launch(x).map_err(err("graph_launch"))?;
        r.hip.stream_sync().map_err(err("sync"))?;
        tick();
        let (same, _) = r.equal()?;
        rec_equal += usize::from(same);
        made += 1;
    }
    let after = r.hip.mem_info().map_err(err("mem_info"))?.free;
    println!(
        "RECAPTURE {tag} recaptures={made} bit_equal={rec_equal}/{made} graph_differs={rec_graph_diff} record_ms median={:.1} p99={:.1} instantiate_ms median={:.1} p99={:.1} readback_ms median={:.1} free_bytes before={before} after={after} per_graph={}",
        pct(&recs, 0.5),
        pct(&recs, 0.99),
        pct(&insts, 0.5),
        pct(&insts, 0.99),
        pct(&rbs, 0.5),
        before.saturating_sub(after) / (made.max(1) as u64)
    );
    pass &= made == o.recaptures && rec_equal == made && rec_graph_diff == 0 && m.nonfinite == 0;
    m.pass = pass;
    Ok(m)
}

/// The process's pinned ROCm closure (the HIP runtime and its libraries, `rocm/closure-files` under
/// `--rocm-root`), opened before the runtime, so the runtime, hipBLASLt and RCCL all bind its one
/// `libamdhip64`, as the served engine.
fn open_closure(o: &Opts) -> Result<Arc<RocmClosure>, String> {
    let list = std::fs::read_to_string(o.kernels.join("rocm/closure-files"))
        .map_err(|x| format!("closure-files: {x}"))?;
    let mut files: Vec<(String, Vec<u8>, [u8; 32])> = Vec::new();
    for line in list.lines() {
        if let [rel, sha] = line.split_whitespace().collect::<Vec<_>>().as_slice() {
            let bytes = std::fs::read(o.rocm_root.join(rel)).map_err(|x| format!("{rel}: {x}"))?;
            files.push(((*rel).to_string(), bytes, manifest::hex32(sha)?));
        }
    }
    let refs: Vec<(&str, &[u8], [u8; 32])> = files
        .iter()
        .map(|(r, b, s)| (r.as_str(), b.as_slice(), *s))
        .collect();
    RocmClosure::require_pinned(&refs).map_err(err("ROCm closure"))
}

/// The dry run's library check, with no load and no device: every ROCm closure file and hipBLASLt
/// tree file against its pin, for two GPUs the RCCL library and tuner too, and no environment
/// variable that a pinned open refuses. One line per problem.
fn lib_pins(o: &Opts) -> Vec<String> {
    let mut out = Vec::new();
    // The environment every pinned open refuses: a loader variable set non-empty, a library
    // override, a variable the hipBLASLt tree or the closure's libraries read. The job's own
    // environment (Slurm copies the login shell's) is what counts, so the job runs this dry check
    // first.
    for (k, v) in std::env::vars_os() {
        let k = k.to_string_lossy().into_owned();
        let loader =
            ["LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"].contains(&k.as_str()) && !v.is_empty();
        let lib =
            ["CORAL_HIP_LIB", "CORAL_HIPBLASLT_LIB"].contains(&k.as_str()) || name_refused(&k);
        if loader || lib {
            out.push(format!(
                "environment: {k} is set; every pinned open refuses it"
            ));
        }
    }
    let mut each =
        |list: &str, root: &std::path::Path| match std::fs::read_to_string(o.kernels.join(list)) {
            Err(x) => out.push(format!("{list}: {x}")),
            Ok(t) => {
                for line in t.lines() {
                    if let [rel, sha] = line.split_whitespace().collect::<Vec<_>>().as_slice() {
                        match std::fs::read(root.join(rel)) {
                            Err(x) => out.push(format!("{list}: {rel}: {x}")),
                            Ok(b) if manifest::hex(&manifest::sha256(&b)) != *sha => {
                                out.push(format!("{list}: {rel}: digest differs from its pin"))
                            }
                            Ok(_) => {}
                        }
                    }
                }
            }
        };
    each("rocm/closure-files", &o.rocm_root);
    match &o.lt_tree {
        Some(t) => each("hipblaslt/library-files", t),
        None => out.push("--lt-tree DIR is required".into()),
    }
    if o.programs.len() > 1 {
        match o.tuner.as_ref().map(std::fs::read) {
            Some(Ok(b)) if manifest::sha256(&b) == coral_backend_hip::rccl::TUNER_SHA256 => {}
            Some(Ok(_)) => out.push("--tuner: digest differs from the reviewed pin".into()),
            Some(Err(x)) => out.push(format!("--tuner: {x}")),
            None => out.push("--tuner FILE is required for two GPUs".into()),
        }
        if std::env::var_os("NCCL_TUNER_PLUGIN").is_some() {
            out.push(
                "environment: NCCL_TUNER_PLUGIN is set; only the sealed tuner may be named".into(),
            );
        }
        match (&o.rccl, &o.rccl_sha) {
            (Some(f), Some(sha)) => match std::fs::read(f) {
                Ok(b) if manifest::hex(&manifest::sha256(&b)) == *sha => {}
                Ok(_) => out.push(format!("{}: digest differs from --rccl-sha", f.display())),
                Err(x) => out.push(format!("{}: {x}", f.display())),
            },
            _ => out.push("--rccl FILE and --rccl-sha HEX are required".into()),
        }
    }
    out
}

/// **The reviewed RCCL tuner plugin and RCCL's environment, as the served start-up sets them**
/// (`coral_backend_hip::rccl::PreparedGroup::for_world`): `PinnedTuner::open` checks the bytes
/// against its compiled pin and seals them in a memory file, `NCCL_TUNER_PLUGIN` names that file
/// (`/proc/self/fd/N`), so RCCL loads exactly the checked plugin, and every other variable of the
/// backend's list is set. Called on the main thread before any rank thread starts; the returned
/// tuner stays open for the process.
fn open_tuner(
    o: &Opts,
) -> Result<coral_driver_ffi::PinnedTuner<coral_driver_hip::RcclTuner>, String> {
    let path = o
        .tuner
        .as_ref()
        .ok_or("--tuner FILE (the reviewed coral_tuner.so) is required for two GPUs")?;
    let code = std::fs::read(path).map_err(|x| format!("{}: {x}", path.display()))?;
    let t = coral_driver_ffi::PinnedTuner::open(&code).map_err(|x| format!("tuner: {x:?}"))?;
    if std::env::var_os("NCCL_TUNER_PLUGIN").is_some() {
        return Err("NCCL_TUNER_PLUGIN is already set: only the sealed tuner may be named".into());
    }
    let list = coll_list(o.programs.len(), t.path())?;
    let list: Vec<(&str, &str)> = list.iter().map(|(n, v)| (*n, v.as_str())).collect();
    coral_driver_hip::rccl::rccl_environment(&list)
        .and_then(|env| env.check_before_set())
        .map_err(err("RCCL's environment"))?;
    for (name, value) in list {
        std::env::set_var(name, value);
    }
    println!(
        "graph-readback: tuner sealed, NCCL_TUNER_PLUGIN={}",
        t.path()
    );
    Ok(t)
}

/// The backend's list of variables for `world` ranks, with the plugin at `tuner_path`.
fn coll_list(world: usize, tuner_path: &str) -> Result<[(&'static str, String); 9], String> {
    let world = u32::try_from(world).map_err(|_| "too many ranks".to_string())?;
    let [ring, _] = coral_device_mi210::pins::TABLES;
    coral_backend_hip::rccl::rccl_env(world, &ring, tuner_path)
        .ok_or_else(|| format!("no collective tuning is measured for {world} ranks"))
}

fn open_lt(o: &Opts) -> Result<Arc<HipblasLt>, String> {
    let tree = o.lt_tree.as_ref().ok_or("--lt-tree DIR is required")?;
    let list = std::fs::read_to_string(o.kernels.join("hipblaslt/library-files"))
        .map_err(|x| format!("library-files: {x}"))?;
    let mut files: Vec<(String, Vec<u8>, [u8; 32])> = Vec::new();
    for line in list.lines() {
        if let [rel, sha] = line.split_whitespace().collect::<Vec<_>>().as_slice() {
            let bytes = std::fs::read(tree.join(rel)).map_err(|x| format!("{rel}: {x}"))?;
            files.push(((*rel).to_string(), bytes, manifest::hex32(sha)?));
        }
    }
    let refs: Vec<(&str, &[u8], [u8; 32])> = files
        .iter()
        .map(|(r, b, s)| (r.as_str(), b.as_slice(), *s))
        .collect();
    HipblasLt::require_pinned(&refs, "libhipblaslt.so.1")
        .map(Arc::new)
        .map_err(err("hipBLASLt pinned tree"))
}

/// Start-up gets 120 s in total; after it, 10 s without progress ends the process (exit 3).
fn watchdog() {
    let t0 = Instant::now();
    std::thread::spawn(move || {
        let (mut last, mut t) = (PROGRESS.load(Ordering::Relaxed), Instant::now());
        loop {
            std::thread::sleep(Duration::from_millis(200));
            if STARTING.load(Ordering::Relaxed) {
                if t0.elapsed() > Duration::from_secs(120) {
                    println!(
                        "graph-readback: HANG: start-up over 120 s; stages: {}",
                        stages()
                    );
                    std::process::exit(3);
                }
                (last, t) = (PROGRESS.load(Ordering::Relaxed), Instant::now());
                continue;
            }
            let p = PROGRESS.load(Ordering::Relaxed);
            if p != last {
                (last, t) = (p, Instant::now());
            } else if t.elapsed() > Duration::from_secs(10) {
                println!(
                    "graph-readback: HANG: no progress for 10 s (progress {p}); stages: {}",
                    stages()
                );
                std::process::exit(3);
            }
        }
    });
}

/// Per step, the slowest rank's value.
fn slowest(ms_all: &[Measured], f: &dyn Fn(&Measured) -> &Vec<f64>) -> Vec<f64> {
    let n = ms_all.iter().map(|m| f(m).len()).min().unwrap_or(0);
    (0..n)
        .map(|i| ms_all.iter().map(|m| f(m)[i]).fold(0.0, f64::max))
        .collect()
}

/// Per step, the spread of the ranks' start times, in microseconds.
fn skew(ms_all: &[Measured], f: &dyn Fn(&Measured) -> &Vec<Instant>) -> Vec<f64> {
    let n = ms_all.iter().map(|m| f(m).len()).min().unwrap_or(0);
    (0..n)
        .map(|i| {
            let ts: Vec<Instant> = ms_all.iter().map(|m| f(m)[i]).collect();
            match (ts.iter().min(), ts.iter().max()) {
                (Some(a), Some(b)) => (*b - *a).as_secs_f64() * 1e6,
                _ => 0.0,
            }
        })
        .collect()
}

/// The RESULT line over every rank's measurement (the slowest rank per step, the ranks' start
/// skew); its verdict.
fn report(all: &[Measured], rows: usize, world: usize) -> bool {
    let (e0, e1, c) = (
        slowest(all, &|m| &m.eager[0]),
        slowest(all, &|m| &m.eager[1]),
        slowest(all, &|m| &m.captured),
    );
    let (se, sc) = (
        slowest(all, &|m| &m.submit[0]),
        slowest(all, &|m| &m.submit[1]),
    );
    let (ske, skc) = (
        skew(all, &|m| &m.eager_starts),
        skew(all, &|m| &m.captured_starts),
    );
    let eager: Vec<f64> = e0.iter().chain(&e1).copied().collect();
    let (me, pe, mc, pc) = (
        pct(&eager, 0.5),
        pct(&eager, 0.99),
        pct(&c, 0.5),
        pct(&c, 0.99),
    );
    let (nm, np) = (
        pct(&e1, 0.5) / pct(&e0, 0.5),
        pct(&e1, 0.99) / pct(&e0, 0.99),
    );
    let lat = mc <= me * 1.01 && pc <= pe * 1.01;
    let values = all.iter().all(|m| m.pass);
    let nonfinite = all.iter().map(|m| m.nonfinite).max().unwrap_or(0);
    let finite = if nonfinite == 0 {
        "yes".to_string()
    } else {
        format!("NO({nonfinite} non-finite activation values)")
    };
    let pass = values && lat;
    println!(
        "RESULT finite={finite} rows={rows} world={world} checks={} step_ms eager median={me:.3} p99={pe:.3} captured median={mc:.3} p99={pc:.3} ratio median={:.4} p99={:.4} noise(E/E) median={nm:.4} p99={np:.4} submit_us median eager={:.1} captured={:.1} p99 eager={:.1} captured={:.1} skew_us median/p99 eager={:.1}/{:.1} captured={:.1}/{:.1} verdict={} (teardown follows, its own TEARDOWN line)",
        if values { "pass" } else { "FAIL" },
        mc / me,
        pc / pe,
        pct(&se, 0.5) * 1e3,
        pct(&sc, 0.5) * 1e3,
        pct(&se, 0.99) * 1e3,
        pct(&sc, 0.99) * 1e3,
        pct(&ske, 0.5),
        pct(&ske, 0.99),
        pct(&skc, 0.5),
        pct(&skc, 0.99),
        if pass { "PASS" } else { "FAIL" }
    );
    if std::io::Write::flush(&mut std::io::stdout()).is_err() {
        eprintln!("graph-readback: stdout flush failed");
    }
    pass
}

fn run(o: &Opts) -> Result<bool, String> {
    let mut progs = Vec::new();
    let collective = |entry: &str| {
        manifest::read(
            &o.kernels
                .join("rccl/manifests")
                .join(format!("{entry}.manifest")),
        )
    };
    for p in &o.programs {
        let text = std::fs::read_to_string(p).map_err(|x| format!("{}: {x}", p.display()))?;
        progs.push(program::parse(&text, &collective)?);
    }
    let world = progs.len();
    if world == 0
        || progs
            .iter()
            .enumerate()
            .any(|(i, p)| p.rank != i || p.world != world)
    {
        return Err("give one --program per rank, in rank order, each of this world".into());
    }
    let rows = progs[0].rows;
    let (cat, mut problems) = load_catalog(o, &progs)?;
    if o.mode == "dry" {
        problems.extend(lib_pins(o));
    }
    for x in &problems {
        println!("PLAN {x}");
    }
    let calls: usize = progs.iter().map(|p| p.calls.len()).sum();
    println!(
        "PLAN world={world} rows={rows} calls={calls} objects={} problems={}",
        cat.objects.len(),
        problems.len()
    );
    if !problems.is_empty() {
        return Ok(false);
    }
    if o.mode == "dry" {
        return Ok(true);
    }
    if o.mode == "refusals" {
        return refusals::run(o, &progs, &cat);
    }
    let tuner = if world > 1 {
        Some(open_tuner(o)?)
    } else {
        None
    };
    println!("graph-readback: start ROCm closure");
    // Before the watchdog's thread: this start of the closure demands a process with one thread. It
    // touches no GPU.
    let _closure = open_closure(o)?;
    println!("graph-readback: start ROCm closure done");
    watchdog();
    println!("graph-readback: start hipBLASLt");
    let first = LiveHipFfi::open_on_device(0).map_err(err("open runtime"))?;
    first.bind_device().map_err(err("bind"))?;
    let library = open_lt(o)?;
    // Rank 0 opens GPU 0 next, and one GPU has one runtime at a time. The library handle needs no
    // runtime of ours.
    drop(first);
    println!("graph-readback: start hipBLASLt done");
    let rccl = if let Some(tuner) = &tuner {
        let lib = std::fs::read(o.rccl.as_ref().ok_or("--rccl FILE is required")?)
            .map_err(|x| format!("rccl: {x}"))?;
        let sha = manifest::hex32(o.rccl_sha.as_deref().ok_or("--rccl-sha HEX is required")?)?;
        let list = coll_list(world, tuner.path())?;
        let list: Vec<(&str, &str)> = list.iter().map(|(n, v)| (*n, v.as_str())).collect();
        Some(Arc::new(
            coral_driver_hip::rccl::require_pinned(&lib, &sha, &list)
                .map_err(err("RCCL pinned"))?,
        ))
    } else {
        None
    };
    let id = match &rccl {
        Some(l) => Some(l.unique_id().map_err(err("unique_id"))?),
        None => None,
    };
    let bar = Barrier::new(world);
    // Every rank's measurement, reported by rank 0 after all have finished and before any teardown
    // starts.
    let slots: std::sync::Mutex<Vec<Option<Result<Measured, String>>>> =
        std::sync::Mutex::new((0..world).map(|_| None).collect());
    let verdict = std::sync::Mutex::new(None::<Result<bool, String>>);
    std::thread::scope(|s| {
        for p in progs {
            let (bar, cat, library, rccl, slots, verdict) =
                (&bar, &cat, &library, &rccl, &slots, &verdict);
            s.spawn(move || {
                let (k, w) = (p.rank, p.world);
                let opened = (|| -> Result<Rank, String> {
                    println!("graph-readback: rank {k} start regions, kernels, picks");
                    let mut r = open_rank(cat, library, p)?;
                    if let (Some(lib), Some(id)) = (rccl, id) {
                        println!("graph-readback: rank {k} start ncclCommInitRank");
                        let comm = lib
                            .join(
                                r.hip.device_bind(),
                                &id,
                                RankOf {
                                    rank: u32::try_from(k).unwrap_or(0),
                                    nranks: u32::try_from(w).unwrap_or(0),
                                },
                            )
                            .and_then(|c| c.checked(lib))
                            .map_err(err("comm_init_rank"))?;
                        r.comm = Some(comm);
                        r.rccl = Some(Arc::clone(lib));
                        println!("graph-readback: rank {k} start ncclCommInitRank done");
                    }
                    Ok(r)
                })();
                let mut r = match opened {
                    Ok(r) => r,
                    Err(x) => {
                        // Start-up failed on this rank: the others wait at the barrier; the
                        // watchdog ends the run.
                        println!("graph-readback: ERROR rank {k}: {x}");
                        if let Ok(mut v) = verdict.lock() {
                            *v = Some(Err(x));
                        }
                        return;
                    }
                };
                bar.wait();
                STARTING.store(false, Ordering::Relaxed);
                stage(k, 1);
                let res = run_rank(&mut r, cat, o, bar);
                if let Err(x) = &res {
                    println!("graph-readback: ERROR rank {k}: {x}");
                }
                if let Ok(mut v) = slots.lock() {
                    v[k] = Some(res);
                }
                stage(k, 2);
                bar.wait();
                if k == 0 {
                    stage(k, 3);
                    let out = slots
                        .lock()
                        .map_err(|_| "slots poisoned".to_string())
                        .and_then(|mut v| {
                            let all: Result<Vec<Measured>, String> = v
                                .iter_mut()
                                .map(|x| x.take().unwrap_or_else(|| Err("no result".into())))
                                .collect();
                            all.map(|a| {
                                if o.diag || o.slots {
                                    a.iter().all(|m| m.pass)
                                } else {
                                    report(&a, rows, world)
                                }
                            })
                        });
                    if let Ok(mut v) = verdict.lock() {
                        *v = Some(out);
                    }
                }
                // Teardown in the served order, every rank
                // together, under the watchdog: barrier; stream sync; drop the runtime, which
                // destroys every graph (the probe destroys none itself) with its buffers and
                // hipBLASLt handle; barrier; then the communicator, which the HIP FFI aborts
                // (ncclCommAbort; it never calls ncclCommDestroy).
                stage(k, 4);
                bar.wait();
                stage(k, 5);
                let comm = r.comm.take();
                if let Err(x) = r.hip.stream_sync() {
                    println!("graph-readback: rank {k} stream sync before teardown: {x:?}");
                }
                println!("graph-readback: rank {k} teardown: drop the runtime and its graphs");
                drop(r);
                println!("graph-readback: rank {k} teardown: runtime dropped");
                stage(k, 6);
                bar.wait();
                stage(k, 7);
                println!("graph-readback: rank {k} teardown: communicator abort");
                drop(comm);
                println!("graph-readback: rank {k} teardown: communicator abort done");
                stage(k, 8);
            });
        }
    });
    println!("TEARDOWN world={world} order=barrier,sync,drop-runtime-and-graphs,barrier,abort-on-each-rank-thread returned=yes");
    let pass = verdict
        .lock()
        .map_err(|_| "verdict poisoned".to_string())?
        .take()
        .ok_or("no verdict")??;
    Ok(pass)
}

fn main() {
    let o = match parse_opts() {
        Ok(o) => o,
        Err(x) => {
            eprintln!("{x}");
            std::process::exit(2);
        }
    };
    match o.mode.as_str() {
        "dry" | "refusals" => {}
        "run" | "lt-query" | "lt-time" => {
            let g = lease_guard();
            if g != 0 {
                std::process::exit(g);
            }
        }
        m => {
            eprintln!("unknown mode {m}");
            std::process::exit(2);
        }
    }
    if let Err(x) = std::fs::create_dir_all(&o.out) {
        eprintln!("{}: {x}", o.out.display());
        std::process::exit(2);
    }
    let res = match o.mode.as_str() {
        "lt-query" => hipblaslt::lt_query(&o),
        "lt-time" => hipblaslt::lt_time(&o),
        _ => run(&o),
    };
    let code = match res {
        Ok(true) => {
            println!("graph-readback: SUMMARY PASS");
            0
        }
        Ok(false) => {
            println!("graph-readback: SUMMARY FAIL");
            1
        }
        Err(x) => {
            println!("graph-readback: ERROR {x}");
            2
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_fill_is_deterministic_and_in_range() {
        let (mut a, mut b) = (vec![0u8; 64], vec![0u8; 64]);
        bf16_fill(7, 128, &mut a);
        bf16_fill(7, 128, &mut b);
        assert_eq!(a, b);
        for p in a.chunks(2) {
            assert_eq!(u16::from_le_bytes([p[0], p[1]]) & 0xfc00, 0x3c00);
        }
    }

    #[test]
    fn pct_takes_the_nearest_rank() {
        assert_eq!(pct(&[3.0, 1.0, 2.0], 0.5), 2.0);
        assert_eq!(pct(&[], 0.5), 0.0);
    }

    #[test]
    fn the_slowest_rank_counts_per_step() {
        let a = Measured {
            captured: vec![1.0, 5.0],
            ..Measured::default()
        };
        let b = Measured {
            captured: vec![2.0, 3.0],
            ..Measured::default()
        };
        assert_eq!(slowest(&[a, b], &|m| &m.captured), vec![2.0, 5.0]);
    }
}
