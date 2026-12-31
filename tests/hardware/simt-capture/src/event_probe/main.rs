//! **Hardware probe of the vendor's events, stream waits, event queries, copies and event-slot
//! reuse on one MI210 or one H100** (a test of the vendor, not a claim), through
//! `coral-backend-gpu`'s [`Gpu`]: every vendor call is one that it makes for the served backend
//! (`launch`, `launch_op`, `copy`, `wait_device`, `query`, `wait`, `recycle`, `drain`). It
//! witnesses the statements of the record assumptions record-op, record-saw and observe-done, each
//! with a planted control that must show the failure the statement rules out.
//!
//! The work is the catalog's RMS-norm kernel `ind_86034d73` (on an H100 `ind_86034d73_sm90`; hidden
//! 4096, bf16; its object checked against the manifest's `code-sha256`, its launch digest against
//! the catalog's). The *slow writer* is a chain of `K` norm launches over a large scratch buffer
//! followed by the checked write, a 4-row norm `xs -> ys`; only that last launch writes `ys`, which
//! holds poison (bf16 NaN) before every trial, so a read that runs early sees poison. The reference
//! values come from one fully drained run.
//!
//! Statements (one result line each: statement, main's commit, job, runs, pass or fail, and the
//! control):
//! 1. A launch then its ticket's event: after the event's host wait, a read on the other stream
//!    sees the write.
//! 2. Two launches on one stream, the second reading the first's output, with no event between them
//!    (`wait_device` on the ticket's own stream enqueues nothing).
//! 3. Stream 1 waits on stream 0's event (`stream_wait_event`); a launch on stream 1 after it sees
//!    stream 0's writes.
//! 4. `event_query` answers not-ready while the work runs and done only after it: the result is
//!    read right after the first done answer (and, every other trial, after the event's host wait
//!    instead), many times.
//! 5. An async copy from pinned host memory to the device holds the source bytes once its event is
//!    done; a device to pinned host read-back holds the device bytes once its event is done.
//! 6. An event slot recorded again after its first ticket was recycled answers for the second
//!    record only: queried at once behind slow work, it is not done.
//! 8. An event slot recorded again, after its ticket's work was seen complete, while stream 1 still
//!    has a wait on the older record queued behind slow work: that wait does not wait for the newer
//!    record. Recorded again after the wait on stream 1 itself, the read after it ends (a wait for
//!    the newer record would wait for itself, and the job's time limit ends the run); recorded
//!    again after longer work on stream 0, the read ends while that work still runs. The backend's
//!    proofs rest on none of this: a wait that ended late would cost progress only.
//! 9. (`--stored-again`, alone, on either vendor: `stored_again.rs`) what the GPU stored into a
//!    host slot, its end seen, is what a later upload from that slot reads.
//! 10. (`--beside`, alone, on either vendor: `beside.rs`) copies on stream 1 beside a step on
//!     stream 0, on other memory: each side's bytes are right at its own seen end.
//! 7. (`--fault`, alone and last) a fault of an earlier launch (an out-of-range write) is returned
//!    by a later call.
//!
//! Inputs of 1 to 8: `--vendor <hip|cuda>`, `--repo`, `--objects` (the folder of `<entry>.hsaco` or
//! `<entry>.cubin`), `--root` (the vendor's runtime files); `--commit` the main commit the binary
//! was built from (printed in every result line). `--dry-run` does everything but open the device.
//!
//! Exit: 0 every statement passed, 1 a statement failed, 2 an error, 3 the `--fault` time limit, 4
//! refused (no lease).
#[path = "../common.rs"]
mod common;
#[cfg(coral_event_times)]
mod beside;
#[cfg(any(coral_event_times, test))]
mod beside_layout;
mod stored_again;

use common::*;
use coral_backend_gpu::device::RawAddr::{Device, MappedHost};
use coral_backend_hip::vendor::open_rocm_files;
use coral_backend_gpu::device::{Gpu, HostSlot, KernelHandle, Ticket, JOB_ENV, LEASE_ENV};
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::backend::VendorDriver;
use coral_backend_gpu::pack::{kernel_args, PackedArgs, Slot};
use coral_plan_ir::ids::BufferIx;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// The checked write's rows, and the scratch rows of each slow-chain launch.
const ROWS: u64 = 4;
const BIG: u64 = 16384;
/// The bytes of statement 5's copy buffer, and of each host slot.
const COPY_BYTES: u64 = 1 << 20;
/// The two streams.
const STREAM0: u32 = 0;
const STREAM1: u32 = 1;

// ---------------------------------------------------------------- the command line

/// The command line of statements 1 to 8.
#[derive(Debug, PartialEq, Eq)]
struct Opts {
    dry: bool,
    fault: bool,
    repo: PathBuf,
    objects: PathBuf,
    root: PathBuf,
    cuda: bool,
    commit: String,
    /// Runs of statements 1, 2, 3, 5, 6 and 8 (and of each control).
    trials: u32,
    /// Runs of statement 4.
    query_trials: u32,
    /// Slow-chain launches (statements 1 to 3, 5, 6 and 8) and the short chain (statement 4).
    chain: u32,
    chain_short: u32,
    /// The time limit of `--fault`, seconds.
    limit: u64,
}

/// The path flags.
const PATHS: [&str; 3] = ["--repo", "--objects", "--root"];

/// **The options of `args`** (without the program's name).
fn parse(args: impl IntoIterator<Item = String>) -> Result<Opts, String> {
    let (mut dry, mut fault, mut cuda) = (false, false, None);
    let mut commit = None;
    let (mut trials, mut query_trials, mut chain, mut chain_short, mut limit) =
        (20u32, 1000u32, 250u32, 25u32, 60u64);
    let mut paths: [Option<PathBuf>; 3] = Default::default();
    let mut args = args.into_iter();
    let num = |v: Option<String>, flag: &str| -> Result<u64, String> {
        v.and_then(|v| v.parse::<u64>().ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("{flag} takes a positive number"))
    };
    let small =
        |n: u64, flag: &str| u32::try_from(n).map_err(|_| format!("{flag}: {n} is too large"));
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dry-run" => dry = true,
            "--fault" => fault = true,
            "--vendor" => {
                cuda = Some(match args.next().as_deref() {
                    Some("hip") => false,
                    Some("cuda") => true,
                    v => return Err(format!("--vendor {v:?}: hip or cuda")),
                })
            }
            "--commit" => commit = Some(args.next().ok_or("--commit takes the main commit")?),
            "--trials" => trials = small(num(args.next(), &a)?, &a)?,
            "--query-trials" => query_trials = small(num(args.next(), &a)?, &a)?,
            "--chain" => chain = small(num(args.next(), &a)?, &a)?,
            "--chain-short" => chain_short = small(num(args.next(), &a)?, &a)?,
            "--limit" => limit = num(args.next(), &a)?,
            flag => {
                let i = PATHS
                    .iter()
                    .position(|p| *p == flag)
                    .ok_or_else(|| format!("unknown argument {flag}"))?;
                paths[i] = Some(PathBuf::from(
                    args.next().ok_or_else(|| format!("{flag} takes a path"))?,
                ));
            }
        }
    }
    let commit = match commit {
        Some(c)
            if c.len() == 40
                && c.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) =>
        {
            c
        }
        Some(c) => return Err(format!("--commit {c:?}: forty lowercase hex digits")),
        None if dry => "0".repeat(40),
        None => {
            return Err("--commit (main's commit, forty hex digits) is needed for a GPU run".into())
        }
    };
    let [repo, objects, root] = paths;
    let need = |v: Option<PathBuf>, i: usize| v.ok_or_else(|| format!("{} is needed", PATHS[i]));
    let (repo, objects, root) = (need(repo, 0)?, need(objects, 1)?, need(root, 2)?);
    let cuda = cuda.ok_or("--vendor is needed")?;
    Ok(Opts {
        dry,
        fault,
        repo,
        objects,
        root,
        cuda,
        commit,
        trials,
        query_trials,
        chain,
        chain_short,
        limit,
    })
}

// ---------------------------------------------------------------- the launches, as data

/// The probe's device buffers, by `BufferIx`: name and length.
const BUFFERS: [(&str, u64); 7] = [
    ("x", rows_bytes(BIG)),
    ("w", WIDTH * 2),
    ("scratch", rows_bytes(BIG)),
    ("xs", rows_bytes(ROWS)),
    ("ys", rows_bytes(ROWS)),
    ("zs", rows_bytes(ROWS)),
    ("copy", COPY_BYTES),
];
const X: BufferIx = BufferIx(0);
const W: BufferIx = BufferIx(1);
const SCRATCH: BufferIx = BufferIx(2);
const XS: BufferIx = BufferIx(3);
const YS: BufferIx = BufferIx(4);
const ZS: BufferIx = BufferIx(5);
const COPY: BufferIx = BufferIx(6);

/// One norm launch of the probe: its rows and where it reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NormLaunch {
    name: &'static str,
    rows: u64,
    x: BufferIx,
    y: BufferIx,
}

/// The slow chain's launch (`x -> scratch` over `BIG` rows), the checked write (`xs -> ys`), the
/// second reader (`ys -> zs`), and the fault's launch (`xs -> ys`, its output pointer moved out of
/// range before packing).
const BIG_NORM: NormLaunch = NormLaunch {
    name: "big",
    rows: BIG,
    x: X,
    y: SCRATCH,
};
const WRITE_YS: NormLaunch = NormLaunch {
    name: "ys",
    rows: ROWS,
    x: XS,
    y: YS,
};
const READ_YS: NormLaunch = NormLaunch {
    name: "zs",
    rows: ROWS,
    x: YS,
    y: ZS,
};
const FAULT: NormLaunch = NormLaunch {
    name: "fault",
    rows: ROWS,
    x: XS,
    y: YS,
};

/// The words and grid `n` hands the vendor with the buffers at `bases` (index = `BufferIx`).
fn slots_of(cuda: bool, n: &NormLaunch, bases: &[u64]) -> Result<(Vec<Slot>, [u32; 3]), String> {
    norm_words(cuda, n.rows, [n.x, W, n.y].map(|b| bases[b.0 as usize]))
        .map_err(|e| format!("{}: {e}", n.name))
}

/// Made-up addresses for [`BUFFERS`], each on the first 4 KiB boundary past the one before: what
/// the dry run packs.
fn made_up() -> Vec<u64> {
    let mut at = 1u64 << 32;
    BUFFERS
        .iter()
        .map(|&(_, len)| {
            let a = at;
            at += len.next_multiple_of(4096);
            a
        })
        .collect()
}

// ---------------------------------------------------------------- the device

/// **One GPU**, the probe's buffers allocated, the norm loaded, three host slots.
struct Probe<V: VendorDriver> {
    dev: Gpu<V>,
    cuda: bool,
    id: KernelHandle,
    bases: Vec<u64>,
    /// Upload slot, read-back slot (the size of the largest transfer, `COPY_BYTES`), and statement
    /// 5's source.
    up: HostSlot,
    down: HostSlot,
    src: HostSlot,
    big: Packed,
    write_ys: Packed,
    read_ys: Packed,
}

impl<V: VendorDriver> Probe<V> {
    /// The probe on an open device: load the kernel, allocate, pack.
    fn on(mut dev: Gpu<V>, cuda: bool, k: &KernelFile) -> Result<Self, String> {
        let id = load_norm(&mut dev, k)?;
        let mut bases = Vec::with_capacity(BUFFERS.len());
        for (name, len) in BUFFERS {
            bases.push(
                dev.alloc(len as usize)
                    .map_err(|e| vendor(&format!("alloc {name}"), e.code()))?,
            );
        }
        let slot = |dev: &mut Gpu<V>, what: &str| {
            dev.alloc_host(COPY_BYTES as usize)
                .map_err(|e| vendor(&format!("alloc_host {what}"), e.code()))
        };
        let (up, down, src) = (
            slot(&mut dev, "up")?,
            slot(&mut dev, "down")?,
            slot(&mut dev, "src")?,
        );
        let pack = |dev: &mut Gpu<V>, n: &NormLaunch, bases: &[u64]| {
            packed_norm(
                dev,
                cuda,
                id,
                n.rows,
                [n.x, W, n.y].map(|b| bases[b.0 as usize]),
            )
            .map_err(|e| format!("{}: {e}", n.name))
        };
        let big = pack(&mut dev, &BIG_NORM, &bases)?;
        let write_ys = pack(&mut dev, &WRITE_YS, &bases)?;
        let read_ys = pack(&mut dev, &READ_YS, &bases)?;
        Ok(Probe {
            dev,
            cuda,
            id,
            bases,
            up,
            down,
            src,
            big,
            write_ys,
            read_ys,
        })
    }

    fn base(&self, b: BufferIx) -> u64 {
        self.bases[b.0 as usize]
    }

    /// Host wait, then the ticket's slot back.
    fn done(&mut self, t: Ticket, what: &str) -> Result<(), String> {
        self.dev
            .wait(&t)
            .map_err(|e| vendor(&format!("wait ({what})"), e.code()))?;
        self.dev
            .recycle(t)
            .map_err(|_| format!("recycle ({what}): a ticket of another device"))
    }

    /// Everything on both streams finished.
    fn drain(&mut self) -> Result<(), String> {
        self.dev
            .drain()
            .map(|_| ())
            .map_err(|e| vendor("drain", e.code()))
    }

    /// `bytes` into buffer `b` through the upload slot on stream 0, waited.
    /// (`COPY_BYTES` at a time: the slot's size.)
    fn put(&mut self, b: BufferIx, bytes: &[u8]) -> Result<(), String> {
        for (i, chunk) in bytes.chunks(COPY_BYTES as usize).enumerate() {
            self.dev
                .write_host(&self.up, 0, chunk)
                .map_err(|e| vendor("write_host", e.code()))?;
            let dst = self.base(b) + i as u64 * COPY_BYTES;
            let t = self
                .dev
                .copy(
                    STREAM0,
                    &[(Device(dst), MappedHost(self.up.addr()), chunk.len())],
                    true,
                )
                .map_err(|f| vendor(&format!("upload {}", BUFFERS[b.0 as usize].0), f.err.code()))?
                .ok_or("a copy gave no ticket")?;
            self.done(t, "upload")?;
        }
        Ok(())
    }

    /// The seeded inputs (`x`, `w`, `xs`), drained.
    fn inputs(&mut self, rng: &mut Lcg) -> Result<(), String> {
        self.put(X, &rng.bytes((BIG * WIDTH) as usize, 1.0))?;
        self.put(W, &rng.bytes(WIDTH as usize, 1.0))?;
        self.put(XS, &rng.bytes((ROWS * WIDTH) as usize, 1.0))?;
        self.drain()
    }

    /// `len` bytes of buffer `b` read back on `stream` through the read-back slot: the copy's own
    /// event waited, no device wait before it (the read races whatever else is enqueued).
    fn get(&mut self, b: BufferIx, len: u64, stream: u32) -> Result<Vec<u8>, String> {
        let t = self
            .dev
            .copy(
                stream,
                &[(
                    MappedHost(self.down.addr()),
                    Device(self.base(b)),
                    len as usize,
                )],
                true,
            )
            .map_err(|f| {
                vendor(
                    &format!("read-back {}", BUFFERS[b.0 as usize].0),
                    f.err.code(),
                )
            })?
            .ok_or("a copy gave no ticket")?;
        self.done(t, "read-back")?;
        let mut v = vec![0u8; len as usize];
        self.dev
            .read_host(&self.down, 0, &mut v)
            .map_err(|e| vendor("read_host", e.code()))?;
        Ok(v)
    }

    /// `ys` and `zs` poisoned, everything drained.
    fn poison(&mut self) -> Result<(), String> {
        let p = vec![POISON; rows_bytes(ROWS) as usize];
        self.put(YS, &p)?;
        self.put(ZS, &p)?;
        self.drain()
    }

    /// **The slow writer on `stream`**: `k` launches over the scratch rows, then the checked write
    /// `xs -> ys`; one ticket after all of them.
    fn slow_write(&mut self, stream: u32, k: u32) -> Result<Ticket, String> {
        let mut calls: Vec<(KernelHandle, &PackedArgs, [u32; 3])> = (0..k)
            .map(|_| (self.id, &self.big.args, self.big.grid))
            .collect();
        calls.push((self.id, &self.write_ys.args, self.write_ys.grid));
        self.dev
            .launch_op(stream, &calls, true)
            .map_err(|f| {
                vendor(
                    &format!("launch_op (slow write, in flight {})", f.in_flight),
                    f.err.code(),
                )
            })?
            .ok_or("the slow write gave no ticket".to_string())
    }

    /// The second reader `ys -> zs` on `stream`.
    fn read_ys(&mut self, stream: u32) -> Result<Ticket, String> {
        self.dev
            .launch(stream, self.id, &self.read_ys.args, self.read_ys.grid)
            .map_err(|f| {
                vendor(
                    &format!("launch zs (in flight {})", f.in_flight),
                    f.err.code(),
                )
            })
    }
}

// ---------------------------------------------------------------- the statements

/// The reference outputs of one fully drained run.
struct Reference {
    ys: Vec<u8>,
    zs: Vec<u8>,
}

/// Statement 1: after the slow write's event is waited on the host, a read on stream 1 sees `ys`.
/// Control: the read without the host wait.
fn s1<V: VendorDriver>(p: &mut Probe<V>, r: &Reference, o: &Opts) -> Result<Outcome, String> {
    let mut out = Outcome::new();
    for _ in 0..o.trials {
        p.poison()?;
        let t = p.slow_write(STREAM0, o.chain)?;
        p.done(t, "slow write")?;
        out.plain(compare("ys", &p.get(YS, rows_bytes(ROWS), STREAM1)?, &r.ys));
        p.poison()?;
        let t = p.slow_write(STREAM0, o.chain)?;
        let early = p.get(YS, rows_bytes(ROWS), STREAM1)?;
        p.done(t, "slow write")?;
        out.control(early != r.ys);
    }
    Ok(out)
}

/// Statement 2: the second reader on the slow write's own stream, after `wait_device` on its ticket
/// (which enqueues nothing there), sees `ys`. Control: the second reader on stream 1 with no wait.
fn s2<V: VendorDriver>(p: &mut Probe<V>, r: &Reference, o: &Opts) -> Result<Outcome, String> {
    let mut out = Outcome::new();
    for _ in 0..o.trials {
        p.poison()?;
        let t = p.slow_write(STREAM0, o.chain)?;
        p.dev
            .wait_device(STREAM0, &t)
            .map_err(|e| vendor("wait_device (same stream)", e.code()))?;
        let t2 = p.read_ys(STREAM0)?;
        p.done(t2, "zs")?;
        p.done(t, "slow write")?;
        out.plain(compare("zs", &p.get(ZS, rows_bytes(ROWS), STREAM1)?, &r.zs));
        p.poison()?;
        let t = p.slow_write(STREAM0, o.chain)?;
        let t2 = p.read_ys(STREAM1)?;
        p.done(t2, "zs")?;
        p.done(t, "slow write")?;
        out.control(p.get(ZS, rows_bytes(ROWS), STREAM1)? != r.zs);
    }
    Ok(out)
}

/// Statement 3: stream 1 waits on the slow write's event (`stream_wait_event`), then the second
/// reader on stream 1 sees `ys`. Control: no wait.
fn s3<V: VendorDriver>(p: &mut Probe<V>, r: &Reference, o: &Opts) -> Result<Outcome, String> {
    let mut out = Outcome::new();
    for _ in 0..o.trials {
        p.poison()?;
        let t = p.slow_write(STREAM0, o.chain)?;
        p.dev
            .wait_device(STREAM1, &t)
            .map_err(|e| vendor("wait_device (stream 1)", e.code()))?;
        let t2 = p.read_ys(STREAM1)?;
        p.done(t2, "zs")?;
        p.done(t, "slow write")?;
        out.plain(compare("zs", &p.get(ZS, rows_bytes(ROWS), STREAM1)?, &r.zs));
        p.poison()?;
        let t = p.slow_write(STREAM0, o.chain)?;
        let t2 = p.read_ys(STREAM1)?;
        p.done(t2, "zs")?;
        p.done(t, "slow write")?;
        out.control(p.get(ZS, rows_bytes(ROWS), STREAM1)? != r.zs);
    }
    Ok(out)
}

/// Statement 4: the first done answer of `event_query` (even trials) or the event's host wait (odd
/// trials) comes only after the work: `ys` read at once on stream 1 is the reference. The queries
/// must answer not-ready at least once (else the check is vacuous). Control: the read with no query
/// and no wait.
fn s4<V: VendorDriver>(p: &mut Probe<V>, r: &Reference, o: &Opts) -> Result<Outcome, String> {
    let mut out = Outcome::new();
    let (mut queried, mut not_ready_first, mut not_ready_total) = (0u32, 0u32, 0u64);
    for i in 0..o.query_trials {
        p.poison()?;
        let t = p.slow_write(STREAM0, o.chain_short)?;
        if i % 2 == 0 {
            queried += 1;
            let mut first = true;
            while !p.dev.query(&t).map_err(|e| vendor("query", e.code()))? {
                not_ready_total += 1;
                not_ready_first += u32::from(first);
                first = false;
            }
        } else {
            p.dev.wait(&t).map_err(|e| vendor("wait", e.code()))?;
        }
        out.plain(
            compare(
                "ys after done",
                &p.get(YS, rows_bytes(ROWS), STREAM1)?,
                &r.ys,
            )
            .map(|f| format!("trial {i}: {f}")),
        );
        p.done(t, "slow write")?;
        if i % 50 == 0 {
            p.poison()?;
            let t = p.slow_write(STREAM0, o.chain_short)?;
            let early = p.get(YS, rows_bytes(ROWS), STREAM1)?;
            p.done(t, "slow write")?;
            out.control(early != r.ys);
        }
    }
    out.note = format!(
        "first query not ready in {not_ready_first} of {queried} queried trials ({not_ready_total} not-ready answers)"
    );
    if not_ready_first == 0 {
        out.first_failure
            .get_or_insert("no query ever answered not-ready: the check is vacuous".into());
        out.held = 0;
    }
    Ok(out)
}

/// Statement 5: an upload from pinned host memory behind the slow chain, its event done (queried),
/// holds the source bytes; a read-back to pinned host memory behind the slow chain, its event done,
/// holds the device bytes. Control: the device bytes read at once on stream 1 after the upload is
/// enqueued.
fn s5<V: VendorDriver>(p: &mut Probe<V>, o: &Opts, rng: &mut Lcg) -> Result<Outcome, String> {
    let mut out = Outcome::new();
    for _ in 0..o.trials {
        let pattern = rng.bytes(COPY_BYTES as usize / 2, 1.0);
        p.put(COPY, &vec![POISON; COPY_BYTES as usize])?;
        p.drain()?;
        p.dev
            .write_host(&p.src, 0, &pattern)
            .map_err(|e| vendor("write_host", e.code()))?;
        let chain = p.slow_write(STREAM0, o.chain)?;
        let t = p
            .dev
            .copy(
                STREAM0,
                &[(
                    Device(p.base(COPY)),
                    MappedHost(p.src.addr()),
                    pattern.len(),
                )],
                true,
            )
            .map_err(|f| vendor("upload", f.err.code()))?
            .ok_or("a copy gave no ticket")?;
        while !p.dev.query(&t).map_err(|e| vendor("query", e.code()))? {}
        let up = p.get(COPY, COPY_BYTES, STREAM1)?;
        p.done(t, "upload")?;
        p.done(chain, "slow write")?;
        // The read-back: the device holds `pattern` now; the read-back slot is poisoned first.
        p.dev
            .write_host(&p.down, 0, &vec![POISON; COPY_BYTES as usize])
            .map_err(|e| vendor("write_host", e.code()))?;
        let chain = p.slow_write(STREAM0, o.chain)?;
        let t = p
            .dev
            .copy(
                STREAM0,
                &[(
                    MappedHost(p.down.addr()),
                    Device(p.base(COPY)),
                    pattern.len(),
                )],
                true,
            )
            .map_err(|f| vendor("read-back", f.err.code()))?
            .ok_or("a copy gave no ticket")?;
        while !p.dev.query(&t).map_err(|e| vendor("query", e.code()))? {}
        let mut back = vec![0u8; pattern.len()];
        p.dev
            .read_host(&p.down, 0, &mut back)
            .map_err(|e| vendor("read_host", e.code()))?;
        p.done(t, "read-back")?;
        p.done(chain, "slow write")?;
        out.plain(
            compare("upload", &up, &pattern).or_else(|| compare("read-back", &back, &pattern)),
        );
        // Control: the upload after the chain, the device bytes read at once on stream 1.
        p.put(COPY, &vec![POISON; COPY_BYTES as usize])?;
        p.drain()?;
        let chain = p.slow_write(STREAM0, o.chain)?;
        let t = p
            .dev
            .copy(
                STREAM0,
                &[(
                    Device(p.base(COPY)),
                    MappedHost(p.src.addr()),
                    pattern.len(),
                )],
                true,
            )
            .map_err(|f| vendor("upload", f.err.code()))?
            .ok_or("a copy gave no ticket")?;
        let early = p.get(COPY, COPY_BYTES, STREAM1)?;
        p.done(t, "upload")?;
        p.done(chain, "slow write")?;
        out.control(early != pattern);
    }
    Ok(out)
}

/// Statement 6: a fast ticket is waited and recycled; the slow write's ticket then takes its slot
/// (the last freed) and, queried at once, is not done; after its wait `ys` is the reference.
/// Control: the fast ticket queried before it is recycled answers done, the answer a stale slot
/// would give.
fn s6<V: VendorDriver>(p: &mut Probe<V>, r: &Reference, o: &Opts) -> Result<Outcome, String> {
    let mut out = Outcome::new();
    for _ in 0..o.trials {
        p.poison()?;
        let t0 = p
            .dev
            .launch(STREAM0, p.id, &p.write_ys.args, p.write_ys.grid)
            .map_err(|f| vendor("launch ys (fast)", f.err.code()))?;
        p.dev
            .wait(&t0)
            .map_err(|e| vendor("wait (fast)", e.code()))?;
        out.control(
            p.dev
                .query(&t0)
                .map_err(|e| vendor("query (fast)", e.code()))?,
        );
        p.dev
            .recycle(t0)
            .map_err(|_| "recycle: a ticket of another device")?;
        p.put(YS, &vec![POISON; rows_bytes(ROWS) as usize])?;
        p.drain()?;
        // `put` records on t0's slot (the last freed) and gives it back; the slow write takes it
        // again.
        let t = p.slow_write(STREAM0, o.chain)?;
        let at_once = p
            .dev
            .query(&t)
            .map_err(|e| vendor("query (reused slot)", e.code()))?;
        p.done(t, "slow write")?;
        let ys = p.get(YS, rows_bytes(ROWS), STREAM1)?;
        out.plain(if at_once {
            Some("the reused slot answered done at once".into())
        } else {
            compare("ys", &ys, &r.ys)
        });
    }
    Ok(out)
}

/// Statement 8: stream 1 waits, behind a slow write of its own, on a short write's event on stream
/// 0; the short write is waited for and its slot given back, and the slot (the last freed is the
/// next taken) is recorded again by the reader on stream 1, or by longer work on stream 0. Control:
/// the reader waits on that longer work's own event, and ends after it.
fn s8<V: VendorDriver>(p: &mut Probe<V>, r: &Reference, o: &Opts) -> Result<Outcome, String> {
    let mut out = Outcome::new();
    for i in 0..o.trials {
        p.poison()?;
        let t = p.slow_write(STREAM0, 1)?;
        let busy = p.slow_write(STREAM1, o.chain)?;
        p.dev
            .wait_device(STREAM1, &t)
            .map_err(|e| vendor("wait_device (stream 1)", e.code()))?;
        p.done(t, "the short write")?;
        let newer = if i % 2 == 0 {
            None
        } else {
            Some(p.slow_write(STREAM0, 4 * o.chain)?)
        };
        let t2 = p.read_ys(STREAM1)?;
        let queued = !p
            .dev
            .query(&busy)
            .map_err(|e| vendor("query (stream 1's slow write)", e.code()))?;
        p.dev.wait(&t2).map_err(|e| vendor("wait (zs)", e.code()))?;
        let after_newer = match &newer {
            Some(n) => p
                .dev
                .query(n)
                .map_err(|e| vendor("query (the newer record)", e.code()))?,
            None => false,
        };
        p.done(t2, "zs")?;
        p.done(busy, "stream 1's slow write")?;
        if let Some(n) = newer {
            p.done(n, "the longer work")?;
        }
        let zs = p.get(ZS, rows_bytes(ROWS), STREAM1)?;
        out.plain(match (queued, after_newer) {
            (false, _) => Some(format!(
                "trial {i}: the wait was no longer queued at the second record: it shows nothing"
            )),
            (_, true) => Some(format!(
                "trial {i}: the read ended only after the newer record's work"
            )),
            _ => compare("zs", &zs, &r.zs).map(|f| format!("trial {i}: {f}")),
        });
        let newer = p.slow_write(STREAM0, o.chain)?;
        p.dev
            .wait_device(STREAM1, &newer)
            .map_err(|e| vendor("wait_device (the newer record)", e.code()))?;
        let t2 = p.read_ys(STREAM1)?;
        p.dev.wait(&t2).map_err(|e| vendor("wait (zs)", e.code()))?;
        out.control(
            p.dev
                .query(&newer)
                .map_err(|e| vendor("query (the newer record)", e.code()))?,
        );
        p.done(t2, "zs")?;
        p.done(newer, "the newer record")?;
    }
    Ok(out)
}

/// The reference run: the checked write and the second reader, drained; both finite.
fn reference<V: VendorDriver>(p: &mut Probe<V>) -> Result<Reference, String> {
    p.poison()?;
    let t = p.slow_write(STREAM0, 1)?;
    let t2 = p.read_ys(STREAM0)?;
    p.drain()?;
    p.done(t2, "zs")?;
    p.done(t, "ys")?;
    let ys = p.get(YS, rows_bytes(ROWS), STREAM0)?;
    let zs = p.get(ZS, rows_bytes(ROWS), STREAM0)?;
    if non_finite(&ys) + non_finite(&zs) > 0 {
        return Err(format!(
            "the reference run left {} non-finite values in ys and zs",
            non_finite(&ys) + non_finite(&zs)
        ));
    }
    Ok(Reference { ys, zs })
}

/// The statements' texts, by number.
const TEXT: [&str; 10] = [
    "launch then event record: after the event's host wait, the kernel's writes are visible",
    "two launches on one stream: the second sees the first's writes with no event between them",
    "stream 1 waits on stream 0's event: a launch on stream 1 after it sees stream 0's writes",
    "event_query answers done only after the work; event sync returns only after the work",
    "async copies: an upload from pinned host holds the source once its event is done; a read-back holds the device bytes",
    "an event slot recorded again after its ticket was recycled answers for the second record only",
    "an asynchronous fault of an earlier launch is returned by a later call",
    "a queued wait on a finished event does not wait for the event's next record",
    "bytes that the GPU stored into a host slot, the copy's end seen, are what a later upload from that slot reads",
    "copies on stream 1 beside a step on stream 0, on other memory, no wait between: each side's bytes are right at its own seen end",
];

/// One result line.
fn result_line(n: usize, commit: &str, out: &Outcome) -> String {
    let job = std::env::var(JOB_ENV).unwrap_or_else(|_| "none".into());
    let verdict = if out.pass() { "PASS" } else { "FAIL" };
    let mut line = format!(
        "statement {n}: {} | main {} | job {job} | runs {}/{} held | control caught {}/{} | {verdict}",
        TEXT[n - 1],
        commit,
        out.held,
        out.runs,
        out.control_caught,
        out.control_runs
    );
    if let Some(f) = &out.first_failure {
        line.push_str(&format!(" | first failure: {f}"));
    }
    if !out.note.is_empty() {
        line.push_str(&format!(" | {}", out.note));
    }
    line
}

/// **Statement 7, alone**: a valid launch sequence first (the control: every call succeeds), then
/// the norm with its output pointer moved out of range, and the calls after it, each code printed.
/// The statement holds when the launch was accepted and a later call returned an error.
fn s7<V: VendorDriver>(p: &mut Probe<V>) -> Result<Outcome, String> {
    let mut out = Outcome::new();
    p.poison()?;
    let t = p.slow_write(STREAM0, 1)?;
    let ok = p.dev.wait(&t).is_ok() && p.dev.recycle(t).is_ok() && p.drain().is_ok();
    // The control: without the fault no call fails, so the error below is the fault's.
    out.control(ok);
    out.note = format!(
        "control (valid launch, wait, drain): {}",
        if ok { "all succeeded" } else { "a call failed" }
    );
    let (mut slots, grid) = slots_of(p.cuda, &FAULT, &p.bases)?;
    let ys = p.base(YS);
    let moved = slots
        .iter_mut()
        .find(|s| **s == Slot::Ptr(ys))
        .ok_or("the fault launch has no ys pointer")?;
    *moved = Slot::Ptr(ys + (1u64 << 46));
    let sizes = p.dev.kernel_sizes(p.id).ok_or("no parameter sizes")?;
    let args = kernel_args(&slots, &sizes).map_err(|e| format!("fault: pack: {e:?}"))?;
    let launched = p.dev.launch(STREAM0, p.id, &args, grid);
    let mut codes = vec![format!(
        "launch: {}",
        launched
            .as_ref()
            .map_or_else(|f| format!("code {}", f.err.code()), |_| "ok".into())
    )];
    let mut later_error = false;
    if let Ok(t) = launched {
        let start = Instant::now();
        let q = loop {
            match p.dev.query(&t) {
                Ok(false) if start.elapsed() < Duration::from_secs(5) => continue,
                r => break r,
            }
        };
        codes.push(format!(
            "query: {}",
            q.map_or_else(
                |e| format!("code {}", e.code()),
                |d| format!("ok, done {d}")
            )
        ));
        let w = p.dev.wait(&t);
        later_error |= w.is_err() || q.is_err();
        codes.push(format!(
            "event sync: {}",
            w.map_or_else(|e| format!("code {}", e.code()), |_| "ok".into())
        ));
        let l = p
            .dev
            .launch(STREAM0, p.id, &p.write_ys.args, p.write_ys.grid);
        later_error |= l.is_err();
        codes.push(format!(
            "a later valid launch: {}",
            l.as_ref()
                .map_or_else(|f| format!("code {}", f.err.code()), |_| "ok".into())
        ));
        let d = p.dev.drain();
        later_error |= d.is_err();
        codes.push(format!(
            "drain: {}",
            d.map_or_else(|e| format!("code {}", e.code()), |_| "ok".into())
        ));
        let a = p.dev.alloc(4096);
        codes.push(format!(
            "alloc after: {}",
            a.map_or_else(|e| format!("code {}", e.code()), |_| "ok".into())
        ));
    }
    println!("driver state after the fault: {}", codes.join("; "));
    out.plain((!later_error).then(|| "no later call returned an error".to_string()));
    out.note = format!("{}; {}", out.note, codes.join("; "));
    Ok(out)
}

// ---------------------------------------------------------------- the run

fn run(o: &Opts) -> Result<bool, String> {
    let fake = made_up();
    for n in [BIG_NORM, WRITE_YS, READ_YS, FAULT] {
        let (slots, grid) = slots_of(o.cuda, &n, &fake)?;
        println!("launch {}: {} words, grid {grid:?}", n.name, slots.len());
    }
    println!("every launch resolves on device {DEV}");
    let (k, files) = files(o.cuda, &o.repo, &o.objects, &o.root)?;
    if o.dry {
        println!("DRY RUN OK");
        return Ok(true);
    }
    // Before the watching thread: it opens no GPU, and demands a process with one thread.
    let refused = |e| format!("the runtime's files: {e:?}");
    if o.cuda {
        coral_backend_cuda::vendor::open_cuda_files(&files, &coral_device_h100::pins::DRIVERS)
            .map_err(refused)?;
    } else {
        open_rocm_files(&files).map_err(refused)?;
    }
    if o.fault {
        // A faulted context can hang a call: past the limit the process ends (its context goes with
        // it).
        let limit = o.limit;
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(limit));
            println!("TIME LIMIT: {limit} s passed in the fault run; exiting");
            std::process::exit(3);
        });
    }
    let refused = |e| format!("device open: {e:?}");
    if o.cuda {
        let dev = coral_backend_cuda::vendor::open_device(
            0,
            &files,
            &coral_device_h100::pins::DRIVERS,
            coral_device_h100::pins::MOST_COPIES,
        );
        on_gpu(dev.map_err(refused)?, o, &k)
    } else {
        on_gpu(
            coral_backend_hip::vendor::open_device(
                0,
                &files,
                coral_device_mi210::pins::MOST_COPIES,
            )
            .map_err(refused)?,
            o,
            &k,
        )
    }
}

/// Statements 1 to 6 and 8, or 7 alone, on an open GPU.
fn on_gpu<V: VendorDriver>(dev: Gpu<V>, o: &Opts, k: &KernelFile) -> Result<bool, String> {
    println!("device {:?}", dev.device_name());
    let mut p = Probe::on(dev, o.cuda, k)?;
    let mut rng = Lcg(0x5eed_e7e7);
    p.inputs(&mut rng)?;
    if o.fault {
        let out = s7(&mut p)?;
        println!("{}", result_line(7, &o.commit, &out));
        return Ok(out.pass());
    }
    let r = reference(&mut p)?;
    for (k, what) in [(o.chain, "slow chain"), (o.chain_short, "short chain")] {
        let start = Instant::now();
        let t = p.slow_write(STREAM0, k)?;
        p.done(t, what)?;
        println!(
            "{what}: {k} launches of {BIG} rows and the checked write take {:.1} ms",
            start.elapsed().as_secs_f64() * 1e3
        );
    }
    let outs = [
        (1, s1(&mut p, &r, o)?),
        (2, s2(&mut p, &r, o)?),
        (3, s3(&mut p, &r, o)?),
        (4, s4(&mut p, &r, o)?),
        (5, s5(&mut p, o, &mut rng)?),
        (6, s6(&mut p, &r, o)?),
        (8, s8(&mut p, &r, o)?),
    ];
    let mut all = true;
    for (n, out) in &outs {
        println!("{}", result_line(*n, &o.commit, out));
        all &= out.pass();
    }
    Ok(all)
}

/// What the command line asks for.
enum Asked {
    Statements(Opts),
    Alone(stored_again::Opts),
}

/// Statement 9 or 10, alone. A control that its fault's name did not catch fails it, though every
/// byte was right.
fn alone(o: &stored_again::Opts) -> Result<bool, String> {
    let Some((out, named)) = stored_again::run(o)? else {
        println!("DRY RUN OK");
        return Ok(true);
    };
    println!(
        "{}",
        result_line(if o.beside.is_some() { 10 } else { 9 }, &o.commit, &out)
    );
    Ok(out.pass() && named)
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let asked = match args.next_if(|a| a == "--stored-again" || a == "--beside") {
        Some(a) => stored_again::parse(a == "--beside", args).map(Asked::Alone),
        None => parse(args).map(Asked::Statements),
    };
    let asked = match asked {
        Ok(o) => o,
        Err(e) => {
            eprintln!("event_probe: {e}");
            std::process::exit(2);
        }
    };
    let dry = match &asked {
        Asked::Statements(o) => o.dry,
        Asked::Alone(o) => o.dry,
    };
    if !dry {
        let (lease, job) = (std::env::var(LEASE_ENV).ok(), std::env::var(JOB_ENV).ok());
        if lease.as_deref().is_none_or(str::is_empty) || lease != job {
            println!(
                "REFUSED: {LEASE_ENV} ({lease:?}) must equal {JOB_ENV} ({job:?}) to open a GPU"
            );
            std::process::exit(4);
        }
    }
    let went = match &asked {
        Asked::Statements(o) => run(o),
        Asked::Alone(o) => alone(o),
    };
    let code = match went {
        Ok(true) if dry => 0,
        Ok(true) => {
            println!("RESULT PASS");
            0
        }
        Ok(false) => {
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
mod tests;
