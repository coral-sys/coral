//! **Hardware probe of the device orders that the engine's proofs trust, on one MI210 or two, or on
//! one H100** (a test of the vendor, never a proof), through `coral-backend-gpu`'s
//! [`Gpu`](coral_backend_gpu::device::Gpu): every vendor call is one that the served backend makes,
//! but in statement 10. A statement's cells name what was put together; each cell has a control in
//! which the probe itself breaks the order, and the probe's check must notice it.
//!
//! Kinds of entry: a kernel launch, a copy on the device, an upload, a read-back, a replay of a
//! captured graph, a product of the vendor's matrix library and, on two GPUs, an all-reduce and an
//! all-gather. The replayed graph holds a norm, a product, an all-reduce (two GPUs) and a norm.
//!
//! 1. Two entries of one stream run in the order of the calls, with no event between them: every
//!    pair of kinds but two all-reduces, whose order no bytes can show.
//! 2. A replay runs its graph's calls in order, products and all-reduces among kernels.
//! 3. An entry that waits on a ticket starts after the ticket's entry finished: across the two
//!    streams of a GPU, and, by the host's wait, across the two GPUs.
//! 4. A ticket is done only after everything before it on its stream, also calls with no event of
//!    their own.
//! 5. A drain covers entries without a ticket, on both streams of every GPU.
//! 7. Upload, replay, read-back in one chain: the replay reads the new bytes, the read-back gives
//!    the replay's.
//! 9. An event recorded again after it was seen complete answers for its new record.
//! 10. (`--case args`) A call's arguments are taken when the call is made, at a launch and at a
//!     capture.
//! 11. After a read-back's ticket is done, every byte of its full slot is the copy's, a later copy
//!     still running.
//! 12. (`pages.rs`) A copy that waits for a kernel on the other stream, and the other way round, on
//!     pages of the smallest stride; and either beside kernels that write the pages next to its
//!     own. The first GPU alone.
//!
//! (There is no 6 or 8 here. `abort_probe` tests the abort after half an all-reduce.)
//!
//! `--vendor hip` or `cuda`; an H100 has `--case one` alone.
//! `--case one`, `two` (all but 10), `args`, or `joins` (two GPUs join one communicator; prints
//! each rank's time). `--only 1,3` runs some statements. `--trials N` (20) runs of a cell and of
//! its control. `--limit S` (60) the longest one step may take. Inputs: `--repo`, `--objects`
//! (`<entry>.hsaco` or `.cubin`), `--root` (the vendor's runtime files), `--lt-root` (its matrix
//! library's) and, for two GPUs, `--rccl`, `--rccl-sha256`, `--tuner`. `--dry-run` checks every
//! file against its pin and opens no device.
//!
//! Exit: 0 every cell holds, 1 a cell does not, 2 an error, 4 refused (no lease). Past the limit:
//! `TIME LIMIT: <step>`, then SIGABRT.
mod args;
#[path = "../common.rs"]
mod common;
mod orders;
mod pages;
mod rig;

use common::*;
use coral_backend_hip::{HipCollectives, HipGpu};
use coral_backend_hip::vendor::open_rocm_files;
use coral_backend_hip::rccl::{PreparedGroup, open_rccl};
use coral_device_mi210::pins::{BANDS, TABLES};
use coral_backend_gpu::device::{JOB_ENV, LEASE_ENV};
use coral_backend_gpu::backend::VendorDriver;
use coral_backend_gpu::files::KernelFile;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_backend_gpu::table::{pick_parts, PickParts};
use orders::Cell;
use rig::{joined, with_blaslt, Parts, Rig, RANKS};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

/// The pick of either library: a product of up to 4 rows with a 4096 x 4096 weight.
const fn pick_entry(cuda: bool) -> &'static str {
    if cuda {
        "cublaslt/manifests/lt_l31_o_m4_5cd9d979.manifest"
    } else {
        "hipblaslt/manifests/lt_l31_tp1_o_m4_8c4e3458.manifest"
    }
}

/// What a process runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    One,
    Two,
    Args,
    Joins,
}

/// The command line.
#[derive(Debug)]
struct Opts {
    case: Case,
    cuda: bool,
    dry: bool,
    trials: u32,
    limit: u64,
    /// The statements to run (empty: all).
    only: Vec<u32>,
    paths: Vec<(String, String)>,
}

/// The flags that take a path or a digest.
const PATHS: [&str; 7] = [
    "--repo",
    "--objects",
    "--root",
    "--lt-root",
    "--rccl",
    "--rccl-sha256",
    "--tuner",
];

fn parse(args: impl IntoIterator<Item = String>) -> Result<Opts, String> {
    let mut o = Opts {
        case: Case::One,
        cuda: false,
        dry: false,
        trials: 20,
        limit: 60,
        only: Vec::new(),
        paths: Vec::new(),
    };
    let (mut case, mut vendor) = (None, None);
    let mut args = args.into_iter();
    while let Some(a) = args.next() {
        if a == "--dry-run" {
            o.dry = true;
            continue;
        }
        let v = args.next().ok_or(format!("{a} has no value"))?;
        let number = || {
            v.parse()
                .ok()
                .filter(|&n: &u32| n > 0)
                .ok_or(format!("{a} takes a positive number"))
        };
        match a.as_str() {
            "--case" => {
                let all = [
                    ("one", Case::One),
                    ("two", Case::Two),
                    ("args", Case::Args),
                    ("joins", Case::Joins),
                ];
                case = all.into_iter().find(|(n, _)| *n == v).map(|(_, c)| c);
            }
            "--vendor" => {
                vendor = [("hip", false), ("cuda", true)]
                    .into_iter()
                    .find(|(n, _)| *n == v)
                    .map(|(_, c)| c)
            }
            "--trials" => o.trials = number()?,
            "--limit" => o.limit = u64::from(number()?),
            "--only" => {
                let known = |n: &u32| [1, 2, 3, 4, 5, 7, 9, 11, 12].contains(n);
                let some: Option<Vec<u32>> =
                    v.split(',').map(|n| n.parse().ok().filter(known)).collect();
                o.only = some.ok_or(format!("--only {v}: not statements of this case"))?;
            }
            flag if PATHS.contains(&flag) => o.paths.push((a, v)),
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    o.case = case.ok_or("--case one, two, args or joins")?;
    o.cuda = vendor.ok_or("--vendor hip or cuda")?;
    if o.cuda && o.case != Case::One {
        return Err("an H100 has --case one alone".into());
    }
    Ok(o)
}

impl Opts {
    fn path(&self, flag: &str) -> Result<PathBuf, String> {
        self.text(flag).map(PathBuf::from)
    }
    fn text(&self, flag: &str) -> Result<&str, String> {
        self.paths
            .iter()
            .find(|(f, _)| f == flag)
            .map(|(_, v)| v.as_str())
            .ok_or(format!("{flag} is missing"))
    }
}

/// RCCL's bytes, their pin and the tuner's bytes.
struct Rccl {
    code: Vec<u8>,
    pin: [u8; 32],
    tuner: Vec<u8>,
}

/// Everything a case opens, read and checked on the host.
struct Files {
    kernel: KernelFile,
    closure: Vec<PinnedFile>,
    lt: Option<(Vec<PinnedFile>, PickParts)>,
    rccl: Option<Rccl>,
}

/// The 32 bytes `hex` spells.
fn digest(hex: &str) -> Result<[u8; 32], String> {
    let bytes: Option<Vec<u8>> = (0..hex.len() / 2)
        .map(|i| {
            hex.get(2 * i..2 * i + 2)
                .and_then(|b| u8::from_str_radix(b, 16).ok())
        })
        .collect();
    bytes
        .and_then(|b| b.try_into().ok())
        .filter(|_| hex.len() == 64)
        .ok_or(format!("{hex}: not a SHA-256"))
}

/// The recorded pick, from its manifest under `kernels`.
fn pick(cuda: bool, kernels: &Path) -> Result<PickParts, String> {
    let at = kernels.join(pick_entry(cuda));
    let text = std::fs::read(&at).map_err(|e| format!("{}: {e}", at.display()))?;
    pick_parts(&text).map_err(|e| format!("{}: {e}", at.display()))
}

fn read_files(o: &Opts) -> Result<Files, String> {
    let repo = o.path("--repo")?;
    let (kernel, closure) = files(o.cuda, &repo, &o.path("--objects")?, &o.path("--root")?)?;
    let (card, list) = if o.cuda {
        ("h100", "cublaslt/library-files")
    } else {
        ("mi210", "hipblaslt/library-files")
    };
    let kernels = repo.join(format!("coral/std/kernels/{card}/kernels"));
    let lt = if matches!(o.case, Case::One | Case::Two) {
        let tree = pinned(&kernels.join(list), &o.path("--lt-root")?)?;
        println!("matrix library: {} files, all on their pin", tree.len());
        Some((tree, pick(o.cuda, &kernels)?))
    } else {
        None
    };
    let read = |flag: &str| {
        o.path(flag)
            .and_then(|p| std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display())))
    };
    let rccl = if matches!(o.case, Case::Two | Case::Joins) {
        let (code, pin) = (read("--rccl")?, digest(o.text("--rccl-sha256")?)?);
        if coral_driver_ffi::PinnedBytes::check(&code, &pin).is_err() {
            return Err("--rccl: its bytes are not --rccl-sha256".into());
        }
        Some(Rccl {
            code,
            pin,
            tuner: read("--tuner")?,
        })
    } else {
        None
    };
    Ok(Files {
        kernel,
        closure,
        lt,
        rccl,
    })
}

/// GPU `ordinal`, open.
fn device(ordinal: i32, closure: &[PinnedFile]) -> Result<HipGpu, String> {
    coral_backend_hip::vendor::open_device(ordinal, closure, coral_device_mi210::pins::MOST_COPIES)
        .map_err(|e| format!("GPU {ordinal}: open: {e:?}"))
}

fn collectives(first: &HipGpu, group: PreparedGroup, r: &Rccl) -> Result<HipCollectives, String> {
    open_rccl(first, group, &r.code, &r.pin).map_err(|e| format!("the collectives: {e:?}"))
}

/// **How long a communicator's start takes**: `ncclCommInitRank` on both ranks, each from its own
/// thread.
fn joins(f: &Files, group: Option<PreparedGroup>) -> Result<(), String> {
    let (r, group) = f.rccl.as_ref().zip(group).ok_or("no RCCL")?;
    let start = Instant::now();
    let devs = vec![device(0, &f.closure)?, device(1, &f.closure)?];
    let opened = start.elapsed().as_secs_f64();
    let c = collectives(&devs[0], group, r)?;
    let library = start.elapsed().as_secs_f64() - opened;
    let (ranks, took) = joined(devs, Some(&c))?;
    println!(
        "JOIN rank 0 {:.3} s, rank 1 {:.3} s (GPUs open {opened:.3} s, RCCL open {library:.3} s)",
        took[0], took[1]
    );
    let start = Instant::now();
    let mut devs = Vec::new();
    for (mut dev, comm) in ranks {
        dev.end_comm(comm.ok_or("no communicator")?)
            .map_err(|(why, _)| format!("end_comm: {why:?}"))?;
        devs.push(dev);
    }
    println!(
        "both communicators ended in {:.3} s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// One statement: its number, its text, and its cells.
type Statement<V> = (
    u32,
    &'static str,
    fn(&mut Rig<V>, u32) -> Result<Vec<Cell>, String>,
);

fn all_statements<V: VendorDriver>() -> [Statement<V>; 10] {
    [
        (
            1,
            "two entries of one stream run in the order of the calls",
            orders::one_stream,
        ),
        (
            2,
            "a replay runs its graph's calls in order",
            orders::one_graph,
        ),
        (
            3,
            "an entry that waits on a ticket starts after the ticket's entry finished",
            orders::two_streams,
        ),
        (
            3,
            "the same between two GPUs, by the host's wait",
            orders::two_gpus,
        ),
        (
            4,
            "a ticket is done only after everything before it on its stream",
            orders::ticket_covers,
        ),
        (
            5,
            "a drain covers entries without a ticket",
            orders::drain_covers,
        ),
        (
            7,
            "a replay reads what the upload before it wrote, the read-back gives the replay's",
            orders::upload_replay_readback,
        ),
        (
            9,
            "an event recorded again answers for its new record",
            orders::event_again,
        ),
        (
            11,
            "after a read-back's ticket every byte of its full slot is the copy's",
            orders::full_slot,
        ),
        (
            12,
            "what a second copy queue rests on, on pages side by side",
            pages::second_queue,
        ),
    ]
}

/// Prints a statement's cells and its result; whether every cell passed.
fn report(n: u32, text: &str, cells: &[Cell], took: Duration) -> bool {
    for c in cells {
        let o = &c.out;
        let note = Some(&o.note)
            .filter(|n| !n.is_empty())
            .map_or(String::new(), |n| format!(" | {n}"));
        let why = o
            .first_failure
            .as_ref()
            .map_or(String::new(), |f| format!(" | first failure: {f}"));
        println!(
            "cell {n} | {} | held {}/{} | earlier work still running {} | control caught {}/{} | {}{note}{why}",
            c.name,
            o.held,
            o.runs,
            c.queued,
            o.control_caught,
            o.control_runs,
            if c.pass() { "PASS" } else { "FAIL" }
        );
    }
    let sum = |f: fn(&Cell) -> u32| cells.iter().map(f).sum::<u32>();
    let pass = cells.iter().all(Cell::pass);
    println!(
        "statement {n}: {text} | job {} | cells {} | held {}/{} | earlier work still running {} | control caught {}/{} | \
         {:.1} s | {}",
        std::env::var(JOB_ENV).unwrap_or_else(|_| "none".into()),
        cells.len(),
        sum(|c| c.out.held),
        sum(|c| c.out.runs),
        sum(|c| c.queued),
        sum(|c| c.out.control_caught),
        sum(|c| c.out.control_runs),
        took.as_secs_f64(),
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

/// Every statement asked for, on the rig.
fn statements<V: VendorDriver>(o: &Opts, mut rig: Rig<V>) -> Result<bool, String> {
    let mut all = true;
    for (n, text, run) in all_statements::<V>() {
        if !o.only.is_empty() && !o.only.contains(&n) {
            continue;
        }
        let start = Instant::now();
        let cells = run(&mut rig, o.trials)?;
        // The cells between two GPUs: none on one.
        if !cells.is_empty() {
            all &= report(n, text, &cells, start.elapsed());
        }
    }
    rig.close()?;
    println!("every GPU drained, its graphs destroyed, its communicator ended, and closed");
    Ok(all)
}

/// Ends the process when the next step takes longer than `limit`.
fn watch(steps: &Receiver<String>, limit: Duration) {
    let mut at = "the start".to_string();
    loop {
        match steps.recv_timeout(limit) {
            Ok(s) => at = s,
            Err(RecvTimeoutError::Timeout) => {
                println!("TIME LIMIT: {at}: over {} s\nRESULT FAIL", limit.as_secs());
                std::process::abort();
            }
            Err(RecvTimeoutError::Disconnected) => return,
        }
    }
}

fn run(o: &Opts) -> Result<bool, String> {
    let f = read_files(o)?;
    if o.dry {
        println!("DRY RUN OK");
        return Ok(true);
    }
    // Before the watching thread: neither opens a GPU, and both demand a process with one thread.
    let group = f
        .rccl
        .as_ref()
        .map(|r| PreparedGroup::for_world(RANKS, &[RANKS], &TABLES, BANDS, &r.tuner))
        .transpose();
    let group = group.map_err(|e| format!("the group: {e:?}"))?;
    let refused = |e| format!("the runtime's files: {e:?}");
    if o.cuda {
        coral_backend_cuda::vendor::open_cuda_files(&f.closure, &coral_device_h100::pins::DRIVERS)
            .map_err(refused)?;
    } else {
        open_rocm_files(&f.closure).map_err(refused)?;
    }
    let (tell, steps) = channel();
    let limit = Duration::from_secs(o.limit);
    std::thread::spawn(move || watch(&steps, limit));
    match o.case {
        Case::Joins => joins(&f, group).map(|()| true),
        Case::Args => {
            let start = Instant::now();
            let cells = args::arguments(&f.kernel, &f.closure, o.trials)?;
            Ok(report(
                10,
                "a call's arguments are taken when the call is made",
                &cells,
                start.elapsed(),
            ))
        }
        Case::One | Case::Two => {
            let (tree, pick) = f.lt.as_ref().ok_or("no matrix library")?;
            let parts = Parts {
                cuda: o.cuda,
                kernel: &f.kernel,
                pick,
            };
            if o.cuda {
                let dev = coral_backend_cuda::vendor::open_device(
                    0,
                    &f.closure,
                    &coral_device_h100::pins::DRIVERS,
                    coral_device_h100::pins::MOST_COPIES,
                );
                let devs = with_blaslt(
                    true,
                    vec![dev.map_err(|e| format!("GPU 0: open: {e:?}"))?],
                    tree,
                )?;
                return statements(o, Rig::on(devs, None, &parts, tell)?);
            }
            let n = if o.case == Case::Two { 2 } else { 1 };
            let devs = (0..n)
                .map(|i| device(i, &f.closure))
                .collect::<Result<Vec<_>, _>>()?;
            let devs = with_blaslt(false, devs, tree)?;
            let coll = f
                .rccl
                .as_ref()
                .zip(group)
                .map(|(r, g)| collectives(&devs[0], g, r))
                .transpose()?;
            statements(o, Rig::on(devs, coll, &parts, tell)?)
        }
    }
}

fn main() {
    let o = match parse(std::env::args().skip(1)) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("order_probe: {e}");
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
        Ok(true) if o.dry => 0,
        Ok(true) => {
            println!("RESULT PASS");
            0
        }
        Ok(false) => {
            println!("RESULT FAIL");
            1
        }
        Err(e) => {
            println!("ERROR: {e}\nRESULT FAIL");
            2
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests;
