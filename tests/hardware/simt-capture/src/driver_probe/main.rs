//! **`driver_probe`: does a GPU's driver keep the promises that Coral trusts it with?** (trust
//! assumptions `std/drivers/cuda`, `hip` and `ffi`.) On either vendor from this one source, by the
//! calls of `std/drivers` that a server makes, on one GPU, and with every byte looked at in every
//! round.
//!
//! | Case | What each round does |
//! |---|---|
//! | `up-*`, `down-*` | the pieces of a list of pages, to the GPU or to the host, at places in an order by chance |
//! | `on-the-gpu` | the same from one place of the GPU to another |
//! | `among` | 8 to 40 groups as a server's steps make them, on two streams that wait for one another: lists, states, words, tokens, copies on the GPU |
//! | `rows-*` | whole pages of 10 or of 32 layers, a store a layer at one distance, side by side on the host; `far`: the stores 2,550,136,832 bytes apart, as Qwen3.6's are |
//! | `any` | 64 copies of 1 byte to 4 MiB at any byte, all three ways |
//! | `pinned-anew` | the host's pinned memory is freed and allocated again before each round |
//! | `weights` | a weight through the load's ring |
//! | `memory-anew` | the runtime is closed and opened again: new buffers hold 0; a buffer dropped under a queued copy |
//! | `kernel` | copies in front of a kernel and behind it, with no wait of the host |
//!
//! `rounds.rs` says how the copies are judged. A list goes by `copy_batch`: one call of the driver
//! on HIP; on CUDA a call for each piece, and one `cuMemcpy3DAsync` for the pieces that lie at one
//! distance on both sides. The `rows-*` cases say how many such calls there were, and on CUDA they
//! are red without any. In `far` the bytes between the stores are not looked at.
//!
//! **After its rounds each case is given planted faults**, by calls that the driver may be asked
//! for (a piece left out, from another place, a byte beside the pieces, two copies in the other
//! order; for `rows-*` up also a slice more, a wrong distance and two stores swapped; for the other
//! cases see `others.rs`). Each has to be named as what it is.
//!
//! What it does not show: a graph's replay, a collective, copies between two GPUs, memory mapped
//! chunk by chunk, and a fault that needs a load that is not laid here. It is a test, never a
//! proof: what it finds right was right that often, on that driver.
//!
//! `driver_probe --vendor <hip|cuda> --repo R --objects O --root <the vendor's runtime files>
//! --commit C [--seconds S] [--seed N] [--case NAME]`: `S` seconds a case. Without `--case` each
//! case runs in a process of its own, so that one which ends a process does not hide the others.
//! The last line is `RESULT PASS` or `RESULT FAIL`. Exit: 0 every byte right and every planted
//! fault named, 1 else, 2 an error, 4 refused (no lease).
#[allow(dead_code, reason = "the other probes use the rest")]
#[path = "../common.rs"]
mod common;
mod gpu;
mod others;
mod rounds;

use coral_driver_cuda::{CudaClosure, LiveCudaFfi};
use coral_driver_hip::{LiveHipFfi, RocmClosure};
use coral_backend_gpu::device::{JOB_ENV, LEASE_ENV};
use coral_driver_ffi::DriverRuntime;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use rounds::{Case, Kind, Said};
use std::ops::DerefMut;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const K: usize = 1024;
const fn case(name: &'static str, kind: Kind, mix: &'static [usize], pieces: usize) -> Case {
    Case {
        name,
        kind,
        mix,
        pieces,
        most: 1280,
        renew: false,
    }
}
/// 64 pages of so many layers.
const fn rows(name: &'static str, layers: usize, up: bool, mix: &'static [usize]) -> Case {
    case(name, Kind::Rows { layers, up }, mix, 64 * layers)
}
/// How far apart the stores of Qwen3.6's pages lie on an H100, in bytes: 19,456 pieces of 128 KiB.
const FAR: usize = 2_550_136_832;
const EIGHT: &[usize] = &[8 * K, 24 * K];
/// Pieces of the pages of all targets and small rows, in one list.
const WIDE: &[usize] = &[32 * K, 64 * K, 4 * K, 16 * K, 128 * K, 256, 128, 72 * K];

/// The cases of copies. `most` is the pins' `MOST_COPIES`; with 0 each piece is a call of its own.
const CASES: [Case; 22] = [
    case("up-64k", Kind::Up, &[64 * K], 1280),
    case("up-128k", Kind::Up, &[128 * K], 640),
    case("up-8k-24k", Kind::Up, EIGHT, 1546),
    case("up-32k-48k", Kind::Up, &[32 * K, 48 * K], 1280),
    case("up-wide", Kind::Up, WIDE, 1280),
    Case {
        most: 0,
        ..case("up-8k-24k-each", Kind::Up, EIGHT, 1546)
    },
    case("down-64k", Kind::Down, &[64 * K], 1280),
    case("down-128k", Kind::Down, &[128 * K], 640),
    case("down-8k-24k", Kind::Down, EIGHT, 1546),
    case("down-wide", Kind::Down, WIDE, 1280),
    Case {
        most: 0,
        ..case("down-8k-24k-each", Kind::Down, EIGHT, 1546)
    },
    Case {
        most: 0,
        ..case("on-the-gpu", Kind::Within, WIDE, 640)
    },
    case("among", Kind::Among, WIDE, 256),
    case("among-few", Kind::Among, &[64 * K], 32),
    rows("rows-up-128k", 10, true, &[128 * K]),
    rows("rows-down-128k", 10, false, &[128 * K]),
    rows("rows-up-32k", 32, true, &[32 * K]),
    rows("rows-down-32k", 32, false, &[32 * K]),
    rows("rows-up-far", 10, true, &[128 * K]),
    rows("rows-down-far", 10, false, &[128 * K]),
    case("any", Kind::Any, &[4096 * K], 0),
    Case {
        renew: true,
        ..case("pinned-anew", Kind::Up, WIDE, 1000)
    },
];
/// The other cases.
const OTHERS: [&str; 3] = ["weights", "memory-anew", "kernel"];

/// The command line.
#[derive(Debug, PartialEq, Eq)]
struct Opts {
    cuda: bool,
    repo: PathBuf,
    objects: PathBuf,
    root: PathBuf,
    commit: String,
    seconds: u64,
    seed: u64,
    case: Option<String>,
}

fn names() -> impl Iterator<Item = &'static str> {
    CASES.iter().map(|c| c.name).chain(OTHERS)
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Opts, String> {
    let (mut cuda, mut repo, mut objects, mut root, mut commit, mut case) =
        (None, None, None, None, None, None);
    let (mut seconds, mut seed) = (25, 1);
    let mut args = args.into_iter();
    while let Some(a) = args.next() {
        let v = args.next().ok_or_else(|| format!("{a} takes a value"))?;
        let number = || {
            let n = v.parse().ok().filter(|&n: &u64| n > 0);
            n.ok_or_else(|| format!("{a} takes a positive number"))
        };
        match a.as_str() {
            "--vendor" if v == "cuda" || v == "hip" => cuda = Some(v == "cuda"),
            "--repo" => repo = Some(PathBuf::from(v)),
            "--objects" => objects = Some(PathBuf::from(v)),
            "--root" => root = Some(PathBuf::from(v)),
            "--commit"
                if v.len() == 40 && v.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) =>
            {
                commit = Some(v)
            }
            "--seconds" => seconds = number()?,
            "--seed" => seed = number()?,
            "--case" if names().any(|n| n == v) => case = Some(v),
            _ => return Err(format!("unknown argument {a} {v}")),
        }
    }
    Ok(Opts {
        cuda: cuda.ok_or("--vendor is needed")?,
        repo: repo.ok_or("--repo is needed")?,
        objects: objects.ok_or("--objects is needed")?,
        root: root.ok_or("--root is needed")?,
        commit: commit.ok_or("--commit (forty lowercase hex digits) is needed")?,
        seconds,
        seed,
        case,
    })
}

type Runtime = Box<dyn DerefMut<Target = DriverRuntime>>;

/// The vendor's libraries from their pins, once a process, and what they are.
fn libraries(cuda: bool, files: &[PinnedFile]) -> Result<String, String> {
    let refs: Vec<(&str, &[u8], [u8; 32])> = files
        .iter()
        .map(|(p, b, d)| (p.as_str(), b.as_slice(), *d))
        .collect();
    let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let refused = |e| format!("the vendor's libraries: {e:?}");
    if cuda {
        let c = CudaClosure::require_pinned(&refs, &coral_device_h100::pins::DRIVERS)
            .map_err(refused)?;
        let (version, sha) = c.driver();
        Ok(format!(
            "NVIDIA {version}, libcuda.so.1 sha256 {}",
            hex(sha)
        ))
    } else {
        let c = RocmClosure::require_pinned(&refs).map_err(refused)?;
        Ok(format!("ROCm's pinned files, digest {}", hex(c.digest())))
    }
}

/// The runtime on GPU 0, and the GPU's name.
fn open(cuda: bool) -> Result<(Runtime, String), String> {
    let refused = |e| format!("the GPU: {e:?}");
    let name = |n: Option<&str>| n.unwrap_or("without a name").to_owned();
    if cuda {
        let rt = LiveCudaFfi::open_on_device(0).map_err(refused)?;
        let n = name(rt.device_name());
        Ok((Box::new(rt), n))
    } else {
        let rt = LiveHipFfi::open_on_device(0).map_err(refused)?;
        let n = name(rt.device_name());
        Ok((Box::new(rt), n))
    }
}

/// One case, in this process.
fn one(o: &Opts, name: &str) -> Result<bool, String> {
    let files = common::runtime_files(o.cuda, &o.repo, &o.root)?;
    println!("driver: {}", libraries(o.cuda, &files)?);
    let (time, start) = (Duration::from_secs(o.seconds), Instant::now());
    let mut note = String::new();
    let said = if name == "memory-anew" {
        let (said, again) = others::anew(&|| open(o.cuda).map(|(rt, _)| rt), o.seed, time)?;
        note = format!("; {again} buffers came to a place that an earlier one had");
        if again == 0 {
            println!("{name}: no place came again, so nothing was shown");
            return Ok(false);
        }
        said
    } else {
        let (mut rt, gpu) = open(o.cuda)?;
        println!("gpu: {gpu}");
        match (CASES.iter().find(|c| c.name == name), name) {
            (Some(&c), _) => {
                let far = name.ends_with("-far");
                let stores = (c.store(), if far { FAR } else { c.store() });
                let mut on = gpu::OnGpu::new(&mut rt, c.half(), stores)?;
                let said = rounds::run(&mut on, c, o.seed, time, u64::MAX)?;
                if matches!(c.kind, Kind::Rows { .. }) {
                    let calls = on.rt.rows_sent();
                    note = format!("; {calls} calls moved the slices of a page");
                    if o.cuda && calls == 0 {
                        println!("{name}: no page went by one call, so nothing was shown");
                        return Ok(false);
                    }
                }
                if c.renew {
                    note = format!("; the memory came to an earlier place {} times", on.again);
                }
                said
            }
            (_, "weights") => others::weights(&mut rt, o.seed, time)?,
            _ => {
                let norm = common::norm_file(o.cuda, &o.repo, &o.objects)?;
                others::kernel(&mut rt, o.cuda, &norm, o.seed, time)?
            }
        }
    };
    println!(
        "{}{note}, {:.1} s",
        line(name, &said),
        start.elapsed().as_secs_f64()
    );
    Ok(said.pass())
}

/// A case's verdict with its counts.
fn line(name: &str, s: &Said) -> String {
    let first = s.first.as_ref().map(|f| format!("; {f}"));
    format!(
        "CASE {name}: {}: {} rounds, {} copies, {} bytes, every byte looked at in every round: {} rounds wrong{}; planted faults named {} of {}",
        if s.pass() { "PASS" } else { "FAIL" },
        s.rounds,
        s.copies,
        s.bytes,
        s.wrong,
        first.unwrap_or_default(),
        s.caught,
        s.planted
    )
}

/// All cases, each in a process of its own. True when each of them ended with 0.
fn all(args: &[String]) -> Result<bool, String> {
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut bad = Vec::new();
    for name in names() {
        let end = std::process::Command::new(&me)
            .args(args)
            .args(["--case", name])
            .status()
            .map_err(|e| format!("{name}: {e}"))?;
        if !end.success() {
            println!("CASE {name}: ended with {end}");
            bad.push(name);
        }
    }
    println!(
        "{} of {} cases right; not right: {bad:?}",
        names().count() - bad.len(),
        names().count()
    );
    Ok(bad.is_empty())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let end = |code| -> ! { std::process::exit(code) };
    let o = match parse(args.iter().cloned()) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("driver_probe: {e}");
            end(2)
        }
    };
    let (lease, job) = (std::env::var(LEASE_ENV).ok(), std::env::var(JOB_ENV).ok());
    if lease.as_deref().is_none_or(str::is_empty) || lease != job {
        println!("REFUSED: {LEASE_ENV} ({lease:?}) must equal {JOB_ENV} ({job:?}) to open a GPU");
        end(4)
    }
    let went = match &o.case {
        Some(name) => one(&o, name),
        None => {
            println!(
                "driver_probe at {}: {} cases of {} s, seed {}",
                o.commit,
                names().count(),
                o.seconds,
                o.seed
            );
            let went = all(&args);
            println!("RESULT {}", if went == Ok(true) { "PASS" } else { "FAIL" });
            went
        }
    };
    match went {
        Ok(true) => end(0),
        Ok(false) => end(1),
        Err(e) => {
            println!("ERROR: {e}");
            end(2)
        }
    }
}

#[cfg(test)]
mod tests;
