//! **Hardware probe of an abort after half a collective, on two MI210s in one process** (a test of
//! the vendor, not a claim), through `coral-backend-gpu`'s [`HipGpu`]: the calls the backend's
//! teardown makes after a fault. Two GPUs join one RCCL communicator, each from its own thread;
//! then one thread drives both, as the engine does.
//!
//! One case (`--case`) at one size a process, under the band table that `--bands` names: `ring`
//! ([`BANDS`], also without the flag) or `tree` ([`BANDS_TREE`]). The size is `--count`, in bf16
//! elements, or `--count edge`: the largest all-reduce the table gives the protocol of the small
//! ones. The probe prints which algorithm and protocol the table gives for the size; what RCCL took
//! is a line of its own log (`NCCL_DEBUG=INFO`, `NCCL_DEBUG_SUBSYS=TUNING`).
//! - `both`: both halves of an all-reduce are queued; each GPU's result must be the sum of the two
//!   GPUs' inputs, element by element; each GPU drains, and each communicator ends.
//! - `half`: GPU 0's half only. Both communicators begin their abort, then each GPU drains with the
//!   backend's limit; a wait on the lone half is refused, though its event completed; each
//!   communicator ends.
//! - `graphs`: as `half`, with a captured graph of the all-reduce alive on each GPU through the
//!   abort and the drain; the graphs are destroyed after both drains, before any communicator ends.
//! - `replay`: as `graphs`, but GPU 0's half is a replay of its captured graph, which GPU 1 does
//!   not replay: the served form, a graph in flight whose collective misses a half.
//! - `watched`: GPU 0's half only, and a host wait for its event, in the vendor's blocking call.
//!   Nobody but the backend's watch begins an abort: the wait must come back refused, after the
//!   step's limit ([`STEP_LIMIT`]) and at most the abort's limit ([`ABORT_LIMIT`]) later; then the
//!   close, as in `half`.
//! - `watched-replay`: as `watched`, with GPU 0's half a replay of its captured graph, which GPU 1
//!   does not replay.
//! - `blocked` (the control of both): the same wait must still be in the vendor's call after 20 s,
//!   long before the limit, so what ends it there is the abort. The process then ends without
//!   closing the GPUs.
//! - `stuck` (the control): GPU 0's half only and no abort: its event must still be pending after
//!   15 s, so what ends the wait in `half` is the abort. The process then ends without closing the
//!   GPUs.
//!
//! `--kind gather` runs `both`, `half` or `stuck` with an all-gather in the all-reduce's place
//! (`--kind reduce`, what runs without the flag). `--count` is then what each GPU sends, from a
//! buffer of its own; `both` asks that each GPU received GPU 0's input and then GPU 1's, element by
//! element. The table has one band for every all-gather, so `edge` is refused.
//!
//! Inputs: `--rocm-root` (the root of the pinned closure), `--closure` (its list), `--rccl` with
//! `--rccl-sha256`, `--tuner`; `--dry-run` checks every file against its pin and opens no device. A
//! step that takes over 90 s ends the process.
//!
//! Exit: 0 the case holds, 1 it does not, 2 an error, 4 refused (no lease). `stuck` and `blocked`
//! end the process by SIGABRT when their wait is still pending, and so does a step over the time
//! limit (`TIME LIMIT`): there the `RESULT` line is the verdict, not the exit status.
use coral_backend_hip::rccl::{PreparedGroup, open_rccl, RCCL_BFLOAT16};
use coral_device_mi210::pins::{BANDS, BANDS_TREE, TABLES};
use coral_backend_gpu::backend::REFUSED_ABORTED;
use coral_backend_hip::{HipCollectives, HipComm, HipGpu};
use coral_backend_hip::vendor::open_rocm_files;
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::device::comm::{CollCall, RankOf, ABORT_LIMIT, STEP_LIMIT};
use coral_backend_gpu::device::libs::read_pinned;
use coral_backend_gpu::device::RawAddr::{Device, MappedHost};
use coral_backend_gpu::device::{CaptureCall, JOB_ENV, LEASE_ENV};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_runtime_plugin::plugin::backend::Drained;
use std::path::Path;
use std::sync::mpsc::{channel, Receiver};
use std::time::{Duration, Instant};

/// The ranks of this probe's group: the size that the tuner was measured for.
const RANKS: u32 = 2;

/// How long one step may take.
const STEP: Duration = Duration::from_secs(90);
/// How long the control `stuck` leaves the lone half before it asks whether it is done.
const WATCH: Duration = Duration::from_secs(15);
/// How long the wait of `blocked` is watched.
const BLOCKED: Duration = Duration::from_secs(20);

/// One GPU, its communicator and its operand.
struct Rank {
    dev: HipGpu,
    comm: HipComm,
    call: CollCall,
}

/// **The band of the all-reduces (`kind` `ar`) or the all-gathers (`ag`) that holds `bytes`** in
/// `table`, the one the library runs under: its last byte (`None`: no end), its algorithm and its
/// protocol.
fn band(
    table: &'static str,
    kind: &str,
    bytes: u64,
) -> Option<(Option<u64>, &'static str, &'static str)> {
    table.split(';').find_map(|b| {
        let f: Vec<&str> = b.split(':').collect();
        let &[of, first, last, algo, proto] = f.as_slice() else {
            return None;
        };
        if of != kind {
            return None;
        }
        let end = if last == "max" {
            None
        } else {
            Some(last.parse::<u64>().ok()?)
        };
        (first.parse::<u64>().ok()? <= bytes && end.is_none_or(|e| bytes <= e))
            .then_some((end, algo, proto))
    })
}

/// The elements `count` asks for: a number, or `edge`, the most that fit the band of the smallest
/// collective of `kind` in `table`.
fn elements(table: &'static str, kind: &str, count: &str) -> Result<usize, String> {
    let n = match count {
        "edge" => {
            band(table, kind, 0)
                .and_then(|(end, ..)| end)
                .ok_or("the band of the smallest one has no end")?
                / 2
        }
        n => n.parse().map_err(|_| format!("{n}: not a count"))?,
    };
    usize::try_from(n)
        .ok()
        .filter(|n| *n > 0)
        .ok_or(format!("{count}: not a count"))
}

/// Element `i` of rank `rank`'s input: whole numbers whose sum over the two ranks is below 256, so
/// bf16 holds it exactly; none is zero, and the ranks' differ at every element.
fn input(rank: u32, i: usize) -> f32 {
    (if rank == 0 { 1 + i % 61 } else { 100 + i % 53 }) as f32
}

/// The bf16 bytes of `n` elements, element `i` being `f(i)`.
fn bf16(n: usize, f: impl Fn(usize) -> f32) -> Vec<u8> {
    (0..n)
        .flat_map(|i| ((f(i).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// What each GPU must receive from an `op` of `n` elements a GPU, and the words for it.
fn result(op: CollOp, n: usize) -> (Vec<u8>, &'static str) {
    if op == CollOp::AllGather {
        (
            [0, 1]
                .into_iter()
                .flat_map(|rank| bf16(n, |i| input(rank, i)))
                .collect(),
            "GPU 0's input, then GPU 1's",
        )
    } else {
        (
            bf16(n, |i| input(0, i) + input(1, i)),
            "the sum of the two inputs",
        )
    }
}

/// `len` bytes at `at` on the GPU, through a pinned slot.
fn read(dev: &mut HipGpu, at: u64, len: usize) -> Result<Vec<u8>, String> {
    let slot = dev.alloc_host(len).map_err(|e| format!("a slot: {e:?}"))?;
    let t = dev
        .copy(0, &[(MappedHost(slot.addr()), Device(at), len)], true)
        .map_err(|e| format!("a readback: {e:?}"))?;
    dev.wait(&t.ok_or("a readback: no ticket")?)
        .map_err(|e| format!("a readback's wait: {e:?}"))?;
    let mut v = vec![0; len];
    dev.read_host(&slot, 0, &mut v)
        .map_err(|e| format!("a slot's read: {e:?}"))?;
    Ok(v)
}

/// `bytes` into `at` on the GPU, through a pinned slot.
fn write(dev: &mut HipGpu, at: u64, bytes: &[u8]) -> Result<(), String> {
    let slot = dev
        .alloc_host(bytes.len())
        .map_err(|e| format!("a slot: {e:?}"))?;
    dev.write_host(&slot, 0, bytes)
        .map_err(|e| format!("a slot's write: {e:?}"))?;
    let t = dev
        .copy(
            0,
            &[(Device(at), MappedHost(slot.addr()), bytes.len())],
            true,
        )
        .map_err(|e| format!("an upload: {e:?}"))?;
    dev.wait(&t.ok_or("an upload: no ticket")?)
        .map_err(|e| format!("an upload's wait: {e:?}"))
}

/// The value after flag `name`.
fn flag(args: &[String], name: &str) -> Result<String, String> {
    let at = args
        .iter()
        .position(|a| a == name)
        .ok_or(format!("{name} is missing"))?;
    args.get(at + 1)
        .cloned()
        .ok_or(format!("{name} has no value"))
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

/// `what` ran for `start`'s time.
fn say(what: &str, start: Instant) {
    println!("{what}: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
}

/// Both GPUs open and joined, each from its own thread (a join returns once both made it).
fn ranks(
    files: &[PinnedFile],
    rccl: &[u8],
    pin: &[u8; 32],
    prepared: PreparedGroup,
    op: CollOp,
    count: usize,
) -> Result<([Rank; 2], HipCollectives), String> {
    let open = |ordinal| {
        coral_backend_hip::vendor::open_device(
            ordinal,
            files,
            coral_device_mi210::pins::MOST_COPIES,
        )
        .map_err(|e| format!("GPU {ordinal}: open: {e:?}"))
    };
    let (d0, d1) = (open(0)?, open(1)?);
    let c = open_rccl(&d0, prepared, rccl, pin).map_err(|e| format!("the collectives: {e:?}"))?;
    let id = c.unique_id().map_err(|e| format!("the unique id: {e:?}"))?;
    let join = |mut dev: HipGpu, rank: u32| -> Result<Rank, String> {
        let at = RankOf {
            rank,
            nranks: RANKS,
        };
        let comm = dev
            .join_comm(&c, &id, at)
            .map_err(|e| format!("rank {rank}: join: {e:?}"))?;
        let x = dev
            .alloc(count * 2)
            .map_err(|e| format!("rank {rank}: alloc: {e:?}"))?;
        write(&mut dev, x, &bf16(count, |i| input(rank, i)))?;
        let recv = if op == CollOp::AllGather {
            // Both inputs' room, holding what neither input holds (a bf16 NaN).
            let all = dev
                .alloc(count * 4)
                .map_err(|e| format!("rank {rank}: alloc: {e:?}"))?;
            write(&mut dev, all, &vec![0xff; count * 4])?;
            all
        } else {
            x
        };
        Ok(Rank {
            dev,
            comm,
            call: CollCall {
                op,
                send: x,
                recv,
                count,
                dtype: RCCL_BFLOAT16,
            },
        })
    };
    let (r0, r1) = std::thread::scope(|s| {
        let one = s.spawn(|| join(d1, 1));
        (
            join(d0, 0),
            one.join()
                .unwrap_or(Err("rank 1's thread ended".to_string())),
        )
    });
    Ok(([r0?, r1?], c))
}

/// Runs `case`; whether what it states holds.
fn run(
    case: &str,
    r: &mut [Rank; 2],
    c: &HipCollectives,
    step: &dyn Fn(&str),
) -> Result<bool, String> {
    let err = |what: &'static str| move |e| format!("{what}: {e:?}");
    let mut graphs = Vec::new();
    let replays = case == "replay" || case == "watched-replay";
    if case == "graphs" || replays {
        for x in r.iter_mut() {
            step("capture");
            let made = x.dev.capture(&[CaptureCall::Coll(c, &x.comm, x.call)]);
            graphs.push(made.map_err(|e| format!("capture: {e:?}"))?.0);
        }
    }
    step("GPU 0's half");
    let half = match graphs.first() {
        Some(&exec) if replays => r[0].dev.replay(exec, true),
        _ => r[0].dev.collective(0, c, &r[0].comm, r[0].call, true),
    };
    let lone = half
        .map_err(|e| format!("GPU 0's half: {e:?}"))?
        .ok_or("GPU 0's half: no ticket")?;
    if case == "both" {
        step("GPU 1's half");
        let other = r[1]
            .dev
            .collective(0, c, &r[1].comm, r[1].call, true)
            .map_err(|e| format!("GPU 1's half: {e:?}"))?;
        let other = other.ok_or("GPU 1's half: no ticket")?;
        r[0].dev.wait(&lone).map_err(err("the wait"))?;
        r[1].dev.wait(&other).map_err(err("the wait"))?;
        let (want, words) = result(r[0].call.op, r[0].call.count);
        for (g, x) in r.iter_mut().enumerate() {
            let got = read(&mut x.dev, x.call.recv, want.len())?;
            if let Some(at) = got.iter().zip(&want).position(|(a, b)| a != b) {
                println!("GPU {g}: element {} is not {words}", at / 2);
                return Ok(false);
            }
        }
        println!("both results are {words}, all {} elements", want.len() / 2);
    } else if case == "blocked" {
        step("a wait that nothing ends");
        std::thread::spawn(|| {
            std::thread::sleep(BLOCKED);
            println!("the wait is still in the vendor's call after {BLOCKED:?}\nRESULT PASS");
            // Closing the GPUs would wait for the lone half.
            std::process::abort();
        });
        println!(
            "the wait came back by itself: {:?}",
            r[0].dev.wait(&lone).map_err(|e| e.code().cast_signed())
        );
        return Ok(false);
    } else if case.starts_with("watched") {
        step("a wait that the watch ends");
        let start = Instant::now();
        let got = r[0].dev.wait(&lone).map_err(|e| e.code().cast_signed());
        let took = start.elapsed();
        println!(
            "the wait came back after {:.3} s: {got:?}",
            took.as_secs_f64()
        );
        if got != Err(REFUSED_ABORTED) || took < STEP_LIMIT || took > STEP_LIMIT + ABORT_LIMIT {
            return Ok(false);
        }
        for x in r.iter_mut() {
            x.dev
                .abort_comm(&mut x.comm)
                .map_err(err("an abort the watch began"))?;
        }
    } else {
        std::thread::sleep(if case == "stuck" {
            WATCH
        } else {
            Duration::from_millis(500)
        });
        if r[0].dev.query(&lone).map_err(err("the query"))? {
            println!("the lone half completed by itself");
            return Ok(false);
        }
        println!("the lone half is pending");
        if case == "stuck" {
            return Ok(true);
        }
        for x in r.iter_mut() {
            step("abort");
            let start = Instant::now();
            x.dev.abort_comm(&mut x.comm).map_err(err("abort"))?;
            say("an abort begun", start);
        }
    }
    for x in r.iter_mut() {
        step("drain");
        let start = Instant::now();
        match x.dev.drain() {
            Ok(Drained::Clean) if case == "both" => {}
            Ok(Drained::Aborted) if case != "both" => {}
            other => return Err(format!("drain: {other:?}")),
        }
        say("a drain", start);
    }
    let mut holds = true;
    if case != "both" {
        let refused = r[0].dev.wait(&lone).err().map(|e| e.code().cast_signed());
        println!("the wait on the lone half after the abort: refused with {refused:?}");
        holds = refused == Some(REFUSED_ABORTED);
    }
    for (x, exec) in r.iter_mut().zip(graphs) {
        step("destroy a graph");
        let start = Instant::now();
        x.dev.destroy_graph(exec).map_err(err("destroy"))?;
        say("a graph destroyed", start);
    }
    Ok(holds)
}

/// Ends the process when no step begins within [`STEP`].
fn watch(steps: &Receiver<String>) {
    let mut at = "the start".to_string();
    loop {
        match steps.recv_timeout(STEP) {
            Ok(s) => at = s,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                println!("TIME LIMIT: {at} took over {STEP:?}\nRESULT FAIL");
                std::process::abort();
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

fn probe(args: &[String]) -> Result<bool, String> {
    let case = flag(args, "--case")?;
    if ![
        "both",
        "half",
        "graphs",
        "replay",
        "watched",
        "watched-replay",
        "blocked",
        "stuck",
    ]
    .contains(&case.as_str())
    {
        return Err(format!("{case}: no such case"));
    }
    let kind = if args.iter().any(|a| a == "--kind") {
        flag(args, "--kind")?
    } else {
        "reduce".to_string()
    };
    let (op, bands) = match kind.as_str() {
        "reduce" => (CollOp::AllReduceSum, "ar"),
        "gather" if ["both", "half", "stuck"].contains(&case.as_str()) => (CollOp::AllGather, "ag"),
        _ => return Err(format!("{case} with --kind {kind}: no such case")),
    };
    let table = match if args.iter().any(|a| a == "--bands") {
        flag(args, "--bands")?
    } else {
        "ring".into()
    }
    .as_str()
    {
        "ring" => BANDS,
        "tree" => BANDS_TREE,
        other => return Err(format!("--bands {other}: ring or tree")),
    };
    let count = elements(table, bands, &flag(args, "--count")?)?;
    let (_, algo, proto) = band(table, bands, count as u64 * 2).ok_or("no band for this size")?;
    if op == CollOp::AllGather {
        println!("an all-gather; the count is what each GPU sends");
    }
    println!(
        "{case}: {count} elements, {} bytes; the band table gives {algo} with {proto}",
        count * 2
    );
    let read = |name: &str| {
        flag(args, name).and_then(|p| std::fs::read(&p).map_err(|e| format!("{p}: {e}")))
    };
    let list = String::from_utf8(read("--closure")?).map_err(|_| "the closure list is not text")?;
    let files = read_pinned(&list, Path::new(&flag(args, "--rocm-root")?))?;
    let (rccl, pin, tuner) = (
        read("--rccl")?,
        digest(&flag(args, "--rccl-sha256")?)?,
        read("--tuner")?,
    );
    if args.iter().any(|a| a == "--dry-run") {
        println!("DRY RUN OK: {case}");
        return Ok(true);
    }
    // Before the watching thread: neither opens a GPU, and both demand a process with one thread.
    let prepared = PreparedGroup::for_world(RANKS, &[RANKS], &TABLES, table, &tuner)
        .map_err(|e| format!("the group: {e:?}"))?;
    open_rocm_files(&files).map_err(|e| format!("the closure: {e:?}"))?;
    let (tell, steps) = channel();
    std::thread::spawn(move || watch(&steps));
    let step = |what: &str| {
        // The watcher lives as long as `tell`.
        let _told = tell.send(what.to_string()).is_ok();
    };
    step("the join");
    let (mut r, c) = ranks(&files, &rccl, &pin, prepared, op, count)?;
    let holds = run(&case, &mut r, &c, &step)?;
    if case == "stuck" {
        println!("RESULT {}", if holds { "PASS" } else { "FAIL" });
        // Closing the GPUs would wait for the lone half.
        std::process::abort();
    }
    let mut devs = Vec::new();
    for x in r {
        let Rank { mut dev, comm, .. } = x;
        step("the communicator's end");
        let start = Instant::now();
        dev.end_comm(comm)
            .map_err(|(why, _)| format!("end_comm: {why:?}"))?;
        say("a communicator ended", start);
        devs.push(dev);
    }
    step("the GPUs' close");
    let start = Instant::now();
    drop(devs);
    say("the GPUs closed", start);
    Ok(holds)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.iter().any(|a| a == "--dry-run") {
        let (lease, job) = (std::env::var(LEASE_ENV).ok(), std::env::var(JOB_ENV).ok());
        if lease.as_deref().is_none_or(str::is_empty) || lease != job {
            println!(
                "REFUSED: {LEASE_ENV} ({lease:?}) must equal {JOB_ENV} ({job:?}) to open a GPU"
            );
            std::process::exit(4);
        }
    }
    let code = match probe(&args) {
        Ok(holds) => {
            println!("RESULT {}", if holds { "PASS" } else { "FAIL" });
            i32::from(!holds)
        }
        Err(e) => {
            println!("ERROR: {e}\nRESULT FAIL");
            2
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::{band, bf16, elements, input, probe, result, CollOp, BANDS, BANDS_TREE};

    /// **The sizes straddle the table's edge**: a decode step's one row and the edge itself take
    /// one protocol, one element more and 1 MiB the other.
    #[test]
    fn the_sizes_reach_both_protocols() {
        for (table, algo, bytes) in [(BANDS, "ring", 163_840), (BANDS_TREE, "tree", 344_064)] {
            let of = |n: usize| {
                band(table, "ar", n as u64 * 2)
                    .map(|b| (b.1, b.2))
                    .expect("a band")
            };
            let edge = elements(table, "ar", "edge").expect("an edge");
            assert_eq!(edge * 2, bytes, "{algo}");
            assert_eq!((of(4096), of(edge)), ((algo, "ll"), (algo, "ll")));
            assert_eq!(
                (of(edge + 1), of(1 << 19)),
                ((algo, "simple"), (algo, "simple"))
            );
            assert!(elements(table, "ar", "0").is_err() && elements(table, "ar", "x").is_err());
            assert_eq!(band(table, "ag", 8192), Some((None, "ring", "simple")));
            assert!(
                elements(table, "ag", "edge").is_err(),
                "the all-gather's one band has no edge"
            );
        }
    }

    /// **bf16 holds the inputs and their sum exactly**, and both are above zero and differ at every
    /// element: an all-reduce that did nothing, or that took one rank twice, is seen anywhere.
    #[test]
    fn a_wrong_sum_shows_at_every_element() {
        for i in 0..61 * 53 {
            let (a, b) = (input(0, i), input(1, i));
            assert!(a + b < 256.0 && a > 0.0 && b > a, "element {i}");
        }
        assert_eq!(bf16(1, |_| 212.0), [0x54, 0x43]);
    }

    /// **A gathered result holds both inputs in the GPUs' order**, and no element of it is the
    /// poison (0xffff) that the receive buffer starts with; swapped inputs differ at every element.
    #[test]
    fn a_gather_holds_both_inputs() {
        let (n, (got, _)) = (61 * 53, result(CollOp::AllGather, 61 * 53));
        let (a, b) = (bf16(n, |i| input(0, i)), bf16(n, |i| input(1, i)));
        assert_eq!(got, [a.clone(), b.clone()].concat());
        let swapped = [b, a].concat();
        assert!(got
            .chunks(2)
            .zip(swapped.chunks(2))
            .all(|(x, y)| x != y && x != [0xff, 0xff]));
    }

    /// **A kind takes only its own cases**: an all-gather has no graph case, and an unknown kind is
    /// refused, both before any file is read.
    #[test]
    fn a_kind_refuses_other_cases() {
        let ask = |case: &str, kind: &str| {
            probe(&["--case", case, "--kind", kind, "--count", "4096"].map(String::from))
                .expect_err("no files")
        };
        for (case, kind) in [
            ("graphs", "gather"),
            ("replay", "gather"),
            ("both", "broadcast"),
        ] {
            assert!(ask(case, kind).ends_with("no such case"), "{case} {kind}");
        }
        assert!(
            ask("stuck", "gather").contains("--closure"),
            "accepted, then the first file is missing"
        );
    }
}
