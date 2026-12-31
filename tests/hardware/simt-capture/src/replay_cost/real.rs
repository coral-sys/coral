//! The measurement on two MI210s: the command line, the pinned files, the cells.
use crate::common::{files, load_norm, packed_norm};
use crate::cost::{line, Cell, Clock, Launch, Plan, Rig, Shape, RANKS};
use coral_backend_hip::HipGpu;
use coral_backend_hip::vendor::open_rocm_files;
use coral_backend_hip::rccl::{PreparedGroup, open_rccl};
use coral_device_mi210::pins::{BANDS, TABLES};
use coral_backend_gpu::device::{JOB_ENV, LEASE_ENV};
use std::path::Path;
use std::time::{Duration, Instant};

/// The kernels and collectives of a step's graph in the served two-GPU plans, about, and the forms
/// that take some of them away.
const SHAPES: [Shape; 5] = [
    Shape {
        name: "330 kernels, 65 collectives",
        kernels: 330,
        collectives: 65,
        gpus: 2,
    },
    Shape {
        name: "330 kernels",
        kernels: 330,
        collectives: 0,
        gpus: 2,
    },
    Shape {
        name: "330 kernels, 8 collectives",
        kernels: 330,
        collectives: 8,
        gpus: 2,
    },
    Shape {
        name: "65 collectives",
        kernels: 0,
        collectives: 65,
        gpus: 2,
    },
    Shape {
        name: "330 kernels, GPU 0 alone",
        kernels: 330,
        collectives: 0,
        gpus: 1,
    },
];

/// The machine's clock, from a start.
struct Wall(Instant);

impl Clock for Wall {
    fn now(&self) -> Duration {
        self.0.elapsed()
    }
    fn work(&self, d: Duration) {
        let start = Instant::now();
        while start.elapsed() < d {
            std::hint::spin_loop();
        }
    }
}

struct Args(Vec<String>);

impl Args {
    fn has(&self, name: &str) -> bool {
        self.0.iter().any(|a| a == name)
    }
    fn text(&self, name: &str) -> Result<&str, String> {
        let at = self
            .0
            .iter()
            .position(|a| a == name)
            .ok_or(format!("{name} is missing"))?;
        self.0
            .get(at + 1)
            .map(String::as_str)
            .ok_or(format!("{name} has no value"))
    }
    fn number(&self, name: &str, or: usize) -> Result<usize, String> {
        if !self.has(name) {
            return Ok(or);
        }
        self.text(name)?
            .parse()
            .ok()
            .filter(|n| *n > 0)
            .ok_or(format!("{name} takes a positive number"))
    }
    fn bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let p = self.text(name)?;
        std::fs::read(p).map_err(|e| format!("{p}: {e}"))
    }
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

fn measured(a: &Args) -> Result<(), String> {
    let (kernel, closure) = files(
        false,
        Path::new(a.text("--repo")?),
        Path::new(a.text("--objects")?),
        Path::new(a.text("--rocm-root")?),
    )?;
    let (rccl, pin, tuner) = (
        a.bytes("--rccl")?,
        digest(a.text("--rccl-sha256")?)?,
        a.bytes("--tuner")?,
    );
    if coral_driver_ffi::PinnedBytes::check(&rccl, &pin).is_err() {
        return Err("--rccl: its bytes are not --rccl-sha256".into());
    }
    let (rows, rounds) = (a.number("--rows", 32)?, a.number("--rounds", 2)?);
    let limit = a.number("--limit", 480)? as u64;
    let plan = Plan {
        steps: a.number("--steps", 200)?,
        host: Duration::from_micros(300),
        plant: Duration::from_micros(200),
    };
    if a.has("--dry-run") {
        println!("DRY RUN OK");
        return Ok(());
    }
    // Before the watching thread: neither opens a GPU, and both demand a process with one thread.
    let prepared = PreparedGroup::for_world(RANKS, &[RANKS], &TABLES, BANDS, &tuner)
        .map_err(|e| format!("the group: {e:?}"))?;
    open_rocm_files(&closure).map_err(|e| format!("the closure: {e:?}"))?;
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(limit));
        println!("TIME LIMIT: over {limit} s\nRESULT FAIL");
        std::process::abort();
    });
    let open = |ordinal| {
        coral_backend_hip::vendor::open_device(
            ordinal,
            &closure,
            coral_device_mi210::pins::MOST_COPIES,
        )
        .map_err(|e| format!("GPU {ordinal}: open: {e:?}"))
    };
    let devs = vec![open(0)?, open(1)?];
    let coll = open_rccl(&devs[0], prepared, &rccl, &pin)
        .map_err(|e| format!("the collectives: {e:?}"))?;
    let norm = |dev: &mut HipGpu, at: [u64; 3]| {
        let id = load_norm(dev, &kernel)?;
        let packed = packed_norm(dev, false, id, rows as u64, at)?;
        Ok(Launch {
            id,
            args: packed.args,
            grid: packed.grid,
        })
    };
    let mut rig = Rig::join(devs, coll, rows, &norm)?;
    let mut cells = Vec::new();
    for first in [0, 1] {
        for (ahead, events) in [(false, true), (true, true), (true, false)] {
            cells.push(Cell {
                first,
                ahead,
                events,
            });
        }
    }
    println!(
        "medians in us, GPU 0 and GPU 1; {rows} rows, {} steps a cell, half of them planted",
        plan.steps
    );
    let clock = Wall(Instant::now());
    for round in 1..=rounds {
        for s in &SHAPES {
            // On one GPU there is no order and no second call.
            let some: Vec<Cell> = cells
                .iter()
                .filter(|c| s.gpus == 2 || c.first == 0)
                .copied()
                .collect();
            for (c, f) in some.iter().zip(rig.measure(s, &some, &plan, &clock)?) {
                println!("CELL round {round} | {}", line(s, c, &f));
            }
            if s.kernels > 0 && s.collectives > 0 {
                rig.agree(s)?;
            }
        }
    }
    println!("both GPUs held the same finite result after each form with kernels and collectives");
    rig.close()
}

pub fn run(args: Vec<String>) -> i32 {
    let a = Args(args);
    if !a.has("--dry-run") {
        let (lease, job) = (std::env::var(LEASE_ENV).ok(), std::env::var(JOB_ENV).ok());
        if lease.as_deref().is_none_or(str::is_empty) || lease != job {
            println!(
                "REFUSED: {LEASE_ENV} ({lease:?}) must equal {JOB_ENV} ({job:?}) to open a GPU"
            );
            return 4;
        }
    }
    match measured(&a) {
        Ok(()) => {
            println!("RESULT MEASURED");
            0
        }
        Err(e) => {
            println!("ERROR: {e}\nRESULT FAIL");
            2
        }
    }
}
