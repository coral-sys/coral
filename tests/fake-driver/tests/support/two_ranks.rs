//! **A session on two fake GPUs, or four, joined to one communicator**, each with captured graphs
//! of its half of an all-reduce, and what a close of it did: the fault it gave, the driver's calls,
//! and whether each GPU was given up.
//!
//! The fake's grace is an hour ([`NEVER`]), so a wait for a missing half does not end by itself, as
//! on a GPU; each run has [`LIMIT`]. A run has a thread of its own, and so fake GPUs of its own:
//! the ones it gives up stay claimed.
#![allow(dead_code, reason = "each test uses part of it")]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test helper: it fails loudly"
)]
use super::support::{device_table::given, opened_group};
use coral_backend_gpu::backend::comms::JOINED_COMM;
use coral_backend_hip::{HipBackend, HipGpu};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::backend::{SimtSlot, SimtTicket};
use coral_backend_gpu::table::coll_digest;
use coral_collections::nested_lists::NestedLists;
use coral_runtime_runner::runner::sides::replay::RunGraph;
use coral_runtime_runner::runner::sides::teardown::teardown;
use coral_runtime_runner::runner::sides::{Sides, STEPS};
use coral_fake_driver::{fake_collectives_of, fake_device_with, told, Says};
use coral_driver_ffi::CoreSyms;
use coral_ffi_fakes::faults;
use coral_ffi_fakes::graph::live_graphs;
use coral_ffi_fakes::rccl::hang::{gone_at_work, hang_next, hung, set_aborts, Aborts};
use coral_ffi_fakes::rccl::{set_failing_aborts, set_grace};
use coral_ffi_fakes::recorder::{calls_so_far, take_calls, Call};
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_runtime_plugin::plugin::backend::{DeviceStream, DevRange, PackIn, InvocationFrame, Waits};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use vstd::prelude::{Ghost, Tracked};

/// How long a run may take, and a grace that no run reaches.
pub const LIMIT: Duration = Duration::from_secs(5);
pub const NEVER: Duration = Duration::from_secs(3600);
/// RCCL's code for a bf16, the host's row, and the bytes of an operand and of an upload.
pub const BF16: i32 = 9;
pub const HOST: u64 = 9;
pub const LEN: u64 = 512;
/// The graphs of each GPU, where a run does not say otherwise.
pub const GRAPHS: usize = 3;
/// Whether a run was given up at [`LIMIT`]: its thread goes on, on the fakes of the process.
static GIVEN_UP: AtomicBool = AtomicBool::new(false);

/// The threads of this process with one of these names, by their numbers.
pub fn threads_named(names: &[&str]) -> BTreeSet<std::ffi::OsString> {
    let tasks = std::fs::read_dir("/proc/self/task").expect("this process's threads");
    let named = |t: &std::fs::DirEntry| {
        std::fs::read_to_string(t.path().join("comm")).is_ok_and(|n| names.contains(&n.trim_end()))
    };
    tasks
        .map(|t| t.expect("a thread"))
        .filter(named)
        .map(|t| t.file_name())
        .collect()
}

/// One test at a time: the fake's calls, faults and grace are the process's. It begins with no
/// call of an earlier test, which may have failed before it took its own.
pub fn alone() -> MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    let one = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    assert!(
        !GIVEN_UP.load(Ordering::SeqCst),
        "not asked: a run of an earlier test was given up and may still use the fakes"
    );
    take_calls();
    set_grace(NEVER);
    set_failing_aborts(&[]);
    set_aborts(Aborts::AtOnce);
    faults::clear();
    one
}

/// Waits, a second at most, until the threads that a panicked run left have ended: its session was
/// dropped as it stood, and the watch and the aborts of it write calls until then. One that has not
/// run yet has the name of the thread that began it: the run's, which is this one's.
fn the_runs_threads_ended() {
    let name = |of: &str| std::fs::read_to_string(format!("/proc/{of}/comm")).unwrap_or_default();
    let (own, start) = (name("thread-self"), Instant::now());
    let names = [own.trim_end(), "step-watch", "comm-abort"];
    // This thread is one of them.
    while threads_named(&names).len() > 1 && start.elapsed() < Duration::from_secs(1) {
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Runs `f` on a thread of its own, given [`LIMIT`]. A panic in it is the test's own.
pub fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    let run = std::thread::spawn(move || tx.send(f()).is_ok());
    match rx.recv_timeout(LIMIT) {
        Ok(got) => got,
        Err(mpsc::RecvTimeoutError::Timeout) => {
            GIVEN_UP.store(true, Ordering::SeqCst);
            panic!("{what}: still waiting after {LIMIT:?}")
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => match run.join() {
            Err(why) => {
                the_runs_threads_ended();
                std::panic::resume_unwind(why)
            }
            Ok(sent) => panic!("{what}: it ended and gave nothing (sent: {sent})"),
        },
    }
}

pub fn constant(n: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: n,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// The parts of an all-reduce of 256 bf16 over `ranks` GPUs, rank `r`'s in place on buffer `r`.
pub fn halves(ranks: u64, digest: &[u8; 32]) -> Vec<LaunchData> {
    let half = |r| LaunchData {
        kernel: 0,
        rank: r,
        device: r,
        digest: digest.to_vec(),
        grid: vec![constant(1); 3],
        block: vec![constant(1); 3],
        peer: None,
        args: vec![
            ArgData::Ptr {
                buffer: BufferIx(r),
                offset: constant(0),
            },
            ArgData::Scalar {
                value: constant(256),
                width: 8,
            },
        ],
        comm: Some(JOINED_COMM),
    };
    (0..ranks).map(half).collect()
}

pub fn none() -> Waits<'static, HipBackend> {
    Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    }
}

/// A session on its GPUs with its graphs, before any work.
pub struct Session {
    pub sides: Sides<HipBackend>,
    pub graphs: NestedLists<RunGraph<HipBackend>>,
    pub comms: SealedCommunicators<HipBackend>,
    pub slots: Vec<SimtSlot>,
    pub tickets: Vec<SimtTicket>,
    pub halves: Vec<LaunchData>,
    pub bases: Vec<(u64, u64, u64)>,
    /// The graphs alive before it: those of the runs that gave their GPUs up.
    pub others: BTreeSet<u64>,
}

/// Opens it with `graphs[d]` graphs on GPU `d`, each its half of the all-reduce.
pub fn session<const N: usize>(graphs: [usize; N]) -> Session {
    session_on(graphs, |_| {}, |_| {})
}

/// [`session`], each GPU's vendor calls changed by `edit` and the GPU itself by `set` before it
/// opens.
pub fn session_on<const N: usize>(
    graphs: [usize; N],
    edit: fn(&mut CoreSyms),
    set: impl Fn(&mut HipGpu),
) -> Session {
    let others = live_graphs();
    let world = u32::try_from(N).expect("few GPUs");
    let c = Arc::new(fake_collectives_of(world).expect("the fake RCCL"));
    let digest = coll_digest(
        c.library_set_digest(),
        CollOp::AllReduceSum,
        BF16,
        c.settings(),
    )
    .expect("a digest");
    let id = c.unique_id().expect("an id");
    let gpus = std::array::from_fn::<_, N, _>(|d| {
        let mut dev =
            fake_device_with(i32::try_from(d).expect("few GPUs"), edit).expect("a fake device");
        set(&mut dev);
        dev
    });
    let p = opened_group(gpus, (&c, &id), &[(0, BF16)], HOST).expect("opened");
    let buffers: Vec<_> = (0..N).map(|d| (d, LEN)).collect();
    let slots: Vec<_> = (0..N).map(|d| (d, HOST, LEN)).collect();
    let g = given(p.session, (p.devs, p.comms, p.hosts), &buffers, &slots);
    let mut g = g.expect("given");
    let bases: Vec<_> = (0..)
        .zip(&g.buffers)
        .map(|(r, b)| (r, r, b.base_addr()))
        .collect();
    let halves = halves(u64::from(world), &digest);
    let frame = InvocationFrame {
        bases: bases.clone(),
        params: vec![],
    };
    let mut pack = |d: usize| {
        g.devs[d]
            .pack(&PackIn {
                launches: &halves,
                frame: &frame,
            })
            .expect("packed")
    };
    let packed: Vec<_> = (0..N).map(&mut pack).collect();
    let mut sides = Sides::new(g.devs, g.sides, g.sealed);
    let mut rows = NestedLists::with_lists(N);
    for (d, n) in graphs.into_iter().enumerate() {
        for _ in 0..n {
            let (graph, _) = sides
                .capture(
                    d,
                    &[&packed[d]],
                    coral_fake_driver::one_after_the_other(1).as_ref(),
                    Ghost::assume_new(),
                )
                .expect("captured");
            assert!(rows.push(d, graph).is_ok(), "GPU {d} has a row");
        }
    }
    Session {
        sides,
        graphs: rows,
        comms: g.comms,
        slots: g.slots,
        tickets: vec![],
        halves,
        bases,
        others,
    }
}

impl Session {
    /// An upload on each GPU, then the all-reduce once for each graph of the GPU that has the most,
    /// nothing waited for: each GPU's half as a replay, or as a launch where it has no such graph.
    pub fn work(mut self) -> Self {
        for (d, slot) in self.slots.drain(..).enumerate() {
            let to = DevRange::new(d as u64, self.bases[d].2, LEN);
            let t = self
                .sides
                .upload(STEPS, d, Ghost::assume_new(), slot, &to, none());
            self.tickets.push(t.map_err(|(f, _)| f).expect("an upload"));
        }
        let gpus = self.bases.len();
        let most = (0..gpus)
            .map(|d| self.graphs.list_len(d).expect("a row"))
            .max();
        for (i, d) in (0..most.unwrap_or(0)).flat_map(|i| (0..gpus).map(move |d| (i, d))) {
            let t = match self.graphs.get(d, i) {
                Some(g) => self.sides.replay(d, Ghost::assume_new(), g, true, none()),
                None => {
                    let frame = InvocationFrame {
                        bases: self.bases.clone(),
                        params: vec![],
                    };
                    let x = PackIn {
                        launches: &self.halves,
                        frame: &frame,
                    };
                    self.sides.launch(d, Ghost::assume_new(), &x, true, none())
                }
            };
            self.tickets.extend(t.expect("a half"));
        }
        self
    }

    /// GPU `d`'s half of the all-reduce alone, as a replay.
    pub fn half(&mut self, d: usize) -> Result<(), Says> {
        let g = self.graphs.get(d, 0).expect("a graph");
        let t = self
            .sides
            .replay(d, Ghost::assume_new(), g, true, none())
            .map_err(|f| told(&f))?;
        self.tickets.extend(t);
        Ok(())
    }

    /// Closes it with `close`, and drops its slots and tickets after that.
    pub fn closed(self, close: impl FnOnce(Parts) -> Result<(), Says>) -> Closed {
        let Session {
            sides,
            graphs,
            comms,
            slots,
            tickets,
            others,
            bases,
            ..
        } = self;
        let (graphs_before, before) = (
            live_graphs().difference(&others).copied().collect(),
            take_calls(),
        );
        let start = Instant::now();
        let got = close((sides, graphs, comms));
        let took = start.elapsed();
        drop((slots, tickets));
        // An abort runs on a thread of its own, which the close does not wait for once it gives up.
        let asked = || ends(&before).len() + ends(&calls_so_far()).len();
        while asked() < bases.len() && start.elapsed() < took + Duration::from_secs(1) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let calls = take_calls();
        // A GPU that was given up stays claimed, so it does not open again.
        let given_up = (0..)
            .zip(&bases)
            .map(|(d, _)| fake_device_with(d, |_| {}).is_err())
            .collect();
        let _of_the_opens = take_calls();
        Closed {
            got,
            took,
            memory: memory(&before),
            before,
            calls,
            graphs: graphs_before,
            given_up,
        }
    }
}

pub type Parts = (
    Sides<HipBackend>,
    NestedLists<RunGraph<HipBackend>>,
    SealedCommunicators<HipBackend>,
);

/// The one teardown.
pub fn the_teardown(parts: Parts) -> Result<(), Says> {
    the_teardown_at(parts).map_err(|(_place, f)| f)
}

/// The same, with the place of the GPU whose fault it is.
pub fn the_teardown_at((sides, graphs, comms): Parts) -> Result<(), (usize, Says)> {
    teardown(sides, graphs, comms)
        .map(|_closed| ())
        .map_err(|x| (x.device, told(&x.fault)))
}

/// What a close gave and did.
pub struct Closed {
    pub got: Result<(), Says>,
    pub took: Duration,
    /// The driver's calls until the close began, and those from then on. Every call is in one of
    /// the two: a count made before [`Session::closed`] misses what another thread, such as an
    /// abort's, records between that count and the close.
    pub before: Vec<Call>,
    pub calls: Vec<Call>,
    /// The device memory and the graphs there were before it.
    pub memory: BTreeSet<u64>,
    pub graphs: BTreeSet<u64>,
    /// Whether each GPU was given up.
    pub given_up: Vec<bool>,
}

/// The device memory that `calls` asked for.
pub fn memory(calls: &[Call]) -> BTreeSet<u64> {
    let held = |c: &Call| match c {
        Call::Malloc(at, _) => Some(*at),
        _ => None,
    };
    calls.iter().filter_map(held).collect()
}

/// The GPUs whose communicator ended or was asked to abort, in order.
pub fn ends(calls: &[Call]) -> Vec<i32> {
    let end = |c: &Call| match c {
        Call::CommEnd(c) => Some(c.device),
        _ => None,
    };
    calls.iter().filter_map(end).collect()
}

/// **Whether `calls` are a clean close of `gpus` GPUs with these graphs and this memory**: every
/// GPU waited for, then each graph destroyed once, each communicator's one abort, which its end
/// waits for, and then all memory freed. The abort begins before the first wait, on a thread of its
/// own, so where its call stands in the list says nothing.
pub fn clean(
    gpus: usize,
    calls: &[Call],
    graphs: &BTreeSet<u64>,
    memory: &BTreeSet<u64>,
) -> Result<(), String> {
    let (mut waited, mut destroyed, mut ended) =
        (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let (mut freed, mut host) = (BTreeSet::new(), 0);
    for c in calls {
        match c {
            Call::StreamSync { device, .. } => {
                waited.insert(*device);
            }
            Call::GraphDestroy { device, exec } => {
                if waited.len() < gpus {
                    return Err(format!(
                        "a graph of GPU {device} was destroyed when only {waited:?} had been waited for"
                    ));
                }
                if !graphs.contains(exec) || !destroyed.insert(*exec) {
                    return Err(format!(
                        "graph {exec:#x} of GPU {device} was destroyed twice, or is none of the session's"
                    ));
                }
            }
            Call::CommEnd(c) => {
                if !ended.insert(c.device) {
                    return Err(format!("GPU {}'s communicator ended twice", c.device));
                }
            }
            Call::Free(_) | Call::HostFree(_) if ended.len() < gpus => {
                return Err(format!(
                    "memory was freed when only the communicators {ended:?} had ended"
                ));
            }
            Call::Free(_) | Call::HostFree(_) if destroyed.len() < graphs.len() => {
                return Err(format!(
                    "memory was freed with {} graphs alive",
                    graphs.len() - destroyed.len()
                ));
            }
            Call::Free(at) => {
                freed.insert(*at);
            }
            Call::HostFree(_) => host += 1,
            _ => {}
        }
    }
    if ended.len() < gpus || freed != *memory || host == 0 {
        return Err(format!(
            "the communicators {ended:?} ended, {freed:x?} of {memory:x?} and {host} slots were freed"
        ));
    }
    Ok(())
}

/// **A collective that hangs on `N` GPUs though each was given its part**: GPU 1 stands still in
/// it. The teardown ends, destroys and frees everything, and frees no memory before the work on it
/// is over.
pub fn a_hung_collective_on<const N: usize>() {
    const LATE: Duration = Duration::from_millis(100);
    for (aborts, least) in [(Aborts::AtOnce, Duration::ZERO), (Aborts::Nccl(LATE), LATE)] {
        let (at_work, before, what) = (
            gone_at_work().len(),
            hung(),
            format!("{N} GPUs, {aborts:?}"),
        );
        let c = within(&what, move || {
            set_aborts(aborts);
            let mut s = session([GRAPHS; N]).work();
            hang_next(1);
            assert!(
                (0..N).all(|d| s.half(d) == Ok(())),
                "every GPU is given its part"
            );
            s.sides.end();
            s.closed(the_teardown)
        });
        assert_eq!(hung(), before + 1, "{what}: GPU 1 stands still");
        assert_eq!(
            (c.got, &c.given_up[..]),
            (Ok(()), &[false; N][..]),
            "{what}"
        );
        assert_eq!(
            gone_at_work().len(),
            at_work,
            "{what}: memory or a graph went at work"
        );
        assert!(
            c.took >= least,
            "{what}: it ended after {:?}, before the events did",
            c.took
        );
        let gone =
            |of: fn(&Call) -> Option<u64>| c.calls.iter().filter_map(of).collect::<BTreeSet<u64>>();
        let graphs = gone(|c| {
            if let Call::GraphDestroy { exec, .. } = c {
                Some(*exec)
            } else {
                None
            }
        });
        let memory = gone(|c| {
            if let Call::Free(at) = c {
                Some(*at)
            } else {
                None
            }
        });
        assert_eq!(
            (graphs, memory),
            (c.graphs, c.memory),
            "{what}: what was destroyed and freed"
        );
    }
}
