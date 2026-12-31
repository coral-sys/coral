//! The measurement itself, on GPUs that somebody opened: the cards (`real.rs`) or the fake ones
//! (`tests/fake-driver/tests/replay_cost.rs`).
//!
//! A step is, on each GPU, an upload and the replay of a captured graph, as the served engine sends
//! them: both uploads, then both replays, from one thread. Four events stand on each GPU's stream:
//! before and after the upload, before the replay's call and after it.
//!
//! **What the events cannot see.** An idle GPU passes the event before the call at once. If the
//! graph's first kernel starts later, that wait counts as the graph's time. So the graph's time in
//! steps sent alone is held against its time in steps queued behind another: the difference is the
//! hidden start. The period (the end of a graph to the end of the next one) has all of it, whatever
//! the events show.
use coral_backend_hip::rccl::RCCL_BFLOAT16;
use coral_backend_hip::{HipCollectives, HipComm, HipGpu, LiveHipFfi};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::device::comm::{CollCall, RankOf};
use coral_backend_gpu::device::RawAddr::{Device, MappedHost};
use coral_backend_gpu::device::{CaptureCall, GraphHandle, HostSlot, KernelHandle, Ticket};
use coral_backend_gpu::pack::PackedArgs;
use std::collections::VecDeque;
use std::fmt::Debug;
use std::time::Duration;

/// The ranks of this probe's group: the size that the tuner was measured for.
pub const RANKS: u32 = 2;

/// Elements of a row.
pub const WIDTH: usize = 4096;
/// The bytes of a step's upload.
const UPLOAD: usize = 4096;
/// Steps at the start of a cell that are not counted.
const WARM: usize = 10;

/// `r`, its error with `what` it was.
pub fn or<T, E: Debug>(what: &str, r: Result<T, E>) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

/// A kernel, its arguments and its grid.
pub struct Launch {
    pub id: KernelHandle,
    pub args: PackedArgs,
    pub grid: [u32; 3],
}

/// Makes the kernel that reads its first address, with a weight of one row at the second, and
/// writes the third.
pub type Kernel<'a> = &'a dyn Fn(&mut HipGpu, [u64; 3]) -> Result<Launch, String>;

/// What the graph of a step holds, on each GPU that takes part.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub name: &'static str,
    pub kernels: usize,
    pub collectives: usize,
    /// 2, or 1: GPU 0 alone.
    pub gpus: usize,
}

/// How the steps are sent.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    /// The GPU whose calls come first: 0 or 1.
    pub first: usize,
    /// A step is sent while the one before it runs.
    pub ahead: bool,
    /// The upload is there, with an event before it and two between it and the replay's call.
    /// Without them only the calls' time and the period are read, but no event of this step stands
    /// before the call: the step has no upload then, since the backend sends none without its
    /// event.
    pub events: bool,
}

/// The host's clock: the machine's on the cards, the fake GPU's in the test.
pub trait Clock {
    /// The time since some start.
    fn now(&self) -> Duration;
    /// The host works for `d`.
    fn work(&self, d: Duration);
}

/// How much of it.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    /// Counted steps of a cell.
    pub steps: usize,
    /// The host's other work of a step.
    pub host: Duration,
    /// Extra host work planted before every second step.
    pub plant: Duration,
}

/// One GPU and its operands.
struct Gpu {
    dev: HipGpu,
    comm: HipComm,
    buffers: [u64; 2],
    /// What both buffers hold before the first step of a shape.
    input: Vec<u8>,
    up: u64,
    slot: HostSlot,
    there: Launch,
    back: Launch,
}

/// The two GPUs, joined, with what the graphs work on.
pub struct Rig {
    gpus: Vec<Gpu>,
    collectives: HipCollectives,
    rows: usize,
}

/// What the steps of a cell gave on one GPU, in microseconds.
#[derive(Clone, Debug, Default)]
pub struct Times {
    /// The host's time in the replay's call.
    pub call: Vec<f64>,
    /// The end of the graph before to the event before the upload.
    pub gap: Vec<f64>,
    /// The upload's end to the event before the replay's call.
    pub pause: Vec<f64>,
    /// That event to the graph's end.
    pub graph: Vec<f64>,
    /// The end of the graph before to the end of this one.
    pub period: Vec<f64>,
}

/// What a cell gave: the steps with nothing planted and those with it, by GPU.
#[derive(Clone, Debug, Default)]
pub struct Found {
    pub plain: Vec<Times>,
    pub planted: Vec<Times>,
    /// Steps sent after another one, and those after whose last call that one still ran on every
    /// GPU.
    pub sent: usize,
    pub sent_while_busy: usize,
}

/// One step on one GPU, sent.
struct Sent {
    /// The events before the upload, after it and before the replay's call.
    before: Option<[Ticket; 3]>,
    end: Ticket,
    call: f64,
}

/// The middle of `v`; not a number when it is empty.
pub fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_unstable_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// The bf16 bytes of `n` elements from `f`.
fn bf16(n: usize, f: impl Fn(usize) -> f32) -> Vec<u8> {
    (0..n)
        .flat_map(|i| ((f(i).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// `bytes` into `at`, through a slot of their own.
fn write(dev: &mut HipGpu, at: u64, bytes: &[u8]) -> Result<(), String> {
    let slot = or("a slot", dev.alloc_host(bytes.len()))?;
    or("a slot's write", dev.write_host(&slot, 0, bytes))?;
    let t = or(
        "an upload",
        dev.copy(
            0,
            &[(Device(at), MappedHost(slot.addr()), bytes.len())],
            true,
        ),
    )?;
    or(
        "an upload's wait",
        dev.wait(&t.ok_or("an upload: no ticket")?),
    )
}

/// `len` bytes at `at`.
fn read(dev: &mut HipGpu, at: u64, len: usize) -> Result<Vec<u8>, String> {
    let slot = or("a slot", dev.alloc_host(len))?;
    let t = or(
        "a readback",
        dev.copy(0, &[(MappedHost(slot.addr()), Device(at), len)], true),
    )?;
    or(
        "a readback's wait",
        dev.wait(&t.ok_or("a readback: no ticket")?),
    )?;
    let mut v = vec![0; len];
    or("a slot's read", dev.read_host(&slot, 0, &mut v))?;
    Ok(v)
}

/// An event on stream 0, after all that was sent there.
fn event(dev: &mut HipGpu) -> Result<Ticket, String> {
    or("an event", dev.launch_op(0, &[], true))?.ok_or("an event: no ticket".to_string())
}

/// The replay of `graph` with its events, `early` those round the upload.
fn launch(
    dev: &mut HipGpu,
    graph: GraphHandle,
    early: Option<(Ticket, Ticket)>,
    clock: &dyn Clock,
) -> Result<Sent, String> {
    let before = match early {
        Some((a, b)) => Some([a, b, event(dev)?]),
        None => None,
    };
    let start = clock.now();
    let sent = dev.replay(graph, false);
    let took = clock.now().saturating_sub(start);
    or("a replay", sent)?;
    Ok(Sent {
        before,
        end: event(dev)?,
        call: took.as_secs_f64() * 1e6,
    })
}

/// An all-reduce in place of the `count` elements at `at`.
fn reduce<'a>(
    coll: &'a HipCollectives,
    comm: &'a HipComm,
    at: u64,
    count: usize,
) -> CaptureCall<'a, LiveHipFfi> {
    let call = CollCall {
        op: CollOp::AllReduceSum,
        send: at,
        recv: at,
        count,
        dtype: RCCL_BFLOAT16,
    };
    CaptureCall::Coll(coll, comm, call)
}

impl Gpu {
    fn new(
        mut dev: HipGpu,
        comm: HipComm,
        rank: usize,
        rows: usize,
        kernel: Kernel<'_>,
    ) -> Result<Self, String> {
        let n = rows * WIDTH;
        let a = or("a buffer", dev.alloc(n * 2))?;
        let b = or("a buffer", dev.alloc(n * 2))?;
        let w = or("a weight", dev.alloc(WIDTH * 2))?;
        let up = or("a buffer", dev.alloc(UPLOAD))?;
        let slot = or("a slot", dev.alloc_host(UPLOAD))?;
        or("a slot's write", dev.write_host(&slot, 0, &[1; UPLOAD]))?;
        write(&mut dev, w, &bf16(WIDTH, |_| 1.0))?;
        // Whole numbers from 1 up, other ones on each GPU.
        let input = bf16(n, |i| (1 + i * (rank + 3) % 97) as f32);
        let (there, back) = (kernel(&mut dev, [a, w, b])?, kernel(&mut dev, [b, w, a])?);
        Ok(Gpu {
            dev,
            comm,
            buffers: [a, b],
            input,
            up,
            slot,
            there,
            back,
        })
    }

    /// The graph of `s`: its kernels in one chain from one buffer to the other and back, the
    /// collectives spread among them, each an all-reduce in place of what the kernel before it
    /// wrote. The last call is a collective, if there is one.
    fn capture(
        &mut self,
        coll: &HipCollectives,
        s: &Shape,
        rows: usize,
    ) -> Result<GraphHandle, String> {
        let Gpu {
            dev,
            comm,
            buffers,
            there,
            back,
            ..
        } = self;
        let (comm, there, back, count) = (&*comm, &*there, &*back, rows * WIDTH);
        let mut calls = Vec::with_capacity(s.kernels + s.collectives);
        let mut made = 0;
        for i in 1..=s.kernels {
            let l = if i % 2 == 1 { there } else { back };
            calls.push(CaptureCall::Kernel {
                id: l.id,
                args: &l.args,
                grid: l.grid,
            });
            let due = i * s.collectives / s.kernels;
            calls.extend((made..due).map(|_| reduce(coll, comm, buffers[i % 2], count)));
            made = due;
        }
        calls.extend((made..s.collectives).map(|_| reduce(coll, comm, buffers[0], count)));
        or("a capture", dev.capture(&calls)).map(|(graph, _)| graph)
    }
}

impl Rig {
    /// `devs`, GPU 0 first, joined to one communicator of `coll`, each from a thread of its own.
    pub fn join(
        devs: Vec<HipGpu>,
        coll: HipCollectives,
        rows: usize,
        kernel: Kernel<'_>,
    ) -> Result<Self, String> {
        let id = or("the unique id", coll.unique_id())?;
        let joined: Result<Vec<(HipGpu, HipComm)>, String> = std::thread::scope(|s| {
            let (coll, id) = (&coll, &id);
            let join = move |mut dev: HipGpu, rank: u32| {
                let comm = or(
                    "a join",
                    dev.join_comm(
                        coll,
                        id,
                        RankOf {
                            rank,
                            nranks: RANKS,
                        },
                    ),
                )?;
                Ok((dev, comm))
            };
            let ranks: Vec<_> = (0..)
                .zip(devs)
                .map(|(rank, dev)| s.spawn(move || join(dev, rank)))
                .collect();
            ranks
                .into_iter()
                .map(|r| r.join().unwrap_or(Err("a rank's thread ended".to_string())))
                .collect()
        });
        let gpus = joined?.into_iter().enumerate();
        let gpus = gpus
            .map(|(rank, (dev, comm))| Gpu::new(dev, comm, rank, rows, kernel))
            .collect::<Result<_, _>>()?;
        Ok(Rig {
            gpus,
            collectives: coll,
            rows,
        })
    }

    /// The cells of one shape, one after the other, on graphs captured for them.
    pub fn measure(
        &mut self,
        s: &Shape,
        cells: &[Cell],
        p: &Plan,
        clock: &dyn Clock,
    ) -> Result<Vec<Found>, String> {
        let Rig {
            gpus,
            collectives: coll,
            rows,
        } = self;
        // All-reduces alone add a buffer up until it overflows: no shape starts from what the one
        // before it left.
        for g in gpus.iter_mut() {
            for at in g.buffers {
                write(&mut g.dev, at, &g.input)?;
            }
        }
        let graphs = gpus
            .iter_mut()
            .take(s.gpus)
            .map(|g| g.capture(coll, s, *rows))
            .collect::<Result<Vec<_>, _>>()?;
        let found = cells
            .iter()
            .map(|c| self.cell(&graphs, c, p, clock))
            .collect::<Result<Vec<_>, _>>()?;
        for (g, graph) in self.gpus.iter_mut().zip(graphs) {
            or("a graph's end", g.dev.destroy_graph(graph))?;
        }
        Ok(found)
    }

    fn cell(
        &mut self,
        graphs: &[GraphHandle],
        c: &Cell,
        p: &Plan,
        clock: &dyn Clock,
    ) -> Result<Found, String> {
        let none = || vec![Times::default(); graphs.len()];
        let mut found = Found {
            plain: none(),
            planted: none(),
            sent: 0,
            sent_while_busy: 0,
        };
        let mut way: VecDeque<(usize, Vec<Sent>)> = VecDeque::new();
        let mut last = Vec::new();
        for k in 0..WARM + p.steps {
            clock.work(if k % 2 == 1 { p.host + p.plant } else { p.host });
            let sent = self.send(graphs, c, clock)?;
            if let Some((_, before)) = way.back() {
                let mut runs = true;
                for (g, x) in self.gpus.iter_mut().zip(before) {
                    runs &= !or("a query", g.dev.query(&x.end))?;
                }
                found.sent += 1;
                found.sent_while_busy += usize::from(runs);
            }
            way.push_back((k, sent));
            if way.len() > usize::from(c.ahead) {
                self.take(&mut way, &mut last, &mut found)?;
            }
        }
        while !way.is_empty() {
            self.take(&mut way, &mut last, &mut found)?;
        }
        Ok(found)
    }

    /// Sends one step: the uploads, then the replays.
    fn send(
        &mut self,
        graphs: &[GraphHandle],
        c: &Cell,
        clock: &dyn Clock,
    ) -> Result<Vec<Sent>, String> {
        let n = graphs.len();
        let order: Vec<usize> = (0..n).map(|i| (i + c.first) % n).collect();
        let mut early: Vec<Option<(Ticket, Ticket)>> = (0..n).map(|_| None).collect();
        for &i in &order {
            let Gpu { dev, up, slot, .. } = &mut self.gpus[i];
            if c.events {
                let a = event(dev)?;
                let up = dev.copy(0, &[(Device(*up), MappedHost(slot.addr()), UPLOAD)], true);
                let up = or("an upload", up)?.ok_or("an upload: no ticket")?;
                // A copy waits for others until the next call: an empty one, which costs no time
                // that is measured here, sends it before the other GPU's launch.
                or("the upload's sending", dev.launch_op(0, &[], false))?;
                early[i] = Some((a, up));
            }
        }
        let mut sent: Vec<Option<Sent>> = (0..n).map(|_| None).collect();
        for &i in &order {
            sent[i] = Some(launch(
                &mut self.gpus[i].dev,
                graphs[i],
                early[i].take(),
                clock,
            )?);
        }
        sent.into_iter()
            .collect::<Option<_>>()
            .ok_or("a GPU got no step".to_string())
    }

    /// Waits for the oldest step on the way and reads its times. `last`: the events at the ends of
    /// the graphs before it, now those of its own.
    fn take(
        &mut self,
        way: &mut VecDeque<(usize, Vec<Sent>)>,
        last: &mut Vec<Ticket>,
        found: &mut Found,
    ) -> Result<(), String> {
        let (k, sent) = way.pop_front().ok_or("no step is on the way")?;
        for (g, x) in self.gpus.iter_mut().zip(&sent) {
            or("a wait", g.dev.wait(&x.end))?;
        }
        let into = if k % 2 == 1 {
            &mut found.planted
        } else {
            &mut found.plain
        };
        let mut old = std::mem::take(last).into_iter();
        for ((g, x), t) in self.gpus.iter_mut().zip(sent).zip(into) {
            let (dev, was) = (&mut g.dev, old.next());
            let mut time = |a: &Ticket, b: &Ticket| or("an event's time", dev.elapsed(a, b));
            if let (true, Some(was)) = (k >= WARM, &was) {
                t.call.push(x.call);
                t.period.push(time(was, &x.end)?);
                if let Some([a, b, c]) = &x.before {
                    t.gap.push(time(was, a)?);
                    t.pause.push(time(b, c)?);
                    t.graph.push(time(c, &x.end)?);
                }
            }
            for done in x.before.into_iter().flatten().chain(was) {
                dev.recycle(done)
                    .map_err(|_| "an event of another GPU".to_string())?;
            }
            last.push(x.end);
        }
        Ok(())
    }

    /// **Both GPUs hold the same result of the last collective of `s`**: finite, and not all zero.
    /// So the replays did run the collectives.
    pub fn agree(&mut self, s: &Shape) -> Result<(), String> {
        let len = self.rows * WIDTH * 2;
        let last = s.kernels % 2;
        let got = self
            .gpus
            .iter_mut()
            .map(|g| read(&mut g.dev, g.buffers[last], len))
            .collect::<Result<Vec<_>, _>>()?;
        let word = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
        let odd = got[0]
            .chunks_exact(2)
            .filter(|b| word(b) & 0x7f80 == 0x7f80)
            .count();
        if got[0] != got[1] || odd > 0 || got[0].iter().all(|b| *b == 0) {
            return Err(format!(
                "the GPUs' results: equal {}, not finite {odd}",
                got[0] == got[1]
            ));
        }
        Ok(())
    }

    /// Ends both communicators, then closes the GPUs.
    pub fn close(self) -> Result<(), String> {
        let mut devs = Vec::new();
        for Gpu { mut dev, comm, .. } in self.gpus {
            dev.end_comm(comm)
                .map_err(|(why, _)| format!("a communicator's end: {why:?}"))?;
            devs.push(dev);
        }
        drop(devs);
        Ok(())
    }
}

/// The medians of a cell, in one line: GPU 0, then GPU 1.
pub fn line(s: &Shape, c: &Cell, f: &Found) -> String {
    let each = |t: &[Times], of: fn(&Times) -> &Vec<f64>| {
        t.iter()
            .map(|t| format!("{:.1}", median(of(t))))
            .collect::<Vec<_>>()
            .join(" ")
    };
    format!(
        "{} | GPU {} first | {}{} | call {} | gap {} | pause {} | graph {} | period {} | planted: gap {} | period {} | the step before still ran {}/{}",
        s.name,
        c.first,
        if c.ahead { "ahead" } else { "alone" },
        if c.events { "" } else { ", no upload and no event before the call" },
        each(&f.plain, |t| &t.call),
        each(&f.plain, |t| &t.gap),
        each(&f.plain, |t| &t.pause),
        each(&f.plain, |t| &t.graph),
        each(&f.plain, |t| &t.period),
        each(&f.planted, |t| &t.gap),
        each(&f.planted, |t| &t.period),
        f.sent_while_busy,
        f.sent
    )
}
