//! The GPUs of a case, their buffers, and the kinds of work an order is asked of. One thread drives
//! every GPU; each call below is made on all of them, one GPU after the other, the first one
//! changing by trial.
use crate::common::*;
use coral_backend_hip::rccl::RCCL_BFLOAT16;
use coral_backend_gpu::device::comm::{CollCall, Collectives, Comm, RankOf};
use coral_backend_gpu::backend::VendorDriver;
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::device::RawAddr::{Device, MappedHost};
use coral_backend_gpu::device::{
    MatrixLibraryFiles, CaptureCall, CopyFailed, Gpu as Opened, GraphHandle, HostSlot,
    KernelHandle, Ticket,
};
use coral_backend_gpu::files::KernelFile;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_backend_gpu::table::PickParts;
use coral_driver_ffi::LibRun;
use std::collections::HashMap;
use std::sync::mpsc::Sender;
use std::time::Instant;

/// The ranks of this probe's group: the size that the tuner was measured for.
pub const RANKS: u32 = 2;

/// The rows of a checked block: the row class of the norm's small launch and of the pick.
pub const ROWS: u64 = 4;
/// Bytes of a checked block.
pub const BLOCK: usize = rows_bytes(ROWS) as usize;
/// The rows of a scratch norm.
const BIG_ROWS: u64 = 16384;
/// The bytes of a full slot, which a heavy upload or read-back also moves.
pub const FULL: usize = 32 << 20;
/// The bytes of a scratch all-reduce.
const BIG_REDUCE: usize = 4 << 20;
/// The scratch norms of the slow work before a pair.
const SLOW: usize = 64;
/// The scratch calls that a heavy entry makes before its checked one, scaled by its kind
/// ([`Op::calls`], `Gpu::emit`).
const HEAVY: usize = 16;

/// A checked block, by its index: the same on every GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Place(pub usize);
/// Two inputs, never written by a checked operation. The host keeps a slot of each one's bytes
/// (`Kind::Upload`).
pub const IN: Place = Place(0);
pub const IN2: Place = Place(1);
/// What a pair passes on, and what its reader writes.
pub const MID: Place = Place(2);
pub const OUT: Place = Place(3);
/// What work that shares nothing with a pair writes.
pub const SIDE: Place = Place(4);
/// The two steps inside a captured graph.
const GRAPH_STEP1: Place = Place(5);
const GRAPH_STEP2: Place = Place(6);
/// The first block of statement 2's chain, and its length in rounds of three blocks.
pub const CHAIN: usize = 7;
pub const ROUNDS: usize = 8;
const PLACES: usize = CHAIN + 3 * ROUNDS;

/// A call that a graph can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    /// Scratch work of each of the three kinds.
    BigNorm,
    BigProduct,
    BigReduce,
    /// The norm kernel, and a product of the vendor's matrix library.
    Norm {
        from: Place,
        to: Place,
    },
    Product {
        from: Place,
        to: Place,
    },
    /// An all-reduce in place, and an all-gather of the first half of `from`.
    Reduce {
        at: Place,
    },
    Gather {
        from: Place,
        to: Place,
    },
}

/// The kinds of entry: one piece of work whose order is asked about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Launch,
    Copy,
    Upload,
    Readback,
    Replay,
    Product,
    Reduce,
    Gather,
}

impl Kind {
    /// Whether it may run on stream 1 (library calls and replays run on stream 0).
    pub fn any_stream(self) -> bool {
        matches!(
            self,
            Kind::Launch | Kind::Copy | Kind::Upload | Kind::Readback
        )
    }
}

/// **One entry**: its kind, what it reads and writes, and whether scratch work of the same kind
/// stands before its checked part, inside the same entry. An upload reads the host's slot of
/// `from`, a read-back writes the host's slot of `to`. An all-reduce works in place, on `MID` if
/// the entry names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Op {
    pub kind: Kind,
    pub heavy: bool,
    pub from: Place,
    pub to: Place,
}

impl Op {
    /// The block an all-reduce works on.
    fn reduce_block(&self) -> Place {
        if self.from == MID {
            MID
        } else {
            self.to
        }
    }

    /// The calls of an entry that is no copy, on a case of `gpus` GPUs. A graph holds norms, a
    /// product and, on two GPUs, an all-reduce between them, each reading what the one before
    /// wrote.
    pub fn calls(&self, gpus: usize) -> Vec<Call> {
        let (from, to) = (self.from, self.to);
        let (big, times, small) = match self.kind {
            Kind::Product => (
                Call::BigProduct,
                2 * HEAVY,
                vec![Call::Product { from, to }],
            ),
            Kind::Reduce => (
                Call::BigReduce,
                HEAVY / 2,
                vec![Call::Reduce {
                    at: self.reduce_block(),
                }],
            ),
            Kind::Gather => (Call::BigReduce, HEAVY / 2, vec![Call::Gather { from, to }]),
            Kind::Replay => {
                let mut graph = vec![
                    Call::Norm {
                        from,
                        to: GRAPH_STEP1,
                    },
                    Call::Product {
                        from: GRAPH_STEP1,
                        to: GRAPH_STEP2,
                    },
                ];
                graph.extend((gpus > 1).then_some(Call::Reduce { at: GRAPH_STEP2 }));
                graph.push(Call::Norm {
                    from: GRAPH_STEP2,
                    to,
                });
                (Call::BigNorm, HEAVY, graph)
            }
            _ => (Call::BigNorm, HEAVY, vec![Call::Norm { from, to }]),
        };
        std::iter::repeat_n(big, if self.heavy { times } else { 0 })
            .chain(small)
            .collect()
    }
}

/// The device addresses of the scratch buffers.
#[derive(Clone, Copy)]
struct Scratch {
    x: u64,
    y: u64,
    w: u64,
    matrix: u64,
    product: u64,
    workspace: u64,
    reduce: u64,
}

/// What the calls of one GPU name: its communicator, its kernel and pick, and its buffers.
struct Named<V: VendorDriver> {
    comm: Option<Comm<V>>,
    cuda: bool,
    norm: KernelHandle,
    norms: HashMap<(Place, Place), Packed>,
    big: Packed,
    pick: u32,
    workspace: u64,
    places: Vec<u64>,
    scratch: Scratch,
}

/// **One GPU of the case.**
pub struct Gpu<V: VendorDriver> {
    pub dev: Opened<V>,
    named: Named<V>,
    /// The graph of each replayed entry, and every graph captured.
    graphs: HashMap<Op, GraphHandle>,
    captured: Vec<GraphHandle>,
    /// The host's bytes of [`IN`] and [`IN2`], the read-back slots of [`OUT`] and [`SIDE`], and the
    /// probe's own slot.
    src: [HostSlot; 2],
    down: [HostSlot; 2],
    own: HostSlot,
    /// The slot that the scratch part of a heavy upload or read-back moves.
    bulk: HostSlot,
    /// Two full-size slots (statement 11), and the two patterns in device memory.
    full: [HostSlot; 2],
    patterns: [u64; 2],
}

/// What a case opens besides its devices.
pub struct Parts<'a> {
    /// An H100, else an MI210.
    pub cuda: bool,
    pub kernel: &'a KernelFile,
    pub pick: &'a PickParts,
}

impl<V: VendorDriver> Gpu<V> {
    /// The GPU on an open device whose matrix library is open: its communicator joined, the kernel
    /// and the pick loaded, the buffers allocated and the two inputs in place.
    fn on(
        mut dev: Opened<V>,
        comm: Option<Comm<V>>,
        rank: u64,
        p: &Parts<'_>,
    ) -> Result<Self, String> {
        let norm = load_norm(&mut dev, p.kernel)?;
        let k = p.pick;
        let pick = dev
            .admit_blaslt(&k.template, k.rows, &k.algo, k.max_workspace)
            .map_err(|e| vendor("the pick", e.code()))?;
        let mut alloc = |bytes: usize| dev.alloc(bytes).map_err(|e| vendor("alloc", e.code()));
        let places = (0..PLACES)
            .map(|_| alloc(BLOCK))
            .collect::<Result<Vec<_>, _>>()?;
        let big = rows_bytes(BIG_ROWS) as usize;
        let scratch = Scratch {
            x: alloc(big)?,
            y: alloc(big)?,
            w: alloc(rows_bytes(1) as usize)?,
            matrix: alloc(rows_bytes(WIDTH) as usize)?,
            product: alloc(BLOCK)?,
            workspace: alloc((k.max_workspace as usize).max(4))?,
            reduce: alloc(BIG_REDUCE)?,
        };
        let patterns = [alloc(FULL)?, alloc(FULL)?];
        let mut slot = |bytes: usize| {
            dev.alloc_host(bytes)
                .map_err(|e| vendor("alloc_host", e.code()))
        };
        let (src, down) = ([slot(BLOCK)?, slot(BLOCK)?], [slot(BLOCK)?, slot(BLOCK)?]);
        let (own, bulk) = (slot(FULL)?, slot(FULL)?);
        let full = [slot(FULL)?, slot(FULL)?];
        let at = [scratch.x, scratch.w, scratch.y];
        let big = packed_norm(&mut dev, p.cuda, norm, BIG_ROWS, at)?;
        let mut g = Gpu {
            dev,
            named: Named {
                comm,
                cuda: p.cuda,
                norm,
                norms: HashMap::new(),
                big,
                pick,
                workspace: k.max_workspace,
                places,
                scratch,
            },
            graphs: HashMap::new(),
            captured: Vec::new(),
            src,
            down,
            own,
            bulk,
            full,
            patterns,
        };
        let mut rng = Lcg(0x5eed_0de4 + rank);
        let Scratch {
            x,
            w,
            matrix,
            reduce,
            ..
        } = g.named.scratch;
        g.put(x, &rng.bytes((BIG_ROWS * WIDTH) as usize, 1.0))?;
        g.put(w, &rng.bytes(WIDTH as usize, 1.0))?;
        g.put(matrix, &rng.bytes((WIDTH * WIDTH) as usize, 1.0 / 64.0))?;
        g.put(reduce, &vec![0; BIG_REDUCE])?;
        for i in 0..2 {
            let bytes = rng.bytes(BLOCK / 2, 1.0);
            g.input(i, &bytes)?;
            g.put(g.named.places[i], &bytes)?;
            g.put(g.patterns[i], &g.pattern(i))?;
        }
        Ok(g)
    }

    /// Pattern `i` of a full slot, no two of its 8-byte words equal and none equal to the other
    /// pattern's.
    pub fn pattern(&self, i: usize) -> Vec<u8> {
        (0..FULL as u64 / 8)
            .flat_map(|n| (n * 2 + i as u64 + 1).to_le_bytes())
            .collect()
    }

    /// Sets the host's bytes of input `i`, which an upload of it sends.
    pub fn input(&mut self, i: usize, bytes: &[u8]) -> Result<(), String> {
        self.dev
            .write_host(&self.src[i], 0, bytes)
            .map_err(|e| vendor("write_host", e.code()))
    }

    /// The host's bytes of input `i`.
    pub fn input_bytes(&self, i: usize) -> Result<Vec<u8>, String> {
        let mut v = vec![0; BLOCK];
        self.dev
            .read_host(&self.src[i], 0, &mut v)
            .map_err(|e| vendor("read_host", e.code()))?;
        Ok(v)
    }

    /// Full slot 0 filled by the host.
    pub fn fill_full(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.dev
            .write_host(&self.full[0], 0, bytes)
            .map_err(|e| vendor("write_host", e.code()))
    }

    /// A ticketed copy of pattern `from` into full slot `to` on `stream`, `times` times over.
    pub fn read_full(
        &mut self,
        stream: u32,
        to: usize,
        from: usize,
        times: usize,
    ) -> Result<Option<Ticket>, String> {
        let pair = (
            MappedHost(self.full[to].addr()),
            Device(self.patterns[from]),
            FULL,
        );
        self.dev
            .copy(stream, &vec![pair; times], true)
            .map_err(|f| vendor("a full read-back", f.err.code()))
    }

    /// Where full slot 0, as it is now, differs from `want`.
    pub fn full_differs(&self, want: &[u8]) -> Result<Option<String>, String> {
        let mut got = vec![0; FULL];
        self.dev
            .read_host(&self.full[0], 0, &mut got)
            .map_err(|e| vendor("read_host", e.code()))?;
        Ok(compare("the full slot", &got, want))
    }

    /// Bytes to the device through the probe's own slot, waited.
    fn put(&mut self, at: u64, bytes: &[u8]) -> Result<(), String> {
        for (i, part) in bytes.chunks(FULL).enumerate() {
            self.dev
                .write_host(&self.own, 0, part)
                .map_err(|e| vendor("write_host", e.code()))?;
            let to = Device(at + (i * FULL) as u64);
            let t = self
                .dev
                .copy(0, &[(to, MappedHost(self.own.addr()), part.len())], true);
            self.done(t.map_err(|f| vendor("an upload", f.err.code()))?)?;
        }
        Ok(())
    }

    /// A place's bytes, by a copy on `stream` that waits for nothing but the work before it on that
    /// stream.
    pub fn get(&mut self, p: Place, stream: u32) -> Result<Vec<u8>, String> {
        let pair = (
            MappedHost(self.own.addr()),
            Device(self.named.places[p.0]),
            BLOCK,
        );
        let t = self
            .dev
            .copy(stream, &[pair], true)
            .map_err(|f| vendor("a read-back", f.err.code()))?;
        self.done(t)?;
        self.slot_bytes(None)
    }

    /// The bytes of read-back slot `i`, or of the probe's own, as they are now.
    fn slot_bytes(&self, i: Option<usize>) -> Result<Vec<u8>, String> {
        let mut v = vec![0; BLOCK];
        let slot = i.map_or(&self.own, |i| &self.down[i]);
        self.dev
            .read_host(slot, 0, &mut v)
            .map_err(|e| vendor("read_host", e.code()))?;
        Ok(v)
    }

    /// The norm of `rows` rows from `x` to `y`, packed.
    pub fn norm_between(&mut self, rows: u64, x: u64, y: u64) -> Result<Packed, String> {
        packed_norm(
            &mut self.dev,
            self.named.cuda,
            self.named.norm,
            rows,
            [x, self.named.scratch.w, y],
        )
    }

    /// A packed norm launched on `stream`, with its ticket.
    pub fn norm_on(&mut self, stream: u32, p: &Packed) -> Result<Ticket, String> {
        let made = self.dev.launch(stream, self.named.norm, &p.args, p.grid);
        made.map_err(|f| vendor("a launch", f.err.code()))
    }

    /// Host wait for a ticket, then its event back.
    pub fn done(&mut self, t: Option<Ticket>) -> Result<(), String> {
        let t = t.ok_or("a call gave no ticket")?;
        self.dev.wait(&t).map_err(|e| vendor("a wait", e.code()))?;
        self.dev
            .recycle(t)
            .map_err(|_| "a ticket of another device".to_string())
    }

    /// Whether the ticket's event is reported complete.
    pub fn asked(&mut self, t: &Ticket) -> Result<bool, String> {
        self.dev.query(t).map_err(|e| vendor("a query", e.code()))
    }

    /// `calls` captured as one graph.
    pub fn capture(
        &mut self,
        c: Option<&Collectives<V>>,
        calls: &[Call],
    ) -> Result<GraphHandle, String> {
        self.named.pack(&mut self.dev, calls)?;
        let made = self.dev.capture(&self.named.vendor(c, calls)?);
        let (exec, _) = made.map_err(|e| format!("capture: {e:?}"))?;
        self.captured.push(exec);
        Ok(exec)
    }

    /// `calls` one by one on `stream`; an event after the last when `record`, and no other event.
    fn run(
        &mut self,
        c: Option<&Collectives<V>>,
        stream: u32,
        calls: &[Call],
        record: bool,
    ) -> Result<Option<Ticket>, String> {
        self.named.pack(&mut self.dev, calls)?;
        let mut last = None;
        for (i, call) in self.named.vendor(c, calls)?.into_iter().enumerate() {
            let record = record && i + 1 == calls.len();
            let made = match call {
                CaptureCall::Kernel { id, args, grid } => {
                    self.dev.launch_op(stream, &[(id, args, grid)], record)
                }
                CaptureCall::Pick(run) => self.dev.launch_blaslt(stream, &run, record),
                CaptureCall::Coll(c, comm, x) => self.dev.collective(stream, c, comm, x, record),
            };
            last = made.map_err(|f| vendor(&format!("{:?}", calls[i]), f.err.code()))?;
        }
        Ok(last)
    }

    /// **Entry `op` on `stream`**, with a ticket when `record`.
    fn emit(
        &mut self,
        c: Option<&Collectives<V>>,
        stream: u32,
        op: &Op,
        record: bool,
    ) -> Result<Option<Ticket>, String> {
        let s = self.named.scratch;
        let place = |p: Place| Device(self.named.places[p.0]);
        let index = |p: Place| usize::from(p == IN2 || p == SIDE);
        let (bulk, big) = (MappedHost(self.bulk.addr()), rows_bytes(BIG_ROWS) as usize);
        let (times, scratch, pair) = match op.kind {
            Kind::Replay => {
                let exec = match self.graphs.get(op) {
                    Some(&g) => g,
                    None => {
                        let g = self.capture(c, &op.calls(1 + usize::from(c.is_some())))?;
                        self.graphs.insert(*op, g);
                        g
                    }
                };
                return self
                    .dev
                    .replay(exec, record)
                    .map_err(|f| vendor("a replay", f.err.code()));
            }
            Kind::Launch | Kind::Product | Kind::Reduce | Kind::Gather => {
                return self.run(c, stream, &op.calls(1), record)
            }
            Kind::Copy => (
                HEAVY,
                (Device(s.y), Device(s.x), big),
                (place(op.to), place(op.from), BLOCK),
            ),
            Kind::Upload => {
                let from = MappedHost(self.src[index(op.from)].addr());
                (
                    HEAVY / 4,
                    (Device(s.y), bulk, FULL),
                    (place(op.to), from, BLOCK),
                )
            }
            Kind::Readback => {
                let to = MappedHost(self.down[index(op.to)].addr());
                (
                    HEAVY / 4,
                    (bulk, Device(s.x), FULL),
                    (to, place(op.from), BLOCK),
                )
            }
        };
        let pairs: Vec<_> = std::iter::repeat_n(scratch, if op.heavy { times } else { 0 })
            .chain([pair])
            .collect();
        let failed = |f: CopyFailed| vendor(&format!("{:?}", op.kind), f.err.code());
        if op.kind != Kind::Upload {
            return self.dev.copy(stream, &pairs, record).map_err(failed);
        }
        // Each upload is a call of its own and has its event.
        let mut last = None;
        for pair in pairs {
            last = self.dev.copy(stream, &[pair], true).map_err(failed)?;
        }
        Ok(last.filter(|_| record))
    }

    /// **What entry `op` left, as it is now**: its block by a copy on `stream`, or its slot's
    /// bytes.
    fn result_bytes(&mut self, op: &Op, stream: u32) -> Result<Vec<u8>, String> {
        match op.kind {
            Kind::Readback => self.slot_bytes(Some(usize::from(op.to == SIDE))),
            Kind::Reduce => self.get(op.reduce_block(), stream),
            _ => self.get(op.to, stream),
        }
    }

    fn drain(&mut self) -> Result<(), String> {
        self.dev
            .drain()
            .map(|_| ())
            .map_err(|e| vendor("a drain", e.code()))
    }
}

impl<V: VendorDriver> Named<V> {
    /// Every norm of `calls` packed.
    fn pack(&mut self, dev: &mut Opened<V>, calls: &[Call]) -> Result<(), String> {
        for c in calls {
            if let Call::Norm { from, to } = *c {
                if !self.norms.contains_key(&(from, to)) {
                    let at = [self.places[from.0], self.scratch.w, self.places[to.0]];
                    self.norms.insert(
                        (from, to),
                        packed_norm(dev, self.cuda, self.norm, ROWS, at)?,
                    );
                }
            }
        }
        Ok(())
    }

    /// The vendor call each of `calls` (its norms packed) stands for.
    fn vendor<'a>(
        &'a self,
        c: Option<&'a Collectives<V>>,
        calls: &[Call],
    ) -> Result<Vec<CaptureCall<'a, V>>, String> {
        let s = &self.scratch;
        let norm = |p: &'a Packed| CaptureCall::Kernel {
            id: self.norm,
            args: &p.args,
            grid: p.grid,
        };
        let product = |x: u64, d: u64| {
            let workspace = if self.workspace == 0 { 0 } else { s.workspace };
            let addrs = [s.matrix, x, d, d];
            CaptureCall::Pick(LibRun {
                pick: self.pick,
                m: ROWS,
                addrs,
                workspace,
                workspace_len: self.workspace,
            })
        };
        let coll = |op, send: u64, recv: u64, bytes: usize| match (c, &self.comm) {
            (Some(c), Some(comm)) => Ok(CaptureCall::Coll(
                c,
                comm,
                CollCall {
                    op,
                    send,
                    recv,
                    count: bytes / 2,
                    dtype: RCCL_BFLOAT16,
                },
            )),
            _ => Err("a collective on one GPU".to_string()),
        };
        let reduce = |at: u64, bytes: usize| coll(CollOp::AllReduceSum, at, at, bytes);
        let place = |p: Place| self.places[p.0];
        let call = |call: &Call| match *call {
            Call::BigNorm => Ok(norm(&self.big)),
            Call::BigProduct => Ok(product(place(IN), s.product)),
            Call::BigReduce => reduce(s.reduce, BIG_REDUCE),
            Call::Norm { from, to } => self
                .norms
                .get(&(from, to))
                .map(norm)
                .ok_or("a norm not packed".to_string()),
            Call::Product { from, to } => Ok(product(place(from), place(to))),
            Call::Reduce { at } => reduce(place(at), BLOCK),
            // Each GPU sends half a block; the block received holds both halves.
            Call::Gather { from, to } => coll(CollOp::AllGather, place(from), place(to), BLOCK / 2),
        };
        calls.iter().map(call).collect()
    }
}

/// **The GPUs of a case.**
pub struct Rig<V: VendorDriver> {
    pub gpus: Vec<Gpu<V>>,
    collectives: Option<Collectives<V>>,
    /// The trial, which decides the GPU that goes first.
    pub trial: usize,
    tell: Sender<String>,
}

/// One ticket a GPU, by its index (`None`: the call was asked for none).
pub type Tickets = Vec<Option<Ticket>>;

impl<V: VendorDriver> Rig<V> {
    /// The rig on open devices, joined when there are two of them, each from its own thread.
    pub fn on(
        devs: Vec<Opened<V>>,
        coll: Option<Collectives<V>>,
        p: &Parts<'_>,
        tell: Sender<String>,
    ) -> Result<Self, String> {
        let mut gpus = Vec::new();
        for (rank, (dev, comm)) in (0..).zip(joined(devs, coll.as_ref())?.0) {
            gpus.push(Gpu::on(dev, comm, rank, p).map_err(|e| format!("GPU {rank}: {e}"))?);
        }
        Ok(Rig {
            gpus,
            collectives: coll,
            trial: 0,
            tell,
        })
    }

    /// Tells the watcher what comes next.
    pub fn step(&self, what: &str) {
        // The watcher outlives this sender.
        let _told = self.tell.send(what.to_string()).is_ok();
    }

    /// `f` on every GPU, the first one by the trial; the results by GPU.
    pub fn each<T>(
        &mut self,
        mut f: impl FnMut(&mut Gpu<V>, Option<&Collectives<V>>) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        let n = self.gpus.len();
        let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
        for i in 0..n {
            let g = (self.trial + i) % n;
            out[g] = Some(
                f(&mut self.gpus[g], self.collectives.as_ref())
                    .map_err(|e| format!("GPU {g}: {e}"))?,
            );
        }
        Ok(out.into_iter().flatten().collect())
    }

    /// Entry `op` on `stream` of every GPU.
    pub fn emit(&mut self, stream: u32, op: &Op, record: bool) -> Result<Tickets, String> {
        self.each(|g, c| g.emit(c, stream, op, record))
    }

    /// Slow work on `stream` of every GPU, that no checked block depends on.
    pub fn slow(&mut self, stream: u32, record: bool) -> Result<Tickets, String> {
        self.each(|g, c| g.run(c, stream, &[Call::BigNorm; SLOW], record))
    }

    /// `calls` one at a time, everything finished after each.
    pub fn one_by_one(&mut self, calls: &[Call]) -> Result<(), String> {
        for call in calls {
            self.each(|g, c| g.run(c, 0, &[*call], false))?;
            self.drain()?;
        }
        Ok(())
    }

    /// Everything on both streams of every GPU finished.
    pub fn drain(&mut self) -> Result<(), String> {
        self.each(|g, _| g.drain()).map(|_| ())
    }

    pub fn done(&mut self, t: Tickets) -> Result<(), String> {
        let mut t = t;
        for (g, t) in t.iter_mut().enumerate() {
            self.gpus[g].done(t.take())?;
        }
        Ok(())
    }

    /// Host wait for every ticket, each kept.
    pub fn done_kept(&mut self, t: &Tickets) -> Result<(), String> {
        for (g, t) in t.iter().enumerate() {
            let t = t.as_ref().ok_or("no ticket to wait for")?;
            self.gpus[g]
                .dev
                .wait(t)
                .map_err(|e| vendor("a wait", e.code()))?;
        }
        Ok(())
    }

    /// How many GPUs report the ticket's event complete.
    pub fn asked(&mut self, t: &Tickets) -> Result<usize, String> {
        let mut n = 0;
        for (g, t) in t.iter().enumerate() {
            n += usize::from(self.gpus[g].asked(t.as_ref().ok_or("no ticket to ask")?)?);
        }
        Ok(n)
    }

    /// `stream` of each GPU waits on the device for its ticket.
    pub fn wait_device(&mut self, stream: u32, t: &Tickets) -> Result<(), String> {
        for (g, t) in t.iter().enumerate() {
            let t = t.as_ref().ok_or("no ticket to wait for")?;
            self.gpus[g]
                .dev
                .wait_device(stream, t)
                .map_err(|e| vendor("a stream's wait", e.code()))?;
        }
        Ok(())
    }

    /// What entry `op` left on every GPU, as it is now (`Gpu::result_bytes`).
    pub fn result_bytes(&mut self, op: &Op, stream: u32) -> Result<Vec<Vec<u8>>, String> {
        self.each(|g, _| g.result_bytes(op, stream))
    }

    /// **The state before a run**: `MID` finite and unlike any result, the rest and both read-back
    /// slots poisoned, everything finished.
    pub fn reset(&mut self) -> Result<(), String> {
        let poison = [POISON; BLOCK];
        // Another seed than the inputs': a reader that runs too early gives a finite, wrong result.
        let middle = Lcg(0x000f_f5e7).bytes(BLOCK / 2, 1.0);
        self.each(|g, _| {
            for p in [OUT, SIDE, GRAPH_STEP1, GRAPH_STEP2] {
                g.put(g.named.places[p.0], &poison)?;
            }
            g.put(g.named.places[MID.0], &middle)?;
            for s in &g.down {
                g.dev
                    .write_host(s, 0, &poison)
                    .map_err(|e| vendor("write_host", e.code()))?;
            }
            Ok(())
        })?;
        self.drain()
    }

    /// Statement 2's blocks poisoned.
    pub fn reset_chain(&mut self) -> Result<(), String> {
        self.each(|g, _| {
            (CHAIN..PLACES).try_for_each(|p| g.put(g.named.places[p], &[POISON; BLOCK]))
        })?;
        self.drain()
    }

    /// Everything finished, then every block and slot a pair can write, of every GPU.
    pub fn view(&mut self) -> Result<Vec<(String, Vec<u8>)>, String> {
        self.drain()?;
        let mut all = Vec::new();
        for (n, g) in self.gpus.iter_mut().enumerate() {
            for (name, p) in [("mid", MID), ("out", OUT), ("side", SIDE)] {
                all.push((format!("GPU {n} {name}"), g.get(p, 0)?));
            }
            for i in 0..2 {
                all.push((format!("GPU {n} slot {i}"), g.slot_bytes(Some(i))?));
            }
        }
        Ok(all)
    }

    /// Statement 2's blocks of every GPU, everything finished.
    pub fn chain(&mut self) -> Result<Vec<(String, Vec<u8>)>, String> {
        self.drain()?;
        let mut all = Vec::new();
        for (n, g) in self.gpus.iter_mut().enumerate() {
            for p in CHAIN..PLACES {
                all.push((format!("GPU {n} block {}", p - CHAIN), g.get(Place(p), 0)?));
            }
        }
        Ok(all)
    }

    /// **The end of a session**: every GPU drained, its graphs destroyed, its communicator ended,
    /// then all closed.
    pub fn close(mut self) -> Result<(), String> {
        self.step("the end: drains");
        self.drain()?;
        self.step("the end: graphs");
        self.each(|g, _| {
            let all = std::mem::take(&mut g.captured);
            all.into_iter()
                .try_for_each(|x| g.dev.destroy_graph(x))
                .map_err(|e| vendor("destroy_graph", e.code()))
        })?;
        for n in 0..self.gpus.len() {
            self.step(&format!("the end: GPU {n}'s communicator"));
            let g = &mut self.gpus[n];
            if let Some(comm) = g.named.comm.take() {
                g.dev
                    .end_comm(comm)
                    .map_err(|(why, _)| format!("end_comm: {why:?}"))?;
            }
        }
        self.step("the end: the GPUs' close");
        Ok(())
    }
}

/// Each device with its communicator, and how long each rank's join took in seconds.
pub type Joined<V> = (Vec<(Opened<V>, Option<Comm<V>>)>, Vec<f64>);

/// **Every device joined to one communicator**, each from its own thread (a join returns once all
/// made it); no communicator without collectives.
pub fn joined<V: VendorDriver>(
    devs: Vec<Opened<V>>,
    coll: Option<&Collectives<V>>,
) -> Result<Joined<V>, String> {
    let Some(c) = coll else {
        return Ok((devs.into_iter().map(|d| (d, None)).collect(), Vec::new()));
    };
    let id = c
        .unique_id()
        .map_err(|e| vendor("the unique id", e.code()))?;
    let join = |mut dev: Opened<V>, rank: u32| {
        let start = Instant::now();
        let comm = dev.join_comm(
            c,
            &id,
            RankOf {
                rank,
                nranks: RANKS,
            },
        );
        let took = start.elapsed().as_secs_f64();
        comm.map(|x| ((dev, Some(x)), took))
            .map_err(|e| vendor(&format!("rank {rank}'s join"), e.code()))
    };
    std::thread::scope(|s| {
        let ranks: Vec<_> = (0..)
            .zip(devs)
            .map(|(rank, dev)| s.spawn(move || join(dev, rank)))
            .collect();
        let all = ranks
            .into_iter()
            .map(|r| r.join().unwrap_or(Err("a rank's thread ended".to_string())));
        all.collect::<Result<Vec<_>, _>>()
            .map(|v| v.into_iter().unzip())
    })
}

/// `devs` with the vendor's pinned matrix library open: the first opens its files, the others take
/// a handle of it.
pub fn with_blaslt<V: VendorDriver>(
    cuda: bool,
    mut devs: Vec<Opened<V>>,
    library: &[PinnedFile],
) -> Result<Vec<Opened<V>>, String> {
    let files: Vec<(&str, &[u8], [u8; 32])> = library
        .iter()
        .map(|(p, b, pin)| (p.as_str(), b.as_slice(), *pin))
        .collect();
    if let Some((first, rest)) = devs.split_first_mut() {
        let code = match files[..] {
            [(_, code, sha256)] if cuda => MatrixLibraryFiles::Bytes { code, sha256 },
            _ if cuda => return Err(format!("cuBLASLt is one file, not {}", files.len())),
            _ => MatrixLibraryFiles::Tree {
                files: &files,
                so: "libhipblaslt.so.1",
            },
        };
        first
            .open_blaslt(code)
            .map_err(|e| format!("the matrix library: {e:?}"))?;
        for d in rest {
            d.open_blaslt_like(first)
                .map_err(|e| format!("the matrix library on another GPU: {e:?}"))?;
        }
    }
    Ok(devs)
}
