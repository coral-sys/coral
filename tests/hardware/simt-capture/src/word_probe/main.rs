//! **`word_probe`: does a step ever read an input token that is not the one the host wrote for
//! it?** On either vendor from this one source.
//!
//! A record is made as the server makes one: the host fills a slot of pinned, mapped memory with
//! one copy of the whole slot; one copy call sends the slot to the GPU's block, with an event; then
//! on the same stream comes a captured graph (or, beside it, a plain launch) of the server's own
//! lookup of input tokens; then the read-back of what it wrote, with an event. The slot is filled
//! again as soon as the end of the upload from it was seen. No other wait is made.
//!
//! The tokens of a record are new ones at every place of the block, and the lookup copies the
//! table's row that a token names. No two rows of the table are the same, so each row that comes
//! back says which token was read. Every row of every record is compared, byte for byte. A row that
//! is not the wanted one is named: the token of a record so many before, another row's, the next
//! record's, or of no one token.
//!
//! Planted, each of which has to be seen: the token of the record before laid into the last row
//! alone; a slot filled again while the copy of it is on its way; and the lookup on another stream
//! with no wait for the upload, which reads the tokens of the record before.
//!
//! What it does not see: a token that goes wrong in the host's own code before the slot, a kernel
//! other than the lookup, and a fault that needs a load that is not laid here.
//!
//! `word_probe --vendor <hip|cuda> --repo R --objects O --root <the vendor's runtime files>
//! --commit C [--seconds S] [--gpus N] [--dry-run]`. Exit: 0 no wrong token and every planted one
//! seen, 1 else, 2 an error, 4 refused (no lease).
#[allow(dead_code, reason = "the other probes use the rest")]
#[path = "../common.rs"]
mod common;

use common::*;
use coral_backend_hip::vendor::open_rocm_files;
use coral_backend_gpu::device::RawAddr::{Device, MappedHost};
use coral_backend_gpu::device::{
    CaptureCall, Gpu, GraphHandle, HostSlot, KernelHandle, Ticket, JOB_ENV, LEASE_ENV,
};
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::pack::kernel_args;
use coral_backend_gpu::backend::VendorDriver;
use coral_plan_schema::ids::ParamIxWire;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const ENTRY: &str = "embed_gather_bf16";
/// The rows of the table that the tokens name, a power of two.
const TABLE: usize = 4096;
/// How far the tokens of one record lie from those of the next, odd: the same tokens come back
/// after `TABLE` records, and no row of a record has a token of one of the `NEAR` before it.
const STRIDE: u64 = 3041;
/// The records back that an old token is looked for in.
const NEAR: u64 = 64;
/// The rows of a record.
const ROWS: usize = 16;
/// The bytes of a row of the table.
const ROW: usize = rows_bytes(1) as usize;
/// The bytes of a copy beside the records, and of one part of the slow work.
const FAR: usize = 32 << 20;
/// The records of each planted fault.
const PLANTED: u64 = 200;

/// The token that record `r` has at place `at` of its block.
fn token(r: u64, at: usize) -> u32 {
    (r.wrapping_mul(STRIDE).wrapping_add(at as u64) % TABLE as u64) as u32
}

/// The block of record `r`, `n` bytes.
fn block(r: u64, n: usize) -> Vec<u8> {
    let from = token(r, 0);
    (0..n as u32 / 4)
        .flat_map(|j| (from.wrapping_add(j) % TABLE as u32).to_le_bytes())
        .collect()
}

/// Row `id` of the table: finite bf16 numbers, the first of which says the row.
fn table_row(id: u32) -> Vec<u8> {
    let at = |e: u32| {
        if e == 0 {
            0x3000 | id
        } else {
            0x4000 | (id.wrapping_mul(7).wrapping_add(e * 13) & 0xfff)
        }
    };
    (0..ROW as u32 / 2)
        .flat_map(|e| (at(e) as u16).to_le_bytes())
        .collect()
}

/// What a row says that is not the wanted one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    /// The token that the record so many before had at this place.
    Old(u64),
    /// The token of another row of this record.
    Row(usize),
    /// The token that the next record has at this place.
    Next,
    /// Another token of the table.
    Other(u32),
    /// Of no one row of the table.
    Torn,
}

/// What `got` says at row `i` of record `r`, whose tokens begin at place `first`.
fn named(table: &[u8], got: &[u8], r: u64, first: usize, i: usize) -> Option<Wrong> {
    let row = |id: u32| &table[id as usize * ROW..(id as usize + 1) * ROW];
    if got == row(token(r, first + i)) {
        return None;
    }
    let id = u32::from(u16::from_le_bytes([got[0], got[1]]) & 0xfff);
    if got != row(id) {
        return Some(Wrong::Torn);
    }
    let old = (1..=NEAR).find(|d| r > *d && token(r - d, first + i) == id);
    let other = || (0..ROWS).find(|k| token(r, first + k) == id);
    Some(match (old, other()) {
        _ if token(r + 1, first + i) == id => Wrong::Next,
        (Some(d), _) => Wrong::Old(d),
        (None, Some(k)) => Wrong::Row(k),
        (None, None) => Wrong::Other(id),
    })
}

/// One way in which records are made.
struct Cell {
    name: &'static str,
    /// The bytes of a slot.
    bytes: usize,
    /// The records on their way at once, and the slots that they share.
    ahead: usize,
    slots: usize,
    /// The captured graph, or a plain launch.
    graph: bool,
    /// Threads of the host that copy large blocks all the while.
    busy: usize,
    /// Large copies on the second stream all the while.
    beside: bool,
    /// Its part of the time.
    share: u32,
}

const fn cell(name: &'static str, bytes: usize, ahead: usize, slots: usize) -> Cell {
    Cell {
        name,
        bytes,
        ahead,
        slots,
        graph: true,
        busy: 0,
        beside: false,
        share: 10,
    }
}

const CELLS: [Cell; 7] = [
    Cell {
        share: 40,
        ..cell("a graph, one record, 4 KiB", 4 << 10, 1, 1)
    },
    cell("a graph, three records over one slot, 4 KiB", 4 << 10, 3, 1),
    Cell {
        busy: 8,
        ..cell("a graph, one record, 32 KiB, the host busy", 32 << 10, 1, 1)
    },
    Cell {
        busy: 8,
        ..cell(
            "a graph, one record, 256 KiB, the host busy",
            256 << 10,
            1,
            1,
        )
    },
    Cell {
        graph: false,
        ..cell("a plain launch, one record, 4 KiB", 4 << 10, 1, 1)
    },
    Cell {
        beside: true,
        ..cell(
            "a graph, one record, 4 KiB, large copies on the second stream",
            4 << 10,
            1,
            1,
        )
    },
    Cell {
        busy: 8,
        beside: true,
        ..cell(
            "a graph, three records over two slots, 32 KiB, both",
            32 << 10,
            3,
            2,
        )
    },
];

/// A planted fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plant {
    /// The last row's token is that of the record before.
    LastRow,
    /// The slot is filled for the next record while its copy is on its way.
    Filled,
    /// The lookup runs on the other stream and waits for nothing.
    NoWait,
}

/// A record on its way.
struct Sent {
    r: u64,
    /// The place in the block where its tokens begin.
    first: usize,
    /// The slot of its read-back, and that copy's event.
    down: usize,
    back: Ticket,
}

/// What was seen of one cell or planted fault.
#[derive(Default)]
struct Seen {
    records: u64,
    rows: u64,
    wrong: Vec<(u64, usize, Wrong)>,
}

/// A GPU with its table, block and slots.
struct Card<V: VendorDriver> {
    dev: Gpu<V>,
    id: KernelHandle,
    cuda: bool,
    tokens: u64,
    table: u64,
    out: u64,
    err: u64,
    far: [u64; 2],
    side: HostSlot,
    /// The copy on the second stream that runs now.
    beside: Option<Ticket>,
    down: Vec<HostSlot>,
    graphs: Vec<GraphHandle>,
}

/// The records of one cell on one GPU.
struct Lane {
    stage: Vec<HostSlot>,
    /// The upload of each slot that was not seen to end yet.
    up: Vec<Option<Ticket>>,
    sent: VecDeque<Sent>,
    /// The lookup of the first tokens of the block and that of its last ones: the place, the call,
    /// its graph.
    look: Vec<(usize, Packed, GraphHandle)>,
    got: Vec<u8>,
}

impl<V: VendorDriver> Card<V> {
    fn on(mut dev: Gpu<V>, cuda: bool, k: &KernelFile, table: &[u8]) -> Result<Card<V>, String> {
        let id = load_norm(&mut dev, k)?;
        let mut alloc = |n: usize| dev.alloc(n).map_err(|e| vendor("alloc", e.code()));
        let (tokens, to, out, err) = (
            alloc(256 << 10)?,
            alloc(table.len())?,
            alloc(ROWS * ROW)?,
            alloc(4096)?,
        );
        let far = [alloc(FAR)?, alloc(FAR)?];
        let mut slot = |n: usize| {
            dev.alloc_host(n)
                .map_err(|e| vendor("alloc_host", e.code()))
        };
        let side = slot(FAR)?;
        let down = (0..3)
            .map(|_| slot(ROWS * ROW))
            .collect::<Result<Vec<_>, _>>()?;
        let mut c = Card {
            dev,
            id,
            cuda,
            tokens,
            table: to,
            out,
            err,
            far,
            side,
            beside: None,
            down,
            graphs: Vec::new(),
        };
        c.put(to, table)?;
        c.put(err, &[0; 4096])?;
        c.put(tokens, &block(0, 256 << 10))?;
        Ok(c)
    }

    fn done(&mut self, t: Ticket) -> Result<(), String> {
        self.dev.wait(&t).map_err(|e| vendor("a wait", e.code()))?;
        self.dev
            .recycle(t)
            .map_err(|_| "a ticket of another device".to_string())
    }

    /// A copy with its event.
    fn copy(
        &mut self,
        stream: u32,
        to: coral_backend_gpu::device::RawAddr,
        from: coral_backend_gpu::device::RawAddr,
        n: usize,
    ) -> Result<Ticket, String> {
        let t = self
            .dev
            .copy(stream, &[(to, from, n)], true)
            .map_err(|f| vendor("a copy", f.err.code()))?;
        t.ok_or_else(|| "a copy gave no ticket".to_string())
    }

    /// Bytes to the GPU, waited for.
    fn put(&mut self, at: u64, bytes: &[u8]) -> Result<(), String> {
        for (i, part) in bytes.chunks(FAR).enumerate() {
            self.dev
                .write_host(&self.side, 0, part)
                .map_err(|e| vendor("write_host", e.code()))?;
            let t = self.copy(
                0,
                Device(at + (i * FAR) as u64),
                MappedHost(self.side.addr()),
                part.len(),
            )?;
            self.done(t)?;
        }
        Ok(())
    }

    /// `n` bytes from the GPU by a copy of their own, waited for.
    fn get(&mut self, at: u64, n: usize) -> Result<Vec<u8>, String> {
        let t = self.copy(0, MappedHost(self.side.addr()), Device(at), n)?;
        self.done(t)?;
        let mut v = vec![0; n];
        self.dev
            .read_host(&self.side, 0, &mut v)
            .map_err(|e| vendor("read_host", e.code()))?;
        Ok(v)
    }

    /// The slots and calls for `c`.
    fn lane(&mut self, c: &Cell) -> Result<Lane, String> {
        let slot = |_| {
            self.dev
                .alloc_host(c.bytes)
                .map_err(|e| vendor("alloc_host", e.code()))
        };
        let stage = (0..c.slots).map(slot).collect::<Result<Vec<_>, _>>()?;
        let mut look = Vec::new();
        for first in [0, c.bytes / 4 - ROWS] {
            let row = if self.cuda {
                coral_kernel_h100::contracts::rows::embed::embed::variant(0, ParamIxWire(0), ROWS)?
                    .contract()?
            } else {
                coral_kernel_mi210::contracts::rows::embed::embed::variant(0, ParamIxWire(0), ROWS)?
                    .contract()?
            };
            let at = [
                self.tokens + 4 * first as u64,
                self.table,
                self.out,
                self.err,
            ];
            let (slots, grid) =
                launch_words(row, launch_digest(self.cuda, ENTRY)?, ROWS as u64, &at)?;
            let sizes = self.dev.kernel_sizes(self.id).ok_or("no parameter sizes")?;
            let args = kernel_args(&slots, &sizes).map_err(|e| format!("pack: {e:?}"))?;
            let call = [CaptureCall::Kernel {
                id: self.id,
                args: &args,
                grid,
            }];
            let (graph, _) = self
                .dev
                .capture(&call)
                .map_err(|e| format!("capture: {e:?}"))?;
            self.graphs.push(graph);
            look.push((first, Packed { args, grid }, graph));
        }
        let up = (0..c.slots).map(|_| None).collect();
        Ok(Lane {
            stage,
            up,
            sent: VecDeque::new(),
            look,
            got: vec![0; ROWS * ROW],
        })
    }

    /// Slow work on stream 0 that no token depends on.
    fn slow(&mut self) -> Result<(), String> {
        for _ in 0..8 {
            let pair = (Device(self.far[1]), Device(self.far[0]), FAR);
            self.dev
                .copy(0, &[pair], false)
                .map_err(|f| vendor("slow work", f.err.code()))?;
        }
        Ok(())
    }

    /// Record `r` handed over.
    fn send(&mut self, c: &Cell, l: &mut Lane, r: u64, plant: Option<Plant>) -> Result<(), String> {
        let n = r as usize;
        let (k, down) = (n % c.slots, n % c.ahead);
        let (first, call, graph) = &l.look[n / 7 % 2];
        if let Some(t) = l.up[k].take() {
            self.done(t)?;
        }
        let mut bytes = block(r, c.bytes);
        if plant == Some(Plant::LastRow) {
            let at = first + ROWS - 1;
            bytes[4 * at..4 * at + 4].copy_from_slice(&token(r - 1, at).to_le_bytes());
        }
        if plant.is_some_and(|p| p != Plant::LastRow) {
            self.slow()?;
        }
        let fill = |dev: &mut Gpu<V>, b: &[u8]| {
            dev.write_host(&l.stage[k], 0, b)
                .map_err(|e| vendor("write_host", e.code()))
        };
        fill(&mut self.dev, &bytes)?;
        l.up[k] = Some(self.copy(
            0,
            Device(self.tokens),
            MappedHost(l.stage[k].addr()),
            c.bytes,
        )?);
        if plant == Some(Plant::Filled) {
            fill(&mut self.dev, &block(r + 1, c.bytes))?;
        }
        let stream = u32::from(plant == Some(Plant::NoWait));
        if c.graph && stream == 0 {
            self.dev
                .replay(*graph, false)
                .map_err(|f| vendor("a replay", f.err.code()))?;
        } else {
            let one = [(self.id, &call.args, call.grid)];
            self.dev
                .launch_op(stream, &one, false)
                .map_err(|f| vendor("a launch", f.err.code()))?;
        }
        let back = self.copy(
            stream,
            MappedHost(self.down[down].addr()),
            Device(self.out),
            ROWS * ROW,
        )?;
        l.sent.push_back(Sent {
            r,
            first: *first,
            down,
            back,
        });
        if c.beside {
            self.keep_copying()?;
        }
        Ok(())
    }

    /// One large copy on the second stream at any time, out and in by turns.
    fn keep_copying(&mut self) -> Result<(), String> {
        if let Some(t) = self.beside.take() {
            if !self
                .dev
                .query(&t)
                .map_err(|e| vendor("a query", e.code()))?
            {
                self.beside = Some(t);
                return Ok(());
            }
            self.dev
                .recycle(t)
                .map_err(|_| "a ticket of another device")?;
        }
        self.far.swap(0, 1);
        let (host, gpu) = (MappedHost(self.side.addr()), Device(self.far[0]));
        let (to, from) = if self.far[0] < self.far[1] {
            (host, gpu)
        } else {
            (gpu, host)
        };
        self.beside = Some(self.copy(1, to, from, FAR)?);
        Ok(())
    }

    /// The oldest record seen to its end and compared.
    fn check(&mut self, l: &mut Lane, table: &[u8], seen: &mut Seen) -> Result<(), String> {
        let Some(s) = l.sent.pop_front() else {
            return Ok(());
        };
        self.done(s.back)?;
        self.dev
            .read_host(&self.down[s.down], 0, &mut l.got)
            .map_err(|e| vendor("read_host", e.code()))?;
        (seen.records, seen.rows) = (seen.records + 1, seen.rows + ROWS as u64);
        for (i, got) in l.got.chunks_exact(ROW).enumerate() {
            if let Some(w) = named(table, got, s.r, s.first, i) {
                seen.wrong.push((s.r, i, w));
            }
        }
        Ok(())
    }

    /// The rest of the records, and every upload's end.
    fn finish(&mut self, l: &mut Lane, table: &[u8], seen: &mut Seen) -> Result<(), String> {
        while !l.sent.is_empty() {
            self.check(l, table, seen)?;
        }
        for k in 0..l.up.len() {
            if let Some(t) = l.up[k].take() {
                self.done(t)?;
            }
        }
        if let Some(t) = self.beside.take() {
            self.done(t)?;
        }
        Ok(())
    }

    /// Where a wrong token of the last record `r` came in, asked of the GPU by copies of their own:
    /// its block, what the lookup wrote, or neither.
    fn where_wrong(
        &mut self,
        table: &[u8],
        r: u64,
        first: usize,
        i: usize,
    ) -> Result<&'static str, String> {
        // Its copies go through the slot of the copy beside.
        if let Some(t) = self.beside.take() {
            self.done(t)?;
        }
        let there = self.get(self.tokens + 4 * (first + i) as u64, 4)?;
        let row = self.get(self.out + (i * ROW) as u64, ROW)?;
        Ok(
            match (
                there == token(r, first + i).to_le_bytes(),
                named(table, &row, r, first, i),
            ) {
                (false, _) => "the GPU's block has the wrong word: the upload",
                (true, Some(_)) => {
                    "the GPU's block has the right word and the lookup read another: the read"
                }
                (true, None) => "the GPU has it right: the way back to the host",
            },
        )
    }

    fn close(mut self) -> Result<(), String> {
        let bits = self.get(self.err, 4)?;
        self.dev.drain().map_err(|e| vendor("a drain", e.code()))?;
        for g in std::mem::take(&mut self.graphs) {
            self.dev
                .destroy_graph(g)
                .map_err(|e| vendor("destroy_graph", e.code()))?;
        }
        if bits == [0; 4] {
            Ok(())
        } else {
            Err(format!(
                "the lookup met a word outside its vocabulary: {bits:?}"
            ))
        }
    }
}

/// Threads that copy large blocks until this is dropped.
struct Busy(Arc<AtomicBool>, Vec<std::thread::JoinHandle<()>>);

impl Busy {
    fn new(n: usize) -> Busy {
        let stop = Arc::new(AtomicBool::new(false));
        let one = |i: usize| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let (from, mut to) = (vec![i as u8; 64 << 20], vec![0u8; 64 << 20]);
                while !stop.load(Ordering::Relaxed) {
                    to.copy_from_slice(&from);
                    std::hint::black_box(&to);
                }
            })
        };
        let all = (0..n).map(one).collect();
        Busy(stop, all)
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
        for t in self.1.drain(..) {
            drop(t.join());
        }
    }
}

/// The records of one cell for `long`, or `most` of them, on every GPU.
fn run_cell<V: VendorDriver>(
    cards: &mut [Card<V>],
    table: &[u8],
    c: &Cell,
    (long, most): (Duration, u64),
    r: &mut u64,
) -> Result<Seen, String> {
    let mut lanes = cards
        .iter_mut()
        .map(|g| g.lane(c))
        .collect::<Result<Vec<_>, _>>()?;
    let busy = Busy::new(c.busy);
    let (start, mut seen, mut n) = (Instant::now(), Seen::default(), 0);
    while n < most && (n % 64 != 0 || start.elapsed() < long) && seen.wrong.len() < 64 {
        (*r, n) = (*r + 1, n + 1);
        for (g, l) in cards.iter_mut().zip(&mut lanes) {
            if l.sent.len() == c.ahead {
                g.check(l, table, &mut seen)?;
            }
            g.send(c, l, *r, None)?;
        }
        if c.ahead == 1 {
            for (d, (g, l)) in cards.iter_mut().zip(&mut lanes).enumerate() {
                let (was, first) = (seen.wrong.len(), l.sent.front().map_or(0, |s| s.first));
                g.check(l, table, &mut seen)?;
                for &(r, i, w) in seen.wrong.get(was..).unwrap_or_default() {
                    println!(
                        "WRONG GPU {d} record {r} row {i} of {ROWS}: {w:?}; {}",
                        g.where_wrong(table, r, first, i)?
                    );
                }
            }
        }
    }
    for (g, l) in cards.iter_mut().zip(&mut lanes) {
        g.finish(l, table, &mut seen)?;
    }
    let took = start.elapsed();
    drop(busy);
    let count = |f: fn(&Wrong) -> bool| seen.wrong.iter().filter(|(_, _, w)| f(w)).count();
    println!(
        "cell {} | records {} | words {} | wrong {} | old {} | another row's {} | in the last row {} | {:.1} us a record | {:.1} s",
        c.name,
        seen.records,
        seen.rows,
        seen.wrong.len(),
        count(|w| matches!(w, Wrong::Old(_))),
        count(|w| matches!(w, Wrong::Row(_))),
        seen.wrong.iter().filter(|x| x.1 == ROWS - 1).count(),
        took.as_secs_f64() * 1e6 / n.max(1) as f64,
        took.as_secs_f64(),
    );
    if c.ahead > 1 {
        seen.wrong
            .iter()
            .for_each(|(r, i, w)| println!("WRONG record {r} row {i} of {ROWS}: {w:?}"));
    }
    Ok(seen)
}

/// `PLANTED` records with the fault `p`: how many of them were seen as what they are.
fn planted<V: VendorDriver>(
    g: &mut Card<V>,
    table: &[u8],
    p: Plant,
    r: &mut u64,
) -> Result<u64, String> {
    let c = &CELLS[0];
    let mut l = g.lane(c)?;
    let mut caught = 0;
    for _ in 0..PLANTED {
        // The record before is a right one, so the tokens that a late lookup finds are known.
        let mut right = Seen::default();
        *r += 1;
        g.send(c, &mut l, *r, None)?;
        g.check(&mut l, table, &mut right)?;
        if !right.wrong.is_empty() {
            return Err(format!(
                "a right record beside the planted ones has {:?}",
                right.wrong
            ));
        }
        *r += 1;
        let mut seen = Seen::default();
        g.send(c, &mut l, *r, Some(p))?;
        g.finish(&mut l, table, &mut seen)?;
        let what: Vec<_> = seen.wrong.iter().map(|(_, i, w)| (*i, *w)).collect();
        caught += u64::from(match p {
            Plant::LastRow => what == [(ROWS - 1, Wrong::Old(1))],
            Plant::Filled => what.iter().any(|x| x.1 == Wrong::Next),
            Plant::NoWait => what.iter().any(|x| x.1 == Wrong::Old(1)),
        });
    }
    println!("planted {p:?}: seen in {caught} of {PLANTED} records");
    Ok(caught)
}

/// Every planted fault, then every cell for its part of `seconds`. `most`: the records of a cell at
/// the most.
fn probe<V: VendorDriver>(
    devs: Vec<Gpu<V>>,
    k: &KernelFile,
    cuda: bool,
    (seconds, most): (u64, u64),
) -> Result<bool, String> {
    let table: Vec<u8> = (0..TABLE as u32).flat_map(table_row).collect();
    let mut cards = devs
        .into_iter()
        .map(|d| Card::on(d, cuda, k, &table))
        .collect::<Result<Vec<_>, _>>()?;
    println!(
        "{} GPU(s): {:?}",
        cards.len(),
        cards
            .iter()
            .map(|c| c.dev.device_name())
            .collect::<Vec<_>>()
    );
    let (mut r, mut all) = (64, true);
    for p in [Plant::LastRow, Plant::Filled, Plant::NoWait] {
        for g in &mut cards {
            all &= planted(g, &table, p, &mut r)? > 0;
        }
    }
    let shares: u32 = CELLS.iter().map(|c| c.share).sum();
    let (mut records, mut tokens, mut wrong) = (0, 0, 0);
    for c in &CELLS {
        let long = Duration::from_secs(seconds) * c.share / shares;
        let s = run_cell(&mut cards, &table, c, (long, most), &mut r)?;
        (records, tokens, wrong) = (records + s.records, tokens + s.rows, wrong + s.wrong.len());
    }
    cards.into_iter().try_for_each(Card::close)?;
    println!(
        "TOTAL records {records} | words {tokens} | wrong {wrong} | {}",
        if all {
            "every planted fault seen"
        } else {
            "A PLANTED FAULT WAS NOT SEEN"
        }
    );
    Ok(all && wrong == 0)
}

/// The command line.
#[derive(Debug)]
struct Opts {
    cuda: bool,
    dry: bool,
    seconds: u64,
    gpus: i32,
    commit: String,
    paths: [Option<PathBuf>; 3],
}

const PATHS: [&str; 3] = ["--repo", "--objects", "--root"];

fn parse(args: impl IntoIterator<Item = String>) -> Result<Opts, String> {
    let mut o = Opts {
        cuda: false,
        dry: false,
        seconds: 300,
        gpus: 1,
        commit: String::new(),
        paths: [None, None, None],
    };
    let (mut vendor, mut args) = (None, args.into_iter());
    while let Some(a) = args.next() {
        if a == "--dry-run" {
            o.dry = true;
            continue;
        }
        let v = args.next().ok_or(format!("{a} has no value"))?;
        let number = || {
            v.parse::<u32>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or(format!("{a} takes a positive number"))
        };
        match a.as_str() {
            "--vendor" => {
                vendor = [("hip", false), ("cuda", true)]
                    .into_iter()
                    .find(|x| x.0 == v)
                    .map(|x| x.1)
            }
            "--seconds" => o.seconds = number()?.into(),
            "--gpus" => o.gpus = number()?.cast_signed(),
            "--commit" if v.len() == 40 && v.bytes().all(|b| b.is_ascii_hexdigit()) => o.commit = v,
            _ => match PATHS.iter().position(|p| *p == a) {
                Some(i) => o.paths[i] = Some(PathBuf::from(v)),
                None => return Err(format!("{a} {v}: unknown")),
            },
        }
    }
    o.cuda = vendor.ok_or("--vendor hip or cuda")?;
    if o.commit.is_empty() || o.paths.iter().any(Option::is_none) {
        return Err("--commit (forty hex digits), --repo, --objects and --root are needed".into());
    }
    Ok(o)
}

fn run(o: &Opts) -> Result<bool, String> {
    let [Some(repo), Some(objects), Some(root)] = &o.paths else {
        return Err("a path is missing".into());
    };
    let k = kernel_of(o.cuda, repo, objects, ENTRY, "h100/kernels/sm90-qwen")?;
    let closure = runtime_files(o.cuda, repo, root)?;
    println!("commit {}, {} s", o.commit, o.seconds);
    if o.dry {
        println!("DRY RUN OK");
        return Ok(true);
    }
    let refused = |e| format!("the runtime's files: {e:?}");
    let long = (o.seconds, u64::MAX);
    if o.cuda {
        let drivers = &coral_device_h100::pins::DRIVERS;
        coral_backend_cuda::vendor::open_cuda_files(&closure, drivers).map_err(refused)?;
        let open = |i| {
            coral_backend_cuda::vendor::open_device(
                i,
                &closure,
                drivers,
                coral_device_h100::pins::MOST_COPIES,
            )
            .map_err(|e| format!("GPU {i}: {e:?}"))
        };
        return probe(
            (0..o.gpus).map(open).collect::<Result<Vec<_>, _>>()?,
            &k,
            true,
            long,
        );
    }
    open_rocm_files(&closure).map_err(refused)?;
    let open = |i| {
        coral_backend_hip::vendor::open_device(i, &closure, coral_device_mi210::pins::MOST_COPIES)
            .map_err(|e| format!("GPU {i}: {e:?}"))
    };
    probe(
        (0..o.gpus).map(open).collect::<Result<Vec<_>, _>>()?,
        &k,
        false,
        long,
    )
}

fn main() {
    let o = parse(std::env::args().skip(1)).unwrap_or_else(|e| {
        eprintln!("word_probe: {e}");
        std::process::exit(2)
    });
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
        Ok(true) => 0,
        Ok(false) => 1,
        Err(e) => {
            println!("ERROR: {e}");
            2
        }
    };
    println!("RESULT {}", ["PASS", "FAIL", "FAIL"][code]);
    std::process::exit(code as i32);
}

#[cfg(test)]
mod tests;
