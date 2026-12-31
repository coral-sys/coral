//! **Statement 10: copies on stream 1 beside a step that runs on stream 0, on other memory, with no
//! wait of one stream on the other: each side's bytes are right at its own seen end.** On either
//! vendor from this one source. It needs a build with `--cfg coral_event_times` (the backend's call
//! for the time between two events), which no served build has.
//!
//! The step is a run of RMS-norm launches of 4,096 rows each, about 2.5 ms in all: each reads a
//! range of a table of inputs and writes one of two regions. A row's norm depends on that row
//! alone, so one run of the whole table, alone, says what each launch must write. A round:
//! 1. the step is sent; after a time that runs over the whole step (in every eighth round before
//!    the step) three copies are sent on stream 1: a short one, whose event is the start of the
//!    next, a readback of new bytes, an upload of new bytes, in either order;
//! 2. the host sees the readback end and compares its bytes at once, whether the step runs or not;
//!    then the upload's, read back on stream 1;
//! 3. it sees the step end, and compares a part of a region that the step wrote (every hundredth
//!    round both regions whole);
//! 4. the events' times say whether the readback and the upload each ran, start to end, inside the
//!    step.
//!
//! Control `overlap`: the readback reads the region that the running step writes. It counts as seen
//! only where the bytes are a mixture, of no one launch whole; if no run shows one, the control
//! says nothing, and the statement does not pass. The statement does not pass either if fewer than
//! half of the rounds had a whole readback, or a whole upload, inside the step, or if no such copy
//! began in some tenth of the step.
use super::beside_layout::{at, overlap, Overlap, REGION, ROW, ROWS, STARTS, TABLE};
use super::common::{
    first_difference, load_norm, non_finite, packed_norm, vendor, Lcg, Outcome, Packed,
};
use super::stored_again::{Opts, Rig};
use coral_backend_gpu::device::RawAddr::{Device, MappedHost};
use coral_backend_gpu::device::{Gpu, HostSlot, KernelHandle, Ticket};
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::pack::PackedArgs;
use coral_backend_gpu::backend::VendorDriver;
use std::time::Instant;

/// The step's length that the number of launches is chosen for, microseconds.
const STEP_US: f64 = 2500.0;
/// The copies' sizes, in turn: a page and a recurrent state of one layer of Qwen3.6 FP8.
const SIZES: [usize; 2] = [131_072, 2_097_152];
const POOL: usize = 256 << 20;
/// The part of a region compared after each step.
const PART: usize = 4 << 20;
const ROUNDS: u32 = 10_000;
const CONTROLS: u32 = 1000;

/// The host slots and the buffer of the copies of one size.
struct Copies {
    n: usize,
    out: HostSlot,
    into: HostSlot,
    seen: HostSlot,
    to: u64,
    /// Where in the pool the last round's bytes began: out and in.
    last: [usize; 2],
}

/// The step's memory and launches.
struct Bench<V: VendorDriver> {
    r: Rig<V>,
    id: KernelHandle,
    /// The launch of start `i` into region `g`, at `2 * i + g`.
    calls: Vec<Packed>,
    regions: [u64; 2],
    /// What the norm of the whole table is.
    table: Vec<u8>,
    /// The slot by which the host sees a region.
    region: HostSlot,
    launches: usize,
    /// How long a step takes, microseconds.
    long: f64,
}

/// A sent step: the event after its first launch and that after its last, and each launch's start.
struct Step {
    first: Ticket,
    end: Ticket,
    starts: Vec<usize>,
}

impl<V: VendorDriver> Bench<V> {
    fn on(dev: Gpu<V>, o: &Opts, k: &KernelFile) -> Result<Self, String> {
        let mut r = Rig::on(dev, POOL)?;
        let id = load_norm(&mut r.dev, k)?;
        let mut buffer = |n: usize| r.dev.alloc(n).map_err(|e| vendor("alloc", e.code()));
        let (x, w, all) = (buffer(TABLE * ROW)?, buffer(ROW)?, buffer(TABLE * ROW)?);
        let regions = [buffer(REGION)?, buffer(REGION)?];
        let region = r.slot(REGION)?;
        let mut values = Lcg(0x5eed_1010);
        for (to, bytes) in [
            (x, values.bytes(TABLE * ROW / 2, 1.0)),
            (w, values.bytes(ROW / 2, 1.0)),
        ] {
            for (i, part) in bytes.chunks(REGION).enumerate() {
                r.dev
                    .write_host(&region, 0, part)
                    .map_err(|e| vendor("write_host", e.code()))?;
                r.moved(
                    0,
                    Device(to + (i * REGION) as u64),
                    MappedHost(region.addr()),
                    part.len(),
                )?;
            }
        }
        let whole = packed_norm(&mut r.dev, o.cuda, id, TABLE as u64, [x, w, all])?;
        let t = r
            .dev
            .launch(0, id, &whole.args, whole.grid)
            .map_err(|f| vendor("launch", f.err.code()))?;
        r.ended(t, false)?;
        let mut table = vec![0; TABLE * ROW];
        for (i, part) in table.chunks_mut(REGION).enumerate() {
            r.moved(
                0,
                MappedHost(region.addr()),
                Device(all + (i * REGION) as u64),
                part.len(),
            )?;
            r.dev
                .read_host(&region, 0, part)
                .map_err(|e| vendor("read_host", e.code()))?;
        }
        if non_finite(&table) > 0 || table.chunks(ROW).any(|r| r.iter().all(|&b| b == 0)) {
            return Err(
                "the norm of the table, alone, has a value that is not finite or a row of zeros"
                    .into(),
            );
        }
        let mut calls = Vec::new();
        for i in 0..STARTS {
            for g in regions {
                calls.push(packed_norm(
                    &mut r.dev,
                    o.cuda,
                    id,
                    ROWS as u64,
                    [x + at(i) as u64, w, g],
                )?);
            }
        }
        let mut b = Bench {
            r,
            id,
            calls,
            regions,
            table,
            region,
            launches: 20,
            long: 0.0,
        };
        // The number of launches from the time of 20, then the time of a step.
        let twenty = b.alone()?;
        b.launches = 2 * ((STEP_US / twenty * 10.0).ceil().clamp(4.0, 500.0) as usize);
        b.long = b.alone()?;
        Ok(b)
    }

    /// The middle time of 21 steps with no copy beside them; what each leaves is right.
    fn alone(&mut self) -> Result<f64, String> {
        let mut us = Vec::new();
        for _ in 0..21 {
            let s = self.send()?;
            self.r
                .dev
                .wait(&s.end)
                .map_err(|e| vendor("wait", e.code()))?;
            us.push(
                self.r
                    .dev
                    .elapsed(&s.first, &s.end)
                    .map_err(|e| vendor("elapsed", e.code()))?,
            );
            if let Some(f) = self.first_wrong_byte(&s, 0, 0, REGION)? {
                return Err(format!("a step alone: {f}"));
            }
            self.over(s)?;
        }
        us.sort_by(f64::total_cmp);
        Ok(us[us.len() / 2])
    }

    /// Send a step of random starts on stream 0.
    fn send(&mut self) -> Result<Step, String> {
        let starts: Vec<usize> = (0..self.launches)
            .map(|_| self.r.rng.start((STARTS + 1) * 256, 256, usize::MAX) / 256)
            .collect();
        let calls: Vec<(KernelHandle, &PackedArgs, [u32; 3])> = starts
            .iter()
            .enumerate()
            .map(|(j, &i)| &self.calls[2 * i + j % 2])
            .map(|p| (self.id, &p.args, p.grid))
            .collect();
        let mut sent = |calls| match self.r.dev.launch_op(0, calls, true) {
            Ok(t) => t.ok_or_else(|| "a step gave no ticket".to_string()),
            Err(f) => Err(vendor("launch_op", f.err.code())),
        };
        let (first, end) = (sent(&calls[..1])?, sent(&calls[1..])?);
        Ok(Step { first, end, starts })
    }

    fn over(&mut self, s: Step) -> Result<(), String> {
        self.r.ended(s.end, false)?;
        self.r.ended(s.first, false)
    }

    /// The first wrong byte of `n` bytes from `off` on of region `g`, after step `s` ended.
    fn first_wrong_byte(
        &mut self,
        s: &Step,
        g: usize,
        off: usize,
        n: usize,
    ) -> Result<Option<String>, String> {
        self.r.moved(
            0,
            MappedHost(self.region.addr()),
            Device(self.regions[g] + off as u64),
            n,
        )?;
        let mut got = vec![0; n];
        self.r
            .dev
            .read_host(&self.region, 0, &mut got)
            .map_err(|e| vendor("read_host", e.code()))?;
        let from = at(s.starts[self.launches - 2 + g]) + off;
        wrong(
            &format!("the step's region {g} from byte {off}"),
            &got,
            &self.table[from..from + n],
        )
    }

    fn copies(&mut self, n: usize) -> Result<Copies, String> {
        let (out, into, seen) = (self.r.slot(n)?, self.r.slot(n)?, self.r.slot(n)?);
        let to = self.r.dev.alloc(n).map_err(|e| vendor("alloc", e.code()))?;
        Ok(Copies {
            n,
            out,
            into,
            seen,
            to,
            last: [usize::MAX; 2],
        })
    }

    /// Microseconds from `s`'s first launch's end to `t`.
    fn since(&mut self, s: &Step, t: &Ticket) -> Result<f64, String> {
        self.r
            .dev
            .elapsed(&s.first, t)
            .map_err(|e| vendor("elapsed", e.code()))
    }
}

/// `got` against `want`. If they differ, both are kept in files and the first difference is
/// returned.
fn wrong(what: &str, got: &[u8], want: &[u8]) -> Result<Option<String>, String> {
    let Some(d) = first_difference(got, want) else {
        return Ok(None);
    };
    for (name, b) in [("got", got), ("want", want)] {
        std::fs::write(format!("beside-{name}.bin"), b).map_err(|e| format!("keep {name}: {e}"))?;
    }
    Ok(Some(format!("WRONG BYTE: {what}: {d}")))
}

/// What the rounds saw of both streams running at once.
#[derive(Default)]
struct Both {
    /// Rounds whose readback, whose upload, ran from start to end inside the step, by the events'
    /// times.
    inside: [u32; 2],
    /// Rounds where the host had compared the readback's bytes while the step still ran, by the
    /// step's event asked then.
    seen: u32,
    /// Where in the step the copies that ran inside began, by tenths.
    tenths: [u32; 10],
}

/// One round. The first wrong byte, if there is one.
fn round<V: VendorDriver>(
    b: &mut Bench<V>,
    c: &mut Copies,
    k: u32,
    both: &mut Both,
) -> Result<Option<String>, String> {
    let n = c.n;
    let from = [
        b.r.rng.start(POOL, n, c.last[0]),
        b.r.rng.start(POOL, n, c.last[1]),
    ];
    c.last = from;
    b.r.dev
        .write_host(&c.into, 0, &b.r.bytes[from[1]..from[1] + n])
        .map_err(|e| vendor("write_host", e.code()))?;
    // A golden-ratio walk, so that the copies start all over the step, out of phase with the sizes
    // and orders.
    let after = (f64::from(k) * 0.618_033_988_749_895).fract() * b.long;
    let (upload_first, before) = (k >> 1 & 1 == 1, k % 8 == 7);
    let send = |b: &mut Bench<V>| -> Result<[Ticket; 3], String> {
        let short =
            b.r.send_copy(1, MappedHost(c.seen.addr()), Device(b.r.pool), 4096)?;
        let mut one = |up: bool| match up {
            true => b.r.send_copy(1, Device(c.to), MappedHost(c.into.addr()), n),
            false => b.r.send_copy(
                1,
                MappedHost(c.out.addr()),
                Device(b.r.pool + from[0] as u64),
                n,
            ),
        };
        Ok([short, one(upload_first)?, one(!upload_first)?])
    };
    let (step, [short, one, two]) = if before {
        let t = send(b)?;
        (b.send()?, t)
    } else {
        let (start, step) = (Instant::now(), b.send()?);
        while start.elapsed().as_secs_f64() * 1e6 < after {
            std::hint::spin_loop();
        }
        (step, send(b)?)
    };
    let mut got = vec![0; n];
    let back = if upload_first { &two } else { &one };
    if k >> 2 & 1 == 1 {
        while !b.r.dev.query(back).map_err(|e| vendor("query", e.code()))? {}
    } else {
        b.r.dev.wait(back).map_err(|e| vendor("wait", e.code()))?;
    }
    b.r.dev
        .read_host(&c.out, 0, &mut got)
        .map_err(|e| vendor("read_host", e.code()))?;
    let mut bad = wrong("the readback", &got, &b.r.bytes[from[0]..from[0] + n])?;
    both.seen += u32::from(
        !b.r.dev
            .query(&step.end)
            .map_err(|e| vendor("query", e.code()))?,
    );
    b.r.dev.wait(&two).map_err(|e| vendor("wait", e.code()))?;
    if bad.is_none() {
        b.r.moved(1, MappedHost(c.seen.addr()), Device(c.to), n)?;
        b.r.dev
            .read_host(&c.seen, 0, &mut got)
            .map_err(|e| vendor("read_host", e.code()))?;
        bad = wrong("the upload", &got, &b.r.bytes[from[1]..from[1] + n])?;
    }
    b.r.dev
        .wait(&step.end)
        .map_err(|e| vendor("wait", e.code()))?;
    if bad.is_none() && k.is_multiple_of(100) {
        bad = b.first_wrong_byte(&step, 0, 0, REGION)?;
        if bad.is_none() {
            bad = b.first_wrong_byte(&step, 1, 0, REGION)?;
        }
    } else if bad.is_none() {
        let off = b.r.rng.start(REGION + 256, PART, usize::MAX);
        bad = b.first_wrong_byte(&step, k as usize % 2, off, PART)?;
    }
    let long = b.since(&step, &step.end)?;
    let times = [
        b.since(&step, &short)?,
        b.since(&step, &one)?,
        b.since(&step, &two)?,
    ];
    for (i, w) in times.windows(2).enumerate() {
        if w[0] >= 0.0 && w[1] <= long {
            both.inside[usize::from((i == 0) == upload_first)] += 1;
            both.tenths[((w[0] / long * 10.0) as usize).min(9)] += 1;
        }
    }
    for t in [two, one, short] {
        b.r.ended(t, false)?;
    }
    b.over(step)?;
    Ok(bad.map(|f| format!("{f}; {n} bytes, round {k}, sent {after:.0} us into a step of {long:.0} us, copies at {times:.0?}, upload first {upload_first}, copies before the step {before}")))
}

/// The control: runs that brought a mixture, an earlier launch's bytes, the last one's.
fn control<V: VendorDriver>(b: &mut Bench<V>, c: &Copies, runs: u32) -> Result<[u32; 3], String> {
    let (mut seen, mut got) = ([0; 3], vec![0; c.n]);
    let s = b.send()?;
    let mut stood = s.starts[b.launches - 2];
    b.over(s)?;
    for k in 0..runs {
        let off = b.r.rng.start(REGION + 256, c.n, usize::MAX);
        let after = (f64::from(k) * 0.618_033_988_749_895).fract() * b.long;
        let (start, s) = (Instant::now(), b.send()?);
        while start.elapsed().as_secs_f64() * 1e6 < after {
            std::hint::spin_loop();
        }
        b.r.moved(
            1,
            MappedHost(c.out.addr()),
            Device(b.regions[0] + off as u64),
            c.n,
        )?;
        b.r.dev
            .read_host(&c.out, 0, &mut got)
            .map_err(|e| vendor("read_host", e.code()))?;
        let writes: Vec<&[u8]> = std::iter::once(&stood)
            .chain(s.starts.iter().step_by(2))
            .map(|&i| &b.table[at(i) + off..at(i) + off + c.n])
            .collect();
        seen[match overlap(&got, &writes) {
            Overlap::Mixture => 0,
            Overlap::Earlier => 1,
            Overlap::Last => 2,
        }] += 1;
        stood = s.starts[b.launches - 2];
        b.over(s)?;
    }
    Ok(seen)
}

/// The statement on an open GPU. `Ok(true)`: every byte was right, the control was seen, at least
/// half of the rounds had a whole readback, and half a whole upload, inside the step, and such
/// copies began in every tenth of it.
pub fn run_on<V: VendorDriver>(
    dev: Gpu<V>,
    o: &Opts,
    k: &KernelFile,
) -> Result<(Outcome, bool), String> {
    println!("device {:?}", dev.device_name());
    let mut b = Bench::on(dev, o, k)?;
    println!(
        "a step: {} launches of {ROWS} rows, {:.0} us from the first one's end to the last one's",
        b.launches, b.long
    );
    let mut copies = [b.copies(SIZES[0])?, b.copies(SIZES[1])?];
    let (mut out, mut both, start) = (Outcome::new(), Both::default(), Instant::now());
    let rounds = ROUNDS.div_ceil(o.share);
    for k in 0..rounds {
        let bad = round(&mut b, &mut copies[k as usize & 1], k, &mut both)?;
        let stop = bad.is_some();
        out.plain(bad);
        if stop {
            return Ok((out, false));
        }
    }
    let [back, up] = both.inside;
    println!(
        "{} rounds right in {:.1} s; whole inside the step by the events' times: the readback in {back}, the upload in {up}; \
         the readback compared while the step still ran, by its event asked then: {}; where in the step those copies began, by tenths: {:?}",
        out.held, start.elapsed().as_secs_f64(), both.seen, both.tenths
    );
    let enough = back.min(up) >= rounds / 2 && both.tenths.iter().all(|&n| n > 0);
    if !enough {
        println!(
            "TOO FEW rounds had both streams at work at once, or none in some tenth of the step: they show too little"
        );
    }
    let mut seen = 0;
    for c in &copies {
        let [mixed, earlier, last] = control(&mut b, c, CONTROLS.div_ceil(o.share))?;
        println!(
            "control overlap, {} bytes: a mixture in {mixed} of {}, an earlier launch's bytes {earlier}, the last one's {last}: {}",
            c.n, mixed + earlier + last,
            if mixed > 0 { "CAUGHT" } else { "NOT SEEN, it says nothing at this size" }
        );
        seen += mixed;
        (0..mixed + earlier + last).for_each(|i| out.control(i < mixed));
    }
    b.r.dev.drain().map_err(|e| vendor("drain", e.code()))?;
    out.note = format!("both at once: readback {back}, upload {up} of {rounds} rounds");
    Ok((out, enough && seen > 0))
}
