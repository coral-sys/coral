//! **Statement 9: bytes that the GPU stored into a slot of pinned, mapped host memory, whose copy
//! the host saw end, are the bytes that a later copy from the same slot to the same GPU reads**,
//! with no host access between. On either vendor from this one source, through [`Gpu`]'s `copy`,
//! `wait`, `query` and `recycle`, as the server copies; no kernel runs.
//!
//! A round, for one size and one kept slot:
//! 1. the slot holds other bytes, which an upload has read before: in every other round the host
//!    writes them anew and uploads them, in the rest they are what the round before stored and
//!    uploaded;
//! 2. new bytes on the GPU (a range of a pool of random bytes, another one than the round before's)
//!    are read back into the slot, and the host sees the event end, by the host's wait or by asking
//!    until it is done;
//! 3. the slot is uploaded into another buffer, on the readback's stream or on the other one, and
//!    waited for;
//! 4. that buffer comes back by a second slot, and the host compares every byte.
//!
//! Controls, each caught only by the name of its own fault: `another-slot` (step 3 uploads another
//! slot), and `no-wait` (the readback queued behind a long one, the upload on the other stream with
//! no wait between: the slot's bytes of before go up). If no run of `no-wait` brings all the bytes
//! of before, the control is planted by hand in the compared data, and its line says so.
//!
//! The first wrong byte stops the run: its round, offset and both values are printed, the slot is
//! read by the host and the buffer once more, so that the wrong step is known, and the bytes are
//! kept in files `stored-again-*.bin` of the working directory.
//!
//! `event_probe --stored-again --vendor <hip|cuda> --repo R --root <the vendor's runtime files>
//! --commit C [--share N] [--dry-run]`: `--share N` runs one N-th of the rounds. Statement 10
//! (`--beside`, `beside.rs`) takes the same words and `--objects`.
use super::common::{norm_file, runtime_files, vendor, Outcome};
use coral_backend_gpu::device::RawAddr::{Device, MappedHost};
use coral_backend_gpu::device::{Gpu, HostSlot, RawAddr, Ticket};
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::backend::VendorDriver;
use std::path::PathBuf;
use std::time::Instant;

/// What is copied, its bytes and its rounds. The sizes are Qwen3.6 FP8's on one GPU
/// (`std/models/configs/qwen36_35b_a3b_fp8.config.json`); a slot of a kept page or state holds one
/// layer's piece.
const SIZES: [(&str, usize, u32); 5] = [
    // 64 positions, keys and values of 2 heads of 256, bf16
    ("a page of one layer", 64 * 2 * (2 * 256) * 2, 10_000),
    // the last 3 inputs of 8,192 channels, bf16
    ("a convolution state of one layer", 3 * 8192 * 2, 2_000),
    // 32 heads of 128 x 128, f32
    ("a recurrent state of one layer", 32 * 128 * 128 * 4, 8_000),
    (
        "the states of all 30 recurrent layers",
        30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2),
        400,
    ),
    // the longest weight, whose staging slot is the largest that the server makes: a row of 2,048
    // bf16 a word
    ("the table of words", 248_320 * 2048 * 2, 8),
];
/// The long readback that `no-wait` queues in front.
const AHEAD: usize = 64 << 20;
/// The pool of new bytes: the largest size and room to start elsewhere in each round.
const POOL: usize = SIZES[4].1 + AHEAD;
/// The runs of each control for each size; a size over [`AHEAD`] bytes has 2.
const CONTROLS: u32 = 20;

/// The command line of the statement.
#[derive(Debug, PartialEq, Eq)]
pub struct Opts {
    /// Statement 10, with the folder of its kernel's object.
    pub beside: Option<PathBuf>,
    pub cuda: bool,
    pub repo: PathBuf,
    pub root: PathBuf,
    pub commit: String,
    pub share: u32,
    pub dry: bool,
}

/// The options of `args`, which follow `--stored-again` or, for statement 10, `--beside`.
pub fn parse(beside: bool, args: impl IntoIterator<Item = String>) -> Result<Opts, String> {
    let mut objects = None;
    let (mut cuda, mut repo, mut root, mut commit, mut share, mut dry) =
        (None, None, None, None, 1, false);
    let mut args = args.into_iter();
    while let Some(a) = args.next() {
        if a == "--dry-run" {
            dry = true;
            continue;
        }
        let v = args.next().ok_or_else(|| format!("{a} takes a value"))?;
        match a.as_str() {
            "--vendor" => {
                cuda = Some(match v.as_str() {
                    "hip" => false,
                    "cuda" => true,
                    _ => return Err(format!("--vendor {v}: hip or cuda")),
                })
            }
            "--repo" => repo = Some(PathBuf::from(v)),
            "--root" => root = Some(PathBuf::from(v)),
            "--objects" if beside => objects = Some(PathBuf::from(v)),
            "--commit"
                if v.len() == 40 && v.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) =>
            {
                commit = Some(v)
            }
            "--share" => {
                share = v
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--share takes a positive number")?
            }
            _ => return Err(format!("unknown argument {a} {v}")),
        }
    }
    Ok(Opts {
        beside: if beside {
            Some(objects.ok_or("--objects is needed")?)
        } else {
            None
        },
        cuda: cuda.ok_or("--vendor is needed")?,
        repo: repo.ok_or("--repo is needed")?,
        root: root.ok_or("--root is needed")?,
        commit: commit.ok_or("--commit (forty lowercase hex digits) is needed")?,
        share,
        dry,
    })
}

/// What the compared bytes are.
#[derive(Debug, PartialEq, Eq)]
pub enum Got {
    /// The bytes that the GPU stored into the slot in this round.
    Stored,
    /// All of them the bytes that the slot held before.
    Before,
    /// All of them the other slot's bytes.
    Another,
    /// Neither: the first wrong byte, its value and the right one, and how many are wrong.
    Wrong {
        at: usize,
        got: u8,
        want: u8,
        count: usize,
    },
}

/// `got` judged against this round's bytes `want`, the bytes `before` and the other slot's `other`.
pub fn judge(got: &[u8], want: &[u8], before: &[u8], other: &[u8]) -> Got {
    assert!(
        got.len() == want.len() && want != before && want != other,
        "a round that could not fail"
    );
    if got == want {
        Got::Stored
    } else if got == before {
        Got::Before
    } else if got == other {
        Got::Another
    } else {
        let at = got.iter().zip(want).take_while(|(a, b)| a == b).count();
        let count = got.iter().zip(want).filter(|(a, b)| a != b).count();
        Got::Wrong {
            at,
            got: got[at],
            want: want[at],
            count,
        }
    }
}

/// Random bytes (xorshift64*).
pub struct Rng(pub u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0; n];
        for c in v.chunks_mut(8) {
            c.copy_from_slice(&self.next().to_le_bytes()[..c.len()]);
        }
        v
    }
    /// The start of a range of `n` of `pool` bytes, on a multiple of 256 as every buffer, and not
    /// `last`.
    pub fn start(&mut self, pool: usize, n: usize, last: usize) -> usize {
        let places = (pool - n) as u64 / 256;
        let at = (self.next() % places) as usize * 256;
        if at == last {
            (at + 256) % (places as usize * 256)
        } else {
            at
        }
    }
}

/// The GPU, the pool of new bytes on it and in the host's own memory, and the slot of the long
/// readback.
pub struct Rig<V: VendorDriver> {
    pub dev: Gpu<V>,
    pub pool: u64,
    pub bytes: Vec<u8>,
    ahead: HostSlot,
    pub rng: Rng,
}

/// One size's memory.
struct Place {
    n: usize,
    /// The slot under test, the other slot, and the slot by which the host sees the result.
    kept: HostSlot,
    other: HostSlot,
    seen: HostSlot,
    /// The other slot's bytes, which the host wrote.
    other_bytes: Vec<u8>,
    /// Where the upload of the older bytes goes, and where the upload under test goes.
    old_to: u64,
    to: u64,
}

impl<V: VendorDriver> Rig<V> {
    /// The rig on an open GPU: its pool of `size` bytes uploaded and checked there by a read-back.
    pub fn on(mut dev: Gpu<V>, size: usize) -> Result<Self, String> {
        let mut rng = Rng(0x5eed_e7e7);
        let bytes = rng.bytes(size);
        let pool = dev
            .alloc(size)
            .map_err(|e| vendor("alloc the pool", e.code()))?;
        let ahead = dev
            .alloc_host(AHEAD)
            .map_err(|e| vendor("alloc_host", e.code()))?;
        let mut r = Rig {
            dev,
            pool,
            bytes,
            ahead,
            rng,
        };
        let up = r.slot(AHEAD)?;
        let mut back = vec![0; AHEAD];
        for at in (0..size).step_by(AHEAD) {
            let n = AHEAD.min(size - at);
            r.dev
                .write_host(&up, 0, &r.bytes[at..at + n])
                .map_err(|e| vendor("write_host", e.code()))?;
            r.moved(0, Device(pool + at as u64), MappedHost(up.addr()), n)?;
            r.moved(0, MappedHost(r.ahead.addr()), Device(pool + at as u64), n)?;
            r.dev
                .read_host(&r.ahead, 0, &mut back[..n])
                .map_err(|e| vendor("read_host", e.code()))?;
            if back[..n] != r.bytes[at..at + n] {
                return Err(format!(
                    "the pool's bytes from {at} on did not reach the GPU"
                ));
            }
        }
        Ok(r)
    }

    pub fn slot(&mut self, n: usize) -> Result<HostSlot, String> {
        self.dev
            .alloc_host(n)
            .map_err(|e| vendor("alloc_host", e.code()))
    }

    pub fn send_copy(
        &mut self,
        stream: u32,
        dst: RawAddr,
        src: RawAddr,
        n: usize,
    ) -> Result<Ticket, String> {
        let t = self
            .dev
            .copy(stream, &[(dst, src, n)], true)
            .map_err(|f| vendor("copy", f.err.code()))?;
        t.ok_or_else(|| "a copy gave no ticket".into())
    }

    /// The host sees `t` end: by the vendor's wait, or by asking until it is done (`ask`), the
    /// server's two ways.
    pub fn ended(&mut self, t: Ticket, ask: bool) -> Result<(), String> {
        if ask {
            while !self.dev.query(&t).map_err(|e| vendor("query", e.code()))? {}
        } else {
            self.dev.wait(&t).map_err(|e| vendor("wait", e.code()))?;
        }
        self.dev
            .recycle(t)
            .map_err(|_| "recycle: a ticket of another device".into())
    }

    pub fn moved(
        &mut self,
        stream: u32,
        dst: RawAddr,
        src: RawAddr,
        n: usize,
    ) -> Result<(), String> {
        let t = self.send_copy(stream, dst, src, n)?;
        self.ended(t, false)
    }

    fn place(&mut self, n: usize) -> Result<Place, String> {
        let (kept, other, seen) = (self.slot(n)?, self.slot(n)?, self.slot(n)?);
        let mut buffer = || self.dev.alloc(n).map_err(|e| vendor("alloc", e.code()));
        let (old_to, to) = (buffer()?, buffer()?);
        let other_bytes = self.rng.bytes(n);
        self.dev
            .write_host(&other, 0, &other_bytes)
            .map_err(|e| vendor("write_host", e.code()))?;
        Ok(Place {
            n,
            kept,
            other,
            seen,
            other_bytes,
            old_to,
            to,
        })
    }

    /// The host writes `old` into the kept slot, and the GPU reads it once.
    fn older(&mut self, p: &Place, stream: u32, old: &[u8]) -> Result<(), String> {
        self.dev
            .write_host(&p.kept, 0, old)
            .map_err(|e| vendor("write_host", e.code()))?;
        self.moved(stream, Device(p.old_to), MappedHost(p.kept.addr()), p.n)
    }

    /// The bytes of the buffer that the upload under test filled, by the second slot.
    fn result(&mut self, p: &Place, got: &mut [u8]) -> Result<(), String> {
        self.moved(0, MappedHost(p.seen.addr()), Device(p.to), p.n)?;
        self.dev
            .read_host(&p.seen, 0, got)
            .map_err(|e| vendor("read_host", e.code()))
    }

    /// The first wrong round: what the host finds in the slot and in the buffer now, and the bytes
    /// in files.
    fn keep(
        &mut self,
        p: &Place,
        got: &mut [u8],
        want: &[u8],
        before: &[u8],
    ) -> Result<String, String> {
        let file = |name: &str, b: &[u8]| {
            std::fs::write(format!("stored-again-{name}.bin"), b)
                .map_err(|e| format!("keep {name}: {e}"))
        };
        file("got", got)?;
        file("want", want)?;
        file("before", before)?;
        self.result(p, got)?;
        let buffer = judge(got, want, before, &p.other_bytes);
        self.dev
            .read_host(&p.kept, 0, got)
            .map_err(|e| vendor("read_host", e.code()))?;
        file("slot", got)?;
        Ok(format!(
            "the buffer read again: {buffer:?}; the slot as the host reads it: {:?}",
            judge(got, want, before, &p.other_bytes)
        ))
    }
}

/// `rounds` rounds of one size on `p`; the first wrong byte ends them.
fn rounds<V: VendorDriver>(
    r: &mut Rig<V>,
    p: &Place,
    rounds: u32,
    out: &mut Outcome,
) -> Result<(), String> {
    let mut got = vec![0; p.n];
    let mut before = r.rng.bytes(p.n);
    let mut last = usize::MAX;
    r.older(p, 0, &before)?;
    for k in 0..rounds {
        // Which stream copies out, whether the upload goes on the other one, how the end is seen,
        // who wrote the older bytes.
        let (s, across, ask, anew) = (k >> 3 & 1, k >> 2 & 1, k >> 1 & 1 == 1, k & 1 == 1);
        if anew {
            before = r.rng.bytes(p.n);
            r.older(p, s, &before)?;
        }
        let at = r.rng.start(POOL, p.n, last);
        last = at;
        let t = r.send_copy(
            s,
            MappedHost(p.kept.addr()),
            Device(r.pool + at as u64),
            p.n,
        )?;
        r.ended(t, ask)?;
        let t = r.send_copy(s ^ across, Device(p.to), MappedHost(p.kept.addr()), p.n)?;
        r.ended(t, ask)?;
        r.result(p, &mut got)?;
        let want = r.bytes[at..at + p.n].to_vec();
        let j = judge(&got, &want, &before, &p.other_bytes);
        if j != Got::Stored {
            let more = r.keep(p, &mut got, &want, &before)?;
            let how = format!(
                "out on stream {s}, up on stream {}, asked {ask}, written by the host before {anew}",
                s ^ across
            );
            out.plain(Some(format!(
                "WRONG BYTE: {} bytes, round {k}: {j:?}; {how}; {more}",
                p.n
            )));
            return Ok(());
        }
        out.plain(None);
        before = want;
    }
    Ok(())
}

/// How many of the control's runs were caught by the name of the fault, and how many brought
/// something else.
#[derive(Default)]
struct Caught {
    named: u32,
    right: u32,
    mixed: u32,
}

impl Caught {
    fn note(&mut self, got: &Got, name: &Got) {
        match got {
            g if g == name => self.named += 1,
            Got::Stored => self.right += 1,
            _ => self.mixed += 1,
        }
    }
}

/// The two controls on `p`: another slot goes up; the wait is left out.
fn controls<V: VendorDriver>(r: &mut Rig<V>, p: &Place) -> Result<[Caught; 2], String> {
    let mut got = vec![0; p.n];
    let mut c = [Caught::default(), Caught::default()];
    let mut last = usize::MAX;
    for k in 0..CONTROLS.min(if p.n > AHEAD { 2 } else { CONTROLS }) {
        for (i, name) in [Got::Another, Got::Before].iter().enumerate() {
            let before = r.rng.bytes(p.n);
            r.older(p, 0, &before)?;
            let at = r.rng.start(POOL, p.n, last);
            last = at;
            let (s, from) = (k & 1, Device(r.pool + at as u64));
            if i == 0 {
                r.moved(s, MappedHost(p.kept.addr()), from, p.n)?;
                r.moved(s, Device(p.to), MappedHost(p.other.addr()), p.n)?;
            } else {
                let long = r.send_copy(s, MappedHost(r.ahead.addr()), Device(r.pool), AHEAD)?;
                let out = r.send_copy(s, MappedHost(p.kept.addr()), from, p.n)?;
                let up = r.send_copy(s ^ 1, Device(p.to), MappedHost(p.kept.addr()), p.n)?;
                for t in [up, out, long] {
                    r.ended(t, false)?;
                }
            }
            r.result(p, &mut got)?;
            c[i].note(
                &judge(&got, &r.bytes[at..at + p.n], &before, &p.other_bytes),
                name,
            );
        }
    }
    Ok(c)
}

/// The statement on an open GPU: every size's rounds, then its controls. `Ok(true)`: every byte was
/// right and each control was caught by its name at every size.
fn run_on<V: VendorDriver>(dev: Gpu<V>, o: &Opts) -> Result<(Outcome, bool), String> {
    println!("device {:?}", dev.device_name());
    let mut r = Rig::on(dev, POOL)?;
    let (mut out, mut named) = (Outcome::new(), true);
    let (mut compared, start) = (0u64, Instant::now());
    for (what, n, all) in SIZES {
        let (p, t, held) = (r.place(n)?, Instant::now(), out.held);
        rounds(&mut r, &p, all.div_ceil(o.share), &mut out)?;
        let done = out.held - held;
        compared += u64::from(done) * n as u64;
        println!(
            "{what}: {n} bytes, {done} rounds right, {:.1} s",
            t.elapsed().as_secs_f64()
        );
        if out.held != out.runs {
            return Ok((out, false));
        }
        for (c, name) in controls(&mut r, &p)?
            .iter()
            .zip(["another-slot", "no-wait"])
        {
            let runs = c.named + c.right + c.mixed;
            let mut line = format!(
                "control {name}, {n} bytes: caught by its name {} of {runs}, a mixture {}, the right bytes {}",
                c.named, c.mixed, c.right
            );
            let mut caught = c.named;
            if name == "no-wait" && caught == 0 {
                // The GPU was too quick: the bytes of before are put into the compared data by
                // hand.
                let (a, b) = (&r.bytes[..n], &r.bytes[AHEAD..AHEAD + n]);
                caught = u32::from(judge(b, a, b, &p.other_bytes) == Got::Before);
                line.push_str("; PLANTED BY HAND in the compared bytes");
            }
            println!("{line}: {}", if caught > 0 { "CAUGHT" } else { "MISSED" });
            named &= caught > 0;
            (0..runs).for_each(|i| out.control(i < caught));
        }
    }
    r.dev.drain().map_err(|e| vendor("drain", e.code()))?;
    out.note = format!(
        "{compared} bytes compared in {:.1} s",
        start.elapsed().as_secs_f64()
    );
    Ok((out, named))
}

/// The statement asked for, on an open GPU.
fn on_gpu<V: VendorDriver>(
    dev: Gpu<V>,
    o: &Opts,
    norm: Option<&KernelFile>,
) -> Result<(Outcome, bool), String> {
    match norm {
        None => run_on(dev, o),
        #[cfg(coral_event_times)]
        Some(k) => super::beside::run_on(dev, o, k),
        #[cfg(not(coral_event_times))]
        Some(_) => Err(
            "this build has no event times; build it with RUSTFLAGS=\"--cfg coral_event_times\""
                .into(),
        ),
    }
}

/// **The statement, its runtime opened from the vendor's pinned files.** `Ok(None)`: the dry run's
/// files are right.
pub fn run(o: &Opts) -> Result<Option<(Outcome, bool)>, String> {
    let files = runtime_files(o.cuda, &o.repo, &o.root)?;
    let norm = o
        .beside
        .as_ref()
        .map(|objects| norm_file(o.cuda, &o.repo, objects))
        .transpose()?;
    if o.dry {
        return Ok(None);
    }
    let refused = |e| format!("device open: {e:?}");
    if o.cuda {
        let dev = coral_backend_cuda::vendor::open_device(
            0,
            &files,
            &coral_device_h100::pins::DRIVERS,
            coral_device_h100::pins::MOST_COPIES,
        );
        on_gpu(dev.map_err(refused)?, o, norm.as_ref()).map(Some)
    } else {
        let dev = coral_backend_hip::vendor::open_device(
            0,
            &files,
            coral_device_mi210::pins::MOST_COPIES,
        );
        on_gpu(dev.map_err(refused)?, o, norm.as_ref()).map(Some)
    }
}
