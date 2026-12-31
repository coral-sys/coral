//! The cases that are more than copies between two memories: a load's
//! ring, memory freed and allocated again, and copies in front of a kernel and behind it.
use super::common::{norm_words, non_finite, rows_bytes, Lcg};
use super::gpu::err;
use super::rounds::{Rng, Said, PLANTED};
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::pack::Slot;
use coral_driver_ffi::RawAddr::{Device, MappedHost};
use coral_driver_ffi::{
    DeviceBuffer, DriverRuntime, EventHandle, HostPages, KernelArgs, KernelHandle, MappedHostAlloc,
    PinnedBytes, Ring,
};
use std::collections::HashSet;
use std::ops::DerefMut;
use std::time::{Duration, Instant};

/// Opens the runtime of the one GPU.
pub type Open<'a> = &'a dyn Fn() -> Result<Box<dyn DerefMut<Target = DriverRuntime>>, String>;

/// Where `got` first differs from `want`, and in how many bytes.
fn off(what: &str, got: &[u8], want: &[u8]) -> Option<String> {
    if got == want {
        return None;
    }
    let count = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let at = got.iter().zip(want).position(|(a, b)| a != b)?;
    Some(format!(
        "{what}: {count} of {} bytes wrong, the first at {at}: {:#04x} for {:#04x}",
        want.len(),
        got[at],
        want[at]
    ))
}

impl Said {
    fn round(&mut self, bad: Option<String>) {
        self.rounds += 1;
        if let Some(b) = bad {
            self.wrong += 1;
            self.first
                .get_or_insert(format!("round {}: {b}", self.rounds));
        }
    }
    fn plant(&mut self, name: &str, caught: bool, got: Option<String>) {
        self.planted += 1;
        self.caught += u64::from(caught);
        if !caught {
            println!("  planted {name} was not named: {got:?}");
        }
    }
}

/// `n` bytes at `from` of the GPU, by the slot `by`.
fn home(
    rt: &mut DriverRuntime,
    by: &MappedHostAlloc,
    from: u64,
    n: usize,
) -> Result<Vec<u8>, String> {
    rt.copy_raw(0, MappedHost(by.dev_addr()), Device(from), n)
        .map_err(err("the look"))?;
    rt.stream_sync().map_err(err("the look's wait"))?;
    by.to_vec(0, n).map_err(err("a read of the host's memory"))
}

/// `bytes` to `to` of the GPU, by the slot `by`, and the host's wait.
fn put(
    rt: &mut DriverRuntime,
    by: &mut MappedHostAlloc,
    to: u64,
    bytes: &[u8],
) -> Result<(), String> {
    by.write(0, bytes);
    rt.copy_raw(0, Device(to), MappedHost(by.dev_addr()), bytes.len())
        .map_err(err("an upload"))?;
    rt.stream_sync().map_err(err("the upload's wait"))
}

// ---------------------------------------------------------------- a load's ring

/// **A weight goes up through the load's ring**: 16 pieces of 16 MiB, four threads, as a server's
/// start loads a checkpoint. The lengths are 1 byte to 300 MiB, so the ring goes round. All of the
/// buffer is compared, behind the weight too. Planted: one byte of it written again behind the
/// load.
pub fn weights(rt: &mut DriverRuntime, seed: u64, time: Duration) -> Result<Said, String> {
    const MOST: usize = 300 << 20;
    let (mut rng, mut said) = (Rng(seed), Said::default());
    let pool = rng.bytes(MOST + 4096);
    let buffer = rt.malloc(MOST).map_err(err("a buffer"))?;
    let mut by = rt.host_alloc_mapped(MOST).map_err(err("the slot"))?;
    let mut ring = Ring::new(rt, (16, 16 << 20), 4, 0).map_err(err("the ring"))?;
    let to = buffer.addr();
    let mut want = vec![0; MOST];
    let start = Instant::now();
    let mut plants = 0;
    loop {
        let plain = start.elapsed() < time || said.rounds == 0;
        if !plain && plants == PLANTED {
            break;
        }
        let most = 1 << (10 + rng.below(20));
        let n = (1 + rng.below(most)).min(MOST - 1);
        let new = rng.below(4096);
        let mut pages = HostPages::new(n).map_err(err("the load's buffer"))?;
        pages.fill(&pool[new..new + n]);
        ring.send(rt, 0, to, &mut pages)
            .map_err(err("the ring's send"))?;
        rt.stream_sync().map_err(err("a wait"))?;
        want[..n].copy_from_slice(&pool[new..new + n]);
        let at = rng.below(n);
        if !plain {
            put(rt, &mut by, to + at as u64, &[!want[at]])?;
        }
        let got = home(rt, &by, to, MOST)?;
        let bad = off("the buffer", &got, &want);
        if plain {
            said.copies += n.div_ceil(16 << 20) as u64;
            said.bytes += n as u64;
            said.round(bad);
        } else {
            plants += 1;
            let name = format!("1 of {MOST} bytes wrong, the first at {at}:");
            let caught = bad.as_ref().is_some_and(|b| b.contains(&name));
            said.plant("another byte", caught, bad);
        }
        want.copy_from_slice(&got);
    }
    ring.give_back(&mut rt.idle().map_err(err("a wait"))?);
    Ok(said)
}

// ---------------------------------------------------------------- memory anew

/// **A runtime is opened, its memory used and freed, and the next one opened**, over and over. New
/// buffers have to hold 0 at every byte, though the driver gives the memory that the round before
/// left full of random bytes. In a round one buffer is dropped while a copy from it is queued, and
/// a new one is allocated and filled behind it: both have to hold their own bytes. Planted: one
/// byte put into a new buffer before the look.
pub fn anew(open: Open<'_>, seed: u64, time: Duration) -> Result<(Said, u64), String> {
    const SIZES: [usize; 7] = [
        4096,
        65_536,
        1 << 20,
        3 << 20,
        16 << 20,
        48 << 20,
        100 << 20,
    ];
    let (mut rng, mut said) = (Rng(seed), Said::default());
    let most = SIZES[SIZES.len() - 1] + 4096;
    let pool = rng.bytes(2 * most);
    let (mut places, mut again) = (HashSet::new(), 0);
    let start = Instant::now();
    let mut plants = 0;
    loop {
        let plain = start.elapsed() < time || said.rounds < 2;
        if !plain && plants == PLANTED {
            break;
        }
        let mut rt = open()?;
        let end = rt.teardown();
        let mut by = rt.host_alloc_mapped(most).map_err(err("the slot"))?;
        let mut bad = None;
        let mut buffers: Vec<(DeviceBuffer, usize)> = Vec::new();
        for (i, size) in SIZES.into_iter().enumerate() {
            // Sizes that a round before had, so that the same places come back, and some near them.
            let n = size
                + if rng.below(2) == 0 {
                    0
                } else {
                    rng.below(4096)
                };
            let b = rt.malloc(n).map_err(err("a buffer"))?;
            let at = b.addr();
            again += u64::from(!places.insert(at));
            let hole = rng.below(n);
            if !plain && i == plants as usize {
                put(&mut rt, &mut by, at + hole as u64, &[0x5a])?;
            }
            let got = home(&mut rt, &by, at, n)?;
            let zeros = got.iter().position(|&x| x != 0);
            let wrong =
                zeros.map(|p| format!("a new buffer of {n} bytes holds {:#04x} at {p}", got[p]));
            if !plain && i == plants as usize {
                let name = format!("a new buffer of {n} bytes holds 0x5a at {hole}");
                said.plant("a byte that is not 0", wrong.as_ref() == Some(&name), wrong);
            } else {
                bad = bad.or(wrong);
            }
            let from = rng.below(most);
            put(&mut rt, &mut by, at, &pool[from..from + n])?;
            buffers.push((b, from));
        }
        // `old` goes while a copy from it is queued; `new` is allocated and filled behind that.
        let (kept, _) = buffers.pop().ok_or("no buffer")?;
        let (old, from) = buffers.pop().ok_or("no buffer")?;
        let n = old.len();
        rt.copy_raw(0, Device(kept.addr()), Device(old.addr()), n)
            .map_err(err("a copy on the GPU"))?;
        drop(old);
        let new = rt.malloc(n).map_err(err("a buffer behind a dropped one"))?;
        let other = rng.below(most);
        put(&mut rt, &mut by, new.addr(), &pool[other..other + n])?;
        let of_old = home(&mut rt, &by, kept.addr(), n)?;
        let of_new = home(&mut rt, &by, new.addr(), n)?;
        bad = bad
            .or(off(
                "a copy from a buffer dropped behind it",
                &of_old,
                &pool[from..from + n],
            ))
            .or(off(
                "a buffer allocated behind a dropped one",
                &of_new,
                &pool[other..other + n],
            ));
        drop((kept, new, by, buffers));
        drop(rt);
        end.came_to_rest().map_err(err("the runtime's end"))?;
        if plain {
            said.copies += 2 * SIZES.len() as u64 + 2;
            said.bytes += 3 * SIZES.iter().sum::<usize>() as u64;
            said.round(bad);
        } else {
            plants += 1;
            if let Some(b) = bad {
                said.wrong += 1;
                said.first.get_or_insert(b);
            }
        }
    }
    Ok((said, again))
}

// ---------------------------------------------------------------- a kernel

const ROWS: u64 = 4096;
const BLOCK: usize = rows_bytes(ROWS) as usize;
/// Launches that keep a stream busy in front of a planted fault, for longer than a copy of
/// [`BLOCK`] bytes takes.
const SLOW: usize = 512;

fn args_of(slots: &[Slot]) -> Result<KernelArgs, String> {
    let mut args = KernelArgs::new();
    for s in slots {
        let went = match *s {
            Slot::Ptr(a) => args.add_address(a),
            Slot::Null => args.add_number(0, 8),
            Slot::Scalar { value, width } => args.add_number(value, width),
        };
        if !went {
            return Err("an argument that no launch takes".into());
        }
    }
    Ok(args)
}

/// The served norm of [`ROWS`] rows from `x` to `y`; from `x` to `z`, for the reference; and
/// between two buffers of its own, to keep a stream busy.
struct Norm {
    id: KernelHandle,
    grid: [u32; 3],
    args: [KernelArgs; 3],
    x: u64,
    y: u64,
    z: u64,
    _own: Vec<DeviceBuffer>,
    fence: EventHandle,
    mark: EventHandle,
}

impl Norm {
    fn new(
        rt: &mut DriverRuntime,
        cuda: bool,
        k: &KernelFile,
        by: &mut MappedHostAlloc,
        weight: &[u8],
    ) -> Result<Self, String> {
        let code =
            PinnedBytes::check(&k.code, &k.code_sha256).map_err(|_| "the object is off its pin")?;
        let name = std::ffi::CString::new(k.symbol.clone()).map_err(|_| "a symbol with a NUL")?;
        let id = rt
            .register_pinned(&code, &name, [1; 3], k.block, k.smem, false)
            .map_err(err("the norm"))?;
        let own = [BLOCK, BLOCK, BLOCK, BLOCK, BLOCK, weight.len()]
            .map(|n| rt.malloc(n).map_err(err("a buffer")))
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let at: Vec<u64> = own.iter().map(|b| b.addr()).collect();
        put(rt, by, at[5], weight)?;
        let words = |x, y| norm_words(cuda, ROWS, [x, at[5], y]);
        let (first, grid) = words(at[0], at[1])?;
        Ok(Norm {
            id,
            grid,
            args: [
                args_of(&first)?,
                args_of(&words(at[0], at[2])?.0)?,
                args_of(&words(at[3], at[4])?.0)?,
            ],
            x: at[0],
            y: at[1],
            z: at[2],
            _own: own,
            fence: rt.event_create(0).map_err(err("an event"))?,
            mark: rt.event_create(0).map_err(err("an event"))?,
        })
    }
    fn launch(&self, rt: &mut DriverRuntime, which: usize) -> Result<(), String> {
        rt.launch_with_args_on(0, self.id, &self.args[which], Some(self.grid))
            .map_err(err("the norm's launch"))
    }
    /// The slot `from` goes to the kernel's input on stream `s`, with the event behind it that
    /// every upload of a server has.
    fn up(&self, rt: &mut DriverRuntime, s: u32, from: &MappedHostAlloc) -> Result<(), String> {
        rt.copy_raw(s, Device(self.x), MappedHost(from.dev_addr()), BLOCK)
            .map_err(err("an upload"))?;
        rt.event_record_on(s, self.fence)
            .map_err(err("the upload's event"))
    }
    /// What the norm of the slot `from` is, with a wait of the host after each step.
    fn alone(
        &self,
        rt: &mut DriverRuntime,
        from: &MappedHostAlloc,
        by: &MappedHostAlloc,
    ) -> Result<Vec<u8>, String> {
        self.up(rt, 0, from)?;
        rt.stream_sync().map_err(err("a wait"))?;
        self.launch(rt, 1)?;
        rt.stream_sync().map_err(err("a wait"))?;
        home(rt, by, self.z, BLOCK)
    }
}

/// **Copies in front of a kernel and behind it, on one stream with no wait of the host**: input one
/// goes up, the norm runs, its output goes home; input two goes over input one, the norm runs
/// again, and that output goes home over a second slot. Each output has to be bit for bit what the
/// same input gives alone. Planted, each on the other stream with no wait, behind [`SLOW`]
/// launches: the way home, which brings the output of before; and input two over input one before
/// the norm reads it, which gives the output of input two.
pub fn kernel(
    rt: &mut DriverRuntime,
    cuda: bool,
    k: &KernelFile,
    seed: u64,
    time: Duration,
) -> Result<Said, String> {
    let (mut rng, mut said) = (Rng(seed), Said::default());
    let slot = |rt: &DriverRuntime| rt.host_alloc_mapped(BLOCK).map_err(err("a slot"));
    let (mut one, mut two, by) = (slot(rt)?, slot(rt)?, slot(rt)?);
    let outs = [slot(rt)?, slot(rt)?];
    let pool = Lcg(seed).bytes(BLOCK / 2, 1.0);
    let mut weight_slot = slot(rt)?;
    let norm = Norm::new(
        rt,
        cuda,
        k,
        &mut weight_slot,
        &pool[..rows_bytes(1) as usize],
    )?;
    let start = Instant::now();
    let mut plants = 0;
    loop {
        let plain = start.elapsed() < time;
        if !plain && plants == 4 * PLANTED {
            break;
        }
        for (i, s) in [&mut one, &mut two].into_iter().enumerate() {
            // Other numbers for each round: where in the pool they begin.
            let at = 2 * (1 + i * pool.len() / 8 + rng.below(pool.len() / 8));
            s.write(0, &pool[at..]);
            s.write(pool.len() - at, &pool[..at]);
        }
        let first = norm.alone(rt, &one, &by)?;
        let second = norm.alone(rt, &two, &by)?;
        if first == second || non_finite(&first) + non_finite(&second) > 0 {
            return Err("two inputs with one output, or an output that is no number".into());
        }
        if plain {
            for (from, to) in [(&one, &outs[0]), (&two, &outs[1])] {
                norm.up(rt, 0, from)?;
                norm.launch(rt, 0)?;
                rt.copy_raw(0, MappedHost(to.dev_addr()), Device(norm.y), BLOCK)
                    .map_err(err("the way home"))?;
            }
            rt.stream_sync().map_err(err("a wait"))?;
            let read = |s: &MappedHostAlloc| s.to_vec(0, BLOCK).map_err(err("a read"));
            let bad = off("the output of input one", &read(&outs[0])?, &first).or(off(
                "the output of input two",
                &read(&outs[1])?,
                &second,
            ));
            said.copies += 4;
            said.bytes += 4 * BLOCK as u64;
            said.round(bad);
            continue;
        }
        plants += 1;
        // The output of input two is there, and input one is there again.
        norm.up(rt, 0, &two)?;
        norm.launch(rt, 0)?;
        norm.up(rt, 0, &one)?;
        rt.stream_sync().map_err(err("a wait"))?;
        for _ in 0..SLOW {
            norm.launch(rt, 2)?;
        }
        rt.event_record_on(0, norm.mark).map_err(err("a mark"))?;
        norm.launch(rt, 0)?;
        let early = if plants % 2 == 1 {
            rt.copy_raw(1, MappedHost(outs[0].dev_addr()), Device(norm.y), BLOCK)
                .map_err(err("the way home"))?;
            "the way home on the other stream"
        } else {
            norm.up(rt, 1, &two)?;
            "an upload on the other stream"
        };
        let busy = !rt.event_query(norm.mark).map_err(err("a query"))?;
        rt.stream_sync().map_err(err("a wait"))?;
        if plants % 2 == 0 {
            rt.copy_raw(0, MappedHost(outs[0].dev_addr()), Device(norm.y), BLOCK)
                .map_err(err("the way home"))?;
            rt.stream_sync().map_err(err("a wait"))?;
        }
        let got = outs[0].to_vec(0, BLOCK).map_err(err("a read"))?;
        let bad = off("the output of input one", &got, &first);
        // Both faults show the output of input two, whole.
        let caught = bad.is_some() && got == second;
        said.plant(
            early,
            caught,
            bad.or(Some(format!("no byte wrong; the stream was busy: {busy}"))),
        );
    }
    Ok(said)
}
