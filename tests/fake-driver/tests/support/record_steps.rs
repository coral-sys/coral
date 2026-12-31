//! **What stands behind `record_h100_deepseek4`**: a hook in front of the fake driver's graph
//! launch, and the plan's word on what each launch reads and writes.
//!
//! `steps.txt`, a line each, in the order in which the steps came:
//! - `ALLOC <address> <bytes>`: the card's memory, once.
//! - `STEP <n> plan <p> calls <c>`, then for each call its line and its `T` lines:
//!   `K <i> <sum 0|1> <entry> <grid x,y,z> <block x,y,z> <shared bytes> <cluster x,y,z or
//!   -> <arguments in hex, by commas>`, `P <i> <entry> <A> <B> <C> <D> <rows x columns of each, by
//!   commas> <workspace> <bytes> <how it multiplies>`, or
//!   `C <i> <kind> <count> <type> <send> <receive>`; `T <r|w> <address> <bytes> <buffer> <e|b>`:
//!   bytes that the launch reads or writes, `e` for a run of exactly these, `b` for the box around
//!   them.
//! - `MEM <address> <bytes> <place in memory.bin>`: pages that differ from what the lines before
//!   said; what no line names is zero.
//!
//! An allocation that no launch has a plain pointer to (it stands in a struct, or is a library's
//! operand) has no known place here: `T ? <allocation> <from> <to> <buffer> <r|w>`.
//! `tests/hardware/pairs/pack.py` finds it.
use crate::FOLDER;
use coral_fake_driver::stand_in::StandIn;
use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::graph::{calls_of, Captured};
use coral_ffi_fakes::recorder::allocations_on;
use coral_ffi_fakes::test_support::current_device;
use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_plan_schema::data::{
    AffineWire, ArgWire, CellWire, DeploymentWire, DeviceKindWire, LaunchWire, LinearWire,
    PlanWire, VarWire, ViewWire,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_int;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

/// A line more of `$text`.
macro_rules! line {
    ($text:ident, $($x:tt)*) => {{
        $text += &format!($($x)*);
        $text.push('\n');
    }};
}

/// A graph is written down at its replay of this number: by then other steps of its size have been,
/// so the kept rows of its requests are there.
pub const REPLAY_TO_RECORD: usize = 6;
const PAGE: usize = 4096;
static ZERO: [u8; PAGE] = [0; PAGE];

static PLAN: OnceLock<DeploymentWire> = OnceLock::new();
/// Each entry of the kernel table that has a stand-in here, by the stand-in's launch digest.
static NAMES: OnceLock<BTreeMap<Vec<u8>, Vec<&'static str>>> = OnceLock::new();
type Launch = unsafe extern "C" fn(Handle, Handle) -> c_int;
static LAUNCH: OnceLock<Launch> = OnceLock::new();

#[derive(Default)]
struct State {
    /// The replays of each executable.
    seen: BTreeMap<u64, usize>,
    /// What the last line said of each page that is not zero.
    pages: BTreeMap<u64, u64>,
    steps: usize,
    bytes: u64,
}
static STATE: Mutex<Option<State>> = Mutex::new(None);

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .filter_map(|i| u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok())
        .collect()
}

/// The names of `made`'s kernels.
pub fn names(made: &StandIn) {
    let mut all: BTreeMap<Vec<u8>, Vec<&'static str>> = BTreeMap::new();
    for (entry, digest) in LAUNCH_DIGESTS {
        if let Some(d) = made.in_place_of(&unhex(digest)) {
            all.entry(d.to_vec()).or_default().push(entry);
        }
    }
    drop(NAMES.set(all));
}

/// The plans that this server opens.
pub fn sees(plan: &DeploymentWire) {
    drop(PLAN.set(plan.clone()));
}

/// Puts [`replays`] in front of the driver's graph launch.
pub fn in_front(s: &mut CoreSyms) {
    if LAUNCH.set(s.graph_launch).is_ok() || LAUNCH.get().is_some() {
        s.graph_launch = replays;
    }
}

unsafe extern "C" fn replays(exec: Handle, stream: Handle) -> c_int {
    if current_device() == 0 {
        if let Ok(mut state) = STATE.lock() {
            let s = state.get_or_insert_with(State::default);
            let n = s.seen.entry(exec as u64).or_insert(0);
            *n += 1;
            if *n == REPLAY_TO_RECORD {
                match write_down(s, exec as u64) {
                    Ok(said) => eprintln!("RECORD {said}"),
                    Err(why) => eprintln!("RECORD refused: {why}"),
                }
            }
        }
    }
    // SAFETY: the runtime's own call, handed on as it came.
    LAUNCH.get().map_or(1, |f| unsafe { f(exec, stream) })
}

type Iv = (i128, i128);

/// The least and the largest value of `l`; `None`: it names what is neither a coordinate nor a
/// parameter.
fn range(l: &LinearWire, params: &[(i64, i64)], dims: &[Iv]) -> Option<Iv> {
    let times = |a: Iv, b: Iv| {
        let x = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
        (
            x.into_iter().min().unwrap_or(0),
            x.into_iter().max().unwrap_or(0),
        )
    };
    let par = |p: usize| params.get(p).map(|x| (i128::from(x.0), i128::from(x.1)));
    let mut at = (i128::from(l.constant), i128::from(l.constant));
    let mut add = |x: Iv| at = (at.0 + x.0, at.1 + x.1);
    for (k, v) in &l.terms {
        let x = match v {
            VarWire::Dim(d) => *dims.get(usize::try_from(*d).ok()?)?,
            VarWire::Param(p) => par(usize::try_from(p.0).ok()?)?,
            _ => return None,
        };
        add(times((i128::from(*k), i128::from(*k)), x));
    }
    for (d, p) in &l.stride_terms {
        add(times(
            *dims.get(usize::try_from(*d).ok()?)?,
            par(usize::try_from(*p).ok()?)?,
        ));
    }
    Some(at)
}

/// Bytes of an allocation that a launch reads or writes.
#[derive(Clone)]
struct Touch {
    alloc: u64,
    lo: i128,
    hi: i128,
    write: bool,
    buffer: u64,
    exact: bool,
}

/// A plan's memory.
struct Memory<'a> {
    plan: &'a PlanWire,
}

impl Memory<'_> {
    /// Where a buffer lies in its allocation, every parameter at its largest.
    fn place(&self, b: u64) -> Option<(u64, i128, i128)> {
        let f = &self.plan.frame;
        let x = f.buffers.get(usize::try_from(b).ok()?)?;
        let tiles = &f.allocs.get(usize::try_from(x.alloc).ok()?)?.tiles;
        let size = |t: &LinearWire| Some(range(t, &f.params, &[])?.1);
        let (first, count) = (
            usize::try_from(x.first).ok()?,
            usize::try_from(x.count).ok()?,
        );
        let before = tiles.get(..first)?.iter().map(size).sum::<Option<i128>>()?;
        let bytes = tiles
            .get(first..first + count)?
            .iter()
            .map(size)
            .sum::<Option<i128>>()?;
        Some((x.alloc, before, before + bytes))
    }
    fn whole(&self, buffer: u64, write: bool) -> Option<Touch> {
        let (alloc, lo, hi) = self.place(buffer)?;
        Some(Touch {
            alloc,
            lo,
            hi,
            write,
            buffer,
            exact: false,
        })
    }
    fn words(&self, a: &AffineWire, out: &mut Vec<Touch>) -> Option<()> {
        for (_, w) in &a.words {
            out.push(self.whole(w.buffer.0, false)?);
        }
        Some(())
    }
    /// The runs of a cell at the largest parameters, or the box around it. One dimension may stay
    /// open: its runs are written one by one, if they are few.
    fn cell(&self, c: &CellWire, dims: &[Iv], write: bool, out: &mut Vec<Touch>) -> Option<()> {
        self.words(&c.offset, out)?;
        let (alloc, lo, hi) = self.place(c.buffer.0)?;
        let l = &c.offset.linear;
        let at = if c.offset.words.is_empty() {
            range(l, &self.plan.frame.params, dims)
        } else {
            None
        };
        let Some((a, b)) = at else {
            out.push(self.whole(c.buffer.0, write)?);
            return Some(());
        };
        if let Some(runs) = self.runs(c, dims) {
            for (x, y) in runs {
                out.push(Touch {
                    alloc,
                    lo: lo + x,
                    hi: (lo + y).min(hi),
                    write,
                    buffer: c.buffer.0,
                    exact: true,
                });
            }
        } else {
            let hi = (lo + b + i128::from(c.width)).min(hi);
            out.push(Touch {
                alloc,
                lo: lo + a.max(0),
                hi,
                write,
                buffer: c.buffer.0,
                exact: false,
            });
        }
        Some(())
    }
    /// The bytes of a cell at the largest parameters, as runs, if they are at most 64.
    fn runs(&self, c: &CellWire, dims: &[Iv]) -> Option<Vec<Iv>> {
        let l = &c.offset.linear;
        let top = |p: u64| {
            Some(i128::from(
                self.plan.frame.params.get(usize::try_from(p).ok()?)?.1,
            ))
        };
        let (mut base, mut step) = (i128::from(l.constant), vec![0i128; dims.len()]);
        for (k, v) in &l.terms {
            match v {
                VarWire::Dim(d) => *step.get_mut(usize::try_from(*d).ok()?)? += i128::from(*k),
                VarWire::Param(p) => base += i128::from(*k) * top(p.0)?,
                _ => return None,
            }
        }
        for (d, p) in &l.stride_terms {
            *step.get_mut(usize::try_from(*d).ok()?)? += top(*p)?;
        }
        let mut by: Vec<Iv> = step
            .into_iter()
            .zip(dims.iter().map(|d| d.1 + 1))
            .filter(|x| x.0 != 0 && x.1 > 1)
            .collect();
        by.sort_unstable();
        let mut at = vec![(base, base + i128::from(c.width))];
        for (s, n) in by {
            if s < 0 {
                return None;
            }
            if let [one] = &mut at[..] {
                if s <= one.1 - one.0 {
                    one.1 += s * (n - 1);
                    continue;
                }
            }
            if at.len() as i128 * n > 64 {
                return None;
            }
            at = (0..n)
                .flat_map(|i| at.iter().map(move |x| (x.0 + s * i, x.1 + s * i)))
                .collect();
        }
        Some(at)
    }
    fn view(&self, v: &ViewWire, write: bool, out: &mut Vec<Touch>) -> Option<()> {
        for g in &v.guards {
            self.words(g, out)?;
        }
        let mut dims = vec![];
        for b in &v.bounds {
            let Some(r) = range(b, &self.plan.frame.params, &dims) else {
                for c in v.cells.iter().chain(&v.write_units) {
                    out.push(self.whole(c.buffer.0, write)?);
                }
                return Some(());
            };
            if r.1 <= 0 {
                return Some(());
            }
            dims.push((0, r.1 - 1));
        }
        for c in v.cells.iter().chain(&v.write_units) {
            self.cell(c, &dims, write, out)?;
        }
        Some(())
    }
}

/// One launch of the plan on the card, with what its event reads and writes.
#[derive(Clone)]
struct Planned<'a> {
    launch: &'a LaunchWire,
    touches: Vec<Touch>,
}

/// The launches of `plan` on device `gpu` in the plan's order.
fn planned<'a>(d: &'a DeploymentWire, plan: &'a PlanWire, gpu: u64) -> Option<Vec<Planned<'a>>> {
    let m = Memory { plan };
    let mut out = vec![];
    for u in &plan.units {
        for e in &d.contracts.get(usize::try_from(u.contract.0).ok()?)?.events {
            for launch in e
                .launches
                .iter()
                .filter(|x| x.device == gpu && x.peer.is_none())
            {
                let mut touches = vec![];
                for v in &e.reads {
                    m.view(v, false, &mut touches)?;
                }
                for v in &e.writes {
                    m.view(v, true, &mut touches)?;
                }
                let said: BTreeSet<u64> = touches.iter().map(|t| t.buffer).collect();
                for a in &launch.args {
                    if let ArgWire::Ptr { buffer, .. } = a {
                        if !said.contains(&buffer.0) {
                            touches.push(m.whole(buffer.0, true)?);
                        }
                    }
                }
                touches.retain(|t| {
                    let of = usize::try_from(t.alloc)
                        .ok()
                        .and_then(|i| plan.frame.allocs.get(i));
                    t.lo < t.hi && of.is_some_and(|a| a.device == gpu)
                });
                out.push(Planned { launch, touches });
            }
        }
    }
    Some(out)
}

/// Where each allocation of the plan begins, by the pointers that the graph's launches were given;
/// and each pointer that says another place than the first one did. Refused: another number of
/// launches.
fn bases(
    plan: &PlanWire,
    launches: &[Planned<'_>],
    calls: &[Captured],
) -> Result<(BTreeMap<u64, i128>, Vec<String>), String> {
    let mut odd = vec![];
    if launches.len() != calls.len() {
        return Err(format!(
            "{} launches for {} calls",
            launches.len(),
            calls.len()
        ));
    }
    let m = Memory { plan };
    let mut out: BTreeMap<u64, i128> = BTreeMap::new();
    for (i, (p, c)) in launches.iter().zip(calls).enumerate() {
        let given: Vec<Option<u64>> = match c {
            Captured::Kernel { args, .. } => args.iter().map(|a| address(a)).collect(),
            Captured::Product(_) | Captured::Coll(_) => continue,
        };
        if given.len() != p.launch.args.len() {
            // A kernel that takes structs has fewer parameters than the plan's words. Its pointers
            // are not asked.
            continue;
        }
        for (a, g) in p.launch.args.iter().zip(given) {
            let ArgWire::Ptr { buffer, offset } = a else {
                continue;
            };
            // A struct holds pointers at places of its own. The reader finds them by where they
            // point.
            let Some(g) = g else { continue };
            let Some((alloc, lo, _)) = m.place(buffer.0) else {
                return Err(format!("call {i}: a buffer without a place"));
            };
            let Some((x, y)) =
                range(&offset.linear, &plan.frame.params, &[]).filter(|_| offset.words.is_empty())
            else {
                continue;
            };
            if x != y {
                continue;
            }
            let at = i128::from(g) - lo - x;
            let first = *out.entry(alloc).or_insert(at);
            if first != at {
                odd.push(format!(
                    "call {i}: allocation {alloc} is at {first:#x} and at {at:#x}"
                ));
            }
        }
    }
    Ok((out, odd))
}

/// Where argument `a` points: a pointer, or a tensor map, of which the fake's encoder keeps the
/// address in front (`coral_fake_driver::maps`).
fn address(a: &[u8]) -> Option<u64> {
    let first = a
        .first_chunk::<8>()
        .filter(|_| [8, 128].contains(&a.len()))?;
    Some(u64::from_le_bytes(*first))
}

fn three(x: [u32; 3]) -> String {
    format!("{},{},{}", x[0], x[1], x[2])
}

/// The card's number in the plan: the first that is a GPU.
fn first_gpu(d: &DeploymentWire) -> Option<u64> {
    d.devices
        .iter()
        .position(|x| matches!(x.kind, DeviceKindWire::Device { .. }))
        .map(|i| i as u64)
}

fn write_down(s: &mut State, exec: u64) -> Result<String, String> {
    let folder = PathBuf::from(std::env::var(FOLDER).map_err(|_| "no folder")?);
    let (d, names) = (PLAN.get().ok_or("no plan")?, NAMES.get().ok_or("no names")?);
    let calls = calls_of(exec).ok_or("a graph without calls")?;
    let gpu = first_gpu(d).ok_or("no GPU")?;
    let (mut why, mut found) = (BTreeSet::new(), None);
    for (q, plan) in d.plans.iter().enumerate() {
        let Some(whole) = planned(d, plan, gpu) else {
            why.insert(format!("plan {q} does not read"));
            continue;
        };
        // A step in pieces has a graph for each: the graph's calls stand somewhere in the plan's,
        // one behind the other.
        for from in 0..(whole.len() + 1).saturating_sub(calls.len()) {
            let l = &whole[from..from + calls.len()];
            let same = l.iter().zip(&calls).all(|(p, c)| {
                let n: i64 = p.launch.block.iter().map(|b| b.linear.constant).product();
                !matches!(c, Captured::Kernel { block, .. } if i64::from(block.iter().product::<u32>()) != n)
            });
            if !same {
                continue;
            }
            match bases(plan, l, &calls) {
                Ok((b, odd)) => {
                    why.extend(
                        odd.iter()
                            .take(3)
                            .map(|x| format!("plan {q}: {x}, one of {}", odd.len())),
                    );
                    if found
                        .as_ref()
                        .is_none_or(|(_, _, _, _, least)| odd.len() < *least)
                    {
                        found = Some((q, from, l.to_vec(), b, odd.len()));
                    }
                }
                Err(e) => drop(why.insert(format!("plan {q}: {e}"))),
            }
        }
    }
    let (q, from, launches, bases, odd) =
        found.ok_or(format!("{} calls: no plan has them: {why:?}", calls.len()))?;

    let mut text = String::new();
    let allocs = allocations_on(0);
    if s.steps == 0 {
        for (a, n) in &allocs {
            line!(text, "ALLOC {a} {n}");
        }
    }
    line!(text, "STEP {} plan {q} calls {}", s.steps, calls.len());
    for (i, (p, c)) in launches.iter().zip(&calls).enumerate() {
        match c {
            Captured::Kernel {
                grid,
                block,
                shared,
                cluster,
                args,
                ..
            } => {
                let entry = names
                    .get(&p.launch.digest)
                    .map_or("?".to_string(), |n| n.join("|"));
                let hex = |a: &[u8]| a.iter().map(|b| format!("{b:02x}")).collect::<String>();
                let args = args.iter().map(|a| hex(a)).collect::<Vec<_>>().join(",");
                let (sum, cluster) = (
                    u8::from(p.launch.comm.is_some()),
                    cluster.map_or("-".to_string(), three),
                );
                line!(
                    text,
                    "K {i} {sum} {entry} {} {} {shared} {cluster} {args}",
                    three(*grid),
                    three(*block)
                );
            }
            Captured::Product(m) => {
                let entry = names
                    .get(&p.launch.digest)
                    .map_or("-".to_string(), |n| n.join("|"));
                let shapes = m.shapes.map(|x| format!("{}x{}", x.0, x.1)).join(",");
                line!(
                    text,
                    "P {i} {entry} {} {} {} {} {shapes} {} {} {:?}",
                    m.ops[0],
                    m.ops[1],
                    m.ops[2],
                    m.ops[3],
                    m.workspace.0,
                    m.workspace.1,
                    m.how
                );
            }
            Captured::Coll(c) => {
                line!(
                    text,
                    "C {i} {:?} {} {} {} {}",
                    c.op,
                    c.count,
                    c.dtype,
                    c.send,
                    c.recv
                );
            }
        }
        for t in &p.touches {
            // An allocation that no launch has a plain pointer into has no known place; the reader
            // is told.
            match bases.get(&t.alloc) {
                Some(b) => {
                    let (rw, how) = (
                        if t.write { 'w' } else { 'r' },
                        if t.exact { 'e' } else { 'b' },
                    );
                    line!(
                        text,
                        "T {rw} {} {} {} {how}",
                        b + t.lo,
                        t.hi - t.lo,
                        t.buffer
                    );
                }
                None => {
                    let rw = if t.write { 'w' } else { 'r' };
                    line!(text, "T ? {} {} {} {} {rw}", t.alloc, t.lo, t.hi, t.buffer);
                }
            }
        }
    }

    // The memory: every page that is not what the lines so far say.
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(folder.join("memory.bin"))
        .map_err(|e| e.to_string())?;
    let mut run: Option<(u64, u64, u64)> = None;
    let mut told = 0u64;
    for (a, n) in &allocs {
        for at in (0..*n).step_by(PAGE) {
            let (addr, len) = (a + at as u64, PAGE.min(n - at));
            // SAFETY: a live allocation of the fake, which is host memory; no launch runs, since this stands in the launching thread, and a copy to it would be a race of the server itself.
            let bytes = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
            // Compared as a whole and not byte by byte: the card's memory is gigabytes, and the
            // server waits.
            let zero = bytes == &ZERO[..len];
            if zero && !s.pages.contains_key(&addr) {
                continue;
            }
            let mut h = DefaultHasher::new();
            bytes.hash(&mut h);
            let h = if zero { 0 } else { h.finish() };
            if s.pages.get(&addr).copied().unwrap_or(0) == h {
                continue;
            }
            s.pages.insert(addr, h);
            file.write_all(bytes).map_err(|e| e.to_string())?;
            match &mut run {
                Some((x, l, _)) if *x + *l == addr => *l += len as u64,
                _ => {
                    if let Some((x, l, f)) = run.replace((addr, len as u64, s.bytes)) {
                        line!(text, "MEM {x} {l} {f}");
                    }
                }
            }
            s.bytes += len as u64;
            told += len as u64;
        }
    }
    if let Some((x, l, f)) = run {
        line!(text, "MEM {x} {l} {f}");
    }
    let mut steps = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(folder.join("steps.txt"))
        .map_err(|e| e.to_string())?;
    steps
        .write_all(text.as_bytes())
        .map_err(|e| e.to_string())?;
    s.steps += 1;
    if odd > 0 {
        return Err(format!(
            "step {}: written, but {odd} pointers are not where plan {q} has them: {why:?}",
            s.steps - 1
        ));
    }
    Ok(format!(
        "step {}: plan {q} from launch {from}, {} calls, {told} bytes of memory",
        s.steps - 1,
        calls.len()
    ))
}
