//! **The weights on the GPUs after a whole load** (`loaded.rs`). `LOADED=<file>`: the session's
//! start loads the checkpoint, and before any step each part of each weight is read home and its
//! line goes to the file. `LOADED_AS=<file>`: the lines of another program over the same
//! checkpoint, such as one whose host cuts the weights; each part has to be there with the same
//! bytes. No tolerance, and no part is left out in silence.
//!
//! Before the load every byte of the GPUs' memory gets [`PATTERN`], but with `LOADED_PATTERN=<n>`
//! alone the allocations of at most `n` MiB: a pretend card's memory is the host's, and is taken as
//! it is written. What got no pattern is not looked at outside the weights, and the run says how
//! many bytes had one. After it, what the load plan does not name has to hold it still; what the
//! plan names and that is no weight is told by its name and not looked at.
//!
//! No kernel runs on a pretend card, so a part that the load's own kernel makes is not made there:
//! it holds the pattern still, or zeros, is told as not made, and is held against nothing.
//!
//! Three faults are laid by hand: a byte of a part, a part in the place of another one of its
//! weight, and the same of the scales. Each has to be told by the weight's name.
use super::loaded::{first_seen, not_as_laid, part_of, slice_of, unlike, Digests, Told, CUT};
use super::ranges::{joined, without, Span};
use super::unit::At;
use super::waits::ended;
use super::{Bytes, Engine, PIECE, R};
use crate::card::Backend;
use crate::drive::buffers_of;
use crate::shared::{after_each_alloc, locked};
use crate::say;
use coral_backend_gpu::device::HostSlot;
use coral_driver_ffi::RawAddr;
use coral_plan_analysis::args::{linear_at, DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::{AssertData, LinearData, VarData, ViewData};
use coral_plan_schema::data::{AssertWire, PlanWire, SrcWire};
use coral_plan_schema::model::ModelWire;
use coral_planner_lm::plan::PlanRole;
use coral_oracle::views::reads;
use coral_runtime_plugin::plugin::backend::Device as _;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

/// What every byte of the memory holds before the load.
const PATTERN: u8 = 0xa5;
/// So many bytes wait for their digests at once.
const HELD: usize = 1 << 29;
/// The most threads that make digests.
const THREADS: usize = 32;

/// The text for each weight, by its node, and its tensors with how many numbers each has; and what
/// was filled before the load: the row of the GPU, the first byte and how many.
static NAMES: OnceLock<BTreeMap<u64, Weight>> = OnceLock::new();
static FILLED: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(vec![]);

/// A weight's text, and its tensors in their order, each with its numbers.
type Weight = (String, Vec<(String, u64)>);

/// The file for the lines, if they are asked for.
#[must_use]
pub fn asked() -> Option<PathBuf> {
    std::env::var_os("LOADED").map(PathBuf::from)
}

/// Keeps the names of the weights of `model`, which the plans do not have.
fn names(model: &ModelWire) {
    let name = |w: &coral_plan_schema::model::WeightSourceWire| {
        let of = |x: Option<&coral_plan_schema::model::CheckpointTensorWire>| {
            x.map_or("?".to_string(), |x| x.name.clone())
        };
        let (n, first) = (w.tensors.len(), of(w.tensors.first()));
        if n > 1 {
            format!("{first} to {}, {n} tensors", of(w.tensors.last()))
        } else {
            first
        }
    };
    let tensors = |w: &coral_plan_schema::model::WeightSourceWire| {
        let one = |t: &coral_plan_schema::model::CheckpointTensorWire| {
            (t.name.clone(), t.shape.iter().product())
        };
        w.tensors.iter().map(one).collect()
    };
    let all = model
        .weights
        .iter()
        .map(|w| (w.node.0, (name(w), tensors(w))));
    NAMES.get_or_init(|| all.collect());
}

/// Before the session opens: the names of the weights are kept, and each allocation of a GPU's
/// memory gets [`PATTERN`] as soon as it is made, before the load can write there.
pub fn begin(model: &ModelWire) {
    names(model);
    after_each_alloc(lay);
}

/// The most bytes of an allocation that gets the pattern.
fn laid_up_to() -> usize {
    let mib = std::env::var("LOADED_PATTERN")
        .ok()
        .and_then(|x| x.parse::<usize>().ok());
    mib.map_or(usize::MAX, |n| n << 20)
}

thread_local! {
    /// The pattern in the host's memory, for each GPU.
    static LAID_FROM: RefCell<Vec<(i32, HostSlot)>> = const { RefCell::new(vec![]) };
}

/// Lays [`PATTERN`] in the last allocation of `b`.
fn lay(b: &mut Backend) -> R<()> {
    let row = b.device_id();
    let dev = b.probe_dev();
    let Some(&(at, n)) = dev.probe().allocs.last() else {
        return Err("no allocation".into());
    };
    if n > laid_up_to() {
        return Ok(());
    }
    let ordinal = dev.ordinal();
    LAID_FROM.with_borrow_mut(|slots| {
        if !slots.iter().any(|s| s.0 == ordinal) {
            let slot = dev
                .alloc_host(PIECE)
                .map_err(|e| format!("a slot: {e:?}"))?;
            dev.write_host(&slot, 0, &vec![PATTERN; PIECE])
                .map_err(|e| format!("the pattern: {e:?}"))?;
            slots.push((ordinal, slot));
        }
        let slot = slots.iter().find(|s| s.0 == ordinal).ok_or("no slot")?;
        for from in (0..n).step_by(PIECE) {
            let one = (
                RawAddr::Device(at + from as u64),
                RawAddr::MappedHost(slot.1.addr()),
                PIECE.min(n - from),
            );
            let sent = dev
                .copy(0, &[one], true)
                .map_err(|e| format!("the pattern: {:?}", e.err))?;
            ended(dev, sent.ok_or("the pattern: no event")?, "the pattern")?;
        }
        Ok::<_, String>(())
    })?;
    locked(&FILLED).push((row, at, n as u64));
    Ok(())
}

/// One part, or its scales, where it lies: its runs in the order of its numbers.
struct Part {
    name: String,
    /// The weight that it is a part of.
    weight: String,
    cell: usize,
    runs: Vec<Span>,
}

impl Part {
    fn bytes(&self) -> u64 {
        self.runs.iter().map(|x| x.bytes).sum()
    }
}

/// `view` with its coordinates in the order in which its numbers lie in the memory, the one with
/// the shortest step last; `None` where they stand so already. The planner lays the numbers of a
/// weight out by input for some products, and in the order of its numbers each then lies apart from
/// the next: 58 million places for one weight. Its view says of each number `e` too that it is that
/// input of that output. All outputs times all inputs are all numbers, each once, so its bytes are
/// those of every output and input, and `e` with its condition is left out.
fn as_it_lies(view: &ViewData, args: &RealArgs) -> Option<ViewData> {
    let [cell] = &view.cells[..] else {
        return None;
    };
    let linear = &cell.offset.linear;
    let at = |d: Option<usize>| {
        let pt: Vec<i64> = (0..view.bounds.len())
            .map(|x| i64::from(d == Some(x)))
            .collect();
        linear_at(args, &pt, linear)
    };
    let zero = at(None)?;
    // The item stays the first. One that has a single value, or is not read, moves nothing.
    let mut moves = vec![];
    for (d, bound) in view.bounds.iter().enumerate().skip(1) {
        let step = at(Some(d))? - zero;
        if step != 0 && linear_at(args, &[], bound)? > 1 {
            moves.push((d, step));
        }
    }
    let mut lies = moves.clone();
    lies.sort_by_key(|x| std::cmp::Reverse(x.1));
    if lies == moves {
        return None;
    }
    let mut to: Vec<usize> = (0..view.bounds.len()).collect();
    moves
        .iter()
        .zip(&lies)
        .for_each(|(place, x)| to[x.0] = place.0);
    let turn = |l: &mut LinearData| {
        let new = |d: &mut u64| {
            if let Some(x) = usize::try_from(*d).ok().and_then(|d| to.get(d)) {
                *d = *x as u64;
            }
        };
        l.stride_terms.iter_mut().for_each(|t| new(&mut t.0));
        for (_, v) in &mut l.terms {
            if let VarData::Dim(d) = v {
                new(d);
            }
        }
    };
    let mut whole = view.clone();
    let numbers = moves.iter().try_fold(1i64, |n, x| {
        n.checked_mul(linear_at(args, &[], &view.bounds[x.0])?)
    });
    let is_number = |d: &usize| {
        !moves.iter().any(|x| x.0 == *d)
            && linear_at(args, &[], &view.bounds[*d]) == numbers
            && view
                .guards
                .iter()
                .all(|g| g.words.is_empty() && reads(&g.linear, *d))
    };
    if let Some(e) = (1..view.bounds.len())
        .find(is_number)
        .filter(|_| !view.guards.is_empty())
    {
        whole.guards.clear();
        whole.bounds[e] = LinearData {
            constant: 1,
            terms: vec![],
            stride_terms: vec![],
        };
    }
    let mut out = whole.clone();
    for (from, to) in to.iter().enumerate() {
        out.bounds[*to] = whole.bounds[from].clone();
    }
    let cells = out.cells.iter_mut().chain(&mut out.write_units);
    for a in cells.map(|c| &mut c.offset).chain(&mut out.guards) {
        turn(&mut a.linear);
        a.words.iter_mut().for_each(|w| turn(&mut w.1.index));
    }
    turn(&mut out.lane);
    Some(out)
}

/// The parts of one fact of the load, and the seconds that their places took.
type OfFact = (Vec<Part>, f64);

/// The parts that stand after the load, and the places that the load plan names on each GPU, by
/// what they hold.
type Loaded = (Vec<Part>, Vec<(String, Span)>);

/// The weight that exit fact `k` of the load follows from. A part's own node may be one that the
/// load makes.
fn weight_of(load: &PlanWire, k: usize) -> Option<u64> {
    let Some(SrcWire::Entry(from)) = load.exit_srcs.get(k) else {
        return None;
    };
    match load.entry.get(usize::try_from(*from).ok()?)? {
        AssertWire::Stores { target, .. } => Some(target.node.base.0),
        _ => None,
    }
}

fn parts(e: &Engine<'_, '_>) -> R<Loaded> {
    let plans = e.f.plans;
    let is = |p: &coral_planner_lm::plan::PlanOut| p.role == PlanRole::Load;
    let load = plans.plans.iter().position(is).ok_or("no load plan")?;
    let rows = (e.first_row..).zip(&e.f.allocs);
    let places: Vec<Vec<Option<(u64, u64)>>> = rows
        .map(|(row, a)| buffers_of(&e.d, load, row, a))
        .collect::<R<_>>()?;
    let frame = &e.d.plans[load].frame;
    let place = |b: usize| {
        let on = |(g, p): (usize, &Vec<Option<(u64, u64)>>)| {
            p[b].map(|x| DeviceAddr {
                device: e.first_row + g as u64,
                offset: x.0,
            })
        };
        places
            .iter()
            .enumerate()
            .find_map(on)
            .unwrap_or(DeviceAddr {
                device: 0,
                offset: 0,
            })
    };
    let args = RealArgs {
        ints: frame.params.iter().map(|r| r.0).collect(),
        base: (0..frame.buffers.len()).map(place).collect(),
    };
    let mem = ByteMemory::empty();
    let at = At {
        d: &e.d,
        plan: load,
        args: &args,
        mem: &mem,
        uploads: &[],
        members: &[],
        storage: &[],
        first_row: e.first_row,
    };
    let wire = &plans.deployment.plans[load];
    let names = NAMES.get().ok_or("nobody kept the names of the weights")?;
    // The nodes that the load makes of each weight, in the graph's order.
    let mut made: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (k, fact) in e.d.plans[load].exit.iter().enumerate() {
        if let (AssertData::Stores { target, .. }, Some(node)) = (fact, weight_of(wire, k)) {
            let base = target.node.base.0;
            if base != node && target.node.sub == 0 {
                made.entry(node).or_default().push(base);
            }
        }
    }
    made.values_mut().for_each(|x| {
        x.sort_unstable();
        x.dedup();
    });
    // Each fact by itself: a model has thousands of parts, and the longest walk takes a second.
    let facts = &e.d.plans[load].exit;
    let one = |k: usize| -> R<OfFact> {
        let fact = &facts[k];
        let AssertData::Stores { view, target } = fact else {
            return Ok((vec![], 0.0));
        };
        let start = std::time::Instant::now();
        let node = weight_of(wire, k)
            .ok_or_else(|| format!("exit fact {k} of the load follows from no weight"))?;
        let (weight, tensors) = names
            .get(&node)
            .cloned()
            .ok_or_else(|| format!("node {node} is no weight of the model"))?;
        let op = target.node.sub.checked_sub(1).and_then(|n| {
            let n = usize::try_from(n).ok()?;
            plans.deployment.policy.ops.get(n)
        });
        let name = match op {
            Some(op) => format!("{weight}{CUT}{} {:?}", op.id, op.attributes),
            None if target.node.base.0 == node => weight.clone(),
            // The graph's number of it is this program's own: another one may count otherwise. So
            // it goes by its place among those of its weight.
            None => {
                let of = made.get(&node).map_or(&[][..], |x| x);
                let k = of.iter().position(|x| *x == target.node.base.0);
                let k = k.ok_or_else(|| format!("{weight}: a part that nobody counted"))?;
                format!("{weight}{CUT}made at the load, {} of {}", k + 1, of.len())
            }
        };
        let mut cells: BTreeMap<usize, Vec<Span>> = BTreeMap::new();
        let turned = as_it_lies(view, &args);
        let name = match turned {
            None => name,
            Some(_) => format!("{name}{CUT}as it lies"),
        };
        for (_, cell, x) in at.cells(turned.as_ref().unwrap_or(view))? {
            cells.entry(cell).or_default().push(x);
        }
        if cells.is_empty() {
            return Err(format!("{name}: no byte"));
        }
        // Another program may lay other tensors one behind the other. So a whole weight of several
        // tensors goes by each of them, but for codes, whose scales are those of blocks.
        if name == weight && tensors.len() > 1 && cells.len() == 1 {
            let runs = first_seen(cells.remove(&0).unwrap_or_default());
            let all = tensors.iter().map(|t| t.1).sum();
            let mut first = 0;
            let mut parts = vec![];
            for (tensor, n) in tensors {
                parts.push(Part {
                    name: tensor.clone(),
                    weight: tensor,
                    cell: 0,
                    runs: part_of(&runs, [1, all, first, n])?,
                });
                first += n;
            }
            return Ok((parts, start.elapsed().as_secs_f64()));
        }
        let parts = cells.into_iter().map(|(cell, runs)| Part {
            name: name.clone(),
            weight: weight.clone(),
            cell,
            runs: first_seen(runs),
        });
        Ok((parts.collect::<Vec<_>>(), start.elapsed().as_secs_f64()))
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let some = || {
        let mut out = vec![];
        loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k >= facts.len() {
                return out;
            }
            out.push((k, one(k)));
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(THREADS));
    let mut found: Vec<(usize, R<OfFact>)> = std::thread::scope(|scope| {
        let all: Vec<_> = (0..threads).map(|_| scope.spawn(some)).collect();
        all.into_iter()
            .flat_map(|x| x.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    found.sort_by_key(|x| x.0);
    let mut out = vec![];
    let mut long = (0.0, String::new());
    for (_, parts) in found {
        let (parts, took) = parts?;
        if let Some(p) = parts.first().filter(|_| took > long.0) {
            long = (took, p.name.clone());
        }
        out.extend(parts);
    }
    say(&format!(
        "LOADED: the places of {} parts are known, the longest took {:.1} s: {}",
        out.len(),
        long.0,
        long.1
    ));
    // By what the plan's builder says that a buffer holds.
    let mut named = vec![];
    for (_, home, b) in &plans.plans[load].homes {
        let b = usize::try_from(b.0).map_err(|e| e.to_string())?;
        for (gpu, p) in places.iter().enumerate() {
            if let Some((lo, hi)) = p[b].filter(|x| x.0 < x.1) {
                named.push((
                    format!("{home:?}"),
                    Span {
                        gpu,
                        at: lo,
                        bytes: hi - lo,
                    },
                ));
            }
        }
    }
    Ok((out, named))
}

fn told(e: &mut Engine<'_, '_>, all: &[&Part]) -> R<Vec<Told>> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(THREADS));
    let mut sums = Digests::new(all.len(), HELD, threads);
    for (k, p) in all.iter().enumerate() {
        e.get_each(&p.runs, &mut |_, bytes| {
            sums.more(k, bytes);
            Ok(())
        })?;
    }
    let one = |(p, pieces): (&&Part, Vec<[u8; 32]>)| Told {
        name: p.name.clone(),
        cell: p.cell,
        gpu: p.runs.first().map_or(0, |x| x.gpu),
        bytes: p.bytes(),
        pieces,
    };
    Ok(all.iter().zip(sums.end()).map(one).collect())
}

/// What the load changed of the memory that its plan does not name, or names as a weight and leaves
/// between two of them.
fn outside(e: &mut Engine<'_, '_>, parts: &[Part], named: &[(String, Span)]) -> R<Vec<Span>> {
    let laid = locked(&FILLED).clone();
    if laid.is_empty() {
        say("LOADED: NOTHING OUTSIDE THE WEIGHTS WAS LOOKED AT: LOADED_PATTERN let no allocation have the pattern");
        return Ok(vec![]);
    }
    let first = e.first_row;
    let of = |(row, at, bytes): (u64, u64, u64)| Span {
        gpu: usize::try_from(row - first).unwrap_or(usize::MAX),
        at,
        bytes,
    };
    let laid = &joined(laid.into_iter().map(of).collect());
    say(&format!(
        "LOADED: {} bytes of the GPUs held {PATTERN:02x} before the load",
        laid.iter().map(|x| x.bytes).sum::<u64>()
    ));
    let weights = joined(parts.iter().flat_map(|p| p.runs.clone()).collect());
    let holds = |x: &Span| !super::ranges::both(&[*x], &weights).is_empty();
    let own: Vec<&(String, Span)> = named.iter().filter(|n| !holds(&n.1)).collect();
    let mut kinds: BTreeMap<(usize, &str), (usize, u64)> = BTreeMap::new();
    for (name, x) in &own {
        let kind = name.split('(').next().unwrap_or(name);
        let of = kinds.entry((x.gpu, kind)).or_default();
        *of = (of.0 + 1, of.1 + x.bytes);
    }
    for ((gpu, kind), (n, bytes)) in kinds {
        say(&format!(
            "LOADED: NOT LOOKED AT, GPU {gpu}: {n} of {kind}, {bytes} bytes, which the load plan names and which are no weight"
        ));
    }
    let own = joined(own.iter().map(|x| x.1).collect());
    let look = without(&without(laid, &weights), &own);
    let mut odd = vec![];
    e.get_each(&look, &mut |at, bytes| {
        odd.extend(not_as_laid(*at, bytes, PATTERN));
        Ok(())
    })?;
    say(&format!(
        "LOADED: {} bytes outside all weights were looked at, {} of them do not hold {PATTERN:02x} any more",
        look.iter().map(|x| x.bytes).sum::<u64>(),
        odd.iter().map(|x| x.bytes).sum::<u64>()
    ));
    Ok(odd)
}

/// `bytes` over the runs of `p`.
fn over(p: &Part, bytes: &[u8]) -> R<Vec<Bytes>> {
    let mut rest = bytes;
    let mut out = vec![];
    for x in &p.runs {
        let n = usize::try_from(x.bytes).map_err(|e| e.to_string())?;
        let (now, more) = rest.split_at_checked(n).ok_or("too few bytes for a part")?;
        out.push(Bytes {
            at: *x,
            bytes: now.to_vec(),
        });
        rest = more;
    }
    Ok(out)
}

fn bytes_of(e: &mut Engine<'_, '_>, p: &Part) -> R<Vec<u8>> {
    let mut out = vec![];
    e.get_each(&p.runs, &mut |_, x| {
        out.extend_from_slice(x);
        Ok(())
    })?;
    Ok(out)
}

/// The parts that were made, with their lines, and those that were not and that `there` does not
/// know by their names; `there` without those that were made nowhere. On a pretend card a part that
/// a kernel makes holds what stood there before the load; on a GPU each is made, or told as another
/// one.
fn made(
    parts: Vec<Part>,
    all: Vec<Told>,
    there: &mut Option<Vec<Told>>,
) -> (Vec<Part>, Vec<Told>, Vec<String>) {
    if crate::gpu::KERNELS_RUN {
        return (parts, all, vec![]);
    }
    // The pattern, or zeros where none was laid.
    let known = RefCell::new(BTreeMap::<(u8, usize), [u8; 32]>::new());
    let untouched = |t: &Told| {
        let whole = super::loaded::PIECE_OF_PART;
        let n = usize::try_from(t.bytes).unwrap_or(0);
        [PATTERN, 0].into_iter().any(|before| {
            // A length has one digest, and few lengths are asked for.
            let of = |n: usize| {
                let sum = || coral_tcb::digest::sha256(&vec![before; n]);
                *known.borrow_mut().entry((before, n)).or_insert_with(sum)
            };
            // Most parts are others from their first piece on.
            t.pieces.first() == Some(&of(n.min(whole)))
                && t.pieces[1..]
                    .iter()
                    .enumerate()
                    .all(|(k, p)| *p == of((n - (k + 1) * whole).min(whole)))
        })
    };
    let (not, made): (Vec<_>, Vec<_>) = parts.into_iter().zip(all).partition(|x| untouched(&x.1));
    say(&format!(
        "LOADED: NOT MADE HERE, no kernel runs: {} parts of {} bytes hold what stood there before the load, the first {:?}",
        not.len(),
        not.iter().map(|x| x.1.bytes).sum::<u64>(),
        not.first().map(|x| &x.1.name)
    ));
    // Of a part that is made on no GPU here the other program's line has nothing beside it.
    let some: BTreeSet<(&str, usize)> =
        made.iter().map(|x| (x.1.name.as_str(), x.1.cell)).collect();
    let nowhere = |t: &Told| {
        let is = |x: &(Part, Told)| x.1.name == t.name && x.1.cell == t.cell;
        !some.contains(&(t.name.as_str(), t.cell)) && not.iter().any(is)
    };
    let mut unknown = vec![];
    if let Some(there) = there {
        // On a GPU they are made, and have to have something beside them there.
        let knows = |x: &Told| {
            there.iter().any(|t| {
                let part = slice_of(&t.name).is_some_and(|s| s.0 == x.name);
                t.cell == x.cell && (t.name == x.name || part)
            })
        };
        let odd: BTreeSet<&str> = not
            .iter()
            .filter(|x| !knows(&x.1))
            .map(|x| x.1.name.as_str())
            .collect();
        unknown = odd
            .into_iter()
            .map(|x| format!("{x}: not made here, and the other program has no such part"))
            .collect();
        there.retain(|t| !nowhere(t));
    }
    let (parts, told) = made.into_iter().unzip();
    (parts, told, unknown)
}

/// **The three faults laid by hand**, each in one part and put back. `clean` are the lines without
/// them, one for each of `parts`, and `there` those that they are held against. The faults that
/// were not told by their weight's name, or that no weight of the checkpoint lets lay.
fn planted<'p>(
    e: &mut Engine<'_, '_>,
    parts: &'p [Part],
    clean: &[Told],
    there: &[Told],
) -> R<Vec<String>> {
    // The smallest will do: a fault is one of the cut, and the cut has the same text for all.
    let cut = |p: &&Part| p.name != p.weight;
    let last = parts.iter().filter(cut).chain(parts).max_by_key(|p| {
        let gpu = p.runs.first().map_or(0, |x| x.gpu);
        (cut(p), gpu, std::cmp::Reverse(p.bytes()))
    });
    // Two that have other bytes: in a checkpoint of zeros none do, and an exchange would show
    // nothing.
    let beside = |cell: usize| {
        let mut by: BTreeMap<&str, Vec<(&'p Part, &Told)>> = BTreeMap::new();
        for x in parts
            .iter()
            .zip(clean)
            .filter(|x| cut(&x.0) && x.0.cell == cell)
        {
            by.entry(&x.0.weight).or_default().push(x);
        }
        let two = |all: &Vec<(&'p Part, &Told)>| {
            let (a, own) = all[0];
            let other = |x: &&(&Part, &Told)| x.1.bytes == own.bytes && x.1.pieces != own.pieces;
            all.iter().find(other).map(|b| (a, b.0))
        };
        by.values().filter_map(two).min_by_key(|x| x.0.bytes())
    };
    let one = last.ok_or("no weight")?;
    let faults = [
        ("a byte of a part", Some((one, None))),
        (
            "a part in the place of another",
            beside(0).map(|(a, b)| (a, Some(b))),
        ),
        (
            "the scales of another part",
            beside(1).map(|(a, b)| (a, Some(b))),
        ),
    ];
    let mut out = vec![];
    for (what, laid) in faults {
        let Some((p, from)) = laid else {
            say(&format!(
                "LOADED: NOT PLANTED, {what}: no weight of this checkpoint has two such parts with other bytes"
            ));
            continue;
        };
        let own = bytes_of(e, p)?;
        let mut new = match from {
            Some(from) => bytes_of(e, from)?,
            None => own.clone(),
        };
        if from.is_none() {
            let middle = new.len() / 2;
            new[middle] ^= 1;
        }
        e.put(&over(p, &new)?)?;
        let now = told(e, &[p]);
        e.put(&over(p, &own)?)?;
        let there: Vec<Told> = there
            .iter()
            .filter(|t| t.name == p.name && t.cell == p.cell)
            .cloned()
            .collect();
        let said = unlike(&now?, &there)?;
        let sees =
            matches!(&said[..], [one] if one.starts_with(&p.name) && one.contains("other bytes"));
        say(&format!("LOADED: PLANTED, {what}, seen {sees}: {said:?}"));
        if !sees {
            out.push(format!("{what}: {} is not told", p.name));
        }
        let was = parts
            .iter()
            .position(|x| std::ptr::eq(x, p))
            .map(|k| &clean[k]);
        if told(e, &[p])?.first() != was {
            return Err(format!("{}: its own bytes are not back", p.name));
        }
    }
    Ok(out)
}

/// `parts`, and of each weight that lies whole on a GPU the parts that `there` has of it and nobody
/// here: they are cut out of the whole one, on the host.
fn with_the_others(mut parts: Vec<Part>, there: &[Told]) -> R<Vec<Part>> {
    let mut more = vec![];
    let named: BTreeSet<(&str, usize)> = parts.iter().map(|p| (p.name.as_str(), p.cell)).collect();
    let lacks: BTreeSet<(&str, usize)> = there
        .iter()
        .map(|t| (t.name.as_str(), t.cell))
        .filter(|t| !named.contains(t))
        .collect();
    for (name, cell) in lacks {
        let Some((weight, slice)) = slice_of(name) else {
            continue;
        };
        // Codes with scales are cut by blocks, which these numbers do not say: such a part stays
        // one that is not here.
        let coded = named.contains(&(weight, 1));
        for p in parts
            .iter()
            .filter(|p| !coded && p.name == weight && p.cell == cell)
        {
            more.push(Part {
                name: name.to_string(),
                weight: weight.to_string(),
                cell,
                runs: part_of(&p.runs, slice)?,
            });
        }
    }
    if !more.is_empty() {
        say(&format!(
            "LOADED: {} parts that the other program has by themselves are cut out of whole weights here",
            more.len()
        ));
    }
    parts.extend(more);
    Ok(parts)
}

/// The whole question, before the first step.
///
/// # Errors
/// A part that is another one than in the other program's file, a byte that the load changed
/// outside, a fault laid by hand that is not told, and the GPU's.
pub fn ask(e: &mut Engine<'_, '_>, to: &std::path::Path) -> R<()> {
    let start = std::time::Instant::now();
    let (parts, named) = parts(e)?;
    let odd = outside(e, &parts, &named)?;
    odd.iter().take(8).for_each(|x| {
        let near = named.iter().filter(|n| n.1.gpu == x.gpu && n.1.at <= x.at);
        let near = near
            .max_by_key(|n| n.1.at)
            .map_or("nothing", |n| n.0.as_str());
        say(&format!(
            "LOADED: CHANGED OUTSIDE: {x:x?}, the last place before it is {near}"
        ));
    });
    let mut there = match std::env::var_os("LOADED_AS") {
        None => None,
        Some(file) => {
            let text = std::fs::read_to_string(&file).map_err(|e| format!("LOADED_AS: {e}"))?;
            Some(text.lines().map(Told::of).collect::<R<Vec<_>>>()?)
        }
    };
    let parts = with_the_others(parts, there.as_deref().unwrap_or_default())?;
    say(&format!(
        "LOADED: {} parts are found after {:.1} s",
        parts.len(),
        start.elapsed().as_secs_f64()
    ));
    let read = std::time::Instant::now();
    let all: Vec<&Part> = parts.iter().collect();
    let clean = told(e, &all)?;
    say(&format!(
        "LOADED: their digests are taken after {:.1} s",
        start.elapsed().as_secs_f64()
    ));
    let (parts, clean, unknown) = made(parts, clean, &mut there);
    let bytes: u64 = clean.iter().map(|t| t.bytes).sum();
    say(&format!(
        "LOADED: {} parts of weights, {bytes} bytes, read in {:.1} s, {:.1} s with all before it",
        clean.len(),
        read.elapsed().as_secs_f64(),
        start.elapsed().as_secs_f64()
    ));
    let lines: String = clean.iter().map(|t| t.line() + "\n").collect();
    std::fs::write(to, lines).map_err(|e| format!("{}: {e}", to.display()))?;
    let missed = planted(e, &parts, &clean, there.as_deref().unwrap_or(&clean))?;
    let mut faults = match &there {
        None => {
            say("LOADED: COMPARED WITH NOTHING: no LOADED_AS");
            vec![]
        }
        Some(there) => unlike(&clean, there)?,
    };
    faults.extend(unknown);
    faults
        .iter()
        .take(40)
        .for_each(|x| say(&format!("LOADED: FAULT: {x}")));
    if faults.is_empty() && missed.is_empty() && odd.is_empty() {
        if there.is_some() {
            say(&format!(
                "LOADED: ALL {} PARTS AS IN THE OTHER PROGRAM, {bytes} bytes",
                clean.len()
            ));
        }
        return Ok(());
    }
    Err(format!(
        "LOADED: {} parts are others, {} places outside changed, not seen: {missed:?}",
        faults.len(),
        odd.len()
    ))
}
