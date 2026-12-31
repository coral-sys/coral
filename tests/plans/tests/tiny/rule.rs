//! The point-by-point sourcing rule, evaluated on kept runs of the
//! simulated device. For every fact about a kept value at a record k's entry and every point whose
//! guards hold at k's entry memory, some earlier record j has an exit fact and a point with: guards
//! that hold at j's exit memory; the same codec, cells, widths and lane; the same address for every
//! cell; the same name (node, step, element) under k's and j's names; and no record strictly
//! between j and k stored a byte of those cells. Shared by the tiny and the block test targets.
use crate::support::Ran;
use coral_plan_analysis::args::{affine_at, linear_at, DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_planner_lm::plan::visit::assert_key;
use coral_plan_ir::data::{
    AffineData, AssertData, DeploymentData, LinearData, TargetData, VarData, ViewData,
};
use coral_test_plans::plain::Plain;
use coral_tester_facts::int_facts::guards_at;
use std::collections::{BTreeMap, HashMap, HashSet};
use coral_plan_ir::data::kind_width;

/// A step's number; the load step is 0.
pub type Step = u64;
/// One record's names: (group, index) to step.
pub type Names = BTreeMap<(i64, i64), Step>;
/// A point's name: node (base, sub), step, element.
type Name = ((u64, u64), Step, i64);
/// A point's cells: device, address, width.
type Cells = Vec<(u64, i64, u64)>;
/// One run's exit points over kept values, by their cells: codec, lane and name.
type Sources = HashMap<Cells, Vec<(u64, i64, Name)>>;

pub fn memory(pieces: &[(u64, u64, Vec<u8>)]) -> ByteMemory {
    let mut m = ByteMemory::empty();
    for (device, at, bytes) in pieces {
        m.replace(
            DeviceAddr {
                device: *device,
                offset: *at,
            },
            bytes.clone(),
        );
    }
    m
}

/// A set of device bytes, as ranges in order that neither meet nor touch: device, first byte, the
/// byte after the last.
pub struct Bytes(Vec<(u64, i64, i64)>);

impl Bytes {
    /// The union of these ranges.
    fn of(mut ranges: Vec<(u64, i64, i64)>) -> Bytes {
        ranges.retain(|(_, lo, hi)| lo < hi);
        ranges.sort_unstable();
        let mut out: Vec<(u64, i64, i64)> = vec![];
        for (d, lo, hi) in ranges {
            match out.last_mut() {
                Some(last) if last.0 == d && lo <= last.2 => last.2 = last.2.max(hi),
                _ => out.push((d, lo, hi)),
            }
        }
        Bytes(out)
    }

    /// Whether the set holds one of the `len` bytes from `lo` of device `d`.
    fn meets(&self, d: u64, lo: i64, len: i64) -> bool {
        // The first range that ends after `lo`.
        let i = self.0.partition_point(|r| (r.0, r.2) <= (d, lo));
        len > 0 && self.0.get(i).is_some_and(|r| r.0 == d && r.1 < lo + len)
    }
}

#[test]
fn a_set_of_bytes_holds_its_ranges_and_no_other_byte() {
    // Out of order, overlapping, touching, empty, and the same numbers on another device.
    let ranges = vec![
        (1, 10, 14),
        (0, 5, 8),
        (1, 12, 16),
        (1, 16, 18),
        (0, 7, 7),
        (0, 20, 21),
    ];
    let one_by_one: HashSet<(u64, i64)> = ranges
        .iter()
        .flat_map(|(d, lo, hi)| (*lo..*hi).map(|b| (*d, b)))
        .collect();
    let set = Bytes::of(ranges);
    assert_eq!(set.0, [(0, 5, 8), (0, 20, 21), (1, 10, 18)]);
    for d in 0..3 {
        for lo in 0..25 {
            for len in 0..6 {
                let any = (lo..lo + len).any(|b| one_by_one.contains(&(d, b)));
                assert_eq!(
                    set.meets(d, lo, len),
                    any,
                    "device {d}, {len} bytes from {lo}"
                );
            }
        }
    }
}

/// The bytes a run stored: the write units of every event's write views at the points whose guards
/// hold (evaluated at the run's end, where its tables and lengths are), and every byte that
/// changed. A store of the bytes already there counts.
pub fn stored(d: &DeploymentData, r: &Ran) -> Bytes {
    let mut out = vec![];
    let m = memory(&r.exit);
    for unit in &d.plans[r.plan].units {
        for ev in &d.contracts[unit.contract.0 as usize].events {
            for w in &ev.writes {
                for pt in points(&r.args, w) {
                    if guards_at(&m, &r.args, &pt, &w.guards) != Some(true) {
                        continue;
                    }
                    for c in &w.write_units {
                        let off = affine_at(&m, &r.args, &pt, &c.offset)
                            .expect("a write unit's offset evaluates");
                        let base = &r.args.base[c.buffer.0 as usize];
                        let at = base.offset as i64 + off;
                        out.push((base.device, at, at + c.width as i64));
                    }
                }
            }
        }
    }
    for ((d, at, a), (_, _, b)) in r.entry.iter().zip(&r.exit) {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            if x != y {
                let at = (at + i as u64) as i64;
                out.push((*d, at, at + 1));
            }
        }
    }
    Bytes::of(out)
}

/// Every point of a view's box at `args`.
pub fn points(args: &RealArgs, v: &ViewData) -> Vec<Vec<i64>> {
    let n: Vec<i64> = v
        .bounds
        .iter()
        .map(|b| linear_at(args, &[], b).expect("a bound evaluates"))
        .collect();
    let mut out = vec![];
    if n.iter().any(|x| *x <= 0) {
        return out;
    }
    let mut pt = vec![0i64; n.len()];
    loop {
        out.push(pt.clone());
        let mut i = n.len();
        loop {
            if i == 0 {
                return out;
            }
            i -= 1;
            pt[i] += 1;
            if pt[i] < n[i] {
                break;
            }
            pt[i] = 0;
        }
    }
}

/// What a point of a fact is, when its guards hold: its cells, codec, lane and name (none when the
/// names have no key).
struct PointAccess {
    cells: Cells,
    codec: u64,
    lane: i64,
    name: Option<Name>,
}

fn point_access(
    m: &ByteMemory,
    args: &RealArgs,
    names: &Names,
    v: &ViewData,
    t: &TargetData,
    pt: &[i64],
) -> Result<Option<PointAccess>, String> {
    match guards_at(m, args, pt, &v.guards) {
        None => return Err(format!("a guard does not evaluate at {pt:?}")),
        Some(false) => return Ok(None),
        Some(true) => {}
    }
    let mut cells = vec![];
    for c in &v.cells {
        let off = affine_at(m, args, pt, &c.offset)
            .ok_or(format!("a cell offset does not evaluate at {pt:?}"))?;
        let base = &args.base[c.buffer.0 as usize];
        cells.push((base.device, base.offset as i64 + off, c.width));
    }
    let lane = linear_at(args, pt, &v.lane).ok_or("the lane does not evaluate")?;
    let ev = |a: &AffineData| {
        affine_at(m, args, pt, a).ok_or(format!("a name part does not evaluate at {pt:?}"))
    };
    let (g, i, e) = (ev(&t.group)?, ev(&t.index)?, ev(&t.element)?);
    let name = names
        .get(&(g, i))
        .map(|s| ((t.node.base.0, t.node.sub), *s, e));
    Ok(Some(PointAccess {
        cells,
        codec: v.codec,
        lane,
        name,
    }))
}

/// What the rule reads of one run under its names: at its entry the points over kept values, for
/// later records its exit points over them and the bytes it stored.
pub struct Seen {
    plan: usize,
    /// By fact number and point: each point whose guards hold, or why one does not evaluate.
    entry: Vec<(usize, Vec<i64>, Result<PointAccess, String>)>,
    sources: Sources,
    stored: Bytes,
}

/// Run `r` under the names `names`. `kept_facts(plan, exit)` lists the plan's facts about kept
/// values on one side, by number.
pub fn seen(
    d: &DeploymentData,
    kept_facts: &dyn Fn(usize, bool) -> Vec<usize>,
    r: &Ran,
    names: &Names,
) -> Seen {
    let (m, mut entry) = (memory(&r.entry), vec![]);
    for (i, v, t) in facts(d, &kept_facts(r.plan, false), r.plan, false) {
        for pt in points(&r.args, v) {
            if let Some(a) = point_access(&m, &r.args, names, v, t, &pt).transpose() {
                entry.push((i, pt, a));
            }
        }
    }
    let (m, mut sources) = (memory(&r.exit), Sources::new());
    for (_, v, t) in facts(d, &kept_facts(r.plan, true), r.plan, true) {
        for pt in points(&r.args, v) {
            if let Ok(Some(PointAccess {
                cells,
                codec,
                lane,
                name: Some(name),
            })) = point_access(&m, &r.args, names, v, t, &pt)
            {
                sources.entry(cells).or_default().push((codec, lane, name));
            }
        }
    }
    Seen {
        plan: r.plan,
        entry,
        sources,
        stored: stored(d, r),
    }
}

/// Every record's points that have no source, as one line each (at most `max` lines; the count in
/// the last). `runs` are the kept runs in order.
pub fn unsourced(runs: &[&Seen], max: usize) -> Vec<String> {
    let kept = |cells: &Cells, j: usize, k: usize| {
        (j + 1..k).all(|r| {
            cells
                .iter()
                .all(|(d, a, w)| !runs[r].stored.meets(*d, *a, *w as i64))
        })
    };
    let (mut out, mut count) = (vec![], 0);
    for (k, r) in runs.iter().enumerate() {
        for (i, pt, a) in &r.entry {
            let why = match a {
                Err(e) => Some(e.clone()),
                Ok(PointAccess { name: None, .. }) => Some("no name".to_string()),
                Ok(PointAccess {
                    name: Some(name),
                    cells,
                    codec,
                    lane,
                }) => {
                    let ok = (0..k).rev().any(|j| {
                        runs[j].sources.get(cells).is_some_and(|s| {
                            s.iter()
                                .any(|(c, l, n)| c == codec && l == lane && n == name)
                        }) && kept(cells, j, k)
                    });
                    (!ok).then(|| format!("no source for {name:?} at {cells:?}"))
                }
            };
            if let Some(why) = why {
                count += 1;
                if out.len() < max {
                    out.push(format!(
                        "run {k} (plan {}) entry fact {i} point {pt:?}: {why}",
                        r.plan
                    ));
                }
            }
        }
    }
    if count > out.len() {
        out.push(format!("... {count} in all"));
    }
    out
}

/// The facts numbered `which` of a plan's side, as views and targets (each a `Stores` fact).
fn facts<'d>(
    d: &'d DeploymentData,
    which: &[usize],
    plan: usize,
    exit: bool,
) -> Vec<(usize, &'d ViewData, &'d TargetData)> {
    let p = &d.plans[plan];
    let all = if exit { &p.exit } else { &p.entry };
    which
        .iter()
        .map(|i| match &all[*i] {
            AssertData::Stores { view, target } => (*i, view, target),
            _ => panic!("a kept value's fact is a Stores fact"),
        })
        .collect()
}

/// `bases_aligned` (half of `buffers_aligned_in_allocations`) on every run: each buffer of the
/// run's plan frame whose allocation is on a device row that is not a host starts at a multiple
/// of 256. One line per buffer that does not.
pub fn unaligned(d: &DeploymentData, ran: &[Ran]) -> Vec<String> {
    let mut out = vec![];
    for (k, r) in ran.iter().enumerate() {
        let frame = &d.plans[r.plan].frame;
        for (b, buf) in frame.buffers.iter().enumerate() {
            let dev = frame.allocs[buf.alloc as usize].device;
            let host = matches!(
                d.devices[dev as usize].kind,
                coral_plan_ir::data::DeviceKindData::Host
            );
            if !host && r.args.base[b].offset % 256 != 0 {
                out.push(format!(
                    "run {k} (plan {}) buffer {b} on device {dev} starts at {}",
                    r.plan, r.args.base[b].offset
                ));
            }
        }
    }
    out
}

/// The run's integer entry facts (every fact but a `Stores` one) hold at its entry memory with its
/// arguments, by the testers' `ints_ok` (`coral-tester-facts`). One line per run where they do not.
pub fn entry_ints_failing(d: &DeploymentData, ran: &[Ran]) -> Vec<String> {
    let mut out = vec![];
    for (k, r) in ran.iter().enumerate() {
        let ints: Vec<AssertData> = d.plans[r.plan]
            .entry
            .iter()
            .filter(|a| !matches!(a, AssertData::Stores { .. }))
            .cloned()
            .collect();
        if let Err(e) = coral_tester_facts::int_facts::ints_ok(&ints, &memory(&r.entry), &r.args) {
            out.push(format!("run {k} (plan {}): {e:?}", r.plan));
        }
    }
    out
}

/// The bounds, the affine terms and the rank of an integer fact (`AllHold`, `Distinct`); `None` for
/// another kind.
fn int_parts(a: &AssertData) -> Option<(u64, Vec<&LinearData>, Vec<&AffineData>)> {
    match a {
        AssertData::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } => Some((
            *rank,
            bounds.iter().collect(),
            guards.iter().chain([conclusion]).collect(),
        )),
        AssertData::Distinct {
            rank,
            bounds,
            guards,
            value,
        } => Some((
            *rank,
            bounds.iter().collect(),
            guards.iter().chain([value]).collect(),
        )),
        _ => None,
    }
}

/// The parameters a linear term reads.
fn params_of(l: &LinearData, out: &mut Vec<u64>) {
    for (_, v) in &l.terms {
        if let VarData::Param(p) = v {
            out.push(p.0);
        }
    }
    for (_, p) in &l.stride_terms {
        out.push(*p);
    }
}

/// `int_carry_ok` on the runs: for every run k > 0 and every integer entry fact of its plan, some
/// earlier run j has an exit fact equal to it word for word (`assert_key`), the parameters and
/// buffer bases it reads are equal in j and k, and no run strictly between stored a byte of a word
/// it reads over its box (evaluated with j's arguments). At most `max` lines.
pub fn int_uncarried(d: &DeploymentData, ran: &[Ran], max: usize) -> Vec<String> {
    let stores: Vec<Bytes> = ran.iter().map(|r| stored(d, r)).collect();
    let mut out = vec![];
    for k in 1..ran.len() {
        for (x, a) in d.plans[ran[k].plan].entry.iter().enumerate() {
            if matches!(a, AssertData::Stores { .. }) {
                continue;
            }
            let Some((rank, bounds, affines)) = int_parts(a) else {
                out.push(format!(
                    "run {k} entry fact {x}: an integer fact of a kind this check does not read"
                ));
                continue;
            };
            let key = assert_key(&a.plain());
            let (mut params, mut buffers) = (vec![], vec![]);
            bounds.iter().for_each(|l| params_of(l, &mut params));
            for f in &affines {
                params_of(&f.linear, &mut params);
                for (_, w) in &f.words {
                    params_of(&w.index, &mut params);
                    buffers.push(w.buffer.0 as usize);
                }
            }
            let agree = |j: usize| {
                params
                    .iter()
                    .all(|p| ran[j].args.ints[*p as usize] == ran[k].args.ints[*p as usize])
                    && buffers
                        .iter()
                        .all(|b| ran[j].args.base[*b] == ran[k].args.base[*b])
            };
            // The bytes of every word the fact reads over its box, at j's arguments.
            let words = |j: usize| -> Option<Bytes> {
                let args = &ran[j].args;
                let lane = LinearData {
                    constant: 0,
                    terms: vec![],
                    stride_terms: vec![],
                };
                let bounds = bounds.iter().map(|b| clone_lin(b)).collect();
                let v = ViewData {
                    rank,
                    bounds,
                    guards: vec![],
                    cells: vec![],
                    write_units: vec![],
                    codec: 0,
                    lane,
                };
                let mut fp = vec![];
                for pt in points(args, &v) {
                    for f in &affines {
                        for (_, w) in &f.words {
                            let at = args.base[w.buffer.0 as usize].offset as i64
                                + linear_at(args, &pt, &w.index)? * kind_width(&w.kind) as i64;
                            fp.push((
                                args.base[w.buffer.0 as usize].device,
                                at,
                                at + kind_width(&w.kind) as i64,
                            ));
                        }
                    }
                }
                Some(Bytes::of(fp))
            };
            let ok = (0..k).rev().any(|j| {
                d.plans[ran[j].plan]
                    .exit
                    .iter()
                    .any(|y| assert_key(&y.plain()) == key)
                    && agree(j)
                    && words(j).is_some_and(|fp| {
                        (j + 1..k).all(|r| {
                            fp.0.iter()
                                .all(|(d, lo, hi)| !stores[r].meets(*d, *lo, hi - lo))
                        })
                    })
            });
            if !ok {
                out.push(format!(
                    "run {k} (plan {}) entry fact {x} is not carried: {key}",
                    ran[k].plan
                ));
                if out.len() >= max {
                    return out;
                }
            }
        }
    }
    out
}

fn clone_lin(l: &LinearData) -> LinearData {
    l.clone()
}

/// Each buffer of a run's frame: its device, first byte and number of bytes (its tiles at the run's
/// parameters).
fn spans(d: &DeploymentData, r: &Ran) -> Vec<(u64, i64, i64)> {
    let frame = &d.plans[r.plan].frame;
    frame
        .buffers
        .iter()
        .enumerate()
        .map(|(b, buf)| {
            let tiles = &frame.allocs[buf.alloc as usize].tiles
                [buf.first as usize..(buf.first + buf.count) as usize];
            let len: i64 = tiles
                .iter()
                .map(|t| coral_test_plans::tiny::record::value(t, &r.args.ints))
                .sum();
            (
                frame.allocs[buf.alloc as usize].device,
                r.args.base[b].offset as i64,
                len,
            )
        })
        .collect()
}

/// `buffers_aligned_in_allocations`, in-one-allocation half: every buffer of a run's frame on a
/// device row that is not a host lies inside one piece of memory the simulated backend gave the run
/// (`Machine`'s pieces). One line per buffer that does not.
pub fn outside_given(d: &DeploymentData, ran: &[Ran]) -> Vec<String> {
    let mut out = vec![];
    for (k, r) in ran.iter().enumerate() {
        for (b, (dev, lo, len)) in spans(d, r).into_iter().enumerate() {
            if matches!(
                d.devices[dev as usize].kind,
                coral_plan_ir::data::DeviceKindData::Host
            ) || len == 0
            {
                continue;
            }
            let inside = r.entry.iter().any(|(pd, start, bytes)| {
                *pd == dev && *start as i64 <= lo && lo + len <= *start as i64 + bytes.len() as i64
            });
            if !inside {
                out.push(format!(
                    "run {k} (plan {}) buffer {b}: [{lo}, {}) on device {dev} is in no one piece",
                    r.plan,
                    lo + len
                ));
            }
        }
    }
    out
}

/// `addresses_apart` over all runs: two buffers on different devices of one node share no address
/// number. One line per pair that does (at most `max`).
pub fn addresses_shared(d: &DeploymentData, ran: &[Ran], max: usize) -> Vec<String> {
    let mut all: Vec<(u64, i64, i64)> = ran
        .iter()
        .flat_map(|r| spans(d, r))
        .filter(|s| s.2 > 0)
        .collect();
    all.sort();
    all.dedup();
    let mut out = vec![];
    for (i, a) in all.iter().enumerate() {
        for b in &all[i + 1..] {
            let same_node = d.devices[a.0 as usize].node == d.devices[b.0 as usize].node;
            if a.0 != b.0 && same_node && a.1 < b.1 + b.2 && b.1 < a.1 + a.2 {
                out.push(format!(
                    "device {} [{}, {}) and device {} [{}, {})",
                    a.0,
                    a.1,
                    a.1 + a.2,
                    b.0,
                    b.1,
                    b.1 + b.2
                ));
                if out.len() >= max {
                    return out;
                }
            }
        }
    }
    out
}
