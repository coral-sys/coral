//! The judge of a recorded run of the real session: the recording is cut into records by the plans'
//! events, the run is rebuilt on their occurrences, and the mirrors (the copies of the premises)
//! are evaluated on it.
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::Plans;
use coral_plan_ir::data::{ArgData, DeploymentData, DeviceKindData, FrameData, LaunchData, PlanData};
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_plan_ir::ids::BufferIx;
use crate::matching::{match_records_with, named, Expect, Matched, PlanList, RowEvent};
use crate::places::copies_placed;
use crate::mirrors::{
    complete_upto, evaluate, seen_upto_count, NamedFrame, OneFrame, PremiseRun, Report,
};
use crate::recording::{BackendCall, CallSpan, LaidOut, Recording, SubmitCall, Work};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::time::Instant;
use crate::print::launch_print;

/// The home host row.
pub const HOST: u64 = 0;

/// Each plan's events that have a launch on device row `dev`, in unit order. An event whose launch
/// there has a host row as its peer is expected as a copy ([`copy_expect`]), any other as a launch
/// of all its kernels. Host units launch on no device, so they are not listed.
pub fn lists(d: &DeploymentData, hosts: &[u64], dev: u64) -> Vec<PlanList> {
    let plan = |(q, p): (usize, &PlanData)| {
        let mut events = vec![];
        for (u, unit) in p.units.iter().enumerate() {
            for (j, e) in d.contracts[unit.contract.0 as usize]
                .events
                .iter()
                .enumerate()
            {
                let here: Vec<&LaunchData> =
                    e.launches.iter().filter(|l| l.device == dev).collect();
                if here.is_empty() {
                    continue;
                }
                let copy = here
                    .iter()
                    .find(|l| l.peer.is_some_and(|x| hosts.contains(&x)));
                let (expect, copies) = match copy {
                    Some(l) => (
                        copy_expect(&p.frame, l, hosts),
                        copy_buffer(&p.frame, l, dev),
                    ),
                    // A collective is packed whole on each of its devices, every device's part in
                    // contract order.
                    None => {
                        let all = e
                            .launches
                            .iter()
                            .map(|l| (l.kernel, l.device, launch_print(l)));
                        (Expect::Launch(all.collect()), None)
                    }
                };
                events.push(RowEvent {
                    unit: u as u32,
                    local: j as u32,
                    expect,
                    copies,
                });
            }
        }
        PlanList { plan: q, events }
    };
    d.plans.iter().enumerate().map(plan).collect()
}

/// A copy launch between a host row and the device: its arguments are the source and destination
/// pointers and the length in bytes. An upload reads a host buffer, a read-back writes one; the
/// length is known when it is a constant.
pub fn copy_expect(f: &FrameData, l: &LaunchData, hosts: &[u64]) -> Expect {
    let row = |b: &BufferIx| {
        let alloc = f.buffers.get(b.0 as usize).map(|x| x.alloc as usize);
        alloc.and_then(|a| f.allocs.get(a)).map(|a| a.device)
    };
    let on_host = |b: &BufferIx| row(b).is_some_and(|x| hosts.contains(&x));
    match l.args.as_slice() {
        [ArgData::Ptr { buffer: src, .. }, ArgData::Ptr { buffer: dst, .. }, ArgData::Scalar { value, .. }] =>
        {
            let constant = value.linear.terms.is_empty()
                && value.linear.stride_terms.is_empty()
                && value.words.is_empty();
            let len = constant.then(|| u64::try_from(value.linear.constant).unwrap_or(u64::MAX));
            match (on_host(src), on_host(dst)) {
                (true, false) => Expect::Upload(len),
                (false, true) => Expect::Read(len),
                _ => Expect::HostCopy,
            }
        }
        _ => Expect::HostCopy,
    }
}

/// The buffer on device row `dev` that a copy launch starts at: one of its pointers, with no
/// offset.
fn copy_buffer(f: &FrameData, l: &LaunchData, dev: u64) -> Option<u64> {
    l.args.iter().find_map(|a| match a {
        ArgData::Ptr { buffer, offset } => {
            let alloc = f
                .buffers
                .get(buffer.0 as usize)
                .and_then(|b| f.allocs.get(b.alloc as usize));
            let at = &offset.linear;
            let first = at.constant == 0
                && at.terms.is_empty()
                && at.stride_terms.is_empty()
                && offset.words.is_empty();
            (first && alloc.is_some_and(|x| x.device == dev)).then_some(buffer.0)
        }
        _ => None,
    })
}

/// Whether a packed frame fits plan `q`: each of its bases is on the device where the plan's frame
/// has that buffer, and the whole span of each buffer on device row `dev`, under the frame's
/// parameters, lies inside one allocation the backend gave (`buffers_aligned_in_allocations`, the
/// span part). A launch packed ahead of its record names no parameter and its frame gives none: a
/// parameter without a value has the top of its range, where the spans are longest.
pub fn frame_fits(
    d: &DeploymentData,
    dev: u64,
    given: &[CallSpan],
    q: usize,
    bases: &[(u64, u64, u64)],
    params: &[(u64, i64)],
) -> bool {
    let mut ints: Vec<i64> = d.plans[q].frame.params.iter().map(|p| p.1).collect();
    let n = params.iter().map(|p| p.0 as usize + 1).max().unwrap_or(0);
    ints.resize(n.max(ints.len()), 0);
    for &(k, v) in params {
        ints[k as usize] = v;
    }
    let Ok(sizes) = frame_sizes(&d.plans[q].frame, &ints) else {
        return false;
    };
    // Each base is on the row where the plan's frame has the buffer.
    let f = &d.plans[q].frame;
    let row = |b: u64| {
        f.buffers
            .get(b as usize)
            .and_then(|x| f.allocs.get(x.alloc as usize))
            .map(|a| a.device)
    };
    if bases.iter().any(|(b, x, _)| row(*b) != Some(*x)) {
        return false;
    }
    let device = bases.iter().filter(|(_, x, _)| *x == dev);
    device.into_iter().all(|&(b, dev, at)| {
        let Some(&(lo, hi)) = sizes.spans.get(b as usize) else {
            return false;
        };
        let len = u64::try_from(hi - lo).unwrap_or(u64::MAX);
        given
            .iter()
            .any(|g| g.device == dev && g.base <= at && at.saturating_add(len) <= g.base + g.len)
    })
}

/// The name of what [`kept_homes_once`] asks, in the output.
const KEPT_HOMES: &str = "one home for each kept allocation";

/// What [`kept_homes_once`] saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HomesAsked {
    /// The kept homes, each at one address.
    pub homes: usize,
    /// The records whose frame shows one.
    pub asked: usize,
}

/// Checks that each kept allocation, a buffer that outlives a record (a pool layer part, a weight),
/// is at one address of one device in every record of every plan. Two ranks that both hold one have
/// a home each. `Err`: the first home seen at two places. The bases are those that each of a
/// record's launches was packed with, by itself or in a graph.
pub fn kept_homes_once(plans: &Plans, rec: &Recording, m: &Matched) -> Result<HomesAsked, String> {
    // The weights' nodes: those whose host image a plan holds. A weight's device buffer is its
    // node's value.
    let weights: std::collections::HashSet<u64> = (plans.plans.iter())
        .flat_map(|p| p.homes.iter())
        .filter_map(|(_, h, _)| match h {
            Home::WholeWeight(n, _) => Some(*n),
            _ => None,
        })
        .collect();
    let is_kept = |h: &Home| match h {
        Home::Pool(_) => true,
        Home::Value(n, _) => weights.contains(n),
        _ => false,
    };
    // By the home and the rank that holds it: its device, its address and the first record that
    // showed them.
    let mut at: HashMap<(String, u64), ((u64, u64), usize)> = HashMap::new();
    // A pack call that several records replay shows each of them the same: it is read once a plan.
    let mut read: HashMap<(usize, usize), bool> = HashMap::new();
    let mut asked = 0;
    for (k, &(q, lo, hi)) in m.records.iter().enumerate() {
        let kept: HashMap<u64, (&Home, u64)> = plans.plans[q]
            .homes
            .iter()
            .filter(|x| is_kept(&x.1))
            .map(|(r, h, b)| (b.0, (h, *r)))
            .collect();
        let packs = rec.calls[lo..hi].iter().flat_map(|c| match c {
            BackendCall::Submit(s) => s.packs(),
            _ => &[],
        });
        // A record's launches most often pack_batch a frame: bases equal to the last launch's are
        // not read again.
        let mut last = None;
        let mut shows = false;
        for pack in packs {
            if let Some(shown) = read.get(&(q, *pack)) {
                shows |= *shown;
                continue;
            }
            let Some((bases, _)) = rec.frame(*pack) else {
                continue;
            };
            let shown = match last {
                Some((same, shown)) if same == bases => shown,
                _ => {
                    let mut shown = false;
                    for (b, dev, addr) in bases {
                        let Some((home, rank)) = kept.get(b) else {
                            continue;
                        };
                        shown = true;
                        let (at0, k0) = *at
                            .entry((format!("{home:?}"), *rank))
                            .or_insert(((*dev, *addr), k));
                        if at0 != (*dev, *addr) {
                            return Err(format!(
                                "kept home {home:?} of rank {rank}: record {k0} has it at {:#x} on device {}, record {k} (plan {q}) at {addr:#x} on device {dev}",
                                at0.1, at0.0
                            ));
                        }
                    }
                    shown
                }
            };
            last = Some((bases, shown));
            read.insert((q, *pack), shown);
            shows |= shown;
        }
        asked += usize::from(shows);
    }
    Ok(HomesAsked {
        homes: at.len(),
        asked,
    })
}

/// The name of what [`copies_placed`] asks, in the output.
const PLACES: &str = "a copy lands where its buffer is";

/// The name of what [`own_bytes`] asks, in the output.
const OWN_BYTES: &str = "a record uploads the bytes laid out for it";

/// Checks that a record uploads the bytes laid out for it, not another record's: each non-empty
/// upload of record `k` is a run of bytes within one of the host buffers that the session laid out
/// for its `k`-th record. That every buffer is uploaded, and only once, is not asked. Returns how
/// many whole records with an upload were asked (a record whose laid-out bytes were not kept is
/// not). `Err` names the first upload with other bytes, a record with nothing laid out, or a record
/// laid out for another plan.
pub fn own_bytes(rec: &Recording, m: &Matched) -> Result<usize, String> {
    let cut = m
        .partial
        .as_ref()
        .and_then(|p| p.plans.first().map(|q| (*q, p.first, rec.calls.len())));
    let mut asked = 0;
    for (k, (plan, lo, hi)) in m.records.iter().copied().chain(cut).enumerate() {
        let laid = rec
            .laid
            .get(k)
            .ok_or(format!("record {k}: nothing is kept as laid out for it"))?;
        let Some(parts) = &laid.parts else { continue };
        // A record cut short may begin several plans: only a whole one's plan is known.
        if k < m.records.len() && laid.plan != plan {
            return Err(format!(
                "record {k} is of plan {plan}, and the session laid out one of plan {}",
                laid.plan
            ));
        }
        let within = |x: &Vec<u8>| {
            parts
                .iter()
                .any(|p| p.windows(x.len()).any(|w| w == &x[..]))
        };
        let uploads = (rec.calls[lo..hi].iter().enumerate()).filter_map(|(i, c)| match c {
            BackendCall::Submit(SubmitCall {
                work: Work::Upload { bytes, .. },
                ..
            }) => Some((lo + i, bytes)),
            _ => None,
        });
        let uploads: Vec<(usize, &Vec<u8>)> = uploads.filter(|(_, x)| !x.is_empty()).collect();
        if let Some((call, bytes)) = uploads.iter().copied().find(|(_, x)| !within(x)) {
            let of = |x: &LaidOut| {
                x.parts
                    .as_ref()
                    .is_some_and(|p| p.iter().any(|p| p.windows(bytes.len()).any(|w| w == bytes)))
            };
            let whose: Vec<usize> = (0..rec.laid.len()).filter(|i| of(&rec.laid[*i])).collect();
            return Err(format!(
                "record {k}: the upload at call {call} has {} bytes that were not laid out for it; records {whose:?} have them",
                bytes.len()
            ));
        }
        asked += usize::from(k < m.records.len() && !uploads.is_empty());
    }
    Ok(asked)
}

/// The deployment's host rows (the home row and the reading row).
pub fn hosts_of(d: &DeploymentData) -> Vec<u64> {
    let devices = d.devices.iter().enumerate();
    devices
        .filter(|(_, x)| matches!(x.kind, DeviceKindData::Host))
        .map(|(i, _)| i as u64)
        .collect()
}

/// What one run's recording gave: its records, the run rebuilt on their occurrences, the verdicts,
/// and the lines to print.
pub struct JudgedRun {
    /// The device row it is of.
    pub device: u64,
    /// The recording.
    pub recording: Recording,
    /// Its records.
    pub matched: Matched,
    /// The run rebuilt.
    pub run: PremiseRun,
    /// The verdicts.
    pub report: Report,
    /// What to print: the run's line, and the kept homes'.
    pub lines: Vec<String>,
}

/// The run of `cut`, a recording of device row `dev` whose submissions have the occurrences that
/// `matched` gives them ([`named`]), rebuilt with what the plans of `d` list for each record: what
/// the mirrors are asked of.
pub fn rebuilt(
    d: &DeploymentData,
    dev: u64,
    cut: &Recording,
    matched: &Matched,
) -> Result<PremiseRun, String> {
    let hosts = hosts_of(d);
    let plan_lists = lists(d, &hosts, dev);
    let mut run = PremiseRun::of(&[(dev, cut)], hosts)?;
    run.records = matched.record_calls(dev);
    run.cut = matched.partial.as_ref().map(|p| (dev, p.first));
    let rows = (0..d.devices.len() as u64).filter(|x| *x != dev && !run.hosts.contains(x));
    let reads: HashSet<usize> = rows
        .flat_map(|x| lists(d, &run.hosts, x))
        .filter(|p| p.events.iter().any(|e| matches!(e.expect, Expect::Read(_))))
        .map(|p| p.plan)
        .collect();
    run.read_elsewhere = matched.records.iter().any(|r| reads.contains(&r.0));
    let both = |p: &PlanList| {
        let has = |is: fn(&Expect) -> bool| p.events.iter().any(|e| is(&e.expect));
        has(|e| matches!(e, Expect::HostCopy))
            || has(|e| matches!(e, Expect::Upload(_))) && has(|e| matches!(e, Expect::Read(_)))
    };
    let both: HashSet<usize> = plan_lists
        .iter()
        .filter(|p| both(p))
        .map(|p| p.plan)
        .collect();
    run.copies_one_way =
        !matched.records.is_empty() && !matched.records.iter().any(|r| both.contains(&r.0));
    let own = |x: &u64| *x == dev || run.hosts.contains(x);
    run.frames
        .iter_mut()
        .for_each(|f| f.bases.retain(|(_, x, _)| own(x)));
    matched.bind_launches(&plan_lists, &mut run);
    Ok(run)
}

/// Cuts `recording`, what device row `dev` was given in a finished run of deployment `d`, into
/// records by the plans, rebuilds the run on their occurrences and evaluates the mirrors. `plans`,
/// when given, adds two checks: one home for each kept allocation ([`kept_homes_once`]) and each
/// copy with a host at its buffer's place ([`copies_placed`]). A recording that keeps what was laid
/// out is also asked for [`own_bytes`]. `read_to_end` says every client was read to its end, so
/// every record must be seen complete. `Err` says what is wrong, for example a stretch that fits no
/// plan, a premise that failed (none is expected to), or a premise that no record of the run gave
/// anything to judge. A frame names the buffers of every device, and this recording has the memory
/// of one: the others' are judged in their own runs.
pub fn judge_on(
    label: &str,
    dev: u64,
    recording: Recording,
    d: &DeploymentData,
    plans: Option<&Plans>,
    read_to_end: bool,
) -> Result<JudgedRun, String> {
    let hosts = hosts_of(d);
    if !hosts.contains(&HOST) {
        return Err(format!(
            "{label}: the home row {HOST} is no host: {hosts:?}"
        ));
    }
    let given: Vec<CallSpan> = (recording.calls.iter())
        .filter_map(|c| match c {
            BackendCall::Alloc { got, .. } => *got,
            _ => None,
        })
        .collect();
    // A record's launches pack_batch its frame: each (plan, frame) is judged once.
    type Key = (usize, Vec<(u64, u64, u64)>, Vec<(u64, i64)>);
    let memo: RefCell<HashMap<Key, bool>> = RefCell::new(HashMap::new());
    let fits = |q: usize, bases: &[(u64, u64, u64)], params: &[(u64, i64)]| {
        let key = (q, bases.to_vec(), params.to_vec());
        let known = memo.borrow().get(&key).copied();
        known.unwrap_or_else(|| {
            let ok = frame_fits(d, dev, &given, q, bases, params);
            memo.borrow_mut().insert(key, ok);
            ok
        })
    };
    let start = Instant::now();
    let plan_lists = lists(d, &hosts, dev);
    let matched = match_records_with(&recording, &plan_lists, 0, &fits);
    let took = start.elapsed();
    if let Some(f) = &matched.finding {
        return Err(format!(
            "{label}: logs_ordered: the session's submissions do not follow the plans: {f}"
        ));
    }
    let mut lines = vec![];
    if let Some(p) = &matched.partial {
        lines.push(format!(
            "{label}: the recording ends inside record {}: {} events handed over from call {}, the start of plan(s) {:?}",
            p.k, p.submitted, p.first, p.plans
        ));
    }
    let run = rebuilt(d, dev, &named(&recording, &matched), &matched)?;
    let mut report = evaluate(&run);
    let first = lines.len();
    lines.push(format!(
        "{label}: the session saw {} of {} records (seen_upto is asked of a run with saw calls); run_is_built was asked of {} launches, {} of them in {} replays",
        seen_upto_count(&run),
        run.records.len(),
        run.launches.len(),
        run.launches.iter().filter(|l| l.replay).count(),
        run.replays.len()
    ));
    report
        .expect_failing(&[])
        .map_err(|e| format!("{label}: {e}"))?;
    let mut uncompared = None;
    if let Some(plans) = plans {
        let n = kept_homes_once(plans, &recording, &matched)
            .map_err(|e| format!("{label}: {KEPT_HOMES}: {e}"))?;
        lines.push(format!(
            "{label}: {KEPT_HOMES}: {} kept homes (pool parts, weights), each at one address of one device",
            n.homes
        ));
        report.count(KEPT_HOMES, n.asked, None);
        let n = copies_placed(d, plans, dev, &recording, &matched)
            .map_err(|e| format!("{label}: {PLACES}: {e}"))?;
        if !n.unnamed.is_empty() {
            uncompared = Some(format!(
                "{label}: {PLACES}: asked of {} of {} records; no launch shows where the copies of the others start: {:?}",
                n.asked,
                matched.records.len(),
                n.unnamed
            ));
        }
        if n.by_row > 0 {
            report
                .not_evaluated
                .push((PLACES, "which row of its table an update writes: the parameters of the records were not kept"));
        }
        lines.push(format!(
            "{label}: {PLACES}: {} copies were asked only for the start of a row",
            n.by_row
        ));
        report.count(PLACES, n.asked, None);
    }
    // Without the bytes laid out, it is not asked, and the lines say so.
    let kept = recording.laid.iter().any(|l| l.parts.is_some());
    let n = if kept {
        own_bytes(&recording, &matched).map_err(|e| format!("{label}: {OWN_BYTES}: {e}"))?
    } else {
        0
    };
    report.count(
        OWN_BYTES,
        n,
        (!kept).then_some("the recording keeps no bytes laid out for a record"),
    );
    // The run's line comes first and is written last, once everything that was not evaluated is
    // known.
    let doubt = |why: &str| {
        matched
            .ambiguous
            .iter()
            .filter(|a| a.1.starts_with(why))
            .count()
    };
    let line = format!(
        "{label}: {} backend calls, {} records (matched in {took:?}): {}; ambiguous records: {} with two equal events, {} with a shorter plan as prefix",
        recording.calls.len(),
        matched.records.len(),
        report.line(),
        doubt("two"),
        doubt("a shorter")
    );
    lines.insert(first, line);
    lines.push(format!("{label}: {}", report.asked_line()));
    report.expect_asked().map_err(|e| format!("{label}: {e}"))?;
    // A copy that was compared with no place is not known to be right: the run is refused.
    if let Some(why) = uncompared {
        return Err(why);
    }
    if read_to_end && matched.partial.is_none() && complete_upto(&run) != run.records.len() {
        return Err(format!(
            "{label}: every client was read to its end and a record was never seen complete"
        ));
    }
    if run.frames.is_empty() || run.given.is_empty() {
        return Err(format!("{label}: the session packed and allocated nothing"));
    }
    Ok(JudgedRun {
        device: dev,
        recording,
        matched,
        run,
        report,
        lines,
    })
}

/// What several devices' runs of one session give together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevicesAgree {
    /// The records that every device has whole.
    pub records: usize,
    /// How many of them, from the first, the session saw on every device (`seen_upto`).
    pub seen: usize,
    /// How many, from the first, were seen complete on every device (`invocations_complete`).
    pub complete: usize,
    /// The records whose frames were compared: launches of more than one device show them.
    pub frames: usize,
}

/// The devices' runs of one session, each judged on its own row ([`judge_on`]), against each other:
/// record `k` is one plan's on every device, and no device's count of whole records differs from
/// the first device's by more than one (a run ends inside a record). All frames of record `k`, on
/// every device, of launches by themselves and in graphs, agree on each parameter and each device
/// buffer that two of them have (a host buffer may differ: a graph is captured ahead of the
/// record's slots). What only one device's frames have is compared with nothing. Each device has a
/// recording of its own, so nothing is said of the order of two devices' calls.
pub fn join(runs: &[JudgedRun]) -> Result<DevicesAgree, String> {
    let [first, rest @ ..] = runs else {
        return Err("no device's run".to_string());
    };
    let records = runs
        .iter()
        .map(|r| r.matched.records.len())
        .min()
        .unwrap_or(0);
    // Against the longest run, so that any two runs differ by no more than one record.
    let longest = rest.iter().fold(first, |a, b| {
        if b.matched.records.len() > a.matched.records.len() {
            b
        } else {
            a
        }
    });
    for r in runs {
        if longest.matched.records.len() - r.matched.records.len() > 1 {
            return Err(format!(
                "device {} has {} records and device {} has {}",
                longest.device,
                longest.matched.records.len(),
                r.device,
                r.matched.records.len()
            ));
        }
        for (k, (a, b)) in longest
            .matched
            .records
            .iter()
            .zip(&r.matched.records)
            .enumerate()
        {
            if a.0 != b.0 {
                return Err(format!(
                    "record {k} is of plan {} on device {} and of plan {} on device {}",
                    a.0, longest.device, b.0, r.device
                ));
            }
        }
    }
    // Each record's frame so far, and the devices that showed it.
    let mut all: HashMap<u64, (OneFrame, HashSet<u64>)> = HashMap::new();
    for r in runs {
        let mut last = None;
        for l in &r.run.launches {
            let Some(BackendCall::Submit(s)) = r.recording.calls.get(l.call) else {
                continue;
            };
            let pack = s.packs().get(l.part);
            let (Some(k), Some(frame)) = (l.record, pack.and_then(|p| r.recording.frame(*p)))
            else {
                continue;
            };
            if last == Some((k, frame)) {
                continue;
            }
            last = Some((k, frame));
            let on_device = |x: &&(u64, u64, u64)| !r.run.hosts.contains(&x.1);
            let shows = NamedFrame {
                places: frame.0.iter().filter(on_device).copied().collect(),
                values: frame.1.to_vec(),
            };
            let (one, by) = all.entry(k).or_default();
            one.meet(&shows, r.device as usize)
                .map_err(|why| format!("record {k} was packed with two frames: {why} (devices)"))?;
            by.insert(r.device);
        }
    }
    let least = |f: fn(&PremiseRun) -> usize| runs.iter().map(|r| f(&r.run)).min().unwrap_or(0);
    let frames = all.values().filter(|x| x.1.len() > 1).count();
    Ok(DevicesAgree {
        records,
        seen: least(seen_upto_count),
        complete: least(complete_upto),
        frames,
    })
}
