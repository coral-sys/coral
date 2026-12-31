//! Plain-Rust copies of the core's premises, evaluated on a rebuilt run. Each names the core
//! definition it copies (file and name) and the digest of that definition's text when it was
//! copied: `definitions_are_the_copied_ones` in this crate's tests fails when a definition changes,
//! so its copy is looked at again. What a recording cannot show (ghost host evidence, a `Saw`'s
//! occurrences, the plan's happens-before) is reported as not evaluated, never as passed.
use crate::recording::{BackendCall, CallSpan, Ended, NamedParts, Occurrence, Recording, Work};
use crate::run::{logs, Logs, LaneOrder};
use coral_collections::ragged::Ragged;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Where a copied definition stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Digest {
    /// On main: the FNV-1a digest of its text (from `pub open spec fn` to the closing brace) when
    /// it was copied.
    Main(u64),
    /// Only in this open pull request, so no digest is compared: the copy may be older than it.
    /// Once it lands, the digest goes here.
    Pull(&'static str),
}

/// A copy of one core definition.
pub struct Mirror {
    /// The core definition's name.
    pub name: &'static str,
    /// Its file, from the workspace root.
    pub file: &'static str,
    /// Its text when it was copied.
    pub digest: Digest,
    /// What of it the copy does not evaluate, if anything.
    pub not_evaluated: &'static str,
    /// It reads the order of the occurrences: on logs numbered by the calls ([`LaneOrder::Calls`])
    /// there is no occurrence to judge, so it is not evaluated there.
    pub orders: bool,
    /// It reads the records the recording was cut into: without them it is not evaluated.
    pub records: bool,
    /// The copy: `Err` names the first counterexample.
    pub check: fn(&PremiseRun) -> Result<(), String>,
    /// The whole records that have what it speaks of, by their place in [`PremiseRun::records`]: it
    /// asked nothing of the others.
    pub asks: fn(&PremiseRun) -> HashSet<usize>,
    /// The runs of which it may ask nothing.
    pub may_ask_none: &'static [AsksNone],
}

/// A run that has nothing a premise speaks of, though it has records.
pub struct AsksNone {
    /// Why such a run is right.
    pub why: &'static str,
    /// The run is one.
    pub is: fn(&PremiseRun) -> bool,
}

/// What the mirrors read: the logs, which devices are host rows, the memory the backend gave and
/// every packed record frame's bases.
#[derive(Default)]
pub struct PremiseRun {
    /// The devices' logs.
    pub logs: Logs,
    /// The host rows' device numbers.
    pub hosts: Vec<u64>,
    /// Every allocation the backend gave: device, first byte, bytes (the core's `Run::given`).
    pub given: Vec<CallSpan>,
    /// Every packed event's record frame.
    pub frames: Vec<PackedFrame>,
    /// Every submission's host bytes, in call order per device.
    pub host_uses: Vec<SlotUse>,
    /// Every completion the host saw (a wait or a query that got it, or the ticket given back,
    /// which needs it).
    pub seen_done: Vec<SeenDone>,
    /// The records, when the recording was cut into them (`matching`): device, plan, and the calls
    /// from the first submission to the next record's.
    pub records: Vec<RecordCalls>,
    /// Each submission's stream, by device and call.
    pub streams: Vec<(u64, usize, u32)>,
    /// Each device wait.
    pub waited: Vec<WaitEdge>,
    /// Every `saw` call (the host logging the completions it saw): device, call.
    pub saws: Vec<(u64, usize)>,
    /// Every submission that copies host bytes onto a device.
    pub uploads: Vec<UploadCall>,
    /// Every replay of a captured graph.
    pub replays: Vec<ReplayCall>,
    /// Every submitted launch event, a replay's one by one.
    pub launches: Vec<LaunchCall>,
    /// Every copy between a host and a device, by where it is on the device.
    pub copies: Vec<CopyCall>,
    /// The first call (device, call) of the record that the recording ends inside, if it was cut
    /// into records.
    pub cut: Option<(u64, usize)>,
    /// The plans of the records list a read-back on another device.
    pub read_elsewhere: bool,
    /// The plans of the records were read, and none lists both an upload and a read-back on this
    /// device.
    pub copies_one_way: bool,
}

/// What launches name of the frame they were packed with: each buffer's device and address, each
/// parameter's value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NamedFrame {
    /// Buffer, device, address.
    pub places: Vec<(u64, u64, u64)>,
    /// Parameter, value.
    pub values: Vec<(u64, i64)>,
}

impl NamedFrame {
    /// The part of `bases` and `params` that `names` names. `Err`: a name without a value.
    fn of(
        names: &NamedParts,
        bases: &[(u64, u64, u64)],
        params: &[(u64, i64)],
    ) -> Result<NamedFrame, String> {
        let place = |b: &u64| {
            let at = bases.iter().rev().find(|x| x.0 == *b).copied();
            at.ok_or(format!(
                "a launch names buffer {b}, which its frame does not have"
            ))
        };
        let value = |p: &u64| {
            let is = params.iter().rev().find(|x| x.0 == *p).copied();
            is.ok_or(format!(
                "a launch names parameter {p}, which its frame does not have"
            ))
        };
        Ok(NamedFrame {
            places: names.buffers.iter().map(place).collect::<Result<_, _>>()?,
            values: names.params.iter().map(value).collect::<Result<_, _>>()?,
        })
    }
}

/// An event as a graph holds it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphEvent {
    /// Its pack call.
    pub packed: usize,
    /// Each packed launch's kernel, device and print.
    pub launches: Vec<(u64, u64, u64)>,
    /// What it names of its frame.
    pub frame: NamedFrame,
}

/// A replay of a captured graph.
#[derive(Clone, Debug, Default)]
pub struct ReplayCall {
    /// The device whose recording has the call.
    pub device: u64,
    /// The call.
    pub call: usize,
    /// The graph's number.
    pub graph: u64,
    /// The pack calls that the replayed graph was given at its capture, as the graph itself says.
    pub packed: Vec<usize>,
    /// The events that the capture which gave the graph's number was given. `None`: no earlier
    /// capture gave it.
    pub captured: Option<Vec<GraphEvent>>,
    /// What the record's plan lists where the replay stands, event by event. `None`: the replay was
    /// given no record.
    pub want: Option<Ragged<(u64, u64, u64)>>,
}

/// A copy between a host and a device.
#[derive(Clone, Copy, Debug)]
pub struct CopyCall {
    /// The device whose recording has the call.
    pub device: u64,
    /// The call.
    pub call: usize,
    /// The bytes on the device.
    pub at: CallSpan,
    /// Its record, once the recording was cut into them.
    pub record: Option<u64>,
    /// The buffer that starts there, if the plan's list says so.
    pub buffer: Option<u64>,
}

/// A submitted launch event, by itself or in a replay: what was packed for it, and what its
/// record's plan lists.
#[derive(Clone, Debug, Default)]
pub struct LaunchCall {
    /// The device whose recording has the call.
    pub device: u64,
    /// The call.
    pub call: usize,
    /// It is an event of a replay.
    pub replay: bool,
    /// Its place among the submission's events: 0 for a launch by itself.
    pub part: usize,
    /// Its record, once the recording was cut into them.
    pub record: Option<u64>,
    /// The number of the frame it was packed with: two launches have one number exactly when their
    /// bases and parameters are equal.
    pub frame: usize,
    /// What it names of that frame.
    pub named: NamedFrame,
    /// Each packed launch's kernel, device and print.
    pub got: Vec<(u64, u64, u64)>,
    /// What the plan's event lists there.
    pub want: Option<Vec<(u64, u64, u64)>>,
}

/// A submission that copies host bytes onto a device: an upload of staged bytes.
#[derive(Clone, Copy, Debug)]
pub struct UploadCall {
    /// The device whose recording has the call.
    pub device: u64,
    /// The call.
    pub call: usize,
    /// The bytes the host staged for it.
    pub staged: u64,
    /// The bytes it writes on the device.
    pub writes: u64,
}

/// A device wait: the device, the waiting submission's call and stream, and the waited submission's
/// call and stream.
pub type WaitEdge = (u64, (usize, u32), (usize, u32));

/// One record's calls on one device.
#[derive(Clone, Copy, Debug)]
pub struct RecordCalls {
    /// The device whose recording has them.
    pub device: u64,
    /// The record's plan.
    pub plan: usize,
    /// Its first submission's call, and the next record's first (or the recording's end).
    pub calls: (usize, usize),
}

/// A completion the host saw.
#[derive(Clone, Copy, Debug)]
pub struct SeenDone {
    /// The device whose recording has the calls.
    pub device: u64,
    /// The call that saw it.
    pub seen: usize,
    /// The submission whose completion it is: its call and its stream.
    pub of: (usize, u32),
}

/// The host bytes one submission touches: an upload reads them, a read-back writes them.
#[derive(Clone, Debug)]
pub struct SlotUse {
    /// The device whose recording has the call.
    pub device: u64,
    /// The call's index in that recording.
    pub call: usize,
    /// Its stream.
    pub stream: u32,
    /// The host bytes.
    pub span: CallSpan,
    /// It writes them (a read-back).
    pub writes: bool,
}

/// A packed event's record frame, as the recorder kept it.
#[derive(Clone, Debug, Default)]
pub struct PackedFrame {
    /// Its bases: buffer, device, address.
    pub bases: Vec<(u64, u64, u64)>,
}

impl PremiseRun {
    /// The run of one recording per device, with `hosts` the host rows.
    pub fn of(recordings: &[(u64, &Recording)], hosts: Vec<u64>) -> Result<PremiseRun, String> {
        let calls = || recordings.iter().flat_map(|(_, r)| r.calls.iter());
        let given = calls().filter_map(|c| match c {
            BackendCall::Alloc { got, .. } => *got,
            _ => None,
        });
        let frames = calls().filter_map(|c| match c {
            BackendCall::Pack {
                bases, ok: true, ..
            } => Some(PackedFrame {
                bases: bases.clone(),
            }),
            _ => None,
        });
        let mut host_uses = vec![];
        let mut seen_done = vec![];
        let mut streams = vec![];
        let mut waited = vec![];
        let mut saws = vec![];
        let mut uploads = vec![];
        let mut replays = vec![];
        let mut launches = vec![];
        let mut copies = vec![];
        let mut numbers = HashMap::new();
        for (dev, rec) in recordings {
            let mut tickets = std::collections::BTreeMap::new();
            let mut graphs: HashMap<u64, Vec<GraphEvent>> = HashMap::new();
            for (call, c) in rec.calls.iter().enumerate() {
                match c {
                    BackendCall::Capture {
                        graph: Some(g),
                        packed,
                    } => {
                        let event = |p: &usize| match rec.calls.get(*p) {
                            Some(BackendCall::Pack {
                                bases,
                                params,
                                launches,
                                names,
                                ..
                            }) => Ok(GraphEvent {
                                packed: *p,
                                launches: launches.clone(),
                                frame: NamedFrame::of(names, bases, params)
                                    .map_err(|e| format!("device {dev} pack call {p}: {e}"))?,
                            }),
                            _ => Err(format!(
                                "device {dev} call {call}: a capture of nothing packed"
                            )),
                        };
                        let events = packed.iter().map(event).collect::<Result<_, _>>()?;
                        if graphs.insert(*g, events).is_some() {
                            return Err(format!(
                                "device {dev} call {call}: two captures gave graph {g}"
                            ));
                        }
                    }
                    BackendCall::Submit(s)
                        if !matches!(s.ended, Ended::Fault { maybe: false, .. }) =>
                    {
                        if let Some(t) = s.ticket {
                            tickets.insert(t, (call, s.stream));
                        }
                        streams.push((*dev, call, s.stream));
                        for t in &s.waits {
                            if let Some(&of) = tickets.get(t) {
                                waited.push((*dev, (call, s.stream), of));
                            }
                        }
                        let (packs, replay) = match &s.work {
                            Work::Launch { packed } => (std::slice::from_ref(packed), false),
                            Work::Replay { packed, .. } => (&packed[..], true),
                            _ => (&[][..], false),
                        };
                        for (part, packed) in packs.iter().enumerate() {
                            let Some(BackendCall::Pack {
                                bases,
                                params,
                                launches: got,
                                names,
                                ..
                            }) = rec.calls.get(*packed)
                            else {
                                return Err(format!(
                                    "device {dev} call {call}: a launch of nothing packed"
                                ));
                            };
                            let next = numbers.len();
                            let frame = *numbers.entry((bases, params)).or_insert(next);
                            launches.push(LaunchCall {
                                device: *dev,
                                call,
                                replay,
                                part,
                                record: None,
                                frame,
                                named: NamedFrame::of(names, bases, params)
                                    .map_err(|e| format!("device {dev} pack call {packed}: {e}"))?,
                                got: got.clone(),
                                want: None,
                            });
                        }
                        match &s.work {
                            Work::Replay { graph, packed } => replays.push(ReplayCall {
                                device: *dev,
                                call,
                                graph: *graph,
                                packed: packed.to_vec(),
                                captured: graphs.get(graph).cloned(),
                                want: None,
                            }),
                            Work::Upload { bytes, dst, .. } => uploads.push(UploadCall {
                                device: *dev,
                                call,
                                staged: bytes.len() as u64,
                                writes: dst.len,
                            }),
                            _ => {}
                        }
                        let (span, at, writes) = match &s.work {
                            Work::Upload { slot, dst, .. } => (*slot, *dst, false),
                            Work::Read { slot, src } => (*slot, *src, true),
                            _ => continue,
                        };
                        copies.push(CopyCall {
                            device: *dev,
                            call,
                            at,
                            record: None,
                            buffer: None,
                        });
                        host_uses.push(SlotUse {
                            device: *dev,
                            call,
                            stream: s.stream,
                            span,
                            writes,
                        });
                    }
                    BackendCall::Saw => saws.push((*dev, call)),
                    BackendCall::HostWait { ticket, done: true }
                    | BackendCall::HostQuery { ticket, done: true }
                    | BackendCall::Recycle { ticket } => {
                        if let Some(&of) = tickets.get(ticket) {
                            seen_done.push(SeenDone {
                                device: *dev,
                                seen: call,
                                of,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        let (given, frames) = (given.collect(), frames.collect());
        let records = vec![];
        Ok(PremiseRun {
            logs: logs(recordings)?,
            hosts,
            given,
            frames,
            host_uses,
            seen_done,
            records,
            streams,
            waited,
            saws,
            uploads,
            replays,
            launches,
            copies,
            cut: None,
            read_elsewhere: false,
            copies_one_way: false,
        })
    }
}

/// `ref_lt`: the core's order of occurrences (record, unit, event).
fn lt(a: Occurrence, b: Occurrence) -> bool {
    (a.k, a.unit, a.local) < (b.k, b.unit, b.local)
}

/// `submissions_at_most_once`: no occurrence is in two entries of one device's log.
fn at_most_once(r: &PremiseRun) -> Result<(), String> {
    for (dev, log) in &r.logs.logs {
        let mut first: HashMap<Occurrence, usize> = HashMap::new();
        for (n, at) in log
            .iter()
            .enumerate()
            .flat_map(|(n, e)| e.at.iter().map(move |at| (n, at)))
        {
            if let Some(n0) = first.insert(*at, n).filter(|n0| *n0 != n) {
                return Err(format!("device {dev}: {at:?} at entries {n0} and {n}"));
            }
        }
    }
    Ok(())
}

/// `logs_ordered`, first clause: along each device's log the occurrences go forward: all of an
/// entry's are after all of the entries' before it.
fn ordered(r: &PremiseRun) -> Result<(), String> {
    for (dev, log) in &r.logs.logs {
        let key = |o: &&Occurrence| (o.k, o.unit, o.local);
        let mut last: Option<(usize, Occurrence)> = None;
        for (n, e) in log.iter().enumerate() {
            let (Some(lo), Some(hi)) = (e.at.iter().min_by_key(key), e.at.iter().max_by_key(key))
            else {
                continue;
            };
            if let Some((n0, e0)) = last.filter(|(_, e0)| !lt(*e0, *lo)) {
                return Err(format!("device {dev}: entry {n0} {e0:?} then {lo:?}"));
            }
            last = Some((n, *hi));
        }
    }
    Ok(())
}

/// `fences_forward` over the fences a recording shows: a stream wait (an earlier entry of the same
/// device's log on the same stream) and a device wait (a ticket's submission) each point forward.
fn forward(r: &PremiseRun) -> Result<(), String> {
    for (dev, log) in &r.logs.logs {
        // The latest occurrence (in the core's order) so far on each stream: some earlier entry of
        // the stream is not before `e` exactly when this latest one is not.
        let mut latest: HashMap<u32, Occurrence> = HashMap::new();
        for e in log {
            for at in &e.at {
                if let Some(e0) = latest.get(&e.stream).filter(|e0| !lt(**e0, *at)) {
                    return Err(format!(
                        "device {dev}: stream {} fence {e0:?} -> {at:?}",
                        e.stream
                    ));
                }
                if let Some((w, _)) = e.waits.iter().find(|(w, _)| !lt(*w, *at)) {
                    return Err(format!("device {dev}: device wait {w:?} -> {at:?}"));
                }
            }
            // Only the next entries are after these: what orders a replay's own launches is its
            // graph.
            for at in &e.at {
                let top = latest.entry(e.stream).or_insert(*at);
                if lt(*top, *at) {
                    *top = *at;
                }
            }
        }
    }
    Ok(())
}

/// `waits_named`, the part a recording shows: every device wait names a part logged on its device,
/// of a device that is not a host, and a host row's entries have no device waits.
fn named(r: &PremiseRun) -> Result<(), String> {
    let logged: HashSet<(u64, Occurrence)> = (r.logs.logs.iter())
        .flat_map(|(dev, log)| log.iter().flat_map(|e| &e.at).map(|at| (*dev, *at)))
        .collect();
    for (dev, log) in &r.logs.logs {
        for e in log {
            for (w, wdev) in &e.waits {
                if !logged.contains(&(*wdev, *w)) {
                    return Err(format!(
                        "device {dev}: {:?} waits on {w:?} of device {wdev}, not logged",
                        e.at
                    ));
                }
                if r.hosts.contains(wdev) {
                    return Err(format!(
                        "device {dev}: {:?} waits on the device for host row {wdev}",
                        e.at
                    ));
                }
                if r.hosts.contains(dev) {
                    return Err(format!("host row {dev}: {:?} has a device wait", e.at));
                }
            }
        }
    }
    Ok(())
}

/// `buffers_aligned_in_allocations`, the part a packed frame shows: every base on a row that is not
/// a host is a multiple of 256 (`bases_aligned`) and lies inside one allocation the backend gave
/// (`in_one_allocation`, its first byte), and so does each copy's whole range on the device.
fn given(r: &PremiseRun) -> Result<(), String> {
    let mut given: Vec<(u64, u64, u64)> =
        r.given.iter().map(|g| (g.device, g.base, g.len)).collect();
    given.sort_unstable();
    for c in &r.copies {
        let (at, end) = (c.at.base, c.at.base.saturating_add(c.at.len));
        if !given
            .iter()
            .any(|g| g.0 == c.at.device && g.1 <= at && end <= g.1 + g.2)
        {
            return Err(format!(
                "the copy at call {} is at {at:#x}+{} on device {}, in no allocation given",
                c.call, c.at.len, c.at.device
            ));
        }
    }
    let mut seen: HashSet<&Vec<(u64, u64, u64)>> = HashSet::new();
    for (i, f) in r
        .frames
        .iter()
        .enumerate()
        .filter(|(_, f)| seen.insert(&f.bases))
    {
        for &(b, dev, at) in f.bases.iter().filter(|(_, dev, _)| !r.hosts.contains(dev)) {
            if at % 256 != 0 {
                return Err(format!(
                    "frame {i}: buffer {b} on device {dev} at {at:#x}, not 256-aligned"
                ));
            }
            // Only an allocation of `dev` that starts at or below `at` can hold it: those are all
            // asked.
            let upto = given.partition_point(|g| (g.0, g.1) <= (dev, at));
            let inside = given[..upto]
                .iter()
                .rev()
                .take_while(|g| g.0 == dev)
                .any(|g| at < g.1 + g.2);
            if !inside {
                return Err(format!(
                    "frame {i}: buffer {b} on device {dev} at {at:#x}, in no allocation given"
                ));
            }
        }
    }
    Ok(())
}

/// The completions the host saw on one device and stream, by when it saw them, with the latest
/// submission each covers up to then: whether the submission at `call` was seen complete before
/// call `before`, itself or through a later one.
struct Seen(Vec<(usize, usize)>);

impl Seen {
    fn of(r: &PremiseRun) -> HashMap<(u64, u32), Seen> {
        let mut out: HashMap<(u64, u32), Vec<(usize, usize)>> = HashMap::new();
        for s in &r.seen_done {
            out.entry((s.device, s.of.1))
                .or_default()
                .push((s.seen, s.of.0));
        }
        let prefix_max = |mut v: Vec<(usize, usize)>| {
            v.sort_unstable();
            let mut top = 0;
            for x in &mut v {
                top = top.max(x.1);
                x.1 = top;
            }
            Seen(v)
        };
        out.into_iter().map(|(k, v)| (k, prefix_max(v))).collect()
    }

    /// The latest submission whose completion (or a later one's) was seen before call `before`.
    fn covered_before(&self, before: usize) -> Option<usize> {
        let n = self.0.partition_point(|x| x.0 < before);
        n.checked_sub(1).map(|i| self.0[i].1)
    }
}

/// `slots_kept`, the part a recording shows: of two submissions on one device whose host bytes
/// meet, not both read-backs, the later is submitted only after the host saw the completion of the
/// earlier one, or of a later submission on its stream (`knew_or_later`). The core asks that the
/// later call hold that `Done` (ghost evidence); a plain build shows only that the host saw it.
/// Seeing a later completion on a stream covers every earlier submission on it, so of the earlier
/// uses that meet a submission only the latest on each stream needs looking at.
fn slots(r: &PremiseRun) -> Result<(), String> {
    let seen = Seen::of(r);
    // The latest use of each host span: (device, stream, writes) -> (base, len) -> call.
    type Spans = BTreeMap<(u64, u64), usize>;
    let mut latest: HashMap<(u64, u32, bool), Spans> = HashMap::new();
    let mut widest = 0u64;
    for b in &r.host_uses {
        let mut worst: Option<(usize, u32, bool)> = None;
        for (&(dev, stream, writes), spans) in &latest {
            if dev != b.device || (writes && b.writes) {
                continue;
            }
            let end = b.span.base.saturating_add(b.span.len);
            let meeting = spans
                .range(..(end, 0))
                .rev()
                .take_while(|((base, _), _)| base.saturating_add(widest) > b.span.base);
            let last = meeting
                .filter(|((base, len), _)| base + len > b.span.base)
                .map(|(_, c)| *c)
                .max();
            if let Some(a) = last {
                let covered = seen
                    .get(&(dev, stream))
                    .and_then(|s| s.covered_before(b.call))
                    .is_some_and(|c| c >= a);
                let later = match worst {
                    Some(w) => a > w.0,
                    None => true,
                };
                if !covered && later {
                    worst = Some((a, stream, writes));
                }
            }
        }
        if let Some((a, _, a_writes)) = worst {
            let what = |w: bool| {
                if w {
                    "a read-back into"
                } else {
                    "an upload from"
                }
            };
            return Err(format!(
                "device {}: call {} is {} host bytes {:#x}+{} that call {a} ({} them) uses, and no completion of call {a} or a later one of its stream was seen before it",
                b.device,
                b.call,
                what(b.writes),
                b.span.base,
                b.span.len,
                what(a_writes),
            ));
        }
        widest = widest.max(b.span.len);
        latest
            .entry((b.device, b.stream, b.writes))
            .or_default()
            .insert((b.span.base, b.span.len), b.call);
    }
    Ok(())
}

/// The device waits, by the waiting stream and the waited one: whether a submission on stream `sb`
/// at call `b` is after one on stream `sa` at call `a` through a wait (its own, or one of an
/// earlier submission on its stream).
struct Waited(HashMap<(u64, u32, u32), Vec<(usize, usize)>>);

impl Waited {
    fn of(r: &PremiseRun) -> Waited {
        let mut out: HashMap<(u64, u32, u32), Vec<(usize, usize)>> = HashMap::new();
        for &(dev, (cb, sb), (ca, sa)) in &r.waited {
            out.entry((dev, sb, sa)).or_default().push((cb, ca));
        }
        for v in out.values_mut() {
            v.sort_unstable();
            let mut top = 0;
            for x in v.iter_mut() {
                top = top.max(x.1);
                x.1 = top;
            }
        }
        Waited(out)
    }

    fn is_ordered_after(&self, dev: u64, b: (usize, u32), a: (usize, u32)) -> bool {
        self.0.get(&(dev, b.1, a.1)).is_some_and(|v| {
            let n = v.partition_point(|x| x.0 <= b.0);
            n > 0 && v[n - 1].1 >= a.0
        })
    }
}

/// `host_buffers_ordered`, the part a recording shows: of two submissions of different records on
/// one device whose host bytes meet, one writing them (a read-back), the earlier is before the
/// later by happens-before: on one stream, by a device wait (the later's or an earlier one's on its
/// stream, on the earlier's submission or a later one on its stream), or by a completion the host
/// saw before the later was submitted. The host units' own reads and writes are not seen.
fn host_ordered(r: &PremiseRun) -> Result<(), String> {
    let (seen, waited) = (Seen::of(r), Waited::of(r));
    let starts = starts(r);
    // Every use so far of each host span: (device, stream, writes) -> (base, len) -> calls.
    type Spans = BTreeMap<(u64, u64), Vec<usize>>;
    let mut uses: HashMap<(u64, u32, bool), Spans> = HashMap::new();
    let mut widest = 0u64;
    for b in &r.host_uses {
        let Some(rs) = record_at(&starts, b.device, b.call).map(|k| starts[k].1) else {
            continue;
        };
        for (&(dev, stream, writes), spans) in &uses {
            if dev != b.device || !(writes || b.writes) || stream == b.stream {
                continue;
            }
            let end = b.span.base.saturating_add(b.span.len);
            let meeting = spans
                .range(..(end, 0))
                .rev()
                .take_while(|((base, _), _)| base.saturating_add(widest) > b.span.base);
            // The latest of an earlier record: the one hardest to have before `b`.
            let last = (meeting.filter(|((base, len), _)| base + len > b.span.base))
                .filter_map(|(_, calls)| {
                    calls[..calls.partition_point(|c| *c < rs)].last().copied()
                })
                .max();
            if let Some(a) = last {
                let saw = seen
                    .get(&(dev, stream))
                    .and_then(|s| s.covered_before(b.call))
                    .is_some_and(|c| c >= a);
                if !saw && !waited.is_ordered_after(dev, (b.call, b.stream), (a, stream)) {
                    return Err(format!(
                        "device {dev}: call {} (stream {}) and call {a} (stream {stream}, an earlier record) touch host bytes {:#x}+{}, one writing, with no wait or seen completion between them",
                        b.call, b.stream, b.span.base, b.span.len
                    ));
                }
            }
        }
        widest = widest.max(b.span.len);
        uses.entry((b.device, b.stream, b.writes))
            .or_default()
            .entry((b.span.base, b.span.len))
            .or_default()
            .push(b.call);
    }
    Ok(())
}

/// Where each record begins, the one cut short too: device and first call, in order. A record's
/// calls go up to the next one's.
fn starts(r: &PremiseRun) -> Vec<(u64, usize)> {
    let mut out: Vec<(u64, usize)> = r
        .records
        .iter()
        .map(|x| (x.device, x.calls.0))
        .chain(r.cut)
        .collect();
    out.sort_unstable();
    out
}

/// The place in `starts` of the record that call `call` of device `device` is in.
fn record_at(starts: &[(u64, usize)], device: u64, call: usize) -> Option<usize> {
    starts
        .partition_point(|s| *s <= (device, call))
        .checked_sub(1)
        .filter(|k| starts[*k].0 == device)
}

/// The host uses of each record, the one cut short too, by its place in [`starts`].
fn uses_by_record(r: &PremiseRun) -> Vec<(usize, &SlotUse)> {
    let starts = starts(r);
    r.host_uses
        .iter()
        .filter_map(|u| record_at(&starts, u.device, u.call).map(|k| (k, u)))
        .collect()
}

/// Two uses of one record whose host bytes meet, `pick` choosing which pairs count: the first such
/// pair.
fn meeting_in_record(
    r: &PremiseRun,
    pick: fn(&SlotUse, &SlotUse) -> bool,
) -> Option<(usize, SlotUse, SlotUse)> {
    let uses = uses_by_record(r);
    let meet = |a: &SlotUse, b: &SlotUse| {
        a.span.base < b.span.base + b.span.len && b.span.base < a.span.base + a.span.len
    };
    let mut i = 0;
    while i < uses.len() {
        let k = uses[i].0;
        let j = i + uses[i..].iter().take_while(|u| u.0 == k).count();
        let mine = &uses[i..j];
        for (x, a) in mine.iter().enumerate() {
            if let Some(b) = mine[x + 1..]
                .iter()
                .find(|b| meet(a.1, b.1) && pick(a.1, b.1))
            {
                return Some((k, a.1.clone(), b.1.clone()));
            }
        }
        i = j;
    }
    None
}

/// `host_buffer_one_writer`, the part device calls show: in one record, two read-backs (writers of
/// host bytes) do not meet. The host units' own writes (fills) are not seen.
fn one_writer(r: &PremiseRun) -> Result<(), String> {
    match meeting_in_record(r, |a, b| a.writes && b.writes) {
        Some((k, a, b)) => Err(format!(
            "record {k}: read-backs at calls {} and {} both write host bytes {:#x}+{}",
            a.call, b.call, b.span.base, b.span.len
        )),
        None => Ok(()),
    }
}

/// `writes_disjoint_from_fact` for a source block, the part device calls show: in one record, no
/// read-back writes the host bytes an upload reads (a source block that nobody writes).
fn source_unwritten(r: &PremiseRun) -> Result<(), String> {
    match meeting_in_record(r, |a, b| a.writes != b.writes) {
        Some((k, a, b)) => Err(format!(
            "record {k}: the upload and the read-back at calls {} and {} meet at host bytes {:#x}+{}",
            a.call, b.call, b.span.base, b.span.len
        )),
        None => Ok(()),
    }
}

/// `uploads_staged`, the part a recording shows: the staged bytes of every upload are exactly as
/// many as the copy writes.
fn staged(r: &PremiseRun) -> Result<(), String> {
    match r.uploads.iter().find(|u| u.staged != u.writes) {
        Some(u) => Err(format!(
            "call {}: {} staged bytes for a copy that writes {}",
            u.call, u.staged, u.writes
        )),
        None => Ok(()),
    }
}

/// How many records, from the first, the session saw (`seen_upto`, the part a recording shows): for
/// each record, the last submission of each of its streams was seen complete by the host (itself or
/// through a later one on the stream), and after that the session logged what it saw (a `saw` call:
/// collect's `Saw`, which knows that call's `Done`).
pub fn seen_upto_count(r: &PremiseRun) -> usize {
    seen_records(r).iter().take_while(|d| **d).count()
}

/// Whether the session saw each record.
fn seen_records(r: &PremiseRun) -> Vec<bool> {
    let mut subs: HashMap<u64, Vec<(usize, u32)>> = HashMap::new();
    for &(d, c, s) in &r.streams {
        subs.entry(d).or_default().push((c, s));
    }
    subs.values_mut().for_each(|v| v.sort_unstable());
    let mut saws: HashMap<u64, Vec<usize>> = HashMap::new();
    for &(d, c) in &r.saws {
        saws.entry(d).or_default().push(c);
    }
    saws.values_mut().for_each(|v| v.sort_unstable());
    let seen_record = |rec: &RecordCalls| {
        let mine = subs.get(&rec.device).map_or(&[][..], |v| v.as_slice());
        let lo = mine.partition_point(|x| x.0 < rec.calls.0);
        let hi = mine.partition_point(|x| x.0 < rec.calls.1);
        let mut last: HashMap<u32, usize> = HashMap::new();
        for &(c, s) in &mine[lo..hi] {
            last.insert(s, c);
        }
        // A record of no submission was not seen.
        !last.is_empty()
            && last.iter().all(|(&stream, &call)| {
                // The first time the host saw a completion covering `call`, then a saw call at or
                // after it.
                let when = (r.seen_done.iter())
                    .filter(|x| x.device == rec.device && x.of.1 == stream && x.of.0 >= call)
                    .map(|x| x.seen)
                    .min();
                let after = |t: usize| {
                    saws.get(&rec.device)
                        .is_some_and(|v| v.partition_point(|c| *c < t) < v.len())
                };
                when.is_some_and(after)
            })
    };
    r.records.iter().map(seen_record).collect()
}

/// `seen_upto`, the part a recording shows: the records the session saw are the first ones (a
/// record seen after one never seen is the failure); [`seen_upto_count`] says how many, the `k`
/// that `invocations_complete` is asked of. A run without a saw call shows nothing of it:
/// [`evaluate`] skips it there.
fn check_seen_upto(r: &PremiseRun) -> Result<(), String> {
    let done = seen_records(r);
    let k = done.iter().take_while(|d| **d).count();
    match done[k..].iter().position(|d| *d) {
        Some(j) => Err(format!(
            "record {k} (plan {}) was never seen by the session, and record {} after it was",
            r.records[k].plan,
            k + j
        )),
        None => Ok(()),
    }
}

/// How many records, from the first, were seen complete: each submission of each (on the device;
/// the matching found every event the plan lists there) seen complete by the host, itself or
/// through a later completion on its stream (one stream runs in order).
/// `invocations_complete(d, r, k)` holds of the run for every `k` below it.
pub fn complete_upto(r: &PremiseRun) -> usize {
    seen_complete(r).iter().take_while(|d| **d).count()
}

/// Whether each record was seen complete.
fn seen_complete(r: &PremiseRun) -> Vec<bool> {
    let seen = Seen::of(r);
    let mut subs: HashMap<u64, Vec<(usize, u32)>> = HashMap::new();
    for &(d, c, s) in &r.streams {
        subs.entry(d).or_default().push((c, s));
    }
    subs.values_mut().for_each(|v| v.sort_unstable());
    let done = |rec: &RecordCalls| {
        let mine = subs.get(&rec.device).map_or(&[][..], |v| v.as_slice());
        let lo = mine.partition_point(|x| x.0 < rec.calls.0);
        let hi = mine.partition_point(|x| x.0 < rec.calls.1);
        hi > lo
            && mine[lo..hi].iter().all(|&(call, stream)| {
                let ever = seen
                    .get(&(rec.device, stream))
                    .and_then(|s| s.covered_before(usize::MAX));
                ever.is_some_and(|c| c >= call)
            })
    };
    r.records.iter().map(done).collect()
}

/// `invocations_complete`, the part a recording shows: the records seen complete are the first
/// ones. A record seen complete after one that never was would make the cut after it no run of
/// records `0..k` that all finished. The records left at the end (the session stopped, or the run
/// was read with records in flight) are not asked of: the producer's lemma is asked of records
/// `0..k` that finished; `complete_upto` says how many did.
fn complete(r: &PremiseRun) -> Result<(), String> {
    let done = seen_complete(r);
    let k = done.iter().take_while(|d| **d).count();
    match done[k..].iter().position(|d| *d) {
        Some(j) => Err(format!(
            "record {k} (plan {}) was never seen complete, and record {} after it was",
            r.records[k].plan,
            k + j
        )),
        None => Ok(()),
    }
}

/// `replay_ok` of each entry, and so `replays_match`, the part a recording shows: an earlier
/// capture on this device gave the graph's number; the graph holds an event for each launch event
/// that the plan lists where the replay stands, in the plan's order, with the plan's launches; and
/// all of them were packed with one frame, as far as they name it. That this is the record's frame
/// is `run_is_built`'s to ask. The graph is known by what its capture was given: no call shows the
/// vendor's.
fn replays(r: &PremiseRun) -> Result<(), String> {
    for p in &r.replays {
        let name = format!(
            "device {}: call {} replays graph {}",
            p.device, p.call, p.graph
        );
        let Some(events) = &p.captured else {
            return Err(format!("{name}, which no capture before it gave"));
        };
        if !events.iter().map(|e| e.packed).eq(p.packed.iter().copied()) {
            let of: Vec<usize> = events.iter().map(|e| e.packed).collect();
            return Err(format!(
                "{name} with the events of pack calls {:?}, and it was captured from {of:?}",
                p.packed
            ));
        }
        let mut frame = OneFrame::default();
        for e in events {
            frame
                .meet(&e.frame, e.packed)
                .map_err(|why| format!("{name}, captured with two frames: {why} (pack calls)"))?;
        }
        let Some(want) = &p.want else { continue };
        if let Some((i, (e, w))) = events
            .iter()
            .zip(want.iter())
            .enumerate()
            .find(|(_, (e, w))| e.launches != *w)
        {
            return Err(format!(
                "{name}, whose event {i} is {:x?}, and the plan lists {w:x?} there",
                e.launches
            ));
        }
        if events.len() != want.rows() {
            return Err(format!(
                "{name}, which holds {} events, and the plan lists {} there",
                events.len(),
                want.rows()
            ));
        }
    }
    Ok(())
}

/// One frame, as far as launches and copies showed it so far, each part with the call that showed
/// it.
#[derive(Default)]
pub(crate) struct OneFrame {
    places: HashMap<u64, ((u64, u64), usize)>,
    values: HashMap<u64, (i64, usize)>,
}

impl OneFrame {
    /// `call` shows `f`: the first part that an earlier call showed otherwise is the error.
    pub(crate) fn meet(&mut self, f: &NamedFrame, call: usize) -> Result<(), String> {
        for &(b, dev, at) in &f.places {
            let ((dev0, at0), c0) = *self.places.entry(b).or_insert(((dev, at), call));
            if (dev0, at0) != (dev, at) {
                return Err(format!(
                    "buffer {b} is at {at0:#x} on device {dev0} by {c0} and at {at:#x} on device {dev} by {call}"
                ));
            }
        }
        for &(p, v) in &f.values {
            let (v0, c0) = *self.values.entry(p).or_insert((v, call));
            if v0 != v {
                return Err(format!("parameter {p} is {v0} by {c0} and {v} by {call}"));
            }
        }
        Ok(())
    }
}

/// `run_is_built` of each record, a replay's launches too: each submitted launch, in a record cut
/// short too, is what the plan's event lists, and one record's launches were packed with one frame
/// (the step's arguments are the record's frame). A graph is captured ahead of the record, so of
/// its launches' frame the parts they name are asked: the buffers they name are where the record's
/// other launches and its copies with a host have them.
fn built(r: &PremiseRun) -> Result<(), String> {
    let mut frames: HashMap<u64, (usize, usize)> = HashMap::new();
    let mut named: HashMap<u64, OneFrame> = HashMap::new();
    let two = |k: u64, why: String| format!("record {k} has two frames: {why} (calls)");
    for c in &r.copies {
        if let (Some(k), Some(b)) = (c.record, c.buffer) {
            let shows = NamedFrame {
                places: vec![(b, c.at.device, c.at.base)],
                values: vec![],
            };
            named
                .entry(k)
                .or_default()
                .meet(&shows, c.call)
                .map_err(|why| two(k, why))?;
        }
    }
    for l in &r.launches {
        let Some(k) = l.record else {
            return Err(format!(
                "device {}: the launch at call {} is in no record",
                l.device, l.call
            ));
        };
        if l.want.as_ref() != Some(&l.got) {
            return Err(format!(
                "record {k}: the launch at call {} was packed as {:x?}, and the plan's event lists {:x?}",
                l.call, l.got, l.want
            ));
        }
        if !l.replay {
            let first = *frames.entry(k).or_insert((l.frame, l.call));
            if first.0 != l.frame {
                return Err(format!(
                    "record {k}: the launches at calls {} and {} have two frames",
                    first.1, l.call
                ));
            }
        }
        named
            .entry(k)
            .or_default()
            .meet(&l.named, l.call)
            .map_err(|why| two(k, why))?;
    }
    Ok(())
}

/// The whole records of `r` that the calls `at` (device, call) are in.
fn records_of(r: &PremiseRun, at: impl Iterator<Item = (u64, usize)>) -> HashSet<usize> {
    let starts: Vec<(u64, usize)> = r.records.iter().map(|x| (x.device, x.calls.0)).collect();
    at.filter_map(|(dev, call)| {
        record_at(&starts, dev, call).filter(|k| call < r.records[*k].calls.1)
    })
    .collect()
}

/// The records that `done` marks.
fn marked(done: &[bool]) -> HashSet<usize> {
    done.iter()
        .enumerate()
        .filter(|(_, d)| **d)
        .map(|(k, _)| k)
        .collect()
}

fn once_complete(r: &PremiseRun) -> HashSet<usize> {
    marked(&seen_complete(r))
}

fn once_seen(r: &PremiseRun) -> HashSet<usize> {
    marked(&seen_records(r))
}

fn every_record(r: &PremiseRun) -> HashSet<usize> {
    (0..r.records.len()).collect()
}

fn with_waits(r: &PremiseRun) -> HashSet<usize> {
    records_of(r, r.waited.iter().map(|w| (w.0, w.1 .0)))
}

/// The records with a launch whose frame shows where a buffer on its device is.
fn with_frames(r: &PremiseRun) -> HashSet<usize> {
    let shows = |l: &&LaunchCall| l.named.places.iter().any(|p| p.1 == l.device);
    records_of(
        r,
        r.launches.iter().filter(shows).map(|l| (l.device, l.call)),
    )
}

fn with_host_bytes(r: &PremiseRun) -> HashSet<usize> {
    records_of(r, r.host_uses.iter().map(|u| (u.device, u.call)))
}

fn with_read_backs(r: &PremiseRun) -> HashSet<usize> {
    records_of(
        r,
        r.host_uses
            .iter()
            .filter(|u| u.writes)
            .map(|u| (u.device, u.call)),
    )
}

fn with_uploads(r: &PremiseRun) -> HashSet<usize> {
    records_of(r, r.uploads.iter().map(|u| (u.device, u.call)))
}

fn with_both_copies(r: &PremiseRun) -> HashSet<usize> {
    with_uploads(r)
        .intersection(&with_read_backs(r))
        .copied()
        .collect()
}

fn with_replays(r: &PremiseRun) -> HashSet<usize> {
    records_of(
        r,
        r.replays
            .iter()
            .filter(|p| p.want.is_some())
            .map(|p| (p.device, p.call)),
    )
}

/// A run without a wait on a ticket, each device's work on one stream.
const WAITS_ON_NOTHING: AsksNone = AsksNone {
    why: "no submission waits on a ticket, and each device's work is on one stream",
    is: |r| {
        let mut on: HashMap<u64, u32> = HashMap::new();
        r.waited.is_empty()
            && r.streams
                .iter()
                .all(|&(dev, _, s)| *on.entry(dev).or_insert(s) == s)
    },
};

/// A device's run without a read-back, whose plans have another device read back.
const READS_NOTHING_BACK: AsksNone = AsksNone {
    why:
        "this device reads nothing back: the plans of its records list the read-back on another one",
    is: |r| r.read_elsewhere && !r.host_uses.iter().any(|u| u.writes),
};

/// A run whose records each copy one way only on this device, as their plans say.
const COPIES_ONE_WAY: AsksNone = AsksNone {
    why: "no plan of its records lists both an upload and a read-back on this device",
    is: |r| r.copies_one_way,
};

/// A run without a replay.
const REPLAYS_NOTHING: AsksNone = AsksNone {
    why: "its launches were submitted one by one",
    is: |r| r.replays.is_empty(),
};

/// The mirrors, in the order of the core's `submission_prefix_rules` and `run_wf`.
pub const MIRRORS: &[Mirror] = &[
    Mirror {
        name: "submissions_at_most_once",
        file: "core/spec/src/execution/run/submit.rs",
        digest: Digest::Main(0xa087_42f5_8d50_4235),
        not_evaluated:
            "the host rows' own logs, which no device call shows",
        orders: true,
        records: false,
        check: at_most_once,
        asks: every_record,
        may_ask_none: &[],
    },
    Mirror {
        name: "logs_ordered",
        file: "core/spec/src/execution/run/submit.rs",
        digest: Digest::Main(0xe892_193f_6535_f937),
        not_evaluated:
            "the clauses on Saw entries (their occurrences are ghost); the host rows' own logs, which no device call shows",
        orders: true,
        records: false,
        check: ordered,
        asks: every_record,
        may_ask_none: &[],
    },
    Mirror {
        name: "waits_named",
        file: "core/spec/src/execution/run/submit.rs",
        digest: Digest::Main(0x8714_64a9_fc61_e5cb),
        not_evaluated:
            "is_event and parts (need the plan); host-observed waits (ghost). No recorded run of the engine runner asks it: `submit_record` waits on no ticket, so only calls made by hand do (tests/recorder.rs, tests/matching.rs)",
        orders: false,
        records: false,
        check: named,
        asks: with_waits,
        may_ask_none: &[WAITS_ON_NOTHING],
    },
    Mirror {
        name: "buffers_aligned_in_allocations",
        file: "core/spec/src/execution/run.rs",
        digest: Digest::Main(0xac15_b567_d6f5_594f),
        not_evaluated:
            "a buffer's whole span, which the matching asks of each packed frame (`judge::frame_fits`): here a buffer's first byte, and the whole span of a copy",
        orders: false,
        records: false,
        check: given,
        asks: with_frames,
        may_ask_none: &[],
    },
    Mirror {
        name: "slots_kept",
        file: "core/spec/src/execution/run/submit/slots.rs",
        digest: Digest::Main(0xe96f_2605_74e8_960d),
        not_evaluated:
            "the Done evidence each call holds (ghost): that the host saw the completion stands in; what host units may write (the host's own fills); host bytes that two devices touch (each recording is judged alone); which of two uses is the later is told by the calls' order",
        orders: false,
        records: false,
        check: slots,
        asks: with_host_bytes,
        may_ask_none: &[],
    },
    Mirror {
        name: "fences_forward",
        file: "core/spec/src/execution/run.rs",
        digest: Digest::Main(0xdd8f_e7f3_94c9_89d6),
        not_evaluated:
            "host-observed fences and those of a Saw (ghost); the order inside a replay, which is its graph's edges (ghost); the host rows' own logs, which no device call shows",
        orders: true,
        records: false,
        check: forward,
        asks: every_record,
        may_ask_none: &[],
    },
    Mirror {
        name: "host_buffers_ordered",
        file: "core/theorems/src/execution/run.rs",
        digest: Digest::Main(0x9b75_a9fa_b150_6fec),
        not_evaluated:
            "the host units' reads and writes (fills, host reads), which no device call shows; host bytes that two devices touch (each recording is judged alone); the evidence of a Saw or a host-observed wait (ghost): that the host saw a completion stands in",
        orders: true,
        records: true,
        check: host_ordered,
        asks: with_read_backs,
        may_ask_none: &[READS_NOTHING_BACK],
    },
    Mirror {
        name: "host_buffer_one_writer",
        file: "plan/devices/src/host_static/uses/one_writer.rs",
        digest: Digest::Main(0xce1a_9198_74ec_ee73),
        not_evaluated:
            "the host units' writes (fills), which no device call shows; host bytes that two devices touch (each recording is judged alone)",
        orders: false,
        records: true,
        check: one_writer,
        asks: with_read_backs,
        may_ask_none: &[READS_NOTHING_BACK],
    },
    Mirror {
        name: "writes_disjoint_from_fact",
        file: "core/spec/src/execution/plan_verifier.rs",
        digest: Digest::Main(0xfa4d_1000_8a2b_7df0),
        not_evaluated:
            "every event but uploads and read-backs, and the source's facts other than its bytes; host bytes that two devices touch (each recording is judged alone)",
        orders: false,
        records: true,
        check: source_unwritten,
        asks: with_both_copies,
        may_ask_none: &[READS_NOTHING_BACK, COPIES_ONE_WAY],
    },
    Mirror {
        name: "uploads_staged",
        file: "core/spec/src/execution/run/submit.rs",
        digest: Digest::Main(0x1a3f_4eed_1cef_8203),
        not_evaluated:
            "that the staged bytes cover the event's write bytes exactly (only their count is seen), nor whose they are: two records of one plan with their uploads swapped pass here (the judge asks that of a recording that keeps the bytes laid out for each record, `judge::own_bytes`); replays",
        orders: false,
        records: true,
        check: staged,
        asks: with_uploads,
        may_ask_none: &[],
    },
    Mirror {
        name: "invocations_complete",
        file: "core/spec/src/execution/run/submit.rs",
        digest: Digest::Main(0x3f50_07f8_7f6c_ee37),
        not_evaluated: "the host units' events and every event's trace op (ghost)",
        orders: true,
        records: true,
        check: complete,
        asks: once_complete,
        may_ask_none: &[],
    },
    Mirror {
        name: "seen_upto",
        file: "runtime/execution/src/session/records_seen.rs",
        digest: Digest::Main(0xa24b_6066_9137_5304),
        not_evaluated: "the host rows' logs, and which Done a Saw knows (ghost)",
        orders: true,
        records: true,
        check: check_seen_upto,
        asks: once_seen,
        may_ask_none: &[],
    },
    Mirror {
        name: "replays_match",
        file: "core/spec/src/execution/run/submit.rs",
        digest: Digest::Main(0x3c25_3032_e80a_08ef),
        not_evaluated:
            "that the vendor's graph holds the calls its capture was given (tests/hardware/graph-readback asks that) and orders the launches of one event, any launch beside a collective, and two calls of a vendor's library; the words, grid and block each node has (launches are compared by print); that the graph's frame is the record's arguments (run_is_built compares the parts that calls show); which node runs which launch and the order the entry claims (ghost)",
        orders: false,
        records: false,
        check: replays,
        asks: with_replays,
        may_ask_none: &[REPLAYS_NOTHING],
    },
    Mirror {
        name: "replay_ok",
        file: "core/spec/src/execution/run/submit.rs",
        digest: Digest::Main(0x57b3_d835_d164_47d3),
        not_evaluated:
            "that the vendor's graph holds the calls its capture was given (tests/hardware/graph-readback asks that) and orders the launches of one event, any launch beside a collective, and two calls of a vendor's library; the words, grid and block each node has (launches are compared by print); that the graph's frame is the record's arguments (run_is_built compares the parts that calls show); which node runs which launch and the order the entry claims (ghost)",
        orders: false,
        records: false,
        check: replays,
        asks: with_replays,
        may_ask_none: &[REPLAYS_NOTHING],
    },
    Mirror {
        name: "run_is_built",
        file: "runtime/runner/src/runner/record/replayed.rs",
        digest: Digest::Main(0xeeb3_4413_845d_5bc5),
        not_evaluated:
            "the step's arguments (ghost): a frame is compared by the parts that launches and copies name, so a parameter or a buffer that only graphs name is compared between the record's graphs alone; launches are compared by print, which the matching asks too",
        orders: true,
        records: true,
        check: built,
        asks: with_frames,
        may_ask_none: &[],
    },
];

/// One run's verdicts.
#[derive(Debug, Default)]
pub struct Report {
    /// The premises that held: of a run with records, only those that were asked of one.
    pub held: Vec<&'static str>,
    /// The premises that failed, each with its counterexample.
    pub failed: Vec<(&'static str, String)>,
    /// What was partly not evaluated, by premise.
    pub not_evaluated: Vec<(&'static str, &'static str)>,
    /// The premises not evaluated at all on this run, each with why.
    pub skipped: Vec<(&'static str, &'static str)>,
    /// Of how many whole records each premise was asked: 0 if it was not evaluated.
    pub asked: Vec<(&'static str, usize)>,
    /// The whole records of the run.
    pub records: usize,
    /// The premises that asked nothing of a run with records, each with why that is right; `None`:
    /// nothing says it is.
    pub asked_none: Vec<(&'static str, Option<&'static str>)>,
    /// Where the occurrences came from.
    pub order: LaneOrder,
}

impl Report {
    /// Counts that premise `name` was asked of `n` records, which is right for none if `why` says
    /// so.
    pub fn count(&mut self, name: &'static str, n: usize, why: Option<&'static str>) {
        self.asked.push((name, n));
        if n == 0 && self.records > 0 {
            self.asked_none.push((name, why));
        }
    }

    /// One line: of how many records each premise was asked, and of how many not.
    pub fn asked_line(&self) -> String {
        let each: Vec<String> = self
            .asked
            .iter()
            .map(|(n, k)| format!("{n} {k} and not {}", self.records - k))
            .collect();
        let none: Vec<String> = self
            .asked_none
            .iter()
            .filter_map(|(n, why)| why.map(|why| format!("; {n} of none: {why}")))
            .collect();
        format!(
            "of {} records, asked: {}{}",
            self.records,
            each.join(", "),
            none.concat()
        )
    }

    /// A premise that was asked of no record says nothing: an error, unless the run is one of which
    /// it may ask nothing. A run without a whole record says nothing at all.
    pub fn expect_asked(&self) -> Result<(), String> {
        if self.records == 0 {
            return Err("the run has no whole record, so no premise was asked of one".to_string());
        }
        let bad: Vec<&str> = self
            .asked_none
            .iter()
            .filter(|x| x.1.is_none())
            .map(|x| x.0)
            .collect();
        if bad.is_empty() {
            return Ok(());
        }
        Err(format!(
            "asked of none of the run's {} records: {}",
            self.records,
            bad.join(", ")
        ))
    }

    /// One line: premises checked, failed, not evaluated. A test's output; it never says
    /// "verified".
    pub fn line(&self) -> String {
        let failed: Vec<&str> = self.failed.iter().map(|(n, _)| *n).collect();
        let skipped: Vec<&str> = self.skipped.iter().map(|(n, _)| *n).collect();
        let part: Vec<&str> = self.not_evaluated.iter().map(|(n, _)| *n).collect();
        let order = match self.order {
            LaneOrder::Driver => "occurrences named by the driver or matched from the plans",
            LaneOrder::Calls => "no occurrence in the recording",
        };
        format!(
            "checked {}: held {}, failed {} {failed:?} (of these, checked in part {part:?}); not evaluated {} {skipped:?} ({order})",
            self.held.len() + self.failed.len(),
            self.held.len(),
            self.failed.len(),
            self.skipped.len(),
        )
    }

    /// The run's verdicts against the premises expected to fail today, by name: an unexpected
    /// failure, or an expected failure that held, is an error.
    pub fn expect_failing(&self, names: &[&str]) -> Result<(), String> {
        let other = self.failed.iter().filter(|(n, _)| !names.contains(n));
        let other: Vec<String> = other.map(|(n, why)| format!("{n} failed: {why}")).collect();
        if !other.is_empty() {
            return Err(other.join("; "));
        }
        for n in names {
            if self.held.contains(n) {
                return Err(format!("{n} was expected to fail and held: flip its mark"));
            }
        }
        Ok(())
    }
}

/// Evaluates every mirror on the run.
pub fn evaluate(r: &PremiseRun) -> Report {
    let mut out = Report {
        order: r.logs.order,
        records: r.records.len(),
        ..Report::default()
    };
    for m in MIRRORS {
        let before = out.skipped.len();
        verdict(r, m, &mut out);
        let n = if out.skipped.len() > before {
            0
        } else {
            (m.asks)(r).len()
        };
        if n == 0 && out.records > 0 {
            out.held.retain(|name| *name != m.name);
            out.not_evaluated.retain(|x| x.0 != m.name);
        }
        out.count(
            m.name,
            n,
            m.may_ask_none.iter().find(|x| (x.is)(r)).map(|x| x.why),
        );
    }
    out
}

/// Evaluates `m` on the run, into `out`.
fn verdict(r: &PremiseRun, m: &Mirror, out: &mut Report) {
    if m.orders && r.logs.order == LaneOrder::Calls {
        out.skipped.push((m.name, "no occurrence in the recording"));
        return;
    }
    if m.records && r.records.is_empty() {
        out.skipped
            .push((m.name, "the recording was not cut into records"));
        return;
    }
    if m.name == "seen_upto" && r.saws.is_empty() {
        out.skipped
            .push((m.name, "the session made no saw call, so it saw no record"));
        return;
    }
    let replays = ["replays_match", "replay_ok"].contains(&m.name);
    match (m.check)(r) {
        Ok(()) if replays && r.replays.iter().any(|p| p.want.is_none()) => {
            out.skipped.push((
                m.name,
                "a replay is in no record, so its launches were compared with no plan",
            ));
            return;
        }
        Ok(()) => out.held.push(m.name),
        Err(why) => out.failed.push((m.name, why)),
    }
    if !m.not_evaluated.is_empty() {
        out.not_evaluated.push((m.name, m.not_evaluated));
    }
}
