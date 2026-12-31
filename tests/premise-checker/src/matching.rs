//! Occurrences from content: a driver that names none (the real session in a plain build: they are
//! ghost) still submits each record as one plan's events in the plan's order. The recording of one
//! device is cut into records by matching each submission against the events the plans list on that
//! device's row (`judge::lists` reads them from the plans' data): a launch by its kernels, devices
//! and the prints of their plan data, an upload and a read-back by their kind and length, a replay
//! by the launches its graph was captured from, which are a stretch of consecutive launches of the
//! list. Each submission then gets its (record, unit, event), a replay one for each launch event,
//! from the plan, not from the call order. Matching is in order, so on one device a match gives
//! `logs_ordered` and `submissions_at_most_once` there: a submission out of the plan's order, one
//! missing, or one the plan does not have makes a stretch that fits no plan, which is that
//! premise's counterexample. A stretch that fits two plans of one length, and no longer one, is a
//! finding too; a record the matcher took with a doubt (two events it cannot tell apart, or a
//! shorter plan fitting its prefix) is listed as ambiguous with why, beside the match.
//!
//! A record whose submissions follow a plan except for what a graph holds is taken as that plan's
//! record, and its replays stand for the launches the plan lists there: `replay_ok` then finds the
//! graph that holds others.
use crate::mirrors::{PremiseRun, RecordCalls};
use crate::recording::{BackendCall, Ended, Occurrence, Recording, SubmitCall, Work};
use std::collections::HashMap;

/// What a submission must be to be a plan's event on this row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expect {
    /// A launch of these kernels, each on its device with the print of its plan data, in contract
    /// order.
    Launch(Vec<(u64, u64, u64)>),
    /// A copy from a host buffer onto the device, of this many bytes if the list knows.
    Upload(Option<u64>),
    /// A copy from the device into a host buffer, of this many bytes if the list knows.
    Read(Option<u64>),
    /// A copy between a host buffer and the device, either way (for a list that does not tell the
    /// direction).
    HostCopy,
}

impl Expect {
    /// A submission of kind `got` fits it.
    fn fits(&self, got: &Expect) -> bool {
        match (self, got) {
            (Expect::HostCopy, Expect::Upload(_) | Expect::Read(_)) => true,
            (Expect::Upload(None), Expect::Upload(_)) | (Expect::Read(None), Expect::Read(_)) => {
                true
            }
            _ => self == got,
        }
    }
}

/// One event of a plan on this row.
#[derive(Clone, Debug)]
pub struct RowEvent {
    /// The unit, in plan order.
    pub unit: u32,
    /// The event of the unit.
    pub local: u32,
    /// What its submission must be.
    pub expect: Expect,
    /// The device buffer that a copy with a host starts at, if the list knows: the copy shows where
    /// the record has it.
    pub copies: Option<u64>,
}

/// One plan's events on this row, in submission order.
#[derive(Clone, Debug)]
pub struct PlanList {
    /// The plan's index in the deployment.
    pub plan: usize,
    /// Its events on the row.
    pub events: Vec<RowEvent>,
}

/// The recording cut into records.
#[derive(Clone, Debug, Default)]
pub struct Matched {
    /// Each record: its plan and the index in the recording of its first and past-last call.
    pub records: Vec<(usize, usize, usize)>,
    /// Each matched submission: its index in the recording and its occurrence. A replay has
    /// several, one after the other: one for each launch event that the plan lists where it stands.
    pub occurrences: Vec<(usize, Occurrence)>,
    /// The records matched with a doubt, each with why: for example two events of one expectation
    /// (which of them a submission is, only the order says), a shorter plan that fits a prefix of
    /// the record, or a graph that does not hold what the plan lists.
    pub ambiguous: Vec<(u64, &'static str)>,
    /// What fit no plan, or two: the first such stretch, if any. Matching stops there.
    pub finding: Option<String>,
    /// The last record, when the recording ends inside it (a run read mid-record, or stopped by a
    /// fault): the plans whose events start with its submissions, its first call, and how many of
    /// its events were handed over.
    pub partial: Option<Partial>,
}

/// A record the recording ends inside.
#[derive(Clone, Debug)]
pub struct Partial {
    /// Its number.
    pub k: u64,
    /// The plans whose event lists its submissions begin.
    pub plans: Vec<usize>,
    /// Its first submission's call.
    pub first: usize,
    /// The events it handed over (a submission that may have handed over its work counts, and a
    /// replay's launch events each).
    pub submitted: usize,
}

/// The launches of pack call `packed`; none if there is no such call.
fn launches(rec: &Recording, packed: usize) -> Expect {
    match rec.calls.get(packed) {
        Some(BackendCall::Pack { launches, .. }) => Expect::Launch(launches.clone()),
        _ => Expect::Launch(vec![]),
    }
}

/// What submission `s`, call `call`, hands over, event by event: a replay's launch events in the
/// graph's order, one event for any other. Empty if it hands nothing over: it faulted before any
/// work reached the device. A graph of no event is one launch of nothing, which fits no plan.
fn handed(rec: &Recording, call: usize, s: &SubmitCall) -> Vec<Handed> {
    if let Ended::Fault { maybe: false, .. } = s.ended {
        return vec![];
    }
    let one = |got, packed| {
        vec![Handed {
            call,
            first: true,
            replay: false,
            got,
            packed,
        }]
    };
    match &s.work {
        Work::Launch { packed } => one(launches(rec, *packed), Some(*packed)),
        Work::Upload { dst, .. } => one(Expect::Upload(Some(dst.len)), None),
        Work::Read { src, .. } => one(Expect::Read(Some(src.len)), None),
        Work::Replay { packed, .. } if packed.is_empty() => {
            vec![Handed {
                call,
                first: true,
                replay: true,
                got: Expect::Launch(vec![]),
                packed: None,
            }]
        }
        Work::Replay { packed, .. } => {
            let event = |(i, p): (usize, &usize)| Handed {
                call,
                first: i == 0,
                replay: true,
                got: launches(rec, *p),
                packed: Some(*p),
            };
            packed.iter().enumerate().map(event).collect()
        }
    }
}

/// A packed launch's frame fits plan `plan`: bases (buffer, device, address) and parameters
/// (number, value).
pub type FrameFits<'a> = &'a dyn Fn(usize, &[(u64, u64, u64)], &[(u64, i64)]) -> bool;

/// One event that a submission hands over, as the matcher reads it.
struct Handed {
    /// The submission's call.
    call: usize,
    /// It is the submission's first event.
    first: bool,
    /// The submission is a replay.
    replay: bool,
    /// What it is.
    got: Expect,
    /// The pack call of a launch.
    packed: Option<usize>,
}

/// A handed event fits an event of a plan (the plan's index).
type Fits<'a> = &'a dyn Fn(usize, &RowEvent, &Handed) -> bool;

/// How submissions follow a plan ([`stands_for`]).
struct Stands {
    /// Each submission's call and its events of the plan, from the first to past the last.
    calls: Vec<(usize, usize, usize)>,
    /// The events that the submissions hand over.
    handed: usize,
    /// How many of those fit.
    fit: usize,
}

/// How the submissions of `subs` follow plan `p` when a replay stands for the launches that the
/// plan lists where it is, whatever its graph holds. A replay that no launch follows stands for all
/// of the plan's launches up to the next event that is none; before another launch, for as many as
/// its graph holds. `None`: some other submission is not the plan's, nothing but replays says that
/// this is the plan, or every graph holds the plan's launches (so its frame is what does not fit).
fn stands_for(p: &PlanList, subs: &[Handed], fits: Fits) -> Option<Stands> {
    let is_launch = |e: &RowEvent| matches!(e.expect, Expect::Launch(_));
    let (mut at, mut e, mut fit, mut others, mut wrong) = (0, 0, 0, 0, false);
    let mut out = vec![];
    while e < p.events.len() {
        let s = subs.get(at)?;
        let n = 1 + subs[at + 1..].iter().take_while(|x| !x.first).count();
        let same = p.events[e..]
            .iter()
            .zip(&subs[at..at + n])
            .filter(|(x, s)| fits(p.plan, x, s))
            .count();
        let run = p.events[e..].iter().take_while(|x| is_launch(x)).count();
        let more = subs
            .get(at + n)
            .is_some_and(|x| matches!(x.got, Expect::Launch(_)));
        let stands = match (s.replay, more) {
            (true, true) => n.min(run),
            (true, false) => run,
            (false, _) => same,
        };
        if stands == 0 {
            return None;
        }
        wrong |= stands != n
            || p.events[e..]
                .iter()
                .zip(&subs[at..at + n])
                .any(|(x, s)| !x.expect.fits(&s.got));
        others += usize::from(!s.replay);
        fit += same;
        out.push((s.call, e, e + stands));
        (at, e) = (at + n, e + stands);
    }
    (others > 0 && wrong).then_some(Stands {
        calls: out,
        handed: at,
        fit,
    })
}

/// How many records before a stretch that fits no plan are also tried as the place where the cut
/// went wrong: a plan of a few uploads can fit the beginning of a longer record.
const BACK: usize = 6;

/// The plan that the submissions follow the longest from one of the places `from`, and where they
/// leave it.
fn nearest(plans: &[PlanList], subs: &[Handed], from: &[usize], fits: Fits) -> String {
    let upto = |p: &PlanList, at: usize| {
        p.events
            .iter()
            .zip(&subs[at..])
            .take_while(|(e, s)| fits(p.plan, e, s))
            .count()
    };
    let all = from
        .iter()
        .flat_map(|at| plans.iter().map(move |p| (upto(p, *at), *at, p)));
    // A plan that fits to its end is no plan that is left.
    let Some((n, at, p)) = all
        .filter(|(n, _, p)| *n < p.events.len())
        .max_by_key(|x| x.0)
    else {
        return "there is no plan to compare with".into();
    };
    let (e, got) = (&p.events[n], subs.get(at + n));
    let why = match got {
        Some(s) if e.expect.fits(&s.got) => "its frame is not that plan's".to_string(),
        _ => format!("unit {} event {} is {:x?}", e.unit, e.local, e.expect),
    };
    format!(
        "from call {}, plan {} fits the first {n} of its {} events, then call {:?} is {}{:x?} and {why}",
        subs[at].call,
        p.plan,
        p.events.len(),
        got.map(|s| s.call),
        if got.is_some_and(|s| s.replay) { "a replay's " } else { "" },
        got.map(|s| &s.got)
    )
}

/// Cuts `rec` into records of the plans in `plans`, starting at record `first`. At each record the
/// plan whose whole event list fits the next submissions is taken; of several, the longest if no
/// other is as long. Otherwise two are a finding, and so is none, unless a plan's list is left only
/// by what graphs hold (`stands_for`). A recording that ends inside a record says so in
/// [`Matched::partial`].
pub fn match_records(rec: &Recording, plans: &[PlanList], first: u64) -> Matched {
    match_records_with(rec, plans, first, &|_, _, _| true)
}

/// As [`match_records`], where a launch fits a plan's event only if its packed frame also fits the
/// plan (`frame_fits`): plans with the same kernels in the same order (record classes of one model)
/// differ there.
pub fn match_records_with(
    rec: &Recording,
    plans: &[PlanList],
    first: u64,
    frame_fits: FrameFits,
) -> Matched {
    let subs: Vec<Handed> = (rec.calls.iter().enumerate())
        .flat_map(|(i, c)| match c {
            BackendCall::Submit(s) => handed(rec, i, s),
            _ => vec![],
        })
        .collect();
    let frame_ok = |q: usize, packed: Option<usize>| match packed.and_then(|p| rec.calls.get(p)) {
        Some(BackendCall::Pack { bases, params, .. }) => frame_fits(q, bases, params),
        _ => true,
    };
    let fits = |q: usize, e: &RowEvent, s: &Handed| e.expect.fits(&s.got) && frame_ok(q, s.packed);
    let mut out = Matched::default();
    let (mut at, mut k) = (0, first);
    while at < subs.len() {
        // A record ends where a submission does: no replay is of two records.
        let whole = |p: &&PlanList| {
            !p.events.is_empty()
                && p.events.len() <= subs.len() - at
                && subs.get(at + p.events.len()).is_none_or(|s| s.first)
                && (p.events.iter().zip(&subs[at..])).all(|(e, s)| fits(p.plan, e, s))
        };
        let fitting: Vec<&PlanList> = plans.iter().filter(whole).collect();
        // Every fitting plan fits the same submissions, so a shorter one fits a prefix of the
        // longest (a one-upload table update and the load): the longest is taken when it is alone
        // at its length, and the record is marked ambiguous.
        let longest = fitting.iter().max_by_key(|p| p.events.len()).copied();
        let nested = longest.is_some_and(|l| {
            fitting
                .iter()
                .filter(|p| p.events.len() == l.events.len())
                .count()
                == 1
        });
        // The recording may end inside a record (a run read mid-record, or stopped by a fault):
        // when no plan fits all that is left exactly, and what is left begins some plan's events,
        // it is that record cut short.
        let rest = &subs[at..];
        if !fitting.iter().any(|p| p.events.len() == rest.len()) {
            let begins = |p: &&PlanList| {
                rest.len() < p.events.len()
                    && (p.events.iter().zip(rest)).all(|(e, s)| fits(p.plan, e, s))
            };
            let starts: Vec<&PlanList> = plans.iter().filter(begins).collect();
            if let Some(p) = starts.first() {
                // Its submissions take their occurrences from the first such plan; more than one is
                // a doubt.
                out.place(k, p, rest);
                if starts.len() > 1 {
                    out.ambiguous
                        .push((k, "the record cut short begins two plans' events"));
                }
                let plans = starts.iter().map(|p| p.plan).collect();
                out.partial = Some(Partial {
                    k,
                    plans,
                    first: rest[0].call,
                    submitted: rest.len(),
                });
                return out;
            }
        }
        let p = match (fitting.as_slice(), longest) {
            ([p], _) => *p,
            (_, Some(l)) if nested => {
                out.ambiguous
                    .push((k, "a shorter plan's events are a prefix of this record's"));
                l
            }
            ([], _) => {
                let near = plans
                    .iter()
                    .filter_map(|p| stands_for(p, &subs[at..], &fits).map(|x| (p, x)));
                if let Some((p, stands)) = near.max_by_key(|x| x.1.fit) {
                    let n = stands.handed;
                    let occ = |e: &RowEvent| Occurrence {
                        k,
                        unit: e.unit,
                        local: e.local,
                    };
                    let placed = (stands.calls.iter()).flat_map(|&(call, lo, hi)| {
                        p.events[lo..hi].iter().map(move |e| (call, occ(e)))
                    });
                    out.occurrences.extend(placed);
                    out.ambiguous
                        .push((k, "a graph of it does not hold what the plan lists there"));
                    out.records.push((
                        p.plan,
                        subs[at].call,
                        subs.get(at + n).map_or(rec.calls.len(), |s| s.call),
                    ));
                    at += n;
                    k += 1;
                    continue;
                }
                let mut from: Vec<usize> = vec![at];
                let firsts = out.records.iter().rev().take(BACK).map(|r| r.1);
                from.extend(firsts.filter_map(|call| subs.iter().position(|s| s.call == call)));
                let near = nearest(plans, &subs, &from, &fits);
                let call = subs[at].call;
                out.finding = Some(format!(
                    "record {k}: the submissions from call {call} fit no plan's events; {near}"
                ));
                return out;
            }
            (many, _) => {
                let names: Vec<usize> = many.iter().map(|p| p.plan).collect();
                out.finding = Some(format!(
                    "record {k}: the submissions from call {} fit plans {names:?}",
                    subs[at].call
                ));
                return out;
            }
        };
        out.place(k, p, &subs[at..]);
        let twice = (p.events.iter().enumerate())
            .any(|(a, e)| p.events[a + 1..].iter().any(|e2| e2.expect == e.expect));
        if twice {
            out.ambiguous.push((
                k,
                "two of its events have one expectation: only the order tells them apart",
            ));
        }
        let end = subs
            .get(at + p.events.len())
            .map_or(rec.calls.len(), |s| s.call);
        out.records.push((p.plan, subs[at].call, end));
        at += p.events.len();
        k += 1;
    }
    out
}

impl Matched {
    /// Gives the events of plan `p` that `subs` begin with to those submissions, as record `k`'s.
    fn place(&mut self, k: u64, p: &PlanList, subs: &[Handed]) {
        for (e, s) in p.events.iter().zip(subs) {
            self.occurrences.push((
                s.call,
                Occurrence {
                    k,
                    unit: e.unit,
                    local: e.local,
                },
            ));
        }
    }

    /// Gives each launch, replay and host copy of `run` its record and what that record's plan
    /// lists there. A record cut short has the events of the first plan it begins.
    pub fn bind_launches(&self, lists: &[PlanList], run: &mut PremiseRun) {
        let mut at: HashMap<usize, Vec<Occurrence>> = HashMap::new();
        for (call, occ) in &self.occurrences {
            at.entry(*call).or_default().push(*occ);
        }
        let event = |o: &Occurrence| {
            let whole = self.records.get(o.k as usize).map(|r| r.0);
            let plan =
                whole.or_else(|| self.partial.as_ref().and_then(|p| p.plans.first().copied()));
            let events = lists
                .iter()
                .find(|p| Some(p.plan) == plan)
                .map_or(&[][..], |p| &p.events);
            events
                .iter()
                .find(|e| (e.unit, e.local) == (o.unit, o.local))
        };
        let listed = |o: &Occurrence| match event(o).map(|e| &e.expect) {
            Some(Expect::Launch(v)) => Some(v.clone()),
            _ => None,
        };
        for l in &mut run.launches {
            let Some(of) = at.get(&l.call) else { continue };
            l.record = of.first().map(|o| o.k);
            l.want = of.get(l.part).and_then(listed);
        }
        for r in &mut run.replays {
            r.want = at
                .get(&r.call)
                .map(|of| of.iter().filter_map(listed).collect());
        }
        for c in &mut run.copies {
            let Some(o) = at.get(&c.call).and_then(|of| of.first()) else {
                continue;
            };
            c.record = Some(o.k);
            c.buffer = event(o).and_then(|e| e.copies);
        }
    }

    /// The records as the mirrors read them, on device `device`.
    pub fn record_calls(&self, device: u64) -> Vec<RecordCalls> {
        self.records
            .iter()
            .map(|&(plan, lo, hi)| RecordCalls {
                device,
                plan,
                calls: (lo, hi),
            })
            .collect()
    }
}

/// `rec` with each matched submission's occurrences named, as a driver that names them would.
pub fn named(rec: &Recording, m: &Matched) -> Recording {
    let mut out = rec.clone();
    // What the driver had named of a matched submission is dropped; the other submissions keep
    // theirs.
    for (i, _) in &m.occurrences {
        if let Some(BackendCall::Submit(s)) = out.calls.get_mut(*i) {
            s.at.clear();
        }
    }
    for (i, occ) in &m.occurrences {
        if let Some(BackendCall::Submit(s)) = out.calls.get_mut(*i) {
            s.at.push(*occ);
        }
    }
    out
}
