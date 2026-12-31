//! **Which units of the store of states each request of a step reads and writes**, by the words
//! that the step uploads: the one place that reads those tables. A state may stay where it is, or
//! go from one unit into another, so that the old one is still there for a later request; and a row
//! of a prompt may leave a second state on its way, after a whole page. It needs no GPU, and
//! `tests/graph_units.rs` tests it in every build.
//!
//! The tables, each with a word for every place of the plan's class, live or not: `from`, the unit
//! that is read; `has`, whether there is a state in it; `to`, the unit that is written. Where the
//! plan's kernels leave states on the way, `to` has two parts of so many words: the units of those
//! states first, 0 for a row that leaves none, and then the ones of the last states. `cut` says in
//! front of which row of the record each stands, with a 0 before the first. A plan whose states all
//! stay in place may have one table `unit` for `from` and `to`.
//!
//! A plan over draft tokens gives each request `K` words of `to`, one more than it takes draft
//! tokens in a row, for a rejected one sends the request back to the state before it. A request
//! with a state and at most `K` steps leaves the state after its step `j` in word `j`; any other
//! leaves its last one alone, in its last word.
use std::collections::BTreeSet;

type R<T> = Result<T, String>;

/// **The tables of a plan whose kernels leave states on a prompt's way**, for each store that may
/// have them: where each state stands, the list by which a kernel finds its unit, and where each
/// request's part of that list begins. By the store's whole number: the store of pages with a
/// sliding window has a table `listed` too.
pub const ON_THE_WAY: [[&str; 3]; 4] = [
    [
        "Shared(\"cut.0\")",
        "Shared(\"listed.0\")",
        "Shared(\"entry.0\")",
    ],
    [
        "Shared(\"cut.1\")",
        "Shared(\"listed.1\")",
        "Shared(\"entry.1\")",
    ],
    [
        "Shared(\"cut.2\")",
        "Shared(\"listed.2\")",
        "Shared(\"entry.2\")",
    ],
    [
        "Shared(\"cut.3\")",
        "Shared(\"listed.3\")",
        "Shared(\"entry.3\")",
    ],
];

/// Those of [`ON_THE_WAY`] among the tables `names` of a step: none where no store has a table of
/// cuts.
///
/// # Errors
/// A table of cuts of a store that is not among those.
pub fn on_the_way<'a>(names: impl IntoIterator<Item = &'a str>) -> R<Vec<&'static str>> {
    let names: BTreeSet<&str> = names.into_iter().collect();
    let cuts = || ON_THE_WAY.iter().filter(|of| names.contains(of[0]));
    if let Some(other) = names
        .iter()
        .find(|n| n.starts_with("Shared(\"cut.") && !cuts().any(|of| of[0] == **n))
    {
        return Err(format!(
            "{other}: a table of cuts of a store that this program does not know"
        ));
    }
    Ok(cuts()
        .flatten()
        .copied()
        .filter(|n| names.contains(n))
        .collect())
}

/// What a request of a step does with the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Moves {
    /// The unit with the state that it goes on from. `None`: it begins.
    pub reads: Option<u64>,
    /// The unit that its words name for that, whether there is a state or not.
    pub named: u64,
    /// The unit that gets the state on the way.
    pub keeps: Option<u64>,
    /// The units that get the states after its steps before the last, in order, where a plan over
    /// draft tokens keeps the state after each. Empty else.
    pub tried: Vec<u64>,
    /// The unit that gets its last state.
    pub leaves: u64,
}

impl Moves {
    /// It writes its last state over the one that it went on from.
    pub fn in_place(&self) -> bool {
        self.reads == Some(self.leaves)
    }

    /// The unit with the state after its first `n` steps of `all`, if the step kept it.
    pub fn after(&self, n: usize, all: usize) -> Option<u64> {
        if n == all {
            Some(self.leaves)
        } else {
            self.tried.get(n.checked_sub(1)?).copied()
        }
    }

    /// Every unit that it writes, with what goes there.
    fn writes(&self) -> impl Iterator<Item = (u64, &'static str)> + '_ {
        let tried = self
            .tried
            .iter()
            .map(|u| (*u, "a state before its last one"));
        std::iter::once((self.leaves, "its last state"))
            .chain(self.keeps.map(|u| (u, "its state on the way")))
            .chain(tried)
    }
}

/// The words of the step's tables, each as it went up.
#[derive(Clone, Debug)]
pub struct Tables {
    pub from: Vec<u32>,
    pub to: Vec<u32>,
    pub has: Vec<u32>,
    /// Only where the plan's kernels leave states on the way.
    pub cut: Option<Vec<u32>>,
    /// How many words of `to` each request has. 1, but for a plan over draft tokens.
    pub each: usize,
}

/// A step, as far as the tables are held against it.
#[derive(Clone, Copy, Debug)]
pub struct Step<'a> {
    /// The places of the plan's class.
    pub places: usize,
    /// Of each request the rows before the step, and those of the step.
    pub rows: &'a [(u32, u32)],
    /// The rows of a page.
    pub page: u32,
}

/// The units of `all` that somebody writes, each once.
pub fn written(all: &[Moves]) -> Vec<u64> {
    all.iter()
        .flat_map(|m| m.writes().map(|w| w.0))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// The units of `all`, read or written, each once.
pub fn touched(all: &[Moves]) -> Vec<u64> {
    all.iter()
        .flat_map(|m| m.writes().map(|w| w.0).chain(m.reads))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// **What each request of `step` reads and writes by `t`.**
///
/// # Errors
/// The first word that is not as the step's requests need it, and two requests with one unit
/// ([`apart`]).
pub fn of_tables(t: &Tables, step: &Step<'_>) -> R<Vec<Moves>> {
    let (n, places) = (step.rows.len(), step.places);
    let parts = if t.cut.is_some() { 2 } else { 1 };
    if t.each == 0 || t.each > 1 && parts > 1 {
        return Err(format!(
            "{} units for each request's steps, and states on the way: {}",
            t.each,
            parts > 1
        ));
    }
    let to = (parts - 1) * places + n * t.each;
    let short = [
        ("from", t.from.len(), n),
        ("has", t.has.len(), n),
        ("to", t.to.len(), to),
    ];
    if let Some((name, is, want)) = short.into_iter().find(|(_, is, want)| is < want) {
        return Err(format!(
            "the table {name} has {is} words, {n} requests in a class of {places} need {want}"
        ));
    }
    if n > places || t.cut.as_ref().is_some_and(|c| c.len() <= n || c[0] != 0) {
        return Err(format!(
            "{n} requests in a class of {places}, and the places of the states on the way {:?}",
            t.cut
        ));
    }
    let (mut out, mut start) = (vec![], 0u32);
    for (r, (before, rows)) in step.rows.iter().enumerate() {
        let own = &t.to[(parts - 1) * places + r * t.each..][..t.each];
        // Each step's state, where the request goes on from one and has no more steps than places;
        // else the last alone, in the last place.
        let steps = usize::try_from(*rows)
            .ok()
            .filter(|n| *before > 0 && (1..=t.each).contains(n))
            .unwrap_or(0);
        let (tried, last) = if steps > 0 {
            (&own[..steps - 1], own[steps - 1])
        } else {
            (&own[..0], own[t.each - 1])
        };
        let (named, leaves) = (u64::from(t.from[r]), u64::from(last));
        if t.has[r] != u32::from(*before > 0) {
            return Err(format!(
                "request {r} has {before} rows, and the word that says whether it has a state is {}",
                t.has[r]
            ));
        }
        if named == 0 || leaves == 0 || tried.contains(&0) {
            return Err(format!(
                "request {r} is given unit 0, which is nobody's: it reads {named} and leaves {leaves}, before that {tried:?}"
            ));
        }
        let mut keeps = None;
        if let Some(cut) = &t.cut {
            let way = cut[r + 1].checked_sub(start).filter(|way| way < rows);
            let way = way.ok_or(format!(
                "request {r}: a state in front of row {} of the record, its own are {start} and {rows} more",
                cut[r + 1]
            ))?;
            keeps = Some(u64::from(t.to[r])).filter(|u| *u != 0);
            if keeps.is_some() != (way > 0) {
                return Err(format!(
                    "request {r}: its state on the way stands behind {way} of its rows, and its unit is {}",
                    t.to[r]
                ));
            }
            if way > 0 && !(before + way).is_multiple_of(step.page) {
                return Err(format!(
                    "request {r}: a state on the way behind {} of its rows, which is no page's end",
                    before + way
                ));
            }
        }
        let tried = tried.iter().copied().map(u64::from).collect();
        out.push(Moves {
            reads: (*before > 0).then_some(named),
            named,
            keeps,
            tried,
            leaves,
        });
        start += rows;
    }
    apart(&out)?;
    Ok(out)
}

/// **No two of `all` have a unit between them, and each writes units that nobody goes on from**,
/// but its last state over its own old one.
///
/// # Errors
/// The first unit that is not so.
pub fn apart(all: &[Moves]) -> R<()> {
    for (r, one) in all.iter().enumerate() {
        for (i, (unit, what)) in one.writes().enumerate() {
            let own = what == "its last state" && unit == one.named;
            for (q, other) in all.iter().enumerate() {
                if other.named == unit && !(own && q == r) {
                    return Err(format!("request {r} writes {what} into unit {unit}, from which request {q} goes on"));
                }
                let twice = other
                    .writes()
                    .enumerate()
                    .find(|(k, (u, _))| *u == unit && (q, *k) != (r, i));
                if let Some((_, (_, w))) = twice {
                    return Err(format!(
                        "request {r} writes {what} into unit {unit}, and request {q} {w}"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// **Two sets whose steps went one behind the other, over draft tokens**: the states after rejected
/// ones go back as each step ends, and the second set may get those units. So they may have units
/// between them, but none that somebody still goes on from: the first set's step writes none that
/// the `second` one reads, and that one's touches none in which the first set's requests stay,
/// `stay`.
///
/// # Errors
/// The first unit that is not so.
pub fn one_behind_the_other(first: &[Moves], stay: &[u64], second: &[Moves]) -> R<()> {
    let named: BTreeSet<u64> = second.iter().map(|m| m.named).collect();
    if let Some(u) = written(first).into_iter().find(|u| named.contains(u)) {
        return Err(format!(
            "set 0 writes unit {u}, from which a request of set 1 goes on"
        ));
    }
    match touched(second).into_iter().find(|u| stay.contains(u)) {
        Some(u) => Err(format!(
            "set 1 uses unit {u}, in which a request of set 0 stays"
        )),
        None => Ok(()),
    }
}

/// **Each request goes on from the state that its own step before left**: `left` has by request the
/// unit of that one, none for a request that begins.
///
/// # Errors
/// The first one that does not.
pub fn goes_on(all: &[Moves], left: &[Option<u64>]) -> R<()> {
    if all.len() != left.len() {
        return Err(format!(
            "{} requests, and what {} left",
            all.len(),
            left.len()
        ));
    }
    match all
        .iter()
        .zip(left)
        .enumerate()
        .find(|(_, (m, left))| m.reads != **left)
    {
        Some((r, (m, left))) => Err(format!(
            "request {r} goes on from unit {:?}, its step before left its state in {left:?}",
            m.reads
        )),
        None => Ok(()),
    }
}

/// **The units whose states changed are those that the step writes**, in each of `regions` regions
/// of the store: region and unit of each that changed.
///
/// # Errors
/// How many that are due did not, and the first that changed and should have stayed.
pub fn changed(all: &[Moves], regions: usize, got: &BTreeSet<(usize, u64)>) -> R<()> {
    let due: BTreeSet<(usize, u64)> = (0..regions)
        .flat_map(|r| written(all).into_iter().map(move |u| (r, u)))
        .collect();
    let (lacks, more): (Vec<_>, Vec<_>) = (
        due.difference(got).collect(),
        got.difference(&due).collect(),
    );
    let what = |u: u64| match u {
        0 => "nobody's",
        u if all.iter().any(|m| m.reads == Some(u)) => "an old state that stays",
        _ => "no unit of the step",
    };
    match (lacks.first(), more.first()) {
        (None, None) => Ok(()),
        (lack, more_) => Err(format!(
            "{} states of {} stay as they were, the first {lack:?} (region, unit), and {} others change, the first {more_:?}{}",
            lacks.len(),
            due.len(),
            more.len(),
            more_.map_or(String::new(), |(_, u)| format!(": {}", what(*u)))
        )),
    }
}

/// **The faults that the checks above are for, made in a step's own words**: how many could be
/// made, each refused. The new state in another unit; the old state changed though it stays; the
/// old unit read again after a step that wrote another one; the state on the way in a unit that
/// another request uses, and in its own old one.
///
/// # Errors
/// A fault that passed.
pub fn planted(t: &Tables, step: &Step<'_>, (all, left): (&[Moves], &[Option<u64>])) -> R<usize> {
    let n = all.len();
    let mut seen = 0;
    let mut refused = |what: &str, passes: bool| {
        seen += 1;
        if passes {
            Err(format!("planted: {what} was not seen"))
        } else {
            Ok(())
        }
    };
    let right: BTreeSet<(usize, u64)> = written(all).into_iter().map(|u| (0, u)).collect();
    let free = (1..)
        .find(|u| !touched(all).contains(u))
        .unwrap_or(u64::MAX);
    if let Some(first) = right.first() {
        let mut moved = right.clone();
        moved.remove(first);
        moved.insert((0, free));
        refused(
            "a new state in another unit",
            changed(all, 1, &moved).is_ok(),
        )?;
    }
    if let Some(old) = touched(all).into_iter().find(|u| !right.contains(&(0, *u))) {
        let mut more = right.clone();
        more.insert((0, old));
        refused(
            "an old state that was to stay and changed",
            changed(all, 1, &more).is_ok(),
        )?;
    }
    // After this step each goes on from what it left. With another unit in that word the next step
    // reads an older state, or another request's.
    let next: Vec<Moves> = all
        .iter()
        .map(|m| Moves {
            reads: Some(m.leaves),
            ..m.clone()
        })
        .collect();
    let after: Vec<Option<u64>> = all.iter().map(|m| Some(m.leaves)).collect();
    if goes_on(&next, &after).is_err() || goes_on(all, left).is_err() {
        return Err("a right step is refused".into());
    }
    for r in 0..n {
        let mut old = next.clone();
        old[r].reads = Some(all[r].reads.filter(|u| *u != all[r].leaves).unwrap_or(free));
        refused(
            "a step that goes on from an old unit",
            goes_on(&old, &after).is_ok(),
        )?;
    }
    for r in (0..n).filter(|r| all[*r].keeps.is_some()) {
        let mut others: Vec<u64> = all
            .iter()
            .enumerate()
            .filter(|(q, _)| *q != r)
            .flat_map(|(_, m)| m.writes().map(|w| w.0).chain(m.reads))
            .collect();
        others.extend([all[r].leaves, all[r].named, 0]);
        for unit in others {
            let mut bad = t.clone();
            bad.to[r] = u32::try_from(unit).unwrap_or(0);
            refused(
                "a state on the way in a unit that is used",
                of_tables(&bad, step).is_ok(),
            )?;
        }
    }
    // A state before the last one: where the request goes on from, in the unit of its last one, in
    // nobody's, and in one of another request.
    for r in (0..n).filter(|r| !all[*r].tried.is_empty()) {
        let other = all
            .iter()
            .enumerate()
            .find(|(q, _)| *q != r)
            .map(|(_, m)| m.leaves);
        for unit in [all[r].leaves, all[r].named, 0].into_iter().chain(other) {
            for j in 0..all[r].tried.len() {
                let mut bad = t.clone();
                bad.to[r * t.each + j] = u32::try_from(unit).unwrap_or(0);
                refused(
                    "a state before the last one in a unit that is used",
                    of_tables(&bad, step).is_ok(),
                )?;
            }
        }
    }
    Ok(seen)
}

/// Of the graphs of a step on one GPU, which have `calls` calls each, that one which has call `i`
/// of all: its number, its first call and the one behind its last.
#[allow(dead_code, reason = "the walk over a step asks it of the probe alone")]
pub fn graph_of(calls: &[usize], i: usize) -> Option<(usize, usize, usize)> {
    let mut lo = 0;
    for (nth, n) in calls.iter().enumerate() {
        if i < lo + n {
            return Some((nth, lo, lo + n));
        }
        lo += n;
    }
    None
}

/// The graph that has call `i` once a fault in it has made all calls `now`, which may be some more
/// or fewer: its number, and its calls among those. `None`: none is left.
#[allow(dead_code, reason = "the walk over a step asks it of the probe alone")]
pub fn changed_graph(
    calls: &[usize],
    i: usize,
    now: usize,
) -> Option<(usize, std::ops::Range<usize>)> {
    let (nth, lo, hi) = graph_of(calls, i)?;
    let end = (hi + now).checked_sub(calls.iter().sum())?;
    (lo < end && end <= now).then_some((nth, lo..end))
}
