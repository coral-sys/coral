//! **Which items of a view give no byte that another one does not give.** The rows of a request
//! read the same keys, each up to its own position: a step of 1,024 rows of one text of 131,056
//! tokens names 8,191 pages for each of them, and one row names all that the others do. Where the
//! bytes of a view are asked and not whose they are, that row stands for all. Where it is asked
//! whose they are, a row's points are told as the first ones of that row's ([`Reached`]).
use crate::oracle::par_map;
use super::{reads, index_word_reads, Eval, PointRun};
use coral_plan_ir::data::{AffineData, CellData, LinearData, WordData};
use coral_plan_analysis::args::{affine_at, linear_at};
use coral_tester_facts::box_points::Coords;
use coral_tester_facts::int_facts::guards_at;
use std::collections::{BTreeMap, BTreeSet};

/// The most pairs of an item and a value of the choosing coordinate that are looked at.
const PAIRS: i64 = 1 << 22;
/// With how many of the items that stand already one more is compared.
const LAST: usize = 8;

/// Whether `a` reads coordinate `d`, by itself or by the index of a word.
fn read(a: &AffineData, d: usize) -> bool {
    reads(&a.linear, d) || index_word_reads(a, d)
}

/// Whether `l` reads no other coordinates of a box of rank `rank` than `among`.
fn within(l: &LinearData, among: &[usize], rank: usize) -> bool {
    (0..rank).all(|d| among.contains(&d) || !reads(l, d))
}

/// The same for all of `a`.
fn all_within(a: &AffineData, among: &[usize], rank: usize) -> bool {
    within(&a.linear, among, rank) && a.words.iter().all(|w| within(&w.1.index, among, rank))
}

/// **The items below the first of `bounds` that need no walk**: each point of theirs where all
/// `guards` hold has the same place in `cells` as a point of an item that is not among them.
///
/// None where a cell reads the item. A guard may tie the item to one other coordinate alone, as a
/// row to its request (`starts[r] <= t && t < starts[r + 1]`): so the items are compared for each
/// value of that one by itself. For it every other guard with the item is a number that the item
/// gives, and more that it does not give; one item covers another whose numbers are nowhere larger.
/// What cannot be worked out here is walked.
pub(super) fn covered(
    e: &Eval<'_>,
    bounds: &[i64],
    guards: &[AffineData],
    cells: &[CellData],
) -> BTreeSet<i64> {
    stand_for(e, bounds, guards, cells).into_keys().collect()
}

/// Which item has the points of one that needs no walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum By {
    /// It has no point.
    Nobody,
    /// This one has them all, and both have points at one value of the choosing coordinate alone.
    One(i64),
    /// Several, or one that has points of others too.
    Several,
}

/// The items of [`covered`], each with who stands for it.
pub(super) fn stand_for(
    e: &Eval<'_>,
    bounds: &[i64],
    guards: &[AffineData],
    cells: &[CellData],
) -> BTreeMap<i64, By> {
    let several = bounds.first().is_some_and(|n| *n > 1);
    if !several || cells.iter().any(|c| read(&c.offset, 0)) || !guards.iter().any(|g| read(g, 0)) {
        return BTreeMap::new();
    }
    compared(e, bounds, guards).unwrap_or_default()
}

/// A guard with the item, as a number that it gives, and the words whose place hangs on a
/// coordinate that is left open.
struct Reach<'g> {
    given: AffineData,
    open: Vec<&'g (i64, WordData)>,
}

/// An item that no other one covers, and the number that it gives to each guard.
struct Stands {
    item: i64,
    gives: Vec<i64>,
}

/// [`covered`], or `None` where a number of it is not known.
fn compared(e: &Eval<'_>, bounds: &[i64], guards: &[AffineData]) -> Option<BTreeMap<i64, By>> {
    let rank = bounds.len();
    let ties = |g: &AffineData, d: usize| read(g, 0) && read(g, d) && all_within(g, &[0, d], rank);
    // One that a guard reads by a word, as a request by the first of its rows. One that it reads as
    // a plain term is no such: there the item gives a number, as the position up to which a row of
    // a picture reads (`j < high[t]`), and by each of 131,072 positions no two rows would ever be
    // compared.
    let by_word = |d: &usize| {
        guards
            .iter()
            .any(|g| ties(g, *d) && index_word_reads(g, *d))
    };
    let few = |d: &usize| {
        bounds[0]
            .checked_mul(bounds[*d])
            .is_some_and(|n| n <= PAIRS)
    };
    let plain = |d: &usize| guards.iter().any(|g| ties(g, *d)) && few(d);
    let chooser = (1..rank).find(by_word).or_else(|| (1..rank).find(plain));
    let fixed: Vec<usize> = [0].into_iter().chain(chooser).collect();
    let turns = chooser.map_or(1, |d| bounds[d]);
    if bounds[0].checked_mul(turns)? > PAIRS {
        return None;
    }
    let of_item = guards.iter().filter(|g| read(g, 0));
    let (chooses, others): (Vec<&AffineData>, Vec<&AffineData>) =
        of_item.partition(|g| all_within(g, &fixed, rank));
    let chooses: Vec<AffineData> = chooses.into_iter().cloned().collect();
    let reaches = others.into_iter().map(|g| {
        let (known, open): (Vec<_>, Vec<_>) = g
            .words
            .iter()
            .partition(|w| within(&w.1.index, &fixed, rank));
        let given = AffineData {
            linear: g.linear.clone(),
            words: known.into_iter().cloned().collect(),
        };
        Reach { given, open }
    });
    let reaches: Vec<Reach<'_>> = reaches.collect();
    // By the choosing coordinate and the places of the open words: what each item gives that stands
    // so far.
    let mut stand: BTreeMap<(i64, Vec<i64>), Vec<Stands>> = BTreeMap::new();
    let mut out = BTreeMap::new();
    // The items that have points at one value of the choosing coordinate alone.
    let mut of_one = BTreeSet::new();
    let mut pt = vec![0; rank];
    // The last row of a request reaches the furthest, so it comes first.
    for item in (0..bounds[0]).rev() {
        pt[0] = item;
        let (mut needed, mut by) = (false, vec![]);
        for turn in 0..turns {
            if let Some(d) = chooser {
                pt[d] = turn;
            }
            if !guards_at(e.mem, e.args, &pt, &chooses)? {
                continue;
            }
            let mut gives = Vec::with_capacity(reaches.len());
            let mut places = vec![];
            for r in &reaches {
                gives.push(affine_at(e.mem, e.args, &pt, &r.given)?);
                for (_, w) in &r.open {
                    places.push(linear_at(e.args, &pt, &w.index)?);
                }
            }
            let there = stand.entry((turn, places)).or_default();
            let covers = |x: &&Stands| x.gives.iter().zip(&gives).all(|(a, b)| a >= b);
            let found = there.iter().rev().take(LAST).find(covers).map(|x| x.item);
            by.push(found);
            if found.is_none() {
                there.push(Stands { item, gives });
                needed = true;
            }
        }
        if by.len() == 1 {
            of_one.insert(item);
        }
        if !needed {
            let who = match by[..] {
                [] => By::Nobody,
                [Some(one)] if of_one.contains(&one) => By::One(one),
                _ => By::Several,
            };
            out.insert(item, who);
        }
    }
    Some(out)
}

/// **What a guard that reads the item says along the runs of one item.**
struct Along<'r> {
    guard: &'r AffineData,
    /// By run, its number at the first point and at the last.
    ends: Vec<(i64, i64)>,
    /// Whether it never goes up from one point to a later one.
    falls: bool,
}

/// **Each guard that reads the item, along the runs of one item**, for whoever asks how many of its
/// first points another item has.
pub(super) struct Reached<'r> {
    guards: Vec<Along<'r>>,
    runs: &'r [(PointRun, Coords)],
    /// By run: how many points stand before it.
    before: Vec<u64>,
    /// How many points a run has for one of its stretch, which differ in a coordinate that no guard
    /// reads.
    unit: u64,
}

impl<'r> Reached<'r> {
    /// Of the runs `runs`, all those of one item and in order, `unit` values of the free coordinate
    /// a point.
    ///
    /// # Errors
    /// A guard without a value.
    pub(super) fn of(
        e: &Eval<'_>,
        guards: &'r [AffineData],
        runs: &'r [(PointRun, Coords)],
        unit: u64,
    ) -> Result<Reached<'r>, String> {
        let along = |guard: &'r AffineData| -> Result<Along<'r>, String> {
            let one = |k: usize| -> Result<(i64, i64), String> {
                let (run, last) = &runs[k];
                Ok((at(e, guard, &run.at.x)?, at(e, guard, &last.x)?))
            };
            let ends = par_map(runs.len(), 64, &one);
            let ends = ends.into_iter().collect::<Result<Vec<_>, String>>()?;
            let falls =
                ends.iter().all(|x| x.0 >= x.1) && ends.windows(2).all(|w| w[0].1 >= w[1].0);
            Ok(Along { guard, ends, falls })
        };
        let of_item = guards.iter().filter(|g| read(g, 0));
        let guards = of_item.map(along).collect::<Result<Vec<_>, String>>()?;
        let mut all = 0;
        let before = runs.iter().map(|(run, _)| {
            all += run.n as u64;
            all - run.n as u64
        });
        let before = before.collect();
        Ok(Reached {
            guards,
            runs,
            before,
            unit: unit.max(1),
        })
    }

    /// **How many of the first points `item` has**, whose points are all among these: `None` where
    /// they are not the first ones, by what the guards say.
    ///
    /// # Errors
    /// A guard without a value.
    pub(super) fn first_ones(&self, e: &Eval<'_>, item: i64) -> Result<Option<u64>, String> {
        let (Some((first, _)), Some((last, _))) = (self.runs.first(), self.runs.last()) else {
            return Ok(Some(0));
        };
        let mut pt = first.at.x.clone();
        pt[0] = item;
        let mut points = self.before[self.runs.len() - 1] + last.n as u64;
        for g in &self.guards {
            // What the item gives to a guard is a number of its own, so it is as much less at each
            // point.
            let less = g.ends[0].0 - at(e, g.guard, &pt)?;
            if less == 0 {
                continue;
            }
            if !g.falls {
                return Ok(None);
            }
            let whole = g.ends.partition_point(|x| x.1 >= less);
            let (Some((from, to)), Some((run, _))) = (g.ends.get(whole), self.runs.get(whole))
            else {
                continue;
            };
            // Along a run a guard goes by even steps.
            let unit = self.unit.min(run.n as u64);
            let steps = (run.n as u64 / unit) as i64;
            let some = if *from < less {
                0
            } else {
                (from - less) * (steps - 1) / (from - to) + 1
            };
            points = points.min(self.before[whole] + some as u64 * unit);
        }
        Ok(Some(points))
    }
}

/// Guard `g` at the point `pt`.
fn at(e: &Eval<'_>, g: &AffineData, pt: &[i64]) -> Result<i64, String> {
    affine_at(e.mem, e.args, pt, g).ok_or_else(|| format!("a guard has no value at {pt:?}"))
}
