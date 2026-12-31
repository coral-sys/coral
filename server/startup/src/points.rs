//! **A count for speed, not a check of correctness: nothing proved rests on it.** It counts at how
//! many points the host evaluates the facts of a batch that proposes
//! tokens. A wrong count costs time or refuses a plan, never a wrong token.
//!
//! The tokens of a plan that proposes mean nothing to the engine, so its check evaluates each
//! integer fact over them point by point, on the host, before every such batch (`check_uploads` of
//! coral-runtime-table-checks). A fact over three coordinates of a few hundred values each has
//! millions of points, and the server would stand still at each batch. So the start counts them,
//! and refuses a plan with a fact over what its longest step allows ([`points_allowed`]).
//!
//! **Plans that serve are not counted.** Startup shows once that the facts of their blocks follow
//! from the way the blocks are written (`written::block::open_written`). A fact that follows from
//! no such law is evaluated for every batch, and the scheduler prints at the start how many a plan
//! has.
//!
//! The count is the most points that the plan allows, by the way that check walks them
//! (`staged_facts::last_room` of coral-runtime-table-checks), or more:
//! - An `AllHold` over a run and a place, whose guards keep the place between a word of the run and
//!   the next word of the same table, is walked once for each run and once for each place. This
//!   holds if the words of the table rise, which another fact has to say; a table whose words do
//!   not makes the check refuse the batch.
//! - Every other fact counts whole: each value of each coordinate. A `Distinct` and an `Apart` are
//!   walked like that. The check may skip some points of an `AllHold` of another form, and then
//!   this count is too high.
//! - Facts that no batch evaluates are not counted: that the two buffers of a copy have the same
//!   words, and those that read a word that the copy does not bring, as those of the cache write
//!   do.
use crate::uses::step_size;
use coral_plan_schema::planned::{PlanPurpose, PlanUses};
use coral_plan_schema::data::{
    AffineWire, AssertWire, DeploymentWire, EventWire, LinearWire, VarWire, WordKindWire, WordWire,
};
use coral_plan_schema::ids::BufferIxWire;
use std::collections::{BTreeMap, BTreeSet};

/// The fact with the most points: where it is, and how many it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Dearest {
    /// Its points.
    pub points: u64,
    /// The plan.
    pub plan: usize,
    /// The unit whose copy brings the words.
    pub unit: usize,
    /// The fact, by its place among those that hold after the copy.
    pub fact: usize,
}

/// The largest value of `l`, with the parameters in the ranges `params` and coordinate `d` below
/// `tops[d]`.
fn most(l: &LinearWire, params: &[(i64, i64)], tops: &[i64]) -> i64 {
    let term = |(k, v): &(i64, VarWire)| {
        let (least, most) = match v {
            VarWire::Param(p) => params.get(p.0 as usize).copied().unwrap_or((0, i64::MAX)),
            VarWire::Dim(d) => (
                0,
                tops.get(*d as usize)
                    .map_or(i64::MAX, |n| n.saturating_sub(1)),
            ),
            _ => (0, i64::MAX),
        };
        k.saturating_mul(if *k < 0 { least } else { most })
    };
    if !l.stride_terms.is_empty() {
        return i64::MAX;
    }
    l.terms
        .iter()
        .map(term)
        .fold(l.constant, i64::saturating_add)
}

/// Whether the guards of a fact over a run (coordinate 0) and a place (coordinate 1) keep the place
/// between the run's word and the next word of its table. One guard that the check cannot follow,
/// because it has a stride or a word that is found by the place, makes this false for the whole
/// fact.
fn run_by_run(guards: &[AffineWire], rank: usize) -> bool {
    let follows = |g: &AffineWire| {
        let plain = |l: &LinearWire| l.stride_terms.is_empty();
        plain(&g.linear)
            && g.words.iter().all(|(_, w)| {
                plain(&w.index) && w.index.terms.iter().all(|(_, v)| *v != VarWire::Dim(1))
            })
    };
    // The guard `sign * place + constant - sign * word`, with a word for each run.
    let beside = |g: &AffineWire, sign: i64, constant: i64| match &g.words[..] {
        [(c, w)] if *c == -sign && w.index.terms == [(1, VarWire::Dim(0))] => {
            (g.linear.terms == [(sign, VarWire::Dim(1))] && g.linear.constant == constant)
                .then(|| w.clone())
        }
        _ => None,
    };
    let next = |w: &WordWire| WordWire {
        index: LinearWire {
            constant: w.index.constant.saturating_add(1),
            ..w.index.clone()
        },
        ..w.clone()
    };
    let ends: Vec<_> = guards.iter().filter_map(|g| beside(g, -1, -1)).collect();
    rank == 2
        && guards.iter().all(follows)
        && guards
            .iter()
            .filter_map(|g| beside(g, 1, 0))
            .any(|w| ends.contains(&next(&w)))
}

/// The points of one family: how often the batch check evaluates its guards. `leaves_out`: it is
/// an `AllHold`, whose walk skips what the guards rule out.
fn points(
    bounds: &[LinearWire],
    guards: &[AffineWire],
    params: &[(i64, i64)],
    leaves_out: bool,
) -> u64 {
    let mut tops: Vec<i64> = vec![];
    for b in bounds {
        tops.push(most(b, params, &tops).max(0));
    }
    let product = |t: &[i64]| {
        t.iter()
            .fold(1u64, |n, x| n.saturating_mul(x.unsigned_abs()))
    };
    match tops.split_last() {
        Some((last, rest)) if leaves_out && run_by_run(guards, tops.len()) => {
            product(rest).saturating_add(last.unsigned_abs())
        }
        _ => product(&tops),
    }
}

/// The buffers whose cells an event reads or writes.
fn moved(e: &EventWire) -> BTreeSet<u64> {
    e.reads
        .iter()
        .chain(&e.writes)
        .flat_map(|v| &v.cells)
        .map(|c| c.buffer.0)
        .collect()
}

/// Whether every word of these terms lies in one of the buffers `of`.
fn words_in<'a>(terms: impl Iterator<Item = &'a AffineWire>, of: &BTreeSet<u64>) -> bool {
    terms.flat_map(|a| &a.words).all(
        |(
            _,
            WordWire {
                buffer: BufferIxWire(b),
                ..
            },
        )| of.contains(b),
    )
}

/// Whether fact `a` says that two buffers have the same words, in the form by which startup knows
/// it (`pair_of` of coral-plan-devices). No batch evaluates it word by word.
fn same_words(a: &AssertWire) -> bool {
    let AssertWire::AllHold {
        rank: 1,
        bounds,
        guards,
        conclusion,
    } = a
    else {
        return false;
    };
    let number = |l: &LinearWire| l.terms.is_empty() && l.stride_terms.is_empty();
    let own = |w: &WordWire| {
        w.kind == WordKindWire::I32
            && w.index
                == LinearWire {
                    constant: 0,
                    terms: vec![(1, VarWire::Dim(0))],
                    stride_terms: vec![],
                }
    };
    let whole = matches!(&bounds[..], [n] if number(n))
        && guards.is_empty()
        && number(&conclusion.linear)
        && conclusion.linear.constant == 0;
    whole
        && matches!(&conclusion.words[..], [(1, x), (-1, y)] if own(x) && own(y) && x.buffer != y.buffer)
}

/// The points of fact `a`, which holds after a copy between the buffers `of`. `None`: the batch
/// check does not evaluate it.
fn asked(a: &AssertWire, of: &BTreeSet<u64>, params: &[(i64, i64)]) -> Option<u64> {
    let one =
        |bounds: &[LinearWire], guards: &[AffineWire], last: &AffineWire, leaves_out: bool| {
            words_in(guards.iter().chain([last]), of)
                .then(|| points(bounds, guards, params, leaves_out))
        };
    match a {
        _ if same_words(a) => None,
        AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } => one(bounds, guards, conclusion, true),
        AssertWire::Distinct {
            bounds,
            guards,
            value,
            ..
        } => one(bounds, guards, value, false),
        AssertWire::Apart { left, right } => {
            let (l, r) = (
                one(&left.bounds, &left.guards, &left.value, false)?,
                one(&right.bounds, &right.guards, &right.value, false)?,
            );
            Some(l.saturating_add(r))
        }
        AssertWire::Stores { .. } => None,
    }
}

/// The points that a fact may have whatever the steps are. At some 30 ns a point the card waits a
/// quarter of a millisecond for them.
const ALWAYS_ALLOWED: u64 = 8_192;

/// **The most points at which a batch of these plans may evaluate one fact**, a limit for speed:
/// one for each row of the longest step, since a step with more rows takes longer too, and never
/// less than 8,192.
pub fn points_allowed(uses: &PlanUses) -> u64 {
    let rows = (0..uses.plans.len())
        .filter_map(|q| step_size(&uses.plans, q))
        .map(|(_, rows)| rows);
    rows.max().unwrap_or(0).max(ALWAYS_ALLOWED)
}

/// **The fact with the most points among the plans that propose tokens, for speed alone** (nothing
/// proved rests on it). `None`: these plans have no fact that a batch evaluates. Plans that serve
/// are not counted.
///
/// # Errors
/// A fact has more than `most` points. The message names the plan, the unit, the fact, its points
/// and `most`.
pub fn check_points(
    d: &DeploymentWire,
    uses: &PlanUses,
    most: u64,
) -> Result<Option<Dearest>, String> {
    match each_asked(d, uses).into_iter().max() {
        Some(x) if x.points > most => Err(format!(
            "plan {}, unit {}: a draft pass would evaluate fact {} at {} points each time, over the {most} that the longest step allows",
            x.plan, x.unit, x.fact, x.points
        )),
        found => Ok(found),
    }
}

/// What the host evaluates before each batch of every plan that proposes tokens: the plan, its
/// facts as a map from points to the number of facts with so many, and all points together.
pub fn points_of_plans(
    d: &DeploymentWire,
    uses: &PlanUses,
) -> Vec<(usize, BTreeMap<u64, u64>, u64)> {
    let mut all: BTreeMap<usize, BTreeMap<u64, u64>> = BTreeMap::new();
    for x in each_asked(d, uses) {
        *all.entry(x.plan).or_default().entry(x.points).or_default() += 1;
    }
    let sum = |by: &BTreeMap<u64, u64>| {
        by.iter()
            .map(|(points, facts)| points.saturating_mul(*facts))
            .sum()
    };
    all.into_iter()
        .map(|(plan, by)| (plan, sum(&by), by))
        .map(|(plan, n, by)| (plan, by, n))
        .collect()
}

/// Each fact that a batch of a plan that proposes tokens evaluates.
fn each_asked(d: &DeploymentWire, uses: &PlanUses) -> Vec<Dearest> {
    let mut all = vec![];
    for (plan, (p, u)) in d.plans.iter().zip(&uses.plans).enumerate() {
        if !matches!(u.purpose, PlanPurpose::RunsAfter(_)) {
            continue;
        }
        for (unit, u) in p.units.iter().enumerate() {
            // The copy from the host states the facts that are evaluated. A kernel's facts are not
            // evaluated here.
            for e in d.contracts[u.contract.0 as usize]
                .events
                .iter()
                .filter(|e| e.launches.iter().any(|l| l.peer.is_some()))
            {
                let of = moved(e);
                for (fact, a) in e.int_post.iter().enumerate() {
                    if let Some(points) = asked(a, &of, &p.frame.params) {
                        all.push(Dearest {
                            points,
                            plan,
                            unit,
                            fact,
                        });
                    }
                }
            }
        }
    }
    all
}

#[cfg(test)]
mod tests;
