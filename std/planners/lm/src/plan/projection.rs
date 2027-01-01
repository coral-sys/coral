//! **Which rank does each step of the walk**, and the walk as one rank sees it. A plan has one walk
//! for all its ranks ([`super::all_ranks::Walked`]). What a rank does is read from there and never
//! copied, so a step's place in the walk is its only name. A step of a rank is that rank's alone. A
//! joint step is one step with a launch on every rank: every rank has a part in it, and it is no
//! single rank's own.
//!
//! Nothing here says that a plan is right, or where a value lies. Which buffers a unit names is
//! known once its kernel is chosen, and the plan verifier checks the whole plan.
use super::{Src, WalkStep};
use crate::walk::Item;
use coral_plan_schema::ids::{NodeIxWire, UnitIxWire};
use std::collections::BTreeSet;

/// Who does a step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum DoneBy {
    /// This rank alone.
    Rank(u64),
    /// All ranks together, in one unit.
    AllRanks,
}

impl DoneBy {
    /// The rank on whose stream the unit runs. A unit over all ranks runs on that of the first.
    pub(super) fn stream(self) -> u64 {
        match self {
            DoneBy::Rank(rank) => rank,
            DoneBy::AllRanks => 0,
        }
    }
}

impl WalkStep {
    /// Who does it.
    pub(super) fn done_by(&self) -> DoneBy {
        if self.joint {
            DoneBy::AllRanks
        } else {
            DoneBy::Rank(self.rank)
        }
    }

    /// The value that one rank made and this step gives to every rank, if that is what the step
    /// does.
    pub(super) fn gives_to_all(&self) -> Option<NodeIxWire> {
        match self.item {
            Item::Gather(n) if self.joint => Some(n),
            _ => None,
        }
    }
}

/// **The runs that the GPUs cut for themselves of the values that one GPU gave to all**, each by
/// the value's node and its own number. A run is not the value that was given. A GPU's own copy of
/// a value has a number too and is no run, so the runs are found by the steps that cut them.
pub(super) fn own_runs(steps: &[WalkStep]) -> BTreeSet<(u64, u64)> {
    let given: BTreeSet<NodeIxWire> = steps.iter().filter_map(WalkStep::gives_to_all).collect();
    let run = |s: &WalkStep| match (s.node, &s.inputs[..]) {
        (Src::Node(n, sub), [Src::Node(of, 0)]) if sub != 0 && n == *of => {
            given.contains(&n).then_some((n.0, sub))
        }
        _ => None,
    };
    steps.iter().filter_map(run).collect()
}

/// The steps of `steps` that `who` does, each with its place there.
pub(super) fn steps_of(
    steps: &[WalkStep],
    who: DoneBy,
) -> impl DoubleEndedIterator<Item = (usize, &WalkStep)> {
    steps
        .iter()
        .enumerate()
        .filter(move |(_, s)| s.done_by() == who)
}

/// The step at `at` and those right after it that are done by the same rank, or by all ranks if
/// that step is: up to the first step done by another.
pub(super) fn stretch(steps: &[WalkStep], at: usize) -> impl Iterator<Item = &WalkStep> {
    let who = steps[at].done_by();
    steps[at..].iter().take_while(move |s| s.done_by() == who)
}

/// Which units a unit has to wait for. Each rank's units run in order on the rank's own stream. A
/// unit over all ranks runs on the first rank's stream, after the last unit of every other rank and
/// before the next unit of each.
pub(super) struct Order {
    /// Each rank's last unit.
    last: Vec<Option<u64>>,
    /// The unit over all ranks that the rank's next unit has to wait for, if none of the rank's
    /// units has waited for it.
    behind: Vec<Option<u64>>,
    /// The first unit over all ranks, if some ranks had none before it, and those ranks: it waits
    /// for their uploads, which are placed later.
    first: Option<(u64, Vec<usize>)>,
}

impl Order {
    /// The state before the first unit, for `ranks` ranks.
    pub(super) fn new(ranks: usize) -> Order {
        Order {
            last: vec![None; ranks],
            behind: vec![None; ranks],
            first: None,
        }
    }

    /// The units that unit `unit`, done by `who`, waits for. From here on `unit` is the last one on
    /// its stream. The first rank never has to wait for a unit over all ranks, since that unit is
    /// on the first rank's own stream.
    pub(super) fn waits(&mut self, unit: u64, who: DoneBy) -> Vec<UnitIxWire> {
        let waits = match who {
            DoneBy::AllRanks => {
                self.behind.iter_mut().skip(1).for_each(|b| *b = Some(unit));
                if self.first.is_none() {
                    let idle = (1..self.last.len())
                        .filter(|r| self.last[*r].is_none())
                        .collect();
                    self.first = Some((unit, idle));
                }
                self.last
                    .iter()
                    .skip(1)
                    .flatten()
                    .copied()
                    .map(UnitIxWire)
                    .collect()
            }
            DoneBy::Rank(r) => self.behind[r as usize]
                .take()
                .map(UnitIxWire)
                .into_iter()
                .collect(),
        };
        self.ran(unit, who.stream());
        waits
    }

    /// The first unit over all ranks, and those ranks behind the first that have no unit of their
    /// own before it. `None` if the plan has no such unit.
    pub(super) fn first_joint(&self) -> Option<(u64, &[usize])> {
        self.first.as_ref().map(|(unit, idle)| (*unit, &idle[..]))
    }

    /// Records that unit `unit` is the last one on the stream of `rank`.
    pub(super) fn ran(&mut self, unit: u64, rank: u64) {
        self.last[rank as usize] = Some(unit);
    }
}

#[cfg(test)]
mod tests;
