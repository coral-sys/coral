//! A step's numbers, and whether a contract's fact holds of them.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#![allow(dead_code, reason = "each test uses some of it")]
use coral_plan_schema::data::*;
use std::collections::{BTreeMap, BTreeSet};

/// The numbers of a step: the plan's parameters by their numbers, and the words of its buffers by
/// the buffers' numbers.
pub struct Step {
    pub params: BTreeMap<u64, i64>,
    pub words: BTreeMap<u64, Vec<i64>>,
}

impl Step {
    pub fn linear(&self, l: &LinearWire, at: &[i64]) -> i64 {
        assert!(l.stride_terms.is_empty(), "a stride in {l:?}");
        let term = |(k, v): &(i64, VarWire)| match v {
            VarWire::Dim(d) => k * at[*d as usize],
            VarWire::Param(p) => k * self.params[&p.0],
            other => panic!("a term of {other:?}"),
        };
        l.constant + l.terms.iter().map(term).sum::<i64>()
    }

    pub fn value(&self, a: &AffineWire, at: &[i64]) -> i64 {
        let word = |(k, w): &(i64, WordWire)| {
            let index = usize::try_from(self.linear(&w.index, at)).expect("an index from 0 on");
            k * self.words[&w.buffer.0][index]
        };
        self.linear(&a.linear, at) + a.words.iter().map(word).sum::<i64>()
    }

    /// The points of a box where every guard holds.
    fn points(&self, bounds: &[LinearWire], guards: &[AffineWire]) -> Vec<Vec<i64>> {
        let mut points = vec![vec![]];
        for b in bounds {
            let most = self.linear(b, &[]);
            points = points
                .iter()
                .flat_map(|p: &Vec<i64>| (0..most).map(|i| [&p[..], &[i]].concat()))
                .collect();
        }
        points.retain(|p| guards.iter().all(|g| self.value(g, p) >= 0));
        points
    }

    /// The values of one side of an `Apart` fact.
    fn family(&self, f: &FamilyWire) -> BTreeSet<i64> {
        self.points(&f.bounds, &f.guards)
            .iter()
            .map(|p| self.value(&f.value, p))
            .collect()
    }

    /// Whether the fact holds of this step.
    pub fn holds(&self, fact: &AssertWire) -> bool {
        match fact {
            AssertWire::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => self
                .points(bounds, guards)
                .iter()
                .all(|p| self.value(conclusion, p) >= 0),
            AssertWire::Distinct {
                bounds,
                guards,
                value,
                ..
            } => {
                let points = self.points(bounds, guards);
                points
                    .iter()
                    .map(|p| self.value(value, p))
                    .collect::<BTreeSet<_>>()
                    .len()
                    == points.len()
            }
            AssertWire::Stores { .. } => panic!("a fact of another form: {fact:?}"),
            AssertWire::Apart { left, right } => self.family(left).is_disjoint(&self.family(right)),
        }
    }
}
