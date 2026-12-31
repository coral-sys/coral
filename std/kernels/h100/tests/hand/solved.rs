//! **A fact asked at every point where its guards hold**, of words that a test makes. A fact of ten
//! coordinates has too many points to walk: a coordinate is taken no further than the guards let
//! it, by what is known of the others.
use super::given::Given;
use super::hand::ROWS;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;

/// The words of a step by a buffer's name and a place, and its live rows and requests.
pub struct Words<'a> {
    pub of: &'a Given,
    pub rows: i64,
    pub requests: i64,
    pub word: &'a dyn Fn(&str, i64) -> i64,
}

impl Words<'_> {
    /// The number of coordinate-free terms of `l`, and its factor of each coordinate.
    fn linear(&self, l: &LinearWire, rank: usize) -> (i64, Vec<i64>) {
        let mut by = vec![0; rank];
        let mut sum = l.constant;
        for (n, x) in &l.terms {
            match x {
                VarWire::Dim(d) => by[*d as usize] += n,
                VarWire::Param(p) if *p == ROWS => sum += n * self.rows,
                VarWire::Param(ParamIxWire(1)) => sum += n * self.requests,
                VarWire::Param(_) => sum += n * 512,
                other => panic!("{other:?}"),
            }
        }
        (sum, by)
    }

    /// `a` where the coordinates of `at` are known: its known part and the factors of the others;
    /// none while a word's place hangs on an unknown one.
    fn known(&self, a: &AffineWire, at: &[Option<i64>]) -> Option<(i64, Vec<i64>)> {
        let split = |l: &LinearWire| {
            let (mut sum, mut by) = self.linear(l, at.len());
            for (d, x) in at.iter().enumerate() {
                if let Some(x) = x {
                    sum += by[d] * x;
                    by[d] = 0;
                }
            }
            (sum, by)
        };
        let (mut sum, by) = split(&a.linear);
        for (n, w) in &a.words {
            let (index, open) = split(&w.index);
            if open.iter().any(|n| *n != 0) {
                return None;
            }
            sum += n * (self.word)(self.of.name(w.buffer.0), index);
        }
        Some((sum, by))
    }

    /// Whether `fact` holds: every point where its guards hold is looked at. A coordinate is taken
    /// no further than the guards let it, by what is known of the others.
    pub fn holds(&self, fact: &AssertWire) -> bool {
        let AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = fact
        else {
            panic!("another kind of fact: {fact:?}")
        };
        let bounds: Vec<_> = bounds.iter().map(|b| self.linear(b, 0).0).collect();
        self.below(&mut vec![None; bounds.len()], &bounds, guards, conclusion)
    }

    fn below(
        &self,
        at: &mut Vec<Option<i64>>,
        bounds: &[i64],
        guards: &[AffineWire],
        last: &AffineWire,
    ) -> bool {
        // The range of each open coordinate, narrowed by the guards that can be read.
        let mut ranges: Vec<(i64, i64)> = at
            .iter()
            .zip(bounds)
            .map(|(x, b)| x.map_or((0, b - 1), |x| (x, x)))
            .collect();
        let read: Vec<_> = guards.iter().filter_map(|g| self.known(g, at)).collect();
        for _ in 0..3 {
            for (sum, by) in &read {
                let most = |d: usize, ranges: &[(i64, i64)]| {
                    if by[d] > 0 {
                        by[d] * ranges[d].1
                    } else {
                        by[d] * ranges[d].0
                    }
                };
                let all: i64 = sum
                    + (0..by.len())
                        .filter(|d| at[*d].is_none())
                        .map(|d| most(d, &ranges))
                        .sum::<i64>();
                if all < 0 {
                    return true;
                }
                for d in (0..by.len()).filter(|d| by[*d] != 0 && at[*d].is_none()) {
                    // by * x >= -(all without d)
                    let rest = all - most(d, &ranges);
                    if by[d] > 0 {
                        ranges[d].0 = ranges[d].0.max(
                            (-rest).div_euclid(by[d]) + i64::from((-rest).rem_euclid(by[d]) > 0),
                        );
                    } else {
                        ranges[d].1 = ranges[d].1.min(rest.div_euclid(-by[d]));
                    }
                    if ranges[d].0 > ranges[d].1 {
                        return true;
                    }
                }
            }
        }
        let Some(d) = at.iter().position(Option::is_none) else {
            return self.known(last, at).is_some_and(|(sum, _)| sum >= 0);
        };
        let (from, to) = ranges[d];
        let good = (from..=to).all(|x| {
            at[d] = Some(x);
            self.below(at, bounds, guards, last)
        });
        at[d] = None;
        good
    }
}

/// The words that facts of `of` read outside of their buffers, at the fewest and the most live rows
/// and requests: a plan holds each to its buffer by the bounds of the fact's coordinates alone,
/// whatever its guards say. `size` has the words of a buffer.
pub fn outside(
    of: &Given,
    facts: &[AssertWire],
    rows: i64,
    requests: i64,
    size: &dyn Fn(&str) -> i64,
) -> Vec<String> {
    let mut all = vec![];
    for (rows, requests) in [(1, 1), (2, 1), (rows, 1), (rows, requests)] {
        let words = Words {
            of,
            rows,
            requests,
            word: &|_, _| 0,
        };
        for fact in facts {
            let AssertWire::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } = fact
            else {
                continue;
            };
            let bounds: Vec<i64> = bounds.iter().map(|b| words.linear(b, 0).0).collect();
            // A coordinate without a value: the fact says nothing at this count.
            if bounds.iter().any(|b| *b < 1) {
                continue;
            }
            for (_, w) in guards.iter().chain([conclusion]).flat_map(|a| &a.words) {
                let (at, by) = words.linear(&w.index, bounds.len());
                let far = |up: bool| {
                    at + by
                        .iter()
                        .zip(&bounds)
                        .map(|(n, b)| if (*n > 0) == up { n * (b - 1) } else { 0 })
                        .sum::<i64>()
                };
                let name = of.name(w.buffer.0);
                if far(false) < 0 || far(true) >= size(name) {
                    all.push(format!(
                        "{name}[{}..{}] of {} at {rows} rows: {fact:?}",
                        far(false),
                        far(true),
                        size(name)
                    ));
                }
            }
        }
    }
    all
}

/// Every fact that `of` asks or leaves at a launch.
pub fn all_facts(of: &Given) -> Vec<AssertWire> {
    of.contract
        .events
        .iter()
        .flat_map(|e| e.int_pre.iter().chain(&e.int_post))
        .cloned()
        .collect()
}

/// `facts` where those that leave room for a row behind go over every live row. A fact is split at
/// each `&&` of its conclusion, so not each of them reads that row.
pub fn without_room(facts: &[AssertWire]) -> Vec<AssertWire> {
    let mut facts = facts.to_vec();
    let mut changed = 0;
    for f in &mut facts {
        let AssertWire::AllHold { bounds, .. } = f else {
            continue;
        };
        for b in bounds
            .iter_mut()
            .filter(|b| b.constant < 0 && b.terms[..] == [(1, VarWire::Param(ROWS))])
        {
            (b.constant, changed) = (0, changed + 1);
        }
    }
    assert!(changed > 0, "a fact that leaves room");
    facts
}
