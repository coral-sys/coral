//! **Whether a fact of several coordinates holds in the words of a step.** A fact speaks of a box
//! of coordinates, of guards that a point has to meet, and of the number at each such point. The
//! engine's check tries every point of a box, or asks a proof. This one, in test code, leaves out
//! the points that a guard excludes before it has all their coordinates: a fact on a row, a
//! request, a page and a place in the page has a billion points, and nearly all of them are
//! excluded.
use coral_plan_ir::data::{kind_width, AffineData, AssertData, LinearData, VarData};
use coral_runtime_table_checks::staged_facts::StagedTable;
use std::collections::BTreeMap;

/// Where the words are read: the plan's parameters, and the tables by their buffer.
pub struct Words<'a> {
    params: &'a [i64],
    tables: BTreeMap<u64, Vec<&'a StagedTable<'a>>>,
}

/// A box of coordinates with its guards, and the number at a point.
#[derive(Clone, Copy)]
struct Points<'a> {
    bounds: &'a [LinearData],
    guards: &'a [AffineData],
    value: &'a AffineData,
}

/// How often coordinate `d` counts in `l`.
fn by(l: &LinearData, d: usize) -> i64 {
    let of = |(k, v): &(i64, VarData)| match v {
        VarData::Dim(x) if usize::try_from(*x) == Ok(d) => *k,
        _ => 0,
    };
    l.terms.iter().map(of).sum()
}

impl<'a> Words<'a> {
    /// The words of `staged`, in a plan with the parameters `params`.
    pub fn of(params: &'a [i64], staged: &'a [StagedTable<'a>]) -> Words<'a> {
        let mut tables: BTreeMap<u64, Vec<&StagedTable<'_>>> = BTreeMap::new();
        for t in staged {
            tables.entry(t.buffer.0).or_default().push(t);
        }
        Words { params, tables }
    }

    /// `l` at `point`; a coordinate that `point` does not have counts as 0. `None`: it is not a sum
    /// of coordinates and parameters.
    fn sum(&self, l: &LinearData, point: &[i64]) -> Option<i64> {
        let mut all = l.constant;
        for (k, v) in &l.terms {
            all += k * match v {
                VarData::Dim(d) => point.get(usize::try_from(*d).ok()?).copied().unwrap_or(0),
                VarData::Param(p) => *self.params.get(usize::try_from(p.0).ok()?)?,
                _ => return None,
            };
        }
        l.stride_terms.is_empty().then_some(all)
    }

    /// `a` at `point`. `None`: also a word that no table has.
    fn value(&self, a: &AffineData, point: &[i64]) -> Option<i64> {
        let mut all = self.sum(&a.linear, point)?;
        for (k, w) in &a.words {
            let width = usize::try_from(kind_width(&w.kind)).ok()?;
            let at = usize::try_from(self.sum(&w.index, point)?).ok()? * width;
            let mut tables = self.tables.get(&w.buffer.0)?.iter();
            let bytes = tables.find_map(|t| {
                let from = at.checked_sub(usize::try_from(t.offset).ok()?)?;
                t.bytes.get(from..from + width)
            })?;
            all += k * match *bytes {
                [a, b, c, d] => i64::from(i32::from_le_bytes([a, b, c, d])),
                [a, b, c, d, e, f, g, h] => i64::from_le_bytes([a, b, c, d, e, f, g, h]),
                _ => return None,
            };
        }
        Some(all)
    }

    /// Calls `each` with the number at every point of `p` that meets the guards, and the point.
    /// `None`: a word is not there, or there is no coordinate.
    fn each(&self, p: Points<'_>, each: &mut dyn FnMut(i64, &[i64])) -> Option<()> {
        (!p.bounds.is_empty()).then_some(())?;
        self.from(p, &mut vec![], each)
    }

    fn from(
        &self,
        p: Points<'_>,
        point: &mut Vec<i64>,
        each: &mut dyn FnMut(i64, &[i64]),
    ) -> Option<()> {
        let (d, rank) = (point.len(), p.bounds.len());
        if d == rank {
            for g in p.guards {
                if self.value(g, point)? < 0 {
                    return Some(());
                }
            }
            each(self.value(p.value, point)?, point);
            return Some(());
        }
        let (mut first, mut end) = (0, self.sum(&p.bounds[d], point)?);
        for g in p.guards {
            // A guard tells of this coordinate where no word of it waits for this one or a later
            // one. The later ones count with the most that they can add.
            let waits = |l: &LinearData| (d..rank).any(|x| by(l, x) != 0);
            let later = || (d + 1..rank).filter(|x| by(&g.linear, *x) != 0);
            if g.words.iter().any(|(_, w)| waits(&w.index)) || later().any(|x| waits(&p.bounds[x]))
            {
                continue;
            }
            let mut most = self.value(g, point)?;
            for x in later() {
                most += (by(&g.linear, x) * (self.sum(&p.bounds[x], point)? - 1)).max(0);
            }
            // The guard can hold where `x * k + most` is 0 or more.
            match by(&g.linear, d) {
                0 if most < 0 => return Some(()),
                0 => {}
                k @ 1.. => first = first.max(-most.div_euclid(k)),
                k => end = end.min(most.div_euclid(-k) + 1),
            }
        }
        for x in first..end {
            point.push(x);
            self.from(p, point, each)?;
            point.pop();
        }
        Some(())
    }

    /// Whether the fact `a` holds: `Some(None)` if it does, and else where it does not. `None`: it
    /// reads a word that no table has, or it is a fact of another kind than that something is 0 or
    /// more and that two families have no number in common.
    pub fn holds(&self, a: &AssertData) -> Option<Option<String>> {
        let mut wrong = None;
        match a {
            AssertData::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => {
                let all = Points {
                    bounds,
                    guards,
                    value: conclusion,
                };
                self.each(all, &mut |v, point| {
                    if v < 0 && wrong.is_none() {
                        wrong = Some(format!("{v} at {point:?}"));
                    }
                })?;
            }
            AssertData::Apart { left, right } => {
                let [left, right] = [left, right].map(|f| Points {
                    bounds: &f.bounds,
                    guards: &f.guards,
                    value: &f.value,
                });
                let mut of_left = BTreeMap::new();
                self.each(left, &mut |v, point| {
                    of_left.entry(v).or_insert_with(|| point.to_vec());
                })?;
                self.each(right, &mut |v, point| {
                    if let (None, Some(other)) = (&wrong, of_left.get(&v)) {
                        wrong = Some(format!("{v} at {other:?} and at {point:?}"));
                    }
                })?;
            }
            _ => return None,
        }
        Some(wrong)
    }
}
