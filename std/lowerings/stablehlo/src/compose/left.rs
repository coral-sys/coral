//! **The integer facts that a launch leaves**, each held to the operator that makes the integers. A
//! later launch and the plan verifier go on from such a fact, and nobody looks at the numbers
//! again: so a unit that leaves one which its text is not known to keep has no text.
//!
//! What an operator always gives stands in [`promise`], in every row that the program has: also in
//! one past the live ones, and whatever the row's numbers are. An operator that is not there
//! promises nothing.
use super::formats::has_words;
use super::unit::{Piece, Stores, Unit};
use super::view::{number, sum_form, Not};
use crate::why::EmitError;
use coral_plan_schema::data::{AffineWire, AssertWire, LinearWire, OperandWire, VarWire, WordWire};
use coral_plan_schema::ids::BufferIxWire;
use std::collections::BTreeSet;

/// What an operator always gives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Promise {
    /// The least of its numbers.
    least: i64,
    /// The largest.
    most: i64,
    /// No two of a row are alike.
    distinct: bool,
}

/// What operator `id` with these words gives in every row, whatever it is given; `None` for one of
/// which nothing is known.
fn promise(id: &str, words: &[u64]) -> Option<Promise> {
    let last = |n: u64| Some(i64::try_from(n).ok()? - 1);
    match (id, words) {
        // -1 where the settings leave no token, -2 for a row that is not finite.
        ("coral/sample", [vocab]) => Some(Promise {
            least: -2,
            most: last(*vocab)?,
            distinct: false,
        }),
        // 0 in the place of what is no token.
        ("coral/feed-word", [vocab]) => Some(Promise {
            least: 0,
            most: last(*vocab)?,
            distinct: false,
        }),
        // The first of the experts' numbers in the order of a sort.
        ("coral/expert-choice", [experts, _, 0, 1, 1]) | ("coral/routed-choice", [experts, _]) => {
            Some(Promise {
                least: 0,
                most: last(*experts)?,
                distinct: true,
            })
        }
        // 32 truths in each number.
        ("coral/choice-by-scores", _) => Some(Promise {
            least: 0,
            most: i64::from(u32::MAX),
            distinct: false,
        }),
        _ => None,
    }
}

/// A table that the launch makes: rows of `width` numbers, all of them from one operator.
struct Table {
    rows: u64,
    width: u64,
    gives: Promise,
}

/// The largest that `l` is over the points of a box, if it reads nothing but them and is never
/// below 0.
fn last_place(l: &LinearWire, bounds: &[i64]) -> Option<u64> {
    let mut last = l.constant;
    if last < 0 {
        return None;
    }
    for (n, of) in &l.terms {
        let VarWire::Dim(d) = of else { return None };
        let bound = bounds.get(usize::try_from(*d).ok()?)?;
        if *n < 0 {
            return None;
        }
        last = last.checked_add(n.checked_mul(bound - 1)?)?;
    }
    u64::try_from(last).ok()
}

/// The one word that a sum reads, and its factor.
fn only_word(a: &AffineWire) -> Option<(i64, &WordWire)> {
    match &a.words[..] {
        [(n, w)] => Some((*n, w)),
        _ => None,
    }
}

impl Table {
    /// Whether the operator always keeps `fact`, which speaks of this table alone. `most`: the most
    /// that a number of points is in any step. What holds of so many holds of fewer.
    fn keeps(
        &self,
        fact: &AssertWire,
        most: impl Fn(&LinearWire) -> Option<u64>,
    ) -> Result<(), Not> {
        const BOX: Not = "nothing says how many points it is of at most";
        const ONE: Not = "it is not of one number of the table at each point";
        let (bounds, guards, value) = match fact {
            AssertWire::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => (bounds, guards, conclusion),
            AssertWire::Distinct {
                bounds,
                guards,
                value,
                ..
            } => (bounds, guards, value),
            _ => return Err("no operator promises such a fact"),
        };
        if !guards.is_empty() {
            return Err("it has a condition");
        }
        // A step that has none of the points is one for which there is nothing to keep.
        let one = |b| Some(i64::try_from(most(b)?).ok()?.max(1));
        let bounds: Option<Vec<i64>> = bounds.iter().map(one).collect();
        let bounds = bounds.ok_or(BOX)?;
        let value = sum_form(value, &[])?;
        let (factor, word) = only_word(&value).ok_or(ONE)?;
        let numbers = self.rows.checked_mul(self.width);
        let there = |last: u64| numbers.is_some_and(|n| last < n);
        if !last_place(&word.index, &bounds).is_some_and(there) {
            return Err("it speaks of more rows than the program makes");
        }
        match fact {
            AssertWire::AllHold { .. } => self.in_range(factor, &value.linear),
            _ => self.apart(factor, &value.linear, word, &bounds),
        }
    }

    /// `factor * x + own >= 0` for every number `x` of the operator.
    fn in_range(&self, factor: i64, own: &LinearWire) -> Result<(), Not> {
        let own = number(own).ok_or("its limit is not the same everywhere")?;
        let end = match factor {
            1 => own.checked_add(self.gives.least),
            -1 => own.checked_sub(self.gives.most),
            _ => return Err("it is of a multiple of the number"),
        };
        match end {
            Some(n) if n >= 0 => Ok(()),
            _ => Err("the operator gives numbers outside of the range"),
        }
    }

    /// `apart * t + x[t][c]` is another number at each point `(t, c)` of rows of the table.
    fn apart(
        &self,
        factor: i64,
        own: &LinearWire,
        word: &WordWire,
        bounds: &[i64],
    ) -> Result<(), Not> {
        if !self.gives.distinct {
            return Err("the operator may give one number twice");
        }
        let (row, column) = (VarWire::Dim(0), VarWire::Dim(1));
        let width = i64::try_from(self.width).map_err(|_| "a table that is too wide")?;
        let mut index = word.index.terms.clone();
        let mut whole = vec![(width, row.clone()), (1, column)];
        index.sort_unstable();
        whole.sort_unstable();
        let of_rows = word.index.constant == 0 && index == whole;
        if !of_rows || bounds.len() != 2 || bounds[1] > width {
            return Err("the numbers that are to be different are not those of a row");
        }
        // Two rows may have the same numbers: they are apart by the row.
        let numbers = self.gives.most.checked_sub(self.gives.least);
        let far = |n: i64| numbers.is_some_and(|numbers| n > numbers);
        match &own.terms[..] {
            [(n, of)] if factor == 1 && *of == row && far(*n) => Ok(()),
            _ => Err("it does not keep the numbers of two rows apart"),
        }
    }
}

/// The tables that a fact speaks of; `None`: it is of a stored value.
fn tables(fact: &AssertWire) -> Option<BTreeSet<BufferIxWire>> {
    let mut all = BTreeSet::new();
    let mut of = |a: &AffineWire| all.extend(a.words.iter().map(|w| w.1.buffer));
    match fact {
        AssertWire::AllHold {
            guards, conclusion, ..
        } => guards.iter().chain([conclusion]).for_each(&mut of),
        AssertWire::Distinct { guards, value, .. } => {
            guards.iter().chain([value]).for_each(&mut of);
        }
        AssertWire::Apart { left, right } => {
            for f in [left, right] {
                f.guards.iter().chain([&f.value]).for_each(&mut of);
            }
        }
        AssertWire::Stores { .. } => return None,
    }
    Some(all)
}

impl Unit<'_> {
    /// Every fact that the launch leaves is one that its text keeps. `stores`: what the unit does
    /// to the buffers that it stores into; `rows`: the rows of the program.
    pub(super) fn keeps_its_facts(
        &self,
        stores: &[(BufferIxWire, Stores)],
        rows: u64,
    ) -> Result<(), EmitError> {
        for fact in &self.contract.leaves {
            let Some(of) = tables(fact) else {
                return Err(self.no("a launch that leaves a stored value as a fact"));
            };
            let made = |b: &&BufferIxWire| {
                let cells = self.contract.writes.iter().flat_map(|w| &w.cells);
                stores.iter().any(|s| s.0 == **b) || cells.into_iter().any(|c| c.buffer == **b)
            };
            let Some(table) = of.iter().find(made) else {
                // It stays as it was, so it has to have been so.
                if self.contract.relies_on.contains(fact) {
                    continue;
                }
                return Err(self.no("a fact about a table that the launch does not make, left without that it asks for it"));
            };
            self.keeps_one(fact, *table, of.len(), stores, rows)?;
        }
        Ok(())
    }

    /// The same for one fact about the table `buffer`, which the launch makes, and `of` in all.
    fn keeps_one(
        &self,
        fact: &AssertWire,
        buffer: BufferIxWire,
        of: usize,
        stores: &[(BufferIxWire, Stores)],
        rows: u64,
    ) -> Result<(), EmitError> {
        let no = self.view(buffer);
        let Some((_, stored)) = stores.iter().find(|s| s.0 == buffer) else {
            return Err(no("a table that the launch makes and no output says"));
        };
        // Of the picks that a step leaves in a longer array the rest stays: the fact is held to the
        // rows that are new.
        let (Stores::Whole(pieces) | Stores::Part(pieces)) = stored else {
            return Err(no("a fact about a pool or a store of states"));
        };
        let [Piece { at, output, .. }] = pieces[..] else {
            return Err(no("a fact about a table that several outputs make"));
        };
        if (at.row, at.first, at.count) != (0, 0, at.width) {
            return Err(no(
                "a fact about a table of which the launch makes only some columns or later rows",
            ));
        }
        let OperandWire::Body(node) = self.contract.outputs[output].source else {
            return Err(no("a fact about a table that the launch only copies"));
        };
        let node = self.contract.body.get(node as usize);
        let op = node
            .ok_or_else(|| no("a fact about a table of a node that is not there"))?
            .op;
        let spec = self.operator(op)?;
        let not_kept = |why| EmitError::Fact {
            unit: self.number,
            buffer: self.whose(buffer),
            of: format!("{} {:?}", spec.id, spec.attributes),
            fact: said(fact),
            why,
        };
        let Some(gives) = promise(&spec.id, &spec.attributes) else {
            return Err(not_kept("the operator promises nothing of its numbers"));
        };
        if of != 1 {
            return Err(not_kept("it is of another table too"));
        }
        let element = self.array(buffer)?.element;
        let words = match fact {
            AssertWire::AllHold { conclusion: a, .. } | AssertWire::Distinct { value: a, .. } => {
                &a.words[..]
            }
            _ => &[],
        };
        if !words.iter().all(|(_, w)| has_words(element, w.kind)) {
            return Err(not_kept("it reads the numbers as another type"));
        }
        let table = Table {
            rows,
            width: at.width,
            gives,
        };
        table.keeps(fact, |l| self.most(l)).map_err(not_kept)
    }
}

/// A fact as a refusal shows it: `x` stands for the table.
fn said(fact: &AssertWire) -> String {
    let linear = |l: &LinearWire| {
        let terms = l.terms.iter().map(|(n, v)| format!(" + {n} {v:?}"));
        format!("{}{}", l.constant, terms.collect::<String>())
    };
    let sum = |a: &AffineWire| {
        let words = a.words.iter();
        let words = words.map(|(n, w)| format!(" + {n} x[{}]", linear(&w.index)));
        format!("{}{}", linear(&a.linear), words.collect::<String>())
    };
    let over = |bounds: &[LinearWire]| bounds.iter().map(linear).collect::<Vec<_>>().join(", ");
    match fact {
        AssertWire::AllHold {
            bounds, conclusion, ..
        } => format!("{} >= 0 for each of [{}]", sum(conclusion), over(bounds)),
        AssertWire::Distinct { bounds, value, .. } => {
            format!("no two alike of {} for [{}]", sum(value), over(bounds))
        }
        AssertWire::Apart { .. } => "two families apart".into(),
        AssertWire::Stores { .. } => "a stored value".into(),
    }
}
