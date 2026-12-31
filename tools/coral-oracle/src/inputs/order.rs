//! **Rows for a kernel that works through a step by expert**: it orders the step's pairs of a row
//! and an expert, cuts each expert's pairs into blocks, and multiplies block by block. The rows of
//! [`super::routed`] are few and take few experts, so a block that is left out, or one with another
//! expert, lies where none of them is.
//!
//! - **crowd**: every item takes the same experts, so each has several blocks, whatever a block's
//!   size is. One item takes another one in the place of the first, so that the last block of the
//!   first is not full, also where a block's size divides the items.
//! - **spread**: as many different experts as there are pairs, or all, the first and the last of
//!   them in the judged rows. No step has more blocks, and the blocks behind them have the highest
//!   numbers.
//! - **ladder**, in a step of [`MANY`] items or more: each expert has another number of pairs, from
//!   none to nearly all items, so that a kernel that does something else between two numbers shows.
//!   Every row is judged: with some of them alone nobody could tell which pairs of an expert went
//!   wrong.
//!
//! In these three all experts of a row have the same weight, so that every pair is worked with, as
//! in service. Beside seven others a whole wrong expert may lie at the limit itself, so [`loud`]
//! lays more rows, in which one or two of a row's experts have all of the weight.
//!
//! Such a kernel may put an expert's pairs in any order, so nobody knows which row stands in its
//! last block. In `crowd` many rows are judged therefore, and in each every expert counts alike,
//! the shared one too: whatever a wrong block does shows in the rows that it has. In `spread` the
//! experts of the judged rows have one pair each, whose place is known.
use super::{drawn, result, stored, times, OneExpert, RoutedCase, RoutedSizes, GATES, LOUD};

/// The fewest items for which a kernel orders them.
const ORDERED: usize = 8;
/// The most rows that are judged in one set. In a larger step a wrong block, of dozens of pairs,
/// has one of these all the same.
const JUDGED: usize = 256;
/// The fewest items of a step for which experts have each another number of pairs. In a smaller one
/// an expert's pairs fill a block or two.
const MANY: usize = 512;

/// **Rows that are judged, and load beside them.**
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Load {
    pub rows: Vec<RoutedCase>,
    pub beside: Vec<RoutedCase>,
}

/// How large `x` is.
fn size(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// **How many pairs each expert has in `ladder`**, for those that have any: 1, 2, 3, 5, 8 and so
/// on, the largest first where the experts are few, then a power of two from 16 on with the number
/// before and behind it, where a block is just full or one pair over. What is left of the step's
/// pairs goes to as few experts as hold it. All together are `items * chosen`, none is above
/// `items`, and one expert at least has none.
fn counts(s: RoutedSizes, items: usize) -> Vec<usize> {
    let sums = std::iter::successors(Some((1, 2)), |(a, b)| Some((*b, a + b))).map(|(a, _)| a);
    let mut sums: Vec<usize> = sums.take_while(|n| *n < items).collect();
    sums.reverse();
    let full = (4..usize::BITS - 1)
        .map(|b| 1usize << b)
        .take_while(|n| *n <= items)
        .flat_map(|n| [n - 1, n, n + 1]);
    let (pairs, most) = (items * s.chosen, s.experts - 1);
    let (mut all, mut sum) = (vec![], 0);
    for n in sums.into_iter().chain(full.filter(|n| *n < items)) {
        let fits = sum + n <= pairs && all.len() + 1 + (pairs - sum - n).div_ceil(items) <= most;
        if fits && !all.contains(&n) {
            all.push(n);
            sum += n;
        }
    }
    let (left, by) = (pairs - sum, (pairs - sum).div_ceil(items));
    all.extend((0..by).map(|k| left / by + usize::from(k < left % by)));
    all
}

/// The number of the `k`th of `of` experts, which lie evenly from the first of all `experts` to the
/// last.
fn numbered(k: usize, of: usize, experts: usize) -> usize {
    k * (experts - 1) / (of - 1).max(1)
}

/// **What rows are made of**: the first expert, by whose gates a row is as large as it should be,
/// and the shared one, which a row's number at `own` opens.
struct Rows {
    s: RoutedSizes,
    own: usize,
    first: OneExpert,
    shared: Option<OneExpert>,
}

impl Rows {
    fn new(
        s: RoutedSizes,
        own: usize,
        given: &dyn Fn(usize) -> Result<OneExpert, String>,
    ) -> Result<Rows, String> {
        let shared = if s.shared {
            Some(given(s.experts)?)
        } else {
            None
        };
        Ok(Rows {
            s,
            own,
            first: given(0)?,
            shared,
        })
    }

    /// The numbers of row `t`, with 0 at `own`.
    fn drawn(&self, t: usize) -> Vec<f64> {
        let mut x = drawn(0x0de0_0000 + t as u64, self.s.hidden);
        if self.shared.is_some() {
            x[self.own] = 0.0;
        }
        let gates = times(&self.first.gate, &x);
        let much = GATES * (self.s.inner as f64).sqrt() / size(&gates);
        x.iter_mut().for_each(|x| *x *= much);
        x
    }

    /// How far the shared expert is open to be as large as one routed expert's share, where
    /// `weighed` of them have the weight between them, by the first row.
    fn open(&self, weighed: usize) -> Result<f64, String> {
        let Some(shared) = &self.shared else {
            return Ok(0.0);
        };
        let x = self.drawn(0);
        let (one, own) = (size(&result(&self.first, &x)), size(&result(shared, &x)));
        if one == 0.0 || own == 0.0 {
            return Err(
                "the first expert or the shared one gives nothing for the first row".into(),
            );
        }
        let part = one / weighed as f64 / own;
        let part = part.clamp(1.0 / 1024.0, 0.5);
        Ok((part / (1.0 - part)).ln())
    }

    /// The same weight for each expert of a row.
    fn alike(&self) -> Vec<f64> {
        vec![f64::from((1.0 / self.s.chosen as f64) as f32); self.s.chosen]
    }

    /// Row `t` of the load `name`, with the shared expert so far `open`.
    fn row(
        &self,
        (name, t): (&str, usize),
        ids: Vec<usize>,
        weights: Vec<f64>,
        open: f64,
    ) -> Result<RoutedCase, String> {
        let mut x = self.drawn(t);
        if self.shared.is_some() {
            // The gate reads the first and the last number too.
            x[self.own] = (open - x[0] - x[self.s.hidden - 1]) / LOUD;
        }
        let x: Vec<f64> = x.into_iter().map(stored).collect();
        if let Some(bad) = x.iter().find(|x| !x.is_finite()) {
            return Err(format!("row {name}{t} holds {bad}"));
        }
        Ok(RoutedCase {
            name: format!("{name}{t}"),
            x,
            ids,
            weights,
        })
    }

    /// Each row has its experts in another order, so that a pair's place in its row and its expert
    /// say different things.
    fn turned(&self, of: &[usize], t: usize) -> Vec<usize> {
        (0..self.s.chosen)
            .map(|j| of[(j + t) % self.s.chosen])
            .collect()
    }
}

/// **The sets for a step of `items` items**, over the experts that `given` reads, as
/// [`super::routed`] has them: those of [`packed`], and behind them those of [`loud`]. A row's
/// number at `own` says how far the shared expert is open, as in the rows there.
///
/// # Errors
/// What `given` says, or a row that no number of 16 bits holds.
pub(super) fn loads(
    s: RoutedSizes,
    own: usize,
    items: usize,
    given: &dyn Fn(usize) -> Result<OneExpert, String>,
) -> Result<Vec<Load>, String> {
    if s.chosen == 0 || s.experts < s.chosen {
        return Ok(vec![]);
    }
    let rows = Rows::new(s, own, given)?;
    let mut all = packed(&rows, items)?;
    let more = loud::loads(&rows, &all, items)?;
    all.extend(more);
    Ok(all)
}

/// **The sets by which it shows how a kernel packs its blocks**, for a step of `items` items: all
/// experts of a row have the same weight. None for a step that no kernel orders.
///
/// # Errors
/// A row that no number of 16 bits holds.
fn packed(rows: &Rows, items: usize) -> Result<Vec<Load>, String> {
    let s = rows.s;
    if items < ORDERED || s.experts <= s.chosen {
        return Ok(vec![]);
    }
    // From the first expert to the last, and the one that takes the place of the first in one row.
    let few: Vec<usize> = (0..s.chosen)
        .map(|j| j * (s.experts - 1) / (s.chosen - 1).max(1))
        .collect();
    let other = (0..s.experts)
        .find(|e| !few.contains(e))
        .ok_or("no expert is left")?;
    let open = rows.open(s.chosen)?;
    let row = |name: &str, t: usize, ids: Vec<usize>| rows.row((name, t), ids, rows.alike(), open);
    let turned = |of: &[usize], t: usize| rows.turned(of, t);
    let crowd = |t: usize| {
        let own = turned(&few, t);
        row(
            "crowd",
            t,
            own.into_iter()
                .map(|e| if t == 0 && e == few[0] { other } else { e })
                .collect(),
        )
    };
    let judged = items.min(JUDGED);
    let crowds = Load {
        rows: (0..judged).map(crowd).collect::<Result<_, _>>()?,
        beside: (judged..items).map(crowd).collect::<Result<_, _>>()?,
    };
    // Different experts as far as the pairs go: the last ones, the first ones, then those between.
    // Behind them load on experts from the middle, so that the first and the last ones keep one
    // pair each.
    let pairs = items * s.chosen;
    let different: Vec<usize> = if pairs >= s.experts {
        (0..s.experts).collect()
    } else {
        (0..pairs)
            .map(|i| i * (s.experts - 1) / (pairs - 1))
            .collect()
    };
    let end = different.len() - s.chosen;
    let mut order: Vec<usize> = different[end..].to_vec();
    order.extend(&different[..end]);
    // The last row is filled with some that have one already.
    let missing = order.len().next_multiple_of(s.chosen) - order.len();
    order.extend_from_within(..missing);
    let middle: Vec<usize> = match s.experts.checked_sub(3 * s.chosen) {
        Some(more) => (0..s.chosen)
            .map(|j| s.chosen + j * (more + s.chosen - 1) / (s.chosen - 1).max(1))
            .collect(),
        None => few.clone(),
    };
    let spread = |t: usize| {
        let own = order.get(t * s.chosen..(t + 1) * s.chosen);
        row(
            "spread",
            t,
            own.map_or_else(|| turned(&middle, t), <[usize]>::to_vec),
        )
    };
    let judged = (different.len() / s.chosen).min(2);
    let spreads = Load {
        rows: (0..judged).map(spread).collect::<Result<_, _>>()?,
        beside: (judged..items).map(spread).collect::<Result<_, _>>()?,
    };
    let mut all = vec![crowds, spreads];
    if items >= MANY {
        // Each expert's pairs lie in rows one behind the other, and the next one's go on there:
        // none has a row twice, and each row gets as many as it takes.
        let counts = counts(s, items);
        let mut taken = vec![vec![]; items];
        let pairs = counts
            .iter()
            .enumerate()
            .flat_map(|(k, n)| std::iter::repeat_n(k, *n));
        pairs
            .enumerate()
            .for_each(|(p, k)| taken[p % items].push(numbered(k, counts.len(), s.experts)));
        let ladder = taken
            .iter()
            .enumerate()
            .map(|(t, own)| row("ladder", t, turned(own, t)));
        all.push(Load {
            rows: ladder.collect::<Result<_, _>>()?,
            beside: vec![],
        });
    }
    Ok(all)
}

#[path = "loud.rs"]
mod loud;

#[cfg(test)]
#[path = "order_tests.rs"]
mod tests;
