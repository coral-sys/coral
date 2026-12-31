//! **Words that an earlier unit makes for the launches alone, laid by hand**, such as the schedule
//! of a split attention: into how many parts each request's keys are cut. The contract says that
//! its launches are right for every such word that its entry facts allow, and the unit that makes
//! them picks one. So a step shows one schedule, and here the unit is asked at the ends of what the
//! facts allow.
//!
//! Each word has ends of its own, found with every other word as the step made it: the places of
//! requests that are not live too, since a launch reads those. One that a fact ties to its place,
//! as the number of a request's rows, has one value.
use super::ranges::Span;

type R<T> = Result<T, String>;

/// One table: its words as the step made them, and the least and the most that each may be beside
/// the others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub at: Span,
    pub now: Vec<i32>,
    pub least: Vec<i32>,
    pub most: Vec<i32>,
}

impl Table {
    /// Whether some word of it may be another one.
    pub fn is_free(&self) -> bool {
        self.least != self.most
    }

    /// A word that the facts do not bound, on either side: nobody can say then what is laid at the
    /// end.
    pub fn is_unbounded(&self) -> bool {
        self.least.contains(&i32::MIN) || self.most.contains(&i32::MAX)
    }
}

/// How the tables are laid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    Least,
    /// One more than the least, where the facts allow it: a request in two parts is the first that
    /// has something to join.
    Second,
    Most,
    /// The least and the most by turns, and every second table the other way round.
    Turns,
    /// Each word a number of its own, as far as there are so many: the word at place `i` goes by
    /// the digit of this number in `i`, from the last one on. See [`layings`].
    Each(u32),
}

pub const WAYS: [Way; 4] = [Way::Least, Way::Second, Way::Most, Way::Turns];

impl Table {
    /// The fewest numbers that one of its free words has.
    fn numbers(&self) -> usize {
        let free = self.least.iter().zip(&self.most).filter(|x| x.0 < x.1);
        free.map(|(least, most)| {
            usize::try_from(i64::from(*most) - i64::from(*least) + 1).unwrap_or(usize::MAX)
        })
        .min()
        .unwrap_or(1)
    }
}

/// The most layings that are made for one step.
const MOST_LAYINGS: u32 = 5;

/// Of each table the places whose word is another one's in the schedule that the step made, in the
/// four [`WAYS`] and in `each` layings by [`Way::Each`]: no run could tell two of them apart.
fn alike(tables: &[Table], each: u32) -> Vec<Vec<usize>> {
    let laid: Vec<_> = WAYS
        .into_iter()
        .chain((0..each).map(Way::Each))
        .map(|way| words(tables, way))
        .collect();
    let of = |(t, table): (usize, &Table)| {
        let mut places = std::collections::BTreeMap::<Vec<i32>, Vec<usize>>::new();
        for (i, now) in table.now.iter().enumerate() {
            let all = std::iter::once(*now)
                .chain(laid.iter().map(|x| x[t].1[i]))
                .collect();
            places.entry(all).or_default().push(i);
        }
        places
            .into_values()
            .filter(|x| x.len() > 1)
            .flatten()
            .collect()
    };
    tables.iter().enumerate().map(of).collect()
}

/// **In how many layings by [`Way::Each`] each free word differs somewhere from every other word of
/// its table**, a fixed one too, with the four [`WAYS`] beside them. `None` where [`MOST_LAYINGS`]
/// are too few, and none where no word is free. A request may be cut into 32 parts, so 32 rows have
/// a number each in one laying; with two numbers it takes one laying for 2 rows, and 5 for 32.
pub fn layings(free: &[Table]) -> Option<u32> {
    let apart = |n: &u32| {
        let fixed =
            |(t, places): (&Table, Vec<usize>)| places.into_iter().all(|i| t.least[i] == t.most[i]);
        free.iter().zip(alike(free, *n)).all(fixed)
    };
    if free.is_empty() {
        return Some(0);
    }
    (1..=MOST_LAYINGS).find(apart)
}

/// The words of `tables` that the facts fix to one number for several places, with `each` layings
/// made: whether a row goes by another one's is not asked by any schedule of this step.
pub fn fixed_alike(tables: &[Table], each: u32) -> usize {
    alike(tables, each).iter().map(Vec::len).sum()
}

/// The furthest number from `from` on, upwards or downwards, that `takes` says yes to: by steps
/// that double up to the first no, and by halves from there. What is taken has no hole: each fact
/// bounds the word by itself ([`super::unit::Unit::tied`] keeps the others away).
fn furthest(from: i32, up: bool, takes: &mut dyn FnMut(i32) -> R<bool>) -> R<i32> {
    let (mut good, mut step) = (i64::from(from), 1);
    let last = i64::from(if up { i32::MAX } else { i32::MIN });
    let mut ask = |n: i64| takes(i32::try_from(n).map_err(|e| e.to_string())?);
    let mut bad = loop {
        if good == last {
            return i32::try_from(good).map_err(|e| e.to_string());
        }
        let next = if up {
            (good + step).min(last)
        } else {
            (good - step).max(last)
        };
        if !ask(next)? {
            break next;
        }
        (good, step) = (next, step * 2);
    };
    while (bad - good).abs() > 1 {
        let half = i64::midpoint(good, bad);
        if ask(half)? {
            good = half;
        } else {
            bad = half;
        }
    }
    i32::try_from(good).map_err(|e| e.to_string())
}

/// **The least and the most that each word of the table at `at` may be**, which holds `now`:
/// `takes` says whether the entry facts hold with the table so.
///
/// # Errors
/// Those of `takes`; facts that do not hold as the table is.
pub fn ends(at: Span, now: &[i32], takes: &mut dyn FnMut(&[i32]) -> R<bool>) -> R<Table> {
    if !takes(now)? {
        return Err("the entry facts do not hold of the schedule that the step made".into());
    }
    let (mut least, mut most) = (vec![], vec![]);
    for (i, from) in now.iter().enumerate() {
        let mut with = |n: i32| {
            let mut words = now.to_vec();
            words[i] = n;
            takes(&words)
        };
        least.push(furthest(*from, false, &mut with)?);
        most.push(furthest(*from, true, &mut with)?);
    }
    Ok(Table {
        at,
        now: now.to_vec(),
        least,
        most,
    })
}

/// The words of `tables`, laid by `way`, each table's by itself.
pub fn words(tables: &[Table], way: Way) -> Vec<(Span, Vec<i32>)> {
    let one = |(n, t): (usize, &Table)| {
        let numbers = t.numbers();
        let word = |(i, (least, most)): (usize, (&i32, &i32))| match way {
            Way::Least => *least,
            Way::Second => (*least).saturating_add(1).min(*most),
            Way::Most => *most,
            Way::Turns if (i + n).is_multiple_of(2) => *least,
            Way::Turns => *most,
            Way::Each(_) if least == most => *least,
            Way::Each(digit) => {
                let digit = numbers.checked_pow(digit).map_or(0, |by| i / by % numbers);
                least
                    .saturating_add(i32::try_from(digit).unwrap_or(i32::MAX))
                    .min(*most)
            }
        };
        (
            t.at,
            t.least.iter().zip(&t.most).enumerate().map(word).collect(),
        )
    };
    tables.iter().enumerate().map(one).collect()
}
