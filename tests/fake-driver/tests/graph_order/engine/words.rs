//! **Would a kernel that takes another row's index word be seen?** ([`others`]). A table says which
//! page, which row of a store or which request a launch goes to. One of its words takes the value
//! of another word of the same table, or a number beside its own where no other word of the table
//! is legal, if the contract's entry facts still hold with it, and the unit is run: its outputs
//! have to be others, or a byte has to change that the unit may not write. Else this step's inputs
//! could not tell a kernel that reads the wrong word from a right one, and the check is blind
//! there.
//!
//! A word that breaks a fact about what the launches are given is never launched: a kernel follows
//! it, and it may lead out of the server's memory. A fact that ties the word to a buffer which no
//! launch is given, as the page table to the slots of the write of K and V, is another matter: no
//! kernel can go by it, and with it no slot alone could be another one.
//!
//! **A page counts by numbers that weigh.** One page of thousands may hold what moves no 16-bit
//! result, and two requests that begin with the same word have pages with the same bytes. So before
//! a word that names kept rows is changed, the rows that only it leads to are filled with large
//! numbers of either sign, and the changed run is held against the right run over the same numbers.
//! A kernel that forgets a request's first page gives the same results in both, and is told.
use super::memory::{Controls, Shown, Unit, R};
use super::ranges::Span;
use std::collections::{BTreeMap, BTreeSet};

/// The most values that are tried at one place: for each the unit's whole contract is worked out
/// again.
const VALUES: usize = 8;
/// How far beside its own number a word goes where no other word of the table is legal: the next
/// row, then the same row of the next pages, whose rows a step may have too.
const BESIDE: [i64; 8] = [1, -1, 16, -16, 64, -64, 256, -256];

/// **A table of index words** that the unit reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub name: String,
    /// Its words that the unit reads at this step, in order, each by itself.
    pub words: Vec<Span>,
    /// These are the words that the unit's own live items go by, as the cells of its ports say.
    /// Else they are all that its launches may read, for the whole class: a word of a request that
    /// the step does not have is among them, and no kernel shows it.
    pub live: bool,
    /// Those of `words` that the row with the most positions goes by, as the last row of the
    /// longest request: a request's first page is in the middle of the table, where nobody would
    /// ask it.
    pub longest: Vec<Span>,
}

/// Takes a point of a view: its row, its position there, and the point, whatever that is.
pub type OnPoint<'f, P> = &'f mut dyn FnMut(i64, i64, &P) -> R<()>;
/// Calls the function that it is given at each point of a view.
pub type Points<'p, P> = &'p dyn Fn(OnPoint<'_, P>) -> R<()>;

/// **The points of a view that weigh, and which of them are of the longest row**: `f` is called at
/// each, with whether it is of the row whose last position is the highest. With `window` a row's
/// operator gives weight 0 to all but its last so many positions, whatever the view names, so no
/// other point is given: no right kernel shows what lies there.
///
/// # Errors
/// As `points` and `f`.
pub fn weighing<P>(
    points: Points<'_, P>,
    window: Option<usize>,
    f: &mut dyn FnMut(bool, &P) -> R<()>,
) -> R<()> {
    let mut last = std::collections::BTreeMap::new();
    points(&mut |row, position, _| {
        let last = last.entry(row).or_insert(position);
        *last = position.max(*last);
        Ok(())
    })?;
    // The first of several that are as long.
    let longest = last
        .iter()
        .max_by_key(|(row, last)| (**last, -**row))
        .map(|(row, _)| *row);
    let window = window.map(|w| i64::try_from(w).unwrap_or(i64::MAX));
    points(&mut |row, position, p| {
        let first = window.map_or(i64::MIN, |w| {
            last.get(&row)
                .map_or(i64::MIN, |last| last.saturating_sub(w))
        });
        if position > first {
            f(Some(row) == longest, p)?;
        }
        Ok(())
    })
}

/// How many sets of numbers are tried in the place of a page's own: in one of them every key of a
/// page may stand against the row's. The second has the first one's with the other signs, so that a
/// page of a single row stands for the row's in one of the two.
pub const LAID: u64 = 3;

/// **A number that weighs**, for the element at `at` in set `set`: between 64 and 128 times
/// `largest`, the largest that the page holds, and of a sign that hangs on the place alone. Of the
/// rows of a page about half have a large product with whatever a row looks for, so the page rules
/// the result.
#[must_use]
pub fn weighty(at: u64, set: u64, largest: f64) -> f64 {
    if set == 1 {
        return -weighty(at, 0, largest);
    }
    // SplitMix64's last steps.
    let mut x = (at ^ set.rotate_right(8)).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let size = if largest > 0.0 { largest } else { 1.0 } * (64.0 + (x >> 1 & 63) as f64);
    if x & 1 == 0 {
        size
    } else {
        -size
    }
}

/// **A unit whose tables are known.**
pub trait Tables: Unit {
    fn tables(&self) -> Vec<Table>;
    /// Whether the launches may be given `bytes` at `word`: every entry fact holds that speaks of
    /// buffers which they are given, and each view stays in its buffer. Then all that they may
    /// write with that word. Nothing on the GPU changes.
    ///
    /// # Errors
    /// What the engine gives; a broken fact is `None`.
    fn with_word(&mut self, word: Span, bytes: &[u8]) -> R<Option<Vec<Span>>>;
    /// The first of `values` that the launches may be given at `word`, by its number, with all that
    /// they may write then ([`Tables::with_word`]). One of many processors asks several at once.
    ///
    /// # Errors
    /// What the engine gives.
    fn first_with(&mut self, word: Span, values: &[&[u8]]) -> R<Option<(usize, Vec<Span>)>> {
        for (n, bytes) in values.iter().enumerate() {
            if let Some(lands) = self.with_word(word, bytes)? {
                return Ok(Some((n, lands)));
            }
        }
        Ok(None)
    }
    /// From here on `word` counts as `bytes`, for what is asked of the facts and the views. Nothing
    /// on the GPU changes.
    fn count_as(&mut self, word: Span, bytes: &[u8]);
    /// **What the entry facts admit to `word`**, those of buffers that the launches are given,
    /// while every other word stays as it is: ranges of how much more than its own value it may be,
    /// both ends among them, in order. All that they admit is in there ([`left`]), so where it is 0
    /// alone the facts fix the word.
    ///
    /// # Errors
    /// What the engine gives; a fact that cannot be worked out.
    fn admits(&mut self, word: Span) -> R<Vec<Range>>;
    /// The kept rows that the unit reads by `word` and not with `bytes` there, up to [`LAID`]
    /// times, each time with other numbers that weigh ([`weighty`]). None where the word leads to
    /// no such row, as that of a table of weights, whose rows are all different.
    ///
    /// # Errors
    /// What the engine gives.
    fn laid(&mut self, word: Span, bytes: &[u8]) -> R<Vec<Laid>>;
    /// The kept rows that the unit reads or writes by `word` and not with `bytes` there. Nothing on
    /// the GPU changes.
    ///
    /// # Errors
    /// What the engine gives.
    fn kept_by(&self, word: Span, bytes: &[u8]) -> R<Vec<Span>>;
    /// How much less the number at `word` is where a kernel takes too few bits of the distance into
    /// a pool: each border that it leads past ([`BORDERS`]), and so much less. None for a word that
    /// leads less far.
    ///
    /// # Errors
    /// What the engine gives.
    fn cut(&self, word: Span) -> R<Vec<(u64, i64)>>;
}

/// What a kernel leaves out of a distance that it takes in 31 bits, and in 32. It is right on every
/// page below. On one above it goes to another page of the same pool, and no fault of the GPU
/// tells. (With 32 bits and a sign it would go in front of the pool from 2 GiB on. No word can say
/// that.)
pub const BORDERS: [u64; 2] = [1 << 31, 1 << 32];

/// **How many pages too low such a kernel goes for page `number`**, with pages `stride` bytes
/// apart: for each border that the page lies after. Where a border is no whole number of pages it
/// is the nearest one, a wrong place as that kernel's own.
#[must_use]
pub fn cuts(number: u64, stride: u64) -> Vec<(u64, u64)> {
    let past = BORDERS
        .into_iter()
        .filter(|b| stride > 0 && stride <= *b && number.saturating_mul(stride) >= *b);
    past.map(|b| (b, b / stride)).collect()
}

/// Inputs with the bytes that take the place of their own.
pub type Laid = Vec<(Span, Vec<u8>)>;

/// The value that a word takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    /// That of the table's word of this number.
    Word(usize),
    /// Its own, and so much more: the next page, or a row beside it in a store.
    Beside(i64),
}

/// `bytes`, a whole number of 1, 4 or 8 bytes, the low one first, and `by` more; `None` past its
/// ends.
pub fn beside(bytes: &[u8], by: i64) -> Option<Vec<u8>> {
    let mut all = [0; 8];
    all.get_mut(..bytes.len())?.copy_from_slice(bytes);
    let next = u64::from_le_bytes(all)
        .checked_add_signed(by)?
        .to_le_bytes();
    next[bytes.len()..]
        .iter()
        .all(|b| *b == 0)
        .then(|| next[..bytes.len()].to_vec())
}

/// What was seen of one word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Said {
    /// With this value.
    Seen(Value),
    /// Launched with another legal value, and nothing showed it.
    Blind(Value),
    /// As `Blind`, of a table that no port of the contract goes by: this step may have no row that
    /// reads the word.
    Unread(Value),
    /// With this value a word that the unit writes for itself breaks an entry fact, so the launches
    /// after it were not made. The changed word may stand in that fact itself: nobody knows what a
    /// launch does with it.
    Stopped(Value),
    /// The entry facts admit no value but its own there, while the other words stay as they are.
    FixedByFacts,
    /// They admit others, and none of so many that were tried may be launched: a view would leave
    /// its buffer. Nobody knows what the unit does with another word there.
    NoCandidateFound(usize),
}

/// Whole numbers from the first to the second, both among them.
pub type Range = (i128, i128);

/// A number that hangs on one word: what it is with the word's own value, and how much more for
/// each one more there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line {
    pub own: i128,
    pub by: i128,
}

/// Farther than any word goes.
const FAR: Range = (-(1 << 100), 1 << 100);

/// How much more than its own value the word may be for each of `all` to be at least 0. `None`: for
/// no value.
pub fn none_below_0(all: &[Line]) -> Option<Range> {
    all.iter().try_fold(FAR, |(lo, hi), Line { own, by }| {
        let (lo, hi) = match by.signum() {
            0 if *own < 0 => return None,
            0 => (lo, hi),
            // The least that `by` times reaches `-own`, and the most that stays above it.
            1 => (lo.max(-own.div_euclid(*by)), hi),
            _ => (lo, hi.min(own.div_euclid(-by))),
        };
        (lo <= hi).then_some((lo, hi))
    })
}

/// What both have.
pub fn common(a: Range, b: Range) -> Option<Range> {
    let (lo, hi) = (a.0.max(b.0), a.1.min(b.1));
    (lo <= hi).then_some((lo, hi))
}

/// Where in `within` the two numbers are one.
pub fn equal(a: Line, b: Line, within: Range) -> Option<Range> {
    match (a.own - b.own, a.by - b.by) {
        (0, 0) => Some(within),
        (_, 0) => None,
        (own, by) if own % by == 0 => common((-own / by, -own / by), within),
        _ => None,
    }
}

/// `all` without the ranges `out`.
pub fn left(all: Range, mut out: Vec<Range>) -> Vec<Range> {
    out.sort_unstable();
    let (mut from, mut some) = (all.0, vec![]);
    for (lo, hi) in out {
        some.extend(common((from, lo - 1), all));
        from = from.max(hi + 1);
    }
    some.extend(common((from, all.1), all));
    some
}

/// Of what is admitted beside the word's own value: the nearest above and below, the largest, the
/// least, and the middle of the longest range.
fn of_admitted(admitted: &[Range]) -> Vec<i128> {
    let others: Vec<Range> = admitted
        .iter()
        .flat_map(|r| [common(*r, (1, FAR.1)), common(*r, (FAR.0, -1))])
        .flatten()
        .collect();
    let above = others.iter().map(|r| r.0).filter(|x| *x > 0).min();
    let below = others.iter().map(|r| r.1).filter(|x| *x < 0).max();
    let ends = [
        others.iter().map(|r| r.1).max(),
        others.iter().map(|r| r.0).min(),
    ];
    let middle = others
        .iter()
        .max_by_key(|r| r.1 - r.0)
        .map(|r| r.0 + (r.1 - r.0) / 2);
    let mut seen = BTreeSet::new();
    [above, below]
        .into_iter()
        .chain(ends)
        .chain([middle])
        .flatten()
        .filter(|x| seen.insert(*x))
        .collect()
}

/// A word of a table, and the value that it is to take.
pub struct Chosen {
    pub table: String,
    /// Its number in the table.
    pub place: usize,
    /// [`Table::live`].
    pub live: bool,
    /// The border of [`Tables::cut`] whose number it is to take.
    pub cut: Option<u64>,
    /// None where no other value may be launched, then with what is said of it.
    pub other: Result<Other, Said>,
}

/// Another legal value of a word.
pub struct Other {
    pub value: Value,
    at: Span,
    bytes: Vec<u8>,
    /// What the launches may write with it.
    lands: Vec<Span>,
}

/// The first of `values` that the launches may be given at `at`; else how many there were.
fn first_legal<U: Tables>(
    u: &mut U,
    at: Span,
    values: Vec<(Value, Vec<u8>)>,
) -> R<Result<Other, usize>> {
    let all: Vec<&[u8]> = values.iter().map(|x| &x.1[..]).collect();
    let Some((n, lands)) = u.first_with(at, &all)? else {
        return Ok(Err(values.len()));
    };
    let (value, bytes) = &values[n];
    Ok(Ok(Other {
        value: *value,
        at,
        bytes: bytes.clone(),
        lands,
    }))
}

/// **Another whole number for `word`**, a few more or less than its own: the launches may be given
/// it, and write where they write with its own. None where no such number is found.
///
/// # Errors
/// What the engine gives.
pub fn another<U: Tables>(u: &mut U, word: Span) -> R<Option<Vec<u8>>> {
    let mut own = vec![];
    u.get_each(&[word], &mut |_, b| {
        own.extend_from_slice(b);
        Ok(())
    })?;
    let Some(lands) = u.with_word(word, &own)? else {
        return Ok(None);
    };
    for by in [1, -1, 16, -16, 64, -64, 256, -256] {
        let Some(bytes) = beside(&own, by) else {
            continue;
        };
        if u.with_word(word, &bytes)?.as_ref() == Some(&lands) {
            return Ok(Some(bytes));
        }
    }
    Ok(None)
}

/// **Another whole number for some word of each item** ([`another`]); `of` has the words of each
/// item. Each is chosen with the ones before it laid, so the launches may be given all of them
/// together: two that a fact admits one by one may be the same number, which another fact forbids.
/// None where an item has no such word.
///
/// # Errors
/// What the engine gives.
pub fn another_each<U: Tables>(u: &mut U, of: &[Vec<Span>]) -> R<Option<Laid>> {
    let mut all: BTreeMap<Span, Vec<u8>> = BTreeMap::new();
    for words in of {
        let mut some = false;
        for word in words {
            if !all.contains_key(word) {
                let Some(bytes) = another(u, *word)? else {
                    continue;
                };
                u.count_as(*word, &bytes);
                all.insert(*word, bytes);
            }
            some = true;
        }
        if !some {
            return Ok(None);
        }
    }
    Ok(Some(all.into_iter().collect()))
}

/// `bytes`, a whole number with the low byte first, and `by` more, in as many bytes: past an end it
/// goes on at the other one, as a number with a sign does at 0.
fn whole(bytes: &[u8], by: i64) -> Option<Vec<u8>> {
    let mut all = [0; 8];
    all.get_mut(..bytes.len())?.copy_from_slice(bytes);
    Some(
        u64::from_le_bytes(all)
            .wrapping_add_signed(by)
            .to_le_bytes()[..bytes.len()]
            .to_vec(),
    )
}

/// `bytes`, 1, 4 or 8 of them with the low one first, as a whole number: from 4 on with a sign, so
/// that a mark such as -1 is no high page.
#[must_use]
pub fn number(bytes: &[u8]) -> i64 {
    let all = bytes.iter().rev().fold(0, |n, b| n << 8 | u64::from(*b));
    match u32::try_from(all) {
        Ok(four) if bytes.len() == 4 => four.cast_signed().into(),
        _ => all.cast_signed(),
    }
}

/// **Which words are tried, and with which values**: of each table the first, the middle and the
/// last that the unit reads, those of the longest row's, and the one with the largest number, which
/// in a table of pages names the step's highest page: a page number that a kernel cuts short is
/// wrong there first. The words of the highest pages also take the numbers of [`Tables::cut`].
/// Nothing is launched.
///
/// # Errors
/// What the engine gives.
pub fn chosen<U: Tables>(u: &mut U) -> R<Vec<Chosen>> {
    let mut all = Vec::new();
    for t in u.tables() {
        let mut values: Vec<Vec<u8>> = vec![];
        for w in &t.words {
            let mut one = vec![];
            u.get_each(&[*w], &mut |_, b| {
                one.extend_from_slice(b);
                Ok(())
            })?;
            values.push(one);
        }
        let n = t.words.len();
        let of = |n: usize| {
            [0, n / 2, n.saturating_sub(1)]
                .into_iter()
                .filter(move |i| *i < n)
        };
        let longest =
            of(t.longest.len()).filter_map(|i| t.words.iter().position(|w| *w == t.longest[i]));
        let highest = (0..n).max_by_key(|i| number(&values[*i]));
        let places: BTreeSet<usize> = of(n).chain(longest).chain(highest).collect();
        for i in places {
            // The nearest first: a kernel that is one row off reads it.
            let mut from: Vec<usize> = (0..n)
                .filter(|j| values[*j] != values[i] && values[*j].len() == values[i].len())
                .collect();
            from.sort_by_key(|j| j.abs_diff(i));
            let mut tried = BTreeSet::new();
            from.retain(|j| tried.insert(values[*j].clone()));
            from.truncate(VALUES);
            let from = from
                .into_iter()
                .map(|j| (Value::Word(j), values[j].clone()));
            let next = BESIDE
                .into_iter()
                .filter_map(|by| Some((Value::Beside(by), beside(&values[i], by)?)));
            let mut other = first_legal(u, t.words[i], from.chain(next).collect())?;
            // Nothing near is legal. The facts say what is, and whether there is anything: a word
            // that they do not fix is asked, or told as not asked.
            if let Err(tried) = other {
                let admitted = u.admits(t.words[i])?;
                let far = of_admitted(&admitted);
                let far = far.into_iter().filter_map(|by| i64::try_from(by).ok());
                let far = far.filter_map(|by| Some((Value::Beside(by), whole(&values[i], by)?)));
                other = first_legal(u, t.words[i], far.collect())?.map_err(|more| tried + more);
                if admitted == [(0, 0)] {
                    all.push(Chosen {
                        table: t.name.clone(),
                        place: i,
                        live: t.live,
                        cut: None,
                        other: Err(Said::FixedByFacts),
                    });
                    continue;
                }
            }
            let other = other.map_err(Said::NoCandidateFound);
            all.push(Chosen {
                table: t.name.clone(),
                place: i,
                live: t.live,
                cut: None,
                other,
            });
        }
        // The highest first: another word may lead there too, where a fact forbids this one the
        // number.
        let mut down: Vec<usize> = (0..n).collect();
        down.sort_by_key(|i| std::cmp::Reverse(number(&values[*i])));
        let mut had = BTreeSet::new();
        for i in down.into_iter().take(VALUES) {
            for (border, by) in u.cut(t.words[i])? {
                let value = beside(&values[i], -by).map(|b| (Value::Beside(-by), b));
                let other = first_legal(u, t.words[i], value.into_iter().collect())?;
                if other.is_ok() && had.insert(border) {
                    let other = other.map_err(Said::NoCandidateFound);
                    all.push(Chosen {
                        table: t.name.clone(),
                        place: i,
                        live: t.live,
                        cut: Some(border),
                        other,
                    });
                }
            }
        }
    }
    Ok(all)
}

/// What is laid for each of `all` ([`Tables::laid`]). Nothing is launched and nothing on the GPU
/// changes.
///
/// # Errors
/// What the engine gives.
pub fn laid<U: Tables>(u: &mut U, all: &[Chosen]) -> R<Vec<Vec<Laid>>> {
    all.iter()
        .map(|c| {
            c.other
                .as_ref()
                .map_or_else(|_| Ok(vec![]), |o| u.laid(o.at, &o.bytes))
        })
        .collect()
}

/// The kept rows that each of `all` leads to and its other value does not ([`Tables::kept_by`]).
///
/// # Errors
/// What the engine gives.
pub fn kept<U: Tables>(u: &U, all: &[Chosen]) -> R<Vec<Vec<Span>>> {
    all.iter()
        .map(|c| {
            c.other
                .as_ref()
                .map_or_else(|_| Ok(vec![]), |o| u.kept_by(o.at, &o.bytes))
        })
        .collect()
}

/// What is seen of one word of a table.
#[derive(Debug)]
pub struct Told {
    pub table: String,
    /// Its number in the table.
    pub place: usize,
    /// [`Chosen::cut`].
    pub cut: Option<u64>,
    pub said: Said,
    /// [`Tables::kept_by`] of the word with its other value; none without one.
    pub kept: Vec<Span>,
}

/// **Whether each word of [`chosen`] shows its other value.** To be asked of a unit that the memory
/// check finds clean. Its memory is put back after it.
///
/// # Errors
/// As the memory check.
pub fn others<U: Tables>(u: &mut U) -> R<Vec<Told>> {
    let all = chosen(u)?;
    if all.is_empty() {
        return Ok(vec![]);
    }
    let laid = laid(u, &all)?;
    let kept = kept(u, &all)?;
    let mut controls = Controls::new(u)?;
    let one = |((word, laid), kept): ((Chosen, Vec<Laid>), Vec<Span>)| {
        let (table, place, cut) = (word.table.clone(), word.place, word.cut);
        Ok(Told {
            said: told(&mut controls, word, &laid)?,
            table,
            place,
            cut,
            kept,
        })
    };
    let out: R<Vec<_>> = all.into_iter().zip(laid).zip(kept).map(one).collect();
    // Also after an error: what the runs filled is no page's and no layer's own any more.
    let back = controls.end();
    let out = out?;
    back.map(|()| out)
}

/// What is seen of one word, with what is laid for it.
fn told<U: Tables>(controls: &mut Controls<'_, U>, word: Chosen, laid: &[Laid]) -> R<Said> {
    let Chosen { live, other, .. } = word;
    let Other {
        value,
        at,
        bytes,
        lands,
    } = match other {
        Ok(other) => other,
        Err(said) => return Ok(said),
    };
    let word = [(at.gpu, at.at, bytes)];
    let mut shown = if laid.is_empty() {
        vec![controls.shows_words(&word, &lands)?]
    } else {
        vec![]
    };
    for rows in laid {
        if !shown.contains(&Shown::Result) {
            shown.push(controls.shows_words_by(rows, &word, &lands)?);
        }
    }
    let stopped = shown
        .iter()
        .any(|x| matches!(x, Shown::Fact(_) | Shown::Stopped(_)));
    Ok(match (shown.contains(&Shown::Result), stopped, live) {
        (true, ..) => Said::Seen(value),
        (_, true, _) => Said::Stopped(value),
        (_, _, true) => Said::Blind(value),
        _ => Said::Unread(value),
    })
}
