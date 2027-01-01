//! **The tables that go by the numbers of the batch alone** (`find_numbers`): how many steps each
//! request had and has. A plan says by facts of its copies what is in them, and from these facts
//! the sizes and the places are read.
//!
//! - *Closed blocks.* A store that keeps one row for `k` positions has a row of a block once its
//!   last position is there. A plan counts these rows at each step's position (`StepWord::Closed`),
//!   and for each batched request before the record (`closed_before_are`); with `k = 1` the second
//!   one is how long the request was. `k` is in the fact that bounds the count from above:
//!   `len[s] - start[s + 1] + t + 1 - k * closed[t] >= 0`, and
//!   `len[s] - start[s + 1] + start[s] - k * before[s] >= 0`.
//! - *The rows that end a block*, as a list, and the number of each row in it. That a row which
//!   ends a block has a number is said by the row's own count:
//!   `k * closed[t] - len[s] + start[s + 1] - t - 1 >= 0` gives `nth[t] >= 0`. The list is the
//!   table that a row's number leads to.
//! - *The groups of a step*: the first row of each group of `b` rows of one request, the first rows
//!   of the small requests, and where each row stands in the two. Where `seat[t]` is `g`,
//!   `start[g] + b - 1 - t >= 0`, and where it is `groups + x`, `single[x] + small - 1 - t >= 0`.
//! - *The old rows of a window*: how many of the positions that a step reads were there before the
//!   record, by the table of the first of them:
//!   `had[t] + low[t] - len[s] + start[s + 1] - start[s] >= 0`.
//!
//! **Nothing rests on what is found here**, as with a window's two words (`record_window`). The
//! facts are checked on each finished block. If a plan writes one in another form, its table has no
//! writer, and `record_reads` refuses the plan at open.
use super::kept_block::entries::EntryList;
use super::kept_block::step_words::StepWord;
use super::record_window::{
    conclusion_of, has_word, linear_is_zero, table_of, BlockSpan, WindowWritePlan,
};
use super::record_writer::{dim_plus, CellsWritePlan};
use coral_plan_ir::data::{kind_width, AffineData, AssertData, LinearData, VarData, WordData};
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

#[allow(
    missing_docs,
    reason = "verus! makes methods for the fields of the cases, without docs"
)]
mod numbers {
    use super::{EntryList, StepWord};
    use vstd::prelude::*;
    verus! {

/// What such a table says.
#[derive(Clone, Copy)]
pub enum NumberWord {
    /// A word of each step.
    Step(StepWord),
    /// How many blocks of so many steps each batched request had closed before the record.
    ClosedBefore(u32),
    /// A list of rows.
    List(EntryList),
}

} // verus!
}
pub use numbers::NumberWord;

verus! {

/// Where such a table goes in the block, and what it says.
#[derive(Clone, Copy)]
pub struct NumbersPlan {
    /// Its first byte.
    pub at: usize,
    /// The kind of its words.
    pub kind: WordKindData,
    /// How many words it has.
    pub words: u32,
    /// What they say.
    pub what: NumberWord,
}

/// The table among `words` that is not `at` and that a sum has `k` times, or takes away `k` times
/// where `less`, and `k`.
fn times(places: &[BlockSpan], words: &[(i64, WordData)], at: usize, less: bool) -> (r: Option<
    (usize, WordKindData, u32),
>) {
    let mut i: usize = 0;
    while i < words.len()
        decreases words@.len() - i,
    {
        let by = words[i].0;
        if -(u32::MAX as i64) <= by && by <= u32::MAX as i64 && by != 0 && (by < 0) == less {
            if let Some(byte) = table_of(places, &words[i].1) {
                if byte != at {
                    let k = if less {
                        -by
                    } else {
                        by
                    };
                    return Some((byte, words[i].1.kind, k as u32));
                }
            }
        }
        i += 1;
    }
    None
}

/// The number and the coordinate of `l`, if it is the number and `by` times the coordinate.
fn one_dim(l: &LinearData, by: i64) -> (r: Option<(i64, u64)>) {
    if !l.stride_terms.is_empty() || l.terms.len() != 1 || l.terms[0].0 != by {
        return None;
    }
    match &l.terms[0].1 {
        VarData::Dim(d) => Some((l.constant, *d)),
        _ => None,
    }
}

/// The table that fact `a` holds against the lengths and starts of the store `w`.
fn closed_in(places: &[BlockSpan], a: &AssertData, w: &CellsWritePlan) -> (r: Option<NumbersPlan>) {
    let c = conclusion_of(a)?;
    let ends = w.starts_at.checked_add(kind_width(&w.kind) as usize)?;
    let words = c.words.as_slice();
    if !has_word(places, words, (1, w.lens_at)) || !has_word(places, words, (-1, ends)) {
        return None;
    }
    let by_step = words.len() == 3 && matches!(one_dim(&c.linear, 1), Some((1, _)));
    let before = words.len() == 4 && linear_is_zero(&c.linear) && has_word(
        places,
        words,
        (1, w.starts_at),
    );
    if !by_step && !before {
        return None;
    }
    let (at, kind, block) = times(places, words, ends, true)?;
    Some(
        if by_step {
            NumbersPlan {
                at,
                kind,
                words: w.tokens,
                what: NumberWord::Step(StepWord::Closed(block)),
            }
        } else {
            NumbersPlan { at, kind, words: w.requests, what: NumberWord::ClosedBefore(block) }
        },
    )
}

/// One word of a sum, and what stands beside it.
struct OneWord {
    /// Its factor.
    by: i64,
    /// The first byte of its table.
    at: usize,
    /// Its kind.
    kind: WordKindData,
    /// The coordinate that counts the table's words.
    dim: u64,
}

/// The word of a sum that has just one.
fn one_word(places: &[BlockSpan], a: &AffineData) -> (r: Option<OneWord>) {
    if a.words.len() != 1 {
        return None;
    }
    let (by, w) = &a.words[0];
    let at = table_of(places, w)?;
    let (_, dim) = dim_plus(&w.index)?;
    Some(OneWord { by: *by, at, kind: w.kind, dim })
}

/// The bounds, the guards and the conclusion of a fact that holds at every point.
fn parts_of(a: &AssertData) -> (r: Option<(&Vec<LinearData>, &Vec<AffineData>, &AffineData)>) {
    match a {
        AssertData::AllHold { rank: _, bounds, guards, conclusion } => Some(
            (bounds, guards, conclusion),
        ),
        _ => None,
    }
}

/// The numbers of the rows that end a block, if fact `a` says that such a row of the store `w` has
/// one.
fn nth_in(places: &[BlockSpan], a: &AssertData, w: &CellsWritePlan) -> (r: Option<NumbersPlan>) {
    let (_, guards, conclusion) = parts_of(a)?;
    let nth = one_word(places, conclusion)?;
    let ends = w.starts_at.checked_add(kind_width(&w.kind) as usize)?;
    if nth.by != 1 || !linear_is_zero(&conclusion.linear) {
        return None;
    }
    let mut i: usize = 0;
    while i < guards.len()
        decreases guards@.len() - i,
    {
        let (g, words) = (&guards[i], guards[i].words.as_slice());
        if words.len() == 3 && matches!(one_dim(&g.linear, -1), Some((-1, _))) && has_word(
            places,
            words,
            (-1, w.lens_at),
        ) && has_word(places, words, (1, ends)) {
            let (_, _, block) = times(places, words, ends, false)?;
            return Some(
                NumbersPlan {
                    at: nth.at,
                    kind: nth.kind,
                    words: w.tokens,
                    what: NumberWord::Step(StepWord::Nth(block)),
                },
            );
        }
        i += 1;
    }
    None
}

/// The table whose word is at least `from` and the coordinate `dim`, if a guard says so: a row's
/// number, where the coordinate counts the entries of a list. And `from`.
fn led_by(places: &[BlockSpan], guards: &[AffineData], dim: u64) -> (r: Option<(OneWord, i64)>) {
    let mut i: usize = 0;
    while i < guards.len()
        decreases guards@.len() - i,
    {
        if let Some(w) = one_word(places, &guards[i]) {
            if let Some((less, d)) = one_dim(&guards[i].linear, -1) {
                if w.by == 1 && d == dim && -(u32::MAX as i64) <= less && less <= 0 {
                    return Some((w, -less));
                }
            }
        }
        i += 1;
    }
    None
}

/// The number of entries that coordinate `dim` counts, if it is the same in every step.
fn entries_in(bounds: &[LinearData], dim: u64) -> (r: Option<u32>) {
    if dim >= bounds.len() as u64 {
        return None;
    }
    let l = &bounds[dim as usize];
    if l.terms.is_empty() && l.stride_terms.is_empty() && 0 < l.constant && l.constant
        <= u32::MAX as i64 {
        Some(l.constant as u32)
    } else {
        None
    }
}

/// What the table that begins at byte `at` says, if it is among `found`.
fn what_at(found: &[NumbersPlan], at: usize) -> (r: Option<NumberWord>) {
    let mut k: usize = 0;
    while k < found.len()
        decreases found@.len() - k,
    {
        if found[k].at == at {
            return Some(found[k].what);
        }
        k += 1;
    }
    None
}

/// Appends `x`, unless its table is there.
fn add(out: &mut Vec<NumbersPlan>, x: NumbersPlan) {
    if what_at(out.as_slice(), x.at).is_none() {
        out.push(x);
    }
}

/// The rows of a piece, if `l` says that a row stands fewer places than that behind the first one.
fn places_behind(l: &LinearData) -> (r: Option<u32>) {
    let (more, _) = one_dim(l, -1)?;
    if 0 <= more && more < u32::MAX as i64 {
        Some(more as u32 + 1)
    } else {
        None
    }
}

/// The requests with `small` rows or fewer are the small ones, to the groups and to the seats.
fn set_small(out: &mut Vec<NumbersPlan>, small: u32) {
    let mut k: usize = 0;
    while k < out.len()
        decreases out@.len() - k,
    {
        let mut x = out[k];
        let what = match x.what {
            NumberWord::Step(StepWord::Seat(rows, _, groups)) => {
                NumberWord::Step(StepWord::Seat(rows, small, groups))
            },
            NumberWord::List(EntryList::Groups(rows, _)) => {
                NumberWord::List(EntryList::Groups(rows, small))
            },
            NumberWord::Step(StepWord::Front(rows, _)) => {
                NumberWord::Step(StepWord::Front(rows, small))
            },
            other => other,
        };
        x.what = what;
        out.set(k, x);
        k += 1;
    }
}

/// The old rows of a window, if fact `a` says how many a step of the store `w` reads at the least.
fn had_in(
    places: &[BlockSpan],
    a: &AssertData,
    w: &CellsWritePlan,
    windows: &[WindowWritePlan],
) -> (r: Option<NumbersPlan>) {
    let c = conclusion_of(a)?;
    let ends = w.starts_at.checked_add(kind_width(&w.kind) as usize)?;
    let words = c.words.as_slice();
    if words.len() != 5 || !linear_is_zero(&c.linear) || !has_word(places, words, (-1, w.lens_at))
        || !has_word(places, words, (1, ends)) || !has_word(places, words, (-1, w.starts_at)) {
        return None;
    }
    let mut k: usize = 0;
    while k < windows.len()
        decreases windows@.len() - k,
    {
        let low = windows[k].low.0;
        if has_word(places, words, (1, low)) {
            let mut i: usize = 0;
            while i < words.len()
                invariant
                    k < windows@.len(),
                decreases words@.len() - i,
            {
                if words[i].0 == 1 {
                    if let Some(at) = table_of(places, &words[i].1) {
                        if at != low && at != ends {
                            return Some(
                                NumbersPlan {
                                    at,
                                    kind: words[i].1.kind,
                                    words: w.tokens,
                                    what: NumberWord::Step(StepWord::Had(windows[k].back)),
                                },
                            );
                        }
                    }
                }
                i += 1;
            }
        }
        k += 1;
    }
    None
}

/// The first row of each row's piece, if fact `a` says that it is the start of the row's group:
/// `seat[t] = g` gives `front[t] - start[g] >= 0`, or the other way round.
fn front_in(places: &[BlockSpan], a: &AssertData, tokens: u32, found: &[NumbersPlan]) -> (r: Option<
    NumbersPlan,
>) {
    let (_, guards, conclusion) = parts_of(a)?;
    let words = conclusion.words.as_slice();
    if words.len() != 2 || !linear_is_zero(&conclusion.linear) {
        return None;
    }
    if !(words[0].0 == 1 && words[1].0 == -1 || words[0].0 == -1 && words[1].0 == 1) {
        return None;
    }
    let (first, second) = (table_of(places, &words[0].1)?, table_of(places, &words[1].1)?);
    let (list, by, at, kind) = match (what_at(found, first), what_at(found, second)) {
        (Some(x), None) => (x, &words[0].1, second, words[1].1.kind),
        (None, Some(x)) => (x, &words[1].1, first, words[0].1.kind),
        _ => return None,
    };
    let NumberWord::List(EntryList::Groups(rows, small)) = list else {
        return None;
    };
    let (_, dim) = dim_plus(&by.index)?;
    let (row, from) = led_by(places, guards.as_slice(), dim)?;
    if from != 0
        || !matches!(
        what_at(found, row.at),
        Some(NumberWord::Step(StepWord::Seat(_, _, _))),
    ) {
        return None;
    }
    Some(
        NumbersPlan {
            at,
            kind,
            words: tokens,
            what: NumberWord::Step(StepWord::Front(rows, small)),
        },
    )
}

/// Appends the list that a row's number leads to by fact `a`, and the table of the numbers if the
/// fact tells what they are. `tokens`: the rows of the plan's class.
fn list_in(places: &[BlockSpan], a: &AssertData, tokens: u32, out: &mut Vec<NumbersPlan>) -> (r:
    Option<()>) {
    let (bounds, guards, conclusion) = parts_of(a)?;
    let entry = one_word(places, conclusion)?;
    let (row, from) = led_by(places, guards.as_slice(), entry.dim)?;
    let words = entries_in(bounds.as_slice(), entry.dim)?;
    if row.at == entry.at {
        return None;
    }
    let list = match what_at(out.as_slice(), row.at) {
        Some(NumberWord::Step(StepWord::Nth(block))) if from == 0 => EntryList::Closing(block),
        Some(NumberWord::Step(StepWord::Seat(_, _, groups))) if from == groups as i64 && from > 0
            && entry.by == 1 => {
            // `single[x] + small - 1 - t >= 0`.
            let small = places_behind(&conclusion.linear)?;
            set_small(out, small);
            EntryList::Small(small)
        },
        None if from == 0 && entry.by == 1 => {
            // `start[g] + b - 1 - t >= 0`. That a request with one row is a small one is what the
            // other list says otherwise, where it does.
            let rows = places_behind(&conclusion.linear)?;
            if rows < 2 {
                return None;
            }
            add(
                out,
                NumbersPlan {
                    at: row.at,
                    kind: row.kind,
                    words: tokens,
                    what: NumberWord::Step(StepWord::Seat(rows, 1, words)),
                },
            );
            EntryList::Groups(rows, 1)
        },
        _ => return None,
    };
    add(out, NumbersPlan { at: entry.at, kind: entry.kind, words, what: NumberWord::List(list) });
    Some(())
}

/// Appends to `out` the tables that `facts` name, each once. `facts` are those that one of the
/// plan's copies leaves. `places`: which buffer holds which bytes of the block. `windows`: the
/// tables of the stores that are read a window back.
pub(super) fn find_numbers(
    facts: &[AssertData],
    places: &[BlockSpan],
    cells: &[CellsWritePlan],
    windows: &[WindowWritePlan],
    out: &mut Vec<NumbersPlan>,
) {
    if cells.is_empty() {
        return;
    }
    let mut i: usize = 0;
    while i < facts.len()
        decreases facts@.len() - i,
    {
        let mut e: usize = 0;
        while e < cells.len()
            invariant
                i < facts@.len(),
            decreases cells@.len() - e,
        {
            if let Some(x) = closed_in(places, &facts[i], &cells[e]) {
                add(out, x);
            }
            if let Some(x) = nth_in(places, &facts[i], &cells[e]) {
                add(out, x);
            }
            if let Some(x) = had_in(places, &facts[i], &cells[e], windows) {
                add(out, x);
            }
            e += 1;
        }
        i += 1;
    }
    // The lists that these numbers lead to, and then the small requests, which stand behind the
    // groups.

    let mut pass: usize = 0;
    while pass < 2
        invariant
            cells@.len() > 0,
        decreases 2 - pass,
    {
        let mut i: usize = 0;
        while i < facts.len()
            invariant
                cells@.len() > 0,
            decreases facts@.len() - i,
        {
            let _ = list_in(places, &facts[i], cells[0].tokens, out);
            if let Some(x) = front_in(places, &facts[i], cells[0].tokens, out.as_slice()) {
                add(out, x);
            }
            i += 1;
        }
        pass += 1;
    }
}

} // verus!
#[cfg(test)]
#[allow(clippy::panic, reason = "a test: it fails loudly")]
mod tests {
    use super::*;
    use coral_plan_ir::data::AffineData;
    use coral_plan_ir::ids::BufferIx;

    /// Request `s + from` of the table that starts at word `at` of the block.
    fn word(at: i64) -> WordData {
        WordData {
            buffer: BufferIx(7),
            kind: WordKindData::I32,
            index: LinearData {
                constant: at,
                terms: vec![(1, VarData::Dim(0))],
                stride_terms: vec![],
            },
        }
    }

    /// `linear` and the words are at least 0.
    fn says(linear: LinearData, words: &[(i64, i64)]) -> AssertData {
        AssertData::AllHold {
            rank: 1,
            bounds: vec![],
            guards: vec![],
            conclusion: AffineData {
                linear,
                words: words.iter().map(|(c, at)| (*c, word(*at))).collect(),
            },
        }
    }

    fn fact(constant: i64, words: &[(i64, i64)]) -> AssertData {
        says(
            LinearData {
                constant,
                terms: vec![],
                stride_terms: vec![],
            },
            words,
        )
    }

    /// Of step `t`: `constant + by * t` and the words are at least 0.
    fn of_step(constant: i64, by: i64, words: &[(i64, i64)]) -> AssertData {
        says(
            LinearData {
                constant,
                terms: vec![(by, VarData::Dim(0))],
                stride_terms: vec![],
            },
            words,
        )
    }

    /// The tables that a plan's fact names: the first byte, the words, the block, and whether it
    /// counts at each step.
    /// The starts are words 0 to 4 and the lengths words 5 to 8: a class of four requests.
    fn found(a: AssertData) -> Vec<(usize, u32, u32, bool)> {
        let cells = CellsWritePlan {
            starts_at: 0,
            lens_at: 20,
            slots_at: 36,
            kind: WordKindData::I32,
            slot_kind: WordKindData::I32,
            requests: 4,
            tokens: 6,
            cells: 16,
            first_at: None,
        };
        let block = BlockSpan {
            buffer: BufferIx(7),
            start: 0,
            end: 100,
        };
        let mut out = vec![];
        find_numbers(&[a], &[block], &[cells], &[], &mut out);
        out.iter()
            .map(|x| match x.what {
                NumberWord::Step(StepWord::Closed(k)) => (x.at, x.words, k, true),
                NumberWord::ClosedBefore(k) => (x.at, x.words, k, false),
                _ => panic!("another table"),
            })
            .collect()
    }

    /// The fact of a table at word 13. Said in another way, it names no table: then nothing fills
    /// the words, and the plan is refused.
    #[test]
    fn a_table_of_the_older_lengths_is_found_by_its_fact_alone() {
        let right = [(1, 5), (-1, 1), (1, 0), (-1, 13)];
        assert_eq!(found(fact(0, &right)), [(52, 4, 1, false)]);
        assert_eq!(found(fact(1, &right)), []);
        assert_eq!(found(fact(0, &[(1, 5), (-1, 1), (1, 0), (1, 13)])), []);
        assert_eq!(found(fact(0, &[(1, 5), (-1, 0), (1, 1), (-1, 13)])), []);
        assert_eq!(found(fact(0, &[(1, 5), (-1, 13)])), []);
    }

    /// The same table with a block of 4: the fact that takes it 4 times away. The one that bounds
    /// it from below names nothing.
    #[test]
    fn the_blocks_closed_before_a_record_are_found_by_their_fact() {
        let right = [(1, 5), (-1, 1), (1, 0), (-4, 13)];
        assert_eq!(found(fact(0, &right)), [(52, 4, 4, false)]);
        assert_eq!(found(fact(3, &[(-1, 5), (1, 1), (-1, 0), (4, 13)])), []);
        // Taken more often than a number of 32 bits says.
        assert_eq!(
            found(fact(0, &[(1, 5), (-1, 1), (1, 0), (-(1 << 32), 13)])),
            []
        );
    }

    /// The blocks closed at each step's position, by a word for each of the class's 6 steps.
    #[test]
    fn the_blocks_closed_at_a_step_are_found_by_their_fact() {
        let right = [(1, 5), (-1, 1), (-128, 14)];
        assert_eq!(found(of_step(1, 1, &right)), [(56, 6, 128, true)]);
        // In another order of the words.
        let turned = [(-128, 14), (-1, 1), (1, 5)];
        assert_eq!(found(of_step(1, 1, &turned)), [(56, 6, 128, true)]);
        // One position off, against the step's place, by the start before it, or the other bound.
        assert_eq!(found(of_step(0, 1, &right)), []);
        assert_eq!(found(of_step(1, -1, &right)), []);
        assert_eq!(found(of_step(1, 1, &[(1, 5), (-1, 0), (-128, 14)])), []);
        assert_eq!(found(of_step(126, -1, &[(-1, 5), (1, 1), (128, 14)])), []);
    }
}
