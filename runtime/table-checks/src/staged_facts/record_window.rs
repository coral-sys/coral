//! **The two words of a store that is read a window back**, beside the first page that each batched
//! request lists. `listed[s]` is how many positions the listed pages of batched request `s` hold,
//! up to its length. `low[t]` is the first position that batch token `t` reads. `find_window` finds
//! where they go, once for each plan at open, and `kept_block::windows` writes them.
//!
//! **Nothing rests on what is found here.** The facts that the plan's copies leave say what the
//! words are, and verified startup checks that each such fact is a law of the words as they are
//! written (`written::window_laws`). If a plan writes its facts in another form than the one read
//! here, the words have no writer, and `record_reads` refuses the plan at open, since it reads
//! bytes that nothing fills.
use super::record_writer::{dim_plus, CellsWritePlan};
use coral_plan_ir::data::{kind_width, AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_dataflow::block_table::Column;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// Where the two words of a store go in the block.
#[derive(Clone, Copy)]
pub struct WindowWritePlan {
    /// The store, by its place among the stores of pages.
    pub store: usize,
    /// The first byte of `listed`, a word for each batched request, and the kind of its words.
    pub listed: (usize, WordKindData),
    /// The first byte of `low`, a word for each batch token, and the kind of its words.
    pub low: (usize, WordKindData),
    /// The most positions that a batch token reads, its own included.
    pub back: u32,
}

/// A buffer that holds bytes `start` to `end` of the block, from its first byte on: an inbox, or
/// what the plan's copies make of it.
#[derive(Clone, Copy)]
pub struct BlockSpan {
    /// The buffer.
    pub buffer: BufferIx,
    /// The first of its bytes in the block.
    pub start: usize,
    /// The byte after the last.
    pub end: usize,
}

/// Where a plan's facts find the words of the block. **No word of a plugin's table is found**: that
/// table has its writer, and a fact on it can have the form of one on a table of the engine's.
#[derive(Clone, Copy)]
pub struct FactPlaces<'a> {
    /// Which buffer holds which bytes of the block.
    pub spans: &'a [BlockSpan],
    /// The columns of the plugin's table.
    pub plugin: &'a [Column],
}

/// Whether byte `at` of the block lies in one of `columns`.
pub(super) fn in_columns(columns: &[Column], at: usize) -> (r: bool) {
    let mut k: usize = 0;
    while k < columns.len()
        decreases columns@.len() - k,
    {
        let c = &columns[k];
        if c.at <= at && c.step > 0 && (at - c.at) / c.step < c.n {
            return true;
        }
        k += 1;
    }
    false
}

impl FactPlaces<'_> {
    /// The byte of the block where byte `off` of `buffer` lies. `None`: no part has it, or it is a
    /// plugin's.
    pub(super) fn byte_of(self, buffer: BufferIx, off: u64) -> (r: Option<usize>) {
        let mut k: usize = 0;
        while k < self.spans.len()
            decreases self.spans@.len() - k,
        {
            let p = &self.spans[k];
            if p.buffer.0 == buffer.0 {
                if p.start > p.end || off >= (p.end - p.start) as u64 {
                    return None;
                }
                let at = p.start + off as usize;
                return if in_columns(self.plugin, at) {
                    None
                } else {
                    Some(at)
                };
            }
            k += 1;
        }
        None
    }
}

/// Whether `n` words of `kind` from byte `byte` on lie in the block's bytes of one buffer.
fn holds_words(places: FactPlaces<'_>, byte: usize, n: u32, kind: WordKindData) -> (r: bool) {
    let len = match (n as u64).checked_mul(kind_width(&kind)) {
        Some(len) => len,
        None => return false,
    };
    let mut k: usize = 0;
    while k < places.spans.len()
        decreases places.spans@.len() - k,
    {
        let p = &places.spans[k];
        if p.start <= byte && byte <= p.end && len <= (p.end - byte) as u64 {
            return true;
        }
        k += 1;
    }
    false
}

/// The byte of the block where the table that word `w` belongs to starts, if `w`'s index is a
/// number plus one coordinate.
pub(super) fn table_of(places: FactPlaces<'_>, w: &WordData) -> (r: Option<usize>) {
    let (at, _) = dim_plus(&w.index)?;
    if at < 0 {
        return None;
    }
    let off = (at as u64).checked_mul(kind_width(&w.kind))?;
    places.byte_of(w.buffer, off)
}

/// Whether `w` is a word of the table that starts at byte `known.1`, with weight `known.0`.
fn is_word(places: FactPlaces<'_>, w: &(i64, WordData), known: (i64, usize)) -> (r: bool) {
    match table_of(places, &w.1) {
        Some(byte) => w.0 == known.0 && byte == known.1,
        None => false,
    }
}

/// Whether one of `words` is a word of the table that starts at byte `known.1`, with weight
/// `known.0`.
pub(super) fn has_word(
    places: FactPlaces<'_>,
    words: &[(i64, WordData)],
    known: (i64, usize),
) -> (r: bool) {
    let mut i: usize = 0;
    while i < words.len()
        decreases words@.len() - i,
    {
        if is_word(places, &words[i], known) {
            return true;
        }
        i += 1;
    }
    false
}

/// The table of the one of three `words` that is neither `a` nor `b`, if those two are there and it
/// has weight 1.
#[allow(clippy::manual_map, reason = "Verus reads a plain match")]
fn third(places: FactPlaces<'_>, words: &[(i64, WordData)], a: (i64, usize), b: (i64, usize)) -> (r:
    Option<(usize, WordKindData)>) {
    if words.len() != 3 || !has_word(places, words, a) || !has_word(places, words, b) {
        return None;
    }
    let mut i: usize = 0;
    while i < words.len()
        decreases words@.len() - i,
    {
        let w = &words[i];
        if w.0 == 1 && !is_word(places, w, a) && !is_word(places, w, b) {
            return match table_of(places, &w.1) {
                Some(byte) => Some((byte, w.1.kind)),
                None => None,
            };
        }
        i += 1;
    }
    None
}

/// `l` is 0.
pub(super) fn linear_is_zero(l: &LinearData) -> (r: bool) {
    l.constant == 0 && l.terms.is_empty() && l.stride_terms.is_empty()
}

/// The window `w`, if `l` is `w - 1` less one coordinate.
pub(super) fn window_less_one(l: &LinearData) -> (r: Option<u32>) {
    if l.terms.len() != 1 || !l.stride_terms.is_empty() || l.terms[0].0 != -1 || l.constant < 0
        || l.constant >= u32::MAX as i64 {
        return None;
    }
    match &l.terms[0].1 {
        VarData::Dim(_) => Some(l.constant as u32 + 1),
        _ => None,
    }
}

/// The term that an integer fact says is at least 0.
pub(super) fn conclusion_of(a: &AssertData) -> (r: Option<&AffineData>) {
    match a {
        AssertData::AllHold { conclusion, .. } => Some(conclusion),
        _ => None,
    }
}

/// `low` and the window, if fact `a` says `window - (len[s] - starts[s + 1] + t + 1 - low[t]) >=
/// 0`.
fn low_in(places: FactPlaces<'_>, a: &AssertData, w: &CellsWritePlan) -> (r: Option<
    ((usize, WordKindData), u32),
>) {
    let c = conclusion_of(a)?;
    let ends = w.starts_at.checked_add(kind_width(&w.kind) as usize)?;
    let back = window_less_one(&c.linear)?;
    Some((third(places, c.words.as_slice(), (-1, w.lens_at), (1, ends))?, back))
}

/// `listed`, if fact `a` says `listed[s] - len[s] + cells * first[s] >= 0`.
fn listed_in(places: FactPlaces<'_>, a: &AssertData, w: &CellsWritePlan, first: usize) -> (r:
    Option<(usize, WordKindData)>) {
    let c = conclusion_of(a)?;
    if !linear_is_zero(&c.linear) {
        return None;
    }
    third(places, c.words.as_slice(), (-1, w.lens_at), (w.cells as i64, first))
}

/// Whether one of `facts` says `low[t] - cells * first[s] >= 0`. A plan may have several stores
/// with the same lengths, and `first` tells which of them `low` belongs to.
fn starts_after(
    places: FactPlaces<'_>,
    facts: &[AssertData],
    low: usize,
    first: usize,
    cells: u32,
) -> (r: bool) {
    let mut i: usize = 0;
    while i < facts.len()
        decreases facts@.len() - i,
    {
        if let Some(c) = conclusion_of(&facts[i]) {
            if linear_is_zero(&c.linear) && c.words.len() == 2 && has_word(
                places,
                c.words.as_slice(),
                (1, low),
            ) && has_word(places, c.words.as_slice(), (-(cells as i64), first)) {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// **Finds the two words of store `store`, whose cells `w` writes**, in `facts`, which one of the
/// plan's copies leaves. `places`: where the words of the block are found. `None` for a store
/// that lists all its pages, and where no facts in the form of `low_in`, `starts_after` and
/// `listed_in` name both words.
pub(super) fn find_window(
    facts: &[AssertData],
    places: FactPlaces<'_>,
    store: usize,
    w: &CellsWritePlan,
) -> (r: Option<WindowWritePlan>) {
    let first = w.first_at?;
    let mut listed: Option<(usize, WordKindData)> = None;
    let mut low: Option<((usize, WordKindData), u32)> = None;
    let mut i: usize = 0;
    while i < facts.len()
        decreases facts@.len() - i,
    {
        if listed.is_none() {
            listed = listed_in(places, &facts[i], w, first);
        }
        if low.is_none() {
            if let Some(x) = low_in(places, &facts[i], w) {
                if starts_after(places, facts, x.0.0, first, w.cells) {
                    low = Some(x);
                }
            }
        }
        i += 1;
    }
    let (listed, (low, back)) = (listed?, low?);
    if !holds_words(places, listed.0, w.requests, listed.1) || !holds_words(
        places,
        low.0,
        w.tokens,
        low.1,
    ) {
        return None;
    }
    Some(WindowWritePlan { store, listed, low, back })
}

} // verus!
