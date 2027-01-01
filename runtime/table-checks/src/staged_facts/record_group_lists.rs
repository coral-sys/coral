//! **The groups of a record as a kernel lists them** (`find_groups`). For each batched request the
//! kernel reads up to so many runs of positions that are computed together, the first and the last
//! position of each, counted from the first position whose page the request lists. It also reads
//! that first position for each batched request. The lists are found once for each plan at open,
//! and `kept_block::groups` writes them.
//!
//! **Nothing rests on what is found here**, as with a window's two words (`record_window`). The
//! facts that the plan's copies leave say what the words are, by the positions that each batch
//! token reads, and each of these facts is checked on a finished block. If a plan writes its facts
//! in another form than the one read here, the words have no writer, and `record_reads` refuses the
//! plan at open.
use super::record_window::{conclusion_of, has_word, linear_is_zero, table_of, FactPlaces};
use super::record_writer::CellsWritePlan;
use coral_plan_ir::data::{AssertData, LinearData, VarData, WordData};
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// What a run is counted from: the first page that the batched request lists in store `store`, with
/// pages of `cells` positions.
#[derive(Clone, Copy)]
pub struct RunBase {
    /// The store, by its place among the stores of pages.
    pub store: usize,
    /// The positions of a page.
    pub cells: u32,
}

/// Where the lists of one kernel's groups go in the block. All words are signed 32-bit words.
#[derive(Clone, Copy)]
pub struct GroupsListPlan {
    /// The first byte of the runs: two words for each run, and `most` runs for each batched
    /// request.
    pub runs: usize,
    /// The most runs that a batched request can have.
    pub most: u32,
    /// The first byte of the positions that the runs are counted from, one word for each batched
    /// request, and what those positions are. `None`: the runs are counted from position 0, and
    /// that word is a constant.
    pub from: Option<(usize, RunBase)>,
    /// The number of batched requests in the plan's class.
    pub requests: u32,
}

/// The coefficients of the two coordinates of `l`, the larger one first.
fn two_dims(l: &LinearData) -> (r: Option<(i64, i64)>) {
    if l.terms.len() != 2 || !l.stride_terms.is_empty() {
        return None;
    }
    match (&l.terms[0].1, &l.terms[1].1) {
        (VarData::Dim(_), VarData::Dim(_)) => {},
        _ => return None,
    }
    let (a, b) = (l.terms[0].0, l.terms[1].0);
    Some(
        if a > b {
            (a, b)
        } else {
            (b, a)
        },
    )
}

/// The first byte of the runs and the most runs of a batched request, if `w` is the last position
/// of run `i` of batched request `r`.
fn runs_of(places: FactPlaces<'_>, w: &WordData) -> (r: Option<(usize, u32)>) {
    let (by_request, run) = two_dims(&w.index)?;
    if run != 2 || by_request < 2 || by_request % 2 != 0 || by_request > 2 * (u32::MAX as i64)
        || w.index.constant < 1 || !matches!(w.kind, WordKindData::I32) {
        return None;
    }
    let off = ((w.index.constant - 1) as u64).checked_mul(4)?;
    Some((places.byte_of(w.buffer, off)?, (by_request / 2) as u32))
}

/// What the table at byte `from` holds, if a fact says that it is the first position of the first
/// page that a batched request lists in one of the stores.
fn base_of(
    places: FactPlaces<'_>,
    facts: &[AssertData],
    cells: &[CellsWritePlan],
    from: usize,
) -> (r: Option<RunBase>) {
    let mut i: usize = 0;
    while i < facts.len()
        decreases facts@.len() - i,
    {
        if let Some(c) = conclusion_of(&facts[i]) {
            if linear_is_zero(&c.linear) && c.words.len() == 2 && has_word(
                places,
                c.words.as_slice(),
                (1, from),
            ) {
                let mut e: usize = 0;
                while e < cells.len()
                    decreases cells@.len() - e,
                {
                    if let Some(first) = cells[e].first_at {
                        if has_word(places, c.words.as_slice(), (-(cells[e].cells as i64), first)) {
                            return Some(RunBase { store: e, cells: cells[e].cells });
                        }
                    }
                    e += 1;
                }
            }
        }
        i += 1;
    }
    None
}

/// The lists that fact `a`, one of `facts`, names. It has to say, for a batch token `t` in run `i`
/// of its request `r`, that `from[r]`, plus the last position of the run, plus 1, less `high[t]`,
/// is at least 0.
#[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
fn lists_in(
    places: FactPlaces<'_>,
    facts: &[AssertData],
    a: &AssertData,
    cells: &[CellsWritePlan],
) -> (r: Option<GroupsListPlan>) {
    let AssertData::AllHold { conclusion: c, .. } = a else { return None };
    if cells.is_empty() || c.words.len() != 3 || c.linear.constant != 1
        || !c.linear.terms.is_empty() || !c.linear.stride_terms.is_empty() {
        return None;
    }
    let mut runs: Option<(usize, u32)> = None;
    let mut from: Option<usize> = None;
    let mut w: usize = 0;
    while w < c.words.len()
        decreases c.words@.len() - w,
    {
        if c.words[w].0 == 1 {
            match runs_of(places, &c.words[w].1) {
                Some(x) => runs = Some(x),
                None => from = table_of(places, &c.words[w].1),
            }
        }
        w += 1;
    }
    let ((runs, most), from) = (runs?, from?);
    let from = match base_of(places, facts, cells, from) {
        Some(base) => Some((from, base)),
        None => None,
    };
    Some(GroupsListPlan { runs, most, from, requests: cells[0].requests })
}

/// Appends to `out` the lists that `facts` name, each once. `facts` are those that one of the
/// plan's copies leaves. `places`: where the words of the block are found.
pub(super) fn find_groups(
    facts: &[AssertData],
    places: FactPlaces<'_>,
    cells: &[CellsWritePlan],
    out: &mut Vec<GroupsListPlan>,
) {
    let mut i: usize = 0;
    while i < facts.len()
        decreases facts@.len() - i,
    {
        if let Some(x) = lists_in(places, facts, &facts[i], cells) {
            let mut k: usize = 0;
            while k < out.len() && out[k].runs != x.runs
                invariant
                    k <= out@.len(),
                decreases out@.len() - k,
            {
                k += 1;
            }
            if k == out.len() {
                out.push(x);
            }
        }
        i += 1;
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::staged_facts::record_window::BlockSpan;
    use coral_plan_dataflow::block_table::Column;
    use coral_plan_ir::data::AffineData;
    use coral_plan_ir::ids::BufferIx;

    /// The word at `at`, and the words that the coordinates add.
    fn word(at: i64, dims: &[(i64, u64)]) -> WordData {
        WordData {
            buffer: BufferIx(7),
            kind: WordKindData::I32,
            index: LinearData {
                constant: at,
                terms: dims.iter().map(|&(c, d)| (c, VarData::Dim(d))).collect(),
                stride_terms: vec![],
            },
        }
    }

    /// The first byte of the runs that the plan's fact names, with up to 3 runs for each request
    /// from word 10 on, counted from the words from 40 on, for the tokens' words from 50 on.
    fn found(plugin: &[Column]) -> Vec<(usize, u32)> {
        let fact = AssertData::AllHold {
            rank: 3,
            bounds: vec![],
            guards: vec![],
            conclusion: AffineData {
                linear: LinearData {
                    constant: 1,
                    terms: vec![],
                    stride_terms: vec![],
                },
                words: vec![
                    (1, word(40, &[(1, 1)])),
                    (1, word(11, &[(6, 1), (2, 2)])),
                    (-1, word(50, &[(1, 0)])),
                ],
            },
        };
        let cells = CellsWritePlan {
            starts_at: 0,
            lens_at: 20,
            slots_at: 36,
            kind: WordKindData::I32,
            slot_kind: WordKindData::I32,
            requests: 4,
            tokens: 4,
            cells: 16,
            first_at: None,
        };
        let spans = &[BlockSpan {
            buffer: BufferIx(7),
            start: 0,
            end: 400,
        }];
        let mut out = vec![];
        find_groups(&[fact], FactPlaces { spans, plugin }, &[cells], &mut out);
        out.iter().map(|x| (x.runs, x.most)).collect()
    }

    /// A plugin's table with that fact is the plugin's, whether its words stand for the runs or for
    /// what they are counted from.
    #[test]
    fn a_plugins_table_is_no_list_of_groups() {
        let column = |word: usize, n| Column {
            at: 4 * word,
            step: 4,
            n,
            kind: WordKindData::I32,
        };
        assert_eq!(found(&[]), [(40, 3)]);
        assert_eq!(found(&[column(34, 6)]), [(40, 3)]);
        assert_eq!(found(&[column(10, 24)]), []);
        assert_eq!(found(&[column(40, 4)]), []);
    }
}
