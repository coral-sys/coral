//! **A table of how long each request was before the record** (`find_lens_before`), for a plan that
//! says by it what it leaves in the pages. The lengths of a store count the record's own steps too.
//! A round of a block leaves nothing for its own step, so its plan counts what the pages hold by
//! this table.
//!
//! **Nothing rests on what is found here**, as with a window's two words (`record_window`). The
//! plan's copy states that no word of the table is over the old length, `len[s] - start[s + 1] +
//! start[s] - before[s] >= 0`, and that fact is checked on each finished block. If a plan writes
//! it in another form, the table has no writer, and `record_reads` refuses the plan at open.
use super::record_window::{conclusion_of, has_word, linear_is_zero, table_of, FactPlaces};
use super::record_writer::CellsWritePlan;
use coral_plan_ir::data::{kind_width, AssertData};
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// Where the table goes in the block, one word for each batched request.
#[derive(Clone, Copy)]
pub struct LensBeforePlan {
    /// Its first byte.
    pub at: usize,
    /// The kind of its words.
    pub kind: WordKindData,
    /// The number of batched requests in the plan's class.
    pub requests: u32,
}

/// The table that fact `a` holds against the lengths and starts of the store `w`.
fn before_in(places: FactPlaces<'_>, a: &AssertData, w: &CellsWritePlan) -> (r: Option<
    LensBeforePlan,
>) {
    let c = conclusion_of(a)?;
    let ends = w.starts_at.checked_add(kind_width(&w.kind) as usize)?;
    let words = c.words.as_slice();
    if !linear_is_zero(&c.linear) || words.len() != 4 || !has_word(places, words, (1, w.lens_at))
        || !has_word(places, words, (-1, ends)) || !has_word(places, words, (1, w.starts_at)) {
        return None;
    }
    let mut i: usize = 0;
    while i < words.len()
        decreases words@.len() - i,
    {
        if words[i].0 == -1 {
            if let Some(at) = table_of(places, &words[i].1) {
                if at != ends {
                    return Some(LensBeforePlan { at, kind: words[i].1.kind, requests: w.requests });
                }
            }
        }
        i += 1;
    }
    None
}

/// Appends to `out` the tables that `facts` name, each once. `facts` are those that one of the
/// plan's copies leaves. `places`: where the words of the block are found.
pub(super) fn find_lens_before(
    facts: &[AssertData],
    places: FactPlaces<'_>,
    cells: &[CellsWritePlan],
    out: &mut Vec<LensBeforePlan>,
) {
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
            if let Some(x) = before_in(places, &facts[i], &cells[e]) {
                let mut k: usize = 0;
                while k < out.len() && out[k].at != x.at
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
            e += 1;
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
    use coral_plan_ir::data::{AffineData, LinearData, VarData, WordData};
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

    /// `constant` and the words are at least 0 for each request.
    fn fact(constant: i64, words: &[(i64, i64)]) -> AssertData {
        AssertData::AllHold {
            rank: 1,
            bounds: vec![],
            guards: vec![],
            conclusion: AffineData {
                linear: LinearData {
                    constant,
                    terms: vec![],
                    stride_terms: vec![],
                },
                words: words.iter().map(|(c, at)| (*c, word(*at))).collect(),
            },
        }
    }

    /// The starts are words 0 to 4 and the lengths words 5 to 8: a class of four requests.
    fn found(a: AssertData) -> Vec<(usize, u32)> {
        beside(a, &[])
    }

    /// The same, where `plugin` are the columns of a plugin's table.
    fn beside(a: AssertData, plugin: &[Column]) -> Vec<(usize, u32)> {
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
        let block = BlockSpan {
            buffer: BufferIx(7),
            start: 0,
            end: 100,
        };
        let mut out = vec![];
        let places = FactPlaces {
            spans: &[block],
            plugin,
        };
        find_lens_before(&[a], places, &[cells], &mut out);
        out.iter().map(|x| (x.at, x.requests)).collect()
    }

    /// The fact of a table at word 13. Said in another way, it names no table: then nothing fills
    /// the words, and the plan is refused.
    #[test]
    fn a_table_of_the_older_lengths_is_found_by_its_fact_alone() {
        let right = [(1, 5), (-1, 1), (1, 0), (-1, 13)];
        assert_eq!(found(fact(0, &right)), [(52, 4)]);
        assert_eq!(found(fact(1, &right)), []);
        assert_eq!(found(fact(0, &[(1, 5), (-1, 1), (1, 0), (1, 13)])), []);
        assert_eq!(found(fact(0, &[(1, 5), (-1, 0), (1, 1), (-1, 13)])), []);
        assert_eq!(found(fact(0, &[(1, 5), (-1, 13)])), []);
    }

    /// A plugin's word that says how many rows a request had has this very fact. Its table is not
    /// the engine's.
    #[test]
    fn a_plugins_table_of_the_older_lengths_is_its_own() {
        let right = || fact(0, &[(1, 5), (-1, 1), (1, 0), (-1, 13)]);
        let column = |at| Column {
            at,
            step: 4,
            n: 4,
            kind: WordKindData::I32,
        };
        assert_eq!(beside(right(), &[column(52)]), []);
        assert_eq!(beside(right(), &[column(36), column(68)]), [(52, 4)]);
    }
}
