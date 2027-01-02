//! **A word of a plugin's table hangs on its own request alone**, in the block that is used again
//! from step to step: over the serving plans of Llama 3.1 8B, each with a table of two columns
//! behind the engine's. Each record is written over the one before, which had other requests, more
//! or fewer of them, and other lengths. Every word of the table is then what the table says for its
//! token, and the engine's own tables are as without it.
use super::kept_block::{record, Dice, Row, Rows, NO_WRITER};
use crate::records::{key_parts, PlanRecords};
use coral_plan_dataflow::block_table::{BlockTable, OwnSteps, TablePlan};
use coral_plan_input_tables::column::Column;
use coral_planner_lm::plan::PlanRole;
use coral_runtime_table_checks::staged_facts::kept_block::kept::{BlockColumns, ReusedBlock};
use coral_runtime_table_checks::staged_facts::kept_block::plugin_table::PluginBlockTable;
use coral_spec::model::value::WordKindData;
use coral_test_plans::llama::{pages, plans};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use std::collections::BTreeMap;
use vstd::prelude::Ghost;

/// The rows of a page, for the first column.
const PAGE: usize = 4;
/// The word where no token runs.
const NOBODY: i64 = -1;

/// The first column, 32-bit words: how many pages hold the rows that the token sees. The second,
/// 64-bit words: all that a word may hang on.
struct TwoColumns([Column; 2]);

/// What the table says of token `j` of a request with the steps `own`.
fn said(own: OwnSteps, j: usize) -> [i64; 2] {
    let n = |x: usize| i64::try_from(x).expect("a number");
    [
        n((own.before + j + 1).div_ceil(PAGE)),
        n(own.before) << 32 | n(own.count) << 16 | n(j),
    ]
}

impl BlockTable for TwoColumns {
    fn find(_: &TablePlan<'_>) -> Result<Option<Self>, &'static str> {
        Ok(None)
    }

    fn list_columns(&self) -> Vec<Column> {
        self.0.to_vec()
    }

    fn give_token_word(&self, k: usize, own: OwnSteps, j: usize) -> i64 {
        said(own, j)[k]
    }

    fn give_empty_word(&self, _: usize) -> i64 {
        NOBODY
    }
}

/// The words of the two columns in the block `b`.
fn words_in(b: &[u8], t: &TwoColumns) -> Vec<[i64; 2]> {
    let at = |c: &Column, i: usize| c.at + i * c.step;
    (0..t.0[0].n)
        .map(|i| {
            let (x, y) = (at(&t.0[0], i), at(&t.0[1], i));
            [
                i64::from(i32::from_le_bytes(b[x..x + 4].try_into().expect("4"))),
                i64::from_le_bytes(b[y..y + 8].try_into().expect("8")),
            ]
        })
        .collect()
}

/// A plan's block with the table behind the engine's tables, and one without.
struct Both {
    table: PluginBlockTable<TwoColumns>,
    with: (BlockColumns, ReusedBlock),
    without: (BlockColumns, ReusedBlock),
}

impl Both {
    fn of(o: &PlanRecords<'_>, tokens: usize) -> Both {
        let columns = || BlockColumns::open(&o.writer).expect("the engine's tables");
        let without = columns();
        let mut with = columns();
        let first = with.len.next_multiple_of(8);
        let second = (first + 4 * tokens).next_multiple_of(8);
        let column = |at, kind, step| Column {
            at,
            step,
            n: tokens,
            kind,
        };
        let table = TwoColumns([
            column(first, WordKindData::I32, 4),
            column(second, WordKindData::I64, 8),
        ]);
        with.len = second + 8 * tokens;
        let table = PluginBlockTable::of(table, Ghost::assume_new());
        assert!(table.is_beside(&with.tables, with.len));
        let block = |c: &BlockColumns| ReusedBlock::of(c, &NO_WRITER);
        let (a, b) = (block(&with), block(&without));
        Both {
            table,
            with: (with, a),
            without: (without, b),
        }
    }

    /// Writes the record of `rows` over the last one. The table's words, one for each of its rows.
    fn write(&mut self, rows: &[Row], nodes: &[u64]) -> Vec<[i64; 2]> {
        let batch = Rows { rows, nodes };
        let (columns, block) = &mut self.with;
        block.write_table(columns, &self.table, &batch);
        block.write_record(columns, &NO_WRITER, &batch);
        let (columns, plain) = &mut self.without;
        plain.write_record(columns, &NO_WRITER, &batch);
        assert!(
            block.bytes()[..columns.len] == *plain.bytes(),
            "the engine's tables are as without the plugin's"
        );
        words_in(block.bytes(), &self.table.table)
    }
}

/// Each batch token of `rows`: its request's steps, and its place.
fn tokens_of(rows: &[Row]) -> Vec<(OwnSteps, usize)> {
    let own = |r: &Row| OwnSteps {
        before: r.old,
        count: r.words.len(),
    };
    rows.iter()
        .flat_map(|r| (0..r.words.len()).map(move |j| (own(r), j)))
        .collect()
}

/// Calls `f` with each serving plan: its records, the client input of each of its leaves, and its
/// most requests and batch tokens. How many there are.
fn each_plan(mut f: impl FnMut(&PlanRecords<'_>, &[u64], (usize, usize))) -> usize {
    let p = plans(1).expect("the plans");
    let keys = key_parts(&p.deployment).expect("the keys");
    let mut seen = 0;
    for (q, plan) in p.plans.iter().enumerate() {
        let PlanRole::Serving(class) = &plan.role else {
            continue;
        };
        let o = PlanRecords::open(&p.deployment, &keys, q, InvocationKind::Tokens).expect("a plan");
        let nodes: Vec<u64> = o.writer.leaves_plan.iter().map(|l| l.node.base.0).collect();
        f(&o, &nodes, (class.requests as usize, class.tokens as usize));
        seen += 1;
    }
    seen
}

#[test]
fn a_word_hangs_on_its_own_request_alone() {
    let mut several = 0;
    let seen = each_plan(|o, nodes, (requests, tokens)| {
        let q = o.q;
        let mut both = Both::of(o, tokens);
        let mut dice = Dice(7 + q as u64);
        let cells = o.places.cells[0].at.cells as usize;
        let silent = o.writer.picks_plan.is_some();
        // What each token with these steps and this place got, in whatever record it ran.
        let mut got: BTreeMap<(usize, usize, usize), [i64; 2]> = BTreeMap::new();
        for _ in 0..40 {
            let room = (requests, tokens, silent);
            let rows = record(&mut dice, room, cells, pages(1) as usize);
            let words = both.write(&rows, nodes);
            let ran = tokens_of(&rows);
            several += usize::from(rows.len() > 1 && rows.iter().any(|r| r.words.len() > 1));
            for (word, (own, j)) in words.iter().zip(&ran) {
                assert_eq!(*word, said(*own, *j), "plan {q}: {own:?}, token {j}");
                let first = got.entry((own.before, own.count, *j)).or_insert(*word);
                assert_eq!(first, word, "the same token beside others, or after them");
            }
            // No word of an older record is left where no token runs.
            for (x, word) in words.iter().enumerate().skip(ran.len()) {
                assert_eq!(*word, [NOBODY; 2], "plan {q}: row {x}");
            }
        }
    });
    assert!(seen > 0, "no plan serves");
    assert!(several > 0, "no request ran several tokens beside another");
}

/// **One request that runs two tokens across the end of a page, beside another**: its second token
/// has another word than its first, each its own, wherever the request stands.
#[test]
fn two_tokens_of_a_request_beside_another_have_their_own_words() {
    let row = |old: usize, count: usize| Row {
        old,
        words: vec![5; count],
        pages: vec![1; 8],
        gives: true,
        settings: [1; 7],
    };
    let own = OwnSteps {
        before: 3,
        count: 2,
    };
    let want = [said(own, 0), said(own, 1)];
    assert_eq!((want[0][0], want[1][0]), (1, 2), "a page ends between them");
    let mut asked = 0;
    each_plan(|o, nodes, (requests, tokens)| {
        if requests < 2 || tokens < 4 {
            return;
        }
        let mut both = Both::of(o, tokens);
        for (others, first) in [(1, true), (2, true), (1, false), (2, false)] {
            for old in [0, 9, 30] {
                let (mine, other) = (row(own.before, own.count), row(old, others));
                let rows = if first { [mine, other] } else { [other, mine] };
                let words = both.write(&rows, nodes);
                let at = if first { 0 } else { others };
                assert_eq!(
                    words[at..at + 2],
                    want,
                    "beside {others} tokens from {old} on"
                );
                asked += 1;
            }
        }
    });
    assert!(asked > 0, "no plan takes two requests and four tokens");
}
