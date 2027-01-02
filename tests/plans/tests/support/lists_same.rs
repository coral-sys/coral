//! **The lists of blocks in the block that stays are those of the kernels' rule, byte for byte**,
//! over the lists that a served plan has: 400 records one after the other in one block, against a
//! new block with the rule written out here (`by_rule`). And a record with more blocks than a list
//! has places for has no room. Test code, for the test of the served plans.
use crate::numbers::most_of;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::staged_facts::kept_block::block::ColumnContent;
use coral_runtime_table_checks::staged_facts::kept_block::kept::{BlockColumns, ReusedBlock};
use coral_runtime_table_checks::staged_facts::kept_block::listed::ListedBatch;
use coral_runtime_table_checks::staged_facts::kept_block::room::has_room;
use coral_runtime_table_checks::staged_facts::kept_block::writer::PluginTableWriter;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_runtime_table_checks::staged_facts::owned_rows::OwnedStores;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::record_write_runs::{ListWord, RunsWritePlan};
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_plan_ir::data::kind_width;
use vstd::prelude::Ghost;

/// These plans have no kernel with tables of its own.
const NO_WRITER: Option<PluginTableWriter<NoWriter>> = None;

/// A batch whose rows run so many steps.
fn batch(counts: &[usize]) -> Batch {
    let row = |&count: &usize| BatchEntry {
        first: 1,
        count,
        old: 7,
        gives: OutputSteps::last(count, count > 0),
        way: None,
        chain: Ghost::assume_new(),
    };
    Batch {
        requests: counts.iter().map(row).collect(),
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    }
}

/// A block of `len` bytes with the lists of `p` for runs of so many rows, as the kernels' side
/// states them: the first block of each run and their number, then the run and the number in it of
/// each block. `None`: a list has no place for some block.
fn by_rule(p: &RunsWritePlan, counts: &[usize], len: usize) -> Option<Vec<u8>> {
    let mut out = vec![0; len];
    for t in &p.tables {
        let l = &p.lists[t.list];
        let (mut first, mut blocks) = (vec![0i64], vec![]);
        for r in 0..l.runs as usize {
            let n = counts
                .get(r)
                .copied()
                .unwrap_or(0)
                .div_ceil(l.block as usize);
            blocks.extend((0..n).map(|b| (r as i64, b as i64)));
            first.push(blocks.len() as i64);
        }
        if blocks.len() > l.places as usize {
            return None;
        }
        let past = t.past + t.plus.map_or(0, |r| first[r as usize]);
        let words: Vec<i64> = match t.word {
            ListWord::Begins => first,
            ListWord::Run => blocks.iter().map(|b| b.0).collect(),
            ListWord::Block => blocks.iter().map(|b| b.1).collect(),
        };
        for k in 0..t.n as usize {
            let (w, width) = (
                words.get(k).copied().unwrap_or(past),
                kind_width(&t.kind) as usize,
            );
            out[t.at + k * t.step..][..width].copy_from_slice(&w.to_le_bytes()[..width]);
        }
    }
    Some(out)
}

/// Holds the lists of the plan's writer `w` in the block that stays against the rule's, over 400
/// records of at most `steps` steps. Gives how many records were written, how many had no room, and
/// how many had fewer blocks than the one before.
///
/// # Errors
/// The first record whose bytes differ, or that one of the two refuses alone.
pub fn same(w: &PlanBlockWriter, steps: usize) -> Result<(usize, usize, usize), String> {
    let all = BlockColumns::open(w).ok_or("a table that no column says")?;
    let tables: Vec<_> = all
        .tables
        .into_iter()
        .filter(|t| matches!(t.what, ColumnContent::List(..)))
        .collect();
    if tables.len() != w.runs_plan.tables.len() || tables.is_empty() {
        return Err(format!(
            "{} columns for {} tables",
            tables.len(),
            w.runs_plan.tables.len()
        ));
    }
    let columns = BlockColumns {
        tables,
        len: all.len,
        late: None,
        own: Ghost::assume_new(),
        plugin: Ghost::assume_new(),
    };
    let list = w.runs_plan.lists[0];
    let runs = list.runs as usize;
    let (mut kept, words) = (
        ReusedBlock::of(&columns, &NO_WRITER),
        UnitWordsByStore::new(),
    );
    let (mut seed, mut done, mut full, mut shorter, mut last) = (11u64, 0, 0, 0, 0);
    let mut below = |n: usize| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % n.max(1)
    };
    for n in 0..400 {
        // One record in five has up to three times the steps that the list has places for: some of
        // them do not fit.
        let mut left = if n % 5 == 4 {
            3 * list.block as usize * list.places as usize
        } else {
            steps
        };
        let mut counts = vec![];
        for _ in 0..1 + below(runs) {
            let count = match below(4) {
                0 => below(left / 2 + 1),
                1 => 0,
                _ => 1.min(left),
            };
            left -= count;
            counts.push(count);
        }
        let of = batch(&counts);
        let batch = ListedBatch::of(
            &of,
            &[],
            &words,
            (None, &[]),
            &[],
            (&[], None),
            Ghost::assume_new(),
        );
        let want = by_rule(&w.runs_plan, &counts, columns.len);
        let most = most_of(&of);
        let none = OwnedStores {
            pages: &[],
            units: 0,
        };
        if has_room(&batch, &columns.tables, columns.tables.len(), &most, &none) != want.is_some() {
            return Err(format!(
                "record {n}: by the rule {}: {counts:?}",
                if want.is_some() {
                    "it has room"
                } else {
                    "it has none"
                }
            ));
        }
        let Some(want) = want else {
            full += 1;
            continue;
        };
        kept.write_record(&columns, &NO_WRITER, &batch);
        if let Some(at) = kept.bytes().iter().zip(&want).position(|(a, b)| a != b) {
            return Err(format!("record {n}: byte {at}: {counts:?}"));
        }
        let blocks = counts
            .iter()
            .map(|c| c.div_ceil(list.block as usize))
            .sum::<usize>();
        (done, shorter, last) = (done + 1, shorter + usize::from(blocks < last), blocks);
    }
    Ok((done, full, shorter))
}
