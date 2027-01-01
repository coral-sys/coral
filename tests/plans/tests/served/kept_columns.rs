//! **The words of a step's block that go by positions are those of the older writers, byte for
//! byte, for every served target.** One writer makes the first positions of a window and the closed
//! blocks (`write_step_words`), and one makes the closed blocks before a record, of which the
//! requests' older lengths are the case of blocks of 1 (`write_closed_before`). Before that the
//! first positions and the older lengths had a writer each. These two are written out here as they
//! were ([`older`]), and the blocks of a run of records are the same with either, in every serving
//! plan. No served plan has another column of these two writers, or a list of rows, but those of a
//! target that is named for it ([`NEWER`]).
use crate::served_plans::{known, served, ServedPlans};
use crate::written;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_plan_input_tables::column::Column;
use coral_plan_ir::data::{kind_width, DeploymentData};
use coral_planner_lm::plan::PlanRole;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::kept_block::block::ColumnContent;
use coral_runtime_table_checks::staged_facts::kept_block::kept::{BlockColumns, ReusedBlock};
use coral_runtime_table_checks::staged_facts::kept_block::listed::ListedBatch;
use coral_runtime_table_checks::staged_facts::kept_block::room::has_room;
use coral_runtime_table_checks::staged_facts::kept_block::entries::EntryList;
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilderFault;
use coral_runtime_table_checks::staged_facts::kept_block::step_words::StepWord;
use coral_runtime_table_checks::staged_facts::kept_block::writer::PluginTableWriter;
use coral_runtime_table_checks::staged_facts::owned_rows::{OwnedPages, OwnedStores};
use coral_runtime_table_checks::staged_facts::record_check::{BatchPages, LentLists};
use coral_runtime_table_checks::staged_facts::record_numbers::{NumberWord, NumbersPlan};
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_runtime_table_checks::staged_facts::row_lists::row_lists;
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
use coral_plan_ir::plugin::codec::CodecList;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_test_plans::libraries::{Fp8Codecs, Fp8Library, LmCodecs, LmLibrary, V4Codecs, V4Library};
use coral_spec::model::value::WordKindData::I32;
use vstd::prelude::Ghost;

const NO_WRITER: Option<PluginTableWriter<NoWriter>> = None;
/// The targets whose blocks have columns that no older writer made, as they are meant to:
/// DeepSeek-V4's on the mesh has the counts of closed blocks, a window's old rows and the lists of
/// a step's rows. What its writers leave is asked by the contracts' own facts
/// (`v4_eight_steps.rs`).
const NEWER: [&str; 1] = ["tpu-deepseek4"];
/// The records of each plan.
const RECORDS: usize = 40;

/// The two writers as they were before, `write_lows` and `write_lens_before`.
mod older {
    use super::{kind_width, Column};

    /// Word `k` of the column is `v`.
    fn put(b: &mut [u8], c: &Column, k: usize, v: i64) {
        let width = kind_width(&c.kind) as usize;
        b[c.at + k * c.step..][..width].copy_from_slice(&v.to_le_bytes()[..width]);
    }

    /// The first position that each step reads, `back` positions with its own. The last record had
    /// `was` steps.
    pub fn lows(b: &mut [u8], c: &Column, requests: &[(usize, usize)], back: u32, was: usize) {
        let mut at = 0;
        for (first, count) in requests {
            for i in 0..*count {
                let next = (first + i + 1) as i64;
                let low = if next <= i64::from(back) {
                    0
                } else {
                    next - i64::from(back)
                };
                put(b, c, at + i, low);
            }
            at += count;
        }
        (at..was).for_each(|k| put(b, c, k, 0));
    }

    /// How many steps each request had before the record. The last one had `was` requests.
    pub fn lens_before(b: &mut [u8], c: &Column, requests: &[(usize, usize)], was: usize) {
        for (s, (before, _)) in requests.iter().enumerate() {
            put(b, c, s, *before as i64);
        }
        (requests.len()..was).for_each(|k| put(b, c, k, 0));
    }
}

/// Numbers that are the same in every run.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.0 >> 33) as usize % n
    }
}

/// What a plan's columns say of its older ones.
#[derive(Default, Clone, Copy)]
struct Seen {
    plans: usize,
    windows: usize,
    lengths: usize,
    records: usize,
    /// The facts that no law gives, over all plans: a server evaluates each on every block.
    facts: usize,
    /// The plans that the call of a start opened (`BlockBuilder::open`).
    opened: usize,
}

/// Whether the column goes by the batch and its pages alone. Any other one keeps its writer.
fn by_batch(what: ColumnContent) -> bool {
    matches!(
        what,
        ColumnContent::Starts
            | ColumnContent::Lens
            | ColumnContent::ClosedBefore(_)
            | ColumnContent::Firsts(_)
            | ColumnContent::Slots(..)
            | ColumnContent::Picks
            | ColumnContent::Listed(..)
            | ColumnContent::ByStep(_)
            | ColumnContent::Entries(..)
            | ColumnContent::Word(_)
    )
}

/// A record that a plan of size `class` has room for: of each request its steps before the record
/// and in it.
fn requests(dice: &mut Dice, class: BatchBucketWire) -> Vec<(usize, usize)> {
    let (most, mut left) = (class.requests as usize, class.tokens as usize);
    let many = 1 + dice.below(most.min(left));
    (0..many)
        .map(|s| {
            // One step is kept for each request behind this one.
            let room = left - (many - 1 - s);
            let most = 1 + dice.below(room);
            let count = 1 + dice.below(most);
            left -= count;
            let old = [
                dice.below(4),
                dice.below(300),
                1000 + dice.below(5000),
                dice.below(100_000),
            ];
            (old[dice.below(4)], count)
        })
        .collect()
}

/// The first byte at which the blocks of a run of records differ, with the writers of today and
/// with the older two. `wrong`: the older ones are one position off.
fn differ(
    w: &PlanBlockWriter,
    class: BatchBucketWire,
    wrong: bool,
    seen: &mut Seen,
) -> Result<Option<String>, String> {
    let all = BlockColumns::open(w).ok_or("a table that no column says")?;
    let columns = BlockColumns {
        tables: all
            .tables
            .into_iter()
            .filter(|t| by_batch(t.what))
            .collect(),
        len: all.len,
        late: None,
        own: Ghost::assume_new(),
    };
    let mut kept = ReusedBlock::of(&columns, &NO_WRITER);
    let mut old = kept.bytes().to_vec();
    let (mut dice, words, mut was) = (Dice(11), UnitWordsByStore::new(), (0, 0));
    let owned: Vec<OwnedPages> = w
        .cells_plans
        .iter()
        .map(|c| OwnedPages {
            cells: c.cells,
            pages: 1 << 20,
            pages_may_leave: c.first_at.is_some(),
        })
        .collect();
    let list: Vec<u32> = (0..100_000).map(|k| 1 + k * 7 % 999_983).collect();
    for record in 0..RECORDS {
        let rows = requests(&mut dice, class);
        let entry = |(old, count): &(usize, usize)| BatchEntry {
            first: *old,
            count: *count,
            old: *old,
            gives: OutputSteps::last(*count, true),
            way: None,
            chain: Ghost::assume_new(),
        };
        let batch = Batch {
            requests: rows.iter().map(entry).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        };
        let pages: Vec<BatchPages<'_>> = w
            .cells_plans
            .iter()
            .enumerate()
            .map(|(e, c)| {
                let back = w.windows_plan.iter().find(|x| x.store == e);
                let cells = c.cells as usize;
                let first = |old: usize| {
                    back.map_or(0, |x| (old + 1).saturating_sub(x.back as usize) / cells)
                };
                let mut lists = LentLists::new();
                for (s, (old, count)) in rows.iter().enumerate() {
                    let many = (old + count).div_ceil(cells) - first(*old);
                    lists.push_list(&list[s..s + many]);
                }
                let mut p = BatchPages::whole(lists);
                p.first = rows.iter().map(|(old, _)| first(*old) as u32).collect();
                p
            })
            .collect();
        let mut most = BatchNumbers {
            requests: rows.len(),
            ..BatchNumbers::none()
        };
        batch
            .requests
            .iter()
            .for_each(|r| most.add(r, Ghost::assume_new()));
        let batch = ListedBatch::of(
            &batch,
            &pages,
            &words,
            (None, &[]),
            &[],
            (&[], None),
            Ghost::assume_new(),
        );
        let stores = OwnedStores {
            pages: &owned,
            units: 0,
        };
        let tables = &columns.tables;
        if !has_room(&batch, tables, tables.len(), &most, &stores) {
            return Err(format!(
                "record {record} of {class:?} has no room: {rows:?}"
            ));
        }
        kept.write_record(&columns, &NO_WRITER, &batch);
        // The older block: the two older writers over what they left, and every other byte.
        let off = i64::from(wrong);
        let rows: Vec<(usize, usize)> = rows
            .iter()
            .map(|(old, count)| (old + off as usize, *count))
            .collect();
        let mut next = kept.bytes().to_vec();
        for t in tables {
            let (c, width) = (&t.at, kind_width(&t.at.kind) as usize);
            let restore = |next: &mut [u8]| {
                for k in 0..c.n {
                    let at = c.at + k * c.step;
                    next[at..][..width].copy_from_slice(&old[at..][..width]);
                }
            };
            match t.what {
                ColumnContent::ByStep(StepWord::Low(back)) => {
                    restore(&mut next);
                    older::lows(&mut next, c, &rows, back, was.1);
                }
                ColumnContent::ClosedBefore(1) => {
                    restore(&mut next);
                    older::lens_before(&mut next, c, &rows, was.0);
                }
                ColumnContent::ClosedBefore(_)
                | ColumnContent::ByStep(_)
                | ColumnContent::Entries(..) => {
                    return Err("a served plan has a column that no older writer made".into());
                }
                _ => {}
            }
        }
        if let Some(at) = (0..next.len()).find(|k| next[*k] != kept.bytes()[*k]) {
            return Ok(Some(format!(
                "record {record}, byte {at} of {}",
                next.len()
            )));
        }
        old = next;
        was = (rows.len(), rows.iter().map(|(_, count)| count).sum());
        seen.records += 1;
    }
    let count = |of: fn(&ColumnContent) -> bool| columns.tables.iter().any(|t| of(&t.what));
    seen.plans += 1;
    seen.windows += usize::from(count(|w| matches!(w, ColumnContent::ByStep(_))));
    seen.lengths += usize::from(count(|w| matches!(w, ColumnContent::ClosedBefore(_))));
    Ok(None)
}

/// Asks it of every serving plan of `p`, for a server with library `L`.
fn asked<L: SessionLibrary, C: CodecList>(p: &ServedPlans) -> Result<Seen, String> {
    let d: &DeploymentData = &p.deployment;
    let (all, mut seen) = (written::of_all_plans::<L>(d)?, Seen::default());
    for (q, plan) in p.built.plans.iter().enumerate() {
        let PlanRole::Serving(class) = plan.role else {
            continue;
        };
        let w = written::writer_with::<L, C>(d, q, &all)?;
        seen.facts += written::asked_by::<L, C>(d, q)?;
        // A served server starts: the very call that could refuse the plan takes it.
        written::side_with::<L, C>(d, q, &all, |_| ())?
            .map_err(|e| format!("plan {q}, {class:?} does not open: {e:?}"))?;
        seen.opened += 1;
        // So the batcher cuts no batch of it, and its steps are those that the policy deals out.
        let lists = row_lists(&w.numbers_plan)?;
        if lists.is_some() {
            return Err(format!("plan {q}, {class:?} has lists of rows: {lists:?}"));
        }
        if let Some(at) = differ(&w, class, false, &mut seen)? {
            return Err(format!("plan {q}, {class:?}: {at}"));
        }
        // A step off, and the first record with such a column shows it.
        let mut none = Seen::default();
        let named = !w.windows_plan.is_empty() || !w.numbers_plan.is_empty();
        let off = differ(&w, class, true, &mut none)?;
        if named != off.is_some() {
            return Err(format!("plan {q}, {class:?}: one position off: {off:?}"));
        }
    }
    Ok(seen)
}

#[test]
fn every_served_targets_blocks_are_those_of_the_older_writers() -> Result<(), String> {
    // Those that are listed for another card, and all of the H100, listed or not.
    let mut all = served(|t| !t.name.starts_with("h100"))?;
    all.extend(known("h100")?);
    let one = |p: &ServedPlans| match p.target.name {
        n if n.contains("fp8") => asked::<Fp8Library, Fp8Codecs>(p),
        n if n.contains("deepseek4") || n.contains("v4") => asked::<V4Library, V4Codecs>(p),
        _ => asked::<LmLibrary, LmCodecs>(p),
    };
    let said: Vec<(String, Result<Seen, String>)> = std::thread::scope(|s| {
        let threads: Vec<_> = all
            .iter()
            .map(|p| s.spawn(|| (p.name(), one(p.as_ref()))))
            .collect();
        threads
            .into_iter()
            .map(|t| {
                t.join()
                    .unwrap_or_else(|_| ("?".into(), Err("a panic".into())))
            })
            .collect()
    });
    let mut wrong = vec![];
    let mut sum = Seen::default();
    for (name, r) in &said {
        // One of these that had no such column would stand in the list for nothing.
        if NEWER.iter().any(|n| name.split(' ').next() == Some(n)) {
            let why = r.as_ref().err();
            let newer =
                |e: &String| e.contains("no older writer made") || e.contains("lists of rows");
            assert!(why.is_some_and(newer), "{name}: {why:?}");
            continue;
        }
        match r {
            Ok(x) => {
                println!(
                    "{name}: {} plans, {} with a window, {} with older lengths, {} records the same, \
                     {} facts evaluated on each block",
                    x.plans, x.windows, x.lengths, x.records, x.facts
                );
                assert!(x.plans > 0, "{name}: no plan");
                assert_eq!(x.opened, x.plans, "{name}: plans that a start opens");
                sum.opened += x.opened;
                sum.windows += x.windows;
                sum.lengths += x.lengths;
            }
            Err(e) => wrong.push(format!("{name}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(said.len() >= 17, "{} targets", said.len());
    assert!(sum.windows > 0, "no target reads through a window");
    println!("{} plans opened as a start opens them", sum.opened);
    Ok(())
}

/// The same call refuses a plan whose list a step can overfill by the plan's own sizes, and says
/// how many places there are and how many a step can need.
#[test]
fn a_start_refuses_a_plan_with_a_short_list() -> Result<(), String> {
    let p = &known("h100")?[0];
    let d: &DeploymentData = &p.deployment;
    let all = written::of_all_plans::<LmLibrary>(d)?;
    let mut plans = p.built.plans.iter();
    let q = plans.position(|o| matches!(o.role, PlanRole::Serving(_)));
    let q = q.ok_or("no serving plan")?;
    let mut rows = 0;
    let side = written::side_with::<LmLibrary, LmCodecs>(d, q, &all, |w| {
        rows = w.cells_plans[0].tokens;
        w.numbers_plan.push(NumbersPlan {
            at: 0,
            kind: I32,
            words: rows - 1,
            what: NumberWord::List(EntryList::Closing(1)),
        });
    })?;
    let why = side.map(|_| "opened").map_err(|e| format!("{e:?}"));
    let short = BlockBuilderFault::ShortList {
        places: rows - 1,
        needed: rows,
    };
    assert_eq!(why, Err(format!("{short:?}")));
    Ok(())
}
