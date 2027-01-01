//! **What a server asks of each block of a plan's tables** ([`asked`]): the facts that no law gives
//! (`ask_facts`), on the blocks of a run of records that the plan's own writer writes. The batches
//! are made here, each with its pages out of a store's own number of them; what the writer makes of
//! them, and what is asked, are the server's own functions. So a fact that an honest block breaks,
//! and would stop a server that runs, shows here.
//!
//! Only the columns that go by the batch and its pages are written. A fact about another column
//! would be told as broken.
use crate::written;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_plan_input_tables::column::Column;
use coral_plan_ir::data::{kind_width, DeploymentData};
use coral_plan_ir::plugin::codec::CodecList;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_runtime_requests::RowListsWire;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::kept_block::block::{BlockColumn, ColumnContent};
use coral_runtime_table_checks::staged_facts::kept_block::kept::{BlockColumns, ReusedBlock};
use coral_runtime_table_checks::staged_facts::kept_block::listed::ListedBatch;
use coral_runtime_table_checks::staged_facts::kept_block::room::has_room;
use coral_runtime_table_checks::staged_facts::kept_block::step_words::StepWord;
use coral_runtime_table_checks::staged_facts::kept_block::writer::PluginTableWriter;
use coral_runtime_table_checks::staged_facts::owned_rows::{OwnedPages, OwnedStores};
use coral_runtime_table_checks::staged_facts::record_check::{BatchPages, LentLists};
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::record_uploads::{BlockUploads, UploadFault};
use coral_runtime_table_checks::staged_facts::row_lists::{find_short_list, row_lists};
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
use coral_runtime_table_checks::staged_facts::FactCause;
use coral_runtime_table_checks::staged_facts::written::block::BlockProofFault;
use coral_runtime_table_checks::staged_facts::written::uploads::ask_facts;
use coral_server_scheduling_policy::active_requests::groups_needed;
use std::time::{Duration, Instant};
use vstd::prelude::Ghost;

const NO_WRITER: Option<PluginTableWriter<NoWriter>> = None;

/// Of each request of a record: its positions before it, and its rows in it.
type Requests = Vec<(usize, usize)>;

/// Numbers that are the same in every run.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }
}

/// The records that are played: the full ones of each shape, with and without positions before
/// them, and then `more` by the dice.
fn records(class: BatchBucketWire, more: usize) -> Vec<Requests> {
    let (most, rows) = (class.requests as usize, class.tokens as usize);
    let mut all = vec![];
    for old in [0, 1, 3, 4, 127, 128, 129, 900] {
        all.push(vec![(old, rows)]);
        all.push(vec![(old, 1); most]);
        all.push(vec![(old, rows / most); most]);
        // One long prompt among answers.
        let mut mixed = vec![(old, 1); most - 1];
        mixed.push((0, rows - (most - 1)));
        all.push(mixed);
    }
    let mut dice = Dice(11);
    for _ in 0..more {
        let (many, mut left) = (1 + dice.below(most), rows);
        let one = |s: usize| {
            // One row is kept for each request behind this one.
            let room = 1 + dice.below(left - (many - 1 - s));
            let count = 1 + dice.below(room);
            left -= count;
            let old = [dice.below(4), dice.below(300), dice.below(1500)];
            (old[dice.below(3)], count)
        };
        all.push((0..many).map(one).collect());
    }
    all
}

/// The records as the batcher deals them out to a plan with the lists `l`: a request whose rows
/// need more groups than are left gets a smaller piece, as [`keep_to_groups`] cuts it.
///
/// [`keep_to_groups`]: coral_server_scheduling_policy::active_requests
fn dealt(mut rows: Requests, l: Option<&RowListsWire>) -> Requests {
    let Some(l) = l else {
        return rows;
    };
    let mut left = l.groups;
    for (_, count) in &mut rows {
        if groups_needed(l, *count as u32) > left {
            *count = (left * l.rows).max(l.small).min(*count as u32) as usize;
        }
        left -= groups_needed(l, *count as u32);
    }
    rows
}

/// What the records of one plan said.
#[derive(Default, Debug)]
pub struct Said {
    /// The facts that are asked of each block.
    pub facts: usize,
    /// The records whose block was asked.
    pub asked: usize,
    /// The records that the stores have not the pages for.
    pub no_pages: usize,
    /// The records that the batcher deals out and a table has no room for, and of the first of
    /// them the tables.
    pub no_room: (usize, Option<String>),
    /// How long the facts of each block took.
    pub took: Vec<Duration>,
    /// Single words changed by one, and those of them that no fact refused.
    pub changed: (usize, Vec<String>),
    /// The first facts that an honest block breaks, in words.
    pub broken: Vec<String>,
}

/// Whether the column goes by the batch and its pages alone.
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

/// The block with word `k` of column `c` one larger.
fn one_more(b: &[u8], c: &Column, k: usize) -> Vec<u8> {
    let (at, width) = (c.at + k * c.step, kind_width(&c.kind) as usize);
    let mut next = b.to_vec();
    let mut word = [0; 8];
    word[..width].copy_from_slice(&next[at..][..width]);
    let more = u64::from_le_bytes(word).wrapping_add(1).to_le_bytes();
    next[at..][..width].copy_from_slice(&more[..width]);
    next
}

/// Plays records through the writer of plan `q` of size `class`, `pages` of each store.
///
/// # Errors
/// What refuses the plan before a block is written.
pub fn asked<L: SessionLibrary, C: CodecList>(
    d: &DeploymentData,
    q: usize,
    class: BatchBucketWire,
    pages: &[u32],
    more: usize,
) -> Result<Said, String> {
    let w = written::opened_whole::<L, C>(d, q)?;
    let plan = w.plan.map_err(|e| written::told(d, q, &e))?;
    let (writer, list) = (&w.writer, &w.list);
    let all = BlockColumns::open(writer).ok_or("a table that no column says")?;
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
    let uploads = BlockUploads {
        contracts: &d.contracts,
        list,
    };
    let owned: Vec<OwnedPages> = writer
        .cells_plans
        .iter()
        .zip(pages)
        .map(|(c, n)| OwnedPages {
            cells: c.cells,
            pages: *n,
            pages_may_leave: c.first_at.is_some(),
        })
        .collect();
    if owned.len() != writer.cells_plans.len() {
        return Err(format!("{} stores", writer.cells_plans.len()));
    }
    let mut said = Said {
        facts: plan.asked.len(),
        ..Said::default()
    };
    let numbers: Vec<u32> = (0..pages.iter().copied().max().unwrap_or(0)).collect();
    let mut kept = ReusedBlock::of(&columns, &NO_WRITER);
    let words = UnitWordsByStore::new();
    // A start refuses a plan with a list that a step of its own size can overfill, by both numbers.
    if let Some((places, needed)) = find_short_list(
        &writer.numbers_plan,
        class.tokens as u32,
        class.requests as u32,
    ) {
        said.broken.push(format!(
            "a list has {places} places, and a step can need {needed}"
        ));
    }
    let lists = row_lists(&writer.numbers_plan)?.map(|l| RowListsWire {
        groups: l.groups,
        rows: l.rows,
        small: l.small,
        small_requests: l.small_requests,
    });
    println!("LISTS of plan {q}: {lists:?}");
    for rows in records(class, more) {
        let rows = dealt(rows, lists.as_ref());
        let mut first = 1;
        let mut entry = |(old, count): &(usize, usize)| {
            first += count;
            BatchEntry {
                first: first - count,
                count: *count,
                old: *old,
                gives: OutputSteps::last(*count, true),
                way: None,
                chain: Ghost::assume_new(),
            }
        };
        let batch = Batch {
            requests: rows.iter().map(&mut entry).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        };
        let mut fits = true;
        let stores: Vec<BatchPages<'_>> = (0..)
            .zip(&writer.cells_plans)
            .zip(pages)
            .map(|((e, c), most)| {
                let back = writer.windows_plan.iter().find(|x| x.store == e);
                let cells = c.cells as usize;
                let first = |old: usize| {
                    back.map_or(0, |x| (old + 1).saturating_sub(x.back as usize) / cells)
                };
                let (mut lists, mut next) = (LentLists::new(), 0);
                for (old, count) in &rows {
                    let many = (old + count).div_ceil(cells) - first(*old);
                    // The pages of a store, one behind the other.
                    lists.push_list(numbers.get(next..next + many).unwrap_or(&[]));
                    next += many;
                }
                fits &= next <= *most as usize;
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
        let listed = ListedBatch::of(
            &batch,
            &stores,
            &words,
            (None, &[]),
            &[],
            (&[], None),
            Ghost::assume_new(),
        );
        let own = OwnedStores {
            pages: &owned,
            units: 0,
        };
        let tables = &columns.tables;
        if !fits {
            said.no_pages += 1;
            continue;
        }
        let room = |ts: &[BlockColumn]| has_room(&listed, ts, ts.len(), &most, &own);
        if !room(tables) {
            let lacks = tables.iter().filter(|t| !room(std::slice::from_ref(*t)));
            let lacks: Vec<_> = lacks
                .map(|t| format!("byte {}, {} words, {}", t.at.at, t.at.n, named(t.what)))
                .collect();
            said.no_room.0 += 1;
            said.no_room
                .1
                .get_or_insert_with(|| format!("{lacks:?} by {rows:?}"));
            continue;
        }
        kept.write_record(&columns, &NO_WRITER, &listed);
        let params = w
            .params
            .of(&InvocationKeys::Tokens(&batch), &most, 0, 0)
            .map_err(|e| format!("{rows:?}: {e:?}"))?;
        let ask = |b: &[u8]| ask_facts(b, &params, &uploads, &plan.asked);
        let from = Instant::now();
        let r = ask(kept.bytes());
        let took = from.elapsed();
        said.asked += 1;
        said.took.push(took);
        if let Err(e) = r {
            if said.broken.len() < 4 {
                let cause = format!("{:?}", e.cause);
                let fault = written::told(d, q, &BlockProofFault::Upload(e));
                said.broken.push(format!("{fault}, {cause}, by {rows:?}"));
            }
            continue;
        }
        // The first record of each shape: by which facts its time goes.
        if said.asked <= 4 {
            let mut each: Vec<(Duration, String)> = vec![];
            for one in &plan.asked {
                let time = |_| {
                    let from = Instant::now();
                    let r = ask_facts(kept.bytes(), &params, &uploads, std::slice::from_ref(one));
                    assert!(r.is_ok(), "as with the others");
                    from.elapsed()
                };
                let least = (0..5).map(time).min().unwrap_or_default();
                let fault = UploadFault {
                    unit: list[one.0].unit,
                    fact: one.1,
                    cause: FactCause::NotProved,
                };
                let what = written::told(d, q, &BlockProofFault::Upload(fault));
                each.push((least, what));
            }
            each.sort_unstable();
            let sum: Duration = each.iter().map(|x| x.0).sum();
            let rows: usize = rows.iter().map(|x| x.1).sum();
            let many = batch.requests.len();
            println!("FACTS of plan {q}, {rows} rows of {many} requests: {sum:?} in all");
            for (t, what) in each.iter().rev().take(8) {
                println!("FACTS of plan {q}: {t:?}, {what}");
            }
        }
        // **A word that says another number of blocks or rows is refused.** Word 0 is a live one
        // of every column of the first request or the first row; a list may have no entry. The
        // first position that a row reads has laws and is not asked.
        if said.asked % 8 == 1 {
            for t in tables {
                let by_numbers = matches!(
                    t.what,
                    ColumnContent::ClosedBefore(_)
                        | ColumnContent::ByStep(_)
                        | ColumnContent::Entries(..)
                ) && !matches!(t.what, ColumnContent::ByStep(StepWord::Low(_)));
                let none = kept.bytes()[t.at.at..][..4] == [255; 4];
                if !by_numbers || none {
                    continue;
                }
                said.changed.0 += 1;
                if ask(&one_more(kept.bytes(), &t.at, 0)).is_ok() {
                    said.changed.1.push(format!(
                        "byte {} of a column that has {}, by {} requests",
                        t.at.at,
                        named(t.what),
                        rows.len()
                    ));
                }
            }
        }
    }
    Ok(said)
}

/// What a column of numbers has, in words.
fn named(what: ColumnContent) -> String {
    match what {
        ColumnContent::ClosedBefore(k) => format!("the blocks of {k} closed before"),
        ColumnContent::ByStep(_) => "a word for each row".into(),
        ColumnContent::Slots(e, _) => format!("the cells of store {e}"),
        ColumnContent::Firsts(e) => format!("the first pages of store {e}"),
        ColumnContent::Listed(e, _) => format!("the listed pages of store {e}"),
        ColumnContent::Picks => "the picks".into(),
        ColumnContent::Entries(..) => "a list of rows".into(),
        _ => "something else".into(),
    }
}
