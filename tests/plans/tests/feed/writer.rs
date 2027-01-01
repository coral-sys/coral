//! The feed table on every serving plan that has one: the walk over what the plan reads asks for
//! both words of every row of the class, and the kept block has each word where the plans' builder
//! placed it, for each kind of record, one after the other in one block.
use super::{cpu, cut, mi210, tiny, verified, Llama, DeviceSetup};
use crate::numbers::most_of;
use crate::CLASSES;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::staged_facts::kept_block::block::ColumnContent;
use coral_runtime_table_checks::staged_facts::kept_block::kept::{BlockColumns, ReusedBlock};
use coral_runtime_table_checks::staged_facts::kept_block::listed::ListedBatch;
use coral_runtime_table_checks::staged_facts::kept_block::room::has_room;
use coral_runtime_table_checks::staged_facts::kept_block::writer::PluginTableWriter;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_runtime_table_checks::staged_facts::opened::open_plan;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::record_feed::{FeedAt, TokenFeed};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::owned_rows::OwnedStores;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::record_writer::{
    open_block_writer, FeedWritePlan, PlanBlockWriter, WriterFault,
};
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, PARAMS};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::BufferIx;
use coral_graph_ir::list;
use coral_plan_units::paged_read::TableAt;
use coral_plan_ir::plugin::library::formats;
use vstd::prelude::Ghost;

/// These plans have no kernel with tables of its own.
const NO_WRITER: Option<PluginTableWriter<NoWriter>> = None;

fn writer(
    d: &DeploymentData,
    q: usize,
    places: &InvocationPlaces,
) -> Result<PlanBlockWriter, WriterFault> {
    let fs =
        formats::<(), list![Bf16, F32, I32, I64, U32]>(d).expect("every codec row has a format");
    let facts = open_plan(
        &d.plans[q].entry,
        &d.reference_graph,
        &fs,
        Ghost::assume_new(),
    )
    .expect("entry facts");
    open_block_writer(d, q, places, &facts)
}

/// The feed table's columns of the plan with writer `w`, and the block with them that stays from
/// record to record.
struct Kept {
    columns: BlockColumns,
    block: ReusedBlock,
    f: FeedWritePlan,
}

impl Kept {
    fn of(w: &PlanBlockWriter) -> Result<Kept, &'static str> {
        let all = BlockColumns::open(w).ok_or("a table that no column says")?;
        let tables: Vec<_> = all
            .tables
            .into_iter()
            .filter(|t| matches!(t.what, ColumnContent::Feed(_)))
            .collect();
        if tables.len() != 2 {
            return Err("two columns");
        }
        let columns = BlockColumns {
            tables,
            len: all.len,
            late: None,
            own: Ghost::assume_new(),
            plugin: Ghost::assume_new(),
        };
        Ok(Kept {
            block: ReusedBlock::of(&columns, &NO_WRITER),
            columns,
            f: w.feed_plan.ok_or("a feed table")?,
        })
    }

    /// Writes the record of as many rows of one step as `ups` has. `false`: there is no room for
    /// it.
    fn write(&mut self, ups: &[Option<usize>], prev: &[usize]) -> bool {
        let row = |first: usize| BatchEntry {
            first,
            count: 1,
            old: 3,
            gives: OutputSteps::last(1, true),
            way: None,
            chain: Ghost::assume_new(),
        };
        let batch = Batch {
            requests: (0..ups.len()).map(row).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        };
        let words = UnitWordsByStore::new();
        let rows = ListedBatch::of(
            &batch,
            &[],
            &words,
            (Some(TokenFeed { ups, prev }), &[]),
            &[],
            (&[], None),
            Ghost::assume_new(),
        );
        let most = most_of(&batch);
        // The feed table alone: no store of pages or units.
        let none = OwnedStores {
            pages: &[],
            units: 0,
        };
        let room = has_room(
            &rows,
            &self.columns.tables,
            self.columns.tables.len(),
            &most,
            &none,
        );
        if room {
            self.block.write_record(&self.columns, &NO_WRITER, &rows);
        }
        room
    }

    /// Every row's `has` and `src`, for the entry of the kept outputs that each row takes, if any.
    /// Nothing of the record before stays.
    fn check(&mut self, what: &str, entry: &[Option<usize>]) {
        // Steps in no order, none twice.
        let prev: Vec<usize> = (0..32).map(|i| 1000 + 7 * i % 32).collect();
        let ups: Vec<Option<usize>> = entry.iter().map(|e| e.map(|i| prev[i])).collect();
        assert!(self.write(&ups, &prev), "{what}");
        let mut want = vec![0; self.columns.len];
        for (t, i) in entry
            .iter()
            .enumerate()
            .filter_map(|(t, e)| Some((t, (*e)?)))
        {
            want[self.f.has_at + 4 * t..][..4].copy_from_slice(&1i32.to_le_bytes());
            want[self.f.src_at + 4 * t..][..4].copy_from_slice(&(i as i32).to_le_bytes());
        }
        assert!(self.block.bytes() == want, "{what}");
    }
}

fn every_plan(m: &Llama, on: &DeviceSetup) -> Result<(), String> {
    let (_, d, plans) = verified(m, on)?;
    let (mut seen, mut two) = (0, 0);
    for (q, out) in plans.plans.iter().enumerate() {
        let PlanRole::Serving(class) = out.role else {
            continue;
        };
        seen += 1;
        let mut places = open_places(&d, q, &mut 0).map_err(|e| format!("plan {q}: {e:?}"))?;
        let at = |role: &str| {
            let of = |(_, h, _, _): &&(u64, Home, _, u64)| *h == Home::Shared(role.into());
            out.staged
                .iter()
                .find(of)
                .map(|(_, _, b, at)| (b.0, *at as usize))
                .ok_or(format!("plan {q}: no {role}"))
        };
        let ((buf, has), (other, src)) = (at("has")?, at("src")?);
        assert_eq!(buf, other);
        let rows = class.tokens as u32;
        let found = places
            .feed
            .ok_or(format!("plan {q}: no feed table is found"))?;
        assert_eq!(
            (found.has.buf, found.src.buf, found.tokens),
            (buf, buf, rows),
            "plan {q}"
        );
        assert_eq!(
            (found.has.at * 4, found.src.at * 4),
            (has as i64, src as i64),
            "plan {q}"
        );
        // The number of kept outputs is the parameter after the ones that every plan has.
        assert_eq!(found.prev, PARAMS.len() as u64, "plan {q}");
        let word = |byte: usize| TableAt {
            buf,
            at: byte as i64 / 4,
        };
        // The plan's own reads ask for both words of every row: with no table, with half of it, or
        // with one row less it is refused.
        let mut with = |has: usize, src: usize, rows: u32| {
            places.feed = Some(FeedAt {
                has: word(has),
                src: word(src),
                tokens: rows,
                ..found
            });
            writer(&d, q, &places)
        };
        let unwritten = |at: usize| {
            Some(WriterFault::Unwritten {
                buffer: BufferIx(buf),
                at,
            })
        };
        assert_eq!(
            with(has, has, rows).err(),
            unwritten(src),
            "plan {q}: `has` alone"
        );
        assert_eq!(
            with(src, src, rows).err(),
            unwritten(has),
            "plan {q}: `src` alone"
        );
        assert_eq!(
            with(has, src, rows - 1).err(),
            unwritten(has + 4 * (rows as usize - 1)),
            "plan {q}: a row less"
        );
        let w = with(has, src, rows).map_err(|e| format!("plan {q}: {e:?}"))?;
        places.feed = None;
        assert!(
            matches!(
                writer(&d, q, &places).err(),
                Some(WriterFault::Unwritten { .. })
            ),
            "plan {q}: no table"
        );

        let f = w.feed_plan.ok_or("a feed table")?;
        let part = w
            .part_starts
            .iter()
            .find(|p| p.0 .0 == buf)
            .ok_or("the rows' part")?
            .1;
        assert_eq!(
            (f.has_at, f.src_at, f.tokens),
            (part + has, part + src, rows)
        );
        let n = rows as usize;
        let mut kept = Kept::of(&w).map_err(|e| format!("plan {q}: {e}"))?;
        let each = |f: &dyn Fn(usize) -> Option<usize>, n: usize| (0..n).map(f).collect::<Vec<_>>();
        kept.check("every row fed", &each(&|t| Some(t * 5 % 32), n));
        kept.check("every row the host's", &vec![None; n]);
        kept.check("mixed", &each(&|t| (t % 3 == 1).then_some(t % 32), n));
        kept.check(
            "padded",
            &each(&|t| (t % 2 == 0).then_some(31 - t % 32), n / 2 + 1),
        );
        kept.check("the last entry", &[Some(31)]);
        if n > 1 {
            kept.check("one parent for two rows", &[Some(9), Some(9)]);
            two += 1;
        }
        // After a record without picks no entry is kept, and the host feeds every row. A step that
        // left none, or whose picks a later record has replaced, feeds no row.
        assert!(
            kept.write(&vec![None; n], &[]) && kept.block.bytes().iter().all(|b| *b == 0),
            "plan {q}: no picks before"
        );
        assert!(
            !kept.write(&[Some(1000)], &[]),
            "plan {q}: a step before that left none"
        );
        assert!(
            !kept.write(&[Some(1000)], &[1001, 1002]),
            "plan {q}: an older step"
        );
        assert!(
            !kept.write(&vec![None; n + 1], &[]),
            "plan {q}: a row more than the class has"
        );
    }
    assert_eq!(seen, on.classes.len());
    assert!(two > 0, "a class of more than one row");
    Ok(())
}

#[test]
fn the_tiny_plans_feed_tables_are_written() -> Result<(), String> {
    let on = DeviceSetup {
        kernels: cpu::catalog(),
        kind: (cpu::TARGET, cpu::TARGET),
        gpus: 1,
        classes: CLASSES.to_vec(),
        slots: super::SLOTS,
        kept: super::SLOTS * 8,
    };
    every_plan(&tiny()?, &on)
}

#[test]
fn the_llama_plans_feed_tables_are_written() -> Result<(), String> {
    every_plan(&cut(true)?, &mi210(1))
}
