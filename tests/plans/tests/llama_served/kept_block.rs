//! **The block that stays is, byte for byte, a new one with the words that `record_build` writes
//! out**, over all serving plans of Llama 3.1 8B each with its own [`ReusedBlock`]: records that
//! grow, shrink, take pieces of prompts, are paused and change the plan from one to the next.
use super::record_build::Words;
use crate::records::{
    back, key_parts, listed, most_of, table, value, Given, OwnRuns, PlanRecords, KNOWN, PLACE,
    SETTINGS, TABLE_ROWS, TOKEN,
};
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::kept_block::kept::{ReusedBlock, BlockColumns};
use coral_runtime_table_checks::staged_facts::kept_block::listed::ListedBatch;
use coral_runtime_table_checks::staged_facts::kept_block::room::has_room;
use coral_runtime_table_checks::staged_facts::kept_block::rows::{RequestInputWords, BatchSource};
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilder;
use coral_runtime_table_checks::staged_facts::kept_block::writer::PluginTableWriter;
use coral_plan_dataflow::block_table::NoTable;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_runtime_table_checks::staged_facts::kept_block::plugin_table::PluginBlockTable;
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
use coral_runtime_table_checks::staged_facts::owned_rows::{OwnedPages, OwnedStores};
use coral_runtime_table_checks::staged_facts::record_build::build_written_record;
use coral_runtime_table_checks::staged_facts::record_aux_inputs::TokenAuxiliaryInput;
use coral_runtime_table_checks::staged_facts::record_feed::TokenFeed;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_states::{RequestStateRead, UnitWordsByStore};
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUploads;
use coral_runtime_table_checks::staged_facts::written::rows_give::PageMarks;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::llama::{pages, plans};
use coral_spec::model::value::WordKindData;
use vstd::prelude::Ghost;

/// These plans have no kernel with tables of its own.
pub const NO_WRITER: Option<PluginTableWriter<NoWriter>> = None;

/// One row of a record.
pub struct Row {
    /// The steps that its request has.
    pub old: usize,
    /// The tokens of its steps in the record.
    pub words: Vec<u32>,
    /// Its pages.
    pub pages: Vec<u32>,
    /// Its last step gives a token.
    pub gives: bool,
    /// What its last step samples with.
    pub settings: [u32; 7],
}

/// The rows as the request slots give them, by numbers. `nodes`: which client input each leaf of
/// the plan is.
pub struct Rows<'a> {
    /// The rows.
    pub rows: &'a [Row],
    /// The client input of each leaf.
    pub nodes: &'a [u64],
}

impl BatchSource for Rows<'_> {
    fn feed(&self) -> Option<TokenFeed<'_>> {
        None
    }
    fn token_aux_inputs_exec(&self) -> &[TokenAuxiliaryInput] {
        &[]
    }
    fn store_count(&self) -> usize {
        1
    }
    fn lists_of_store(&self, _e: usize) -> usize {
        self.rows.len()
    }
    fn unit_store_count(&self) -> usize {
        0
    }
    fn gives_input(&self, x: usize, _picked: bool, j: usize, _k: WordKindData) -> bool {
        x < self.nodes.len() && j < if self.nodes[x] == SETTINGS { 7 } else { 1 }
    }
    fn values_between(
        &self,
        _x: usize,
        _picked: bool,
        _j: usize,
        _range: (i64, i64),
        _but_fed: bool,
    ) -> Result<(), Option<usize>> {
        Ok(())
    }
    fn request_count(&self) -> usize {
        self.rows.len()
    }
    fn steps(&self, s: usize) -> (usize, usize) {
        (self.rows[s].old, self.rows[s].words.len())
    }
    fn outputs(&self, s: usize) -> (usize, usize) {
        let r = &self.rows[s];
        if r.gives {
            (r.words.len() - 1, 1)
        } else {
            (0, 0)
        }
    }
    fn first_page(&self, _e: usize, _s: usize) -> u32 {
        0
    }
    fn place(&self, _e: usize, s: usize, cells: u32) -> (usize, u32) {
        let (old, cells) = (self.rows[s].old, cells as usize);
        (old / cells, u32::try_from(old % cells).expect("a cell"))
    }
    fn units(&self, _e: usize, s: usize) -> &[u32] {
        &self.rows[s].pages
    }
    fn reads_of(&self, _g: usize) -> &[RequestStateRead] {
        &[]
    }
    fn units_written_in(&self, _g: usize) -> &[usize] {
        &[]
    }
    fn way(&self, _s: usize) -> Option<usize> {
        None
    }
    fn request_cuts(&self, _g: usize) -> &[usize] {
        &[]
    }
    fn input_words(&self, x: usize, picked: bool, s: usize, _at: usize) -> RequestInputWords<'_> {
        let r = &self.rows[s];
        match self.nodes[x] {
            TOKEN => RequestInputWords::Words(&r.words),
            PLACE => RequestInputWords::Rise(
                u32::try_from(if picked {
                    r.old + r.words.len() - usize::from(r.gives)
                } else {
                    r.old
                })
                .expect("a place"),
            ),
            SETTINGS => RequestInputWords::Same(&r.settings),
            n => panic!("input {n}"),
        }
    }
}

/// Numbers that are the same in every run.
pub struct Dice(pub u64);
impl Dice {
    /// One under `n`.
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n.max(1)
    }
    fn word(&mut self, n: usize) -> u32 {
        u32::try_from(self.below(n)).expect("a word")
    }
}

/// A record of at most `most` rows and `steps` steps, some row of it with a step. `silent`: the
/// plan picks its rows, so it takes steps that give no token and rows that are paused.
pub fn record(
    d: &mut Dice,
    (most, steps, silent): (usize, usize, bool),
    page: usize,
    pool: usize,
) -> Vec<Row> {
    let n = 1 + d.below(most);
    let (mut left, mut unit) = (steps, d.below(pool / 2));
    (0..n)
        .map(|r| {
            let spare = left - (n - r - 1);
            let count = match d.below(8) {
                0 if silent && spare > 1 => 1 + d.below(spare.min(300)),
                1 if silent && r > 0 => 0,
                _ => 1,
            };
            left -= count;
            let old = d.below(200) + usize::from(count == 0);
            let held = (old + count).div_ceil(page) + d.below(8);
            let pages = (0..held)
                .map(|i| u32::try_from((unit + held - i) % pool).expect("a page"))
                .collect();
            unit += held + 1;
            // The third setting is over 0 and not over the bits of 1.0, the fourth not over them:
            // the plans' uploads state it.
            let one = 1f32.to_bits() as usize;
            let settings =
                std::array::from_fn(|i| if i == 2 { 1 + d.word(one) } else { d.word(one) });
            Row {
                old,
                words: (0..count).map(|_| d.word(128_000)).collect(),
                pages,
                gives: count > 0 && (!silent || d.below(4) > 0),
                settings,
            }
        })
        .collect()
}

/// The words of the record of `rows`, on pages of `cells` cells: `silent`, of a plan that picks its
/// rows.
fn words(rows: &[Row], cells: usize, silent: bool) -> Words {
    let mut w = Words {
        what: "a record",
        ..Words::default()
    };
    for r in rows {
        let (first, end) = (w.slots.len(), r.old + r.words.len());
        w.starts.push(i64::try_from(first).expect("a step"));
        w.lens.push(i64::try_from(end).expect("a length"));
        for (at, word) in (r.old..end).zip(&r.words) {
            w.slots
                .push(i64::from(r.pages[at / cells]) * cells as i64 + (at % cells) as i64);
            w.tokens.push(i64::from(*word));
            w.places.push(i64::try_from(at).expect("a place"));
        }
        if r.gives {
            w.picks
                .push(i64::try_from(first + r.words.len() - 1).expect("a step"));
            w.out_places.push(i64::try_from(end - 1).expect("a place"));
        }
        if r.gives || !silent {
            w.settings.extend(r.settings.map(i64::from));
        }
    }
    w
}

/// The batch of these rows and the values of its inputs, a list by step.
pub fn step_of(rows: &[Row]) -> (Batch, Vec<LeafValue>) {
    let (mut batch, mut values, mut first) = (
        Batch {
            requests: vec![],
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        },
        vec![],
        1,
    );
    for r in rows {
        let count = r.words.len();
        let gives = OutputSteps::last(count, r.gives);
        batch.requests.push(BatchEntry {
            first,
            count,
            old: r.old,
            gives,
            way: None,
            chain: Ghost::assume_new(),
        });
        for (i, w) in r.words.iter().enumerate() {
            values.push(value(first + i, TOKEN, vec![i64::from(*w)]));
            values.push(value(
                first + i,
                PLACE,
                vec![i64::try_from(r.old + i).expect("a place")],
            ));
            if i + 1 == count && r.gives {
                values.push(value(
                    first + i,
                    SETTINGS,
                    r.settings.iter().map(|x| i64::from(*x)).collect(),
                ));
            }
        }
        first += count;
    }
    (batch, values)
}

/// Writes the block `kept` for the step, by the lists that the step gives, and a record of its own
/// as the engine does: that one is `want`.
fn built(
    o: &PlanRecords<'_>,
    rows: &[Row],
    want: &[u8],
    (kept, columns): (&mut ReusedBlock, &BlockColumns),
    (side, marks): (&mut BlockBuilder<NoWriter, NoTable>, &mut PageMarks),
) {
    let (batch, values) = step_of(rows);
    let lists: Vec<_> = rows.iter().map(|r| r.pages.clone()).collect();
    let pages_of = listed(TABLE_ROWS, &lists);
    let stores = [pages_of];
    let inputs = &o.writer.leaves_plan;
    let runs = OwnRuns::of(&batch, inputs, &values);
    let lent = runs.lent();
    let words = UnitWordsByStore::new();
    let listed = ListedBatch::of(
        &batch,
        &stores,
        &words,
        (None, &[]),
        inputs,
        (&lent, None),
        Ghost::assume_new(),
    );
    let most = most_of(&batch);
    let store = OwnedPages {
        cells: o.places.cells[0].at.cells,
        pages: pages(1),
        pages_may_leave: false,
    };
    let owned = OwnedStores {
        pages: &[store],
        units: 0,
    };
    assert!(
        has_room(
            &listed,
            &columns.tables,
            columns.tables.len(),
            &most,
            &owned
        ),
        "plan {}: a step that the engine serves has no room",
        o.q
    );
    kept.write_record(columns, &NO_WRITER, &listed);
    let g = Given {
        pages: &stores[0],
        values: &values,
        fed: KNOWN,
        feed: None,
    };
    let keys = InvocationKeys::Tokens(&batch);
    let table_state = table(pages(1));
    // As the engine goes: asked by the numbers, written, and a checked record by proof.
    let made = o.within(o.ranges, &keys, &g, |rows| {
        build_written_record(rows, &o.writer, side, marks, o.q, &table_state)
    });
    let made = made.unwrap_or_else(|e| {
        panic!(
            "plan {}: a step that the engine serves is refused: {e:?}",
            o.q
        )
    });
    let (bytes, lent) = table_state.send_checked(made).0.into_block();
    assert!(bytes == want, "plan {}: the record's own block", o.q);
    // It comes back after the submission, and the next record is written over it.
    assert!(
        lent.is_some_and(|x| x.0 == o.q),
        "plan {}: the block is its plan's own",
        o.q
    );
    back(side, (bytes, lent));
}

#[test]
fn the_kept_block_is_a_new_one() {
    let p = plans(1).expect("the plans");
    let keys = key_parts(&p.deployment).expect("the keys");
    let (mut opened, mut tables, mut sides, mut marks) = (vec![], vec![], vec![], PageMarks::new());
    for (q, plan) in p.plans.iter().enumerate() {
        if let PlanRole::Serving(b) = &plan.role {
            let o =
                PlanRecords::open(&p.deployment, &keys, q, InvocationKind::Tokens).expect("a plan");
            tables.push(
                BlockColumns::open(&o.writer)
                    .unwrap_or_else(|| panic!("plan {q} has a table that no column says")),
            );
            let uploads = BlockUploads {
                contracts: o.contracts,
                list: &o.uploads,
            };
            let side = BlockBuilder::open(
                &o.writer,
                &o.places,
                &o.leaves,
                o.entry,
                (&o.params.names, o.params.base.len(), &[]),
                &o.at,
                (&uploads, None, None::<PluginBlockTable<NoTable>>),
            );
            sides.push(side.unwrap_or_else(|e| panic!("plan {q} is not written: {e:?}")));
            let nodes: Vec<u64> = o.writer.leaves_plan.iter().map(|l| l.node.base.0).collect();
            let room = (
                b.requests as usize,
                b.tokens as usize,
                o.writer.picks_plan.is_some(),
            );
            opened.push((o, nodes, room));
        }
    }
    let mut by_list: Vec<ReusedBlock> = tables
        .iter()
        .map(|t| ReusedBlock::of(t, &NO_WRITER))
        .collect();
    let mut kept: Vec<ReusedBlock> = tables
        .iter()
        .map(|t| ReusedBlock::of(t, &NO_WRITER))
        .collect();
    let (mut d, mut same, mut shorter, mut last) = (Dice(11), 0, 0, (usize::MAX, 0));
    for n in 0..400 {
        // Every second record stays on the plan of the last one.
        let i = if n % 2 == 1 {
            last.0
        } else {
            d.below(opened.len())
        };
        let (o, nodes, room) = &opened[i];
        let rows = record(
            &mut d,
            *room,
            o.places.cells[0].at.cells as usize,
            pages(1) as usize,
        );
        let used = kept[i].write_record(&tables[i], &NO_WRITER, &Rows { rows: &rows, nodes });
        let want =
            words(&rows, o.places.cells[0].at.cells as usize, room.2).block(p, o, room.0, room.1);
        built(
            o,
            &rows,
            &want,
            (&mut by_list[i], &tables[i]),
            (&mut sides[i], &mut marks),
        );
        assert!(
            by_list[i].bytes() == want,
            "record {n}, plan {}: by the step's lists",
            o.q
        );
        let at = kept[i].bytes().iter().zip(&want).position(|(a, b)| a != b);
        assert!(
            kept[i].bytes() == want,
            "record {n}, plan {}: byte {at:?} of {} and {}",
            o.q,
            kept[i].bytes().len(),
            want.len()
        );
        assert_eq!(
            (used.requests, used.steps),
            (rows.len(), rows.iter().map(|r| r.words.len()).sum())
        );
        same += usize::from(i == last.0);
        shorter += usize::from(i == last.0 && used.steps < last.1);
        last = (i, used.steps);
    }
    assert!(
        same >= 200 && shorter > 40,
        "{same} records on the last one's plan, {shorter} of them shorter"
    );
}
