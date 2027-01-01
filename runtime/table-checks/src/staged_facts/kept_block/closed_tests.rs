//! Tests of the columns of closed blocks: the words that a record writes, and the facts that a
//! contract states of them, asked of the finished block.
use super::super::owned_rows::OwnedStores;
use super::super::record_numbers::{NumberWord, NumbersPlan};
use super::super::record_states::UnitWordsByStore;
use super::super::record_write_runs::RunsWritePlan;
use super::super::record_writer::PlanBlockWriter;
use super::super::rows_most::counted;
use super::super::{decide, FactScratch, FactVerdict, StagedTable};
use super::kept::{BlockColumns, ReusedBlock};
use super::listed::ListedBatch;
use super::room::has_room;
use super::step_words::StepWord;
use super::writer::PluginTableWriter;
use crate::batch::{Batch, BatchEntry, OutputSteps};
use coral_plan_dataflow::with_writers::NoWriter;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData::I32;
use std::time::Instant;
use vstd::prelude::Ghost;

const NO_WRITER: Option<PluginTableWriter<NoWriter>> = None;
const BLOCK: BufferIx = BufferIx(5);
/// The two lengths of a block that a plan reads by.
const EACH: [u32; 2] = [4, 128];

/// The places of a plan for so many rows and requests, in words of 4 bytes: for each length of a
/// block the closed ones at each row, then those before the record, then the starts and lengths.
#[derive(Clone, Copy)]
struct Places {
    rows: usize,
    requests: usize,
}

impl Places {
    fn closed(self, k: usize) -> usize {
        k * self.rows
    }

    fn before(self, k: usize) -> usize {
        2 * self.rows + k * self.requests
    }

    fn starts(self) -> usize {
        2 * (self.rows + self.requests)
    }

    fn lens(self) -> usize {
        self.starts() + self.requests + 1
    }

    fn words(self) -> usize {
        self.lens() + self.requests
    }

    fn writer(self) -> PlanBlockWriter {
        let plan = |at: usize, words: usize, what| NumbersPlan {
            at: 4 * at,
            kind: I32,
            words: words as u32,
            what,
        };
        let of = |k| {
            [
                plan(
                    self.closed(k),
                    self.rows,
                    NumberWord::Step(StepWord::Closed(EACH[k])),
                ),
                plan(
                    self.before(k),
                    self.requests,
                    NumberWord::ClosedBefore(EACH[k]),
                ),
            ]
        };
        PlanBlockWriter {
            block_len: 4 * self.starts(),
            part_starts: vec![],
            cells_plans: vec![],
            picks_plan: None,
            feed_plan: None,
            aux_inputs_plan: None,
            groups_plan: vec![],
            numbers_plan: [of(0), of(1)].concat(),
            states_plan: vec![],
            beside_plan: vec![],
            runs_plan: RunsWritePlan {
                lists: vec![],
                tables: vec![],
            },
            leaves_plan: vec![],
            windows_plan: vec![],
            consts_plan: vec![],
        }
    }
}

/// Requests with so many steps before the record and so many in it.
type Requests<'a> = &'a [(usize, usize)];

/// The block that stays from record to record.
struct Host {
    at: Places,
    tables: BlockColumns,
    kept: ReusedBlock,
}

impl Host {
    fn of(rows: usize, requests: usize) -> Host {
        let at = Places { rows, requests };
        let tables = BlockColumns::open(&at.writer()).expect("the plan's tables");
        let kept = ReusedBlock::of(&tables, &NO_WRITER);
        Host { at, tables, kept }
    }

    /// Writes a record, and gives the words of the block, with the starts and lengths behind them.
    /// `None`: the record has no room.
    fn record(&mut self, requests: Requests<'_>) -> Option<Vec<i32>> {
        let entry = |(old, count): &(usize, usize)| BatchEntry {
            first: *old,
            count: *count,
            old: *old,
            gives: OutputSteps::none(),
            way: None,
            chain: Ghost::assume_new(),
        };
        let b = Batch {
            requests: requests.iter().map(entry).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        };
        let words = UnitWordsByStore::new();
        let batch = ListedBatch::of(
            &b,
            &[],
            &words,
            (None, &[]),
            &[],
            (&[], None),
            Ghost::assume_new(),
        );
        let owned = OwnedStores {
            pages: &[],
            units: 0,
        };
        let most = counted(&b.requests);
        let tables = &self.tables.tables;
        if !has_room(&batch, tables, tables.len(), &most, &owned) {
            return None;
        }
        self.kept.write_record(&self.tables, &NO_WRITER, &batch);
        let bytes = self.kept.bytes().chunks_exact(4);
        let mut all: Vec<i32> = bytes
            .map(|w| i32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let mut start = 0;
        for s in 0..=self.at.requests {
            all.push(start);
            start += requests.get(s).map_or(0, |(_, count)| *count as i32);
        }
        for s in 0..self.at.requests {
            all.push(
                requests
                    .get(s)
                    .map_or(0, |(old, count)| (old + count) as i32),
            );
        }
        assert_eq!(all.len(), self.at.words());
        Some(all)
    }
}

fn sum(constant: i64, terms: &[(i64, VarData)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

const T: VarData = VarData::Dim(0);

/// The facts that a contract states for blocks of `EACH[k]` positions. Parameter 0 counts the live
/// rows and parameter 1 the live requests.
fn facts(at: Places, k: usize) -> Vec<(&'static str, AssertData)> {
    let each = i64::from(EACH[k]);
    let word = |by: i64, index: LinearData| {
        (
            by,
            WordData {
                buffer: BLOCK,
                index,
                kind: I32,
            },
        )
    };
    let affine = |linear, words| AffineData { linear, words };
    let holds = |bounds: Vec<LinearData>, guards, conclusion| AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    };
    let live = |p| sum(0, &[(1, VarData::Param(ParamIx(p)))]);
    let dead = |many: usize, p| sum(many as i64, &[(-1, VarData::Param(ParamIx(p)))]);
    let behind = |from: usize, p| sum(from as i64, &[(1, T), (1, VarData::Param(ParamIx(p)))]);
    let of = |from: usize, d| sum(from as i64, &[(1, VarData::Dim(d))]);
    let (closed, before) = (at.closed(k), at.before(k));
    let (starts, lens) = (at.starts(), at.lens());
    // Row `t`, coordinate 0, is one of request `r`, coordinate 1.
    let own = || {
        vec![
            affine(sum(0, &[(1, T)]), vec![word(-1, of(starts, 1))]),
            affine(sum(-1, &[(-1, T)]), vec![word(1, of(starts + 1, 1))]),
        ]
    };
    let row = |sign: i64, l| {
        affine(
            l,
            vec![
                word(sign, of(lens, 1)),
                word(-sign, of(starts + 1, 1)),
                word(-sign * each, of(closed, 0)),
            ],
        )
    };
    let old = |sign: i64, constant| {
        affine(
            sum(constant, &[]),
            vec![
                word(sign, of(lens, 0)),
                word(-sign, of(starts + 1, 0)),
                word(sign, of(starts, 0)),
                word(-sign * each, of(before, 0)),
            ],
        )
    };
    let one = |by, index| affine(sum(0, &[]), vec![word(by, index)]);
    vec![
        (
            "closed_k is not below 0",
            holds(vec![live(0)], vec![], one(1, of(closed, 0))),
        ),
        (
            "no block counts before it is closed",
            holds(vec![live(0), live(1)], own(), row(1, sum(1, &[(1, T)]))),
        ),
        (
            "every closed block counts",
            holds(
                vec![live(0), live(1)],
                own(),
                row(-1, sum(each - 2, &[(-1, T)])),
            ),
        ),
        (
            "a row past the live ones has none",
            holds(vec![dead(at.rows, 0)], vec![], one(-1, behind(closed, 0))),
        ),
        (
            "before_k is not below 0",
            holds(vec![live(1)], vec![], one(1, of(before, 0))),
        ),
        (
            "no block counts that was not closed before the record",
            holds(vec![live(1)], vec![], old(1, 0)),
        ),
        (
            "every block closed before the record counts",
            holds(vec![live(1)], vec![], old(-1, each - 1)),
        ),
        (
            "a request past the live ones has none",
            holds(
                vec![dead(at.requests, 1)],
                vec![],
                one(-1, behind(before, 1)),
            ),
        ),
    ]
}

/// The first fact that the finished block does not meet.
fn broken(at: Places, words: &[i32], requests: Requests<'_>) -> Option<&'static str> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tables = [StagedTable {
        buffer: BLOCK,
        offset: 0,
        bytes: &bytes,
    }];
    let rows: usize = requests.iter().map(|(_, count)| count).sum();
    let params = [rows as i64, requests.len() as i64];
    let mut s = FactScratch::new();
    (0..EACH.len())
        .flat_map(|k| facts(at, k))
        .find(|(_, a)| {
            !matches!(
                decide(a, &[], &params, &tables, &mut s),
                Ok(FactVerdict::Decided)
            )
        })
        .map(|(what, _)| what)
}

/// **The example of the page:** request 0 has 103 old positions and 6 rows, request 1 is new with 3
/// rows. Row 0 stands at position 103 and ends block 25, row 4 at 107 ends block 26.
#[test]
fn the_words_are_the_blocks_closed_at_each_row_and_before_the_record() {
    let mut host = Host::of(10, 3);
    let all = [(103, 6), (0, 3)];
    let words = host.record(&all).expect("room");
    let at = host.at;
    let closed = |k: usize| &words[at.closed(k)..][..10];
    let before = |k: usize| &words[at.before(k)..][..3];
    assert_eq!(closed(0), [26, 26, 26, 26, 27, 27, 0, 0, 0, 0]);
    assert_eq!(before(0), [25, 0, 0]);
    assert_eq!((closed(1), before(1)), (&[0; 10][..], &[0; 3][..]));
    assert_eq!(broken(at, &words, &all), None);
    // Positions 126 to 129: the block of 128 closes at the second row.
    let words = host.record(&[(126, 4)]).expect("room");
    assert_eq!(
        words[at.closed(1)..][..10],
        [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        "and nothing of the longer record before is left"
    );
    assert_eq!(words[at.before(1)..][..3], [0, 0, 0]);
    assert_eq!(broken(at, &words, &[(126, 4)]), None);
}

/// Records of all kinds, one after the other in one block: each finished block meets every fact.
#[test]
fn every_finished_block_meets_the_contracts_facts() {
    let mut host = Host::of(40, 5);
    let mut seed = 7usize;
    let mut next = |below: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % below
    };
    for _ in 0..2000 {
        let many = 1 + next(5);
        let one = |next: &mut dyn FnMut(usize) -> usize| {
            let old = [next(9), 120 + next(20), 250 + next(9), next(100_000)][next(4)];
            (old, 1 + next(8))
        };
        let all: Vec<(usize, usize)> = (0..many).map(|_| one(&mut next)).collect();
        let words = host.record(&all).expect("room");
        assert_eq!(broken(host.at, &words, &all), None, "{all:?}");
    }
}

/// **Every wrong word is refused**, each by the fact that says otherwise.
#[test]
fn a_wrong_word_breaks_a_fact() {
    let mut host = Host::of(10, 3);
    let all = [(103, 6), (0, 3)];
    let right = host.record(&all).expect("room");
    let at = host.at;
    let wrong = |word: usize, by: i32| {
        let mut words = right.clone();
        words[word] += by;
        broken(at, &words, &all)
    };
    for k in 0..EACH.len() {
        let (closed, before) = (at.closed(k), at.before(k));
        let early = Some("no block counts before it is closed");
        for t in 0..9 {
            assert_eq!(wrong(closed + t, 1), early, "{k} {t}");
            assert!(wrong(closed + t, -1).is_some(), "{k} {t}");
        }
        assert_eq!(
            wrong(closed + 9, 1),
            Some("a row past the live ones has none")
        );
        for r in 0..2 {
            assert_eq!(
                wrong(before + r, 1),
                Some("no block counts that was not closed before the record")
            );
            assert!(wrong(before + r, -1).is_some());
        }
        assert_eq!(
            wrong(before + 2, 1),
            Some("a request past the live ones has none")
        );
    }
    // Row 4 ends block 26, and that it does is forgotten.
    assert_eq!(
        wrong(at.closed(0) + 4, -1),
        Some("every closed block counts")
    );
    assert_eq!(
        wrong(at.before(0), -1),
        Some("every block closed before the record counts")
    );
    // The word that belongs to the other length of a block, or to the other request.
    for (to, from) in [
        (at.before(1), at.before(0)),
        (at.before(0), at.before(0) + 1),
    ] {
        let mut words = right.clone();
        words[to] = words[from];
        assert!(broken(at, &words, &all).is_some());
    }
}

#[test]
fn a_record_without_room_is_refused() {
    let mut host = Host::of(8, 2);
    assert!(host.record(&[(0, 8)]).is_some());
    assert!(host.record(&[(0, 9)]).is_none(), "a row too many");
    assert!(
        host.record(&[(0, 1), (0, 1), (0, 1)]).is_none(),
        "a request too many"
    );
    let mut w = host.at.writer();
    w.numbers_plan[0].what = NumberWord::Step(StepWord::Closed(0));
    host.tables = BlockColumns::open(&w).expect("the plan's tables");
    assert!(host.record(&[(0, 1)]).is_none(), "blocks of no position");
}

/// What a full step costs: its columns written, and its facts asked of the finished block.
#[test]
fn a_full_step_costs_little() {
    let mut host = Host::of(2048, 64);
    let all: Vec<(usize, usize)> = (0..64).map(|s| (1000 * s + 77, 32)).collect();
    let start = Instant::now();
    let words = host.record(&all).expect("room");
    let written = start.elapsed();
    let start = Instant::now();
    assert_eq!(broken(host.at, &words, &all), None);
    println!(
        "2,048 rows of 64 requests: written in {written:?}, 16 facts asked in {:?}",
        start.elapsed()
    );
}
