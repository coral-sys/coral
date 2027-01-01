//! Tests of the rows that a step picks out: the tables are found by the facts that DeepSeek-V4's
//! contracts state, written for a run of records, and asked of the finished block by those facts.
use super::super::owned_rows::OwnedStores;
use super::super::record_numbers::{find_numbers, NumberWord, NumbersPlan};
use super::super::record_states::UnitWordsByStore;
use super::super::record_window::{BlockSpan, WindowWritePlan};
use super::super::record_write_runs::RunsWritePlan;
use super::super::record_writer::{CellsWritePlan, PlanBlockWriter};
use super::super::row_lists::find_short_list;
use super::super::rows_most::counted;
use super::super::{decide, FactScratch, FactVerdict, StagedTable};
use super::entries::{count_entries, EntryList};
use super::kept::{BlockColumns, ReusedBlock};
use super::listed::ListedBatch;
use super::room::{has_room, list_without_room};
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
/// The positions of a window.
const BACK: u32 = 8;

/// The numbers of a step's size, and the first word of each table.
#[derive(Clone, Copy)]
struct Size {
    rows: i64,
    requests: i64,
    /// The positions of a block, and the most rows that end one.
    each: i64,
    closing: i64,
    /// The rows of a group, the most rows of a small request, the most groups, and the most small
    /// requests.
    group: i64,
    small: i64,
    groups: i64,
    singles: i64,
}

impl Size {
    /// The most that a step can have, whatever its requests are.
    fn of(rows: i64, requests: i64, each: i64, group: i64, small: i64) -> Size {
        Size {
            rows,
            requests,
            each,
            closing: rows.min(rows / each + requests),
            group,
            small,
            groups: rows / group + requests.min(rows / (small + 1)),
            singles: requests,
        }
    }

    fn closed(self) -> i64 {
        0
    }
    fn nth(self) -> i64 {
        self.rows
    }
    fn seat(self) -> i64 {
        2 * self.rows
    }
    /// The first position that a row reads through a window of [`BACK`], and how many of those
    /// positions were there before.
    fn low(self) -> i64 {
        3 * self.rows
    }
    fn had(self) -> i64 {
        4 * self.rows
    }
    /// The first row of each row's piece.
    fn front(self) -> i64 {
        5 * self.rows
    }
    fn which(self) -> i64 {
        6 * self.rows
    }
    fn start(self) -> i64 {
        self.which() + self.closing
    }
    fn single(self) -> i64 {
        self.start() + self.groups
    }
    /// The starts and the lengths, which the test lays there.
    fn starts(self) -> i64 {
        self.single() + self.singles
    }
    fn lens(self) -> i64 {
        self.starts() + self.requests + 1
    }
    fn words(self) -> i64 {
        self.lens() + self.requests
    }
}

/// A sum with a part for each coordinate and parameter, and words.
#[derive(Clone)]
struct Sum(LinearData, Vec<(i64, WordData)>);

fn number(constant: i64) -> Sum {
    let l = LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    };
    Sum(l, vec![])
}

fn dim(d: u64) -> Sum {
    let mut s = number(0);
    s.0.terms.push((1, VarData::Dim(d)));
    s
}

fn param(p: u64) -> Sum {
    let mut s = number(0);
    s.0.terms.push((1, VarData::Param(ParamIx(p))));
    s
}

/// The word at `index` of the table that begins at word `at`.
fn word(at: i64, index: &Sum) -> Sum {
    let mut index = index.0.clone();
    index.constant += at;
    Sum(
        number(0).0,
        vec![(
            1,
            WordData {
                buffer: BLOCK,
                index,
                kind: I32,
            },
        )],
    )
}

impl Sum {
    fn times(&self, k: i64) -> Sum {
        let mut s = self.clone();
        s.0.constant *= k;
        s.0.terms.iter_mut().for_each(|t| t.0 *= k);
        s.1.iter_mut().for_each(|w| w.0 *= k);
        s
    }

    fn plus(&self, o: &Sum) -> Sum {
        let mut s = self.clone();
        s.0.constant += o.0.constant;
        s.0.terms.extend(o.0.terms.iter().cloned());
        s.1.extend(o.1.iter().cloned());
        s
    }

    /// `self <= o`.
    fn at_most(&self, o: &Sum) -> AffineData {
        let Sum(linear, words) = o.plus(&self.times(-1));
        AffineData { linear, words }
    }
}

/// `then` holds at every point of `bounds` where `guards` do, one fact for each part of it.
fn all(bounds: &[Sum], guards: &[AffineData], then: &[AffineData]) -> Vec<AssertData> {
    let one = |conclusion: &AffineData| AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds: bounds.iter().map(|b| b.0.clone()).collect(),
        guards: guards.to_vec(),
        conclusion: conclusion.clone(),
    };
    then.iter().map(one).collect()
}

/// The contracts' facts, each with its number on the page.
fn facts(z: Size) -> Vec<(&'static str, Vec<AssertData>)> {
    let (n, s, one) = (param(0), param(1), number(1));
    let (t, r, k) = (dim(0), dim(1), dim(1));
    let starts = |i: &Sum| word(z.starts(), i);
    let next = |i: &Sum| word(z.starts() + 1, i);
    let own = [starts(&r).at_most(&t), t.plus(&one).at_most(&next(&r))];
    let place = word(z.lens(), &r)
        .plus(&next(&r).times(-1))
        .plus(&t)
        .plus(&one);
    let closed = word(z.closed(), &t).times(z.each);
    let same = |a: &Sum, b: &Sum| [a.at_most(b), b.at_most(a)];
    let guard = |a: &[AffineData], b: &[AffineData]| [a, b].concat();
    let (nth, seat) = (word(z.nth(), &t), word(z.seat(), &t));
    let (which, start) = (word(z.which(), &k), word(z.start(), &k));
    let single = word(z.single(), &k);
    let had = word(z.had(), &t);
    let front = word(z.front(), &t);
    let older = word(z.lens(), &r)
        .plus(&next(&r).times(-1))
        .plus(&starts(&r))
        .plus(&word(z.low(), &t).times(-1));
    let less = |a: &Sum, b: &Sum| a.plus(&one).at_most(b);
    let alone = z.groups;
    let (rows, every) = ([n.clone(), s.clone()], [number(z.rows)]);
    let by = |many: i64| [n.clone(), number(many)];
    let (at0, zero, below) = (dim(0), number(0), number(-1));
    let range = |at: i64, many: i64, end: &Sum| {
        let w = word(at, &at0);
        all(&[number(many)], &[], &[below.at_most(&w), less(&w, end)])
    };
    let (row, request) = (dim(0), dim(1));
    // The word of each row behind the step's last one is no more than `most`.
    let dead = |at: i64, most: &Sum| {
        let left = number(z.rows).plus(&n.times(-1));
        all(&[left], &[], &[word(at, &at0.plus(&n)).at_most(most)])
    };
    vec![
        (
            "closed, from above and from below",
            all(
                &rows,
                &own,
                &[
                    closed_below(&closed, &place),
                    less(&place, &closed.plus(&number(z.each))),
                ],
            ),
        ),
        ("closing 1", range(z.which(), z.closing, &n)),
        ("closing 2", {
            all(
                &every,
                &[],
                &[below.at_most(&nth), less(&nth, &number(z.closing))],
            )
        }),
        (
            "closing 3",
            all(
                &rows,
                &guard(&own, &[place.at_most(&closed)]),
                &[zero.at_most(&nth)],
            ),
        ),
        (
            "closing 4",
            all(&by(z.closing), &same(&k, &nth), &same(&which, &t)),
        ),
        (
            "closing 5",
            all(
                &rows,
                &guard(&own, &[zero.at_most(&nth)]),
                &[place.at_most(&closed)],
            ),
        ),
        (
            "closing 6",
            all(&by(z.closing), &same(&t, &which), &same(&k, &nth)),
        ),
        ("groups 1", range(z.start(), z.groups, &n)),
        ("groups 2", range(z.single(), z.singles, &n)),
        ("groups 3", {
            all(
                &every,
                &[],
                &[
                    below.at_most(&seat),
                    less(&seat, &number(z.groups + z.singles)),
                ],
            )
        }),
        (
            "groups 4",
            all(std::slice::from_ref(&n), &[], &[zero.at_most(&seat)]),
        ),
        (
            "groups 5",
            all(
                &by(z.groups),
                &same(&k, &seat),
                &[
                    zero.at_most(&start),
                    start.at_most(&t),
                    less(&t, &start.plus(&number(z.group))),
                ],
            ),
        ),
        (
            "groups 6",
            all(
                &by(z.singles),
                &same(&k.plus(&number(alone)), &seat),
                &[
                    zero.at_most(&single),
                    single.at_most(&t),
                    less(&t, &single.plus(&number(z.small))),
                ],
            ),
        ),
        ("groups 7", {
            let x = word(z.single(), &row);
            let first = starts(&request);
            all(
                &[number(z.singles), s.clone()],
                &[first.at_most(&x), less(&x, &next(&request))],
                &[
                    next(&request).at_most(&first.plus(&number(z.small))),
                    x.at_most(&first),
                ],
            )
        }),
        ("groups 8", {
            let (g, h) = (dim(0), dim(1));
            let at = |g: &Sum| word(z.start(), g);
            all(
                &[number(z.groups), number(z.groups)],
                &[less(&g, &h), zero.at_most(&at(&h))],
                &[zero.at_most(&at(&g)), less(&at(&g), &at(&h))],
            )
        }),
        ("groups 9", all(&rows, &own, &[starts(&r).at_most(&front)])),
        (
            "groups 10",
            all(&by(z.groups), &same(&k, &seat), &same(&start, &front)),
        ),
        (
            "groups 11",
            all(
                &by(z.singles),
                &same(&k.plus(&number(alone)), &seat),
                &same(&single, &front),
            ),
        ),
        ("groups 12", dead(z.seat(), &below)),
        (
            "had 1",
            all(&every, &[], &[zero.at_most(&word(z.had(), &t))]),
        ),
        ("had 2", all(&rows, &own, &[older.at_most(&had)])),
        (
            "had 3",
            all(
                &rows,
                &guard(&own, &[one.at_most(&had)]),
                &[had.at_most(&older)],
            ),
        ),
        ("had 4", dead(z.had(), &zero)),
    ]
}

/// `k * closed` is no more than the row's place.
fn closed_below(closed: &Sum, place: &Sum) -> AffineData {
    closed.at_most(place)
}

/// The tables that the facts name, in the order of their places.
fn found(z: Size, facts: &[AssertData]) -> Vec<NumbersPlan> {
    let at = |w: i64| 4 * w as usize;
    let cells = CellsWritePlan {
        starts_at: at(z.starts()),
        lens_at: at(z.lens()),
        slots_at: at(z.words()),
        kind: I32,
        slot_kind: I32,
        requests: z.requests as u32,
        tokens: z.rows as u32,
        cells: 256,
        first_at: None,
    };
    let block = BlockSpan {
        buffer: BLOCK,
        start: 0,
        end: at(z.words()),
    };
    let mut out = vec![];
    let window = WindowWritePlan {
        store: 0,
        listed: (0, I32),
        low: (at(z.low()), I32),
        back: BACK,
    };
    find_numbers(facts, &[block], &[cells], &[window], &mut out);
    out.sort_by_key(|x| x.at);
    out
}

fn all_facts(z: Size) -> Vec<AssertData> {
    facts(z).into_iter().flat_map(|(_, f)| f).collect()
}

/// The block that stays from record to record.
struct Host {
    z: Size,
    tables: BlockColumns,
    kept: ReusedBlock,
    /// The places of the list that had too few for the last record.
    full: Option<usize>,
}

impl Host {
    fn of(z: Size) -> Host {
        // The first positions are the window's own, which has its writer without these facts.
        let mut numbers = found(z, &all_facts(z));
        numbers.push(NumbersPlan {
            at: 4 * z.low() as usize,
            kind: I32,
            words: z.rows as u32,
            what: NumberWord::Step(StepWord::Low(BACK)),
        });
        let w = PlanBlockWriter {
            block_len: 4 * z.starts() as usize,
            part_starts: vec![],
            cells_plans: vec![],
            picks_plan: None,
            feed_plan: None,
            aux_inputs_plan: None,
            groups_plan: vec![],
            numbers_plan: numbers,
            states_plan: vec![],
            beside_plan: vec![],
            runs_plan: RunsWritePlan {
                lists: vec![],
                tables: vec![],
            },
            leaves_plan: vec![],
            windows_plan: vec![],
            consts_plan: vec![],
        };
        let tables = BlockColumns::open(&w).expect("the plan's tables");
        assert_eq!(tables.tables.len(), 9);
        let kept = ReusedBlock::of(&tables, &NO_WRITER);
        Host {
            z,
            tables,
            kept,
            full: None,
        }
    }

    /// Writes a record of requests with so many steps before it and so many in it, and gives the
    /// words, with the starts and lengths behind them. `None`: it has no room.
    fn record(&mut self, requests: &[(usize, usize)]) -> Option<Vec<i32>> {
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
        self.full = list_without_room(&batch, tables, &most, &owned);
        if !has_room(&batch, tables, tables.len(), &most, &owned) {
            assert!(self.full.is_some(), "a step without room names its list");
            return None;
        }
        assert_eq!(self.full, None);
        self.kept.write_record(&self.tables, &NO_WRITER, &batch);
        let bytes = self.kept.bytes().chunks_exact(4);
        let mut out: Vec<i32> = bytes
            .map(|w| i32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let mut start = 0;
        for s in 0..=self.z.requests as usize {
            out.push(start);
            start += requests.get(s).map_or(0, |(_, count)| *count as i32);
        }
        let len = |s: usize| {
            requests
                .get(s)
                .map_or(0, |(old, count)| (old + count) as i32)
        };
        out.extend((0..self.z.requests as usize).map(len));
        assert_eq!(out.len(), self.z.words() as usize);
        Some(out)
    }
}

/// The first of the facts that the finished block does not meet.
fn broken(z: Size, words: &[i32], requests: &[(usize, usize)]) -> Option<&'static str> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tables = [StagedTable {
        buffer: BLOCK,
        offset: 0,
        bytes: &bytes,
    }];
    let rows: usize = requests.iter().map(|(_, count)| count).sum();
    let params = [rows as i64, requests.len() as i64];
    let mut s = FactScratch::new();
    facts(z)
        .into_iter()
        .find(|(_, all)| {
            !all.iter().all(|a| {
                matches!(
                    decide(a, &[], &params, &tables, &mut s),
                    Ok(FactVerdict::Decided)
                )
            })
        })
        .map(|(what, _)| what)
}

fn table(words: &[i32], from: i64, many: i64) -> &[i32] {
    &words[from as usize..][..many as usize]
}

/// Blocks of 4 positions and groups of 4 rows, for 16 rows of 4 requests.
/// A request with one row is a small one.
fn small() -> Size {
    Size::of(16, 4, 4, 4, 1)
}

#[test]
fn the_tables_are_found_by_the_contracts_facts() {
    let z = small();
    let what = |x: &NumbersPlan| match x.what {
        NumberWord::Step(StepWord::Closed(k)) => ("closed", k, 0),
        NumberWord::Step(StepWord::Nth(k)) => ("nth", k, 0),
        NumberWord::Step(StepWord::Seat(b, 1, g)) => ("seat", b, g),
        NumberWord::Step(StepWord::Had(w)) => ("had", w, 0),
        NumberWord::Step(StepWord::Front(b, small)) => ("front", b, small),
        NumberWord::List(EntryList::Closing(k)) => ("which", k, 0),
        NumberWord::List(EntryList::Groups(b, small)) => ("group_start", b, small),
        NumberWord::List(EntryList::Small(small)) => ("single", small, 0),
        _ => ("another", 0, 0),
    };
    let said = |facts: &[AssertData]| -> Vec<_> {
        found(z, facts)
            .iter()
            .map(|x| (x.at as i64 / 4, i64::from(x.words), what(x)))
            .collect()
    };
    let want = [
        (z.closed(), z.rows, ("closed", 4, 0)),
        (z.nth(), z.rows, ("nth", 4, 0)),
        (z.seat(), z.rows, ("seat", 4, z.groups as u32)),
        (z.had(), z.rows, ("had", BACK, 0)),
        (z.front(), z.rows, ("front", 4, 1)),
        (z.which(), z.closing, ("which", 4, 0)),
        (z.start(), z.groups, ("group_start", 4, 1)),
        (z.single(), z.singles, ("single", 1, 0)),
    ];
    let mut all = all_facts(z);
    assert_eq!(said(&all), want);
    all.reverse();
    assert_eq!(said(&all), want, "in another order");
    // Without the fact that says which rows have a number, the list and the numbers have none.
    let less: Vec<AssertData> = facts(z)
        .into_iter()
        .filter(|(what, _)| *what != "closing 3")
        .flat_map(|(_, f)| f)
        .collect();
    assert!(!said(&less)
        .iter()
        .any(|x| ["nth", "which"].contains(&x.2 .0)));
}

/// Request 0 has 5 old positions and 6 rows, 1 is new with one row, 2 has 7 old ones and one row, 3
/// has 2 old ones and 5 rows. Position 7 of the first, 7 of the third and 3 of the last end blocks.
#[test]
fn the_words_are_the_rows_that_the_step_picks_out() {
    let mut host = Host::of(small());
    let z = host.z;
    let all = [(5, 6), (0, 1), (7, 1), (2, 5)];
    let words = host.record(&all).expect("room");
    assert_eq!(
        table(&words, z.which(), z.closing),
        [2, 7, 9, -1, -1, -1, -1, -1]
    );
    assert_eq!(
        table(&words, z.nth(), z.rows),
        [-1, -1, 0, -1, -1, -1, -1, 1, -1, 2, -1, -1, -1, -1, -1, -1]
    );
    assert_eq!(
        table(&words, z.start(), z.groups),
        [0, 4, 8, 12, -1, -1, -1, -1]
    );
    assert_eq!(table(&words, z.single(), z.singles), [6, 7, -1, -1]);
    assert_eq!(
        table(&words, z.seat(), z.rows),
        [0, 0, 0, 0, 1, 1, 8, 9, 2, 2, 2, 2, 3, -1, -1, -1]
    );
    assert_eq!(
        table(&words, z.front(), z.rows),
        [0, 0, 0, 0, 4, 4, 6, 7, 8, 8, 8, 8, 12, -1, -1, -1]
    );
    // A window of 8 positions: the row at position 5 reads from 0 on, that at 10 from 3 on.
    assert_eq!(
        table(&words, z.had(), z.rows),
        [5, 5, 5, 4, 3, 2, 0, 7, 2, 2, 2, 2, 2, 0, 0, 0]
    );
    assert_eq!(broken(z, &words, &all), None);
    // With a request of 2 rows a small one too, its rows have one seat.
    let mut host = Host::of(Size::of(16, 4, 4, 4, 2));
    let (z, all) = (host.z, [(5, 3), (0, 2), (7, 1)]);
    let words = host.record(&all).expect("room");
    assert_eq!(table(&words, z.start(), 2), [0, -1]);
    assert_eq!(table(&words, z.single(), z.singles), [3, 5, -1, -1]);
    let g = z.groups as i32;
    assert_eq!(table(&words, z.seat(), 7), [0, 0, 0, g, g, g + 1, -1]);
    assert_eq!(table(&words, z.front(), 7), [0, 0, 0, 3, 3, 5, -1]);
    assert_eq!(broken(z, &words, &all), None);
}

/// Records of all kinds, one after the other in one block, at two sizes: each finished block meets
/// every fact, and none lacks a place.
#[test]
fn every_finished_block_meets_the_contracts_facts() {
    let mut seed = 5usize;
    let mut next = |below: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % below
    };
    for (z, records) in [
        (small(), 2000),
        (Size::of(16, 4, 4, 4, 2), 2000),
        (Size::of(64, 8, 128, 16, 6), 300),
    ] {
        let mut host = Host::of(z);
        for _ in 0..records {
            let many = 1 + next(z.requests as usize);
            let mut left = z.rows as usize;
            let mut all = vec![];
            for s in 0..many {
                let room = left - (many - 1 - s);
                let most = 1 + next(room);
                let count = if next(3) == 0 { 1 } else { 1 + next(most) };
                left -= count;
                all.push(([next(9), 120 + next(20), next(100_000)][next(3)], count));
            }
            let words = host.record(&all).expect("room");
            assert_eq!(broken(z, &words, &all), None, "{all:?}");
        }
    }
}

/// **What must not be is refused by a fact**, each by its own.
#[test]
fn a_wrong_list_breaks_a_fact() {
    let mut host = Host::of(small());
    let z = host.z;
    let all = [(5, 6), (0, 1), (7, 1), (2, 5)];
    let right = host.record(&all).expect("room");
    let with = |changes: &[(i64, i32)]| {
        let mut words = right.clone();
        for (at, v) in changes {
            words[*at as usize] = *v;
        }
        broken(z, &words, &all)
    };
    let (which, nth) = (z.which(), z.nth());
    let (start, single, seat) = (z.start(), z.single(), z.seat());
    // A closing row left out of the list, or without a number.
    assert_eq!(with(&[(which + 1, -1)]), Some("closing 4"));
    assert_eq!(with(&[(nth + 7, -1)]), Some("closing 3"));
    // One named twice.
    assert_eq!(with(&[(which + 3, 7)]), Some("closing 6"));
    // A row that ends nothing, in the list and with a number.
    assert_eq!(with(&[(which + 3, 5), (nth + 5, 3)]), Some("closing 5"));
    // In the list alone.
    assert_eq!(with(&[(which + 3, 5)]), Some("closing 6"));
    // Two numbers exchanged.
    assert_eq!(with(&[(nth + 2, 1), (nth + 7, 0)]), Some("closing 4"));
    // A number behind the list's end, and a row that the step does not have.
    assert_eq!(with(&[(nth + 15, 8)]), Some("closing 2"));
    assert_eq!(with(&[(which + 3, 13)]), Some("closing 1"));
    // A row of the next request in a group, and a row too far behind the start.
    assert_eq!(with(&[(seat + 8, 1)]), Some("groups 5"));
    assert_eq!(with(&[(start + 1, 5), (seat + 4, 0)]), Some("groups 5"));
    // A single row that is another, and a live row without a seat.
    assert_eq!(with(&[(single, 7)]), Some("groups 6"));
    assert_eq!(with(&[(seat + 9, -1)]), Some("groups 4"));
    // Two groups' starts exchanged.
    assert_eq!(with(&[(start, 4), (start + 1, 0)]), Some("groups 5"));
    // A row that no request has, 13 of 16, with the seat of a group in use, and of a small request.
    assert_eq!(with(&[(seat + 13, 1)]), Some("groups 12"));
    assert_eq!(with(&[(seat + 15, z.groups as i32)]), Some("groups 12"));
    // One with old rows of a window.
    assert_eq!(with(&[(z.had() + 14, 1)]), Some("had 4"));
    // The last row of a request that is one row longer than a group, among the rows alone.
    assert_eq!(
        with(&[(single + 2, 12), (seat + 12, z.groups as i32 + 2)]),
        Some("groups 7")
    );
}

/// A group that begins in the request before its rows'.
#[test]
fn a_group_over_two_requests_breaks_a_fact() {
    let mut host = Host::of(small());
    let (z, all) = (host.z, [(0, 1), (0, 2)]);
    let mut words = host.record(&all).expect("room");
    assert_eq!(broken(z, &words, &all), None);
    words[z.start() as usize] = 0;
    assert_eq!(broken(z, &words, &all), Some("groups 10"));
    // And its rows say so too.
    let front = z.front() as usize;
    words[front + 1..][..2].copy_from_slice(&[0, 0]);
    assert_eq!(broken(z, &words, &all), Some("groups 9"));
    // Two groups in the other order, each with its rows' seats: only that they rise is broken.
    let all = [(0, 2), (0, 2)];
    let mut words = host.record(&all).expect("room");
    let (start, seat) = (z.start() as usize, z.seat() as usize);
    words.swap(start, start + 1);
    words[seat..][..4].copy_from_slice(&[1, 1, 0, 0]);
    assert_eq!(broken(z, &words, &all), Some("groups 8"));
    // A row of a small request at the seat of the small one before it.
    let mut host = Host::of(Size::of(16, 4, 4, 4, 3));
    let (z, all) = (host.z, [(0, 1), (0, 2)]);
    let mut words = host.record(&all).expect("room");
    words[z.seat() as usize + 1] = z.groups as i32;
    assert_eq!(broken(z, &words, &all), Some("groups 11"));
    // An old row of a window that was not there, and one forgotten.
    let mut host = Host::of(small());
    let (z, all) = (host.z, [(5, 3)]);
    let right = host.record(&all).expect("room");
    for (by, fact) in [(1, "had 3"), (-1, "had 2")] {
        let mut words = right.clone();
        words[z.had() as usize + 1] += by;
        assert_eq!(broken(z, &words, &all), Some(fact));
    }
}

/// The old rows of a window of 8, for a request with 5 old rows and a new one: at row `i` they are
/// `max(0, min(old, 7 - i))`, and none where the whole window lies in the step. The count of the
/// row before is refused, and so is an old row of a request that has none.
#[test]
fn the_old_rows_of_a_window_are_those_before_the_step() {
    let mut host = Host::of(small());
    let (z, all) = (host.z, [(5, 10), (0, 3)]);
    let right = host.record(&all).expect("room");
    let had = z.had() as usize;
    assert_eq!(right[had..][..13], [5, 5, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(broken(z, &right, &all), None);
    let with = |row: usize, v: i32| {
        let mut words = right.clone();
        words[had + row] = v;
        broken(z, &words, &all)
    };
    assert_eq!(with(3, right[had + 2]), Some("had 3"), "of the row before");
    assert_eq!(with(8, right[had + 6]), Some("had 3"), "behind the window");
    assert_eq!(with(10, 1), Some("had 3"), "of a new request");
    assert_eq!(with(8, -2), Some("had 1"), "below 0, as `old - low` is");
}

/// The list for blocks of 4 given for blocks of 8, and the other way round.
#[test]
fn a_list_of_other_blocks_breaks_a_fact() {
    let all = [(5, 6), (0, 1), (7, 1), (2, 5)];
    let four = Size {
        closing: 8,
        ..Size::of(16, 4, 4, 4, 1)
    };
    let eight = Size { each: 8, ..four };
    let of = |z: Size| Host::of(z).record(&all).expect("room");
    let mix = |z: Size, of_this: &[i32], of_that: &[i32]| {
        let mut words = of_this.to_vec();
        for (from, many) in [(z.nth(), z.rows), (z.which(), z.closing)] {
            let at = from as usize..(from + many) as usize;
            words[at.clone()].copy_from_slice(&of_that[at]);
        }
        broken(z, &words, &all)
    };
    let (a, b) = (of(four), of(eight));
    assert_eq!(mix(four, &a, &a), None);
    assert_eq!(mix(four, &a, &b), Some("closing 3"));
    assert_eq!(mix(eight, &b, &a), Some("closing 5"));
}

/// A list with a place less than its entries has no room, and the step is refused before a launch.
#[test]
fn a_step_with_more_entries_than_places_is_refused() {
    let z = small();
    let short = |change: fn(&mut Size)| {
        let mut z = z;
        change(&mut z);
        Host::of(z)
    };
    // Four requests of 4 rows, each with a block's end: 4 entries and 4 groups.
    let all = [(3, 4), (3, 4), (3, 4), (3, 4)];
    assert!(short(|z| z.closing = 4).record(&all).is_some());
    assert!(short(|z| z.closing = 3).record(&all).is_none());
    assert!(short(|z| z.groups = 4).record(&all).is_some());
    let mut host = short(|z| z.groups = 3);
    assert!(host.record(&all).is_none());
    assert_eq!(host.full, Some(3), "named by its places");
    let ones = [(3, 1), (3, 1), (3, 1)];
    assert!(short(|z| z.singles = 3).record(&ones).is_some());
    assert!(short(|z| z.singles = 2).record(&ones).is_none());
}

/// The most entries that a list can need in a step of `rows` rows and `requests` requests, over
/// every way to deal the rows out and every number of old steps.
fn most_entries(l: EntryList, rows: usize, requests: usize) -> usize {
    // By the old steps only a list of closing rows goes, and of these by the place in a block.
    let olds = if let EntryList::Closing(k) = l {
        k as usize
    } else {
        1
    };
    let one: Vec<usize> = (0..=rows)
        .map(|r| (0..olds).map(|old| count_entries(l, old, r)).max())
        .map(|most| most.expect("one number of old steps"))
        .collect();
    let mut most = vec![0; rows + 1];
    for _ in 0..requests {
        most = (0..=rows)
            .map(|n| (0..=n).map(|r| most[n - r] + one[r]).max())
            .map(|most| most.expect("a request without a row"))
            .collect();
    }
    most[rows]
}

/// **What the largest step of V4 can ask of each list.** The places for closing rows, `rows / k +
/// requests`, and for small requests, one each, hold every step. The groups do not: 6 places are a
/// limit that the scheduler has to keep (`row_lists`).
#[test]
fn the_places_of_v4s_lists_against_the_most_that_a_step_can_need() {
    let (rows, requests) = (1024, 32);
    let most = |l| most_entries(l, rows, requests);
    for (k, needed, places) in [(4, 280, 288), (128, 39, 40)] {
        assert_eq!(most(EntryList::Closing(k)), needed, "blocks of {k}");
        assert_eq!(rows / k as usize + requests, places);
        assert!(needed <= places);
    }
    assert_eq!(most_entries(EntryList::Closing(4), 32, 32), 32);
    for small in [1, 8] {
        assert_eq!(most(EntryList::Small(small)), requests);
    }
    // What the start asks for is what a trial of all ways finds, for every size that is tried.
    for (rows, requests) in [(1024, 32), (32, 32), (40, 7), (5, 9)] {
        for l in [4, 128, 3]
            .map(EntryList::Closing)
            .into_iter()
            .chain([EntryList::Small(1)])
        {
            let needed = most_entries(l, rows, requests) as u32;
            let list = |words| {
                [NumbersPlan {
                    at: 0,
                    kind: I32,
                    words,
                    what: NumberWord::List(l),
                }]
            };
            let short = |words| find_short_list(&list(words), rows as u32, requests as u32);
            assert_eq!(short(needed), None);
            assert_eq!(short(needed - 1), Some((needed - 1, needed)));
        }
    }
    assert_eq!(most(EntryList::Groups(256, 1)), 35, "6 places are fewer");
    assert_eq!(most(EntryList::Groups(256, 8)), 34);
}

/// **Two steps that a batcher without the rule dealt out** (the tests of the server's
/// worker): 1,024 rows that need eight groups, and seven. A plan with six places refuses each by
/// its list, before a word is written. With as many places as they need both are written right.
#[test]
fn a_step_of_v4_with_a_seventh_group_is_refused() {
    let one = |old: usize| (old, 1);
    let mut eight: Vec<(usize, usize)> = [141, 3, 83, 1551, 742, 9, 19, 45, 101].map(one).into();
    eight.extend([
        (232, 255),
        (0, 55),
        (0, 327),
        (0, 1),
        (0, 7),
        (0, 281),
        (0, 89),
    ]);
    let mut seven: Vec<(usize, usize)> = [352, 8, 198].map(one).into();
    seven.extend([(1349, 82), (0, 19), (0, 121), (0, 799)]);
    for (needs, all) in [(8, eight), (7, seven)] {
        assert_eq!(all.iter().map(|(_, rows)| rows).sum::<usize>(), 1024);
        let host = |groups| {
            Host::of(Size {
                groups,
                ..Size::of(1024, 32, 4, 256, 1)
            })
        };
        let mut six = host(6);
        assert!(six.record(&all).is_none(), "{needs} groups in six places");
        assert_eq!(six.full, Some(6), "named by its places");
        assert!(host(needs - 1).record(&all).is_none());
        let mut enough = host(needs);
        let words = enough.record(&all).expect("a place for each group");
        assert_eq!(broken(enough.z, &words, &all), None, "{needs} groups");
    }
}

/// What a step of V4 costs the host at its two sizes: the tables written, and their facts asked.
/// The facts that both lengths of a block share, those of the groups and of one window, are asked
/// once. Each time is the least of many, so that a busy host tells the same as a quiet one.
#[test]
fn a_step_of_v4_costs_little() {
    for (rows, groups) in [(1024, 6), (32, 1)] {
        let size = |each| Size {
            groups,
            ..Size::of(rows, 32, each, 256, 8)
        };
        let mut sum = std::time::Duration::ZERO;
        for each in [4, 128] {
            let mut host = Host::of(size(each));
            // As many groups as there are places, and the other requests with one row.
            let small = 32 - groups as usize;
            let left = rows as usize - small;
            let mut all: Vec<(usize, usize)> = (0..small).map(|s| (1000 * s + 77, 1)).collect();
            for g in 0..groups as usize {
                let count = left / groups as usize + usize::from(g < left % groups as usize);
                all.push((500 * g, count));
            }
            let start = Instant::now();
            let words = host.record(&all).expect("room");
            let written = start.elapsed();
            assert_eq!(broken(host.z, &words, &all), None);
            println!("{rows} rows, blocks of {each}: written in {written:?}");
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let tables = [StagedTable {
                buffer: BLOCK,
                offset: 0,
                bytes: &bytes,
            }];
            let mut s = FactScratch::new();
            for (what, all_of) in facts(host.z) {
                if each == 128 && !what.starts_with("clos") {
                    continue;
                }
                let mut ask = || {
                    let start = Instant::now();
                    for a in &all_of {
                        let said = decide(a, &[], &[rows, all.len() as i64], &tables, &mut s);
                        assert!(matches!(said, Ok(FactVerdict::Decided)), "{what}");
                    }
                    start.elapsed()
                };
                let least = (0..40).map(|_| ask()).min().expect("a try");
                sum += least;
                println!("  {what}: {least:?}");
            }
        }
        println!("ASKED {rows} rows: all facts in {sum:?}");
    }
}
