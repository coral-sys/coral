//! The lists of blocks are found in facts of the kernels' form, and each change of one of the facts
//! is refused or finds nothing.
use super::{most_blocks, push_tables, FoundRunLists};
use crate::staged_facts::record_check::InboxPart;
use crate::staged_facts::record_reads::{Filled, InboxReadWalk};
use crate::staged_facts::record_write_runs::{RunList, ListWord, RunsWritePlan};
use crate::staged_facts::record_write_states::StateWritePlan;
use crate::staged_facts::record_writer::{BlocksCause, CellsWritePlan, WriterFault};
use coral_plan_dataflow::block_table::Column;
use coral_plan_ir::data::{kind_width, AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData;
use coral_spec::model::value::WordKindData::{I32, I64};

/// The kernels' copy of the inbox, and where its part begins in the block.
const COPY: BufferIx = BufferIx(9);
const START: usize = 16;
/// The runs of the class. Their starts are the first words of the part.
const RUNS: i64 = 4;

/// `constant + sum(c * dim(d))`.
fn sum(constant: i64, dims: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: dims.iter().map(|&(c, d)| (c, VarData::Dim(d))).collect(),
        stride_terms: vec![],
    }
}

/// The word at place `at` of the copy, and the places that the coordinates add.
fn word(kind: WordKindData, at: i64, dims: &[(i64, u64)]) -> WordData {
    WordData {
        buffer: COPY,
        index: sum(at, dims),
        kind,
    }
}

fn affine(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

fn fact(bounds: &[i64], guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    let bounds: Vec<_> = bounds.iter().map(|n| sum(*n, &[])).collect();
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

/// A list as a kernel's facts state it: its table of begins, the batch tokens of a block, and its
/// places.
struct List {
    begins: i64,
    kind: WordKindData,
    block: i64,
    places: i64,
}

impl List {
    /// `begins[r + next]`, `r` being coordinate `r`.
    fn begin(&self, next: i64, r: u64) -> WordData {
        word(self.kind, self.begins + next, &[(1, r)])
    }

    /// `begins[run]`.
    fn at(&self, run: i64) -> WordData {
        word(self.kind, self.begins + run, &[])
    }

    /// The two halves of: the first begin is 0.
    fn first(&self) -> [AssertData; 2] {
        [1, -1].map(|up| fact(&[], vec![], affine(sum(0, &[]), vec![(-up, self.at(0))])))
    }

    /// The last begin is at most `most`, in the form of the convolution's fact.
    fn last(&self, most: i64) -> AssertData {
        fact(
            &[],
            vec![],
            affine(sum(most, &[]), vec![(-1, self.at(RUNS))]),
        )
    }

    /// The blocks of each run end at place `most` or before, in the form of the delta rule's fact.
    fn last_by_run(&self, most: i64) -> AssertData {
        let start = |next| word(I32, next, &[(1, 0)]);
        let words = vec![
            (-self.block, self.begin(0, 0)),
            (-1, start(1)),
            (1, start(0)),
        ];
        fact(&[RUNS], vec![], affine(sum(self.block * most, &[]), words))
    }

    /// The two halves of: run `r` has as many blocks as its batch tokens fill, the last one perhaps
    /// only in part.
    fn size(&self) -> [AssertData; 2] {
        let start = |next| word(I32, next, &[(1, 0)]);
        [1, -1].map(|up| {
            let words = vec![
                (up * self.block, self.begin(1, 0)),
                (-up * self.block, self.begin(0, 0)),
                (-up, start(1)),
                (up, start(0)),
            ];
            fact(
                &[RUNS],
                vec![],
                affine(sum(if up == 1 { 0 } else { self.block - 1 }, &[]), words),
            )
        })
    }

    /// The two halves of: place `b`, from `begins[r]` on and before `begins[r + 1]`, holds `r`, or
    /// (`counts`) `b - begins[r]`.
    fn place(&self, column: (i64, i64), counts: bool) -> [AssertData; 2] {
        [1, -1].map(|up| {
            let after = affine(sum(0, &[(1, 0)]), vec![(-1, self.begin(0, 1))]);
            let before = affine(sum(-1, &[(-1, 0)]), vec![(1, self.begin(1, 1))]);
            let mut words = vec![(-up, word(I32, column.0, &[(column.1, 0)]))];
            if counts {
                words.push((-up, self.begin(0, 1)));
            }
            let holds = affine(sum(0, &[(up, if counts { 0 } else { 1 })]), words);
            fact(&[self.places, RUNS], vec![after, before], holds)
        })
    }

    /// After the last block a place holds at most `past`, or at most `past` more than word `plus`
    /// of the begins.
    fn past(&self, column: (i64, i64), past: i64, plus: Option<i64>) -> AssertData {
        let mut words = vec![(-1, word(I32, column.0, &[(column.1, 0)]))];
        words.extend(plus.map(|run| (1, self.at(run))));
        let after = affine(sum(0, &[(1, 0)]), vec![(-1, self.at(RUNS))]);
        fact(&[self.places], vec![after], affine(sum(past, &[]), words))
    }
}

/// The words of the part: 5 starts; 5 begins of blocks of 8 batch tokens, with their 40 runs and 40
/// numbers; then 6 pairs for blocks of 64, and their begins of 64 bits. Word 102 of the part is the
/// 51st word of 64 bits.
const SMALL: List = List {
    begins: 5,
    kind: I32,
    block: 8,
    places: 40,
};
const LARGE: List = List {
    begins: 51,
    kind: I64,
    block: 64,
    places: 6,
};
const RUN: (i64, i64) = (10, 1);
const BLOCK: (i64, i64) = (50, 1);
const PAIR_RUN: (i64, i64) = (90, 2);
const PAIR_BLOCK: (i64, i64) = (91, 2);

fn facts() -> Vec<AssertData> {
    let mut all = vec![];
    all.extend(SMALL.size());
    all.extend(SMALL.place(RUN, false));
    all.extend(SMALL.place(BLOCK, true));
    all.push(SMALL.past(RUN, -1, None));
    all.extend(LARGE.place(PAIR_RUN, false));
    all.extend(LARGE.place(PAIR_BLOCK, true));
    all.push(LARGE.past(PAIR_RUN, 0, None));
    all.push(LARGE.past(PAIR_BLOCK, 0, Some(1)));
    all.extend(LARGE.size());
    all.extend(SMALL.first());
    all.extend(LARGE.first());
    all.push(SMALL.last(40));
    all.push(LARGE.last_by_run(6));
    all
}

fn part() -> [InboxPart; 1] {
    [InboxPart {
        buffer: BufferIx(7),
        start: START,
        end: START + 112 * 4,
    }]
}

fn walk(parts: &[InboxPart], spans: Vec<Filled>) -> InboxReadWalk<'_> {
    let same = vec![(BufferIx(7), 0), (COPY, 0)];
    InboxReadWalk {
        parts,
        params: &[],
        spans,
        plugin: &[],
        windows: vec![],
        consts: vec![],
        same,
        loose: vec![],
        groups: vec![],
        lens_before: vec![],
        unfilled: vec![],
    }
}

/// What is found in `facts`, for a class of `rows` batch tokens, where the bytes `spans` have
/// writers already.
fn found(
    facts: &[AssertData],
    requests: u32,
    spans: Vec<Filled>,
) -> Result<RunsWritePlan, WriterFault> {
    found_beside(facts, requests, spans, &[])
}

/// The same, where `plugin` are the columns of a plugin's table.
fn found_beside(
    facts: &[AssertData],
    requests: u32,
    spans: Vec<Filled>,
    plugin: &[Column],
) -> Result<RunsWritePlan, WriterFault> {
    let parts = part();
    let mut reads = walk(&parts, spans);
    reads.plugin = plugin;
    let store = StateWritePlan {
        store: 0,
        from_at: 0,
        to_at: 0,
        cell_at: None,
        kind: I32,
        has_at: 0,
        has_kind: I32,
        starts_at: Some((START, I32)),
        cut_at: None,
        requests: RUNS as u32,
        keeps: 1,
    };
    let mut f = FoundRunLists {
        lists: vec![],
        columns: vec![],
    };
    for round in 0..3 {
        reads.add_runs(facts, 3, round, &[store], &mut f)?;
    }
    let cells = CellsWritePlan {
        starts_at: 0,
        lens_at: 0,
        slots_at: 0,
        kind: I32,
        slot_kind: I64,
        requests: RUNS as u32,
        tokens: requests,
        cells: 16,
        first_at: None,
    };
    f.finish(&[cells])
}

/// The numbers of a table, with its kind given by the bytes of a word.
type Said = (usize, ListWord, usize, usize, u64, u32, i64, Option<u32>);

fn said(p: &RunsWritePlan) -> Vec<Said> {
    p.tables
        .iter()
        .map(|t| {
            (
                t.list,
                t.word,
                t.at,
                t.step,
                kind_width(&t.kind),
                t.n,
                t.past,
                t.plus,
            )
        })
        .collect()
}

fn refused(at: i64, cause: BlocksCause) -> Option<WriterFault> {
    Some(WriterFault::Blocks {
        at: START + 4 * at as usize,
        cause,
    })
}

#[test]
fn the_tables_lie_where_the_facts_say() {
    let p = found(&facts(), 128, vec![]).expect("both lists");
    assert_eq!(
        p.lists,
        [
            RunList {
                runs: 4,
                block: 8,
                places: 40
            },
            RunList {
                runs: 4,
                block: 64,
                places: 6
            }
        ]
    );
    let table = |list, word, at: i64, step, bytes, n, (past, plus)| {
        (
            list,
            word,
            START + 4 * at as usize,
            step,
            bytes,
            n,
            past,
            plus,
        )
    };
    let want = [
        table(0, ListWord::Run, 10, 4, 4, 40, (-1, None)),
        table(0, ListWord::Block, 50, 4, 4, 40, (-1, None)),
        table(0, ListWord::Begins, 5, 4, 4, 5, (0, None)),
        table(1, ListWord::Run, 90, 8, 4, 6, (0, None)),
        table(1, ListWord::Block, 91, 8, 4, 6, (0, Some(1))),
        table(1, ListWord::Begins, 102, 8, 8, 5, (0, None)),
    ];
    assert_eq!(said(&p), want);
}

/// The units of a plan that read one table all state the same about it.
#[test]
fn a_fact_said_twice_is_one() {
    let twice: Vec<_> = facts().into_iter().chain(facts()).collect();
    let (one, two) = (
        found(&facts(), 128, vec![]).expect("once"),
        found(&twice, 128, vec![]).expect("twice"),
    );
    assert_eq!((said(&one), one.lists), (said(&two), two.lists));
}

#[test]
fn half_an_equality_is_refused() {
    let half = BlocksCause::Half;
    // Each fact with the table that it is about. Of what is stated after the last block the writer
    // reads only one half.
    for (i, at) in [
        (0, 5),
        (1, 5),
        (2, 10),
        (3, 10),
        (4, 50),
        (5, 50),
        (7, 90),
        (8, 90),
        (9, 91),
        (10, 91),
        (13, 102),
        (14, 102),
    ] {
        let mut all = facts();
        all.remove(i);
        assert_eq!(
            found(&all, 128, vec![]).err(),
            refused(at, half),
            "without fact {i}"
        );
    }
}

/// Without that fact the record check could not notice a list that is shifted by a place.
#[test]
fn a_list_whose_first_begin_is_not_said_to_be_0_is_refused() {
    for (i, at) in [(15, 5), (16, 5), (17, 102), (18, 102)] {
        let mut all = facts();
        all.remove(i);
        assert_eq!(
            found(&all, 128, vec![]).err(),
            refused(at, BlocksCause::First),
            "without fact {i}"
        );
    }
    // A word that is 0 and is no list's first begin does not count as one.
    let more: Vec<_> = facts()
        .into_iter()
        .chain(List { begins: 6, ..SMALL }.first())
        .collect();
    assert_eq!(found(&more, 128, vec![]).err(), None);
}

/// The begins of blocks of 64 batch tokens have 64 bits. A fact that reads 32 bits at the same byte
/// speaks of the lower half of a begin, so it does not count as a fact about the list.
#[test]
fn a_fact_on_half_of_a_begin_says_nothing_of_the_list() {
    let half = |bytes_of: fn(&List) -> Vec<AssertData>, taken: std::ops::Range<usize>| {
        let mut all = facts();
        all.drain(taken);
        all.extend(bytes_of(&List {
            begins: 2 * LARGE.begins,
            kind: I32,
            ..LARGE
        }));
        found(&all, 128, vec![])
    };
    assert_eq!(
        half(|l| l.first().into(), 17..19).err(),
        refused(102, BlocksCause::First)
    );
    assert_eq!(
        half(|l| vec![l.last_by_run(6)], 20..21).err(),
        refused(102, BlocksCause::Last)
    );
    let one = half(|l| l.place(PAIR_RUN, false).into(), 7..9)
        .expect("the list without the table of its runs");
    assert!(
        one.tables
            .iter()
            .all(|t| t.at != START + 4 * PAIR_RUN.0 as usize),
        "{:?}",
        said(&one)
    );
    let past = List {
        begins: 2 * LARGE.begins + RUNS,
        kind: I32,
        ..LARGE
    };
    let mut all = facts();
    all[11] = fact(
        &[past.places],
        vec![affine(sum(0, &[(1, 0)]), vec![(-1, past.at(RUNS))])],
        affine(
            sum(5, &[]),
            vec![(-1, word(I32, PAIR_RUN.0, &[(PAIR_RUN.1, 0)]))],
        ),
    );
    let p = found(&all, 128, vec![]).expect("both lists");
    assert_eq!(
        said(&p)[3].6,
        -1,
        "what is said of the lower half of the last begin is not taken"
    );
}

/// A fact about the first 3 of the 4 runs leaves out the last one, and one about other starts
/// speaks of other runs.
#[test]
fn a_fact_of_fewer_runs_or_of_other_rows_says_nothing_of_the_list() {
    let fewer = |a: &mut AssertData, k: usize| {
        let AssertData::AllHold { bounds, .. } = a else {
            panic!("a fact on words")
        };
        bounds[k].constant -= 1;
    };
    let mut all = facts();
    fewer(&mut all[20], 0);
    assert_eq!(
        found(&all, 128, vec![]).err(),
        refused(102, BlocksCause::Last)
    );
    let mut all = facts();
    let AssertData::AllHold { conclusion, .. } = &mut all[20] else {
        panic!("a fact on words")
    };
    conclusion.words[1..]
        .iter_mut()
        .for_each(|(_, w)| w.index.constant += 5);
    assert_eq!(
        found(&all, 128, vec![]).err(),
        refused(102, BlocksCause::Last),
        "the rows of another table"
    );
    let mut all = facts();
    all[7..9].iter_mut().for_each(|a| fewer(a, 1));
    let p = found(&all, 128, vec![]).expect("both lists");
    assert_eq!(
        p.tables.len(),
        5,
        "the table of the runs of blocks of 64 rows is not found"
    );
}

/// Without that fact nothing says that the last blocks are in the list at all.
#[test]
fn a_list_whose_last_block_is_not_said_to_have_a_place_is_refused() {
    let with = |i: usize, other: Option<AssertData>| {
        let mut all = facts();
        all.remove(i);
        all.extend(other);
        found(&all, 128, vec![]).err()
    };
    assert_eq!(with(19, None), refused(5, BlocksCause::Last));
    assert_eq!(with(20, None), refused(102, BlocksCause::Last));
    assert_eq!(
        with(19, Some(SMALL.last(41))),
        refused(5, BlocksCause::Last),
        "a place more than the list has"
    );
    assert_eq!(
        with(20, Some(LARGE.last_by_run(7))),
        refused(102, BlocksCause::Last)
    );
    assert_eq!(
        with(19, Some(SMALL.last_by_run(40))),
        None,
        "each form does for each list"
    );
    assert_eq!(with(20, Some(LARGE.last(6))), None);
    assert_eq!(
        with(20, Some(List { block: 32, ..LARGE }.last_by_run(6))),
        refused(102, BlocksCause::Last),
        "of other blocks"
    );
}

#[test]
fn two_things_of_one_word_are_refused() {
    let twice = BlocksCause::Twice;
    let with = |more: Vec<AssertData>| {
        found(
            &facts().into_iter().chain(more).collect::<Vec<_>>(),
            128,
            vec![],
        )
        .err()
    };
    let other = List { block: 16, ..SMALL };
    assert_eq!(
        with(other.size().into()),
        refused(5, twice),
        "blocks of 16 rows"
    );
    assert_eq!(
        with(SMALL.place(RUN, true).into()),
        refused(10, twice),
        "the block where the run is"
    );
    assert_eq!(
        with(LARGE.place(RUN, false).into()),
        refused(10, twice),
        "a table of both lists"
    );
    assert_eq!(
        with(SMALL.place((49, 1), false).into()),
        refused(49, twice),
        "two tables share a word"
    );
    assert_eq!(
        with(vec![SMALL.past(RUN, -2, None)]),
        refused(10, twice),
        "two fillers"
    );
    assert_eq!(
        with(vec![LARGE.past(PAIR_BLOCK, 0, Some(2))]),
        refused(91, twice),
        "another run's blocks"
    );
}

#[test]
fn a_class_that_could_overrun_a_list_is_refused() {
    // In 4 runs, 300 batch tokens can fill (300 + 28) / 8 = 41 blocks of 8, and 196 can fill (196 +
    // 252) / 64 = 7 blocks of 64.
    let places = |most, places| BlocksCause::Places { most, places };
    assert_eq!(found(&facts(), 195, vec![]).err(), None);
    assert_eq!(
        found(&facts(), 196, vec![]).err(),
        refused(102, places(7, 6))
    );
    let small: Vec<_> = facts()
        .into_iter()
        .take(7)
        .chain(SMALL.first())
        .chain([SMALL.last(40)])
        .collect();
    assert_eq!(found(&small, 299, vec![]).err(), None);
    assert_eq!(found(&small, 300, vec![]).err(), refused(5, places(41, 40)));
    assert_eq!(
        [most_blocks(2048, 32, 8), most_blocks(2048, 32, 64)],
        [284, 63],
        "the model's class"
    );
}

/// No store's table of starts begins at the word after the first start.
#[test]
fn runs_of_no_store_are_refused() {
    let mut other = facts();
    let AssertData::AllHold { conclusion, .. } = &mut other[0] else {
        panic!("the size's first half")
    };
    for (_, w) in &mut conclusion.words[2..] {
        w.index.constant += 1;
    }
    assert_eq!(
        found(&other, 128, vec![]).err(),
        refused(5, BlocksCause::Runs)
    );
}

/// A kernel says that the first begin is 0. Where the list has its writer, the word takes no
/// constant; without that writer it would.
#[test]
fn a_begin_takes_no_constant() {
    let first = fact(&[], vec![], affine(sum(0, &[]), vec![(1, SMALL.at(0))]));
    let parts = part();
    let mut reads = walk(&parts, vec![]);
    let tables = found(&facts(), 128, vec![]).expect("both lists").tables;
    assert!(push_tables(&mut reads.spans, &tables));
    assert_eq!(reads.add_const(&first), Ok(()));
    assert_eq!(reads.consts.len(), 0);
    let mut before = walk(&parts, vec![]);
    assert_eq!(before.add_const(&first), Ok(()));
    assert_eq!(before.consts.len(), 1, "asked first, the constant takes it");
}

/// Then no writer is made, and the walk that follows refuses the first of the words that a kernel
/// reads.
#[test]
fn what_is_not_a_list_of_the_plans_runs_is_not_found() {
    let begins = List { begins: 6, ..SMALL };
    let none = |facts: &[AssertData], spans, why: &str| {
        let p = found(facts, 100, spans).expect(why);
        assert!(p.lists.is_empty() && p.tables.is_empty(), "{why}");
    };
    none(&facts()[2..7], vec![], "no fact says how large a block is");
    let taken = Filled {
        from: START + 24,
        to: START + 28,
        step: 4,
        len: 4,
    };
    none(
        &facts()[..2],
        vec![taken],
        "another writer fills a word of the begins",
    );
    none(
        &List {
            begins: 108,
            ..SMALL
        }
        .size(),
        vec![],
        "the last word lies behind the part",
    );
    let p = found(
        &[
            &facts()[..2],
            &SMALL.first()[..],
            &[SMALL.last(40)][..],
            &begins.place(RUN, false)[..],
        ]
        .concat(),
        100,
        vec![],
    )
    .expect("the begins alone");
    assert_eq!(p.tables.len(), 1, "a place that counts from other begins");
}

#[test]
fn a_number_that_is_too_small_refuses_the_plan() {
    let never = |n: i64| fact(&[], vec![], affine(sum(n, &[]), vec![]));
    assert_eq!(found(&[never(0)], 100, vec![]).err(), None);
    assert_eq!(
        found(&[never(-1)], 100, vec![]).err(),
        Some(WriterFault::Never { unit: 3 })
    );
}

/// **A plugin's table with the facts of a list of blocks is the plugin's**, and the other list is
/// found as before.
#[test]
fn a_plugins_table_is_no_list_of_blocks() {
    let column = Column {
        at: START + 4 * SMALL.begins as usize,
        step: 4,
        n: 5,
        kind: I32,
    };
    let p = found_beside(&facts(), 128, vec![], &[column]).expect("the other list");
    let large = RunList {
        runs: 4,
        block: 64,
        places: 6,
    };
    assert_eq!(p.lists, [large]);
}
