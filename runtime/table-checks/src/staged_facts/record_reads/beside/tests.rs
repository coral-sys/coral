//! The lists that divide the requests between two kernels are found in facts of the kernels' form,
//! and a fact of another form finds none.
use super::super::{Filled, InboxReadWalk};
use crate::staged_facts::record_check::InboxPart;
use crate::staged_facts::record_write_beside::{SplitListTable, SplitListRole};
use crate::staged_facts::record_write_states::StateWritePlan;
use crate::staged_facts::record_writer::{BlocksCause, WriterFault};
use coral_plan_dataflow::block_table::Column;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData::I32;

/// The kernels' copy of the inbox, and where its part begins in the block.
const COPY: BufferIx = BufferIx(9);
const START: usize = 16;
/// The requests of the class, and the units that each has a place for.
const REQS: i64 = 8;
const KEEPS: i64 = 4;
/// The step's own tables, by their first words in the part: the starts, the units to write, whether
/// there is a state to read, and the unit to read.
const STARTS: i64 = 0;
const TO: i64 = 9;
const HAS: i64 = 41;
const FROM: i64 = 49;
/// The six lists by their first words, and the end of the part. In order they have 1, `KEEPS` and 1
/// words for each request, two times one word for each request and one more, and `KEEPS + 1` words
/// for each request.
const LAST_UNITS: i64 = 57;
const WORD_TO: i64 = 65;
const RUN_UNITS: i64 = 97;
const RUN_STARTS: i64 = 105;
const WORD_STARTS: i64 = 114;
const WORD_PLACES: i64 = 123;
const WORDS: i64 = 163;

fn sum(constant: i64, dims: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: dims.iter().map(|&(c, d)| (c, VarData::Dim(d))).collect(),
        stride_terms: vec![],
    }
}

/// Word `at` of the part, and as many more as the coordinates say.
fn word(at: i64, dims: &[(i64, u64)]) -> WordData {
    WordData {
        buffer: COPY,
        index: sum(at, dims),
        kind: I32,
    }
}

/// Word `at + r` for request `r`.
fn each(at: i64) -> WordData {
    word(at, &[(1, 0)])
}

/// Request `r` has at most `most` rows and a state before them.
fn short(most: i64) -> AffineData {
    AffineData {
        linear: sum(0, &[]),
        words: vec![(1, each(STARTS)), (most, each(HAS)), (-1, each(STARTS + 1))],
    }
}

/// It has more rows, or no state before them.
fn more(most: i64) -> AffineData {
    AffineData {
        linear: sum(-1, &[]),
        words: vec![
            (1, each(STARTS + 1)),
            (-1, each(STARTS)),
            (-most, each(HAS)),
        ],
    }
}

/// Where `guard` holds, `x` is `y`: the two halves of the equality.
fn same(words: Option<i64>, guard: AffineData, x: WordData, y: WordData) -> Vec<AssertData> {
    let bounds: Vec<_> = [Some(REQS), words]
        .into_iter()
        .flatten()
        .map(|n| sum(n, &[]))
        .collect();
    let half = |up: i64| AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds: bounds.clone(),
        guards: vec![guard.clone()],
        conclusion: AffineData {
            linear: sum(0, &[]),
            words: vec![(up, x.clone()), (-up, y.clone())],
        },
    };
    vec![half(1), half(-1)]
}

/// The unit of place `j` of request `r`, where `j` is the second coordinate. `last_unit` is that of
/// the last place.
fn unit() -> WordData {
    word(TO, &[(KEEPS, 0), (1, 1)])
}

fn last_unit() -> WordData {
    word(TO + KEEPS - 1, &[(KEEPS, 0)])
}

/// What the kernels' facts say of the six lists, for the requests on a kernel's side and for the
/// others, and of the word after a request's last.
fn facts() -> Vec<AssertData> {
    [
        same(None, more(KEEPS - 1), each(LAST_UNITS), last_unit()),
        same(
            Some(KEEPS),
            short(KEEPS),
            word(WORD_TO, &[(KEEPS, 0), (1, 1)]),
            unit(),
        ),
        same(None, more(KEEPS), each(RUN_UNITS), last_unit()),
        same(None, more(KEEPS), each(RUN_STARTS), each(STARTS)),
        same(None, more(KEEPS), each(RUN_STARTS + 1), each(STARTS + 1)),
        same(None, short(KEEPS), each(RUN_STARTS), each(RUN_STARTS + 1)),
        same(None, short(KEEPS), each(WORD_STARTS), each(STARTS)),
        same(None, short(KEEPS), each(WORD_STARTS + 1), each(STARTS + 1)),
        same(None, more(KEEPS), each(WORD_STARTS), each(WORD_STARTS + 1)),
        same(
            Some(KEEPS),
            short(KEEPS),
            word(WORD_PLACES, &[(KEEPS + 1, 0), (1, 1)]),
            unit(),
        ),
        same(
            None,
            short(KEEPS),
            word(WORD_PLACES + KEEPS, &[(KEEPS + 1, 0)]),
            each(FROM),
        ),
    ]
    .concat()
}

/// Where the word stands in the block.
fn at(word: i64) -> usize {
    START + 4 * word as usize
}

/// What is found in `facts`, where the bytes `spans` have writers already.
fn found(facts: &[AssertData], spans: Vec<Filled>) -> Result<Vec<SplitListTable>, WriterFault> {
    found_beside(facts, spans, &[])
}

/// The same, where `plugin` are the columns of a plugin's table.
fn found_beside(
    facts: &[AssertData],
    spans: Vec<Filled>,
    plugin: &[Column],
) -> Result<Vec<SplitListTable>, WriterFault> {
    let parts = [InboxPart {
        buffer: BufferIx(7),
        start: START,
        end: at(WORDS),
    }];
    let same = vec![(BufferIx(7), 0), (COPY, 0)];
    let reads = InboxReadWalk {
        parts: &parts,
        params: &[],
        spans,
        plugin,
        windows: vec![],
        groups: vec![],
        lens_before: vec![],
        consts: vec![],
        same,
        loose: vec![],
        unfilled: vec![],
    };
    let store = StateWritePlan {
        store: 1,
        from_at: at(FROM),
        to_at: at(TO),
        cell_at: None,
        kind: I32,
        has_at: at(HAS),
        has_kind: I32,
        starts_at: Some((at(STARTS), I32)),
        requests: REQS as u32,
        keeps: KEEPS as u32,
        cut_at: None,
    };
    // A store before it whose requests' starts are elsewhere: no guard speaks of it.
    let other = StateWritePlan {
        store: 0,
        starts_at: None,
        ..store
    };
    let mut ts = vec![];
    reads.add_besides(facts, &[other, store], &mut ts)?;
    Ok(ts)
}

type Said = (SplitListRole, usize, u32);

fn said(ts: &[SplitListTable]) -> Vec<Said> {
    assert!(ts.iter().all(|t| t.store == 1 && t.keeps == KEEPS as u32));
    ts.iter().map(|t| (t.word, t.at, t.n)).collect()
}

#[test]
fn each_of_the_six_is_found_where_it_lies_with_all_its_words() {
    let want = [
        (SplitListRole::LastUnits, at(LAST_UNITS), 8),
        (SplitListRole::WordTo, at(WORD_TO), 32),
        (SplitListRole::RunUnits, at(RUN_UNITS), 8),
        (SplitListRole::RunStarts, at(RUN_STARTS), 9),
        (SplitListRole::WordStarts, at(WORD_STARTS), 9),
        (SplitListRole::WordPlaces, at(WORD_PLACES), 40),
    ];
    assert_eq!(said(&found(&facts(), vec![]).expect("the lists")), want);
    // The layers of a model all say the same.
    assert_eq!(
        said(&found(&[facts(), facts()].concat(), vec![]).expect("the lists")),
        want
    );
    // One half of an equality is enough to find a list. The other half is still checked on the
    // block.
    let half: Vec<_> = facts().into_iter().step_by(2).collect();
    assert_eq!(said(&found(&half, vec![]).expect("the lists")), want);
}

/// The sides change at another number of rows, or the fact repeats another word of the request or
/// another table: no list is found, so its words have no writer.
#[test]
fn a_fact_of_another_form_finds_no_list() {
    let none: &[(&str, Vec<AssertData>)] = &[
        (
            "three rows make a request short",
            same(
                Some(KEEPS),
                short(KEEPS - 1),
                word(WORD_TO, &[(KEEPS, 0), (1, 1)]),
                unit(),
            ),
        ),
        (
            "a piece's unit is the first",
            same(None, more(KEEPS), each(RUN_UNITS), word(TO, &[(KEEPS, 0)])),
        ),
        (
            "a short request's last unit",
            same(None, short(KEEPS), each(RUN_UNITS), last_unit()),
        ),
        (
            "the old unit",
            same(None, more(KEEPS), each(RUN_UNITS), each(FROM)),
        ),
        (
            "three words a request",
            same(
                Some(KEEPS),
                short(KEEPS),
                word(WORD_TO, &[(KEEPS - 1, 0), (1, 1)]),
                unit(),
            ),
        ),
        (
            "the start behind",
            same(None, more(KEEPS), each(RUN_STARTS), each(STARTS + 1)),
        ),
        (
            "a list that ends behind the part",
            same(None, more(KEEPS), each(WORDS - REQS), each(STARTS)),
        ),
    ];
    for (what, facts) in none {
        assert_eq!(said(&found(facts, vec![]).expect(what)), [], "{what}");
    }
}

/// A table that has a writer already is no list, and one table that two facts make two lists is
/// refused.
#[test]
fn a_table_has_one_writer_and_one_meaning() {
    let written = Filled {
        from: at(RUN_UNITS),
        to: at(RUN_UNITS) + 32,
        step: 32,
        len: 32,
    };
    let without = said(&found(&facts(), vec![written]).expect("the others"));
    assert_eq!(without.len(), 5);
    assert!(without.iter().all(|x| x.0 != SplitListRole::RunUnits));
    let two = [
        same(None, more(KEEPS), each(RUN_UNITS), last_unit()),
        same(None, more(KEEPS), each(RUN_UNITS), each(STARTS)),
    ];
    let twice = WriterFault::Blocks {
        at: at(RUN_UNITS),
        cause: BlocksCause::Twice,
    };
    assert_eq!(found(&two.concat(), vec![]).err(), Some(twice));
}

/// A plugin's table with the fact of a list is the plugin's.
#[test]
fn a_plugins_table_is_no_list() {
    let column = Column {
        at: at(RUN_UNITS),
        step: 4,
        n: 8,
        kind: I32,
    };
    let ts = said(&found_beside(&facts(), vec![], &[column]).expect("the others"));
    assert_eq!(ts.len(), 5);
    assert!(ts.iter().all(|x| x.0 != SplitListRole::RunUnits));
}
