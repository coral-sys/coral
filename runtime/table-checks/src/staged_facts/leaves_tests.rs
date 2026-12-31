//! The values of client leaves in a block, on a small record of three batch tokens with one token
//! each. The right bytes pass. Each way to break them is refused with its own cause. A fact over an
//! earlier record's positions is carried, and one whose points mix the two is refused. The same is
//! tested for the two records of one request: the one of its input and the one of a step.
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{AffineData, CellData, LinearData, TargetData, VarData, ViewData};
use coral_spec::model::value::WordKindData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::Ghost;

use super::elems::Elems;
use super::leaves::{LeafCause, LeafFact, LeafOutcome, LeafRead, LeafValue};
use super::record_keys::{OneRequestEntry, InvocationKeys};
use super::value_list::{reads, ValueList};
use super::StagedTable;
use crate::batch::{Batch, BatchEntry, OutputSteps};

const SLOT: BufferIx = BufferIx(2);
const NODE: u64 = 5;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: Vec::new(),
    }
}

fn term(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: linear(constant, terms),
        words: Vec::new(),
    }
}

fn node() -> NodeIdData {
    NodeIdData {
        base: NodeIx(NODE),
        sub: 0,
    }
}

/// A view of `rows` points, one i32 at byte `4 * (d0 + shift)` of the slot, with `guards`.
fn view(tokens: i64, shift: i64, guards: Vec<AffineData>) -> ViewData {
    ViewData {
        rank: 1,
        bounds: vec![linear(tokens, vec![])],
        guards,
        cells: vec![CellData {
            buffer: SLOT,
            offset: term(4 * shift, vec![(4, VarData::Dim(0))]),
            width: 4,
        }],
        write_units: Vec::new(),
        codec: 0,
        lane: linear(0, vec![]),
    }
}

/// A target keyed by group `group` and index `d0 + shift`, at element `element`.
fn target(group: i64, shift: i64, element: i64) -> TargetData {
    TargetData {
        node: node(),
        group: term(group, vec![]),
        index: term(shift, vec![(1, VarData::Dim(0))]),
        element: term(element, vec![]),
        pin: None,
    }
}

/// Two batched requests: request 0 runs steps 10 and 11 as its first two; request 1 runs step 20
/// after three older steps.
fn batch() -> Batch {
    Batch {
        requests: vec![
            BatchEntry {
                first: 10,
                count: 2,
                old: 0,
                gives: OutputSteps::last(2, true),
                way: None,
                chain: Ghost::assume_new(),
            },
            BatchEntry {
                first: 20,
                count: 1,
                old: 3,
                gives: OutputSteps::last(1, true),
                way: None,
                chain: Ghost::assume_new(),
            },
        ],
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    }
}

fn values(tokens: &[(usize, i64)]) -> Vec<LeafValue> {
    tokens
        .iter()
        .map(|&(step, t)| LeafValue {
            step,
            node: node(),
            elems: Elems::one(t),
        })
        .collect()
}

fn bytes(words: &[i32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The fact over `v` and `t`, checked against `staged` with the batch tokens' values `vals` (a
/// client's or fed back).
fn check(
    v: &ViewData,
    t: &TargetData,
    staged: &[i32],
    vals: &[(usize, i64)],
) -> Result<LeafOutcome, LeafCause> {
    check_in(&InvocationKeys::Tokens(&batch()), v, t, staged, vals)
}

/// As `check`, in the record of `record`.
fn check_in(
    record: &InvocationKeys,
    v: &ViewData,
    t: &TargetData,
    staged: &[i32],
    vals: &[(usize, i64)],
) -> Result<LeafOutcome, LeafCause> {
    let block = bytes(staged);
    let tables = [StagedTable {
        buffer: SLOT,
        offset: 0,
        bytes: &block,
    }];
    let at = LeafRead {
        params: &[],
        tables: &tables,
        cx: Ghost::assume_new(),
    };
    let vs = values(vals);
    LeafFact {
        view: v,
        target: t,
        kind: WordKindData::I32,
        record,
        values: &ValueList::new(&vs),
        at: &at,
    }
    .check_fact()
}

const TOKENS: [(usize, i64); 3] = [(10, 7), (11, 8), (20, 9)];

#[test]
fn the_right_tokens_pass() {
    assert_eq!(
        check(&view(3, 0, vec![]), &target(-2, 0, 0), &[7, 8, 9], &TOKENS),
        Ok(LeafOutcome::Checked)
    );
}

#[test]
fn two_rows_tokens_swapped_are_refused() {
    assert_eq!(
        check(&view(3, 0, vec![]), &target(-2, 0, 0), &[8, 7, 9], &TOKENS),
        Err(LeafCause::Wrong)
    );
}

#[test]
fn a_row_one_too_high_is_refused() {
    // Points 0 and 1 hold the words of batch tokens 1 and 2; point 2 names batch token 3, which the
    // record does not have.
    assert_eq!(
        check(&view(3, 0, vec![]), &target(-2, 1, 0), &[8, 9, 0], &TOKENS),
        Err(LeafCause::NotRecord)
    );
}

#[test]
fn an_id_without_a_value_is_refused() {
    assert_eq!(
        check(
            &view(3, 0, vec![]),
            &target(-2, 0, 0),
            &[7, 8, 9],
            &TOKENS[..2]
        ),
        Err(LeafCause::NoExpected)
    );
}

#[test]
fn an_element_past_the_value_is_refused() {
    assert_eq!(
        check(&view(3, 0, vec![]), &target(-2, 0, 1), &[7, 8, 9], &TOKENS),
        Err(LeafCause::ElementOutside)
    );
}

#[test]
fn a_wrong_fed_token_is_refused() {
    // The token of batch token 1 was fed back by the engine; its word is compared like a client's.
    assert_eq!(
        check(&view(3, 0, vec![]), &target(-2, 0, 0), &[7, 0, 9], &TOKENS),
        Err(LeafCause::Wrong)
    );
}

#[test]
fn the_filler_of_a_row_fed_on_the_gpu_is_compared_like_a_token() {
    // Batch token 1 takes its token on the GPU: the graph's value of its leaf is the filler,
    // 2147483647, which is no token of any vocabulary.
    let given = [(10, 7), (11, 0x7fff_ffff), (20, 9)];
    assert_eq!(
        check(
            &view(3, 0, vec![]),
            &target(-2, 0, 0),
            &[7, 0x7fff_ffff, 9],
            &given
        ),
        Ok(LeafOutcome::Checked)
    );
    assert_eq!(
        check(&view(3, 0, vec![]), &target(-2, 0, 0), &[7, 8, 9], &given),
        Err(LeafCause::Wrong)
    );
}

#[test]
fn positions_of_an_earlier_record_are_carried() {
    // Batched request 1, positions 0 to 2: all are its older steps.
    assert_eq!(
        check(&view(3, 0, vec![]), &target(1, 0, 0), &[0, 0, 0], &TOKENS),
        Ok(LeafOutcome::Carried)
    );
}

#[test]
fn positions_of_both_records_are_refused() {
    // Batched request 1, positions 2 and 3: the first is an earlier record's, the second this
    // record's step 20.
    assert_eq!(
        check(&view(2, 0, vec![]), &target(1, 2, 0), &[0, 9], &TOKENS),
        Err(LeafCause::Mixed)
    );
}

#[test]
fn a_wrong_word_before_a_mixed_point_is_the_cause() {
    // The walk stops at the first bad point. The points are positions 3 and 1 of batched request 1:
    // this record's step, and then an earlier record's.
    let mut t = target(1, 3, 0);
    t.index = term(3, vec![(-2, VarData::Dim(0))]);
    assert_eq!(
        check(&view(2, 0, vec![]), &t, &[8, 0], &TOKENS),
        Err(LeafCause::Wrong)
    );
    assert_eq!(
        check(&view(2, 0, vec![]), &t, &[9, 0], &TOKENS),
        Err(LeafCause::Mixed)
    );
}

#[test]
fn a_position_this_record_runs_is_checked() {
    // Batched request 1, position 3 is step 20, whose token 9 is at word 0.
    assert_eq!(
        check(&view(1, 0, vec![]), &target(1, 3, 0), &[9], &TOKENS),
        Ok(LeafOutcome::Checked)
    );
}

#[test]
fn a_fact_with_no_live_point_is_checked() {
    // The guard -1 never holds, so there is nothing to compare, and the fact counts as checked.
    assert_eq!(
        check(
            &view(3, 0, vec![term(-1, vec![])]),
            &target(-2, 0, 0),
            &[0, 0, 0],
            &TOKENS
        ),
        Ok(LeafOutcome::Checked)
    );
}

#[test]
fn an_unstaged_cell_is_refused() {
    assert_eq!(
        check(&view(3, 0, vec![]), &target(-2, 0, 0), &[7, 8], &TOKENS),
        Err(LeafCause::NotProved)
    );
}

#[test]
fn a_word_of_another_row_is_refused() {
    // Batch token 0 holds the value of batch token 1 (a sampling word of another request, say):
    // refused like any wrong word.
    assert_eq!(
        check(&view(3, 0, vec![]), &target(-2, 0, 0), &[8, 8, 9], &TOKENS),
        Err(LeafCause::Wrong)
    );
}

/// The record that takes in a request's input of three tokens, as steps 30 to 32.
fn input_record() -> OneRequestEntry {
    OneRequestEntry {
        first: 30,
        input_tokens: 3,
        takes_input: true,
        back: None,
        den: Ghost::assume_new(),
        load: Ghost::assume_new(),
    }
}

/// The record of step 41 of that request, which goes on from step `back`, or from the input alone.
fn step_record(back: Option<usize>) -> OneRequestEntry {
    OneRequestEntry {
        first: 41,
        takes_input: false,
        back,
        ..input_record()
    }
}

const INPUT: [(usize, i64); 3] = [(30, 4), (31, 5), (32, 6)];

#[test]
fn an_input_record_checks_its_input() {
    let r = input_record();
    let r = InvocationKeys::Last(&r);
    let (v, t) = (view(3, 0, vec![]), target(0, 0, 0));
    assert_eq!(
        check_in(&r, &v, &t, &[4, 5, 6], &INPUT),
        Ok(LeafOutcome::Checked)
    );
    assert_eq!(
        check_in(&r, &v, &t, &[4, 6, 5], &INPUT),
        Err(LeafCause::Wrong)
    );
}

#[test]
fn an_input_row_one_too_high_is_refused() {
    let r = input_record();
    assert_eq!(
        check_in(
            &InvocationKeys::Last(&r),
            &view(3, 0, vec![]),
            &target(0, 1, 0),
            &[5, 6, 0],
            &INPUT
        ),
        Err(LeafCause::NotRecord)
    );
}

#[test]
fn an_input_record_has_no_one_step() {
    let r = input_record();
    assert_eq!(
        check_in(
            &InvocationKeys::Last(&r),
            &view(1, 0, vec![]),
            &target(-2, 0, 0),
            &[4],
            &INPUT
        ),
        Err(LeafCause::NotRecord)
    );
}

#[test]
fn a_step_record_checks_its_step_and_carries_the_input() {
    let r = step_record(None);
    let r = InvocationKeys::Last(&r);
    let vals = [(30, 4), (31, 5), (32, 6), (41, 9)];
    assert_eq!(
        check_in(&r, &view(1, 0, vec![]), &target(-2, 0, 0), &[9], &vals),
        Ok(LeafOutcome::Checked)
    );
    assert_eq!(
        check_in(&r, &view(1, 0, vec![]), &target(-2, 0, 0), &[8], &vals),
        Err(LeafCause::Wrong)
    );
    // An earlier record ran the input's steps, so the fact is carried even where the staged words
    // would be right.
    assert_eq!(
        check_in(&r, &view(3, 0, vec![]), &target(0, 0, 0), &[4, 5, 6], &vals),
        Ok(LeafOutcome::Carried)
    );
}

#[test]
fn the_step_before_is_carried_if_there_is_one() {
    let (v, t) = (view(1, 0, vec![]), target(-3, 0, 0));
    let (with, without) = (step_record(Some(40)), step_record(None));
    assert_eq!(
        check_in(&InvocationKeys::Last(&with), &v, &t, &[9], &[(41, 9)]),
        Ok(LeafOutcome::Carried)
    );
    assert_eq!(
        check_in(&InvocationKeys::Last(&without), &v, &t, &[9], &[(41, 9)]),
        Err(LeafCause::NotRecord)
    );
}

#[test]
fn the_step_and_the_step_before_in_one_fact_are_refused() {
    // The group is d0 - 3 over two points: the step before, then the record's own.
    let mut t = target(-3, 0, 0);
    t.group = term(-3, vec![(1, VarData::Dim(0))]);
    t.index = term(0, vec![]);
    let r = step_record(Some(40));
    assert_eq!(
        check_in(
            &InvocationKeys::Last(&r),
            &view(2, 0, vec![]),
            &t,
            &[9, 9],
            &[(41, 9)]
        ),
        Err(LeafCause::Mixed)
    );
}

/// How many values the check of a prompt's `n` tokens compares, with three values a step in the
/// order `list` gives them.
fn reads_of_prompt(n: usize, list: impl Fn(usize) -> Vec<(usize, u64)>) -> usize {
    let batch = Batch {
        requests: vec![BatchEntry {
            first: 10,
            count: n,
            old: 0,
            gives: OutputSteps::last(n, true),
            way: None,
            chain: Ghost::assume_new(),
        }],
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    };
    let staged: Vec<i32> = (0..n as i32).collect();
    let block = bytes(&staged);
    let tables = [StagedTable {
        buffer: SLOT,
        offset: 0,
        bytes: &block,
    }];
    let at = LeafRead {
        params: &[],
        tables: &tables,
        cx: Ghost::assume_new(),
    };
    let vs: Vec<LeafValue> = list(n)
        .into_iter()
        .map(|(j, k)| LeafValue {
            step: 10 + j,
            node: NodeIdData {
                base: NodeIx(NODE + k),
                sub: 0,
            },
            elems: Elems::one(j as i64),
        })
        .collect();
    let (v, t, record) = (
        view(n as i64, 0, vec![]),
        target(-2, 0, 0),
        InvocationKeys::Tokens(&batch),
    );
    reads::of(|| {
        let values = &ValueList::new(&vs);
        let fact = LeafFact {
            view: &v,
            target: &t,
            kind: WordKindData::I32,
            record: &record,
            values,
            at: &at,
        };
        assert_eq!(fact.check_fact(), Ok(LeafOutcome::Checked));
    })
}

#[test]
fn a_longer_prompt_costs_no_square_of_its_tokens() {
    // Each step's values lie together, as the session lists them. One binary search and the step's
    // own values for each token, and one pass over the list, stay under 2 n log n; a second look at
    // each token would not.
    let by_step = |n: usize| {
        (0..n)
            .flat_map(|j| (0..3).map(move |k| (j, k)))
            .collect::<Vec<_>>()
    };
    // Control: the other values come first. The list is not in the order of its steps, so each
    // search starts from the front.
    let others_first = |n: usize| {
        (1..4)
            .flat_map(|k| (0..n).map(move |j| (j, k % 3)))
            .collect::<Vec<_>>()
    };
    for n in [512_usize, 2048] {
        let most = 2 * n * n.ilog2() as usize;
        let (good, bad) = (
            reads_of_prompt(n, by_step),
            reads_of_prompt(n, others_first),
        );
        assert!(
            good <= most,
            "{n} tokens: {good} values compared, at most {most}"
        );
        assert!(
            bad > most,
            "{n} tokens out of order: {bad} values compared, more than {most}"
        );
    }
}
