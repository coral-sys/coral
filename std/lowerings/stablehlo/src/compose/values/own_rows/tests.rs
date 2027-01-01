//! What one call that stores and attends needs of the lists and the lengths, line by line: with all
//! lines it is said, and it is not with one of them away or one number weaker.
use super::*;
use coral_plan_schema::ids::ParamIxWire;

const PAGES: i64 = 6400;
const REQUESTS: i64 = 32;
const LISTED: i64 = 512;
/// Positions that a list holds.
const HELD: i64 = LISTED * 256;

const T: [BufferIxWire; 3] = [BufferIxWire(4), BufferIxWire(5), BufferIxWire(6)];

fn tables() -> Tables {
    Tables {
        pages: T[0],
        lens: T[1],
        starts: T[2],
        requests: linear(0, &[(1, param(2))]),
        window: None,
    }
}

/// The launch's numbers: 0 the live pages, 2 the live requests, 4 the lists that a table holds.
fn param(at: u64) -> VarWire {
    VarWire::Param(ParamIxWire(at))
}

fn at(table: BufferIxWire, more: i64) -> WordWire {
    word(table, WordKindWire::I32, more, &[(1, VarWire::Dim(0))])
}

fn says(bounds: Vec<LinearWire>, conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards: vec![],
        conclusion,
    }
}

/// The four lines of the lists. `by`: how much weaker each says it.
fn of_lists(by: [i64; 4]) -> Vec<AssertWire> {
    let entries = || vec![linear(0, &[(LISTED, param(4))])];
    vec![
        says(entries(), sum(by[0], &[], &[(1, at(T[0], 0))])),
        says(
            entries(),
            sum(-1 + by[1], &[(1, param(0))], &[(-1, at(T[0], 0))]),
        ),
        says(vec![], sum(-REQUESTS + by[2], &[(1, param(4))], &[])),
        says(vec![], sum(PAGES + by[3], &[(-1, param(0))], &[])),
    ]
}

/// The three lines of the lengths.
fn of_lengths(by: [i64; 3]) -> Vec<AssertWire> {
    let all = || vec![linear(REQUESTS, &[])];
    let rows = [(1, at(T[1], 0)), (-1, at(T[2], 1)), (1, at(T[2], 0))];
    vec![
        says(all(), sum(by[0], &[], &[(1, at(T[1], 0))])),
        says(all(), sum(HELD + by[1], &[], &[(-1, at(T[1], 0))])),
        says(vec![linear(0, &[(1, param(2))])], sum(by[2], &[], &rows)),
    ]
}

/// Without a line, all others are there.
fn without(all: &[AssertWire], gone: usize) -> Vec<AssertWire> {
    let kept = all.iter().enumerate().filter(|(i, _)| *i != gone);
    kept.map(|(_, f)| f.clone()).collect()
}

#[test]
fn every_entry_of_the_lists_is_a_page_only_by_all_four_lines() {
    let said = |facts, sizes| lists_are_of_the_pool(&facts, &tables(), sizes, PAGES);
    let sizes = [REQUESTS, LISTED];
    let all = of_lists([0; 4]);
    assert!(said(all.clone(), sizes));
    for i in 0..4 {
        assert!(!said(without(&all, i), sizes), "without line {i}");
        let mut by = [0; 4];
        by[i] = 1;
        assert!(!said(of_lists(by), sizes), "line {i} one weaker");
    }
    // The tables hold more than is said of.
    assert!(!said(all.clone(), [REQUESTS + 1, LISTED]));
    assert!(!said(all, [REQUESTS, LISTED + 1]));
}

#[test]
fn a_length_fits_only_by_all_three_lines() {
    let said = |facts, requests| lengths_fit(&facts, &tables(), requests, (HELD, HELD / LISTED));
    let all = of_lengths([0; 3]);
    assert!(said(all.clone(), REQUESTS));
    for i in 0..3 {
        assert!(!said(without(&all, i), REQUESTS), "without line {i}");
        let mut by = [0; 3];
        by[i] = 1;
        assert!(!said(of_lengths(by), REQUESTS), "line {i} one weaker");
    }
    assert!(!said(all, REQUESTS + 1));
}
