//! The checks of a step that has more rows than a row's window, and of a pool whose positions are
//! lines of many numbers, as DeepSeek-V4's raw rows are: the port counts the old rows that a row
//! sees by a word of the host, three facts leave that word one value, and each run of a line is
//! read at its own place.
use super::super::view::{linear, sum};
use super::attention::C;
use super::by_hand::{dim, Hand, LIVE, REQUESTS};
use super::own_rows::of_request;
use super::paged_window::{holds, lies, port_said, By, BY, OTHER, W};
use crate::checked::bytes::named::Lies;
use crate::checked::paged::window::{check_window, window_of};
use crate::checked::paged::{PagedSeen, WindowSeen};
use crate::ir::Element::{F32, I32, U32};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

/// The host's words: how many old positions each row sees.
const HAD: BufferIxWire = BufferIxWire(23);
/// Rows of a step: more than a row sees.
pub(super) const ROWS: usize = W + 3;
/// Numbers of a line, and the runs that are read of it: their numbers, and which run of so many
/// each is. V4's blocks of 4 have a line of 2,560 so: values and gates of 1,024 each, then those
/// of the index, of 256 each.
const LINE: usize = 40;
const RUNS: [(usize, u64); 4] = [(16, 0), (16, 1), (4, 8), (4, 9)];

/// How many old positions the row sees, as the contract has it.
fn had(row: u64) -> WordWire {
    of_request(HAD, 0, row)
}

/// The port over run `half` of so many numbers of a line, whose members the host counts.
fn old(of: &By, run: (usize, u64)) -> PortWire {
    old_in(of, run, LINE)
}

/// The same of a line of so many numbers.
pub(super) fn old_in(of: &By, (many, half): (usize, u64), line: usize) -> PortWire {
    let c = C as i64;
    let mut port = of.old(0);
    let mut bounds = port.view.bounds.clone();
    bounds[2] = linear(many as i64, &[]);
    let line = 4 * line as i64;
    let page = port.view.cells[0].offset.words[0].1.clone();
    let first = 4 * (half as i64) * many as i64;
    let offset = sum(first, &[(line, dim(5)), (4, dim(2))], &[(line * c, page)]);
    port.view = Hand::view(of.pool, F32, bounds, port.view.guards, offset);
    port.members = sum(0, &[], &[(1, had(0))]);
    port
}

/// The window with the host's words, and the pool of lines.
fn window() -> WindowSeen {
    WindowSeen {
        had: Some(lies(HAD, I32)),
        ..BY.window()
    }
}

fn seen(many: usize) -> PagedSeen {
    PagedSeen {
        pool: lies(BY.pool, U32),
        format: F32,
        powers: None,
        dim: many as u64,
        heads: 1,
        head: many as u64,
        line: Some(LINE as u64),
        window: Some(window()),
        ..BY.seen()
    }
}

/// The three facts of the host's words, for steps of so many rows.
pub(super) fn of_had(rows: usize) -> Vec<AssertWire> {
    let old = |s: i64| {
        [
            (s, of_request(BY.whole, 0, 1)),
            (-s, of_request(BY.starts, 1, 1)),
            (s, of_request(BY.starts, 0, 1)),
            (-s, of_request(BY.low, 0, 0)),
        ]
    };
    let of_rows = |guards, words: &[(i64, WordWire)]| {
        let bounds = vec![linear(0, &[(1, LIVE)]), linear(0, &[(1, REQUESTS)])];
        holds(bounds, guards, sum(0, &[], words))
    };
    let mut some = BY.own(0, 1);
    some.push(sum(-1, &[], &[(1, had(0))]));
    let all = [&[(1, had(0))][..], &old(-1)].concat();
    let alone = [&old(1)[..], &[(-1, had(0))]].concat();
    vec![
        holds(
            vec![linear(rows as i64, &[])],
            vec![],
            sum(0, &[], &[(1, had(0))]),
        ),
        of_rows(BY.own(0, 1), &all),
        of_rows(some, &alone),
    ]
}

fn facts() -> Vec<AssertWire> {
    [BY.facts(), of_had(ROWS)].concat()
}

/// What the check of the window says of such a step.
fn window_said(facts: &Vec<AssertWire>, rows: usize) -> Result<(), &'static str> {
    check_window(facts, &BY.tables(), BY.front(), &window(), rows as u64)
}

const UNSAID: Result<(), &str> =
    Err("a contract that does not say how many old positions a row sees");
const MEMBERS: Result<(), &str> =
    Err("a port with other members than the positions from before this call");
const ELSEWHERE: Result<(), &str> = Err("a port whose numbers stand elsewhere in the pool");

#[test]
fn each_run_of_a_line_is_read_at_its_place() {
    for run in RUNS {
        let (port, s) = (old(&BY, run), seen(run.0));
        assert_eq!(window_of(&port, &s), s.window, "{run:?}");
        assert_eq!(port_said(&port, &BY.count(), &s, run.1), Ok(()), "{run:?}");
        // Another run of the same line, the last number of a line less, and a line's length more.
        let other = port_said(&port, &BY.count(), &s, (run.1 + 1) % 2);
        assert_eq!(other, ELSEWHERE, "{run:?}");
        for line in [LINE - 1, LINE + run.0] {
            let s = PagedSeen {
                line: Some(line as u64),
                ..s
            };
            let said = port_said(&port, &BY.count(), &s, run.1);
            assert!(said.is_err(), "{run:?} of a line of {line}");
        }
    }
    // A run behind the line's end is none.
    let (s, port) = (seen(16), old(&BY, (16, 2)));
    let behind = Err("a pool of pages of another form");
    assert_eq!(port_said(&port, &BY.count(), &s, 2), behind);
}

/// A neighbour's page, and a row late.
#[test]
fn a_line_of_another_page_or_row_is_refused() {
    let s = seen(16);
    let mut port = old(&BY, (16, 0));
    port.view.cells[0].offset.words[0].1.index.constant = 1;
    assert_eq!(port_said(&port, &BY.count(), &s, 0), ELSEWHERE);
    let mut port = old(&BY, (16, 0));
    port.view.cells[0].offset.linear.constant += 4 * LINE as i64;
    assert_eq!(port_said(&port, &BY.count(), &s, 0), ELSEWHERE);
}

#[test]
fn the_hosts_word_counts_the_old_rows_or_nothing_does() {
    let (s, count, run) = (seen(16), BY.count(), (16, 0));
    // The sum, where the module goes by the word, and the word where it goes by the sum.
    let mut port = old(&BY, run);
    port.members = BY.old(0).members;
    assert_eq!(port_said(&port, &count, &s, 0), MEMBERS);
    let by_sum = PagedSeen {
        window: Some(BY.window()),
        ..s
    };
    assert_eq!(port_said(&old(&BY, run), &count, &by_sum, 0), MEMBERS);
    // The word of another table, of the next row, of the row's request; the word twice, one more.
    let lies_of: [fn(&mut AffineWire); 5] = [
        |a| a.words[0].1.buffer = OTHER,
        |a| a.words[0].1.index.constant = 1,
        |a| a.words[0].1.index.terms[0].1 = dim(3),
        |a| a.words[0].0 = 2,
        |a| a.linear.constant = 1,
    ];
    for (k, lie) in lies_of.into_iter().enumerate() {
        let mut port = old(&BY, run);
        lie(&mut port.members);
        assert_eq!(port_said(&port, &count, &s, 0), MEMBERS, "lie {k}");
    }
}

/// **A step of more rows than the window is taken by the host's words**, and by no sum.
#[test]
fn a_step_of_more_rows_than_its_window_is_taken_by_the_hosts_words() {
    assert_eq!(window_said(&facts(), ROWS), Ok(()));
    let more = Err("a step of more rows than its window, which would leave the first of them out");
    let by_sum = check_window(
        &facts(),
        &BY.tables(),
        BY.front(),
        &BY.window(),
        ROWS as u64,
    );
    assert_eq!(by_sum, more);
}

#[test]
fn a_contract_without_one_of_the_three_facts_is_refused() {
    assert_eq!(window_said(&BY.facts(), ROWS), UNSAID);
    for k in 0..3 {
        let mut less = of_had(ROWS);
        less.remove(k);
        let less = [BY.facts(), less].concat();
        assert_eq!(window_said(&less, ROWS), UNSAID, "without fact {k}");
    }
    // The first fact of fewer rows than the step may have.
    let few = [BY.facts(), of_had(ROWS - 1)].concat();
    assert_eq!(window_said(&few, ROWS), UNSAID);
    // The word less than what a row sees: the second fact the wrong way round.
    let mut turned = of_had(ROWS);
    turned[1] = turned[2].clone();
    let turned = [BY.facts(), turned].concat();
    assert_eq!(window_said(&turned, ROWS), UNSAID);
    // The third without its guard would say that no window begins behind the old rows.
    let mut bare = of_had(ROWS);
    if let AssertWire::AllHold { guards, .. } = &mut bare[2] {
        guards.pop();
    }
    let bare = [BY.facts(), bare].concat();
    assert_eq!(window_said(&bare, ROWS), UNSAID);
}

/// The facts of another table than the port's words.
#[test]
fn facts_of_other_words_are_refused() {
    let other = WindowSeen {
        had: Some(lies(OTHER, I32)),
        ..window()
    };
    let (t, front) = (BY.tables(), BY.front());
    assert_eq!(
        check_window(&facts(), &t, front, &other, ROWS as u64),
        UNSAID
    );
    let late = WindowSeen {
        had: Some(Lies {
            first: 4,
            ..lies(HAD, I32)
        }),
        ..window()
    };
    assert_eq!(
        check_window(&facts(), &t, front, &late, ROWS as u64),
        UNSAID
    );
}
