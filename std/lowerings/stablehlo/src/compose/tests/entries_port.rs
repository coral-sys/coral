//! The check of a port over the entries of a request's closed blocks
//! ([`crate::checked::entries`]): the runs of an entry in two arrays are taken, one of them with
//! two entries in a line, and a port that reads another run, another request's entries or another
//! number of them is refused by its name.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, Hand, LIVE, REQUESTS};
use super::own_rows::of_request;
use super::paged_window::{asked_of, lies, BY, OTHER};
use crate::checked::entries::{check_entries_port, EntriesSeen, RunSeen};
use crate::ir::Element::{self, Bf16, F32, I32, U16, U32};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

/// Entries of a page, pages of a list, of the pool, and requests.
const EACH: i64 = 4;
const LISTED: i64 = 3;
const PAGES: u64 = 6;
/// The arrays of the entries, their table of pages, and how many blocks are closed at each row.
const WORDS: BufferIxWire = BufferIxWire(40);
const TURNED: BufferIxWire = BufferIxWire(41);
const TABLE: BufferIxWire = BufferIxWire(42);
const CLOSED: BufferIxWire = BufferIxWire(43);

fn seen() -> EntriesSeen {
    EntriesSeen {
        table: lies(TABLE, I32),
        starts: lies(BY.starts, I32),
        closed: lies(CLOSED, I32),
        rows: 0,
        served: 1,
        requests: 2,
        listed: LISTED as u64,
        pages: PAGES,
        page: EACH as u64,
    }
}

/// A run: its array, the array's elements, the format, the numbers of an entry there, the first of
/// the run and how many.
const RUNS: [(BufferIxWire, Element, Element, [u64; 3]); 3] = [
    (WORDS, U32, F32, [12, 0, 8]),
    (WORDS, U32, F32, [12, 8, 2]),
    (TURNED, U16, Bf16, [6, 0, 6]),
];

fn run(
    (array, bits, of, [wide, first, many]): (BufferIxWire, Element, Element, [u64; 3]),
) -> RunSeen {
    RunSeen {
        array: lies(array, bits),
        of,
        wide,
        first,
        many,
    }
}

/// The port over it, as the contracts write it.
fn port((array, _, of, laid): (BufferIxWire, Element, Element, [u64; 3])) -> PortWire {
    let [wide, first, many] = laid.map(|n| n as i64);
    let bytes = of.bytes() as i64;
    let count = || of_request(CLOSED, 0, 0);
    let mut guards = BY.own(0, 3);
    guards.push(sum(-1, &[(-1, dim(1))], &[(1, count())]));
    for s in [1, -1] {
        guards.push(sum(
            0,
            &[(s, dim(1)), (-s * EACH, dim(4)), (-s, dim(5))],
            &[],
        ));
    }
    let bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(LISTED * EACH, &[]),
        linear(many, &[]),
        linear(0, &[(1, REQUESTS)]),
        linear(LISTED, &[]),
        linear(EACH, &[]),
    ];
    let page = word(
        TABLE,
        WordKindWire::I32,
        0,
        &[(LISTED, dim(3)), (1, dim(4))],
    );
    let line = wide * bytes;
    let place = [(line, dim(5)), (bytes, dim(2))];
    let offset = sum(first * bytes, &place, &[(line * EACH, page)]);
    PortWire {
        view: Hand::view(array, of, bounds, guards, offset),
        members: sum(0, &[], &[(1, count())]),
        zero: vec![],
        mirror: None,
        pin: Some(PinWire {
            guards: BY.own(0, 3),
            count: linear(0, &[(1, REQUESTS)]),
        }),
    }
}

fn said(port: &PortWire, t: &EntriesSeen, x: &RunSeen) -> Result<(), &'static str> {
    asked_of(|asked| check_entries_port(asked, port, t, x))
}

const ELSEWHERE: Result<(), &str> = Err("a port whose numbers stand elsewhere in the entries");
const CONDITIONS: Result<(), &str> = Err("a port over entries with other conditions than the five");
const MEMBERS: Result<(), &str> = Err("a port with other members than the row's closed blocks");

#[test]
fn each_run_of_an_entry_is_read_at_its_place() {
    for of in RUNS {
        assert_eq!(said(&port(of), &seen(), &run(of)), Ok(()), "{of:?}");
        let x = run(of);
        let beside = RunSeen {
            first: x.first + 1,
            ..x
        };
        let wider = RunSeen {
            wide: x.wide + 1,
            ..x
        };
        for other in [beside, wider] {
            assert_eq!(said(&port(of), &seen(), &other), ELSEWHERE, "{of:?}");
        }
        let more = RunSeen {
            many: x.many + 1,
            ..x
        };
        let sizes = Err("a port over entries with other sizes");
        assert_eq!(said(&port(of), &seen(), &more), sizes);
    }
    let other = Err("a port that reads another array than the entries'");
    assert_eq!(said(&port(RUNS[0]), &seen(), &run(RUNS[2])), other);
}

#[test]
fn a_port_by_other_tables_is_refused() {
    let (of, x) = (port(RUNS[0]), run(RUNS[0]));
    let with = |change: fn(&mut EntriesSeen)| {
        let mut t = seen();
        change(&mut t);
        said(&of, &t, &x)
    };
    assert_eq!(with(|t| t.table = lies(OTHER, I32)), ELSEWHERE);
    assert_eq!(with(|t| t.starts = lies(OTHER, I32)), CONDITIONS);
    assert_eq!(with(|t| t.closed = lies(OTHER, I32)), CONDITIONS);
    let sizes = Err("a port over entries with other sizes");
    assert_eq!(with(|t| t.listed += 1), sizes);
    assert_eq!(with(|t| t.page += 1), sizes);
    let rows = Err("a port over entries with other rows or requests");
    assert_eq!(with(|t| t.rows = 1), rows);
}

#[test]
fn a_port_with_a_condition_changed_is_refused() {
    let (t, x) = (seen(), run(RUNS[0]));
    let with = |change: fn(&mut PortWire)| {
        let mut of = port(RUNS[0]);
        change(&mut of);
        said(&of, &t, &x)
    };
    for k in 0..5 {
        let mut of = port(RUNS[0]);
        of.view.guards.remove(k);
        assert_eq!(said(&of, &t, &x), CONDITIONS, "{k}");
        let mut of = port(RUNS[0]);
        of.view.guards[k].linear.constant += 1;
        assert_eq!(said(&of, &t, &x), CONDITIONS, "{k}");
    }
    // One entry more than there are closed blocks: the one that the next closing row writes.
    assert_eq!(with(|p| p.members.linear.constant = 1), MEMBERS);
    let pin = Err("a pin that does not ask that the row is one of the request");
    let without = |p: &mut PortWire| {
        p.pin.as_mut().expect("a pin").guards.pop();
    };
    assert_eq!(with(without), pin);
    let none = Err("a port over entries without a pin");
    assert_eq!(with(|p| p.pin = None), none);
}
