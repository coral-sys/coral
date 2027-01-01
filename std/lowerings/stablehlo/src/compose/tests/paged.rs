//! The check of a port over a pool of pages: the port and the count of a step that attends to its
//! own rows are taken, in any order of their terms, and each lie about them is refused by its name.
use super::attention::{C, M, P};
use super::by_hand::Hand;
use super::own_rows::{By, BY, KV};
use crate::checked::asked::Asked;
use crate::checked::bytes::named::Lies;
use crate::checked::paged::{check_paged_port, PagedSeen};
use crate::ir::Element::{self, Bf16, I32, U16};
use coral_plan_schema::data::{AffineWire, PortWire};
use coral_plan_schema::ids::BufferIxWire;

fn lies(buffer: BufferIxWire, element: Element) -> Lies {
    Lies {
        buffer,
        first: 0,
        element,
    }
}

/// The pool and the tables of `by`, as the module has them.
fn seen(by: &By) -> PagedSeen {
    PagedSeen {
        pool: lies(by.pool, U16),
        format: Bf16,
        powers: None,
        table: lies(by.table, I32),
        lens: lies(by.lens, I32),
        starts: lies(by.starts, I32),
        rows: 0,
        served: 1,
        requests: 3,
        listed: M as u64,
        pages: P as u64,
        page: C as u64,
        dim: KV as u64,
        heads: 1,
        head: KV as u64,
        line: None,
        window: None,
    }
}

/// What the check says of the port and the count, where the module has `s`.
fn said(port: &PortWire, count: &AffineWire, s: &PagedSeen, half: u64) -> Result<(), &'static str> {
    let d = Hand::new(4, 0).deployment();
    let event = &d.contracts[0].events[0];
    let asked = Asked {
        contract: &d.contracts[0],
        launch: &event.launches[0],
        facts: &event.int_pre,
        codecs: &d.policy.codecs,
        ops: &d.policy.ops,
    };
    check_paged_port(asked, port, count, s, half)
}

#[test]
fn the_old_rows_of_a_step_are_taken() {
    for half in [0, 1] {
        let port = BY.old(half);
        assert_eq!(said(&port, &BY.count(), &seen(&BY), half as u64), Ok(()));
    }
}

#[test]
fn no_order_of_the_terms_is_asked() {
    let (mut port, mut count) = (BY.old(1), BY.count());
    port.view.guards.reverse();
    port.members.words.reverse();
    count.words.reverse();
    let pin = port.pin.as_mut().expect("a pin");
    pin.guards.reverse();
    for guard in &mut port.view.guards {
        guard.linear.terms.reverse();
        guard.words.reverse();
    }
    port.view.cells[0].offset.linear.terms.reverse();
    assert_eq!(said(&port, &count, &seen(&BY), 1), Ok(()));
}

#[test]
fn each_lie_is_refused_by_its_name() {
    let (honest, count, s) = (BY.old(0), BY.count(), seen(&BY));
    let elsewhere = Err("a port whose numbers stand elsewhere in the pool");
    let no_condition = Err("a port over a pool of pages with a condition that is none of the five");
    // The keys for the values, and the other way round.
    assert_eq!(said(&honest, &count, &s, 1), elsewhere);
    assert_eq!(said(&BY.old(1), &count, &s, 0), elsewhere);
    // Another pool, another list of pages.
    let other = BufferIxWire(77);
    assert_eq!(
        said(&By { pool: other, ..BY }.old(0), &count, &s, 0),
        Err("a port that reads another pool")
    );
    assert_eq!(
        said(&By { table: other, ..BY }.old(0), &count, &s, 0),
        elsewhere
    );
    // Another array's lengths, or this one's a word late; another array's first rows.
    assert_eq!(
        said(&By { lens: other, ..BY }.old(0), &count, &s, 0),
        no_condition
    );
    let mut late = s;
    late.lens.first = 4;
    assert_eq!(said(&honest, &count, &late, 0), no_condition);
    assert_eq!(
        said(
            &By {
                starts: other,
                ..BY
            }
            .old(0),
            &count,
            &s,
            0
        ),
        no_condition
    );
    // A count that is one late, and one by other lengths.
    let ends = Err("an operand that does not end at the row's own position");
    let mut one_late = count.clone();
    one_late.linear.constant += 1;
    assert_eq!(said(&honest, &one_late, &s, 0), ends);
    assert_eq!(
        said(&honest, &By { lens: other, ..BY }.count(), &s, 0),
        ends
    );
    // Members up to the row's own position, which this call only makes.
    let mut own = honest.clone();
    own.members = count.clone();
    assert_eq!(
        said(&own, &count, &s, 0),
        Err("a port with other members than the positions from before this call")
    );
    // Any position of the request's list, live or not; a pin on any row.
    let mut any = honest.clone();
    any.view.guards.remove(2);
    assert_eq!(
        said(&any, &count, &s, 0),
        Err("a port over a pool of pages without one of the five conditions")
    );
    let mut loose = honest.clone();
    loose.pin.as_mut().expect("a pin").guards.pop();
    assert_eq!(
        said(&loose, &count, &s, 0),
        Err("a pin that does not ask that the row is one of the request")
    );
    // Pages of another length, and lists of another.
    let mut sizes = s;
    sizes.page = 2 * C as u64;
    assert!(said(&honest, &count, &sizes, 0).is_err());
    let mut lists = s;
    lists.listed = M as u64 + 1;
    assert!(said(&honest, &count, &lists, 0).is_err());
    let mut rows = s;
    rows.rows = 1;
    assert_eq!(
        said(&honest, &count, &rows, 0),
        Err("a port over a pool of pages with other rows or requests")
    );
}
