//! The checks of a step that reads through a window, over a pool whose front pages may have left:
//! the port, the facts of the tables and those of the window are taken, and each wrong one is
//! refused by its name. The facts are written as `slid_slots` and `attend_slid` of the kernel parts
//! say them.
use super::super::view::{linear, sum, word};
use super::attention::{C, M, P};
use super::by_hand::{dim, Hand, LIVE, PAGES, REQUESTS};
use super::own_rows::{of_request, KV};
use crate::checked::asked::Asked;
use crate::checked::attended::step::{check_step, Front, TablesSeen};
use crate::checked::bytes::named::Lies;
use crate::checked::paged::window::{check_window, front_of_port, window_of};
use crate::checked::paged::{check_paged_port, PagedSeen, WindowSeen};
use crate::ir::Element::{self, Bf16, I32, I64, U16};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};

/// Requests that the tables have, rows of a step, and positions that a row sees.
pub(super) const TABLED: usize = 2;
pub(super) const ROWS: usize = 4;
pub(super) const W: usize = 5;
/// How many requests the table of pages has.
const HELD: VarWire = VarWire::Param(ParamIxWire(3));

/// The tables of a step. The last three are given to no program.
#[derive(Clone, Copy)]
pub(super) struct By {
    pub pool: BufferIxWire,
    pub table: BufferIxWire,
    pub listed: BufferIxWire,
    pub starts: BufferIxWire,
    pub slots: BufferIxWire,
    pub whole: BufferIxWire,
    pub first: BufferIxWire,
    pub low: BufferIxWire,
    /// Positions that a row sees.
    pub sees: usize,
    /// Pages that a request's list has room for.
    pub lists: usize,
}

pub(super) const BY: By = By {
    pool: BufferIxWire(3),
    table: BufferIxWire(4),
    listed: BufferIxWire(5),
    starts: BufferIxWire(6),
    slots: BufferIxWire(7),
    whole: BufferIxWire(20),
    first: BufferIxWire(21),
    low: BufferIxWire(22),
    sees: W,
    lists: M,
};
/// A buffer of nobody's.
pub(super) const OTHER: BufferIxWire = BufferIxWire(77);

pub(super) fn lies(buffer: BufferIxWire, element: Element) -> Lies {
    Lies {
        buffer,
        first: 0,
        element,
    }
}

pub(super) fn holds(
    bounds: Vec<LinearWire>,
    guards: Vec<AffineWire>,
    conclusion: AffineWire,
) -> AssertWire {
    AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

impl By {
    /// Row `t` is one of request `r`'s.
    pub(super) fn own(&self, t: u64, r: u64) -> Vec<AffineWire> {
        vec![
            sum(0, &[(1, dim(t))], &[(-1, of_request(self.starts, 0, r))]),
            sum(-1, &[(-1, dim(t))], &[(1, of_request(self.starts, 1, r))]),
        ]
    }

    /// `sign` times how far the row's position is behind the first that it sees, and `more`.
    fn behind(&self, sign: i64, more: i64, (t, r): (u64, u64)) -> AffineWire {
        let words = [
            (sign, of_request(self.whole, 0, r)),
            (-sign, of_request(self.starts, 1, r)),
            (-sign, of_request(self.low, 0, t)),
        ];
        sum(more, &[(sign, dim(t))], &words)
    }

    /// The port over the positions of a row's window from before the step.
    pub(super) fn old(&self, half: i64) -> PortWire {
        let c = C as i64;
        let before = [
            (1, of_request(self.whole, 0, 3)),
            (-1, of_request(self.starts, 1, 3)),
            (1, of_request(self.starts, 0, 3)),
            (-1, of_request(self.low, 0, 0)),
        ];
        let mut guards = self.own(0, 3);
        guards.push(sum(-1, &[(-1, dim(1))], &before));
        for s in [1, -1] {
            let terms = [(s, dim(1)), (-s * c, dim(4)), (-s, dim(5))];
            let words = [
                (s, of_request(self.low, 0, 0)),
                (-s * c, of_request(self.first, 0, 3)),
            ];
            guards.push(sum(0, &terms, &words));
        }
        let listed = [(1, of_request(self.listed, 0, 3))];
        guards.push(sum(-1, &[(-c, dim(4)), (-1, dim(5))], &listed));
        let bounds = vec![
            linear(0, &[(1, LIVE)]),
            linear(self.sees as i64, &[]),
            linear(KV as i64, &[]),
            linear(0, &[(1, REQUESTS)]),
            linear(self.lists as i64, &[]),
            linear(c, &[]),
        ];
        let position = 4 * KV as i64;
        let entry = [(self.lists as i64, dim(3)), (1, dim(4))];
        let page = word(self.table, WordKindWire::I32, 0, &entry);
        let place = [(position, dim(5)), (2, dim(2))];
        let offset = sum(half * 2 * KV as i64, &place, &[(position * c, page)]);
        PortWire {
            view: Hand::view(self.pool, Bf16, bounds, guards, offset),
            members: sum(0, &[], &before),
            zero: vec![],
            mirror: None,
            pin: Some(PinWire {
                guards: self.own(0, 3),
                count: linear(0, &[(1, REQUESTS)]),
            }),
        }
    }

    /// How many positions the row sees, its own among them.
    pub(super) fn count(&self) -> AffineWire {
        self.behind(1, 1, (0, 3))
    }

    /// What the contract says of whose the rows are, how long the requests are, and their pages.
    pub(super) fn of_requests(&self) -> Vec<AssertWire> {
        let first =
            |more: i64, terms: &[(i64, VarWire)]| word(self.starts, WordKindWire::I32, more, terms);
        let all = || vec![linear(TABLED as i64, &[])];
        let mut said = vec![];
        for sign in [1, -1] {
            said.push(holds(vec![], vec![], sum(0, &[], &[(sign, first(0, &[]))])));
            for last in [first(0, &[(1, REQUESTS)]), first(TABLED as i64, &[])] {
                let ends = sum(0, &[(-sign, LIVE)], &[(sign, last)]);
                said.push(holds(vec![], vec![], ends));
            }
        }
        let (here, next) = (of_request(self.starts, 0, 0), of_request(self.starts, 1, 0));
        let rise = sum(0, &[], &[(1, next), (-1, here.clone())]);
        said.push(holds(all(), vec![], sum(0, &[], &[(1, here)])));
        said.push(holds(all(), vec![], rise));
        let long = of_request(self.listed, 0, 0);
        said.push(holds(all(), vec![], sum(0, &[], &[(1, long.clone())])));
        let most = sum((self.lists * C) as i64, &[], &[(-1, long)]);
        said.push(holds(all(), vec![], most));
        let page = word(self.table, WordKindWire::I32, 0, &[(1, dim(0))]);
        let words = || vec![linear(0, &[(self.lists as i64, HELD)])];
        said.push(holds(words(), vec![], sum(0, &[], &[(1, page.clone())])));
        said.push(holds(
            words(),
            vec![],
            sum(-1, &[(1, PAGES)], &[(-1, page)]),
        ));
        // The table of pages has a row for each request.
        let rows = sum(-(TABLED as i64), &[(1, HELD)], &[]);
        said.push(holds(vec![], vec![], rows));
        said
    }

    /// What it says of the pages that left, and of where the rows are stored.
    pub(super) fn of_places(&self) -> Vec<AssertWire> {
        let (c, m) = (C as i64, self.lists as i64);
        let live = || vec![linear(0, &[(1, REQUESTS)])];
        let listed = |s: i64| {
            let words = [
                (s, of_request(self.listed, 0, 0)),
                (-s, of_request(self.whole, 0, 0)),
                (s * c, of_request(self.first, 0, 0)),
            ];
            holds(live(), vec![], sum(0, &[], &words))
        };
        let old = [
            (1, of_request(self.whole, 0, 0)),
            (-1, of_request(self.starts, 1, 0)),
            (1, of_request(self.starts, 0, 0)),
            (-c, of_request(self.first, 0, 0)),
        ];
        let page = |r: u64, p: u64| {
            let at = [(m, dim(r)), (1, dim(p))];
            word(self.table, WordKindWire::I32, 0, &at)
        };
        let slot = word(self.slots, WordKindWire::I64, 0, &[(1, dim(0))]);
        let there = sum(0, &[], &[(1, slot.clone())]);
        let mut at_own = self.own(0, 1);
        let words = [
            (c, of_request(self.first, 0, 1)),
            (-1, of_request(self.whole, 0, 1)),
            (1, of_request(self.starts, 1, 1)),
        ];
        at_own.push(sum(0, &[(c, dim(2)), (1, dim(3)), (-1, dim(0))], &words));
        let words = [
            (1, of_request(self.whole, 0, 1)),
            (-1, of_request(self.starts, 1, 1)),
            (-c, of_request(self.first, 0, 1)),
        ];
        at_own.push(sum(0, &[(1, dim(0)), (-c, dim(2)), (-1, dim(3))], &words));
        let is = |s: i64| {
            let bounds = vec![
                linear(0, &[(1, LIVE)]),
                linear(0, &[(1, REQUESTS)]),
                linear(m, &[]),
                linear(c, &[]),
            ];
            let words = [(s, slot.clone()), (-s * c, page(1, 2))];
            holds(bounds, at_own.clone(), sum(0, &[(-s, dim(3))], &words))
        };
        vec![
            listed(1),
            listed(-1),
            holds(live(), vec![], sum(0, &[], &old)),
            is(1),
            is(-1),
            AssertWire::Apart {
                left: FamilyWire {
                    rank: 1,
                    bounds: vec![linear(0, &[(1, LIVE)])],
                    guards: vec![there.clone()],
                    value: there,
                },
                right: FamilyWire {
                    rank: 3,
                    bounds: vec![linear(0, &[(1, REQUESTS)]), linear(m, &[]), linear(c, &[])],
                    guards: vec![sum(-1, &[(-c, dim(1)), (-1, dim(2))], &old)],
                    value: sum(0, &[(1, dim(2))], &[(c, page(0, 1))]),
                },
            },
        ]
    }

    /// And what of the first position that a row sees.
    pub(super) fn of_window(&self) -> Vec<AssertWire> {
        let (c, w) = (C as i64, self.sees as i64);
        let of_rows = |guards, conclusion| {
            let bounds = vec![linear(0, &[(1, LIVE)]), linear(0, &[(1, REQUESTS)])];
            holds(bounds, guards, conclusion)
        };
        let low = of_request(self.low, 0, 0);
        let mut begins = self.own(0, 1);
        begins.push(sum(-1, &[], &[(1, low.clone())]));
        let on_a_page = [(1, low.clone()), (-c, of_request(self.first, 0, 1))];
        let first = sum(0, &[], &[(1, of_request(self.first, 0, 0))]);
        vec![
            holds(
                vec![linear(0, &[(1, LIVE)])],
                vec![],
                sum(0, &[], &[(1, low)]),
            ),
            holds(vec![linear(0, &[(1, REQUESTS)])], vec![], first),
            of_rows(self.own(0, 1), sum(0, &[], &on_a_page)),
            of_rows(self.own(0, 1), self.behind(-1, w - 1, (0, 1))),
            of_rows(begins, self.behind(1, 1 - w, (0, 1))),
        ]
    }

    pub(super) fn facts(&self) -> Vec<AssertWire> {
        [self.of_requests(), self.of_places(), self.of_window()].concat()
    }

    pub(super) fn tables(&self) -> TablesSeen {
        TablesSeen {
            lens: lies(self.listed, I32),
            starts: lies(self.starts, I32),
            table: lies(self.table, I32),
            slots: lies(self.slots, I64),
            rows: 0,
            served: 1,
            pages: 2,
            requests: TABLED as u64,
            listed: self.lists as u64,
            page: C as u64,
        }
    }

    pub(super) fn window(&self) -> WindowSeen {
        WindowSeen {
            low: lies(self.low, I32),
            first: lies(self.first, I32),
            whole: lies(self.whole, I32),
            had: None,
            size: self.sees as u64,
        }
    }

    pub(super) fn front(&self) -> Front {
        Front {
            whole: lies(self.whole, I32),
            first: lies(self.first, I32),
        }
    }

    /// The pool and the tables, of two key heads.
    pub(super) fn seen(&self) -> PagedSeen {
        PagedSeen {
            pool: lies(self.pool, U16),
            format: Bf16,
            powers: None,
            table: lies(self.table, I32),
            lens: lies(self.listed, I32),
            starts: lies(self.starts, I32),
            rows: 0,
            served: 1,
            requests: TABLED as u64,
            listed: self.lists as u64,
            pages: P as u64,
            page: C as u64,
            dim: KV as u64,
            heads: 2,
            head: KV as u64 / 2,
            line: None,
            window: Some(self.window()),
        }
    }
}

/// What the port's check says, where the module has `s`.
pub(super) fn port_said(
    port: &PortWire,
    count: &AffineWire,
    s: &PagedSeen,
    half: u64,
) -> Result<(), &'static str> {
    asked_of(|asked| check_paged_port(asked, port, count, s, half))
}

/// What a check says that is asked of a contract without a port of its own.
pub(super) fn asked_of(
    check: impl FnOnce(Asked<'_>) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    let d = Hand::new(4, 0).deployment();
    let event = &d.contracts[0].events[0];
    let asked = Asked {
        contract: &d.contracts[0],
        launch: &event.launches[0],
        facts: &event.int_pre,
        codecs: &d.policy.codecs,
        ops: &d.policy.ops,
    };
    check(asked)
}

const NO_CONDITION: Result<(), &str> =
    Err("a port over a pool of pages with a condition that is none of the five");

#[test]
fn a_port_through_a_window_is_taken_and_names_its_tables() {
    let s = BY.seen();
    assert_eq!(port_said(&BY.old(0), &BY.count(), &s, 0), Ok(()));
    assert_eq!(window_of(&BY.old(0), &s), Some(BY.window()));
    // The keys' port is none of the values.
    assert_eq!(
        port_said(&BY.old(1), &BY.count(), &s, 0),
        Err("a port whose numbers stand elsewhere in the pool")
    );
}

#[test]
fn a_port_by_other_tables_than_the_windows_is_refused() {
    let (s, count) = (BY.seen(), BY.count());
    // The whole lengths where the program is given the listed ones, and the other way round.
    let whole = By {
        listed: BY.whole,
        ..BY
    };
    assert_eq!(port_said(&whole.old(0), &count, &s, 0), NO_CONDITION);
    let listed = By {
        whole: BY.listed,
        ..BY
    };
    assert_eq!(port_said(&listed.old(0), &count, &s, 0), NO_CONDITION);
    // The pages that left, and the first position, of another step.
    let left = By { first: OTHER, ..BY };
    assert_eq!(port_said(&left.old(0), &count, &s, 0), NO_CONDITION);
    let low = By { low: OTHER, ..BY };
    assert_eq!(port_said(&low.old(0), &count, &s, 0), NO_CONDITION);
    // The same tables a word late.
    let mut late = s;
    late.window.as_mut().expect("a window").first.first = 4;
    assert_eq!(port_said(&BY.old(0), &count, &late, 0), NO_CONDITION);
    // The page counted from the request's first, as if none had left.
    let mut all = BY.old(0);
    for guard in &mut all.view.guards[3..5] {
        guard.words.truncate(1);
    }
    assert_eq!(port_said(&all, &count, &s, 0), NO_CONDITION);
}

#[test]
fn a_port_with_a_condition_or_a_count_less_is_refused() {
    let (s, count) = (BY.seen(), BY.count());
    let one_less = Err("a port over a pool of pages without one of the five conditions");
    for gone in 2..6 {
        let mut port = BY.old(0);
        port.view.guards.remove(gone);
        assert_eq!(
            port_said(&port, &count, &s, 0),
            one_less,
            "condition {gone}"
        );
    }
    // A count of all positions, not of those that the row sees.
    let mut all = count.clone();
    all.words.pop();
    assert_eq!(
        port_said(&BY.old(0), &all, &s, 0),
        Err("an operand that does not end at the row's own position")
    );
    let mut members = BY.old(0);
    members.members.words.pop();
    assert_eq!(
        port_said(&members, &count, &s, 0),
        Err("a port with other members than the positions from before this call")
    );
    // A wider window than the module's, and a port without one.
    let mut wide = BY.old(0);
    wide.view.bounds[1].constant += 1;
    assert_eq!(
        port_said(&wide, &count, &s, 0),
        Err("a port over a pool of pages with other sizes")
    );
    let plain = PagedSeen { window: None, ..s };
    assert!(port_said(&BY.old(0), &count, &plain, 0).is_err());
}

#[test]
fn the_tables_of_a_step_whose_front_pages_left_are_taken() {
    let (facts, t) = (BY.facts(), BY.tables());
    assert_eq!(check_step(&facts, &t, Some(BY.front())), Ok(()));
    let w = BY.window();
    assert_eq!(
        check_window(&facts, &t, BY.front(), &w, ROWS as u64),
        Ok(())
    );
}

/// The finder of a storing step reads the front pages off the port of its pool: with them the facts
/// are taken, and without them, as of a port that sees the whole text, they are refused.
#[test]
fn the_front_of_a_step_is_read_off_its_port() {
    let (facts, t) = (BY.facts(), BY.tables());
    let front = front_of_port(&BY.old(1), &t.starts, t.page).expect("front pages");
    assert_eq!(
        (front.whole, front.first),
        (BY.front().whole, BY.front().first)
    );
    assert_eq!(check_step(&facts, &t, Some(front)), Ok(()));
    let whole = front_of_port(&super::own_rows::BY.old(1), &t.starts, t.page);
    assert!(whole.is_none());
    let long = Err("a contract that does not say how long the requests are");
    assert_eq!(check_step(&facts, &t, whole), long);
    // The port of another step's window: its front pages are not those of the facts.
    let other = By { first: OTHER, ..BY };
    let front = front_of_port(&other.old(1), &t.starts, t.page);
    assert_eq!(check_step(&facts, &t, front), long);
}

#[test]
fn tables_that_the_facts_do_not_speak_of_are_refused() {
    let (facts, t, front) = (BY.facts(), BY.tables(), BY.front());
    let long = Err("a contract that does not say how long the requests are");
    // The kernel is given the whole lengths: each row would lie `first[r]` pages too late.
    let whole = TablesSeen {
        lens: lies(BY.whole, I32),
        ..t
    };
    assert_eq!(check_step(&facts, &whole, Some(front)), long);
    // As if no page had left.
    assert_eq!(check_step(&facts, &t, None), long);
    // The pages that left are another array's, or a word late.
    for first in [
        lies(OTHER, I32),
        Lies {
            first: 4,
            ..front.first
        },
    ] {
        let other = Front { first, ..front };
        assert_eq!(check_step(&facts, &t, Some(other)), long);
    }
    // The slots, or the pages, of the step's other store.
    let slots = TablesSeen {
        slots: lies(OTHER, I64),
        ..t
    };
    assert_eq!(
        check_step(&facts, &slots, Some(front)),
        Err("a contract that does not say where the rows of a request are stored")
    );
    let table = TablesSeen {
        table: lies(OTHER, I32),
        ..t
    };
    assert_eq!(
        check_step(&facts, &table, Some(front)),
        Err("a contract that does not say that the pages are the pool's")
    );
}

#[test]
fn a_contract_that_leaves_a_fact_of_the_window_out_is_refused() {
    let (facts, t, front, w) = (BY.facts(), BY.tables(), BY.front(), BY.window());
    let (requests, places) = (BY.of_requests().len(), BY.of_places().len());
    let without = |k: usize| {
        let mut less = facts.clone();
        less.remove(k);
        less
    };
    for k in 0..places {
        let less = without(requests + k);
        assert!(check_step(&less, &t, Some(front)).is_err(), "place {k}");
    }
    for k in 0..BY.of_window().len() {
        let less = without(requests + places + k);
        assert_eq!(check_step(&less, &t, Some(front)), Ok(()));
        assert_eq!(
            check_window(&less, &t, front, &w, ROWS as u64),
            Err("a contract that does not say what a row sees through its window"),
            "window {k}"
        );
    }
}

/// A row's window has to begin before the step, so a step of more rows than the window is refused,
/// though each fact is there; one of just as many is taken.
#[test]
fn a_step_of_more_rows_than_its_window_is_refused_by_name() {
    let (facts, t, front, w) = (BY.facts(), BY.tables(), BY.front(), BY.window());
    assert_eq!(check_window(&facts, &t, front, &w, W as u64), Ok(()));
    let more = Err("a step of more rows than its window, which would leave the first of them out");
    assert_eq!(check_window(&facts, &t, front, &w, W as u64 + 1), more);
    let large = WindowSeen { size: 512, ..w };
    assert_eq!(check_window(&facts, &t, front, &large, 1_000), more);
}
