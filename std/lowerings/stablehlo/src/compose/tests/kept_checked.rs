//! **The attention over the last kept rows, held against its contract** (`check_attend_window`), in
//! the unit that makes the rows ([`super::kept_own_rows`]): the served text is taken, each row for
//! itself and in groups, and a contract that asks something else is refused by name.
use super::super::view::{linear, sum};
use super::by_hand::{Hand, LIVE};
use super::kept_own_rows::{step, HAD, SLOTS};
use super::kept_read::{Seats, WIDTH};
use super::paged_window::{By as Whole, OTHER};
use super::window::{ofs, By, M, ROWS, W};
use crate::checked::attend_window::NOT_TIED;
use crate::checked::unit::Unchecked;
use coral_plan_schema::data::*;

/// The same step with the row that is rounded made by a node: what a port brings is no value whose
/// numbers the check knows by a node.
fn with_a_made_row(h: &mut Hand) {
    let moved = |a: &mut OperandWire| match a {
        OperandWire::Body(b) => *b += 1,
        OperandWire::Extended { body, .. } => *body += 1,
        _ => {}
    };
    let row = h.contract.body[0].args[0].clone();
    for node in &mut h.contract.body {
        for a in &mut node.args {
            if *a == row {
                *a = OperandWire::Body(0);
            } else {
                moved(a);
            }
        }
    }
    for o in &mut h.contract.outputs {
        moved(&mut o.source);
    }
    let n = WIDTH as u64;
    h.node("coral/add", &[n, 2, 0], &[row.clone(), row], WIDTH as i64);
    let made = h.contract.body.pop().expect("the row");
    h.contract.body.insert(0, made);
}

/// The facts of `grouped_rows` that [`Seats::facts`] leaves out: no number is below -1, none names
/// a row that is not live, and a row that is not live has no seat.
fn ranges(seats: &Seats) -> Vec<AssertWire> {
    let [start, single, seat] = seats.tables();
    let says = |bound, conclusion| AssertWire::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion,
    };
    let two = || linear(2, &[]);
    let least = |t| sum(1, &[], &[(1, ofs(t, 0, 0))]);
    let live = |t| sum(-1, &[(1, LIVE)], &[(-1, ofs(t, 0, 0))]);
    let mut dead = ofs(seat, 0, 0);
    dead.index.terms.push((1, LIVE));
    vec![
        says(two(), least(start)),
        says(two(), live(start)),
        says(two(), least(single)),
        says(two(), live(single)),
        says(linear(ROWS as i64, &[]), least(seat)),
        says(
            linear(ROWS as i64, &[(-1, LIVE)]),
            sum(-1, &[], &[(-1, dead)]),
        ),
    ]
}

/// Requests that the table of pages has a row for.
const HELD: i64 = 3;

/// What a whole contract says of the step's tables, as the kernels' own parts write it, where the
/// step does not say it already: whose the rows are, how long the requests are, and their pages.
fn with_all_tables(h: &mut Hand, by: &By) {
    h.params.push((HELD, HELD));
    let all = Whole {
        pool: OTHER,
        table: by.table,
        listed: by.listed,
        starts: by.starts,
        slots: SLOTS,
        whole: by.lens,
        first: by.first,
        low: by.low,
        sees: by.window,
        lists: M,
    };
    // How many old positions a row sees is no less than 0, for rows that are not live too.
    h.event().int_pre.push(AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(ROWS as i64, &[])],
        guards: vec![],
        conclusion: sum(0, &[], &[(1, ofs(HAD, 0, 0))]),
    });
    for fact in all.facts() {
        if !h.event().int_pre.contains(&fact) {
            h.event().int_pre.push(fact);
        }
    }
}

fn contract(grouped: bool) -> (Hand, By) {
    let (mut h, by) = step(W, true, false);
    with_all_tables(&mut h, &by);
    if grouped {
        let seats = Seats::new(&mut h);
        h.event().int_pre.extend(seats.facts(&by));
        h.event().int_pre.extend(ranges(&seats));
    }
    with_a_made_row(&mut h);
    (h, by)
}

/// What the check has against the attention, which is the last node, where the text of `own` is
/// held against `asked`.
fn said(own: &Hand, asked: &Hand) -> Vec<Unchecked> {
    let last = format!("Node({},", own.contract.body.len() - 1);
    let all = own.checked_as_told(asked, 1, |_| {});
    let of = |x: &Unchecked| {
        let x = format!("{x:?}").replace(' ', "");
        x.starts_with(&last) || x.starts_with("Unit")
    };
    all.into_iter().filter(of).collect()
}

/// The attention is refused in these words.
fn refused(grouped: bool, why: &str, change: impl FnOnce(&mut Hand, &By)) {
    let (own, by) = contract(grouped);
    let mut asked = own.clone();
    change(&mut asked, &by);
    let all = format!("{:?}", said(&own, &asked));
    assert!(all.contains(why), "{why}: {all}");
}

/// The attention of a hand's contract.
fn attention(h: &mut Hand) -> &mut BodyNodeWire {
    h.contract.body.last_mut().expect("the attention")
}

#[test]
fn a_row_for_itself_and_rows_in_groups_are_taken() {
    for grouped in [false, true] {
        let (own, _) = contract(grouped);
        assert_eq!(said(&own, &own), [], "{grouped}");
    }
}

/// The text in groups, held against the same unit whose operands are ports over the whole window:
/// nothing ties its rows, so a neighbour's row may be no number.
#[test]
fn a_text_in_groups_of_a_unit_that_ties_no_rows_is_refused() {
    refused(true, NOT_TIED, |h, _| {
        for a in &mut attention(h).args[2..] {
            if let OperandWire::Extended { init, .. } = a {
                *a = OperandWire::Input(*init);
            }
        }
    });
}

/// Each part goes on with another node, or reads other numbers of the line.
#[test]
fn an_attention_to_other_parts_of_a_row_is_refused() {
    for part in 0..3 {
        refused(
            false,
            "the store has other rows than those of the node",
            |h, _| {
                if let OperandWire::Extended { body, .. } = &mut attention(h).args[2 + part] {
                    *body = 0;
                }
            },
        );
    }
    let place = "a port whose numbers stand elsewhere in the pool";
    refused(false, place, |h, _| {
        let OperandWire::Extended { init, .. } = attention(h).args[3] else {
            panic!("old rows and then the step's own");
        };
        h.contract.inputs[init as usize].view.cells[0]
            .offset
            .linear
            .constant += 1;
    });
    // Scales whose bytes stand for themselves.
    refused(false, "numbers of another format", |h, _| {
        let OperandWire::Extended { init, .. } = attention(h).args[3] else {
            panic!("old rows and then the step's own");
        };
        h.contract.inputs[init as usize].view.codec = 10;
    });
}

/// Each fact about the groups that is left out is missed.
#[test]
fn groups_of_which_too_little_is_said_are_refused() {
    let (own, _) = contract(true);
    let (single, _) = contract(false);
    let known = single.contract.events[0].int_pre.len();
    let all = own.contract.events[0].int_pre.len();
    let mut missed = 0;
    for k in known..all {
        let mut asked = own.clone();
        asked.event().int_pre.remove(k);
        let said = format!("{:?}", said(&own, &asked));
        let named = ["group", "seat", "single row"]
            .iter()
            .any(|w| said.contains(w));
        missed += usize::from(named);
        assert!(named || said == "[]", "fact {k}: {said}");
    }
    // Three of them the program rests on nowhere: that a group's first row is none before the front
    // of its rows, and that a single row is its own front, in both directions.
    assert_eq!(missed + 3, all - known, "of {}", all - known);
}

/// The packed row has to be a node's: of a port the check knows no number.
#[test]
fn a_rounded_row_that_no_node_has_is_refused() {
    let (mut own, by) = step(W, true, false);
    with_all_tables(&mut own, &by);
    let all = format!("{:?}", said(&own, &own));
    let why = "a packed row that no node of the unit has before the rounding";
    assert!(all.contains(why), "{all}");
}
