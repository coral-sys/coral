//! The two joins of a step whose rows four H100s share, a quarter each: the sum of all parts, each
//! row on its owner alone, and the rows of all owners on every card. Each contract whole, at each
//! size of a step, against one written here by hand; and what a mistake between the cards makes of
//! it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod hand;

use coral_kernel_h100::contracts::rows::collective::{gather_rows_join, sum_to_owner_join};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::normal::normal;
use hand::*;
use VarWire::Dim;

/// The rows that a card owns, by the row of the text; four cards have the step's.
const OWN: [i64; 4] = [128, 256, 512, 1024];
const CARDS: i64 = 4;
const WIDTH: i64 = 4096;
/// The bytes of a row: bf16.
const ROW: i64 = 2 * WIDTH;
/// How many rows are live, and of the gather how many card `q` has.
const LIVE: ParamIxWire = ParamIxWire(7);
const COUNTS: [ParamIxWire; 4] = [
    ParamIxWire(9),
    ParamIxWire(10),
    ParamIxWire(11),
    ParamIxWire(12),
];

/// One call of all cards: card `q` gives its buffer `q` from byte `from[0]` on for each card in
/// front of it, gets buffer `4 + q` from `from[1]` on, and says `count` numbers.
fn call(from: [i64; 2], count: i64) -> Vec<LaunchWire> {
    let one = |q: i64| LaunchWire {
        kernel: 0,
        rank: q as u64,
        device: 0,
        digest: vec![],
        grid: vec![number(1); 3],
        block: vec![number(1); 3],
        peer: None,
        args: vec![
            pointer(q as u64, q * from[0]),
            pointer((CARDS + q) as u64, q * from[1]),
            long(count),
        ],
        comm: Some(0),
    };
    (0..CARDS).map(one).collect()
}

/// `n` rows of buffer `b`, one an item.
fn rows(b: i64, n: LinearWire, written: bool) -> ViewWire {
    view(
        b as u64,
        &[n, size(1), size(WIDTH)],
        with(sum(0, &[(ROW, Dim(0)), (2, Dim(2))]), &[]),
        2,
        0,
        written,
    )
}

/// Row `t` is one of card `q`, which owns `own` of them.
fn owned(q: i64, own: i64) -> Vec<AffineWire> {
    vec![
        with(sum(-q * own, &[(1, Dim(0))]), &[]),
        with(sum((q + 1) * own - 1, &[(-1, Dim(0))]), &[]),
    ]
}

/// The sum of the four parts of `4 * own` rows: buffers 0 to 3 are the parts, 4 to 7 each card's
/// room for all rows, of which it gets its own.
fn to_owner(own: i64) -> ContractWire {
    let all_rows = CARDS * own;
    let mine = |q: i64, n: LinearWire| ViewWire {
        guards: owned(q, own),
        ..rows(CARDS + q, n, true)
    };
    // That the step has as many rows as four cards own is a fact of the sizes, both ways.
    let sizes = [all(&[], &[], number(0)), all(&[], &[], number(0))];
    ContractWire {
        events: vec![EventWire {
            launches: call([0, own * ROW], all_rows * WIDTH),
            preds: vec![],
            reads: (0..CARDS).map(|q| rows(q, size(all_rows), false)).collect(),
            writes: (0..CARDS).map(|q| mine(q, size(all_rows))).collect(),
            int_pre: sizes.into_iter().chain(within(LIVE, 0, all_rows)).collect(),
            int_post: vec![],
        }],
        items: with(live(LIVE), &[]),
        inputs: (0..CARDS)
            .map(|q| PortWire {
                view: rows(q, live(LIVE), false),
                members: number(1),
                zero: vec![],
                mirror: None,
                pin: None,
            })
            .collect(),
        body: vec![BodyNodeWire {
            op: 0,
            args: (0..4).map(OperandWire::Input).collect(),
            len: number(WIDTH),
        }],
        outputs: (0..CARDS)
            .map(|q| OutputWire {
                view: mine(q, live(LIVE)),
                source: OperandWire::Body(0),
                live: owned(q, own),
                pin: None,
            })
            .collect(),
    }
}

/// The rows of all owners on every card: one item, whose port `q` has the rows of card `q` as
/// members, at their places among all.
fn to_all(own: i64) -> ContractWire {
    let members = |b: i64, q: i64, written| {
        let at = with(sum(q * own * ROW, &[(ROW, Dim(1)), (2, Dim(2))]), &[]);
        view(
            b as u64,
            &[size(1), live(COUNTS[q as usize]), size(WIDTH)],
            at,
            2,
            0,
            written,
        )
    };
    ContractWire {
        events: vec![EventWire {
            launches: call([own * ROW, 0], own * WIDTH),
            preds: vec![],
            reads: (0..CARDS)
                .map(|q| rows(q, size(CARDS * own), false))
                .collect(),
            writes: (0..CARDS)
                .map(|q| rows(CARDS + q, size(CARDS * own), true))
                .collect(),
            int_pre: COUNTS.iter().flat_map(|c| within(*c, 0, own)).collect(),
            int_post: vec![],
        }],
        items: number(1),
        inputs: (0..CARDS)
            .map(|q| PortWire {
                view: members(q, q, false),
                members: with(live(COUNTS[q as usize]), &[]),
                zero: vec![],
                mirror: None,
                pin: None,
            })
            .collect(),
        body: vec![],
        outputs: (0..CARDS)
            .flat_map(|q| (0..CARDS).map(move |card| (q, card)))
            .map(|(q, card)| OutputWire {
                view: members(CARDS + card, q, true),
                source: OperandWire::Input(q as u64),
                live: vec![],
                pin: None,
            })
            .collect(),
    }
}

fn sorted(c: ContractWire) -> ContractWire {
    normal(c).expect("sorted")
}

/// Both contracts of row `nth` of the text, beside those written by hand.
fn made(nth: usize) -> [(&'static str, ContractWire, ContractWire); 2] {
    let own = OWN[nth];
    let steps = usize::try_from(CARDS * own).expect("rows");
    let sum = sum_to_owner_join::variant(nth, LIVE, steps)
        .and_then(|r| r.contract())
        .expect("the sum");
    let [a, b, c, d] = COUNTS;
    let gather = gather_rows_join::variant(nth, a, b, c, d)
        .and_then(|r| r.contract())
        .expect("the gather");
    // The rows of the last mixing go by the same call: what differs is the operator that made them.
    let last = gather_rows_join::variant(nth + OWN.len(), a, b, c, d)
        .and_then(|r| r.contract())
        .expect("the last gather");
    assert_eq!(last, gather, "the two gathers of {own} rows a card");
    [("sum", sum, to_owner(own)), ("gather", gather, to_all(own))]
}

#[test]
fn each_join_by_rows_is_the_one_written_by_hand_at_every_size() {
    for (nth, own) in OWN.iter().enumerate() {
        for (name, mine, hand) in made(nth) {
            assert_eq!(
                differ(&sorted(mine), &sorted(hand)),
                [""; 0],
                "{name}, {own} rows a card"
            );
        }
    }
}

/// A step of another size than four cards own has no sum: its rows would go to other owners than
/// the call's.
#[test]
fn a_step_of_another_size_is_refused() {
    let facts = |steps: usize| {
        let of = sum_to_owner_join::variant(0, LIVE, steps).and_then(|r| r.contract());
        of.map(|c| c.events[0].int_pre.clone())
    };
    let never = |f: &AssertWire| matches!(f, AssertWire::AllHold { bounds, conclusion, .. } if bounds.is_empty() && conclusion.linear.terms.is_empty() && conclusion.linear.constant < 0);
    assert!(!facts(512).expect("a contract").iter().any(never));
    for steps in [128, 511, 1024] {
        assert!(
            facts(steps).map_or(true, |all| all.iter().any(never)),
            "{steps} rows"
        );
    }
}

/// What cards can get wrong between them, each found at its field.
#[test]
fn a_mistake_between_the_cards_is_named() {
    type Mistake = (usize, fn(&mut ContractWire), &'static str);
    let mistakes: [Mistake; 11] = [
        // Card 2's result: the rows of card 1; one row more, in front and behind; no word on whose
        // they are.
        (0, |c| c.outputs[2].live = owned(1, 128), "output 2"),
        (
            0,
            |c| c.outputs[2].view.guards[0].linear.constant += 1,
            "output 2",
        ),
        (
            0,
            |c| c.outputs[2].view.guards[1].linear.constant += 1,
            "output 2",
        ),
        (0, |c| c.outputs[2].live.clear(), "output 2"),
        // Card 2 may write a row of card 3; every row; its part lands on card 0's rows.
        (
            0,
            |c| c.events[0].writes[2].guards[1].linear.constant += 1,
            "write",
        ),
        (0, |c| c.events[0].writes[2].guards.clear(), "write"),
        (
            0,
            |c| c.events[0].launches[2].args[1] = pointer(6, 0),
            "argument 1",
        ),
        // Card 3's rows from card 2; at card 2's places; more rows than it has; on card 1 the rows
        // of card 0 where card 3's belong.
        (1, |c| c.inputs[3].view.cells[0].buffer.0 = 2, "port 3"),
        (
            1,
            |c| c.inputs[3].view.cells[0].offset.linear.constant -= 128 * ROW,
            "port 3",
        ),
        (
            1,
            |c| c.inputs[3].members = with(live(COUNTS[2]), &[]),
            "port 3",
        ),
        (
            1,
            |c| c.outputs[13].source = OperandWire::Input(0),
            "output 13",
        ),
    ];
    for (nth, change, field) in mistakes {
        let (name, mut mine, hand) = made(0)[nth].clone();
        change(&mut mine);
        let found = differ(&sorted(mine), &sorted(hand));
        assert!(
            found.iter().any(|f| f.contains(field)),
            "{name}: {field} is not in {found:?}"
        );
    }
}
