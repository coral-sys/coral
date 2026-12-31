use super::*;
use coral_plan_schema::data::{CellWire, NodeIdWire, WordKindWire};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};

const STARTS: u64 = 5;
/// The entry where the table of starts begins in its buffer, an upload block.
const AT: i64 = 40;

fn lin(constant: i64, terms: &[(i64, u64)]) -> LinearWire {
    LinearWire {
        constant,
        terms: terms.iter().map(|(k, d)| (*k, VarWire::Dim(*d))).collect(),
        stride_terms: vec![],
    }
}

fn word(linear: LinearWire, k: i64, buffer: u64, index: LinearWire) -> AffineWire {
    let word = WordWire {
        buffer: BufferIxWire(buffer),
        index,
        kind: WordKindWire::I32,
    };
    AffineWire {
        linear,
        words: vec![(k, word)],
    }
}

fn count(p: u64) -> LinearWire {
    LinearWire {
        constant: 0,
        terms: vec![(1, VarWire::Param(ParamIxWire(p)))],
        stride_terms: vec![],
    }
}

/// A state of 3 rows (coordinate 4) of 8 channels (2). It belongs to the batch row (3) whose piece,
/// the run of token rows that one request has in the batch, holds token row 0. It lies in unit
/// `table[r]`, if flag `r` is 1.
fn pinned(table: u64) -> (ViewWire, PinWire) {
    let own = vec![
        word(lin(0, &[(1, 0)]), -1, STARTS, lin(AT, &[(1, 3)])),
        word(lin(-1, &[(-1, 0)]), 1, STARTS, lin(AT + 1, &[(1, 3)])),
    ];
    let has = word(lin(-1, &[]), 1, 9, lin(0, &[(1, 3)]));
    let cell = CellWire {
        buffer: BufferIxWire(0),
        offset: word(lin(0, &[(2, 2), (16, 4)]), 48, table, lin(0, &[(1, 3)])),
        width: 2,
    };
    let view = ViewWire {
        rank: 5,
        bounds: vec![count(1), lin(1, &[]), lin(8, &[]), count(2), lin(3, &[])],
        guards: own.iter().cloned().chain([has]).collect(),
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: lin(0, &[]),
    };
    (
        view,
        PinWire {
            guards: own,
            count: count(2),
        },
    )
}

fn named(index: AffineWire, pin: Option<PinWire>) -> TargetWire {
    let plain = |linear| AffineWire {
        linear,
        words: vec![],
    };
    let node = NodeIdWire {
        base: NodeIxWire(7),
        sub: 0,
    };
    TargetWire {
        node,
        group: plain(lin(-3, &[])),
        index,
        element: plain(lin(0, &[(1, 2), (8, 4)])),
        pin,
    }
}

fn port() -> (PortWire, TargetWire) {
    let (view, pin) = pinned(6);
    let start = word(lin(0, &[]), 1, STARTS, lin(AT, &[(1, 3)]));
    let members = AffineWire {
        linear: lin(1, &[]),
        words: vec![],
    };
    (
        PortWire {
            view,
            members,
            zero: vec![],
            mirror: None,
            pin: Some(pin.clone()),
        },
        named(start, Some(pin)),
    )
}

fn output() -> (OutputWire, TargetWire) {
    let (mut view, pin) = pinned(8);
    let last = word(lin(1, &[(1, 0)]), -1, STARTS, lin(AT + 1, &[(1, 3)]));
    // A contract's view has the live guards too, before the others.
    view.guards.insert(0, last.clone());
    let row = AffineWire {
        linear: lin(0, &[(1, 0)]),
        words: vec![],
    };
    (
        OutputWire {
            view,
            source: OperandWire::Body(0),
            live: vec![last],
            pin: Some(pin),
        },
        named(row, None),
    )
}

/// The batch row takes the token row's place, the coordinates after it move up by one, and the pin
/// and its two guards are gone.
#[test]
fn a_pieces_state_is_one_a_batch_row() {
    let ((p, at), (o, to)) = (port(), output());
    for (fact, table, index) in [
        (
            found(&p, &at),
            6,
            word(lin(0, &[]), 1, STARTS, lin(AT, &[(1, 0)])),
        ),
        (
            left(&o, &to),
            8,
            word(lin(-1, &[]), 1, STARTS, lin(AT + 1, &[(1, 0)])),
        ),
    ] {
        let Some(AssertWire::Stores { view, target }) = fact else {
            panic!("no fact")
        };
        assert_eq!(
            (view.rank, view.bounds),
            (4, vec![count(2), lin(1, &[]), lin(8, &[]), lin(3, &[])])
        );
        assert_eq!(view.guards, [word(lin(-1, &[]), 1, 9, lin(0, &[(1, 0)]))]);
        assert_eq!(
            view.cells[0].offset,
            word(lin(0, &[(2, 2), (16, 3)]), 48, table, lin(0, &[(1, 0)]))
        );
        assert_eq!((target.index, target.pin), (index, None));
        assert_eq!(target.element.linear, lin(0, &[(1, 2), (8, 3)]));
    }
}

/// Planted: the start of the next piece, one row after a start, a name without a word, a view whose
/// cell or guard moves with the token row, and a pin on a view without the pinned coordinate.
#[test]
fn a_port_that_is_no_pieces_start_has_no_fact() {
    let why = |change: &dyn Fn(&mut PortWire, &mut TargetWire)| {
        let (mut p, mut t) = port();
        change(&mut p, &mut t);
        found(&p, &t).is_some()
    };
    assert!(why(&|_, _| {}));
    assert!(!why(&|_, t| t.index.words[0].1.index.constant += 1));
    assert!(!why(&|_, t| t.index.linear.constant = 1));
    assert!(!why(&|_, t| t.index.words.clear()));
    assert!(!why(&|p, _| p.view.cells[0]
        .offset
        .linear
        .terms
        .push((4, VarWire::Dim(0)))));
    assert!(!why(&|p, _| p.view.guards.push(word(
        lin(0, &[(1, 0)]),
        1,
        9,
        lin(0, &[(1, 3)])
    ))));
    assert!(!why(&|p, _| p.view.bounds.truncate(3)));
}

/// Planted: an output that every row writes, one that the row before the last writes, one whose
/// guard has the wrong sign, one whose guard reads the piece's own start, and one with a further
/// guard on the token row.
#[test]
fn an_output_that_is_not_the_last_rows_has_no_fact() {
    let why = |change: &dyn Fn(&mut OutputWire)| {
        let (mut o, t) = output();
        change(&mut o);
        left(&o, &t).is_some()
    };
    assert!(why(&|_| {}));
    assert!(!why(&|o| o.live.clear()));
    assert!(!why(&|o| o.live[0].linear.constant = 2));
    assert!(!why(&|o| o.live[0].words[0].0 = 1));
    assert!(!why(&|o| o.live[0].words[0].1.index.constant = AT));
    assert!(!why(&|o| o.live.push(o.live[0].clone())));
}

/// An output that is live only in row `j` of each piece, in the unit that word `4 r + j` of its
/// table names.
fn step_output(j: i64) -> (OutputWire, TargetWire) {
    let (mut o, t) = output();
    let start = lin(AT, &[(1, 3)]);
    o.live = vec![
        word(lin(-j, &[(1, 0)]), -1, STARTS, start.clone()),
        word(lin(j, &[(-1, 0)]), 1, STARTS, start),
    ];
    let rest = o.view.guards.split_off(1);
    o.view.guards = o.live.iter().cloned().chain(rest).collect();
    o.view.cells[0].offset.words[0].1.index = lin(j, &[(4, 3)]);
    (o, t)
}

/// The state after row `j` is named by the piece's first row plus `j`, and the fact covers only the
/// pieces that have such a row.
#[test]
fn a_state_after_each_row_is_named_by_that_row() {
    for j in 0..4 {
        let (o, t) = step_output(j);
        let Some(AssertWire::Stores { view, target }) = left(&o, &t) else {
            panic!("no fact for row {j}")
        };
        assert_eq!(
            target.index,
            word(lin(j, &[]), 1, STARTS, lin(AT, &[(1, 0)]))
        );
        assert_eq!(
            (view.rank, &view.bounds[0], target.pin),
            (4, &count(2), None)
        );
        assert_eq!(view.cells[0].offset.words[0].1.index, lin(j, &[(4, 0)]));
        let mut there = word(lin(-1 - j, &[]), 1, STARTS, lin(AT + 1, &[(1, 0)]));
        there.words.push((
            -1,
            word(lin(0, &[]), 1, STARTS, lin(AT, &[(1, 0)])).words[0]
                .1
                .clone(),
        ));
        assert_eq!(
            view.guards,
            [word(lin(-1, &[]), 1, 9, lin(0, &[(1, 0)])), there],
            "row {j}"
        );
    }
}

/// A further live guard says which requests have such a state. If it is about the batch row, it
/// stays with the fact, after the fact's own guards. If it is about the token row, there is no
/// fact. The state after the last row comes after all others.
#[test]
fn a_guard_on_the_request_stays_with_the_fact() {
    let of = |d| word(lin(2, &[]), 1, STARTS, lin(AT, &[(1, d)]));
    let guards = |(mut o, t): (OutputWire, TargetWire), more: AffineWire| {
        o.live.push(more.clone());
        o.view.guards.insert(0, more);
        left(&o, &t).map(|fact| match fact {
            AssertWire::Stores { view, .. } => view.guards,
            _ => panic!("no value"),
        })
    };
    for (o, own) in [(step_output(2), 2), (output(), 1)] {
        let got = guards(o.clone(), of(3)).expect("a fact");
        assert_eq!((got.len(), got.last()), (own + 1, Some(&of(0))));
        assert_eq!(
            guards(o, word(lin(2, &[(1, 0)]), 1, STARTS, lin(AT, &[(1, 3)]))),
            None
        );
    }
    let place = |(o, t): (OutputWire, TargetWire)| step(&left(&o, &t).expect("a fact")).0;
    assert_eq!(
        [
            place(step_output(0)),
            place(step_output(3)),
            place(output())
        ],
        [0, 3, i64::MAX]
    );
}

/// Planted: two guards for two different rows, the two in the other order, one that reads the next
/// piece's start, a row before the first, and one guard alone.
#[test]
fn an_output_that_is_of_no_one_row_has_no_fact() {
    let why = |change: &dyn Fn(&mut OutputWire)| {
        let (mut o, t) = step_output(2);
        change(&mut o);
        left(&o, &t).is_some()
    };
    assert!(why(&|_| {}));
    assert!(!why(&|o| o.live[0].linear.constant -= 1));
    assert!(!why(&|o| o.live.reverse()));
    assert!(!why(&|o| o.live[1].words[0].1.index.constant += 1));
    assert!(!why(&|o| (
        o.live[0].linear.constant,
        o.live[1].linear.constant
    ) = (1, -1)));
    assert!(!why(&|o| o.live.truncate(1)));
}

/// The buffer of the table that names a row inside a piece, before its last.
const CUT: u64 = 11;

/// An output that is live only in the row before the one that entry `r + 1` of [`CUT`] names.
fn mid_prompt_output() -> (OutputWire, TargetWire) {
    let (mut o, t) = output();
    let cut = lin(1, &[(1, 3)]);
    o.live = vec![
        word(lin(1, &[(1, 0)]), -1, CUT, cut.clone()),
        word(lin(-1, &[(-1, 0)]), 1, CUT, cut),
    ];
    let rest = o.view.guards.split_off(1);
    o.view.guards = o.live.iter().cloned().chain(rest).collect();
    (o, t)
}

/// The state is named by the table's row minus one, and the fact covers only the pieces that have a
/// row there. It comes before the state after the last row.
#[test]
fn a_state_on_the_way_is_named_by_its_table() {
    let ((o, t), (last, to)) = (mid_prompt_output(), output());
    let fact = left(&o, &t).unwrap_or_else(|| panic!("no fact"));
    assert!(
        step(&fact) < step(&left(&last, &to).unwrap_or_else(|| panic!("no fact of the last row")))
    );
    let AssertWire::Stores { view, target } = fact else {
        panic!("another fact")
    };
    let cut = lin(1, &[(1, 0)]);
    assert_eq!(
        (target.index, target.pin),
        (word(lin(-1, &[]), 1, CUT, cut.clone()), None)
    );
    let mut there = word(lin(-1, &[]), 1, CUT, cut);
    there.words.push((
        -1,
        word(lin(0, &[]), 1, STARTS, lin(AT, &[(1, 0)])).words[0]
            .1
            .clone(),
    ));
    assert_eq!(
        view.guards,
        [word(lin(-1, &[]), 1, 9, lin(0, &[(1, 0)])), there]
    );
}

/// Planted: the named row itself, two entries of the table, the two guards in the other order, and
/// the tables of the pieces' own first rows and next starts.
#[test]
fn an_output_on_the_way_of_no_one_row_has_no_fact() {
    let why = |change: &dyn Fn(&mut OutputWire)| {
        let (mut o, t) = mid_prompt_output();
        change(&mut o);
        left(&o, &t).is_some()
    };
    let by = |o: &mut OutputWire, buffer: u64, at: i64| {
        for g in &mut o.live {
            (g.words[0].1.buffer, g.words[0].1.index.constant) = (BufferIxWire(buffer), at);
        }
    };
    assert!(why(&|_| {}));
    assert!(!why(&|o| (
        o.live[0].linear.constant,
        o.live[1].linear.constant
    ) = (0, 0)));
    assert!(!why(&|o| o.live[0].words[0].1.index.constant += 1));
    assert!(!why(&|o| o.live.reverse()));
    assert!(!why(&|o| by(o, STARTS, AT)));
    assert!(!why(&|o| by(o, STARTS, AT + 1)));
}
