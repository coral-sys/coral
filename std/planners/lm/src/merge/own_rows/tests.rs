//! **What a row reads through a port that is cut, member by member**, against the port as it was:
//! steps of four requests are laid out as tables of words, and every term is worked out on them. A
//! look at the form of a term sees none of the faults that this finds.
use super::*;
use coral_plan_schema::ids::NodeIxWire;

const KV: BufferIxWire = BufferIxWire(0);
/// The step's tables lie one behind the other in one buffer, as the host sends them: `APART` words
/// from one to the next.
const TABLES: BufferIxWire = BufferIxWire(1);
const APART: i64 = 1000;
/// The most members that a port says it has.
const WINDOW: i64 = 8;
const STARTS: u64 = 1;
const LENS: u64 = 2;
/// The first position in a window, and how many members were there before the step.
const LOW: u64 = 3;
const HAD: u64 = 4;
const CLOSED: u64 = 5;
const BEFORE: u64 = 6;
/// The same of another window and of blocks of another length.
const OTHER_LOW: u64 = 7;
const OTHER_HAD: u64 = 8;
const OTHER_BEFORE: u64 = 9;
/// Pages that a request has given back: `P * gone <= old` holds of it as of blocks of `P`.
const GONE: u64 = 10;

fn word(table: u64, more: i64, d: u64) -> WordWire {
    WordWire {
        buffer: TABLES,
        index: term(APART * table as i64 + more, &[(1, d)], vec![]).linear,
        kind: WordKindWire::I32,
    }
}

fn node() -> NodeIdWire {
    NodeIdWire {
        base: NodeIxWire(7),
        sub: 0,
    }
}

/// A step: for each request its positions before it, and its rows.
struct Step {
    old: [i64; 4],
    rows: [i64; 4],
}

impl Step {
    fn start(&self, r: usize) -> i64 {
        self.rows[..r].iter().sum()
    }

    /// The request of row `t` and its position there.
    fn place(&self, t: i64) -> (i64, i64) {
        let r = (0..4).rfind(|r| self.start(*r) <= t).expect("a request");
        (r as i64, self.old[r] + t - self.start(r))
    }

    /// Word `i` of the tables, with a window of `w` rows and blocks of `k`.
    fn word(&self, (w, k): (i64, i64), i: i64) -> i64 {
        let (table, i) = (i / APART, i % APART);
        let r = i as usize;
        let low = |w: i64| (self.place(i).1 + 1 - w).max(0);
        let had = |w: i64| (self.old[self.place(i).0 as usize] - low(w)).max(0);
        match table as u64 {
            STARTS => self.start(r),
            LENS => self.old[r] + self.rows[r],
            LOW => low(w),
            HAD => had(w),
            CLOSED => (self.place(i).1 + 1) / k,
            BEFORE => self.old[r] / k,
            OTHER_LOW => low(3 * w),
            OTHER_HAD => had(3 * w),
            OTHER_BEFORE => self.old[r] / (2 * k),
            _ => panic!("table {table}"),
        }
    }

    fn at(&self, by: (i64, i64), a: &AffineWire, at: &[i64]) -> i64 {
        let linear = |l: &LinearWire| {
            let of = |(k, v): &(i64, VarWire)| match v {
                VarWire::Dim(d) => k * at[*d as usize],
                v => panic!("{v:?}"),
            };
            l.constant + l.terms.iter().map(of).sum::<i64>()
        };
        let words = a.words.iter();
        linear(&a.linear)
            + words
                .map(|(k, w)| k * self.word(by, linear(&w.index)))
                .sum::<i64>()
    }
}

fn pin() -> PinWire {
    let start = |more| word(STARTS, more, REQUEST);
    PinWire {
        guards: vec![
            term(0, &[(1, ITEM)], vec![(-1, start(0))]),
            term(-1, &[(-1, ITEM)], vec![(1, start(1))]),
        ],
        count: term(4, &[], vec![]).linear,
    }
}

fn target(index: AffineWire, pin: Option<PinWire>) -> TargetWire {
    TargetWire {
        node: node(),
        group: term(0, &[(1, REQUEST)], vec![]),
        index,
        element: term(0, &[(1, 2)], vec![]),
        pin,
    }
}

/// A port with these members, of which `room` is the guard, and the names that they have.
fn port(members: AffineWire, room: AffineWire, index: AffineWire) -> (PortWire, TargetWire) {
    let mut guards = pin().guards;
    guards.push(room);
    let cell = CellWire {
        buffer: KV,
        offset: term(0, &[(4, MEMBER)], vec![]),
        width: 4,
    };
    let view = ViewWire {
        rank: 6,
        bounds: vec![
            term(0, &[], vec![]).linear,
            term(WINDOW, &[], vec![]).linear,
        ],
        guards,
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: term(0, &[], vec![]).linear,
    };
    let port = PortWire {
        view,
        members,
        zero: vec![],
        mirror: None,
        pin: Some(pin()),
    };
    (port, target(index, Some(pin())))
}

/// The last rows of a request up to the row's own, from `low` on, or all of them.
fn rows_from(low: Option<u64>) -> (PortWire, TargetWire) {
    let mut words = vec![(1, word(LENS, 0, REQUEST)), (-1, word(STARTS, 1, REQUEST))];
    let low = low.map(|b| word(b, 0, ITEM));
    words.extend(low.iter().map(|w| (-1, w.clone())));
    let from = low.into_iter().map(|w| (1, w)).collect();
    port(
        term(1, &[(1, ITEM)], words.clone()),
        term(0, &[(1, ITEM), (-1, MEMBER)], words),
        term(0, &[(1, MEMBER)], from),
    )
}

/// The entries of the blocks of `k` positions that are closed at the row's own.
fn closed(k: i64) -> (PortWire, TargetWire) {
    let words = vec![(1, word(CLOSED, 0, ITEM))];
    port(
        term(0, &[], words.clone()),
        term(-1, &[(-1, MEMBER)], words),
        term(k - 1, &[(k, MEMBER)], vec![]),
    )
}

fn fact((guards, conclusion): Said) -> AssertWire {
    AssertWire::AllHold {
        rank: 2,
        bounds: vec![],
        guards,
        conclusion,
    }
}

fn reads<'a>(first: &'a WordWire, low: Option<&'a WordWire>) -> Reads<'a> {
    Reads {
        len: word(LENS, 0, REQUEST),
        first,
        low,
    }
}

/// What a part asks for that reads through a window and by blocks of `k`: the facts of its own
/// words, behind those of the other window, the other blocks and the pages given back.
fn facts(k: i64) -> Vec<AssertWire> {
    let first = word(STARTS, 0, REQUEST);
    let (low, other) = (word(LOW, 0, ITEM), word(OTHER_LOW, 0, ITEM));
    let whole = || reads(&first, None);
    let gone = before_facts(&whole(), k, &word(GONE, 0, EACH_REQUEST));
    let mut all = vec![gone[0].clone(), gone[2].clone()];
    let of_other = word(OTHER_BEFORE, 0, EACH_REQUEST);
    all.extend(before_facts(&whole(), 2 * k, &of_other));
    all.extend(had_facts(
        &reads(&first, Some(&other)),
        &word(OTHER_HAD, 0, ROW),
    ));
    all.extend(had_facts(&reads(&first, Some(&low)), &word(HAD, 0, ROW)));
    all.extend(before_facts(&whole(), k, &word(BEFORE, 0, EACH_REQUEST)));
    let of_closed = vec![
        (1, word(LENS, 0, ITS_REQUEST)),
        (-1, word(STARTS, 1, ITS_REQUEST)),
        (-k, word(CLOSED, 0, ROW)),
    ];
    all.push((whole().own_row(), term(1, &[(1, ROW)], of_closed)));
    all.into_iter().map(fact).collect()
}

fn unit() -> BindingWire {
    BindingWire {
        body_nodes: vec![node()],
        item_group: konst(ROWS_OF_THE_STEP),
        item_index: term(0, &[(1, ITEM)], vec![]),
        inputs: vec![],
        outputs: vec![],
    }
}

fn kept(by_block: bool) -> Vec<Kept> {
    vec![Kept {
        at: vec![KV],
        node: node(),
        body: 3,
        at_pin: by_block.then(pin),
    }]
}

/// The members that row `t` has at the port: the position that each is named by. Panics where the
/// port does not show them, or shows one more.
fn shown(s: &Step, by: (i64, i64), p: &PortWire, t: &TargetWire, row: i64) -> Vec<i64> {
    let r = s.place(row).0;
    let point = |j: i64| [row, j, 0, r];
    let n = s.at(by, &p.members, &point(0));
    let there = |j: &i64| {
        let mut guards = p.view.guards.iter();
        guards.all(|g| s.at(by, g, &point(*j)) >= 0)
    };
    assert_eq!(
        (0..n).collect::<Vec<_>>(),
        (0..200).filter(there).collect::<Vec<_>>()
    );
    (0..n).map(|j| s.at(by, &t.index, &point(j))).collect()
}

/// Every row of some steps reads the same positions through the cut port and behind it. How many
/// it takes from the step's own rows, and how many rows take none.
fn same_members(by: (i64, i64), (p, t): &(PortWire, TargetWire), by_block: bool) -> (usize, usize) {
    let (cut, goes_on) = split(p, t, &unit(), &kept(by_block), &facts(by.1), None).expect("a cut");
    assert_eq!(goes_on.body, 3);
    let (mut own, mut none) = (0, 0);
    for (old, rows) in [
        ([0, 3, 14, 40], [1, 1, 1, 1]),
        ([0, 3, 14, 40], [6, 2, 13, 1]),
        ([7, 8, 0, 9], [1, 40, 30, 2]),
    ] {
        let s = Step { old, rows };
        for row in 0..rows.iter().sum() {
            let (r, _) = s.place(row);
            let mut now = shown(&s, by, &cut, t, row);
            assert!(
                now.iter().all(|j| *j < old[r as usize]),
                "one of the step's own"
            );
            let at = [row, 0, 0, r];
            let n = s.at(by, &goes_on.count, &at);
            let last = s.at(by, &goes_on.own.last, &at);
            let behind = n - now.len() as i64;
            for j in (0..behind).rev() {
                let item = last - goes_on.own.every as i64 * j;
                assert!((0..=row).contains(&item), "row {row} takes from row {item}");
                let (of, position) = s.place(item);
                assert_eq!(of, r, "row {row} takes from another request");
                now.push(position);
            }
            own += behind as usize;
            none += usize::from(behind == 0);
            assert_eq!(
                now,
                shown(&s, by, p, t, row),
                "row {row} of {old:?} and {rows:?}"
            );
        }
    }
    (own, none)
}

#[test]
fn a_cut_port_and_the_steps_own_rows_are_what_the_port_was() {
    let (all, none) = same_members((8, 4), &rows_from(None), false);
    assert!(all > 0 && none == 0);
    for w in [1, 4, 8, 32] {
        let (all, none) = same_members((w, 4), &rows_from(Some(LOW)), false);
        assert!(all > 0 && none == 0, "{w}");
    }
    for k in [4, 8] {
        let (all, none) = same_members((8, k), &closed(k), true);
        assert!(all > 0 && none > 0, "{k}: rows of both kinds");
    }
}

/// The word of the count is that of the port's own window and blocks, and not one of which the part
/// asks for the same with other words.
#[test]
fn the_count_is_the_ports_own_word() {
    let cut = |(p, t): (PortWire, TargetWire), by_block| {
        split(&p, &t, &unit(), &kept(by_block), &facts(4), None)
            .expect("a cut")
            .0
            .members
    };
    let is = |w| term(0, &[], vec![(1, w)]);
    assert_eq!(cut(rows_from(Some(LOW)), false), is(word(HAD, 0, ITEM)));
    let other = rows_from(Some(OTHER_LOW));
    assert_eq!(cut(other, false), is(word(OTHER_HAD, 0, ITEM)));
    assert_eq!(cut(closed(4), true), is(word(BEFORE, 0, REQUEST)));
}

/// Without any one of the facts on its word a port is not cut. A text from its first position on
/// needs none, nor does a window that no step is longer than.
#[test]
fn a_count_that_the_facts_do_not_give_is_refused() {
    let first = word(STARTS, 0, REQUEST);
    let low = word(LOW, 0, ITEM);
    let of_window = had_facts(&reads(&first, Some(&low)), &word(HAD, 0, ROW));
    let of_blocks = before_facts(&reads(&first, None), 4, &word(BEFORE, 0, EACH_REQUEST));
    let without = |said: &Said, (p, t): (PortWire, TargetWire), by_block| {
        let mut all = facts(4);
        let n = all.len();
        all.retain(|f| *f != fact(said.clone()));
        assert_eq!(all.len() + 1, n);
        split(&p, &t, &unit(), &kept(by_block), &all, None).map(|_| ())
    };
    for said in &of_window {
        assert_eq!(
            without(said, rows_from(Some(LOW)), false),
            Err(NotExtended::PastWindow)
        );
    }
    for said in &of_blocks {
        assert_eq!(without(said, closed(4), true), Err(NotExtended::NoCount));
    }
    let (window, t) = rows_from(Some(LOW));
    let of = |rows| split(&window, &t, &unit(), &kept(false), &[], Some(rows));
    let cut = of(WINDOW).expect("a cut").0.members;
    assert_eq!(cut, term(0, &[], reads(&first, Some(&low)).old()));
    assert_eq!(of(WINDOW + 1).map(|_| ()), Err(NotExtended::PastWindow));
    let (p, t) = rows_from(None);
    assert!(split(&p, &t, &unit(), &kept(false), &[], None).is_ok());
}

/// A value that is stored once a block is no row of each position, and the other way round. Names
/// that are not those of the members are refused.
#[test]
fn another_store_or_other_names_are_refused() {
    let ask = |(p, t): &(PortWire, TargetWire), by_block| {
        split(p, t, &unit(), &kept(by_block), &facts(4), None).map(|_| ())
    };
    let (window, blocks) = (rows_from(Some(LOW)), closed(4));
    assert_eq!(ask(&window, true), Err(NotExtended::Store));
    assert_eq!(ask(&blocks, false), Err(NotExtended::Store));
    // Names from another row on than the members, and those of the row behind each block's last.
    let names = |x: &(PortWire, TargetWire), index| (x.0.clone(), target(index, Some(pin())));
    let shifted = names(
        &window,
        term(0, &[(1, MEMBER)], vec![(1, word(OTHER_LOW, 0, ITEM))]),
    );
    assert_eq!(ask(&shifted, false), Err(NotExtended::Members));
    let late = names(&blocks, term(4, &[(4, MEMBER)], vec![]));
    assert_eq!(ask(&late, true), Err(NotExtended::Members));
}
