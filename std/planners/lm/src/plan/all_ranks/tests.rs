//! Which steps [`gathered`] brings together on a small graph, and in what order.
use super::*;
use crate::plan::halves::split;
use coral_plan_schema::graph::{Kind, Reach};
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::token_step::ops;

const WHOLE: &str = "t/whole";
pub(in crate::plan) const LINES: [DeviceOpSplit; 2] = [
    DeviceOpSplit::unsplit(WHOLE),
    DeviceOpSplit::dense(ops::GATED_SILU, &[0, 1], &[0]),
];

/// `norm`; a gate and an up over it, their product, and a down over that; `number`, a product of
/// one number over the norm; `last`, over both; and `after`, which reads the norm too. The nodes
/// are returned in that order.
pub(in crate::plan) fn block() -> (ModelGraph, [u64; 8]) {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let mut weights = 0;
    let mut weight = |g: &mut ModelGraph, n: u64| {
        weights += 1;
        let row = g
            .op_index(ops::WEIGHT, &[weights, n], Kind::Weight)
            .expect("row");
        g.node(row, &[], n).expect("leaf")
    };
    let [a, b, c, d] = [64, 64, 64, 8].map(|n| weight(&mut g, n));
    let mut node = |op: &str, words: &[u64], inputs: &[NodeIxWire], len: u64| {
        let row = g.op_index(op, words, Kind::Continuous).expect("row");
        g.node(
            row,
            &inputs.iter().map(|n| (*n, Reach::Now)).collect::<Vec<_>>(),
            len,
        )
        .expect("node")
    };
    let square = [1, 8, 8, 0];
    let norm = node(WHOLE, &[1], &[x], 8);
    let gate = node(ops::MATMUL, &square, &[norm, a], 8);
    let up = node(ops::MATMUL, &square, &[norm, b], 8);
    let act = node(ops::GATED_SILU, &[8, 0], &[gate, up], 8);
    let down = node(ops::MATMUL, &square, &[act, c], 8);
    let number = node(ops::MATMUL, &[1, 1, 8, 0], &[norm, d], 1);
    let last = node(WHOLE, &[2], &[down, number], 8);
    let after = node(WHOLE, &[2], &[norm, last], 8);
    (
        g,
        [norm, gate, up, act, down, number, last, after].map(|n| n.0),
    )
}

/// A step by its node, its GPU, whether it is a join, and whether it is a GPU's own copy.
pub(in crate::plan) type Said = (u64, u64, bool, bool);

fn said(steps: &[WalkStep]) -> Vec<Said> {
    steps
        .iter()
        .map(|s| (s.item.node().0, s.rank, s.joint, is_copy(s)))
        .collect()
}

/// Lists of every length up to `most`.
fn up_to(most: usize) -> BTreeSet<usize> {
    (1..=most).collect()
}

/// The walk of [`block`] on two GPUs, what [`gathered`] makes of it if an entry covers exactly the
/// nodes `from..=to`, and the nodes.
pub(in crate::plan) fn walked(from: usize, to: usize) -> (Vec<Said>, Walked, [u64; 8]) {
    let (mut g, nodes) = block();
    let steps = split(&mut g, &LINES, 2)
        .expect("a split")
        .steps(&g)
        .expect("steps");
    let before = said(&steps);
    let begins = |s: &WalkStep| s.item.node().0 == nodes[from];
    let covered = |run: &[WalkStep], _: Option<&WalkStep>| {
        let all: BTreeSet<u64> = run.iter().map(|s| s.item.node().0).collect();
        all == nodes[from..=to].iter().copied().collect::<BTreeSet<u64>>()
    };
    let out = gathered(&g, steps, &[], &up_to(20), begins, covered);
    (before, out, nodes)
}

/// The run from the gate to `last`. What comes before it is first, on both GPUs. The run has the
/// first GPU's parts, the second one's, the join, and what the first GPU makes once. Then comes the
/// rest, on both.
#[test]
fn a_stretch_over_both_cards_is_one_run() {
    let (before, out, [norm, gate, up, act, down, number, last, after]) = walked(1, 6);
    let half = |card: u64| [gate, up, act, down].map(|n| (n, card, false, false));
    let copy = |n: u64| [0, 1].map(|card| (n, card, false, true));
    let once = |n: u64| (n, 0, false, false);
    let join = (down, 0, true, false);
    let run = [&half(0)[..], &half(1), &[join, once(number), once(last)]].concat();
    assert_eq!(
        said(&out.steps),
        [&copy(norm)[..], &run, &copy(after)].concat()
    );
    assert_eq!(out.runs, BTreeMap::from([(2, run.len())]));
    assert_eq!([0, 1, 3].map(|at| out.end(at)), [2, 2, 15]);
    // In the walk itself the second GPU's norm comes after the first one's parts, and `number` and
    // `last` are on both GPUs.
    let own = |card: u64, all: &[u64]| {
        all.iter()
            .map(|n| (*n, card, false, true))
            .collect::<Vec<_>>()
    };
    let ends = [
        own(0, &[number, last, after]),
        own(1, &[number, last, after]),
    ]
    .concat();
    assert_eq!(
        before,
        [
            &own(0, &[norm])[..],
            &half(0),
            &own(1, &[norm]),
            &half(1),
            &[join],
            &ends
        ]
        .concat()
    );
}

/// A node that a part reads stays a copy on each GPU, inside a run too, such as the norm. A node
/// whose only reader is made once is made once, wherever the run ends.
#[test]
fn what_a_card_reads_for_itself_it_makes_for_itself() {
    let (_, out, [norm, _, _, _, _, number, ..]) = walked(0, 6);
    let of = |n: u64| {
        said(&out.steps)
            .into_iter()
            .filter(|s| s.0 == n)
            .collect::<Vec<_>>()
    };
    assert_eq!(of(norm), [(norm, 0, false, true), (norm, 1, false, true)]);
    assert_eq!(of(number), [(number, 0, false, false)]);
    let (_, out, [_, _, _, _, _, number, last, after]) = walked(1, 7);
    let of = |n: u64| said(&out.steps).into_iter().filter(|s| s.0 == n).count();
    assert_eq!(
        [number, last, after].map(of),
        [1, 1, 1],
        "each has one reader, which is made once"
    );
}

/// The last node stays a copy on each card where an entry covers the stretch so, and is made once
/// where one covers it whole: the shorter list is asked first.
#[test]
fn the_last_node_may_stay_each_cards_own() {
    let (mut g, nodes) = block();
    let steps = split(&mut g, &LINES, 2)
        .expect("a split")
        .steps(&g)
        .expect("steps");
    let [.., number, last, _] = nodes;
    let of = |run: &[WalkStep], n: u64| run.iter().filter(|s| s.item.node().0 == n).count();
    let ends = |run: &[WalkStep]| run.last().is_some_and(|s| s.item.node().0 == last);
    let taken = |lasts: &[usize]| {
        let covered =
            |run: &[WalkStep], _: Option<&WalkStep>| ends(run) && lasts.contains(&of(run, last));
        let out = gathered(
            &g,
            steps.clone(),
            &[],
            &up_to(20),
            |s| s.item.node().0 == nodes[1],
            covered,
        );
        let (at, len) = out
            .runs
            .first_key_value()
            .map(|(at, len)| (*at, *len))
            .expect("a run");
        said(&out.steps[at..at + len])
            .into_iter()
            .filter(|s| [number, last].contains(&s.0))
            .collect::<Vec<_>>()
    };
    // What each card's own last node reads is its own too.
    assert_eq!(
        taken(&[2]),
        [
            (number, 0, false, true),
            (last, 0, false, true),
            (number, 1, false, true),
            (last, 1, false, true)
        ]
    );
    assert_eq!(
        taken(&[1, 2]),
        [(number, 0, false, false), (last, 0, false, false)]
    );
}

/// **The search ends where the longest list does, and not before**: every stretch of the block is
/// found with a longest list of just its own length, as with one of any length. With one step less
/// there is no list that could cover it.
#[test]
fn a_list_of_just_the_longest_length_is_found() {
    let (mut g, nodes) = block();
    let steps = split(&mut g, &LINES, 2)
        .expect("a split")
        .steps(&g)
        .expect("steps");
    let mut asked = 0;
    for from in 0..nodes.len() {
        for to in from + 1..nodes.len() {
            let all: BTreeSet<u64> = nodes[from..=to].iter().copied().collect();
            let covered = |run: &[WalkStep], _: Option<&WalkStep>| {
                run.iter()
                    .map(|s| s.item.node().0)
                    .collect::<BTreeSet<u64>>()
                    == all
            };
            let found = |lengths: &BTreeSet<usize>| {
                gathered(
                    &g,
                    steps.clone(),
                    &[],
                    lengths,
                    |s| s.item.node().0 == nodes[from],
                    covered,
                )
            };
            let any = found(&up_to(1_000));
            let Some(len) = any.runs.values().next().copied() else {
                continue;
            };
            for lengths in [up_to(len), BTreeSet::from([len])] {
                let just = found(&lengths);
                assert_eq!(
                    (&just.steps, &just.runs),
                    (&any.steps, &any.runs),
                    "{from} to {to}, {lengths:?} steps"
                );
            }
            let shorter = found(&up_to(len - 1));
            assert!(!shorter.runs.values().any(|n| *n >= len), "{from} to {to}");
            asked += 1;
        }
    }
    assert_eq!(asked, 28, "every stretch of the eight nodes");
}

/// The step behind a stretch is told beside it: the first step of the next node, and none behind
/// the last one.
#[test]
fn a_stretch_is_asked_with_the_step_behind_it() {
    let (mut g, nodes) = block();
    let steps = split(&mut g, &LINES, 2)
        .expect("a split")
        .steps(&g)
        .expect("steps");
    for to in 2..nodes.len() {
        let is_run = |run: &[WalkStep]| {
            let all: BTreeSet<u64> = run.iter().map(|s| s.item.node().0).collect();
            all == nodes[1..=to].iter().copied().collect()
        };
        let runs = |follows: Option<u64>| {
            let covered = |run: &[WalkStep], behind: Option<&WalkStep>| {
                is_run(run) && behind.map(|s| s.item.node().0) == follows
            };
            let begins = |s: &WalkStep| s.item.node().0 == nodes[1];
            gathered(&g, steps.clone(), &[], &up_to(1_000), begins, covered)
                .runs
                .len()
        };
        let next = nodes.get(to + 1).copied();
        assert_eq!(runs(next), 1, "up to {to}");
        assert_eq!(runs(Some(nodes[0])), 0, "another step behind {to}");
    }
}

/// If no entry covers a whole stretch, the walk stays as it is.
#[test]
fn no_entry_no_run() {
    let (mut g, _) = block();
    let steps = split(&mut g, &LINES, 2)
        .expect("a split")
        .steps(&g)
        .expect("steps");
    let same = steps.clone();
    let out = gathered(&g, steps, &[], &up_to(20), |_| true, |_, _| false);
    assert_eq!((out.steps, out.runs), (same, BTreeMap::new()));
}

/// A run that takes what the cards have stands behind all steps, one card's lists behind the
/// other's, and is known for one that compares; a run that makes something is none.
#[test]
fn a_comparison_stands_behind_the_step() {
    let (_, mut out, [norm, gate, ..]) = walked(1, 6);
    let (g, _) = block();
    let (steps, made) = (out.steps.len(), *out.runs.keys().next().expect("a run"));
    assert!(!out.compares(made) && !out.compares_from(0));
    assert!(
        out.choices(&g).is_empty(),
        "no node of the block is a choice"
    );
    out.compare(taken_from_each(
        &g,
        &[NodeIxWire(norm), NodeIxWire(gate)],
        2,
    ));
    let of = |rank| [(norm, rank, true, false), (gate, rank, true, false)];
    assert_eq!(said(&out.steps[steps..]), [of(0), of(1)].concat());
    assert_eq!(
        [made, steps, steps + 1].map(|at| out.compares(at)),
        [false, true, false]
    );
    assert_eq!(
        [0, steps, steps + 1].map(|at| out.compares_from(at)),
        [true, true, false]
    );
}

/// **Items that the first card does not walk stand where the graph has them.** Two values are made
/// on one card each and put together, and a third one behind them on both. By their first steps the
/// second card's value would stand behind the third one, so a unit over both values would not be
/// one stretch. Control: with no order given it is not.
#[test]
fn a_node_of_the_second_card_alone_keeps_its_place() {
    use crate::walk::order;
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let made = |g: &mut ModelGraph, id: &str, of: NodeIxWire| {
        let op = g.op_index(id, &[], Kind::Continuous).expect("row");
        g.node(op, &[(of, Reach::Now)], 8).expect("node")
    };
    let [first, second] = ["t/first", "t/second"].map(|id| made(&mut g, id, x));
    let last = made(&mut g, "t/last", x);
    let step = |n: NodeIxWire, rank: u64| WalkStep {
        item: Item::Compute(n),
        rank,
        joint: false,
        part: PartNeedWire::Copy { rank, count: 2 },
        op: g.nodes[n.0 as usize].op as u64,
        node: Src::Node(n, 0),
        len: 8,
        inputs: vec![Src::Node(x, 0)],
        by_rows: false,
    };
    let steps = vec![
        step(first, 0),
        step(last, 0),
        step(second, 1),
        step(last, 1),
    ];
    let covered = |run: &[WalkStep], _: Option<&WalkStep>| {
        let of: Vec<NodeIxWire> = run.iter().map(|s| s.item.node()).collect();
        of == [first, second]
    };
    let runs =
        |order: &[Item]| gathered(&g, steps.clone(), order, &up_to(20), |_| true, covered).runs;
    assert_eq!(runs(&order(&g)), BTreeMap::from([(0, 2)]));
    assert_eq!(runs(&[]), BTreeMap::new());
}

/// **Two cards that each make one reader of a value each have the value for it**: each of them cuts
/// its own piece out of a row, and the piece's one reader stands on the same card. If one card
/// makes both readers, the value is made once.
#[test]
fn readers_of_two_cards_each_read_their_own() {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let mut made = |id: &str, of: &[NodeIxWire]| {
        let op = g.op_index(id, &[], Kind::Continuous).expect("row");
        let inputs: Vec<_> = of.iter().map(|n| (*n, Reach::Now)).collect();
        g.node(op, &inputs, 8).expect("node")
    };
    let row = made("t/row", &[x]);
    let [first, second] = ["t/first", "t/second"].map(|id| made(id, &[row]));
    let join = made("t/join", &[first, second]);
    let step = |n: NodeIxWire, rank: u64, count: u64| WalkStep {
        item: Item::Compute(n),
        rank,
        joint: false,
        part: PartNeedWire::Copy { rank, count },
        op: g.nodes[n.0 as usize].op as u64,
        node: Src::Node(n, 0),
        len: 8,
        inputs: vec![],
        by_rows: false,
    };
    // The cards that make a reader of the row.
    let rows = |of: [u64; 2]| {
        let steps = vec![
            step(row, 0, 2),
            step(row, 1, 2),
            step(first, of[0], 1),
            step(second, of[1], 1),
            step(join, 0, 1),
        ];
        let out = gathered(
            &g,
            steps,
            &[],
            &up_to(20),
            |s| s.item.node() == row,
            |_, _| true,
        );
        let of_row = out.steps.iter().filter(|s| s.item.node() == row);
        of_row.map(|s| (s.rank, is_copy(s))).collect::<Vec<_>>()
    };
    assert_eq!(rows([0, 1]), [(0, true), (1, true)]);
    assert_eq!(rows([0, 0]), [(0, false)]);
}
