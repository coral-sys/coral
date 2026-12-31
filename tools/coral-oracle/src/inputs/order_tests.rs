//! **A model of a kernel that works by expert**, on the host: the pairs of a row and an expert by
//! expert, each expert's in any order, cut into blocks. The right one passes in both sets, and one
//! that does something else with a single block is refused by a judged row.
use super::super::{Choice, Ports, SHUT};
use crate::fused::UnitStep;
use super::*;
use crate::judge::stored::Elem;
use crate::oracle::{OpArg, OpNode};
use crate::unit::{judge, UnitInputs, UnitItem, UnitOutput};

pub(super) const SIZES: RoutedSizes = RoutedSizes {
    experts: 14,
    chosen: 4,
    hidden: 24,
    inner: 12,
    shared: true,
};
/// Where a row says how far the shared expert is open.
pub(super) const OWN: usize = SIZES.hidden / 3;
/// The places of a block: small ones, and one that no row count here divides.
const LANES: [usize; 3] = [4, 7, 8];

/// The unit, each matrix in a port of its own: row, experts, weights, gate, up, down, the shared
/// expert's three, and its gate's row.
fn body(shared: bool) -> Vec<UnitStep> {
    use OpArg::{Body as B, Input as I};
    let (e, k, h, i) = (SIZES.experts, SIZES.chosen, SIZES.hidden, SIZES.inner);
    let step = |id: &str, words: &[usize], args: &[OpArg]| UnitStep {
        id: id.into(),
        words: words.iter().map(|w| *w as u64).collect(),
        args: args.to_vec(),
    };
    let mut all = vec![
        step(
            "coral/expert-product",
            &[e, k, h, i, 0, 0, e, 1, 0],
            &[I(0), I(1), I(3)],
        ),
        step(
            "coral/expert-product",
            &[e, k, h, i, 0, 0, e, 1, 0],
            &[I(0), I(1), I(4)],
        ),
        step("coral/gated-silu", &[k * i, 0], &[B(0), B(1)]),
        step(
            "coral/expert-product",
            &[e, k, i, h, 1, 0, e, 1, 0],
            &[B(2), I(1), I(5)],
        ),
        step("coral/expert-sum", &[k, h, 0], &[I(2), B(3)]),
    ];
    if shared {
        all.extend([
            step("coral/matmul", &[1, i, h, 0], &[I(0), I(6)]),
            step("coral/matmul", &[1, i, h, 0], &[I(0), I(7)]),
            step("coral/gated-silu", &[i, 0], &[B(5), B(6)]),
            step("coral/matmul", &[1, h, i, 0], &[B(7), I(8)]),
            step("coral/matmul", &[1, 1, h, 1], &[I(0), I(9)]),
            step("coral/gated-sigmoid", &[1, h, 0], &[B(9), B(8)]),
            step("coral/add", &[h, 2, 0], &[B(4), B(10)]),
        ]);
    }
    all
}

/// The matrices of expert `e`, the shared one's behind the others, three times as large.
pub(super) fn of(e: usize) -> OneExpert {
    let one = |seed: usize, n: usize, wide: usize| {
        let size = if e == SIZES.experts { 9.0 } else { 3.0 } / (wide as f64).sqrt();
        drawn((10 * e + seed) as u64 + 1, n)
            .into_iter()
            .map(|x| stored(x * size) as f32)
            .collect()
    };
    let n = SIZES.inner * SIZES.hidden;
    OneExpert {
        gate: one(0, n, SIZES.hidden),
        up: one(1, n, SIZES.hidden),
        down: one(2, n, SIZES.inner),
    }
}

/// The weight of the shared expert's gate, as the other rows have it.
fn gate() -> Vec<f64> {
    let of = |c: usize| {
        if c == OWN {
            LOUD
        } else {
            f64::from(u8::from(c == 0 || c == SIZES.hidden - 1))
        }
    };
    (0..SIZES.hidden).map(of).collect()
}

/// What the gate gives for `row`.
fn opened(row: &RoutedCase) -> f64 {
    gate().iter().zip(&row.x).map(|(w, x)| w * x).sum()
}

/// What the kernel does otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Wrong {
    Nothing,
    /// The last block of this expert does not run.
    LastBlockOf(usize),
    /// It runs with the next expert's matrices.
    OtherMatrix(usize),
    /// No block from this one on runs.
    From(usize),
    /// The first pair of this expert has no place.
    PairOf(usize),
    /// The last pair of this expert has none, in the order of the step's rows, where those that are
    /// not judged come first.
    LastOf(usize),
    /// No pair of this expert has one.
    No(usize),
    /// The last block does not run of any expert with more pairs than the first number and fewer
    /// than the second.
    Between(usize, usize),
}

/// The blocks of `load` with `lanes` places each: the expert, and its pairs, each a row and a place
/// in it. An expert's pairs come as `seed` has them.
fn blocks(
    load: &Load,
    shared: bool,
    lanes: usize,
    seed: usize,
) -> Vec<(usize, Vec<(usize, usize)>)> {
    let mut all = vec![vec![]; SIZES.experts + 1];
    for (t, row) in load.rows.iter().chain(&load.beside).enumerate() {
        row.ids
            .iter()
            .enumerate()
            .for_each(|(j, e)| all[*e].push((t, j)));
        if shared {
            all[SIZES.experts].push((t, SIZES.chosen));
        }
    }
    let mut out = vec![];
    for (e, mut pairs) in all.into_iter().enumerate() {
        pairs.sort_by_key(|(t, j)| (t * 7919 + j * 104_729 + seed * 31) % 1009);
        out.extend(pairs.chunks(lanes).map(|some| (e, some.to_vec())));
    }
    out
}

/// The gates, the ups and the downs of `experts`, each in a port of its own.
fn ports_of(experts: &[OneExpert]) -> [Vec<f64>; 3] {
    let wide = |m: &[f32]| m.iter().map(|x| f64::from(*x)).collect::<Vec<f64>>();
    [
        experts.iter().flat_map(|e| wide(&e.gate)).collect(),
        experts.iter().flat_map(|e| wide(&e.up)).collect(),
        experts.iter().flat_map(|e| wide(&e.down)).collect(),
    ]
}

/// **The rows of `load` that the judge refuses**, of a kernel with `wrong`.
pub(super) fn refused(load: &Load, shared: bool, lanes: usize, wrong: Wrong) -> usize {
    let mut blocks = blocks(load, shared, lanes, 3);
    match wrong {
        Wrong::Nothing | Wrong::OtherMatrix(_) => {}
        Wrong::LastBlockOf(e) => {
            let at = blocks.iter().rposition(|b| b.0 == e).expect("a block");
            blocks.remove(at);
        }
        Wrong::From(n) => blocks.truncate(n),
        Wrong::PairOf(e) => {
            let at = blocks.iter().position(|b| b.0 == e).expect("a block");
            blocks[at].1.remove(0);
        }
        Wrong::LastOf(e) => {
            // The judged rows are numbered first here.
            let place = |t: usize| (t < load.rows.len(), t);
            let last = blocks
                .iter()
                .filter(|b| b.0 == e)
                .flat_map(|b| &b.1)
                .map(|x| x.0)
                .max_by_key(|t| place(*t));
            blocks
                .iter_mut()
                .filter(|b| b.0 == e)
                .for_each(|b| b.1.retain(|x| Some(x.0) != last));
        }
        Wrong::No(e) => blocks.retain(|b| b.0 != e),
        Wrong::Between(low, high) => {
            for e in (0..=SIZES.experts).filter(|e| (low + 1..high).contains(&pairs(load, *e))) {
                let at = blocks.iter().rposition(|b| b.0 == e).expect("a block");
                blocks.remove(at);
            }
        }
    }
    let odd = if let Wrong::OtherMatrix(e) = wrong {
        blocks.iter().rposition(|b| b.0 == e)
    } else {
        None
    };
    let matrices: Vec<OneExpert> = (0..=SIZES.experts).map(of).collect();
    let mut sums = vec![vec![0.0; SIZES.hidden]; load.rows.len()];
    for (at, (e, pairs)) in blocks.iter().enumerate() {
        let e = if odd == Some(at) {
            (e + 1) % matrices.len()
        } else {
            *e
        };
        for (t, j) in pairs.iter().filter(|(t, _)| *t < load.rows.len()) {
            let row = &load.rows[*t];
            let weight = row
                .weights
                .get(*j)
                .copied()
                .unwrap_or_else(|| 1.0 / (1.0 + (-opened(row)).exp()));
            let of = result(&matrices[e], &row.x);
            sums[*t]
                .iter_mut()
                .zip(of)
                .for_each(|(sum, x)| *sum += weight * x);
        }
    }
    let (routed, one) = matrices.split_at(SIZES.experts);
    let mut weights = ports_of(routed).to_vec();
    if shared {
        weights.extend(ports_of(one));
        weights.push(gate());
    }
    let steps = body(shared);
    let nodes: Vec<OpNode> = steps.iter().map(|s| s.node().expect("words")).collect();
    let outputs = [UnitOutput {
        of: OpArg::Body(steps.len() - 1),
        elem: Elem::Bf16,
    }];
    let wrong = |(row, sum): &(&RoutedCase, Vec<f64>)| {
        let ids: Vec<f64> = row.ids.iter().map(|e| *e as f64).collect();
        let own = [&row.x[..], &ids, &row.weights];
        let ports: Vec<&[f64]> = own
            .into_iter()
            .chain(weights.iter().map(Vec::as_slice))
            .collect();
        let inputs = UnitInputs::of_tensors(&ports);
        let bytes: Vec<u8> = sum.iter().flat_map(|x| Elem::Bf16.encode(*x)).collect();
        !judge(
            &nodes,
            &outputs,
            &[UnitItem {
                number: 0,
                inputs,
                stored: vec![&bytes],
            }],
        )
        .expect("judged")[0]
            .right()
    };
    load.rows.iter().zip(sums).filter(wrong).count()
}

/// The loads of [`packed`], over the made experts again and again where there are more.
fn packed_of(s: RoutedSizes, items: usize) -> Result<Vec<Load>, String> {
    let given = |e: usize| {
        Ok(of(if s.shared && e == s.experts {
            SIZES.experts
        } else {
            e % SIZES.experts
        }))
    };
    packed(&Rows::new(s, OWN, &given)?, items)
}

fn sets(shared: bool, items: usize) -> [Load; 2] {
    let all = packed_of(RoutedSizes { shared, ..SIZES }, items).expect("rows");
    assert!(
        all.iter()
            .all(|load| load.rows.len() + load.beside.len() == items),
        "each item has a row"
    );
    all.try_into().expect("two sets")
}

/// How many pairs of `load` name expert `e`.
fn pairs(load: &Load, e: usize) -> usize {
    load.rows
        .iter()
        .chain(&load.beside)
        .filter(|row| row.ids.contains(&e))
        .count()
}

#[test]
fn a_right_kernel_passes_and_one_wrong_block_of_any_expert_is_refused() {
    for (shared, lanes) in [
        (true, LANES[0]),
        (true, LANES[1]),
        (true, LANES[2]),
        (false, LANES[2]),
    ] {
        let [crowd, spread] = sets(shared, 24);
        for load in [&crowd, &spread] {
            assert_eq!(
                refused(load, shared, lanes, Wrong::Nothing),
                0,
                "{lanes} places, shared {shared}"
            );
        }
        let taken: Vec<usize> = (0..=SIZES.experts)
            .filter(|e| pairs(&crowd, *e) > 1 || shared && *e == SIZES.experts)
            .collect();
        assert_eq!(taken.len(), SIZES.chosen + usize::from(shared));
        for e in taken {
            for wrong in [
                Wrong::LastBlockOf(e),
                Wrong::OtherMatrix(e),
                Wrong::PairOf(e),
            ] {
                assert!(
                    refused(&crowd, shared, lanes, wrong) > 0,
                    "{wrong:?}, {lanes} places, shared {shared}"
                );
            }
        }
    }
}

/// No block runs behind some number of them: the blocks of the last experts are the first to go,
/// and in `spread` there are the most.
#[test]
fn a_kernel_that_stops_before_the_last_block_is_refused() {
    for lanes in LANES {
        let [crowd, spread] = sets(true, 24);
        let [few, many] = [&crowd, &spread].map(|load| blocks(load, true, lanes, 3).len());
        println!("{lanes} places: {few} blocks in crowd, {many} in spread");
        assert!(refused(&crowd, true, lanes, Wrong::From(few - 1)) > 0);
        let routed = blocks(&spread, false, lanes, 3).len();
        assert!(
            refused(&spread, true, lanes, Wrong::From(routed - 1)) > 0,
            "the last routed expert's one pair"
        );
        assert!(many > few, "{many} and {few}");
    }
}

/// Every expert is taken in `spread`, the first and the last ones once and in judged rows; in
/// `crowd` one expert has a pair less than there are items.
#[test]
fn each_expert_is_taken_and_a_last_block_is_not_full() {
    let [crowd, spread] = sets(true, 24);
    assert!((0..SIZES.experts).all(|e| pairs(&spread, e) > 0));
    let ids = |t: usize| spread.rows[t].ids.clone();
    assert_eq!(
        (spread.rows.len(), ids(0), ids(1)),
        (2, vec![10, 11, 12, 13], vec![0, 1, 2, 3])
    );
    assert!([0, 3, 10, 13]
        .iter()
        .all(|e| pairs(&spread, *e) == 1 || *e == 10 && pairs(&spread, *e) == 2));
    assert_eq!(pairs(&crowd, 0), 23);
    // Fewer pairs than experts: all of them different, from the first to the last.
    let [_, small] = {
        let s = RoutedSizes {
            experts: 40,
            shared: false,
            ..SIZES
        };
        let all = packed_of(s, 8).expect("rows");
        <[Load; 2]>::try_from(all).expect("two sets")
    };
    let mut ids: Vec<usize> = small
        .rows
        .iter()
        .chain(&small.beside)
        .flat_map(|r| r.ids.clone())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!((ids.len(), ids[0], ids[31]), (32, 0, 39));
    assert!(
        packed_of(SIZES, 7).expect("rows").is_empty(),
        "no kernel orders so few"
    );
}

/// In a step of more rows than are judged a wrong block, of as many pairs as it has places, still
/// has a judged one.
#[test]
fn a_large_step_shows_a_wrong_block_by_some_of_its_rows() {
    let [crowd, spread] = sets(true, 300);
    assert_eq!(
        (crowd.rows.len(), crowd.beside.len(), spread.beside.len()),
        (JUDGED, 300 - JUDGED, 298)
    );
    for e in [0, SIZES.experts] {
        assert!(
            refused(&crowd, true, 32, Wrong::LastBlockOf(e)) > 0
                && refused(&crowd, true, 32, Wrong::OtherMatrix(e)) > 0
        );
    }
    assert_eq!(refused(&crowd, true, 32, Wrong::Nothing), 0);
}

/// The unit's own ports give the same rows, and the row's number at `OWN` opens the shared expert
/// neither whole nor not at all.
#[test]
fn the_ports_are_found_and_the_shared_expert_is_as_loud_as_a_routed_one() {
    let ports = Ports::of(&body(true)).expect("the experts' unit");
    assert_eq!((ports.sizes, ports.x), (SIZES, vec![0]));
    assert!(matches!(ports.choice, Choice::Given { ids: 1, .. }));
    let open = opened(&sets(true, 24)[0].rows[5]);
    assert!(open > SHUT / 2.0 && open <= 0.01, "{open}");
}

/// **A kernel that goes wrong between two numbers of pairs** is refused by `ladder` alone: `crowd`
/// has nearly all items an expert, `spread` one or nearly all. The step has as many items as the
/// largest prompt step of FP8's server.
#[test]
fn a_kernel_that_goes_wrong_between_two_numbers_of_pairs_is_refused_by_the_ladder_alone() {
    let all = packed_of(SIZES, 1_280).expect("rows");
    let [crowd, spread, ladder] = <[Load; 3]>::try_from(all).expect("three sets");
    assert_eq!(
        (ladder.rows.len(), ladder.beside.len()),
        (1_280, 0),
        "every row is judged"
    );
    let by = |load: &Load, wrong| refused(load, true, 128, wrong);
    assert_eq!(
        [&crowd, &spread, &ladder].map(|load| by(load, Wrong::Nothing)),
        [0; 3],
        "a right kernel"
    );
    let wrong = Wrong::Between(300, 1_200);
    let seen = [&crowd, &spread, &ladder].map(|load| by(load, wrong));
    println!("wrong above 300 rows an expert: {seen:?} rows refused in crowd, spread and ladder");
    assert_eq!(
        seen[..2],
        [0; 2],
        "the numbers between are asked in the ladder alone"
    );
    assert!(seen[2] > 0, "{wrong:?} passes the ladder");
}

/// The numbers of pairs for the experts that are served: all differ but for what fills the step,
/// and in each doubling from one pair on there is one.
#[test]
fn the_ladder_has_each_size_of_an_experts_share() {
    for (experts, chosen, items) in [
        (256, 8, 512),
        (256, 8, 1_024),
        (256, 8, 1_280),
        (64, 6, 512),
        (64, 6, 2_048),
    ] {
        let s = RoutedSizes {
            experts,
            chosen,
            ..SIZES
        };
        let all = counts(s, items);
        println!("{experts} experts, {chosen} a row, {items} rows: {all:?}");
        assert_eq!(all.iter().sum::<usize>(), items * chosen);
        assert!(all.len() < experts && all.iter().all(|n| (1..=items).contains(n)));
        let mut from = 1;
        while 2 * from <= items {
            assert!(
                all.iter().any(|n| (from..2 * from).contains(n)),
                "none from {from} on"
            );
            from *= 2;
        }
    }
    let load = packed_of(
        RoutedSizes {
            experts: 64,
            ..SIZES
        },
        512,
    )
    .expect("rows")
    .remove(2);
    let mut had: Vec<usize> = (0..64)
        .map(|e| pairs(&load, e))
        .filter(|n| *n > 0)
        .collect();
    let mut want = counts(
        RoutedSizes {
            experts: 64,
            ..SIZES
        },
        512,
    );
    had.sort_unstable();
    want.sort_unstable();
    assert_eq!(
        had, want,
        "each expert has its number of rows, and no row one twice"
    );
    assert!(load.rows.iter().all(|row| row.ids.len() == SIZES.chosen));
}
