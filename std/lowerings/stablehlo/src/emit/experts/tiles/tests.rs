//! The list of tiles against the same list made by loops over the choices.
use super::{tiles, TileSizes};
use crate::cases::{builder, finish, given, write_case};
use crate::ir::Element::{F32, I32};
use crate::ir::Val;

/// `(order, expert, begin, size, share)` by loops.
fn by_loops(ids: &[i64], shares: &[f64], s: TileSizes) -> [Vec<f64>; 5] {
    let (rows, chosen) = (s.rows as usize, s.chosen as usize);
    let place = |c: usize| ids[c] - s.first as i64;
    let here = |c: &usize| (0..s.count as i64).contains(&place(*c));
    let mut order: Vec<usize> = vec![];
    let (mut expert, mut begin, mut size) = (vec![], vec![], vec![]);
    for e in 0..s.count as i64 {
        let own: Vec<usize> = (0..rows * chosen).filter(|c| place(*c) == e).collect();
        for part in own.chunks(s.tile as usize) {
            expert.push((e + s.moved as i64) as f64);
            begin.push(order.len() as f64);
            size.push(part.len() as f64);
            order.extend(part);
        }
    }
    order.extend((0..rows * chosen).filter(|c| !here(c)));
    // Behind the last tile: its expert and first choice again, and no choice.
    let last = (
        expert.last().copied().unwrap_or(s.moved as f64),
        begin.last().copied().unwrap_or(0.0),
    );
    let listed = s.tiles().expect("a list") as usize;
    assert!(expert.len() < listed, "one place more than there are tiles");
    expert.resize(listed, last.0);
    begin.resize(listed, last.1);
    size.resize(listed, 0.0);
    let row = order.iter().map(|c| (c / chosen) as f64).collect();
    let share = order.iter().map(|c| shares[*c]).collect();
    [row, expert, begin, size, share]
}

fn case(name: &str, ids: Vec<i64>, s: TileSizes) {
    on(name, 1, ids, s);
}

/// The same on `chips` chips, which all have the same choices, and each its own experts.
fn on(name: &str, chips: usize, ids: Vec<i64>, s: TileSizes) {
    let shares: Vec<f64> = (0..ids.len()).map(|i| (i * 5 % 32) as f64 / 32.0).collect();
    let of_chip = |k: usize| {
        let first = s.first + k as u64 * s.count;
        by_loops(&ids, &shares, TileSizes { first, ..s })
    };
    let each: Vec<[Vec<f64>; 5]> = (0..chips).map(of_chip).collect();
    assert!(
        each.windows(2).all(|w| w[0] != w[1]),
        "{name}: two chips have one list"
    );
    let wanted: Vec<Vec<Vec<f64>>> = (0..5)
        .map(|part| each.iter().map(|own| own[part].clone()).collect())
        .collect();
    let numbers: Vec<f64> = ids.iter().map(|i| *i as f64).collect();
    let inputs = [
        given(I32, &[s.rows, s.chosen], numbers),
        given(F32, &[s.rows, s.chosen], shares),
    ];
    // Whole numbers, and shares that are only moved: tolerance 0.
    let mut b = builder(chips as u64, &inputs);
    let t = tiles(&mut b, Val(0), Val(1), s).unwrap_or_else(|why| panic!("{name}: {why:?}"));
    let module = finish(b, vec![t.order, t.expert, t.begin, t.size, t.share]);
    let given = inputs.map(|g| vec![g.numbers; chips]);
    write_case(name, &module, &given, &wanted, 0.0);
}

const SMALL: TileSizes = TileSizes {
    rows: 7,
    chosen: 3,
    first: 8,
    count: 4,
    tile: 2,
    moved: 0,
};

/// Of 16 experts this chip has 8 to 11. Rows 2 and 6 are nobody's, row 3 has no expert here, and
/// expert 9 is taken by five rows, so it has three tiles, the last one not full.
fn some() -> Vec<i64> {
    let rows: [[i64; 3]; 7] = [
        [9, 3, 11],
        [0, 9, 8],
        [-1, -1, -1],
        [1, 7, 12],
        [15, 9, 11],
        [11, 10, 9],
        [-1, -1, -1],
    ];
    let mut ids = rows.concat();
    ids[18] = 9;
    ids
}

#[test]
fn each_choice_of_this_chip_stands_in_one_tile() {
    case("experts-tiles", some(), SMALL);
}

/// **One text for all chips, and each takes its own experts.** Chips 0 and 1 have 8 to 11 and 12 to
/// 15, and the rows name some of both; on four chips the first has 0 to 3.
#[test]
fn each_chip_has_the_tiles_of_its_own_experts() {
    on("experts-tiles-on-2", 2, some(), SMALL);
    let from_0 = TileSizes { first: 0, ..SMALL };
    on("experts-tiles-on-4", 4, some(), from_0);
}

/// **A dead row may have any integers**, as the low word of each number of a table has: the
/// greatest and the least of 32 bits are nobody's like -1, on every chip, also where the chip's
/// first expert comes off. All 16 experts stand in the live rows, the last one too, and no place of
/// theirs moves.
///
/// Without the line that makes -1 of all below 0 this case gives the same numbers: the least
/// integer less a chip's first expert wraps to one near the greatest, and that is nobody's too.
/// What the line is for is that no program rests on a wrap. 0 in its place is seen here: the dead
/// row would take expert 0.
#[test]
fn a_dead_row_with_any_integers_is_nobodys() {
    let live = (0..18).map(|k| (k * 5 + 15) % 16);
    let with_last = |last: [i64; 3]| live.clone().chain(last).collect::<Vec<i64>>();
    let far = with_last([i32::MAX.into(), i32::MIN.into(), -1]);
    let none = with_last([-1; 3]);
    let from_0 = TileSizes { first: 0, ..SMALL };
    assert!((0..16).all(|e| far[..18].contains(&e)));
    for first in [0, 4, 8, 12] {
        let (own, shares) = (TileSizes { first, ..SMALL }, vec![0.5; 21]);
        assert_eq!(by_loops(&far, &shares, own), by_loops(&none, &shares, own));
    }
    on("experts-tiles-any-integers", 4, far, from_0);
}

/// What each row adds up to over its places: its share times a number made of row and expert.
fn sums_of_rows(list: &[Vec<f64>; 5], rows: usize) -> Vec<f64> {
    let [order, expert, begin, size, share] = list;
    let mut sums = vec![0.0; rows];
    for tile in 0..expert.len() {
        let first = begin[tile] as usize;
        for place in first..first + size[tile] as usize {
            let row = order[place];
            sums[row as usize] += share[place] * (row * 64.0 + expert[tile] + 1.0);
        }
    }
    sums
}

/// **A dead row can stand in tiles, and changes no live row's sum**: its experts are ones that
/// exist, from a table, or none at all. The live rows' places move, and what they add up to does
/// not. Every number is a whole one over 32, so the sums are exact in any order.
#[test]
fn a_dead_row_in_a_tile_changes_no_other_row() {
    let shares: Vec<f64> = (0..21).map(|i| (i * 5 % 32) as f64 / 32.0).collect();
    let with_dead = |two: [i64; 3], six: [i64; 3]| {
        let mut ids = some();
        ids[6..9].copy_from_slice(&two);
        ids[18..].copy_from_slice(&six);
        ids
    };
    let none = by_loops(&with_dead([-1; 3], [-1; 3]), &shares, SMALL);
    let wanted = sums_of_rows(&none, 7);
    assert!((0..7).filter(|r| wanted[*r] != 0.0).count() == 4);
    for (name, two, six) in [
        ("in-range", [8, 9, 9], [11, 10, 8]),
        ("above", [16, 1 << 20, i32::MAX.into()], [9, 9, 9]),
        ("below", [-2, -9, i32::MIN.into()], [8, 8, 11]),
    ] {
        let ids = with_dead(two, six);
        let list = by_loops(&ids, &shares, SMALL);
        let sums = sums_of_rows(&list, 7);
        for row in [0, 1, 3, 4, 5] {
            assert_eq!(sums[row], wanted[row], "{name}: row {row}");
        }
        assert!(sums[6] != 0.0, "{name}: no dead row stands in a tile");
        case(&format!("experts-tiles-dead-{name}"), ids, SMALL);
    }
}

/// The same choices for the third layer of a stack: only the experts of the tiles are others. A
/// row that is nobody's stays out: moved, its -1 would name an expert of the layer before.
#[test]
fn a_layer_of_a_stack_is_a_number_added() {
    let moved = TileSizes { moved: 8, ..SMALL };
    let shares = vec![0.5; 21];
    let (one, stack) = (
        by_loops(&some(), &shares, SMALL),
        by_loops(&some(), &shares, moved),
    );
    assert_eq!((&one[0], &one[2..]), (&stack[0], &stack[2..]));
    assert!(one[1].iter().zip(&stack[1]).all(|(a, b)| a + 8.0 == *b));
    case("experts-tiles-stack", some(), moved);
}

#[test]
fn all_rows_may_take_one_expert_or_none() {
    let of = |e: i64| (0..7).flat_map(|_| [e, 0, 1]).collect::<Vec<i64>>();
    case("experts-tiles-one", of(11), SMALL);
    case("experts-tiles-none", of(2), SMALL);
}

/// The sizes of the served step, rows that choose by a formula, six different experts each.
#[test]
fn the_sizes_of_a_step() {
    for rows in [32, 1024] {
        let s = TileSizes {
            rows,
            chosen: 6,
            first: 64,
            count: 32,
            tile: 64,
            moved: 0,
        };
        let live = rows as i64 - 3;
        let ids = (0..rows as i64)
            .flat_map(|r| {
                (0..6).map(move |k| {
                    if r < live {
                        (r * r * 7 + r * 13 + k * 43) % 256
                    } else {
                        -1
                    }
                })
            })
            .collect();
        assert_eq!(s.tiles(), Some(32 + rows * 6 / 64 + 1));
        case(&format!("experts-tiles-{rows}"), ids, s);
    }
}

#[test]
fn sizes_that_do_not_fit_are_refused() {
    let refused = |s: TileSizes| {
        let inputs = [
            given(I32, &[7, 3], vec![0.0; 21]),
            given(F32, &[7, 3], vec![0.0; 21]),
        ];
        let mut b = builder(1, &inputs);
        tiles(&mut b, Val(0), Val(1), s).is_err()
    };
    assert!(!refused(SMALL));
    assert!(refused(TileSizes { tile: 0, ..SMALL }));
    assert!(refused(TileSizes { count: 0, ..SMALL }));
    assert!(refused(TileSizes { rows: 8, ..SMALL }));
    assert!(refused(TileSizes {
        moved: i32::MAX as u64,
        ..SMALL
    }));
    assert!(refused(TileSizes {
        count: 1 << 30,
        ..SMALL
    }));
}
