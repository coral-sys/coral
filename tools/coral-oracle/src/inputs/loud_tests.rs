//! **What the rows with few loud experts show**: by the model of a kernel in
//! [`super::super::tests`], and by the places of the pairs.
use super::super::tests::{of, refused, Wrong, OWN, SIZES};
use super::super::{loads as all_loads, RoutedCase, RoutedSizes};
use super::*;
use std::collections::BTreeMap;

/// The experts of a unit, how many of them a row takes, and the rows of a step: what is served, and
/// units at the edges.
const LARGE: [(usize, usize, usize); 9] = [
    (256, 8, 512),
    (256, 8, 768),
    (256, 8, 1_024),
    (256, 8, 1_280),
    (256, 8, 2_048),
    (256, 8, 4_096),
    (64, 6, 512),
    (64, 6, 1_536),
    (64, 6, 2_048),
];

/// All loads of a unit like [`SIZES`], by their names without the row's number.
fn made(s: RoutedSizes, items: usize) -> BTreeMap<String, Vec<Load>> {
    let given = |e: usize| {
        Ok(of(if s.shared && e == s.experts {
            SIZES.experts
        } else {
            e % SIZES.experts
        }))
    };
    let mut out = BTreeMap::<String, Vec<Load>>::new();
    for load in all_loads(s, OWN, items, &given).expect("rows") {
        let name = load.rows[0]
            .name
            .trim_end_matches(|c: char| c.is_ascii_digit())
            .to_string();
        out.entry(name).or_default().push(load);
    }
    out
}

fn sized(experts: usize, chosen: usize) -> RoutedSizes {
    RoutedSizes {
        experts,
        chosen,
        ..SIZES
    }
}

/// The rows of all of `loads` that the judge refuses.
fn count_refused(loads: &[Load], lanes: usize, wrong: Wrong) -> usize {
    loads
        .iter()
        .map(|load| refused(load, true, lanes, wrong))
        .sum()
}

#[test]
fn a_kernel_that_is_wrong_for_one_expert_alone_is_refused_whichever_it_is() {
    for items in [1, 3, 24] {
        let each = &made(SIZES, items)["each"];
        assert_eq!(count_refused(each, 128, Wrong::Nothing), 0);
        for e in 0..SIZES.experts {
            for wrong in [Wrong::No(e), Wrong::OtherMatrix(e)] {
                assert!(
                    count_refused(each, 128, wrong) > 0,
                    "{items} rows, {wrong:?}"
                );
            }
        }
    }
}

/// Also where a row takes all experts, or a single one, or an odd number of them.
#[test]
fn every_expert_has_a_case_that_weighs_it() {
    for (experts, chosen) in [
        (256, 8),
        (64, 6),
        (7, 3),
        (4, 4),
        (8, 8),
        (5, 1),
        (2, 2),
        (2, 1),
    ] {
        let each = &made(sized(experts, chosen), 1)["each"][0];
        let weighs = |e| {
            each.rows.iter().any(|r| {
                r.ids
                    .iter()
                    .zip(&r.weights)
                    .any(|(id, w)| *id == e && *w >= 0.5)
            })
        };
        let none: Vec<usize> = (0..experts).filter(|e| !weighs(*e)).collect();
        assert_eq!(none, [0; 0], "{experts} experts, {chosen} a row");
        for row in &each.rows {
            let mut ids = row.ids.clone();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(
                ids.len(),
                chosen,
                "{experts} experts, {chosen} a row: one twice"
            );
        }
    }
}

/// **Each pair of a judged row of `crowd` and of `spread` is weighed in one turn**, also where a
/// row takes an odd number of experts, and the pairs are those of these two loads.
#[test]
fn each_pair_is_weighed_in_one_turn() {
    for (experts, chosen, items) in [(14, 4, 24), (14, 3, 24), (14, 7, 300), (64, 6, 32)] {
        let all = made(sized(experts, chosen), items);
        for (name, of) in [("crowd-loud", "crowd"), ("spread-loud", "spread")] {
            let (turns, was) = (&all[name], &all[of][0]);
            let same = |a: &[RoutedCase], b: &[RoutedCase]| {
                a.iter().map(|r| &r.ids).eq(b.iter().map(|r| &r.ids))
            };
            assert!(
                turns
                    .iter()
                    .all(|t| same(&t.rows, &was.rows) && t.beside == was.beside),
                "{name}"
            );
            for t in 0..was.rows.len() {
                let weighed = |j: usize| {
                    turns
                        .iter()
                        .filter(|load| load.rows[t].weights[j] > 0.0)
                        .count()
                };
                assert!(
                    (0..chosen).all(|j| weighed(j) == 1),
                    "{name}, row {t}, {chosen} a row"
                );
            }
        }
    }
}

/// A wrong block of any expert is refused by the loud loads alone, and a right kernel by none.
#[test]
fn a_wrong_block_is_refused_by_the_loud_rows_too() {
    let all = made(SIZES, 24);
    for name in ["crowd-loud", "spread-loud"] {
        assert_eq!(count_refused(&all[name], 7, Wrong::Nothing), 0, "{name}");
    }
    for e in [0, 4, 8, 13, SIZES.experts] {
        for wrong in [
            Wrong::LastBlockOf(e),
            Wrong::OtherMatrix(e),
            Wrong::PairOf(e),
        ] {
            assert!(count_refused(&all["crowd-loud"], 7, wrong) > 0, "{wrong:?}");
        }
    }
}

/// **A row that is not judged has a weight for each of its experts**: it is load as in service,
/// also for a kernel that leaves out pairs of the weight 0.
#[test]
fn the_rows_beside_weigh_all_of_their_experts() {
    let mut had = 0;
    for (experts, chosen, items) in [(14, 4, 300), (64, 6, 512), (256, 8, 1_280)] {
        for (name, loads) in made(sized(experts, chosen), items) {
            for row in loads.iter().flat_map(|load| &load.beside) {
                assert!(
                    row.weights.iter().all(|w| *w == row.weights[0] && *w > 0.0),
                    "{name}: {}",
                    row.name
                );
                had += 1;
            }
        }
    }
    assert!(had > 0);
}

/// By expert its rows in the step's order, those that are not judged first: whether it is weighed
/// there.
fn by_expert(load: &Load, experts: usize) -> Vec<Vec<bool>> {
    let mut out = vec![vec![]; experts];
    for (judged, row) in load
        .beside
        .iter()
        .map(|r| (false, r))
        .chain(load.rows.iter().map(|r| (true, r)))
    {
        row.ids
            .iter()
            .zip(&row.weights)
            .for_each(|(e, w)| out[*e].push(judged && *w >= 0.5));
    }
    out
}

/// **No last block is unseen, at any size that is served**: an expert with one pair over a power of
/// two is weighed in every row, so in whichever row its last block has; and of every expert the
/// last pair by the step's order is weighed in one turn, so its last block is, whatever its size.
/// The numbers of pairs are those of `ladder`.
#[test]
fn every_last_block_has_a_case_that_weighs_its_expert() {
    for (experts, chosen, items) in LARGE {
        let all = made(sized(experts, chosen), items);
        let sorted = |load: &Load| {
            let mut n: Vec<usize> = by_expert(load, experts).iter().map(Vec::len).collect();
            n.sort_unstable();
            n
        };
        let loud = &all["ladder-loud"][0];
        assert_eq!((loud.rows.len(), loud.beside.len()), (items, 0));
        assert_eq!(
            sorted(loud),
            sorted(&all["ladder"][0]),
            "{experts} experts, {items} rows"
        );
        let ones = by_expert(loud, experts)
            .into_iter()
            .filter(|own| one_over(own.len()));
        let ones: Vec<(usize, bool)> = ones
            .map(|own| (own.len(), own.iter().all(|w| *w)))
            .collect();
        assert!(
            ones.len() >= 5 && ones.iter().all(|x| x.1),
            "{experts} experts, {items} rows: {ones:?}"
        );
        let ends = &all["ladder-end"];
        assert_eq!(ends.len(), chosen.div_ceil(2));
        let turns: Vec<Vec<Vec<bool>>> = ends.iter().map(|load| by_expert(load, experts)).collect();
        let unseen: Vec<usize> = (0..experts)
            .filter(|e| {
                !turns[0][*e].is_empty()
                    && turns.iter().filter(|t| t[*e].last() == Some(&true)).count() != 1
            })
            .map(|e| turns[0][e].len())
            .collect();
        assert_eq!(
            unseen, [0; 0],
            "{experts} experts, {items} rows: the last pair of those with so many"
        );
        for load in ends.iter().chain([loud]) {
            for row in load.rows.iter().chain(&load.beside) {
                let mut ids = row.ids.clone();
                ids.sort_unstable();
                ids.dedup();
                assert_eq!(ids.len(), chosen, "{}: an expert twice", row.name);
            }
        }
    }
}

/// The kernel's model loses the last pair of one expert after the other in a step of 1,280 rows:
/// each is refused by the last rows, and a right one is by none.
#[test]
fn a_lost_last_pair_is_refused_whichever_expert_it_is() {
    let ends = &made(SIZES, 1_280)["ladder-end"];
    assert_eq!(count_refused(ends, 128, Wrong::Nothing), 0);
    let taken: Vec<usize> = (0..SIZES.experts)
        .filter(|e| ends[0].rows.iter().any(|r| r.ids.contains(e)))
        .collect();
    assert_eq!(
        taken.len(),
        counts(SIZES, 1_280).len(),
        "every expert that has a pair has one in the last rows"
    );
    for e in taken {
        assert!(
            count_refused(ends, 128, Wrong::LastOf(e)) > 0,
            "the last pair of expert {e}"
        );
    }
}
