#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "tests fail loudly"
)]
use super::{guarded_points, guarded_points_but, guarded_stretches, PointStretch};
use coral_plan_analysis::args::{DeviceAddr, RealArgs};
use coral_tester_facts::box_points::Coords;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::{AffineData, LinearData, VarData, WordData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::BufferIx;
use coral_tester_facts::int_facts::guards_at;

const BASE: u64 = 1 << 44;

fn lin(constant: i64, terms: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.iter().map(|&(c, d)| (c, VarData::Dim(d))).collect(),
        stride_terms: vec![],
    }
}

/// i32 word `index` of buffer `b`.
fn word(b: u64, index: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index,
        kind: WordKindData::I32,
    }
}

/// Buffers of i32 words, buffer `b` at `BASE * (b + 1)`.
fn memory(buffers: &[Vec<i32>]) -> (RealArgs, ByteMemory) {
    let base: Vec<DeviceAddr> = (0..buffers.len() as u64)
        .map(|b| DeviceAddr {
            device: 1,
            offset: BASE * (b + 1),
        })
        .collect();
    let mut mem = ByteMemory::empty();
    for (b, words) in buffers.iter().enumerate() {
        assert!(mem.put(
            base[b],
            words.iter().flat_map(|w| w.to_le_bytes()).collect()
        ));
    }
    (RealArgs { ints: vec![], base }, mem)
}

/// Every box point where the guards hold, in lexicographic order: the reference.
fn full_walk(
    bounds: &[i64],
    guards: &[AffineData],
    args: &RealArgs,
    mem: &ByteMemory,
) -> Vec<Coords> {
    let mut out = Vec::new();
    let mut pt = vec![0i64; bounds.len()];
    if bounds.iter().any(|b| *b <= 0) {
        return out;
    }
    loop {
        if guards_at(mem, args, &pt, guards).expect("defined") {
            out.push(Coords { x: pt.clone() });
        }
        let Some(k) = (0..pt.len()).rev().find(|&k| pt[k] + 1 < bounds[k]) else {
            return out;
        };
        pt[k] += 1;
        pt[k + 1..].fill(0);
    }
}

/// A small deterministic generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

/// **A walk that leaves items out** gives the whole walk's points but theirs, in its order, whether
/// the items are few or many; and it does not visit them: what is over the cap with every item is
/// within it with two.
#[test]
fn a_walk_without_some_items_gives_the_others_points() {
    // Item `x0` of 300 reads the positions up to itself.
    let (args, mem) = memory(&[]);
    let guards = [AffineData {
        linear: lin(0, &[(1, 0), (-1, 1)]),
        words: vec![],
    }];
    let bounds = [300, 300];
    let all = guarded_points(&bounds, &guards, &args, &mem, 1 << 20).expect("walked");
    assert_eq!(all, full_walk(&bounds, &guards, &args, &mem));
    let ends = (1..299).collect();
    for but in [
        [0].into(),
        [299].into(),
        [7, 8, 150].into(),
        (0..300).step_by(2).collect(),
        ends,
        (0..300).collect(),
    ] {
        let got = guarded_points_but(&bounds, &guards, &args, &mem, 1 << 20, &but).expect("walked");
        let want: Vec<Coords> = all
            .iter()
            .filter(|p| !but.contains(&p.x[0]))
            .map(|p| Coords { x: p.x.clone() })
            .collect();
        assert_eq!(got, want, "without {but:?}");
    }
    let cap = 1000;
    assert!(guarded_points(&bounds, &guards, &args, &mem, cap)
        .expect_err("too many")
        .contains("passes 1000 points"));
    let two = guarded_points_but(&bounds, &guards, &args, &mem, cap, &(1..299).collect())
        .expect("two items");
    assert_eq!(two.len(), 1 + 300);
}

/// Random small boxes with random guards, with and without index words: the bounded walk finds
/// exactly the full walk's points, in the same order, each once.
#[test]
fn random_guarded_views_give_the_full_walks_points() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let table: Vec<i32> = (0..16).map(|_| rng.range(-4, 4) as i32).collect();
    let (args, mem) = memory(&[table]);
    let (mut nonempty, mut longer) = (0, 0);
    for case in 0..3000 {
        let rank = rng.range(1, 4) as usize;
        let bounds: Vec<i64> = (0..rank).map(|_| rng.range(1, 5)).collect();
        let guards: Vec<AffineData> = (0..rng.range(0, 3))
            .map(|_| {
                let terms: Vec<(i64, u64)> = (0..rng.range(1, 3))
                    .map(|_| (rng.range(-3, 3), rng.range(0, rank as i64 - 1) as u64))
                    .collect();
                let words = if rng.range(0, 1) == 1 {
                    let d = rng.range(0, rank as i64 - 1) as u64;
                    vec![(
                        rng.range(-2, 2),
                        word(0, lin(rng.range(0, 3), &[(rng.range(0, 2), d)])),
                    )]
                } else {
                    vec![]
                };
                AffineData {
                    linear: lin(rng.range(-4, 4), &terms),
                    words,
                }
            })
            .collect();
        let want = full_walk(&bounds, &guards, &args, &mem);
        let got = guarded_points(&bounds, &guards, &args, &mem, 1 << 20).expect("walks");
        assert_eq!(got, want, "bounds {bounds:?}");
        nonempty += usize::from(!want.is_empty());
        let hold: Vec<usize> = (0..rank).filter(|_| rng.range(0, 3) == 0).collect();
        let found =
            guarded_stretches(&bounds, &guards, &args, &mem, 1 << 20, &NONE, &hold).expect("walks");
        assert_eq!(
            points_of(&found),
            want,
            "stretches of case {case}, bounds {bounds:?}, held {hold:?}"
        );
        assert!(
            found
                .iter()
                .all(|s| s.n > 0 && hold.iter().all(|d| s.step[*d] == 0)),
            "{found:?}"
        );
        assert!(
            found.windows(2).all(|w| w[0].at < w[1].at),
            "in the order of their first points"
        );
        longer += found.iter().filter(|s| s.n > 1).count();
    }
    assert!(nonempty > 500, "the cases keep points: {nonempty}");
    assert!(longer > 500, "and stretches of several: {longer}");
}

const NONE: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();

/// The points of stretches, in order: a point that two of them have stands there twice.
fn points_of(found: &[PointStretch]) -> Vec<Coords> {
    let mut all: Vec<Vec<i64>> = found
        .iter()
        .flat_map(|s| (0..s.n).map(|k| s.point(k)))
        .collect();
    all.sort_unstable();
    all.into_iter().map(|x| Coords { x }).collect()
}

/// Three coordinates tied to one another by random equalities, with random bounds on them beside:
/// the same points, and where all are tied to the first one stretch for each value of the others.
#[test]
fn coordinates_that_are_tied_move_together() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let (args, mem) = memory(&[]);
    let (mut points, mut stretches) = (0, 0);
    for case in 0..2000 {
        let bounds: Vec<i64> = (0..4).map(|_| rng.range(1, 9)).collect();
        // x1 == size * x2 + x3 as a key, its page and its place; or with another sign or factor.
        let (size, sign, more) = (
            rng.range(1, 4),
            if rng.range(0, 1) == 0 { 1 } else { -1 },
            rng.range(-3, 3),
        );
        let tie = |by: i64| AffineData {
            linear: lin(by * more, &[(-by, 1), (by * size, 2), (by * sign, 3)]),
            words: vec![],
        };
        let mut guards = vec![tie(1), tie(-1)];
        for _ in 0..rng.range(0, 2) {
            let terms: Vec<(i64, u64)> = (0..rng.range(1, 3))
                .map(|_| (rng.range(-3, 3), rng.range(0, 3) as u64))
                .collect();
            guards.push(AffineData {
                linear: lin(rng.range(-4, 8), &terms),
                words: vec![],
            });
        }
        let want = full_walk(&bounds, &guards, &args, &mem);
        let found = guarded_stretches(&bounds, &guards, &args, &mem, 1 << 20, &NONE, &[0, 2])
            .expect("walks");
        assert_eq!(points_of(&found), want, "case {case}, {bounds:?}");
        // The row and the page have one value each, and place and key go together.
        let pages: std::collections::BTreeSet<(i64, i64)> =
            want.iter().map(|p| (p.x[0], p.x[2])).collect();
        assert_eq!(found.len(), pages.len(), "case {case}, {bounds:?}");
        points += want.len();
        stretches += found.len();
    }
    assert!(
        points > 2 * stretches && stretches > 1000,
        "{points} points in {stretches}"
    );
}

/// **A row that reads every key before it, over the most points a walk may visit**: 1,280 rows of
/// one request with 262,136 keys in pages of 64, as an attention over a prompt has them. Its points
/// are counted by hand, and the walk takes some steps for a row and page. Point by point it is
/// refused.
#[test]
fn a_long_window_is_a_stretch_for_each_page() {
    let (args, mem) = memory(&[]);
    let (rows, keys, cells) = (1280i64, 262_144i64, 64i64);
    let before = 262_136 - rows;
    // key <= rows before + row, and key == 64 * page + place.
    let guards = [
        AffineData {
            linear: lin(before, &[(1, 0), (-1, 1)]),
            words: vec![],
        },
        AffineData {
            linear: lin(0, &[(cells, 2), (1, 3), (-1, 1)]),
            words: vec![],
        },
        AffineData {
            linear: lin(0, &[(-cells, 2), (-1, 3), (1, 1)]),
            words: vec![],
        },
    ];
    let bounds = [rows, keys, keys / cells, cells];
    let cap = 1 << 26;
    let found = guarded_stretches(&bounds, &guards, &args, &mem, cap, &NONE, &[0, 2])
        .expect("within the cap");
    let want: i64 = (0..rows).map(|r| before + r + 1).sum();
    assert_eq!(found.iter().map(|s| s.n).sum::<i64>(), want);
    assert!(want > cap as i64, "{want} points");
    let mut next = found.iter();
    for r in 0..rows {
        for page in 0..=(before + r) / cells {
            let n = cells.min(before + r + 1 - page * cells);
            // One point goes nowhere.
            let by = i64::from(n > 1);
            let want = PointStretch {
                at: vec![r, page * cells, page, 0],
                step: vec![0, by, 0, by],
                n,
            };
            assert_eq!(next.next(), Some(&want));
        }
    }
    assert_eq!(next.next(), None);
    assert!(
        guarded_points(&bounds, &guards, &args, &mem, 1 << 20).is_err(),
        "point by point it is refused"
    );
}

/// **A weight that is stored a row for each input takes two steps a number**, one for its place in
/// the row and one for the number itself: the box is (item, 1, number, output, input), and a number
/// is `inputs * output + input`.
#[test]
fn a_weight_by_input_takes_two_steps_a_number() {
    let (args, mem) = memory(&[]);
    let (outputs, inputs) = (24i64, 40i64);
    let same = |c: i64| AffineData {
        linear: lin(0, &[(c, 2), (-c * inputs, 3), (-c, 4)]),
        words: vec![],
    };
    let (bounds, guards) = (
        [1, 1, outputs * inputs, outputs, inputs],
        [same(1), same(-1)],
    );
    // The start, the two coordinates of one value, and each output.
    let steps = (3 + outputs + 2 * outputs * inputs) as u64;
    let found = guarded_points(&bounds, &guards, &args, &mem, steps).expect("within the cap");
    assert_eq!(found.len() as i64, outputs * inputs);
    assert!(found
        .iter()
        .zip(0..)
        .all(|(p, e)| p.x == [0, 0, e, e / inputs, e % inputs]));
    assert!(guarded_points(&bounds, &guards, &args, &mem, steps - 1).is_err());
}

/// The paged form (rank 6: row t, window position j, element e, request s, page slot p, row in page
/// r) over a box of 2 x 131072 x 4 x 3 x 8192 x 16 points, with an empty request in the middle:
/// starts [0, 1, 1, 2], lengths [5, 0, 17]. Row 0 is request 0 with 5 positions; row 1 is request 2
/// with 17; request 1 has none.
#[test]
fn the_paged_hole_case_walks_only_its_window() {
    let (args, mem) = memory(&[vec![0, 1, 1, 2], vec![5, 0, 17]]);
    let (starts, lens) = (0, 1);
    let t_s = word(starts, lin(0, &[(1, 3)]));
    let t_next = || word(starts, lin(1, &[(1, 3)]));
    let len = word(lens, lin(0, &[(1, 3)]));
    let guards = vec![
        AffineData {
            linear: lin(0, &[(1, 0)]),
            words: vec![(-1, t_s)],
        },
        AffineData {
            linear: lin(-1, &[(-1, 0)]),
            words: vec![(1, t_next())],
        },
        AffineData {
            linear: lin(0, &[(1, 0), (-1, 1)]),
            words: vec![(1, len), (-1, t_next())],
        },
        AffineData {
            linear: lin(0, &[(16, 4), (1, 5), (-1, 1)]),
            words: vec![],
        },
        AffineData {
            linear: lin(0, &[(-16, 4), (-1, 5), (1, 1)]),
            words: vec![],
        },
    ];
    let bounds = [2, 131_072, 4, 3, 8192, 16];
    let got = guarded_points(&bounds, &guards, &args, &mem, 1 << 20).expect("walks");
    let mut want = Vec::new();
    for (t, s, members) in [(0i64, 0i64, 5i64), (1, 2, 17)] {
        for j in 0..members {
            for e in 0..4 {
                want.push(Coords {
                    x: vec![t, j, e, s, j / 16, j % 16],
                });
            }
        }
    }
    assert_eq!(got, want);
}

/// The KV write's pool view (row t, element e, page p, row in page r; `16p + r = slot[t]`) at 256
/// rows over 65 pages: the walk fixes the row first, whose slot word pins the page and the row in
/// it, so it visits about one point a kept point. By count alone it would fix the page first (65
/// < 256) and try every row for every page.
#[test]
fn a_slot_word_is_fixed_before_the_page_it_pins() {
    let (rows, pages) = (256i64, 65i64);
    let slots: Vec<i32> = (0..rows as i32)
        .map(|t| 16 + (t * 4) % (16 * (pages as i32 - 1)))
        .collect();
    let (args, mem) = memory(std::slice::from_ref(&slots));
    let slot = || word(0, lin(0, &[(1, 0)]));
    let guards = vec![
        AffineData {
            linear: lin(0, &[(16, 2), (1, 3)]),
            words: vec![(-1, slot())],
        },
        AffineData {
            linear: lin(0, &[(-16, 2), (-1, 3)]),
            words: vec![(1, slot())],
        },
    ];
    let bounds = [rows, 2, pages, 16];
    // Kept points: rows * 2; the cap is ten visits a kept point, far below rows * pages.
    let got = guarded_points(&bounds, &guards, &args, &mem, 10 * 2 * rows as u64)
        .expect("walks within the cap");
    let want: Vec<Coords> = (0..rows)
        .flat_map(|t| {
            let s = i64::from(slots[t as usize]);
            (0..2).map(move |e| Coords {
                x: vec![t, e, s / 16, s % 16],
            })
        })
        .collect();
    assert_eq!(got, want);
}

/// A view whose guards bound nothing and whose box is past the cap is refused, not walked.
#[test]
fn an_unbounded_box_past_the_cap_is_refused() {
    let (args, mem) = memory(&[]);
    let guards = vec![AffineData {
        linear: lin(0, &[(1, 0)]),
        words: vec![],
    }];
    let err = guarded_points(&[1000, 1000], &guards, &args, &mem, 10_000).expect_err("refused");
    assert!(err.contains("passes 10000 points"), "{err}");
    let all = guarded_points(&[3, 4], &guards, &args, &mem, 10_000).expect("small box walks");
    assert_eq!(all.len(), 12);
}

/// A box with more items than one part holds is walked in parts: the same points in the same order,
/// and the cap counts every part's visits.
#[test]
fn a_walk_in_parts_gives_the_full_walks_points() {
    let items = 3 * super::SPLIT + 17;
    let table: Vec<i32> = (0..items as i32).map(|i| (i * 7) % 11 - 3).collect();
    let (args, mem) = memory(&[table]);
    // Row i keeps the points j <= table[i], none where that is negative.
    let guards = vec![AffineData {
        linear: lin(0, &[(-1, 1)]),
        words: vec![(1, word(0, lin(0, &[(1, 0)])))],
    }];
    let bounds = [items, 6, 2];
    let want = full_walk(&bounds, &guards, &args, &mem);
    assert!(want.len() > items as usize, "{} points", want.len());
    assert_eq!(
        guarded_points(&bounds, &guards, &args, &mem, 1 << 20).expect("walks"),
        want
    );
    let err = guarded_points(&bounds, &guards, &args, &mem, want.len() as u64 / 2)
        .expect_err("past the cap");
    assert!(err.contains("passes"), "{err}");
}
