//! **The sets of bytes of the engine part, tested by themselves**
//! (tests/graph_order/engine/ranges.rs), whose own programs need a card.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/engine/edits.rs"]
mod edits;
#[path = "graph_order/engine/own.rs"]
#[allow(
    dead_code,
    reason = "how a graph is sent is tested in qualify_graph.rs"
)]
mod own;
#[path = "graph_order/engine/ranges.rs"]
mod ranges;
#[path = "graph_order/engine/reading.rs"]
#[allow(dead_code, reason = "tested in engine_words.rs")]
mod reading;
#[path = "graph_order/engine/seen.rs"]
#[allow(dead_code, reason = "tested in engine_items.rs")]
mod seen;
#[path = "graph_order/engine/unit.rs"]
#[allow(dead_code, reason = "the rest of a unit needs a plan")]
mod unit;

use coral_oracle::views::{view_bytes, BufRange, Units};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData;
use coral_plan_analysis::args::{DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use edits::{each_has_its_launch, Edit};
use ranges::{
    asked, blocks_in, both, bytes, changed, classes, cut, cut_alike, joined, joined_strips,
    laid_in, lies, read_for_more, rounds, without, written_first, Asked, Classes, Lies, Span,
    Strip, BLOCK,
};

fn to_usize(n: u64) -> usize {
    usize::try_from(n).expect("a small number")
}

/// Random numbers of one seed: what a seed made is made again by it alone.
struct Dice(u64);

impl Dice {
    fn of_seed(seed: u64) -> Dice {
        Dice(seed.wrapping_mul(0xA076_1D64_78BD_642F))
    }

    fn below(&mut self, n: u64) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x ^ (x >> 31)) % n
    }

    fn of<T: Copy>(&mut self, all: &[T]) -> T {
        all[to_usize(self.below(all.len() as u64))]
    }
}

/// The seeds that a random test goes through: `CORAL_RANDOM_SEEDS=FROM..TO` for others, so also for
/// one alone.
fn seeds(most: u64) -> std::ops::Range<u64> {
    let Ok(text) = std::env::var("CORAL_RANDOM_SEEDS") else {
        return 0..most;
    };
    let ends = text
        .split_once("..")
        .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
    let (from, to) = ends.expect("CORAL_RANDOM_SEEDS=FROM..TO");
    from..to
}

fn span_between(at: u64, end: u64) -> Span {
    Span {
        gpu: 0,
        at,
        bytes: end - at,
    }
}

/// The set `bits` of the 12 bytes of two GPUs, as spans.
fn of(bits: u32) -> Vec<Span> {
    joined(
        (0..12u32)
            .filter(|i| bits >> i & 1 == 1)
            .map(|i| Span {
                gpu: i as usize / 6,
                at: u64::from(i % 6),
                bytes: 1,
            })
            .collect(),
    )
}

/// Every pair of sets of 12 bytes on two GPUs, against the same question asked bit by bit.
#[test]
fn sets_of_bytes_are_what_their_bits_say() {
    let all: Vec<Vec<Span>> = (0..1 << 12).map(of).collect();
    for a in 0..1usize << 12 {
        // Every set against every 7th, beginning at another one each time.
        for b in (a % 7..1 << 12).step_by(7) {
            assert_eq!(
                without(&all[a], &all[b]),
                all[a & !b],
                "{a:b} without {b:b}"
            );
            assert_eq!(both(&all[a], &all[b]), all[a & b], "{a:b} and {b:b}");
        }
        assert_eq!(bytes(&all[a]), u64::from(a.count_ones()));
    }
}

/// **Pieces laid into those before them are the same bytes**: any few of them on two GPUs, one
/// after the other, against each byte written by itself.
#[test]
fn pieces_laid_in_are_the_same_bytes() {
    let mut seed = 7u64;
    let mut next = |n: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % n
    };
    let (mut fewer, mut kept) = (0, 0);
    for _ in 0..20_000 {
        let n = 1 + next(6);
        let all: Vec<(Span, Vec<u8>)> = (0..n)
            .map(|k| {
                let (gpu, at, bytes) = (to_usize(next(2)), next(12), 1 + next(9));
                (
                    Span { gpu, at, bytes },
                    (0..bytes)
                        .map(|b| u8::try_from(16 * k + b).expect("a byte"))
                        .collect(),
                )
            })
            .collect();
        let written = |all: &[(Span, Vec<u8>)]| {
            let mut out = std::collections::BTreeMap::new();
            for (x, bytes) in all {
                (x.at..x.end())
                    .zip(bytes)
                    .for_each(|(at, b)| _ = out.insert((x.gpu, at), *b));
            }
            out
        };
        let laid = laid_in(all.clone());
        assert_eq!(written(&laid), written(&all), "{all:?}");
        fewer += usize::from(laid.len() < all.len());
        kept += usize::from(laid.len() == all.len());
    }
    assert!(
        fewer > 1000 && kept > 1000,
        "{fewer} with a piece laid in, {kept} without"
    );
}

/// **Strips are their pieces**: joined they are the same bytes, and cut alike each piece stays with
/// its item, while two strips have the same pieces or none. Every pair of up to 5 pieces over 8
/// places, in two steps, beside one that goes another way and one on the other GPU.
#[test]
fn strips_cut_alike_have_the_same_pieces_or_none() {
    let strip = |gpu, at, by, n| Strip {
        first: Span { gpu, at, bytes: 2 },
        by,
        n,
    };
    let some: Vec<Strip> = (0..8)
        .flat_map(|k| (1..=5).map(move |n| (k, n)))
        .map(|(k, n)| strip(0, 6 * k, 6, n))
        .collect();
    let mut shared = 0;
    for a in &some {
        for b in &some {
            let all = [
                (0, *a),
                (1, *b),
                (2, strip(0, 3, 4, 7)),
                (2, strip(1, 0, 6, 5)),
                (3, Strip::from(span_between(1, 60))),
            ];
            let pieces = |all: &[(usize, Strip)]| {
                let mut out: Vec<(usize, Span)> = all
                    .iter()
                    .flat_map(|(i, x)| x.each().map(move |y| (*i, y)))
                    .collect();
                out.sort_unstable();
                out
            };
            let cut = cut_alike(&all);
            assert_eq!(pieces(&cut), pieces(&all), "{a:?}, {b:?}");
            for (_, x) in &cut {
                let (x, all) = (x, cut.iter().map(|y| y.1).filter(|y| y != x));
                assert!(
                    all.flat_map(|y| y.each()).all(|y| x.each().all(|z| z != y)),
                    "{a:?}, {b:?}: {x:?} in part"
                );
            }
            assert_eq!(a.same(b), a.each().eq(b.each()), "{a:?}, {b:?}");
            shared += usize::from(
                cut.iter()
                    .any(|x| x.0 == 0 && cut.contains(&(1, x.1)) && x.1.n > 1),
            );
            assert_eq!(
                joined_strips(all.iter().map(|x| x.1)),
                Ok(joined(pieces(&all).into_iter().map(|x| x.1).collect())),
                "{a:?}, {b:?}"
            );
        }
    }
    assert!(shared > 100, "{shared} pairs share several pieces");
    // How far the next one would be is nothing that one piece alone has.
    assert!(
        strip(0, 6, 6, 1).same(&strip(0, 6, 0, 1)) && !strip(0, 6, 6, 2).same(&strip(0, 6, 4, 2))
    );
    let back = Strip::of(span_between(40, 42), -6, 3);
    assert_eq!(
        (back.each().collect::<Vec<_>>(), back.whole()),
        (
            vec![
                span_between(28, 30),
                span_between(34, 36),
                span_between(40, 42)
            ],
            span_between(28, 42)
        )
    );
    assert_eq!(
        Strip::of(span_between(40, 42), 0, 3)
            .each()
            .collect::<Vec<_>>(),
        [span_between(40, 42)]
    );
}

/// **What is said of a strip is said of each of its pieces**: over random strips of a few items,
/// among them pieces that stand alone, two steps in one place and pieces that lie over each other,
/// the items that have a cut strip are those that have each of its pieces, by the pieces one by
/// one. The two ways to go wrong are told apart, each with the first seed: a piece alone in a strip
/// of another item, and strips of two steps.
#[test]
fn random_strips_cut_alike_have_the_items_of_each_piece() {
    let mut red = std::collections::BTreeMap::<&str, (usize, String)>::new();
    let (all_seeds, mut shared) = (seeds(20_000), 0);
    for seed in all_seeds.clone() {
        let d = &mut Dice::of_seed(seed);
        // In half of them all go one step: only there strips of several pieces are cut and stay
        // strips.
        let steps = if d.below(2) == 0 {
            &[0, 8, 8][..]
        } else {
            &[0, 4, 6, 8, 8, 12, 16][..]
        };
        let all: Vec<(usize, Strip)> = (0..2 + d.below(5))
            .map(|_| {
                let by = d.of(steps);
                let first = Span {
                    gpu: usize::from(d.below(8) == 0),
                    at: 2 * d.below(12),
                    bytes: d.of(&[2, 4, 4, 8]),
                };
                (
                    to_usize(d.below(4)),
                    Strip {
                        first,
                        by,
                        n: if by == 0 { 1 } else { 1 + d.below(5) },
                    },
                )
            })
            .collect();
        let pieces = |all: &[(usize, Strip)]| {
            let each =
                |(item, x): &(usize, Strip)| x.each().map(|y| (*item, y)).collect::<Vec<_>>();
            all.iter()
                .flat_map(each)
                .collect::<std::collections::BTreeSet<(usize, Span)>>()
        };
        let cut = cut_alike(&all);
        assert_eq!(pieces(&cut), pieces(&all), "seed {seed}: {all:?}");
        let mut said = std::collections::BTreeSet::new();
        for (_, x) in &cut {
            let of_strip: Vec<usize> = (0..4)
                .filter(|i| cut.iter().any(|y| y.0 == *i && y.1.same(x)))
                .collect();
            shared += usize::from(of_strip.len() > 1 && x.n > 1);
            for piece in x.each() {
                let has = |i: &usize| {
                    all.iter()
                        .any(|y| y.0 == *i && y.1.each().any(|z| z == piece))
                };
                let of_piece: Vec<usize> = (0..4).filter(has).collect();
                if of_piece == of_strip {
                    continue;
                }
                let alone = all.iter().any(|y| y.1.n == 1 && y.1.first == piece);
                let what = if alone { "a piece alone" } else { "two steps" };
                said.insert((
                    what,
                    format!("{x:?} is of the items {of_strip:?}, and its piece {piece:?} of {of_piece:?}"),
                ));
            }
        }
        for (what, why) in said {
            red.entry(what)
                .or_insert_with(|| (0, format!("first at seed {seed}, {all:?}: {why}")))
                .0 += 1;
        }
    }
    let lines: Vec<String> = red
        .iter()
        .map(|(what, (n, first))| format!("{what}: {n} times, {first}"))
        .collect();
    assert!(
        red.is_empty(),
        "of the seeds {all_seeds:?}\n{}",
        lines.join("\n")
    );
    assert!(
        all_seeds.end - all_seeds.start < 20_000 || shared > 500,
        "{shared} strips of several pieces are shared"
    );
}

/// How many bytes each of five buffers has.
const LONG: u64 = 64;

/// A plan with nothing but five buffers of one length, on two GPUs in turn: two stores and three
/// tables.
fn five_alike() -> std::sync::Arc<DeploymentData> {
    let line = |n: u64| LinearData {
        constant: n.cast_signed(),
        terms: vec![],
        stride_terms: vec![],
    };
    let frame = FrameData {
        params: vec![],
        allocs: (0..5)
            .map(|b| AllocData {
                device: b % 2,
                tiles: vec![line(LONG)],
            })
            .collect(),
        buffers: (0..5)
            .map(|b| BufferData {
                alloc: b,
                first: 0,
                count: 1,
            })
            .collect(),
    };
    let plan = PlanData {
        units: vec![],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame,
        captured: None,
        hints: vec![],
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    let g1 = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: hist,
    };
    let policy = PolicyData {
        ops: vec![],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    std::sync::Arc::new(DeploymentData {
        policy,
        devices: vec![],
        reference_graph: g1,
        cert: vec![],
        contracts: vec![],
        plans: vec![plan],
    })
}

/// **What is found in memory is what a walk of the very view gives**, over random views asked one
/// after the other in one process: each beside others that differ from it in the buffer of one word
/// or one cell alone, under tables that change between two calls and of which two have the same
/// words, on two GPUs.
#[test]
fn random_views_from_memory_are_those_of_a_walk_of_their_own() {
    let d_all = five_alike();
    let base: Vec<DeviceAddr> = (0..5)
        .map(|b| DeviceAddr {
            device: b % 2,
            offset: 0x1000 * (b + 1),
        })
        .collect();
    let args = RealArgs { ints: vec![], base };
    let (all_seeds, mut red, mut asked) = (
        seeds(4000),
        std::collections::BTreeMap::<String, (usize, String)>::new(),
        0,
    );
    for seed in all_seeds.clone() {
        let d = &mut Dice::of_seed(seed);
        // The words of a table: one of two lists, so that two of three tables are alike.
        let mems: Vec<ByteMemory> = (0..3)
            .map(|_| {
                let lists: [Vec<i32>; 2] = std::array::from_fn(|_| {
                    (0..LONG / 4)
                        .map(|_| i32::try_from(d.below(4)).expect("a small number"))
                        .collect()
                });
                let mut mem = ByteMemory::empty();
                for base in &args.base[2..5] {
                    let list = &lists[usize::from(d.below(4) == 0)];
                    mem.replace(*base, list.iter().flat_map(|w| w.to_le_bytes()).collect());
                }
                mem
            })
            .collect();
        let bounds: Vec<i64> = (0..1 + d.below(3))
            .map(|_| 1 + d.below(3).cast_signed())
            .collect();
        let line = |d: &mut Dice, by: &[i64]| LinearData {
            constant: d.below(3).cast_signed() * by[by.len() - 1],
            terms: (0..bounds.len() as u64)
                .map(|x| (d.of(by), VarData::Dim(x)))
                .collect(),
            stride_terms: vec![],
        };
        let word = |d: &mut Dice| WordData {
            buffer: BufferIx(2 + d.below(3)),
            index: line(d, &[0, 1, 1]),
            kind: WordKindData::I32,
        };
        let affine = |d: &mut Dice, by: &[i64], words: u64, times: i64| AffineData {
            linear: line(d, by),
            words: (0..words).map(|_| (times, word(d))).collect(),
        };
        let cell = |d: &mut Dice| {
            let words = d.below(2);
            CellData {
                buffer: BufferIx(d.below(5)),
                offset: affine(d, &[0, 4], words, 4),
                width: 4,
            }
        };
        let (guards, cells) = (d.below(3), 1 + d.below(3));
        let first = ViewData {
            rank: bounds.len() as u64,
            bounds: bounds
                .iter()
                .map(|b| LinearData {
                    constant: *b,
                    terms: vec![],
                    stride_terms: vec![],
                })
                .collect(),
            guards: (0..guards)
                .map(|_| {
                    let words = d.below(3);
                    affine(d, &[0, 1, -1], words, 1)
                })
                .collect(),
            cells: (0..cells).map(|_| cell(d)).collect(),
            write_units: if d.below(2) == 0 {
                vec![]
            } else {
                vec![cell(d)]
            },
            codec: 0,
            lane: LinearData {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            },
        };
        // The same with one buffer another one.
        let mut views = vec![first];
        for _ in 0..3 {
            let mut v = views[to_usize(d.below(views.len() as u64))].clone();
            let to = BufferIx(2 + d.below(3));
            let cells = v.cells.iter_mut().chain(&mut v.write_units);
            let (mut words, mut of_cells) = (vec![], vec![]);
            for c in cells {
                of_cells.push(&mut c.buffer);
                words.extend(c.offset.words.iter_mut().map(|w| &mut w.1.buffer));
            }
            words.extend(
                v.guards
                    .iter_mut()
                    .flat_map(|g| &mut g.words)
                    .map(|w| &mut w.1.buffer),
            );
            let some = if words.is_empty() || d.below(3) == 0 {
                of_cells
            } else {
                words
            };
            let which = to_usize(d.below(some.len() as u64));
            if let Some(b) = some.into_iter().nth(which) {
                *b = to;
            }
            views.push(v);
        }
        for call in 0..12 {
            let (v, m) = (&views[to_usize(d.below(4))], to_usize(d.below(3)));
            let (units, item_0) = (
                d.of(&[Units::Cells, Units::WriteUnits, Units::Words]),
                d.below(4) == 0,
            );
            let at = unit::At {
                d: &d_all,
                plan: 0,
                args: &args,
                mem: &mems[m],
                uploads: &[],
                members: &[],
                storage: &[],
                first_row: 0,
            };
            let mut one = v.clone();
            if item_0 {
                one.bounds[0].constant = one.bounds[0].constant.min(1);
            }
            let place = |r: BufRange| {
                let base = &args.base[to_usize(r.buffer.0)];
                Span {
                    gpu: to_usize(base.device),
                    at: base.offset + r.start,
                    bytes: r.end - r.start,
                }
            };
            let right = view_bytes(&d_all.plans[0].frame, &one, &args, &mems[m], units);
            let right = right
                .ok()
                .map(|x| joined(x.into_iter().map(place).collect()));
            let found = at.lying(v, units, item_0).ok();
            asked += usize::from(right.as_ref().is_some_and(|x| !x.is_empty()));
            if found != right {
                let why = format!("first at seed {seed}, call {call}: {found:x?}, and a walk of its own {right:x?}");
                red.entry(format!("{units:?}"))
                    .or_insert_with(|| (0, why))
                    .0 += 1;
            }
        }
    }
    let lines: Vec<String> = red
        .iter()
        .map(|(what, (n, first))| format!("{what}: {n} times, {first}"))
        .collect();
    assert!(
        red.is_empty(),
        "of the seeds {all_seeds:?}\n{}",
        lines.join("\n")
    );
    assert!(
        all_seeds.end - all_seeds.start < 4000 || asked > 10_000,
        "{asked} calls had bytes"
    );
}

/// How bytes lie to a set, asked of every span and every set of 12 bytes on two GPUs, against each
/// byte by itself.
#[test]
fn bytes_lie_inside_a_set_or_outside_or_across() {
    for all in (0..1 << 12).step_by(5).map(of) {
        for (gpu, at, end) in
            (0..2).flat_map(|g| (0..6).flat_map(move |a| (a + 1..=6).map(move |e| (g, a, e))))
        {
            let x = Span {
                gpu,
                at,
                bytes: end - at,
            };
            let inside = bytes(&both(&[x], &all));
            let want = match inside {
                0 => Lies::Outside,
                n if n == x.bytes => Lies::Inside,
                _ => Lies::Across,
            };
            assert_eq!(lies(&x, &all), want, "{x:?} and {all:?}");
        }
    }
}

/// **A list out of order is refused by name**, and one whose spans lie over each other: each list
/// is gone through once, so a span after a later one would be passed over. `without` would leave
/// too much then, and `both`, which asks it twice, would find too little.
#[test]
fn a_list_out_of_order_is_refused_by_name() {
    let (turned, over) = (
        [span_between(8, 12), span_between(0, 4)],
        [span_between(0, 4), span_between(2, 6)],
    );
    let refused = |f: &(dyn Fn() -> Vec<Span> + std::panic::RefUnwindSafe)| {
        let why = std::panic::catch_unwind(f).expect_err("a list out of order");
        why.downcast_ref::<String>()
            .is_some_and(|w| w.starts_with("spans out of order, or over each other: "))
    };
    for bad in [turned, over] {
        assert!(
            refused(&|| without(&[span_between(0, 4)], &bad))
                && refused(&|| both(&[span_between(0, 4)], &bad)),
            "{bad:x?} second"
        );
        assert!(
            refused(&|| without(&bad, &[span_between(0, 4)]))
                && refused(&|| both(&bad, &[span_between(0, 4)])),
            "{bad:x?} first"
        );
    }
    // Two that touch are in order.
    assert_eq!(
        both(
            &[span_between(0, 12)],
            &[span_between(0, 4), span_between(4, 8)]
        ),
        [span_between(0, 8)]
    );
}

/// One unit of two events: the first reads its input, a table, an error word and a row that nobody
/// names, and writes a sum and the error word; the second reads the sum and writes the result.
#[test]
fn each_byte_of_a_unit_has_its_class() {
    let (input, table, error, junk, sum, result) = (
        span_between(0, 8),
        span_between(8, 12),
        span_between(12, 16),
        span_between(16, 24),
        span_between(24, 32),
        span_between(32, 40),
    );
    let events = [
        (vec![input, table, error, junk], vec![sum, error]),
        (vec![sum, table], vec![result]),
    ];
    let got = classes(&events, &[input], &[table], &[result]);
    let want = Classes {
        scratch: vec![sum],
        kept: vec![error],
        unnamed: vec![junk],
        may_write: vec![error, span_between(24, 40)],
    };
    assert_eq!(got, want);
    // Read by the second event alone, the sum is junk to it: a launch was left out of the contract,
    // or its writes.
    let got = classes(
        &[(vec![input], vec![]), (vec![sum], vec![result])],
        &[input],
        &[],
        &[result],
    );
    assert_eq!(got.unnamed, [sum]);
    // A result in place of an input is an output, and no scratch.
    let got = classes(&[(vec![input], vec![input])], &[input], &[], &[input]);
    assert_eq!(
        (got.scratch, got.kept, got.unnamed),
        (vec![], vec![], vec![])
    );
}

/// A copy takes bytes of one allocation: two that lie side by side are one set of bytes, and two
/// copies.
#[test]
fn no_piece_lies_across_two_allocations() {
    let allocs = [(100, 50), (150, 10), (160, 1000), (2000, 8)];
    let weights = joined(vec![
        span_between(100, 150),
        span_between(150, 160),
        span_between(160, 300),
    ]);
    assert_eq!(
        weights,
        [span_between(100, 300)],
        "the two borders are gone from the set"
    );
    assert_eq!(
        cut(&weights[0], &allocs, 1 << 26),
        Ok(vec![
            span_between(100, 150),
            span_between(150, 160),
            span_between(160, 300)
        ])
    );
    // From inside one allocation to inside the next, and in pieces that end at the border too.
    assert_eq!(
        cut(&span_between(140, 170), &allocs, 1 << 26),
        Ok(vec![
            span_between(140, 150),
            span_between(150, 160),
            span_between(160, 170)
        ])
    );
    assert_eq!(
        cut(&span_between(140, 170), &allocs, 8),
        Ok(vec![
            span_between(140, 148),
            span_between(148, 150),
            span_between(150, 158),
            span_between(158, 160),
            span_between(160, 168),
            span_between(168, 170)
        ])
    );
    assert_eq!(cut(&span_between(2000, 2000), &allocs, 8), Ok(vec![]));
    // Before all of them, past an allocation's end into a hole, and past the last.
    for x in [
        span_between(99, 101),
        span_between(1159, 1161),
        span_between(1500, 1501),
        span_between(2007, 2009),
    ] {
        assert!(cut(&x, &allocs, 8).is_err(), "{x:?}");
    }
}

/// Of a unit that states no value the bytes that changed are its results. A launch that does
/// nothing changes none, and one that writes one byte too many shows it.
#[test]
fn only_the_bytes_that_changed_are_told() {
    let at = Span {
        gpu: 1,
        at: 100,
        bytes: 6,
    };
    let on = |at: u64, bytes: u64| Span { gpu: 1, at, bytes };
    assert_eq!(changed(&at, b"abcdef", b"abcdef"), []);
    assert_eq!(changed(&at, b"abcdef", b"XbcXYf"), [on(100, 1), on(103, 2)]);
    assert_eq!(changed(&at, b"abcdef", b"XYZXYZ"), [at]);
}

/// A fact about index words is asked before the unit runs, or is about words that the unit makes
/// first. Any other is told: a kernel would go by a word that nobody looked at.
#[test]
fn a_fact_that_nobody_asks_is_told() {
    let (table, made, own) = (
        span_between(0, 8),
        span_between(8, 16),
        span_between(16, 24),
    );
    let there = [table, made];
    let ask = |words: &[Option<Span>]| asked(words, &there, &[own]);
    assert_eq!(
        ask(&[Some(span_between(0, 1)), Some(span_between(8, 9))]),
        Asked::Before
    );
    assert_eq!(
        ask(&[Some(span_between(0, 1)), Some(span_between(16, 17))]),
        Asked::OnItsWay
    );
    // Words that an earlier unit left and that no port and no event tells of; the same beside a
    // word that is known; and a buffer on no GPU.
    assert_eq!(ask(&[Some(span_between(24, 25))]), Asked::Nobody);
    assert_eq!(
        ask(&[Some(span_between(16, 17)), Some(span_between(24, 25))]),
        Asked::Nobody
    );
    assert_eq!(
        ask(&[Some(span_between(24, 25)), Some(span_between(16, 17))]),
        Asked::Nobody
    );
    assert_eq!(ask(&[None, Some(span_between(0, 1))]), Asked::Nobody);
    // The same address on the other GPU is another word.
    assert_eq!(
        ask(&[Some(Span {
            gpu: 1,
            ..span_between(0, 1)
        })]),
        Asked::Nobody
    );
    // With nothing written before the fact the unit's own words are nobody's: a launch after it is
    // too late.
    assert_eq!(
        asked(&[Some(span_between(16, 17))], &there, &[]),
        Asked::Nobody
    );
    // A launch may write a buffer from another byte than its first on.
    assert_eq!(
        ask(&[Some(span_between(12, 13)), Some(span_between(20, 40))]),
        Asked::OnItsWay
    );
    assert_eq!(
        asked(
            &[Some(span_between(40, 60))],
            &there,
            &[span_between(48, 52)]
        ),
        Asked::OnItsWay
    );
}

/// **What is told as asked on the way is asked there**: the two go by one rule. A buffer without a
/// byte has no word that a launch wrote, wherever it lies.
#[test]
fn a_fact_told_as_asked_on_the_way_is_asked_there() {
    let own = [span_between(16, 24)];
    for (from, end) in (12..28).flat_map(|from| (from..30).map(move |end| (from, end))) {
        let words = [Some(span_between(from, end))];
        let first = written_first(&words, &own);
        assert_eq!(
            first,
            (from..end).any(|x| (16..24).contains(&x)),
            "{from} to {end}"
        );
        assert_eq!(
            asked(&words, &[], &own) == Asked::OnItsWay,
            first,
            "{from} to {end}"
        );
    }
}

/// **A word that an earlier launch writes is told by its place, in whatever order the buffers are
/// named**: none where nothing was written, and the other GPU's address is another word.
#[test]
fn a_word_that_the_unit_writes_first_is_told() {
    let own = [span_between(16, 24), span_between(40, 48)];
    let far = [Some(span_between(40, 41)), None, Some(span_between(0, 1))];
    assert!(
        written_first(&far, &own)
            && written_first(
                &[Some(span_between(0, 1)), Some(span_between(23, 24))],
                &own
            )
    );
    assert!(
        !written_first(&far, &[])
            && !written_first(
                &[Some(span_between(32, 33)), Some(span_between(24, 25))],
                &own
            )
    );
    assert!(!written_first(
        &[Some(Span {
            gpu: 1,
            ..span_between(16, 17)
        })],
        &own
    ));
    // A buffer whose first word stays, and one that ends where the written bytes begin.
    assert!(
        written_first(&[Some(span_between(8, 20))], &own)
            && !written_first(&[Some(span_between(8, 16))], &own)
    );
}

/// Every edit has a launch that it changes, on each GPU that it is for. One that has none would
/// show nothing, and a check would call its unit blind, or clean.
#[test]
fn an_edit_that_changes_nothing_is_refused() {
    let moved = |launch| Edit::Pointer {
        launch,
        slot: 0,
        by: 8,
    };
    let gone = |launch| Edit::Leave { launch };
    let later = |gpu, launch, after| Edit::Later { gpu, launch, after };
    let right: [(Vec<Edit>, &[usize]); 6] = [
        (vec![], &[0, 0]),
        (vec![moved(1), gone(0)], &[2]),
        (vec![moved(2)], &[3, 3]),
        // A unit of one GPU of two: the other launches nothing of it.
        (vec![gone(1)], &[2, 0]),
        (vec![gone(1)], &[0, 2]),
        (vec![later(1, 0, 2)], &[3, 3]),
    ];
    for (edits, launches) in right {
        assert_eq!(
            each_has_its_launch(&edits, launches),
            Ok(()),
            "{edits:?} of {launches:?}"
        );
    }
    let wrong: [(Vec<Edit>, &[usize]); 11] = [
        (vec![gone(2)], &[2]),
        (vec![moved(2)], &[2, 3]),
        (vec![gone(0)], &[0, 0]),
        (vec![gone(0)], &[]),
        // A GPU that is not there, one that launches nothing, a launch that is not there, and one
        // that is no later one.
        (vec![later(2, 0, 1)], &[3, 3]),
        (vec![later(1, 0, 1)], &[3, 0]),
        (vec![later(1, 0, 3)], &[4, 3]),
        (vec![later(0, 1, 1)], &[3, 3]),
        (vec![later(0, 2, 1)], &[3, 3]),
        // The second takes the first's launch away.
        (vec![moved(1), gone(1)], &[2]),
        (vec![gone(1), gone(1)], &[2]),
    ];
    for (edits, launches) in wrong {
        assert!(
            each_has_its_launch(&edits, launches).is_err(),
            "{edits:?} of {launches:?}"
        );
    }
}

/// The line before a run that is wrong on purpose names the launch, the slot and the way.
#[test]
fn an_edit_is_told_with_its_launch_and_slot() {
    let moved = |launch, slot, by| Edit::Pointer { launch, slot, by };
    let later = |gpu, launch, after| Edit::Later { gpu, launch, after };
    for (edit, line) in [
        (
            moved(4, 7, -256),
            "launch 4 with the pointer in slot 7 moved by -256 bytes",
        ),
        (Edit::Leave { launch: 5 }, "launch 5 left out"),
        (later(1, 0, 2), "launch 0 of GPU 1 behind its launch 2"),
    ] {
        assert_eq!(edit.told(), line);
    }
}

/// **Pieces that share a copy lie where they are said to lie**, in one allocation, with no more
/// bytes between them than may be; no buffer takes more than it holds, and the pieces keep their
/// order.
#[test]
fn many_pieces_go_with_few_copies() {
    let allocs = [vec![(0, 100), (100, 100)], vec![(0, 1000)]];
    let on = |gpu: usize, at: u64, bytes: u64| Span { gpu, at, bytes };
    let pieces = [
        [
            on(0, 0, 8),
            on(0, 10, 8),
            on(0, 50, 8),
            on(0, 90, 10),
            on(0, 100, 10),
        ]
        .to_vec(),
        // After it one that lies before, one on another GPU, and one that the buffer has no room
        // for.
        [on(0, 20, 8), on(1, 30, 8), on(1, 38, 30), on(1, 70, 40)].to_vec(),
    ]
    .concat();
    for (most, near) in [(64, 0), (64, 4), (64, 1000), (40, 4), (1000, 1000)] {
        let all = rounds(&pieces, &allocs, most, near);
        let told: Vec<Span> = all
            .iter()
            .flat_map(|r| r.pieces.iter().map(|p| p.0))
            .collect();
        assert_eq!(told, pieces, "{most} {near}");
        for r in &all {
            let mut end = 0;
            for (c, off) in &r.copies {
                assert_eq!((c.gpu, *off), (r.gpu, end), "{r:?}");
                end += c.bytes;
                assert!(
                    allocs[c.gpu]
                        .iter()
                        .any(|a| a.0 <= c.at && c.end() <= a.0 + a.1),
                    "over a border: {c:?}"
                );
                let own: u64 = r
                    .pieces
                    .iter()
                    .filter(|p| p.0.at >= c.at && p.0.end() <= c.end())
                    .map(|p| p.0.bytes)
                    .sum();
                assert!(c.bytes <= own + near * r.pieces.len() as u64, "{r:?}");
            }
            assert!(end <= most, "{r:?}");
            for (p, off) in &r.pieces {
                let lies = |(c, o): &(Span, u64)| {
                    p.at >= c.at && p.end() <= c.end() && *off == o + (p.at - c.at)
                };
                assert!(r.copies.iter().any(lies), "{p:?} at {off} of {r:?}");
            }
        }
        let copies: usize = all.iter().map(|r| r.copies.len()).sum();
        assert!(
            near < 1000 || copies < pieces.len(),
            "{most} {near}: {copies} copies"
        );
    }
    assert_eq!(
        rounds(&pieces[..2], &allocs, 64, 2)
            .iter()
            .map(|r| r.copies.len())
            .sum::<usize>(),
        1
    );
    assert_eq!(
        rounds(&pieces[..2], &allocs, 64, 1)
            .iter()
            .map(|r| r.copies.len())
            .sum::<usize>(),
        2
    );
}

/// **A changed byte at the border of two joined pieces is seen, and in its own piece alone**; one
/// between them, which came with the copy, is in none.
#[test]
fn a_byte_at_the_border_of_two_joined_pieces_is_seen() {
    let (allocs, near) = (vec![vec![(0, 64)]], 4);
    let pieces = [(0, 8), (8, 8), (18, 6), (40, 8)].map(|(at, bytes)| Span { gpu: 0, at, bytes });
    let fetched = |memory: &[u8]| -> Vec<Vec<u8>> {
        let mut out = vec![];
        for r in rounds(&pieces, &allocs, 64, near) {
            let mut slot = [0xee; 64];
            for (c, off) in &r.copies {
                let (at, off, n) = (to_usize(c.at), to_usize(*off), to_usize(c.bytes));
                slot[off..off + n].copy_from_slice(&memory[at..at + n]);
            }
            out.extend(
                r.pieces
                    .iter()
                    .map(|(p, off)| slot[to_usize(*off)..to_usize(off + p.bytes)].to_vec()),
            );
        }
        out
    };
    assert_eq!(
        rounds(&pieces, &allocs, 64, near)[0].copies.len(),
        2,
        "the first three go together"
    );
    let memory: Vec<u8> = (0..64).collect();
    let was = fetched(&memory);
    for at in 0..64u64 {
        let mut now = memory.clone();
        now[to_usize(at)] ^= 0x80;
        let is = fetched(&now);
        let seen: Vec<usize> = (0..pieces.len()).filter(|k| was[*k] != is[*k]).collect();
        let own: Vec<usize> = (0..pieces.len())
            .filter(|k| pieces[*k].at <= at && at < pieces[*k].end())
            .collect();
        assert_eq!(seen, own, "byte {at}");
    }
}

/// An error word that a kernel reads and writes again has no reader. The host's read of it, a
/// second event of the same unit that only reads it, or a contract that names it has one.
#[test]
fn an_error_word_that_somebody_reads_is_none() {
    let adds = (vec![7], vec![7]);
    assert!(!read_for_more(&[], &[]));
    assert!(!read_for_more(&[(vec![], vec![7]), adds.clone()], &[]));
    assert!(
        read_for_more(&[(vec![7], vec![])], &[]),
        "the host's own read"
    );
    assert!(
        read_for_more(&[adds.clone(), (vec![7], vec![])], &[]),
        "a later event"
    );
    assert!(
        read_for_more(&[(vec![7, 8], vec![7])], &[]),
        "another number of the same bytes"
    );
    assert!(read_for_more(&[adds], &[7]), "an input or an index word");
}

/// A fact is at its edge where some point that its guards let through has nothing to spare: there
/// alone a kernel is asked for the last case. One whose last point is shut out is not.
#[test]
fn a_fact_with_something_to_spare_at_every_point_is_not_at_its_edge() {
    let line = |constant, by| LinearData {
        constant,
        terms: vec![(by, VarData::Dim(0))],
        stride_terms: vec![],
    };
    let of = |constant, by| AffineData {
        linear: line(constant, by),
        words: vec![],
    };
    let bounds = vec![LinearData {
        constant: 4,
        terms: vec![],
        stride_terms: vec![],
    }];
    let hold = |most, guards| AssertData::AllHold {
        rank: 1,
        bounds: bounds.clone(),
        guards,
        conclusion: of(most, -1),
    };
    let (none, args) = (
        ByteMemory::empty(),
        RealArgs {
            ints: vec![],
            base: vec![],
        },
    );
    let edge = |f: &AssertData| unit::at_its_edge(f, &none, &args);
    // Points 0 to 3, each at most 3, then at most 4; and at most 3 where the guard lets 0 to 2
    // through.
    assert_eq!(edge(&hold(3, vec![])), Some(true));
    assert_eq!(edge(&hold(4, vec![])), Some(false));
    assert_eq!(
        edge(&hold(2, vec![])),
        Some(false),
        "broken at the last point, so at no edge"
    );
    assert_eq!(edge(&hold(3, vec![of(2, -1)])), Some(false));
    // A bound on the caller's sizes alone is no question for a step; one that reads a table's word
    // stays one.
    let word = WordData {
        buffer: BufferIx(7),
        index: line(0, 1),
        kind: WordKindData::I32,
    };
    let read = AffineData {
        linear: line(4, 0),
        words: vec![(-1, word)],
    };
    let reads = |conclusion| AssertData::AllHold {
        rank: 1,
        bounds: bounds.clone(),
        guards: vec![],
        conclusion,
    };
    assert!(!unit::reads_a_word(&hold(3, vec![])));
    assert!(unit::reads_a_word(&reads(read.clone())));
    assert!(unit::reads_a_word(&hold(3, vec![read])), "in a guard");
    assert_eq!(
        unit::fact_text(&hold(3, vec![of(2, -1)])),
        "0 <= 3 + -1 * d0 under 1 guards"
    );
    let distinct = AssertData::Distinct {
        rank: 1,
        bounds: bounds.clone(),
        guards: vec![],
        value: of(0, 1),
    };
    assert_eq!(edge(&distinct), None, "it bounds no number");
}

/// The list by a sort of all of it alone, and each piece held against the last one.
fn joined_by_the_sort(mut xs: Vec<Span>) -> Vec<Span> {
    xs.retain(|x| x.bytes > 0);
    xs.sort_unstable();
    let mut out: Vec<Span> = vec![];
    for x in xs {
        match out.last_mut() {
            Some(l) if l.gpu == x.gpu && x.at <= l.end() => l.bytes = l.end().max(x.end()) - l.at,
            _ => out.push(x),
        }
    }
    out
}

/// Pieces that are joined before the sort give the list that the sort alone gives: pieces side by
/// side, apart, one in another, the same twice, empty ones, in order and not, on two GPUs.
#[test]
fn joining_before_the_sort_changes_no_list() {
    let same =
        |xs: Vec<Span>| assert_eq!(joined(xs.clone()), joined_by_the_sort(xs.clone()), "{xs:?}");
    same(vec![]);
    same(vec![span_between(3, 5)]);
    same(vec![
        span_between(3, 3),
        span_between(3, 5),
        span_between(5, 5),
    ]);
    for seed in seeds(4000) {
        let mut dice = Dice::of_seed(seed);
        let (n, most) = (dice.below(40), dice.of(&[6, 30, 400]));
        let mut last = span_between(0, 0);
        let piece = |dice: &mut Dice, last: Span| match dice.below(4) {
            0 => Span {
                gpu: to_usize(dice.below(2)),
                at: dice.below(most),
                bytes: dice.below(9),
            },
            1 => Span {
                at: last.end(),
                bytes: dice.below(9),
                ..last
            },
            2 => Span {
                at: last.at + dice.below(last.bytes + 1),
                bytes: dice.below(9),
                ..last
            },
            _ => last,
        };
        let xs: Vec<Span> = (0..n)
            .map(|_| {
                last = piece(&mut dice, last);
                last
            })
            .collect();
        same(xs);
    }
    // The runs of codes of a weight in blocks, and the scale of each run's block, as they come for
    // two rows with the same weight.
    let runs = (0..64u64).flat_map(|row| {
        (0..16u64).map(move |b| span_between(row * 2048 + b * 128, row * 2048 + (b + 1) * 128))
    });
    let scales = (0..64u64).flat_map(|row| {
        (0..16u64).map(move |b| {
            span_between(
                (1 << 20) + row / 8 * 64 + b * 4,
                (1 << 20) + row / 8 * 64 + b * 4 + 4,
            )
        })
    });
    let one: Vec<Span> = runs.chain(scales).collect();
    let two = [one.clone(), one].concat();
    assert_eq!(joined(two.clone()).len(), 2, "the codes and the scales");
    same(two);
}

/// **However many threads look at some pieces, each byte of them is looked at once**: what is said
/// of a piece's blocks comes in their order, with the place of each, and a piece without a byte has
/// none. The first word against a block, and a block that cannot be read, end it.
#[test]
fn each_block_of_each_piece_is_looked_at_once() {
    let memory: Vec<u8> = (0..4 * BLOCK as u64 + 50)
        .map(|x| (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8)
        .collect();
    let read = |at: usize, to: &mut [u8]| {
        to.copy_from_slice(&memory[at..at + to.len()]);
        Ok(())
    };
    let pieces = [
        (3, 0),
        (0, 1),
        (7, BLOCK - 1),
        (5, BLOCK),
        (9, BLOCK + 1),
        (50, 4 * BLOCK),
    ];
    let whole = |piece: usize, from: usize, block: &[u8]| Ok((piece, from, block.to_vec()));
    for threads in [1, 2, 3, 16] {
        let said = blocks_in(&pieces, threads, &read, &whole).unwrap();
        assert_eq!(said.len(), pieces.len());
        for (k, ((at, n), blocks)) in pieces.iter().zip(said).enumerate() {
            assert_eq!(blocks.len(), n.div_ceil(BLOCK), "{threads} threads");
            let mut from = 0;
            for (piece, place, block) in blocks {
                assert_eq!((piece, place), (k, from));
                assert!(block == memory[at + from..at + from + block.len()]);
                from += block.len();
            }
            assert_eq!(from, *n);
        }
        let not = |piece: usize, from: usize, _: &[u8]| match (piece, from / BLOCK) {
            (5, 3) => Err("not that one".to_string()),
            _ => Ok(()),
        };
        let said = blocks_in(&pieces, threads, &read, &not);
        assert_eq!(said, Err("not that one".into()));
        let none = |_: usize, _: &mut [u8]| Err("no such byte".to_string());
        let said = blocks_in(&pieces, threads, &none, &|_, _, _| Ok(()));
        assert_eq!(said, Err("no such byte".into()));
    }
    let nothing = blocks_in(&[], 4, &read, &|_, _, _| Ok(()));
    assert_eq!(nothing, Ok(vec![]));
}
