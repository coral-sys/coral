//! **Does the values' check of `qualify` have inputs for the units of a picture's encoder, for a
//! text's attention that sees a picture's places both ways, and for the entry of a block of
//! tokens?** Each unit is made here on host memory with the operators, words and ports of its
//! contract (`coral-kernel-contract-parts`, `picture.rs` and `attention.rs`), at smaller sizes. No
//! kernel runs: the check stores the right results in its place, so what is asked is whether each
//! listed mistake is refused by a row, and what stays open.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]
#![allow(clippy::cast_possible_truncation, reason = "a made number's bits")]

#[path = "graph_order/engine/coded.rs"]
#[allow(dead_code, reason = "codes with scales are tested in engine_coded.rs")]
mod coded;
#[path = "graph_order/engine/ranges.rs"]
#[allow(
    dead_code,
    reason = "the sorting of a unit's bytes is tested in engine_ranges.rs"
)]
mod ranges;
#[path = "graph_order/engine/values.rs"]
#[allow(dead_code, reason = "its parts are tested in engine_values.rs")]
mod values;

use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::OpArg;
use ranges::Span;
use std::time::Instant;
use values::{check, Out, Port, Shape, Stop, Unit, R};

const BF16: Elem = Elem::Bf16;
/// The first address.
const BASE: u64 = 0x1000;

/// Whether place `t` reads key `j` of the `keys` that it is given: what a stand-in for an
/// attention's kernel does right or wrong. A place is one of the step, or an item where each asks
/// one.
type Reads = fn(t: usize, j: usize, keys: usize) -> bool;

/// A unit on host memory, without a kernel or with a stand-in for an attention's.
struct Made {
    shape: Shape,
    bytes: Vec<u8>,
    kernel: Option<Reads>,
}

fn range(s: Span) -> std::ops::Range<usize> {
    let from = usize::try_from(s.at - BASE).expect("an address");
    from..from + usize::try_from(s.bytes).expect("a size")
}

impl Unit for Made {
    fn shape(&self) -> R<Shape> {
        Ok(self.shape.clone())
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        if let Some(reads) = self.kernel {
            self.attend(reads);
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        self.kernel.is_some()
    }
}

impl Made {
    fn new() -> Made {
        let (steps, ports, outputs) = (vec![], vec![], vec![]);
        // No number of it is of FP8, so nothing hangs on the card that adds.
        let shape = Shape {
            steps,
            ports,
            outputs,
            items: 1,
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        };
        Made {
            shape,
            bytes: vec![],
            kernel: None,
        }
    }

    /// The attention of the unit's one step over the keys that `reads` takes, in 32 bits, with one
    /// rounding at the end.
    fn attend(&mut self, reads: Reads) {
        (0..self.shape.items).for_each(|item| self.attend_at(item, reads));
    }

    fn attend_at(&mut self, item: usize, reads: Reads) {
        let words: Vec<usize> = self.shape.steps[0]
            .words
            .iter()
            .map(|w| *w as usize)
            .collect();
        let (n, heads, kv, dim) = (words[0], words[1], words[2], words[3]);
        let port = |p: usize| -> Vec<f32> {
            let bytes = self.shape.ports[p].places[item]
                .iter()
                .flat_map(|s| self.bytes[range(*s)].to_vec());
            BF16.values(&bytes.collect::<Vec<u8>>())
                .into_iter()
                .map(|x| x as f32)
                .collect()
        };
        let ([q, k, v], root) = (
            [port(0), port(1), port(2)],
            (*words.get(8).unwrap_or(&dim) as f32).sqrt(),
        );
        let keys = k.len() / (kv * dim);
        let mut out = Vec::with_capacity(2 * q.len());
        for (t, h) in (0..n).flat_map(|t| (0..heads).map(move |h| (t, h))) {
            let asks = (t * heads + h) * dim..(t * heads + h + 1) * dim;
            let of =
                |j: usize| (j * kv + h * kv / heads) * dim..(j * kv + h * kv / heads + 1) * dim;
            let score = |j: usize| {
                q[asks.clone()]
                    .iter()
                    .zip(&k[of(j)])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    / root
            };
            let read = (0..keys).filter(|j| reads(item + t, *j, keys));
            let scores: Vec<(usize, f32)> = read.map(|j| (j, score(j))).collect();
            let top = scores.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
            let (mut sum, mut all) = (vec![0f32; dim], 0f32);
            for (j, score) in scores {
                let weight = (score - top).exp();
                all += weight;
                sum.iter_mut()
                    .zip(&v[of(j)])
                    .for_each(|(s, v)| *s += weight * v);
            }
            sum.iter()
                .for_each(|s| out.extend(BF16.encode(f64::from(s / all))));
        }
        let to = range(self.shape.outputs[0].places[item][0]);
        self.bytes[to].copy_from_slice(&out);
    }

    /// `n` numbers of `elem`, small ones of either sign, or whole ones.
    fn numbers(&mut self, elem: Elem, n: usize) -> Span {
        let at = BASE + self.bytes.len() as u64;
        for i in 0..n {
            let x = (i * 37 % 251) as f64;
            self.bytes.extend(elem.encode(if elem.is_floating() {
                (x - 125.0) / 64.0
            } else {
                x
            }));
        }
        let of = Span {
            gpu: 0,
            at,
            bytes: self.bytes.len() as u64 - (at - BASE),
        };
        self.bytes.resize(self.bytes.len().next_multiple_of(256), 0);
        of
    }

    /// The next operator.
    fn step(mut self, id: &str, words: &[usize], args: &[OpArg]) -> Made {
        let words = words.iter().map(|w| *w as u64).collect();
        self.shape.steps.push(UnitStep {
            id: id.into(),
            words,
            args: args.to_vec(),
        });
        self
    }

    /// The next port, one item's.
    fn port(mut self, elem: Elem, n: usize) -> Made {
        let of = self.numbers(elem, n);
        self.shape.ports.push(Port {
            elem,
            shared: false,
            still: false,
            places: values::places::own(vec![vec![of]]),
            largest: None,
        });
        self
    }

    /// The next port, which all items share.
    fn weight(mut self, n: usize) -> Made {
        let of = self.numbers(BF16, n);
        self.shape.ports.push(Port {
            elem: BF16,
            shared: true,
            still: false,
            places: values::places::own(vec![vec![of]]),
            largest: None,
        });
        self
    }

    /// An output of `n` numbers that holds operator `j`'s result.
    fn out(mut self, j: usize, n: usize) -> Made {
        let of = self.numbers(BF16, n);
        self.shape.outputs.push(Out {
            of: OpArg::Body(j),
            elem: BF16,
            places: vec![vec![of]],
        });
        self
    }
}

fn input_arg(at: usize) -> OpArg {
    OpArg::Input(at)
}

fn body_arg(at: usize) -> OpArg {
    OpArg::Body(at)
}

/// The sizes: patches a side, their side, the numbers of a patch, the width, the wide width, a
/// head, the heads, the text's width.
struct Sizes {
    grid: usize,
    patch: usize,
    width: usize,
    wide: usize,
    head: usize,
    heads: usize,
    text: usize,
}

const SMALL: Sizes = Sizes {
    grid: 8,
    patch: 14,
    width: 144,
    wide: 538,
    head: 72,
    heads: 2,
    text: 672,
};
const TOWER: Sizes = Sizes {
    grid: 64,
    patch: 14,
    width: 1152,
    wide: 4304,
    head: 72,
    heads: 16,
    text: 5376,
};

/// The thirteen contracts of the encoder, in the order of a picture's step.
fn encoder(z: &Sizes) -> Vec<(&'static str, Made)> {
    let (places, numbers, width, wide) = (z.grid * z.grid, 3 * z.patch * z.patch, z.width, z.wide);
    let (pixels, rows, side) = (places * numbers, places * width, z.grid / 4);
    let bias =
        |m: Made, n: usize, at: OpArg| m.step("coral/repeat-slice", &[n, 0, n, places], &[at]);
    let add =
        |m: Made, n: usize, x: OpArg, y: OpArg| m.step("coral/add", &[places * n, 2, 0], &[x, y]);
    let norm = |m: Made, args: &[OpArg]| {
        m.step("coral/layer-norm", &[places, width, 1, 1_000_000, 0], args)
    };
    let product = |n: usize, k: usize| {
        let m = Made::new().port(BF16, places * k).weight(n * k);
        m.step(
            "coral/matmul",
            &[places, n, k, 0],
            &[input_arg(0), input_arg(1)],
        )
        .out(0, places * n)
    };
    let patches = Made::new()
        .port(Elem::U8, pixels)
        .step("coral/affine", &[pixels, 2, 255, 255, 0], &[input_arg(0)])
        .step(
            "coral/swap-axes",
            &[1, 3, z.grid, z.patch * z.grid * z.patch],
            &[body_arg(0)],
        )
        .step(
            "coral/swap-axes",
            &[z.grid, 3 * z.patch, z.grid, z.patch],
            &[body_arg(1)],
        )
        .out(2, pixels);
    let start = {
        let m = Made::new()
            .port(BF16, rows)
            .weight(width)
            .weight(rows)
            .weight(width)
            .weight(width);
        let m = add(
            add(
                bias(m, width, input_arg(1)),
                width,
                input_arg(0),
                body_arg(0),
            ),
            width,
            body_arg(1),
            input_arg(2),
        );
        norm(m, &[body_arg(2), input_arg(3), input_arg(4)])
            .out(2, rows)
            .out(3, rows)
    };
    let one_bias = add(
        bias(
            Made::new().port(BF16, rows).weight(width),
            width,
            input_arg(1),
        ),
        width,
        input_arg(0),
        body_arg(0),
    )
    .out(1, rows);
    let attention = Made::new()
        .port(BF16, rows)
        .port(BF16, rows)
        .port(BF16, rows)
        .step(
            "coral/attention",
            &[places, z.heads, z.heads, z.head, 0, 0, 0, 0],
            &[input_arg(0), input_arg(1), input_arg(2)],
        )
        .out(0, rows);
    let sum_and_norm = {
        let m = Made::new()
            .port(BF16, rows)
            .weight(width)
            .port(BF16, rows)
            .weight(width)
            .weight(width);
        let m = add(
            add(
                bias(m, width, input_arg(1)),
                width,
                input_arg(0),
                body_arg(0),
            ),
            width,
            input_arg(2),
            body_arg(1),
        );
        norm(m, &[body_arg(2), input_arg(3), input_arg(4)])
            .out(2, rows)
            .out(3, rows)
    };
    let bias_and_gelu = {
        let m = Made::new().port(BF16, places * wide).weight(wide);
        let m = add(bias(m, wide, input_arg(1)), wide, input_arg(0), body_arg(0));
        m.step("coral/gelu-tanh", &[places * wide, 0], &[body_arg(1)])
            .out(2, places * wide)
    };
    let mean = Made::new()
        .port(BF16, rows)
        .step(
            "coral/swap-axes",
            &[side, 4, side, 4 * width],
            &[input_arg(0)],
        )
        .step(
            "coral/mean-rows",
            &[side * side, 16, width, 0],
            &[body_arg(0)],
        )
        .out(1, side * side * width);
    let last_norm = Made::new()
        .port(BF16, side * side * width)
        .weight(width)
        .step(
            "coral/rms-norm-plus-one",
            &[side * side, width, 1, 1_000_000, 0],
            &[input_arg(0), input_arg(1)],
        )
        .out(0, side * side * width);
    let projector = Made::new()
        .port(BF16, side * side * width)
        .weight(width * z.text)
        .step("coral/swap-axes", &[1, width, z.text, 1], &[input_arg(1)])
        .step(
            "coral/matmul",
            &[side * side, z.text, width, 0],
            &[input_arg(0), body_arg(0)],
        )
        .out(1, side * side * z.text);
    vec![
        ("patches", patches),
        ("product-patches", product(width, numbers)),
        ("start-norm", start),
        ("product-o", product(width, width)),
        ("bias", one_bias),
        ("attention", attention),
        ("sum-norm", sum_and_norm),
        ("product-fc1", product(wide, width)),
        ("bias-gelu", bias_and_gelu),
        ("product-fc2", product(width, wide)),
        ("mean", mean),
        ("last-norm", last_norm),
        ("projector", projector),
    ]
}

/// **What two cards run that share a picture's rows**, beside the units of [`encoder`] at half as
/// many: the first product of each card's half, read from the patches of both; the attention of
/// half of the rows over all keys; the rows of both cards, joined on each; and the patches that one
/// card made, handed to both.
fn halves(z: &Sizes) -> Vec<(&'static str, Made)> {
    let (places, numbers, width) = (z.grid * z.grid, 3 * z.patch * z.patch, z.width);
    let (half, rows, own) = (places / 2, places * width, places / 2 * width);
    let product = |card: usize| {
        let m = Made::new()
            .port(BF16, places * numbers)
            .weight(width * numbers);
        let m = m.step(
            "coral/slice",
            &[1, places * numbers, card * half * numbers, half * numbers],
            &[input_arg(0)],
        );
        m.step(
            "coral/matmul",
            &[half, width, numbers, 0],
            &[body_arg(0), input_arg(1)],
        )
        .out(1, own)
    };
    let attention = Made::new()
        .port(BF16, own)
        .port(BF16, rows)
        .port(BF16, rows)
        .step(
            "coral/attention-rows",
            &[half, places, z.heads, z.heads, z.head, 0],
            &[input_arg(0), input_arg(1), input_arg(2)],
        )
        .out(0, own);
    let joined = Made::new()
        .port(BF16, own)
        .port(BF16, own)
        .step(
            "coral/concat",
            &[1, own, own],
            &[input_arg(0), input_arg(1)],
        )
        .out(0, rows);
    let handed = {
        let mut m = Made::new().port(BF16, places * numbers);
        let places = vec![vec![m.numbers(BF16, places * numbers)]];
        m.shape.outputs.push(Out {
            of: input_arg(0),
            elem: BF16,
            places,
        });
        m
    };
    vec![
        ("product-patches of the first card", product(0)),
        ("product-patches of the second card", product(1)),
        ("attention of half the rows", attention),
        ("the rows of both cards", joined),
        ("the patches of the first card", handed),
    ]
}

/// **A prompt's step whose rows see the places of one group both ways**: `asks` rows of a request
/// of `keys` places, of which those from `group.0` on, `group.1` of them, are one group. Row `t`
/// reads the places from its window's first (`window`; 0: all) to its group's last, or to its own.
fn grouped(keys: usize, asks: usize, group: (usize, usize), window: usize) -> Made {
    let (heads, kv, dim) = (4, 2, 32);
    let mut m = Made::new();
    let row = |m: &mut Made, n: usize| {
        (0..n)
            .map(|_| m.numbers(BF16, heads * dim))
            .collect::<Vec<_>>()
    };
    let q = row(&mut m, asks);
    let [k, v] = [0, 1].map(|_| {
        (0..keys)
            .map(|_| m.numbers(BF16, kv * dim))
            .collect::<Vec<_>>()
    });
    let out = row(&mut m, asks);
    let seen = |of: &[Span]| -> Vec<Vec<Span>> {
        let one = |ask: usize| {
            let t = keys - asks + ask;
            let last = if (group.0..group.0 + group.1).contains(&t) {
                group.0 + group.1 - 1
            } else {
                t
            };
            of[if window == 0 {
                0
            } else {
                (t + 1).saturating_sub(window)
            }..=last]
                .to_vec()
        };
        (0..asks).map(one).collect()
    };
    let port = |places| Port {
        elem: BF16,
        shared: false,
        still: false,
        places: values::places::own(places),
        largest: None,
    };
    let each = |of: &[Span]| of.iter().map(|s| vec![*s]).collect::<Vec<_>>();
    m.shape.ports = vec![port(each(&q)), port(seen(&k)), port(seen(&v))];
    m.shape.outputs = vec![Out {
        of: body_arg(0),
        elem: BF16,
        places: each(&out),
    }];
    (m.shape.items, m.shape.requests) = (asks, vec![0; asks]);
    m.step(
        "coral/attention-scaled",
        &[1, heads, kv, dim, 0, 0, 0, 0, 42],
        &[input_arg(0), input_arg(1), input_arg(2)],
    )
}

/// What the check says of each unit, printed; and the units of which it leaves a mistake unseen,
/// tells a fault, or has no answer.
fn asked(units: Vec<(&'static str, Made)>) -> Vec<String> {
    let mut bad = vec![];
    for (name, mut unit) in units {
        let (from, before) = (Instant::now(), unit.bytes.clone());
        match check(&mut unit) {
            Err(Stop::NotAsked(why)) => bad.push(format!("{name}: NOT ASKED: {why}")),
            Err(_) => bad.push(format!("{name}: broken off")),
            Ok(s) => {
                println!(
                    "UNIT {name}: compared {}, caught {}, {:.1?}",
                    s.compared,
                    s.caught.len(),
                    from.elapsed()
                );
                s.caught
                    .iter()
                    .for_each(|x| println!("  caught {}", x.chars().take(150).collect::<String>()));
                s.open.iter().for_each(|x| println!("  OPEN {x}"));
                s.left_out.iter().for_each(|x| println!("  left out {x}"));
                bad.extend(s.missed.iter().map(|x| format!("{name}: MISSED {x}")));
                bad.extend(s.faults.iter().map(|x| format!("{name}: FAULT {x}")));
                bad.extend(s.open.iter().map(|x| format!("{name}: OPEN {x}")));
                assert!(unit.bytes == before, "{name}: what was written goes back");
            }
        }
    }
    bad.iter().for_each(|x| println!("BAD {x}"));
    bad
}

#[test]
fn the_encoders_units_are_asked() {
    assert_eq!(asked(encoder(&SMALL)), Vec::<String>::new());
}

#[test]
fn the_units_of_two_cards_are_asked() {
    assert_eq!(asked(halves(&SMALL)), Vec::<String>::new());
}

#[test]
fn a_text_that_sees_a_picture_both_ways_is_asked() {
    // The group ends with the step, and a token stands behind it; the second text is longer than
    // the window.
    let units = vec![
        ("whole-chat", grouped(40, 12, (32, 7), 0)),
        ("window", grouped(70, 12, (62, 7), 24)),
    ];
    assert_eq!(asked(units), Vec::<String>::new());
}

/// **The entry of a block of tokens, as DeepSeek-V4 makes it** (`coral-kernel-contract-parts`,
/// `entries.rs`), of `steps` kept rows, before its numbers are rounded: the mean of the rows, its
/// norm, and the turn of its last numbers by the row of a table that the position names. The
/// position says where a kernel finds the block's rows, so it `stays` as the step has it, or a row
/// may set it.
fn entry(steps: usize, stays: bool) -> Made {
    const BLOCK: usize = 4;
    const WIDTH: usize = 96;
    const PAIRS: usize = 16;
    const TURNS: usize = 64;
    let mut m = Made::new();
    // Row by row the values lie before the gates.
    let kept: Vec<Span> = (0..2 * steps)
        .map(|_| m.numbers(Elem::F32, 2 * WIDTH))
        .collect();
    let of = |first: usize| kept.iter().skip(first).step_by(2).copied().collect();
    let position = m.numbers(Elem::I64, 1);
    let last = 2 * BLOCK as i64 - 1;
    m.bytes[range(position)].copy_from_slice(&last.to_le_bytes());
    let (weight, turns) = (
        m.numbers(BF16, WIDTH),
        m.numbers(Elem::F32, TURNS * 2 * PAIRS),
    );
    let port = |elem, shared, still, place| Port {
        elem,
        shared,
        still,
        places: values::places::own(vec![place]),
        largest: None,
    };
    m.shape.ports = vec![
        port(Elem::F32, false, false, of(0)),
        port(Elem::F32, false, false, of(1)),
        port(BF16, true, false, vec![weight]),
        Port {
            largest: Some(TURNS as u64 - 1),
            ..port(Elem::I64, false, stays, vec![position])
        },
        port(Elem::F32, true, false, vec![turns]),
    ];
    m.step(
        "coral/block-entry",
        &[BLOCK, 1, WIDTH, 0],
        &[input_arg(0), input_arg(1)],
    )
    .step(
        "coral/rms-norm",
        &[1, WIDTH, 1, 1_000_000, 0],
        &[body_arg(0), input_arg(2)],
    )
    .step(
        "coral/lookup-back",
        &[TURNS, 2 * PAIRS, BLOCK - 1],
        &[input_arg(3), input_arg(4)],
    )
    .step("coral/slice", &[1, 2 * PAIRS, 0, PAIRS], &[body_arg(2)])
    .step("coral/slice", &[1, 2 * PAIRS, PAIRS, PAIRS], &[body_arg(2)])
    .step(
        "coral/slice",
        &[1, WIDTH, 0, WIDTH - 2 * PAIRS],
        &[body_arg(1)],
    )
    .step(
        "coral/slice",
        &[1, WIDTH, WIDTH - 2 * PAIRS, 2 * PAIRS],
        &[body_arg(1)],
    )
    .step(
        "coral/rotate-pairs",
        &[1, 1, 2 * PAIRS, 0],
        &[body_arg(6), body_arg(3), body_arg(4)],
    )
    .out(5, WIDTH - 2 * PAIRS)
    .out(7, 2 * PAIRS)
}

/// **Each step of an entry is a member of its list, and a position that stays takes no row away**:
/// over a full window each listed mistake is caught, and open is the table's lookup alone. A
/// request's first block has no block before it, which is a mistake that no row of it can show; and
/// the rows of the operators behind the mean are made for a full window, so it shows no small
/// number of the norm.
#[test]
fn a_blocks_entry_is_asked() {
    let of = |steps, stays| {
        let said = check(&mut entry(steps, stays)).unwrap_or_else(|_| panic!("asked"));
        assert!(
            said.compared > 0 && said.faults.is_empty(),
            "{:?}",
            said.faults
        );
        said
    };
    for stays in [true, false] {
        let said = of(8, stays);
        assert_eq!(said.missed, Vec::<String>::new(), "stays: {stays}");
        let other = said
            .open
            .iter()
            .filter(|x| !x.contains("coral/lookup-back") && !x.contains("the lookup 2"));
        assert_eq!(other.collect::<Vec<_>>(), Vec::<&String>::new());
        let kept = said.open.iter().any(|x| x.contains("keeps its number"));
        assert_eq!(kept, stays, "{:?}", said.open);
    }
    let first = of(4, true);
    let missed = ["block-before-left-out", "no-epsilon"];
    assert!(
        first.missed.len() == 2
            && missed
                .iter()
                .all(|m| first.missed.iter().any(|x| x.contains(m))),
        "{:?}",
        first.missed
    );
    assert!(first.caught.iter().any(|x| x.contains("of-4-steps")));
}

/// **A kernel that reads each group one row short is told**: its rows never see the group's last
/// place, but for the group's last row, which leaves nothing out. So no mistake that every row
/// makes stands for it. Rows 4 to 10 of both steps are the group.
#[test]
fn a_group_read_one_row_short_is_told() {
    let units = [
        ("whole chat", (40, 12, (32, 7), 0)),
        ("window", (70, 12, (62, 7), 24)),
    ];
    for (what, (keys, asks, group, window)) in units {
        let said = |reads: Reads| {
            let mut unit = grouped(keys, asks, group, window);
            unit.kernel = Some(reads);
            check(&mut unit).unwrap_or_else(|_| panic!("asked"))
        };
        let right = said(|_, _, _| true);
        assert!(
            right.faults.is_empty() && right.missed.is_empty() && right.open.is_empty(),
            "{what}: {right:#?}"
        );
        // And each run over a group asks it as a listed mistake, of the numbers alone.
        let listed = |said: &values::Said| {
            said.caught
                .iter()
                .any(|x| x.contains("groups-last-place-left-out"))
        };
        assert!(listed(&right), "{what}: {:?}", right.caught);
        let short = said(|t, j, keys| !((4..10).contains(&t) && j + 1 == keys));
        short.faults.iter().for_each(|f| println!("{what}: {f}"));
        assert!(
            short.faults.iter().any(|f| f.contains("spread")),
            "{what}: {:?}",
            short.faults
        );
    }
}

/// **Where a window ends, read off the addresses of its places** (`values::places_after`): the
/// windows of a text's rows end one place apart; those of a group's rows end together, and the row
/// before a group ends as many places before them as the group has. Places that lie one after
/// another in memory are one run of bytes.
#[test]
fn a_window_ends_where_its_memory_does() {
    // Pages of 4 places of 8 bytes, the second one far away, and the places that a row sees.
    let at = |place: u64| Span {
        gpu: 0,
        at: BASE + [0, 512, 256][(place / 4) as usize] + place % 4 * 8,
        bytes: 8,
    };
    let sees = |places: std::ops::Range<u64>| {
        let mut runs: Vec<Span> = vec![];
        for s in places.map(at) {
            match runs.last_mut() {
                Some(last) if last.end() == s.at => last.bytes += s.bytes,
                _ => runs.push(s),
            }
        }
        runs
    };
    let after = |own: std::ops::Range<u64>, later: std::ops::Range<u64>| {
        values::places_after(8, &sees(own), &sees(later))
    };
    for own in 1..12 {
        assert_eq!(after(0..own, 0..own + 1), Some(1), "row {own} of a text");
        assert_eq!(
            after(
                own.saturating_sub(3)..own,
                (own + 1).saturating_sub(3)..own + 1
            ),
            Some(1),
            "behind a window"
        );
    }
    assert_eq!(
        [after(0..9, 0..9), after(2..9, 3..9)],
        [Some(0); 2],
        "two rows of a group"
    );
    assert_eq!(
        after(0..3, 0..10),
        Some(7),
        "the row before a group of seven"
    );
    assert_eq!(after(2..3, 3..4), None, "windows of one place");
    let elsewhere: Vec<Span> = sees(0..3)
        .into_iter()
        .map(|s| Span { gpu: 1, ..s })
        .collect();
    assert_eq!(
        values::places_after(8, &elsewhere, &sees(0..4)),
        None,
        "another GPU's memory"
    );
}

/// **A right attention over a whole picture passes, and one that looks backwards only, or never at
/// the last tile of keys, is told by a row's name.** The stand-ins compute, so nothing here is the
/// oracle against itself.
#[test]
fn a_picture_that_is_not_seen_whole_is_told() {
    let said = |reads: Reads| {
        let (_, mut unit) = encoder(&SMALL)
            .into_iter()
            .find(|u| u.0 == "attention")
            .expect("the attention");
        unit.kernel = Some(reads);
        check(&mut unit).unwrap_or_else(|_| panic!("asked"))
    };
    let right = said(|_, _, _| true);
    assert!(
        right.faults.is_empty() && right.missed.is_empty() && right.open.is_empty(),
        "{right:#?}"
    );
    let backwards = said(|t, j, _| j <= t);
    let last_tile = said(|_, j, places| j < places - 32);
    for (what, wrong) in [("backwards", backwards), ("the last tile", last_tile)] {
        wrong.faults.iter().for_each(|f| println!("{what}: {f}"));
        for row in ["leaning", "each-key-looked-at"] {
            assert!(
                wrong.faults.iter().any(|f| f.contains(row)),
                "{what} is not told by {row}"
            );
        }
    }
}

/// The encoder at its own sizes: how long the check takes, and whether a row fails by the size
/// alone.
#[test]
#[ignore = "minutes and some 20 GB, for a release build: by hand before a run that counts"]
fn the_encoders_units_are_asked_at_their_own_sizes() {
    let only = std::env::var("ONLY").unwrap_or_default();
    let all = encoder(&TOWER).into_iter().chain(halves(&TOWER));
    let units = all.filter(|(name, _)| only.is_empty() || only.split(',').any(|x| x == *name));
    assert_eq!(asked(units.collect()), Vec::<String>::new());
}
