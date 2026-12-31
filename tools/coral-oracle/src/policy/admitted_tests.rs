//! **What the judge admits, held beside the rules that it goes by.** A run's log names the digest
//! of its operators' rules, which are text ([`unit_text`]). How the judge reads them is code, and
//! code that admits more or less under the same text leaves the logs of before standing as if they
//! had been judged by today's.
//!
//! So each operator with a rule is asked over the same made numbers, how far a stored number may
//! lie from the right one on each side, and `admitted.txt` holds the answer beside the digest of
//! the operator's rules. An answer that moved under rules that did not is red until the operator's
//! text says what changed. The judge is asked for its verdict, not for the sizes that it goes by,
//! and the answer is a number of the stored format: other last bits of an exact value all but never
//! move one, only where a limit ends on such a number to the bit.
//!
//! **Not asked**, so that more may be admitted there and nothing here says it:
//! - an operator that is exact or a choice, the FP8 quantizer among them, whose room is a choice's
//!   ([`QUANT_SLACK`]);
//! - a step that no output holds, and a unit of several steps or outputs;
//! - a card's own sums of FP8 numbers ([`FP8_SUMS`]), and the squares of a gated delta rule over
//!   runs of rows ([`SQUARES`]);
//! - other words and formats than those of [`ASKED`], and a share that is too small to move a
//!   number of the format asked;
//! - an infinity, a number that is none, one behind a gap in what is admitted, and two numbers of a
//!   result that are off at once: one is moved at a time, from the right one on.
use super::*;
use crate::judge::stored::Elem;
use crate::oracle::cuts::CodedRows;
use crate::oracle::{one_tensor, par_map, Members, Op, OpArg, OpNode, Term};
use crate::unit::{judge_by, Exact, UnitInputs, UnitItem, UnitOutput};
use std::fmt;

/// What the judge admitted, an operator a line.
const HELD: &str = include_str!("admitted.txt");

/// **What an operand holds.**
#[derive(Clone, Debug)]
enum Operand {
    /// So many made numbers.
    N(usize),
    /// So many members of so many made numbers.
    Of(usize, usize),
    /// So many made whole numbers from 0 up: positions.
    Whole(usize),
    /// These numbers: experts.
    Is(&'static [f64]),
    /// From the first number so many whole ones, made in no order, the third says how many times:
    /// codes and scales of a byte, whose size no row changes.
    Bytes(u32, u32, usize),
}
use Operand::{Bytes, Is, Of, Whole, N};

/// **Each operator with a rule, at small words, and its operands.** One of a family with a formula
/// says its operands by that. More rows, words or operators are new lines of `admitted.txt`; they
/// move no line that is there, since the numbers go by the operator, its words and the row alone.
const ASKED: &[(&str, &[u64], &[Operand])] = &[
    ("coral/add", &[16, 2, 0], &[N(16), N(16)]),
    ("coral/affine", &[16, 2, 255, 255, 0], &[N(16)]),
    (
        "coral/attention",
        &[1, 4, 2, 8, 1, 0, 0, 0],
        &[N(32), Of(4, 16), Of(4, 16)],
    ),
    (
        "coral/attention-rows",
        &[1, 4, 4, 2, 8, 0],
        &[N(32), N(64), N(64)],
    ),
    (
        "coral/attention-scaled",
        &[1, 4, 2, 8, 2, 3, 0, 0, 5],
        &[N(32), Of(3, 16), Of(3, 16)],
    ),
    // A block and the one before, of four steps each.
    ("coral/block-entry", &[4, 1, 8, 0], &[Of(8, 16), Of(8, 16)]),
    ("coral/conv-step", &[16, 3, 0], &[N(48), N(16), N(64)]),
    ("coral/cut-gated-silu", &[16, 3, 2, 0], &[N(16), N(16)]),
    (
        "coral/expert-product",
        &[8, 2, 4, 16, 0, 0, 8, 1, 0],
        &[N(4), Is(&[5.0, 2.0]), N(512)],
    ),
    ("coral/expert-sum", &[2, 16, 0], &[N(2), N(32)]),
    (
        "coral/expert-weights",
        &[8, 2, 0, 1, 1, 2, 1],
        &[N(8), Is(&[5.0, 2.0])],
    ),
    (
        "coral/gated-delta",
        &[1, 2, 4, 4, 1, 1_000_000],
        &[N(32), N(16), N(2), N(2), N(2), N(2)],
    ),
    (
        "coral/gated-delta-read",
        &[2, 4, 4, 4, 1, 1_000_000, 0],
        &[N(64), N(32)],
    ),
    ("coral/gated-gelu-tanh", &[16, 0], &[N(16), N(16)]),
    // A gate that serves one value may move, one that serves several may not.
    ("coral/gated-sigmoid", &[16, 1, 0], &[N(16), N(16)]),
    ("coral/gated-sigmoid", &[4, 4, 0], &[N(4), N(16)]),
    ("coral/gated-silu", &[16, 0], &[N(16), N(16)]),
    ("coral/gelu-tanh", &[16, 0], &[N(16)]),
    // In 32 bits, where its share of the terms is several units; in 16 it is a small part of one.
    ("coral/hyper-in", &[4, 8, 1], &[N(32), N(4)]),
    // Four copies of eight numbers. The scales and offsets are made as other numbers are.
    (
        "coral/hyper-last",
        &[4, 8, 1, 1_000_000, 1, 1_000_000, 1],
        &[N(32), N(128), N(1), N(4)],
    ),
    (
        "coral/hyper-weights",
        &[4, 8, 20, 1, 1_000_000, 1, 1_000_000, 1],
        &[N(32), N(768), N(3), N(24)],
    ),
    (
        "coral/layer-norm",
        &[1, 16, 1, 1_000_000, 0],
        &[N(16), N(16), N(16)],
    ),
    // A word of the table, whose row is scaled: an auxiliary row is handed on bit for bit.
    (
        "coral/lookup-or-auxiliary",
        &[64, 16, 147, 2, 2, 0],
        &[Is(&[5.0]), N(1024), N(32)],
    ),
    ("coral/matmul", &[1, 16, 8, 0], &[N(8), N(128)]),
    ("coral/mean-rows", &[1, 4, 16, 0], &[N(64)]),
    (
        "coral/mla-attend-latent",
        &[1, 2, 4, 2, 6, 4, 3, 2, 0],
        &[N(8), N(4), N(96), Of(3, 6), Of(3, 2)],
    ),
    ("coral/rms-norm", &[1, 16, 1, 100_000, 0], &[N(16), N(16)]),
    (
        "coral/rms-norm",
        &[1, 2048, 1, 1_000_000, 0],
        &[N(2048), N(2048)],
    ),
    (
        "coral/rms-norm-plus-one",
        &[1, 16, 1, 1_000_000, 0],
        &[N(16), N(16)],
    ),
    ("coral/rms-scale", &[1, 16, 1, 100_000, 0], &[N(16)]),
    (
        "coral/rope-cos",
        &[1, 16, 10_000, 0, 0, 0, 0, 0, 0],
        &[Whole(1)],
    ),
    (
        "coral/rope-sin",
        &[1, 16, 500_000, 1, 8, 1, 4, 8192, 1],
        &[Whole(1)],
    ),
    ("coral/rotate", &[1, 2, 8, 0], &[N(16), N(8), N(8)]),
    ("coral/rotate-pairs", &[1, 2, 8, 0], &[N(16), N(4), N(4)]),
    ("coral/unrotate-pairs", &[2, 8, 0], &[N(16), N(4), N(4)]),
    // The checkpoint's form of the weights, and a card's.
    (
        "coral/rounded-experts",
        &[4, 2, 64, 64, 10, 1, 32, 33, 32, 1, 2, 0, 0, 117],
        &[
            N(64),
            Is(&[2.0, 1.0]),
            N(2),
            Bytes(0, 256, 8192),
            Bytes(120, 5, 512),
            Bytes(0, 256, 4096),
            Bytes(120, 5, 256),
        ],
    ),
    (
        "coral/rounded-experts-and-product",
        &[4, 2, 64, 64, 10, 1, 32, 33, 32, 1, 2, 0, 1, 117, 32],
        &[
            N(64),
            Is(&[2.0, 1.0]),
            N(2),
            Bytes(0, 256, 8192),
            Bytes(3, 5, 512),
            Bytes(0, 256, 4096),
            Bytes(3, 5, 256),
            N(32),
            N(2048),
        ],
    ),
    (
        "coral/routed-weights",
        &[16, 2, 3, 2, 1],
        &[N(16), Is(&[5.0, 2.0])],
    ),
    ("coral/scale", &[16, 147, 2, 0], &[N(16)]),
    ("coral/turn-cos", &[1, 16, 1], &[Whole(1), N(16)]),
    ("coral/turn-sin", &[1, 16, 1], &[Whole(1), N(16)]),
];

/// The most numbers of a result that are asked in one row.
const PLACES: usize = 16;

/// How the numbers of a row are made. Those of few sizes and both signs cancel in many sums
/// whatever the operator's layout, in full or to a small rest, and a small rest of large terms lies
/// where a gate's function bends.
#[derive(Clone, Copy, Debug)]
enum Made {
    Plain,
    Few,
    NearlyFew,
}

/// `n` numbers of 16 bits, `2^by` times as large as ordinary ones, that `seed` names.
fn made(how: Made, by: i32, seed: &str, n: usize) -> Vec<f64> {
    let first = sha256(seed.as_bytes());
    let first = u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7].map(|i| first[i]));
    let one = |i: usize| {
        let z = first.wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let z = z ^ (z >> 31);
        let few = [1.0, 1.5, 2.0][(z >> 8) as usize % 3] * if z & 1 == 0 { 1.0 } else { -1.0 };
        let x = match how {
            Made::Plain => ((z % 255) as f64 - 127.0) / 64.0,
            Made::Few => few,
            Made::NearlyFew => few * (1.0 + ((z >> 32) % 3) as f64 / 128.0),
        };
        Elem::Bf16.round(x * 2f64.powi(by))
    };
    (0..n).map(one).collect()
}

/// **The rows of an operator with so many operands**: each way of making numbers at five sizes, up
/// to far above any inside a served model, and each operand alone 64 times as large as the others.
fn rows(operands: usize) -> Vec<(Made, Vec<i32>)> {
    let alike = [Made::Plain, Made::Few, Made::NearlyFew].into_iter();
    let alike = alike.flat_map(|how| [-6, 0, 3, 10, 42].map(|by| (how, vec![by; operands])));
    let alone = (0..operands).map(|of| {
        (
            Made::NearlyFew,
            (0..operands).map(|i| if i == of { 6 } else { 0 }).collect(),
        )
    });
    alike.chain(alone).collect()
}

/// **What the judge admits of one operator at one choice of words**: a line of `admitted.txt`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Line {
    /// The operator and its words.
    of: String,
    /// The first half of the digest of its rules, which a log names whole.
    rules: String,
    /// The first half of the digest of what is admitted.
    admitted: String,
    /// How many numbers of the stored format that is, over all places.
    steps: u64,
}

impl fmt::Display for Line {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: rules {}, admitted {}, steps {}",
            self.of, self.rules, self.admitted, self.steps
        )
    }
}

impl Line {
    fn read(text: &str) -> Option<Line> {
        let (of, rest) = text.split_once(": rules ")?;
        let (rules, rest) = rest.split_once(", admitted ")?;
        let (admitted, steps) = rest.split_once(", steps ")?;
        let [of, rules, admitted] = [of, rules, admitted].map(str::to_string);
        Some(Line {
            of,
            rules,
            admitted,
            steps: steps.parse().ok()?,
        })
    }
}

fn half(digest: [u8; 32]) -> String {
    digest[..16].iter().map(|b| format!("{b:02x}")).collect()
}

/// The numbers of a format in order, by a whole number: 0 is zero, and one more is the next larger
/// one. `None` for one that is not finite.
fn numbered(elem: Elem, k: i64) -> Option<Vec<u8>> {
    let sign = 1i64 << (8 * elem.bytes() - 1);
    let bits = if k < 0 { sign - k } else { k };
    let bytes = bits.to_le_bytes()[..elem.bytes()].to_vec();
    (k.abs() < sign && elem.get(&bytes, 0).is_some_and(f64::is_finite)).then_some(bytes)
}

/// The whole number of the one nearest to `x`.
fn number_of(elem: Elem, x: f64) -> i64 {
    let sign = 1i64 << (8 * elem.bytes() - 1);
    let mut bits = [0; 8];
    bits[..elem.bytes()].copy_from_slice(&elem.encode(x));
    let bits = i64::from_le_bytes(bits);
    if bits >= sign {
        sign - bits
    } else {
        bits
    }
}

/// The farthest number that is `taken` from `k` on, upwards by `way` 1 and downwards by -1, where
/// all nearer ones are; the largest one of the format if all are.
fn farthest(elem: Elem, k: i64, way: i64, taken: &dyn Fn(&[u8]) -> bool) -> i64 {
    let taken = |n: i64| numbered(elem, k + way * n).is_some_and(|bytes| taken(&bytes));
    let mut beyond = 1;
    while taken(beyond) {
        beyond *= 2;
    }
    let mut last = beyond / 2;
    while beyond - last > 1 {
        let middle = last + (beyond - last) / 2;
        if taken(middle) {
            last = middle;
        } else {
            beyond = middle;
        }
    }
    k + way * last
}

fn members(of: &[Vec<f64>]) -> Members<'_> {
    match of {
        [one] => one_tensor(one),
        all => Members(
            all.iter()
                .map(|values| Term {
                    values,
                    bounds: &[],
                })
                .collect(),
        ),
    }
}

/// **What the judge of a whole unit admits of the operator `id` alone**, at the words `words`, and
/// in how many of its rows it was asked: a row whose numbers the operator has no result for is not.
fn admitted(id: &str, words: &[u64], operands: &[Operand]) -> (Line, [usize; 2]) {
    let (op, format) = Op::from_attributes(id, words).expect("the words");
    let elem = format.unwrap_or(Elem::F32);
    let of = [
        &[id.to_string()][..],
        &words.iter().map(u64::to_string).collect::<Vec<_>>(),
    ]
    .concat()
    .join(" ");
    let node = [OpNode {
        op,
        format,
        args: (0..operands.len()).map(OpArg::Input).collect(),
    }];
    let outputs = [UnitOutput {
        of: OpArg::Body(0),
        elem,
    }];
    let rows = rows(operands.len());
    let (mut text, mut steps, mut asked) = (String::new(), 0, 0);
    for (r, (how, by)) in rows.iter().enumerate() {
        let one = |(p, operand): (usize, &Operand)| match *operand {
            N(n) => vec![made(*how, by[p], &format!("{of} row {r} operand {p}"), n)],
            Of(members, n) => (0..members)
                .map(|m| made(*how, by[p], &format!("{of} row {r} operand {p} {m}"), n))
                .collect(),
            Whole(n) => {
                let x = made(*how, by[p], &format!("{of} row {r} operand {p}"), n);
                vec![x.into_iter().map(|x| (64.0 * x).abs().round()).collect()]
            }
            Is(x) => vec![x.to_vec()],
            Bytes(first, count, n) => {
                let one = |i: usize| {
                    let of = sha256(format!("{of} row {r} operand {p} number {i}").as_bytes());
                    let of = u32::from_le_bytes([of[0], of[1], of[2], of[3]]);
                    f64::from(first + of % count)
                };
                vec![(0..n).map(one).collect()]
            }
        };
        let held: Vec<Vec<Vec<f64>>> = operands.iter().enumerate().map(one).collect();
        let inputs = UnitInputs(held.iter().map(|x| members(x)).collect());
        let Ok(Some(exact)) = Exact::of(&node, std::slice::from_ref(&inputs)) else {
            continue;
        };
        let right = &exact.0[0].values[0].values;
        let takes = |stored: &[u8]| {
            let item = UnitItem {
                number: 0,
                inputs: inputs.clone(),
                stored: vec![stored],
            };
            judge_by(
                &node,
                &outputs,
                &[item],
                Some((&exact, 0)),
                &CodedRows::default(),
            )
            .is_ok_and(|of| of[0].right())
        };
        let stored = elem.stored(right);
        if !takes(&stored) {
            continue;
        }
        asked += 1;
        for at in (0..right.len()).step_by(right.len().div_ceil(PLACES)) {
            let with = |bytes: &[u8]| {
                let mut stored = stored.clone();
                stored[at * bytes.len()..][..bytes.len()].copy_from_slice(bytes);
                takes(&stored)
            };
            let k = number_of(elem, right[at]);
            let [low, high] = [-1, 1].map(|way| farthest(elem, k, way, &with));
            text += &format!("row {r} place {at}: {low} to {high}\n");
            steps += (high - low).unsigned_abs();
        }
    }
    let rules = half(unit_digest_of(&[(id, words)], false).expect("the rules of one operator"));
    (
        Line {
            of,
            rules,
            admitted: half(sha256(text.as_bytes())),
            steps,
        },
        [asked, rows.len()],
    )
}

/// **What is said of the lines `now` beside the text `held`**: nothing where each is held as it is.
fn compare_held_lines(held: &str, now: &[Line]) -> Vec<String> {
    let held: Vec<Line> = held
        .lines()
        .map(|l| Line::read(l).unwrap_or_else(|| panic!("no line: {l}")))
        .collect();
    let one = |now: &Line| {
        match held.iter().find(|line| line.of == now.of) {
        Some(line) if line == now => None,
        Some(line) if line.rules == now.rules => Some(format!(
            "{}: the judge admits other numbers than before ({} of them, {} before), and the rules of the operator say nothing of it: a log of before would count as one of today. Change the TEXT of \
            its rules so that it says what is admitted now (`unit_text`, as `EACH_WAY` does), or take the change back; do not write the new numbers into admitted.txt under the old rules",
            now.of, now.steps, line.steps
        )),
        Some(_) => Some(format!("{}: its rules changed. Its line in admitted.txt is now\n{now}", now.of)),
        None => Some(format!("{}: admitted.txt has no line of it. It is\n{now}", now.of)),
    }
    };
    let gone = held
        .iter()
        .filter(|line| now.iter().all(|now| now.of != line.of));
    let gone = gone.map(|line| {
        format!(
            "{}: admitted.txt has a line of it, and nobody asks it",
            line.of
        )
    });
    now.iter().filter_map(one).chain(gone).collect()
}

/// **Code that admits other numbers under the same rules is red**, by the operator's name. Every
/// operator with a rule is asked, at the sizes that have a line of their own too.
#[test]
fn no_operator_admits_other_numbers_under_the_same_rules() {
    let of_families = family::operators().filter_map(|row| {
        let sizes: Vec<usize> = row.words.iter().map(|w| *w as usize).collect();
        let ports = (places::of(row.entry.id)?.ports)(&sizes);
        Some((
            row.entry.id,
            row.words,
            ports.iter().map(|port| N(port.len)).collect(),
        ))
    });
    let all: Vec<(&str, &[u64], Vec<Operand>)> = ASKED
        .iter()
        .map(|(id, words, of)| (*id, *words, of.to_vec()))
        .chain(of_families)
        .collect();
    for id in RULES
        .iter()
        .map(|x| x.0)
        .chain(family::operators().map(|row| row.entry.id))
        .filter(|id| rule(id).is_some())
    {
        assert!(
            all.iter().any(|x| x.0 == id),
            "{id} has a rule, and nobody asks what it admits: ASKED lacks a line of it"
        );
    }
    for sized in SIZED {
        assert!(
            all.iter().any(|x| holds(sized, x.0, x.1)),
            "{} at {:?}: nobody asks its line",
            sized.0,
            sized.1
        );
    }
    let lines = par_map(all.len(), 1 << 20, &|i| {
        admitted(all[i].0, all[i].1, &all[i].2)
    });
    for (line, [asked, of]) in &lines {
        println!("{line}: asked in {asked} of {of} rows");
        assert!(*asked > 0, "{}: no row was asked", line.of);
    }
    let said = compare_held_lines(HELD, &lines.into_iter().map(|x| x.0).collect::<Vec<_>>());
    assert!(said.is_empty(), "{}", said.join("\n"));
}

/// The rule itself: the same answer, another one under the same rules, one under other rules, one
/// that is not held, and one that is held and not asked.
#[test]
fn an_answer_that_moved_is_told_by_what_else_did() {
    let line = |rules: &str, admitted: &str, steps| Line {
        of: "coral/some 8 0".into(),
        rules: rules.into(),
        admitted: admitted.into(),
        steps,
    };
    let held = line("aa", "bb", 7).to_string();
    let one = |now: Line| compare_held_lines(&held, &[now]).join("");
    assert_eq!(one(line("aa", "bb", 7)), "");
    let moved = one(line("aa", "cc", 9));
    assert!(
        moved.starts_with("coral/some 8 0: the judge admits other numbers")
            && moved.contains("Change the TEXT")
    );
    // The line that would make it green is not given.
    assert!(!moved.contains("rules aa") && !moved.contains("admitted cc"));
    assert!(one(line("dd", "bb", 7))
        .ends_with("is now\ncoral/some 8 0: rules dd, admitted bb, steps 7"));
    assert!(compare_held_lines("", &[line("aa", "bb", 7)])[0].contains("has no line of it"));
    assert!(compare_held_lines(&held, &[])[0].contains("nobody asks it"));
}

/// The search for the farthest number that is taken, against a count of all of them.
#[test]
fn the_farthest_number_taken_is_found() {
    for (x, down, up) in [
        (1.0, 0.01, 0.3),
        (-1.0, 0.3, 0.01),
        (0.0, 1e-3, 0.0),
        (0.25, 0.5, 0.5),
    ] {
        let elem = Elem::Bf16;
        let taken = |b: &[u8]| elem.get(b, 0).is_some_and(|y| x - down <= y && y <= x + up);
        let all: Vec<i64> = (-0x7f80..0x7f80)
            .filter(|k| numbered(elem, *k).is_some_and(|b| taken(&b)))
            .collect();
        let k = number_of(elem, x);
        let found = [-1, 1].map(|way| farthest(elem, k, way, &taken));
        assert_eq!(found, [all[0], all[all.len() - 1]], "{x}");
        assert!(numbered(elem, 0x7f80).is_none() && numbered(elem, 0x7f7f).is_some());
    }
    // Of 32 bits the next one is refused; and where all are taken it is the format's largest.
    let elem = Elem::F32;
    let taken = |b: &[u8]| {
        elem.get(b, 0)
            .is_some_and(|y| (1.0 - 0.3..=1.0 + 0.7).contains(&y))
    };
    for way in [-1, 1] {
        let far = farthest(elem, number_of(elem, 1.0), way, &taken);
        let [last, next] = [far, far + way].map(|k| taken(&numbered(elem, k).expect("a number")));
        assert!(last && !next, "{way}: {far}");
        assert_eq!(farthest(elem, 0, way, &|_| true), way * 0x7f7f_ffff);
    }
}
