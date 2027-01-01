//! The sampler against another one, written here from the operator's meaning with a sort, u64
//! products and f64: both draw by the same random numbers, so each token has to be the same. Of the
//! sampler here it is shown that its tokens come as often as the softmax after the cuts says, and
//! that its random numbers are the published ones.
//!
//! Where a cut or a race is closer than f32 decides surely, the row's token is not compared (NaN).
//! Each test says how many such rows it bears.
use super::super::{by_shared_rows, greedy_for_all};
use super::{check, numbers, rows};
use crate::cases::{builder, finish, given, shown, write_case};
use crate::ir::Element::{self, Bf16, F32, I32, I64, U32};
use crate::ir::{Module, Val};
use crate::why::EmitError;

/// The settings of a row, and its position.
#[derive(Clone, Copy)]
pub struct Asked {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub stream: u64,
    pub seeded: u32,
    pub position: i64,
}

pub const PLAIN: Asked = Asked {
    temperature: 1.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
    stream: 0x0123_4567_89AB_CDEF,
    seeded: 1,
    position: 0,
};

impl Asked {
    pub fn words(&self) -> [f64; 7] {
        [
            self.temperature.to_bits(),
            self.top_k as u32,
            self.top_p.to_bits(),
            self.min_p.to_bits(),
            self.stream as u32,
            (self.stream >> 32) as u32,
            self.seeded,
        ]
        .map(f64::from)
    }
}

/// Philox4x32-10 by its definition.
fn philox(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let (p, q) = (0xD251_1F53 * u64::from(c[0]), 0xCD9E_8D57 * u64::from(c[2]));
        c = [
            (q >> 32) as u32 ^ c[1] ^ k[0],
            q as u32,
            (p >> 32) as u32 ^ c[3] ^ k[1],
            p as u32,
        ];
        k = [
            k[0].wrapping_add(0x9E37_79B9),
            k[1].wrapping_add(0xBB67_AE85),
        ];
    }
    c
}

/// The answers of Random123's list (`kat_vectors`).
#[test]
fn the_random_numbers_are_the_published_ones() {
    let known = [
        (
            [0; 4],
            [0; 2],
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8],
        ),
        (
            [u32::MAX; 4],
            [u32::MAX; 2],
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd],
        ),
        (
            [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
            [0xa409_3822, 0x299f_31d0],
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1],
        ),
    ];
    for (counter, key, words) in known {
        assert_eq!(philox(counter, key), words);
    }
}

/// The tokens that the cuts leave with their weights, in the ranking's order; `None` where a cut is
/// too close to say.
fn cuts(logits: &[f64], asked: &Asked) -> Option<Vec<(usize, f64)>> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
    let largest = logits[order[0]];
    let weight = |t: usize| ((logits[t] - largest) / f64::from(asked.temperature)).exp();
    // An infinite min-p, or one that is no number, is read as 0.
    let least = f64::from(if asked.min_p.is_finite() {
        asked.min_p
    } else {
        0.0
    });
    let share = f64::from(asked.top_p);
    let close = |a: f64, b: f64| (a - b).abs() < 1e-4 * b && a != b;
    let mut left: Vec<(usize, f64)> = order.iter().map(|t| (*t, weight(*t))).collect();
    if left.iter().any(|(_, w)| close(*w, least)) {
        return None;
    }
    left.retain(|(_, w)| *w >= least);
    if asked.top_k > 0 {
        left.truncate(asked.top_k as usize);
    }
    if share < 1.0 {
        let total: f64 = left.iter().map(|(_, w)| w).sum();
        let mut before = 0.0;
        let mut keep = 0;
        for (_, w) in &left {
            if close(before, share * total) {
                return None;
            }
            keep += usize::from(before < share * total);
            before += w;
        }
        left.truncate(keep);
    }
    Some(left)
}

/// The token of a row, NaN where it is too close to say.
pub fn token(logits: &[f64], asked: &Asked) -> f64 {
    if logits.iter().any(|l| !l.is_finite()) {
        return -2.0;
    }
    let setting = |x: f32| if x.is_finite() { x } else { 0.0 };
    if setting(asked.temperature) <= 0.0 || asked.top_k == 1 {
        let first = |best, i: usize| if logits[i] > logits[best] { i } else { best };
        return (0..logits.len()).fold(0, first) as f64;
    }
    if setting(asked.top_p) <= 0.0 || setting(asked.min_p) > 1.0 {
        return -1.0;
    }
    let Some(left) = cuts(logits, asked) else {
        return f64::NAN;
    };
    let score = |(t, w): &(usize, f64)| {
        let counter = [
            *t as u32 / 4,
            asked.position as u32,
            (asked.position >> 32) as u32,
            asked.seeded,
        ];
        let words = philox(counter, [asked.stream as u32, (asked.stream >> 32) as u32]);
        let v = (f64::from(words[t % 4]) + 0.5) / 4_294_967_296.0;
        (w.ln() - (-(-v).ln_1p()).ln(), *t)
    };
    let mut scores: Vec<(f64, usize)> = left.iter().map(score).collect();
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    if scores.len() > 1 && scores[0].0 - scores[1].0 < 1e-4 {
        return f64::NAN;
    }
    scores[0].1 as f64
}

/// Case `name`: each row's token. At most `close` rows may be too close to say. Gives the tokens.
fn run(
    name: &str,
    e: Element,
    vocab: usize,
    logits: &[f64],
    asked: &[Asked],
    close: usize,
) -> Vec<f64> {
    let n = asked.len();
    let tokens: Vec<f64> = logits
        .chunks(vocab)
        .zip(asked)
        .map(|(l, a)| token(l, a))
        .collect();
    assert_eq!(tokens.len(), n, "{name}");
    let unsure = tokens.iter().filter(|t| t.is_nan()).count();
    assert!(
        unsure <= close,
        "{name}: {unsure} rows are too close to say"
    );
    let words: Vec<f64> = asked.iter().flat_map(Asked::words).collect();
    let positions: Vec<f64> = asked.iter().map(|a| a.position as f64).collect();
    let small = asked.iter().all(|a| a.position <= i64::from(i32::MAX));
    let given = [
        rows(e, n as u64, logits),
        rows(U32, n as u64, &words),
        rows(if small { I32 } else { I64 }, n as u64, &positions),
    ];
    let vocab = vocab as u64;
    check(
        &format!("sample-{name}"),
        "coral/sample",
        &[vocab],
        n as u64,
        &given,
        tokens.clone(),
        0.0,
    );
    tokens
}

/// One row of logits at 2,048 positions, for each kind of cut: how often each token comes, and that
/// no other does.
#[test]
fn tokens_come_as_often_as_the_softmax_after_the_cuts_says() {
    // 10 tokens, so that the last block of random words is not used up; two pairs of equal logits.
    let logits = [0.5, 2.0, -1.0, 1.5, 2.0, 0.0, 1.0, -3.0, 1.0, 0.25];
    let n = 2048;
    for (name, settings, left) in [
        ("softmax", PLAIN, 10),
        (
            "warm",
            Asked {
                temperature: 2.5,
                stream: 7,
                ..PLAIN
            },
            10,
        ),
        ("top-k", Asked { top_k: 4, ..PLAIN }, 4),
        // The weights before the fourth are 0.66 of all, those before the fifth 0.76.
        (
            "top-p",
            Asked {
                top_p: 0.7,
                seeded: 0,
                ..PLAIN
            },
            4,
        ),
        // e^-1 is 0.37.
        (
            "min-p",
            Asked {
                min_p: 0.3,
                ..PLAIN
            },
            5,
        ),
        (
            "all-cuts",
            Asked {
                temperature: 0.8,
                top_k: 5,
                top_p: 0.75,
                min_p: 0.1,
                ..PLAIN
            },
            3,
        ),
    ] {
        let asked: Vec<Asked> = (0..n)
            .map(|i| Asked {
                position: 100 + i,
                ..settings
            })
            .collect();
        let all: Vec<f64> = asked.iter().flat_map(|_| logits).collect();
        let tokens = run(&format!("draws-{name}"), Bf16, 10, &all, &asked, 4);
        let kept = cuts(&logits, &settings).expect("no cut is close");
        assert_eq!(kept.len(), left, "{name}: {kept:?}");
        let total: f64 = kept.iter().map(|(_, w)| w).sum();
        for t in 0..10 {
            let share = kept.iter().find(|k| k.0 == t).map_or(0.0, |k| k.1 / total);
            let came = tokens.iter().filter(|x| **x == t as f64).count() as f64 / n as f64;
            // Four standard deviations, and the rows that were too close to say.
            let room = 4.0 * (share * (1.0 - share) / n as f64).sqrt() + 4.0 / n as f64;
            let room = if share == 0.0 { 0.0 } else { room };
            assert!(
                (came - share).abs() <= room,
                "{name}: token {t} came {came}, its share is {share}"
            );
        }
    }
}

/// Greedy, drawn and refused rows beside each other, with settings that are no numbers.
#[test]
fn a_step_mixes_greedy_and_drawn_rows() {
    let logits = numbers(17, 70);
    let mut settings = vec![
        PLAIN,
        Asked {
            temperature: 0.0,
            ..PLAIN
        },
        Asked {
            temperature: -1.0,
            ..PLAIN
        },
        Asked {
            temperature: -0.0,
            top_p: 0.0,
            ..PLAIN
        },
        Asked {
            temperature: f32::INFINITY,
            ..PLAIN
        },
        Asked {
            temperature: f32::NAN,
            ..PLAIN
        },
        Asked {
            top_k: 1,
            min_p: 2.0,
            ..PLAIN
        },
        Asked {
            top_k: -5,
            temperature: 3.0,
            ..PLAIN
        },
        Asked {
            top_k: 17,
            temperature: 3.0,
            ..PLAIN
        },
        Asked {
            top_p: 0.0,
            ..PLAIN
        },
        Asked {
            top_p: -0.5,
            ..PLAIN
        },
        Asked {
            top_p: f32::NAN,
            ..PLAIN
        },
        Asked {
            min_p: 1.5,
            ..PLAIN
        },
        Asked {
            min_p: 1.0,
            temperature: 3.0,
            ..PLAIN
        },
        Asked {
            min_p: f32::INFINITY,
            temperature: 3.0,
            ..PLAIN
        },
        Asked {
            min_p: -1.0,
            temperature: 3.0,
            ..PLAIN
        },
        Asked {
            top_p: 7.0,
            temperature: 3.0,
            ..PLAIN
        },
        Asked {
            top_p: 1e-30,
            temperature: 3.0,
            ..PLAIN
        },
        Asked {
            temperature: 1e-30,
            ..PLAIN
        },
        Asked {
            temperature: 1e30,
            ..PLAIN
        },
        PLAIN,
        PLAIN,
        Asked {
            temperature: 0.0,
            ..PLAIN
        },
    ];
    for (i, s) in settings.iter_mut().enumerate() {
        s.position = 3 * i as i64;
    }
    let mut all: Vec<f64> = settings.iter().flat_map(|_| logits.clone()).collect();
    let n = settings.len();
    all[17 * (n - 3) + 4] = f64::INFINITY;
    all[17 * (n - 2) + 16] = f64::NEG_INFINITY;
    all[17 * (n - 1)] = f64::NAN;
    for (name, e) in [("bf16", Bf16), ("f32", F32)] {
        let tokens = run(&format!("mixed-{name}"), e, 17, &all, &settings, 0);
        let count = |x: f64| tokens.iter().filter(|t| **t == x).count();
        assert_eq!((count(-1.0), count(-2.0)), (4, 3), "{tokens:?}");
    }
}

/// Long rows with only 255 different logits, so each cut falls between equal ones, where the index
/// decides; long streams and positions.
#[test]
fn cuts_between_equal_logits_go_by_the_index() {
    let (vocab, n) = (1000, 48);
    let mut logits = numbers(vocab * n, 71);
    // Both zeros are one number.
    for l in logits.iter_mut().filter(|l| l.abs() < 0.1) {
        *l = -0.0;
    }
    let asked: Vec<Asked> = (0..n as i64)
        .map(|i| {
            let cut = |on: bool, a: f32, b: f32| if on { a } else { b };
            Asked {
                temperature: [0.7, 1.0, 4.0][i as usize % 3],
                top_k: [0, 2, 3, 50, 999, 5000][i as usize % 6],
                top_p: cut(i % 4 < 3, 0.05 + 0.02 * i as f32, 1.0),
                min_p: cut(i % 5 == 0, 0.02, 0.0),
                stream: 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1),
                seeded: i as u32 % 2,
                position: (i << 33) + 5 * i,
            }
        })
        .collect();
    for (name, e) in [("bf16", Bf16), ("f32", F32)] {
        run(&format!("ties-{name}"), e, vocab, &logits, &asked, 4);
    }
}

/// The tokens of `asked`'s rows from the parts of their logits that `chips` chips have.
fn shared(chips: u64, vocab: u64, asked: &[Asked]) -> Result<Module, EmitError> {
    let rows = asked.len() as u64;
    let mut b = builder(
        chips,
        &[
            given(Bf16, &[rows, vocab / chips], []),
            given(U32, &[rows, 7], []),
            given(I64, &[rows, 1], []),
        ],
    );
    let tokens = by_shared_rows(&mut b, &[vocab], rows, Val(0), [Val(1), Val(2)])?;
    Ok(finish(b, vec![tokens]))
}

/// Greedy, drawn and refused rows beside each other. Each chip has other logits, its part of the
/// words, and chooses for its own rows; every chip has every token.
#[test]
fn the_chips_share_the_rows_of_a_choice() {
    let vocab = 40;
    let kinds = [
        PLAIN,
        Asked {
            temperature: 0.0,
            ..PLAIN
        },
        Asked {
            temperature: 2.0,
            top_k: 5,
            ..PLAIN
        },
        Asked {
            temperature: 3.0,
            top_p: 0.7,
            ..PLAIN
        },
        Asked {
            top_p: 0.0,
            ..PLAIN
        },
        Asked {
            temperature: 4.0,
            min_p: 0.05,
            ..PLAIN
        },
        Asked { top_k: 1, ..PLAIN },
    ];
    let asked: Vec<Asked> = (0..16)
        .map(|i| Asked {
            stream: 1000 + i as u64,
            position: 7 * i as i64,
            ..kinds[i % 7]
        })
        .collect();
    let mut logits = numbers(asked.len() * vocab, 90);
    // The last row is no number somewhere.
    logits[(asked.len() - 1) * vocab + 3] = f64::NAN;
    let by_row = logits.chunks(vocab);
    let tokens: Vec<f64> = by_row.zip(&asked).map(|(l, a)| token(l, a)).collect();
    assert!(tokens.iter().all(|t| !t.is_nan()), "too close to say");
    let words: Vec<f64> = asked.iter().flat_map(Asked::words).collect();
    let positions: Vec<f64> = asked.iter().map(|a| a.position as f64).collect();
    for chips in [4, 8] {
        let module = shared(chips as u64, vocab as u64, &asked).expect("one text");
        let text = shown(&module);
        let count = |op: &str| text.matches(&format!("\"stablehlo.{op}\"")).count();
        // The logits are exchanged, the tokens put together, and the first chip's given to all.
        let joins = ["all_gather", "all_reduce", "all_to_all"].map(count);
        assert_eq!(joins, [1, 1, 1], "{chips} chips");
        let own = vocab / chips;
        let part = |chip: usize| -> Vec<f64> {
            let of_row = |l: &[f64]| l[chip * own..][..own].to_vec();
            logits.chunks(vocab).flat_map(of_row).collect()
        };
        write_case(
            &format!("sample-shared-{chips}"),
            &module,
            &[
                (0..chips).map(part).collect(),
                vec![words.clone(); chips],
                vec![positions.clone(); chips],
            ],
            &[vec![tokens.clone(); chips]],
            0.0,
        );
    }
}

/// Twelve rows have no eight parts, and 41 words are not eight times as many as a chip's.
#[test]
fn rows_that_the_chips_do_not_divide_are_refused() {
    for (rows, vocab) in [(12, 40), (16, 41)] {
        let why = shared(8, vocab, &vec![PLAIN; rows])
            .map(|_| ())
            .unwrap_err();
        assert!(
            matches!(why, EmitError::Shape { at: "sample", .. }),
            "{why:?}"
        );
    }
}

/// The token of a step in which nobody draws, from each chip's part of the logits: the sampler's by
/// its meaning, with no row on any chip. Equal largest logits stand on two chips, on one, and
/// everywhere; the largest is the first word and the last; a row with an infinity or no number is
/// broken, wherever that stands.
#[test]
fn a_greedy_token_is_found_on_the_parts() {
    let vocab = 16;
    let row = |at: &[usize], largest: f64| {
        let mut row: Vec<f64> = (0..vocab).map(|i| -1.0 - (i * 5 % 7) as f64).collect();
        at.iter().for_each(|i| row[*i] = largest);
        row
    };
    let rows_of = [
        row(&[13, 5], 2.0),
        row(&[7, 6], 0.5),
        vec![-3.0; vocab],
        row(&[0], 1.0),
        row(&[15], 1.0),
        row(&[11, 3, 14], -0.5),
        row(&[9], f64::INFINITY),
        row(&[2], f64::NAN),
        row(&[15], f64::NEG_INFINITY),
    ];
    let cold = Asked {
        temperature: 0.0,
        ..PLAIN
    };
    let tokens: Vec<f64> = rows_of.iter().map(|l| token(l, &cold)).collect();
    assert_eq!(
        tokens,
        [5.0, 6.0, 0.0, 0.0, 15.0, 3.0, -2.0, -2.0, -2.0],
        "by the operator's meaning"
    );
    for (chips, parts) in [(1, 1), (4, 1), (4, 4), (8, 8)] {
        for element in [Bf16, F32] {
            let own = vocab / parts;
            let shape = [rows_of.len() as u64, own as u64];
            let mut b = builder(chips as u64, &[given(element, &shape, [])]);
            let made = greedy_for_all(&mut b, Val(0), parts as u64, vocab as u64).expect("fits");
            let module = finish(b, vec![made]);
            let text = shown(&module);
            let name = format!("greedy-{chips}-{parts}-{element:?}").to_lowercase();
            let count = |op: &str| text.matches(&format!("\"stablehlo.{op}\"")).count();
            let joins = ["all_gather", "all_reduce", "all_to_all"].map(count);
            let want = [3 * usize::from(parts > 1), usize::from(chips > 1), 0];
            assert_eq!(joins, want, "{name}");
            let part = |chip: usize| -> Vec<f64> {
                let first = if parts == 1 { 0 } else { chip * own };
                rows_of
                    .iter()
                    .flat_map(|l| l[first..][..own].to_vec())
                    .collect()
            };
            write_case(
                &name,
                &module,
                &[(0..chips).map(part).collect()],
                &[vec![tokens.clone(); chips]],
                0.0,
            );
        }
    }
}

/// Logits that are no part of a row of so many words are refused, and so are no floats.
#[test]
fn a_greedy_choice_from_no_part_is_refused() {
    for (element, words) in [(Bf16, 3), (I32, 4)] {
        let mut b = builder(4, &[given(element, &[2, words], [])]);
        let why = greedy_for_all(&mut b, Val(0), 4, 16).unwrap_err();
        assert!(
            matches!(why, EmitError::Shape { at: "sample", .. }),
            "{why:?}"
        );
    }
}
