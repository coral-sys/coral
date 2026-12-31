//! An H100's sum of FP8 numbers: the codes that come back from a block, the sum by hand, the number
//! that the exact sum refused on a card, and what stays refused there.
use super::*;
use crate::judge::ops::relation;
use crate::judge::relation::{allowance, Relation};
use crate::judge::stored::Elem;
use crate::oracle::experts::PickProduct;

/// Numbers that look drawn, below `below`.
struct Drawn(u64);

impl Drawn {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % below
    }

    /// A block of codes, `full` of them not zero, and a scale of `f32`.
    fn block(&mut self, full: usize) -> (Vec<f64>, f64) {
        let mut codes = vec![0.0; BLOCK];
        for _ in 0..full {
            // No infinity and no NaN: e4m3 has 127 for the one, and no code for the other.
            let code = Elem::E4m3
                .get(&[(self.next(127) + 128 * self.next(2)) as u8], 0)
                .expect("a code");
            codes[self.next(BLOCK as u64) as usize] = code;
        }
        (
            codes,
            f64::from(f32::from_bits(0x3000_0000 + self.next(1 << 28) as u32)),
        )
    }
}

fn times(x: &[f64], by: f64) -> Vec<f64> {
    x.iter().map(|x| x * by).collect()
}

/// What the unit makes of a block of codes that are known.
/// [`super::summed`] of plain numbers.
fn summed(x: &[f64], w: &[f64], bits: i32) -> Option<f64> {
    super::summed(&blocks(x)?, &blocks(w)?, bits)
}

fn added(x: &[f64], w: &[f64]) -> f64 {
    let [x, w] = [x, w].map(|x| Codes {
        x: x.to_vec(),
        by: 1.0,
        small: [NORMAL; 2],
    });
    block(&x, &w, BITS).expect("the codes are known")
}

/// The sum from the codes and the scales themselves.
fn given(blocks: &[[(Vec<f64>, f64); 2]]) -> f64 {
    blocks.iter().fold(0.0, |sum, [(x, by_x), (w, by_w)]| {
        let row = added(x, w) as f32 * *by_x as f32;
        f64::from((sum + f64::from(row) * by_w) as f32)
    })
}

/// **The sum from the numbers is the sum from the codes and their scales, bit for bit**, over
/// blocks with many codes and with few. Where a block leaves two readings there is none: seen only
/// where few codes are not zero, never in a full block.
#[test]
fn the_codes_come_back_from_a_blocks_numbers() {
    let mut drawn = Drawn(7);
    let mut unsure = [0; 3];
    for (kind, full) in [BLOCK, 8, 2].into_iter().enumerate() {
        for _ in 0..300 {
            let blocks: Vec<_> = (0..4)
                .map(|_| [drawn.block(full), drawn.block(BLOCK)])
                .collect();
            let side = |s: usize| {
                blocks
                    .iter()
                    .flat_map(|b| times(&b[s].0, b[s].1))
                    .collect::<Vec<_>>()
            };
            match summed(&side(0), &side(1), BITS) {
                Some(sum) => assert_eq!(sum, given(&blocks)),
                None => unsure[kind] += 1,
            }
        }
    }
    assert!(
        unsure[0] == 0 && (1..100).contains(&unsure[1]) && unsure[2] > 0,
        "{unsure:?}"
    );
}

/// Which blocks say their codes: zeros alone do; codes that share an odd factor do not, since the
/// scale may have it; numbers with more than four digits are none.
#[test]
fn a_block_says_its_codes_or_none() {
    let of = |x: &[f64]| codes(&times(x, 0.3f32.into()));
    let back = of(&[448.0, -13.0, 0.0, 0.25]).expect("codes");
    assert_eq!(
        times(&back.x, back.by),
        times(&[448.0, -13.0, 0.0, 0.25], 0.3f32.into())
    );
    let off = exponent(back.x[0]) - 8;
    assert_eq!(exponent(back.x[1]) - off, 3);
    // 448 is the largest code there is, and a quarter is the smallest one after seven steps down:
    // so the smallest normal code lies between.
    assert_eq!(back.small, [-6 + off, 1 + off]);
    assert_eq!(
        of(&[448.0, 2f64.powi(-9)]).map(|c| c.small[1] - c.small[0]),
        Some(0),
        "both ends"
    );
    assert_eq!(
        of(&[480.0, 2f64.powi(-9)]),
        None,
        "15 times 32 is no code beside the smallest"
    );
    assert_eq!(
        codes(&[0.0; 4]),
        Some(Codes {
            x: vec![0.0; 4],
            by: 1.0,
            small: [NORMAL; 2]
        })
    );
    assert_eq!(
        codes(&[3.0, 6.0, -12.0]),
        None,
        "1, 2 and 4 times three are 3, 6 and 12 as well"
    );
    assert!(codes(&[3.0, 6.0, 7.0]).is_some());
    assert_eq!(codes(&[1.0, 17.0]), None, "five digits");
    assert_eq!(codes(&[1.0, f64::NAN]), None);
}

/// By hand, one group: beside `2^13` a product of 1 stays and one of 0.75 is cut. The next group
/// finds the sum.
#[test]
fn a_group_cuts_what_lies_13_bits_below_its_largest() {
    let mut x = vec![0.0; BLOCK];
    let mut w = vec![1.0; BLOCK];
    (x[0], w[0]) = (128.0, 64.0);
    x[1] = 1.0;
    x[2] = 0.75;
    x[40] = 0.75;
    assert_eq!(added(&x, &w), 8193.0);
    // A cut goes toward 0 on both sides.
    x[2] = -0.75;
    x[1] = -1.5;
    // 8,191 is under `2^13`: the next group cuts at a half, and of its 0.75 a half stays.
    assert_eq!(added(&x, &w), 8191.5);
    // The exponent of a product is its codes' added: 1.5 times 1.5 counts as 1, not as 2.
    let (x, w) = ([1.5, 2f64.powi(-13) * 1.5], [1.5, 1.0]);
    // The group keeps the small one down to `2^-13`, and the new sum, 2 and more, keeps `2^-12`.
    assert_eq!(added(&x, &w), 2.25);
    let (x, w) = ([1.5, 2f64.powi(-12) * 1.5], [1.5, 1.0]);
    assert_eq!(added(&x, &w), 2.25 + 2f64.powi(-12));
}

/// By hand, the new sum: of 8,192 twice and 1 it keeps 14 digits, 16,384, on both sides of 0, at
/// the end of a block too. A sum that comes out as 0 is 0.
#[test]
fn a_new_sum_keeps_14_digits() {
    let mut x = vec![0.0; BLOCK];
    let mut w = vec![1.0; BLOCK];
    let last = BLOCK - GROUP;
    (x[last], w[last], x[last + 1], w[last + 1], x[last + 2]) = (128.0, 64.0, 128.0, 64.0, 1.0);
    assert_eq!(added(&x, &w), 16384.0);
    x[last + 2] = 3.0;
    assert_eq!(added(&x, &w), 16386.0);
    assert_eq!(added(&times(&x, -1.0), &w), -16386.0);
    (x[last + 1], x[last + 2]) = (-128.0, 0.0);
    assert_eq!(added(&x, &w), 0.0);
}

/// **A unit that leaves the new sum whole is refused.** One block's last group is 8,192 twice, a 1
/// and eight times 0.75, the next block takes 16,384 away: exactly 7. The unit loses the eight
/// small ones, and at the block's end the 1 as well: 0. Without that last cut 1 stays, which is
/// near neither.
#[test]
fn a_unit_without_its_last_cut_is_refused() {
    let least = 2f64.powi(LEAST);
    let mut x = vec![0.0; 2 * BLOCK];
    let mut w = vec![0.0; 2 * BLOCK];
    let last = BLOCK - GROUP;
    for (at, a, b) in [(last, 128.0, 64.0), (BLOCK, -128.0, 64.0)] {
        (x[at], w[at], x[at + 1], w[at + 1]) = (a, b, a, b);
    }
    (x[last + 2], w[last + 2]) = (1.0, 1.0);
    x[last + 3..last + 11].fill(0.75);
    w[last + 3..last + 11].fill(1.0);
    // Beside a 0 the smallest code adds nothing, and says of each block which codes are small.
    for at in [0, BLOCK + GROUP] {
        (x[at], w[at + 1]) = (least, least);
    }
    let op = Op::Matmul {
        places: 1,
        out: 1,
        inner: 2 * BLOCK,
    };
    let Ok(Relation::Within { class, .. }) = relation(&op, Elem::Bf16) else {
        panic!("a rounded operator")
    };
    let exact: f64 = x.iter().zip(&w).map(|(x, w)| x * w).sum();
    assert_eq!((exact, by_unit(&x, &w)), (7.0, Some(0.0)));
    let allowed = allowance(class, Elem::Bf16, exact, exact);
    let right = |got: f64| {
        let asked = RefusedNumber {
            element: 0,
            got,
            exact,
            allowed,
        };
        (got - exact).abs() <= allowed
            || asked
                .by_unit(&op, &|i| [&x[..], &w[..]].get(i).copied())
                .is_some()
    };
    assert!(right(7.0) && right(0.0), "the exact sum and the card's");
    assert!(
        !right(1.0),
        "the sum of a unit without the last cut, allowed {allowed}"
    );
}

/// **A small code counts as the smallest normal one, a 0 does not count**: beside `2^-9 * 448`,
/// whose exponent is taken for 2 and not for -1, `2^-12` is cut; beside `0 * 448` it stays. The
/// same from numbers: known where the block has the largest and the smallest code, and no sum where
/// it leaves open which codes are small.
#[test]
fn a_small_code_counts_as_the_smallest_normal_one() {
    let least = 2f64.powi(LEAST);
    let mut x = vec![0.0; BLOCK];
    let mut w = vec![0.0; BLOCK];
    (x[0], w[0]) = (least, 448.0);
    (x[1], w[1]) = (2f64.powi(NORMAL), 2f64.powi(NORMAL));
    assert_eq!(added(&x, &w), 0.875);
    let scales = [0.3f32, 0.7].map(f64::from);
    let sum = |x: &[f64], w: &[f64]| summed(&times(x, scales[0]), &times(w, scales[1]), BITS);
    // Beside a 0 too: a code with 13 says the scale but for a power of two. Without it the scale's
    // own factor 5 would be open, and that alone would give no sum.
    x[43] = 13.0 * least;
    assert!(codes(&times(&x[..BLOCK], scales[0])).is_some_and(|x| x.small[0] < x.small[1]));
    assert_eq!(
        sum(&x, &w),
        None,
        "nothing says that the row's codes are small"
    );
    // Beside a 0 on the other side they add nothing, and say the power of two.
    (x[40], w[41]) = (448.0, least);
    let near = |sum: Option<f64>, want: f64| {
        sum.is_some_and(|sum| (sum / (scales[0] * scales[1] * want) - 1.0).abs() < 1e-6)
    };
    assert!(near(sum(&x, &w), 0.875), "{:?}", sum(&x, &w));
    x[0] = 0.0;
    x[42] = least;
    assert_eq!(added(&x, &w), 2f64.powi(-12));
    assert!(near(sum(&x, &w), 2f64.powi(-12)), "{:?}", sum(&x, &w));
}

/// The row and the weights of the number that a card's run was refused for: 32 rows, item 14, the
/// third pick's last value of `up`. As numbers.
fn red() -> [Vec<f64>; 2] {
    let file = include_bytes!("../../testdata/fp8_red.bin");
    [0, 1].map(|side| {
        let part = &file[side * (2048 + 64)..][..2048 + 64];
        let scales = Elem::F32.values(&part[2048..]);
        Elem::E4m3
            .values(&part[..2048])
            .chunks(BLOCK)
            .zip(scales)
            .flat_map(|(x, by)| times(x, by))
            .collect()
    })
}

/// The product of one row with one row of weights, `sums` as its operator has them, and what it
/// allows at that row's largest result.
fn product() -> (Op, f64) {
    let words = PickProduct {
        experts: 1,
        inner: 2048,
        out: 1,
        own: false,
        from: 0,
    };
    let op = Op::ExpertProduct {
        words,
        chosen: 1,
        count: 1,
        parts: 1,
    };
    let Ok(Relation::Within { class, .. }) = relation(&op, Elem::Bf16) else {
        panic!("a rounded operator")
    };
    // The judge said that bf16 allows 0.01722313085283999 there, one unit and a 256th of the row's
    // largest result.
    let allowed = allowance(
        class,
        Elem::Bf16,
        0.873_117_115_139_113,
        256.0 * (0.017_223_130_852_839_99 - 2f64.powi(-8)),
    );
    (op, allowed)
}

/// **The number that the exact sum refused on a card**, 0.890625 where 0.8731 is exact: it lies
/// within the same allowance of the unit's sum, at a ninth of it. Beside it what stays refused: 0,
/// the sum without its first or its last term, twice the sum, and a unit that cuts at 11 bits. What
/// the rule does not see: one that cuts at 12 or at 14.
#[test]
fn the_cards_number_is_right_by_the_units_sum() {
    let [x, w] = red();
    let (op, allowed) = product();
    let exact: f64 = x.iter().zip(&w).map(|(x, w)| x * w).sum();
    assert!((exact - 0.873_117_115_139_113).abs() < 1e-12, "{exact}");
    let one = [0.0];
    let args = |i: usize| [&x[..], &one[..], &w[..]].get(i).copied();
    let share = |got: f64| {
        let of = |sum: f64| (got - sum).abs() / allowed;
        [of(exact), of(by_unit(&x, &w).expect("a sum"))]
    };
    let right = |got: f64| {
        let [by_exact, by_unit] = share(got);
        let asked = RefusedNumber {
            element: 0,
            got,
            exact,
            allowed,
        };
        assert_eq!(asked.by_unit(&op, &args).is_some(), by_unit <= 1.0);
        // The same number beside another exact result: these are not its terms.
        assert_eq!(
            RefusedNumber {
                exact: 1.001 * exact,
                ..asked
            }
            .by_unit(&op, &args),
            None
        );
        by_exact <= 1.0 || by_unit <= 1.0
    };
    let card = 0.890_625;
    let [by_exact, by_the_unit] = share(card);
    assert!(
        (by_exact - 1.0165).abs() < 1e-3 && (by_the_unit - 0.111).abs() < 1e-3,
        "{by_exact} {by_the_unit}"
    );
    let said = RefusedNumber {
        element: 0,
        got: card,
        exact,
        allowed,
    }
    .said(&op, by_unit(&x, &w).expect("a sum"));
    assert!(
        said.contains(&format!("{by_exact:.4} of its allowance")) && said.contains("0.890625"),
        "{said}"
    );
    assert!(right(card) && !right(0.0) && !right(-card) && !right(2.0 * card));
    assert!(!right(f64::NAN));
    // A kernel on this unit that leaves a term out: both ways to look at it are refused.
    for at in [0, 2047] {
        let mut short_by_one = x.clone();
        short_by_one[at] = 0.0;
        let wrong = by_unit(&short_by_one, &w).expect("a sum");
        assert!(
            !right(Elem::Bf16.round(wrong)),
            "without term {at}: {wrong}, {:?}",
            share(wrong)
        );
    }
    // Reckoned by another program before this one was written: 1.70, 0.34, 0.11 and 0.79 of the
    // allowance from the unit's sum.
    for (bits, want, passes) in [
        (11, 1.70, false),
        (12, 0.34, true),
        (13, 0.11, true),
        (14, 0.79, true),
    ] {
        let got = Elem::Bf16.round(summed(&x, &w, bits).expect("a sum"));
        assert!(
            (share(got)[1] - want).abs() < 0.02 && right(got) == passes,
            "{bits} bits: {:?}",
            share(got)
        );
    }
}

/// The terms of an element: a dense product's by row and column, the picked experts' by pick, for
/// the row that all picks read and for a row of each, over one item and over two.
#[test]
fn an_element_has_its_own_row_and_weights() {
    let row = |n: usize, from: f64| (0..n).map(|i| from + i as f64).collect::<Vec<_>>();
    let (x, w) = (row(4, 0.0), row(6, 10.0));
    fn asked<'a>(op: &Op, args: &[&'a [f64]], i: usize) -> Option<(&'a [f64], &'a [f64])> {
        terms(op, &|i| args.get(i).copied(), i)
    }
    let dense = Op::Matmul {
        places: 2,
        out: 3,
        inner: 2,
    };
    assert_eq!(asked(&dense, &[&x, &w], 4), Some((&x[2..], &w[2..4])));
    let of = |own| Op::ExpertProduct {
        words: PickProduct {
            experts: 3,
            inner: 2,
            out: 1,
            own,
            from: 0,
        },
        chosen: 2,
        count: 3,
        parts: 1,
    };
    let ids = [2.0, 0.0, 1.0, 1.0];
    assert_eq!(
        asked(&of(false), &[&x, &ids, &w], 0),
        Some((&x[..2], &w[4..]))
    );
    assert_eq!(
        asked(&of(false), &[&x, &ids, &w], 3),
        Some((&x[2..], &w[2..4]))
    );
    let each = row(8, 0.0);
    assert_eq!(
        asked(&of(true), &[&each, &ids, &w], 1),
        Some((&each[2..4], &w[..2]))
    );
    assert_eq!(
        asked(
            &Op::Add {
                length: 2,
                count: 2
            },
            &[&x, &w],
            0
        ),
        None
    );
}

/// **The guard**: the unit's sum is never further from the exact one than its cuts can lead, over
/// drawn blocks and blocks whose terms are all of one sign.
#[test]
fn the_sum_lies_within_what_cuts_can_lose() {
    let mut drawn = Drawn(11);
    for turn in 0..200 {
        let ((x, by_x), (mut w, by_w)) = (drawn.block(BLOCK), drawn.block(BLOCK));
        if turn % 2 == 0 {
            w.iter_mut()
                .zip(&x)
                .for_each(|(w, x)| *w = w.abs().copysign(*x));
        }
        let (x, w) = (times(&x, by_x), times(&w, by_w));
        assert!(by_unit(&x, &w).is_some());
        let exact: f64 = x.iter().zip(&w).map(|(x, w)| x * w).sum();
        assert!(
            (summed(&x, &w, BITS).expect("a sum") - exact).abs()
                <= lost(&blocks(&x).expect("codes"), &blocks(&w).expect("codes"))
        );
    }
}

/// What the judge of a whole unit says of the one output of a product of `x` with the rows of `w`,
/// whose numbers are `got`, by `rows`.
fn said_of(x: &[f64], w: &[f64], got: &[f64], rows: &CodedRows) -> crate::unit::OutputAnswer {
    use crate::unit::{judge_on, UnitInputs, UnitItem, UnitOutput};
    let words = [1, got.len() as u64, x.len() as u64, 0];
    let (op, format) = Op::from_attributes("coral/matmul", &words).expect("words");
    let node = OpNode {
        op,
        format,
        args: vec![OpArg::Input(0), OpArg::Input(1)],
    };
    let bytes: Vec<u8> = got.iter().flat_map(|x| Elem::Bf16.encode(*x)).collect();
    let item = UnitItem {
        number: 0,
        inputs: UnitInputs::of_tensors(&[x, w]),
        stored: vec![&bytes],
    };
    judge_on(
        &[node],
        &[UnitOutput {
            of: OpArg::Body(0),
            elem: Elem::Bf16,
        }],
        &[item],
        rows,
    )
    .expect("judged")
    .remove(0)
}

/// **The judge of a whole unit takes the card's number too**, 0.890625 where 0.8731 is exact, on
/// that card and for a port of codes alone; its worst number is told by the nearer sum. Beside it
/// in the row stands the largest result, which sets what is allowed, and one of the two numbers
/// that is right by neither sum refuses the row.
#[test]
fn a_units_judge_takes_the_cards_number_on_that_card_alone() {
    let [x, w] = red();
    let largest = (0..x.len())
        .max_by(|a, b| x[*a].abs().total_cmp(&x[*b].abs()))
        .expect("a number");
    let mut w = w;
    w.extend((0..x.len()).map(|i| {
        if i == largest {
            f64::from((3.409 / x[i]) as f32)
        } else {
            0.0
        }
    }));
    let of = |got: [f64; 2], rows: &CodedRows| said_of(&x, &w, &got, rows);
    let (card, h100) = ([0.890_625, 3.409], CodedRows::on("cuda:sm_90", [0]));
    let taken = of(card, &h100);
    let worst = taken.worst.expect("a number");
    assert!(taken.right() && worst.share < 1.0, "{taken:?}");
    for rows in [
        CodedRows::default(),
        CodedRows::on("cuda:sm_90", [1]),
        CodedRows::on("cuda:sm_100", [0]),
        CodedRows::on("hip:gfx90a", [0]),
        CodedRows::on("", [0]),
    ] {
        let said = of(card, &rows);
        assert!(
            !said.right() && said.worst.is_some_and(|w| w.element == 0 && w.share > 1.0),
            "{rows:?}: {said:?}"
        );
    }
    // A unit that cuts two bits earlier is refused at this number. One bit earlier or later is not
    // seen here, as the trust assumption says.
    for (bits, seen) in [(BITS - 2, true), (BITS - 1, false), (BITS + 1, false)] {
        let sum = summed(&x, &w[..x.len()], bits).expect("a sum");
        assert_eq!(!of([sum, 3.409], &h100).right(), seen, "{bits} bits: {sum}");
    }
    for wrong in [
        [0.0, 3.409],
        [-0.890_625, 3.409],
        [2.0 * 0.890_625, 3.409],
        [0.890_625, 3.0],
        [f64::NAN, 3.409],
    ] {
        assert!(!of(wrong, &h100).right(), "{wrong:?}");
    }
}

/// Two blocks of codes whose product is 9: one has 8,192, three times 1 and eight times 0.75, the
/// next takes the 8,192 away. The card loses the 0.75s and makes 3; a unit that cuts one bit
/// earlier loses the 1s too.
fn nine() -> [Vec<f64>; 2] {
    let least = 2f64.powi(LEAST);
    let (mut x, mut w) = (vec![0.0; 2 * BLOCK], vec![0.0; 2 * BLOCK]);
    let last = BLOCK - GROUP;
    (x[last], w[last], x[BLOCK], w[BLOCK]) = (128.0, 64.0, -128.0, 64.0);
    x[last + 1..last + 4].fill(1.0);
    x[last + 4..last + 12].fill(0.75);
    w[last + 1..last + 12].fill(1.0);
    for at in [0, BLOCK + GROUP] {
        (x[at], w[at + 1]) = (least, least);
    }
    [x, w]
}

/// **Where the cuts are all that is left, one bit earlier shows too**, which it does not at the
/// numbers of real kernels: of [`nine`] the card makes 3, and 0 is near neither sum.
#[test]
fn a_unit_that_cuts_one_bit_earlier_is_refused_where_large_terms_cancel() {
    let [x, w] = nine();
    let exact: f64 = x.iter().zip(&w).map(|(x, w)| x * w).sum();
    let by = |bits| summed(&x, &w, bits).expect("a sum");
    assert_eq!((exact, by(BITS), by(BITS - 1)), (9.0, 3.0, 0.0));
    let right = |got: f64, rows: &CodedRows| said_of(&x, &w, &[got], rows).right();
    let h100 = CodedRows::on("cuda:sm_90", [0]);
    assert!(right(by(BITS), &h100) && right(exact, &h100) && !right(by(BITS - 1), &h100));
    // Between the two sums nothing is right.
    assert!(!right(6.0, &h100) && !right(by(BITS), &CodedRows::default()));
}

/// **A fold whose products no output shows is asked as a whole once more, with each of them as the
/// card makes it.** Gate and up are both [`nine`], so the kernel stores `silu(3) 3` on the card and
/// `silu(9) 9` by exact sums. A mixture of the two is right by neither, nor is what lies between
/// them, nor the numbers of a unit that cuts one bit earlier. Off that card the exact way is the
/// only one.
#[test]
fn a_fold_is_right_by_the_exact_sums_or_by_the_cards_and_by_no_mixture() {
    use crate::fused::{KernelOutputs, StoredBytes, UnitOverInputs, UnitStep};
    use crate::unit::{judge_on, ByCard, UnitInputs, UnitItem, UnitOutput};
    let [x, w] = nine();
    let up: Vec<f64> = w.iter().map(|w| w / 2.0).collect();
    let step = |id: &str, words: &[u64], args: [OpArg; 2]| UnitStep {
        id: id.into(),
        words: words.to_vec(),
        args: args.to_vec(),
    };
    let product = [1, 1, 2 * BLOCK as u64, 0];
    let steps = [
        step("coral/matmul", &product, [OpArg::Input(0), OpArg::Input(1)]),
        step("coral/matmul", &product, [OpArg::Input(0), OpArg::Input(2)]),
        step(
            "coral/gated-silu",
            &[1, 0],
            [OpArg::Body(0), OpArg::Body(1)],
        ),
    ];
    let nodes: Vec<OpNode> = steps.iter().map(|s| s.node().expect("words")).collect();
    let outputs = [UnitOutput {
        of: OpArg::Body(2),
        elem: Elem::Bf16,
    }];
    let inputs = [UnitInputs::of_tensors(&[&x, &w, &up])];
    let silu = |gate: f64, up: f64| gate / (1.0 + (-gate).exp()) * up / 2.0;
    let said = |got: f64, rows: &CodedRows| {
        let bytes = Elem::Bf16.encode(got);
        let item = UnitItem {
            number: 0,
            inputs: inputs[0].clone(),
            stored: vec![&bytes],
        };
        let one = judge_on(&nodes, &outputs, &[item], rows)
            .expect("judged")
            .remove(0);
        // What is worked out once for all kernels says the same, asked twice.
        let once = UnitOverInputs::of(&steps, &outputs, &inputs)
            .expect("the unit")
            .on(rows.clone());
        let stored = [KernelOutputs(vec![StoredBytes(bytes.into())])];
        for _ in 0..2 {
            assert_eq!(
                once.judge(0, &stored).expect("judged"),
                std::slice::from_ref(&one)
            );
        }
        one
    };
    let h100 = CodedRows::on("cuda:sm_90", [0]);
    let (exact, card) = (said(silu(9.0, 9.0), &h100), said(silu(3.0, 3.0), &h100));
    assert!(
        exact.right() && exact.by_card == ByCard::default(),
        "{exact:?}"
    );
    assert!(
        card.right()
            && card.by_card
                == ByCard {
                    items: 1,
                    ..ByCard::default()
                },
        "{card:?}"
    );
    for wrong in [
        silu(3.0, 9.0),
        silu(9.0, 3.0),
        silu(6.0, 6.0),
        silu(0.0, 0.0),
        2.0 * silu(3.0, 3.0),
    ] {
        assert!(!said(wrong, &h100).right(), "{wrong}");
    }
    for rows in [
        CodedRows::default(),
        CodedRows::on("cuda:sm_90", [1]),
        CodedRows::on("hip:gfx90a", [0]),
    ] {
        assert!(
            said(silu(9.0, 9.0), &rows).right() && !said(silu(3.0, 3.0), &rows).right(),
            "{rows:?}"
        );
    }
}

/// **What is worked out once for all kernels hangs on none of them.** The codes of the row are
/// stored here, and the product of them is not. A kernel that stored other codes, for which the
/// card's sum is the exact one, is asked first; the right one behind it, whose number is right by
/// the card's sum alone, passes as if nobody had been asked before. The other order gives the same
/// answers.
#[test]
fn a_wrong_kernels_stored_codes_say_nothing_of_the_next_kernel() {
    use crate::fused::{KernelOutputs, StoredBytes, UnitOverInputs, UnitStep};
    use crate::unit::{UnitInputs, UnitOutput};
    let ([x, w], one) = (nine(), [1.0]);
    let step = |id: &str, words: &[u64], args: &[OpArg]| UnitStep {
        id: id.into(),
        words: words.to_vec(),
        args: args.to_vec(),
    };
    let wide = 2 * BLOCK as u64;
    // A power of two as the scale: the codes of these numbers are the numbers.
    let steps = [
        step(
            "coral/quant-fp8-e4m3",
            &[1, wide, BLOCK as u64, 1],
            &[OpArg::Input(0)],
        ),
        step(
            "coral/matmul",
            &[1, 1, wide, 0],
            &[OpArg::Body(0), OpArg::Input(1)],
        ),
        step(
            "coral/gated-silu",
            &[1, 0],
            &[OpArg::Body(1), OpArg::Input(2)],
        ),
    ];
    let outputs = [(0, Elem::Scaled), (2, Elem::Bf16)].map(|(j, elem)| UnitOutput {
        of: OpArg::Body(j),
        elem,
    });
    let inputs = [UnitInputs::of_tensors(&[&x, &w, &one])];
    let stored = |codes: &[f64], gate: f64| {
        let codes = codes.iter().flat_map(|x| Elem::Scaled.encode(*x)).collect();
        let silu = Elem::Bf16.encode(gate / (1.0 + (-gate).exp()));
        [KernelOutputs(vec![
            StoredBytes(codes),
            StoredBytes(silu.into()),
        ])]
    };
    let unit = || {
        UnitOverInputs::of(&steps, &outputs, &inputs)
            .expect("the unit")
            .on(CodedRows::on("cuda:sm_90", []))
    };
    let asked_of = |asked: &UnitOverInputs<'_>, of: &[KernelOutputs]| {
        asked
            .judge(0, of)
            .expect("judged")
            .iter()
            .all(crate::unit::OutputAnswer::right)
    };
    let without: Vec<f64> = x
        .iter()
        .map(|x| if *x == 0.75 { 0.0 } else { *x })
        .collect();
    // Other codes, and a number near neither sum; then the card's sum, the exact one, and what lies
    // between them.
    let mut kernels = [
        (&without, 5.0, false),
        (&x, 3.0, true),
        (&x, 9.0, true),
        (&x, 6.0, false),
    ];
    for _ in 0..2 {
        let asked = unit();
        for (codes, gate, right) in kernels {
            assert_eq!(asked_of(&asked, &stored(codes, gate)), right, "{gate}");
        }
        kernels.reverse();
    }
}

/// **A weight that is no codes has no sum of the card's**, though the row is codes on that card:
/// with one number of five digits in the first block the exact sum alone counts, and the 3 that the
/// card makes of [`nine`] is refused.
#[test]
fn a_weight_that_is_no_codes_is_held_to_the_exact_sum() {
    let [x, mut w] = nine();
    let h100 = CodedRows::on("cuda:sm_90", [0]);
    assert!(said_of(&x, &w, &[3.0], &h100).right());
    // Beside a 0 of the row, so that the exact sum stays 9.
    let beside = BLOCK - 1;
    assert_eq!((x[beside], w[beside]), (0.0, 0.0));
    w[beside] = 17.0;
    assert_eq!(by_unit(&x, &w), None);
    assert!(said_of(&x, &w, &[9.0], &h100).right() && !said_of(&x, &w, &[3.0], &h100).right());
}

/// **What is kept is worked out from no kernel's bytes at all**: here two outputs beside the fold
/// hold a part of a port and its sum with another, which no product reads. A kernel that stored
/// nothing in the one and no numbers in the other is asked first; the right one behind it passes by
/// the card's sum, and says that no inner number lacks it.
#[test]
fn a_wrong_kernels_other_outputs_say_nothing_of_the_next_kernel() {
    use crate::fused::{KernelOutputs, StoredBytes, UnitOverInputs, UnitStep};
    use crate::unit::{ByCard, UnitInputs, UnitOutput};
    let ([x, w], one, two) = (nine(), [1.0], [1.0, 2.0]);
    let step = |id: &str, words: &[u64], args: [OpArg; 2]| UnitStep {
        id: id.into(),
        words: words.to_vec(),
        args: args[..if id == "coral/slice" { 1 } else { 2 }].to_vec(),
    };
    let steps = [
        step("coral/slice", &[1, 2, 0, 1], [OpArg::Input(3); 2]),
        step("coral/add", &[1, 2, 0], [OpArg::Body(0), OpArg::Input(2)]),
        step(
            "coral/matmul",
            &[1, 1, 2 * BLOCK as u64, 0],
            [OpArg::Input(0), OpArg::Input(1)],
        ),
        step(
            "coral/gated-silu",
            &[1, 0],
            [OpArg::Body(2), OpArg::Input(2)],
        ),
    ];
    let outputs = [0, 1, 3].map(|j| UnitOutput {
        of: OpArg::Body(j),
        elem: Elem::Bf16,
    });
    let inputs = [UnitInputs::of_tensors(&[&x, &w, &one, &two])];
    let stored = |of: [&[f64]; 3]| {
        let bytes = |x: &[f64]| StoredBytes(x.iter().flat_map(|x| Elem::Bf16.encode(*x)).collect());
        [KernelOutputs(of.map(bytes).to_vec())]
    };
    let silu = |gate: f64| gate / (1.0 + (-gate).exp());
    let rows = CodedRows::on("cuda:sm_90", [0]);
    let wrong_ones: [[&[f64]; 3]; 3] = [
        [&[], &[f64::NAN], &[5.0]],
        [&[1.0], &[f64::NAN], &[5.0]],
        [&[7.0], &[2.0], &[5.0]],
    ];
    for first in wrong_ones {
        let asked = UnitOverInputs::of(&steps, &outputs, &inputs)
            .expect("the unit")
            .on(rows.clone());
        let wrong = asked.judge(0, &stored(first));
        assert!(
            !wrong.is_ok_and(|of| of.iter().all(crate::unit::OutputAnswer::right)),
            "{first:?}"
        );
        let right = asked
            .judge(0, &stored([&[1.0], &[2.0], &[silu(3.0)]]))
            .expect("judged");
        assert!(
            right.iter().all(crate::unit::OutputAnswer::right),
            "behind {first:?}: {right:?}"
        );
        assert_eq!(
            right[0].by_card,
            ByCard {
                items: 1,
                ..ByCard::default()
            }
        );
    }
}
