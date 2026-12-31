//! The quantizer's exact result and its judge: one case by hand, the four mistakes refused in it,
//! right kernels accepted, and the inputs on which a wrong group size cannot be seen.
use super::*;
use crate::judge::stored::{e4m3_bits, e4m3_val};

/// One row of four, `3, 1, 448, 7`.
const HAND: [f64; 4] = [3.0, 1.0, 448.0, 7.0];

fn words(places: u64, width: u64, group: u64, form: u64) -> Quant {
    Quant::from_attributes(&[places, width, group, form]).expect("words of an instance")
}

/// Form 0, 1 or 2 of `coral/quant-fp8-e4m3`.
fn of_form(form: u64) -> Form {
    words(1, 1, 1, form).form()
}

/// Inputs without a bound.
fn exactly(x: &[f64]) -> Term<'_> {
    Term {
        values: x,
        bounds: &[],
    }
}

/// `code * scale` of an exact result.
fn values(q: Quant, x: &[f64]) -> Vec<f64> {
    quantized(q, exactly(x)).expect("a value").values
}

/// The scales of an exact result, as an f64.
fn scales(q: Quant, x: &[f64]) -> Vec<f64> {
    quantize(q, x)
        .expect("a value")
        .scales
        .iter()
        .map(|s| s.value())
        .collect()
}

/// The largest slack, one part in this many, at which the four mistakes are still refused.
const WIDE: u128 = 56;

/// The judge refuses the result, and would at a slack of 1/56 too: over four times the op's.
fn refused(q: Quant, x: &[f64], codes: &[u8], scales: &[f64]) -> String {
    assert!(
        refusal(q, exactly(x), codes, scales, WIDE).is_some(),
        "accepted at 1/{WIDE}: {codes:?} {scales:?}"
    );
    let v = judge(q, x, codes, scales);
    assert!(!v.admissible, "accepted: {codes:?} {scales:?}");
    v.refusal.expect("a reason")
}

#[test]
fn words_are_refused_by_name() {
    let why = |w: &[u64]| Quant::from_attributes(w).expect_err("refused");
    assert!(why(&[1, 4, 2]).contains("Count"));
    assert!(why(&[1, 4, 2, 0, 0]).contains("Count"));
    assert!(why(&[0, 4, 2, 0]).contains("NoPlaces"));
    assert!(why(&[1, 0, 2, 0]).contains("NoWidth"));
    assert!(why(&[1, 4, 0, 0]).contains("NoGroup"));
    assert!(why(&[1, 4, 3, 0]).contains("UnevenGroup"));
    assert!(why(&[1, 4, 8, 0]).contains("UnevenGroup"));
    assert!(why(&[1, 4, 2, 3]).contains("ScaleForm"));
}

/// Every number of the format is its own nearest, in the order of the codes; a number half way goes
/// to the even code.
#[test]
fn the_numbers_of_the_format() {
    let one = GroupScale {
        num: 1,
        exp: 0,
        den: 1,
    };
    let near = |v: f64| nearest(parts(v).expect("a number"), u128::from(QUANT_SLACK), one);
    for c in 0..=TOP_CODE {
        let v = units(c) as f64 / 1024.0;
        assert_eq!(v, f64::from(e4m3_val(c)), "code {c}");
        assert_eq!(near(v), c);
        if c < TOP_CODE {
            let half = (units(c) + units(c + 1)) as f64 / 2048.0;
            let even = c + c % 2;
            assert_eq!(
                (near(half.next_down()), near(half), near(half.next_up())),
                (c, even, c + 1),
                "after code {c}"
            );
        }
    }
    assert_eq!(near(1e30), TOP_CODE);
}

#[test]
fn the_case_by_hand() {
    let q = words(1, 4, 2, 0);
    let r = quantize(q, &HAND).expect("a value");
    assert_eq!(r.codes, [126, 113, 126, 78], "448, 144, 448, 7");
    assert_eq!(scales(q, &HAND), [3.0 / 448.0, 1.0]);
    for (got, want) in values(q, &HAND).iter().zip([3.0, 27.0 / 28.0, 448.0, 7.0]) {
        assert!((got - want).abs() < 1e-12, "{got} for {want}");
    }
    assert!(judge(q, &HAND, &r.codes, &scales(q, &HAND)).admissible);
    let minus: Vec<f64> = HAND.iter().map(|x| -x).collect();
    assert_eq!(
        quantize(q, &minus).expect("a value").codes,
        [254, 241, 254, 206]
    );
    assert!(
        !judge(q, &minus, &r.codes, &scales(q, &HAND)).admissible,
        "a lost sign"
    );
}

/// The four mistakes, each at the numbers it gives.
#[test]
fn four_mistakes_are_refused() {
    let q = words(1, 4, 2, 0);
    let (codes, s) = (quantize(q, &HAND).expect("a value").codes, scales(q, &HAND));
    assert!(
        refused(q, &HAND, &codes, &[s[1], s[0]]).contains("group 0: the scale is 1"),
        "the scale of another group"
    );
    assert!(
        refused(q, &HAND, &codes, &[s[0] * s[0], s[1] * s[1]]).contains("group 0"),
        "the scale twice"
    );
    let four = quantize(words(1, 4, 4, 0), &HAND).expect("a value").codes;
    assert_eq!(values(words(1, 4, 4, 0), &HAND), HAND);
    assert!(
        refused(q, &HAND, &four, &[1.0, 1.0]).contains("group 0"),
        "groups of 4 where the word says 2"
    );
    let other = words(1, 4, 2, 1);
    assert_eq!(values(other, &HAND), HAND);
    assert_eq!(scales(other, &HAND), [1.0 / 128.0, 1.0]);
    let form = quantize(other, &HAND).expect("a value").codes;
    assert!(
        refused(q, &HAND, &form, &scales(other, &HAND)).contains("group 0"),
        "form 1 where the word says 0"
    );
}

/// A wrong code, with the right scale.
#[test]
fn a_code_one_off_is_refused() {
    let q = words(1, 4, 2, 0);
    let (codes, s) = (quantize(q, &HAND).expect("a value").codes, scales(q, &HAND));
    for i in 0..4 {
        let mut bad = codes.clone();
        bad[i] -= 1;
        assert!(!judge(q, &HAND, &bad, &s).admissible, "element {i}");
        bad[i] = 0x7f;
        assert!(
            !judge(q, &HAND, &bad, &s).admissible,
            "no number at element {i}"
        );
    }
    assert!(
        !judge(q, &HAND, &codes, &s[..1]).admissible,
        "a scale too few"
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            !judge(q, &HAND, &codes, &[s[0], bad]).admissible,
            "scale {bad}"
        );
    }
}

/// **A wrong group size that no test of the numbers can see**: the two scales differ by a power of
/// two, so groups of 2 and of 4 give the same numbers. Only the stored scale tells them apart. A
/// test of the group size must not use such inputs.
#[test]
fn scales_a_power_of_two_apart_hide_a_wrong_group() {
    let x = [448.0, 100.0, 7.0, 1.5625];
    let (two, four) = (words(1, 4, 2, 0), words(1, 4, 4, 0));
    assert_eq!(values(two, &x), values(four, &x));
    assert_eq!(scales(two, &x), [1.0, 1.0 / 64.0]);
    let codes = quantize(four, &x).expect("a value").codes;
    assert!(!judge(two, &x, &codes, &[1.0, 1.0]).admissible);
    // In form 1 the scales always are powers of two, so there it is the rule.
    let (two, four) = (words(1, 4, 2, 1), words(1, 4, 4, 1));
    let y = [300.0, 20.0, 260.0, 9.0];
    assert_eq!(
        (values(two, &y), scales(two, &y)),
        (values(four, &y), vec![1.0, 1.0])
    );
}

/// A group of zeros gives zeros, with a scale that is not 0; so do inputs far below the largest.
#[test]
fn zeros_and_small_numbers() {
    for (form, scale) in [(0, 1.0 / 4.48e12), (1, 2f64.powi(-33))] {
        let q = words(1, 2, 2, form);
        assert_eq!(quantize(q, &[0.0, 0.0]).expect("a value").codes, [0, 0]);
        assert_eq!(scales(q, &[0.0, 0.0]), [scale]);
        assert!(
            judge(q, &[0.0, 0.0], &[0, SIGN], &[scale]).admissible,
            "a zero has no sign"
        );
        assert_eq!(
            quantize(q, &[448.0, 1.0 / 1024.0]).expect("a value").codes,
            [126, 0]
        );
        assert_eq!(
            quantize(q, &[448.0, 1.1 / 1024.0]).expect("a value").codes,
            [126, 1]
        );
        assert!(
            quantize(q, &[1.0, f64::NAN]).is_err() && quantize(q, &[f64::INFINITY, 1.0]).is_err()
        );
        for x in [f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)].map(f64::from) {
            let r = quantize(q, &[x, 0.0]).expect("a value");
            assert!(
                judge(q, &[x, 0.0], &r.codes, &scales(q, &[x, 0.0])).admissible,
                "{x}"
            );
        }
    }
}

/// The scale may be off by one part in 256 and by no more, in both forms.
#[test]
fn the_slack_of_the_scale() {
    let a = magnitude(of_form(0), &[3.0]).expect("a number");
    let ok = |form, s: f64| {
        scale_accepted(
            of_form(form),
            (a, a),
            GroupScale::of(s).expect("positive"),
            u128::from(QUANT_SLACK),
        )
    };
    let s = 3.0 / 448.0;
    assert!(ok(0, s * (1.0 + 0.99 / 256.0)) && ok(0, s * (1.0 - 0.99 / 256.0)));
    assert!(!ok(0, s * (1.0 + 1.01 / 256.0)) && !ok(0, s * (1.0 - 1.01 / 256.0)));
    assert!(ok(1, 2f64.powi(-7)) && !ok(1, 2f64.powi(-6)) && !ok(1, 2f64.powi(-8)) && !ok(1, s));
    // Just above a power of two, a kernel's scale may fall on either side.
    let a = magnitude(of_form(0), &[448.0 * (1.0 + 1.0 / 512.0)]).expect("a number");
    let ok = |s: f64| {
        scale_accepted(
            of_form(1),
            (a, a),
            GroupScale::of(s).expect("positive"),
            u128::from(QUANT_SLACK),
        )
    };
    assert!(ok(1.0) && ok(2.0) && !ok(4.0) && !ok(0.5));
}

/// **A result for a number that is known to a bound alone**: right for some number within it, where
/// it is right for not every one. A code or a scale that belongs to none of them is refused, and so
/// is the other sign where no number has it.
#[test]
fn a_result_for_some_number_within_the_bound() {
    let q = words(1, 4, 4, 0);
    let x = |y: f64| [448.0, y, 0.0, 0.0];
    let some = |y: f64, off: f64, of: [f64; 4]| {
        accepted_for_some(
            q,
            Term {
                values: &x(y),
                bounds: &[0.0, off, 0.0, 0.0],
            },
            &of,
        )
    };
    let each = |y: f64, off: f64, of: [f64; 4]| {
        accepted(
            q,
            Term {
                values: &x(y),
                bounds: &[0.0, off, 0.0, 0.0],
            },
            &of,
        )
    };
    // 100 is the middle of the codes of 96 and 104.
    for of in [x(96.0), x(104.0)] {
        assert_eq!(some(99.0, 2.0, of), Ok(()), "{of:?}");
        assert!(each(99.0, 2.0, of).is_err(), "{of:?}");
    }
    assert!(some(99.0, 0.25, x(104.0)).is_err() && some(97.0, 2.0, x(104.0)).is_err());
    assert!(some(99.0, 2.0, x(88.0)).is_err() && some(99.0, 2.0, x(112.0)).is_err());
    assert!(some(99.0, 2.0, x(-96.0)).is_err());
    // A number that may be of either sign.
    assert_eq!(some(1.0, 3.0, x(-2.0)), Ok(()));
    assert!(some(1.0, 3.0, x(-3.0)).is_err() && some(1.0, 0.5, x(-1.0)).is_err());
    // The largest number moves the scale, and every product with it.
    let scaled = |by: f64| [448.0 * by, 96.0 * by, 0.0, 0.0];
    let top = |off: f64, by: f64| {
        accepted_for_some(
            q,
            Term {
                values: &x(96.0),
                bounds: &[off, 0.0, 0.0, 0.0],
            },
            &scaled(by),
        )
    };
    assert_eq!(top(4.48, 1.0 + 1.0 / 128.0), Ok(()));
    assert_eq!(top(4.48, 1.0 - 1.0 / 128.0), Ok(()));
    assert!(top(4.48, 1.0 + 1.0 / 32.0).is_err() && top(4.48, 1.0 - 1.0 / 32.0).is_err());
    assert!(top(0.0, 1.0 + 1.0 / 128.0).is_err());
}

/// How a right kernel computes the scale and divides by it, in f32.
#[derive(Clone, Copy, Debug)]
enum Steps {
    /// Times the reciprocal of the scale.
    Reciprocal,
    /// Divided by the scale.
    Division,
    /// The scale as the largest times `1 / 448`.
    TimesInverse,
}

/// A kernel's result in f32 steps, with groups of `group`.
fn kernel(x: &[f32], group: usize, form: u64, steps: Steps) -> (Vec<u8>, Vec<f64>) {
    let (mut codes, mut scales) = (Vec::new(), Vec::new());
    for part in x.chunks_exact(group) {
        let a = part.iter().fold(1e-10f32, |m, v| m.max(v.abs()));
        let s = if matches!(steps, Steps::TimesInverse) {
            a * (1.0 / 448.0)
        } else {
            a / 448.0
        };
        let s = if form == 0 {
            s
        } else {
            s.max(1e-10).log2().ceil().exp2()
        };
        let over = |v: f32| {
            if matches!(steps, Steps::Reciprocal) {
                v * (1.0 / s)
            } else {
                v / s
            }
        };
        codes.extend(part.iter().map(|&v| e4m3_bits(over(v))));
        scales.push(f64::from(s));
    }
    (codes, scales)
}

/// Numbers of many sizes, the same at every run: groups of 128 whose largest grow from group to
/// group.
fn spread(n: usize) -> Vec<f32> {
    let mut state = 7u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / 8_388_608.0 - 1.0
    };
    (0..n)
        .map(|i| next() * next() * 1.17f32.powi((i / 128) as i32 % 40))
        .collect()
}

/// Right kernels are accepted whatever their f32 steps, also one that computed the input itself and
/// stored it in bf16 on the way; a kernel with other groups or the other form is refused. 40 groups
/// of 128, 2,560 wide.
#[test]
fn right_kernels_pass_and_wrong_ones_do_not() {
    let x = spread(5120);
    let wide: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    for form in [0, 1] {
        let q = words(2, 2560, 128, form);
        for steps in [Steps::Reciprocal, Steps::Division, Steps::TimesInverse] {
            let (codes, s) = kernel(&x, 128, form, steps);
            let v = judge(q, &wide, &codes, &s);
            assert!(v.admissible, "form {form}, {steps:?}: {:?}", v.refusal);
        }
        let stored: Vec<f32> = x
            .iter()
            .map(|&v| f32::from_bits((v.to_bits() + 0x8000) & 0xffff_0000))
            .collect();
        let (codes, s) = kernel(&stored, 128, form, Steps::Reciprocal);
        let v = judge(q, &wide, &codes, &s);
        assert!(v.admissible, "form {form}, through bf16: {:?}", v.refusal);

        let (codes, s) = kernel(&x, 128, 1 - form, Steps::Reciprocal);
        assert!(
            !judge(q, &wide, &codes, &s).admissible,
            "form {} where the word says {form}",
            1 - form
        );
        for group in [64, 256] {
            let (codes, s) = kernel(&x, group, form, Steps::Reciprocal);
            let s: Vec<f64> = (0..40).map(|g| s[g * 128 / group]).collect();
            assert!(
                !judge(q, &wide, &codes, &s).admissible,
                "form {form}, groups of {group}"
            );
        }
    }
}

/// What a kernel's codes and scales are as one value.
fn products(codes: &[u8], scales: &[f64], group: usize) -> Vec<f64> {
    codes
        .iter()
        .enumerate()
        .map(|(i, c)| f64::from(e4m3_val(*c)) * scales[i / group])
        .collect()
}

/// **The products alone are taken apart again**: those of right kernels are accepted in both forms,
/// and those of another form, of other groups, with a code beside the right one, of another group's
/// row or with a digit more are not.
#[test]
fn products_are_judged_as_their_codes_and_scales() {
    let x = spread(5120);
    let wide: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    for form in [0, 1] {
        let q = words(2, 2560, 128, form);
        let says = |of: &[f64]| accepted(q, exactly(&wide), of);
        assert_eq!(says(&as_stored(q, &wide).expect("numbers")), Ok(()));
        for steps in [Steps::Reciprocal, Steps::Division, Steps::TimesInverse] {
            let (codes, s) = kernel(&x, 128, form, steps);
            assert!(judge(q, &wide, &codes, &s).admissible);
            assert_eq!(
                says(&products(&codes, &s, 128)),
                Ok(()),
                "form {form}, {steps:?}"
            );
        }
        let (codes, s) = kernel(&x, 128, form, Steps::Division);
        let right = products(&codes, &s, 128);
        for at in [0, 700, 5119] {
            // Two codes on, for the next one may be right too.
            let mut bad = codes.clone();
            let size = bad[at] & !SIGN;
            bad[at] = bad[at] & SIGN | if size > 60 { size - 2 } else { size + 2 };
            assert!(
                says(&products(&bad, &s, 128)).is_err(),
                "form {form}, element {at}"
            );
            let mut more = right.clone();
            more[at] = more[at].next_up();
            assert!(
                says(&more).is_err(),
                "form {form}, element {at}, no product"
            );
            more[at] = f64::NAN;
            assert!(says(&more).is_err());
        }
        let mut turned = right.clone();
        turned.rotate_left(128);
        assert!(says(&turned)
            .expect_err("the next group's")
            .starts_with("group 0"));
        assert!(says(&right[1..]).is_err(), "one too few");
        for group in [64, 256] {
            let (codes, s) = kernel(&x, group, form, Steps::Reciprocal);
            // With scales that are powers of two other groups give the same numbers, but for the
            // smallest.
            assert!(
                form == 1 || says(&products(&codes, &s, group)).is_err(),
                "form {form}, groups of {group}"
            );
        }
    }
    let (codes, s) = kernel(&x, 128, 1, Steps::Reciprocal);
    let of_twos = products(&codes, &s, 128);
    assert!(
        accepted(words(2, 2560, 128, 0), exactly(&wide), &of_twos).is_err(),
        "form 1 where the word says 0"
    );
}

/// **What a kernel would store follows from the op's value alone**, also where a group lies below
/// the least magnitude and its largest has no code of 448, and what is stored stays as it is.
#[test]
fn what_is_stored_follows_from_the_value() {
    let wide: Vec<f64> = spread(5120).iter().map(|&v| f64::from(v)).collect();
    let small = [
        [5e-11, -1e-11],
        [0.0, -0.0],
        [1e-10, 3e-13],
        [1.0, 0.3],
        [-7.0, 6.5],
        [1e30, 1e29],
    ]
    .concat();
    let small: Vec<f64> = small.iter().map(|&v| f64::from(v as f32)).collect();
    for form in [0, 1, 2] {
        for (q, x) in [
            (words(2, 2560, 128, form), &wide),
            (words(1, 12, 2, form), &small),
        ] {
            let right = as_stored(q, x).expect("numbers");
            assert_eq!(stored(q, &values(q, x)), right, "form {form}");
            assert_eq!(stored(q, &right), right, "form {form}, once more");
        }
    }
    // The value itself is no product of a stored scale: 30 / 448 has more digits than an f64 holds.
    let q = words(1, 2, 2, 0);
    let x = [1.0, 30.0 / 448.0];
    assert!(accepted(q, exactly(&x), &values(q, &x)).is_err());
    assert_eq!(accepted(q, exactly(&x), &stored(q, &values(q, &x))), Ok(()));
}

/// **The planted number is a code of the group's scale and is refused as a code**, from every code
/// that it is taken from, those beside which the step doubles among them, in both forms and with a
/// largest input that has no code of 448.
#[test]
fn two_codes_off_is_a_number_of_the_scale_and_refused() {
    for (form, top) in [(0, 448.0), (0, 1.0), (1, 448.0), (1, 300.0), (1, 225.0)] {
        let q = words(1, 2, 2, form);
        let of = of_form(form);
        let by = scale(of, magnitude(of, &[top]).expect("a number")).value();
        for code in 16..TOP_CODE - 8 {
            for sign in [1.0, -1.0] {
                let x = [
                    top,
                    f64::from((sign * by * f64::from(e4m3_val(code))) as f32),
                ];
                let right = as_stored(q, &x).expect("numbers");
                let (i, wrong) = two_codes_off(q, &x, &right).expect("a code");
                let (mut of, what) = (
                    right.clone(),
                    format!("form {form}, top {top}, code {code}, sign {sign}"),
                );
                if form == 0 {
                    // A power of two may have a second right scale, with other codes for the same
                    // numbers.
                    let code = quantize(q, &x).expect("numbers").codes[1] + 2;
                    assert_eq!(
                        (i, wrong),
                        (1, f64::from(e4m3_val(code)) * (right[0] / 448.0)),
                        "{what}"
                    );
                }
                of[i] = wrong;
                let why = accepted(q, exactly(&x), &of).expect_err(&what);
                assert!(!why.contains("no products"), "{what}: {why}");
                assert!(
                    form == 1 || why.contains("the code must be"),
                    "{what}: {why}"
                );
            }
        }
    }
    // Of an output that is wrong already the number is the exact one's.
    let (q, x) = (words(1, 2, 2, 0), [448.0, 30.0]);
    assert_eq!(two_codes_off(q, &x, &[1.0, 0.3]), Some((1, 36.0)));
    assert_eq!(
        two_codes_off(q, &[0.0, 0.0], &[0.0, 0.0]),
        None,
        "no code but 0"
    );
}

/// **Where every number is as large as the largest, or 0, the largest code goes down by two, and
/// that is refused**: the corner cases have such rows.
#[test]
fn the_largest_code_goes_down_where_no_other_can_go_up() {
    let q = words(1, 4, 4, 0);
    for x in [
        [1.0; 4],
        [-3.0, 3.0, 3.0, -3.0],
        [0.0, 448.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1e-3],
    ] {
        let x = x.map(|x| f64::from(x as f32));
        let right = as_stored(q, &x).expect("numbers");
        assert_eq!(accepted(q, exactly(&x), &right), Ok(()), "{x:?}");
        let (i, wrong) = two_codes_off(q, &x, &right).expect("a code");
        assert!(
            (wrong / right[i] - 384.0 / 448.0).abs() < 1e-12,
            "{x:?}: {wrong} for {}",
            right[i]
        );
        let mut of = right.clone();
        of[i] = wrong;
        assert!(accepted(q, exactly(&x), &of).is_err(), "{x:?}: {of:?}");
    }
}

/// A group of zeros tells no scale, and is right for inputs that are far below every code; at the
/// least scale of form 1 the largest may have any code.
#[test]
fn products_of_zeros_and_of_the_least_scale() {
    for form in [0, 1, 2] {
        let q = words(1, 2, 2, form);
        assert_eq!(accepted(q, exactly(&[0.0, 0.0]), &[0.0, -0.0]), Ok(()));
        assert_eq!(accepted(q, exactly(&[1e-17, 0.0]), &[0.0, 0.0]), Ok(()));
        assert!(
            accepted(q, exactly(&[1.0, 0.0]), &[0.0, 0.0]).is_err(),
            "a row that nobody rounded"
        );
        assert!(accepted(q, exactly(&[0.0, 0.0]), &[1.0, 0.0]).is_err());
        for x in [
            [448.0, 1.0],
            [300.0, -7.0],
            [224.0, 225.0],
            [3e-8, -1e-9],
            [1e30, 0.0],
        ] {
            assert_eq!(
                accepted(q, exactly(&x), &as_stored(q, &x).expect("numbers")),
                Ok(()),
                "form {form}: {x:?}"
            );
        }
    }
}

/// **A group below the least magnitude**: its scale is that magnitude's over 448, so its largest
/// number has any code, and the products alone have to tell the scale. The right ones are accepted;
/// with a code more, a scale 1/64 larger or the scale of the group's own largest number they are
/// refused. An own scale that is a power of two away gives the same numbers, and is no other
/// result. In both forms of a scale as computed, each with its least magnitude.
#[test]
fn a_group_below_the_least_magnitude_has_the_least_scale() {
    for (form, floor) in [(0, 1e-10), (2, 1.0 / 512.0)] {
        below_the_least(form, floor);
    }
    // What form 0 gives a group between the two least magnitudes is refused in form 2, and the
    // other way round.
    let x = [1e-3, -1e-4];
    let [zero, two] = [0, 2].map(|form| words(1, 2, 2, form));
    let of = |q| as_stored(q, &x).expect("numbers");
    for (q, own, other) in [(zero, of(zero), of(two)), (two, of(two), of(zero))] {
        assert_eq!(accepted(q, exactly(&x), &own), Ok(()), "{q:?}");
        assert!(
            accepted(q, exactly(&x), &other).is_err(),
            "{q:?}: {other:?}"
        );
    }
}

/// The same of `form`, whose least magnitude is `floor`.
fn below_the_least(form: u64, floor: f64) {
    let q = words(1, 2, 2, form);
    let least = f64::from((floor / 448.0) as f32);
    let sizes = [
        ([5e-11, -1e-11], [224.0, -44.0]),
        ([9e-11, 3e-11], [416.0, 128.0]),
        ([-1e-12, 0.0], [-4.5, 0.0]),
    ];
    for (x, codes) in sizes.map(|(x, codes)| (x.map(|x| x / 1e-10 * floor), codes)) {
        let by = |s: f64| codes.map(|c| c * s);
        assert_eq!(as_stored(q, &x).expect("numbers"), by(least), "{x:?}");
        assert_eq!(accepted(q, exactly(&x), &by(least)), Ok(()), "{x:?}");
        assert!(
            accepted(q, exactly(&x), &by(least * 65.0 / 64.0)).is_err(),
            "{x:?} with a larger scale"
        );
        let up = (0..=TOP_CODE)
            .map(|c| f64::from(e4m3_val(c)))
            .find(|c| *c > codes[0].abs())
            .expect("a larger code");
        let more = [up.copysign(x[0]) * least, codes[1] * least];
        assert!(
            accepted(q, exactly(&x), &more).is_err(),
            "{x:?} with a code more"
        );
    }
    // Its own scale gives the first the code of 448 and the second that of 144.
    let x = [0.9 * floor, 0.3 * floor];
    let own = f64::from((x[0] / 448.0) as f32);
    assert!(
        accepted(q, exactly(&x), &[448.0 * own, 144.0 * own]).is_err(),
        "its own scale"
    );
}

/// **An input with a bound**: the result has to be right for each number that it may be. 100 lies
/// in the middle of two codes of the scale 1, 96 and 104: the op's slack takes either for a number
/// up to 0.39 away, and neither for all from 99.5 to 100.5.
#[test]
fn a_bound_of_the_input_takes_from_the_slack() {
    let q = words(1, 2, 2, 0);
    let x = [448.0, 100.0];
    let within = |off: f64, of: [f64; 2]| {
        accepted(
            q,
            Term {
                values: &x,
                bounds: &[0.0, off],
            },
            &of,
        )
    };
    for of in [[448.0, 96.0], [448.0, 104.0]] {
        assert!(
            within(0.0, of).is_ok() && within(0.1, of).is_ok() && within(0.5, of).is_err(),
            "{of:?}"
        );
    }
    let value = |off: f64| {
        quantized(
            q,
            Term {
                values: &x,
                bounds: &[0.0, off],
            },
        )
    };
    assert!(value(0.1).is_ok() && value(0.5).is_err_and(|why| why.contains("bound is too wide")));
    // The scale is asked the same: 448 may be 450, and then the scale 1 is that of a number 2 away,
    // which is 1/225.
    let of_scale = |off: f64| {
        accepted(
            q,
            Term {
                values: &x,
                bounds: &[off, 0.0],
            },
            &[448.0, 104.0],
        )
    };
    assert!(of_scale(1.0).is_ok() && of_scale(2.0).is_err());
    // A number that may have either sign has no code but 0.
    let near_0 = [448.0, 0.0];
    let sign = |of: f64| {
        accepted(
            q,
            Term {
                values: &near_0,
                bounds: &[0.0, 1e-6],
            },
            &[448.0, of],
        )
    };
    assert!(sign(0.0).is_ok() && sign(1.0 / 512.0).is_err());
}

/// **An output read as products**: the rows of two items, of which one may be claimed alone; a
/// wrong number, a byte too few and a row that is claimed in part are refused.
#[test]
fn an_output_of_products_is_judged_row_by_row() {
    let q = words(1, 4, 2, 0);
    let x = [HAND, [1.0, -2.0, 5.0, 0.5]].concat();
    let right: Vec<f64> = x
        .chunks_exact(4)
        .flat_map(|row| as_stored(q, row).expect("numbers"))
        .collect();
    let bytes = |of: &[f64]| of.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let says =
        |of: &[f64], claimed: Option<&[bool]>| judge_products(q, &[&[&x]], &bytes(of), claimed);
    assert!(says(&right, None).admissible);
    let mut wrong = right.clone();
    wrong[5] = -wrong[5];
    let why = says(&wrong, None);
    assert_eq!(
        (why.admissible, why.worst_index),
        (false, Some(4)),
        "{why:?}"
    );
    let first = [true, true, true, true, false, false, false, false];
    assert!(
        says(&wrong, Some(&first)).admissible,
        "nobody asks for the second row"
    );
    assert!(
        !says(
            &right,
            Some(&[true, true, true, true, true, false, true, true])
        )
        .admissible,
        "a part of a row"
    );
    assert!(!judge_products(q, &[&[&x]], &bytes(&right)[1..], None).admissible);
    assert!(!judge_products(q, &[], &bytes(&right), None).admissible);
}

/// **`coral/quant-mx` is worked out as `coral-operator-values` has it**, by which the walk of the
/// model's graph is held: over groups from zeros to far above the least scale. A kernel whose least
/// scale is another one is refused where a group is that small, and by nothing else; words that the
/// operator does not take are refused, and 4 bits are not asked.
#[test]
fn a_least_scale_by_a_word_is_the_models() {
    let of = |least| Quant::of_mx(&[64, 8, 8, least]).expect("words");
    let x: Vec<f64> = (0..64)
        .map(|i| {
            let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
            let size = [
                0.0,
                2f64.powi(-40),
                2f64.powi(-30),
                2f64.powi(-20),
                1e-3,
                1.0,
                448.0,
                1e6,
            ];
            sign * size[i / 8] * (1.0 + (i % 8) as f64 * 0.37)
        })
        .collect();
    for least in [22, 33, 42] {
        let q = of(least);
        assert_eq!(q.id(), "coral/quant-mx");
        let right = coral_operator_values::math::quant_mx(&x, 8, 8, least);
        assert_eq!(values(q, &x), right, "2^-{least}");
        assert_eq!(accepted(q, exactly(&x), &right), Ok(()));
        assert_eq!(as_stored(q, &x).expect("numbers"), right);
        for other in [22, 33, 42].into_iter().filter(|o| *o != least) {
            let wrong = coral_operator_values::math::quant_mx(&x, 8, 8, other);
            assert!(
                accepted(q, exactly(&x), &wrong).is_err(),
                "2^-{other} for 2^-{least}"
            );
            // Of the groups of ordinary numbers nothing differs.
            assert_eq!(wrong[32..], right[32..]);
        }
    }
    let why = |w: &[u64]| Quant::of_mx(w).expect_err("refused");
    assert!(why(&[64, 8, 8]).contains("not 4"));
    assert!(why(&[64, 7, 8, 33]).contains("no whole groups"));
    assert!(why(&[0, 8, 8, 33]).contains("no whole groups"));
    assert!(why(&[64, 8, 4, 126]).starts_with(NOT_ASKED));
    assert!(why(&[64, 8, 5, 33]).contains("no format of 5 bits"));
    assert!(why(&[64, 8, 8, 200]).contains("2^-200"));
}
