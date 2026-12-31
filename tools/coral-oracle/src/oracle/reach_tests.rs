//! **What an FP8 quantizer that no output holds may give, and what a unit behind it is then
//! allowed**: small numbers at which a code, a scale or a middle goes over to the next.
use super::{as_stored, moves, reach, Quant};
use crate::judge::stored::Elem;
use crate::oracle::{Op, OpArg, OpNode};
use crate::unit::{judge, UnitInputs, UnitItem, UnitOutput, NOT_ASKED};

fn pair(scale_form: u64) -> Quant {
    Quant {
        places: 1,
        width: 2,
        group: 2,
        scale_form,
        least: crate::oracle::quant::LEAST_POWER,
    }
}

/// Whether `number` is within reach of input `at` of `x`, each input off by `moved`.
fn reached(q: Quant, x: [f64; 2], moved: [f64; 2], at: usize, number: f64) -> bool {
    let of = reach(q, &x, &moved).expect("a reach");
    // What a kernel stores has its scale in 32 bits; the quantizer's own roundings have room for
    // that ([`moves`]), which these inputs are asked without.
    (number - of.middle[at]).abs() <= of.within[at] + number.abs() * 2f64.powi(-23)
}

/// The numbers that a right kernel gives for input `at`, over inputs all through their moves.
fn given(q: Quant, x: [f64; 2], moved: [f64; 2], at: usize) -> Vec<f64> {
    let steps = |i: usize| (0..=80).map(move |k| x[i] + moved[i] * (f64::from(k) / 40.0 - 1.0));
    steps(0)
        .flat_map(|a| steps(1).map(move |b| [a, b]))
        .map(|x| as_stored(q, &x).expect("codes")[at])
        .collect()
}

/// **A code goes with the scale that it was made by.** The group's largest number has the code of
/// 448, whatever it is; another number stays within half a step of itself; and a number that may
/// pass 0 by a hundredth is no larger below 0 than that.
#[test]
fn a_moved_scale_gives_no_code_of_another_scale() {
    let q = pair(0);
    assert!(
        !reached(q, [448.0, 1.0], [8.96, 0.0], 0, 416.0),
        "the code below that of the largest number"
    );
    for wrong in [80.0, 120.0] {
        assert!(
            !reached(q, [448.0, 100.0], [44.8, 0.0], 1, wrong),
            "{wrong} for 100"
        );
    }
    assert!(
        !reached(q, [0.99, 0.0], [1.0, 0.0], 0, -1.99),
        "the largest number with the other sign"
    );
    assert!(
        !reached(q, [1.0, 0.0], [1.0, 0.01], 1, -0.1)
            && !reached(q, [1.0, 0.0], [1.0, 0.01], 1, 0.1)
    );
}

/// **Every number that a right kernel gives is within reach**, and the reach is not wider than a
/// step of a code beyond them.
#[test]
fn what_a_right_kernel_gives_is_within_reach_and_little_else() {
    let cases = [
        ([448.0, 1.0], [8.96, 0.0]),
        ([448.0, 100.0], [44.8, 0.0]),
        ([448.0, 248.0], [0.0, 0.5]),
        ([448.0, 100.0], [4.0, 3.0]),
        ([0.99, 0.0], [1.0, 0.0]),
        ([1.0, 0.0], [1.0, 0.01]),
        ([300.0, 290.0], [20.0, 20.0]),
        ([0.0, 1e-4], [200.0, 1e-4]),
        ([3e-11, 1e-11], [9e-11, 0.0]),
        ([1.0, -0.3], [0.3, 0.1]),
    ];
    for form in [0, 1] {
        for (x, moved) in cases {
            for at in [0, 1] {
                let (q, all) = (pair(form), given(pair(form), x, moved, at));
                for number in &all {
                    assert!(
                        reached(q, x, moved, at, *number),
                        "form {form}, {x:?} by {moved:?}, input {at}: {number}"
                    );
                }
                let ends = all
                    .iter()
                    .fold([f64::MAX, f64::MIN], |[a, b], n| [a.min(*n), b.max(*n)]);
                let of = reach(q, &x, &moved).expect("a reach");
                let (low, high) = (of.middle[at] - of.within[at], of.middle[at] + of.within[at]);
                // The inputs are asked at 81 places each, so what lies between two of them is
                // missed by a part.
                let room = 0.13 * ends[0].abs().max(ends[1].abs()) + 1e-12;
                assert!(
                    low >= ends[0] - room && high <= ends[1] + room,
                    "form {form}, {x:?} by {moved:?}, input {at}: {low} to {high} for {ends:?}"
                );
            }
        }
    }
}

/// A hidden step's move and the quantizer's own roundings are both of the number as it may be, one
/// that is 0 without the move too.
#[test]
fn a_number_that_is_0_without_its_move_has_roundings_too() {
    let all = moves(&[0.0, 1.0], Some(&[100.0, 0.0]));
    assert!(all[0] > 100.0 && all[1] > 0.0, "{all:?}");
}

/// The unit `product(rounded(x)) = y`, whose weight takes the second number alone, or its two
/// results of one row.
fn unit(x: [f64; 2], stored: f64) -> bool {
    let (product, _) = Op::from_attributes("coral/matmul", &[1, 1, 2, 0]).expect("words");
    let nodes = [
        OpNode {
            op: Op::QuantFp8(pair(0)),
            format: None,
            args: vec![OpArg::Input(0)],
        },
        OpNode {
            op: product,
            format: Some(Elem::Bf16),
            args: vec![OpArg::Body(0), OpArg::Input(1)],
        },
    ];
    let bytes = Elem::Bf16.encode(stored);
    let item = UnitItem {
        number: 0,
        inputs: UnitInputs::of_tensors(&[&x, &[0.0, 1.0]]),
        stored: vec![&bytes],
    };
    judge(
        &nodes,
        &[UnitOutput {
            of: OpArg::Body(1),
            elem: Elem::Bf16,
        }],
        &[item],
    )
    .expect("judged")[0]
        .right()
}

/// **A right kernel is taken on either side of a power of two**: 248 lies in the middle of 240 and
/// 256, and a unit of bf16 is 1 below 256 and 2 from there on.
#[test]
fn the_upper_code_of_a_middle_has_the_room_of_its_own_size() {
    for right in [239.0, 240.0, 241.0, 254.0, 256.0, 258.0] {
        assert!(unit([448.0, 248.0], right), "{right} for 248");
    }
    assert!(
        !unit([448.0, 248.0], 224.0) && !unit([448.0, 248.0], 288.0),
        "a third code"
    );
}

/// **What the rule does not see**: a number at the very middle of two codes may get either, and
/// behind it any number between the two passes, so 272 between 256 and 288. A sum of many such
/// numbers may be anything between the least and the largest sum, and which of the codes the kernel
/// took is not known. Beside the middle nothing between passes.
#[test]
fn only_at_a_middle_does_a_number_between_two_codes_pass() {
    assert!(
        unit([448.0, 272.0], 272.0),
        "a limit of this rule, and stated: whoever cures it changes this line"
    );
    assert!(
        !unit([448.0, 272.0], 240.0) && !unit([448.0, 272.0], 320.0),
        "a third code"
    );
    for x in [270.0, 274.0] {
        let right = if x < 272.0 { 256.0 } else { 288.0 };
        assert!(unit([448.0, x], right) && !unit([448.0, x], 272.0), "{x}");
    }
}

/// **A large number beside a middle gives no room to the others of its row**: two products of a
/// rounded row, one of them of a number at a middle and 272,000 large, the other 1. What is stored
/// reads the 1 alone, and is held to it.
#[test]
fn a_number_at_a_middle_gives_its_row_no_room() {
    let product = |words: &[u64]| Op::from_attributes("coral/matmul", words).expect("words").0;
    let q = Quant {
        places: 1,
        width: 4,
        group: 4,
        scale_form: 0,
        least: crate::oracle::quant::LEAST_POWER,
    };
    let nodes = [
        OpNode {
            op: Op::QuantFp8(q),
            format: None,
            args: vec![OpArg::Input(0)],
        },
        OpNode {
            op: product(&[1, 2, 4, 0]),
            format: Some(Elem::Bf16),
            args: vec![OpArg::Body(0), OpArg::Input(1)],
        },
        OpNode {
            op: product(&[1, 1, 2, 0]),
            format: Some(Elem::Bf16),
            args: vec![OpArg::Body(1), OpArg::Input(2)],
        },
    ];
    let by = |last: [f64; 2], stored: f64| {
        let bytes = Elem::Bf16.encode(stored);
        let inputs = [
            &[448.0, 272.0, 1.0, 0.0][..],
            &[0.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &last,
        ];
        let item = UnitItem {
            number: 0,
            inputs: UnitInputs::of_tensors(&inputs),
            stored: vec![&bytes],
        };
        judge(
            &nodes,
            &[UnitOutput {
                of: OpArg::Body(2),
                elem: Elem::Bf16,
            }],
            &[item],
        )
        .expect("judged")[0]
            .right()
    };
    assert!(
        by([0.0, 1.0], 1.0) && by([1.0, 0.0], 256_000.0) && by([1.0, 0.0], 288_768.0),
        "right ones"
    );
    for wrong in [0.0, 0.96, 1.04, -50.0, 60.0] {
        assert!(!by([0.0, 1.0], wrong), "{wrong} for 1");
    }
    assert!(
        !by([1.0, 0.0], 240_640.0) && !by([1.0, 0.0], 319_488.0),
        "a third code"
    );
}

/// **Codes that an output holds by a copy alone are not asked**: the copy would be taken for any
/// number between two codes.
#[test]
fn codes_that_a_copy_stores_are_not_asked() {
    let slice = Op::Slice {
        rows: 1,
        columns: 2,
        first: 0,
        count: 2,
    };
    let nodes = [
        OpNode {
            op: Op::QuantFp8(pair(0)),
            format: None,
            args: vec![OpArg::Input(0)],
        },
        OpNode {
            op: slice,
            format: None,
            args: vec![OpArg::Body(0)],
        },
    ];
    let stored: Vec<u8> = [448.0, 272.0]
        .iter()
        .flat_map(|x| Elem::Scaled.encode(*x))
        .collect();
    let item = UnitItem {
        number: 0,
        inputs: UnitInputs::of_tensors(&[&[448.0, 272.0]]),
        stored: vec![&stored],
    };
    let why = judge(
        &nodes,
        &[UnitOutput {
            of: OpArg::Body(1),
            elem: Elem::Scaled,
        }],
        &[item],
    );
    assert!(
        why.as_ref().is_err_and(|why| why.starts_with(NOT_ASKED)),
        "{why:?}"
    );
}

/// Whole numbers by chance, the same each time.
struct Chance(u64);

impl Chance {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }

    /// A number of 16 bits, of a size from `2^low` to `2^high`.
    fn number(&mut self, low: i32, high: i32) -> f64 {
        let size = (128 + self.below(128)) as f64 / 128.0
            * 2f64.powi(low + self.below((high - low) as usize) as i32);
        if self.below(2) == 0 {
            size
        } else {
            -size
        }
    }
}

/// The product of the row `x` with a weight of rows of its length, each number of the result
/// rounded to 16 bits.
fn times(x: &[f64], weight: &[f64]) -> Vec<f64> {
    let row = |w: &[f64]| Elem::Bf16.round(w.iter().zip(x).map(|(w, x)| w * x).sum());
    weight.chunks_exact(x.len()).map(row).collect()
}

/// **Over made-up units, a row rounded to codes and two products behind it**, half of the row's
/// numbers at the middle of two codes: each right kernel is accepted, whichever code it takes
/// there; and a result is refused that lies farther from theirs than the codes can move it, each
/// move by its size, and four times a kernel's own roundings. By its size: where two moves cancel
/// in every kernel the rule does not see it, as with any hidden step. The weights are of very
/// different sizes and half of them 0, so a room that one number of a row lends to another shows.
#[test]
fn units_by_chance_take_right_kernels_and_little_else() {
    const X: usize = 8;
    const H: usize = 3;
    const Y: usize = 2;
    let q = Quant {
        places: 1,
        width: X,
        group: 4,
        scale_form: 0,
        least: crate::oracle::quant::LEAST_POWER,
    };
    let product = |words: &[u64]| Op::from_attributes("coral/matmul", words).expect("words").0;
    let nodes = [
        OpNode {
            op: Op::QuantFp8(q),
            format: None,
            args: vec![OpArg::Input(0)],
        },
        OpNode {
            op: product(&[1, H as u64, X as u64, 0]),
            format: Some(Elem::Bf16),
            args: vec![OpArg::Body(0), OpArg::Input(1)],
        },
        OpNode {
            op: product(&[1, Y as u64, H as u64, 0]),
            format: Some(Elem::Bf16),
            args: vec![OpArg::Body(1), OpArg::Input(2)],
        },
    ];
    let outputs = [UnitOutput {
        of: OpArg::Body(2),
        elem: Elem::Bf16,
    }];
    let (mut chance, mut tipped) = (Chance(1), 0);
    for unit in 0..2_000 {
        // Each group's largest number is 448 times a power of two, so a middle of two codes is a
        // number of 16 bits.
        let (mut x, mut apart) = (vec![0.0; X], vec![0.0; X]);
        for (group, apart) in x
            .chunks_exact_mut(q.group)
            .zip(apart.chunks_exact_mut(q.group))
        {
            let scale = 2f64.powi(chance.below(9) as i32 - 4);
            for (x, apart) in group.iter_mut().zip(apart.iter_mut()) {
                let code = Elem::E4m3.round(chance.number(-3, 8));
                let next = Elem::E4m3.round(code * 1.1);
                let middle = chance.below(2) != 0;
                *x = if middle { (code + next) / 2.0 } else { code } * scale;
                *apart = if middle {
                    (next - code).abs() * scale
                } else {
                    0.0
                };
            }
            let largest = chance.below(4);
            (group[largest], apart[largest]) = (448.0 * scale, 0.0);
        }
        let mut weight = |n: usize| -> Vec<f64> {
            (0..n)
                .map(|_| {
                    if chance.below(2) == 0 {
                        0.0
                    } else {
                        chance.number(-8, 9)
                    }
                })
                .collect()
        };
        let (first, last) = (weight(H * X), weight(Y * H));
        let answer = |y: &[f64]| {
            let bytes: Vec<u8> = y.iter().flat_map(|y| Elem::Bf16.encode(*y)).collect();
            let item = UnitItem {
                number: 0,
                inputs: UnitInputs::of_tensors(&[&x, &first, &last]),
                stored: vec![&bytes],
            };
            judge(&nodes, &outputs, &[item]).expect("judged")[0].right()
        };
        // A right kernel reads each number a last bit of 32 larger or smaller, which is what its
        // division may do.
        let mut kernel = || {
            let by: Vec<f64> = x
                .iter()
                .map(|x| x * (1.0 + (chance.below(3) as f64 - 1.0) * 2f64.powi(-23)))
                .collect();
            times(&times(&as_stored(q, &by).expect("codes"), &first), &last)
        };
        let given: Vec<Vec<f64>> = (0..48).map(|_| kernel()).collect();
        for y in given.iter().take(12) {
            assert!(
                answer(y),
                "unit {unit}: a right kernel is refused: {y:?}, {x:?} {first:?} {last:?}"
            );
        }
        let inner = times(&as_stored(q, &x).expect("codes"), &first);
        let row = given.iter().flatten().fold(0.0f64, |m, y| m.max(y.abs()));
        // How far the codes of each hidden number lie apart, every move by its size.
        let by_codes: Vec<f64> = first
            .chunks_exact(X)
            .map(|w| w.iter().zip(&apart).map(|(w, a)| w.abs() * a).sum())
            .collect();
        for o in 0..Y {
            let [low, high] = given
                .iter()
                .fold([f64::MAX, f64::MIN], |[a, b], y| [a.min(y[o]), b.max(y[o])]);
            tipped += usize::from(low < high);
            // A hidden step may be off by the smallest number too, where it is 0.
            let own = |h: &f64| h.abs() / 256.0 + Elem::Bf16.ulp(0.0);
            let hidden: f64 = last[o * H..][..H]
                .iter()
                .zip(&inner)
                .map(|(w, h)| w.abs() * own(h))
                .sum();
            let codes: f64 = last[o * H..][..H]
                .iter()
                .zip(&by_codes)
                .map(|(w, a)| w.abs() * a)
                .sum();
            let far =
                codes + 4.0 * (Elem::Bf16.ulp(low.abs().max(high.abs())) + row / 256.0 + hidden);
            for wrong in [low - far, high + far] {
                let mut y = given[0].clone();
                y[o] = Elem::Bf16.round(wrong);
                assert!(!answer(&y), "unit {unit}, number {o}: {wrong} is taken, right ones are {low} to {high}: {x:?} {first:?} {last:?}");
            }
        }
    }
    println!(
        "units by chance: {tipped} of {} results differ between right kernels",
        2_000 * Y
    );
    assert!(tipped > 1_000, "{tipped}");
}
