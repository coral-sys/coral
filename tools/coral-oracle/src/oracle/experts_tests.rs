//! The experts' values on an example by hand: 3 experts, 2 a row, the row `(1, 2)`, one number
//! inside an expert; and what a choice may be.
use super::*;
use crate::judge::ops::relation;
use crate::judge::relation::Relation;
use crate::judge::stored::Elem;
use crate::oracle::quant::{quantized, Quant};
use crate::oracle::{evaluate, judge_node_by, Op, OpArg, OpNode};

const LOGITS: [f64; 3] = [2.0, 1.0, 0.0];
const GATE: [f64; 6] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
const UP: [f64; 6] = [0.0, 1.0, 1.0, 0.0, 1.0, -1.0];
const DOWN: [f64; 6] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
const RIGHT: [f64; 2] = [1.0689, 0.4738];

fn near(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-4)
}

fn exact(values: &[f64]) -> Term<'_> {
    Term {
        values,
        bounds: &[],
    }
}

/// The row through the experts `ids` with `weights`, over the matrices of `count` experts from
/// `from` on.
fn through(ids: [f64; 2], weights: Term<'_>, from: usize, count: usize) -> Value {
    let words = PickProduct {
        experts: 3,
        inner: 2,
        out: 1,
        own: false,
        from,
    };
    let part = |all: &'static [f64; 6]| all.chunks(2).skip(from).take(count).collect::<Vec<_>>();
    let half = |all| product(words, exact(&[1.0, 2.0]), &ids, &part(all)).expect("a product");
    let mid = gate(half(&GATE).operand(), half(&UP).operand()).expect("a gate");
    let words = PickProduct {
        inner: 1,
        out: 2,
        own: true,
        ..words
    };
    let results = product(words, mid.operand(), &ids, &part(&DOWN)).expect("a product");
    sum(weights, results.operand()).expect("a sum")
}

#[test]
fn the_example_by_hand() {
    assert_eq!(choice(&LOGITS, &[0.0, 1.0]), Ok(()));
    let w = weights(&LOGITS, &[0.0, 1.0], true, (1, 1)).expect("weights");
    assert!(near(&w.values, &[0.7311, 0.2689]), "{w:?}");
    let y = through([0.0, 1.0], w.operand(), 0, 3);
    assert!(near(&y.values, &RIGHT), "{y:?}");
    // The experts' matrices in one weight or in several: the same product. Two parts swapped:
    // another one.
    let words = PickProduct {
        experts: 3,
        inner: 2,
        out: 1,
        own: false,
        from: 0,
    };
    let of = |parts: &[&[f64]]| {
        product(words, exact(&[1.0, 2.0]), &[0.0, 1.0], parts)
            .expect("a product")
            .values
    };
    let (whole, split) = (of(&[&GATE]), of(&[&GATE[..2], &GATE[2..4], &GATE[4..]]));
    assert_eq!((&whole, &split), (&vec![1.0, 2.0], &whole));
    assert_eq!(of(&[&GATE[2..4], &GATE[..2], &GATE[4..]]), [2.0, 1.0]);
    // Every bound is far below what the judge asks of a bf16 result.
    assert!(y.bounds.iter().all(|b| *b > 0.0 && *b < 1e-11), "{y:?}");
    // The order of the picks says nothing.
    let w = weights(&LOGITS, &[1.0, 0.0], true, (1, 1)).expect("weights");
    assert!(near(&through([1.0, 0.0], w.operand(), 0, 3).values, &RIGHT));
}

#[test]
fn the_weights_follow_their_words() {
    let of = |normalized, factor| {
        weights(&LOGITS, &[0.0, 1.0], normalized, factor)
            .expect("weights")
            .values
    };
    assert!(near(&of(false, (1, 1)), &[0.6652, 0.2447]));
    assert!(near(&of(true, (5, 2)), &[1.8276, 0.6724]));
    // The best expert is not taken and far above: the two taken ones keep their shares, though
    // their softmax is 0 in f64.
    for best in [2.0, 740.0, 750.0, 1e30] {
        let w = weights(&[best, 1.0, 0.0], &[1.0, 2.0], true, (1, 1))
            .expect("weights")
            .values;
        assert!(near(&w, &[0.7311, 0.2689]), "{best}: {w:?}");
    }
    assert!(weights(&LOGITS, &[0.0, 1.0], true, (1, 0)).is_err());
}

#[test]
fn a_planted_mistake_gives_another_row() {
    let w = [0.731_058_6, 0.268_941_4];
    for (mistake, ids, w, want) in [
        ("another expert's matrix", [0.0, 2.0], w, [0.3003, -0.7686]),
        ("one expert lost", [0.0, 1.0], [w[0], 0.0], [1.0689, 0.0]),
        ("one expert twice", [0.0, 0.0], w, [1.4621, 0.0]),
        (
            "the weight of another expert",
            [0.0, 1.0],
            [w[1], w[0]],
            [0.3932, 1.2878],
        ),
        (
            "weights not divided by their sum",
            [0.0, 1.0],
            [0.665_241, 0.244_728],
            [0.9727, 0.4311],
        ),
    ] {
        let got = through(ids, exact(&w), 0, 3).values;
        assert!(
            near(&got, &want) && !near(&got, &RIGHT),
            "{mistake}: {got:?}"
        );
    }
}

/// No result is right for a number that names no expert.
#[test]
fn a_number_that_names_no_expert_has_no_value() {
    let words = PickProduct {
        experts: 3,
        inner: 2,
        out: 1,
        own: false,
        from: 0,
    };
    for wrong in [3.0, -1.0, 0.5] {
        assert!(
            product(words, exact(&[1.0, 2.0]), &[0.0, wrong], &[&GATE]).is_err(),
            "{wrong}"
        );
        assert!(
            weights(&LOGITS, &[0.0, wrong], true, (1, 1)).is_err(),
            "{wrong}"
        );
    }
}

/// An expert of the other device gives zeros, and the parts of two devices add up.
#[test]
fn the_parts_of_two_devices_add_up() {
    let w = [0.731_058_6, 0.268_941_4];
    let (one, two) = (
        through([0.0, 1.0], exact(&w), 0, 1),
        through([0.0, 1.0], exact(&w), 1, 2),
    );
    assert!(
        near(&one.values, &[RIGHT[0], 0.0]) && near(&two.values, &[0.0, RIGHT[1]]),
        "{one:?} {two:?}"
    );
}

/// 256 logits, larger with their number; each differs from the next by 0.05.
fn rising() -> Vec<f64> {
    (0..256).map(|e| f64::from(e) * 0.05).collect()
}

const BEST: [f64; 8] = [255.0, 254.0, 253.0, 252.0, 251.0, 250.0, 249.0, 248.0];

#[test]
fn a_wrong_choice_is_refused_by_name() {
    let row = rising();
    assert_eq!(choice(&row, &BEST), Ok(()));
    let with = |last: f64| {
        let mut ids = BEST;
        ids[7] = last;
        choice(&row, &ids).expect_err("refused")
    };
    assert!(with(240.0).contains("the better"), "the 16th for the 8th");
    assert!(
        with(247.0).contains("expert 247 is taken"),
        "the 9th for the 8th"
    );
    assert!(with(255.0).contains("taken twice"));
    assert!(with(256.0).contains("no expert") && with(-1.0).contains("no expert"));
    assert!(choice(&row, &[]).is_err());
    for wrong in [f64::NAN, f64::INFINITY] {
        let mut row = rising();
        row[3] = wrong;
        assert!(choice(&row, &BEST).is_err_and(|e| e.contains("not finite")));
    }
}

/// What two real routers choose where scores nearly tie: vLLM's takes the lowest numbers when the
/// logits differ by `1e-7`, and among experts whose softmax is 0 in f32. Either is right.
#[test]
fn a_real_routers_choice_at_a_near_tie_is_right() {
    let lowest: Vec<f64> = (0..8).map(f64::from).collect();
    let near_tie: Vec<f64> = (0..256).map(|e| f64::from(e) * 1e-9).collect();
    assert_eq!(
        (choice(&near_tie, &lowest), choice(&near_tie, &BEST)),
        (Ok(()), Ok(()))
    );
    let mut far = rising();
    far[200] = 170.0;
    let mut ids = lowest;
    ids[0] = 200.0;
    assert_eq!(choice(&far, &ids), Ok(()));
    ids[0] = 201.0;
    assert!(
        choice(&far, &ids).is_err(),
        "the one that counts is not taken"
    );
}

/// The operator that `words` give, and its output format.
fn op(id: &str, words: &[u64]) -> Op {
    Op::from_attributes(id, words).expect(id).0
}

/// The four operators as a unit has them, the products' results between them unstored: the row by
/// hand. Its sum has the bound that a sum of stored results has.
#[test]
fn a_unit_of_the_experts_operators_is_evaluated_as_one() {
    let node = |id, words: &[u64], args: &[OpArg]| OpNode::of(op(id, words), args.to_vec());
    let input = OpArg::Input;
    let product = |out: u64, inner: u64, own, args: &[OpArg]| {
        node(
            "coral/expert-product",
            &[3, 2, inner, out, own, 0, 3, 1, 0],
            args,
        )
    };
    let body = [
        product(1, 2, 0, &[input(0), input(1), input(3)]),
        product(1, 2, 0, &[input(0), input(1), input(4)]),
        node(
            "coral/gated-silu",
            &[2, 0],
            &[OpArg::Body(0), OpArg::Body(1)],
        ),
        product(2, 1, 1, &[OpArg::Body(2), input(1), input(5)]),
        node("coral/expert-sum", &[2, 2, 0], &[input(2), OpArg::Body(3)]),
    ];
    let inputs: [&[f64]; 6] = [
        &[1.0, 2.0],
        &[0.0, 1.0],
        &[0.731_058_6, 0.268_941_4],
        &GATE,
        &UP,
        &DOWN,
    ];
    let members = inputs.map(|v| [v]);
    let refs = members.each_ref().map(|m| &m[..]);
    let value = evaluate(&body, &refs).expect("evaluates").remove(4);
    assert!(near(&value.values, &RIGHT), "{value:?}");
    let allowed = |op: &Op| match relation(op, Elem::Bf16) {
        Ok(Relation::Within { class, .. }) => class.tolerance().rel_row,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        (
            allowed(&body[4].op),
            allowed(&op("coral/expert-sum", &[2, 2, 0]))
        ),
        (1.0 / 256.0, 1.0 / 256.0)
    );
}

/// What the judge says of `ids` for two rows of three logits, the second one claimed only if
/// `both`.
fn judged(ids: [i32; 4], both: bool) -> crate::judge::Verdict {
    let logits = [2.0, 1.0, 0.0, 0.0, 1.0, 2.0];
    let op = op("coral/expert-choice", &[3, 2, 0, 1, 1]);
    let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    let claimed = [true, true, both, both];
    judge_node_by(
        Relation::Choice,
        &op,
        Elem::I32,
        &bytes,
        &Value::exact(vec![]),
        &[&[&logits]],
        Some(&claimed),
    )
}

#[test]
fn the_judge_asks_every_claimed_rows_choice() {
    assert!(
        judged([0, 1, 2, 1], true).admissible && judged([1, 0, 1, 2], true).admissible,
        "in any order"
    );
    for (ids, why) in [
        ([0, 1, 2, 0], "the better 1"),
        ([0, 1, 2, 2], "taken twice"),
        ([0, 1, 2, 3], "no expert"),
    ] {
        let verdict = judged(ids, true);
        assert!(
            !verdict.admissible && format!("{verdict:?}").contains(why),
            "{ids:?}: {verdict:?}"
        );
        assert!(
            judged(ids, false).admissible,
            "a row that nothing is claimed of"
        );
    }
}

/// What the oracle has no value for is refused by name.
#[test]
fn words_the_oracle_does_not_take_are_refused() {
    for (id, words) in [
        ("coral/expert-choice", &[256, 8, 1, 1, 1][..]),
        ("coral/expert-choice", &[256, 8, 0, 8, 4]),
        ("coral/expert-weights", &[256, 8, 1, 1, 1, 1, 0]),
        ("coral/expert-weights", &[256, 8, 0, 1, 1, 0, 0]),
        ("coral/expert-product", &[256, 8, 64, 64, 0, 0, 256, 3, 0]),
        ("coral/expert-product", &[256, 8, 64, 64, 0, 1, 256, 1, 0]),
        ("coral/expert-product", &[256, 8, 64, 64, 0, 0, 256, 0]),
        ("coral/expert-sum", &[0, 64, 0]),
    ] {
        assert!(Op::from_attributes(id, words).is_err(), "{id} {words:?}");
    }
}

/// The right experts, their weights in another order than their numbers: the weights' own judge
/// refuses it.
#[test]
fn weights_in_another_order_are_refused() {
    use crate::judge::stored::Elem;
    use crate::oracle::{judge_node_by, node, Members};
    let weigh = op("coral/expert-weights", &[3, 2, 0, 1, 1, 1, 0]);
    let v = node(
        &weigh,
        &[
            Members(vec![exact(&LOGITS)]),
            Members(vec![exact(&[0.0, 1.0])]),
        ],
    )
    .expect("weights");
    let rel = crate::judge::ops::relation(&weigh, Elem::Bf16).expect("a judged op");
    let admits = |w: [f64; 2]| {
        let got: Vec<u8> = w.iter().flat_map(|&x| Elem::Bf16.encode(x)).collect();
        judge_node_by(rel, &weigh, Elem::Bf16, &got, &v, &[], None).admissible
    };
    assert!(admits([v.values[0], v.values[1]]) && !admits([v.values[1], v.values[0]]));
}

/// **A row of zeros gives zeros that are exact**, through the product and through the sum, so the
/// sum's stored row can be judged there: beside 0 its rule allows one unit, the smallest number,
/// and not two. One value of the row that is not 0 brings the rounding back.
#[test]
fn a_row_of_zeros_is_exact() {
    let p = PickProduct {
        experts: 2,
        inner: 2,
        out: 2,
        own: false,
        from: 0,
    };
    let matrices = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let of = |x: &[f64]| product(p, exact(x), &[1.0, 0.0], &[&matrices]).expect("a product");
    let zeros = of(&[0.0, 0.0]);
    assert_eq!(
        (&zeros.values, &zeros.bounds),
        (&vec![0.0; 4], &vec![0.0; 4])
    );
    assert!(of(&[0.0, 1.0]).bounds.iter().all(|b| *b > 0.0));
    let summed = sum(
        Term {
            values: &[0.5, 0.25],
            bounds: &[1e-9, 1e-9],
        },
        zeros.operand(),
    )
    .expect("a sum");
    assert_eq!(
        (&summed.values, &summed.bounds),
        (&vec![0.0; 2], &vec![0.0; 2])
    );
    let op = Op::ExpertSum {
        chosen: 2,
        width: 2,
    };
    let rel = relation(&op, Elem::Bf16).expect("a rule");
    let judged = |got: [f64; 2]| {
        let bytes: Vec<u8> = got.iter().flat_map(|x| Elem::Bf16.encode(*x)).collect();
        judge_node_by(rel, &op, Elem::Bf16, &bytes, &summed, &[], None).admissible
    };
    assert!(
        judged([0.0, 0.0]) && judged([0.0, 2f64.powi(-133)]) && !judged([0.0, 2f64.powi(-132)])
    );
}

/// **The bound of a gated value covers operands moved to the ends of their own bounds, and is no
/// larger than it has to be**: of a gate far below 0 a value's error comes through as little as the
/// value does. So the result is told from 0 there.
#[test]
fn a_gated_values_bound_covers_its_operands_and_shrinks_with_the_gate() {
    let silu = |g: f64| {
        if g < 0.0 {
            g * g.exp() / (1.0 + g.exp())
        } else {
            g / (1.0 + (-g).exp())
        }
    };
    for g in [-88.0, -47.0, -17.0, -1.3, -0.25, 0.0, 0.5, 3.0, 88.0] {
        for u in [-1.5, 0.75, 0.0, 300.0] {
            // Errors that are large beside the arithmetic's own, so that the ends can be computed.
            for (off_g, off_u) in [
                (0.0, 2f64.powi(-20)),
                (2f64.powi(-20), 0.0),
                (2f64.powi(-20), 2f64.powi(-20)),
            ] {
                let of = |values, bounds| Term { values, bounds };
                let v = gate(of(&[g], &[off_g]), of(&[u], &[off_u])).expect("a value");
                for (a, b) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                    let end = silu(g + a * off_g) * (u + b * off_u);
                    assert!(
                        (end - v.values[0]).abs() <= v.bounds[0],
                        "{g} by {u}: {end} against {v:?}"
                    );
                }
            }
            let v = gate(
                Term {
                    values: &[g],
                    bounds: &[],
                },
                Term {
                    values: &[u],
                    bounds: &[2f64.powi(-49) * u.abs()],
                },
            );
            let v = v.expect("a value");
            assert!(
                v.bounds[0] <= 2f64.powi(-47) * v.values[0].abs() + f64::MIN_POSITIVE,
                "{g} by {u}: {v:?}"
            );
        }
    }
}

/// **What a gate may be off by comes through as `silu` moves there**, over ranges as wide as 16:
/// every number of the range is inside the bound. Far below 0 next to nothing is left, so a
/// rounding to codes with a scale takes the group of zeros that such gates give; the same bound
/// beside 0 it refuses.
#[test]
fn a_gates_bound_comes_through_by_the_slope_of_its_range() {
    let silu = |g: f64| {
        if g < 0.0 {
            g * g.exp() / (1.0 + g.exp())
        } else {
            g / (1.0 + (-g).exp())
        }
    };
    for g in (-80..=8).map(|i| f64::from(i) / 2.0) {
        for off in [0.01, 0.5, 2.0, 16.0] {
            let v = gate(
                Term {
                    values: &[g],
                    bounds: &[off],
                },
                Term {
                    values: &[3.0],
                    bounds: &[],
                },
            )
            .expect("a value");
            for i in -64..=64 {
                let at = silu(g + off * f64::from(i) / 64.0) * 3.0;
                assert!(
                    (at - v.values[0]).abs() <= v.bounds[0],
                    "{g} by {off}, step {i}: {at} against {v:?}"
                );
            }
        }
    }
    let q = Quant::from_attributes(&[1, 128, 128, 0]).expect("words");
    let rounded = |g: f64| {
        let (gates, off, ups) = ([g; 128], [1e4; 128], [1e6; 128]);
        let inside = gate(
            Term {
                values: &gates,
                bounds: &off,
            },
            Term {
                values: &ups,
                bounds: &[],
            },
        )
        .expect("a value");
        quantized(q, inside.operand())
    };
    assert_eq!(rounded(-1e10).expect("zeros").values, [0.0; 128]);
    assert!(rounded(-1.0)
        .expect_err("a bound past the numbers")
        .contains("bound is too wide"));
}

/// **The product's bound counts what `f64` rounds in the products themselves**: rows and weights of
/// 28 bits, codes times scales of f32, whose products have 56, against the correctly rounded sum.
/// The terms cancel down to a small part of their size, where a bound that left it out would show.
#[test]
fn the_products_bound_holds_for_codes_times_scales() {
    let mut state = 7u64;
    let mut number = || {
        state = state
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        let code =
            f64::from(8 + (state >> 33 & 7) as u8) * if state >> 40 & 1 == 1 { -1.0 } else { 1.0 };
        code * f64::from(0.1 + (state >> 41) as f32 * 1e-7)
    };
    let (n, mut inexact) = (64, 0);
    for _ in 0..200 {
        let (mut x, mut w): (Vec<f64>, Vec<f64>) = (0..n).map(|_| (number(), number())).unzip();
        // The second half takes the first one's products away, but for a last bit.
        for i in 0..n / 2 {
            (x[n / 2 + i], w[n / 2 + i]) = (-x[i] * (1.0 + 2f64.powi(-24)), w[i]);
        }
        let words = PickProduct {
            experts: 1,
            inner: n,
            out: 1,
            own: false,
            from: 0,
        };
        let got = product(words, exact(&x), &[0.0], &[&w]).expect("a product");
        let (right, off) = crate::oracle::sum::dot(&x, &w);
        assert!(
            (got.values[0] - right).abs() <= got.bounds[0] + off,
            "{} within {}, not {right}",
            got.values[0],
            got.bounds[0]
        );
        inexact += usize::from(
            x.iter()
                .zip(&w)
                .any(|(x, w)| x.mul_add(*w, -(x * w)) != 0.0),
        );
    }
    assert_eq!(inexact, 200, "every sum has products that f64 rounds");
}

/// **What scores that move move the weights by**: each corner of the moves lies within it, and one
/// of them comes near, so it is no wide word. Planted: half of it is passed.
#[test]
fn weights_move_as_their_scores_do() {
    let logits = [0.5, -1.0, 2.0, 1.25, -0.25];
    let (ids, moved) = ([2.0, 3.0], [0.01, 0.02, 0.005, 0.03, 0.0]);
    for normalized in [false, true] {
        let of = |x: &[f64]| {
            weights(x, &ids, normalized, (1, 1))
                .expect("weights")
                .values
        };
        let right = of(&logits);
        let most = weights_moved(&logits, &ids, normalized, &right, &moved).expect("moves");
        let mut largest = [0.0f64; 2];
        for corner in 0..32u32 {
            let x: Vec<f64> = (0..5)
                .map(|e| {
                    logits[e]
                        + if corner >> e & 1 == 1 {
                            moved[e]
                        } else {
                            -moved[e]
                        }
                })
                .collect();
            for (j, (a, b)) in of(&x).iter().zip(&right).enumerate() {
                largest[j] = largest[j].max((a - b).abs());
            }
        }
        for (largest, most) in largest.iter().zip(&most) {
            assert!(largest <= most, "{normalized}: {largest} over {most}");
            assert!(
                *largest > most / 2.0,
                "{normalized}: {largest}, {most} allowed"
            );
        }
    }
}

/// **A choice by scores that another operator worked out is judged**, and refused where they are
/// not known well enough to choose by.
#[test]
fn a_choice_takes_scores_that_were_worked_out() {
    use super::super::{node, Members, Op, Term};
    let op = Op::ExpertChoice {
        experts: 3,
        chosen: 2,
    };
    let by = |bound: f64| {
        let bounds = [bound; 3];
        let of = Term {
            values: &[1.0, 3.0, 2.0],
            bounds: &bounds,
        };
        node(&op, &[Members(vec![of])])
    };
    assert_eq!(by(1e-12).expect("a choice").values, [1.0, 2.0]);
    assert!(by(1e-3).is_err_and(|why| why.contains("not known well enough")));
}

/// **A choice by a router's scores is judged at the served size over the largest numbers of a
/// row**: 2,048 of them up to 16,384, by lines as long as DeepSeek-V2-Lite's longest.
#[test]
fn a_routers_scores_of_a_large_row_are_known_well_enough() {
    let (experts, hidden) = (64, 2048);
    let one = |i: usize| ((i * 7919 + 13) % 257) as f64 / 128.0 - 1.0;
    let x: Vec<f64> = (0..hidden).map(|i| one(i) * 16_384.0).collect();
    let long = 2.3 * 3.0f64.sqrt() / (hidden as f64).sqrt();
    let router: Vec<f64> = (0..experts * hidden)
        .map(|i| f64::from((one(i / 3 + i % 11) * long) as f32))
        .collect();
    let node = |op, format, args| OpNode { op, format, args };
    let scores = Op::from_attributes("coral/matmul", &[1, experts as u64, hidden as u64, 1])
        .expect("a product")
        .0;
    let body = [
        node(
            scores,
            Some(Elem::F32),
            vec![OpArg::Input(0), OpArg::Input(1)],
        ),
        node(
            Op::ExpertChoice { experts, chosen: 6 },
            None,
            vec![OpArg::Body(0)],
        ),
    ];
    let inputs: [&[&[f64]]; 2] = [&[&x], &[&router]];
    let values = evaluate(&body, &inputs).expect("a choice");
    assert_eq!(values[1].values.len(), 6);
}
