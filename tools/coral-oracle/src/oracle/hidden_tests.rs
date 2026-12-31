//! **Right kernels that round inside a fused body pass, and wrong ones fall**, by what is stored
//! alone: norms before and behind a sum, turns, a gate, a routed sum, each in f32 or with a step
//! kept in bf16; and what is stored is read as it is stored.
use super::super::{dense, evaluate, judge_node_by, recurrent};
use super::*;
use crate::judge::ops::relation;

const BF16: Option<Elem> = Some(Elem::Bf16);

fn add(length: usize, args: [OpArg; 2]) -> OpNode {
    OpNode {
        op: Op::Add { length, count: 2 },
        format: BF16,
        args: args.to_vec(),
    }
}

fn copy(op: Op, args: &[OpArg]) -> OpNode {
    OpNode {
        op,
        format: None,
        args: args.to_vec(),
    }
}

fn exact(body: &[OpNode], inputs: &[&[f64]]) -> Vec<Value> {
    let members: Vec<[&[f64]; 1]> = inputs.iter().map(|x| [*x]).collect();
    evaluate(body, &members.iter().map(|m| &m[..]).collect::<Vec<_>>()).expect("evaluates")
}

/// The nodes of `body` over `inputs` that the judge refuses where the kernel stores `stored`, by
/// node, in bf16.
fn refused(body: &[OpNode], inputs: &[&[f64]], stored: &[(usize, &[f64])]) -> Vec<usize> {
    let bytes = |x: &[f64]| -> Vec<u8> { x.iter().flat_map(|x| Elem::Bf16.encode(*x)).collect() };
    let mut kept = vec![None; body.len()];
    for (j, x) in stored {
        kept[*j] = Some(x.iter().map(|x| Elem::Bf16.round(*x)).collect::<Vec<f64>>());
    }
    let right = exact(body, inputs);
    let plan = OverStored::of(
        body,
        &kept
            .iter()
            .map(|k| k.as_ref().map(|_| Elem::Bf16))
            .collect::<Vec<_>>(),
    )
    .expect("a hidden or a stored step");
    let input = |p: usize| {
        Members(vec![Term {
            values: inputs[p],
            bounds: &[],
        }])
    };
    let by = |way| -> Vec<usize> {
        let results = plan
            .results(
                body,
                &input,
                &|j| right.get(j).map(|v| v.item(0, 1)),
                &kept,
                (way, None),
            )
            .expect("results");
        let refuses = |(j, x): &&(usize, &[f64])| {
            let v = results[*j].as_ref().unwrap_or(&right[*j]);
            let op = plan.judged_as(body, *j, x.len());
            let rel = plan.relation_of(body, *j, Elem::Bf16).expect("a rule");
            let got = kept[*j].as_ref().expect("stored");
            plan.wrong_copy(body, *j, v, Elem::Bf16, got).is_some()
                || !judge_node_by(rel, &op, Elem::Bf16, &bytes(x), v, &[], None).admissible
        };
        stored.iter().filter(refuses).map(|(j, _)| *j).collect()
    };
    let ways: Vec<Vec<usize>> = plan.ways().iter().map(|way| by(*way)).collect();
    ways.iter()
        .find(|refused| refused.is_empty())
        .unwrap_or(&ways[0])
        .clone()
}

/// The norm of `[3, 4]` with epsilon 7 / 2 is `[0.75, 2]` for the weight `[0, 1]` that
/// `rms-norm-plus-one` stores.
fn norm_of_three_and_four() -> OpNode {
    let op = Op::RmsNorm {
        places: 1,
        width: 2,
        eps_num: 7,
        eps_den: 2,
        offset: 1,
    };
    OpNode {
        op,
        format: BF16,
        args: vec![OpArg::Input(0), OpArg::Input(1)],
    }
}

/// **A sum of a norm that is not stored** may be off by one rounding of the norm beside its own two
/// units, and no further; and one that leaves the norm or the residual out is refused. A sum of two
/// inputs needs none of this.
#[test]
fn a_sum_may_be_off_by_one_rounding_of_a_hidden_norm() {
    let fused = [
        norm_of_three_and_four(),
        add(2, [OpArg::Body(0), OpArg::Input(2)]),
    ];
    let (x, w, r) = ([3.0, 4.0], [0.0, 1.0], [-0.742_187_5, 1.0]);
    let by = |got: [f64; 2]| refused(&fused, &[&x, &w, &r], &[(1, &got)]).is_empty();
    // The norm is 0.75 and 2, rounded once, and a 256th of the 2 is 2^-7. The sum is 2^-7 too.
    let (sum, room) = (0.007_812_5, 2.0 / 256.0);
    assert!(by([sum, 3.0]) && by([sum + 0.9 * room, 3.0]) && by([sum - 0.9 * room, 3.0]));
    assert!(!by([sum + 1.1 * room, 3.0]) && !by([sum - 1.1 * room, 3.0]));
    assert!(!by(r) && !by([0.75, 2.0]), "an operand left out");
    assert!(
        OverStored::of(
            &[add(2, [OpArg::Input(0), OpArg::Input(1)])],
            &[Some(Elem::Bf16)]
        )
        .is_none(),
        "a sum of inputs"
    );
}

/// Two ranks' parts, inputs 0 and 1, are added; the residual, input 2, is added to their sum twice,
/// once for a norm by input 3 and once to be stored. Nodes 2, the norm, and 3 are stored.
fn reduced() -> [OpNode; 4] {
    let norm = Op::RmsNorm {
        places: 1,
        width: 8,
        eps_num: 1,
        eps_den: 100_000,
        offset: 0,
    };
    [
        add(8, [OpArg::Input(0), OpArg::Input(1)]),
        add(8, [OpArg::Body(0), OpArg::Input(2)]),
        OpNode {
            op: norm,
            format: BF16,
            args: vec![OpArg::Body(1), OpArg::Input(3)],
        },
        add(8, [OpArg::Body(0), OpArg::Input(2)]),
    ]
}

/// The refused nodes where the first element of the parts and the residual are `p0`, `p1` and
/// `res`, `sum` is stored there and the norm is that of a row that begins with `normed`. The rest
/// of the row is ordinary, and right.
fn first_is([p0, p1, res]: [f64; 3], sum: f64, normed: f64) -> Vec<usize> {
    let row = |first: f64, rest: f64| [first, rest, rest, rest, rest, rest, rest, rest];
    let (stored, read) = (row(sum, 3.25), row(normed, 3.25));
    let scale = 0.75 / (read.iter().map(|x| x * x).sum::<f64>() / 8.0 + 1e-5).sqrt();
    let norm = read.map(|x| x * scale);
    refused(
        &reduced(),
        &[&row(p0, 1.0), &row(p1, 0.75), &row(res, 1.5), &[0.75; 8]],
        &[(2, &norm), (3, &stored)],
    )
}

/// **A sum that the kernel rounds before the next add** gives what that one stores, where the
/// residual cancels it too: `1 + 5 / 512` is rounded to `1 + 1 / 128`. The next numbers are
/// refused, and so are a residual or a rank left out.
#[test]
fn a_sum_that_is_rounded_before_the_next_add_is_right() {
    let cancels = [1.0, 5.0 / 512.0, -1.0];
    assert_eq!(first_is(cancels, 1.0 / 128.0, 1.0 / 128.0), [0; 0]);
    for wrong in [3.0 / 128.0, 0.0, -1.0 / 128.0] {
        assert!(first_is(cancels, wrong, wrong).contains(&3), "{wrong}");
    }
    let sizes = [1.0, 0.75, -1.5];
    assert_eq!(first_is(sizes, 0.25, 0.25), [0; 0]);
    for one_rank in [-0.5, -0.75] {
        assert!(
            first_is(sizes, one_rank, one_rank).contains(&3),
            "{one_rank}"
        );
    }
}

/// Numbers of a fixed sequence, uniform in `-scale .. scale` and rounded to bf16.
fn numbers() -> impl FnMut(f64) -> f64 {
    let mut seed = 7u64;
    move |scale| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        Elem::Bf16.round(scale * ((seed >> 33) as f64 / f64::from(1u32 << 30) - 1.0))
    }
}

/// The norm of `x` by `w` in `f32`, epsilon 1 / 100,000.
fn norm_by_f32(x: &[f64], w: &[f64]) -> Vec<f64> {
    let squares: f32 = x.iter().map(|x| *x as f32 * *x as f32).sum();
    let scale = 1.0 / (squares / x.len() as f32 + 1e-5f32).sqrt();
    x.iter()
        .zip(w)
        .map(|(x, w)| f64::from(*x as f32 * scale * *w as f32))
        .collect()
}

/// **A row that is added, normed and stored**, over numbers near 1 whose norms lie on both sides of
/// 2: the norm of the stored row is right, and so is the norm of the row before it was rounded
/// where the contract states that add by itself. The norm of a row with a sum three units off the
/// stored one is refused in both: a sum of its own is the exact one or the stored one, and not any
/// that the add's rule would take.
#[test]
fn the_norm_of_a_stored_row_and_of_a_row_of_its_own() {
    let norm = |of| OpNode {
        op: Op::RmsNorm {
            places: 1,
            width: 8,
            eps_num: 1,
            eps_den: 100_000,
            offset: 0,
        },
        format: BF16,
        args: vec![of, OpArg::Input(2)],
    };
    let sum = || add(8, [OpArg::Input(0), OpArg::Input(1)]);
    // The norm is node 1. The sum that is stored is node 0 in the one, node 2 in the other.
    let (once, twice) = (
        [sum(), norm(OpArg::Body(0))],
        [sum(), norm(OpArg::Body(0)), sum()],
    );
    let mut draw = numbers();
    let mut eight = |about: f64, by: f64| -> Vec<f64> {
        (0..8).map(|_| Elem::Bf16.round(about + draw(by))).collect()
    };
    for row in 0..4000 {
        let (x, r, w) = (eight(1.0, 0.01), eight(0.0, 0.008), eight(2.0, 0.01));
        let sum: Vec<f64> = x.iter().zip(&r).map(|(x, r)| x + r).collect();
        let stored: Vec<f64> = sum.iter().map(|x| Elem::Bf16.round(*x)).collect();
        let (of_stored, of_sum) = (norm_by_f32(&stored, &w), norm_by_f32(&sum, &w));
        let by_once =
            |norm: &[f64]| refused(&once, &[&x, &r, &w], &[(0, &stored), (1, norm)]).is_empty();
        let by_twice =
            |norm: &[f64]| refused(&twice, &[&x, &r, &w], &[(1, norm), (2, &stored)]).is_empty();
        assert!(
            by_once(&of_stored) && by_twice(&of_stored) && by_twice(&of_sum),
            "row {row}"
        );
        let of_off = |units: f64| {
            let mut off = stored.clone();
            off[3] += units / 128.0;
            norm_by_f32(&off, &w)
        };
        assert!(
            !by_once(&of_off(3.0)) && !by_twice(&of_off(3.0)),
            "row {row}: a sum outside the add's bound"
        );
    }
}

/// **A sum that is computed twice is one of two whole rows**: the exact one or the stored one, and
/// the norm gets no room for it beside its own line.
#[test]
fn a_sum_of_its_own_is_the_exact_row_or_the_stored_one() {
    let norm = |of| OpNode {
        op: Op::RmsNorm {
            places: 1,
            width: 4,
            eps_num: 1,
            eps_den: 100_000,
            offset: 0,
        },
        format: BF16,
        args: vec![of, OpArg::Input(2)],
    };
    let sum = || add(4, [OpArg::Input(0), OpArg::Input(1)]);
    let body = [sum(), norm(OpArg::Body(0)), sum()];
    let (x, r, w): ([f64; 4], [f64; 4], [f64; 4]) = (
        [1.0, 1.5, -1.25, 1.0],
        [0.003, 0.001, 0.002, -0.001],
        [1.0; 4],
    );
    let stored: Vec<f64> = x
        .iter()
        .zip(&r)
        .map(|(x, r)| Elem::Bf16.round(x + r))
        .collect();
    let right = exact(&body, &[&x, &r, &w]);
    assert_ne!(right[0].values, stored);
    let plan = OverStored::of(&body, &[None, BF16, BF16]).expect("a hidden sum");
    assert_eq!(plan.ways(), [Again::Own, Again::Stored]);
    let input = |p: usize| {
        Members(vec![Term {
            values: [&x[..], &r, &w][p],
            bounds: &[],
        }])
    };
    let held = [None, Some(right[1].values.clone()), Some(stored.clone())];
    let normed = |way| {
        let results = plan
            .results(
                &body,
                &input,
                &|j| Some(right[j].item(0, 1)),
                &held,
                (way, None),
            )
            .expect("results");
        let of = results[1].clone().expect("the norm");
        assert!(of.also.iter().all(|x| *x == 0.0), "{of:?}");
        of.values
    };
    assert_eq!(normed(Again::Own), right[1].values);
    assert_eq!(
        normed(Again::Stored),
        exact(&[norm(OpArg::Input(0))], &[&stored, &[], &w])[0].values
    );
    // A sum without a stored twin keeps the roundings of its own line, and there is one way.
    let alone = OverStored::of(&body[..2], &[None, BF16]).expect("a hidden sum");
    assert_eq!(alone.ways(), [Again::Own]);
}

/// **Gemma's norm on both sides of a sum**: the first norm is stored nowhere, the sum with it is
/// stored, and the second norm is that of the sum before it was rounded. The right kernel, in
/// `f32`, passes on every row.
#[test]
fn a_norm_a_sum_and_a_norm_with_the_sum_stored() {
    let norm = |of, w| OpNode {
        op: Op::RmsNorm {
            places: 1,
            width: 8,
            eps_num: 1,
            eps_den: 1_000_000,
            offset: 1,
        },
        format: BF16,
        args: vec![of, OpArg::Input(w)],
    };
    let sum = || add(8, [OpArg::Input(2), OpArg::Body(0)]);
    let body = [
        norm(OpArg::Input(0), 1),
        sum(),
        norm(OpArg::Body(1), 3),
        sum(),
    ];
    let normed = |x: &[f32], w: &[f64]| -> Vec<f32> {
        let squares: f32 = x.iter().map(|x| x * x).sum();
        let scale = 1.0 / (squares / 8.0 + 1e-6f32).sqrt();
        x.iter()
            .zip(w)
            .map(|(x, w)| x * scale * (1.0 + *w as f32))
            .collect()
    };
    let wide = |x: &[f32]| -> Vec<f64> { x.iter().map(|x| f64::from(*x)).collect() };
    let mut draw = numbers();
    let mut eight = |about: f64, by: f64| -> Vec<f64> {
        (0..8).map(|_| Elem::Bf16.round(about + draw(by))).collect()
    };
    for row in 0..2100 {
        let (a, a_w, r, w) = (
            eight(1.0, 0.01),
            eight(0.0, 0.01),
            eight(0.0, 0.008),
            eight(1.0, 0.005),
        );
        let first = normed(&a.iter().map(|x| *x as f32).collect::<Vec<_>>(), &a_w);
        let sum: Vec<f32> = first.iter().zip(&r).map(|(x, r)| *r as f32 + x).collect();
        let by = |y: &[f32]| {
            refused(
                &body,
                &[&a, &a_w, &r, &w],
                &[(2, &wide(y)), (3, &wide(&sum))],
            )
        };
        assert_eq!(by(&normed(&sum, &w)), [0; 0], "row {row}");
        assert_eq!(
            by(&normed(&first, &[0.0; 8])),
            [2],
            "row {row}: no residual and no weight in the second norm"
        );
    }
}

/// **A kernel may read the number that an equal node stores.** The ranks' sum is small beside the
/// residual, so the stored number, rounded, says little of the sum; the norm is still that of the
/// stored row.
#[test]
fn a_norm_of_a_row_that_an_equal_node_stores_is_right() {
    let mut draw = numbers();
    for row in 0..4000 {
        let [p0, p1, r]: [Vec<f64>; 3] =
            [0.01, 0.01, 2.0].map(|scale| (0..8).map(|_| draw(scale)).collect());
        let w: Vec<f64> = (0..8).map(|_| 1.0 + draw(0.2)).collect();
        let at = |i: usize| Elem::Bf16.round(Elem::Bf16.round(p0[i] + p1[i]) + r[i]);
        let stored: Vec<f64> = (0..8).map(at).collect();
        let got = refused(
            &reduced(),
            &[&p0, &p1, &r, &w],
            &[(2, &norm_by_f32(&stored, &w)), (3, &stored)],
        );
        assert_eq!(got, [0; 0], "row {row}");
    }
}

/// The query heads of a kernel that norms, turns the first half of each head and stores the head
/// whole: two heads of eight. Inputs: the row, the norm's weight, the cosines and the sines.
fn turned_in_part() -> [OpNode; 5] {
    let part = |first| Op::Slice {
        rows: 2,
        columns: 8,
        first,
        count: 4,
    };
    let norm = Op::RmsNorm {
        places: 2,
        width: 8,
        eps_num: 1,
        eps_den: 1_000_000,
        offset: 1,
    };
    let rotate = Op::Rotate {
        places: 1,
        heads: 2,
        dim: 4,
    };
    [
        OpNode {
            op: norm,
            format: BF16,
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        },
        copy(part(0), &[OpArg::Body(0)]),
        OpNode {
            op: rotate,
            format: BF16,
            args: vec![OpArg::Body(1), OpArg::Input(2), OpArg::Input(3)],
        },
        copy(part(4), &[OpArg::Body(0)]),
        copy(
            Op::Concat {
                places: 2,
                widths: vec![4, 4],
            },
            &[OpArg::Body(2), OpArg::Body(3)],
        ),
    ]
}

/// What the kernel does wrong.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Wrong {
    Nothing,
    NotTurned,
    TurnedBack,
    RestFromTheFirstHalf,
    RestOneElementOff,
    WithoutTheOne,
}

/// That kernel in `f32`, rounded once, at the store.
fn turned_by_f32([x, w, cos, sin]: [&[f64]; 4], wrong: Wrong) -> Vec<f64> {
    let one = if wrong == Wrong::WithoutTheOne {
        0.0
    } else {
        1.0
    };
    let mut out = Vec::new();
    for head in x.chunks(8) {
        let squares: f32 = head.iter().map(|x| *x as f32 * *x as f32).sum();
        let scale = 1.0 / (squares / 8.0 + 1e-6f32).sqrt();
        let normed: Vec<f32> = head
            .iter()
            .zip(w)
            .map(|(x, w)| *x as f32 * scale * (one + *w as f32))
            .collect();
        for d in 0..4 {
            let (other, sign) = if d < 2 { (d + 2, -1.0) } else { (d - 2, 1.0) };
            let sign = if wrong == Wrong::TurnedBack {
                -sign
            } else {
                sign
            };
            out.push(match wrong {
                Wrong::NotTurned => normed[d],
                _ => normed[d] * cos[d] as f32 + sign * normed[other] * sin[d] as f32,
            });
        }
        let from = match wrong {
            Wrong::RestFromTheFirstHalf => 0,
            Wrong::RestOneElementOff => 3,
            _ => 4,
        };
        out.extend_from_slice(&normed[from..from + 4]);
    }
    out.into_iter().map(f64::from).collect()
}

/// **A norm that is sliced, turned and joined before it is stored**: the right kernel passes on
/// every row, and each wrong one is refused on every row. The turned halves cancel on many of them.
#[test]
fn a_norm_that_is_sliced_turned_and_joined_is_judged_by_what_is_stored() {
    let mut draw = numbers();
    for row in 0..400 {
        let x: Vec<f64> = (0..16).map(|_| draw(3.0)).collect();
        let w: Vec<f64> = (0..8).map(|_| draw(0.4)).collect();
        // The first pair of the first head turns to nearly 0 on every second row; every other angle
        // is far from none and from half a turn.
        let angle = |d: usize| {
            if row % 2 == 0 && d == 0 {
                (x[0] * (1.0 + w[0])).atan2(x[2] * (1.0 + w[2]))
            } else {
                0.7 + 0.3 * f64::from(row % 5)
            }
        };
        let turns = |f: fn(f64) -> f64| -> Vec<f64> {
            (0..4).map(|d| Elem::Bf16.round(f(angle(d % 2)))).collect()
        };
        let (cos, sin) = (turns(f64::cos), turns(f64::sin));
        let inputs: [&[f64]; 4] = [&x, &w, &cos, &sin];
        let by = |wrong| {
            refused(
                &turned_in_part(),
                &inputs,
                &[(4, &turned_by_f32(inputs, wrong))],
            )
        };
        assert_eq!(by(Wrong::Nothing), [0; 0], "row {row}");
        use Wrong::{NotTurned, RestFromTheFirstHalf, RestOneElementOff, TurnedBack, WithoutTheOne};
        for wrong in [
            NotTurned,
            TurnedBack,
            RestFromTheFirstHalf,
            RestOneElementOff,
            WithoutTheOne,
        ] {
            assert_eq!(by(wrong), [4], "row {row}: {wrong:?}");
        }
    }
}

/// **A stored row of an input's values and of a turned pair**: a copied value is the very one, and
/// the turned ones are held to the turn's own line, as if the turn were stored by itself: a unit,
/// and 1/256 of the 64 beside them.
#[test]
fn each_part_of_a_stored_row_is_held_to_its_own_operator() {
    let cos = Op::Turn {
        places: 1,
        half: 1,
        trig: dense::Trig::Cos,
    };
    let pairs = Op::RotatePairs {
        places: 1,
        heads: 1,
        dim: 2,
    };
    let body = [
        OpNode {
            op: cos,
            format: Some(Elem::F32),
            args: vec![OpArg::Input(1), OpArg::Input(2)],
        },
        OpNode {
            op: pairs,
            format: BF16,
            args: vec![OpArg::Input(3), OpArg::Body(0), OpArg::Input(4)],
        },
        copy(
            Op::Concat {
                places: 1,
                widths: vec![2, 2],
            },
            &[OpArg::Input(0), OpArg::Body(1)],
        ),
    ];
    let stored_alone = body[..2].to_vec();
    let inputs: [&[f64]; 5] = [&[1.0, 2.0], &[0.0], &[0.5], &[64.0, 4.0], &[0.0]];
    let by = |got: [f64; 4]| refused(&body, &inputs, &[(2, &got)]).is_empty();
    let alone = |got: [f64; 2]| refused(&stored_alone, &inputs, &[(1, &got)]).is_empty();
    assert!(alone([64.0, 4.25]) && !alone([64.0, 4.5]));
    assert!(alone([64.5, 4.0]) && !alone([65.0, 4.0]));
    assert!(by([1.0, 2.0, 64.0, 4.0]) && by([1.0, 2.0, 64.0, 4.25]));
    assert!(
        !by([1.0, 2.0, 64.0, 4.5])
            && !by([1.007_812_5, 2.0, 64.0, 4.0])
            && !by([1.0, 2.0, 65.0, 4.0])
    );
    assert!(by([1.0, 2.0, 64.5, 4.0]));
}

/// **A copy gives a step nothing beside its own line**: an operator of one unit and no share is
/// taken one unit off and refused two units off, stored by itself and through a slice.
#[test]
fn a_copied_step_of_one_unit_gets_one_unit() {
    let scale = OpNode {
        op: Op::Scale {
            length: 2,
            num: 1,
            den: 2,
        },
        format: BF16,
        args: vec![OpArg::Input(0)],
    };
    let slice = copy(
        Op::Slice {
            rows: 1,
            columns: 2,
            first: 0,
            count: 2,
        },
        &[OpArg::Body(0)],
    );
    let unit = Elem::Bf16.ulp(1.5);
    let copied = |off: f64| {
        refused(
            &[scale.clone(), slice.clone()],
            &[&[3.0, 2.0]],
            &[(1, &[1.5 + off * unit, 1.0])],
        )
        .is_empty()
    };
    let alone = |off: f64| {
        let value = exact(std::slice::from_ref(&scale), &[&[3.0, 2.0]]).remove(0);
        let bytes: Vec<u8> = [1.5 + off * unit, 1.0]
            .iter()
            .flat_map(|x| Elem::Bf16.encode(*x))
            .collect();
        let rel = relation(&scale.op, Elem::Bf16).expect("a rule");
        judge_node_by(rel, &scale.op, Elem::Bf16, &bytes, &value, &[], None).admissible
    };
    for (off, taken) in [
        (0.0, true),
        (1.0, true),
        (-1.0, true),
        (2.0, false),
        (-2.0, false),
    ] {
        assert_eq!((alone(off), copied(off)), (taken, taken), "{off} units off");
    }
}

/// **A cast between a step and its copy hides the step again.** The same turned pair as above, once
/// worked out in f32 and stored in bf16, once passed through a sum of one number: the 4 beside a 64
/// may then be off by roundings alone, and 4.25 is refused.
#[test]
fn a_copy_in_another_format_or_behind_another_operator_is_of_a_hidden_step() {
    let turned = |format| OpNode {
        op: Op::RotatePairs {
            places: 1,
            heads: 1,
            dim: 2,
        },
        format,
        args: vec![OpArg::Input(0), OpArg::Input(1), OpArg::Input(2)],
    };
    let slice = |of| {
        copy(
            Op::Slice {
                rows: 1,
                columns: 2,
                first: 0,
                count: 2,
            },
            &[OpArg::Body(of)],
        )
    };
    let once = OpNode {
        op: Op::Add {
            length: 2,
            count: 1,
        },
        format: BF16,
        args: vec![OpArg::Body(0)],
    };
    let inputs: [&[f64]; 3] = [&[64.0, 4.0], &[1.0], &[0.0]];
    let by = |body: &[OpNode], got: f64| {
        refused(body, &inputs, &[(body.len() - 1, &[64.0, got])]).is_empty()
    };
    let (word_for_word, stored_in_bf16, summed) = (
        [turned(BF16), slice(0)],
        [turned(Some(Elem::F32)), slice(0)],
        [turned(BF16), once, slice(1)],
    );
    assert!(by(&word_for_word, 4.25) && !by(&word_for_word, 4.5));
    for hidden in [&stored_in_bf16[..], &summed[..]] {
        assert!(
            by(hidden, 4.0) && by(hidden, 4.031_25) && !by(hidden, 4.25),
            "{hidden:?}"
        );
    }
    // Two copies, one behind the other, are a copy.
    assert!(
        by(&[turned(BF16), slice(0), slice(1)], 4.25)
            && !by(&[turned(BF16), slice(0), slice(1)], 4.5)
    );
}

/// **A sum over the experts that is not stored, and a shared part added to it** (inputs 0 to 2: the
/// weights, the experts' rows, the shared part), also where the shared part cancels it: right with
/// the routed sum rounded to bf16 first. Without the shared part, with one weight for the other or
/// with a third of a routed row left out it is refused.
#[test]
fn a_routed_sum_that_is_rounded_before_the_shared_part_is_right() {
    let routed = Op::ExpertSum {
        chosen: 2,
        width: 4,
    };
    let body = [
        OpNode {
            op: routed,
            format: BF16,
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        },
        add(4, [OpArg::Input(2), OpArg::Body(0)]),
    ];
    let (weights, rows) = ([0.503, 0.251], [8.0, -3.5, 1.5, 0.75, 4.0, 2.0, -6.0, 1.0]);
    let sum = |w: [f64; 2]| -> Vec<f64> {
        (0..4)
            .map(|i| w[0] * rows[i] + w[1] * rows[4 + i])
            .collect()
    };
    let shared = [2f64.powi(-7) - sum(weights)[0], 1.0, 2.0, -0.5];
    let by = |routed: &[f64], with: &[f64]| {
        let got: Vec<f64> = routed
            .iter()
            .zip(with)
            .map(|(x, y)| Elem::Bf16.round(*x) + y)
            .collect();
        refused(&body, &[&weights, &rows, &shared], &[(1, &got)]).is_empty()
    };
    assert!(by(&sum(weights), &shared));
    assert!(
        !by(&sum(weights), &[0.0; 4])
            && !by(&sum([0.251, 0.503]), &shared)
            && !by(&sum([0.503, 0.168]), &shared)
    );
}

/// **What an operator allows beside its units holds for a hidden step too**: a gate of -89 gives 0
/// where the kernel's `exp` is an infinity, and the sum that reads it is the other operand alone.
#[test]
fn a_hidden_step_has_all_that_its_operator_allows() {
    let gated = OpNode {
        op: Op::GatedSilu { length: 1 },
        format: BF16,
        args: vec![OpArg::Input(0), OpArg::Input(1)],
    };
    let body = [gated, add(1, [OpArg::Body(0), OpArg::Input(2)])];
    let by = |gate: f64, sum: f64| {
        let small = [2f64.powi(-125)];
        refused(&body, &[&[gate], &[1.0], &small], &[(1, &[sum])]).is_empty()
    };
    assert!(by(-89.0, 2f64.powi(-125)) && !by(-80.0, 2f64.powi(-125)));
}

/// **Whatever reads a stored value is judged over what is stored**: a gate in GELU's form
/// over a stored sum. The sum is stored two units off, which its operator allows. The gate made
/// from the stored number is right, and one made from the exact number is not, for the contract
/// speaks of the stored one.
#[test]
fn a_reader_of_a_stored_value_is_judged_over_it_whatever_its_operator() {
    let gelu = OpNode {
        op: Op::GatedGelu { length: 1 },
        format: BF16,
        args: vec![OpArg::Body(0), OpArg::Input(2)],
    };
    let body = [add(1, [OpArg::Input(0), OpArg::Input(1)]), gelu];
    let inputs: [&[f64]; 3] = [&[-3.0], &[-1.0], &[1.0]];
    let gate =
        |g: f64| [Elem::Bf16.round(dense::gelu_mul(&[g], &[1.0]).expect("a gate").values[0])];
    let sum = -4.0625;
    let judged = |out: [f64; 1]| refused(&body, &inputs, &[(0, &[sum]), (1, &out)]);
    assert_eq!(judged(gate(sum)), [0usize; 0]);
    assert_eq!(
        judged(gate(-4.0)),
        [1],
        "{:?} for {:?}",
        gate(-4.0),
        gate(sum)
    );
    // The same through a copy that nobody stores.
    let cut = copy(
        Op::Slice {
            rows: 1,
            columns: 1,
            first: 0,
            count: 1,
        },
        &[OpArg::Body(0)],
    );
    let through = [
        body[0].clone(),
        cut,
        OpNode {
            args: vec![OpArg::Body(1), OpArg::Input(2)],
            ..body[1].clone()
        },
    ];
    let judged = |out: [f64; 1]| refused(&through, &inputs, &[(0, &[sum]), (2, &out)]);
    assert_eq!((judged(gate(sum)), judged(gate(-4.0))), (vec![], vec![2]));
}

/// **All that is made of a stored value is judged over it, through however many nodes**: where a
/// copy joins it to another number, and where a hidden step of another operator stands between.
#[test]
fn what_stands_further_behind_a_stored_value_is_judged_over_it_too() {
    let sum = [-4.0625];
    let gelu = |length: usize, args: Vec<OpArg>| OpNode {
        op: Op::GatedGelu { length },
        format: BF16,
        args,
    };
    let first = || add(1, [OpArg::Input(0), OpArg::Input(1)]);
    let gates = |g: &[f64]| -> Vec<f64> {
        let ones = vec![1.0; g.len()];
        dense::gelu_mul(g, &ones)
            .expect("gates")
            .values
            .iter()
            .map(|x| Elem::Bf16.round(*x))
            .collect()
    };
    let inputs: [&[f64]; 4] = [&[-3.0], &[-1.0], &[0.5], &[1.0, 1.0]];
    let joined = [
        first(),
        copy(
            Op::Slice {
                rows: 1,
                columns: 1,
                first: 0,
                count: 1,
            },
            &[OpArg::Input(2)],
        ),
        copy(
            Op::Concat {
                places: 1,
                widths: vec![1, 1],
            },
            &[OpArg::Body(0), OpArg::Body(1)],
        ),
        gelu(2, vec![OpArg::Body(2), OpArg::Input(3)]),
    ];
    let judged = |out: &[f64]| refused(&joined, &inputs, &[(0, &sum), (3, out)]);
    assert_eq!(
        (judged(&gates(&[sum[0], 0.5])), judged(&gates(&[-4.0, 0.5]))),
        (vec![], vec![3])
    );
    let (op, format) = Op::from_attributes("coral/matmul", &[1, 1, 1, 0]).expect("a product");
    let inputs: [&[f64]; 4] = [&[-3.0], &[-1.0], &[1.0], &[1.0]];
    let hidden = [
        first(),
        gelu(1, vec![OpArg::Body(0), OpArg::Input(2)]),
        OpNode {
            op,
            format,
            args: vec![OpArg::Body(1), OpArg::Input(3)],
        },
    ];
    let judged = |out: &[f64]| refused(&hidden, &inputs, &[(0, &sum), (2, out)]);
    assert_eq!(
        (judged(&gates(&sum)), judged(&gates(&[-4.0]))),
        (vec![], vec![2])
    );
    // A copy that an output holds of a sum that none does: what reads the copy reads the stored
    // number.
    let copied = [
        first(),
        copy(
            Op::Slice {
                rows: 1,
                columns: 1,
                first: 0,
                count: 1,
            },
            &[OpArg::Body(0)],
        ),
        gelu(1, vec![OpArg::Body(1), OpArg::Input(2)]),
    ];
    let sum = [-4.031_25];
    let judged = |out: &[f64]| refused(&copied, &inputs, &[(1, &sum), (2, out)]);
    assert_eq!(
        (judged(&gates(&sum)), judged(&gates(&[-4.0]))),
        (vec![], vec![2])
    );
}

/// **A gated delta step stores its state and a read of it**, and the read is judged over the stored
/// state. The state's rule leaves four times as much room as the read's: a state that is off by
/// nine tenths of its own is right, and so is its read; a read of the exact state beside it is not.
#[test]
fn a_read_of_a_stored_state_is_judged_over_that_state() {
    let (sizes, eps) = (
        recurrent::StepSizes {
            heads: 1,
            v_heads: 1,
            k: 1,
            v: 2,
        },
        (1, 1_000_000),
    );
    let input = |i: std::ops::Range<usize>| i.map(OpArg::Input).collect::<Vec<_>>();
    let body = [
        OpNode {
            op: Op::GatedDelta { sizes, eps },
            format: BF16,
            args: input(0..6),
        },
        OpNode {
            op: Op::GatedDeltaRead {
                sizes,
                eps,
                format: Elem::Bf16,
            },
            format: BF16,
            args: vec![OpArg::Body(0), OpArg::Input(1)],
        },
    ];
    // A state of 1/4 and 1, a query and a key of 1, the same values, and gates in the middle.
    let inputs: [&[f64]; 6] = [
        &[0.25, 1.0],
        &[1.0, 1.0, 0.25, 1.0],
        &[0.0],
        &[0.0],
        &[-4.0],
        &[0.0],
    ];
    let state = exact(&body[..1], &inputs).remove(0).values;
    let rounded = |x: &[f64]| x.iter().map(|x| Elem::Bf16.round(*x)).collect::<Vec<f64>>();
    let off = rounded(&[state[0] + 0.9 / 64.0 * state[1], state[1]]);
    let read = |state: &[f64]| {
        let value = recurrent::gated_delta_read(
            &Term {
                values: state,
                bounds: &[],
            },
            inputs[1],
            sizes,
            eps,
        );
        rounded(&value.expect("a read").values)
    };
    let judged = |out: &[f64]| refused(&body, &inputs, &[(0, &off), (1, out)]);
    assert_eq!(judged(&read(&off)), [0usize; 0], "{off:?} for {state:?}");
    assert_eq!(judged(&read(&state)), [1], "{off:?} for {state:?}");
}

/// One gate, input 0, for the values of input 1; the product, node 0, is not stored; its sum with
/// input 2 is.
fn gated_and_added(each: usize) -> [OpNode; 2] {
    let gate = Op::GatedSigmoid {
        gates: 1,
        each,
        format: Elem::Bf16,
    };
    [
        OpNode {
            op: gate,
            format: BF16,
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        },
        add(each, [OpArg::Input(2), OpArg::Body(0)]),
    ]
}

/// **A right kernel that keeps its gate, the sigmoid, the product and the sum in bf16 is taken**,
/// over many gates and rows, and wrong ones are refused: no gate, the opposite one, the gate on the
/// other operand.
#[test]
fn a_gate_with_four_roundings_before_a_sum_is_right() {
    let bf16 = |x: f64| Elem::Bf16.round(x);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let mut next = numbers();
    for _ in 0..400 {
        let (gate, up, plain): (f64, Vec<f64>, Vec<f64>) = (
            next(12.0),
            (0..16).map(|_| next(4.0)).collect(),
            (0..16).map(|_| next(0.5)).collect(),
        );
        // The product that gives the gate stores it in f32, between two numbers of bf16.
        let gate = f64::from((gate * (1.0 + next(0.004))) as f32);
        let by = |got: &dyn Fn(f64, f64) -> f64| {
            let got: Vec<f64> = up.iter().zip(&plain).map(|(u, p)| got(*u, *p)).collect();
            refused(&gated_and_added(16), &[&[gate], &up, &plain], &[(1, &got)]).is_empty()
        };
        let share = bf16(sigmoid(bf16(gate)));
        assert!(by(&|u, p| p + bf16(share * u)), "a gate of {gate}");
        // Of a large gate the sigmoid is 1 within the roundings, and no gate is right.
        if (0.5..3.0).contains(&gate.abs()) {
            assert!(!by(&|u, p| p + u), "no gate, {gate}");
            assert!(
                !by(&|u, p| p + bf16(sigmoid(-gate) * u)),
                "the opposite gate of {gate}"
            );
            assert!(
                !by(&|u, p| bf16(share * p) + u),
                "the gate on the other operand, {gate}"
            );
        }
    }
}

/// **A turn that cancels**: of two equal normed values, turned by an equal cosine and sine, the
/// first gives 0, and at 0 the turn's rule allows next to nothing. Neither the norm nor the turned
/// values are stored; a copy of them is. The two normed values may each be off by the norm's own
/// tolerance, about 2^-7, so a turn that gives a little is right as well; one that gives a
/// sixteenth is not.
#[test]
fn a_copy_of_a_turn_that_cancels_is_taken() {
    let norm = Op::RmsNorm {
        places: 1,
        width: 2,
        eps_num: 1,
        eps_den: 1_000_000,
        offset: 1,
    };
    let body = [
        OpNode {
            op: norm,
            format: BF16,
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        },
        OpNode {
            op: Op::Rotate {
                places: 1,
                heads: 1,
                dim: 2,
            },
            format: BF16,
            args: vec![OpArg::Body(0), OpArg::Input(2), OpArg::Input(3)],
        },
        OpNode {
            op: Op::Slice {
                rows: 1,
                columns: 2,
                first: 0,
                count: 2,
            },
            format: BF16,
            args: vec![OpArg::Body(1)],
        },
    ];
    let turn = [0.703_125; 2];
    let by = |got: [f64; 2]| {
        refused(&body, &[&[3.0; 2], &[0.0; 2], &turn, &turn], &[(2, &got)]).is_empty()
    };
    assert!(by([0.0, 1.406_25]) && by([2f64.powi(-20), 1.406_25]));
    assert!(!by([0.0625, 1.406_25]) && !by([0.0, 1.5]) && !by([1.406_25, 0.0]));
    // Of values that are given nothing is off, and there 0 is the only right result.
    let op = Op::Rotate {
        places: 1,
        heads: 1,
        dim: 2,
    };
    let alone = [OpNode {
        op: op.clone(),
        format: BF16,
        args: (0..3).map(OpArg::Input).collect(),
    }];
    let given = &exact(&alone, &[&[1.0; 2], &turn, &turn])[0];
    let rel = relation(&op, Elem::Bf16).expect("a rule");
    let judged = |first: f64| {
        let bytes: Vec<u8> = [first, 1.406_25]
            .iter()
            .flat_map(|x| Elem::Bf16.encode(*x))
            .collect();
        judge_node_by(rel, &op, Elem::Bf16, &bytes, given, &[], None).admissible
    };
    assert!(judged(0.0) && !judged(2f64.powi(-20)));
}

/// The norm of a row of 4 by input 1, not stored, times the SiLU of input 2.
fn normed_and_gated() -> [OpNode; 2] {
    let norm = Op::RmsNorm {
        places: 1,
        width: 4,
        eps_num: 1,
        eps_den: 1_000_000,
        offset: 0,
    };
    let gate = Op::GatedSilu { length: 4 };
    [
        OpNode {
            op: norm,
            format: BF16,
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        },
        OpNode {
            op: gate,
            format: BF16,
            args: vec![OpArg::Input(2), OpArg::Body(0)],
        },
    ]
}

/// **A norm that loses its smallest numbers before a gate makes them large again is right by its
/// own tolerance**: beside 2^57 the other values, scaled in f32, lie around the smallest number of
/// f32, and the weight of 2^16 and the gate of 1,000 come after. Judged over the exact norm the
/// results are off by many times the gate's units.
#[test]
fn a_norm_at_the_weight_edge_passes_through_its_gate() {
    let (big, weight) = (2f64.powi(57), 2f64.powi(16));
    let row = [
        big,
        1.5 * 2f64.powi(-95),
        2f64.powi(-94),
        -1.25 * 2f64.powi(-93),
    ];
    let (w, z) = ([weight; 4], [1000.0, 1000.0, 3.0, 1000.0]);
    let by_f32 = |scaled: fn(f32, f32) -> f32, gated: fn(f32, f32) -> f32| -> Vec<f64> {
        let x = row.map(|x| x as f32);
        let root = 1.0 / (x.iter().map(|x| x * x).sum::<f32>() / 4.0 + 1e-6).sqrt();
        x.iter()
            .zip(z)
            .map(|(x, z)| f64::from(gated(scaled(*x, root) * weight as f32, z as f32)))
            .collect()
    };
    let silu = |n: f32, z: f32| n * (z / (1.0 + (-z).exp()));
    let by = |got: &[f64]| refused(&normed_and_gated(), &[&row, &w, &z], &[(1, got)]).is_empty();
    let right = by_f32(|x, root| x * root, silu);
    assert!(by(&right), "{right:?}");
    // So the case is one: the third value is far off by the exact norm.
    let exact_norm = &exact(&normed_and_gated(), &[&row, &w, &z])[1];
    let off = right
        .iter()
        .zip(&exact_norm.values)
        .map(|(got, x)| ((got - x) / x).abs())
        .fold(0.0, f64::max);
    assert!(off > 0.05, "{off}");
    assert!(!by(&by_f32(|x, root| x * root, |n, _| n)), "no gate");
    assert!(
        !by(&by_f32(|x, root| x * root, |n, z| n / (1.0 + (-z).exp()))),
        "the sigmoid alone"
    );
    assert!(!by(&by_f32(|x, _| x, silu)), "no norm");
    assert!(
        !by(&right.iter().map(|x| 1.05 * x).collect::<Vec<_>>()),
        "a twentieth more"
    );
}

/// Whether the pair `stored` is right for a norm that gives `held` to within 2^-20 and a turn by
/// `cos` and `sin`.
fn right(held: [f64; 2], [cos, sin]: [f64; 2], stored: [f64; 2]) -> Result<(), String> {
    let norm = Op::RmsNorm {
        places: 1,
        width: 2,
        eps_num: 1,
        eps_den: 1_000_000,
        offset: 1,
    };
    let turn = Op::Rotate {
        places: 1,
        heads: 1,
        dim: 2,
    };
    let body = [
        OpNode {
            op: norm,
            format: BF16,
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        },
        OpNode {
            op: turn,
            format: BF16,
            args: vec![OpArg::Body(0), OpArg::Input(2), OpArg::Input(3)],
        },
    ];
    // Of a row of ones the norm gives 1 + w.
    let weight = held.map(|x| x - 1.0);
    let wrong = refused(
        &body,
        &[&[1.0; 2], &weight, &[cos; 2], &[sin; 2]],
        &[(1, &stored)],
    );
    if wrong.is_empty() {
        Ok(())
    } else {
        Err("refused".to_string())
    }
}

/// What a kernel stores that holds `x` and `y` in f32, rounds `y s` and `x s` in f32 and fuses the
/// other product, or the other way round.
fn kernel([x, y]: [f64; 2], [cos, sin]: [f64; 2], other: bool) -> [f64; 2] {
    let [x, y, c, s] = [x, y, cos, sin].map(|v| v as f32);
    let sums = if other {
        [y.mul_add(-s, x * c), x.mul_add(s, y * c)]
    } else {
        [x.mul_add(c, -(y * s)), y.mul_add(c, x * s)]
    };
    sums.map(|v| Elem::Bf16.round(f64::from(v)))
}

/// Pairs and angles for which the kernel's first or second sum is 0: in the first four the one
/// number of a pair is up to 2^24 times the other, and the last two have equal sizes.
#[test]
fn a_turn_that_is_stored_as_0_is_right() {
    let cases: [([f64; 2], [f64; 2], bool); 6] = [
        (
            [0.13093002140522003, 2.9704020562348887e-05],
            [0.00022686943702865392, 1.0],
            true,
        ),
        (
            [13.468216896057129, 0.0003825011954177171],
            [2.8400285373209044e-05, 1.0],
            true,
        ),
        (
            [0.3950634300708771, 3.296498007898663e-08],
            [8.34422451134742e-08, 1.0],
            true,
        ),
        (
            [1.525217703601811e-05, 0.45207151770591736],
            [1.0, 3.3738415368134156e-05],
            false,
        ),
        // A corner case of the kernel tests: equal numbers, equal cosine and sine.
        ([1.0, 1.0], [0.703_125, 0.703_125], false),
        // The second sum cancels.
        ([1.0, -1.0], [0.703_125, 0.703_125], false),
    ];
    for (held, table, other) in cases {
        let stored = kernel(held, table, other);
        assert!(stored.contains(&0.0), "{held:?} {table:?}: {stored:?}");
        assert_eq!(
            right(held, table, stored),
            Ok(()),
            "{held:?} {table:?}: {stored:?}"
        );
        // The other sum off by a sixteenth of itself is beyond what the norm and the turn allow
        // together.
        let wrong = stored.map(|x| Elem::Bf16.round(x * 1.0625));
        assert!(
            right(held, table, wrong).is_err(),
            "{held:?} {table:?}: {wrong:?} is taken"
        );
        // And so is the larger sum stored as 0 too.
        assert!(
            right(held, table, [0.0, 0.0]).is_err(),
            "{held:?} {table:?}: two zeros are taken"
        );
    }
}

/// **A kernel that stores 0 where the exact sum is far from it is refused**, in either place,
/// beside the right other sum.
#[test]
fn a_0_in_the_place_of_another_sum_is_refused() {
    let table = [0.703_125, 0.703_125];
    for held in [[1.0, 0.25], [-0.5, 2.0], [3.0, 3e-5]] {
        let sums = kernel(held, table, false);
        assert_eq!(right(held, table, sums), Ok(()), "{held:?}: {sums:?}");
        for wrong in [[0.0, sums[1]], [sums[0], 0.0]] {
            assert!(
                right(held, table, wrong).is_err(),
                "{held:?}: {wrong:?} is taken for {sums:?}"
            );
        }
    }
}

/// The kernel tests' case of a norm's weight edge: normed values below f32's normal range, turned
/// by the large numbers that a corner's table holds.
#[test]
fn a_turn_of_tiny_numbers_by_a_large_table_is_right() {
    let (held, table) = ([f64::from(4.5919e-41f32); 2], [5.497_558_138_88e12; 2]);
    let stored = kernel(held, table, false);
    assert!(
        stored[0] == 0.0 && (4e-28..6e-28).contains(&stored[1]),
        "{stored:?}"
    );
    assert_eq!(right(held, table, stored), Ok(()), "{stored:?}");
    // Of a norm that may be off by the smallest unit of bf16, 9e-41, this is too much.
    assert!(right(held, table, [0.0, 1e-26]).is_err());
}

/// **DeepSeek's norm is held to two units**, and a norm of any other width to a unit and its row's
/// share: a small number beside a large one, three units off, is refused in the one and taken in
/// the other.
#[test]
fn deepseeks_norm_gets_no_share_of_its_row() {
    let by = |width: usize, units: f64| {
        let op = Op::RmsNorm {
            places: 1,
            width,
            eps_num: 1,
            eps_den: 1_000_000,
            offset: 0,
        };
        let body = [OpNode {
            op: op.clone(),
            format: BF16,
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        }];
        let x: Vec<f64> = (0..width).map(|i| if i == 0 { 8.0 } else { 0.5 }).collect();
        let value = exact(&body, &[&x, &vec![1.0; width]]).remove(0);
        let mut got: Vec<f64> = value.values.iter().map(|x| Elem::Bf16.round(*x)).collect();
        got[1] += units * Elem::Bf16.ulp(got[1]);
        let bytes: Vec<u8> = got.iter().flat_map(|x| Elem::Bf16.encode(*x)).collect();
        judge_node_by(
            relation(&op, Elem::Bf16).expect("a rule"),
            &op,
            Elem::Bf16,
            &bytes,
            &value,
            &[],
            None,
        )
        .admissible
    };
    assert_eq!([by(2048, 1.0), by(2048, 3.0)], [true, false]);
    assert_eq!([by(2047, 3.0), by(2047, 40.0)], [true, false]);
}

/// **A hidden number beside the middle of two FP8 codes may get either, and no other number may.**
/// The group's largest number is 1, so its scale is 1/256; there 100 is the middle between the
/// codes of 96 and 104, 98 is nearer to 96 by 2, and two roundings of a sum move them by less
/// than 1.
#[test]
fn a_hidden_code_may_tip_only_beside_a_middle() {
    let quantizer = quant::Quant {
        places: 1,
        width: 4,
        group: 4,
        scale_form: 1,
        least: crate::oracle::quant::LEAST_POWER,
    };
    let body = [
        add(4, [OpArg::Input(0), OpArg::Input(1)]),
        copy(Op::QuantFp8(quantizer), &[OpArg::Body(0)]),
        // A copy that an output holds would not be asked, so a sum with nothing holds what the
        // codes are.
        add(4, [OpArg::Body(1), OpArg::Input(1)]),
    ];
    let of = |n: f64| n / 256.0;
    let sum = [1.0, of(100.0), of(98.0), 0.0];
    let by = |a: f64, b: f64| {
        refused(&body, &[&sum, &[0.0; 4]], &[(2, &[1.0, of(a), of(b), 0.0])]).is_empty()
    };
    assert!(by(96.0, 96.0) && by(104.0, 96.0));
    assert!(
        !by(96.0, 104.0),
        "the next code of a number that cannot tip"
    );
    assert!(
        !by(88.0, 96.0) && !by(112.0, 96.0) && !by(96.0, 88.0),
        "the code on the other side, and two codes away"
    );
    assert!(!by(-96.0, 96.0), "the other sign");
}

/// A group's scale as computed moves with the group's largest number alone, and every number of the
/// group by the same share.
#[test]
fn a_hidden_groups_scale_moves_with_its_largest_number() {
    let q = quant::Quant {
        places: 1,
        width: 4,
        group: 4,
        scale_form: 0,
        least: crate::oracle::quant::LEAST_POWER,
    };
    let x = [448.0, 96.0, 97.0, 1.0];
    let room = quant::reach(q, &x, &[4.48, 0.0, 0.0, 0.0]).expect("a reach");
    // The scale is 1 and may be off by a hundredth. 97 is far from the middle of 96 and 104, and
    // keeps its code.
    let numbers = [448.0, 96.0, 96.0, 1.0];
    for ((middle, within), number) in room.middle.iter().zip(&room.within).zip(numbers) {
        assert!(
            (within - number / 100.0).abs() < 1e-9 * number,
            "{within} for {number}"
        );
        assert!(
            (middle - number).abs() < 1e-9 * number,
            "{middle} for {number}"
        );
    }
    let still = quant::reach(q, &x, &[0.0; 4]).expect("a reach");
    assert_eq!(
        (still.middle, still.within),
        (numbers.to_vec(), vec![0.0; 4])
    );
    // A number below 0 is moved as its size is, and one that may pass 0 may be of either sign.
    let below =
        quant::reach(q, &[448.0, -97.0, 0.25, 1.0], &[0.0, 3.5, 0.5, 0.0]).expect("a reach");
    assert_eq!((below.middle[1], below.within[1]), (-100.0, 4.0));
    assert_eq!((below.middle[2], below.within[2]), (0.25, 0.5));
}

/// **A right kernel that divides in 32 bits takes the other code at the exact middle of two**, over
/// a plain input: 0.80859375 is three quarters of the group's largest number, so 336 over its
/// scale, between 320 and 352. The exact quantizer takes the even code, 320; the H100's kernel
/// multiplies by one over the scale and gets 352.
#[test]
fn a_hidden_quantizer_over_an_input_may_take_either_code_at_a_middle() {
    let quantizer = quant::Quant {
        places: 1,
        width: 4,
        group: 4,
        scale_form: 0,
        least: crate::oracle::quant::LEAST_POWER,
    };
    let (product, _) = Op::from_attributes("coral/matmul", &[1, 1, 4, 0]).expect("words");
    let body = [
        copy(Op::QuantFp8(quantizer), &[OpArg::Input(0)]),
        OpNode {
            op: product,
            format: BF16,
            args: vec![OpArg::Body(0), OpArg::Input(1)],
        },
    ];
    let x = [1.078_125, 0.808_593_75, 0.0, 0.0];
    let scale = x[0] as f32 / 448.0;
    let taken = Elem::E4m3.round(f64::from(x[1] as f32 * (1.0 / scale)));
    assert_eq!(
        (taken, quant::as_stored(quantizer, &x).expect("codes")[1]),
        (352.0, 320.0 * f64::from(scale))
    );
    let outputs = [crate::unit::UnitOutput {
        of: OpArg::Body(1),
        elem: Elem::Bf16,
    }];
    let by = |code: f64| {
        let stored = Elem::Bf16.encode(code * f64::from(scale));
        let inputs = crate::unit::UnitInputs::of_tensors(&[&x, &[0.0, 1.0, 0.0, 0.0]]);
        let item = crate::unit::UnitItem {
            number: 0,
            inputs,
            stored: vec![&stored],
        };
        crate::unit::judge(&body, &outputs, &[item]).expect("judged")[0].right()
    };
    assert!(by(320.0) && by(352.0), "either code of a middle");
    assert!(!by(288.0) && !by(384.0), "and no other");
}

/// **Every exact middle that two bf16 numbers can make**, one the group's largest: the code on
/// either side is within reach, the code that the 32-bit kernel takes is one of them, and the next
/// code on each side is out of reach.
#[test]
fn both_codes_of_every_exact_middle_are_within_reach_and_no_third() {
    let q = quant::Quant {
        places: 1,
        width: 2,
        group: 2,
        scale_form: 0,
        least: crate::oracle::quant::LEAST_POWER,
    };
    let (mut middles, mut tipped) = (0, 0);
    for a in 128..256u32 {
        for (b, half) in (128..256u32).flat_map(|b| [1u32, 2, 4, 8].map(|half| (b, half))) {
            let (largest, x) = (f64::from(a) / 128.0, f64::from(b) / 128.0 / f64::from(half));
            if x > largest {
                continue;
            }
            let quotient = x * 448.0 / largest;
            // The rounding goes through 32 bits, so a smaller step than this would be none; no
            // other quotient of these is as near to a middle.
            let round = |by: f64| Elem::E4m3.round(quotient * (1.0 + by * 1e-6));
            let (low, high) = (round(-1.0), round(1.0));
            if low == high {
                continue;
            }
            middles += 1;
            let scale = largest as f32 / 448.0;
            let taken = Elem::E4m3.round(f64::from(x as f32 * (1.0 / scale)));
            assert!(taken == low || taken == high, "{x} beside {largest}");
            tipped += usize::from(
                taken * f64::from(scale) != quant::as_stored(q, &[largest, x]).expect("codes")[1],
            );
            let of = quant::reach(q, &[largest, x], &quant::moves(&[largest, x], None))
                .expect("a reach");
            let reached = |code: f64| {
                (code * largest / 448.0 - of.middle[1]).abs() <= of.within[1] * (1.0 + 1e-12)
            };
            // The room beside the two codes is the roundings' and no more: their own distance, and
            // 1/2^21 of the larger.
            let apart = (high - low) * largest / 448.0 / 2.0;
            assert!(
                of.within[1] - apart <= high * largest / 448.0 / f64::from(1 << 21),
                "{x} beside {largest}: {of:?}"
            );
            assert!(
                reached(low) && reached(high),
                "{x} beside {largest}: {of:?}"
            );
            let (below, above) = (Elem::E4m3.round(low * 0.93), Elem::E4m3.round(high * 1.07));
            // Above 448 there is no code.
            assert!(below < low && (above > high || high == 448.0));
            assert!(
                !reached(below) && (high == 448.0 || !reached(above)),
                "{x} beside {largest}: {of:?}"
            );
        }
    }
    println!("exact middles: {middles}, taken otherwise by the 32-bit kernel: {tipped}");
    assert!(middles > 100 && tipped > 0);
}

/// A move that is no number, infinite or below 0 is an error, and never an interval of nothing.
#[test]
fn a_move_that_is_no_size_is_refused() {
    let q = quant::Quant {
        places: 1,
        width: 2,
        group: 2,
        scale_form: 0,
        least: crate::oracle::quant::LEAST_POWER,
    };
    for wrong in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(quant::reach(q, &[1.0, 0.5], &[0.0, wrong])
            .expect_err("refused")
            .contains("the move of input 1"));
    }
}

/// **A hidden norm that has a line by its sizes is refused by name**: DeepSeek's of 2,048 numbers
/// in front of a sum. One of another width is judged.
#[test]
fn a_hidden_norm_with_a_line_by_its_sizes_is_refused_by_name() {
    let by = |width: usize| {
        let norm = Op::RmsNorm {
            places: 1,
            width,
            eps_num: 1,
            eps_den: 1_000_000,
            offset: 0,
        };
        let body = [
            OpNode {
                op: norm,
                format: BF16,
                args: vec![OpArg::Input(0), OpArg::Input(1)],
            },
            add(width, [OpArg::Body(0), OpArg::Input(1)]),
        ];
        let ones = vec![1.0; width];
        let right = exact(&body, &[&ones, &ones]);
        let plan = OverStored::of(&body, &[None, BF16]).expect("a hidden step");
        let input = |_: usize| {
            Members(vec![Term {
                values: &ones,
                bounds: &[],
            }])
        };
        let held = [None, Some(right[1].values.clone())];
        plan.results(
            &body,
            &input,
            &|j| Some(right[j].item(0, 1)),
            &held,
            (Again::Own, None),
        )
        .map(|_| ())
    };
    assert!(by(2048)
        .expect_err("refused")
        .contains("a line by its sizes"));
    assert!(by(1024).is_ok());
}

/// **A GELU behind a sum that no output holds**: a kernel that rounds the sum once more passes, and
/// the form with the error function falls where the function is nearly flat, where a bound by the
/// steepest slope anywhere would let it pass. The distance is no less than what any number within
/// the move does.
#[test]
fn a_gelu_behind_a_hidden_sum_is_told_from_its_other_form() {
    let gelu = OpNode {
        op: Op::GeluTanh { length: 3 },
        format: BF16,
        args: vec![OpArg::Body(0)],
    };
    let body = [add(3, [OpArg::Input(0), OpArg::Input(1)]), gelu];
    let (x, bias) = ([-3.5, -4.0, 1.5], [0.007_812_5, 0.011_718_75, 0.003_906_25]);
    let of = |x: &[f64]| gelu_mul(x, &vec![1.0; x.len()]).expect("values").values;
    let sums: Vec<f64> = x.iter().zip(bias).map(|(x, b)| x + b).collect();
    let rounded: Vec<f64> = sums.iter().map(|x| Elem::Bf16.round(*x)).collect();
    assert_ne!(sums, rounded);
    assert!(refused(&body, &[&x, &bias], &[(1, &of(&sums))]).is_empty());
    assert!(refused(&body, &[&x, &bias], &[(1, &of(&rounded))]).is_empty());
    // `x (1 + erf(x / sqrt 2)) / 2` at -3.4921875, by its series in 40 digits.
    let mut other = of(&sums);
    other[0] = -8.365_2e-4;
    assert_eq!(refused(&body, &[&x, &bias], &[(1, &other)]), [1]);
    for i in -900..900 {
        let (x, m) = (f64::from(i) / 100.0, 0.031_25);
        let far = gelu_moves(&[x], &[m]).expect("a distance")[0];
        let at = of(&[x])[0];
        let most = (-8..=8)
            .map(|k| (of(&[x + m * f64::from(k) / 8.0])[0] - at).abs())
            .fold(0.0, f64::max);
        assert!(
            most <= far + 1e-15 && far <= GELU_MAX_SLOPE * m,
            "{x}: {most} {far}"
        );
    }
}

/// **A copied number that is none is the same number if what is stored is none**: a port that a row
/// leaves as it is holds any bits. A number in its place is refused.
#[test]
fn a_copy_of_no_number_is_a_copy() {
    let scale = OpNode {
        op: Op::Scale {
            length: 2,
            num: 1,
            den: 2,
        },
        format: BF16,
        args: vec![OpArg::Input(0)],
    };
    let both = copy(
        Op::Concat {
            places: 1,
            widths: vec![2, 2],
        },
        &[OpArg::Input(1), OpArg::Body(0)],
    );
    let body = [scale, both];
    let copied = |got: [f64; 2]| {
        let value = Value {
            also: vec![0.0, 0.0, 1.0, 1.0],
            ..Value::exact(vec![f64::NAN, 2.0, 1.5, 1.0])
        };
        let plan = OverStored::of(&body, &[None, BF16]).expect("a hidden step");
        plan.wrong_copy(&body, 1, &value, Elem::Bf16, &[got[0], got[1], 1.5, 1.0])
    };
    assert_eq!(copied([f64::NAN, 2.0]), None);
    assert_eq!(copied([0.0, 2.0]), Some(0), "a number for none");
    assert_eq!(copied([f64::NAN, 2.5]), Some(1), "another number");
    assert_eq!(copied([f64::NAN, f64::NAN]), Some(1), "none for a number");
}
