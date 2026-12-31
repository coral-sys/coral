//! The oracle's wiring: every op of the op table has an oracle op of the same id, read from its
//! words; a body reads earlier nodes unrounded (the add+norm's norm reads the exact sum); malformed
//! words and bodies are refused.
use super::*;
use crate::judge::ops::OPS;
use crate::judge::relation::{OutMatch, Relation};
use crate::judge::stored::Elem;
use crate::judge::{judge_by, Observed};

/// One op of each kind, read from its words as a plan states them.
fn every_op() -> Vec<Op> {
    [
        ("coral/lookup", &[2u64, 3, 2][..]),
        ("coral/lookup-rows", &[2, 3, 2, 3][..]),
        ("coral/matmul", &[1, 2, 2, 0][..]),
        ("coral/rms-norm", &[1, 2, 1, 100_000, 0][..]),
        ("coral/rms-norm-plus-one", &[1, 2, 1, 1_000_000, 0][..]),
        ("coral/scale", &[2, 3, 2, 0][..]),
        ("coral/add", &[2, 2, 0][..]),
        ("coral/gated-silu", &[2, 1][..]),
        ("coral/gated-gelu-tanh", &[2, 1][..]),
        ("coral/rotate", &[1, 1, 4, 0][..]),
        ("coral/attention", &[1, 2, 1, 4, 1, 0, 0, 0][..]),
        ("coral/mla-attend-latent", &[1, 2, 4, 2, 8, 3, 5, 4, 0][..]),
        ("coral/attention-scaled", &[1, 2, 1, 4, 2, 3, 0, 0, 5][..]),
        ("coral/slice", &[1, 4, 1, 2][..]),
        ("coral/concat", &[2, 2, 1][..]),
        ("coral/repeat-slice", &[4, 1, 2, 2][..]),
        ("coral/sample", &[2][..]),
        ("coral/feed-word", &[2][..]),
        ("coral/rope-cos", &[1, 4, 10_000, 0, 0, 0, 0, 0, 0][..]),
        ("coral/rope-sin", &[1, 4, 500_000, 1, 8, 1, 4, 8192, 1][..]),
        ("coral/conv-step", &[2, 3, 0][..]),
        ("coral/conv-shift", &[2, 3][..]),
        ("coral/gated-delta", &[2, 4, 3, 5, 1, 1_000_000][..]),
        ("coral/gated-delta-read", &[2, 4, 3, 5, 1, 1_000_000, 0][..]),
        ("coral/gated-sigmoid", &[2, 3, 0][..]),
        ("coral/expert-choice", &[4, 2, 0, 1, 1][..]),
        ("coral/expert-weights", &[4, 2, 0, 1, 1, 1, 0][..]),
        ("coral/expert-product", &[4, 2, 3, 5, 0, 0, 4, 2, 0][..]),
        ("coral/expert-sum", &[2, 3, 0][..]),
        ("coral/quant-fp8-e4m3", &[1, 4, 2, 0][..]),
        ("coral/turn-cos", &[1, 2, 1][..]),
        ("coral/turn-sin", &[1, 2, 1][..]),
        ("coral/rotate-pairs", &[1, 2, 4, 0][..]),
        ("coral/affine", &[4, 2, 255, 255, 0][..]),
        ("coral/swap-axes", &[1, 2, 3, 2][..]),
        ("coral/layer-norm", &[2, 4, 1, 1_000_000, 0][..]),
        ("coral/gelu-tanh", &[4, 0][..]),
        ("coral/mean-rows", &[2, 2, 3, 0][..]),
        ("coral/lookup-or-auxiliary", &[4, 3, 3, 2, 2, 0][..]),
    ]
    .iter()
    .map(|(id, w)| Op::from_attributes(id, w).expect("well-formed words").0)
    .collect()
}

/// The words read back to the op and its output format; malformed words are refused by name.
#[test]
fn words_read_back_to_the_op_and_its_format() {
    let (op, fmt) =
        Op::from_attributes("coral/rms-norm", &[3, 4096, 1, 100_000, 1][..]).expect("ok");
    assert_eq!(
        op,
        Op::RmsNorm {
            places: 3,
            width: 4096,
            eps_num: 1,
            eps_den: 100_000,
            offset: 0
        }
    );
    assert_eq!(fmt, Some(Elem::F32));
    assert_eq!(
        Op::from_attributes("coral/lookup", &[1, 8, 2][..])
            .expect("ok")
            .1,
        None,
        "an exact op has no format word"
    );
    assert_eq!(
        Op::from_attributes("coral/concat", &[2, 3, 1][..])
            .expect("ok")
            .0
            .arity(),
        2,
        "one width an input"
    );
    for (id, w) in [
        ("coral/matmul", &[1u64, 2, 2, 2][..]),
        ("coral/matmul", &[1, 2, 2][..]),
        ("coral/matmul", &[0, 2, 2, 0][..]),
        ("coral/attention", &[1, 2, 1, 4, 1, 3, 0, 0][..]),
        ("coral/mla-attend-latent", &[1, 2, 4, 2, 8, 3, 5, 4][..]),
        ("coral/mla-attend-latent", &[1, 2, 4, 2, 8, 3, 5, 4, 2][..]),
        ("coral/mla-attend-latent", &[1, 2, 4, 2, 8, 3, 0, 4, 0][..]),
        ("coral/mla-attend-latent", &[1, 2, 4, 2, 8, 3, 5, 0, 0][..]),
        ("coral/mla-attend-latent", &[1, 2, 4, 0, 8, 3, 5, 4, 0][..]),
        ("coral/attention-scaled", &[1, 2, 1, 4, 1, 0, 0, 0, 4][..]),
        ("coral/concat", &[2][..]),
        (
            "coral/rope-cos",
            &[1, 128, 500_000, 1, 8, 4, 1, 8192, 0][..],
        ),
        ("coral/rope-sin", &[1, 128, 500_000, 0, 8, 0, 0, 0, 0][..]),
        ("coral/repeat-slice", &[4, 3, 2, 1][..]),
        ("sample", &[2][..]),
        ("coral/sample", &[0][..]),
        ("coral/sample", &[1 << 23][..]),
        ("coral/feed-word", &[0][..]),
        ("coral/feed-word", &[1 << 23][..]),
        ("coral/rope-sin", &[1, 127, 500_000, 0, 0, 0, 0, 0, 0][..]),
        ("coral/conv-step", &[2, 0, 0][..]),
        ("coral/conv-shift", &[2, 3, 0][..]),
        ("coral/gated-delta", &[3, 4, 3, 5, 1, 1_000_000][..]),
        ("coral/gated-delta", &[0, 4, 3, 5, 1, 1_000_000][..]),
        ("coral/gated-delta", &[2, 4, 3, 5, 1, 0][..]),
        ("coral/gated-delta-read", &[2, 4, 3, 5, 1, 1_000_000][..]),
        ("coral/turn-cos", &[1, 0, 1][..]),
        ("coral/rotate-pairs", &[1, 2, 5, 0][..]),
        ("coral/gated-sigmoid", &[2, 3][..]),
        ("coral/gated-sigmoid", &[2, 0, 0][..]),
        ("coral/gated-sigmoid", &[2, 3, 2][..]),
        ("coral/affine", &[4, 2, 255, 0, 0][..]),
        ("coral/swap-axes", &[1, 2, 3][..]),
        ("coral/layer-norm", &[2, 4, 1, 0, 0][..]),
        ("coral/gelu-tanh", &[0, 0][..]),
        ("coral/mean-rows", &[2, 0, 3, 0][..]),
        ("coral/lookup-or-auxiliary", &[4, 3, 3, 2, 0, 0][..]),
    ] {
        assert!(Op::from_attributes(id, w).is_err(), "{id} {w:?}");
    }
}

#[test]
fn every_judged_op_has_an_oracle_and_every_oracle_op_is_judged() {
    let ids: Vec<&str> = every_op().iter().map(Op::id).collect();
    for e in OPS {
        assert!(ids.contains(&e.id), "{}: no oracle op", e.id);
    }
    for id in &ids {
        assert!(
            OPS.iter().any(|e| e.id == *id),
            "{id}: an oracle op the op table does not judge"
        );
    }
}

/// **A wrong-oracle control through the judge**: the right oracle's value, stored as the kernel's
/// output, passes op `id`'s relation against the right oracle and is refused against the wrong one.
pub(crate) fn wrong_oracle_refused(id: &str, right: &Value, wrong: &Value) {
    let rel = crate::judge::ops::entry(id)
        .expect("a judged op")
        .rule
        .at(Elem::Bf16)
        .expect("bf16 is floating");
    let enc = |v: &[f64]| -> Vec<u8> { v.iter().flat_map(|&x| Elem::Bf16.encode(x)).collect() };
    let got = enc(&right.values);
    let judged = |r: &Value| match rel {
        Relation::Exact => judge_by(
            rel,
            &Observed::Bytes {
                got: &got,
                want: &enc(&r.values),
                claimed: None,
            },
        ),
        Relation::Within { .. } => judge_by(
            rel,
            &Observed::Values {
                got: &got,
                exact: &r.values,
                bounds: &r.bounds,
                also: &r.also,
                other: &[],
                row: 0,
                claimed: None,
            },
        ),
        Relation::Latent { .. } | Relation::Choice => {
            panic!("{id}: a discrete op has its own control")
        }
    };
    let ok = judged(right);
    assert!(
        ok.admissible,
        "{id}: the right oracle's own output: {:?}",
        ok.refusal
    );
    assert!(
        !judged(wrong).admissible,
        "{id}: the wrong oracle was not caught"
    );
}

/// **The add+norm reads the exact sum** (an unstored intermediate stays unrounded): `1 + 2^-9`
/// stores in bf16 as 1, and the body's norm is the norm of the exact sum, not of the stored one.
#[test]
fn a_body_reads_an_earlier_node_unrounded() {
    let a = [1.0, 1.0];
    let b = [2f64.powi(-9), 0.0];
    let w = [1.0, 1.0];
    let body = vec![
        OpNode {
            op: Op::Add {
                length: 2,
                count: 2,
            },
            format: None,
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        },
        OpNode {
            op: Op::RmsNorm {
                places: 1,
                width: 2,
                eps_num: 1,
                eps_den: 1 << 53,
                offset: 0,
            },
            format: None,
            args: vec![OpArg::Body(0), OpArg::Input(2)],
        },
    ];
    let out = evaluate(&body, &[&[&a[..]], &[&b[..]], &[&w[..]]]).expect("a well-formed body");
    let s = 1.0 + 2f64.powi(-9);
    assert_eq!(out[0].values, vec![s, 1.0]);
    assert_eq!(Elem::Bf16.round(s), 1.0, "the stored sum loses 2^-9");
    let ms = (s * s + 1.0) / 2.0 + 2f64.powi(-53);
    let y0 = s / ms.sqrt();
    assert!(
        (out[1].values[0] - y0).abs() <= 4.0 * sum::U * y0,
        "{} vs {y0}",
        out[1].values[0]
    );
    assert_ne!(
        out[1].values[0], 1.0,
        "the norm of the stored sum [1, 1] would give exactly 1"
    );
}

#[test]
fn malformed_bodies_are_refused() {
    let x = [1.0, 2.0];
    let add = Op::Add {
        length: 2,
        count: 2,
    };
    let late = vec![OpNode {
        op: add.clone(),
        format: None,
        args: vec![OpArg::Body(0), OpArg::Input(0)],
    }];
    assert!(
        evaluate(&late, &[&[&x[..]]]).is_err(),
        "a node reading itself"
    );
    let missing = vec![OpNode {
        op: add.clone(),
        format: None,
        args: vec![OpArg::Input(0), OpArg::Input(3)],
    }];
    assert!(
        evaluate(&missing, &[&[&x[..]]]).is_err(),
        "an input that is not there"
    );
    let arity = vec![OpNode {
        op: add.clone(),
        format: None,
        args: vec![OpArg::Input(0)],
    }];
    assert!(
        evaluate(&arity, &[&[&x[..]]]).is_err(),
        "one operand for a two-operand add"
    );
    let shape = vec![OpNode {
        op: add.clone(),
        format: None,
        args: vec![OpArg::Input(0), OpArg::Input(1)],
    }];
    assert!(
        evaluate(&shape, &[&[&x[..]], &[&[1.0][..]]]).is_err(),
        "a length the words do not fix"
    );
    let members = vec![OpNode {
        op: add.clone(),
        format: None,
        args: vec![OpArg::Input(0), OpArg::Input(0)],
    }];
    assert!(
        evaluate(&members, &[&[&x[..], &x[..]]]).is_err(),
        "two members where the op reads one tensor"
    );
    // A gate in GELU's form takes exact operands only: an earlier node's bounded value is refused.
    let tiny = [2f64.powi(-60), 0.0];
    let bounded = vec![
        OpNode {
            op: add,
            format: None,
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        },
        OpNode {
            op: Op::GatedGelu { length: 2 },
            format: None,
            args: vec![OpArg::Body(0), OpArg::Input(0)],
        },
    ];
    let e = evaluate(&bounded, &[&[&x[..]], &[&tiny[..]]])
        .expect_err("x + 2^-60 rounds, so its bound is not 0");
    assert!(e.contains("error bound"), "{e}");
}

#[test]
fn int_at_takes_only_exact_integers() {
    assert_eq!(int_at(-3.0), Ok(-3));
    assert!(int_at(1.5).is_err());
    assert!(int_at(f64::NAN).is_err());
    assert!(int_at(1e17).is_err());
}

/// The relation names every wrong-oracle control reads: an exact op is exact, the rest within their
/// class.
#[test]
fn controls_judge_through_the_op_table() {
    assert_eq!(
        crate::judge::ops::entry("coral/concat").map(|e| e.rule),
        Some(crate::judge::ops::OpRule::Exact)
    );
    assert!(matches!(
        crate::judge::ops::entry("coral/matmul").map(|e| e.rule),
        Some(crate::judge::ops::OpRule::Within {
            matching: OutMatch::Approximate,
            ..
        })
    ));
}

/// **f32 storage** (the CPU kernels' outputs): the same op rule at the f32 format judges an f32
/// output, the f32 rounding of the right value passes, one f32 step per 2^-8 of the row off is
/// refused, and so is the wrong oracle.
#[test]
fn an_f32_output_is_judged_at_the_f32_format() {
    let right = dense::rms_norm(
        &Term {
            values: &[3.0, 4.0],
            bounds: &[],
        },
        &[1.0, 2.0],
        2,
        7,
        2,
        0,
    )
    .expect("ok");
    let wrong = dense::rms_norm(
        &Term {
            values: &[3.0, 4.0],
            bounds: &[],
        },
        &[2.0, 3.0],
        2,
        7,
        2,
        0,
    )
    .expect("ok");
    let rel = crate::judge::ops::entry("coral/rms-norm")
        .expect("judged")
        .rule
        .at(Elem::F32)
        .expect("floating");
    let enc = |v: &[f64]| -> Vec<u8> { v.iter().flat_map(|&x| Elem::F32.encode(x)).collect() };
    let got = enc(&right.values);
    let at = |r: &Value, g: &[u8]| {
        judge_by(
            rel,
            &Observed::Values {
                got: g,
                exact: &r.values,
                bounds: &r.bounds,
                also: &[],
                other: &[],
                row: 0,
                claimed: None,
            },
        )
    };
    assert!(at(&right, &got).admissible);
    assert!(!at(&wrong, &got).admissible);
    // Past the row term: 2^-8 of the row's largest value (2) plus one f32 ulp, then a little more.
    let off = right.values[0] + 2.0 / 256.0 * 1.01;
    assert!(
        !at(&right, &enc(&[off, right.values[1]])).admissible,
        "outside the f32 allowance"
    );
}

/// Each op's row is the one its `rel` names.
#[test]
fn each_op_states_its_row() {
    let rows: Vec<(&str, u64)> = every_op().iter().map(|o| (o.id(), o.row_len())).collect();
    assert_eq!(
        rows,
        vec![
            ("coral/lookup", 2),
            ("coral/lookup-rows", 2),
            ("coral/matmul", 2),
            ("coral/rms-norm", 2),
            ("coral/rms-norm-plus-one", 2),
            ("coral/scale", 2),
            ("coral/add", 2),
            ("coral/gated-silu", 2),
            ("coral/gated-gelu-tanh", 2),
            ("coral/rotate", 4),
            ("coral/attention", 8),
            ("coral/mla-attend-latent", 6),
            ("coral/attention-scaled", 8),
            ("coral/slice", 2),
            ("coral/concat", 3),
            ("coral/repeat-slice", 2),
            ("coral/sample", 2),
            ("coral/feed-word", 1),
            ("coral/rope-cos", 4),
            ("coral/rope-sin", 4),
            ("coral/conv-step", 2),
            ("coral/conv-shift", 2),
            ("coral/gated-delta", 15),
            ("coral/gated-delta-read", 5),
            ("coral/gated-sigmoid", 3),
            ("coral/expert-choice", 2),
            ("coral/expert-weights", 2),
            ("coral/expert-product", 5),
            ("coral/expert-sum", 3),
            ("coral/quant-fp8-e4m3", 2),
            ("coral/turn-cos", 2),
            ("coral/turn-sin", 2),
            ("coral/rotate-pairs", 4),
            ("coral/affine", 4),
            ("coral/swap-axes", 2),
            ("coral/layer-norm", 4),
            ("coral/gelu-tanh", 4),
            ("coral/mean-rows", 3),
            ("coral/lookup-or-auxiliary", 3),
        ]
    );
}

/// **A node judged end to end** (`judge_node_by`): a matmul's bf16 output passes and a planted cell
/// is refused at its row; a lookup and a repeat-slice are compared byte for byte; and with no
/// digest pinned, `judge_node` refuses by name.
#[test]
fn a_node_is_judged_from_its_value_and_operands() {
    use crate::judge::relation::{planted_wrong_value, ToleranceClass};
    let (mm, fmt) = Op::from_attributes("coral/matmul", &[2, 2, 2, 0][..]).expect("ok");
    let out = fmt.expect("a format word");
    let (x, w) = ([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]);
    let v = node(
        &mm,
        &[
            Members(vec![Term {
                values: &x,
                bounds: &[],
            }]),
            Members(vec![Term {
                values: &w,
                bounds: &[],
            }]),
        ],
    )
    .expect("ok");
    let got: Vec<u8> = v.values.iter().flat_map(|&y| out.encode(y)).collect();
    let rel = crate::judge::ops::entry("coral/matmul")
        .expect("judged")
        .rule
        .at(out)
        .expect("floating");
    assert!(judge_node_by(rel, &mm, out, &got, &v, &[], None).admissible);
    let bad =
        planted_wrong_value(ToleranceClass::SUMMED, out, 2, &got, &v.values).expect("a plant");
    assert!(!judge_node_by(rel, &mm, out, &bad, &v, &[], None).admissible);
    let unpinned = judge_node(&mm, &|_| Ok([0u8; 32]), out, &got, &v, &[], None);
    assert!(!unpinned.admissible && unpinned.refusal.unwrap_or_default().contains("spec digest"));

    let (lk, _) = Op::from_attributes("coral/lookup", &[1, 2, 2][..]).expect("ok");
    let lv = Value::exact(vec![3.0, 4.0]);
    let lgot: Vec<u8> = lv
        .values
        .iter()
        .flat_map(|&y| Elem::Bf16.encode(y))
        .collect();
    assert!(judge_node_by(Relation::Exact, &lk, Elem::Bf16, &lgot, &lv, &[], None).admissible);
    let mut lbad = lgot.clone();
    lbad[1] ^= 1;
    assert!(!judge_node_by(Relation::Exact, &lk, Elem::Bf16, &lbad, &lv, &[], None).admissible);

    // A repeat-slice is exact too: the run [2, 3] of [1, 2, 3, 4], twice.
    let (rs, _) = Op::from_attributes("coral/repeat-slice", &[4, 1, 2, 2][..]).expect("ok");
    let rv = node(
        &rs,
        &[Members(vec![Term {
            values: &[1.0, 2.0, 3.0, 4.0],
            bounds: &[],
        }])],
    )
    .expect("in range");
    assert_eq!(rv, Value::exact(vec![2.0, 3.0, 2.0, 3.0]));
    let rgot: Vec<u8> = rv
        .values
        .iter()
        .flat_map(|&y| Elem::Bf16.encode(y))
        .collect();
    assert!(judge_node_by(Relation::Exact, &rs, Elem::Bf16, &rgot, &rv, &[], None).admissible);
}

/// **An auxiliary row is held bit for bit and a word's row to its unit**, by the one rule of the
/// operator that gives either: a unit off, a small number at 0 and a number where none is are
/// refused in the first, and a unit off is right in the second. Any NaN is right for a NaN and
/// nowhere else. Of two items together each is held as its own word says.
#[test]
fn a_copied_row_has_none_of_its_operators_room() {
    let (op, fmt) =
        Op::from_attributes("coral/lookup-or-auxiliary", &[2, 4, 3, 2, 2, 0]).expect("the words");
    let out = fmt.expect("a format");
    let rel = crate::judge::ops::relation(&op, out).expect("a rule");
    assert!(matches!(rel, Relation::Within { .. }));
    let bits = |all: [u16; 4]| all.map(|b| f64::from(crate::judge::stored::bf16_val(b)));
    // One, the smallest number, one that is none, and an infinity.
    let own = [0x3f80, 0x0001, 0x7fd5, 0xff80];
    let judged = |words: &[f64], exact: Vec<f64>, got: &[u16]| {
        let got: Vec<u8> = got.iter().flat_map(|b| b.to_le_bytes()).collect();
        judge_node_by(
            rel,
            &op,
            out,
            &got,
            &Value::exact(exact),
            &[&[words], &[], &[]],
            None,
        )
        .refusal
    };
    let row = bits(own).to_vec();
    assert_eq!(judged(&[2.0], row.clone(), &own), None);
    let wrong = [(0, 0x3f81), (1, 0x0000), (3, 0x7f80)];
    // Numbers and an infinity in the place of the NaN, and a NaN in the place of each other.
    let no_nan = [
        (2, 0x0000),
        (2, 0x7f7f),
        (2, 0x7f80),
        (0, 0x7fff),
        (1, 0x7fff),
        (3, 0xffff),
    ];
    for (at, wrong) in wrong.into_iter().chain(no_nan) {
        let mut got = own;
        got[at] = wrong;
        let why = judged(&[2.0], row.clone(), &got);
        let named = |why: &String| {
            (2 * at..2 * at + 2).any(|byte| why.starts_with(&format!("byte {byte}:")))
        };
        assert!(why.as_ref().is_some_and(named), "element {at}: {why:?}");
    }
    for nan in [0x7fc0, 0x7fff, 0xffff, 0x7f81] {
        assert_eq!(
            judged(&[2.0], row.clone(), &[own[0], own[1], nan, own[3]]),
            None,
            "{nan:#06x}"
        );
        assert!(
            judged(&[2.0], row.clone(), &[0x3f81, own[1], nan, own[3]]).is_some(),
            "a unit off before {nan:#06x}"
        );
        assert!(
            judged(&[2.0], row.clone(), &[own[0], own[1], nan, 0x7f80]).is_some(),
            "an infinity behind {nan:#06x}"
        );
    }
    let (word, off) = (
        [0x3f80, 0x4000, 0x4040, 0x4080],
        [0x3f81, 0x4000, 0x4040, 0x4080],
    );
    assert_eq!(
        judged(&[1.0], bits(word).to_vec(), &off),
        None,
        "a unit off in a word's row"
    );
    let both = [bits(word), bits(own)].concat();
    assert_eq!(
        judged(&[1.0, 3.0], both.clone(), &[off, own].concat()),
        None
    );
    let mut late = own;
    late[0] ^= 1;
    assert!(
        judged(&[1.0, 3.0], both.clone(), &[off, late].concat()).is_some(),
        "in the second item"
    );
    let two = [0x3f82, 0x4000, 0x4040, 0x4080];
    assert!(
        judged(&[1.0, 3.0], both.clone(), &[two, own].concat()).is_some(),
        "two units in a word's row"
    );
    // By a fraction that is no power of two a word's row has an error bound, and the copied one
    // beside it has none: a bound there would be a fault of the oracle.
    let bound = |word: f64, copied: f64| {
        let value = Value {
            bounds: [[word; 4], [copied; 4]].concat(),
            ..Value::exact(both.clone())
        };
        let got: Vec<u8> = [off, own]
            .concat()
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();
        judge_node_by(
            rel,
            &op,
            out,
            &got,
            &value,
            &[&[&[1.0, 3.0]], &[], &[]],
            None,
        )
        .refusal
    };
    assert_eq!(bound(1e-9, 0.0), None);
    assert!(bound(0.0, 1e-9).is_some());
}

/// **An attention may be off by its terms and not by its row**: over one key the terms are the
/// value itself, so a result of 1 may be off by a unit and `5 * 2^-10` of 1, which is 1.625 units,
/// however large the 4 beside it is.
#[test]
fn a_large_number_beside_a_result_allows_it_nothing() {
    let (q, k, v) = ([1.0, 0.0], [1.0, 0.0], [1.0, 4.0]);
    for id in ["coral/attention", "coral/attention-scaled"] {
        let taken = taken_by(id, (&q, &[&k], &[&v]), &[0.0, 1.0, 2.0, -1.0, -2.0]);
        assert_eq!(taken, [true, true, false, true, false], "{id}");
    }
}

/// Which of the errors `off`, in units of the result, the judge takes from attention `id` over one
/// head of `q`, `k` and `v`; the errors are added to the first result, and the others are stored as
/// they are.
fn taken_by(id: &str, (q, k, v): (&[f64], &[&[f64]], &[&[f64]]), off: &[f64]) -> Vec<bool> {
    let dim = q.len() as u64;
    let mut words = vec![1u64, 1, 1, dim, 1, 0, 0, 0];
    words.extend((id == "coral/attention-scaled").then_some(dim + 1));
    let (op, format) = Op::from_attributes(id, &words).expect("words");
    assert_eq!(op.id(), id);
    let elem = format.expect("a format word");
    let (args, ins): (_, [&[&[f64]]; 3]) = ((0..3).map(OpArg::Input).collect(), [&[q], k, v]);
    let exact = evaluate(
        &[OpNode {
            op: op.clone(),
            format,
            args,
        }],
        &ins,
    )
    .expect("a value")
    .remove(0);
    let spec = crate::judge::ops::entry(id)
        .and_then(|e| e.digest)
        .expect("pinned");
    let one = |units: &f64| {
        let stored = exact.values.iter().enumerate().map(|(i, x)| {
            if i == 0 {
                x + units * elem.ulp(x.abs())
            } else {
                *x
            }
        });
        let got: Vec<u8> = stored.flat_map(|y| elem.encode(y)).collect();
        judge_node(&op, &|_| Ok(spec), elem, &got, &exact, &ins, None).admissible
    };
    off.iter().map(one).collect()
}

/// **Both attentions take an error by the sizes of the terms that make the result**: of `1 + s` and
/// `1 - s` at equal weights the result is 1 and the sizes sum to `s`, so a unit and `5 * 2^-10` of
/// `s` are `1 + 0.625 s` units. Three units off pass just above that and not just below. Beside it
/// stands a result of 64 made of values of 64: a share of the row's largest value or result would
/// let four pass, and a share of the result itself would refuse two.
#[test]
fn an_attention_takes_a_share_of_its_terms_sizes() {
    let (q, k) = ([0.0, 0.0], [1.0, 0.0]);
    for id in ["coral/attention", "coral/attention-scaled"] {
        let of = |s: f64| {
            let (a, b) = ([1.0 + s, 64.0], [1.0 - s, 64.0]);
            taken_by(
                id,
                (&q, &[&k, &k], &[&a, &b]),
                &[0.0, 2.0, 3.0, 4.0, -3.0, -4.0],
            )
        };
        assert_eq!(
            of(3.25),
            [true, true, true, false, true, false],
            "{id}: 3.03 units"
        );
        assert_eq!(
            of(3.125),
            [true, true, false, false, false, false],
            "{id}: 2.95 units"
        );
    }
}

/// **A term that is lost near zero is refused**: the one key whose value is not 0 has a weight of
/// about 2^-130, below the least normal weight. A kernel that drops it stores 0, eight units of the
/// least numbers off, and the size adds next to nothing.
#[test]
fn a_term_lost_below_the_normal_numbers_is_refused() {
    let (q, near, far) = ([1.0, 0.0, 0.0, 0.0], [0.0; 4], [-180.25, 0.0, 0.0, 0.0]);
    let (zero, one) = ([0.0; 4], [1.0, 0.0, 0.0, 0.0]);
    let result = (-90.125f64).exp();
    let units = result / Elem::Bf16.ulp(result);
    assert!((7.5..8.5).contains(&units), "{units}");
    let taken = taken_by(
        "coral/attention",
        (&q, &[&far, &near], &[&one, &zero]),
        &[0.0, 0.5, -units],
    );
    assert_eq!(taken, [true, true, false]);
}

/// **A gated SiLU takes a 0 where the `f32` `exp` of the gate is an infinity, and little more**: at
/// a gate of -89 a 0 passes for every size of the value input; twice what is allowed there is
/// refused, and so are a NaN and, at an ordinary gate, a value four units off.
#[test]
fn a_gated_silu_may_give_zero_below_the_f32_exp() {
    let by = |gate: f64, up: f64, got: f64| {
        let op = Op::GatedSilu { length: 1 };
        let rel = crate::judge::ops::entry(op.id())
            .expect("in the table")
            .rule
            .at(Elem::Bf16)
            .expect("a numeric rule");
        let v = dense::silu_mul(&[gate], &[up]).expect("one element");
        judge_node_by(
            rel,
            &op,
            Elem::Bf16,
            &Elem::Bf16.encode(got),
            &v,
            &[&[&[gate]], &[&[up]]],
            None,
        )
        .admissible
    };
    let share = crate::judge::ops::rate("coral/gated-silu", crate::policy::Size::Beside);
    // At a gate of -84 beside 1, two units and the share are one size: four units are allowed.
    let exact = dense::silu_mul(&[-84.0], &[1.0])
        .expect("one element")
        .values[0];
    let (stored, unit) = (Elem::Bf16.round(exact), Elem::Bf16.ulp(exact.abs()));
    assert_eq!(share, 2.0 * unit);
    assert!(by(-84.0, 1.0, stored + unit) && by(-84.0, 1.0, stored - unit));
    for wrong in [stored + 5.0 * unit, stored - 5.0 * unit] {
        assert!(
            !by(-84.0, 1.0, wrong),
            "{wrong}: two units and the share, and one more"
        );
    }
    for up in [1.0, -1.0, 8192.0, 255.0 * 2f64.powi(120)] {
        let (g, u): (f32, f32) = (-89.0, up as f32);
        let stored = f64::from(g / (1.0 + (-g).exp()) * u);
        assert_eq!(stored, 0.0, "the f32 formula");
        assert!(by(-89.0, up, stored), "{up}: a right kernel's 0");
        let exact = dense::silu_mul(&[-89.0], &[up])
            .expect("one element")
            .values[0];
        assert!(
            !by(-89.0, up, exact + 2.0 * share * up),
            "{up}: twice what is allowed"
        );
        assert!(!by(-89.0, up, f64::NAN), "{up}: a NaN");
        let one = 0.5 / (1.0 + (-0.5f64).exp()) * up;
        assert!(
            by(0.5, up, one) && !by(0.5, up, one * (1.0 + 4.0 / 128.0)),
            "{up}: an ordinary gate"
        );
    }
}

/// **A part of a computed value has the bounds of its own elements**, and a part of an input has
/// none.
#[test]
fn a_slice_of_a_computed_value_keeps_its_bounds() {
    let slice = Op::Slice {
        rows: 2,
        columns: 3,
        first: 1,
        count: 2,
    };
    let (values, bounds) = (
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    );
    let of = |bounds| {
        node(
            &slice,
            &[Members(vec![Term {
                values: &values,
                bounds,
            }])],
        )
        .expect("a slice")
    };
    assert_eq!(
        of(&bounds),
        Value::of(vec![2.0, 3.0, 5.0, 6.0], vec![0.2, 0.3, 0.5, 0.6])
    );
    assert_eq!(of(&[]), Value::exact(vec![2.0, 3.0, 5.0, 6.0]));
}

/// **A list inside of one that has the cores starts no threads**, and gives the same; one inside of
/// a list of a few things does start them, and so does the next list outside.
#[test]
fn a_list_inside_of_a_long_one_starts_no_threads() {
    let own = || std::thread::current().id();
    // By number: its place, and how many threads the list inside had.
    let inside = |n: usize| {
        par_map(n, 1 << 20, &|i: usize| {
            let of = par_map(64, 1 << 20, &|k: usize| (i * 64 + k, own()));
            let threads: std::collections::HashSet<_> = of.iter().map(|x| x.1).collect();
            assert!(of.iter().enumerate().all(|(k, x)| x.0 == i * 64 + k));
            (threads.len(), threads.contains(&own()))
        })
    };
    let cores = std::thread::available_parallelism().map_or(1, |t| t.get());
    assert!(inside(4 * cores).iter().all(|x| *x == (1, true)));
    if cores > 8 {
        assert!(inside(1).iter().all(|x| !x.1), "threads of its own");
        assert!(inside(1)[0].0 >= 1);
    }
    let after = par_map(64, 1 << 20, &|_: usize| own());
    assert!(cores == 1 || !after.contains(&own()));
}
