use super::relation::ToleranceClass;
use super::stored::Elem;
use super::*;

fn bf16s(xs: &[f64]) -> Vec<u8> {
    xs.iter().flat_map(|&x| Elem::Bf16.encode(x)).collect()
}

/// Each served op's relation judges its oracle output admissible (the op table's relations, run
/// directly).
#[test]
fn each_op_relation_passes_its_oracle_output() {
    let exact: Vec<f64> = (0..32).map(|i| (f64::from(i) - 9.0) * 0.21).collect();
    let raw = bf16s(&exact);
    for e in ops::OPS {
        let rel = e.rule.at(Elem::Bf16).expect("bf16 is floating");
        let v = match rel {
            Relation::Exact => judge_by(
                rel,
                &Observed::Bytes {
                    got: &raw,
                    want: &raw,
                    claimed: None,
                },
            ),
            Relation::Within { .. } => judge_by(
                rel,
                &Observed::Values {
                    got: &raw,
                    exact: &exact,
                    bounds: &[],
                    also: &[],
                    other: &[],
                    row: 8,
                    claimed: None,
                },
            ),
            Relation::Latent { .. } => {
                let l = exact.clone();
                let pick = |_: usize, w: &[f64]| -> i64 {
                    w.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map_or(-1, |(j, _)| j as i64)
                };
                let rows = [(31i64, l.as_slice())];
                judge_by(
                    rel,
                    &Observed::Latent {
                        rows: &rows,
                        meaning: &pick,
                        claimed: None,
                    },
                )
            }
            // A choice is the oracle's op-specific check (oracle::judge_node_by), tested there.
            Relation::Choice => continue,
        };
        assert!(v.admissible, "{}: {:?}", e.id, v.refusal);
    }
}

/// Planted controls through the entry point: a wrong value is refused at the element it names; a
/// flipped byte is refused by an exact op; a pick that is not the latent's answer is refused.
#[test]
fn negative_controls_through_judge_by() {
    let exact: Vec<f64> = (0..16).map(|i| f64::from(i) * 1.5 - 4.0).collect();
    let raw = bf16s(&exact);
    let rel = Relation::Within {
        class: ToleranceClass::SUMMED,
        elem: Elem::Bf16,
        matching: relation::OutMatch::Approximate,
    };
    let bad = relation::planted_wrong_value(ToleranceClass::SUMMED, Elem::Bf16, 0, &raw, &exact)
        .expect("a plant");
    let v = judge_by(
        rel,
        &Observed::Values {
            got: &bad,
            exact: &exact,
            bounds: &[],
            also: &[],
            other: &[],
            row: 0,
            claimed: None,
        },
    );
    assert!(!v.admissible);
    assert_eq!(
        v.worst_index,
        Some(15),
        "the largest reference is the planted one: {:?}",
        v.refusal
    );
    let flip = relation::flipped_bit(&raw, 3, 0).expect("in range");
    let v = judge_by(
        Relation::Exact,
        &Observed::Bytes {
            got: &flip,
            want: &raw,
            claimed: None,
        },
    );
    assert!(!v.admissible && v.worst_index == Some(3), "{v:?}");
    let pick = |_: usize, w: &[f64]| -> i64 {
        w.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(-1, |(j, _)| j as i64)
    };
    let rows = [(0i64, exact.as_slice())];
    let latent = Relation::Latent {
        class: ToleranceClass::SUMMED,
        elem: Elem::F32,
    };
    assert!(
        !judge_by(
            latent,
            &Observed::Latent {
                rows: &rows,
                meaning: &pick,
                claimed: None
            }
        )
        .admissible,
        "token 0 is far behind"
    );
}

/// Negative controls: an observation of the wrong form is refused (an exact op never judged within
/// an allowance), and the keyed entry refuses every op until its digest is pinned.
#[test]
fn wrong_forms_and_unpinned_ops_are_refused() {
    let exact = [1.0, 2.0];
    let raw = bf16s(&exact);
    let v = judge_by(
        Relation::Exact,
        &Observed::Values {
            got: &raw,
            exact: &exact,
            bounds: &[],
            also: &[],
            other: &[],
            row: 0,
            claimed: None,
        },
    );
    assert!(!v.admissible && v.relation == "mismatch");
    let v = judge(
        "coral/rms-norm",
        &[0u8; 32],
        Elem::Bf16,
        &Observed::Values {
            got: &raw,
            exact: &exact,
            bounds: &[],
            also: &[],
            other: &[],
            row: 0,
            claimed: None,
        },
    );
    assert!(!v.admissible, "no digest is pinned yet");
    assert!(v.refusal.unwrap_or_default().contains("spec digest"));
    let v = judge(
        "no.such.op",
        &[0u8; 32],
        Elem::Bf16,
        &Observed::Bytes {
            got: &raw,
            want: &raw,
            claimed: None,
        },
    );
    assert!(!v.admissible);
}

#[test]
fn first_index_reads_the_named_place() {
    assert_eq!(first_index("element 12 (row 1): 3 vs 4"), Some(12));
    assert_eq!(first_index("byte 7: 0x01"), Some(7));
    assert_eq!(first_index("3 elements, the oracle gives 2"), None);
}

/// Planted control per op: for every entry of the op table, the planted wrong value is refused by
/// that op's relation (a changed byte for an exact op, a value outside the allowance for an
/// admissible one, a pick behind the latent's answer for the latent one).
#[test]
fn negative_control_every_op_refuses_its_planted_wrong_value() {
    let exact: Vec<f64> = (0..32).map(|i| (f64::from(i) - 9.0) * 0.21).collect();
    let raw = bf16s(&exact);
    for e in ops::OPS {
        let rel = e.rule.at(Elem::Bf16).expect("bf16 is floating");
        let v = match rel {
            Relation::Exact => {
                let bad = relation::planted_wrong_value(
                    ToleranceClass::ELEMENTWISE,
                    Elem::Bf16,
                    8,
                    &raw,
                    &exact,
                )
                .expect("a plant");
                judge_by(
                    rel,
                    &Observed::Bytes {
                        got: &bad,
                        want: &raw,
                        claimed: None,
                    },
                )
            }
            Relation::Within { class, elem, .. } => {
                let bad =
                    relation::planted_wrong_value(class, elem, 8, &raw, &exact).expect("a plant");
                judge_by(
                    rel,
                    &Observed::Values {
                        got: &bad,
                        exact: &exact,
                        bounds: &[],
                        also: &[],
                        other: &[],
                        row: 8,
                        claimed: None,
                    },
                )
            }
            Relation::Latent { .. } => {
                let pick = |_: usize, w: &[f64]| -> i64 {
                    w.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map_or(-1, |(j, _)| j as i64)
                };
                let rows = [(0i64, exact.as_slice())];
                judge_by(
                    rel,
                    &Observed::Latent {
                        rows: &rows,
                        meaning: &pick,
                        claimed: None,
                    },
                )
            }
            // judge_by never passes a choice: only the oracle's op-specific check can
            // (oracle::judge_node_by).
            Relation::Choice => judge_by(
                rel,
                &Observed::Bytes {
                    got: &raw,
                    want: &raw,
                    claimed: None,
                },
            ),
        };
        assert!(!v.admissible, "{}: the planted wrong value passed", e.id);
    }
}

/// The claim mask: an unclaimed element gets no value check (a wrong value, a NaN reference and an
/// overflowed reference all pass there), its reference widens no row's allowance, and the same
/// elements claimed are refused.
#[test]
fn negative_control_the_claim_mask_skips_only_unclaimed_elements() {
    let rel = Relation::Within {
        class: ToleranceClass::SUMMED,
        elem: Elem::Bf16,
        matching: relation::OutMatch::Approximate,
    };
    let exact = [1000.0, 1.0, f64::NAN, 1e39];
    let got = bf16s(&[1000.0, 1.5, 0.0, 3.0]);
    let judge_with = |mask: &[bool]| {
        judge_by(
            rel,
            &Observed::Values {
                got: &got,
                exact: &exact,
                bounds: &[],
                also: &[],
                other: &[],
                row: 0,
                claimed: Some(mask),
            },
        )
    };
    // Element 1 is off by 0.5: inside the row term 2^-8 * 1000 when element 0 is claimed, outside
    // it when not.
    assert!(judge_with(&[true, true, false, false]).admissible);
    let v = judge_with(&[false, true, false, false]);
    assert!(
        !v.admissible && v.worst_index == Some(1),
        "an unclaimed reference widened the row: {v:?}"
    );
    assert!(
        judge_with(&[true, false, false, false]).admissible,
        "element 1 unclaimed: not judged"
    );
    assert!(
        !judge_with(&[true, false, true, false]).admissible,
        "a claimed NaN reference is refused"
    );
    assert!(
        !judge_with(&[true, false, false, true]).admissible,
        "a claimed overflow is refused"
    );
    assert!(
        !judge_with(&[true, false]).admissible,
        "a mask of the wrong length is refused"
    );

    let want = bf16s(&[1.0, 2.0, 3.0]);
    let mut bad = want.clone();
    bad[3] ^= 0x01;
    let exact_with = |mask: &[bool]| {
        judge_by(
            Relation::Exact,
            &Observed::Bytes {
                got: &bad,
                want: &want,
                claimed: Some(mask),
            },
        )
    };
    assert!(
        exact_with(&[true, false, true]).admissible,
        "the changed element is unclaimed"
    );
    let v = exact_with(&[true, true, true]);
    assert!(!v.admissible && v.worst_index == Some(3), "{v:?}");
    assert!(
        !exact_with(&[true, true]).admissible,
        "3 elements do not split 6 bytes into 2"
    );

    let pick = |_: usize, w: &[f64]| -> i64 {
        w.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(-1, |(j, _)| j as i64)
    };
    let l = [0.0, 5.0];
    let rows = [(1i64, l.as_slice()), (0i64, l.as_slice())];
    let latent = Relation::Latent {
        class: ToleranceClass::SUMMED,
        elem: Elem::F32,
    };
    let latent_with = |mask: &[bool]| {
        judge_by(
            latent,
            &Observed::Latent {
                rows: &rows,
                meaning: &pick,
                claimed: Some(mask),
            },
        )
    };
    assert!(
        latent_with(&[true, false]).admissible,
        "row 1's wrong pick is unclaimed"
    );
    let v = latent_with(&[true, true]);
    assert!(!v.admissible && v.worst_index == Some(1), "{v:?}");
}

/// **Another right value moves the centre and nothing else**: a number near it passes, with its
/// distance from there as the worst share. One that lies too far from both, or has more digits than
/// its format, one whose reference the format does not hold, and one whose reference is not exact
/// enough are refused as without it. The row keeps its largest.
#[test]
fn another_right_value_moves_the_centre_and_nothing_else() {
    let class = ToleranceClass::SUMMED;
    let with = |elem: Elem, got: &[u8], exact: [f64; 2], bounds: &[f64], other: &[Option<f64>]| {
        let rel = Relation::Within {
            class,
            elem,
            matching: relation::OutMatch::Approximate,
        };
        judge_by(
            rel,
            &Observed::Values {
                got,
                exact: &exact,
                bounds,
                also: &[],
                other,
                row: 0,
                claimed: None,
            },
        )
    };
    // Element 1 is off by 0.5: right beside a reference of 1,000 alone, whichever value explains
    // element 0.
    let (exact, got, half) = ([1000.0, 1.0], bf16s(&[500.0, 1.5]), [Some(501.0), None]);
    assert!(!with(Elem::Bf16, &got, exact, &[], &[]).admissible);
    let v = with(Elem::Bf16, &got, exact, &[], &half);
    let share = |off: f64, at: f64| off / relation::allowance(class, Elem::Bf16, at, 1000.0);
    assert!(
        v.admissible && v.worst_share == share(1.0, 1000.0).max(share(0.5, 1.0)),
        "{v:?}"
    );
    assert!(
        !with(Elem::Bf16, &bf16s(&[520.0, 1.5]), exact, &[], &half).admissible,
        "too far from both"
    );
    assert!(
        !with(Elem::Bf16, &got, exact, &[], &half[..1]).admissible,
        "a list of another length"
    );
    assert!(
        !with(Elem::Bf16, &got, exact, &[1.0, 0.0], &half).admissible,
        "a reference that is not exact enough"
    );
    // 16 bits kept in 32: the lowest bit set.
    let mut wide: Vec<u8> = [500.0, 1.5]
        .iter()
        .flat_map(|x| Elem::Bf16InF32.encode(*x))
        .collect();
    assert!(with(Elem::Bf16InF32, &wide, exact, &[], &half).admissible);
    wide[0] |= 1;
    assert!(
        !with(Elem::Bf16InF32, &wide, exact, &[], &half).admissible,
        "a number with more digits"
    );
    let beyond = with(
        Elem::Bf16,
        &bf16s(&[3e38, 1.0]),
        [1e39, 1.0],
        &[],
        &[Some(3e38), None],
    );
    assert!(!beyond.admissible, "a reference that is stored as infinity");
}

/// Negative control: a reference whose stated `f64` error bound is above 2^-16 of its allowance is
/// refused, naming the element, even when the kernel's value equals it; a tight bound passes.
#[test]
fn negative_control_a_loose_oracle_bound_is_refused() {
    let rel = Relation::Within {
        class: ToleranceClass::SUMMED,
        elem: Elem::Bf16,
        matching: relation::OutMatch::Approximate,
    };
    let exact = [1.0, 2.0];
    let got = bf16s(&exact);
    let with = |bounds: &[f64]| {
        judge_by(
            rel,
            &Observed::Values {
                got: &got,
                exact: &exact,
                bounds,
                also: &[],
                other: &[],
                row: 0,
                claimed: None,
            },
        )
    };
    assert!(with(&[1e-12, 1e-12]).admissible);
    let v = with(&[1e-12, 1e-3]);
    assert!(!v.admissible && v.worst_index == Some(1), "{v:?}");
    assert!(v.refusal.unwrap_or_default().contains("error bound"));
    assert!(!with(&[f64::NAN, 0.0]).admissible, "a NaN bound is refused");
    assert!(!with(&[0.0]).admissible, "one bound per element");
}
