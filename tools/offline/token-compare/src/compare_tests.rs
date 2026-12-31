//! Tests of the token comparison, with planted controls for every verdict and for the gate's
//! margin.
use super::*;

/// A reference of one prompt [1, 2] whose tokens are [10, 11, 12] and whose listed logits at each
/// step are the reference's pick at 5.0, a near pick (20) at 4.5 and a far pick (30) at 2.0.
fn reference() -> RefCase {
    let step = |pick| TopRow {
        picks: vec![(pick, 5.0), (20, 4.5), (30, 2.0)],
    };
    RefCase {
        prompt: vec![1, 2],
        tokens: vec![10, 11, 12],
        top: vec![step(10), step(11), step(12)],
    }
}

#[test]
fn planted_match() {
    assert_eq!(
        judge(&[10, 11, 12], &[10, 11, 12], &reference(), 1.0),
        TokenVerdict::Match
    );
}

#[test]
fn planted_tie_at_a_near_pick() {
    assert_eq!(
        judge(&[10, 11, 12], &[10, 20, 12], &reference(), 1.0),
        TokenVerdict::Tie { pos: 1, gap: 0.5 }
    );
}

#[test]
fn planted_fail_at_a_far_pick_and_an_unlisted_one() {
    assert!(matches!(
        judge(&[10, 11, 12], &[10, 30, 12], &reference(), 1.0),
        TokenVerdict::Fail { pos: 1, .. }
    ));
    // An unlisted pick is below the lowest listed logit (3.0 under the top): outside the margin, so
    // a fail.
    assert!(matches!(
        judge(&[10, 11, 12], &[10, 99, 12], &reference(), 1.0),
        TokenVerdict::Fail { pos: 1, .. }
    ));
}

#[test]
fn planted_unjudged_cases() {
    let r = reference();
    // past the reference's tokens
    assert!(matches!(
        judge(&[10, 11, 12, 7], &[10, 11, 12, 8], &r, 1.0),
        TokenVerdict::Unjudged { pos: 3, .. }
    ));
    // both runs left the reference's path before they differ
    assert!(matches!(
        judge(&[20, 11, 12], &[20, 30, 12], &r, 1.0),
        TokenVerdict::Unjudged { pos: 1, .. }
    ));
    // an unlisted pick the listed logits do not exclude (all listed within the margin of 5.0 at
    // margin 4.0)
    assert!(matches!(
        judge(&[10, 11, 12], &[10, 99, 12], &r, 4.0),
        TokenVerdict::Unjudged { pos: 1, .. }
    ));
}

#[test]
fn the_margin_decides_tie_or_fail() {
    assert!(matches!(
        judge(&[10, 11], &[10, 20], &reference(), 0.4),
        TokenVerdict::Fail { .. }
    ));
    assert!(matches!(
        judge(&[10, 11], &[10, 20], &reference(), 0.5),
        TokenVerdict::Tie { .. }
    ));
}

#[test]
fn compare_counts_and_gates() {
    let r = reference();
    let other = RefCase {
        prompt: vec![3],
        ..reference()
    };
    let a = vec![
        RunCase {
            prompt: vec![1, 2],
            tokens: vec![10, 11, 12],
        },
        RunCase {
            prompt: vec![3],
            tokens: vec![10, 11, 12],
        },
    ];
    let b = vec![RunCase {
        prompt: vec![1, 2],
        tokens: vec![10, 20, 12],
    }];
    let t = compare(&a, &b, &[r.clone(), other], 1.0);
    assert_eq!(
        (t.matched, t.ties.len(), t.fails.len(), t.unjudged.len()),
        (0, 1, 0, 1),
        "{t:?}"
    );
    assert!(
        !t.passes(),
        "a prompt one run lacks is unjudged, so the gate fails"
    );
    let t = compare(&a[..1], &a[..1], &[r], 1.0);
    assert!(t.passes() && t.matched == 1);
    assert_eq!((t.judged, t.positions), (3, 3));
}

#[test]
fn judged_positions_stop_at_the_first_difference() {
    let r = reference();
    let a = vec![RunCase {
        prompt: vec![1, 2],
        tokens: vec![10, 11, 12],
    }];
    let b = vec![RunCase {
        prompt: vec![1, 2],
        tokens: vec![20, 11, 12],
    }];
    let t = compare(&a, &b, &[r], TIE_MARGIN_LOGITS);
    assert_eq!((t.ties.len(), t.judged, t.positions), (1, 1, 3), "{t:?}");
}

/// The gate margin's controls: a reference whose runner-up (20) sits `gap` below the top.
fn with_gap(gap: f64) -> RefCase {
    let step = |pick| TopRow {
        picks: vec![(pick, 5.0), (20, 5.0 - gap), (30, 2.0)],
    };
    RefCase {
        prompt: vec![1, 2],
        tokens: vec![10, 11],
        top: vec![step(10), step(11)],
    }
}

#[test]
fn the_gate_margin_admits_0_45_and_fails_0_6() {
    assert!(matches!(
        judge(&[10, 11], &[10, 20], &with_gap(0.45), TIE_MARGIN_LOGITS),
        TokenVerdict::Tie { pos: 1, .. }
    ));
    assert!(matches!(
        judge(&[10, 11], &[10, 20], &with_gap(0.6), TIE_MARGIN_LOGITS),
        TokenVerdict::Fail { pos: 1, .. }
    ));
    let forced = |p| {
        vec![ForcedCase {
            prompt: vec![1, 2],
            forced: vec![10, 11],
            picks: p,
        }]
    };
    assert_eq!(
        compare_forced(&forced(vec![10, 20]), &[with_gap(0.45)], TIE_MARGIN_LOGITS)
            .ties
            .len(),
        1
    );
    assert_eq!(
        compare_forced(&forced(vec![10, 20]), &[with_gap(0.6)], TIE_MARGIN_LOGITS)
            .fails
            .len(),
        1
    );
}

#[test]
fn forced_judges_every_position() {
    let r = reference();
    let f = |picks| {
        vec![ForcedCase {
            prompt: vec![1, 2],
            forced: vec![10, 11, 12],
            picks,
        }]
    };
    // A tie at position 0 does not end the check: positions 1 and 2 are judged too, and position 2
    // fails.
    let t = compare_forced(
        &f(vec![20, 11, 30]),
        std::slice::from_ref(&r),
        TIE_MARGIN_LOGITS,
    );
    assert_eq!(
        (
            t.positions,
            t.matched,
            t.ties.len(),
            t.fails.len(),
            t.unjudged.len()
        ),
        (3, 1, 1, 1, 0),
        "{t:?}"
    );
    assert!(!t.passes());
    assert!(compare_forced(
        &f(vec![10, 11, 12]),
        std::slice::from_ref(&r),
        TIE_MARGIN_LOGITS
    )
    .passes());
}

#[test]
fn forced_on_other_tokens_or_missing_is_unjudged() {
    let r = reference();
    let fed_other = vec![ForcedCase {
        prompt: vec![1, 2],
        forced: vec![10, 11, 13],
        picks: vec![10, 11, 12],
    }];
    let t = compare_forced(&fed_other, std::slice::from_ref(&r), TIE_MARGIN_LOGITS);
    assert_eq!((t.matched, t.unjudged.len()), (0, 1), "{t:?}");
    let short = vec![ForcedCase {
        prompt: vec![1, 2],
        forced: vec![10, 11, 12],
        picks: vec![10, 11],
    }];
    assert_eq!(
        compare_forced(&short, std::slice::from_ref(&r), TIE_MARGIN_LOGITS)
            .unjudged
            .len(),
        1
    );
    assert_eq!(
        compare_forced(&[], &[r], TIE_MARGIN_LOGITS).unjudged.len(),
        1
    );
}

#[test]
fn reads_the_reference_and_run_forms() {
    let r = serde_json::json!({"cases": [{"prompt": [1, 2], "tokens": [10, 11], "top": [[[10, 5.0], [20, 4.5]], [[11, 5.0]]]}]});
    let got = read_reference(&r).unwrap();
    assert_eq!(got[0].top[0].picks, vec![(10, 5.0), (20, 4.5)]);
    let v =
        serde_json::json!({"tp": 2, "cases": [{"prompt": [1, 2], "tokens": [10, 11], "top": []}]});
    assert_eq!(read_run(&v).unwrap()[0].tokens, vec![10, 11]);
    assert!(read_reference(
        &serde_json::json!({"cases": [{"prompt": [1], "tokens": [2], "top": [[[1]]]}]})
    )
    .is_err());
    assert!(read_run(&serde_json::json!({"nocases": []})).is_err());
    let f = serde_json::json!({"cases": [{"prompt": [1], "tokens": [10, 11], "picks": [10, 20], "top": []}]});
    assert_eq!(read_forced(&f).unwrap()[0].picks, vec![10, 20]);
    assert!(read_forced(&serde_json::json!({"cases": [{"prompt": [1], "tokens": [10]}]})).is_err());
}
