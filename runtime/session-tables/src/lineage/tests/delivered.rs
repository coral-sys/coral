//! Controls for a later run of a request's text: its links name delivered tokens by their places,
//! and each refused link differs from an accepted twin in one thing.
use super::*;

/// A prompt of two tokens, and three tokens that were delivered to the client.
const PROMPT: [u8; 8] = [1, 0, 0, 0, 2, 0, 0, 0];
const TOLD: [u8; 12] = [5, 0, 0, 0, 6, 0, 0, 0, 8, 0, 0, 0];

/// The root of a later run, `req`, with these tokens delivered.
fn again(s: &mut Lineage, req: u64, delivered: &[u8]) -> StepHandle {
    let asked = (PROMPT.to_vec(), delivered.to_vec());
    s.register_resumption(
        ReqId(req),
        asked,
        Ghost::assume_new(),
        Ghost::assume_new(),
        Ghost::assume_new(),
    )
    .ok()
    .unwrap()
}

/// The run's prompt, taken in whole.
fn prompt(s: &mut Lineage, root: &StepHandle) -> StepHandle {
    add(
        s,
        &link(&[(0, &[root])], LinkInputs::Input { root, lo: 0, hi: 2 }),
    )
}

/// Delivered tokens go in after the prompt, one after the other: none is left out, none comes
/// twice, and there are no more than were delivered.
#[test]
fn delivered_tokens_stand_at_their_places_alone() {
    let mut s = Lineage::open(chain_schema(), 1);
    let r = again(&mut s, 0, &TOLD);
    let delivered = |lo, hi| LinkInputs::Delivered { root: &r, lo, hi };
    // Not before the prompt's end.
    assert!(check(&s, &link(&[(0, &[&r])], delivered(0, 1))).is_err());
    let p1 = add(
        &mut s,
        &link(
            &[(0, &[&r])],
            LinkInputs::Input {
                root: &r,
                lo: 0,
                hi: 1,
            },
        ),
    );
    assert!(check(&s, &link(&[(0, &[&p1])], delivered(0, 1))).is_err());
    let p = add(
        &mut s,
        &link(
            &[(0, &[&p1])],
            LinkInputs::Input {
                root: &r,
                lo: 1,
                hi: 2,
            },
        ),
    );
    assert!(check(&s, &link(&[(0, &[&p])], delivered(0, 2))).is_ok());
    assert_eq!(
        check(&s, &link(&[(0, &[&p])], delivered(1, 2))),
        Err(CallRefusal::OutOfRange)
    );
    assert_eq!(
        check(&s, &link(&[(0, &[&p])], delivered(0, 0))),
        Err(CallRefusal::OutOfRange)
    );
    assert!(check(&s, &link(&[(0, &[&p])], delivered(0, 3))).is_ok());
    assert_eq!(
        check(&s, &link(&[(0, &[&p])], delivered(0, 4))),
        Err(CallRefusal::OutOfRange)
    );
    // The farthest places that a link can name.
    assert_eq!(
        check(&s, &link(&[(0, &[&p])], delivered(u32::MAX - 1, u32::MAX))),
        Err(CallRefusal::OutOfRange)
    );
    let t2 = add(&mut s, &link(&[(0, &[&p])], delivered(0, 2)));
    assert_eq!(s.fed_input_token(&t2), Some(&TOLD[4..8]));
    assert!(s.took(&t2, &[1, 0, 0, 0, 2, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0]));
    assert!(check(&s, &link(&[(0, &[&t2])], delivered(2, 3))).is_ok());
    assert_eq!(
        check(&s, &link(&[(0, &[&t2])], delivered(1, 3))),
        Err(CallRefusal::OutOfRange)
    );
}

/// While the run owes delivered tokens it takes in nothing else and gives no output; the step that
/// takes in the last of them gives the first one.
#[test]
fn a_run_that_owes_delivered_tokens_gives_no_output_and_takes_in_no_other_token() {
    let mut s = Lineage::open(chain_schema(), 1);
    let (r, first) = (again(&mut s, 0, &TOLD), again(&mut s, 1, &[]));
    let whole = |root| LinkInputs::Input { root, lo: 0, hi: 2 };
    // Twin: the same prompt of a run to whose client nothing was delivered.
    assert_eq!(s.outputs(&link(&[(0, &[&first])], whole(&first))), (1, 1));
    assert_eq!(s.outputs(&link(&[(0, &[&r])], whole(&r))), (0, 0));
    let (p, q) = (prompt(&mut s, &r), prompt(&mut s, &first));
    assert!(s.owes(&p) && !s.owes(&q));
    let fed = || LinkInputs::Fed {
        token_count: 1,
        token_id: FedToken::Known(&TOLD[..4]),
    };
    assert!(check(&s, &link(&[(0, &[&q])], fed())).is_ok());
    assert_eq!(
        check(&s, &link(&[(0, &[&p])], fed())),
        Err(CallRefusal::BadBinding)
    );
    assert!(check(&s, &link(&[(0, &[&q])], LinkInputs::Parent)).is_ok());
    assert_eq!(
        check(&s, &link(&[(0, &[&p])], LinkInputs::Parent)),
        Err(CallRefusal::BadBinding)
    );
    let delivered = |lo, hi| LinkInputs::Delivered { root: &r, lo, hi };
    assert_eq!(s.outputs(&link(&[(0, &[&p])], delivered(0, 2))), (0, 0));
    assert_eq!(s.outputs(&link(&[(0, &[&p])], delivered(0, 3))), (2, 1));
    let t2 = add(&mut s, &link(&[(0, &[&p])], delivered(0, 2)));
    assert!(s.owes(&t2));
    assert_eq!(
        check(&s, &link(&[(0, &[&t2])], fed())),
        Err(CallRefusal::BadBinding)
    );
    assert_eq!(s.outputs(&link(&[(0, &[&t2])], delivered(2, 3))), (0, 1));
    let t3 = add(&mut s, &link(&[(0, &[&t2])], delivered(2, 3)));
    assert!(!s.owes(&t3));
    assert!(check(&s, &link(&[(0, &[&t3])], fed())).is_ok());
}

/// A run takes in its own delivered tokens, not another run's, and none after all of them are in.
#[test]
fn delivered_tokens_are_of_the_runs_own_root() {
    let mut s = Lineage::open(chain_schema(), 1);
    let (a, b, none) = (
        again(&mut s, 0, &TOLD),
        again(&mut s, 1, &TOLD),
        again(&mut s, 2, &[]),
    );
    let (p, q) = (prompt(&mut s, &a), prompt(&mut s, &none));
    assert!(check(
        &s,
        &link(
            &[(0, &[&p])],
            LinkInputs::Delivered {
                root: &a,
                lo: 0,
                hi: 1
            }
        )
    )
    .is_ok());
    assert_eq!(
        check(
            &s,
            &link(
                &[(0, &[&p])],
                LinkInputs::Delivered {
                    root: &b,
                    lo: 0,
                    hi: 1
                }
            )
        ),
        Err(CallRefusal::BadBinding)
    );
    assert!(check(
        &s,
        &link(
            &[(0, &[&q])],
            LinkInputs::Delivered {
                root: &none,
                lo: 0,
                hi: 1
            }
        )
    )
    .is_err());
    let all = add(
        &mut s,
        &link(
            &[(0, &[&p])],
            LinkInputs::Delivered {
                root: &a,
                lo: 0,
                hi: 3,
            },
        ),
    );
    assert_eq!(
        check(
            &s,
            &link(
                &[(0, &[&all])],
                LinkInputs::Delivered {
                    root: &a,
                    lo: 0,
                    hi: 1
                }
            )
        ),
        Err(CallRefusal::BadBinding)
    );
}

/// Delivered tokens are whole: a part of one is refused, and the caller gets both lists back.
#[test]
fn a_part_of_a_delivered_row_is_refused() {
    let mut s = Lineage::open(chain_schema(), 1);
    let asked = (PROMPT.to_vec(), TOLD[..6].to_vec());
    let r = s.register_resumption(
        ReqId(0),
        asked,
        Ghost::assume_new(),
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let Err(e) = r else {
        panic!("a part of a row was taken")
    };
    assert_eq!(e.why, CallRefusal::OutOfRange);
    assert_eq!(e.back, (PROMPT.to_vec(), TOLD[..6].to_vec()));
    again(&mut s, 0, &TOLD);
}

/// A link that takes in no input token is accepted after the last delivered token, as after the
/// prompt of a first run, and not before it.
#[test]
fn a_link_without_a_row_waits_for_the_last_delivered_token() {
    let mut s = Lineage::open(chain_schema(), 1);
    let r = again(&mut s, 0, &TOLD);
    let p = prompt(&mut s, &r);
    let some = add(
        &mut s,
        &link(
            &[(0, &[&p])],
            LinkInputs::Delivered {
                root: &r,
                lo: 0,
                hi: 2,
            },
        ),
    );
    assert_eq!(
        check(&s, &link(&[(0, &[&some])], LinkInputs::Parent)),
        Err(CallRefusal::BadBinding)
    );
    let all = add(
        &mut s,
        &link(
            &[(0, &[&some])],
            LinkInputs::Delivered {
                root: &r,
                lo: 2,
                hi: 3,
            },
        ),
    );
    assert!(check(&s, &link(&[(0, &[&all])], LinkInputs::Parent)).is_ok());
}
