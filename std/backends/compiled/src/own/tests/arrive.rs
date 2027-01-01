//! The arrivals of what was sent to the chips.
use super::*;

/// A value with these bytes, sent, and a look at the bytes that does not hold them.
fn sent(o: &mut Owner, bytes: [u8; 2]) -> (DeviceValue, Weak<Vec<u8>>) {
    let bytes = Arc::new(bytes.to_vec());
    let look = Arc::downgrade(&bytes);
    let value = o.declare(0, of(2)).expect("a value");
    o.put(value, bytes).expect("put");
    o.send_now(value).expect("sent");
    (value, look)
}

/// **The host's bytes go by the copy's own event alone**, not by that of another copy.
#[test]
fn a_copy_says_only_that_its_own_bytes_came() {
    let (mut o, control) = opened(1);
    control.plan().copies_run = true;
    let (a, bytes_of_a) = sent(&mut o, [1, 1]);
    let (b, bytes_of_b) = sent(&mut o, [2, 2]);
    control.plan().copies[0] = End::Over;
    assert_eq!(o.came(a), Ok(false), "nobody saw it over yet");
    assert_eq!(
        o.copied(b, false),
        Ok(false),
        "the other one is over, not this"
    );
    assert!(is_held(&bytes_of_b));
    assert_eq!(o.copied(a, false), Ok(true));
    assert_eq!((o.came(a), o.came(b)), (Ok(true), Ok(false)));
    assert!(!is_held(&bytes_of_a) && is_held(&bytes_of_b));
    control.plan().copies[1] = End::Over;
    assert_eq!(o.copied(b, true), Ok(true));
    assert!(!is_held(&bytes_of_b));
    control.log();
    assert_eq!(o.copied(b, true), Ok(true));
    assert_eq!(control.log(), [""; 0], "what is known is not asked again");
}

/// Host bytes, nothing, and what a step makes have no copy to wait for.
#[test]
fn a_value_without_a_copy_is_answered_at_once() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(1, false)], &[1])).expect("a program");
    let empty = o.declare(0, of(1)).expect("a value");
    let a = holding(&mut o, &[1]);
    assert_eq!(
        (o.copied(empty, true), o.copied(a, true)),
        (Ok(false), Ok(false))
    );
    let made = o.submit(&step(p, &[a], &[New])).expect("a step").made[0];
    assert_eq!(
        (o.came(made), o.copied(made, true)),
        (Ok(false), Ok(false)),
        "no copy brings it"
    );
}

/// Bytes that are put anew while the old copy runs: its end says nothing of them, **also when they
/// are the same bytes again**.
#[test]
fn the_end_of_an_old_copy_says_nothing_of_newer_bytes() {
    for again in [[2, 2], [1, 1]] {
        let (mut o, control) = opened(1);
        control.plan().copies_run = true;
        let (a, _old) = sent(&mut o, [1, 1]);
        let newer = Arc::new(again.to_vec());
        let look = Arc::downgrade(&newer);
        o.put(a, newer).expect("put");
        o.send_now(a).expect("sent");
        control.plan().copies[0] = End::Over;
        assert_eq!(o.drain(), Ok(Waited::Late), "the newer copy runs");
        assert_eq!((o.came(a), o.copied(a, false)), (Ok(false), Ok(false)));
        assert!(is_held(&look), "{again:?}");
        control.plan().copies[1] = End::Over;
        assert_eq!(o.copied(a, false), Ok(true));
        assert!(!is_held(&look));
    }
}

/// By a free, by new bytes, by zeros and by the result of a step that did not take it.
#[test]
fn no_array_is_freed_while_its_copy_runs() {
    for what in ["free", "put", "zeros", "displace"] {
        let (mut o, control) = opened(1);
        let p = o.load(&program(&[], &[2])).expect("a program");
        control.plan().copies_run = true;
        let (a, _) = sent(&mut o, [1, 1]);
        let gave = match what {
            "free" => o.free(a),
            "put" => o.put(a, vec![3, 3].into()),
            "zeros" => o.zeros(a),
            _ => o.submit(&step(p, &[], &[Into(a)])).map(drop),
        };
        assert_eq!(gave, Ok(()), "{what}");
        let made = control.plan().alive.len();
        assert!(made > 0, "{what}: freed at once, and its copy runs");
        control.plan().ends.fill(End::Over);
        assert_eq!(o.drain(), Ok(Waited::Late), "{what}");
        assert_eq!(control.plan().alive.len(), made, "{what}: the copy runs");
        control.plan().copies[0] = End::Over;
        assert_eq!(o.drain(), Ok(Waited::Done), "{what}");
        assert_eq!(control.plan().alive.len(), made - 1, "{what}: freed");
    }
}

/// **The end of an older copy frees no array whose own copy runs**: of two arrays that nobody holds
/// any more, the first goes.
#[test]
fn an_older_copys_end_frees_no_array_whose_own_copy_runs() {
    let (mut o, control) = opened(1);
    control.plan().copies_run = true;
    let (a, _) = sent(&mut o, [1, 1]);
    let (b, _) = sent(&mut o, [2, 2]);
    o.free(a).expect("free");
    o.free(b).expect("free");
    assert_eq!(control.plan().alive.len(), 2, "both copies run");
    control.plan().copies[0] = End::Over;
    assert_eq!(o.drain(), Ok(Waited::Late));
    assert_eq!(control.plan().alive.len(), 1, "the second copy runs");
    control.plan().copies[1] = End::Over;
    assert_eq!(o.drain(), Ok(Waited::Done));
    assert_eq!(control.plan().alive.len(), 0);
}

/// **An array that came back from a refused step** is still known by its own copy, and freed only
/// when that is over.
#[test]
fn an_array_that_came_back_is_not_freed_while_a_copy_runs() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(2, true)], &[])).expect("a program");
    control.plan().copies_run = true;
    let (a, _) = sent(&mut o, [1, 1]);
    control.plan().execute = Some(Plant::Refused);
    refused(o.submit(&step(p, &[a], &[])));
    o.free(a).expect("free");
    assert_eq!(control.plan().alive.len(), 1, "its copy runs");
    control.plan().copies[0] = End::Over;
    assert_eq!(o.drain(), Ok(Waited::Done));
    assert_eq!(control.plan().alive.len(), 0);
}

/// The copy is over first, and a step that took the array still runs: it is freed after the step.
#[test]
fn an_array_waits_for_its_copy_and_then_for_the_step() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(2, false)], &[])).expect("a program");
    control.plan().copies_run = true;
    let (a, _) = sent(&mut o, [1, 1]);
    let ticket = o.submit(&step(p, &[a], &[])).expect("a step").ticket;
    o.free(a).expect("free");
    control.plan().copies[0] = End::Over;
    assert_eq!(o.drain(), Ok(Waited::Late), "the step runs");
    // Another send looks at the copies that are over.
    control.plan().copies_run = false;
    let _other = sent(&mut o, [2, 2]);
    assert_eq!(control.plan().alive.len(), 2, "the step may use it");
    control.end(0, End::Over);
    assert_eq!(o.ready(&ticket), Ok(true));
    assert_eq!(control.plan().alive.len(), 1);
}

/// A copy is no call: it holds no step back, and its end is not a step's.
#[test]
fn a_copy_stands_beside_the_line_of_ends() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(1, false)], &[])).expect("a program");
    let a = holding(&mut o, &[1]);
    let first = o.submit(&step(p, &[a], &[])).expect("a step").ticket;
    control.plan().copies_run = true;
    let (b, _) = sent(&mut o, [1, 1]);
    control.plan().copies[1] = End::Over;
    assert_eq!(o.copied(b, true), Ok(true));
    assert_eq!(o.ready(&first), Ok(false), "the step runs");
    let (_c, _) = sent(&mut o, [2, 2]);
    control.end(0, End::Over);
    assert_eq!(o.wait(&first), Ok(Waited::Done), "a copy still runs");
}

/// No launch has taken the array, and the owner ends all the same, with what did not come and
/// where: when the copy failed, and when it is late for somebody who waits.
#[test]
fn a_copy_that_does_not_come_ends_the_owner_by_its_size_and_chip() {
    for late in [false, true] {
        let (mut o, control) = opened(2);
        control.plan().copies_run = true;
        let a = o.declare(1, of(3)).expect("a value");
        o.zeros(a).expect("zeros");
        o.send_now(a).expect("sent");
        if late {
            assert_eq!(
                o.copied(a, false),
                Ok(false),
                "nobody waits, and it is no fault"
            );
        } else {
            control.plan().copies[0] = End::Failed;
        }
        let why = ended(o.copied(a, late));
        let array = Some(ArrayAsked { chip: 1, bytes: 3 });
        let right = if late {
            OwnerEnd::CopyLate(array)
        } else {
            OwnerEnd::CopyFailed {
                array,
                why: planted("event"),
            }
        };
        assert_eq!(why, right);
        assert!(why.to_string().contains("3 bytes on chip 1"), "{why}");
        assert_eq!(ended(o.send_now(a)), why, "every later call says it");
    }
}
