//! The live memory of a runtime: what must pass, and what must not.
use coral_driver_ffi::checks::span::{LiveKind, LiveSet};
use coral_driver_ffi::checks::text::RawText;

const PAGE: u64 = 4096;

/// Two buffers side by side, host memory behind them, and two reservations side by side: two chunks
/// of the first, one of the second.
fn live() -> LiveSet {
    let mut live = LiveSet::new();
    let (first, second) = (16 * PAGE, 18 * PAGE);
    let chunk = |reservation| LiveKind::Chunk { reservation };
    live.hold(second, PAGE, chunk(second));
    live.hold(3 * PAGE, PAGE, LiveKind::Host);
    live.hold(PAGE, PAGE, LiveKind::Buffer);
    live.hold(first + PAGE, PAGE, chunk(first));
    live.hold(2 * PAGE, PAGE, LiveKind::Buffer);
    live.hold(first, PAGE, chunk(first));
    live
}

#[test]
fn what_a_server_asks_for_passes() {
    let live = live();
    let yes = |host, at, n, chunks, why| {
        assert_eq!(live.covers(host, at, n), Some(chunks), "{why}");
    };
    yes(false, PAGE, PAGE, false, "a whole buffer");
    yes(false, 2 * PAGE - 1, 1, false, "its last byte");
    yes(false, 2 * PAGE, 1, false, "its neighbour's first");
    yes(true, 3 * PAGE, PAGE, false, "host memory");
    yes(false, 17 * PAGE - 8, 16, true, "over two chunks");
    yes(false, 16 * PAGE, 2 * PAGE, true, "both chunks");
}

#[test]
fn what_is_not_held_is_refused() {
    let live = live();
    let no = |host, at, n, why| assert_eq!(live.covers(host, at, n), None, "{why}");
    no(false, PAGE, PAGE + 1, "over two buffers side by side");
    no(false, PAGE - 1, 2, "from before a buffer");
    no(false, 17 * PAGE, 2 * PAGE, "over two reservations");
    no(false, 3 * PAGE, 1, "host memory said to be a device's");
    no(true, PAGE, 1, "device memory said to be the host's");
    no(false, 19 * PAGE, 1, "behind everything");
    no(false, PAGE, u64::MAX, "a range that passes the top");
    assert_eq!(LiveSet::new().covers(false, PAGE, 1), None);
}

#[test]
fn what_went_is_gone_and_nothing_else() {
    let mut live = live();
    assert!(live.release(16 * PAGE), "it was there");
    assert!(!live.release(16 * PAGE), "it is gone");
    assert!(!live.release(PAGE + 1), "none begins there");
    assert_eq!(live.covers(false, 16 * PAGE, 1), None);
    assert_eq!(live.covers(false, 17 * PAGE, PAGE), Some(true));
    assert_eq!(live.covers(false, PAGE, PAGE), Some(false));
    let reservation = 16 * PAGE;
    live.hold(reservation, PAGE, LiveKind::Chunk { reservation });
    let both = live.covers(false, reservation, 2 * PAGE);
    assert_eq!(both, Some(true), "mapped again");
}

#[test]
fn a_range_that_no_call_can_name_is_not_held() {
    let mut live = LiveSet::new();
    live.hold(PAGE, 0, LiveKind::Buffer);
    live.hold(u64::MAX - 1, 2, LiveKind::Buffer);
    assert_eq!(live.covers(false, PAGE, 0), None);
    assert_eq!(live.covers(false, u64::MAX - 1, 1), None);
    live.hold(u64::MAX - 1, 1, LiveKind::Buffer);
    assert_eq!(live.covers(false, u64::MAX - 1, 1), Some(false));
}

#[test]
fn a_later_allocation_takes_the_place_of_one_at_its_address() {
    let mut live = LiveSet::new();
    live.hold(PAGE, 2 * PAGE, LiveKind::Buffer);
    live.hold(PAGE, PAGE, LiveKind::Host);
    assert_eq!(live.covers(false, PAGE, 1), None);
    assert_eq!(live.covers(true, PAGE, PAGE), Some(false));
    assert_eq!(live.covers(true, PAGE, PAGE + 1), None);
}

#[test]
fn texts_are_the_same_by_their_bytes() {
    let text = |b: &[u8]| RawText(b.to_vec());
    assert!(text(b"HSA_\xff").same(&text(b"HSA_\xff")));
    assert!(text(b"").same(&text(b"")));
    assert!(!text(b"HSA").same(&text(b"HSA_")));
    assert!(!text(b"HSA_").same(&text(b"HSA=")));
}
