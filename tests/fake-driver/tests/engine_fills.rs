//! **What the neighbour check watches and what it writes, tested by themselves**
//! (tests/graph_order/fills.rs): the check itself needs a card.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/fills.rs"]
mod fills;

use fills::{filled, same_or_not_finite, watches, what_became, Fill, Stored};

/// Of any two items each is watched while the other is not.
#[test]
fn every_item_is_watched_beside_every_other() {
    for n in 0..70 {
        let runs = watches(n);
        for i in 0..n {
            for j in (0..n).filter(|j| *j != i) {
                assert!(runs.iter().any(|w| w[i] && !w[j]), "{i} beside {j} of {n}");
            }
        }
    }
    assert_eq!(
        [0, 1, 2, 32, 512].map(|n| watches(n).len()),
        [0, 0, 2, 10, 18]
    );
}

/// Every number becomes another one, of the kind that is asked.
#[test]
fn every_number_changes() {
    for x in 0..=u16::MAX {
        let old = x.to_le_bytes();
        let kind = |f| {
            u16::from_le_bytes(
                filled(&old, Stored::Bf16, f).expect("whole")[..]
                    .try_into()
                    .expect("two"),
            )
        };
        let value = |b: u16| f32::from_bits(u32::from(b) << 16);
        assert!(value(kind(Fill::Nan)).is_nan() && value(kind(Fill::Infinite)).is_infinite());
        assert!(value(kind(Fill::Other)).abs() == 1024.0 && kind(Fill::Other) != x);
        let beside = filled(&[old, old].concat(), Stored::Bf16, Fill::Other).expect("whole");
        assert_ne!(beside[2..], old, "the second of two");
    }
    for x in 0..=u8::MAX {
        assert_ne!(filled(&[x], Stored::Fp8E4m3, Fill::Other), Some(vec![x]));
    }
    assert_eq!(filled(&[0; 3], Stored::Bf16, Fill::Nan), None);
    let two = [3f32, 4f32].map(f32::to_le_bytes).concat();
    assert_eq!(
        filled(&two, Stored::F32, Fill::Other),
        Some([1024f32, -1024f32].map(f32::to_le_bytes).concat())
    );
}

/// A number that is not finite is let through in the place of any, a finite one only where it
/// stood.
#[test]
fn another_finite_number_is_never_let_through() {
    let two = |a: u16, b: u16| [a.to_le_bytes(), b.to_le_bytes()].concat();
    let ask = |now: Vec<u8>| same_or_not_finite(&two(0x3f80, 0x4000), &now, Stored::Bf16);
    assert!(
        ask(two(0x3f80, 0x4000))
            && ask(two(0x7fc0, 0x4000))
            && ask(two(0x3f80, 0xff80))
            && ask(two(0xffff, 0x7f80))
    );
    assert!(
        !ask(two(0x3f81, 0x4000))
            && !ask(two(0x7fc0, 0x3f80))
            && !ask(two(0x7f7f, 0x4000))
            && !ask(vec![0x80, 0x3f])
    );
    let one = |now: f32| same_or_not_finite(&1f32.to_le_bytes(), &now.to_le_bytes(), Stored::F32);
    assert!(one(1.0) && one(f32::NAN) && one(f32::NEG_INFINITY) && !one(-1.0) && !one(f32::MAX));
    let code = |now| same_or_not_finite(&[0x10], &[now], Stored::Fp8E4m3);
    assert!(code(0x10) && code(0x7f) && code(0xff) && !code(0x7e) && !code(0x90));
}

/// The numbers of a row are told by the codec, a code's scale by its own form; a word is not
/// filled.
#[test]
fn a_cell_is_stored_as_its_codec_says() {
    let of = |id| [0, 1].map(|cell| Stored::of(id, cell));
    assert_eq!(of("coral/bf16"), [Some(Stored::Bf16), None]);
    assert_eq!(
        of("coral/fp8-e4m3-blk"),
        [Some(Stored::Fp8E4m3), Some(Stored::F32)]
    );
    assert_eq!([of("coral/i32"), of("coral/fp8-e5m2-blk")], [[None; 2]; 2]);
}

/// **A marked result says what became of it**, so that another finite number beside a NaN is told
/// from a result that is none.
#[test]
fn a_marked_result_says_what_became_of_it() {
    let bytes = |x: [f32; 3]| x.map(f32::to_le_bytes).concat();
    let was = bytes([1.0, 2.0, 3.0]);
    let told = |x| what_became(&was, &bytes(x), Some(Stored::F32));
    assert_eq!(
        told([1.0, f32::NAN, f32::INFINITY]),
        "of whose 3 numbers 2 are others, 2 of them not finite, as number 1: 2, now NaN,"
    );
    assert_eq!(
        told([f32::NAN, 2.0, 2.5]),
        "of whose 3 numbers 2 are others, 1 of them not finite, as number 2: 3, now 2.5,"
    );
    assert_eq!(
        what_became(&[0x80, 0x3f], &[0xc0, 0x7f], Some(Stored::Bf16)),
        "of whose 1 numbers 1 are others, 1 of them not finite, as number 0: 1, now NaN,"
    );
    assert_eq!(what_became(&[0], &[1], None), "whose bytes are others");
}
