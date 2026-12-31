//! `ByteMemory::word` where its bytes lie in one region, in two, or under a newer region: always
//! the integer of the bytes that `ByteMemory::byte` gives one at a time.
use coral_spec::model::value::WordKindData;
use coral_spec::model::value::WordKindData::{I32, I64, U32, U64, U8};
use coral_plan_analysis::args::DeviceAddr;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::kind_width;

fn at(offset: u64) -> DeviceAddr {
    DeviceAddr { device: 3, offset }
}

/// The integer of kind `kind` at `offset`, put together from its bytes.
fn by_bytes(m: &ByteMemory, offset: u64, kind: WordKindData) -> Option<i64> {
    let b: Vec<u8> = (offset..offset + kind_width(&kind))
        .map(|o| m.byte(at(o)))
        .collect::<Option<_>>()?;
    match kind {
        U8 => Some(i64::from(b[0])),
        U32 => Some(i64::from(u32::from_le_bytes(b.try_into().ok()?))),
        I32 => Some(i64::from(i32::from_le_bytes(b.try_into().ok()?))),
        U64 => i64::try_from(u64::from_le_bytes(b.try_into().ok()?)).ok(),
        I64 => Some(i64::from_le_bytes(b.try_into().ok()?)),
    }
}

#[test]
fn a_word_across_two_regions() {
    let mut m = ByteMemory::empty();
    assert!(m.put(at(8), vec![1, 2, 3, 4]) && m.put(at(12), vec![5, 6, 7, 8]));
    assert_eq!(m.word(at(8), U32), Some(0x0403_0201)); // whole in the older region
    assert_eq!(m.word(at(12), U32), Some(0x0807_0605)); // whole in the newer one
    assert_eq!(m.word(at(10), U32), Some(0x0605_0403));
    assert_eq!(m.word(at(8), I64), Some(0x0807_0605_0403_0201));
    assert_eq!(m.word(at(13), U32), None); // its last byte is not known
    assert_eq!(m.word(at(7), U32), None); // its first byte is not known
}

/// A newer region over the first, the middle or the last bytes of a word counts, though an older
/// one has the whole word.
#[test]
fn a_newer_region_over_part_of_a_word() {
    for (offset, bytes, want) in [
        (8, vec![9], 0x0403_0209),
        (9, vec![9, 9], 0x0409_0901),
        (11, vec![9], 0x0903_0201),
        (6, vec![9, 9, 9], 0x0403_0209),
        (11, vec![9, 9], 0x0903_0201),
        (12, vec![9], 0x0403_0201), // just past it
        (7, vec![9], 0x0403_0201),  // just before it
        (9, vec![], 0x0403_0201),
    ] {
        let mut m = ByteMemory::empty();
        assert!(m.put(at(8), vec![1, 2, 3, 4]));
        m.replace(at(offset), bytes);
        assert_eq!(m.word(at(8), U32), Some(want), "a region at {offset}");
        m.replace(
            DeviceAddr {
                device: 4,
                offset: 8,
            },
            vec![7; 4],
        ); // another device's bytes
        assert_eq!(
            m.word(at(8), U32),
            Some(want),
            "a region at {offset}, then another device"
        );
    }
}

/// 2,000 memories of up to eight overlapping regions, every kind at every address near them.
#[test]
fn every_word_is_its_bytes() {
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 8) % n
    };
    let (mut known, mut unknown) = (0, 0);
    for _ in 0..2_000 {
        let mut m = ByteMemory::empty();
        for _ in 0..next(9) {
            let (offset, len) = (next(24), next(14));
            m.replace(at(offset), (0..len).map(|_| next(256) as u8).collect());
        }
        for offset in 0..40 {
            for kind in [U8, U32, I32, U64, I64] {
                let got = m.word(at(offset), kind);
                assert_eq!(
                    got,
                    by_bytes(&m, offset, kind),
                    "{} bytes at {offset} of {m:?}",
                    kind_width(&kind)
                );
                *(if got.is_some() {
                    &mut known
                } else {
                    &mut unknown
                }) += 1;
            }
        }
    }
    assert!(known > 50_000 && unknown > 50_000, "{known} {unknown}");
}
