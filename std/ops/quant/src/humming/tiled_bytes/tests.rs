//! The tiled form, read back at the positions that `size_at` and `sign_at` name, is the file's
//! matrix with minus zero as zero. A changed bit or two exchanged experts change the form, the
//! first words of a tile match words written out here, and unsupported sizes are refused.
use super::{codes_into, scales_into};

/// Pseudorandom bytes, the same on every run.
fn bytes(n: usize) -> Vec<u8> {
    let mut x = 0x2545_F491_4F6C_DD1D_u64;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect()
}

fn half(b: &[u8], e: usize) -> u8 {
    b[e / 2] >> (e % 2 * 4) & 15
}

fn tiled(src: &[u8], n: usize, k: usize, experts: usize) -> Option<Vec<u8>> {
    let mut dst = vec![0xAA; 3];
    codes_into(src, n as u64, k as u64, experts as u64, &mut dst).map(|()| dst)
}

/// Number `(r, c)` of matrix `x`, read back from the tiled form by the inverse of the layout.
fn read(b: &[u8], (n, k): (usize, usize), x: usize, r: usize, c: usize) -> u8 {
    let word = c / 64 * 8 * n
        + r / 64 * 512
        + r % 64 / 16 * 128
        + r % 8 * 16
        + c % 16 / 4 * 4
        + c % 64 / 32 * 2
        + r % 16 / 8;
    let at = |i: usize| half(b, x * n * k + word * 8 + i);
    at(c % 32 / 16 * 4 + c % 4) & 7 | at(c % 4 * 2 + c % 32 / 16) & 8
}

/// Every number of three matrices of 128 x 192 is read back.
#[test]
fn the_form_read_back_is_the_file() {
    let (n, k, experts) = (128, 192, 3);
    let src = bytes(experts * n * k / 2);
    let form = tiled(&src, n, k, experts).expect("whole tiles");
    assert_eq!(form.len(), src.len());
    let mut zeros = 0;
    for x in 0..experts {
        for r in 0..n {
            for c in 0..k {
                let code = half(&src, x * n * k + r * k + c);
                zeros += usize::from(code == 8);
                assert_eq!(
                    read(&form, (n, k), x, r, c),
                    if code == 8 { 0 } else { code },
                    "expert {x}, number ({r}, {c})"
                );
            }
        }
    }
    assert!(zeros > 1000, "the file has minus zeros");
}

/// Negative controls: reading the sign beside its size, one changed bit in the file, two experts
/// exchanged.
#[test]
fn faults_change_the_form() {
    let (n, k) = (64, 128);
    let src = bytes(2 * n * k / 2);
    let form = tiled(&src, n, k, 2).expect("whole tiles");
    let beside = |r: usize, c: usize| {
        let word = c / 64 * 8 * n
            + r % 64 / 16 * 128
            + r % 8 * 16
            + c % 16 / 4 * 4
            + c % 64 / 32 * 2
            + r % 16 / 8;
        half(&form, word * 8 + c % 32 / 16 * 4 + c % 4)
    };
    let wrong = (0..n * k)
        .filter(|&e| beside(e / k, e % k) != half(&src, e))
        .count();
    assert!(wrong > n * k / 4, "{wrong} numbers have another sign there");
    let mut one = src.clone();
    one[100] ^= 1;
    let other = tiled(&one, n, k, 2).expect("whole tiles");
    assert_eq!(form.iter().zip(&other).filter(|(a, b)| a != b).count(), 1);
    let (a, b) = src.split_at(n * k / 2);
    assert_ne!(tiled(&[b, a].concat(), n, k, 2), Some(form));
}

#[test]
fn other_sizes_are_refused() {
    let src = bytes(64 * 64 / 2);
    assert!(tiled(&src, 64, 64, 1).is_some());
    for (n, k, experts) in [
        (32, 128, 1),
        (64, 32, 2),
        (64, 64, 2),
        (0, 64, 1),
        (64, 0, 1),
        (128, 64, 1),
    ] {
        assert_eq!(tiled(&src, n, k, experts), None, "{n} x {k}, {experts}");
    }
    assert_eq!(tiled(&src[1..], 64, 64, 1), None);
    assert_eq!(tiled(&[], 64, 64, 0), None, "no matrix");
}

/// The position of row `r` in a block of scales: the kernel's eight lanes take 64 rows.
fn lane(r: usize) -> usize {
    r / 64 * 64 + r % 8 * 8 + r % 64 / 8
}

/// The scales are stored block after block, in the order of the eight lanes: the positions of some
/// rows are written out, and every scale is read back.
#[test]
fn scales_stand_block_after_block() {
    let (n, groups, shift) = (128, 4, 117);
    let src: Vec<u8> = bytes(n * groups).iter().map(|b| 118 + b % 12).collect();
    let mut dst = vec![7];
    assert!(scales_into(&src, n, groups, shift, &mut dst));
    assert_eq!((dst.len(), dst[0]), (1 + n * groups, 7));
    for (q, row) in [
        (0, 0),
        (1, 8),
        (7, 56),
        (8, 1),
        (63, 63),
        (64, 64),
        (65, 72),
    ] {
        assert_eq!(
            dst[1 + n + q],
            src[row * groups + 1] - shift,
            "stored scale {q} of block 1"
        );
    }
    for (e, &b) in src.iter().enumerate() {
        let (r, g) = (e / groups, e % groups);
        assert_eq!(dst[1 + g * n + lane(r)], b - shift);
    }
}

/// **A byte that is no scale is stored as 0.** Of all 256 byte values, the twelve above the shift
/// are stored less by the shift, and all others as 0. No subtraction wraps around.
#[test]
fn a_byte_that_is_no_scale_is_none_where_it_is_stored() {
    let src: Vec<u8> = (0..=255).collect();
    for shift in [0u8, 117, 242] {
        let mut dst = vec![];
        assert!(scales_into(&src, 64, 4, shift, &mut dst));
        for b in 0..256 {
            let scale = (1..=12).any(|above| b == usize::from(shift) + above);
            let want = if scale { b - usize::from(shift) } else { 0 };
            assert_eq!(
                usize::from(dst[b % 4 * 64 + lane(b / 4)]),
                want,
                "byte {b} less by {shift}"
            );
        }
    }
    let mut dst = vec![3];
    assert!(!scales_into(&src, 64, 3, 117, &mut dst) && !scales_into(&src, 32, 8, 117, &mut dst));
    assert!(!scales_into(&[], 64, 0, 117, &mut dst));
    assert!(
        !scales_into(&src, 64, 4, 243, &mut dst),
        "its twelfth scale is 255, which is no number"
    );
    assert_eq!(dst, [3]);
}

/// **The first words of a tile** whose code at `(r, c)` is `(r + c) % 16`.
#[test]
fn the_first_words_of_a_tile() {
    let src: Vec<u8> = (0..64 * 64)
        .step_by(2)
        .map(|e| (((e / 64 + e % 64) % 16) | (((e / 64 + e % 64 + 1) % 16) << 4)) as u8)
        .collect();
    let form = tiled(&src, 64, 64, 1).expect("one tile");
    let words: Vec<u32> = form
        .chunks(4)
        .take(WORDS.len())
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    assert_eq!(words, WORDS);
}

/// These words come from a second, independent program for the same form. For an expert of
/// DeepSeek-V4-Flash, that program gave the bytes that `weight_repack_nk` of Humming 0.1.19 writes
/// when run on a host.
const WORDS: [u32; 8] = [
    0x3210_3210,
    0xBA98_BA10,
    0x3210_3210,
    0xBA98_BA10,
    0x7654_7654,
    0xFEDC_FEDC,
    0x7654_7654,
    0xFEDC_FEDC,
];
