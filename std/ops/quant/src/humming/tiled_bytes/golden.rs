//! **The bytes that Humming 0.1.19 itself writes**, for a matrix of 128 x 128 codes without a
//! repeating pattern and for its scales, compared with what [`codes_into`] and [`scales_into`]
//! write.
//!
//! Humming's own two functions made them on a CPU: `weight_repack_nk`
//! (`include/humming/kernel/process.cuh`, sha256
//! `3d4b0d56aa1bd877de0071c8a499f258680ac543cd1a60ec336615426705ba4e`), compiled unmodified, 32
//! threads a block, for FP4 weights with FP8 rows, a packed K and interleave mode 2; and
//! `transform_humming_weight_scale` (`transform.py`, sha256
//! `0d9197adc80cb6fd5d078fb5a4e86cce7970cb96938f7b5862396ac73b1e24b3`). The codes have no minus
//! zero, because Humming replaces it before it lays them out.
use super::{codes_into, scales_into};

/// Pseudorandom bytes, the same on every run.
fn bytes(n: usize) -> Vec<u8> {
    let mut x = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 32) as u8
    };
    (0..n).map(|_| next()).collect()
}

/// The 64-bit FNV-1a hash of the bytes.
fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xCBF2_9CE4_8422_2325, |h, x| {
        (h ^ u64::from(*x)).wrapping_mul(0x100_0000_01B3)
    })
}

/// A wrong order of the words: for each position, the position in the right form whose word stands
/// there.
type From = fn(usize) -> usize;

const N: usize = 128;
/// The words of a tile of 64 x 64 codes.
const TILE: usize = 512;

/// The matrix, two codes a byte, with no minus zero.
fn matrix() -> Vec<u8> {
    let none = |c: u8| if c == 8 { 0 } else { c };
    bytes(N * N / 2)
        .iter()
        .map(|b| none(b & 15) | none(b >> 4) << 4)
        .collect()
}

fn words(form: &[u8]) -> Vec<u32> {
    form.chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
}

/// The positions among those in `WORDS` at which `form` differs from Humming's word, and whether
/// all of its bytes are Humming's.
fn against(form: &[u32]) -> (Vec<usize>, bool) {
    let other = WORDS
        .iter()
        .filter(|(at, word)| form[*at] != *word)
        .map(|(at, _)| *at)
        .collect();
    (
        other,
        fnv(&form
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>())
            == LAID,
    )
}

/// **Every byte of four tiles is Humming's.** Three wrong orders are detected both by the words
/// written out in `WORDS` and by the hash of the whole: the two halves of a tile's columns
/// exchanged, the tiles laid out row by row, and the rows of a tile in another order.
#[test]
fn four_tiles_are_hummings_own_bytes() {
    let src = matrix();
    assert_eq!(fnv(&src), FILE, "the matrix is another one");
    let mut form = vec![];
    codes_into(&src, N as u64, N as u64, 1, &mut form).expect("whole tiles");
    let form = words(&form);
    assert_eq!(against(&form), (vec![], true));

    let moved = |from: From| (0..form.len()).map(|w| form[from(w)]).collect::<Vec<u32>>();
    let other_orders: [(&str, From); 3] = [
        ("the halves of a tile", |w| w ^ 2),
        ("the tiles row by row", |w| {
            [0, 2, 1, 3][w / TILE] * TILE + w % TILE
        }),
        ("the rows of a tile", |w| w ^ 16),
    ];
    for (name, from) in other_orders {
        let (other, whole) = against(&moved(from));
        println!("{name}: {} of the written words are others", other.len());
        assert!(!whole && !other.is_empty(), "{name}: not seen");
    }
}

/// **Every scale is where Humming puts it**: 128 rows of 4 blocks, bytes from 118 to 129, each less
/// by 117. A row-by-row order and an order without the lanes are both detected.
#[test]
fn the_scales_are_hummings_own_bytes() {
    let src: Vec<u8> = bytes(N * 4).iter().map(|b| 118 + b % 12).collect();
    assert_eq!(fnv(&src), SCALES_FILE, "the scales are others");
    let mut got = vec![];
    assert!(scales_into(&src, N, 4, 117, &mut got));
    let other: Vec<usize> = SCALES
        .iter()
        .filter(|(at, s)| got[*at] != *s)
        .map(|(at, _)| *at)
        .collect();
    assert_eq!((other, fnv(&got)), (vec![], SCALES_LAID));
    let less: Vec<u8> = src.iter().map(|b| b - 117).collect();
    assert_ne!(fnv(&less), SCALES_LAID, "row by row");
    assert_ne!(
        fnv(&(0..N * 4)
            .map(|q| less[q % N * 4 + q / N])
            .collect::<Vec<u8>>()),
        SCALES_LAID,
        "no lanes"
    );
}

/// The hashes of the file's codes and of the same codes laid out in tiles: 8,192 bytes, the tiled
/// ones with sha256 `1c157f54aa92875e7e40a0374cb5c24ebd318e8933efa552b69224f552fc3a62`.
const FILE: u64 = 0x7E2B_C325_00BC_CDFC;
const LAID: u64 = 0x9716_550E_D50A_0370;
/// Words of the tiled form with their positions: in each of the four tiles, rows 1, 7, 31 and 63,
/// from both halves of its columns.
const WORDS: [(usize, u32); 16] = [
    (22, 0xFE8F_1919),
    (112, 0x6497_027E),
    (243, 0x7D41_A22C),
    (497, 0x532E_C369),
    (534, 0x93C1_0896),
    (624, 0xFC8A_630E),
    (755, 0x5B3C_19A3),
    (1009, 0x6445_61E7),
    (1046, 0x4EE4_E8AB),
    (1136, 0x1F34_703F),
    (1267, 0x0A49_ACC5),
    (1521, 0x981F_127B),
    (1558, 0x51E4_08E5),
    (1648, 0xD701_0680),
    (1779, 0x0BEC_F779),
    (2033, 0x61CC_D405),
];
/// The hashes of the file's scales and of the same scales in the order that the product reads: 512
/// bytes, the reordered ones with sha256
/// `9115ead73ac90258a74b38cc143ee325346d5b9dcb3053172e85ac5fe548220e`.
const SCALES_FILE: u64 = 0x70A1_7C17_C74B_B733;
const SCALES_LAID: u64 = 0x1B26_353B_5CBF_C0ED;
/// Stored scales with their positions.
const SCALES: [(usize, u8); 16] = [
    (1, 3),
    (9, 8),
    (63, 8),
    (64, 8),
    (100, 6),
    (127, 1),
    (128, 4),
    (137, 4),
    (191, 9),
    (255, 11),
    (256, 6),
    (300, 2),
    (383, 11),
    (385, 5),
    (450, 9),
    (511, 2),
];
