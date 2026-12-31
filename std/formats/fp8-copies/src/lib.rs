//! **Writes a matrix of the checkpoint a second time, in FP8**, for `coral pin`: E4M3 codes and one
//! scale for each block, in a file beside the checkpoint. The arithmetic is vLLM's (v0.34.0). A
//! block's scale is its largest magnitude divided by 448, the largest number of the format. A code
//! is the number divided by its scale and rounded to the nearest code, to the even one of two
//! equally near.
//!
//! An application wraps a model that asks for such copies in [`WithFp8Copies`]. The startup that
//! all applications share knows no number format.
//!
//! At startup only the pinned digest of the file of codes is checked, not that the codes were made
//! from the matrix that the copy names. So a model may use such a copy only in a network that
//! proposes draft tokens, and nowhere else.
#![forbid(unsafe_code)]

use coral_plan_schema::config::{ConfigReader, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{
    elements, CheckpointTensor, Fp8WeightCopy, MadeTable, TokenFamily, TokenModel,
};

/// Model `M`, with its matrix copies written in FP8. Everything else is `M`'s.
#[derive(Clone, Copy, Debug)]
pub struct WithFp8Copies<M>(pub M);

impl<M: ModelSpec> ModelSpec for WithFp8Copies<M> {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        self.0.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        self.0.reference(config)
    }
}

impl<M: TokenFamily> TokenFamily for WithFp8Copies<M> {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        self.0.read(source)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        self.0.tables(source)
    }

    fn coded_copies(&self, source: ConfigReader) -> Result<Vec<Fp8WeightCopy>, String> {
        self.0.coded_copies(source)
    }

    fn coded(&self, copy: &Fp8WeightCopy, bf16: &[u8]) -> Result<[MadeTable; 2], String> {
        made(copy, bf16)
    }
}

/// The largest number of FP8 E4M3.
const LARGEST: f32 = 448.0;
/// The least value that a block's largest magnitude counts as, so that a block of zeros has a
/// scale.
const LEAST: f32 = 1e-10;
/// The bytes of one element of the checkpoint's matrix.
const BF16: usize = 2;

/// The codes and the scales of the matrix of `copy`, whose bytes are `bf16`.
///
/// # Errors
/// The bytes are not a matrix of this shape, the number of columns or a side of a block is 0, or a
/// number is not finite, so that its block has no scale.
fn made(copy: &Fp8WeightCopy, bf16: &[u8]) -> Result<[MadeTable; 2], String> {
    let Fp8WeightCopy {
        source: CheckpointTensor { name, shape },
        block,
        ..
    } = copy;
    let size = |n: u64| {
        usize::try_from(n)
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| format!("{name}: a size of {n}"))
    };
    let [rows, cols] = shape[..] else {
        return Err(format!("{name}: {} dimensions, and no matrix", shape.len()));
    };
    let (cols, high, wide) = (size(cols)?, size(block[0])?, size(block[1])?);
    if bf16.len() as u64 != elements(&[rows, cols as u64, BF16 as u64]) {
        return Err(format!(
            "{name}: {} bytes are no {rows} x {cols} numbers of 16 bits",
            bf16.len()
        ));
    }
    let (mut codes, mut scales) = (Vec::with_capacity(bf16.len() / BF16), Vec::new());
    for lines in bf16.chunks(high * cols * BF16) {
        // Without the sign bit, the bits of finite floats are ordered as their magnitudes are, and
        // those of infinities and NaNs are above them all.
        let mut most = vec![0; cols.div_ceil(wide)];
        for line in lines.chunks_exact(cols * BF16) {
            for (most, part) in most.iter_mut().zip(line.chunks(wide * BF16)) {
                *most = words(part).fold(*most, |a, w| a.max(w & 0x7fff));
            }
        }
        let most: Vec<f32> = most.into_iter().map(number).collect();
        if most.iter().any(|m| !m.is_finite()) {
            return Err(format!("{name}: a number that is not finite"));
        }
        let of_blocks: Vec<f32> = most.iter().map(|m| m.max(LEAST) / LARGEST).collect();
        for line in lines.chunks_exact(cols * BF16) {
            for (scale, part) in of_blocks.iter().zip(line.chunks(wide * BF16)) {
                codes.extend(words(part).map(|w| code(number(w) / scale)));
            }
        }
        scales.extend(of_blocks.iter().flat_map(|s| s.to_le_bytes()));
    }
    let blocks = vec![rows.div_ceil(block[0]), shape[1].div_ceil(block[1])];
    Ok([
        MadeTable {
            name: copy.codes,
            dtype: "F8_E4M3",
            shape: shape.clone(),
            bytes: codes,
        },
        MadeTable {
            name: copy.scales,
            dtype: "F32",
            shape: blocks,
            bytes: scales,
        },
    ])
}

fn words(bf16: &[u8]) -> impl Iterator<Item = u16> + '_ {
    bf16.chunks_exact(BF16)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
}

/// The value of a bf16 number, whose bits are the upper half of those of an f32.
fn number(bf16: u16) -> f32 {
    f32::from_bits(u32::from(bf16) << 16)
}

/// The FP8 E4M3 code nearest to `x`, the even one of two equally near. Beyond the largest number of
/// the format, the code of that number with the sign of `x`.
fn code(x: f32) -> u8 {
    // `CUT`: the fraction bits of an f32 below the three that a code keeps. `APART`: the difference
    // of the two exponent biases, in the place of a code's exponent field.
    const CUT: u32 = 23 - 3;
    const APART: u32 = (127 - 7) << 3;
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let size = x.abs().min(LARGEST);
    // Below 2^-6 the format's numbers are the multiples of 2^-9. Rounding can give 8, which is the
    // code of 2^-6 itself.
    if size < 1.0 / 64.0 {
        return sign | (size * 512.0).round_ties_even() as u8;
    }
    let (kept, rest) = (size.to_bits() >> CUT, size.to_bits() & ((1 << CUT) - 1));
    let half = 1 << (CUT - 1);
    let up = rest > half || (rest == half && kept % 2 == 1);
    sign | (kept + u32::from(up) - APART) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The number that a code stands for, by the format's definition.
    fn of_code(code: u8) -> f64 {
        let (e, m) = (i32::from(code >> 3 & 15), f64::from(code & 7));
        let size = if e == 0 {
            m / 512.0
        } else {
            (1.0 + m / 8.0) * 2f64.powi(e - 7)
        };
        if code >> 7 == 1 {
            -size
        } else {
            size
        }
    }

    /// The format's number nearest to `x`, found by trying every code; the even code of two equally
    /// near.
    fn nearest(x: f64) -> f64 {
        let far = |c: &u8| ((of_code(*c) - x.abs()).abs(), c % 2);
        let best = (0..127u8)
            .min_by(|a, b| far(a).partial_cmp(&far(b)).expect("numbers"))
            .expect("a code");
        of_code(best) * x.signum()
    }

    fn bf16(numbers: &[f32]) -> Vec<u8> {
        numbers
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    fn copy(shape: [u64; 2], block: [u64; 2]) -> Fp8WeightCopy {
        let of = CheckpointTensor {
            name: "w".into(),
            shape: shape.into(),
        };
        Fp8WeightCopy {
            file: "w.safetensors",
            source: of,
            codes: "c",
            scales: "s",
            block,
        }
    }

    fn scales(t: &MadeTable) -> Vec<f32> {
        t.bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// **Every code is the nearest one**: each number of the format gets its own code, the midpoint
    /// of two neighbours the even one, and a number just beside the midpoint the code on its side.
    #[test]
    fn a_number_gets_the_nearest_code() {
        for c in (0..127u8).chain(128..255) {
            assert_eq!(code(of_code(c) as f32), c, "{c:#x}");
        }
        for c in 0..126u8 {
            let middle = ((of_code(c) + of_code(c + 1)) / 2.0) as f32;
            let [below, above] =
                [-1, 1].map(|by| f32::from_bits(middle.to_bits().wrapping_add_signed(by)));
            assert_eq!(
                [below, middle, above].map(code),
                [c, c + c % 2, c + 1],
                "{c:#x}"
            );
            assert_eq!(
                [below, middle, above].map(|x| code(-x)),
                [c, c + c % 2, c + 1].map(|c| c | 0x80),
                "{c:#x}"
            );
        }
        assert_eq!([449.0, 1e9, -1e9].map(code), [0x7e, 0x7e, 0xfe]);
    }

    /// Six rows of ten numbers in blocks of 4 x 4, with numbers of a different size in each block.
    /// The last row of blocks and the last block of each row are smaller than 4 x 4.
    fn small() -> (Fp8WeightCopy, Vec<f32>) {
        let one = |i: u32| {
            let (row, col) = (i / 10, i % 10);
            let size = 0.02 * (1 + 2 * (row / 4) + col / 4) as f32;
            let x = size * ((i * 37 % 61) as f32 / 30.0 - 1.0);
            f32::from_bits(x.to_bits() & 0xffff_0000)
        };
        (copy([6, 10], [4, 4]), (0..60).map(one).collect())
    }

    /// The indices at which `made` differs from vLLM's formula for `w`, computed one element at a
    /// time: `scale = block.abs().max().clamp_min(1e-10) / 448`, `code = (block /
    /// scale).clamp(-448, 448).to(float8_e4m3fn)`.
    fn others(c: &Fp8WeightCopy, w: &[f32], [codes, scale]: &[MadeTable; 2]) -> Vec<usize> {
        let (rows, cols) = (c.source.shape[0] as usize, c.source.shape[1] as usize);
        let (high, wide) = (c.block[0] as usize, c.block[1] as usize);
        let scale = scales(scale);
        let wrong = |i: &usize| {
            let (row, col) = (i / cols, i % cols);
            let (top, left) = (row / high * high, col / wide * wide);
            let block = (top..rows.min(top + high))
                .flat_map(|r| (left..cols.min(left + wide)).map(move |c| w[r * cols + c]));
            let want = block.fold(0.0, |a: f32, x| a.max(x.abs())).max(1e-10) / 448.0;
            let of_block = scale[row / high * cols.div_ceil(wide) + col / wide];
            of_block != want || of_code(codes.bytes[*i]) != nearest(f64::from(w[*i] / want))
        };
        (0..w.len()).filter(wrong).collect()
    }

    /// **The codes and scales are those of vLLM's formula**, each scale at its own block. The
    /// comparison also finds three planted faults: a scale with one bit flipped, two scales
    /// swapped, and a code with one bit flipped.
    #[test]
    fn the_codes_are_those_of_vllms_formula() {
        let (c, w) = small();
        let made = super::made(&c, &bf16(&w)).expect("codes");
        assert_eq!(
            (made[0].name, made[0].dtype, &made[0].shape[..]),
            ("c", "F8_E4M3", &[6, 10][..])
        );
        assert_eq!(
            (made[1].name, made[1].dtype, &made[1].shape[..]),
            ("s", "F32", &[2, 3][..])
        );
        assert_eq!((made[0].bytes.len(), scales(&made[1]).len()), (60, 6));
        assert_eq!(others(&c, &w, &made), [0usize; 0]);

        let mut wrong = made.clone();
        wrong[1].bytes[4] ^= 1;
        let second_block: Vec<usize> = (0..4)
            .flat_map(|r| (4..8).map(move |c| r * 10 + c))
            .collect();
        assert_eq!(others(&c, &w, &wrong), second_block, "one scale, one bit");
        let mut wrong = made.clone();
        let (first, second) = wrong[1].bytes.split_at_mut(4);
        first.swap_with_slice(&mut second[..4]);
        assert_eq!(others(&c, &w, &wrong).len(), 32, "two scales exchanged");
        let mut wrong = made;
        wrong[0].bytes[17] ^= 1;
        assert_eq!(others(&c, &w, &wrong), [17]);
    }

    /// Four numbers whose codes were worked out by hand: 1, 224, -2 and 0. Each column is a block,
    /// whose largest magnitude gets the code of 448.
    #[test]
    fn a_columns_largest_number_becomes_the_formats_largest() {
        let made = made(&copy([2, 2], [2, 1]), &bf16(&[1.0, 224.0, -2.0, 0.0])).expect("codes");
        assert_eq!(made[0].bytes, [0x76, 0x7e, 0xfe, 0]);
        assert_eq!(
            (&made[1].shape[..], scales(&made[1])),
            (&[1, 2][..], vec![2.0 / 448.0, 0.5])
        );
    }

    /// A block of zeros gets the least scale, and its codes are zeros that keep their signs. The
    /// block beside it has its own scale.
    #[test]
    fn a_block_of_zeros_has_a_scale() {
        let c = copy([2, 4], [2, 2]);
        let made =
            super::made(&c, &bf16(&[0.0, -0.0, 1.0, 2.0, 0.0, 0.0, -4.0, 0.0])).expect("codes");
        assert_eq!(made[0].bytes, [0, 0x80, 0x6e, 0x76, 0, 0, 0xfe, 0]);
        assert_eq!(scales(&made[1]), [1e-10 / 448.0, 4.0 / 448.0]);
        assert!(scales(&made[1])[0] > 0.0);
    }

    /// Whatever is not a matrix of finite numbers is refused, and the message names the tensor: a
    /// missing element, a number that is not finite at any place, a shape that is not a matrix, and
    /// a block with a side of 0.
    #[test]
    fn what_is_no_matrix_of_finite_numbers_is_refused() {
        let (c, w) = small();
        let refused = |c: &Fp8WeightCopy, bytes: &[u8], why: &str| {
            let said = made(c, bytes).expect_err(why);
            assert!(said.starts_with("w: ") && said.contains(why), "{said}");
        };
        refused(&c, &bf16(&w[1..]), "118 bytes are no 6 x 10 numbers");
        for (at, bad) in [
            (0, f32::NAN),
            (59, f32::INFINITY),
            (30, f32::NEG_INFINITY),
            (13, f32::NAN),
        ] {
            let mut w = w.clone();
            w[at] = bad;
            refused(&c, &bf16(&w), "not finite");
        }
        refused(&copy([6, 10], [4, 0]), &bf16(&w), "a size of 0");
        let line = CheckpointTensor {
            name: "w".into(),
            shape: vec![60],
        };
        refused(
            &Fp8WeightCopy { source: line, ..c },
            &bf16(&w),
            "1 dimensions",
        );
    }
}
