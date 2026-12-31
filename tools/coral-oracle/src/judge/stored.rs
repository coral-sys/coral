//! **Stored element types**: the formats a kernel stores its outputs in, each with its value, one
//! unit in the last place, a store (round to nearest, ties to even) and the bytes of a value. bf16
//! and fp16 round as the GPU kernels' stores do; FP8 E4M3 is OCP's `e4m3fn` (no infinities, `0x7f`
//! and `0xff` NaN). Plain functions over little-endian bytes; nothing here is spec.

use crate::threads::fill_pieces;
use std::sync::LazyLock;

/// The quiet bit of a bf16 NaN (the top mantissa bit).
const BF16_QUIET_BIT: u16 = 0x0040;
/// Half a bf16 unit in the last place, less one, in f32 bits: adding it plus the kept bit's parity
/// to an f32's bits rounds the top 16 bits to nearest, ties to even.
const F32_TO_BF16_HALF_ULP: u32 = 0x7fff;

/// The sign bit of an IEEE half.
const F16_SIGN: u16 = 0x8000;
/// The mantissa bits of an IEEE half.
const F16_MANT_BITS: i32 = 10;
/// The mantissa field of an IEEE half.
const F16_MANT_MASK: u16 = (1 << F16_MANT_BITS) - 1;
/// The exponent field of an IEEE half, after shifting the mantissa out: all ones means an infinity
/// or a NaN.
const F16_EXP_MAX: u16 = 0x1f;
/// [`F16_EXP_MAX`] as a signed exponent field, for matching.
const F16_EXP_INF: i32 = F16_EXP_MAX as i32;
/// The exponent bias of an IEEE half.
const F16_BIAS: i32 = 15;
/// The exponent of an IEEE half's smallest normal number (`2^-14`).
const F16_MIN_NORMAL_EXP: i32 = 1 - F16_BIAS;
/// The exponent of an IEEE half's subnormal step (`2^-24`).
const F16_SUBNORMAL_EXP: i32 = -24;
/// A half's significand scale: the mantissa field counts `1 / 2^10` steps.
const F16_MANT_SCALE: f32 = (1u32 << F16_MANT_BITS) as f32;
/// A rounded significand (implicit bit included) that reached `2^11` carries into the next
/// exponent.
const F16_SIG_CARRY: u32 = 2 << F16_MANT_BITS;
/// The bits of an IEEE half infinity (sign clear).
const F16_INF: u16 = F16_EXP_MAX << F16_MANT_BITS;
/// The bits of the canonical quiet NaN of an IEEE half.
const F16_QUIET_NAN: u16 = F16_INF | (1 << (F16_MANT_BITS - 1));
/// The smallest magnitude that rounds to a half infinity: the largest finite half, 65504, plus half
/// its ulp (16).
const F16_OVERFLOW: f64 = 65520.0;

/// The sign bit of an FP8 E4M3 byte.
const E4M3_SIGN: u8 = 0x80;
/// The magnitude bits of an FP8 E4M3 NaN (exponent and mantissa all ones; the `fn` variant has no
/// infinity).
const E4M3_NAN: u8 = 0x7f;
/// The largest finite FP8 E4M3 magnitude code (448).
const E4M3_MAX_CODE: u8 = E4M3_NAN - 1;
/// The largest finite FP8 E4M3 (`fn` variant) value.
pub const E4M3_MAX: f32 = 448.0;

/// The exponent `e` of the normal number `x`, `2^e <= |x| < 2^(e+1)`, as its bits hold it. The
/// floor of `log2` is one too large just below a power of two, where the logarithm rounds up to it.
fn binade(x: f64) -> i32 {
    ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023
}

/// The bf16 nearest to `x` (round to nearest, ties to even; NaN stays a quiet NaN).
pub fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) as u16) | BF16_QUIET_BIT;
    }
    let round = ((b >> 16) & 1) + F32_TO_BF16_HALF_ULP;
    (b.wrapping_add(round) >> 16) as u16
}

/// The value of bf16 bits `h`.
pub fn bf16_val(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// The value of IEEE half-precision bits `h`.
pub fn f16_val(h: u16) -> f32 {
    let sign = if h & F16_SIGN != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((h >> F16_MANT_BITS) & F16_EXP_MAX);
    let man = f32::from(h & F16_MANT_MASK);
    match exp {
        0 => sign * man * 2f32.powi(F16_SUBNORMAL_EXP),
        F16_EXP_INF => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => sign * (1.0 + man / F16_MANT_SCALE) * 2f32.powi(e - F16_BIAS),
    }
}

/// The half-precision bits nearest to `x` (round to nearest, ties to even, through an exact `f64`
/// path).
pub fn f16_bits(x: f32) -> u16 {
    if x.is_nan() {
        return F16_QUIET_NAN;
    }
    let sign: u16 = if x.is_sign_negative() { F16_SIGN } else { 0 };
    let a = f64::from(x).abs();
    if a >= F16_OVERFLOW {
        return sign | F16_INF;
    }
    // Smallest normal is 2^-14; below it the step is 2^-24.
    let (e, step) = if a < 2f64.powi(F16_MIN_NORMAL_EXP) {
        (0i32, 2f64.powi(F16_SUBNORMAL_EXP))
    } else {
        let e = binade(a);
        (e, 2f64.powi(e - F16_MANT_BITS))
    };
    let q = a / step;
    let mut m = q.floor();
    let frac = q - m;
    if frac > 0.5 || (frac == 0.5 && (m as u64) % 2 == 1) {
        m += 1.0;
    }
    if e == 0 && a < 2f64.powi(F16_MIN_NORMAL_EXP) {
        // Subnormal (or rounds up into the smallest normal, which the bit pattern carries).
        return sign | (m as u16);
    }
    let mut exp = e + F16_BIAS;
    let mut man = m as u32;
    if man >= F16_SIG_CARRY {
        man >>= 1;
        exp += 1;
    }
    if exp >= F16_EXP_INF {
        return sign | F16_INF;
    }
    sign | ((exp as u16) << F16_MANT_BITS) | ((man as u16) & F16_MANT_MASK)
}

/// The value of FP8 E4M3 bits `b` (the `fn` variant: no infinity; `0x7f` and `0xff` are NaN).
pub fn e4m3_val(b: u8) -> f32 {
    let sign = if b & E4M3_SIGN != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((b >> 3) & 0xf);
    let man = f32::from(b & 0x7);
    match (exp, b & E4M3_NAN) {
        (_, E4M3_NAN) => f32::NAN,
        (0, _) => sign * man * 2f32.powi(-9),
        (e, _) => sign * (1.0 + man / 8.0) * 2f32.powi(e - 7),
    }
}

/// The values of the codes `0..=E4M3_MAX_CODE`, which increase with the code.
static E4M3_VALUES: LazyLock<Vec<f32>> =
    LazyLock::new(|| (0..=E4M3_MAX_CODE).map(e4m3_val).collect());

/// The FP8 E4M3 bits nearest to `x` (round to nearest, ties to even), saturating to +-448; NaN maps
/// to `0x7f`.
pub fn e4m3_bits(x: f32) -> u8 {
    if x.is_nan() {
        return E4M3_NAN;
    }
    let sign: u8 = if x.is_sign_negative() { E4M3_SIGN } else { 0 };
    let a = x.abs();
    if a >= E4M3_MAX {
        return sign | E4M3_MAX_CODE;
    }
    // The two codes that bracket `a`: code 0 is no larger than it, and the largest code is.
    let of: &[f32] = &E4M3_VALUES;
    let hi = of.partition_point(|v| *v <= a);
    let (vl, vh) = (of[hi - 1], of[hi]);
    let (lo, hi) = (hi as u8 - 1, hi as u8);
    let code = if a - vl < vh - a || (a - vl == vh - a && lo % 2 == 0) {
        lo
    } else {
        hi
    };
    sign | code
}

/// **A stored element type**, of the numbers that a kernel reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    /// bfloat16.
    Bf16,
    /// IEEE half.
    F16,
    /// IEEE single.
    F32,
    /// An IEEE single holding a bf16 value (stored in 4 bytes, rounded to bf16: its ulp is bf16's).
    Bf16InF32,
    /// 32-bit signed integer.
    I32,
    /// 64-bit signed integer.
    I64,
    /// 32-bit unsigned integer (a sticky error word of OR-ed bits): exact, its ulp is 0.
    U32,
    /// 64-bit unsigned integer: exact, its ulp is 0 (read as an f64, exact below 2^53).
    U64,
    /// OCP FP8 E4M3 (`e4m3fn`), one byte.
    E4m3,
    /// An unsigned byte (an error or flag word): exact, its ulp is 0.
    U8,
    /// A code of FP8 times the f32 scale that its block shares: exact in an f64, which no buffer
    /// holds. An output of codes with scales is read as these.
    Scaled,
    /// A power of two in one byte, `2^(b - 127)`, as the scales of kept rows are; 255 is no number
    /// (`coral/ue8m0`).
    PowerOfTwo,
}

/// Every type, in order.
pub const ALL: [Elem; 12] = [
    Elem::Bf16,
    Elem::F16,
    Elem::F32,
    Elem::Bf16InF32,
    Elem::I32,
    Elem::I64,
    Elem::U32,
    Elem::U64,
    Elem::E4m3,
    Elem::U8,
    Elem::Scaled,
    Elem::PowerOfTwo,
];

impl Elem {
    /// The type's name, as [`Elem::from_name`] takes it.
    pub fn name(self) -> &'static str {
        match self {
            Elem::Bf16 => "bf16",
            Elem::F16 => "f16",
            Elem::F32 => "f32",
            Elem::Bf16InF32 => "bf16_in_f32",
            Elem::I32 => "i32",
            Elem::I64 => "i64",
            Elem::U32 => "u32",
            Elem::U64 => "u64",
            Elem::E4m3 => "e4m3",
            Elem::U8 => "u8",
            Elem::Scaled => "code_times_scale",
            Elem::PowerOfTwo => "ue8m0",
        }
    }

    /// The type named `name` ([`Elem::name`]).
    pub fn from_name(name: &str) -> Option<Elem> {
        ALL.into_iter().find(|e| e.name() == name)
    }

    /// **The stored type of a plan codec row** (`policy.codecs[n]`: its id and words). The ids are
    /// the ones the tensor codec plugins register (`std/formats/tensor`'s `numeric.rs`):
    /// `coral/bf16`, `coral/f32`, `coral/i32`, `coral/i64`, `coral/u32`, `coral/u64`, `coral/u8`,
    /// each taking no words. This is the one place that maps them. Any other id (a bare `bf16` too)
    /// or any words are refused by name, never a fallback type.
    ///
    /// # Errors
    /// An id no codec plugin registers here, or words the format does not take.
    pub fn of_codec(id: &str, words: &[u64]) -> Result<Elem, String> {
        let e = match id {
            "coral/bf16" => Elem::Bf16,
            "coral/f32" => Elem::F32,
            "coral/i32" => Elem::I32,
            "coral/i64" => Elem::I64,
            "coral/u32" => Elem::U32,
            "coral/u64" => Elem::U64,
            "coral/u8" => Elem::U8,
            "coral/fp8-e4m3" => Elem::E4m3,
            "coral/ue8m0" => Elem::PowerOfTwo,
            _ => {
                return Err(format!(
                    "codec {id:?}: no codec plugin with that id has a stored type here"
                ))
            }
        };
        if words.is_empty() {
            Ok(e)
        } else {
            Err(format!(
                "codec {id:?}: words {words:?}, the format takes none"
            ))
        }
    }

    /// The type a declaration's output format names (`fp8e4m3` and `fp8_e4m3` are `e4m3`); `None`
    /// for any other text, never a fallback type.
    pub fn from_fmt(fmt: &str) -> Option<Elem> {
        match fmt {
            "fp8e4m3" | "fp8_e4m3" => Some(Elem::E4m3),
            "bf16_in_f32" | "code_times_scale" => None,
            f => Elem::from_name(f),
        }
    }

    /// Bytes per element.
    pub fn bytes(self) -> usize {
        match self {
            Elem::E4m3 | Elem::U8 | Elem::PowerOfTwo => 1,
            Elem::Bf16 | Elem::F16 => 2,
            Elem::F32 | Elem::Bf16InF32 | Elem::I32 | Elem::U32 => 4,
            Elem::I64 | Elem::U64 | Elem::Scaled => 8,
        }
    }

    /// Whether a floating format.
    pub fn is_floating(self) -> bool {
        matches!(
            self,
            Elem::Bf16
                | Elem::F16
                | Elem::F32
                | Elem::Bf16InF32
                | Elem::E4m3
                | Elem::Scaled
                | Elem::PowerOfTwo
        )
    }

    /// Whether the format holds an infinity: what it stores for one reads back as one.
    pub fn has_infinity(self) -> bool {
        self.get(&self.encode(f64::INFINITY), 0)
            .is_some_and(f64::is_infinite)
    }

    /// Whether an integer (ids, counts, flags, offsets): judged exactly, never within an allowance.
    pub fn is_integer(self) -> bool {
        !self.is_floating()
    }

    /// Element `i` of little-endian bytes `b`, as an f64 (exact for every value of the type except
    /// the widest i64 and u64); `None` past the bytes.
    pub fn get(self, b: &[u8], i: usize) -> Option<f64> {
        let w = self.bytes();
        let c = b.get(i * w..i * w + w)?;
        Some(match self {
            Elem::Bf16 => f64::from(bf16_val(u16::from_le_bytes([c[0], c[1]]))),
            Elem::F16 => f64::from(f16_val(u16::from_le_bytes([c[0], c[1]]))),
            Elem::F32 | Elem::Bf16InF32 => f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            Elem::I32 => f64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            Elem::U32 => f64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            Elem::I64 => {
                i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f64
            }
            Elem::U64 => {
                u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f64
            }
            Elem::E4m3 => f64::from(e4m3_val(c[0])),
            Elem::U8 => f64::from(c[0]),
            Elem::PowerOfTwo if c[0] == u8::MAX => f64::NAN,
            Elem::PowerOfTwo => 2f64.powi(i32::from(c[0]) - 127),
            Elem::Scaled => f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
        })
    }

    /// One unit in the last place of the type at magnitude `m` (0 for an integer, infinite at an
    /// infinity). Below the type's smallest normal number it is the unit there.
    pub fn ulp(self, m: f64) -> f64 {
        let (least, bits): (f64, u64) = match self {
            Elem::Bf16 | Elem::Bf16InF32 => (f64::from(f32::MIN_POSITIVE), 7),
            Elem::F16 => (2f64.powi(F16_MIN_NORMAL_EXP), F16_MANT_BITS as u64),
            Elem::F32 => (f64::from(f32::MIN_POSITIVE), 23),
            // 2^(e-3) in a normal binade, 2^-9 below the smallest normal 2^-6.
            Elem::E4m3 => (2f64.powi(-6), 3),
            Elem::Scaled => (f64::MIN_POSITIVE, 52),
            // From one power of two to the next is as far as the number itself.
            Elem::PowerOfTwo => (2f64.powi(-127), 0),
            Elem::I32 | Elem::I64 | Elem::U32 | Elem::U64 | Elem::U8 => return 0.0,
        };
        let m = m.abs().max(least);
        if m.is_infinite() {
            return m;
        }
        // 2^(binade - bits), made from its bits: a power by multiplication took a quarter of a
        // norm's time.
        const EXPONENT: u64 = 0x7ff << 52;
        f64::from_bits((m.to_bits() & EXPONENT) - (bits << 52))
    }

    /// `x` rounded to the type (nearest, ties to even; an integer to the nearest integer).
    pub fn round(self, x: f64) -> f64 {
        match self {
            Elem::F32 => f64::from(x as f32),
            Elem::Bf16 | Elem::Bf16InF32 => f64::from(bf16_val(bf16_bits(x as f32))),
            Elem::F16 => f64::from(f16_val(f16_bits(x as f32))),
            Elem::E4m3 => f64::from(e4m3_val(e4m3_bits(x as f32))),
            Elem::Scaled => x,
            Elem::PowerOfTwo => self.get(&[power_byte(x)], 0).unwrap_or(f64::NAN),
            Elem::I32 | Elem::I64 | Elem::U32 | Elem::U64 | Elem::U8 => x.round(),
        }
    }

    /// Little-endian bytes of `x` (rounded to the type first).
    pub fn encode(self, x: f64) -> Vec<u8> {
        let mut out = vec![0; self.bytes()];
        self.encode_to(x, &mut out);
        out
    }

    /// [`Elem::encode`] into `out`, which has the element's length.
    pub fn encode_to(self, x: f64, out: &mut [u8]) {
        match self {
            Elem::F32 => out.copy_from_slice(&(x as f32).to_le_bytes()),
            Elem::Bf16InF32 => out.copy_from_slice(&bf16_val(bf16_bits(x as f32)).to_le_bytes()),
            Elem::Bf16 => out.copy_from_slice(&bf16_bits(x as f32).to_le_bytes()),
            Elem::F16 => out.copy_from_slice(&f16_bits(x as f32).to_le_bytes()),
            Elem::I32 => out.copy_from_slice(&(x as i32).to_le_bytes()),
            Elem::I64 => out.copy_from_slice(&(x as i64).to_le_bytes()),
            Elem::U32 => out.copy_from_slice(&(x as u32).to_le_bytes()),
            Elem::U64 => out.copy_from_slice(&(x as u64).to_le_bytes()),
            Elem::E4m3 => out.copy_from_slice(&[e4m3_bits(x as f32)]),
            Elem::U8 => out.copy_from_slice(&[x as u8]),
            Elem::Scaled => out.copy_from_slice(&x.to_le_bytes()),
            Elem::PowerOfTwo => out.copy_from_slice(&[power_byte(x)]),
        }
    }

    /// The bytes of the numbers `x`, each as [`Elem::encode`] has it, on all threads where they are
    /// many.
    pub fn stored(self, x: &[f64]) -> Vec<u8> {
        let w = self.bytes();
        let mut out = vec![0; x.len() * w];
        fill_pieces(&mut out, w, A_PIECE, &|at, piece| {
            x[at..]
                .iter()
                .zip(piece.chunks_exact_mut(w))
                .for_each(|(x, to)| self.encode_to(*x, to));
        });
        out
    }

    /// `v` stored into element `i` of `b` ([`Elem::encode`]); `false` past the bytes.
    pub fn store(self, b: &mut [u8], i: usize, v: f64) -> bool {
        let w = self.bytes();
        match b.get_mut(i * w..i * w + w) {
            Some(dst) => {
                self.encode_to(v, dst);
                true
            }
            None => false,
        }
    }

    /// Every element of `b` as an f64 (a trailing partial element is ignored; callers check the
    /// length), on all threads where they are many.
    pub fn values(self, b: &[u8]) -> Vec<f64> {
        match self {
            // [`Elem::get`] of the formats that fill a weight, without a look at the format for
            // each element.
            Elem::Bf16 => each::<2>(b, &|c| f64::from(bf16_val(u16::from_le_bytes(c)))),
            Elem::F32 | Elem::Bf16InF32 => each::<4>(b, &|c| f64::from(f32::from_le_bytes(c))),
            // Fewer numbers than codes are not worth the table.
            Elem::E4m3 if b.len() < 256 => {
                b.iter().map(|&code| f64::from(e4m3_val(code))).collect()
            }
            Elem::E4m3 => {
                let of: Vec<f64> = (0..=u8::MAX)
                    .map(|code| f64::from(e4m3_val(code)))
                    .collect();
                each::<1>(b, &|[code]| of[usize::from(code)])
            }
            _ => (0..b.len() / self.bytes())
                .filter_map(|i| self.get(b, i))
                .collect(),
        }
    }
}

/// The byte of the power of two nearest to `x` by its exponent; 255 where `x` is none, and for a
/// number that is not above 0.
fn power_byte(x: f64) -> u8 {
    if x > 0.0 && x.is_finite() {
        (x.log2().round().clamp(-127.0, 127.0) + 127.0) as u8
    } else {
        u8::MAX
    }
}

/// **The type of the numbers of codec `id`**: its elements' ([`Elem::of_codec`]), and of codes with
/// scales their products ([`Elem::Scaled`]), which no cell holds.
///
/// # Errors
/// A codec that is not known here, by name.
pub fn number_of(id: &str, words: &[u64]) -> Result<Elem, String> {
    match (id, words) {
        // Word 0: the scale is an f32.
        ("coral/fp8-e4m3-blk", [0]) => Ok(Elem::Scaled),
        _ => Elem::of_codec(id, words),
    }
}

/// How many elements a thread decodes at least, where a run has more.
const A_PIECE: usize = 1 << 18;

/// `value` of each `W` bytes of `b`, in order.
fn each<const W: usize>(b: &[u8], value: &(impl Fn([u8; W]) -> f64 + Sync)) -> Vec<f64> {
    let mut out = vec![0.0; b.len() / W];
    fill_pieces(&mut out, 1, A_PIECE, &|at, out| {
        for (x, c) in out.iter_mut().zip(b[at * W..].chunks_exact(W)) {
            let mut own = [0; W];
            own.copy_from_slice(c);
            *x = value(own);
        }
    });
    out
}

/// `err <= allowed`, false when either is NaN (so a NaN error never passes).
pub fn within(err: f64, allowed: f64) -> bool {
    matches!(
        err.partial_cmp(&allowed),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    )
}

#[cfg(test)]
#[path = "stored_tests.rs"]
mod tests;
