//! **The numbers of each element type.** A floating-point element is held as the `f32` that it is
//! exactly, an integer or a truth value as an `i64`. An operation computes in `f64` or `f32`, and
//! [`round`] or [`wrap`] brings the result to the element's type.
use coral_backend_compiled_driver::arrays::Element;

/// The elements of an array, in its order.
#[derive(Clone, Debug, PartialEq)]
pub enum ChipNumbers {
    /// Of a floating-point type.
    Real(Vec<f32>),
    /// Of an integer type; a truth value is 0 or 1.
    Whole(Vec<i64>),
}

impl ChipNumbers {
    /// How many.
    pub fn len(&self) -> usize {
        match self {
            ChipNumbers::Real(x) => x.len(),
            ChipNumbers::Whole(x) => x.len(),
        }
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Whether the type stands for real numbers.
pub fn is_real(e: Element) -> bool {
    matches!(
        e,
        Element::F8E4M3Fn | Element::Bf16 | Element::F16 | Element::F32
    )
}

/// A binary floating-point format: its digits with the leading one, the exponent of its least
/// normal number, and its largest finite number.
struct Format {
    digits: i32,
    least: i32,
    largest: f64,
}

/// `None` for a type without a fraction.
fn format(e: Element) -> Option<Format> {
    let f = |digits, least, largest| {
        Some(Format {
            digits,
            least,
            largest,
        })
    };
    match e {
        Element::F32 => f(24, -126, f64::from(f32::MAX)),
        Element::Bf16 => f(8, -126, f64::from(f32::from_bits(0x7F7F_0000))),
        Element::F16 => f(11, -14, 65504.0),
        Element::F8E4M3Fn => f(4, -6, 448.0),
        _ => None,
    }
}

/// 2 to the power `k`, for the exponents of normal `f64` numbers.
fn power(k: i32) -> f64 {
    f64::from_bits(((i64::from(k) + 1023) as u64) << 52)
}

/// `x` rounded to the nearest number of type `to`, to the even one between two. What is past the
/// largest is infinite, or not a number where the type has no infinity.
pub fn round(x: f64, to: Element) -> f32 {
    let Some(f) = format(to) else {
        return x as f32;
    };
    let past = |x: f64| {
        if to == Element::F8E4M3Fn {
            f32::NAN.copysign(x as f32)
        } else {
            f32::INFINITY.copysign(x as f32)
        }
    };
    if x.is_nan() || x == 0.0 {
        return x as f32;
    }
    if x.is_infinite() {
        return past(x);
    }
    if to == Element::F32 {
        return x as f32;
    }
    let exponent = ((x.to_bits() >> 52) & 0x7FF) as i32 - 1023;
    let step = power(exponent.max(f.least) - f.digits + 1);
    let y = (x / step).round_ties_even() * step;
    if y.abs() > f.largest {
        past(x)
    } else {
        y as f32
    }
}

/// `x` as the integer type `to` holds it: its lowest bits.
pub fn wrap(x: i64, to: Element) -> i64 {
    match to {
        Element::Bool => i64::from(x != 0),
        Element::I8 => i64::from(x as i8),
        Element::I32 => i64::from(x as i32),
        Element::U8 => i64::from(x as u8),
        Element::U16 => i64::from(x as u16),
        Element::U32 => i64::from(x as u32),
        _ => x,
    }
}

/// The nearest number of the integer type `to` towards zero. What is outside its range is its first
/// or last number, and what is not a number is 0.
pub fn truncate(x: f64, to: Element) -> i64 {
    match to {
        Element::Bool => i64::from(x != 0.0),
        Element::I8 => i64::from(x as i8),
        Element::I32 => i64::from(x as i32),
        Element::U8 => i64::from(x as u8),
        Element::U16 => i64::from(x as u16),
        Element::U32 => i64::from(x as u32),
        _ => x as i64,
    }
}

/// The bits of `x`, a number of the floating-point type `of`.
pub fn bits(x: f32, of: Element) -> u32 {
    let b = x.to_bits();
    let sign = b >> 31;
    match of {
        Element::Bf16 if x.is_nan() && (b >> 16) & 0x7F == 0 => (b >> 16) | 0x40,
        Element::Bf16 => b >> 16,
        Element::F16 => {
            let size = if x.is_nan() {
                0x7C00 | ((b >> 13) & 0x3FF).max(1)
            } else if x.is_infinite() {
                0x7C00
            } else {
                small(x, 10, 15)
            };
            sign << 15 | size
        }
        Element::F8E4M3Fn => sign << 7 | if x.is_finite() { small(x, 3, 7) } else { 0x7F },
        _ => b,
    }
}

/// The bits without the sign of a finite number of a format with `fraction` bits behind the leading
/// one and exponents that begin at `1 - bias`.
fn small(x: f32, fraction: i32, bias: i32) -> u32 {
    let x = f64::from(x.abs());
    let exponent = ((x.to_bits() >> 52) & 0x7FF) as i32 - 1023;
    if x == 0.0 || exponent < 1 - bias {
        return (x / power(1 - bias - fraction)) as u32;
    }
    let tail = (x / power(exponent - fraction)) as u32 - (1 << fraction);
    ((exponent + bias) as u32) << fraction | tail
}

/// The number with these bits in the floating-point type `of`.
pub fn real(bits: u32, of: Element) -> f32 {
    let of_parts = |fraction: i32, exponents: u32, bias: i32| {
        let tail = f64::from(bits & ((1 << fraction) - 1));
        let exponent = ((bits >> fraction) & exponents) as i32;
        let size = if exponent == 0 {
            tail * power(1 - bias - fraction)
        } else {
            (tail + power(fraction)) * power(exponent - bias - fraction)
        };
        size as f32
    };
    match of {
        Element::Bf16 => f32::from_bits(bits << 16),
        Element::F16 => {
            let sign = bits >> 15 << 31;
            if (bits >> 10) & 0x1F == 0x1F {
                f32::from_bits(sign | 0x7F80_0000 | (bits & 0x3FF) << 13)
            } else {
                f32::from_bits(sign | of_parts(10, 0x1F, 15).to_bits())
            }
        }
        Element::F8E4M3Fn => {
            let sign = bits >> 7 << 31;
            if bits & 0x7F == 0x7F {
                f32::from_bits(sign | 0x7FC0_0000)
            } else {
                f32::from_bits(sign | of_parts(3, 0xF, 7).to_bits())
            }
        }
        _ => f32::from_bits(bits),
    }
}

/// The elements that `bytes` hold, each with its lowest byte first. `None` when a truth value is
/// neither 0 nor 1, or an element is cut off.
pub fn decode(bytes: &[u8], of: Element) -> Option<ChipNumbers> {
    let size = of.bytes() as usize;
    if !bytes.len().is_multiple_of(size) {
        return None;
    }
    let raw = bytes.chunks_exact(size).map(|c| {
        c.iter()
            .rev()
            .fold(0u64, |all, byte| all << 8 | u64::from(*byte))
    });
    if is_real(of) {
        return Some(ChipNumbers::Real(raw.map(|b| real(b as u32, of)).collect()));
    }
    if of == Element::Bool && bytes.iter().any(|b| *b > 1) {
        return None;
    }
    Some(ChipNumbers::Whole(
        raw.map(|b| wrap(b as i64, of)).collect(),
    ))
}

/// The bytes of elements of type `of`.
pub fn encode(numbers: &ChipNumbers, of: Element) -> Vec<u8> {
    let size = of.bytes() as usize;
    let mut out = Vec::with_capacity(numbers.len() * size);
    match numbers {
        ChipNumbers::Real(x) => {
            for x in x {
                out.extend_from_slice(&bits(*x, of).to_le_bytes()[..size]);
            }
        }
        ChipNumbers::Whole(x) => {
            for x in x {
                out.extend_from_slice(&x.to_le_bytes()[..size]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every number of the short formats is itself again.
    #[test]
    fn all_bits_of_the_short_formats_come_back() {
        for of in [Element::Bf16, Element::F16, Element::F8E4M3Fn] {
            for b in 0..1u32 << (8 * of.bytes()) {
                let x = real(b, of);
                assert_eq!(bits(x, of), b, "{of:?} {b:#x} is {x}");
                if x.is_finite() {
                    assert_eq!(
                        round(f64::from(x), of).to_bits(),
                        x.to_bits(),
                        "{of:?} {b:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn known_numbers_have_their_known_bits() {
        let cases = [
            (Element::Bf16, 1.0, 0x3F80),
            (Element::Bf16, -2.5, 0xC020),
            (Element::F16, 1.0, 0x3C00),
            (Element::F16, 65504.0, 0x7BFF),
            (Element::F16, 5.960_464_477_539_063e-8, 0x0001),
            (Element::F16, -0.0, 0x8000),
            (Element::F8E4M3Fn, 1.0, 0x38),
            (Element::F8E4M3Fn, 448.0, 0x7E),
            (Element::F8E4M3Fn, 0.001_953_125, 0x01),
            (Element::F8E4M3Fn, 0.015_625, 0x08),
        ];
        for (of, x, b) in cases {
            assert_eq!(bits(round(x, of), of), b, "{of:?} {x}");
            assert_eq!(f64::from(real(b, of)), x, "{of:?} {b:#x}");
        }
    }

    /// Between two numbers the even one is taken, and just past the middle the upper one.
    #[test]
    fn rounding_goes_to_the_nearest_and_to_the_even_one_between_two() {
        let ulp = [
            (Element::Bf16, power(-7)),
            (Element::F16, power(-10)),
            (Element::F8E4M3Fn, power(-3)),
        ];
        for (of, u) in ulp {
            let r = |x: f64| f64::from(round(x, of));
            assert_eq!(r(1.0 + u / 2.0), 1.0, "{of:?}");
            assert_eq!(r(1.0 + 1.5 * u), 1.0 + 2.0 * u, "{of:?}");
            assert_eq!(r(1.0 + u * 0.501), 1.0 + u, "{of:?}");
            assert_eq!(r(-1.0 - u * 0.501), -1.0 - u, "{of:?}");
        }
    }

    #[test]
    fn past_the_largest_number() {
        assert_eq!(round(65519.9, Element::F16), 65504.0);
        assert_eq!(round(65520.0, Element::F16), f32::INFINITY);
        assert_eq!(round(-1e39, Element::Bf16), f32::NEG_INFINITY);
        assert_eq!(round(3.4028e38, Element::Bf16), f32::INFINITY);
        assert_eq!(round(464.0, Element::F8E4M3Fn), 448.0);
        assert!(round(464.1, Element::F8E4M3Fn).is_nan());
        assert!(round(f64::INFINITY, Element::F8E4M3Fn).is_nan());
        assert_eq!(
            bits(round(-1e9, Element::F8E4M3Fn), Element::F8E4M3Fn),
            0xFF
        );
    }

    /// Below the least normal number the step stays the same, and half the least number is 0.
    #[test]
    fn below_the_least_normal_number() {
        let least = power(-9);
        assert_eq!(f64::from(round(least * 1.4, Element::F8E4M3Fn)), least);
        assert_eq!(round(least / 2.0, Element::F8E4M3Fn), 0.0);
        assert_eq!(f64::from(round(least * 0.51, Element::F8E4M3Fn)), least);
        assert_eq!(f64::from(round(power(-24) * 2.5, Element::F16)), power(-23));
        assert_eq!(bits(round(power(-133), Element::Bf16), Element::Bf16), 1);
        assert_eq!(round(power(-135), Element::Bf16), 0.0);
    }

    #[test]
    fn integers_wrap_and_reals_stop_at_the_ends() {
        assert_eq!(wrap(1 << 31, Element::I32), -(1 << 31));
        assert_eq!(wrap(-1, Element::U32), 0xFFFF_FFFF);
        assert_eq!(wrap(200, Element::I8), -56);
        assert_eq!(truncate(-2.9, Element::I32), -2);
        assert_eq!(truncate(1e20, Element::I32), i64::from(i32::MAX));
        assert_eq!(truncate(-3.0, Element::U8), 0);
        assert_eq!(truncate(f64::NAN, Element::I32), 0);
    }

    #[test]
    fn bytes_lie_lowest_first() {
        let i = decode(&[1, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF], Element::I32);
        assert_eq!(i, Some(ChipNumbers::Whole(vec![1, -1])));
        let r = decode(&[0x80, 0x3F, 0, 0xC0], Element::Bf16);
        assert_eq!(r, Some(ChipNumbers::Real(vec![1.0, -2.0])));
        assert_eq!(
            encode(&ChipNumbers::Whole(vec![-2]), Element::I64)[..2],
            [0xFE, 0xFF]
        );
        assert_eq!(
            encode(&ChipNumbers::Real(vec![1.0]), Element::F16),
            [0, 0x3C]
        );
        assert_eq!(decode(&[2], Element::Bool), None);
        assert_eq!(decode(&[1, 2, 3], Element::Bf16), None);
    }
}
