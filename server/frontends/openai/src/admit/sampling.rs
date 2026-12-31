//! **A request's sampling settings**, from the decimals the request parse kept, as vLLM 0.34 reads
//! them:
//! - a temperature below `1e-5` (compared as `f32`) is greedy: temperature 0 and every other
//!   setting off;
//! - otherwise the temperature (default 1), `top_k` (0, or `-1` as sent: all tokens), `top_p`
//!   (default 1) and `min_p` (default 0), each rounded to the nearest `f32`.
//!
//! The parse already holds `top_p` to `(0, 1]` and `min_p` to `[0, 1]`, and reads a positive number
//! as at least `1e-19`, a positive normal `f32`; rounding keeps a value in those ranges and a
//! positive value positive, so a min-p is never the positive subnormal the token rules refuse.

use crate::parse::json::Decimal;

/// The smallest temperature that samples; below it a request is greedy (vLLM 0.34's
/// `_SAMPLING_EPS`).
pub const MIN_SAMPLING_TEMPERATURE: f32 = 1e-5;

/// **A request's sampling settings**, as the token rules' `sampling` and `seed` parameters hold
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// The temperature, as `f32` bits (0: greedy).
    pub temperature_bits: u32,
    /// How many of the most likely tokens are kept, as an `i32`'s bits (0: all).
    pub top_k: u32,
    /// The nucleus probability, as `f32` bits.
    pub top_p_bits: u32,
    /// The minimum probability relative to the most likely token, as `f32` bits.
    pub min_p_bits: u32,
    /// The client's seed; `None`: the engine draws one.
    pub seed: Option<u64>,
}

impl Settings {
    /// The `sampling` parameter's four words: temperature, top-k, top-p, min-p.
    pub fn words(&self) -> [u32; 4] {
        [
            self.temperature_bits,
            self.top_k,
            self.top_p_bits,
            self.min_p_bits,
        ]
    }
}

/// **The sampling settings a request's keys ask for**: `temperature`, `top_p`, `top_k` (0: all
/// tokens), `min_p` and `seed`, as parsed (`None`: the key's default).
pub fn settings(
    temperature: Option<Decimal>,
    top_p: Option<Decimal>,
    top_k: Option<u32>,
    min_p: Option<Decimal>,
    seed: Option<u64>,
) -> Settings {
    let temperature = temperature.map_or(1.0, nearest_f32);
    if temperature < MIN_SAMPLING_TEMPERATURE {
        return Settings {
            temperature_bits: 0,
            top_k: 0,
            top_p_bits: 1.0_f32.to_bits(),
            min_p_bits: 0,
            seed,
        };
    }
    Settings {
        temperature_bits: temperature.to_bits(),
        top_k: top_k.unwrap_or(0),
        top_p_bits: top_p.map_or(1.0, nearest_f32).to_bits(),
        min_p_bits: min_p.map_or(0.0, nearest_f32).to_bits(),
        seed,
    }
}

/// `d` rounded to the nearest `f32` (Rust's decimal parse rounds correctly). A `Decimal`'s integer
/// part is below 2^64, far inside `f32`'s finite range.
fn nearest_f32(d: Decimal) -> f32 {
    let text = if d.frac_digits == 0 {
        d.int.to_string()
    } else {
        format!("{}.{:0w$}", d.int, d.frac, w = d.frac_digits as usize)
    };
    text.parse().unwrap_or(f32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::json::decimal;

    fn dec(s: &str) -> Option<Decimal> {
        Some(decimal(s.as_bytes()).expect("a decimal"))
    }

    fn temp(s: &str) -> Settings {
        settings(dec(s), dec("0.5"), Some(7), dec("0.1"), None)
    }

    /// **A temperature below `1e-5` is greedy and turns the other settings off; `1e-5` and above
    /// sample.** `0.99e-5` is greedy, `1.01e-5` samples. Controls: 0 is greedy; 1 keeps every
    /// setting.
    #[test]
    fn a_temperature_below_1e_5_is_greedy() {
        for greedy in ["0", "0.0", "0.99e-5", "0.000009999", "1e-19"] {
            let s = temp(greedy);
            assert_eq!(
                (s.temperature_bits, s.top_k, s.top_p_bits, s.min_p_bits),
                (0, 0, 1.0_f32.to_bits(), 0),
                "{greedy}"
            );
        }
        for sampled in ["1.01e-5", "0.00001", "1"] {
            let s = temp(sampled);
            assert_ne!(s.temperature_bits, 0, "{sampled}");
            assert_eq!(
                (s.top_k, s.top_p_bits, s.min_p_bits),
                (7, 0.5_f32.to_bits(), 0.1_f32.to_bits()),
                "{sampled}"
            );
        }
    }

    /// **Absent keys take vLLM's defaults**: temperature 1, all tokens, `top_p` 1, `min_p` 0; the
    /// seed passes through.
    #[test]
    fn absent_keys_are_the_defaults() {
        let s = settings(None, None, None, None, Some(9));
        assert_eq!(
            (
                s.temperature_bits,
                s.top_k,
                s.top_p_bits,
                s.min_p_bits,
                s.seed
            ),
            (1.0_f32.to_bits(), 0, 1.0_f32.to_bits(), 0, Some(9))
        );
    }

    /// **A positive `top_p` or `min_p` never becomes 0**: the smallest positive value the parse
    /// keeps (`1e-19`, also what `1e-30` reads as) is a positive normal `f32`. 0 stays 0, and a
    /// value just below 1 may round to 1, so `top_p` stays in `(0, 1]` and `min_p` in `[0, 1]`.
    #[test]
    fn a_positive_probability_never_becomes_zero() {
        for tiny in ["1e-19", "1e-30"] {
            let s = settings(None, dec(tiny), None, dec(tiny), None);
            assert_eq!(
                (s.top_p_bits, s.min_p_bits),
                (1e-19_f32.to_bits(), 1e-19_f32.to_bits()),
                "{tiny}"
            );
            assert!(f32::from_bits(s.top_p_bits) > 0.0, "{tiny}");
        }
        let s = settings(None, dec("0.9999999999"), None, dec("0"), None);
        assert_eq!((s.min_p_bits, s.top_p_bits), (0, 1.0_f32.to_bits()));
    }
}
