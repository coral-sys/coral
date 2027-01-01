//! The rotary table as a file: for every position the cosines and then the sines of its angles,
//! rounded to the model's format (16-bit brain float or 32-bit float, the last attribute word), and
//! the check of every entry against the angles' meaning (module `angles` of `coral-op-dense`).
//! Plain Rust, no proof.
//!
//! A served kernel copies from such a table, so the model's graph takes the table as a leaf with a
//! pinned digest. That its entries are the rounded cosines and sines is tested, not proved. The
//! maker and the check reach the angles by different routes, so one mistake does not hide in both:
//! the maker takes a real power of theta, the check follows the definition, the `half`-th root of
//! theta and whole powers of it.
//!
//! A model stretched by YaRN's rule has one of two files, both made and checked in the same way, by
//! two routes: the same table of cosines and sines ([`yarn_rope_table`]), or a shorter one with its
//! `dim / 2` frequencies ([`yarn_frequencies`]), from which its graph computes them.
use crate::token_step::MadeTable;
use std::f64::consts::PI;

/// `positions` rows of `dim` entries. Row `p` has the `dim / 2` cosines of position `p`, then its
/// sines: the first halves of what `coral/rope-cos` and `coral/rope-sin` give for `p`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RopeTable {
    /// Rows.
    pub positions: usize,
    /// Entries a row: the size of a head.
    pub dim: usize,
    /// The number format, as the ops' format word: 0 for 16-bit brain float, 1 for 32-bit float.
    pub format: u64,
    /// The entries' bits, row after row: a 32-bit float's, or a 16-bit brain float's in the low
    /// half of the word.
    pub entries: Vec<u32>,
}

impl RopeTable {
    /// **The file's bytes**: every entry as its format's little-endian bytes (2 or 4), row after
    /// row, with no header.
    ///
    /// # Errors
    /// [`TableError::Words`] for a format word other than 0 or 1 (the fields are public, so a
    /// caller can build one).
    pub fn to_bytes(&self) -> Result<Vec<u8>, TableError> {
        let width = width(self.format).ok_or(TableError::Words)?;
        Ok(self
            .entries
            .iter()
            .flat_map(|w| w.to_le_bytes().into_iter().take(width))
            .collect())
    }

    /// **Reads a table file** of `positions` rows of `dim` entries in format `format`, as
    /// [`RopeTable::to_bytes`] writes it.
    ///
    /// # Errors
    /// [`TableError::Words`] for a format word other than 0 or 1; [`TableError::Size`] when the
    /// file does not hold exactly `positions * dim` entries.
    pub fn from_bytes(
        positions: usize,
        dim: usize,
        format: u64,
        bytes: &[u8],
    ) -> Result<RopeTable, TableError> {
        let width = width(format).ok_or(TableError::Words)?;
        if positions
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(width))
            != Some(bytes.len())
        {
            return Err(TableError::Size);
        }
        let entries = bytes
            .chunks_exact(width)
            .map(|b| b.iter().rev().fold(0, |w, &x| w << 8 | u32::from(x)))
            .collect();
        Ok(RopeTable {
            positions,
            dim,
            format,
            entries,
        })
    }
}

/// Bytes an entry of format `format`.
fn width(format: u64) -> Option<usize> {
    match format {
        0 => Some(2),
        1 => Some(4),
        _ => None,
    }
}

/// Why a table is refused.
#[derive(Clone, Debug, PartialEq)]
pub enum TableError {
    /// The words are not those of `coral/rope-cos`, or a size does not fit this machine.
    Words,
    /// The table does not have the size or the format the words give.
    Size,
    /// An entry is not finite, or is too far from the exact value.
    Entry {
        /// The row.
        position: usize,
        /// The entry in the row: a cosine in the first half, a sine in the second.
        element: usize,
        /// What the table holds.
        got: f64,
        /// The exact value.
        want: f64,
    },
}

/// The sizes and the rule that the words of `coral/rope-cos` name.
struct Rule {
    positions: usize,
    half: usize,
    theta: f64,
    /// Factor, low, high, original.
    stretch: Option<[f64; 4]>,
    /// The format word: 0 or 1.
    format: u64,
}

/// The nine words name a rule: at least one position, an even head of 2 or more, a theta, a known
/// format, and either no stretch (four zeros) or one whose low bound is below its high one. The
/// plain form of the check that `coral/rope-cos` makes of its words
/// (`coral_op_dense::angles::angle_words`); `tests/plans/tests/builders/rope_attributes.rs` holds
/// the two together.
pub fn angle_words(words: &[u64]) -> bool {
    let &[positions, dim, theta, scaled, factor, low, high, original, format] = words else {
        return false;
    };
    let stretch = match scaled {
        0 => [factor, low, high, original] == [0; 4],
        1 => factor >= 1 && low < high && original >= 1,
        _ => false,
    };
    positions > 0 && dim >= 2 && dim % 2 == 0 && theta > 0 && width(format).is_some() && stretch
}

fn rule(words: &[u64]) -> Result<Rule, TableError> {
    let &[positions, dim, theta, scaled, factor, low, high, original, format] = words else {
        return Err(TableError::Words);
    };
    if !angle_words(words) {
        return Err(TableError::Words);
    }
    let real = |x: u64| x as f64;
    Ok(Rule {
        positions: usize::try_from(positions).map_err(|_| TableError::Words)?,
        half: usize::try_from(dim / 2).map_err(|_| TableError::Words)?,
        theta: real(theta),
        stretch: (scaled == 1).then(|| [factor, low, high, original].map(real)),
        format,
    })
}

/// Frequency `f` for a longer context: divided by the factor when it makes fewer than `low` turns
/// over the original context, unchanged above `high`, and blended in between.
fn stretched(f: f64, stretch: Option<[f64; 4]>) -> f64 {
    let Some([factor, low, high, original]) = stretch else {
        return f;
    };
    let turns = original * f / (2.0 * PI);
    if turns < low {
        f / factor
    } else if turns > high {
        f
    } else {
        let blend = (turns - low) / (high - low);
        (1.0 - blend) * (f / factor) + blend * f
    }
}

/// The exact row of position `p`, in 64-bit floats.
fn row(p: usize, frequencies: &[f64]) -> impl Iterator<Item = f64> + '_ {
    let angle = move |w: &f64| p as f64 * w;
    frequencies
        .iter()
        .map(move |w| angle(w).cos())
        .chain(frequencies.iter().map(move |w| angle(w).sin()))
}

/// **The rotary table that a checkpoint must carry** as the tensor `name`: made for `words`
/// ([`rope_table`]) and checked ([`check_rope_table`]).
///
/// # Errors
/// The words or an entry, in words.
pub fn made_table(name: &'static str, words: &[u64]) -> Result<MadeTable, String> {
    let bad = |e| format!("the rotary table: {e:?}");
    let table = rope_table(words).map_err(bad)?;
    check_rope_table(words, &table).map_err(bad)?;
    as_tensor(name, &table).map_err(bad)
}

/// The table as the tensor `name` of a file.
fn as_tensor(name: &'static str, table: &RopeTable) -> Result<MadeTable, TableError> {
    Ok(MadeTable {
        name,
        dtype: if table.format == 0 { "BF16" } else { "F32" },
        shape: vec![table.positions as u64, table.dim as u64],
        bytes: table.to_bytes()?,
    })
}

/// **Makes the table** for the words of `coral/rope-cos`, whose `places` is the number of positions
/// and whose last word is the entries' format. The result depends on this machine's cosine only in
/// its last bits, which can still change a rounding: pin the digest of the file, and never make it
/// twice.
///
/// # Errors
/// [`TableError::Words`].
pub fn rope_table(words: &[u64]) -> Result<RopeTable, TableError> {
    let Rule {
        positions,
        half,
        theta,
        stretch,
        format,
    } = rule(words)?;
    let frequencies: Vec<f64> = (0..half)
        .map(|i| stretched(theta.powf(-(i as f64) / half as f64), stretch))
        .collect();
    Ok(table_of(positions, format, &frequencies))
}

/// `x` rounded to the nearest number of format `format`.
fn rounded(x: f64, format: u64) -> u32 {
    if format == 0 {
        u32::from(to_bf16(x))
    } else {
        (x as f32).to_bits()
    }
}

/// The table of `positions` rows for these frequencies.
fn table_of(positions: usize, format: u64, frequencies: &[f64]) -> RopeTable {
    RopeTable {
        positions,
        dim: 2 * frequencies.len(),
        format,
        entries: (0..positions)
            .flat_map(|p| row(p, frequencies))
            .map(|x| rounded(x, format))
            .collect(),
    }
}

/// **Checks every entry**: each is finite and is the exact value rounded to the nearest number of
/// the table's format, up to `2^-30`, which covers this check's own error (its 64-bit angles are
/// within `2^-34` at the largest served position). So an entry changed by more than one unit in its
/// last place plus `2^-30` is found: for 16-bit brain float any one-bit change of an entry of
/// `2^-22` or more; for 32-bit float, whose unit is far smaller, a change of two units or more in
/// an entry of `2^-6` or more (a one-bit change of a 32-bit entry can stay within the allowance).
/// An accepted table is well within the bound of `coral/rope-cos`. Returns the largest distance
/// from an exact value, in units in the last place: for 16-bit brain float at most 0.50, a measure
/// of the table. For 32-bit float it says nothing about the table: entries near a zero of the sine
/// or cosine are so small that the check's own error, up to `2^-34`, is many of their units (1,792
/// at the served size). Compare it with nothing for 32-bit tables.
///
/// # Errors
/// The first entry that fails, or a table of the wrong size.
pub fn check_rope_table(words: &[u64], table: &RopeTable) -> Result<f64, TableError> {
    let Rule {
        positions,
        half,
        theta,
        stretch,
        format,
    } = rule(words)?;
    let root = root_of(theta, half);
    let mut power = 1.0;
    let mut frequencies = Vec::with_capacity(half);
    for _ in 0..half {
        frequencies.push(stretched(1.0 / power, stretch));
        power *= root;
    }
    check_entries(positions, format, &frequencies, table)
}

/// Every entry of `table` against the exact values for these frequencies, as [`check_rope_table`]
/// says.
fn check_entries(
    positions: usize,
    format: u64,
    frequencies: &[f64],
    table: &RopeTable,
) -> Result<f64, TableError> {
    let dim = 2 * frequencies.len();
    let shape = (
        table.positions,
        table.dim,
        table.format,
        Some(table.entries.len()),
    );
    if shape != (positions, dim, format, positions.checked_mul(dim)) {
        return Err(TableError::Size);
    }
    let mut worst = 0.0f64;
    for (position, held) in table.entries.chunks_exact(dim).enumerate() {
        for (element, (&word, want)) in held.iter().zip(row(position, frequencies)).enumerate() {
            let (got, unit) = if format == 0 {
                (from_bf16(word), last_place(want, 7))
            } else {
                (f64::from(f32::from_bits(word)), last_place(want, 23))
            };
            let error = (got - want).abs();
            if error.is_nan() || error > unit / 2.0 + OWN_ERROR {
                return Err(TableError::Entry {
                    position,
                    element,
                    got,
                    want,
                });
            }
            worst = worst.max(error / unit);
        }
    }
    Ok(worst)
}

/// The seven words of `coral/yarn-frequency` name a rule: an even head of 2 or more, a theta of 2
/// or more, a factor, more fast turns than slow ones, an original context and a known format. The
/// plain form of the check that the operator makes of its words
/// (`coral_op_dense::angles::yarn_words`); `tests/plans/tests/builders/rope_attributes.rs` holds
/// the two together.
pub fn yarn_words(words: &[u64]) -> bool {
    let &[dim, theta, factor, fast, slow, original, format] = words else {
        return false;
    };
    let range = factor >= 1 && 1 <= slow && slow < fast && original >= 1;
    dim >= 2 && dim % 2 == 0 && theta >= 2 && range && width(format).is_some()
}

/// The numbers of a YaRN rule: half, theta, factor, fast, slow, original, and the format word.
fn yarn_rule(words: &[u64]) -> Result<(usize, [f64; 5], u64), TableError> {
    let (true, &[dim, theta, factor, fast, slow, original, format]) = (yarn_words(words), words)
    else {
        return Err(TableError::Words);
    };
    let half = usize::try_from(dim / 2).map_err(|_| TableError::Words)?;
    Ok((
        half,
        [theta, factor, fast, slow, original].map(|x| x as f64),
        format,
    ))
}

/// Frequency `i`, `f` before the stretch, with the range from `low` to `high`.
fn ramped(f: f64, i: usize, low: usize, high: usize, factor: f64) -> f64 {
    let share = if i <= low {
        0.0
    } else if i >= high {
        1.0
    } else {
        (i - low) as f64 / (high - low) as f64
    };
    (1.0 - share) * f + share * (f / factor)
}

/// **Makes the frequencies** of a model stretched by YaRN's rule, for the words of
/// `coral/yarn-frequency`: one row of `dim / 2` numbers. It finds the range as the authors' code
/// does, by logarithms. Pin the digest of the file.
///
/// # Errors
/// [`TableError::Words`], also for a range without a length.
pub fn yarn_frequencies(words: &[u64]) -> Result<RopeTable, TableError> {
    let (frequencies, format) = yarn_by_logarithms(words)?;
    Ok(RopeTable {
        positions: 1,
        dim: frequencies.len(),
        format,
        entries: frequencies.iter().map(|&f| rounded(f, format)).collect(),
    })
}

/// The exact frequencies by the maker's route, and the format word.
fn yarn_by_logarithms(words: &[u64]) -> Result<(Vec<f64>, u64), TableError> {
    let (half, [theta, factor, fast, slow, original], format) = yarn_rule(words)?;
    let place = |turns: f64| half as f64 * (original / (2.0 * PI * turns)).ln() / theta.ln();
    let (low, high) = (
        place(fast).floor().max(0.0),
        place(slow).ceil().min((2 * half - 1) as f64),
    );
    if low >= high {
        return Err(TableError::Words);
    }
    let at = |i: usize| {
        ramped(
            theta.powf(-(i as f64) / half as f64),
            i,
            low as usize,
            high as usize,
            factor,
        )
    };
    Ok(((0..half).map(at).collect(), format))
}

/// **Checks every frequency** against the meaning of `coral/yarn-frequency`: the range by counting
/// turns, the powers by the root of theta. Each number is the exact one rounded to the nearest of
/// its format, up to a millionth of a unit, so a change of one bit is found. Returns the largest
/// distance from an exact value, in units in the last place.
///
/// # Errors
/// The first number that fails, a row of the wrong size, or words that name no rule or no range.
pub fn check_yarn_frequencies(words: &[u64], held: &RopeTable) -> Result<f64, TableError> {
    let (frequencies, format) = yarn_by_turns(words)?;
    let half = frequencies.len();
    if (held.positions, held.dim, held.format, held.entries.len()) != (1, half, format, half) {
        return Err(TableError::Size);
    }
    let mut worst = 0.0f64;
    for (element, (&word, &want)) in held.entries.iter().zip(&frequencies).enumerate() {
        let (got, bits) = if format == 0 {
            (from_bf16(word), 7)
        } else {
            (f64::from(f32::from_bits(word)), 23)
        };
        let error = (got - want).abs() / last_place(want, bits);
        if error.is_nan() || error > 0.5 + 1e-6 {
            return Err(TableError::Entry {
                position: 0,
                element,
                got,
                want,
            });
        }
        worst = worst.max(error);
    }
    Ok(worst)
}

/// The exact frequencies by the check's route, and the format word.
fn yarn_by_turns(words: &[u64]) -> Result<(Vec<f64>, u64), TableError> {
    let (half, [theta, factor, fast, slow, original], format) = yarn_rule(words)?;
    let root = root_of(theta, half);
    let base = |i: usize| 1.0 / (0..i).fold(1.0, |p: f64, _| p * root);
    let turns = |i: usize| original * base(i) / (2.0 * PI);
    let last = 2 * half - 1;
    let low = (0..=last).rev().find(|&i| turns(i) >= fast).unwrap_or(0);
    let high = (0..=last).find(|&i| turns(i) <= slow).unwrap_or(last);
    if low >= high {
        return Err(TableError::Words);
    }
    let at = |i: usize| ramped(base(i), i, low, high, factor);
    Ok(((0..half).map(at).collect(), format))
}

/// The number of positions, at least one, and the seven words of `coral/yarn-frequency` behind it.
fn yarn_table_rule(words: &[u64]) -> Result<(usize, &[u64]), TableError> {
    match words {
        [positions, rule @ ..] if *positions > 0 => Ok((
            usize::try_from(*positions).map_err(|_| TableError::Words)?,
            rule,
        )),
        _ => Err(TableError::Words),
    }
}

/// **Makes the table of a model stretched by YaRN's rule**, in the form of [`rope_table`]: `words`
/// are the number of positions and the seven words of `coral/yarn-frequency`. The angles are those
/// of the exact frequencies, not of the rounded ones that [`yarn_frequencies`] gives. Pin the
/// digest of the file, and never make it twice.
///
/// # Errors
/// [`TableError::Words`], also for a range without a length.
pub fn yarn_rope_table(words: &[u64]) -> Result<RopeTable, TableError> {
    let (positions, rule) = yarn_table_rule(words)?;
    let (frequencies, format) = yarn_by_logarithms(rule)?;
    Ok(table_of(positions, format, &frequencies))
}

/// **Checks every entry** of a table that [`yarn_rope_table`] made, as [`check_rope_table`] does,
/// with the frequencies by the other route.
///
/// # Errors
/// The first entry that fails, a table of the wrong size, or words that name no rule or no range.
pub fn check_yarn_rope_table(words: &[u64], table: &RopeTable) -> Result<f64, TableError> {
    let (positions, rule) = yarn_table_rule(words)?;
    let (frequencies, format) = yarn_by_turns(rule)?;
    check_entries(positions, format, &frequencies, table)
}

/// [`made_table`] for a model stretched by YaRN's rule: made by [`yarn_rope_table`] and checked by
/// [`check_yarn_rope_table`].
///
/// # Errors
/// The words or an entry, in words.
pub fn made_yarn_table(name: &'static str, words: &[u64]) -> Result<MadeTable, String> {
    let bad = |e| format!("the rotary table: {e:?}");
    let table = yarn_rope_table(words).map_err(bad)?;
    check_yarn_rope_table(words, &table).map_err(bad)?;
    as_tensor(name, &table).map_err(bad)
}

/// More than the check's own error at any entry: `2^-30`.
const OWN_ERROR: f64 = 1.0 / 1_073_741_824.0;

/// The distance at `x` between floats of `bits` stored fraction bits (7 for 16-bit brain float, 23
/// for 32-bit float).
fn last_place(x: f64, bits: u8) -> f64 {
    (x.abs().max(f64::from(f32::MIN_POSITIVE)).log2().floor() - f64::from(bits)).exp2()
}

/// The `n`-th root of `x >= 1`, by halving an interval until no float is left between its ends.
fn root_of(x: f64, n: usize) -> f64 {
    let (mut low, mut high) = (1.0f64, x);
    loop {
        let middle = low + (high - low) / 2.0;
        if middle <= low || middle >= high {
            return high;
        }
        let power = (0..n).fold(1.0, |p: f64, _| p * middle);
        if power < x {
            low = middle;
        } else {
            high = middle;
        }
    }
}

/// `x` rounded to 16-bit brain float, ties to even, for a finite `x` of its range.
fn to_bf16(x: f64) -> u16 {
    let near = ((x as f32).to_bits() >> 16) as u16;
    let distance = |w: u16| (from_bf16(u32::from(w)) - x).abs();
    [near.saturating_sub(1), near.saturating_add(1)]
        .into_iter()
        .fold(near, |best, w| {
            if distance(w) < distance(best) || (distance(w) == distance(best) && w % 2 == 0) {
                w
            } else {
                best
            }
        })
}

/// The number a 16-bit brain float word, in the low half of `w`, holds; `NaN` when the high half is
/// not zero.
fn from_bf16(w: u32) -> f64 {
    if w >> 16 == 0 {
        f64::from(f32::from_bits(w << 16))
    } else {
        f64::NAN
    }
}
