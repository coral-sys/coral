//! **DeepSeek-V4's experts on FP4 weights** (`coral/rounded-experts`,
//! `coral/rounded-experts-and-product`, `coral-op-quant`): the row rounded to FP8 with powers of
//! two as scales, for each chosen expert `silu(min(gate, limit)) * up`, `up` cut to `limit` both
//! ways, that rounded to FP8 again with its largest number over 448 as the scale, the last product,
//! and the results times their shares, added.
//!
//! **A right kernel's result is not near the exact one as a product's is.** It holds the gates in
//! 16 bits, and the second rounding turns the small difference into another code where a number
//! lies near the middle of two. In a row of thousands some are always there, so a right result is a
//! few hundredths of its own size off. The rule (its text: `BESIDE`) follows that number by number:
//! [`quant::reach`] says which codes the moved numbers can have, and what those change in the
//! result counts by the root of its squares, since each falls to its own side. Where few numbers
//! count, as in the rows made for a mistake, little is allowed.
//!
//! Where a code and a scale lie in a card's form is said by `coral-operator-values`, whose own
//! value a test holds this one to.
use super::family::{rounded, tensor_of, FamilyOp, FamilyOperator, Words};
use super::quant::{self, Quant, INSIDE_AN_EXPERT};
use super::sum::dot_fast;
use super::{int_at, Members, Term, Value};
use crate::inputs::rounded_experts as inputs;
use crate::judge::stored::{e4m3_bits, e4m3_val, Elem};
use crate::mistakes::rounded_experts as mistakes;
use crate::policy::PolicyRule;
use coral_graph_ir::plugin::op::OpSpec;
use coral_op_quant::experts::{RoundedExperts, SCALES};
use coral_op_quant::experts_and_product::ExpertsAndProduct;
use coral_operator_values::math::{lane_place, tile_places, FP4};
use std::sync::LazyLock;

/// The sum of the experts' results, in 32 bits, and its rounding. What the steps before it may be
/// off by is in the value ([`BESIDE`]).
const SUMMED_ONCE: PolicyRule = PolicyRule {
    units: 2,
    shares: &[],
    most: None,
};

/// How far a number that is stored in 16 bits moves, of itself: up to two roundings.
const STORED: f64 = 1.0 / 256.0;
/// What a product's sum may be off by before that, of the root of its terms' squares: the cuts of
/// an H100's unit, and the parts of a sum that several blocks store in 16 bits and add.
const SUMMED: f64 = 1.0 / 256.0;
/// Of a group's scale and of the store behind it, a result moves as a whole by this much of itself.
const TOGETHER: f64 = 1.0 / 128.0;
/// Codes that fall each to its own side count by the root of their squares, this many times.
const SPREAD: f64 = 3.0;

/// What the rule adds to its units, as its text says it.
const BESIDE: &str = "; and what the steps inside may be off by, times each expert's share: a gate and an up move by 1/2^8 of themselves and 1/2^8 of the root of the squares of their terms; \
    a number of the second rounding has any code that it gets from there, with its group's scale moved as far; what these change in the sum over all experts counts as 3 times the root of its squares, or as its plain sum where that is less; \
    an expert's result moves by 1/2^7 of itself and 1/2^8 of the root of the squares of its terms, and that of the product beside the experts by as much";

/// **The operators of this family.**
pub const OPERATORS: &[FamilyOperator] = &[
    FamilyOperator {
        entry: rounded(
            "coral/rounded-experts",
            SUMMED_ONCE,
            [
                0x80, 0x19, 0xbb, 0x61, 0x7a, 0xec, 0xc1, 0x87, 0x46, 0xfa, 0xd1, 0xb1, 0x66, 0xce,
                0xa9, 0xad, 0xe4, 0x4d, 0x4a, 0x52, 0x5d, 0xe0, 0x6d, 0x75, 0x0e, 0xc1, 0x0f, 0x2b,
                0xdc, 0xa2, 0xa8, 0x28,
            ],
        ),
        ty: "RoundedExperts",
        beside: BESIDE,
        required: mistakes::REQUIRED,
        mistakes: mistakes::MISTAKES,
        more: mistakes::LOST,
        // Four experts, two a row, the second and the third of them here, in the checkpoint's form.
        words: &[4, 2, 64, 64, 10, 1, 32, 33, 32, 1, 2, 0, 0, 117],
        inputs: inputs::rows,
        formula: None,
    },
    FamilyOperator {
        entry: rounded(
            "coral/rounded-experts-and-product",
            SUMMED_ONCE,
            [
                0xbd, 0x22, 0x62, 0xf5, 0xfe, 0xe4, 0xcf, 0xaf, 0xb6, 0xba, 0x70, 0x79, 0xa7, 0x5b,
                0x6a, 0x0f, 0xad, 0x77, 0x02, 0x81, 0xd5, 0x3d, 0xfe, 0x79, 0xc6, 0x0f, 0x8f, 0xf4,
                0x57, 0x0d, 0xa1, 0x7d,
            ],
        ),
        ty: "ExpertsAndProduct",
        beside: BESIDE,
        required: mistakes::REQUIRED,
        mistakes: mistakes::MISTAKES,
        more: mistakes::LOST_AND_PRODUCT,
        // The same in a card's form, and a product of 32 numbers.
        words: &[4, 2, 64, 64, 10, 1, 32, 33, 32, 1, 2, 0, 1, 117, 32],
        inputs: inputs::rows,
        formula: None,
    },
];

/// **Either operator with its words** (experts, chosen, width, inner, limit, over, group, least,
/// block, from, count, format, form, shift), and one more, the length of the row beside them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertsOp {
    /// The experts in all.
    pub experts: usize,
    /// Those that a row takes.
    pub chosen: usize,
    /// The numbers of a row.
    pub width: usize,
    /// Those inside an expert.
    pub inner: usize,
    /// Where gate and up are cut.
    pub limit: f64,
    /// The numbers that a rounding has a scale for.
    pub group: usize,
    /// The codes of a weight that one scale is for.
    pub block: usize,
    /// The first rounding has no scale below `2^-least`.
    pub least: i32,
    /// The first expert whose matrices are here.
    pub from: usize,
    /// How many experts' matrices are here.
    pub count: usize,
    /// Whether the weights lie in tiles.
    pub tiled: bool,
    /// Above which number the operator takes a scale, and twelve above it the last.
    pub shift: usize,
    /// The numbers of the row of the product beside the experts, where there is one.
    pub shared: Option<usize>,
}

/// **What a kernel does at the places where a wrong one does something else**: [`RIGHT`] is the
/// operator's own.
#[derive(Clone, Copy)]
pub struct ExpertSteps {
    /// The first rounding's least scale, as the power of two that it is one over; `None`: the
    /// words'.
    pub least: Option<i32>,
    /// The second rounding's rule, a scale form of [`Quant`].
    pub inner_form: u64,
    /// The gate as it is cut, from the number and the limit.
    pub gate: fn(f64, f64) -> f64,
    /// The up as it is cut.
    pub up: fn(f64, f64) -> f64,
    /// Whether gate and up change places.
    pub exchanged: bool,
    /// How many blocks further on a weight's scale is read.
    pub scale_off: usize,
    /// How many numbers a loop leaves out: the first and the last of the row, then the first and
    /// the last inside an expert.
    pub lost: [usize; 4],
}

/// `x` with zeros for its first and its last numbers, as many as `lost` says.
fn without_ends(mut x: Vec<f64>, lost: &[usize]) -> Vec<f64> {
    let n = x.len();
    x[..lost[0]].fill(0.0);
    x[n - lost[1]..].fill(0.0);
    x
}

/// The operator's own.
pub const RIGHT: ExpertSteps = ExpertSteps {
    least: None,
    inner_form: INSIDE_AN_EXPERT,
    gate: f64::min,
    up: |x, limit| x.clamp(-limit, limit),
    exchanged: false,
    scale_off: 0,
    lost: [0; 4],
};

/// In a tile of 64 by 64 codes where the size of each lies and where its sign, counted in codes
/// from the tile's first.
static IN_TILE: LazyLock<Vec<[usize; 2]>> = LazyLock::new(|| {
    (0..64 * 64)
        .map(|e| tile_places(64, e / 64, e % 64))
        .collect()
});

/// **Matrices of one shape in FP4**, one behind the other: two codes a byte, and a scale a byte for
/// each block of a row.
#[derive(Clone, Copy)]
struct Fp4<'a> {
    bytes: &'a [f64],
    scales: &'a [f64],
    rows: usize,
    columns: usize,
    block: usize,
    tiled: bool,
    shift: usize,
    scale_off: usize,
}

impl Fp4<'_> {
    /// Row `r` of matrix `m`, in numbers.
    ///
    /// # Errors
    /// A byte that is no scale: the operator has no number for it.
    fn row(&self, m: usize, r: usize, out: &mut [f64]) -> Result<(), String> {
        let (bytes, blocks) = (self.rows * self.columns / 2, self.columns / self.block);
        let stored = &self.bytes[m * bytes..][..bytes];
        let code = |at: usize| stored[at / 2] as usize >> (4 * (at % 2)) & 15;
        if self.tiled {
            for (t, out) in out.chunks_mut(64).enumerate() {
                let first = tile_places(self.rows, r / 64 * 64, 64 * t)[0];
                for (o, [size, sign]) in out.iter_mut().zip(&IN_TILE[r % 64 * 64..]) {
                    *o = FP4[code(first + size) & 7 | code(first + sign) & 8];
                }
            }
        } else {
            let first = r * self.columns;
            out.iter_mut()
                .enumerate()
                .for_each(|(c, o)| *o = FP4[code(first + c)]);
        }
        let scales = &self.scales[m * self.rows * blocks..][..self.rows * blocks];
        // What was taken off a stored scale.
        let less = if self.tiled { self.shift } else { 0 };
        for (h, out) in out.chunks_mut(self.block).enumerate() {
            let h = (h + self.scale_off) % blocks;
            let at = if self.tiled {
                lane_place(self.rows, r, h)
            } else {
                r * blocks + h
            };
            let e = scales[at] as usize + less;
            if e <= self.shift || e > self.shift + SCALES as usize {
                return Err(format!(
                    "scale {h} of row {r} of matrix {m} is the byte {}: none above {}",
                    scales[at], self.shift
                ));
            }
            let by = 2f64.powi(e as i32 - 127);
            out.iter_mut().for_each(|o| *o *= by);
        }
        Ok(())
    }
}

/// A product's sum: its value, and the root of the squares of its terms.
fn product(w: &[f64], x: &[f64]) -> (f64, f64) {
    let squares: f64 = w.iter().zip(x).map(|(w, x)| (w * x) * (w * x)).sum();
    (dot_fast(w, x).0, squares.sqrt())
}

/// How far such a sum moves where a kernel stores it.
fn moves((sum, root): (f64, f64)) -> f64 {
    STORED * sum.abs() + SUMMED * root
}

fn silu(x: f64) -> f64 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        x * x.exp() / (1.0 + x.exp())
    }
}

/// Where `silu` is least.
const LEAST_OF_SILU: f64 = -1.278_464_542_761_074;

/// The least and the largest of `silu` from `low` to `high`.
fn silu_between(low: f64, high: f64) -> [f64; 2] {
    let (a, b) = (silu(low), silu(high));
    let least = if low < LEAST_OF_SILU && LEAST_OF_SILU < high {
        silu(LEAST_OF_SILU)
    } else {
        a.min(b)
    };
    [least, a.max(b)]
}

/// `x` rounded to FP8 in groups, each with the least power of two that brings its largest number to
/// 448 or below, and none below `2^-least`. An `x` of 16 bits over a power of two is a number
/// of 32.
fn by_powers(x: &[f64], group: usize, least: i32) -> Result<Vec<f64>, String> {
    if let Some(i) = x.iter().position(|x| !x.is_finite()) {
        return Err(format!("number {i} of the row is {}", x[i]));
    }
    let of = |g: &[f64]| {
        let top = g.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let mut scale = 2f64.powi(-least);
        while scale * 448.0 < top {
            scale *= 2.0;
        }
        g.iter()
            .map(|x| f64::from(e4m3_val(e4m3_bits((x / scale) as f32))) * scale)
            .collect::<Vec<f64>>()
    };
    Ok(x.chunks(group).flat_map(of).collect())
}

/// The numbers inside an expert behind the second rounding, and how far a kernel's may be from
/// each.
struct Inside {
    values: Vec<f64>,
    off: Vec<f64>,
}

/// One result of a card's experts: a number an element, and what a right kernel's may be off by.
struct Added {
    values: Vec<f64>,
    also: Vec<f64>,
}

/// The operands of a row, each of the length that the words say.
struct Operands<'a> {
    x: Term<'a>,
    ids: Term<'a>,
    shares: Term<'a>,
    both: Fp4<'a>,
    downs: Fp4<'a>,
    shared: Option<[Term<'a>; 2]>,
}

impl ExpertsOp {
    fn operands<'a>(&self, args: &[Members<'a>], scale_off: usize) -> Result<Operands<'a>, String> {
        if args.len() != self.arity() {
            return Err(format!("{} operands", args.len()));
        }
        let codes = self.count * self.inner * self.width;
        let of = |i: usize, len: usize| tensor_of(args, i, len);
        let weight = |i: usize, rows: usize, columns: usize, numbers: usize| {
            Ok::<_, String>(Fp4 {
                bytes: of(i, numbers / 2)?.values,
                scales: of(i + 1, numbers / self.block)?.values,
                rows,
                columns,
                block: self.block,
                tiled: self.tiled,
                shift: self.shift,
                scale_off,
            })
        };
        let shared = self
            .shared
            .map(|n| Ok::<_, String>([of(7, n)?, of(8, self.width * n)?]))
            .transpose()?;
        Ok(Operands {
            x: of(0, self.width)?,
            ids: of(1, self.chosen)?,
            shares: of(2, self.chosen)?,
            both: weight(3, 2 * self.inner, self.width, 2 * codes)?,
            downs: weight(5, self.width, self.inner, codes)?,
            shared,
        })
    }

    /// The place of each chosen expert among the matrices that are here; `None` for one that is
    /// not.
    ///
    /// # Errors
    /// A choice that names no expert at all: the operator has no value for it.
    pub fn places(&self, ids: &[f64]) -> Result<Vec<Option<usize>>, String> {
        let named = ids
            .iter()
            .map(|id| Ok(usize::try_from(int_at(*id)?).ok()))
            .collect::<Result<Vec<Option<usize>>, String>>()?;
        if !named.iter().flatten().any(|e| *e < self.experts) {
            return Err(format!("the choice {ids:?} names no expert"));
        }
        let place = |e: &Option<usize>| e.and_then(|e| e.checked_sub(self.from));
        Ok(named
            .iter()
            .map(|e| place(e).filter(|p| *p < self.count))
            .collect())
    }

    /// **The gates' matrix of one expert, row by row**, from its own bytes and scales: `bytes` and
    /// `scales` are what [`ExpertsOp::own_gates`] says of the ports of gate and up.
    ///
    /// # Errors
    /// A byte that is no scale.
    pub fn gates(&self, bytes: &[f64], scales: &[f64]) -> Result<Vec<f64>, String> {
        let both = Fp4 {
            bytes,
            scales,
            rows: 2 * self.inner,
            columns: self.width,
            block: self.block,
            tiled: self.tiled,
            shift: self.shift,
            scale_off: 0,
        };
        let mut all = vec![0.0; self.inner * self.width];
        for (r, row) in all.chunks_exact_mut(self.width).enumerate() {
            both.row(0, r, row)?;
        }
        Ok(all)
    }

    /// How many bytes and how many scales an expert has in the ports of gate and up. Those of the
    /// first one stand first.
    pub fn own_gates(&self) -> [usize; 2] {
        let codes = 2 * self.inner * self.width;
        [codes / 2, codes / self.block]
    }

    /// What expert `place` has behind the second rounding for the rounded row `x`.
    fn inside(
        &self,
        both: &Fp4<'_>,
        x: &[f64],
        place: usize,
        steps: &ExpertSteps,
    ) -> Result<Inside, String> {
        let (mut w, mut act, mut moved) = (vec![0.0; self.width], vec![], vec![]);
        for i in 0..self.inner {
            let mut sums = [(0.0, 0.0); 2];
            for (k, sum) in sums.iter_mut().enumerate() {
                both.row(place, k * self.inner + i, &mut w)?;
                *sum = product(&w, x);
            }
            if steps.exchanged {
                sums.swap(0, 1);
            }
            let [gate, up] = sums;
            let (g, u) = (
                |by: f64| (steps.gate)(gate.0 + by * moves(gate), self.limit),
                |by: f64| (steps.up)(up.0 + by * moves(up), self.limit),
            );
            let number = silu(g(0.0)) * u(0.0);
            let far = silu_between(g(-1.0), g(1.0))
                .into_iter()
                .flat_map(|s| [s * u(-1.0), s * u(1.0)])
                .fold(0.0f64, |far, x| far.max((x - number).abs()));
            act.push(number);
            moved.push(far);
        }
        let q = Quant {
            places: 1,
            width: self.inner,
            group: self.group,
            scale_form: steps.inner_form,
            least: crate::oracle::quant::LEAST_POWER,
        };
        let exact = Term {
            values: &act,
            bounds: &[],
        };
        let values = quant::quantized(q, exact)?.values;
        let reach = quant::reach(q, &act, &quant::moves(&act, Some(&moved)))?;
        let off = values
            .iter()
            .zip(reach.middle.iter().zip(&reach.within))
            .map(|(v, (middle, within))| (middle - v).abs() + within)
            .collect();
        Ok(Inside {
            values: without_ends(values, &steps.lost[2..]),
            off,
        })
    }

    /// **The result by `steps`**, for the row `args`, whose choices stand at `places` of the
    /// matrices here with the shares `shares`; `with` says whether the product beside the experts
    /// is added.
    fn added(
        &self,
        of: &Operands<'_>,
        (places, shares): (&[Option<usize>], &[f64]),
        with: bool,
        steps: &ExpertSteps,
    ) -> Result<Added, String> {
        let x = by_powers(of.x.values, self.group, steps.least.unwrap_or(self.least))?;
        let x = without_ends(x, &steps.lost[..2]);
        let mut out = Added {
            values: vec![0.0; self.width],
            also: vec![0.0; self.width],
        };
        // What the codes that may be others change in each number: the plain sum, and that of the
        // squares.
        let mut codes = vec![(0.0, 0.0); self.width];
        let mut w = vec![0.0; self.inner];
        for (place, share) in places.iter().zip(shares) {
            let Some(place) = place.filter(|_| *share != 0.0) else {
                continue;
            };
            let act = self.inside(&of.both, &x, place, steps)?;
            for (o, (all, squares)) in codes.iter_mut().enumerate() {
                of.downs.row(place, o, &mut w)?;
                let result = product(&w, &act.values);
                for (w, off) in w.iter().zip(&act.off) {
                    let change = (share * w * off).abs();
                    *all += change;
                    *squares += change * change;
                }
                out.values[o] += share * result.0;
                out.also[o] += share.abs() * (TOGETHER * result.0.abs() + SUMMED * result.1);
            }
        }
        for (also, (all, squares)) in out.also.iter_mut().zip(codes) {
            *also += f64::min(all, SPREAD * squares.sqrt());
        }
        if let Some([row, weight]) = of.shared.filter(|_| with) {
            for (o, w) in weight.values.chunks_exact(row.values.len()).enumerate() {
                let result = product(w, row.values);
                out.values[o] += result.0;
                out.also[o] += TOGETHER * result.0.abs() + SUMMED * result.1;
            }
        }
        Ok(out)
    }

    /// **A wrong kernel's result**: by `steps`, with `chosen` in place of the row's own choice (the
    /// places and the shares), and without the product beside the experts unless `with`.
    ///
    /// # Errors
    /// Operands that do not fit.
    pub fn wrong(
        &self,
        args: &[Members<'_>],
        steps: &ExpertSteps,
        chosen: ExpertsTaken,
        with: bool,
    ) -> Result<Vec<f64>, String> {
        let of = self.operands(args, steps.scale_off)?;
        let (places, shares) = chosen(self, self.places(of.ids.values)?, of.shares.values);
        Ok(self.added(&of, (&places, &shares), with, steps)?.values)
    }
}

/// What a row takes, from its own choice: the places among the matrices here, and the shares.
pub type ExpertsTaken =
    fn(&ExpertsOp, Vec<Option<usize>>, &[f64]) -> (Vec<Option<usize>>, Vec<f64>);

/// The operator with the words `w`: the one with a product beside the experts where there is a word
/// for it.
pub fn of_words(w: &[u64]) -> Result<ExpertsOp, String> {
    let row = &OPERATORS[usize::from(w.len() > 14)];
    read(row.entry.id, w).map(|(op, _)| op)
}

fn read(id: &str, w: &[u64]) -> Result<(ExpertsOp, Option<Elem>), String> {
    let with = id == "coral/rounded-experts-and-product";
    let checked = if with {
        ExpertsAndProduct::check(w)
    } else {
        RoundedExperts::check(w)
    };
    checked.ok_or_else(|| format!("words {w:?} are refused by the operator"))?;
    let words = Words::of(w, 14 + usize::from(with), 4)?;
    let n = |i: usize| words.size(i);
    let numbers = [n(10)?, 2 * n(3)?, n(2)?]
        .into_iter()
        .try_fold(1usize, |all, n| all.checked_mul(n));
    numbers.ok_or_else(|| format!("words {w:?}: too many numbers"))?;
    let op = ExpertsOp {
        experts: n(0)?,
        chosen: n(1)?,
        width: n(2)?,
        inner: n(3)?,
        limit: w[4] as f64 / w[5] as f64,
        group: n(6)?,
        block: n(8)?,
        least: i32::try_from(w[7])
            .ok()
            .filter(|least| *least <= 64)
            .ok_or_else(|| format!("a least scale of 2^-{}", w[7]))?,
        from: n(9)?,
        count: n(10)?,
        tiled: w[12] == 1,
        shift: n(13)?,
        shared: with.then(|| n(14)).transpose()?,
    };
    Ok((op, words.format(11)?))
}

impl FamilyOp for ExpertsOp {
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(ExpertsOp, Option<Elem>), String>> {
        OPERATORS
            .iter()
            .any(|row| row.entry.id == id)
            .then(|| read(id, w))
    }

    fn id(&self) -> &'static str {
        match self.shared {
            None => "coral/rounded-experts",
            Some(_) => "coral/rounded-experts-and-product",
        }
    }

    fn row_len(&self) -> usize {
        self.width
    }

    fn arity(&self) -> usize {
        if self.shared.is_some() {
            9
        } else {
            7
        }
    }

    fn value(&self, args: &[Members<'_>]) -> Result<Value, String> {
        let of = self.operands(args, 0)?;
        let places = self.places(of.ids.values)?;
        let all = self.added(&of, (&places, of.shares.values), true, &RIGHT)?;
        // Far below what the steps may be off by, and of its size: the sums here, in 64 bits.
        let bounds = all.also.iter().map(|x| x * 2f64.powi(-30)).collect();
        Ok(Value {
            also: all.also,
            ..Value::of(all.values, bounds)
        })
    }
}

#[cfg(test)]
#[path = "rounded_experts_tests.rs"]
pub(crate) mod tests;
