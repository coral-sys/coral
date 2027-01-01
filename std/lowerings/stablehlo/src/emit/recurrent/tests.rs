//! The recurrent layer held against the row-after-row computation, written here in f64 from the
//! operators' meanings (`std/ops/dense/src/recurrent`).
//!
//! **How far a computed number may be off.** Each is divided by the largest number `M` of its case,
//! so a limit is a part of `M`. A rounding in f32 is off by at most 2^-24 of the number, one in
//! bf16 by at most 2^-8. The limits are reckoned from how many roundings of a number as large as
//! `M` a result goes through; none is taken from what a run gave. They are estimates and not
//! bounds: a sum of products counts as one rounding, since those of its terms go both ways and each
//! term is smaller than the sum may be.
//!
//! | Cases | Limit | Where it comes from |
//! | --- | --- | --- |
//! | `recurrent-*-bits`, `recurrent-shifted*` | 0 | Copies, or bits that nobody writes. |
//! | `recurrent-{runs,singles}-f32-numbers` | `(8 n + 6) 2^-24` for `n` rows a request ([`rounded_in_f32`]) | Eight roundings a row, one behind the other: the convolution's result, its difference from what the memory has, that times the key, the sum into the memory; and in each of the two sigmoids, the convolution's and the write gate's, the sum and the quotient. Six to read it: the product with the query, the sum, the division, the result, and the two of the query's sigmoid. The library's exponentials are not counted. For 7 rows 3.7e-6, for one 8.3e-7. `M` is at most about 16: 4 inputs of at most 4 with weights below 1. |
//! | `recurrent-{runs,singles}-bf16-numbers` | `8 * 2^-8` | The convolution's result is rounded to bf16, or not, as XLA likes. So a row brings 3 roundings: its value, and its key twice, in the difference and in the sum; and to read brings 2: the query and the result. For 7 rows that is 23. Each is off by anything up to 2^-8 either way, by 2^-8 / sqrt(3) in the mean square, so 23 of them by 2.8 * 2^-8; the limit is about three times that. For one row it is 5 roundings, below the limit even if all go one way. `M` as above. |
//! | `recurrent-apart-*` ([`apart`]) | 0 | The same step twice, with one number that is not finite and without: whether bits are equal, and whether numbers are NaN. |
//! | `recurrent-inverse-256` | `256 * 2^-24` | One rounding a row; no number of the inverse is over 1. |
//! | `memory-*` ([`long`]) | `(rows + 2) 2^-24` | One rounding a row, of a memory that forgets nothing, all going one way, and the two of the write gate's sigmoid, which move all that is written by one part of it: for 512 rows 3.1e-5, for 256 1.5e-5. `M` is 106 and 154 in what is read, 1656 and 2361 in the memory. The limit before was 4 times what a loop in f32 is off by, which was a guess. |
//!
//! Eight faults were planted, one at a time, and run with these limits. How many times its limit
//! the worst number of a case then was:
//!
//! | Fault | Red cases |
//! | --- | --- |
//! | Each row takes the kept inputs from the store and not from the rows before | `recurrent-runs-f32-numbers` 134,000; `recurrent-runs-bf16-numbers` 16. The `memory-*` cases have no convolution. |
//! | Each row takes the memory from the store and not from the row before | `memory-512-*` 32,000; `memory-mixed-*` 66,000; `recurrent-runs-f32-numbers` 72,000; `recurrent-runs-bf16-numbers` 8.6; and 10 of `recurrent-apart-*` |
//! | No row is taken out before the products over all rows | All `recurrent-apart-*` over runs that have a NaN, and the cases with rows past the live ones, whose numbers are NaN |
//! | A `d` that overflows is not taken out | `recurrent-apart-overflow`, `recurrent-apart-overflow-last-doubling` |
//! | Two requests are not set apart behind the products of the inverse | `recurrent-inverse-apart` alone: no rows make an infinity there |
//! | A request that suffers gets no NaN | 12 of `recurrent-apart-*` |
//! | A key whose squares overflow becomes 0 | `recurrent-apart-keys-1e25` |
//! | An infinite write gate is an open or a shut one | `recurrent-apart-write-infinite` |
use super::{gated_delta, layer, put, shifted, taken, Layer, StateTables};
use crate::builder::ModuleBuilder;
use crate::calls::{CallRole, Generation, PinnedCall, PinnedCalls};
use crate::cases::{builder, f32_bits, finish, given, on_one_chip, Given};
use crate::ir::{BinaryOperation, Element, Number, Operation, Type, Val};
use crate::why::EmitError;

mod apart;
mod long;

/// The sizes of a layer: words by name.
#[derive(Clone, Copy)]
pub(crate) struct Sizes {
    pub heads: usize,
    pub v_heads: usize,
    pub key: usize,
    pub value: usize,
    pub taps: usize,
    pub units: usize,
}

/// How far the numbers of a request of `rows` rows may be off in f32, as a part of the largest:
/// reckoned at the head of this file.
pub(crate) fn rounded_in_f32(rows: usize) -> f64 {
    (8 * rows + 6) as f64 / f64::from(1 << 24)
}

impl Sizes {
    pub fn channels(self) -> usize {
        2 * self.heads * self.key + self.v_heads * self.value
    }
    pub fn matrix(self) -> usize {
        self.v_heads * self.key * self.value
    }
    pub fn delta(self, format: u64) -> Vec<u64> {
        let sizes = [self.heads, self.v_heads, self.key, self.value].map(|n| n as u64);
        [&sizes[..], &[1, 1_000_000, format]].concat()
    }
}

/// A step's tables. A request past the live ones has no rows and names unit 0.
pub(crate) struct Tables {
    pub lens: Vec<usize>,
    pub from: Vec<usize>,
    pub to: Vec<usize>,
    pub has: Vec<usize>,
}

impl Tables {
    pub fn starts(&self) -> Vec<usize> {
        let mut starts = vec![0];
        for n in &self.lens {
            starts.push(starts[starts.len() - 1] + n);
        }
        starts
    }
    fn given(&self) -> [Given; 4] {
        [&self.starts(), &self.from, &self.to, &self.has].map(|t| {
            let numbers: Vec<f64> = t.iter().map(|n| *n as f64).collect();
            given(Element::I32, &[t.len() as u64], numbers)
        })
    }
}

/// The largest number of `x`, NaNs aside, taken up to a whole one.
pub(crate) fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |most: f64, v| most.max(v.abs())).ceil()
}

/// The numbers of a whole store of f32. A program may not cast one, so its units are taken first; a
/// test's is small.
fn all_units(b: &mut ModuleBuilder, store: Val) -> Result<Val, EmitError> {
    let units = b.shape(store)[0];
    let all = b.iota(Element::I32, &[units], 0)?;
    let taken = b.take_rows(store, all)?;
    b.bits_as(taken, Element::F32)
}

/// `x` as parts of `most`.
fn parts_of(x: &[f64], most: f64) -> Vec<f64> {
    x.iter().map(|v| v / most).collect()
}

/// The same of a value, in f32.
fn part_of(b: &mut ModuleBuilder, x: Val, most: f64) -> Result<Val, EmitError> {
    let shape = b.shape(x).to_vec();
    let x = b.convert(x, Element::F32)?;
    let most = b.constant(Number::Int(most as i64), Element::F32, &shape)?;
    b.binary(BinaryOperation::Divide, x, most)
}

/// Numbers that differ from place to place, in `-1 .. 1`: the high bits of a multiplicative
/// generator.
pub(crate) struct Draw(pub u64);

impl Draw {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f64 / f64::from(1 << 23) - 1.0
    }
    fn many(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| self.next() * scale).collect()
    }
    /// Numbers that bf16 has: 7 bits and a sign.
    pub fn short(&mut self, n: usize, unit: f64) -> Vec<f64> {
        (0..n)
            .map(|_| (self.next() * 127.0).round() * unit)
            .collect()
    }
}

/// The arithmetic in which the rows are computed one after another: f64 for what is expected, f32
/// for what a loop on the chip would give.
pub(crate) trait Real:
    Copy + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self>
{
    fn of(x: f64) -> Self;
    fn back(self) -> f64;
}

impl Real for f64 {
    fn of(x: f64) -> Self {
        x
    }
    fn back(self) -> f64 {
        self
    }
}

impl Real for f32 {
    fn of(x: f64) -> Self {
        x as f32
    }
    fn back(self) -> f64 {
        f64::from(self)
    }
}

fn dot<T: Real>(a: impl Iterator<Item = T>, b: impl Iterator<Item = T>) -> T {
    a.zip(b).fold(T::of(0.0), |sum, (x, y)| sum + x * y)
}

/// One row of the memory's step. `s` is `[V, Dv, Dk]`; `x` the row `[q | k | v]`; `gates` its two
/// gates and the two weights, `[V]` each. Gives what it reads.
fn step<T: Real>(z: Sizes, s: &mut [T], x: &[f64], gates: [&[f64]; 4]) -> Vec<f64> {
    let (keys, group) = (z.heads * z.key, z.v_heads / z.heads);
    let unit = |from: usize| -> Vec<T> {
        let part = &x[from..from + z.key];
        let length = (dot::<f64>(part.iter().copied(), part.iter().copied()) + 1e-6).sqrt();
        part.iter().map(|v| T::of(v / length)).collect()
    };
    let mut out = vec![];
    for h in 0..z.v_heads {
        let q = unit(h / group * z.key);
        let k = unit(keys + h / group * z.key);
        let [write, forget, a_log, bias] = gates.map(|g| g[h]);
        let beta = T::of(1.0 / (1.0 + (-write).exp()));
        let keep = T::of((-a_log.exp() * (forget + bias).exp().ln_1p()).exp());
        let s = &mut s[h * z.key * z.value..][..z.key * z.value];
        for e in 0..z.value {
            let column = |i: usize| e * z.key + i;
            for i in 0..z.key {
                s[column(i)] = keep * s[column(i)];
            }
            let has = dot((0..z.key).map(|i| s[column(i)]), k.iter().copied());
            let v = T::of(x[2 * keys + h * z.value + e]);
            let change = beta * (v + T::of(-1.0) * has);
            for i in 0..z.key {
                s[column(i)] = s[column(i)] + change * k[i];
            }
            let read = dot((0..z.key).map(|i| s[column(i)]), q.iter().copied());
            out.push(read.back() / (z.key as f64).sqrt());
        }
    }
    out
}

/// What a step leaves: each live row's result, and by unit the states that were written.
pub(crate) struct Left {
    pub out: Vec<f64>,
    pub states: Vec<(usize, Vec<f64>)>,
}

/// The memory's step for all live rows, one after another. `old[u]` is unit `u`.
pub(crate) fn rows_in_turn<T: Real>(
    z: Sizes,
    t: &Tables,
    x: &[f64],
    gates: [&[f64]; 4],
    old: &[f64],
) -> Left {
    let (w, m, v) = (z.channels(), z.matrix(), z.v_heads);
    let (starts, mut out, mut states) = (t.starts(), vec![], vec![]);
    for (r, n) in t.lens.iter().enumerate().filter(|(_, n)| **n > 0) {
        let mut s: Vec<T> = if t.has[r] == 1 {
            old[t.from[r] * m..][..m]
                .iter()
                .map(|x| T::of(*x))
                .collect()
        } else {
            vec![T::of(0.0); m]
        };
        for row in starts[r]..starts[r] + n {
            let own = [
                &gates[0][row * v..][..v],
                &gates[1][row * v..][..v],
                gates[2],
                gates[3],
            ];
            out.extend(step(z, &mut s, &x[row * w..][..w], own));
        }
        states.push((t.to[r], s.into_iter().map(T::back).collect()));
    }
    Left { out, states }
}

/// `n` numbers of which those behind `x` are not asked for.
pub(crate) fn padded(x: &[f64], n: usize) -> Vec<f64> {
    let mut all = x.to_vec();
    all.resize(n, f64::NAN);
    all
}

/// The bits that a store holds where nobody may read or write: denormals, infinities, both kinds of
/// NaN, minus zero, and any others.
pub(crate) fn odd_bits(n: usize, most: u64) -> Vec<f64> {
    let odd = [
        0x0000_0001,
        0x807F_FFFF,
        0x7F80_0001,
        0xFFC1_2345,
        0x8000_0000,
        0x7F80_0000,
    ];
    (0..n as u64)
        .map(|i| (odd[(i % 6) as usize] ^ (i / 6 * 0x0100_0193)) % most)
        .map(|b| b as f64)
        .collect()
}

const SMALL: Sizes = Sizes {
    heads: 2,
    v_heads: 4,
    key: 3,
    value: 2,
    taps: 3,
    units: 8,
};

/// Which types a case of the whole layer has: rows in bf16 beside kept inputs in bf16, or all in
/// f32.
#[derive(Clone, Copy, PartialEq)]
enum Rows {
    Bf16,
    F32,
}

/// The whole layer over `t`, `rows` rows of which the last may be past the live ones. Two cases:
/// the numbers that are computed, and the bits that are copied or left alone.
fn whole_layer(name: &str, t: &Tables, rows: usize, of: Rows) {
    let z = SMALL;
    let (w, v, m) = (z.channels(), z.v_heads, z.matrix());
    let (element, bits, wide, most) = match of {
        Rows::Bf16 => (Element::Bf16, Element::U16, 0x1_0000_u64, 1 << 16),
        Rows::F32 => (Element::F32, Element::U32, 1, 1 << 32),
    };
    let live: usize = t.lens.iter().sum();
    let mut draw = Draw(7);
    let mut x = draw.short(rows * w, 1.0 / 32.0);
    let mut write = draw.short(rows * v, 1.0 / 64.0);
    let mut forget = draw.short(rows * v, 1.0 / 64.0);
    // A row past the live ones may hold anything.
    x[live * w..].fill(f64::INFINITY);
    write[live * v..].fill(f64::INFINITY);
    forget[live * v..].fill(f64::NEG_INFINITY);
    let weight = draw.short(w * (z.taps + 1), 1.0 / 128.0);
    let (rate, bias) = (draw.short(v, 1.0 / 64.0), draw.short(v, 1.0 / 64.0));

    // The units: numbers where a request starts from one, any bits elsewhere.
    let as_kept = |x: &[f64]| -> Vec<f64> {
        f32_bits(x)
            .iter()
            .map(|b| (*b as u64 / wide) as f64)
            .collect()
    };
    let (kept_len, mut kept) = (z.taps * w, draw.short(z.units * z.taps * w, 1.0 / 32.0));
    let mut memory = draw.short(z.units * m, 1.0 / 16.0);
    let (mut kept_bits, mut memory_bits) = (as_kept(&kept), f32_bits(&memory));
    for u in 0..z.units {
        let read = (0..t.lens.len()).any(|r| t.lens[r] > 0 && t.has[r] == 1 && t.from[r] == u);
        if !read {
            kept_bits[u * kept_len..][..kept_len].copy_from_slice(&odd_bits(kept_len, most));
            memory_bits[u * m..][..m].copy_from_slice(&odd_bits(m, 1 << 32));
            kept[u * kept_len..][..kept_len].fill(f64::NAN);
            memory[u * m..][..m].fill(f64::NAN);
        }
    }

    // The convolution, request by request: its inputs are those that it kept, then its rows.
    let (starts, mut conv, mut kept_after) = (t.starts(), vec![], kept_bits.clone());
    for (r, n) in t.lens.iter().enumerate().filter(|(_, n)| **n > 0) {
        let mut inputs = if t.has[r] == 1 {
            kept[t.from[r] * kept_len..][..kept_len].to_vec()
        } else {
            vec![0.0; kept_len]
        };
        inputs.extend(&x[starts[r] * w..][..n * w]);
        for row in 0..*n {
            for c in 0..w {
                let of_tap = |k: usize| inputs[(row + k) * w + c] * weight[c * (z.taps + 1) + k];
                let sum: f64 = (0..=z.taps).map(of_tap).sum();
                conv.push(sum / (1.0 + (-sum).exp()));
            }
        }
        let left = as_kept(&inputs[n * w..]);
        kept_after[t.to[r] * kept_len..][..kept_len].copy_from_slice(&left);
    }
    let left = rows_in_turn::<f64>(z, t, &conv, [&write, &forget, &rate, &bias], &memory);

    let (n, h, w64, u) = (rows as u64, v as u64, w as u64, z.units as u64);
    let taps = z.taps as u64;
    let [starts, from, to, has] = t.given();
    let inputs = [
        given(element, &[n, w64], x),
        given(element, &[w64, taps + 1], weight),
        given(element, &[n, h], write),
        given(element, &[n, h], forget),
        given(element, &[h], rate),
        given(element, &[h], bias),
        given(bits, &[u, taps, w64], kept_bits),
        given(
            Element::U32,
            &[u, h, z.value as u64, z.key as u64],
            memory_bits.clone(),
        ),
        from,
        to,
        has,
        starts,
    ];
    let format = u64::from(of == Rows::F32);
    let (conv_words, delta_words) = ([w64, taps, format], z.delta(format));
    let build = |b: &mut ModuleBuilder, i: &[Val]| {
        let runs = StateTables {
            starts: i[11],
            from: i[8],
            to: i[9],
            has: i[10],
        };
        let kept = taken(b, i[6], runs)?;
        let step = Layer {
            conv: &conv_words,
            delta: &delta_words,
            rows: i[0],
            weight: i[1],
            gates: [i[2], i[3], i[4], i[5]],
            kept,
            memory: i[7],
            runs,
        };
        let (out, [kept, memory]) = layer(b, &step, &crate::calls::plain())?;
        let kept = put(b, i[6], runs, kept)?;
        Ok(vec![out, kept, memory, all_units(b, memory)?])
    };
    let nothing = |n: usize| vec![f64::NAN; n];
    let (outs, all_kept, all_memory) = (rows * v * z.value, kept_after.len(), memory_bits.len());

    // The limits are reckoned at the head of this file.
    let mut computed = nothing(all_memory);
    let mut untouched = memory_bits;
    for (unit, state) in &left.states {
        computed[unit * m..][..m].copy_from_slice(state);
        untouched[unit * m..][..m].fill(f64::NAN);
    }
    let most = largest(&[&conv[..], &memory, &computed].concat());
    let longest = t.lens.iter().max().copied().unwrap_or(0);
    let limit = match of {
        Rows::F32 => rounded_in_f32(longest),
        Rows::Bf16 => 8.0 / 256.0,
    };
    let numbers = [
        parts_of(&padded(&left.out, outs), most),
        nothing(all_kept),
        nothing(all_memory),
        parts_of(&computed, most),
    ];
    let name_of = |what: &str| format!("{name}-{what}");
    on_one_chip(&name_of("numbers"), &inputs, &numbers, limit, |b, i| {
        let made = build(b, i)?;
        let out = part_of(b, made[0], most)?;
        let memory = part_of(b, made[3], most)?;
        Ok(vec![out, made[1], made[2], memory])
    });
    // Bits: the kept inputs are copies, and a unit that nobody writes keeps its own.
    let exact = [nothing(outs), kept_after, untouched, nothing(all_memory)];
    on_one_chip(&format!("{name}-bits"), &inputs, &exact, 0.0, build);
}

/// Requests with 1, 2, 7 and 3 rows: in place, from a unit that two start from, and without a state
/// from a unit that holds NaNs; then two requests and three rows past the live ones.
fn runs() -> Tables {
    Tables {
        lens: vec![1, 2, 7, 3, 0, 0],
        from: vec![3, 5, 5, 6, 0, 0],
        to: vec![3, 1, 2, 6, 0, 0],
        has: vec![1, 1, 1, 0, 0, 1],
    }
}

/// One row a request: in place, from another unit, without a state, and one past the live ones.
fn singles() -> Tables {
    Tables {
        lens: vec![1, 1, 1, 0],
        from: vec![4, 5, 2, 0],
        to: vec![4, 7, 2, 0],
        has: vec![1, 1, 0, 1],
    }
}

#[test]
fn a_layer_over_runs_of_rows() {
    whole_layer("recurrent-runs-f32", &runs(), 16, Rows::F32);
    whole_layer("recurrent-runs-bf16", &runs(), 16, Rows::Bf16);
}

#[test]
fn a_layer_over_one_row_a_request() {
    whole_layer("recurrent-singles-f32", &singles(), 4, Rows::F32);
    whole_layer("recurrent-singles-bf16", &singles(), 4, Rows::Bf16);
}

/// The kept inputs of a store of 5 channels, any bits: no float is made of them on the way.
#[test]
fn the_kept_inputs_of_any_channels_are_copies() {
    for (name, t, rows) in [
        ("recurrent-shifted", runs(), 16),
        ("recurrent-shifted-singles", singles(), 4),
    ] {
        let (w, units) = (5, 8);
        // Bits that are all different, those of NaNs, infinities and denormals among them.
        let bits = |from: usize, n: usize| -> Vec<f64> {
            let odd = |i: usize| (i * 40_503 + 0x7F7F) % 65_536;
            (from..from + n).map(|i| odd(i) as f64).collect()
        };
        let (store, x) = (bits(0, units * 3 * w), bits(units * 3 * w, rows * w));
        let (starts, mut after) = (t.starts(), store.clone());
        for (r, n) in t.lens.iter().enumerate().filter(|(_, n)| **n > 0) {
            let mut inputs = vec![0.0; 3 * w];
            if t.has[r] == 1 {
                inputs = store[t.from[r] * 3 * w..][..3 * w].to_vec();
            }
            inputs.extend(&x[starts[r] * w..][..n * w]);
            after[t.to[r] * 3 * w..][..3 * w].copy_from_slice(&inputs[n * w..]);
        }
        let [starts, from, to, has] = t.given();
        let inputs = [
            given(Element::U16, &[rows as u64, w as u64], x),
            given(Element::U16, &[units as u64, 3, w as u64], store),
            from,
            to,
            has,
            starts,
        ];
        on_one_chip(name, &inputs, &[after], 0.0, |b, i| {
            let runs = StateTables {
                starts: i[5],
                from: i[2],
                to: i[3],
                has: i[4],
            };
            let kept = taken(b, i[1], runs)?;
            let kept = shifted(b, i[0], kept, runs)?;
            Ok(vec![put(b, i[1], runs, kept)?])
        });
    }
}

/// A layer at a model's sizes, on one chip of 8, with a list of one made-up kernel for it: the
/// module's operations, and which result of the first is the first that is given back.
fn with_kernel(
    change: impl FnOnce(&mut PinnedCall, &mut Vec<u64>),
) -> Result<(Vec<Operation>, usize), EmitError> {
    let (n, q, u) = (256, 64, 113);
    let of = |element, shape: &[u64]| given(element, shape, vec![]);
    let (bf16, u32s, i32s) = (Element::Bf16, Element::U32, Element::I32);
    let inputs = [
        of(bf16, &[n, 1024]),
        of(bf16, &[n, 4]),
        of(bf16, &[n, 4]),
        of(Element::U16, &[q, 3, 1024]),
        of(u32s, &[u, 4, 128, 128]),
        of(bf16, &[1024, 4]),
        of(bf16, &[4]),
        of(bf16, &[4]),
        of(i32s, &[q]),
        of(i32s, &[q]),
        of(i32s, &[q]),
        of(i32s, &[q + 1]),
    ];
    let types = inputs.iter().map(|g| Type {
        element: g.element,
        shape: g.shape.clone(),
    });
    let types: Vec<Type> = types.collect();
    let out = Type {
        element: bf16,
        shape: vec![n, 512],
    };
    let mut call = PinnedCall {
        role: CallRole::RecurrentStep,
        generation: Generation::V5e,
        name: "recurrent_step".into(),
        text: String::new(),
        sha256: [0; 32],
        outputs: vec![types[3].clone(), types[4].clone(), out],
        inputs: types,
        constants: vec![("epsilon".into(), 1, 1_000_000)],
    };
    let mut delta = vec![2, 4, 128, 128, 1, 1_000_000, 0];
    change(&mut call, &mut delta);
    let mut b = builder(1, &inputs);
    let v = |i: u32| Val(i);
    let step = Layer {
        conv: &[1024, 3, 0],
        delta: &delta,
        rows: v(0),
        weight: v(5),
        gates: [v(1), v(2), v(6), v(7)],
        kept: v(3),
        memory: v(4),
        runs: StateTables {
            starts: v(11),
            from: v(8),
            to: v(9),
            has: v(10),
        },
    };
    let calls = PinnedCalls::of(Generation::V5e, vec![call]);
    let (out, [kept, memory]) = layer(&mut b, &step, &calls)?;
    let outputs = vec![out, kept, memory];
    let first = outputs[1].0 as usize - inputs.len();
    let module = finish(b, outputs);
    Ok((module.steps.into_iter().map(|s| s.op).collect(), first))
}

#[test]
fn a_kernel_is_taken_where_its_types_and_its_epsilon_are_the_layers() {
    let taken = Ok((vec![Operation::Call { call: 0 }], 0));
    assert_eq!(with_kernel(|_, _| {}), taken);
    let missing = |r: Result<(Vec<Operation>, usize), EmitError>, why: &str| {
        let none = |w: &EmitError| matches!(w, EmitError::NoKernel { role: CallRole::RecurrentStep, inputs } if inputs.len() == 12);
        assert!(r.as_ref().is_err_and(none), "{why}: {r:?}");
    };
    missing(
        with_kernel(|c, _| c.inputs[8].shape[0] = 32),
        "fewer requests",
    );
    missing(
        with_kernel(|c, _| c.outputs[2].element = Element::F32),
        "another result",
    );
    missing(
        with_kernel(|c, _| c.role = CallRole::AttendPagedRead),
        "another kernel",
    );
    // The epsilon is the layer's own word and the kernel's constant: a quotient, whatever its
    // terms.
    assert_eq!(
        with_kernel(|c, _| c.constants[0] = ("epsilon".into(), 2, 2_000_000)),
        taken
    );
    let both = |c: &mut PinnedCall, words: &mut Vec<u64>| {
        (c.constants[0].2, words[5]) = (100_000, 100_000);
    };
    assert_eq!(with_kernel(both), taken);
    missing(
        with_kernel(|_, words| words[5] = 100_000),
        "the layer's epsilon is another",
    );
    missing(
        with_kernel(|c, _| c.constants[0].2 = 100_000),
        "the kernel's epsilon is another",
    );
    missing(with_kernel(|c, _| c.constants.clear()), "it says none");
    missing(
        with_kernel(|c, _| c.constants[0].0 = "eps".into()),
        "it says one of another name",
    );
    missing(
        with_kernel(|c, _| c.constants.push(("factor".into(), 2, 1))),
        "it says one more",
    );
}

#[test]
fn tables_and_words_that_do_not_fit_are_refused() {
    let z = SMALL;
    let of = |element, shape: &[u64]| given(element, shape, vec![]);
    let inputs = [
        of(Element::F32, &[4, 20]),
        of(Element::F32, &[4, 4]),
        of(Element::F32, &[4]),
        of(Element::U32, &[8, 4, 2, 3]),
        of(Element::I32, &[4]),
        of(Element::I32, &[3]),
        of(Element::U32, &[8, 4, 3, 2]),
        of(Element::I32, &[5]),
    ];
    let v = |i: u32| Val(i);
    let run = |words: &[u64], store: u32, table: u32| {
        let mut b = builder(1, &inputs);
        let gates = [v(1), v(1), v(2), v(2)];
        let runs = StateTables {
            starts: v(7),
            from: v(table),
            to: v(table),
            has: v(table),
        };
        gated_delta(&mut b, words, v(0), gates, v(store), runs).map(|_| ())
    };
    let words = z.delta(1);
    let but = |at: usize, word: u64| {
        let mut other = words.clone();
        other[at] = word;
        other
    };
    assert_eq!(run(&words, 3, 4), Ok(()));
    assert!(run(&words, 6, 4).is_err(), "a matrix by key, then value");
    assert!(run(&words, 3, 5).is_err(), "3 requests, and runs of 4");
    assert!(
        run(&but(0, 3), 3, 4).is_err(),
        "3 key heads for 4 value heads"
    );
    assert!(run(&but(6, 2), 3, 4).is_err(), "no such format");
    assert!(run(&words[..6], 3, 4).is_err(), "a word is missing");
}

#[test]
fn the_ends_of_a_store_refuse_what_does_not_fit() {
    let of = |element, shape: &[u64]| given(element, shape, vec![]);
    let inputs = [
        of(Element::U16, &[8, 3, 5]),
        of(Element::Bf16, &[8, 3, 5]),
        of(Element::I32, &[4]),
        of(Element::I32, &[4, 1]),
        of(Element::I64, &[4]),
        of(Element::U16, &[4, 3, 5]),
        of(Element::U16, &[3, 3, 5]),
        of(Element::Bf16, &[4, 3, 5]),
    ];
    let runs = |table: u32| {
        let table = Val(table);
        StateTables {
            starts: table,
            from: table,
            to: table,
            has: table,
        }
    };
    let take = |store: u32, table: u32| {
        taken(&mut builder(1, &inputs), Val(store), runs(table)).map(|_| ())
    };
    let store = |store: u32, table: u32, new: u32| {
        put(&mut builder(1, &inputs), Val(store), runs(table), Val(new)).map(|_| ())
    };
    assert_eq!((take(0, 2), store(0, 2, 5)), (Ok(()), Ok(())));
    assert!(take(1, 2).is_err() && store(1, 2, 7).is_err(), "floats");
    assert!(take(0, 3).is_err() && store(0, 3, 5).is_err(), "two sizes");
    assert!(take(0, 4).is_err() && store(0, 4, 5).is_err(), "64 bits");
    assert!(take(0, 99).is_err() && store(99, 2, 5).is_err(), "no value");
    assert!(store(0, 2, 6).is_err(), "3 states, and 4 requests");
    assert!(store(0, 2, 7).is_err(), "new states in floats");
    assert!(store(0, 2, 99).is_err(), "new states that are no value");
}
