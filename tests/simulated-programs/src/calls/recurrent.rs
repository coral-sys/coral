//! `recurrent_step`: a convolution over a request's last inputs and a gated memory, row after row
//! of each request.
//!
//! Operands, with `W = 2 K Dk + V Dv`: `qkv [R, W]`, the write gate `b [R, V]`, the forget gate
//! `a [R, V]`, the inputs that each request kept `[Q, T, W]` (the bits of `bf16`, the oldest
//! first), the memory `[U, V, Dv, Dk]` (the bits of `f32`), `conv_weight [W, T + 1]`, `a_log [V]`,
//! `dt_bias [V]`, and the i32 tables `from [Q]`, `to [Q]`, `has [Q]` and `starts [Q + 1]`. Results:
//! the kept inputs after the step, the memory, and `[R, V Dv]`.
//!
//! **Unit 0 of the memory belongs to nobody.** A live request that starts from it or leaves its
//! state there is refused, and so is one that reads a unit that another request writes: the old
//! memory may be gone by then. It gives 0 behind the live rows and requests, and changes no
//! unit but the live `to`.
use std::sync::Arc;

use coral_backend_compiled_driver::arrays::{ArrayType, Element};

use super::ChipValue;
use crate::numbers::{bits, real, round, ChipNumbers};

/// The sizes of a call.
struct Sizes {
    rows: usize,
    wide: usize,
    requests: usize,
    taps: usize,
    units: usize,
    values: usize,
    value_dim: usize,
    key_dim: usize,
    keys: usize,
}

impl Sizes {
    /// The numbers of one unit.
    fn unit(&self) -> usize {
        self.values * self.value_dim * self.key_dim
    }
}

/// The sizes, when all operands and results have the types of one call.
fn sizes(x: &[Arc<ChipValue>], results: &[ArrayType]) -> Option<Sizes> {
    let dims = |i: usize| -> Vec<usize> { x[i].of.dims.iter().map(|d| *d as usize).collect() };
    if x.len() != 12 {
        return None;
    }
    let ([rows, wide], [requests, taps, _], [units, values, value_dim, key_dim]) =
        (&dims(0)[..], &dims(3)[..], &dims(4)[..])
    else {
        return None;
    };
    let keys = wide
        .checked_sub(values * value_dim)?
        .checked_div(2 * key_dim)?;
    let s = Sizes {
        rows: *rows,
        wide: *wide,
        requests: *requests,
        taps: *taps,
        units: *units,
        values: *values,
        value_dim: *value_dim,
        key_dim: *key_dim,
        keys,
    };
    let whole =
        keys > 0 && values.is_multiple_of(keys) && 2 * keys * key_dim + values * value_dim == *wide;
    let wanted = [
        vec![s.rows, s.wide],
        vec![s.rows, s.values],
        vec![s.rows, s.values],
        vec![s.requests, s.taps, s.wide],
        vec![s.units, s.values, s.value_dim, s.key_dim],
        vec![s.wide, s.taps + 1],
        vec![s.values],
        vec![s.values],
        vec![s.requests],
        vec![s.requests],
        vec![s.requests],
        vec![s.requests + 1],
    ];
    let shapes = (0..12).all(|i| dims(i) == wanted[i]);
    let reals = [0, 1, 2, 5, 6, 7];
    let reals = reals
        .iter()
        .all(|i| matches!(x[*i].numbers, ChipNumbers::Real(_)));
    let tables = (8..12).all(|i| x[i].of.element == Element::I32);
    let stores = x[3].of.element == Element::U16 && x[4].of.element == Element::U32;
    let gives = matches!(results, [kept, memory, out] if *kept == x[3].of && *memory == x[4].of
        && out.element == x[0].of.element && out.dims == [s.rows as u64, (s.values * s.value_dim) as u64]);
    (whole && shapes && reals && tables && stores && gives).then_some(s)
}

/// A live request: its rows, and the units that it starts from and leaves its state in. `from` is
/// `None` for one without a state.
struct Run {
    request: usize,
    rows: std::ops::Range<usize>,
    from: Option<usize>,
    to: usize,
}

/// The live requests, each with units that its contract lets it have.
fn runs(
    s: &Sizes,
    from: &ChipValue,
    to: &ChipValue,
    has: &ChipValue,
    starts: &ChipValue,
) -> Result<Vec<Run>, String> {
    let mut out: Vec<Run> = vec![];
    let mut named = vec![];
    let mut before = 0;
    for r in 0..s.requests {
        let (first, end) = (starts.whole(r), starts.whole(r + 1));
        if first != before || end < first || end > s.rows as i64 {
            return Err(format!("the rows of request {r} are {first} .. {end}"));
        }
        before = end;
        if first == end {
            continue;
        }
        let unit = |table: &ChipValue, does: &str| match usize::try_from(table.whole(r)) {
            Ok(0) => Err(format!(
                "live request {r} {does} unit 0, which belongs to nobody"
            )),
            Ok(u) if u < s.units => Ok(u),
            _ => Err(format!(
                "live request {r} {does} a unit that the store lacks"
            )),
        };
        let (old, new) = (unit(from, "starts from")?, unit(to, "leaves its state in")?);
        let state = match has.whole(r) {
            0 => None,
            1 => Some(old),
            other => return Err(format!("request {r} has {other} states")),
        };
        named.push(old);
        out.push(Run {
            request: r,
            rows: first as usize..end as usize,
            from: state,
            to: new,
        });
    }
    for (i, run) in out.iter().enumerate() {
        for (j, other) in out.iter().enumerate() {
            if i != j && (run.to == other.to || run.to == named[j]) {
                return Err(format!(
                    "request {} writes unit {}, which request {} names too",
                    run.request, run.to, other.request
                ));
            }
        }
    }
    Ok(out)
}

fn reals(x: &ChipValue) -> Vec<f64> {
    match &x.numbers {
        ChipNumbers::Real(n) => n.iter().map(|x| f64::from(*x)).collect(),
        ChipNumbers::Whole(_) => vec![],
    }
}

fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `x` over its length, where 1e-6 stands under the root.
fn unit_length(x: &[f64]) -> Vec<f64> {
    let long = (x.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
    x.iter().map(|x| x / long).collect()
}

fn product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// What the rows do not change: the weights of the layer.
struct Weights {
    conv: Vec<f64>,
    a_log: Vec<f64>,
    dt_bias: Vec<f64>,
}

/// One row: `state` becomes the memory after it, and what the row reads comes back. `inputs` are
/// the kept ones and its own, `gates` its write and forget gates.
fn row(
    s: &Sizes,
    w: &Weights,
    inputs: &[&[f64]],
    gates: (&[f64], &[f64]),
    state: &mut [f64],
) -> Vec<f64> {
    let taps = s.taps + 1;
    let mixed: Vec<f64> = (0..s.wide)
        .map(|i| (0..taps).map(|t| inputs[t][i] * w.conv[i * taps + t]).sum())
        .map(|y: f64| y * logistic(y))
        .collect();
    let mut out = vec![];
    for v in 0..s.values {
        let head = v * s.keys / s.values;
        let part = |first: usize, wide: usize| &mixed[first..first + wide];
        let query = unit_length(part(head * s.key_dim, s.key_dim));
        let key = unit_length(part((s.keys + head) * s.key_dim, s.key_dim));
        let value = part(2 * s.keys * s.key_dim + v * s.value_dim, s.value_dim);
        let decay = (-w.a_log[v].exp() * (gates.1[v] + w.dt_bias[v]).exp().ln_1p()).exp();
        let writes = logistic(gates.0[v]);
        let own = s.value_dim * s.key_dim;
        for (line, value) in state[v * own..(v + 1) * own]
            .chunks_exact_mut(s.key_dim)
            .zip(value)
        {
            line.iter_mut().for_each(|x| *x *= decay);
            let off = writes * (value - product(line, &key));
            line.iter_mut().zip(&key).for_each(|(x, k)| *x += off * k);
            out.push(product(line, &query) / (s.key_dim as f64).sqrt());
        }
    }
    out
}

/// The step of every request.
pub fn recurrent_step(
    x: &[Arc<ChipValue>],
    results: &[ArrayType],
) -> Result<Vec<ChipValue>, String> {
    let s = sizes(x, results).ok_or("its operands do not have the shapes of a recurrent step")?;
    let [qkv, b, a, kept, memory, conv, a_log, dt_bias, from, to, has, starts] = x else {
        return Err("it takes 12 operands".into());
    };
    let live = runs(&s, from, to, has, starts)?;
    let (rows, gate_b, gate_a) = (reals(qkv), reals(b), reals(a));
    let weights = Weights {
        conv: reals(conv),
        a_log: reals(a_log),
        dt_bias: reals(dt_bias),
    };
    let marked = |v: &ChipValue, at: std::ops::Range<usize>| at.into_iter().any(|i| v.is_marked(i));
    let all = |v: &ChipValue| v.marks.is_some();
    let weights_open = all(conv) || all(a_log) || all(dt_bias);
    let wide_out = s.values * s.value_dim;
    let mut out = vec![0f32; s.rows * wide_out];
    let mut out_marks = vec![false; out.len()];
    let mut kept_new = vec![0i64; s.requests * s.taps * s.wide];
    let mut kept_marks = vec![false; kept_new.len()];
    let mut made = ChipValue::clone(memory);
    let mut made_marks: Vec<bool> = made
        .marks
        .take()
        .unwrap_or_else(|| vec![false; s.units * s.unit()]);
    for run in &live {
        // The inputs before the row, the oldest first, as bits, each with its mark.
        let mut held: Vec<(Vec<i64>, bool)> = (0..s.taps)
            .map(|t| {
                let first = (run.request * s.taps + t) * s.wide;
                let at = first..first + s.wide;
                match run.from {
                    Some(_) => (
                        at.clone().map(|i| kept.whole(i)).collect(),
                        marked(kept, at),
                    ),
                    None => (vec![0; s.wide], false),
                }
            })
            .collect();
        let unit = |u: usize| u * s.unit()..(u + 1) * s.unit();
        let mut state = match run.from {
            Some(u) => unit(u)
                .map(|i| f64::from(real(memory.whole(i) as u32, Element::F32)))
                .collect(),
            None => vec![0.0; s.unit()],
        };
        let mut open = weights_open || run.from.is_some_and(|u| marked(memory, unit(u)));
        for t in run.rows.clone() {
            let own = t * s.wide..(t + 1) * s.wide;
            let gates = t * s.values..(t + 1) * s.values;
            let as_bits = |x: &f64| i64::from(bits(round(*x, Element::Bf16), Element::Bf16));
            held.push((
                rows[own.clone()].iter().map(as_bits).collect(),
                marked(qkv, own.clone()),
            ));
            open |=
                held.iter().any(|h| h.1) || marked(b, gates.clone()) || marked(a, gates.clone());
            let number = |b: &i64| f64::from(real(*b as u32, Element::Bf16));
            let mut inputs: Vec<Vec<f64>> = held
                .iter()
                .map(|h| h.0.iter().map(number).collect())
                .collect();
            if let Some(last) = inputs.last_mut() {
                last.copy_from_slice(&rows[own]);
            }
            let inputs: Vec<&[f64]> = inputs.iter().map(Vec::as_slice).collect();
            let read = row(
                &s,
                &weights,
                &inputs,
                (&gate_b[gates.clone()], &gate_a[gates]),
                &mut state,
            );
            for (i, x) in read.iter().enumerate() {
                out[t * wide_out + i] = round(*x, results[2].element);
                out_marks[t * wide_out + i] = open;
            }
            held.remove(0);
        }
        for (t, (bits, mark)) in held.iter().enumerate() {
            let first = (run.request * s.taps + t) * s.wide;
            kept_new[first..first + s.wide].copy_from_slice(bits);
            kept_marks[first..first + s.wide].fill(*mark);
        }
        if let ChipNumbers::Whole(n) = &mut made.numbers {
            for (to, x) in n[unit(run.to)].iter_mut().zip(&state) {
                *to = i64::from(round(*x, Element::F32).to_bits());
            }
        }
        made_marks[unit(run.to)].fill(open);
    }
    let nobodys = made.nobodys;
    Ok(vec![
        ChipValue::new(kept.of.clone(), ChipNumbers::Whole(kept_new)).marked(Some(kept_marks)),
        made.marked(Some(made_marks)).nobodys(nobodys),
        ChipValue::new(results[2].clone(), ChipNumbers::Real(out)).marked(Some(out_marks)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(element: Element, dims: &[u64]) -> ArrayType {
        let dims = dims.to_vec();
        ArrayType { element, dims }
    }

    fn reals_of(dims: &[u64], n: &[f32]) -> Arc<ChipValue> {
        let t = of(Element::F32, dims);
        Arc::new(ChipValue::new(t, ChipNumbers::Real(n.to_vec())))
    }

    fn whole_of(element: Element, dims: &[u64], n: &[i64]) -> Arc<ChipValue> {
        let t = of(element, dims);
        Arc::new(ChipValue::new(t, ChipNumbers::Whole(n.to_vec())))
    }

    /// One head of one key and one value number, one kept input, three units. Request 0 has two
    /// rows and a state in unit 1, request 1 has one row and none. A row is padding. The
    /// convolution takes the row before alone, so row 0 mixes what was kept, and the write gate is
    /// open (its logistic is 1).
    fn step(from: [i64; 3], to: [i64; 3], has: [i64; 3]) -> (Vec<Arc<ChipValue>>, Vec<ArrayType>) {
        let bits_of = |x: f32| i64::from(bits(x, Element::Bf16));
        let state = |x: f32| i64::from(x.to_bits());
        let i32s = |n: &[i64]| whole_of(Element::I32, &[n.len() as u64], n);
        let memory = whole_of(
            Element::U32,
            &[4, 1, 1, 1],
            &[state(9.0), state(2.0), state(5.0), state(7.0)],
        );
        let x = vec![
            reals_of(
                &[4, 3],
                &[1.0, 1.0, 3.0, 8.0, 8.0, 8.0, 1.0, 1.0, 1.0, 6.0, 6.0, 6.0],
            ),
            reals_of(&[4, 1], &[100.0; 4]),
            reals_of(&[4, 1], &[-1000.0; 4]),
            whole_of(
                Element::U16,
                &[3, 1, 3],
                &[30.0, 30.0, 4.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5].map(bits_of),
            ),
            Arc::new(ChipValue::clone(&memory).store()),
            reals_of(&[3, 2], &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]),
            reals_of(&[1], &[0.0]),
            reals_of(&[1], &[0.0]),
            i32s(&from),
            i32s(&to),
            i32s(&has),
            i32s(&[0, 2, 3, 3]),
        ];
        let to = vec![x[3].of.clone(), x[4].of.clone(), of(Element::F32, &[4, 1])];
        (x, to)
    }

    fn numbers(v: &ChipValue) -> Vec<f32> {
        match &v.numbers {
            ChipNumbers::Real(x) => x.clone(),
            ChipNumbers::Whole(x) if v.of.element == Element::U16 => {
                x.iter().map(|b| real(*b as u32, Element::Bf16)).collect()
            }
            ChipNumbers::Whole(x) => x.iter().map(|b| f32::from_bits(*b as u32)).collect(),
        }
    }

    #[test]
    fn a_row_writes_its_value_under_its_key_and_reads_it_back() {
        let (x, to) = step([1, 3, 0], [2, 3, 0], [1, 0, 0]);
        let made = recurrent_step(&x, &to).expect("runs");
        assert_eq!(
            numbers(&made[0]),
            [8.0, 8.0, 8.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            "the last input of each live request"
        );
        // A key and a query of one number are 1 after they are brought to length 1, so an open gate
        // stores the mixed value whole: x times its logistic. Row 1 mixes row 0.
        let silu = |x: f32| x / (1.0 + (-x).exp());
        let near = |got: f32, want: f32| {
            assert!(
                (got - want).abs() < 2e-5 * want.abs().max(1.0),
                "{got}, not {want}"
            )
        };
        let out = numbers(&made[2]);
        near(out[0], silu(4.0));
        // Row 0's key was 1 and its length 0.7311, so 1e-6 under the root shows in the sixth digit.
        near(out[1], silu(3.0));
        assert_eq!(
            out[2..],
            [0.0, 0.0],
            "a request without a state starts from zeros, and padding gives 0"
        );
        let memory = numbers(&made[1]);
        assert_eq!(
            (memory[0], memory[1]),
            (9.0, 2.0),
            "nobody writes units 0 and 1"
        );
        near(memory[2], silu(3.0));
        assert_eq!(memory[3], 0.0);
        assert_eq!(made[1].first_marked(), None);
        assert_eq!((&made[0].marks, &made[2].marks), (&None, &None));
    }

    #[test]
    fn unit_0_and_a_unit_of_another_request_are_refused_by_name() {
        let cases = [
            (
                [0, 3, 0],
                [2, 3, 0],
                "live request 0 starts from unit 0, which belongs to nobody",
            ),
            (
                [1, 0, 0],
                [2, 3, 0],
                "live request 1 starts from unit 0, which belongs to nobody",
            ),
            (
                [1, 3, 0],
                [0, 3, 0],
                "live request 0 leaves its state in unit 0, which belongs to nobody",
            ),
            (
                [1, 3, 0],
                [2, 9, 0],
                "live request 1 leaves its state in a unit that the store lacks",
            ),
            (
                [1, 3, 0],
                [2, 2, 0],
                "request 0 writes unit 2, which request 1 names too",
            ),
            (
                [1, 2, 0],
                [2, 3, 0],
                "request 0 writes unit 2, which request 1 names too",
            ),
        ];
        for (from, to, why) in cases {
            let (x, results) = step(from, to, [1, 1, 0]);
            assert_eq!(recurrent_step(&x, &results), Err(why.to_string()));
        }
        let (x, results) = step([1, 3, 0], [1, 3, 0], [1, 2, 0]);
        assert!(recurrent_step(&x, &results).is_err_and(|e| e.contains("has 2 states")));
        assert!(recurrent_step(&x[..11], &results).is_err());
        assert!(recurrent_step(&x, &results[..2]).is_err());
    }

    /// A mark on a request's row, its kept input or its unit goes to that request's results from
    /// there on, and to no other request.
    #[test]
    fn a_mark_stays_with_its_request() {
        for (operand, at, out, unit) in [
            (0, 0, [true, true], true),
            (0, 3, [false, true], true),
            (3, 1, [true, true], true),
            (4, 1, [true, true], true),
        ] {
            let (mut x, to) = step([1, 3, 0], [2, 3, 0], [1, 0, 0]);
            let own = ChipValue::clone(&x[operand]);
            let mut marks = vec![false; own.numbers.len()];
            marks[at] = true;
            x[operand] = Arc::new(own.marked(Some(marks)));
            let made = recurrent_step(&x, &to).expect("runs");
            let of_out: Vec<bool> = (0..4).map(|i| made[2].is_marked(i)).collect();
            assert_eq!(of_out, [out[0], out[1], false, false], "operand {operand}");
            assert_eq!((made[1].is_marked(2), made[1].is_marked(3)), (unit, false));
        }
    }
}
