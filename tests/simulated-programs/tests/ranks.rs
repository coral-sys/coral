//! **What a step over eight ranks asks of the chips, each form alone**: a program written by hand,
//! run through the device on eight chips, against the same layer worked out in plain numbers on no
//! chip at all. The sizes are those of a small Qwen3.6. Beside each stands what goes wrong when one
//! chip does or gets something else.
mod common;

use std::time::Duration;

use common::{bytes, compiled, list, module, numbers, of, plain, written};
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, Element, ProgramArgument, Waited,
};
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_backend_compiled_driver::refusal::ExecuteError;
use coral_simulated_programs::driver::{Opening, SameOnAll, Simulated};
use coral_simulated_programs::numbers::{bits, decode, encode, real};
use coral_simulated_programs::value::ChipValue;

const CHIPS: usize = 8;
const F32: Element = Element::F32;
const I32: Element = Element::I32;

/// Small numbers that every format here has exactly, of both signs, other ones for each seed, and
/// no row like the next one.
fn small(seed: usize, n: usize) -> Vec<f64> {
    let one = |i: usize| {
        let mut x = (i as u64 + 1) * 2_654_435_761 + seed as u64 * 40_503 * 65_537;
        x = (x ^ (x >> 15)).wrapping_mul(2_246_822_519);
        x ^= x >> 13;
        (x % 31) as f64 / 16.0 - 0.9375
    };
    (0..n).map(one).collect()
}

/// A program under construction: its values with their types.
struct Text {
    names: Vec<(String, ArrayType)>,
    body: String,
    functions: String,
}

impl Text {
    fn new(inputs: &[ArrayType]) -> Self {
        let named = inputs.iter().enumerate();
        Text {
            names: named
                .map(|(i, t)| (format!("%arg{i}"), t.clone()))
                .collect(),
            body: String::new(),
            functions: String::new(),
        }
    }

    /// One operation; `with` is its attributes and its region. Gives the first of its results.
    fn all(&mut self, name: &str, with: &str, from: &[usize], to: &[ArrayType]) -> usize {
        let first = self.names.len();
        let types = list(from.iter().map(|v| written(&self.names[*v].1)));
        let operands = list(from.iter().map(|v| self.names[*v].0.clone()));
        let results = list(to.iter().map(written));
        let (left, results) = match to.len() {
            1 => (format!("%v{first}"), results),
            n => (format!("%v{first}:{n}"), format!("({results})")),
        };
        self.body +=
            &format!("  {left} = \"{name}\"({operands}) {with} : ({types}) -> {results}\n");
        for (k, t) in to.iter().enumerate() {
            let own = if to.len() == 1 {
                String::new()
            } else {
                format!("#{k}")
            };
            self.names.push((format!("%v{first}{own}"), t.clone()));
        }
        first
    }

    fn op(&mut self, name: &str, with: &str, from: &[usize], to: ArrayType) -> usize {
        self.all(&format!("stablehlo.{name}"), with, from, &[to])
    }

    fn ty(&self, v: usize) -> ArrayType {
        self.names[v].1.clone()
    }

    /// The same shape, by `name` of these values.
    fn each(&mut self, name: &str, from: &[usize]) -> usize {
        let t = self.ty(from[0]);
        self.op(name, "", from, t)
    }

    fn constant(&mut self, x: &str, t: ArrayType) -> usize {
        let with = format!("<{{value = dense<{x}> : {}}}>", written(&t));
        self.op("constant", &with, &[], t)
    }

    /// `x` repeated to `shape`; its dimension `i` is dimension `dims[i]` there.
    fn broadcast(&mut self, x: usize, shape: &[u64], dims: &str) -> usize {
        let dims = if dims.is_empty() {
            "array<i64>".into()
        } else {
            format!("array<i64: {dims}>")
        };
        let t = of(self.ty(x).element, shape);
        self.op(
            "broadcast_in_dim",
            &format!("<{{broadcast_dimensions = {dims}}}>"),
            &[x],
            t,
        )
    }

    /// Sums over `dims`, or the largest number.
    fn fold(&mut self, by: &str, x: usize, dims: &str, to: &[u64]) -> usize {
        let start = if by == "add" { "0.0e0" } else { "0xFF800000" };
        let start = self.constant(start, of(F32, &[]));
        let with = format!("<{{dimensions = array<i64: {dims}>}}> {}", folds(by));
        self.op("reduce", &with, &[x, start], of(F32, to))
    }

    fn dot(&mut self, a: usize, b: usize, dims: [&str; 4], to: &[u64]) -> usize {
        let [b0, b1, c0, c1] = dims;
        let with = format!("<{{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [{b0}], rhs_batching_dimensions = [{b1}], lhs_contracting_dimensions = [{c0}], rhs_contracting_dimensions = [{c1}]>}}>");
        self.op("dot_general", &with, &[a, b], of(F32, to))
    }

    /// A pinned kernel, whose body nobody reads here.
    fn call(&mut self, name: &str, from: &[usize], to: &[ArrayType]) -> usize {
        let named = from.iter().enumerate();
        let named = list(named.map(|(i, v)| format!("%a{i}: {}", written(&self.names[*v].1))));
        let results = list(to.iter().map(written));
        let gives = if to.len() == 1 {
            results
        } else {
            format!("({results})")
        };
        if !self.functions.contains(&format!("@{name}(")) {
            self.functions += &format!("func.func private @{name}({named}) -> {gives} {{\n}}\n");
        }
        self.all("func.call", &format!("<{{callee = @{name}}}>"), from, to)
    }

    fn done(self, into: &[Option<usize>], outputs: &[usize]) -> String {
        let inputs: Vec<_> = self
            .names
            .iter()
            .zip(into)
            .map(|(n, i)| (n.1.clone(), *i))
            .collect();
        let outputs: Vec<_> = outputs
            .iter()
            .map(|v| (self.names[*v].0.as_str(), self.ty(*v)))
            .collect();
        module(
            CHIPS,
            &inputs,
            self.body.trim_end(),
            &outputs,
            &self.functions,
        )
    }
}

fn folds(by: &str) -> String {
    let t = "tensor<f32>";
    format!("({{\n  ^bb0(%a: {t}, %b: {t}):\n    %c = \"stablehlo.{by}\"(%a, %b) : ({t}, {t}) -> {t}\n    \"stablehlo.return\"(%c) : ({t}) -> ()\n  }})")
}

/// Every chip, in one group.
fn group() -> String {
    let all = list((0..CHIPS).map(|c| c.to_string()));
    format!("replica_groups = dense<[[{all}]]> : tensor<1x{CHIPS}xi64>")
}

/// `gather` of whole entries, and `scatter` of them, for entries of two dimensions.
const TAKE: &str = "<{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3, 32>, indices_are_sorted = false}>";
const PUT: &str = "<{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({\n  ^bb0(%a: tensor<ui16>, %b: tensor<ui16>):\n    \"stablehlo.return\"(%b) : (tensor<ui16>) -> ()\n  })";

/// The numbers of one array on each chip.
type OnChips = Vec<Vec<f64>>;

/// The same on every chip.
fn on_all(x: &[f64]) -> OnChips {
    vec![x.to_vec(); CHIPS]
}

/// Runs `text` once through the device: input `i` is `inputs[i]`. Gives each output on each chip.
fn run(text: &str, stores: Vec<ArrayType>, inputs: &[OnChips]) -> Result<Vec<OnChips>, String> {
    run_with(text, stores, vec![], inputs)
}

/// The same, where the results `same_on_all` have to be the same bytes on every chip.
fn run_with(
    text: &str,
    stores: Vec<ArrayType>,
    same_on_all: Vec<usize>,
    inputs: &[OnChips],
) -> Result<Vec<OnChips>, String> {
    let limit = Duration::from_secs(5);
    let program = compiled(text);
    let same = SameOnAll {
        program: program.sha256,
        results: same_on_all,
    };
    let opening = Opening {
        stores,
        same_on_all: vec![same],
        ..Opening::chips(CHIPS)
    };
    let (mut device, _) = Simulated::open(opening).map_err(|e| e.message())?;
    let takes = program.signature.inputs.clone();
    let gives = program.signature.outputs.clone();
    let program = device.load(&program).map_err(|e| e.message())?;
    let mut lists = vec![];
    for chip in 0..CHIPS {
        let mut own = vec![];
        for (takes, x) in takes.iter().zip(inputs) {
            let sent = device.to_device(chip, bytes(&takes.of, &x[chip]), &takes.of);
            let (array, there) = sent.map_err(|e| e.why().message())?;
            assert_eq!(device.wait(&there, limit), Ok(Waited::Done));
            own.push((takes.donated, array));
        }
        lists.push(own);
    }
    // The lent ones outlive the call.
    let mut lent = vec![];
    let mut given = vec![];
    for own in lists {
        let (mut kept, mut order) = (vec![], vec![]);
        for (donated, a) in own {
            if donated {
                order.push(Some(a));
            } else {
                order.push(None);
                kept.push(a);
            }
        }
        lent.push(kept);
        given.push(order);
    }
    let arguments = given.into_iter().zip(&lent).map(|(order, kept)| {
        let mut kept = kept.iter();
        let each = order.into_iter().map(|a| match a {
            Some(a) => ProgramArgument::Donated(a),
            None => ProgramArgument::Borrowed(kept.next().expect("a lent one")),
        });
        ChipArguments {
            arguments: each.collect(),
        }
    });
    let done = match device.execute(&program, arguments.collect()) {
        Ok(done) => done,
        Err(ExecuteError::Refused { why, .. } | ExecuteError::Uncertain(why)) => {
            return Err(why.message())
        }
    };
    assert_eq!(
        device.wait(&done.done, limit).map_err(|e| e.message())?,
        Waited::Done
    );
    let mut out = vec![];
    for (k, t) in gives.iter().enumerate() {
        let mut on_chips = vec![];
        for own in &done.outputs {
            let (reading, event) = device.read(&own.arrays[k]).map_err(|e| e.why().message())?;
            assert_eq!(device.wait(&event, limit), Ok(Waited::Done));
            let read = device.bytes(reading).map_err(|e| e.message())?;
            let x = decode(&read, t.element).expect("numbers");
            on_chips.push(plain(&ChipValue::new(t.clone(), x)));
        }
        out.push(on_chips);
    }
    Ok(out)
}

/// The furthest that two lists lie apart.
fn apart(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let far = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    far.fold(0.0, |most, x| {
        if x.is_nan() {
            f64::INFINITY
        } else {
            most.max(x)
        }
    })
}

fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The bits of numbers, and back.
fn as_bits(x: &[f64], e: Element) -> Vec<f64> {
    x.iter().map(|x| f64::from(bits(*x as f32, e))).collect()
}

fn from_bits(x: &[f64], e: Element) -> Vec<f64> {
    x.iter().map(|b| f64::from(real(*b as u32, e))).collect()
}

/// The error that rounding to f32 at the ends of a kernel may leave here.
const NEAR: f64 = 1e-5;

// ---- 1. A recurrent layer in eight sections ----

/// 16 key heads of 3 and 32 value heads of 5, so 2 and 4 a chip; 3 kept inputs, 6 rows of which 5
/// live, 3 requests of which 2 live, 5 units.
const KEYS: usize = 16;
const VALUES: usize = 32;
const KEY: usize = 3;
const VALUE: usize = 5;
const WIDE: usize = 2 * KEYS * KEY + VALUES * VALUE;
const UNITS: usize = 5;
const STATE: usize = VALUES * VALUE * KEY;
const STARTS: [usize; 4] = [0, 3, 5, 5];
/// Request 0 goes on from unit 3 and leaves its state in unit 1; request 1 begins, in unit 4.
const FROM: [f64; 3] = [3.0, 4.0, 0.0];
const TO: [f64; 3] = [1.0, 4.0, 0.0];

/// A whole layer's numbers, as no chip has them.
struct Layer {
    rows: Vec<f64>,
    write: Vec<f64>,
    forget: Vec<f64>,
    kept: Vec<f64>,
    memory: Vec<f64>,
    conv: Vec<f64>,
    rate: Vec<f64>,
    bias: Vec<f64>,
}

fn layer() -> Layer {
    Layer {
        rows: small(1, 6 * WIDE),
        write: small(2, 6 * VALUES),
        forget: small(3, 6 * VALUES),
        kept: small(4, UNITS * 3 * WIDE),
        memory: small(5, UNITS * STATE),
        conv: small(6, WIDE * 4),
        rate: small(7, VALUES),
        bias: small(8, VALUES),
    }
}

/// The layer worked out as one: what each live row reads, and of each live request the last inputs
/// and the memory. `x[state][value head][value][key]`.
fn recurrent(l: &Layer) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let (mut out, mut last, mut memories) = (vec![0.0; 6 * VALUES * VALUE], vec![], vec![]);
    for r in 0..2 {
        let unit = FROM[r] as usize;
        let (mut held, mut m) = if r == 0 {
            let held = l.kept[unit * 3 * WIDE..(unit + 1) * 3 * WIDE].to_vec();
            (held, l.memory[unit * STATE..(unit + 1) * STATE].to_vec())
        } else {
            (vec![0.0; 3 * WIDE], vec![0.0; STATE])
        };
        for t in STARTS[r]..STARTS[r + 1] {
            held.extend(&l.rows[t * WIDE..(t + 1) * WIDE]);
            let mixed: Vec<f64> = (0..WIDE)
                .map(|c| {
                    (0..4)
                        .map(|k| held[k * WIDE + c] * l.conv[c * 4 + k])
                        .sum::<f64>()
                })
                .map(|y| y * logistic(y))
                .collect();
            for h in 0..VALUES {
                let unit_long = |from: usize| -> Vec<f64> {
                    let x = &mixed[from..from + KEY];
                    let long = (x.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
                    x.iter().map(|x| x / long).collect()
                };
                let (q, k) = (unit_long(h / 2 * KEY), unit_long((KEYS + h / 2) * KEY));
                let gate = l.forget[t * VALUES + h] + l.bias[h];
                let decay = (-l.rate[h].exp() * (1.0 + gate.exp()).ln()).exp();
                for v in 0..VALUE {
                    let line = &mut m[(h * VALUE + v) * KEY..(h * VALUE + v + 1) * KEY];
                    line.iter_mut().for_each(|x| *x *= decay);
                    let had: f64 = line.iter().zip(&k).map(|(x, k)| x * k).sum();
                    let new = mixed[2 * KEYS * KEY + h * VALUE + v];
                    let off = logistic(l.write[t * VALUES + h]) * (new - had);
                    line.iter_mut().zip(&k).for_each(|(x, k)| *x += off * k);
                    let read: f64 = line.iter().zip(&q).map(|(x, q)| x * q).sum();
                    out[t * VALUES * VALUE + h * VALUE + v] = read / (KEY as f64).sqrt();
                }
            }
            held.drain(..WIDE);
        }
        last.push(held);
        memories.push(m);
    }
    (out, last, memories)
}

/// What a chip has of a unit: numbers of the memory, and of the kept inputs. How many channels and
/// value heads it has.
const OWN: usize = STATE / CHIPS;
const HELD: usize = 3 * CHANNELS;
const CHANNELS: usize = WIDE / CHIPS;
const HEADS_OWN: usize = VALUES / CHIPS;

/// The channels of chip `c`: its two key heads' queries and keys, and its four value heads.
fn channels(c: usize) -> Vec<usize> {
    let (keys, values) = (KEYS / CHIPS * KEY, HEADS_OWN * VALUE);
    let [q, k, v] = [c * keys, KEYS * KEY + c * keys, 2 * KEYS * KEY + c * values];
    (q..q + keys)
        .chain(k..k + keys)
        .chain(v..v + values)
        .collect()
}

/// The value heads of chip `c`, and the numbers of a unit's memory that it has.
fn heads_of(c: usize) -> Vec<usize> {
    (c * HEADS_OWN..(c + 1) * HEADS_OWN).collect()
}

fn state_of(c: usize) -> Vec<usize> {
    (c * OWN..(c + 1) * OWN).collect()
}

/// Of rows of `wide` numbers the ones at `own`.
fn columns(x: &[f64], wide: usize, own: &[usize]) -> Vec<f64> {
    x.chunks(wide)
        .flat_map(|row| own.iter().map(|i| row[*i]).collect::<Vec<_>>())
        .collect()
}

/// A chip's text: its part of the kept inputs is taken out of its store, the step runs, and both
/// stores go back in place.
fn recurrent_text() -> (String, Vec<ArrayType>) {
    let store = of(Element::U16, &[UNITS as u64, 3, 32]);
    let memory = of(Element::U32, &[UNITS as u64, 4, 5, 3]);
    let inputs = [
        of(F32, &[6, 32]),
        of(F32, &[6, 4]),
        of(F32, &[6, 4]),
        store.clone(),
        memory.clone(),
        of(F32, &[32, 4]),
        of(F32, &[4]),
        of(F32, &[4]),
        of(I32, &[3]),
        of(I32, &[3]),
        of(I32, &[3]),
        of(I32, &[4]),
    ];
    let mut t = Text::new(&inputs);
    let kept = of(Element::U16, &[3, 3, 32]);
    let own = t.op("gather", TAKE, &[3, 8], kept.clone());
    let gives = [kept, memory.clone(), of(F32, &[6, 20])];
    let made = t.call(
        "recurrent_step_r6_q3_u5_k2_v4",
        &[0, 1, 2, own, 4, 5, 6, 7, 8, 9, 10, 11],
        &gives,
    );
    let back = t.op("scatter", PUT, &[3, 9, made], store.clone());
    let mut into = [None; 12];
    (into[3], into[4]) = (Some(0), Some(1));
    (
        t.done(&into, &[back, made + 1, made + 2]),
        vec![store, memory],
    )
}

/// Every chip's own arrays of the layer.
fn recurrent_inputs(l: &Layer) -> Vec<OnChips> {
    let each = |f: &dyn Fn(usize) -> Vec<f64>| -> OnChips { (0..CHIPS).map(f).collect() };
    vec![
        each(&|c| columns(&l.rows, WIDE, &channels(c))),
        each(&|c| columns(&l.write, VALUES, &heads_of(c))),
        each(&|c| columns(&l.forget, VALUES, &heads_of(c))),
        each(&|c| as_bits(&columns(&l.kept, WIDE, &channels(c)), Element::Bf16)),
        each(&|c| as_bits(&columns(&l.memory, STATE, &state_of(c)), F32)),
        each(&|c| {
            channels(c)
                .iter()
                .flat_map(|i| l.conv[i * 4..i * 4 + 4].to_vec())
                .collect()
        }),
        each(&|c| columns(&l.rate, VALUES, &heads_of(c))),
        each(&|c| columns(&l.bias, VALUES, &heads_of(c))),
        on_all(&FROM),
        on_all(&TO),
        on_all(&[1.0, 0.0, 0.0]),
        on_all(&STARTS.map(|s| s as f64)),
    ]
}

/// How far each chip's results lie from its section of the whole layer: what the rows read, and the
/// memory of the two live units. The kept inputs have to be the same bits.
fn recurrent_off(l: &Layer, made: &[OnChips]) -> Vec<f64> {
    let (out, last, memories) = recurrent(l);
    let one = |c: usize| {
        let read: Vec<usize> = (c * HEADS_OWN * VALUE..(c + 1) * HEADS_OWN * VALUE).collect();
        let mut off = apart(&made[2][c], &columns(&out, VALUES * VALUE, &read));
        for r in 0..2 {
            let unit = TO[r] as usize;
            let memory = from_bits(&made[1][c][unit * OWN..(unit + 1) * OWN], F32);
            off = off.max(apart(&memory, &columns(&memories[r], STATE, &state_of(c))));
            let kept = as_bits(&columns(&last[r], WIDE, &channels(c)), Element::Bf16);
            if made[0][c][unit * HELD..(unit + 1) * HELD] != kept {
                off = f64::INFINITY;
            }
        }
        off
    };
    (0..CHIPS).map(one).collect()
}

#[test]
fn eight_sections_of_a_recurrent_layer_are_the_whole_one() {
    let l = layer();
    let (text, stores) = recurrent_text();
    let inputs = recurrent_inputs(&l);
    let made = run(&text, stores.clone(), &inputs).expect("runs");
    let off = recurrent_off(&l, &made);
    assert!(off.iter().all(|x| *x < NEAR), "{off:?}");
    // The units that no live request writes keep every bit.
    for (k, wide) in [(0, HELD), (1, OWN)] {
        for c in 0..CHIPS {
            for unit in [2, 3] {
                let at = unit * wide..(unit + 1) * wide;
                assert_eq!(
                    made[k][c][at.clone()],
                    inputs[k + 3][c][at],
                    "chip {c}, unit {unit}"
                );
            }
        }
    }

    // Planted: chip 3 has the memory, or the kept inputs, of chip 2. Only its own section is wrong,
    // so no other chip could tell.
    for store in [3, 4] {
        let mut wrong = inputs.clone();
        wrong[store][3] = wrong[store][2].clone();
        let made = run(&text, stores.clone(), &wrong).expect("runs");
        let off = recurrent_off(&l, &made);
        for (c, off) in off.iter().enumerate() {
            assert_eq!(
                *off > 100.0 * NEAR,
                c == 3,
                "input {store}, chip {c}: {off}"
            );
        }
    }

    // Planted: chip 4 has its own numbers, but its first two value heads have each other's memory.
    let mut wrong = inputs.clone();
    let head = OWN / HEADS_OWN;
    for unit in wrong[4][4].chunks_mut(OWN) {
        let (first, rest) = unit.split_at_mut(head);
        first.swap_with_slice(&mut rest[..head]);
    }
    let made = run(&text, stores.clone(), &wrong).expect("runs");
    let off = recurrent_off(&l, &made);
    for (c, off) in off.iter().enumerate() {
        assert_eq!(*off > 100.0 * NEAR, c == 4, "two heads, chip {c}: {off}");
    }

    // Planted: request 0 starts from unit 0 on chip 5 alone. The step ends there, by name.
    let mut wrong = inputs;
    wrong[8][5][0] = 0.0;
    let said = run(&text, stores, &wrong).expect_err("a fault");
    assert!(
        said.contains("chip 5") && said.contains("starts from unit 0"),
        "{said}"
    );
}

// ---- 2. One choice of experts, and their sum over eight parts of the inner width ----

/// 32 numbers a row, 16 experts of inner width 16, 3 a row, 5 rows.
const D: usize = 32;
const EXPERTS: usize = 16;
const TAKEN: usize = 3;
const INNER: usize = 16;
const ROWS: usize = 5;

/// The weights of a layer of experts: the router `[X, D]`, and gate, up and down `[X, F, D]`,
/// `[X, F, D]`, `[X, D, F]`.
struct Experts {
    x: Vec<f64>,
    router: Vec<f64>,
    gate: Vec<f64>,
    up: Vec<f64>,
    down: Vec<f64>,
}

fn experts() -> Experts {
    Experts {
        x: small(11, ROWS * D),
        router: small(12, EXPERTS * D),
        gate: small(13, EXPERTS * INNER * D),
        up: small(14, EXPERTS * INNER * D),
        down: small(15, EXPERTS * D * INNER),
    }
}

/// The sum worked out expert by expert, with the ones that each row takes.
fn chosen(e: &Experts) -> (Vec<f64>, Vec<f64>) {
    let (mut sums, mut ids) = (vec![], vec![]);
    for x in e.x.chunks(D) {
        let along = |w: &[f64]| -> f64 { w.iter().zip(x).map(|(w, x)| w * x).sum() };
        let scores: Vec<f64> = e.router.chunks(D).map(along).collect();
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|i, j| scores[*j].total_cmp(&scores[*i]));
        // The choice is sure: no rounding changes it.
        assert!(
            scores[order[TAKEN - 1]] - scores[order[TAKEN]] > 0.01,
            "{scores:?}"
        );
        let taken = &order[..TAKEN];
        let all: f64 = taken.iter().map(|i| scores[*i].exp()).sum();
        let mut sum = vec![0.0; D];
        for i in taken {
            let at = |f: usize| (i * INNER + f) * D..(i * INNER + f + 1) * D;
            for f in 0..INNER {
                let gate = along(&e.gate[at(f)]);
                let inner = gate * logistic(gate) * along(&e.up[at(f)]) * scores[*i].exp() / all;
                for (d, sum) in sum.iter_mut().enumerate() {
                    *sum += inner * e.down[(i * D + d) * INNER + f];
                }
            }
        }
        sums.extend(sum);
        ids.extend(taken.iter().map(|i| *i as f64));
    }
    (sums, ids)
}

/// A chip's text: its part of the scores, joined; one choice; its part of every expert's inner
/// width, weighed, and the sum over the chips. `other`: chip 3 takes the experts behind the chosen
/// ones.
fn experts_text(other: bool) -> String {
    let (r, x, d, f) = (
        ROWS as u64,
        EXPERTS as u64,
        D as u64,
        (INNER / CHIPS) as u64,
    );
    let k = TAKEN as u64;
    let inputs = [
        of(F32, &[r, d]),
        of(F32, &[x / 8, d]),
        of(F32, &[x, f, d]),
        of(F32, &[x, f, d]),
        of(F32, &[x, d, f]),
    ];
    let mut t = Text::new(&inputs);
    let part = t.dot(0, 1, ["", "", "1", "1"], &[r, x / 8]);
    let with = format!("<{{all_gather_dim = 1 : i64, {}}}>", group());
    let scores = t.op("all_gather", &with, &[part], of(F32, &[r, x]));
    let places = t.op(
        "iota",
        "<{iota_dimension = 1 : i64}>",
        &[],
        of(I32, &[r, x]),
    );
    let descending = "<{dimension = 1 : i64, is_stable = true}> ({\n  ^bb0(%a0: tensor<f32>, %b0: tensor<f32>, %a1: tensor<i32>, %b1: tensor<i32>):\n    %c = \"stablehlo.compare\"(%a0, %b0) <{comparison_direction = #stablehlo<comparison_direction GT>}> : (tensor<f32>, tensor<f32>) -> tensor<i1>\n    \"stablehlo.return\"(%c) : (tensor<i1>) -> ()\n  })";
    let both = [of(F32, &[r, x]), of(I32, &[r, x])];
    let sorted = t.all("stablehlo.sort", descending, &[scores, places], &both);
    let cut = |from: u64| {
        format!("<{{start_indices = array<i64: 0, {from}>, limit_indices = array<i64: {r}, {}>, strides = array<i64: 1, 1>}}>", from + k)
    };
    let best = t.op("slice", &cut(0), &[sorted], of(F32, &[r, k]));
    let mut ids = t.op("slice", &cut(0), &[sorted + 1], of(I32, &[r, k]));
    if other {
        let behind = t.op("slice", &cut(k), &[sorted + 1], of(I32, &[r, k]));
        let own = t.op("replica_id", "", &[], of(Element::U32, &[]));
        let three = t.constant("3", of(Element::U32, &[]));
        let eq = "<{comparison_direction = #stablehlo<comparison_direction EQ>}>";
        let is = t.op("compare", eq, &[own, three], of(Element::Bool, &[]));
        let is = t.broadcast(is, &[r, k], "");
        ids = t.op("select", "", &[is, behind, ids], of(I32, &[r, k]));
    }
    // The weights: the chosen scores' softmax.
    let most = t.fold("maximum", best, "1", &[r]);
    let most = t.broadcast(most, &[r, k], "0");
    let below = t.each("subtract", &[best, most]);
    let parts = t.each("exponential", &[below]);
    let all = t.fold("add", parts, "1", &[r]);
    let all = t.broadcast(all, &[r, k], "0");
    let weights = t.each("divide", &[parts, all]);
    // How much each row takes of each expert: 0 of one that it did not choose.
    let wide = t.broadcast(ids, &[r, k, x], "0, 1");
    let number = t.op(
        "iota",
        "<{iota_dimension = 2 : i64}>",
        &[],
        of(I32, &[r, k, x]),
    );
    let eq = "<{comparison_direction = #stablehlo<comparison_direction EQ>}>";
    let is = t.op(
        "compare",
        eq,
        &[wide, number],
        of(Element::Bool, &[r, k, x]),
    );
    let weights = t.broadcast(weights, &[r, k, x], "0, 1");
    let none = t.constant("0.0e0", of(F32, &[r, k, x]));
    let share = t.op("select", "", &[is, weights, none], of(F32, &[r, k, x]));
    let share = t.fold("add", share, "1", &[r, x]);
    // The chip's part of every expert, weighed before anything is added over the chips.
    let gate = t.dot(0, 2, ["", "", "1", "2"], &[r, x, f]);
    let up = t.dot(0, 3, ["", "", "1", "2"], &[r, x, f]);
    let one = t.constant("1.0e0", of(F32, &[r, x, f]));
    let minus = t.each("negate", &[gate]);
    let e = t.each("exponential", &[minus]);
    let under = t.each("add", &[one, e]);
    let open = t.each("divide", &[gate, under]);
    let inner = t.each("multiply", &[open, up]);
    let share = t.broadcast(share, &[r, x, f], "0, 1");
    let inner = t.each("multiply", &[inner, share]);
    let own = t.dot(inner, 4, ["", "", "1, 2", "0, 2"], &[r, d]);
    let with = format!("<{{{}}}> {}", group(), folds("add"));
    let sum = t.op("all_reduce", &with, &[own], of(F32, &[r, d]));
    t.done(&[None; 5], &[sum, ids])
}

/// Every chip's own part: two rows of the router, and two numbers of every expert's inner width.
fn experts_inputs(e: &Experts) -> Vec<OnChips> {
    let f = INNER / CHIPS;
    let each = |g: &dyn Fn(usize) -> Vec<f64>| -> OnChips { (0..CHIPS).map(g).collect() };
    let inner = |w: &[f64], c: usize| -> Vec<f64> {
        let of_one = w.chunks(INNER * D);
        of_one
            .flat_map(|w| w[c * f * D..(c + 1) * f * D].to_vec())
            .collect()
    };
    vec![
        on_all(&e.x),
        each(&|c| e.router[2 * c * D..2 * (c + 1) * D].to_vec()),
        each(&|c| inner(&e.gate, c)),
        each(&|c| inner(&e.up, c)),
        each(&|c| columns(&e.down, INNER, &(c * f..(c + 1) * f).collect::<Vec<_>>())),
    ]
}

#[test]
fn experts_in_eight_parts_with_one_choice_are_the_whole_sum() {
    let e = experts();
    let (sums, ids) = chosen(&e);
    let made = run(&experts_text(false), vec![], &experts_inputs(&e)).expect("runs");
    for c in 0..CHIPS {
        assert_eq!(made[1][c], ids, "chip {c} has the choice");
        assert!(apart(&made[0][c], &sums) < 10.0 * NEAR, "chip {c}");
    }

    // Planted: chip 3 takes experts of its own. The sum is wrong on EVERY chip, and the same on
    // all: only the ids tell which chip it was.
    let made = run(&experts_text(true), vec![], &experts_inputs(&e)).expect("runs");
    for c in 0..CHIPS {
        assert_eq!(made[1][c] == ids, c != 3, "chip {c}");
        assert!(apart(&made[0][c], &sums) > 1000.0 * NEAR, "chip {c}");
        assert_eq!(made[0][c], made[0][0], "chip {c}");
    }

    // With the ids named as copies the step itself ends, and says which chip has other ones. The
    // sum is no use for that: it is the same on all.
    let (text, inputs) = (experts_text(true), experts_inputs(&e));
    assert!(run_with(&text, vec![], vec![0], &inputs).is_ok());
    let said = run_with(&text, vec![], vec![0, 1], &inputs).expect_err("a fault");
    assert!(
        said.contains("result 1") && said.contains("on chip 3, from byte 0 on"),
        "{said}"
    );
    assert!(run_with(&experts_text(false), vec![], vec![0, 1], &inputs).is_ok());
    let said = run_with(&text, vec![], vec![2], &inputs).expect_err("a refusal");
    assert!(said.contains("result 2, and the program gives 2"), "{said}");

    // Planted: two chips have each other's part of `down`.
    let mut wrong = experts_inputs(&e);
    wrong[4].swap(1, 6);
    let made = run(&experts_text(false), vec![], &wrong).expect("runs");
    assert!(apart(&made[0][0], &sums) > 1000.0 * NEAR);
}

// ---- 3. Two attentions of one key head a chip, each over a pool of its own ----

/// 8 query heads of 4 an attention, 6 pages of 4 positions; request 0 has 6 positions and two rows,
/// request 1 has 3 and one; a row and a request are padding.
const HEADS: usize = 8;
const HEAD: usize = 4;
const PAGES: usize = 6;
const PAGE: usize = 4;
const TABLE: [usize; 6] = [2, 5, 1, 0, 0, 0];
const LENS: [usize; 3] = [6, 3, 0];
const RUNS: [usize; 4] = [0, 2, 3, 3];

fn attended(q: &[f64], pool: &[f64]) -> Vec<f64> {
    let mut out = vec![];
    for r in 0..2 {
        for t in RUNS[r]..RUNS[r + 1] {
            let own = LENS[r] - RUNS[r + 1] + t;
            for h in 0..HEADS {
                let q = &q[(t * HEADS + h) * HEAD..(t * HEADS + h + 1) * HEAD];
                let at = |p: usize| (TABLE[r * 2 + p / PAGE] * PAGE + p % PAGE) * 2 * HEAD;
                let score = |p: usize| -> f64 {
                    let key = &pool[at(p)..at(p) + HEAD];
                    q.iter().zip(key).map(|(q, k)| q * k).sum::<f64>() / (HEAD as f64).sqrt()
                };
                let parts: Vec<f64> = (0..=own).map(|p| score(p).exp()).collect();
                let all: f64 = parts.iter().sum();
                for d in 0..HEAD {
                    let drawn = (0..=own).map(|p| parts[p] / all * pool[at(p) + HEAD + d]);
                    out.push(drawn.sum());
                }
            }
        }
    }
    out
}

/// A chip's text: two calls, and their results one behind the other. `crossed`: each attends over
/// the other's pool.
fn attention_text(crossed: bool) -> String {
    let (h, d) = (HEADS as u64, HEAD as u64);
    let (q, pool) = (
        of(F32, &[4, h, d]),
        of(Element::U16, &[PAGES as u64, PAGE as u64, 1, 2, d]),
    );
    let tables = [of(I32, &[3, 2]), of(I32, &[3]), of(I32, &[4])];
    let inputs = [&[q.clone(), q.clone(), pool.clone(), pool][..], &tables].concat();
    let mut t = Text::new(&inputs);
    let (one, two) = if crossed { (3, 2) } else { (2, 3) };
    let name = "attend_paged_read_h8g1d4";
    let first = t.call(name, &[0, one, 4, 5, 6], std::slice::from_ref(&q));
    let second = t.call(name, &[1, two, 4, 5, 6], &[q]);
    t.done(&[None; 7], &[first, second])
}

#[test]
fn two_attentions_a_chip_read_each_its_own_pool() {
    let live = 3 * HEADS * HEAD;
    let (q1, q2) = (small(21, 4 * HEADS * HEAD), small(22, 4 * HEADS * HEAD));
    let numbers = PAGES * PAGE * 2 * HEAD;
    let (p1, p2) = (small(23, numbers), small(24, numbers));
    let tables = [TABLE.to_vec(), LENS.to_vec(), RUNS.to_vec()];
    let tables = tables.map(|t| on_all(&t.iter().map(|x| *x as f64).collect::<Vec<_>>()));
    let bits = |p: &[f64]| on_all(&as_bits(p, Element::Bf16));
    let inputs = [
        vec![on_all(&q1), on_all(&q2), bits(&p1), bits(&p2)],
        tables.to_vec(),
    ]
    .concat();
    let wanted = [attended(&q1, &p1), attended(&q2, &p2)];
    let made = run(&attention_text(false), vec![], &inputs).expect("runs");
    for (k, (made, wanted)) in made.iter().zip(&wanted).enumerate() {
        for (c, made) in made.iter().enumerate() {
            assert!(
                apart(&made[..live], wanted) < NEAR,
                "chip {c}, attention {k}"
            );
        }
    }

    // Planted: the two pools of a chip exchanged. Both arrays are of one type on one chip, so
    // nothing but the numbers can tell.
    let made = run(&attention_text(true), vec![], &inputs).expect("runs");
    assert!(apart(&made[0][0][..live], &wanted[0]) > 100.0 * NEAR);
    // Planted: chip 6 alone has another copy of the first pool. Its own rows are wrong, and no
    // other chip's.
    let mut wrong = inputs;
    wrong[2][6] = wrong[3][6].clone();
    let made = run(&attention_text(false), vec![], &wrong).expect("runs");
    for (c, made) in made[0].iter().enumerate() {
        assert_eq!(
            apart(&made[..live], &wanted[0]) > 100.0 * NEAR,
            c == 6,
            "chip {c}"
        );
    }
}

/// The helpers themselves: bits go there and back, and a list that differs is far.
#[test]
fn the_comparison_sees_a_difference() {
    let x = small(9, 8);
    assert_eq!(from_bits(&as_bits(&x, Element::Bf16), Element::Bf16), x);
    assert_eq!(apart(&x, &x), 0.0);
    assert_eq!(apart(&[1.0], &[f64::NAN]), f64::INFINITY);
    let t = of(F32, &[8]);
    let sent = encode(&numbers(&t, &x), F32);
    assert_eq!(sent, *bytes(&t, &x));
}
