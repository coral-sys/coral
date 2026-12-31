//! The recurrent layers' values: small cases by hand, the authors' own order of the state as a
//! second program, the bounds, and planted wrong kernels, each of which the judge's allowance must
//! tell from the right one.
use super::*;
use crate::judge::stored::{bf16_bits, bf16_val, Elem};
use crate::oracle::{evaluate, judge_node_by, Op, OpArg, OpNode};
use crate::unit::{judge, UnitInputs, UnitItem, UnitOutput};

/// SplitMix64's finalizer: every input bit reaches every output bit.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Made-up numbers in `[0, 1)`.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 += 1;
        (mix(self.0) >> 11) as f64 * 2f64.powi(-53)
    }
}

/// One step's new state and its read.
fn step_of(
    state: &[f64],
    row: &DeltaItem<'_>,
    a_log: &[f64],
    dt_bias: &[f64],
    h: StepSizes,
    eps: (u64, u64),
) -> Result<(Value, Value), String> {
    let new = gated_delta(state, row, a_log, dt_bias, h, eps)?;
    let out = gated_delta_read(&new.operand(), row.qkv, h, eps)?;
    Ok((new, out))
}

/// The epsilon of the authors' code, 1e-6.
const EPS: (u64, u64) = (1, 1_000_000);

/// The heads of one GPU's half of the 35B model.
const HALF: StepSizes = StepSizes {
    heads: 8,
    v_heads: 16,
    k: 128,
    v: 128,
};

/// The largest error of `got` against `want` over twice the step of bf16 at the largest value of
/// `want`: over 1 is seen.
fn over(got: &[f64], want: &[f64]) -> f64 {
    let most = want.iter().fold(0f64, |m, x| m.max(x.abs()));
    let step = 2f64.powi(most.log2().floor() as i32 - 7);
    got.iter()
        .zip(want)
        .fold(0f64, |m, (g, w)| m.max((g - w).abs()))
        / (2.0 * step)
}

/// One head, keys of 2, values of 1. `q = k = (3, 4)`, so both have length 5 (with an epsilon of
/// 11, 6). `S = (6, 12)`; the gate is `exp(-ln 2) = 1/2`, so `S1 = (3, 6)`; `beta = 0` takes half.
/// With length 6: `k = (1/2, 2/3)`, `S1 k = 1.5 + 4 = 5.5`; `v = 7.5` gives `delta = 1`,
/// `S' = (3.5, 6 + 2/3)`; `out = S' q / sqrt 2 = (1.75 + 40/9) / sqrt 2`.
#[test]
fn a_step_by_hand() {
    let h = StepSizes {
        heads: 1,
        v_heads: 1,
        k: 2,
        v: 1,
    };
    let row = DeltaItem {
        qkv: &[3.0, 4.0, 3.0, 4.0, 7.5],
        beta: &[0.0],
        alpha: &[0.0],
    };
    let (new, out) = step_of(&[6.0, 12.0], &row, &[0.0], &[0.0], h, (11, 1)).expect("one head");
    let near = |v: &Value, want: &[f64]| {
        for ((v, b), w) in v.values.iter().zip(&v.bounds).zip(want) {
            assert!(
                (v - w).abs() <= b + 4.0 * U * w.abs() && *b < 1e-13,
                "{v} within {b}, not {w}"
            );
        }
    };
    near(&new, &[3.5, 20.0 / 3.0]);
    near(&out, &[(1.75 + 40.0 / 9.0) / 2f64.sqrt()]);
    let short =
        step_of(&[6.0], &row, &[0.0], &[0.0], h, (11, 1)).expect_err("a state of one value");
    assert!(short.contains("not [1, 5, 1, 1, 1, 1]"), "{short}");
    assert!(
        step_of(&[6.0, 12.0], &row, &[0.0], &[0.0], h, (0, 1)).is_err(),
        "no epsilon"
    );
}

/// The words' own example (one head, keys and values of 2): `S = [2, 1], [0, 2]`, `q = (1, 1)`,
/// `k = (1, 0)`, `v = (1, 3)`, half forgotten and half taken. An epsilon of 2^-60 leaves both
/// lengths as they are.
#[test]
fn the_words_example_of_a_step() {
    let h = StepSizes {
        heads: 1,
        v_heads: 1,
        k: 2,
        v: 2,
    };
    let row = DeltaItem {
        qkv: &[1.0, 1.0, 1.0, 0.0, 1.0, 3.0],
        beta: &[0.0],
        alpha: &[0.0],
    };
    let step =
        |state: &[f64]| step_of(state, &row, &[0.0], &[0.0], h, (1, 1 << 60)).expect("one head");
    let near = |v: &Value, want: &[f64]| {
        v.values
            .iter()
            .zip(want)
            .all(|(v, w)| (v - w).abs() < 1e-14)
    };
    let (new, out) = step(&[2.0, 1.0, 0.0, 2.0]);
    assert!(
        near(&new, &[1.0, 0.5, 1.5, 1.0]) && near(&out, &[0.75, 1.25]),
        "{new:?} {out:?}"
    );
    // Its planted faults: no state carried, and the state read by key, then value.
    let (new, out) = step(&[0.0; 4]);
    assert!(
        near(&new, &[0.5, 0.0, 1.5, 0.0]) && near(&out, &[0.25, 0.75]),
        "{new:?} {out:?}"
    );
    let (new, out) = step(&[2.0, 0.0, 1.0, 2.0]);
    assert!(
        near(&new, &[1.0, 0.0, 1.75, 1.0]) && near(&out, &[0.5, 1.375]),
        "{new:?} {out:?}"
    );
}

/// The words' example of the convolution, and the sigmoid gate by hand: each gate for two numbers.
#[test]
fn the_words_examples_of_the_convolution_and_the_gate() {
    let y = |w: &[f64]| {
        conv_step(&[1.0, 0.0, 0.0], &[0.5], w, (1, 3))
            .expect("one channel")
            .values[0]
    };
    assert!(
        (y(&[1.0, 2.0, 4.0, 8.0]) - 4.9665).abs() < 5e-5
            && (y(&[8.0, 4.0, 2.0, 1.0]) - 8.4983).abs() < 5e-5
    );
    let g = gated_sigmoid(&[0.0, 40.0], &[3.0, 5.0, 3.0, 5.0], 2).expect("two gates");
    assert!(
        g.values
            .iter()
            .zip([1.5, 2.5, 3.0, 5.0])
            .all(|(v, w)| (v - w).abs() < 1e-14),
        "{g:?}"
    );
    assert!(
        gated_sigmoid(&[0.0, 1.0], &[1.0; 3], 2).is_err(),
        "a gate without its numbers"
    );
}

/// Two channels, 3 kept rows of them, the oldest first, and the new row.
#[test]
fn a_convolution_by_hand() {
    let (old, x) = ([1.0, 10.0, 2.0, 20.0, 3.0, 30.0], [4.0, 40.0]);
    let w = [1.0, 10.0, 100.0, 1000.0, 0.0, 0.0, 0.0, -1.0];
    let y = conv_step(&old, &x, &w, (2, 3)).expect("the sizes fit");
    assert_eq!(y.values[0], 4321.0, "silu of a large value is the value");
    let want = -40.0 * (-40f64).exp() / (1.0 + (-40f64).exp());
    assert!(
        (y.values[1] - want).abs() <= 1e-14 * want.abs(),
        "{} for {want}",
        y.values[1]
    );
    let kept = conv_shift(&old, &x, (2, 3)).expect("kept");
    assert_eq!(kept, Value::exact(vec![2.0, 20.0, 3.0, 30.0, 4.0, 40.0]));
    // The kept rows read channel by channel: channel 0 would get 1, 10, 2 and then its 4.
    let turned = [1.0, 20.0, 10.0, 3.0, 2.0, 30.0];
    assert_eq!(
        conv_step(&turned, &x, &w, (2, 3))
            .expect("the sizes fit")
            .values[0],
        4301.0
    );
    assert!(
        conv_step(&old, &[4.0], &w, (2, 3)).is_err(),
        "a channel too few"
    );
}

/// Made-up operands of one request at the real sizes: the state a few steps old, the first key
/// head's query and key short.
struct Made {
    state: Vec<f64>,
    qkv: Vec<f64>,
    beta: Vec<f64>,
    alpha: Vec<f64>,
    a_log: Vec<f64>,
    dt_bias: Vec<f64>,
}

impl Made {
    fn new(seed: u64) -> Made {
        let mut rng = Rng(seed << 32);
        let bf16 = Elem::from_name("bf16").expect("bf16");
        let mut some = |n: usize, by: f64, plus: f64| -> Vec<f64> {
            let one = |x: f64| bf16.get(&bf16.encode(x), 0).expect("a value");
            (0..n)
                .map(|_| one(plus + by * (2.0 * rng.unit() - 1.0)))
                .collect()
        };
        let StepSizes {
            heads,
            v_heads,
            k,
            v,
        } = HALF;
        let mut qkv = some(2 * heads * k + v_heads * v, 1.5, 0.0);
        for x in &mut qkv[..k] {
            *x *= 2f64.powi(-12);
        }
        qkv[heads * k..(heads + 1) * k]
            .iter_mut()
            .for_each(|x| *x *= 2f64.powi(-12));
        Made {
            // As large as the values it is moved towards: a small one would hide what is done to
            // it.
            state: some(v_heads * v * k, 1.5, 0.0),
            qkv,
            beta: some(v_heads, 3.0, 0.0),
            alpha: some(v_heads, 3.0, -1.0),
            a_log: some(v_heads, 1.5, -0.5),
            dt_bias: some(v_heads, 1.0, 0.0),
        }
    }

    fn row(&self) -> DeltaItem<'_> {
        DeltaItem {
            qkv: &self.qkv,
            beta: &self.beta,
            alpha: &self.alpha,
        }
    }

    fn right(&self) -> (Value, Value) {
        step_of(
            &self.state,
            &self.row(),
            &self.a_log,
            &self.dt_bias,
            HALF,
            EPS,
        )
        .expect("the real sizes")
    }
}

/// What a planted kernel does wrong.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault {
    None,
    NoEpsilon,
    NoScale,
    HeadsInTurn,
    NoBias,
    GatesSwapped,
    StateByKey,
    NoDecay,
    MemoryBeforeDecay,
    MemoryKept,
    ReadsOldState,
}

/// **A second program of the step, in the authors' order**: the state as `k` by `v` matrices, one
/// operation of the authors' code after the other, in plain f64 loops. It shares no line with
/// [`gated_delta`].
fn authors(m: &Made, fault: Fault) -> (Vec<f64>, Vec<f64>) {
    let StepSizes {
        heads,
        v_heads,
        k,
        v,
    } = HALF;
    let (mut new, mut out) = (vec![0.0; m.state.len()], vec![0.0; v_heads * v]);
    for hv in 0..v_heads {
        let head = if fault == Fault::HeadsInTurn {
            hv % heads
        } else {
            hv / (v_heads / heads)
        };
        let eps = if fault == Fault::NoEpsilon { 0.0 } else { 1e-6 };
        let norm = |x: &[f64]| -> Vec<f64> {
            let inv = 1.0 / (x.iter().map(|a| a * a).sum::<f64>() + eps).sqrt();
            x.iter().map(|a| a * inv).collect()
        };
        let mut query = norm(&m.qkv[head * k..(head + 1) * k]);
        let key = norm(&m.qkv[(heads + head) * k..(heads + head + 1) * k]);
        let scale = if fault == Fault::NoScale {
            1.0
        } else {
            (k as f64).sqrt()
        };
        query.iter_mut().for_each(|x| *x /= scale);
        let (a, b) = if fault == Fault::GatesSwapped {
            (m.beta[hv], m.alpha[hv])
        } else {
            (m.alpha[hv], m.beta[hv])
        };
        let bias = if fault == Fault::NoBias {
            0.0
        } else {
            m.dt_bias[hv]
        };
        let g = -m.a_log[hv].exp() * (1.0 + (a + bias).exp()).ln();
        let decay = if fault == Fault::NoDecay {
            1.0
        } else {
            g.exp()
        };
        let beta = 1.0 / (1.0 + (-b).exp());
        // By key, then value.
        let place = |i: usize, e: usize| {
            hv * v * k
                + if fault == Fault::StateByKey {
                    i * v + e
                } else {
                    e * k + i
                }
        };
        for e in 0..v {
            let old: Vec<f64> = (0..k).map(|i| m.state[place(i, e)]).collect();
            let s: Vec<f64> = old.iter().map(|x| x * decay).collect();
            let from = if fault == Fault::MemoryBeforeDecay {
                &old
            } else {
                &s
            };
            let mem: f64 = if fault == Fault::MemoryKept {
                0.0
            } else {
                from.iter().zip(&key).map(|(s, x)| s * x).sum()
            };
            let delta = (m.qkv[2 * heads * k + hv * v + e] - mem) * beta;
            let after: Vec<f64> = s.iter().zip(&key).map(|(s, x)| s + x * delta).collect();
            let read = if fault == Fault::ReadsOldState {
                &s
            } else {
                &after
            };
            out[hv * v + e] = read.iter().zip(&query).map(|(s, x)| s * x).sum();
            after
                .iter()
                .enumerate()
                .for_each(|(i, x)| new[place(i, e)] = *x);
        }
    }
    (new, out)
}

/// **The two programs agree** within the bounds and the second one's own rounding, and the bounds
/// are far under what a judge allows.
#[test]
fn the_authors_order_gives_the_same_values() {
    for seed in 0..4 {
        let m = Made::new(seed);
        let ((new, out), (new2, out2)) = (m.right(), authors(&m, Fault::None));
        for (v, w, what) in [(&new, &new2, "state"), (&out, &out2, "out")] {
            let most = v.values.iter().fold(0f64, |a, x| a.max(x.abs()));
            for ((x, b), y) in v.values.iter().zip(&v.bounds).zip(w) {
                assert!((x - y).abs() <= 16.0 * b, "{what}: {x} and {y}, {b}");
                assert!(
                    *b < most * 2f64.powi(-40),
                    "{what}: a bound of {b} at a largest value of {most}"
                );
            }
        }
    }
}

/// **Each planted mistake of the step is seen in the output or in the state that the next step
/// reads**, by 4 times the allowance at the least. So a judge needs both: two mistakes leave the
/// state right, and one that touches the memory alone shows in the output only as far as the query
/// points along the key.
#[test]
fn a_wrong_step_is_seen() {
    use Fault::*;
    let m = Made::new(9);
    let (new, out) = m.right();
    let all = [
        NoEpsilon,
        NoScale,
        HeadsInTurn,
        NoBias,
        GatesSwapped,
        StateByKey,
        NoDecay,
        MemoryBeforeDecay,
        MemoryKept,
        ReadsOldState,
    ];
    for fault in all {
        let (state, o) = authors(&m, fault);
        let (at_state, at_out) = (over(&state, &new.values), over(&o, &out.values));
        println!("{fault:?}: out {at_out:.1}, state {at_state:.1} times the allowance");
        assert!(
            at_out.max(at_state) > 4.0,
            "{fault:?} hides: {at_out} in the output, {at_state} in the state"
        );
        assert_eq!(
            at_state < 1e-9,
            [NoScale, ReadsOldState].contains(&fault),
            "{fault:?} in the state: {at_state}"
        );
    }
    // The state left as it was: the output is right, and only the state tells.
    assert!(
        over(&m.state, &new.values) > 4.0,
        "a state that is not carried"
    );
    let other = Made::new(10);
    let borrowed = Made {
        state: other.state,
        ..Made::new(9)
    };
    assert!(
        over(&borrowed.right().1.values, &out.values) > 4.0,
        "another request's state"
    );
}

/// **Each planted mistake of the convolution is seen**: the kept inputs in another order, one late,
/// or another request's.
#[test]
fn a_wrong_convolution_is_seen() {
    let (dim, taps) = (4096, 3);
    let mut rng = Rng(3);
    let mut some = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|_| (512.0 * rng.unit()).floor() / 128.0 - 2.0)
            .collect()
    };
    let (old, other, x, w) = (
        some(dim * taps),
        some(dim * taps),
        some(dim),
        some(dim * (taps + 1)),
    );
    let right = conv_step(&old, &x, &w, (dim, taps)).expect("one row");
    let by = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        (0..dim * taps).map(|n| f(n % dim, n / dim)).collect()
    };
    let wrong = [
        (
            "two inputs swapped",
            by(&|c, i| old[[1, 0, 2][i] * dim + c]),
        ),
        (
            "the newest first",
            by(&|c, i| old[(taps - 1 - i) * dim + c]),
        ),
        (
            "one input late",
            by(&|c, i| old[i.saturating_sub(1) * dim + c]),
        ),
        ("channel by channel", by(&|c, i| old[c * taps + i])),
        ("another request's", other),
    ];
    for (name, kept) in wrong {
        let y = conv_step(&kept, &x, &w, (dim, taps)).expect("one row");
        let at = over(&y.values, &right.values);
        println!("{name}: {at:.1} times the allowance");
        assert!(at > 4.0, "{name}: {at}");
        assert_ne!(
            conv_shift(&kept, &x, (dim, taps)),
            conv_shift(&old, &x, (dim, taps)),
            "{name}"
        );
    }
}

/// `x` stored in `elem`.
fn stored(elem: Elem, x: &[f64]) -> Vec<u8> {
    x.iter().flat_map(|x| elem.encode(*x)).collect()
}

/// Whether the judge takes each of the two results of a body, a state in `first` and a read in
/// bf16, for its exact values over `inputs` (a list without a member is a state that a request does
/// not have).
fn taken(body: &[OpNode; 2], inputs: &[&[&[f64]]], (first, got): (Elem, [&[f64]; 2])) -> [bool; 2] {
    let v = evaluate(body, inputs).expect("evaluates");
    [(0, first), (1, Elem::Bf16)].map(|(i, elem)| {
        let op = &body[i].op;
        let rel = crate::judge::ops::entry(op.id())
            .expect("in the table")
            .rule
            .at(elem)
            .expect("a rule");
        judge_node_by(rel, op, elem, &stored(elem, got[i]), &v[i], &[], None).admissible
    })
}

fn node_of(id: &str, words: &[u64], args: Vec<OpArg>) -> OpNode {
    OpNode::of(Op::from_attributes(id, words).expect("right words").0, args)
}

/// The step and its read, as a kernel's body has them: the read is of the new state. Inputs: state,
/// row, `beta`, `alpha`, `a_log`, `dt_bias`.
fn step_body() -> [OpNode; 2] {
    let StepSizes {
        heads,
        v_heads,
        k,
        v,
    } = HALF;
    let words = [
        heads as u64,
        v_heads as u64,
        k as u64,
        v as u64,
        EPS.0,
        EPS.1,
    ];
    let input = OpArg::Input;
    [
        node_of("coral/gated-delta", &words, (0..6).map(input).collect()),
        node_of(
            "coral/gated-delta-read",
            &[&words[..], &[0]].concat(),
            vec![OpArg::Body(0), input(1)],
        ),
    ]
}

impl Made {
    /// The judge's word on a state and a read, for these operands and the old state `old`, or none.
    fn judged(&self, old: Option<&[f64]>, state: &[f64], out: &[f64]) -> [bool; 2] {
        let old: Vec<&[f64]> = old.into_iter().collect();
        let rest = [
            &self.qkv,
            &self.beta,
            &self.alpha,
            &self.a_log,
            &self.dt_bias,
        ]
        .map(|x| [&x[..]]);
        let inputs: Vec<&[&[f64]]> = [&old[..]]
            .into_iter()
            .chain(rest.iter().map(|x| &x[..]))
            .collect();
        taken(&step_body(), &inputs, (Elem::F32, [state, out]))
    }
}

/// **The judge takes the right step and refuses each planted one**, in the state or in the read, as
/// the operators' words say which.
#[test]
fn the_judge_refuses_each_planted_step() {
    use Fault::{
        GatesSwapped, HeadsInTurn, MemoryBeforeDecay, MemoryKept, NoBias, NoDecay, NoEpsilon,
        NoScale, ReadsOldState, StateByKey,
    };
    let m = Made::new(9);
    let old = Some(&m.state[..]);
    let (new, out) = authors(&m, Fault::None);
    assert_eq!(m.judged(old, &new, &out), [true, true]);
    // A state that is off by an 80th of its head's largest number is taken, by a 50th not; a read
    // off by one step and a bit not.
    let most = new[..HALF.matrix()]
        .iter()
        .fold(0f64, |m, x| m.max(x.abs()));
    let moved = |by: f64| [&[new[0] + by * most], &new[1..]].concat();
    assert_eq!(m.judged(old, &moved(1.0 / 80.0), &out), [true, true]);
    assert_eq!(m.judged(old, &moved(1.0 / 50.0), &out), [false, true]);
    for (fault, seen) in [
        (NoScale, [true, false]),
        (ReadsOldState, [true, false]),
        (NoEpsilon, [false, false]),
        (HeadsInTurn, [false, false]),
        (NoBias, [false, false]),
        (GatesSwapped, [false, false]),
        (StateByKey, [false, false]),
        (NoDecay, [false, false]),
        (MemoryBeforeDecay, [false, false]),
        (MemoryKept, [false, false]),
    ] {
        let (state, o) = authors(&m, fault);
        assert_eq!(m.judged(old, &state, &o), seen, "{fault:?}");
    }
    assert_eq!(
        m.judged(old, &m.state, &out),
        [false, true],
        "the state left as it was"
    );
    let other = Made {
        state: Made::new(10).state,
        ..Made::new(9)
    };
    let (state, o) = authors(&other, Fault::None);
    assert_eq!(
        m.judged(old, &state, &o),
        [false, false],
        "another request's state"
    );
}

/// **A head's memory is held to the largest number of that head**, not of the whole memory: beside
/// a head of ones, an error in a quiet head that the ones would allow is refused, and the same
/// error is taken in the head of ones.
#[test]
fn a_quiet_heads_memory_is_not_judged_by_a_loud_ones() {
    let op = &step_body()[0].op;
    let one = HALF.matrix();
    let exact: Vec<f64> = (0..HALF.v_heads * one)
        .map(|i| if i < one { 1.0 } else { 1.0 / 1024.0 })
        .collect();
    let rel = crate::judge::ops::entry(op.id())
        .expect("in the table")
        .rule
        .at(Elem::F32)
        .expect("a rule");
    // A quarter of what the rule allows beside a 1.
    let off = crate::judge::ops::rate(op.id(), crate::policy::Size::Row) / 4.0;
    let taken = |at: Option<usize>| {
        let mut got = exact.clone();
        at.into_iter().for_each(|at| got[at] += off);
        judge_node_by(
            rel,
            op,
            Elem::F32,
            &stored(Elem::F32, &got),
            &Value::exact(exact.clone()),
            &[],
            None,
        )
        .admissible
    };
    assert_eq!(
        [
            None,
            Some(0),
            Some(one - 1),
            Some(one),
            Some(exact.len() - 1)
        ]
        .map(taken),
        [true, true, true, false, false]
    );
}

/// **A request's first step has no old state, which means zeros**: a step that takes what a row
/// held before is refused.
#[test]
fn the_judge_refuses_a_state_left_from_another_request() {
    let left = Made::new(9);
    let first = Made {
        state: vec![0.0; left.state.len()],
        ..Made::new(9)
    };
    let (new, out) = authors(&first, Fault::None);
    assert_eq!(first.judged(None, &new, &out), [true, true]);
    let (new, out) = authors(&left, Fault::None);
    assert_eq!(first.judged(None, &new, &out), [false, false]);
}

/// **A read may be off by what the slack of its state gives, and the bf16 step of the value it is
/// then**, and no more. One head, `k = 2`: `q = (1, 0)` read over `sqrt 2`, so the state's
/// `S = (s, 256)` may move by 1 and the read by `1 / sqrt 2`.
#[test]
fn a_read_may_move_as_far_as_its_state() {
    let h = StepSizes {
        heads: 1,
        v_heads: 1,
        k: 2,
        v: 1,
    };
    let eps = (1, 1 << 60);
    let qkv = [1.0, 0.0, 0.0, 0.0, 0.0];
    let read = node_of(
        "coral/gated-delta-read",
        &[1, 1, 2, 1, eps.0, eps.1, 0],
        vec![OpArg::Input(0), OpArg::Input(1)],
    );
    let rel = crate::judge::ops::entry("coral/gated-delta-read")
        .expect("in the table")
        .rule
        .at(Elem::Bf16)
        .expect("bf16");
    let taken = |s: f64, got: f64| {
        let v = evaluate(std::slice::from_ref(&read), &[&[&[s, 256.0]], &[&qkv]])
            .expect("evaluates")
            .remove(0);
        assert!((v.values[0] - s / 2f64.sqrt()).abs() < 1e-12);
        judge_node_by(
            rel,
            &read.op,
            Elem::Bf16,
            &stored(Elem::Bf16, &[got]),
            &v,
            &[],
            None,
        )
        .admissible
    };
    assert_eq!(
        read_slack(&[0.0, 256.0], &qkv, h, eps).expect("fits").len(),
        1
    );
    // Exact 0: the room is 0.7071, and a step there is 2^-8.
    assert!(taken(0.0, 0.707) && taken(0.0, -0.707) && !taken(0.0, 0.715) && !taken(0.0, -0.715));
    // Exact 2^0.5 x 2 = 2.83 comes down to 2.12, a step of 2^-6 under it.
    assert!(taken(4.0, 2.125) && !taken(4.0, 2.09) && taken(4.0, 3.53) && !taken(4.0, 3.58));
    // A read of the wrong half of the state.
    assert!(!taken(4.0, 181.0));
}

/// **The convolution's judge**: a kernel that rounds its inputs once more is taken, each planted
/// order is refused, and what is kept is compared bit for bit.
#[test]
fn the_judge_refuses_each_planted_convolution() {
    let (dim, taps) = (512, 3);
    let mut rng = Rng(5);
    let mut some = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|_| (512.0 * rng.unit()).floor() / 128.0 - 2.0)
            .collect()
    };
    let (old, other, x, w) = (
        some(dim * taps),
        some(dim * taps),
        some(dim),
        some(dim * (taps + 1)),
    );
    let words = [dim as u64, taps as u64, 0];
    let body = [
        node_of(
            "coral/conv-shift",
            &words[..2],
            vec![OpArg::Input(0), OpArg::Input(1)],
        ),
        node_of(
            "coral/conv-step",
            &words,
            (0..3).map(OpArg::Input).collect(),
        ),
    ];
    let runs = |old: &[f64], x: &[f64]| {
        let y = conv_step(old, x, &w, (dim, taps)).expect("one row").values;
        (conv_shift(old, x, (dim, taps)).expect("one row").values, y)
    };
    let judged = |old: Option<&[f64]>, (kept, y): &(Vec<f64>, Vec<f64>)| {
        let old: Vec<&[f64]> = old.into_iter().collect();
        taken(&body, &[&old, &[&x], &[&w]], (Elem::Bf16, [kept, y]))
    };
    let right = runs(&old, &x);
    assert_eq!(judged(Some(&old), &right), [true, true]);
    // Each input off by up to half the slack, in turn up and down.
    let off = |x: &[f64]| -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(i, x)| x * (1.0 + [0.5, -0.5, 0.25][i % 3] * CONV_SHARE))
            .collect()
    };
    assert_eq!(
        judged(Some(&old), &(right.0.clone(), runs(&off(&old), &off(&x)).1)),
        [true, true]
    );
    let by = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        (0..dim * taps).map(|n| f(n % dim, n / dim)).collect()
    };
    for (name, wrong) in [
        (
            "two inputs swapped",
            by(&|c, i| old[[1, 0, 2][i] * dim + c]),
        ),
        (
            "the newest first",
            by(&|c, i| old[(taps - 1 - i) * dim + c]),
        ),
        (
            "one input late",
            by(&|c, i| old[i.saturating_sub(1) * dim + c]),
        ),
        ("channel by channel", by(&|c, i| old[c * taps + i])),
        ("another request's", other),
        ("no state", vec![0.0; dim * taps]),
    ] {
        assert_eq!(
            judged(Some(&old), &runs(&wrong, &x)),
            [false, false],
            "{name}"
        );
    }
    // The step that starts a request has no kept inputs: zeros, and what the row held before is
    // refused.
    assert_eq!(
        judged(None, &runs(&vec![0.0; dim * taps], &x)),
        [true, true]
    );
    assert_eq!(judged(None, &right), [false, false]);
    // One kept number off by one bf16 step.
    let mut kept = right.0.clone();
    kept[7] += Elem::Bf16.ulp(kept[7]);
    assert_eq!(judged(Some(&old), &(kept, right.1)), [false, true]);
}

/// Far below 0 a sum may be off by more than its result: the bound falls with the slope there, and
/// still covers a sum that moved by all it may. It moves by a share of itself, so it never crosses
/// 0: from both sides it is asked as near to 0 as there are ordinary numbers.
#[test]
fn the_bound_of_a_convolution_falls_with_its_slope() {
    let at = |y: f64| y / (1.0 + (-y).exp());
    let mut asked = 0;
    for y in [
        -1e30, -1e4, -700.3, -100.7, -20.1, -1.3, -0.1, -1e-290, 1e-290, 0.4, 30.3,
    ] {
        for w in [0.1, 0.3, 0.987_654_321] {
            let (a, b) = (y * w, y * (1.0 - w) * 0.77);
            let v = conv_step(&[a], &[b], &[1.0, 1.0], (1, 1)).expect("one channel");
            let (got, off, sum) = (v.values[0], v.bounds[0], a + b);
            // A sum that is a number moves by nothing.
            if (sum - a) - b == 0.0 && (sum - b) - a == 0.0 {
                continue;
            }
            asked += 1;
            for moved in [sum.next_down(), sum.next_up()] {
                assert!(
                    (at(moved) - got).abs() <= 4.0 * off,
                    "{sum}: {got} within {off} of {}",
                    at(moved)
                );
            }
        }
    }
    assert!(asked > 15, "{asked} sums that are no numbers");
    assert_eq!(
        conv_step(&[2.0], &[-2.0], &[1.0, 1.0], (1, 1))
            .expect("one channel")
            .values,
        [0.0]
    );
    let far = conv_step(&[-1e9], &[-1e9], &[0.3, 0.7], (1, 1)).expect("one channel");
    assert!(far.bounds[0] <= 2.0 * TINY, "{}", far.bounds[0]);
}

/// **A convolution's result far below 0 is judged by its value**: the right one, which `f32` gives
/// as 0 or as a tiny number, is taken, and a kernel that leaves the gate out, or whose gate stops
/// at a small number instead of 0, is refused for what it stored.
#[test]
fn the_judge_reads_a_convolution_far_below_zero() {
    let body = [node_of(
        "coral/conv-step",
        &[1, 1, 0],
        (0..3).map(OpArg::Input).collect(),
    )];
    let op = &body[0].op;
    let rel = crate::judge::ops::entry(op.id())
        .expect("in the table")
        .rule
        .at(Elem::Bf16)
        .expect("a rule");
    // The row's own input is so small that the exact sum has no `f64`: about -30, -60 and -3e29.
    for x in [-100.0, -200.0, -1e30] {
        let [x, own, a, b] = [x, -1e-30, 0.3, 0.7]
            .map(|x| Elem::Bf16.get(&Elem::Bf16.encode(x), 0).expect("a number"));
        let v = evaluate(&body, &[&[&[x]], &[&[own]], &[&[a, b]]]).expect("evaluates");
        let why = |y: f32| {
            judge_node_by(
                rel,
                op,
                Elem::Bf16,
                &stored(Elem::Bf16, &[f64::from(y)]),
                &v[0],
                &[],
                None,
            )
            .refusal
        };
        let sum = (x * a + own * b) as f32;
        assert_eq!(
            why(sum / (1.0 + (-sum).exp())),
            None,
            "the right result at {sum}"
        );
        for (name, wrong) in [
            ("no gate", sum),
            ("a gate that stops at 2^-20", sum * 2f32.powi(-20)),
        ] {
            let why = why(wrong).unwrap_or_else(|| panic!("{name} at {sum} passes"));
            assert!(why.contains("vs reference"), "{name} at {sum}: {why}");
        }
    }
}

/// A convolution's room is the way its result goes, also around the least value of `silu`, where
/// one side has none.
#[test]
fn a_convolutions_room_by_hand() {
    // One channel, one kept input: products 300 and -300 cancel, and each moves by 300 / 256, so
    // the sum by 2.34. silu(-2.34) = -0.2057, the least is -0.2785, silu(2.34) = 2.137: the nearer
    // side counts.
    let room = conv_slack(&[300.0], &[-300.0], &[1.0, 1.0], (1, 1)).expect("fits");
    assert!((room[0] - 0.278_464_5).abs() < 1e-6, "{room:?}");
    // Each side by itself.
    let ends = conv_ends(&[300.0], &[-300.0], &[1.0, 1.0], (1, 1)).expect("fits")[0];
    assert!(
        (ends[0] - 0.278_464_5).abs() < 1e-6 && (ends[1] - 2.137_9).abs() < 1e-3,
        "{ends:?}"
    );
    // At a large value the result moves with the sum, 200 / 256.
    let room = conv_slack(&[100.0], &[100.0], &[1.0, 1.0], (1, 1)).expect("fits");
    assert!((room[0] - 200.0 / 256.0).abs() < 1e-9, "{room:?}");
    assert_eq!(
        conv_slack(&[0.0], &[0.0], &[1.0, 1.0], (1, 1)).expect("fits"),
        [0.0]
    );
}

/// The word of a whole unit's judge on the results `got` of a convolution's step, over its kept
/// inputs, the new ones and the weights.
fn step_taken(dim: usize, [old, x, w]: [&[f64]; 3], got: &[f64]) -> bool {
    let node = node_of(
        "coral/conv-step",
        &[dim as u64, 3, 0],
        (0..3).map(OpArg::Input).collect(),
    );
    let outputs = [UnitOutput {
        of: OpArg::Body(0),
        elem: Elem::Bf16,
    }];
    let (inputs, bytes) = (
        UnitInputs::of_tensors(&[old, x, w]),
        stored(Elem::Bf16, got),
    );
    let item = UnitItem {
        number: 0,
        inputs,
        stored: vec![&bytes],
    };
    judge(&[node], &outputs, &[item]).expect("judged")[0].right()
}

/// **What vLLM's kernel stores**: each product of two bf16 numbers is a bf16 number, their sum is
/// one of `f32`, and the result is stored as bf16.
fn by_rounded_products(terms: &[f64]) -> f64 {
    let bf16 = |x: f64| Elem::Bf16.get(&Elem::Bf16.encode(x), 0).expect("a number");
    let sum = terms.iter().fold(0.0f32, |sum, t| sum + bf16(*t) as f32);
    bf16(f64::from(sum / (1.0 + (-sum).exp())))
}

/// **Products that nearly cancel, as an H100 stored them**: channels 767 and 1871 of the first
/// layer of Qwen3.6-35B-A3B, inputs of up to 2^42. Each number lies on the side of the farther end,
/// which is as far as its rounded products go; beyond that end, and on the other side, a number is
/// refused.
#[test]
fn a_convolutions_result_goes_as_far_as_the_end_on_its_side() {
    let large = |x: [f64; 4]| x.map(|x| x * 2f64.powi(42));
    let channels = [
        (
            large([-0.390_625, 0.304_687_5, -0.796_875, 0.320_312_5]),
            [
                0.015_625,
                0.023_803_710_937_5,
                0.003_936_767_578_125,
                0.006_225_585_937_5,
            ],
        ),
        (
            large([-0.5, -0.835_937_5, 0.6875, -0.093_75]),
            [
                -0.018_066_406_25,
                -0.034_423_828_125,
                -0.054_443_359_375,
                0.004_211_425_781_25,
            ],
        ),
    ];
    let old: Vec<f64> = (0..3).flat_map(|tap| channels.map(|c| c.0[tap])).collect();
    let (x, w) = (channels.map(|c| c.0[3]), channels.map(|c| c.1).concat());
    let card = channels.map(|(x, w)| by_rounded_products(&[0, 1, 2, 3].map(|i| x[i] * w[i])));
    assert_eq!(card, [67_108_864.0, 411_041_792.0]);
    let right = conv_step(&old, &x, &w, (2, 3)).expect("fits").values;
    assert!(
        right[0] == 27_262_976.0 && right[1].abs() < 1e-9,
        "{right:?}"
    );
    for (y, admitted, what) in [
        (card, true, "the card's"),
        ([right[0], right[1]], true, "the exact ones"),
        ([3.6e8, card[1]], false, "the first above its farther end"),
        ([card[0], 1.3e9], false, "the second above its farther end"),
        ([card[0], -1.0], false, "the second below its nearer end"),
        ([-2e5, card[1]], false, "the first below its nearer end"),
    ] {
        assert_eq!(step_taken(2, [&old, &x, &w], &y), admitted, "{what}");
    }
}

/// **An end counts as it is stored**: products of -52.3, 144.7, -295 and 202.3, whose sum by the
/// kernel's own arithmetic reaches the least value of `silu`. Stored in 16 bits that is a number
/// just beyond it, by more than a unit of the smaller exact result. The next number below is
/// refused.
#[test]
fn a_result_at_an_end_is_rounded_as_it_is_stored() {
    let (x, w) = (
        [-36.0, 195.0, -472.0, 332.0],
        [1.453_125, 0.742_187_5, 0.625, 0.609_375],
    );
    let y = by_rounded_products(&[0, 1, 2, 3].map(|i| x[i] * w[i]));
    let judged = |y: f64| step_taken(1, [&x[..3], &x[3..], &w], &[y]);
    assert!(
        y == -0.279_296_875 && judged(y) && !judged(y - Elem::Bf16.ulp(y.abs())),
        "{y}"
    );
}

/// **At the sizes of a real text** (sums of up to 85 were measured) the kernel's own rounding
/// passes on whichever side it falls, and the nearer end alone refuses it where the sum lies near
/// the least value of `silu`: at 40 and above in some of these rows for sure.
#[test]
fn a_convolution_by_rounded_products_passes_at_real_sizes() {
    let mut rng = Rng(11);
    let bf16 = |x: f64| Elem::Bf16.get(&Elem::Bf16.encode(x), 0).expect("a number");
    for size in [4.0, 16.0, 40.0, 85.0, 1024.0, 1e6, 1e12] {
        let (mut by_the_nearer, mut most) = (0, 0.0f64);
        for _ in 0..4000 {
            let w = [0; 4].map(|_| bf16(0.5 + rng.unit()));
            let mut x = [0; 4].map(|_| bf16((rng.unit() - 0.5) * size));
            let sum: f64 = (0..3).map(|i| x[i] * w[i]).sum();
            x[3] = bf16((4.0 * rng.unit() - 3.0 - sum) / w[3]);
            let y = by_rounded_products(&[0, 1, 2, 3].map(|i| x[i] * w[i]));
            assert!(
                step_taken(1, [&x[..3], &x[3..], &w], &[y]),
                "{x:?} by {w:?}: {y}"
            );
            let right = conv_step(&x[..3], &x[3..], &w, (1, 3))
                .expect("fits")
                .values[0];
            let near = conv_slack(&x[..3], &x[3..], &w, (1, 3)).expect("fits")[0]
                + Elem::Bf16.ulp(right.abs());
            by_the_nearer += usize::from((y - right).abs() > near);
            most = most.max((y - right).abs() / near);
        }
        println!(
            "inputs of up to {}: the nearer end refuses {by_the_nearer} of 4000, the farthest at {most:.2} of it",
            size / 2.0
        );
        assert!(by_the_nearer > 0 || size < 40.0, "{size}");
    }
}

/// The judge's word on `got`, one number a value of `up`, for `gates` that each serve
/// `up.len() / gates.len()` values.
fn gate_taken(gates: &[f64], up: &[f64], got: &[f64]) -> bool {
    let each = up.len() / gates.len();
    let op = node_of(
        "coral/gated-sigmoid",
        &[gates.len() as u64, each as u64, 0],
        vec![OpArg::Input(0), OpArg::Input(1)],
    );
    let v = evaluate(std::slice::from_ref(&op), &[&[gates], &[up]])
        .expect("evaluates")
        .remove(0);
    let rel = crate::judge::ops::entry("coral/gated-sigmoid")
        .expect("in the table")
        .rule
        .at(Elem::Bf16)
        .expect("bf16");
    judge_node_by(
        rel,
        &op.op,
        Elem::Bf16,
        &stored(Elem::Bf16, got),
        &v,
        &[],
        None,
    )
    .admissible
}

/// **The sigmoid gate's judge**: the right kernel is taken, also one that rounds its gate to bf16
/// first; each planted one is refused, for a gate a value and for one gate a row.
#[test]
fn the_judge_refuses_each_planted_gate() {
    let up = [3.0, -5.0, 0.75, 2.0, -1.5, 8.0];
    for gates in [&[1.3, -2.7, 0.4, -6.1, 3.3, -0.9][..], &[-1.3, 2.7][..]] {
        let each = up.len() / gates.len();
        let made = |f: &dyn Fn(usize, f64) -> f64| -> Vec<f64> {
            up.iter()
                .enumerate()
                .map(|(i, u)| f(i / each, *u))
                .collect()
        };
        let bf16 = |x: f64| f64::from(bf16_val(bf16_bits(x as f32)));
        assert!(gate_taken(gates, &up, &made(&|g, u| sigmoid(gates[g]) * u)));
        assert!(
            gate_taken(gates, &up, &made(&|g, u| sigmoid(bf16(gates[g])) * u)),
            "the gate rounded first"
        );
        let next = |g: usize| gates[(g + 1) % gates.len()];
        for (what, wrong) in [
            ("no gate", made(&|_, u| u)),
            ("the gate without its sigmoid", made(&|g, u| gates[g] * u)),
            (
                "the sigmoid of the gate's opposite",
                made(&|g, u| sigmoid(-gates[g]) * u),
            ),
            ("the next one's gate", made(&|g, u| sigmoid(next(g)) * u)),
            (
                "the gate times its sigmoid",
                made(&|g, u| gates[g] * sigmoid(gates[g]) * u),
            ),
            ("the gate alone", made(&|g, _| sigmoid(gates[g]))),
        ] {
            assert!(!gate_taken(gates, &up, &wrong), "{what}, {each} a gate");
        }
    }
}

/// **What the rule accepts beside its units, and no more**: a gate moved by `2^-8` of itself, and
/// an error of `2^-121` of the value.
#[test]
fn a_gate_may_move_and_a_faint_result_may_be_0() {
    let one = |g: f64, got: f64| gate_taken(&[g], &[1.0], &[got]);
    // A gate of 0 stays: 0.5, and two units of 2^-8.
    assert!(one(0.0, 0.5 + 1.0 / 128.0) && !one(0.0, 0.5 + 3.0 / 256.0));
    // A gate of -64 may be 0.25 off: a factor up to e^0.25 = 1.28; the nearer end, 1 - e^-0.25 =
    // 0.22, counts on both sides.
    let at = |by: f64| (-64f64 + by).exp();
    assert!(
        one(-64.0, at(0.19))
            && one(-64.0, at(-0.24))
            && !one(-64.0, at(0.27))
            && !one(-64.0, at(-0.30))
    );
    // e^-83 is over 2^-121, so 0 is wrong there; e^-84 is under it. The value scales the result and
    // the share alike.
    assert!(!one(-83.0, 0.0) && one(-84.0, 0.0) && one(-90.0, 0.0));
    assert!(
        gate_taken(&[-84.0], &[4.0], &[0.0]) && !gate_taken(&[-83.0], &[4.0], &[0.0]),
        "the value scales both"
    );
    assert!(!one(-90.0, 1e-36), "a result that is not faint");
    assert_eq!(
        gate_slack(&[0.0, -3.0], &[1.0; 2], 1).expect("two gates")[0],
        0.0
    );
}

/// **One gate explains all its values**: two values of one row that need gates moved in opposite
/// directions are refused, though a gate of each value's own would explain each.
#[test]
fn a_shared_gate_does_not_move_for_each_value_alone() {
    let apart = [-63.81f64, -64.22].map(f64::exp);
    assert!(gate_taken(&[-64.0; 2], &[1.0; 2], &apart), "a gate each");
    assert!(
        !gate_taken(&[-64.0], &[1.0; 2], &apart),
        "one gate for both"
    );
    // The exact row passes, and 0 where the values are faint.
    assert!(
        gate_taken(&[-64.0], &[1.0; 2], &[(-64f64).exp(); 2])
            && gate_taken(&[-90.0], &[1.0; 2], &[0.0; 2])
    );
}

/// **The room of a square holds whatever the half units' signs are**: over three squares of drawn
/// rows and of equal ones, each number of the inverse times the gate is moved by its half unit, up,
/// down, in turn or by a drawn part. No read and no row of the state is off by more than the room,
/// and some read uses a good part of it.
#[test]
fn the_room_of_a_square_holds_for_every_sign() {
    let h = StepSizes {
        heads: 1,
        v_heads: 1,
        k: 6,
        v: 3,
    };
    let (a_log, bias) = (-4.0, 0.25);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    for alike in [false, true] {
        let mut rng = Rng(9);
        let one = |rng: &mut Rng| {
            (0..h.row_len())
                .map(|_| 2.0 * rng.unit() - 1.0)
                .collect::<Vec<f64>>()
        };
        let first = one(&mut rng);
        let given: Vec<Vec<f64>> = (0..150)
            .map(|_| if alike { first.clone() } else { one(&mut rng) })
            .collect();
        let gates: Vec<[f64; 1]> = (0..150)
            .map(|t| [if alike { 1.0 } else { (t % 5) as f64 - 2.0 }])
            .collect();
        let rows: Vec<DeltaItem<'_>> = given
            .iter()
            .zip(&gates)
            .map(|(qkv, g)| DeltaItem {
                qkv,
                beta: g,
                alpha: g,
            })
            .collect();
        let old: Vec<f64> = (0..h.matrix()).map(|_| rng.unit() - 0.5).collect();
        let room = square_room(Some(&old), &rows, (a_log, bias), (h, 0), EPS).expect("fits");
        assert_eq!(
            (room.reads.len(), room.state.len()),
            (150 * h.v, h.matrix())
        );
        // The run with each number of G moved by `sign` half units: a row's own step, and what the
        // moved numbers of its square add to it.
        let moved = |sign: &mut dyn FnMut(usize, usize, usize) -> f64| {
            let (mut state, mut out) = (old.clone(), Vec::new());
            for (at, square) in rows.chunks(SQUARE).enumerate() {
                let n = square.len();
                let key: Vec<_> = square
                    .iter()
                    .map(|r| h.of_head(r.qkv, 0, true, EPS))
                    .collect();
                let kept: Vec<f64> = square
                    .iter()
                    .map(|r| -a_log.exp() * softplus(r.alpha[0] + bias))
                    .collect();
                let fade = |s: usize, t: usize| kept[t + 1..=s].iter().sum::<f64>().exp();
                let write: Vec<_> = square.iter().map(|r| sigmoid(r.beta[0])).collect();
                // A row of the inverse after the rows above it.
                let mut g: Vec<Vec<f64>> = Vec::new();
                for s in 0..n {
                    let mut row = vec![0.0; n];
                    row[s] = 1.0;
                    for (t, above) in g.iter().enumerate() {
                        let by = write[s] * fade(s, t) * dot(&key[s], &key[t]);
                        row.iter_mut()
                            .zip(above)
                            .for_each(|(x, above)| *x -= by * above);
                    }
                    g.push(row);
                }
                let start = state.clone();
                let left = |t: usize, e: usize| {
                    square[t].qkv[2 * h.k + e]
                        - kept[..=t].iter().sum::<f64>().exp()
                            * dot(&start[e * h.k..][..h.k], &key[t])
                };
                for s in 0..n {
                    let by = kept[s].exp();
                    state.iter_mut().for_each(|x| *x *= by);
                    for (e, row) in state.chunks_mut(h.k).enumerate() {
                        let g = |t: usize| {
                            let x = g[s][t] * write[t];
                            x + sign(at * SQUARE + s, t, e) * half_unit(x)
                        };
                        let new = (0..=s)
                            .map(g)
                            .enumerate()
                            .map(|(t, g)| g * left(t, e))
                            .sum::<f64>();
                        row.iter_mut().zip(&key[s]).for_each(|(x, k)| *x += new * k);
                    }
                    let query = h.of_head(square[s].qkv, 0, false, EPS);
                    out.push(
                        state
                            .chunks(h.k)
                            .map(|row| dot(row, &query) / (h.k as f64).sqrt())
                            .collect::<Vec<_>>(),
                    );
                }
            }
            (out, state)
        };
        let (right, end) = moved(&mut |_, _, _| 0.0);
        // The same as row by row.
        let mut by_rows = old.clone();
        for (t, row) in rows.iter().enumerate() {
            let (new, out) = step_of(&by_rows, row, &[a_log], &[bias], h, EPS).expect("a step");
            assert!(
                out.values
                    .iter()
                    .zip(&right[t])
                    .all(|(a, b)| (a - b).abs() < 1e-12),
                "row {t}"
            );
            by_rows = new.values;
        }
        let mut drawn = Rng(4);
        let (mut most, mut of_state) = (0f64, 0f64);
        let signs: [&mut dyn FnMut(usize, usize, usize) -> f64; 4] = [
            &mut |_, _, _| 1.0,
            &mut |_, _, _| -1.0,
            &mut |_, _, _| 2.0 * drawn.unit() - 1.0,
            &mut |s, t, _| {
                if (s + t) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                }
            },
        ];
        for sign in signs {
            let (out, state) = moved(sign);
            for t in 0..150 {
                for e in 0..h.v {
                    let off = (out[t][e] - right[t][e]).abs();
                    assert!(
                        off <= room.reads[t * h.v + e] * (1.0 + 1e-9),
                        "row {t}, entry {e}: {off} over {}",
                        room.reads[t * h.v + e]
                    );
                    most = most.max(off / room.reads[t * h.v + e]);
                }
            }
            for (i, (a, b)) in state.iter().zip(&end).enumerate() {
                let off = (a - b).abs();
                assert!(
                    off <= room.state[i] * (1.0 + 1e-9),
                    "number {i} of the state: {off} over {}",
                    room.state[i]
                );
                of_state = of_state.max(off / room.state[i]);
            }
        }
        println!("alike {alike}: at most {most:.3} of a read's room was used and {of_state:.3} of the state's");
        assert!(
            most > 0.2 && of_state > 0.02,
            "{most}, {of_state}: the room is far wider than what a sign can do"
        );
    }
    assert!(square_room(None, &[], (0.0, 0.0), (h, 0), EPS)
        .expect("no row")
        .reads
        .is_empty());
    assert!(square_room(Some(&[1.0]), &[], (0.0, 0.0), (h, 1), EPS).is_err());
}

/// **A row that forgets everything loses nothing of the rows behind it**: a forget gate of 1e30 and
/// one that is only large enough leave the same room, number by number. A decay taken as the
/// difference of two sums would give the rows behind the large one no decay at all.
#[test]
fn the_room_behind_a_very_large_gate_is_that_of_a_large_one() {
    let h = StepSizes {
        heads: 1,
        v_heads: 1,
        k: 6,
        v: 3,
    };
    let mut rng = Rng(21);
    let given: Vec<f64> = (0..h.row_len()).map(|_| 2.0 * rng.unit() - 1.0).collect();
    let of = |gate: f64| {
        let gates: Vec<[f64; 1]> = (0..70).map(|t| [if t == 9 { gate } else { 1.0 }]).collect();
        let rows: Vec<_> = gates
            .iter()
            .map(|g| DeltaItem {
                qkv: &given,
                beta: &[1.0],
                alpha: g,
            })
            .collect();
        square_room(None, &rows, (-1.0, 0.0), (h, 0), EPS).expect("fits")
    };
    let (large, very) = (of(1e4), of(1e30));
    assert!(large.reads[10 * h.v..].iter().any(|x| *x > 0.0));
    assert_eq!(large, very);
}
