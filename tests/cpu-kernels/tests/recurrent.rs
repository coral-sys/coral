//! The kernels of the layers that carry a state from step to step, each run alone on a memory of
//! its own. The right values come from a second program below, written in the order of the model
//! authors' code and in plain loops. Every planted mistake must give other values.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_cpu_kernels::{catalog, codes, table, TARGET};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::kernel::*;
use coral_simulated_driver::device::{ArgKind, DeviceMem, KernelArg, OutOfRange};

/// Rows of the store, and the numbers each test uses.
const STORE: usize = 6;
const REQUESTS: usize = 4;
const HEADS: usize = 2;
const V_HEADS: usize = 4;
const K: usize = 3;
const V: usize = 5;
const FUSED: usize = 2 * HEADS * K + V_HEADS * V;
const MATRICES: usize = V_HEADS * V * K;
const DIM: usize = 7;
const TAPS: usize = 3;

/// Made-up numbers in `[-1, 1)`, each an f32.
fn some(n: usize, seed: u64) -> Vec<f64> {
    let mut z = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        f64::from((z >> 40) as f32 / 8_388_608.0 - 1.0)
    };
    (0..n).map(|_| next()).collect()
}

/// The device's memory with buffers of f32 numbers and of i32 numbers.
struct Memory(DeviceMem);

impl Memory {
    fn new() -> Memory {
        Memory(DeviceMem::new())
    }

    fn put(&mut self, bytes: &[u8]) -> KernelArg {
        let at = self.0.alloc(bytes.len()).expect("room");
        self.0.write(at, bytes).expect("inside");
        KernelArg {
            kind: ArgKind::Ptr,
            word: at,
            width: 8,
        }
    }

    fn floats(&mut self, x: &[f64]) -> KernelArg {
        self.put(
            &x.iter()
                .flat_map(|x| (*x as f32).to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    }

    fn ints(&mut self, x: &[i32]) -> KernelArg {
        self.put(&x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    fn read(&self, at: &KernelArg, n: usize) -> Vec<f64> {
        let bytes = self.0.read(at.word, 4 * n).expect("inside");
        bytes
            .chunks_exact(4)
            .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()
    }
}

/// Runs kernel `name` over `rows` rows, with `words` after the buffers.
fn launch(
    m: &mut Memory,
    name: &str,
    rows: usize,
    buffers: &[&KernelArg],
    words: &[usize],
) -> Result<(), OutOfRange> {
    let digest = codes()
        .find(|c| c.name == name)
        .expect("a kernel of this name")
        .digest();
    let mut args: Vec<KernelArg> = buffers
        .iter()
        .map(|b| KernelArg {
            kind: b.kind,
            word: b.word,
            width: b.width,
        })
        .collect();
    args.extend(words.iter().map(|w| KernelArg {
        kind: ArgKind::Scalar,
        word: *w as u64,
        width: 8,
    }));
    let run = table()
        .expect("distinct digests")
        .get(&digest)
        .expect("the device has the kernel");
    run([rows as u32, 1, 1], [1; 3], &args, &mut m.0)
}

/// The rows a step reads and writes, and which requests have a state.
#[derive(Clone, Copy)]
struct Rows {
    from: [i32; REQUESTS],
    to: [i32; REQUESTS],
    started: [i32; REQUESTS],
}

/// Request 3 is none: it names row 0 twice.
const ONE: Rows = Rows {
    from: [1, 3, 5, 0],
    to: [2, 4, 1, 0],
    started: [1, 1, 1, 0],
};

/// What the gated delta step reads beside the state.
struct Step {
    qkv: Vec<f64>,
    beta: Vec<f64>,
    alpha: Vec<f64>,
}

/// The step's gates of the layer: one number a value head each.
fn layer() -> (Vec<f64>, Vec<f64>) {
    (some(V_HEADS, 90), some(V_HEADS, 91))
}

impl Step {
    fn new(seed: u64) -> Step {
        let of = |n, s| some(REQUESTS * n, seed * 10 + s);
        Step {
            qkv: of(FUSED, 1),
            beta: of(V_HEADS, 2),
            alpha: of(V_HEADS, 3),
        }
    }
}

/// Runs one step over `store`: its rows after the step, and the results over rows that held `7`.
fn gated_delta(store: &[f64], step: &Step, at: Rows) -> (Vec<f64>, Vec<f64>) {
    let mut m = Memory::new();
    let (a_log, dt_bias) = layer();
    let b = [
        m.floats(&step.qkv),
        m.floats(&step.beta),
        m.floats(&step.alpha),
        m.floats(&a_log),
        m.floats(&dt_bias),
        m.floats(store),
        m.ints(&at.from),
        m.ints(&at.to),
        m.ints(&at.started),
        m.floats(&[7.0; REQUESTS * V_HEADS * V]),
    ];
    let b: Vec<&KernelArg> = b.iter().collect();
    launch(
        &mut m,
        "gated_delta",
        REQUESTS,
        &b,
        &[HEADS, V_HEADS, K, V, 1, 1_000_000],
    )
    .expect("inside every buffer");
    (
        m.read(b[5], store.len()),
        m.read(b[9], REQUESTS * V_HEADS * V),
    )
}

/// **The step in the authors' order**: a head's state as `K` by `V`, one operation after the other.
/// `state` and the result are stored by value, then key.
fn by_hand(state: &[f64], step: &Step, r: usize) -> (Vec<f64>, Vec<f64>) {
    planted(state, step, r, None)
}

/// A mistake that a kernel of the step can make, beside a wrong state.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault {
    /// The result is read from the state before the step.
    OldRead,
    /// The state is read by key, then value.
    ByKey,
    /// The memory is read before the decay.
    LateDecay,
    /// The memory is not subtracted from the new value.
    NotSubtracted,
    /// The key heads serve the value heads in turn, not in blocks.
    InTurn,
    /// The two gates `alpha` and `beta` are taken for one another.
    Swapped,
}
const FAULTS: [Fault; 6] = [
    Fault::OldRead,
    Fault::ByKey,
    Fault::LateDecay,
    Fault::NotSubtracted,
    Fault::InTurn,
    Fault::Swapped,
];

/// `by_hand` with a planted mistake.
fn planted(state: &[f64], step: &Step, r: usize, fault: Option<Fault>) -> (Vec<f64>, Vec<f64>) {
    let is = |f| fault == Some(f);
    let (alpha, beta) = if is(Fault::Swapped) {
        (&step.beta, &step.alpha)
    } else {
        (&step.alpha, &step.beta)
    };
    let (a_log, dt_bias) = layer();
    let row = &step.qkv[r * FUSED..(r + 1) * FUSED];
    let (mut new, mut out) = (vec![0.0; MATRICES], vec![0.0; V_HEADS * V]);
    for h in 0..V_HEADS {
        let head = if is(Fault::InTurn) {
            h % HEADS
        } else {
            h / (V_HEADS / HEADS)
        };
        let norm = |x: &[f64]| (x.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
        let (q, k) = (&row[head * K..][..K], &row[(HEADS + head) * K..][..K]);
        let softplus = (1.0 + (alpha[r * V_HEADS + h] + dt_bias[h]).exp()).ln();
        let decay = (-a_log[h].exp() * softplus).exp();
        let beta = 1.0 / (1.0 + (-beta[r * V_HEADS + h]).exp());
        let at = |i: usize, e: usize| (h * V + e) * K + i;
        let old = |i: usize, e: usize| {
            state[if is(Fault::ByKey) {
                (h * K + i) * V + e
            } else {
                at(i, e)
            }]
        };
        let (kept, asked) = (
            if is(Fault::LateDecay) { 1.0 } else { decay },
            !is(Fault::NotSubtracted),
        );
        for e in 0..V {
            let memory: f64 = (0..K)
                .filter(|_| asked)
                .map(|i| old(i, e) * kept * k[i] / norm(k))
                .sum();
            let delta = (row[2 * HEADS * K + h * V + e] - memory) * beta;
            for i in 0..K {
                new[at(i, e)] = old(i, e) * decay + k[i] / norm(k) * delta;
                let read = if is(Fault::OldRead) {
                    old(i, e)
                } else {
                    new[at(i, e)]
                };
                out[h * V + e] += read * q[i] / norm(q) / (K as f64).sqrt();
            }
        }
    }
    (new, out)
}

fn near(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5)
}

/// Row `i` of rows of `n` numbers.
fn row(x: &[f64], i: i32, n: usize) -> &[f64] {
    &x[i as usize * n..][..n]
}

/// **Two steps in a row carry each request's state**: the second one reads the row that the first
/// one wrote, and writes the row that is free.
#[test]
fn two_steps_carry_each_requests_state() {
    let store = some(STORE * MATRICES, 5);
    let (one, two) = (Step::new(1), Step::new(2));
    let (after, out) = gated_delta(&store, &one, ONE);
    let back = Rows {
        from: ONE.to,
        to: [3, 1, 2, 0],
        ..ONE
    };
    let (end, last) = gated_delta(&after, &two, back);
    for r in 0..3 {
        let (s1, o1) = by_hand(row(&store, ONE.from[r], MATRICES), &one, r);
        assert!(
            near(row(&after, ONE.to[r], MATRICES), &s1)
                && near(row(&out, r as i32, V_HEADS * V), &o1),
            "step 1, {r}"
        );
        let (s2, o2) = by_hand(&s1, &two, r);
        assert!(
            near(row(&end, back.to[r], MATRICES), &s2)
                && near(row(&last, r as i32, V_HEADS * V), &o2),
            "step 2, {r}"
        );
        // A state that is not carried, and another request's.
        assert!(
            !near(&by_hand(row(&store, ONE.from[r], MATRICES), &two, r).1, &o2),
            "request {r} without its first step"
        );
        assert!(
            !near(
                &by_hand(row(&after, ONE.to[(r + 1) % 3], MATRICES), &two, r).1,
                &o2
            ),
            "request {r} on another state"
        );
    }
    // Row 0 belongs to nobody, and request 3 is none: nothing is written for it.
    assert_eq!(row(&after, 0, MATRICES), row(&store, 0, MATRICES));
    assert_eq!(row(&out, 3, V_HEADS * V), [7.0; V_HEADS * V]);
}

/// **One step worked out by hand**: one head, key and value of 2, S = [2, 1], [0, 2] (rows are
/// values), q = (1, 1), k = (1, 0), v = (1, 3), and both gates' factors one half.
#[test]
fn the_words_example_of_a_step() {
    let mut m = Memory::new();
    let b = [
        m.floats(&[1.0, 1.0, 1.0, 0.0, 1.0, 3.0]),
        m.floats(&[0.0]),
        m.floats(&[0.0]),
        m.floats(&[0.0]),
        m.floats(&[0.0]),
        m.floats(&[9.0, 9.0, 9.0, 9.0, 2.0, 1.0, 0.0, 2.0]),
        m.ints(&[1]),
        m.ints(&[1]),
        m.ints(&[1]),
        m.floats(&[7.0; 2]),
    ];
    let b: Vec<&KernelArg> = b.iter().collect();
    launch(&mut m, "gated_delta", 1, &b, &[1, 1, 2, 2, 1, 1_000_000]).expect("inside every buffer");
    assert!(near(
        &m.read(b[5], 8),
        &[9.0, 9.0, 9.0, 9.0, 1.0, 0.5, 1.5, 1.0]
    ));
    assert!(near(&m.read(b[9], 2), &[0.75, 1.25]));
}

/// **Each planted mistake of a step gives another state or another result**, for every request. A
/// result read from the old state leaves the new state right, so both are compared.
#[test]
fn a_planted_mistake_of_the_step_shows() {
    let (store, step) = (some(STORE * MATRICES, 11), Step::new(6));
    let (after, out) = gated_delta(&store, &step, ONE);
    for r in 0..3 {
        let old = row(&store, ONE.from[r], MATRICES);
        let shows = |fault| {
            let (s, o) = planted(old, &step, r, fault);
            (
                !near(row(&after, ONE.to[r], MATRICES), &s),
                !near(row(&out, r as i32, V_HEADS * V), &o),
            )
        };
        assert_eq!(shows(None), (false, false), "request {r}");
        for fault in FAULTS {
            assert_eq!(
                shows(Some(fault)),
                (fault != Fault::OldRead, true),
                "request {r}: {fault:?}"
            );
        }
    }
}

/// **A request without a state starts from zeros**, whatever its row still holds from the request
/// before; and one state may be read by two requests, also while a third one writes over it.
#[test]
fn a_first_step_starts_from_zeros() {
    let (store, step) = (some(STORE * MATRICES, 6), Step::new(3));
    let first = Rows {
        started: [1, 0, 1, 0],
        ..ONE
    };
    let (after, out) = gated_delta(&store, &step, first);
    let nowhere = Rows {
        from: [1, 9000, 5, 0],
        ..first
    };
    assert_eq!(
        gated_delta(&store, &step, nowhere),
        (after.clone(), out.clone()),
        "its old row is not read"
    );
    let (s, o) = by_hand(&[0.0; MATRICES], &step, 1);
    assert!(near(row(&after, ONE.to[1], MATRICES), &s) && near(row(&out, 1, V_HEADS * V), &o));
    let (_, stale) = by_hand(row(&store, ONE.from[1], MATRICES), &step, 1);
    assert!(!near(&stale, &o), "the row's old state would show");
    let shared = Rows {
        from: [1, 1, 5, 0],
        to: [2, 4, 1, 0],
        started: [1, 1, 1, 0],
    };
    let (after, _) = gated_delta(&store, &step, shared);
    for r in 0..3 {
        let (s, _) = by_hand(row(&store, shared.from[r], MATRICES), &step, r);
        assert!(
            near(row(&after, shared.to[r], MATRICES), &s),
            "request {r} read a row that was written"
        );
    }
}

/// Runs one convolution step over `store`: its rows after the step, and the results over rows that
/// held `7`.
fn short_conv(store: &[f64], x: &[f64], w: &[f64], at: Rows) -> (Vec<f64>, Vec<f64>) {
    let mut m = Memory::new();
    let b = [
        m.floats(x),
        m.floats(w),
        m.floats(store),
        m.ints(&at.from),
        m.ints(&at.to),
        m.ints(&at.started),
        m.floats(&[7.0; REQUESTS * DIM]),
    ];
    let b: Vec<&KernelArg> = b.iter().collect();
    launch(&mut m, "short_conv", REQUESTS, &b, &[DIM, TAPS]).expect("inside every buffer");
    (m.read(b[2], store.len()), m.read(b[6], REQUESTS * DIM))
}

/// **Two convolution steps**: each result is `silu` of the weighted last four inputs, and the kept
/// inputs move by one, bit for bit.
#[test]
fn two_convolution_steps_keep_the_last_inputs() {
    let (store, w) = (some(STORE * DIM * TAPS, 7), some(DIM * (TAPS + 1), 8));
    let (x1, x2) = (some(REQUESTS * DIM, 9), some(REQUESTS * DIM, 10));
    let at = Rows {
        started: [1, 1, 0, 0],
        ..ONE
    };
    let (after, y1) = short_conv(&store, &x1, &w, at);
    let nowhere = Rows {
        from: [1, 3, 9000, 0],
        ..at
    };
    assert_eq!(
        short_conv(&store, &x1, &w, nowhere),
        (after.clone(), y1.clone()),
        "request 2's old row is not read"
    );
    let back = Rows {
        from: at.to,
        to: [3, 1, 2, 0],
        started: [1, 1, 1, 0],
    };
    let (end, y2) = short_conv(&after, &x2, &w, back);
    let silu = |x: f64| x / (1.0 + (-x).exp());
    for r in 0..3 {
        for c in 0..DIM {
            // The channel's inputs, the oldest first: the kept ones (zeros for request 2, whose
            // first step this is), then both rows.
            let old = |i: usize| {
                if at.started[r] == 0 {
                    0.0
                } else {
                    row(&store, at.from[r], DIM * TAPS)[i * DIM + c]
                }
            };
            let all = [old(0), old(1), old(2), x1[r * DIM + c], x2[r * DIM + c]];
            let sum =
                |h: &[f64]| -> f64 { h.iter().zip(&w[c * (TAPS + 1)..]).map(|(h, w)| h * w).sum() };
            assert!(
                (y1[r * DIM + c] - silu(sum(&all[..4]))).abs() < 1e-6,
                "step 1, request {r}, channel {c}"
            );
            assert!(
                (y2[r * DIM + c] - silu(sum(&all[1..]))).abs() < 1e-6,
                "step 2, request {r}, channel {c}"
            );
            let kept = |x: &[f64], to: i32| {
                (0..TAPS)
                    .map(|i| row(x, to, DIM * TAPS)[i * DIM + c])
                    .collect::<Vec<_>>()
            };
            assert_eq!(kept(&after, at.to[r]), all[1..4], "kept after step 1");
            assert_eq!(kept(&end, back.to[r]), all[2..], "kept after step 2");
            if at.started[r] == 0 {
                let stale = [0, 1, 2].map(|i| row(&store, at.from[r], DIM * TAPS)[i * DIM + c]);
                let stale = [stale[0], stale[1], stale[2], all[3]];
                assert!(
                    (sum(&stale) - sum(&all[..4])).abs() > 1e-6,
                    "channel {c}: the row's old inputs would show"
                );
            }
            // The kept rows read channel by channel, as an older build stores them.
            let turned = [0, 1, 2].map(|i| {
                if at.started[r] == 0 {
                    0.0
                } else {
                    row(&store, at.from[r], DIM * TAPS)[c * TAPS + i]
                }
            });
            let by_channel = [turned[0], turned[1], turned[2], all[3]];
            assert!(
                at.started[r] == 0 || (sum(&by_channel) - sum(&all[..4])).abs() > 1e-6,
                "request {r}, channel {c}"
            );
            // The inputs in another order, or one late, give another sum.
            for wrong in [
                [all[1], all[0], all[2], all[3]],
                [all[2], all[1], all[0], all[3]],
                [all[0], all[0], all[1], all[2]],
            ] {
                assert!(
                    at.started[r] == 0 || (sum(&wrong) - sum(&all[..4])).abs() > 1e-6,
                    "request {r}, channel {c}: {wrong:?}"
                );
            }
        }
    }
    assert_eq!(row(&y1, 3, DIM), [7.0; DIM], "request 3 is none");
    assert_eq!(row(&after, 0, DIM * TAPS), row(&store, 0, DIM * TAPS));
}

/// Which rows two requests name, and the count of result rows there is room for.
type Bad = ([i32; 2], [i32; 2], usize);

/// Launches that name a place outside the memory in their second row, whose first row is right: a
/// row past the store, a negative one, and a result past its buffer.
const OUTSIDE: [Bad; 5] = [
    ([1, 1], [2, 9000], 2),
    ([1, 9000], [2, 3], 2),
    ([1, -1], [2, 3], 2),
    ([1, 1], [2, -1], 2),
    ([1, 1], [2, 3], 1),
];

/// `launch` is refused, and buffer `store` and buffer `out` hold what they held.
fn refused(
    m: &mut Memory,
    name: &str,
    b: &[KernelArg],
    [store, out]: [(usize, usize); 2],
    words: &[usize],
) {
    let b: Vec<&KernelArg> = b.iter().collect();
    let held = |m: &Memory| [store, out].map(|(i, n)| m.read(b[i], n));
    let before = held(m);
    assert!(
        launch(m, name, 2, &b, words).is_err(),
        "{name} with {words:?}"
    );
    assert_eq!(held(m), before, "{name} wrote and was refused");
}

/// A row number past the store or a negative one, a result past its buffer, and words that no step
/// has are refused, and nothing is written, not even for a request before the bad one.
#[test]
fn a_refused_launch_writes_nothing() {
    let (conv, state) = (some(4 * DIM * TAPS, 3), some(4 * MATRICES, 4));
    let (right, step) = ([HEADS, V_HEADS, K, V, 1, 1_000_000], Step::new(4));
    let (a_log, dt_bias) = layer();
    let delta = |m: &mut Memory, (from, to, room): Bad, words: &[usize]| {
        let b = [
            m.floats(&step.qkv),
            m.floats(&step.beta),
            m.floats(&step.alpha),
            m.floats(&a_log),
            m.floats(&dt_bias),
            m.floats(&state),
            m.ints(&from),
            m.ints(&to),
            m.ints(&[1; 2]),
            m.floats(&vec![7.0; room * V_HEADS * V]),
        ];
        refused(
            m,
            "gated_delta",
            &b,
            [(5, state.len()), (9, room * V_HEADS * V)],
            words,
        );
    };
    let mut m = Memory::new();
    for (from, to, room) in OUTSIDE {
        let b = [
            m.floats(&some(2 * DIM, 1)),
            m.floats(&some(DIM * (TAPS + 1), 2)),
            m.floats(&conv),
            m.ints(&from),
            m.ints(&to),
            m.ints(&[1; 2]),
            m.floats(&vec![7.0; room * DIM]),
        ];
        refused(
            &mut m,
            "short_conv",
            &b,
            [(2, conv.len()), (6, room * DIM)],
            &[DIM, TAPS],
        );
        delta(&mut m, (from, to, room), &right);
    }
    // Heads that do not divide, no head, no key, and an epsilon over nothing.
    for (at, word) in [(0, 3), (0, 0), (1, 0), (2, 0), (5, 0)] {
        let mut words = right;
        words[at] = word;
        delta(&mut m, ([1, 1], [2, 3], 2), &words);
    }
    let b = [
        m.floats(&some(6, 5)),
        m.floats(&some(12, 6)),
        m.floats(&[7.0; 6]),
    ];
    refused(&mut m, "gated_sigmoid", &b, [(1, 12), (2, 6)], &[3, 2]);
    refused(&mut m, "gated_sigmoid", &b, [(1, 12), (2, 6)], &[3, 0]);
}

/// Two rows of four gates, all different, from -4 to 4, each gate for two numbers.
const GATES: [f64; 8] = [-4.0, -2.5, -1.0, -0.25, 0.5, 1.5, 2.75, 4.0];
const UP: [f64; 16] = [
    3.0, 5.0, -2.0, 4.0, 1.5, -6.0, 2.0, 7.0, -3.0, 1.0, 8.0, 2.5, -1.0, 6.0, 4.5, -5.0,
];

/// The numbers of `UP`, each times `scale` of its gate; `turn` takes the gates of another row.
fn gated(turn: usize, scale: impl Fn(f64) -> f64) -> Vec<f64> {
    UP.iter()
        .enumerate()
        .map(|(i, u)| u * scale(GATES[(i / 2 + turn) % 8]))
        .collect()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `x` is what the sigmoid gate gives for `GATES` and `UP`, and no planted gate gives it.
fn is_gated(x: &[f64]) {
    assert!(near(x, &gated(0, sigmoid)));
    let planted = [
        ("silu", gated(0, |g| g * sigmoid(g))),
        ("no gate", gated(0, |_| 1.0)),
        ("another row's gate", gated(4, sigmoid)),
        ("the next gate", gated(1, sigmoid)),
        ("one minus the gate", gated(0, |g| 1.0 - sigmoid(g))),
    ];
    for (name, wrong) in planted {
        assert!(!near(x, &wrong), "{name}");
    }
}

/// **The sigmoid gate** on gates between -4 and 4, and at its ends: at gate 0 half of the number,
/// far up all, far down nothing.
#[test]
fn the_sigmoid_gate_by_hand() {
    let mut m = Memory::new();
    let mut run = |gate: &[f64], up: &[f64], words: &[usize]| {
        let b = [m.floats(gate), m.floats(up), m.floats(&vec![7.0; up.len()])];
        launch(
            &mut m,
            "gated_sigmoid",
            gate.len() / words[0],
            &b.iter().collect::<Vec<_>>(),
            words,
        )
        .expect("inside every buffer");
        m.read(&b[2], up.len())
    };
    is_gated(&run(&GATES, &UP, &[4, 2]));
    let ends = run(
        &[0.0, 40.0, -200.0],
        &[3.0, 5.0, 3.0, 5.0, 3.0, 5.0],
        &[1, 2],
    );
    assert!(near(&ends, &[1.5, 2.5, 3.0, 5.0, 0.0, 0.0]));
}

/// The contract that the catalog makes for the sigmoid gate, with a value of `len` numbers a row.
fn sigmoid_contract(len: u64) -> Option<BuiltWire> {
    let id = |n| NodeIdWire {
        base: NodeIxWire(n),
        sub: 0,
    };
    let row = |id: &str, words| RegisteredSpecWire {
        id: id.into(),
        attributes: words,
    };
    let policy = PolicyWire {
        ops: vec![row("coral/gated-sigmoid", vec![4, 2, 1])],
        codecs: vec![row("coral/f32", vec![])],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let inputs = vec![id(1), id(2)];
    let op = NeedOpWire {
        node: id(9),
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        inputs,
        op: 0,
        len,
    };
    let need = NeedWire {
        policy: &policy,
        leaves: &[],
        target: TARGET.to_string(),
        ops: vec![op],
        bucket: BatchBucketWire {
            requests: 4,
            tokens: 4,
        },
        max_picked_tokens: 4,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: None,
        params: vec![("rows".to_string(), ParamIxWire(0))],
        rank: 0,
        device: 0,
        ranks: vec![0],
    };
    catalog().select(&need).map(|p| p.built).ok()
}

/// **The sigmoid gate's contract launches its kernel with the gate, the number and the result in
/// the kernel's order**, and room for each.
#[test]
fn the_sigmoid_gates_contract_runs_its_kernel() {
    let k = sigmoid_contract(8).expect("a contract");
    let of = |t: &[TargetWire]| t.iter().map(|t| t.node.base.0).collect::<Vec<_>>();
    assert_eq!(
        (of(&k.binding.inputs), of(&k.binding.outputs)),
        (vec![1, 2], vec![9])
    );
    let bytes: Vec<_> = k
        .buffers
        .iter()
        .map(|b| (b.role.as_str(), b.bytes))
        .collect();
    assert_eq!(
        bytes,
        [("gate", Some(64)), ("up", Some(128)), ("out", Some(128))]
    );
    let l = &k.contract.events[0].launches[0];
    let mut m = Memory::new();
    // The class has four rows: the case's two, twice.
    let b = [
        m.floats(&[GATES, GATES].concat()),
        m.floats(&[UP, UP].concat()),
        m.floats(&[7.0; 32]),
    ];
    let args: Vec<KernelArg> = l
        .args
        .iter()
        .map(|a| match a {
            ArgWire::Ptr { buffer, offset } => {
                let b = &b[buffer.0 as usize];
                KernelArg {
                    kind: b.kind,
                    word: b.word + offset.linear.constant as u64,
                    width: b.width,
                }
            }
            ArgWire::Scalar { value, width } => KernelArg {
                kind: ArgKind::Scalar,
                word: value.linear.constant as u64,
                width: *width as u8,
            },
            other => panic!("no {other:?} here"),
        })
        .collect();
    let digest: [u8; 32] = l.digest.clone().try_into().expect("a digest");
    let kernel = table()
        .expect("distinct digests")
        .get(&digest)
        .expect("the contract's own kernel");
    let grid = [0, 1, 2].map(|i| l.grid[i].linear.constant as u32);
    kernel(grid, [1; 3], &args, &mut m.0).expect("inside every buffer");
    m.read(&b[2], 32).chunks(16).for_each(is_gated);
    assert!(sigmoid_contract(4).is_none(), "a value of another length");
}
