use super::super::shown::{all_shown, Made};
use super::*;
use crate::judge::stored::Elem;
use crate::oracle::dense::rms_norm;
use crate::oracle::recurrent::{
    conv_shift, conv_slack, conv_step, gated_delta, gated_delta_read, read_slack,
    DeltaItem as Token,
};
use crate::oracle::{Op, OpArg, OpNode, Term};
use crate::policy::{rule, Size};
use crate::unit::{judge, UnitInputs, UnitItem, UnitOutput};

/// Fewer and narrower heads than a model's; the rates and biases of no two alike, one head fading
/// by a thousandth a row.
const WORDS: [u64; 7] = [2, 4, 32, 32, 1, 1_000_000, 0];
const RATES: [f64; 4] = [-6.0, -1.0, -0.25, 0.5];
const BIASES: [f64; 4] = [-0.75, 0.5, -0.25, 0.375];
const EPS: (u64, u64) = (1, 1_000_000);
const CONV: [u64; 3] = [64, 3, 0];

fn step() -> Made {
    let (f32, bf16) = ((Elem::F32, None), (Elem::Bf16, None));
    let weight = |w: &[f64]| (Elem::Bf16, Some(w.to_vec()));
    let ports = vec![
        f32,
        bf16.clone(),
        bf16.clone(),
        bf16,
        weight(&RATES),
        weight(&BIASES),
    ];
    Made {
        id: "coral/gated-delta",
        words: WORDS[..6].to_vec(),
        ports,
        out: Elem::F32,
        largest: None,
    }
}

fn convolution(id: &'static str, words: &[u64], out: Elem) -> Made {
    let weight = plain(900, 2, 64 * 4);
    let ports = vec![
        (Elem::Bf16, None),
        (Elem::Bf16, None),
        (Elem::Bf16, Some(weight)),
    ];
    Made {
        id,
        words: words.to_vec(),
        ports,
        out,
        largest: None,
    }
}

/// The lost epsilon shows in the short key alone.
#[test]
fn the_steps_rows_show_its_mistakes() {
    let shown = all_shown(&step(), &[]);
    let rows: Vec<&str> = shown
        .rows
        .iter()
        .map(|r| r.0.as_str())
        .filter(|r| shown.refuses(r, "no-epsilon"))
        .collect();
    assert_eq!(rows, ["short-key"]);
}

#[test]
fn the_reads_rows_show_its_mistakes() {
    let ports = vec![(Elem::F32, None), (Elem::Bf16, None)];
    all_shown(
        &Made {
            id: "coral/gated-delta-read",
            words: WORDS.to_vec(),
            ports,
            out: Elem::Bf16,
            largest: None,
        },
        &[],
    );
}

#[test]
fn the_convolutions_rows_show_its_mistakes() {
    all_shown(&convolution("coral/conv-step", &CONV, Elem::Bf16), &[]);
    let mut shift = convolution("coral/conv-shift", &CONV[..2], Elem::Bf16);
    shift.ports.pop();
    all_shown(&shift, &[]);
}

/// **A layer that keeps its state, or what it takes in, in 16 bits (f16) overflows in the row of
/// the largest numbers and in no other**: there each port that a row fills with a state, with keys
/// and values or with an input has numbers past 65,520. 32 bits hold them and the squares of a
/// key's. That a right step passes the row is asked above, with those of all rows.
#[test]
fn the_largest_rows_show_a_state_kept_in_16_bits() {
    let read = Made {
        ports: vec![(Elem::F32, None), (Elem::Bf16, None)],
        id: "coral/gated-delta-read",
        words: WORDS.to_vec(),
        out: Elem::Bf16,
        largest: None,
    };
    let of_steps = delta(&WORDS[..6], &step()).expect("rows");
    let of_reads = super::read(&WORDS, &read).expect("rows");
    let of_convolutions =
        conv(&CONV, &convolution("coral/conv-step", &CONV, Elem::Bf16)).expect("rows");
    for (name, sets) in [
        ("a step", of_steps),
        ("a read", of_reads),
        ("a convolution", of_convolutions),
    ] {
        let rows: Vec<&InputCase> = sets.iter().flat_map(|set| &set.cases).collect();
        assert_eq!(
            rows.iter().filter(|r| r.name == "large").count(),
            1,
            "{name}"
        );
        for row in rows {
            for port in [0, 1] {
                let most = row.items.iter().flat_map(|item| match &item[port] {
                    PortNumbers::Of(x) => x.as_slice(),
                    _ => &[],
                });
                let most = most.fold(0f64, |m, x| m.max(x.abs()));
                assert_eq!(
                    most >= 65_520.0,
                    row.name == "large",
                    "{name}, {}, port {port}: {most}",
                    row.name
                );
                assert!(
                    most * most * 256.0 < f64::from(f32::MAX),
                    "{name}: the squares of {most}"
                );
            }
        }
    }
}

/// **The epsilon that a step or a read lost shows behind a norm too, in each head**, as every
/// served unit has a norm there: also in a head that hardly forgets, whose old state would hide
/// what the row writes. Beside a state and values of ordinary numbers, the same short key and query
/// show less than a unit of the last place where the read lost it.
#[test]
fn a_lost_epsilon_shows_behind_a_norm() {
    const NONE: (u64, u64) = (1, 1 << 60);
    let h = delta_sizes(&WORDS).expect("sizes");
    let sets = delta(&WORDS[..6], &step()).expect("rows");
    let row = sets[0]
        .cases
        .iter()
        .find(|r| r.name == "short-key")
        .expect("the row");
    let [state, qkv, beta, alpha] = [0, 1, 2, 3].map(|port| of(&row.items[0][port]));
    let keys = 2 * h.heads * h.k;
    let ordinary: Vec<f64> = state.iter().map(|x| x / (SHORT * SHORT)).collect();
    let values = qkv
        .iter()
        .enumerate()
        .map(|(i, x)| if i < keys { *x } else { x / SHORT })
        .collect::<Vec<_>>();
    // The result of the norm where the step and the read have these epsilons.
    let normed = |state: &[f64], qkv: &[f64], in_step, in_read| {
        let kept = gated_delta(
            state,
            &Token { qkv, beta, alpha },
            &RATES,
            &BIASES,
            h,
            in_step,
        )
        .expect("fits")
        .values;
        let read = gated_delta_read(
            &Term {
                values: &kept,
                bounds: &[],
            },
            qkv,
            h,
            in_read,
        )
        .expect("fits")
        .values;
        rms_norm(
            &Term {
                values: &read,
                bounds: &[],
            },
            &vec![1.0; h.v],
            h.v,
            EPS.0,
            EPS.1,
            0,
        )
        .expect("fits")
        .values
    };
    // By head, how large the difference is beside the right result.
    let far = |state: &[f64], qkv: &[f64], in_step, in_read| -> Vec<f64> {
        let (right, wrong) = (
            normed(state, qkv, EPS, EPS),
            normed(state, qkv, in_step, in_read),
        );
        let length = |x: &mut dyn Iterator<Item = f64>| x.map(|x| x * x).sum::<f64>().sqrt();
        let heads = right.chunks(h.v).zip(wrong.chunks(h.v));
        let one = |(r, w): (&[f64], &[f64])| {
            length(&mut r.iter().zip(w).map(|(r, w)| r - w)) / length(&mut r.iter().copied())
        };
        heads.map(one).collect()
    };
    for (name, in_step, in_read) in [("the step", NONE, EPS), ("the read", EPS, NONE)] {
        let short = far(state, qkv, in_step, in_read);
        println!(
            "{name}: {short:.3?}, beside ordinary numbers {:.5?}",
            far(&ordinary, &values, in_step, in_read)
        );
        assert!(short.iter().all(|x| *x > 1.0), "{name}: {short:?}");
    }
    let hidden = far(&ordinary, &values, EPS, NONE);
    assert!(
        hidden.iter().any(|x| *x < 1.0 / 256.0),
        "the read: {hidden:?}"
    );
}

/// Nothing is left of the state of a head that fades by a thousandth a row either, and 16 bits hold
/// the gate's number.
#[test]
fn a_gate_that_keeps_nothing_is_solved_from_the_heads_rate() {
    let sets = delta(&WORDS[..6], &step()).expect("rows");
    let row = sets[0]
        .cases
        .iter()
        .find(|r| r.name == "keeps-nothing")
        .expect("the row");
    let PortNumbers::Of(forget) = &row.items[0][3] else {
        panic!("numbers")
    };
    for ((x, rate), bias) in forget.iter().zip(RATES).zip(BIASES) {
        let x = Elem::Bf16.values(&Elem::Bf16.encode(*x))[0] + bias;
        let softplus = x.max(0.0) + (-x.abs()).exp().ln_1p();
        assert!(
            x.is_finite() && (-rate.exp() * softplus).exp() < 1e-38,
            "a head of rate {rate} keeps something"
        );
    }
}

/// **A forget factor held at a thousandth at the least shows beside an old state in each head, and
/// 1e-10 more of it in none**: the last is what the served kernel for prompts adds.
#[test]
fn a_least_forget_factor_shows_beside_an_old_state() {
    let h = delta_sizes(&WORDS).expect("sizes");
    let sets = delta(&WORDS[..6], &step()).expect("rows");
    let row = sets[0]
        .cases
        .iter()
        .find(|r| r.name == "keeps-a-millionth")
        .expect("the row");
    let [state, qkv, beta, alpha] = [0, 1, 2, 3].map(|port| of(&row.items[0][port]));
    let bf16 = |x: &[f64]| Elem::Bf16.values(&Elem::Bf16.stored(x));
    let alpha = bf16(alpha);
    let of_gate = |alpha: &[f64]| {
        gated_delta(state, &Token { qkv, beta, alpha }, &RATES, &BIASES, h, EPS)
            .expect("fits")
            .values
    };
    // By head the factor, and the gate that has the factor `as_factor` makes of it.
    let softplus = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let turned = |as_factor: fn(f64) -> f64| -> Vec<f64> {
        let heads = alpha.iter().zip(RATES).zip(BIASES);
        heads
            .map(|((x, rate), bias)| {
                let factor = (-rate.exp() * softplus(x + bias)).exp();
                assert!((5e-7..2e-6).contains(&factor), "rate {rate}: {factor}");
                let wanted = -as_factor(factor).ln() * (-rate).exp();
                // The softplus of a large number is the number.
                if wanted > 30.0 {
                    wanted - bias
                } else {
                    wanted.exp_m1().ln() - bias
                }
            })
            .collect()
    };
    let right = of_gate(&alpha);
    let share = rule("coral/gated-delta").expect("a row").rate_of(Size::Row);
    // By head the largest error over the line.
    let far = |as_factor: fn(f64) -> f64| -> Vec<f64> {
        let wrong = of_gate(&turned(as_factor));
        let heads = right.chunks(h.matrix()).zip(wrong.chunks(h.matrix()));
        heads
            .map(|(r, w)| {
                let most = r.iter().fold(0.0, |a: f64, x| a.max(x.abs()));
                over(w, r, |_| share * most)
            })
            .collect()
    };
    let (held, more, same) = (far(|f| f.max(1e-3)), far(|f| f + 1e-10), far(|f| f));
    println!("held at a thousandth {held:.2?}, 1e-10 more {more:.4?}, the same {same:.4?}");
    assert!(held.iter().all(|x| *x > 1.5), "{held:?}");
    assert!(
        more.iter().chain(&same).all(|x| *x < 0.1),
        "{more:?} {same:?}"
    );
}

/// The numbers that a port of a run's item sets.
fn of(x: &PortNumbers) -> &[f64] {
    let PortNumbers::Of(x) = x else {
        panic!("numbers")
    };
    x
}

/// The largest error over its limit.
fn over(got: &[f64], right: &[f64], limit: impl Fn(usize) -> f64) -> f64 {
    got.iter()
        .zip(right)
        .enumerate()
        .fold(0.0, |a: f64, (i, (g, r))| a.max((g - r).abs() / limit(i)))
}

/// **What each single row of a run writes shows, wherever it stands**: a kernel that leaves out one
/// row's write, or its decay, or takes two rows in the wrong order, is refused at a row behind it
/// or by the state that the run leaves. The run's plain numbers show it, so no row is made for it.
/// Of a request's rows behind the run a step's own numbers are asked, and this test says nothing of
/// those.
#[test]
fn a_run_shows_what_each_of_its_rows_writes() {
    let narrow: Vec<usize> = (0..RUN - 1).collect();
    // Heads as wide as Qwen3.6's: two keys are less alike there. Of those rows the ends, a middle
    // one and the last of a block of 64.
    let (mut wide, some) = (WORDS, [0, 1, 31, 62, 63]);
    (wide[2], wide[3]) = (128, 128);
    for (words, rows) in [(WORDS, &narrow[..]), (wide, &some)] {
        let least = the_least_that_a_row_shows(&words, rows);
        println!(
            "run, heads of {}, the least that shows of a row in {RUN}: its write {:.1}, its decay {:.1}, its place {:.1}",
            words[2], least[0], least[1], least[2]
        );
        assert!(least.iter().all(|x| *x > 1.5), "{words:?}: {least:?}");
    }
}

/// How far over the limit the run goes where one of `rows` does not write, or does not fade the
/// state, or changes places with the next one: the least over the rows, by the farthest number of
/// any row behind it and of the last state.
fn the_least_that_a_row_shows(words: &[u64], rows: &[usize]) -> [f64; 3] {
    let h = delta_sizes(words).expect("sizes");
    let sets = delta(&words[..6], &step()).expect("rows");
    let run = &sets[1].cases[0].items;
    let share = rule("coral/gated-delta").expect("a row").rate_of(Size::Row);
    let token = |t: usize| Token {
        qkv: of(&run[t][1]),
        beta: of(&run[t][2]),
        alpha: of(&run[t][3]),
    };
    let on = |from: &[f64], x: &Token<'_>| {
        gated_delta(from, x, &RATES, &BIASES, h, EPS)
            .expect("fits")
            .values
    };
    let read = |s: &[f64], t: usize| {
        let s = Term {
            values: s,
            bounds: &[],
        };
        gated_delta_read(&s, of(&run[t][1]), h, EPS)
            .expect("fits")
            .values
    };
    // The state before each row, and behind the last.
    let mut right = vec![of(&run[0][0]).to_vec()];
    for t in 0..RUN {
        right.push(on(&right[t], &token(t)));
    }
    // A write gate far below 0 lets nothing in, and such a forget gate takes nothing away.
    let silent = vec![-GONE; h.v_heads];
    let mut least = [f64::INFINITY; 3];
    for &lost in rows {
        // The state behind the row and the next one, where the row's write is left out, where it is
        // all that the row does, and where the two change places.
        let no_write = Token {
            beta: &silent,
            ..token(lost)
        };
        let no_decay = Token {
            alpha: &silent,
            ..token(lost)
        };
        let next = |state: &[f64]| on(state, &token(lost + 1));
        let wrong = [
            next(&on(&right[lost], &no_write)),
            next(&on(&right[lost], &no_decay)),
            on(&on(&right[lost], &token(lost + 1)), &token(lost)),
        ];
        for (least, mut state) in least.iter_mut().zip(wrong) {
            let mut far = 0f64;
            for t in lost + 1..RUN {
                let exact = &right[t + 1];
                let (out, slack) = (
                    read(exact, t),
                    read_slack(exact, token(t).qkv, h, EPS).expect("fits"),
                );
                far = far.max(over(&read(&state, t), &out, |i| {
                    Elem::Bf16.ulp(out[i].abs()) + slack[i]
                }));
                if t + 1 < RUN {
                    state = on(&state, &token(t + 1));
                } else {
                    let most: Vec<f64> = exact
                        .chunks(h.matrix())
                        .map(|m| m.iter().fold(0.0, |a: f64, x| a.max(x.abs())))
                        .collect();
                    far = far.max(over(&state, exact, |i| share * most[i / h.matrix()]));
                }
            }
            *least = least.min(far);
        }
    }
    least
}

/// **Only a run that is longer than a block shows a kernel whose blocks do not hand the state on**:
/// at its last row, and at no row before.
#[test]
fn the_long_runs_show_a_state_that_is_not_handed_on() {
    let h = delta_sizes(&WORDS).expect("sizes");
    let sets = delta(&WORDS[..6], &step()).expect("rows");
    let [run] = &sets[1].cases[..] else {
        panic!("one run")
    };
    assert!(run
        .items
        .iter()
        .skip(1)
        .all(|x| x[0] == PortNumbers::Before));
    let start = of(&run.items[0][0]).to_vec();
    let share = rule("coral/gated-delta").expect("a row").rate_of(Size::Row);
    let (mut right, mut wrong) = (start.clone(), start.clone());
    for (t, x) in run.items.iter().enumerate() {
        let token = Token {
            qkv: of(&x[1]),
            beta: of(&x[2]),
            alpha: of(&x[3]),
        };
        let on = |from: &[f64]| {
            gated_delta(from, &token, &RATES, &BIASES, h, EPS)
                .expect("fits")
                .values
        };
        let read = |s: &[f64]| {
            gated_delta_read(
                &Term {
                    values: s,
                    bounds: &[],
                },
                token.qkv,
                h,
                EPS,
            )
            .expect("fits")
            .values
        };
        if t == RUN - 1 {
            wrong.clone_from(&start);
        }
        (right, wrong) = (on(&right), on(&wrong));
        let most: Vec<f64> = right
            .chunks(h.matrix())
            .map(|m| m.iter().fold(0.0, |a: f64, x| a.max(x.abs())))
            .collect();
        let (out, slack) = (
            read(&right),
            read_slack(&right, token.qkv, h, EPS).expect("fits"),
        );
        let far = over(&wrong, &right, |i| share * most[i / h.matrix()]).max(over(
            &read(&wrong),
            &out,
            |i| Elem::Bf16.ulp(out[i].abs()) + slack[i],
        ));
        assert_eq!(far > 1.5, t == RUN - 1, "row {t}: {far}");
    }

    let unit = convolution("coral/conv-step", &CONV, Elem::Bf16);
    let (sizes, weight) = ((64, 3), unit.ports[2].1.clone().expect("a weight"));
    let sets = conv(&CONV, &unit).expect("rows");
    let [run] = &sets[1].cases[..] else {
        panic!("one run")
    };
    let start = of(&run.items[0][0]).to_vec();
    let (mut right, mut wrong) = (start.clone(), start.clone());
    for (t, x) in run.items.iter().enumerate() {
        if t == CONV_RUN - 1 {
            wrong.clone_from(&start);
        }
        let on = |from: &[f64]| {
            conv_step(from, of(&x[1]), &weight, sizes)
                .expect("fits")
                .values
        };
        let (out, slack) = (
            on(&right),
            conv_slack(&right, of(&x[1]), &weight, sizes).expect("fits"),
        );
        let far = over(&on(&wrong), &out, |i| {
            Elem::Bf16.ulp(out[i].abs()) + slack[i]
        });
        assert_eq!(
            far > 1.5,
            t == CONV_RUN - 1,
            "row {t} of the convolution: {far}"
        );
        let kept = |from: &[f64]| conv_shift(from, of(&x[1]), sizes).expect("fits").values;
        (right, wrong) = (kept(&right), kept(&wrong));
    }
}

/// **A kernel that rounds each product to 16 bits and sums them in 32 passes every row of the
/// convolution's step**, those of the largest numbers too, whose products cancel in some channels:
/// vLLM's does so (`acc += matrix_x * matrix_w` over two numbers of 16 bits). By the nearer end
/// alone the largest row is refused.
#[test]
fn a_product_rounded_to_16_bits_passes_the_convolutions_rows() {
    const CHANNELS: usize = 4096;
    let (words, sizes) = ([CHANNELS as u64, 3, 0], (CHANNELS, 3));
    let weight = plain(900, 2, CHANNELS * 4);
    let node = OpNode::of(
        Op::from_attributes("coral/conv-step", &words)
            .expect("right words")
            .0,
        (0..3).map(OpArg::Input).collect(),
    );
    let outputs = [UnitOutput {
        of: OpArg::Body(0),
        elem: Elem::Bf16,
    }];
    let kernel = |old: &[f64], x: &[f64]| -> Vec<f64> {
        let all = [old, x].concat();
        let one = |c: usize| {
            let product = |i: usize| Elem::Bf16.round(all[i * CHANNELS + c] * weight[c * 4 + i]);
            let sum = (0..4).fold(0f32, |sum, i| sum + product(i) as f32);
            Elem::Bf16.round(f64::from(sum / (1.0 + (-sum).exp())))
        };
        (0..CHANNELS).map(one).collect()
    };
    let (mut asked, mut by_the_nearer) = (vec![], vec![]);
    let none = vec![0.0; CHANNELS * 3];
    let sets = conv(&words, &convolution("coral/conv-step", &words, Elem::Bf16)).expect("rows");
    for row in sets.iter().flat_map(|s| &s.cases) {
        let mut kept = vec![];
        for item in &row.items {
            match &item[0] {
                PortNumbers::Of(state) => kept.clone_from(state),
                PortNumbers::Nothing => kept.clear(),
                _ => {}
            }
            let (x, old) = (of(&item[1]), if kept.is_empty() { &none } else { &kept });
            let got = kernel(old, x);
            let bytes: Vec<u8> = got.iter().flat_map(|y| Elem::Bf16.encode(*y)).collect();
            let inputs = UnitInputs::of_tensors(&[&kept, x, &weight]);
            let item = UnitItem {
                number: 0,
                inputs,
                stored: vec![&bytes],
            };
            let said = judge(std::slice::from_ref(&node), &outputs, &[item]).expect("judged");
            assert!(said[0].right(), "{}: {:?}", row.name, said[0].refused);
            asked.push(row.name.as_str());
            let right = conv_step(old, x, &weight, sizes).expect("fits").values;
            let near = conv_slack(old, x, &weight, sizes).expect("fits");
            if over(&got, &right, |i| Elem::Bf16.ulp(right[i].abs()) + near[i]) > 1.0 {
                by_the_nearer.push(row.name.as_str());
            }
            let next = conv_shift(old, x, sizes).expect("fits").values;
            kept = next;
        }
    }
    assert_eq!(
        (asked.len(), &by_the_nearer[..]),
        (4 + CONV_RUN, &["large"][..]),
        "{asked:?}"
    );
}
