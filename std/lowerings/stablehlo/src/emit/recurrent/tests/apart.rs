//! A number that is not finite stays with its request, and shows there: the same step is computed
//! with it and with an ordinary number in its place. Everything else has the same bits, and the
//! request has NaN from its sick row on. The measure is a loop in f32, row after row
//! ([`loop_in_f32`]): what is not finite there has to be NaN here.
use super::{
    all_units, given, layer, on_one_chip, put, runs, taken, ModuleBuilder, Draw, Element, Layer,
    StateTables, Tables, Val, EmitError, SMALL,
};
use crate::cases::f32_bits;
use crate::emit::recurrent::delta::inverse;
use crate::ir::Order;

/// What the layer reads, in one array each.
#[derive(Clone)]
struct Numbers {
    x: Vec<f64>,
    write: Vec<f64>,
    forget: Vec<f64>,
    memory: Vec<f64>,
}

/// Where a step gets sick: from this row on, one of request `request`, in these value heads.
struct Sick {
    request: usize,
    row: usize,
    heads: &'static [usize],
    /// It gets NaN there. Else its numbers are other ones, all finite.
    nan: bool,
}

/// 1 where `x` stands so to `y`, else 0.
fn whether(b: &mut ModuleBuilder, order: Order, x: Val, y: Val) -> Result<Val, EmitError> {
    let so = b.compare(order, x, y)?;
    b.convert(so, Element::U8)
}

/// What is not finite in a loop over the rows in f32, every operation in f32: in what each live row
/// reads, `[rows, V * Dv]`, and in the memory of each request, `[Q, V * Dv * Dk]`.
fn loop_in_f32(t: &Tables, n: &Numbers, [rate, bias, kept]: [&[f64]; 3]) -> [Vec<bool>; 2] {
    let z = SMALL;
    let (w, v, m) = (z.channels(), z.v_heads, z.matrix());
    let f = |x: &[f64]| x.iter().map(|x| *x as f32).collect::<Vec<f32>>();
    let odd = |x: &[f32]| x.iter().map(|x| !x.is_finite()).collect::<Vec<bool>>();
    let (starts, mut read, mut memory) = (t.starts(), vec![], vec![]);
    for (r, rows) in t.lens.iter().enumerate() {
        let mut s = vec![0.0; m];
        let mut inputs = vec![0.0; 3 * w];
        if t.has[r] == 1 {
            s = f(&n.memory[t.from[r] * m..][..m]);
            inputs = f(&kept[t.from[r] * 3 * w..][..3 * w]);
        }
        inputs.extend(f(&n.x[starts[r] * w..][..rows * w]));
        for row in 0..*rows {
            let own = starts[r] + row;
            // The weights are 0, 0, 0 and 1.
            let y: Vec<f32> = (0..w)
                .map(|c| {
                    let tap = |k: usize| inputs[(row + k) * w + c] * if k == 3 { 1.0 } else { 0.0 };
                    let sum = tap(0) + tap(1) + tap(2) + tap(3);
                    sum * (1.0 / (1.0 + (-sum).exp()))
                })
                .collect();
            let unit = |x: &[f32]| {
                let length = (x.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                x.iter().map(|x| x / length).collect::<Vec<f32>>()
            };
            for h in 0..v {
                let q = unit(&y[h / 2 * 3..][..3]);
                let k = unit(&y[6 + h / 2 * 3..][..3]);
                let beta = 1.0 / (1.0 + (-n.write[own * v + h] as f32).exp());
                let gate = (n.forget[own * v + h] + bias[h]) as f32;
                let keep =
                    (-(rate[h] as f32).exp() * (gate.max(0.0) + (-gate.abs()).exp().ln_1p())).exp();
                for e in 0..z.value {
                    let line = &mut s[(h * z.value + e) * z.key..][..z.key];
                    line.iter_mut().for_each(|x| *x *= keep);
                    let has: f32 = line.iter().zip(&k).map(|(x, k)| x * k).sum();
                    let d = beta * (y[12 + h * z.value + e] - has);
                    line.iter_mut().zip(&k).for_each(|(x, k)| *x += d * k);
                    read.push(line.iter().zip(&q).map(|(x, q)| x * q).sum::<f32>());
                }
            }
        }
        memory.extend(odd(&s));
    }
    [odd(&read), memory]
}

/// A step: its tables and how many rows it has.
fn runs_of_rows() -> (Tables, usize) {
    (runs(), 16)
}

/// A step with its numbers, once as they are and once after `spoil`. The convolution hands each row
/// on through SiLU: its other weights are 0, which is no protection from a number that is not
/// finite.
fn beside(
    name: &str,
    (t, rows): (Tables, usize),
    sick: &Sick,
    before: impl Fn(&mut Numbers),
    spoil: impl Fn(&mut Numbers),
) {
    let z = SMALL;
    let (w, v, m) = (z.channels(), z.v_heads, z.matrix());
    let mut draw = Draw(5);
    let mut whole = Numbers {
        x: draw.short(rows * w, 1.0 / 32.0),
        write: draw.short(rows * v, 1.0 / 64.0),
        forget: draw.short(rows * v, 1.0 / 64.0),
        memory: draw.short(z.units * m, 1.0 / 16.0),
    };
    before(&mut whole);
    let mut spoilt = whole.clone();
    spoil(&mut spoilt);

    let (n, h, w64, u) = (rows as u64, v as u64, w as u64, z.units as u64);
    let float = |shape: &[u64], x: &[f64]| given(Element::F32, shape, x);
    let bits = |shape: &[u64], x: &[f64]| given(Element::U32, shape, f32_bits(x));
    let (rate, bias) = (draw.short(v, 1.0 / 64.0), draw.short(v, 1.0 / 64.0));
    let kept = draw.short(z.units * 3 * w, 1.0 / 32.0);
    let last_only: Vec<f64> = (0..w * 4)
        .map(|i| f64::from(u8::from(i % 4 == 3)))
        .collect();
    let [starts, from, to, has] = t.given();
    let mut inputs = vec![
        float(&[w64, 4], &last_only),
        float(&[h], &rate),
        float(&[h], &bias),
        bits(&[u, 3, w64], &kept),
        from,
        to,
        has,
        starts,
    ];
    let store = [u, h, z.value as u64, z.key as u64];
    for step in [&spoilt, &whole] {
        inputs.push(float(&[n, w64], &step.x));
        inputs.push(float(&[n, h], &step.write));
        inputs.push(float(&[n, h], &step.forget));
        inputs.push(bits(&store, &step.memory));
    }

    // Row by row, head by head: whether the bits are the same, and whether it is NaN.
    let live: usize = t.lens.iter().sum();
    let end = t.starts()[sick.request + 1];
    let is_sick =
        |row: usize, head: usize| (sick.row..end).contains(&row) && sick.heads.contains(&head);
    let (mut same_read, mut no_read) = (vec![], vec![]);
    for (row, head) in (0..rows).flat_map(|r| (0..v).map(move |h| (r, h))) {
        let (same, none) = match (row < live, is_sick(row, head)) {
            (false, _) => (f64::NAN, f64::NAN),
            (true, true) => (f64::NAN, f64::from(u8::from(sick.nan))),
            (true, false) => (1.0, 0.0),
        };
        same_read.extend(vec![same; z.value]);
        no_read.extend(vec![none; z.value]);
    }
    let (mut same_memory, mut no_memory) = (vec![], vec![]);
    for (unit, head) in (0..z.units).flat_map(|u| (0..v).map(move |h| (u, h))) {
        let gone = unit == t.to[sick.request] && sick.heads.contains(&head);
        same_memory.extend(vec![if gone { f64::NAN } else { 1.0 }; z.key * z.value]);
        no_memory.extend(vec![f64::from(u8::from(gone && sick.nan)); z.key * z.value]);
    }
    // The measure: nothing else is sick in a loop, and with ordinary numbers nothing is.
    let [read, memory] = loop_in_f32(&t, &spoilt, [&rate, &bias, &kept]);
    for (at, odd) in read.iter().enumerate() {
        let (row, head) = (at / z.value / v, at / z.value % v);
        assert!(
            !odd || sick.nan && is_sick(row, head),
            "{name}: row {row}, head {head}"
        );
    }
    for (at, odd) in memory.iter().enumerate() {
        let (request, head) = (at / m, at % m / (z.key * z.value));
        let expected = sick.nan && request == sick.request && sick.heads.contains(&head);
        assert!(
            !odd || expected,
            "{name}: memory of request {request}, head {head}"
        );
    }
    let ordinary = loop_in_f32(&t, &whole, [&rate, &bias, &kept]);
    assert!(
        !ordinary.concat().contains(&true),
        "{name}: without the sick number"
    );
    let of_unit = |unit| {
        if unit == t.to[sick.request] {
            f64::NAN
        } else {
            1.0
        }
    };
    let same_kept = (0..z.units).flat_map(|u| vec![of_unit(u); 3 * w]).collect();
    let wanted = [same_read, no_read, same_memory, no_memory, same_kept];

    let words = z.delta(1);
    on_one_chip(name, &inputs, &wanted, 0.0, |b, i| {
        let mut made = vec![];
        for own in [&i[8..12], &i[12..16]] {
            let runs = StateTables {
                starts: i[7],
                from: i[4],
                to: i[5],
                has: i[6],
            };
            let kept = taken(b, i[3], runs)?;
            let step = Layer {
                conv: &[w64, 3, 1],
                delta: &words,
                rows: own[0],
                weight: i[0],
                gates: [own[1], own[2], i[1], i[2]],
                kept,
                memory: own[3],
                runs,
            };
            let (read, [kept, memory]) = layer(b, &step, &crate::calls::plain())?;
            made.push((read, [put(b, i[3], runs, kept)?, memory]));
        }
        let [(read, [kept, memory]), (read_b, [kept_b, memory_b])] = [made[0], made[1]];
        let bits = [read, read_b].map(|x| b.bits_as(x, Element::U32));
        let [bits, bits_b] = bits;
        let numbers = all_units(b, memory)?;
        Ok(vec![
            whether(b, Order::Eq, bits?, bits_b?)?,
            whether(b, Order::Ne, read, read)?,
            whether(b, Order::Eq, memory, memory_b)?,
            whether(b, Order::Ne, numbers, numbers)?,
            whether(b, Order::Eq, kept, kept_b)?,
        ])
    });
}

/// Channels of a row: 6 of queries, 3 of the keys of value heads 0 and 1, 3 of those of 2 and 3,
/// then 2 of each head's value. Request 2 has the rows 3 to 9.
#[test]
fn a_nan_or_an_infinity_in_a_row_stays_with_its_request() {
    let w = SMALL.channels();
    let nothing = |_: &mut Numbers| {};
    let of = |heads| Sick {
        request: 2,
        row: 5,
        heads,
        nan: true,
    };
    beside(
        "recurrent-apart-key-nan",
        runs_of_rows(),
        &of(&[0, 1]),
        nothing,
        |s| {
            s.x[5 * w + 7] = f64::NAN;
        },
    );
    beside(
        "recurrent-apart-key-infinite",
        runs_of_rows(),
        &of(&[2, 3]),
        nothing,
        |s| {
            s.x[5 * w + 10] = f64::INFINITY;
        },
    );
    beside(
        "recurrent-apart-value-nan",
        runs_of_rows(),
        &of(&[1]),
        nothing,
        |s| {
            s.x[5 * w + 14] = f64::NAN;
        },
    );
    beside(
        "recurrent-apart-value-infinite",
        runs_of_rows(),
        &of(&[3]),
        nothing,
        |s| {
            s.x[5 * w + 19] = f64::INFINITY;
        },
    );
    beside(
        "recurrent-apart-gate-nan",
        runs_of_rows(),
        &of(&[2]),
        nothing,
        |s| {
            s.write[5 * 4 + 2] = f64::NAN;
        },
    );
}

#[test]
fn a_state_with_a_nan_stays_with_its_request() {
    let sick = Sick {
        request: 0,
        row: 0,
        heads: &[1],
        nan: true,
    };
    let head = SMALL.key * SMALL.value;
    let nothing = |_: &mut Numbers| {};
    beside(
        "recurrent-apart-state-nan",
        runs_of_rows(),
        &sick,
        nothing,
        |s| {
            s.memory[3 * SMALL.matrix() + head + 2] = f64::NAN;
        },
    );
}

/// Request 1 has the rows 1 and 2. In head 0 they have opposite keys, write all and forget nothing,
/// and the first has a value near the largest number of f32. A second one like it is twice that
/// away from what the memory then has.
#[test]
fn a_request_whose_own_numbers_overflow_stays_alone() {
    let w = SMALL.channels();
    let sick = Sick {
        request: 1,
        row: 2,
        heads: &[0],
        nan: true,
    };
    let far = |s: &mut Numbers| {
        s.x[w + 6..w + 9].fill(1.0);
        // The lowest place of SiLU.
        s.x[2 * w + 6..2 * w + 9].fill(-1.25);
        s.x[w + 12] = 3e38;
        for row in 1..3 {
            s.write[row * 4] = 100.0;
            s.forget[row * 4] = -100.0;
        }
    };
    beside(
        "recurrent-apart-overflow",
        runs_of_rows(),
        &sick,
        far,
        |s| {
            s.x[2 * w + 12] = 3e38;
        },
    );
}

/// The same in request 2, in rows 7 and 8 of a step of 16: the number between them comes into the
/// inverse by the last doubling, which joins rows 0 to 7 with rows 8 to 15. No doubling overflows
/// by itself ([`an_inverse_has_no_number_over_1`]); the sum over what the rows ask for does.
#[test]
fn an_overflow_by_way_of_the_last_doubling_stays_with_its_request() {
    let w = SMALL.channels();
    let sick = Sick {
        request: 2,
        row: 8,
        heads: &[0],
        nan: true,
    };
    let far = |s: &mut Numbers| {
        s.x[7 * w + 6..7 * w + 9].fill(1.0);
        s.x[8 * w + 6..8 * w + 9].fill(-1.25);
        s.x[7 * w + 12] = 3e38;
        for row in 7..9 {
            s.write[row * 4] = 100.0;
            s.forget[row * 4] = -100.0;
        }
    };
    let name = "recurrent-apart-overflow-last-doubling";
    beside(name, runs_of_rows(), &sick, far, |s| s.x[8 * w + 12] = 3e38);
}

/// Two finite keys of one request whose product is over the largest number of f32. They are divided
/// by their lengths first, which are infinite, as the squares overflow. A loop makes keys of 0 of
/// them, and finite numbers of the wrong kind; here it is NaN.
#[test]
fn keys_whose_squares_overflow_make_nan() {
    let w = SMALL.channels();
    let sick = Sick {
        request: 2,
        row: 5,
        heads: &[0, 1],
        nan: true,
    };
    let nothing = |_: &mut Numbers| {};
    beside(
        "recurrent-apart-keys-1e25",
        runs_of_rows(),
        &sick,
        nothing,
        |s| {
            s.x[5 * w + 6..5 * w + 9].fill(1e25);
            s.x[8 * w + 6..8 * w + 9].fill(1e25);
        },
    );
}

/// The systems that grow most: 256 rows that write all and forget nothing, so that `lower` is the
/// products of the keys alone. In the first the keys are one and its opposite by turns, in the
/// second they point anywhere in three dimensions.
#[test]
fn an_inverse_has_no_number_over_1() {
    let n = 256;
    let mut draw = Draw(3);
    let (mut lower, mut wanted) = (vec![], vec![]);
    for by_turns in [true, false] {
        let mut keys = vec![];
        for t in 0..n {
            let k = if by_turns {
                [if t % 2 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0]
            } else {
                [draw.next(), draw.next(), draw.next()]
            };
            let length = k.iter().map(|x| x * x).sum::<f64>().sqrt();
            keys.push(k.map(|x| x / length));
        }
        let mut l = vec![0.0; n * n];
        for (t, j) in (0..n).flat_map(|t| (0..t).map(move |j| (t, j))) {
            let product: f64 = keys[t].iter().zip(&keys[j]).map(|(a, b)| a * b).sum();
            l[t * n + j] = f64::from(product as f32);
        }
        // Row after row: row t of the inverse is that of 1, less the rows before it, each times its
        // number in `l`.
        let mut x = vec![0.0; n * n];
        for t in 0..n {
            x[t * n + t] = 1.0;
            for i in 0..t {
                for j in 0..=i {
                    x[t * n + j] -= l[t * n + i] * x[i * n + j];
                }
            }
        }
        assert!(x.iter().all(|v| v.abs() <= 1.0 + 1e-5), "a number over 1");
        lower.extend(l);
        wanted.extend(x);
    }
    let shape = [2, n as u64, n as u64];
    let own = (0..n * n).map(|i| f64::from(u8::from(i % n < i / n)));
    let own = given(Element::Bool, &shape[1..], own.collect::<Vec<_>>());
    let inputs = [given(Element::F32, &shape, lower), own];
    // As for the long runs: one rounding of the largest number, which is 1, a row.
    let bar = n as f64 / f64::from(1 << 24);
    on_one_chip("recurrent-inverse-256", &inputs, &[wanted], bar, |b, i| {
        Ok(vec![inverse(b, i[0], i[1])?])
    });
}

/// Three requests of 5, 7 and 4 rows in one system, and the second's own block is infinite, as no
/// rows make it: the blocks of the others have the bits that they have beside ordinary numbers, and
/// between two requests it is 0.
#[test]
fn an_inverse_keeps_an_infinite_block_from_the_others() {
    let n = 16;
    let of = |row: usize| usize::from(row >= 5) + usize::from(row >= 12);
    let mut draw = Draw(9);
    let (mut own, mut whole, mut spoilt) = (vec![], vec![], vec![]);
    let (mut same, mut between) = (vec![], vec![]);
    for (t, j) in (0..n).flat_map(|t| (0..n).map(move |j| (t, j))) {
        let is_own = j < t && of(t) == of(j);
        let ordinary = if is_own { draw.next() } else { 0.0 };
        let sick = is_own && of(t) == 1;
        own.push(f64::from(u8::from(is_own)));
        whole.push(ordinary);
        spoilt.push(if sick { f64::INFINITY } else { ordinary });
        same.push(if of(t) == 1 && of(j) == 1 {
            f64::NAN
        } else {
            1.0
        });
        between.push(if of(t) == of(j) { f64::NAN } else { 0.0 });
    }
    let shape = [1, n as u64, n as u64];
    let inputs = [
        given(Element::F32, &shape, spoilt),
        given(Element::F32, &shape, whole),
        given(Element::Bool, &shape[1..], own),
    ];
    let wanted = [same, between];
    on_one_chip("recurrent-inverse-apart", &inputs, &wanted, 0.0, |b, i| {
        let made = inverse(b, i[0], i[2])?;
        let beside = inverse(b, i[1], i[2])?;
        let (bits, bits_b) = (
            b.bits_as(made, Element::U32)?,
            b.bits_as(beside, Element::U32)?,
        );
        Ok(vec![whether(b, Order::Eq, bits, bits_b)?, made])
    });
}

/// The last row of request 1 and the first of request 2 have one key and values near the largest
/// number of f32: a sum over both would overflow. Neither request is sick.
#[test]
fn two_requests_with_the_largest_numbers_do_not_meet() {
    let w = SMALL.channels();
    let large = Sick {
        request: 2,
        row: 3,
        heads: &[0],
        nan: false,
    };
    let first = |s: &mut Numbers| {
        for row in [2, 3] {
            s.x[row * w + 6..row * w + 9].fill(1.0);
            s.write[row * 4] = 100.0;
        }
        s.x[2 * w + 12] = 3e38;
        // The rows behind write nothing, so request 2 stays as it is.
        (4..10).for_each(|row| s.write[row * 4] = -100.0);
    };
    let name = "recurrent-apart-between-requests";
    beside(name, runs_of_rows(), &large, first, |s| {
        s.x[3 * w + 12] = 3e38
    });
}

#[test]
fn an_infinite_gate_is_no_open_or_shut_one() {
    let nothing = |_: &mut Numbers| {};
    let sick = |heads| Sick {
        request: 2,
        row: 5,
        heads,
        nan: true,
    };
    let name = "recurrent-apart-write-infinite";
    beside(name, runs_of_rows(), &sick(&[1]), nothing, |s| {
        s.write[5 * 4 + 1] = f64::INFINITY;
    });
    let name = "recurrent-apart-forget-infinite";
    beside(name, runs_of_rows(), &sick(&[2]), nothing, |s| {
        s.forget[5 * 4 + 2] = f64::NEG_INFINITY;
    });
}
