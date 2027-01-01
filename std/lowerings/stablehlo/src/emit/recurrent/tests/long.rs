//! Long runs of rows at the model's key size: the closed form beside a loop in f32.
use std::io::Write;

use super::{
    all_units, f32_bits, gated_delta, given, largest, on_one_chip, padded, part_of, parts_of,
    rows_in_turn, Draw, Element, Left, StateTables, Sizes, Tables,
};

/// Two key heads of 128, each with a value head for each kind of forget gate. A value head has 4
/// numbers: they do not meet, so more would show nothing more.
const LONG: Sizes = Sizes {
    heads: 2,
    v_heads: 8,
    key: 128,
    value: 4,
    taps: 3,
    units: 9,
};

/// The largest difference between `a` and `b`.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    let off = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    off.fold(0.0, f64::max)
}

/// The memory's step over `t` in `rows` rows; those past the live ones are infinite, and unit 0
/// holds NaNs. The first key head has keys of all directions, the second keys that differ by a
/// thousandth of their length. The four value heads of each forget as the weights of Qwen 3.6 say
/// at their middle (`A_log` -0.28, `dt_bias` -3.1), at their largest, where nothing is kept, and at
/// their least, where 1 - 1e-5 is; and the last forgets nothing while it writes almost all.
fn long_runs(name: &str, t: &Tables, rows: usize) {
    let z = LONG;
    let (w, v, m) = (z.channels(), z.v_heads, z.matrix());
    let mut draw = Draw(11);
    let round = |x: Vec<f64>| -> Vec<f64> { x.iter().map(|v| f64::from(*v as f32)).collect() };
    let mut x = draw.many(rows * w, 1.0);
    let direction = draw.many(z.key, 1.0);
    for row in x.chunks_mut(w) {
        // The second head of the keys.
        for (k, d) in row[3 * z.key..4 * z.key].iter_mut().zip(&direction) {
            *k = d + *k / 1000.0;
        }
        // Values so large that what is read is not small against 1.
        row[4 * z.key..].iter_mut().for_each(|v| *v *= 1000.0);
    }
    let x = round(x);
    let kinds = |a: [f64; 4]| (0..v).map(|h| a[h % 4]).collect::<Vec<f64>>();
    let own = |g: Vec<f64>, by: [f64; 4]| -> Vec<f64> {
        let moved = g.iter().enumerate().map(|(i, g)| g + by[i % v % 4]);
        round(moved.collect())
    };
    let write = own(draw.many(rows * v, 2.0), [0.0, 0.0, 0.0, 12.0]);
    let forget = own(draw.many(rows * v, 2.0), [0.0; 4]);
    let rate = round(kinds([-0.28, 4.66, -3.98, -30.0]));
    let bias = round(kinds([-3.1, 15.6, -7.7, -3.1]));
    let old = round(draw.many(z.units * m, 100.0));
    let gates = [&write[..], &forget[..], &rate[..], &bias[..]];

    let want = rows_in_turn::<f64>(z, t, &x, gates, &old);
    let turn = rows_in_turn::<f32>(z, t, &x, gates, &old);
    let units = |l: &Left| {
        l.states
            .iter()
            .flat_map(|s| s.1.clone())
            .collect::<Vec<_>>()
    };
    let (want_memory, turn_memory) = (units(&want), units(&turn));
    let (most_read, most_memory) = (largest(&want.out), largest(&want_memory));
    // Row after row a memory that forgets nothing gets one more summand: one rounding of its
    // largest number a row, here as if all went one way. The errors of a product over 128 keys go
    // both ways and count as part of it. The sum and the quotient of the write gate's sigmoid are
    // two more: they move all that is written by one part of it. The loop's own error stands in the
    // log for a reader; the limit does not follow it.
    let bar = (rows + 2) as f64 / f64::from(1 << 24);
    // Past the test's own capture: it is for a reader of the run's log.
    let said = writeln!(
        std::io::stderr(),
        "{name}: a loop in f32 is off by {:.2e} of the largest number in what is read ({most_read}), {:.2e} in the memory ({most_memory}); the bar is {bar:.2e}",
        worst(&turn.out, &want.out) / most_read,
        worst(&turn_memory, &want_memory) / most_memory,
    );
    said.expect("the log");
    let live: usize = t.lens.iter().sum();
    let (mut x, mut write, mut forget, mut old) = (x, write, forget, old);
    x[live * w..].fill(f64::INFINITY);
    write[live * v..].fill(f64::INFINITY);
    forget[live * v..].fill(f64::INFINITY);
    old[..m].fill(f64::NAN);

    let (n, h, u) = (rows as u64, v as u64, z.units as u64);
    let [starts, from, to, has] = t.given();
    let inputs = [
        given(Element::F32, &[n, w as u64], x),
        given(Element::F32, &[n, h], write),
        given(Element::F32, &[n, h], forget),
        given(Element::F32, &[h], rate),
        given(Element::F32, &[h], bias),
        given(
            Element::U32,
            &[u, h, z.value as u64, z.key as u64],
            f32_bits(&old),
        ),
        from,
        to,
        has,
        starts,
    ];
    let mut memory = vec![f64::NAN; z.units * m];
    for (unit, state) in &want.states {
        memory[unit * m..][..m].copy_from_slice(state);
    }
    let words = z.delta(1);
    let out = parts_of(&padded(&want.out, rows * v * z.value), most_read);
    let memory = parts_of(&memory, most_memory);
    let nothing = |n: usize| vec![f64::NAN; n];
    let cases = [
        ("read", [out.clone(), nothing(memory.len())]),
        ("memory", [nothing(out.len()), memory]),
    ];
    for (what, wanted) in cases {
        on_one_chip(&format!("{name}-{what}"), &inputs, &wanted, bar, |b, i| {
            let runs = StateTables {
                starts: i[9],
                from: i[6],
                to: i[7],
                has: i[8],
            };
            let gates = [i[1], i[2], i[3], i[4]];
            let (read, memory) = gated_delta(b, &words, i[0], gates, i[5], runs)?;
            let memory = all_units(b, memory)?;
            Ok(vec![
                part_of(b, read, most_read)?,
                part_of(b, memory, most_memory)?,
            ])
        });
    }
}

#[test]
fn one_request_of_512_rows() {
    let t = Tables {
        lens: vec![512],
        from: vec![3],
        to: vec![3],
        has: vec![1],
    };
    long_runs("memory-512", &t, 512);
}

#[test]
fn long_and_short_requests_in_one_step() {
    let t = Tables {
        lens: vec![1, 170, 3, 1, 60, 20, 0, 0],
        from: vec![1, 8, 3, 8, 5, 6, 0, 0],
        to: vec![1, 2, 3, 4, 5, 6, 0, 0],
        has: vec![1, 1, 0, 1, 1, 0, 0, 1],
    };
    long_runs("memory-mixed", &t, 256);
}
