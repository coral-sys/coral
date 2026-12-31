//! What some kernels compute, on small inputs with answers worked out by hand or by another
//! formula. Each test also says what a kernel with one thing left out would give, and that this is
//! not what the kernel gives.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_cpu_kernels::{codes, table};
use coral_simulated_driver::device::{run_alone, ArgKind, DeviceMem, KernelArg};

/// One argument of a launch.
enum Arg<'a> {
    Floats(&'a [f32]),
    Ints(&'a [i32]),
    Word(u64),
}

/// The `len` numbers that kernel `name` stores over `rows` rows; its result is argument `out`, room
/// for them.
fn run(name: &str, rows: u32, args: &[Arg<'_>], out: usize, len: usize) -> Vec<f32> {
    let mut mem = DeviceMem::new();
    let word = |mem: &mut DeviceMem, bytes: Vec<u8>| {
        let at = mem.alloc(bytes.len()).expect("room");
        mem.write(at, &bytes).expect("written");
        KernelArg {
            kind: ArgKind::Ptr,
            word: at,
            width: 8,
        }
    };
    let slots: Vec<KernelArg> = args
        .iter()
        .map(|a| match a {
            Arg::Floats(x) => word(&mut mem, x.iter().flat_map(|v| v.to_le_bytes()).collect()),
            Arg::Ints(x) => word(&mut mem, x.iter().flat_map(|v| v.to_le_bytes()).collect()),
            Arg::Word(w) => KernelArg {
                kind: ArgKind::Scalar,
                word: *w,
                width: 8,
            },
        })
        .collect();
    let code = codes()
        .find(|c| c.name == name)
        .expect("a kernel of this name");
    let kernels = table().expect("distinct digests");
    run_alone(
        &kernels,
        &code.digest(),
        [rows, 1, 1],
        [1, 1, 1],
        &slots,
        &mut mem,
    )
    .expect("it runs");
    let bytes = mem.read(slots[out].word, 4 * len).expect("its result");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("four bytes")))
        .collect()
}

/// Whether every number is within two units in the last place of f32 of the wanted one.
fn near(got: &[f32], want: &[f64]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| (f64::from(*g) - w).abs() <= 2.0 * f64::from(f32::EPSILON) * w.abs())
}

/// `x = [3, 4]` with epsilon 7 / 2: the root of 12.5 + 3.5 is 4. The stored weight is `[1, 2]`, and
/// with the offset 1 the row is multiplied by `[2, 3]`.
#[test]
fn a_norm_adds_the_offset_to_its_weight_and_epsilon_to_the_mean() {
    let norm = |num: u64, offset: u64| {
        let (x, w, y) = (
            Arg::Floats(&[3.0, 4.0]),
            Arg::Floats(&[1.0, 2.0]),
            Arg::Floats(&[0.0; 2]),
        );
        let words = [2, num, 2, offset].map(Arg::Word);
        run(
            "rms_norm",
            1,
            &[x, w, y].into_iter().chain(words).collect::<Vec<_>>(),
            2,
            2,
        )
    };
    assert!(near(&norm(7, 0), &[0.75, 2.0]));
    assert!(near(&norm(7, 1), &[1.5, 3.0]));
    assert!(!near(&norm(7, 0), &[1.5, 3.0]), "the offset left out");
    assert!(!near(&norm(0, 1), &[1.5, 3.0]), "epsilon left out");
}

/// Two rows times 147 / 2.
#[test]
fn a_scale_multiplies_by_its_fraction() {
    let (x, y) = (Arg::Floats(&[0.5, 4.0, 1.0, -2.0]), Arg::Floats(&[7.0; 4]));
    let got = run(
        "scale",
        2,
        &[x, y, Arg::Word(2), Arg::Word(147), Arg::Word(2)],
        1,
        4,
    );
    let by = |scale: f64| [0.5, 4.0, 1.0, -2.0].map(|x: f64| x * scale);
    assert_eq!(got, [36.75, 294.0, 73.5, -147.0]);
    assert!(near(&got, &by(73.5)));
    for (wrong, what) in [
        (1.0, "left out"),
        (73.5 * 73.5, "twice"),
        (147.0, "no denominator"),
        (50.5, "another model's"),
    ] {
        assert!(!near(&got, &by(wrong)), "the scale {what}");
    }
    assert!(
        !near(&got, &by(5376f64.sqrt())),
        "the root of 5376, which is 73.5 only in bf16"
    );
}

/// GELU's tanh form at five gates, times 2. The numbers are the definition's with a tanh, worked
/// out in Python.
#[test]
fn a_gated_gelu_is_the_tanh_form_of_its_gate_times_the_value() {
    let (gate, up, out) = (
        Arg::Floats(&[-3.0, -1.0, 0.0, 1.0, 2.5]),
        Arg::Floats(&[2.0; 5]),
        Arg::Floats(&[7.0; 5]),
    );
    let got = run("gated_gelu", 1, &[gate, up, out, Arg::Word(5)], 2, 5);
    let twice = |x: [f64; 5]| x.map(|v| 2.0 * v);
    let tanh = [
        -0.003_637_392_081_773,
        -0.158_808_009_391_723,
        0.0,
        0.841_191_990_608_277,
        2.484_915_733_910_001,
    ];
    let erf = [
        -0.004_049_694_094_89,
        -0.158_655_253_931_457,
        0.0,
        0.841_344_746_068_543,
        2.484_475_836_685_56,
    ];
    let silu = [
        -0.142_277_619_532_700,
        -0.268_941_421_369_995,
        0.0,
        0.731_058_578_630_005,
        2.310_354_549_946_891,
    ];
    assert!(near(&got, &twice(tanh)), "{got:?}");
    assert!(!near(&got, &twice(erf)), "the erf form");
    assert!(!near(&got, &twice(silu)), "the SiLU gate");
    assert!(!near(&got, &tanh), "the value left out");
    // Far below 0 the result keeps its digits: `x exp(2 z)` to first order, about -3e-21 at -8.
    let far = run(
        "gated_gelu",
        1,
        &[
            Arg::Floats(&[-8.0]),
            Arg::Floats(&[1.0]),
            Arg::Floats(&[7.0]),
            Arg::Word(1),
        ],
        2,
        1,
    );
    let z = (2.0 / std::f64::consts::PI).sqrt() * (-8.0 - 0.044715 * 512.0);
    assert!(near(&far, &[-8.0 * (2.0 * z).exp()]), "{far:?}");
}

/// One query at place 3 of a request whose four places lie in pages 1 and 0, two rows a page:
/// `table` lists its pages, the first of them the oldest that it still has, and `listed` counts the
/// places from there on. The keys give the scores 9, 8, 2 ln 3 and 0 before the division.
fn attended(table: &[i32], listed: i32, window: u64, divisor: u64) -> Vec<f32> {
    // Page 0 has places 2 and 3, page 1 places 0 and 1: two rows of keys, then two of values.
    let pages = [
        2.0 * 3f32.ln(),
        5.0,
        0.0,
        5.0,
        4.0,
        8.0,
        0.0,
        0.0,
        9.0,
        5.0,
        8.0,
        5.0,
        100.0,
        1.0,
        50.0,
        2.0,
    ];
    let (q, out) = (Arg::Floats(&[1.0, 0.0]), Arg::Floats(&[7.0; 2]));
    let lens = [listed];
    let tables = [Arg::Ints(table), Arg::Ints(&lens), Arg::Ints(&[0, 1])];
    // The values' pointer is the page's middle, given as a second buffer that starts there.
    let (keys, values) = (Arg::Floats(&pages), Arg::Floats(&pages[4..]));
    let words = [1, 1, 1, 2, 2, 2, 32, window, divisor].map(Arg::Word);
    let args: Vec<Arg<'_>> = [q, keys, values, out]
        .into_iter()
        .chain(tables)
        .chain(words)
        .collect();
    run("paged_attention", 1, &args, 3, 2)
}

/// Every page listed. With the divisor 4 and a window of two places the weights are 3/4 and 1/4.
#[test]
fn a_paged_attention_sees_its_window_and_divides_by_the_root_it_is_given() {
    let two_ln_3 = 2.0 * 3f32.ln();
    let attended = |window, divisor| attended(&[1, 0], 4, window, divisor);
    let want = |scores: &[f64], values: &[[f64; 2]], root: f64| {
        let w: Vec<f64> = scores.iter().map(|s| (s / root).exp()).collect();
        let total: f64 = w.iter().sum();
        [0, 1].map(|e| {
            w.iter()
                .zip(values)
                .map(|(w, v)| w * v[e] / total)
                .sum::<f64>()
        })
    };
    let (scores, values) = (
        [9.0, 8.0, f64::from(two_ln_3), 0.0],
        [[100.0, 1.0], [50.0, 2.0], [4.0, 8.0], [0.0, 0.0]],
    );
    let close = |got: &[f32], w: [f64; 2]| {
        got.iter()
            .zip(w)
            .all(|(g, w)| (f64::from(*g) - w).abs() < 1e-5)
    };
    let got = attended(2, 4);
    assert!(close(&got, [3.0, 6.0]), "{got:?}");
    for all in [0, 4, 9] {
        assert!(
            close(&attended(all, 4), want(&scores, &values, 2.0)),
            "a window of {all} places sees all four"
        );
    }
    assert!(
        !close(&got, want(&scores, &values, 2.0)),
        "the window left out"
    );
    assert!(
        !close(&got, want(&scores[1..], &values[1..], 2.0)),
        "one place too many"
    );
    assert!(
        !close(&got, want(&scores[3..], &values[3..], 2.0)),
        "one place too few"
    );
    assert!(
        !close(&got, want(&scores[2..], &values[2..], 2f64.sqrt())),
        "divided by the root of the head's size"
    );
}

/// The page that the window has passed is given back: the table lists the other one alone and the
/// places are counted from its first. The answer is that of the whole request. A table that keeps
/// the page's entry, a count that keeps its places and one place more in the window each give
/// another answer.
#[test]
fn a_page_behind_the_window_can_leave_the_table() {
    let whole = attended(&[1, 0], 4, 2, 4);
    assert_eq!(attended(&[0, 1], 2, 2, 4), whole);
    assert_ne!(
        attended(&[1, 0], 2, 2, 4),
        whole,
        "the page that left is still the first entry"
    );
    assert_ne!(
        attended(&[0, 1], 4, 2, 4),
        whole,
        "its places are still counted"
    );
    assert_ne!(
        attended(&[1, 0], 4, 3, 4),
        whole,
        "a window of three places reads the page that left"
    );
}

/// Two heads of a latent attention over the three places of a request, at place 2, two rows a page,
/// pages 1 and 0. Sizes: nope 2, rope 1, latent 3, value 2.
struct Latent {
    qn: [f32; 4],
    qr: [f32; 2],
    /// For each head two rows that make its key, then two that make its value.
    weight: [f32; 24],
    c: [[f32; 3]; 3],
    k: [f32; 3],
}

const LATENT: Latent = Latent {
    qn: [1.0, -0.5, 0.25, 2.0],
    qr: [1.5, -1.0],
    weight: [
        1.0, 0.0, 0.5, 0.0, 1.0, -1.0, 2.0, 0.0, 0.0, 0.0, 1.0, 1.0, // head 0
        0.5, 0.5, 0.0, -1.0, 0.0, 1.0, 0.0, 3.0, 0.0, 1.0, 0.0, -2.0, // head 1
    ],
    c: [[1.0, 2.0, -1.0], [0.5, -1.0, 2.0], [-1.0, 0.25, 1.0]],
    k: [0.5, -1.0, 2.0],
};

/// The result by the words of the op, with the scale and the place that head `h`'s query takes its
/// turned part from as given. It shares nothing with the kernel.
fn latent_by_the_words(l: &Latent, gain: f64, turned_of: [usize; 2]) -> Vec<f64> {
    let wide = |x: &[f32]| x.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
    let mut out = vec![];
    for (h, turned_of) in turned_of.into_iter().enumerate() {
        let row = |i: usize, j: usize| -> f64 {
            let w = wide(&l.weight[(4 * h + i) * 3..][..3]);
            (0..3).map(|n| w[n] * f64::from(l.c[j][n])).sum()
        };
        let e: Vec<f64> = (0..3)
            .map(|j| {
                let plain = (0..2)
                    .map(|i| f64::from(l.qn[2 * h + i]) * row(i, j))
                    .sum::<f64>();
                let turned = f64::from(l.qr[turned_of]) * f64::from(l.k[j]);
                ((plain + turned) * gain * gain / 3f64.sqrt()).exp()
            })
            .collect();
        let total: f64 = e.iter().sum();
        out.extend((0..2).map(|v| (0..3).map(|j| e[j] / total * row(2 + v, j)).sum::<f64>()));
    }
    out
}

#[test]
fn a_latent_attention_makes_every_heads_keys_and_values_from_the_kept_latent() {
    let l = &LATENT;
    // A page: two latents, then two keys. Page 1 has places 0 and 1, page 0 place 2 and a row of no
    // place.
    let page = |a: usize, b: Option<usize>| {
        let (c, k) = (|j: usize| l.c[j].to_vec(), |j: usize| vec![l.k[j]]);
        let of = |f: &dyn Fn(usize) -> Vec<f32>, n| [f(a), b.map_or(vec![9.0; n], f)].concat();
        [of(&c, 3), of(&k, 1)].concat()
    };
    let pool = [page(2, None), page(0, Some(1))].concat();
    let attended = |table: [i32; 2], gain: u64| {
        let floats = [
            Arg::Floats(&l.qn),
            Arg::Floats(&pool),
            Arg::Floats(&pool[6..]),
            Arg::Floats(&[7.0; 4]),
        ];
        let tables = [Arg::Ints(&table), Arg::Ints(&[3]), Arg::Ints(&[0, 1])];
        let more = [Arg::Floats(&l.qr), Arg::Floats(&l.weight)];
        let words = [1, 2, 2, 1, 3, 2, gain, 4, 2, 2, 32].map(Arg::Word);
        let args: Vec<Arg<'_>> = floats
            .into_iter()
            .chain(tables)
            .chain(more)
            .chain(words)
            .collect();
        run("latent_attention", 1, &args, 3, 4)
    };
    let close = |got: &[f32], w: &[f64]| {
        got.iter()
            .zip(w)
            .all(|(g, w)| (f64::from(*g) - w).abs() < 1e-6)
    };
    let got = attended([1, 0], 5);
    assert!(
        close(&got, &latent_by_the_words(l, 1.25, [0, 1])),
        "{got:?}"
    );
    assert!(
        !close(&got, &latent_by_the_words(l, 1.0, [0, 1])),
        "the gain left out"
    );
    assert!(
        !close(&got, &latent_by_the_words(l, 1.25f64.sqrt(), [0, 1])),
        "the gain once, not squared"
    );
    assert!(
        !close(&got, &latent_by_the_words(l, 1.25, [1, 0])),
        "another head's turned part"
    );
    let zero = Latent {
        qr: [0.0; 2],
        ..LATENT
    };
    assert!(
        !close(&got, &latent_by_the_words(&zero, 1.25, [0, 1])),
        "the turned part left out"
    );
    let other = Latent {
        c: [l.c[2], l.c[0], l.c[1]],
        ..LATENT
    };
    assert!(
        !close(&got, &latent_by_the_words(&other, 1.25, [0, 1])),
        "the latents of other places"
    );
    assert!(
        !close(&attended([0, 1], 5), &latent_by_the_words(l, 1.25, [0, 1])),
        "a table that names the other page"
    );
}

/// The angles of places 0 and 3 at the frequencies 1 and 1 / 4 are 0, 0, 3 and 3 / 4.
#[test]
fn a_turn_is_the_cosine_or_the_sine_of_the_place_times_each_frequency() {
    let turned = |sine: u64| {
        let (places, frequencies, out) = (
            Arg::Ints(&[0, 3]),
            Arg::Floats(&[1.0, 0.25]),
            Arg::Floats(&[7.0; 4]),
        );
        run(
            "turn",
            2,
            &[
                places,
                frequencies,
                out,
                Arg::Word(2),
                Arg::Word(4),
                Arg::Word(sine),
            ],
            2,
            4,
        )
    };
    let angles = [0.0, 0.0, 3.0, 0.75f64];
    assert!(near(&turned(0), &angles.map(f64::cos)));
    assert!(near(&turned(1), &angles.map(f64::sin)));
    assert!(
        !near(&turned(0), &angles.map(f64::sin)),
        "the sines for the cosines"
    );
    assert!(
        !near(&turned(1), &[0.0, 0.0, 3f64.sin(), 3f64.sin()]),
        "one frequency for both"
    );
}
