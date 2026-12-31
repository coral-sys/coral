//! Attention on hand-checked cases: two keys with weights `1/(1+e)` and `e/(1+e)`, the causal and
//! sliding masks, marks, members grouped either way, grouped heads, scores near 2^120 (the range
//! edge), and refused shapes. The wrong-oracle control is the full mask where the op is causal.
use super::super::tests::wrong_oracle_refused;
use super::*;

#[path = "attention_by_fsum.rs"]
mod plain;
use plain::by_fsum;

/// One KV head of width 4 (scale 1/2): `k0 = 0`, `k1 = [2, 0, 0, 0]` give the query `[1, 0, 0, 0]`
/// the scores 0 and 1, so weights `1/(1+e)` and `e/(1+e)`; `v0 = [4, 0, 0, 0]`,
/// `v1 = [0, 8, 0, 0]`.
const K0: &[f64] = &[0.0; 4];
const K1: &[f64] = &[2.0, 0.0, 0.0, 0.0];
const V0: &[f64] = &[4.0, 0.0, 0.0, 0.0];
const V1: &[f64] = &[0.0, 8.0, 0.0, 0.0];
const Q: &[f64] = &[1.0, 0.0, 0.0, 0.0];

fn op(places: usize, mask: Mask, skip: bool) -> Attention {
    Attention {
        places,
        heads: 1,
        kv_heads: 1,
        dim: 4,
        mask,
        skip,
        divisor: 4,
    }
}

/// `[4 / (1 + e), 8 e / (1 + e), 0, 0]`.
fn both() -> [f64; 4] {
    [
        4.0 * 0.268_941_421_369_995_1,
        8.0 * 0.731_058_578_630_004_9,
        0.0,
        0.0,
    ]
}

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-14, "{got:?} vs {want:?}");
    }
}

#[test]
fn the_mask_words_name_one_mask() {
    assert_eq!(Mask::from_attributes(0, 0), Some(Mask::Full));
    assert_eq!(Mask::from_attributes(1, 0), Some(Mask::Causal));
    assert_eq!(Mask::from_attributes(2, 3), Some(Mask::Sliding(3)));
    for (m, w) in [(1, 5), (2, 0), (3, 0), (0, 1)] {
        assert_eq!(Mask::from_attributes(m, w), None, "mask {m} window {w}");
    }
}

/// A decode query (the last key place) sees both keys; a member of other than `places` places is
/// refused.
#[test]
fn a_decode_query_weighs_its_keys_by_the_softmax() {
    let out =
        attention(&op(1, Mask::Causal, false), Q, &[K0, K1], &[V0, V1], None).expect("two steps");
    close(&out.values, &both());
    // What the judge asks of a bound here is some 1e-7. The plain sums' counts every rounding that
    // they may make; the exact way's one a sum.
    assert!(
        out.summed_exactly == 0 && out.bounds.iter().all(|&b| b > 0.0 && b < 1e-13),
        "{:?}",
        out.bounds
    );
    let item = AttentionItem {
        q: Q,
        k: &[K0, K1],
        v: &[V0, V1],
        marks: None,
    };
    let once = exactly(&op(1, Mask::Causal, false), &item);
    assert!(
        once.bounds.iter().all(|&b| b > 0.0 && b < 1e-14),
        "{:?}",
        once.bounds
    );
    let k = [K0, K1].concat();
    let v = [V0, V1].concat();
    let e = attention(&op(1, Mask::Causal, false), Q, &[&k[..]], &[&v[..]], None)
        .expect_err("a member of 2 places");
    assert!(
        e.contains("the words fix"),
        "every member has the op's places: {e}"
    );
}

/// Two queries over two key places: causal, query 0 sees key 0 alone; sliding with window 1, query
/// 1 sees key 1 alone. Control: the full mask gives query 0 both keys.
#[test]
fn the_mask_chooses_the_key_places() {
    let q = [Q, Q].concat();
    let (k, v) = ([K0, K1].concat(), [V0, V1].concat());
    let causal =
        attention(&op(2, Mask::Causal, false), &q, &[&k[..]], &[&v[..]], None).expect("causal");
    assert_eq!(&causal.values[..4], V0, "query 0 sees key 0 alone");
    close(&causal.values[4..], &both());
    let sliding = attention(
        &op(2, Mask::Sliding(1), false),
        &q,
        &[&k[..]],
        &[&v[..]],
        None,
    )
    .expect("sliding");
    assert_eq!(
        &sliding.values[4..],
        V1,
        "window 1: the query's own key place alone"
    );
    let full = attention(&op(2, Mask::Full, false), &q, &[&k[..]], &[&v[..]], None).expect("full");
    close(&full.values[..4], &both());
    wrong_oracle_refused("coral/attention", &causal, &full);
}

/// With `skip`, a key place marked 0 is left out; if a query sees none, the op has no value and the
/// case is refused.
#[test]
fn marks_leave_key_places_out() {
    let a = op(1, Mask::Causal, true);
    let out =
        attention(&a, Q, &[K0, K1], &[V0, V1], Some(&[&[1.0][..], &[0.0][..]])).expect("marks");
    assert_eq!(out.values, V0.to_vec(), "key 1 is left out");
    let none = attention(&a, Q, &[K0, K1], &[V0, V1], Some(&[&[0.0][..], &[0.0][..]]));
    assert!(
        none.expect_err("no key seen").contains("no value"),
        "no key place: the op has no value"
    );
    assert!(
        attention(&a, Q, &[K0, K1], &[V0, V1], None).is_err(),
        "skip without marks"
    );
    assert!(
        attention(&a, Q, &[K0, K1], &[V0, V1], Some(&[&[1.0][..]])).is_err(),
        "one mark member for two"
    );
}

/// Two query heads over one KV head: both read KV head 0, each with its own query.
#[test]
fn grouped_heads_share_their_kv_head() {
    let a = Attention {
        heads: 2,
        ..op(1, Mask::Causal, false)
    };
    let q = [Q, K0].concat();
    let out = attention(&a, &q, &[K0, K1], &[V0, V1], None).expect("two heads");
    close(&out.values[..4], &both());
    assert_eq!(
        &out.values[4..],
        &[2.0, 4.0, 0.0, 0.0],
        "head 1 scores both keys 0: equal weights"
    );
}

/// The divisor is the head's size or the words' own: at 4 times the size each score is half, as it
/// is of half the query.
#[test]
fn the_scores_are_divided_by_the_root_of_the_divisor() {
    let half: Vec<f64> = Q.iter().map(|x| x / 2.0).collect();
    let of = |divisor, q: &[f64]| {
        let a = Attention {
            divisor,
            ..op(1, Mask::Causal, false)
        };
        attention(&a, q, &[K0, K1], &[V0, V1], None)
            .expect("a value")
            .values
    };
    close(&of(16, Q), &of(4, &half));
    assert!(of(16, Q) != of(4, Q), "the divisor changes nothing");
}

/// With queries and keys of 2^60 the scores are near 2^120 and differ by about 2^112: the lower
/// one's weight is exactly 0 and nothing overflows.
#[test]
fn scores_near_the_range_edge_do_not_overflow() {
    let e = 2f64.powi(60);
    let (k0, k1) = (
        [e, 0.0, 0.0, 0.0],
        [e * (1.0 + 2f64.powi(-7)), 0.0, 0.0, 0.0],
    );
    let out = attention(
        &op(1, Mask::Causal, false),
        &[e, 0.0, 0.0, 0.0],
        &[&k0[..], &k1[..]],
        &[V0, V1],
        None,
    )
    .expect("one decode query");
    assert_eq!(out.values, V1.to_vec());
    assert!(
        out.bounds.iter().all(|b| b.is_finite() && *b < 1e-14),
        "{:?}",
        out.bounds
    );
}

#[test]
fn malformed_operands_are_refused() {
    let q2 = [Q, Q, Q].concat();
    assert!(
        attention(&op(3, Mask::Causal, false), &q2, &[K0, K1], &[V0, V1], None).is_err(),
        "members of 1 place, 3 queries"
    );
    assert!(
        attention(&op(1, Mask::Causal, false), Q, &[], &[], None).is_err(),
        "no member"
    );
    assert!(
        attention(&op(1, Mask::Causal, false), Q, &[K0, K1], &[V0], None).is_err(),
        "K and V member counts"
    );
    assert!(
        attention(
            &op(1, Mask::Causal, false),
            Q,
            &[&K0[..3]],
            &[&V0[..3]],
            None
        )
        .is_err(),
        "not whole places"
    );
    let tenth: &[f64] = &[0.1, 0.0, 0.0, 0.0];
    assert!(
        attention(&op(1, Mask::Causal, false), tenth, &[K0], &[V0], None).is_err(),
        "a 53-bit query"
    );
    let a = Attention {
        heads: 3,
        kv_heads: 2,
        ..op(1, Mask::Causal, false)
    };
    assert!(
        attention(&a, &[0.0; 12], &[&[0.0; 8][..]], &[&[0.0; 8][..]], None).is_err(),
        "3 heads over 2 KV heads"
    );
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A value of 8 significant bits (a bf16's) with an exponent in `[-spread, spread]`, either
    /// sign, now and then 0.
    fn bf16(&mut self, spread: i32) -> f64 {
        if self.below(16) == 0 {
            return 0.0;
        }
        let mant = (128 + self.below(128)) as f64 / 128.0;
        let exp = self.below(2 * spread as usize + 1) as i32 - spread;
        mant * 2f64.powi(exp) * if self.next() & 1 == 0 { 1.0 } else { -1.0 }
    }
}

/// How a case's values are drawn.
#[derive(Clone, Copy, Debug)]
enum Draw {
    /// Exponents within this many of 0: small ones keep every score on a grid of 53 bits, large
    /// ones do not.
    Spread(i32),
    /// Every value the same, at the range's edge.
    Equal,
    /// Mostly zeros, the rest at the range's edge.
    OneHot,
    /// One value in four large, the others ones: scores that two numbers hold and one does not.
    LargeBesideOnes,
    /// Plain values, with a NaN and an infinity among V's.
    NonFinite,
}

impl Draw {
    fn values(self, g: &mut Rng, n: usize, is_v: bool) -> Vec<f64> {
        let edge = 2f64.powi(if is_v { 110 } else { 60 });
        let mut xs: Vec<f64> = (0..n)
            .map(|_| match self {
                Draw::Spread(s) => g.bf16(s),
                Draw::Equal => edge,
                Draw::OneHot if g.below(8) > 0 => 0.0,
                Draw::LargeBesideOnes => [2f64.powi(42), 1.0, -1.0, 1.0][g.below(4)],
                Draw::OneHot => edge * if g.next() & 1 == 0 { 1.0 } else { -1.0 },
                Draw::NonFinite => g.bf16(3),
            })
            .collect();
        if let (Draw::NonFinite, true) = (self, is_v) {
            let (a, b) = (g.below(n), g.below(n));
            xs[a] = f64::NAN;
            xs[b] = f64::INFINITY;
        }
        xs
    }
}

const DRAWS: [Draw; 9] = [
    Draw::Spread(0),
    Draw::Spread(3),
    Draw::Spread(9),
    Draw::Spread(20),
    Draw::Spread(60),
    Draw::Equal,
    Draw::OneHot,
    Draw::LargeBesideOnes,
    Draw::NonFinite,
];

fn slices(rows: &[Vec<f64>]) -> Vec<&[f64]> {
    rows.iter().map(|x| &x[..]).collect()
}

fn bits(v: &Value) -> (Vec<u64>, Vec<u64>) {
    let of = |xs: &[f64]| {
        xs.iter()
            .map(|x| if x.is_nan() { u64::MAX } else { x.to_bits() })
            .collect()
    };
    (of(&v.values), of(&v.bounds))
}

/// An attention drawn by `g`, with its members of keys and of values, its marks and three queries.
struct Case {
    a: Attention,
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    marks: Vec<Vec<f64>>,
    queries: Vec<Vec<f64>>,
}

impl Case {
    fn drawn(g: &mut Rng, draw: Draw) -> Case {
        let (kv_heads, group) = (1 + g.below(2), 1 + g.below(6));
        let a = Attention {
            places: 1 + g.below(3),
            heads: kv_heads * group,
            kv_heads,
            dim: [4, 8, 16, 21][g.below(4)],
            mask: [Mask::Full, Mask::Causal, Mask::Sliding(5)][g.below(3)],
            skip: g.below(4) == 0,
            divisor: [4, 8, 16, 21, 168][g.below(5)],
        };
        let (members, size) = (1 + g.below(30), a.places * kv_heads * a.dim);
        let mut of = |is_v: bool| -> Vec<Vec<f64>> {
            (0..members).map(|_| draw.values(g, size, is_v)).collect()
        };
        let (k, v) = (of(false), of(true));
        // The last member is marked, so every query of a causal mask sees a key.
        let marks = (0..members)
            .map(|m| {
                (0..a.places)
                    .map(|_| f64::from(m == members - 1 || g.below(3) > 0))
                    .collect()
            })
            .collect();
        let queries = (0..3)
            .map(|_| draw.values(g, a.places * a.heads * a.dim, false))
            .collect();
        Case {
            a,
            k,
            v,
            marks,
            queries,
        }
    }
}

/// The item's heads, each on the exact way.
fn exactly(a: &Attention, item: &AttentionItem<'_>) -> Value {
    let read = Reads::of(a, item, &mut HashSet::new()).expect("operands");
    let mut all = Value::of(vec![], vec![]);
    for n in 0..a.places * a.heads {
        let (keys, values) = read.rows(a, n / a.heads, n % a.heads / (a.heads / a.kv_heads));
        let head = read.head(a, n, (&keys, &values));
        all.values.extend(head.values);
        all.bounds.extend(head.bounds);
        all.also.extend(head.also);
    }
    all
}

/// On the exact way the values and the bounds are the ones every sum through `fsum` gives, bit for
/// bit: over plain values, values too far apart for plain sums, the corners, and values that are
/// not finite; every mask, grouped heads, marks. The plain way's values lie within both bounds of
/// them, so it leaves no head that it cannot judge, and the items of one call, which share their
/// members, get what each gets alone.
#[test]
fn both_ways_give_what_fsum_gives() {
    let mut g = Rng(7);
    let (mut heads, mut left) = (0, 0);
    for (n, draw) in (0..270).map(|n| (n, DRAWS[n % DRAWS.len()])) {
        let case = Case::drawn(&mut g, draw);
        let a = case.a;
        let (k, v, marks) = (slices(&case.k), slices(&case.v), slices(&case.marks));
        // Three items over the first members, each with a query of its own.
        let from = [0, k.len() / 2, k.len() - 1];
        let items: Vec<AttentionItem<'_>> = (0..3)
            .map(|i| AttentionItem {
                q: &case.queries[i],
                k: &k[from[i]..],
                v: &v[from[i]..],
                marks: a.skip.then_some(&marks[from[i]..]),
            })
            .collect();
        let together = attention_items(&a, &items).expect("items");
        for (i, item) in items.iter().enumerate() {
            let what = format!("case {n} {draw:?} {a:?} item {i}");
            let want = by_fsum(&a, item.q, item.k, item.v, item.marks).expect("by fsum");
            assert!(
                bits(&exactly(&a, item)) == bits(&want),
                "{what}: other bits on the exact way"
            );
            let alone = attention(&a, item.q, item.k, item.v, item.marks).expect("alone");
            assert!(
                bits(&together[i]) == bits(&alone),
                "{what}: other bits beside other items"
            );
            for (c, x) in want.values.iter().enumerate() {
                let (got, room) = (alone.values[c], alone.bounds[c] + want.bounds[c]);
                assert!(
                    alone.bounds[c].is_finite() || !x.is_finite(),
                    "{what}, number {c}: {x} without a bound"
                );
                let same = got.to_bits() == x.to_bits() || got.is_nan() && x.is_nan();
                assert!(
                    same || (got - x).abs() <= room,
                    "{what}, number {c}: {got} for {x}, both bounds {room}"
                );
            }
            (heads, left) = (heads + a.places * a.heads, left + alone.summed_exactly);
        }
        the_added_part_is_the_plain_statements(&a, &items[0]);
    }
    println!("{left} of {heads} heads were summed exactly");
    assert!(
        left > heads / 4 && left < heads * 3 / 4,
        "{left} of {heads} heads on the exact way: one way is hardly asked"
    );
}

/// **Beside each value stands what the rule adds for its terms**, by the plain statement:
/// `5 * 2^-10` of the attention over the values' sizes. Never more than that, and less by no more
/// than the oracle's error.
fn the_added_part_is_the_plain_statements(a: &Attention, item: &AttentionItem<'_>) {
    let abs: Vec<Vec<f64>> = item
        .v
        .iter()
        .map(|v| v.iter().map(|x| x.abs()).collect())
        .collect();
    let sizes = by_fsum(a, item.q, item.k, &slices(&abs), item.marks).expect("by fsum");
    for (way, got, of_sizes) in [
        (
            "exact",
            exactly(a, item),
            exactly(
                a,
                &AttentionItem {
                    v: &slices(&abs),
                    ..*item
                },
            ),
        ),
        (
            "plain",
            attention(a, item.q, item.k, item.v, item.marks).expect("the same operands"),
            attention(a, item.q, item.k, &slices(&abs), item.marks).expect("the same operands"),
        ),
    ] {
        assert_eq!(got.also.len(), sizes.values.len());
        for (i, s) in sizes.values.iter().enumerate() {
            // A value that is no number has no sum: then nothing is added, and the judge asks an
            // infinity for itself.
            if !s.is_finite() {
                assert!(
                    got.also[i] == 0.0,
                    "{way}, {i}: {} beside a sum of {s}",
                    got.also[i]
                );
                continue;
            }
            let (want, least) = (
                5.0 / 1024.0 * s,
                5.0 / 1024.0 * (s - 2.0 * (sizes.bounds[i] + of_sizes.bounds[i])),
            );
            let also = got.also[i];
            assert!(
                also <= want && also >= least * (1.0 - 1e-12),
                "{way}, {i}: {also} of {want}"
            );
        }
    }
}

/// A score whose products lie one bit too far apart for plain additions takes `fsum`: the plain sum
/// would lose the last bit, and with it the difference of two scores.
#[test]
fn a_score_one_bit_past_the_grid_is_summed_exactly() {
    // The products of `k0` are 2^53, 1 and 0: their sum has 54 bits. `k1` scores 2^53.
    let q = [2f64.powi(26), 1.0, 0.0, 0.0];
    let k0 = [2f64.powi(27), 1.0, 0.0, 0.0];
    let k1 = [2f64.powi(27), 0.0, 0.0, 0.0];
    assert_eq!(
        exact::dot(&q, &k0),
        exact::dot(&q, &k1),
        "plain additions lose the one"
    );
    let (gq, g0) = (
        BitGrid::of(&q).expect("finite"),
        BitGrid::of(&k0).expect("finite"),
    );
    assert!(!gq.plain_dot_is_exact(g0, 4), "so the grid refuses them");
    let a = op(1, Mask::Causal, false);
    let got = attention(&a, &q, &[&k0, &k1], &[V0, V1], None).expect("two keys");
    // The scores differ by 1, scaled by 1/2: weights e^(1/2) and 1.
    let e = 0.5f64.exp();
    close(
        &got.values,
        &[4.0 * e / (1.0 + e), 8.0 / (1.0 + e), 0.0, 0.0],
    );
    let item = AttentionItem {
        q: &q,
        k: &[&k0, &k1],
        v: &[V0, V1],
        marks: None,
    };
    assert_eq!(
        bits(&exactly(&a, &item)),
        bits(&by_fsum(&a, &q, item.k, item.v, None).expect("by fsum"))
    );
    assert_eq!(
        got.summed_exactly, 1,
        "plain scores of 2^53 say nothing of a difference of 1"
    );
}

/// The first refused item is named, and no other item's answer hides it.
#[test]
fn a_refused_item_is_named() {
    let a = op(1, Mask::Causal, false);
    let (k, v, tenth): (&[&[f64]], &[&[f64]], &[f64]) =
        (&[K0, K1], &[V0, V1], &[0.1, 0.0, 0.0, 0.0]);
    let bad: &[&[f64]] = &[K0, tenth];
    let of = |k| AttentionItem {
        q: Q,
        k,
        v,
        marks: None,
    };
    let (i, why) = attention_items(&a, &[of(k), of(bad), of(k)]).expect_err("a 53-bit key");
    assert!(i == 1 && why.contains("26 significant bits"), "{i}: {why}");
}

/// Each attention that has a rule lets the rows of a request see each other, and no other operator
/// does: a new one that is not told so would have its rows asked as if they were strangers.
#[test]
fn every_attention_with_a_rule_lets_a_requests_rows_see_each_other() {
    let of_rules = crate::policy::RULES.iter().map(|r| r.0);
    let attentions: Vec<&str> = of_rules.clone().filter(|id| id.contains("atten")).collect();
    assert_eq!(
        attentions,
        [
            "coral/attention",
            "coral/attention-scaled",
            "coral/mla-attend-latent"
        ]
    );
    for id in of_rules {
        assert_eq!(rows_see_each_other(id), attentions.contains(&id), "{id}");
    }
}

/// **A result of 0 has a bound that every format can be judged by**, also where a key without any
/// weight has a value far beyond the formats: there the plain way has none, and the head goes the
/// exact way. Beside a value that a format holds it needs no exact sum.
#[test]
fn a_column_of_zeros_keeps_its_bound_beside_a_huge_value() {
    let a = Attention {
        dim: 2,
        divisor: 1,
        ..op(1, Mask::Full, false)
    };
    // The second key's weight is `e^-1000`, which is 0 here.
    let (q, k): (&[f64], &[&[f64]]) = (&[1000.0, 0.0], &[&[1.0, 0.0], &[0.0, 0.0]]);
    for (value, exactly) in [(1e308, 1), (1e290, 1), (3e38, 0), (0.0, 0)] {
        let got = attention(&a, q, k, &[&[0.0, 0.0], &[value, 0.0]], None).expect("a value");
        // What the judge asks beside the smallest step of an `f32`, for the column that no huge
        // value is in.
        let asked = f64::from(f32::from_bits(1)) / 65536.0;
        assert!(
            got.bounds.iter().all(|b| b.is_finite()) && got.bounds[1] <= asked,
            "{value}: {:?}",
            got.bounds
        );
        assert_eq!(
            (&got.values[..], got.summed_exactly),
            (&[0.0, 0.0][..], exactly),
            "{value}"
        );
    }
}

/// **The number of threads changes no bit** of a value, a bound or what the rule adds: neither for
/// whole items nor for the heads of one.
#[test]
fn one_eight_and_all_threads_give_the_same_bits() {
    let mut g = Rng(11);
    let a = Attention {
        places: 1,
        heads: 16,
        kv_heads: 2,
        dim: 16,
        mask: Mask::Causal,
        skip: false,
        divisor: 16,
    };
    let mut of = |n: usize, size: usize| -> Vec<Vec<f64>> {
        (0..n)
            .map(|_| Draw::Spread(3).values(&mut g, size, false))
            .collect()
    };
    let (k, v, q) = (of(300, 32), of(300, 32), of(5, 256));
    let (k, v) = (slices(&k), slices(&v));
    let one = |i: usize| attention(&a, &q[i], &k[i..], &v[i..], None).expect("a value");
    let all = std::thread::available_parallelism().map_or(1, |t| t.get());
    let on = |threads: usize| -> Vec<_> {
        let values = super::super::map_on(threads, q.len(), &one);
        values
            .iter()
            .map(|x| {
                (
                    bits(x),
                    x.also.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                )
            })
            .collect()
    };
    let want = on(1);
    for threads in [2, 8, all, 3 * all] {
        assert!(on(threads) == want, "{threads} threads: other bits");
    }
}
