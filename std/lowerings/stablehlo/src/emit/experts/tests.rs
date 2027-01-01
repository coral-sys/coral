//! Each operator against its meaning, worked out here number by number in f64: a loop over the rows
//! and over the experts that each takes.
use super::fused::{experts_sum, ChipExperts};
use super::*;
use crate::emit::shared_out;
use crate::cases::{builder, finish, given, on_one_chip, write_case, Given};
use crate::ir::Order;
use crate::tests::near::{
    exact, is_seen, limit, numbers_of, sum, times, NearNumber, BF16, F32_, FUNCTION,
};
use Element::{Bf16, F32, I32};

/// `n` numbers of three bits behind the point, from -2 to 2 and no two neighbours alike. Each is a
/// bf16 number.
pub(crate) fn uneven(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * i * 7 + i * 13 + seed * 11) % 33) as f64 / 8.0 - 2.0)
        .collect()
}

/// Case `name` of operator `id`: the inputs are each item's own.
fn operator_case(
    name: &str,
    id: &str,
    words: &[u64],
    inputs: &[Given],
    wanted: Vec<f64>,
    tolerance: f64,
) {
    let rows = inputs[0].shape[0];
    on_one_chip(name, inputs, &[wanted], tolerance, |b, values| {
        let operands: Vec<OperatorInput> = values.iter().map(|v| OperatorInput::Rows(*v)).collect();
        let made =
            crate::emit::operator(b, id, words, rows, &operands)?.expect("it has a lowering");
        assert_eq!(b.shape(made)[0], rows);
        Ok(vec![made])
    });
}

/// The best `chosen` of a row, one after another: the largest logit left, of equal ones the first.
pub(crate) fn best(logits: &[f64], chosen: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = vec![];
    for _ in 0..chosen {
        let mut top: Option<usize> = None;
        for e in (0..logits.len()).filter(|e| !ids.contains(e)) {
            if top.is_none_or(|t| logits[e] > logits[t]) {
                top = Some(e);
            }
        }
        ids.push(top.expect("an expert is left"));
    }
    ids
}

/// Logits with equal ones inside the choice, at its edge and everywhere, and one row of different
/// ones.
const LOGITS: [[f64; 6]; 4] = [
    [1.0, 3.0, 3.0, -2.0, 3.0, 0.5],
    [5.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    [-4.0, -4.0, -4.0, -4.0, -4.0, -4.0],
    [0.25, -1.5, 7.0, 2.5, -90.0, 2.75],
];

#[test]
fn a_choice_takes_the_first_of_equal_experts() {
    let logits = LOGITS.concat();
    let ids: Vec<f64> = LOGITS
        .iter()
        .flat_map(|r| best(r, 3))
        .map(|e| e as f64)
        .collect();
    assert_eq!(&ids[..6], &[1.0, 2.0, 4.0, 0.0, 1.0, 2.0]);
    // Numbers of experts: tolerance 0.
    operator_case(
        "expert-choice",
        "coral/expert-choice",
        &[6, 3, 0, 1, 1],
        &[given(Bf16, &[4, 6], logits)],
        ids,
        0.0,
    );
}

#[test]
fn weights_are_shares_of_all_or_of_the_chosen() {
    let ids: Vec<Vec<usize>> = LOGITS.iter().map(|r| best(r, 3)).collect();
    for (normalized, up, under) in [(1, 1, 1), (0, 3, 2)] {
        let mut wanted = vec![];
        for (row, ids) in LOGITS.iter().zip(&ids) {
            let e = |l: f64| l.exp();
            let whole: f64 = if normalized == 1 {
                ids.iter().map(|i| e(row[*i])).sum()
            } else {
                row.iter().map(|l| e(*l)).sum()
            };
            wanted.extend(
                ids.iter()
                    .map(|i| up as f64 / under as f64 * e(row[*i]) / whole),
            );
        }
        // The logits and the difference to the largest are exact. A share is an exponential over a
        // sum of up to 6, so of two that are right to FUNCTION, and is rounded by 6 additions, the
        // division and the factor. No share is over the factor.
        let limit = up as f64 / under as f64 * (2.0 * FUNCTION + 8.0 * F32_);
        operator_case(
            &format!("expert-weights-{normalized}"),
            "coral/expert-weights",
            &[6, 3, 0, normalized, up, under, 1],
            &[
                given(Bf16, &[4, 6], LOGITS.concat()),
                given(
                    I32,
                    &[4, 3],
                    ids.concat().iter().map(|i| *i as f64).collect::<Vec<_>>(),
                ),
            ],
            wanted,
            limit,
        );
    }
}

/// The root of the softplus: DeepSeek-V4's score of a logit.
fn score(l: f64) -> f64 {
    (l.max(0.0) + (-l.abs()).exp().ln_1p()).sqrt()
}

/// A bias for each expert: by it a row takes others than those with the largest logits.
const BIAS: [f64; 6] = [0.0, 0.0, 0.0, 2.0, 0.0, -1.0];

#[test]
fn a_routed_choice_ranks_by_the_score_and_the_bias() {
    let ids: Vec<f64> = LOGITS
        .iter()
        .flat_map(|row| {
            let ranking: Vec<f64> = (0..6).map(|e| score(row[e]) + BIAS[e]).collect();
            best(&ranking, 3)
        })
        .map(|e| e as f64)
        .collect();
    assert_eq!(&ids[..6], &[3.0, 1.0, 2.0, 3.0, 0.0, 1.0]);
    let inputs = [
        given(Bf16, &[4, 6], LOGITS.concat()),
        given(F32, &[6], BIAS.to_vec()),
    ];
    // Numbers of experts: tolerance 0. No two rankings of a row are nearer than 0.05, but for those
    // that are equal.
    on_one_chip("routed-choice", &inputs, &[ids], 0.0, |b, values| {
        let operands = [
            OperatorInput::Rows(values[0]),
            OperatorInput::Flat(values[1]),
        ];
        Ok(vec![routed::routed_choice(b, &[6, 3], 4, &operands)?])
    });
}

#[test]
fn routed_weights_are_shares_of_the_chosen_scores() {
    let ids: Vec<Vec<usize>> = LOGITS.iter().map(|r| best(r, 3)).collect();
    let mut wanted = vec![];
    for (row, ids) in LOGITS.iter().zip(&ids) {
        let whole: f64 = ids.iter().map(|i| score(row[*i])).sum();
        wanted.extend(ids.iter().map(|i| 1.5 * score(row[*i]) / whole));
    }
    // A score is the root of a sum of two numbers above 0, the second a logarithm of an
    // exponential: right to 2 FUNCTION and a rounding, which the root halves, and to the root's own
    // FUNCTION. A share is of two such, and is rounded by 2 additions, the division and the factor.
    // No share is over the factor.
    let limit = 1.5 * (4.0 * FUNCTION + 6.0 * F32_);
    let numbers = ids.concat().iter().map(|i| *i as f64).collect::<Vec<_>>();
    // A choice gives its numbers in 32 bits, the checkpoint's own table in 64.
    for (name, element) in [
        ("routed-weights", I32),
        ("routed-weights-i64", Element::I64),
    ] {
        operator_case(
            name,
            "coral/routed-weights",
            &[6, 3, 15, 10, 1],
            &[
                given(Bf16, &[4, 6], LOGITS.concat()),
                given(element, &[4, 3], numbers.clone()),
            ],
            wanted.clone(),
            limit,
        );
    }
}

/// The sizes of the experts of the cases: 7 of 8 numbers inside, rows of 8, and 5 rows that take 3
/// each.
pub(crate) const X: usize = 7;
pub(crate) const D: usize = 8;
pub(crate) const F: usize = 8;
pub(crate) const R: usize = 5;
pub(crate) const E: usize = 3;
/// Every row takes expert 2, and no row takes expert 5 or 6.
pub(crate) const IDS: [[usize; E]; R] = [[2, 0, 4], [1, 2, 3], [4, 3, 2], [2, 1, 0], [3, 2, 4]];

/// The numbers of a layer's experts.
pub(crate) struct Layer {
    pub x: Vec<f64>,
    /// `[X, 2, F, D]`.
    pub gate_up: Vec<f64>,
    /// `[X, D, F]`.
    pub down: Vec<f64>,
}

/// What each row gives to each of its experts.
pub(crate) fn weights_of_rows() -> Vec<f64> {
    (0..R * E)
        .map(|i| [0.5, 0.3125, 0.1875, 0.75, 0.125][i % 5])
        .collect()
}

impl Layer {
    /// The sums on `chips` chips whose numbers are rounded by `unit`, one row and one of its
    /// experts after another. What is rounded, in the program's order:
    /// - each product with gate and up, a sum of `D` in f32, once to `unit`;
    /// - in f32 the logistic, `silu`, its product with up, and that with the row's weight for the
    ///   expert; then once to `unit`, in front of the last product;
    /// - the last product, a sum of a chip's `X * F / chips` numbers in f32, once to `unit`, and
    ///   `chips - 1` additions over the chips in `unit`.
    pub fn sums(&self, unit: f64, chips: usize) -> Vec<NearNumber> {
        let (gate_up, down) = (exact(&self.gate_up), exact(&self.down));
        let weights = exact(&weights_of_rows());
        let mut out = vec![];
        for (r, ids) in IDS.iter().enumerate() {
            let x = exact(&self.x[r * D..][..D]);
            let taken: Vec<(usize, NearNumber)> =
                (0..E).map(|j| (ids[j], weights[r * E + j])).collect();
            let mut terms: Vec<Vec<NearNumber>> = vec![vec![]; D];
            for (e, weight) in taken {
                let both = times(&gate_up[e * 2 * F * D..][..2 * F * D], &x);
                let both: Vec<NearNumber> = both.into_iter().map(|n| n.rounded(unit)).collect();
                let inside = (0..F).map(|f| {
                    let silu = both[f].times(both[f].logistic()).rounded(F32_);
                    silu.times(both[F + f]).rounded(F32_)
                });
                for (f, n) in inside.enumerate() {
                    let n = n.times(weight).rounded(F32_).rounded(unit);
                    for (d, terms) in terms.iter_mut().enumerate() {
                        terms.push(n.times(down[(e * D + d) * F + f]));
                    }
                }
            }
            let inside = (X * F / chips, F32_);
            out.extend(terms.iter().map(|t| sum(t, &[inside, (chips, unit)])));
        }
        out
    }
}

/// An array of a case on several chips: whole on each, or cut along an axis into parts, each for
/// `chips / parts` chips in a row.
struct Laid {
    whole: Given,
    cut: Option<(usize, usize)>,
}

fn laid(whole: Given, cut: Option<(usize, usize)>) -> Laid {
    Laid { whole, cut }
}

impl Laid {
    /// What chip `chip` of `chips` has.
    fn on(&self, chip: usize, chips: usize) -> Given {
        let Some((axis, parts)) = self.cut else {
            return self.whole.clone();
        };
        let mut shape = self.whole.shape.clone();
        let behind: u64 = shape[axis + 1..].iter().product();
        let all = shape[axis] as usize;
        let along = all / parts;
        let first = chip * parts / chips * along;
        let here = |i: &usize| (first..first + along).contains(&(i / behind as usize % all));
        let numbers = &self.whole.numbers;
        let own: Vec<f64> = (0..numbers.len())
            .filter(here)
            .map(|i| numbers[i])
            .collect();
        shape[axis] = along as u64;
        given(self.whole.element, &shape, own)
    }
}

/// Case `name` on `chips` chips, each with its part of the inputs; every chip has to give `wanted`.
fn on_chips(
    name: &str,
    chips: usize,
    inputs: &[Laid],
    wanted: &[NearNumber],
    build: impl FnOnce(&mut ModuleBuilder, &[Val]) -> Result<Val, EmitError>,
) {
    let first: Vec<Given> = inputs.iter().map(|i| i.on(0, chips)).collect();
    let mut b = builder(chips as u64, &first);
    let values: Vec<Val> = (0..inputs.len() as u32).map(Val).collect();
    let made = build(&mut b, &values).unwrap_or_else(|why| panic!("{name}: {why:?}"));
    let numbers: Vec<Vec<Vec<f64>>> = (inputs.iter())
        .map(|i| (0..chips).map(|chip| i.on(chip, chips).numbers).collect())
        .collect();
    let numbers_wanted = vec![numbers_of(wanted); chips];
    write_case(
        name,
        &finish(b, vec![made]),
        &numbers,
        &[numbers_wanted],
        limit(wanted),
    );
}

/// The rows of a case, their experts and the weights of these.
fn rows_and_choice(element: Element, x: &[f64]) -> [Laid; 3] {
    let ids: Vec<f64> = IDS.concat().iter().map(|e| *e as f64).collect();
    let (rows, width, chosen) = (R as u64, D as u64, E as u64);
    [
        laid(given(element, &[rows, width], x), None),
        laid(given(I32, &[rows, chosen], ids), None),
        laid(given(F32, &[rows, chosen], weights_of_rows()), None),
    ]
}

pub(crate) const GATE_UP: [u64; 4] = [X as u64, 2, F as u64, D as u64];
pub(crate) const DOWN: [u64; 3] = [X as u64, D as u64, F as u64];

/// `v` divided by `by`, a power of two: so each stays a bf16 number.
pub(crate) fn over(by: f64, v: Vec<f64>) -> Vec<f64> {
    v.iter().map(|n| n / by).collect()
}

/// A planted fault of the sums: `silu(up) * gate`, which looks like the right thing in its shapes.
fn with_gate_and_up_exchanged(of: &Layer) -> Layer {
    let halves = of.gate_up.chunks(2 * F * D);
    Layer {
        x: of.x.clone(),
        gate_up: halves
            .flat_map(|m| [&m[F * D..], &m[..F * D]].concat())
            .collect(),
        down: of.down.clone(),
    }
}

/// Each chip has its part of the inner width of every expert, and the parts of the sum are added.
#[test]
fn the_parts_of_the_experts_add_up_on_1_4_and_8_chips() {
    let mut layer = Layer {
        x: uneven(R * D, 4),
        gate_up: over(4.0, uneven(X * 2 * F * D, 6)),
        down: uneven(X * D * F, 7),
    };
    // The expert that no row takes has numbers whose products are past the largest f32: nothing of
    // them may reach a row.
    layer.gate_up[5 * 2 * F * D..][..2 * F * D].fill(2f64.powi(126));
    layer.down[5 * D * F..][..D * F].fill(-(2f64.powi(126)));
    for (element, bits, unit) in [(F32, "f32", F32_), (Bf16, "bf16", BF16)] {
        for chips in [1, 4, 8] {
            let wanted = layer.sums(unit, chips);
            let faulty = with_gate_and_up_exchanged(&layer).sums(unit, chips);
            is_seen("experts", &wanted, &faulty);
            let mut inputs = Vec::from(rows_and_choice(element, &layer.x));
            let cut = Some((2, chips));
            inputs.push(laid(given(element, &GATE_UP, layer.gate_up.clone()), cut));
            inputs.push(laid(given(element, &DOWN, layer.down.clone()), cut));
            let name = format!("experts-sum-{bits}-{chips}");
            on_chips(&name, chips, &inputs, &wanted, |b, v| {
                let experts = ChipExperts {
                    gate_up: v[3],
                    down: v[4],
                };
                let made = experts_sum(b, v[0], v[1], v[2], experts)?;
                b.all_reduce(made, chips as u64)
            });
        }
    }
}

/// A row with a number that is none, and one whose products overflow, beside healthy rows that take
/// the same expert: the healthy rows' results keep every bit. The program computes both sums, of
/// healthy rows alone and with the two made sick, and says where the bits are equal: everywhere in
/// a healthy row, nowhere in a sick one. Rows go in as bits, since a case has no word for no
/// number.
#[test]
fn a_sick_row_changes_no_other_row() {
    let bits = |v: f64| f64::from((v as f32).to_bits() >> 16);
    let healthy: Vec<f64> = uneven(R * D, 4).into_iter().map(bits).collect();
    let mut sick = healthy.clone();
    sick[D + 3] = f64::from(0x7fc0);
    sick[3 * D..][..D].fill(bits(2f64.powi(100)));
    let is_sick = |i: usize| [1, 3].contains(&(i / D));
    let equal: Vec<f64> = (0..R * D)
        .map(|i| f64::from(u8::from(!is_sick(i))))
        .collect();
    let [_, ids, weights] = rows_and_choice(F32, &healthy);
    let rows = [R as u64, D as u64];
    let inputs = [
        given(Element::U16, &rows, healthy),
        given(Element::U16, &rows, sick),
        ids.whole,
        weights.whole,
        given(Bf16, &GATE_UP, over(4.0, uneven(X * 2 * F * D, 6))),
        given(Bf16, &DOWN, uneven(X * D * F, 7)),
    ];
    on_one_chip(
        "sick-rows",
        &inputs,
        std::slice::from_ref(&equal),
        0.0,
        |b, v| {
            let experts = ChipExperts {
                gate_up: v[4],
                down: v[5],
            };
            let mut sum = |x: Val| {
                let x = b.bits_as(x, Bf16)?;
                let sum = experts_sum(b, x, v[2], v[3], experts)?;
                b.bits_as(sum, Element::U16)
            };
            let (alone, beside) = (sum(v[0])?, sum(v[1])?);
            Ok(vec![b.compare(Order::Eq, alone, beside)?])
        },
    );
}

/// The first of four chips has two equal logits at the edge of the choice; on the others the second
/// of them is one bf16 step larger, so that by themselves they would take that expert. All use the
/// first chip's: the ids that they give, the weights and the sum are those of `IDS`.
#[test]
fn four_chips_whose_logits_differ_in_a_tie_take_the_same_experts() {
    let (chips, rival) = (4, 6);
    let logits = |chip: usize| {
        let row = |ids: &[usize; E]| {
            assert!(
                !ids.contains(&rival) && ids[2] < rival,
                "the first of equals is taken"
            );
            let mut row = [-1.0; X];
            for (j, e) in ids.iter().enumerate() {
                row[*e] = [3.0, 2.0, 1.0][j];
            }
            row[rival] = if chip == 0 { 1.0 } else { 1.0 + 2.0 * BF16 };
            assert_eq!(best(&row, E) == *ids, chip == 0);
            row
        };
        IDS.iter().flat_map(row).collect::<Vec<f64>>()
    };
    let layer = Layer {
        x: uneven(R * D, 4),
        gate_up: over(4.0, uneven(X * 2 * F * D, 6)),
        down: uneven(X * D * F, 7),
    };
    let [x, _, given_weights] = rows_and_choice(F32, &layer.x);
    let cut = Some((2, chips));
    let laid = [
        x,
        given_weights,
        laid(given(F32, &GATE_UP, layer.gate_up.clone()), cut),
        laid(given(F32, &DOWN, layer.down.clone()), cut),
    ];
    let mut first: Vec<Given> = laid.iter().map(|i| i.on(0, chips)).collect();
    let (rows, count, chosen) = (R as u64, X as u64, E as u64);
    first.push(given(Bf16, &[rows, count], logits(0)));
    let mut b = builder(chips as u64, &first);
    let own = OperatorInput::Rows(Val(4));
    let mut make = |id: &str, words: &[u64], inputs: &[OperatorInput]| {
        let made = crate::emit::operator(&mut b, id, words, rows, inputs);
        made.expect("fits").expect("it has a lowering")
    };
    let ids = make("coral/expert-choice", &[count, chosen, 0, 1, 1], &[own]);
    let words = [count, chosen, 0, 1, 1, 1, 1];
    let weights = make(
        "coral/expert-weights",
        &words,
        &[own, OperatorInput::Rows(ids)],
    );
    let experts = ChipExperts {
        gate_up: Val(2),
        down: Val(3),
    };
    let sum = experts_sum(&mut b, Val(0), ids, Val(1), experts).expect("fits");
    let sum = b.all_reduce(sum, chips as u64).expect("fits");
    let mut inputs: Vec<Vec<Vec<f64>>> = (laid.iter())
        .map(|i| (0..chips).map(|chip| i.on(chip, chips).numbers).collect())
        .collect();
    inputs.push((0..chips).map(logits).collect());
    // Of the three taken, which are the same on all chips: 1, 1 / e and 1 / e^2 over their sum. Two
    // functions, two additions and a division.
    let e = [2f64, 1.0, 0.0].map(f64::exp);
    let shares = e.map(|v| v / e.iter().sum::<f64>());
    let of_shares = 2.0 * FUNCTION + 4.0 * F32_;
    let sums = layer.sums(F32_, chips);
    let taken: Vec<f64> = IDS.concat().iter().map(|e| *e as f64).collect();
    let on_all = |v: Vec<f64>| vec![v; chips];
    write_case(
        "experts-of-a-tie-4",
        &finish(b, vec![ids, weights, sum]),
        &inputs,
        &[
            on_all(taken),
            on_all(shares.repeat(R)),
            on_all(numbers_of(&sums)),
        ],
        limit(&sums).max(of_shares),
    );
}

/// Four chips with one row each take the experts of their own rows, and every chip has them all, in
/// the chips' order. No two rows take the same ones, so another order would be seen.
#[test]
fn each_chip_takes_the_experts_of_its_own_rows() {
    let mut logits = LOGITS;
    logits[2][5] = 1.0;
    let chips = logits.len();
    let ids: Vec<Vec<usize>> = logits.iter().map(|r| best(r, 3)).collect();
    for (i, a) in ids.iter().enumerate() {
        assert!(!ids[..i].contains(a), "each row takes others");
    }
    let whole = laid(given(Bf16, &[4, 6], logits.concat()), None);
    let ids: Vec<f64> = ids.concat().iter().map(|e| *e as f64).collect();
    let wanted = exact(&ids);
    on_chips(
        "expert-choice-by-owners-4",
        chips,
        &[whole],
        &wanted,
        |b, v| {
            let scores = shared_out::own_rows_of(b, v[0], 4)?;
            assert_eq!(b.shape(scores.own), [1, 6]);
            let taken = shared_out::chosen(b, &[6, 3, 0, 1, 1], 4, scores, None)?;
            Ok(taken.all)
        },
    );
}

/// The same by DeepSeek-V4's ranking: the score of each expert and a bias, which every chip has.
#[test]
fn each_chip_ranks_the_experts_of_its_own_rows() {
    let mut logits = LOGITS;
    logits[2][5] = 1.0;
    let chips = logits.len();
    let ranked = |row: &[f64; 6]| {
        let ranking: Vec<f64> = (0..6).map(|e| score(row[e]) + BIAS[e]).collect();
        best(&ranking, 3)
    };
    let ids: Vec<Vec<usize>> = logits.iter().map(ranked).collect();
    for (i, a) in ids.iter().enumerate() {
        assert!(!ids[..i].contains(a), "each row takes others");
    }
    let whole = |shape: &[u64], element, v: Vec<f64>| laid(given(element, shape, v), None);
    let inputs = [
        whole(&[4, 6], Bf16, logits.concat()),
        whole(&[6], F32, BIAS.to_vec()),
    ];
    let ids: Vec<f64> = ids.concat().iter().map(|e| *e as f64).collect();
    let wanted = exact(&ids);
    on_chips(
        "routed-choice-by-owners-4",
        chips,
        &inputs,
        &wanted,
        |b, v| {
            let scores = shared_out::own_rows_of(b, v[0], 4)?;
            let taken = shared_out::chosen(b, &[6, 3], 4, scores, Some(v[1]))?;
            Ok(taken.all)
        },
    );
}

/// An expert that is not on the chip adds nothing, whether its number is below the chip's or behind
/// them.
#[test]
fn an_expert_that_is_not_here_adds_nothing() {
    let mut layer = Layer {
        x: uneven(R * D, 4),
        gate_up: over(4.0, uneven(X * 2 * F * D, 6)),
        down: uneven(X * D * F, 7),
    };
    // The chip has the experts 1 to 3, and what the others give is nothing.
    let here = |v: &[f64], each: usize| v[each..4 * each].to_vec();
    let (gate_up, down) = (here(&layer.gate_up, 2 * F * D), here(&layer.down, D * F));
    layer.down[..D * F].fill(0.0);
    layer.down[4 * D * F..].fill(0.0);
    let [x, mut ids, weights] = rows_and_choice(F32, &layer.x);
    ids.whole.numbers.iter_mut().for_each(|e| *e -= 1.0);
    let whole = |shape: &[u64], v: Vec<f64>| laid(given(F32, shape, v), None);
    let inputs = [
        x,
        ids,
        weights,
        whole(&[3, 2 * F as u64, D as u64], gate_up),
        whole(&[3, D as u64, F as u64], down),
    ];
    on_chips(
        "experts-sum-some",
        1,
        &inputs,
        &layer.sums(F32_, 1),
        |b, v| {
            let experts = ChipExperts {
                gate_up: v[3],
                down: v[4],
            };
            experts_sum(b, v[0], v[1], v[2], experts)
        },
    );
}

#[test]
fn what_is_not_handled_is_refused() {
    let of = |element, shape: &[u64]| given(element, shape, vec![]);
    let inputs = [of(Bf16, &[2, 8]), of(I32, &[2, 3]), of(F32, &[2, 3])];
    let own = |i| OperatorInput::Rows(Val(i));
    let flat = |i| OperatorInput::Flat(Val(i));
    let refused = |id: &str, words: &[u64], inputs_: &[OperatorInput], part: &str| {
        let mut b = builder(1, &inputs);
        match crate::emit::operator(&mut b, id, words, 2, inputs_) {
            Err(EmitError::Shape { why, .. }) => assert!(why.contains(part), "{id}: {why}"),
            other => panic!("{id}: {other:?}"),
        }
    };
    let (choice, weights) = ("coral/expert-choice", "coral/expert-weights");
    refused(choice, &[8, 3, 1, 1, 1], &[own(0)], "softmax");
    refused(choice, &[8, 3, 0, 2, 1], &[own(0)], "groups");
    refused(choice, &[8, 9, 0, 1, 1], &[own(0)], "more than there are");
    refused(choice, &[8, 3, 0, 1, 1], &[flat(0)], "not a row");
    refused(
        weights,
        &[8, 3, 1, 1, 1, 1, 1],
        &[own(0), own(1)],
        "softmax",
    );
    refused(weights, &[8, 3, 0, 1, 1, 1, 1], &[own(0), own(2)], "i32");
    // A choice by the score takes the experts' biases too.
    refused("coral/routed-choice", &[8, 3], &[own(0)], "inputs");
}

/// At the model's sizes on one of 8 chips, for both step sizes: no array beside the weights is
/// larger than the gates and ups of every expert for every row, so no matrix is copied. The texts
/// go to the cases' folder, for whoever wants to compile or time them; there are no numbers to run
/// them with.
#[test]
fn no_weight_is_copied_at_the_model_s_sizes() {
    let (count, width, inner) = (257, 2048, 64);
    for rows in [32, 512] {
        let of = |element, shape: &[u64]| given(element, shape, vec![]);
        let inputs = [
            of(Bf16, &[rows, width]),
            of(I32, &[rows, 8]),
            of(F32, &[rows, 8]),
            of(Bf16, &[count, 2 * inner, width]),
            of(Bf16, &[count, width, inner]),
        ];
        let mut b = builder(1, &inputs);
        let experts = ChipExperts {
            gate_up: Val(3),
            down: Val(4),
        };
        let made = experts_sum(&mut b, Val(0), Val(1), Val(2), experts).expect("fits");
        let module = finish(b, vec![made]);
        let sizes = module.steps.iter().flat_map(|s| &s.results);
        let largest = sizes.map(|t| t.shape.iter().product::<u64>()).max();
        assert_eq!(largest, Some(rows * count * 2 * inner));
        if let Some(folder) = std::env::var_os("CORAL_HLO_CASES") {
            let folder = std::path::Path::new(&folder).join(format!("experts-at-size-{rows}"));
            std::fs::create_dir_all(&folder).expect("the folder");
            std::fs::write(folder.join("module.mlir"), module.text()).expect("the module");
        }
    }
}
