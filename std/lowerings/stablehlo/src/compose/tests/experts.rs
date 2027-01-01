//! The choice of experts and the sum over them, as `routes` and `folded_sums` of the kernels'
//! contracts over ranks have them. The numbers and their limits are those of the
//! operators' own cases (`emit/experts/tests.rs`).
use super::by_hand::Hand;
use crate::calls::{Generation, PinnedCalls};
use crate::cases::{write_case, OnChips};
use crate::emit::experts::tests::{best, over, uneven, weights_of_rows, Layer, D, E, F, IDS, R, X};
use crate::ir::Element::{Bf16, F32, I32, U32};
use crate::ir::{Module, Operation};
use crate::layout::MeshShape;
use crate::tests::near::{
    exact, is_seen, limit, numbers_of, sum, times, NearNumber, BF16, FUNCTION, F32_,
};
use crate::why::EmitError;
use coral_plan_schema::data::*;

/// The routed experts: the last of the arrays is the shared one.
const EXPERTS: usize = X - 1;

fn layer() -> Layer {
    Layer {
        x: uneven(R * D, 4),
        gate_up: over(4.0, uneven(X * 2 * F * D, 6)),
        down: uneven(X * D * F, 7),
    }
}

/// The gate of the shared expert, `[D]`.
fn share() -> Vec<f64> {
    over(4.0, uneven(D, 8))
}

/// Chips of a plan over ranks: each has one of the `F` inner numbers.
pub(super) const RANKS: usize = 8;
/// A rank's arrays, behind the experts' numbers and their weights, which stand once.
const EACH: usize = 5;

/// `folded_sums` of the contracts over ranks behind a choice: a copy a rank of each row's weights,
/// here twice their halves, the ranks' parts of the routed experts, their sum, for each rank the
/// weighing and its part of the shared expert, the sum of those, and for each rank the gate and the
/// last sum.
pub(super) fn over_ranks() -> Hand {
    let [n, k, d, f, r] = [EXPERTS, E, D, F / RANKS, R].map(|n| n as i64);
    let [un, uk, ud, uf, ur] = [n, k, d, f, r].map(|n| n as u64);
    let mut h = Hand::new(r, 0);
    let (ids, weights) = (h.array(I32, &[ur, uk]), h.array(F32, &[ur, uk]));
    let (ids, weights) = (h.row(ids, I32, k), h.row(weights, F32, k));
    let half = f * d;
    let mut out = vec![];
    let mut ports = vec![];
    for rank in 0..RANKS {
        let x = h.array(Bf16, &[ur, ud]);
        let gate_up = h.array(Bf16, &[un + 1, 2, uf, ud]);
        let down = h.array(Bf16, &[un + 1, ud, uf]);
        let share = h.array(Bf16, &[ud]);
        out.push(h.array(Bf16, &[ur, ud]));
        for own in 0..EACH {
            h.on_chip(2 + rank * EACH + own, rank);
        }
        ports.push([
            h.row(x, Bf16, d),
            h.shared(gate_up, Bf16, 0, n * 2 * half),
            h.shared(gate_up, Bf16, n * 2 * half, half),
            h.shared(gate_up, Bf16, n * 2 * half + half, half),
            h.shared(down, Bf16, 0, n * half),
            h.shared(down, Bf16, n * half, half),
            h.shared(share, Bf16, 0, d),
        ]);
    }
    let (id, matmul) = ("coral/expert-product", "coral/matmul");
    let mut own_weights = vec![];
    for _ in 0..RANKS {
        let args = [weights.clone(), weights.clone()];
        own_weights.push(h.node("coral/add", &[uk, 2, 1], &args, k));
    }
    let mut parts = vec![];
    for [x, routed, _, _, down, _, _] in &ports {
        let mut of = |first: i64| {
            let words = [un, 2 * half as u64, first as u64, half as u64];
            let one = std::slice::from_ref(routed);
            h.node("coral/slice", &words, one, n * half)
        };
        let (gates, ups) = (of(0), of(half));
        let product = [un, uk, ud, uf, 0, 0, un, 1, 0];
        let gate = h.node(id, &product, &[x.clone(), ids.clone(), gates], k * f);
        let up = h.node(id, &product, &[x.clone(), ids.clone(), ups], k * f);
        let inside = h.node("coral/gated-silu", &[uk * uf, 0], &[gate, up], k * f);
        let back = [un, uk, uf, ud, 1, 0, un, 1, 0];
        parts.push(h.node(id, &back, &[inside, ids.clone(), down.clone()], k * d));
    }
    let ranks = RANKS as u64;
    let each = h.node("coral/add", &[uk * ud, ranks, 0], &parts, k * d);
    let (mut routed, mut shared) = (vec![], vec![]);
    for (rank, [x, _, gate, up, _, down, _]) in ports.iter().enumerate() {
        let args = [own_weights[rank].clone(), each.clone()];
        routed.push(h.node("coral/expert-sum", &[uk, ud, 0], &args, d));
        let gate = h.node(matmul, &[1, uf, ud, 0], &[x.clone(), gate.clone()], f);
        let up = h.node(matmul, &[1, uf, ud, 0], &[x.clone(), up.clone()], f);
        let inside = h.node("coral/gated-silu", &[uf, 0], &[gate, up], f);
        shared.push(h.node(matmul, &[1, ud, uf, 0], &[inside, down.clone()], d));
    }
    let shared = h.node("coral/add", &[ud, ranks, 0], &shared, d);
    for (rank, [x, .., share]) in ports.iter().enumerate() {
        let args = [x.clone(), share.clone()];
        let logit = h.node(matmul, &[1, 1, ud, 1], &args, 1);
        let args = [logit, shared.clone()];
        let gated = h.node("coral/gated-sigmoid", &[1, ud, 0], &args, d);
        let args = [routed[rank].clone(), gated];
        let all = h.node("coral/add", &[ud, 2, 0], &args, d);
        h.store(out[rank], Bf16, d, all);
    }
    h
}

/// The body of [`over_ranks`]: a node a rank for the weights, six a rank, their sum, five a rank,
/// their sum, three a rank.
const SUM: usize = RANKS + 6 * RANKS;
const BEHIND: usize = SUM + 1;

/// What each row has, and how far a program may be off it, by the operations of the text over
/// ranks. A rank adds its part of the routed experts in f32, with the weights inside, and rounds it
/// to bf16; the shared one goes operator by operator, each rounded. The ranks' parts are added in
/// bf16.
///
/// Each rank has a copy of the rows and of the gate's weight, and nothing says that the copies are
/// alike: `rows[q]` and `gates[q]` are rank `q`'s, and what is wanted is that of rank `at`. Its own
/// row counts in its own gate alone, and rank `q`'s in rank `q`'s part of every expert.
fn sums_over_ranks(
    of: &Layer,
    rows: &[Vec<f64>],
    gates: &[Vec<f64>],
    at: usize,
) -> Vec<NearNumber> {
    let (gate_up, down) = (exact(&of.gate_up), exact(&of.down));
    let weights = exact(&weights_of_rows());
    let share = exact(&gates[at]);
    let silu = |gate: NearNumber, up: NearNumber| {
        let open = gate.logistic().rounded(F32_).rounded(F32_);
        gate.times(open).rounded(F32_).times(up).rounded(F32_)
    };
    let mut out = vec![];
    for (r, ids) in IDS.iter().enumerate() {
        let row = |rank: usize| exact(&rows[rank][r * D..][..D]);
        let x = row(at);
        // Inner number `f` of an expert is rank `f`'s: its gate, and `F` behind it its up number.
        let both = |e: usize| -> Vec<NearNumber> {
            let line = |i: usize| times(&gate_up[(e * 2 * F + i) * D..][..D], &row(i % F))[0];
            (0..2 * F).map(line).collect()
        };
        let down = |e: usize, d: usize, f: usize| down[(e * D + d) * F + f];
        let taken: Vec<_> = (ids.iter().enumerate())
            .map(|(j, e)| (*e, weights[r * E + j], both(*e)))
            .collect();
        let of_shared: Vec<NearNumber> = both(X - 1).iter().map(|n| n.rounded(BF16)).collect();
        let open = times(&share, &x)[0].logistic().rounded(F32_).rounded(F32_);
        for d in 0..D {
            let mut terms = vec![];
            for (e, weight, both) in &taken {
                for f in 0..F {
                    let inside = silu(both[f], both[F + f]).times(*weight);
                    terms.push(inside.rounded(F32_).rounded(BF16).times(down(*e, d, f)));
                }
            }
            let ours = (X * F / RANKS, F32_);
            let of_rank = |q: usize| {
                let own: Vec<NearNumber> = terms.iter().skip(q).step_by(RANKS).copied().collect();
                sum(&own, &[ours]).rounded(BF16)
            };
            let all: Vec<NearNumber> = (0..RANKS).map(of_rank).collect();
            let routed = sum(&all, &[(RANKS, BF16)]);
            let part = |f: usize| {
                let inside = silu(of_shared[f], of_shared[F + f]).rounded(BF16);
                inside.times(down(X - 1, d, f)).rounded(F32_).rounded(BF16)
            };
            let parts: Vec<NearNumber> = (0..F).map(part).collect();
            let shared = sum(&parts, &[(RANKS, BF16)]);
            let shared = shared.times(open).rounded(F32_).rounded(BF16);
            out.push(sum(&[routed, shared], &[(1, F32_)]).rounded(BF16));
        }
    }
    out
}

/// What the chips add up is a row's sum and not one for each expert that it takes, and what stands
/// behind a sum in as many copies as there are ranks is written once.
#[test]
fn the_ranks_parts_of_the_experts_are_added_behind_the_weights() {
    let module = over_ranks().on(RANKS as u64).expect("one text");
    let products = |s: &&crate::ir::Instruction| matches!(s.op, Operation::DotGeneral { .. });
    // The routed experts have two, the shared one three and its gate one.
    assert_eq!(module.steps.iter().filter(products).count(), 6);
    let sums = (module.steps.iter()).filter(|s| matches!(s.op, Operation::AllReduce { .. }));
    let sums: Vec<_> = sums.map(|s| s.results[0].shape.clone()).collect();
    assert_eq!(sums, vec![vec![R as u64, D as u64]; 2]);
    // The one weighing takes the one copy of the weights.
    let doubled = |s: &&crate::ir::Instruction| {
        matches!(s.op, Operation::Binary(crate::ir::BinaryOperation::Add))
            && s.results[0].shape == [R as u64, E as u64]
    };
    assert_eq!(module.steps.iter().filter(doubled).count(), 1);

    let layer = layer();
    let share = share();
    let own = |x: &[f64], rank: usize| x.iter().skip(rank).step_by(RANKS).copied().collect();
    // Of `[X, 2, F, D]` rank `r` has the inner numbers `r`, a row of `D` each; of `[X, D, F]` the
    // last dimension is the inner one.
    let gate_up = |rank: usize| -> Vec<f64> {
        let rows = layer.gate_up.chunks(D).skip(rank).step_by(RANKS);
        rows.flatten().copied().collect()
    };
    let ids: Vec<f64> = IDS.concat().iter().map(|e| *e as f64).collect();
    let each = |of: &dyn Fn(usize) -> Vec<f64>| (0..RANKS).map(of).collect::<OnChips>();
    let given = [
        each(&|_| ids.clone()),
        each(&|_| over(2.0, weights_of_rows())),
        each(&|_| layer.x.clone()),
        each(&gate_up),
        each(&|rank| own(&layer.down, rank)),
        each(&|_| share.clone()),
    ];
    let (rows, gates) = (vec![layer.x.clone(); RANKS], vec![share.clone(); RANKS]);
    let wanted = sums_over_ranks(&layer, &rows, &gates, 0);
    let left = each(&|_| numbers_of(&wanted));
    // A chip's own part in place of the sum would be far off.
    let name = "unit-experts-over-ranks";
    write_case(name, &module, &given, &[left], limit(&wanted));

    // Rank 3 has another row than the others, and a gate that is shut on it: the parts of all ranks
    // are still in what the others have, its own too, and in its own result the shared expert alone
    // is gone.
    const OTHER: usize = 3;
    let (mut rows, mut gates) = (rows, gates);
    // A row of which rank 3's part of the shared expert is large: the planted form leaves it out.
    rows[OTHER] = uneven(R * D, 5).iter().map(|n| -n - 2.625).collect();
    gates[OTHER] = vec![16.0; D];
    let mut given = given;
    given[2].clone_from(&rows);
    given[5].clone_from(&gates);
    let wanted: Vec<_> = (0..RANKS)
        .map(|at| sums_over_ranks(&layer, &rows, &gates, at))
        .collect();
    let left = wanted.iter().map(|w| numbers_of(w)).collect();
    let most = wanted.iter().map(|w| limit(w)).fold(0.0, f64::max);
    write_case(
        &format!("{name}-of-another-row"),
        &module,
        &given,
        &[left],
        most,
    );
    // Were each part gated by its own rank and then added, rank 3's would be missing in every
    // result.
    let gated_first = |at: usize, r: usize, d: usize| -> f64 {
        let own = numbers_of(&wanted[at])[r * D + d];
        let x = |rank: usize| &rows[rank][r * D..][..D];
        let line = |i: usize, rank: usize| -> f64 {
            let row = &layer.gate_up[((X - 1) * 2 * F + i) * D..][..D];
            row.iter().zip(x(rank)).map(|(a, b)| a * b).sum()
        };
        let (gate, up) = (line(OTHER, OTHER), line(F + OTHER, OTHER));
        let part = gate / (1.0 + (-gate).exp()) * up * layer.down[((X - 1) * D + d) * F + OTHER];
        let open: f64 = gates[at].iter().zip(x(at)).map(|(a, b)| a * b).sum();
        own - part / (1.0 + (-open).exp())
    };
    let far = (0..R * D)
        .map(|i| {
            (gated_first(0, i / D, i % D) - wanted[0][i].v).abs() / wanted[0][i].v.abs().max(1.0)
        })
        .fold(0.0, f64::max);
    assert!(far > 10.0 * most, "{far} beside {most}");
}

/// The experts over eight ranks where what stands behind the sums is made once: the weighing, the
/// gate of the shared expert, which is of the first of all ranks' scores, and the sum of both. With
/// `chosen` the unit chooses the experts itself, by scores that all ranks have.
pub(super) fn behind_one_gate(chosen: bool) -> Hand {
    let [n, k, d, f, r] = [EXPERTS, E, D, F / RANKS, R].map(|n| n as i64);
    let [un, uk, ud, uf, ur] = [n, k, d, f, r].map(|n| n as u64);
    let mut h = Hand::new(r, 0);
    let (ids, weights) = if chosen {
        let scores = h.array(Bf16, &[ur, un]);
        let scores = h.row(scores, Bf16, n);
        let by = std::slice::from_ref(&scores);
        let ids = h.node("coral/expert-choice", &[un, uk, 0, 1, 1], by, k);
        *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
        let of = [scores, ids.clone()];
        let weights = h.node("coral/expert-weights", &[un, uk, 0, 1, 1, 1, 1], &of, k);
        (ids, weights)
    } else {
        let (ids, weights) = (h.array(I32, &[ur, uk]), h.array(F32, &[ur, uk]));
        (h.row(ids, I32, k), h.row(weights, F32, k))
    };
    let before = h.arrays.arrays.len();
    let half = f * d;
    let (mut out, mut scores, mut routed, mut shared) = (vec![], vec![], vec![], vec![]);
    let (id, matmul) = ("coral/expert-product", "coral/matmul");
    for rank in 0..RANKS {
        let x = h.array(Bf16, &[ur, ud]);
        let gate_up = h.array(Bf16, &[un + 1, 2, uf, ud]);
        let down = h.array(Bf16, &[un + 1, ud, uf]);
        let share = h.array(Bf16, &[ud]);
        out.push(h.array(Bf16, &[ur, ud]));
        for own in 0..5 {
            h.on_chip(before + rank * 5 + own, rank);
        }
        let x = h.row(x, Bf16, d);
        let both = h.shared(gate_up, Bf16, 0, n * 2 * half);
        let mut of = |first: i64| {
            let words = [un, 2 * half as u64, first as u64, half as u64];
            let one = std::slice::from_ref(&both);
            h.node("coral/slice", &words, one, n * half)
        };
        let (gates, ups) = (of(0), of(half));
        let product = [un, uk, ud, uf, 0, 0, un, 1, 0];
        let gate = h.node(id, &product, &[x.clone(), ids.clone(), gates], k * f);
        let up = h.node(id, &product, &[x.clone(), ids.clone(), ups], k * f);
        let inside = h.node("coral/gated-silu", &[uk * uf, 0], &[gate, up], k * f);
        let back = [un, uk, uf, ud, 1, 0, un, 1, 0];
        let of_routed = h.shared(down, Bf16, 0, n * half);
        routed.push(h.node(id, &back, &[inside, ids.clone(), of_routed], k * d));
        let gate = h.shared(gate_up, Bf16, n * 2 * half, half);
        let up = h.shared(gate_up, Bf16, n * 2 * half + half, half);
        let gate = h.node(matmul, &[1, uf, ud, 0], &[x.clone(), gate], f);
        let up = h.node(matmul, &[1, uf, ud, 0], &[x.clone(), up], f);
        let inside = h.node("coral/gated-silu", &[uf, 0], &[gate, up], f);
        let of_shared = h.shared(down, Bf16, n * half, half);
        shared.push(h.node(matmul, &[1, ud, uf, 0], &[inside, of_shared], d));
        let share = h.shared(share, Bf16, 0, d);
        scores.push(h.node(matmul, &[1, 1, ud, 1], &[x, share], 1));
    }
    let ranks = RANKS as u64;
    let each = h.node("coral/add", &[uk * ud, ranks, 0], &routed, k * d);
    let routed = h.node("coral/expert-sum", &[uk, ud, 0], &[weights, each], d);
    let shared = h.node("coral/add", &[ud, ranks, 0], &shared, d);
    let scores = h.node("coral/concat", &[1; 1 + RANKS], &scores, ranks as i64);
    let score = h.node("coral/slice", &[1, ranks, 0, 1], &[scores], 1);
    let shared = h.node("coral/gated-sigmoid", &[1, ud, 0], &[score, shared], d);
    let all = h.node("coral/add", &[ud, 2, 0], &[routed, shared], d);
    for of_rank in out {
        h.store(of_rank, Bf16, d, all.clone());
    }
    h
}

/// What each row has by [`behind_one_gate`], and how far a program may be off it: a rank adds its
/// parts of the routed experts and of the shared one in f32, with the weights and the gate inside,
/// and rounds that sum to bf16; the ranks' parts are added in bf16. `rows[q]` is rank `q`'s copy of
/// the rows. Rank `q`'s part of the shared expert is weighed by the gate of rank `gate_of(q)`, by
/// the weight `share`.
fn sums_by_the_gate_of(
    (of, share): (&Layer, &[f64]),
    rows: &[Vec<f64>],
    taken: &[(Vec<usize>, Vec<NearNumber>)],
    gate_of: impl Fn(usize) -> usize,
) -> Vec<NearNumber> {
    let (gate_up, down) = (exact(&of.gate_up), exact(&of.down));
    let share = exact(share);
    let silu = |gate: NearNumber, up: NearNumber| {
        let open = gate.logistic().rounded(F32_).rounded(F32_);
        gate.times(open).rounded(F32_).times(up).rounded(F32_)
    };
    let mut out = vec![];
    for (r, (ids, weights)) in taken.iter().enumerate() {
        let row = |rank: usize| exact(&rows[rank][r * D..][..D]);
        let open = |rank: usize| {
            let of = times(&share, &row(rank))[0];
            of.logistic().rounded(F32_).rounded(F32_)
        };
        for d in 0..D {
            let of_rank = |q: usize| {
                let experts = ids.iter().copied().zip(weights.iter().copied());
                let experts = experts.chain([(X - 1, open(gate_of(q)))]);
                let part = |(e, weight): (usize, NearNumber)| {
                    let line = |i: usize| times(&gate_up[(e * 2 * F + i) * D..][..D], &row(q))[0];
                    let inside = silu(line(q), line(F + q)).times(weight);
                    let inside = inside.rounded(F32_).rounded(BF16);
                    inside.times(down[(e * D + d) * F + q])
                };
                let own: Vec<_> = experts.map(part).collect();
                sum(&own, &[(X * F / RANKS, F32_)]).rounded(BF16)
            };
            let all: Vec<_> = (0..RANKS).map(of_rank).collect();
            out.push(sum(&all, &[(RANKS, BF16)]));
        }
    }
    out
}

/// **One sum over the chips for the routed experts and the shared one**, whose gate is chip 0's on
/// every chip: with the choice of the experts it comes in one row of whole numbers, their numbers,
/// their weights and it. The chips have other rows here, so that each would make another gate.
#[test]
fn one_gate_for_all_ranks_puts_the_shared_expert_into_the_one_sum() {
    let mut layer = layer();
    // The first number of a row decides its gate: it opens chip 0's and shuts all others'.
    let mut share = over(4.0, uneven(D, 8));
    share[0] = 16.0;
    // The shared expert reads the second number, which is 1 in every row, and adds positive numbers
    // alone: large ones beside the routed experts', and none that takes another away.
    let (both, down) = ((X - 1) * 2 * F * D, (X - 1) * D * F);
    for (i, n) in layer.gate_up[both..].iter_mut().enumerate() {
        *n = if i % D == 1 { 2.0 } else { 0.0 };
    }
    for (i, n) in layer.down[down..].iter_mut().enumerate() {
        *n = 3.0 + (i % 5) as f64 / 2.0;
    }
    let rows: Vec<Vec<f64>> = (0..RANKS)
        .map(|c| {
            let mut rows = uneven(R * D, 4 + c);
            let first = if c == 0 { 1.0 } else { -1.0 };
            rows.iter_mut().step_by(D).for_each(|n| *n = first);
            rows.iter_mut().skip(1).step_by(D).for_each(|n| *n = 1.0);
            rows
        })
        .collect();
    let scores = uneven(R * EXPERTS, 3);
    let e = E as u64;
    for chosen in [false, true] {
        let module = behind_one_gate(chosen).on(RANKS as u64).expect("one text");
        let sums = given_to_all(&module);
        let of_rows = (Bf16, D as u64);
        let given = if chosen { (U32, 2 * e + 1) } else { (U32, 1) };
        assert_eq!(sums, [given, of_rows]);
        // The two products of all experts and the gate's: the shared one has none of its own.
        let products = |s: &&crate::ir::Instruction| matches!(s.op, Operation::DotGeneral { .. });
        assert_eq!(module.steps.iter().filter(products).count(), 3);

        let taken: Vec<(Vec<usize>, Vec<NearNumber>)> = (0..R)
            .map(|r| {
                if !chosen {
                    let weights = exact(&weights_of_rows()[r * E..][..E]);
                    return (IDS[r].to_vec(), weights);
                }
                let own = &scores[r * EXPERTS..][..EXPERTS];
                let ids = best(own, E);
                let parts: Vec<f64> = ids.iter().map(|e| own[*e].exp()).collect();
                let all: f64 = parts.iter().sum();
                let shares: Vec<f64> = parts.iter().map(|p| p / all).collect();
                let near = |w: NearNumber| w.rounded(2.0 * FUNCTION + 4.0 * F32_);
                (ids, exact(&shares).into_iter().map(near).collect())
            })
            .collect();
        let wanted = sums_by_the_gate_of((&layer, &share), &rows, &taken, |_| 0);
        let most = limit(&wanted);
        // The planted faults: each chip weighs by its own gate, and all by chip 1's.
        let own_gates = sums_by_the_gate_of((&layer, &share), &rows, &taken, |q| q);
        is_seen("each chip's own gate", &wanted, &own_gates);
        is_seen(
            "chip 1's gate",
            &wanted,
            &sums_by_the_gate_of((&layer, &share), &rows, &taken, |_| 1),
        );

        let own = |x: &[f64], rank: usize| x.iter().skip(rank).step_by(RANKS).copied().collect();
        let gate_up = |rank: usize| -> Vec<f64> {
            let rows = layer.gate_up.chunks(D).skip(rank).step_by(RANKS);
            rows.flatten().copied().collect()
        };
        let each = |of: &dyn Fn(usize) -> Vec<f64>| (0..RANKS).map(of).collect::<OnChips>();
        let mut given = vec![];
        if chosen {
            given.push(each(&|_| scores.clone()));
        } else {
            let ids: Vec<f64> = IDS.concat().iter().map(|e| *e as f64).collect();
            given.push(each(&|_| ids.clone()));
            given.push(each(&|_| weights_of_rows()));
        }
        given.push(rows.clone());
        given.push(each(&gate_up));
        given.push(each(&|rank| own(&layer.down, rank)));
        given.push(each(&|_| share.clone()));
        let left = each(&|_| numbers_of(&wanted));
        let name = format!("unit-experts-behind-one-gate-{chosen}");
        write_case(&name, &module, &given, &[left], most);
    }
}

/// A shared expert that stands elsewhere than behind the routed ones is no part of the one sum, nor
/// is one whose gate is of another chip's score: the sums are two then, and all chips' scores go to
/// all, by which each has the one that the plan says.
#[test]
fn what_is_no_sum_behind_the_first_gate_stays_two_sums() {
    let two = |change: &dyn Fn(&mut Hand)| {
        let mut h = behind_one_gate(false);
        change(&mut h);
        let module = h.on(RANKS as u64).expect("a text");
        let gathered = (module.steps.iter()).filter(|s| matches!(s.op, Operation::AllGather(_)));
        assert_eq!(gathered.count(), 1);
        assert_eq!(given_to_all(&module), [(Bf16, D as u64); 2]);
    };
    // Eleven nodes a rank. The shared expert's gate matrix in the place of its up matrix, and the
    // other way round.
    two(&|h| {
        for rank in 0..RANKS {
            let (gate, up) = (rank * 11 + 6, rank * 11 + 7);
            let first = h.contract.body[gate].args[1].clone();
            h.contract.body[gate].args[1] = h.contract.body[up].args[1].clone();
            h.contract.body[up].args[1] = first;
        }
    });
    // The second score in the place of the first.
    two(&|h| {
        let of_first = |op: &&mut RegisteredSpecWire| op.attributes == [1, RANKS as u64, 0, 1];
        let score = h.ops.iter_mut().find(of_first).expect("the first score");
        score.attributes[2] = 1;
    });
}

/// Another rank's experts, a rank's own part in place of the sum, weights that are each rank's own,
/// and a copy behind the sum with another input than the others.
#[test]
fn experts_that_are_not_one_sum_over_the_ranks_are_refused() {
    let refused = |change: &dyn Fn(&mut Hand)| {
        let mut h = over_ranks();
        change(&mut h);
        format!("{:?}", h.on(RANKS as u64).expect_err("a refusal"))
    };
    for matrices in [1, 2] {
        let why = refused(&|h| {
            h.on_chip(2 + 2 * EACH + matrices, 5);
            h.on_chip(2 + 5 * EACH + matrices, 2);
        });
        assert!(why.contains("over the values of several chips"), "{why}");
    }
    let of_rank = |rank: usize| BEHIND + 5 * rank;
    let why = refused(&|h| {
        for rank in 0..RANKS {
            let part = OperandWire::Body((RANKS + 6 * rank + 5) as u64);
            h.contract.body[of_rank(rank)].args[1] = part;
        }
    });
    assert!(why.contains("coral/expert-product"), "{why}");
    // Each rank weighs by a copy of its own, as the experts' unit without the choice would.
    let copies = |h: &mut Hand, ranks: std::ops::Range<usize>, whole: bool| {
        for rank in ranks {
            let b = h.array(F32, &[R as u64, E as u64]);
            if !whole {
                h.on_chip(b.0 as usize, rank);
            }
            h.contract.body[of_rank(rank)].args[0] = h.row(b, F32, E as i64);
        }
    };
    let why = refused(&|h| copies(h, 0..RANKS, false));
    assert!(why.contains("a copy of its own of"), "{why}");
    // One rank takes the two halves of its gate in the other order: the experts are read in one
    // piece, so no run of theirs is found by the chip's number.
    for rank in [0, 5] {
        let why = refused(&|h| {
            let gates = RANKS + 6 * rank;
            let first = h.ops[gates].attributes[2];
            h.ops[gates].attributes[2] = h.ops[gates + 1].attributes[2];
            h.ops[gates + 1].attributes[2] = first;
        });
        assert!(why.contains("a run of a weight"), "{why}");
    }
    // Rank 3's copy of the weighing is by other weights, which all chips have too: it is another
    // value.
    let why = refused(&|h| copies(h, 3..4, true));
    assert!(why.contains("do not all do the same"), "{why}");
    // One of the copies that the weighing takes is of another value: then what stands behind it is
    // no copy either.
    let why = refused(&|h| {
        let other = h.array(F32, &[R as u64, E as u64]);
        h.contract.body[3].args[1] = h.row(other, F32, E as i64);
    });
    assert!(why.contains("do not all do the same"), "{why}");
}

/// The router as the head of a model: a part of the scores a rank, one row of them, one choice, and
/// its two results on every chip. With `by_others` the weights are of other scores than the choice.
fn router(by_others: bool) -> Hand {
    let (rows, x, e) = (R as u64, RANKS as u64, E as u64);
    let mut h = Hand::new(R as i64, 0);
    let mut each = |element, wide: u64| {
        let one = |rank| {
            let b = h.array(element, &[rows, wide]);
            h.on_chip(b.0 as usize, rank);
            b
        };
        (0..RANKS).map(one).collect::<Vec<_>>()
    };
    let (scores, weights, ids) = (each(Bf16, 1), each(F32, e), each(I32, e));
    let parts: Vec<_> = scores.iter().map(|b| h.row(*b, Bf16, 1)).collect();
    let words = [vec![1], vec![1; RANKS]].concat();
    let logits = h.node("coral/concat", &words, &parts, RANKS as i64);
    let args = std::slice::from_ref(&logits);
    let chosen = h.node("coral/expert-choice", &[x, e, 0, 1, 1], args, E as i64);
    *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
    let scores = if by_others {
        let others = h.array(Bf16, &[rows, x]);
        h.row(others, Bf16, x as i64)
    } else {
        logits
    };
    let args = [scores, chosen.clone()];
    // The weights are a copy a rank, of which the text has one.
    let words = [x, e, 0, 1, 1, 1, 1];
    for rank in 0..RANKS {
        let shares = h.node("coral/expert-weights", &words, &args, E as i64);
        h.store(weights[rank], F32, E as i64, shares);
        h.store(ids[rank], I32, E as i64, chosen.clone());
    }
    h
}

/// The router's text for chips of `generation`.
fn router_for(h: &Hand, generation: Generation) -> Module {
    let calls = PinnedCalls::of(generation, vec![]);
    let mesh = MeshShape {
        chips: RANKS as u64,
    };
    crate::emit(&h.deployment(), 0, 0, &h.arrays, mesh, &calls).expect("one text")
}

/// What the chips add up in whole numbers, which is how the first one gives its own to all: of each
/// sum the element and how many numbers a row has.
fn given_to_all(module: &Module) -> Vec<(crate::ir::Element, u64)> {
    let given = (module.steps.iter()).filter(|s| matches!(s.op, Operation::AllReduce { .. }));
    given
        .map(|s| (s.results[0].element, s.results[0].shape[1]))
        .collect()
}

/// Both results are the first chip's, given to all as whole numbers: the weights as the bits that
/// they are. For v6e they go in one sum, for v5e in two, and only where the weights are of the very
/// scores of the choice: other weights hang on nothing that the first chip has at its choice.
#[test]
fn one_choice_over_the_joined_scores_is_left_on_every_chip() {
    let e = E as u64;
    let own = router(false);
    for (generation, sums) in [
        (Generation::V5e, vec![(I32, e), (U32, e)]),
        (Generation::V6e, vec![(U32, 2 * e)]),
    ] {
        let module = router_for(&own, generation);
        assert_eq!(given_to_all(&module), sums, "{generation:?}");
        is_the_choice(&module, &format!("unit-choice-over-ranks-{generation:?}"));
    }
    let others = router_for(&router(true), Generation::V6e);
    assert_eq!(given_to_all(&others), [(I32, e), (U32, e)]);
}

/// Case `name`: the router's text gives each chip the best experts of the joined scores, and their
/// shares.
fn is_the_choice(module: &Module, name: &str) {
    let divided = |s: &&crate::ir::Instruction| {
        matches!(s.op, Operation::Binary(crate::ir::BinaryOperation::Divide))
            && s.results[0].element == F32
    };
    assert_eq!(module.steps.iter().filter(divided).count(), 1);
    assert_eq!((module.inputs.len(), module.outputs.len()), (1, 2));
    let logits = uneven(R * RANKS, 3);
    let of_row = |r: usize| {
        let l = &logits[r * RANKS..][..RANKS];
        let ids = best(l, E);
        let parts: Vec<f64> = ids.iter().map(|e| l[*e].exp()).collect();
        let all: f64 = parts.iter().sum();
        (
            ids,
            parts.into_iter().map(|p| p / all).collect::<Vec<f64>>(),
        )
    };
    let (ids, weights): (Vec<_>, Vec<_>) = (0..R).map(of_row).unzip();
    let ids: Vec<f64> = ids.concat().iter().map(|e| *e as f64).collect();
    let own = |rank: usize| logits.iter().skip(rank).step_by(RANKS).copied().collect();
    write_case(
        name,
        module,
        &[(0..RANKS).map(own).collect()],
        &[vec![weights.concat(); RANKS], vec![ids; RANKS]],
        2.0 * FUNCTION + 4.0 * F32_,
    );
}

/// The choice's contract: a row's logits, and its experts with their weights.
fn choice() -> Hand {
    let (rows, x, e) = (R as u64, X as u64, E as u64);
    let mut h = Hand::new(R as i64, 0);
    let logits = h.array(Bf16, &[rows, x]);
    let weights = h.array(F32, &[rows, e]);
    let ids = h.array(I32, &[rows, e]);
    let logits = h.row(logits, Bf16, X as i64);
    let args = std::slice::from_ref(&logits);
    let chosen = h.node("coral/expert-choice", &[x, e, 0, 1, 1], args, E as i64);
    h.kinds[0] = OpKindWire::Discrete;
    let words = [x, e, 0, 1, 1, 1, 1];
    let shares = h.node(
        "coral/expert-weights",
        &words,
        &[logits, chosen.clone()],
        E as i64,
    );
    h.store(weights, F32, E as i64, shares);
    h.store(ids, I32, E as i64, chosen);
    h
}

/// Each chip has logits of its own, whose choices differ: all chips leave the first chip's experts,
/// and each the weights that its logits give to those.
///
/// A weight is an exponential over a sum of three, each right to [`FUNCTION`]; the difference to
/// the largest logit is exact, the sum has two additions, and the division and the factor round
/// once each.
#[test]
fn the_first_chips_choice_is_every_chips() {
    let chips = 8;
    let logits = |chip: usize| uneven(R * X + chips, 3)[chip..][..R * X].to_vec();
    let row = |chip: usize, r: usize| logits(chip)[r * X..][..X].to_vec();
    let ids: Vec<Vec<usize>> = (0..R).map(|r| best(&row(0, r), E)).collect();
    // The planted fault: a chip that takes its own choice takes other experts.
    for chip in 1..chips {
        assert!(
            (0..R).any(|r| best(&row(chip, r), E) != ids[r]),
            "chip {chip}"
        );
    }
    let weights = |chip: usize| -> Vec<f64> {
        let of = |r: usize| {
            let l = row(chip, r);
            let parts: Vec<f64> = ids[r].iter().map(|e| l[*e].exp()).collect();
            let all: f64 = parts.iter().sum();
            parts.into_iter().map(move |p| p / all)
        };
        (0..R).flat_map(of).collect()
    };
    let module = choice().on(chips as u64).expect("a choice");
    let taken: Vec<f64> = ids.concat().iter().map(|e| *e as f64).collect();
    write_case(
        "unit-choice-8",
        &module,
        &[(0..chips).map(logits).collect()],
        &[(0..chips).map(weights).collect(), vec![taken; chips]],
        2.0 * FUNCTION + 4.0 * F32_,
    );
}

/// A product of rows with the experts that they take has a lowering inside the sum over the ranks
/// alone. By itself, or in the sum of a plan for one chip, it is refused by its name.
#[test]
fn a_product_of_experts_outside_the_sum_over_ranks_is_refused() {
    let [n, k, d, f, r] = [EXPERTS, E, D, F, R].map(|n| n as u64);
    let mut h = Hand::new(r as i64, 0);
    let (x, ids) = (h.array(Bf16, &[r, d]), h.array(I32, &[r, k]));
    let (gates, out) = (h.array(Bf16, &[n, f, d]), h.array(Bf16, &[r, k * f]));
    let args = [
        h.row(x, Bf16, d as i64),
        h.row(ids, I32, k as i64),
        h.shared(gates, Bf16, 0, (n * f * d) as i64),
    ];
    let words = [n, k, d, f, 0, 0, n, 1, 0];
    let made = h.node("coral/expert-product", &words, &args, (k * f) as i64);
    h.store(out, Bf16, (k * f) as i64, made);
    let id = "coral/expert-product".to_string();
    assert_eq!(h.module().err(), Some(EmitError::Operator { unit: 0, id }));
}
