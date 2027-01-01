//! The mixture of experts of DeepSeek-V2-Lite over eight ranks, the router and the sum in one
//! unit: scores in f32, shares that are not divided by their sum, and beside the routed experts a
//! block that every row takes, of another inner width, without a gate and in arrays of its own.
use super::by_hand::Hand;
use crate::cases::{write_case, write_text, OnChips};
use crate::emit::dense::tests::by_meaning::at_the_ends;
use crate::emit::experts::tests::{best, over, uneven};
use crate::ir::Element::Bf16;
use crate::ir::Operation;
use crate::tests::near::{
    exact, is_seen, limit, numbers_of, sum, times, NearNumber, BF16, F32_, FUNCTION,
};
use coral_plan_schema::data::*;

const RANKS: usize = 8;

/// The sizes of a layer; the inner widths are one rank's.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    rows: usize,
    experts: usize,
    taken: usize,
    width: usize,
    inner: usize,
    shared: usize,
}

const SMALL: Sizes = Sizes {
    rows: 3,
    experts: 8,
    taken: 3,
    width: 4,
    inner: 1,
    shared: 2,
};

fn n(x: usize) -> u64 {
    x as u64
}

/// Who has a row, what goes in and what comes out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Row {
    /// Every rank, in an array of its own.
    ARank,
    /// All together, in one array that lies whole on every chip.
    One,
}

/// The contracts `all_routes` and `all_experts_shared`, one behind the other, node by node.
fn unit(z: Sizes, row_of: Row) -> Hand {
    let Sizes {
        rows,
        experts,
        taken,
        width,
        inner,
        shared,
    } = z;
    let (d, half) = (width as i64, inner * width);
    let mut h = Hand::new(rows as i64, 0);
    let (mut ports, mut out) = (vec![], vec![]);
    let a_row = [n(rows), n(width)];
    let one = (row_of == Row::One).then(|| {
        let x = h.array(Bf16, &a_row);
        h.row(x, Bf16, d)
    });
    for rank in 0..RANKS {
        let first = h.arrays.arrays.len();
        let x = one.is_none().then(|| h.array(Bf16, &a_row));
        let router = h.array(Bf16, &[n(experts / RANKS), n(width)]);
        let gate_up = h.array(Bf16, &[n(experts), 2, n(inner), n(width)]);
        let down = h.array(Bf16, &[n(experts), n(width), n(inner)]);
        let block = [[shared, width], [shared, width], [width, shared]];
        let [gate, up, back] = block.map(|s| h.array(Bf16, &s.map(n)));
        if one.is_none() {
            out.push(h.array(Bf16, &a_row));
        }
        for at in first..h.arrays.arrays.len() {
            h.on_chip(at, rank);
        }
        let all = |h: &mut Hand, of, count: usize| h.shared(of, Bf16, 0, count as i64);
        let x = one.clone().or_else(|| Some(h.row(x?, Bf16, d)));
        ports.push([
            x.expect("its row"),
            all(&mut h, router, experts / RANKS * width),
            all(&mut h, gate_up, experts * 2 * half),
            all(&mut h, down, experts * half),
            all(&mut h, gate, shared * width),
            all(&mut h, up, shared * width),
            all(&mut h, back, shared * width),
        ]);
    }
    if one.is_some() {
        out.push(h.array(Bf16, &a_row));
    }
    let (matmul, add) = ("coral/matmul", "coral/add");
    let own = experts / RANKS;
    let mut scores = vec![];
    for [x, router, ..] in &ports {
        let args = [x.clone(), router.clone()];
        scores.push(h.node(matmul, &[1, n(own), n(width), 1], &args, own as i64));
    }
    let words = [vec![1], vec![n(own); RANKS]].concat();
    let row = h.node("coral/concat", &words, &scores, experts as i64);
    let of = std::slice::from_ref(&row);
    let words = [n(experts), n(taken), 0, 1, 1];
    let ids = h.node("coral/expert-choice", &words, of, taken as i64);
    *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
    let words = [n(experts), n(taken), 0, 0, 1, 1, 1];
    let args = [row, ids.clone()];
    let shares = h.node("coral/expert-weights", &words, &args, taken as i64);

    let id = "coral/expert-product";
    let mut parts = vec![];
    for [x, _, gate_up, down, ..] in &ports {
        let mut of = |first: usize| {
            let words = [experts, 2 * half, first, half].map(n);
            let one = std::slice::from_ref(gate_up);
            h.node("coral/slice", &words, one, (experts * half) as i64)
        };
        let (gates, ups) = (of(0), of(half));
        let words = [experts, taken, width, inner, 0, 0, experts, 1, 0].map(n);
        let long = (taken * inner) as i64;
        let gate = h.node(id, &words, &[x.clone(), ids.clone(), gates], long);
        let up = h.node(id, &words, &[x.clone(), ids.clone(), ups], long);
        let inside = h.node(
            "coral/gated-silu",
            &[n(taken * inner), 0],
            &[gate, up],
            long,
        );
        let words = [experts, taken, inner, width, 1, 0, experts, 1, 0].map(n);
        let args = [inside, ids.clone(), down.clone()];
        parts.push(h.node(id, &words, &args, (taken * width) as i64));
    }
    let words = [n(taken * width), n(RANKS), 0];
    let each = h.node(add, &words, &parts, (taken * width) as i64);
    let mut blocks = vec![];
    for [x, .., gate, up, back] in &ports {
        let words = [1, n(shared), n(width), 0];
        let gate = h.node(matmul, &words, &[x.clone(), gate.clone()], shared as i64);
        let up = h.node(matmul, &words, &[x.clone(), up.clone()], shared as i64);
        let inside = h.node(
            "coral/gated-silu",
            &[n(shared), 0],
            &[gate, up],
            shared as i64,
        );
        let words = [1, n(width), n(shared), 0];
        blocks.push(h.node(matmul, &words, &[inside, back.clone()], d));
    }
    let block = h.node(add, &[n(width), n(RANKS), 0], &blocks, d);
    for out in out {
        let args = [shares.clone(), each.clone()];
        let routed = h.node("coral/expert-sum", &[n(taken), n(width), 0], &args, d);
        let args = [routed, block.clone()];
        let all = h.node(add, &[n(width), 2, 0], &args, d);
        h.store(out, Bf16, d, all);
    }
    h
}

/// The numbers of a layer, all ranks' together: `router` is `[experts, width]`, `gate_up`
/// `[experts, 2, F, width]` and `down` `[experts, width, F]` for the whole inner width `F`, and so
/// the block's.
struct Numbers {
    x: Vec<f64>,
    router: Vec<f64>,
    gate_up: Vec<f64>,
    down: Vec<f64>,
    block: [Vec<f64>; 3],
}

fn numbers(z: Sizes) -> Numbers {
    let (whole, shared) = (z.inner * RANKS, z.shared * RANKS);
    // All but the router's are above 0, so that no sum takes away what another adds: a sum that is
    // small beside its terms would have a limit that shows nothing.
    let above = |n: usize, seed: usize, by: f64| -> Vec<f64> {
        let one = |v: &f64| (v.abs() / 4.0 + 1.0 / 32.0) * by;
        uneven(n, seed).iter().map(one).collect()
    };
    Numbers {
        x: above(z.rows * z.width, 4, 1.0),
        // Nearly even scores: the experts that a row does not take have more than half of the
        // softmax, so shares that are divided by those of the taken ones are far off.
        router: over(64.0, uneven(z.experts * z.width, 5)),
        gate_up: above(z.experts * 2 * whole * z.width, 6, 2.0),
        down: above(z.experts * z.width * whole, 7, 2.0),
        block: [
            above(shared * z.width, 8, 1.5),
            above(shared * z.width, 9, 1.5),
            above(z.width * shared, 10, 1.5),
        ],
    }
}

/// What a wrong program would do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// The shares are divided by the sum of those that are taken.
    Divided,
    /// The block is not there.
    NoBlock,
    /// Every rank adds its own part of the block alone, here the first.
    OwnPart,
}

/// `silu(gate) * up` in f32.
fn silu(gate: NearNumber, up: NearNumber) -> NearNumber {
    let open = gate.logistic();
    gate.times(open).rounded(F32_).times(up).rounded(F32_)
}

/// The inner numbers that a rank has, of a width of `own` a rank.
fn own_run(rank: usize, own: usize) -> std::ops::Range<usize> {
    rank * own..(rank + 1) * own
}

/// What each row gets, and how far a program may be off it, by the operations of the text: a chip's
/// part of the routed experts is one sum in f32 with the shares inside, its part of the block goes
/// operator by operator, and one sum over the chips has both.
fn wanted(z: Sizes, of: &Numbers, fault: Fault) -> Vec<NearNumber> {
    let (whole, shared) = (z.inner * RANKS, z.shared * RANKS);
    let (gate_up, down) = (exact(&of.gate_up), exact(&of.down));
    let block = of.block.each_ref().map(|w| exact(w));
    let mut out = vec![];
    for x in of.x.chunks(z.width) {
        let x = exact(x);
        // Sums of small whole numbers over 16,384: exact in f32.
        let scores = numbers_of(&times(&exact(&of.router), &x));
        let ids = best(&scores, z.taken);
        let most = scores[ids[0]];
        let power = |l: &f64| exact(&[(l - most).exp()])[0].rounded(FUNCTION);
        let powers: Vec<NearNumber> = scores.iter().map(power).collect();
        let among: Vec<NearNumber> = if fault == Fault::Divided {
            ids.iter().map(|e| powers[*e]).collect()
        } else {
            powers.clone()
        };
        let all = at_the_ends(sum(&among, &[(among.len(), F32_)]), F32_, |t| 1.0 / t);
        let share = |e: usize| powers[e].times(all).rounded(F32_);
        let line = |e: usize, i: usize| {
            let from = (e * 2 * whole + i) * z.width;
            times(&gate_up[from..][..z.width], &x)[0]
        };
        let bf16 = |x: Vec<NearNumber>| -> Vec<NearNumber> {
            x.into_iter().map(|n| n.rounded(BF16)).collect()
        };
        let (gate, up) = (bf16(times(&block[0], &x)), bf16(times(&block[1], &x)));
        let inside = bf16(gate.iter().zip(&up).map(|(g, u)| silu(*g, *u)).collect());
        for d in 0..z.width {
            // Each chip adds its part of both and rounds it, and the parts are added in bf16.
            let routed = |rank: usize| {
                let mut terms = vec![];
                for (e, f) in (ids.iter()).flat_map(|e| own_run(rank, z.inner).map(|f| (*e, f))) {
                    let made = silu(line(e, f), line(e, whole + f)).times(share(e));
                    let made = made.rounded(F32_).rounded(BF16);
                    terms.push(made.times(down[(e * z.width + d) * whole + f]));
                }
                sum(&terms, &[(z.experts * z.inner, F32_)]).rounded(BF16)
            };
            let part = |rank: usize| {
                let term = |f: usize| inside[f].times(block[2][d * shared + f]);
                let terms: Vec<NearNumber> = own_run(rank, z.shared).map(term).collect();
                sum(&terms, &[(z.shared, F32_)]).rounded(BF16)
            };
            let of_rank = |rank: usize| {
                let there = match fault {
                    Fault::NoBlock => false,
                    Fault::OwnPart => rank == 0,
                    _ => true,
                };
                let mut both = vec![routed(rank)];
                both.extend(there.then(|| part(rank)));
                sum(&both, &[(1, F32_)]).rounded(BF16)
            };
            let all: Vec<NearNumber> = (0..RANKS).map(of_rank).collect();
            out.push(sum(&all, &[(RANKS, BF16)]));
        }
    }
    out
}

#[test]
fn a_row_gets_its_experts_and_the_block_without_a_gate() {
    let z = SMALL;
    let of = numbers(z);
    let (whole, shared) = (z.inner * RANKS, z.shared * RANKS);
    // Rows `rank * own ..` of each of the matrices that `count` rows of `width` numbers are.
    let rows_of = |x: &[f64], count: usize, own: usize, rank: usize| -> Vec<f64> {
        let one = |m: &[f64]| m[rank * own * z.width..][..own * z.width].to_vec();
        x.chunks(count * z.width).flat_map(one).collect()
    };
    let columns_of = |x: &[f64], count: usize, own: usize, rank: usize| -> Vec<f64> {
        let one = |line: &[f64]| line[rank * own..][..own].to_vec();
        x.chunks(count).flat_map(one).collect()
    };
    let each = |of: &dyn Fn(usize) -> Vec<f64>| (0..RANKS).map(of).collect::<OnChips>();
    let given = [
        each(&|_| of.x.clone()),
        each(&|r| rows_of(&of.router, z.experts, z.experts / RANKS, r)),
        each(&|r| rows_of(&of.gate_up, whole, z.inner, r)),
        each(&|r| columns_of(&of.down, whole, z.inner, r)),
        each(&|r| rows_of(&of.block[0], shared, z.shared, r)),
        each(&|r| rows_of(&of.block[1], shared, z.shared, r)),
        each(&|r| columns_of(&of.block[2], shared, z.shared, r)),
    ];
    let right = wanted(z, &of, Fault::None);
    for fault in [Fault::Divided, Fault::NoBlock, Fault::OwnPart] {
        is_seen(&format!("{fault:?}"), &right, &wanted(z, &of, fault));
    }
    let left = each(&|_| numbers_of(&right));
    for (name, row_of) in [
        ("unit-shared-block", Row::ARank),
        ("unit-shared-block-one-row", Row::One),
    ] {
        let module = unit(z, row_of).on(n(RANKS)).expect("one text");
        write_case(
            name,
            &module,
            &given,
            std::slice::from_ref(&left),
            limit(&right),
        );
    }
}

/// DeepSeek-V2-Lite's own sizes on a rank: 176 of 1,408 inner numbers of 64 experts, 6 a row, and
/// 352 of 2,816 of the block. The chips add up a row's numbers once, for the experts and the block
/// together.
#[test]
fn the_published_sizes_have_a_text() {
    for (rows, row_of) in [
        (32, Row::ARank),
        (512, Row::ARank),
        (32, Row::One),
        (512, Row::One),
    ] {
        let z = Sizes {
            rows,
            experts: 64,
            taken: 6,
            width: 2048,
            inner: 176,
            shared: 352,
        };
        let module = unit(z, row_of).on(n(RANKS)).expect("one text");
        let of = |op: fn(&Operation) -> bool| -> Vec<Vec<u64>> {
            let steps = module.steps.iter().filter(|s| op(&s.op));
            steps.map(|s| s.results[0].shape.clone()).collect()
        };
        let sums = of(|o| matches!(o, Operation::AllReduce { .. }));
        let a_row = |count: u64| vec![n(rows), count];
        // The choice and its shares are the first chip's, given to all in one sum.
        assert_eq!(sums, [a_row(12), a_row(2048)]);
        let products = of(|o| matches!(o, Operation::DotGeneral { .. }));
        assert!(
            products.contains(&vec![n(rows), 64, 2 * 176]),
            "{products:?}"
        );
        write_text(&format!("exchanges-experts-{row_of:?}-r{rows}"), &module);
    }
}

/// A block that something else reads too has a sum of its own, and then there are two.
#[test]
fn a_sum_that_is_read_elsewhere_too_is_made_by_itself() {
    let mut h = unit(SMALL, Row::ARank);
    let (last, block) = (
        h.contract.body.len() - 1,
        h.contract.body[h.contract.body.len() - 1].args[1].clone(),
    );
    assert!(matches!(
        h.contract.body[last].args[0],
        OperandWire::Body(_)
    ));
    let sums = |h: &Hand| {
        let module = h.on(n(RANKS)).expect("one text");
        let one = |s: &&crate::ir::Instruction| {
            matches!(s.op, Operation::AllReduce { .. }) && s.results[0].element == Bf16
        };
        module.steps.iter().filter(one).count()
    };
    assert_eq!(sums(&h), 1);
    for rank in 0..RANKS {
        let out = h.array(Bf16, &[n(SMALL.rows), n(SMALL.width)]);
        h.on_chip(out.0 as usize, rank);
        h.store(out, Bf16, SMALL.width as i64, block.clone());
    }
    assert_eq!(sums(&h), 2);
}

/// A result that is every chip's takes the sum of all parts, and not one chip's part.
#[test]
fn a_chips_own_part_is_not_every_chips_result() {
    let mut h = unit(SMALL, Row::One);
    let last = h.contract.body.last().expect("the last sum");
    let OperandWire::Body(block) = last.args[1] else {
        panic!("the block's sum");
    };
    let part = h.contract.body[block as usize].args[0].clone();
    h.contract.outputs[0].source = part;
    match h.on(n(RANKS)) {
        Err(crate::why::EmitError::View { why, .. }) => {
            assert!(why.contains("a chip's own value"), "{why}")
        }
        other => panic!("{other:?}"),
    }
}
