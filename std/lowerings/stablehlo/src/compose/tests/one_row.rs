//! What stands around a row that all chips have as one, in one array that lies whole on each:
//! products that are cut behind it, their sum back into one row, the router and the head with the
//! choice, each result given once. It is the form of DeepSeek-V2-Lite whose pages are dealt to the
//! chips.
use super::super::view::{linear, sum as sum_of, word};
use super::by_hand::{dim, Hand, LIVE};
use crate::cases::{write_case, OnChips};
use crate::emit::experts::tests::{best, uneven};
use crate::ir::Element::{self, Bf16, F32, I32, I64, U32};
use crate::ir::Operation;
use crate::tests::near::{exact, limit, numbers_of, sum, times, NearNumber, BF16, F32_, FUNCTION};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

const RANKS: usize = 8;
const ROWS: usize = 3;
const WIDTH: usize = 4;
/// Inner numbers of a chip.
const INNER: usize = 2;
/// Experts, or tokens, of a chip.
const OWN: usize = 2;
/// Experts of a row.
const TAKEN: usize = 3;

fn n(x: usize) -> u64 {
    x as u64
}

/// An array a chip, the chip's own.
fn each(h: &mut Hand, element: Element, shape: &[u64]) -> Vec<BufferIxWire> {
    let one = |chip| {
        let b = h.array(element, shape);
        h.on_chip(b.0 as usize, chip);
        b
    };
    (0..RANKS).map(one).collect()
}

/// Of each chip its part of `parts` numbers a row, by the row `x` that all have.
fn products(
    h: &mut Hand,
    x: &OperandWire,
    weights: &[BufferIxWire],
    parts: usize,
) -> Vec<OperandWire> {
    let one = |w: &BufferIxWire| {
        let w = h.shared(*w, Bf16, 0, (parts * WIDTH) as i64);
        let words = [1, n(parts), n(WIDTH), 0];
        h.node("coral/matmul", &words, &[x.clone(), w], parts as i64)
    };
    weights.iter().map(one).collect()
}

/// The sum of what each chip makes of its own inner numbers.
fn summed(h: &mut Hand, inside: &[OperandWire], weights: &[BufferIxWire]) -> OperandWire {
    let one = |(x, w): (&OperandWire, &BufferIxWire)| {
        let w = h.shared(*w, Bf16, 0, (WIDTH * INNER) as i64);
        let words = [1, n(WIDTH), n(INNER), 0];
        h.node("coral/matmul", &words, &[x.clone(), w], WIDTH as i64)
    };
    let parts: Vec<_> = inside.iter().zip(weights).map(one).collect();
    h.node("coral/add", &[n(WIDTH), n(RANKS), 0], &parts, WIDTH as i64)
}

/// Numbers above 0, so that no sum takes away what another adds.
fn above(count: usize, seed: usize) -> Vec<f64> {
    let one = |v: &f64| v.abs() / 4.0 + 1.0 / 32.0;
    uneven(count, seed).iter().map(one).collect()
}

/// The chips' equal parts of `x`, one behind the other.
fn dealt(x: &[f64]) -> OnChips {
    x.chunks(x.len() / RANKS).map(<[f64]>::to_vec).collect()
}

fn all(x: &[f64]) -> OnChips {
    vec![x.to_vec(); RANKS]
}

fn bf16(x: Vec<NearNumber>) -> Vec<NearNumber> {
    x.into_iter().map(|v| v.rounded(BF16)).collect()
}

/// The dense block: two products cut by their outputs, the gate, and the sum over the chips in one
/// array for all. `alone`: the products by themselves, or the sum by itself.
#[test]
fn a_dense_block_goes_from_one_row_to_one() {
    let rows = [n(ROWS), n(WIDTH)];
    let inner = [n(ROWS), n(INNER)];
    let x = above(ROWS * WIDTH, 1);
    let of = |seed: usize| dealt(&above(RANKS * INNER * WIDTH, seed));
    let (gate, up, down) = (of(2), of(3), of(4));
    let by_row = |x: &[f64], w: &[f64]| -> Vec<NearNumber> {
        let one = |x: &[f64]| bf16(times(&exact(w), &exact(x)));
        x.chunks(WIDTH).flat_map(one).collect()
    };
    let near = |w: &OnChips| -> Vec<Vec<NearNumber>> { w.iter().map(|w| by_row(&x, w)).collect() };
    let (gates, ups) = (near(&gate), near(&up));

    // The products alone: a result a chip.
    let mut h = Hand::new(ROWS as i64, 0);
    let row = h.array(Bf16, &rows);
    let w = each(&mut h, Bf16, &[n(INNER), n(WIDTH)]);
    let y = each(&mut h, Bf16, &inner);
    let row = h.row(row, Bf16, WIDTH as i64);
    let made = products(&mut h, &row, &w, INNER);
    for (y, made) in y.iter().zip(made) {
        h.store(*y, Bf16, INNER as i64, made);
    }
    let module = h.on(n(RANKS)).expect("one text");
    let left = gates.iter().map(|g| numbers_of(g)).collect();
    let far = gates.iter().map(|g| limit(g)).fold(0.0, f64::max);
    write_case(
        "unit-one-row-products",
        &module,
        &[all(&x), gate.clone()],
        &[left],
        far,
    );

    // The sum alone: one result, whole on every chip.
    let sums = |inside: &[Vec<NearNumber>]| -> Vec<NearNumber> {
        let at = |i: usize| {
            let (t, d) = (i / WIDTH, i % WIDTH);
            let part = |chip: usize| {
                let own = &inside[chip][t * INNER..][..INNER];
                let w = exact(&down[chip][d * INNER..][..INNER]);
                let terms: Vec<_> = own.iter().zip(w).map(|(a, w)| a.times(w)).collect();
                sum(&terms, &[(INNER, F32_)]).rounded(BF16)
            };
            let parts: Vec<_> = (0..RANKS).map(part).collect();
            sum(&parts, &[(RANKS, BF16)])
        };
        (0..ROWS * WIDTH).map(at).collect()
    };
    let mut h = Hand::new(ROWS as i64, 0);
    let own = each(&mut h, Bf16, &inner);
    let w = each(&mut h, Bf16, &[n(WIDTH), n(INNER)]);
    let y = h.array(Bf16, &rows);
    let inside: Vec<_> = own.iter().map(|b| h.row(*b, Bf16, INNER as i64)).collect();
    let made = summed(&mut h, &inside, &w);
    h.store(y, Bf16, WIDTH as i64, made);
    let module = h.on(n(RANKS)).expect("one text");
    let own = dealt(&above(RANKS * ROWS * INNER, 6));
    let right = sums(&own.iter().map(|x| exact(x)).collect::<Vec<_>>());
    let left = all(&numbers_of(&right));
    write_case(
        "unit-one-row-sum",
        &module,
        &[own, down.clone()],
        &[left],
        limit(&right),
    );

    // All of it in one unit.
    let mut h = Hand::new(ROWS as i64, 0);
    let row = h.array(Bf16, &rows);
    let [g, u] = [0; 2].map(|_| each(&mut h, Bf16, &[n(INNER), n(WIDTH)]));
    let w = each(&mut h, Bf16, &[n(WIDTH), n(INNER)]);
    let y = h.array(Bf16, &rows);
    let row = h.row(row, Bf16, WIDTH as i64);
    let (g, u) = (
        products(&mut h, &row, &g, INNER),
        products(&mut h, &row, &u, INNER),
    );
    let inside: Vec<_> = (g.into_iter().zip(u))
        .map(|(g, u)| h.node("coral/gated-silu", &[n(INNER), 0], &[g, u], INNER as i64))
        .collect();
    let made = summed(&mut h, &inside, &w);
    h.store(y, Bf16, WIDTH as i64, made);
    let module = h.on(n(RANKS)).expect("one text");
    let silu = |(g, u): (&NearNumber, &NearNumber)| {
        let open = g.times(g.logistic()).rounded(F32_);
        open.times(*u).rounded(F32_).rounded(BF16)
    };
    let inside: Vec<Vec<NearNumber>> = (gates.iter().zip(&ups))
        .map(|(g, u)| g.iter().zip(u).map(silu).collect())
        .collect();
    let right = sums(&inside);
    let left = all(&numbers_of(&right));
    let given = [all(&x), gate, up, down];
    write_case(
        "unit-one-row-dense",
        &module,
        &given,
        &[left],
        limit(&right),
    );
}

/// The scores of a row, a part of them a chip, one behind the other.
fn scores(h: &mut Hand, x: &OperandWire, w: &[BufferIxWire], format: u64) -> OperandWire {
    let one = |w: &BufferIxWire| {
        let w = h.shared(*w, Bf16, 0, (OWN * WIDTH) as i64);
        let words = [1, n(OWN), n(WIDTH), format];
        h.node("coral/matmul", &words, &[x.clone(), w], OWN as i64)
    };
    let parts: Vec<_> = w.iter().map(one).collect();
    let words = [vec![1], vec![n(OWN); RANKS]].concat();
    h.node("coral/concat", &words, &parts, (OWN * RANKS) as i64)
}

/// Rows of small whole numbers over 8 and matrices of them: their products are exact in f32. The
/// best three scores of a row are far apart, and the best of each row is another chip's.
fn row_and_matrices() -> (Vec<f64>, OnChips, Vec<Vec<f64>>) {
    let x = uneven(ROWS * WIDTH, 1);
    let w = dealt(&uneven(RANKS * OWN * WIDTH, 3));
    let made = x.chunks(WIDTH).map(|x| {
        let of = |w: &Vec<f64>| numbers_of(&times(&exact(w), &exact(x)));
        w.iter().flat_map(of).collect()
    });
    let made = made.collect();
    (x, w, made)
}

/// The router: scores in f32 from one row, and the choice and its shares once, whole on every chip.
#[test]
fn a_router_gives_one_choice_of_one_row() {
    let (count, taken) = (n(OWN * RANKS), n(TAKEN));
    let mut h = Hand::new(ROWS as i64, 0);
    let x = h.array(Bf16, &[n(ROWS), n(WIDTH)]);
    let w = each(&mut h, Bf16, &[n(OWN), n(WIDTH)]);
    let weights = h.array(F32, &[n(ROWS), taken]);
    let ids = h.array(I32, &[n(ROWS), taken]);
    let x = h.row(x, Bf16, WIDTH as i64);
    let row = scores(&mut h, &x, &w, 1);
    let of = std::slice::from_ref(&row);
    let chosen = h.node(
        "coral/expert-choice",
        &[count, taken, 0, 1, 1],
        of,
        TAKEN as i64,
    );
    *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
    let words = [count, taken, 0, 0, 1, 1, 1];
    let args = [row, chosen.clone()];
    let shares = h.node("coral/expert-weights", &words, &args, TAKEN as i64);
    h.store(weights, F32, TAKEN as i64, shares);
    h.store(ids, I32, TAKEN as i64, chosen);
    let module = h.on(n(RANKS)).expect("one text");
    let (x, w, made) = row_and_matrices();
    let of_row = |l: &Vec<f64>| -> (Vec<f64>, Vec<f64>) {
        let ids = best(l, TAKEN);
        let whole: f64 = l.iter().map(|v| v.exp()).sum();
        let shares = ids.iter().map(|e| l[*e].exp() / whole).collect();
        (ids.iter().map(|e| *e as f64).collect(), shares)
    };
    let (ids, shares): (Vec<_>, Vec<_>) = made.iter().map(of_row).unzip();
    write_case(
        "unit-one-row-router",
        &module,
        &[all(&x), w],
        &[all(&shares.concat()), all(&ids.concat())],
        2.0 * FUNCTION + (OWN * RANKS + 2) as f64 * F32_,
    );
}

/// The head with the sampler: one row in, and one token a row, which chip 0 has. The launch writes
/// one more array on each other chip, which no output says. Where the launch asks temperature 0 of
/// every live row, no chip gets a row of logits, and the token is the same.
#[test]
fn a_head_gives_one_token_of_one_row() {
    let head = |once: bool, greedy: bool| {
        let mut h = Hand::new(ROWS as i64, 0);
        let x = h.array(Bf16, &[n(ROWS), n(WIDTH)]);
        let w = each(&mut h, Bf16, &[n(OWN), n(WIDTH)]);
        let settings = h.array(U32, &[n(ROWS), 7]);
        let position = h.array(I64, &[n(ROWS)]);
        let out = each(&mut h, I64, &[n(ROWS)]);
        let x = h.row(x, Bf16, WIDTH as i64);
        let row = scores(&mut h, &x, &w, 0);
        let args = [row, h.row(settings, U32, 7), h.row(position, I64, 1)];
        let chosen = h.node("coral/sample", &[n(OWN * RANKS)], &args, 1);
        *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
        h.store(out[0], I64, 1, chosen);
        if greedy {
            let own = word(settings, WordKindWire::U32, 0, &[(7, dim(0))]);
            h.event().int_pre.push(AssertWire::AllHold {
                rank: 1,
                bounds: vec![linear(0, &[(1, LIVE)])],
                guards: vec![],
                conclusion: sum_of(0, &[], &[(-1, own)]),
            });
        }
        let own = h.event().writes.last().expect("the store").clone();
        for other in out[1..].iter().filter(|_| !once) {
            let mut view = own.clone();
            view.cells[0].buffer = *other;
            view.write_units[0].buffer = *other;
            h.event().writes.push(view);
        }
        if once {
            // The other chips have no array in that place.
            h.launch().args.truncate(out[1].0 as usize);
            h.arrays.arrays.truncate(out[1].0 as usize);
        }
        h.on(n(RANKS))
    };
    let (x, w, made) = row_and_matrices();
    let tokens: Vec<f64> = made.iter().map(|l| best(l, 1)[0] as f64).collect();
    let nothing = vec![f64::NAN; ROWS];
    let left = (0..RANKS).map(|c| {
        if c == 0 {
            tokens.clone()
        } else {
            nothing.clone()
        }
    });
    let left = [left.collect()];
    // The chips share the rows of the sampler; of the greedy choice each has the largest of its own
    // words, whose value, number and whether all are finite go to all in one exchange.
    for (name, greedy) in [
        ("unit-one-row-head", false),
        ("unit-one-row-head-greedy", true),
    ] {
        let module = head(false, greedy).expect("one text");
        let mut given = vec![all(&x), w.clone(), all(&[0.0; 7 * ROWS]), all(&[3.0; ROWS])];
        // An array of picks goes in for good and comes back in its place.
        if module.inputs.len() > given.len() {
            given.push(all(&[0.0; ROWS]));
        }
        write_case(name, &module, &given, &left, 0.0);
        let one = |s: &&crate::ir::Instruction| matches!(s.op, Operation::AllGather(_));
        assert_eq!(module.steps.iter().filter(one).count(), 1, "{name}");
        let text = crate::cases::shown(&module);
        assert_eq!(text.contains("stablehlo.exponential"), !greedy, "{name}");
    }
    // One program for all chips gives as many arrays on each.
    match head(true, false) {
        Err(EmitError::Unit { why, .. } | EmitError::View { why, .. }) => {
            assert!(why.contains("do not all do the same"), "{why}")
        }
        other => panic!("{other:?}"),
    }
}

/// **A result that is one node of the plan, on chip 0**, with an array beside it on each other chip
/// that no output says: the rows of the one row's product, which another program may go on with.
/// Every chip has the value, so every chip gives it. Two such arrays on one chip are refused.
#[test]
fn a_result_of_chip_0_has_arrays_beside_it_that_nobody_reads() {
    let rows = [n(ROWS), n(WIDTH)];
    let unit = |second: bool| {
        let mut h = Hand::new(ROWS as i64, 0);
        let x = h.array(Bf16, &rows);
        let w = h.array(Bf16, &[n(WIDTH), n(WIDTH)]);
        let out = each(&mut h, Bf16, &rows);
        let x = h.row(x, Bf16, WIDTH as i64);
        let w = h.shared(w, Bf16, 0, (WIDTH * WIDTH) as i64);
        let words = [1, n(WIDTH), n(WIDTH), 0];
        let made = h.node("coral/matmul", &words, &[x, w], WIDTH as i64);
        h.store(out[0], Bf16, WIDTH as i64, made);
        let own = h.event().writes.last().expect("the store").clone();
        for other in &out[1..] {
            let mut view = own.clone();
            view.cells[0].buffer = *other;
            view.write_units[0].buffer = *other;
            h.event().writes.push(view);
        }
        if second {
            h.on_chip(out[3].0 as usize, 2);
        }
        h.on(n(RANKS))
    };
    let module = unit(false).expect("one text");
    assert_eq!((module.outputs.len(), module.gives.len()), (1, RANKS));
    let (x, w) = (above(ROWS * WIDTH, 1), above(WIDTH * WIDTH, 2));
    let made = x.chunks(WIDTH).map(|x| bf16(times(&exact(&w), &exact(x))));
    let made: Vec<NearNumber> = made.flatten().collect();
    let left = all(&numbers_of(&made));
    write_case(
        "unit-one-row-beside",
        &module,
        &[all(&x), all(&w)],
        &[left],
        limit(&made),
    );
    match unit(true) {
        Err(EmitError::View { why, .. }) => assert!(why.contains("a second array"), "{why}"),
        other => panic!("{other:?}"),
    }
}

/// The same where each chip has the row in an array of its own, all eight one value of the plan: a
/// chip gives its own rows, by the one text. What another output says of another chip is refused.
#[test]
fn a_result_beside_the_first_chips_is_the_chips_own() {
    let rows = [n(ROWS), n(WIDTH)];
    let unit = |said: bool| {
        let mut h = Hand::new(ROWS as i64, 0);
        let x = each(&mut h, Bf16, &rows);
        let w = h.array(Bf16, &[n(WIDTH), n(WIDTH)]);
        let out = each(&mut h, Bf16, &rows);
        let words = [1, n(WIDTH), n(WIDTH), 0];
        let made: Vec<OperandWire> = x
            .iter()
            .map(|x| {
                let x = h.row(*x, Bf16, WIDTH as i64);
                let w = h.shared(w, Bf16, 0, (WIDTH * WIDTH) as i64);
                h.node("coral/matmul", &words, &[x, w], WIDTH as i64)
            })
            .collect();
        h.store(out[0], Bf16, WIDTH as i64, made[0].clone());
        let own = h.event().writes.last().expect("the store").clone();
        for other in &out[1..] {
            if said {
                h.store(*other, Bf16, WIDTH as i64, made[0].clone());
                continue;
            }
            let mut view = own.clone();
            view.cells[0].buffer = *other;
            view.write_units[0].buffer = *other;
            h.event().writes.push(view);
        }
        h.on(n(RANKS))
    };
    let module = unit(false).expect("one text");
    assert_eq!((module.outputs.len(), module.gives.len()), (1, RANKS));
    let (x, w) = (above(ROWS * WIDTH, 1), above(WIDTH * WIDTH, 2));
    let made = x.chunks(WIDTH).map(|x| bf16(times(&exact(&w), &exact(x))));
    let made: Vec<NearNumber> = made.flatten().collect();
    write_case(
        "unit-own-row-beside",
        &module,
        &[all(&x), all(&w)],
        &[all(&numbers_of(&made))],
        limit(&made),
    );
    match unit(true) {
        Err(EmitError::View { why, .. }) => assert!(why.contains("another chip"), "{why}"),
        other => panic!("{other:?}"),
    }
}
