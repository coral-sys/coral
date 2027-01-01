//! A merged layer of Llama, and its head: units of a dozen operators, against
//! numbers worked out in f64 from the meaning of each operator.
//!
//! All numbers are f32, so that the limits are sharp: each number is worked out along with how far
//! off an f32 computation of it may be ([`by_meaning`]), rounding by rounding.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, plain, Hand, LIVE, PAGES, REQUESTS};
use super::stores::split;
use super::{any_bits, numbers, on_all};
use crate::cases::write_case;
use crate::emit::dense::tests::by_meaning;
use crate::ir::Element::{self, F32, I32, I64, U32};
use crate::tests::near::{exact, limit, numbers_of, NearNumber};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramResultWire;

/// Rows, query heads, key heads, numbers a head: 8 key heads, one for each chip of eight.
const R: usize = 4;
const H: usize = 16;
const G: usize = 8;
const D: usize = 2;
/// The length of a row, of its key heads, of the feed-forward rows, and the vocabulary.
const HIDDEN: usize = H * D;
const KEYS: usize = G * D;
const WIDE: usize = 24;
const VOCAB: usize = 40;
/// Pages, positions a page, pages of a request's row.
const P: usize = 4;
const C: usize = 4;
const M: usize = 2;
/// Bytes of a number.
const B: i64 = 4;

const POOL: [u64; 5] = [P as u64, C as u64, 2, G as u64, D as u64];

/// The port of half `half` of the pool: the positions of row `t`'s request up to its own.
fn seen_by(pool: BufferIxWire, [table, lens, starts]: [BufferIxWire; 3], half: i64) -> PortWire {
    let (c, m, row) = (C as i64, M as i64, KEYS as i64);
    let own = |of, more| word(of, WordKindWire::I32, more, &[(1, dim(3))]);
    let begun = vec![
        sum(0, &[(1, dim(0))], &[(-1, own(starts, 0))]),
        sum(-1, &[(-1, dim(0))], &[(1, own(starts, 1))]),
    ];
    let last = [(-1, own(starts, 1)), (1, own(lens, 0))];
    let mut guards = begun.clone();
    guards.push(sum(0, &[(1, dim(0)), (-1, dim(1))], &last));
    guards.extend(split(1, c, 4, 5));
    let bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(c * m, &[]),
        linear(row, &[]),
        linear(0, &[(1, REQUESTS)]),
        linear(m, &[]),
        linear(c, &[]),
    ];
    let position = 2 * row * B;
    let page = word(table, WordKindWire::I32, 0, &[(m, dim(3)), (1, dim(4))]);
    let place = [(position, dim(5)), (B, dim(2))];
    let offset = sum(half * row * B, &place, &[(position * c, page)]);
    PortWire {
        view: Hand::view(pool, F32, bounds, guards, offset),
        members: sum(1, &[(1, dim(0))], &last),
        zero: vec![],
        mirror: None,
        pin: Some(PinWire {
            guards: begun,
            count: linear(0, &[(1, REQUESTS)]),
        }),
    }
}

/// Each row's key and value stored at the row's slot of the pool.
fn store_pairs(h: &mut Hand, pool: BufferIxWire, slots: BufferIxWire, sources: [OperandWire; 2]) {
    let (c, row) = (C as i64, KEYS as i64);
    let own = word(slots, WordKindWire::I64, 0, &[(1, dim(0))]);
    for (half, source) in (0..).zip(sources) {
        let bounds = vec![
            linear(0, &[(1, LIVE)]),
            linear(1, &[]),
            linear(row, &[]),
            linear(0, &[(1, PAGES)]),
            linear(c, &[]),
        ];
        let guards = vec![
            sum(0, &[], &[(1, own.clone())]),
            sum(0, &[(c, dim(3)), (1, dim(4))], &[(-1, own.clone())]),
            sum(0, &[(-c, dim(3)), (-1, dim(4))], &[(1, own.clone())]),
        ];
        let position = 2 * row * B;
        let place = [(position * c, dim(3)), (position, dim(4)), (B, dim(2))];
        let mut view = Hand::view(pool, F32, bounds, guards, plain(half * row * B, &place));
        view.write_units.clone_from(&view.cells);
        h.event().writes.push(view.clone());
        h.contract.outputs.push(OutputWire {
            view,
            source,
            live: vec![sum(0, &[], &[(1, own.clone())])],
            pin: None,
        });
    }
    let past = word(slots, WordKindWire::I64, 0, &[(1, dim(0)), (1, LIVE)]);
    let rows = h.rows;
    h.event().int_pre.push(AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(rows, &[(-1, LIVE)])],
        guards: vec![],
        conclusion: sum(-1, &[], &[(-1, past)]),
    });
}

/// A unit in the making with the whole numbers of its buffers, and what each result has to be.
struct Step {
    hand: Hand,
    given: Vec<Vec<f64>>,
    /// The buffers that the unit leaves: which, its numbers and how far off they may be.
    left: Vec<(BufferIxWire, Vec<f64>, f64)>,
}

impl Step {
    fn new(rows: usize) -> Self {
        Step {
            hand: Hand::new(rows as i64, 0),
            given: vec![],
            left: vec![],
        }
    }

    fn array(&mut self, element: Element, shape: &[usize], numbers: Vec<f64>) -> BufferIxWire {
        assert_eq!(numbers.len(), shape.iter().product::<usize>());
        self.given.push(numbers);
        let shape: Vec<u64> = shape.iter().map(|n| *n as u64).collect();
        self.hand.array(element, &shape)
    }

    /// The cases of the unit on so many chips, which all have all of it: one for each result, since
    /// each has its own limit, in which the others are not compared.
    fn cases(&self, name: &str, chips: u64) -> crate::ir::Module {
        let module = self
            .hand
            .on(chips)
            .unwrap_or_else(|why| panic!("{name}: {why:?}"));
        let given: Vec<Vec<f64>> = (module.takes.iter())
            .map(|t| self.given[t.slot as usize].clone())
            .collect();
        let given = on_all(chips, &given);
        for (buffer, wanted, limit) in &self.left {
            let mut found = 0;
            let left: Vec<Vec<f64>> = (module.gives.iter())
                .map(|g| {
                    let slot = match g.into {
                        ProgramResultWire::Fresh(slot) => slot,
                        ProgramResultWire::InPlace(i) => module.takes[i as usize].slot,
                    };
                    if u64::from(slot) == buffer.0 {
                        found += 1;
                        return wanted.clone();
                    }
                    vec![f64::NAN; self.given[slot as usize].len()]
                })
                .collect();
            assert_eq!(found, 1, "{name}: buffer {} is left once", buffer.0);
            let name = format!("merged-{name}-on-{chips}-leaves-{}", buffer.0);
            write_case(&name, &module, &given, &on_all(chips, &left), *limit);
        }
        module
    }
}

/// The numbers and their limit.
fn result(x: &[NearNumber]) -> (Vec<f64>, f64) {
    let limit = limit(x);
    assert!(limit < 1.0 / 1024.0, "{limit}: too wide to see much");
    (numbers_of(x), limit)
}

/// What a row with queries `q` gets from positions `0 ..= last` of a request with these pages: each
/// query head from its key head.
fn attended_row(q: &[f64], pool: &[f64], pages: &[usize], last: usize) -> Vec<NearNumber> {
    let head = |(h, q): (usize, &[f64])| {
        let at = |j: usize, half: usize| {
            let position = pages[j / C] * C + j % C;
            &pool[((position * 2 + half) * G + h * G / H) * D..][..D]
        };
        let seen: Vec<[&[f64]; 2]> = (0..=last).map(|j| [at(j, 0), at(j, 1)]).collect();
        by_meaning::attended(q, &seen)
    };
    q.chunks(D).enumerate().flat_map(head).collect()
}

/// `n` numbers that an f32 has exactly, between -9/8 and 9/8.
fn small(n: usize, seed: usize) -> Vec<f64> {
    numbers(n, seed).iter().map(|v| v / 8.0).collect()
}

fn f32_bits(x: f64) -> f64 {
    f64::from((x as f32).to_bits())
}

/// From the attention of one layer to the keys and values of the next: sixteen operators, three
/// results.
fn layer() -> Step {
    let mut s = Step::new(R);
    // Request 0 has rows 0 to 2 and 6 positions, request 1 row 3 and 3 positions. The third row of
    // the table is no request of the step.
    let (table, lens, starts) = ([3, 1, 2, 0, 0, 0], [6, 3], [0, 3, 4]);
    let last = [(0, 3), (0, 4), (0, 5), (1, 2)];
    let words = |x: &[usize]| -> Vec<f64> { x.iter().map(|v| *v as f64).collect() };
    let (x, q) = (small(R * HIDDEN, 1), small(R * HIDDEN, 2));
    let pool = small(P * C * 2 * KEYS, 3);
    // None of them 0, which would make a key 0.
    let angles = |seed| -> Vec<f64> { small(R * D, seed).iter().map(|v| v + 1.0 / 16.0).collect() };
    let (cos, sin) = (angles(4), angles(5));
    // Small weights, so that the numbers do not grow from operator to operator and their errors
    // with them.
    let weight = |out: usize, inner: usize, seed| -> Vec<f64> {
        small(out * inner, seed).iter().map(|v| v / 8.0).collect()
    };
    let (o, down) = (weight(HIDDEN, HIDDEN, 6), weight(HIDDEN, WIDE, 7));
    let (gate, up) = (weight(WIDE, HIDDEN, 8), weight(WIDE, HIDDEN, 9));
    let (scale, next_scale) = (small(HIDDEN, 10), small(HIDDEN, 12));
    let (wq, wk, wv) = (
        weight(HIDDEN, HIDDEN, 13),
        weight(KEYS, HIDDEN, 14),
        weight(KEYS, HIDDEN, 15),
    );
    let (slots, old) = ([7.0, 0.0, -1.0, 14.0], any_bits(P * C * 2 * KEYS));

    let x_at = s.array(F32, &[R, HIDDEN], x.clone());
    let q_at = s.array(F32, &[R, HIDDEN], q.clone());
    let shape = POOL.map(|n| n as usize);
    let pool_at = s.array(U32, &shape, pool.iter().map(|v| f32_bits(*v)).collect());
    let tables = [
        s.array(I32, &[3, M], words(&table)),
        s.array(I32, &[2], words(&lens)),
        s.array(I32, &[3], words(&starts)),
    ];
    let cos_at = s.array(F32, &[R, D], cos.clone());
    let sin_at = s.array(F32, &[R, D], sin.clone());
    let o_at = s.array(F32, &[HIDDEN, HIDDEN], o.clone());
    let down_at = s.array(F32, &[HIDDEN, WIDE], down.clone());
    let gate_at = s.array(F32, &[WIDE, HIDDEN], gate.clone());
    let up_at = s.array(F32, &[WIDE, HIDDEN], up.clone());
    let scale_at = s.array(F32, &[HIDDEN], scale.clone());
    let next_scale_at = s.array(F32, &[HIDDEN], next_scale.clone());
    let wq_at = s.array(F32, &[HIDDEN, HIDDEN], wq.clone());
    let wk_at = s.array(F32, &[KEYS, HIDDEN], wk.clone());
    let wv_at = s.array(F32, &[KEYS, HIDDEN], wv.clone());
    let next_at = s.array(U32, &shape, old.clone());
    let slots_at = s.array(I64, &[R], slots.to_vec());
    let x_out = s.array(F32, &[R, HIDDEN], vec![0.0; R * HIDDEN]);
    let q_out = s.array(F32, &[R, HIDDEN], vec![0.0; R * HIDDEN]);

    let h = &mut s.hand;
    let (hidden, keys, wide) = (HIDDEN as u64, KEYS as u64, WIDE as u64);
    let row = HIDDEN as i64;
    let query = h.row(q_at, F32, row);
    let kept = [0, 1].map(|half| {
        h.contract.inputs.push(seen_by(pool_at, tables, half));
        OperandWire::Input(h.contract.inputs.len() as u64 - 1)
    });
    let residual = h.row(x_at, F32, row);
    let angles = [cos_at, sin_at].map(|at| h.row(at, F32, D as i64));
    let product = |h: &mut Hand, x: &OperandWire, at, out: u64, inner: u64| {
        let w = h.shared(at, F32, 0, (out * inner) as i64);
        h.node(
            "coral/matmul",
            &[1, out, inner, 1],
            &[x.clone(), w],
            out as i64,
        )
    };
    let norm = |h: &mut Hand, x: &OperandWire, at| {
        let w = h.shared(at, F32, 0, row);
        let words = [1, hidden, 1, 100_000, 1];
        h.node("coral/rms-norm", &words, &[x.clone(), w], row)
    };
    let add = |h: &mut Hand, a: &OperandWire, b: &OperandWire| {
        h.node("coral/add", &[hidden, 2, 1], &[a.clone(), b.clone()], row)
    };
    let turn = |h: &mut Hand, x: OperandWire, heads: usize| {
        let args = [x, angles[0].clone(), angles[1].clone()];
        let words = [1, heads as u64, D as u64, 1];
        h.node("coral/rotate", &words, &args, (heads * D) as i64)
    };
    let words = [1, H as u64, G as u64, D as u64, 1, 0, 0, 1];
    let [k, v] = kept;
    let attended = h.node("coral/attention", &words, &[query, k, v], row);
    let joined = product(h, &attended, o_at, hidden, hidden);
    let middle = add(h, &residual, &joined);
    let normed = norm(h, &middle, scale_at);
    let gates = product(h, &normed, gate_at, wide, hidden);
    let ups = product(h, &normed, up_at, wide, hidden);
    let act = h.node("coral/gated-silu", &[wide, 1], &[gates, ups], WIDE as i64);
    let lowered = product(h, &act, down_at, hidden, wide);
    let left = add(h, &middle, &lowered);
    let next = norm(h, &left, next_scale_at);
    let query = product(h, &next, wq_at, hidden, hidden);
    let query = turn(h, query, H);
    let key = product(h, &next, wk_at, keys, hidden);
    let key = turn(h, key, G);
    let value = product(h, &next, wv_at, keys, hidden);
    h.store(x_out, F32, row, left);
    h.store(q_out, F32, row, query);
    store_pairs(h, next_at, slots_at, [key, value]);

    let (mut x_near, mut q_near, mut new, mut pool_limit) = (vec![], vec![], old, 0.0_f64);
    let mut unsure = 0;
    for (t, (r, last)) in last.into_iter().enumerate() {
        let of = |x: &[f64], n: usize| x[t * n..(t + 1) * n].to_vec();
        let a = attended_row(&of(&q, HIDDEN), &pool, &table[r * M..(r + 1) * M], last);
        let middle = by_meaning::added(&exact(&of(&x, HIDDEN)), &by_meaning::product(&a, &o));
        let normed = by_meaning::norm(&middle, &scale);
        let gates = by_meaning::product(&normed, &gate);
        let ups = by_meaning::product(&normed, &up);
        let act = by_meaning::gated(&gates, &ups);
        let left = by_meaning::added(&middle, &by_meaning::product(&act, &down));
        let next = by_meaning::norm(&left, &next_scale);
        let (cos, sin) = (of(&cos, D), of(&sin, D));
        let turned = |w: &[f64]| by_meaning::turned(&by_meaning::product(&next, w), &cos, &sin);
        q_near.extend(turned(&wq));
        x_near.extend(left);
        if slots[t] < 0.0 {
            continue;
        }
        // The pool is integers, whose distance is that of the numbers' bits. A number so close to 0
        // that its last digits are most of it is not compared.
        let pair = [turned(&wk), by_meaning::product(&next, &wv)].concat();
        for (i, n) in pair.iter().enumerate() {
            let at = slots[t] as usize * 2 * KEYS + i;
            if n.v.abs() < 64.0 * n.off {
                (new[at], unsure) = (f64::NAN, unsure + 1);
                continue;
            }
            let bits = f32_bits(n.v);
            let far = |x: f64| (f32_bits(x) - bits).abs() + 1.0;
            pool_limit = pool_limit.max(far(n.v + n.off).max(far(n.v - n.off)) / bits);
            new[at] = bits;
        }
    }
    // Twice the number has 2^23 more, a hundredth of its bits.
    assert!(pool_limit < 1.0 / 4096.0, "{pool_limit}");
    assert!(unsure <= 4, "{unsure} of 96 numbers are not compared");
    for (at, near) in [(x_out, x_near), (q_out, q_near)] {
        let (numbers, limit) = result(&near);
        s.left.push((at, numbers, limit));
    }
    s.left.push((next_at, new, pool_limit));
    s
}

#[test]
fn a_merged_layer_leaves_its_rows_and_its_pairs() {
    let module = layer().cases("layer", 1);
    let donated: Vec<u32> = (module.takes.iter())
        .filter(|t| t.donated)
        .map(|t| t.slot)
        .collect();
    assert_eq!(donated, [17], "the pool that it stores into, and no other");
}

/// The rows that give a token, through the last norm and the head to the choice.
#[test]
fn a_merged_head_chooses_the_same_token_on_every_chip() {
    let picks = [4, 0, 2];
    let (x, scale) = (small(5 * HIDDEN, 20), small(HIDDEN, 21));
    let head = small(VOCAB * HIDDEN, 22);
    // Greedy by its temperature, greedy by its top-k, and drawn from so small a share that the
    // first largest alone is left.
    let bits = |x: f32| f64::from(x.to_bits());
    let one = bits(1.0);
    let settings = [
        [0.0, 0.0, one, 0.0, 7.0, 0.0, 1.0],
        [one, 1.0, one, 0.0, 8.0, 0.0, 1.0],
        [one, 0.0, bits(1e-6), 0.0, 9.0, 0.0, 1.0],
    ]
    .concat();
    let (mut logits, mut tokens) = (vec![], vec![]);
    for pick in picks {
        let row = exact(&x[pick * HIDDEN..(pick + 1) * HIDDEN]);
        let near = by_meaning::product(&by_meaning::norm(&row, &scale), &head);
        tokens.push(by_meaning::sure_choice(&near) as f64);
        logits.extend(near);
    }
    let (logits, limit) = result(&logits);
    for chips in [1, 8] {
        let mut s = Step::new(3);
        let x_at = s.array(F32, &[5, HIDDEN], x.clone());
        let picks_at = s.array(I32, &[3], picks.map(|p| p as f64).to_vec());
        let scale_at = s.array(F32, &[HIDDEN], scale.clone());
        let head_at = s.array(F32, &[VOCAB, HIDDEN], head.clone());
        let settings_at = s.array(U32, &[3, 7], settings.clone());
        let position_at = s.array(I64, &[3], vec![5.0, 6.0, 7.0]);
        let logits_at = s.array(F32, &[3, VOCAB], vec![0.0; 3 * VOCAB]);
        let token_at = s.array(I64, &[3], vec![0.0; 3]);
        let h = &mut s.hand;
        let (row, hidden, vocab) = (HIDDEN as i64, HIDDEN as u64, VOCAB as u64);
        let args = [
            h.picked(x_at, F32, row, picks_at, 5),
            h.shared(scale_at, F32, 0, row),
        ];
        let normed = h.node("coral/rms-norm", &[1, hidden, 1, 100_000, 1], &args, row);
        let args = [normed, h.shared(head_at, F32, 0, row * VOCAB as i64)];
        let scores = h.node("coral/matmul", &[1, vocab, hidden, 1], &args, VOCAB as i64);
        let args = [
            scores.clone(),
            h.row(settings_at, U32, 7),
            h.row(position_at, I64, 1),
        ];
        let token = h.node("coral/sample", &[vocab], &args, 1);
        *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
        h.store(logits_at, F32, VOCAB as i64, scores);
        h.store(token_at, I64, 1, token);
        s.left.push((logits_at, logits.clone(), limit));
        s.left.push((token_at, tokens.clone(), 0.0));
        s.cases("head", chips);
    }
}
