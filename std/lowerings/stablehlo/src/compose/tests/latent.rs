//! Latent attention over ranks, node by node as the contracts of the mesh have it: each rank norms
//! the latent, turns its queries and the key, stores both in its own pool and attends over that
//! pool. Every rank has numbers of its own, so one that read another's would show.
use super::super::view::{linear, sum, word};
use super::attention::{C, M, P};
use super::by_hand::{dim, plain, Hand, LIVE, PAGES, REQUESTS};
use super::own_rows::By;
use super::stores::split;
use super::{any_bits, bf16_bits, row};
use crate::cases::{write_case, OnChips};
use crate::emit::dense::tests::by_meaning::norm;
use crate::emit::latent::tests::one_head;
use crate::ir::Element::{Bf16, F32, I32, I64, U16};
use crate::ir::{Module, Operation};
use crate::tests::near::{
    exact, is_seen, limit, numbers_of, sum as near_sum, NearNumber, BF16, F32_, times as near_times,
};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

const RANKS: usize = 2;
/// Rows of the program, of which one is not live.
const ROWS: usize = 5;
const LIVE_ROWS: [(usize, usize); 4] = [(0, 3), (0, 4), (0, 5), (1, 2)];
/// A rank's heads; numbers of a query that stay and that turn; of a latent, of a value, and of a
/// position with its padding.
const HEADS: usize = 2;
const NOPE: usize = 3;
const ROPE: usize = 4;
const LATENT: usize = 6;
const VALUE: usize = 2;
const CELL: usize = 12;
const QUERY: usize = HEADS * (NOPE + ROPE);
const GAIN: (u64, u64) = (5, 4);
/// Which pages a request has, how many positions with the step's, and where its rows begin.
const TABLE: [usize; 3 * M] = [3, 1, 2, 0, 0, 0];
const LENS: [usize; 2] = [6, 3];
const STARTS: [usize; 3] = [0, 3, 4];

fn n(x: usize) -> u64 {
    x as u64
}

/// The run of `count` numbers from number `from` on, of each position that a row's request had up
/// to its own.
fn read(by: &By, (from, count): (usize, usize)) -> PortWire {
    let (c, m) = (C as i64, M as i64);
    let own = |of, more| word(of, WordKindWire::I32, more, &[(1, dim(3))]);
    let begun = vec![
        sum(0, &[(1, dim(0))], &[(-1, own(by.starts, 0))]),
        sum(-1, &[(-1, dim(0))], &[(1, own(by.starts, 1))]),
    ];
    let last = [(-1, own(by.starts, 1)), (1, own(by.lens, 0))];
    let mut guards = begun.clone();
    guards.push(sum(0, &[(1, dim(0)), (-1, dim(1))], &last));
    guards.extend(split(1, c, 4, 5));
    let bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(c * m, &[]),
        linear(count as i64, &[]),
        linear(0, &[(1, REQUESTS)]),
        linear(m, &[]),
        linear(c, &[]),
    ];
    let cell = 2 * CELL as i64;
    let page = word(by.table, WordKindWire::I32, 0, &[(m, dim(3)), (1, dim(4))]);
    let offset = sum(
        2 * from as i64,
        &[(cell, dim(5)), (2, dim(2))],
        &[(cell * c, page)],
    );
    PortWire {
        view: Hand::view(by.pool, Bf16, bounds, guards, offset),
        members: sum(1, &[(1, dim(0))], &last),
        zero: vec![],
        mirror: None,
        pin: Some(PinWire {
            guards: begun,
            count: linear(0, &[(1, REQUESTS)]),
        }),
    }
}

/// The same run at the slot of each row.
fn at_slots(by: &By, (from, count): (usize, usize)) -> ViewWire {
    let (c, cell) = (C as i64, 2 * CELL as i64);
    let own = word(by.slots, WordKindWire::I64, 0, &[(1, dim(0))]);
    let bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(1, &[]),
        linear(count as i64, &[]),
        linear(0, &[(1, PAGES)]),
        linear(c, &[]),
    ];
    let guards = vec![
        sum(0, &[], &[(1, own.clone())]),
        sum(0, &[(c, dim(3)), (1, dim(4))], &[(-1, own.clone())]),
        sum(0, &[(-c, dim(3)), (-1, dim(4))], &[(1, own)]),
    ];
    let place = [(cell * c, dim(3)), (cell, dim(4)), (2, dim(2))];
    let mut view = Hand::view(
        by.pool,
        Bf16,
        bounds,
        guards,
        plain(2 * from as i64, &place),
    );
    view.write_units.clone_from(&view.cells);
    view
}

/// Which parts a program has.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Parts {
    /// Norm, turns and store. The turned queries go out.
    In,
    /// The attention over a pool that has the step's rows; its queries are turned.
    Attend,
    /// Both in one program: the attention goes on with the rows that the program makes.
    Both,
}

/// What the ranks share.
#[derive(Clone, Copy)]
struct Shared {
    pos: BufferIxWire,
    by: By,
}

/// The pool's shape: its positions one by one, or in pairs.
fn pool_shape(pairs: bool) -> Vec<u64> {
    if pairs {
        vec![n(P), n(C / 2), 2, n(CELL)]
    } else {
        vec![n(P), n(C), n(CELL)]
    }
}

fn unit(parts: Parts, pairs: bool) -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let table = h.array(I32, &[3, n(M)]);
    let (lens, starts) = (h.array(I32, &[2]), h.array(I32, &[3]));
    let (slots, pos) = (h.array(I64, &[n(ROWS)]), h.array(I64, &[n(ROWS)]));
    let by = By {
        pool: BufferIxWire(0),
        table,
        lens,
        starts,
        slots,
    };
    let place = if parts == Parts::Attend {
        None
    } else {
        Some(h.row(pos, I64, 1))
    };
    let shared = Shared { pos, by };
    for rank in 0..RANKS {
        let first = h.arrays.arrays.len();
        a_rank(&mut h, parts, &shared, place.as_ref(), &pool_shape(pairs));
        for at in first..h.arrays.arrays.len() {
            h.on_chip(at, rank);
        }
    }
    if parts != Parts::Attend {
        ask_of_slots(&mut h, &by);
    }
    assert_eq!(shared.pos, pos);
    h
}

/// The turned queries of a row, and the latent and the key that it stores, out of its queries
/// `query`, its row `both`, the norm's weight, the frequencies and its place.
fn before_attention(
    h: &mut Hand,
    [query, both, weight, angles, place]: [&OperandWire; 5],
) -> (OperandWire, [OperandWire; 2]) {
    let slice = |h: &mut Hand, of: &OperandWire, words: [usize; 4]| {
        let len = (words[0] * words[3]) as i64;
        h.node("coral/slice", &words.map(n), std::slice::from_ref(of), len)
    };
    let first = slice(h, both, [1, LATENT + ROPE, 0, LATENT]);
    let words = [1, n(LATENT), 1, 100_000, 0];
    let args = [first, weight.clone()];
    let normed = h.node("coral/rms-norm", &words, &args, LATENT as i64);
    let turn = |h: &mut Hand, id: &str| {
        let args = [place.clone(), angles.clone()];
        h.node(id, &[1, n(ROPE / 2), 1], &args, (ROPE / 2) as i64)
    };
    let (cos, sin) = (turn(h, "coral/turn-cos"), turn(h, "coral/turn-sin"));
    let stays = slice(h, query, [HEADS, NOPE + ROPE, 0, NOPE]);
    let last = slice(h, query, [HEADS, NOPE + ROPE, NOPE, ROPE]);
    let words = [1, n(HEADS), n(ROPE), 0];
    let args = [last, cos.clone(), sin.clone()];
    let turned = h.node("coral/rotate-pairs", &words, &args, (HEADS * ROPE) as i64);
    let words = [n(HEADS), n(NOPE), n(ROPE)];
    let query = h.node("coral/concat", &words, &[stays, turned], QUERY as i64);
    let behind = slice(h, both, [1, LATENT + ROPE, LATENT, ROPE]);
    let words = [1, 1, n(ROPE), 0];
    let args = [behind, cos, sin];
    let key = h.node("coral/rotate-pairs", &words, &args, ROPE as i64);
    (query, [normed, key])
}

/// Where a position has its latent and its key.
const RUNS: [(usize, usize); 2] = [(0, LATENT), (LATENT, ROPE)];

/// The attention of turned queries over the pool of `by`, and over what the program itself stores
/// there where it is given.
fn attention(
    h: &mut Hand,
    by: &By,
    [query, weight]: [&OperandWire; 2],
    stored: Option<&[OperandWire; 2]>,
) -> OperandWire {
    let mut over = vec![];
    for (run, own) in RUNS.into_iter().zip(0..) {
        let mut port = read(by, run);
        let init = h.contract.inputs.len() as u64;
        over.push(match stored {
            None => OperandWire::Input(init),
            Some(stored) => {
                let old = by.before(3);
                port.view.guards[2] = sum(-1, &[(-1, dim(1))], &old);
                port.members = sum(0, &[], &old);
                let OperandWire::Body(body) = stored[own] else {
                    panic!("a node");
                };
                let count = by.count();
                OperandWire::Extended {
                    init,
                    body,
                    count,
                    own: OwnItemsWire::up_to_reader(),
                }
            }
        });
        h.contract.inputs.push(port);
    }
    let part = |h: &mut Hand, from: usize, count: usize| {
        let words = [HEADS, NOPE + ROPE, from, count].map(n);
        let of = std::slice::from_ref(query);
        h.node("coral/slice", &words, of, (HEADS * count) as i64)
    };
    let (stays, turned) = (part(h, 0, NOPE), part(h, NOPE, ROPE));
    let args = [vec![stays, turned, weight.clone()], over].concat();
    let [heads, nope, rope, latent, value] = [HEADS, NOPE, ROPE, LATENT, VALUE].map(n);
    let words = [1, heads, nope, rope, latent, value, GAIN.0, GAIN.1, 0];
    let id = "coral/mla-attend-latent";
    h.node(id, &words, &args, (HEADS * VALUE) as i64)
}

/// The store of each row's latent and key at its slot.
fn store_runs(h: &mut Hand, by: &By, stored: [OperandWire; 2]) {
    for (run, source) in RUNS.into_iter().zip(stored) {
        let view = at_slots(by, run);
        h.event().writes.push(view.clone());
        let own = word(by.slots, WordKindWire::I64, 0, &[(1, dim(0))]);
        h.contract.outputs.push(OutputWire {
            view,
            source,
            live: vec![sum(0, &[], &[(1, own)])],
            pin: None,
        });
    }
}

/// What a store asks of its slots: a row past the live ones has none, each of a live row is a place
/// of the live pages, and those of [`By::facts`].
fn ask_of_slots(h: &mut Hand, by: &By) {
    let past = word(by.slots, WordKindWire::I64, 0, &[(1, dim(0)), (1, LIVE)]);
    h.event().int_pre.push(AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(ROWS as i64, &[(-1, LIVE)])],
        guards: vec![],
        conclusion: sum(-1, &[], &[(-1, past)]),
    });
    let own = word(by.slots, WordKindWire::I64, 0, &[(1, dim(0))]);
    h.event().int_pre.push(AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(0, &[(1, LIVE)])],
        guards: vec![sum(0, &[], &[(1, own.clone())])],
        conclusion: sum(-1, &[(C as i64, PAGES)], &[(-1, own)]),
    });
    h.event().int_pre.extend(by.facts());
}

/// One rank's arrays and nodes.
fn a_rank(h: &mut Hand, parts: Parts, shared: &Shared, place: Option<&OperandWire>, pool: &[u64]) {
    let q = h.array(Bf16, &[n(ROWS), n(QUERY)]);
    let mut by = shared.by;
    let (query, stored) = match place {
        None => {
            by.pool = h.array(U16, pool);
            (h.row(q, Bf16, QUERY as i64), None)
        }
        Some(place) => {
            let kv = h.array(Bf16, &[n(ROWS), n(LATENT + ROPE)]);
            let (w, freq) = (h.array(Bf16, &[n(LATENT)]), h.array(F32, &[n(ROPE / 2)]));
            by.pool = h.array(U16, pool);
            let query = h.row(q, Bf16, QUERY as i64);
            let both = h.row(kv, Bf16, (LATENT + ROPE) as i64);
            let weight = h.shared(w, Bf16, 0, LATENT as i64);
            let angles = h.shared(freq, F32, 0, (ROPE / 2) as i64);
            let (query, stored) = before_attention(h, [&query, &both, &weight, &angles, place]);
            (query, Some(stored))
        }
    };
    if parts == Parts::In {
        let out = h.array(Bf16, &[n(ROWS), n(QUERY)]);
        h.store(out, Bf16, QUERY as i64, query);
    } else {
        let weight = h.array(Bf16, &[n(HEADS * (NOPE + VALUE)), n(LATENT)]);
        let out = h.array(Bf16, &[n(ROWS), n(HEADS * VALUE)]);
        let numbers = HEADS * (NOPE + VALUE) * LATENT;
        let weight = h.shared(weight, Bf16, 0, numbers as i64);
        let made = attention(h, &by, [&query, &weight], stored.as_ref());
        h.store(out, Bf16, (HEADS * VALUE) as i64, made);
    }
    if let Some(stored) = stored {
        store_runs(h, &by, stored);
    }
}

/// Numbers of the row that goes on.
const OUT: usize = 4;

/// **Every whole value is one node, and the pool is one, dealt to the chips**: page `p` lies on
/// chip `p / 2`. All weights but the last lie whole on every chip. The attention's value is every
/// chip's, each multiplies the whole of it by its own rows of the output's weight, and the chips'
/// numbers stand one behind the other.
fn dealt() -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let table = h.array(I32, &[3, n(M)]);
    let (lens, starts) = (h.array(I32, &[2]), h.array(I32, &[3]));
    let (slots, pos) = (h.array(I64, &[n(ROWS)]), h.array(I64, &[n(ROWS)]));
    let q = h.array(Bf16, &[n(ROWS), n(QUERY)]);
    let kv = h.array(Bf16, &[n(ROWS), n(LATENT + ROPE)]);
    let (w, freq) = (h.array(Bf16, &[n(LATENT)]), h.array(F32, &[n(ROPE / 2)]));
    let weight = h.array(Bf16, &[n(HEADS * (NOPE + VALUE)), n(LATENT)]);
    // One buffer of the plan with an array a chip.
    let shape = [n(P / RANKS), n(C / 2), 2, n(CELL)];
    let pool = h.array(U16, &shape);
    let first = h.arrays.arrays.len() - 1;
    let bytes = 2 * shape.iter().product::<u64>();
    for chip in 1..RANKS {
        let mut part = h.arrays.arrays[first].clone();
        part.offset = chip as u64 * bytes;
        h.arrays.arrays.push(part);
        h.launch().args.push(ArgWire::Ptr {
            buffer: pool,
            offset: plain(chip as i64 * bytes as i64, &[]),
        });
    }
    for chip in 0..RANKS {
        h.on_chip(first + chip, chip);
    }
    let by = By {
        pool,
        table,
        lens,
        starts,
        slots,
    };
    let query = h.row(q, Bf16, QUERY as i64);
    let both = h.row(kv, Bf16, (LATENT + ROPE) as i64);
    let place = h.row(pos, I64, 1);
    let norm = h.shared(w, Bf16, 0, LATENT as i64);
    let angles = h.shared(freq, F32, 0, (ROPE / 2) as i64);
    let numbers = HEADS * (NOPE + VALUE) * LATENT;
    let weight = h.shared(weight, Bf16, 0, numbers as i64);
    let (query, stored) = before_attention(&mut h, [&query, &both, &norm, &angles, &place]);
    let made = attention(&mut h, &by, [&query, &weight], Some(&stored));
    let (whole, own) = (HEADS * VALUE, OUT / RANKS);
    let mut parts = vec![];
    let mut out = vec![];
    for chip in 0..RANKS {
        let back = h.array(Bf16, &[n(own), n(whole)]);
        out.push(h.array(Bf16, &[n(ROWS), n(OUT)]));
        for b in [back, out[chip]] {
            let at = h.arrays.arrays.iter().position(|a| a.buffer == b);
            h.on_chip(at.expect("its array"), chip);
        }
        let back = h.shared(back, Bf16, 0, (own * whole) as i64);
        let words = [1, n(own), n(whole), 0];
        parts.push(h.node("coral/matmul", &words, &[made.clone(), back], own as i64));
    }
    let y = h.node("coral/concat", &[1, n(own), n(own)], &parts, OUT as i64);
    for out in out {
        h.store(out, Bf16, OUT as i64, y.clone());
    }
    store_runs(&mut h, &by, stored);
    ask_of_slots(&mut h, &by);
    h
}

/// The place in the pool of position `j` of request `r`.
fn place(r: usize, j: usize) -> usize {
    TABLE[r * M + j / C] * C + j % C
}

/// The frequencies, f32: the turn of the second pair is far from that of the first.
const FREQUENCIES: [f64; ROPE / 2] = [1.0, 0.375];

/// The numbers of one rank.
struct Rank {
    q: Vec<f64>,
    kv: Vec<f64>,
    norm: Vec<f64>,
    weight: Vec<f64>,
    /// The pool before the step, its bits.
    before: Vec<f64>,
}

/// Sixty-fourths below 2 on both sides of 0, others for each `seed`.
fn some(count: usize, seed: usize) -> Vec<f64> {
    let one = |i: usize| {
        let h = ((i * 31 + seed * 977 + 7) as u32).wrapping_mul(2_654_435_761) >> 16;
        f64::from(h % 251) / 64.0 - 125.0 / 64.0
    };
    (0..count).map(one).collect()
}

/// Request 0 had 3 positions and request 1 had 2. Everything else, all padding too, is any bits, a
/// NaN every fourth.
fn had() -> Vec<usize> {
    let of = |(r, count): (usize, usize)| (0..count).map(move |j| place(r, j));
    [(0, 3), (1, 2)].into_iter().flat_map(of).collect()
}

impl Rank {
    fn of(rank: usize) -> Rank {
        let seed = 10 * rank;
        let mut before = any_bits(P * C * CELL);
        let held = bf16_bits(&some(P * C * CELL, seed + 5));
        for at in had() {
            let run = at * CELL..at * CELL + LATENT + ROPE;
            before[run.clone()].copy_from_slice(&held[run]);
        }
        let small = |x: Vec<f64>| x.iter().map(|v| v / 4.0).collect();
        Rank {
            q: small(some(ROWS * QUERY, seed + 1)),
            kv: some(ROWS * (LATENT + ROPE), seed + 2),
            norm: some(LATENT, seed + 3),
            weight: small(some(HEADS * (NOPE + VALUE) * LATENT, seed + 4)),
            before,
        }
    }

    /// Each pair of `x` turned by the angles of the row at position `at`, in f32.
    fn turned(x: &[f64], at: usize) -> Vec<NearNumber> {
        let one = |i: usize| {
            let angle = at as f64 * FREQUENCIES[i % ROPE / 2];
            // `turn.rs`: at most four steps of f32.
            let near = |v: f64| NearNumber { v, off: 4.0 * F32_ };
            let (cos, sin) = (near(angle.cos()), near(angle.sin()));
            let other = if i.is_multiple_of(2) {
                -x[i + 1]
            } else {
                x[i - 1]
            };
            let both = [exact(&[x[i]])[0].times(cos), exact(&[other])[0].times(sin)];
            near_sum(&both, &[(2, F32_)])
        };
        (0..x.len()).map(one).collect()
    }

    /// Row `t`'s latent and key as it stores them, bits: a NaN where two numbers that the program
    /// may have before the rounding are rounded to different ones.
    fn bits_of(&self, t: usize) -> [Vec<f64>; 2] {
        let own = row(&self.kv, LATENT + ROPE, t);
        let rounded = |x: Vec<NearNumber>| -> Vec<f64> {
            let one = |x: &NearNumber| {
                let ends = [x.v - x.off, x.v + x.off].map(rounded_bits);
                if ends[0] == ends[1] {
                    ends[0]
                } else {
                    f64::NAN
                }
            };
            x.iter().map(one).collect()
        };
        [
            rounded(norm(&exact(&own[..LATENT]), &self.norm)),
            rounded(Rank::turned(&own[LATENT..], LIVE_ROWS[t].1)),
        ]
    }

    /// The same as numbers. They go through the pool's integers, so they are rounded whatever a
    /// compiler does with the roundings of floats; one whose bits are not known is off by that
    /// rounding.
    fn stored(&self, t: usize) -> [Vec<NearNumber>; 2] {
        let own = row(&self.kv, LATENT + ROPE, t);
        let made = [
            norm(&exact(&own[..LATENT]), &self.norm),
            Rank::turned(&own[LATENT..], LIVE_ROWS[t].1),
        ];
        let [latent, key] = self.bits_of(t);
        let known = |(bits, made): (&f64, NearNumber)| match number_of(bits) {
            _ if bits.is_nan() => made.rounded(BF16),
            v => NearNumber { v, off: 0.0 },
        };
        let [normed, turned] = made;
        [
            latent.iter().zip(normed).map(known).collect(),
            key.iter().zip(turned).map(known).collect(),
        ]
    }

    /// Row `t`'s query of head `h`: what stays, and what is turned.
    fn query(&self, t: usize, h: usize) -> [Vec<NearNumber>; 2] {
        let own = row(&self.q, NOPE + ROPE, t * HEADS + h);
        [
            exact(&own[..NOPE]),
            Rank::turned(&own[NOPE..], LIVE_ROWS[t].1)
                .into_iter()
                .map(|x| x.rounded(BF16))
                .collect(),
        ]
    }

    /// The turned queries of all live rows.
    fn queries(&self) -> Vec<NearNumber> {
        let of = |t: usize| (0..HEADS).flat_map(move |h| self.query(t, h).concat());
        (0..LIVE_ROWS.len()).flat_map(of).collect()
    }

    /// What the live rows get.
    fn attended(&self) -> Vec<NearNumber> {
        let mut out = vec![];
        for (t, (r, last)) in LIVE_ROWS.into_iter().enumerate() {
            let begins = LIVE_ROWS[STARTS[r]].1;
            // A position from before the step has numbers that bf16 has.
            let position = |j: usize| -> [Vec<NearNumber>; 2] {
                if j >= begins {
                    return self.stored(STARTS[r] + j - begins);
                }
                let bits = &self.before[place(r, j) * CELL..][..LATENT + ROPE];
                let own: Vec<f64> = bits.iter().map(number_of).collect();
                [exact(&own[..LATENT]), exact(&own[LATENT..])]
            };
            let (latents, keys): (Vec<_>, Vec<_>) = (0..=last).map(|j| position(j).into()).unzip();
            let wide = (NOPE + VALUE) * LATENT;
            for h in 0..HEADS {
                let of_head = &self.weight[h * wide..][..wide];
                let made = one_head(&self.query(t, h), of_head, GAIN, &latents, &keys);
                out.extend(made.into_iter().map(|x| x.rounded(BF16)));
            }
        }
        out
    }

    /// The pool behind the step, as bits.
    fn after(&self) -> Vec<f64> {
        let mut after = self.before.clone();
        for (t, (r, j)) in LIVE_ROWS.into_iter().enumerate() {
            let at = place(r, j) * CELL;
            after[at..at + LATENT + ROPE].copy_from_slice(&self.bits_of(t).concat());
        }
        after
    }
}

/// The bf16 number of these bits.
fn number_of(bits: &f64) -> f64 {
    f64::from(f32::from_bits((*bits as u32) << 16))
}

/// The bits of the bf16 number next to `x`, of two as near the even one.
fn rounded_bits(x: f64) -> f64 {
    let bits = (x as f32).to_bits();
    let up = bits & 0xFFFF > 0x8000 || bits & 0x1_FFFF == 0x1_8000;
    f64::from((bits >> 16) + u32::from(up))
}

/// The rows' numbers with those of the row that is not live, which nobody asks for.
fn and_a_dead_row(mut x: Vec<f64>) -> Vec<f64> {
    let wide = x.len() / LIVE_ROWS.len();
    x.resize(ROWS * wide, f64::NAN);
    x
}

fn words(x: &[usize]) -> Vec<f64> {
    x.iter().map(|v| *v as f64).collect()
}

/// Each row's slot and position; the dead row has no slot.
fn slots_and_positions() -> [Vec<f64>; 2] {
    let mut slots: Vec<f64> = (LIVE_ROWS.iter())
        .map(|(r, j)| place(*r, *j) as f64)
        .collect();
    slots.push(-1.0);
    let mut positions: Vec<f64> = LIVE_ROWS.iter().map(|(_, j)| *j as f64).collect();
    positions.push(0.0);
    [slots, positions]
}

/// The program of `parts` with its case: the inputs that every chip has, then each rank's.
fn on_the_ranks(parts: Parts, pairs: bool) -> Module {
    let made = unit(parts, pairs).on(n(RANKS));
    made.unwrap_or_else(|why| panic!("{parts:?}: {why:?}"))
}

fn check(
    name: &str,
    module: &Module,
    of_all: &[Vec<f64>],
    own: &[OnChips],
    out: &[OnChips],
    limit: f64,
) {
    let all = of_all.iter().map(|x| vec![x.clone(); RANKS]);
    let given: Vec<OnChips> = all.chain(own.iter().cloned()).collect();
    write_case(name, module, &given, out, limit);
}

fn of_each(ranks: &[Rank], of: impl Fn(&Rank) -> Vec<f64>) -> OnChips {
    ranks.iter().map(of).collect()
}

fn most_off(ranks: &[Rank], of: impl Fn(&Rank) -> Vec<NearNumber>) -> f64 {
    ranks.iter().map(|r| limit(&of(r))).fold(0.0, f64::max)
}

#[test]
fn each_rank_turns_its_queries_and_stores_in_its_own_pool() {
    let ranks: Vec<Rank> = (0..RANKS).map(Rank::of).collect();
    for pairs in [false, true] {
        let module = on_the_ranks(Parts::In, pairs);
        let [slots, positions] = slots_and_positions();
        let own = [
            of_each(&ranks, |r| r.q.clone()),
            of_each(&ranks, |r| r.kv.clone()),
            of_each(&ranks, |r| r.norm.clone()),
            of_each(&ranks, |_| FREQUENCIES.to_vec()),
            of_each(&ranks, |r| r.before.clone()),
        ];
        let pools = of_each(&ranks, Rank::after);
        // Most of what the four live rows store is sure to the last bit.
        let unknown = |x: &Vec<f64>| x.iter().filter(|v| v.is_nan()).count();
        assert!(pools.iter().all(|x| unknown(x) * 10 < 4 * (LATENT + ROPE)));
        let queries = of_each(&ranks, |r| and_a_dead_row(numbers_of(&r.queries())));
        let limit = most_off(&ranks, Rank::queries);
        let name = format!("unit-latent-in-{}", if pairs { "pairs" } else { "rows" });
        check(
            &name,
            &module,
            &[slots, positions],
            &own,
            &[pools, queries],
            limit,
        );
    }
}

/// The attention by itself, over a pool that has the step's rows: it is given queries that are
/// turned already, and what it is given are numbers that bf16 has.
#[test]
fn each_rank_attends_over_its_own_latents() {
    let mut ranks: Vec<Rank> = (0..RANKS).map(Rank::of).collect();
    for (at, rank) in ranks.iter_mut().enumerate() {
        let held = bf16_bits(&some(P * C * CELL, 10 * at + 6));
        for (r, j) in LIVE_ROWS {
            let run = place(r, j) * CELL..place(r, j) * CELL + LATENT + ROPE;
            rank.before[run.clone()].copy_from_slice(&held[run]);
        }
    }
    let attended = |rank: &Rank| -> Vec<NearNumber> {
        let mut out = vec![];
        for (t, (r, last)) in LIVE_ROWS.into_iter().enumerate() {
            let run = |from: usize, count: usize| -> Vec<Vec<NearNumber>> {
                let one = |j| -> Vec<f64> {
                    let bits = &rank.before[place(r, j) * CELL + from..][..count];
                    bits.iter().map(number_of).collect()
                };
                (0..=last).map(|j| exact(&one(j))).collect()
            };
            let (latents, keys) = (run(0, LATENT), run(LATENT, ROPE));
            let wide = (NOPE + VALUE) * LATENT;
            for h in 0..HEADS {
                let q = row(&rank.q, NOPE + ROPE, t * HEADS + h);
                let asks = [exact(&q[..NOPE]), exact(&q[NOPE..])];
                let of_head = &rank.weight[h * wide..][..wide];
                let made = one_head(&asks, of_head, GAIN, &latents, &keys);
                out.extend(made.into_iter().map(|x| x.rounded(BF16)));
            }
        }
        out
    };
    let module = on_the_ranks(Parts::Attend, true);
    let own = [
        of_each(&ranks, |r| r.q.clone()),
        of_each(&ranks, |r| r.before.clone()),
        of_each(&ranks, |r| r.weight.clone()),
    ];
    let out = of_each(&ranks, |r| and_a_dead_row(numbers_of(&attended(r))));
    let tables = [words(&TABLE), words(&LENS), words(&STARTS)];
    let limit = most_off(&ranks, attended);
    check("unit-latent-attend", &module, &tables, &own, &[out], limit);
}

/// Store and attention in one program: a row sees the latents that the program itself makes for the
/// rows before it, as they stand in the pool.
#[test]
fn a_step_attends_over_the_latents_that_it_makes() {
    let ranks: Vec<Rank> = (0..RANKS).map(Rank::of).collect();
    let module = on_the_ranks(Parts::Both, true);
    let stores = module
        .steps
        .iter()
        .filter(|s| s.op == Operation::PutRowsAllDiffer)
        .count();
    assert_eq!(stores, 1, "the pool is stored once");
    let [slots, positions] = slots_and_positions();
    let of_all = [
        words(&TABLE),
        words(&LENS),
        words(&STARTS),
        slots,
        positions,
    ];
    let own = [
        of_each(&ranks, |r| r.q.clone()),
        of_each(&ranks, |r| r.kv.clone()),
        of_each(&ranks, |r| r.norm.clone()),
        of_each(&ranks, |_| FREQUENCIES.to_vec()),
        of_each(&ranks, |r| r.before.clone()),
        of_each(&ranks, |r| r.weight.clone()),
    ];
    let pools = of_each(&ranks, Rank::after);
    let out = of_each(&ranks, |r| and_a_dead_row(numbers_of(&r.attended())));
    let limit = most_off(&ranks, Rank::attended);
    // The other rank's answers are far past the limit.
    is_seen("ranks", &ranks[0].attended(), &ranks[1].attended());
    check(
        "unit-latent-both",
        &module,
        &of_all,
        &own,
        &[pools, out],
        limit,
    );
}

/// The numbers that a program may have in place of `x`, which is put together from the chips'
/// parts: two exponentials of f32 more and a few sums and products, all under 64 steps of f32.
fn from_parts(x: NearNumber) -> NearNumber {
    x.rounded(64.0 * F32_)
}

/// The step over a pool that is dealt to the chips: the same rows as over a whole pool, each chip's
/// numbers of the output product behind the others', and each chip's part of the pool with the rows
/// whose page it has.
#[test]
fn a_step_attends_over_a_pool_that_is_dealt_to_the_chips() {
    let rank = Rank::of(0);
    let module = dealt().on(n(RANKS)).expect("one text");
    let of_a_chip = OUT / RANKS * HEADS * VALUE;
    let back: Vec<Vec<f64>> = (0..RANKS).map(|k| some(of_a_chip, 70 + k)).collect();
    let attended: Vec<NearNumber> = rank.attended().into_iter().map(from_parts).collect();
    let row_of = |x: &[NearNumber]| -> Vec<NearNumber> {
        let made = back.iter().flat_map(|own| near_times(&exact(own), x));
        made.map(|x| x.rounded(BF16)).collect()
    };
    let rows = attended.chunks(HEADS * VALUE).map(row_of);
    let out: Vec<NearNumber> = rows.flatten().collect();
    let [slots, positions] = slots_and_positions();
    let of_all = [
        words(&TABLE),
        words(&LENS),
        words(&STARTS),
        slots,
        positions,
        rank.q.clone(),
        rank.kv.clone(),
        rank.norm.clone(),
        FREQUENCIES.to_vec(),
        rank.weight.clone(),
    ];
    let parts_of = |pool: Vec<f64>| -> OnChips {
        let each = pool.len() / RANKS;
        pool.chunks(each).map(<[f64]>::to_vec).collect()
    };
    let own = [parts_of(rank.before.clone()), back];
    let left = and_a_dead_row(numbers_of(&out));
    let left = [parts_of(rank.after()), vec![left; RANKS]];
    check(
        "unit-latent-dealt",
        &module,
        &of_all,
        &own,
        &left,
        limit(&out),
    );
}

/// Why a unit is refused in which `change` was made for every rank, whose number it is given: what
/// one rank alone does otherwise is refused as that. Its pool lies in pairs, as the served one: a
/// pool of whole lines is read as rows that are kept, which have words of their own.
fn refused(parts: Parts, change: impl Fn(&mut Hand, usize)) -> &'static str {
    let mut h = unit(parts, true);
    for rank in 0..RANKS {
        change(&mut h, rank);
    }
    match h.on(n(RANKS)) {
        Err(EmitError::View { why, .. } | EmitError::Unit { why, .. }) => why,
        other => panic!("{other:?}"),
    }
}

/// Another run of a position than the contract's: a gap between the latent and the key, a key that
/// goes on into the padding or into the next position, half a number, and the two exchanged.
#[test]
fn another_run_of_a_position_is_refused() {
    // A rank's outputs are its turned queries, its latents and its keys.
    let (each, latent, key) = (3, 1, 2);
    let moved = |by: i64, more: i64| {
        refused(Parts::In, |h, rank| {
            let view = &mut h.contract.outputs[each * rank + key].view;
            view.cells[0].offset.linear.constant += by;
            view.bounds[2].constant += more;
            view.write_units.clone_from(&view.cells);
            let view = view.clone();
            h.event().writes.push(view);
        })
    };
    for (by, more, why) in [
        (2, 0, "right behind it, its turned key"),
        (0, 1, "right behind it, its turned key"),
        (0, 3, "into the next position"),
        (1, 0, "no run of numbers"),
    ] {
        let said = moved(by, more);
        assert!(said.contains(why), "{by} {more}: {said}");
    }
    let said = refused(Parts::In, |h, rank| {
        let at = [latent, key].map(|o| each * rank + o);
        let sources = at.map(|o| h.contract.outputs[o].source.clone());
        for (o, source) in at.into_iter().rev().zip(sources) {
            h.contract.outputs[o].source = source;
        }
    });
    assert!(said.contains("right behind it, its turned key"), "{said}");
}

/// An attention whose operands are not the latents and then the keys of one pool.
#[test]
fn an_attention_over_other_runs_is_refused() {
    // A rank's ports are its queries, its weight, its latents and its keys.
    let (each, latents, keys) = (4, 2, 3);
    let other = "the latents and turned keys";
    let said = refused(Parts::Attend, |h, rank| {
        let at = each * rank;
        h.contract.inputs.swap(at + latents, at + keys);
    });
    assert!(said.contains(other), "{said}");
    let said = refused(Parts::Attend, |h, rank| {
        let view = &mut h.contract.inputs[each * rank + keys].view;
        view.cells[0].offset.linear.constant += 2;
    });
    assert!(said.contains(other), "{said}");
    // A row that sees one position more is no view that this reads.
    let said = refused(Parts::Attend, |h, rank| {
        let view = &mut h.contract.inputs[each * rank + latents].view;
        view.guards[2].linear.constant += 1;
    });
    assert!(said.contains("no view of a request's positions"), "{said}");
}

/// A rank that does otherwise than the others is refused as that.
#[test]
fn ranks_that_do_not_do_the_same_are_refused() {
    let said = refused(Parts::Attend, |h, rank| {
        if rank == 0 {
            h.contract.inputs[3].view.cells[0].offset.linear.constant += 2;
        }
    });
    assert!(said.contains("do not all do the same"), "{said}");
}
