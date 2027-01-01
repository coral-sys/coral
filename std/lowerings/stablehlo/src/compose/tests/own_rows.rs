//! An attention in the unit that makes the rows it attends to: the keys and values of a step go
//! into the pool, and its queries attend over what the pool had before and these rows.
use super::super::view::{linear, sum, word};
use super::attention::{attended, port, C, D, G, H, M, P};
use super::by_hand::{dim, Hand, LIVE, REQUESTS};
use super::stores::{promises, store_pairs, Order};
use super::{bf16_bits, case, numbers, row};
use crate::cases::{write_case, OnChips};
use crate::ir::Element::{Bf16, I32, I64, U16};
use crate::ir::Module;
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

const ROWS: usize = 4;
/// Numbers of a key row.
pub(super) const KV: usize = G * D;
/// How far a row may be off: the values are at most 9 / 4, the weights sum to 1 and each is rounded
/// to bf16, by `2^-8` of its size, and then the result, compared with the larger of 1 and its size.
/// What the first rounding moved is rounded too, and the sums of 3 products and 6 positions are in
/// f32: together less than `2^-14`.
const LIMIT: f64 = (9.0 / 4.0 + 1.0) / 256.0 + 1.0 / 16_384.0;
/// Where a step has its pool and by which tables it reads and stores.
#[derive(Clone, Copy)]
pub(super) struct By {
    pub pool: BufferIxWire,
    pub table: BufferIxWire,
    pub lens: BufferIxWire,
    pub starts: BufferIxWire,
    pub slots: BufferIxWire,
}

/// The buffers of [`step`].
pub(super) const BY: By = By {
    pool: BufferIxWire(3),
    table: BufferIxWire(4),
    lens: BufferIxWire(5),
    starts: BufferIxWire(6),
    slots: BufferIxWire(7),
};
/// How many buffers a step brings.
const EACH: usize = 9;

pub(super) fn of_request(table: BufferIxWire, more: i64, request: u64) -> WordWire {
    word(table, WordKindWire::I32, more, &[(1, dim(request))])
}

impl By {
    pub(super) fn tables(&self) -> [BufferIxWire; 3] {
        [self.table, self.lens, self.starts]
    }

    /// `lens[r] - starts[r + 1] + starts[r]`: how many positions request `r` had before the step.
    pub(super) fn before(&self, request: u64) -> [(i64, WordWire); 3] {
        [
            (1, of_request(self.lens, 0, request)),
            (-1, of_request(self.starts, 1, request)),
            (1, of_request(self.starts, 0, request)),
        ]
    }

    /// The port over the positions from before the step.
    pub(super) fn old(&self, half: i64) -> PortWire {
        self.old_of(half, [G, D])
    }

    /// The same over a pool of so many key heads of so many numbers.
    pub(super) fn old_of(&self, half: i64, heads: [usize; 2]) -> PortWire {
        let mut old = port(self.pool, self.tables(), heads, half, false);
        old.view.guards[2] = sum(-1, &[(-1, dim(1))], &self.before(3));
        old.members = sum(0, &[], &self.before(3));
        old
    }

    /// The row's own position and one more.
    pub(super) fn count(&self) -> AffineWire {
        let last = [
            (1, of_request(self.lens, 0, 3)),
            (-1, of_request(self.starts, 1, 3)),
        ];
        sum(1, &[(1, dim(0))], &last)
    }

    /// What the store's contract says of its slots, as `slots_of` of the kernel parts writes it: a
    /// row's slot is the place of its position, from below and from above; no two are one; none was
    /// there before.
    pub(super) fn facts(&self) -> [AssertWire; 4] {
        let (c, m) = (C as i64, M as i64);
        let slot = word(self.slots, WordKindWire::I64, 0, &[(1, dim(0))]);
        let there = sum(0, &[], &[(1, slot.clone())]);
        let last = |sign: i64| {
            [
                (sign, of_request(self.lens, 0, 1)),
                (-sign, of_request(self.starts, 1, 1)),
            ]
        };
        let guards = vec![
            sum(0, &[(1, dim(0))], &[(-1, of_request(self.starts, 0, 1))]),
            sum(-1, &[(-1, dim(0))], &[(1, of_request(self.starts, 1, 1))]),
            sum(0, &[(c, dim(2)), (1, dim(3)), (-1, dim(0))], &last(-1)),
            sum(0, &[(1, dim(0)), (-c, dim(2)), (-1, dim(3))], &last(1)),
        ];
        let page = |r: u64, p: u64| {
            let at = [(m, dim(r)), (1, dim(p))];
            word(self.table, WordKindWire::I32, 0, &at)
        };
        let at_its_place = |sign: i64| AssertWire::AllHold {
            rank: 4,
            bounds: vec![
                linear(0, &[(1, LIVE)]),
                linear(0, &[(1, REQUESTS)]),
                linear(m, &[]),
                linear(c, &[]),
            ],
            guards: guards.clone(),
            conclusion: sum(
                0,
                &[(-sign, dim(3))],
                &[(sign, slot.clone()), (-sign * c, page(1, 2))],
            ),
        };
        let family = FamilyWire {
            rank: 1,
            bounds: vec![linear(0, &[(1, LIVE)])],
            guards: vec![there.clone()],
            value: there.clone(),
        };
        [
            at_its_place(1),
            at_its_place(-1),
            AssertWire::Distinct {
                rank: 1,
                bounds: family.bounds.clone(),
                guards: family.guards.clone(),
                value: there,
            },
            AssertWire::Apart {
                left: family,
                right: FamilyWire {
                    rank: 3,
                    bounds: vec![linear(0, &[(1, REQUESTS)]), linear(m, &[]), linear(c, &[])],
                    guards: vec![sum(-1, &[(-c, dim(1)), (-1, dim(2))], &self.before(0))],
                    value: sum(0, &[(1, dim(2))], &[(c, page(0, 1))]),
                },
            },
        ]
    }
}

/// The three tables of a step.
fn tables(h: &mut Hand) -> [BufferIxWire; 3] {
    [
        h.array(I32, &[3, M as u64]),
        h.array(I32, &[2]),
        h.array(I32, &[3]),
    ]
}

/// An attention over what `by` had before the step and nodes `own` of the body.
fn attend(h: &mut Hand, query: OperandWire, by: &By, own: [u64; 2]) -> OperandWire {
    let mut args = vec![query];
    for (half, body) in (0..).zip(own) {
        h.contract.inputs.push(by.old(half));
        args.push(OperandWire::Extended {
            init: h.contract.inputs.len() as u64 - 1,
            body,
            count: by.count(),
            own: OwnItemsWire::up_to_reader(),
        });
    }
    let words = [1, H as u64, G as u64, D as u64, 0, 0, 0, 0];
    h.node("coral/attention", &words, &args, (H * D) as i64)
}

/// A step of 4 rows and up to 2 requests: twice each key row and each value row are stored,
/// and the queries attend over them too. It brings its own tables, or takes those of `shared`.
fn add_step(h: &mut Hand, shared: Option<By>) -> By {
    let size = |n: usize| n as u64;
    let q = h.array(Bf16, &[size(ROWS), size(H * D)]);
    let k = h.array(U16, &[size(ROWS), size(KV)]);
    let v = h.array(U16, &[size(ROWS), size(KV)]);
    let pool = h.array(U16, &[size(P), size(C), 2, size(G), size(D)]);
    let [table, lens, starts] = tables(h);
    let slots = h.array(I64, &[size(ROWS)]);
    let own = By {
        pool,
        table,
        lens,
        starts,
        slots,
    };
    let by = shared.map_or(own, |s| By { pool, ..s });
    let out = h.array(Bf16, &[size(ROWS), size(H * D)]);
    let query = h.row(q, Bf16, (H * D) as i64);
    let (key, value) = (h.row(k, Bf16, KV as i64), h.row(v, Bf16, KV as i64));
    let wide = size(KV);
    let key = h.node("coral/add", &[wide, 2, 0], &[key.clone(), key], KV as i64);
    let value = h.node(
        "coral/add",
        &[wide, 2, 0],
        &[value.clone(), value],
        KV as i64,
    );
    let (OperandWire::Body(k), OperandWire::Body(v)) = (&key, &value) else {
        panic!("two nodes");
    };
    let made = attend(h, query, &by, [*k, *v]);
    h.store(out, Bf16, (H * D) as i64, made);
    store_pairs(h, pool, by.slots, [key, value], Order::Runs);
    by
}

fn step() -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let by = add_step(&mut h, None);
    assert_eq!((by.pool, by.tables()), (BY.pool, BY.tables()));
    assert_eq!(by.slots, BY.slots);
    h.event().int_pre.extend(BY.facts());
    h
}

/// The numbers of a step, others for each `seed`: the queries, keys, values and the pool that it is
/// given, its tables and slots, and the pool and the rows that it leaves.
struct Numbers {
    given: [Vec<f64>; 4],
    tables: [Vec<f64>; 4],
    kept: Vec<f64>,
    out: Vec<f64>,
}

/// Request 0 had 3 positions and has rows 0 to 2 of the step, over a page's border; request 1 had 2
/// and has row 3. Every place that no request had is a NaN before the step: a row that read the
/// pool as it was would give one.
fn numbers_of(seed: usize) -> Numbers {
    let eighths = |x: Vec<f64>| x.iter().map(|v| v / 8.0).collect::<Vec<f64>>();
    let q = eighths(numbers(ROWS * H * D, 16 + seed));
    let (k, v) = (
        eighths(numbers(ROWS * KV, 21 + seed)),
        eighths(numbers(ROWS * KV, 22 + seed)),
    );
    let (table, lens, starts) = ([3, 1, 2, 0, 0, 0], [6, 3], [0, 3, 4]);
    let rows = [(0, 3), (0, 4), (0, 5), (1, 2)];
    let place = |r: usize, j: usize| table[r * M + j / C] * C + j % C;
    let slots: Vec<usize> = rows.iter().map(|(r, j)| place(*r, *j)).collect();
    let had: Vec<usize> = (0..3)
        .map(|j| place(0, j))
        .chain((0..2).map(|j| place(1, j)))
        .collect();
    let a_place = 2 * KV;
    let mut before = eighths(numbers(P * C * a_place, 17 + seed));
    for (i, x) in before.iter_mut().enumerate() {
        if !had.contains(&(i / a_place)) {
            *x = f64::NAN;
        }
    }
    let mut after = before.clone();
    for (t, slot) in slots.iter().enumerate() {
        for e in 0..KV {
            after[slot * a_place + e] = row(&k, KV, t)[e] * 2.0;
            after[slot * a_place + KV + e] = row(&v, KV, t)[e] * 2.0;
        }
    }
    let of = |(t, (r, last)): (usize, (usize, usize))| {
        attended(row(&q, H * D, t), &after, &table[r * M..(r + 1) * M], last)
    };
    let out: Vec<f64> = rows.into_iter().enumerate().flat_map(of).collect();
    let words = |x: &[usize]| x.iter().map(|v| *v as f64).collect::<Vec<f64>>();
    Numbers {
        given: [q, bf16_bits(&k), bf16_bits(&v), bf16_bits(&before)],
        tables: [words(&table), words(&lens), words(&starts), words(&slots)],
        kept: bf16_bits(&after),
        out,
    }
}

fn not(x: &[f64]) -> Vec<f64> {
    vec![f64::NAN; x.len()]
}

#[test]
fn rows_attend_to_the_rows_that_their_own_program_makes() {
    let module = step().module().expect("a step");
    assert!(promises(&module), "a whole step with the store's promise");
    let Numbers {
        given,
        tables,
        kept,
        out,
    } = numbers_of(0);
    let inputs = [given, tables].concat();
    let seen = [not(&kept), out.clone()];
    case("unit-own-rows", &module, &inputs, &seen, LIMIT);
    let seen = [kept, not(&out)];
    case("unit-own-rows-pool", &module, &inputs, &seen, 0.0);
}

fn refused(change: impl FnOnce(&mut Hand)) -> &'static str {
    let mut h = step();
    change(&mut h);
    match h.module() {
        // The view of the store, or the operand of a unit that reads it.
        Err(EmitError::View { buffer: 3, why, .. } | EmitError::Unit { why, .. }) => why,
        other => panic!("{other:?}"),
    }
}

/// Without one of the facts the pool behind the store need not have what the operand means.
#[test]
fn a_store_whose_slots_nothing_is_said_of_is_refused() {
    for (at, why) in [
        (0, "the place of its position"),
        (1, "the place of its position"),
        (2, "no two rows have one slot"),
        (3, "had before the step"),
    ] {
        let said = refused(|h| {
            let gone = BY.facts()[at].clone();
            h.event().int_pre.retain(|f| *f != gone);
        });
        assert!(said.contains(why), "{at}: {said}");
    }
    // A slot one place further, in either bound, and a place from before the step that is one more
    // or one fewer.
    for (at, by) in [(0, 1), (0, -1), (1, 1), (1, -1)] {
        let said = refused(|h| {
            let own = BY.facts()[at].clone();
            let mut all = h.event().int_pre.iter_mut();
            if let Some(AssertWire::AllHold { conclusion, .. }) = all.find(|f| **f == own) {
                conclusion.linear.constant += by;
            }
        });
        assert!(
            said.contains("the place of its position"),
            "{at} {by}: {said}"
        );
    }
    for by in [1, -1] {
        let said = refused(|h| {
            for f in &mut h.event().int_pre {
                if let AssertWire::Apart { right, .. } = f {
                    right.guards[0].linear.constant += by;
                }
            }
        });
        assert!(said.contains("had before the step"), "{by}: {said}");
    }
}

/// The operand is one row off, in the port that has the rows from before the step or in the count.
#[test]
fn an_operand_that_is_one_row_off_is_refused() {
    for by in [1, -1] {
        let said = refused(|h| h.contract.inputs[3].members.linear.constant += by);
        assert!(said.contains("no view"), "{by}: {said}");
        let said = refused(|h| h.contract.inputs[4].view.guards[2].linear.constant += by);
        assert!(said.contains("no view"), "{by}: {said}");
        let said = refused(|h| {
            if let OperandWire::Extended { count, .. } = &mut h.contract.body[2].args[1] {
                count.linear.constant += by;
            }
        });
        assert!(said.contains("up to its own"), "{by}: {said}");
    }
}

/// The rows of the step that the operand goes on with stand apart, or end at another row.
#[test]
fn an_operand_of_other_rows_than_all_up_to_its_own_is_refused() {
    let edits: [fn(&mut OwnItemsWire); 2] =
        [|own| own.every = 4, |own| own.last.linear.constant = -1];
    for edit in edits {
        let said = refused(|h| {
            if let OperandWire::Extended { own, .. } = &mut h.contract.body[2].args[1] {
                edit(own);
            }
        });
        assert!(said.contains("other rows of the step than all"), "{said}");
    }
}

#[test]
fn an_attention_over_other_rows_than_the_stored_ones_is_refused() {
    // The values where the keys should be; a store that is not there; the port with the step's rows
    // in it; and the rows from before the step alone.
    let said = refused(|h| {
        for a in &mut h.contract.body[2].args[1..] {
            if let OperandWire::Extended { body, .. } = a {
                *body = 1 - *body;
            }
        }
    });
    assert!(said.contains("other rows of its own step"), "{said}");
    let said = refused(|h| h.contract.outputs.truncate(1));
    assert!(said.contains("does not store there"), "{said}");
    let said = refused(|h| {
        for half in 0..2 {
            let whole = port(BY.pool, BY.tables(), [G, D], half, false);
            h.contract.inputs[3 + half as usize] = whole;
        }
    });
    assert!(said.contains("twice or not at all"), "{said}");
    let said = refused(|h| {
        for (i, a) in (3..).zip(&mut h.contract.body[2].args[1..]) {
            *a = OperandWire::Input(i);
        }
    });
    assert!(said.contains("twice or not at all"), "{said}");
}

/// The words of a fact.
fn words(fact: &mut AssertWire) -> Vec<&mut WordWire> {
    let sums: Vec<&mut AffineWire> = match fact {
        AssertWire::Stores { .. } => vec![],
        AssertWire::AllHold {
            guards, conclusion, ..
        } => guards.iter_mut().chain([conclusion]).collect(),
        AssertWire::Distinct { guards, value, .. } => guards.iter_mut().chain([value]).collect(),
        AssertWire::Apart { left, right } => [left, right]
            .into_iter()
            .flat_map(|f| f.guards.iter_mut().chain([&mut f.value]))
            .collect(),
    };
    sums.into_iter()
        .flat_map(|s| s.words.iter_mut().map(|w| &mut w.1))
        .collect()
}

/// The facts are about another table, other lengths, other first rows or other slots than the
/// step's, each an array of the same type.
#[test]
fn facts_about_other_tables_are_none() {
    for (at, table) in [BY.table, BY.lens, BY.starts, BY.slots]
        .into_iter()
        .enumerate()
    {
        let said = refused(|h| {
            let [pages, lens, starts] = tables(h);
            let other = [pages, lens, starts, h.array(I64, &[ROWS as u64])][at];
            let mut changed = 0;
            for fact in h
                .event()
                .int_pre
                .iter_mut()
                .filter(|f| BY.facts().contains(f))
            {
                for w in words(fact).into_iter().filter(|w| w.buffer == table) {
                    w.buffer = other;
                    changed += 1;
                }
            }
            assert!(changed > 0, "{at}");
        });
        assert!(said.contains("the place of its position"), "{at}: {said}");
    }
}

/// The members are counted by other lengths or other first rows, and the port with the values goes
/// by a table that the one with the keys does not.
#[test]
fn an_operand_by_other_tables_is_refused() {
    for lens in [true, false] {
        let said = refused(|h| {
            let [_, other_lens, other_starts] = tables(h);
            let by = if lens {
                By {
                    lens: other_lens,
                    ..BY
                }
            } else {
                By {
                    starts: other_starts,
                    ..BY
                }
            };
            if let OperandWire::Extended { count, .. } = &mut h.contract.body[2].args[2] {
                *count = by.count();
            }
        });
        assert!(said.contains("up to its own"), "{lens}: {said}");
    }
    let mut h = step();
    let [table, ..] = tables(&mut h);
    h.contract.inputs[4] = By { table, ..BY }.old(1);
    let why = format!("{:?}", h.module().expect_err("a refusal"));
    assert!(why.contains("keys and the values of one pool"), "{why}");
}

/// A pool that the program does not store into, and one into which it stores other rows.
#[test]
fn an_attention_over_another_pool_is_refused() {
    let shape = [P as u64, C as u64, 2, G as u64, D as u64];
    for stored in [false, true] {
        let mut h = step();
        let pool = h.array(U16, &shape);
        for half in 0..2 {
            h.contract.inputs[3 + half as usize] = By { pool, ..BY }.old(half);
        }
        if stored {
            // Its keys are the step's values, and its values the keys.
            let other = [OperandWire::Body(1), OperandWire::Body(0)];
            store_pairs(&mut h, pool, BY.slots, other, Order::Runs);
        }
        let why = format!("{:?}", h.module().expect_err("a refusal"));
        let wanted = if stored {
            "other rows of its own step"
        } else {
            "does not store there"
        };
        assert!(why.contains(wanted), "{stored}: {why}");
    }
}

/// A second attention over the pool finds the rows there, but goes by tables of which nobody says
/// anything.
#[test]
fn a_second_attention_by_other_tables_is_refused() {
    let twice = |by: &dyn Fn(&mut Hand) -> By| {
        let mut h = step();
        let by = by(&mut h);
        let out = h.array(Bf16, &[ROWS as u64, (H * D) as u64]);
        let made = attend(&mut h, OperandWire::Input(0), &by, [0, 1]);
        h.store(out, Bf16, (H * D) as i64, made);
        h.module()
    };
    twice(&|_| BY).expect("two attentions by one set of tables");
    let other = twice(&|h| {
        let [table, lens, starts] = tables(h);
        By {
            table,
            lens,
            starts,
            ..BY
        }
    });
    let why = match other {
        Err(why) => format!("{why:?}"),
        Ok(module) => panic!("a refusal: {module:?}"),
    };
    assert!(why.contains("the place of its position"), "{why}");
}

/// A step on each of two chips, with rows and a pool of its own, by tables that both have or by its
/// own.
fn on_two(shared: bool) -> Result<Module, EmitError> {
    let mut h = Hand::new(ROWS as i64, 0);
    // What both have stands first, so that it has one place on each.
    let both = shared.then(|| {
        let [table, lens, starts] = tables(&mut h);
        let slots = h.array(I64, &[ROWS as u64]);
        By {
            table,
            lens,
            starts,
            slots,
            ..BY
        }
    });
    let first = h.arrays.arrays.len();
    let by = [0, 1].map(|_| add_step(&mut h, both));
    for at in 0..2 * EACH {
        h.on_chip(first + at, at / EACH);
    }
    // Each chip's store asks the same of its slots.
    for own in &by[..if shared { 1 } else { 2 }] {
        h.event().int_pre.extend(own.facts());
    }
    h.on(2)
}

/// Each of two chips stores rows of its own into a pool of its own and attends over that: all of
/// its numbers are others than its neighbour's, but for the tables.
#[test]
fn each_chip_attends_to_the_rows_that_it_makes_itself() {
    let module = on_two(true).expect("one text");
    assert!(promises(&module), "on each chip with the store's promise");
    let chips = [numbers_of(0), numbers_of(3)];
    for at in 0..4 {
        assert_ne!(chips[0].given[at], chips[1].given[at], "array {at}");
    }
    assert_ne!(chips[0].out, chips[1].out);
    // The tables stand first among a chip's arguments.
    let inputs: Vec<OnChips> = (0..8)
        .map(|at| {
            let own = |c: &Numbers| [&c.tables[..], &c.given[..]].concat()[at].clone();
            chips.iter().map(own).collect()
        })
        .collect();
    let each = |of: &dyn Fn(&Numbers) -> Vec<f64>| -> OnChips { chips.iter().map(of).collect() };
    let seen = [each(&|c| not(&c.kept)), each(&|c| c.out.clone())];
    write_case("ranks-own-rows", &module, &inputs, &seen, LIMIT);
    let seen = [each(&|c| c.kept.clone()), each(&|c| not(&c.out))];
    write_case("ranks-own-rows-pool", &module, &inputs, &seen, 0.0);
}

/// Where each chip has tables of its own, the facts about those of chip 1 would be read by nobody.
#[test]
fn a_chip_with_tables_of_its_own_is_refused() {
    let why = match on_two(false) {
        Err(why) => format!("{why:?}"),
        Ok(module) => panic!("a refusal: {module:?}"),
    };
    assert!(why.contains("each chip has for itself"), "{why}");
}
