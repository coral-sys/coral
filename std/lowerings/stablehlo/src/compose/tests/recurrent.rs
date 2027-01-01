//! A recurrent layer's step, as `recurrent_rows` of the TPU's kernels has it. The rows go through
//! the meaning one after another ([`rows_in_turn`]).
//!
//! **The limit** is that of the operator's own cases in f32 (`emit/recurrent/tests.rs`), eight
//! roundings a row and six to read, each a part `2^-24` of the largest number `M` of the case, for
//! a request of up to `n` rows: `(8 n + 6) 2^-24 M`.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, plain, Hand, LIVE, REQUESTS};
use super::case;
use crate::calls::{CallRole, Generation, PinnedCall, PinnedCalls};
use crate::cases::{f32_bits, write_case, OnChips};
use crate::emit::recurrent::tests::{
    largest, odd_bits, padded, rounded_in_f32, rows_in_turn, Draw, Sizes, Tables,
};
use crate::ir::Element::{Bf16, F32, I32, U16, U32};
use crate::ir::{Element, Module, Operation, Instruction, Type, Val};
use crate::layout::MeshShape;
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{ProgramGivesWire, ProgramResultWire};

pub(super) const Z: Sizes = Sizes {
    heads: 8,
    v_heads: 16,
    key: 3,
    value: 2,
    taps: 3,
    units: 6,
};
/// Rows of the program, and how many requests its tables have.
pub(super) const ROWS: usize = 8;
pub(super) const HELD: usize = 4;

/// The buffers, by their places among the pointers.
pub(super) const MEMORY: usize = 4;
pub(super) const FROM: usize = 8;
pub(super) const TO: usize = 9;
const OUT: usize = 12;

/// Three live requests with 1, 3 and 2 rows: in place, from a unit that nobody writes, and without
/// a state, naming the unit that it writes; then a request and two rows past the live ones.
fn tables() -> Tables {
    Tables {
        lens: vec![1, 3, 2, 0],
        from: vec![3, 5, 2, 0],
        to: vec![3, 1, 2, 0],
        has: vec![1, 1, 0, 1],
    }
}

fn of_request(table: BufferIxWire, more: i64) -> WordWire {
    word(table, WordKindWire::I32, more, &[(1, dim(3))])
}

/// The contract of the cases. `from` and `to` are the pointers that it reads and writes the states
/// by.
pub(super) fn contract(from_at: usize, to_at: usize) -> Hand {
    let mut h = contract_of(Z, [ROWS, HELD], F32, [from_at, to_at]);
    h.params[1] = (0, 3);
    h
}

/// The contract for a layer of size `z`, a program of `rows` rows and `held` requests, and rows and
/// kept inputs in `format`.
fn contract_of(z: Sizes, [rows, held]: [usize; 2], format: Element, at: [usize; 2]) -> Hand {
    let mut h = Hand::new(rows as i64, 0);
    h.params[1] = (0, held as i64);
    add_step(&mut h, z, [rows, held], format, at, None);
    h
}

/// The same step in a unit that is there already. `tables`, where it does not bring its own: which
/// states the requests start from and go to, whether they have one, and their first rows. What the
/// launch may rely on is said of tables of its own alone.
pub(super) fn add_step(
    h: &mut Hand,
    z: Sizes,
    [rows, held]: [usize; 2],
    format: Element,
    [from_at, to_at]: [usize; 2],
    tables: Option<[BufferIxWire; 4]>,
) {
    let (w, v) = (z.channels() as i64, z.v_heads as i64);
    let of_before = h.contract.body.len();
    let (rows, held) = (rows as u64, held as u64);
    let bits = if format == F32 { U32 } else { U16 };
    let of = |n: i64| [rows, n as u64];
    let x = h.array(format, &of(w));
    let (write, forget) = (h.array(format, &of(v)), h.array(format, &of(v)));
    let units = z.units as u64;
    let kept = h.array(bits, &[units, z.taps as u64, w as u64]);
    let (value, key) = (z.value as u64, z.key as u64);
    let memory = h.array(U32, &[units, v as u64, value, key]);
    let weight = h.array(format, &[w as u64, z.taps as u64 + 1]);
    let (rate, bias) = (h.array(format, &[v as u64]), h.array(format, &[v as u64]));
    let own_tables = tables.is_none();
    let tables = tables.unwrap_or_else(|| {
        let [from, to, has] = [0; 3].map(|_| h.array(I32, &[held]));
        [from, to, has, h.array(I32, &[held + 1])]
    });
    let out = h.array(format, &of(v * value as i64));
    let (from, to) = (tables[from_at - FROM], tables[to_at - FROM]);
    let (has, starts) = (tables[2], tables[3]);

    let own = || {
        vec![
            sum(0, &[(1, dim(0))], &[(-1, of_request(starts, 0))]),
            sum(-1, &[(-1, dim(0))], &[(1, of_request(starts, 1))]),
        ]
    };
    let pin = || {
        Some(PinWire {
            guards: own(),
            count: linear(0, &[(1, REQUESTS)]),
        })
    };
    let last = sum(1, &[(1, dim(0))], &[(-1, of_request(starts, 1))]);
    let view = |store, of: Element, table, numbers: i64, more: &[AffineWire]| {
        let bounds = vec![
            linear(0, &[(1, LIVE)]),
            linear(1, &[]),
            linear(numbers, &[]),
            linear(0, &[(1, REQUESTS)]),
        ];
        let guards = [&own()[..], more].concat();
        let size = of.bytes() as i64;
        let at = [(size * numbers, of_request(table, 0))];
        Hand::view(store, of, bounds, guards, sum(0, &[(size, dim(2))], &at))
    };
    let old = |h: &mut Hand, store, of, numbers| {
        let there = [
            sum(-1, &[], &[(1, of_request(has, 0))]),
            sum(0, &[], &[(1, of_request(from, 0))]),
            sum(z.units as i64 - 1, &[], &[(-1, of_request(from, 0))]),
        ];
        h.contract.inputs.push(PortWire {
            view: view(store, of, from, numbers, &there),
            members: sum(0, &[], &[(1, of_request(has, 0))]),
            zero: vec![],
            mirror: None,
            pin: pin(),
        });
        h.contract.inputs.len() as u64 - 1
    };
    let before = |init, body: usize| OperandWire::Carry {
        init,
        body: (of_before + body) as u64,
        cont: sum(-1, &[(1, dim(0))], &[(-1, of_request(starts, 0))]),
    };
    let (taps, matrix) = (z.taps as i64, z.matrix() as i64);
    let x = h.row(x, format, w);
    let weight = h.shared(weight, format, 0, w * (taps + 1));
    let kept_port = old(h, kept, format, w * taps);
    let (write, forget) = (h.row(write, format, v), h.row(forget, format, v));
    let (rate, bias) = (h.shared(rate, format, 0, v), h.shared(bias, format, 0, v));
    let memory_port = old(h, memory, F32, matrix);
    let sizes = [w as u64, taps as u64];
    let word_of = u64::from(format == F32);
    let inputs = before(kept_port, 0);
    let shifted = h.node(
        "coral/conv-shift",
        &sizes,
        &[inputs.clone(), x.clone()],
        w * taps,
    );
    let mixed = h.node(
        "coral/conv-step",
        &[sizes[0], sizes[1], word_of],
        &[inputs, x, weight],
        w,
    );
    let words = z.delta(word_of);
    let args = [
        before(memory_port, 2),
        mixed.clone(),
        write,
        forget,
        rate,
        bias,
    ];
    let after = h.node("coral/gated-delta", &words[..6], &args, matrix);
    let read = h.node(
        "coral/gated-delta-read",
        &words,
        &[after.clone(), mixed],
        v * value as i64,
    );
    for (store, of, numbers, source) in [
        (kept, format, w * taps, shifted),
        (memory, F32, matrix, after),
    ] {
        let size = of.bytes() as i64;
        let mut written = Hand::view(
            store,
            of,
            vec![
                linear(0, &[(1, REQUESTS)]),
                linear(1, &[]),
                linear(numbers, &[]),
            ],
            vec![],
            sum(
                0,
                &[(size, dim(2))],
                &[(
                    size * numbers,
                    word(to, WordKindWire::I32, 0, &[(1, dim(0))]),
                )],
            ),
        );
        written.write_units.clone_from(&written.cells);
        h.event().writes.push(written);
        let mut view = view(store, of, to, numbers, std::slice::from_ref(&last));
        view.write_units.clone_from(&view.cells);
        h.contract.outputs.push(OutputWire {
            view,
            source,
            live: vec![last.clone()],
            pin: pin(),
        });
    }
    h.store(out, format, v * value as i64, read);

    // What the launch may rely on, one fact each.
    let held = held as i64;
    let at = |table, more, terms: &[(i64, VarWire)]| word(table, WordKindWire::I32, more, terms);
    let live = linear(0, &[(1, REQUESTS)]);
    let all = |bounds: Vec<LinearWire>, conclusion| AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards: vec![],
        conclusion,
    };
    let past = [(1, dim(0)), (1, REQUESTS)];
    let facts = [
        all(vec![live], sum(-1, &[], &[(1, at(to, 0, &[(1, dim(0))]))])),
        all(
            vec![linear(held, &[(-1, REQUESTS)])],
            sum(0, &[], &[(-1, at(to, 0, &past))]),
        ),
        all(
            vec![linear(held, &[])],
            sum(
                0,
                &[],
                &[
                    (1, at(starts, 1, &[(1, dim(0))])),
                    (-1, at(starts, 0, &[(1, dim(0))])),
                ],
            ),
        ),
        all(vec![], sum(0, &[(-1, LIVE)], &[(1, at(starts, held, &[]))])),
    ];
    if own_tables {
        h.event().int_pre.extend(facts);
    }
}

/// A step's arguments, whole, and what it leaves.
struct Case {
    inputs: Vec<Vec<f64>>,
    out: Vec<f64>,
    /// The kept inputs' bits.
    kept: Vec<f64>,
    /// The memory's numbers where a request left a state, and its bits everywhere else; NaN
    /// elsewhere in each.
    computed: Vec<f64>,
    untouched: Vec<f64>,
    limit: f64,
}

/// The numbers of a step by these tables.
fn numbers_of(t: &Tables) -> Case {
    let (w, v, m, taps) = (Z.channels(), Z.v_heads, Z.matrix(), Z.taps);
    let live: usize = t.lens.iter().sum();
    let mut draw = Draw(11);
    let mut x = draw.short(ROWS * w, 1.0 / 64.0);
    let mut gates = [0; 2].map(|_| draw.short(ROWS * v, 1.0 / 64.0));
    x[live * w..].fill(f64::INFINITY);
    gates[0][live * v..].fill(f64::INFINITY);
    let weight = draw.short(w * (taps + 1), 1.0 / 128.0);
    let (rate, bias) = (draw.short(v, 1.0 / 64.0), draw.short(v, 1.0 / 64.0));
    let mut kept = draw.short(Z.units * taps * w, 1.0 / 64.0);
    let mut memory = draw.short(Z.units * m, 1.0 / 64.0);
    let (mut kept_bits, mut memory_bits) = (f32_bits(&kept), f32_bits(&memory));
    // A unit that no request starts from may hold any bits: the one that is named without a state,
    // too.
    for u in 0..Z.units {
        if !(0..3).any(|r| t.has[r] == 1 && t.from[r] == u) {
            kept_bits[u * taps * w..][..taps * w].copy_from_slice(&odd_bits(taps * w, 1 << 32));
            memory_bits[u * m..][..m].copy_from_slice(&odd_bits(m, 1 << 32));
            kept[u * taps * w..][..taps * w].fill(f64::NAN);
            memory[u * m..][..m].fill(f64::NAN);
        }
    }
    let (starts, mut mixed, mut kept_after) = (t.starts(), vec![], kept_bits.clone());
    for (r, n) in t.lens.iter().enumerate().filter(|(_, n)| **n > 0) {
        let mut inputs = match t.has[r] {
            1 => kept[t.from[r] * taps * w..][..taps * w].to_vec(),
            _ => vec![0.0; taps * w],
        };
        inputs.extend(&x[starts[r] * w..][..n * w]);
        for row in 0..*n {
            for c in 0..w {
                let of_tap = |k: usize| inputs[(row + k) * w + c] * weight[c * (taps + 1) + k];
                let sum: f64 = (0..=taps).map(of_tap).sum();
                mixed.push(sum / (1.0 + (-sum).exp()));
            }
        }
        let left = f32_bits(&inputs[n * w..]);
        kept_after[t.to[r] * taps * w..][..taps * w].copy_from_slice(&left);
    }
    let all_gates = [&gates[0][..], &gates[1], &rate, &bias];
    let left = rows_in_turn::<f64>(Z, t, &mixed, all_gates, &memory);
    let mut computed = vec![f64::NAN; memory_bits.len()];
    let mut untouched = memory_bits.clone();
    for (unit, state) in &left.states {
        computed[unit * m..][..m].copy_from_slice(state);
        untouched[unit * m..][..m].fill(f64::NAN);
    }
    let most = largest(&[&mixed[..], &memory, &computed].concat());
    let longest = t.lens.iter().max().copied().unwrap_or(0);
    let words = |x: &[usize]| x.iter().map(|n| *n as f64).collect::<Vec<f64>>();
    let [write, forget] = gates;
    Case {
        inputs: vec![
            x,
            write,
            forget,
            kept_bits,
            memory_bits,
            weight,
            rate,
            bias,
            words(&t.from),
            words(&t.to),
            words(&t.has),
            words(&starts),
        ],
        out: padded(&left.out, ROWS * v * Z.value),
        kept: kept_after,
        computed,
        untouched,
        limit: rounded_in_f32(longest) * most,
    }
}

/// `m` with one output more: the numbers whose bits output `at` leaves, all units taken as rows and
/// then cast. A case compares numbers by it.
fn with_numbers(mut m: Module, at: usize) -> Module {
    let made: usize = m.steps.iter().map(|s| s.results.len()).sum();
    let mut next = Val((m.inputs.len() + made) as u32);
    let store = m.outputs[at];
    let ty = m.type_of(store).expect("a value").clone();
    assert_eq!(ty.element, U32);
    let units = Type {
        element: I32,
        shape: ty.shape[..1].to_vec(),
    };
    let numbers = Type {
        element: F32,
        shape: ty.shape.clone(),
    };
    let all = next;
    let taken = Val(all.0 + 1);
    for (op, operands, result) in [
        (Operation::Iota { dim: 0 }, vec![], units),
        (Operation::TakeRows, vec![store, all], ty),
        (Operation::BitcastConvert, vec![taken], numbers),
    ] {
        let results = vec![result];
        m.steps.push(Instruction {
            op,
            operands,
            results,
        });
        next = Val(next.0 + 1);
    }
    m.outputs.push(Val(next.0 - 1));
    let mut array = m.gives[at].array.clone();
    array.element = F32;
    let into = ProgramResultWire::Fresh(99);
    m.gives.push(ProgramGivesWire { into, array });
    m.in_place.push(None);
    m
}

#[test]
fn a_step_leaves_its_rows_and_its_requests_states() {
    let module = contract(FROM, TO).module().expect("a recurrent step");
    // The launch's pointers to the two stores come back in place, and the rows are new.
    let into: Vec<_> = module.gives.iter().map(|g| g.into).collect();
    assert_eq!(
        into,
        [
            ProgramResultWire::InPlace(3),
            ProgramResultWire::InPlace(4),
            ProgramResultWire::Fresh(OUT as u32)
        ]
    );
    let of = numbers_of(&tables());
    let module = with_numbers(module, 1);
    let no = |x: &[f64]| vec![f64::NAN; x.len()];
    let numbers = [
        no(&of.kept),
        no(&of.computed),
        of.out.clone(),
        of.computed.clone(),
    ];
    case(
        "unit-recurrent-numbers",
        &module,
        &of.inputs,
        &numbers,
        of.limit,
    );
    let bits = [
        of.kept.clone(),
        of.untouched.clone(),
        no(&of.out),
        no(&of.computed),
    ];
    case("unit-recurrent-bits", &module, &of.inputs, &bits, 0.0);
}

/// **A unit of the store of kept inputs may have another shape**, such as whole tiles of a chip's
/// memory: the rows read the same numbers, and the store has the same bits in that shape.
#[test]
fn a_store_of_kept_inputs_in_another_shape_has_the_same_bits() {
    let mut h = contract(FROM, TO);
    let shape = &mut h.arrays.arrays[3].array.shape;
    let channels = shape.pop().expect("channels");
    shape.extend([channels / 2, 2]);
    let module = h.module().expect("a recurrent step");
    let of = numbers_of(&tables());
    let no = |x: &[f64]| vec![f64::NAN; x.len()];
    let bits = [of.kept.clone(), of.untouched.clone(), no(&of.out)];
    case("unit-recurrent-tiles-bits", &module, &of.inputs, &bits, 0.0);
    let module = with_numbers(module, 1);
    let numbers = [
        no(&of.kept),
        no(&of.computed),
        of.out.clone(),
        of.computed.clone(),
    ];
    case(
        "unit-recurrent-tiles-numbers",
        &module,
        &of.inputs,
        &numbers,
        of.limit,
    );
}

/// Chips of a plan over ranks, each with one key head and two value heads of [`Z`].
const RANKS: usize = 8;
/// A rank's step.
const OWN: Sizes = Sizes {
    heads: Z.heads / RANKS,
    v_heads: Z.v_heads / RANKS,
    ..Z
};
/// Arrays of a rank, behind the four tables that all have.
const EACH: usize = 9;

/// A step a rank, one behind the other: the tables whole on every chip, all else a rank's own, its
/// part of the two stores too.
fn over_ranks() -> Hand {
    ranks_behind(|_| ())
}

/// The same, behind what `first` puts into the body.
fn ranks_behind(first: impl FnOnce(&mut Hand)) -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    h.params[1] = (0, HELD as i64);
    let held = HELD as u64;
    let [from, to, has] = [0; 3].map(|_| h.array(I32, &[held]));
    let tables = [from, to, has, h.array(I32, &[held + 1])];
    first(&mut h);
    let own_arrays = h.arrays.arrays.len();
    for rank in 0..RANKS {
        let at = [FROM, TO];
        add_step(&mut h, OWN, [ROWS, HELD], F32, at, Some(tables));
        for own in 0..EACH {
            h.on_chip(own_arrays + rank * EACH + own, rank);
        }
    }
    let facts = contract(FROM, TO).event().int_pre.clone();
    // There the tables are the buffers from 8 on, here the first.
    h.event().int_pre = facts.into_iter().map(of_first_tables).collect();
    h
}

/// `fact` about the tables of [`contract`], said of the first four buffers.
fn of_first_tables(mut fact: AssertWire) -> AssertWire {
    let AssertWire::AllHold { conclusion, .. } = &mut fact else {
        panic!("a fact about all requests");
    };
    for (_, w) in &mut conclusion.words {
        w.buffer.0 -= FROM as u64;
    }
    fact
}

/// Columns `of` of the rows of `x`, each `width` long.
fn columns(x: &[f64], width: usize, of: &[usize]) -> Vec<f64> {
    let row = |r: &[f64]| of.iter().map(|c| r[*c]).collect::<Vec<f64>>();
    x.chunks(width).flat_map(row).collect()
}

/// Each rank keeps its own heads' part of every state, and one text is every chip's.
#[test]
fn each_rank_has_its_own_part_of_every_state() {
    let module = over_ranks().on(RANKS as u64).expect("one text");
    assert_eq!((module.inputs.len(), module.outputs.len()), (12, 3));
    let in_place: Vec<_> = module.in_place.iter().flatten().collect();
    // Behind the tables: the row, two gates, the kept inputs, the memory.
    assert_eq!(in_place, [&7, &8]);
    let module = with_numbers(module, 1);
    let case = numbers_of(&tables());
    let (w, v, m) = (Z.channels(), Z.v_heads, Z.matrix());
    // A rank's channels: of the queries, of the keys and of the values a run each.
    let channels = |rank: usize| -> Vec<usize> {
        let run = |from: usize, n: usize| from + rank * n..from + (rank + 1) * n;
        let (key, value) = (OWN.heads * Z.key, OWN.v_heads * Z.value);
        let (keys, values) = (Z.heads * Z.key, 2 * Z.heads * Z.key);
        run(0, key)
            .chain(run(keys, key))
            .chain(run(values, value))
            .collect()
    };
    let heads = |rank: usize, each: usize| -> Vec<usize> {
        (rank * OWN.v_heads * each..(rank + 1) * OWN.v_heads * each).collect()
    };
    let [x, write, forget, kept, memory, weight, rate, bias, tables @ ..] = &case.inputs[..] else {
        panic!("the arguments of a step");
    };
    let own = |rank: usize| -> Vec<Vec<f64>> {
        let (channels, heads_1) = (channels(rank), heads(rank, 1));
        let weights = channels.iter().flat_map(|c| &weight[c * 4..][..4]);
        vec![
            columns(x, w, &channels),
            columns(write, v, &heads_1),
            columns(forget, v, &heads_1),
            columns(kept, w, &channels),
            columns(memory, m, &heads(rank, m / v)),
            weights.copied().collect(),
            columns(rate, v, &heads_1),
            columns(bias, v, &heads_1),
        ]
    };
    let by_rank: Vec<Vec<Vec<f64>>> = (0..RANKS).map(own).collect();
    let mut given: Vec<OnChips> = tables.iter().map(|t| vec![t.clone(); RANKS]).collect();
    given.extend((0..EACH - 1).map(|at| by_rank.iter().map(|r| r[at].clone()).collect()));
    let left = |kept: &[f64], memory: &[f64], out: &[f64], numbers: &[f64]| -> Vec<OnChips> {
        let each = |of: &dyn Fn(usize) -> Vec<f64>| (0..RANKS).map(of).collect();
        vec![
            each(&|r| columns(kept, w, &channels(r))),
            each(&|r| columns(memory, m, &heads(r, m / v))),
            each(&|r| columns(out, v * Z.value, &heads(r, Z.value))),
            each(&|r| columns(numbers, m, &heads(r, m / v))),
        ]
    };
    let no = |x: &[f64]| vec![f64::NAN; x.len()];
    let (no_kept, no_memory) = (no(&case.kept), no(&case.computed));
    let numbers = left(&no_kept, &no_memory, &case.out, &case.computed);
    let name = "unit-recurrent-over-ranks";
    write_case(
        &format!("{name}-numbers"),
        &module,
        &given,
        &numbers,
        case.limit,
    );
    let bits = left(&case.kept, &case.untouched, &no(&case.out), &no_memory);
    write_case(&format!("{name}-bits"), &module, &given, &bits, 0.0);
}

/// Another rank's state, read or left, and a rank that goes on from another row.
#[test]
fn another_ranks_state_is_refused() {
    let refused = |change: &dyn Fn(&mut Hand)| {
        let mut h = over_ranks();
        change(&mut h);
        format!("{:?}", h.on(RANKS as u64).expect_err("a refusal"))
    };
    // Behind the tables: the row, two gates, then the two stores. Ranks 2 and 5 have each other's.
    for store in [3, 4] {
        let why = refused(&|h| {
            h.on_chip(4 + 2 * EACH + store, 5);
            h.on_chip(4 + 5 * EACH + store, 2);
        });
        assert!(why.contains("over the values of several chips"), "{why}");
    }
    let why = refused(&|h| {
        let other = h.contract.outputs[3 * 2].source.clone();
        h.contract.outputs[3 * 5].source = other;
    });
    assert!(why.contains("a value of another chip"), "{why}");
    let why = refused(&|h| {
        let OperandWire::Carry { cont, .. } = &mut h.contract.body[4 * 4].args[0] else {
            panic!("a carry");
        };
        cont.linear.constant = -2;
    });
    assert!(why.contains("do not all do the same"), "{why}");
    let why = refused(&|h| h.on_chip(0, 3));
    assert!(why.contains("a table on another chip"), "{why}");
}

/// A rank whose convolution goes on from a value that all ranks have, and not from its own state.
/// Such a value has no place among the rank's own; the state of rank 0 is the first of its.
#[test]
fn a_rank_that_goes_on_from_what_all_have_is_refused() {
    let shared = |h: &mut Hand| {
        let wide = (OWN.channels() * OWN.taps) as i64;
        let all = h.array(F32, &[ROWS as u64, wide as u64]);
        let x = h.row(all, F32, wide);
        assert_eq!(
            h.node("coral/add", &[wide as u64, 2, 1], &[x.clone(), x], wide),
            OperandWire::Body(0)
        );
    };
    let mut h = ranks_behind(shared);
    h.on(RANKS as u64).expect("each rank goes on from its own");
    // Rank 3's convolution: the second of its four nodes, behind the one that all have.
    let OperandWire::Carry { body, .. } = &mut h.contract.body[1 + 4 * 3 + 1].args[0] else {
        panic!("a carry");
    };
    assert_eq!(std::mem::replace(body, 0), 1 + 4 * 3);
    let why = match h.on(RANKS as u64) {
        Err(why) => format!("{why:?}"),
        Ok(module) => panic!("a refusal: {module:?}"),
    };
    assert!(why.contains("do not all do the same"), "{why}");
}

/// The planted fault: a contract that reads by `to` and stores by `from`. It has another program,
/// and that one's numbers are far past the limit of these.
#[test]
fn a_step_whose_from_and_to_are_exchanged_is_another_one() {
    let texts = [contract(FROM, TO), contract(TO, FROM)].map(|h| h.module().expect("one").text());
    assert_ne!(texts[0], texts[1]);
    let right = numbers_of(&tables());
    // The units that hold numbers are those of the right tables, so that what is read is one.
    let wrong = Tables {
        from: vec![3, 3, 2, 0],
        ..tables()
    };
    let wrong = numbers_of(&wrong);
    let v = Z.v_heads * Z.value;
    let off = (right.out[v..4 * v].iter())
        .zip(&wrong.out[v..4 * v])
        .fold(0.0, |most: f64, (a, b)| most.max((a - b).abs()));
    assert!(off > 1000.0 * right.limit, "{off} beside {}", right.limit);
    // And the states: request 1 leaves its own in unit 1, not in unit 5.
    assert!(right.computed[Z.matrix()..][..Z.matrix()]
        .iter()
        .all(|n| n.is_finite()));
    assert!(right.untouched[5 * Z.matrix()..]
        .iter()
        .all(|n| n.is_finite()));
}

fn refused(h: &Hand) -> &'static str {
    match h.module() {
        Err(
            EmitError::View { why, .. }
            | EmitError::Unit { why, .. }
            | EmitError::Shape { why, .. },
        ) => why,
        other => panic!("{other:?}"),
    }
}

/// Each view that differs, by its reason. `at` 2 and 7 are the ports of the two stores, outputs 0
/// and 1 the stores.
#[test]
fn another_view_of_the_states_is_refused() {
    type Change = fn(&mut Hand);
    let read = "no view of the state that a row's request starts from";
    let stored = "no store of the state that a request's last row leaves";
    let cases: [(&str, Change); 13] = [
        // Without the condition on `has` a request would start from what another left.
        (read, |h| {
            h.contract.inputs[2].view.guards.remove(2);
        }),
        (read, |h| {
            h.contract.inputs[7].view.guards.pop();
        }),
        (read, |h| {
            h.contract.inputs[7].view.cells[0].offset.linear.terms[0].0 = 8
        }),
        (read, |h| {
            h.contract.inputs[2].view.cells[0].offset.linear.constant = 4
        }),
        (read, |h| h.contract.inputs[2].members = plain(1, &[])),
        (stored, |h| h.contract.outputs[0].live = vec![]),
        // Every row, and not a request's last, leaves its state.
        (stored, |h| {
            h.contract.outputs[1].view.guards.pop();
        }),
        (stored, |h| {
            let view = &mut h.contract.outputs[1].view;
            view.cells[0].offset.linear.terms[0].0 = 8;
            view.write_units.clone_from(&view.cells);
        }),
        ("does not say that it writes there", |h| {
            h.event().writes.remove(0);
        }),
        ("one number of requests", |h| h.params[1] = (0, 5)),
        ("something other than their operator", |h| {
            let twice = [OperandWire::Input(7), OperandWire::Input(7)];
            let all = Z.matrix();
            h.node("coral/add", &[all as u64, 2, 1], &twice, all as i64);
        }),
        ("a store of states that no step", |h| {
            h.contract.body.clear();
        }),
        // A row that goes on from another one than the row before.
        ("goes on from the value of the item before", |h| {
            let OperandWire::Carry { cont, .. } = &mut h.contract.body[2].args[0] else {
                panic!("a carry");
            };
            cont.linear.constant = -2;
        }),
    ];
    for (why, change) in cases {
        let mut h = contract(FROM, TO);
        change(&mut h);
        let said = refused(&h);
        assert!(said.contains(why), "{said}, not {why}");
    }
}

/// Each fact that the program relies on is asked for.
#[test]
fn a_launch_that_does_not_say_enough_of_its_tables_is_refused() {
    for (fact, why) in [
        "goes to a unit, which unit 0 is not",
        "past the live ones names unit 0",
        "stand one behind the other",
        "ends at the last row",
    ]
    .into_iter()
    .enumerate()
    {
        let mut h = contract(FROM, TO);
        h.event().int_pre.remove(fact);
        let said = refused(&h);
        assert!(said.contains(why), "{said}, not {why}");
    }
}

/// The states are integers: a chip would change the bits of floats in units that nobody wrote.
#[test]
fn states_that_are_kept_as_floats_are_refused() {
    let mut h = contract(FROM, TO);
    h.arrays.arrays[MEMORY].array.element = F32;
    let said = refused(&h);
    assert!(said.contains("states that are kept as floats"), "{said}");
}

/// What one chip of eight has of Qwen 3.6.
pub(super) const QWEN: Sizes = Sizes {
    heads: 2,
    v_heads: 4,
    key: 128,
    value: 128,
    taps: 3,
    units: 113,
};

/// A chip's step in a program of `rows` rows.
pub(super) fn at_the_models_sizes(rows: usize) -> Hand {
    contract_of(QWEN, [rows, 32], Bf16, [FROM, TO])
}

/// The texts of one chip's step at the sizes of Qwen 3.6, for the compiler alone, which says what
/// memory it needs: 113 states of 3 kept inputs of 1,024 channels and of four heads.
#[test]
fn the_unit_at_the_models_sizes() {
    for rows in [32, 512] {
        let module = at_the_models_sizes(rows)
            .module()
            .expect("a recurrent step");
        assert_eq!(module.in_place, [Some(3), Some(4), None]);
        // The store stays one array: only rows of it are ever another type.
        assert_eq!(module.inputs[3].shape, [113, 3, 1024]);
        assert_eq!(module.inputs[4].shape, [113, 4, 128, 128]);
        crate::cases::write_text(&format!("text-unit-recurrent-r{rows}"), &module);
    }
}

/// The kernel `recurrent_step` at the sizes of [`at_the_models_sizes`] with 32 rows, of a made-up
/// text under this digest.
pub(super) fn step_of_a_chip(sha256: [u8; 32]) -> PinnedCall {
    let of = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let (kept, memory) = (of(U16, &[32, 3, 1024]), of(U32, &[113, 4, 128, 128]));
    let (gate, rate, table) = (of(Bf16, &[32, 4]), of(Bf16, &[4]), of(I32, &[32]));
    let out = of(Bf16, &[32, 512]);
    PinnedCall {
        role: CallRole::RecurrentStep,
        generation: Generation::V5e,
        name: "recurrent_step".into(),
        text: "func.func private @recurrent_step()".into(),
        sha256,
        inputs: vec![
            of(Bf16, &[32, 1024]),
            gate.clone(),
            gate,
            kept.clone(),
            memory.clone(),
            of(Bf16, &[1024, 4]),
            rate.clone(),
            rate,
            table.clone(),
            table.clone(),
            table,
            of(I32, &[33]),
        ],
        outputs: vec![kept, memory, out],
        constants: vec![("epsilon".into(), 1, 1_000_000)],
    }
}

/// The kernel `recurrent_step` for one chip of eight: a chip's own channels, a row of each
/// request's kept inputs and the memory of its heads. It is taken for the unit, and the kept inputs
/// that it gives go into their store.
#[test]
fn a_pinned_kernel_does_the_step_of_a_chips_heads() {
    let call = step_of_a_chip([0; 32]);
    let h = at_the_models_sizes(32);
    let calls = PinnedCalls::of(Generation::V5e, vec![call]);
    let mesh = MeshShape { chips: 1 };
    let module = crate::emit(&h.deployment(), 0, 0, &h.arrays, mesh, &calls).expect("one");
    let at = module
        .steps
        .iter()
        .position(|s| matches!(s.op, Operation::Call { .. }));
    let at = at.expect("the kernel is taken");
    // Nothing of the plain step is there beside it.
    assert!(!module
        .steps
        .iter()
        .any(|s| matches!(s.op, Operation::DotGeneral { .. })));
    let before: usize = module.steps[..at].iter().map(|s| s.results.len()).sum();
    let first = (module.inputs.len() + before) as u32;
    let read = |v: Val| module.steps.iter().any(|s| s.operands.contains(&v));
    assert!(read(Val(first)) && !module.outputs.contains(&Val(first)));
    assert_eq!(module.outputs[1..], [Val(first + 1), Val(first + 2)]);
    assert_eq!(module.in_place, [Some(3), Some(4), None]);
}
