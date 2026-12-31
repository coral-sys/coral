//! **The contracts of the kernels that make a state in its unit, held to the kernels**: each
//! contract's own launch runs on a memory of its own, and what it changes and what it depends on
//! are compared with the contract's views, byte by byte. The facts on the words hold for right
//! words and refuse each planted one.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
mod contract;

use contract::World;
use coral_cpu_kernels::{catalog_for, TARGET};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::kernel::*;

/// The class's rows, the live ones, and the store's units.
const CLASS: u64 = 4;
const LIVE: i64 = 3;
const STORE: u64 = 7;
const ROWS: ParamIxWire = ParamIxWire(0);
const REQUESTS: ParamIxWire = ParamIxWire(1);
/// The class with several rows a request, and the rows that run in it.
const RUNS: BatchBucketWire = BatchBucketWire {
    requests: CLASS,
    tokens: 16,
};
const TOKENS: i64 = 9;

/// The units that the rows read, those that they write, and whether each has a state.
type Tables = [[i32; 4]; 3];

/// The words of right steps: requests 0 and 2 have a state, 1 has none, and row 3 is after the live
/// ones. Each goes on in its own unit, or the two go on from one state that stays, each in a unit
/// of its own.
const UNIT: [i32; 4] = [2, 4, 5, 0];
const HAS: [i32; 4] = [1, 0, 1, 0];
const IN_PLACE: Tables = [UNIT, UNIT, HAS];
const FROM_ONE: Tables = [[6, 4, 6, 0], UNIT, HAS];

fn id(base: u64) -> NodeIdWire {
    NodeIdWire {
        base: NodeIxWire(base),
        sub: 0,
    }
}

/// An op of the need: its id, its words, its node, its inputs' nodes and its value's length.
type Covered = (&'static str, Vec<u64>, u64, Vec<u64>, u64);

/// The gated delta step on two key heads and four value heads, keys of 3 and values of 5; node 9 is
/// the state.
fn gated_delta() -> [Covered; 2] {
    let words = vec![2, 4, 3, 5, 1, 1_000_000];
    let read = words.iter().copied().chain([1]).collect();
    [
        ("coral/gated-delta", words, 9, vec![9, 1, 2, 3, 4, 5], 60),
        ("coral/gated-delta-read", read, 10, vec![9, 1], 20),
    ]
}

/// The short convolution on 6 channels with 3 kept inputs; node 9 is what it keeps.
fn short_conv() -> [Covered; 2] {
    [
        ("coral/conv-shift", vec![6, 3], 9, vec![9, 1], 18),
        ("coral/conv-step", vec![6, 3, 1], 10, vec![9, 1, 2], 6),
    ]
}

/// The contract that the catalog builds for `ops`.
fn built(
    ops: &[Covered],
    state: Option<StateShapeWire>,
    buckets: BatchBucketWire,
) -> Result<BuiltWire, String> {
    let row = |id: &str, words: Vec<u64>| RegisteredSpecWire {
        id: id.into(),
        attributes: words,
    };
    let policy = PolicyWire {
        ops: ops.iter().map(|o| row(o.0, o.1.clone())).collect(),
        codecs: vec![row("coral/f32", vec![]), row("coral/u32", vec![])],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let need = NeedWire {
        policy: &policy,
        leaves: &[],
        target: TARGET.to_string(),
        ops: (0..)
            .zip(ops)
            .map(|(op, o)| NeedOpWire {
                node: id(o.2),
                mode: OpModeWire::Compute,
                steps: StepsWire::All,
                inputs: o.3.iter().map(|n| id(*n)).collect(),
                op,
                len: o.4,
            })
            .collect(),
        bucket: buckets,
        max_picked_tokens: buckets.requests,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: state,
        params: vec![
            ("rows".to_string(), ROWS),
            ("requests".to_string(), REQUESTS),
        ],
        rank: 0,
        device: 0,
        ranks: vec![0],
    };
    catalog_for(&[buckets])
        .select(&need)
        .map(|p| p.built)
        .map_err(|e| format!("{e:?}"))
}

/// The store of the state that `ops` make, one state a unit.
fn store(ops: &[Covered]) -> StateShapeWire {
    let page_bytes = 4 * ops[0].4;
    StateShapeWire {
        unit_stride_bytes: page_bytes,
        cells_per_unit: 1,
        layer: 0,
        max_requests: STORE - 1,
        store: 1,
        units: Some(STORE),
        steps_read: Some(1),
    }
}

fn right(ops: &[Covered]) -> BuiltWire {
    built(
        ops,
        Some(store(ops)),
        BatchBucketWire {
            requests: CLASS,
            tokens: CLASS,
        },
    )
    .expect("a contract")
}

/// Made-up f32 numbers in every buffer, and the three tables' words.
fn filled(k: &BuiltWire, seed: u64, [from, to, has]: Tables) -> World {
    of_words(
        k,
        seed,
        LIVE,
        &[("from", &from), ("to", &to), ("has", &has)],
    )
}

/// Made-up f32 numbers in every buffer but the `tables`, which have these words, for a step of
/// `rows`.
fn of_words(k: &BuiltWire, seed: u64, rows: i64, tables: &[(&str, &[i32])]) -> World {
    let mut z = seed;
    let mut number = || {
        z = z
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((z >> 40) as f32 / 8_388_608.0 - 1.0).to_le_bytes()
    };
    let bytes = k
        .buffers
        .iter()
        .map(|r| match tables.iter().find(|t| t.0 == r.role) {
            Some((_, words)) => {
                assert_eq!(Some(4 * words.len() as u64), r.bytes, "{}", r.role);
                words.iter().flat_map(|x| x.to_le_bytes()).collect()
            }
            None => (0..r.bytes.expect("its bytes") / 4)
                .flat_map(|_| number())
                .collect(),
        })
        .collect();
    World {
        bytes,
        params: vec![rows, LIVE],
    }
}

/// **What the launch changes is what the contract says it writes, and it depends on nothing but
/// what the contract says it reads.** Each input of the contract does change the result, so none is
/// named in vain.
#[test]
fn a_contract_names_the_bytes_that_its_kernel_touches() {
    for ops in [gated_delta(), short_conv()] {
        for tables in [IN_PLACE, FROM_ONE] {
            let k = right(&ops);
            touches(&ops, &k, &filled(&k, 7, tables));
        }
        // The same of the kernels over runs.
        let k = runs(&ops);
        touches(&ops, &k, &of_run(&k, 7, &WAYS));
    }
}

/// The contract for several rows a request.
fn runs(ops: &[Covered]) -> BuiltWire {
    built(ops, Some(store(ops)), RUNS).expect("a contract")
}

/// The words of a step over runs.
#[derive(Clone, Copy)]
struct Ways {
    from: [i32; 4],
    /// The units of the states on the way, then those of the last ones.
    to: [i32; 8],
    has: [i32; 4],
    starts: [i32; 5],
    cut: [i32; 5],
}

/// Right ones: request 0 has 4 rows and leaves a state before its last two, request 1 has no state
/// before its one row, and request 2 has 4 and leaves one before its last. Row 3 is after the live
/// ones.
const WAYS: Ways = Ways {
    from: [2, 4, 6, 0],
    to: [1, 0, 3, 0, 2, 4, 5, 0],
    has: [1, 0, 1, 0],
    starts: [0, 4, 5, 9, 9],
    cut: [0, 2, 4, 8, 9],
};

/// Makes one word wrong.
type Plant = fn(&mut Ways);

fn of_run(k: &BuiltWire, seed: u64, w: &Ways) -> World {
    let tables: [(&str, &[i32]); 5] = [
        ("from", &w.from),
        ("to", &w.to),
        ("has", &w.has),
        ("starts", &w.starts),
        ("cut", &w.cut),
    ];
    of_words(k, seed, TOKENS, &tables)
}

/// **Each planted word of a step over runs is refused by a fact**, and right words by none.
#[test]
fn the_facts_refuse_planted_words_of_runs() {
    for ops in [gated_delta(), short_conv()] {
        let k = runs(&ops);
        let says = |w: &Ways| of_run(&k, 1, w).broken(&k.contract.events[0].int_pre);
        assert_eq!(says(&WAYS), []);
        // Beside each the facts that it breaks, by their places in the contract, which has them
        // sorted. 4: the live requests' rows are all the token rows. 9: a live last unit is
        // somebody's. 11, 19: a cut lies in front of its request's last row, and not before the
        // first. 12: a unit on the way has a state there. 13: a state there has a unit. 33: no unit
        // is past the store. 34: no two written units are one. 37: nobody starts from a unit on the
        // way.
        let planted: [(&str, Plant, &[usize]); 11] = [
            (
                "a state on the way before the first row",
                |w| w.cut[2] -= 1,
                &[19],
            ),
            (
                "a state on the way in the unit that its request starts from",
                |w| w.to.swap(0, 4),
                &[37],
            ),
            (
                "a state on the way in another request's unit",
                |w| w.to[0] = w.to[6],
                &[34],
            ),
            (
                "a state on the way in a unit that another request starts from",
                |w| w.to[0] = w.from[2],
                &[37],
            ),
            (
                "two states on the way in one unit",
                |w| w.to[2] = w.to[0],
                &[34],
            ),
            ("a unit for no state", |w| w.cut[1] = 0, &[12]),
            ("a state without a unit", |w| w.to[0] = 0, &[13]),
            ("a last state in nobody's unit", |w| w.to[5] = 0, &[9]),
            (
                "a state on the way behind the last row",
                |w| w.cut[1] = 4,
                &[11],
            ),
            ("a unit past the store", |w| w.to[0] = 7, &[33]),
            // Its last request then has a row less, so the state on its way stands after them.
            ("rows that no request has", |w| w.starts[3] = 8, &[4, 11]),
        ];
        for (name, plant, facts) in planted {
            let mut w = WAYS;
            plant(&mut w);
            assert_eq!(says(&w), facts, "{}: {name}", ops[0].0);
        }
    }
}

/// [`a_contract_names_the_bytes_that_its_kernel_touches`], for the contract `k` on the buffers `b`.
fn touches(ops: &[Covered], k: &BuiltWire, b: &World) {
    let e = &k.contract.events[0];
    let (reads, writes) = (b.named(&e.reads), b.named(&e.writes));
    assert_eq!(
        writes,
        b.named(k.contract.outputs.iter().map(|o| &o.view)),
        "{}: the outputs are the writes",
        ops[0].0
    );
    let after = b.after(&k.contract);
    // Two runs that differ in every byte that is not named as read.
    let mut other = b.clone();
    for (i, buffer) in other.bytes.iter_mut().enumerate() {
        for (at, x) in buffer.iter_mut().enumerate() {
            *x ^= if reads.contains(&(i, at)) { 0 } else { 0x35 };
        }
    }
    let again = other.after(&k.contract);
    for (i, buffer) in b.bytes.iter().enumerate() {
        for (at, old) in buffer.iter().enumerate() {
            let place = format!("{}: byte {at} of {}", ops[0].0, k.buffers[i].role);
            if writes.contains(&(i, at)) {
                assert_eq!(
                    after.bytes[i][at], again.bytes[i][at],
                    "{place} is written from what no view names"
                );
            } else {
                assert_eq!(
                    (after.bytes[i][at], again.bytes[i][at]),
                    (*old, other.bytes[i][at]),
                    "{place} is written and not named"
                );
            }
        }
    }
    for (j, p) in k.contract.inputs.iter().enumerate() {
        let mut moved = b.clone();
        let cells = b.named([&p.view]);
        let (i, at) = *cells.iter().nth(3).expect("a cell of four bytes");
        // The top byte of an f32: another size and sign.
        moved.bytes[i][at] ^= 0x81;
        assert_ne!(
            moved.after(&k.contract),
            {
                let mut same = after.clone();
                same.bytes[i][at] ^= 0x81;
                same
            },
            "{}: input {j} is not used",
            ops[0].0
        );
    }
}

/// **Each planted word is refused by a fact**, and right words by none.
#[test]
fn the_facts_refuse_planted_words() {
    for ops in [gated_delta(), short_conv()] {
        let k = right(&ops);
        let facts = &k.contract.events[0].int_pre;
        let says = |tables| filled(&k, 1, tables).broken(facts);
        assert_eq!([IN_PLACE, FROM_ONE].map(says), [vec![], vec![]]);
        let place = |unit| [unit, unit, HAS];
        let planted = [
            ("a live request in nobody's unit", place([2, 0, 5, 0])),
            ("two requests in one unit", place([2, 5, 5, 0])),
            ("a unit past the store", place([2, 4, 7, 0])),
            ("a unit below the store", place([2, -1, 5, 0])),
            ("an old word behind the live rows", place([2, 4, 5, 6])),
            ("a state twice", [UNIT, UNIT, [1, 0, 2, 0]]),
            (
                "a request reads what a lower unit's writes",
                [[4, 4, 6, 0], UNIT, HAS],
            ),
            (
                "a request reads what a higher unit's writes",
                [[6, 4, 2, 0], UNIT, HAS],
            ),
            (
                "two requests write one unit",
                [[6, 4, 6, 0], [2, 4, 2, 0], HAS],
            ),
            ("a request reads nobody's unit", [[0, 4, 6, 0], UNIT, HAS]),
            (
                "a request writes nobody's unit",
                [[6, 4, 6, 0], [2, 4, 0, 0], HAS],
            ),
        ];
        for (name, tables) in planted {
            assert!(!says(tables).is_empty(), "{}: {name}", ops[0].0);
        }
    }
}

/// The two ops are bound as a state is: the old state is the state's own node a step back, the new
/// one the same node now.
#[test]
fn the_old_and_the_new_state_are_one_node() {
    for ops in [gated_delta(), short_conv()] {
        let k = right(&ops);
        let of = |t: &TargetWire| (t.node.base.0, t.group.linear.constant);
        let inputs: Vec<_> = k.binding.inputs.iter().map(of).collect();
        assert_eq!(inputs[..2], [(9, -3), (1, -2)], "{}", ops[0].0);
        assert_eq!(
            k.binding.outputs.iter().map(of).collect::<Vec<_>>(),
            [(9, -2), (10, -2)],
            "{}",
            ops[0].0
        );
        let state = k
            .buffers
            .iter()
            .find(|b| b.role == "state")
            .expect("the store");
        assert_eq!(state.bytes, Some(STORE * 4 * ops[0].4), "{}", ops[0].0);
        assert!(!state.scratch && !state.persistent);
    }
}

/// A need without a store, a store of pages, one with room for several states a unit or for one of
/// another length, and an op order that the kernel does not have are refused.
#[test]
fn what_the_kernels_do_not_cover_is_refused() {
    let class = BatchBucketWire {
        requests: CLASS,
        tokens: CLASS,
    };
    for ops in [gated_delta(), short_conv()] {
        let own = store(&ops);
        let one = Some(own);
        assert!(built(&ops, one, class).is_ok());
        assert!(built(&ops, None, class).is_err(), "no store");
        assert!(
            built(&ops, Some(StateShapeWire { units: None, ..own }), class).is_err(),
            "a store of pages"
        );
        assert!(
            built(
                &ops,
                Some(StateShapeWire {
                    cells_per_unit: 2,
                    ..own
                }),
                class
            )
            .is_err(),
            "two states a unit"
        );
        let short = StateShapeWire {
            unit_stride_bytes: own.unit_stride_bytes - 4,
            ..own
        };
        assert!(
            built(&ops, Some(short), class).is_err(),
            "a unit one number too short"
        );
        let mut other = ops.clone();
        // The state from another node than itself, as if a request took another value for its own.
        other[0].3[0] = 8;
        assert!(
            built(&other, one, class).is_err(),
            "a state from another node"
        );
        let [first, second] = ops;
        assert!(
            built(&[second, first], one, class).is_err(),
            "the read before the state"
        );
    }
}
