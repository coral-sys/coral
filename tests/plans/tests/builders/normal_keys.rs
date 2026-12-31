//! The key bytes (`coral_plan_devices::contract_bytes::key_bytes`) of a kernel's contract in its
//! sorted form (`coral_plan_schema::normal`): the order in which an author lists an event's reads,
//! writes, facts and predecessors, and the numbers the author gives buffers and parameters, change
//! no key; a changed contract has another one. Nine contracts of the MI210's catalog, as the served
//! Llama plans get them, and two made up from them: one whose last event has two predecessors, and
//! one whose last event reads six buffers that nothing else names.
use crate::served::{build_entry, Params, CODECS};
use coral_plan_devices::contract_bytes::key_bytes;
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_ir::ids::PlanIx;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::{BufferRoleWire, BuiltWire};
use coral_plan_schema::normal::normal;
use coral_plan_schema::place::{place, Placed};
use coral_test_plans::read::nothing;
use std::collections::BTreeMap;

/// More buffers than any of the contracts names.
const BUFFERS: u64 = 16;

/// The contracts, with the parameters at these numbers, each with its buffers on the second GPU.
fn contracts(params: Params) -> Vec<(&'static str, ContractWire, Vec<u64>)> {
    let one = |id, class, reads| {
        (
            id,
            build_entry(id, class, &[1], params, reads).contract,
            vec![],
        )
    };
    let joint = |id, class| {
        let built = build_entry(id, class, &[1, 2], params, &[&[100, 200]]);
        let second = built
            .buffers
            .iter()
            .filter(|b| b.rank == Some(1))
            .map(|b| b.buffer.0)
            .collect();
        (id, built.contract, second)
    };
    let pair = one(
        "vua_decode_bf16_qh16_g4_d128_p16_s16_r32",
        (8, 8),
        &[&[30, 31, 32]],
    );
    let mut three = pair.1.clone();
    three.events.push(EventWire {
        preds: vec![0, 1],
        ..pair.1.events[1].clone()
    });
    let mut six = pair.1.clone();
    let read = &pair.1.events[1].reads[0];
    let beside = |i| CellWire {
        buffer: BufferIxWire(i),
        ..read.cells[0].clone()
    };
    six.events[1].reads.extend([9, 11, 13].map(|i| ViewWire {
        cells: vec![beside(i), beside(i + 1)],
        ..read.clone()
    }));
    vec![
        one("ind_5727e995", (32, 32), &[&[30, 31], &[0, 32]]),
        one(
            "uattn_bf16_qh32_kvh8_d128_p16_r32",
            (32, 128),
            &[&[30, 31, 32]],
        ),
        one(
            "pfx_fwd_bf16_qh16_kvh4_d128_p16",
            (1, 256),
            &[&[30, 31, 32]],
        ),
        pair,
        ("the pair and a third event", three, vec![]),
        ("the pair and six buffers in pairs", six, vec![]),
        one(
            "kv_write_bf16_kvh8_d128_p16",
            (32, 32),
            &[&[31, 36, 37], &[20, 21]],
        ),
        joint("rccl_tree_all_reduce_sum_h4096_bf16", (32, 32)),
        joint(
            "rccl_tree_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128.rows",
            (8, 8),
        ),
        one("sample_bf16", (32, 64), &[&[30, 31, 32]]),
        one(
            "lt_l31_tp1_qkv",
            (32, 64),
            &[&[30, 31], &[30, 32], &[30, 33]],
        ),
    ]
}

/// The key bytes of `contract`, in a plan whose frame has [`BUFFERS`] buffers and four parameters.
/// The buffers `second` are on device 2, the others on device 1.
fn key(contract: ContractWire, second: &[u64]) -> Vec<u8> {
    let row = |list: &str, i: u64| RegisteredSpecWire {
        id: format!("coral.test/{list}-{i}"),
        attributes: vec![],
    };
    let mut d = nothing();
    d.policy.ops = (0..4).map(|i| row("op", i)).collect();
    d.policy.codecs = (0..CODECS.len() as u64).map(|i| row("codec", i)).collect();
    d.contracts = vec![contract];
    let tile = LinearWire {
        constant: 1 << 40,
        terms: vec![],
        stride_terms: vec![],
    };
    d.plans = vec![PlanWire {
        units: vec![],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameWire {
            params: vec![(0, 8193); 4],
            allocs: (0..BUFFERS)
                .map(|b| AllocWire {
                    device: 1 + u64::from(second.contains(&b)),
                    tiles: vec![tile.clone()],
                })
                .collect(),
            buffers: (0..BUFFERS)
                .map(|alloc| BufferWire {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    }];
    let d = deployment_of(d);
    key_bytes(&d, PlanIx(0), &d.contracts[0]).expect("a key")
}

fn sorted_key(contract: &ContractWire, second: &[u64]) -> Vec<u8> {
    key(normal(contract.clone()).expect("a sorted form"), second)
}

/// A fixed sequence of numbers (a linear congruence), so that a failure repeats.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }

    fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = self.below(i + 1);
            xs.swap(i, j);
        }
    }

    fn numbers<const N: usize>(&mut self) -> [u64; N] {
        let mut out = std::array::from_fn(|i| i as u64);
        self.shuffle(&mut out);
        out
    }
}

/// `contract` with buffer `i` numbered `numbers[i]`.
fn renumbered(contract: ContractWire, numbers: [u64; BUFFERS as usize]) -> ContractWire {
    let word_free = || AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let binding = BindingWire {
        body_nodes: vec![],
        item_group: word_free(),
        item_index: word_free(),
        inputs: vec![],
        outputs: vec![],
    };
    let role = |i| BufferRoleWire {
        buffer: BufferIxWire(i),
        role: String::new(),
        bytes: None,
        scratch: false,
        rank: None,
        persistent: false,
    };
    let built = BuiltWire {
        origin: None,
        contract,
        run_first: None,
        binding,
        buffers: (0..BUFFERS).map(role).collect(),
    };
    place(built, &numbers.map(|n| Placed::whole(BufferIxWire(n))))
        .expect("a place for every buffer")
        .0
}

#[test]
fn a_contract_written_in_another_order_has_the_same_key() {
    let mut dice = Dice(1);
    let written = contracts([0, 1, 2, 3]);
    let want: Vec<Vec<u8>> = written
        .iter()
        .map(|(_, c, second)| sorted_key(c, second))
        .collect();
    let mut moved = vec![0; written.len()];
    // Four parameters have 24 orders, and the contracts are built once for each that is drawn.
    let mut built = BTreeMap::new();
    for _ in 0..200 {
        let params = dice.numbers();
        let of = built.entry(params).or_insert_with(|| contracts(params));
        for (i, (name, mut c, second)) in of.clone().into_iter().enumerate() {
            for e in &mut c.events {
                dice.shuffle(&mut e.preds);
                dice.shuffle(&mut e.reads);
                dice.shuffle(&mut e.writes);
                dice.shuffle(&mut e.int_pre);
                dice.shuffle(&mut e.int_post);
            }
            let numbers = dice.numbers();
            let c = renumbered(c, numbers);
            let moved_second: Vec<u64> = second.iter().map(|b| numbers[*b as usize]).collect();
            assert!(
                sorted_key(&c, &moved_second) == want[i],
                "{name}: another key"
            );
            moved[i] += usize::from(key(c, &moved_second) != key(written[i].1.clone(), &second));
        }
    }
    // Without the sorted form nearly every copy has a key of its own.
    println!("copies of 200 whose own key differs: {moved:?}");
    assert!(moved.iter().all(|n| *n >= 100), "{moved:?}");
}

/// Every change below is one that a wrong contract could have; none may be lost with the order.
#[test]
fn a_changed_contract_has_another_key() {
    let mut changes = 0;
    for (name, c, second) in contracts([0, 1, 2, 3]) {
        let was = sorted_key(&c, &second);
        let mut check = |what: String, change: &dyn Fn(&mut ContractWire)| {
            let mut other = c.clone();
            change(&mut other);
            if other != c {
                changes += 1;
                assert!(
                    sorted_key(&other, &second) != was,
                    "{name}: {what} keeps the key"
                );
            }
        };
        for (j, e) in c.events.iter().enumerate() {
            for i in 0..e.int_pre.len() {
                check(format!("event {j} without fact {i}"), &|c| {
                    drop(c.events[j].int_pre.remove(i))
                });
                check(
                    format!("fact {i} of event {j}, one tighter"),
                    &|c| match &mut c.events[j].int_pre[i] {
                        AssertWire::AllHold { conclusion, .. } => conclusion.linear.constant -= 1,
                        AssertWire::Distinct { value, .. } => value.linear.constant -= 1,
                        AssertWire::Apart { left, .. } => left.value.linear.constant -= 1,
                        AssertWire::Stores { view, .. } => view.codec += 1,
                    },
                );
            }
            for i in 0..e.int_post.len() {
                check(format!("event {j} without exit fact {i}"), &|c| {
                    drop(c.events[j].int_post.remove(i))
                });
            }
            for (i, pred) in e.preds.iter().enumerate() {
                check(format!("event {j} without predecessor {i}"), &|c| {
                    c.events[j].preds.retain(|p| p != pred)
                });
            }
            for i in 0..e.reads.len() {
                check(format!("event {j} without read {i}"), &|c| {
                    drop(c.events[j].reads.remove(i))
                });
            }
            for i in 0..e.writes.len() {
                check(format!("event {j} without write {i}"), &|c| {
                    drop(c.events[j].writes.remove(i))
                });
            }
            for (k, l) in e.launches.iter().enumerate() {
                for i in 1..l.args.len() {
                    check(format!("slots {i} and the one before, swapped"), &|c| {
                        c.events[j].launches[k].args.swap(i - 1, i);
                    });
                }
                check("a wider grid".into(), &|c| {
                    c.events[j].launches[k].grid[0].linear.constant += 1
                });
            }
        }
        for i in 0..c.inputs.len() {
            check(format!("port {i}, one element more"), &|c| {
                c.inputs[i].view.bounds[2].constant += 1
            });
        }
        for i in 0..c.outputs.len() {
            check(format!("output {i}, one element more"), &|c| {
                c.outputs[i].view.bounds[2].constant += 1
            });
        }
        for i in (0..c.body.len()).filter(|i| c.body[*i].args.len() > 1) {
            check(format!("body node {i}, operands swapped"), &|c| {
                c.body[i].args.swap(0, 1)
            });
        }
    }
    println!("{changes} changes, each with another key");
    assert!(changes > 300, "{changes}");
}
