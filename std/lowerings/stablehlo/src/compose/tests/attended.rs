//! The check of an attention node whose text calls a pinned kernel behind the step's own store: an
//! honest step is taken, and each lie about it is refused by its name. A lie is planted in the
//! contract that the text is held against, which is the same as one in the text.
use super::super::view::{linear, sum, word};
use super::attention::{port, C, H, M, P};
use super::by_hand::{dim, plain, Hand, LIVE, PAGES, REQUESTS};
use super::own_rows::{of_request, By, BY};
use super::stores::{store_pairs_of, Order};
use crate::calls::believed::{READINGS, STORINGS};
use crate::calls::{CallRole, Generation, PinnedCall, PinnedCalls};
use crate::checked::unit::{SeenAs, Unchecked, WhoHasWhat};
use crate::ir::Element::{self, Bf16, I32, I64, U16};
use crate::ir::Type;
use crate::layout::MeshShape;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;

pub(super) const ROWS: usize = 4;
/// Numbers of a head: what the listed kernels take.
pub(super) const D: usize = READINGS[0].divisor as usize;
/// Requests that the tables have.
pub(super) const TABLED: usize = 2;
/// How many requests the table of pages has, a parameter of the plan.
const HELD: VarWire = VarWire::Param(ParamIxWire(3));
/// The attention among the body's nodes.
const NODE: usize = 2;

/// The kernel for the step, on chips of `generation`.
fn kernels(generation: Generation) -> PinnedCalls {
    kernels_of(generation, READINGS[0].sha256, D)
}

/// The same under this digest, for heads of `d` numbers, by the scale that goes with them.
fn kernels_of(generation: Generation, sha256: [u8; 32], d: usize) -> PinnedCalls {
    let ty = |element: Element, shape: &[usize]| Type {
        element,
        shape: shape.iter().map(|n| *n as u64).collect(),
    };
    let row = ty(Bf16, &[ROWS, H, d]);
    let call = PinnedCall {
        role: CallRole::AttendPagedRead,
        generation,
        name: "attend".into(),
        text: String::new(),
        // A made-up text under a listed digest: the check goes by the digest alone.
        sha256,
        inputs: vec![
            row.clone(),
            ty(U16, &[P, C, 1, 2, d]),
            ty(I32, &[TABLED, M]),
            ty(I32, &[TABLED]),
            ty(I32, &[TABLED + 1]),
        ],
        outputs: vec![row],
        constants: vec![("score_scale_squared".into(), 1, d as u64)],
    };
    PinnedCalls::of(generation, vec![call])
}

/// `0 <= conclusion` at each point below the bounds.
fn always(bounds: Vec<LinearWire>, conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards: vec![],
        conclusion,
    }
}

/// What the contract says of the tables beside `BY.facts()`, as `rows_by_request`, `lengths` and
/// the reader of the page table write it.
pub(super) fn tables_said() -> Vec<AssertWire> {
    let first =
        |more: i64, terms: &[(i64, VarWire)]| word(BY.starts, WordKindWire::I32, more, terms);
    let all = || vec![linear(TABLED as i64, &[])];
    let mut said = vec![];
    for sign in [1, -1] {
        said.push(always(vec![], sum(0, &[], &[(sign, first(0, &[]))])));
        for last in [first(0, &[(1, REQUESTS)]), first(TABLED as i64, &[])] {
            said.push(always(vec![], sum(0, &[(-sign, LIVE)], &[(sign, last)])));
        }
    }
    let (here, next) = (of_request(BY.starts, 0, 0), of_request(BY.starts, 1, 0));
    said.push(always(all(), sum(0, &[], &[(1, here.clone())])));
    said.push(always(all(), sum(0, &[], &[(1, next), (-1, here)])));
    let long = of_request(BY.lens, 0, 0);
    let most = (M * C) as i64;
    said.push(always(all(), sum(0, &[], &[(1, long.clone())])));
    said.push(always(all(), sum(most, &[], &[(-1, long)])));
    let live = vec![linear(0, &[(1, REQUESTS)])];
    said.push(always(live, sum(0, &[], &BY.before(0))));
    let listed = word(BY.table, WordKindWire::I32, 0, &[(1, dim(0))]);
    let words = || vec![linear(0, &[(M as i64, HELD)])];
    said.push(always(words(), sum(0, &[], &[(1, listed.clone())])));
    said.push(always(words(), sum(-1, &[(1, PAGES)], &[(-1, listed)])));
    let slot = word(BY.slots, WordKindWire::I64, 0, &[(1, dim(0))]);
    said.push(AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(0, &[(1, LIVE)])],
        guards: vec![sum(0, &[], &[(1, slot.clone())])],
        conclusion: sum(-1, &[(C as i64, PAGES)], &[(-1, slot)]),
    });
    said
}

/// A step of 4 rows and up to 2 requests: twice each key row and each value row are stored, and the
/// queries attend over them too; or, not `behind` the store, over the pool from before the step.
pub(super) fn step(behind: bool) -> Hand {
    step_of(behind, [1, D], None)
}

/// The same with `heads` key heads of `d` numbers, whose scores have the scale 1 / sqrt(`divisor`),
/// or that of a head's length.
pub(super) fn step_of(behind: bool, [heads, d]: [usize; 2], divisor: Option<u64>) -> Hand {
    let size = |n: usize| n as u64;
    let own_row = heads * d;
    let mut h = Hand::new(ROWS as i64, 0);
    h.params.push((TABLED as i64, TABLED as i64));
    let q = h.array(Bf16, &[size(ROWS), size(H * d)]);
    let k = h.array(U16, &[size(ROWS), size(own_row)]);
    let v = h.array(U16, &[size(ROWS), size(own_row)]);
    let own = By {
        pool: h.array(U16, &[size(P), size(C), 2, size(heads), size(d)]),
        table: h.array(I32, &[size(TABLED), size(M)]),
        lens: h.array(I32, &[size(TABLED)]),
        starts: h.array(I32, &[size(TABLED) + 1]),
        slots: h.array(I64, &[size(ROWS)]),
    };
    assert_eq!((own.pool, own.tables()), (BY.pool, BY.tables()));
    assert_eq!(own.slots, BY.slots);
    let out = h.array(Bf16, &[size(ROWS), size(H * d)]);
    let query = h.row(q, Bf16, (H * d) as i64);
    let made = [k, v].map(|x| {
        let row = h.row(x, Bf16, own_row as i64);
        let of = [size(own_row), 2, 0];
        h.node("coral/add", &of, &[row.clone(), row], own_row as i64)
    });
    let mut args = vec![query];
    for (half, node) in (0..).zip(&made) {
        let OperandWire::Body(body) = node else {
            panic!("a node");
        };
        let old = if behind {
            BY.old_of(half, [heads, d])
        } else {
            port(BY.pool, BY.tables(), [heads, d], half, false)
        };
        h.contract.inputs.push(old);
        let init = h.contract.inputs.len() as u64 - 1;
        args.push(if behind {
            OperandWire::Extended {
                init,
                body: *body,
                count: BY.count(),
                own: OwnItemsWire::up_to_reader(),
            }
        } else {
            OperandWire::Input(init)
        });
    }
    let mut words = vec![1, size(H), size(heads), size(d), 0, 0, 0, 0];
    words.extend(divisor);
    let id = match divisor {
        Some(_) => "coral/attention-scaled",
        None => "coral/attention",
    };
    let seen = h.node(id, &words, &args, (H * d) as i64);
    h.store(out, Bf16, (H * d) as i64, seen);
    let own = [heads as i64, d as i64];
    store_pairs_of(&mut h, BY.pool, BY.slots, made, Order::Runs, own);
    h.event().int_pre.extend(BY.facts());
    h.event().int_pre.extend(tables_said());
    h
}

/// What the check has against the nodes of `made`, held against `asked`.
fn against(made: &Hand, asked: &Hand) -> Vec<(usize, &'static str)> {
    against_on(Generation::V5e, made, asked)
}

/// The same of the text for chips of `generation`.
fn against_on(generation: Generation, made: &Hand, asked: &Hand) -> Vec<(usize, &'static str)> {
    let said = made.checked_with(asked, 1, &kernels(generation), |_| {});
    let nodes = said.into_iter().filter_map(|x| match x {
        Unchecked::Node(b, why) => Some((b, why)),
        _ => None,
    });
    nodes.collect()
}

/// The change is refused at the attention, in these words.
fn refused(why: &str, change: impl FnOnce(&mut Hand)) {
    let h = step(true);
    let mut asked = h.clone();
    change(&mut asked);
    let said = against(&h, &asked);
    assert!(
        said.iter().any(|(b, x)| *b == NODE && x.contains(why)),
        "{why}: {said:?}"
    );
}

#[test]
fn an_honest_step_is_taken() {
    let h = step(true);
    assert_eq!(against(&h, &h), vec![]);
}

/// On v6e the store promises the compiler that all places differ, and the attention reads behind
/// it.
#[test]
fn an_attention_behind_a_store_that_promises_is_taken() {
    let h = step(true);
    let promises = |generation| {
        let mesh = MeshShape { chips: 1 };
        let calls = kernels(generation);
        let made = crate::emit(&h.deployment(), 0, 0, &h.arrays, mesh, &calls).expect("a step");
        let text = String::from_utf8(made.text()).expect("a text");
        text.matches("unique_indices = true").count()
    };
    assert_eq!([Generation::V5e, Generation::V6e].map(promises), [0, 1]);
    assert_eq!(against_on(Generation::V6e, &h, &h), vec![]);
}

/// The text reads the pool as it was before the step, and the contract asks for the step's rows.
#[test]
fn an_attention_over_the_pool_from_before_the_step_is_refused() {
    let (old, asked) = (step(false), step(true));
    let said = against(&old, &asked);
    let why = "an attention over a pool that no store of the step left";
    assert_eq!(said, vec![(NODE, why)]);
}

#[test]
fn other_rows_than_those_that_the_contract_goes_on_with_are_refused() {
    fn args(h: &mut Hand) -> &mut Vec<OperandWire> {
        &mut h.contract.body[NODE].args
    }
    // Values for keys: the nodes exchanged, the ports exchanged, and both.
    refused("the store has other rows", |h| {
        let [_, OperandWire::Extended { body: k, .. }, OperandWire::Extended { body: v, .. }] =
            &mut args(h)[..]
        else {
            panic!("two that go on");
        };
        std::mem::swap(k, v);
    });
    refused("stand elsewhere in the pool", |h| {
        let [_, OperandWire::Extended { init: k, .. }, OperandWire::Extended { init: v, .. }] =
            &mut args(h)[..]
        else {
            panic!("two that go on");
        };
        std::mem::swap(k, v);
    });
    refused("stand elsewhere in the pool", |h| args(h).swap(1, 2));
    // The step's own rows left out.
    refused("do not go on with the step's own rows", |h| {
        let args = args(h);
        if let OperandWire::Extended { init, .. } = args[2] {
            args[2] = OperandWire::Input(init);
        }
    });
}

/// The launch hands the program another array than the one that the contract names.
#[test]
fn another_array_is_refused() {
    let further = |h: &mut Hand, buffer: u64, by: i64| {
        let ArgWire::Ptr { offset, .. } = &mut h.launch().args[buffer as usize] else {
            panic!("a pointer");
        };
        offset.linear.constant += by;
    };
    let position = (4 * D) as i64;
    // Another layer's pool, or the pool a position on.
    refused("", |h| {
        let ArgWire::Ptr { buffer, .. } = &mut h.launch().args[BY.pool.0 as usize] else {
            panic!("a pointer");
        };
        buffer.0 += 90;
    });
    refused("elsewhere", |h| further(h, BY.pool.0, position));
    // Another request's length, first row and pages, and another row's slot.
    refused("", |h| further(h, BY.lens.0, 4));
    refused("", |h| further(h, BY.starts.0, 4));
    refused("", |h| further(h, BY.table.0, (4 * M) as i64));
    refused("a contract that", |h| further(h, BY.slots.0, 8));
}

/// Each fact that the call and the store rest on has to stand in the contract.
#[test]
fn a_contract_that_leaves_a_fact_out_is_refused() {
    let all: Vec<AssertWire> = BY.facts().into_iter().chain(tables_said()).collect();
    for gone in &all {
        refused("a contract that", |h| {
            h.event().int_pre.retain(|f| f != gone)
        });
    }
    // One place more than the fact says, in its sum and in its guards.
    for (n, fact) in all.iter().enumerate() {
        for by in [1, -1] {
            refused("a contract that", |h| {
                let of_it = |f: &&mut AssertWire| **f == *fact;
                match h.event().int_pre.iter_mut().find(of_it) {
                    Some(AssertWire::AllHold { conclusion, .. }) => {
                        conclusion.linear.constant += by;
                    }
                    Some(AssertWire::Distinct { guards, .. }) => guards[0].linear.constant += by,
                    Some(AssertWire::Apart { right, .. }) => right.guards[0].linear.constant += by,
                    _ => panic!("fact {n}"),
                }
            });
        }
    }
}

#[test]
fn another_attention_is_refused() {
    refused("another operator", |h| h.ops[NODE].attributes[1] += 1);
    // A window is another operator.
    refused("another operator", |h| h.ops[NODE].attributes[5] = 2);
    refused("another value than", |h| {
        let query = OperandWire::Body(0);
        h.contract.body[NODE].args[0] = query;
    });
    refused("", |h| h.contract.body[NODE].len = plain(D as i64, &[]));
}

/// A walk that says of the keys' node, or of the values', that it is all chips' parts of its value:
/// then the node is not what the store has, and the attention may not take it for that.
#[test]
fn keys_and_values_that_no_operation_makes_are_refused() {
    let h = step(true);
    let goes_on = |a: &OperandWire| matches!(a, OperandWire::Extended { .. });
    let has_two = |n: &BodyNodeWire| n.args.iter().filter(|a| goes_on(a)).count() == 2;
    let at = h.contract.body.iter().position(has_two);
    let at = at.expect("an attention over keys and values");
    for a in [1, 2] {
        let OperandWire::Extended { body, .. } = h.contract.body[at].args[a].clone() else {
            panic!("keys or values that go on over the items");
        };
        let lie = |who: &mut WhoHasWhat| who.nodes[body as usize].at.of = SeenAs::PartsOfAll;
        let said = h.checked_with(&h, 1, &kernels(Generation::V5e), lie);
        let why = Unchecked::Node(at, "keys or values that no operation makes");
        assert!(said.contains(&why), "{a}: {said:?}");
    }
}

/// Of a kernel that is not listed nothing is believed, so an attention that calls one is refused,
/// with the types and the scale of a listed one: another text, or a listed one for another role.
#[test]
fn an_attention_by_a_kernel_that_is_not_listed_is_refused() {
    let h = step(true);
    let own = kernels(Generation::V5e).all()[0].clone();
    let mut further = own.sha256;
    further[31] ^= 1;
    for sha256 in [[0; 32], further, STORINGS[0].sha256] {
        let calls = PinnedCalls::of(
            Generation::V5e,
            vec![PinnedCall {
                sha256,
                ..own.clone()
            }],
        );
        let said = h.checked_with(&h, 1, &calls, |_| {});
        let why = Unchecked::Node(NODE, "a pinned kernel that is not listed");
        assert_eq!(said, [why]);
    }
}

/// A listed digest names a text for heads of 128 numbers. Called with others, by the scale that
/// goes with those, nothing is believed of it.
#[test]
fn a_listed_kernel_with_heads_of_another_length_is_refused() {
    for d in [3, 64, 256] {
        let h = step_of(true, [1, d], None);
        let calls = kernels_of(Generation::V5e, READINGS[0].sha256, d);
        let said = h.checked_with(&h, 1, &calls, |_| {});
        let why = Unchecked::Node(NODE, "a pinned kernel that is not listed");
        assert_eq!(said, [why], "{d}");
    }
}
