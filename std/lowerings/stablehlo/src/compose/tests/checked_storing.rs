//! The check of the pool that a pinned kernel gives back which stores the step's rows itself: an
//! honest step owes nothing of its bytes and of its keys and values, and each lie about the pool is
//! refused by its name. A lie is planted in the contract that the text is held against, which is
//! the same as one in the text. The attention's own node is another matter ([`super::attended`]).
use super::attended::{step, step_of, tables_said, D, ROWS, TABLED};
use super::attention::{C, H, M, P};
use super::by_hand::Hand;
use super::own_rows::BY;
use crate::calls::believed::{READINGS, STORINGS};
use crate::calls::{CallRole, Generation, PinnedCall, PinnedCalls};
use crate::checked::unit::text::{check_text, TextRefusal};
use crate::checked::unit::Unchecked;
use crate::ir::Element::{self, Bf16, I32, U16};
use crate::ir::Type;
use crate::layout::MeshShape;
use coral_plan_schema::data::*;

/// The kernel that stores the step's rows and attends over the pool behind them.
fn kernels() -> PinnedCalls {
    // A made-up text under a listed digest: the check goes by the digest alone.
    kernels_with(STORINGS[0].sha256)
}

/// The same, whose text has this digest.
fn kernels_with(sha256: [u8; 32]) -> PinnedCalls {
    kernels_of(sha256, D)
}

/// The same for heads of `d` numbers, by the scale that goes with them.
fn kernels_of(sha256: [u8; 32], d: usize) -> PinnedCalls {
    let ty = |element: Element, shape: &[usize]| Type {
        element,
        shape: shape.iter().map(|n| *n as u64).collect(),
    };
    let (row, new) = (ty(Bf16, &[ROWS, H, d]), ty(Bf16, &[ROWS, 1, d]));
    let pool = ty(U16, &[P, C, 1, 2, d]);
    let call = PinnedCall {
        role: CallRole::AttendPaged,
        generation: Generation::V6e,
        name: "store_and_attend".into(),
        text: String::new(),
        sha256,
        inputs: vec![
            row.clone(),
            new.clone(),
            new,
            pool.clone(),
            ty(I32, &[TABLED, M]),
            ty(I32, &[TABLED]),
            ty(I32, &[TABLED + 1]),
        ],
        outputs: vec![row, pool],
        constants: vec![("score_scale_squared".into(), 1, d as u64)],
    };
    PinnedCalls::of(Generation::V6e, vec![call])
}

/// What the check has against the results and the outputs of the step, held against `asked`.
fn against(made: &Hand, asked: &Hand) -> Vec<Unchecked> {
    let all = made.checked_with(asked, 1, &kernels(), |_| {});
    let node = |x: &Unchecked| matches!(x, Unchecked::Node(..));
    all.into_iter().filter(|x| !node(x)).collect()
}

/// The change is refused of the pool that comes back, in these words.
fn refused(why: &str, change: impl FnOnce(&mut Hand)) {
    let h = step(true);
    let mut asked = h.clone();
    change(&mut asked);
    let said = against(&h, &asked);
    let named = |x: &Unchecked| matches!(x, Unchecked::Rest(_, no) if no.contains(why));
    assert!(said.iter().any(named), "{why}: {said:?}");
}

#[test]
fn the_pool_that_a_storing_kernel_gives_back_is_taken() {
    let h = step(true);
    let mesh = MeshShape { chips: 1 };
    let made = crate::emit(&h.deployment(), 0, 0, &h.arrays, mesh, &kernels()).expect("a step");
    let roles: Vec<CallRole> = made.calls.iter().map(|c| c.role).collect();
    assert_eq!(roles, [CallRole::AttendPaged], "the step has the one call");
    assert_eq!(against(&h, &h), []);
}

/// The kernel's second result lies in another buffer than the pool that the contract names, or a
/// position further on in it.
#[test]
fn a_second_result_that_is_not_the_contracts_pool_is_refused() {
    refused("no number of the launch counts", |h| {
        let ArgWire::Ptr { buffer, .. } = &mut h.launch().args[BY.pool.0 as usize] else {
            panic!("a pointer");
        };
        buffer.0 += 90;
    });
    refused("", |h| {
        let ArgWire::Ptr { offset, .. } = &mut h.launch().args[BY.pool.0 as usize] else {
            panic!("a pointer");
        };
        offset.linear.constant += (4 * D) as i64;
    });
}

/// The contract asks for the keys where the kernel put the values.
#[test]
fn the_other_half_of_the_pool_is_refused() {
    let h = step(true);
    let mut asked = h.clone();
    let of = |h: &Hand, half: usize| h.contract.outputs[1 + half].source.clone();
    let (keys, values) = (of(&h, 0), of(&h, 1));
    assert_ne!(keys, values);
    asked.contract.outputs[1].source = values;
    asked.contract.outputs[2].source = keys;
    let said = against(&h, &asked);
    let outputs = said
        .iter()
        .filter(|x| matches!(x, Unchecked::Output(1 | 2, _)));
    assert_eq!(outputs.count(), 2, "{said:?}");
}

/// The kernel finds a row's place by the tables, so the bytes of the pool rest on what the contract
/// says of these too, and not on the slots alone: each fact has to stand there.
#[test]
fn a_contract_that_leaves_a_fact_of_the_tables_out_is_refused() {
    for gone in BY.facts().iter().chain(&tables_said()) {
        refused("a contract that", |h| {
            h.event().int_pre.retain(|f| f != gone)
        });
    }
}

/// The step's own text, whose kernel has the digest of a text that nobody signed, or that of a
/// kernel which only reads: the call is refused by its number, whatever else is right. With the
/// digest of a signed kernel that stores it is not.
#[test]
fn a_call_of_another_digest_than_the_listed_ones_is_refused() {
    let h = step(true);
    let (of, mesh) = (h.deployment(), MeshShape { chips: 1 });
    let is_refused = |sha256: [u8; 32]| {
        let calls = kernels_with(sha256);
        let made = crate::emit_with_notes(&of, 0, 0, &h.arrays, mesh, &calls);
        let (made, who) = made.expect("a step");
        let text = made.module().text();
        let (ops, codecs) = (&of.policy.ops, &of.policy.codecs);
        let said = check_text(&text, made, &who, &of.contracts[0], ops, codecs);
        let other = |x: &TextRefusal| matches!(x, TextRefusal::OtherText(_));
        assert!(!said.iter().any(other), "{said:?}");
        said.contains(&TextRefusal::Unlisted(0))
    };
    let mut changed = STORINGS[0].sha256;
    changed[31] ^= 1;
    assert!(is_refused([0; 32]) && is_refused(changed));
    assert!(is_refused(READINGS[0].sha256));
    assert!(!is_refused(STORINGS[0].sha256));
}

/// The same of a kernel that stores: neither its rows nor its pool are taken when it is not listed,
/// or listed as one that only reads.
#[test]
fn a_store_by_a_kernel_that_is_not_listed_is_refused() {
    let h = step(true);
    let own = kernels().all()[0].clone();
    for sha256 in [[0; 32], READINGS[0].sha256] {
        let calls = PinnedCalls::of(
            Generation::V6e,
            vec![PinnedCall {
                sha256,
                ..own.clone()
            }],
        );
        let said = h.checked_with(&h, 1, &calls, |_| {});
        let why = "a pinned kernel that is not listed";
        let of = |x: &&Unchecked| matches!(x, Unchecked::Node(_, no) | Unchecked::Rest(_, no) | Unchecked::Output(_, no) if *no == why);
        let node = said.iter().any(|x| matches!(x, Unchecked::Node(..)));
        let pool = said.iter().any(|x| !matches!(x, Unchecked::Node(..)));
        assert!(
            node && pool && said.iter().filter(of).count() == said.len(),
            "{said:?}"
        );
    }
}

/// A listed digest names a text for heads of 128 numbers. Called with others, by the scale that
/// goes with those, nothing is believed of it: neither its rows nor its pool are taken.
#[test]
fn a_listed_kernel_that_stores_heads_of_another_length_is_refused() {
    for d in [3, 64, 256] {
        let h = step_of(true, [1, d], None);
        let said = h.checked_with(&h, 1, &kernels_of(STORINGS[0].sha256, d), |_| {});
        let why = "a pinned kernel that is not listed";
        let of = |x: &&Unchecked| matches!(x, Unchecked::Node(_, no) | Unchecked::Rest(_, no) | Unchecked::Output(_, no) if *no == why);
        let node = said.iter().any(|x| matches!(x, Unchecked::Node(..)));
        let pool = said.iter().any(|x| matches!(x, Unchecked::Rest(..)));
        assert!(
            node && pool && said.iter().filter(of).count() == said.len(),
            "{d}: {said:?}"
        );
    }
}
