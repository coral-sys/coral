//! The check of a whole step whose kernel stores the step's rows itself into a pool with two key
//! heads, by a scale of its own: neither its attention nor the pool that comes back owes anything,
//! and a kernel that is not listed as one that stores is refused of both. A step through a window
//! is another matter.
use super::attended::{step_of, tables_said, ROWS, TABLED};
use super::attention::{C, D, G, H, M, P};
use super::by_hand::Hand;
use super::own_rows::BY;
use crate::calls::believed::sighted::{WINDOWED_READINGS, WINDOWED_STORINGS};
use crate::calls::believed::STORINGS;
use crate::calls::{CallRole, Generation, PinnedCall, PinnedCalls};
use crate::checked::unit::Unchecked;
use crate::ir::Element::{self, Bf16, I32, U16};
use crate::ir::Type;

/// Gemma 3's divisor, which the listed texts have.
const DIVISOR: u64 = 168;

/// The kernel for the pool as it lies, whose made-up text has this digest.
fn kernels(sha256: [u8; 32]) -> PinnedCalls {
    let ty = |element: Element, shape: &[usize]| Type {
        element,
        shape: shape.iter().map(|n| *n as u64).collect(),
    };
    let (row, new) = (ty(Bf16, &[ROWS, H, D]), ty(Bf16, &[ROWS, G, D]));
    let pool = ty(U16, &[P, C, 2, G, D]);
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
        constants: vec![
            ("score_scale_squared".into(), 1, DIVISOR),
            ("window".into(), 0, 1),
            ("keys_before_values".into(), 1, 1),
        ],
    };
    PinnedCalls::of(Generation::V6e, vec![call])
}

/// The digest of a listed text that sees all of a request.
fn whole(list: &[crate::calls::believed::sighted::Sighted]) -> [u8; 32] {
    let entry = list.iter().find(|s| s.window == 0);
    entry.expect("a listed text").sha256
}

fn step() -> Hand {
    step_of(true, [G, D], Some(DIVISOR))
}

/// What the check has against the step, held against `asked`.
fn against(asked: &Hand, sha256: [u8; 32]) -> Vec<Unchecked> {
    step().checked_with(asked, 1, &kernels(sha256), |_| {})
}

#[test]
fn a_storing_kernel_with_two_key_heads_owes_nothing() {
    assert_eq!(against(&step(), whole(&WINDOWED_STORINGS)), []);
}

/// By the digest of a kernel that only reads, of one with a single key head, of none, and of one
/// that sees through a window: the last is a text for another attention than the words ask for.
#[test]
fn a_kernel_that_is_not_listed_for_it_is_refused() {
    let through = WINDOWED_STORINGS.iter().find(|s| s.window > 0);
    let through = through.expect("a text with a window").sha256;
    for sha256 in [
        whole(&WINDOWED_READINGS),
        STORINGS[0].sha256,
        [0; 32],
        through,
    ] {
        let said = against(&step(), sha256);
        let node = said.iter().any(|x| matches!(x, Unchecked::Node(..)));
        let pool = said.iter().any(|x| !matches!(x, Unchecked::Node(..)));
        assert!(node && pool, "{said:?}");
    }
}

/// Each fact of the slots and of the tables has to stand in the contract.
#[test]
fn a_contract_that_leaves_a_fact_out_is_refused() {
    for gone in BY.facts().iter().chain(&tables_said()) {
        let mut asked = step();
        asked.event().int_pre.retain(|f| f != gone);
        assert_ne!(against(&asked, whole(&WINDOWED_STORINGS)), [], "{gone:?}");
    }
}

/// The contract asks for the keys where the kernel put the values.
#[test]
fn the_other_half_of_the_pool_is_refused() {
    let mut asked = step();
    let of = |h: &Hand, half: usize| h.contract.outputs[1 + half].source.clone();
    let (keys, values) = (of(&asked, 0), of(&asked, 1));
    assert_ne!(keys, values);
    asked.contract.outputs[1].source = values;
    asked.contract.outputs[2].source = keys;
    let said = against(&asked, whole(&WINDOWED_STORINGS));
    let outputs = said.iter();
    let outputs = outputs.filter(|x| matches!(x, Unchecked::Output(1 | 2, _)));
    assert_eq!(outputs.count(), 2, "{said:?}");
}
