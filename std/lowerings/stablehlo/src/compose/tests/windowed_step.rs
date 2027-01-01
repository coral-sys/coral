//! A whole step whose one pinned kernel stores the rows and attends through a window, over a pool
//! with two key heads whose front pages may have left: an honest step owes nothing, neither of its
//! rows nor of its pool, and each lie is refused. A lie is planted in the contract that the text is
//! held against, which is the same as one in the text.
use super::super::view::{linear, sum};
use super::attention::{C, D, G, H, P};
use super::by_hand::{Hand, REQUESTS};
use super::own_rows::{of_request, KV};
use super::paged_window::{By, BY, OTHER, ROWS, TABLED};
use super::stores::{store_pairs, Order};
use crate::calls::believed::sighted::{WINDOWED_READINGS, WINDOWED_STORINGS};
use crate::calls::{CallRole, Generation, PinnedCall, PinnedCalls};
use crate::checked::unit::Unchecked;
use crate::ir::Element::{self, Bf16, I32, I64, U16};
use crate::ir::Type;
use crate::layout::MeshShape;
use coral_plan_schema::data::*;

/// The tables of the step, whose rows see what the listed kernels show them.
const OWN: By = By { sees: 1024, ..BY };

/// A step of so many rows, over a pool of so many pages.
#[derive(Clone, Copy)]
pub(super) struct Step {
    pub rows: usize,
    pub pages: usize,
    pub by: By,
}

/// The small one.
pub(super) const SMALL: Step = Step {
    rows: ROWS,
    pages: P,
    by: OWN,
};
/// The attention among the body's nodes.
pub(super) const NODE: usize = 2;
/// The number whose root divides the scores.
pub(super) const DIVISOR: u64 = 168;

/// The digest of a listed kernel that stores and sees so many positions, 0 for all.
pub(super) fn listed(window: u64) -> [u8; 32] {
    let of = WINDOWED_STORINGS.iter().find(|s| s.window == window);
    of.expect("a listed kernel").sha256
}

impl Step {
    /// The kernel for the step: a made-up text under this digest, by which alone the check goes.
    pub(super) fn kernel(&self, sha256: [u8; 32]) -> PinnedCall {
        let ty = |element: Element, shape: &[usize]| Type {
            element,
            shape: shape.iter().map(|n| *n as u64).collect(),
        };
        let Step { rows, pages, by } = *self;
        let (row, new) = (ty(Bf16, &[rows, H, D]), ty(Bf16, &[rows, G, D]));
        let pool = ty(U16, &[pages, C, 2, G, D]);
        PinnedCall {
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
                ty(I32, &[TABLED, by.lists]),
                ty(I32, &[TABLED]),
                ty(I32, &[TABLED + 1]),
            ],
            outputs: vec![row, pool],
            constants: vec![
                ("score_scale_squared".into(), 1, DIVISOR),
                ("window".into(), by.sees as u64, 1),
                ("keys_before_values".into(), 1, 1),
            ],
        }
    }

    /// That the pages from a request's first listed one on fit its row of the table. The program
    /// that is written asks it, the check does not.
    fn fits(&self) -> AssertWire {
        let words = [
            (-1, of_request(self.by.whole, 0, 0)),
            (C as i64, of_request(self.by.first, 0, 0)),
        ];
        AssertWire::AllHold {
            rank: 1,
            bounds: vec![linear(0, &[(1, REQUESTS)])],
            guards: vec![],
            conclusion: sum((C * self.by.lists) as i64, &[], &words),
        }
    }

    /// Twice each key row and each value row are stored, and the queries attend over them too.
    pub(super) fn hand(&self) -> Hand {
        let Step { rows, pages, by } = *self;
        let size = |n: usize| n as u64;
        let mut h = Hand::new(rows as i64, 0);
        h.params[2] = (1, pages as i64);
        // How many requests the table of pages has: that they are all of them is a fact of its own.
        h.params.push((1, TABLED as i64));
        let q = h.array(Bf16, &[size(rows), size(H * D)]);
        let k = h.array(U16, &[size(rows), size(KV)]);
        let v = h.array(U16, &[size(rows), size(KV)]);
        let own = [
            h.array(U16, &[size(pages), size(C), 2, size(G), size(D)]),
            h.array(I32, &[size(TABLED), size(by.lists)]),
            h.array(I32, &[size(TABLED)]),
            h.array(I32, &[size(TABLED) + 1]),
            h.array(I64, &[size(rows)]),
        ];
        assert_eq!(own, [by.pool, by.table, by.listed, by.starts, by.slots]);
        let out = h.array(Bf16, &[size(rows), size(H * D)]);
        let query = h.row(q, Bf16, (H * D) as i64);
        let made = [k, v].map(|x| {
            let row = h.row(x, Bf16, KV as i64);
            h.node(
                "coral/add",
                &[size(KV), 2, 0],
                &[row.clone(), row],
                KV as i64,
            )
        });
        let mut args = vec![query];
        for (half, node) in (0..).zip(&made) {
            let OperandWire::Body(body) = node else {
                panic!("a node");
            };
            h.contract.inputs.push(by.old(half));
            args.push(OperandWire::Extended {
                init: h.contract.inputs.len() as u64 - 1,
                body: *body,
                count: by.count(),
                own: OwnItemsWire::up_to_reader(),
            });
        }
        let words = [
            1,
            size(H),
            size(G),
            size(D),
            2,
            size(by.sees),
            0,
            0,
            DIVISOR,
        ];
        let seen = h.node("coral/attention-scaled", &words, &args, (H * D) as i64);
        h.store(out, Bf16, (H * D) as i64, seen);
        store_pairs(&mut h, by.pool, by.slots, made, Order::Runs);
        h.event().int_pre.extend(by.facts());
        h.event().int_pre.push(self.fits());
        h
    }
}

fn kernels_with(sha256: [u8; 32]) -> PinnedCalls {
    PinnedCalls::of(Generation::V6e, vec![SMALL.kernel(sha256)])
}

fn kernels() -> PinnedCalls {
    kernels_with(listed(OWN.sees as u64))
}

fn step() -> Hand {
    SMALL.hand()
}

/// What the check has against the step, held against another contract.
fn against(change: impl FnOnce(&mut Hand)) -> Vec<Unchecked> {
    let h = step();
    let mut asked = h.clone();
    change(&mut asked);
    h.checked_with(&asked, 1, &kernels(), |_| {})
}

/// The attention's node is refused in these words.
fn node_refused(said: &[Unchecked], why: &str) -> bool {
    let of = |x: &Unchecked| matches!(x, Unchecked::Node(NODE, no) if no.contains(why));
    said.iter().any(of)
}

/// The pool that comes back is.
fn pool_refused(said: &[Unchecked], why: &str) -> bool {
    let of = |x: &Unchecked| matches!(x, Unchecked::Rest(_, no) if no.contains(why));
    said.iter().any(of)
}

#[test]
fn a_step_that_stores_and_attends_through_a_window_is_taken() {
    let (h, mesh) = (step(), MeshShape { chips: 1 });
    let made = crate::emit(&h.deployment(), 0, 0, &h.arrays, mesh, &kernels()).expect("a step");
    let roles: Vec<CallRole> = made.calls.iter().map(|c| c.role).collect();
    assert_eq!(roles, [CallRole::AttendPaged], "the step has the one call");
    assert_eq!(against(|_| {}), []);
}

/// The attention rests on each fact, and the pool on all but those of the window.
#[test]
fn a_contract_that_leaves_a_fact_out_is_refused() {
    let without = |gone: &AssertWire| {
        let said = against(|h| h.event().int_pre.retain(|f| f != gone));
        assert!(node_refused(&said, "a contract that"), "{gone:?}: {said:?}");
        said
    };
    for gone in OWN.of_requests().iter().chain(&OWN.of_places()) {
        let said = without(gone);
        assert!(pool_refused(&said, "a contract that"), "{gone:?}: {said:?}");
    }
    for gone in &OWN.of_window() {
        without(gone);
    }
}

/// The ports count the pages that left by another table than the facts, or see one position less.
#[test]
fn ports_of_another_window_are_refused() {
    let ports = |by: By| {
        against(|h| {
            for (half, port) in (0..).zip(h.contract.inputs.iter_mut().filter(|p| p.pin.is_some()))
            {
                *port = by.old(half);
            }
        })
    };
    assert_eq!(ports(OWN), []);
    let left = ports(By {
        first: OTHER,
        ..OWN
    });
    assert!(
        node_refused(&left, "") && pool_refused(&left, ""),
        "{left:?}"
    );
    let narrow = ports(By { sees: 1023, ..OWN });
    assert!(node_refused(&narrow, ""), "{narrow:?}");
}

/// The contract asks for the keys where the kernel put the values, or for the pool elsewhere.
#[test]
fn another_place_of_the_stored_rows_is_refused() {
    let said = against(|h| {
        let (keys, values) = {
            let of = |half: usize| h.contract.outputs[1 + half].source.clone();
            (of(0), of(1))
        };
        assert_ne!(keys, values);
        h.contract.outputs[1].source = values;
        h.contract.outputs[2].source = keys;
    });
    let outputs = said
        .iter()
        .filter(|x| matches!(x, Unchecked::Output(1 | 2, _)));
    assert_eq!(outputs.count(), 2, "{said:?}");
    let said = against(|h| {
        let ArgWire::Ptr { offset, .. } = &mut h.launch().args[OWN.pool.0 as usize] else {
            panic!("a pointer");
        };
        offset.linear.constant += (4 * KV) as i64;
    });
    assert!(pool_refused(&said, ""), "{said:?}");
}

/// A listed kernel that sees the whole text is none for this step, and of one that is not listed,
/// or listed as one that only reads, nothing is believed: neither its rows nor its pool are taken.
#[test]
fn a_kernel_with_another_digest_is_refused() {
    let h = step();
    let mut changed = listed(OWN.sees as u64);
    changed[31] ^= 1;
    let reads = WINDOWED_READINGS[0].sha256;
    for sha256 in [listed(0), [0; 32], changed, reads] {
        let said = h.checked_with(&h, 1, &kernels_with(sha256), |_| {});
        let pool = said.iter().any(|x| !matches!(x, Unchecked::Node(..)));
        assert!(node_refused(&said, "") && pool, "{said:?}");
    }
}
