//! Layers that carry a state from step to step: a short causal convolution, and the gated delta
//! rule. A state is a value of the graph. One operator computes a step's state from the state of
//! the step before, and another computes the layer's output, so a kernel that does both in one
//! launch has both operators in its contract's body. Every operator here works on one token.
//!
//! **The step that starts a request has no step before it: its state input has no member, and that
//! means zeros.** At every other step the state input must have a member. The operators do not
//! check that. It follows from the graph, which reads the state through the window `1..2`: that
//! window is empty only at a request's first step (`window_steps`, `core/spec/src/model/graph.rs`),
//! and a contract's port has exactly the window's members (`members_exact`,
//! `core/spec/src/execution/kernel_contract.rs`).
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

pub mod conv;
pub mod delta;
pub mod examples;

verus! {

/// The input is one tensor of `len`.
// verus-lint: allow(no-new-open-spec): the shape of an input
pub open spec fn holds(x: Seq<Tensor>, len: nat) -> bool {
    x.len() == 1 && x[0].len() == len
}

/// The state a step starts from: what the step before left, or zeros where there is none.
// verus-lint: allow(no-new-open-spec): what a missing state means
pub open spec fn state_or_zeros(x: Seq<Tensor>, len: nat) -> Tensor {
    if x.len() == 1 {
        x[0]
    } else {
        Seq::new(len, |i: int| 0real)
    }
}

/// A state input has the length of the state, or no member.
// verus-lint: allow(no-new-open-spec): the shape of a state input
pub open spec fn state_fits(x: Seq<Tensor>, len: nat) -> bool {
    x.len() == 0 || holds(x, len)
}

} // verus!
