//! **What each submitted record is, for its names**, and how many of the last ones only copy: a
//! draft pass may follow those ([`super::ExecutionState::propose`]).
use coral_runtime_execution::session::names::SubmittedAs;
use vstd::prelude::*;

verus! {

/// What a new record on the list is, as far as the count needs to know.
#[derive(Clone, Copy)]
pub(super) enum Noted {
    /// A step of token rows.
    Step,
    /// It only copies.
    Copy,
    /// Any other, or none.
    Other,
}

/// One entry for each invocation on the path's list, the number of copies at its end, and whether
/// the invocation before those is a step of batch tokens. This type alone guarantees that the last
/// two are right.
pub(crate) struct InvocationKinds {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    kinds: Ghost<Seq<SubmittedAs>>,
    copies: u64,
    step: bool,
}

impl View for InvocationKinds {
    type V = Seq<SubmittedAs>;

    closed spec fn view(&self) -> Seq<SubmittedAs> {
        self.kinds@
    }
}

impl InvocationKinds {
    /// The last `copies` records only copy, and the one before them is a step of token rows.
    #[verifier::type_invariant]
    spec fn right(self) -> bool {
        self.step ==> self.copies < self.kinds@.len() && self.kinds@[self.kinds@.len() - self.copies
            - 1] is Tokens && forall|k: int|
            self.kinds@.len() - self.copies <= k < self.kinds@.len() ==> (
            #[trigger] self.kinds@[k]) is Copies
    }

    /// The list `kinds`, of which nothing is known.
    pub(super) fn new(kinds: Ghost<Seq<SubmittedAs>>) -> (r: Self)
        ensures
            r@ == kinds@,
    {
        InvocationKinds { kinds, copies: 0, step: false }
    }

    /// The list is `now`, and its last record is `what`.
    pub(super) fn note(&mut self, now: Ghost<Seq<SubmittedAs>>, what: Noted)
        requires
            what is Copy ==> now@.len() > 0 && now@ == old(self)@.push(now@.last())
                && now@.last() is Copies,
            what is Step ==> now@.len() > 0 && now@.last() is Tokens,
        ensures
            final(self)@ == now@,
    {
        proof {
            use_type_invariant(&*self);
        }
        let (copies, step) = match what {
            Noted::Copy if self.copies < u64::MAX => (self.copies + 1, self.step),
            Noted::Copy | Noted::Other => (0, false),
            Noted::Step => (0, true),
        };
        *self = InvocationKinds { kinds: now, copies, step };
    }

    /// How many records follow the last step of batch tokens, if all of them only copy. `None`:
    /// another record followed that step, or there is no such step.
    pub(super) fn copies(&self) -> (n: Option<u64>)
        ensures
            n matches Some(n) ==> n < self@.len() && self@[self@.len() - n - 1] is Tokens && forall|
                k: int,
            |
                self@.len() - n <= k < self@.len() ==> (#[trigger] self@[k]) is Copies,
    {
        proof {
            use_type_invariant(self);
        }
        if self.step {
            Some(self.copies)
        } else {
            None
        }
    }
}

} // verus!
