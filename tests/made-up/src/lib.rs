//! **Kernels that a test puts in while it runs, as startup asks for them** ([`MadeUp`]). The trait
//! [`KernelDeclarations`] is asked of a type and not of a value, so what a test has put in is
//! reached by a type of its own: one that can be made from a [`Question`] and gives a
//! [`MadeUpAnswer`]. Nothing is known of an answer, so nothing is assumed of the test.
//!
//! No server has them: a root names the kernels of its own card.
#![forbid(unsafe_code)]
use coral_plan_ir::plugin::kernels::{DeclaredKernel, KernelDeclarations, PartAsked};
use std::marker::PhantomData;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// What startup asks for: a row of a kernel at sizes.
pub struct Question {
    /// The kernel's name; empty where only the target is asked for.
    pub name: String,
    /// The row.
    pub variant: u64,
    /// The sizes.
    pub args: Vec<i64>,
}

/// What a test answers.
pub struct MadeUpAnswer {
    /// The backend string of its devices.
    pub target: &'static str,
    /// What it has declared of the row at the sizes; `None`: nothing.
    pub kernel: Option<DeclaredKernel>,
}

/// **The kernels of the test that answers as `A`.**
pub struct MadeUp<A> {
    /// Nobody has a value of it: the type alone is named.
    answers: PhantomData<A>,
}

/// What `A` answers.
fn answer<A: From<Question> + Into<MadeUpAnswer>>(
    name: &str,
    row: u64,
    args: &[i64],
) -> MadeUpAnswer {
    let asked = Question { name: name.to_owned(), variant: row, args: slice_to_vec(args) };
    <A as Into<MadeUpAnswer>>::into(<A as From<Question>>::from(asked))
}

impl<A: From<Question> + Into<MadeUpAnswer> + Send + Sync + 'static> KernelDeclarations for MadeUp<
    A,
> {
    fn target() -> &'static str {
        answer::<A>("", 0, &[]).target
    }

    /// Nothing is known of what a test answers.
    closed spec fn is_target(t: Seq<char>) -> bool {
        true
    }

    /// As `is_target`: with these kernels every contract counts as declared, so a proof about them
    /// says nothing of a declaration.
    closed spec fn answered(name: Seq<char>, row: u64, args: Seq<i64>, x: DeclaredKernel) -> bool {
        true
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        answer::<A>(name, row, args).kernel
    }

    /// No answer.
    // verus-lint: allow(bytes): a digest is bytes
    closed spec fn program_answered(
        parts: Seq<PartAsked>,
        inner: Seq<bool>,
        digest: Seq<u8>,
    ) -> bool {
        false
    }

    fn program(_parts: &[PartAsked], _inner: &[bool]) -> Option<Vec<u8>> {
        None
    }
}

} // verus!
