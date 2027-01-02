//! **Each question to a card asked once a plan.** A plan runs the same few kernels at the same
//! sizes in every layer, and what a card declares of a kernel, a row and sizes does not change: a
//! layer more asks nothing new. So the check of a plan keeps the answers that it was given
//! ([`KeptAnswers`]), each with the tokens of its contract and with what the kernel reads of its
//! own buffers (`reads_named`, which speaks of the declaration alone), and finds one by the
//! question itself.
#[cfg(verus_keep_ghost)]
use super::answers;
use super::asked;
use super::own_reads::{check_reads_named, OldRead};
#[cfg(verus_keep_ghost)]
use super::own_reads::reads_named;
use crate::contract_bytes::placed::{DeclaredTokens, OriginData};
use core::marker::PhantomData;
use coral_collections::same::same;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::plugin::kernels::{DeclaredKernel, KernelDeclarations};
use vstd::prelude::*;

verus! {

/// A kernel that a card declares, and its contract as tokens.
pub(super) struct SaidKernel {
    pub(super) kernel: DeclaredKernel,
    pub(super) tokens: DeclaredTokens,
    /// What it reads of its own buffers, asked once (`reads_named`).
    pub(super) reads: Result<(), OldRead>,
}

/// `a` is what `K` says to the question of `o`: a kernel that it answers, with the tokens of its
/// contract and whether it finds what it reads; or that there is none, of which nothing is claimed.
pub(super) open spec fn is_said<K: KernelDeclarations>(
    o: OriginData,
    a: Option<SaidKernel>,
) -> bool {
    a matches Some(x) ==> answers::<K>(o, x.kernel) && x.tokens.are_of(
        x.kernel.contract,
        x.kernel.for_value@,
    ) && (x.reads is Ok ==> reads_named(x.kernel))
}

/// Whether two origins ask a card the same: one kernel, one variant and the same sizes.
fn check_ask_alike(a: &OriginData, b: &OriginData) -> (r: bool)
    ensures
        r ==> a.name@ == b.name@ && a.variant == b.variant && a.args@ == b.args@,
{
    a.variant == b.variant && same(a.args.as_slice(), b.args.as_slice()) && same_text(
        a.name.as_str(),
        b.name.as_str(),
    )
}

/// The questions that `K` was asked, each with its answer.
pub(super) struct KeptAnswers<'a, K: KernelDeclarations> {
    of: Vec<(&'a OriginData, Option<SaidKernel>)>,
    kernels: PhantomData<K>,
}

impl<'a, K: KernelDeclarations> KeptAnswers<'a, K> {
    /// Each is `K`'s answer to its question.
    #[verifier::type_invariant]
    spec fn are_answers(&self) -> bool {
        forall|i: int|
            0 <= i < self.of@.len() ==> is_said::<K>(*(#[trigger] self.of@[i]).0, self.of@[i].1)
    }

    /// Nobody has asked yet.
    pub(super) fn none() -> Self {
        KeptAnswers { of: Vec::new(), kernels: PhantomData }
    }

    /// What `K` says to the question of `o`; it is asked only if it was not before.
    pub(super) fn answer(&mut self, o: &'a OriginData) -> (r: &Option<SaidKernel>)
        ensures
            is_said::<K>(*o, *r),
    {
        proof {
            use_type_invariant(&*self);
        }
        let mut i: usize = 0;
        while i < self.of.len() && !check_ask_alike(self.of[i].0, o)
            invariant
                i <= self.of@.len(),
                self.are_answers(),
            decreases self.of@.len() - i,
        {
            i += 1;
        }
        if i == self.of.len() {
            let answer = match asked::<K>(o) {
                Some(kernel) => {
                    let tokens = DeclaredTokens::of(&kernel.contract, &kernel.for_value);
                    let reads = check_reads_named(&kernel);
                    Some(SaidKernel { kernel, tokens, reads })
                },
                None => None,
            };
            let mut of = Vec::new();
            core::mem::swap(&mut self.of, &mut of);
            of.push((o, answer));
            self.of = of;
        }
        &self.of[i].1
    }
}

} // verus!
