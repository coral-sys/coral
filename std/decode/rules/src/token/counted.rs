//! **Which steps of a record count**, for the token rule of any number of steps
//! ([`SampleOne`](crate::token::sample_one::SampleOne)). A record takes a request's last token and
//! possibly draft tokens for the positions after it, one step each, and runs all of them. A draft
//! token matches if it is the token that the step before it gave. The draft tokens before the first
//! mismatch are accepted; one that matches after a mismatch is rejected all the same. The request
//! keeps the first step and the steps of the accepted draft tokens, so a record gives at least one
//! token, and the request continues from the last step kept. A record of one step keeps that step.
//!
//! The steps that count are given by a first step and a number of steps, `emit_first` and
//! `emit_count`. The rows of a record (`BatchEntry`) use the same names.
//!
//! - `lemma_counted_steps`: each token that counts was computed on the token that counts before it,
//!   never on a rejected draft token.
//! - `lemma_rejected_drafts_preserve_outputs`: two records with the same counted steps give the
//!   same tokens, whatever follows the first mismatch.
use coral_runtime_plugin::plugin::step_rule::Few;
use crate::token::shared::*;
use coral_runtime_plugin::plugin::step_rule::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensors;
use coral_runtime_plugin::plugin::TensorRef;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Which steps count
/// Step `j` follows step `j - 1` and was fed the token that step `j - 1` gave: the draft token
/// matches the target's. This says nothing of the draft tokens before it, so a match alone is not
/// acceptance. A malformed token matches nothing.
pub closed spec fn draft_matches_target(c: GhostCandidates, j: int) -> bool {
    &&& 0 < j < c.len()
    &&& c.up[j] == Some((j - 1) as u32)
    &&& c.fed matches Some(f) && f[j].wf() && same_words(f[j], c.outs[j - 1])
}

/// The first step of the record that counts: always step 0.
pub closed spec fn emit_first(c: GhostCandidates) -> nat {
    0
}

/// How many steps count, from `emit_first` on: the first, and one for each draft token before the
/// first mismatch.
pub closed spec fn emit_count(c: GhostCandidates) -> nat {
    counted_from(c, 1)
}

/// The first step from `n` on whose draft token does not match.
pub closed spec fn counted_from(c: GhostCandidates, n: nat) -> nat
    decreases c.len() - n,
{
    if draft_matches_target(c, n as int) {
        counted_from(c, n + 1)
    } else {
        n
    }
}

/// What `counted_from` gives: the draft tokens from step `n` up to that step all match, and the one
/// at that step does not.
proof fn lemma_counted_from(c: GhostCandidates, n: nat)
    requires
        n <= c.len(),
    ensures
        n <= counted_from(c, n) <= c.len(),
        forall|j: int| n <= j < counted_from(c, n) ==> #[trigger] draft_matches_target(c, j),
        !draft_matches_target(c, counted_from(c, n) as int),
    decreases c.len() - n,
{
    if draft_matches_target(c, n as int) {
        lemma_counted_from(c, n + 1);
    }
}

/// **The rule's decision**: it keeps exactly the steps that count, and the request continues from
/// the last of them.
pub closed spec fn counted_commit_ok(c: GhostCandidates, a: GhostAdvance) -> bool {
    &&& token_commit_ok(c, a)
    &&& a.kept == Seq::new(emit_count(c), |i: int| (emit_first(c) + i) as u32)
}

/// This decision is one that the token rules' commit rule allows, which holds for any number of
/// steps.
pub proof fn lemma_counted_commit(c: GhostCandidates, a: GhostAdvance)
    requires
        counted_commit_ok(c, a),
    ensures
        token_commit_ok(c, a),
{
}

/// **Each token that counts was computed on the one before it**: every kept step after the first
/// was fed the token that the step before it gave. If the record has a step right after the kept
/// ones, that step was fed a draft token that does not match.
pub proof fn lemma_counted_steps(c: GhostCandidates, a: GhostAdvance)
    requires
        c.wf() && 1 <= c.len(),
        counted_commit_ok(c, a),
    ensures
        emit_first(c) == 0 && 1 <= emit_count(c) <= c.len(),
        a.kept.len() == emit_count(c) && a.next.len() == 1 && a.next[0].candidate == emit_count(c)
            - 1,
        forall|j: int|
            0 < j < emit_count(c) ==> c.fed is Some && same_words(
                #[trigger] c.fed->0[j],
                c.outs[j - 1],
            ),
        emit_count(c) < c.len() ==> !draft_matches_target(c, emit_count(c) as int),
{
    lemma_counted_from(c, 1);
    lemma_commit_ends(c, a);
    assert forall|j: int| 0 < j < emit_count(c) implies c.fed is Some && same_words(
        #[trigger] c.fed->0[j],
        c.outs[j - 1],
    ) by {
        assert(draft_matches_target(c, j));
    }
}

/// The two records agree on their first `n` steps: the same tokens went in and came out, after the
/// same parents.
pub closed spec fn same_steps(c: GhostCandidates, c2: GhostCandidates, n: nat) -> bool {
    &&& n <= c.len() && n <= c2.len()
    &&& c.fed is Some && c2.fed is Some
    &&& forall|j: int|
        0 <= j < n ==> #[trigger] c.outs[j] == c2.outs[j] && c.up[j] == c2.up[j] && c.fed->0[j]
            == c2.fed->0[j]
}

/// **What follows the first mismatch changes no output.** Take two records that agree on the steps
/// that count in the first, where the first's next draft token has no match in the second either
/// (it differs or is missing). Then they give the same tokens and continue from the same step.
pub proof fn lemma_rejected_drafts_preserve_outputs(
    c: GhostCandidates,
    c2: GhostCandidates,
    a: GhostAdvance,
    a2: GhostAdvance,
)
    requires
        c.wf() && c2.wf() && 1 <= c.len() && 1 <= c2.len(),
        same_steps(c, c2, emit_count(c)),
        !draft_matches_target(c2, emit_count(c) as int),
        counted_commit_ok(c, a) && counted_commit_ok(c2, a2),
    ensures
        emit_count(c2) == emit_count(c),
        a2.kept == a.kept && a2.next[0].candidate == a.next[0].candidate,
        picked(c2.outs, a2.kept) == picked(c.outs, a.kept),
{
    let n = emit_count(c);
    lemma_commit_ends(c, a);
    lemma_commit_ends(c2, a2);
    lemma_counted_from(c, 1);
    lemma_counted_from(c2, 1);
    assert forall|j: int| 1 <= j < n implies #[trigger] draft_matches_target(c2, j) by {
        assert(draft_matches_target(c, j));
        assert(c.outs[j] == c2.outs[j] && c.outs[j - 1] == c2.outs[j - 1]);
    }
    if emit_count(c2) < n {
        assert(draft_matches_target(c2, emit_count(c2) as int));
    }
    if n < emit_count(c2) {
        assert(draft_matches_target(c2, n as int));
    }
    assert(a2.kept =~= a.kept);
    assert(picked(c2.outs, a2.kept) =~= picked(c.outs, a.kept));
}

/// `emit_first` and `emit_count`, computed.
pub fn outputs(c: &Candidates<'_>) -> (r: (u32, u32))
    requires
        c@.wf() && 1 <= c@.len() <= u32::MAX,
    ensures
        r.0 == emit_first(c@) && r.1 == emit_count(c@),
        1 <= r.1 <= c@.len(),
{
    proof {
        reveal(GhostCandidates::wf);
        lemma_counted_from(c@, 1);
    }
    let mut n: u32 = 1;
    if let Some(fed) = c.fed {
        while (n as usize) < c.outs.len() && matches_target(c, fed, n)
            invariant
                c@.wf() && c@.len() <= u32::MAX,
                c.fed == Some(fed),
                1 <= n <= c@.len(),
                counted_from(c@, 1) == counted_from(c@, n as nat),
            decreases c@.len() - n,
        {
            n += 1;
        }
    }
    (0, n)
}

/// `draft_matches_target`, decided.
fn matches_target(c: &Candidates<'_>, fed: &[TensorRef<'_>], n: u32) -> (b: bool)
    requires
        c@.wf() && 0 < n < c@.len(),
        c.fed == Some(fed),
    ensures
        b == draft_matches_target(c@, n as int),
{
    proof {
        reveal(GhostCandidates::wf);
        assert(c@.fed == Some(tensors(fed@)));
    }
    let i = n as usize;
    match c.up[i] {
        Some(u) => u == n - 1 && words_same(&fed[i], &c.outs[i - 1]),
        None => false,
    }
}

/// The numbers of the first `many` steps. A single one needs no heap allocation.
fn first_steps(many: u32) -> (kept: Few<u32>)
    ensures
        kept@.len() == many && forall|j: int| 0 <= j < many ==> #[trigger] kept@[j] == j,
{
    if many == 1 {
        return Few::one(0);
    }
    let mut kept: Vec<u32> = Vec::with_capacity(many as usize);
    let mut i: u32 = 0;
    while i < many
        invariant
            i <= many,
            kept@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] kept@[j] == j,
        decreases many - i,
    {
        kept.push(i);
        i += 1;
    }
    Few::of(kept)
}

/// Keeps the first `many` steps, where all steps after the first were fed accepted draft tokens,
/// and continues from the last of them.
pub fn keep_first<'a>(c: &Candidates<'a>, many: u32) -> (a: Advance<'a>)
    requires
        c@.wf() && 1 <= c@.len() <= u32::MAX,
        many == emit_count(c@),
    ensures
        selection_ok(c@, a@) && counted_commit_ok(c@, a@),
        a.commit@ == (GhostCommit {
            req: c@.req,
            outs: picked(c@.outs, a@.kept),
            steps: picked(c@.steps, a@.kept),
        }),
{
    proof {
        reveal(GhostCandidates::wf);
        reveal(selection_ok);
        lemma_counted_from(c@, 1);
    }
    let kept = first_steps(many);
    let row = c.rows[many as usize - 1];
    let commit = c.keep(kept.as_slice());
    let next: Few<Branch> = Few::one(Branch { candidate: many - 1, row });
    let a = Advance { kept, next, commit };
    proof {
        assert(a@.kept =~= Seq::new(emit_count(c@), |i: int| (emit_first(c@) + i) as u32));
        assert(a@.kept[many - 1] == many - 1);
        assert(a@.kept.contains((many - 1) as u32));
        assert forall|j: int| 0 < j < a@.kept.len() implies #[trigger] c@.up[j] == Some(
            (j - 1) as u32,
        ) && (c@.fed matches Some(f) && same_words(f[j], c@.outs[j - 1])) by {
            assert(draft_matches_target(c@, j));
        }
        assert forall|j: int| 0 <= j < a@.kept.len() implies (c@.up[(
        #[trigger] a@.kept[j]) as int] matches Some(u) ==> a@.kept.contains(u)) by {
            if j > 0 {
                assert(draft_matches_target(c@, j));
                assert(a@.kept[j - 1] == j - 1);
            }
        }
        lemma_chain_commit_ok(c@, a@);
    }
    a
}

} // verus!
