//! **What the caller that makes a step proves about its values**, in open terms: the runs are those
//! of the plan's client inputs (`step_runs`), and so are the late tokens (`step_late_tokens`).
//! `PathParts::inputs` names the inputs, and the calls require the same of the `CheckedStep` that
//! they make from the step (`calls::numbers_match_leaves`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, dead_code, reason = "only proofs")
)]
#[cfg(verus_keep_ghost)]
use crate::session::path::{
    build::{rows_of, StepInvocationInputs},
    build_ahead::{
        came_of, lemma_opened_rows, early_inputs_match, EarlyInvocationInputs, LateTokenInputs,
    },
    calls::{numbers_match_leaves, runs_match_leaves, late_tokens_match_leaves},
    view::{KeptSides, PathView},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    kept_block::{
        kept::late_of,
        listed::{input_runs_right, late_tokens_right},
        rows::RequestInputWords,
        step::{place_values_match_batch, input_runs_shown, late_tokens_given},
    },
    leaves::values_env,
    record_group::CheckedStep,
    record_keys::InvocationKeys,
    record_writer::LeafWriteSpec,
    written::block::tokens_came,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Env;
use vstd::prelude::*;

verus! {

/// **`runs` are the runs of plan `q`'s client inputs** for the batch `b`, except the late tokens:
/// they agree with `env`, and at each leaf that the plan's facts tie to a store, `env` has the
/// step's place.
#[verifier::opaque]
pub open spec fn step_runs(
    p: KeptSides,
    q: int,
    b: Batch,
    env: Env,
    runs: Seq<RequestInputWords<'_>>,
) -> bool {
    0 <= q < p.0.len() && q < p.1.len() && (p.0[q] matches Some(s) && p.1[q] matches Some(w)
        && input_runs_right(b, w.leaves_plan@, late_of(s.columns.late), env, runs)
        && place_values_match_batch(s.plan.asks, w, late_of(s.columns.late), b, env))
}

/// **`token_ids` are the late tokens of plan `q`**, one run per batched request, if the plan has an
/// input whose tokens come late.
#[verifier::opaque]
pub open spec fn step_late_tokens(
    p: KeptSides,
    q: int,
    b: Batch,
    env: Env,
    token_ids: Seq<RequestInputWords<'_>>,
) -> bool {
    0 <= q < p.0.len() && q < p.1.len() && (p.0[q] matches Some(s) && p.1[q] matches Some(w) && (
    late_of(s.columns.late) matches Some(l) ==> late_tokens_right(
        b,
        w.leaves_plan@[l as int],
        env,
        token_ids,
    )))
}

/// The step `s` has its values: runs for a record of tokens, and for a record of one request the
/// list that says what the leaves hold.
// verus-lint: allow(no-new-open-spec): two cases, read as stated
pub open spec fn step_inputs_valid(p: KeptSides, q: int, s: StepInvocationInputs) -> bool {
    match *s.keys {
        InvocationKeys::Tokens(b) => step_runs(p, q, *b, s.env@, s.runs@) && step_late_tokens(
            p,
            q,
            *b,
            s.env@,
            s.late@,
        ),
        InvocationKeys::Last(_) => s.env@ == values_env(s.values@),
    }
}

/// **Runs for the inputs that the path names** (`PathParts::inputs`, here `to`) are runs of the
/// plan's inputs (`step_runs`).
pub proof fn lemma_inputs_runs(
    p: KeptSides,
    q: int,
    b: Batch,
    env: Env,
    runs: Seq<RequestInputWords<'_>>,
    to: (Seq<LeafWriteSpec>, Option<usize>),
)
    requires
        0 <= q < p.0.len() && q < p.1.len() && (p.1[q] matches Some(w) && to.0 == w.leaves_plan@)
            && (p.0[q] matches Some(s) && to.1 == late_of(s.columns.late)),
        input_runs_right(b, to.0, to.1, env, runs) && place_values_match_batch(
            p.0[q]->0.plan.asks,
            p.1[q]->0,
            to.1,
            b,
            env,
        ),
    ensures
        step_runs(p, q, b, env, runs),
{
    reveal(step_runs);
}

/// The same for the token IDs, for the input that takes them late.
pub proof fn lemma_inputs_token_ids(
    p: KeptSides,
    q: int,
    b: Batch,
    env: Env,
    token_ids: Seq<RequestInputWords<'_>>,
    to: (Seq<LeafWriteSpec>, Option<usize>),
)
    requires
        0 <= q < p.0.len() && q < p.1.len() && (p.1[q] matches Some(w) && to.0 == w.leaves_plan@)
            && (p.0[q] matches Some(s) && to.1 == late_of(s.columns.late)),
        to.1 matches Some(l) ==> late_tokens_right(b, to.0[l as int], env, token_ids),
    ensures
        step_late_tokens(p, q, b, env, token_ids),
{
    reveal(step_late_tokens);
}

proof fn lemma_runs_match_leaves(p: KeptSides, q: int, b: Batch, g: CheckedStep)
    requires
        *g.keys == InvocationKeys::Tokens(&b) && step_runs(p, q, b, g.leaves.env@, g.leaves.runs@),
    ensures
        runs_match_leaves(p, q, g),
{
    reveal(step_runs);
    reveal(runs_match_leaves);
    reveal(input_runs_shown);
}

proof fn lemma_late_tokens_match_leaves(p: KeptSides, q: int, b: Batch, g: CheckedStep)
    requires
        *g.keys == InvocationKeys::Tokens(&b) && step_late_tokens(
            p,
            q,
            b,
            g.leaves.env@,
            g.leaves.late@,
        ),
    ensures
        late_tokens_match_leaves(p, q, g),
{
    reveal(step_late_tokens);
    reveal(late_tokens_match_leaves);
    reveal(late_tokens_given);
}

/// **A step that has its values satisfies what `build` requires of them.**
pub proof fn lemma_step_numbered<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    s: StepInvocationInputs,
    g: CheckedStep,
)
    requires
        rows_of(s, p.opened, q, g) && step_inputs_valid(p.kept_sides(), q, s),
    ensures
        numbers_match_leaves(p, g, q),
{
    reveal(rows_of);
    if let InvocationKeys::Tokens(b) = *s.keys {
        assert(*g.keys == InvocationKeys::Tokens(&*b));
        lemma_runs_match_leaves(p.kept_sides(), q, *b, g);
        lemma_late_tokens_match_leaves(p.kept_sides(), q, *b, g);
    }
}

/// **Runs that are the plan's satisfy what `build_open` requires of them.**
pub proof fn lemma_open_numbered<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    s: EarlyInvocationInputs,
    b: Batch,
    g: CheckedStep,
)
    requires
        early_inputs_match(s, b, p.opened, q, g) && step_runs(
            p.kept_sides(),
            q,
            b,
            s.env@,
            s.runs@,
        ),
    ensures
        runs_match_leaves(p.kept_sides(), q, g),
{
    lemma_opened_rows(s, b, p.opened, q, g);
    lemma_runs_match_leaves(p.kept_sides(), q, b, g);
}

/// **Token IDs that are the plan's satisfy what `close_built` requires of them.**
pub proof fn lemma_came_numbered(
    p: KeptSides,
    q: int,
    b: Batch,
    g0: CheckedStep,
    x: LateTokenInputs,
    g: CheckedStep,
)
    requires
        *g0.keys == InvocationKeys::Tokens(&b) && came_of(g0, x, g) && step_late_tokens(
            p,
            q,
            b,
            x.env@,
            x.late_tokens@,
        ),
    ensures
        late_tokens_match_leaves(p, q, g),
{
    reveal(came_of);
    reveal(tokens_came);
    lemma_late_tokens_match_leaves(p, q, b, g);
}

/// Control: no runs are accepted for a plan without a side.
proof fn control_no_side(p: KeptSides, q: int, b: Batch, env: Env, runs: Seq<RequestInputWords<'_>>)
    requires
        0 <= q < p.0.len() && p.0[q] is None,
    ensures
        !step_runs(p, q, b, env, runs),
{
    reveal(step_runs);
}

} // verus!
