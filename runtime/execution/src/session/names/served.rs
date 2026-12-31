//! (d) of `records_named` for one record (`lemma_names_served`): each step that the record names is
//! of a stage that has the nodes which its plan computes or reads under that key, and each batch
//! token that gives an output ends at a stage that samples (`names_served`, `picks_served`).
//!
//! The plan verifier says for each stage which uses of a key it serves (`PlanStages`). It refuses
//! no plan for an entry that is false, since only the decode rule's links say which stage a step
//! has. So a session checks it once for each plan when it opens ([`check_stages`]): the stages that
//! a record's steps can have, by the kind of the record, serve what its keys stand for.
//!
//! One use depends on the batch too. The steps of a request's input before the last are of the
//! input stage, which computes no output. A plan with a pick table samples only the picked batch
//! tokens, so its batch may have such steps. A plan without one samples every batch token, so each
//! step of its batched requests must give an output. The record check requires that for the plans
//! whose places say `every_step` (`steps_all_give`), so a plan that samples every batch token must
//! be one of them (`batched_requests_judged`).
//!
//! The run has to provide `batched_requests_staged`: the stage of each step that the record names.
//! Lineage gives a step its stage when the step is linked.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use super::*;
use coral_plan_units::key_forms::StageUses;
use coral_plan_units::key_plans::PlanStages;
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use super::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{lemma_steps_all_give, steps_all_give};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::{last_step_names, lemma_last_step_names};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{lemma_back_name, lemma_batch_token_at};
#[cfg(verus_keep_ghost)]
use super::step_across::{backs_named, lemma_back_key, lemma_own_step};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::{output_stage, token_stage, rule_stage};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StageId;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::value_stage;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The plan, once when the session
// opens
/// Stage `s` serves use `w`, by a plan's entries `p`.
// verus-lint: allow(no-new-open-spec): one entry of a table, read by the statements of this file
pub open spec fn serves_at(p: Seq<StageUses>, s: StageId, w: Use) -> bool {
    s.0 < p.len() && p[s.0 as int].at(w)
}

/// **The rule's rounds go on beside the input**: they go on from the whole input on the input edge,
/// and from one another on an edge of their own, and no step of the input gives an output. So a
/// step that stands before another on the input edge is a step of the input, and the step before a
/// round is a round. The rounds of a block do so.
// verus-lint: allow(no-new-open-spec): five fields of the rule's links, which the check reads
pub open spec fn rounds_apart(l: LinksV) -> bool {
    !l.input_first && !l.fed && l.feed is None && l.input_stage != l.first_stage && l.input_stage
        != l.stage
}

/// Decides `rounds_apart`.
pub fn check_rounds_apart(l: &Links) -> (r: bool)
    ensures
        r == rounds_apart(l@),
{
    !l.input_first && !l.fed && l.feed.is_none() && l.input_stage != l.first_stage && l.input_stage
        != l.stage
}

/// A plan with the entries `p` serves some output stage for its batch tokens.
// verus-lint: allow(no-new-open-spec): two entries of a table
pub open spec fn serves_outputs(l: LinksV, p: Seq<StageUses>) -> bool {
    serves_at(p, l.first_stage, Use::BatchToken) || serves_at(p, l.stage, Use::BatchToken)
}

/// The step before a row is of the input before one of the input, and of a round before a round.
// verus-lint: allow(no-new-open-spec): one choice between two entries of a table
pub open spec fn back_asked(l: LinksV, p: Seq<StageUses>, s: StageId) -> bool {
    if s == l.input_stage {
        serves_at(p, s, Use::BatchToken)
    } else {
        serves_outputs(l, p)
    }
}

/// **Where the rule's rounds go on beside the input**, a record of tokens can name, under a key of
/// use `w`, a step of stage `s` of the rule. `p`: the entries of its plan, which serves each step
/// that the record runs (`rows_served`). So one plan may serve the input's rows and another the
/// rounds'.
///
/// A position is an older step, which is of the input, or one that the record runs. Only a step
/// that the record runs is picked.
// verus-lint: allow(no-new-open-spec): a table of the rule's stages, which the check decides
pub open spec fn apart_asked(l: LinksV, p: Seq<StageUses>, s: StageId, w: Use) -> bool {
    match w {
        Use::Kept | Use::Past => s == l.input_stage || serves_at(p, s, Use::BatchToken),
        Use::Older => s == l.input_stage,
        Use::Back => back_asked(l, p, s),
        Use::BatchToken => !serves_at(p, l.input_stage, Use::BatchToken),
        Use::Pick => serves_at(p, s, Use::BatchToken),
        _ => true,
    }
}

/// A record of kind `kind` can name, under a key of use `w`, a step of stage `s`. `p`: the entries
/// of its plan.
///
/// A record of tokens: the positions of a request, and the step before a batch token, are steps of
/// any stage of the rule. What a pick computes, and the output that a batch token reads on the GPU,
/// are of an output step. Where the rule's rounds go on beside the input, less is asked
/// (`apart_asked`). A copy is treated as a record of tokens, since its one batched request names
/// the same, but it runs no step, so all of this is asked of its plan under every rule.
///
/// A unit of a kept value has the value of a step of that kind's stage. A record that computes a
/// value names only a step of such a stage, as its batch token and as the first position of its
/// chain.
///
/// A record that takes one request's input: its positions, which are steps that take a token.
///
/// A record of one step after the input: those positions, its own step and the one before, both
/// output steps.
// verus-lint: allow(no-new-open-spec): a table of the kinds, which the check decides
pub open spec fn stage_asked(
    l: LinksV,
    p: Seq<StageUses>,
    kind: InvocationKind,
    s: StageId,
    w: Use,
) -> bool {
    match (kind, w) {
        (
            InvocationKind::Tokens
            | InvocationKind::Copies,
            Use::Kept
            | Use::Past
            | Use::Older
            | Use::Back,
        ) => rule_stage(l, s) && (kind is Tokens && rounds_apart(l) ==> apart_asked(l, p, s, w)),
        (
            InvocationKind::Tokens
            | InvocationKind::Copies,
            Use::BatchToken
            | Use::Pick
            | Use::Feed,
        ) => output_stage(l, s) && (kind is Tokens && rounds_apart(l) ==> apart_asked(l, p, s, w)),
        (InvocationKind::Tokens | InvocationKind::Copies, Use::Value)
        | (InvocationKind::TakesValue, Use::BatchToken | Use::Kept | Use::Past) => value_stage(
            l,
            s,
        ),
        (
            InvocationKind::TakesInput
            | InvocationKind::RunsStep,
            Use::Kept
            | Use::Past,
        ) => token_stage(l, s),
        (InvocationKind::RunsStep, Use::BatchToken | Use::Back) => output_stage(l, s),
        _ => false,
    }
}

/// **The plan with the entries `p` serves what records of that kind name**: the load stage serves
/// the load key, which every record names, and each other stage what is asked of it.
#[verifier::opaque]
pub open spec fn stages_serve(p: Seq<StageUses>, l: LinksV, kind: InvocationKind) -> bool {
    &&& serves_at(p, l.load_stage, Use::Load)
    &&& forall|s: StageId, w: Use| #[trigger] stage_asked(l, p, kind, s, w) ==> serves_at(p, s, w)
}

/// What a stage does not serve.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UseFault {
    /// The load stage, or the stage asked for, is not one of the graph's.
    NoStage,
    /// The load key.
    Load,
    /// A position of a request.
    Position,
    /// A batch token, or the step that a record runs.
    Row,
    /// A picked batch token.
    Pick,
    /// The step before.
    Back,
    /// The step whose output a batch token reads on the GPU.
    Feed,
    /// The step whose value a batch token reads.
    Value,
    /// The input stage does not serve a batch token, and the record check does not require an
    /// output of every step.
    EveryRow,
    /// No plan runs the steps of the stage.
    NoPlan,
    /// The plan has tables for batch tokens that are computed together, but the rule has no kind of
    /// value whose positions they could be.
    Together,
    /// The plan reads the pages and leaves no row in them, and it may run a step of the input
    /// stage, which a later record reads there; or some plan copies pages
    /// (`readers::check_readers`).
    Reader,
}

/// The refusal: the stage, and what it does not serve.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StageRefused {
    /// The stage.
    pub stage: u64,
    /// What.
    pub why: UseFault,
}

/// The entry of a stage.
fn entry_of(p: &PlanStages, s: u64) -> (r: Option<StageUses>)
    ensures
        r is Some <==> s < p.stages@.len(),
        r matches Some(e) ==> e == p.stages@[s as int],
{
    if s < p.stages.len() as u64 {
        Some(p.stages[s as usize])
    } else {
        None
    }
}

/// Whether the plan serves stage `s` for its batch tokens.
fn check_rows_at(p: &PlanStages, s: u64) -> (r: bool)
    ensures
        r == serves_at(p.stages@, StageId(s as nat), Use::BatchToken),
{
    match entry_of(p, s) {
        Some(e) => e.batch_token,
        None => false,
    }
}

/// What is asked of the stage of a kind of value, not of the rule's stages (`stage_asked`).
spec fn of_values(kind: InvocationKind, w: Use) -> bool {
    kind is TakesValue || w is Value
}

/// Stage `s` of the rule serves everything that is asked of one of the rule's stages.
fn check_stage(p: &PlanStages, l: &Links, kind: InvocationKind, s: u64) -> (r: Result<
    (),
    StageRefused,
>)
    requires
        rule_stage(l@, StageId(s as nat)),
    ensures
        r is Ok ==> forall|w: Use| #[trigger]
            stage_asked(l@, p.stages@, kind, StageId(s as nat), w) && !of_values(kind, w)
                ==> serves_at(p.stages@, StageId(s as nat), w),
{
    let Some(e) = entry_of(p, s) else {
        return Err(StageRefused { stage: s, why: UseFault::NoStage });
    };
    let output = s == l.first_stage || s == l.stage;
    let takes_row = s == l.input_stage || l.input_first && s == l.first_stage || l.fed && s
        == l.stage;
    let input = s == l.input_stage;
    let apart = matches!(kind, InvocationKind::Tokens) && check_rounds_apart(l);
    let positions = match kind {
        InvocationKind::Tokens | InvocationKind::Copies => !apart || input || e.batch_token,
        InvocationKind::TakesInput | InvocationKind::RunsStep => takes_row,
        InvocationKind::Load
        | InvocationKind::Update
        | InvocationKind::Proposes
        | InvocationKind::TakesValue => false,
    };
    let (tokens, one_step) = (
        matches!(kind, InvocationKind::Tokens | InvocationKind::Copies),
        matches!(kind, InvocationKind::RunsStep),
    );
    if positions && !(e.kept && e.past) {
        return Err(StageRefused { stage: s, why: UseFault::Position });
    }
    if tokens && (!apart || input) && !e.older {
        return Err(StageRefused { stage: s, why: UseFault::Position });
    }
    if output && (tokens && !(apart && check_rows_at(p, l.input_stage)) || one_step)
        && !e.batch_token {
        return Err(StageRefused { stage: s, why: UseFault::Row });
    }
    if output && tokens && (!apart || e.batch_token) && !e.pick {
        return Err(StageRefused { stage: s, why: UseFault::Pick });
    }
    if output && tokens && !e.feed {
        return Err(StageRefused { stage: s, why: UseFault::Feed });
    }
    let before = if !apart {
        tokens || output && one_step
    } else if input {
        e.batch_token
    } else {
        check_rows_at(p, l.first_stage) || check_rows_at(p, l.stage)
    };
    if before && !e.back {
        return Err(StageRefused { stage: s, why: UseFault::Back });
    }
    Ok(())
}

/// The stage of each kind of value serves what is asked of it.
fn check_value_stages(p: &PlanStages, l: &Links, kind: InvocationKind) -> (r: Result<
    (),
    StageRefused,
>)
    ensures
        r is Ok ==> forall|s: StageId, w: Use| #[trigger]
            stage_asked(l@, p.stages@, kind, s, w) && of_values(kind, w) ==> serves_at(
                p.stages@,
                s,
                w,
            ),
{
    let (reads, takes) = (
        matches!(kind, InvocationKind::Tokens | InvocationKind::Copies),
        matches!(kind, InvocationKind::TakesValue),
    );
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len() && reads == (kind is Tokens || kind is Copies) && takes
                == (kind is TakesValue),
            forall|i: int, w: Use|
                0 <= i < k && #[trigger] stage_asked(
                    l@,
                    p.stages@,
                    kind,
                    (#[trigger] l@.aux_input_kinds[i]).stage,
                    w,
                ) && of_values(kind, w) ==> serves_at(p.stages@, l@.aux_input_kinds[i].stage, w),
        decreases l.aux_input_kinds@.len() - k,
    {
        let s = l.aux_input_kinds[k].stage;
        let Some(e) = entry_of(p, s) else {
            return Err(StageRefused { stage: s, why: UseFault::NoStage });
        };
        if reads && !e.value {
            return Err(StageRefused { stage: s, why: UseFault::Value });
        }
        if takes && !e.batch_token {
            return Err(StageRefused { stage: s, why: UseFault::Row });
        }
        if takes && !(e.kept && e.past) {
            return Err(StageRefused { stage: s, why: UseFault::Position });
        }
        proof {
            assert(l@.aux_input_kinds[k as int].stage == StageId(s as nat));
        }
        k += 1;
    }
    Ok(())
}

/// If the plan samples each of its batch tokens, none of them may be a step of the input stage. So
/// either the plan serves that stage, or the record check requires an output of every step of every
/// batched request (`every_step`). A copy gives no output, so its plan has to serve that stage.
// verus-lint: allow(no-new-open-spec): one implication, which the record's proof reads
pub open spec fn batched_requests_judged(
    p: Seq<StageUses>,
    l: LinksV,
    kind: InvocationKind,
    every_step: bool,
) -> bool {
    &&& kind is Tokens ==> serves_at(p, l.input_stage, Use::BatchToken) || every_step
    &&& kind is Copies ==> serves_at(p, l.input_stage, Use::BatchToken)
}

/// **`stages_serve` and `batched_requests_judged` of a plan**, decided once when the session opens.
/// `p` is `None` if the verified keys do not list the plan. `Err`: the first stage that does not
/// serve what the plan's records name with it.
pub fn check_stages(
    p: Option<&PlanStages>,
    l: &Links,
    kind: InvocationKind,
    every_step: bool,
) -> (r: Result<(), StageRefused>)
    ensures
        r is Ok ==> (p matches Some(p) && stages_serve(p.stages@, l@, kind)
            && batched_requests_judged(p.stages@, l@, kind, every_step)),
{
    let Some(p) = p else {
        return Err(StageRefused { stage: l.load_stage, why: UseFault::NoStage });
    };
    match entry_of(p, l.load_stage) {
        None => return Err(StageRefused { stage: l.load_stage, why: UseFault::NoStage }),
        Some(e) => if !e.load {
            return Err(StageRefused { stage: l.load_stage, why: UseFault::Load });
        },
    }
    check_stage(p, l, kind, l.input_stage)?;
    check_stage(p, l, kind, l.first_stage)?;
    check_stage(p, l, kind, l.stage)?;
    check_value_stages(p, l, kind)?;
    let input_rows = check_rows_at(p, l.input_stage);
    if (matches!(kind, InvocationKind::Tokens) && !every_step
        || matches!(kind, InvocationKind::Copies)) && !input_rows {
        return Err(StageRefused { stage: l.input_stage, why: UseFault::EveryRow });
    }
    proof {
        reveal(stages_serve);
        assert forall|s: StageId, w: Use| #[trigger]
            stage_asked(l@, p.stages@, kind, s, w) implies serves_at(p.stages@, s, w) by {
            assert(if of_values(kind, w) {
                value_stage(l@, s)
            } else {
                rule_stage(l@, s)
            });
        }
    }
    Ok(())
}

/// Each step of a batched request before its last one is of a stage that serves a position before a
/// batch token's own (`Use::Older`), by the entries `p` of the record's plan.
#[verifier::opaque]
pub open spec fn older_serve(step_graph: StepGraph, p: Seq<StageUses>, kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::Tokens(bt) ==> forall|s: int, j: int|
        #![trigger bt.den()[s].chain[j]]
        0 <= s < bt.den().len() && 0 <= j < bt.den()[s].chain.len() - 1 ==> in_step_graph(
            step_graph,
            bt.den()[s].chain[j],
        ) && serves_at(p, stage_of(step_graph, bt.den()[s].chain[j]), Use::Older)
}

/// The record's batch fits a plan with the entries `p`: if the plan samples every batch token, each
/// step of each batched request gives an output (`steps_all_give`, from the record check, by
/// `batched_requests_judged`).
// verus-lint: allow(no-new-open-spec): a condition over two opaque facts, which the record's builder proves
pub open spec fn rows_fit(p: Seq<StageUses>, l: LinksV, kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::Tokens(b) ==> serves_at(p, l.input_stage, Use::BatchToken)
        || steps_all_give(b)
}

/// **Each step that the record runs is of a stage that its plan serves**: the new steps of each
/// batched request, by the entries `p`. The session compares it as a record is sent, where the plan
/// does not serve every stage of the rule.
#[verifier::opaque]
pub open spec fn rows_served(p: Seq<StageUses>, step_graph: StepGraph, bt: Batch) -> bool {
    forall|s: int, j: int|
        #![trigger bt.den()[s].chain[j]]
        0 <= s < bt.den().len() && 0 <= j < bt.den()[s].chain.len() && bt.den()[s].chain.len()
            - bt.den()[s].count <= j ==> in_step_graph(step_graph, bt.den()[s].chain[j])
            && serves_at(p, stage_of(step_graph, bt.den()[s].chain[j]), Use::BatchToken)
}

/// **The last step of each batched request is of a stage that its plan serves, for a batch token or
/// for a position.** A record of tokens runs that step. A copy runs none, and its plan serves the
/// positions of every stage of the rule.
#[verifier::opaque]
pub open spec fn ends_served(p: Seq<StageUses>, step_graph: StepGraph, bt: Batch) -> bool {
    forall|s: int|
        0 <= s < bt.den().len() && (#[trigger] bt.den()[s]).chain.len() > 0 ==> {
            let st = stage_of(step_graph, bt.den()[s].chain.last());
            serves_at(p, st, Use::BatchToken) || serves_at(p, st, Use::Kept) && serves_at(
                p,
                st,
                Use::Past,
            )
        }
}

// ---------------------------------------------------------------- The run
/// Step `s` is in the step graph.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn in_step_graph(step_graph: StepGraph, s: StepId) -> bool {
    s.0 < step_graph.steps.len()
}

/// The stage of a step of the step graph.
// verus-lint: allow(no-new-open-spec): a name for one field, which the statements are triggered on
pub open spec fn stage_of(step_graph: StepGraph, s: StepId) -> StageId {
    step_graph.steps[s.0 as int].stage
}

/// The step before `s` on the edge between records, if it has one, is of the rule. Where the rule's
/// rounds go on beside the input, it is an output step exactly if `s` is.
// verus-lint: allow(no-new-open-spec): one step's parent, read by the statements of this file
pub open spec fn before_staged(step_graph: StepGraph, l: LinksV, s: StepId) -> bool {
    parent(step_graph, s, l.across) matches Some(p) ==> {
        &&& in_step_graph(step_graph, p) && rule_stage(l, stage_of(step_graph, p))
        &&& rounds_apart(l) ==> output_stage(l, stage_of(step_graph, p)) == output_stage(
            l,
            stage_of(step_graph, s),
        )
    }
}

/// The steps of a batched request are of the rule's stages, and the steps before them on the edge
/// between records too (`before_staged`), and the step of each output is an output step. Where the
/// rule's rounds go on beside the input, each step but the last is of the input.
#[verifier::opaque]
pub open spec fn batch_staged(step_graph: StepGraph, l: LinksV, bt: Batch) -> bool {
    &&& forall|s: int, j: int|
        #![trigger bt.den()[s].chain[j]]
        0 <= s < bt.requests@.len() && 0 <= j < bt.den()[s].chain.len() ==> in_step_graph(
            step_graph,
            bt.den()[s].chain[j],
        ) && rule_stage(l, stage_of(step_graph, bt.den()[s].chain[j])) && before_staged(
            step_graph,
            l,
            bt.den()[s].chain[j],
        )
    &&& forall|s: int, j: int| #[trigger]
        gives(bt, s, j) ==> in_step_graph(step_graph, output_step(bt, s, j)) && output_stage(
            l,
            stage_of(step_graph, output_step(bt, s, j)),
        )
    &&& rounds_apart(l) ==> forall|s: int, j: int|
        #![trigger bt.den()[s].chain[j]]
        0 <= s < bt.requests@.len() && 0 <= j < bt.den()[s].chain.len() - 1 ==> stage_of(
            step_graph,
            bt.den()[s].chain[j],
        ) == l.input_stage
}

/// The input steps of a record of one request take a token, and its own step and the one before are
/// output steps.
#[verifier::opaque]
pub open spec fn request_staged(step_graph: StepGraph, l: LinksV, x: OneRequestInvocation) -> bool {
    &&& forall|j: int|
        0 <= j < x.input.len() ==> in_step_graph(step_graph, #[trigger] x.input[j]) && token_stage(
            l,
            stage_of(step_graph, x.input[j]),
        )
    &&& x.last matches Some(s) ==> in_step_graph(step_graph, s) && output_stage(
        l,
        stage_of(step_graph, s),
    )
    &&& x.back matches Some(s) ==> in_step_graph(step_graph, s) && output_stage(
        l,
        stage_of(step_graph, s),
    )
}

/// Each step of a record that computes a value is of the stage of a kind of value.
#[verifier::opaque]
pub open spec fn values_staged(step_graph: StepGraph, l: LinksV, bt: Batch) -> bool {
    forall|s: int|
        0 <= s < bt.requests@.len() ==> in_step_graph(
            step_graph,
            (#[trigger] bt.den()[s]).chain.last(),
        ) && value_stage(l, stage_of(step_graph, bt.den()[s].chain.last()))
}

/// **The steps that the record names have the stages that lineage gave them**: step 0 is the load
/// step, and the steps of the batched requests are as `batch_staged`, `request_staged` or
/// `values_staged` says.
// verus-lint: allow(no-new-open-spec): a choice between two opaque facts, which lineage's side proves
pub open spec fn batched_requests_staged(
    step_graph: StepGraph,
    l: LinksV,
    kind: SubmittedAs,
) -> bool {
    &&& in_step_graph(step_graph, StepId(0)) && stage_of(step_graph, StepId(0)) == l.load_stage
    &&& match kind {
        SubmittedAs::Tokens(bt) => batch_staged(step_graph, l, bt),
        SubmittedAs::OneRequest { last_step, .. } => request_staged(step_graph, l, last_step),
        SubmittedAs::Values(bt) => values_staged(step_graph, l, bt),
        _ => true,
    }
}

/// A step graph that extends `step_graph` has the same steps at the same stages, so what held at
/// the link holds for the run.
pub proof fn lemma_staged_later(
    step_graph: StepGraph,
    later: StepGraph,
    l: LinksV,
    kind: SubmittedAs,
)
    requires
        batched_requests_staged(step_graph, l, kind),
        step_graph.steps.is_prefix_of(later.steps),
        batched_requests_wf(kind),
    ensures
        batched_requests_staged(later, l, kind),
{
    reveal(batch_staged);
    reveal(request_staged);
    assert forall|s: StepId| in_step_graph(step_graph, s) implies in_step_graph(later, s)
        && #[trigger] stage_of(later, s) == stage_of(step_graph, s) by {
        assert(step_graph.steps[s.0 as int] == later.steps[s.0 as int]);
    }
    if let SubmittedAs::Tokens(bt) = kind {
        bt.lemma_batch();
        assert forall|s: StepId| in_step_graph(step_graph, s) implies parent(later, s, l.across)
            == #[trigger] parent(step_graph, s, l.across) by {
            assert(step_graph.steps[s.0 as int] == later.steps[s.0 as int]);
        }
    }
    reveal(values_staged);
}

/// What `batch_staged` says of position `j` of batched request `s`.
proof fn lemma_position_staged(step_graph: StepGraph, l: LinksV, bt: Batch, s: int, j: int)
    requires
        batch_staged(step_graph, l, bt),
        0 <= s < bt.requests@.len(),
        0 <= j < bt.den()[s].chain.len(),
    ensures
        in_step_graph(step_graph, bt.den()[s].chain[j]),
        rule_stage(l, stage_of(step_graph, bt.den()[s].chain[j])),
{
    reveal(batch_staged);
    assert(in_step_graph(step_graph, bt.den()[s].chain[j]));
}

// ---------------------------------------------------------------- The keys
/// Stage `s` of a step under key `k` serves that key.
spec fn stage_serves(p: Seq<StageUses>, s: StageId, k: ItemKey) -> bool {
    s.0 < p.len() && serves_key(p[s.0 as int], k)
}

/// In a record of tokens, each key that the batch names, but that of the step before a batch token,
/// names a step whose stage serves the key.
proof fn lemma_token_key(p: Seq<StageUses>, l: LinksV, step_graph: StepGraph, bt: Batch, k: ItemKey)
    requires
        stages_serve(p, l, InvocationKind::Tokens),
        batched_requests_staged(step_graph, l, SubmittedAs::Tokens(bt)),
        rows_served(p, step_graph, bt) && ends_served(p, step_graph, bt),
        bt.wf() && k.group != -3,
        frame_names(bt.den(), StepId(0)).contains_key(k),
    ensures
        ({
            let s = frame_names(bt.den(), StepId(0))[k];
            in_step_graph(step_graph, s) && stage_serves(p, stage_of(step_graph, s), k)
        }),
{
    reveal(stages_serve);
    let b = bt.den();
    let names = frame_names(b, StepId(0));
    bt.lemma_batch();
    lemma_frame_key(b, StepId(0), k);
    if k.group == -1 {
        lemma_load_name(b, StepId(0));
        assert(serves_at(p, l.load_stage, Use::Load));
    } else if k.group == -2 {
        lemma_batch_len(b, b.len() as int);
        let (s, i) = lemma_batch_token_at(b, b.len() as int, k.index);
        assert(b[s].wf());
        assert(b[s].count <= b[s].chain.len()) by {
            reveal(BatchedRequest::wf);
        }
        let j = b[s].chain.len() - b[s].count + i;
        lemma_position_names_step(b, StepId(0), s, j);
        assert(names[k] == b[s].chain[j]);
        reveal(rows_served);
        assert(serves_at(p, stage_of(step_graph, b[s].chain[j]), Use::BatchToken));
    } else {
        let c = b[k.group].chain[k.index];
        assert(b[k.group].wf());
        lemma_position_names_step(b, StepId(0), k.group, k.index);
        lemma_position_staged(step_graph, l, bt, k.group, k.index);
        let st = stage_of(step_graph, c);
        if rounds_apart(l) && st != l.input_stage && !serves_at(p, st, Use::BatchToken) {
            assert(k.index == b[k.group].chain.len() - 1) by {
                reveal(batch_staged);
            }
            reveal(ends_served);
            assert(c == b[k.group].chain.last());
        } else {
            assert(stage_asked(l, p, InvocationKind::Tokens, st, Use::Kept));
            assert(stage_asked(l, p, InvocationKind::Tokens, st, Use::Past));
        }
    }
}

/// The key of the step before a batch token names, if it has a name, the parent of that token's
/// step on the edge between records (`backs_named`), whose stage serves the key.
proof fn lemma_before_key(
    p: Seq<StageUses>,
    l: LinksV,
    step_graph: StepGraph,
    bt: Batch,
    names: Names,
    k: ItemKey,
)
    requires
        stages_serve(p, l, InvocationKind::Tokens),
        batched_requests_staged(step_graph, l, SubmittedAs::Tokens(bt)),
        rows_served(p, step_graph, bt) && bt.wf(),
        backs_named(names, step_graph, l.across, batch_steps(bt.den(), bt.den().len() as int)),
        names.contains_key(k) && k.group == -3,
    ensures
        in_step_graph(step_graph, names[k]) && stage_serves(p, stage_of(step_graph, names[k]), k),
{
    let b = bt.den();
    let steps = batch_steps(b, b.len() as int);
    bt.lemma_batch();
    lemma_back_key(names, step_graph, l.across, steps, k);
    lemma_batch_len(b, b.len() as int);
    let (s, i) = lemma_batch_token_at(b, b.len() as int, k.index);
    assert(b[s].wf());
    lemma_own_step(b, s, i);
    let j = b[s].chain.len() - b[s].count + i;
    assert(b[s].chain[j] == steps[k.index]);
    assert(before_staged(step_graph, l, b[s].chain[j])) by {
        reveal(batch_staged);
    }
    lemma_position_staged(step_graph, l, bt, s, j);
    let st = stage_of(step_graph, names[k]);
    assert(serves_at(p, stage_of(step_graph, b[s].chain[j]), Use::BatchToken)) by {
        reveal(rows_served);
    }
    assert(rounds_apart(l) ==> apart_asked(l, p, st, Use::Back));
    reveal(stages_serve);
    assert(stage_asked(l, p, InvocationKind::Tokens, st, Use::Back));
}

/// In a record of one request, each key that has a name names a step whose stage serves the key.
proof fn lemma_last_key(
    p: Seq<StageUses>,
    l: LinksV,
    step_graph: StepGraph,
    kind: SubmittedAs,
    k: ItemKey,
)
    requires
        kind is OneRequest,
        stages_serve(p, l, record_kind(kind)),
        batched_requests_staged(step_graph, l, kind),
        batched_requests_wf(kind),
        last_step_names(kind->last_step, StepId(0)).contains_key(k),
    ensures
        ({
            let s = last_step_names(kind->last_step, StepId(0))[k];
            in_step_graph(step_graph, s) && stage_serves(p, stage_of(step_graph, s), k)
        }),
{
    reveal(stages_serve);
    reveal(request_staged);
    let x = kind->last_step;
    let rk = record_kind(kind);
    let st = stage_of(step_graph, last_step_names(x, StepId(0))[k]);
    lemma_last_step_names(x, StepId(0));
    // Only a record that runs a step has a step before (`OneRequestInvocation::wf`).
    assert(x.back is Some ==> x.last is Some) by {
        reveal(OneRequestInvocation::wf);
    }
    if k.group == -1 {
        assert(serves_at(p, l.load_stage, Use::Load));
    } else if k.group == -2 {
        assert(stage_asked(l, p, rk, st, Use::BatchToken));
    } else if k.group == -3 {
        assert(stage_asked(l, p, rk, st, Use::Back));
    } else {
        assert(x.input[k.index] == last_step_names(x, StepId(0))[k]);
        assert(stage_asked(l, p, rk, st, Use::Kept));
        assert(stage_asked(l, p, rk, st, Use::Past));
    }
}

/// In a record that computes a value, each key that has a name names the load step, or a step whose
/// stage serves the key.
proof fn lemma_value_key(p: Seq<StageUses>, l: LinksV, step_graph: StepGraph, bt: Batch, k: ItemKey)
    requires
        stages_serve(p, l, InvocationKind::TakesValue),
        batched_requests_staged(step_graph, l, SubmittedAs::Values(bt)),
        bt.wf() && is_value_record(bt),
        frame_names(bt.den(), StepId(0)).contains_key(k),
    ensures
        ({
            let s = frame_names(bt.den(), StepId(0))[k];
            in_step_graph(step_graph, s) && stage_serves(p, stage_of(step_graph, s), k)
        }),
{
    value_key_proof::lemma_value_key_named(p, l, step_graph, bt, k);
}

/// **(d) of `records_named` for record `q`**, of plan `sub.plan`: the plan's stages serve what
/// records of the kind name (`stages_serve`, checked when the plan is opened), the record's batch
/// runs only steps of stages that the plan serves (`rows_served`, from the record's builder), and
/// its steps have the stages that lineage gave them (`batched_requests_staged`).
pub proof fn lemma_names_served(
    f: KeyForms,
    l: LinksV,
    step_graph: StepGraph,
    sub: SubmittedInvocation,
    q: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
)
    requires
        named_as(sub, q, kind, prev) && !(kind is Copies),
        sub.plan < f.plans@.len(),
        stages_serve(f.plans@[sub.plan as int].stages@, l, record_kind(kind)),
        kind matches SubmittedAs::Tokens(bt) ==> rows_served(
            f.plans@[sub.plan as int].stages@,
            step_graph,
            bt,
        ) && ends_served(f.plans@[sub.plan as int].stages@, step_graph, bt),
        batched_requests_staged(step_graph, l, kind),
        kind is Tokens ==> backs_named(sub.names, step_graph, l.across, sub.steps),
    ensures
        names_served(f, step_graph, sub),
        picks_served(f, step_graph, sub, kind),
        older_serve(step_graph, f.plans@[sub.plan as int].stages@, kind),
{
    let p = f.plans@[sub.plan as int].stages@;
    assert forall|k: ItemKey| #[trigger]
        sub.names.contains_key(k) && k.group > -4 implies in_step_graph(step_graph, sub.names[k])
        && stage_serves(p, stage_of(step_graph, sub.names[k]), k) by {
        match kind {
            SubmittedAs::Tokens(bt) => {
                lemma_tokens_named(sub, q, bt, prev);
                if k.group == -3 {
                    lemma_before_key(p, l, step_graph, bt, sub.names, k);
                } else {
                    lemma_rows_named(sub.names, bt.den(), k);
                    lemma_token_key(p, l, step_graph, bt, k);
                }
            },
            SubmittedAs::OneRequest { .. } => lemma_last_key(p, l, step_graph, kind, k),
            SubmittedAs::Values(bt) => lemma_value_key(p, l, step_graph, bt, k),
            _ => {
                reveal(stages_serve);
                assert(serves_at(p, l.load_stage, Use::Load));
            },
        }
    }
    if let SubmittedAs::Tokens(bt) = kind {
        lemma_picks_served(f, l, step_graph, sub, bt);
    }
    assert(older_serve(step_graph, p, kind)) by {
        reveal(older_serve);
        if let SubmittedAs::Tokens(bt) = kind {
            lemma_older_serve(p, l, step_graph, bt);
        }
    }
}

/// Each step of a batched request before its last one is of a stage that serves a position before a
/// batch token's own.
proof fn lemma_older_serve(p: Seq<StageUses>, l: LinksV, step_graph: StepGraph, bt: Batch)
    requires
        stages_serve(p, l, InvocationKind::Tokens),
        batch_staged(step_graph, l, bt) && bt.wf(),
    ensures
        older_serve(step_graph, p, SubmittedAs::Tokens(bt)),
{
    reveal(stages_serve);
    reveal(batch_staged);
    reveal(older_serve);
    bt.lemma_batch();
    let b = bt.den();
    assert forall|s: int, j: int|
        #![trigger b[s].chain[j]]
        0 <= s < b.len() && 0 <= j < b[s].chain.len() - 1 implies in_step_graph(
        step_graph,
        b[s].chain[j],
    ) && serves_at(p, stage_of(step_graph, b[s].chain[j]), Use::Older) by {
        assert(stage_asked(
            l,
            p,
            InvocationKind::Tokens,
            stage_of(step_graph, b[s].chain[j]),
            Use::Older,
        ));
    }
}

/// The step of an output is an output step, whose stage serves picks.
proof fn lemma_picks_served(
    f: KeyForms,
    l: LinksV,
    step_graph: StepGraph,
    sub: SubmittedInvocation,
    bt: Batch,
)
    requires
        bt.wf(),
        sub.plan < f.plans@.len(),
        stages_serve(f.plans@[sub.plan as int].stages@, l, InvocationKind::Tokens),
        batched_requests_staged(step_graph, l, SubmittedAs::Tokens(bt)),
        rows_served(f.plans@[sub.plan as int].stages@, step_graph, bt),
    ensures
        picks_served(f, step_graph, sub, SubmittedAs::Tokens(bt)),
{
    reveal(stages_serve);
    reveal(batch_staged);
    assert forall|s: int, j: int| #[trigger] gives(bt, s, j) implies in_step_graph(
        step_graph,
        output_step(bt, s, j),
    ) && serves_at(
        f.plans@[sub.plan as int].stages@,
        stage_of(step_graph, output_step(bt, s, j)),
        Use::Pick,
    ) by {
        lemma_output_runs(bt, s, j);
        let c = bt.den()[s].chain;
        let x = bt.requests@[s].old + bt.requests@[s].emit_first() + j;
        assert(c.len() - bt.den()[s].count == bt.requests@[s].old);
        assert(serves_at(
            f.plans@[sub.plan as int].stages@,
            stage_of(step_graph, c[x as int]),
            Use::BatchToken,
        )) by {
            reveal(rows_served);
        }
        assert(stage_asked(
            l,
            f.plans@[sub.plan as int].stages@,
            InvocationKind::Tokens,
            stage_of(step_graph, output_step(bt, s, j)),
            Use::Pick,
        ));
    }
}

} // verus!
mod value_key_proof;
