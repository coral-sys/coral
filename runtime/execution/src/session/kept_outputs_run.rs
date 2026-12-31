//! **What a session says of the outputs that its GPUs keep from one record to the next**, over the
//! records of a run (`kept_records_match`): by which list of steps each record names them, how many
//! the reader counts, and what the writer's exit facts name at its end. What the plans say of them
//! is `picks_followed`. From both, `kept_sourced` shows that each kept output has its source.
//!
//! | Part | Giver |
//! | --- | --- |
//! | `kept_named`, `reader_counts` | the names that the session submits, and the feed table's check, which was given the session's own list (`last_picks`) |
//! | `writer_says` | the record's pick table, which its inbox still holds at its end (`execution_state::needs_proof::kept_picked`) |
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "ghost structs, which plain cargo keeps and no code builds"
    )
)]
use super::names::SubmittedAs;
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use {
    super::names::kept_before::kept_before,
    super::names::step_across::batch_over,
    super::buffer_part_sources::entry_data,
    coral_runtime_table_checks::batch::Batch,
    coral_runtime_table_checks::frame_names::frame_names,
    coral_runtime_table_checks::staged_facts::record_exits::placed_plain,
    coral_runtime_table_checks::staged_facts::record_params::param_is,
    coral_runtime_table_checks::staged_facts::record_picks::{
        output_count_before, gives, output_token,
    },
    coral_plan_ir::data::*,
    coral_plan_dataflow::kept_picks::kept_pick,
    coral_plan_units::key_forms::{is_const, is_var},
    coral_spec::execution::plan_verifier::*,
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The records of a run, as far as the kept outputs depend on them.
pub ghost struct KeptOutputsRun {
    /// What each record is.
    pub kinds: Seq<SubmittedAs>,
    /// Whether the record's plan writes the kept outputs (`kept_before::keeps_at`).
    pub keeps: spec_fn(int) -> bool,
    /// The parameters by which the plans' keys count, as the plan verifier found them: for a
    /// record's batch tokens (`rows`), for its outputs that a pick table names (`picks`), and for
    /// the kept outputs that it reads (`prev`).
    pub key_params: KeyParts,
}

impl KeptOutputsRun {
    /// The steps whose outputs the GPUs hold when record `m` starts.
    // verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
    pub open spec fn before(self, m: int) -> Seq<StepId> {
        kept_before(self.kinds, self.keeps, m)
    }
}

/// **A record of tokens names the kept outputs by the list as it stood when the record started.**
/// It also names the auxiliary inputs that the units held then, and its own batch tokens.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn kept_named(r: Run, x: KeptOutputsRun, m: int) -> bool {
    x.kinds[m] matches SubmittedAs::Tokens(b) ==> b.wf() && batch_over(
        r.invocations[m].names,
        b,
        frame_names(b.den(), StepId(0)),
        x.before(m),
    )
}

/// **Record `m`, which reads kept outputs, is a record of tokens, and counts as many kept outputs
/// as the list has.** The count is the parameter `prev`, by which each entry fact about them
/// counts.
#[verifier::opaque]
pub open spec fn reader_counts(r: Run, x: KeptOutputsRun, m: int) -> bool {
    x.kinds[m] is Tokens && param_is(
        r.invocations[m].args.ints,
        x.key_params.prev,
        x.before(m).len() as int,
    )
}

/// At a point about output `o.1` of batched request `o.0`, the index of exit fact `y` of record `m`
/// is the batch token of that output.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn index_says(
    d: Deployment,
    r: Run,
    m: int,
    y: int,
    b: Batch,
    o: (int, int),
    pt: Point,
) -> bool {
    exit_of(d, r, m)[y] matches MemAssert::Stores { target, .. } && eval_affine(
        invocation_exit(r.invocations[m]),
        r.invocations[m].args,
        pt,
        target.index,
    ) == Some(output_token(b, o.0, o.1))
}

/// **What the exit facts of record `m` that state an output say at its end.** These facts name the
/// record's own batch tokens, at a place that no word names. Output `i` is named by its own batch
/// token. If the record has the parameter that counts the outputs, its value is their number. A
/// plan without a pick table has no such parameter.
#[verifier::opaque]
pub open spec fn writer_says(d: Deployment, r: Run, x: KeptOutputsRun, m: int) -> bool {
    x.kinds[m] matches SubmittedAs::Tokens(b) ==> {
        &&& param_is(
            r.invocations[m].args.ints,
            x.key_params.picks,
            output_count_before(b, b.requests@.len() as int),
        )
        // If an exit fact names output `i` by batch token `i` itself, every batch token gives an
        // output, so there are as many. A plan for the middle of an input has batch tokens and no
        // such fact.
        &&& forall|y: int|
            0 <= y < exit_of(d, r, m).len() && (#[trigger] exit_of(
                d,
                r,
                m,
            )[y] matches MemAssert::Stores { view, target } && is_const(target.group, -2)
                && placed_plain(view) && is_var(target.index, Var::Dim(DimId(0)))) ==> param_is(
                r.invocations[m].args.ints,
                x.key_params.token_count_param,
                output_count_before(b, b.requests@.len() as int),
            )
        &&& forall|y: int, o: (int, int), pt: Point|
            #![trigger index_says(d, r, m, y, b, o, pt)]
            0 <= y < exit_of(d, r, m).len() && (exit_of(d, r, m)[y] matches MemAssert::Stores {
                view,
                target,
            } && is_const(target.group, -2) && placed_plain(view)) && gives(b, o.0, o.1) && pt.len()
                > 0 && pt[0] == output_count_before(b, o.0) + o.1 ==> index_says(
                d,
                r,
                m,
                y,
                b,
                o,
                pt,
            )
    }
}

/// **All of these facts, for records 0 to `k`.**
#[verifier::opaque]
pub open spec fn kept_records_match(dx: DeploymentData, r: Run, x: KeptOutputsRun, k: nat) -> bool {
    &&& k
        < x.kinds.len()
    // The flag of a record is its plan's (`PlanOpened::keeps`).
    &&& forall|m: int|
        0 <= m <= k ==> #[trigger] (x.keeps)(m) == coral_plan_dataflow::kept_picks::keeps_outputs(
            dx,
            r.invocations[m].plan as int,
        )
    &&& forall|m: int|
        0 <= m <= k ==> #[trigger] kept_named(r, x, m) && writer_says(dx.den(), r, x, m)
    &&& forall|m: int, e: int|
        0 < m <= k && 0 <= e < dx.plans@[r.invocations[m].plan as int].entry@.len() && kept_pick(
            (#[trigger] entry_data(dx, r, m, e)).den(),
        ) ==> reader_counts(r, x, m)
}

} // verus!
