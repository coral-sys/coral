//! **Where each plan gives its outputs to the host** (`output_opened`), looked up once for each
//! plan when the session opens (`open_output`): the session delivers an output from the packed rows
//! that the plan's exit fact states and a host unit reads (`output_fact`). A plan may have no such
//! place. For example, one for the middle of a long input computes no output, and the submission
//! must refuse a record of it with a batched request that would emit. A deployment in which no plan
//! has a place could answer nothing, and `open_plans` refuses it.
//!
//! The outputs are complete (`outputs_sized`, `check_outputs`): every exit fact that states the
//! output of batch tokens has rows of the output node's length, and without a pick table there is
//! one for each of the plan's batch tokens. The seal says only that such a fact is true of the
//! elements and rows that it states, so with a shorter fact nothing would be stated about the rest
//! of an output, or about a whole one.
use coral_runtime_table_checks::frame_names::kind::{stepless, InvocationKind};
use coral_runtime_table_checks::staged_facts::record_picks::PicksAt;
use coral_runtime_table_checks::staged_facts::rows_param::param_of;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_ir::facts::check_is_constant_linear;
use coral_plan_verifier::output_fact::{output_fact, OutputFact};
use coral_plan_ir::plugin::links::Links;
use super::OpenRefusal;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::staged_facts::rows_param::param_term,
    coral_plan_ir::bounds::input_bounds_ok,
    coral_graph_ir::data::GraphData,
    coral_plan_ir::data::{FrameData, PlanData, ViewData, asserts_den},
    coral_plan_ir::facts::lin_c,
    coral_plan_verifier::output_fact::{names_batch_token, output_fact_ok},
    coral_spec::execution::plan_verifier::{Deployment, optimized_graph},
    coral_spec::model::graph::ValueId,
    coral_spec::execution::memory::{MemAssert, ParamId},
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;

verus! {

/// **If plan `p` gives the output of the rule with links `l` to the host, it does so at `x`**
/// (`output_fact_ok`).
// verus-lint: allow(no-new-open-spec): one implication, which the readers of the kept place take as stated
pub open spec fn output_opened(d: Deployment, l: LinksV, p: nat, x: Option<OutputFact>) -> bool {
    x matches Some(f) ==> output_fact_ok(d, p, l.output, f)
}

/// Where plan `p`, whose records are of kind `kind`, gives the output of the rule with links `l` to
/// the host. `None`: nowhere.
pub fn open_output(d: &DeploymentData, l: &Links, p: usize, kind: InvocationKind) -> (x: Option<
    OutputFact,
>)
    requires
        input_bounds_ok(*d),
        p < d.plans@.len(),
    ensures
        output_opened(d.den(), l@, p as nat, x),
{
    if stepless(kind) || matches!(kind, InvocationKind::TakesValue) {
        return None;
    }
    output_fact(d, p, l.output.0, &mut 0)
}

/// The parameter that must count the rows of an output's exit fact, for a plan with pick table
/// `picks` whose keys count its batch tokens with `rows`: `rows` itself, if there is no pick table.
/// With one, the entries in use count them (`exits_counted`). A record that runs one step of one
/// request has one row. The other kinds give no output.
// verus-lint: allow(no-new-open-spec): one case split, which the check decides
pub open spec fn rows_counted(kind: InvocationKind, picks: Option<PicksAt>, rows: u64) -> Option<
    u64,
> {
    if (kind is Tokens || kind is RunsStep) && picks is None {
        Some(rows)
    } else {
        None
    }
}

/// If exit fact `a` states the output of the rule with links `l` for batch tokens, it states as
/// many elements in each row as the output node has at every step and, if `rows` is given, as many
/// rows as that parameter of plan `p` says. The plan must have that parameter: a bound by one that
/// it lacks has no value, so the fact would state nothing.
#[verifier::opaque]
pub open spec fn exit_sized(
    d: Deployment,
    l: LinksV,
    p: nat,
    rows: Option<u64>,
    a: MemAssert,
) -> bool {
    match a {
        MemAssert::Stores { view, target } => target.node == l.output && names_batch_token(target)
            ==> {
            &&& view.bounds.len() == 3
            &&& forall|id: ValueId|
                id.node == l.output ==> view.bounds[2] == lin_c(
                    #[trigger] (optimized_graph(d).lens)(id) as int,
                )
            &&& rows matches Some(n) ==> view.bounds[0] == param_term(n as nat)
                && d.plans[p as int].frame.params.contains_key(ParamId(n as nat))
        },
        _ => true,
    }
}

/// **Every exit fact of plan `p` that states outputs states whole outputs, and all of them**
/// (`exit_sized`). `kind` is what the plan's records do, `picks` its pick table
/// (`InvocationPlaces::picks`), and `rows` the parameter with which the keys count its batch tokens
/// (`KeyParts::rows`).
#[verifier::opaque]
pub open spec fn outputs_sized(
    d: Deployment,
    l: LinksV,
    p: nat,
    kind: InvocationKind,
    picks: Option<PicksAt>,
    rows: u64,
) -> bool {
    forall|x: int|
        0 <= x < d.plans[p as int].exit.len() ==> exit_sized(
            d,
            l,
            p,
            rows_counted(kind, picks, rows),
            #[trigger] d.plans[p as int].exit[x],
        )
}

/// The output node has `len` elements at every step.
spec fn output_len(d: Deployment, l: LinksV, len: u64) -> bool {
    forall|id: ValueId| id.node == l.output ==> #[trigger] (optimized_graph(d).lens)(id) == len
}

/// The number of elements of the output node, if it is a node of the graph.
fn find_len(d: &DeploymentData, l: &Links) -> (r: Option<u64>)
    ensures
        r matches Some(len) ==> output_len(d.den(), l@, len),
{
    if l.output.0 >= d.reference_graph.lens.len() as u64 {
        return None;
    }
    proof {
        reveal(DeploymentData::den);
        reveal(GraphData::den);
        lemma_derive_fields(d.den().reference_graph, d.den().cert);
    }
    Some(d.reference_graph.lens[l.output.0 as usize])
}

/// `exit_sized` of exit fact `a`, number `at.1` of plan `at.0`, decided; `len` is the output node's
/// length.
fn check_exit(
    d: &DeploymentData,
    l: &Links,
    len: Option<u64>,
    rows: Option<u64>,
    a: &AssertData,
    at: (usize, usize),
    kind: InvocationKind,
) -> (r: Result<(), OpenRefusal>)
    requires
        at.0 < d.plans@.len(),
        len matches Some(k) ==> output_len(d.den(), l@, k),
    ensures
        r is Ok ==> exit_sized(d.den(), l@, at.0 as nat, rows, a.den()),
{
    proof {
        reveal(exit_sized);
        reveal(AssertData::den);
        reveal(ViewData::den);
        reveal(PlanData::den);
        reveal(FrameData::den);
    }
    let (view, target) = match a {
        AssertData::Stores { view, target } => (view, target),
        _ => return Ok(()),
    };
    // A key whose group has the constant -2 is a batch token's, or includes more than that, so none
    // is missed.
    if target.node.base.0 != l.output.0 || target.node.sub != 0 || target.group.linear.constant
        != -2 {
        return Ok(());
    }
    // A record that computes values gives no output, so its plan states none.

    if matches!(kind, InvocationKind::TakesValue) {
        return Err(OpenRefusal::ValuePlanStatesOutput { plan: at.0, fact: at.1 });
    }
    let whole = match len {
        Some(k) => view.bounds.len() == 3 && check_is_constant_linear(&view.bounds[2], k as i128),
        None => false,
    };
    if !whole {
        return Err(OpenRefusal::OutputLength { plan: at.0, fact: at.1 });
    }
    let checked = rows;
    if let Some(n) = checked {
        let listed = n < d.plans[at.0].frame.params.len() as u64;
        if !listed || param_of(&view.bounds[0]) != Some(n) {
            return Err(OpenRefusal::OutputRows { plan: at.0, fact: at.1 });
        }
    }
    Ok(())
}

/// Decides `outputs_sized`. Refused: the first exit fact with rows of another length than the
/// output node's, or with another row count than `rows` if no pick table counts them.
pub fn check_outputs(
    d: &DeploymentData,
    l: &Links,
    p: usize,
    kind: InvocationKind,
    picks: &Option<PicksAt>,
    rows: u64,
) -> (r: Result<(), OpenRefusal>)
    requires
        p < d.plans@.len(),
    ensures
        r is Ok ==> outputs_sized(d.den(), l@, p as nat, kind, *picks, rows),
{
    let es = &d.plans[p].exit;
    let len = find_len(d, l);
    let counted = if matches!(kind, InvocationKind::Tokens | InvocationKind::RunsStep)
        && picks.is_none() {
        Some(rows)
    } else {
        None
    };
    assert(counted == rows_counted(kind, *picks, rows));
    let mut x: usize = 0;
    while x < es.len()
        invariant
            p < d.plans@.len(),
            *es == d.plans@[p as int].exit,
            x <= es@.len(),
            len matches Some(k) ==> output_len(d.den(), l@, k),
            forall|y: int|
                0 <= y < x ==> exit_sized(
                    d.den(),
                    l@,
                    p as nat,
                    counted,
                    (#[trigger] es@[y]).den(),
                ),
        decreases es@.len() - x,
    {
        check_exit(d, l, len, counted, &es[x], (p, x), kind)?;
        x += 1;
    }
    proof {
        reveal(outputs_sized);
        reveal(PlanData::den);
        assert(d.den().plans[p as int].exit == asserts_den(es@));
        assert forall|y: int| 0 <= y < d.den().plans[p as int].exit.len() implies exit_sized(
            d.den(),
            l@,
            p as nat,
            counted,
            #[trigger] d.den().plans[p as int].exit[y],
        ) by {
            assert(d.den().plans[p as int].exit[y] == es@[y].den());
        }
    }
    Ok(())
}

} // verus!
