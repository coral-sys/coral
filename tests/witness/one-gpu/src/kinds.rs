//! **The records of the real session are the run's**: which plan each ran, what kind it is, the
//! steps that it ran and what it named (`lemma_kinds_and_steps`), of every state of a session of
//! this deployment that nothing stopped and that collected all of them. It follows from the
//! session's own clauses (`ExecutionParts::holds`), with what this deployment is, and one text says
//! it for each example's run.
//!
//! | What is shown | From what |
//! |---|---|
//! | the plan is the load plan for the load, else the token plan | the load is record 0 and no other, and there are two plans |
//! | the kinds are the load, then token rows | the token plan has no key of a request's own steps (`lemma_token_kind`) |
//! | which batched requests a record has, and how many steps each runs | each step gives an output, since the input stage does not sample (`lemma_no_sample`); the plan has room for `ROWS` steps, and where that is more than one, the submission told the outputs of each row (`row_outputs_match`) |
//! | the steps are the run's | the records take the run's steps in turn (`lemma_read_turn`) |
//!
//! That a row has its client's chain (`chain_of`) is not shown here: `chain` does.
#[cfg(verus_keep_ghost)]
use super::data::ValuePlace;
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::plan_numbers::*;
#[cfg(verus_keep_ghost)]
use super::fits::lemma_parts;
#[cfg(verus_keep_ghost)]
use super::is_run::OneParts;
use super::linked::*;
#[cfg(verus_keep_ghost)]
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::size::ROWS;
#[cfg(verus_keep_ghost)]
use super::told::*;
#[cfg(verus_keep_ghost)]
use super::world::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::PageReusePolicy;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::built_of::kinds::{
    record_contents, lemma_ran_next, token_record_contents,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::steps_ran;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::OpenCtx;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::plan_takes::{
    kind_of, leaves_values, lemma_leaves_none, lemma_value_kind, opened_kind,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::served::serves_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    lemma_load_names_key, lemma_load_names_step, load_names, step_across::names_over, with_kept,
    SubmittedAs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{
    batch_steps, frame_names, kept_names, lemma_back_name, lemma_batch_len, lemma_frame_key,
    lemma_kept_names, lemma_load_name, lemma_no_values_named, lemma_position_names_step,
    lemma_token_names, first_token_index, BatchedRequest,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{lemma_steps_all_give, steps_all_give};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::output_count_before;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{asserts_den, AssertData, DeploymentData, PlanData, TargetData, UnitData};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{
    is_var, item_key_ok, unit_in_stage, unit_keys_ok, names_step_as, KeyParts, Use,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_plans::{key_forms_ok, lemma_unit_keys, plan_in_stage, KeyForms};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, value_group};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{
    is_per_gpu_count, most_shard_tokens, range_live, range_items, ranges_live,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_values::about_value;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::request_plans::{
    by_request, computes, plan_keeps_state_by_request, has_group, in_group, is_target,
    lemma_back_group, stored,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Backend;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{ItemKey, MemAssert, ParamId};
use vstd::prelude::*;
// The core's `View` type, and vstd's trait of that name for the `@` of a vector.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Linear, TargetName, Var};
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- What this deployment is
/// No name of `ts` has the group of the step before a request's own, which is -3.
spec fn no_back(ts: Seq<TargetName>) -> bool {
    forall|i: int| 0 <= i < ts.len() ==> (#[trigger] ts[i]).group.linear.constant != -3
}

/// The deployment's plans.
proof fn lemma_one_plans()
    ensures
        one_d().plans.len() == 2 && one_d().plans[LOAD_PLAN as int] == load_execution_plan()
            && one_d().plans[TOKEN_PLAN as int] == token_execution_plan(),
{
    lemma_parts();
}

/// The deployment's graph, and the contracts of the kernels.
proof fn lemma_one_graph()
    ensures
        one_d().reference_graph == one_graph() && one_d().contracts[ContractId(
            unit_contract(TOKEN_PLAN as nat, 2),
        )] == look_contract(),
        one_d().contracts[ContractId(unit_contract(TOKEN_PLAN as nat, 3))] == pick_contract(),
{
    lemma_contract_list();
}

/// The token plan's units.
proof fn lemma_token_units()
    ensures
        token_execution_plan().units == token_steps() && token_steps().len() == 6,
{
}

/// The lookup's unit.
proof fn lemma_kernel_step()
    ensures
        token_steps().len() == 6 && token_steps()[2].binding == look_names()
            && token_steps()[2].contract == ContractId(unit_contract(TOKEN_PLAN as nat, 2)),
{
}

/// The token plan's one parameter.
proof fn lemma_token_param()
    ensures
        token_execution_plan().frame.params.contains_key(rows_param())
            && token_execution_plan().frame.params[rows_param()] == (ParamRange {
            lo: 1,
            hi: ROWS as int,
        }),
{
}

/// A parameter in front of it, where there is one, is never as many as the rows may be.
proof fn lemma_token_front()
    ensures
        forall|p: ParamId|
            p.0 < ROWS_PARAM && #[trigger] token_execution_plan().frame.params.contains_key(p)
                ==> token_execution_plan().frame.params[p].hi < ROWS,
{
}

/// `lemma_token_param` and `lemma_token_front`, of the deployment's plan.
proof fn lemma_token_params()
    ensures
        one_d().plans[TOKEN_PLAN as int].frame.params.contains_key(rows_param())
            && one_d().plans[TOKEN_PLAN as int].frame.params[rows_param()].hi == ROWS,
        forall|p: ParamId|
            p.0 < ROWS_PARAM
                && #[trigger] one_d().plans[TOKEN_PLAN as int].frame.params.contains_key(p)
                ==> one_d().plans[TOKEN_PLAN as int].frame.params[p].hi < ROWS,
{
    hide(one_d);
    hide(token_execution_plan);
    lemma_one_plans();
    lemma_token_param();
    lemma_token_front();
}

/// No port or output of the token plan names the step before its own.
proof fn lemma_ports_no_back(u: int)
    requires
        0 <= u < 6,
    ensures
        no_back(token_steps()[u].binding.inputs) && no_back(token_steps()[u].binding.outputs),
{
    assert(no_back(client_names().inputs) && no_back(client_names().outputs));
    assert(no_back(look_names().inputs) && no_back(look_names().outputs));
    assert(no_back(pick_names().inputs) && no_back(pick_names().outputs));
    assert(no_back(back_names().inputs) && no_back(back_names().outputs));
    assert(no_back(read_names().inputs) && no_back(read_names().outputs));
    lemma_step_names(u);
}

/// The names of each unit.
proof fn lemma_step_names(u: int)
    requires
        0 <= u < 6,
    ensures
        ({
            let b = token_steps()[u].binding;
            b == client_names() || b == look_names() || b == pick_names() || b == back_names() || b
                == read_names()
        }),
{
    assert(u == 0 || u == 1 || u == 2 || u == 3 || u == 4 || u == 5);
}

/// The value that the fact stores, if any, is not of the step before.
spec fn fact_no_back(a: MemAssert) -> bool {
    a matches MemAssert::Stores { target, .. } ==> target.group.linear.constant != -3
}

/// A fact about a value under a name that is not of the step before.
proof fn lemma_states_no_back(p: ValuePlace, items: Linear, name: TargetName)
    requires
        name.group.linear.constant != -3,
    ensures
        fact_no_back(states(p, items, name)),
{
}

/// The groups of the names.
proof fn lemma_name_groups(n: nat)
    ensures
        row_name(n).group.linear.constant == -2 && load_name(n).group.linear.constant == -1,
{
}

/// Nor does a value stored at the plan's start name the step before.
proof fn lemma_entry_no_back()
    ensures
        forall|i: int|
            0 <= i < token_execution_plan().entry.len() ==> fact_no_back(
                #[trigger] token_execution_plan().entry[i],
            ),
{
    let n = row_count();
    lemma_name_groups(3);
    lemma_name_groups(1);
    lemma_name_groups(0);
    lemma_name_groups(2);
    lemma_states_no_back(table_place(TABLE), num(1), load_name(3));
    lemma_states_no_back(position_place(SOURCE), n, row_name(1));
    lemma_states_no_back(token_place(SOURCE), n, row_name(0));
    lemma_states_no_back(settings_place(SOURCE), n, row_name(2));
    lemma_more_facts();
    let es = token_execution_plan().entry;
    assert forall|i: int| 0 <= i < es.len() implies fact_no_back(#[trigger] es[i]) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i >= 4);
    }
}

/// Nor does one stored at its end.
proof fn lemma_exit_no_back()
    ensures
        forall|i: int|
            0 <= i < token_execution_plan().exit.len() ==> fact_no_back(
                #[trigger] token_execution_plan().exit[i],
            ),
{
    lemma_name_groups(3);
    lemma_name_groups(5);
    lemma_states_no_back(table_place(TABLE), num(1), load_name(3));
    lemma_states_no_back(picked_place(OUTBOX), row_count(), row_name(5));
    lemma_states_no_back(picked_place(PICKED), row_count(), row_name(5));
    lemma_more_facts();
    let es = token_execution_plan().exit;
    assert forall|i: int| 0 <= i < es.len() implies fact_no_back(#[trigger] es[i]) by {
        assert(i == 0 || i == 1 || i >= 2);
    }
}

/// The value that the fact stores, if any, is no auxiliary input of a request.
spec fn fact_no_value(a: MemAssert) -> bool {
    a matches MemAssert::Stores { target, .. } ==> target.group.linear.constant > -5
}

/// The same of the plan's data.
proof fn lemma_fact_no_value(a: AssertData)
    requires
        fact_no_value(a.den()),
    ensures
        !about_value(a),
{
    reveal(AssertData::den);
    if about_value(a) {
        let t = a->Stores_target;
        let k = choose|k: u64| is_const(t.group.den(), #[trigger] value_group(k));
        assert(a.den()->Stores_target.group == t.group.den());
        assert(value_group(k) <= -5);
    }
}

/// A value stored under a name of a group above -5 is no auxiliary input of a request.
proof fn lemma_states_no_value(p: ValuePlace, items: Linear, name: TargetName)
    requires
        name.group.linear.constant > -5,
    ensures
        fact_no_value(states(p, items, name)),
{
}

/// No auxiliary input is stored at the load plan's start: only the weight is.
proof fn lemma_load_no_value()
    ensures
        forall|i: int|
            0 <= i < load_execution_plan().entry.len() ==> fact_no_value(
                #[trigger] load_execution_plan().entry[i],
            ),
{
    lemma_name_groups(3);
    let es = load_execution_plan().entry;
    assert(es.len() == 1 && es[0] is Stores && es[0]->Stores_target == load_name(3));
}

/// Nor is one stored at the token plan's start.
proof fn lemma_token_no_value()
    ensures
        forall|i: int|
            0 <= i < token_execution_plan().entry.len() ==> fact_no_value(
                #[trigger] token_execution_plan().entry[i],
            ),
{
    let n = row_count();
    lemma_name_groups(3);
    lemma_name_groups(1);
    lemma_name_groups(0);
    lemma_name_groups(2);
    lemma_states_no_value(table_place(TABLE), num(1), load_name(3));
    lemma_states_no_value(position_place(SOURCE), n, row_name(1));
    lemma_states_no_value(token_place(SOURCE), n, row_name(0));
    lemma_states_no_value(settings_place(SOURCE), n, row_name(2));
    lemma_more_facts();
    let es = token_execution_plan().entry;
    assert forall|i: int| 0 <= i < es.len() implies fact_no_value(#[trigger] es[i]) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i >= 4);
    }
}

/// So the data of a plan `g` that stores none at its start speaks of none there.
proof fn lemma_plan_no_value(p: PlanData, g: ExecutionPlan)
    requires
        p.den() == g,
        forall|i: int| 0 <= i < g.entry.len() ==> fact_no_value(#[trigger] g.entry[i]),
    ensures
        forall|x: int| 0 <= x < p.entry@.len() ==> !about_value(#[trigger] p.entry@[x]),
{
    lemma_denotation_fields(p);
    assert(g.entry.len() == p.entry@.len());
    assert forall|x: int| 0 <= x < p.entry@.len() implies !about_value(#[trigger] p.entry@[x]) by {
        assert(g.entry[x] == p.entry@[x].den());
        lemma_fact_no_value(p.entry@[x]);
    }
}

/// The data of the load plan denotes the load plan.
proof fn lemma_load_data(raw: DeploymentData)
    requires
        raw.den() == one_d(),
    ensures
        raw.plans@[LOAD_PLAN as int].den() == load_execution_plan(),
{
    lemma_one_plans();
    assert(raw.den().plans == raw.plans@.map_values(|x: PlanData| x.den()));
    assert(raw.den().plans[LOAD_PLAN as int] == raw.plans@[LOAD_PLAN as int].den());
}

/// **No plan reads an auxiliary input of a request, so none leaves one.**
proof fn lemma_no_values(raw: DeploymentData, q: int)
    requires
        raw.den() == one_d(),
    ensures
        !leaves_values(raw, q),
{
    lemma_load_data(raw);
    lemma_token_data(raw);
    lemma_load_no_value();
    lemma_token_no_value();
    lemma_plan_no_value(raw.plans@[LOAD_PLAN as int], load_execution_plan());
    lemma_plan_no_value(raw.plans@[TOKEN_PLAN as int], token_execution_plan());
    assert forall|p: int, x: int|
        0 <= p < raw.plans@.len() && 0 <= x < raw.plans@[p].entry@.len() implies !about_value(
        #[trigger] raw.plans@[p].entry@[x],
    ) by {
        assert(p == LOAD_PLAN || p == TOKEN_PLAN);
    }
    lemma_leaves_none(raw, q);
}

/// What the plan's data denotes, field by field.
proof fn lemma_denotation_fields(p: PlanData)
    ensures
        p.den().units == p.units@.map_values(|u: UnitData| u.den()) && p.den().entry == asserts_den(
            p.entry@,
        ) && p.den().exit == asserts_den(p.exit@),
{
    reveal(PlanData::den);
}

/// The data of the token plan denotes the token plan.
proof fn lemma_token_data(raw: DeploymentData)
    requires
        raw.den() == one_d(),
    ensures
        raw.plans@.len() == 2 && raw.plans@[TOKEN_PLAN as int].den() == token_execution_plan(),
{
    lemma_one_plans();
    assert(raw.den().plans == raw.plans@.map_values(|x: PlanData| x.den()));
    assert(raw.den().plans[TOKEN_PLAN as int] == raw.plans@[TOKEN_PLAN as int].den());
}

/// The token plan's data computes (`computes`): its lookup has body nodes.
proof fn lemma_token_computes(p: PlanData)
    requires
        p.den() == token_execution_plan(),
    ensures
        computes(p),
{
    lemma_token_units();
    lemma_kernel_step();
    lemma_denotation_fields(p);
    assert(p.units@.len() == 6);
    assert(p.den().units[2] == p.units@[2].den());
    assert(look_names().body_nodes.len() >= 1);
    let b = p.units@[2].binding;
    assert(b.den().body_nodes.len() == b.body_nodes@.len());
    assert(p.units@[2].den().binding == b.den());
    reveal(computes);
}

/// The kind of the token plan's records.
proof fn lemma_kind_of_plan(p: PlanData)
    requires
        p.den() == token_execution_plan(),
    ensures
        kind_of(p, false, by_request(p)) is Tokens,
{
    lemma_token_computes(p);
    if plan_keeps_state_by_request(p) {
        lemma_back_group(p);
    }
    if has_group(p, -3) {
        reveal(has_group);
        let t = choose|t: TargetData| #[trigger] is_target(p, t) && in_group(t, -3);
        lemma_target_group(p, t);
        assert(false);
    }
}

/// The token plan states a value at its start.
proof fn lemma_token_stores()
    ensures
        token_execution_plan().entry.len() > 0 && token_execution_plan().entry[0] is Stores,
{
}

/// **The records of the token plan are token rows**: the plan states values at its start, it
/// computes, and no key of it is of a request's step before.
proof fn lemma_token_kind(raw: DeploymentData)
    requires
        raw.den() == one_d(),
    ensures
        raw.plans@.len() == 2,
        opened_kind(
            raw,
            TOKEN_PLAN as int,
            false,
            by_request(raw.plans@[TOKEN_PLAN as int]),
        ) is Tokens,
{
    lemma_token_data(raw);
    lemma_kind_of_plan(raw.plans@[TOKEN_PLAN as int]);
    lemma_token_stores();
    lemma_no_values(raw, TOKEN_PLAN as int);
    lemma_value_kind(raw, TOKEN_PLAN as int, 0, false, by_request(raw.plans@[TOKEN_PLAN as int]));
}

/// The group of a target of the token plan is not -3.
proof fn lemma_target_group(p: PlanData, t: TargetData)
    requires
        p.den() == token_execution_plan(),
        is_target(p, t),
    ensures
        t.group.linear.constant != -3,
{
    reveal(is_target);
    if exists|u: int|
        0 <= u < p.units@.len() && ((#[trigger] p.units@[u]).binding.inputs@.contains(t)
            || p.units@[u].binding.outputs@.contains(t)) {
        let u = choose|u: int|
            0 <= u < p.units@.len() && ((#[trigger] p.units@[u]).binding.inputs@.contains(t)
                || p.units@[u].binding.outputs@.contains(t));
        lemma_port_group(p, u, t);
    } else if exists|x: int| 0 <= x < p.entry@.len() && stored(#[trigger] p.entry@[x]) == Some(t) {
        let x = choose|x: int| 0 <= x < p.entry@.len() && stored(#[trigger] p.entry@[x]) == Some(t);
        lemma_entry_no_back();
        lemma_denotation_fields(p);
        assert(p.den().entry[x] == p.entry@[x].den());
        lemma_stored_group(p.entry@[x], t);
    } else {
        let x = choose|x: int| 0 <= x < p.exit@.len() && stored(#[trigger] p.exit@[x]) == Some(t);
        lemma_exit_no_back();
        lemma_denotation_fields(p);
        assert(p.den().exit[x] == p.exit@[x].den());
        lemma_stored_group(p.exit@[x], t);
    }
}

/// A stored value's group.
proof fn lemma_stored_group(a: AssertData, t: TargetData)
    requires
        stored(a) == Some(t) && fact_no_back(a.den()),
    ensures
        t.group.linear.constant != -3,
{
    reveal(AssertData::den);
    assert(t.den().group.linear.constant == t.group.linear.constant);
}

/// A port's group.
proof fn lemma_port_group(p: PlanData, u: int, t: TargetData)
    requires
        p.den() == token_execution_plan(),
        0 <= u < p.units@.len(),
        p.units@[u].binding.inputs@.contains(t) || p.units@[u].binding.outputs@.contains(t),
    ensures
        t.group.linear.constant != -3,
{
    lemma_token_units();
    lemma_denotation_fields(p);
    assert(p.den().units.len() == p.units@.len());
    lemma_ports_no_back(u);
    let (g, b) = (token_execution_plan(), p.units@[u].binding);
    assert(p.den().units[u] == p.units@[u].den());
    assert(g.units[u].binding == b.den());
    assert(t.den().group.linear.constant == t.group.linear.constant);
    if b.inputs@.contains(t) {
        let i = b.inputs@.index_of(t);
        assert(b.den().inputs[i] == t.den());
    } else {
        let i = b.outputs@.index_of(t);
        assert(b.den().outputs[i] == t.den());
    }
}

/// The lookup's unit and its contract.
proof fn lemma_kernel_unit()
    ensures
        plan_unit(one_d(), TOKEN_PLAN as nat, 2).binding == look_names() && contract_of(
            one_d(),
            TOKEN_PLAN as nat,
            2,
        ) == look_contract(),
        one_d().plans.len() == 2 && one_d().plans[TOKEN_PLAN as int].units.len() == 6,
{
    lemma_one_plans();
    lemma_one_graph();
    lemma_token_units();
    lemma_kernel_step();
}

/// Node 4, which the lookup computes, is not of stage 1.
proof fn lemma_not_in_input()
    ensures
        !optimized_graph(one_d()).stages[StageId(1)].contains(node_id(4)),
{
    lemma_one_graph();
    lemma_derive_fields(one_d().reference_graph, one_d().cert);
    assert(one_graph().stages[StageId(1)] == one_stage(1) && one_graph().stages.contains_key(
        StageId(1),
    ));
    assert(!one_stage(1).contains(base_id(node_id(4))));
}

/// **The token plan does not sample the steps of the input stage**: the lookup computes a value
/// under the key of a row, and stage 1 has none.
proof fn lemma_no_sample(f: KeyForms)
    requires
        key_forms_ok(one_d(), f),
    ensures
        !serves_at(f.plans@[TOKEN_PLAN as int].stages@, StageId(1), Use::BatchToken),
{
    hide(one_d);
    if serves_at(f.plans@[TOKEN_PLAN as int].stages@, StageId(1), Use::BatchToken) {
        lemma_kernel_unit();
        lemma_not_in_input();
        reveal(key_forms_ok);
        assert(f.plans@[TOKEN_PLAN as int].stages@[1].at(Use::BatchToken));
        assert(plan_in_stage(one_d(), TOKEN_PLAN as nat, 1, Use::BatchToken));
        reveal(plan_in_stage);
        let b = look_names();
        assert(unit_in_stage(
            optimized_graph(one_d()).stages[StageId(1)],
            contract_of(one_d(), TOKEN_PLAN as nat, 2),
            plan_unit(one_d(), TOKEN_PLAN as nat, 2).binding,
            Use::BatchToken,
        ));
        reveal(unit_in_stage);
        assert(names_step_as(b, b.item_group, b.item_index, Use::BatchToken));
        assert(b.body_nodes[b.body_nodes.len() - 1] == node_id(4));
    }
}

/// The lookup computes, and its items are the plan's count of rows.
proof fn lemma_look_items()
    ensures
        look_contract().items == plain(row_count()) && look_contract().body.len() > 0,
        row_count().terms.len() == 1 && row_count().terms[0] == (1int, Var::Param(rows_param())),
{
}

/// A kernel that computes for as many items as `rows_param` counts, in a plan where no parameter in
/// front of it may be as many: that is the number of the token rows or of the picks. It is no GPU's
/// own count of rows, for such a plan has the record's rows as a parameter in front, which may be
/// as many at least.
proof fn lemma_items_counted(
    ns: IMap<GraphNodeId, GraphNode>,
    f: ArgFrame,
    n: KeyParts,
    k: KernelContract,
    b: Binding,
)
    requires
        unit_keys_ok(ns, n, k, b) && ranges_live(f, n, k, b),
        f.params.contains_key(rows_param()) && f.params[rows_param()].hi == ROWS,
        forall|p: ParamId|
            p.0 < ROWS_PARAM && #[trigger] f.params.contains_key(p) ==> f.params[p].hi < ROWS,
        k.items.linear.terms.len() == 1 && k.items.linear.terms[0] == (
            1int,
            Var::Param(rows_param()),
        ) && k.body.len() > 0,
    ensures
        n.token_count_param == ROWS_PARAM || n.picks == ROWS_PARAM,
{
    assert(item_key_ok(n, k, b)) by {
        reveal(unit_keys_ok);
    }
    reveal(item_key_ok);
    let (r, q) = (
        seq![(1int, Var::Param(ParamId(n.token_count_param as nat)))],
        seq![(1int, Var::Param(ParamId(n.picks as nat)))],
    );
    if is_var(k.items, Var::Param(ParamId(n.token_count_param as nat))) {
        assert(k.items.linear.terms =~= r);
        assert(r[0] == k.items.linear.terms[0]);
    } else if is_var(k.items, Var::Param(ParamId(n.picks as nat))) {
        assert(k.items.linear.terms =~= q);
        assert(q[0] == k.items.linear.terms[0]);
    } else {
        assert(range_items(n, k, b));
        assert(range_live(f, n, b.item_index.linear.constant, k.items)) by {
            reveal(ranges_live);
        }
        reveal(range_live);
        let own = choose|q: int| #[trigger]
            is_per_gpu_count(n, k.items, q) && f.params.contains_key(
                ParamId((n.per_gpu_counts.0 + q) as nat),
            ) && f.params[ParamId((n.per_gpu_counts.0 + q) as nat)].hi == most_shard_tokens(
                f,
                n.per_gpu_counts,
            ) && most_shard_tokens(f, n.per_gpu_counts) <= f.params[ParamId(
                n.token_count_param as nat,
            )].hi;
        assert(k.items.linear.terms[0] == (
            1int,
            Var::Param(ParamId((n.per_gpu_counts.0 + own) as nat)),
        ));
        assert(f.params.contains_key(ParamId(n.token_count_param as nat)));
    }
}

/// **One parameter counts the token rows or the picks**, whichever the keys' check reported: the
/// kernel's items are as many.
proof fn lemma_count_param(f: KeyForms)
    requires
        key_forms_ok(one_d(), f),
    ensures
        f.parts.token_count_param == ROWS_PARAM || f.parts.picks == ROWS_PARAM,
{
    hide(one_d);
    lemma_kernel_unit();
    lemma_unit_keys(one_d(), f, TOKEN_PLAN as nat, 2);
    lemma_look_items();
    lemma_token_params();
    lemma_items_counted(
        optimized_graph(one_d()).nodes,
        one_d().plans[TOKEN_PLAN as int].frame,
        f.parts,
        look_contract(),
        look_names(),
    );
}

// ---------------------------------------------------------------- The rows of a record
/// How many steps each batched request of record `k` runs: all of the record's where there is one
/// row, else one. So batched request `r` begins at token row `r`.
pub open spec fn row_len(k: nat) -> nat {
    if n_batch(k) == 1 {
        n_rows(k)
    } else {
        1
    }
}

/// **`kind` is the token rows of record `k`**: a batched request for each client, with the steps
/// that the run gives it, each of which gives an output.
pub open spec fn rows_here(kind: SubmittedAs, k: nat) -> bool {
    kind matches SubmittedAs::Tokens(b) && b.wf() && b.requests@.len() == n_batch(k) && forall|
        r: int,
    |
        0 <= r < n_batch(k) ==> {
            let x = #[trigger] b.requests@[r];
            x.first == step_at(k, r as nat) && x.count == row_len(k) && x.emit_count() == row_len(k)
                && x.emit_first() == 0 && x.outputs_inside()
        }
}

/// What the submission of record `k` told of its batch: as many outputs for each row as the
/// record's rows run steps.
pub open spec fn row_outputs_match(kind: SubmittedAs, k: nat) -> bool {
    kind matches SubmittedAs::Tokens(b) ==> batch_outputs_match(b, k)
}

/// The batch `b` has a row for each of record `k`'s, with as many outputs as that one runs steps.
pub open spec fn batch_outputs_match(b: Batch, k: nat) -> bool {
    n_batch(k) <= b.requests@.len() && forall|r: int|
        0 <= r < n_batch(k) ==> (#[trigger] b.requests@[r]).emit_count() == row_len(k)
}

/// It was told of each token record, where the plan has room for more than one step: with room for
/// one, the plan's count says it.
pub open spec fn batches_outputs_match(kinds: Seq<SubmittedAs>) -> bool {
    ROWS > 1 ==> forall|k: int|
        1 <= k < n_records() && k < kinds.len() ==> row_outputs_match(#[trigger] kinds[k], k as nat)
}

/// Where every step of every batched request gives an output, the batch has as many outputs as
/// token rows; and rows `m` to `n - 1` have one token row each at least.
proof fn lemma_each_counts(b: Batch, m: int, n: int)
    requires
        steps_all_give(b),
        0 <= m <= n <= b.requests@.len(),
    ensures
        output_count_before(b, n) == first_token_index(b.den(), n) && first_token_index(b.den(), n)
            >= first_token_index(b.den(), m) + n - m,
    decreases n,
{
    b.lemma_batch();
    if n > 0 {
        lemma_each_counts(
            b,
            if m < n {
                m
            } else {
                n - 1
            },
            n - 1,
        );
        reveal(steps_all_give);
        assert(1 <= b.requests@[n - 1].count == b.requests@[n - 1].emit_count());
        assert(b.den()[n - 1].count == b.requests@[n - 1].count);
    }
}

/// **How many batched requests record `k` has, and how many steps each runs**: no more than the
/// plan has room for, and as the submission told it.
proof fn lemma_rows_counted(b: Batch, k: nat)
    requires
        b.wf() && steps_all_give(b),
        1 <= k < n_records(),
        1 <= first_token_index(b.den(), b.den().len() as int) <= ROWS,
        ROWS > 1 ==> batch_outputs_match(b, k),
    ensures
        b.requests@.len() == n_batch(k),
        forall|r: int| 0 <= r < n_batch(k) ==> (#[trigger] b.requests@[r]).count == row_len(k),
{
    let (len, m) = (b.requests@.len() as int, n_batch(k) as int);
    b.lemma_batch();
    reveal(steps_all_give);
    reveal_with_fuel(first_token_index, 3);
    lemma_each_counts(b, 0, len);
    if ROWS == 1 {
        assert(len == 1 && m == 1);
        assert(b.den()[0].count == b.requests@[0].count);
    } else {
        assert forall|r: int| 0 <= r < m implies (#[trigger] b.requests@[r]).count == row_len(k)
            && b.den()[r].count == row_len(k) by {
            assert(b.requests@[r].emit_count() == row_len(k));
        }
        assert(m == 1 || m == 2);
        assert(first_token_index(b.den(), m) == n_rows(k) == ROWS);
        lemma_each_counts(b, m, len);
    }
}

/// What the rows of record `k` are, as its names read them.
spec fn rows_named(b: Seq<BatchedRequest>, k: nat) -> bool {
    &&& b.len() == n_batch(k) && batch_steps(b, b.len() as int) == steps_of(k)
    &&& forall|r: int|
        0 <= r < n_batch(k) ==> {
            let x = #[trigger] b[r];
            x.wf() && x.first == step_at(k, r as nat) && x.count == row_len(k) && x.chain.len()
                >= x.count && x.chain.last() == StepId(step_at(k, (r + row_len(k) - 1) as nat))
                && first_token_index(b, r) == r
        }
}

/// **The rows run the record's steps, one after the other**, and the chain of each ends at its last
/// one.
proof fn lemma_rows_run(b: Batch, k: nat)
    requires
        b.wf() && steps_all_give(b) && 1 <= k < n_records(),
        batch_steps(b.den(), b.den().len() as int) == steps_of(k),
        b.requests@.len() == n_batch(k),
        forall|r: int| 0 <= r < n_batch(k) ==> (#[trigger] b.requests@[r]).count == row_len(k),
    ensures
        rows_here(SubmittedAs::Tokens(b), k) && rows_named(b.den(), k),
{
    let (d, m, steps) = (b.den(), n_batch(k) as int, steps_of(k));
    b.lemma_batch();
    reveal_with_fuel(batch_steps, 3);
    reveal_with_fuel(first_token_index, 3);
    assert(m == 1 || m == 2);
    assert(steps[0] == StepId(step_at(k, 0)));
    assert(batch_steps(d, 1) =~= d[0].steps());
    assert(d[0].steps()[0] == StepId((d[0].first + 0) as nat));
    if m == 2 {
        assert(steps[1] == StepId(step_at(k, 1)));
        assert(steps =~= d[0].steps() + d[1].steps());
        assert(d[1].steps()[0] == StepId((d[1].first + 0) as nat));
        assert(steps[1] == d[1].steps()[0]);
    }
    assert forall|r: int| 0 <= r < m implies {
        let x = #[trigger] d[r];
        x.wf() && x.first == step_at(k, r as nat) && x.count == row_len(k) && x.chain.len()
            >= x.count && x.chain.last() == StepId(step_at(k, (r + row_len(k) - 1) as nat))
            && first_token_index(d, r) == r
    } by {
        assert(d[r].first == b.requests@[r].first && d[r].count == b.requests@[r].count);
        assert(d[r].wf());
        reveal(BatchedRequest::wf);
        let i = d[r].count - 1;
        assert(d[r].chain[d[r].chain.len() - d[r].count + i] == StepId((d[r].first + i) as nat));
    }
    assert forall|r: int| 0 <= r < m implies {
        let x = #[trigger] b.requests@[r];
        x.first == step_at(k, r as nat) && x.emit_count() == row_len(k) && x.emit_first() == 0
            && x.outputs_inside()
    } by {
        assert(d[r].first == step_at(k, r as nat));
        lemma_steps_all_give(b, r);
    }
}

// ---------------------------------------------------------------- What a record names
/// The step before token row `i` of record `k` in its client's chain, if there is one.
spec fn back_at(k: nat, i: int) -> Option<StepId> {
    let r = if n_batch(k) == 1 {
        0
    } else {
        i
    };
    let (c, j) = (chain_of(k, r as nat), chain_of(k, r as nat).len() - row_len(k) + i - r);
    if j > 0 {
        Some(c[j - 1])
    } else {
        None
    }
}

/// What record `k` names under key `x`: the load, its token rows, the step before each, the kept
/// outputs, and the chain of each batched request.
spec fn key_here(k: nat, x: ItemKey) -> Option<StepId> {
    let i = x.index;
    if x.group == -1 && i == 0 {
        Some(StepId(0))
    } else if x.group == -2 && 0 <= i < n_rows(k) {
        Some(StepId(step_at(k, i as nat)))
    } else if x.group == -3 && 0 <= i < n_rows(k) {
        back_at(k, i)
    } else if x.group == -4 && 0 <= i < kept_before(k).len() {
        Some(kept_before(k)[i])
    } else if 0 <= x.group < n_batch(k) && 0 <= i < chain_of(k, x.group as nat).len() {
        Some(chain_of(k, x.group as nat)[i])
    } else {
        None
    }
}

/// The run's names, by their keys.
proof fn lemma_range_key(k: nat, x: ItemKey)
    requires
        1 <= k < n_records(),
    ensures
        run_names(k).contains_key(x) == (key_here(k, x) is Some),
        key_here(k, x) matches Some(s) ==> run_names(k)[x] == s,
{
    assert(x == (ItemKey { group: x.group, index: x.index }));
    // One record at a time: what it names is one list of keys.
    if k == 1 {
        assert(run_names(k).contains_key(x) == (key_here(k, x) is Some) && (key_here(
            k,
            x,
        ) matches Some(s) ==> run_names(k)[x] == s));
    } else if k == 2 {
        assert(run_names(k).contains_key(x) == (key_here(k, x) is Some) && (key_here(
            k,
            x,
        ) matches Some(s) ==> run_names(k)[x] == s));
    } else {
        assert(run_names(k).contains_key(x) == (key_here(k, x) is Some) && (key_here(
            k,
            x,
        ) matches Some(s) ==> run_names(k)[x] == s));
    }
}

/// The same under the key of the step before token row `i`.
proof fn lemma_back_key(b: Seq<BatchedRequest>, k: nat, x: ItemKey)
    requires
        1 <= k < n_records() && rows_named(b, k),
        forall|r: int| 0 <= r < n_batch(k) ==> (#[trigger] b[r]).chain == chain_of(k, r as nat),
        x.group == -3 && 0 <= x.index < n_rows(k),
    ensures
        frame_names(b, StepId(0)).contains_key(x) == (key_here(k, x) is Some),
        key_here(k, x) matches Some(s) ==> frame_names(b, StepId(0))[x] == s,
{
    let i = x.index;
    assert(x == (ItemKey { group: -3, index: i }));
    let r = if n_batch(k) == 1 {
        0
    } else {
        i
    };
    assert(b[r].wf() && b[r].count == row_len(k) && b[r].chain == chain_of(k, r as nat));
    lemma_back_name(b, StepId(0), r, i - r);
}

/// What the names of the rows `b` have under key `x`, if `b` are the rows of record `k` on the
/// run's chains.
proof fn lemma_row_key(b: Seq<BatchedRequest>, k: nat, x: ItemKey)
    requires
        1 <= k < n_records() && rows_named(b, k),
        forall|r: int| 0 <= r < n_batch(k) ==> (#[trigger] b[r]).chain == chain_of(k, r as nat),
        x.group != -4,
    ensures
        frame_names(b, StepId(0)).contains_key(x) == (key_here(k, x) is Some),
        key_here(k, x) matches Some(s) ==> frame_names(b, StepId(0))[x] == s,
{
    // Hidden: 123,238 with it, 89,059 without (dearest of four seeds).
    hide(run_names);
    let i = x.index;
    assert(x == (ItemKey { group: x.group, index: i }));
    lemma_load_name(b, StepId(0));
    if x.group == -1 && i == 0 {
    } else if x.group == -2 && 0 <= i < n_rows(k) {
        lemma_token_names(b, StepId(0), i);
        assert(steps_of(k)[i] == StepId(step_at(k, i as nat)));
    } else if x.group == -3 && 0 <= i < n_rows(k) {
        lemma_back_key(b, k, x);
    } else if 0 <= x.group < n_batch(k) && 0 <= i < chain_of(k, x.group as nat).len() {
        assert(b[x.group].wf() && b[x.group].chain == chain_of(k, x.group as nat));
        lemma_position_names_step(b, StepId(0), x.group, i);
    } else if frame_names(b, StepId(0)).contains_key(x) {
        lemma_frame_key(b, StepId(0), x);
        assert(batch_steps(b, b.len() as int).len() == n_rows(k));
        if 0 <= x.group {
            assert(b[x.group].chain == chain_of(k, x.group as nat));
        }
    }
}

/// **What a record names, from the chains of its rows and the kept outputs**: with the run's
/// chains, what the run's record names.
proof fn lemma_row_names(b: Seq<BatchedRequest>, k: nat)
    requires
        1 <= k < n_records() && rows_named(b, k),
        forall|r: int| 0 <= r < n_batch(k) ==> (#[trigger] b[r]).chain == chain_of(k, r as nat),
    ensures
        kept_names(frame_names(b, StepId(0)), kept_before(k)) == run_names(k),
{
    let g = frame_names(b, StepId(0));
    let (f, n) = (kept_names(g, kept_before(k)), run_names(k));
    lemma_kept_names(g, kept_before(k));
    assert forall|x: ItemKey| #[trigger]
        f.contains_key(x) == n.contains_key(x) && (f.contains_key(x) ==> f[x] == n[x]) by {
        lemma_range_key(k, x);
        if x.group == -4 {
            assert(x == (ItemKey { group: -4, index: x.index }));
            if 0 <= x.index < kept_before(k).len() {
                let _ = kept_before(k)[x.index];
            }
        } else {
            lemma_row_key(b, k, x);
        }
    }
    assert(f =~= n);
}

/// The load record's names.
proof fn lemma_names_of_load()
    ensures
        load_names() == run_names(0),
{
    lemma_load_names_key();
    lemma_load_names_step();
    assert(load_names() =~= run_names(0));
}

// ---------------------------------------------------------------- The records of the session
/// **What piece `k` of the session's list is, short of its chains**: plan, kind, steps, and the
/// names once the chain of each row is known.
pub open spec fn record_like(
    plan: nat,
    steps: Seq<StepId>,
    names: coral_spec::execution::memory::Names,
    kind: SubmittedAs,
    k: nat,
) -> bool {
    &&& plan == plan_of(k) && steps == steps_of(k)
    &&& k == 0 ==> kind is Load && names == run_names(0)
    &&& k > 0 ==> rows_here(kind, k) && ends_here(kind->Tokens_0, k) && (chains_here(
        kind->Tokens_0,
        k,
    ) ==> names == run_names(k))
}

/// The chain of each row of record `k` ends at the row's last step.
pub open spec fn ends_here(b: Batch, k: nat) -> bool {
    b.den().len() == n_batch(k) && forall|r: int|
        0 <= r < n_batch(k) ==> (#[trigger] b.den()[r]).chain.len() > 0 && b.den()[r].chain.last()
            == StepId(step_at(k, (r + row_len(k) - 1) as nat))
}

/// Each row of record `k` has the chain that the run gives its client.
pub open spec fn chains_here(b: Batch, k: nat) -> bool {
    forall|r: int| 0 <= r < n_batch(k) ==> (#[trigger] b.den()[r]).chain == chain_of(k, r as nat)
}

/// **A record after the load has token rows, no more of them than the plan has room for**: from
/// what the session says of any record (`record_contents`), and what this deployment is.
proof fn lemma_token_record(
    c: OpenCtx,
    s: SubmittedInvocation,
    q: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
) -> (b: Batch)
    requires
        record_contents(one_d(), c, StageId(1), s, q, kind, prev),
        c.raw.den() == one_d() && key_forms_ok(one_d(), c.keys) && c.load_plan == LOAD_PLAN,
        q > 0,
    ensures
        s.plan == TOKEN_PLAN && kind == SubmittedAs::Tokens(b),
        b.wf() && steps_all_give(b) && 1 <= s.steps.len() <= ROWS && first_token_index(
            b.den(),
            b.den().len() as int,
        ) == s.steps.len(),
        s.steps == batch_steps(b.den(), b.den().len() as int) && names_over(
            s.names,
            kind,
            frame_names(b.den(), StepId(0)),
            prev,
        ),
        s.args.ints.contains_key(rows_param()) && s.args.ints[rows_param()] == s.steps.len(),
{
    hide(one_d);
    lemma_token_kind(c.raw);
    assert(s.plan == TOKEN_PLAN);
    let b = kind->Tokens_0;
    lemma_no_sample(c.keys);
    lemma_count_param(c.keys);
    lemma_one_count(s.args);
    b.lemma_batch();
    lemma_each_counts(b, 0, b.requests@.len() as int);
    lemma_batch_len(b.den(), b.den().len() as int);
    b
}

/// How many steps ran before record `k`, when those before it ran as many as the run's do.
proof fn lemma_ran_to(l: Seq<SubmittedInvocation>, k: nat)
    requires
        k < l.len() && k < n_records(),
        forall|j: int| 0 <= j < k ==> (#[trigger] l[j]).steps.len() == n_rows(j as nat),
    ensures
        steps_ran(l.take(k as int)) == step_at(k, 0),
    decreases k,
{
    if k > 0 {
        let j = (k - 1) as nat;
        lemma_ran_to(l, j);
        lemma_ran_next(l, j as int);
        assert(l[j as int].steps.len() == n_rows(j));
    } else {
        lemma_ran_next(l, 0);
    }
}

/// The steps of a token record of as many steps as the run's are the run's.
proof fn lemma_steps_here<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, k: nat)
    requires
        x.holds() && !x.stopped,
        1 <= k < n_records() && k < x.path.lists.2.len(),
        forall|j: int|
            0 <= j <= k ==> (#[trigger] x.path.lists.2[j]).steps.len() == n_rows(j as nat),
    ensures
        x.path.lists.2[k as int].steps == steps_of(k),
{
    let l = x.path.lists.2;
    x.lemma_read_turn(k as int);
    lemma_ran_to(l, k);
    let s = l[k as int].steps;
    assert(s.len() == n_rows(k) == steps_of(k).len());
    assert forall|i: int| 0 <= i < s.len() implies s[i] == steps_of(k)[i] by {
        assert(steps_of(k)[i] == StepId(step_at(k, i as nat)));
        assert(step_at(k, i as nat) == step_at(k, 0) + i);
    }
    assert(s =~= steps_of(k));
}

/// The rule's input stage is stage 1, and it has one edge for a request's chain and for the step
/// before.
pub open spec fn one_edge(rule: OneRule) -> bool {
    let l = OneRule::links(rule.words());
    l.input_stage == StageId(1) && l.across == l.input_edge
}

/// What the session says of record `k`, with the outputs kept before it.
proof fn lemma_kind_known<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, k: nat)
    requires
        x.holds() && !x.stopped,
        k < x.path.lists.2.len() && k < n_records(),
        x.startup.d == one_d() && one_edge(x.startup.rule),
        forall|j: int| 0 <= j < k ==> (#[trigger] x.path.lists.2[j]).plan == plan_of(j as nat),
    ensures
        record_contents(
            one_d(),
            x.path.opened.1,
            StageId(1),
            x.path.lists.2[k as int],
            k as int,
            x.kinds[k as int],
            kept_before(k),
        ),
        x.path.opened.1.raw.den() == one_d() && key_forms_ok(one_d(), x.path.opened.1.keys)
            && x.kinds.len() == x.path.lists.2.len(),
{
    hide(one_d);
    x.lemma_read_lens();
    x.lemma_read_kind(k as int);
    x.lemma_state_seen();
    super::kept_list::lemma_kept_list(x, x.path.opened.1, k);
}

/// **No record computes a value**, so none names one beside its rows and the kept outputs.
proof fn lemma_no_value_here<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    k: nat,
    b: Batch,
)
    requires
        x.holds() && !x.stopped,
        k < x.path.lists.2.len() && 1 <= k < n_records(),
        x.startup.d == one_d() && x.path.opened.1.load_plan == LOAD_PLAN,
        one_edge(x.startup.rule),
        forall|j: int| 0 <= j < k ==> (#[trigger] x.path.lists.2[j]).plan == plan_of(j as nat),
        forall|j: int| 1 <= j < k ==> rows_here(#[trigger] x.kinds[j], j as nat),
        x.kinds[k as int] == SubmittedAs::Tokens(b),
    ensures
        with_kept(SubmittedAs::Tokens(b), frame_names(b.den(), StepId(0)), kept_before(k))
            == kept_names(frame_names(b.den(), StepId(0)), kept_before(k)),
{
    hide(one_d);
    x.lemma_read_lens();
    lemma_kind_known(x, 0);
    assert(x.path.lists.2[0].plan == plan_of(0));
    assert(record_kind(x.kinds[0]) is Load);
    assert forall|i: int| 0 <= i < k implies !((#[trigger] x.kinds[i]) is Values) by {
        if i > 0 {
            assert(rows_here(x.kinds[i], i as nat));
        }
    }
    x.lemma_read_no_value(k as int);
    lemma_no_values_named(kept_names(frame_names(b.den(), StepId(0)), kept_before(k)));
}

/// A token record of the run's rows and steps is like the run's.
proof fn lemma_batch_like(b: Batch, s: SubmittedInvocation, k: nat)
    requires
        b.wf() && steps_all_give(b) && 1 <= k < n_records() && b.requests@.len() == n_batch(k),
        forall|r: int| 0 <= r < n_batch(k) ==> (#[trigger] b.requests@[r]).count == row_len(k),
        s.plan == TOKEN_PLAN && s.steps == steps_of(k) && s.steps == batch_steps(
            b.den(),
            b.den().len() as int,
        ),
        s.names == kept_names(frame_names(b.den(), StepId(0)), kept_before(k)),
    ensures
        record_like(s.plan, s.steps, s.names, SubmittedAs::Tokens(b), k),
{
    lemma_rows_run(b, k);
    if chains_here(b, k) {
        lemma_row_names(b.den(), k);
    }
}

/// `lemma_record_like` of a record after the load.
proof fn lemma_token_like<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, k: nat)
    requires
        x.holds() && !x.stopped,
        k < x.path.lists.2.len() && 1 <= k < n_records(),
        x.startup.d == one_d() && x.path.opened.1.load_plan == LOAD_PLAN,
        one_edge(x.startup.rule),
        forall|j: int|
            0 <= j < k ==> (#[trigger] x.path.lists.2[j]).steps.len() == n_rows(j as nat)
                && x.path.lists.2[j].plan == plan_of(j as nat),
        forall|j: int| 1 <= j < k ==> rows_here(#[trigger] x.kinds[j], j as nat),
        batches_outputs_match(x.kinds),
    ensures
        ({
            let s = x.path.lists.2[k as int];
            record_like(s.plan, s.steps, s.names, x.kinds[k as int], k) && s.steps.len() == n_rows(
                k,
            )
        }),
        x.path.lists.2[k as int].args.ints.contains_key(rows_param())
            && x.path.lists.2[k as int].args.ints[rows_param()] == n_rows(k),
{
    hide(one_d);
    let (s, c) = (x.path.lists.2[k as int], x.path.opened.1);
    lemma_kind_known(x, k);
    let b = lemma_token_record(c, s, k as int, x.kinds[k as int], kept_before(k));
    assert(ROWS > 1 ==> row_outputs_match(x.kinds[k as int], k));
    lemma_rows_counted(b, k);
    lemma_batch_rows(b, k);
    lemma_steps_here(x, k);
    x.lemma_read_plain(k as int, b);
    x.lemma_read_lens();
    x.lemma_state_seen();
    super::kept_list::lemma_kept_list(x, c, k);
    lemma_no_value_here(x, k, b);
    lemma_batch_like(b, s, k);
}

/// Record `k`, when the ones before it are the run's.
proof fn lemma_record_like<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, k: nat)
    requires
        x.holds() && !x.stopped,
        k < x.path.lists.2.len() && k < n_records(),
        x.startup.d == one_d() && x.path.opened.1.load_plan == LOAD_PLAN,
        one_edge(x.startup.rule),
        forall|j: int|
            0 <= j < k ==> (#[trigger] x.path.lists.2[j]).steps.len() == n_rows(j as nat)
                && x.path.lists.2[j].plan == plan_of(j as nat),
        forall|j: int| 1 <= j < k ==> rows_here(#[trigger] x.kinds[j], j as nat),
        batches_outputs_match(x.kinds),
    ensures
        ({
            let s = x.path.lists.2[k as int];
            record_like(s.plan, s.steps, s.names, x.kinds[k as int], k) && s.steps.len() == n_rows(
                k,
            )
        }),
        k > 0 ==> x.path.lists.2[k as int].args.ints.contains_key(rows_param())
            && x.path.lists.2[k as int].args.ints[rows_param()] == n_rows(k),
{
    hide(one_d);
    if k == 0 {
        lemma_kind_known(x, k);
        lemma_names_of_load();
        assert(x.path.lists.2[0].steps =~= steps_of(0));
    } else {
        lemma_token_like(x, k);
    }
}

/// A batch with the rows of the run's record `k` has as many token rows as that record.
proof fn lemma_batch_rows(b: Batch, k: nat)
    requires
        1 <= k < n_records() && b.requests@.len() == n_batch(k),
        forall|r: int| 0 <= r < n_batch(k) ==> (#[trigger] b.requests@[r]).count == row_len(k),
    ensures
        first_token_index(b.den(), b.den().len() as int) == n_rows(k),
{
    b.lemma_batch();
    reveal_with_fuel(first_token_index, 3);
    assert(b.den()[0].count == b.requests@[0].count);
    if n_batch(k) == 2 {
        assert(b.den()[1].count == b.requests@[1].count);
    }
}

/// The token plan's count of rows is at least 1, and at most the steps that the plan has room for,
/// in every arguments that fit the plan.
proof fn lemma_one_count(a: coral_spec::execution::memory::Args)
    requires
        args_ok(one_d(), TOKEN_PLAN as nat, a),
    ensures
        a.ints.contains_key(rows_param()) && 1 <= a.ints[rows_param()] <= ROWS,
{
    lemma_one_plans();
    lemma_token_param();
    let f = one_d().plans[TOKEN_PLAN as int].frame;
    assert(f.params.contains_key(rows_param()));
}

/// Records `0` to `k - 1` are the run's.
proof fn lemma_records_to<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, k: nat)
    requires
        x.holds() && !x.stopped,
        k <= x.path.lists.2.len() && k <= n_records(),
        x.startup.d == one_d() && x.path.opened.1.load_plan == LOAD_PLAN,
        one_edge(x.startup.rule),
        batches_outputs_match(x.kinds),
    ensures
        forall|j: nat|
            j < k ==> {
                let s = #[trigger] x.path.lists.2[j as int];
                record_like(s.plan, s.steps, s.names, x.kinds[j as int], j) && s.steps.len()
                    == n_rows(j)
            },
        forall|j: int|
            1 <= j < k ==> (#[trigger] x.path.lists.2[j]).args.ints.contains_key(rows_param())
                && x.path.lists.2[j].args.ints[rows_param()] == n_rows(j as nat),
    decreases k,
{
    hide(one_d);
    if k > 0 {
        let l = x.path.lists.2;
        lemma_records_to(x, (k - 1) as nat);
        assert forall|j: int| 0 <= j < k - 1 implies (#[trigger] l[j]).steps.len() == n_rows(
            j as nat,
        ) && l[j].plan == plan_of(j as nat) by {
            assert(l[j as nat as int] == l[j]);
        }
        assert forall|j: int| 1 <= j < k - 1 implies rows_here(#[trigger] x.kinds[j], j as nat) by {
            assert(l[j as nat as int] == l[j]);
        }
        lemma_record_like(x, (k - 1) as nat);
    }
}

/// **The session's records are the run's** in plan, kind and step, and in their names once the
/// chains of their rows are known: of every state of a session of this deployment that nothing
/// stopped, that collected all of them and has none on its way.
pub proof fn lemma_kinds_and_steps<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>)
    requires
        x.holds() && !x.stopped,
        x.own.ghost_readouts().collected == n_records() && x.own.ghost_readouts().flights.len()
            == 0,
        x.startup.d == one_d() && x.path.opened.1.load_plan == LOAD_PLAN,
        one_edge(x.startup.rule),
        batches_outputs_match(x.kinds),
    ensures
        x.path.lists.0.len() == n_records() && x.path.lists.2.len() == n_records() && x.kinds.len()
            == n_records(),
        forall|k: nat|
            k < n_records() ==> {
                let s = #[trigger] x.path.lists.2[k as int];
                record_like(s.plan, s.steps, s.names, x.kinds[k as int], k)
            },
        forall|k: int|
            1 <= k < n_records() ==> (#[trigger] x.path.lists.2[k]).args.ints.contains_key(
                rows_param(),
            ) && x.path.lists.2[k].args.ints[rows_param()] == n_rows(k as nat),
{
    hide(one_d);
    x.lemma_read_lens();
    lemma_records_to(x, n_records());
}

} // verus!
