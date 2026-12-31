//! **The four records of the real session are the example's** in plan, kind and step
//! (`lemma_kinds_and_steps`): the load, the record that takes in the prompt, and two rounds. Their
//! names follow from the rows of each (`lemma_names_are`).
//!
//! | What is shown | From what |
//! |---|---|
//! | record 0 is the load | the load is record 0 and no other |
//! | the others are of one request | a plan that names a request's prompt or the round before is of one (`lemma_plan_kind`) |
//! | each runs one step, so the steps are 0 to 3 | a round runs one; the record of the prompt as many as parameter 1 counts, which is 1 (`lemma_counts`) |
//! | record 1 takes the prompt in, records 2 and 3 are rounds | the looks at the steps (`chain::lemma_rows_are`) |
#[cfg(verus_keep_ghost)]
use {
    super::chain::{looks_right, rows_at},
    super::deploy::one_d,
    super::is_run::OneParts,
    super::linked::*,
    super::run::*,
    super::world::*,
    crate::model::block_words,
    crate::plans::{
        before_fact, input_plan, lemma_block_deployment, load_plan, num, p_rows, par, plain,
        prompt_fact, round_binding, round_contract, round_plan, weight_fact, BlockPart,
    },
    coral_runtime_execution::session::control::PageReusePolicy,
    coral_runtime_session::execution_state::built_of::{
        kinds::request_record_contents,
        shown::{ShownRound, ShownStep},
    },
    coral_runtime_execution::session::names::{
        lemma_load_names_key, lemma_load_names_step, load_names,
        plan_takes::{leaves_values, lemma_leaves_none, lemma_value_kind, opened_kind},
        SubmittedAs,
    },
    coral_runtime_table_checks::frame_names::last_step::{last_step_names, lemma_last_step_names},
    coral_plan_ir::data::{asserts_den, AssertData, DeploymentData, PlanData, UnitData, ViewData},
    coral_plan_units::key_forms::{is_const, is_var, port_key_ok, unit_keys_ok, value_group},
    coral_plan_units::key_plans::{key_forms_ok, lemma_unit_keys, KeyForms},
    coral_plan_ir::plugin::decode::DecodeSpec,
    coral_plan_dataflow::kept_stated::place_plain,
    coral_plan_dataflow::kept_values::about_value,
    coral_plan_dataflow::request_plans::{
        by_request, computes, plan_keeps_state_by_request, has_group, in_group, is_target,
        is_state_kept_by_request, stored,
    },
    coral_runtime_plugin::plugin::backend::Backend,
    coral_spec::execution::plan_verifier::*,
    coral_spec::model::graph::*,
    coral_spec::execution::memory::*,
};
use vstd::prelude::*;
// The `@` of a list: vstd's View trait, which the core's `View` type hides in the globs above.
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

/// **What record `k` of the session's list is**: its plan, its one step, and the rows that its
/// names stand for.
pub open spec fn record_like(plan: nat, steps: Seq<StepId>, kind: SubmittedAs, k: nat) -> bool {
    &&& plan == plan_of(k) && steps == seq![StepId(k)]
    &&& k == 0 ==> kind is Load
    &&& k > 0 ==> (kind matches SubmittedAs::OneRequest { last_step, .. } && last_step.wf(StepId(0))
        && last_step == rows_at(k))
}

/// **What a record names, from its rows.**
pub proof fn lemma_names_are(k: nat)
    requires
        1 <= k < 4,
    ensures
        last_step_names(rows_at(k), StepId(0)) == run_names(k),
{
    let (r, f, n) = (rows_at(k), last_step_names(rows_at(k), StepId(0)), run_names(k));
    lemma_last_step_names(r, StepId(0));
    assert(r.input[0] == StepId(1));
    assert forall|x: ItemKey| #[trigger]
        f.contains_key(x) == n.contains_key(x) && (f.contains_key(x) ==> f[x] == n[x]) by {
        if f.contains_key(x) {
            assert(x == round_key() || x == load_key() || x == before_key() || x == prompt_key());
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

// ---------------------------------------------------------------- What kind each plan is of
/// The data of plan `q` denotes the plan.
pub proof fn lemma_plan_data(raw: DeploymentData, q: int)
    requires
        raw.den() == one_d() && 0 <= q < 3,
    ensures
        raw.plans@.len() == 3 && raw.plans@[q].den() == one_d().plans[q],
{
    lemma_block_deployment();
    assert(raw.den().plans == raw.plans@.map_values(|x: PlanData| x.den()));
    assert(raw.den().plans[q] == raw.plans@[q].den());
}

/// What the plan's data denotes, field by field.
proof fn lemma_denotation_fields(p: PlanData)
    ensures
        p.den().units == p.units@.map_values(|u: UnitData| u.den()) && p.den().entry == asserts_den(
            p.entry@,
        ),
{
    reveal(PlanData::den);
}

/// Unit `u` computes as many values as its data lists.
proof fn lemma_unit_computes(p: PlanData, u: int)
    requires
        0 <= u < p.units@.len(),
    ensures
        p.den().units.len() == p.units@.len(),
        p.den().units[u].binding.body_nodes.len() == p.units@[u].binding.body_nodes@.len(),
{
    lemma_denotation_fields(p);
    let b = p.units@[u].binding;
    assert(p.den().units[u] == p.units@[u].den());
    assert(p.units@[u].den().binding == b.den());
    assert(b.den().body_nodes.len() == b.body_nodes@.len());
}

/// The plan of the prompt computes nothing: its two units are copies.
proof fn lemma_input_no_compute(p: PlanData)
    requires
        p.den() == input_plan(),
    ensures
        !computes(p),
{
    reveal(computes);
    assert(input_plan().units.len() == 2);
    assert(input_plan().units[0].binding.body_nodes.len() == 0
        && input_plan().units[1].binding.body_nodes.len() == 0);
    assert forall|u: int| 0 <= u < p.units@.len() implies (
    #[trigger] p.units@[u]).binding.body_nodes@.len() == 0 by {
        lemma_unit_computes(p, u);
        assert(u == 0 || u == 1);
    }
}

/// The plan of a round does: its kernel.
proof fn lemma_round_computes(p: PlanData)
    requires
        p.den() == round_plan(),
    ensures
        computes(p),
{
    reveal(computes);
    lemma_denotation_fields(p);
    assert(round_plan().units.len() == 3);
    assert(p.units@.len() == 3);
    lemma_unit_computes(p, 0);
    assert(round_binding().body_nodes.len() == 3);
}

/// Entry fact `i` of the plan names a value of group `g`.
proof fn lemma_entry_group(p: PlanData, i: int, g: int)
    requires
        0 <= i < p.den().entry.len(),
        p.den().entry[i] matches MemAssert::Stores { target, .. } && target.group == plain(num(g)),
    ensures
        has_group(p, g),
{
    lemma_denotation_fields(p);
    let a = p.entry@[i];
    assert(p.den().entry[i] == a.den());
    reveal(AssertData::den);
    let t = stored(a)->0;
    assert(t.den().group == plain(num(g)));
    assert(t.den().group.linear.terms.len() == t.group.linear.terms@.len());
    assert(t.den().group.linear.stride_terms.len() == t.group.linear.stride_terms@.len());
    assert(t.den().group.words.len() == t.group.words@.len());
    assert(is_target(p, t)) by {
        reveal(is_target);
    }
    assert(in_group(t, g));
    reveal(has_group);
}

/// Entry fact `i` of the plan is of the step before, in a place of its own: no word finds its
/// cells.
proof fn lemma_entry_own(p: PlanData, i: int)
    requires
        0 <= i < p.den().entry.len(),
        p.den().entry[i] matches MemAssert::Stores { view, target } && target.group == plain(
            num(-3),
        ) && forall|c: int|
            0 <= c < view.cells.len() ==> (#[trigger] view.cells[c]).offset.words.len() == 0,
    ensures
        plan_keeps_state_by_request(p),
{
    lemma_denotation_fields(p);
    let a = p.entry@[i];
    assert(p.den().entry[i] == a.den());
    reveal(AssertData::den);
    let (view, t) = (a->Stores_view, a->Stores_target);
    assert(t.den().group.linear.terms.len() == t.group.linear.terms@.len());
    assert(t.den().group.linear.stride_terms.len() == t.group.linear.stride_terms@.len());
    assert(t.den().group.words.len() == t.group.words@.len());
    assert(in_group(t, -3));
    assert(place_plain(a)) by {
        reveal(ViewData::den);
        reveal(place_plain);
        let v = p.den().entry[i]->Stores_view;
        assert(v == view.den() && v.cells.len() == view.cells@.len());
        assert forall|c: int| 0 <= c < view.cells@.len() implies (
        #[trigger] view.cells@[c]).offset.words@.len() == 0 by {
            assert(v.cells[c].offset.words.len() == 0);
            assert(v.cells[c] == view.cells@[c].den());
            assert(view.cells@[c].den().offset.words.len() == view.cells@[c].offset.words@.len());
        }
    }
    assert(is_state_kept_by_request(a));
    reveal(plan_keeps_state_by_request);
}

/// **No plan reads an auxiliary input of a request, so none leaves one**: each entry fact is of the
/// prompt, of the step before or of the weight.
proof fn lemma_no_values(raw: DeploymentData, q: int)
    requires
        raw.den() == one_d(),
    ensures
        !leaves_values(raw, q),
{
    lemma_block_deployment();
    lemma_plan_data(raw, 0);
    assert forall|p: int, x: int|
        0 <= p < raw.plans@.len() && 0 <= x < raw.plans@[p].entry@.len() implies !about_value(
        #[trigger] raw.plans@[p].entry@[x],
    ) by {
        lemma_plan_data(raw, p);
        let (d, a) = (raw.plans@[p], raw.plans@[p].entry@[x]);
        lemma_denotation_fields(d);
        assert(d.den().entry[x] == a.den());
        let e = d.den().entry;
        assert(e.len() == d.entry@.len());
        if p == 0 {
            assert(e =~= seq![prompt_fact(3, BlockPart::Whole)] && x == 0);
        } else if p == 1 {
            assert(e =~= seq![
                prompt_fact(1, BlockPart::RequestPart),
                before_fact(),
                weight_fact(0, par(p_rows())),
            ]);
            assert(x == 0 || x == 1 || x == 2);
        } else {
            assert(p == 2);
            assert(e =~= seq![weight_fact(3, num(1))] && x == 0);
        }
        assert(a.den() == prompt_fact(3, BlockPart::Whole) || a.den() == prompt_fact(
            1,
            BlockPart::RequestPart,
        ) || a.den() == before_fact() || a.den() == weight_fact(0, par(p_rows())) || a.den()
            == weight_fact(3, num(1)));
        reveal(AssertData::den);
        let t = a->Stores_target;
        assert(a.den()->Stores_target.group == t.group.den() && t.group.den().linear.constant
            >= -3);
        assert(forall|k: u64| !is_const(t.group.den(), #[trigger] value_group(k)));
    }
    lemma_leaves_none(raw, q);
}

/// **The records of plan 0 take a request's prompt in, and those of plan 1 run a round.**
proof fn lemma_plan_kind(raw: DeploymentData, q: int)
    requires
        raw.den() == one_d() && 0 <= q < 2,
    ensures
        raw.plans@.len() == 3,
        q == 0 ==> opened_kind(raw, 0, false, by_request(raw.plans@[0])) is TakesInput,
        q == 1 ==> opened_kind(raw, 1, false, by_request(raw.plans@[1])) is RunsStep,
{
    lemma_block_deployment();
    lemma_plan_data(raw, q);
    let p = raw.plans@[q];
    lemma_no_values(raw, q);
    if q == 0 {
        lemma_input_no_compute(p);
        lemma_entry_group(p, 0, 0);
        lemma_value_kind(raw, 0, 0, false, by_request(p));
    } else {
        lemma_round_computes(p);
        lemma_entry_group(p, 1, -3);
        assert(p.den().entry[1] == before_fact());
        assert(before_fact()->Stores_view.cells.len() == 1
            && before_fact()->Stores_view.cells[0].offset.words.len() == 0);
        lemma_entry_own(p, 1);
        lemma_value_kind(raw, 1, 1, false, by_request(p));
    }
}

// ---------------------------------------------------------------- Which parameters count
/// A term that is parameter `p` and is parameter `q`.
proof fn lemma_one_param(p: nat, q: nat)
    requires
        is_var(plain(par(p)), Var::Param(ParamId(q))),
    ensures
        p == q,
{
    let (a, b) = (seq![(1int, Var::Param(ParamId(p)))], seq![(1int, Var::Param(ParamId(q)))]);
    assert(plain(par(p)).linear.terms == a);
    assert(a[0] == b[0]);
}

/// The first two ports of the kernel: the prompt's words, counted by parameter 1, and the block
/// before, counted by parameter 2.
proof fn lemma_round_ports()
    ensures
        round_contract().inputs.len() == 3 && round_binding().inputs.len() == 3
            && round_binding().item_group == plain(num(-2)),
        round_contract().inputs[0].members == plain(par(1)) && round_binding().inputs[0].group
            == plain(num(0)),
        round_contract().inputs[1].members == plain(par(2)) && round_binding().inputs[1].group
            == plain(num(-3)),
{
}

/// **Parameter 1 counts the words of the prompt, and parameter 2 the rounds before**: the keys'
/// check has one form for the port of each.
pub proof fn lemma_counts(f: KeyForms)
    requires
        key_forms_ok(one_d(), f),
    ensures
        f.parts.past.count == 1 && f.parts.back.count == 2,
{
    lemma_block_deployment();
    lemma_unit_keys(one_d(), f, 1, 0);
    lemma_round_ports();
    let (k, b, ns) = (round_contract(), round_binding(), optimized_graph(one_d()).nodes);
    assert(contract_of(one_d(), 1, 0) == k && plan_unit(one_d(), 1, 0).binding == b);
    assert(port_key_ok(ns, f.parts, k, b, 0) && port_key_ok(ns, f.parts, k, b, 1)) by {
        reveal(unit_keys_ok);
    }
    reveal(port_key_ok);
    assert(is_var(k.inputs[0].members, Var::Param(ParamId(f.parts.past.count as nat))));
    assert(is_var(k.inputs[1].members, Var::Param(ParamId(f.parts.back.count as nat))));
    lemma_one_param(1, f.parts.past.count as nat);
    lemma_one_param(2, f.parts.back.count as nat);
}

/// The prompt has one word in every arguments that fit plan 0 or 1.
proof fn lemma_one_word(q: nat, a: Args)
    requires
        q < 2 && args_ok(one_d(), q, a),
    ensures
        a.ints.contains_key(ParamId(1)) && a.ints[ParamId(1)] == 1,
{
    lemma_block_deployment();
    let f = one_d().plans[q as int].frame;
    assert(f.params.contains_key(ParamId(1)) && f.params[ParamId(1)].lo == 1 && f.params[ParamId(
        1,
    )].hi == 1);
}

// ---------------------------------------------------------------- The records of the session
/// Record `k`, when the ones before it ran one step each.
proof fn lemma_record_like<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    a: ShownStep,
    b: ShownRound,
    c: ShownRound,
    k: nat,
)
    requires
        x.holds() && !x.stopped && looks_right(x, a, b, c),
        k < 4 && k < x.path.lists.2.len(),
        x.startup.d == one_d() && x.path.opened.1.load_plan == 2,
        forall|j: int| 0 <= j < k ==> (#[trigger] x.path.lists.2[j]).steps.len() == 1,
    ensures
        ({
            let s = x.path.lists.2[k as int];
            record_like(s.plan, s.steps, x.kinds[k as int], k) && s.names == run_names(k)
        }),
{
    let (s, o, kind) = (x.path.lists.2[k as int], x.path.opened.1, x.kinds[k as int]);
    x.lemma_read_lens();
    x.lemma_read_kind(k as int);
    lemma_plan_data(o.raw, 0);
    lemma_names_of_load();
    if k > 0 {
        assert(s.plan < 2);
        lemma_plan_kind(o.raw, s.plan as int);
        assert(kind is OneRequest);
        let (last_step, buffer_part) = (kind->OneRequest_last_step, kind->OneRequest_buffer_part);
        x.lemma_read_last(k as int);
        lemma_counts(o.keys);
        lemma_one_word(s.plan, s.args);
        assert(last_step.wf(StepId(0)) && s.steps == last_step.steps() && s.names
            == last_step_names(last_step, StepId(0)) && last_step.input.len() == 1) by {
            reveal(request_record_contents);
        }
        x.lemma_read_steps(k as int);
        super::chain::lemma_rows_are(x, a, b, c, k, last_step, buffer_part);
        lemma_names_are(k);
    }
}

/// **The session's four records are the example's**: of every state of a session of this deployment
/// that nothing stopped, that collected four records and has none on its way, whose steps 1 to 3
/// look right. No call says which plan a record runs. The looks do: step 1 has no step before it,
/// so record 1 takes in the input; steps 2 and 3 come after step 1, so their records run a round.
pub proof fn lemma_kinds_and_steps<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    a: ShownStep,
    b: ShownRound,
    c: ShownRound,
)
    requires
        x.holds() && !x.stopped,
        x.own.ghost_readouts().collected == 4 && x.own.ghost_readouts().flights.len() == 0,
        x.startup.d == one_d() && x.path.opened.1.load_plan == 2,
        <OneRule as DecodeSpec<OneOps>>::words(&x.startup.rule) == block_words(),
        looks_right(x, a, b, c),
    ensures
        x.path.lists.0.len() == 4 && x.path.lists.2.len() == 4 && x.kinds.len() == 4,
        forall|k: nat|
            k < 4 ==> {
                let s = #[trigger] x.path.lists.2[k as int];
                record_like(s.plan, s.steps, x.kinds[k as int], k) && s.names == run_names(k)
            },
{
    x.lemma_read_lens();
    lemma_record_like(x, a, b, c, 0);
    lemma_record_like(x, a, b, c, 1);
    lemma_record_like(x, a, b, c, 2);
    lemma_record_like(x, a, b, c, 3);
}

} // verus!
