//! **What verified startup establishes about a plan that reads outputs kept on the GPU**: it is a
//! plan that runs batch tokens (`lemma_feed_plan`), and its feed table counts those outputs by the
//! parameter that the plans' keys name for it (`lemma_feed_param`). Both lemmas are about the
//! plan's data alone, not about a session.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::names::plan_takes::{items_fit, plan_takes, ports_fit};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::naming_kind;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::record_feed::FeedAt;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_open_feed::{feed_opened, feed_port, feed_read, kept_counted, covers_tokens},
    rows_param::param_term,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit, unit_in_range};
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, ContractData, PlanData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, is_var, port_key_ok, unit_keys_ok};
use coral_plan_units::key_forms::KeyParts;
use coral_plan_units::key_plans::KeyForms;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_picks::{kept_pick, pick_followed, pick_form, picks_followed};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_unit_checked, name_facts};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, optimized_graph, plan_unit};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{DimId, ParamId, Var};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **A plan that reads outputs kept on the GPU runs batch tokens.** It has a port with the key of
/// kept outputs. That key occurs only together with the key of a batch token, and no unit of a plan
/// of another kind has both.
pub proof fn lemma_feed_plan(
    raw: DeploymentData,
    keys: KeyForms,
    q: int,
    f: FeedAt,
    kind: InvocationKind,
)
    requires
        input_bounds_ok(raw) && name_facts(raw, keys),
        0 <= q < raw.plans@.len(),
        feed_opened(raw, q, Some(f)),
        plan_takes(raw.den(), keys.parts, q as nat, kind),
    ensures
        naming_kind(kind) is Tokens,
{
    let d = raw.den();
    reveal(feed_opened);
    let (u, p) = choose|u: int, p: int|
        #![trigger raw.plans@[q].units@[u].binding.inputs@[p]]
        0 <= u < raw.plans@[q].units@.len() && 0 <= p
            < raw.plans@[q].units@[u].binding.inputs@.len() && is_const(
            raw.plans@[q].units@[u].binding.inputs@[p].group.den(),
            -4,
        );
    let ud = raw.plans@[q].units@[u];
    let kd = raw.contracts@[ud.contract.0 as int];
    assert(feed_read(raw, q, f, u, p));
    lemma_bounds_unit(raw, q, u);
    assert(ud.contract.0 < raw.contracts@.len()) by {
        reveal(unit_in_range);
    }
    let (k, b) = (contract_of(d, q as nat, u), plan_unit(d, q as nat, u).binding);
    assert(u < d.plans[q].units.len() && q < d.plans.len() && k == kd.den() && b
        == ud.binding.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
        assert(d.plans[q] == raw.plans@[q].den());
        assert(d.plans[q].units[u] == ud.den());
    }
    assert(b.inputs[p] == ud.binding.inputs@[p].den() && is_const(b.inputs[p].group, -4));
    // The unit has items, as many as a parameter says.
    assert(!is_const(k.items, 0) && k.inputs.len() > 0) by {
        reveal(ContractData::den);
        reveal(feed_read);
        reveal(feed_port);
        reveal(covers_tokens);
        let x = choose|x: u64| #[trigger]
            param_term(x as nat) == kd.items.linear.den() && x < raw.plans@[q].frame.params@.len()
                && raw.plans@[q].frame.params@[x as int].1 <= f.tokens;
        assert(param_term(x as nat).terms.len() == 1);
    }
    lemma_unit_checked(raw, keys, q as nat, u);
    assert(b.inputs.len() == k.inputs.len() && port_key_ok(
        optimized_graph(d).nodes,
        keys.parts,
        k,
        b,
        p,
    )) by {
        reveal(unit_keys_ok);
    }
    // So the key of its items is that of a batch token, or the port's own.
    let g = b.inputs[p].group;
    assert(!is_var(g, Var::Dim(DimId(3)))) by {
        assert(seq![(1int, Var::Dim(DimId(3)))].len() == 1 && g.linear.terms.len() == 0);
    }
    assert(is_const(b.item_group, -2) || is_const(b.item_group, -4)) by {
        reveal(port_key_ok);
    }
    reveal(plan_takes);
    reveal(items_fit);
    reveal(ports_fit);
}

/// The feed table of a plan that starts from kept outputs counts them by the parameter that the
/// plans' keys name for it.
pub proof fn lemma_feed_param(
    raw: DeploymentData,
    n: KeyParts,
    q: int,
    e: int,
    feed: Option<FeedAt>,
)
    requires
        picks_followed(raw, n),
        0 <= q < raw.plans@.len() && 0 <= e < raw.plans@[q].entry@.len(),
        kept_pick(raw.plans@[q].entry@[e].den()),
        feed_opened(raw, q, feed),
    ensures
        feed matches Some(f) && f.prev == n.prev,
{
    let a = raw.plans@[q].entry@[e];
    assert(pick_form(raw, n, q, a)) by {
        reveal(picks_followed);
        assert(pick_followed(raw, n, q, e));
        reveal(pick_followed);
    }
    assert(kept_counted(
        a,
        match feed {
            Some(f) => Some(f.prev),
            None => None,
        },
    )) by {
        reveal(feed_opened);
    }
    reveal(kept_counted);
    reveal(pick_form);
    reveal(AssertData::den);
    reveal(ViewData::den);
    if let AssertData::Stores { view, .. } = a {
        let f = feed->Some_0;
        assert(view.den().bounds[0] == view.bounds@[0].den());
        assert(param_term(f.prev as nat).terms[0] == (1int, Var::Param(ParamId(f.prev as nat))));
    }
}

} // verus!
