//! `names_upto`: `invocation_names_ok` of records 0 to `k`, proved clause by clause.
//!
//! What the plan's key forms give by themselves (`lemma_zeros_from_keys`,
//! `lemma_defines_from_keys`) holds for every record of an accepted plan. The clauses that name
//! steps follow from the session's records and lineage.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{most_items, shard_ranges_apart, range_key};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_plans::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::EvaluationContext;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, StepGraph, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{DimId, ItemKey, Names, ParamId, Var};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    is_chain_to, input_edge, edge, lemma_chains_agree, StepSchema,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_keys::earlier_in_batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::{rows_counted, ParamNames};
#[cfg(verus_keep_ghost)]
use {
    edges::session_edges,
    step_across::{batch_over, kind_backs_named, lemma_over_keys, names_over},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::{
    output_count_before, gives, lemma_output_runs, output_token, output_step,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::frame_names::last_step::{OneRequestInvocation, InvocationBatch};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::lemma_last_step_names;
use coral_runtime_table_checks::frame_names::BatchedRequest;
use vstd::prelude::*;

pub mod previous_steps;
pub mod edges;
pub mod every_plan;
mod extends;
pub mod feeds;
mod goes_on;
pub mod group_window;
pub mod groups_held;
pub mod groups_there;
mod group_spans;
mod groups_words;
pub mod in_session;
pub mod items;
pub mod join;
pub mod kept_before;
pub mod values_before;
mod values_there;
pub mod kept_there;
pub mod live_read;
pub mod lone_window;
mod moved_pins;
mod own_blocks;
pub(crate) mod own_tokens;
pub mod pieces;
mod pieces_example;
pub mod pieces_read_by_tables;
pub mod pins;
pub mod plan_takes;
pub mod readers;
pub mod served;
pub mod staged;
pub mod step_across;
pub mod step_write;
pub mod windows;
pub mod group_windows;
pub mod concurrent_page_copies;
pub mod reads_listed;
pub mod concurrent_state_copies;
pub mod words;
pub mod words_there;

pub use named_as::SubmittedAs;

mod named_as {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::*;

    verus! {

/// What the session submitted as one record, for its names (`records_named`).
pub ghost enum SubmittedAs {
    /// Record 0: the load plan, which runs the load step.
    Load,
    /// A block-table update: it runs no step.
    Update,
    /// A pass: a record of a plan that only proposes. It runs no step and updates no block
    /// table.
    Proposes,
    /// A copy of values that older steps of one request left. It runs no step. Its batch has
    /// one batched request, that one, which runs none either (`as_token_record`).
    Copies(Batch),
    /// A record that computes the value of an auxiliary input. Its batch has one batched
    /// request with one step, which is its whole chain and gives no output (`is_value_record`).
    Values(Batch),
    /// A record of tokens. The batch also says which batch tokens give an output, and so what
    /// the record picks.
    Tokens(Batch),
    /// A record of one request: its input, or one step after the input.
    OneRequest {
        /// The request's input steps, and the step that the record runs after them, if any.
        last_step: OneRequestInvocation,
        /// The request's buffer part, which the record's parameters name. Nothing restricts it
        /// here, since no key counts with it.
        buffer_part: u32,
    },
}

} // verus!
}

verus! {

/// **No port of an accepted plan takes a zero**: every port's zero list is empty (`port_key_ok`),
/// so the clause of `invocation_names_ok` that zeros name padding steps holds of every record of
/// the plan.
pub proof fn lemma_zeros_from_keys(
    w: EvaluationContext,
    d: Deployment,
    f: KeyForms,
    st: PlanInvocation,
)
    requires
        key_forms_ok(d, f),
        st.plan < d.plans.len(),
        st.units.len() <= d.plans[st.plan as int].units.len(),
    ensures
        forall|u: int, p: int|
            0 <= u < st.units.len() && 0 <= p < contract_of(d, st.plan, u).inputs.len()
                ==> zeros_are_padding(
                w,
                #[trigger] contract_of(d, st.plan, u).inputs[p],
                plan_unit(d, st.plan, u).binding.inputs[p],
                st.args,
                st.names,
                entry(st.units[u]),
            ),
{
    reveal(key_forms_ok);
    assert(plan_keys_ok(d, f.parts, st.plan));
    assert forall|u: int, p: int|
        0 <= u < st.units.len() && 0 <= p < contract_of(
            d,
            st.plan,
            u,
        ).inputs.len() implies zeros_are_padding(
        w,
        #[trigger] contract_of(d, st.plan, u).inputs[p],
        plan_unit(d, st.plan, u).binding.inputs[p],
        st.args,
        st.names,
        entry(st.units[u]),
    ) by {
        lemma_no_zero(d, f, st.plan, u, p);
    }
}

/// Port `p` of unit `u` of an accepted plan has no zero guards.
proof fn lemma_no_zero(d: Deployment, f: KeyForms, q: nat, u: int, p: int)
    requires
        plan_keys_ok(d, f.parts, q),
        0 <= u < d.plans[q as int].units.len(),
        0 <= p < contract_of(d, q, u).inputs.len(),
    ensures
        contract_of(d, q, u).inputs[p].zero.len() == 0,
{
    reveal(plan_keys_ok);
    assert(unit_keys_ok(
        optimized_graph(d).nodes,
        f.parts,
        contract_of(d, q, u),
        plan_unit(d, q, u).binding,
    ));
    reveal(unit_keys_ok);
    assert(port_key_ok(
        optimized_graph(d).nodes,
        f.parts,
        contract_of(d, q, u),
        plan_unit(d, q, u).binding,
        p,
    ));
    reveal(port_key_ok);
}

/// Two keys of token rows that the record names are two steps: a record lists each step once.
// verus-lint: allow(no-new-open-spec): one fact of the record's names, which the join shows
#[verifier::opaque]
pub(crate) open spec fn rows_own_steps(names: Names) -> bool {
    forall|t1: int, t2: int|
        t1 != t2 && #[trigger] names.contains_key(ItemKey { group: -2, index: t1 })
            && #[trigger] names.contains_key(ItemKey { group: -2, index: t2 }) ==> names[ItemKey {
            group: -2,
            index: t1,
        }] != names[ItemKey { group: -2, index: t2 }]
}

/// Whatever the record is, its names say so.
pub(crate) proof fn lemma_rows_own_steps(
    sub: SubmittedInvocation,
    q: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
)
    requires
        named_as(sub, q, kind, prev) && !(kind is Copies),
    ensures
        rows_own_steps(sub.names),
{
    reveal(rows_own_steps);
    assert forall|t1: int, t2: int|
        t1 != t2 && #[trigger] sub.names.contains_key(ItemKey { group: -2, index: t1 })
            && #[trigger] sub.names.contains_key(
            ItemKey { group: -2, index: t2 },
        ) implies sub.names[ItemKey { group: -2, index: t1 }] != sub.names[ItemKey {
        group: -2,
        index: t2,
    }] by {
        match kind {
            SubmittedAs::Tokens(bt) => {
                lemma_tokens_named(sub, q, bt, prev);
                lemma_shard_ranges_apart_named(sub.names, bt.den(), t1, t2);
            },
            SubmittedAs::Values(bt) => {
                assert(sub.names == frame_names(bt.den(), StepId(0)));
                reveal(rows_named);
                lemma_shard_ranges_apart_named(sub.names, bt.den(), t1, t2);
            },
            SubmittedAs::OneRequest { last_step, .. } => lemma_last_step_names(
                last_step,
                StepId(0),
            ),
            _ => {},
        }
    }
}

/// Two token rows of the batch rows `b`, whose steps are each their own.
proof fn lemma_shard_ranges_apart_named(names: Names, b: Seq<BatchedRequest>, t1: int, t2: int)
    requires
        rows_named(names, b),
        batch_steps(b, b.len() as int).no_duplicates(),
        t1 != t2 && names.contains_key(ItemKey { group: -2, index: t1 }) && names.contains_key(
            ItemKey { group: -2, index: t2 },
        ),
    ensures
        names[(ItemKey { group: -2, index: t1 })] != names[(ItemKey { group: -2, index: t2 })],
{
    lemma_row_step(names, b, t1);
    lemma_row_step(names, b, t2);
}

/// The step that key `(-2, t)` names is the `t`-th that the rows list.
proof fn lemma_row_step(names: Names, b: Seq<BatchedRequest>, t: int)
    requires
        rows_named(names, b),
        names.contains_key(ItemKey { group: -2, index: t }),
    ensures
        0 <= t < batch_steps(b, b.len() as int).len(),
        names[(ItemKey { group: -2, index: t })] == batch_steps(b, b.len() as int)[t],
{
    lemma_rows_named(names, b, ItemKey { group: -2, index: t });
    lemma_batch_token_in(b, StepId(0), t);
    lemma_token_names(b, StepId(0), t);
}

/// The arguments of a record are in the ranges of its plan's frame: a clause of `args_ok`. Closed,
/// since all that a unit is given holds it.
// verus-lint: allow(no-new-open-spec): one clause of `args_ok`
#[verifier::opaque]
pub open spec fn in_frame(f: ArgFrame, ints: IMap<ParamId, int>) -> bool {
    forall|p: ParamId| #[trigger]
        f.params.contains_key(p) ==> ints.contains_key(p) && f.params[p].lo <= ints[p]
            <= f.params[p].hi
}

/// Item `i` of a unit with the rows from `b` on is the row `b + i`, and `i` is below the most items
/// that the unit can have.
proof fn lemma_item_of_range(
    f: ArgFrame,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    i: int,
    s: StepId,
)
    requires
        range_key(b.item_group, b.item_index, 0) && most_items(f, k.items) is Some,
        in_frame(f, ev.args.ints),
        0 <= i < item_count(entry(ev), ev.args, k),
        item_step(entry(ev), ev.args, names, b, i) == Some(s),
    ensures
        i < most_items(f, k.items)->Some_0,
        names.contains_key(ItemKey { group: -2, index: b.item_index.linear.constant + i }),
        names[(ItemKey { group: -2, index: b.item_index.linear.constant + i })] == s,
{
    reveal(in_frame);
    let (m, args) = (entry(ev), ev.args);
    items::lemma_const(m, args, seq![i], b.item_group, -2);
    items::lemma_from(m, args, seq![i], b.item_index, Var::Dim(DimId(0)));
    if is_const(k.items, k.items.linear.constant) {
        items::lemma_const(m, args, Seq::empty(), k.items, k.items.linear.constant);
    } else {
        items::lemma_var(m, args, Seq::empty(), k.items, k.items.linear.terms[0].1);
    }
}

/// Two items of units whose rows lie apart are not one step.
proof fn lemma_apart_items(
    f: ArgFrame,
    x: (KernelContract, Binding, UnitEvent, int),
    y: (KernelContract, Binding, UnitEvent, int),
    names: Names,
    s: StepId,
)
    requires
        shard_ranges_apart(f, x.0, x.1, y.0, y.1),
        in_frame(f, x.2.args.ints) && in_frame(f, y.2.args.ints) && rows_own_steps(names),
        0 <= x.3 < item_count(entry(x.2), x.2.args, x.0) && 0 <= y.3 < item_count(
            entry(y.2),
            y.2.args,
            y.0,
        ),
        item_step(entry(x.2), x.2.args, names, x.1, x.3) == Some(s) && item_step(
            entry(y.2),
            y.2.args,
            names,
            y.1,
            y.3,
        ) == Some(s),
    ensures
        false,
{
    lemma_item_of_range(f, x.0, x.1, x.2, names, x.3, s);
    lemma_item_of_range(f, y.0, y.1, y.2, names, y.3, s);
    let (t1, t2) = (x.1.item_index.linear.constant + x.3, y.1.item_index.linear.constant + y.3);
    assert(t1 != t2);
    reveal(rows_own_steps);
    assert(names.contains_key(ItemKey { group: -2, index: t1 }) && names.contains_key(
        ItemKey { group: -2, index: t2 },
    ));
}

/// Two units whose rows lie apart make no value together.
proof fn lemma_apart_units(
    d: Deployment,
    st: PlanInvocation,
    u1: int,
    u2: int,
    i1: int,
    i2: int,
    s: StepId,
)
    requires
        units_apart(d, st.plan, u1, u2),
        0 <= u1 < st.units.len() && 0 <= u2 < st.units.len(),
        forall|u: int| 0 <= u < st.units.len() ==> (#[trigger] st.units[u]).args == st.args,
        in_frame(d.plans[st.plan as int].frame, st.args.ints),
        rows_own_steps(st.names),
        0 <= i1 < item_count(entry(st.units[u1]), st.units[u1].args, contract_of(d, st.plan, u1)),
        0 <= i2 < item_count(entry(st.units[u2]), st.units[u2].args, contract_of(d, st.plan, u2)),
        item_step(
            entry(st.units[u1]),
            st.units[u1].args,
            st.names,
            plan_unit(d, st.plan, u1).binding,
            i1,
        ) == Some(s),
        item_step(
            entry(st.units[u2]),
            st.units[u2].args,
            st.names,
            plan_unit(d, st.plan, u2).binding,
            i2,
        ) == Some(s),
    ensures
        false,
{
    let f = d.plans[st.plan as int].frame;
    let (b1, b2) = (plan_unit(d, st.plan, u1).binding, plan_unit(d, st.plan, u2).binding);
    lemma_apart_items(
        f,
        (contract_of(d, st.plan, u1), b1, st.units[u1], i1),
        (contract_of(d, st.plan, u2), b2, st.units[u2], i2),
        st.names,
        s,
    );
}

/// **No value is defined by two units of a record of an accepted plan**: a unit defines values only
/// at its body nodes, and no two units of a plan compute one node, or only for rows that lie apart
/// (`nodes_once`), which are other steps. Each unit's binding names one node per body op.
pub(crate) proof fn lemma_defines_from_keys(d: Deployment, f: KeyForms, st: PlanInvocation)
    requires
        key_forms_ok(d, f),
        st.plan < d.plans.len(),
        st.units.len() <= d.plans[st.plan as int].units.len(),
        forall|u: int| 0 <= u < st.units.len() ==> (#[trigger] st.units[u]).args == st.args,
        in_frame(d.plans[st.plan as int].frame, st.args.ints),
        rows_own_steps(st.names),
        forall|u: int|
            0 <= u < st.units.len() ==> (#[trigger] plan_unit(
                d,
                st.plan,
                u,
            )).binding.body_nodes.len() == contract_of(d, st.plan, u).body.len(),
    ensures
        forall|u1: int, u2: int, id: ValueId|
            0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] defines(
                contract_of(d, st.plan, u1),
                plan_unit(d, st.plan, u1).binding,
                st.units[u1],
                st.names,
                id,
            ) ==> !(#[trigger] defines(
                contract_of(d, st.plan, u2),
                plan_unit(d, st.plan, u2).binding,
                st.units[u2],
                st.names,
                id,
            )),
{
    reveal(key_forms_ok);
    let q = st.plan;
    assert(nodes_once(d, q));
    reveal(nodes_once);
    assert forall|u1: int, u2: int, id: ValueId|
        0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] defines(
            contract_of(d, q, u1),
            plan_unit(d, q, u1).binding,
            st.units[u1],
            st.names,
            id,
        ) implies !(#[trigger] defines(
        contract_of(d, q, u2),
        plan_unit(d, q, u2).binding,
        st.units[u2],
        st.names,
        id,
    )) by {
        if defines(contract_of(d, q, u2), plan_unit(d, q, u2).binding, st.units[u2], st.names, id) {
            let ib1 = choose|ib: (int, int)|
                0 <= ib.0 < item_count(
                    entry(st.units[u1]),
                    st.units[u1].args,
                    contract_of(d, q, u1),
                ) && 0 <= ib.1 < contract_of(d, q, u1).body.len() && #[trigger] body_value_id(
                    entry(st.units[u1]),
                    st.units[u1].args,
                    st.names,
                    plan_unit(d, q, u1).binding,
                    ib.0,
                    ib.1,
                ) == Some(id);
            let ib2 = choose|ib: (int, int)|
                0 <= ib.0 < item_count(
                    entry(st.units[u2]),
                    st.units[u2].args,
                    contract_of(d, q, u2),
                ) && 0 <= ib.1 < contract_of(d, q, u2).body.len() && #[trigger] body_value_id(
                    entry(st.units[u2]),
                    st.units[u2].args,
                    st.names,
                    plan_unit(d, q, u2).binding,
                    ib.0,
                    ib.1,
                ) == Some(id);
            assert(computed(d, q, u1, ib1.1) == id.node);
            assert(computed(d, q, u2, ib2.1) == id.node);
            if u1 < u2 {
                assert(units_apart(d, q, u1, u2));
                lemma_apart_units(d, st, u1, u2, ib1.0, ib2.0, id.step);
            } else {
                assert(units_apart(d, q, u2, u1));
                lemma_apart_units(d, st, u2, u1, ib2.0, ib1.0, id.step);
            }
        }
    }
}

/// Two batched requests of two records: request `se` of the earlier batch `be`, and request `sr` of
/// the later batch `br`.
pub ghost struct BatchTokenPair {
    /// The earlier record's batched requests.
    pub be: Seq<BatchedRequest>,
    /// The index of the batched request in `be`.
    pub se: int,
    /// The later record's batched requests.
    pub br: Seq<BatchedRequest>,
    /// The index of the batched request in `br`.
    pub sr: int,
}

/// **Two batched requests that share a step name the same steps up to it.** Request `se` is of an
/// earlier record (batch `be`, built when the step graph was `d1`), and request `sr` of a later one
/// (batch `br`, step graph `step_graph_after`, of which `d1` is a prefix). If their chains on the
/// input edge `e` have the same step at position `j`, both name the same step at every position up
/// to `j`: a step has only one chain, so the two chains agree up to it. This covers pages that
/// requests share and a divergence after them. Each call shows one position `i`.
pub proof fn lemma_batch_token_names_agree(
    n: BatchTokenPair,
    load: StepId,
    d1: StepGraph,
    d2: StepGraph,
    e: EdgeId,
    j: int,
    i: int,
)
    requires
        0 <= n.se < n.be.len() && n.be[n.se].wf(),
        0 <= n.sr < n.br.len() && n.br[n.sr].wf(),
        d1.steps.len() <= d2.steps.len(),
        forall|x: int| 0 <= x < d1.steps.len() ==> d2.steps[x] == d1.steps[x],
        n.be[n.se].chain.len() >= 1 && n.be[n.se].chain.last().0 < d1.steps.len(),
        is_chain_to(d1, n.be[n.se].chain.last(), e, n.be[n.se].chain),
        n.br[n.sr].chain.len() >= 1 && is_chain_to(
            d2,
            n.br[n.sr].chain.last(),
            e,
            n.br[n.sr].chain,
        ),
        0 <= j < n.be[n.se].chain.len(),
        j < n.br[n.sr].chain.len(),
        n.be[n.se].chain[j] == n.br[n.sr].chain[j],
        0 <= i <= j,
    ensures
        frame_names(n.be, load).contains_key(ItemKey { group: n.se, index: i }),
        frame_names(n.br, load).contains_key(ItemKey { group: n.sr, index: i }),
        frame_names(n.be, load)[(ItemKey { group: n.se, index: i })] == frame_names(n.br, load)[(
        ItemKey { group: n.sr, index: i })],
{
    lemma_chains_agree(d1, d2, e, n.be[n.se].chain, n.br[n.sr].chain, j);
    lemma_position_names_step(n.be, load, n.se, i);
    lemma_position_names_step(n.br, load, n.sr, i);
    assert(n.be[n.se].chain.take(j + 1)[i] == n.br[n.sr].chain.take(j + 1)[i]);
}

// ---------------------------------------------------------------- What the session submitted
// (records_named)
/// The names of the load record: `(-1, 0)` names the load step, and no other key has a name.
pub closed spec fn load_names() -> Names {
    IMap::new(|k: ItemKey| k == ItemKey { group: -1, index: 0 }, |k: ItemKey| StepId(0))
}

/// The load record's names name the load step and no other.
pub proof fn lemma_load_names_step()
    ensures
        forall|key: ItemKey| #[trigger]
            load_names().contains_key(key) ==> load_names()[key] == StepId(0),
{
}

/// The load record's names have exactly one key.
pub proof fn lemma_load_names_key()
    ensures
        forall|key: ItemKey| #[trigger]
            load_names().contains_key(key) <==> key == (ItemKey { group: -1, index: 0 }),
{
}

/// The load record's names are those of a record with an empty batch.
pub proof fn lemma_load_names_are()
    ensures
        load_names() == frame_names(Seq::empty(), StepId(0)),
{
    let f = frame_names(Seq::empty(), StepId(0));
    lemma_load_name(Seq::empty(), StepId(0));
    assert forall|k: ItemKey| f.contains_key(k) implies k == (ItemKey { group: -1, index: 0 }) by {
        lemma_frame_key(Seq::empty(), StepId(0), k);
    }
    assert(load_names() =~= f);
}

/// The batch has one batched request, which runs no step, and the batch names no value that a unit
/// holds.
#[verifier::opaque]
pub open spec fn runs_none(b: Batch) -> bool {
    b.requests@.len() == 1 && b.requests@[0].count == 0 && b.held@ == Map::<
        (nat, nat),
        StepId,
    >::empty()
}

/// Such a batch has no step.
pub proof fn lemma_runs_no_step(b: Batch)
    requires
        runs_none(b),
    ensures
        batch_steps(b.den(), b.den().len() as int) == Seq::<StepId>::empty(),
{
    reveal(runs_none);
    reveal_with_fuel(batch_steps, 2);
    b.lemma_batch();
    assert(b.den().len() == 1 && b.den()[0].count == 0);
    assert(b.den()[0].steps() =~= Seq::<StepId>::empty());
    assert(batch_steps(b.den(), 1) =~= Seq::<StepId>::empty());
}

/// The batch of a record that computes a value: one batched request with one step, which is its
/// whole chain and gives no output. The only entry of `held` is the unit that the record writes,
/// with this step's value.
#[verifier::opaque]
pub open spec fn is_value_record(b: Batch) -> bool {
    &&& b.requests@.len() == 1 && b.den()[0].count == 1 && b.den()[0].chain == seq![
        StepId(b.den()[0].first),
    ] && b.requests@[0].emit_count() == 0
    &&& b.held@ == Map::<(nat, nat), StepId>::empty().insert(value_at(b), StepId(b.den()[0].first))
}

/// The record's one step is that of its one batched request.
pub proof fn lemma_value_steps(b: Batch)
    requires
        is_value_record(b),
    ensures
        batch_steps(b.den(), b.den().len() as int) == seq![StepId(b.den()[0].first)],
        b.den().len() == 1 && b.den()[0].count == 1 && b.den()[0].chain == seq![
            StepId(b.den()[0].first),
        ] && first_token_index(b.den(), 0) == 0,
{
    reveal(is_value_record);
    reveal_with_fuel(batch_steps, 2);
    b.lemma_batch();
    assert(b.den()[0].steps() =~= seq![StepId(b.den()[0].first)]);
    assert(batch_steps(b.den(), 1) =~= seq![StepId(b.den()[0].first)]);
}

/// The kind and the unit of the value that such a record computes.
pub closed spec fn value_at(b: Batch) -> (nat, nat) {
    choose|u: (nat, nat)|
        b.held@ == Map::<(nat, nat), StepId>::empty().insert(u, StepId(b.den()[0].first))
}

/// `value_at` gives the kind and the unit from which `held` was built.
pub proof fn lemma_value_at(b: Batch, u: (nat, nat))
    requires
        b.held@ == Map::<(nat, nat), StepId>::empty().insert(u, StepId(b.den()[0].first)),
    ensures
        value_at(b) == u,
{
    assert(b.held@ == Map::<(nat, nat), StepId>::empty().insert(
        value_at(b),
        StepId(b.den()[0].first),
    ));
    assert(b.held@.contains_key(u));
}

/// **How the names of a record treat it**: a copy as a record of tokens whose one batched request
/// runs no step, and any other record as itself.
// verus-lint: allow(no-new-open-spec): one case of the kind, which the proofs of a record's names open
pub open spec fn as_token_record(kind: SubmittedAs) -> SubmittedAs {
    match kind {
        SubmittedAs::Copies(b) => SubmittedAs::Tokens(b),
        _ => kind,
    }
}

/// The batched requests of a record as its names read them: those of its batch, or its one request.
/// The load record, an update and a pass have none.
// verus-lint: allow(no-new-open-spec): a choice of four cases, which the proofs of a record's names and counts open
pub open spec fn batched_requests_of_kind(kind: SubmittedAs) -> InvocationBatch {
    match kind {
        SubmittedAs::Tokens(b) => InvocationBatch::Tokens(b.den()),
        SubmittedAs::Copies(b) => InvocationBatch::Tokens(b.den()),
        SubmittedAs::Values(b) => InvocationBatch::Tokens(b.den()),
        SubmittedAs::OneRequest { last_step, .. } => InvocationBatch::Last(last_step),
        _ => InvocationBatch::Tokens(Seq::empty()),
    }
}

/// The record's batch is well formed and has the shape of its kind, or its one request is well
/// formed with `StepId(0)` as the load step.
pub closed spec fn batched_requests_wf(kind: SubmittedAs) -> bool {
    match kind {
        SubmittedAs::Tokens(b) => b.wf(),
        SubmittedAs::Copies(b) => b.wf() && runs_none(b),
        SubmittedAs::Values(b) => b.wf() && is_value_record(b),
        SubmittedAs::OneRequest { last_step, .. } => last_step.wf(StepId(0)),
        _ => true,
    }
}

/// The names `n` of a record's batched requests. A record of tokens also names the outputs `prev`
/// that the GPU still holds (`kept_names`) and the values that units hold for its batch
/// (`value_names`).
// verus-lint: allow(no-new-open-spec): a choice of two maps
pub open spec fn with_kept(kind: SubmittedAs, n: Names, prev: Seq<StepId>) -> Names {
    match kind {
        SubmittedAs::Tokens(b) => value_names(kept_names(n, prev), b.held@),
        _ => n,
    }
}

/// No step that a batched request of `b` had before the record is one of `steps`.
#[verifier::opaque]
pub open spec fn none_earlier(b: Seq<BatchedRequest>, steps: Seq<StepId>) -> bool {
    forall|st: StepId| #[trigger] earlier_in_batch(b, st) ==> !steps.contains(st)
}

/// **No step that a batched request had before the record is one of the record's**, `steps`: the
/// numbers of these begin behind every step that was linked before.
// verus-lint: allow(no-new-open-spec): one line of `named_as`, which its readers unfold
pub open spec fn older_apart(kind: SubmittedAs, steps: Seq<StepId>) -> bool {
    kind matches SubmittedAs::Tokens(bt) ==> none_earlier(bt.den(), steps)
}

/// **(a) Record `q`'s names and steps are those of what the session submitted.** The load record
/// names the load step and runs it. An update and a pass run nothing and name only the load step
/// (their plans have no item to name, `plan_takes`). Any other record names what its batched
/// requests name, with `StepId(0)` as the load step, and runs their steps, each once (lineage gives
/// each new step its own number). A record of tokens also names the outputs that the GPU holds when
/// it starts: `prev`, the steps of the last record that wrote them, in its order. The step before
/// each of its batch tokens is the step graph's to say (`step_across::backs_named`), not said here.
pub closed spec fn named_as(
    sub: SubmittedInvocation,
    q: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
) -> bool {
    match kind {
        SubmittedAs::Load => q == 0 && sub.steps == seq![StepId(0)] && sub.names == load_names(),
        SubmittedAs::Update | SubmittedAs::Proposes => sub.steps == Seq::<StepId>::empty()
            && sub.names == load_names(),
        _ => {
            let rr = batched_requests_of_kind(kind);
            names_over(sub.names, kind, rr.names(StepId(0)), prev) && sub.steps == rr.steps()
                && rr.steps().no_duplicates() && older_apart(kind, rr.steps())
                && batched_requests_wf(kind)
        },
    }
}

/// `names` has the names of the batched requests `b`, but for the step before a batch token, which
/// the step graph says (`step_across::backs_named`). Its only other keys are those of kept outputs
/// and kept values.
#[verifier::opaque]
pub closed spec fn rows_named(names: Names, b: Seq<BatchedRequest>) -> bool {
    forall|k: ItemKey|
        k.group > -4 && k.group != -3 ==> (#[trigger] names.contains_key(k) <==> frame_names(
            b,
            StepId(0),
        ).contains_key(k)) && (names.contains_key(k) ==> names[k] == frame_names(b, StepId(0))[k])
}

/// What `rows_named` says of one key.
pub proof fn lemma_rows_named(names: Names, b: Seq<BatchedRequest>, k: ItemKey)
    requires
        rows_named(names, b),
        k.group > -4 && k.group != -3,
    ensures
        names.contains_key(k) <==> frame_names(b, StepId(0)).contains_key(k),
        names.contains_key(k) ==> names[k] == frame_names(b, StepId(0))[k],
{
    reveal(rows_named);
    assert(names.contains_key(k) || !names.contains_key(k));
}

/// A record of tokens has the names of its batched requests, whatever outputs it names as well.
pub(crate) proof fn lemma_tokens_named(
    sub: SubmittedInvocation,
    q: int,
    bt: Batch,
    prev: Seq<StepId>,
)
    requires
        named_as(sub, q, SubmittedAs::Tokens(bt), prev),
    ensures
        rows_named(sub.names, bt.den()),
        names_over(sub.names, SubmittedAs::Tokens(bt), frame_names(bt.den(), StepId(0)), prev),
{
    reveal(rows_named);
    let n = frame_names(bt.den(), StepId(0));
    assert(batched_requests_of_kind(SubmittedAs::Tokens(bt)).names(StepId(0)) == n);
    lemma_over_keys(sub.names, bt, n, prev);
}

/// **Each batched request of a record of tokens that has steps runs one of them.** An entry of the
/// batch without a request has none at all.
#[verifier::opaque]
pub open spec fn rows_run(kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::Tokens(bt) ==> forall|s: int|
        0 <= s < bt.den().len() && (#[trigger] bt.den()[s]).chain.len() > 0 ==> bt.den()[s].count
            > 0
}

/// **(b) The batched requests are lineage's, read on the run's step graph `step_graph`.** Each
/// batched request's chain (all steps of the request: its earlier ones, then this record's) is the
/// chain of its last step on the input edge. An empty entry has an empty chain and no batch token,
/// so nothing is asked of it. For a record of one request, the input steps are the chain of the
/// last of them, and the step after the input has that last step as parent on the input edge, and
/// the step before it as parent on the edge between records.
pub closed spec fn batched_requests_in_step_graph(
    step_graph: StepGraph,
    g: StepSchema,
    kind: SubmittedAs,
) -> bool {
    let ie = input_edge(g)->Some_0;
    match kind {
        SubmittedAs::Tokens(bt) => {
            let b = bt.den();
            forall|s: int|
                0 <= s < b.len() && (#[trigger] b[s]).chain.len() > 0 ==> is_chain_to(
                    step_graph,
                    b[s].chain.last(),
                    ie,
                    b[s].chain,
                )
        },
        // Each kind has an arm of its own. Two kinds in one arm would make the batch a choice, and
        // the solver accepts no trigger that contains one.
        SubmittedAs::Copies(bt) => {
            let b = bt.den();
            forall|s: int|
                0 <= s < b.len() && (#[trigger] b[s]).chain.len() > 0 ==> is_chain_to(
                    step_graph,
                    b[s].chain.last(),
                    ie,
                    b[s].chain,
                )
        },
        SubmittedAs::Values(bt) => {
            let b = bt.den();
            forall|s: int|
                0 <= s < b.len() && (#[trigger] b[s]).chain.len() > 0 ==> is_chain_to(
                    step_graph,
                    b[s].chain.last(),
                    ie,
                    b[s].chain,
                )
        },
        SubmittedAs::OneRequest { last_step: x, .. } => {
            &&& x.input.len() > 0 && is_chain_to(step_graph, x.input.last(), ie, x.input)
            &&& x.last matches Some(s) ==> parent(step_graph, s, ie) == Some(x.input.last())
                && parent(step_graph, s, edge(g, g.rule.across as int)) == x.back
        },
        _ => true,
    }
}

/// **What `named_as` says**, for modules outside the names proof, which show it of a record or use
/// it.
pub proof fn lemma_named_lines(
    sub: SubmittedInvocation,
    q: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
)
    ensures
        named_as(sub, q, kind, prev) == match kind {
            SubmittedAs::Load => q == 0 && sub.steps == seq![StepId(0)] && sub.names
                == load_names(),
            SubmittedAs::Update | SubmittedAs::Proposes => sub.steps == Seq::<StepId>::empty()
                && sub.names == load_names(),
            _ => {
                let rr = batched_requests_of_kind(kind);
                &&& names_over(sub.names, kind, rr.names(StepId(0)), prev) && sub.steps
                    == rr.steps() && rr.steps().no_duplicates() && older_apart(kind, rr.steps())
                &&& match kind {
                    SubmittedAs::Tokens(b) => b.wf(),
                    SubmittedAs::Copies(b) => b.wf() && runs_none(b),
                    SubmittedAs::Values(b) => b.wf() && is_value_record(b),
                    SubmittedAs::OneRequest { last_step, .. } => last_step.wf(StepId(0)),
                    _ => true,
                }
            },
        },
{
}

/// **What `batched_requests_in_step_graph` says**, for modules outside the names proof, which show
/// it of a record or use it.
pub proof fn lemma_batched_requests_lines(step_graph: StepGraph, g: StepSchema, kind: SubmittedAs)
    ensures
        batched_requests_in_step_graph(step_graph, g, kind) == match kind {
            SubmittedAs::Tokens(bt) => forall|s: int|
                0 <= s < bt.den().len() && (#[trigger] bt.den()[s]).chain.len() > 0 ==> is_chain_to(
                    step_graph,
                    bt.den()[s].chain.last(),
                    input_edge(g)->Some_0,
                    bt.den()[s].chain,
                ),
            SubmittedAs::Copies(bt) => forall|s: int|
                0 <= s < bt.den().len() && (#[trigger] bt.den()[s]).chain.len() > 0 ==> is_chain_to(
                    step_graph,
                    bt.den()[s].chain.last(),
                    input_edge(g)->Some_0,
                    bt.den()[s].chain,
                ),
            SubmittedAs::Values(bt) => forall|s: int|
                0 <= s < bt.den().len() && (#[trigger] bt.den()[s]).chain.len() > 0 ==> is_chain_to(
                    step_graph,
                    bt.den()[s].chain.last(),
                    input_edge(g)->Some_0,
                    bt.den()[s].chain,
                ),
            SubmittedAs::OneRequest { last_step: x, .. } => {
                &&& x.input.len() > 0 && is_chain_to(
                    step_graph,
                    x.input.last(),
                    input_edge(g)->Some_0,
                    x.input,
                )
                &&& x.last matches Some(s) ==> parent(step_graph, s, input_edge(g)->Some_0) == Some(
                    x.input.last(),
                ) && parent(step_graph, s, edge(g, g.rule.across as int)) == x.back
            },
            _ => true,
        },
{
}

/// **(c) The record's integer arguments `ints` count its batch**: `rows_counted`
/// (staged_facts/record_params.rs, ensured by `InvocationParams::of`), where the picks of a batch
/// are its batch tokens that give an output.
// verus-lint: allow(no-new-open-spec): `rows_counted` at the record's rows
pub open spec fn counted(n: ParamNames, ints: IMap<ParamId, int>, kind: SubmittedAs) -> bool {
    match kind {
        SubmittedAs::Tokens(b) => rows_counted(
            n,
            ints,
            batched_requests_of_kind(kind),
            output_count_before(b, b.requests@.len() as int),
            0,
        ),
        SubmittedAs::Copies(b) => rows_counted(
            n,
            ints,
            batched_requests_of_kind(kind),
            output_count_before(b, b.requests@.len() as int),
            0,
        ),
        SubmittedAs::Values(b) => rows_counted(
            n,
            ints,
            batched_requests_of_kind(kind),
            0,
            value_at(b).1 as u32,
        ),
        SubmittedAs::OneRequest { buffer_part, .. } => rows_counted(
            n,
            ints,
            batched_requests_of_kind(kind),
            0,
            buffer_part,
        ),
        _ => true,
    }
}

/// A stage with the entries `e` in the record's plan serves the use of key `k`. The key of a batch
/// token needs `row`. (A pick is asked only of the batch tokens that give an output,
/// `picks_served`: earlier prompt tokens are of a stage that does not sample.) The load step needs
/// `load`, and the step before needs `back`. A position of batched request 0, or of the input,
/// needs `past` and `kept` (pinned reads), and a position of any other batched request needs
/// `kept`.
// verus-lint: allow(no-new-open-spec): the names proof reads the entry of the key at hand
pub open spec fn serves_key(e: StageUses, k: ItemKey) -> bool {
    ||| k.group == -2 && e.batch_token
    ||| k.group == -1 && e.load
    ||| k.group == -3 && e.back
    ||| k.group == 0 && e.past && e.kept
    ||| (k.group > 0 || k.group < -3) && e.kept
}

/// **(d) Each step that the record names is of a stage that has what the plan computes or reads
/// under that key**. The step is in the run's step graph, and the entry that verified startup has
/// for its stage in the record's plan (`KeyForms`) serves the key's use. That such a stage has
/// those nodes is the plan's half, `plan_in_stage` of `key_forms_ok`. Kept outputs are left out:
/// the step that a batch token reads there is its parent on the feed edge, and the step graph gives
/// that step's stage (`windows::feeds_served`).
pub closed spec fn names_served(
    f: KeyForms,
    step_graph: StepGraph,
    sub: SubmittedInvocation,
) -> bool {
    forall|k: ItemKey| #[trigger]
        sub.names.contains_key(k) && k.group > -4 ==> {
            let s = sub.names[k];
            &&& s.0 < step_graph.steps.len()
            &&& sub.plan < f.plans@.len() && step_graph.steps[s.0 as int].stage.0
                < f.plans@[sub.plan as int].stages@.len()
            &&& serves_key(
                f.plans@[sub.plan as int].stages@[step_graph.steps[s.0 as int].stage.0 as int],
                k,
            )
        }
}

/// **(d2) The step of each output is of a stage that the plan serves for picks.** This is what a
/// picked item names, since the pick table names the batch tokens of the outputs
/// (`items::picks_apart`).
pub closed spec fn picks_served(
    f: KeyForms,
    step_graph: StepGraph,
    sub: SubmittedInvocation,
    kind: SubmittedAs,
) -> bool {
    match kind {
        SubmittedAs::Tokens(bt) => forall|s: int, j: int| #[trigger]
            gives(bt, s, j) ==> {
                let x = output_step(bt, s, j);
                &&& x.0 < step_graph.steps.len()
                &&& sub.plan < f.plans@.len() && step_graph.steps[x.0 as int].stage.0
                    < f.plans@[sub.plan as int].stages@.len()
                &&& f.plans@[sub.plan as int].stages@[step_graph.steps[x.0 as int].stage.0 as int].pick
            },
        _ => true,
    }
}

/// **Records 0 to `k` are named as the session submitted them.** `subs` is the session's list from
/// which the run's plan invocations are written, `kinds` says what each record is, `ns` gives the
/// parameter names of each plan, and `prev` the outputs that the GPU holds when a record starts.
/// For every record `q <= k`: (a) its names and steps are those of its batched requests
/// (`named_as`), (b) its batched requests are lineage's on the run's step graph
/// (`batched_requests_in_step_graph`), (c) its integer arguments count them (`counted`), and (e) in
/// a record of tokens the step before each batch token is the one that the step graph gives it
/// (`kind_backs_named`).
///
/// That each step it names is of a stage that its plan serves ((d) `names_served`, `picks_served`)
/// is shown by the join, from these facts, the stages at the ends of the chains and verified
/// startup's check. What its units read at their entry is not here either (`join::words_held`, from
/// the staged bytes and the memory).
///
/// The batched requests are read on the run's last step graph: lineage proves (b) on the step graph
/// at the link, and a link only appends (`lemma_linked_grows`, `lemma_parent_prefix`,
/// `lemma_chain_prefix`).
pub closed spec fn records_named(
    r: Run,
    g: StepSchema,
    subs: Seq<SubmittedInvocation>,
    kinds: Seq<SubmittedAs>,
    ns: spec_fn(nat) -> ParamNames,
    prev: spec_fn(int) -> Seq<StepId>,
    k: nat,
) -> bool {
    &&& kinds.len() == subs.len()
    &&& forall|q: int|
        0 <= q <= k && q < subs.len() ==> {
            &&& #[trigger] named_as(subs[q], q, kinds[q], prev(q))
            &&& batched_requests_in_step_graph(r.step_graph, g, kinds[q])
            &&& counted(ns(subs[q].plan), subs[q].args.ints, kinds[q])
            &&& kind_backs_named(kinds[q], subs[q], r.step_graph, g)
        }
}

} // verus!
