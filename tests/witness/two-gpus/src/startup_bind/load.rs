//! Every unit of the loading plan has a valid binding at its entry: the cuts of the weights and the
//! copies to the second GPU.
#[cfg(verus_keep_ghost)]
use super::{
    head_sizes, lemma_load_args, lemma_load_names, lemma_load_plan_units, lemma_local_words,
    lemma_optimized_graph_full, lemma_record_plan, load_at, load_ctx, rank_sizes, record_ok,
    unit_binds,
};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use crate::copy::*;
use crate::deploy::*;
use crate::full::*;
use crate::local::*;
use crate::uploads::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_wcut_binds(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
)
    requires
        load_ctx(w, ev.args, names, z),
        r < 2,
    ensures
        binding_ok(
            w,
            local_contract(shard_local(w_shard(r), codec)),
            local_binding(shard_names(w_shard(r))),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(
            local_contract(shard_local(w_shard(r), codec)),
            local_binding(shard_names(w_shard(r))),
            ev,
        ),
{
    reveal(load_ctx);
    lemma_w_shard_ok(w, names, rank_sizes(z), r);
    lemma_shard_local_ok(w, names, w_shard(r), codec, z.w, z.s, entry(ev), ev.args);
    lemma_local_words(shard_local(w_shard(r), codec), shard_names(w_shard(r)), ev);
}

pub(super) proof fn lemma_hcut_binds(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
)
    requires
        load_ctx(w, ev.args, names, z),
        r < 2,
    ensures
        binding_ok(
            w,
            local_contract(shard_local(hw_shard(r), codec)),
            local_binding(shard_names(hw_shard(r))),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(
            local_contract(shard_local(hw_shard(r), codec)),
            local_binding(shard_names(hw_shard(r))),
            ev,
        ),
{
    reveal(load_ctx);
    lemma_hw_shard_ok(w, names, head_sizes(z), r);
    lemma_shard_local_ok(w, names, hw_shard(r), codec, z.hw, z.hs, entry(ev), ev.args);
    lemma_local_words(shard_local(hw_shard(r), codec), shard_names(hw_shard(r)), ev);
}

pub(super) proof fn lemma_wcopy_binds(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
)
    requires
        load_ctx(w, ev.args, names, z),
        r < 2,
    ensures
        binding_ok(
            w,
            copy_contract(shard_copy(w_shard(r), codec)),
            copy_binding(shard_target(w_shard(r))),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(
            copy_contract(shard_copy(w_shard(r), codec)),
            copy_binding(shard_target(w_shard(r))),
            ev,
        ),
{
    reveal(load_ctx);
    lemma_w_shard_ok(w, names, rank_sizes(z), r);
    lemma_shard_copy_ok(w, names, w_shard(r), codec, z.w, z.s, entry(ev), ev.args);
    lemma_copy_words(shard_copy(w_shard(r), codec), shard_target(w_shard(r)), ev);
}

pub(super) proof fn lemma_hcopy_binds(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
    z: RunShape,
)
    requires
        load_ctx(w, ev.args, names, z),
        r < 2,
    ensures
        binding_ok(
            w,
            copy_contract(shard_copy(hw_shard(r), codec)),
            copy_binding(shard_target(hw_shard(r))),
            ev.args,
            names,
            entry(ev),
        ),
        words_stable(
            copy_contract(shard_copy(hw_shard(r), codec)),
            copy_binding(shard_target(hw_shard(r))),
            ev,
        ),
{
    reveal(load_ctx);
    lemma_hw_shard_ok(w, names, head_sizes(z), r);
    lemma_shard_copy_ok(w, names, hw_shard(r), codec, z.hw, z.hs, entry(ev), ev.args);
    lemma_copy_words(shard_copy(hw_shard(r), codec), shard_target(hw_shard(r)), ev);
}

/// The load record meets every load unit's premises.
pub(super) proof fn lemma_load_ctx(
    w: EvaluationContext,
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
)
    requires
        split_source_ok(g1, p),
        shape_ok(z),
        shape_lens(optimized_graph(d_split(g1, p, z, codec)), z),
        record_ok(w, d_split(g1, p, z, codec), st),
        st.plan == 0,
    ensures
        load_ctx(w, st.args, st.names, z),
{
    reveal(load_ctx);
    lemma_optimized_graph_full(g1, p, z, codec);
    lemma_record_plan(w, g1, p, z, codec, st);
    lemma_load_args(g1, p, z, codec, st.args);
    lemma_load_names(w, g1, p, z, codec, st);
}

pub(super) proof fn lemma_load_wcut(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    r: nat,
)
    requires
        load_at(w, d, st, z, codec, (0 + r) as int),
        r < 2,
    ensures
        unit_binds(w, d, st, (0 + r) as int),
{
    lemma_load_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 0, (0 + r) as int) == local_contract(shard_local(w_shard(r), codec)));
    assert(plan_unit(d, 0, (0 + r) as int).binding == local_binding(shard_names(w_shard(r))));
    lemma_wcut_binds(w, r, codec, st.units[(0 + r) as int], st.names, z);
}

pub(super) proof fn lemma_load_hcut(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    r: nat,
)
    requires
        load_at(w, d, st, z, codec, (4 + r) as int),
        r < 2,
    ensures
        unit_binds(w, d, st, (4 + r) as int),
{
    lemma_load_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 0, (4 + r) as int) == local_contract(shard_local(hw_shard(r), codec)));
    assert(plan_unit(d, 0, (4 + r) as int).binding == local_binding(shard_names(hw_shard(r))));
    lemma_hcut_binds(w, r, codec, st.units[(4 + r) as int], st.names, z);
}

pub(super) proof fn lemma_load_wcopy(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    r: nat,
)
    requires
        load_at(w, d, st, z, codec, (2 + r) as int),
        r < 2,
    ensures
        unit_binds(w, d, st, (2 + r) as int),
{
    lemma_load_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 0, (2 + r) as int) == copy_contract(shard_copy(w_shard(r), codec)));
    assert(plan_unit(d, 0, (2 + r) as int).binding == copy_binding(shard_target(w_shard(r))));
    lemma_wcopy_binds(w, r, codec, st.units[(2 + r) as int], st.names, z);
}

pub(super) proof fn lemma_load_hcopy(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    r: nat,
)
    requires
        load_at(w, d, st, z, codec, (6 + r) as int),
        r < 2,
    ensures
        unit_binds(w, d, st, (6 + r) as int),
{
    lemma_load_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 0, (6 + r) as int) == copy_contract(shard_copy(hw_shard(r), codec)));
    assert(plan_unit(d, 0, (6 + r) as int).binding == copy_binding(shard_target(hw_shard(r))));
    lemma_hcopy_binds(w, r, codec, st.units[(6 + r) as int], st.names, z);
}

/// **Every load unit binds.**
pub(super) proof fn lemma_load_unit(
    w: EvaluationContext,
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
    u: int,
)
    requires
        split_source_ok(g1, p),
        shape_ok(z),
        shape_lens(optimized_graph(d_split(g1, p, z, codec)), z),
        record_ok(w, d_split(g1, p, z, codec), st),
        st.plan == 0,
        0 <= u < st.units.len(),
    ensures
        unit_binds(w, d_split(g1, p, z, codec), st, u),
{
    let d = d_split(g1, p, z, codec);
    lemma_record_plan(w, g1, p, z, codec, st);
    lemma_load_ctx(w, g1, p, z, codec, st);
    lemma_load_plan_len(codec);
    assert(load_at(w, d, st, z, codec, u));
    lemma_load_unit_at(w, d, st, z, codec, u);
}

/// The load units: of each weight, the host's two cuts and the copies to the ranks.
pub proof fn lemma_load_unit_at(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        load_at(w, d, st, z, codec, u),
        0 <= u < 8,
    ensures
        unit_binds(w, d, st, u),
{
    if u < 2 {
        lemma_load_wcut(w, d, st, z, codec, u as nat);
    } else if u < 4 {
        lemma_load_wcopy(w, d, st, z, codec, (u - 2) as nat);
    } else if u < 6 {
        lemma_load_hcut(w, d, st, z, codec, (u - 4) as nat);
    } else {
        lemma_load_hcopy(w, d, st, z, codec, (u - 6) as nat);
    }
}

} // verus!
