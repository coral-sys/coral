//! Every unit of the serving plan has a valid binding at its entry: the numbers it is called with,
//! then the unit's own lemma.
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use super::{
    lemma_fnorm_binds, lemma_gather_binds, lemma_inbox_binds, lemma_norm_binds,
    lemma_optimized_graph_full, lemma_part_binds, lemma_permute_binds, lemma_readback_binds,
    lemma_record_plan, lemma_reduce_binds, lemma_sampler_binds, lemma_serve_args,
    lemma_serve_names, lemma_serve_plan_body, lemma_serve_plan_len, lemma_serve_plan_units,
    lemma_share_binds, lemma_stage_binds, record_ok, serve_at, serve_ctx, unit_binds,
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
use crate::head_units::*;
use crate::ingress_copy::*;
use crate::local::*;
use crate::ranks::*;
use crate::sampler::*;
use crate::terms::*;
use crate::token::*;
use crate::unit::*;
use crate::units::*;
use vstd::prelude::*;

verus! {

/// The serving record meets every serving unit's premises.
pub(super) proof fn lemma_serve_ctx(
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
        st.plan == 1,
    ensures
        serve_ctx(w, st.args, st.names, z, st.args.ints[p_b()] as nat),
{
    reveal(serve_ctx);
    lemma_optimized_graph_full(g1, p, z, codec);
    lemma_record_plan(w, g1, p, z, codec, st);
    lemma_serve_args(g1, p, z, codec, st.args);
    lemma_serve_names(w, g1, p, z, codec, st);
}

pub(super) proof fn lemma_serve_norm(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    r: nat,
)
    requires
        serve_at(w, d, st, z, codec, (12 + r) as int),
        r < 2,
    ensures
        unit_binds(w, d, st, (12 + r) as int),
{
    let (ev, names, b) = (st.units[(12 + r) as int], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, (12 + r) as int) == local_contract(norm_local(r, codec)));
    assert(plan_unit(d, 1, (12 + r) as int).binding == local_binding(norm_names(r)));
    lemma_norm_binds(w, r, codec, ev, names, z, b);
}

pub(super) proof fn lemma_serve_part(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    r: nat,
)
    requires
        serve_at(w, d, st, z, codec, (14 + r) as int),
        r < 2,
    ensures
        unit_binds(w, d, st, (14 + r) as int),
{
    let (ev, names, b) = (st.units[(14 + r) as int], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, (14 + r) as int) == local_contract(part_local(r, codec)));
    assert(plan_unit(d, 1, (14 + r) as int).binding == local_binding(part_names(r)));
    lemma_part_binds(w, r, codec, ev, names, z, b);
}

pub(super) proof fn lemma_serve_reduce(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
)
    requires
        serve_at(w, d, st, z, codec, 16),
    ensures
        unit_binds(w, d, st, 16),
{
    let (ev, names, b) = (st.units[16], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, 16) == reduce_contract(codec));
    assert(plan_unit(d, 1, 16).binding == reduce_binding());
    lemma_reduce_binds(w, codec, ev, names, z, b);
}

pub(super) proof fn lemma_serve_fnorm(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    r: nat,
)
    requires
        serve_at(w, d, st, z, codec, (17 + r) as int),
        r < 2,
    ensures
        unit_binds(w, d, st, (17 + r) as int),
{
    let (ev, names, b) = (st.units[(17 + r) as int], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, (17 + r) as int) == local_contract(fnorm_local(r, codec)));
    assert(plan_unit(d, 1, (17 + r) as int).binding == local_binding(fnorm_names(r)));
    lemma_fnorm_binds(w, r, codec, ev, names, z, b);
}

pub(super) proof fn lemma_serve_share(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    r: nat,
)
    requires
        serve_at(w, d, st, z, codec, (19 + r) as int),
        r < 2,
    ensures
        unit_binds(w, d, st, (19 + r) as int),
{
    let (ev, names, b) = (st.units[(19 + r) as int], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, (19 + r) as int) == local_contract(share_local(r, codec)));
    assert(plan_unit(d, 1, (19 + r) as int).binding == local_binding(share_names(r)));
    lemma_share_binds(w, r, codec, ev, names, z, b);
}

pub(super) proof fn lemma_serve_gather(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
)
    requires
        serve_at(w, d, st, z, codec, 21),
    ensures
        unit_binds(w, d, st, 21),
{
    let (ev, names, b) = (st.units[21], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, 21) == gather_contract(codec));
    assert(plan_unit(d, 1, 21).binding == gather_binding());
    lemma_gather_binds(w, codec, ev, names, z, b);
}

pub(super) proof fn lemma_serve_permute(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    r: nat,
)
    requires
        serve_at(w, d, st, z, codec, (22 + r) as int),
        r < 2,
    ensures
        unit_binds(w, d, st, (22 + r) as int),
{
    let (ev, names, b) = (st.units[(22 + r) as int], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, (22 + r) as int) == permute_contract(r, codec));
    assert(plan_unit(d, 1, (22 + r) as int).binding == permute_binding());
    lemma_permute_binds(w, r, codec, ev, names, z, b);
}

/// The host's read (unit 26) binds: it has no item, no port, no node and no output.
pub proof fn lemma_serve_read(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
)
    requires
        serve_at(w, d, st, z, codec, 26),
    ensures
        unit_binds(w, d, st, 26),
{
    let ev = st.units[26];
    lemma_serve_plan_body(codec);
    lemma_split_contract_at(codec, c_read());
    assert(contract_of(d, 1, 26) == read_contract(codec));
    assert(plan_unit(d, 1, 26).binding == read_binding());
    lemma_read_binds(w, codec, ev, st.names);
}

/// The read's binding is valid at any entry, and it moves no index word.
pub(super) proof fn lemma_read_binds(
    w: EvaluationContext,
    codec: CodecId,
    ev: UnitEvent,
    names: Names,
)
    ensures
        binding_ok(w, read_contract(codec), read_binding(), ev.args, names, entry(ev)),
        words_stable(read_contract(codec), read_binding(), ev),
{
    let (k, b, m, args) = (read_contract(codec), read_binding(), entry(ev), ev.args);
    lemma_item_target(n_token());
    lemma_lin_const(args, seq![], 0);
    lemma_aff_without_words(m, args, seq![], lin(0, seq![]));
    lemma_no_pins(k, b, args, m);
    reveal(ports_single);
}

/// The token readback (unit 25) binds.
pub proof fn lemma_serve_readback(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
)
    requires
        serve_at(w, d, st, z, codec, 25),
    ensures
        unit_binds(w, d, st, 25),
{
    let (ev, names, b) = (st.units[25], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, 25) == copy_contract(readback_copy(codec)));
    assert(plan_unit(d, 1, 25).binding == copy_binding(item_target(n_token())));
    lemma_readback_binds(w, codec, ev, names, z, b);
}

pub(super) proof fn lemma_serve_sample(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
)
    requires
        serve_at(w, d, st, z, codec, 24),
    ensures
        unit_binds(w, d, st, 24),
{
    let (ev, names, b) = (st.units[24], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_units(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, 24) == sampler_contract(sample_codecs(codec)));
    assert(plan_unit(d, 1, 24).binding == sampler_binding());
    lemma_sampler_binds(w, codec, ev, names, z, b);
}

/// **Every serving unit binds.**
pub(super) proof fn lemma_serve_unit(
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
        st.plan == 1,
        0 <= u < st.units.len(),
    ensures
        unit_binds(w, d_split(g1, p, z, codec), st, u),
{
    hide(unit_binds);
    let d = d_split(g1, p, z, codec);
    lemma_record_plan(w, g1, p, z, codec, st);
    lemma_serve_ctx(w, g1, p, z, codec, st);
    lemma_serve_plan_len(codec);
    assert(serve_at(w, d, st, z, codec, u));
    lemma_serve_unit_at(w, d, st, z, codec, u);
}

/// A serving unit binds, by its kind.
pub(super) proof fn lemma_serve_unit_at(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        serve_at(w, d, st, z, codec, u),
        0 <= u < 27,
    ensures
        unit_binds(w, d, st, u),
{
    hide(unit_binds);
    hide(serve_at);
    if u < 12 {
        lemma_serve_unit_copies(w, d, st, z, codec, u);
    } else if u < 19 {
        lemma_serve_unit_body(w, d, st, z, codec, u);
    } else if u < 25 {
        lemma_serve_unit_head(w, d, st, z, codec, u);
    } else if u == 25 {
        lemma_serve_readback(w, d, st, z, codec);
    } else {
        lemma_serve_read(w, d, st, z, codec);
    }
}

/// The body's serving units and the final norms (units 12 to 18).
pub proof fn lemma_serve_unit_body(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        serve_at(w, d, st, z, codec, u),
        12 <= u < 19,
    ensures
        unit_binds(w, d, st, u),
{
    if u < 14 {
        lemma_serve_norm(w, d, st, z, codec, (u - 12) as nat);
    } else if u < 16 {
        lemma_serve_part(w, d, st, z, codec, (u - 14) as nat);
    } else if u == 16 {
        lemma_serve_reduce(w, d, st, z, codec);
    } else {
        lemma_serve_fnorm(w, d, st, z, codec, (u - 17) as nat);
    }
}

/// The head's serving units (units 19 to 24).
pub proof fn lemma_serve_unit_head(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        serve_at(w, d, st, z, codec, u),
        19 <= u < 25,
    ensures
        unit_binds(w, d, st, u),
{
    if u < 21 {
        lemma_serve_share(w, d, st, z, codec, (u - 19) as nat);
    } else if u == 21 {
        lemma_serve_gather(w, d, st, z, codec);
    } else if u < 24 {
        lemma_serve_permute(w, d, st, z, codec, (u - 22) as nat);
    } else {
        lemma_serve_sample(w, d, st, z, codec);
    }
}

/// The client-input copies (units 0 to 11): of each value the host's two into staging, then the
/// ranks' two onto the devices.
pub proof fn lemma_serve_unit_copies(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        serve_at(w, d, st, z, codec, u),
        0 <= u < 12,
    ensures
        unit_binds(w, d, st, u),
{
    let (v, r) = ((u / 4) as nat, (u % 2) as nat);
    if host_place(u) {
        assert(u == 4 * v + r);
        lemma_serve_inbox(w, d, st, z, codec, v, r);
    } else {
        assert(u == 4 * v + 2 + r);
        lemma_serve_stage(w, d, st, z, codec, v, r);
    }
}

pub(super) proof fn lemma_serve_inbox(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    v: nat,
    r: nat,
)
    requires
        serve_at(w, d, st, z, codec, (4 * v + r) as int),
        v < 3,
        r < 2,
    ensures
        unit_binds(w, d, st, (4 * v + r) as int),
{
    let (ev, names, b) = (st.units[(4 * v + r) as int], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_units(codec);
    lemma_split_ingress_contracts(codec, v, r);
    assert(contract_of(d, 1, (4 * v + r) as int) == inbox_contract(
        client_of(v),
        r,
        0,
        sample_codecs(codec),
    ));
    assert(plan_unit(d, 1, (4 * v + r) as int).binding == copy_binding(
        item_target(feed_of(v, codec).node),
    ));
    lemma_inbox_binds(w, v, r, codec, ev, names, z, b);
}

pub(super) proof fn lemma_serve_stage(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    v: nat,
    r: nat,
)
    requires
        serve_at(w, d, st, z, codec, (4 * v + 2 + r) as int),
        v < 3,
        r < 2,
    ensures
        unit_binds(w, d, st, (4 * v + 2 + r) as int),
{
    let (ev, names, b) = (st.units[(4 * v + 2 + r) as int], st.names, st.args.ints[p_b()] as nat);
    lemma_serve_plan_units(codec);
    lemma_split_ingress_contracts(codec, v, r);
    assert(contract_of(d, 1, (4 * v + 2 + r) as int) == stage_contract(
        client_of(v),
        r,
        0,
        sample_codecs(codec),
    ));
    assert(plan_unit(d, 1, (4 * v + 2 + r) as int).binding == copy_binding(
        item_target(feed_of(v, codec).node),
    ));
    lemma_stage_binds(w, v, r, codec, ev, names, z, b);
}

} // verus!
