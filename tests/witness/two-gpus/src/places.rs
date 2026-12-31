//! The two plans as tables (`flow::Flow`): what each unit reads and stores, in which buffer, and
//! where each value it reads comes from. `lemma_serve_is` and `lemma_load_is` tie the tables to the
//! plans; `lemma_serve_flow` and `lemma_load_flow` pass their static check. The startup-check
//! witnesses read only the tables.
pub use crate::load_table::*;
pub use crate::serve_check::*;
use crate::deploy::*;
use crate::flow::*;
use crate::full::*;
use crate::head_model::*;
use crate::head_units::*;
use crate::joint::*;
use crate::local::*;
use crate::model::*;
use crate::ranks::*;
use crate::token::*;
use crate::sampler::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use crate::plain::*;
use crate::uploads::*;
use crate::block::*;
use crate::copy::*;
use crate::ingress_copy::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Places
pub open spec fn pl_x(r: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 20 + r, view: tile_view(t_x(r), row_codec(codec)), target: item_target(n_x()) }
}

pub open spec fn pl_norm(r: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 22 + r, view: tile_view(t_norm(r), codec), target: item_target(n_norm(r)) }
}

pub open spec fn pl_slice(r: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 24 + r, view: tile_view(t_slice(r), codec), target: load_target(n_slice(r)) }
}

/// The accumulator holds rank `r`'s part, then the sum.
pub open spec fn pl_part(r: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 10 + r, view: row_view(r, codec), target: item_target(n_part(r)) }
}

pub open spec fn pl_sum(r: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 10 + r, view: row_view(r, codec), target: item_target(n_sum()) }
}

/// Rank `r`'s final norm rows.
pub open spec fn pl_fnorm(r: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 50 + r, view: tile_view(t_fnorm(r), codec), target: item_target(n_fnorm(r)) }
}

pub open spec fn pl_hslice(r: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 30 + r, view: tile_view(t_hslice(r), codec), target: load_target(n_hslice(r)) }
}

pub open spec fn pl_share(r: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 34 + r, view: tile_view(t_share(r), codec), target: item_target(n_hpart(r)) }
}

/// The logits rank by rank, then row by row.
pub open spec fn pl_gather(q: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 36 + q, view: rm_view(q, codec), target: item_target(n_logits()) }
}

pub open spec fn pl_rows(q: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 40 + q, view: tile_view(t_logits(q), codec), target: item_target(n_logits()) }
}

/// Rank `q`'s tokens, words and position tables (the served sampler's packed tables).
pub open spec fn pl_token(q: nat, codec: CodecId) -> FlowPlace {
    FlowPlace {
        buf: 42 + q,
        view: token_view(q, sample_codecs(codec)),
        target: item_target(n_token()),
    }
}

pub open spec fn pl_words(q: nat, codec: CodecId) -> FlowPlace {
    FlowPlace {
        buf: 44 + q,
        view: words_view(q, sample_codecs(codec)),
        target: item_target(n_words()),
    }
}

pub open spec fn pl_pos(q: nat, codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 46 + q, view: pos_view(q, sample_codecs(codec)), target: item_target(n_pos()) }
}

// ---------------------------------------------------------------- The table
/// What unit `u` reads, port by port.
pub open spec fn body_ports(u: int, codec: CodecId) -> Seq<FlowPlace> {
    if u == 0 {
        seq![pl_x(0, codec)]
    } else if u == 1 {
        seq![pl_x(1, codec)]
    } else if u == 2 {
        seq![pl_slice(0, codec), pl_norm(0, codec)]
    } else if u == 3 {
        seq![pl_slice(1, codec), pl_norm(1, codec)]
    } else if u == 4 {
        seq![pl_part(0, codec), pl_part(1, codec)]
    } else if u == 5 {
        seq![pl_sum(0, codec)]
    } else if u == 6 {
        seq![pl_sum(1, codec)]
    } else if u == 7 {
        seq![pl_hslice(0, codec), pl_fnorm(0, codec)]
    } else if u == 8 {
        seq![pl_hslice(1, codec), pl_fnorm(1, codec)]
    } else if u == 9 {
        seq![pl_share(0, codec), pl_share(1, codec)]
    } else if u == 10 {
        seq![pl_gather(0, codec)]
    } else if u == 11 {
        seq![pl_gather(1, codec)]
    } else {
        seq![
            pl_rows(0, codec),
            pl_words(0, codec),
            pl_pos(0, codec),
            pl_rows(1, codec),
            pl_words(1, codec),
            pl_pos(1, codec),
        ]
    }
}

/// What unit `u` stores, output by output.
pub open spec fn body_outs(u: int, codec: CodecId) -> Seq<FlowPlace> {
    if u == 0 {
        seq![pl_norm(0, codec)]
    } else if u == 1 {
        seq![pl_norm(1, codec)]
    } else if u == 2 {
        seq![pl_part(0, codec)]
    } else if u == 3 {
        seq![pl_part(1, codec)]
    } else if u == 4 {
        seq![pl_sum(0, codec), pl_sum(1, codec)]
    } else if u == 5 {
        seq![pl_fnorm(0, codec)]
    } else if u == 6 {
        seq![pl_fnorm(1, codec)]
    } else if u == 7 {
        seq![pl_share(0, codec)]
    } else if u == 8 {
        seq![pl_share(1, codec)]
    } else if u == 9 {
        seq![pl_gather(0, codec), pl_gather(1, codec)]
    } else if u == 10 {
        seq![pl_rows(0, codec)]
    } else if u == 11 {
        seq![pl_rows(1, codec)]
    } else {
        seq![pl_token(0, codec), pl_token(1, codec)]
    }
}

/// The value unit `u` computes; `None` for a copy.
pub open spec fn body_node(u: int) -> Option<GraphNodeId> {
    if u == 0 {
        Some(n_norm(0))
    } else if u == 1 {
        Some(n_norm(1))
    } else if u == 2 {
        Some(n_part(0))
    } else if u == 3 {
        Some(n_part(1))
    } else if u == 4 {
        Some(n_sum())
    } else if u == 5 {
        Some(n_fnorm(0))
    } else if u == 6 {
        Some(n_fnorm(1))
    } else if u == 7 {
        Some(n_hpart(0))
    } else if u == 8 {
        Some(n_hpart(1))
    } else if u == 9 {
        Some(n_logits())
    } else if u == 12 {
        Some(n_token())
    } else {
        None
    }
}

/// Unit `u`'s contract and binding in the serving plan.
pub open spec fn serve_contract(codec: CodecId, u: int) -> KernelContract {
    split_contracts(codec)[serve_plan(codec).units[u].contract]
}

pub open spec fn serve_binding(codec: CodecId, u: int) -> Binding {
    serve_plan(codec).units[u].binding
}

/// Body unit `u` (unit 12 + u of the plan).
pub open spec fn body_unit_contract(codec: CodecId, u: int) -> KernelContract {
    serve_contract(codec, 12 + u)
}

pub open spec fn body_unit_binding(codec: CodecId, u: int) -> Binding {
    serve_binding(codec, 12 + u)
}

// ---------------------------------------------------------------- The table holds, kind by kind
pub proof fn lemma_as_local(
    l: Local,
    ln: LocalNames,
    ports: Seq<FlowPlace>,
    out: FlowPlace,
    sreads: Seq<FlowSide>,
    swrites: Seq<FlowSide>,
)
    requires
        l.side_reads.len() == sreads.len(),
        forall|x: int| 0 <= x < sreads.len() ==> l.side_reads[x] == (#[trigger] sreads[x]).view,
        l.side_writes.len() == swrites.len(),
        forall|x: int| 0 <= x < swrites.len() ==> l.side_writes[x] == (#[trigger] swrites[x]).view,
        l.ins.len() == ports.len(),
        ln.ins.len() == ports.len(),
        forall|p: int|
            0 <= p < ports.len() ==> l.ins[p] == (#[trigger] ports[p]).view && ln.ins[p]
                == ports[p].target,
        l.out == out.view,
        ln.out == out.target,
    ensures
        unit_as(
            local_contract(l),
            local_binding(ln),
            ports,
            seq![out],
            sreads,
            swrites,
            Some(out.target.node),
        ),
{
    lemma_no_pin();
    reveal(unit_as);
    reveal(local_contract);
    reveal(local_binding);
    let (j, jn) = (joint_of(l), joint_names(ln));
    lemma_joint_contract(j);
    lemma_joint_output(j, 0);
    lemma_joint_bound(jn, 1);
    reveal(joint_contract);
    assert forall|p: int| 0 <= p < ports.len() implies local_contract(l).inputs[p].view == (
    #[trigger] ports[p]).view by {
        lemma_joint_port(j, p);
    }
}

proof fn lemma_as_norm(r: nat, codec: CodecId)
    requires
        r < 2,
    ensures
        unit_as(
            local_contract(norm_local(r, codec)),
            local_binding(norm_names(r)),
            seq![pl_x(r, codec)],
            seq![pl_norm(r, codec)],
            body_side_reads(r as int, codec),
            body_side_writes(r as int, codec),
            Some(n_norm(r)),
        ),
{
    lemma_item_target(n_norm(r));
    lemma_as_local(
        norm_local(r, codec),
        norm_names(r),
        seq![pl_x(r, codec)],
        pl_norm(r, codec),
        body_side_reads(r as int, codec),
        body_side_writes(r as int, codec),
    );
}

proof fn lemma_as_part(r: nat, codec: CodecId)
    ensures
        unit_as(
            local_contract(part_local(r, codec)),
            local_binding(part_names(r)),
            seq![pl_slice(r, codec), pl_norm(r, codec)],
            seq![pl_part(r, codec)],
            seq![],
            seq![],
            Some(n_part(r)),
        ),
{
    lemma_part_local(r, codec);
    lemma_part_names(r);
    lemma_item_target(n_part(r));
    lemma_as_local(
        part_local(r, codec),
        part_names(r),
        seq![pl_slice(r, codec), pl_norm(r, codec)],
        pl_part(r, codec),
        seq![],
        seq![],
    );
}

proof fn lemma_as_fnorm(r: nat, codec: CodecId)
    ensures
        unit_as(
            local_contract(fnorm_local(r, codec)),
            local_binding(fnorm_names(r)),
            seq![pl_sum(r, codec)],
            seq![pl_fnorm(r, codec)],
            seq![],
            seq![],
            Some(n_fnorm(r)),
        ),
{
    lemma_fnorm_local(r, codec);
    lemma_fnorm_names(r);
    lemma_item_target(n_fnorm(r));
    lemma_as_local(
        fnorm_local(r, codec),
        fnorm_names(r),
        seq![pl_sum(r, codec)],
        pl_fnorm(r, codec),
        seq![],
        seq![],
    );
}

proof fn lemma_as_share(r: nat, codec: CodecId)
    ensures
        unit_as(
            local_contract(share_local(r, codec)),
            local_binding(share_names(r)),
            seq![pl_hslice(r, codec), pl_fnorm(r, codec)],
            seq![pl_share(r, codec)],
            seq![],
            seq![],
            Some(n_hpart(r)),
        ),
{
    lemma_share_local(r, codec);
    lemma_share_names(r);
    lemma_item_target(n_hpart(r));
    lemma_as_local(
        share_local(r, codec),
        share_names(r),
        seq![pl_hslice(r, codec), pl_fnorm(r, codec)],
        pl_share(r, codec),
        seq![],
        seq![],
    );
}

proof fn lemma_as_reduce(codec: CodecId)
    ensures
        unit_as(
            reduce_contract(codec),
            reduce_binding(),
            seq![pl_part(0, codec), pl_part(1, codec)],
            seq![pl_sum(0, codec), pl_sum(1, codec)],
            seq![],
            seq![],
            Some(n_sum()),
        ),
{
    lemma_no_pin();
    reveal(unit_as);
    lemma_reduce_contract(codec);
    lemma_reduce_bound();
}

proof fn lemma_as_gather(codec: CodecId)
    ensures
        unit_as(
            gather_contract(codec),
            gather_binding(),
            seq![pl_share(0, codec), pl_share(1, codec)],
            seq![pl_gather(0, codec), pl_gather(1, codec)],
            seq![],
            seq![],
            Some(n_logits()),
        ),
{
    lemma_no_pin();
    reveal(unit_as);
    lemma_gather_contract(codec);
    lemma_gather_binding();
}

proof fn lemma_as_permute(q: nat, codec: CodecId)
    ensures
        unit_as(
            permute_contract(q, codec),
            permute_binding(),
            seq![pl_gather(q, codec)],
            seq![pl_rows(q, codec)],
            seq![],
            seq![],
            None,
        ),
{
    lemma_no_pin();
    reveal(unit_as);
    lemma_permute_contract(q, codec);
    lemma_permute_binding();
}

/// The sampler's ports read no zero and take no pin.
proof fn lemma_sampler_plain(c: SampleCodecs)
    ensures
        plain_ports(sampler_contract(c)),
{
    lemma_no_pin();
    let k = sampler_contract(c);
    lemma_sampler_contract(c);
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).zero.len()
        == 0 by {
        if p == 0 {
        } else if p == 1 {
        } else if p == 2 {
        } else if p == 3 {
        } else if p == 4 {
        } else {
        }
    }
}

/// Rank `q`'s sampler event, field by field, without its launch.
proof fn lemma_sampler_event_fields(q: nat, c: SampleCodecs)
    ensures
        sampler_event(q, c).reads == seq![
            tile_view(t_logits(q), c.real),
            words_view(q, c),
            pos_view(q, c),
        ],
        sampler_event(q, c).writes == seq![token_view(q, c)],
        sampler_event(q, c).int_pre == seq![pos_fact(q)],
{
}

/// The served sampler, one launch a rank: each reads its rank's logits rows, words and position,
/// and writes its tokens.
proof fn lemma_as_sampler(codec: CodecId)
    ensures
        unit_ranks(
            sampler_contract(sample_codecs(codec)),
            sampler_binding(),
            body_ports(12, codec),
            body_outs(12, codec),
            3,
            sampler_pres(),
            Some(n_token()),
        ),
{
    lemma_no_pin();
    let c = sample_codecs(codec);
    reveal(unit_ranks);
    lemma_sampler_contract(c);
    lemma_sampler_binding();
    lemma_sampler_plain(c);
    lemma_sampler_event_facts(codec);
}

/// The served sampler's two events: each reads its rank's three ports, stores its rank's tokens and
/// assumes its rank's position fact.
proof fn lemma_sampler_event_facts(codec: CodecId)
    ensures
        sampler_contract(sample_codecs(codec)).events.len() == 2,
        forall|e: int|
            0 <= e < 2 ==> (#[trigger] sampler_contract(
                sample_codecs(codec),
            ).events[e]).int_pre.len() == sampler_pres()[e].len(),
        forall|e: int, f: int|
            0 <= e < 2 && 0 <= f < sampler_pres()[e].len() ==> (#[trigger] sampler_contract(
                sample_codecs(codec),
            ).events[e].int_pre[f]) == sampler_pres()[e][f].fact,
        forall|e: int|
            0 <= e < 2 ==> (#[trigger] sampler_contract(sample_codecs(codec)).events[e]).writes
                == seq![body_outs(12, codec)[e].view],
        forall|e: int|
            0 <= e < 2 ==> (#[trigger] sampler_contract(sample_codecs(codec)).events[e]).reads.len()
                == 3,
        forall|e: int, i: int|
            0 <= e < 2 && 0 <= i < 3 ==> (#[trigger] sampler_contract(
                sample_codecs(codec),
            ).events[e].reads[i]) == body_ports(12, codec)[e * 3 + i].view,
{
    // Hidden: 347,498 with it, 407,416 without (dearest of four seeds).
    hide(sampler_event);
    let c = sample_codecs(codec);
    let (k, ports) = (sampler_contract(c), body_ports(12, codec));
    lemma_sampler_contract(c);
    lemma_sampler_event_fields(0, c);
    lemma_sampler_event_fields(1, c);
    assert forall|e: int, i: int| 0 <= e < 2 && 0 <= i < 3 implies (#[trigger] k.events[e].reads[i])
        == ports[e * 3 + i].view by {
        if e == 0 {
            assert(k.events[0] == sampler_event(0, c));
        } else {
            assert(k.events[1] == sampler_event(1, c));
        }
    }
    assert forall|e: int| 0 <= e < 2 implies (#[trigger] k.events[e]).int_pre == seq![
        sampler_pres()[e][0].fact,
    ] by {
        if e == 0 {
            assert(k.events[0] == sampler_event(0, c));
        } else {
            assert(k.events[1] == sampler_event(1, c));
        }
    }
    assert forall|e: int, f: int| 0 <= e < 2 && 0 <= f < sampler_pres()[e].len() implies (
    #[trigger] k.events[e].int_pre[f]) == sampler_pres()[e][f].fact by {
        assert(k.events[e].int_pre == seq![sampler_pres()[e][0].fact]);
    }
    assert forall|e: int| 0 <= e < 2 implies (#[trigger] k.events[e]).writes == seq![
        body_outs(12, codec)[e].view,
    ] by {
        if e == 0 {
            assert(k.events[0] == sampler_event(0, c));
        } else {
            assert(k.events[1] == sampler_event(1, c));
        }
    }
}

/// The serving plan's bindings.
proof fn lemma_body_bindings(codec: CodecId)
    ensures
        body_unit_binding(codec, 0) == local_binding(norm_names(0)),
        body_unit_binding(codec, 1) == local_binding(norm_names(1)),
        body_unit_binding(codec, 2) == local_binding(part_names(0)),
        body_unit_binding(codec, 3) == local_binding(part_names(1)),
        body_unit_binding(codec, 4) == reduce_binding(),
        body_unit_binding(codec, 5) == local_binding(fnorm_names(0)),
        body_unit_binding(codec, 6) == local_binding(fnorm_names(1)),
        body_unit_binding(codec, 7) == local_binding(share_names(0)),
        body_unit_binding(codec, 8) == local_binding(share_names(1)),
        body_unit_binding(codec, 9) == gather_binding(),
        body_unit_binding(codec, 10) == permute_binding(),
        body_unit_binding(codec, 11) == permute_binding(),
        body_unit_binding(codec, 12) == sampler_binding(),
{
    reveal(serve_plan);
    reveal(body_units);
    reveal(ingress_units);
    let (a, b) = (ingress_units(codec), body_units(codec));
    assert(a.len() == 12 && b.len() == 15);
    assert forall|u: int| 0 <= u < 15 implies (a + b)[12 + u] == b[u] by {}
}

/// Unit `u`'s contract and binding, by kind.
pub open spec fn body_contract_by_kind(u: int, codec: CodecId) -> KernelContract {
    if u < 2 {
        local_contract(norm_local(u as nat, codec))
    } else if u < 4 {
        local_contract(part_local((u - 2) as nat, codec))
    } else if u == 4 {
        reduce_contract(codec)
    } else if u < 7 {
        local_contract(fnorm_local((u - 5) as nat, codec))
    } else if u < 9 {
        local_contract(share_local((u - 7) as nat, codec))
    } else if u == 9 {
        gather_contract(codec)
    } else if u < 12 {
        permute_contract((u - 10) as nat, codec)
    } else {
        sampler_contract(sample_codecs(codec))
    }
}

pub open spec fn body_binding_by_kind(u: int) -> Binding {
    if u < 2 {
        local_binding(norm_names(u as nat))
    } else if u < 4 {
        local_binding(part_names((u - 2) as nat))
    } else if u == 4 {
        reduce_binding()
    } else if u < 7 {
        local_binding(fnorm_names((u - 5) as nat))
    } else if u < 9 {
        local_binding(share_names((u - 7) as nat))
    } else if u == 9 {
        gather_binding()
    } else if u < 12 {
        permute_binding()
    } else {
        sampler_binding()
    }
}

/// The body units' contracts and bindings.
proof fn lemma_body_kb_lo(codec: CodecId, u: int)
    requires
        0 <= u < 7,
    ensures
        body_unit_contract(codec, u) == body_contract_by_kind(u, codec),
        body_unit_binding(codec, u) == body_binding_by_kind(u),
{
    lemma_serve_units(codec);
    lemma_split_contracts(codec);
    lemma_body_bindings(codec);
    assert(forall|b: nat| #[trigger] serving_unit_index(b) == 12 + b);
    if u == 0 {
    } else if u == 1 {
    } else if u == 2 {
    } else if u == 3 {
    } else if u == 4 {
    } else if u == 5 {
    } else {
    }
}

/// The head units' contracts and bindings.
pub proof fn lemma_body_kb_hi(codec: CodecId, u: int)
    requires
        7 <= u < 13,
    ensures
        body_unit_contract(codec, u) == body_contract_by_kind(u, codec),
        body_unit_binding(codec, u) == body_binding_by_kind(u),
{
    lemma_serve_units(codec);
    lemma_split_contracts(codec);
    lemma_body_bindings(codec);
    assert(forall|b: nat| #[trigger] serving_unit_index(b) == 12 + b);
    if u == 7 {
    } else if u == 8 {
    } else if u == 9 {
    } else if u == 10 {
    } else if u == 11 {
    } else {
    }
}

/// **The table is the serving plan**, for the units with one event.
pub proof fn lemma_body_unit(codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        unit_as(
            body_unit_contract(codec, u),
            body_unit_binding(codec, u),
            body_ports(u, codec),
            body_outs(u, codec),
            body_side_reads(u, codec),
            body_side_writes(u, codec),
            body_node(u),
        ),
{
    if u < 7 {
        lemma_body_kb_lo(codec, u);
        lemma_body_unit_lo(codec, u);
    } else {
        lemma_body_kb_hi(codec, u);
        lemma_body_unit_hi(codec, u);
    }
}

/// The body's units: norms, parts, the all-reduce, final norms.
proof fn lemma_body_unit_lo(codec: CodecId, u: int)
    requires
        0 <= u < 7,
    ensures
        unit_as(
            body_contract_by_kind(u, codec),
            body_binding_by_kind(u),
            body_ports(u, codec),
            body_outs(u, codec),
            body_side_reads(u, codec),
            body_side_writes(u, codec),
            body_node(u),
        ),
{
    if u < 2 {
        lemma_as_norm(u as nat, codec);
    } else if u < 4 {
        lemma_as_part((u - 2) as nat, codec);
    } else if u == 4 {
        lemma_as_reduce(codec);
    } else {
        lemma_as_fnorm((u - 5) as nat, codec);
    }
}

/// The head's one-event units: shares, the gather, permutes.
proof fn lemma_body_unit_hi(codec: CodecId, u: int)
    requires
        7 <= u < 12,
    ensures
        unit_as(
            body_contract_by_kind(u, codec),
            body_binding_by_kind(u),
            body_ports(u, codec),
            body_outs(u, codec),
            body_side_reads(u, codec),
            body_side_writes(u, codec),
            body_node(u),
        ),
{
    if u < 9 {
        lemma_as_share((u - 7) as nat, codec);
    } else if u == 9 {
        lemma_as_gather(codec);
    } else {
        lemma_as_permute((u - 10) as nat, codec);
    }
}

/// **The table is the serving plan**, for the sampler: a launch on each rank.
pub proof fn lemma_body_sampler(codec: CodecId)
    ensures
        unit_ranks(
            body_unit_contract(codec, 12),
            body_unit_binding(codec, 12),
            body_ports(12, codec),
            body_outs(12, codec),
            3,
            sampler_pres(),
            body_node(12),
        ),
{
    lemma_body_kb_hi(codec, 12);
    lemma_as_sampler(codec);
}

// ---------------------------------------------------------------- Sources
pub open spec fn body_port_source(u: int, p: int) -> FlowSrc {
    if u == 0 || u == 1 {
        FlowSrc::Entry(u)
    } else if u == 2 || u == 3 {
        if p == 0 {
            FlowSrc::Entry(u)
        } else {
            FlowSrc::Unit(u - 2, 0)
        }
    } else if u == 4 {
        FlowSrc::Unit(2 + p, 0)
    } else if u == 5 || u == 6 {
        FlowSrc::Unit(4, u - 5)
    } else if u == 7 || u == 8 {
        if p == 0 {
            FlowSrc::Entry(u - 3)
        } else {
            FlowSrc::Unit(u - 2, 0)
        }
    } else if u == 9 {
        FlowSrc::Unit(7 + p, 0)
    } else if u == 10 || u == 11 {
        FlowSrc::Unit(9, u - 10)
    } else if p == 0 || p == 3 {
        FlowSrc::Unit(10 + p / 3, 0)
    } else if p == 1 || p == 4 {
        FlowSrc::Entry(6 + p / 3)
    } else {
        FlowSrc::Entry(8 + p / 3)
    }
}

pub open spec fn body_entry(codec: CodecId) -> Seq<FlowPlace> {
    seq![
        pl_x(0, codec),
        pl_x(1, codec),
        pl_slice(0, codec),
        pl_slice(1, codec),
        pl_hslice(0, codec),
        pl_hslice(1, codec),
        pl_words(0, codec),
        pl_words(1, codec),
        pl_pos(0, codec),
        pl_pos(1, codec),
    ]
}

pub open spec fn exit_places(codec: CodecId) -> Seq<FlowPlace> {
    seq![
        pl_sum(0, codec),
        pl_sum(1, codec),
        pl_token(0, codec),
        pl_token(1, codec),
        pl_readback(codec),
    ]
}

/// Unit `u` writes buffer `b`.
pub open spec fn body_writes(u: int, b: nat) -> bool {
    ||| (u < 2 && (b == 22 + u || b == 64 + u || b == 66 + u))
    ||| ((u == 2 || u == 3) && b == 8 + u)
    ||| (u == 4 && (b == 10 || b == 11))
    ||| ((u == 5 || u == 6) && b == 45 + u)
    ||| ((u == 7 || u == 8) && b == 27 + u)
    ||| (u == 9 && (b == 36 || b == 37))
    ||| ((u == 10 || u == 11) && b == 30 + u)
    ||| (u == 12 && (b == 42 || b == 43))
}

/// The norms' side views (the served kernel's residual, norm weight and error word; footprint only,
/// no value): unit `u` below 2 is rank `u`'s norm; no other unit has side views.
pub open spec fn body_side_reads(u: int, codec: CodecId) -> Seq<FlowSide> {
    if 0 <= u < 2 {
        seq![
            FlowSide { buf: (60 + u) as nat, view: tile_view(t_resid(u as nat), codec) },
            FlowSide { buf: (62 + u) as nat, view: tile_view(t_nweight(u as nat), codec) },
            FlowSide { buf: (66 + u) as nat, view: tile_view(t_err(u as nat), codec) },
        ]
    } else {
        seq![]
    }
}

pub open spec fn body_side_writes(u: int, codec: CodecId) -> Seq<FlowSide> {
    if 0 <= u < 2 {
        seq![
            FlowSide { buf: (64 + u) as nat, view: tile_view(t_resid_out(u as nat), codec) },
            FlowSide { buf: (66 + u) as nat, view: tile_view(t_err(u as nat), codec) },
        ]
    } else {
        seq![]
    }
}

/// Each output is in a buffer its unit writes.
pub proof fn lemma_body_outs_written(u: int, o: int, codec: CodecId)
    requires
        0 <= u < 13,
        0 <= o < body_outs(u, codec).len(),
    ensures
        body_writes(u, body_outs(u, codec)[o].buf),
{
}

/// How unit `u`'s events share its footprint: the sampler has one a rank.
pub open spec fn body_split(u: int) -> EventSplit {
    if u == 12 {
        EventSplit::PerRank(3, sampler_pres())
    } else {
        EventSplit::Whole
    }
}

/// The sampler's launch on rank `q` assumes that rank's positions are not negative (`pos_fact(q)`,
/// in buffer 46 + q): what rank `q`'s device copy of the positions (unit 10 + q) promises.
pub open spec fn sampler_pres() -> Seq<Seq<IntPre>> {
    seq![
        seq![IntPre { fact: pos_fact(0), buf: 46, src: IntFrom::Post(10, 0) }],
        seq![IntPre { fact: pos_fact(1), buf: 47, src: IntFrom::Post(11, 0) }],
    ]
}

/// The serving plan's integer entry facts.
pub open spec fn int_entry_facts() -> Seq<MemAssert> {
    Seq::empty()
}

// ---------------------------------------------------------------- The client-input copies (units
// 0-11)
/// Client value `v`'s copy units: the host's copy of value `v` to rank `r` is unit `4 v + r`, rank
/// `r`'s copy of it to its own memory is unit `4 v + 2 + r`.
pub open spec fn copy_unit_value(u: int) -> nat {
    if u < 4 {
        0
    } else if u < 8 {
        1
    } else {
        2
    }
}

pub open spec fn copy_unit_rank(u: int) -> nat {
    (u % 2) as nat
}

/// Value `v`'s rows in the step's inbox, in rank `r`'s staging, and on rank `r`.
pub open spec fn pl_inbox(v: nat, codec: CodecId) -> FlowPlace {
    FlowPlace {
        buf: (80 + v) as nat,
        view: feed_of(v, codec).inbox,
        target: item_target(feed_of(v, codec).node),
    }
}

pub open spec fn pl_stage(v: nat, r: nat, codec: CodecId) -> FlowPlace {
    FlowPlace {
        buf: b_stage(client_of(v), r).0,
        view: (feed_of(v, codec).stage)(r),
        target: item_target(feed_of(v, codec).node),
    }
}

pub open spec fn pl_rank(v: nat, r: nat, codec: CodecId) -> FlowPlace {
    if v == 0 {
        pl_x(r, codec)
    } else if v == 1 {
        pl_words(r, codec)
    } else {
        pl_pos(r, codec)
    }
}

pub open spec fn copy_ports(u: int, codec: CodecId) -> Seq<FlowPlace> {
    if host_place(u) {
        seq![pl_inbox(copy_unit_value(u), codec)]
    } else {
        seq![pl_stage(copy_unit_value(u), copy_unit_rank(u), codec)]
    }
}

pub open spec fn copy_outs(u: int, codec: CodecId) -> Seq<FlowPlace> {
    if host_place(u) {
        seq![pl_stage(copy_unit_value(u), copy_unit_rank(u), codec)]
    } else {
        seq![pl_rank(copy_unit_value(u), copy_unit_rank(u), codec)]
    }
}

pub open spec fn copy_src(u: int) -> FlowSrc {
    if host_place(u) {
        FlowSrc::Entry(4 + copy_unit_value(u) as int)
    } else {
        FlowSrc::Unit(u - 2, 0)
    }
}

/// A client copy moves its two buffers whole. Rank `r`'s copy of the positions promises that no
/// position in its table is negative.
pub open spec fn copy_split(u: int) -> EventSplit {
    if copy_unit_value(u) != 2 || host_place(u) {
        EventSplit::Moved(Seq::empty())
    } else {
        EventSplit::Moved(seq![long_fact(b_pos(copy_unit_rank(u)))])
    }
}

/// Buffer `b`, whole, where copy `u` reads or writes it.
pub open spec fn copy_block(u: int, b: nat) -> Block {
    whole_of(BufferId(b), feed_bytes(client_of(copy_unit_value(u))))
}

pub open spec fn copy_side_reads(u: int, codec: CodecId) -> Seq<FlowSide> {
    seq![
        FlowSide {
            buf: copy_ports(u, codec)[0].buf,
            view: block_read(copy_block(u, copy_ports(u, codec)[0].buf)),
        },
    ]
}

pub open spec fn copy_side_writes(u: int, codec: CodecId) -> Seq<FlowSide> {
    seq![
        FlowSide {
            buf: copy_outs(u, codec)[0].buf,
            view: block_write(copy_block(u, copy_outs(u, codec)[0].buf)),
        },
    ]
}

/// Copy unit `u` writes buffer `b`.
pub open spec fn copy_writes(u: int, b: nat) -> bool {
    if host_place(u) {
        b == b_stage(client_of(copy_unit_value(u)), copy_unit_rank(u)).0
    } else {
        b == pl_rank(copy_unit_value(u), copy_unit_rank(u), CodecId(0)).buf
    }
}

pub open spec fn copy_unit_contract(u: int, codec: CodecId) -> KernelContract {
    if host_place(u) {
        inbox_contract(client_of(copy_unit_value(u)), copy_unit_rank(u), 0, sample_codecs(codec))
    } else {
        stage_contract(client_of(copy_unit_value(u)), copy_unit_rank(u), 0, sample_codecs(codec))
    }
}

pub open spec fn copy_unit_binding(u: int, codec: CodecId) -> Binding {
    copy_binding(item_target(feed_of(copy_unit_value(u), codec).node))
}

// ---------------------------------------------------------------- The token readback (unit 25)
/// Rank 0's tokens as the host reads them back: buffer 86, one token an item.
pub open spec fn pl_readback(codec: CodecId) -> FlowPlace {
    FlowPlace {
        buf: 86,
        view: table_view(b_readback(), 8, 1, sample_codecs(codec).long),
        target: item_target(n_token()),
    }
}

/// Unit 25's contract and binding.
proof fn lemma_readback_kb(codec: CodecId)
    ensures
        serve_contract(codec, 25) == copy_contract(readback_copy(codec)),
        serve_binding(codec, 25) == copy_binding(item_target(n_token())),
{
    lemma_serve_units(codec);
    lemma_split_contracts(codec);
    assert(serving_unit_index(13) == 25);
    lemma_readback_binding(codec);
}

/// Unit 25's binding: the token's name.
proof fn lemma_readback_binding(codec: CodecId)
    ensures
        serve_binding(codec, 25) == copy_binding(item_target(n_token())),
{
    reveal(serve_plan);
    reveal(body_units);
    reveal(ingress_units);
    let (a, b) = (ingress_units(codec), body_units(codec));
    assert(a.len() == 12 && b.len() == 15);
    assert((a + b)[25] == b[13]);
}

/// The readback is a plain copy: it moves the first word of rank 0's token table to the host's.
proof fn lemma_as_readback(codec: CodecId)
    ensures
        unit_moved(
            copy_contract(readback_copy(codec)),
            copy_binding(item_target(n_token())),
            seq![pl_token(0, codec)],
            seq![pl_readback(codec)],
            unit_side_reads(25, codec),
            unit_side_writes(25, codec),
            Seq::empty(),
            None,
        ),
{
    lemma_no_pin();
    lemma_copy_bound(item_target(n_token()));
    reveal(unit_moved);
    reveal(copy_contract);
    let k = copy_contract(readback_copy(codec));
    assert(plain_ports(k)) by {
        assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).zero.len()
            == 0 && k.inputs[p].pin.get() is None by {}
    }
}

// ---------------------------------------------------------------- The whole table: copies, then
// the body at 12 + b
pub open spec fn unit_ports(u: int, codec: CodecId) -> Seq<FlowPlace> {
    if u < 12 {
        copy_ports(u, codec)
    } else if u < 25 {
        body_ports(u - 12, codec)
    } else if u == 25 {
        seq![pl_token(0, codec)]
    } else {
        Seq::empty()
    }
}

pub open spec fn unit_outs(u: int, codec: CodecId) -> Seq<FlowPlace> {
    if u < 12 {
        copy_outs(u, codec)
    } else if u < 25 {
        body_outs(u - 12, codec)
    } else if u == 25 {
        seq![pl_readback(codec)]
    } else {
        Seq::empty()
    }
}

pub open spec fn unit_node(u: int) -> Option<GraphNodeId> {
    if u < 12 || u >= 25 {
        None
    } else {
        body_node(u - 12)
    }
}

pub open spec fn unit_side_reads(u: int, codec: CodecId) -> Seq<FlowSide> {
    if u < 12 {
        copy_side_reads(u, codec)
    } else if u < 25 {
        body_side_reads(u - 12, codec)
    } else if u == 25 {
        seq![FlowSide { buf: 42, view: block_read(word_of(b_token(0))) }]
    } else {
        seq![FlowSide { buf: 86, view: block_read(word_of(b_readback())) }]
    }
}

pub open spec fn unit_side_writes(u: int, codec: CodecId) -> Seq<FlowSide> {
    if u < 12 {
        copy_side_writes(u, codec)
    } else if u < 25 {
        body_side_writes(u - 12, codec)
    } else if u == 25 {
        seq![FlowSide { buf: 86, view: block_write(word_of(b_readback())) }]
    } else {
        Seq::empty()
    }
}

pub open spec fn unit_split(u: int) -> EventSplit {
    if u < 12 {
        copy_split(u)
    } else if u < 25 {
        body_split(u - 12)
    } else if u == 25 {
        EventSplit::Moved(Seq::empty())
    } else {
        EventSplit::Whole
    }
}

pub open spec fn unit_writes(u: int, b: nat) -> bool {
    if u < 12 {
        copy_writes(u, b)
    } else if u < 25 {
        body_writes(u - 12, b)
    } else {
        u == 25 && b == 86
    }
}

/// A body source moved to the whole plan: the input row, words and position now come from rank
/// `r`'s device copies, the slices stay entry facts, and body units move up by 12.
pub open spec fn shift_src(s: FlowSrc) -> FlowSrc {
    match s {
        FlowSrc::Entry(x) => if x < 2 {
            FlowSrc::Unit(2 + x, 0)
        } else if x < 6 {
            FlowSrc::Entry(x - 2)
        } else if x < 8 {
            FlowSrc::Unit(x, 0)
        } else {
            FlowSrc::Unit(10 + (x - 8), 0)
        },
        FlowSrc::Unit(u2, o) => FlowSrc::Unit(12 + u2, o),
    }
}

pub open spec fn port_src(u: int, p: int) -> FlowSrc {
    if u < 12 {
        copy_src(u)
    } else if u < 25 {
        shift_src(body_port_source(u - 12, p))
    } else {
        FlowSrc::Unit(24, 0)
    }
}

/// The serving plan's stored entry facts: the four slices and the step's three client inputs in its
/// inbox.
pub open spec fn entry_places(codec: CodecId) -> Seq<FlowPlace> {
    seq![
        pl_slice(0, codec),
        pl_slice(1, codec),
        pl_hslice(0, codec),
        pl_hslice(1, codec),
        pl_inbox(0, codec),
        pl_inbox(1, codec),
        pl_inbox(2, codec),
    ]
}

pub open spec fn exit_src(x: int) -> FlowSrc {
    if x < 2 {
        FlowSrc::Unit(16, x)
    } else if x < 4 {
        FlowSrc::Unit(24, x - 2)
    } else {
        FlowSrc::Unit(25, 0)
    }
}

/// The serving plan's table.
#[verifier::opaque]
pub open spec fn serve_flow(codec: CodecId) -> Flow {
    Flow {
        units: Seq::new(
            27,
            |u: int|
                FlowUnit {
                    ports: unit_ports(u, codec),
                    srcs: Seq::new(unit_ports(u, codec).len(), |p: int| port_src(u, p)),
                    outs: unit_outs(u, codec),
                    node: unit_node(u),
                    side_reads: unit_side_reads(u, codec),
                    side_writes: unit_side_writes(u, codec),
                    split: unit_split(u),
                },
        ),
        entry: entry_places(codec),
        int_entry: int_entry_facts(),
        sync: serve_sync(),
        exit: exit_places(codec),
        exit_srcs: Seq::new(5, |x: int| exit_src(x)),
    }
}

pub proof fn lemma_serve_flow_unit(codec: CodecId, u: int)
    requires
        0 <= u < 27,
    ensures
        serve_flow(codec).units.len() == 27,
        serve_flow(codec).units[u].ports == unit_ports(u, codec),
        serve_flow(codec).units[u].srcs == Seq::new(
            unit_ports(u, codec).len(),
            |p: int| port_src(u, p),
        ),
        serve_flow(codec).units[u].outs == unit_outs(u, codec),
        serve_flow(codec).units[u].node == unit_node(u),
        serve_flow(codec).units[u].side_reads == unit_side_reads(u, codec),
        serve_flow(codec).units[u].side_writes == unit_side_writes(u, codec),
        serve_flow(codec).units[u].split == unit_split(u),
{
    reveal(serve_flow);
}

/// Only unit `u`'s split (the pieces `pres_ok` reads).
pub proof fn lemma_serve_flow_split(codec: CodecId, u: int)
    requires
        0 <= u < 27,
    ensures
        serve_flow(codec).units.len() == 27,
        serve_flow(codec).units[u].split == unit_split(u),
        serve_flow(codec).sync == serve_sync(),
{
    reveal(serve_flow);
}

pub proof fn lemma_serve_flow_ends(codec: CodecId)
    ensures
        serve_flow(codec).units.len() == 27,
        serve_flow(codec).entry == entry_places(codec),
        serve_flow(codec).int_entry == int_entry_facts(),
        serve_flow(codec).sync == serve_sync(),
        serve_flow(codec).exit == exit_places(codec),
        serve_flow(codec).exit_srcs == Seq::new(5, |x: int| exit_src(x)),
{
    reveal(serve_flow);
}

// ---------------------------------------------------------------- The table is the plan
/// The plan's first twelve units are the client-input copies.
proof fn lemma_plan_head(codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        serve_plan(codec).units[u] == ingress_units(codec)[u],
{
    reveal(serve_plan);
    reveal(body_units);
    reveal(ingress_units);
    let (a, b) = (ingress_units(codec), body_units(codec));
    assert(a.len() == 12 && b.len() == 15);
    assert((a + b)[u] == a[u]);
}

/// The plan's first twelve bindings: each copy names its client value.
proof fn lemma_copy_bindings(codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        serve_binding(codec, u) == copy_unit_binding(u, codec),
{
    lemma_plan_head(codec, u);
    reveal(ingress_units);
    assert(copy_unit_value(u) == u / 4);
}

/// Copy unit `u`'s contract id: the host's copy of value `v` for rank `r`, or rank `r`'s own.
proof fn lemma_copy_id(codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        copy_unit_value(u) < 3 && copy_unit_rank(u) < 2,
        ingress_units(codec)[u].contract == (if host_place(u) {
            c_inbox(copy_unit_value(u), copy_unit_rank(u))
        } else {
            c_stage(copy_unit_value(u), copy_unit_rank(u))
        }),
{
    reveal(ingress_units);
}

/// Copy unit `u`'s contract and binding.
proof fn lemma_copy_kb(codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        serve_contract(codec, u) == copy_unit_contract(u, codec),
        serve_binding(codec, u) == copy_unit_binding(u, codec),
{
    lemma_copy_bindings(codec, u);
    lemma_plan_head(codec, u);
    lemma_copy_id(codec, u);
    lemma_split_ingress_contracts(codec, copy_unit_value(u), copy_unit_rank(u));
}

/// The copy unit `u` as a table row.
pub open spec fn copy_row(u: int, codec: CodecId) -> FlowUnit {
    FlowUnit {
        ports: copy_ports(u, codec),
        srcs: Seq::new(copy_ports(u, codec).len(), |p: int| copy_src(u)),
        outs: copy_outs(u, codec),
        node: None,
        side_reads: copy_side_reads(u, codec),
        side_writes: copy_side_writes(u, codec),
        split: copy_split(u),
    }
}

/// A copy unit is what the table says: one event that moves its port's buffer to its output's, and
/// may promise the position fact.
proof fn lemma_as_copy(codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        unit_is(copy_unit_contract(u, codec), copy_unit_binding(u, codec), copy_row(u, codec)),
{
    lemma_no_pin();
    let (v, r, k) = (copy_unit_value(u), copy_unit_rank(u), copy_unit_contract(u, codec));
    lemma_copy_bound(item_target(feed_of(v, codec).node));
    assert(BufferId(copy_ports(u, codec)[0].buf) == (if host_place(u) {
        b_inbox(client_of(v))
    } else {
        b_stage(client_of(v), r)
    }));
    assert(BufferId(copy_outs(u, codec)[0].buf) == (if host_place(u) {
        b_stage(client_of(v), r)
    } else {
        b_rank(client_of(v), r)
    }));
    reveal(fact_copy);
    reveal(copy_contract);
    reveal(unit_moved);
    assert(plain_ports(k)) by {
        assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).zero.len()
            == 0 by {}
    }
    assert(copy_outs(u, codec)[0].view == k.outputs[0].view);
}

/// Unit `u` of the serving table is the plan's. One lemma a kind.
proof fn lemma_serve_is_unit(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId, u: int)
    requires
        0 <= u < 27,
    ensures
        unit_is(
            contract_of(d_split(g1, p, z, codec), 1, u),
            plan_unit(d_split(g1, p, z, codec), 1, u).binding,
            serve_flow(codec).units[u],
        ),
{
    if u < 12 {
        lemma_serve_is_copy(g1, p, z, codec, u);
    } else if u < 25 {
        lemma_serve_is_body(g1, p, z, codec, u);
    } else if u == 25 {
        lemma_serve_is_readback(g1, p, z, codec, u);
    } else {
        lemma_serve_is_read(g1, p, z, codec);
    }
}

/// A client-input copy of the table is the plan's.
proof fn lemma_serve_is_copy(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        unit_is(
            contract_of(d_split(g1, p, z, codec), 1, u),
            plan_unit(d_split(g1, p, z, codec), 1, u).binding,
            serve_flow(codec).units[u],
        ),
{
    let d = d_split(g1, p, z, codec);
    lemma_serve_flow_unit(codec, u);
    assert(contract_of(d, 1, u) == serve_contract(codec, u) && plan_unit(d, 1, u).binding
        == serve_binding(codec, u));
    lemma_copy_kb(codec, u);
    lemma_as_copy(codec, u);
    assert(serve_flow(codec).units[u] == copy_row(u, codec)) by {
        assert(serve_flow(codec).units[u].srcs =~= copy_row(u, codec).srcs);
    }
}

/// A body unit of the table is the plan's.
proof fn lemma_serve_is_body(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId, u: int)
    requires
        12 <= u < 25,
    ensures
        unit_is(
            contract_of(d_split(g1, p, z, codec), 1, u),
            plan_unit(d_split(g1, p, z, codec), 1, u).binding,
            serve_flow(codec).units[u],
        ),
{
    let d = d_split(g1, p, z, codec);
    lemma_serve_flow_unit(codec, u);
    assert(contract_of(d, 1, u) == serve_contract(codec, u) && plan_unit(d, 1, u).binding
        == serve_binding(codec, u));
    let b = u - 12;
    if b < 12 {
        lemma_body_unit(codec, b);
    } else {
        lemma_body_sampler(codec);
    }
}

/// The readback of the table is the plan's.
proof fn lemma_serve_is_readback(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        u == 25,
    ensures
        unit_is(
            contract_of(d_split(g1, p, z, codec), 1, u),
            plan_unit(d_split(g1, p, z, codec), 1, u).binding,
            serve_flow(codec).units[u],
        ),
{
    let d = d_split(g1, p, z, codec);
    lemma_serve_flow_unit(codec, u);
    assert(contract_of(d, 1, u) == serve_contract(codec, u) && plan_unit(d, 1, u).binding
        == serve_binding(codec, u));
    lemma_readback_kb(codec);
    lemma_as_readback(codec);
}

/// The host's read of the table is the plan's: one event that reads the token buffer and stores
/// nothing.
proof fn lemma_serve_is_read(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        unit_is(
            contract_of(d_split(g1, p, z, codec), 1, 26),
            plan_unit(d_split(g1, p, z, codec), 1, 26).binding,
            serve_flow(codec).units[26],
        ),
{
    let d = d_split(g1, p, z, codec);
    lemma_serve_flow_unit(codec, 26);
    lemma_serve_plan_read(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, 26) == read_contract(codec) && plan_unit(d, 1, 26).binding
        == read_binding());
    reveal(unit_as);
    assert(plain_ports(read_contract(codec)));
}

/// The plan's last unit is the host's read.
proof fn lemma_serve_plan_read(codec: CodecId)
    ensures
        serve_plan(codec).units[26].contract == c_read(),
        serve_plan(codec).units[26].binding == read_binding(),
{
    reveal(serve_plan);
    reveal(body_units);
    reveal(ingress_units);
    let (a, b) = (ingress_units(codec), body_units(codec));
    assert(a.len() == 12 && b.len() == 15);
    assert((a + b)[26] == b[14]);
}

/// **The table is the serving plan.**
pub proof fn lemma_serve_is(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        flow_is(d_split(g1, p, z, codec), 1, serve_flow(codec)),
{
    let (d, fl) = (d_split(g1, p, z, codec), serve_flow(codec));
    lemma_serve_units(codec);
    lemma_serve_flow_ends(codec);
    lemma_serve_exit(codec);
    assert forall|u: int| 0 <= u < fl.units.len() implies unit_is(
        contract_of(d, 1, u),
        plan_unit(d, 1, u).binding,
        #[trigger] fl.units[u],
    ) by {
        lemma_serve_is_unit(g1, p, z, codec, u);
    }
    lemma_serve_facts(codec);
    reveal(flow_is);
}

/// The serving plan's entry facts, as `serve_plan` lists them.
pub open spec fn serve_entry_lit(codec: CodecId) -> Seq<MemAssert> {
    seq![
        slice_read(0, codec),
        slice_read(1, codec),
        hslice_read(0, codec),
        hslice_read(1, codec),
        inbox_stored(0, codec),
        inbox_stored(1, codec),
        inbox_stored(2, codec),
    ]
}

proof fn lemma_serve_entry_seq(codec: CodecId)
    ensures
        serve_plan(codec).entry == serve_entry_lit(codec),
{
    reveal(serve_plan);
}

/// Entry fact `x` of the serving plan is the table's.
proof fn lemma_serve_entry_fact(codec: CodecId, x: int)
    requires
        0 <= x < 7,
    ensures
        serve_plan(codec).entry.len() == 7,
        serve_plan(codec).entry[x] == stored(entry_places(codec)[x]),
{
    lemma_serve_entry_seq(codec);
}

/// Exit fact `x` of the serving plan is the table's.
proof fn lemma_serve_exit_fact(codec: CodecId, x: int)
    requires
        0 <= x < 5,
    ensures
        serve_plan(codec).exit.len() == 5,
        serve_plan(codec).exit[x] == stored(exit_places(codec)[x]),
{
    reveal(serve_plan);
}

/// The serving plan's entry and exit facts are the table's.
proof fn lemma_serve_facts(codec: CodecId)
    ensures
        serve_plan(codec).entry.len() == 7,
        serve_plan(codec).exit.len() == 5,
        forall|x: int|
            0 <= x < 7 ==> serve_plan(codec).entry[x] == stored(#[trigger] entry_places(codec)[x]),
        forall|x: int|
            0 <= x < 5 ==> serve_plan(codec).exit[x] == stored(#[trigger] exit_places(codec)[x]),
{
    lemma_serve_entry_fact(codec, 0);
    lemma_serve_exit_fact(codec, 0);
    assert forall|x: int| 0 <= x < 7 implies serve_plan(codec).entry[x] == stored(
        #[trigger] entry_places(codec)[x],
    ) by {
        lemma_serve_entry_fact(codec, x);
    }
    assert forall|x: int| 0 <= x < 5 implies serve_plan(codec).exit[x] == stored(
        #[trigger] exit_places(codec)[x],
    ) by {
        lemma_serve_exit_fact(codec, x);
    }
}

} // verus!
