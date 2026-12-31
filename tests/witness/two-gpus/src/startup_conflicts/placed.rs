//! Every unit's reads, writes and integer facts stand in the bytes of the table, on both GPUs.
#[cfg(verus_keep_ghost)]
use crate::flow::{flow_is, flow_ok, lemma_is_rank_events, port_ok, regions_ok, src_ok, unit_as};
#[cfg(verus_keep_ghost)]
use super::{
    event_of, lemma_split_plans, lemma_split_unit_events, lemma_table_frame, placed, seen_ports,
    touch_buf, touch_bytes_of, write_bytes_of, writes_buf,
};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::{*, View};
use crate::buffers::*;
use crate::deploy::*;
use crate::flow::{Flow, FlowSrc};
use crate::full::*;
use crate::ingress_copy::*;
use crate::places::*;
use crate::startup_frames::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Part B: placement from the
// pinned frames
/// The load table's ports and outputs of unit `u` name buffers my table lists for its one event.
pub(super) proof fn lemma_load_in_table(codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        plan_flow(0, codec).units.len() == 8,
        forall|p: int|
            0 <= p < plan_flow(0, codec).units[u].ports.len() ==> touch_buf(
                0,
                u,
                0,
                #[trigger] plan_flow(0, codec).units[u].ports[p].buf,
            ),
        forall|o: int|
            0 <= o < plan_flow(0, codec).units[u].outs.len() ==> writes_buf(
                0,
                u,
                0,
                #[trigger] plan_flow(0, codec).units[u].outs[o].buf,
            ),
        forall|x: int|
            0 <= x < plan_flow(0, codec).units[u].side_reads.len() ==> touch_buf(
                0,
                u,
                0,
                #[trigger] plan_flow(0, codec).units[u].side_reads[x].buf,
            ),
        forall|x: int|
            0 <= x < plan_flow(0, codec).units[u].side_writes.len() ==> writes_buf(
                0,
                u,
                0,
                #[trigger] plan_flow(0, codec).units[u].side_writes[x].buf,
            ),
{
    lemma_load_flow_unit(codec, u);
    lemma_load_lane(u);
}

/// `lemma_serve_in_table` for the norms, the parts and the all-reduce.
pub(super) proof fn lemma_serve_in_table_lo(codec: CodecId, u: int)
    requires
        12 <= u < 17,
    ensures
        forall|p: int|
            0 <= p < unit_ports(u, codec).len() ==> touch_buf(
                1,
                u,
                0,
                #[trigger] unit_ports(u, codec)[p].buf,
            ),
        forall|o: int|
            0 <= o < unit_outs(u, codec).len() ==> writes_buf(
                1,
                u,
                0,
                #[trigger] unit_outs(u, codec)[o].buf,
            ),
        forall|x: int|
            0 <= x < unit_side_reads(u, codec).len() ==> touch_buf(
                1,
                u,
                0,
                #[trigger] unit_side_reads(u, codec)[x].buf,
            ),
        forall|x: int|
            0 <= x < unit_side_writes(u, codec).len() ==> writes_buf(
                1,
                u,
                0,
                #[trigger] unit_side_writes(u, codec)[x].buf,
            ),
{
    if u < 17 {
    } else if u < 21 {
    } else {
    }
}

/// `lemma_serve_in_table` for the head: final norms, shares, gather and permutes.
pub(super) proof fn lemma_serve_in_table_hi(codec: CodecId, u: int)
    requires
        17 <= u < 24,
    ensures
        forall|p: int|
            0 <= p < unit_ports(u, codec).len() ==> touch_buf(
                1,
                u,
                0,
                #[trigger] unit_ports(u, codec)[p].buf,
            ),
        forall|o: int|
            0 <= o < unit_outs(u, codec).len() ==> writes_buf(
                1,
                u,
                0,
                #[trigger] unit_outs(u, codec)[o].buf,
            ),
        forall|x: int|
            0 <= x < unit_side_reads(u, codec).len() ==> touch_buf(
                1,
                u,
                0,
                #[trigger] unit_side_reads(u, codec)[x].buf,
            ),
        forall|x: int|
            0 <= x < unit_side_writes(u, codec).len() ==> writes_buf(
                1,
                u,
                0,
                #[trigger] unit_side_writes(u, codec)[x].buf,
            ),
{
    if u < 17 {
    } else if u < 21 {
    } else {
    }
}

/// The serving table's one-event unit `u`: its ports' and outputs' buffers are my table's.
pub(super) proof fn lemma_serve_in_table(codec: CodecId, u: int)
    requires
        12 <= u < 24,
    ensures
        forall|p: int|
            0 <= p < unit_ports(u, codec).len() ==> touch_buf(
                1,
                u,
                0,
                #[trigger] unit_ports(u, codec)[p].buf,
            ),
        forall|o: int|
            0 <= o < unit_outs(u, codec).len() ==> writes_buf(
                1,
                u,
                0,
                #[trigger] unit_outs(u, codec)[o].buf,
            ),
        forall|x: int|
            0 <= x < unit_side_reads(u, codec).len() ==> touch_buf(
                1,
                u,
                0,
                #[trigger] unit_side_reads(u, codec)[x].buf,
            ),
        forall|x: int|
            0 <= x < unit_side_writes(u, codec).len() ==> writes_buf(
                1,
                u,
                0,
                #[trigger] unit_side_writes(u, codec)[x].buf,
            ),
{
    if u < 17 {
        lemma_serve_in_table_lo(codec, u);
    } else {
        lemma_serve_in_table_hi(codec, u);
    }
}

/// The copies' ports and outputs are in my table.
pub(super) proof fn lemma_copy_in_table(codec: CodecId, u: int)
    requires
        0 <= u < 12,
    ensures
        forall|p: int|
            0 <= p < unit_ports(u, codec).len() ==> touch_buf(
                1,
                u,
                0,
                #[trigger] unit_ports(u, codec)[p].buf,
            ),
        forall|o: int|
            0 <= o < unit_outs(u, codec).len() ==> writes_buf(
                1,
                u,
                0,
                #[trigger] unit_outs(u, codec)[o].buf,
            ),
        forall|x: int|
            0 <= x < unit_side_reads(u, codec).len() ==> touch_buf(
                1,
                u,
                0,
                #[trigger] unit_side_reads(u, codec)[x].buf,
            ),
        forall|x: int|
            0 <= x < unit_side_writes(u, codec).len() ==> writes_buf(
                1,
                u,
                0,
                #[trigger] unit_side_writes(u, codec)[x].buf,
            ),
{
    if host_place(u) {
    } else {
    }
}

/// The sampler's launch on rank `j`: its rank's ports and output are in my table for event `j`.
pub(super) proof fn lemma_sampler_in_table(codec: CodecId, j: int)
    requires
        0 <= j < 2,
    ensures
        forall|i: int|
            0 <= i < 3 ==> touch_buf(1, 24, j, #[trigger] unit_ports(24, codec)[j * 3 + i].buf),
        writes_buf(1, 24, j, unit_outs(24, codec)[j].buf),
        touch_buf(1, 24, j, unit_outs(24, codec)[j].buf),
{
    assert forall|i: int| 0 <= i < 3 implies touch_buf(
        1,
        24,
        j,
        #[trigger] unit_ports(24, codec)[j * 3 + i].buf,
    ) by {
        if j == 0 {
        } else {
            assert(j * 3 + i == 3 + i);
        }
    }
}

/// The flow table's ports and outputs of one-event unit `u` name buffers my table lists for it
/// (touched, written).
pub(super) proof fn lemma_flow_in_table(codec: CodecId, q: nat, u: int)
    requires
        q < 2,
        q == 0 ==> 0 <= u < 8,
        q == 1 ==> 0 <= u < 27 && u != 24,
    ensures
        plan_flow(q, codec).units.len() == (if q == 0 {
            8int
        } else {
            27int
        }),
        forall|p: int|
            0 <= p < plan_flow(q, codec).units[u].ports.len() ==> touch_buf(
                q,
                u,
                0,
                #[trigger] plan_flow(q, codec).units[u].ports[p].buf,
            ),
        forall|o: int|
            0 <= o < plan_flow(q, codec).units[u].outs.len() ==> writes_buf(
                q,
                u,
                0,
                #[trigger] plan_flow(q, codec).units[u].outs[o].buf,
            ),
        forall|x: int|
            0 <= x < plan_flow(q, codec).units[u].side_reads.len() ==> touch_buf(
                q,
                u,
                0,
                #[trigger] plan_flow(q, codec).units[u].side_reads[x].buf,
            ),
        forall|x: int|
            0 <= x < plan_flow(q, codec).units[u].side_writes.len() ==> writes_buf(
                q,
                u,
                0,
                #[trigger] plan_flow(q, codec).units[u].side_writes[x].buf,
            ),
{
    if q == 0 {
        lemma_load_in_table(codec, u);
    } else {
        lemma_serve_flow_unit(codec, u);
        if u < 12 {
            lemma_copy_in_table(codec, u);
        } else if u < 24 {
            lemma_serve_in_table(codec, u);
        }
    }
}

/// A port of a table that passes the static check reads a place the regions hold.
pub(super) proof fn lemma_port_placed(
    args: Args,
    fl: Flow,
    rg: crate::flow::Regions,
    u: int,
    p: int,
)
    requires
        flow_ok(fl),
        regions_ok(args, fl, rg),
        0 <= u < fl.units.len(),
        0 <= p < fl.units[u].ports.len(),
    ensures
        view_inside(args, fl.units[u].ports[p].view, rg(fl.units[u].ports[p].buf)),
{
    reveal(flow_ok);
    reveal(regions_ok);
    assert(port_ok(fl, u, p));
    let s = fl.units[u].srcs[p];
    assert(src_ok(fl, s, fl.units[u].ports[p], u));
    match s {
        FlowSrc::Entry(x) => {
            assert(crate::flow::placed(args, rg, fl.entry[x]));
        },
        FlowSrc::Unit(u2, o) => {
            assert(crate::flow::placed(args, rg, fl.units[u2].outs[o]));
        },
    }
}

/// Unit `u`'s event views are its table's ports and outputs, then its side views.
pub(super) proof fn lemma_unit_views(d: Deployment, q: nat, fl: Flow, u: int)
    requires
        flow_is(d, q, fl),
        0 <= u < fl.units.len(),
        fl.units[u].split is Whole || fl.units[u].split is Moved,
    ensures
        d.plans[q as int].units.len() == fl.units.len(),
        contract_of(d, q, u).events.len() == 1,
        contract_of(d, q, u).events[0].reads.len() == seen_ports(fl.units[u]).0
            + fl.units[u].side_reads.len(),
        forall|p: int|
            0 <= p < seen_ports(fl.units[u]).0 ==> contract_of(d, q, u).events[0].reads[p] == (
            #[trigger] fl.units[u].ports[p]).view,
        forall|x: int|
            0 <= x < fl.units[u].side_reads.len() ==> contract_of(
                d,
                q,
                u,
            ).events[0].reads[seen_ports(fl.units[u]).0 + x] == (
            #[trigger] fl.units[u].side_reads[x]).view,
        contract_of(d, q, u).events[0].writes.len() == seen_ports(fl.units[u]).1
            + fl.units[u].side_writes.len(),
        forall|o: int|
            0 <= o < seen_ports(fl.units[u]).1 ==> contract_of(d, q, u).events[0].writes[o] == (
            #[trigger] fl.units[u].outs[o]).view,
        forall|x: int|
            0 <= x < fl.units[u].side_writes.len() ==> contract_of(
                d,
                q,
                u,
            ).events[0].writes[seen_ports(fl.units[u]).1 + x] == (
            #[trigger] fl.units[u].side_writes[x]).view,
{
    reveal(flow_is);
    let f = fl.units[u];
    assert(crate::flow::unit_is(contract_of(d, q, u), plan_unit(d, q, u).binding, f));
    reveal(unit_as);
    reveal(crate::flow::unit_moved);
}

/// A view in buffer `k`'s region lies in the bytes my table lists for unit `u` when `k` is touched
/// (written) by it.
pub(super) proof fn lemma_region_to_table(
    sr: SplitRun,
    q: nat,
    u: int,
    j: int,
    args: Args,
    v: View,
    k: nat,
)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, q, args),
        touch_buf(q, u, j, k),
        view_inside(args, v, frame_region(sr.z, q, args)(k)),
    ensures
        view_inside(
            args,
            v,
            touch_bytes_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j, args),
        ),
        writes_buf(q, u, j, k) ==> view_inside(
            args,
            v,
            write_bytes_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j, args),
        ),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    let d = d_split(g1, p, z, codec);
    lemma_split_plans(g1, p, z, codec);
    lemma_table_frame(z, codec, q, u, j, k);
    lemma_load_frame(z);
    lemma_serve_frame(z);
    assert(plan_buffer(q, k));
    lemma_region_bytes(g1, p, z, codec, q, args, k);
    assert(d.plans[q as int].frame == plan_frame(q, z));
    let r = buffer_bytes(args, d.plans[q as int].frame, BufferId(k));
    reveal(view_inside);
    assert(r.subset_of(touch_bytes_of(d, q, u, j, args)));
    if writes_buf(q, u, j, k) {
        assert(r.subset_of(write_bytes_of(d, q, u, j, args)));
    }
}

/// Buffer `k`'s region lies in my table's bytes for an event that touches it.
pub(super) proof fn lemma_region_set_to_table(
    sr: SplitRun,
    q: nat,
    u: int,
    j: int,
    args: Args,
    k: nat,
)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, q, args),
        touch_buf(q, u, j, k),
    ensures
        frame_region(sr.z, q, args)(k).subset_of(
            touch_bytes_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j, args),
        ),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    let d = d_split(g1, p, z, codec);
    lemma_split_plans(g1, p, z, codec);
    lemma_table_frame(z, codec, q, u, j, k);
    lemma_load_frame(z);
    lemma_serve_frame(z);
    assert(plan_buffer(q, k));
    lemma_region_bytes(g1, p, z, codec, q, args, k);
    assert(d.plans[q as int].frame == plan_frame(q, z));
}

/// The sampler's event `j` reads one integer fact, position `j`'s.
pub(super) proof fn lemma_sampler_int_pre(c: crate::sampler::SampleCodecs, j: int)
    requires
        0 <= j < 2,
    ensures
        crate::sampler::sampler_contract(c).events[j].int_pre == seq![
            crate::sampler::pos_fact(j as nat),
        ],
{
    crate::sampler::lemma_sampler_contract(c);
    if j == 0 {
        assert(crate::sampler::sampler_contract(c).events[0] == crate::sampler::sampler_event(
            0,
            c,
        ));
    } else {
        assert(crate::sampler::sampler_contract(c).events[1] == crate::sampler::sampler_event(
            1,
            c,
        ));
    }
}

/// The sampler's event `j` asks one fact, of rank `j`'s position table, which it reads.
pub(super) proof fn lemma_sampler_event_pre(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    j: int,
)
    requires
        0 <= j < 2,
    ensures
        event_of(d_split(g1, p, z, codec), 1, 24, j).int_pre == seq![
            crate::sampler::pos_fact(j as nat),
        ],
        touch_buf(1, 24, j, (46 + j) as nat),
{
    let d = d_split(g1, p, z, codec);
    let c = crate::sampler::sample_codecs(codec);
    lemma_body_kb_hi(codec, 12);
    lemma_sampler_int_pre(c, j);
    assert(contract_of(d, 1, 24) == serve_contract(codec, 24));
}

/// The sampler's launch on rank `j` assumes its rank's position fact, which reads only that rank's
/// position table.
pub(super) proof fn lemma_sampler_pres_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    j: int,
    args: Args,
)
    requires
        fits(g1, p, z, codec, 1, args),
        0 <= j < 2,
    ensures
        forall|f: int, m: Mem|
            0 <= f < event_of(d_split(g1, p, z, codec), 1, 24, j).int_pre.len()
                ==> #[trigger] footprint(
                m,
                args,
                event_of(d_split(g1, p, z, codec), 1, 24, j).int_pre[f],
            ).subset_of(touch_bytes_of(d_split(g1, p, z, codec), 1, 24, j, args)),
{
    let d = d_split(g1, p, z, codec);
    let k = (46 + j) as nat;
    lemma_sampler_event_pre(g1, p, z, codec, j);
    lemma_long_fact_inside(g1, p, z, codec, args, k);
    lemma_long_fact(j as nat);
    lemma_region_set_to_table(SplitRun { reference_graph: g1, p, z, codec }, 1, 24, j, args, k);
    assert forall|f: int, m: Mem|
        0 <= f < event_of(d, 1, 24, j).int_pre.len() implies #[trigger] footprint(
        m,
        args,
        event_of(d, 1, 24, j).int_pre[f],
    ).subset_of(touch_bytes_of(d, 1, 24, j, args)) by {
        assert(f == 0);
        assert(footprint(m, args, crate::sampler::pos_fact(j as nat)).subset_of(
            frame_region(z, 1, args)(k),
        ));
    }
}

/// The integer facts event `(u, j)` assumes read only bytes my table lists for it.
pub(super) proof fn lemma_pres_placed(sr: SplitRun, q: nat, u: int, j: int, args: Args)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, q, args),
        0 <= u < d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[q as int].units.len(),
        0 <= j < contract_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u).events.len(),
    ensures
        forall|f: int, m: Mem|
            0 <= f < event_of(
                d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
                q,
                u,
                j,
            ).int_pre.len() ==> #[trigger] footprint(
                m,
                args,
                event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j).int_pre[f],
            ).subset_of(
                touch_bytes_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j, args),
            ),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    lemma_split_unit_events(g1, p, z, codec, q, u);
    if q == 1 && u == 24 {
        lemma_sampler_pres_placed(g1, p, z, codec, j, args);
    } else {
        assert(j == 0);
    }
}

/// The integer facts event `(u, j)` promises after it read only bytes my table lists for it: each
/// rank's position copy's fact reads only the buffer it writes.
pub(super) proof fn lemma_posts_placed(sr: SplitRun, q: nat, u: int, j: int, args: Args)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, q, args),
        0 <= u < d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[q as int].units.len(),
        0 <= j < contract_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u).events.len(),
    ensures
        forall|g: int, m: Mem|
            0 <= g < event_of(
                d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
                q,
                u,
                j,
            ).int_post.len() ==> #[trigger] footprint(
                m,
                args,
                event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j).int_post[g],
            ).subset_of(
                touch_bytes_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j, args),
            ),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    let d = d_split(g1, p, z, codec);
    lemma_split_unit_events(g1, p, z, codec, q, u);
    if q == 1 && (u == 10 || u == 11) {
        let k = (36 + u) as nat;
        assert(j == 0);
        assert(event_of(d, q, u, j).int_post == seq![long_fact(BufferId(k))]);
        lemma_long_fact_inside(g1, p, z, codec, args, k);
        assert(touch_buf(1, u, 0, k));
        lemma_region_set_to_table(SplitRun { reference_graph: g1, p, z, codec }, 1, u, 0, args, k);
        assert forall|g: int, m: Mem|
            0 <= g < event_of(d, q, u, j).int_post.len() implies #[trigger] footprint(
            m,
            args,
            event_of(d, q, u, j).int_post[g],
        ).subset_of(touch_bytes_of(d, q, u, j, args)) by {
            assert(g == 0);
            assert(footprint(m, args, long_fact(BufferId(k))).subset_of(
                frame_region(z, 1, args)(k),
            ));
        }
    } else {
        assert(event_of(d, q, u, j).int_post.len() == 0);
    }
}

/// Every unit but the sampler is one event: its table row is `Whole` or `Moved`.
pub(super) proof fn lemma_one_event_split(codec: CodecId, q: nat, u: int)
    requires
        q < 2,
        q == 0 ==> 0 <= u < 8,
        q == 1 ==> 0 <= u < 27 && u != 24,
    ensures
        plan_flow(q, codec).units[u].split is Whole || plan_flow(q, codec).units[u].split is Moved,
{
    if q == 0 {
        lemma_load_flow_unit(codec, u);
    } else {
        lemma_serve_flow_unit(codec, u);
    }
}

/// **Part B, one unit**: every view of one-event unit `u` lies in my table's bytes for it, for
/// arguments that fit the frame.
pub(super) proof fn lemma_unit_placed_frames(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    u: int,
    args: Args,
)
    requires
        fits(g1, p, z, codec, q, args),
        q == 0 ==> 0 <= u < 8,
        q == 1 ==> 0 <= u < 27 && u != 24,
    ensures
        forall|o: int|
            0 <= o < event_of(d_split(g1, p, z, codec), q, u, 0).reads.len() ==> view_inside(
                args,
                #[trigger] event_of(d_split(g1, p, z, codec), q, u, 0).reads[o],
                touch_bytes_of(d_split(g1, p, z, codec), q, u, 0, args),
            ),
        forall|o: int|
            0 <= o < event_of(d_split(g1, p, z, codec), q, u, 0).writes.len() ==> view_inside(
                args,
                #[trigger] event_of(d_split(g1, p, z, codec), q, u, 0).writes[o],
                write_bytes_of(d_split(g1, p, z, codec), q, u, 0, args),
            ),
{
    let d = d_split(g1, p, z, codec);
    let fl = plan_flow(q, codec);
    let rg = frame_region(z, q, args);
    if q == 0 {
        lemma_load_is(g1, p, z, codec);
        lemma_load_flow(codec);
    } else {
        lemma_serve_is(g1, p, z, codec);
        lemma_serve_flow(codec);
    }
    lemma_flow_in_table(codec, q, u);
    lemma_frame_regions(g1, p, z, codec, q, args);
    lemma_one_event_split(codec, q, u);
    lemma_unit_views(d, q, fl, u);
    assert forall|o: int| 0 <= o < event_of(d, q, u, 0).reads.len() implies view_inside(
        args,
        #[trigger] event_of(d, q, u, 0).reads[o],
        touch_bytes_of(d, q, u, 0, args),
    ) by {
        let np = seen_ports(fl.units[u]).0;
        if o < np {
            let pl = fl.units[u].ports[o];
            lemma_port_placed(args, fl, rg, u, o);
            lemma_region_to_table(
                SplitRun { reference_graph: g1, p, z, codec },
                q,
                u,
                0,
                args,
                pl.view,
                pl.buf,
            );
        } else {
            let sd = fl.units[u].side_reads[o - np];
            assert(event_of(d, q, u, 0).reads[np + (o - np)] == sd.view);
            assert(view_inside(args, sd.view, rg(sd.buf))) by {
                reveal(regions_ok);
            }
            lemma_region_to_table(
                SplitRun { reference_graph: g1, p, z, codec },
                q,
                u,
                0,
                args,
                sd.view,
                sd.buf,
            );
        }
    }
    assert forall|o: int| 0 <= o < event_of(d, q, u, 0).writes.len() implies view_inside(
        args,
        #[trigger] event_of(d, q, u, 0).writes[o],
        write_bytes_of(d, q, u, 0, args),
    ) by {
        let no = seen_ports(fl.units[u]).1;
        reveal(regions_ok);
        if o < no {
            let pl = fl.units[u].outs[o];
            assert(crate::flow::placed(args, rg, pl));
            assert(touch_buf(q, u, 0, pl.buf));
            lemma_region_to_table(
                SplitRun { reference_graph: g1, p, z, codec },
                q,
                u,
                0,
                args,
                pl.view,
                pl.buf,
            );
        } else {
            let sd = fl.units[u].side_writes[o - no];
            assert(event_of(d, q, u, 0).writes[no + (o - no)] == sd.view);
            assert(view_inside(args, sd.view, rg(sd.buf)));
            assert(touch_buf(q, u, 0, sd.buf));
            lemma_region_to_table(
                SplitRun { reference_graph: g1, p, z, codec },
                q,
                u,
                0,
                args,
                sd.view,
                sd.buf,
            );
        }
    }
}

/// **Part B, the sampler**: its launch on rank `j` reads and writes only rank `j`'s tables, in my
/// table's bytes for it.
pub(super) proof fn lemma_sampler_placed_frames(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    j: int,
    args: Args,
)
    requires
        fits(g1, p, z, codec, 1, args),
        0 <= j < 2,
    ensures
        forall|o: int|
            0 <= o < event_of(d_split(g1, p, z, codec), 1, 24, j).reads.len() ==> view_inside(
                args,
                #[trigger] event_of(d_split(g1, p, z, codec), 1, 24, j).reads[o],
                touch_bytes_of(d_split(g1, p, z, codec), 1, 24, j, args),
            ),
        forall|o: int|
            0 <= o < event_of(d_split(g1, p, z, codec), 1, 24, j).writes.len() ==> view_inside(
                args,
                #[trigger] event_of(d_split(g1, p, z, codec), 1, 24, j).writes[o],
                write_bytes_of(d_split(g1, p, z, codec), 1, 24, j, args),
            ),
{
    let d = d_split(g1, p, z, codec);
    let fl = plan_flow(1, codec);
    let rg = frame_region(z, 1, args);
    lemma_serve_is(g1, p, z, codec);
    lemma_serve_flow(codec);
    lemma_serve_flow_unit(codec, 24);
    lemma_frame_regions(g1, p, z, codec, 1, args);
    lemma_is_rank_events(d, 1, fl, 24, 3, sampler_pres());
    lemma_sampler_in_table(codec, j);
    assert forall|o: int| 0 <= o < event_of(d, 1, 24, j).reads.len() implies view_inside(
        args,
        #[trigger] event_of(d, 1, 24, j).reads[o],
        touch_bytes_of(d, 1, 24, j, args),
    ) by {
        let pl = fl.units[24].ports[j * 3 + o];
        assert(0 <= j * 3 + o < 6);
        lemma_port_placed(args, fl, rg, 24, j * 3 + o);
        lemma_region_to_table(
            SplitRun { reference_graph: g1, p, z, codec },
            1,
            24,
            j,
            args,
            pl.view,
            pl.buf,
        );
    }
    assert forall|o: int| 0 <= o < event_of(d, 1, 24, j).writes.len() implies view_inside(
        args,
        #[trigger] event_of(d, 1, 24, j).writes[o],
        write_bytes_of(d, 1, 24, j, args),
    ) by {
        reveal(regions_ok);
        assert(o == 0);
        let pl = fl.units[24].outs[j];
        assert(crate::flow::placed(args, rg, pl));
        lemma_region_to_table(
            SplitRun { reference_graph: g1, p, z, codec },
            1,
            24,
            j,
            args,
            pl.view,
            pl.buf,
        );
    }
}

/// One event's views lie in my table's bytes for it.
pub(super) proof fn lemma_event_placed(sr: SplitRun, q: nat, u: int, j: int, args: Args)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, q, args),
        q < 2,
        0 <= u < d_split(sr.reference_graph, sr.p, sr.z, sr.codec).plans[q as int].units.len(),
        0 <= j < contract_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u).events.len(),
    ensures
        forall|o: int|
            0 <= o < event_of(
                d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
                q,
                u,
                j,
            ).reads.len() ==> view_inside(
                args,
                #[trigger] event_of(
                    d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
                    q,
                    u,
                    j,
                ).reads[o],
                touch_bytes_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j, args),
            ),
        forall|o: int|
            0 <= o < event_of(
                d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
                q,
                u,
                j,
            ).writes.len() ==> view_inside(
                args,
                #[trigger] event_of(
                    d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
                    q,
                    u,
                    j,
                ).writes[o],
                write_bytes_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j, args),
            ),
        forall|f: int, m: Mem|
            0 <= f < event_of(
                d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
                q,
                u,
                j,
            ).int_pre.len() ==> #[trigger] footprint(
                m,
                args,
                event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j).int_pre[f],
            ).subset_of(
                touch_bytes_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j, args),
            ),
        forall|g: int, m: Mem|
            0 <= g < event_of(
                d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
                q,
                u,
                j,
            ).int_post.len() ==> #[trigger] footprint(
                m,
                args,
                event_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j).int_post[g],
            ).subset_of(
                touch_bytes_of(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j, args),
            ),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    lemma_split_plans(g1, p, z, codec);
    lemma_split_unit_events(g1, p, z, codec, q, u);
    lemma_pres_placed(SplitRun { reference_graph: g1, p, z, codec }, q, u, j, args);
    lemma_posts_placed(SplitRun { reference_graph: g1, p, z, codec }, q, u, j, args);
    if q == 1 && u == 24 {
        lemma_sampler_placed_frames(g1, p, z, codec, j, args);
    } else {
        assert(j == 0);
        lemma_unit_placed_frames(g1, p, z, codec, q, u, args);
    }
}

/// **Part B**: for arguments that fit a plan's pinned frame, every view of every event lies in my
/// table's bytes.
pub(crate) proof fn lemma_split_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    args: Args,
)
    requires
        fits(g1, p, z, codec, q, args),
        q < 2,
    ensures
        placed(d_split(g1, p, z, codec), q, args),
{
    let d = d_split(g1, p, z, codec);
    assert forall|u: int, j: int, o: int|
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len() && 0
            <= o < event_of(d, q, u, j).reads.len() implies view_inside(
        args,
        #[trigger] event_of(d, q, u, j).reads[o],
        touch_bytes_of(d, q, u, j, args),
    ) by {
        lemma_event_placed(SplitRun { reference_graph: g1, p, z, codec }, q, u, j, args);
    }
    assert forall|u: int, j: int, o: int|
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len() && 0
            <= o < event_of(d, q, u, j).writes.len() implies view_inside(
        args,
        #[trigger] event_of(d, q, u, j).writes[o],
        write_bytes_of(d, q, u, j, args),
    ) by {
        lemma_event_placed(SplitRun { reference_graph: g1, p, z, codec }, q, u, j, args);
    }
    assert forall|u: int, j: int, f: int, m: Mem|
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len() && 0
            <= f < event_of(d, q, u, j).int_pre.len() implies #[trigger] footprint(
        m,
        args,
        event_of(d, q, u, j).int_pre[f],
    ).subset_of(touch_bytes_of(d, q, u, j, args)) by {
        lemma_event_placed(SplitRun { reference_graph: g1, p, z, codec }, q, u, j, args);
    }
    assert forall|u: int, j: int, g: int, m: Mem|
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len() && 0
            <= g < event_of(d, q, u, j).int_post.len() implies #[trigger] footprint(
        m,
        args,
        event_of(d, q, u, j).int_post[g],
    ).subset_of(touch_bytes_of(d, q, u, j, args)) by {
        lemma_event_placed(SplitRun { reference_graph: g1, p, z, codec }, q, u, j, args);
    }
}

} // verus!
