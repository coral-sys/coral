//! The load plan as a table (`flow::Flow`): the host's weights cut and copied to each rank.
//! `lemma_load_is` ties it to the plan and `lemma_load_flow` passes its static check.
use crate::deploy::*;
use crate::places::*;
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

/// The host's weights, and the four slices as the uploads write them.
pub open spec fn pl_host(codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 26, view: tile_view(t_host(), codec), target: load_target(n_w()) }
}

pub open spec fn pl_hhost(codec: CodecId) -> FlowPlace {
    FlowPlace { buf: 32, view: tile_view(t_hhost(), codec), target: load_target(n_hw()) }
}

pub open spec fn pl_up(u: int, codec: CodecId) -> FlowPlace {
    if u < 2 {
        FlowPlace {
            buf: (24 + u) as nat,
            view: tile_view(t_upload(u as nat), codec),
            target: load_target(n_slice(u as nat)),
        }
    } else {
        FlowPlace {
            buf: (28 + u) as nat,
            view: tile_view(t_hupload((u - 2) as nat), codec),
            target: load_target(n_hslice((u - 2) as nat)),
        }
    }
}

pub open spec fn pl_from(u: int, codec: CodecId) -> FlowPlace {
    if u < 2 {
        pl_host(codec)
    } else {
        pl_hhost(codec)
    }
}

pub open spec fn up_node(u: int) -> GraphNodeId {
    if u < 2 {
        n_slice(u as nat)
    } else {
        n_hslice((u - 2) as nat)
    }
}

/// Slice `u` of the load plan: the body weight's two (0, 1), then the head weight's (2, 3).
pub open spec fn up_shard(u: int) -> Shard {
    if u < 2 {
        w_shard(u as nat)
    } else {
        hw_shard((u - 2) as nat)
    }
}

/// The buffers of shard `n`: its weight's, its slot, and the slice's on the GPU.
pub proof fn lemma_shard_buffers(n: int)
    requires
        0 <= n < 4,
    ensures
        up_shard(n).src.buffer == BufferId(
            if n < 2 {
                26
            } else {
                32
            },
        ),
        up_shard(n).cut.buffer == BufferId((70 + n) as nat),
        up_shard(n).dst.buffer == BufferId(
            (if n < 2 {
                24 + n
            } else {
                28 + n
            }) as nat,
        ),
{
}

/// The number of the slice that load unit `u` moves.
pub proof fn lemma_load_lane(u: int)
    requires
        0 <= u < 8,
    ensures
        0 <= lane(u) < 4,
        lane(u) < 2 <==> u < 4,
        host_place(u) ==> u == lane(u) + (if u < 4 {
            0int
        } else {
            2
        }),
        !host_place(u) ==> u == lane(u) + (if u < 4 {
            2int
        } else {
            4
        }),
{
}

/// Slice `u` as the host cuts it, in its host buffer.
pub open spec fn pl_cut(u: int, codec: CodecId) -> FlowPlace {
    FlowPlace {
        buf: (70 + u) as nat,
        view: tile_view(up_shard(u).cut, codec),
        target: load_target(up_node(u)),
    }
}

/// Unit `u` of the load plan: the host's cut of slice `lane(u)`, or that slice's copy to its rank.
pub open spec fn load_ports(u: int, codec: CodecId) -> Seq<FlowPlace> {
    if host_place(u) {
        seq![pl_from(lane(u), codec)]
    } else {
        seq![pl_cut(lane(u), codec)]
    }
}

pub open spec fn load_src(u: int) -> FlowSrc {
    if host_place(u) {
        FlowSrc::Entry(
            if u < 4 {
                0int
            } else {
                1int
            },
        )
    } else {
        FlowSrc::Unit(u - 2, 0)
    }
}

pub open spec fn load_outs(u: int, codec: CodecId) -> Seq<FlowPlace> {
    if host_place(u) {
        seq![pl_cut(lane(u), codec)]
    } else {
        seq![pl_up(lane(u), codec)]
    }
}

/// The bytes of slice `u` in buffer `b`.
pub open spec fn up_block(u: int, b: nat) -> Block {
    whole_of(BufferId(b), up_shard(u).bytes)
}

/// What copy `u` reads beside its port: its cut's buffer, whole.
pub open spec fn load_side_reads(u: int, codec: CodecId) -> Seq<FlowSide> {
    if host_place(u) {
        seq![]
    } else {
        seq![
            FlowSide {
                buf: pl_cut(lane(u), codec).buf,
                view: block_read(up_block(lane(u), pl_cut(lane(u), codec).buf)),
            },
        ]
    }
}

/// What copy `u` writes beside its output: its slice's buffer, whole.
pub open spec fn load_side_writes(u: int, codec: CodecId) -> Seq<FlowSide> {
    if host_place(u) {
        seq![]
    } else {
        seq![
            FlowSide {
                buf: pl_up(lane(u), codec).buf,
                view: block_write(up_block(lane(u), pl_up(lane(u), codec).buf)),
            },
        ]
    }
}

pub open spec fn load_split(u: int) -> EventSplit {
    if host_place(u) {
        EventSplit::Whole
    } else {
        EventSplit::Moved(seq![])
    }
}

pub open spec fn load_node(u: int) -> Option<GraphNodeId> {
    if host_place(u) {
        Some(up_node(lane(u)))
    } else {
        None
    }
}

/// The load plan's table: two cuts on the host and their two copies, for each weight.
#[verifier::opaque]
pub open spec fn load_flow(codec: CodecId) -> Flow {
    Flow {
        units: Seq::new(
            8,
            |u: int|
                FlowUnit {
                    ports: load_ports(u, codec),
                    srcs: seq![load_src(u)],
                    outs: load_outs(u, codec),
                    node: load_node(u),
                    side_reads: load_side_reads(u, codec),
                    side_writes: load_side_writes(u, codec),
                    split: load_split(u),
                },
        ),
        entry: seq![pl_host(codec), pl_hhost(codec)],
        int_entry: Seq::empty(),
        sync: load_sync(),
        exit: Seq::new(4, |u: int| pl_up(u, codec)),
        exit_srcs: Seq::new(4, |u: int| FlowSrc::Unit(copy_unit(u), 0)),
    }
}

pub proof fn lemma_load_flow_unit(codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        load_flow(codec).units.len() == 8,
        load_flow(codec).units[u].ports == load_ports(u, codec),
        load_flow(codec).units[u].srcs == seq![load_src(u)],
        load_flow(codec).units[u].outs == load_outs(u, codec),
        load_flow(codec).units[u].node == load_node(u),
        load_flow(codec).units[u].side_reads == load_side_reads(u, codec),
        load_flow(codec).units[u].side_writes == load_side_writes(u, codec),
        load_flow(codec).units[u].split == load_split(u),
{
    reveal(load_flow);
}

pub proof fn lemma_load_flow_ends(codec: CodecId)
    ensures
        load_flow(codec).units.len() == 8,
        load_flow(codec).entry == seq![pl_host(codec), pl_hhost(codec)],
        load_flow(codec).int_entry == Seq::<MemAssert>::empty(),
        load_flow(codec).sync == load_sync(),
        load_flow(codec).exit == Seq::new(4, |u: int| pl_up(u, codec)),
        load_flow(codec).exit_srcs == Seq::new(4, |u: int| FlowSrc::Unit(copy_unit(u), 0)),
{
    reveal(load_flow);
}

/// Unit `u`'s contract and binding in the load plan.
pub open spec fn load_contract(u: int, codec: CodecId) -> KernelContract {
    if host_place(u) {
        local_contract(shard_local(up_shard(lane(u)), codec))
    } else {
        copy_contract(shard_copy(up_shard(lane(u)), codec))
    }
}

pub open spec fn load_binding(u: int) -> Binding {
    if host_place(u) {
        local_binding(shard_names(up_shard(lane(u))))
    } else {
        copy_binding(shard_target(up_shard(lane(u))))
    }
}

proof fn lemma_as_cut(u: int, codec: CodecId)
    requires
        0 <= u < 8,
        host_place(u),
    ensures
        unit_as(
            load_contract(u, codec),
            load_binding(u),
            load_ports(u, codec),
            load_outs(u, codec),
            seq![],
            seq![],
            load_node(u),
        ),
{
    lemma_load_target(up_node(lane(u)));
    lemma_load_target(n_w());
    lemma_load_target(n_hw());
    lemma_as_local(
        shard_local(up_shard(lane(u)), codec),
        shard_names(up_shard(lane(u))),
        seq![pl_from(lane(u), codec)],
        pl_cut(lane(u), codec),
        seq![],
        seq![],
    );
}

proof fn lemma_as_ship(u: int, codec: CodecId)
    requires
        0 <= u < 8,
        !host_place(u),
    ensures
        unit_moved(
            load_contract(u, codec),
            load_binding(u),
            load_ports(u, codec),
            load_outs(u, codec),
            load_side_reads(u, codec),
            load_side_writes(u, codec),
            seq![],
            load_node(u),
        ),
{
    lemma_no_pin();
    let s = up_shard(lane(u));
    assert(s.cut.buffer == BufferId(pl_cut(lane(u), codec).buf) && s.dst.buffer == BufferId(
        pl_up(lane(u), codec).buf,
    ));
    lemma_load_target(up_node(lane(u)));
    reveal(unit_moved);
    reveal(copy_contract);
    lemma_copy_bound(shard_target(s));
}

/// The load plan's bindings, unit by unit.
proof fn lemma_load_bindings(codec: CodecId)
    ensures
        load_plan(codec).units.len() == 8,
        load_plan(codec).units[0].binding == load_binding(0),
        load_plan(codec).units[1].binding == load_binding(1),
        load_plan(codec).units[2].binding == load_binding(2),
        load_plan(codec).units[3].binding == load_binding(3),
        load_plan(codec).units[4].binding == load_binding(4),
        load_plan(codec).units[5].binding == load_binding(5),
        load_plan(codec).units[6].binding == load_binding(6),
        load_plan(codec).units[7].binding == load_binding(7),
{
    lemma_load_unit_bindings(codec);
    lemma_load_binding_forms();
}

/// The load plan's units' bindings, as the plan writes them.
proof fn lemma_load_unit_bindings(codec: CodecId)
    ensures
        load_plan(codec).units.len() == 8,
        load_plan(codec).units[0].binding == local_binding(shard_names(w_shard(0))),
        load_plan(codec).units[1].binding == local_binding(shard_names(w_shard(1))),
        load_plan(codec).units[2].binding == copy_binding(shard_target(w_shard(0))),
        load_plan(codec).units[3].binding == copy_binding(shard_target(w_shard(1))),
        load_plan(codec).units[4].binding == local_binding(shard_names(hw_shard(0))),
        load_plan(codec).units[5].binding == local_binding(shard_names(hw_shard(1))),
        load_plan(codec).units[6].binding == copy_binding(shard_target(hw_shard(0))),
        load_plan(codec).units[7].binding == copy_binding(shard_target(hw_shard(1))),
{
    reveal(load_plan);
}

/// `load_binding` spelled out unit by unit.
proof fn lemma_load_binding_forms()
    ensures
        load_binding(0) == local_binding(shard_names(w_shard(0))),
        load_binding(1) == local_binding(shard_names(w_shard(1))),
        load_binding(2) == copy_binding(shard_target(w_shard(0))),
        load_binding(3) == copy_binding(shard_target(w_shard(1))),
        load_binding(4) == local_binding(shard_names(hw_shard(0))),
        load_binding(5) == local_binding(shard_names(hw_shard(1))),
        load_binding(6) == copy_binding(shard_target(hw_shard(0))),
        load_binding(7) == copy_binding(shard_target(hw_shard(1))),
{
}

/// The load plan's entry and exit facts.
proof fn lemma_load_facts(codec: CodecId)
    ensures
        load_plan(codec).entry.len() == 2,
        load_plan(codec).entry[0] == stored(pl_host(codec)),
        load_plan(codec).entry[1] == stored(pl_hhost(codec)),
        load_plan(codec).exit.len() == 4,
        forall|u: int|
            0 <= u < 4 ==> #[trigger] load_plan(codec).exit[u] == stored(pl_up(u, codec)),
{
    lemma_load_plan(codec);
}

/// The number of load unit `u`'s contract: the cuts have 0, 1, 7 and 8, the copies 17 to 20.
pub open spec fn load_number(u: int) -> nat {
    if host_place(u) {
        (if u < 4 {
            u
        } else {
            u + 3
        }) as nat
    } else {
        (if u < 4 {
            u + 15
        } else {
            u + 13
        }) as nat
    }
}

/// Unit `u` of the load plan names contract `load_number(u)`.
proof fn lemma_load_unit_id(codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        load_plan(codec).units[u].contract == ContractId(load_number(u)),
{
    lemma_load_contracts(codec);
}

/// The contract of cut `u`'s number is `load_contract(u)`.
proof fn lemma_load_cut_unit_contract(codec: CodecId, u: int)
    requires
        u == 0 || u == 1 || u == 4 || u == 5,
    ensures
        split_contract(load_number(u), codec) == load_contract(u, codec),
{
    if u == 0 {
    } else if u == 1 {
    } else if u == 4 {
    } else {
    }
}

/// The contract of copy `u`'s number is `load_contract(u)`.
proof fn lemma_load_copy_unit_contract(codec: CodecId, u: int)
    requires
        u == 2 || u == 3 || u == 6 || u == 7,
    ensures
        split_contract(load_number(u), codec) == load_contract(u, codec),
{
    if u == 2 {
    } else if u == 3 {
    } else if u == 6 {
    } else {
    }
}

/// Unit `u` of the load plan runs under `load_binding(u)`.
proof fn lemma_load_unit_binding(codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        load_plan(codec).units[u].binding == load_binding(u),
{
    hide(load_binding);
    lemma_load_bindings(codec);
}

/// Unit `u` of the load plan runs `load_contract(u)` under `load_binding(u)`.
pub proof fn lemma_load_unit(codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        split_contracts(codec)[load_plan(codec).units[u].contract] == load_contract(u, codec),
        load_plan(codec).units[u].binding == load_binding(u),
{
    lemma_load_unit_id(codec, u);
    lemma_split_contract_at(codec, ContractId(load_number(u)));
    if host_place(u) {
        lemma_load_cut_unit_contract(codec, u);
    } else {
        lemma_load_copy_unit_contract(codec, u);
    }
    lemma_load_unit_binding(codec, u);
}

/// The load plan has eight units, and its sync.
proof fn lemma_load_len(codec: CodecId)
    ensures
        load_plan(codec).units.len() == 8,
        load_plan(codec).sync == load_sync(),
{
    reveal(load_plan);
}

/// Unit `u` of the load table is the plan's.
proof fn lemma_load_is_unit(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        unit_is(
            contract_of(d_split(g1, p, z, codec), 0, u),
            plan_unit(d_split(g1, p, z, codec), 0, u).binding,
            load_flow(codec).units[u],
        ),
{
    lemma_load_unit(codec, u);
    lemma_load_flow_unit(codec, u);
    if host_place(u) {
        lemma_as_cut(u, codec);
    } else {
        lemma_as_ship(u, codec);
    }
}

/// **The table is the load plan.**
pub proof fn lemma_load_is(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        flow_is(d_split(g1, p, z, codec), 0, load_flow(codec)),
{
    let (d, fl) = (d_split(g1, p, z, codec), load_flow(codec));
    lemma_load_len(codec);
    lemma_load_flow_ends(codec);
    assert forall|u: int| 0 <= u < fl.units.len() implies unit_is(
        contract_of(d, 0, u),
        plan_unit(d, 0, u).binding,
        #[trigger] fl.units[u],
    ) by {
        lemma_load_is_unit(g1, p, z, codec, u);
        lemma_load_flow_unit(codec, u);
    }
    lemma_load_facts(codec);
    reveal(flow_is);
}

/// The nodes the load plan's units compute are the four slices, apart from each other and from the
/// host weights.
proof fn lemma_up_nodes(u: int, v: int)
    requires
        0 <= u < 4,
        0 <= v < 4,
    ensures
        up_node(u) == up_node(v) ==> u == v,
        load_target(up_node(u)).node == up_node(u),
        up_node(u) != n_w() && up_node(u) != n_hw(),
{
    lemma_load_target(up_node(u));
}

/// No unit of the load plan writes a host weight's buffer.
proof fn lemma_load_weight_quiet(codec: CodecId, v: int, b: nat)
    requires
        0 <= v < 8,
        b == 26 || b == 32,
    ensures
        quiet(load_flow(codec), v, b),
{
    lemma_load_flow_unit(codec, v);
    lemma_load_lane(v);
}

/// No unit of the load plan computes a host weight.
proof fn lemma_load_weight_given(codec: CodecId, v: int)
    requires
        0 <= v < 8,
    ensures
        load_flow(codec).units[v].node != Some(n_w()),
        load_flow(codec).units[v].node != Some(n_hw()),
{
    lemma_load_flow_node(codec, v);
    lemma_load_lane(v);
    if host_place(v) {
        lemma_up_nodes(lane(v), 0);
    }
}

/// Port 0 of cut `u` passes the check: it reads a host weight no unit writes or computes.
proof fn lemma_load_cut_port_ok(codec: CodecId, u: int)
    requires
        0 <= u < 8,
        host_place(u),
    ensures
        port_ok(load_flow(codec), u, 0),
{
    let fl = load_flow(codec);
    lemma_load_flow_unit(codec, u);
    lemma_load_flow_ends(codec);
    lemma_load_lane(u);
    lemma_load_target(n_w());
    lemma_load_target(n_hw());
    let b = fl.units[u].ports[0].buf;
    assert forall|v: int| 0 <= v < u implies #[trigger] quiet(fl, v, b) by {
        lemma_load_weight_quiet(codec, v, b);
    }
    assert forall|u2: int|
        0 <= u2 < fl.units.len() && (#[trigger] fl.units[u2]).node == Some(
            fl.units[u].ports[0].target.node,
        ) implies u2 < u by {
        lemma_load_weight_given(codec, u2);
    }
}

/// What unit `u` computes.
proof fn lemma_load_flow_node(codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        load_flow(codec).units[u].node == load_node(u),
{
    reveal(load_flow);
}

/// Port 0 of copy `u` passes the check: it reads its cut's buffer, which the units between do not
/// write.
proof fn lemma_load_copy_port_ok(codec: CodecId, u: int)
    requires
        0 <= u < 8,
        !host_place(u),
    ensures
        port_ok(load_flow(codec), u, 0),
{
    let fl = load_flow(codec);
    let n = lane(u);
    lemma_load_flow_unit(codec, u);
    lemma_load_flow_unit(codec, u - 2);
    lemma_load_flow_ends(codec);
    lemma_load_lane(u);
    lemma_load_lane(u - 2);
    assert(host_place(u - 2) && lane(u - 2) == n);
    lemma_up_nodes(n, n);
    lemma_load_fill_quiet(codec, u);
    lemma_load_fill_first(codec, u);
    assert(fl.units[u].ports[0] == pl_cut(n, codec));
}

/// The one unit between a fill and its copy does not write the slot.
proof fn lemma_load_fill_quiet(codec: CodecId, u: int)
    requires
        0 <= u < 8,
        !host_place(u),
    ensures
        forall|v: int|
            u - 1 <= v < u ==> #[trigger] quiet(load_flow(codec), v, (70 + lane(u)) as nat),
{
    let v = u - 1;
    lemma_load_flow_unit(codec, v);
    lemma_load_lane(u);
    lemma_load_lane(v);
}

/// The unit that computes the slice that copy `u` moves comes before it.
proof fn lemma_load_fill_first(codec: CodecId, u: int)
    requires
        0 <= u < 8,
        !host_place(u),
    ensures
        forall|u2: int|
            0 <= u2 < 8 && (#[trigger] load_flow(codec).units[u2]).node == Some(up_node(lane(u)))
                ==> u2 < u,
{
    assert forall|u2: int|
        0 <= u2 < 8 && (#[trigger] load_flow(codec).units[u2]).node == Some(
            up_node(lane(u)),
        ) implies u2 < u by {
        lemma_load_flow_node(codec, u2);
        lemma_load_lane(u);
        lemma_load_lane(u2);
        if host_place(u2) {
            lemma_up_nodes(lane(u2), lane(u));
        }
    }
}

/// Exit fact `x` passes the check: the slice's copy stores it, and no later unit writes the slice's
/// buffer.
proof fn lemma_load_exit_ok(codec: CodecId, x: int)
    requires
        0 <= x < 4,
    ensures
        src_ok(load_flow(codec), load_flow(codec).exit_srcs[x], load_flow(codec).exit[x], 8),
{
    let (fl, u) = (load_flow(codec), copy_unit(x));
    assert(0 <= u < 8 && !host_place(u) && lane(u) == x);
    lemma_load_flow_ends(codec);
    lemma_load_flow_unit(codec, u);
    assert forall|v: int| u < v < 8 implies #[trigger] quiet(fl, v, pl_up(x, codec).buf) by {
        lemma_load_flow_unit(codec, v);
        lemma_load_lane(v);
        lemma_load_lane(u);
    }
}

/// No unit of the load plan assumes an integer fact.
proof fn lemma_load_no_pres(codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        pres_ok(load_flow(codec), u),
{
    lemma_load_flow_unit(codec, u);
}

/// **The load plan's table passes the static check**: the cuts write four host buffers no other
/// unit writes, each copy reads its cut's buffer and writes one rank's slice.
pub proof fn lemma_load_flow(codec: CodecId)
    ensures
        flow_ok(load_flow(codec)),
{
    let fl = load_flow(codec);
    lemma_load_flow_ends(codec);
    assert forall|u: int, p: int|
        0 <= u < fl.units.len() && 0 <= p < fl.units[u].ports.len() implies #[trigger] port_ok(
        fl,
        u,
        p,
    ) by {
        lemma_load_flow_unit(codec, u);
        assert(p == 0);
        if host_place(u) {
            lemma_load_cut_port_ok(codec, u);
        } else {
            lemma_load_copy_port_ok(codec, u);
        }
    }
    assert forall|x: int| 0 <= x < fl.exit.len() implies #[trigger] src_ok(
        fl,
        fl.exit_srcs[x],
        fl.exit[x],
        fl.units.len() as int,
    ) by {
        lemma_load_exit_ok(codec, x);
    }
    assert forall|u: int| 0 <= u < fl.units.len() implies #[trigger] pres_ok(fl, u) by {
        lemma_load_no_pres(codec, u);
    }
    reveal(flow_ok);
}

} // verus!
