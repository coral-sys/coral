//! The serving table passes its static check (`flow::flow_ok`): every port's source stores its
//! place with no writer between, every value is computed before it is read, and every integer fact
//! has its source.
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
use crate::copy::*;
use crate::ingress_copy::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// A source of the serving plan stores the place it is named for.
proof fn lemma_serve_src(codec: CodecId, s: FlowSrc)
    requires
        match s {
            FlowSrc::Entry(x) => 0 <= x < 7,
            FlowSrc::Unit(u, o) => 0 <= u < 27 && 0 <= o < unit_outs(u, codec).len(),
        },
    ensures
        src_in_range(serve_flow(codec), s),
        src_place(serve_flow(codec), s) == (match s {
            FlowSrc::Entry(x) => entry_places(codec)[x],
            FlowSrc::Unit(u, o) => unit_outs(u, codec)[o],
        }),
{
    lemma_serve_flow_ends(codec);
    match s {
        FlowSrc::Unit(u, o) => lemma_serve_flow_unit(codec, u),
        _ => {},
    }
}

/// Each output is in a buffer its unit writes.
proof fn lemma_outs_written(u: int, o: int, codec: CodecId)
    requires
        0 <= u < 27,
        0 <= o < unit_outs(u, codec).len(),
    ensures
        unit_writes(u, unit_outs(u, codec)[o].buf),
{
    if 12 <= u < 25 {
        lemma_body_outs_written(u - 12, o, codec);
    }
}

/// A unit that does not write buffer `b` is quiet on it.
proof fn lemma_serve_quiet(codec: CodecId, v: int, b: nat)
    requires
        0 <= v < 27,
        !unit_writes(v, b),
    ensures
        quiet(serve_flow(codec), v, b),
{
    lemma_serve_flow_unit(codec, v);
    assert forall|o: int| 0 <= o < unit_outs(v, codec).len() implies (#[trigger] unit_outs(
        v,
        codec,
    )[o]).buf != b by {
        lemma_outs_written(v, o, codec);
    }
    assert forall|x: int| 0 <= x < unit_side_writes(v, codec).len() implies (
    #[trigger] unit_side_writes(v, codec)[x]).buf != b by {
        if 12 <= v < 25 {
            assert(body_writes(v - 12, body_side_writes(v - 12, codec)[x].buf));
        } else if v < 12 {
            lemma_outs_written(v, 0, codec);
        }
    }
}

/// Port `p` of unit `u`: its source is in range, earlier, and stores its place.
pub open spec fn port_src_ok(u: int, p: int, codec: CodecId) -> bool {
    match port_src(u, p) {
        FlowSrc::Entry(x) => 0 <= x < 7 && entry_places(codec)[x] == unit_ports(u, codec)[p],
        FlowSrc::Unit(u2, o) => 0 <= u2 < u && 0 <= o < unit_outs(u2, codec).len() && unit_outs(
            u2,
            codec,
        )[o] == unit_ports(u, codec)[p],
    }
}

/// The body's sources, as they were before the copies: an entry place of `body_entry`, or an
/// earlier body unit.
pub open spec fn body_src_ok(b: int, p: int, codec: CodecId) -> bool {
    match body_port_source(b, p) {
        FlowSrc::Entry(x) => 0 <= x < 10 && body_entry(codec)[x] == body_ports(b, codec)[p],
        FlowSrc::Unit(u2, o) => 0 <= u2 < b && 0 <= o < body_outs(u2, codec).len() && body_outs(
            u2,
            codec,
        )[o] == body_ports(b, codec)[p],
    }
}

proof fn lemma_body_src_lo(b: int, p: int, codec: CodecId)
    requires
        0 <= b < 7,
        0 <= p < body_ports(b, codec).len(),
    ensures
        body_src_ok(b, p, codec),
{
}

proof fn lemma_body_src_hi(b: int, p: int, codec: CodecId)
    requires
        7 <= b < 12,
        0 <= p < body_ports(b, codec).len(),
    ensures
        body_src_ok(b, p, codec),
{
}

proof fn lemma_body_src_sampler(p: int, codec: CodecId)
    requires
        0 <= p < 6,
    ensures
        body_src_ok(12, p, codec),
{
    if p == 0 {
    } else if p == 1 {
    } else if p == 2 {
    } else if p == 3 {
    } else if p == 4 {
    } else {
    }
}

/// The body's source `s` of place `pl`, for a port of body unit `hi`: an entry place, or an earlier
/// body unit's output.
pub open spec fn body_src_at(s: FlowSrc, pl: FlowPlace, hi: int, codec: CodecId) -> bool {
    match s {
        FlowSrc::Entry(x) => 0 <= x < 10 && body_entry(codec)[x] == pl,
        FlowSrc::Unit(u2, o) => 0 <= u2 < hi && 0 <= o < body_outs(u2, codec).len() && body_outs(
            u2,
            codec,
        )[o] == pl,
    }
}

/// Source `s` of the whole plan stores place `pl` before unit `hi`.
pub open spec fn plan_src_at(s: FlowSrc, pl: FlowPlace, hi: int, codec: CodecId) -> bool {
    match s {
        FlowSrc::Entry(x) => 0 <= x < 7 && entry_places(codec)[x] == pl,
        FlowSrc::Unit(u2, o) => 0 <= u2 < hi && 0 <= o < unit_outs(u2, codec).len() && unit_outs(
            u2,
            codec,
        )[o] == pl,
    }
}

/// A body source moved to the whole plan stores the same place: the input row, words and positions
/// from the ranks' device copies, the slices from the plan's entry, body units 12 later.
proof fn lemma_shift_src(s: FlowSrc, pl: FlowPlace, hi: int, codec: CodecId)
    requires
        0 <= hi < 13,
        body_src_at(s, pl, hi, codec),
    ensures
        plan_src_at(shift_src(s), pl, 12 + hi, codec),
{
    match s {
        FlowSrc::Entry(x) => {
            if x < 6 {
                lemma_shift_entry_lo(x, pl, hi, codec);
            } else {
                lemma_shift_entry_hi(x, pl, hi, codec);
            }
        },
        FlowSrc::Unit(u2, o) => {
            assert(unit_outs(12 + u2, codec) == body_outs(u2, codec));
        },
    }
}

/// An entry source below 6: the input rows from the ranks' device copies, the slices from the
/// plan's entry.
proof fn lemma_shift_entry_lo(x: int, pl: FlowPlace, hi: int, codec: CodecId)
    requires
        0 <= hi < 13,
        0 <= x < 6,
        body_entry(codec)[x] == pl,
    ensures
        plan_src_at(shift_src(FlowSrc::Entry(x)), pl, 12 + hi, codec),
{
    let e = body_entry(codec);
    if x == 0 {
        assert(copy_outs(2, codec)[0] == e[0]);
    } else if x == 1 {
        assert(copy_outs(3, codec)[0] == e[1]);
    } else {
        assert(entry_places(codec)[x - 2] == e[x]);
    }
}

/// An entry source from 6: the words and positions from the ranks' device copies.
proof fn lemma_shift_entry_hi(x: int, pl: FlowPlace, hi: int, codec: CodecId)
    requires
        0 <= hi < 13,
        6 <= x < 10,
        body_entry(codec)[x] == pl,
    ensures
        plan_src_at(shift_src(FlowSrc::Entry(x)), pl, 12 + hi, codec),
{
    let e = body_entry(codec);
    if x == 6 {
        assert(copy_outs(6, codec)[0] == e[6]);
    } else if x == 7 {
        assert(copy_outs(7, codec)[0] == e[7]);
    } else if x == 8 {
        assert(copy_outs(10, codec)[0] == e[8]);
    } else {
        assert(copy_outs(11, codec)[0] == e[9]);
    }
}

/// A body source moved to the whole plan still stores the place the port reads.
proof fn lemma_shift_ok(b: int, p: int, codec: CodecId)
    requires
        0 <= b < 13,
        0 <= p < body_ports(b, codec).len(),
        body_src_ok(b, p, codec),
    ensures
        port_src_ok(12 + b, p, codec),
{
    assert(body_src_at(body_port_source(b, p), body_ports(b, codec)[p], b, codec));
    lemma_shift_src(body_port_source(b, p), body_ports(b, codec)[p], b, codec);
    assert(unit_ports(12 + b, codec) == body_ports(b, codec));
    assert(port_src(12 + b, p) == shift_src(body_port_source(b, p)));
}

proof fn lemma_port_src(u: int, p: int, codec: CodecId)
    requires
        0 <= u < 27,
        0 <= p < unit_ports(u, codec).len(),
    ensures
        port_src_ok(u, p, codec),
{
    if u < 12 {
        lemma_copy_port_src(u, p, codec);
    } else if u < 25 {
        lemma_body_port_src(u, p, codec);
    }
}

/// A copy's port is stored by the entry (the host's copies) or by the host's copy (the ranks').
proof fn lemma_copy_port_src(u: int, p: int, codec: CodecId)
    requires
        0 <= u < 12,
        0 <= p < unit_ports(u, codec).len(),
    ensures
        port_src_ok(u, p, codec),
{
    if !host_place(u) {
        assert(copy_unit_value(u - 2) == copy_unit_value(u) && copy_unit_rank(u - 2)
            == copy_unit_rank(u));
    }
}

/// A body unit's port is stored by its source moved to the whole plan.
proof fn lemma_body_port_src(u: int, p: int, codec: CodecId)
    requires
        12 <= u < 25,
        0 <= p < unit_ports(u, codec).len(),
    ensures
        port_src_ok(u, p, codec),
{
    let b = u - 12;
    if b < 7 {
        lemma_body_src_lo(b, p, codec);
    } else if b < 12 {
        lemma_body_src_hi(b, p, codec);
    } else {
        lemma_body_src_sampler(p, codec);
    }
    lemma_shift_ok(b, p, codec);
}

/// No unit between a body port's old source and the port writes the port's buffer.
proof fn lemma_body_port_quiet(b: int, p: int, v: int, codec: CodecId)
    requires
        0 <= b < 13,
        0 <= p < body_ports(b, codec).len(),
        src_next(body_port_source(b, p)) <= v < b,
        0 <= v,
    ensures
        !body_writes(v, body_ports(b, codec)[p].buf),
{
    if b < 4 {
    } else if b < 7 {
    } else if b < 12 {
    } else {
    }
}

/// No copy writes a buffer a body port reads, once that port's source has run.
proof fn lemma_copy_quiet_body(b: int, p: int, v: int, codec: CodecId)
    requires
        0 <= b < 13,
        0 <= p < body_ports(b, codec).len(),
        src_next(shift_src(body_port_source(b, p))) <= v < 12,
        0 <= v,
    ensures
        !copy_writes(v, body_ports(b, codec)[p].buf),
{
    if b < 2 {
        lemma_copy_quiet_body_units_0_below_2(b, p, v, codec);
    } else if b < 7 {
        lemma_copy_quiet_body_units_2_below_7(b, p, v, codec);
    } else if b < 12 {
        lemma_copy_quiet_body_units_7_below_12(b, p, v, codec);
    } else {
        lemma_copy_quiet_body_unit_12(b, p, v, codec);
    }
}

/// `lemma_copy_quiet_body` for body units 0 to 1.
proof fn lemma_copy_quiet_body_units_0_below_2(b: int, p: int, v: int, codec: CodecId)
    requires
        0 <= b < 2,
        0 <= p < body_ports(b, codec).len(),
        src_next(shift_src(body_port_source(b, p))) <= v < 12,
        0 <= v,
    ensures
        !copy_writes(v, body_ports(b, codec)[p].buf),
{
    lemma_copy_written_buffer(v);
}

/// `lemma_copy_quiet_body` for body units 2 to 6.
proof fn lemma_copy_quiet_body_units_2_below_7(b: int, p: int, v: int, codec: CodecId)
    requires
        2 <= b < 7,
        0 <= p < body_ports(b, codec).len(),
        src_next(shift_src(body_port_source(b, p))) <= v < 12,
        0 <= v,
    ensures
        !copy_writes(v, body_ports(b, codec)[p].buf),
{
    lemma_copy_written_buffer(v);
}

/// `lemma_copy_quiet_body` for body units 7 to 11.
proof fn lemma_copy_quiet_body_units_7_below_12(b: int, p: int, v: int, codec: CodecId)
    requires
        7 <= b < 12,
        0 <= p < body_ports(b, codec).len(),
        src_next(shift_src(body_port_source(b, p))) <= v < 12,
        0 <= v,
    ensures
        !copy_writes(v, body_ports(b, codec)[p].buf),
{
    lemma_copy_written_buffer(v);
}

/// `lemma_copy_quiet_body` for body unit 12.
proof fn lemma_copy_quiet_body_unit_12(b: int, p: int, v: int, codec: CodecId)
    requires
        b == 12,
        0 <= p < body_ports(b, codec).len(),
        src_next(shift_src(body_port_source(b, p))) <= v < 12,
        0 <= v,
    ensures
        !copy_writes(v, body_ports(b, codec)[p].buf),
{
    lemma_copy_written_buffer(v);
}

/// No unit between a port's source and the port writes the port's buffer.
proof fn lemma_port_quiet(u: int, p: int, v: int, codec: CodecId)
    requires
        0 <= u < 27,
        0 <= p < unit_ports(u, codec).len(),
        src_next(port_src(u, p)) <= v < u,
        0 <= v,
    ensures
        !unit_writes(v, unit_ports(u, codec)[p].buf),
{
    if u < 12 {
        lemma_copy_port_quiet(u, p, v, codec);
    } else if u < 25 {
        lemma_body_unit_quiet(u, p, v, codec);
    }
}

/// A copy's port: the inbox has no writer; a rank's copy reads the staging its host copy wrote, and
/// no copy between writes it.
proof fn lemma_copy_port_quiet(u: int, p: int, v: int, codec: CodecId)
    requires
        0 <= u < 12,
        0 <= p < unit_ports(u, codec).len(),
        src_next(port_src(u, p)) <= v < u,
        0 <= v,
    ensures
        !unit_writes(v, unit_ports(u, codec)[p].buf),
{
}

/// A body unit's port: no copy and no body unit between its source and it writes its buffer.
proof fn lemma_body_unit_quiet(u: int, p: int, v: int, codec: CodecId)
    requires
        12 <= u < 25,
        0 <= p < unit_ports(u, codec).len(),
        src_next(port_src(u, p)) <= v < u,
        0 <= v,
    ensures
        !unit_writes(v, unit_ports(u, codec)[p].buf),
{
    let b = u - 12;
    if v < 12 {
        lemma_copy_quiet_body(b, p, v, codec);
    } else {
        lemma_body_port_quiet(b, p, v - 12, codec);
    }
}

/// The nodes the serving ports name: only each target's node, none of its other fields.
proof fn lemma_target_nodes()
    ensures
        item_target(n_x()).node == n_x(),
        item_target(n_norm(0)).node == n_norm(0),
        item_target(n_norm(1)).node == n_norm(1),
        item_target(n_part(0)).node == n_part(0),
        item_target(n_part(1)).node == n_part(1),
        item_target(n_sum()).node == n_sum(),
        item_target(n_fnorm(0)).node == n_fnorm(0),
        item_target(n_fnorm(1)).node == n_fnorm(1),
        item_target(n_hpart(0)).node == n_hpart(0),
        item_target(n_hpart(1)).node == n_hpart(1),
        item_target(n_logits()).node == n_logits(),
        item_target(n_token()).node == n_token(),
        item_target(n_words()).node == n_words(),
        item_target(n_pos()).node == n_pos(),
        load_target(n_slice(0)).node == n_slice(0),
        load_target(n_slice(1)).node == n_slice(1),
        load_target(n_hslice(0)).node == n_hslice(0),
        load_target(n_hslice(1)).node == n_hslice(1),
{
    lemma_item_target(n_x());
    lemma_item_target(n_norm(0));
    lemma_item_target(n_norm(1));
    lemma_item_target(n_part(0));
    lemma_item_target(n_part(1));
    lemma_item_target(n_sum());
    lemma_item_target(n_fnorm(0));
    lemma_item_target(n_fnorm(1));
    lemma_item_target(n_hpart(0));
    lemma_item_target(n_hpart(1));
    lemma_item_target(n_logits());
    lemma_item_target(n_token());
    lemma_item_target(n_words());
    lemma_item_target(n_pos());
    lemma_load_target(n_slice(0));
    lemma_load_target(n_slice(1));
    lemma_load_target(n_hslice(0));
    lemma_load_target(n_hslice(1));
}

/// A value a unit reads is computed by an earlier unit, or by none.
pub proof fn lemma_node_order(u: int, p: int, u2: int, codec: CodecId)
    requires
        0 <= u < 27,
        0 <= p < unit_ports(u, codec).len(),
        0 <= u2 < 27,
        unit_node(u2) == Some(unit_ports(u, codec)[p].target.node),
    ensures
        u2 < u,
{
    if u < 12 {
        lemma_node_order_units_0_below_12(u, p, u2, codec);
    } else if u < 16 {
        lemma_node_order_12_16(u, p, u2, codec);
    } else if u < 19 {
        lemma_node_order_units_16_below_19(u, p, u2, codec);
    } else if u < 22 {
        lemma_node_order_units_19_below_22(u, p, u2, codec);
    } else {
        lemma_node_order_units_22_below_27(u, p, u2, codec);
    }
}

/// `lemma_node_order` for units 0 to 11.
proof fn lemma_node_order_units_0_below_12(u: int, p: int, u2: int, codec: CodecId)
    requires
        0 <= u < 12,
        0 <= p < unit_ports(u, codec).len(),
        0 <= u2 < 27,
        unit_node(u2) == Some(unit_ports(u, codec)[p].target.node),
    ensures
        u2 < u,
{
    lemma_target_nodes();
}

/// `lemma_node_order` for units 12 to 15.
proof fn lemma_node_order_12_16(u: int, p: int, u2: int, codec: CodecId)
    requires
        12 <= u < 16,
        0 <= p < unit_ports(u, codec).len(),
        0 <= u2 < 27,
        unit_node(u2) == Some(unit_ports(u, codec)[p].target.node),
    ensures
        u2 < u,
{
    lemma_target_nodes();
}

/// `lemma_node_order` for units 16 to 18.
proof fn lemma_node_order_units_16_below_19(u: int, p: int, u2: int, codec: CodecId)
    requires
        16 <= u < 19,
        0 <= p < unit_ports(u, codec).len(),
        0 <= u2 < 27,
        unit_node(u2) == Some(unit_ports(u, codec)[p].target.node),
    ensures
        u2 < u,
{
    lemma_target_nodes();
}

/// `lemma_node_order` for units 19 to 21.
proof fn lemma_node_order_units_19_below_22(u: int, p: int, u2: int, codec: CodecId)
    requires
        19 <= u < 22,
        0 <= p < unit_ports(u, codec).len(),
        0 <= u2 < 27,
        unit_node(u2) == Some(unit_ports(u, codec)[p].target.node),
    ensures
        u2 < u,
{
    lemma_target_nodes();
}

/// `lemma_node_order` for units 22 to 26.
proof fn lemma_node_order_units_22_below_27(u: int, p: int, u2: int, codec: CodecId)
    requires
        22 <= u < 27,
        0 <= p < unit_ports(u, codec).len(),
        0 <= u2 < 27,
        unit_node(u2) == Some(unit_ports(u, codec)[p].target.node),
    ensures
        u2 < u,
{
    lemma_target_nodes();
}

/// Every port of the serving plan passes the check.
proof fn lemma_serve_port_ok(codec: CodecId, u: int, p: int)
    requires
        0 <= u < 27,
        0 <= p < unit_ports(u, codec).len(),
    ensures
        port_ok(serve_flow(codec), u, p),
{
    let fl = serve_flow(codec);
    let s = port_src(u, p);
    lemma_serve_flow_unit(codec, u);
    lemma_port_src(u, p, codec);
    lemma_serve_src(codec, s);
    assert(fl.units[u].srcs[p] == s);
    assert forall|v: int| src_next(s) <= v < u implies #[trigger] quiet(
        fl,
        v,
        unit_ports(u, codec)[p].buf,
    ) by {
        lemma_port_quiet(u, p, v, codec);
        lemma_serve_quiet(codec, v, unit_ports(u, codec)[p].buf);
    }
    assert forall|u2: int|
        0 <= u2 < fl.units.len() && (#[trigger] fl.units[u2]).node == Some(
            fl.units[u].ports[p].target.node,
        ) implies u2 < u by {
        lemma_serve_flow_unit(codec, u2);
        lemma_node_order(u, p, u2, codec);
    }
}

/// Every exit fact of the serving plan passes the check.
proof fn lemma_serve_exit_ok(codec: CodecId, x: int)
    requires
        0 <= x < 5,
    ensures
        src_ok(serve_flow(codec), exit_src(x), exit_places(codec)[x], 27),
{
    let (fl, s) = (serve_flow(codec), exit_src(x));
    lemma_serve_src(codec, s);
    assert forall|v: int| src_next(s) <= v < 27 implies #[trigger] quiet(
        fl,
        v,
        exit_places(codec)[x].buf,
    ) by {
        lemma_serve_quiet(codec, v, exit_places(codec)[x].buf);
    }
}

/// The buffer copy unit `u` writes: its staging for the host's copies, the rank's row (20 + r),
/// words (44 + r) or positions (46 + r) for the device copies.
pub open spec fn copy_written_buffer(u: int) -> nat {
    if host_place(u) {
        (74 + lane(u)) as nat
    } else if u < 4 {
        (18 + u) as nat
    } else if u < 8 {
        (38 + u) as nat
    } else {
        (36 + u) as nat
    }
}

proof fn lemma_copy_written_buffer(u: int)
    requires
        0 <= u < 12,
    ensures
        forall|b: nat| #[trigger] copy_writes(u, b) <==> b == copy_written_buffer(u),
{
}

/// Only unit `w` writes buffer `b`: each rank's positions (46 + r) have one writer.
proof fn lemma_quiet_but(codec: CodecId, b: nat, w: int)
    requires
        (b == 46 && w == 10) || (b == 47 && w == 11),
    ensures
        forall|v: int| 0 <= v < 27 && v != w ==> #[trigger] quiet(serve_flow(codec), v, b),
{
    assert forall|v: int| 0 <= v < 27 && v != w implies #[trigger] quiet(
        serve_flow(codec),
        v,
        b,
    ) by {
        if v < 12 {
            lemma_copy_written_buffer(v);
        }
        lemma_serve_quiet(codec, v, b);
    }
}

/// Units other than the sampler (24) assume no integer fact.
proof fn lemma_no_pres(codec: CodecId, u: int)
    requires
        0 <= u < 27,
        u != 24,
    ensures
        pres_ok(serve_flow(codec), u),
{
    lemma_serve_flow_split(codec, u);
    assert(unit_pres(serve_flow(codec).units[u]).len() == 0);
}

/// The sampler's launch on rank `e` assumes what rank `e`'s device position copy (10 + e) promises,
/// after it by sync, and no other unit writes the rank's positions.
proof fn lemma_sampler_pres_src(codec: CodecId)
    ensures
        pres_ok(serve_flow(codec), 24),
{
    let fl = serve_flow(codec);
    lemma_serve_flow_split(codec, 24);
    lemma_serve_flow_split(codec, 10);
    lemma_serve_flow_split(codec, 11);
    lemma_quiet_but(codec, 46, 10);
    lemma_quiet_but(codec, 47, 11);
    lemma_long_fact(0);
    lemma_long_fact(1);
    assert(body_sync().contains((0nat, 12nat)));
    assert(body_sync().contains((1nat, 12nat)));
    assert(serve_sync().contains((10nat, 24nat)));
    assert(serve_sync().contains((11nat, 24nat)));
    assert(unit_pres(fl.units[24]) == sampler_pres());
    assert(pre_src_ok(fl, 24, sampler_pres()[0][0]));
    assert(pre_src_ok(fl, 24, sampler_pres()[1][0]));
}

/// The integer facts of unit `u` have their sources: each rank's position copy's promise for that
/// rank's sampler launch.
proof fn lemma_serve_pres(codec: CodecId, u: int)
    requires
        0 <= u < 27,
    ensures
        pres_ok(serve_flow(codec), u),
{
    if u == 24 {
        lemma_sampler_pres_src(codec);
    } else {
        lemma_no_pres(codec, u);
    }
}

/// **The serving plan's table passes the static check.**
pub proof fn lemma_serve_flow(codec: CodecId)
    ensures
        flow_ok(serve_flow(codec)),
{
    let fl = serve_flow(codec);
    lemma_serve_flow_ends(codec);
    assert forall|u: int, p: int|
        0 <= u < fl.units.len() && 0 <= p < fl.units[u].ports.len() implies #[trigger] port_ok(
        fl,
        u,
        p,
    ) by {
        lemma_serve_flow_unit(codec, u);
        lemma_serve_port_ok(codec, u, p);
    }
    assert forall|x: int| 0 <= x < fl.exit.len() implies #[trigger] src_ok(
        fl,
        fl.exit_srcs[x],
        fl.exit[x],
        fl.units.len() as int,
    ) by {
        lemma_serve_exit_ok(codec, x);
    }
    assert forall|u: int| 0 <= u < fl.units.len() implies #[trigger] pres_ok(fl, u) by {
        lemma_serve_pres(codec, u);
    }
    reveal(flow_ok);
}

} // verus!
