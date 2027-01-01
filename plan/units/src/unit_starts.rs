//! **What the unit check shows of a unit before anybody names its values** (`lemma_unit_starts`):
//! at every argument in the plan's frame and every memory in which the facts of the unit's first
//! event hold, its ports and outputs have their lengths, no two stored elements share a place, and
//! its first event writes no word by which an output finds its elements. A proof that gives a
//! unit's results by hand starts from it, since there is no run yet whose names it could take.
use crate::bindings::*;
#[cfg(verus_keep_ghost)]
use crate::counts::*;
use crate::unit::*;
use crate::unit_out::*;
use crate::unit_port::*;
use crate::unit_sound::*;
#[cfg(verus_keep_ghost)]
use crate::words::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::prefixes::{lemma_linear_prefix, prefix_of};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::graph::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Point `pt` of output `o` is element `pt[2]` of member `pt[1]` of what item `pt[0]` stores there,
/// a value of `len` elements.
// verus-lint: allow(no-new-open-spec): three ranges, which the caller of `lemma_unit_starts` reads
pub open spec fn point_in_value(h: Here, o: int, len: u64, pt: Point) -> bool {
    &&& pt.len() >= 3 && 0 <= pt[0] < h.n() && 0 <= pt[2] < len
    &&& match h.k.outputs[o].source {
        Operand::Input(p) => 0 <= pt[1] < member_count(h.m, h.args, h.k.inputs[p as int], pt[0]),
        Operand::Body(_) | Operand::Carry { .. } | Operand::Extended { .. } => pt[1] == 0,
    }
}

/// What an output stores has the length of its source's value.
// verus-lint: allow(no-new-open-spec): one match, which the caller of `lemma_unit_starts` reads
pub open spec fn source_len(k: KernelContract, l: UnitLens, o: int) -> u64 {
    match k.outputs[o].source {
        Operand::Input(p) => l.ports[p as int],
        Operand::Body(b) => l.body[b as int],
        Operand::Carry { .. } | Operand::Extended { .. } => l.outs[o],
    }
}

/// The unit's lengths are right where it starts.
#[verifier::opaque]
pub open spec fn starts_with(h: Here, l: UnitLens) -> bool {
    &&& leaves_covered(h, l) && outs_stored(h) && l.body.len() == h.k.body.len()
    &&& eval_affine(h.m, h.args, Seq::empty(), h.k.items) is Some
    &&& forall|b: int|
        0 <= b < h.k.body.len() ==> #[trigger] body_lens_ok(h.k, h.args, h.m, b, l.body[b])
    &&& forall|o: int, j: int|
        0 <= o < h.k.outputs.len() && 0 <= j < h.k.events.len() && ints_hold(
            h.k.events[j].int_pre,
            h.m,
            h.args,
        ) ==> #[trigger] out_quiet(h, o, views_write_bytes(h.m, h.args, h.k.events[j].writes))
    &&& forall|o: int, pt: Point|
        0 <= o < h.k.outputs.len() && #[trigger] point_ok(h.m, h.args, h.k.outputs[o].view, pt)
            ==> point_in_value(h, o, source_len(h.k, l, o), pt)
}

/// **The unit starts right** at every argument that its plan's frame admits and every memory in
/// which its first event's facts hold.
pub proof fn lemma_unit_starts(
    h: Here,
    q: (Deployment, nat),
    g: (LensData, FrameData),
    x: UnitParts,
) -> (l: UnitLens)
    requires
        unit_static_ok(h.w.operator_graph.nodes, h.w.operator_graph.kinds, g.0, g.1, x.k, x.b),
        h.k == x.k.den() && h.b == x.b.den(),
        args_ok(q.0, q.1, h.args) && q.0.plans[q.1 as int].frame == g.1.den(),
        h.k.events.len() > 0 ==> ints_hold(h.k.events[0].int_pre, h.m, h.args),
    ensures
        starts_with(h, l) && shape_ok(h.k, h.b) && lens_static(g.0, g.1, x.k, x.b, l),
{
    let (t, f) = g;
    reveal(unit_static_ok);
    let l = choose|l: UnitLens| #[trigger] lens_static(t, f, x.k, x.b, l);
    let y = UnitIn { a: FrameArgs { d: q.0, q: q.1, args: h.args, f }, k: x.k, b: x.b, n: l.n };
    assert(items_always(h.k, f.params@, l.n) && l.body.len() == h.k.body.len()) by {
        reveal(lens_static);
        reveal(lens_of);
        lemma_shape_ok(h.k, h.b);
    }
    lemma_at_entry(h, y);
    lemma_unit_in(h, y);
    lemma_leaves(h, y, t, l);
    lemma_unit_storage(h, y, t, l);
    assert(x.k.events@.len() > 0 && h.k.events.len() == x.k.events@.len()) by {
        reveal(ContractData::den);
    }
    assert(h.k.events[0] == x.k.events@[0].den()) by {
        reveal(ContractData::den);
    }
    assert(h.k.outputs.len() == x.k.outputs@.len() && h.k.outputs.len() == x.b.outputs@.len()) by {
        lemma_shape_ok(h.k, h.b);
        reveal(lists_match);
    }
    assert(h.k.body.len() == x.k.body@.len()) by {
        reveal(ContractData::den);
    }
    assert forall|b: int| 0 <= b < h.k.body.len() implies #[trigger] body_lens_ok(
        h.k,
        h.args,
        h.m,
        b,
        l.body[b],
    ) by {
        assert(body_always(h.k, f.params@, l.n, b, l.body[b])) by {
            reveal(lens_static);
        }
        reveal(body_always);
    }
    assert forall|o: int, j: int|
        0 <= o < h.k.outputs.len() && 0 <= j < h.k.events.len() && ints_hold(
            h.k.events[j].int_pre,
            h.m,
            h.args,
        ) implies #[trigger] out_quiet(
        h,
        o,
        views_write_bytes(h.m, h.args, h.k.events[j].writes),
    ) by {
        assert(h.k.events[j] == x.k.events@[j].den()) by {
            reveal(ContractData::den);
        }
        assert(out_fits(f, x.k, x.b, o, l.outs[o])) by {
            reveal(lens_static);
        }
        assert(y.runs(j, h.m) && y.writes(j, h.m) == views_write_bytes(
            h.m,
            h.args,
            h.k.events[j].writes,
        ));
        lemma_out_quiet(h, y, (o, l.outs[o], j), h.m);
    }
    assert forall|o: int, pt: Point|
        0 <= o < h.k.outputs.len() && #[trigger] point_ok(
            h.m,
            h.args,
            h.k.outputs[o].view,
            pt,
        ) implies point_in_value(h, o, source_len(h.k, l, o), pt) by {
        lemma_source_len(h, t, f, x, l, o);
        lemma_point_in_value(h, l, o, pt);
    }
    reveal(starts_with);
    l
}

/// An output's length is its source's: the plan names one node for both.
proof fn lemma_source_len(h: Here, t: LensData, f: FrameData, x: UnitParts, l: UnitLens, o: int)
    requires
        shape_ok(h.k, h.b) && h.k == x.k.den() && h.b == x.b.den(),
        lens_static(t, f, x.k, x.b, l) && 0 <= o < h.k.outputs.len(),
    ensures
        l.outs[o] == source_len(h.k, l, o),
{
    reveal(lens_static);
    reveal(lens_of);
    lemma_shape_ok(h.k, h.b);
    assert(output_follows(h.k, h.b, o));
    let outs = target_nodes(h.b.outputs);
    assert(outs[o] == h.b.outputs[o].node);
    match h.k.outputs[o].source {
        Operand::Input(p) => {
            assert(target_nodes(h.b.inputs)[p as int] == h.b.inputs[p as int].node);
        },
        Operand::Body(b) => {
            assert(h.b.body_nodes[b as int] == outs[o]);
        },
        Operand::Carry { .. } | Operand::Extended { .. } => {},
    }
}

/// An output has as many members of an item as its source.
proof fn lemma_as_many(h: Here, o: int, i: int)
    requires
        shape_ok(h.k, h.b) && source_free(h.k, o) && 0 <= o < h.k.outputs.len(),
    ensures
        member_count(h.m, h.args, h.out(o), i) == match h.k.outputs[o].source {
            Operand::Input(p) => member_count(h.m, h.args, h.k.inputs[p as int], i),
            Operand::Body(_) | Operand::Carry { .. } | Operand::Extended { .. } => 1,
        },
{
    lemma_no_pin();
    lemma_one(h.m, h.args, seq![i]);
}

/// A point of output `o` is of an item and of a member that the output has there, and that member
/// is as long as the output's value.
proof fn lemma_member_there(h: Here, l: UnitLens, o: int, pt: Point)
    requires
        leaves_covered(h, l) && 0 <= o < h.k.outputs.len(),
        point_ok(h.m, h.args, h.k.outputs[o].view, pt),
    ensures
        pt.len() >= 2 && 0 <= pt[0] < h.n(),
        0 <= pt[1] < member_count(h.m, h.args, h.out(o), pt[0]),
        member_len_defined(h.args, h.k.outputs[o].view, pt[0], pt[1]),
        member_len(h.args, h.k.outputs[o].view, pt[0], pt[1]) == l.outs[o],
        source_free(h.k, o),
{
    assert(out_covered(h, o, l.outs[o])) by {
        reveal(leaves_covered);
    }
    assert(port_lens_ok(h.k, h.args, h.m, h.out(o), l.outs[o]) && out_points(h, o) && source_free(
        h.k,
        o,
    )) by {
        reveal(out_covered);
    }
    assert(pt.len() >= 2 && 0 <= pt[0] < h.n() && 0 <= pt[1] < member_count(
        h.m,
        h.args,
        h.out(o),
        pt[0],
    )) by {
        reveal(out_points);
    }
    lemma_len_of_member(h.k, h.args, h.m, h.out(o), l.outs[o], pt[0], pt[1]);
}

/// The element of a point is below the length of its member.
proof fn lemma_element_below(m: Mem, args: Args, v: coral_spec::execution::memory::View, pt: Point)
    requires
        point_ok(m, args, v, pt) && v.rank >= 3 && v.bounds.len() == v.rank,
        member_len_defined(args, v, pt[0], pt[1]),
    ensures
        pt.len() == v.rank && 0 <= pt[2] < member_len(args, v, pt[0], pt[1]),
{
    let (q, bound) = (seq![pt[0], pt[1]], v.bounds[2]);
    assert(eval_linear(args, pt, bound) matches Some(n) && 0 <= pt[2] < n);
    assert(prefix_of(q, pt));
    lemma_linear_prefix(args, q, pt, bound);
}

/// `point_in_value`, of a point of output `o`.
proof fn lemma_point_in_value(h: Here, l: UnitLens, o: int, pt: Point)
    requires
        leaves_covered(h, l) && shape_ok(h.k, h.b) && 0 <= o < h.k.outputs.len(),
        point_ok(h.m, h.args, h.k.outputs[o].view, pt),
    ensures
        point_in_value(h, o, l.outs[o], pt),
{
    lemma_member_there(h, l, o, pt);
    assert(views_shaped(h.k) && output_follows(h.k, h.b, o)) by {
        lemma_shape_ok(h.k, h.b);
    }
    lemma_element_below(h.m, h.args, h.k.outputs[o].view, pt);
    lemma_one(h.m, h.args, seq![pt[0]]);
    lemma_no_pin();
}

} // verus!
