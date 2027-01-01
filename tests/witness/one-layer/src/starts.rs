//! **A unit that the plan's own check passed starts as a written-down result needs**
//! (`lemma_starts_right`), and its inputs have the lengths of its ports (`lemma_input_lens`): at
//! every argument that the plan's frame admits, and from every memory in which the unit's facts
//! hold.
use super::bytes::*;
use super::met::*;
use super::rows::*;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::counts::{lemma_len_of_member, port_lens_ok, body_lens_ok};
use coral_plan_units::unit::UnitLens;
use coral_plan_units::unit_out::*;
use coral_plan_units::unit_port::*;
use coral_plan_units::unit_sound::*;
use coral_plan_units::unit_starts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The outputs lie apart, where each is written at its own places.
proof fn lemma_outputs_apart(h: Here, l: UnitLens)
    requires
        starts_with(h, l) && formed(h.k) && outputs_written(h.k, h.args, h.m),
        facts_there(h.k, h.args, h.m) && all_rows(h.k) is None,
    ensures
        apart(h.m, h.args, out_views(h.k)),
{
    let (k, vs) = (h.k, out_views(h.k));
    reveal(starts_with);
    assert(apart(h.m, h.args, vs)) by {
        reveal(outs_stored);
        assert forall|o: int| 0 <= o < vs.len() implies #[trigger] plain(vs[o]) by {
            reveal(formed);
            assert(plain(k.outputs[o].view));
        }
        assert forall|o: int| 0 <= o < vs.len() implies view_injective(
            h.m,
            h.args,
            #[trigger] vs[o],
        ) && view_defined(h.m, h.args, vs[o]) by {
            assert(vs[o] == k.outputs[o].view);
        }
        assert forall|a: int, b: int|
            0 <= a < vs.len() && 0 <= b < vs.len() && a != b implies views_separate(
            h.m,
            h.args,
            #[trigger] vs[a],
            #[trigger] vs[b],
        ) by {
            assert(vs[a] == k.outputs[a].view && vs[b] == k.outputs[b].view);
        }
        assert forall|o: int| 0 <= o < vs.len() implies all_bytes(h.m, h.args, vs).disjoint(
            view_index_words(h.args, #[trigger] vs[o]),
        ) by {
            let e = k.events.len() - 1;
            let z = views_write_bytes(h.m, h.args, k.events[e].writes);
            assert(k.events.len() >= 1) by {
                reveal(formed);
            }
            assert(ints_hold(k.events[e].int_pre, h.m, h.args));
            assert(out_quiet(h, o, z));
            reveal(out_quiet);
            assert forall|x: Addr| #[trigger]
                all_bytes(h.m, h.args, vs).contains(x) implies !view_index_words(
                h.args,
                vs[o],
            ).contains(x) by {
                assert(z.contains(x));
                assert(vs[o] == k.outputs[o].view);
                assert(view_words(h.args, k.outputs[o].view, h.b.outputs[o]).disjoint(z));
                assert(!view_words(h.args, k.outputs[o].view, h.b.outputs[o]).contains(x));
            }
        }
        reveal(apart);
    }
}

/// **The outputs lie apart, hold no word that finds one of them, and each of their points is an
/// element of what they store.**
pub proof fn lemma_starts_right(h: Here, l: UnitLens, ps: Seq<Ivl>)
    requires
        starts_with(h, l) && formed(h.k),
        all_rows(h.k) is None ==> outputs_written(h.k, h.args, h.m),
        rows_reach(h.k, ps) && params_in(h.args, ps) && rows_placed(h.k, h.args),
        facts_there(h.k, h.args, h.m),
    ensures
        starts_right(h.k, h.args, h.m),
{
    let (k, vs) = (h.k, out_views(h.k));
    reveal(starts_with);
    assert(rows_formed(k)) by {
        reveal(formed);
    }
    lemma_rows_there(k, ps, h.args);
    if let Some(w) = all_rows(k) {
        lemma_rows_apart(h.m, h.args, w);
        lemma_rows_written(h.m, h.args, w);
        assert(k.events.last().writes =~= seq![w]);
    } else {
        lemma_outputs_apart(h, l);
    }
    assert forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(
            h.m,
            h.args,
            k.outputs[o].view,
            pt,
        ) implies point_fits(k, h.args, h.m, k.outputs[o], pt) by {
        assert(point_in_value(h, o, source_len(k, l, o), pt));
        assert(plain_operand(k, k.outputs[o].source, k.body.len() as int)) by {
            reveal(formed);
        }
        match k.outputs[o].source {
            Operand::Input(p) => {
                assert(port_covered(h, p as int, l.ports[p as int])) by {
                    reveal(leaves_covered);
                    assert(l.ports[p as int] >= 1);
                }
                reveal(port_covered);
                lemma_len_of_member(
                    k,
                    h.args,
                    h.m,
                    k.inputs[p as int],
                    l.ports[p as int],
                    pt[0],
                    pt[1],
                );
            },
            Operand::Body(b) => {
                assert(body_lens_ok(k, h.args, h.m, b as int, l.body[b as int]));
                reveal(body_lens_ok);
                assert(body_len(h.m, h.args, k, pt[0], b as int) == Some(l.body[b as int] as int));
            },
            Operand::Carry { .. } | Operand::Extended { .. } => {},
        }
    }
    reveal(starts_right);
}

/// **An item's inputs have the lengths of the ports**, and as many members as the contract counts.
pub proof fn lemma_input_lens(cx: CodecEnv, h: Here, l: UnitLens, i: int)
    requires
        starts_with(h, l) && 0 <= i < h.n(),
        item_inputs(cx, h.m, h.args, h.k, i) is Some,
    ensures
        ({
            let ins = item_inputs(cx, h.m, h.args, h.k, i)->0;
            &&& ins.len() == h.k.inputs.len()
            &&& forall|p: int|
                0 <= p < ins.len() ==> (#[trigger] ins[p]).len() == member_count(
                    h.m,
                    h.args,
                    h.k.inputs[p],
                    i,
                )
            &&& forall|p: int, j: int|
                0 <= p < ins.len() && 0 <= j < ins[p].len() ==> (#[trigger] ins[p][j]).len()
                    == l.ports[p]
        }),
{
    reveal(starts_with);
    let ins = item_inputs(cx, h.m, h.args, h.k, i)->0;
    assert forall|p: int, j: int| 0 <= p < ins.len() && 0 <= j < ins[p].len() implies (
    #[trigger] ins[p][j]).len() == l.ports[p] by {
        let q = h.k.inputs[p];
        assert(port_tensors(cx, h.m, h.args, q, i) is Some);
        assert(member_tensor(cx, h.m, h.args, q, i, j) is Some);
        assert(port_covered(h, p, l.ports[p])) by {
            reveal(leaves_covered);
            assert(l.ports[p] >= 1);
        }
        reveal(port_covered);
        lemma_len_of_member(h.k, h.args, h.m, q, l.ports[p], i, j);
    }
    assert forall|p: int| 0 <= p < ins.len() implies (#[trigger] ins[p]).len() == member_count(
        h.m,
        h.args,
        h.k.inputs[p],
        i,
    ) by {
        assert(port_tensors(cx, h.m, h.args, h.k.inputs[p], i) is Some);
    }
}

} // verus!
