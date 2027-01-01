//! The unit check is sound: a unit that passes (`unit::unit_static_ok`) satisfies the core's
//! `binding_ok` at its entry, and never writes an index word it reads (`words_stable`), at every
//! record the core admits (`lemma_unit_sound`).
//!
//! `binding_ok` has two halves. What each item names, step by step, is the record's
//! (`invocation_names_ok`); the rest is the plan's, and comes from the check. A unit may load index
//! words (page tables, query starts, picks), so its counts and points depend on memory: the proof
//! takes that the unit's integer facts hold where its events run, and shows that no event writes a
//! word the unit loads.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use crate::bind_graph::*;
use crate::bindings::*;
#[cfg(verus_keep_ghost)]
use crate::carry_forms::*;
use crate::counts::*;
use coral_plan_analysis::coverage::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::defined::*;
use coral_graph_rewrites::derived::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::target_free;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::cells_in; // the core's certify has another one
use coral_plan_analysis::inside::*;
use coral_plan_ir::place::*;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use crate::window_read::last_members;
use crate::unit::*;
use crate::own_terms::*;
use crate::unit_out::*;
use crate::unit_pairs::*;
use crate::unit_pick::*;
use crate::port_points::*;
use crate::unit_port::*;
use crate::words::*;
#[cfg(verus_keep_ghost)]
use crate::paged_read::one_point;
use coral_plan_ir::facts::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// One unit at one memory: what the core's clauses about a unit read.
pub struct Here {
    /// The run's graph, steps and values.
    pub w: EvaluationContext,
    /// The unit's contract.
    pub k: KernelContract,
    /// Its binding.
    pub b: Binding,
    /// The step's arguments.
    pub args: Args,
    /// The step each item key names.
    pub names: Names,
    /// The memory.
    pub m: Mem,
}

impl Here {
    /// The unit's item count.
    // verus-lint: allow(no-new-open-spec): a name for the item count at entry
    pub open spec fn n(self) -> int {
        item_count(self.m, self.args, self.k)
    }

    /// Body node `bi`'s value at item `i`.
    // verus-lint: allow(no-new-open-spec): a name for one core term
    pub open spec fn body(self, i: int, bi: int) -> Option<ValueId> {
        body_value_id(self.m, self.args, self.names, self.b, i, bi)
    }

    /// The value of member `j` of port `p` at item `i`.
    // verus-lint: allow(no-new-open-spec): a name for one core term
    pub open spec fn member(self, p: int, i: int, j: int) -> Option<ValueId> {
        member_id(self.m, self.args, self.names, self.b.inputs[p], i, j)
    }

    /// The values output `o` stores for item `i`.
    // verus-lint: allow(no-new-open-spec): a name for one core term
    pub open spec fn stored(self, o: int, i: int) -> Seq<Option<ValueId>> {
        output_member_ids(self.m, self.args, self.names, self.k, self.b, o, i)
    }

    /// Output `o` as a port.
    // verus-lint: allow(no-new-open-spec): a name for one core term
    pub open spec fn out(self, o: int) -> Port {
        port(self.k.outputs[o].view, out_members(self.k, o))
    }
}

/// Every body value and every port member of every item has a name (`invocation_names_ok` gives
/// it).
#[verifier::opaque]
pub open spec fn names_known(h: Here) -> bool {
    &&& forall|i: int, bi: int|
        0 <= i < h.n() && 0 <= bi < h.k.body.len() ==> #[trigger] h.body(i, bi) is Some
    &&& forall|i: int, p: int, j: int|
        0 <= i < h.n() && 0 <= p < h.k.inputs.len() && 0 <= j < member_count(
            h.m,
            h.args,
            h.k.inputs[p],
            i,
        ) ==> #[trigger] h.member(p, i, j) is Some
}

// ---------------------------------------------------------------- One port
/// `one` is 1 everywhere.
pub proof fn lemma_one(m: Mem, args: Args, pt: Point)
    ensures
        eval_affine(m, args, pt, one()) == Some(1int),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// Every port and output is covered, with the lengths `l`.
#[verifier::opaque]
pub open spec fn leaves_covered(h: Here, l: UnitLens) -> bool {
    &&& h.b.inputs.len() == h.k.inputs.len() && h.b.outputs.len() == h.k.outputs.len()
    &&& forall|p: int|
        0 <= p < h.k.inputs.len() ==> #[trigger] l.ports[p] >= 1 && port_covered(h, p, l.ports[p])
    &&& forall|o: int| 0 <= o < h.k.outputs.len() ==> out_covered(h, o, #[trigger] l.outs[o])
}

/// A member of a covered port has the length of the value it names.
proof fn lemma_member_len(h: Here, t: LensData, l: UnitLens, at: (int, int, int))
    requires
        lens_table(h.w.operator_graph, t),
        lens_of(t, target_nodes(h.b.inputs), l.ports),
        leaves_covered(h, l),
        names_known(h),
        0 <= at.0 < h.n() && 0 <= at.1 < h.k.inputs.len() && 0 <= at.2 < member_count(
            h.m,
            h.args,
            h.k.inputs[at.1],
            at.0,
        ),
    ensures
        member_len_defined(h.args, h.k.inputs[at.1].view, at.0, at.2),
        h.member(at.1, at.0, at.2) matches Some(id) && member_len(
            h.args,
            h.k.inputs[at.1].view,
            at.0,
            at.2,
        ) == (h.w.operator_graph.lens)(id) && member_len(h.args, h.k.inputs[at.1].view, at.0, at.2)
            > 0,
{
    let (i, p, j) = at;
    reveal(leaves_covered);
    assert(l.ports[p] >= 1 && port_covered(h, p, l.ports[p]));
    assert(port_lens_ok(h.k, h.args, h.m, h.k.inputs[p], l.ports[p])) by {
        reveal(port_covered);
    }
    assert(member_len_defined(h.args, h.k.inputs[p].view, i, j) && member_len(
        h.args,
        h.k.inputs[p].view,
        i,
        j,
    ) == l.ports[p]) by {
        lemma_len_of_member(h.k, h.args, h.m, h.k.inputs[p], l.ports[p], i, j);
    }
    assert(h.member(p, i, j) is Some) by {
        reveal(names_known);
    }
    let id = h.member(p, i, j)->Some_0;
    assert(target_nodes(h.b.inputs)[p] == h.b.inputs[p].node);
    assert(t.listed(id.node) && l.ports[p] == t.at(id.node)) by {
        reveal(lens_of);
    }
    reveal(lens_table);
}

proof fn lemma_cover_ports(h: Here, t: LensData, l: UnitLens)
    requires
        lens_table(h.w.operator_graph, t),
        lens_of(t, target_nodes(h.b.inputs), l.ports),
        leaves_covered(h, l),
        names_known(h),
    ensures
        cover_ports(h.w, h.k, h.b, h.args, h.names, h.m),
{
    let (m, args, k) = (h.m, h.args, h.k);
    assert forall|i: int, p: int, j: int, e: int|
        0 <= i < h.n() && 0 <= p < k.inputs.len() && 0 <= j < member_count(m, args, k.inputs[p], i)
            && 0 <= e < member_len(args, k.inputs[p].view, i, j) implies #[trigger] has_point(
        m,
        args,
        k.inputs[p].view,
        i,
        j,
        e,
    ) by {
        assert(port_covered(h, p, l.ports[p])) by {
            reveal(leaves_covered);
        }
        reveal(port_covered);
    }
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, h.names, h.b.inputs[p], i, j)]
        0 <= i < h.n() && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies match member_id(m, args, h.names, h.b.inputs[p], i, j) {
        Some(id) => member_len(args, k.inputs[p].view, i, j) == (h.w.operator_graph.lens)(id)
            && member_len(args, k.inputs[p].view, i, j) > 0,
        None => false,
    } by {
        lemma_member_len(h, t, l, (i, p, j));
    }
    reveal(cover_ports);
}

proof fn lemma_cover_body(h: Here, t: LensData, bl: Seq<u64>)
    requires
        lens_table(h.w.operator_graph, t),
        lens_of(t, h.b.body_nodes, bl),
        h.b.body_nodes.len() == h.k.body.len(),
        forall|bi: int|
            0 <= bi < h.k.body.len() ==> #[trigger] body_lens_ok(h.k, h.args, h.m, bi, bl[bi]),
        names_known(h),
    ensures
        cover_body(h.w, h.k, h.b, h.args, h.names, h.m),
{
    reveal(body_lens_ok);
    reveal(lens_of);
    reveal(lens_table);
    reveal(names_known);
    reveal(cover_body);
    assert forall|i: int, bi: int|
        #![trigger body_value_id(h.m, h.args, h.names, h.b, i, bi)]
        0 <= i < h.n() && 0 <= bi < h.k.body.len() implies match body_value_id(
        h.m,
        h.args,
        h.names,
        h.b,
        i,
        bi,
    ) {
        Some(id) => body_len(h.m, h.args, h.k, i, bi) == Some((h.w.operator_graph.lens)(id) as int),
        None => false,
    } by {
        assert(body_lens_ok(h.k, h.args, h.m, bi, bl[bi]));
        assert(body_len(h.m, h.args, h.k, i, bi) == Some(bl[bi] as int));
        assert(h.body(i, bi) is Some);
        let id = h.body(i, bi)->Some_0;
        assert(t.listed(id.node));
    }
}

/// `id` names a value of node `n`.
// verus-lint: allow(no-new-open-spec): one line; its two uses need both halves
pub open spec fn named_at(id: Option<ValueId>, n: GraphNodeId) -> bool {
    id is Some && id->Some_0.node == n
}

/// Output `o` stores one value a member, and each has a name at the node the output is bound to.
proof fn lemma_out_members(h: Here, o: int, i: int)
    requires
        0 <= o < h.k.outputs.len(),
        output_follows(h.k, h.b, o),
        source_free(h.k, o),
        0 <= i < h.n(),
        names_known(h),
        members_defined(h.m, h.args, h.out(o), i),
    ensures
        h.stored(o, i).len() == member_count(h.m, h.args, h.out(o), i),
        forall|j: int|
            0 <= j < h.stored(o, i).len() ==> named_at(
                #[trigger] h.stored(o, i)[j],
                h.b.outputs[o].node,
            ),
{
    reveal(names_known);
    lemma_no_pin();
    reveal(pin_eval);
    match h.k.outputs[o].source {
        Operand::Body(bi) => {
            lemma_one(h.m, h.args, seq![i]);
            assert(h.body(i, bi as int) is Some);
        },
        Operand::Input(p) => {
            assert forall|j: int| 0 <= j < h.stored(o, i).len() implies named_at(
                #[trigger] h.stored(o, i)[j],
                h.b.outputs[o].node,
            ) by {
                assert(h.member(p as int, i, j) is Some);
            }
        },
        Operand::Carry { .. } | Operand::Extended { .. } => {},
    }
}

/// The members of output `o` at item `i` have the lengths of the values they store.
proof fn lemma_out_lens(h: Here, t: LensData, l: UnitLens, o: int, i: int)
    requires
        lens_table(h.w.operator_graph, t),
        lens_of(t, target_nodes(h.b.outputs), l.outs),
        output_follows(h.k, h.b, o),
        leaves_covered(h, l),
        0 <= o < h.k.outputs.len(),
        0 <= i < h.n(),
        names_known(h),
    ensures
        h.stored(o, i).len() == member_count(h.m, h.args, h.out(o), i),
        forall|j: int|
            0 <= j < h.stored(o, i).len() ==> #[trigger] member_len_defined(
                h.args,
                h.k.outputs[o].view,
                i,
                j,
            ),
        forall|j: int|
            0 <= j < h.stored(o, i).len() ==> match #[trigger] h.stored(o, i)[j] {
                Some(id) => member_len(h.args, h.k.outputs[o].view, i, j) == (
                h.w.operator_graph.lens)(id),
                None => false,
            },
{
    let q = h.out(o);
    assert(out_covered(h, o, l.outs[o])) by {
        reveal(leaves_covered);
    }
    assert(port_lens_ok(h.k, h.args, h.m, q, l.outs[o]) && source_free(h.k, o)) by {
        reveal(out_covered);
    }
    assert(members_defined(h.m, h.args, q, i)) by {
        reveal(port_lens_ok);
    }
    lemma_out_members(h, o, i);
    assert forall|j: int| 0 <= j < h.stored(o, i).len() implies #[trigger] member_len_defined(
        h.args,
        h.k.outputs[o].view,
        i,
        j,
    ) && member_len(h.args, h.k.outputs[o].view, i, j) == l.outs[o] by {
        reveal(port_lens_ok);
        assert(member_len_defined(h.args, q.view, i, j));
    }
    assert forall|j: int| 0 <= j < h.stored(o, i).len() implies match #[trigger] h.stored(o, i)[j] {
        Some(id) => member_len(h.args, h.k.outputs[o].view, i, j) == (h.w.operator_graph.lens)(id),
        None => false,
    } by {
        assert(member_len_defined(h.args, h.k.outputs[o].view, i, j));
        assert(named_at(h.stored(o, i)[j], h.b.outputs[o].node));
        let id = h.stored(o, i)[j]->Some_0;
        assert(o < h.b.outputs.len()) by {
            reveal(leaves_covered);
        }
        assert(target_nodes(h.b.outputs)[o] == h.b.outputs[o].node);
        assert(t.listed(id.node) && l.outs[o] == t.at(id.node)) by {
            reveal(lens_of);
        }
        reveal(lens_table);
    }
}

/// What `cover_outputs` says of output `o` at item `i`.
proof fn lemma_out_at(h: Here, t: LensData, l: UnitLens, o: int)
    requires
        lens_table(h.w.operator_graph, t),
        lens_of(t, target_nodes(h.b.outputs), l.outs),
        output_follows(h.k, h.b, o),
        leaves_covered(h, l),
        names_known(h),
        0 <= o < h.k.outputs.len(),
    ensures
        out_points(h, o),
        forall|i: int|
            0 <= i < h.n() ==> (#[trigger] h.stored(o, i)).len() == member_count(
                h.m,
                h.args,
                h.out(o),
                i,
            ),
        forall|i: int, j: int|
            0 <= i < h.n() && 0 <= j < h.stored(o, i).len() ==> #[trigger] member_len_defined(
                h.args,
                h.k.outputs[o].view,
                i,
                j,
            ),
        forall|i: int, j: int|
            0 <= i < h.n() && 0 <= j < h.stored(o, i).len() ==> match #[trigger] h.stored(o, i)[j] {
                Some(id) => member_len(h.args, h.k.outputs[o].view, i, j) == (
                h.w.operator_graph.lens)(id),
                None => false,
            },
{
    assert(out_points(h, o)) by {
        assert(out_covered(h, o, l.outs[o])) by {
            reveal(leaves_covered);
        }
        reveal(out_covered);
    }
    assert forall|i: int| 0 <= i < h.n() implies (#[trigger] h.stored(o, i)).len() == member_count(
        h.m,
        h.args,
        h.out(o),
        i,
    ) by {
        lemma_out_lens(h, t, l, o, i);
    }
    assert forall|i: int, j: int|
        0 <= i < h.n() && 0 <= j < h.stored(o, i).len() implies #[trigger] member_len_defined(
        h.args,
        h.k.outputs[o].view,
        i,
        j,
    ) by {
        lemma_out_lens(h, t, l, o, i);
    }
    assert forall|i: int, j: int|
        0 <= i < h.n() && 0 <= j < h.stored(o, i).len() implies match #[trigger] h.stored(o, i)[j] {
        Some(id) => member_len(h.args, h.k.outputs[o].view, i, j) == (h.w.operator_graph.lens)(id),
        None => false,
    } by {
        lemma_out_lens(h, t, l, o, i);
    }
}

proof fn lemma_cover_outputs(h: Here, t: LensData, l: UnitLens)
    requires
        lens_table(h.w.operator_graph, t),
        lens_of(t, target_nodes(h.b.outputs), l.outs),
        forall|o: int| 0 <= o < h.k.outputs.len() ==> #[trigger] output_follows(h.k, h.b, o),
        leaves_covered(h, l),
        names_known(h),
    ensures
        cover_outputs(h.w, h.k, h.b, h.args, h.names, h.m),
{
    let (w, k, b, args, names, m) = (h.w, h.k, h.b, h.args, h.names, h.m);
    assert forall|o: int, i: int, j: int, e: int|
        0 <= o < k.outputs.len() && k.outputs[o].source is Body && 0 <= i < h.n() && live_at(
            m,
            args,
            k.outputs[o],
            i,
        ) && 0 <= j < output_member_ids(m, args, names, k, b, o, i).len() && 0 <= e < member_len(
            args,
            k.outputs[o].view,
            i,
            j,
        ) implies #[trigger] has_point(m, args, k.outputs[o].view, i, j, e) by {
        assert(output_follows(k, b, o));
        lemma_out_at(h, t, l, o);
        assert(h.stored(o, i).len() == member_count(m, args, h.out(o), i));
        lemma_out_element(h, o, i, j, e);
    }
    assert forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(
            m,
            args,
            k.outputs[o].view,
            pt,
        ) implies pt.len() >= 2 && 0 <= pt[0] < h.n() && 0 <= pt[1] < output_member_ids(
        m,
        args,
        names,
        k,
        b,
        o,
        pt[0],
    ).len() by {
        assert(output_follows(k, b, o));
        lemma_out_at(h, t, l, o);
        lemma_out_point(h, o, pt);
        assert(h.stored(o, pt[0]).len() == member_count(m, args, h.out(o), pt[0]));
    }
    assert forall|o: int, i: int, j: int|
        0 <= o < k.outputs.len() && 0 <= i < h.n() && 0 <= j < output_member_ids(
            m,
            args,
            names,
            k,
            b,
            o,
            i,
        ).len() implies #[trigger] member_len_defined(args, k.outputs[o].view, i, j) by {
        assert(output_follows(k, b, o));
        lemma_out_at(h, t, l, o);
        assert(0 <= j < h.stored(o, i).len());
    }
    assert forall|o: int, i: int|
        #![trigger output_member_ids(m, args, names, k, b, o, i)]
        0 <= o < k.outputs.len() && 0 <= i < h.n() implies {
        &&& forall|j: int|
            #![trigger output_member_ids(m, args, names, k, b, o, i)[j]]
            0 <= j < output_member_ids(m, args, names, k, b, o, i).len()
                ==> match output_member_ids(m, args, names, k, b, o, i)[j] {
                Some(id) => member_len(args, k.outputs[o].view, i, j) == (w.operator_graph.lens)(
                    id,
                ),
                None => false,
            }
    } by {
        assert(output_follows(k, b, o));
        lemma_out_at(h, t, l, o);
        assert(h.stored(o, i) == output_member_ids(m, args, names, k, b, o, i));
    }
    reveal(cover_outputs);
}

/// Live term `q` of output `o`, from `leaves_covered`.
proof fn lemma_live_at(h: Here, l: UnitLens, o: int, q: int)
    requires
        leaves_covered(h, l),
        0 <= o < h.k.outputs.len() && 0 <= q < h.k.outputs[o].live.len(),
    ensures
        match h.k.outputs[o].pin.get() {
            None => affine_dims_below(h.k.outputs[o].live[q], 1),
            Some(_) => affine_pinned(h.k.outputs[o].live[q], 1),
        },
        q < h.k.outputs[o].view.guards.len() && h.k.outputs[o].view.guards[q]
            == h.k.outputs[o].live[q],
        forall|i: int|
            0 <= i < h.n() ==> (#[trigger] live_eval(
                h.m,
                h.args,
                h.k.outputs[o],
                h.k.outputs[o].live[q],
                i,
            )) is Some,
{
    assert(out_covered(h, o, l.outs[o])) by {
        reveal(leaves_covered);
    }
    assert(live_ok(h, o, q)) by {
        reveal(out_covered);
    }
    reveal(live_ok);
}

/// The outputs' live terms have the core's form and evaluate.
proof fn lemma_live(h: Here, l: UnitLens)
    requires
        leaves_covered(h, l),
    ensures
        live_shaped(h.k),
        forall|i: int, o: int, q: int|
            0 <= i < h.n() && 0 <= o < h.k.outputs.len() && 0 <= q < h.k.outputs[o].live.len() ==> (
            #[trigger] live_eval(h.m, h.args, h.k.outputs[o], h.k.outputs[o].live[q], i)) is Some,
{
    let k = h.k;
    assert forall|o: int, q: int|
        #![trigger k.outputs[o].live[q]]
        0 <= o < k.outputs.len() && 0 <= q < k.outputs[o].live.len() implies {
        &&& (match k.outputs[o].pin.get() {
            None => affine_dims_below(k.outputs[o].live[q], 1),
            Some(_) => affine_pinned(k.outputs[o].live[q], 1),
        })
        &&& q < k.outputs[o].view.guards.len()
        &&& k.outputs[o].view.guards[q] == k.outputs[o].live[q]
    } by {
        lemma_live_at(h, l, o, q);
    }
    assert(live_shaped(k)) by {
        reveal(live_shaped);
    }
    assert forall|i: int, o: int, q: int|
        0 <= i < h.n() && 0 <= o < k.outputs.len() && 0 <= q < k.outputs[o].live.len() implies (
    #[trigger] live_eval(h.m, h.args, k.outputs[o], k.outputs[o].live[q], i)) is Some by {
        lemma_live_at(h, l, o, q);
    }
}

/// Every port that is covered has a member count at every item.
proof fn lemma_members_defined(h: Here, l: UnitLens)
    requires
        leaves_covered(h, l),
    ensures
        forall|i: int, p: int|
            0 <= i < h.n() && 0 <= p < h.k.inputs.len() ==> #[trigger] members_defined(
                h.m,
                h.args,
                h.k.inputs[p],
                i,
            ),
{
    assert forall|i: int, p: int|
        0 <= i < h.n() && 0 <= p < h.k.inputs.len() implies #[trigger] members_defined(
        h.m,
        h.args,
        h.k.inputs[p],
        i,
    ) by {
        assert(port_covered(h, p, l.ports[p])) by {
            reveal(leaves_covered);
        }
        reveal(port_covered);
        reveal(port_lens_ok);
    }
}

/// `coverage_ok` from its parts.
proof fn lemma_coverage(h: Here, t: LensData, l: UnitLens)
    requires
        lens_table(h.w.operator_graph, t),
        shape_ok(h.k, h.b),
        lens_of(t, h.b.body_nodes, l.body),
        lens_of(t, target_nodes(h.b.inputs), l.ports),
        lens_of(t, target_nodes(h.b.outputs), l.outs),
        eval_affine(h.m, h.args, Seq::empty(), h.k.items) matches Some(n) && n >= 0,
        forall|bi: int|
            0 <= bi < h.k.body.len() ==> #[trigger] body_lens_ok(h.k, h.args, h.m, bi, l.body[bi]),
        leaves_covered(h, l),
        names_known(h),
        forall|i: int, bi: int, a: int|
            0 <= i < h.n() && 0 <= bi < h.k.body.len() && 0 <= a < h.k.body[bi].args.len()
                && h.k.body[bi].args[a] is Extended ==> #[trigger] operand_defined(
                h.m,
                h.args,
                h.k,
                h.k.body[bi].args[a],
                i,
            ),
    ensures
        coverage_ok(h.w, h.k, h.b, h.args, h.names, h.m),
{
    let k = h.k;
    lemma_shape_ok(k, h.b);
    lemma_cover_ports(h, t, l);
    lemma_cover_body(h, t, l.body);
    lemma_cover_outputs(h, t, l);
    lemma_live(h, l);
    lemma_members_defined(h, l);
    assert forall|i: int, p: int, j: int|
        0 <= i < h.n() && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            h.m,
            h.args,
            k.inputs[p],
            i,
        ) implies #[trigger] member_len_defined(h.args, k.inputs[p].view, i, j) by {
        lemma_member_len(h, t, l, (i, p, j));
    }
    assert forall|i: int, bi: int, a: int|
        0 <= i < h.n() && 0 <= bi < k.body.len() && 0 <= a
            < k.body[bi].args.len() implies #[trigger] operand_defined(
        h.m,
        h.args,
        k,
        k.body[bi].args[a],
        i,
    ) by {
        assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] members_defined(
            h.m,
            h.args,
            k.inputs[p],
            i,
        ) by {}
        if !(k.body[bi].args[a] is Extended) {
            lemma_carry_defined(h, bi, a, i);
        }
    }
    assert(counts_defined(k, h.args, h.m)) by {
        reveal(counts_defined);
    }
    reveal(coverage_ok);
}

// ---------------------------------------------------------------- Index words
/// A term with no index word reads none.
pub proof fn lemma_affine_reads_none(args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 0,
    ensures
        affine_reads(args, pt, a) == ISet::<Addr>::empty(),
{
    reveal(affine_reads);
    assert(affine_reads(args, pt, a) =~= ISet::<Addr>::empty());
}

/// The words of the unit's counts, one list at a time, miss the writes `z`.
#[verifier::opaque]
pub open spec fn counts_quiet(h: Here, z: ISet<Addr>) -> bool {
    &&& h.k.items.words.len() == 0
    &&& forall|bi: int| 0 <= bi < h.k.body.len() ==> (#[trigger] h.k.body[bi]).len.words.len() == 0
    &&& forall|i: int|
        0 <= i < h.n() ==> (#[trigger] item_reads(h.args, h.b.item_group, i)).disjoint(z)
    &&& forall|i: int|
        0 <= i < h.n() ==> (#[trigger] item_reads(h.args, h.b.item_index, i)).disjoint(z)
}

/// The key, the item count and the body lengths are quiet.
proof fn lemma_counts_quiet(h: Here, x: UnitIn, j: int, m: Mem)
    requires
        x.at(h),
        counts_kept(x.a.f, x.k, x.b),
        x.runs(j, m),
    ensures
        counts_quiet(h, x.writes(j, m)),
{
    lemma_unit_in(h, x);
    reveal(counts_kept);
    reveal(counts_quiet);
    let items = x.k.items.den();
    assert(h.k.items == items && h.k.body.len() == x.k.body@.len() && forall|bi: int|
        0 <= bi < x.k.body@.len() ==> #[trigger] h.k.body[bi] == x.k.body@[bi].den()) by {
        reveal(ContractData::den);
    }
    assert(eval_affine(h.m, h.args, Seq::empty(), items) == eval_linear(
        h.args,
        Seq::empty(),
        items.linear,
    )) by {
        reveal_with_fuel(sum_words, 1);
    }
    assert forall|i: int| 0 <= i < h.n() implies (#[trigger] item_reads(
        h.args,
        h.b.item_group,
        i,
    )).disjoint(x.writes(j, m)) by {
        lemma_item_term_quiet(x.a, m, x.k.events@, j, items.linear, x.b.item_group, i);
    }
    assert forall|i: int| 0 <= i < h.n() implies (#[trigger] item_reads(
        h.args,
        h.b.item_index,
        i,
    )).disjoint(x.writes(j, m)) by {
        lemma_item_term_quiet(x.a, m, x.k.events@, j, items.linear, x.b.item_index, i);
    }
    assert forall|bi: int| 0 <= bi < h.k.body.len() implies (
    #[trigger] h.k.body[bi]).len.words.len() == 0 by {
        assert(x.k.body@[bi].len.words@.len() == 0);
    }
}

/// The key's words and the body lengths', for every item.
proof fn lemma_key_words(h: Here, z: ISet<Addr>)
    requires
        counts_quiet(h, z),
    ensures
        forall|x: Addr| #[trigger]
            affine_reads(h.args, Seq::empty(), h.k.items).contains(x) ==> !z.contains(x),
        forall|i: int, x: Addr|
            0 <= i < h.n() && #[trigger] item_reads(h.args, h.b.item_group, i).contains(x)
                ==> !z.contains(x),
        forall|i: int, x: Addr|
            0 <= i < h.n() && #[trigger] item_reads(h.args, h.b.item_index, i).contains(x)
                ==> !z.contains(x),
        forall|i: int, bi: int, x: Addr|
            0 <= bi < h.k.body.len() ==> !#[trigger] item_reads(
                h.args,
                h.k.body[bi].len,
                i,
            ).contains(x),
{
    reveal(counts_quiet);
    lemma_affine_reads_none(h.args, Seq::empty(), h.k.items);
    assert forall|i: int, bi: int, x: Addr| 0 <= bi < h.k.body.len() implies !#[trigger] item_reads(
        h.args,
        h.k.body[bi].len,
        i,
    ).contains(x) by {
        lemma_affine_reads_none(h.args, seq![i], h.k.body[bi].len);
    }
}

/// The words of every port's count and of every output's live terms.
proof fn lemma_leaf_words(h: Here, l: UnitLens, z: ISet<Addr>)
    requires
        leaves_covered(h, l),
        forall|p: int| 0 <= p < h.k.inputs.len() ==> #[trigger] port_quiet(h, p, z),
        forall|o: int| 0 <= o < h.k.outputs.len() ==> #[trigger] out_quiet(h, o, z),
    ensures
        forall|i: int, p: int, x: Addr|
            0 <= i < h.n() && 0 <= p < h.k.inputs.len() && #[trigger] pin_reads(
                h.args,
                h.k.inputs[p].pin,
                i,
                h.k.inputs[p].members,
            ).contains(x) ==> !z.contains(x),
        forall|i: int, o: int, q: int, x: Addr|
            0 <= i < h.n() && 0 <= o < h.k.outputs.len() && 0 <= q < h.k.outputs[o].live.len()
                && #[trigger] pin_reads(
                h.args,
                h.k.outputs[o].pin,
                i,
                h.k.outputs[o].live[q],
            ).contains(x) ==> !z.contains(x),
        forall|p: int, x: Addr|
            0 <= p < h.k.inputs.len() ==> !#[trigger] zero_words(h.args, h.k.inputs[p]).contains(x),
{
    let k = h.k;
    assert forall|i: int, p: int, x: Addr|
        0 <= i < h.n() && 0 <= p < k.inputs.len() && #[trigger] pin_reads(
            h.args,
            k.inputs[p].pin,
            i,
            k.inputs[p].members,
        ).contains(x) implies !z.contains(x) by {
        assert(port_quiet(h, p, z));
        reveal(port_quiet);
    }
    assert forall|i: int, o: int, q: int, x: Addr|
        0 <= i < h.n() && 0 <= o < k.outputs.len() && 0 <= q < k.outputs[o].live.len()
            && #[trigger] pin_reads(h.args, k.outputs[o].pin, i, k.outputs[o].live[q]).contains(
            x,
        ) implies !z.contains(x) by {
        assert(out_quiet(h, o, z));
        reveal(out_quiet);
    }
    assert forall|p: int, x: Addr| 0 <= p < k.inputs.len() implies !#[trigger] zero_words(
        h.args,
        k.inputs[p],
    ).contains(x) by {
        assert(k.inputs[p].zero.len() == 0) by {
            assert(l.ports[p] >= 1 && port_covered(h, p, l.ports[p])) by {
                reveal(leaves_covered);
            }
            reveal(port_covered);
        }
        reveal(zero_words);
        reveal(guards_reads);
    }
}

/// The terms of the operands that go on with the step's own rows load no word that `z` has.
#[verifier::opaque]
spec fn own_quiet(h: Here, z: ISet<Addr>) -> bool {
    forall|i: int, bi: int, a: int|
        0 <= i < h.n() && 0 <= bi < h.k.body.len() && 0 <= a < h.k.body[bi].args.len()
            && h.k.body[bi].args[a] is Extended ==> (#[trigger] operand_words(
            h.args,
            h.k,
            h.k.body[bi].args[a],
            i,
        )).disjoint(z)
}

/// `unit_index_words` misses the writes, from its lists.
proof fn lemma_count_words_quiet(h: Here, l: UnitLens, z: ISet<Addr>)
    requires
        carries_ok(h.k),
        leaves_covered(h, l),
        counts_quiet(h, z),
        forall|p: int| 0 <= p < h.k.inputs.len() ==> #[trigger] port_quiet(h, p, z),
        forall|o: int| 0 <= o < h.k.outputs.len() ==> #[trigger] out_quiet(h, o, z),
        own_quiet(h, z),
    ensures
        unit_index_words(h.m, h.args, h.k, h.b).disjoint(z),
{
    reveal(operand_words);
    lemma_key_words(h, z);
    lemma_leaf_words(h, l, z);
    assert forall|i: int, bi: int, a: int, x: Addr|
        0 <= i < h.n() && 0 <= bi < h.k.body.len() && 0 <= a < h.k.body[bi].args.len()
            && #[trigger] operand_words(h.args, h.k, h.k.body[bi].args[a], i).contains(
            x,
        ) implies !z.contains(x) by {
        assert forall|p: int| 0 <= p < h.k.inputs.len() implies (#[trigger] pin_reads(
            h.args,
            h.k.inputs[p].pin,
            i,
            h.k.inputs[p].members,
        )).disjoint(z) by {
            assert(port_quiet(h, p, z));
            reveal(port_quiet);
        }
        if h.k.body[bi].args[a] is Extended {
            reveal(own_quiet);
        } else {
            lemma_carry_quiet(h, bi, a, i, z);
        }
    }
    assert forall|x: Addr| #[trigger]
        unit_index_words(h.m, h.args, h.k, h.b).contains(x) implies !z.contains(x) by {
        reveal(unit_index_words);
    }
}

/// **No event of the unit writes an index word that the unit's counts, views and names read.**
proof fn lemma_words_stable(h: Here, x: UnitIn, l: UnitLens, ev: UnitEvent)
    requires
        x.at(h),
        carries_ok(h.k) && own_terms_ok(x.a.f, x.k),
        entry(ev) == h.m && ev.args == h.args,
        counts_kept(x.a.f, x.k, x.b),
        leaves_covered(h, l),
        h.k.inputs.len() == x.k.inputs@.len() && h.k.outputs.len() == x.k.outputs@.len()
            && h.k.outputs.len() == x.b.outputs@.len(),
        forall|p: int|
            0 <= p < x.k.inputs@.len() ==> #[trigger] l.ports[p] >= 1 && port_shown(
                x.a.f,
                x.k,
                x.b,
                p,
                l.ports[p],
            ),
        forall|o: int|
            0 <= o < x.k.outputs@.len() ==> out_fits(x.a.f, x.k, x.b, o, #[trigger] l.outs[o]),
    ensures
        words_stable(h.k, h.b, ev),
{
    lemma_unit_in(h, x);
    let (k, b) = (h.k, h.b);
    assert(k.events.len() == x.k.events@.len() && forall|j: int|
        0 <= j < x.k.events@.len() ==> #[trigger] k.events[j] == x.k.events@[j].den()) by {
        reveal(ContractData::den);
    }
    assert forall|j: int|
        0 <= j < k.events.len() && ints_hold(
            k.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        ) implies event_quiet(
        h,
        #[trigger] views_write_bytes(ev.events[j].m0, ev.args, k.events[j].writes),
    ) by {
        let (m, z) = (ev.events[j].m0, x.writes(j, ev.events[j].m0));
        assert(k.events[j] == x.k.events@[j].den());
        assert(x.runs(j, m));
        lemma_counts_quiet(h, x, j, m);
        assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_quiet(h, p, z) by {
            assert(l.ports[p] >= 1);
            lemma_shown_quiet(h, x, (p, l.ports[p], j), m);
        }
        assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] out_quiet(h, o, z) by {
            assert(out_fits(x.a.f, x.k, x.b, o, l.outs[o]));
            lemma_out_quiet(h, x, (o, l.outs[o], j), m);
        }
        assert(own_quiet(h, z)) by {
            reveal(own_quiet);
            assert forall|i: int, bi: int, a: int|
                0 <= i < h.n() && 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
                    && k.body[bi].args[a] is Extended implies (#[trigger] operand_words(
                h.args,
                k,
                k.body[bi].args[a],
                i,
            )).disjoint(z) by {
                let p = k.body[bi].args[a]->Extended_init as int;
                assert(p < k.inputs.len()) by {
                    reveal(carries_ok);
                    reveal(carry_ok);
                    assert(carry_ok(k, k.body[bi].args[a]));
                }
                assert(l.ports[p] >= 1);
                lemma_own_terms_quiet(h, x, (bi, a, i), l.ports[p], j, m);
            }
        }
        lemma_count_words_quiet(h, l, z);
        reveal(event_quiet);
    }
    lemma_stable_from(h, ev);
}

/// The writes `z` miss every index word of the unit.
#[verifier::opaque]
pub open spec fn event_quiet(h: Here, z: ISet<Addr>) -> bool {
    &&& unit_index_words(h.m, h.args, h.k, h.b).disjoint(z)
    &&& forall|p: int| 0 <= p < h.k.inputs.len() ==> #[trigger] port_quiet(h, p, z)
    &&& forall|o: int| 0 <= o < h.k.outputs.len() ==> #[trigger] out_quiet(h, o, z)
}

/// `words_stable` from the events.
proof fn lemma_stable_from(h: Here, ev: UnitEvent)
    requires
        entry(ev) == h.m && ev.args == h.args,
        forall|j: int|
            0 <= j < h.k.events.len() && ints_hold(h.k.events[j].int_pre, ev.events[j].m0, ev.args)
                ==> event_quiet(
                h,
                #[trigger] views_write_bytes(ev.events[j].m0, ev.args, h.k.events[j].writes),
            ),
    ensures
        words_stable(h.k, h.b, ev),
{
    let (k, b) = (h.k, h.b);
    reveal(words_stable);
    assert forall|j: int, p: int|
        0 <= j < k.events.len() && 0 <= p < k.inputs.len() && ints_hold(
            k.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        ) implies view_words(ev.args, (#[trigger] k.inputs[p]).view, b.inputs[p]).disjoint(
        views_write_bytes(ev.events[j].m0, ev.args, (#[trigger] k.events[j]).writes),
    ) by {
        let z = views_write_bytes(ev.events[j].m0, ev.args, k.events[j].writes);
        reveal(event_quiet);
        assert(event_quiet(h, z) && port_quiet(h, p, z));
        reveal(port_quiet);
    }
    assert forall|j: int, o: int|
        0 <= j < k.events.len() && 0 <= o < k.outputs.len() && ints_hold(
            k.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        ) implies view_words(ev.args, (#[trigger] k.outputs[o]).view, b.outputs[o]).disjoint(
        views_write_bytes(ev.events[j].m0, ev.args, (#[trigger] k.events[j]).writes),
    ) by {
        let z = views_write_bytes(ev.events[j].m0, ev.args, k.events[j].writes);
        reveal(event_quiet);
        assert(event_quiet(h, z) && out_quiet(h, o, z));
        reveal(out_quiet);
    }
    assert forall|j: int|
        0 <= j < k.events.len() && ints_hold(
            k.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        ) implies unit_index_words(entry(ev), ev.args, k, b).disjoint(
        views_write_bytes(ev.events[j].m0, ev.args, (#[trigger] k.events[j]).writes),
    ) by {
        assert(event_quiet(h, views_write_bytes(ev.events[j].m0, ev.args, k.events[j].writes)));
        reveal(event_quiet);
    }
}

// ---------------------------------------------------------------- What each item names
/// The clauses of `binding_ok` that the record states: members, values and distinct steps.
#[verifier::opaque]
pub open spec fn run_clauses(h: Here) -> bool {
    &&& forall|i: int, bi: int, a: int|
        0 <= i < h.n() && 0 <= bi < h.k.body.len() && 0 <= a < h.k.body[bi].args.len()
            ==> #[trigger] members_exact(h.w, h.k, h.b, h.args, h.names, h.m, i, bi, a)
    &&& forall|i: int, bi: int|
        #![trigger h.body(i, bi)]
        0 <= i < h.n() && 0 <= bi < h.k.body.len() ==> match h.body(i, bi) {
            Some(id) => instantiated(h.w.operator_graph, h.w.step_graph, id) && !is_pad(
                h.w.operator_graph,
                h.w.step_graph,
                id.step,
            ),
            None => false,
        }
    &&& forall|i1: int, i2: int|
        0 <= i1 < h.n() && 0 <= i2 < h.n() && i1 != i2 ==> #[trigger] item_step(
            h.m,
            h.args,
            h.names,
            h.b,
            i1,
        ) != #[trigger] item_step(h.m, h.args, h.names, h.b, i2)
}

/// Unit `u` of the record at its entry.
// verus-lint: allow(no-new-open-spec): a record of the unit at entry; its fields are read by name
pub open spec fn here(w: EvaluationContext, d: Deployment, st: PlanInvocation, u: int) -> Here {
    Here {
        w,
        k: contract_of(d, st.plan, u),
        b: plan_unit(d, st.plan, u).binding,
        args: st.args,
        names: st.names,
        m: entry(st.units[u]),
    }
}

pub(crate) proof fn lemma_run_clauses(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
)
    requires
        invocation_names_ok(w, d, st),
        0 <= u < st.units.len(),
    ensures
        run_clauses(here(w, d, st, u)),
        names_known(here(w, d, st, u)),
{
    reveal(names_known);
    reveal(run_clauses);
    reveal(invocation_names_ok);
    let h = here(w, d, st, u);
    assert forall|i: int, bi: int|
        #![trigger h.body(i, bi)]
        0 <= i < h.n() && 0 <= bi < h.k.body.len() implies match h.body(i, bi) {
        Some(id) => instantiated(w.operator_graph, w.step_graph, id) && !is_pad(
            w.operator_graph,
            w.step_graph,
            id.step,
        ),
        None => false,
    } by {
        let id = body_value_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i,
            bi,
        );
        assert(id is Some);
    }
    assert forall|i: int, p: int, j: int|
        0 <= i < h.n() && 0 <= p < h.k.inputs.len() && 0 <= j < member_count(
            h.m,
            h.args,
            h.k.inputs[p],
            i,
        ) implies #[trigger] h.member(p, i, j) is Some by {
        let id = member_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding.inputs[p],
            i,
            j,
        );
        assert(id is Some);
    }
    assert forall|i: int, bi: int, a: int|
        0 <= i < h.n() && 0 <= bi < h.k.body.len() && 0 <= a
            < h.k.body[bi].args.len() implies #[trigger] members_exact(
        h.w,
        h.k,
        h.b,
        h.args,
        h.names,
        h.m,
        i,
        bi,
        a,
    ) by {
        assert(members_exact(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
            i,
            bi,
            a,
        ));
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < h.n() && 0 <= i2 < h.n() && i1 != i2 implies #[trigger] item_step(
        h.m,
        h.args,
        h.names,
        h.b,
        i1,
    ) != #[trigger] item_step(h.m, h.args, h.names, h.b, i2) by {
        assert(item_step(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i1,
        ) != item_step(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i2,
        ));
    }
}

// ---------------------------------------------------------------- The unit
/// The outputs' storage clauses of `binding_ok`.
#[verifier::opaque]
pub open spec fn outs_stored(h: Here) -> bool {
    &&& forall|o: int|
        0 <= o < h.k.outputs.len() ==> view_injective(h.m, h.args, #[trigger] h.k.outputs[o].view)
            && view_defined(h.m, h.args, h.k.outputs[o].view)
    &&& forall|x: int, y: int|
        0 <= x < h.k.outputs.len() && 0 <= y < h.k.outputs.len() && x != y ==> views_separate(
            h.m,
            h.args,
            (#[trigger] h.k.outputs[x]).view,
            (#[trigger] h.k.outputs[y]).view,
        )
}

/// The clauses of `binding_ok` about zeros, pins and single points, from the ports and outputs.
proof fn lemma_covered_clauses(h: Here, l: UnitLens)
    requires
        shape_ok(h.k, h.b),
        leaves_covered(h, l),
    ensures
        zero_points_ok(h.w, h.k, h.b, h.args, h.names, h.m),
        pins_ok(h.k, h.b, h.args, h.m),
        ports_single(h.k, h.args, h.m),
{
    let (k, b) = (h.k, h.b);
    lemma_shape_ok(k, b);
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_covered(
        h,
        p,
        l.ports[p],
    ) by {
        reveal(leaves_covered);
        assert(l.ports[p] >= 1);
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies port_zero_ok(
        h.w,
        k,
        #[trigger] k.inputs[p],
        b.inputs[p],
        h.args,
        h.names,
        h.m,
    ) by {
        assert(port_covered(h, p, l.ports[p]));
        reveal(port_covered);
        reveal(port_zero_ok);
    }
    reveal(zero_points_ok);
    assert forall|p: int| 0 <= p < k.inputs.len() implies view_single(
        (#[trigger] k.inputs[p]).view,
        h.args,
        h.m,
    ) by {
        assert(port_covered(h, p, l.ports[p]));
        reveal(port_covered);
        reveal(one_point);
        reveal(view_single);
    }
    lemma_ports_single_each(k, h.args, h.m);
    assert(pins_ok(k, b, h.args, h.m)) by {
        reveal(pins_ok);
        assert forall|p: int| 0 <= p < k.inputs.len() implies b.inputs[p].pin == (
        #[trigger] k.inputs[p]).pin && (k.inputs[p].pin.get() matches Some(c) ==> pin_bound(
            k,
            k.inputs[p].view,
            0,
            c,
            h.args,
            h.m,
        )) by {
            assert(port_covered(h, p, l.ports[p]));
            reveal(port_covered);
        }
        assert forall|o: int| 0 <= o < k.outputs.len() implies b.outputs[o].pin == (
        #[trigger] k.outputs[o]).pin && (k.outputs[o].pin.get() matches Some(c) ==> pin_bound(
            k,
            k.outputs[o].view,
            k.outputs[o].live.len(),
            c,
            h.args,
            h.m,
        )) && source_free(k, o) by {
            assert(out_covered(h, o, l.outs[o])) by {
                reveal(leaves_covered);
            }
            reveal(out_covered);
        }
    }
}

/// `binding_ok` from the plan's half and the record's.
proof fn lemma_binding_of(h: Here, l: UnitLens)
    requires
        shape_ok(h.k, h.b),
        graph_ok(h.w.operator_graph.nodes, h.w.operator_graph.kinds, h.k, h.b),
        mirrors_ok(h.w.operator_graph.nodes, h.w.operator_graph.kinds, h.k, h.b),
        leaves_covered(h, l),
        coverage_ok(h.w, h.k, h.b, h.args, h.names, h.m),
        outs_stored(h),
        run_clauses(h),
    ensures
        binding_ok(h.w, h.k, h.b, h.args, h.names, h.m),
{
    reveal(body_ok);
    reveal(graph_ok);
    reveal(outs_stored);
    reveal(run_clauses);
    reveal(shape_ok);
    lemma_covered_clauses(h, l);
    lemma_shape_ok(h.k, h.b);
    lemma_graph_ok(h.w.operator_graph, h.k, h.b);
    let (g, k, b) = (h.w.operator_graph, h.k, h.b);
    // One quantifier a clause: each is then found from the term that clause has.
    assert forall|bi: int| 0 <= bi < k.body.len() implies g.nodes.contains_key(
        #[trigger] b.body_nodes[bi],
    ) by {
        assert(body_ok(g.nodes, g.kinds, k, b, bi));
    }
    assert forall|bi: int| 0 <= bi < k.body.len() implies {
        let op = (#[trigger] k.body[bi]).op;
        g.nodes[b.body_nodes[bi]].op == op && g.kinds.contains_key(op) && (g.kinds[op] is Continuous
            || g.kinds[op] is Discrete)
    } by {
        assert(body_ok(g.nodes, g.kinds, k, b, bi));
    }
    assert forall|bi: int| 0 <= bi < k.body.len() implies g.nodes[b.body_nodes[bi]].inputs.len()
        == (#[trigger] k.body[bi]).args.len() by {
        assert(body_ok(g.nodes, g.kinds, k, b, bi));
    }
    assert forall|i: int, bi: int|
        #![trigger body_value_id(h.m, h.args, h.names, b, i, bi)]
        0 <= i < h.n() && 0 <= bi < k.body.len() implies match body_value_id(
        h.m,
        h.args,
        h.names,
        b,
        i,
        bi,
    ) {
        Some(id) => instantiated(g, h.w.step_graph, id) && !is_pad(g, h.w.step_graph, id.step),
        None => false,
    } by {
        assert(h.body(i, bi) is Some);
    }
    reveal(binding_ok);
}

/// Every port and output is covered at one memory.
pub(crate) proof fn lemma_leaves(h: Here, x: UnitIn, t: LensData, l: UnitLens)
    requires
        x.at(h),
        x.n == l.n,
        shape_ok(h.k, h.b),
        lens_static(t, x.a.f, x.k, x.b, l),
    ensures
        leaves_covered(h, l),
        lists_match(h, x),
{
    lemma_unit_in(h, x);
    lemma_shape_ok(h.k, h.b);
    reveal(leaves_covered);
    reveal(lens_static);
    assert(lists_match(h, x)) by {
        reveal(ContractData::den);
        reveal(lists_match);
    }
    reveal(lists_match);
    assert forall|p: int| 0 <= p < h.k.inputs.len() implies #[trigger] l.ports[p] >= 1
        && port_covered(h, p, l.ports[p]) by {
        lemma_shown_covered(h, x, p, l.ports[p]);
    }
    assert forall|o: int| 0 <= o < h.k.outputs.len() implies out_covered(
        h,
        o,
        #[trigger] l.outs[o],
    ) by {
        lemma_out_covered(h, x, o, l.outs[o]);
    }
}

/// The unit's lists have the lengths of the plan data's.
#[verifier::opaque]
pub open spec fn lists_match(h: Here, x: UnitIn) -> bool {
    &&& h.k.inputs.len() == x.k.inputs@.len() && h.k.outputs.len() == x.k.outputs@.len()
        && h.k.body.len() == x.k.body@.len()
    &&& h.b.inputs.len() == x.b.inputs@.len() && h.b.outputs.len() == x.b.outputs@.len()
}

/// The outputs' storage clauses at one memory.
pub(crate) proof fn lemma_unit_storage(h: Here, x: UnitIn, t: LensData, l: UnitLens)
    requires
        x.at(h),
        x.n == l.n,
        shape_ok(h.k, h.b),
        lens_static(t, x.a.f, x.k, x.b, l),
        leaves_covered(h, l),
        lists_match(h, x),
        outs_apart(x.a.f, x.k),
    ensures
        outs_stored(h),
{
    lemma_unit_in(h, x);
    lemma_shape_ok(h.k, h.b);
    reveal(lists_match);
    let (kd, args, m) = (h.k, h.args, h.m);
    assert forall|o: int| 0 <= o < kd.outputs.len() implies view_injective(
        m,
        args,
        #[trigger] kd.outputs[o].view,
    ) && view_defined(m, args, kd.outputs[o].view) by {
        assert(out_covered(h, o, l.outs[o])) by {
            reveal(leaves_covered);
        }
        reveal(out_covered);
    }
    assert forall|o: int| 0 <= o < kd.outputs.len() implies out_fits(
        x.a.f,
        x.k,
        x.b,
        o,
        #[trigger] l.outs[o],
    ) by {
        reveal(lens_static);
    }
    assert forall|a: int, c: int| 0 <= a < c < kd.outputs.len() implies #[trigger] pair_fits(
        x.a.f,
        x.k,
        a,
        c,
    ) by {
        reveal(outs_apart);
    }
    assert forall|a: int, c: int|
        0 <= a < kd.outputs.len() && 0 <= c < kd.outputs.len() && a != c implies views_separate(
        m,
        args,
        (#[trigger] kd.outputs[a]).view,
        (#[trigger] kd.outputs[c]).view,
    ) by {
        let (a1, c1) = if a < c {
            (a, c)
        } else {
            (c, a)
        };
        assert(pair_fits(x.a.f, x.k, a1, c1));
        lemma_pair_apart(h, x, (a1, c1), (l.outs[a1], l.outs[c1]));
    }
    reveal(outs_stored);
}

/// What the check gives at one memory: the coverage and storage clauses.
proof fn lemma_unit_at(h: Here, x: UnitIn, t: LensData, l: UnitLens)
    requires
        x.at(h),
        x.n == l.n,
        shape_ok(h.k, h.b),
        lens_table(h.w.operator_graph, t),
        lens_static(t, x.a.f, x.k, x.b, l),
        outs_apart(x.a.f, x.k) && own_terms_ok(x.a.f, x.k),
        names_known(h),
    ensures
        leaves_covered(h, l),
        lists_match(h, x),
        coverage_ok(h.w, h.k, h.b, h.args, h.names, h.m),
        outs_stored(h),
{
    lemma_unit_in(h, x);
    lemma_leaves(h, x, t, l);
    assert(lens_of(t, h.b.body_nodes, l.body) && lens_of(t, target_nodes(h.b.inputs), l.ports)
        && lens_of(t, target_nodes(h.b.outputs), l.outs)) by {
        reveal(lens_static);
    }
    assert forall|bi: int| 0 <= bi < h.k.body.len() implies #[trigger] body_lens_ok(
        h.k,
        h.args,
        h.m,
        bi,
        l.body[bi],
    ) by {
        assert(body_always(h.k, x.a.f.params@, l.n, bi, l.body[bi])) by {
            reveal(lens_static);
            reveal(lists_match);
        }
        reveal(body_always);
    }
    lemma_members_defined(h, l);
    assert forall|i: int, bi: int, a: int|
        0 <= i < h.n() && 0 <= bi < h.k.body.len() && 0 <= a < h.k.body[bi].args.len()
            && h.k.body[bi].args[a] is Extended implies #[trigger] operand_defined(
        h.m,
        h.args,
        h.k,
        h.k.body[bi].args[a],
        i,
    ) by {
        lemma_shape_ok(h.k, h.b);
        assert forall|p: int| 0 <= p < h.k.inputs.len() implies #[trigger] members_defined(
            h.m,
            h.args,
            h.k.inputs[p],
            i,
        ) by {}
        let p = h.k.body[bi].args[a]->Extended_init as int;
        assert(p < h.k.inputs.len()) by {
            reveal(carries_ok);
            reveal(carry_ok);
            assert(carry_ok(h.k, h.k.body[bi].args[a]));
        }
        assert(h.k.inputs.len() == x.k.inputs@.len()) by {
            reveal(ContractData::den);
        }
        assert(l.ports[p] >= 1 && port_shown(x.a.f, x.k, x.b, p, l.ports[p])) by {
            reveal(lens_static);
        }
        lemma_own_terms_defined(h, x, l.ports[p], bi, a, i);
    }
    lemma_coverage(h, t, l);
    lemma_unit_storage(h, x, t, l);
}

/// Every member count of every item of the unit is defined at `m`: the clause of `counts_defined`
/// about members. A port that names them from a word of the token reads the last ones.
#[verifier::opaque]
pub open spec fn unit_counted(k: KernelContract, b: Binding, args: Args, m: Mem) -> bool {
    &&& forall|i: int, p: int|
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() ==> #[trigger] members_defined(
            m,
            args,
            k.inputs[p],
            i,
        )
    &&& forall|i: int, p: int|
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() ==> #[trigger] last_members(
            m,
            args,
            k.inputs[p],
            b.inputs[p],
            i,
        )
}

/// The plan data of one unit: its contract and binding.
pub struct UnitParts {
    /// The contract.
    pub k: ContractData,
    /// The binding.
    pub b: BindingData,
}

/// The unit at a memory where its first event's facts hold, for the range `n` of its item count.
pub(crate) proof fn lemma_at_entry(h: Here, x: UnitIn)
    requires
        h.k == x.k.den() && h.b == x.b.den() && h.args == x.a.args,
        x.a.ok(),
        events_ok(h.k),
        items_always(h.k, x.a.f.params@, x.n),
        h.k.events.len() > 0 ==> ints_hold(h.k.events[0].int_pre, h.m, h.args),
    ensures
        x.at(h),
{
    lemma_frame_params(x.a.d, x.a.q, h.args, x.a.f);
    assert(items_in(h.k, h.args, h.m, x.n)) by {
        reveal(items_always);
    }
    assert(h.k.events.len() >= 1) by {
        reveal(events_ok);
    }
    assert(h.k.events.len() == x.k.events@.len() && h.k.events[0] == x.k.events@[0].den()) by {
        reveal(ContractData::den);
    }
    assert(h.k.events[0].int_pre =~= asserts_den(entry_facts(x.k.events@))) by {
        reveal(EventData::den);
    }
    reveal(UnitIn::at);
}

/// **Every member count of a unit that passed the check is defined**, at every argument in the
/// plan's frame and every memory where the unit's first event's integer facts hold. It takes
/// nothing of what the record names, so a proof of `invocation_names_ok` can use it.
pub proof fn lemma_members_counted(
    d: Deployment,
    q: nat,
    t: (IMap<GraphNodeId, GraphNode>, IMap<OpId, OpKind>, LensData),
    f: FrameData,
    x: UnitParts,
    args: Args,
    m: Mem,
)
    requires
        unit_static_ok(t.0, t.1, t.2, f, x.k, x.b),
        d.plans[q as int].frame == f.den(),
        args_ok(d, q, args),
        x.k.den().events.len() > 0 ==> ints_hold(x.k.den().events[0].int_pre, m, args),
    ensures
        unit_counted(x.k.den(), x.b.den(), args, m),
{
    let h = Here { w: arbitrary(), k: x.k.den(), b: x.b.den(), args, names: arbitrary(), m };
    reveal(unit_static_ok);
    let l = choose|l: UnitLens| #[trigger] lens_static(t.2, f, x.k, x.b, l);
    let y = UnitIn { a: FrameArgs { d, q, args, f }, k: x.k, b: x.b, n: l.n };
    assert(items_always(h.k, f.params@, l.n)) by {
        reveal(lens_static);
    }
    lemma_at_entry(h, y);
    assert(h.k.inputs.len() == x.k.inputs@.len()) by {
        reveal(ContractData::den);
    }
    assert forall|i: int, p: int|
        0 <= i < item_count(m, args, h.k) && 0 <= p
            < h.k.inputs.len() implies #[trigger] members_defined(m, args, h.k.inputs[p], i) by {
        assert(l.ports[p] >= 1 && port_shown(f, x.k, x.b, p, l.ports[p])) by {
            reveal(lens_static);
        }
        lemma_shown_covered(h, y, p, l.ports[p]);
        reveal(port_covered);
        reveal(port_lens_ok);
    }
    assert forall|i: int, p: int|
        0 <= i < item_count(m, args, h.k) && 0 <= p
            < h.k.inputs.len() implies #[trigger] last_members(
        m,
        args,
        h.k.inputs[p],
        h.b.inputs[p],
        i,
    ) by {
        lemma_reads_last(h, y, t.2, l, (i, p));
    }
    lemma_counted(h.k, h.b, args, m);
}

/// The two clauses of `unit_counted`.
proof fn lemma_counted(k: KernelContract, b: Binding, args: Args, m: Mem)
    requires
        forall|i: int, p: int|
            0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len()
                ==> #[trigger] members_defined(m, args, k.inputs[p], i),
        forall|i: int, p: int|
            0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() ==> #[trigger] last_members(
                m,
                args,
                k.inputs[p],
                b.inputs[p],
                i,
            ),
    ensures
        unit_counted(k, b, args, m),
{
    reveal(unit_counted);
}

/// Port `at.1` of the unit, if it names its members from a word of the token, reads the last ones
/// at item `at.0`.
proof fn lemma_reads_last(h: Here, y: UnitIn, t: LensData, l: UnitLens, at: (int, int))
    requires
        y.at(h),
        lens_static(t, y.a.f, y.k, y.b, l) && y.n == l.n,
        h.k.inputs.len() == y.k.inputs@.len(),
        0 <= at.0 < item_count(h.m, h.args, h.k) && 0 <= at.1 < h.k.inputs.len(),
    ensures
        last_members(h.m, h.args, h.k.inputs[at.1], h.b.inputs[at.1], at.0),
{
    let (i, p) = at;
    assert(l.ports[p] >= 1 && port_shown(y.a.f, y.k, y.b, p, l.ports[p])) by {
        reveal(lens_static);
    }
    lemma_shown_last(h, y, p, l.ports[p], i);
}

/// **A unit that passed the check, at an entry where its first event's facts hold**: it is bound
/// right there and never moves an index word it reads. `h` has the contract that was asked, which
/// may ask for more facts than the unit's own (`more_facts`).
pub(crate) proof fn lemma_unit_sound_at(
    h: Here,
    ev: UnitEvent,
    q: (Deployment, nat),
    g: (LensData, FrameData),
    x: UnitParts,
)
    requires
        unit_static_ok(h.w.operator_graph.nodes, h.w.operator_graph.kinds, g.0, g.1, x.k, x.b),
        lens_table(h.w.operator_graph, g.0),
        h.k == x.k.den() && h.b == x.b.den(),
        args_ok(q.0, q.1, h.args) && q.0.plans[q.1 as int].frame == g.1.den(),
        entry(ev) == h.m && ev.args == h.args,
        h.k.events.len() > 0 ==> ints_hold(h.k.events[0].int_pre, h.m, h.args),
        run_clauses(h) && names_known(h),
    ensures
        binding_ok(h.w, h.k, h.b, h.args, h.names, h.m),
        words_stable(h.k, h.b, ev),
{
    let (t, f) = g;
    reveal(unit_static_ok);
    let l = choose|l: UnitLens| #[trigger] lens_static(t, f, x.k, x.b, l);
    let y = UnitIn { a: FrameArgs { d: q.0, q: q.1, args: h.args, f }, k: x.k, b: x.b, n: l.n };
    assert(items_always(h.k, f.params@, l.n)) by {
        reveal(lens_static);
    }
    lemma_at_entry(h, y);
    lemma_unit_at(h, y, t, l);
    lemma_binding_of(h, l);
    assert(forall|p: int|
        0 <= p < x.k.inputs@.len() ==> #[trigger] l.ports[p] >= 1 && port_shown(
            f,
            x.k,
            x.b,
            p,
            l.ports[p],
        )) by {
        reveal(lens_static);
    }
    assert(forall|o: int|
        0 <= o < x.k.outputs@.len() ==> out_fits(f, x.k, x.b, o, #[trigger] l.outs[o])) by {
        reveal(lens_static);
    }
    lemma_shape_ok(h.k, h.b);
    reveal(lists_match);
    lemma_words_stable(h, y, l, ev);
}

/// **The unit check is sound**: at every record the core admits, unit `u` is bound right at its
/// entry and never moves an index word it reads. `x` is the unit's plan data and `f` its plan's
/// frame.
pub proof fn lemma_unit_sound(
    w: EvaluationContext,
    d: Deployment,
    t: LensData,
    f: FrameData,
    x: UnitParts,
    st: PlanInvocation,
    u: int,
)
    requires
        unit_static_ok(w.operator_graph.nodes, w.operator_graph.kinds, t, f, x.k, x.b),
        lens_table(w.operator_graph, t),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        invocation_names_ok(w, d, st),
        0 <= u < st.units.len(),
        all_int_pre(contract_of(d, st.plan, u), st.units[u]),
        contract_of(d, st.plan, u) == x.k.den(),
        plan_unit(d, st.plan, u).binding == x.b.den(),
        d.plans[st.plan as int].frame == f.den(),
    ensures
        binding_ok(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
        ),
        words_stable(contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding, st.units[u]),
{
    let h = here(w, d, st, u);
    let ev = st.units[u];
    assert(args_ok(d, st.plan, st.args)) by {
        reveal(invocation_args_ok);
    }
    assert(ev.args == st.args) by {
        reveal(invocation_shape_ok);
    }
    lemma_run_clauses(w, d, st, u);
    lemma_unit_sound_at(h, ev, (d, st.plan), (t, f), x);
}

} // verus!
