//! **A unit that is bound right by more than its own facts.** The core asks a unit's binding
//! (`bindings_static_ok`) of the invocations that ran as their contracts say. There more holds
//! where the unit starts than its first event asks: what a later event of the unit asks about its
//! own GPU, and what earlier units left, such as that the tables of two GPUs were filled from one
//! block.
//!
//! No rule of the unit check knows of this. The check is asked of the contract whose first event
//! has these facts behind its own (`asks_more`), and this file brings the answer back: **that
//! contract differs from the unit's own in what its first event asks, and nothing of a binding
//! reads that, but for the words of a pin.** A pin's words have to be known to an event of the unit
//! itself (`pin_bound`), so of them the unit's own contract is asked (`lemma_binding_back` takes
//! `pins_ok` of it). That a port with zero guards has each of their words read by an event
//! (`port_zero_ok`) speaks of the reads alone, and those are the same.
use crate::bind_graph::*;
#[cfg(verus_keep_ghost)]
use crate::bindings::*;
#[cfg(verus_keep_ghost)]
use crate::carry_forms::*;
#[cfg(verus_keep_ghost)]
use crate::pin_loads::*;
#[cfg(verus_keep_ghost)]
use crate::points_rule::*;
#[cfg(verus_keep_ghost)]
use crate::unit::*;
#[cfg(verus_keep_ghost)]
use crate::unit_sound::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::coverage::lemma_linear_prefix;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_graph_rewrites::derived::{lens_table, LensData};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// `k2` is the contract `k` whose first event asks for the facts `fs` behind its own.
// verus-lint: allow(no-new-open-spec): a relation between two contracts, field by field, which the check that builds the second one shows
pub open spec fn asks_more(k: KernelContract, k2: KernelContract, fs: Seq<MemAssert>) -> bool {
    &&& same_kernel(k, k2) && k.events.len() > 0
    &&& k2.events[0].int_pre == k.events[0].int_pre + fs && later_ask_same(k, k2)
}

/// The events behind the first ask the same.
#[verifier::opaque]
pub open spec fn later_ask_same(k: KernelContract, k2: KernelContract) -> bool {
    forall|j: int|
        0 < j < k.events.len() ==> (#[trigger] k2.events[j]).int_pre == k.events[j].int_pre
}

/// The two contracts are one but for what their events ask, leave and launch.
#[verifier::opaque]
pub open spec fn same_kernel(k: KernelContract, k2: KernelContract) -> bool {
    &&& k2.items == k.items && k2.inputs == k.inputs && k2.body == k.body && k2.outputs == k.outputs
    &&& k2.events.len() == k.events.len()
    &&& forall|j: int|
        0 <= j < k.events.len() ==> (#[trigger] k2.events[j]).reads == k.events[j].reads
            && k2.events[j].writes == k.events[j].writes
}

// ---------------------------------------------------------------- What reads no event
/// The counts and the values of an item.
pub(crate) proof fn lemma_counts_same(k: KernelContract, k2: KernelContract)
    requires
        same_kernel(k, k2),
    ensures
        forall|m: Mem, args: Args| #[trigger] item_count(m, args, k2) == item_count(m, args, k),
        forall|m: Mem, args: Args, init: nat, cont: Affine, i: int| #[trigger]
            carry_eval(m, args, k2, init, cont, i) == carry_eval(m, args, k, init, cont, i),
        forall|m: Mem, args: Args, i: int, bi: int| #[trigger]
            body_len(m, args, k2, i, bi) == body_len(m, args, k, i, bi),
        forall|m: Mem, args: Args, o: Operand, i: int| #[trigger]
            operand_defined(m, args, k2, o, i) == operand_defined(m, args, k, o, i),
        forall|args: Args, o: Operand, i: int|
            #![trigger operand_words(args, k2, o, i)]
            #![trigger operand_words(args, k, o, i)]
            operand_words(args, k2, o, i) == operand_words(args, k, o, i),
{
    reveal(same_kernel);
    reveal(carry_eval);
}

/// The members of an output.
proof fn lemma_out_members_same(k: KernelContract, k2: KernelContract, b: Binding)
    requires
        same_kernel(k, k2),
    ensures
        forall|m: Mem, args: Args, names: Names, o: int, i: int|
            #![trigger output_member_ids(m, args, names, k2, b, o, i)]
            #![trigger output_member_ids(m, args, names, k, b, o, i)]
            output_member_ids(m, args, names, k2, b, o, i) == output_member_ids(
                m,
                args,
                names,
                k,
                b,
                o,
                i,
            ),
{
    reveal(same_kernel);
    assert forall|m: Mem, args: Args, names: Names, o: int, i: int|
        #![trigger output_member_ids(m, args, names, k2, b, o, i)]
        #![trigger output_member_ids(m, args, names, k, b, o, i)]
        output_member_ids(m, args, names, k2, b, o, i) == output_member_ids(
            m,
            args,
            names,
            k,
            b,
            o,
            i,
        ) by {
        assert(output_member_ids(m, args, names, k2, b, o, i) =~= output_member_ids(
            m,
            args,
            names,
            k,
            b,
            o,
            i,
        ));
    }
}

/// The operands follow the graph.
proof fn lemma_follows_same(k: KernelContract, k2: KernelContract, g: OperatorGraph, b: Binding)
    requires
        same_kernel(k, k2),
    ensures
        forall|bi: int, a: int|
            #![trigger operand_follows(g, k, b, bi, a)]
            operand_follows(g, k2, b, bi, a) == operand_follows(g, k, b, bi, a),
        forall|o: int|
            #![trigger output_follows(k, b, o)]
            output_follows(k2, b, o) == output_follows(k, b, o),
{
    reveal(same_kernel);
    reveal(carry_follows);
}

/// The members are the graph's.
proof fn lemma_members_same(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    at: (Args, Names, Mem),
)
    requires
        same_kernel(k, k2),
    ensures
        forall|i: int, bi: int, a: int|
            #![trigger members_exact(w, k, b, at.0, at.1, at.2, i, bi, a)]
            members_exact(w, k2, b, at.0, at.1, at.2, i, bi, a) ==> members_exact(
                w,
                k,
                b,
                at.0,
                at.1,
                at.2,
                i,
                bi,
                a,
            ),
{
    reveal(same_kernel);
    reveal(port_members_exact);
    reveal(port_in_own_past);
    reveal(carry_members_exact);
    lemma_counts_same(k, k2);
}

/// A body node rests on a port in both or in none.
proof fn lemma_rests_same(k: KernelContract, k2: KernelContract, bi: int, q: nat)
    requires
        k2.body == k.body,
    ensures
        body_reads(k2, bi, q) == body_reads(k, bi, q),
    decreases bi,
{
    if 0 <= bi < k.body.len() {
        let gs = k.body[bi].args;
        assert forall|a: int| 0 <= a < gs.len() implies (#[trigger] gs[a] matches Operand::Body(c)
            ==> c < bi ==> body_reads(k2, c as int, q) == body_reads(k, c as int, q)) by {
            if let Operand::Body(c) = gs[a] {
                if c < bi {
                    lemma_rests_same(k, k2, c as int, q);
                }
            }
        }
    }
}

/// A mirror copies its port.
proof fn lemma_mirrors_same(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
)
    requires
        same_kernel(k, k2) && mirrors_ok(ns, kinds, k2, b),
    ensures
        mirrors_ok(ns, kinds, k, b),
{
    reveal(same_kernel);
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] mirror_ok(
        ns,
        kinds,
        k,
        b,
        p,
    ) by {
        assert(mirror_ok(ns, kinds, k2, b, p));
        if let Some(q) = k.inputs[p].mirror {
            assert forall|bi: int| 0 <= bi < k.body.len() implies body_reads(k2, bi, q)
                == #[trigger] body_reads(k, bi, q) by {
                lemma_rests_same(k, k2, bi, q);
            }
        }
    }
}

/// Every port is used.
proof fn lemma_used_same(k: KernelContract, k2: KernelContract)
    requires
        same_kernel(k, k2) && ports_used(k2),
    ensures
        ports_used(k),
{
    reveal(same_kernel);
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_used(k, p) by {
        assert(port_used(k2, p));
    }
}

/// The ports with zero guards: their words are read by an event, and the events read the same.
proof fn lemma_zeros_same(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    at: (Args, Names, Mem),
)
    requires
        same_kernel(k, k2) && zero_points_ok(w, k2, b, at.0, at.1, at.2),
    ensures
        zero_points_ok(w, k, b, at.0, at.1, at.2),
{
    reveal(same_kernel);
    let (args, names, m) = at;
    assert forall|p: int| 0 <= p < k.inputs.len() implies port_zero_ok(
        w,
        k,
        #[trigger] k.inputs[p],
        b.inputs[p],
        args,
        names,
        m,
    ) by {
        let (q, t) = (k.inputs[p], b.inputs[p]);
        assert(port_zero_ok(w, k2, k2.inputs[p], t, args, names, m));
        if q.zero.len() > 0 {
            assert forall|x: Addr| #[trigger] zero_words(args, q).contains(x) implies exists|j: int|

                0 <= j < k.events.len() && #[trigger] views_footprint(
                    m,
                    args,
                    k.events[j].reads,
                ).contains(x) by {
                let j = choose|j: int|
                    0 <= j < k2.events.len() && #[trigger] views_footprint(
                        m,
                        args,
                        k2.events[j].reads,
                    ).contains(x);
                assert(views_footprint(m, args, k.events[j].reads).contains(x));
            }
        }
    }
}

/// The shapes of the views.
proof fn lemma_views_same(k: KernelContract, k2: KernelContract)
    requires
        same_kernel(k, k2) && views_shaped(k2),
    ensures
        views_shaped(k),
{
    reveal(same_kernel);
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).view.rank >= 3
        && k.inputs[p].view.bounds.len() == k.inputs[p].view.rank && bounds_in_order(
        k.inputs[p].view,
    ) by {
        assert(k2.inputs[p].view.rank >= 3);
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies (#[trigger] k.outputs[o]).view.rank >= 3
        && k.outputs[o].view.bounds.len() == k.outputs[o].view.rank by {
        assert(k2.outputs[o].view.rank >= 3);
    }
}

/// The shapes of the views and of the guards of living items.
proof fn lemma_shapes_same(k: KernelContract, k2: KernelContract)
    requires
        same_kernel(k, k2) && views_shaped(k2) && live_shaped(k2),
    ensures
        views_shaped(k) && live_shaped(k),
{
    reveal(same_kernel);
    lemma_views_same(k, k2);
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
        assert(k2.outputs[o].view.guards[q] == k2.outputs[o].live[q]);
    }
}

/// The counts have values.
proof fn lemma_defined_same(k: KernelContract, k2: KernelContract, args: Args, m: Mem)
    requires
        same_kernel(k, k2) && counts_defined(k2, args, m),
    ensures
        counts_defined(k, args, m),
{
    reveal(same_kernel);
    lemma_counts_same(k, k2);
    assert forall|i: int, bi: int, a: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= a
            < k.body[bi].args.len() implies #[trigger] operand_defined(
        m,
        args,
        k,
        k.body[bi].args[a],
        i,
    ) by {
        assert(operand_defined(m, args, k2, k2.body[bi].args[a], i));
    }
}

/// Coverage.
proof fn lemma_coverage_same(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    at: (Args, Names, Mem),
)
    requires
        same_kernel(k, k2) && coverage_ok(w, k2, b, at.0, at.1, at.2),
    ensures
        coverage_ok(w, k, b, at.0, at.1, at.2),
{
    reveal(same_kernel);
    let (args, names, m) = at;
    lemma_counts_same(k, k2);
    lemma_shapes_same(k, k2);
    lemma_defined_same(k, k2, args, m);
    assert(cover_ports(w, k, b, args, names, m));
    assert(cover_body(w, k, b, args, names, m)) by {
        assert forall|i: int, bi: int|
            #![trigger body_value_id(m, args, names, b, i, bi)]
            0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() implies match body_value_id(
            m,
            args,
            names,
            b,
            i,
            bi,
        ) {
            Some(id) => body_len(m, args, k, i, bi) == Some((w.operator_graph.lens)(id) as int),
            None => false,
        } by {
            assert(body_len(m, args, k2, i, bi) == body_len(m, args, k, i, bi));
        }
    }
    lemma_out_cover_same(w, k, k2, b, at);
}

/// The outputs' part of it.
proof fn lemma_out_cover_same(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    at: (Args, Names, Mem),
)
    requires
        same_kernel(k, k2) && cover_outputs(w, k2, b, at.0, at.1, at.2),
    ensures
        cover_outputs(w, k, b, at.0, at.1, at.2),
{
    reveal(same_kernel);
    lemma_counts_same(k, k2);
    lemma_out_members_same(k, k2, b);
}

// ---------------------------------------------------------------- Back to the unit's own contract
/// **The binding of the unit's own contract**, from that of the contract that asks for more. Its
/// pins are asked of the own contract: a fact that no event of the unit asks makes none of their
/// words known.
pub proof fn lemma_binding_back(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    at: (Args, Names, Mem),
)
    requires
        same_kernel(k, k2),
        binding_ok(w, k2, b, at.0, at.1, at.2),
        pins_ok(k, b, at.0, at.2),
    ensures
        binding_ok(w, k, b, at.0, at.1, at.2),
{
    reveal(same_kernel);
    let (args, names, m) = at;
    lemma_counts_same(k, k2);
    lemma_follows_same(k, k2, w.operator_graph, b);
    lemma_members_same(w, k, k2, b, at);
    lemma_mirrors_same(w.operator_graph.nodes, w.operator_graph.kinds, k, k2, b);
    lemma_used_same(k, k2);
    lemma_zeros_same(w, k, k2, b, at);
    lemma_coverage_same(w, k, k2, b, at);
    assert(ports_single(k, args, m)) by {
        reveal(ports_single);
    }
    assert forall|i: int, bi: int, a: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= a
            < k.body[bi].args.len() implies #[trigger] members_exact(
        w,
        k,
        b,
        args,
        names,
        m,
        i,
        bi,
        a,
    ) by {
        assert(members_exact(w, k2, b, args, names, m, i, bi, a));
    }
    assert forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies #[trigger] operand_follows(
        w.operator_graph,
        k,
        b,
        bi,
        a,
    ) by {
        assert(operand_follows(w.operator_graph, k2, b, bi, a));
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] output_follows(k, b, o) by {
        assert(output_follows(k2, b, o));
    }
}

/// The words that a unit's terms load.
proof fn lemma_unit_words_same(
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    m: Mem,
)
    requires
        same_kernel(k, k2),
    ensures
        unit_index_words(m, args, k2, b) == unit_index_words(m, args, k, b),
{
    reveal(same_kernel);
    lemma_counts_same(k, k2);
    let (u, v) = (unit_index_words(m, args, k2, b), unit_index_words(m, args, k, b));
    assert forall|x: Addr| u.contains(x) == v.contains(x) by {}
    assert(u =~= v);
}

/// **No event of the unit writes a word that its terms load**: said of the contract that asks for
/// more, it holds of the unit's own where the facts `fs` hold as the unit starts.
pub proof fn lemma_stable_back(
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    ev: UnitEvent,
    fs: Seq<MemAssert>,
)
    requires
        asks_more(k, k2, fs) && words_stable(k2, b, ev),
        ints_hold(fs, entry(ev), ev.args),
    ensures
        words_stable(k, b, ev),
{
    reveal(same_kernel);
    reveal(later_ask_same);
    lemma_unit_words_same(k, k2, b, ev.args, entry(ev));
    assert forall|j: int|
        0 <= j < k.events.len() && ints_hold(
            (#[trigger] k.events[j]).int_pre,
            ev.events[j].m0,
            ev.args,
        ) implies ints_hold(k2.events[j].int_pre, ev.events[j].m0, ev.args) by {
        if j == 0 {
            lemma_ints_joined(k.events[0].int_pre, fs, entry(ev), ev.args);
        } else {
            assert(k2.events[j].int_pre == k.events[j].int_pre);
        }
    }
}

/// Facts that hold, and more that hold, hold together.
pub proof fn lemma_ints_joined(a: Seq<MemAssert>, b: Seq<MemAssert>, m: Mem, args: Args)
    requires
        ints_hold(a, m, args) && ints_hold(b, m, args),
    ensures
        ints_hold(a + b, m, args),
{
    let both = a + b;
    assert forall|i: int| 0 <= i < both.len() implies !(both[i] is Stores) && holds(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] both[i],
        IMap::empty(),
    ) by {
        if i < a.len() {
            assert(both[i] == a[i]);
        } else {
            assert(both[i] == b[i - a.len()]);
        }
    }
}

/// The binding has the form of the unit's own contract, and its operands follow the graph.
pub proof fn lemma_form_back(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
)
    requires
        same_kernel(k, k2) && shape_ok(k2, b) && graph_ok(ns, kinds, k2, b),
    ensures
        shape_ok(k, b) && graph_ok(ns, kinds, k, b),
{
    reveal(same_kernel);
    assert(shape_ok(k, b)) by {
        reveal(shape_ok);
        lemma_follows_same(k, k2, arbitrary(), b);
        lemma_used_same(k, k2);
        lemma_views_same(k, k2);
        assert(carries_ok(k)) by {
            reveal(carries_ok);
            reveal(carry_ok);
            assert forall|bi: int, a: int|
                #![trigger k.body[bi].args[a]]
                0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies carry_ok(
                k,
                k.body[bi].args[a],
            ) by {
                assert(carry_ok(k2, k2.body[bi].args[a]));
            }
        }
        assert forall|o: int| 0 <= o < b.outputs.len() implies #[trigger] output_follows(
            k,
            b,
            o,
        ) by {
            assert(output_follows(k2, b, o));
        }
    }
    reveal(graph_ok);
    assert forall|bi: int| 0 <= bi < k.body.len() implies #[trigger] body_ok(
        ns,
        kinds,
        k,
        b,
        bi,
    ) by {
        reveal(body_ok);
        assert(body_ok(ns, kinds, k2, b, bi));
        assert forall|a: int| 0 <= a < k.body[bi].args.len() implies #[trigger] operand_ok(
            ns,
            k,
            b,
            bi,
            a,
        ) by {
            reveal(carry_follows);
            reveal(operand_ok);
            assert(operand_ok(ns, k2, b, bi, a));
        }
    }
}

// ---------------------------------------------------------------- The words of a pin
/// An event of the contract asks the fact.
#[verifier::opaque]
pub open spec fn asks(k: KernelContract, f: MemAssert) -> bool {
    exists|j: int, i: int|
        0 <= j < k.events.len() && 0 <= i < k.events[j].int_pre.len()
            && #[trigger] k.events[j].int_pre[i] == f
}

/// So it is of each of the facts.
#[verifier::opaque]
pub open spec fn asked_by(k: KernelContract, fs: Seq<MemAssert>) -> bool {
    forall|x: int| 0 <= x < fs.len() ==> asks(k, #[trigger] fs[x])
}

/// Each word that the pin `p` loads is one that a fact of `known` consults, and its values are
/// counted without a coordinate.
// verus-lint: allow(no-new-open-spec): two conditions of one pin, or none where there is no pin
pub open spec fn pin_from(
    ps: Seq<Ivl>,
    known: Seq<AssertData>,
    items: LinearData,
    p: Option<PinData>,
) -> bool {
    p matches Some(c) ==> linear_dims_below(c.count.den(), 0) && pin_loaded(ps, known, items, c)
}

/// So it is of every pin of the contract.
#[verifier::opaque]
pub open spec fn pins_from(f: FrameData, k: ContractData, known: Seq<AssertData>) -> bool {
    &&& k.items.words@.len() == 0 && linear_dims_below(k.items.linear.den(), 0)
    &&& forall|p: int|
        0 <= p < k.inputs@.len() ==> pin_from(
            f.params@,
            known,
            k.items.linear,
            (#[trigger] k.inputs@[p]).pin,
        )
    &&& forall|o: int|
        0 <= o < k.outputs@.len() ==> pin_from(
            f.params@,
            known,
            k.items.linear,
            (#[trigger] k.outputs@[o]).pin,
        )
}

/// An item of the unit and a value of its pin, as a point at which the pin has a value.
proof fn lemma_pin_value_there(
    ps: Seq<Ivl>,
    k: ContractData,
    known: Seq<AssertData>,
    c: PinData,
    y: At,
    on: (int, int),
)
    requires
        k.items.words@.len() == 0 && linear_dims_below(k.items.linear.den(), 0),
        linear_dims_below(c.count.den(), 0),
        given(ps, known, y) && y.pt == pin_point(on.0, 0, on.1),
        0 <= on.0 < item_count(y.m, y.args, k.den()) && 0 <= on.1 < pin_count(y.args, c.den()),
    ensures
        pin_value(ps, known, k.items.linear, c, y),
{
    let kd = k.den();
    assert(kd.items == k.items.den()) by {
        reveal(ContractData::den);
    }
    assert(kd.items.words.len() == 0 && kd.items.linear == k.items.linear.den());
    assert(sum_words(y.m, y.args, Seq::empty(), kd.items.words, 0) == Some(0int));
    lemma_linear_prefix(y.args, y.pt, Seq::empty(), k.items.linear.den(), 0);
    lemma_linear_prefix(y.args, y.pt, Seq::empty(), c.count.den(), 0);
}

/// A word of the pin's guards is one that a fact of `known` consults.
proof fn lemma_pin_word_loaded(
    ps: Seq<Ivl>,
    k: ContractData,
    known: Seq<AssertData>,
    c: PinData,
    at: (Args, Mem),
    z: Addr,
) -> (f: int)
    requires
        k.items.words@.len() == 0 && linear_dims_below(k.items.linear.den(), 0),
        pin_from(ps, known, k.items.linear, Some(c)),
        given(ps, known, At { m: at.1, args: at.0, pt: Seq::empty() }),
        pin_words(at.0, c.den(), item_count(at.1, at.0, k.den())).contains(z),
    ensures
        0 <= f < known.len() && footprint(at.1, at.0, asserts_den(known)[f]).contains(z),
{
    let (args, m) = at;
    let (kd, q) = (k.den(), c.den());
    let (i, s) = choose|i: int, s: int|
        0 <= i < item_count(m, args, kd) && 0 <= s < pin_count(args, q) && #[trigger] guards_reads(
            args,
            pin_point(i, 0, s),
            q.guards,
        ).contains(z);
    let y = At { m, args, pt: pin_point(i, 0, s) };
    lemma_pin_value_there(ps, k, known, c, y, (i, s));
    assert(q.guards == affines_den(c.guards@));
    lemma_pin_loads(ps, known, k.items.linear, c, y, z);
    reveal(facts_load);
    choose|f: int|
        0 <= f < known.len() && #[trigger] footprint(m, args, asserts_den(known)[f]).contains(z)
}

/// What a fact consults that an event of the contract asks is known to that event.
proof fn lemma_asked_known(k: KernelContract, fs: Seq<MemAssert>, f: int, at: (Args, Mem), z: Addr)
    requires
        asked_by(k, fs) && 0 <= f < fs.len() && footprint(at.1, at.0, fs[f]).contains(z),
    ensures
        exists|j: int|
            0 <= j < k.events.len() && #[trigger] event_reads_or_requires(
                at.1,
                at.0,
                k.events[j],
                z,
            ),
{
    reveal(asked_by);
    reveal(asks);
    assert(asks(k, fs[f]));
    let (j, n) = choose|j: int, n: int|
        0 <= j < k.events.len() && 0 <= n < k.events[j].int_pre.len()
            && #[trigger] k.events[j].int_pre[n] == fs[f];
    assert(footprint(at.1, at.0, k.events[j].int_pre[n]).contains(z));
    assert(event_reads_or_requires(at.1, at.0, k.events[j], z)) by {
        reveal(event_reads_or_requires);
    }
}

/// **The pins of the unit's own contract**, from those of the contract that asks for more, where
/// every word of theirs is known to an event of the unit itself.
proof fn lemma_pins_back(
    f: FrameData,
    k: ContractData,
    k2: KernelContract,
    known: Seq<AssertData>,
    b: Binding,
    at: (Args, Mem),
)
    requires
        same_kernel(k.den(), k2) && pins_ok(k2, b, at.0, at.1),
        pins_from(f, k, known) && asked_by(k.den(), asserts_den(known)),
        given(f.params@, known, At { m: at.1, args: at.0, pt: Seq::empty() }),
    ensures
        pins_ok(k.den(), b, at.0, at.1),
{
    reveal(same_kernel);
    let (args, m) = at;
    let kd = k.den();
    reveal(pins_ok);
    reveal(pins_from);
    lemma_counts_same(kd, k2);
    lemma_no_pin();
    assert(kd.inputs.len() == k.inputs@.len() && kd.outputs.len() == k.outputs@.len()) by {
        reveal(ContractData::den);
    }
    assert forall|p: int| 0 <= p < kd.inputs.len() implies b.inputs[p].pin == (
    #[trigger] kd.inputs[p]).pin && (kd.inputs[p].pin.get() matches Some(c) ==> pin_bound(
        kd,
        kd.inputs[p].view,
        0,
        c,
        args,
        m,
    )) by {
        assert(b.inputs[p].pin == k2.inputs[p].pin);
        assert(kd.inputs[p] == k.inputs@[p].den()) by {
            reveal(ContractData::den);
        }
        if let Some(c) = k.inputs@[p].pin {
            lemma_pinned(c.den());
            lemma_bound_back(f.params@, k, k2, known, c, (kd.inputs[p].view, 0), at);
        }
    }
    assert forall|o: int| 0 <= o < kd.outputs.len() implies b.outputs[o].pin == (
    #[trigger] kd.outputs[o]).pin && (kd.outputs[o].pin.get() matches Some(c) ==> pin_bound(
        kd,
        kd.outputs[o].view,
        kd.outputs[o].live.len(),
        c,
        args,
        m,
    )) && (kd.outputs[o].source matches Operand::Input(p) ==> (kd.inputs[p as int].pin.get() is Some
        ==> kd.outputs[o].pin == kd.inputs[p as int].pin)) by {
        assert(b.outputs[o].pin == k2.outputs[o].pin);
        assert(kd.outputs[o] == k.outputs@[o].den()) by {
            reveal(ContractData::den);
        }
        if let Some(c) = k.outputs@[o].pin {
            lemma_pinned(c.den());
            lemma_bound_back(
                f.params@,
                k,
                k2,
                known,
                c,
                (kd.outputs[o].view, kd.outputs[o].live.len()),
                at,
            );
        }
    }
}

/// One pin of it: `on.1` is where the pin's guards start among those of the view `on.0`.
proof fn lemma_bound_back(
    ps: Seq<Ivl>,
    k: ContractData,
    k2: KernelContract,
    known: Seq<AssertData>,
    c: PinData,
    on: (coral_spec::execution::memory::View, nat),
    at: (Args, Mem),
)
    requires
        k.items.words@.len() == 0 && linear_dims_below(k.items.linear.den(), 0),
        pin_from(ps, known, k.items.linear, Some(c)),
        asked_by(k.den(), asserts_den(known)),
        given(ps, known, At { m: at.1, args: at.0, pt: Seq::empty() }),
        pin_bound(k2, on.0, on.1, c.den(), at.0, at.1),
    ensures
        pin_bound(k.den(), on.0, on.1, c.den(), at.0, at.1),
{
    assert forall|x: Addr| #[trigger]
        pin_words(at.0, c.den(), item_count(at.1, at.0, k.den())).contains(x) implies exists|j: int|

        0 <= j < k.den().events.len() && #[trigger] event_reads_or_requires(
            at.1,
            at.0,
            k.den().events[j],
            x,
        ) by {
        let f = lemma_pin_word_loaded(ps, k, known, c, at, x);
        lemma_asked_known(k.den(), asserts_den(known), f, at, x);
    }
}

// ---------------------------------------------------------------- The unit
/// What was asked of a unit in the place of its own contract: the contract, the facts that it asks
/// behind the unit's own, and those of the unit's own events by which the words of its pins are
/// known.
pub struct AskedContract {
    /// The contract that passed.
    pub k: ContractData,
    /// What its first event asks besides.
    pub more: Seq<MemAssert>,
    /// Facts that events of the unit itself ask.
    pub known: Seq<AssertData>,
}

/// The unit `x` passed the check by the facts of `y`.
// verus-lint: allow(no-new-open-spec): what the check of a unit by more facts found, which its lemma reads whole
pub open spec fn passed_by(
    g: (IMap<GraphNodeId, GraphNode>, IMap<OpId, OpKind>, LensData),
    f: FrameData,
    x: UnitParts,
    y: AskedContract,
) -> bool {
    &&& unit_static_ok(g.0, g.1, g.2, f, y.k, x.b)
    &&& asks_more(x.k.den(), y.k.den(), y.more)
    &&& pins_from(f, x.k, y.known) && asked_by(x.k.den(), asserts_den(y.known))
}

/// **A unit that passed by more facts is bound right**, in every invocation where they hold as it
/// starts.
pub proof fn lemma_unit_sound_by(
    w: EvaluationContext,
    d: Deployment,
    g: (LensData, FrameData),
    x: UnitParts,
    y: AskedContract,
    st: PlanInvocation,
    u: int,
)
    requires
        passed_by((w.operator_graph.nodes, w.operator_graph.kinds, g.0), g.1, x, y),
        lens_table(w.operator_graph, g.0),
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && invocation_names_ok(w, d, st),
        0 <= u < st.units.len() && all_int_pre(contract_of(d, st.plan, u), st.units[u]),
        contract_of(d, st.plan, u) == x.k.den() && plan_unit(d, st.plan, u).binding == x.b.den(),
        d.plans[st.plan as int].frame == g.1.den(),
        ints_hold(y.more, entry(st.units[u]), st.args),
        ints_hold(asserts_den(y.known), entry(st.units[u]), st.args),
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
    let (h, ev) = (here(w, d, st, u), st.units[u]);
    let (k, k2, b) = (h.k, y.k.den(), h.b);
    let h2 = Here { k: k2, ..h };
    assert(args_ok(d, st.plan, st.args)) by {
        reveal(invocation_args_ok);
    }
    assert(ev.args == st.args && ev.events.len() == k.events.len()) by {
        reveal(invocation_shape_ok);
    }
    assert(ints_hold(k.events[0].int_pre, h.m, h.args));
    lemma_ints_joined(k.events[0].int_pre, y.more, h.m, h.args);
    lemma_run_clauses(w, d, st, u);
    lemma_run_same(h, k2);
    lemma_unit_sound_at(h2, ev, (d, st.plan), g, UnitParts { k: y.k, b: x.b });
    assert(pins_ok(k2, b, h.args, h.m));
    assert(given(g.1.params@, y.known, At { m: h.m, args: h.args, pt: Seq::empty() })) by {
        lemma_frame_params(d, st.plan, h.args, g.1);
    }
    lemma_pins_back(g.1, x.k, k2, y.known, b, (h.args, h.m));
    lemma_binding_back(w, k, k2, b, (h.args, h.names, h.m));
    lemma_stable_back(k, k2, b, ev, y.more);
}

/// What the record says of a unit's items it says of the contract that asks for more.
proof fn lemma_run_same(h: Here, k2: KernelContract)
    requires
        same_kernel(h.k, k2) && run_clauses(h) && names_known(h),
    ensures
        run_clauses(Here { k: k2, ..h }) && names_known(Here { k: k2, ..h }),
{
    reveal(same_kernel);
    lemma_names_same(h, k2);
    lemma_clauses_same(h, k2);
}

/// Each value of an item has a name.
proof fn lemma_names_same(h: Here, k2: KernelContract)
    requires
        same_kernel(h.k, k2) && names_known(h),
    ensures
        names_known(Here { k: k2, ..h }),
{
    reveal(same_kernel);
    let h2 = Here { k: k2, ..h };
    assert(h2.n() == h.n());
    reveal(names_known);
    assert forall|i: int, bi: int|
        0 <= i < h2.n() && 0 <= bi < h2.k.body.len() implies #[trigger] h2.body(i, bi) is Some by {
        assert(h.body(i, bi) is Some);
    }
    assert forall|i: int, p: int, j: int|
        0 <= i < h2.n() && 0 <= p < h2.k.inputs.len() && 0 <= j < member_count(
            h2.m,
            h2.args,
            h2.k.inputs[p],
            i,
        ) implies #[trigger] h2.member(p, i, j) is Some by {
        assert(h.member(p, i, j) is Some);
    }
}

/// The members of one operand of an item.
proof fn lemma_member_same(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    at: (Args, Names, Mem),
    on: (int, int, int),
)
    requires
        same_kernel(k, k2) && members_exact(w, k, b, at.0, at.1, at.2, on.0, on.1, on.2),
    ensures
        members_exact(w, k2, b, at.0, at.1, at.2, on.0, on.1, on.2),
{
    reveal(same_kernel);
    reveal(port_members_exact);
    reveal(port_in_own_past);
    reveal(carry_members_exact);
    lemma_counts_same(k, k2);
}

/// The members, the values and the steps of the items.
proof fn lemma_clauses_same(h: Here, k2: KernelContract)
    requires
        same_kernel(h.k, k2) && run_clauses(h),
    ensures
        run_clauses(Here { k: k2, ..h }),
{
    reveal(same_kernel);
    let h2 = Here { k: k2, ..h };
    assert(h2.n() == h.n());
    reveal(run_clauses);
    assert forall|i: int, bi: int, a: int|
        0 <= i < h2.n() && 0 <= bi < h2.k.body.len() && 0 <= a
            < h2.k.body[bi].args.len() implies #[trigger] members_exact(
        h2.w,
        h2.k,
        h2.b,
        h2.args,
        h2.names,
        h2.m,
        i,
        bi,
        a,
    ) by {
        assert(members_exact(h.w, h.k, h.b, h.args, h.names, h.m, i, bi, a));
        lemma_member_same(h.w, h.k, k2, h.b, (h.args, h.names, h.m), (i, bi, a));
    }
    assert forall|i: int, bi: int|
        #![trigger h2.body(i, bi)]
        0 <= i < h2.n() && 0 <= bi < h2.k.body.len() implies match h2.body(i, bi) {
        Some(id) => instantiated(h2.w.operator_graph, h2.w.step_graph, id) && !is_pad(
            h2.w.operator_graph,
            h2.w.step_graph,
            id.step,
        ),
        None => false,
    } by {
        assert(h2.body(i, bi) == h.body(i, bi));
    }
}

} // verus!
