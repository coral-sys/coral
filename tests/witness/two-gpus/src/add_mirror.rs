//! Adding one mirror port to any unit: a kernel that runs on every rank reads a copy of each input
//! a rank.
//!
//! `with_mirror(k, v, q)` is contract `k` with one more port, a mirror of port `q` over view `v`;
//! `with_name(b, q)` names it as `q`. If `k` binds, `v` covers the same members, and every body
//! node reads `q`, the new unit binds ([`lemma_mirror_binding`]). So a unit with any number of
//! mirrors is `k` with this applied once a mirror.
use crate::binding_clauses::*;
use crate::single::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub open spec fn with_mirror(k: KernelContract, v: View, q: nat) -> KernelContract {
    KernelContract { inputs: k.inputs.push(mirror_port(v, k.inputs[q as int].members, q)), ..k }
}

#[verifier::opaque]
pub open spec fn with_name(b: Binding, q: nat) -> Binding {
    Binding { inputs: b.inputs.push(b.inputs[q as int]), ..b }
}

/// Port `q` can be mirrored: an ordinary port without a pin or zero points that every body node
/// reads. No operand reads the item before it.
pub open spec fn can_mirror(k: KernelContract, q: nat) -> bool {
    &&& crate::plain::takes_no_other_item(k)
    &&& q < k.inputs.len()
    &&& k.inputs[q as int].mirror is None && k.inputs[q as int].pin.get() is None
        && k.inputs[q as int].zero.len() == 0
    &&& forall|bi: int| 0 <= bi < k.body.len() ==> #[trigger] body_reads(k, bi, q)
}

/// View `v` has member `j` of item `i` whole, as long as port `q` has it.
pub open spec fn copies_member(
    k: KernelContract,
    v: View,
    q: nat,
    args: Args,
    m: Mem,
    i: int,
    j: int,
) -> bool {
    &&& member_len(args, v, i, j) == member_len(args, k.inputs[q as int].view, i, j)
    &&& member_len_defined(args, v, i, j)
    &&& forall|e: int|
        0 <= e < member_len(args, v, i, j) ==> #[trigger] has_point(m, args, v, i, j, e)
}

/// View `v` covers what port `q` covers.
pub open spec fn copies_port(k: KernelContract, v: View, q: nat, args: Args, m: Mem) -> bool {
    &&& v.rank == 3 && v.bounds.len() == 3
    &&& forall|i: int, j: int|
        0 <= i < item_count(m, args, k) && 0 <= j < member_count(m, args, k.inputs[q as int], i)
            ==> #[trigger] copies_member(k, v, q, args, m, i, j)
}

// ---------------------------------------------------------------- Field by field
proof fn lemma_mirror_fields(k: KernelContract, b: Binding, v: View, q: nat)
    requires
        q < k.inputs.len(),
        b.inputs.len() == k.inputs.len(),
    ensures
        ({
            let (k2, b2, n) = (with_mirror(k, v, q), with_name(b, q), k.inputs.len() as int);
            &&& k2.events == k.events && k2.items == k.items && k2.body == k.body && k2.outputs
                == k.outputs
            &&& b2.body_nodes == b.body_nodes && b2.item_group == b.item_group && b2.item_index
                == b.item_index && b2.outputs == b.outputs
            &&& k2.inputs.len() == n + 1 && b2.inputs.len() == n + 1
            &&& k2.inputs[n] == mirror_port(v, k.inputs[q as int].members, q) && b2.inputs[n]
                == b.inputs[q as int]
            &&& k2.inputs[n].pin.get() is None
        }),
{
    lemma_no_pin();
    reveal(with_mirror);
    reveal(with_name);
}

/// The ports before it are unchanged.
proof fn lemma_mirror_old(k: KernelContract, b: Binding, v: View, q: nat, p: int)
    requires
        q < k.inputs.len(),
        b.inputs.len() == k.inputs.len(),
        0 <= p < k.inputs.len(),
    ensures
        with_mirror(k, v, q).inputs[p] == k.inputs[p],
        with_name(b, q).inputs[p] == b.inputs[p],
{
    reveal(with_mirror);
    reveal(with_name);
}

/// The port of `k` whose counts and names port `p` has.
pub open spec fn mirrored_port(k: KernelContract, q: nat, p: int) -> int {
    if p < k.inputs.len() {
        p
    } else {
        q as int
    }
}

/// Port `p`, new or old, has that port's member counts and names.
proof fn lemma_mirror_at(k: KernelContract, b: Binding, v: View, q: nat, args: Args, m: Mem, p: int)
    requires
        q < k.inputs.len(),
        k.inputs[q as int].pin.get() is None,
        b.inputs.len() == k.inputs.len(),
        0 <= p <= k.inputs.len(),
    ensures
        ({
            let (k2, b2, r) = (with_mirror(k, v, q), with_name(b, q), mirrored_port(k, q, p));
            &&& b2.inputs[p] == b.inputs[r]
            &&& forall|i: int| #[trigger]
                member_count(m, args, k2.inputs[p], i) == member_count(m, args, k.inputs[r], i)
            &&& forall|i: int| #[trigger]
                members_defined(m, args, k2.inputs[p], i) == members_defined(
                    m,
                    args,
                    k.inputs[r],
                    i,
                )
            &&& p < k.inputs.len() ==> k2.inputs[p] == k.inputs[p]
            &&& p == k.inputs.len() ==> k2.inputs[p].view == v
        }),
{
    lemma_mirror_fields(k, b, v, q);
    if p < k.inputs.len() {
        lemma_mirror_old(k, b, v, q, p);
    } else {
        lemma_pin_same(with_mirror(k, v, q).inputs[p].pin, k.inputs[q as int].pin);
    }
}

/// The item count.
proof fn lemma_mirror_count(k: KernelContract, b: Binding, v: View, q: nat, args: Args, m: Mem)
    requires
        q < k.inputs.len(),
        b.inputs.len() == k.inputs.len(),
    ensures
        item_count(m, args, with_mirror(k, v, q)) == item_count(m, args, k),
{
    lemma_mirror_fields(k, b, v, q);
}

/// Items, keys, body values and output members do not read the ports.
proof fn lemma_mirror_places(
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        q < k.inputs.len(),
        b.inputs.len() == k.inputs.len(),
        forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body,
    ensures
        ({
            let (k2, b2) = (with_mirror(k, v, q), with_name(b, q));
            &&& item_count(m, args, k2) == item_count(m, args, k)
            &&& forall|i: int| #[trigger]
                item_step(m, args, names, b2, i) == item_step(m, args, names, b, i)
            &&& forall|i: int, bi: int| #[trigger]
                body_value_id(m, args, names, b2, i, bi) == body_value_id(m, args, names, b, i, bi)
            &&& forall|i: int, bi: int| #[trigger]
                body_len(m, args, k2, i, bi) == body_len(m, args, k, i, bi)
            &&& forall|o: int, i: int|
                0 <= o < k.outputs.len() ==> #[trigger] output_member_ids(
                    m,
                    args,
                    names,
                    k2,
                    b2,
                    o,
                    i,
                ) == output_member_ids(m, args, names, k, b, o, i)
        }),
{
    lemma_mirror_fields(k, b, v, q);
}

// ---------------------------------------------------------------- Coverage
/// The views' shapes, and the counts of items, members and elements.
proof fn lemma_mirror_shapes(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        can_mirror(k, q),
        copies_port(k, v, q, args, m),
        b.inputs.len() == k.inputs.len(),
        views_shaped(k),
    ensures
        views_shaped(with_mirror(k, v, q)),
{
    let (k2, b2, n) = (with_mirror(k, v, q), with_name(b, q), k.inputs.len() as int);
    let qi = q as int;
    lemma_mirror_fields(k, b, v, q);
    assert(item_count(m, args, k2) == item_count(m, args, k));
    assert forall|i: int| #[trigger]
        member_count(m, args, k2.inputs[n], i) == member_count(m, args, k.inputs[qi], i) by {}
    assert forall|p: int| 0 <= p < k2.inputs.len() implies (#[trigger] k2.inputs[p]).view.rank >= 3
        && k2.inputs[p].view.bounds.len() == k2.inputs[p].view.rank && bounds_in_order(
        k2.inputs[p].view,
    ) by {
        if p < n {
            lemma_mirror_old(k, b, v, q, p);
        }
    }
}

proof fn lemma_mirror_members(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        can_mirror(k, q),
        copies_port(k, v, q, args, m),
        b.inputs.len() == k.inputs.len(),
        counts_defined(k, args, m),
    ensures
        counts_defined(with_mirror(k, v, q), args, m),
{
    let (k2, b2, n) = (with_mirror(k, v, q), with_name(b, q), k.inputs.len() as int);
    let qi = q as int;
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_count(k, b, v, q, args, m);
    assert forall|i: int, p: int|
        0 <= i < item_count(m, args, k2) && 0 <= p
            < k2.inputs.len() implies #[trigger] members_defined(m, args, k2.inputs[p], i) by {
        lemma_mirror_at(k, b, v, q, args, m, p);
        if p < n {
        } else {
            assert(members_defined(m, args, k.inputs[qi], i));
        }
    }
    assert forall|i: int, p: int, j: int|
        0 <= i < item_count(m, args, k2) && 0 <= p < k2.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k2.inputs[p],
            i,
        ) implies #[trigger] member_len_defined(args, k2.inputs[p].view, i, j) by {
        lemma_mirror_at(k, b, v, q, args, m, p);
        if p < n {
        } else {
            assert(copies_member(k, v, q, args, m, i, j));
        }
    }
}

/// Every element of every member has a point.
proof fn lemma_mirror_points(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        can_mirror(k, q),
        copies_port(k, v, q, args, m),
        b.inputs.len() == k.inputs.len(),
        cover_ports(w, k, b, args, names, m),
    ensures
        coverage_port_points(
            w,
            with_mirror(k, v, q),
            with_name(b, q),
            args,
            names,
            m,
            item_count(m, args, k),
        ),
{
    let (k2, b2, n) = (with_mirror(k, v, q), with_name(b, q), k.inputs.len() as int);
    let qi = q as int;
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_count(k, b, v, q, args, m);
    assert forall|i: int, p: int, j: int, e: int|
        0 <= i < item_count(m, args, k2) && 0 <= p < k2.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k2.inputs[p],
            i,
        ) && 0 <= e < member_len(args, k2.inputs[p].view, i, j) implies #[trigger] has_point(
        m,
        args,
        k2.inputs[p].view,
        i,
        j,
        e,
    ) by {
        lemma_mirror_at(k, b, v, q, args, m, p);
        if p < n {
        } else {
            assert(copies_member(k, v, q, args, m, i, j));
        }
    }
    reveal(coverage_port_points);
}

/// Every member is as long as its value.
proof fn lemma_mirror_lens(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        can_mirror(k, q),
        copies_port(k, v, q, args, m),
        b.inputs.len() == k.inputs.len(),
        cover_ports(w, k, b, args, names, m),
    ensures
        coverage_member_lens(
            w,
            with_mirror(k, v, q),
            with_name(b, q),
            args,
            names,
            m,
            item_count(m, args, k),
        ),
{
    let (k2, b2, n) = (with_mirror(k, v, q), with_name(b, q), k.inputs.len() as int);
    let qi = q as int;
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_count(k, b, v, q, args, m);
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, b2.inputs[p], i, j)]
        0 <= i < item_count(m, args, k2) && 0 <= p < k2.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k2.inputs[p],
            i,
        ) implies match member_id(m, args, names, b2.inputs[p], i, j) {
        Some(id) => member_len(args, k2.inputs[p].view, i, j) == (w.operator_graph.lens)(id)
            && member_len(args, k2.inputs[p].view, i, j) > 0,
        None => false,
    } by {
        lemma_mirror_at(k, b, v, q, args, m, p);
        if p < n {
        } else {
            assert(copies_member(k, v, q, args, m, i, j));
            assert(member_id(m, args, names, b.inputs[qi], i, j) == member_id(
                m,
                args,
                names,
                b2.inputs[p],
                i,
                j,
            ));
        }
    }
    reveal(coverage_member_lens);
}

/// `cover_ports` is these two.
proof fn lemma_cover_ports_from(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        coverage_port_points(w, k, b, args, names, m, item_count(m, args, k)),
        coverage_member_lens(w, k, b, args, names, m, item_count(m, args, k)),
    ensures
        cover_ports(w, k, b, args, names, m),
{
    reveal(coverage_port_points);
    reveal(coverage_member_lens);
}

/// The body's coverage does not read the ports.
proof fn lemma_mirror_body(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        q < k.inputs.len(),
        b.inputs.len() == k.inputs.len(),
        forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body,
        cover_body(w, k, b, args, names, m),
    ensures
        cover_body(w, with_mirror(k, v, q), with_name(b, q), args, names, m),
{
    let (k2, b2) = (with_mirror(k, v, q), with_name(b, q));
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_places(k, b, v, q, args, names, m);
    assert forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, b2, i, bi)]
        0 <= i < item_count(m, args, k2) && 0 <= bi < k2.body.len() implies match body_value_id(
        m,
        args,
        names,
        b2,
        i,
        bi,
    ) {
        Some(id) => body_len(m, args, k2, i, bi) == Some((w.operator_graph.lens)(id) as int),
        None => false,
    } by {
        assert(body_value_id(m, args, names, b2, i, bi) == body_value_id(m, args, names, b, i, bi));
    }
}

/// The outputs' coverage reads only the outputs, the item count and the outputs' ids.
proof fn lemma_cover_outputs_from(
    w: EvaluationContext,
    c: (KernelContract, Binding),
    c2: (KernelContract, Binding),
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        cover_outputs(w, c.0, c.1, args, names, m),
        c2.0.outputs == c.0.outputs,
        item_count(m, args, c2.0) == item_count(m, args, c.0),
        forall|o: int, i: int|
            0 <= o < c.0.outputs.len() ==> #[trigger] output_member_ids(
                m,
                args,
                names,
                c2.0,
                c2.1,
                o,
                i,
            ) == output_member_ids(m, args, names, c.0, c.1, o, i),
    ensures
        cover_outputs(w, c2.0, c2.1, args, names, m),
{
    hide(item_count);
}

/// Nor does the outputs'.
proof fn lemma_mirror_outs(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        q < k.inputs.len(),
        b.inputs.len() == k.inputs.len(),
        forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body,
        cover_outputs(w, k, b, args, names, m),
    ensures
        cover_outputs(w, with_mirror(k, v, q), with_name(b, q), args, names, m),
{
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_places(k, b, v, q, args, names, m);
    lemma_cover_outputs_from(w, (k, b), (with_mirror(k, v, q), with_name(b, q)), args, names, m);
}

proof fn lemma_mirror_coverage(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        can_mirror(k, q),
        copies_port(k, v, q, args, m),
        b.inputs.len() == k.inputs.len(),
        forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body,
        coverage_ok(w, k, b, args, names, m),
    ensures
        coverage_ok(w, with_mirror(k, v, q), with_name(b, q), args, names, m),
{
    let (k2, b2) = (with_mirror(k, v, q), with_name(b, q));
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_shapes(w, k, b, v, q, args, names, m);
    lemma_mirror_members(w, k, b, v, q, args, names, m);
    lemma_mirror_points(w, k, b, v, q, args, names, m);
    lemma_mirror_lens(w, k, b, v, q, args, names, m);
    assert(item_count(m, args, k2) == item_count(m, args, k));
    lemma_cover_ports_from(w, k2, b2, args, names, m);
    lemma_mirror_body(w, k, b, v, q, args, names, m);
    lemma_mirror_outs(w, k, b, v, q, args, names, m);
}

// ---------------------------------------------------------------- The binding
/// What a body node rests on depends on the body alone.
proof fn lemma_reads_body(k: KernelContract, k2: KernelContract, bi: int, r: nat)
    requires
        k2.body == k.body,
    ensures
        body_reads(k2, bi, r) == body_reads(k, bi, r),
    decreases bi,
{
    if 0 <= bi < k.body.len() {
        assert forall|a: int|
            0 <= a < k.body[bi].args.len() implies match #[trigger] k.body[bi].args[a] {
            Operand::Input(_) | Operand::Carry { .. } | Operand::Extended { .. } => true,
            Operand::Body(c) => c < bi ==> body_reads(k2, c as int, r) == body_reads(
                k,
                c as int,
                r,
            ),
        } by {
            if let Operand::Body(c) = k.body[bi].args[a] {
                if c < bi {
                    lemma_reads_body(k, k2, c as int, r);
                }
            }
        }
    }
}

/// Every port is read, or is a mirror; every mirror copies an ordinary port that every body node
/// reads.
proof fn lemma_mirror_used(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
)
    requires
        can_mirror(k, q),
        b.inputs.len() == k.inputs.len(),
        ports_used(k),
        mirrors_ok(ns, kinds, k, b),
    ensures
        ports_used(with_mirror(k, v, q)),
        mirrors_ok(ns, kinds, with_mirror(k, v, q), with_name(b, q)),
{
    let (k2, b2, n) = (with_mirror(k, v, q), with_name(b, q), k.inputs.len() as int);
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_old(k, b, v, q, q as int);
    assert forall|p: int| 0 <= p < k2.inputs.len() implies #[trigger] port_used(k2, p) by {
        if p < n {
            lemma_mirror_old(k, b, v, q, p);
            assert(port_used(k, p));
        }
    }
    assert forall|bi: int, r: nat| #[trigger] body_reads(k2, bi, r) == body_reads(k, bi, r) by {
        lemma_reads_body(k, k2, bi, r);
    }
    assert forall|p: int| 0 <= p < k2.inputs.len() implies #[trigger] mirror_ok(
        ns,
        kinds,
        k2,
        b2,
        p,
    ) by {
        if p < n {
            lemma_mirror_old(k, b, v, q, p);
            assert(mirror_ok(ns, kinds, k, b, p));
            if let Some(r) = k.inputs[p].mirror {
                lemma_mirror_old(k, b, v, q, r as int);
                if !names_leaf(ns, kinds, b.inputs[p]) {
                    assert forall|bi: int| 0 <= bi < k2.body.len() implies #[trigger] body_reads(
                        k2,
                        bi,
                        r,
                    ) by {
                        assert(body_reads(k, bi, r));
                    }
                }
            }
        } else {
            assert forall|bi: int| 0 <= bi < k2.body.len() implies #[trigger] body_reads(
                k2,
                bi,
                q,
            ) by {
                assert(body_reads(k, bi, q));
            }
        }
    }
}

/// The operands name the ports they named.
proof fn lemma_mirror_operand(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
    bi: int,
    a: int,
)
    requires
        q < k.inputs.len(),
        b.inputs.len() == k.inputs.len(),
        forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body,
        operand_follows(w.operator_graph, k, b, bi, a),
        !(k.body[bi].args[a] is Carry) && !(k.body[bi].args[a] is Extended),
    ensures
        operand_follows(w.operator_graph, with_mirror(k, v, q), with_name(b, q), bi, a),
        forall|i: int| #[trigger]
            members_exact(w, with_mirror(k, v, q), with_name(b, q), args, names, m, i, bi, a)
                == members_exact(w, k, b, args, names, m, i, bi, a),
{
    reveal(operand_follows);
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_places(k, b, v, q, args, names, m);
    if let Operand::Input(p) = k.body[bi].args[a] {
        lemma_mirror_old(k, b, v, q, p as int);
    }
}

/// The clauses that name graph nodes.
proof fn lemma_mirror_graph(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        can_mirror(k, q),
        forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body,
        binding_ok(w, k, b, args, names, m),
    ensures
        ({
            let (k2, b2, n) = (with_mirror(k, v, q), with_name(b, q), item_count(m, args, k));
            &&& clause_graph(w, k2, b2, args, names, m, n)
            &&& clause_members(w, k2, b2, args, names, m, n)
            &&& zero_points_ok(w, k2, b2, args, names, m)
        }),
{
    reveal(operand_follows);
    let (k2, b2, n) = (with_mirror(k, v, q), with_name(b, q), k.inputs.len() as int);
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_places(k, b, v, q, args, names, m);
    assert(clause_graph(w, k2, b2, args, names, m, item_count(m, args, k))) by {
        assert forall|bi: int, a: int|
            0 <= bi < k2.body.len() && 0 <= a
                < k2.body[bi].args.len() implies #[trigger] operand_follows(
            w.operator_graph,
            k2,
            b2,
            bi,
            a,
        ) by {
            assert(operand_follows(w.operator_graph, k, b, bi, a) && !(k.body[bi].args[a] is Carry)
                && !(k.body[bi].args[a] is Extended));
            lemma_mirror_operand(w, k, b, v, q, args, names, m, bi, a);
        }
        assert forall|p: int| 0 <= p < k2.inputs.len() implies #[trigger] b2.inputs[p].element
            == elem_affine() by {
            if p < n {
                lemma_mirror_old(k, b, v, q, p);
            } else {
                assert(b.inputs[q as int].element == elem_affine());
            }
        }
        assert forall|o: int| 0 <= o < k2.outputs.len() implies #[trigger] output_follows(
            k2,
            b2,
            o,
        ) by {
            assert(k.outputs[o].source is Body);
            assert(output_follows(k, b, o));
        }
        assert forall|bi: int|
            #![trigger b2.body_nodes[bi]]
            #![trigger k2.body[bi]]
            0 <= bi < k2.body.len() implies {
            &&& w.operator_graph.nodes.contains_key(b2.body_nodes[bi])
            &&& w.operator_graph.nodes[b2.body_nodes[bi]].op == k2.body[bi].op
            &&& w.operator_graph.kinds.contains_key(k2.body[bi].op)
            &&& (w.operator_graph.kinds[k2.body[bi].op] is Continuous
                || w.operator_graph.kinds[k2.body[bi].op] is Discrete)
            &&& w.operator_graph.nodes[b2.body_nodes[bi]].inputs.len() == k2.body[bi].args.len()
        } by {
            assert(b2.body_nodes[bi] == b.body_nodes[bi] && k2.body[bi] == k.body[bi]);
            assert(w.operator_graph.nodes.contains_key(b.body_nodes[bi]));
        }
        lemma_clause_graph(w, k2, b2, args, names, m, item_count(m, args, k));
    }
    assert(clause_members(w, k2, b2, args, names, m, item_count(m, args, k))) by {
        assert forall|i: int, bi: int, a: int|
            0 <= i < item_count(m, args, k) && 0 <= bi < k2.body.len() && 0 <= a
                < k2.body[bi].args.len() implies #[trigger] members_exact(
            w,
            k2,
            b2,
            args,
            names,
            m,
            i,
            bi,
            a,
        ) by {
            assert(operand_follows(w.operator_graph, k, b, bi, a) && !(k.body[bi].args[a] is Carry)
                && !(k.body[bi].args[a] is Extended));
            lemma_mirror_operand(w, k, b, v, q, args, names, m, bi, a);
            assert(members_exact(w, k, b, args, names, m, i, bi, a));
        }
        reveal(clause_members);
    }
    assert forall|p: int| 0 <= p < k2.inputs.len() implies port_zero_ok(
        w,
        k2,
        #[trigger] k2.inputs[p],
        b2.inputs[p],
        args,
        names,
        m,
    ) by {
        if p < n {
            lemma_mirror_old(k, b, v, q, p);
            assert(port_zero_ok(w, k, k.inputs[p], b.inputs[p], args, names, m));
        } else {
            assert(k2.inputs[p].zero.len() == 0);
        }
    }
}

/// A bound unit's clauses about steps and outputs, closed.
proof fn lemma_clauses_of(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        binding_ok(w, k, b, args, names, m),
    ensures
        clause_steps(w, k, b, args, names, m, item_count(m, args, k)),
        clause_outputs(w, k, b, args, names, m, item_count(m, args, k)),
        ports_single(k, args, m),
{
    reveal(clause_steps);
    reveal(clause_outputs);
}

/// Steps read no port.
proof fn lemma_mirror_steps(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        q < k.inputs.len(),
        b.inputs.len() == k.inputs.len(),
        forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body,
        clause_steps(w, k, b, args, names, m, item_count(m, args, k)),
    ensures
        clause_steps(
            w,
            with_mirror(k, v, q),
            with_name(b, q),
            args,
            names,
            m,
            item_count(m, args, k),
        ),
{
    hide(item_step);
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_places(k, b, v, q, args, names, m);
    reveal(clause_steps);
}

/// The new port has no pin, as port `q` has none.
proof fn lemma_mirror_pins(k: KernelContract, b: Binding, v: View, q: nat, args: Args, m: Mem)
    requires
        can_mirror(k, q),
        b.inputs.len() == k.inputs.len(),
        pins_ok(k, b, args, m),
        forall|o: int|
            0 <= o < k.outputs.len() ==> ((#[trigger] k.outputs[o]).source matches Operand::Input(p)
                ==> p < k.inputs.len()),
    ensures
        pins_ok(with_mirror(k, v, q), with_name(b, q), args, m),
{
    lemma_no_pin();
    reveal(pins_ok);
    let (k2, b2, n) = (with_mirror(k, v, q), with_name(b, q), k.inputs.len() as int);
    lemma_mirror_fields(k, b, v, q);
    assert(k.inputs[q as int].pin.get() is None && b.inputs[q as int].pin.get() is None);
    assert forall|p: int| 0 <= p < n implies k2.inputs[p] == k.inputs[p] && b2.inputs[p]
        == b.inputs[p] by {
        lemma_mirror_old(k, b, v, q, p);
    }
    assert forall|u: View, at: nat, c: Pin| #[trigger]
        pin_bound(k, u, at, c, args, m) implies pin_bound(k2, u, at, c, args, m) by {
        assert(item_count(m, args, k2) == item_count(m, args, k));
    }
    assert forall|p: int| 0 <= p < k2.inputs.len() implies b2.inputs[p].pin == (
    #[trigger] k2.inputs[p]).pin && (k2.inputs[p].pin.get() matches Some(c) ==> pin_bound(
        k2,
        k2.inputs[p].view,
        0,
        c,
        args,
        m,
    )) by {
        if p < n {
            assert(k.inputs[p].pin == b.inputs[p].pin);
        }
    }
}

proof fn lemma_mirror_owned(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        can_mirror(k, q),
        b.inputs.len() == k.inputs.len(),
        clause_outputs(w, k, b, args, names, m, item_count(m, args, k)),
    ensures
        clause_outputs(
            w,
            with_mirror(k, v, q),
            with_name(b, q),
            args,
            names,
            m,
            item_count(m, args, k),
        ),
{
    lemma_mirror_fields(k, b, v, q);
    assert(item_count(m, args, with_mirror(k, v, q)) == item_count(m, args, k));
    reveal(clause_outputs);
}

/// The new port's view has rank 3, so its elements are one point each too.
proof fn lemma_mirror_single(k: KernelContract, b: Binding, v: View, q: nat, args: Args, m: Mem)
    requires
        q < k.inputs.len(),
        b.inputs.len() == k.inputs.len(),
        copies_port(k, v, q, args, m),
        ports_single(k, args, m),
    ensures
        ports_single(with_mirror(k, v, q), args, m),
{
    let k2 = with_mirror(k, v, q);
    lemma_mirror_fields(k, b, v, q);
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] k2.inputs[p]
        == k.inputs[p] by {
        lemma_mirror_old(k, b, v, q, p);
    }
    lemma_ports_single_push(k, k2, args, m);
}

/// **A unit with one more mirror binds.**
pub proof fn lemma_mirror_binding(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    v: View,
    q: nat,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        binding_ok(w, k, b, args, names, m),
        can_mirror(k, q),
        copies_port(k, v, q, args, m),
        forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body,
    ensures
        binding_ok(w, with_mirror(k, v, q), with_name(b, q), args, names, m),
{
    let (k2, b2) = (with_mirror(k, v, q), with_name(b, q));
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_places(k, b, v, q, args, names, m);
    lemma_mirror_coverage(w, k, b, v, q, args, names, m);
    lemma_mirror_used(w.operator_graph.nodes, w.operator_graph.kinds, k, b, v, q);
    lemma_mirror_graph(w, k, b, v, q, args, names, m);
    lemma_clauses_of(w, k, b, args, names, m);
    lemma_mirror_steps(w, k, b, v, q, args, names, m);
    lemma_mirror_owned(w, k, b, v, q, args, names, m);
    lemma_mirror_pins(k, b, v, q, args, m);
    lemma_mirror_single(k, b, v, q, args, m);
    lemma_binding_from_clauses(w, k2, b2, args, names, m, item_count(m, args, k));
}

/// It can be mirrored again: at `q`, or at another port that could be.
pub proof fn lemma_can_mirror_again(k: KernelContract, b: Binding, v: View, q: nat, r: nat)
    requires
        can_mirror(k, q),
        can_mirror(k, r),
        b.inputs.len() == k.inputs.len(),
    ensures
        can_mirror(with_mirror(k, v, q), r),
        with_mirror(k, v, q).inputs[r as int] == k.inputs[r as int],
        with_name(b, q).inputs[r as int] == b.inputs[r as int],
{
    lemma_mirror_fields(k, b, v, q);
    lemma_mirror_old(k, b, v, q, r as int);
    assert forall|bi: int| 0 <= bi < with_mirror(k, v, q).body.len() implies #[trigger] body_reads(
        with_mirror(k, v, q),
        bi,
        r,
    ) by {
        assert(body_reads(k, bi, r));
        lemma_reads_body(k, with_mirror(k, v, q), bi, r);
    }
}

} // verus!
