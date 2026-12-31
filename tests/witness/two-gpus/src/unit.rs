//! The all-reduce's binding is valid: `lemma_reduce_binding` proves `binding_ok` from the arguments
//! (`args_ok`) and the batch's names (`batch_ok`), at any entry memory.
use crate::joint::*;
#[cfg(verus_keep_ghost)]
use crate::local::row_covered;
use crate::model::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Index terms
pub proof fn lemma_lin_const(args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, lin(c, seq![])) == Some(c),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

pub proof fn lemma_lin_var(args: Args, pt: Point, v: Var, x: int)
    requires
        var_val(args, pt, v) == Some(x),
    ensures
        eval_linear(args, pt, lin(0, seq![(1int, v)])) == Some(x),
{
    let ts = seq![(1int, v)];
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(sum_terms(args, pt, ts, 0) == Some(0int));
    assert(ts[0] == (1int, v));
    assert(sum_terms(args, pt, ts, 1) == Some(0 + 1 * x));
}

pub proof fn lemma_aff_without_words(m: Mem, args: Args, pt: Point, l: Linear)
    ensures
        eval_affine(m, args, pt, aff(l, seq![])) == eval_linear(args, pt, l),
{
    reveal_with_fuel(sum_words, 1);
}

// ---------------------------------------------------------------- The row views
/// The points of a rank's row view.
pub open spec fn row_point(b: nat, n: nat, pt: Point) -> bool {
    pt.len() == 3 && 0 <= pt[0] < b && pt[1] == 0 && 0 <= pt[2] < n
}

/// The points of a three-dimensional box whose bounds evaluate to `x0`, `x1` and `x2`.
pub proof fn lemma_box3(args: Args, pt: Point, bounds: Seq<Linear>, x0: int, x1: int, x2: int)
    requires
        bounds.len() == 3,
        eval_linear(args, pt, bounds[0]) == Some(x0),
        eval_linear(args, pt, bounds[1]) == Some(x1),
        eval_linear(args, pt, bounds[2]) == Some(x2),
    ensures
        in_box(args, pt, 3, bounds) <==> (pt.len() == 3 && 0 <= pt[0] < x0 && 0 <= pt[1] < x1 && 0
            <= pt[2] < x2),
{
    hide(eval_linear);
}

pub proof fn lemma_row_point(m: Mem, args: Args, r: nat, codec: CodecId, b: nat, n: nat, pt: Point)
    requires
        args_ok(args, b, n),
    ensures
        point_ok(m, args, row_view(r, codec), pt) <==> row_point(b, n, pt),
{
    let v = row_view(r, codec);
    lemma_row_view(r, codec);
    lemma_lin_var(args, pt, Var::Param(p_b()), b as int);
    lemma_lin_const(args, pt, 1);
    lemma_lin_var(args, pt, Var::Param(p_n()), n as int);
    lemma_box3(args, pt, v.bounds, b as int, 1, n as int);
}

/// Where element `pt[2]` of item `pt[0]` starts.
pub open spec fn row_byte(n: nat, pt: Point) -> int {
    elem_bytes() * pt[2] + pt[0] * (elem_bytes() * n)
}

pub proof fn lemma_row_cell(m: Mem, args: Args, r: nat, b: nat, n: nat, pt: Point)
    requires
        args_ok(args, b, n),
        r < 2,
        pt.len() == 3,
    ensures
        cell_addr(m, args, pt, row_cell(r)) == Some(
            addr_plus(args.base[b_acc(r)], row_byte(n, pt)),
        ),
{
    let l = row_offset();
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 2);
    assert(l.terms[0] == (elem_bytes() as int, dim(2)));
    assert(l.stride_terms[0] == (DimId(0), p_row()));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + elem_bytes() * pt[2]));
    assert(sum_strides(args, pt, l.stride_terms, 1) == Some(0 + pt[0] * (elem_bytes() * n)));
    lemma_aff_without_words(m, args, pt, l);
}

/// `a x = x` when `a == 1`.
pub proof fn lemma_once(a: int, x: int)
    requires
        a == 1,
    ensures
        a * x == x,
{
}

/// Equal factors have equal products.
pub proof fn lemma_same_times(a: int, b: int, c: int)
    requires
        a == b,
    ensures
        a * c == b * c,
{
}

/// Element `e` of row `i`, in cells of `w` bytes and rows of `n` cells, is cell `i * n + e` of the
/// table.
pub proof fn lemma_cell_offset(w: int, n: int, i: int, e: int)
    ensures
        w * e + (w * n) * i == w * (i * n + e),
{
    lemma_mul_is_distributive_add(w, i * n, e);
    lemma_mul_is_associative(w, n, i);
    lemma_mul_is_commutative(n, i);
}

/// Two different elements, of `w` bytes, of a packed batch are at least one element apart.
pub proof fn lemma_rows_apart(w: nat, n: int, i1: int, e1: int, i2: int, e2: int)
    requires
        0 <= e1 < n,
        0 <= e2 < n,
        i1 != i2 || e1 != e2,
    ensures
        ({
            let (a, b) = (w * e1 + i1 * (w * n), w * e2 + i2 * (w * n));
            a + w <= b || b + w <= a
        }),
{
    lemma_cell_offset(w as int, n, i1, e1);
    lemma_cell_offset(w as int, n, i2, e2);
    lemma_mul_is_commutative(i1, w * n);
    lemma_mul_is_commutative(i2, w * n);
    let (k1, k2) = (i1 * n + e1, i2 * n + e2);
    if i1 < i2 {
        lemma_mul_inequality(i1 + 1, i2, n);
        lemma_mul_is_distributive_add_other_way(n, i1, 1);
    } else if i2 < i1 {
        lemma_mul_inequality(i2 + 1, i1, n);
        lemma_mul_is_distributive_add_other_way(n, i2, 1);
    }
    // The cells' places in the table differ, so their bytes are one cell apart.

    lemma_mul_is_distributive_add(w as int, k1, 1);
    lemma_mul_is_distributive_add(w as int, k2, 1);
    if k1 < k2 {
        lemma_mul_inequality(k1 + 1, k2, w as int);
        lemma_mul_is_commutative(k1 + 1, w as int);
        lemma_mul_is_commutative(k2, w as int);
    } else {
        lemma_mul_inequality(k2 + 1, k1, w as int);
        lemma_mul_is_commutative(k2 + 1, w as int);
        lemma_mul_is_commutative(k1, w as int);
    }
}

/// Two points of a row view own disjoint bytes.
proof fn lemma_row_pair(m: Mem, args: Args, r: nat, b: nat, n: nat, p1: Point, p2: Point)
    requires
        args_ok(args, b, n),
        r < 2,
        row_point(b, n, p1),
        row_point(b, n, p2),
        p1 != p2,
    ensures
        cell_bytes(m, args, p1, row_cell(r)).disjoint(cell_bytes(m, args, p2, row_cell(r))),
{
    hide(cell_addr);
    lemma_row_cell(m, args, r, b, n, p1);
    lemma_row_cell(m, args, r, b, n, p2);
    if p1[0] == p2[0] && p1[2] == p2[2] {
        assert(p1 =~= p2);
    }
    lemma_rows_apart(elem_bytes(), n as int, p1[0], p1[2], p2[0], p2[2]);
}

/// `lemma_row_pair` at the view's own points and write units.
proof fn lemma_row_units(
    m: Mem,
    args: Args,
    r: nat,
    codec: CodecId,
    b: nat,
    n: nat,
    p1: Point,
    p2: Point,
    k1: int,
    k2: int,
)
    requires
        args_ok(args, b, n),
        r < 2,
        point_ok(m, args, row_view(r, codec), p1),
        point_ok(m, args, row_view(r, codec), p2),
        p1 != p2 || k1 != k2,
        0 <= k1 < row_view(r, codec).write_units.len(),
        0 <= k2 < row_view(r, codec).write_units.len(),
    ensures
        units_separate(m, args, row_view(r, codec), p1, k1, row_view(r, codec), p2, k2),
{
    hide(eval_linear);
    lemma_row_point(m, args, r, codec, b, n, p1);
    lemma_row_point(m, args, r, codec, b, n, p2);
    lemma_row_view(r, codec);
    lemma_row_pair(m, args, r, b, n, p1, p2);
}

/// A rank's row view owns distinct bytes at distinct points.
pub proof fn lemma_row_injective(m: Mem, args: Args, r: nat, codec: CodecId, b: nat, n: nat)
    requires
        args_ok(args, b, n),
        r < 2,
    ensures
        view_injective(m, args, row_view(r, codec)),
{
    let v = row_view(r, codec);
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v.write_units[k1]), cell_bytes(m, args, p2, v.write_units[k2])]
        point_ok(m, args, v, p1) && point_ok(m, args, v, p2) && (p1 != p2 || k1 != k2) && 0 <= k1
            < v.write_units.len() && 0 <= k2 < v.write_units.len() implies units_separate(
        m,
        args,
        v,
        p1,
        k1,
        v,
        p2,
        k2,
    ) by {
        lemma_row_units(m, args, r, codec, b, n, p1, p2, k1, k2);
    }
}

/// Every index a rank's row view evaluates at one box point is defined.
proof fn lemma_row_defined_at(m: Mem, args: Args, r: nat, codec: CodecId, b: nat, n: nat, pt: Point)
    requires
        args_ok(args, b, n),
        r < 2,
        pt.len() == 3,
    ensures
        eval_linear(args, pt, row_view(r, codec).lane) is Some,
        cell_addr(m, args, pt, row_cell(r)) is Some,
{
    lemma_row_view(r, codec);
    lemma_lin_const(args, pt, 0);
    lemma_row_cell(m, args, r, b, n, pt);
}

/// Every index a rank's row view evaluates is defined, over its whole box.
pub proof fn lemma_row_defined(m: Mem, args: Args, r: nat, codec: CodecId, b: nat, n: nat)
    requires
        args_ok(args, b, n),
        r < 2,
    ensures
        view_defined(m, args, row_view(r, codec)),
{
    hide(cell_addr);
    let v = row_view(r, codec);
    lemma_row_view(r, codec);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies {
        &&& guards_defined(m, args, pt, v.guards)
        &&& eval_linear(args, pt, v.lane) is Some
        &&& forall|k: int|
            0 <= k < v.cells.len() ==> (#[trigger] cell_addr(m, args, pt, v.cells[k])) is Some
        &&& forall|k: int|
            0 <= k < v.write_units.len() ==> (#[trigger] cell_addr(
                m,
                args,
                pt,
                v.write_units[k],
            )) is Some
    } by {
        lemma_row_defined_at(m, args, r, codec, b, n, pt);
    }
}

/// Two elements on two ranks share no byte.
proof fn lemma_ranks_pair(
    m: Mem,
    args: Args,
    r1: nat,
    r2: nat,
    b: nat,
    n: nat,
    p1: Point,
    p2: Point,
)
    requires
        args_ok(args, b, n),
        r1 < 2,
        r2 < 2,
        r1 != r2,
        p1.len() == 3,
        p2.len() == 3,
    ensures
        cell_bytes(m, args, p1, row_cell(r1)).disjoint(cell_bytes(m, args, p2, row_cell(r2))),
{
    lemma_row_cell(m, args, r1, b, n, p1);
    lemma_row_cell(m, args, r2, b, n, p2);
}

/// Any write unit of one rank's row view and any of the other's are separate.
proof fn lemma_ranks_units(
    m: Mem,
    args: Args,
    r1: nat,
    r2: nat,
    codec: CodecId,
    b: nat,
    n: nat,
    p1: Point,
    p2: Point,
    k1: int,
    k2: int,
)
    requires
        args_ok(args, b, n),
        r1 < 2,
        r2 < 2,
        r1 != r2,
        point_ok(m, args, row_view(r1, codec), p1),
        point_ok(m, args, row_view(r2, codec), p2),
        0 <= k1 < row_view(r1, codec).write_units.len(),
        0 <= k2 < row_view(r2, codec).write_units.len(),
    ensures
        units_separate(m, args, row_view(r1, codec), p1, k1, row_view(r2, codec), p2, k2),
{
    hide(eval_linear);
    lemma_row_view(r1, codec);
    lemma_row_view(r2, codec);
    lemma_row_point(m, args, r1, codec, b, n, p1);
    lemma_row_point(m, args, r2, codec, b, n, p2);
    lemma_ranks_pair(m, args, r1, r2, b, n, p1, p2);
}

/// The two ranks' row views share no byte: their buffers are on different devices.
pub proof fn lemma_ranks_separate(
    m: Mem,
    args: Args,
    r1: nat,
    r2: nat,
    codec: CodecId,
    b: nat,
    n: nat,
)
    requires
        args_ok(args, b, n),
        r1 < 2,
        r2 < 2,
        r1 != r2,
    ensures
        views_separate(m, args, row_view(r1, codec), row_view(r2, codec)),
{
    let (v1, v2) = (row_view(r1, codec), row_view(r2, codec));
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v1.write_units[k1]), cell_bytes(m, args, p2, v2.write_units[k2])]
        point_ok(m, args, v1, p1) && point_ok(m, args, v2, p2) && 0 <= k1 < v1.write_units.len()
            && 0 <= k2 < v2.write_units.len() implies units_separate(
        m,
        args,
        v1,
        p1,
        k1,
        v2,
        p2,
        k2,
    ) by {
        lemma_ranks_units(m, args, r1, r2, codec, b, n, p1, p2, k1, k2);
    }
}

/// Every element of every row has its point.
pub proof fn lemma_row_has_point(
    m: Mem,
    args: Args,
    r: nat,
    codec: CodecId,
    b: nat,
    n: nat,
    i: int,
    e: int,
)
    requires
        args_ok(args, b, n),
        0 <= i < b,
        0 <= e < n,
    ensures
        has_point(m, args, row_view(r, codec), i, 0, e),
{
    let pt = row_pt(i, e);
    lemma_row_point(m, args, r, codec, b, n, pt);
    assert(at_ije(m, args, row_view(r, codec), i, 0, e, pt));
}

// ---------------------------------------------------------------- Names
/// Item `i` is step `names[(-2, i)]`, at a unit key, a port member and a view point alike.
pub proof fn lemma_item_key(m: Mem, args: Args, pt: Point, n: GraphNodeId)
    requires
        pt.len() >= 1,
    ensures
        eval_affine(m, args, pt, item_target(n).group) == Some(-2int),
        eval_affine(m, args, pt, item_target(n).index) == Some(pt[0]),
{
    lemma_item_target(n);
    lemma_lin_const(args, pt, -2);
    lemma_lin_var(args, pt, dim(0), pt[0]);
    lemma_aff_without_words(m, args, pt, lin(-2, seq![]));
    lemma_aff_without_words(m, args, pt, lin(0, seq![(1int, dim(0))]));
}

/// Each member has `n` elements.
pub proof fn lemma_row_len(args: Args, r: nat, codec: CodecId, b: nat, n: nat, i: int, j: int)
    requires
        args_ok(args, b, n),
    ensures
        member_len(args, row_view(r, codec), i, j) == n,
        member_len_defined(args, row_view(r, codec), i, j),
{
    lemma_row_view(r, codec);
    lemma_lin_var(args, seq![i, j], Var::Param(p_n()), n as int);
}

/// Item `i`'s step and its sum.
pub proof fn lemma_reduce_item(m: Mem, args: Args, names: Names, i: int)
    requires
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        item_step(m, args, names, reduce_binding(), i) == Some(
            names[ItemKey { group: -2, index: i }],
        ),
        body_value_id(m, args, names, reduce_binding(), i, 0) == Some(sum_id(names, i)),
{
    lemma_reduce_bound();
    lemma_item_key(m, args, seq![i], n_sum());
}

/// Port `p`'s member of item `i` is that item's part on rank `p`.
pub proof fn lemma_reduce_part(m: Mem, args: Args, names: Names, p: int, i: int, j: int)
    requires
        names.contains_key(ItemKey { group: -2, index: i }),
        0 <= p < 2,
    ensures
        member_id(m, args, names, reduce_binding().inputs[p], i, j) == Some(
            part_value(names, i, p as nat),
        ),
{
    lemma_reduce_names(p);
    lemma_item_key(m, args, seq![i, j], n_part(p as nat));
    lemma_item_target(n_part(p as nat));
}

/// A rank's sum row is whole.
pub proof fn lemma_row_covered(m: Mem, args: Args, r: nat, codec: CodecId, b: nat, n: nat, i: int)
    requires
        args_ok(args, b, n),
        0 <= i < b,
    ensures
        member_len(args, row_view(r, codec), i, 0) == n,
        member_len_defined(args, row_view(r, codec), i, 0),
        row_covered(m, args, row_view(r, codec), i),
{
    lemma_row_view(r, codec);
    lemma_lin_var(args, seq![i, 0], Var::Param(p_n()), n as int);
    lemma_row_len(args, r, codec, b, n, i, 0);
    assert forall|e: int| 0 <= e < n implies #[trigger] has_point(
        m,
        args,
        row_view(r, codec),
        i,
        0,
        e,
    ) by {
        lemma_row_has_point(m, args, r, codec, b, n, i, e);
    }
}

// ---------------------------------------------------------------- The binding
/// The graph's reduction is the kernel's body node, and the ports read its parts in order.
proof fn lemma_reduce_static(w: EvaluationContext, codec: CodecId)
    requires
        is_split(w.operator_graph),
    ensures
        joint_node(w.operator_graph, reduce_joint(codec), reduce_names()),
{
    lemma_reduce_fields(codec);
    lemma_sum_node(w.operator_graph);
    lemma_item_target(n_sum());
    lemma_item_target(n_part(0));
    lemma_item_target(n_part(1));
    lemma_row_view(0, codec);
    lemma_row_view(1, codec);
}

/// The sum is declared `n` elements long.
proof fn lemma_reduce_len(args: Args, b: nat, n: nat, i: int)
    requires
        args_ok(args, b, n),
    ensures
        eval_linear(args, seq![i], param(p_n())) == Some(n as int),
{
    lemma_lin_var(args, seq![i], Var::Param(p_n()), n as int);
}

/// Rank `r` stores item `i`'s row whole.
proof fn lemma_row_stored(m: Mem, args: Args, r: nat, codec: CodecId, b: nat, n: nat, i: int)
    requires
        args_ok(args, b, n),
        0 <= i < b,
    ensures
        joint_stored(args, m, row_view(r, codec), i, n),
{
    lemma_row_covered(m, args, r, codec, b, n, i);
}

/// Item `i` names its step's sum, a value of the graph `n` elements long.
proof fn lemma_reduce_sum(
    w: EvaluationContext,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    n: nat,
    i: int,
)
    requires
        is_split(w.operator_graph),
        batch_ok(w, names, b, n),
        0 <= i < b,
    ensures
        item_step(m, args, names, joint_binding(reduce_names(), 2), i) == Some(
            names[ItemKey { group: -2, index: i }],
        ),
        instantiated(w.operator_graph, w.step_graph, sum_id(names, i)),
        (w.operator_graph.lens)(sum_id(names, i)) == n,
{
    lemma_reduce_fields(codec);
    lemma_reduce_joint(codec);
    lemma_sum_node(w.operator_graph);
    assert(names.contains_key(ItemKey { group: -2, index: i }));
    lemma_reduce_item(m, args, names, i);
}

/// Item `i`'s sum is a value of the graph, and both ranks store it whole.
proof fn lemma_reduce_whole(
    w: EvaluationContext,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    n: nat,
    i: int,
)
    requires
        is_split(w.operator_graph),
        args_ok(args, b, n),
        batch_ok(w, names, b, n),
        0 <= i < b,
    ensures
        joint_item(w, reduce_joint(codec), reduce_names(), args, names, m, i),
{
    reveal(joint_item);
    lemma_reduce_fields(codec);
    lemma_item_target(n_sum());
    lemma_reduce_sum(w, codec, args, names, m, b, n, i);
    lemma_reduce_len(args, b, n, i);
    lemma_row_stored(m, args, 0, codec, b, n, i);
    lemma_row_stored(m, args, 1, codec, b, n, i);
}

/// Item `i` is named, and its part on rank `p` has `n` elements.
proof fn lemma_part_len(w: EvaluationContext, names: Names, b: nat, n: nat, p: int, i: int)
    requires
        batch_ok(w, names, b, n),
        0 <= p < 2,
        0 <= i < b,
    ensures
        names.contains_key(ItemKey { group: -2, index: i }),
        (w.operator_graph.lens)(part_value(names, i, p as nat)) == n,
{
    assert(names.contains_key(ItemKey { group: -2, index: i }));
}

/// Port `p` of item `i` reads the one window step of the sum's input `p`, by name.
proof fn lemma_reduce_reads_names(
    w: EvaluationContext,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
    i: int,
)
    requires
        is_split(w.operator_graph),
        names.contains_key(ItemKey { group: -2, index: i }),
        0 <= p < 2,
    ensures
        ({
            let (ln, s) = (reduce_names(), names[ItemKey { group: -2, index: i }]);
            &&& item_step(m, args, names, joint_binding(ln, 2), i) == Some(s)
            &&& window_steps(w.step_graph, s, w.operator_graph.nodes[ln.out.node].inputs[p].window)
                == seq![s]
            &&& ln.ins[p].node == n_part(p as nat)
            &&& member_id(m, args, names, ln.ins[p], i, 0) == Some(part_value(names, i, p as nat))
        }),
{
    lemma_reduce_fields(codec);
    let s = names[ItemKey { group: -2, index: i }];
    lemma_reduce_joint(codec);
    lemma_sum_node(w.operator_graph);
    lemma_item_target(n_sum());
    lemma_item_target(n_part(p as nat));
    lemma_reduce_item(m, args, names, i);
    lemma_reduce_names(p);
    lemma_reduce_part(m, args, names, p, i, 0);
    lemma_now_window(w.step_graph, s, n_part(p as nat));
    assert(reduce_names().ins[p] == item_target(n_part(p as nat)));
}

/// Port `p` of item `i` holds `n` elements, each with a point.
proof fn lemma_reduce_reads_row(m: Mem, codec: CodecId, args: Args, b: nat, n: nat, p: int, i: int)
    requires
        args_ok(args, b, n),
        0 <= p < 2,
        0 <= i < b,
    ensures
        member_len(args, reduce_joint(codec).ins[p], i, 0) == n,
        member_len_defined(args, reduce_joint(codec).ins[p], i, 0),
        row_covered(m, args, reduce_joint(codec).ins[p], i),
{
    lemma_reduce_fields(codec);
    assert(reduce_joint(codec).ins[p] == row_view(p as nat, codec));
    lemma_row_covered(m, args, p as nat, codec, b, n, i);
}

/// Port `p` of item `i` reads the item's part from rank `p`, whole.
proof fn lemma_reduce_reads(
    w: EvaluationContext,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    n: nat,
    p: int,
    i: int,
)
    requires
        is_split(w.operator_graph),
        args_ok(args, b, n),
        batch_ok(w, names, b, n),
        0 <= p < 2,
        0 <= i < b,
    ensures
        joint_port(w, reduce_joint(codec), reduce_names(), args, names, m, p, i),
{
    lemma_reduce_fields(codec);
    let s = names[ItemKey { group: -2, index: i }];
    lemma_part_len(w, names, b, n, p, i);
    lemma_reduce_reads_names(w, codec, args, names, m, p, i);
    lemma_reduce_reads_row(m, codec, args, b, n, p, i);
    lemma_joint_port_intro(w, reduce_joint(codec), reduce_names(), args, names, m, p, i, s, s);
}

/// Rank `r`'s rows are its own bytes, all defined, in the batch's items only.
pub proof fn lemma_row_owned(m: Mem, args: Args, r: nat, codec: CodecId, b: nat, n: nat)
    requires
        args_ok(args, b, n),
        r < 2,
    ensures
        joint_owned(args, m, row_view(r, codec), b),
{
    assert forall|pt: Point| #[trigger] point_ok(m, args, row_view(r, codec), pt) implies pt.len()
        >= 2 && 0 <= pt[0] < b && pt[1] == 0 by {
        lemma_row_point(m, args, r, codec, b, n, pt);
    }
    lemma_row_injective(m, args, r, codec, b, n);
    lemma_row_defined(m, args, r, codec, b, n);
}

/// The two ranks' rows are owned, and apart.
proof fn lemma_reduce_owned(m: Mem, args: Args, codec: CodecId, b: nat, n: nat)
    requires
        args_ok(args, b, n),
    ensures
        joint_out(reduce_joint(codec), args, m, b),
{
    hide(views_separate);
    lemma_reduce_fields(codec);
    lemma_lin_var(args, Seq::empty(), Var::Param(p_b()), b as int);
    lemma_aff_without_words(m, args, Seq::empty(), param(p_b()));
    lemma_row_owned(m, args, 0, codec, b, n);
    lemma_row_owned(m, args, 1, codec, b, n);
    lemma_ranks_separate(m, args, 0, 1, codec, b, n);
    lemma_ranks_separate(m, args, 1, 0, codec, b, n);
}

/// Two items of a batch are two steps.
proof fn lemma_reduce_distinct(
    w: EvaluationContext,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    n: nat,
    i1: int,
    i2: int,
)
    requires
        batch_ok(w, names, b, n),
        0 <= i1 < b,
        0 <= i2 < b,
        i1 != i2,
    ensures
        item_step(m, args, names, reduce_binding(), i1) != item_step(
            m,
            args,
            names,
            reduce_binding(),
            i2,
        ),
{
    assert(names.contains_key(ItemKey { group: -2, index: i1 }) && names.contains_key(
        ItemKey { group: -2, index: i2 },
    ));
    lemma_reduce_item(m, args, names, i1);
    lemma_reduce_item(m, args, names, i2);
}

/// **The joint all-reduce's binding is valid**, at any entry memory.
pub proof fn lemma_reduce_binding(
    w: EvaluationContext,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    n: nat,
)
    requires
        is_split(w.operator_graph),
        args_ok(args, b, n),
        batch_ok(w, names, b, n),
    ensures
        binding_ok(w, reduce_contract(codec), reduce_binding(), args, names, m),
{
    lemma_reduce_fields(codec);
    let (l, ln) = (reduce_joint(codec), reduce_names());
    lemma_reduce_joint(codec);
    lemma_reduce_static(w, codec);
    lemma_reduce_owned(m, args, codec, b, n);
    assert forall|i: int| 0 <= i < b implies #[trigger] joint_item(w, l, ln, args, names, m, i) by {
        lemma_reduce_whole(w, codec, args, names, m, b, n, i);
    }
    assert forall|p: int, i: int| 0 <= p < l.ins.len() && 0 <= i < b implies #[trigger] joint_port(
        w,
        l,
        ln,
        args,
        names,
        m,
        p,
        i,
    ) by {
        lemma_reduce_reads(w, codec, args, names, m, b, n, p, i);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 implies #[trigger] item_step(
        m,
        args,
        names,
        joint_binding(ln, 2),
        i1,
    ) != #[trigger] item_step(m, args, names, joint_binding(ln, 2), i2) by {
        lemma_reduce_distinct(w, args, names, m, b, n, i1, i2);
    }
    lemma_joint_intro(w, l, ln, args, names, m, b);
    lemma_joint_binding(w, l, ln, args, names, m, b);
}

} // verus!
