//! Packed tables (`sampler::table_view`): `b` rows of `n` elements of `width` bytes each, no gap
//! between rows. What a binding asks of a view: its points, its bytes, and that it reads no index
//! word.
use crate::joint::*;
use crate::local::*;
use crate::sampler::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use crate::terms::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// The launch runs `b` rows and buffer `t` is placed.
pub open spec fn table_ok(args: Args, t: BufferId, b: nat) -> bool {
    args.ints.contains_key(p_b()) && args.ints[p_b()] == b && args.base.contains_key(t)
}

pub proof fn lemma_table_point(
    m: Mem,
    args: Args,
    t: BufferId,
    width: nat,
    n: nat,
    codec: CodecId,
    b: nat,
    pt: Point,
)
    requires
        table_ok(args, t, b),
    ensures
        point_ok(m, args, table_view(t, width, n, codec), pt) <==> row_point(b, n, pt),
{
    let v = table_view(t, width, n, codec);
    lemma_table_view(t, width, n, codec);
    lemma_lin_var(args, pt, Var::Param(p_b()), b as int);
    lemma_lin_const(args, pt, 1);
    lemma_lin_const(args, pt, n as int);
    assert(eval_linear(args, pt, v.bounds[0]) == Some(b as int));
    assert(eval_linear(args, pt, v.bounds[1]) == Some(1int));
    assert(eval_linear(args, pt, v.bounds[2]) == Some(n as int));
}

/// Element `(i, 0, e)` is at byte `width * e + width * n * i`.
pub proof fn lemma_table_cell(m: Mem, args: Args, t: BufferId, width: nat, n: nat, pt: Point)
    requires
        args.base.contains_key(t),
        pt.len() == 3,
    ensures
        cell_addr(m, args, pt, table_cell(t, width, n)) == Some(
            addr_plus(args.base[t], width * pt[2] + (width * n) * pt[0]),
        ),
{
    let l = table_cell(t, width, n).offset.linear;
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    assert(l.terms[0] == (width as int, dim(2)));
    assert(l.terms[1] == ((width * n) as int, dim(0)));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + width * pt[2]));
    assert(sum_terms(args, pt, l.terms, 2) == Some(0 + width * pt[2] + (width * n) * pt[0]));
    lemma_aff_without_words(m, args, pt, l);
}

/// Two different elements are `width` bytes apart.
proof fn lemma_elements_apart(width: nat, n: nat, i1: int, e1: int, i2: int, e2: int)
    requires
        0 <= e1 < n,
        0 <= e2 < n,
        i1 != i2 || e1 != e2,
    ensures
        ({
            let (x, y) = (width * e1 + (width * n) * i1, width * e2 + (width * n) * i2);
            x + width <= y || y + width <= x
        }),
{
    let (x, y) = (i1 * n + e1, i2 * n + e2);
    lemma_cell_offset(width as int, n as int, i1, e1);
    lemma_cell_offset(width as int, n as int, i2, e2);
    if x == y {
        lemma_two_digits(n as int, i1, e1, i2, e2);
    } else if x < y {
        lemma_mul_inequality(x + 1, y, width as int);
        lemma_mul_is_distributive_add_other_way(width as int, x, 1);
        lemma_mul_is_commutative(width as int, x);
        lemma_mul_is_commutative(width as int, y);
    } else {
        lemma_mul_inequality(y + 1, x, width as int);
        lemma_mul_is_distributive_add_other_way(width as int, y, 1);
        lemma_mul_is_commutative(width as int, x);
        lemma_mul_is_commutative(width as int, y);
    }
}

proof fn lemma_table_pair(
    m: Mem,
    args: Args,
    t: BufferId,
    width: nat,
    n: nat,
    b: nat,
    p1: Point,
    p2: Point,
)
    requires
        args.base.contains_key(t),
        row_point(b, n, p1),
        row_point(b, n, p2),
        p1 != p2,
    ensures
        cell_bytes(m, args, p1, table_cell(t, width, n)).disjoint(
            cell_bytes(m, args, p2, table_cell(t, width, n)),
        ),
{
    lemma_table_cell(m, args, t, width, n, p1);
    lemma_table_cell(m, args, t, width, n, p2);
    if p1[0] == p2[0] && p1[2] == p2[2] {
        assert(p1 =~= p2);
    }
    lemma_elements_apart(width, n, p1[0], p1[2], p2[0], p2[2]);
}

/// The table owns its bytes: distinct at distinct points, all defined, at points of its `b` rows
/// only.
pub proof fn lemma_table_owned(
    m: Mem,
    args: Args,
    t: BufferId,
    width: nat,
    n: nat,
    codec: CodecId,
    b: nat,
)
    requires
        table_ok(args, t, b),
    ensures
        joint_owned(args, m, table_view(t, width, n, codec), b),
{
    hide(cell_addr);
    hide(cell_bytes);
    hide(point_ok);
    let v = table_view(t, width, n, codec);
    lemma_table_view(t, width, n, codec);
    assert forall|pt: Point| #[trigger] point_ok(m, args, v, pt) implies pt.len() >= 2 && 0 <= pt[0]
        < b && pt[1] == 0 by {
        lemma_table_point(m, args, t, width, n, codec, b, pt);
    }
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
        lemma_table_point(m, args, t, width, n, codec, b, p1);
        lemma_table_point(m, args, t, width, n, codec, b, p2);
        lemma_table_pair(m, args, t, width, n, b, p1, p2);
    }
    lemma_table_defined(m, args, t, width, n, codec);
}

proof fn lemma_table_defined(m: Mem, args: Args, t: BufferId, width: nat, n: nat, codec: CodecId)
    requires
        args.base.contains_key(t),
    ensures
        view_defined(m, args, table_view(t, width, n, codec)),
{
    let v = table_view(t, width, n, codec);
    lemma_table_view(t, width, n, codec);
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
        lemma_lin_const(args, pt, 0);
        lemma_table_cell(m, args, t, width, n, pt);
    }
}

/// Row `i` is one member of `n` elements, each with a point.
pub proof fn lemma_table_row(
    m: Mem,
    args: Args,
    t: BufferId,
    width: nat,
    n: nat,
    codec: CodecId,
    b: nat,
    i: int,
)
    requires
        table_ok(args, t, b),
        0 <= i < b,
    ensures
        joint_stored(args, m, table_view(t, width, n, codec), i, n),
{
    let v = table_view(t, width, n, codec);
    lemma_table_view(t, width, n, codec);
    lemma_lin_const(args, seq![i], 1);
    lemma_lin_const(args, seq![i, 0], n as int);
    assert forall|e: int| 0 <= e < n implies #[trigger] has_point(m, args, v, i, 0, e) by {
        lemma_table_point(m, args, t, width, n, codec, b, row_pt(i, e));
        assert(at_ije(m, args, v, i, 0, e, row_pt(i, e)));
    }
}

pub proof fn lemma_table_plain(t: BufferId, width: nat, n: nat, codec: CodecId)
    ensures
        view_no_index_words(table_view(t, width, n, codec)),
        view_flat(table_view(t, width, n, codec)),
{
    lemma_table_view(t, width, n, codec);
}

/// Tables on different devices share no byte.
// verus-lint: allow(spinoff-prover-cap): rlimit 595k -> 276k with the spinoff; without its hides it costs 568k
#[verifier::spinoff_prover]
pub proof fn lemma_tables_apart(
    m: Mem,
    args: Args,
    t1: BufferId,
    t2: BufferId,
    width: nat,
    n: nat,
    codec: CodecId,
)
    requires
        args.base.contains_key(t1),
        args.base.contains_key(t2),
        args.base[t1].device != args.base[t2].device,
    ensures
        views_separate(m, args, table_view(t1, width, n, codec), table_view(t2, width, n, codec)),
{
    let (v1, v2) = (table_view(t1, width, n, codec), table_view(t2, width, n, codec));
    lemma_table_view(t1, width, n, codec);
    lemma_table_view(t2, width, n, codec);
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
        lemma_table_cell(m, args, t1, width, n, p1);
        lemma_table_cell(m, args, t2, width, n, p2);
    }
}

} // verus!
