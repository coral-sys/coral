//! **A box whose last two sizes follow each other without a gap is written where the box with those
//! two as one is** (`check_folded_box_written`). A kernel that cuts its product into parts writes
//! the sums through a map of three sizes: the numbers of a row, the live rows, the parts. A part
//! starts after the live rows of the one before it, so that stride changes with the plan's rows,
//! and no coordinate of a view moves by it. The contract declares the same bytes as one run of
//! rows, parts times live rows of them. So the last two sizes are taken as their product, and that
//! box is asked (`check_box_written`).
//!
//! It is sound and not exact: the last two sizes alone are folded, once, and where two of the
//! launch's numbers are multiplied a bound is compared by its limits only. A size that is a product
//! is compared with a bound in a folded box alone, so what `written.rs` and `parts.rs` take without
//! it they take by the same steps.
#[cfg(verus_keep_ghost)]
use crate::boxes::parts::lemma_first_steps;
use crate::boxes::steps::*;
use crate::boxes::written::*;
use crate::boxes::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_table_entry;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
use coral_plan_analysis::room::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// `q` is box `k` with its sizes `h` and `h + 1`, the last two, as one.
spec fn is_fold(k: TensorBoxSpec, q: TensorBoxSpec, h: int) -> bool {
    &&& 0 <= h && k.dims@.len() == h + 2 && k.strides@.len() == h + 1 && k.size_expressions@.len()
        < u32::MAX && follows(k, h)
    &&& q.element_bytes == k.element_bytes && q.strides@ == k.strides@.take(h)
    &&& q.size_expressions@ == k.size_expressions@.push(SizeExpr::Times(k.dims@[h], k.dims@[h + 1]))
    &&& q.dims@ == k.dims@.take(h).push(k.size_expressions@.len() as u32)
}

/// The box with its sizes `h` and `h + 1`, the last two, as one.
spec fn folded(b: BoxAt, h: int) -> BoxAt {
    BoxAt {
        element_bytes: b.element_bytes,
        dims: b.dims.take(h).push(b.dims[h] * b.dims[h + 1]),
        strides: b.strides.take(h),
    }
}

/// Element `ix` of the box by the sizes of the folded one.
spec fn folded_index(b: BoxAt, ix: Seq<int>, h: int) -> Seq<int> {
    ix.take(h).push(ix[h] + b.dims[h] * ix[h + 1])
}

/// The box of the folded sizes is the folded box.
proof fn lemma_fold_at(k: TensorBoxSpec, q: TensorBoxSpec, h: int, nums: Seq<Option<u64>>)
    requires
        is_fold(k, q, h),
        box_at(k, nums) is Some,
        box_at(q, nums) is Some,
    ensures
        box_at(q, nums) == Some(folded(box_at(k, nums)->Some_0, h)),
{
    let n = k.size_expressions@.len() as int;
    let more = steps_at(q.size_expressions@, nums, n + 1)->Some_0;
    let got = steps_at(k.size_expressions@, nums, n)->Some_0;
    lemma_first_steps(k.size_expressions@, q.size_expressions@, nums, n);
    lemma_entry(q.size_expressions@, nums, n + 1, n);
    lemma_product(q.size_expressions@, nums, n, k.dims@[h], k.dims@[h + 1]);
    lemma_steps_len(k.size_expressions@, nums, n);
    assert(got == more.take(n));
    reveal(names);
    let (d, f) = (box_of(q, more), folded(box_of(k, got), h));
    assert forall|i: int| 0 <= i < h + 1 implies d.dims[i] == f.dims[i] by {
        assert(k.dims@[i] < n);
        assert(k.dims@[h + 1] < n);
    }
    assert(d.dims =~= f.dims);
    assert forall|i: int| 0 <= i < h implies d.strides[i] == f.strides[i] by {
        assert(k.strides@[i] < n);
    }
    assert(d.strides =~= f.strides);
}

/// By the sizes that both have, an element starts at the same place.
proof fn lemma_same_place(b: BoxAt, h: int, ix: Seq<int>, n: nat)
    requires
        0 <= h && b.dims.len() == h + 2 && b.strides.len() == h + 1 && ix.len() == h + 2,
        n <= h,
    ensures
        place(folded(b, h), folded_index(b, ix, h), n) == place(b, ix, n),
    decreases n,
{
    if n > 0 {
        lemma_same_place(b, h, ix, (n - 1) as nat);
        assert(step_of(folded(b, h), n - 1) == step_of(b, n - 1));
    }
}

/// **Every element of the box is one of the folded box, at the same place.**
proof fn lemma_fold_place(b: BoxAt, h: int, ix: Seq<int>)
    requires
        0 <= h && b.dims.len() == h + 2 && b.strides.len() == h + 1,
        box_index(b, ix),
        step_of(b, h + 1) == step_of(b, h) * b.dims[h],
    ensures
        box_index(folded(b, h), folded_index(b, ix, h)),
        place(folded(b, h), folded_index(b, ix, h), (h + 1) as nat) == place(b, ix, (h + 2) as nat),
{
    reveal(box_index);
    let (d, jx, s) = (folded(b, h), folded_index(b, ix, h), step_of(b, h));
    assert(0 <= ix[h] < b.dims[h] && 0 <= ix[h + 1] < b.dims[h + 1]);
    let (i, j, size) = (ix[h], ix[h + 1], b.dims[h]);
    lemma_table_entry(size, j, i, b.dims[h + 1]);
    assert(jx[h] * s == i * s + j * (s * size)) by {
        lemma_mul_is_distributive_add_other_way(s, i, size * j);
        lemma_mul_is_commutative(size, j);
        lemma_mul_is_associative(j, size, s);
        lemma_mul_is_commutative(size, s);
    }
    assert forall|i: int| 0 <= i < jx.len() implies 0 <= #[trigger] jx[i] < d.dims[i] by {
        if i < h {
            assert(0 <= ix[i] < b.dims[i]);
        }
    }
    lemma_same_place(b, h, ix, h as nat);
    assert(step_of(d, h) == s);
    assert(place(d, jx, (h + 1) as nat) == place(d, jx, h as nat) + jx[h] * s);
    assert(place(b, ix, (h + 1) as nat) == place(b, ix, h as nat) + ix[h] * s);
    assert(place(b, ix, (h + 2) as nat) == place(b, ix, (h + 1) as nat) + ix[h + 1] * step_of(
        b,
        h + 1,
    ));
}

/// **What writes the folded box writes the box.**
proof fn lemma_folded(p: Placed, e: EventData, q: TensorBoxSpec, h: int)
    requires
        p.known(),
        is_fold(*p.spec, q, h),
        box_written(*p.frame, q, p.arguments@, e, p.buffer as int, p.offset.den()),
    ensures
        box_written(*p.frame, *p.spec, p.arguments@, e, p.buffer as int, p.offset.den()),
{
    reveal(box_written);
    let off = p.offset.den();
    assert forall|args: Args, m: Mem|
        #![trigger params_in(args, p.frame.params@), ints_hold(e.den().int_pre, m, args)]
        params_in(args, p.frame.params@) && args.base.contains_key(BufferId(p.buffer as nat))
            && ints_hold(e.den().int_pre, m, args) implies box_among(
        *p.spec,
        p.arguments@,
        p.buffer as int,
        off,
        args,
        views_write_bytes(m, args, e.den().writes),
    ) by {
        let (bytes, nums) = (
            views_write_bytes(m, args, e.den().writes),
            numbers_of(args, p.arguments@),
        );
        assert(box_among(q, p.arguments@, p.buffer as int, off, args, bytes));
        reveal(sides_hold);
        let b = box_at(*p.spec, nums)->Some_0;
        lemma_fold_at(*p.spec, q, h, nums);
        lemma_follows(*p.spec, nums, h);
        let d = folded(b, h);
        let base = addr_plus(
            args.base[BufferId(p.buffer as nat)],
            eval_linear(args, Seq::empty(), off)->Some_0,
        );
        assert(box_bytes(base, d).subset_of(bytes));
        assert forall|y: Addr| #[trigger] box_bytes(base, b).contains(y) implies bytes.contains(
            y,
        ) by {
            reveal(box_bytes);
            let ix = choose|ix: Seq<int>| #[trigger]
                box_index(b, ix) && base.offset + place(b, ix, b.dims.len()) <= y.offset
                    < base.offset + place(b, ix, b.dims.len()) + b.element_bytes;
            lemma_fold_place(b, h, ix);
            assert(d.dims.len() == h + 1 && b.dims.len() == h + 2);
            assert(box_index(d, folded_index(b, ix, h)));
            assert(box_bytes(base, d).contains(y));
        }
    }
}

// ---------------------------------------------------------------- A size that is a number of the
// launch, some times
/// `size_within` of a size that is a number of the launch times a fixed one, in either order: the
/// bound is never below that many times the number.
pub(crate) fn check_product_within(p: &Placed, i: usize, bound: &LinearData) -> (r: bool)
    requires
        p.known() && i < p.spec.dims@.len(),
    ensures
        r ==> size_within(*p, i as int, bound.den()),
{
    let q = p.spec.dims[i] as usize;
    if q >= p.spec.size_expressions.len() {
        return false;
    }
    let SizeExpr::Times(a, b) = p.spec.size_expressions[q] else {
        return false;
    };
    check_times_within(p, i, (a, b), bound) || check_times_within(p, i, (b, a), bound)
}

/// The same where the first of the two steps `by` is the launch's number.
fn check_times_within(p: &Placed, i: usize, by: (u32, u32), bound: &LinearData) -> (r: bool)
    requires
        p.known() && i < p.spec.dims@.len() && p.spec.dims@[i as int]
            < p.spec.size_expressions@.len(),
        p.spec.size_expressions@[p.spec.dims@[i as int] as int] == SizeExpr::Times(by.0, by.1)
            || p.spec.size_expressions@[p.spec.dims@[i as int] as int] == SizeExpr::Times(
            by.1,
            by.0,
        ),
    ensures
        r ==> size_within(*p, i as int, bound.den()),
{
    let (a, b) = (by.0 as usize, by.1 as usize);
    if a >= p.spec.size_expressions.len() || b >= p.spec.size_expressions.len() {
        return false;
    }
    let (SizeExpr::Arg(c), SizeExpr::Constant(n)) = (
        p.spec.size_expressions[a],
        p.spec.size_expressions[b],
    ) else {
        return false;
    };
    if c as usize >= p.arguments.len() || n > i64::MAX as u64 {
        return false;
    }
    let ArgData::Scalar { value: size, .. } = &p.arguments[c as usize] else {
        return false;
    };
    if !check_times_never_above(p.frame, n as i64, &size.linear, bound) {
        return false;
    }
    proof {
        lemma_times_within(*p, i as int, by, (c, n), bound.den());
    }
    true
}

/// A size that is `of.1` times number `of.0` of the launch is within a bound that so many times
/// that number never passes.
proof fn lemma_times_within(p: Placed, i: int, by: (u32, u32), of: (u32, u64), bound: Linear)
    requires
        p.known() && 0 <= i < p.spec.dims@.len() && p.spec.dims@[i]
            < p.spec.size_expressions@.len(),
        p.spec.size_expressions@[p.spec.dims@[i] as int] == SizeExpr::Times(by.0, by.1)
            || p.spec.size_expressions@[p.spec.dims@[i] as int] == SizeExpr::Times(by.1, by.0),
        by.0 < p.spec.size_expressions@.len() && p.spec.size_expressions@[by.0 as int]
            == SizeExpr::Arg(of.0),
        by.1 < p.spec.size_expressions@.len() && p.spec.size_expressions@[by.1 as int]
            == SizeExpr::Constant(of.1),
        of.0 < p.arguments@.len(),
        p.arguments@[of.0 as int] matches ArgData::Scalar { value, .. } && times_never_above(
            *p.frame,
            of.1 as int,
            value.linear.den(),
            bound,
        ),
    ensures
        size_within(p, i, bound),
{
    reveal(size_within);
    reveal(sides_hold);
    reveal(times_never_above);
    let q = p.spec.dims@[i] as int;
    assert forall|args: Args| #[trigger] params_in(args, p.frame.params@) implies (p.at(
        args,
    ) matches Some(b) && eval_linear(args, Seq::empty(), bound) matches Some(v) && b.dims[i]
        <= v) by {
        let nums = numbers_of(args, p.arguments@);
        lemma_carried(p.spec.size_expressions@, nums, by.0 as int, of.0);
        lemma_fixed(p.spec.size_expressions@, nums, by.1 as int, of.1);
        if p.spec.size_expressions@[q] == SizeExpr::Times(by.0, by.1) {
            lemma_product(p.spec.size_expressions@, nums, q, by.0, by.1);
        } else {
            lemma_product(p.spec.size_expressions@, nums, q, by.1, by.0);
        }
        lemma_mul_is_commutative(
            of.1 as int,
            eval_linear(
                args,
                Seq::empty(),
                p.arguments@[of.0 as int]->Scalar_value.linear.den(),
            )->Some_0,
        );
    }
}

// ---------------------------------------------------------------- The check
/// **Whether the writes of event `e` are shown to cover the box with its last two sizes as one**,
/// where the last follows the one before it.
pub(crate) fn check_folded_box_written(p: &Placed, e: &EventData, steps: &mut u64) -> (r: bool)
    requires
        p.known(),
    ensures
        r ==> box_written(*p.frame, *p.spec, p.arguments@, *e, p.buffer as int, p.offset.den()),
{
    let (rank, n) = (p.spec.dims.len(), p.spec.size_expressions.len());
    if rank < 2 || p.spec.strides.len() != rank - 1 || n >= u32::MAX as usize
        || !check_stride_follows(p.spec, rank - 2) {
        return false;
    }
    let h = rank - 2;
    let (mut own, mut dims) = (
        slice_to_vec(p.spec.size_expressions.as_slice()),
        slice_to_vec(p.spec.dims.as_slice()),
    );
    let mut strides = slice_to_vec(p.spec.strides.as_slice());
    own.push(SizeExpr::Times(p.spec.dims[h], p.spec.dims[h + 1]));
    dims.truncate(h);
    dims.push(n as u32);
    strides.truncate(h);
    let q = TensorBoxSpec {
        element_bytes: p.spec.element_bytes,
        size_expressions: own,
        dims,
        strides,
        written: p.spec.written,
    };
    let Ok(x) = compute_side_facts(p.frame, &q, p.arguments, steps) else {
        return false;
    };
    let one = Placed {
        frame: p.frame,
        spec: &q,
        arguments: p.arguments,
        facts: &x,
        buffer: p.buffer,
        offset: p.offset,
        folded: true,
    };
    if !check_box_written(&one, e, steps) {
        return false;
    }
    proof {
        assert(q.dims@ =~= p.spec.dims@.take(h as int).push(n as u32));
        assert(q.strides@ =~= p.spec.strides@.take(h as int));
        assert(is_fold(*p.spec, q, h as int));
        lemma_folded(*p, *e, q, h as int);
    }
    true
}

} // verus!
