//! **A box that several of an event's writes cover together** (`check_box_written_in_parts`), where
//! no single one does: a kernel that makes two values in one matrix writes both through one map,
//! and its contract declares a write for each. The box is cut along its innermost size into parts
//! that follow each other, and each part is asked as a box of its own (`check_box_written`): the
//! same steps and strides, a fixed innermost size, and a start after the parts before it. The parts
//! begin at element 0 and each begins where the one before it ends, so no element is left out.
//!
//! It is sound and not exact. A cut goes along the innermost size alone, a part is as long as a
//! fixed bound of a view or as what is left, and writes that overlap are not joined.
use crate::boxes::steps::*;
use crate::boxes::written::*;
use crate::boxes::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::table_words::copy_terms;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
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

/// A copy of the term.
fn copy_linear(l: &LinearData) -> (r: LinearData)
    ensures
        r.den() == l.den(),
{
    let r = LinearData {
        constant: l.constant,
        terms: copy_terms(&l.terms),
        stride_terms: slice_to_vec(l.stride_terms.as_slice()),
    };
    assert(r.den().terms =~= l.den().terms);
    r
}

/// `q` is box `k` with `c` for its innermost size.
spec fn is_part(k: TensorBoxSpec, q: TensorBoxSpec, c: u64) -> bool {
    &&& k.dims@.len() >= 1 && k.size_expressions@.len() < u32::MAX
    &&& q.element_bytes == k.element_bytes && q.strides@ == k.strides@
    &&& q.size_expressions@ == k.size_expressions@.push(SizeExpr::Constant(c))
    &&& q.dims@ == k.dims@.update(0, k.size_expressions@.len() as u32)
}

/// The box with `c` for its innermost size.
spec fn cut(b: BoxAt, c: int) -> BoxAt {
    BoxAt { dims: b.dims.update(0, c), ..b }
}

/// Element `ix` of the box that starts at `base` has byte `y`.
spec fn at_element(base: Addr, b: BoxAt, ix: Seq<int>, y: Addr) -> bool {
    y.device == base.device && base.offset + place(b, ix, b.dims.len()) <= y.offset < base.offset
        + place(b, ix, b.dims.len()) + b.element_bytes
}

/// The bytes of the elements whose innermost index is below `upto` are among `bytes`, at one
/// launch.
#[verifier::opaque]
spec fn first_among(p: Placed, args: Args, bytes: ISet<Addr>, upto: int) -> bool {
    p.at(args) matches Some(b) && (eval_linear(args, Seq::empty(), p.offset.den()) matches Some(o)
        && forall|ix: Seq<int>, y: Addr|
        #![trigger box_index(b, ix), at_element(addr_plus(args.base[BufferId(p.buffer as nat)], o), b, ix, y)]
        box_index(b, ix) && ix[0] < upto && at_element(
            addr_plus(args.base[BufferId(p.buffer as nat)], o),
            b,
            ix,
            y,
        ) ==> bytes.contains(y))
}

/// The same at every launch, of what event `e` declares as written.
#[verifier::opaque]
spec fn first_written(p: Placed, e: EventData, upto: int) -> bool {
    forall|args: Args, m: Mem|
        #![trigger params_in(args, p.frame.params@), ints_hold(e.den().int_pre, m, args)]
        params_in(args, p.frame.params@) && args.base.contains_key(BufferId(p.buffer as nat))
            && ints_hold(e.den().int_pre, m, args) ==> first_among(
            p,
            args,
            views_write_bytes(m, args, e.den().writes),
            upto,
        )
}

// ---------------------------------------------------------------- The box of a part
/// The first steps of a longer list give what the shorter one gives.
pub(crate) proof fn lemma_first_steps(
    a: Seq<SizeExpr>,
    b: Seq<SizeExpr>,
    nums: Seq<Option<u64>>,
    n: int,
)
    requires
        0 <= n <= a.len() <= b.len(),
        forall|i: int| 0 <= i < a.len() ==> a[i] == b[i],
    ensures
        steps_at(a, nums, n) == steps_at(b, nums, n),
    decreases n,
{
    if n > 0 {
        lemma_first_steps(a, b, nums, n - 1);
    }
}

/// A part's box is the box with that size.
proof fn lemma_part_at(k: TensorBoxSpec, q: TensorBoxSpec, c: u64, nums: Seq<Option<u64>>)
    requires
        is_part(k, q, c),
        box_at(k, nums) is Some,
        box_at(q, nums) is Some,
    ensures
        box_at(q, nums) == Some(cut(box_at(k, nums)->Some_0, c as int)),
{
    let n = k.size_expressions@.len() as int;
    let more = steps_at(q.size_expressions@, nums, n + 1)->Some_0;
    let got = steps_at(k.size_expressions@, nums, n)->Some_0;
    lemma_first_steps(k.size_expressions@, q.size_expressions@, nums, n);
    lemma_entry(q.size_expressions@, nums, n + 1, n);
    lemma_fixed(q.size_expressions@, nums, n, c);
    lemma_steps_len(k.size_expressions@, nums, n);
    assert(got == more.take(n));
    reveal(names);
    let (b, d) = (box_of(k, got), box_of(q, more));
    assert forall|i: int| 0 <= i < k.dims@.len() implies d.dims[i] == cut(b, c as int).dims[i] by {
        assert(k.dims@[i] < n);
    }
    assert(d.dims =~= cut(b, c as int).dims);
    assert forall|i: int| 0 <= i < k.strides@.len() implies d.strides[i] == b.strides[i] by {
        assert(k.strides@[i] < n);
    }
    assert(d.strides =~= b.strides);
}

/// An element of the box is one of the part that begins at element `from`, as far after that part's
/// start as it lies after it.
proof fn lemma_part_place(b: BoxAt, c: int, from: int, ix: Seq<int>, n: nat)
    requires
        box_index(b, ix) && b.dims.len() >= 1,
        from <= ix[0] < from + c,
        1 <= n <= b.dims.len(),
    ensures
        box_index(cut(b, c), ix.update(0, ix[0] - from)),
        place(cut(b, c), ix.update(0, ix[0] - from), n) == place(b, ix, n) - from * b.element_bytes,
    decreases n,
{
    reveal(box_index);
    let (d, jx) = (cut(b, c), ix.update(0, ix[0] - from));
    assert forall|i: int| 0 <= i < jx.len() implies 0 <= #[trigger] jx[i] < d.dims[i] by {
        assert(0 <= ix[i] < b.dims[i]);
    }
    assert(step_of(d, n - 1) == step_of(b, n - 1));
    if n == 1 {
        assert(place(b, ix, 0) == 0 && place(d, jx, 0) == 0);
        assert(place(b, ix, 1) == ix[0] * b.element_bytes);
        assert(place(d, jx, 1) == (ix[0] - from) * b.element_bytes);
        lemma_mul_is_distributive_sub_other_way(b.element_bytes, ix[0], from);
    } else {
        lemma_part_place(b, c, from, ix, (n - 1) as nat);
    }
}

/// **The next part**: what is written up to its start is written up to its end.
proof fn lemma_next(p: Placed, e: EventData, q: TensorBoxSpec, off: Linear, from: int, c: u64)
    requires
        p.known(),
        is_part(*p.spec, q, c),
        0 <= from && first_written(p, e, from),
        forall|args: Args| #[trigger]
            params_in(args, p.frame.params@) ==> (eval_linear(
                args,
                Seq::empty(),
                p.offset.den(),
            ) matches Some(o) ==> eval_linear(args, Seq::empty(), off) == Some(
                o + from * p.spec.element_bytes,
            )),
        box_written(*p.frame, q, p.arguments@, e, p.buffer as int, off),
    ensures
        first_written(p, e, from + c),
{
    reveal(first_written);
    reveal(box_written);
    assert forall|args: Args, m: Mem|
        #![trigger params_in(args, p.frame.params@), ints_hold(e.den().int_pre, m, args)]
        params_in(args, p.frame.params@) && args.base.contains_key(BufferId(p.buffer as nat))
            && ints_hold(e.den().int_pre, m, args) implies first_among(
        p,
        args,
        views_write_bytes(m, args, e.den().writes),
        from + c,
    ) by {
        reveal(first_among);
        let bytes = views_write_bytes(m, args, e.den().writes);
        let nums = numbers_of(args, p.arguments@);
        assert(first_among(p, args, bytes, from));
        assert(box_among(q, p.arguments@, p.buffer as int, off, args, bytes));
        let (b, o) = (p.at(args)->Some_0, eval_linear(args, Seq::empty(), p.offset.den())->Some_0);
        lemma_part_at(*p.spec, q, c, nums);
        let d = cut(b, c as int);
        let base = args.base[BufferId(p.buffer as nat)];
        let there = addr_plus(base, o + from * p.spec.element_bytes);
        assert(box_bytes(there, d).subset_of(bytes));
        assert(b.dims.len() == p.spec.dims@.len() && b.element_bytes == p.spec.element_bytes);
        assert forall|ix: Seq<int>, y: Addr|
            #![trigger box_index(b, ix), at_element(addr_plus(base, o), b, ix, y)]
            box_index(b, ix) && ix[0] < from + c && at_element(
                addr_plus(base, o),
                b,
                ix,
                y,
            ) implies bytes.contains(y) by {
            if ix[0] >= from {
                let jx = ix.update(0, ix[0] - from);
                lemma_part_place(b, c as int, from, ix, b.dims.len());
                assert(box_index(d, jx) && there.offset + place(d, jx, d.dims.len()) <= y.offset
                    < there.offset + place(d, jx, d.dims.len()) + d.element_bytes);
                assert(box_bytes(there, d).contains(y)) by {
                    reveal(box_bytes);
                }
            }
        }
    }
}

/// With every element below the largest innermost size the whole box is written.
proof fn lemma_whole(p: Placed, e: EventData, upto: int)
    requires
        p.known() && p.spec.dims@.len() >= 1,
        first_written(p, e, upto) && p.facts.dims@[0].hi <= upto,
    ensures
        box_written(*p.frame, *p.spec, p.arguments@, e, p.buffer as int, p.offset.den()),
{
    reveal(first_written);
    reveal(box_written);
    assert forall|args: Args, m: Mem|
        #![trigger params_in(args, p.frame.params@), ints_hold(e.den().int_pre, m, args)]
        params_in(args, p.frame.params@) && args.base.contains_key(BufferId(p.buffer as nat))
            && ints_hold(e.den().int_pre, m, args) implies box_among(
        *p.spec,
        p.arguments@,
        p.buffer as int,
        p.offset.den(),
        args,
        views_write_bytes(m, args, e.den().writes),
    ) by {
        let bytes = views_write_bytes(m, args, e.den().writes);
        assert(first_among(p, args, bytes, upto));
        reveal(first_among);
        reveal(sides_hold);
        reveal(sides_say);
        let (b, o) = (p.at(args)->Some_0, eval_linear(args, Seq::empty(), p.offset.den())->Some_0);
        let base = addr_plus(args.base[BufferId(p.buffer as nat)], o);
        assert(p.facts.dims@[0].says(b.dims[0]));
        assert forall|y: Addr| #[trigger] box_bytes(base, b).contains(y) implies bytes.contains(
            y,
        ) by {
            reveal(box_bytes);
            let ix = choose|ix: Seq<int>| #[trigger]
                box_index(b, ix) && base.offset + place(b, ix, b.dims.len()) <= y.offset
                    < base.offset + place(b, ix, b.dims.len()) + b.element_bytes;
            assert(at_element(base, b, ix, y));
            assert(ix[0] < b.dims[0]) by {
                reveal(box_index);
            }
        }
    }
}

// ---------------------------------------------------------------- The check
/// Whether the elements from `from` on, `c` along the innermost size, are written, where those
/// before them are.
fn check_part_written(p: &Placed, e: &EventData, from: u64, c: u64, steps: &mut u64) -> (r: bool)
    requires
        p.known(),
    ensures
        r ==> (first_written(*p, *e, from as int) ==> first_written(*p, *e, from + c)),
{
    if p.spec.dims.is_empty() || p.spec.size_expressions.len() >= u32::MAX as usize {
        return false;
    }
    let Some(far) = from.checked_mul(p.spec.element_bytes) else {
        return false;
    };
    if far > i64::MAX as u64 {
        return false;
    }
    let Some(constant) = p.offset.constant.checked_add(far as i64) else {
        return false;
    };
    let mut off = copy_linear(p.offset);
    off.constant = constant;
    let (mut own, mut dims) = (
        slice_to_vec(p.spec.size_expressions.as_slice()),
        slice_to_vec(p.spec.dims.as_slice()),
    );
    dims.set(0, own.len() as u32);
    own.push(SizeExpr::Constant(c));
    let q = TensorBoxSpec {
        element_bytes: p.spec.element_bytes,
        size_expressions: own,
        dims,
        strides: slice_to_vec(p.spec.strides.as_slice()),
        written: p.spec.written,
    };
    let Ok(x) = compute_side_facts(p.frame, &q, p.arguments, steps) else {
        return false;
    };
    let part = Placed {
        frame: p.frame,
        spec: &q,
        arguments: p.arguments,
        facts: &x,
        buffer: p.buffer,
        offset: &off,
        folded: false,
    };
    if !check_box_written(&part, e, steps) {
        return false;
    }
    proof {
        assert(is_part(*p.spec, q, c));
        assert(off.den().terms == p.offset.den().terms && off.den().stride_terms
            == p.offset.den().stride_terms);
        if first_written(*p, *e, from as int) {
            lemma_next(*p, *e, q, off.den(), from as int, c);
        }
    }
    true
}

/// The longest part from `from` on that is written, at most `left` long; 0 without one. A part is
/// as long as a fixed bound of one of the event's views. The longest is taken since the next part
/// has to begin where one of the writes does, not inside of it.
fn find_next_part_size(p: &Placed, e: &EventData, from: u64, left: u64, steps: &mut u64) -> (r: u64)
    requires
        p.known() && left > 0,
    ensures
        r <= left,
        r > 0 ==> (first_written(*p, *e, from as int) ==> first_written(*p, *e, from + r)),
{
    let mut best: u64 = 0;
    let mut i: usize = 0;
    while i < e.writes.len()
        invariant
            i <= e.writes@.len(),
            p.known() && left > 0 && best <= left,
            best > 0 ==> (first_written(*p, *e, from as int) ==> first_written(
                *p,
                *e,
                from + best,
            )),
        decreases e.writes@.len() - i,
    {
        let v = &e.writes[i];
        let mut j: usize = 0;
        while j < v.bounds.len()
            invariant
                v == &e.writes@[i as int] && i < e.writes@.len(),
                j <= v.bounds@.len(),
                p.known() && left > 0 && best <= left,
                best > 0 ==> (first_written(*p, *e, from as int) ==> first_written(
                    *p,
                    *e,
                    from + best,
                )),
            decreases v.bounds@.len() - j,
        {
            coral_graph_ir::steps::count(steps, 1);
            let l = &v.bounds[j];
            if l.terms.is_empty() && l.stride_terms.is_empty() && l.constant > 0 {
                let most = l.constant as u64;
                let c = if most < left {
                    most
                } else {
                    left
                };
                if c > best && check_part_written(p, e, from, c, steps) {
                    best = c;
                }
            }
            j += 1;
        }
        i += 1;
    }
    best
}

/// **Whether the writes of event `e` are shown to cover the box together**, a part of its innermost
/// size each.
pub(crate) fn check_box_written_in_parts(p: &Placed, e: &EventData, steps: &mut u64) -> (r: bool)
    requires
        p.known(),
    ensures
        r ==> box_written(*p.frame, *p.spec, p.arguments@, *e, p.buffer as int, p.offset.den()),
{
    if p.facts.dims.is_empty() || !check_never_above(p.frame, p.offset, p.offset) {
        return false;
    }
    let all = p.facts.dims[0].hi;
    let mut from: u64 = 0;
    proof {
        lemma_none(*p, *e);
    }
    while from < all
        invariant
            p.known() && p.facts.dims@.len() >= 1 && all == p.facts.dims@[0].hi,
            from <= all,
            first_written(*p, *e, from as int),
        decreases all - from,
    {
        let c = find_next_part_size(p, e, from, all - from, steps);
        if c == 0 {
            return false;
        }
        from += c;
    }
    proof {
        lemma_whole(*p, *e, from as int);
    }
    true
}

/// No element has an innermost index below 0.
proof fn lemma_none(p: Placed, e: EventData)
    requires
        p.known() && p.spec.dims@.len() >= 1,
        never_above(*p.frame, p.offset.den(), p.offset.den()),
    ensures
        first_written(p, e, 0),
{
    reveal(first_written);
    reveal(first_among);
    reveal(never_above);
    reveal(sides_hold);
    reveal(sides_say);
    reveal(box_index);
}

} // verus!
