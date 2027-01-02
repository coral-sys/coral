//! **Several writes may hold one read together** (`written_together`), for `own_reads.rs`: a launch
//! that reads 64 bytes in one piece finds what two launches wrote, a half each, and the shape in
//! which either speaks of them says nothing of the bytes.
//!
//! The statement is by bytes. The check shows it by ranges. Every byte of the read lies in one
//! range, the widest that its offset takes over its box and the parameters' ranges. A write counts
//! where its cells fill a range without a hole, whatever the arguments are: its bounds are plain
//! numbers, and each step is at most as long as what the steps behind it fill. Both are sound and
//! not exact: a write of as many rows as a call has fills no range here, and is left to the
//! comparison of one view with one (`lies_in`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "the statements speak of a list by the place of each entry"
)]
use super::read::top;
use coral_plan_analysis::ranges::{linear_range, Ivl};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{in_ranges, params_in as args_in, val_in, within};
use coral_plan_analysis::written_first::waits;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::written_first::waited;
use coral_plan_ir::data::{CellData, EventData, VarData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{linears_den, LinearData};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    cell_bytes, cells_bytes, eval_affine, eval_linear, point_ok, sum_strides, sum_terms, sum_words,
    var_val, Addr, Args, Mem, Point, View,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{
    lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_division_less_than_divisor,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- What is claimed
/// Event `n` waits for the earlier event `at.0`, whose write `at.1` stores under no condition, and
/// the place of its unit `at.2` hangs on no index word.
spec fn counts_for(es: Seq<EventData>, n: int, at: (int, int, int)) -> bool {
    let w = es[at.0].writes@[at.1];
    &&& 0 <= at.0 < n && waited(es[n], at.0)
    &&& 0 <= at.1 < es[at.0].writes@.len() && 0 <= at.2 < w.write_units@.len()
    &&& w.guards@.len() == 0 && w.write_units@[at.2].offset.words@.len() == 0
}

/// That unit has the byte `x` at the point `q` of its write.
spec fn unit_has(
    es: Seq<EventData>,
    at: (int, int, int),
    m: Mem,
    args: Args,
    q: Point,
    x: Addr,
) -> bool {
    let w = es[at.0].writes@[at.1];
    point_ok(m, args, w.den(), q) && cell_bytes(m, args, q, w.write_units@[at.2].den()).contains(x)
}

/// An event before `n`, for which `n` waits, is stated to write the byte `x`.
spec fn byte_written(es: Seq<EventData>, n: int, m: Mem, args: Args, x: Addr) -> bool {
    exists|at: (int, int, int), q: Point|
        counts_for(es, n, at) && #[trigger] unit_has(es, at, m, args, q, x)
}

/// **Each byte of the read `r` of event `n` is one that an event before it, for which it waits, is
/// stated to write**, under no condition and at a place that no index word moves: for all arguments
/// in the ranges `ps`, and in any memory. One byte may be of another write than the next.
pub(super) closed spec fn written_together(
    ps: Seq<Ivl>,
    es: Seq<EventData>,
    n: int,
    r: View,
) -> bool {
    forall|m: Mem, args: Args, pt: Point, x: Addr|
        args_in(args, ps) && point_ok(m, args, r, pt) && #[trigger] cells_bytes(
            m,
            args,
            pt,
            r.cells,
        ).contains(x) ==> byte_written(es, n, m, args, x)
}

// ---------------------------------------------------------------- The range of a read
/// The offset of cell `c` is a number from `s.0` to `s.1` at each point of `v`.
spec fn stays_in(ps: Seq<Ivl>, v: ViewData, c: CellData, s: Ivl) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        args_in(args, ps) && #[trigger] point_ok(m, args, v.den(), pt) ==> (eval_affine(
            m,
            args,
            pt,
            c.offset.den(),
        ) matches Some(o) && s.0 <= o <= s.1)
}

/// The box of `v` lies in the ranges `ds`, and there the sum stays in `s`.
proof fn lemma_offset(ps: Seq<Ivl>, v: ViewData, c: CellData, ds: Seq<Ivl>, s: Ivl)
    requires
        c.offset.words@.len() == 0 && v.rank == v.bounds@.len() == ds.len(),
        forall|j: int, args: Args, pt: Point|
            0 <= j < ds.len() && args_in(args, ps) ==> (#[trigger] eval_linear(
                args,
                pt,
                v.bounds@[j].den(),
            ) matches Some(b) && b <= ds[j].1 + 1 && ds[j].0 == 0),
        forall|args: Args, pt: Point| #[trigger]
            in_ranges(args, pt, ps, ds) ==> val_in(eval_linear(args, pt, c.offset.linear.den()), s),
    ensures
        stays_in(ps, v, c, s),
{
    reveal(ViewData::den);
    reveal(in_ranges);
    assert forall|m: Mem, args: Args, pt: Point|
        args_in(args, ps) && #[trigger] point_ok(m, args, v.den(), pt) implies (eval_affine(
        m,
        args,
        pt,
        c.offset.den(),
    ) matches Some(o) && s.0 <= o <= s.1) by {
        let bs = linears_den(v.bounds@);
        assert forall|j: int| 0 <= j < ds.len() implies within(#[trigger] pt[j], ds[j]) by {
            assert(bs[j] == v.bounds@[j].den());
            assert(eval_linear(args, pt, bs[j]) is Some);
        }
        assert(in_ranges(args, pt, ps, ds));
        assert(sum_words(m, args, pt, c.offset.den().words, 0) == Some(0int));
    }
}

/// Where the offset of cell `c` lies over the box of `v`.
fn offset_range(ps: &Vec<Ivl>, v: &ViewData, c: &CellData) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> stays_in(ps@, *v, *c, s),
{
    if !c.offset.words.is_empty() || v.rank != v.bounds.len() as u64 {
        return None;
    }
    let mut ds: Vec<Ivl> = Vec::new();
    for k in 0..v.bounds.len()
        invariant
            ds@.len() == k,
            forall|j: int, args: Args, pt: Point|
                0 <= j < k && args_in(args, ps@) ==> (#[trigger] eval_linear(
                    args,
                    pt,
                    v.bounds@[j].den(),
                ) matches Some(b) && b <= ds@[j].1 + 1 && ds@[j].0 == 0),
    {
        let most = match top(&v.bounds[k], ps) {
            Some(t) => t.checked_sub(1),
            None => None,
        };
        let Some(last) = most else {
            return None;
        };
        ds.push((0, last));
    }
    let Some(s) = linear_range(&c.offset.linear, ps, &ds) else {
        return None;
    };
    proof {
        lemma_offset(ps@, *v, *c, ds@, s);
    }
    Some(s)
}

// ---------------------------------------------------------------- The range that a write fills
/// Term `i` of `l` is a step of coordinate `d` that no term before it has.
spec fn is_step(l: LinearData, i: int, d: u64) -> bool {
    l.terms@[i].1 == VarData::Dim(d) && forall|j: int|
        0 <= j < i ==> (#[trigger] l.terms@[j]).1 != VarData::Dim(d)
}

/// How many bytes the terms from `i` on fill, `width` at each place.
spec fn filled(l: LinearData, bs: Seq<LinearData>, width: int, i: int) -> int
    decreases l.terms@.len() - i,
{
    if 0 <= i < l.terms@.len() {
        filled(l, bs, width, i + 1) + match l.terms@[i].1 {
            VarData::Dim(d) => l.terms@[i].0 * (bs[d as int].constant - 1),
            _ => 0,
        }
    } else {
        width
    }
}

/// Each bound is a number from 1 on.
spec fn plain_box(bs: Seq<LinearData>) -> bool {
    forall|k: int|
        0 <= k < bs.len() ==> (#[trigger] bs[k]).constant >= 1 && bs[k].terms@.len() == 0
            && bs[k].stride_terms@.len() == 0
}

/// The terms from `i` on leave no hole: each step is at most as long as what those behind it fill.
spec fn no_hole(l: LinearData, bs: Seq<LinearData>, width: int, i: int) -> bool {
    forall|j: int|
        i <= j < l.terms@.len() ==> match (#[trigger] l.terms@[j]).1 {
            VarData::Dim(d) => d < bs.len() && is_step(l, j, d) && 0 <= l.terms@[j].0 <= filled(
                l,
                bs,
                width,
                j + 1,
            ),
            _ => false,
        }
}

/// `q` lies in the box.
spec fn inside(bs: Seq<LinearData>, q: Point) -> bool {
    q.len() == bs.len() && forall|k: int| 0 <= k < q.len() ==> 0 <= #[trigger] q[k] < bs[k].constant
}

/// The cell of unit `c` of `w` at the point `q` has the byte `x` of its buffer.
spec fn has_at(w: ViewData, c: CellData, m: Mem, args: Args, q: Point, x: int) -> bool {
    point_ok(m, args, w.den(), q) && (eval_affine(m, args, q, c.offset.den()) matches Some(o) && o
        <= x < o + c.width)
}

/// The cell of unit `c` of `w` at some point has it.
spec fn has_byte(w: ViewData, c: CellData, m: Mem, args: Args, x: int) -> bool {
    exists|q: Point| #[trigger] has_at(w, c, m, args, q, x)
}

/// The cells of unit `c` of `w` have every byte from `s.0` up to, not including, `s.1`.
spec fn fills(w: ViewData, c: CellData, s: Ivl) -> bool {
    forall|m: Mem, args: Args, x: int| s.0 <= x < s.1 ==> #[trigger] has_byte(w, c, m, args, x)
}

/// A coordinate that the first `n` terms do not have changes nothing of their sum.
proof fn lemma_unused(args: Args, l: LinearData, q: Point, d: u64, to: int, n: nat)
    requires
        n <= l.terms@.len() && d < q.len(),
        forall|j: int|
            0 <= j < n ==> (#[trigger] l.terms@[j]).1 is Dim && l.terms@[j].1 != VarData::Dim(d),
    ensures
        sum_terms(args, q.update(d as int, to), l.den().terms, n) == sum_terms(
            args,
            q,
            l.den().terms,
            n,
        ),
    decreases n,
{
    if n > 0 {
        lemma_unused(args, l, q, d, to, (n - 1) as nat);
        let t = l.terms@[n - 1];
        assert(l.den().terms[n - 1] == (t.0 as int, t.1.den()));
    }
}

/// The step to take: of `n` places `c` apart, the last one that is not past `rest`.
proof fn lemma_digit(c: int, n: int, rest: int, behind: int) -> (i: int)
    requires
        0 <= c <= behind && n >= 1 && 0 <= rest < behind + c * (n - 1),
    ensures
        0 <= i < n && 0 <= rest - c * i < behind,
{
    if c == 0 {
        lemma_mul_basics(n - 1);
        lemma_mul_basics(c);
        return 0;
    }
    let i = rest / c;
    lemma_fundamental_div_mod(rest, c);
    lemma_mod_division_less_than_divisor(rest, c);
    lemma_div_pos_is_pos(rest, c);
    if i < n {
        return i;
    }
    lemma_mul_inequality(n - 1, i, c);
    lemma_mul_is_commutative(n - 1, c);
    lemma_mul_is_commutative(i, c);
    n - 1
}

/// From a point whose first `i` terms come to `s`, the one whose cell has the byte `s + rest`.
proof fn lemma_find(
    args: Args,
    l: LinearData,
    bs: Seq<LinearData>,
    width: int,
    q: Point,
    i: int,
    rest: int,
) -> (r: Point)
    requires
        plain_box(bs) && no_hole(l, bs, width, 0) && inside(bs, q) && 0 <= i <= l.terms@.len(),
        sum_terms(args, q, l.den().terms, i as nat) is Some,
        0 <= rest < filled(l, bs, width, i),
    ensures
        inside(bs, r),
        sum_terms(args, r, l.den().terms, l.terms@.len()) matches Some(v) && v <= sum_terms(
            args,
            q,
            l.den().terms,
            i as nat,
        )->0 + rest < v + width,
    decreases l.terms@.len() - i,
{
    if i == l.terms@.len() {
        return q;
    }
    let t = l.terms@[i];
    assert(t.1 is Dim);
    let d = t.1->Dim_0;
    assert(is_step(l, i, d) && bs[d as int].constant >= 1);
    let k = lemma_digit(
        t.0 as int,
        bs[d as int].constant as int,
        rest,
        filled(l, bs, width, i + 1),
    );
    let q2 = q.update(d as int, k);
    assert forall|j: int| 0 <= j < i implies (#[trigger] l.terms@[j]).1 is Dim && l.terms@[j].1
        != VarData::Dim(d) by {}
    lemma_unused(args, l, q, d, k, i as nat);
    assert(l.den().terms[i] == (t.0 as int, t.1.den()));
    assert(var_val(args, q2, t.1.den()) == Some(k));
    lemma_find(args, l, bs, width, q2, i + 1, rest - t.0 * k)
}

/// A write of plain bounds and no hole fills its range.
proof fn lemma_fills(w: ViewData, c: CellData, s: Ivl)
    requires
        w.guards@.len() == 0 && w.rank == w.bounds@.len() && plain_box(w.bounds@),
        c.offset.words@.len() == 0 && c.offset.linear.stride_terms@.len() == 0,
        no_hole(c.offset.linear, w.bounds@, c.width as int, 0),
        s.0 == c.offset.linear.constant,
        s.1 == s.0 + filled(c.offset.linear, w.bounds@, c.width as int, 0),
    ensures
        fills(w, c, s),
{
    reveal(ViewData::den);
    let (l, bs) = (c.offset.linear, w.bounds@);
    assert forall|m: Mem, args: Args, x: int| s.0 <= x < s.1 implies #[trigger] has_byte(
        w,
        c,
        m,
        args,
        x,
    ) by {
        let first = Seq::new(bs.len(), |k: int| 0int);
        assert(inside(bs, first));
        assert(sum_terms(args, first, l.den().terms, 0) == Some(0int));
        let q = lemma_find(args, l, bs, c.width as int, first, 0, x - s.0);
        assert(sum_strides(args, q, l.den().stride_terms, 0) == Some(0int));
        assert(sum_words(m, args, q, c.offset.den().words, 0) == Some(0int));
        assert forall|k: int| 0 <= k < bs.len() implies eval_linear(
            args,
            q,
            #[trigger] linears_den(bs)[k],
        ) == Some(bs[k].constant as int) by {
            assert(linears_den(bs)[k] == bs[k].den());
            assert(sum_terms(args, q, bs[k].den().terms, 0) == Some(0int));
            assert(sum_strides(args, q, bs[k].den().stride_terms, 0) == Some(0int));
        }
        assert(has_at(w, c, m, args, q, x));
    }
}

/// Decides `plain_box`.
fn check_plain_box(w: &ViewData) -> (r: bool)
    ensures
        r ==> plain_box(w.bounds@),
{
    for k in 0..w.bounds.len()
        invariant
            forall|j: int|
                0 <= j < k ==> (#[trigger] w.bounds@[j]).constant >= 1 && w.bounds@[j].terms@.len()
                    == 0 && w.bounds@[j].stride_terms@.len() == 0,
    {
        let b = &w.bounds[k];
        if b.constant < 1 || !b.terms.is_empty() || !b.stride_terms.is_empty() {
            return false;
        }
    }
    true
}

/// The coordinate of term `i`, if none before it has the same.
fn step_of(c: &CellData, i: usize) -> (r: Option<u64>)
    requires
        i < c.offset.linear.terms@.len(),
    ensures
        r matches Some(d) ==> is_step(c.offset.linear, i as int, d),
{
    let ts = &c.offset.linear.terms;
    let VarData::Dim(d) = ts[i].1 else {
        return None;
    };
    for j in 0..i
        invariant
            i < ts@.len() && *ts == c.offset.linear.terms && ts@[i as int].1 == VarData::Dim(d),
            forall|x: int| 0 <= x < j ==> (#[trigger] ts@[x]).1 != VarData::Dim(d),
    {
        if let VarData::Dim(e) = ts[j].1 {
            if e == d {
                return None;
            }
        }
    }
    Some(d)
}

/// The range that unit `c` of the write `w` is shown to fill.
fn range_filled(w: &ViewData, c: &CellData) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> fills(*w, *c, s),
{
    let l = &c.offset.linear;
    if !w.guards.is_empty() || !c.offset.words.is_empty() || !l.stride_terms.is_empty() || w.rank
        != w.bounds.len() as u64 || c.width > i64::MAX as u64 || !check_plain_box(w) {
        return None;
    }
    let mut long = c.width as i64;
    let mut i: usize = l.terms.len();
    while i > 0
        invariant
            i <= l.terms@.len() && *l == c.offset.linear && plain_box(w.bounds@),
            long == filled(*l, w.bounds@, c.width as int, i as int),
            no_hole(*l, w.bounds@, c.width as int, i as int),
        decreases i,
    {
        i -= 1;
        let step = l.terms[i].0;
        let Some(d) = step_of(c, i) else {
            return None;
        };
        if d >= w.bounds.len() as u64 || step < 0 || step > long {
            return None;
        }
        assert(w.bounds@[d as int].constant >= 1);
        let Some(more) = step.checked_mul(w.bounds[d as usize].constant - 1) else {
            return None;
        };
        let Some(sum) = long.checked_add(more) else {
            return None;
        };
        long = sum;
    }
    let to = l.constant.checked_add(long)?;
    proof {
        lemma_fills(*w, *c, (l.constant, to));
    }
    Some((l.constant, to))
}

// ---------------------------------------------------------------- The check
/// A range that a write fills which counts for event `n`, in the buffer `b`.
spec fn range_counts(es: Seq<EventData>, n: int, b: u64, x: ((usize, usize, usize), Ivl)) -> bool {
    let at = (x.0.0 as int, x.0.1 as int, x.0.2 as int);
    let w = es[at.0].writes@[at.1];
    counts_for(es, n, at) && w.write_units@[at.2].buffer.0 == b && fills(
        w,
        w.write_units@[at.2],
        x.1,
    )
}

/// The ranges that the writes before event `n` fill in the buffer `b`.
fn ranges_before(es: &Vec<EventData>, n: usize, b: u64) -> (r: Vec<((usize, usize, usize), Ivl)>)
    requires
        n < es@.len(),
    ensures
        forall|i: int| 0 <= i < r@.len() ==> range_counts(es@, n as int, b, #[trigger] r@[i]),
{
    let mut out: Vec<((usize, usize, usize), Ivl)> = Vec::new();
    for m in 0..n
        invariant
            n < es@.len(),
            forall|i: int|
                0 <= i < out@.len() ==> range_counts(es@, n as int, b, #[trigger] out@[i]),
    {
        if !waits(&es[n], m) {
            continue;
        }
        let writes = &es[m].writes;
        for i in 0..writes.len()
            invariant
                m < n < es@.len() && waited(es@[n as int], m as int),
                *writes == es@[m as int].writes,
                forall|i: int|
                    0 <= i < out@.len() ==> range_counts(es@, n as int, b, #[trigger] out@[i]),
        {
            let w = &writes[i];
            for c in 0..w.write_units.len()
                invariant
                    m < n < es@.len() && waited(es@[n as int], m as int),
                    *writes == es@[m as int].writes && i < writes@.len() && *w == writes@[i as int],
                    forall|i: int|
                        0 <= i < out@.len() ==> range_counts(es@, n as int, b, #[trigger] out@[i]),
            {
                let unit = &w.write_units[c];
                if unit.buffer.0 != b || !w.guards.is_empty() || !unit.offset.words.is_empty() {
                    continue;
                }
                if let Some(s) = range_filled(w, unit) {
                    out.push(((m, i, c), s));
                    assert(range_counts(es@, n as int, b, ((m, i, c), s)));
                }
            }
        }
    }
    out
}

/// The offset `x` lies in one of the ranges.
spec fn in_one(all: Seq<((usize, usize, usize), Ivl)>, x: int) -> bool {
    exists|i: int| 0 <= i < all.len() && (#[trigger] all[i]).1.0 <= x < all[i].1.1
}

/// Offsets that are covered up to one inside range `i` are covered up to its end.
proof fn lemma_further(all: Seq<((usize, usize, usize), Ivl)>, i: int, from: int, at: int)
    requires
        0 <= i < all.len() && all[i].1.0 <= at,
        forall|x: int| from <= x < at ==> #[trigger] in_one(all, x),
    ensures
        forall|x: int| from <= x < all[i].1.1 ==> #[trigger] in_one(all, x),
{
    assert forall|x: int| from <= x < all[i].1.1 implies #[trigger] in_one(all, x) by {
        if at <= x {
            assert(all[i].1.0 <= x < all[i].1.1);
        }
    }
}

/// Whether the ranges `all` have every offset from `from` up to, not including, `to`.
fn check_covered(all: &Vec<((usize, usize, usize), Ivl)>, from: i64, to: i64) -> (r: bool)
    ensures
        r ==> forall|x: int| from <= x < to ==> #[trigger] in_one(all@, x),
{
    let mut at = from;
    while at < to
        invariant
            forall|x: int| from <= x < at ==> #[trigger] in_one(all@, x),
        decreases
                if at < to {
                    to - at
                } else {
                    0
                },
    {
        let was = at;
        for i in 0..all.len()
            invariant
                was <= at,
                forall|x: int| from <= x < at ==> #[trigger] in_one(all@, x),
        {
            let (_, s) = all[i];
            if s.0 <= at && at < s.1 {
                proof {
                    lemma_further(all@, i as int, from as int, at as int);
                }
                at = s.1;
            }
        }
        if at == was {
            return false;
        }
    }
    true
}

/// Ranges that hold the range of a read hold its bytes.
proof fn lemma_together(
    ps: Seq<Ivl>,
    es: Seq<EventData>,
    n: int,
    r: ViewData,
    s: Ivl,
    all: Seq<((usize, usize, usize), Ivl)>,
)
    requires
        r.cells@.len() == 1 && stays_in(ps, r, r.cells@[0], s),
        forall|i: int|
            0 <= i < all.len() ==> range_counts(es, n, r.cells@[0].buffer.0, #[trigger] all[i]),
        forall|x: int| s.0 <= x < s.1 + r.cells@[0].width ==> #[trigger] in_one(all, x),
    ensures
        written_together(ps, es, n, r.den()),
{
    reveal(ViewData::den);
    let c = r.cells@[0];
    assert forall|m: Mem, args: Args, pt: Point, x: Addr|
        args_in(args, ps) && point_ok(m, args, r.den(), pt) && #[trigger] cells_bytes(
            m,
            args,
            pt,
            r.den().cells,
        ).contains(x) implies byte_written(es, n, m, args, x) by {
        let k = choose|k: int|
            0 <= k < r.den().cells.len() && #[trigger] cell_bytes(
                m,
                args,
                pt,
                r.den().cells[k],
            ).contains(x);
        assert(r.den().cells[k] == c.den());
        let base = args.base[c.den().buffer];
        let off = x.offset - base.offset;
        assert(in_one(all, off));
        let i = choose|i: int| 0 <= i < all.len() && (#[trigger] all[i]).1.0 <= off < all[i].1.1;
        let at = (all[i].0.0 as int, all[i].0.1 as int, all[i].0.2 as int);
        assert(range_counts(es, n, c.buffer.0, all[i]));
        let w = es[at.0].writes@[at.1];
        let u = w.write_units@[at.2];
        assert(has_byte(w, u, m, args, off));
        let q = choose|q: Point| #[trigger] has_at(w, u, m, args, q, off);
        assert(unit_has(es, at, m, args, q, x));
    }
}

/// Whether the writes before event `n` are shown to hold together the bytes of `r`, a view of one
/// cell.
pub(super) fn check_written_together(
    ps: &Vec<Ivl>,
    es: &Vec<EventData>,
    n: usize,
    r: &ViewData,
) -> (yes: bool)
    requires
        n < es@.len() && r.cells@.len() == 1,
    ensures
        yes ==> written_together(ps@, es@, n as int, r.den()),
{
    let c = &r.cells[0];
    let Some(s) = offset_range(ps, r, c) else {
        return false;
    };
    if c.width > i64::MAX as u64 {
        return false;
    }
    let Some(to) = s.1.checked_add(c.width as i64) else {
        return false;
    };
    let all = ranges_before(es, n, c.buffer.0);
    if !check_covered(&all, s.0, to) {
        return false;
    }
    proof {
        lemma_together(ps@, es@, n as int, *r, s, all@);
    }
    true
}

} // verus!
