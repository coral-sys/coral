//! Every point of a fact's box, each once, in lexicographic order. It refuses a box whose bounds
//! read a coordinate, and one of more than [`MAX_POINTS`] points.
#![allow(
    clippy::question_mark,
    clippy::len_zero,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use coral_plan_analysis::args::*;
use coral_plan_ir::data::*;
use crate::ints_refusal::IntsCause;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// A point's coordinates.
#[derive(Debug, PartialEq, Eq)]
pub struct Coords {
    /// The coordinates, in order.
    pub x: Vec<i64>,
}

/// `pt` is a point of the first `n` bounds.
pub(crate) open spec fn below(pt: Point, bs: Seq<i64>, n: int) -> bool {
    &&& pt.len() == n
    &&& forall|k: int| 0 <= k < n ==> 0 <= #[trigger] pt[k] < bs[k]
}

/// `ps` lists every point of the first `n` bounds, each once.
pub(crate) open spec fn lists(ps: Seq<Coords>, bs: Seq<i64>, n: int) -> bool {
    &&& forall|pt: Point| #[trigger]
        below(pt, bs, n) ==> exists|i: int| 0 <= i < ps.len() && pt_den(#[trigger] ps[i].x@) == pt
    &&& forall|i: int, j: int|
        0 <= i < j < ps.len() ==> pt_den(#[trigger] ps[i].x@) != pt_den(#[trigger] ps[j].x@)
}

/// The most points that `ints_ok` lists for one fact: those of a `Distinct` or an `Apart` fact, and
/// those at which a guard has to have a value. They lie in host memory, about 40 bytes a
/// coordinate. A fact that has to hold at each point is walked without a list ([`MAX_WALKED`]).
pub const MAX_POINTS: usize = 1 << 22;

/// The most points, and beginnings of points of one length, that the walk of one fact keeps which
/// has to hold at each of them. It lists none, so this bounds its time and not its memory.
/// DeepSeek-V4's attention over blocks has the longest: 1,056 lists of 4,096 places, each with 7
/// parts.
pub const MAX_WALKED: usize = 1 << 25;

/// `p` with one more coordinate.
pub(crate) fn extend(p: &Coords, x: i64) -> (r: Coords)
    ensures
        r.x@ == p.x@.push(x),
{
    let mut r = p.x.clone();
    r.push(x);
    Coords { x: r }
}

/// A pushed sequence contains what it contained, and the new element.
pub(crate) proof fn lemma_push_contains<T>(s: Seq<T>, x: T)
    ensures
        s.push(x).contains(x),
        forall|y: T| s.contains(y) ==> #[trigger] s.push(x).contains(y),
{
    assert(s.push(x)[s.len() as int] == x);
    assert forall|y: T| s.contains(y) implies #[trigger] s.push(x).contains(y) by {
        let k = choose|k: int| 0 <= k < s.len() && s[k] == y;
        assert(s.push(x)[k] == y);
    }
}

/// `q` lists the points of one more bound when `q[k]` is `ps[from[k].0]` with the coordinate
/// `from[k].1`, for every pair once.
proof fn lemma_lists_next(
    ps: Seq<Coords>,
    q: Seq<Coords>,
    from: Seq<(int, int)>,
    bs: Seq<i64>,
    n: int,
)
    requires
        0 <= n < bs.len(),
        lists(ps, bs, n),
        forall|i: int| 0 <= i < ps.len() ==> (#[trigger] ps[i]).x@.len() == n,
        from.len() == q.len(),
        forall|k: int|
            #![trigger q[k]]
            #![trigger from[k]]
            0 <= k < q.len() ==> 0 <= from[k].0 < ps.len() && 0 <= from[k].1 < bs[n] && q[k].x@
                == ps[from[k].0].x@.push(from[k].1 as i64),
        forall|k: int, l: int| 0 <= k < l < q.len() ==> #[trigger] from[k] != #[trigger] from[l],
        forall|h: int, x: int|
            0 <= h < ps.len() && 0 <= x < bs[n] ==> #[trigger] from.contains((h, x)),
    ensures
        lists(q, bs, n + 1),
{
    assert forall|pt: Point| #[trigger] below(pt, bs, n + 1) implies exists|k: int|
        0 <= k < q.len() && pt_den(#[trigger] q[k].x@) == pt by {
        let head = pt.take(n);
        assert(below(head, bs, n));
        let h = choose|h: int| 0 <= h < ps.len() && pt_den(#[trigger] ps[h].x@) == head;
        assert(from.contains((h, pt[n])));
        let k = choose|k: int| 0 <= k < from.len() && from[k] == (h, pt[n]);
        assert(q[k].x@ == ps[h].x@.push(pt[n] as i64));
        assert(pt_den(q[k].x@) =~= pt) by {
            assert forall|c: int| 0 <= c < n + 1 implies pt_den(q[k].x@)[c] == pt[c] by {
                if c < n {
                    assert(pt_den(ps[h].x@)[c] == head[c]);
                }
            }
        }
    }
    assert forall|k: int, l: int| 0 <= k < l < q.len() implies pt_den(#[trigger] q[k].x@) != pt_den(
        #[trigger] q[l].x@,
    ) by {
        let (u, v) = (from[k], from[l]);
        assert(u != v);
        if pt_den(q[k].x@) == pt_den(q[l].x@) {
            assert(pt_den(q[k].x@)[n] == u.1 && pt_den(q[l].x@)[n] == v.1);
            assert(pt_den(ps[u.0].x@) =~= pt_den(ps[v.0].x@)) by {
                assert forall|c: int| 0 <= c < n implies pt_den(ps[u.0].x@)[c] == pt_den(
                    ps[v.0].x@,
                )[c] by {
                    assert(pt_den(q[k].x@)[c] == pt_den(q[l].x@)[c]);
                }
            }
        }
    }
}

/// The points of one more bound `b`, from the points `ps` of the bounds before it.
fn next_points(ps: &[Coords], bs: &[i64], n: usize) -> (r: Option<Vec<Coords>>)
    requires
        n < bs@.len(),
        lists(ps@, bs@, n as int),
        forall|i: int| 0 <= i < ps@.len() ==> (#[trigger] ps@[i]).x@.len() == n,
    ensures
        r matches Some(q) ==> lists(q@, bs@, n + 1) && forall|i: int|
            0 <= i < q@.len() ==> (#[trigger] q@[i]).x@.len() == n + 1,
{
    let b = bs[n];
    let mut q: Vec<Coords> = Vec::new();
    let ghost mut from: Seq<(int, int)> = Seq::empty();  // q[k] is ps[from[k].0] with coordinate from[k].1
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            b == bs@[n as int],
            n < bs@.len(),
            from.len() == q@.len(),
            forall|k: int|
                #![trigger q@[k]]
                #![trigger from[k]]
                0 <= k < q@.len() ==> 0 <= from[k].0 < i && 0 <= from[k].1 < b && q@[k].x@
                    == ps@[from[k].0].x@.push(from[k].1 as i64),
            forall|k: int, l: int|
                0 <= k < l < q@.len() ==> #[trigger] from[k] != #[trigger] from[l],
            forall|h: int, x: int| 0 <= h < i && 0 <= x < b ==> #[trigger] from.contains((h, x)),
        decreases ps@.len() - i,
    {
        let mut x: i64 = 0;
        while x < b
            invariant
                i < ps@.len(),
                0 <= x,
                x <= b || b < 0 && x == 0,
                b == bs@[n as int],
                n < bs@.len(),
                from.len() == q@.len(),
                forall|k: int|
                    #![trigger q@[k]]
                    #![trigger from[k]]
                    0 <= k < q@.len() ==> 0 <= from[k].0 <= i && 0 <= from[k].1 < b && (from[k].0
                        == i ==> from[k].1 < x) && q@[k].x@ == ps@[from[k].0].x@.push(
                        from[k].1 as i64,
                    ),
                forall|k: int, l: int|
                    0 <= k < l < q@.len() ==> #[trigger] from[k] != #[trigger] from[l],
                forall|h: int, y: int|
                    0 <= h < i && 0 <= y < b ==> #[trigger] from.contains((h, y)),
                forall|y: int| 0 <= y < x ==> #[trigger] from.contains((i as int, y)),
            decreases b - x,
        {
            if q.len() >= MAX_POINTS {
                return None;
            }
            q.push(extend(&ps[i], x));
            proof {
                lemma_push_contains(from, (i as int, x as int));
                from = from.push((i as int, x as int));
            }
            x += 1;
        }
        i += 1;
    }
    proof {
        lemma_lists_next(ps@, q@, from, bs@, n as int);
    }
    Some(q)
}

/// Every point of a box, each once.
pub(crate) fn box_points(bs: &[i64]) -> (r: Option<Vec<Coords>>)
    ensures
        r matches Some(q) ==> lists(q@, bs@, bs@.len() as int),
{
    let none: Vec<i64> = Vec::new();
    let mut ps: Vec<Coords> = Vec::new();
    ps.push(Coords { x: none });
    assert(lists(ps@, bs@, 0)) by {
        assert forall|pt: Point| #[trigger] below(pt, bs@, 0) implies exists|i: int|
            0 <= i < ps@.len() && pt_den(#[trigger] ps@[i].x@) == pt by {
            assert(pt_den(ps@[0].x@) =~= pt);
        }
    }
    let mut n: usize = 0;
    while n < bs.len()
        invariant
            n <= bs@.len(),
            lists(ps@, bs@, n as int),
            forall|i: int| 0 <= i < ps@.len() ==> (#[trigger] ps@[i]).x@.len() == n,
        decreases bs@.len() - n,
    {
        ps =
        match next_points(ps.as_slice(), bs, n) {
            Some(q) => q,
            None => return None,
        };
        n += 1;
    }
    Some(ps)
}

/// A term that has a value at the empty point reads no coordinate, so it has that value at every
/// point.
pub(crate) proof fn lemma_no_dims(args: Args, pt: Point, l: Linear)
    requires
        eval_linear(args, Seq::empty(), l) is Some,
    ensures
        eval_linear(args, pt, l) == eval_linear(args, Seq::empty(), l),
{
    lemma_terms_no_dims(args, pt, l.terms, l.terms.len());
    lemma_strides_no_dims(args, pt, l.stride_terms, l.stride_terms.len());
}

proof fn lemma_terms_no_dims(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        sum_terms(args, Seq::empty(), ts, n) is Some,
    ensures
        sum_terms(args, pt, ts, n) == sum_terms(args, Seq::empty(), ts, n),
    decreases n,
{
    reveal(sum_terms);
    reveal(var_val);
    if n > 0 {
        lemma_terms_no_dims(args, pt, ts, (n - 1) as nat);
    }
}

proof fn lemma_strides_no_dims(args: Args, pt: Point, ss: Seq<(DimId, ParamId)>, n: nat)
    requires
        sum_strides(args, Seq::empty(), ss, n) is Some,
    ensures
        sum_strides(args, pt, ss, n) == sum_strides(args, Seq::empty(), ss, n),
    decreases n,
{
    reveal(sum_strides);
    reveal(var_val);
    if n > 0 {
        lemma_strides_no_dims(args, pt, ss, (n - 1) as nat);
    }
}

} // verus!
