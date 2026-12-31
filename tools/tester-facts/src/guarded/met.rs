//! Whether an affine term is not negative at every guarded point of a fact's box, checked while the
//! box is walked: one coordinate buffer, no list of points. Depth first, so the first bad point in
//! lexicographic order is the one refused.
use super::*;
use coral_plan_analysis::args::*;
use crate::box_points::*;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::*;
use crate::ints_refusal::IntsCause;
use crate::narrow::narrow;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the walk proves
/// Every guard is defined at every box point, and `c` is defined and not negative at every one
/// where they all hold.
pub(crate) open spec fn met_in_box(
    m: Mem,
    args: Args,
    ls: Seq<Linear>,
    gs: Seq<Affine>,
    c: Affine,
) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, ls.len(), ls) ==> guards_defined(m, args, pt, gs) && (guards_hold(
            m,
            args,
            pt,
            gs,
        ) ==> (eval_affine(m, args, pt, c) matches Some(x) && x >= 0))
}

/// `t.1` is defined and not negative at every box point with prefix `q` (of length `n`) where the
/// guards `t.0` all hold.
spec fn met_under(
    m: Mem,
    args: Args,
    bs: Seq<i64>,
    t: (Seq<Affine>, Affine),
    q: Point,
    n: int,
) -> bool {
    forall|pt: Point| #[trigger]
        below(pt, bs, bs.len() as int) && prefix(pt, n) == q && guards_hold(m, args, pt, t.0)
            ==> guard_ok(m, args, pt, t.1)
}

/// Where no point has all its guards holding, nothing is asked.
proof fn lemma_none_met(
    m: Mem,
    args: Args,
    bs: Seq<i64>,
    t: (Seq<Affine>, Affine),
    q: Point,
    n: int,
)
    requires
        no_point_under(m, args, bs, t.0, q, n),
    ensures
        met_under(m, args, bs, t, q, n),
{
}

/// `narrow`'s interval `r` leaves out only next coordinates where nothing is asked.
proof fn lemma_outside_met(
    m: Mem,
    args: Args,
    bs: Seq<i64>,
    t: (Seq<Affine>, Affine),
    q: Point,
    r: (int, int),
)
    requires
        q.len() < bs.len(),
        forall|y: int|
            0 <= y < bs[q.len() as int] && !(r.0 <= y < r.1) ==> #[trigger] no_point_under(
                m,
                args,
                bs,
                t.0,
                q.push(y),
                (q.len() + 1) as int,
            ),
    ensures
        forall|y: int|
            0 <= y < bs[q.len() as int] && !(r.0 <= y < r.1) ==> #[trigger] met_under(
                m,
                args,
                bs,
                t,
                q.push(y),
                (q.len() + 1) as int,
            ),
{
    assert forall|y: int|
        0 <= y < bs[q.len() as int] && !(r.0 <= y < r.1) implies #[trigger] met_under(
        m,
        args,
        bs,
        t,
        q.push(y),
        (q.len() + 1) as int,
    ) by {
        lemma_none_met(m, args, bs, t, q.push(y), (q.len() + 1) as int);
    }
}

/// A prefix is done when each of its children is.
proof fn lemma_children_met(m: Mem, args: Args, bs: Seq<i64>, t: (Seq<Affine>, Affine), q: Point)
    requires
        q.len() < bs.len(),
        forall|y: int|
            0 <= y < bs[q.len() as int] ==> #[trigger] met_under(
                m,
                args,
                bs,
                t,
                q.push(y),
                (q.len() + 1) as int,
            ),
    ensures
        met_under(m, args, bs, t, q, q.len() as int),
{
    let n = q.len() as int;
    assert forall|pt: Point| #[trigger]
        below(pt, bs, bs.len() as int) && prefix(pt, n) == q && guards_hold(
            m,
            args,
            pt,
            t.0,
        ) implies guard_ok(m, args, pt, t.1) by {
        assert(prefix(pt, n + 1) =~= prefix(pt, n).push(pt[n]));
        assert(met_under(m, args, bs, t, q.push(pt[n]), n + 1));
    }
}

/// A whole point is its own only extension.
proof fn lemma_point_met(m: Mem, args: Args, bs: Seq<i64>, t: (Seq<Affine>, Affine), q: Point)
    requires
        guard_ok(m, args, q, t.1),
    ensures
        met_under(m, args, bs, t, q, bs.len() as int),
{
    assert forall|pt: Point| #[trigger]
        below(pt, bs, bs.len() as int) && prefix(pt, bs.len() as int) == q implies guard_ok(
        m,
        args,
        pt,
        t.1,
    ) by {
        assert(prefix(pt, bs.len() as int) =~= pt);
    }
}

/// Done from the empty prefix, with every guard defined, is done for the box.
proof fn lemma_met_in_box(
    m: Mem,
    args: Args,
    ls: Seq<Linear>,
    bs: Seq<i64>,
    t: (Seq<Affine>, Affine),
)
    requires
        bs.len() == ls.len(),
        forall|pt: Point| #[trigger]
            in_box(args, pt, ls.len(), ls) <==> below(pt, bs, bs.len() as int),
        forall|j: int| 0 <= j < t.0.len() ==> #[trigger] defined_on(m, args, bs, t.0[j]),
        met_under(m, args, bs, t, Seq::empty(), 0),
    ensures
        met_in_box(m, args, ls, t.0, t.1),
{
    lemma_walk_defined(m, args, ls, bs, t.0);
    reveal(guard_ok);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, ls.len(), ls) && guards_hold(m, args, pt, t.0) implies (eval_affine(
        m,
        args,
        pt,
        t.1,
    ) matches Some(x) && x >= 0) by {
        assert(prefix(pt, 0) =~= Seq::<int>::empty());
        assert(guard_ok(m, args, pt, t.1));
    }
}

// ---------------------------------------------------------------- The walk
/// What one walk checks: the box, its guards with their depths, and the term that must not be
/// negative.
struct Goal<'a> {
    bs: &'a [i64],
    gs: &'a [AffineData],
    ds: &'a [usize],
    c: &'a AffineData,
}

/// The guards and the term `f` denotes.
spec fn goal_den(f: Goal) -> (Seq<Affine>, Affine) {
    (affines_den(f.gs@), f.c.den())
}

/// The term is defined and not negative at `q`.
fn met_at(m: &ByteMemory, args: &RealArgs, q: &[i64], c: &AffineData) -> (r: Result<(), IntsCause>)
    ensures
        r is Ok ==> guard_ok(m.mem(), args.den(), pt_den(q@), c.den()),
{
    reveal(guard_ok);
    match affine_at(m, args, q, c) {
        None => Err(IntsCause::ValueUndefined),
        Some(v) => if v < 0 {
            Err(IntsCause::Negative)
        } else {
            Ok(())
        },
    }
}

/// Counts one more kept prefix of length `n + 1`: a walk that would keep more than [`MAX_WALKED`]
/// of one length is refused.
fn count(made: &mut Vec<usize>, n: usize) -> (r: Result<(), IntsCause>)
    requires
        n < old(made)@.len(),
    ensures
        final(made)@.len() == old(made)@.len(),
{
    let k = made[n];
    if k >= MAX_WALKED {
        return Err(IntsCause::TooManyPoints);
    }
    made.set(n, k + 1);
    Ok(())
}

/// Checks every guarded point with prefix `q`. The next coordinate is tried only in the interval
/// `narrow` leaves, and a child is dropped where a guard of its depth fails, so at a whole point
/// all guards hold and only the term is evaluated. `made[n]` counts the prefixes of length `n + 1`
/// kept so far.
fn met_from(
    m: &ByteMemory,
    args: &RealArgs,
    f: &Goal,
    q: &mut Vec<i64>,
    made: &mut Vec<usize>,
) -> (r: Result<(), IntsCause>)
    requires
        old(q)@.len() <= f.bs@.len(),
        old(made)@.len() == f.bs@.len(),
        depths_ok(affines_den(f.gs@), f.ds@),
    ensures
        final(made)@.len() == old(made)@.len(),
        r is Ok ==> final(q)@ == old(q)@ && met_under(
            m.mem(),
            args.den(),
            f.bs@,
            goal_den(*f),
            pt_den(old(q)@),
            old(q)@.len() as int,
        ),
    decreases f.bs@.len() - old(q)@.len(),
{
    let ghost (mm, aa, t, p) = (m.mem(), args.den(), goal_den(*f), pt_den(q@));
    let n = q.len();
    if n == f.bs.len() {
        met_at(m, args, q.as_slice(), f.c)?;
        proof {
            lemma_point_met(mm, aa, f.bs@, t, p);
        }
        return Ok(());
    }
    let (lo, hi) = narrow(m, args, q.as_slice(), f.bs, f.gs, n)?;
    proof {
        lemma_outside_met(mm, aa, f.bs@, t, p, (lo as int, hi as int));
    }
    let n1 = n + 1;
    q.push(lo);
    let mut x: i64 = lo;
    while x < hi
        invariant
            n < f.bs@.len(),
            n1 == n + 1,
            0 <= x,
            hi <= f.bs@[n as int],
            mm == m.mem(),
            aa == args.den(),
            t == goal_den(*f),
            p == pt_den(old(q)@),
            old(q)@.len() == n,
            q@.len() == n + 1,
            q@.take(n as int) == old(q)@,
            made@.len() == f.bs@.len(),
            made@.len() == old(made)@.len(),
            depths_ok(t.0, f.ds@),
            forall|y: int|
                0 <= y < f.bs@[n as int] && !(x <= y < hi) ==> #[trigger] met_under(
                    mm,
                    aa,
                    f.bs@,
                    t,
                    p.push(y),
                    n + 1,
                ),
        decreases hi - x,
    {
        q.set(n, x);
        assert(q@.take(n as int) =~= old(q)@);
        assert(pt_den(q@) =~= p.push(x as int));
        if keeps(m, args, q.as_slice(), f.gs, f.ds, n1)? {
            count(made, n)?;
            met_from(m, args, f, q, made)?;
        } else {
            proof {
                lemma_not_ready(mm, aa, f.bs@, t.0, f.ds@, p.push(x as int), n + 1);
                lemma_none_met(mm, aa, f.bs@, t, p.push(x as int), n + 1);
            }
        }
        x += 1;
    }
    q.pop();
    assert(q@ =~= old(q)@);
    proof {
        lemma_children_met(mm, aa, f.bs@, t, p);
    }
    Ok(())
}

/// **`c` is not negative at every guarded point of the box** (`met_in_box`): every guard is checked
/// defined over the coordinates its words read, then the box is walked, `c` evaluated at each point
/// as the walk reaches it.
pub(crate) fn met_at_guarded_points(
    m: &ByteMemory,
    args: &RealArgs,
    bounds: &[LinearData],
    gs: &[AffineData],
    c: &AffineData,
) -> (r: Result<(), IntsCause>)
    ensures
        r is Ok ==> met_in_box(
            m.mem(),
            args.den(),
            linears_den(bounds@),
            affines_den(gs@),
            c.den(),
        ),
{
    let ghost (mm, aa, ls, t) = (
        m.mem(),
        args.den(),
        linears_den(bounds@),
        (affines_den(gs@), c.den()),
    );
    let (bs, e) = bound_values(args, bounds)?;
    proof {
        lemma_box_below(aa, ls, bs@);
    }
    if let Some(wi) = e {
        proof {
            lemma_empty_box(bs@, wi as int);
        }
        return Ok(());
    }
    let ds = guard_depths(m, args, bs.as_slice(), gs)?;
    let mut q: Vec<i64> = Vec::with_capacity(bs.len());
    assert(pt_den(q@) =~= Seq::<int>::empty());
    if keeps(m, args, q.as_slice(), gs, ds.as_slice(), 0)? {
        let mut made: Vec<usize> = vec![0; bs.len()];
        met_from(
            m,
            args,
            &Goal { bs: bs.as_slice(), gs, ds: ds.as_slice(), c },
            &mut q,
            &mut made,
        )?;
    } else {
        proof {
            lemma_not_ready(mm, aa, bs@, t.0, ds@, Seq::empty(), 0);
            lemma_none_met(mm, aa, bs@, t, Seq::empty(), 0);
        }
    }
    proof {
        lemma_met_in_box(mm, aa, ls, bs@, t);
    }
    Ok(())
}

} // verus!
