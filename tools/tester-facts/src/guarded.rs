//! The guarded walk of a fact's box: the points `ints_ok` evaluates a fact at, without listing the
//! whole box.
//!
//! A term's value at a point depends only on the coordinates it reads (`lemma_agree_affine`). So a
//! guard is defined at every point of the box once it is defined at every point of the sub-box over
//! its own coordinates, and a guard whose coordinates are all fixed already decides every extension
//! of the prefix.
use coral_plan_analysis::args::*;
use crate::box_points::*;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::*;
use crate::ints_refusal::IntsCause;
use crate::narrow::narrow;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

pub(crate) mod defined;
pub(crate) mod met;
use defined::guard_defined;

verus! {

/// Variable `v` reads only coordinates in `c` (an item term reads coordinate 0).
pub(crate) open spec fn var_in(v: Var, c: ISet<int>) -> bool {
    match v {
        Var::Dim(d) => c.contains(d.0 as int),
        Var::Param(_) => true,
        Var::ItemDiv(_) | Var::ItemMod(_) => c.contains(0),
    }
}

/// Linear term `l` reads only coordinates in `c`.
pub(crate) open spec fn linear_in(l: Linear, c: ISet<int>) -> bool {
    &&& forall|t: int| 0 <= t < l.terms.len() ==> var_in(#[trigger] l.terms[t].1, c)
    &&& forall|t: int|
        0 <= t < l.stride_terms.len() ==> c.contains((#[trigger] l.stride_terms[t]).0.0 as int)
}

/// Affine term `a` reads only coordinates in `c`: its linear part and every word's index.
pub(crate) open spec fn affine_in(a: Affine, c: ISet<int>) -> bool {
    &&& linear_in(a.linear, c)
    &&& forall|w: int| 0 <= w < a.words.len() ==> linear_in((#[trigger] a.words[w]).1.index, c)
}

/// Points `p` and `q` both have every coordinate of `c`, with one value each.
pub(crate) open spec fn agree(p: Point, q: Point, c: ISet<int>) -> bool {
    forall|d: int| #[trigger] c.contains(d) ==> 0 <= d < p.len() && d < q.len() && p[d] == q[d]
}

pub(crate) proof fn lemma_agree_var(args: Args, p: Point, q: Point, c: ISet<int>, v: Var)
    requires
        var_in(v, c),
        agree(p, q, c),
    ensures
        var_val(args, p, v) == var_val(args, q, v),
{
    reveal(var_val);
    match v {
        Var::Dim(d) => {
            assert(c.contains(d.0 as int));
        },
        Var::ItemDiv(_) | Var::ItemMod(_) => {
            assert(c.contains(0));
        },
        _ => {},
    }
}

proof fn lemma_agree_terms(
    args: Args,
    p: Point,
    q: Point,
    c: ISet<int>,
    ts: Seq<(int, Var)>,
    n: nat,
)
    requires
        n <= ts.len(),
        forall|t: int| 0 <= t < ts.len() ==> var_in(#[trigger] ts[t].1, c),
        agree(p, q, c),
    ensures
        sum_terms(args, p, ts, n) == sum_terms(args, q, ts, n),
    decreases n,
{
    reveal(sum_terms);
    if n > 0 {
        lemma_agree_terms(args, p, q, c, ts, (n - 1) as nat);
        lemma_agree_var(args, p, q, c, ts[n - 1].1);
    }
}

proof fn lemma_agree_strides(
    args: Args,
    p: Point,
    q: Point,
    c: ISet<int>,
    ss: Seq<(DimId, ParamId)>,
    n: nat,
)
    requires
        n <= ss.len(),
        forall|t: int| 0 <= t < ss.len() ==> c.contains((#[trigger] ss[t]).0.0 as int),
        agree(p, q, c),
    ensures
        sum_strides(args, p, ss, n) == sum_strides(args, q, ss, n),
    decreases n,
{
    reveal(sum_strides);
    if n > 0 {
        lemma_agree_strides(args, p, q, c, ss, (n - 1) as nat);
        lemma_agree_var(args, p, q, c, Var::Dim(ss[n - 1].0));
        lemma_agree_var(args, p, q, c, Var::Param(ss[n - 1].1));
    }
}

/// **A linear term has one value at two points that agree on the coordinates it reads.**
pub(crate) proof fn lemma_agree_linear(args: Args, p: Point, q: Point, c: ISet<int>, l: Linear)
    requires
        linear_in(l, c),
        agree(p, q, c),
    ensures
        eval_linear(args, p, l) == eval_linear(args, q, l),
{
    lemma_agree_terms(args, p, q, c, l.terms, l.terms.len());
    lemma_agree_strides(args, p, q, c, l.stride_terms, l.stride_terms.len());
}

pub(crate) proof fn lemma_agree_words(
    m: Mem,
    args: Args,
    p: Point,
    q: Point,
    c: ISet<int>,
    ws: Seq<(int, Word)>,
    n: nat,
)
    requires
        n <= ws.len(),
        forall|w: int| 0 <= w < ws.len() ==> linear_in((#[trigger] ws[w]).1.index, c),
        agree(p, q, c),
    ensures
        sum_words(m, args, p, ws, n) == sum_words(m, args, q, ws, n),
    decreases n,
{
    reveal(sum_words);
    if n > 0 {
        lemma_agree_words(m, args, p, q, c, ws, (n - 1) as nat);
        lemma_agree_linear(args, p, q, c, ws[n - 1].1.index);
        assert(word_addr(args, p, ws[n - 1].1) == word_addr(args, q, ws[n - 1].1));
    }
}

/// **An affine term has one value at two points that agree on the coordinates it reads**, at one
/// memory.
pub(crate) proof fn lemma_agree_affine(
    m: Mem,
    args: Args,
    p: Point,
    q: Point,
    c: ISet<int>,
    a: Affine,
)
    requires
        affine_in(a, c),
        agree(p, q, c),
    ensures
        eval_affine(m, args, p, a) == eval_affine(m, args, q, a),
{
    lemma_agree_linear(args, p, q, c, a.linear);
    lemma_agree_words(m, args, p, q, c, a.words, a.words.len());
}

// ---------------------------------------------------------------- The coordinates a guard reads
/// The coordinates marked in `mk`.
pub(crate) open spec fn mask_set(mk: Seq<bool>) -> ISet<int> {
    ISet::new(|d: int| 0 <= d < mk.len() && mk[d])
}

fn check_var_in(v: &VarData, mk: &[bool]) -> (r: bool)
    ensures
        r ==> var_in(v.den(), mask_set(mk@)),
{
    match v {
        VarData::Dim(d) => (*d as usize) < mk.len() && *d < usize::MAX as u64 && mk[*d as usize],
        VarData::Param(_) => true,
        VarData::ItemDiv(_) | VarData::ItemMod(_) => !mk.is_empty() && mk[0],
    }
}

/// Linear term `l` reads only the marked coordinates.
fn check_linear_in(l: &LinearData, mk: &[bool]) -> (r: bool)
    ensures
        r ==> linear_in(l.den(), mask_set(mk@)),
{
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|x: int| 0 <= x < t ==> var_in((#[trigger] l.terms@[x]).1.den(), mask_set(mk@)),
        decreases l.terms@.len() - t,
    {
        if !check_var_in(&l.terms[t].1, mk) {
            return false;
        }
        t += 1;
    }
    let mut t: usize = 0;
    while t < l.stride_terms.len()
        invariant
            t <= l.stride_terms@.len(),
            forall|x: int|
                0 <= x < l.terms@.len() ==> var_in((#[trigger] l.terms@[x]).1.den(), mask_set(mk@)),
            forall|x: int|
                0 <= x < t ==> mask_set(mk@).contains((#[trigger] l.stride_terms@[x]).0 as int),
        decreases l.stride_terms@.len() - t,
    {
        let d = l.stride_terms[t].0;
        if !((d as usize) < mk.len() && d < usize::MAX as u64 && mk[d as usize]) {
            return false;
        }
        t += 1;
    }
    proof {
        let ld = l.den();
        assert forall|x: int| 0 <= x < ld.terms.len() implies var_in(
            #[trigger] ld.terms[x].1,
            mask_set(mk@),
        ) by {
            assert(ld.terms[x].1 == l.terms@[x].1.den());
        }
        assert forall|x: int| 0 <= x < ld.stride_terms.len() implies mask_set(mk@).contains(
            (#[trigger] ld.stride_terms[x]).0.0 as int,
        ) by {
            assert(ld.stride_terms[x].0.0 == l.stride_terms@[x].0);
        }
    }
    true
}

/// Affine term `a` reads only the marked coordinates.
fn check_affine_in(a: &AffineData, mk: &[bool]) -> (r: bool)
    ensures
        r ==> affine_in(a.den(), mask_set(mk@)),
{
    if !check_linear_in(&a.linear, mk) {
        return false;
    }
    let mut w: usize = 0;
    while w < a.words.len()
        invariant
            w <= a.words@.len(),
            linear_in(a.linear.den(), mask_set(mk@)),
            forall|x: int|
                0 <= x < w ==> linear_in((#[trigger] a.words@[x]).1.index.den(), mask_set(mk@)),
        decreases a.words@.len() - w,
    {
        if !check_linear_in(&a.words[w].1.index, mk) {
            return false;
        }
        w += 1;
    }
    proof {
        let ad = a.den();
        assert forall|x: int| 0 <= x < ad.words.len() implies linear_in(
            (#[trigger] ad.words[x]).1.index,
            mask_set(mk@),
        ) by {
            assert(ad.words[x].1.index == a.words@[x].1.index.den());
        }
    }
    true
}

fn mark(mk: &mut Vec<bool>, d: u64) {
    if (d as usize) < mk.len() && d < usize::MAX as u64 {
        mk.set(d as usize, true);
    }
}

fn mark_linear(mk: &mut Vec<bool>, l: &LinearData) {
    let mut t: usize = 0;
    while t < l.terms.len()
        decreases l.terms@.len() - t,
    {
        match &l.terms[t].1 {
            VarData::Dim(d) => mark(mk, *d),
            VarData::ItemDiv(_) | VarData::ItemMod(_) => mark(mk, 0),
            VarData::Param(_) => {},
        }
        t += 1;
    }
    let mut t: usize = 0;
    while t < l.stride_terms.len()
        decreases l.stride_terms@.len() - t,
    {
        mark(mk, l.stride_terms[t].0);
        t += 1;
    }
}

/// The coordinates (below `rank`) that guard `a` reads, checked: `None` when it reads one past the
/// box.
fn mask_of(a: &AffineData, rank: usize) -> (r: Option<Vec<bool>>)
    ensures
        r matches Some(mk) ==> mk@.len() == rank && affine_in(a.den(), mask_set(mk@)),
{
    let mut mk: Vec<bool> = Vec::new();
    let mut i: usize = 0;
    while i < rank
        invariant
            i <= rank,
            mk@.len() == i,
        decreases rank - i,
    {
        mk.push(false);
        i += 1;
    }
    mark_linear(&mut mk, &a.linear);
    let mut w: usize = 0;
    while w < a.words.len()
        decreases a.words@.len() - w,
    {
        mark_linear(&mut mk, &a.words[w].1.index);
        w += 1;
    }
    if mk.len() == rank && check_affine_in(a, mk.as_slice()) {
        Some(mk)
    } else {
        None
    }
}

// ---------------------------------------------------------------- Every guard is defined at every
// point of the box
/// `pt` with every coordinate outside `mk` set to 0.
pub(crate) open spec fn project(pt: Point, mk: Seq<bool>) -> Point {
    Seq::new(
        pt.len(),
        |d: int|
            if mk[d] {
                pt[d]
            } else {
                0
            },
    )
}

// ---------------------------------------------------------------- The pruned walk
/// The first `n` coordinates of `pt`.
pub(crate) open spec fn prefix(pt: Point, n: int) -> Point {
    pt.subrange(0, n)
}

/// Guard `g` is defined and not negative at `q`.
#[verifier::opaque]
pub(crate) open spec fn guard_ok(m: Mem, args: Args, q: Point, g: Affine) -> bool {
    eval_affine(m, args, q, g) matches Some(v) && v >= 0
}

/// Every guard of depth `n` (all its coordinates below `n`) is defined and not negative at `q`.
pub(crate) open spec fn ready_ok(
    m: Mem,
    args: Args,
    q: Point,
    gs: Seq<Affine>,
    ds: Seq<usize>,
    n: int,
) -> bool {
    forall|j: int| 0 <= j < gs.len() && ds[j] == n ==> #[trigger] guard_ok(m, args, q, gs[j])
}

/// Guard `j` reads only coordinates below its depth `ds[j]`.
pub(crate) open spec fn depths_ok(gs: Seq<Affine>, ds: Seq<usize>) -> bool {
    &&& ds.len() == gs.len()
    &&& forall|j: int|
        0 <= j < gs.len() ==> affine_in(#[trigger] gs[j], ISet::new(|d: int| 0 <= d < ds[j]))
}

/// `ps` holds the `n`-prefixes of every box point where all guards hold; each a prefix of the box,
/// each once.
pub(crate) open spec fn covers(
    m: Mem,
    args: Args,
    bs: Seq<i64>,
    gs: Seq<Affine>,
    ps: Seq<Coords>,
    n: int,
) -> bool {
    &&& forall|pt: Point| #[trigger]
        below(pt, bs, bs.len() as int) && guards_hold(m, args, pt, gs) ==> exists|i: int|
            0 <= i < ps.len() && pt_den(#[trigger] ps[i].x@) == prefix(pt, n)
    &&& forall|i: int| 0 <= i < ps.len() ==> below(pt_den(#[trigger] ps[i].x@), bs, n)
    &&& forall|i: int, j: int|
        0 <= i < j < ps.len() ==> pt_den(#[trigger] ps[i].x@) != pt_den(#[trigger] ps[j].x@)
}

/// A guard of depth `n` has the same value at a box point and at its `n`-prefix.
proof fn lemma_ready_prefix(m: Mem, args: Args, pt: Point, g: Affine, d: usize)
    requires
        d <= pt.len(),
        affine_in(g, ISet::new(|c: int| 0 <= c < d)),
    ensures
        eval_affine(m, args, prefix(pt, d as int), g) == eval_affine(m, args, pt, g),
{
    let c = ISet::new(|x: int| 0 <= x < d);
    assert(agree(prefix(pt, d as int), pt, c));
    lemma_agree_affine(m, args, prefix(pt, d as int), pt, c, g);
}

/// The child of prefix `ps[h]` with coordinate `y`.
pub(crate) open spec fn child(ps: Seq<Coords>, h: int, y: int) -> Point {
    pt_den(ps[h].x@).push(y)
}

/// No box point with prefix `c` (of length `n`) has all its guards holding: dropping `c` loses
/// nothing.
pub(crate) open spec fn no_point_under(
    m: Mem,
    args: Args,
    bs: Seq<i64>,
    gs: Seq<Affine>,
    c: Point,
    n: int,
) -> bool {
    forall|pt: Point| #[trigger]
        below(pt, bs, bs.len() as int) && prefix(pt, n) == c ==> !guards_hold(m, args, pt, gs)
}

/// A child where a guard of depth `n` fails has no point under it where all guards hold.
proof fn lemma_not_ready(
    m: Mem,
    args: Args,
    bs: Seq<i64>,
    gs: Seq<Affine>,
    ds: Seq<usize>,
    c: Point,
    n: int,
)
    requires
        depths_ok(gs, ds),
        c.len() == n,
        n <= bs.len(),
        !ready_ok(m, args, c, gs, ds, n),
    ensures
        no_point_under(m, args, bs, gs, c, n),
{
    let j = choose|j: int|
        0 <= j < gs.len() && ds[j] == n && !#[trigger] guard_ok(m, args, c, gs[j]);
    reveal(guard_ok);
    assert forall|pt: Point| #[trigger]
        below(pt, bs, bs.len() as int) && prefix(pt, n) == c implies !guards_hold(
        m,
        args,
        pt,
        gs,
    ) by {
        lemma_ready_prefix(m, args, pt, gs[j], ds[j]);
    }
}

/// One more coordinate: `q[k]` is `ps[from[k].0]` with the coordinate `from[k].1`, each pair once,
/// and every child that keeps the guards of depth `n + 1` is there. Then `q` covers the
/// `n + 1`-prefixes.
proof fn lemma_grow(
    m: Mem,
    args: Args,
    bs: Seq<i64>,
    gs: Seq<Affine>,
    ds: Seq<usize>,
    w: (Seq<Coords>, Seq<Coords>, Seq<(int, int)>, int),
)
    requires
        0 <= w.3 < bs.len(),
        covers(m, args, bs, gs, w.0, w.3),
        forall|i: int| 0 <= i < w.0.len() ==> (#[trigger] w.0[i]).x@.len() == w.3,
        depths_ok(gs, ds),
        w.2.len() == w.1.len(),
        forall|k: int|
            #![trigger w.1[k]]
            #![trigger w.2[k]]
            0 <= k < w.1.len() ==> 0 <= w.2[k].0 < w.0.len() && 0 <= w.2[k].1 < bs[w.3] && w.1[k].x@
                == w.0[w.2[k].0].x@.push(w.2[k].1 as i64),
        forall|k: int, l: int| 0 <= k < l < w.1.len() ==> #[trigger] w.2[k] != #[trigger] w.2[l],
        forall|h: int, y: int|
            0 <= h < w.0.len() && 0 <= y < bs[w.3] ==> #[trigger] w.2.contains((h, y))
                || no_point_under(m, args, bs, gs, child(w.0, h, y), w.3 + 1),
    ensures
        covers(m, args, bs, gs, w.1, w.3 + 1),
{
    let (ps, q, from, n) = w;
    assert forall|pt: Point| #[trigger]
        below(pt, bs, bs.len() as int) && guards_hold(m, args, pt, gs) implies exists|k: int|
        0 <= k < q.len() && pt_den(#[trigger] q[k].x@) == prefix(pt, n + 1) by {
        let h = choose|h: int| 0 <= h < ps.len() && pt_den(#[trigger] ps[h].x@) == prefix(pt, n);
        let y = pt[n];
        assert(child(ps, h, y) =~= prefix(pt, n + 1));
        assert(!no_point_under(m, args, bs, gs, child(ps, h, y), n + 1));
        assert(from.contains((h, y)));
        let k = choose|k: int| 0 <= k < from.len() && from[k] == (h, y);
        assert(pt_den(q[k].x@) =~= child(ps, h, y));
    }
    assert forall|k: int| 0 <= k < q.len() implies below(pt_den(#[trigger] q[k].x@), bs, n + 1) by {
        let h = from[k].0;
        assert(below(pt_den(ps[h].x@), bs, n));
        assert(pt_den(q[k].x@) =~= child(ps, h, from[k].1));
    }
    assert forall|k: int, l: int| 0 <= k < l < q.len() implies pt_den(#[trigger] q[k].x@) != pt_den(
        #[trigger] q[l].x@,
    ) by {
        let (u, v) = (from[k], from[l]);
        if pt_den(q[k].x@) == pt_den(q[l].x@) {
            assert(pt_den(q[k].x@) =~= child(ps, u.0, u.1));
            assert(pt_den(q[l].x@) =~= child(ps, v.0, v.1));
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

/// Whether guard `g` is defined and not negative at `c`: `Err` when it has no value there.
fn check_guard_ok(m: &ByteMemory, args: &RealArgs, c: &[i64], g: &AffineData) -> (r: Result<
    bool,
    IntsCause,
>)
    ensures
        r matches Ok(b) ==> b == guard_ok(m.mem(), args.den(), pt_den(c@), g.den()),
{
    reveal(guard_ok);
    match affine_at(m, args, c, g) {
        None => Err(IntsCause::GuardUndefined),
        Some(v) => Ok(v >= 0),
    }
}

/// Whether child `c` keeps every guard of depth `n + 1`: `Err` when one has no value there.
fn keeps(
    m: &ByteMemory,
    args: &RealArgs,
    c: &[i64],
    gs: &[AffineData],
    ds: &[usize],
    n1: usize,
) -> (r: Result<bool, IntsCause>)
    requires
        ds@.len() == gs@.len(),
    ensures
        r matches Ok(b) ==> b == ready_ok(
            m.mem(),
            args.den(),
            pt_den(c@),
            affines_den(gs@),
            ds@,
            n1 as int,
        ),
{
    let ghost gd = affines_den(gs@);
    let mut j: usize = 0;
    while j < gs.len()
        invariant
            j <= gs@.len(),
            ds@.len() == gs@.len(),
            gd == affines_den(gs@),
            forall|x: int|
                0 <= x < j && ds@[x] == n1 ==> #[trigger] guard_ok(
                    m.mem(),
                    args.den(),
                    pt_den(c@),
                    gd[x],
                ),
        decreases gs@.len() - j,
    {
        if ds[j] == n1 {
            assert(gd[j as int] == gs@[j as int].den());
            if !check_guard_ok(m, args, c, &gs[j])? {
                return Ok(false);
            }
        }
        j += 1;
    }
    Ok(true)
}

/// The children of the prefixes `ps` that may still have a point where all guards hold: the next
/// coordinate is tried only in the interval `narrow` leaves, and a child is dropped where a guard
/// of depth `n + 1` fails.
fn grow(
    m: &ByteMemory,
    args: &RealArgs,
    ps: &[Coords],
    bs: &[i64],
    n: usize,
    gs: &[AffineData],
    ds: &[usize],
) -> (r: Result<Vec<Coords>, IntsCause>)
    requires
        n < bs@.len(),
        covers(m.mem(), args.den(), bs@, affines_den(gs@), ps@, n as int),
        forall|i: int| 0 <= i < ps@.len() ==> (#[trigger] ps@[i]).x@.len() == n,
        depths_ok(affines_den(gs@), ds@),
    ensures
        r matches Ok(q) ==> covers(m.mem(), args.den(), bs@, affines_den(gs@), q@, n + 1) && forall|
            i: int,
        |
            0 <= i < q@.len() ==> (#[trigger] q@[i]).x@.len() == n + 1,
{
    let ghost gd = affines_den(gs@);
    let b = bs[n];
    let n1 = n + 1;
    let mut q: Vec<Coords> = Vec::new();
    let ghost mut from: Seq<(int, int)> = Seq::empty();
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            b == bs@[n as int],
            n < bs@.len(),
            n1 == n + 1,
            gd == affines_den(gs@),
            depths_ok(gd, ds@),
            forall|k: int| 0 <= k < ps@.len() ==> (#[trigger] ps@[k]).x@.len() == n,
            from.len() == q@.len(),
            forall|k: int|
                #![trigger q@[k]]
                #![trigger from[k]]
                0 <= k < q@.len() ==> 0 <= from[k].0 < i && 0 <= from[k].1 < b && q@[k].x@
                    == ps@[from[k].0].x@.push(from[k].1 as i64),
            forall|k: int, l: int|
                0 <= k < l < q@.len() ==> #[trigger] from[k] != #[trigger] from[l],
            forall|h: int, y: int|
                0 <= h < i && 0 <= y < b ==> #[trigger] from.contains((h, y)) || no_point_under(
                    m.mem(),
                    args.den(),
                    bs@,
                    gd,
                    child(ps@, h, y),
                    n + 1,
                ),
        decreases ps@.len() - i,
    {
        let (lo, hi) = narrow(m, args, ps[i].x.as_slice(), bs, gs, n)?;
        let mut x: i64 = lo;
        while x < hi
            invariant
                i < ps@.len(),
                0 <= lo <= x,
                x <= hi || hi < lo && x == lo,
                hi <= b,
                b == bs@[n as int],
                n < bs@.len(),
                n1 == n + 1,
                gd == affines_den(gs@),
                depths_ok(gd, ds@),
                forall|k: int| 0 <= k < ps@.len() ==> (#[trigger] ps@[k]).x@.len() == n,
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
                    0 <= h < i && 0 <= y < b ==> #[trigger] from.contains((h, y)) || no_point_under(
                        m.mem(),
                        args.den(),
                        bs@,
                        gd,
                        child(ps@, h, y),
                        n + 1,
                    ),
                forall|y: int|
                    0 <= y < b && !(lo <= y < hi) ==> no_point_under(
                        m.mem(),
                        args.den(),
                        bs@,
                        gd,
                        #[trigger] child(ps@, i as int, y),
                        n + 1,
                    ),
                forall|y: int|
                    lo <= y < x ==> #[trigger] from.contains((i as int, y)) || no_point_under(
                        m.mem(),
                        args.den(),
                        bs@,
                        gd,
                        child(ps@, i as int, y),
                        n + 1,
                    ),
            decreases hi - x,
        {
            let c = extend(&ps[i], x);
            assert(pt_den(c.x@) =~= child(ps@, i as int, x as int));
            let keep = keeps(m, args, c.x.as_slice(), gs, ds, n1)?;
            if keep {
                if q.len() >= MAX_POINTS {
                    return Err(IntsCause::TooManyPoints);
                }
                q.push(c);
                proof {
                    lemma_push_contains(from, (i as int, x as int));
                    from = from.push((i as int, x as int));
                }
            } else {
                proof {
                    lemma_not_ready(
                        m.mem(),
                        args.den(),
                        bs@,
                        gd,
                        ds@,
                        child(ps@, i as int, x as int),
                        n + 1,
                    );
                }
            }
            x += 1;
        }
        proof {
            assert forall|y: int| 0 <= y < b implies #[trigger] from.contains((i as int, y))
                || no_point_under(
                m.mem(),
                args.den(),
                bs@,
                gd,
                child(ps@, i as int, y),
                n + 1,
            ) by {}
        }
        i += 1;
    }
    proof {
        lemma_grow(m.mem(), args.den(), bs@, gd, ds@, (ps@, q@, from, n as int));
    }
    Ok(q)
}

// ---------------------------------------------------------------- Every guard is defined over the
// box
/// Guard `g` has a value at every point of the box `bs`.
#[verifier::opaque]
pub(crate) open spec fn defined_on(m: Mem, args: Args, bs: Seq<i64>, g: Affine) -> bool {
    forall|pt: Point| #[trigger]
        below(pt, bs, bs.len() as int) ==> eval_affine(m, args, pt, g) is Some
}

// ---------------------------------------------------------------- The walk of a fact's box
/// **What the guarded walk gives**: every guard is defined at every point of the box; every box
/// point where they all hold is in `q`; every point of `q` is in the box, each once.
pub(crate) open spec fn walk_ok(
    m: Mem,
    args: Args,
    ls: Seq<Linear>,
    gs: Seq<Affine>,
    q: Seq<Coords>,
) -> bool {
    &&& forall|pt: Point| #[trigger]
        in_box(args, pt, ls.len(), ls) ==> guards_defined(m, args, pt, gs)
    &&& forall|pt: Point| #[trigger]
        in_box(args, pt, ls.len(), ls) && guards_hold(m, args, pt, gs) ==> exists|i: int|
            0 <= i < q.len() && pt_den(#[trigger] q[i].x@) == pt
    &&& forall|i: int| 0 <= i < q.len() ==> in_box(args, pt_den(#[trigger] q[i].x@), ls.len(), ls)
    &&& forall|i: int, j: int|
        0 <= i < j < q.len() ==> pt_den(#[trigger] q[i].x@) != pt_den(#[trigger] q[j].x@)
}

/// A box whose bounds read no coordinate is the points below their values.
proof fn lemma_box_below(args: Args, ls: Seq<Linear>, bs: Seq<i64>)
    requires
        bs.len() == ls.len(),
        forall|i: int|
            0 <= i < ls.len() ==> eval_linear(args, Seq::empty(), #[trigger] ls[i]) == Some(
                bs[i] as int,
            ),
    ensures
        forall|pt: Point| #[trigger]
            in_box(args, pt, ls.len(), ls) <==> below(pt, bs, bs.len() as int),
{
    reveal(in_box);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, ls.len(), ls) <==> below(pt, bs, bs.len() as int) by {
        assert forall|c: int| 0 <= c < ls.len() implies eval_linear(args, pt, #[trigger] ls[c])
            == Some(bs[c] as int) by {
            lemma_no_dims(args, pt, ls[c]);
        }
        if below(pt, bs, bs.len() as int) {
            assert forall|c: int| 0 <= c < ls.len() implies (match eval_linear(
                args,
                pt,
                #[trigger] ls[c],
            ) {
                Some(b) => 0 <= pt[c] < b,
                None => false,
            }) by {
                assert(0 <= pt[c] < bs[c]);
            }
        }
        if in_box(args, pt, ls.len(), ls) {
            assert forall|c: int| 0 <= c < bs.len() implies 0 <= #[trigger] pt[c] < bs[c] by {
                assert(eval_linear(args, pt, ls[c]) == Some(bs[c] as int));
            }
        }
    }
}

/// `affine_in` over a larger set.
proof fn lemma_affine_in_more(a: Affine, c1: ISet<int>, c2: ISet<int>)
    requires
        affine_in(a, c1),
        forall|d: int| #[trigger] c1.contains(d) ==> c2.contains(d),
    ensures
        affine_in(a, c2),
{
    assert forall|t: int| 0 <= t < a.linear.terms.len() implies var_in(
        #[trigger] a.linear.terms[t].1,
        c2,
    ) by {
        assert(var_in(a.linear.terms[t].1, c1));
    }
    assert forall|t: int| 0 <= t < a.linear.stride_terms.len() implies c2.contains(
        (#[trigger] a.linear.stride_terms[t]).0.0 as int,
    ) by {
        assert(c1.contains(a.linear.stride_terms[t].0.0 as int));
    }
    assert forall|w: int| 0 <= w < a.words.len() implies linear_in(
        (#[trigger] a.words[w]).1.index,
        c2,
    ) by {
        let l = a.words[w].1.index;
        assert(linear_in(l, c1));
        assert forall|t: int| 0 <= t < l.terms.len() implies var_in(
            #[trigger] l.terms[t].1,
            c2,
        ) by {
            assert(var_in(l.terms[t].1, c1));
        }
        assert forall|t: int| 0 <= t < l.stride_terms.len() implies c2.contains(
            (#[trigger] l.stride_terms[t]).0.0 as int,
        ) by {
            assert(c1.contains(l.stride_terms[t].0.0 as int));
        }
    }
}

/// The depth of mask `mk`: one past its last marked coordinate, 0 when none is.
fn depth_of(mk: &[bool]) -> (r: usize)
    ensures
        r <= mk@.len(),
        forall|d: int| #[trigger] mask_set(mk@).contains(d) ==> 0 <= d < r,
{
    let mut r: usize = 0;
    let mut d: usize = 0;
    while d < mk.len()
        invariant
            d <= mk@.len(),
            r <= d,
            forall|x: int| 0 <= x < d && mk@[x] ==> x < r,
        decreases mk@.len() - d,
    {
        if mk[d] {
            r = d + 1;
        }
        d += 1;
    }
    r
}

/// Every guard is defined at every box point.
proof fn lemma_walk_defined(m: Mem, args: Args, ls: Seq<Linear>, bs: Seq<i64>, gs: Seq<Affine>)
    requires
        bs.len() == ls.len(),
        forall|pt: Point| #[trigger]
            in_box(args, pt, ls.len(), ls) <==> below(pt, bs, bs.len() as int),
        forall|j: int| 0 <= j < gs.len() ==> #[trigger] defined_on(m, args, bs, gs[j]),
    ensures
        forall|pt: Point| #[trigger]
            in_box(args, pt, ls.len(), ls) ==> guards_defined(m, args, pt, gs),
{
    reveal(defined_on);
    assert forall|pt: Point| #[trigger] in_box(args, pt, ls.len(), ls) implies guards_defined(
        m,
        args,
        pt,
        gs,
    ) by {
        assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            gs[k],
        )) is Some by {
            assert(defined_on(m, args, bs, gs[k]));
            assert(below(pt, bs, bs.len() as int));
        }
    }
}

/// The covering prefixes of the whole box are its guarded points.
proof fn lemma_walk(
    m: Mem,
    args: Args,
    ls: Seq<Linear>,
    bs: Seq<i64>,
    gs: Seq<Affine>,
    q: Seq<Coords>,
)
    requires
        bs.len() == ls.len(),
        forall|pt: Point| #[trigger]
            in_box(args, pt, ls.len(), ls) <==> below(pt, bs, bs.len() as int),
        forall|j: int| 0 <= j < gs.len() ==> #[trigger] defined_on(m, args, bs, gs[j]),
        covers(m, args, bs, gs, q, bs.len() as int),
    ensures
        walk_ok(m, args, ls, gs, q),
{
    lemma_walk_defined(m, args, ls, bs, gs);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, ls.len(), ls) && guards_hold(m, args, pt, gs) implies exists|i: int|
        0 <= i < q.len() && pt_den(#[trigger] q[i].x@) == pt by {
        assert(prefix(pt, bs.len() as int) =~= pt);
    }
    assert forall|i: int| 0 <= i < q.len() implies in_box(
        args,
        pt_den(#[trigger] q[i].x@),
        ls.len(),
        ls,
    ) by {
        assert(below(pt_den(q[i].x@), bs, bs.len() as int));
    }
}

/// A box with a bound below 1 has no point.
proof fn lemma_empty_box(bs: Seq<i64>, i: int)
    requires
        0 <= i < bs.len(),
        bs[i] < 1,
    ensures
        forall|pt: Point| !#[trigger] below(pt, bs, bs.len() as int),
{
    assert forall|pt: Point| !#[trigger] below(pt, bs, bs.len() as int) by {
        if below(pt, bs, bs.len() as int) {
            assert(0 <= pt[i] < bs[i]);
        }
    }
}

/// The bounds' values (they read no coordinate), and the index of one that is below 1 (an empty
/// box) if there is one.
fn bound_values(args: &RealArgs, bounds: &[LinearData]) -> (r: Result<
    (Vec<i64>, Option<usize>),
    IntsCause,
>)
    ensures
        r matches Ok((bs, e)) ==> bs@.len() == bounds@.len() && (forall|i: int|
            0 <= i < bs@.len() ==> eval_linear(
                args.den(),
                Seq::empty(),
                #[trigger] linears_den(bounds@)[i],
            ) == Some(bs@[i] as int)) && (match e {
            Some(i) => i < bs@.len() && bs@[i as int] < 1,
            None => forall|i: int| 0 <= i < bs@.len() ==> #[trigger] bs@[i] >= 1,
        }),
{
    let ghost ls = linears_den(bounds@);
    let none: Vec<i64> = Vec::new();
    assert(pt_den(none@) =~= Seq::<int>::empty());
    let mut bs: Vec<i64> = Vec::new();
    let mut e: Option<usize> = None;
    let mut k: usize = 0;
    while k < bounds.len()
        invariant
            k <= bounds@.len(),
            ls == linears_den(bounds@),
            pt_den(none@) == Seq::<int>::empty(),
            bs@.len() == k,
            forall|i: int|
                0 <= i < k ==> eval_linear(args.den(), Seq::empty(), #[trigger] ls[i]) == Some(
                    bs@[i] as int,
                ),
            match e {
                Some(i) => i < k && bs@[i as int] < 1,
                None => forall|i: int| 0 <= i < k ==> #[trigger] bs@[i] >= 1,
            },
        decreases bounds@.len() - k,
    {
        let b = match linear_at(args, none.as_slice(), &bounds[k]) {
            Some(b) => b,
            None => return Err(IntsCause::Bound),
        };
        assert(ls[k as int] == bounds@[k as int].den());
        if b < 1 && e.is_none() {
            e = Some(k);
        }
        bs.push(b);
        k += 1;
    }
    Ok((bs, e))
}

/// Every guard is defined at every point of the box; its depth is one past the last coordinate it
/// reads.
fn guard_depths(m: &ByteMemory, args: &RealArgs, bs: &[i64], gs: &[AffineData]) -> (r: Result<
    Vec<usize>,
    IntsCause,
>)
    requires
        forall|i: int| 0 <= i < bs@.len() ==> #[trigger] bs@[i] >= 1,
    ensures
        r matches Ok(ds) ==> depths_ok(affines_den(gs@), ds@) && forall|x: int|
            0 <= x < gs@.len() ==> #[trigger] defined_on(
                m.mem(),
                args.den(),
                bs@,
                affines_den(gs@)[x],
            ),
{
    let ghost gd = affines_den(gs@);
    let mut ds: Vec<usize> = Vec::new();
    let mut j: usize = 0;
    while j < gs.len()
        invariant
            j <= gs@.len(),
            gd == affines_den(gs@),
            ds@.len() == j,
            forall|i: int| 0 <= i < bs@.len() ==> #[trigger] bs@[i] >= 1,
            forall|x: int| 0 <= x < j ==> #[trigger] defined_on(m.mem(), args.den(), bs@, gd[x]),
            forall|x: int|
                0 <= x < j ==> affine_in(#[trigger] gd[x], ISet::new(|d: int| 0 <= d < ds@[x])),
        decreases gs@.len() - j,
    {
        assert(gd[j as int] == gs@[j as int].den());
        guard_defined(m, args, bs, &gs[j])?;
        let mk = match mask_of(&gs[j], bs.len()) {
            Some(mk) => mk,
            None => return Err(IntsCause::GuardUndefined),
        };
        let d = depth_of(mk.as_slice());
        proof {
            lemma_affine_in_more(gd[j as int], mask_set(mk@), ISet::new(|x: int| 0 <= x < d));
        }
        ds.push(d);
        j += 1;
    }
    Ok(ds)
}

/// The prefixes of length 0: the empty point, unless a guard reading no coordinate is negative.
fn start(m: &ByteMemory, args: &RealArgs, bs: &[i64], gs: &[AffineData], ds: &[usize]) -> (r:
    Result<Vec<Coords>, IntsCause>)
    requires
        depths_ok(affines_den(gs@), ds@),
    ensures
        r matches Ok(ps) ==> covers(m.mem(), args.den(), bs@, affines_den(gs@), ps@, 0) && forall|
            i: int,
        |
            0 <= i < ps@.len() ==> (#[trigger] ps@[i]).x@.len() == 0,
{
    let ghost gd = affines_den(gs@);
    let none: Vec<i64> = Vec::new();
    assert(pt_den(none@) =~= Seq::<int>::empty());
    let mut ps: Vec<Coords> = Vec::new();
    if keeps(m, args, none.as_slice(), gs, ds, 0)? {
        ps.push(Coords { x: Vec::new() });
    }
    proof {
        assert forall|pt: Point| #[trigger]
            below(pt, bs@, bs@.len() as int) && guards_hold(
                m.mem(),
                args.den(),
                pt,
                gd,
            ) implies exists|i: int|
            0 <= i < ps@.len() && pt_den(#[trigger] ps@[i].x@) == prefix(pt, 0) by {
            assert(prefix(pt, 0) =~= Seq::<int>::empty());
            assert(ready_ok(m.mem(), args.den(), Seq::<int>::empty(), gd, ds@, 0)) by {
                reveal(guard_ok);
                assert forall|x: int| 0 <= x < gd.len() && ds@[x] == 0 implies #[trigger] guard_ok(
                    m.mem(),
                    args.den(),
                    Seq::<int>::empty(),
                    gd[x],
                ) by {
                    lemma_ready_prefix(m.mem(), args.den(), pt, gd[x], ds@[x]);
                }
            }
            assert(pt_den(ps@[0].x@) =~= Seq::<int>::empty());
        }
        if ps@.len() > 0 {
            assert(pt_den(ps@[0].x@) =~= Seq::<int>::empty());
        }
    }
    Ok(ps)
}

/// **The guarded points of a fact's box** (`walk_ok`): every guard is checked defined over the
/// coordinates its words read, then the box is walked coordinate by coordinate, a prefix dropped as
/// soon as nothing under it can have all guards hold.
pub(crate) fn guarded_points(
    m: &ByteMemory,
    args: &RealArgs,
    bounds: &[LinearData],
    gs: &[AffineData],
) -> (r: Result<Vec<Coords>, IntsCause>)
    ensures
        r matches Ok(q) ==> walk_ok(
            m.mem(),
            args.den(),
            linears_den(bounds@),
            affines_den(gs@),
            q@,
        ),
{
    let ghost (ls, gd) = (linears_den(bounds@), affines_den(gs@));
    let (bs, e) = bound_values(args, bounds)?;
    proof {
        lemma_box_below(args.den(), ls, bs@);
    }
    if let Some(wi) = e {
        proof {
            lemma_empty_box(bs@, wi as int);
        }
        return Ok(Vec::new());
    }
    let ds = guard_depths(m, args, bs.as_slice(), gs)?;
    let mut ps = start(m, args, bs.as_slice(), gs, ds.as_slice())?;
    let mut n: usize = 0;
    while n < bs.len()
        invariant
            n <= bs@.len(),
            gd == affines_den(gs@),
            depths_ok(gd, ds@),
            covers(m.mem(), args.den(), bs@, gd, ps@, n as int),
            forall|i: int| 0 <= i < ps@.len() ==> (#[trigger] ps@[i]).x@.len() == n,
        decreases bs@.len() - n,
    {
        ps = grow(m, args, ps.as_slice(), bs.as_slice(), n, gs, ds.as_slice())?;
        n += 1;
    }
    proof {
        lemma_walk(m.mem(), args.den(), ls, bs@, gd, ps@);
    }
    Ok(ps)
}

} // verus!
