//! **The question put to what is known**: the parameters, the points of both accesses and their
//! guards, that they share a byte, and the plan's facts at the places where their words are read.
//! Then either no such world is left, or the points are seen to be where they may meet.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::collapsible_if,
    clippy::collapsible_match,
    clippy::len_zero,
    clippy::manual_map,
    clippy::manual_unwrap_or,
    clippy::match_like_matches_macro,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::follows::*;
use crate::overlap::drive::*;
use crate::overlap::facts::*;
use crate::overlap::known::*;
use crate::overlap::search::*;
use crate::overlap::terms::*;
use crate::overlap::*;
use crate::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Stages of one question: what the last facts gave, then the next ones.
const STAGES: usize = 12;

/// The question.
pub ghost struct OverlapQuestion {
    /// The parameters' ranges.
    pub ps: Seq<Ivl>,
    /// The facts.
    pub pre: Seq<AssertData>,
    /// The first access.
    pub a: Access,
    /// The second.
    pub b: Access,
}

impl OverlapQuestion {
    /// Access 0 or 1.
    // verus-lint: allow(no-new-open-spec): two cases
    pub open spec fn side(self, s: int) -> Access {
        if s == 0 {
            self.a
        } else {
            self.b
        }
    }

    /// The worlds in question: the arguments are in range, the facts hold, both points count and
    /// the accesses share a byte.
    #[verifier::opaque]
    pub open spec fn world(self, w: World) -> bool {
        &&& params_in(w.args, self.ps) && ints_hold(asserts_den(self.pre), w.m, w.args)
        &&& counts(w.m, w.args, self.a, w.p) && counts(w.m, w.args, self.b, w.q)
        &&& share(w.m, w.args, self.a, w.p, self.b, w.q)
    }

    /// The same as a function.
    // verus-lint: allow(no-new-open-spec): a name for one closure
    pub open spec fn hyp(self) -> spec_fn(World) -> bool {
        |w: World| self.world(w)
    }
}

/// Coordinate `d` of the point of side `s` is the row `ps[d]`.
#[verifier::opaque]
pub open spec fn is_point(k: Known, ps: Seq<Inequality>, s: int, n: int) -> bool {
    &&& ps.len() == n && point_in(ps, k.us@.len() as int)
    &&& forall|w: World, at: spec_fn(int) -> int|
        #![trigger fits(k, w, at)]
        fits(k, w, at) && w.point(s).len() == n ==> point_of(ps, at) =~= w.point(s)
}

/// A row without unknowns.
fn number_row(c: i128) -> (r: Inequality)
    ensures
        forall|at: spec_fn(int) -> int| #[trigger] r.value(at) == c,
        forall|n: int| #[trigger] row_in(r, n),
{
    let r = Inequality { terms: Vec::new(), constant: c };
    proof {
        reveal(row_in);
        assert forall|at: spec_fn(int) -> int| #[trigger] r.value(at) == c by {
            assert(terms_value(r.terms@, at) == 0);
        }
    }
    r
}

/// Learns that `r + c * s + n` is 0 or more, where the caller knows it.
fn learn_sum(
    k: &mut Known,
    r: &Inequality,
    s: &Inequality,
    cn: (i128, i128),
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp),
        row_in(*r, old(k).us@.len() as int) && row_in(*s, old(k).us@.len() as int),
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*old(k), w, at) ==> r.value(at) + cn.0 * s.value(at) + cn.1
                >= 0,
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)) && final(k).us@ == old(k).us@,
{
    let sum = match row_sum(r, s, cn.0) {
        Some(x) => x,
        None => return false,
    };
    let one = number_row(cn.1);
    let all = match row_sum(&sum, &one, 1) {
        Some(x) => x,
        None => return false,
    };
    proof {
        let n = k.us@.len() as int;
        assert(row_in(*r, n) && row_in(*s, n) ==> row_in(sum, n));
        assert(row_in(one, n));
        assert(row_in(sum, n) && row_in(one, n) ==> row_in(all, n));
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*k, w, at) implies all.value(at) >= 0 by {
            assert(all.value(at) == sum.value(at) + 1 * one.value(at));
            assert(one.value(at) == cn.1);
        }
    }
    k.learn(all, Ghost(hyp));
    true
}

// ---------------------------------------------------------------- What the question gives
/// A parameter of the plan is in its range.
proof fn lemma_world_param(q: OverlapQuestion, w: World, p: int)
    requires
        q.world(w) && 0 <= p < q.ps.len(),
    ensures
        w.args.ints.contains_key(ParamId(p as nat)),
        q.ps[p].0 <= w.args.ints[ParamId(p as nat)] <= q.ps[p].1,
{
    reveal(OverlapQuestion::world);
    reveal(params_in);
    assert(within(w.args.ints[ParamId(p as nat)], q.ps[p]));
}

/// Parameter `p`, between its two bounds.
fn learn_param(k: &mut Known, ps: &Vec<Ivl>, p: u64, Ghost(q): Ghost<OverlapQuestion>)
    requires
        known_in(*old(k), q.hyp()) && q.ps == ps@,
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    if p >= ps.len() as u64 {
        return;
    }
    let mut i: usize = 0;
    while i < k.us.len()
        invariant
            *k == *old(k) && known_in(*k, q.hyp()),
        decreases k.us@.len() - i,
    {
        if let Unknown::Param(o) = &k.us[i] {
            if *o == p {
                return;
            }
        }
        i += 1;
    }
    let x = k.us.len();
    let ghost hyp = q.hyp();
    proof {
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*k, w, at) implies exists|v: int| #[trigger]
            stands_for(w, Unknown::Param(p), at, v) by {
            lemma_world_param(q, w, p as int);
            assert(stands_for(w, Unknown::Param(p), at, w.args.ints[ParamId(p as nat)]));
        }
    }
    k.meet_unknown(Unknown::Param(p), Ghost(hyp));
    bound_param(k, ps, p, x, Ghost(q));
}

/// The two bounds of parameter `p`, which is unknown `x`.
fn bound_param(k: &mut Known, ps: &Vec<Ivl>, p: u64, x: usize, Ghost(q): Ghost<OverlapQuestion>)
    requires
        known_in(*old(k), q.hyp()) && q.ps == ps@ && p < ps@.len(),
        x < old(k).us@.len() && old(k).us@[x as int] == Unknown::Param(p),
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    let ghost hyp = q.hyp();
    let me = unknown_row(x);
    let zero = number_row(0);
    let n = ps.len();
    let i = p as usize;
    assert(p < n && i as int == p as int);
    let (lo, hi) = (ps[i].0 as i128, ps[i].1 as i128);
    let ghost k0 = *k;
    proof {
        lemma_row_in_more(me, x + 1, k.us@.len() as int);
        assert(row_in(zero, k.us@.len() as int));
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k0, w, at) implies lo <= at(x as int) <= hi by {
            lemma_world_param(q, w, p as int);
            reveal(mean);
            assert(stands_for(w, k0.us@[x as int], at, at(x as int)));
            assert(at(x as int) == w.args.ints[ParamId(p as nat)]);
            assert(q.ps[p as int].0 == lo && q.ps[p as int].1 == hi);
        }
    }
    if learn_sum(k, &me, &zero, (0, -lo), Ghost(hyp)) {
        proof {
            assert forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(*k, w, at) implies zero.value(at) + -1 * me.value(at) + hi
                >= 0 by {
                lemma_extends_fits(*k, k0, w, at);
            }
        }
        let _ = learn_sum(k, &zero, &me, (-1, hi), Ghost(hyp));
    }
}

/// The parameters that a linear term names.
fn learn_params_of(k: &mut Known, ps: &Vec<Ivl>, l: &LinearData, Ghost(q): Ghost<OverlapQuestion>)
    requires
        known_in(*old(k), q.hyp()) && q.ps == ps@,
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            known_in(*k, q.hyp()) && extends(*k, *old(k)) && q.ps == ps@,
        decreases l.terms@.len() - i,
    {
        if let VarData::Param(p) = &l.terms[i].1 {
            learn_param(k, ps, p.0, Ghost(q));
        }
        i += 1;
    }
}

fn learn_params_of_affine(
    k: &mut Known,
    ps: &Vec<Ivl>,
    a: &AffineData,
    Ghost(q): Ghost<OverlapQuestion>,
)
    requires
        known_in(*old(k), q.hyp()) && q.ps == ps@,
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    learn_params_of(k, ps, &a.linear, Ghost(q));
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            known_in(*k, q.hyp()) && extends(*k, *old(k)) && q.ps == ps@,
        decreases a.words@.len() - i,
    {
        learn_params_of(k, ps, &a.words[i].1.index, Ghost(q));
        i += 1;
    }
}

/// The parameters of a box, its guards and a term.
fn learn_params_of_family(
    k: &mut Known,
    ps: &Vec<Ivl>,
    f: (&Vec<LinearData>, &Vec<AffineData>, &AffineData),
    Ghost(q): Ghost<OverlapQuestion>,
)
    requires
        known_in(*old(k), q.hyp()) && q.ps == ps@,
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    let mut i: usize = 0;
    while i < f.0.len()
        invariant
            known_in(*k, q.hyp()) && extends(*k, *old(k)) && q.ps == ps@,
        decreases f.0@.len() - i,
    {
        learn_params_of(k, ps, &f.0[i], Ghost(q));
        i += 1;
    }
    let mut j: usize = 0;
    while j < f.1.len()
        invariant
            known_in(*k, q.hyp()) && extends(*k, *old(k)) && q.ps == ps@,
        decreases f.1@.len() - j,
    {
        learn_params_of_affine(k, ps, &f.1[j], Ghost(q));
        j += 1;
    }
    learn_params_of_affine(k, ps, f.2, Ghost(q));
}

/// Inequality `r` is coordinate `d` of the point of side `s`.
#[verifier::opaque]
pub open spec fn is_coordinate(k: Known, r: Inequality, s: int, d: int) -> bool {
    &&& row_in(r, k.us@.len() as int)
    &&& forall|w: World, at: spec_fn(int) -> int| #[trigger]
        fits(k, w, at) ==> d < w.point(s).len() && r.value(at) == w.point(s)[d]
}

proof fn lemma_coordinate_stays(n: Known, k: Known, r: Inequality, s: int, d: int)
    requires
        extends(n, k) && is_coordinate(k, r, s, d),
    ensures
        is_coordinate(n, r, s, d),
{
    reveal(is_coordinate);
    lemma_row_in_more(r, k.us@.len() as int, n.us@.len() as int);
    assert forall|w: World, at: spec_fn(int) -> int| #[trigger] fits(n, w, at) implies d < w.point(
        s,
    ).len() && r.value(at) == w.point(s)[d] by {
        lemma_extends_fits(n, k, w, at);
    }
}

/// What a world in question has at side `s`.
proof fn lemma_world_side(q: OverlapQuestion, w: World, s: int)
    requires
        q.world(w) && 0 <= s <= 1,
    ensures
        counts(w.m, w.args, q.side(s), w.point(s)),
        w.point(s).len() == q.side(s).bounds.len(),
{
    reveal(OverlapQuestion::world);
}

/// Coordinate `d` of side `s`, as an unknown.
fn learn_coordinate(k: &mut Known, s: u8, d: usize, Ghost(q): Ghost<OverlapQuestion>) -> (r:
    Inequality)
    requires
        known_in(*old(k), q.hyp()) && s <= 1 && d < q.side(s as int).bounds.len(),
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
        is_coordinate(*final(k), r, s as int, d as int),
{
    let ghost hyp = q.hyp();
    let x = k.us.len();
    let u = Unknown::Dim(s, d as u64);
    proof {
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*k, w, at) implies exists|v: int| #[trigger]
            stands_for(w, u, at, v) by {
            lemma_world_side(q, w, s as int);
            assert(stands_for(w, u, at, w.point(s as int)[d as int]));
        }
    }
    k.meet_unknown(u, Ghost(hyp));
    let r = unknown_row(x);
    proof {
        reveal(is_coordinate);
        assert forall|w: World, at: spec_fn(int) -> int| #[trigger] fits(*k, w, at) implies d
            < w.point(s as int).len() && r.value(at) == w.point(s as int)[d as int] by {
            reveal(mean);
            assert(stands_for(w, k.us@[x as int], at, at(x as int)));
        }
    }
    r
}

/// The first `d` rows are the first coordinates of side `s`.
pub closed spec fn are_coordinates(k: Known, ps: Seq<Inequality>, s: int) -> bool {
    forall|i: int| 0 <= i < ps.len() ==> is_coordinate(k, #[trigger] ps[i], s, i)
}

proof fn lemma_coordinates_stay(n: Known, k: Known, ps: Seq<Inequality>, s: int)
    requires
        extends(n, k) && are_coordinates(k, ps, s),
    ensures
        are_coordinates(n, ps, s),
{
    assert forall|i: int| 0 <= i < ps.len() implies is_coordinate(n, #[trigger] ps[i], s, i) by {
        lemma_coordinate_stays(n, k, ps[i], s, i);
    }
}

proof fn lemma_coordinates_are_point(k: Known, ps: Seq<Inequality>, s: int, n: int)
    requires
        are_coordinates(k, ps, s) && ps.len() == n,
    ensures
        is_point(k, ps, s, n),
{
    reveal(point_in);
    reveal(is_point);
    reveal(is_coordinate);
    assert forall|i: int| 0 <= i < ps.len() implies row_in(
        #[trigger] ps[i],
        k.us@.len() as int,
    ) by {
        assert(is_coordinate(k, ps[i], s, i));
    }
    assert forall|w: World, at: spec_fn(int) -> int|
        #![trigger fits(k, w, at)]
        fits(k, w, at) && w.point(s).len() == n implies point_of(ps, at) =~= w.point(s) by {
        assert forall|i: int| 0 <= i < n implies point_of(ps, at)[i] == w.point(s)[i] by {
            assert(is_coordinate(k, ps[i], s, i));
        }
    }
}

/// The coordinates of both points, one of either side after the other.
fn learn_coordinates(k: &mut Known, n: (usize, usize), Ghost(q): Ghost<OverlapQuestion>) -> (r: (
    Vec<Inequality>,
    Vec<Inequality>,
))
    requires
        known_in(*old(k), q.hyp()),
        q.a.bounds.len() == n.0 && q.b.bounds.len() == n.1,
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
        is_point(*final(k), r.0@, 0, n.0 as int) && is_point(*final(k), r.1@, 1, n.1 as int),
{
    let (mut a, mut b): (Vec<Inequality>, Vec<Inequality>) = (Vec::new(), Vec::new());
    while a.len() < n.0 || b.len() < n.1
        invariant
            known_in(*k, q.hyp()) && extends(*k, *old(k)),
            q.a.bounds.len() == n.0 && q.b.bounds.len() == n.1,
            a@.len() <= n.0 && b@.len() <= n.1,
            are_coordinates(*k, a@, 0) && are_coordinates(*k, b@, 1),
        decreases n.0 - a@.len() + n.1 - b@.len(),
    {
        if a.len() < n.0 {
            let ghost k0 = *k;
            let r = learn_coordinate(k, 0, a.len(), Ghost(q));
            proof {
                lemma_coordinates_stay(*k, k0, a@, 0);
                lemma_coordinates_stay(*k, k0, b@, 1);
            }
            a.push(r);
        }
        if b.len() < n.1 {
            let ghost k0 = *k;
            let r = learn_coordinate(k, 1, b.len(), Ghost(q));
            proof {
                lemma_coordinates_stay(*k, k0, a@, 0);
                lemma_coordinates_stay(*k, k0, b@, 1);
            }
            b.push(r);
        }
    }
    proof {
        lemma_coordinates_are_point(*k, a@, 0, n.0 as int);
        lemma_coordinates_are_point(*k, b@, 1, n.1 as int);
    }
    (a, b)
}

/// A world that fits has its point where the rows say.
proof fn lemma_point_here(
    k: Known,
    q: OverlapQuestion,
    ps: Seq<Inequality>,
    s: int,
    w: World,
    at: spec_fn(int) -> int,
)
    requires
        is_point(k, ps, s, q.side(s).bounds.len() as int) && 0 <= s <= 1,
        q.world(w) && fits(k, w, at),
    ensures
        point_of(ps, at) == w.point(s) && w.point(s).len() == q.side(s).bounds.len(),
        ps.len() == q.side(s).bounds.len(),
{
    reveal(is_point);
    lemma_world_side(q, w, s);
    assert(point_of(ps, at) =~= w.point(s));
}

/// Coordinate `d` of side `s` lies in its bound.
fn learn_bound(
    k: &mut Known,
    x: &AccessRef<'_>,
    s: u8,
    d: usize,
    pt: &Vec<Inequality>,
    Ghost(q): Ghost<OverlapQuestion>,
)
    requires
        known_in(*old(k), q.hyp()) && s <= 1 && x.den() == q.side(s as int),
        is_point(*old(k), pt@, s as int, x.bounds@.len() as int) && d < x.bounds@.len(),
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    proof {
        reveal(shows);
        reveal(point_in);
    }
    let ghost hyp = q.hyp();
    let ghost k0 = *k;
    proof {
        reveal(is_point);
    }
    let zero = number_row(0);
    let b = linear_row(k, &x.bounds[d], pt);
    proof {
        assert(row_in(zero, k.us@.len() as int) && row_in(pt@[d as int], k.us@.len() as int));
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k0, w, at) implies 0 <= pt@[d as int].value(at) && (
        b matches Some(r) ==> pt@[d as int].value(at) < r.value(at)) by {
            lemma_point_here(k0, q, pt@, s as int, w, at);
            lemma_world_side(q, w, s as int);
            assert(point_of(pt@, at)[d as int] == pt@[d as int].value(at));
            assert(q.side(s as int).bounds[d as int] == x.bounds@[d as int].den());
            assert(eval_linear(w.args, w.point(s as int), x.bounds@[d as int].den()) is Some);
        }
    }
    let ok = learn_sum(k, &pt[d], &zero, (0, 0), Ghost(hyp));
    if let Some(r) = b {
        proof {
            assert(row_in(r, k.us@.len() as int));
            assert forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(*k, w, at) implies r.value(at) + -1 * pt@[d as int].value(
                at,
            ) + -1 >= 0 by {
                lemma_extends_fits(*k, k0, w, at);
            }
        }
        let _ = learn_sum(k, &r, &pt[d], (-1, -1), Ghost(hyp));
    }
}

/// Guard `j` of side `s` holds at its point.
fn learn_guard(
    k: &mut Known,
    x: &AccessRef<'_>,
    s: u8,
    j: usize,
    pt: &Vec<Inequality>,
    Ghost(q): Ghost<OverlapQuestion>,
)
    requires
        known_in(*old(k), q.hyp()) && s <= 1 && x.den() == q.side(s as int),
        is_point(*old(k), pt@, s as int, x.bounds@.len() as int) && j < x.guards@.len(),
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    proof {
        reveal(shows);
        reveal(point_in);
    }
    let ghost hyp = q.hyp();
    let ghost k0 = *k;
    proof {
        reveal(is_point);
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k0, w, at) implies (eval_affine(
            w.m,
            w.args,
            point_of(pt@, at),
            x.guards@[j as int].den(),
        ) matches Some(g) && g >= 0) by {
            lemma_point_here(k0, q, pt@, s as int, w, at);
            lemma_world_side(q, w, s as int);
            assert(q.side(s as int).guards[j as int] == x.guards@[j as int].den());
        }
    }
    if let Some(r) = affine_row(k, &x.guards[j], pt, Ghost(hyp)) {
        proof {
            assert forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(*k, w, at) implies r.value(at) >= 0 by {
                lemma_extends_fits(*k, k0, w, at);
            }
        }
        k.learn(r, Ghost(hyp));
    }
}

/// The box of side `s` at its point.
fn learn_box(
    k: &mut Known,
    x: &AccessRef<'_>,
    s: u8,
    pt: &Vec<Inequality>,
    Ghost(q): Ghost<OverlapQuestion>,
)
    requires
        known_in(*old(k), q.hyp()) && s <= 1 && x.den() == q.side(s as int),
        is_point(*old(k), pt@, s as int, x.bounds@.len() as int),
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    let mut d: usize = 0;
    while d < x.bounds.len()
        invariant
            known_in(*k, q.hyp()) && extends(*k, *old(k)),
            s <= 1 && x.den() == q.side(s as int),
            is_point(*k, pt@, s as int, x.bounds@.len() as int),
        decreases x.bounds@.len() - d,
    {
        let ghost k0 = *k;
        learn_bound(k, x, s, d, pt, Ghost(q));
        proof {
            lemma_point_stays(*k, k0, pt@, s as int, x.bounds@.len() as int);
        }
        d += 1;
    }
}

/// The guards of side `s` at its point.
fn learn_guards(
    k: &mut Known,
    x: &AccessRef<'_>,
    s: u8,
    pt: &Vec<Inequality>,
    Ghost(q): Ghost<OverlapQuestion>,
)
    requires
        known_in(*old(k), q.hyp()) && s <= 1 && x.den() == q.side(s as int),
        is_point(*old(k), pt@, s as int, x.bounds@.len() as int),
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    let mut j: usize = 0;
    while j < x.guards.len()
        invariant
            known_in(*k, q.hyp()) && extends(*k, *old(k)),
            s <= 1 && x.den() == q.side(s as int),
            is_point(*k, pt@, s as int, x.bounds@.len() as int),
        decreases x.guards@.len() - j,
    {
        let ghost k0 = *k;
        learn_guard(k, x, s, j, pt, Ghost(q));
        proof {
            lemma_point_stays(*k, k0, pt@, s as int, x.bounds@.len() as int);
        }
        j += 1;
    }
}

/// The first byte of side `s` at its point.
fn first_byte_row(
    k: &mut Known,
    x: &AccessRef<'_>,
    s: u8,
    pt: &Vec<Inequality>,
    Ghost(q): Ghost<OverlapQuestion>,
) -> (r: Option<Inequality>)
    requires
        known_in(*old(k), q.hyp()) && s <= 1 && x.den() == q.side(s as int),
        is_point(*old(k), pt@, s as int, x.bounds@.len() as int),
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
        r matches Some(b) ==> row_in(b, final(k).us@.len() as int) && forall|
            w: World,
            at: spec_fn(int) -> int,
        |
            q.world(w) && #[trigger] fits(*final(k), w, at) ==> first_byte(
                w.m,
                w.args,
                q.side(s as int),
                w.point(s as int),
            ) == Some(b.value(at)),
{
    proof {
        reveal(shows);
        reveal(point_in);
    }
    let ghost hyp = q.hyp();
    let ghost k0 = *k;
    proof {
        reveal(is_point);
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k0, w, at) implies eval_affine(
            w.m,
            w.args,
            point_of(pt@, at),
            x.at.den(),
        ) is Some by {
            lemma_point_here(k0, q, pt@, s as int, w, at);
            reveal(OverlapQuestion::world);
        }
    }
    let r = match affine_row(k, x.at, pt, Ghost(hyp)) {
        Some(r) => r,
        None => return None,
    };
    let by = number_row(x.by as i128);
    let b = match row_sum(&by, &r, x.factor as i128) {
        Some(b) => b,
        None => return None,
    };
    proof {
        let n = k.us@.len() as int;
        assert(row_in(by, n) && row_in(r, n));
        assert forall|w: World, at: spec_fn(int) -> int|
            q.world(w) && #[trigger] fits(*k, w, at) implies first_byte(
            w.m,
            w.args,
            q.side(s as int),
            w.point(s as int),
        ) == Some(b.value(at)) by {
            lemma_extends_fits(*k, k0, w, at);
            lemma_point_here(k0, q, pt@, s as int, w, at);
            assert(b.value(at) == by.value(at) + x.factor as i128 * r.value(at));
        }
    }
    Some(b)
}

/// That the two share a byte.
fn learn_meeting(
    k: &mut Known,
    x: (&AccessRef<'_>, &AccessRef<'_>),
    pt: (&Vec<Inequality>, &Vec<Inequality>),
    Ghost(q): Ghost<OverlapQuestion>,
)
    requires
        known_in(*old(k), q.hyp()) && x.0.den() == q.a && x.1.den() == q.b,
        is_point(*old(k), pt.0@, 0, x.0.bounds@.len() as int),
        is_point(*old(k), pt.1@, 1, x.1.bounds@.len() as int),
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    let ghost hyp = q.hyp();
    let ghost k0 = *k;
    let a = match first_byte_row(k, x.0, 0, pt.0, Ghost(q)) {
        Some(a) => a,
        None => return,
    };
    let ghost k1 = *k;
    proof {
        lemma_point_stays(k1, k0, pt.1@, 1, x.1.bounds@.len() as int);
    }
    let b = match first_byte_row(k, x.1, 1, pt.1, Ghost(q)) {
        Some(b) => b,
        None => return,
    };
    let ghost k2 = *k;
    let (wa, wb) = (x.0.width as i128, x.1.width as i128);
    proof {
        lemma_row_in_more(a, k1.us@.len() as int, k2.us@.len() as int);
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k2, w, at) implies a.value(at) < b.value(at) + wb && b.value(
            at,
        ) < a.value(at) + wa by {
            lemma_extends_fits(k2, k1, w, at);
            assert(first_byte(w.m, w.args, q.side(0), w.point(0)) == Some(a.value(at)));
            assert(first_byte(w.m, w.args, q.side(1), w.point(1)) == Some(b.value(at)));
            reveal(OverlapQuestion::world);
        }
    }
    if learn_sum(k, &b, &a, (-1, wb - 1), Ghost(hyp)) {
        proof {
            assert forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(*k, w, at) implies a.value(at) + -1 * b.value(at) + (wa
                - 1) >= 0 by {
                lemma_extends_fits(*k, k2, w, at);
            }
        }
        let _ = learn_sum(k, &a, &b, (-1, wa - 1), Ghost(hyp));
    }
}

/// A later state's points are the same.
proof fn lemma_point_stays(n: Known, k: Known, ps: Seq<Inequality>, s: int, r: int)
    requires
        extends(n, k) && is_point(k, ps, s, r),
    ensures
        is_point(n, ps, s, r),
{
    reveal(point_in);
    reveal(is_point);
    assert forall|i: int| 0 <= i < ps.len() implies row_in(
        #[trigger] ps[i],
        n.us@.len() as int,
    ) by {
        lemma_row_in_more(ps[i], k.us@.len() as int, n.us@.len() as int);
    }
    assert forall|w: World, at: spec_fn(int) -> int|
        #![trigger fits(n, w, at)]
        fits(n, w, at) && w.point(s).len() == r implies point_of(ps, at) =~= w.point(s) by {
        lemma_extends_fits(n, k, w, at);
    }
}

// ---------------------------------------------------------------- The answers
/// Whether no world is left.
fn refuted(k: &Known, Ghost(q): Ghost<OverlapQuestion>) -> (ok: bool)
    requires
        known_in(*k, q.hyp()),
    ensures
        ok ==> forall|w: World| !#[trigger] q.world(w),
{
    match k.hints.never {
        Some(i) => {
            if i < k.rows.len() && k.rows[i].terms.len() == 0 && k.rows[i].constant < 0 {
                proof {
                    lemma_no_world(*k, q.hyp(), i as int);
                    assert forall|w: World| !#[trigger] q.world(w) by {
                        assert(!(q.hyp())(w));
                    }
                }
                return true;
            }
            false
        },
        None => false,
    }
}

/// A world in question fits with some values.
proof fn lemma_some_values(k: Known, q: OverlapQuestion, w: World) -> (at: spec_fn(int) -> int)
    requires
        known_in(k, q.hyp()) && q.world(w),
    ensures
        fits(k, w, at),
{
    reveal(known_in);
    assert((q.hyp())(w));
    choose|at: spec_fn(int) -> int| #[trigger] fits(k, w, at)
}

/// Whether the two points are one.
fn show_same_point(
    k: &Known,
    p: &Vec<Inequality>,
    r: &Vec<Inequality>,
    Ghost(q): Ghost<OverlapQuestion>,
) -> (ok: bool)
    requires
        known_in(*k, q.hyp()),
        is_point(*k, p@, 0, q.a.bounds.len() as int) && is_point(
            *k,
            r@,
            1,
            q.b.bounds.len() as int,
        ),
    ensures
        ok ==> forall|w: World| #[trigger] q.world(w) ==> w.p == w.q,
{
    if p.len() != r.len() {
        return false;
    }
    let mut d: usize = 0;
    while d < p.len()
        invariant
            p@.len() == r@.len() && d <= p@.len(),
            forall|i: int, w: World, at: spec_fn(int) -> int|
                #![trigger p@[i], fits(*k, w, at)]
                0 <= i < d && fits(*k, w, at) ==> p@[i].value(at) == r@[i].value(at),
        decreases p@.len() - d,
    {
        if !show_same(k, &p[d], &r[d]) {
            return false;
        }
        d += 1;
    }
    proof {
        assert forall|w: World| #[trigger] q.world(w) implies w.p == w.q by {
            let at = lemma_some_values(*k, q, w);
            lemma_point_here(*k, q, p@, 0, w, at);
            lemma_point_here(*k, q, r@, 1, w, at);
            assert forall|i: int| 0 <= i < p@.len() implies point_of(p@, at)[i] == point_of(
                r@,
                at,
            )[i] by {
                assert(p@[i].value(at) == r@[i].value(at));
            }
            assert(w.p =~= w.q);
        }
    }
    true
}

/// Whether the first term at the first point is the second at the second.
fn show_says(
    k: &Known,
    t: (&AffineData, &AffineData),
    p: &Vec<Inequality>,
    r: &Vec<Inequality>,
    Ghost(q): Ghost<OverlapQuestion>,
) -> (ok: bool)
    requires
        known_in(*k, q.hyp()),
        is_point(*k, p@, 0, q.a.bounds.len() as int) && is_point(
            *k,
            r@,
            1,
            q.b.bounds.len() as int,
        ),
    ensures
        ok ==> forall|w: World| #[trigger]
            q.world(w) ==> may_meet(w.m, w.args, Meeting::Says(t.0.den(), t.1.den()), w.p, w.q),
{
    proof {
        reveal(shows);
        reveal(point_in);
    }
    proof {
        reveal(is_point);
    }
    let (x, y) = match (known_affine_row(k, t.0, p, true), known_affine_row(k, t.1, r, true)) {
        (Some(x), Some(y)) => (x, y),
        _ => return false,
    };
    if !show_same(k, &x, &y) {
        return false;
    }
    proof {
        assert forall|w: World| #[trigger] q.world(w) implies may_meet(
            w.m,
            w.args,
            Meeting::Says(t.0.den(), t.1.den()),
            w.p,
            w.q,
        ) by {
            let at = lemma_some_values(*k, q, w);
            lemma_point_here(*k, q, p@, 0, w, at);
            lemma_point_here(*k, q, r@, 1, w, at);
            assert(eval_affine(w.m, w.args, point_of(p@, at), t.0.den()) == Some(x.value(at)));
            assert(eval_affine(w.m, w.args, point_of(r@, at), t.1.den()) == Some(y.value(at)));
        }
    }
    true
}

// ---------------------------------------------------------------- The whole
/// The facts hold in every world in question.
proof fn lemma_facts_given(q: OverlapQuestion, pre: Seq<&AssertData>)
    requires
        q.pre == listed(pre),
    ensures
        forall|i: int| 0 <= i < pre.len() ==> given(q.hyp(), *#[trigger] pre[i]),
{
    assert forall|i: int| 0 <= i < pre.len() implies given(q.hyp(), *#[trigger] pre[i]) by {
        reveal(given);
        assert forall|w: World| #[trigger] (q.hyp())(w) implies fact_holds(
            w.m,
            w.args,
            (*pre[i]).den(),
        ) by {
            reveal(OverlapQuestion::world);
            assert(q.world(w));
            assert(asserts_den(q.pre)[i] == (*pre[i]).den());
        }
    }
}

/// The parameters of all that is asked.
fn learn_all_params(
    k: &mut Known,
    ps: &Vec<Ivl>,
    pre: &Vec<&AssertData>,
    x: (&AccessRef<'_>, &AccessRef<'_>),
    Ghost(q): Ghost<OverlapQuestion>,
)
    requires
        known_in(*old(k), q.hyp()) && q.ps == ps@,
    ensures
        known_in(*final(k), q.hyp()) && extends(*final(k), *old(k)),
{
    learn_params_of_family(k, ps, (x.0.bounds, x.0.guards, x.0.at), Ghost(q));
    learn_params_of_family(k, ps, (x.1.bounds, x.1.guards, x.1.at), Ghost(q));
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            known_in(*k, q.hyp()) && extends(*k, *old(k)) && q.ps == ps@,
        decreases pre@.len() - i,
    {
        match pre[i] {
            AssertData::AllHold { bounds, guards, conclusion, .. } => {
                learn_params_of_family(k, ps, (bounds, guards, conclusion), Ghost(q));
            },
            AssertData::Distinct { bounds, guards, value, .. } => {
                learn_params_of_family(k, ps, (bounds, guards, value), Ghost(q));
            },
            AssertData::Apart { left, right } => {
                learn_params_of_family(k, ps, (&left.bounds, &left.guards, &left.value), Ghost(q));
                learn_params_of_family(
                    k,
                    ps,
                    (&right.bounds, &right.guards, &right.value),
                    Ghost(q),
                );
            },
            AssertData::Stores { .. } => {},
        }
        i += 1;
    }
}

/// What no world contradicts is `meet_only`.
proof fn lemma_answer(q: OverlapQuestion, w: Meeting)
    requires
        forall|x: World| #[trigger] q.world(x) ==> may_meet(x.m, x.args, w, x.p, x.q),
    ensures
        meet_only(q.ps, q.pre, q.a, q.b, w),
{
    reveal(meet_only);
    assert forall|m: Mem, args: Args, p: Point, r: Point|
        #![trigger counts(m, args, q.a, p), counts(m, args, q.b, r)]
        params_in(args, q.ps) && ints_hold(asserts_den(q.pre), m, args) && counts(m, args, q.a, p)
            && counts(m, args, q.b, r) && share(m, args, q.a, p, q.b, r) implies may_meet(
        m,
        args,
        w,
        p,
        r,
    ) by {
        let x = World { m, args, p, q: r };
        assert(q.world(x)) by {
            reveal(OverlapQuestion::world);
        }
    }
}

/// Both points are the same in a later state.
proof fn lemma_both_stay(
    n: Known,
    k: Known,
    pt: (Seq<Inequality>, Seq<Inequality>),
    q: OverlapQuestion,
)
    requires
        extends(n, k),
        is_point(k, pt.0, 0, q.a.bounds.len() as int) && is_point(
            k,
            pt.1,
            1,
            q.b.bounds.len() as int,
        ),
    ensures
        is_point(n, pt.0, 0, q.a.bounds.len() as int) && is_point(
            n,
            pt.1,
            1,
            q.b.bounds.len() as int,
        ),
{
    lemma_point_stays(n, k, pt.0, 0, q.a.bounds.len() as int);
    lemma_point_stays(n, k, pt.1, 1, q.b.bounds.len() as int);
}

/// What a question came to.
pub(crate) struct Answer {
    /// It is shown.
    pub yes: bool,
    /// Nothing was shown, and not because nothing more was to be learnt: the question grew past
    /// what is asked (`too_large`), or its stages were used up.
    pub given_up: bool,
}

/// The check of `overlap::check_meet_only`.
pub(crate) fn answer(
    ps: &Vec<Ivl>,
    pre: &Vec<&AssertData>,
    x: (&AccessRef<'_>, &AccessRef<'_>),
    w: &MeetingRef<'_>,
) -> (r: Answer)
    ensures
        r.yes ==> meet_only(ps@, listed(pre@), x.0.den(), x.1.den(), w.den()),
{
    let ghost q = OverlapQuestion { ps: ps@, pre: listed(pre@), a: x.0.den(), b: x.1.den() };
    let mut k = Known::new(Ghost(q.hyp()));
    learn_all_params(&mut k, ps, pre, x, Ghost(q));
    let (p, r) = learn_coordinates(&mut k, (x.0.bounds.len(), x.1.bounds.len()), Ghost(q));
    // The boxes, then that a byte is shared, then the guards: the offsets come apart by their
    // strides as long as each coordinate stands for itself.
    let ghost k0 = k;
    learn_box(&mut k, x.0, 0, &p, Ghost(q));
    proof {
        lemma_both_stay(k, k0, (p@, r@), q);
    }
    let ghost k1 = k;
    learn_box(&mut k, x.1, 1, &r, Ghost(q));
    proof {
        lemma_both_stay(k, k1, (p@, r@), q);
    }
    let ghost k2 = k;
    learn_meeting(&mut k, x, (&p, &r), Ghost(q));
    proof {
        lemma_both_stay(k, k2, (p@, r@), q);
    }
    let ghost k3 = k;
    learn_guards(&mut k, x.0, 0, &p, Ghost(q));
    proof {
        lemma_both_stay(k, k3, (p@, r@), q);
    }
    let ghost k4 = k;
    learn_guards(&mut k, x.1, 1, &r, Ghost(q));
    proof {
        lemma_both_stay(k, k4, (p@, r@), q);
        lemma_facts_given(q, pre@);
    }
    let ghost k5 = k;
    let own = all_coordinates(&p, &r);
    let mut done: Vec<FactAsked> = Vec::new();
    let mut left: usize = STAGES;
    while left > 0
        invariant
            known_in(k, q.hyp()),
            is_point(k, p@, 0, q.a.bounds.len() as int) && is_point(
                k,
                r@,
                1,
                q.b.bounds.len() as int,
            ),
            q == (OverlapQuestion { ps: ps@, pre: listed(pre@), a: x.0.den(), b: x.1.den() }),
            forall|i: int| 0 <= i < pre@.len() ==> given(q.hyp(), *#[trigger] pre@[i]),
        decreases left,
    {
        left -= 1;
        let ghost k6 = k;
        drive_plain(&mut k, &p, &r, Ghost(q.hyp()));
        proof {
            lemma_both_stay(k, k6, (p@, r@), q);
        }
        if answered_by(&k, &p, &r, w, Ghost(q)) {
            return Answer { yes: true, given_up: false };
        }
        if too_large(&k) {
            return Answer { yes: false, given_up: true };
        }
        let ghost k7 = k;
        // Nothing is asked before the cheaper one is of no use: first what makes no word more, then
        // what lets a fact about distinct entries be asked, and the facts that name new words last.
        let mut more = ask_distinct(&mut k, pre, &own, &mut done, Ghost(q.hyp()));
        if !more {
            more = ask_all_hold(&mut k, pre, &mut done, FactsWanted::Guards, Ghost(q.hyp()));
        }
        if !more {
            more = ask_all_hold(&mut k, pre, &mut done, FactsWanted::Copies, Ghost(q.hyp()));
        }
        if !more {
            more = ask_all_hold(&mut k, pre, &mut done, FactsWanted::Known, Ghost(q.hyp()));
        }
        if !more {
            if ask_apart(&mut k, pre, &own, Ghost(q.hyp())) {
                proof {
                    assert forall|x: World| !#[trigger] q.world(x) by {
                        assert(!(q.hyp())(x));
                    }
                    lemma_answer(q, w.den());
                }
                return Answer { yes: true, given_up: false };
            }
            more = ask_all_hold(&mut k, pre, &mut done, FactsWanted::All, Ghost(q.hyp()));
        }
        if !more {
            // Past the limit no fact is asked any more, and so nothing new comes either.
            return Answer { yes: false, given_up: too_large(&k) };
        }
        proof {
            lemma_both_stay(k, k7, (p@, r@), q);
        }
    }
    Answer { yes: false, given_up: true }
}

/// Whether what is known answers the question.
fn answered_by(
    k: &Known,
    p: &Vec<Inequality>,
    r: &Vec<Inequality>,
    w: &MeetingRef<'_>,
    Ghost(q): Ghost<OverlapQuestion>,
) -> (ok: bool)
    requires
        known_in(*k, q.hyp()),
        is_point(*k, p@, 0, q.a.bounds.len() as int) && is_point(
            *k,
            r@,
            1,
            q.b.bounds.len() as int,
        ),
    ensures
        ok ==> meet_only(q.ps, q.pre, q.a, q.b, w.den()),
{
    if refuted(k, Ghost(q)) {
        proof {
            lemma_answer(q, w.den());
        }
        return true;
    }
    let ok = match w {
        MeetingRef::Never => false,
        MeetingRef::SamePoint => show_same_point(k, p, r, Ghost(q)),
        MeetingRef::Says(s, t) => show_says(k, (s, t), p, r, Ghost(q)),
    };
    if ok {
        proof {
            lemma_answer(q, w.den());
        }
    }
    ok
}

} // verus!
