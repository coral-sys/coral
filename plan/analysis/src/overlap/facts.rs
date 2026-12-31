//! **What the plan's integer facts give of the points**: a fact is asked at points whose box and
//! guards already follow from what is known.
//!
//! - `use_all_hold`: the conclusion at the point is 0 or more.
//! - `use_distinct`: two points of one value are one point.
//! - `use_apart`: a value of the left family is none of the right, so if the two are one there is
//!   no such world.
//! - `use_same_entry`: two words of one table at one entry are one word.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a pattern's fields out"
)]
#![allow(
    clippy::len_zero,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::find_factors::*;
use crate::follows::*;
use crate::overlap::known::*;
use crate::overlap::search::show;
use crate::overlap::terms::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::terms::kind_eq;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The fact holds in every world that `hyp` admits.
#[verifier::opaque]
pub open spec fn given(hyp: spec_fn(World) -> bool, a: AssertData) -> bool {
    forall|w: World| #[trigger] hyp(w) ==> fact_holds(w.m, w.args, a.den())
}

/// The point `pt` counts for a family with this box and these guards, in every world that fits.
pub closed spec fn counts_there(
    k: Known,
    hyp: spec_fn(World) -> bool,
    f: (nat, Seq<Linear>, Seq<Affine>),
    pt: Seq<Inequality>,
) -> bool {
    forall|w: World, at: spec_fn(int) -> int|
        hyp(w) && #[trigger] fits(k, w, at) ==> in_box(w.args, point_of(pt, at), f.0, f.1)
            && guards_hold(w.m, w.args, point_of(pt, at), f.2)
}

/// The points of a family, by its plan data.
spec fn family(
    rank: u64,
    bounds: Seq<LinearData>,
    guards: Seq<AffineData>,
    value: AffineData,
) -> Family {
    Family {
        rank: rank as nat,
        bounds: linears_den(bounds),
        guards: affines_den(guards),
        value: value.den(),
    }
}

/// Over the box of the family every guard has a value, and where they hold the family's value has
/// one.
#[verifier::opaque]
spec fn family_defined(hyp: spec_fn(World) -> bool, f: Family) -> bool {
    forall|w: World, p: Point|
        #![trigger hyp(w), in_box(w.args, p, f.rank, f.bounds)]
        hyp(w) && in_box(w.args, p, f.rank, f.bounds) ==> guards_defined(w.m, w.args, p, f.guards)
            && (guards_hold(w.m, w.args, p, f.guards) ==> eval_affine(
            w.m,
            w.args,
            p,
            f.value,
        ) is Some)
}

/// Point `p` counts for the family and has the value `v` there.
spec fn counts_with(w: World, f: Family, p: Point, v: int) -> bool {
    in_box(w.args, p, f.rank, f.bounds) && guards_hold(w.m, w.args, p, f.guards) && eval_affine(
        w.m,
        w.args,
        p,
        f.value,
    ) == Some(v)
}

/// The point `pt` counts for the family in every world that fits, and row `r` is its value there.
#[verifier::opaque]
spec fn takes(
    k: Known,
    hyp: spec_fn(World) -> bool,
    f: Family,
    pt: Seq<Inequality>,
    r: Inequality,
) -> bool {
    &&& row_in(r, k.us@.len() as int)
    &&& forall|w: World, at: spec_fn(int) -> int|
        hyp(w) && #[trigger] fits(k, w, at) ==> counts_with(w, f, point_of(pt, at), r.value(at))
}

/// Coordinate `j` of the point lies in a box whose bound there is `b`.
#[verifier::opaque]
spec fn inside(k: Known, pt: Seq<Inequality>, b: Linear, j: int) -> bool {
    forall|w: World, at: spec_fn(int) -> int| #[trigger]
        fits(k, w, at) ==> match eval_linear(w.args, point_of(pt, at), b) {
            Some(v) => 0 <= pt[j].value(at) < v,
            None => false,
        }
}

/// Guard `g` holds at the point.
#[verifier::opaque]
spec fn guard_there(k: Known, hyp: spec_fn(World) -> bool, pt: Seq<Inequality>, g: Affine) -> bool {
    forall|w: World, at: spec_fn(int) -> int|
        hyp(w) && #[trigger] fits(k, w, at) ==> match eval_affine(
            w.m,
            w.args,
            point_of(pt, at),
            g,
        ) {
            Some(v) => v >= 0,
            None => false,
        }
}

// ---------------------------------------------------------------- What stays when more becomes
// known
proof fn lemma_extends_twice(n: Known, k: Known, j: Known)
    requires
        extends(n, k) && extends(k, j),
    ensures
        extends(n, j),
{
    assert(j.us@ =~= n.us@.subrange(0, j.us@.len() as int)) by {
        assert forall|i: int| 0 <= i < j.us@.len() implies j.us@[i] == n.us@[i] by {
            assert(j.us@[i] == k.us@[i] && k.us@[i] == n.us@[i]);
        }
    }
    assert(j.rows@ =~= n.rows@.subrange(0, j.rows@.len() as int)) by {
        assert forall|i: int| 0 <= i < j.rows@.len() implies j.rows@[i] == n.rows@[i] by {
            assert(j.rows@[i] == k.rows@[i] && k.rows@[i] == n.rows@[i]);
        }
    }
}

proof fn lemma_point_in_more(pt: Seq<Inequality>, n: int, m: int)
    requires
        point_in(pt, n) && n <= m,
    ensures
        point_in(pt, m),
{
    reveal(point_in);
    assert forall|i: int| 0 <= i < pt.len() implies row_in(#[trigger] pt[i], m) by {
        lemma_row_in_more(pt[i], n, m);
    }
}

proof fn lemma_guard_there_more(
    n: Known,
    k: Known,
    hyp: spec_fn(World) -> bool,
    pt: Seq<Inequality>,
    g: Affine,
)
    requires
        extends(n, k) && guard_there(k, hyp, pt, g),
    ensures
        guard_there(n, hyp, pt, g),
{
    reveal(guard_there);
    assert forall|w: World, at: spec_fn(int) -> int|
        hyp(w) && #[trigger] fits(n, w, at) implies match eval_affine(
        w.m,
        w.args,
        point_of(pt, at),
        g,
    ) {
        Some(v) => v >= 0,
        None => false,
    } by {
        lemma_extends_fits(n, k, w, at);
    }
}

proof fn lemma_takes_more(
    n: Known,
    k: Known,
    hyp: spec_fn(World) -> bool,
    f: Family,
    pt: Seq<Inequality>,
    r: Inequality,
)
    requires
        extends(n, k) && takes(k, hyp, f, pt, r),
    ensures
        takes(n, hyp, f, pt, r),
{
    reveal(takes);
    lemma_row_in_more(r, k.us@.len() as int, n.us@.len() as int);
    assert forall|w: World, at: spec_fn(int) -> int|
        hyp(w) && #[trigger] fits(n, w, at) implies counts_with(
        w,
        f,
        point_of(pt, at),
        r.value(at),
    ) by {
        lemma_extends_fits(n, k, w, at);
    }
}

// ---------------------------------------------------------------- Rows compared
/// Whether `a` is at least `b + gap` in every world that `k` fits.
fn show_above(k: &Known, a: &Inequality, b: &Inequality, gap: i128) -> (ok: bool)
    ensures
        ok ==> forall|w: World, at: spec_fn(int) -> int| #[trigger]
            fits(*k, w, at) ==> a.value(at) >= b.value(at) + gap,
{
    let Some(d) = row_sum(a, b, -1) else {
        return false;
    };
    let Some(constant) = d.constant.checked_sub(gap) else {
        return false;
    };
    let ghost whole = d;
    let r = Inequality { terms: d.terms, constant };
    if !show(k, &r) {
        return false;
    }
    proof {
        assert forall|w: World, at: spec_fn(int) -> int| #[trigger] fits(*k, w, at) implies a.value(
            at,
        ) >= b.value(at) + gap by {
            assert(r.value(at) >= 0);
            assert(whole.value(at) == a.value(at) + (-1) * b.value(at));
            assert(r.value(at) == whole.value(at) - gap);
        }
    }
    true
}

/// `a - b` is 0 or more: known, unless it says nothing.
fn learn_above(
    k: &mut Known,
    a: &Inequality,
    b: &Inequality,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp),
        row_in(*a, old(k).us@.len() as int) && row_in(*b, old(k).us@.len() as int),
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*old(k), w, at) ==> a.value(at) >= b.value(at),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
        final(k).us@ == old(k).us@,
{
    let Some(d) = row_sum(a, b, -1) else {
        return false;
    };
    if d.terms.len() == 0 && d.constant >= 0 {
        return true;
    }
    proof {
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*k, w, at) implies d.value(at) >= 0 by {
            assert(d.value(at) == a.value(at) + (-1) * b.value(at));
        }
    }
    k.learn(d, Ghost(hyp));
    true
}

/// Two rows with one value: known, as two rows.
fn learn_same(
    k: &mut Known,
    a: &Inequality,
    b: &Inequality,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp),
        row_in(*a, old(k).us@.len() as int) && row_in(*b, old(k).us@.len() as int),
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*old(k), w, at) ==> a.value(at) == b.value(at),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
        final(k).us@ == old(k).us@,
{
    let ghost k0 = *k;
    let one = learn_above(k, a, b, Ghost(hyp));
    let ghost k1 = *k;
    proof {
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*k, w, at) implies b.value(at) >= a.value(at) by {
            lemma_extends_fits(k1, k0, w, at);
        }
    }
    let two = learn_above(k, b, a, Ghost(hyp));
    proof {
        lemma_extends_twice(*k, k1, k0);
    }
    one && two
}

// ---------------------------------------------------------------- A point that counts
/// Whether the point lies in the box.
fn check_in_box(k: &Known, bounds: &Vec<LinearData>, pt: &Vec<Inequality>) -> (ok: bool)
    requires
        point_in(pt@, k.us@.len() as int),
    ensures
        ok ==> forall|w: World, at: spec_fn(int) -> int| #[trigger]
            fits(*k, w, at) ==> in_box(
                w.args,
                point_of(pt@, at),
                bounds@.len(),
                linears_den(bounds@),
            ),
{
    if bounds.len() != pt.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < bounds.len()
        invariant
            i <= bounds@.len() && bounds@.len() == pt@.len(),
            point_in(pt@, k.us@.len() as int),
            forall|j: int| 0 <= j < i ==> inside(*k, pt@, #[trigger] linears_den(bounds@)[j], j),
        decreases bounds@.len() - i,
    {
        let Some(b) = linear_row(k, &bounds[i], pt) else {
            return false;
        };
        if !show(k, &pt[i]) || !show_above(k, &b, &pt[i], 1) {
            return false;
        }
        proof {
            reveal(shows);
            reveal(point_in);
            reveal(inside);
            assert(linears_den(bounds@)[i as int] == bounds@[i as int].den());
            assert(inside(*k, pt@, linears_den(bounds@)[i as int], i as int));
        }
        i += 1;
    }
    proof {
        let bs = linears_den(bounds@);
        assert forall|w: World, at: spec_fn(int) -> int| #[trigger] fits(*k, w, at) implies in_box(
            w.args,
            point_of(pt@, at),
            bounds@.len(),
            bs,
        ) by {
            let p = point_of(pt@, at);
            assert forall|j: int|
                #![trigger eval_linear(w.args, p, bs[j])]
                0 <= j < bs.len() implies match eval_linear(w.args, p, bs[j]) {
                Some(b) => 0 <= p[j] < b,
                None => false,
            } by {
                assert(inside(*k, pt@, bs[j], j));
                reveal(inside);
                assert(p[j] == pt@[j].value(at));
            }
        }
    }
    true
}

/// `show`, by the search that finds every answer which sums of rows give. `show` takes the last
/// unknown away first, and a parameter stands before each coordinate: that a card has a token at
/// all, `own - 1 >= 0`, follows from `t >= 0` and `own - t - 1 >= 0`, and it does not see it.
fn show_by_any_sum(k: &Known, r: &Inequality) -> (ok: bool)
    ensures
        ok ==> forall|w: World, at: spec_fn(int) -> int| #[trigger]
            fits(*k, w, at) ==> r.value(at) >= 0,
{
    proof {
        reveal(rows_hold);
    }
    match find_factors(&k.rows, r, k.us.len()) {
        Some(by) => check_factors(&k.rows, r, &by, k.us.len()),
        None => false,
    }
}

/// Whether one guard holds at the point, where it is known to have a value.
fn check_guard(
    k: &mut Known,
    g: &AffineData,
    pt: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp) && point_in(pt@, old(k).us@.len() as int),
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*old(k), w, at) ==> eval_affine(
                w.m,
                w.args,
                point_of(pt@, at),
                g.den(),
            ) is Some,
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
        ok ==> guard_there(*final(k), hyp, pt@, g.den()),
{
    proof {
        reveal(shows);
        reveal(point_in);
    }
    let Some(r) = affine_row(k, g, pt, Ghost(hyp)) else {
        return false;
    };
    let ok = show(k, &r);
    // A fact without coordinates is asked once at a point, and one that says when it holds is rare:
    // it is worth the longer search.
    let ok = ok || (pt.len() == 0 && g.words.len() == 0 && show_by_any_sum(k, &r));
    proof {
        reveal(guard_there);
    }
    ok
}

proof fn lemma_guards_hold(
    k: Known,
    hyp: spec_fn(World) -> bool,
    pt: Seq<Inequality>,
    gs: Seq<Affine>,
)
    requires
        forall|j: int| 0 <= j < gs.len() ==> guard_there(k, hyp, pt, #[trigger] gs[j]),
    ensures
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k, w, at) ==> guards_hold(w.m, w.args, point_of(pt, at), gs),
{
    assert forall|w: World, at: spec_fn(int) -> int|
        hyp(w) && #[trigger] fits(k, w, at) implies guards_hold(
        w.m,
        w.args,
        point_of(pt, at),
        gs,
    ) by {
        let p = point_of(pt, at);
        assert forall|j: int|
            #![trigger eval_affine(w.m, w.args, p, gs[j])]
            0 <= j < gs.len() implies match eval_affine(w.m, w.args, p, gs[j]) {
            Some(g) => g >= 0,
            None => false,
        } by {
            assert(guard_there(k, hyp, pt, gs[j]));
            reveal(guard_there);
        }
    }
}

/// Whether the guards hold at the point, where they are known to have values.
fn check_guards(
    k: &mut Known,
    guards: &Vec<AffineData>,
    pt: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp) && point_in(pt@, old(k).us@.len() as int),
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*old(k), w, at) ==> guards_defined(
                w.m,
                w.args,
                point_of(pt@, at),
                affines_den(guards@),
            ),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
        ok ==> forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*final(k), w, at) ==> guards_hold(
                w.m,
                w.args,
                point_of(pt@, at),
                affines_den(guards@),
            ),
{
    let ghost (k0, gs) = (*k, affines_den(guards@));
    let mut i: usize = 0;
    while i < guards.len()
        invariant
            i <= guards@.len() && gs == affines_den(guards@) && k0 == *old(k),
            known_in(*k, hyp) && extends(*k, k0) && point_in(pt@, k0.us@.len() as int),
            forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(k0, w, at) ==> guards_defined(
                    w.m,
                    w.args,
                    point_of(pt@, at),
                    gs,
                ),
            forall|j: int| 0 <= j < i ==> guard_there(*k, hyp, pt@, #[trigger] gs[j]),
        decreases guards@.len() - i,
    {
        let ghost k1 = *k;
        proof {
            lemma_point_in_more(pt@, k0.us@.len() as int, k1.us@.len() as int);
            assert forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(k1, w, at) implies eval_affine(
                w.m,
                w.args,
                point_of(pt@, at),
                guards@[i as int].den(),
            ) is Some by {
                lemma_extends_fits(k1, k0, w, at);
                assert(gs[i as int] == guards@[i as int].den());
            }
        }
        let ok = check_guard(k, &guards[i], pt, Ghost(hyp));
        proof {
            lemma_extends_twice(*k, k1, k0);
        }
        if !ok {
            return false;
        }
        proof {
            assert forall|j: int| 0 <= j < i + 1 implies guard_there(
                *k,
                hyp,
                pt@,
                #[trigger] gs[j],
            ) by {
                if j < i {
                    lemma_guard_there_more(*k, k1, hyp, pt@, gs[j]);
                } else {
                    assert(gs[j] == guards@[j].den());
                }
            }
        }
        i += 1;
    }
    proof {
        lemma_guards_hold(*k, hyp, pt@, gs);
    }
    true
}

/// Whether `pt` counts for the box and guards of a fact, whose guards have values over the box. The
/// guards' words become known.
pub fn check_counts_there(
    k: &mut Known,
    dims: u64,
    bounds: &Vec<LinearData>,
    guards: &Vec<AffineData>,
    pt: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp) && point_in(pt@, old(k).us@.len() as int),
        forall|w: World, p: Point|
            #![trigger hyp(w), in_box(w.args, p, dims as nat, linears_den(bounds@))]
            hyp(w) && in_box(w.args, p, dims as nat, linears_den(bounds@)) ==> guards_defined(
                w.m,
                w.args,
                p,
                affines_den(guards@),
            ),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
        ok ==> counts_there(
            *final(k),
            hyp,
            (dims as nat, linears_den(bounds@), affines_den(guards@)),
            pt@,
        ),
{
    if dims != bounds.len() as u64 || !check_in_box(k, bounds, pt) {
        return false;
    }
    let ghost k0 = *k;
    let ok = check_guards(k, guards, pt, Ghost(hyp));
    proof {
        if ok {
            assert forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(*k, w, at) implies in_box(
                w.args,
                point_of(pt@, at),
                dims as nat,
                linears_den(bounds@),
            ) && guards_hold(w.m, w.args, point_of(pt@, at), affines_den(guards@)) by {
                lemma_extends_fits(*k, k0, w, at);
            }
        }
    }
    ok
}

/// The family's value at `pt`, if the point counts.
fn value_at(
    k: &mut Known,
    rank: u64,
    bounds: &Vec<LinearData>,
    guards: &Vec<AffineData>,
    value: &AffineData,
    pt: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (r: Option<Inequality>)
    requires
        known_in(*old(k), hyp) && point_in(pt@, old(k).us@.len() as int),
        family_defined(hyp, family(rank, bounds@, guards@, *value)),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
        r matches Some(s) ==> takes(*final(k), hyp, family(rank, bounds@, guards@, *value), pt@, s),
{
    proof {
        reveal(shows);
        reveal(point_in);
    }
    let ghost k0 = *k;
    let ghost f = family(rank, bounds@, guards@, *value);
    proof {
        reveal(family_defined);
        assert forall|w: World, p: Point|
            #![trigger hyp(w), in_box(w.args, p, rank as nat, linears_den(bounds@))]
            hyp(w) && in_box(w.args, p, rank as nat, linears_den(bounds@)) implies guards_defined(
            w.m,
            w.args,
            p,
            affines_den(guards@),
        ) by {
            assert(in_box(w.args, p, f.rank, f.bounds));
        }
    }
    if !check_counts_there(k, rank, bounds, guards, pt, Ghost(hyp)) {
        return None;
    }
    let ghost k1 = *k;
    proof {
        lemma_point_in_more(pt@, k0.us@.len() as int, k1.us@.len() as int);
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k1, w, at) implies eval_affine(
            w.m,
            w.args,
            point_of(pt@, at),
            value.den(),
        ) is Some by {
            assert(in_box(w.args, point_of(pt@, at), f.rank, f.bounds));
        }
    }
    let r = affine_row(k, value, pt, Ghost(hyp));
    proof {
        lemma_extends_twice(*k, k1, k0);
        if r is Some {
            let s = r->0;
            reveal(takes);
            assert forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(*k, w, at) implies counts_with(
                w,
                f,
                point_of(pt@, at),
                s.value(at),
            ) by {
                lemma_extends_fits(*k, k1, w, at);
            }
        }
    }
    r
}

// ---------------------------------------------------------------- What each fact says of its
// points
/// The `AllHold` fact whose conclusion is the family's value.
spec fn all_hold_of(f: Family) -> MemAssert {
    MemAssert::AllHold { rank: f.rank, bounds: f.bounds, guards: f.guards, conclusion: f.value }
}

/// The `Distinct` fact of the family.
spec fn distinct_of(f: Family) -> MemAssert {
    MemAssert::Distinct { rank: f.rank, bounds: f.bounds, guards: f.guards, value: f.value }
}

proof fn lemma_given_at(hyp: spec_fn(World) -> bool, a: AssertData, w: World)
    requires
        given(hyp, a) && hyp(w),
    ensures
        fact_holds(w.m, w.args, a.den()),
{
    reveal(given);
}

/// What a family's fact says at one point of its box.
spec fn defined_at(w: World, f: Family, p: Point) -> bool {
    &&& guards_defined(w.m, w.args, p, f.guards)
    &&& guards_hold(w.m, w.args, p, f.guards) ==> eval_affine(w.m, w.args, p, f.value) is Some
}

proof fn lemma_family_defined(hyp: spec_fn(World) -> bool, f: Family)
    requires
        forall|w: World, p: Point|
            hyp(w) && in_box(w.args, p, f.rank, f.bounds) ==> #[trigger] defined_at(w, f, p),
    ensures
        family_defined(hyp, f),
{
    reveal(family_defined);
    assert forall|w: World, p: Point|
        #![trigger hyp(w), in_box(w.args, p, f.rank, f.bounds)]
        hyp(w) && in_box(w.args, p, f.rank, f.bounds) implies guards_defined(
        w.m,
        w.args,
        p,
        f.guards,
    ) && (guards_hold(w.m, w.args, p, f.guards) ==> eval_affine(
        w.m,
        w.args,
        p,
        f.value,
    ) is Some) by {
        assert(defined_at(w, f, p));
    }
}

proof fn lemma_all_hold_at(w: World, f: Family, p: Point)
    requires
        fact_holds(w.m, w.args, all_hold_of(f)),
        in_box(w.args, p, f.rank, f.bounds),
    ensures
        defined_at(w, f, p),
        guards_hold(w.m, w.args, p, f.guards) ==> eval_affine(w.m, w.args, p, f.value)->0 >= 0,
{
    let a = all_hold_of(f);
    match a {
        MemAssert::AllHold { rank: r, bounds: b, guards: g, conclusion: c } => {
            assert(r == f.rank && b == f.bounds && g == f.guards && c == f.value);
            assert(in_box(w.args, p, r, b));
        },
        _ => {},
    }
}

proof fn lemma_distinct_at(w: World, f: Family, p: Point)
    requires
        fact_holds(w.m, w.args, distinct_of(f)),
        in_box(w.args, p, f.rank, f.bounds),
    ensures
        defined_at(w, f, p),
{
    let a = distinct_of(f);
    match a {
        MemAssert::Distinct { rank: r, bounds: b, guards: g, value: c } => {
            assert(r == f.rank && b == f.bounds && g == f.guards && c == f.value);
            assert(in_box(w.args, p, r, b));
        },
        _ => {},
    }
}

proof fn lemma_distinct_one(w: World, f: Family, p: Point, q: Point, v: int)
    requires
        fact_holds(w.m, w.args, distinct_of(f)),
        counts_with(w, f, p, v) && counts_with(w, f, q, v),
    ensures
        p == q,
{
    let a = distinct_of(f);
    match a {
        MemAssert::Distinct { rank: r, bounds: b, guards: g, value: c } => {
            assert(r == f.rank && b == f.bounds && g == f.guards && c == f.value);
            assert(in_box(w.args, p, r, b));
            assert(in_box(w.args, q, r, b));
        },
        _ => {},
    }
}

proof fn lemma_apart_at(w: World, f: Family, g: Family, p: Point)
    requires
        fact_holds(w.m, w.args, MemAssert::Apart { left: f, right: g }),
    ensures
        in_box(w.args, p, f.rank, f.bounds) ==> defined_at(w, f, p),
        in_box(w.args, p, g.rank, g.bounds) ==> defined_at(w, g, p),
{
    let a = MemAssert::Apart { left: f, right: g };
    match a {
        MemAssert::Apart { left: l, right: r } => {
            assert(l == f && r == g);
            assert(in_box(w.args, p, l.rank, l.bounds) == in_box(w.args, p, f.rank, f.bounds));
            assert(in_box(w.args, p, r.rank, r.bounds) == in_box(w.args, p, g.rank, g.bounds));
        },
        _ => {},
    }
}

proof fn lemma_apart_none(w: World, f: Family, g: Family, p: Point, q: Point, v: int)
    requires
        fact_holds(w.m, w.args, MemAssert::Apart { left: f, right: g }),
    ensures
        !(counts_with(w, f, p, v) && counts_with(w, g, q, v)),
{
    let a = MemAssert::Apart { left: f, right: g };
    match a {
        MemAssert::Apart { left: l, right: r } => {
            assert(l == f && r == g);
            assert(in_box(w.args, p, l.rank, l.bounds) == in_box(w.args, p, f.rank, f.bounds));
            assert(in_box(w.args, q, r.rank, r.bounds) == in_box(w.args, q, g.rank, g.bounds));
        },
        _ => {},
    }
}

proof fn lemma_all_hold_says(hyp: spec_fn(World) -> bool, a: AssertData, f: Family)
    requires
        given(hyp, a) && a.den() == all_hold_of(f),
    ensures
        family_defined(hyp, f),
        forall|w: World, p: Point, v: int| hyp(w) && #[trigger] counts_with(w, f, p, v) ==> v >= 0,
{
    assert forall|w: World, p: Point|
        hyp(w) && in_box(w.args, p, f.rank, f.bounds) implies #[trigger] defined_at(w, f, p) by {
        lemma_given_at(hyp, a, w);
        lemma_all_hold_at(w, f, p);
    }
    lemma_family_defined(hyp, f);
    assert forall|w: World, p: Point, v: int| hyp(w) && #[trigger] counts_with(w, f, p, v) implies v
        >= 0 by {
        lemma_given_at(hyp, a, w);
        lemma_all_hold_at(w, f, p);
    }
}

proof fn lemma_distinct_says(hyp: spec_fn(World) -> bool, a: AssertData, f: Family)
    requires
        given(hyp, a) && a.den() == distinct_of(f),
    ensures
        family_defined(hyp, f),
        forall|w: World, p: Point, q: Point, v: int|
            hyp(w) && #[trigger] counts_with(w, f, p, v) && #[trigger] counts_with(w, f, q, v) ==> p
                == q,
{
    assert forall|w: World, p: Point|
        hyp(w) && in_box(w.args, p, f.rank, f.bounds) implies #[trigger] defined_at(w, f, p) by {
        lemma_given_at(hyp, a, w);
        lemma_distinct_at(w, f, p);
    }
    lemma_family_defined(hyp, f);
    assert forall|w: World, p: Point, q: Point, v: int|
        hyp(w) && #[trigger] counts_with(w, f, p, v) && #[trigger] counts_with(w, f, q, v) implies p
        == q by {
        lemma_given_at(hyp, a, w);
        lemma_distinct_one(w, f, p, q, v);
    }
}

proof fn lemma_apart_says(hyp: spec_fn(World) -> bool, a: AssertData, f: Family, g: Family)
    requires
        given(hyp, a) && a.den() == (MemAssert::Apart { left: f, right: g }),
    ensures
        family_defined(hyp, f) && family_defined(hyp, g),
        forall|w: World, p: Point, q: Point, v: int|
            hyp(w) && #[trigger] counts_with(w, f, p, v) ==> !#[trigger] counts_with(w, g, q, v),
{
    assert forall|w: World, p: Point|
        hyp(w) && in_box(w.args, p, f.rank, f.bounds) implies #[trigger] defined_at(w, f, p) by {
        lemma_given_at(hyp, a, w);
        lemma_apart_at(w, f, g, p);
    }
    assert forall|w: World, p: Point|
        hyp(w) && in_box(w.args, p, g.rank, g.bounds) implies #[trigger] defined_at(w, g, p) by {
        lemma_given_at(hyp, a, w);
        lemma_apart_at(w, f, g, p);
    }
    lemma_family_defined(hyp, f);
    lemma_family_defined(hyp, g);
    assert forall|w: World, p: Point, q: Point, v: int|
        hyp(w) && #[trigger] counts_with(w, f, p, v) implies !#[trigger] counts_with(
        w,
        g,
        q,
        v,
    ) by {
        lemma_given_at(hyp, a, w);
        lemma_apart_none(w, f, g, p, q, v);
    }
}

/// An `AllHold` fact at `pt`: its conclusion becomes known.
pub fn use_all_hold(
    k: &mut Known,
    a: &AssertData,
    pt: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp) && given(hyp, *a) && point_in(pt@, old(k).us@.len() as int),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let AssertData::AllHold { rank, bounds, guards, conclusion } = a else {
        return false;
    };
    let ghost k0 = *k;
    let ghost f = family(*rank, bounds@, guards@, *conclusion);
    proof {
        assert(a.den() == all_hold_of(f)) by {
            reveal(AssertData::den);
        }
        lemma_all_hold_says(hyp, *a, f);
    }
    let Some(r) = value_at(k, *rank, bounds, guards, conclusion, pt, Ghost(hyp)) else {
        return false;
    };
    let ghost k1 = *k;
    proof {
        reveal(takes);
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k1, w, at) implies r.value(at) >= 0 by {
            assert(counts_with(w, f, point_of(pt@, at), r.value(at)));
        }
    }
    k.learn(r, Ghost(hyp));
    proof {
        lemma_extends_twice(*k, k1, k0);
    }
    true
}

/// A `Distinct` fact at two points of one value: each coordinate of the one is that of the other,
/// two rows a coordinate.
pub fn use_distinct(
    k: &mut Known,
    a: &AssertData,
    p: &Vec<Inequality>,
    q: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp) && given(hyp, *a),
        point_in(p@, old(k).us@.len() as int) && point_in(q@, old(k).us@.len() as int),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let AssertData::Distinct { rank, bounds, guards, value } = a else {
        return false;
    };
    let ghost k0 = *k;
    let ghost f = family(*rank, bounds@, guards@, *value);
    proof {
        assert(a.den() == distinct_of(f)) by {
            reveal(AssertData::den);
        }
        lemma_distinct_says(hyp, *a, f);
    }
    if p.len() != q.len() {
        return false;
    }
    let Some(x) = value_at(k, *rank, bounds, guards, value, p, Ghost(hyp)) else {
        return false;
    };
    let ghost k1 = *k;
    proof {
        lemma_point_in_more(q@, k0.us@.len() as int, k1.us@.len() as int);
    }
    let y = value_at(k, *rank, bounds, guards, value, q, Ghost(hyp));
    let ghost k2 = *k;
    proof {
        lemma_extends_twice(k2, k1, k0);
        lemma_takes_more(k2, k1, hyp, f, p@, x);
    }
    let Some(y) = y else {
        return false;
    };
    if !show_above(k, &x, &y, 0) || !show_above(k, &y, &x, 0) {
        return false;
    }
    proof {
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k2, w, at) implies point_of(p@, at) == point_of(q@, at) by {
            reveal(takes);
            assert(x.value(at) == y.value(at));
            assert(counts_with(w, f, point_of(p@, at), x.value(at)));
            assert(counts_with(w, f, point_of(q@, at), x.value(at)));
        }
        lemma_point_in_more(p@, k0.us@.len() as int, k2.us@.len() as int);
        lemma_point_in_more(q@, k0.us@.len() as int, k2.us@.len() as int);
    }
    let ok = learn_same_point(k, p, q, Ghost(hyp));
    proof {
        lemma_extends_twice(*k, k2, k0);
    }
    ok
}

/// Two points that are one: each coordinate of the one is that of the other.
fn learn_same_point(
    k: &mut Known,
    p: &Vec<Inequality>,
    q: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp) && p@.len() == q@.len(),
        point_in(p@, old(k).us@.len() as int) && point_in(q@, old(k).us@.len() as int),
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*old(k), w, at) ==> point_of(p@, at) == point_of(q@, at),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let ghost k0 = *k;
    let mut ok = true;
    let mut i: usize = 0;
    while i < p.len()
        invariant
            i <= p@.len() && p@.len() == q@.len() && k0 == *old(k),
            known_in(*k, hyp) && extends(*k, k0) && k.us@ == k0.us@,
            point_in(p@, k0.us@.len() as int) && point_in(q@, k0.us@.len() as int),
            forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(k0, w, at) ==> point_of(p@, at) == point_of(q@, at),
        decreases p@.len() - i,
    {
        let ghost k1 = *k;
        proof {
            reveal(point_in);
            assert forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(k1, w, at) implies p@[i as int].value(at)
                == q@[i as int].value(at) by {
                lemma_extends_fits(k1, k0, w, at);
                assert(point_of(p@, at)[i as int] == p@[i as int].value(at));
                assert(point_of(q@, at)[i as int] == q@[i as int].value(at));
            }
        }
        let one = learn_same(k, &p[i], &q[i], Ghost(hyp));
        proof {
            lemma_extends_twice(*k, k1, k0);
        }
        ok = ok && one;
        i += 1;
    }
    ok
}

/// Two families that share no value, each at a point, with one value: there is no such world.
proof fn lemma_apart_no_world(
    k: Known,
    hyp: spec_fn(World) -> bool,
    a: (Family, Seq<Inequality>, Inequality),
    b: (Family, Seq<Inequality>, Inequality),
)
    requires
        known_in(k, hyp),
        takes(k, hyp, a.0, a.1, a.2) && takes(k, hyp, b.0, b.1, b.2),
        forall|w: World, at: spec_fn(int) -> int| #[trigger]
            fits(k, w, at) ==> a.2.value(at) == b.2.value(at),
        forall|w: World, p: Point, q: Point, v: int|
            hyp(w) && #[trigger] counts_with(w, a.0, p, v) ==> !#[trigger] counts_with(
                w,
                b.0,
                q,
                v,
            ),
    ensures
        forall|w: World| !#[trigger] hyp(w),
{
    let ((f, p, x), (g, q, y)) = (a, b);
    assert forall|w: World| !#[trigger] hyp(w) by {
        if hyp(w) {
            reveal(known_in);
            reveal(takes);
            let at = choose|at: spec_fn(int) -> int| #[trigger] fits(k, w, at);
            assert(fits(k, w, at));
            assert(counts_with(w, f, point_of(p, at), x.value(at)));
            assert(counts_with(w, g, point_of(q, at), x.value(at)));
        }
    }
}

/// An `Apart` fact at a point of its left family and one of its right with one value: there is no
/// such world.
pub fn use_apart(
    k: &mut Known,
    a: &AssertData,
    p: &Vec<Inequality>,
    q: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp) && given(hyp, *a),
        point_in(p@, old(k).us@.len() as int) && point_in(q@, old(k).us@.len() as int),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
        ok ==> forall|w: World| !#[trigger] hyp(w),
{
    let AssertData::Apart { left, right } = a else {
        return false;
    };
    let ghost k0 = *k;
    let ghost (f, g) = (left.den(), right.den());
    proof {
        assert(a.den() == (MemAssert::Apart { left: f, right: g })) by {
            reveal(AssertData::den);
        }
        lemma_apart_says(hyp, *a, f, g);
        assert(f == family(left.rank, left.bounds@, left.guards@, left.value));
        assert(g == family(right.rank, right.bounds@, right.guards@, right.value));
    }
    let Some(x) = value_at(
        k,
        left.rank,
        &left.bounds,
        &left.guards,
        &left.value,
        p,
        Ghost(hyp),
    ) else {
        return false;
    };
    let ghost k1 = *k;
    proof {
        lemma_point_in_more(q@, k0.us@.len() as int, k1.us@.len() as int);
    }
    let y = value_at(k, right.rank, &right.bounds, &right.guards, &right.value, q, Ghost(hyp));
    let ghost k2 = *k;
    proof {
        lemma_extends_twice(k2, k1, k0);
        lemma_takes_more(k2, k1, hyp, f, p@, x);
    }
    let Some(y) = y else {
        return false;
    };
    if !show_above(k, &x, &y, 0) || !show_above(k, &y, &x, 0) {
        return false;
    }
    proof {
        lemma_apart_no_world(k2, hyp, (f, p@, x), (g, q@, y));
    }
    true
}

/// Two words of one table at one entry: they are one, two rows.
pub fn use_same_entry(
    k: &mut Known,
    x: usize,
    y: usize,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp) && x < old(k).us@.len() && y < old(k).us@.len(),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let same = match (&k.us[x], &k.us[y]) {
        (
            Unknown::Word { buffer: b, kind: i, entry: e },
            Unknown::Word { buffer: c, kind: j, entry: f },
        ) => *b == *c && kind_eq(i, j) && show_above(k, e, f, 0) && show_above(k, f, e, 0),
        _ => false,
    };
    if !same {
        return false;
    }
    let (r, s) = (unknown_row(x), unknown_row(y));
    proof {
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*k, w, at) implies r.value(at) == s.value(at) by {
            reveal(mean);
            assert(stands_for(w, k.us@[x as int], at, at(x as int)));
            assert(stands_for(w, k.us@[y as int], at, at(y as int)));
        }
    }
    learn_same(k, &r, &s, Ghost(hyp))
}

} // verus!
