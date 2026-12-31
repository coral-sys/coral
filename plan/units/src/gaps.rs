//! What is asked of a found coordinate, as a list of gaps: "this term is at most that one and a
//! number, and both have values". A list says what a coordinate is (`says_gaps`), that there is one
//! (`reaches_gaps`), that a list of owners never falls (`grows_gap`), or that a point lies in a box
//! (`below_gaps`). A caller asks for a list or adds it to what it knows (`surely_all`, `hold_all`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::collapsible_if,
    clippy::manual_map,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::found_coordinates::*;
use crate::point_terms::*;
use coral_plan_analysis::defined::*;
use coral_plan_analysis::premises::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// `a` at the places `at_a` is at most `b` at the places `at_b`, and `c`.
pub struct Gap {
    /// The lower term.
    pub a: AffineData,
    /// Where it is read.
    pub at_a: Vec<LinearData>,
    /// The upper term.
    pub b: AffineData,
    /// Where it is read.
    pub at_b: Vec<LinearData>,
    /// How far the lower may be above the upper.
    pub c: i64,
}

impl Gap {
    /// It holds at `x`, and both terms have values there.
    // verus-lint: allow(no-new-open-spec): one inequality of two values
    pub open spec fn holds(self, x: At) -> bool {
        term_at(self.a, self.at_a@, x) matches Some(u) && term_at(
            self.b,
            self.at_b@,
            x,
        ) matches Some(v) && u <= v + self.c
    }

    /// Its places are known at points of `rank` coordinates.
    // verus-lint: allow(no-new-open-spec): two predicates
    pub open spec fn known(self, dims: int, params: int) -> bool {
        places_known(self.at_a@, dims, params) && places_known(self.at_b@, dims, params)
    }
}

/// Every gap holds at `x`.
#[verifier::opaque]
pub open spec fn all_hold(gs: Seq<Gap>, x: At) -> bool {
    forall|i: int| 0 <= i < gs.len() ==> (#[trigger] gs[i]).holds(x)
}

/// Every gap's places are known.
#[verifier::opaque]
pub open spec fn all_known(gs: Seq<Gap>, dims: int, params: int) -> bool {
    forall|i: int| 0 <= i < gs.len() ==> (#[trigger] gs[i]).known(dims, params)
}

// ---------------------------------------------------------------- Asking and adding
/// Every gap holds wherever the caller stands, or in both cases of a guard of one of the facts
/// `pre`.
pub fn surely_all(p: &mut PointPremises, pre: &Vec<AssertData>, gs: &Vec<Gap>) -> (ok: bool)
    requires
        old(p).ok(),
        forall|x: At| #[trigger] (old(p).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
        all_known(gs@, old(p).rank as int, old(p).params as int),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
        ok ==> forall|x: At| #[trigger] (final(p).when@)(x) ==> all_hold(gs@, x),
{
    surely_each(p, pre, gs, true)
}

/// Every gap holds by what is known; `hard`: or with more facts read, or in both cases of a guard.
pub fn surely_each(p: &mut PointPremises, pre: &Vec<AssertData>, gs: &Vec<Gap>, hard: bool) -> (ok:
    bool)
    requires
        old(p).ok(),
        forall|x: At| #[trigger] (old(p).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
        all_known(gs@, old(p).rank as int, old(p).params as int),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
        ok ==> forall|x: At| #[trigger] (final(p).when@)(x) ==> all_hold(gs@, x),
{
    proof {
        reveal(gap_holds);
    }
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            p.ok() && old(p).grows(*p),
            forall|x: At| #[trigger] (p.when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
            all_known(gs@, p.rank as int, p.params as int),
            forall|x: At, k: int|
                #![trigger (p.when@)(x), gs@[k]]
                (p.when@)(x) && 0 <= k < i ==> gs@[k].holds(x),
        decreases gs@.len() - i,
    {
        proof {
            reveal(gap_holds);
        }
        let g = &gs[i];
        proof {
            reveal(all_known);
            assert(gs@[i as int].known(p.rank as int, p.params as int));
        }
        let ghost before = *p;
        let ok = if hard {
            p.surely_gap_by_cases(pre, (&g.a, &g.at_a), (&g.b, &g.at_b), g.c)
        } else {
            p.surely_gap((&g.a, &g.at_a), (&g.b, &g.at_b), g.c)
        };
        proof {
            lemma_grows(*old(p), before, *p);
        }
        if !ok {
            return false;
        }
        proof {
            assert forall|x: At, k: int|
                #![trigger (p.when@)(x), gs@[k]]
                (p.when@)(x) && 0 <= k < i + 1 implies gs@[k].holds(x) by {
                assert((before.when@)(x));
                if k == i {
                    assert(gap_at((g.a, g.at_a@), (g.b, g.at_b@), g.c as int, x));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(all_hold);
    }
    true
}

/// Every gap holds wherever the caller stands, and is known from now on.
pub fn hold_all(p: &mut PointPremises, gs: &Vec<Gap>)
    requires
        old(p).ok(),
        all_known(gs@, old(p).rank as int, old(p).params as int),
        forall|x: At| #[trigger] (old(p).when@)(x) ==> all_hold(gs@, x),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
{
    proof {
        reveal(gap_holds);
    }
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            p.ok() && old(p).grows(*p),
            all_known(gs@, p.rank as int, p.params as int),
            forall|x: At| #[trigger] (p.when@)(x) ==> all_hold(gs@, x),
        decreases gs@.len() - i,
    {
        proof {
            reveal(gap_holds);
        }
        let g = &gs[i];
        proof {
            reveal(all_known);
            assert(gs@[i as int].known(p.rank as int, p.params as int));
            assert forall|x: At| #[trigger] (p.when@)(x) implies gap_at(
                (g.a, g.at_a@),
                (g.b, g.at_b@),
                g.c as int,
                x,
            ) by {
                reveal(all_hold);
                assert(gs@[i as int].holds(x));
            }
        }
        let ghost before = *p;
        p.hold_gap((&g.a, &g.at_a), (&g.b, &g.at_b), g.c);
        proof {
            lemma_grows(*old(p), before, *p);
        }
        i += 1;
    }
}

/// The words of the gaps are in question from now on: the facts that load them are worth a place.
pub fn ask_of(p: &mut PointPremises, gs: &Vec<Gap>)
    requires
        old(p).ok(),
        all_known(gs@, old(p).rank as int, old(p).params as int),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
{
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            p.ok() && old(p).grows(*p),
            all_known(gs@, p.rank as int, p.params as int),
        decreases gs@.len() - i,
    {
        proof {
            reveal(all_known);
            assert(gs@[i as int].known(p.rank as int, p.params as int));
        }
        let ghost before = *p;
        p.want(&gs[i].a, &gs[i].at_a);
        proof {
            lemma_grows(*old(p), before, *p);
        }
        let ghost between = *p;
        p.want(&gs[i].b, &gs[i].at_b);
        proof {
            lemma_grows(*old(p), between, *p);
        }
        i += 1;
    }
}

// ---------------------------------------------------------------- Lists
/// `0 <= x[d]`, and `x[d] < b` for a term `b` of the point.
fn between_zero_and(d: u64, b: AffineData, rank: usize) -> (gs: Vec<Gap>)
    requires
        d < rank,
    ensures
        forall|params: int| 0 <= params ==> #[trigger] all_known(gs@, rank as int, params),
        forall|x: At|
            x.pt.len() == rank ==> (#[trigger] all_hold(gs@, x) <==> (eval_affine(
                x.m,
                x.args,
                x.pt,
                b.den(),
            ) matches Some(v) && 0 <= x.pt[d as int] < v)),
{
    let zero = number(0);
    let low = Gap {
        a: linear_term(&zero),
        at_a: own_places(rank),
        b: coordinate(1, d),
        at_b: own_places(rank),
        c: 0,
    };
    let high = Gap {
        a: coordinate(1, d),
        at_a: own_places(rank),
        b,
        at_b: own_places(rank),
        c: -1,
    };
    let mut gs: Vec<Gap> = Vec::new();
    gs.push(low);
    gs.push(high);
    proof {
        assert forall|params: int| 0 <= params implies #[trigger] all_known(
            gs@,
            rank as int,
            params,
        ) by {
            reveal(all_known);
        }
        assert forall|x: At| x.pt.len() == rank implies (#[trigger] all_hold(gs@, x) <==> (
        eval_affine(x.m, x.args, x.pt, b.den()) matches Some(v) && 0 <= x.pt[d as int] < v)) by {
            reveal(all_hold);
            coral_plan_analysis::ranges::lemma_const_at(x.args, x.pt, 0);
            assert(place_at(low.at_a@, x).pt == x.pt && place_at(low.at_b@, x).pt == x.pt);
            assert(place_at(high.at_a@, x).pt == x.pt && place_at(high.at_b@, x).pt == x.pt);
            if all_hold(gs@, x) {
                assert(gs@[0].holds(x) && gs@[1].holds(x));
            }
            if low.holds(x) && high.holds(x) {
                assert forall|i: int| 0 <= i < gs@.len() implies (#[trigger] gs@[i]).holds(x) by {
                    assert(i == 0 || i == 1);
                }
            }
        }
    }
    gs
}

// ---------------------------------------------------------------- A found coordinate
/// One gap more.
proof fn lemma_push(gs: Seq<Gap>, g: Gap, x: At)
    ensures
        all_hold(gs.push(g), x) <==> all_hold(gs, x) && g.holds(x),
{
    reveal(all_hold);
    let hs = gs.push(g);
    if all_hold(hs, x) {
        assert(hs[gs.len() as int].holds(x));
        assert forall|i: int| 0 <= i < gs.len() implies (#[trigger] gs[i]).holds(x) by {
            assert(hs[i] == gs[i]);
        }
    }
    if all_hold(gs, x) && g.holds(x) {
        assert forall|i: int| 0 <= i < hs.len() implies (#[trigger] hs[i]).holds(x) by {
            if i < gs.len() {
                assert(hs[i] == gs[i]);
            }
        }
    }
}

/// One gap more whose places are known.
proof fn lemma_push_known(gs: Seq<Gap>, g: Gap, rank: int, params: int)
    requires
        all_known(gs, rank, params) && g.known(rank, params),
    ensures
        all_known(gs.push(g), rank, params),
{
    reveal(all_known);
    assert forall|i: int| 0 <= i < gs.push(g).len() implies (#[trigger] gs.push(g)[i]).known(
        rank,
        params,
    ) by {
        if i < gs.len() {
            assert(gs.push(g)[i] == gs[i]);
        }
    }
}

/// The places of a point of `rank` coordinates.
fn gap_here(a: AffineData, b: AffineData, c: i64, rank: usize) -> (g: Gap)
    ensures
        g.a == a && g.b == b && g.c == c,
        forall|params: int| 0 <= params ==> #[trigger] g.known(rank as int, params),
        forall|x: At|
            x.pt.len() == rank ==> (#[trigger] g.holds(x) <==> (eval_affine(
                x.m,
                x.args,
                x.pt,
                a.den(),
            ) matches Some(u) && eval_affine(x.m, x.args, x.pt, b.den()) matches Some(v) && u <= v
                + c)),
{
    let g = Gap { a, at_a: own_places(rank), b, at_b: own_places(rank), c };
    proof {
        assert forall|params: int| 0 <= params implies #[trigger] g.known(rank as int, params) by {
            assert(places_known(g.at_a@, rank as int, params));
            assert(places_known(g.at_b@, rank as int, params));
        }
        assert forall|x: At| x.pt.len() == rank implies (#[trigger] g.holds(x) <==> (eval_affine(
            x.m,
            x.args,
            x.pt,
            a.den(),
        ) matches Some(u) && eval_affine(x.m, x.args, x.pt, b.den()) matches Some(v) && u <= v
            + c)) by {
            assert(place_at(g.at_a@, x).pt == x.pt && place_at(g.at_b@, x).pt == x.pt);
        }
    }
    g
}

/// No gap.
fn none(rank: usize) -> (gs: Vec<Gap>)
    ensures
        forall|params: int| #[trigger] all_known(gs@, rank as int, params),
        forall|x: At| #[trigger] all_hold(gs@, x),
{
    let gs: Vec<Gap> = Vec::new();
    proof {
        reveal(all_known);
        reveal(all_hold);
    }
    gs
}

/// What a quotient says, as gaps.
fn quotient_says(f: &FoundData, d: u64, dims: usize, params: usize) -> (r: Option<Vec<Gap>>)
    requires
        d < dims,
    ensures
        r matches Some(gs) ==> all_known(gs@, dims as int, params as int) && forall|x: At|
            stands(dims as int, params as int, x) ==> (#[trigger] all_hold(gs@, x) <==> f.says(
                d as int,
                x,
            )),
{
    let (per, of) = match f {
        FoundData::Quotient { per, of } => (per, of),
        _ => return None,
    };
    proof {
        reveal(FoundData::says);
    }
    let mut gs = none(dims);
    let less = per.checked_sub(1)?;
    let low = gap_here(coordinate(*per, d), copy_term(of), 0, dims);
    let high = gap_here(copy_term(of), coordinate(*per, d), less, dims);
    let ghost g0 = gs@;
    gs.push(low);
    let ghost g1 = gs@;
    gs.push(high);
    proof {
        lemma_push_known(g0, low, dims as int, params as int);
        lemma_push_known(g1, high, dims as int, params as int);
        assert forall|x: At| stands(dims as int, params as int, x) implies (#[trigger] all_hold(
            gs@,
            x,
        ) <==> f.says(d as int, x)) by {
            lemma_push(g0, low, x);
            lemma_push(g1, high, x);
            assert(low.holds(x) == low.holds(x) && high.holds(x) == high.holds(x));
        }
    }
    Some(gs)
}

/// What an owner says, as gaps.
fn owner_says(f: &FoundData, d: u64, dims: usize, params: usize) -> (r: Option<Vec<Gap>>)
    requires
        d < dims,
    ensures
        r matches Some(gs) ==> all_known(gs@, dims as int, params as int) && forall|x: At|
            stands(dims as int, params as int, x) ==> (#[trigger] all_hold(gs@, x) <==> f.says(
                d as int,
                x,
            )),
{
    proof {
        reveal(number_place);
    }
    let (of, list, up) = match f {
        FoundData::Owner { of, list, up } => (of, list, up),
        _ => return None,
    };
    proof {
        reveal(FoundData::says);
    }
    let mut gs = none(dims);
    let end = of_parameters(up, params)?;
    let at = place_and(d, 0);
    let next = place_and(d, 1);
    let zero = number(0);
    let from = gap_here(linear_term(&zero), coordinate(1, d), 0, dims);
    let to = Gap {
        a: coordinate(1, d),
        at_a: own_places(dims),
        b: coordinate(1, 0),
        at_b: end,
        c: -1,
    };
    let low = Gap { a: word_term(list), at_a: at, b: copy_term(of), at_b: own_places(dims), c: 0 };
    let high = Gap {
        a: copy_term(of),
        at_a: own_places(dims),
        b: word_term(list),
        at_b: next,
        c: -1,
    };
    let ghost g0 = gs@;
    gs.push(from);
    let ghost g1 = gs@;
    gs.push(to);
    let ghost g2 = gs@;
    gs.push(low);
    let ghost g3 = gs@;
    gs.push(high);
    proof {
        let (r, n) = (dims as int, params as int);
        assert(from.known(r, n) && to.known(r, n) && low.known(r, n) && high.known(r, n));
        lemma_push_known(g0, from, r, n);
        lemma_push_known(g1, to, r, n);
        lemma_push_known(g2, low, r, n);
        lemma_push_known(g3, high, r, n);
        assert forall|x: At| stands(dims as int, params as int, x) implies (#[trigger] all_hold(
            gs@,
            x,
        ) <==> f.says(d as int, x)) by {
            lemma_push(g0, from, x);
            lemma_push(g1, to, x);
            lemma_push(g2, low, x);
            lemma_push(g3, high, x);
            coral_plan_analysis::ranges::lemma_const_at(x.args, x.pt, 0);
            assert(from.holds(x) == from.holds(x));
            assert(place_at(to.at_a@, x).pt == x.pt);
            assert(place_at(low.at_b@, x).pt == x.pt);
            assert(place_at(high.at_a@, x).pt == x.pt);
            assert(place_at(to.at_b@, x).pt == seq![owners(*up, x.args)->Some_0]);
            assert(place_at(low.at_a@, x).pt == seq![x.pt[d as int] + 0]);
            assert(place_at(high.at_b@, x).pt == seq![x.pt[d as int] + 1]);
        }
    }
    Some(gs)
}

/// **What `f` says of coordinate `d`**, as gaps.
pub fn says_gaps(f: &FoundData, d: u64, dims: usize, params: usize) -> (r: Option<Vec<Gap>>)
    requires
        d < dims,
    ensures
        r matches Some(gs) ==> all_known(gs@, dims as int, params as int) && forall|x: At|
            stands(dims as int, params as int, x) ==> (#[trigger] all_hold(gs@, x) <==> f.says(
                d as int,
                x,
            )),
{
    match f {
        FoundData::Quotient { .. } => quotient_says(f, d, dims, params),
        FoundData::Owner { .. } => owner_says(f, d, dims, params),
    }
}

/// **That there is one**, as gaps: the place has a value, and a list of owners begins at or before
/// it and ends behind it.
pub fn reaches_gaps(f: &FoundData, dims: usize, params: usize) -> (r: Option<Vec<Gap>>)
    ensures
        r matches Some(gs) ==> all_known(gs@, dims as int, params as int) && forall|x: At|
            stands(dims as int, params as int, x) && #[trigger] all_hold(gs@, x) ==> f.reaches(x),
{
    proof {
        reveal(number_place);
    }
    proof {
        reveal(FoundData::reaches);
    }
    let mut gs = none(dims);
    match f {
        FoundData::Quotient { of, .. } => {
            let value = gap_here(copy_term(of), copy_term(of), 0, dims);
            let ghost g0 = gs@;
            gs.push(value);
            proof {
                lemma_push_known(g0, value, dims as int, params as int);
                assert forall|x: At|
                    stands(dims as int, params as int, x) && #[trigger] all_hold(
                        gs@,
                        x,
                    ) implies f.reaches(x) by {
                    lemma_push(g0, value, x);
                    assert(value.holds(x));
                }
            }
        },
        FoundData::Owner { of, list, up } => {
            let end = of_parameters(up, params)?;
            let zero = number(0);
            let first = of_parameters(&zero, params)?;
            let some = Gap {
                a: linear_term(&zero),
                at_a: own_places(dims),
                b: coordinate(1, 0),
                at_b: of_parameters(up, params)?,
                c: 0,
            };
            let low = Gap {
                a: word_term(list),
                at_a: first,
                b: copy_term(of),
                at_b: own_places(dims),
                c: 0,
            };
            let high = Gap {
                a: copy_term(of),
                at_a: own_places(dims),
                b: word_term(list),
                at_b: end,
                c: -1,
            };
            let ghost g0 = gs@;
            gs.push(some);
            let ghost g1 = gs@;
            gs.push(low);
            let ghost g2 = gs@;
            gs.push(high);
            proof {
                let (r, n) = (dims as int, params as int);
                assert(some.known(r, n) && low.known(r, n) && high.known(r, n));
                lemma_push_known(g0, some, r, n);
                lemma_push_known(g1, low, r, n);
                lemma_push_known(g2, high, r, n);
                assert forall|x: At|
                    stands(dims as int, params as int, x) && #[trigger] all_hold(
                        gs@,
                        x,
                    ) implies f.reaches(x) by {
                    lemma_push(g0, some, x);
                    lemma_push(g1, low, x);
                    lemma_push(g2, high, x);
                    coral_plan_analysis::ranges::lemma_const_at(x.args, x.pt, 0);
                    coral_plan_analysis::ranges::lemma_const_at(x.args, Seq::empty(), 0);
                    assert(place_at(some.at_a@, x).pt == x.pt);
                    assert(place_at(low.at_b@, x).pt == x.pt);
                    assert(place_at(high.at_a@, x).pt == x.pt);
                    assert(place_at(some.at_b@, x).pt == seq![owners(*up, x.args)->Some_0]);
                    assert(place_at(low.at_a@, x).pt == seq![0int]);
                    assert(place_at(high.at_b@, x).pt == seq![owners(*up, x.args)->Some_0]);
                }
            }
        },
    }
    Some(gs)
}

/// **Coordinate `d` lies from 0 up to, not including, the bound `b`**, as gaps.
pub fn below_gaps(d: u64, b: &LinearData, dims: usize) -> (gs: Vec<Gap>)
    requires
        d < dims,
    ensures
        forall|params: int| 0 <= params ==> #[trigger] all_known(gs@, dims as int, params),
        forall|x: At|
            x.pt.len() == dims ==> (#[trigger] all_hold(gs@, x) <==> (eval_linear(
                x.args,
                x.pt,
                b.den(),
            ) matches Some(v) && 0 <= x.pt[d as int] < v)),
{
    let t = linear_term(b);
    let gs = between_zero_and(d, t, dims);
    proof {
        assert forall|x: At| x.pt.len() == dims implies (#[trigger] all_hold(gs@, x) <==> (
        eval_linear(x.args, x.pt, b.den()) matches Some(v) && 0 <= x.pt[d as int] < v)) by {
            assert(eval_affine(x.m, x.args, x.pt, t.den()) == eval_linear(x.args, x.pt, b.den()));
        }
    }
    gs
}

/// **`a` is at most `b`** at the point, as one gap.
pub fn at_most_gap(a: &AffineData, b: &AffineData, dims: usize) -> (gs: Vec<Gap>)
    ensures
        forall|params: int| 0 <= params ==> #[trigger] all_known(gs@, dims as int, params),
        forall|x: At|
            x.pt.len() == dims ==> (#[trigger] all_hold(gs@, x) <==> (eval_affine(
                x.m,
                x.args,
                x.pt,
                a.den(),
            ) matches Some(u) && eval_affine(x.m, x.args, x.pt, b.den()) matches Some(v) && u
                <= v)),
{
    let g = gap_here(copy_term(a), copy_term(b), 0, dims);
    let mut gs = none(dims);
    let ghost g0 = gs@;
    gs.push(g);
    proof {
        assert forall|params: int| 0 <= params implies #[trigger] all_known(
            gs@,
            dims as int,
            params,
        ) by {
            assert(all_known(g0, dims as int, params));
            assert(g.known(dims as int, params));
            lemma_push_known(g0, g, dims as int, params);
        }
        assert forall|x: At| x.pt.len() == dims implies (#[trigger] all_hold(gs@, x) <==> (
        eval_affine(x.m, x.args, x.pt, a.den()) matches Some(u) && eval_affine(
            x.m,
            x.args,
            x.pt,
            b.den(),
        ) matches Some(v) && u <= v)) by {
            lemma_push(g0, g, x);
            assert(g.holds(x) == g.holds(x));
        }
    }
    gs
}

/// **The term is 0 or more** at the point, as one gap.
pub fn not_negative_gap(a: &AffineData, dims: usize) -> (gs: Vec<Gap>)
    ensures
        forall|params: int| 0 <= params ==> #[trigger] all_known(gs@, dims as int, params),
        forall|x: At|
            x.pt.len() == dims ==> (#[trigger] all_hold(gs@, x) <==> (eval_affine(
                x.m,
                x.args,
                x.pt,
                a.den(),
            ) matches Some(v) && 0 <= v)),
{
    let zero = number(0);
    let g = gap_here(linear_term(&zero), copy_term(a), 0, dims);
    let mut gs = none(dims);
    let ghost g0 = gs@;
    gs.push(g);
    proof {
        assert forall|params: int| 0 <= params implies #[trigger] all_known(
            gs@,
            dims as int,
            params,
        ) by {
            assert(all_known(g0, dims as int, params));
            assert(g.known(dims as int, params));
            lemma_push_known(g0, g, dims as int, params);
        }
        assert forall|x: At| x.pt.len() == dims implies (#[trigger] all_hold(gs@, x) <==> (
        eval_affine(x.m, x.args, x.pt, a.den()) matches Some(v) && 0 <= v)) by {
            lemma_push(g0, g, x);
            coral_plan_analysis::ranges::lemma_const_at(x.args, x.pt, 0);
            assert(g.holds(x) == g.holds(x));
        }
    }
    gs
}

/// `below_gaps`, for a term that loads words: a member below its count.
pub fn below_count_gaps(d: u64, b: &AffineData, dims: usize) -> (gs: Vec<Gap>)
    requires
        d < dims,
    ensures
        forall|params: int| 0 <= params ==> #[trigger] all_known(gs@, dims as int, params),
        forall|x: At|
            x.pt.len() == dims ==> (#[trigger] all_hold(gs@, x) <==> (eval_affine(
                x.m,
                x.args,
                x.pt,
                b.den(),
            ) matches Some(v) && 0 <= x.pt[d as int] < v)),
{
    between_zero_and(d, copy_term(b), dims)
}

/// **A list of owners does not fall at owner `x[0]`**, as one gap over one coordinate.
pub fn grows_gap(list: &WordData) -> (gs: Vec<Gap>)
    ensures
        forall|params: int| 0 <= params ==> #[trigger] all_known(gs@, 1, params),
        forall|x: At|
            x.pt.len() == 1 && #[trigger] all_hold(gs@, x) ==> (list_entry(
                *list,
                x.m,
                x.args,
                x.pt[0],
            ) matches Some(a) && list_entry(*list, x.m, x.args, x.pt[0] + 1) matches Some(b) && a
                <= b),
{
    let g = Gap {
        a: word_term(list),
        at_a: place_and(0, 0),
        b: word_term(list),
        at_b: place_and(0, 1),
        c: 0,
    };
    let mut gs = none(1);
    let ghost g0 = gs@;
    gs.push(g);
    proof {
        assert forall|params: int| 0 <= params implies #[trigger] all_known(gs@, 1, params) by {
            assert(all_known(g0, 1usize as int, params));
            assert(places_known(g.at_a@, 1, params) && places_known(g.at_b@, 1, params));
            lemma_push_known(g0, g, 1, params);
        }
        assert forall|x: At| x.pt.len() == 1 && #[trigger] all_hold(gs@, x) implies (list_entry(
            *list,
            x.m,
            x.args,
            x.pt[0],
        ) matches Some(a) && list_entry(*list, x.m, x.args, x.pt[0] + 1) matches Some(b) && a
            <= b) by {
            lemma_push(g0, g, x);
            assert(place_at(g.at_a@, x).pt == seq![x.pt[0] + 0]);
            assert(place_at(g.at_b@, x).pt == seq![x.pt[0] + 1]);
        }
    }
    gs
}

} // verus!
