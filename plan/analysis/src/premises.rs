//! **What is known at the points where a caller stands**: `overlap::known` for one point. The
//! caller says where it stands (`PointPremises::when`: at a point of a view whose guards hold,
//! say), adds what holds there and asks what follows. Terms are read at places: each coordinate of
//! a term is itself a term of the point (`place_at`), so a fact on the starts of request `s` can be
//! read at the request that the point's third coordinate names.
//!
//! `PointPremises::ok` is that all that is known holds wherever `when` does. An answer is about
//! `when` too: "wherever the caller stands `a` is at most `b + c`, and both have values"
//! (`surely_gap`).
//!
//! **A word without a value** is no unknown at all: a term that loads one is not known, and nothing
//! is said of it. A word becomes known by a guard that holds, or by a fact that loads it. A caller
//! that needs a word names it first (`want`), so that the facts that load it are looked for
//! (`fact_places`).
//!
//! **Two cases.** Some answers hold for one reason where a fact's guard holds and for another where
//! it does not: a window's count is 0 or more because the window has not moved, or because it is
//! full. `surely_gap_by_cases` asks in both. What is supposed in a case is one row more, and it is
//! taken back by cutting the lists to their old lengths (`undo`).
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
use crate::defined::*;
use crate::fact_places::*;
use crate::find_factors::*;
use crate::follows::*;
use crate::overlap::facts::*;
use crate::overlap::known::*;
use crate::overlap::search::*;
use crate::overlap::terms::*;
use crate::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements: places
/// The point has `rank` coordinates, and the first `params` parameters have values.
// verus-lint: allow(no-new-open-spec): two facts of a point
pub open spec fn stands(dims: int, params: int, x: At) -> bool {
    x.pt.len() == dims && ints_in(x.args, params as nat)
}

/// `sig` gives each coordinate of a term as a term of the point, without a runtime stride, over
/// names that have values.
#[verifier::opaque]
pub open spec fn places_known(sig: Seq<LinearData>, dims: int, params: int) -> bool {
    forall|d: int|
        0 <= d < sig.len() ==> linear_known((#[trigger] sig[d]).den(), dims as nat, params as nat)
            && sig[d].den().stride_terms.len() == 0
}

/// The point whose coordinates are the values of the terms `sig` at `x`.
#[verifier::opaque]
pub open spec fn places(sig: Seq<LinearData>, x: At) -> Point {
    Seq::new(sig.len(), |d: int| eval_linear(x.args, x.pt, sig[d].den())->Some_0)
}

/// The place that `sig` gives at `x`.
// verus-lint: allow(no-new-open-spec): one update
pub open spec fn place_at(sig: Seq<LinearData>, x: At) -> At {
    At { pt: places(sig, x), ..x }
}

/// The value of term `a` at the place that `sig` gives.
// verus-lint: allow(no-new-open-spec): one evaluation, named for its place
pub open spec fn term_at(a: AffineData, sig: Seq<LinearData>, x: At) -> Option<int> {
    let q = place_at(sig, x);
    eval_affine(q.m, q.args, q.pt, a.den())
}

// ---------------------------------------------------------------- Statements: what is known
/// The world of a point.
// verus-lint: allow(no-new-open-spec): one value
pub open spec fn world_of(x: At) -> World {
    World { m: x.m, args: x.args, p: x.pt, q: Seq::empty() }
}

/// The point of a world.
// verus-lint: allow(no-new-open-spec): one value
pub open spec fn at_of(w: World) -> At {
    At { m: w.m, args: w.args, pt: w.p }
}

/// The worlds of the points where `when` holds.
// verus-lint: allow(no-new-open-spec): one predicate
pub open spec fn worlds(when: spec_fn(At) -> bool) -> spec_fn(World) -> bool {
    |w: World| w.q == Seq::<int>::empty() && when(at_of(w))
}

/// What is known where the caller stands.
pub struct PointPremises {
    /// The coordinates of a point.
    pub rank: usize,
    /// The plan's parameters.
    pub params: usize,
    /// The unknowns and the rows.
    pub k: Known,
    /// The row of each coordinate.
    pub own: Vec<Inequality>,
    /// The words that the caller asks about, whether or not they are known to have values.
    pub wanted: Vec<WordForm>,
    /// The facts that were read, each at a place: the row that it gave there is known, or it gave
    /// none by what was known then.
    pub done: Vec<FactPlace>,
    /// The facts that gave a row at some place, in a case that was taken back too: whoever asks
    /// again needs no others.
    pub read: Vec<usize>,
    /// Where the caller stands.
    pub when: Ghost<spec_fn(At) -> bool>,
}

/// The unknowns are the parameters first and then the point's coordinates, of which `own` has the
/// rows: the search takes the later ones away by rows that bound them with earlier ones.
spec fn owns(own: Seq<Inequality>, us: Seq<Unknown>, dims: int, params: int) -> bool {
    &&& own.len() == dims && params + dims <= us.len() && point_in(own, us.len() as int)
    &&& forall|d: int| 0 <= d < dims ==> #[trigger] owns_one(own, us, params, d)
}

/// Unknown `params + d` is coordinate `d`, and row `d` is that unknown.
#[verifier::opaque]
spec fn owns_one(own: Seq<Inequality>, us: Seq<Unknown>, params: int, d: int) -> bool {
    us[params + d] == Unknown::Dim(0, d as u64) && is_unknown(own[d], params + d)
}

/// The row is the one unknown `u`.
#[verifier::opaque]
spec fn is_unknown(r: Inequality, u: int) -> bool {
    forall|at: spec_fn(int) -> int| #[trigger] r.value(at) == at(u)
}

impl PointPremises {
    /// **All that is known holds** wherever `when` does.
    #[verifier::opaque]
    pub closed spec fn ok(self) -> bool {
        &&& self.rank <= 1000 && owns(self.own@, self.k.us@, self.rank as int, self.params as int)
        &&& known_in(self.k, worlds(self.when@))
        &&& forall|x: At| #[trigger]
            (self.when@)(x) ==> stands(self.rank as int, self.params as int, x)
    }

    /// `after` speaks of the same points.
    // verus-lint: allow(no-new-open-spec): three equalities
    pub open spec fn grows(self, after: PointPremises) -> bool {
        after.when == self.when && after.rank == self.rank && after.params == self.params
    }
}

/// Wherever the caller stands, the term has a value of 0 or more.
#[verifier::opaque]
pub open spec fn term_holds(p: PointPremises, a: AffineData, sig: Seq<LinearData>) -> bool {
    forall|x: At| #[trigger] (p.when@)(x) ==> (term_at(a, sig, x) matches Some(v) && v >= 0)
}

/// `a` is at most `b` and `c` at `x`, and both have values there. Each is a term and the places
/// that it is read at.
// verus-lint: allow(no-new-open-spec): one inequality of two values
pub open spec fn gap_at(
    a: (AffineData, Seq<LinearData>),
    b: (AffineData, Seq<LinearData>),
    c: int,
    x: At,
) -> bool {
    term_at(a.0, a.1, x) matches Some(u) && term_at(b.0, b.1, x) matches Some(v) && u <= v + c
}

/// So it is wherever the caller stands.
#[verifier::opaque]
pub open spec fn gap_holds(
    p: PointPremises,
    a: (AffineData, Seq<LinearData>),
    b: (AffineData, Seq<LinearData>),
    c: int,
) -> bool {
    forall|x: At| #[trigger] (p.when@)(x) ==> gap_at(a, b, c, x)
}

/// `ps` are the rows of the place that `sig` gives, wherever the caller stands.
spec fn rows_of_place(p: PointPremises, ps: Seq<Inequality>, sig: Seq<LinearData>) -> bool {
    &&& point_in(ps, p.k.us@.len() as int)
    &&& forall|w: World, at: spec_fn(int) -> int| #[trigger]
        fits(p.k, w, at) && (p.when@)(at_of(w)) ==> point_of(ps, at) == place_at(sig, at_of(w)).pt
}

/// Row `r` is the term `a` at the place `sig`, wherever the caller stands.
spec fn row_of_term(p: PointPremises, r: Inequality, a: AffineData, sig: Seq<LinearData>) -> bool {
    &&& row_in(r, p.k.us@.len() as int)
    &&& forall|w: World, at: spec_fn(int) -> int| #[trigger]
        fits(p.k, w, at) && (p.when@)(at_of(w)) ==> term_at(a, sig, at_of(w)) == Some(r.value(at))
}

// ---------------------------------------------------------------- Proofs
/// Growth is of the same points twice over.
pub proof fn lemma_grows(a: PointPremises, b: PointPremises, c: PointPremises)
    requires
        a.grows(b) && b.grows(c),
    ensures
        a.grows(c),
{
}

/// A point where the caller stands has the coordinates and the parameters of the list.
pub proof fn lemma_stands(p: PointPremises, x: At)
    requires
        p.ok(),
        (p.when@)(x),
    ensures
        stands(p.rank as int, p.params as int, x),
{
    reveal(PointPremises::ok);
}

/// Values for the unknowns at a point where the caller stands.
proof fn lemma_values(p: PointPremises, x: At) -> (at: spec_fn(int) -> int)
    requires
        p.ok(),
        (p.when@)(x),
    ensures
        fits(p.k, world_of(x), at),
        at_of(world_of(x)) == x,
{
    reveal(rows_hold);
    reveal(PointPremises::ok);
    reveal(known_in);
    let w = world_of(x);
    assert(at_of(w) == x);
    assert(worlds(p.when@)(w));
    choose|at: spec_fn(int) -> int| #[trigger] fits(p.k, w, at)
}

/// Where no values fit what is known, the caller stands nowhere.
proof fn lemma_nowhere(p: PointPremises)
    requires
        p.ok(),
        forall|w: World, at: spec_fn(int) -> int| !#[trigger] fits(p.k, w, at),
    ensures
        forall|x: At| !#[trigger] (p.when@)(x),
{
    assert forall|x: At| !#[trigger] (p.when@)(x) by {
        if (p.when@)(x) {
            let at = lemma_values(p, x);
        }
    }
}

/// The rows of the coordinates have the point's values.
proof fn lemma_own_point(p: PointPremises, w: World, at: spec_fn(int) -> int)
    requires
        p.ok(),
        fits(p.k, w, at) && (p.when@)(at_of(w)),
    ensures
        point_of(p.own@, at) == w.p,
{
    reveal(rows_hold);
    reveal(PointPremises::ok);
    reveal(mean);
    assert(stands(p.rank as int, p.params as int, at_of(w)));
    assert(point_of(p.own@, at) =~= w.p) by {
        assert forall|d: int| 0 <= d < p.rank implies point_of(p.own@, at)[d] == w.p[d] by {
            let u = p.params + d;
            assert(owns_one(p.own@, p.k.us@, p.params as int, d));
            reveal(owns_one);
            reveal(is_unknown);
            assert(p.own@[d].value(at) == at(u));
            assert(stands_for(w, p.k.us@[u], at, at(u)));
        }
    }
}

/// The coordinates' rows are there still when more is known.
proof fn lemma_owns_more(own: Seq<Inequality>, k: Known, n: Known, dims: int, params: int)
    requires
        owns(own, k.us@, dims, params) && extends(n, k) && 0 <= params,
    ensures
        owns(own, n.us@, dims, params),
{
    reveal(point_in);
    assert forall|d: int| 0 <= d < dims implies #[trigger] owns_one(own, n.us@, params, d) by {
        reveal(owns_one);
        assert(owns_one(own, k.us@, params, d));
        assert(n.us@[params + d] == k.us@[params + d]);
    }
    assert forall|i: int| 0 <= i < own.len() implies row_in(
        #[trigger] own[i],
        n.us@.len() as int,
    ) by {
        lemma_row_in_more(own[i], k.us@.len() as int, n.us@.len() as int);
    }
}

/// A row of a term is one still when more is known.
proof fn lemma_term_row_more(
    p: PointPremises,
    n: PointPremises,
    r: Inequality,
    a: AffineData,
    sig: Seq<LinearData>,
)
    requires
        row_of_term(p, r, a, sig) && p.grows(n) && extends(n.k, p.k),
    ensures
        row_of_term(n, r, a, sig),
{
    reveal(rows_hold);
    lemma_row_in_more(r, p.k.us@.len() as int, n.k.us@.len() as int);
    assert forall|w: World, at: spec_fn(int) -> int| #[trigger]
        fits(n.k, w, at) && (n.when@)(at_of(w)) implies term_at(a, sig, at_of(w)) == Some(
        r.value(at),
    ) by {
        lemma_extends_fits(n.k, p.k, w, at);
    }
}

/// More known at the same points is right too.
proof fn lemma_ok_more(p: PointPremises, n: PointPremises)
    requires
        p.ok() && p.grows(n) && n.own@ == p.own@,
        extends(n.k, p.k) && known_in(n.k, worlds(n.when@)),
    ensures
        n.ok(),
{
    reveal(PointPremises::ok);
    lemma_owns_more(p.own@, p.k, n.k, p.rank as int, p.params as int);
}

/// Adds the number, once.
fn add_number(to: &mut Vec<usize>, n: usize) {
    let mut i: usize = 0;
    while i < to.len()
        decreases to@.len() - i,
    {
        if to[i] == n {
            return;
        }
        i += 1;
    }
    to.push(n);
}

/// Which facts were read says nothing of what is known.
proof fn lemma_other_done(p: PointPremises, n: PointPremises)
    requires
        p.ok(),
        n == (PointPremises { done: n.done, read: n.read, ..p }),
    ensures
        n.ok(),
{
    reveal(PointPremises::ok);
}

// ---------------------------------------------------------------- Rows of places and terms
impl PointPremises {
    /// The rows of the place `sig`.
    fn place_rows(&self, sig: &Vec<LinearData>) -> (r: Option<Vec<Inequality>>)
        requires
            self.ok(),
            places_known(sig@, self.rank as int, self.params as int),
        ensures
            r matches Some(ps) ==> rows_of_place(*self, ps@, sig@) && ps@.len() == sig@.len(),
    {
        proof {
            reveal(point_in);
            reveal(shows);
            reveal(rows_hold);
        }
        proof {
            assert(point_in(self.own@, self.k.us@.len() as int)) by {
                reveal(PointPremises::ok);
            }
        }
        let mut ps: Vec<Inequality> = Vec::new();
        while ps.len() < sig.len()
            invariant
                self.ok(),
                point_in(self.own@, self.k.us@.len() as int),
                ps@.len() <= sig@.len(),
                point_in(ps@, self.k.us@.len() as int),
                forall|w: World, at: spec_fn(int) -> int, d: int|
                    #![trigger fits(self.k, w, at), ps@[d]]
                    0 <= d < ps@.len() && fits(self.k, w, at) && (self.when@)(at_of(w))
                        ==> eval_linear(w.args, w.p, sig@[d].den()) == Some(ps@[d].value(at)),
            decreases sig@.len() - ps@.len(),
        {
            proof {
                reveal(point_in);
                reveal(shows);
                reveal(rows_hold);
            }
            let d = ps.len();
            let r = linear_row(&self.k, &sig[d], &self.own)?;
            let ghost before = ps@;
            ps.push(r);
            proof {
                assert forall|w: World, at: spec_fn(int) -> int, e: int|
                    #![trigger fits(self.k, w, at), ps@[e]]
                    0 <= e < ps@.len() && fits(self.k, w, at) && (self.when@)(
                        at_of(w),
                    ) implies eval_linear(w.args, w.p, sig@[e].den()) == Some(ps@[e].value(at)) by {
                    if e < before.len() {
                        assert(ps@[e] == before[e]);
                    } else {
                        lemma_own_point(*self, w, at);
                    }
                }
            }
        }
        proof {
            assert forall|w: World, at: spec_fn(int) -> int| #[trigger]
                fits(self.k, w, at) && (self.when@)(at_of(w)) implies point_of(ps@, at) == place_at(
                sig@,
                at_of(w),
            ).pt by {
                reveal(places);
                assert(point_of(ps@, at) =~= place_at(sig@, at_of(w)).pt) by {
                    assert forall|d: int| 0 <= d < sig@.len() implies point_of(ps@, at)[d]
                        == place_at(sig@, at_of(w)).pt[d] by {
                        assert(eval_linear(w.args, w.p, sig@[d].den()) == Some(ps@[d].value(at)));
                    }
                }
            }
        }
        Some(ps)
    }

    /// The row of a term whose words are all known.
    fn known_row(&self, a: &AffineData, sig: &Vec<LinearData>) -> (r: Option<Inequality>)
        requires
            self.ok(),
            places_known(sig@, self.rank as int, self.params as int),
        ensures
            r matches Some(s) ==> row_of_term(*self, s, *a, sig@),
    {
        proof {
            reveal(point_in);
            reveal(shows);
        }
        let ps = self.place_rows(sig)?;
        known_affine_row(&self.k, a, &ps, false)
    }

    /// The row of a term that has a value wherever the caller stands: its words become known.
    fn new_row(&mut self, a: &AffineData, sig: &Vec<LinearData>) -> (r: Option<Inequality>)
        requires
            old(self).ok(),
            places_known(sig@, old(self).rank as int, old(self).params as int),
            forall|x: At| #[trigger] (old(self).when@)(x) ==> term_at(*a, sig@, x) is Some,
        ensures
            final(self).ok() && old(self).grows(*final(self)) && extends(
                final(self).k,
                old(self).k,
            ),
            r matches Some(s) ==> row_of_term(*final(self), s, *a, sig@),
    {
        proof {
            reveal(point_in);
            reveal(shows);
            reveal(rows_hold);
        }
        let ps = self.place_rows(sig)?;
        let ghost hyp = worlds(self.when@);
        let ghost p = *self;
        proof {
            assert(known_in(self.k, hyp)) by {
                reveal(PointPremises::ok);
            }
        }
        let r = affine_row(&mut self.k, a, &ps, Ghost(hyp));
        proof {
            lemma_ok_more(p, *self);
            if r is Some {
                let s = r->Some_0;
                assert forall|w: World, at: spec_fn(int) -> int| #[trigger]
                    fits(self.k, w, at) && (self.when@)(at_of(w)) implies term_at(
                    *a,
                    sig@,
                    at_of(w),
                ) == Some(s.value(at)) by {
                    lemma_extends_fits(self.k, p.k, w, at);
                }
            }
        }
        r
    }

    /// `b - a + c`, for two rows.
    fn gap_row(a: &Inequality, b: &Inequality, c: i64) -> (r: Option<Inequality>)
        ensures
            r matches Some(s) ==> forall|at: spec_fn(int) -> int| #[trigger]
                s.value(at) == b.value(at) - a.value(at) + c,
            r matches Some(s) ==> forall|n: int|
                row_in(*a, n) && row_in(*b, n) ==> #[trigger] row_in(s, n),
    {
        let r = row_sum(b, a, -1)?;
        let constant = r.constant.checked_add(c as i128)?;
        let s = Inequality { terms: r.terms, constant };
        proof {
            reveal(row_in);
            assert forall|at: spec_fn(int) -> int| #[trigger]
                s.value(at) == b.value(at) - a.value(at) + c by {
                assert(r.value(at) == b.value(at) + (-1) * a.value(at));
            }
            assert forall|n: int| row_in(*a, n) && row_in(*b, n) implies #[trigger] row_in(
                s,
                n,
            ) by {
                assert(row_in(r, n));
            }
        }
        Some(s)
    }

    /// The row holds wherever the caller stands: it is known from now on.
    fn learn_row(&mut self, r: Inequality)
        requires
            old(self).ok(),
            row_in(r, old(self).k.us@.len() as int),
            forall|w: World, at: spec_fn(int) -> int| #[trigger]
                fits(old(self).k, w, at) && (old(self).when@)(at_of(w)) ==> r.value(at) >= 0,
        ensures
            final(self).ok() && old(self).grows(*final(self)) && extends(
                final(self).k,
                old(self).k,
            ),
    {
        proof {
            reveal(rows_hold);
        }
        let ghost hyp = worlds(self.when@);
        let ghost p = *self;
        proof {
            assert(known_in(self.k, hyp)) by {
                reveal(PointPremises::ok);
            }
        }
        self.k.learn(r, Ghost(hyp));
        let ghost q = *self;
        take_up(&mut self.k, Ghost(hyp));
        proof {
            lemma_extended(self.k, q.k, p.k);
            lemma_ok_more(p, *self);
        }
    }
}

/// More, and more again.
proof fn lemma_extended(n: Known, k: Known, j: Known)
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

// ---------------------------------------------------------------- What a caller adds
impl PointPremises {
    /// **A term that holds** wherever the caller stands: it is known from now on, and its words
    /// have values.
    pub fn hold(&mut self, a: &AffineData, sig: &Vec<LinearData>)
        requires
            old(self).ok(),
            places_known(sig@, old(self).rank as int, old(self).params as int),
            term_holds(*old(self), *a, sig@),
        ensures
            final(self).ok() && old(self).grows(*final(self)),
    {
        proof {
            reveal(shows);
            reveal(rows_hold);
        }
        proof {
            reveal(term_holds);
        }
        if let Some(r) = self.new_row(a, sig) {
            proof {
                assert forall|w: World, at: spec_fn(int) -> int| #[trigger]
                    fits(self.k, w, at) && (self.when@)(at_of(w)) implies r.value(at) >= 0 by {
                    assert(term_at(*a, sig@, at_of(w)) is Some);
                }
            }
            self.learn_row(r);
        }
    }

    /// The words of a term that has a value wherever the caller stands.
    pub fn has_value(&mut self, a: &AffineData, sig: &Vec<LinearData>)
        requires
            old(self).ok(),
            places_known(sig@, old(self).rank as int, old(self).params as int),
            forall|x: At| #[trigger] (old(self).when@)(x) ==> term_at(*a, sig@, x) is Some,
        ensures
            final(self).ok() && old(self).grows(*final(self)),
    {
        proof {
            reveal(shows);
        }
        let _ = self.new_row(a, sig);
    }

    /// The gap holds wherever the caller stands, and is known from now on.
    pub fn hold_gap(
        &mut self,
        a: (&AffineData, &Vec<LinearData>),
        b: (&AffineData, &Vec<LinearData>),
        c: i64,
    )
        requires
            old(self).ok(),
            places_known(a.1@, old(self).rank as int, old(self).params as int),
            places_known(b.1@, old(self).rank as int, old(self).params as int),
            gap_holds(*old(self), (*a.0, a.1@), (*b.0, b.1@), c as int),
        ensures
            final(self).ok() && old(self).grows(*final(self)),
    {
        proof {
            reveal(shows);
            reveal(rows_hold);
        }
        proof {
            reveal(gap_holds);
        }
        proof {
            assert forall|x: At| #[trigger] (self.when@)(x) implies term_at(*a.0, a.1@, x) is Some
                && term_at(*b.0, b.1@, x) is Some by {
                assert(gap_at((*a.0, a.1@), (*b.0, b.1@), c as int, x));
            }
        }
        let Some(x) = self.new_row(a.0, a.1) else {
            return;
        };
        let ghost p = *self;
        let Some(y) = self.new_row(b.0, b.1) else {
            return;
        };
        proof {
            lemma_term_row_more(p, *self, x, *a.0, a.1@);
        }
        if let Some(r) = Self::gap_row(&x, &y, c) {
            proof {
                assert forall|w: World, at: spec_fn(int) -> int| #[trigger]
                    fits(self.k, w, at) && (self.when@)(at_of(w)) implies r.value(at) >= 0 by {
                    assert(gap_at((*a.0, a.1@), (*b.0, b.1@), c as int, at_of(w)));
                }
            }
            self.learn_row(r);
        }
    }

    /// **An `AllHold` fact at a place**: what it says there is known from now on, where the place
    /// is seen to be one of its box and its guards to hold.
    pub fn add_fact(&mut self, a: &AssertData, sig: &Vec<LinearData>)
        requires
            old(self).ok(),
            places_known(sig@, old(self).rank as int, old(self).params as int),
            forall|x: At| #[trigger] (old(self).when@)(x) ==> fact_holds(x.m, x.args, a.den()),
        ensures
            final(self).ok() && old(self).grows(*final(self)),
    {
        proof {
            reveal(point_in);
        }
        if let Some(ps) = self.place_rows(sig) {
            let ghost p = *self;
            let _ = self.fact_at(a, &ps);
            let ghost q = *self;
            self.look_again();
            proof {
                lemma_grows(p, q, *self);
            }
        }
    }

    /// The same, at a place given by rows. Whether something was learned.
    fn fact_at(&mut self, a: &AssertData, ps: &Vec<Inequality>) -> (more: bool)
        requires
            old(self).ok(),
            point_in(ps@, old(self).k.us@.len() as int),
            forall|x: At| #[trigger] (old(self).when@)(x) ==> fact_holds(x.m, x.args, a.den()),
        ensures
            final(self).ok() && old(self).grows(*final(self)) && extends(
                final(self).k,
                old(self).k,
            ),
            final(self).own@ == old(self).own@,
    {
        proof {
            reveal(point_in);
        }
        let ghost hyp = worlds(self.when@);
        let ghost p = *self;
        proof {
            assert(known_in(self.k, hyp)) by {
                reveal(PointPremises::ok);
            }
            reveal(crate::overlap::facts::given);
            assert forall|w: World| #[trigger] hyp(w) implies fact_holds(w.m, w.args, a.den()) by {
                assert((self.when@)(at_of(w)));
            }
        }
        let more = use_all_hold(&mut self.k, a, ps, Ghost(hyp));
        proof {
            lemma_ok_more(p, *self);
        }
        more
    }

    /// Adds the facts that gave a row, by their numbers.
    pub fn tell_read(&self, to: &mut Vec<usize>) {
        let mut i: usize = 0;
        while i < self.read.len()
            decreases self.read@.len() - i,
        {
            add_number(to, self.read[i]);
            i += 1;
        }
    }

    /// The caller asks about the words of this term: the facts that load them are worth a place.
    pub fn want(&mut self, a: &AffineData, sig: &Vec<LinearData>)
        requires
            old(self).ok(),
            places_known(sig@, old(self).rank as int, old(self).params as int),
        ensures
            final(self).ok() && old(self).grows(*final(self)),
    {
        proof {
            reveal(point_in);
            reveal(shows);
        }
        let ghost p = *self;
        if let Some(ps) = self.place_rows(sig) {
            let mut i: usize = 0;
            while i < a.words.len()
                invariant
                    *self == (PointPremises { wanted: self.wanted, ..p }),
                    point_in(ps@, self.k.us@.len() as int),
                decreases a.words@.len() - i,
            {
                proof {
                    reveal(point_in);
                    reveal(shows);
                }
                let w = &a.words[i].1;
                if let Some(entry) = linear_row(&self.k, &w.index, &ps) {
                    let word = WordForm { buffer: w.buffer.0, kind: w.kind, entry };
                    if !among(&self.wanted, &word) {
                        self.wanted.push(word);
                    }
                }
                i += 1;
            }
        }
        proof {
            assert(self.k == p.k && self.own == p.own && p.grows(*self));
            assert(self.ok()) by {
                reveal(PointPremises::ok);
            }
        }
    }

    /// The caller goes to a part of the points: all that is known holds there still.
    pub fn narrow(&mut self, Ghost(to): Ghost<spec_fn(At) -> bool>)
        requires
            old(self).ok(),
            forall|x: At| #[trigger] to(x) ==> (old(self).when@)(x),
        ensures
            final(self).ok() && final(self).when@ == to,
            final(self).rank == old(self).rank && final(self).params == old(self).params,
    {
        let ghost p = *self;
        self.when = Ghost(to);
        proof {
            reveal(PointPremises::ok);
            lemma_known_in_part(self.k, worlds(p.when@), worlds(to));
        }
    }
}

/// What is known in all worlds is known in some of them.
proof fn lemma_known_in_part(k: Known, all: spec_fn(World) -> bool, part: spec_fn(World) -> bool)
    requires
        known_in(k, all),
        forall|w: World| #[trigger] part(w) ==> all(w),
    ensures
        known_in(k, part),
{
    reveal(rows_hold);
    reveal(known_in);
    assert forall|w: World| #[trigger] part(w) implies exists|at: spec_fn(int) -> int| #[trigger]
        fits(k, w, at) by {
        assert(all(w));
    }
}

// ---------------------------------------------------------------- What a caller asks
impl PointPremises {
    /// What is known holds nowhere: the search came to a row that is a number below 0. So it is in
    /// a case that the facts rule out.
    fn impossible(&self) -> (yes: bool)
        ensures
            yes ==> forall|w: World, at: spec_fn(int) -> int| !#[trigger] fits(self.k, w, at),
    {
        proof {
            reveal(rows_hold);
        }
        let Some(n) = self.k.hints.never else {
            return false;
        };
        if n >= self.k.rows.len() || !self.k.rows[n].terms.is_empty() || self.k.rows[n].constant
            >= 0 {
            return false;
        }
        proof {
            assert forall|w: World, at: spec_fn(int) -> int| !#[trigger] fits(self.k, w, at) by {
                if fits(self.k, w, at) {
                    assert(self.k.rows@[n as int].value(at) == self.k.rows@[n as int].constant);
                }
            }
        }
        true
    }

    /// The row is 0 or more wherever what is known holds: found by the overlap rule's search, or by
    /// the one of `find_factors`.
    fn follows(&self, r: &Inequality) -> (ok: bool)
        ensures
            ok ==> forall|w: World, at: spec_fn(int) -> int| #[trigger]
                fits(self.k, w, at) ==> r.value(at) >= 0,
    {
        proof {
            reveal(rows_hold);
        }
        if show(&self.k, r) {
            return true;
        }
        match find_factors(&self.k.rows, r, self.k.us.len()) {
            Some(by) => check_factors(&self.k.rows, r, &by, self.k.us.len()),
            None => false,
        }
    }

    /// The term has a value wherever the caller stands.
    pub fn surely_value(&self, a: &AffineData, sig: &Vec<LinearData>) -> (ok: bool)
        requires
            self.ok(),
            places_known(sig@, self.rank as int, self.params as int),
        ensures
            ok ==> forall|x: At| #[trigger] (self.when@)(x) ==> term_at(*a, sig@, x) is Some,
    {
        // What is known holds nowhere, as where a contract takes fewer pages than the pool has:
        // then all is so, words without a value included. Another check refuses such a plan, and
        // says why.
        if self.impossible() {
            proof {
                lemma_nowhere(*self);
            }
            return true;
        }
        proof {
            reveal(shows);
        }
        match self.known_row(a, sig) {
            Some(r) => {
                proof {
                    assert forall|x: At| #[trigger] (self.when@)(x) implies term_at(
                        *a,
                        sig@,
                        x,
                    ) is Some by {
                        let at = lemma_values(*self, x);
                    }
                }
                true
            },
            None => false,
        }
    }

    /// **`a` is at most `b + c`**, and both have values, wherever the caller stands.
    pub fn surely_gap(
        &self,
        a: (&AffineData, &Vec<LinearData>),
        b: (&AffineData, &Vec<LinearData>),
        c: i64,
    ) -> (ok: bool)
        requires
            self.ok(),
            places_known(a.1@, self.rank as int, self.params as int),
            places_known(b.1@, self.rank as int, self.params as int),
        ensures
            ok ==> gap_holds(*self, (*a.0, a.1@), (*b.0, b.1@), c as int),
    {
        if self.impossible() {
            proof {
                lemma_nowhere(*self);
                reveal(gap_holds);
            }
            return true;
        }
        proof {
            reveal(shows);
        }
        proof {
            reveal(gap_holds);
        }
        let (Some(x), Some(y)) = (self.known_row(a.0, a.1), self.known_row(b.0, b.1)) else {
            return false;
        };
        let Some(r) = Self::gap_row(&x, &y, c) else {
            return false;
        };
        let ok = self.follows(&r);
        proof {
            if ok {
                assert forall|z: At| #[trigger] (self.when@)(z) implies gap_at(
                    (*a.0, a.1@),
                    (*b.0, b.1@),
                    c as int,
                    z,
                ) by {
                    let at = lemma_values(*self, z);
                    assert(r.value(at) >= 0);
                }
            }
        }
        ok
    }
}

// ---------------------------------------------------------------- The facts
impl PointPremises {
    /// **The facts `pre`, wherever they speak of words that are known or wanted**, and name no
    /// other.
    pub fn take_facts(&mut self, pre: &Vec<AssertData>)
        requires
            old(self).ok(),
            forall|x: At| #[trigger]
                (old(self).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
        ensures
            final(self).ok() && old(self).grows(*final(self)),
            extends(final(self).k, old(self).k) && final(self).own@ == old(self).own@,
    {
        self.read_facts(pre, false, &mut PlacesKept::new());
    }

    /// The facts wherever they speak of a word that is known or wanted; `all`: also those that name
    /// a new one there.
    fn read_facts(&mut self, pre: &Vec<AssertData>, all: bool, kept: &mut PlacesKept)
        requires
            old(self).ok(),
            forall|x: At| #[trigger]
                (old(self).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
        ensures
            final(self).ok() && old(self).grows(*final(self)),
            extends(final(self).k, old(self).k) && final(self).own@ == old(self).own@,
    {
        proof {
            reveal(point_in);
        }
        let mut rounds: usize = 4;
        let mut more = true;
        while more && rounds > 0
            invariant
                self.ok() && old(self).grows(*self),
                extends(self.k, old(self).k) && self.own@ == old(self).own@,
                forall|x: At| #[trigger]
                    (self.when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
            decreases rounds,
        {
            proof {
                reveal(point_in);
            }
            more = false;
            rounds -= 1;
            let mut n: usize = 0;
            while n < pre.len()
                invariant
                    self.ok() && old(self).grows(*self),
                    extends(self.k, old(self).k) && self.own@ == old(self).own@,
                    forall|x: At| #[trigger]
                        (self.when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
                decreases pre@.len() - n,
            {
                proof {
                    reveal(point_in);
                }
                proof {
                    assert forall|x: At| #[trigger] (self.when@)(x) implies fact_holds(
                        x.m,
                        x.args,
                        pre@[n as int].den(),
                    ) by {
                        assert(asserts_den(pre@)[n as int] == pre@[n as int].den());
                    }
                }
                let places = kept.look(&self.k, &self.wanted, &self.own, n, &pre[n]);
                let mut i: usize = 0;
                while i < places.len()
                    invariant
                        n < pre@.len(),
                        self.ok() && old(self).grows(*self),
                        extends(self.k, old(self).k) && self.own@ == old(self).own@,
                        forall|x: At| #[trigger]
                            (self.when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
                        forall|x: At| #[trigger]
                            (self.when@)(x) ==> fact_holds(x.m, x.args, pre@[n as int].den()),
                    decreases places@.len() - i,
                {
                    proof {
                        reveal(point_in);
                    }
                    let place = &places[i];
                    if worth_asking(&self.k, &self.done, place) && check_point_in(
                        &place.rows,
                        self.k.us.len(),
                    ) && (all || names_no_new_word(&self.k, &self.wanted, &pre[n], &place.rows)) {
                        let ghost p = *self;
                        let learned = self.fact_at(&pre[n], &place.rows);
                        proof {
                            lemma_extended(self.k, p.k, old(self).k);
                        }
                        let seen = if learned {
                            more = true;
                            usize::MAX
                        } else {
                            self.k.rows.len()
                        };
                        let ghost l = *self;
                        self.done.push(copy_place(place, seen));
                        if learned {
                            add_number(&mut self.read, n);
                        }
                        proof {
                            lemma_other_done(l, *self);
                        }
                    }
                    i += 1;
                }
                n += 1;
            }
            let ghost hyp = worlds(self.when@);
            let ghost p = *self;
            proof {
                assert(known_in(self.k, hyp)) by {
                    reveal(PointPremises::ok);
                }
            }
            take_up(&mut self.k, Ghost(hyp));
            proof {
                lemma_ok_more(p, *self);
                lemma_extended(self.k, p.k, old(self).k);
            }
        }
    }
}

// ---------------------------------------------------------------- Two cases
/// The row is 0 or more for some values of the unknowns at the point.
spec fn case_at(k: Known, r: Inequality, x: At) -> bool {
    exists|at: spec_fn(int) -> int| #[trigger] fits(k, world_of(x), at) && r.value(at) >= 0
}

/// A row more, where it holds.
proof fn lemma_case(
    k: Known,
    n: Known,
    r: Inequality,
    when: spec_fn(At) -> bool,
    part: spec_fn(At) -> bool,
)
    requires
        known_in(k, worlds(when)),
        n.us@ == k.us@ && n.rows@ == k.rows@.push(r) && row_in(r, k.us@.len() as int),
        forall|x: At| #[trigger] part(x) <==> when(x) && case_at(k, r, x),
    ensures
        known_in(n, worlds(part)),
{
    reveal(rows_hold);
    reveal(known_in);
    reveal(known_wf);
    assert forall|i: int| 0 <= i < n.rows@.len() implies row_in(
        #[trigger] n.rows@[i],
        n.us@.len() as int,
    ) by {
        if i < k.rows@.len() {
            assert(n.rows@[i] == k.rows@[i]);
        }
    }
    assert forall|w: World| #[trigger] worlds(part)(w) implies exists|at: spec_fn(int) -> int|
     #[trigger]
        fits(n, w, at) by {
        let x = at_of(w);
        assert(part(x));
        assert(world_of(x) == w);
        let at = choose|at: spec_fn(int) -> int| #[trigger]
            fits(k, world_of(x), at) && r.value(at) >= 0;
        assert forall|i: int| 0 <= i < n.rows@.len() implies (#[trigger] n.rows@[i]).value(at)
            >= 0 by {
            if i < k.rows@.len() {
                assert(n.rows@[i] == k.rows@[i]);
            }
        }
        assert(fits(n, w, at));
    }
}

/// `-1 - r`: 0 or more exactly where `r` is below 0.
fn other_case(r: &Inequality) -> (s: Option<Inequality>)
    ensures
        s matches Some(s) ==> (forall|at: spec_fn(int) -> int| #[trigger]
            s.value(at) == -1 - r.value(at)) && forall|n: int|
            row_in(*r, n) ==> #[trigger] row_in(s, n),
{
    let least = Inequality { terms: Vec::new(), constant: -1 };
    let s = row_sum(&least, r, -1)?;
    proof {
        reveal(row_in);
        assert forall|at: spec_fn(int) -> int| #[trigger] s.value(at) == -1 - r.value(at) by {
            assert(least.value(at) == -1);
        }
        assert forall|n: int| row_in(*r, n) implies #[trigger] row_in(s, n) by {
            assert(row_in(least, n));
        }
    }
    Some(s)
}

/// Where the search stands, again.
fn copy_hints(h: &Hints) -> Hints {
    Hints { active: h.active.clone(), solved: h.solved.clone(), taken: h.taken, never: h.never }
}

impl PointPremises {
    /// In the case that the row holds, with the facts asked again: is `a` at most `b + c`? What is
    /// known afterwards is what was known before. `case`: the row, and whether the facts that name
    /// new words are asked too.
    fn gap_in_case(
        &mut self,
        pre: &Vec<AssertData>,
        a: (&AffineData, &Vec<LinearData>),
        b: (&AffineData, &Vec<LinearData>),
        c: i64,
        case: (Inequality, bool),
        kept: &mut PlacesKept,
    ) -> (ok: bool)
        requires
            old(self).ok(),
            row_in(case.0, old(self).k.us@.len() as int),
            forall|x: At| #[trigger]
                (old(self).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
            places_known(a.1@, old(self).rank as int, old(self).params as int),
            places_known(b.1@, old(self).rank as int, old(self).params as int),
        ensures
            final(self).ok() && old(self).grows(*final(self)),
            final(self).k.us@ == old(self).k.us@ && final(self).k.rows@ == old(self).k.rows@,
            ok ==> forall|x: At| #[trigger]
                (final(self).when@)(x) && case_at(old(self).k, case.0, x) ==> gap_at(
                    (*a.0, a.1@),
                    (*b.0, b.1@),
                    c as int,
                    x,
                ),
    {
        let (r, all) = case;
        proof {
            reveal(gap_holds);
        }
        let (us, rows) = (self.k.us.len(), self.k.rows.len());
        let (hints, done) = (copy_hints(&self.k.hints), self.done.len());
        let ghost p = *self;
        let ghost part = |x: At| (p.when@)(x) && case_at(p.k, r, x);
        self.k.rows.push(r);
        self.when = Ghost(part);
        proof {
            reveal(PointPremises::ok);
            lemma_case(p.k, self.k, r, p.when@, part);
        }
        let ghost q = *self;
        let ghost hyp = worlds(part);
        take_up(&mut self.k, Ghost(hyp));
        proof {
            lemma_ok_more(q, *self);
        }
        let ghost m = *self;
        self.read_facts(pre, false, kept);
        proof {
            assert(extends(q.k, p.k)) by {
                assert(p.k.us@ =~= q.k.us@.subrange(0, p.k.us@.len() as int));
                assert(p.k.rows@ =~= q.k.rows@.subrange(0, p.k.rows@.len() as int));
            }
            lemma_extended(m.k, q.k, p.k);
            lemma_extended(self.k, m.k, p.k);
        }
        let mut ok = self.surely_gap(a, b, c);
        if !ok && all {
            let ghost n = *self;
            self.read_facts(pre, true, kept);
            proof {
                lemma_extended(self.k, n.k, p.k);
            }
            ok = self.surely_gap(a, b, c);
        }
        proof {
            if ok {
                assert forall|x: At| #[trigger] (p.when@)(x) && case_at(p.k, r, x) implies gap_at(
                    (*a.0, a.1@),
                    (*b.0, b.1@),
                    c as int,
                    x,
                ) by {
                    assert(part(x));
                    assert((self.when@)(x));
                }
            }
        }
        self.undo(us, rows, (hints, done), Ghost(p));
        kept.take_back(us);
        ok
    }

    /// What was known of `p`, which had so many unknowns and rows, and where the search stood.
    fn undo(
        &mut self,
        us: usize,
        rows: usize,
        asked: (Hints, usize),
        Ghost(p): Ghost<PointPremises>,
    )
        requires
            p.ok(),
            old(self).rank == p.rank && old(self).params == p.params && old(self).own@ == p.own@,
            us == p.k.us@.len() && rows == p.k.rows@.len(),
            extends(old(self).k, p.k),
        ensures
            final(self).ok() && p.grows(*final(self)),
            final(self).k.us@ == p.k.us@ && final(self).k.rows@ == p.k.rows@,
    {
        self.k.us.truncate(us);
        self.k.rows.truncate(rows);
        self.k.hints = asked.0;
        self.done.truncate(asked.1);
        self.when = Ghost(p.when@);
        proof {
            assert(self.k.us@ =~= p.k.us@);
            assert(self.k.rows@ =~= p.k.rows@);
            reveal(PointPremises::ok);
            lemma_other_hints(self.k, p.k, worlds(p.when@));
        }
    }

    /// The gap holds in both cases of a guard of a fact that nothing decides. `all`: as in
    /// `gap_in_case`.
    fn gap_by_cases(
        &mut self,
        pre: &Vec<AssertData>,
        a: (&AffineData, &Vec<LinearData>),
        b: (&AffineData, &Vec<LinearData>),
        c: i64,
        all: bool,
        kept: &mut PlacesKept,
    ) -> (ok: bool)
        requires
            old(self).ok(),
            forall|x: At| #[trigger]
                (old(self).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
            places_known(a.1@, old(self).rank as int, old(self).params as int),
            places_known(b.1@, old(self).rank as int, old(self).params as int),
        ensures
            final(self).ok() && old(self).grows(*final(self)),
            ok ==> gap_holds(*final(self), (*a.0, a.1@), (*b.0, b.1@), c as int),
    {
        proof {
            reveal(gap_holds);
        }
        let open = open_guards(&self.k, &self.wanted, &self.own, pre);
        let mut i: usize = 0;
        while i < open.len()
            invariant
                self.ok() && old(self).grows(*self),
                forall|x: At| #[trigger]
                    (self.when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
                places_known(a.1@, self.rank as int, self.params as int),
                places_known(b.1@, self.rank as int, self.params as int),
            decreases open@.len() - i,
        {
            proof {
                reveal(gap_holds);
            }
            let r = &open[i];
            if check_row_in(r, self.k.us.len()) {
                if let Some(s) = other_case(r) {
                    let ghost p = *self;
                    let here = copy_row(r);
                    if self.gap_in_case(pre, a, b, c, (here, all), kept) {
                        let ghost q = *self;
                        if self.gap_in_case(pre, a, b, c, (s, all), kept) {
                            proof {
                                assert forall|x: At| #[trigger] (self.when@)(x) implies gap_at(
                                    (*a.0, a.1@),
                                    (*b.0, b.1@),
                                    c as int,
                                    x,
                                ) by {
                                    assert((p.when@)(x) && (q.when@)(x));
                                    let at = lemma_values(p, x);
                                    lemma_same_fits(p.k, q.k, world_of(x), at);
                                    if here.value(at) >= 0 {
                                        assert(case_at(p.k, here, x));
                                    } else {
                                        assert(s.value(at) >= 0);
                                        assert(case_at(q.k, s, x));
                                    }
                                }
                            }
                            return true;
                        }
                    }
                }
            }
            i += 1;
        }
        false
    }

    /// `surely_gap`, or the same in both cases of a guard of a fact that nothing decides.
    pub fn surely_gap_by_cases(
        &mut self,
        pre: &Vec<AssertData>,
        a: (&AffineData, &Vec<LinearData>),
        b: (&AffineData, &Vec<LinearData>),
        c: i64,
    ) -> (ok: bool)
        requires
            old(self).ok(),
            forall|x: At| #[trigger]
                (old(self).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
            places_known(a.1@, old(self).rank as int, old(self).params as int),
            places_known(b.1@, old(self).rank as int, old(self).params as int),
        ensures
            final(self).ok() && old(self).grows(*final(self)),
            ok ==> gap_holds(*final(self), (*a.0, a.1@), (*b.0, b.1@), c as int),
    {
        if self.surely_gap(a, b, c) {
            return true;
        }
        // Two cases of what is known cost less than the facts that name new words, and are mostly
        // enough.

        let ghost p = *self;
        let mut kept = PlacesKept::new();
        if self.gap_by_cases(pre, a, b, c, false, &mut kept) {
            return true;
        }
        let ghost n = *self;
        self.read_facts(pre, true, &mut kept);
        let ghost q = *self;
        proof {
            lemma_grows(p, n, q);
        }
        if self.surely_gap(a, b, c) {
            return true;
        }
        let ok = self.gap_by_cases(pre, a, b, c, true, &mut kept);
        proof {
            lemma_grows(p, q, *self);
        }
        ok
    }

    /// The search takes up the rows that it has not seen.
    fn look_again(&mut self)
        requires
            old(self).ok(),
        ensures
            final(self).ok() && old(self).grows(*final(self)),
    {
        let ghost hyp = worlds(self.when@);
        let ghost p = *self;
        proof {
            assert(known_in(self.k, hyp)) by {
                reveal(PointPremises::ok);
            }
        }
        take_up(&mut self.k, Ghost(hyp));
        proof {
            lemma_ok_more(p, *self);
        }
    }
}

/// Two lists with the same unknowns and rows fit alike.
proof fn lemma_same_fits(k: Known, n: Known, w: World, at: spec_fn(int) -> int)
    requires
        n.us@ == k.us@ && n.rows@ == k.rows@,
    ensures
        fits(k, w, at) == fits(n, w, at),
{
    reveal(rows_hold);
}

// ---------------------------------------------------------------- The beginning
impl PointPremises {
    /// The list of a caller who knows the plan's parameters: each lies in its range.
    pub fn begin(dims: usize, ps: &Vec<Ivl>, Ghost(when): Ghost<spec_fn(At) -> bool>) -> (r: Option<
        PointPremises,
    >)
        requires
            forall|x: At| #[trigger] when(x) ==> x.pt.len() == dims && params_in(x.args, ps@),
        ensures
            r matches Some(p) ==> p.ok() && p.when@ == when && p.rank == dims && p.params
                == ps@.len(),
    {
        proof {
            reveal(point_in);
        }
        proof {
            reveal(rows_hold);
        }
        let params = ps.len();
        if dims > 1000 || params > 1_000_000 {
            return None;
        }
        let ghost hyp = worlds(when);
        let mut k = Known::new(Ghost(hyp));
        let mut i: usize = 0;
        while i < params
            invariant
                i <= params && params == ps@.len(),
                k.us@.len() == i,
                known_in(k, hyp) && hyp == worlds(when),
                forall|x: At| #[trigger] when(x) ==> x.pt.len() == dims && params_in(x.args, ps@),
            decreases params - i,
        {
            proof {
                reveal(point_in);
            }
            proof {
                reveal(rows_hold);
            }
            know_param(&mut k, ps, i, Ghost(when));
            i += 1;
        }
        let mut own: Vec<Inequality> = Vec::new();
        while own.len() < dims
            invariant
                dims <= 1000 && params <= 1_000_000 && own@.len() <= dims,
                k.us@.len() == params + own@.len(),
                known_in(k, hyp) && hyp == worlds(when),
                forall|x: At| #[trigger] when(x) ==> x.pt.len() == dims && params_in(x.args, ps@),
                owns(own@, k.us@, own@.len() as int, params as int),
            decreases dims - own@.len(),
        {
            proof {
                reveal(point_in);
            }
            proof {
                reveal(rows_hold);
            }
            let d = own.len();
            let u = Unknown::Dim(0, d as u64);
            let ghost (k0, own0) = (k, own@);
            proof {
                assert forall|w: World, at: spec_fn(int) -> int|
                    hyp(w) && #[trigger] fits(k, w, at) implies exists|v: int| #[trigger]
                    stands_for(w, u, at, v) by {
                    assert(when(at_of(w)));
                    assert(stands_for(w, u, at, w.p[d as int]));
                }
            }
            k.meet_unknown(u, Ghost(hyp));
            let mut terms: Vec<(i128, usize)> = Vec::new();
            terms.push((1, params + d));
            let r = Inequality { terms, constant: 0 };
            own.push(r);
            proof {
                lemma_one_term(r, params + d);
                assert(is_unknown(r, params + d)) by {
                    reveal(is_unknown);
                }
                assert forall|e: int| 0 <= e < own@.len() implies #[trigger] owns_one(
                    own@,
                    k.us@,
                    params as int,
                    e,
                ) by {
                    reveal(owns_one);
                    if e < own0.len() {
                        assert(owns_one(own0, k0.us@, params as int, e));
                        assert(own@[e] == own0[e]);
                        assert(k.us@[params + e] == k0.us@[params + e]);
                    }
                }
                assert forall|e: int| 0 <= e < own@.len() implies row_in(
                    #[trigger] own@[e],
                    k.us@.len() as int,
                ) by {
                    if e < own0.len() {
                        assert(own@[e] == own0[e]);
                        lemma_row_in_more(own0[e], k0.us@.len() as int, k.us@.len() as int);
                    }
                }
            }
        }
        let ghost k1 = k;
        take_up(&mut k, Ghost(hyp));
        let p = PointPremises {
            rank: dims,
            params,
            k,
            own,
            wanted: Vec::new(),
            done: Vec::new(),
            read: Vec::new(),
            when: Ghost(when),
        };
        proof {
            lemma_owns_more(p.own@, k1, p.k, dims as int, params as int);
            reveal(PointPremises::ok);
            assert forall|x: At| #[trigger] when(x) implies stands(
                dims as int,
                params as int,
                x,
            ) by {
                lemma_params_ints(x.args, ps@);
                reveal(ints_in);
            }
        }
        Some(p)
    }
}

/// Parameter `i` becomes an unknown, with the two rows of its range.
fn know_param(k: &mut Known, ps: &Vec<Ivl>, i: usize, Ghost(when): Ghost<spec_fn(At) -> bool>)
    requires
        i < ps@.len() && old(k).us@.len() == i,
        known_in(*old(k), worlds(when)),
        forall|x: At| #[trigger] when(x) ==> params_in(x.args, ps@),
    ensures
        known_in(*final(k), worlds(when)) && final(k).us@.len() == i + 1,
{
    proof {
        reveal(rows_hold);
    }
    let ghost hyp = worlds(when);
    let (lo, hi) = ps[i];
    let u = Unknown::Param(i as u64);
    proof {
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*k, w, at) implies exists|v: int| #[trigger]
            stands_for(w, u, at, v) by {
            assert(when(at_of(w)));
            lemma_params_ints(w.args, ps@);
            assert(stands_for(w, u, at, w.args.ints[ParamId(i as nat)]));
        }
    }
    k.meet_unknown(u, Ghost(hyp));
    let mut a: Vec<(i128, usize)> = Vec::new();
    a.push((1, i));
    let mut b: Vec<(i128, usize)> = Vec::new();
    b.push((-1, i));
    let low = Inequality { terms: a, constant: 0 - lo as i128 };
    let high = Inequality { terms: b, constant: hi as i128 };
    let ghost m = *k;
    proof {
        lemma_param_rows(low, high, i as int, (lo, hi));
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(m, w, at) implies low.value(at) >= 0 && high.value(at)
            >= 0 by {
            assert(when(at_of(w)));
            reveal(mean);
            reveal(params_in);
            assert(stands_for(w, m.us@[i as int], at, at(i as int)));
            assert(within(w.args.ints[ParamId(i as nat)], ps@[i as int]));
        }
    }
    k.learn(low, Ghost(hyp));
    proof {
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*k, w, at) implies high.value(at) >= 0 by {
            lemma_extends_fits(*k, m, w, at);
        }
    }
    k.learn(high, Ghost(hyp));
}

/// A row of one unknown.
proof fn lemma_one_term(r: Inequality, x: int)
    requires
        r.terms@.len() == 1 && r.terms@[0].1 == x,
    ensures
        forall|at: spec_fn(int) -> int| #[trigger]
            r.value(at) == r.constant + r.terms@[0].0 * at(x),
        forall|n: int| x < n ==> #[trigger] row_in(r, n),
{
    reveal(row_in);
    reveal_with_fuel(terms_value, 2);
}

/// The two rows of a parameter's range.
proof fn lemma_param_rows(low: Inequality, high: Inequality, x: int, r: Ivl)
    requires
        low.terms@.len() == 1 && low.terms@[0] == (1i128, x as usize) && low.constant == -r.0,
        high.terms@.len() == 1 && high.terms@[0] == (-1i128, x as usize) && high.constant == r.1,
        0 <= x <= usize::MAX,
    ensures
        forall|at: spec_fn(int) -> int| #[trigger] low.value(at) == at(x) - r.0,
        forall|at: spec_fn(int) -> int| #[trigger] high.value(at) == r.1 - at(x),
        forall|n: int| x < n ==> #[trigger] row_in(low, n),
        forall|n: int| x < n ==> #[trigger] row_in(high, n),
{
    lemma_one_term(low, x);
    lemma_one_term(high, x);
}

} // verus!
