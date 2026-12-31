//! **When the points of a view are one to one with what is asked for**: the coordinates after the
//! element are found one after the other (`found_coordinates`), and each found point is one of the
//! view. The conditions (`finds_points`) are asked at every argument and in every memory where the
//! facts of the unit's first event hold; `lemma_finds_points` gives `PointsWanted::always` from
//! them.
//!
//! The conditions name no use of a coordinate. Those that a program has to show are of three
//! places:
//!
//! - *At a point of the view* (`says`, `loads`): each coordinate is what was found for it, the
//!   member is below the count, and the words that the cells load have values. So an element has
//!   one point, and a point is of an element that is asked for.
//! - *At an item* (`counts`), with its pinned coordinate if it has one: the count and the live
//!   terms have values, and the count is 0 or more.
//! - *At an element that is asked for* (`reaches`, `there`): there is a coordinate to be found each
//!   time, and at the end the box and all guards hold.
//!
//! **The pin.** The core finds the pinned coordinate of an item by the pin's own guards, among a
//! number of values. It is coordinate 3 of the view. So it is found first, from the item alone, by
//! those guards and no others (`pin_found`, `pin_there`).
use crate::found_coordinates::*;
#[cfg(verus_keep_ghost)]
use crate::paged_read::one_point;
#[cfg(verus_keep_ghost)]
use crate::unit_pick::lemma_affine_prefix;
use crate::wanted_points::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::coverage::lemma_linear_prefix;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::{lemma_affine_pinned, same_pinned};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_pinned_at;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements: the places
/// The parameters are in their ranges and the facts hold.
// verus-lint: allow(no-new-open-spec): two predicates
pub open spec fn given(ps: Seq<Ivl>, pre: Seq<AssertData>, x: At) -> bool {
    params_in(x.args, ps) && ints_hold(asserts_den(pre), x.m, x.args)
}

/// Coordinate `3 + k` is what `fs[k]` says, for the first `n`.
#[verifier::opaque]
pub open spec fn found_to(fs: Seq<FoundData>, n: int, x: At) -> bool {
    forall|k: int| 0 <= k < n ==> (#[trigger] fs[k]).says(3 + k, x)
}

/// The rule for what `w` asks for, by the coordinates `fs`.
pub ghost struct PointsRule {
    /// What is asked for.
    pub w: PointsWanted,
    /// How coordinates 3 and on are found.
    pub fs: Seq<FoundData>,
    /// The ranges of the parameters.
    pub ps: Seq<Ivl>,
    /// The facts.
    pub pre: Seq<AssertData>,
}

impl PointsRule {
    /// `x` is a point of the view.
    // verus-lint: allow(no-new-open-spec): two predicates
    pub open spec fn at_point(self, x: At) -> bool {
        given(self.ps, self.pre, x) && point_ok(x.m, x.args, self.w.view, x.pt)
    }

    /// `x` has as many coordinates as the view, and its first is an item.
    // verus-lint: allow(no-new-open-spec): the place that each condition speaks of
    pub open spec fn at_item(self, x: At) -> bool {
        &&& given(self.ps, self.pre, x) && x.pt.len() == self.w.view.rank && x.pt.len() >= 3
        &&& self.w.item(x.m, x.args, x.pt[0])
    }

    /// An item whose pinned coordinate is found, if there is one.
    // verus-lint: allow(no-new-open-spec): two predicates
    pub open spec fn at_pinned_item(self, x: At) -> bool {
        self.at_item(x) && (self.w.pin.get() is Some ==> self.fs[0].says(3, x))
    }

    /// The first `n` coordinates are found, and the point is of an element that is asked for: but
    /// for the pinned coordinate, which the count needs.
    // verus-lint: allow(no-new-open-spec): the place that each condition speaks of
    pub open spec fn at_stage(self, n: int, x: At) -> bool {
        &&& self.at_item(x) && found_to(self.fs, n, x)
        &&& n > 0 || self.w.pin.get() is None ==> self.w.element(
            x.m,
            x.args,
            x.pt[0],
            x.pt[1],
            x.pt[2],
        )
    }

    /// The point `[i, 0, 0, q]` of the pin, with `q` one of its values and its guards true.
    #[verifier::opaque]
    pub open spec fn at_pin(self, p: Pin, x: At) -> bool {
        &&& given(self.ps, self.pre, x) && x.pt.len() == 4 && self.w.item(x.m, x.args, x.pt[0])
        &&& x.pt[1] == 0 && x.pt[2] == 0 && 0 <= x.pt[3] < pin_count(x.args, p)
        &&& guards_hold(x.m, x.args, x.pt, p.guards)
    }

    // ------------------------------------------------------------ Statements: the conditions
    /// A term of the item reads the item alone, and the pinned coordinate if there is one.
    // verus-lint: allow(no-new-open-spec): one of two forms
    pub open spec fn item_term(self, a: Affine) -> bool {
        match self.w.pin.get() {
            None => affine_dims_below(a, 1),
            Some(_) => affine_pinned(a, 1),
        }
    }

    /// The view's box begins with the items and a member's elements, its first guards are the live
    /// terms, and these and the count are terms of the item.
    #[verifier::opaque]
    pub open spec fn shaped(self) -> bool {
        let (w, v) = (self.w, self.w.view);
        &&& v.rank == 3 + self.fs.len() && v.bounds.len() == v.rank
        &&& w.items.words.len() == 0 && linear_dims_below(w.items.linear, 0) && v.bounds[0]
            == w.items.linear && v.bounds[2] == lin_c(w.len)
        &&& w.live.len() <= v.guards.len() && forall|l: int|
            0 <= l < w.live.len() ==> v.guards[l] == (#[trigger] w.live[l]) && self.item_term(
                w.live[l],
            )
        &&& self.item_term(w.members)
        &&& w.pin.get() matches Some(p) ==> {
            &&& self.fs.len() >= 1 && linear_dims_below(p.count, 0)
            &&& forall|g: int| 0 <= g < p.guards.len() ==> affine_pinned(#[trigger] p.guards[g], 1)
        }
    }

    /// Each coordinate is found from those before it, and the lists of owners never fall.
    #[verifier::opaque]
    pub open spec fn ordered(self) -> bool {
        &&& forall|k: int| 0 <= k < self.fs.len() ==> (#[trigger] self.fs[k]).reads_below(3 + k)
        &&& forall|k: int, x: At|
            #![trigger self.fs[k], given(self.ps, self.pre, x)]
            0 <= k < self.fs.len() && given(self.ps, self.pre, x) ==> self.fs[k].grows(x.m, x.args)
    }

    /// At a value of the pin where its guards hold, it is what is found.
    #[verifier::opaque]
    pub open spec fn pin_found(self) -> bool {
        forall|p: Pin, x: At| #[trigger]
            self.at_pin(p, x) && self.w.pin.get() == Some(p) ==> self.fs[0].says(3, x)
    }

    /// What is found is a value of the pin where its guards hold.
    #[verifier::opaque]
    pub open spec fn pin_there(self) -> bool {
        self.w.pin.get() matches Some(p) ==> forall|x: At| #[trigger]
            self.at_pinned_item(x) ==> 0 <= x.pt[3] < pin_count(x.args, p) && guards_hold(
                x.m,
                x.args,
                x.pt,
                p.guards,
            )
    }

    /// At a point of the view each coordinate is what is found, and the member is below the count.
    #[verifier::opaque]
    pub open spec fn says(self) -> bool {
        forall|x: At| #[trigger]
            self.at_point(x) ==> found_to(self.fs, self.fs.len() as int, x) && (eval_affine(
                x.m,
                x.args,
                x.pt,
                self.w.members,
            ) matches Some(c) && x.pt[1] < c)
    }

    /// At an item the count is 0 or more and the live terms have values.
    #[verifier::opaque]
    pub open spec fn counts(self) -> bool {
        forall|x: At| #[trigger]
            self.at_pinned_item(x) ==> {
                &&& eval_affine(x.m, x.args, x.pt, self.w.members) matches Some(c) && c >= 0
                &&& forall|l: int|
                    0 <= l < self.w.live.len() ==> eval_affine(
                        x.m,
                        x.args,
                        x.pt,
                        #[trigger] self.w.live[l],
                    ) is Some
            }
    }

    /// Where the coordinates before it are found there is a next one.
    #[verifier::opaque]
    pub open spec fn reaches(self) -> bool {
        forall|n: int, x: At|
            0 <= n < self.fs.len() && #[trigger] self.at_stage(n, x) ==> self.fs[n].reaches(x)
    }

    /// Where all are found the point is one of the view.
    #[verifier::opaque]
    pub open spec fn there(self) -> bool {
        forall|x: At| #[trigger]
            self.at_stage(self.fs.len() as int, x) ==> point_ok(x.m, x.args, self.w.view, x.pt)
    }

    /// At a point of the view the words of the cells have values.
    #[verifier::opaque]
    pub open spec fn loads(self) -> bool {
        forall|x: At, l: int|
            #![trigger self.at_point(x), self.w.loads[l]]
            self.at_point(x) && 0 <= l < self.w.loads.len() ==> eval_affine(
                x.m,
                x.args,
                x.pt,
                self.w.loads[l],
            ) is Some
    }

    /// The conditions that give an item its pinned coordinate.
    // verus-lint: allow(no-new-open-spec): the conditions, each opaque
    pub open spec fn finds_pin(self) -> bool {
        &&& self.shaped() && self.ordered()
        &&& self.pin_found() && self.pin_there()
    }

    /// **The conditions together.**
    // verus-lint: allow(no-new-open-spec): the conditions, each opaque
    pub open spec fn finds_points(self) -> bool {
        &&& self.finds_pin()
        &&& self.says() && self.loads() && self.counts()
        &&& self.reaches() && self.there()
    }
}

// ---------------------------------------------------------------- Proofs: terms of an item
/// A term that reads coordinates 0 and 3 alone has one value at two points that agree there.
proof fn lemma_pinned_affine(m: Mem, args: Args, p: Point, q: Point, a: Affine)
    requires
        affine_pinned(a, 1),
        p.len() >= 4 && q.len() >= 4,
        p[0] == q[0] && p[3] == q[3],
    ensures
        eval_affine(m, args, p, a) == eval_affine(m, args, q, a),
{
    lemma_affine_pinned(m, args, p, q, a, 1);
}

/// What the shape says of a pin.
proof fn lemma_pin_shape(r: PointsRule, p: Pin)
    requires
        r.shaped() && r.ordered(),
        r.w.pin.get() == Some(p),
    ensures
        r.fs.len() >= 1 && r.w.view.rank >= 4 && r.fs[0].reads_below(3),
        forall|g: int| 0 <= g < p.guards.len() ==> affine_pinned(#[trigger] p.guards[g], 1),
{
    reveal(PointsRule::shaped);
    reveal(PointsRule::ordered);
    assert(r.fs[0].reads_below(3 + 0int));
}

/// The lists of the coordinates never fall where the facts hold.
proof fn lemma_grows_at(r: PointsRule, k: int, x: At)
    requires
        r.ordered() && 0 <= k < r.fs.len() && given(r.ps, r.pre, x),
    ensures
        r.fs[k].reads_below(3 + k) && r.fs[k].grows(x.m, x.args),
{
    reveal(PointsRule::ordered);
}

/// A value of a pin at which its guards hold is what is found.
proof fn lemma_pin_says(r: PointsRule, p: Pin, x: At)
    requires
        r.pin_found() && r.w.pin.get() == Some(p) && r.at_pin(p, x),
    ensures
        r.fs[0].says(3, x),
{
    reveal(PointsRule::pin_found);
}

/// Two values of a pin at which its guards hold for one item are one.
proof fn lemma_pin_once(r: PointsRule, p: Pin, a: At, b: At)
    requires
        r.finds_pin() && r.w.pin.get() == Some(p) && r.fs.len() >= 1,
        r.at_pin(p, a) && r.at_pin(p, b),
        a.pt.len() == 4 && b.pt.len() == 4 && given(r.ps, r.pre, a),
        a.m == b.m && a.args == b.args && a.pt[0] == b.pt[0] && a.pt[1] == b.pt[1] && a.pt[2]
            == b.pt[2],
    ensures
        a.pt[3] == b.pt[3],
{
    lemma_grows_at(r, 0, a);
    lemma_pin_says(r, p, a);
    lemma_pin_says(r, p, b);
    assert(forall|k: int| 0 <= k < 3 ==> a.pt[k] == #[trigger] b.pt[k]);
    lemma_found_once(r.fs[0], 3, a, b);
}

/// Guards that read coordinates 0 and 3 alone hold at one point as at another that agrees there.
proof fn lemma_guards_pinned(m: Mem, args: Args, a: Point, b: Point, gs: Seq<Affine>)
    requires
        guards_hold(m, args, a, gs),
        a.len() >= 4 && b.len() >= 4 && a[0] == b[0] && a[3] == b[3],
        forall|g: int| 0 <= g < gs.len() ==> affine_pinned(#[trigger] gs[g], 1),
    ensures
        guards_hold(m, args, b, gs),
{
    assert forall|g: int|
        #![trigger eval_affine(m, args, b, gs[g])]
        0 <= g < gs.len() implies match eval_affine(m, args, b, gs[g]) {
        Some(v) => v >= 0,
        None => false,
    } by {
        lemma_pinned_affine(m, args, b, a, gs[g]);
        assert(eval_affine(m, args, a, gs[g]) is Some);
    }
}

/// The pin's guards hold at the item's coordinate that is found.
proof fn lemma_pin_holds(r: PointsRule, p: Pin, x: At)
    requires
        r.finds_pin() && r.w.pin.get() == Some(p) && r.at_pinned_item(x) && x.pt.len() >= 4,
        forall|g: int| 0 <= g < p.guards.len() ==> affine_pinned(#[trigger] p.guards[g], 1),
    ensures
        r.at_pin(p, At { pt: pin_point(x.pt[0], 0, x.pt[3]), ..x }),
{
    let me = pin_point(x.pt[0], 0, x.pt[3]);
    assert(0 <= x.pt[3] < pin_count(x.args, p) && guards_hold(x.m, x.args, x.pt, p.guards)) by {
        reveal(PointsRule::pin_there);
    }
    lemma_guards_pinned(x.m, x.args, x.pt, me, p.guards);
    reveal(PointsRule::at_pin);
}

/// A value of the pin whose guards hold for an item is the item's coordinate that is found.
proof fn lemma_hit_is_found(r: PointsRule, p: Pin, x: At, z: int)
    requires
        r.finds_pin() && r.w.pin.get() == Some(p) && r.at_pinned_item(x) && x.pt.len() >= 4,
        r.fs.len() >= 1,
        r.at_pin(p, At { pt: pin_point(x.pt[0], 0, x.pt[3]), ..x }),
        0 <= z < pin_count(x.args, p) && pin_hit(x.m, x.args, p, x.pt[0], z),
    ensures
        z == x.pt[3],
{
    let a = At { pt: pin_point(x.pt[0], 0, z), ..x };
    assert(given(r.ps, r.pre, a));
    assert(r.at_pin(p, a)) by {
        reveal(PointsRule::at_pin);
    }
    lemma_pin_once(r, p, a, At { pt: pin_point(x.pt[0], 0, x.pt[3]), ..x });
}

/// The pinned coordinate of an item is the one that is found.
proof fn lemma_pin_is(r: PointsRule, p: Pin, x: At)
    requires
        r.finds_pin(),
        r.w.pin.get() == Some(p),
        r.at_pinned_item(x),
    ensures
        x.pt.len() >= 4,
        pinned_at(x.m, x.args, p, x.pt[0]) == Some(x.pt[3]),
{
    lemma_pin_shape(r, p);
    lemma_pin_holds(r, p, x);
    let (i, q) = (x.pt[0], x.pt[3]);
    assert forall|z: int|
        0 <= z < pin_count(x.args, p) && #[trigger] pin_hit(x.m, x.args, p, i, z) implies z
        == q by {
        lemma_hit_is_found(r, p, x, z);
    }
    assert(0 <= q < pin_count(x.args, p) && pin_hit(x.m, x.args, p, i, q)) by {
        reveal(PointsRule::at_pin);
    }
    lemma_pinned_at(x.m, x.args, p, i, q);
}

/// A term of the item has at the point the value that the core reads.
pub proof fn lemma_item_term(r: PointsRule, a: Affine, x: At)
    requires
        r.finds_pin(),
        r.item_term(a),
        r.at_pinned_item(x),
    ensures
        pin_eval(x.m, x.args, r.w.pin, seq![x.pt[0]], a) == eval_affine(x.m, x.args, x.pt, a),
{
    let q = seq![x.pt[0]];
    match r.w.pin.get() {
        None => {
            lemma_affine_prefix(x.m, x.args, q, x.pt, a, 1);
        },
        Some(p) => {
            lemma_pin_is(r, p, x);
            lemma_pinned_affine(x.m, x.args, pin_point(x.pt[0], 0, x.pt[3]), x.pt, a);
        },
    }
}

// ---------------------------------------------------------------- Proofs: the points
/// The first coordinate of a point is an item.
proof fn lemma_point_item(r: PointsRule, x: At)
    requires
        r.finds_points(),
        r.at_point(x),
    ensures
        r.at_pinned_item(x) && r.at_item(x),
        0 <= x.pt[1] && 0 <= x.pt[2] < r.w.len,
{
    reveal(found_to);
    reveal(PointsRule::shaped);
    reveal(PointsRule::says);
    let v = r.w.view;
    assert(eval_linear(x.args, x.pt, v.bounds[0]) is Some && eval_linear(
        x.args,
        x.pt,
        v.bounds[1],
    ) is Some && eval_linear(x.args, x.pt, v.bounds[2]) is Some);
    lemma_const_at(x.args, x.pt, r.w.len);
    lemma_linear_prefix(x.args, x.pt, Seq::empty(), r.w.items.linear, 0);
    reveal_with_fuel(sum_words, 1);
    assert(r.w.item(x.m, x.args, x.pt[0]));
    if r.w.pin.get() is Some {
        assert(r.fs[0].says(3, x));
    }
}

/// Every point is of an element that is asked for.
proof fn lemma_asked_for(r: PointsRule, x: At)
    requires
        r.finds_points(),
        r.at_point(x),
    ensures
        x.pt.len() >= 3 && r.w.element(x.m, x.args, x.pt[0], x.pt[1], x.pt[2]),
{
    reveal(PointsWanted::stores);
    lemma_point_item(r, x);
    reveal(PointsRule::shaped);
    reveal(PointsRule::says);
    lemma_item_term(r, r.w.members, x);
    assert forall|l: int| #![trigger r.w.live[l]] 0 <= l < r.w.live.len() implies (pin_eval(
        x.m,
        x.args,
        r.w.pin,
        seq![x.pt[0]],
        r.w.live[l],
    ) matches Some(v) && v >= 0) by {
        lemma_item_term(r, r.w.live[l], x);
        assert(r.w.view.guards[l] == r.w.live[l]);
        assert(eval_affine(x.m, x.args, x.pt, r.w.view.guards[l]) is Some);
    }
}

/// At a point of the view coordinate `3 + k` is what is found.
proof fn lemma_says_at(r: PointsRule, k: int, x: At)
    requires
        r.says() && 0 <= k < r.fs.len() && r.at_point(x),
    ensures
        r.fs[k].says(3 + k, x),
{
    reveal(found_to);
    reveal(PointsRule::says);
}

/// Two points of one element agree in the first `n` coordinates after it.
proof fn lemma_points_agree(r: PointsRule, x: At, y: At, n: int)
    requires
        r.finds_points(),
        r.at_point(x) && r.at_point(y),
        x.pt.len() == 3 + r.fs.len() && y.pt.len() == x.pt.len(),
        x.m == y.m && x.args == y.args && same_element(x.pt, y.pt),
        0 <= n <= r.fs.len(),
    ensures
        forall|k: int| 0 <= k < 3 + n ==> x.pt[k] == #[trigger] y.pt[k],
    decreases n,
{
    if n > 0 {
        lemma_points_agree(r, x, y, n - 1);
        lemma_grows_at(r, n - 1, x);
        lemma_says_at(r, n - 1, x);
        lemma_says_at(r, n - 1, y);
        lemma_found_once(r.fs[n - 1], 3 + (n - 1), x, y);
    }
}

/// Changing a coordinate keeps what was found of those before it.
proof fn lemma_found_kept(r: PointsRule, n: int, x: At, q: int)
    requires
        r.finds_points(),
        0 <= n < r.fs.len(),
        x.pt.len() == 3 + r.fs.len(),
        found_to(r.fs, n, x),
    ensures
        found_to(r.fs, n, At { pt: x.pt.update(3 + n, q), ..x }),
{
    reveal(found_to);
    reveal(PointsRule::ordered);
    let y = At { pt: x.pt.update(3 + n, q), ..x };
    assert forall|k: int| 0 <= k < n implies (#[trigger] r.fs[k]).says(3 + k, y) by {
        assert(r.fs[k].says(3 + k, x) && r.fs[k].reads_below(3 + k));
        lemma_says_kept(r.fs[k], 3 + k, x, y);
    }
}

/// Where the first coordinates are found there is a next one.
proof fn lemma_reaches_at(r: PointsRule, n: int, x: At)
    requires
        r.reaches() && 0 <= n < r.fs.len() && r.at_stage(n, x),
    ensures
        r.fs[n].reaches(x),
{
    reveal(PointsRule::reaches);
}

/// The view has a coordinate for each way that is given.
proof fn lemma_rank(r: PointsRule)
    requires
        r.shaped(),
    ensures
        r.w.view.rank == 3 + r.fs.len(),
{
    reveal(PointsRule::shaped);
}

/// From a point where the first `n` coordinates are found, one where the next is too.
proof fn lemma_next(r: PointsRule, n: int, x: At) -> (y: At)
    requires
        r.finds_points(),
        0 <= n < r.fs.len(),
        r.at_stage(n, x),
    ensures
        y.m == x.m && y.args == x.args && y.pt.len() == x.pt.len(),
        y.pt[0] == x.pt[0] && y.pt[1] == x.pt[1] && y.pt[2] == x.pt[2],
        r.at_item(y) && found_to(r.fs, n + 1, y),
{
    reveal(found_to);
    lemma_rank(r);
    lemma_reaches_at(r, n, x);
    lemma_grows_at(r, n, x);
    let q = lemma_found_there(r.fs[n], 3 + n, x);
    lemma_found_kept(r, n, x, q);
    let y = At { pt: x.pt.update(3 + n, q), ..x };
    assert(found_to(r.fs, n + 1, y)) by {
        assert forall|k: int| 0 <= k < n + 1 implies (#[trigger] r.fs[k]).says(3 + k, y) by {
            if k < n {
                assert(found_to(r.fs, n, y));
            }
        }
    }
    y
}

/// An element that is asked for has a point with the first `n` coordinates found.
proof fn lemma_stage_there(r: PointsRule, x: At, n: int) -> (y: At)
    requires
        r.finds_points(),
        r.at_item(x),
        r.w.element(x.m, x.args, x.pt[0], x.pt[1], x.pt[2]),
        0 <= n <= r.fs.len(),
    ensures
        y.m == x.m && y.args == x.args && y.pt.len() == x.pt.len(),
        y.pt[0] == x.pt[0] && y.pt[1] == x.pt[1] && y.pt[2] == x.pt[2],
        r.at_stage(n, y),
    decreases n,
{
    reveal(found_to);
    if n == 0 {
        x
    } else {
        let z = lemma_stage_there(r, x, n - 1);
        lemma_next(r, n - 1, z)
    }
}

/// An item with its pinned coordinate found.
pub proof fn lemma_pinned_item_there(r: PointsRule, x: At) -> (y: At)
    requires
        r.finds_points(),
        r.at_item(x),
    ensures
        y.m == x.m && y.args == x.args && y.pt.len() == x.pt.len() && y.pt[0] == x.pt[0],
        r.at_pinned_item(y),
{
    reveal(found_to);
    if r.w.pin.get() is Some {
        assert(r.fs.len() >= 1) by {
            reveal(PointsRule::shaped);
        }
        let y = lemma_next(r, 0, x);
        assert(r.fs[0].says(3int + 0, y));
        y
    } else {
        x
    }
}

/// A point of `dims` coordinates, 3 or more, that begins with `(i, j, e)`.
// verus-lint: allow(no-new-open-spec): one list
pub open spec fn begins(dims: nat, i: int, j: int, e: int) -> Point {
    seq![i, j, e] + Seq::new((dims - 3) as nat, |k: int| 0int)
}

/// Each element that is asked for has a point.
proof fn lemma_rule_reaches(r: PointsRule, m: Mem, args: Args)
    requires
        r.finds_points(),
        params_in(args, r.ps) && ints_hold(asserts_den(r.pre), m, args),
    ensures
        r.w.reached(m, args),
{
    let w = r.w;
    assert(w.view.rank >= 3) by {
        reveal(PointsRule::shaped);
    }
    reveal(PointsWanted::reached);
    assert forall|i: int, j: int, e: int| w.element(m, args, i, j, e) implies #[trigger] has_point(
        m,
        args,
        w.view,
        i,
        j,
        e,
    ) by {
        let x = At { m, args, pt: begins(w.view.rank, i, j, e) };
        let y = lemma_stage_there(r, x, r.fs.len() as int);
        reveal(PointsRule::there);
        assert(at_ije(m, args, w.view, i, j, e, y.pt));
    }
}

/// No element has two points.
proof fn lemma_rule_single(r: PointsRule, m: Mem, args: Args)
    requires
        r.finds_points(),
        params_in(args, r.ps) && ints_hold(asserts_den(r.pre), m, args),
    ensures
        one_point(m, args, r.w.view),
{
    let w = r.w;
    reveal(one_point);
    assert forall|p: Point, q: Point|
        #![trigger point_ok(m, args, w.view, p), point_ok(m, args, w.view, q)]
        point_ok(m, args, w.view, p) && point_ok(m, args, w.view, q) && same_element(p, q) implies p
        == q by {
        let (x, y) = (At { m, args, pt: p }, At { m, args, pt: q });
        assert(r.at_point(x) && r.at_point(y));
        lemma_rank(r);
        lemma_points_agree(r, x, y, r.fs.len() as int);
        assert(p =~= q);
    }
}

/// Each point is of an element that is asked for.
proof fn lemma_rule_asked(r: PointsRule, m: Mem, args: Args)
    requires
        r.finds_points(),
        params_in(args, r.ps) && ints_hold(asserts_den(r.pre), m, args),
    ensures
        r.w.asked_for(m, args),
{
    let w = r.w;
    reveal(PointsWanted::asked_for);
    assert forall|pt: Point| #[trigger] point_ok(m, args, w.view, pt) implies pt.len() >= 3
        && w.element(m, args, pt[0], pt[1], pt[2]) by {
        lemma_asked_for(r, At { m, args, pt });
    }
}

/// Each word that a point loads has a value.
proof fn lemma_rule_loaded(r: PointsRule, m: Mem, args: Args)
    requires
        r.finds_points(),
        params_in(args, r.ps) && ints_hold(asserts_den(r.pre), m, args),
    ensures
        r.w.loaded(m, args),
{
    let w = r.w;
    reveal(PointsWanted::loaded);
    assert forall|pt: Point, l: int|
        #![trigger point_ok(m, args, w.view, pt), w.loads[l]]
        point_ok(m, args, w.view, pt) && 0 <= l < w.loads.len() implies eval_affine(
        m,
        args,
        pt,
        w.loads[l],
    ) is Some by {
        assert(r.at_point(At { m, args, pt }));
        reveal(PointsRule::loads);
    }
}

/// Each count and each live term has a value.
proof fn lemma_rule_known(r: PointsRule, m: Mem, args: Args)
    requires
        r.finds_points(),
        params_in(args, r.ps) && ints_hold(asserts_den(r.pre), m, args),
    ensures
        r.w.known(m, args),
{
    let w = r.w;
    assert(w.view.rank >= 3) by {
        reveal(PointsRule::shaped);
    }
    reveal(PointsWanted::known);
    assert forall|i: int| #[trigger] w.item(m, args, i) implies {
        &&& w.count(m, args, i) matches Some(c) && c >= 0
        &&& forall|l: int|
            0 <= l < w.live.len() ==> pin_eval(
                m,
                args,
                w.pin,
                seq![i],
                #[trigger] w.live[l],
            ) is Some
    } by {
        let y = lemma_pinned_item_there(r, At { m, args, pt: begins(w.view.rank, i, 0, 0) });
        reveal(PointsRule::counts);
        reveal(PointsRule::shaped);
        lemma_item_term(r, w.members, y);
        assert forall|l: int| 0 <= l < w.live.len() implies pin_eval(
            m,
            args,
            w.pin,
            seq![i],
            #[trigger] w.live[l],
        ) is Some by {
            lemma_item_term(r, w.live[l], y);
        }
    }
}

/// **The conditions give the statement**: the points of the view and what is asked for are one to
/// one, wherever the facts hold.
pub proof fn lemma_finds_points(r: PointsRule)
    requires
        r.finds_points(),
    ensures
        r.w.always(r.ps, r.pre),
{
    assert forall|m: Mem, args: Args| #[trigger]
        params_in(args, r.ps) && #[trigger] ints_hold(
            asserts_den(r.pre),
            m,
            args,
        ) implies r.w.exact(m, args) by {
        lemma_rule_reaches(r, m, args);
        lemma_rule_single(r, m, args);
        lemma_rule_asked(r, m, args);
        lemma_rule_loaded(r, m, args);
        lemma_rule_known(r, m, args);
    }
    reveal(PointsWanted::always);
}

} // verus!
