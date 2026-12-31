//! **Questions about points that were asked before** (`PointsKept`). The units of a start ask the
//! same question many times: once for each layer and each plan, with nothing changed but which
//! bytes the cells of the view are. So an answer is kept with its question, and a question that is
//! the same, term by term, has the same answer.
//!
//! **What the question is** (`asks_within`): the box and the guards of the view, the items, the
//! members, the live terms, the pin, the length of a member and the words that the cells load, with
//! the ranges of the parameters and the facts. `PointsWanted::always` reads nothing else:
//! `point_ok` looks at the box and the guards, and no clause at a cell, a write unit, a lane or a
//! codec. That a cell has an address is `evaluates`' to say, and is asked for each view.
//!
//! **What is kept is right** (`KeptQuestion::right`): a yes is kept only after the copy was
//! compared with the question that was answered, so nothing hangs on how it is copied. Which kept
//! questions are compared is by a number made of the question (`mark_of`); a wrong number costs a
//! comparison and no more. A no is kept too, for the very same question: it says that the program
//! did not find the points, not that there are none.
//!
//! **A yes says more than was asked** (`lemma_more_given`): what follows from some facts, for some
//! ranges of the parameters, follows from more facts and for narrower ranges. Each contract states
//! the facts of all its tables and a port needs a few of them, so most questions of a start differ
//! in facts that no answer needs. So when a view comes back with other facts or ranges, it is asked
//! with the facts alone that the last yes used and that are here too, and for the ranges of both.
//! That answer is kept, and it answers for every question about the view whose facts have those
//! among them and whose ranges lie inside. Which facts were used is a hint: an answer to those
//! facts alone is what is kept. So it is with the length of a member: the points of a value of 448
//! elements are found as those of one of 128, and the answer for the longer one is one for the
//! shorter (`box_within`).
//!
//! **Three things are asked of it** (`AskedOf`), and each has its own answer: whether the points
//! are found, whether the port reads its last members (`last_always`, of the index of a name), and
//! whether the first event's facts load the words of the pin (`pin_loaded`). The last members are
//! read off the coordinates that the points are found by, so a new question of a port is one search
//! for both (`ask_port`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a pattern's fields out"
)]
use crate::find_points::*;
#[cfg(verus_keep_ghost)]
use crate::key_forms::from_token_word;
#[cfg(verus_keep_ghost)]
use crate::paged_read::one_point;
#[cfg(verus_keep_ghost)]
use crate::port_points::last_always;
use crate::pin_loads::*;
use crate::point_terms::number;
use crate::wanted_points::*;
#[cfg(verus_keep_ghost)]
use crate::window_read::last_members;
use coral_plan_analysis::int_pass::int_fact_eq;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::check_is_constant_linear;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::At;
use coral_plan_ir::terms::{
    affine_eq, affines_eq, linear_eq, linears_eq, mark_affine, mark_linear, mix,
};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// How many lists the kept questions are spread over.
const LISTS: usize = 4096;

// ---------------------------------------------------------------- Statements
/// The box `c` of members of `l` elements is the box `b` of members of `n`, or a part of it: only
/// the bound of the element is another number, and not a greater one.
#[verifier::opaque]
spec fn box_within(b: Seq<Linear>, n: int, c: Seq<Linear>, l: int) -> bool {
    ||| b == c && n == l
    ||| {
        &&& b.len() == c.len() && b.len() > 2 && b[2] == lin_c(n) && c[2] == lin_c(l) && l <= n
        &&& forall|i: int| 0 <= i < c.len() && i != 2 ==> b[i] == #[trigger] c[i]
    }
}

/// What `w` asks, `v` asks too: all that `PointsWanted::always` reads is equal, but for a member
/// that may be longer in `v`. Their views may have other cells.
spec fn asks_within(v: PointsWanted, w: PointsWanted) -> bool {
    &&& v.view.rank == w.view.rank && v.view.guards == w.view.guards
    &&& box_within(v.view.bounds, v.len, w.view.bounds, w.len)
    &&& v.items == w.items && v.members == w.members && v.live == w.live
    &&& v.pin == w.pin && v.loads == w.loads
}

/// What is asked of a view and its count.
ghost enum AskedOf {
    /// The points are one to one with the elements.
    Points,
    /// The points are, and the last members are read, by every name with this index.
    Last(Affine),
    /// The facts load the words of the pin.
    Pin,
}

/// What a yes says.
#[verifier::opaque]
spec fn answered(ps: Seq<Ivl>, pre: Seq<AssertData>, w: PointsWanted, of: AskedOf) -> bool {
    match of {
        AskedOf::Points => w.always(ps, pre),
        AskedOf::Last(a) => w.always(ps, pre) && forall|q: Port, t: TargetName|
            same_port(w, q) && t.index == a ==> #[trigger] last_always(ps, pre, w, q, t),
        AskedOf::Pin => forall|items: LinearData, p: PinData|
            items.den() == w.items.linear && pinned(p.den()) == w.pin ==> #[trigger] pin_loaded(
                ps,
                pre,
                items,
                p,
            ),
    }
}

/// `AskedOf`, as data.
enum AskedRef<'a> {
    Points,
    Last(&'a AffineData),
    Pin,
}

impl AskedRef<'_> {
    spec fn den(self) -> AskedOf {
        match self {
            AskedRef::Points => AskedOf::Points,
            AskedRef::Last(a) => AskedOf::Last(a.den()),
            AskedRef::Pin => AskedOf::Pin,
        }
    }
}

/// `AskedOf`, kept.
enum AskedKept {
    Points,
    Last(AffineData),
    Pin,
}

impl AskedKept {
    spec fn den(self) -> AskedOf {
        match self {
            AskedKept::Points => AskedOf::Points,
            AskedKept::Last(a) => AskedOf::Last(a.den()),
            AskedKept::Pin => AskedOf::Pin,
        }
    }

    fn of(a: &AskedRef<'_>) -> (r: AskedKept) {
        match a {
            AskedRef::Points => AskedKept::Points,
            AskedRef::Last(a) => AskedKept::Last((*a).clone()),
            AskedRef::Pin => AskedKept::Pin,
        }
    }

    fn is(&self, a: &AskedRef<'_>) -> (r: bool)
        ensures
            r ==> self.den() == a.den(),
    {
        match (self, a) {
            (AskedKept::Points, AskedRef::Points) => true,
            (AskedKept::Last(a), AskedRef::Last(b)) => affine_eq(a, b),
            (AskedKept::Pin, AskedRef::Pin) => true,
            _ => false,
        }
    }
}

// ---------------------------------------------------------------- Proofs
/// The points of the shorter members are those of the longer ones that lie below their length.
proof fn lemma_point_within(v: PointsWanted, w: PointsWanted, m: Mem, args: Args, pt: Point)
    requires
        asks_within(v, w),
    ensures
        point_ok(m, args, w.view, pt) ==> point_ok(m, args, v.view, pt) && (v.len == w.len || (
        pt.len() > 2 && pt[2] < w.len)),
        point_ok(m, args, v.view, pt) && pt.len() > 2 && pt[2] < w.len ==> point_ok(
            m,
            args,
            w.view,
            pt,
        ),
        w.len <= v.len,
{
    reveal(box_within);
    let (b, c) = (v.view.bounds, w.view.bounds);
    if b != c || v.len != w.len {
        lemma_const_at(args, pt, v.len);
        lemma_const_at(args, pt, w.len);
        if in_box(args, pt, w.view.rank, c) {
            assert(eval_linear(args, pt, c[2]) == Some(w.len));
            assert forall|k: int|
                #![trigger eval_linear(args, pt, b[k])]
                0 <= k < v.view.rank implies match eval_linear(args, pt, b[k]) {
                Some(n) => 0 <= pt[k] < n,
                None => false,
            } by {
                assert(k != 2 ==> b[k] == c[k]);
                assert(eval_linear(args, pt, c[k]) is Some);
            }
        }
        if in_box(args, pt, v.view.rank, b) && pt.len() > 2 && pt[2] < w.len {
            assert(eval_linear(args, pt, b[2]) == Some(v.len));
            assert forall|k: int|
                #![trigger eval_linear(args, pt, c[k])]
                0 <= k < w.view.rank implies match eval_linear(args, pt, c[k]) {
                Some(n) => 0 <= pt[k] < n,
                None => false,
            } by {
                assert(k != 2 ==> b[k] == c[k]);
                assert(eval_linear(args, pt, b[k]) is Some);
            }
        }
    }
}

/// The items, their counts and which of them store are the same for both.
proof fn lemma_items_within(v: PointsWanted, w: PointsWanted, m: Mem, args: Args, i: int)
    requires
        asks_within(v, w),
    ensures
        w.item(m, args, i) == v.item(m, args, i),
        w.count(m, args, i) == v.count(m, args, i),
        w.stores(m, args, i) == v.stores(m, args, i),
{
    reveal(PointsWanted::stores);
    if v.stores(m, args, i) {
        assert(w.stores(m, args, i));
    }
}

proof fn lemma_reached_within(v: PointsWanted, w: PointsWanted, m: Mem, args: Args)
    requires
        asks_within(v, w),
        v.reached(m, args),
    ensures
        w.reached(m, args),
{
    reveal(PointsWanted::reached);
    assert forall|i: int, j: int, e: int| w.element(m, args, i, j, e) implies #[trigger] has_point(
        m,
        args,
        w.view,
        i,
        j,
        e,
    ) by {
        lemma_items_within(v, w, m, args, i);
        lemma_point_within(v, w, m, args, Seq::empty());
        assert(v.element(m, args, i, j, e));
        assert(has_point(m, args, v.view, i, j, e));
        let pt = choose|pt: Point| #[trigger] at_ije(m, args, v.view, i, j, e, pt);
        lemma_point_within(v, w, m, args, pt);
        assert(at_ije(m, args, w.view, i, j, e, pt));
    }
}

proof fn lemma_one_point_within(v: PointsWanted, w: PointsWanted, m: Mem, args: Args)
    requires
        asks_within(v, w),
        one_point(m, args, v.view),
    ensures
        one_point(m, args, w.view),
{
    reveal(one_point);
    assert forall|x: Point, y: Point|
        #![trigger point_ok(m, args, w.view, x), point_ok(m, args, w.view, y)]
        point_ok(m, args, w.view, x) && point_ok(m, args, w.view, y) && same_element(x, y) implies x
        == y by {
        lemma_point_within(v, w, m, args, x);
        lemma_point_within(v, w, m, args, y);
    }
}

proof fn lemma_asked_for_within(v: PointsWanted, w: PointsWanted, m: Mem, args: Args)
    requires
        asks_within(v, w),
        v.asked_for(m, args),
    ensures
        w.asked_for(m, args),
{
    reveal(PointsWanted::asked_for);
    assert forall|pt: Point| #[trigger] point_ok(m, args, w.view, pt) implies pt.len() >= 3
        && w.element(m, args, pt[0], pt[1], pt[2]) by {
        lemma_point_within(v, w, m, args, pt);
        assert(point_ok(m, args, v.view, pt));
        lemma_items_within(v, w, m, args, pt[0]);
        assert(v.element(m, args, pt[0], pt[1], pt[2]));
    }
}

proof fn lemma_known_within(v: PointsWanted, w: PointsWanted, m: Mem, args: Args)
    requires
        asks_within(v, w),
        v.known(m, args) && v.loaded(m, args),
    ensures
        w.known(m, args) && w.loaded(m, args),
{
    assert(w.known(m, args)) by {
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
            lemma_items_within(v, w, m, args, i);
            assert(v.item(m, args, i));
            assert forall|l: int| 0 <= l < w.live.len() implies pin_eval(
                m,
                args,
                w.pin,
                seq![i],
                #[trigger] w.live[l],
            ) is Some by {
                assert(v.live[l] == w.live[l]);
            }
        }
    }
    assert(w.loaded(m, args)) by {
        reveal(PointsWanted::loaded);
        assert forall|pt: Point, l: int|
            #![trigger point_ok(m, args, w.view, pt), w.loads[l]]
            point_ok(m, args, w.view, pt) && 0 <= l < w.loads.len() implies eval_affine(
            m,
            args,
            pt,
            w.loads[l],
        ) is Some by {
            lemma_point_within(v, w, m, args, pt);
            assert(point_ok(m, args, v.view, pt) && v.loads[l] == w.loads[l]);
        }
    }
}

/// Where the points of the longer members are one to one with what is asked for, those of the
/// shorter ones are, whatever else the views have.
proof fn lemma_exact_within(v: PointsWanted, w: PointsWanted, m: Mem, args: Args)
    requires
        asks_within(v, w),
        v.exact(m, args),
    ensures
        w.exact(m, args),
{
    lemma_reached_within(v, w, m, args);
    lemma_one_point_within(v, w, m, args);
    lemma_asked_for_within(v, w, m, args);
    lemma_known_within(v, w, m, args);
}

/// A box is within itself.
proof fn lemma_box_same(b: Seq<Linear>, n: int)
    ensures
        box_within(b, n, b, n),
{
    reveal(box_within);
}

/// The ranges `ps` lie inside the ranges `wide`, which may name fewer parameters.
spec fn ranges_inside(ps: Seq<Ivl>, wide: Seq<Ivl>) -> bool {
    wide.len() <= ps.len() && forall|i: int|
        0 <= i < wide.len() ==> (#[trigger] wide[i]).0 <= ps[i].0 && ps[i].1 <= wide[i].1
}

/// Each of the facts `few` is one of `pre`.
spec fn facts_among(few: Seq<AssertData>, pre: Seq<AssertData>) -> bool {
    forall|i: int|
        0 <= i < asserts_den(few).len() ==> asserts_den(pre).contains(
            #[trigger] asserts_den(few)[i],
        )
}

/// A question with more facts and narrower ranges.
spec fn more_given(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    wide: Seq<Ivl>,
    few: Seq<AssertData>,
) -> bool {
    ranges_inside(ps, wide) && facts_among(few, pre)
}

/// Parameters that lie in the narrower ranges lie in the wider ones.
proof fn lemma_wider_ranges(ps: Seq<Ivl>, wide: Seq<Ivl>, args: Args)
    requires
        ranges_inside(ps, wide),
        params_in(args, ps),
    ensures
        params_in(args, wide),
{
    reveal(params_in);
    // Two facts, one trigger each: the goal's first clause does not mention `wide[p]`.
    assert forall|p: int| 0 <= p < wide.len() implies #[trigger] args.ints.contains_key(
        ParamId(p as nat),
    ) by {
        assert(within(args.ints[ParamId(p as nat)], ps[p]));
    }
    assert forall|p: int| 0 <= p < wide.len() implies args.ints.contains_key(ParamId(p as nat))
        && within(args.ints[ParamId(p as nat)], #[trigger] wide[p]) by {
        assert(within(args.ints[ParamId(p as nat)], ps[p]));
    }
}

/// What the narrower question lets happen, the wider one does too.
proof fn lemma_given_too(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    wide: Seq<Ivl>,
    few: Seq<AssertData>,
    m: Mem,
    args: Args,
)
    requires
        more_given(ps, pre, wide, few),
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args),
    ensures
        params_in(args, wide) && ints_hold(asserts_den(few), m, args),
{
    lemma_wider_ranges(ps, wide, args);
    let (f, g) = (asserts_den(few), asserts_den(pre));
    assert forall|k: int| 0 <= k < f.len() implies !(f[k] is Stores) && holds(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] f[k],
        IMap::empty(),
    ) by {
        assert(g.contains(f[k]));
        let l = choose|l: int| 0 <= l < g.len() && g[l] == f[k];
        assert(g[l] == f[k]);
    }
}

/// The points are found with more facts and narrower ranges, too.
proof fn lemma_always_of_more(
    from: (Seq<Ivl>, Seq<AssertData>, PointsWanted),
    to: (Seq<Ivl>, Seq<AssertData>, PointsWanted),
)
    requires
        more_given(to.0, to.1, from.0, from.1),
        asks_within(from.2, to.2),
        from.2.always(from.0, from.1),
    ensures
        to.2.always(to.0, to.1),
{
    let ((wide, few, v), (ps, pre, w)) = (from, to);
    reveal(PointsWanted::always);
    assert forall|m: Mem, args: Args| #[trigger]
        params_in(args, ps) && #[trigger] ints_hold(asserts_den(pre), m, args) implies w.exact(
        m,
        args,
    ) by {
        lemma_given_too(ps, pre, wide, few, m, args);
        lemma_exact_within(v, w, m, args);
    }
}

/// **A yes holds with more facts and narrower ranges**, and for every question that asks the same
/// of its view.
proof fn lemma_more_given(
    from: (Seq<Ivl>, Seq<AssertData>, PointsWanted),
    to: (Seq<Ivl>, Seq<AssertData>, PointsWanted),
    of: AskedOf,
)
    requires
        more_given(to.0, to.1, from.0, from.1),
        asks_within(from.2, to.2),
        answered(from.0, from.1, from.2, of),
    ensures
        answered(to.0, to.1, to.2, of),
{
    reveal(answered);
    let ((wide, few, v), (ps, pre, w)) = (from, to);
    match of {
        AskedOf::Points => {
            lemma_always_of_more(from, to);
        },
        AskedOf::Last(a) => {
            lemma_always_of_more(from, to);
            assert forall|q: Port, t: TargetName|
                same_port(w, q) && t.index == a implies #[trigger] last_always(
                ps,
                pre,
                w,
                q,
                t,
            ) by {
                let u = Port { view: v.view, ..q };
                assert(same_port(v, u));
                assert(last_always(wide, few, v, u, t));
                reveal(last_always);
                assert forall|m: Mem, args: Args, i: int|
                    #![trigger w.item(m, args, i), params_in(args, ps), ints_hold(asserts_den(pre), m, args)]
                    params_in(args, ps) && ints_hold(asserts_den(pre), m, args) && w.item(
                        m,
                        args,
                        i,
                    ) implies last_members(m, args, q, t, i) by {
                    lemma_given_too(ps, pre, wide, few, m, args);
                    assert(v.item(m, args, i));
                    assert(last_members(m, args, u, t, i));
                    assert(w.view.bounds.len() == v.view.bounds.len() && (w.view.bounds.len() >= 2
                        ==> v.view.bounds[1] == w.view.bounds[1])) by {
                        reveal(box_within);
                    }
                    reveal(last_members);
                }
            }
        },
        AskedOf::Pin => {
            assert forall|items: LinearData, c: PinData|
                items.den() == w.items.linear && pinned(c.den())
                    == w.pin implies #[trigger] pin_loaded(ps, pre, items, c) by {
                assert(pin_loaded(wide, few, items, c));
                lemma_pin_loaded_more((wide, few, items, c), (ps, pre, items, c));
            }
        },
    }
}

/// The same of `pin_loaded`, which hangs on what its parts denote.
proof fn lemma_pin_loaded_more(
    a: (Seq<Ivl>, Seq<AssertData>, LinearData, PinData),
    b: (Seq<Ivl>, Seq<AssertData>, LinearData, PinData),
)
    requires
        more_given(b.0, b.1, a.0, a.1),
        a.2.den() == b.2.den() && a.3.den() == b.3.den(),
        pin_loaded(a.0, a.1, a.2, a.3),
    ensures
        pin_loaded(b.0, b.1, b.2, b.3),
{
    reveal(pin_loaded);
    reveal(facts_load);
    assert(affines_den(a.3.guards@) == a.3.den().guards && affines_den(b.3.guards@)
        == b.3.den().guards);
    assert forall|x: At, z: Addr| #[trigger]
        pin_value(b.0, b.1, b.2, b.3, x) && #[trigger] guards_reads(
            x.args,
            x.pt,
            affines_den(b.3.guards@),
        ).contains(z) implies facts_load(b.1, x, z) by {
        lemma_given_too(b.0, b.1, a.0, a.1, x.m, x.args);
        assert(pin_value(a.0, a.1, a.2, a.3, x));
        assert(facts_load(a.1, x, z));
        let (f, g) = (asserts_den(a.1), asserts_den(b.1));
        let k = choose|k: int|
            0 <= k < a.1.len() && #[trigger] footprint(x.m, x.args, f[k]).contains(z);
        assert(g.contains(f[k]));
        let l = choose|l: int| 0 <= l < g.len() && g[l] == f[k];
        assert(0 <= l < b.1.len() && footprint(x.m, x.args, g[l]).contains(z));
    }
}

/// The same facts and ranges are among themselves.
proof fn lemma_given_same(ps: Seq<Ivl>, p: Seq<AssertData>, r: Seq<AssertData>)
    requires
        asserts_den(p) == asserts_den(r),
    ensures
        more_given(ps, r, ps, p),
{
    let (f, g) = (asserts_den(p), asserts_den(r));
    assert forall|i: int| 0 <= i < f.len() implies g.contains(#[trigger] f[i]) by {
        assert(g[i] == f[i]);
    }
}

// ---------------------------------------------------------------- A kept question
/// Ranges and facts that questions were asked under, and those kept before them in their list.
struct GivenKept {
    mark: u64,
    ps: Vec<Ivl>,
    pre: Vec<AssertData>,
    next: usize,
}

/// The ranges and the facts that the ports of a unit are asked under, with the number that the
/// store has for them: they are compared once for a unit, and a port compares the number.
pub struct GivenHere<'a> {
    /// The ranges of the parameters.
    pub ps: &'a Vec<Ivl>,
    /// The facts.
    pub pre: &'a Vec<AssertData>,
    /// The number (`PointsKept::given`), which each question asks to be right
    /// (`PointsKept::knows`); none for facts that the store cannot compare, under which nothing is
    /// kept.
    pub number: Option<usize>,
}

/// A question, its answer, and the question kept before it in its list.
struct KeptQuestion {
    mark: u64,
    /// The number of its ranges and facts.
    given: usize,
    rank: u64,
    bounds: Vec<LinearData>,
    guards: Vec<AffineData>,
    items: AffineData,
    members: AffineData,
    live: Vec<AffineData>,
    pin: Option<PinData>,
    len: u64,
    loads: Vec<AffineData>,
    of: AskedKept,
    yes: bool,
    /// The facts that the search used, by their numbers: a hint for a question that has some of
    /// them.
    used: Vec<usize>,
    next: usize,
}

impl KeptQuestion {
    /// All but the box and the length of `w` is what is kept here.
    spec fn rest(self, w: PointsWanted) -> bool {
        &&& w.view.rank == self.rank && w.view.guards == affines_den(self.guards@)
        &&& w.items == self.items.den() && w.members == self.members.den() && w.live == affines_den(
            self.live@,
        )
        &&& w.pin == opt_pin(self.pin) && w.loads == affines_den(self.loads@)
    }

    /// What `w` asks is asked here too: it is the same, or of shorter members.
    spec fn asks(self, w: PointsWanted) -> bool {
        self.rest(w) && box_within(linears_den(self.bounds@), self.len as int, w.view.bounds, w.len)
    }

    /// `w` asks just this.
    spec fn is_what(self, w: PointsWanted) -> bool {
        self.rest(w) && w.view.bounds == linears_den(self.bounds@) && w.len == self.len
    }

    /// A yes is right, for all that ask this.
    #[verifier::opaque]
    spec fn right(self, gs: Seq<GivenKept>) -> bool {
        &&& self.given < gs.len()
        &&& self.yes ==> forall|w: PointsWanted| #[trigger]
            self.asks(w) ==> answered(
                gs[self.given as int].ps@,
                gs[self.given as int].pre@,
                w,
                self.of.den(),
            )
    }

    /// The question, copied, without an answer.
    fn of(given: usize, w: &PointsWantedData<'_>, of: &AskedRef<'_>, mark: u64, next: usize) -> (r:
        KeptQuestion)
        ensures
            !r.yes && r.given == given,
    {
        KeptQuestion {
            mark,
            given,
            rank: w.view.rank,
            bounds: w.view.bounds.clone(),
            guards: w.view.guards.clone(),
            items: w.items.clone(),
            members: w.members.clone(),
            live: w.live.clone(),
            pin: w.pin.clone(),
            len: w.len,
            loads: w.loads.clone(),
            of: AskedKept::of(of),
            yes: false,
            used: Vec::new(),
            next,
        }
    }

    /// Whether just this is asked here, whatever the ranges and the facts.
    fn is(&self, w: &PointsWantedData<'_>, of: &AskedRef<'_>) -> (r: bool)
        ensures
            r ==> self.is_what(w.den()) && self.of.den() == of.den(),
    {
        proof {
            reveal(ViewData::den);
        }
        self.len == w.len && linears_eq(&self.bounds, &w.view.bounds) && self.is_rest(w, of)
    }

    /// Whether all but the box and the length is the same, whatever the ranges and the facts.
    fn is_rest(&self, w: &PointsWantedData<'_>, of: &AskedRef<'_>) -> (r: bool)
        ensures
            r ==> self.rest(w.den()) && self.of.den() == of.den(),
    {
        proof {
            reveal(ViewData::den);
        }
        let same_pin = match (&self.pin, w.pin) {
            (None, None) => true,
            (Some(a), Some(b)) => linear_eq(&a.count, &b.count) && affines_eq(&a.guards, &b.guards),
            _ => false,
        };
        self.of.is(of) && same_pin && self.rank == w.view.rank && affines_eq(
            &self.guards,
            &w.view.guards,
        ) && affine_eq(&self.items, w.items) && affine_eq(&self.members, w.members) && affines_eq(
            &self.live,
            w.live,
        ) && affines_eq(&self.loads, w.loads)
    }

    /// Whether it is about this view, with members of any length, and whether its members are as
    /// long at least.
    fn is_of(&self, w: &PointsWantedData<'_>, of: &AskedRef<'_>) -> (r: (bool, bool))
        ensures
            r.1 ==> self.asks(w.den()) && self.of.den() == of.den(),
    {
        proof {
            reveal(ViewData::den);
        }
        if !self.is_rest(w, of) {
            return (false, false);
        }
        check_box_within((&self.bounds, self.len), (&w.view.bounds, w.len))
    }
}

/// Whether the two boxes differ at the most in the lengths of a member, and whether the second one
/// is within the first.
fn check_box_within(a: (&Vec<LinearData>, u64), b: (&Vec<LinearData>, u64)) -> (r: (bool, bool))
    ensures
        r.1 ==> box_within(linears_den(a.0@), a.1 as int, linears_den(b.0@), b.1 as int),
{
    let ((b, n), (c, l)) = (a, b);
    proof {
        reveal(box_within);
    }
    if n == l && linears_eq(b, c) {
        return (true, true);
    }
    if b.len() != c.len() || b.len() <= 2 || !check_is_constant_linear(&b[2], n as i128)
        || !check_is_constant_linear(&c[2], l as i128) {
        return (false, false);
    }
    let mut i: usize = 0;
    while i < c.len()
        invariant
            i <= c@.len() == b@.len(),
            forall|j: int| 0 <= j < i && j != 2 ==> b@[j].den() == (#[trigger] c@[j]).den(),
        decreases c@.len() - i,
    {
        if i != 2 && !linear_eq(&b[i], &c[i]) {
            return (false, false);
        }
        i += 1;
    }
    proof {
        let (x, y) = (linears_den(b@), linears_den(c@));
        assert(x[2] == b@[2].den() && y[2] == c@[2].den());
        assert forall|j: int| 0 <= j < y.len() && j != 2 implies x[j] == #[trigger] y[j] by {
            assert(b@[j].den() == c@[j].den());
        }
    }
    (true, l <= n)
}

// ---------------------------------------------------------------- The questions of a start
/// The questions about points of a start so far, for all its plans.
pub struct PointsKept {
    kept: Vec<KeptQuestion>,
    /// The last question kept in each list, plus 1; 0 for none.
    heads: Vec<usize>,
    /// The ranges and facts of the kept questions, each once.
    givens: Vec<GivenKept>,
    /// The last of these in each list, plus 1; 0 for none.
    lists: Vec<usize>,
}

impl PointsKept {
    /// Every yes that is kept is right.
    #[verifier::type_invariant]
    closed spec fn wf(self) -> bool {
        forall|i: int| 0 <= i < self.kept@.len() ==> (#[trigger] self.kept@[i]).right(self.givens@)
    }

    /// The number of `h` is that of its ranges and facts.
    #[verifier::opaque]
    pub closed spec fn knows(self, h: GivenHere<'_>) -> bool {
        h.number matches Some(n) ==> n < self.givens@.len() && self.givens@[n as int].ps@ == h.ps@
            && asserts_den(self.givens@[n as int].pre@) == asserts_den(h.pre@)
    }

    /// No number has changed since.
    #[verifier::opaque]
    spec fn grows(self, later: PointsKept) -> bool {
        self.givens@.len() <= later.givens@.len() && forall|n: int|
            0 <= n < self.givens@.len() ==> #[trigger] later.givens@[n] == self.givens@[n]
    }

    /// No question yet.
    #[allow(clippy::new_without_default, reason = "a start makes one, by name")]
    pub fn new() -> (r: PointsKept) {
        let mut heads: Vec<usize> = Vec::new();
        while heads.len() < LISTS
            decreases LISTS - heads.len(),
        {
            heads.push(0);
        }
        let lists = heads.clone();
        PointsKept { kept: Vec::new(), heads, givens: Vec::new(), lists }
    }

    /// The number of these ranges and facts: that of the same ones seen before, or a new one.
    pub fn given<'a>(&mut self, ps: &'a Vec<Ivl>, pre: &'a Vec<AssertData>) -> (h: GivenHere<'a>)
        ensures
            h.ps == ps && h.pre == pre,
            final(self).knows(h),
    {
        self.number(ps, pre)
    }

    /// The same; no number that was given before changes.
    fn number<'a>(&mut self, ps: &'a Vec<Ivl>, pre: &'a Vec<AssertData>) -> (h: GivenHere<'a>)
        ensures
            h.ps == ps && h.pre == pre,
            final(self).knows(h) && old(self).grows(*final(self)),
    {
        proof {
            reveal(PointsKept::knows);
            reveal(PointsKept::grows);
        }
        let mark = mark_of_given(ps, pre);
        let list = (mark % LISTS as u64) as usize;
        let first = if list < self.lists.len() {
            self.lists[list]
        } else {
            0
        };
        let mut at = first;
        while at > 0 && at <= self.givens.len()
            invariant
                *self == *old(self),
            decreases at,
        {
            let g = &self.givens[at - 1];
            if g.mark == mark && same_ranges(&g.ps, ps) && same_facts(&g.pre, pre) {
                proof {
                    reveal(PointsKept::knows);
                    reveal(PointsKept::grows);
                }
                return GivenHere { ps, pre, number: Some(at - 1) };
            }
            if g.next >= at {
                break;
            }
            at = g.next;
        }
        let g = GivenKept { mark, ps: ps.clone(), pre: pre.clone(), next: first };
        if !same_ranges(&g.ps, ps) || !same_facts(&g.pre, pre) {
            return GivenHere { ps, pre, number: None };
        }
        let mut all = PointsKept {
            kept: Vec::new(),
            heads: Vec::new(),
            givens: Vec::new(),
            lists: Vec::new(),
        };
        core::mem::swap(self, &mut all);
        proof {
            use_type_invariant(&all);
        }
        let PointsKept { kept, heads, mut givens, mut lists } = all;
        let ghost before = givens@;
        let n = givens.len();
        givens.push(g);
        if list < lists.len() {
            lists.set(list, givens.len());
        }
        proof {
            reveal(KeptQuestion::right);
            assert forall|i: int| 0 <= i < kept@.len() implies (#[trigger] kept@[i]).right(
                givens@,
            ) by {
                assert(kept@[i].right(before));
                assert(givens@[kept@[i].given as int] == before[kept@[i].given as int]);
            }
        }
        *self = PointsKept { kept, heads, givens, lists };
        GivenHere { ps, pre, number: Some(n) }
    }

    /// The last question of the list of `mark`, plus 1; 0 for none.
    fn head(&self, mark: u64) -> (r: usize) {
        let list = (mark % LISTS as u64) as usize;
        if list < self.heads.len() {
            self.heads[list]
        } else {
            0
        }
    }

    /// The answer that is kept for this question, if it was asked before.
    fn find(&self, mark: u64, h: &GivenHere<'_>, w: &PointsWantedData<'_>, of: &AskedRef<'_>) -> (r:
        Option<bool>)
        requires
            self.knows(*h),
        ensures
            r == Some(true) ==> answered(h.ps@, h.pre@, w.den(), of.den()),
    {
        proof {
            use_type_invariant(self);
        }
        proof {
            reveal(PointsKept::knows);
        }
        let Some(number) = h.number else {
            return None;
        };
        let ghost g = self.givens@[number as int];
        let mut at = self.head(mark);
        while at > 0 && at <= self.kept.len()
            invariant
                self.knows(*h) && h.number == Some(number) && g == self.givens@[number as int],
                forall|i: int|
                    0 <= i < self.kept@.len() ==> (#[trigger] self.kept@[i]).right(self.givens@),
            decreases at,
        {
            let k = &self.kept[at - 1];
            if k.mark == mark && k.given == number && k.is(w, of) {
                proof {
                    reveal(PointsKept::knows);
                    reveal(KeptQuestion::right);
                    if k.yes {
                        lemma_box_same(w.den().view.bounds, w.den().len);
                        assert(k.asks(w.den()));
                        lemma_given_same(h.ps@, g.pre@, h.pre@);
                        lemma_more_given(
                            (h.ps@, g.pre@, w.den()),
                            (h.ps@, h.pre@, w.den()),
                            of.den(),
                        );
                    }
                }
                return Some(k.yes);
            }
            if k.next >= at {
                break;
            }
            at = k.next;
        }
        None
    }

    /// The question is kept with its answer: a yes with the facts that it used. A copy that is not
    /// the question is dropped.
    fn keep(
        &mut self,
        mark: u64,
        h: &GivenHere<'_>,
        w: &PointsWantedData<'_>,
        of: &AskedRef<'_>,
        yes: Option<&Vec<usize>>,
    )
        requires
            old(self).knows(*h),
            yes is Some ==> answered(h.ps@, h.pre@, w.den(), of.den()),
        ensures
            final(self).knows(*h) && old(self).grows(*final(self)),
    {
        proof {
            reveal(PointsKept::knows);
            reveal(KeptQuestion::right);
            reveal(PointsKept::grows);
        }
        let Some(number) = h.number else {
            return;
        };
        let mut k = KeptQuestion::of(number, w, of, mark, self.head(mark));
        if !k.is(w, of) {
            return;
        }
        if let Some(used) = yes {
            k.yes = true;
            k.used = used.clone();
        }
        let ghost g = self.givens@[number as int];
        proof {
            if yes is Some {
                lemma_given_same(h.ps@, h.pre@, g.pre@);
                assert forall|v: PointsWanted| #[trigger] k.asks(v) implies answered(
                    g.ps@,
                    g.pre@,
                    v,
                    k.of.den(),
                ) by {
                    lemma_more_given((h.ps@, h.pre@, w.den()), (h.ps@, g.pre@, v), of.den());
                }
            }
        }
        let mut all = PointsKept {
            kept: Vec::new(),
            heads: Vec::new(),
            givens: Vec::new(),
            lists: Vec::new(),
        };
        core::mem::swap(self, &mut all);
        proof {
            use_type_invariant(&all);
        }
        let PointsKept { mut kept, mut heads, givens, lists } = all;
        kept.push(k);
        let list = (mark % LISTS as u64) as usize;
        if list < heads.len() {
            heads.set(list, kept.len());
        }
        *self = PointsKept { kept, heads, givens, lists };
    }

    /// Whether a yes that is kept for this view answers the question, and the place, plus 1, of the
    /// last yes for it; 0 for none.
    fn general(
        &self,
        mark: u64,
        h: &GivenHere<'_>,
        w: &PointsWantedData<'_>,
        of: &AskedRef<'_>,
    ) -> (r: (usize, bool))
        ensures
            r.0 <= self.kept@.len(),
            r.1 ==> answered(h.ps@, h.pre@, w.den(), of.den()),
    {
        proof {
            use_type_invariant(self);
        }
        let mut near: usize = 0;
        let mut at = self.head(mark);
        while at > 0 && at <= self.kept.len()
            invariant
                near <= self.kept@.len(),
                forall|i: int|
                    0 <= i < self.kept@.len() ==> (#[trigger] self.kept@[i]).right(self.givens@),
            decreases at,
        {
            let k = &self.kept[at - 1];
            let (like, within) = if k.mark == mark && k.yes {
                k.is_of(w, of)
            } else {
                (false, false)
            };
            if like {
                proof {
                    reveal(KeptQuestion::right);
                }
                let g = &self.givens[k.given];
                if within && check_ranges_inside(h.ps, &g.ps) && check_facts_among(&g.pre, h.pre) {
                    proof {
                        lemma_box_same(w.den().view.bounds, w.den().len);
                        lemma_more_given(
                            (g.ps@, g.pre@, w.den()),
                            (h.ps@, h.pre@, w.den()),
                            of.den(),
                        );
                    }
                    return (at, true);
                }
                if near == 0 {
                    near = at;
                }
            }
            if k.next >= at {
                break;
            }
            at = k.next;
        }
        (near, false)
    }

    /// Asks with the facts `few` and the ranges `wide` in place of the question itself, and keeps a
    /// yes for the view. `last`: the last members too, of this name.
    fn ask_general(
        &mut self,
        h: &GivenHere<'_>,
        w: &PointsWantedData<'_>,
        last: Option<(&TargetData, Ghost<Port>)>,
    ) -> (ok: bool)
        requires
            old(self).knows(*h),
            last matches Some(x) ==> same_port(w.den(), x.1@) && w.pin is Some && from_token_word(
                x.0.den().index,
            ),
        ensures
            final(self).knows(*h) && old(self).grows(*final(self)),
            ok ==> answered(h.ps@, h.pre@, w.den(), AskedOf::Points),
            ok ==> (last matches Some(x) ==> answered(
                h.ps@,
                h.pre@,
                w.den(),
                AskedOf::Last(x.0.den().index),
            )),
    {
        proof {
            reveal(PointsKept::grows);
        }
        let mut used: Vec<usize> = Vec::new();
        let Some(fs) = find_points(h.ps, h.pre, w, &mut used) else {
            return false;
        };
        if let Some((t, q)) = last {
            if !check_last_found(h.ps, h.pre, w, &fs, t, &mut used, q) {
                return false;
            }
            proof {
                lemma_every_name(h.ps@, h.pre@, w.den(), q@, t.den());
            }
            let of = AskedRef::Last(&t.index);
            self.keep(mark_of_view(w, &of), h, w, &of, Some(&used));
        }
        proof {
            reveal(answered);
        }
        let of = AskedRef::Points;
        self.keep(mark_of_view(w, &of), h, w, &of, Some(&used));
        true
    }

    /// The ranges that hold those of the question at `at` and those of `h`, the facts that it used
    /// and that `h` has too, and the longer member.
    fn shared_with(&self, at: usize, h: &GivenHere<'_>, len: u64) -> (r: (
        Vec<Ivl>,
        Vec<AssertData>,
        u64,
    ))
        requires
            0 < at <= self.kept@.len(),
    {
        proof {
            use_type_invariant(self);
            reveal(KeptQuestion::right);
            assert(self.kept@[at - 1].right(self.givens@));
        }
        let k = &self.kept[at - 1];
        let g = &self.givens[k.given];
        (
            join_ranges(&g.ps, h.ps),
            facts_shared(&g.pre, &k.used, h.pre),
            if k.len > len {
                k.len
            } else {
                len
            },
        )
    }

    /// Whether a more general yes answers the question: one that is kept, or one that is asked now,
    /// with the facts that the last yes for the view used and that are here too, for the ranges of
    /// both and the longer member.
    fn follows(
        &mut self,
        h: &GivenHere<'_>,
        w: &PointsWantedData<'_>,
        last: Option<(&TargetData, Ghost<Port>)>,
        steps: &mut u64,
    ) -> (yes: bool)
        requires
            old(self).knows(*h),
            last matches Some(x) ==> same_port(w.den(), x.1@) && w.pin is Some && from_token_word(
                x.0.den().index,
            ),
        ensures
            final(self).knows(*h),
            yes ==> answered(h.ps@, h.pre@, w.den(), AskedOf::Points),
            yes ==> (last matches Some(x) ==> answered(
                h.ps@,
                h.pre@,
                w.den(),
                AskedOf::Last(x.0.den().index),
            )),
    {
        // The last members are kept with the points, so one look is enough for both.
        let of = match last {
            Some((t, _)) => AskedRef::Last(&t.index),
            None => AskedRef::Points,
        };
        proof {
            reveal(answered);
        }
        let mark = mark_of_view(w, &of);
        let (at, inside) = self.general(mark, h, w, &of);
        if inside {
            return true;
        }
        if at == 0 || at > self.kept.len() {
            return false;
        }
        let (wide, few, len) = self.shared_with(at, h, w.len);
        let view = view_of_length(w.view, len);
        let x = PointsWantedData {
            view: &view,
            items: w.items,
            members: w.members,
            live: w.live,
            pin: w.pin,
            loads: w.loads,
            len,
        };
        let last_of_x = match last {
            Some((t, q)) => Some((t, Ghost(Port { view: x.den().view, ..q@ }))),
            None => None,
        };
        *steps = steps.saturating_add(1);
        let ghost before = *self;
        let general = self.number(&wide, &few);
        proof {
            lemma_knows_later(before, *self, *h);
        }
        let ghost before = *self;
        let yes = self.ask_general(&general, &x, last_of_x);
        proof {
            lemma_knows_later(before, *self, *h);
        }
        if !yes {
            return false;
        }
        // The answer is kept: whether it is one to this question is asked as of any other.

        self.general(mark, h, w, &of).1
    }

    /// Whether the points of the view and what is asked for are one to one wherever the facts hold:
    /// from a question kept, or by `find_points`. `steps` counts the searches.
    pub fn ask(&mut self, h: &GivenHere<'_>, w: &PointsWantedData<'_>, steps: &mut u64) -> (ok:
        bool)
        requires
            old(self).knows(*h),
        ensures
            final(self).knows(*h),
            ok ==> w.den().always(h.ps@, h.pre@),
    {
        proof {
            reveal(answered);
        }
        let of = AskedRef::Points;
        let mark = mark_of(h, w, &of);
        if let Some(yes) = self.find(mark, h, w, &of) {
            return yes;
        }
        if self.follows(h, w, None, steps) {
            self.keep(mark, h, w, &of, Some(&Vec::new()));
            return true;
        }
        *steps = steps.saturating_add(1);
        let mut used: Vec<usize> = Vec::new();
        let yes = find_points(h.ps, h.pre, w, &mut used).is_some();
        let kept = if yes {
            Some(&used)
        } else {
            None
        };
        self.keep(mark, h, w, &of, kept);
        if yes {
            self.keep(mark_of_view(w, &of), h, w, &of, kept);
        }
        yes
    }

    /// **The two questions of a port**: whether its points are found (`ask`), and then whether it
    /// reads its last members under the name `t`, wherever the facts hold. A new question is one
    /// search for both. Of a port without a pin and of a name of another form no last members are
    /// asked and none kept.
    pub fn ask_port(
        &mut self,
        h: &GivenHere<'_>,
        w: &PointsWantedData<'_>,
        t: &TargetData,
        Ghost(q): Ghost<Port>,
        steps: &mut u64,
    ) -> (r: (bool, bool))
        requires
            old(self).knows(*h),
            same_port(w.den(), q),
        ensures
            final(self).knows(*h),
            r.0 ==> w.den().always(h.ps@, h.pre@),
            r.1 ==> last_always(h.ps@, h.pre@, w.den(), q, t.den()),
    {
        if check_none_last(w, t, Ghost(h.ps@), Ghost(h.pre@), Ghost(q)) {
            return (self.ask(h, w, steps), true);
        }
        let of = AskedRef::Last(&t.index);
        let mark = mark_of(h, w, &of);
        if let Some(yes) = self.find(mark, h, w, &of) {
            proof {
                if yes {
                    lemma_this_name(h.ps@, h.pre@, w.den(), q, t.den());
                }
            }
            return (yes || self.ask(h, w, steps), yes);
        }
        let points = AskedRef::Points;
        let at = mark_of(h, w, &points);
        let known = self.find(at, h, w, &points).is_some();
        if self.follows(h, w, Some((t, Ghost(q))), steps) {
            if !known {
                self.keep(at, h, w, &points, Some(&Vec::new()));
            }
            self.keep(mark, h, w, &of, Some(&Vec::new()));
            proof {
                reveal(answered);
                lemma_this_name(h.ps@, h.pre@, w.den(), q, t.den());
            }
            return (true, true);
        }
        *steps = steps.saturating_add(1);
        let mut used: Vec<usize> = Vec::new();
        let found = find_points(h.ps, h.pre, w, &mut used);
        proof {
            reveal(answered);
        }
        let Some(fs) = found else {
            if !known {
                self.keep(at, h, w, &points, None);
            }
            return (false, false);
        };
        if !known {
            self.keep(at, h, w, &points, Some(&used));
            self.keep(mark_of_view(w, &points), h, w, &points, Some(&used));
        }
        let yes = check_last_found(h.ps, h.pre, w, &fs, t, &mut used, Ghost(q));
        proof {
            if yes {
                lemma_every_name(h.ps@, h.pre@, w.den(), q, t.den());
            }
        }
        let kept = if yes {
            Some(&used)
        } else {
            None
        };
        self.keep(mark, h, w, &of, kept);
        if yes {
            self.keep(mark_of_view(w, &of), h, w, &of, kept);
        }
        (true, yes)
    }

    /// Whether the facts load every word of the pin `p` of `w`: from a question kept, or by
    /// `check_pin_loaded`.
    pub fn ask_pin(
        &mut self,
        h: &GivenHere<'_>,
        w: &PointsWantedData<'_>,
        p: &PinData,
        steps: &mut u64,
    ) -> (ok: bool)
        requires
            old(self).knows(*h),
            *w.pin == Some(*p),
        ensures
            final(self).knows(*h),
            ok ==> pin_loaded(h.ps@, h.pre@, w.items.linear, *p),
    {
        let of = AskedRef::Pin;
        let mark = mark_of(h, w, &of);
        if let Some(yes) = self.find(mark, h, w, &of) {
            proof {
                reveal(answered);
            }
            return yes;
        }
        *steps = steps.saturating_add(1);
        let yes = check_pin_loaded(h.ps, h.pre, &w.items.linear, p);
        proof {
            if yes {
                lemma_every_pin(h.ps@, h.pre@, w.den(), w.items.linear, *p);
            }
        }
        let none = Vec::new();
        self.keep(
            mark,
            h,
            w,
            &of,
            if yes {
                Some(&none)
            } else {
                None
            },
        );
        yes
    }
}

/// A number stays that of its ranges and facts.
proof fn lemma_knows_later(a: PointsKept, b: PointsKept, h: GivenHere<'_>)
    requires
        a.knows(h) && a.grows(b),
    ensures
        b.knows(h),
{
    reveal(PointsKept::knows);
    reveal(PointsKept::grows);
}

/// `pin_loaded` is so of all data that denote the items and the pin of `w`.
proof fn lemma_every_pin(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    w: PointsWanted,
    items: LinearData,
    p: PinData,
)
    requires
        items.den() == w.items.linear && pinned(p.den()) == w.pin,
        pin_loaded(ps, pre, items, p),
    ensures
        answered(ps, pre, w, AskedOf::Pin),
{
    reveal(answered);
    assert forall|i: LinearData, c: PinData|
        i.den() == w.items.linear && pinned(c.den()) == w.pin implies #[trigger] pin_loaded(
        ps,
        pre,
        i,
        c,
    ) by {
        lemma_pinned(p.den());
        lemma_pinned(c.den());
        lemma_given_same(ps, pre, pre);
        lemma_pin_loaded_more((ps, pre, items, p), (ps, pre, i, c));
    }
}

/// The last members hang on the view, the count and the pin of the port, and on the name's index:
/// so they are answered for every name with that index.
proof fn lemma_every_name(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    w: PointsWanted,
    q: Port,
    t: TargetName,
)
    requires
        same_port(w, q) && w.always(ps, pre),
        last_always(ps, pre, w, q, t),
    ensures
        answered(ps, pre, w, AskedOf::Last(t.index)),
{
    reveal(answered);
    reveal(last_always);
    assert forall|p: Port, u: TargetName|
        same_port(w, p) && u.index == t.index implies #[trigger] last_always(ps, pre, w, p, u) by {
        assert forall|m: Mem, args: Args, i: int|
            #![trigger w.item(m, args, i), params_in(args, ps), ints_hold(asserts_den(pre), m, args)]
            params_in(args, ps) && ints_hold(asserts_den(pre), m, args) && w.item(
                m,
                args,
                i,
            ) implies last_members(m, args, p, u, i) by {
            assert(last_members(m, args, q, t, i));
            reveal(last_members);
        }
    }
}

/// What is answered for every name with an index is so for one that has it.
proof fn lemma_this_name(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    w: PointsWanted,
    q: Port,
    t: TargetName,
)
    requires
        same_port(w, q),
        answered(ps, pre, w, AskedOf::Last(t.index)),
    ensures
        w.always(ps, pre) && last_always(ps, pre, w, q, t),
{
    reveal(answered);
}

// ---------------------------------------------------------------- Lists compared
fn same_ranges(a: &Vec<Ivl>, b: &Vec<Ivl>) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len() && i <= a@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i].0 != b[i].0 || a[i].1 != b[i].1 {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

fn same_facts(a: &Vec<AssertData>, b: &Vec<AssertData>) -> (r: bool)
    ensures
        r ==> asserts_den(a@) == asserts_den(b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len() && i <= a@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] a@[j]).den() == b@[j].den(),
        decreases a@.len() - i,
    {
        if !int_fact_eq(&a[i], &b[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        assert(asserts_den(a@) =~= asserts_den(b@));
    }
    true
}

fn check_ranges_inside(ps: &Vec<Ivl>, wide: &Vec<Ivl>) -> (r: bool)
    ensures
        r ==> ranges_inside(ps@, wide@),
{
    if wide.len() > ps.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < wide.len()
        invariant
            i <= wide@.len() <= ps@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] wide@[j]).0 <= ps@[j].0 && ps@[j].1 <= wide@[j].1,
        decreases wide@.len() - i,
    {
        if wide[i].0 > ps[i].0 || ps[i].1 > wide[i].1 {
            return false;
        }
        i += 1;
    }
    true
}

/// The least ranges that hold both, of the parameters that both name.
fn join_ranges(a: &Vec<Ivl>, b: &Vec<Ivl>) -> (r: Vec<Ivl>) {
    let mut r: Vec<Ivl> = Vec::new();
    let mut i: usize = 0;
    while i < a.len() && i < b.len()
        decreases a@.len() - i,
    {
        let (x, y) = (a[i], b[i]);
        let low = if x.0 < y.0 {
            x.0
        } else {
            y.0
        };
        let high = if x.1 > y.1 {
            x.1
        } else {
            y.1
        };
        r.push((low, high));
        i += 1;
    }
    r
}

fn check_facts_among(few: &Vec<AssertData>, pre: &Vec<AssertData>) -> (r: bool)
    ensures
        r ==> facts_among(few@, pre@),
{
    let mut i: usize = 0;
    // Both are in the order of a contract, so the next fact is looked for behind the last one found
    // first.
    let mut from: usize = 0;
    while i < few.len()
        invariant
            i <= few@.len() && from <= pre@.len(),
            forall|j: int| 0 <= j < i ==> asserts_den(pre@).contains((#[trigger] few@[j]).den()),
        decreases few@.len() - i,
    {
        let mut n: usize = 0;
        let mut found = false;
        while n < pre.len() && !found
            invariant
                i < few@.len() && n <= pre@.len() && from <= pre@.len(),
                found ==> asserts_den(pre@).contains(few@[i as int].den()),
            decreases pre@.len() - n,
        {
            let at = if n < pre.len() - from {
                from + n
            } else {
                n - (pre.len() - from)
            };
            if int_fact_eq(&few[i], &pre[at]) {
                proof {
                    assert(asserts_den(pre@)[at as int] == few@[i as int].den());
                }
                found = true;
                from = at + 1;
            }
            n += 1;
        }
        if !found {
            return false;
        }
        i += 1;
    }
    proof {
        let f = asserts_den(few@);
        assert forall|j: int| 0 <= j < f.len() implies asserts_den(pre@).contains(
            #[trigger] f[j],
        ) by {
            assert(f[j] == few@[j].den());
        }
    }
    true
}

/// The view with members of `len` elements, without its cells: no question of this file reads them.
fn view_of_length(v: &ViewData, len: u64) -> (r: ViewData) {
    let mut bounds = v.bounds.clone();
    if bounds.len() > 2 && len <= i64::MAX as u64 {
        bounds.set(2, number(len as i64));
    }
    ViewData {
        rank: v.rank,
        bounds,
        guards: v.guards.clone(),
        cells: Vec::new(),
        write_units: Vec::new(),
        codec: v.codec,
        lane: number(0),
    }
}

/// The facts of `of` with the numbers `used` that are facts of `pre` too, each once and in their
/// order.
fn facts_shared(of: &Vec<AssertData>, used: &Vec<usize>, pre: &Vec<AssertData>) -> (r: Vec<
    AssertData,
>) {
    let mut r: Vec<AssertData> = Vec::new();
    let mut i: usize = 0;
    while i < of.len()
        decreases of@.len() - i,
    {
        let mut j: usize = 0;
        while j < used.len() && used[j] != i
            decreases used@.len() - j,
        {
            j += 1;
        }
        if j < used.len() {
            let mut n: usize = 0;
            while n < pre.len() && !int_fact_eq(&of[i], &pre[n])
                invariant
                    i < of@.len(),
                decreases pre@.len() - n,
            {
                n += 1;
            }
            if n < pre.len() {
                r.push(of[i].clone());
            }
        }
        i += 1;
    }
    r
}

// ---------------------------------------------------------------- The mark
/// A number of the question: that of its ranges and facts, the length of a member, and what is
/// asked of the view.
fn mark_of(h: &GivenHere<'_>, w: &PointsWantedData<'_>, of: &AskedRef<'_>) -> (r: u64) {
    let number = match h.number {
        Some(n) => n as u64,
        None => u64::MAX,
    };
    mix(mix(mark_of_view(w, of), number), w.len)
}

/// A number of the ranges and the facts: of the ranges, and of what some of the facts say.
fn mark_of_given(ps: &Vec<Ivl>, pre: &Vec<AssertData>) -> (r: u64) {
    let mut h = mix(0xcbf29ce484222325, pre.len() as u64);
    let mut i: usize = 0;
    while i < ps.len()
        decreases ps@.len() - i,
    {
        h = mix(mix(h, ps[i].0 as u64), ps[i].1 as u64);
        i += 1;
    }
    // Sixteen facts, spread over the list: a list has some hundreds, and two that differ in none of
    // these are compared.
    let apart = pre.len() / 16 + 1;
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            apart > 0,
        decreases pre@.len() - i,
    {
        h =
        match &pre[i] {
            AssertData::AllHold { conclusion, .. } => mark_affine(h, conclusion),
            AssertData::Distinct { value, .. } => mark_affine(h, value),
            _ => mix(h, 1),
        };
        if pre.len() - i <= apart {
            break;
        }
        i += apart;
    }
    h
}

/// A number of what is asked of the view, whatever the length of a member: the box, the guards, the
/// count, the words of the cells and the index. A general yes is kept under it.
fn mark_of_view(w: &PointsWantedData<'_>, of: &AskedRef<'_>) -> (r: u64) {
    let mut h = 0xcbf29ce484222325;
    let mut i: usize = 0;
    while i < w.view.bounds.len()
        decreases w.view.bounds@.len() - i,
    {
        if i != 2 {
            h = mark_linear(h, &w.view.bounds[i]);
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < w.view.guards.len()
        decreases w.view.guards@.len() - i,
    {
        h = mark_affine(h, &w.view.guards[i]);
        i += 1;
    }
    h = mark_affine(h, w.members);
    let mut i: usize = 0;
    while i < w.loads.len()
        decreases w.loads@.len() - i,
    {
        h = mark_affine(h, &w.loads[i]);
        i += 1;
    }
    match of {
        AskedRef::Points => h,
        AskedRef::Last(a) => mark_affine(mix(h, 104), a),
        AskedRef::Pin => mix(h, 105),
    }
}

} // verus!
