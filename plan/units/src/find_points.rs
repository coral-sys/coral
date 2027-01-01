//! **The program of the points rule** (`points_rule`): it looks for a way to find each coordinate
//! after the element, and asks the judge of inequalities (`premises`) for every condition of
//! `PointsRule::finds_points`.
//!
//! Three places, one list of premises each: a point of the view, where the guards hold; the pinned
//! coordinate of an item, where the pin's guards alone do; and the walk from an item to a full
//! point, where each coordinate that is found is added to what is known.
//!
//! How a coordinate is found is read off the guards, and nothing is proved of the reading: a guard
//! with `- per * x` in it proposes a quotient, one with a word at entry `x` an owner. What is
//! proposed is asked of the judge like all else.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::collapsible_if,
    clippy::manual_map,
    clippy::single_match_else,
    clippy::single_match,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::before_record::*;
use crate::found_coordinates::*;
use crate::gaps::*;
use crate::key_forms::*;
use crate::port_points::*;
use crate::window_read::*;
use crate::point_terms::*;
use crate::points_rule::*;
use crate::wanted_points::*;
use coral_plan_analysis::premises::*;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What a guard proposes
/// The index reads coordinates below `d` alone.
fn index_below(l: &LinearData, d: u64) -> (r: bool) {
    let mut i: usize = 0;
    while i < l.terms.len()
        decreases l.terms.len() - i,
    {
        match &l.terms[i].1 {
            VarData::Dim(x) => {
                if *x >= d {
                    return false;
                }
            },
            VarData::Param(_) => {},
            _ => {
                return false;
            },
        }
        i += 1;
    }
    l.stride_terms.is_empty()
}

/// The entry `x[d] + c` of a list, as a term of the one coordinate `x[0]`.
fn entry_of(w: &WordData, d: u64) -> (r: Option<WordData>) {
    if w.index.terms.len() != 1 || w.index.terms[0].0 != 1 || !w.index.stride_terms.is_empty() {
        return None;
    }
    match &w.index.terms[0].1 {
        VarData::Dim(x) => {
            if *x != d {
                return None;
            }
        },
        _ => {
            return None;
        },
    }
    let mut r = copy_word_term(w);
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    terms.push((1, VarData::Dim(0)));
    r.index = LinearData { constant: w.index.constant, terms, stride_terms: Vec::new() };
    Some(r)
}

/// How guard `g` proposes to find coordinate `d`, among `up` owners if it names a list.
fn proposed(g: &AffineData, d: u64, up: &LinearData) -> (r: Option<FoundData>) {
    if !g.linear.stride_terms.is_empty() {
        return None;
    }
    let mut mine: i64 = 0;
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut i: usize = 0;
    while i < g.linear.terms.len()
        decreases g.linear.terms.len() - i,
    {
        let c = g.linear.terms[i].0;
        match &g.linear.terms[i].1 {
            VarData::Dim(x) => {
                if *x == d {
                    mine = c;
                } else if *x < d {
                    terms.push((c, VarData::Dim(*x)));
                }
            },
            VarData::Param(p) => {
                terms.push((c, VarData::Param(*p)));
            },
            _ => {
                return None;
            },
        }
        i += 1;
    }
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let mut list: Option<WordData> = None;
    let mut i: usize = 0;
    while i < g.words.len()
        decreases g.words.len() - i,
    {
        let (c, w) = (g.words[i].0, &g.words[i].1);
        if index_below(&w.index, d) {
            words.push((c, copy_word_term(w)));
        } else if c == -1 && list.is_none() {
            list = entry_of(w, d);
            if list.is_none() {
                return None;
            }
        } else {
            return None;
        }
        i += 1;
    }
    let of = AffineData {
        linear: LinearData { constant: g.linear.constant, terms, stride_terms: Vec::new() },
        words,
    };
    match list {
        Some(list) => {
            if mine != 0 {
                return None;
            }
            Some(FoundData::Owner { of, list, up: copy_linear_term(up) })
        },
        None => {
            if mine >= 0 {
                return None;
            }
            Some(FoundData::Quotient { per: 0i64.checked_sub(mine)?, of })
        },
    }
}

// ---------------------------------------------------------------- One coordinate
/// The place reads the coordinates before `d` alone, and a list's length the parameters.
fn check_reads_below(f: &FoundData, d: u64) -> (ok: bool)
    ensures
        ok ==> f.reads_below(d as int),
{
    proof {
        reveal(FoundData::reads_below);
    }
    match f {
        FoundData::Quotient { per, of } => *per > 0 && affine_below(of, d),
        FoundData::Owner { of, up, .. } => affine_below(of, d) && linear_below(up, 0),
    }
}

/// A way to find coordinate `d` that is right wherever `p` stands, from one of `guards`.
fn find_coordinate(
    p: &mut PointPremises,
    pre: &Vec<AssertData>,
    guards: &Vec<AffineData>,
    d: u64,
    up: &LinearData,
) -> (r: Option<FoundData>)
    requires
        old(p).ok() && d < old(p).rank,
        forall|x: At| #[trigger] (old(p).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
        r matches Some(f) ==> f.reads_below(d as int) && forall|x: At| #[trigger]
            (final(p).when@)(x) ==> f.says(d as int, x),
{
    // Every guard is tried by what is known before one is tried with more facts: a wrong one costs
    // little then.
    let ghost before = *p;
    if let Some(f) = find_coordinate_by(p, pre, guards, d, up, false) {
        return Some(f);
    }
    let ghost between = *p;
    let r = find_coordinate_by(p, pre, guards, d, up, true);
    proof {
        lemma_grows(before, between, *p);
    }
    r
}

/// The same, by what is known, or (`hard`) with more facts read and in cases.
fn find_coordinate_by(
    p: &mut PointPremises,
    pre: &Vec<AssertData>,
    guards: &Vec<AffineData>,
    d: u64,
    up: &LinearData,
    hard: bool,
) -> (r: Option<FoundData>)
    requires
        old(p).ok() && d < old(p).rank,
        forall|x: At| #[trigger] (old(p).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
        r matches Some(f) ==> f.reads_below(d as int) && forall|x: At| #[trigger]
            (final(p).when@)(x) ==> f.says(d as int, x),
{
    let mut i: usize = 0;
    while i < guards.len()
        invariant
            p.ok() && old(p).grows(*p) && d < p.rank,
            forall|x: At| #[trigger] (p.when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
        decreases guards@.len() - i,
    {
        if let Some(f) = proposed(&guards[i], d, up) {
            if check_reads_below(&f, d) {
                if let Some(gs) = says_gaps(&f, d, p.rank, p.params) {
                    let ghost before = *p;
                    let ok = surely_each(p, pre, &gs, hard);
                    proof {
                        lemma_grows(*old(p), before, *p);
                    }
                    if ok {
                        proof {
                            assert forall|x: At| #[trigger] (p.when@)(x) implies f.says(
                                d as int,
                                x,
                            ) by {
                                lemma_stands(*p, x);
                            }
                        }
                        return Some(f);
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// A list of owners never falls, wherever the facts hold.
fn check_grows(ps: &Vec<Ivl>, pre: &Vec<AssertData>, f: &FoundData, used: &mut Vec<usize>) -> (ok:
    bool)
    requires
        f matches FoundData::Owner { up, .. } ==> linear_dims_below(up.den(), 0),
    ensures
        ok ==> forall|x: At| #[trigger] given(ps@, pre@, x) ==> f.grows(x.m, x.args),
{
    let (list, up) = match f {
        FoundData::Quotient { .. } => return true,
        FoundData::Owner { list, up, .. } => (list, up),
    };
    let ghost when = |x: At|
        given(ps@, pre@, x) && x.pt.len() == 1 && (owners(*up, x.args) matches Some(n) && 0
            <= x.pt[0] < n);
    let mut p = match PointPremises::begin(1, ps, Ghost(when)) {
        Some(p) => p,
        None => return false,
    };
    let inside = below_gaps(0, up, 1);
    proof {
        assert forall|x: At| #[trigger] (p.when@)(x) implies all_hold(inside@, x) by {
            coral_plan_analysis::coverage::lemma_linear_prefix(
                x.args,
                x.pt,
                Seq::empty(),
                up.den(),
                0,
            );
        }
        assert(all_known(inside@, 1, p.params as int));
    }
    hold_all(&mut p, &inside);
    let gs = grows_gap(list);
    assert(all_known(gs@, 1, p.params as int));
    ask_of(&mut p, &gs);
    p.take_facts(pre);
    if !surely_all(&mut p, pre, &gs) {
        return false;
    }
    proof {
        assert forall|x: At| #[trigger] given(ps@, pre@, x) implies f.grows(x.m, x.args) by {
            reveal(list_grows);
            assert forall|s: int|
                #![trigger list_entry(*list, x.m, x.args, s)]
                (owners(*up, x.args) matches Some(n) && 0 <= s < n) implies (list_entry(
                *list,
                x.m,
                x.args,
                s,
            ) matches Some(a) && list_entry(*list, x.m, x.args, s + 1) matches Some(b) && a
                <= b) by {
                let y = At { pt: seq![s], ..x };
                assert(given(ps@, pre@, y));
                assert((p.when@)(y));
                assert(all_hold(gs@, y));
                assert(y.pt[0] == s);
            }
        }
    }
    p.tell_read(used);
    true
}

// ---------------------------------------------------------------- At a point of the view
/// `w` as a rule whose coordinates are found by `fs`.
// verus-lint: allow(no-new-open-spec): one value
pub open spec fn rule_of(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    w: PointsWanted,
    fs: Seq<FoundData>,
) -> PointsRule {
    PointsRule { w, fs, ps, pre }
}

/// What is asked for has as many coordinates as bounds, three at least.
// verus-lint: allow(no-new-open-spec): the shape that each program of this file reads
pub open spec fn boxed(w: PointsWantedData<'_>) -> bool {
    w.view.rank == w.view.bounds@.len() && w.view.rank >= 3
}

/// The view's parts, denoted.
proof fn lemma_view_parts(w: PointsWantedData<'_>)
    ensures
        w.den().view.rank == w.view.rank && w.den().view.bounds == linears_den(w.view.bounds@)
            && w.den().view.guards == affines_den(w.view.guards@),
{
    reveal(ViewData::den);
}

/// Every guard of the list holds wherever the caller stands, and is known from now on.
fn hold_guards(p: &mut PointPremises, guards: &Vec<AffineData>, own: &Vec<LinearData>)
    requires
        old(p).ok(),
        places_known(own@, old(p).rank as int, old(p).params as int),
        forall|x: At| x.pt.len() == old(p).rank ==> (#[trigger] place_at(own@, x)).pt == x.pt,
        forall|x: At| #[trigger]
            (old(p).when@)(x) ==> guards_hold(x.m, x.args, x.pt, affines_den(guards@)),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
{
    proof {
        reveal(term_holds);
    }
    let mut g: usize = 0;
    while g < guards.len()
        invariant
            p.ok() && old(p).grows(*p),
            places_known(own@, p.rank as int, p.params as int),
            forall|x: At| x.pt.len() == p.rank ==> (#[trigger] place_at(own@, x)).pt == x.pt,
            forall|x: At| #[trigger]
                (p.when@)(x) ==> guards_hold(x.m, x.args, x.pt, affines_den(guards@)),
        decreases guards@.len() - g,
    {
        proof {
            reveal(term_holds);
        }
        proof {
            assert forall|x: At| #[trigger] (p.when@)(x) implies (term_at(
                guards@[g as int],
                own@,
                x,
            ) matches Some(v) && v >= 0) by {
                lemma_stands(*p, x);
                assert(place_at(own@, x).pt == x.pt);
                assert(affines_den(guards@)[g as int] == guards@[g as int].den());
                assert(eval_affine(x.m, x.args, x.pt, affines_den(guards@)[g as int]) is Some);
            }
        }
        let ghost before = *p;
        p.hold(&guards[g], own);
        proof {
            lemma_grows(*old(p), before, *p);
        }
        g += 1;
    }
}

/// Every guard of the list follows wherever the caller stands.
fn surely_guards(p: &mut PointPremises, pre: &Vec<AssertData>, guards: &Vec<AffineData>) -> (ok:
    bool)
    requires
        old(p).ok(),
        forall|x: At| #[trigger] (old(p).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
        ok ==> forall|x: At| #[trigger]
            (final(p).when@)(x) ==> guards_hold(x.m, x.args, x.pt, affines_den(guards@)),
{
    let mut g: usize = 0;
    while g < guards.len()
        invariant
            g <= guards@.len(),
            p.ok() && old(p).grows(*p),
            forall|x: At| #[trigger] (p.when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
            forall|x: At, k: int|
                #![trigger (p.when@)(x), guards@[k]]
                (p.when@)(x) && 0 <= k < g ==> (eval_affine(
                    x.m,
                    x.args,
                    x.pt,
                    guards@[k].den(),
                ) matches Some(v) && v >= 0),
        decreases guards@.len() - g,
    {
        let ghost before = *p;
        let gs = not_negative_gap(&guards[g], p.rank);
        assert(all_known(gs@, p.rank as int, p.params as int));
        let ok = surely_all(p, pre, &gs);
        proof {
            lemma_grows(*old(p), before, *p);
        }
        if !ok {
            return false;
        }
        proof {
            assert forall|x: At, k: int|
                #![trigger (p.when@)(x), guards@[k]]
                (p.when@)(x) && 0 <= k < g + 1 implies (eval_affine(
                x.m,
                x.args,
                x.pt,
                guards@[k].den(),
            ) matches Some(v) && v >= 0) by {
                assert((before.when@)(x));
                if k == g {
                    lemma_stands(*p, x);
                    assert(all_hold(gs@, x));
                }
            }
        }
        g += 1;
    }
    proof {
        assert forall|x: At| #[trigger] (p.when@)(x) implies guards_hold(
            x.m,
            x.args,
            x.pt,
            affines_den(guards@),
        ) by {
            assert forall|k: int|
                #![trigger eval_affine(x.m, x.args, x.pt, affines_den(guards@)[k])]
                0 <= k < guards@.len() implies match eval_affine(
                x.m,
                x.args,
                x.pt,
                affines_den(guards@)[k],
            ) {
                Some(v) => v >= 0,
                None => false,
            } by {
                assert(affines_den(guards@)[k] == guards@[k].den());
                assert(eval_affine(x.m, x.args, x.pt, guards@[k].den()) is Some);
            }
        }
    }
    true
}

/// The words of the guards are in question from now on.
fn ask_guards(p: &mut PointPremises, guards: &Vec<AffineData>, own: &Vec<LinearData>)
    requires
        old(p).ok(),
        places_known(own@, old(p).rank as int, old(p).params as int),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
{
    let mut g: usize = 0;
    while g < guards.len()
        invariant
            p.ok() && old(p).grows(*p),
            places_known(own@, p.rank as int, p.params as int),
        decreases guards@.len() - g,
    {
        let ghost before = *p;
        p.want(&guards[g], own);
        proof {
            lemma_grows(*old(p), before, *p);
        }
        g += 1;
    }
}

/// The point lies in the box: known from now on.
fn hold_box(p: &mut PointPremises, bounds: &Vec<LinearData>)
    requires
        old(p).ok() && old(p).rank == bounds@.len(),
        forall|x: At| #[trigger]
            (old(p).when@)(x) ==> in_box(x.args, x.pt, bounds@.len(), linears_den(bounds@)),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
{
    let mut d: usize = 0;
    while d < bounds.len()
        invariant
            p.ok() && old(p).grows(*p) && p.rank == bounds@.len(),
            forall|x: At| #[trigger]
                (p.when@)(x) ==> in_box(x.args, x.pt, bounds@.len(), linears_den(bounds@)),
        decreases bounds@.len() - d,
    {
        let gs = below_gaps(d as u64, &bounds[d], p.rank);
        proof {
            assert forall|x: At| #[trigger] (p.when@)(x) implies all_hold(gs@, x) by {
                assert(linears_den(bounds@)[d as int] == bounds@[d as int].den());
                assert(eval_linear(x.args, x.pt, linears_den(bounds@)[d as int]) is Some);
            }
            assert(all_known(gs@, p.rank as int, p.params as int));
        }
        let ghost before = *p;
        hold_all(p, &gs);
        proof {
            lemma_grows(*old(p), before, *p);
        }
        d += 1;
    }
}

/// The point lies in the box: it follows.
fn surely_box(p: &mut PointPremises, pre: &Vec<AssertData>, bounds: &Vec<LinearData>) -> (ok: bool)
    requires
        old(p).ok() && old(p).rank == bounds@.len(),
        forall|x: At| #[trigger] (old(p).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
        ok ==> forall|x: At| #[trigger]
            (final(p).when@)(x) ==> in_box(x.args, x.pt, bounds@.len(), linears_den(bounds@)),
{
    let mut d: usize = 0;
    while d < bounds.len()
        invariant
            d <= bounds@.len(),
            forall|x: At| #[trigger] (p.when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
            p.ok() && old(p).grows(*p) && p.rank == bounds@.len(),
            forall|x: At, k: int|
                #![trigger (p.when@)(x), bounds@[k]]
                (p.when@)(x) && 0 <= k < d ==> (eval_linear(
                    x.args,
                    x.pt,
                    bounds@[k].den(),
                ) matches Some(v) && 0 <= x.pt[k] < v),
        decreases bounds@.len() - d,
    {
        let gs = below_gaps(d as u64, &bounds[d], p.rank);
        assert(all_known(gs@, p.rank as int, p.params as int));
        let ghost before = *p;
        let ok = surely_all(p, pre, &gs);
        proof {
            lemma_grows(*old(p), before, *p);
        }
        if !ok {
            return false;
        }
        proof {
            assert forall|x: At, k: int|
                #![trigger (p.when@)(x), bounds@[k]]
                (p.when@)(x) && 0 <= k < d + 1 implies (eval_linear(
                x.args,
                x.pt,
                bounds@[k].den(),
            ) matches Some(v) && 0 <= x.pt[k] < v) by {
                assert((before.when@)(x));
                lemma_stands(*p, x);
                assert(all_hold(gs@, x));
            }
        }
        d += 1;
    }
    proof {
        assert forall|x: At| #[trigger] (p.when@)(x) implies in_box(
            x.args,
            x.pt,
            bounds@.len(),
            linears_den(bounds@),
        ) by {
            lemma_stands(*p, x);
            assert forall|k: int|
                #![trigger eval_linear(x.args, x.pt, linears_den(bounds@)[k])]
                0 <= k < bounds@.len() implies match eval_linear(
                x.args,
                x.pt,
                linears_den(bounds@)[k],
            ) {
                Some(b) => 0 <= x.pt[k] < b,
                None => false,
            } by {
                assert(linears_den(bounds@)[k] == bounds@[k].den());
                assert(eval_linear(x.args, x.pt, bounds@[k].den()) is Some);
            }
        }
    }
    true
}

/// **How each coordinate after the element is found**, at every point of the view; and the member
/// there is below the count.
fn find_at_points(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    w: &PointsWantedData<'_>,
    used: &mut Vec<usize>,
) -> (r: Option<Vec<FoundData>>)
    requires
        boxed(*w),
    ensures
        r matches Some(fs) ==> {
            &&& fs@.len() + 3 == w.view.rank
            &&& forall|k: int| 0 <= k < fs@.len() ==> (#[trigger] fs@[k]).reads_below(3 + k)
            &&& rule_of(ps@, pre@, w.den(), fs@).says()
            &&& rule_of(ps@, pre@, w.den(), fs@).loads()
        },
{
    proof {
        reveal(found_to);
    }
    let v = w.view;
    let rank = v.bounds.len();
    let ghost r0 = rule_of(ps@, pre@, w.den(), Seq::empty());
    proof {
        lemma_view_parts(*w);
    }
    let own = own_places(rank);
    let mut p = PointPremises::begin(rank, ps, Ghost(|x: At| r0.at_point(x)))?;
    hold_box(&mut p, &v.bounds);
    hold_guards(&mut p, &v.guards, &own);
    p.want(w.members, &own);
    ask_guards(&mut p, w.loads, &own);
    p.take_facts(pre);
    if !surely_values(&mut p, w.loads, &own) {
        return None;
    }
    proof {
        assert forall|x: At, l: int|
            #![trigger r0.at_point(x), r0.w.loads[l]]
            r0.at_point(x) && 0 <= l < r0.w.loads.len() implies eval_affine(
            x.m,
            x.args,
            x.pt,
            r0.w.loads[l],
        ) is Some by {
            assert((p.when@)(x));
            assert(r0.w.loads[l] == w.loads@[l].den());
        }
    }
    let mut fs: Vec<FoundData> = Vec::new();
    while fs.len() + 3 < rank
        invariant
            rank == v.bounds@.len() && v == w.view && p.rank == rank,
            fs@.len() + 3 <= rank,
            p.ok() && p.when@ == (|x: At| r0.at_point(x)),
            r0 == rule_of(ps@, pre@, w.den(), Seq::empty()),
            forall|x: At, l: int|
                #![trigger r0.at_point(x), r0.w.loads[l]]
                r0.at_point(x) && 0 <= l < r0.w.loads.len() ==> eval_affine(
                    x.m,
                    x.args,
                    x.pt,
                    r0.w.loads[l],
                ) is Some,
            forall|k: int| 0 <= k < fs@.len() ==> (#[trigger] fs@[k]).reads_below(3 + k),
            forall|x: At, k: int|
                #![trigger r0.at_point(x), fs@[k]]
                r0.at_point(x) && 0 <= k < fs@.len() ==> fs@[k].says(3 + k, x),
        decreases rank - fs@.len(),
    {
        proof {
            reveal(found_to);
        }
        let d = fs.len() + 3;
        let ghost old_fs = fs@;
        // The pinned coordinate is found by the pin's own guards: another one, such as that of the
        // token that stores, may fix it at the points and leave the other items without it.
        let guards = match w.pin {
            Some(pin) if d == 3 => &pin.guards,
            _ => &v.guards,
        };
        let f = find_coordinate(&mut p, pre, guards, d as u64, &v.bounds[d])?;
        fs.push(f);
        proof {
            assert forall|x: At, k: int|
                #![trigger r0.at_point(x), fs@[k]]
                r0.at_point(x) && 0 <= k < fs@.len() implies fs@[k].says(3 + k, x) by {
                assert((p.when@)(x));
                if k < old_fs.len() {
                    assert(fs@[k] == old_fs[k]);
                }
            }
            assert forall|k: int| 0 <= k < fs@.len() implies (#[trigger] fs@[k]).reads_below(
                3 + k,
            ) by {
                if k < old_fs.len() {
                    assert(fs@[k] == old_fs[k]);
                }
            }
        }
    }
    let below = below_count_gaps(1, w.members, rank);
    assert(all_known(below@, p.rank as int, p.params as int));
    if !surely_all(&mut p, pre, &below) {
        return None;
    }
    proof {
        let r = rule_of(ps@, pre@, w.den(), fs@);
        assert(r.loads()) by {
            reveal(PointsRule::loads);
            assert forall|x: At, l: int|
                #![trigger r.at_point(x), r.w.loads[l]]
                r.at_point(x) && 0 <= l < r.w.loads.len() implies eval_affine(
                x.m,
                x.args,
                x.pt,
                r.w.loads[l],
            ) is Some by {
                assert(r0.at_point(x));
            }
        }
        reveal(PointsRule::says);
        assert forall|x: At| #[trigger] r.at_point(x) implies found_to(r.fs, r.fs.len() as int, x)
            && (eval_affine(x.m, x.args, x.pt, r.w.members) matches Some(c) && x.pt[1] < c) by {
            assert(r0.at_point(x));
            assert((p.when@)(x));
            assert(all_hold(below@, x));
        }
    }
    p.tell_read(used);
    Some(fs)
}

// ---------------------------------------------------------------- The pinned coordinate
/// At a value of the pin where its guards hold, it is what `f` says: `PointsRule::pin_found`.
fn check_pin_found(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    w: &PointsWantedData<'_>,
    pin: &PinData,
    f: &FoundData,
    used: &mut Vec<usize>,
    Ghost(r): Ghost<PointsRule>,
) -> (ok: bool)
    requires
        r.w == w.den() && r.ps == ps@ && r.pre == pre@ && r.fs.len() >= 1 && r.fs[0] == *f,
        r.w.pin.get() == Some(pin.den()),
        w.items.words@.len() == 0 && linear_dims_below(w.items.linear.den(), 0),
        linear_dims_below(pin.count.den(), 0),
    ensures
        ok ==> r.pin_found(),
{
    let ghost p0 = pin.den();
    proof {
        reveal(PointsRule::at_pin);
    }
    let mut p = match PointPremises::begin(4, ps, Ghost(|x: At| r.at_pin(p0, x))) {
        Some(p) => p,
        None => return false,
    };
    let items = below_gaps(0, &w.items.linear, 4);
    let values = below_gaps(3, &pin.count, 4);
    proof {
        assert(p0.guards == affines_den(pin.guards@) && p0.count == pin.count.den());
        assert forall|x: At| #[trigger] (p.when@)(x) implies all_hold(items@, x) && all_hold(
            values@,
            x,
        ) by {
            coral_plan_analysis::coverage::lemma_linear_prefix(
                x.args,
                x.pt,
                Seq::empty(),
                w.items.linear.den(),
                0,
            );
            coral_plan_analysis::coverage::lemma_linear_prefix(
                x.args,
                x.pt,
                Seq::empty(),
                pin.count.den(),
                0,
            );
            reveal_with_fuel(sum_words, 1);
        }
        assert(all_known(items@, 4, p.params as int) && all_known(values@, 4, p.params as int));
    }
    hold_all(&mut p, &items);
    hold_all(&mut p, &values);
    let own = own_places(4);
    hold_guards(&mut p, &pin.guards, &own);
    let gs = match says_gaps(f, 3, 4, p.params) {
        Some(gs) => gs,
        None => return false,
    };
    ask_of(&mut p, &gs);
    p.take_facts(pre);
    if !surely_all(&mut p, pre, &gs) {
        return false;
    }
    proof {
        reveal(PointsRule::pin_found);
        assert forall|x: At| #[trigger] r.at_pin(p0, x) implies r.fs[0].says(3, x) by {
            assert((p.when@)(x));
            lemma_stands(p, x);
            assert(all_hold(gs@, x));
        }
    }
    p.tell_read(used);
    true
}

// ---------------------------------------------------------------- From an item to a point
/// There is a next coordinate wherever the caller stands.
fn check_reaches(p: &mut PointPremises, pre: &Vec<AssertData>, f: &FoundData) -> (ok: bool)
    requires
        old(p).ok(),
        forall|x: At| #[trigger] (old(p).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
        ok ==> forall|x: At| #[trigger] (final(p).when@)(x) ==> f.reaches(x),
{
    let gs = match reaches_gaps(f, p.rank, p.params) {
        Some(gs) => gs,
        None => return false,
    };
    let ghost a = *p;
    ask_of(p, &gs);
    let ghost b = *p;
    p.take_facts(pre);
    let ghost c = *p;
    let ok = surely_all(p, pre, &gs);
    proof {
        lemma_grows(a, b, c);
        lemma_grows(a, c, *p);
        if ok {
            assert forall|x: At| #[trigger] (p.when@)(x) implies f.reaches(x) by {
                lemma_stands(*p, x);
            }
        }
    }
    ok
}

/// What `f` says of coordinate `d` holds wherever the caller stands, and is known from now on.
fn hold_says(p: &mut PointPremises, f: &FoundData, d: usize)
    requires
        old(p).ok() && d < old(p).rank,
        forall|x: At| #[trigger] (old(p).when@)(x) ==> f.says(d as int, x),
    ensures
        final(p).ok() && old(p).grows(*final(p)),
{
    if let Some(gs) = says_gaps(f, d as u64, p.rank, p.params) {
        proof {
            assert forall|x: At| #[trigger] (p.when@)(x) implies all_hold(gs@, x) by {
                lemma_stands(*p, x);
            }
        }
        hold_all(p, &gs);
    }
}

/// The program's shape of `r`, for the walk.
// verus-lint: allow(no-new-open-spec): the shape that each program of this file reads
pub open spec fn walks(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    w: PointsWantedData<'_>,
    fs: Seq<FoundData>,
    r: PointsRule,
) -> bool {
    &&& r == rule_of(ps, pre, w.den(), fs)
    &&& boxed(w) && fs.len() + 3 == w.view.rank && r.shaped()
    &&& w.pin matches Some(p) ==> fs.len() >= 1
}

/// The item's own coordinate and its pinned one, and what is known of them:
/// `PointsRule::pin_there`.
fn walk_to_item(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    w: &PointsWantedData<'_>,
    fs: &Vec<FoundData>,
    own: &Vec<LinearData>,
    Ghost(r): Ghost<PointsRule>,
) -> (e: Option<PointPremises>)
    requires
        walks(ps@, pre@, *w, fs@, r),
        own@.len() == w.view.rank,
        forall|params: int|
            0 <= params ==> #[trigger] places_known(own@, w.view.rank as int, params),
        forall|x: At| x.pt.len() == w.view.rank ==> (#[trigger] place_at(own@, x)).pt == x.pt,
    ensures
        e matches Some(p) ==> p.ok() && p.when@ == (|x: At| r.at_pinned_item(x)) && p.rank
            == w.view.rank && r.pin_there() && (w.pin is Some ==> forall|x: At| #[trigger]
            r.at_item(x) ==> fs@[0].reaches(x)),
{
    let rank = w.view.bounds.len();
    proof {
        lemma_view_parts(*w);
    }
    let ghost at_item = |x: At| r.at_item(x);
    let mut e = PointPremises::begin(rank, ps, Ghost(at_item))?;
    let items = below_gaps(0, &w.items.linear, rank);
    proof {
        reveal(PointsRule::shaped);
        assert forall|x: At| #[trigger] (e.when@)(x) implies all_hold(items@, x) by {
            coral_plan_analysis::coverage::lemma_linear_prefix(
                x.args,
                x.pt,
                Seq::empty(),
                w.items.linear.den(),
                0,
            );
            reveal_with_fuel(sum_words, 1);
        }
        assert(all_known(items@, rank as int, e.params as int));
    }
    hold_all(&mut e, &items);
    match w.pin {
        None => {
            proof {
                reveal(PointsRule::pin_there);
                coral_spec::execution::memory::lemma_no_pin();
                assert forall|x: At| #[trigger] r.at_pinned_item(x) implies (e.when@)(x) by {}
            }
            e.narrow(Ghost(|x: At| r.at_pinned_item(x)));
        },
        Some(pin) => {
            if !check_reaches(&mut e, pre, &fs[0]) {
                return None;
            }
            proof {
                coral_spec::execution::memory::lemma_pinned(pin.den());
                assert forall|x: At| #[trigger] r.at_item(x) implies fs@[0].reaches(x) by {
                    assert((e.when@)(x));
                }
            }
            e.narrow(Ghost(|x: At| r.at_pinned_item(x)));
            hold_says(&mut e, &fs[0], 3);
            ask_guards(&mut e, &pin.guards, own);
            e.take_facts(pre);
            let values = below_gaps(3, &pin.count, rank);
            assert(all_known(values@, rank as int, e.params as int));
            if !surely_all(&mut e, pre, &values) || !surely_guards(&mut e, pre, &pin.guards) {
                return None;
            }
            proof {
                reveal(PointsRule::pin_there);
                let p0 = pin.den();
                assert(p0.guards == affines_den(pin.guards@) && p0.count == pin.count.den());
                assert forall|x: At| #[trigger] r.at_pinned_item(x) implies 0 <= x.pt[3]
                    < pin_count(x.args, p0) && guards_hold(x.m, x.args, x.pt, p0.guards) by {
                    assert((e.when@)(x));
                    assert(all_hold(values@, x));
                    coral_plan_analysis::coverage::lemma_linear_prefix(
                        x.args,
                        x.pt,
                        Seq::empty(),
                        pin.count.den(),
                        0,
                    );
                }
            }
        },
    }
    Some(e)
}

/// The first stage at which the element is asked for: behind the pinned coordinate, if there is
/// one.
// verus-lint: allow(no-new-open-spec): one number
pub open spec fn first_stage(w: PointsWanted) -> int {
    if w.pin.get() is Some {
        1
    } else {
        0
    }
}

/// At an element that is asked for the member is below the count, and the live terms are 0 or more.
proof fn lemma_stage_asked(r: PointsRule, n: int, x: At)
    requires
        r.finds_pin() && r.at_stage(n, x) && r.at_pinned_item(x),
        r.w.element(x.m, x.args, x.pt[0], x.pt[1], x.pt[2]),
    ensures
        eval_affine(x.m, x.args, x.pt, r.w.members) matches Some(c) && 0 <= x.pt[1] < c,
        0 <= x.pt[2] < r.w.len,
        guards_hold(x.m, x.args, x.pt, r.w.live),
{
    reveal(PointsWanted::stores);
    assert(r.item_term(r.w.members) && forall|l: int|
        0 <= l < r.w.live.len() ==> r.item_term(#[trigger] r.w.live[l])) by {
        reveal(PointsRule::shaped);
    }
    lemma_item_term(r, r.w.members, x);
    assert forall|l: int|
        #![trigger eval_affine(x.m, x.args, x.pt, r.w.live[l])]
        0 <= l < r.w.live.len() implies match eval_affine(x.m, x.args, x.pt, r.w.live[l]) {
        Some(v) => v >= 0,
        None => false,
    } by {
        lemma_item_term(r, r.w.live[l], x);
    }
}

/// **From an item to a point of its elements**: the count and the live terms have values, each next
/// coordinate is there, and at the end the box and every guard hold.
fn walk_to_point(
    pre: &Vec<AssertData>,
    w: &PointsWantedData<'_>,
    fs: &Vec<FoundData>,
    own: &Vec<LinearData>,
    e: PointPremises,
    used: &mut Vec<usize>,
    Ghost(r): Ghost<PointsRule>,
) -> (ok: bool)
    requires
        r.w == w.den() && r.pre == pre@ && r.fs == fs@,
        boxed(*w) && fs@.len() + 3 == w.view.rank && r.finds_pin(),
        w.pin is Some ==> fs@.len() >= 1,
        own@.len() == w.view.rank,
        forall|params: int|
            0 <= params ==> #[trigger] places_known(own@, w.view.rank as int, params),
        forall|x: At| x.pt.len() == w.view.rank ==> (#[trigger] place_at(own@, x)).pt == x.pt,
        e.ok() && e.when@ == (|x: At| r.at_pinned_item(x)) && e.rank == w.view.rank,
    ensures
        ok ==> r.counts() && r.there() && forall|n: int, x: At|
            first_stage(r.w) <= n < fs@.len() && #[trigger] r.at_stage(n, x) ==> fs@[n].reaches(x),
{
    proof {
        reveal(found_to);
    }
    let rank = w.view.bounds.len();
    let mut e = e;
    proof {
        lemma_view_parts(*w);
        lemma_no_pin();
        if w.pin is Some {
            lemma_pinned(w.pin->Some_0.den());
        }
        assert(r.w.pin.get() is Some <==> w.pin is Some);
    }
    e.want(w.members, own);
    ask_guards(&mut e, w.live, own);
    e.take_facts(pre);
    let count = not_negative_gap(w.members, rank);
    assert(all_known(count@, rank as int, e.params as int));
    if !surely_all(&mut e, pre, &count) || !surely_values(&mut e, w.live, own) {
        return false;
    }
    proof {
        reveal(PointsRule::counts);
        assert forall|x: At| #[trigger] r.at_pinned_item(x) implies {
            &&& eval_affine(x.m, x.args, x.pt, r.w.members) matches Some(c) && c >= 0
            &&& forall|l: int|
                0 <= l < r.w.live.len() ==> eval_affine(
                    x.m,
                    x.args,
                    x.pt,
                    #[trigger] r.w.live[l],
                ) is Some
        } by {
            assert((e.when@)(x));
            assert(all_hold(count@, x));
            assert forall|l: int| 0 <= l < r.w.live.len() implies eval_affine(
                x.m,
                x.args,
                x.pt,
                #[trigger] r.w.live[l],
            ) is Some by {
                assert(r.w.live[l] == w.live@[l].den());
            }
        }
    }
    let mut k: usize = if w.pin.is_some() {
        1
    } else {
        0
    };
    let ghost k0 = k as int;
    proof {
        assert forall|x: At| #[trigger] r.at_stage(k0, x) implies r.at_pinned_item(x) by {
            if w.pin is Some {
                assert(r.fs[0].says(3int + 0, x));
            }
        }
    }
    e.narrow(Ghost(|x: At| r.at_stage(k0, x)));
    let members = below_count_gaps(1, w.members, rank);
    let len = match i64_of(w.len) {
        Some(l) => number(l),
        None => return false,
    };
    let elements = below_gaps(2, &len, rank);
    proof {
        assert(all_known(members@, rank as int, e.params as int) && all_known(
            elements@,
            rank as int,
            e.params as int,
        ));
        assert forall|x: At| #[trigger] (e.when@)(x) implies all_hold(members@, x) && all_hold(
            elements@,
            x,
        ) && guards_hold(x.m, x.args, x.pt, affines_den(w.live@)) by {
            assert(r.at_stage(k0, x));
            assert(r.at_pinned_item(x));
            lemma_const_at(x.args, x.pt, w.len as int);
            lemma_stage_asked(r, k0, x);
        }
    }
    hold_all(&mut e, &members);
    hold_all(&mut e, &elements);
    hold_guards(&mut e, w.live, own);
    while k < fs.len()
        invariant
            k0 <= k <= fs@.len() && k0 == first_stage(r.w),
            e.ok() && e.when@ == (|x: At| r.at_stage(k as int, x)) && e.rank == rank && rank
                == fs@.len() + 3,
            r.w == w.den() && r.pre == pre@ && r.fs == fs@,
            forall|n: int, x: At| k0 <= n < k && #[trigger] r.at_stage(n, x) ==> fs@[n].reaches(x),
        decreases fs@.len() - k,
    {
        proof {
            reveal(found_to);
        }
        if !check_reaches(&mut e, pre, &fs[k]) {
            return false;
        }
        proof {
            assert forall|n: int, x: At|
                k0 <= n < k + 1 && #[trigger] r.at_stage(n, x) implies fs@[n].reaches(x) by {
                if n == k {
                    assert((e.when@)(x));
                }
            }
            assert forall|x: At| #[trigger] r.at_stage(k + 1, x) implies r.at_stage(k as int, x)
                && r.fs[k as int].says(3 + k, x) by {}
        }
        e.narrow(Ghost(|x: At| r.at_stage(k + 1, x)));
        hold_says(&mut e, &fs[k], 3 + k);
        k += 1;
    }
    ask_guards(&mut e, &w.view.guards, own);
    e.take_facts(pre);
    if !surely_box(&mut e, pre, &w.view.bounds) || !surely_guards(&mut e, pre, &w.view.guards) {
        return false;
    }
    proof {
        reveal(PointsRule::there);
        assert forall|x: At| #[trigger] r.at_stage(r.fs.len() as int, x) implies point_ok(
            x.m,
            x.args,
            r.w.view,
            x.pt,
        ) by {
            assert((e.when@)(x));
        }
    }
    e.tell_read(used);
    true
}

/// `x`, if it is a whole number of the plan's kind.
fn i64_of(x: u64) -> (r: Option<i64>)
    ensures
        r matches Some(y) ==> y == x,
{
    if x <= i64::MAX as u64 {
        Some(x as i64)
    } else {
        None
    }
}

/// Every term of the list has a value wherever the caller stands.
fn surely_values(p: &mut PointPremises, terms: &Vec<AffineData>, own: &Vec<LinearData>) -> (ok:
    bool)
    requires
        old(p).ok(),
        places_known(own@, old(p).rank as int, old(p).params as int),
        forall|x: At| x.pt.len() == old(p).rank ==> (#[trigger] place_at(own@, x)).pt == x.pt,
    ensures
        final(p).ok() && old(p).grows(*final(p)),
        ok ==> forall|x: At, k: int|
            #![trigger (final(p).when@)(x), terms@[k]]
            (final(p).when@)(x) && 0 <= k < terms@.len() ==> eval_affine(
                x.m,
                x.args,
                x.pt,
                terms@[k].den(),
            ) is Some,
{
    let mut g: usize = 0;
    while g < terms.len()
        invariant
            g <= terms@.len(),
            p.ok() && old(p).grows(*p),
            places_known(own@, p.rank as int, p.params as int),
            forall|x: At| x.pt.len() == p.rank ==> (#[trigger] place_at(own@, x)).pt == x.pt,
            forall|x: At, k: int|
                #![trigger (p.when@)(x), terms@[k]]
                (p.when@)(x) && 0 <= k < g ==> eval_affine(
                    x.m,
                    x.args,
                    x.pt,
                    terms@[k].den(),
                ) is Some,
        decreases terms@.len() - g,
    {
        let ghost before = *p;
        let ok = p.surely_value(&terms[g], own);
        proof {
            lemma_grows(*old(p), before, *p);
        }
        if !ok {
            return false;
        }
        proof {
            assert forall|x: At, k: int|
                #![trigger (p.when@)(x), terms@[k]]
                (p.when@)(x) && 0 <= k < g + 1 implies eval_affine(
                x.m,
                x.args,
                x.pt,
                terms@[k].den(),
            ) is Some by {
                assert((before.when@)(x));
                if k == g {
                    lemma_stands(*p, x);
                    assert(place_at(own@, x).pt == x.pt);
                    assert(term_at(terms@[g as int], own@, x) is Some);
                }
            }
        }
        g += 1;
    }
    true
}

// ---------------------------------------------------------------- The shape
/// The term reads the first `lo` coordinates and coordinate 3 alone.
fn check_linear_pinned(l: &LinearData, lo: u64) -> (ok: bool)
    ensures
        ok ==> linear_pinned(l.den(), lo as nat),
{
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            forall|t: int|
                0 <= t < i ==> match (#[trigger] l.den().terms[t]).1 {
                    Var::Dim(d) => d.0 < lo || d.0 == pin_dim(),
                    _ => true,
                },
        decreases l.terms@.len() - i,
    {
        assert(l.den().terms[i as int] == (
            l.terms@[i as int].0 as int,
            l.terms@[i as int].1.den(),
        ));
        if let VarData::Dim(d) = &l.terms[i].1 {
            if *d >= lo && *d != 3 {
                return false;
            }
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < l.stride_terms.len()
        invariant
            i <= l.stride_terms@.len(),
            forall|t: int|
                0 <= t < i ==> (#[trigger] l.den().stride_terms[t]).0.0 < lo
                    || l.den().stride_terms[t].0.0 == pin_dim(),
        decreases l.stride_terms@.len() - i,
    {
        let d = l.stride_terms[i].0;
        assert(l.den().stride_terms[i as int].0 == DimId(d as nat));
        if d >= lo && d != 3 {
            return false;
        }
        i += 1;
    }
    proof {
        assert(l.den().terms.len() == l.terms@.len() && l.den().stride_terms.len()
            == l.stride_terms@.len());
    }
    true
}

/// `check_linear_pinned`, for the words' entries too.
pub(crate) fn check_pinned(a: &AffineData, lo: u64) -> (ok: bool)
    ensures
        ok ==> affine_pinned(a.den(), lo as nat),
{
    if !check_linear_pinned(&a.linear, lo) {
        return false;
    }
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            forall|t: int|
                0 <= t < i ==> linear_pinned((#[trigger] a.den().words[t]).1.index, lo as nat),
        decreases a.words@.len() - i,
    {
        assert(a.den().words[i as int] == (
            a.words@[i as int].0 as int,
            a.words@[i as int].1.den(),
        ));
        if !check_linear_pinned(&a.words[i].1.index, lo) {
            return false;
        }
        i += 1;
    }
    assert(a.den().words.len() == a.words@.len());
    true
}

/// The term is one of the item, and of its pinned coordinate if it has one.
fn check_item_term(a: &AffineData, pinned: bool) -> (ok: bool)
    ensures
        ok ==> if pinned {
            affine_pinned(a.den(), 1)
        } else {
            affine_dims_below(a.den(), 1)
        },
{
    if pinned {
        check_pinned(a, 1)
    } else {
        affine_below(a, 1)
    }
}

/// `check_item_term` for every term of the list.
pub(crate) fn check_item_terms(all: &Vec<AffineData>, pinned: bool) -> (ok: bool)
    ensures
        ok ==> forall|l: int|
            0 <= l < all@.len() ==> if pinned {
                affine_pinned((#[trigger] all@[l]).den(), 1)
            } else {
                affine_dims_below(all@[l].den(), 1)
            },
{
    let mut l: usize = 0;
    while l < all.len()
        invariant
            l <= all@.len(),
            forall|k: int|
                0 <= k < l ==> if pinned {
                    affine_pinned((#[trigger] all@[k]).den(), 1)
                } else {
                    affine_dims_below(all@[k].den(), 1)
                },
        decreases all@.len() - l,
    {
        if !check_item_term(&all[l], pinned) {
            return false;
        }
        l += 1;
    }
    true
}

/// The live terms are the view's first guards.
fn check_live_first(guards: &Vec<AffineData>, live: &Vec<AffineData>) -> (ok: bool)
    ensures
        ok ==> live@.len() <= guards@.len() && forall|l: int|
            0 <= l < live@.len() ==> guards@[l].den() == (#[trigger] live@[l]).den(),
{
    if live.len() > guards.len() {
        return false;
    }
    let mut l: usize = 0;
    while l < live.len()
        invariant
            l <= live@.len() <= guards@.len(),
            forall|k: int| 0 <= k < l ==> guards@[k].den() == (#[trigger] live@[k]).den(),
        decreases live@.len() - l,
    {
        if !affine_eq(&guards[l], &live[l]) {
            return false;
        }
        l += 1;
    }
    true
}

/// The view's box and terms have the shape of `PointsRule::shaped`.
fn check_shaped(w: &PointsWantedData<'_>) -> (ok: bool)
    ensures
        ok ==> boxed(*w) && w.items.words@.len() == 0 && linear_dims_below(w.items.linear.den(), 0)
            && (w.pin matches Some(p) ==> w.view.rank >= 4 && linear_dims_below(p.count.den(), 0))
            && forall|r: PointsRule|
            r.w == w.den() && r.fs.len() + 3 == w.view.rank ==> #[trigger] r.shaped(),
{
    let v = w.view;
    let pinned = w.pin.is_some();
    if v.rank != v.bounds.len() as u64 || v.bounds.len() < 3 || !w.items.words.is_empty()
        || !linear_below(&w.items.linear, 0) || !linear_eq(&v.bounds[0], &w.items.linear) {
        return false;
    }
    if !check_is_constant_linear(&v.bounds[2], w.len as i128) || !check_item_term(w.members, pinned)
        || !check_item_terms(w.live, pinned) || !check_live_first(&v.guards, w.live) {
        return false;
    }
    if let Some(p) = w.pin {
        if v.bounds.len() < 4 || !linear_below(&p.count, 0) || !check_item_terms(&p.guards, true) {
            return false;
        }
    }
    proof {
        lemma_view_parts(*w);
        lemma_no_pin();
        if w.pin is Some {
            lemma_pinned(w.pin->Some_0.den());
        }
        assert forall|r: PointsRule|
            r.w == w.den() && r.fs.len() + 3 == w.view.rank implies #[trigger] r.shaped() by {
            reveal(PointsRule::shaped);
            assert(w.items.den().words.len() == 0);
            assert forall|l: int| 0 <= l < r.w.live.len() implies r.w.view.guards[l] == (
            #[trigger] r.w.live[l]) && r.item_term(r.w.live[l]) by {
                assert(r.w.live[l] == w.live@[l].den());
                assert(r.w.view.guards[l] == v.guards@[l].den());
            }
            if let Some(p) = r.w.pin.get() {
                let q = w.pin->Some_0;
                assert(p == q.den() && p.guards == affines_den(q.guards@));
                assert forall|g: int| 0 <= g < p.guards.len() implies affine_pinned(
                    #[trigger] p.guards[g],
                    1,
                ) by {
                    assert(p.guards[g] == q.guards@[g].den());
                }
            }
        }
    }
    true
}

// ---------------------------------------------------------------- The whole
/// **The points of the view and what is asked for are one to one, wherever the facts hold**: how
/// each coordinate is found, or no answer. `used` gets the numbers of the facts that gave
/// something: whoever asks again with these alone has the same answer, most likely.
pub fn find_points(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    w: &PointsWantedData<'_>,
    used: &mut Vec<usize>,
) -> (r: Option<Vec<FoundData>>)
    ensures
        r matches Some(fs) ==> w.den().always(ps@, pre@) && walks(
            ps@,
            pre@,
            *w,
            fs@,
            rule_of(ps@, pre@, w.den(), fs@),
        ) && rule_of(ps@, pre@, w.den(), fs@).finds_points() && w.items.words@.len() == 0
            && linear_dims_below(w.items.linear.den(), 0) && (w.pin matches Some(p)
            ==> linear_dims_below(p.count.den(), 0)),
{
    proof {
        reveal(found_to);
    }
    if !check_shaped(w) {
        return None;
    }
    let fs = match find_at_points(ps, pre, w, used) {
        Some(fs) => fs,
        None => return None,
    };
    let ghost r = rule_of(ps@, pre@, w.den(), fs@);
    let mut k: usize = 0;
    while k < fs.len()
        invariant
            k <= fs@.len(),
            forall|j: int| 0 <= j < fs@.len() ==> (#[trigger] fs@[j]).reads_below(3 + j),
            forall|j: int, x: At|
                #![trigger fs@[j], given(ps@, pre@, x)]
                0 <= j < k && given(ps@, pre@, x) ==> fs@[j].grows(x.m, x.args),
        decreases fs@.len() - k,
    {
        assert(fs@[k as int].reads_below(3 + k));
        proof {
            reveal(FoundData::reads_below);
        }
        if !check_grows(ps, pre, &fs[k], used) {
            return None;
        }
        k += 1;
    }
    proof {
        reveal(PointsRule::ordered);
        assert(r.shaped() && r.ordered());
        lemma_no_pin();
        if w.pin is Some {
            lemma_pinned(w.pin->Some_0.den());
        }
    }
    match w.pin {
        Some(pin) => {
            if !check_pin_found(ps, pre, w, pin, &fs[0], used, Ghost(r)) {
                return None;
            }
        },
        None => {
            proof {
                reveal(PointsRule::pin_found);
            }
        },
    }
    let own = own_places(w.view.bounds.len());
    let e = match walk_to_item(ps, pre, w, &fs, &own, Ghost(r)) {
        Some(e) => e,
        None => return None,
    };
    if !walk_to_point(pre, w, &fs, &own, e, used, Ghost(r)) {
        return None;
    }
    proof {
        reveal(PointsRule::reaches);
        assert forall|n: int, x: At|
            0 <= n < r.fs.len() && #[trigger] r.at_stage(n, x) implies r.fs[n].reaches(x) by {
            if n < first_stage(r.w) {
                assert(r.at_item(x));
            }
        }
        lemma_finds_points(r);
    }
    Some(fs)
}

// ---------------------------------------------------------------- The last members
/// The view, the count and the pin of `q` are those that `w` asks for.
// verus-lint: allow(no-new-open-spec): three equalities
pub open spec fn same_port(w: PointsWanted, q: Port) -> bool {
    q.view == w.view && q.members == w.members && q.pin == w.pin
}

/// The word of the token in a name of the form `x[1] + word[x[0]]`, at a point of an item.
proof fn lemma_token_word(t: TargetName, x: At)
    requires
        from_token_word(t.index),
        x.pt.len() >= 1,
    ensures
        word_value(x.m, x.args, x.pt, t.index.words[0].1) == token_first(x.m, x.args, t, x.pt[0]),
{
    let w = t.index.words[0].1;
    assert(linear_dims_below(w.index, 1)) by {
        assert forall|k: int| 0 <= k < w.index.terms.len() implies match (
        #[trigger] w.index.terms[k]).1 {
            Var::Dim(d) => d.0 < 1,
            Var::Param(_) => true,
            Var::ItemDiv(_) | Var::ItemMod(_) => 0 < 1,
        } by {
            assert(w.index.terms[k] == (1int, Var::Dim(DimId(0))));
        }
    }
    coral_plan_analysis::coverage::lemma_linear_prefix(x.args, x.pt, seq![x.pt[0]], w.index, 1);
}

/// At `x` the word `w` is 0 or more, and the count is 1 or more, at most the bound `most` if that
/// is a number, and all of it where the word is not 0.
spec fn counts_last(members: Affine, w: Word, most: Linear, x: At) -> bool {
    word_value(x.m, x.args, x.pt, w) matches Some(y) && y >= 0 && (eval_affine(
        x.m,
        x.args,
        x.pt,
        members,
    ) matches Some(n) && n >= 1 && forall|c: int|
        most == #[trigger] lin_c(c) ==> n <= c && (y >= 1 ==> n == c))
}

/// If the bound `most` is a number, the count is at most that, and all of it where the word is 1 or
/// more.
#[verifier::opaque]
spec fn fills(members: Affine, w: Word, most: Linear, x: At) -> bool {
    forall|c: int|
        most == #[trigger] lin_c(c) ==> (eval_affine(x.m, x.args, x.pt, members) matches Some(n)
            && n <= c && (word_value(x.m, x.args, x.pt, w) matches Some(y) ==> (y >= 1 ==> n == c)))
}

/// `fills`, from the count beside the bound at the point.
proof fn lemma_fills(members: Affine, w: Word, most: Linear, x: At)
    requires
        eval_affine(x.m, x.args, x.pt, members) matches Some(n) && (eval_linear(
            x.args,
            x.pt,
            most,
        ) matches Some(b) && n <= b && (word_value(x.m, x.args, x.pt, w) matches Some(y) ==> (y >= 1
            ==> b <= n))),
    ensures
        fills(members, w, most, x),
{
    reveal(fills);
    assert forall|c: int| most == #[trigger] lin_c(c) implies (eval_affine(
        x.m,
        x.args,
        x.pt,
        members,
    ) matches Some(n) && n <= c && (word_value(x.m, x.args, x.pt, w) matches Some(y) ==> (y >= 1
        ==> n == c))) by {
        lemma_const_at(x.args, x.pt, c);
    }
}

/// Whether `fills` is so wherever the caller stands.
fn check_fills(
    e: &mut PointPremises,
    pre: &Vec<AssertData>,
    members: &AffineData,
    w: &WordData,
    most: &LinearData,
) -> (ok: bool)
    requires
        old(e).ok(),
        forall|x: At| #[trigger] (old(e).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
    ensures
        ok ==> forall|x: At| #[trigger]
            (old(e).when@)(x) ==> fills(members.den(), w.den(), most.den(), x),
{
    if !most.terms.is_empty() || !most.stride_terms.is_empty() {
        proof {
            reveal(fills);
            assert(most.den().terms.len() == most.terms@.len() && most.den().stride_terms.len()
                == most.stride_terms@.len());
        }
        return true;
    }
    let rank = e.rank;
    let (first, bound) = (word_term(w), linear_term(most));
    let below = at_most_gap(members, &bound, rank);
    assert(all_known(below@, rank as int, e.params as int));
    if !surely_all(e, pre, &below) {
        return false;
    }
    let ghost all = e.when@;
    proof {
        assert forall|x: At| #[trigger] all(x) implies x.pt.len() == rank by {
            lemma_stands(*e, x);
        }
    }
    // Where the first position is not 0 the member count is the view's whole bound.
    let one = linear_term(&number(1));
    let moved = at_most_gap(&one, &first, rank);
    let full = at_most_gap(&bound, members, rank);
    assert(all_known(moved@, rank as int, e.params as int));
    assert(all_known(full@, rank as int, e.params as int));
    e.narrow(Ghost(|x: At| all(x) && all_hold(moved@, x)));
    hold_all(e, &moved);
    e.take_facts(pre);
    if !surely_all(e, pre, &full) {
        return false;
    }
    proof {
        assert forall|x: At| #[trigger] all(x) implies fills(
            members.den(),
            w.den(),
            most.den(),
            x,
        ) by {
            assert(all_hold(below@, x));
            lemma_const_at(x.args, x.pt, 1);
            let y = word_value(x.m, x.args, x.pt, w.den());
            if y is Some && y->Some_0 >= 1 {
                assert(all_hold(moved@, x));
                assert((e.when@)(x));
                assert(all_hold(full@, x));
            }
            lemma_fills(members.den(), w.den(), most.den(), x);
        }
    }
    true
}

/// Whether `counts_last` is so wherever the caller stands.
fn check_counts_last(
    e: &mut PointPremises,
    pre: &Vec<AssertData>,
    members: &AffineData,
    w: &WordData,
    most: &LinearData,
) -> (ok: bool)
    requires
        old(e).ok(),
        forall|x: At| #[trigger] (old(e).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
    ensures
        ok ==> forall|x: At| #[trigger]
            (old(e).when@)(x) ==> counts_last(members.den(), w.den(), most.den(), x),
{
    let rank = e.rank;
    let own = own_places(rank);
    let first = word_term(w);
    e.want(&first, &own);
    e.want(members, &own);
    e.take_facts(pre);
    let one = linear_term(&number(1));
    let low = not_negative_gap(&first, rank);
    let some = at_most_gap(&one, members, rank);
    assert(all_known(low@, rank as int, e.params as int));
    assert(all_known(some@, rank as int, e.params as int));
    if !surely_all(e, pre, &low) || !surely_all(e, pre, &some) {
        return false;
    }
    let ghost here = *e;
    if !check_fills(e, pre, members, w, most) {
        return false;
    }
    proof {
        assert forall|x: At| #[trigger] (here.when@)(x) implies counts_last(
            members.den(),
            w.den(),
            most.den(),
            x,
        ) by {
            lemma_stands(here, x);
            assert(all_hold(low@, x) && all_hold(some@, x));
            lemma_const_at(x.args, x.pt, 1);
            reveal(fills);
        }
    }
    true
}

/// `check_counts_last` of the count up to the token's own position (`members_to_own`), for a port
/// whose count is `members`.
fn check_own_last(
    e: &mut PointPremises,
    pre: &Vec<AssertData>,
    (v, members): (&ViewData, &AffineData),
    w: &WordData,
    most: &LinearData,
) -> (ok: bool)
    requires
        old(e).ok(),
        forall|x: At| #[trigger] (old(e).when@)(x) ==> ints_hold(asserts_den(pre@), x.m, x.args),
    ensures
        ok ==> affine_pinned(members_to_own(v.den(), members.den()), 1),
        ok ==> forall|x: At| #[trigger]
            (old(e).when@)(x) ==> counts_last(
                members_to_own(v.den(), members.den()),
                w.den(),
                most.den(),
                x,
            ),
{
    let before = find_member_block(v, members).is_some();
    proof {
        reveal(ViewData::den);
    }
    if before && v.guards[2].words.len() == 4 {
        let end = &v.guards[2];
        assert(port_cut(v.den()).words == end.den().words && end.den().words.len()
            == end.words@.len());
        assert(up_to_token(end.den()) == up_to_token(port_cut(v.den())));
        let to_own = up_to_token_data(end);
        check_pinned(&to_own, 1) && check_counts_last(e, pre, &to_own, w, most)
    } else {
        check_pinned(members, 1) && check_counts_last(e, pre, members, w, most)
    }
}

/// `last_members` at every item, from the same at every item with its pinned coordinate.
proof fn lemma_last_always(r: PointsRule, q: Port, t: TargetName)
    requires
        r.finds_points() && same_port(r.w, q) && from_token_word(t.index) && r.w.pin.get() is Some,
        affine_pinned(members_to_own(r.w.view, r.w.members), 1),
        forall|x: At| #[trigger]
            r.at_pinned_item(x) ==> counts_last(
                members_to_own(r.w.view, r.w.members),
                t.index.words[0].1,
                r.w.view.bounds[1],
                x,
            ),
    ensures
        last_always(r.ps, r.pre, r.w, q, t),
{
    reveal(last_always);
    let to_own = members_to_own(r.w.view, r.w.members);
    assert(r.w.view.rank >= 3 && r.item_term(to_own)) by {
        reveal(PointsRule::shaped);
    }
    assert forall|m: Mem, args: Args, i: int|
        #![trigger r.w.item(m, args, i), params_in(args, r.ps), ints_hold(asserts_den(r.pre), m, args)]
        params_in(args, r.ps) && ints_hold(asserts_den(r.pre), m, args) && r.w.item(
            m,
            args,
            i,
        ) implies last_members(m, args, q, t, i) by {
        let z = At { m, args, pt: begins(r.w.view.rank, i, 0, 0) };
        assert(z.pt[0] == i && r.at_item(z));
        let x = lemma_pinned_item_there(r, z);
        assert(counts_last(to_own, t.index.words[0].1, r.w.view.bounds[1], x));
        lemma_token_word(t, x);
        lemma_item_term(r, to_own, x);
        reveal(last_members);
    }
}

/// The coordinates `fs` find the points of `w`, in the program's shape.
// verus-lint: allow(no-new-open-spec): two predicates
pub open spec fn found_by(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    w: PointsWantedData<'_>,
    fs: Seq<FoundData>,
) -> bool {
    let r = rule_of(ps, pre, w.den(), fs);
    walks(ps, pre, w, fs, r) && r.finds_points()
}

/// Of a port without a pin, of a name in another form and of a count by two words no last members
/// are asked (`last_members`).
pub fn check_none_last(
    w: &PointsWantedData<'_>,
    t: &TargetData,
    Ghost(ps): Ghost<Seq<Ivl>>,
    Ghost(pre): Ghost<Seq<AssertData>>,
    Ghost(q): Ghost<Port>,
) -> (none: bool)
    requires
        same_port(w.den(), q),
    ensures
        none ==> last_always(ps, pre, w.den(), q, t.den()),
        !none ==> w.pin is Some && from_token_word(t.den().index),
{
    proof {
        reveal(last_always);
        reveal(last_members);
        lemma_no_pin();
    }
    assert(w.members.den().words.len() == w.members.words@.len());
    w.pin.is_none() || !from_token_word_x(&t.index) || w.members.words.len() == 2
}

/// The same, where the points are found already: `fs` says how. `used` gets the facts that gave
/// something, beside those by which the points were found. A port with the positions from before
/// the record is asked for the count of what goes on from it (`members_to_own`): it has itself
/// fewer members than its window, and none where the window begins at the record.
pub fn check_last_found(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    w: &PointsWantedData<'_>,
    fs: &Vec<FoundData>,
    t: &TargetData,
    used: &mut Vec<usize>,
    Ghost(q): Ghost<Port>,
) -> (ok: bool)
    requires
        same_port(w.den(), q) && w.pin is Some && from_token_word(t.den().index),
        found_by(ps@, pre@, *w, fs@),
    ensures
        ok ==> last_always(ps@, pre@, w.den(), q, t.den()),
{
    let ghost r = rule_of(ps@, pre@, w.den(), fs@);
    let rank = w.view.bounds.len();
    let own = own_places(rank);
    let mut e = match walk_to_item(ps, pre, w, fs, &own, Ghost(r)) {
        Some(e) => e,
        None => return false,
    };
    assert(t.index.words@.len() == 1) by {
        assert(t.index.den().words.len() == t.index.words@.len());
    }
    let ghost item = e.when@;
    let (first, most) = (&t.index.words[0].1, &w.view.bounds[1]);
    let ok = check_own_last(&mut e, pre, (w.view, w.members), first, most);
    proof {
        if ok {
            assert(t.den().index.words[0].1 == t.index.words@[0].1.den());
            assert(r.w.view.bounds[1] == w.view.bounds@[1].den()) by {
                lemma_view_parts(*w);
            }
            assert forall|x: At| #[trigger] r.at_pinned_item(x) implies counts_last(
                members_to_own(r.w.view, r.w.members),
                t.den().index.words[0].1,
                r.w.view.bounds[1],
                x,
            ) by {
                assert(item(x));
            }
            lemma_pinned(w.pin->Some_0.den());
            lemma_last_always(r, q, t.den());
        }
    }
    e.tell_read(used);
    ok
}

} // verus!
