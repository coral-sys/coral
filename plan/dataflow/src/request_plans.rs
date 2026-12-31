//! Which of the two names maps a plan's records need, read off the plan's own keys
//! ([`runs_last_step`]).
//!
//! A key is a group and an index. A plan for token rows names a value by its token row, group -2,
//! or by a position in a batched request, whose number is a coordinate of the view or, in a plan
//! for one batched request, the constant 0. Both kinds may name the step before, by the constant
//! group -3. In a plan for token rows it is a state that the requests keep in slots, so the plan
//! states a fact of that group whose cells a word of the record finds (not
//! `kept_stated::place_plain`). A plan for a request's single steps keeps that step's output in a
//! place of its own, and no word finds it. The index of the key does not tell the two apart: both
//! kinds write the item's coordinate. And the plan that only takes a request's input in names its
//! positions, group 0, and computes nothing.
//!
//! So a plan is of the second kind if a port or a fact has group -3 and no fact is of a slot, or if
//! one has the constant group 0 and no unit computes. In a plan with a fact of a slot, the first
//! case asks instead for a fact of group -3 that is of none. Such a plan that also names a batched
//! request by a coordinate, or a token row past the first, has no map that names all its keys, and
//! is refused (`only_steps`).
//!
//! A unit's own item key does not decide: a unit that computes nothing has the constant group 0 in
//! plans of both kinds, and both maps name it.
#[cfg(verus_keep_ghost)]
use crate::kept_stated::place_plain;
use crate::kept_stated::check_place_plain;
use coral_plan_ir::data::{AssertData, PlanData, TargetData, UnitData, VarData};
use vstd::prelude::*;

verus! {

/// The target's group is one number, the same at every point.
// verus-lint: allow(no-new-open-spec): three empty lists; a caller proves which groups its plan has
pub open spec fn one_group(t: TargetData) -> bool {
    t.group.linear.terms@.len() == 0 && t.group.linear.stride_terms@.len() == 0
        && t.group.words@.len() == 0
}

/// The target's group is the number `g`.
// verus-lint: allow(no-new-open-spec): one number
pub open spec fn in_group(t: TargetData, g: int) -> bool {
    one_group(t) && t.group.linear.constant == g
}

/// The target of a port of the plan, or of a stored value at its start or end.
#[verifier::opaque]
pub open spec fn is_target(p: PlanData, t: TargetData) -> bool {
    ||| exists|u: int|
        0 <= u < p.units@.len() && ((#[trigger] p.units@[u]).binding.inputs@.contains(t)
            || p.units@[u].binding.outputs@.contains(t))
    ||| exists|x: int| 0 <= x < p.entry@.len() && stored(#[trigger] p.entry@[x]) == Some(t)
    ||| exists|x: int| 0 <= x < p.exit@.len() && stored(#[trigger] p.exit@[x]) == Some(t)
}

/// The value the fact is about, if it is about a stored one.
// verus-lint: allow(no-new-open-spec): one case of an enum
pub open spec fn stored(a: AssertData) -> Option<TargetData> {
    match a {
        AssertData::Stores { target, .. } => Some(target),
        _ => None,
    }
}

/// Some port or stored fact of the plan has the constant group `g`.
#[verifier::opaque]
pub open spec fn has_group(p: PlanData, g: int) -> bool {
    exists|t: TargetData| #[trigger] is_target(p, t) && in_group(t, g)
}

/// Some unit of the plan computes a value of the graph.
#[verifier::opaque]
pub open spec fn computes(p: PlanData) -> bool {
    exists|u: int| 0 <= u < p.units@.len() && (#[trigger] p.units@[u]).binding.body_nodes@.len() > 0
}

/// The fact is of the step before, group -3, at a place that no word finds: it is of the record's
/// one request, not of a slot.
// verus-lint: allow(no-new-open-spec): one case of an enum and two opaque sentences
pub open spec fn is_state_kept_by_request(a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && in_group(target, -3) && place_plain(a)
}

/// The fact is of the step before of a batched request, whose slot a word finds.
// verus-lint: allow(no-new-open-spec): one case of an enum and two opaque sentences
pub open spec fn slot_back(a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && in_group(target, -3) && !place_plain(a)
}

/// Some stored fact of the plan, at its start or end, is `is_state_kept_by_request`.
#[verifier::opaque]
pub open spec fn plan_keeps_state_by_request(p: PlanData) -> bool {
    ||| exists|x: int| 0 <= x < p.entry@.len() && is_state_kept_by_request(#[trigger] p.entry@[x])
    ||| exists|x: int| 0 <= x < p.exit@.len() && is_state_kept_by_request(#[trigger] p.exit@[x])
}

/// Some stored fact of the plan, at its start or end, is `slot_back`.
#[verifier::opaque]
pub open spec fn has_slot(p: PlanData) -> bool {
    ||| exists|x: int| 0 <= x < p.entry@.len() && slot_back(#[trigger] p.entry@[x])
    ||| exists|x: int| 0 <= x < p.exit@.len() && slot_back(#[trigger] p.exit@[x])
}

/// **The plan's records run a request's input or one step after it**: it names the step before, and
/// not as the state of a slot, or it names positions and computes nothing.
// verus-lint: allow(no-new-open-spec): five opaque facts of the plan
pub open spec fn by_request(p: PlanData) -> bool {
    ||| if has_slot(p) {
        plan_keeps_state_by_request(p)
    } else {
        has_group(p, -3)
    }
    ||| has_group(p, 0) && !computes(p)
}

/// A plan that keeps the step before so has a key of group -3.
pub proof fn lemma_back_group(p: PlanData)
    requires
        plan_keeps_state_by_request(p),
    ensures
        has_group(p, -3),
{
    reveal(plan_keeps_state_by_request);
    reveal(has_group);
    reveal(is_target);
    if exists|x: int| 0 <= x < p.entry@.len() && is_state_kept_by_request(#[trigger] p.entry@[x]) {
        let x = choose|x: int|
            0 <= x < p.entry@.len() && is_state_kept_by_request(#[trigger] p.entry@[x]);
        assert(stored(p.entry@[x]) == Some(p.entry@[x]->Stores_target));
        assert(is_target(p, p.entry@[x]->Stores_target));
    } else {
        let x = choose|x: int|
            0 <= x < p.exit@.len() && is_state_kept_by_request(#[trigger] p.exit@[x]);
        assert(stored(p.exit@[x]) == Some(p.exit@[x]->Stores_target));
        assert(is_target(p, p.exit@[x]->Stores_target));
    }
}

/// Whether one of the facts is `is_state_kept_by_request`, and whether one is `slot_back`.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn some_back(xs: &Vec<AssertData>) -> (r: (bool, bool))
    ensures
        r.0 == exists|x: int| 0 <= x < xs@.len() && is_state_kept_by_request(#[trigger] xs@[x]),
        r.1 == exists|x: int| 0 <= x < xs@.len() && slot_back(#[trigger] xs@[x]),
{
    let (mut own, mut slot) = (false, false);
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            own == exists|x: int| 0 <= x < i && is_state_kept_by_request(#[trigger] xs@[x]),
            slot == exists|x: int| 0 <= x < i && slot_back(#[trigger] xs@[x]),
        decreases xs@.len() - i,
    {
        let ghost a = xs@[i as int];
        if let AssertData::Stores { target, .. } = &xs[i] {
            let g = &target.group;
            let back = g.linear.terms.is_empty() && g.linear.stride_terms.is_empty()
                && g.words.is_empty() && g.linear.constant == -3;
            let found = !check_place_plain(&xs[i]);
            assert(is_state_kept_by_request(a) == (back && !found) && slot_back(a) == (back
                && found));
            own = own || back && !found;
            slot = slot || back && found;
        } else {
            assert(!is_state_kept_by_request(a) && !slot_back(a));
        }
        i += 1;
    }
    (own, slot)
}

/// The index is the number 0.
// verus-lint: allow(no-new-open-spec): three empty lists and a number
pub open spec fn index_zero(t: TargetData) -> bool {
    t.index.linear.constant == 0 && t.index.linear.terms@.len() == 0
        && t.index.linear.stride_terms@.len() == 0 && t.index.words@.len() == 0
}

/// The target's group does not vary, and under group -2, a record's one step, its index is 0 or the
/// item itself: a plan of that kind has one item a record.
// verus-lint: allow(no-new-open-spec): a case of two forms
pub open spec fn of_one_step(t: TargetData) -> bool {
    one_group(t) && (t.group.linear.constant == -2 ==> index_zero(t) || index_item(t))
}

/// The index is the item's coordinate.
// verus-lint: allow(no-new-open-spec): one term
pub open spec fn index_item(t: TargetData) -> bool {
    &&& t.index.linear.constant == 0 && t.index.linear.stride_terms@.len() == 0
        && t.index.words@.len() == 0
    &&& t.index.linear.terms@.len() == 1 && t.index.linear.terms@[0].0 == 1
        && t.index.linear.terms@[0].1 == VarData::Dim(0)
}

/// Every port and fact of the plan is `of_one_step`.
#[verifier::opaque]
pub open spec fn only_steps(p: PlanData) -> bool {
    forall|t: TargetData| #[trigger] is_target(p, t) ==> of_one_step(t)
}

/// What the targets seen so far have.
#[derive(Clone, Copy)]
struct Found {
    /// One of them has group -3.
    back: bool,
    /// One of them has group 0.
    input: bool,
    /// One of them is not `of_one_step`.
    other: bool,
}

/// One of the targets `is` has the constant group `g`.
spec fn some_in(is: spec_fn(TargetData) -> bool, g: int) -> bool {
    exists|t: TargetData| #[trigger] is(t) && in_group(t, g)
}

/// `f` says it of the targets `is`.
spec fn says(f: Found, is: spec_fn(TargetData) -> bool) -> bool {
    &&& f.back == some_in(is, -3)
    &&& f.input == some_in(is, 0)
    &&& f.other == exists|t: TargetData| #[trigger] is(t) && !of_one_step(t)
}

/// `r` is `f` with target `t` seen too.
spec fn with(f: Found, t: TargetData, r: Found) -> bool {
    &&& r.back == (f.back || in_group(t, -3))
    &&& r.input == (f.input || in_group(t, 0))
    &&& r.other == (f.other || !of_one_step(t))
}

fn look(t: &TargetData, f: Found) -> (r: Found)
    ensures
        with(f, *t, r),
{
    let (g, x) = (&t.group, &t.index);
    let one = g.linear.terms.is_empty() && g.linear.stride_terms.is_empty() && g.words.is_empty();
    let plain = x.linear.constant == 0 && x.linear.stride_terms.is_empty() && x.words.is_empty();
    let first = plain && (x.linear.terms.is_empty() || x.linear.terms.len() == 1
        && x.linear.terms[0].0 == 1 && match x.linear.terms[0].1 {
        VarData::Dim(d) => d == 0,
        _ => false,
    });
    let c = g.linear.constant;
    Found {
        back: f.back || one && c == -3,
        input: f.input || one && c == 0,
        other: f.other || !(one && (c != -2 || first)),
    }
}

#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn look_all(ts: &Vec<TargetData>, f: Found, Ghost(is): Ghost<spec_fn(TargetData) -> bool>) -> (r:
    Found)
    requires
        says(f, is),
    ensures
        says(r, |t: TargetData| is(t) || ts@.contains(t)),
{
    let mut r = f;
    let mut i: usize = 0;
    let ghost seen = |n: int| |t: TargetData| is(t) || ts@.take(n).contains(t);
    assert(says(r, seen(0))) by {
        assert forall|t: TargetData| #[trigger] seen(0)(t) == is(t) by {}
        assert forall|t: TargetData| #[trigger] is(t) implies seen(0)(t) by {}
    }
    while i < ts.len()
        invariant
            i <= ts@.len(),
            seen == (|n: int| |t: TargetData| is(t) || ts@.take(n).contains(t)),
            says(r, seen(i as int)),
        decreases ts@.len() - i,
    {
        let ghost r0 = r;
        r = look(&ts[i], r);
        proof {
            let (n, t0) = (i as int, ts@[i as int]);
            assert(ts@.take(n + 1) =~= ts@.take(n).push(t0));
            assert forall|t: TargetData| #[trigger] seen(n + 1)(t) == (seen(n)(t) || t == t0) by {
                lemma_push_has(ts@.take(n), t0, t);
            }
            lemma_one_more(r0, r, seen(n), seen(n + 1), t0);
        }
        i += 1;
    }
    proof {
        assert(ts@.take(ts@.len() as int) =~= ts@);
        lemma_same(r, seen(i as int), |t: TargetData| is(t) || ts@.contains(t));
    }
    r
}

proof fn lemma_push_has(s: Seq<TargetData>, x: TargetData, t: TargetData)
    ensures
        s.push(x).contains(t) == (s.contains(t) || t == x),
{
    let p = s.push(x);
    assert(p[s.len() as int] == x);
    if s.contains(t) {
        assert(p[s.index_of(t)] == t);
    }
    if p.contains(t) && t != x {
        assert(s[p.index_of(t)] == t);
    }
}

proof fn lemma_one_more(
    f: Found,
    r: Found,
    a: spec_fn(TargetData) -> bool,
    b: spec_fn(TargetData) -> bool,
    t0: TargetData,
)
    requires
        says(f, a),
        with(f, t0, r),
        forall|t: TargetData| #[trigger] b(t) == (a(t) || t == t0),
    ensures
        says(r, b),
{
    assert(b(t0));
    assert forall|t: TargetData| #[trigger] a(t) implies b(t) by {}
}

proof fn lemma_same(f: Found, a: spec_fn(TargetData) -> bool, b: spec_fn(TargetData) -> bool)
    requires
        says(f, a),
        forall|t: TargetData| #[trigger] a(t) ==> b(t),
        forall|t: TargetData| #[trigger] b(t) ==> a(t),
    ensures
        says(f, b),
{
}

#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn look_facts(xs: &Vec<AssertData>, f: Found, Ghost(is): Ghost<spec_fn(TargetData) -> bool>) -> (r:
    Found)
    requires
        says(f, is),
    ensures
        says(
            r,
            |t: TargetData|
                is(t) || exists|x: int| 0 <= x < xs@.len() && stored(#[trigger] xs@[x]) == Some(t),
        ),
{
    let mut r = f;
    let mut i: usize = 0;
    let ghost seen = |n: int|
        |t: TargetData| is(t) || exists|x: int| 0 <= x < n && stored(#[trigger] xs@[x]) == Some(t);
    proof {
        lemma_same(r, is, seen(0));
    }
    while i < xs.len()
        invariant
            i <= xs@.len(),
            seen == (|n: int|
                |t: TargetData|
                    is(t) || exists|x: int| 0 <= x < n && stored(#[trigger] xs@[x]) == Some(t)),
            says(r, seen(i as int)),
        decreases xs@.len() - i,
    {
        let ghost (r0, n) = (r, i as int);
        if let AssertData::Stores { target, .. } = &xs[i] {
            r = look(target, r);
            proof {
                assert(stored(xs@[n]) == Some(*target));
                assert forall|t: TargetData| #[trigger]
                    seen(n + 1)(t) == (seen(n)(t) || t == *target) by {}
                lemma_one_more(r0, r, seen(n), seen(n + 1), *target);
            }
        } else {
            proof {
                assert(stored(xs@[n]) is None);
                lemma_same(r, seen(n), seen(n + 1));
            }
        }
        i += 1;
    }
    r
}

#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn look_units(us: &Vec<UnitData>) -> (r: Found)
    ensures
        says(
            r,
            |t: TargetData|
                exists|u: int|
                    0 <= u < us@.len() && ((#[trigger] us@[u]).binding.inputs@.contains(t)
                        || us@[u].binding.outputs@.contains(t)),
        ),
{
    let mut r = Found { back: false, input: false, other: false };
    let mut i: usize = 0;
    let ghost seen = |n: int|
        |t: TargetData|
            exists|u: int|
                0 <= u < n && ((#[trigger] us@[u]).binding.inputs@.contains(t)
                    || us@[u].binding.outputs@.contains(t));
    while i < us.len()
        invariant
            i <= us@.len(),
            seen == (|n: int|
                |t: TargetData|
                    exists|u: int|
                        0 <= u < n && ((#[trigger] us@[u]).binding.inputs@.contains(t)
                            || us@[u].binding.outputs@.contains(t))),
            says(r, seen(i as int)),
        decreases us@.len() - i,
    {
        let ghost n = i as int;
        let b = &us[i].binding;
        let ghost one = |t: TargetData| seen(n)(t) || b.inputs@.contains(t);
        r = look_all(&b.inputs, r, Ghost(seen(n)));
        r = look_all(&b.outputs, r, Ghost(one));
        proof {
            let two = |t: TargetData| one(t) || b.outputs@.contains(t);
            assert(us@[n].binding == *b);
            lemma_same(r, two, seen(n + 1));
        }
        i += 1;
    }
    r
}

/// `computes`, decided.
pub fn does_compute(p: &PlanData) -> (r: bool)
    ensures
        r == computes(*p),
{
    proof {
        reveal(computes);
    }
    let mut i: usize = 0;
    while i < p.units.len()
        invariant
            i <= p.units@.len(),
            forall|u: int| 0 <= u < i ==> (#[trigger] p.units@[u]).binding.body_nodes@.len() == 0,
        decreases p.units@.len() - i,
    {
        if !p.units[i].binding.body_nodes.is_empty() {
            proof {
                reveal(computes);
                assert(p.units@[i as int].binding.body_nodes@.len() > 0);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Whether the records of plan `p` run a request's input or one step after it. `None`: some keys
/// are of that kind and others name batched requests or more token rows, so no map names them all.
///
/// `Some(false)` says nothing of the plan's keys: that the token map names each of them is
/// `KeyForms`' to check.
pub fn runs_last_step(p: &PlanData) -> (r: Option<bool>)
    ensures
        r matches Some(b) ==> b == by_request(*p) && (b ==> only_steps(*p)),
        r is None ==> by_request(*p) && !only_steps(*p),
{
    let ghost units = |t: TargetData|
        exists|u: int|
            0 <= u < p.units@.len() && ((#[trigger] p.units@[u]).binding.inputs@.contains(t)
                || p.units@[u].binding.outputs@.contains(t));
    let f = look_units(&p.units);
    let ghost at_start = |t: TargetData|
        units(t) || exists|x: int|
            0 <= x < p.entry@.len() && stored(#[trigger] p.entry@[x]) == Some(t);
    let f = look_facts(&p.entry, f, Ghost(units));
    let f = look_facts(&p.exit, f, Ghost(at_start));
    proof {
        let all = |t: TargetData|
            at_start(t) || exists|x: int|
                0 <= x < p.exit@.len() && stored(#[trigger] p.exit@[x]) == Some(t);
        reveal(is_target);
        reveal(has_group);
        reveal(only_steps);
        assert forall|t: TargetData| #[trigger] is_target(*p, t) == all(t) by {}
        lemma_same(f, all, |t: TargetData| is_target(*p, t));
    }
    proof {
        reveal(plan_keeps_state_by_request);
        reveal(has_slot);
    }
    let (start, end) = (some_back(&p.entry), some_back(&p.exit));
    let back = if start.1 || end.1 {
        start.0 || end.0
    } else {
        f.back
    };
    let single = back || f.input && !does_compute(p);
    if single && f.other {
        None
    } else {
        Some(single)
    }
}

} // verus!
