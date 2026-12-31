//! Whether an event's integer facts hold of known bytes ([`ints_ok`]): the executable
//! `execution::kernel_contract::ints_hold`. It visits every point of each fact's box where the
//! guards can hold. An `AllHold` fact is checked as the walk reaches each point (`guarded::met`);
//! the other two list the points. An `Apart` fact puts its left family's values in a set and
//! refuses a right value found there. `known_bytes` carries the result to the device's memory.
//!
//! Sound, not exact: it also refuses a value outside `i64`, and a box `box_points` cannot list.
#![allow(
    clippy::question_mark,
    clippy::len_zero,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use coral_plan_analysis::args::*;
use crate::box_points::*;
use crate::guarded::guarded_points;
use crate::guarded::met::met_at_guarded_points;
#[cfg(verus_keep_ghost)]
use crate::guarded::walk_ok;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::*;
use crate::ints_refusal::{IntsCause, IntsRefusal};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use std::collections::HashSet;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::std_specs::hash::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Whether every guard holds at a point; `None` when one has no value.
pub fn guards_at(m: &ByteMemory, args: &RealArgs, pt: &[i64], gs: &[AffineData]) -> (r: Option<
    bool,
>)
    ensures
        r matches Some(h) ==> guards_defined(m.mem(), args.den(), pt_den(pt@), affines_den(gs@))
            && h == guards_hold(m.mem(), args.den(), pt_den(pt@), affines_den(gs@)),
{
    let ghost (ds, p, r) = (affines_den(gs@), pt_den(pt@), args.den());
    let ghost mut vals: Seq<int> = Seq::empty();
    let ghost mut bad: int = 0;
    let mut h = true;
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            ds == affines_den(gs@),
            p == pt_den(pt@),
            r == args.den(),
            vals.len() == i,
            forall|k: int|
                0 <= k < i ==> eval_affine(m.mem(), r, p, ds[k]) == Some(#[trigger] vals[k]),
            h ==> forall|k: int| 0 <= k < i ==> #[trigger] vals[k] >= 0,
            !h ==> 0 <= bad < i && vals[bad] < 0,
        decreases gs@.len() - i,
    {
        let x = match affine_at(m, args, pt, &gs[i]) {
            Some(x) => x,
            None => return None,
        };
        proof {
            assert(ds[i as int] == gs@[i as int].den());
            vals = vals.push(x as int);
            if x < 0 {
                bad = i as int;
            }
        }
        if x < 0 {
            h = false;
        }
        i += 1;
    }
    proof {
        lemma_guards(m.mem(), r, p, ds, vals, h, bad);
    }
    Some(h)
}

/// What the guards' values say about the guards.
proof fn lemma_guards(
    m: Mem,
    args: Args,
    pt: Point,
    gs: Seq<Affine>,
    vals: Seq<int>,
    h: bool,
    bad: int,
)
    requires
        vals.len() == gs.len(),
        forall|k: int|
            0 <= k < gs.len() ==> eval_affine(m, args, pt, gs[k]) == Some(#[trigger] vals[k]),
        h ==> forall|k: int| 0 <= k < gs.len() ==> #[trigger] vals[k] >= 0,
        !h ==> 0 <= bad < gs.len() && vals[bad] < 0,
    ensures
        guards_defined(m, args, pt, gs),
        h == guards_hold(m, args, pt, gs),
{
    reveal(guards_defined);
    reveal(guards_hold);
    assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        gs[k],
    )) is Some by {
        assert(eval_affine(m, args, pt, gs[k]) == Some(vals[k]));
    }
    if h {
        assert forall|k: int|
            #![trigger eval_affine(m, args, pt, gs[k])]
            0 <= k < gs.len() implies (eval_affine(m, args, pt, gs[k]) matches Some(g) && g
            >= 0) by {
            assert(vals[k] >= 0);
        }
    } else {
        assert(eval_affine(m, args, pt, gs[bad]) == Some(vals[bad]));
    }
}

/// What a fact's term is at a point: `None` where a guard does not hold, else its value.
spec fn value_is(
    m: Mem,
    args: Args,
    pt: Point,
    gs: Seq<Affine>,
    v: Affine,
    x: Option<i64>,
) -> bool {
    &&& guards_defined(m, args, pt, gs)
    &&& guards_hold(m, args, pt, gs) == (x is Some)
    &&& x matches Some(y) ==> eval_affine(m, args, pt, v) == Some(y as int)
}

/// A fact's term at a point (`value_is`).
fn value_at(m: &ByteMemory, args: &RealArgs, pt: &[i64], gs: &[AffineData], v: &AffineData) -> (r:
    Result<Option<i64>, IntsCause>)
    ensures
        r matches Ok(x) ==> value_is(
            m.mem(),
            args.den(),
            pt_den(pt@),
            affines_den(gs@),
            v.den(),
            x,
        ),
{
    match guards_at(m, args, pt, gs) {
        None => Err(IntsCause::GuardUndefined),
        Some(false) => Ok(None),
        Some(true) => match affine_at(m, args, pt, v) {
            Some(x) => Ok(Some(x)),
            None => Err(IntsCause::ValueUndefined),
        },
    }
}

/// `xs[k]` is the term at the listed point `ps[k]`.
spec fn values_are(
    m: Mem,
    args: Args,
    ps: Seq<Coords>,
    gs: Seq<Affine>,
    v: Affine,
    xs: Seq<Option<i64>>,
) -> bool {
    forall|k: int|
        0 <= k < xs.len() ==> value_is(m, args, pt_den(ps[k].x@), gs, v, #[trigger] xs[k])
}

/// `conclusion` is not negative at every guarded point of the box.
fn all_hold(
    m: &ByteMemory,
    args: &RealArgs,
    rank: u64,
    bounds: &[LinearData],
    gs: &[AffineData],
    c: &AffineData,
) -> (r: Result<(), IntsCause>)
    ensures
        r is Ok ==> holds(
            no_codecs(),
            m.mem(),
            args.den(),
            IMap::empty(),
            MemAssert::AllHold {
                rank: rank as nat,
                bounds: linears_den(bounds@),
                guards: affines_den(gs@),
                conclusion: c.den(),
            },
            IMap::empty(),
        ),
{
    if rank != bounds.len() as u64 {
        return Err(IntsCause::Rank);
    }
    met_at_guarded_points(m, args, bounds, gs, c)?;
    proof {
        reveal(holds);
        assert(linears_den(bounds@).len() == rank as nat);
    }
    Ok(())
}

/// `value` differs between any two guarded points of the box.
fn distinct(
    m: &ByteMemory,
    args: &RealArgs,
    rank: u64,
    bounds: &[LinearData],
    gs: &[AffineData],
    v: &AffineData,
) -> (r: Result<(), IntsCause>)
    ensures
        r is Ok ==> holds(
            no_codecs(),
            m.mem(),
            args.den(),
            IMap::empty(),
            MemAssert::Distinct {
                rank: rank as nat,
                bounds: linears_den(bounds@),
                guards: affines_den(gs@),
                value: v.den(),
            },
            IMap::empty(),
        ),
{
    broadcast use {group_hash_axioms, vstd::laws_eq::group_laws_eq};

    if rank != bounds.len() as u64 {
        return Err(IntsCause::Rank);
    }
    let ps = match guarded_points(m, args, bounds, gs) {
        Ok(ps) => ps,
        Err(e) => return Err(e),
    };
    let ghost mut xs: Seq<Option<i64>> = Seq::empty();
    let mut seen: HashSet<i64> = HashSet::new();
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            xs.len() == i,
            values_are(m.mem(), args.den(), ps@, affines_den(gs@), v.den(), xs),
            hash_set_inv(&seen),
            forall|k: int| 0 <= k < i ==> (#[trigger] xs[k] matches Some(x) ==> seen@.contains(x)),
            forall|k: int, l: int|
                0 <= k < l < i && #[trigger] xs[k] is Some ==> xs[k] != #[trigger] xs[l],
        decreases ps@.len() - i,
    {
        let x = match value_at(m, args, ps[i].x.as_slice(), gs, v) {
            Ok(x) => x,
            Err(e) => return Err(e),
        };
        if let Some(y) = x {
            if !seen.insert(y) {
                return Err(IntsCause::Duplicate);
            }
        }
        proof {
            xs = xs.push(x);
        }
        i += 1;
    }
    proof {
        assert(linears_den(bounds@).len() == rank as nat);
        lemma_distinct(
            m.mem(),
            args.den(),
            ps@,
            linears_den(bounds@),
            affines_den(gs@),
            v.den(),
            xs,
        );
    }
    Ok(())
}

proof fn lemma_distinct(
    m: Mem,
    args: Args,
    ps: Seq<Coords>,
    bounds: Seq<Linear>,
    gs: Seq<Affine>,
    v: Affine,
    xs: Seq<Option<i64>>,
)
    requires
        walk_ok(m, args, bounds, gs, ps),
        xs.len() == ps.len(),
        values_are(m, args, ps, gs, v, xs),
        forall|k: int, l: int|
            0 <= k < l < xs.len() && #[trigger] xs[k] is Some ==> xs[k] != #[trigger] xs[l],
    ensures
        holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            MemAssert::Distinct { rank: bounds.len(), bounds, guards: gs, value: v },
            IMap::empty(),
        ),
{
    reveal(holds);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, bounds.len(), bounds) implies guards_defined(m, args, pt, gs) && (
    guards_hold(m, args, pt, gs) ==> eval_affine(m, args, pt, v) is Some) by {
        if guards_hold(m, args, pt, gs) {
            let k = choose|k: int| 0 <= k < ps.len() && pt_den(#[trigger] ps[k].x@) == pt;
            assert(value_is(m, args, pt_den(ps[k].x@), gs, v, xs[k]));
        }
    }
    assert forall|p1: Point, p2: Point| #[trigger]
        in_box(args, p1, bounds.len(), bounds) && #[trigger] in_box(args, p2, bounds.len(), bounds)
            && p1 != p2 && guards_hold(m, args, p1, gs) && guards_hold(
            m,
            args,
            p2,
            gs,
        ) implies eval_affine(m, args, p1, v) != eval_affine(m, args, p2, v) by {
        let k = choose|k: int| 0 <= k < ps.len() && pt_den(#[trigger] ps[k].x@) == p1;
        let l = choose|l: int| 0 <= l < ps.len() && pt_den(#[trigger] ps[l].x@) == p2;
        assert(value_is(m, args, pt_den(ps[k].x@), gs, v, xs[k]));
        assert(value_is(m, args, pt_den(ps[l].x@), gs, v, xs[l]));
        assert(k != l);
        assert(xs[k] != xs[l]);
    }
}

/// A family's listed points (ghost) and its guarded value at each.
type FamilyValues = (Ghost<Seq<Coords>>, Vec<Option<i64>>);

/// The guarded value of family `f` at each point its box lists (`None` where a guard does not
/// hold).
fn family_values(m: &ByteMemory, args: &RealArgs, f: &FamilyData) -> (r: Result<
    FamilyValues,
    IntsCause,
>)
    ensures
        r matches Ok((ps, xs)) ==> f.rank == f.bounds@.len() && walk_ok(
            m.mem(),
            args.den(),
            linears_den(f.bounds@),
            affines_den(f.guards@),
            ps@,
        ) && xs@.len() == ps@.len() && values_are(
            m.mem(),
            args.den(),
            ps@,
            affines_den(f.guards@),
            f.value.den(),
            xs@,
        ),
{
    if f.rank != f.bounds.len() as u64 {
        return Err(IntsCause::Rank);
    }
    let ps = match guarded_points(m, args, f.bounds.as_slice(), f.guards.as_slice()) {
        Ok(ps) => ps,
        Err(e) => return Err(e),
    };
    let mut xs: Vec<Option<i64>> = Vec::new();
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            xs@.len() == i,
            forall|k: int|
                0 <= k < i ==> value_is(
                    m.mem(),
                    args.den(),
                    pt_den(ps@[k].x@),
                    affines_den(f.guards@),
                    f.value.den(),
                    #[trigger] xs@[k],
                ),
        decreases ps@.len() - i,
    {
        let x = match value_at(m, args, ps[i].x.as_slice(), f.guards.as_slice(), &f.value) {
            Ok(x) => x,
            Err(e) => return Err(e),
        };
        xs.push(x);
        i += 1;
    }
    Ok((Ghost(ps@), xs))
}

/// No guarded value of `left` is a guarded value of `right`: the left values go into a set, and a
/// right value found in it is refused (`Shared`).
///
/// Cost: at `MAX_POINTS` points a family this holds the point list, two value vectors and a set of
/// up to 4M values (a few hundred MB) for about a second. That fits a test on a card; it is never
/// to be run per step at that size (evaluate the live rows only, or prove the fact once from the
/// table update).
fn apart(m: &ByteMemory, args: &RealArgs, left: &FamilyData, right: &FamilyData) -> (r: Result<
    (),
    IntsCause,
>)
    ensures
        r is Ok ==> holds(
            no_codecs(),
            m.mem(),
            args.den(),
            IMap::empty(),
            MemAssert::Apart { left: left.den(), right: right.den() },
            IMap::empty(),
        ),
{
    broadcast use {group_hash_axioms, vstd::laws_eq::group_laws_eq};

    let (Ghost(lps), xs) = match family_values(m, args, left) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let (Ghost(rps), ys) = match family_values(m, args, right) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let mut seen: HashSet<i64> = HashSet::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            hash_set_inv(&seen),
            forall|k: int| 0 <= k < i ==> (#[trigger] xs@[k] matches Some(x) ==> seen@.contains(x)),
        decreases xs@.len() - i,
    {
        if let Some(x) = xs[i] {
            seen.insert(x);
        }
        i += 1;
    }
    let mut j: usize = 0;
    while j < ys.len()
        invariant
            j <= ys@.len(),
            hash_set_inv(&seen),
            forall|k: int|
                0 <= k < xs@.len() ==> (#[trigger] xs@[k] matches Some(x) ==> seen@.contains(x)),
            forall|k: int|
                0 <= k < j ==> (#[trigger] ys@[k] matches Some(y) ==> !seen@.contains(y)),
        decreases ys@.len() - j,
    {
        if let Some(y) = ys[j] {
            if seen.contains(&y) {
                return Err(IntsCause::Shared);
            }
        }
        j += 1;
    }
    proof {
        lemma_apart(m.mem(), args.den(), (left.den(), lps, xs@), (right.den(), rps, ys@), seen@);
    }
    Ok(())
}

/// Each left value is in `s` and no right value is: `Apart` holds.
/// One side of an `Apart` fact: the family, its listed points, and its guarded value at each.
type Side = (Family, Seq<Coords>, Seq<Option<i64>>);

proof fn lemma_apart(m: Mem, args: Args, left: Side, right: Side, s: Set<i64>)
    requires
        left.0.rank == left.0.bounds.len(),
        right.0.rank == right.0.bounds.len(),
        walk_ok(m, args, left.0.bounds, left.0.guards, left.1),
        walk_ok(m, args, right.0.bounds, right.0.guards, right.1),
        left.2.len() == left.1.len(),
        right.2.len() == right.1.len(),
        values_are(m, args, left.1, left.0.guards, left.0.value, left.2),
        values_are(m, args, right.1, right.0.guards, right.0.value, right.2),
        forall|k: int|
            0 <= k < left.2.len() ==> (#[trigger] left.2[k] matches Some(x) ==> s.contains(x)),
        forall|k: int|
            0 <= k < right.2.len() ==> (#[trigger] right.2[k] matches Some(y) ==> !s.contains(y)),
    ensures
        holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            MemAssert::Apart { left: left.0, right: right.0 },
            IMap::empty(),
        ),
{
    reveal(holds);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, left.0.rank, left.0.bounds) implies guards_defined(
        m,
        args,
        pt,
        left.0.guards,
    ) && (guards_hold(m, args, pt, left.0.guards) ==> eval_affine(
        m,
        args,
        pt,
        left.0.value,
    ) is Some) by {
        if guards_hold(m, args, pt, left.0.guards) {
            let k = choose|k: int| 0 <= k < left.1.len() && pt_den(#[trigger] left.1[k].x@) == pt;
            assert(value_is(m, args, pt_den(left.1[k].x@), left.0.guards, left.0.value, left.2[k]));
        }
    }
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, right.0.rank, right.0.bounds) implies guards_defined(
        m,
        args,
        pt,
        right.0.guards,
    ) && (guards_hold(m, args, pt, right.0.guards) ==> eval_affine(
        m,
        args,
        pt,
        right.0.value,
    ) is Some) by {
        if guards_hold(m, args, pt, right.0.guards) {
            let k = choose|k: int| 0 <= k < right.1.len() && pt_den(#[trigger] right.1[k].x@) == pt;
            assert(value_is(
                m,
                args,
                pt_den(right.1[k].x@),
                right.0.guards,
                right.0.value,
                right.2[k],
            ));
        }
    }
    assert forall|p1: Point, p2: Point| #[trigger]
        in_box(args, p1, left.0.rank, left.0.bounds) && #[trigger] in_box(
            args,
            p2,
            right.0.rank,
            right.0.bounds,
        ) && guards_hold(m, args, p1, left.0.guards) && guards_hold(
            m,
            args,
            p2,
            right.0.guards,
        ) implies eval_affine(m, args, p1, left.0.value) != eval_affine(
        m,
        args,
        p2,
        right.0.value,
    ) by {
        let k = choose|k: int| 0 <= k < left.1.len() && pt_den(#[trigger] left.1[k].x@) == p1;
        let j = choose|j: int| 0 <= j < right.1.len() && pt_den(#[trigger] right.1[j].x@) == p2;
        assert(value_is(m, args, pt_den(left.1[k].x@), left.0.guards, left.0.value, left.2[k]));
        assert(value_is(m, args, pt_den(right.1[j].x@), right.0.guards, right.0.value, right.2[j]));
    }
}

/// **Integer facts hold of the known bytes** (`execution::kernel_contract::ints_hold`), and so of
/// every memory that has those bytes (`known_bytes::lemma_ints_hold_extend`): the device's, when
/// the caller's bytes are its bytes.
///
/// It refuses a list with a `Stores` fact. A caller whose list has them, such as a plan's entry
/// facts, passes the others.
pub fn ints_ok(asserts: &[AssertData], m: &ByteMemory, args: &RealArgs) -> (r: Result<
    (),
    IntsRefusal,
>)
    ensures
        r is Ok ==> ints_hold(asserts_den(asserts@), m.mem(), args.den()),
{
    proof {
        reveal(ints_hold);
    }
    let ghost ds = asserts_den(asserts@);
    let mut i: usize = 0;
    while i < asserts.len()
        invariant
            i <= asserts@.len(),
            ds == asserts_den(asserts@),
            forall|k: int|
                0 <= k < i ==> !(ds[k] is Stores) && holds(
                    no_codecs(),
                    m.mem(),
                    args.den(),
                    IMap::empty(),
                    #[trigger] ds[k],
                    IMap::empty(),
                ),
        decreases asserts@.len() - i,
    {
        let ok: Result<(), IntsCause> = match &asserts[i] {
            AssertData::Stores { .. } => Err(IntsCause::Stores),
            AssertData::AllHold { rank, bounds, guards, conclusion } => all_hold(
                m,
                args,
                *rank,
                bounds.as_slice(),
                guards.as_slice(),
                conclusion,
            ),
            AssertData::Distinct { rank, bounds, guards, value } => distinct(
                m,
                args,
                *rank,
                bounds.as_slice(),
                guards.as_slice(),
                value,
            ),
            AssertData::Apart { left, right } => apart(m, args, left, right),
        };
        if let Err(cause) = ok {
            return Err(IntsRefusal { fact: i as u64, cause });
        }
        proof {
            reveal(AssertData::den);
            assert(ds[i as int] == asserts@[i as int].den());
        }
        i += 1;
    }
    Ok(())
}

} // verus!
