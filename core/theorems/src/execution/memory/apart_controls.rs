//! Controls of `MemAssert::Apart`: facts that it refuses, facts that it accepts, and argument
//! invocations between which it is not carried. No theorem reads this file.
//!
//! - [`lemma_control_shared_value`]: a value in both families (a token that writes a cached
//!   position some request carries) breaks the fact.
//! - [`lemma_control_undefined_value`]: a counted point whose value does not evaluate (an index
//!   word missing from memory) breaks it; so would an undefined guard.
//! - [`lemma_twin_repeated_value`]: a family may repeat a value (two requests carry the same shared
//!   position): left `{0}`, right `{7, 7}` hold.
//! - [`lemma_twin_empty_family`]: an empty family is apart from any defined family.
//! - [`lemma_control_right_bound_param`]: two argument invocations that differ in a parameter the
//!   right family's bounds read do not carry the fact (`args_agree_for` covers the right side too).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "ghost functions, read only by proofs, erased by plain cargo"
    )
)]
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The constant `c`, as a linear term.
spec fn lin(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// The constant `c`, as an affine term with no word.
spec fn aff(c: int) -> Affine {
    Affine { linear: lin(c), words: Seq::empty() }
}

/// `count` points, no guard, every value the constant `v`.
spec fn constant_family(count: int, v: int) -> Family {
    Family { rank: 1, bounds: seq![lin(count)], guards: Seq::empty(), value: aff(v) }
}

/// A left value equal to a right value, both counted, breaks the fact.
pub proof fn lemma_control_shared_value(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    fams: (Family, Family),
    pts: (Point, Point),
)
    requires
        in_box(args, pts.0, fams.0.rank, fams.0.bounds),
        in_box(args, pts.1, fams.1.rank, fams.1.bounds),
        guards_hold(m, args, pts.0, fams.0.guards),
        guards_hold(m, args, pts.1, fams.1.guards),
        eval_affine(m, args, pts.0, fams.0.value) == eval_affine(m, args, pts.1, fams.1.value),
    ensures
        !holds(cx, m, args, names, MemAssert::Apart { left: fams.0, right: fams.1 }, env),
{
    let (l, r) = fams;
    let (p1, p2) = pts;
    if holds(cx, m, args, names, MemAssert::Apart { left: l, right: r }, env) {
        assert(in_box(args, p1, l.rank, l.bounds) && in_box(args, p2, r.rank, r.bounds));
    }
}

/// A counted point whose value does not evaluate breaks the fact (here on the left; the right is
/// the same).
pub proof fn lemma_control_undefined_value(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    fams: (Family, Family),
    pt: Point,
)
    requires
        in_box(args, pt, fams.0.rank, fams.0.bounds),
        guards_hold(m, args, pt, fams.0.guards),
        eval_affine(m, args, pt, fams.0.value) is None,
    ensures
        !holds(cx, m, args, names, MemAssert::Apart { left: fams.0, right: fams.1 }, env),
{
    let (l, r) = fams;
    if holds(cx, m, args, names, MemAssert::Apart { left: l, right: r }, env) {
        assert(in_box(args, pt, l.rank, l.bounds));
    }
}

/// A constant evaluates to itself.
proof fn lemma_constants(m: Mem, args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, lin(c)) == Some(c),
        eval_affine(m, args, pt, aff(c)) == Some(c),
{
}

/// One family may repeat a value: one point valued 0 is apart from two points valued 7.
proof fn lemma_twin_repeated_value(cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env)
    ensures
        holds(
            cx,
            m,
            args,
            names,
            MemAssert::Apart { left: constant_family(1, 0), right: constant_family(2, 7) },
            env,
        ),
{
    let (l, r) = (constant_family(1, 0), constant_family(2, 7));
    assert forall|pt: Point| #[trigger] in_box(args, pt, l.rank, l.bounds) implies guards_defined(
        m,
        args,
        pt,
        l.guards,
    ) && (guards_hold(m, args, pt, l.guards) ==> eval_affine(m, args, pt, l.value) is Some) by {
        lemma_constants(m, args, pt, 0);
    }
    assert forall|pt: Point| #[trigger] in_box(args, pt, r.rank, r.bounds) implies guards_defined(
        m,
        args,
        pt,
        r.guards,
    ) && (guards_hold(m, args, pt, r.guards) ==> eval_affine(m, args, pt, r.value) is Some) by {
        lemma_constants(m, args, pt, 7);
    }
    assert forall|p1: Point, p2: Point| #[trigger]
        in_box(args, p1, l.rank, l.bounds) && #[trigger] in_box(args, p2, r.rank, r.bounds)
            && guards_hold(m, args, p1, l.guards) && guards_hold(
            m,
            args,
            p2,
            r.guards,
        ) implies eval_affine(m, args, p1, l.value) != eval_affine(m, args, p2, r.value) by {
        lemma_constants(m, args, p1, 0);
        lemma_constants(m, args, p2, 7);
    }
}

/// An empty family (a bound of 0) is apart from any family defined over its box.
proof fn lemma_twin_empty_family(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    l: Family,
)
    requires
        forall|pt: Point| #[trigger]
            in_box(args, pt, l.rank, l.bounds) ==> guards_defined(m, args, pt, l.guards) && (
            guards_hold(m, args, pt, l.guards) ==> eval_affine(m, args, pt, l.value) is Some),
    ensures
        holds(cx, m, args, names, MemAssert::Apart { left: l, right: constant_family(0, 0) }, env),
{
    let r = constant_family(0, 0);
    assert forall|pt: Point| !in_box(args, pt, r.rank, r.bounds) by {
        lemma_constants(m, args, pt, 0);
        if in_box(args, pt, r.rank, r.bounds) {
            assert(eval_linear(args, pt, r.bounds[0]) == Some(0int));
        }
    }
}

/// The fact is not carried between argument invocations that differ in a parameter one of the right
/// family's bounds reads.
pub proof fn lemma_control_right_bound_param(
    fams: (Family, Family),
    args: (Args, Args),
    k: int,
    p: ParamId,
)
    requires
        0 <= k < fams.1.bounds.len(),
        linear_uses_param(fams.1.bounds[k], p),
        args.0.ints.contains_key(p),
        args.1.ints.contains_key(p),
        args.0.ints[p] != args.1.ints[p],
    ensures
        !args_agree_for(MemAssert::Apart { left: fams.0, right: fams.1 }, args.0, args.1),
{
    reveal(family_uses_param);
    assert(family_uses_param(fams.1, p));
    assert(assert_uses_param(MemAssert::Apart { left: fams.0, right: fams.1 }, p));
}

} // verus!
