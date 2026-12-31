//! Proofs about what `coral_spec::execution::memory` defines, and what only they name.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

mod apart_controls;
pub mod frame_proof;
mod inject_proof;

verus! {

/// A term that reads no word has one value at every memory.
pub proof fn lemma_affine_no_words(m0: Mem, m1: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 0,
    ensures
        eval_affine(m0, args, pt, a) == eval_affine(m1, args, pt, a),
{
}

/// If `pt` is a point of `v`, every write unit has an address there.
pub open spec fn writes_defined_at(m: Mem, args: Args, v: View, pt: Point) -> bool {
    point_ok(m, args, v, pt) ==> forall|k: int|
        0 <= k < v.write_units.len() ==> (#[trigger] cell_addr(
            m,
            args,
            pt,
            v.write_units[k],
        )) is Some
}

/// Every write unit's address evaluates at every point (an unevaluable write offset would make the
/// write extent and the injectivity check hold for free).
pub open spec fn writes_defined(m: Mem, args: Args, v: View) -> bool {
    forall|pt: Point| #[trigger] point_ok(m, args, v, pt) ==> writes_defined_at(m, args, v, pt)
}

proof fn lemma_pin_hits(m: Mem, args: Args, p: Pin, i: int, n: nat)
    ensures
        forall|x: int| #[trigger]
            pin_hits(m, args, p, i, n).contains(x) <==> 0 <= x < n && pin_hit(m, args, p, i, x),
        forall|a: int, b: int|
            0 <= a < b < pin_hits(m, args, p, i, n).len() ==> pin_hits(m, args, p, i, n)[a]
                < pin_hits(m, args, p, i, n)[b],
    decreases n,
{
    if n > 0 {
        let (h0, h) = (pin_hits(m, args, p, i, (n - 1) as nat), pin_hits(m, args, p, i, n));
        lemma_pin_hits(m, args, p, i, (n - 1) as nat);
        assert forall|a: int| 0 <= a < h0.len() implies 0 <= #[trigger] h0[a] < n - 1 by {
            assert(h0.contains(h0[a]));
        }
        if pin_hit(m, args, p, i, n - 1) {
            assert forall|x: int| #[trigger]
                h.contains(x) <==> 0 <= x < n && pin_hit(m, args, p, i, x) by {
                if h0.contains(x) {
                    let a = choose|a: int| 0 <= a < h0.len() && h0[a] == x;
                    assert(h[a] == x);
                }
                if x == n - 1 {
                    assert(h[h0.len() as int] == x);
                }
                if h.contains(x) {
                    let a = choose|a: int| 0 <= a < h.len() && h[a] == x;
                    if a < h0.len() {
                        assert(h0[a] == x);
                    }
                }
            }
        }
    }
}

/// **What `pinned_at` finds**: `q` exactly when `q` is in range, its guards hold, and no other
/// value in range has guards that hold. So no value, or two, give `None`.
pub proof fn lemma_pinned_at(m: Mem, args: Args, p: Pin, i: int, q: int)
    ensures
        pinned_at(m, args, p, i) == Some(q) <==> {
            &&& 0 <= q < pin_count(args, p) && pin_hit(m, args, p, i, q)
            &&& forall|x: int|
                0 <= x < pin_count(args, p) && #[trigger] pin_hit(m, args, p, i, x) ==> x == q
        },
{
    reveal(pinned_at);
    let h = pin_hits(m, args, p, i, pin_count(args, p));
    lemma_pin_hits(m, args, p, i, pin_count(args, p));
    if h.len() == 1 && h[0] == q {
        assert(h.contains(q));
        assert forall|x: int|
            0 <= x < pin_count(args, p) && #[trigger] pin_hit(m, args, p, i, x) implies x == q by {
            assert(h.contains(x));
        }
    }
    if 0 <= q < pin_count(args, p) && pin_hit(m, args, p, i, q) && (forall|x: int|
        0 <= x < pin_count(args, p) && #[trigger] pin_hit(m, args, p, i, x) ==> x == q) {
        assert(h.contains(q));
        if h.len() >= 2 {
            assert(h.contains(h[0]) && h.contains(h[1]));
            assert(h[0] < h[1]);
        }
        assert(h.contains(h[0]));
    }
}

/// Every guard word an assertion reads over its whole box (for `Stores`, its view's guard words).
pub open spec fn guard_bytes(args: Args, a: MemAssert) -> ISet<Addr> {
    match a {
        MemAssert::Stores { view, target } => ISet::new(
            |x: Addr|
                exists|pt: Point| #[trigger]
                    in_box(args, pt, view.rank, view.bounds) && guards_reads(
                        args,
                        pt,
                        view.guards,
                    ).contains(x),
        ),
        MemAssert::AllHold { rank, bounds, guards, conclusion } => ISet::new(
            |x: Addr|
                exists|pt: Point| #[trigger]
                    in_box(args, pt, rank, bounds) && guards_reads(args, pt, guards).contains(x),
        ),
        MemAssert::Distinct { rank, bounds, guards, value } => ISet::new(
            |x: Addr|
                exists|pt: Point| #[trigger]
                    in_box(args, pt, rank, bounds) && guards_reads(args, pt, guards).contains(x),
        ),
        MemAssert::Apart { left, right } => ISet::new(
            |x: Addr|
                (exists|pt: Point| #[trigger]
                    in_box(args, pt, left.rank, left.bounds) && guards_reads(
                        args,
                        pt,
                        left.guards,
                    ).contains(x)) || (exists|pt: Point| #[trigger]
                    in_box(args, pt, right.rank, right.bounds) && guards_reads(
                        args,
                        pt,
                        right.guards,
                    ).contains(x)),
        ),
    }
}

/// Agreement on an assertion's footprint fixes the footprint itself, whether or not the assertion
/// holds (`lemma_frame` without its `holds` premise; every kind, `Stores` included).
pub proof fn lemma_footprint_agree(m0: Mem, m1: Mem, args: Args, a: MemAssert)
    requires
        agree_on(m0, m1, footprint(m0, args, a)),
    ensures
        footprint(m1, args, a) == footprint(m0, args, a),
{
    frame_proof::lemma_footprint_agree_proof(m0, m1, args, a);
}

/// An integer fact's footprint is fixed by its guard words: two memories that agree on them give
/// the same footprint (the other index words do not depend on memory). The proof of
/// `theorem_physical_safety` carries integer facts along the trace with it.
pub proof fn lemma_footprint_guards(m0: Mem, m1: Mem, args: Args, a: MemAssert)
    requires
        !(a is Stores),
        agree_on(m0, m1, guard_bytes(args, a)),
    ensures
        footprint(m0, args, a) == footprint(m1, args, a),
{
    frame_proof::lemma_footprint_guards_proof(m0, m1, args, a);
}

/// Framing: agreement on an assertion's footprint preserves it (data buffers and index tables
/// alike), and the footprint itself.
pub proof fn lemma_frame(
    cx: CodecEnv,
    m0: Mem,
    m1: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
)
    requires
        holds(cx, m0, args, names, a, env),
        agree_on(m0, m1, footprint(m0, args, a)),
    ensures
        holds(cx, m1, args, names, a, env),
        footprint(m1, args, a) == footprint(m0, args, a),
{
    frame_proof::lemma_frame_proof(cx, m0, m1, args, names, a, env);
}

/// **Two families are apart when a property separates their values**: every left value (where the
/// left guards hold) has `p`, no right value does. With both families defined, `Apart` holds. (The
/// engine's use: `p(position)` is "the cell of cached position `position` held nothing at the
/// step's start", which a new one has and an old one has not.)
pub proof fn lemma_apart_by_property(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
    p: spec_fn(int) -> bool,
)
    requires
        a is Apart,
        forall|pt: Point| #[trigger]
            in_box(args, pt, a->Apart_left.rank, a->Apart_left.bounds) ==> guards_defined(
                m,
                args,
                pt,
                a->Apart_left.guards,
            ) && (guards_hold(m, args, pt, a->Apart_left.guards) ==> eval_affine(
                m,
                args,
                pt,
                a->Apart_left.value,
            ) is Some),
        forall|pt: Point| #[trigger]
            in_box(args, pt, a->Apart_right.rank, a->Apart_right.bounds) ==> guards_defined(
                m,
                args,
                pt,
                a->Apart_right.guards,
            ) && (guards_hold(m, args, pt, a->Apart_right.guards) ==> eval_affine(
                m,
                args,
                pt,
                a->Apart_right.value,
            ) is Some),
        forall|pt: Point| #[trigger]
            in_box(args, pt, a->Apart_left.rank, a->Apart_left.bounds) && guards_hold(
                m,
                args,
                pt,
                a->Apart_left.guards,
            ) ==> p(eval_affine(m, args, pt, a->Apart_left.value)->Some_0),
        forall|pt: Point| #[trigger]
            in_box(args, pt, a->Apart_right.rank, a->Apart_right.bounds) && guards_hold(
                m,
                args,
                pt,
                a->Apart_right.guards,
            ) ==> !p(eval_affine(m, args, pt, a->Apart_right.value)->Some_0),
    ensures
        holds(cx, m, args, names, a, env),
{
    let (left, right) = (a->Apart_left, a->Apart_right);
    assert forall|p1: Point, p2: Point| #[trigger]
        in_box(args, p1, left.rank, left.bounds) && #[trigger] in_box(
            args,
            p2,
            right.rank,
            right.bounds,
        ) && guards_hold(m, args, p1, left.guards) && guards_hold(
            m,
            args,
            p2,
            right.guards,
        ) implies eval_affine(m, args, p1, left.value) != eval_affine(m, args, p2, right.value) by {
        assert(p(eval_affine(m, args, p1, left.value)->Some_0));
        assert(!p(eval_affine(m, args, p2, right.value)->Some_0));
    }
}

/// The one nonlinear fact behind affine injectivity (fixed strides and runtime strides alike).
pub proof fn lemma_two_digits(s: int, a: int, b: int, c: int, d: int)
    requires
        0 <= b < s,
        0 <= d < s,
        a * s + b == c * s + d,
    ensures
        a == c,
        b == d,
{
    inject_proof::lemma_two_digits_proof(s, a, b, c, d);
}

// ---------------------------------------------------------------- Injectivity certificate (digits)
// The plan verifier's certificate behind `digits_ok`: one write unit whose offset reads no index
// word; its byte offset is `constant + sum_i coef_i * pt[dim_i]` over its digits (the fixed terms,
// then the runtime-stride terms); every bound reads only parameters; and SOME order `ord` of the
// digits forms a radix order under the box bounds (`coef(ord[0]) >= width`,
// `coef(ord[i+1]) >= coef(ord[i]) * bnd(ord[i])`), every coordinate read along `ord` or of bound 1,
// every digit left out reading a bound-1 coordinate (value 0, any coefficient). Two points that
// differ then have offsets at least `width` apart. The plan verifier emits `ord` (its sort). Paged,
// ragged and dispatch writes prove injectivity directly from `Distinct` / `AllHold` facts instead
// (word digits stay out).
/// How many digits `l` has: its fixed terms, then its runtime-stride terms.
pub open spec fn n_digits(l: Linear) -> nat {
    l.terms.len() + l.stride_terms.len()
}

/// The point coordinate digit `i` reads (`-1` for a parameter or item-digit term, which is not a
/// digit; `digits_cert` admits only `Dim` terms).
pub open spec fn digit_dim(l: Linear, i: int) -> int {
    if i < l.terms.len() {
        match l.terms[i].1 {
            Var::Dim(d) => d.0 as int,
            Var::Param(_) | Var::ItemDiv(_) | Var::ItemMod(_) => -1,
        }
    } else {
        l.stride_terms[i - l.terms.len()].0.0 as int
    }
}

/// Digit `i`'s coefficient: a fixed term's constant, a runtime-stride term's parameter.
pub open spec fn digit_coef(args: Args, l: Linear, i: int) -> int {
    if i < l.terms.len() {
        l.terms[i].0
    } else {
        args.ints[l.stride_terms[i - l.terms.len()].1]
    }
}

/// Digit `i`'s value at `pt`.
pub open spec fn digit_at(pt: Point, l: Linear, i: int) -> int {
    pt[digit_dim(l, i)]
}

/// The sum of the first `n` digits times their coefficients.
pub open spec fn digit_sum(args: Args, pt: Point, l: Linear, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        digit_sum(args, pt, l, (n - 1) as nat) + digit_coef(args, l, n - 1) * digit_at(pt, l, n - 1)
    }
}

/// A bound term reads only parameters (so its value is the same at every point).
pub open spec fn param_only(b: Linear) -> bool {
    &&& b.stride_terms.len() == 0
    &&& forall|i: int| 0 <= i < b.terms.len() ==> (#[trigger] b.terms[i]).1 is Param
}

/// The value of a parameter-only bound (at the empty point).
pub open spec fn bound_val(args: Args, b: Linear) -> int {
    eval_linear(args, Seq::empty(), b)->Some_0
}

/// The unit offset's linear part.
pub open spec fn write_unit_linear(v: View) -> Linear {
    v.write_units[0].offset.linear
}

/// The bound of the coordinate digit `j` reads.
pub open spec fn digit_bound(args: Args, v: View, l: Linear, j: int) -> int {
    bound_val(args, v.bounds[digit_dim(l, j)])
}

/// Digit `j`'s term at `pt`: coefficient times value.
pub open spec fn digit_term(args: Args, pt: Point, l: Linear, j: int) -> int {
    digit_coef(args, l, j) * digit_at(pt, l, j)
}

/// The sum of the first `n` digits along `ord`.
pub open spec fn digit_sum_in_order(args: Args, pt: Point, l: Linear, ord: Seq<int>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        digit_sum_in_order(args, pt, l, ord, (n - 1) as nat) + digit_term(args, pt, l, ord[n - 1])
    }
}

/// Some digit along `ord` reads coordinate `k`.
pub open spec fn covered_by(l: Linear, ord: Seq<int>, k: int) -> bool {
    exists|i: int| 0 <= i < ord.len() && #[trigger] digit_dim(l, ord[i]) == k
}

/// The radix rule along `ord`, smallest coefficient at least `w`.
pub open spec fn radix_rule_in_order(
    args: Args,
    v: View,
    l: Linear,
    ord: Seq<int>,
    w: int,
) -> bool {
    &&& 0 < w
    &&& forall|i: int| 0 <= i < ord.len() ==> 1 <= #[trigger] digit_bound(args, v, l, ord[i])
    &&& ord.len() > 0 ==> digit_coef(args, l, ord[0]) >= w
    &&& forall|i: int|
        0 < i < ord.len() ==> #[trigger] digit_coef(args, l, ord[i]) >= digit_coef(
            args,
            l,
            ord[i - 1],
        ) * digit_bound(args, v, l, ord[i - 1])
}

/// **An order for the certificate**: distinct digit indices; every digit left out reads a bound-1
/// coordinate; every coordinate is read along `ord` or has bound 1; the radix rule along `ord`.
pub open spec fn order_ok(args: Args, v: View, l: Linear, ord: Seq<int>) -> bool {
    &&& forall|i: int| 0 <= i < ord.len() ==> 0 <= #[trigger] ord[i] < n_digits(l)
    &&& forall|i: int, i2: int|
        0 <= i < ord.len() && 0 <= i2 < ord.len() && i != i2 ==> #[trigger] ord[i]
            != #[trigger] ord[i2]
    &&& forall|j: int|
        0 <= j < n_digits(l) && !ord.contains(j) ==> #[trigger] digit_bound(args, v, l, j) == 1
    &&& forall|k: int|
        0 <= k < v.rank ==> #[trigger] covered_by(l, ord, k) || bound_val(args, v.bounds[k]) == 1
    &&& radix_rule_in_order(args, v, l, ord, v.write_units[0].dtype.width as int)
}

/// **The injectivity certificate** (`digits_ok`'s body). The plan verifier must return the order it
/// found (a sort of the digits by coefficient, leaving out digits on bound-1 coordinates), which
/// witnesses the `exists`. Limit: a view with an empty dimension (bound 0) is still refused
/// (`radix_rule_in_order` asks every ordered bound >= 1, and a coordinate of bound 0 is neither
/// read along `ord` with bound >= 1 nor of bound 1).
pub open spec fn digits_cert(args: Args, v: View) -> bool {
    let l = write_unit_linear(v);
    &&& v.write_units.len() == 1
    &&& v.write_units[0].offset.words.len() == 0
    &&& args.base.contains_key(v.write_units[0].buffer)
    &&& 0 < v.write_units[0].dtype.width
    &&& forall|i: int| 0 <= i < l.terms.len() ==> (#[trigger] l.terms[i]).1 is Dim
    &&& forall|i: int| 0 <= i < n_digits(l) ==> 0 <= #[trigger] digit_dim(l, i) < v.rank
    &&& forall|s: int|
        0 <= s < l.stride_terms.len() ==> args.ints.contains_key((#[trigger] l.stride_terms[s]).1)
    &&& forall|k: int|
        0 <= k < v.rank ==> param_only(#[trigger] v.bounds[k]) && eval_linear(
            args,
            Seq::empty(),
            v.bounds[k],
        ) is Some
    &&& exists|ord: Seq<int>| #[trigger] order_ok(args, v, l, ord)
}

/// The plan verifier's injectivity certificate for `v` (`digits_cert`; it reads no memory, so `m`
/// is unused).
pub open spec fn digits_ok(m: Mem, args: Args, v: View) -> bool {
    digits_cert(args, v)
}

/// View injectivity (and defined write offsets) from the plan verifier's certificate.
pub proof fn lemma_view_injective(m: Mem, args: Args, v: View)
    requires
        digits_ok(m, args, v),
    ensures
        writes_defined(m, args, v),
        view_injective(m, args, v),
{
    inject_proof::lemma_view_injective_proof(m, args, v);
}

} // verus!
