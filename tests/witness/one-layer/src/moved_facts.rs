//! **A fact about a row and its request, read where a count is read.** A contract speaks of row `t`
//! and request `r` at the point `(t, r)`; the count of a pinned port is read at
//! `(t, member, element, r)`. The two terms are one but for the number of the request's coordinate
//! (`moved`), so they have one value. If the fact says of just the count's places that the count
//! less some number is not negative, the count is at least 1 there (`says_above_0`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a pattern's fields out"
)]
use coral_plan_analysis::overlap::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The variable `v` of a fact is `w` at the count's point: the row stays coordinate 0, the request
/// goes from 1 to 3.
pub open spec fn moved_var(v: Var, w: Var) -> bool {
    match v {
        Var::Dim(d) => d.0 == 0 && w == v || d.0 == 1 && w == Var::Dim(DimId(3)),
        Var::Param(_) => w == v,
        Var::ItemDiv(_) | Var::ItemMod(_) => false,
    }
}

/// The two have the same terms, moved. Nothing is said of the constants.
pub open spec fn moved_terms(a: Linear, b: Linear) -> bool {
    &&& a.stride_terms.len() == 0 && b.stride_terms.len() == 0 && a.terms.len() == b.terms.len()
    &&& forall|x: int|
        0 <= x < a.terms.len() ==> (#[trigger] a.terms[x]).0 == b.terms[x].0 && moved_var(
            a.terms[x].1,
            b.terms[x].1,
        )
}

/// The two read one word.
pub open spec fn moved_word(a: Word, b: Word) -> bool {
    a.buffer == b.buffer && a.kind == b.kind && moved_terms(a.index, b.index) && a.index.constant
        == b.index.constant
}

/// The two are one term, moved, but for their constants.
pub open spec fn moved(a: Affine, b: Affine) -> bool {
    &&& moved_terms(a.linear, b.linear) && a.words.len() == b.words.len()
    &&& forall|x: int|
        0 <= x < a.words.len() ==> (#[trigger] a.words[x]).0 == b.words[x].0 && moved_word(
            a.words[x].1,
            b.words[x].1,
        )
}

/// Where the fact is asked for the count's point `pt`.
pub open spec fn fact_point(pt: Point) -> Point {
    seq![pt[0], pt[3]]
}

/// **The fact `a` says of just the places `c` that the count there is above 0.**
#[verifier::opaque]
pub open spec fn says_above_0(a: MemAssert, c: Access) -> bool {
    a matches MemAssert::AllHold { rank, bounds, guards, conclusion } && {
        &&& rank == 2 && bounds.len() == 2 && c.bounds.len() == 4
        &&& moved_terms(bounds[0], c.bounds[0]) && bounds[0].constant == c.bounds[0].constant
        &&& moved_terms(bounds[1], c.bounds[3]) && bounds[1].constant == c.bounds[3].constant
        &&& guards.len() == c.guards.len() && forall|x: int|
            0 <= x < guards.len() ==> moved(#[trigger] guards[x], c.guards[x])
                && guards[x].linear.constant == c.guards[x].linear.constant
        &&& moved(conclusion, c.at) && conclusion.linear.constant < c.at.linear.constant
    }
}

/// One value but for the constants, or none of both.
pub open spec fn one_value_but(x: Option<int>, y: Option<int>, c: int, d: int) -> bool {
    match (x, y) {
        (Some(u), Some(v)) => u - c == v - d,
        (None, None) => true,
        _ => false,
    }
}

/// The first `n` terms have one sum.
proof fn lemma_moved_sum(args: Args, pt: Point, a: Linear, b: Linear, n: nat)
    requires
        pt.len() == 4 && moved_terms(a, b) && n <= a.terms.len(),
    ensures
        sum_terms(args, fact_point(pt), a.terms, n) == sum_terms(args, pt, b.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_moved_sum(args, pt, a, b, (n - 1) as nat);
        let (v, w) = (a.terms[n - 1].1, b.terms[n - 1].1);
        assert(moved_var(v, w));
        assert(var_val(args, fact_point(pt), v) == var_val(args, pt, w));
    }
}

/// Moved linear terms have one value but for their constants.
proof fn lemma_moved_linear(args: Args, pt: Point, a: Linear, b: Linear)
    requires
        pt.len() == 4 && moved_terms(a, b),
    ensures
        one_value_but(
            eval_linear(args, fact_point(pt), a),
            eval_linear(args, pt, b),
            a.constant,
            b.constant,
        ),
{
    reveal_with_fuel(sum_strides, 1);
    lemma_moved_sum(args, pt, a, b, a.terms.len());
}

/// The first `n` words have one sum.
proof fn lemma_moved_words(m: Mem, args: Args, pt: Point, a: Affine, b: Affine, n: nat)
    requires
        pt.len() == 4 && moved(a, b) && n <= a.words.len(),
    ensures
        sum_words(m, args, fact_point(pt), a.words, n) == sum_words(m, args, pt, b.words, n),
    decreases n,
{
    if n > 0 {
        lemma_moved_words(m, args, pt, a, b, (n - 1) as nat);
        let (v, w) = (a.words[n - 1].1, b.words[n - 1].1);
        assert(moved_word(v, w));
        lemma_moved_linear(args, pt, v.index, w.index);
        assert(word_addr(args, fact_point(pt), v) == word_addr(args, pt, w));
    }
}

/// Moved terms have one value but for their constants.
proof fn lemma_moved(m: Mem, args: Args, pt: Point, a: Affine, b: Affine)
    requires
        pt.len() == 4 && moved(a, b),
    ensures
        one_value_but(
            eval_affine(m, args, fact_point(pt), a),
            eval_affine(m, args, pt, b),
            a.linear.constant,
            b.linear.constant,
        ),
{
    lemma_moved_linear(args, pt, a.linear, b.linear);
    lemma_moved_words(m, args, pt, a, b, a.words.len());
}

/// **Then the count is at least 1 at each of its places.**
pub proof fn lemma_says_above_0(m: Mem, args: Args, a: MemAssert, c: Access, pt: Point)
    requires
        says_above_0(a, c) && fact_holds(m, args, a) && counts(m, args, c, pt),
    ensures
        eval_affine(m, args, pt, c.at) matches Some(n) && n >= 1,
{
    reveal(says_above_0);
    if let MemAssert::AllHold { rank, bounds, guards, conclusion } = a {
        let at = fact_point(pt);
        lemma_moved_linear(args, pt, bounds[0], c.bounds[0]);
        lemma_moved_linear(args, pt, bounds[1], c.bounds[3]);
        assert(eval_linear(args, pt, c.bounds[0]) matches Some(b) && 0 <= pt[0] < b);
        assert(eval_linear(args, pt, c.bounds[3]) matches Some(b) && 0 <= pt[3] < b);
        assert(in_box(args, at, rank, bounds)) by {
            assert forall|d: int|
                #![trigger eval_linear(args, at, bounds[d])]
                0 <= d < rank implies match eval_linear(args, at, bounds[d]) {
                Some(b) => 0 <= at[d] < b,
                None => false,
            } by {
                assert(d == 0 || d == 1);
            }
        }
        assert(guards_hold(m, args, at, guards)) by {
            assert forall|x: int|
                #![trigger eval_affine(m, args, at, guards[x])]
                0 <= x < guards.len() implies match eval_affine(m, args, at, guards[x]) {
                Some(g) => g >= 0,
                None => false,
            } by {
                assert(moved(guards[x], c.guards[x]));
                lemma_moved(m, args, pt, guards[x], c.guards[x]);
                assert(eval_affine(m, args, pt, c.guards[x]) is Some);
            }
        }
        lemma_moved(m, args, pt, conclusion, c.at);
    }
}

// ---------------------------------------------------------------- Asked of the data
/// `moved_terms`.
fn check_moved_terms(a: &LinearData, b: &LinearData) -> (r: bool)
    ensures
        r ==> moved_terms(a.den(), b.den()),
{
    if !a.stride_terms.is_empty() || !b.stride_terms.is_empty() || a.terms.len() != b.terms.len() {
        return false;
    }
    let mut x: usize = 0;
    while x < a.terms.len()
        invariant
            x <= a.terms@.len() && a.terms@.len() == b.terms@.len(),
            forall|i: int|
                0 <= i < x ==> (#[trigger] a.terms@[i]).0 == b.terms@[i].0 && moved_var(
                    a.terms@[i].1.den(),
                    b.terms@[i].1.den(),
                ),
        decreases a.terms@.len() - x,
    {
        let same = match (&a.terms[x].1, &b.terms[x].1) {
            (VarData::Dim(d), VarData::Dim(e)) => *d == 0 && *e == 0 || *d == 1 && *e == 3,
            (VarData::Param(p), VarData::Param(q)) => p.0 == q.0,
            _ => false,
        };
        if !same || a.terms[x].0 != b.terms[x].0 {
            return false;
        }
        x += 1;
    }
    proof {
        assert forall|i: int| 0 <= i < a.den().terms.len() implies (#[trigger] a.den().terms[i]).0
            == b.den().terms[i].0 && moved_var(a.den().terms[i].1, b.den().terms[i].1) by {
            assert(a.den().terms[i] == (a.terms@[i].0 as int, a.terms@[i].1.den()));
            assert(b.den().terms[i] == (b.terms@[i].0 as int, b.terms@[i].1.den()));
        }
    }
    true
}

/// `moved`.
fn check_moved(a: &AffineData, b: &AffineData) -> (r: bool)
    ensures
        r ==> moved(a.den(), b.den()),
{
    if a.words.len() != b.words.len() || !check_moved_terms(&a.linear, &b.linear) {
        return false;
    }
    let mut x: usize = 0;
    while x < a.words.len()
        invariant
            x <= a.words@.len() && a.words@.len() == b.words@.len(),
            forall|i: int|
                0 <= i < x ==> (#[trigger] a.words@[i]).0 == b.words@[i].0 && moved_word(
                    a.words@[i].1.den(),
                    b.words@[i].1.den(),
                ),
        decreases a.words@.len() - x,
    {
        let (v, w) = (&a.words[x], &b.words[x]);
        if v.0 != w.0 || v.1.buffer.0 != w.1.buffer.0 || !kind_eq(&v.1.kind, &w.1.kind)
            || v.1.index.constant != w.1.index.constant || !check_moved_terms(
            &v.1.index,
            &w.1.index,
        ) {
            return false;
        }
        x += 1;
    }
    proof {
        assert forall|i: int| 0 <= i < a.den().words.len() implies (#[trigger] a.den().words[i]).0
            == b.den().words[i].0 && moved_word(a.den().words[i].1, b.den().words[i].1) by {
            assert(a.den().words[i] == (a.words@[i].0 as int, a.words@[i].1.den()));
            assert(b.den().words[i] == (b.words@[i].0 as int, b.words@[i].1.den()));
        }
    }
    true
}

/// `says_above_0`, of the count `n` over `bounds` where `gs` hold.
pub fn check_says_above_0(
    a: &AssertData,
    bounds: &Vec<LinearData>,
    gs: &Vec<AffineData>,
    n: &AffineData,
    Ghost(c): Ghost<Access>,
) -> (r: bool)
    requires
        c.bounds == linears_den(bounds@) && c.guards == affines_den(gs@) && c.at == n.den(),
    ensures
        r ==> says_above_0(a.den(), c),
{
    let AssertData::AllHold { rank, bounds: bs, guards: hs, conclusion } = a else {
        return false;
    };
    if *rank != 2 || bs.len() != 2 || bounds.len() != 4 || hs.len() != gs.len()
        || conclusion.linear.constant >= n.linear.constant || bs[0].constant != bounds[0].constant
        || bs[1].constant != bounds[3].constant || !check_moved(conclusion, n)
        || !check_moved_terms(&bs[0], &bounds[0]) || !check_moved_terms(&bs[1], &bounds[3]) {
        return false;
    }
    let mut x: usize = 0;
    while x < hs.len()
        invariant
            x <= hs@.len() && hs@.len() == gs@.len(),
            forall|i: int|
                0 <= i < x ==> moved((#[trigger] hs@[i]).den(), gs@[i].den())
                    && hs@[i].linear.constant == gs@[i].linear.constant,
        decreases hs@.len() - x,
    {
        if hs[x].linear.constant != gs[x].linear.constant || !check_moved(&hs[x], &gs[x]) {
            return false;
        }
        x += 1;
    }
    proof {
        reveal(AssertData::den);
        reveal(says_above_0);
        assert(linears_den(bs@)[0] == bs@[0].den() && linears_den(bs@)[1] == bs@[1].den());
        assert(c.bounds[0] == bounds@[0].den() && c.bounds[3] == bounds@[3].den());
        assert forall|i: int| 0 <= i < affines_den(hs@).len() implies moved(
            #[trigger] affines_den(hs@)[i],
            c.guards[i],
        ) && affines_den(hs@)[i].linear.constant == c.guards[i].linear.constant by {
            assert(affines_den(hs@)[i] == hs@[i].den() && c.guards[i] == gs@[i].den());
        }
    }
    true
}

} // verus!
