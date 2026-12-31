//! **Every cell that a text masks is read** (`masked_read`). A launch may load cells that count for
//! nothing: positions behind the end of a request, in the block that it takes whole. The text names
//! them, and the kernel's events say what is loaded at all. A masked cell outside of every read is
//! a load that no event says, and another launch that writes it is no race. So a declaration with
//! one is refused.
//!
//! **How a view is shown to lie in another** (`check_lies_in`): a point of the one is sent to a
//! point of the other, coordinate by coordinate (`sent`). Any such map may be proposed (`propose`);
//! it counts once the cells are the same, the point is in the box, and each condition there follows
//! from one or two conditions here. A no may only say that the text has to say more.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::manual_map,
    clippy::match_like_matches_macro,
    reason = "the explicit match is what the proof reads"
)]
use super::DeclaredKernel;
use coral_plan_analysis::ranges::{linear_range, Ivl};
use coral_plan_analysis::table_words::copy_linear;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{in_ranges, lemma_params_ints, params_in as args_in, val_in, within};
use coral_plan_ir::data::{AffineData, CellData, EventData, LinearData, VarData, ViewData, WordData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{affines_den, cells_den, linears_den};
use coral_plan_ir::facts::word_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::At;
use coral_plan_ir::terms::var_eq;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{*, View};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative, lemma_mul_unary_negation,
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- What is claimed
/// Wherever `v` counts, `w` counts at some point whose cells have the same bytes: for all arguments
/// in the ranges `ps`, and in any memory. So a read by `w` loads them (`view_footprint`), and not
/// only as a word that it goes by.
spec fn lies_in(ps: Seq<Ivl>, v: View, w: View) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        args_in(args, ps) && #[trigger] point_ok(m, args, v, pt) ==> exists|q: Point| #[trigger]
            point_ok(m, args, w, q) && cells_bytes(m, args, pt, v.cells).subset_of(
                cells_bytes(m, args, q, w.cells),
            )
}

/// One view that an event of `es` reads has the cells of `v`.
spec fn is_read(ps: Seq<Ivl>, es: Seq<EventData>, v: ViewData) -> bool {
    exists|e: int, k: int|
        0 <= e < es.len() && 0 <= k < es[e].reads@.len() && lies_in(
            ps,
            v.den(),
            (#[trigger] es[e].reads@[k]).den(),
        )
}

/// **Each cell that the text of `x` masks is one that an event of `x` reads.** Which launch masks
/// it the text does not say, so neither does this.
pub closed spec fn masked_read(x: DeclaredKernel) -> bool {
    forall|i: int|
        0 <= i < x.masked@.len() ==> is_read(x.params@, x.contract.events@, #[trigger] x.masked@[i])
}

// ---------------------------------------------------------------- Sums
/// The value of a variable, or 0 where it has none.
spec fn var0(args: Args, pt: Point, v: VarData) -> int {
    match var_val(args, pt, v.den()) {
        Some(x) => x,
        None => 0,
    }
}

spec fn word0(m: Mem, args: Args, pt: Point, w: WordData) -> int {
    match word_value(m, args, pt, w.den()) {
        Some(x) => x,
        None => 0,
    }
}

spec fn terms0(args: Args, pt: Point, ts: Seq<(i64, VarData)>) -> int
    decreases ts.len(),
{
    if ts.len() == 0 {
        0
    } else {
        terms0(args, pt, ts.drop_last()) + ts.last().0 * var0(args, pt, ts.last().1)
    }
}

spec fn words0(m: Mem, args: Args, pt: Point, ws: Seq<(i64, WordData)>) -> int
    decreases ws.len(),
{
    if ws.len() == 0 {
        0
    } else {
        words0(m, args, pt, ws.drop_last()) + ws.last().0 * word0(m, args, pt, ws.last().1)
    }
}

/// The value of `a`, where what has none counts 0.
spec fn sum0(m: Mem, args: Args, pt: Point, a: AffineData) -> int {
    a.linear.constant + terms0(args, pt, a.linear.terms@) + words0(m, args, pt, a.words@)
}

/// Each variable of the first `n` terms has a value.
spec fn vars_known(args: Args, pt: Point, l: LinearData, n: int) -> bool {
    forall|i: int| 0 <= i < n ==> var_val(args, pt, (#[trigger] l.terms@[i]).1.den()) is Some
}

proof fn lemma_terms0(args: Args, pt: Point, l: LinearData, n: int)
    requires
        0 <= n <= l.terms@.len(),
    ensures
        sum_terms(args, pt, l.den().terms, n as nat) is Some <==> vars_known(args, pt, l, n),
        sum_terms(args, pt, l.den().terms, n as nat) matches Some(x) ==> x == terms0(
            args,
            pt,
            l.terms@.take(n),
        ),
    decreases n,
{
    if n > 0 {
        lemma_terms0(args, pt, l, n - 1);
        assert(l.terms@.take(n).drop_last() =~= l.terms@.take(n - 1));
        assert(l.den().terms[n - 1] == (l.terms@[n - 1].0 as int, l.terms@[n - 1].1.den()));
    }
}

proof fn lemma_linear0(args: Args, pt: Point, l: LinearData)
    requires
        l.stride_terms@.len() == 0,
    ensures
        eval_linear(args, pt, l.den()) is Some <==> vars_known(args, pt, l, l.terms@.len() as int),
        eval_linear(args, pt, l.den()) matches Some(x) ==> x == l.constant + terms0(
            args,
            pt,
            l.terms@,
        ),
{
    lemma_terms0(args, pt, l, l.terms@.len() as int);
    assert(l.terms@.take(l.terms@.len() as int) =~= l.terms@);
    assert(sum_strides(args, pt, l.den().stride_terms, 0) == Some(0int));
}

/// Each of the first `n` words has a value.
spec fn words_known(m: Mem, args: Args, pt: Point, a: AffineData, n: int) -> bool {
    forall|i: int| 0 <= i < n ==> word_value(m, args, pt, (#[trigger] a.words@[i]).1.den()) is Some
}

proof fn lemma_words0(m: Mem, args: Args, pt: Point, a: AffineData, n: int)
    requires
        0 <= n <= a.words@.len(),
    ensures
        sum_words(m, args, pt, a.den().words, n as nat) is Some <==> words_known(m, args, pt, a, n),
        sum_words(m, args, pt, a.den().words, n as nat) matches Some(x) ==> x == words0(
            m,
            args,
            pt,
            a.words@.take(n),
        ),
    decreases n,
{
    if n > 0 {
        lemma_words0(m, args, pt, a, n - 1);
        assert(a.words@.take(n).drop_last() =~= a.words@.take(n - 1));
        assert(a.den().words[n - 1] == (a.words@[n - 1].0 as int, a.words@[n - 1].1.den()));
    }
}

proof fn lemma_affine0(m: Mem, args: Args, pt: Point, a: AffineData)
    requires
        a.linear.stride_terms@.len() == 0,
    ensures
        eval_affine(m, args, pt, a.den()) is Some <==> vars_known(
            args,
            pt,
            a.linear,
            a.linear.terms@.len() as int,
        ) && words_known(m, args, pt, a, a.words@.len() as int),
        eval_affine(m, args, pt, a.den()) matches Some(x) ==> x == sum0(m, args, pt, a),
{
    lemma_linear0(args, pt, a.linear);
    lemma_words0(m, args, pt, a, a.words@.len() as int);
    assert(a.words@.take(a.words@.len() as int) =~= a.words@);
}

proof fn lemma_term_set(args: Args, pt: Point, ts: Seq<(i64, VarData)>, i: int, n: i64)
    requires
        0 <= i < ts.len(),
    ensures
        terms0(args, pt, ts.update(i, (n, ts[i].1))) == terms0(args, pt, ts) + (n - ts[i].0) * var0(
            args,
            pt,
            ts[i].1,
        ),
    decreases ts.len(),
{
    let us = ts.update(i, (n, ts[i].1));
    let x = var0(args, pt, ts[i].1);
    if i == ts.len() - 1 {
        assert(us.drop_last() =~= ts.drop_last());
        lemma_mul_is_distributive_add_other_way(x, ts[i].0 as int, n - ts[i].0);
    } else {
        lemma_term_set(args, pt, ts.drop_last(), i, n);
        assert(us.drop_last() =~= ts.drop_last().update(i, (n, ts[i].1)));
    }
}

proof fn lemma_word_set(m: Mem, args: Args, pt: Point, ts: Seq<(i64, WordData)>, i: int, n: i64)
    requires
        0 <= i < ts.len(),
    ensures
        words0(m, args, pt, ts.update(i, (n, ts[i].1))) == words0(m, args, pt, ts) + (n - ts[i].0)
            * word0(m, args, pt, ts[i].1),
    decreases ts.len(),
{
    let us = ts.update(i, (n, ts[i].1));
    let x = word0(m, args, pt, ts[i].1);
    if i == ts.len() - 1 {
        assert(us.drop_last() =~= ts.drop_last());
        lemma_mul_is_distributive_add_other_way(x, ts[i].0 as int, n - ts[i].0);
    } else {
        lemma_word_set(m, args, pt, ts.drop_last(), i, n);
        assert(us.drop_last() =~= ts.drop_last().update(i, (n, ts[i].1)));
    }
}

/// `n` times `v` more.
fn add_term(ts: &mut Vec<(i64, VarData)>, n: i64, v: &VarData) -> (r: bool)
    ensures
        r ==> forall|args: Args, pt: Point| #[trigger]
            terms0(args, pt, final(ts)@) == terms0(args, pt, old(ts)@) + n * var0(args, pt, *v),
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            ts@ == old(ts)@,
        decreases ts@.len() - i,
    {
        if var_eq(&ts[i].1, v) {
            let Some(sum) = ts[i].0.checked_add(n) else {
                return false;
            };
            let ghost was = ts@;
            ts[i].0 = sum;
            proof {
                assert(ts@ =~= was.update(i as int, (sum, was[i as int].1)));
                assert forall|args: Args, pt: Point| #[trigger]
                    terms0(args, pt, ts@) == terms0(args, pt, was) + n * var0(args, pt, *v) by {
                    lemma_term_set(args, pt, was, i as int, sum);
                }
            }
            return true;
        }
        i += 1;
    }
    let ghost was = ts@;
    ts.push((n, v.clone()));
    proof {
        assert(ts@.drop_last() =~= was);
    }
    true
}

/// `n` times `w` more.
fn add_word(ts: &mut Vec<(i64, WordData)>, n: i64, w: &WordData) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            words0(m, args, pt, final(ts)@) == words0(m, args, pt, old(ts)@) + n * word0(
                m,
                args,
                pt,
                *w,
            ),
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            ts@ == old(ts)@,
        decreases ts@.len() - i,
    {
        if word_eq(&ts[i].1, w) {
            let Some(sum) = ts[i].0.checked_add(n) else {
                return false;
            };
            let ghost was = ts@;
            ts[i].0 = sum;
            proof {
                assert(ts@ =~= was.update(i as int, (sum, was[i as int].1)));
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    words0(m, args, pt, ts@) == words0(m, args, pt, was) + n * word0(
                        m,
                        args,
                        pt,
                        *w,
                    ) by {
                    lemma_word_set(m, args, pt, was, i as int, sum);
                }
            }
            return true;
        }
        i += 1;
    }
    let ghost was = ts@;
    ts.push((n, WordData { buffer: w.buffer, index: copy_linear(&w.index), kind: w.kind }));
    proof {
        assert(ts@.drop_last() =~= was);
    }
    true
}

// ---------------------------------------------------------------- A point sent to a point
/// Where each coordinate of the one point comes from: a coordinate of the other, or it is 0.
type Sent = Vec<Option<u64>>;

/// The point that `to` makes of `pt`.
spec fn sent(to: Seq<Option<u64>>, pt: Point) -> Point {
    Seq::new(
        to.len(),
        |k: int|
            match to[k] {
                Some(j) => pt[j as int],
                None => 0,
            },
    )
}

/// `to` names coordinates of a point of `n` alone.
spec fn names_below(to: Seq<Option<u64>>, n: int) -> bool {
    forall|k: int| 0 <= k < to.len() ==> ((#[trigger] to[k]) matches Some(j) ==> j < n)
}

/// `b` at `pt` is `a` at the point that `to` makes of `pt`.
#[verifier::opaque]
spec fn linear_sent(a: LinearData, b: LinearData, to: Seq<Option<u64>>, n: int) -> bool {
    forall|args: Args, pt: Point|
        pt.len() == n ==> #[trigger] eval_linear(args, pt, b.den()) == eval_linear(
            args,
            sent(to, pt),
            a.den(),
        )
}

/// The first `i` terms of `ts` at the point sent, against `us` at the point.
spec fn terms_sent(
    ts: Seq<(i64, VarData)>,
    i: int,
    us: Seq<(i64, VarData)>,
    to: Seq<Option<u64>>,
    n: int,
) -> bool {
    forall|args: Args, pt: Point|
        pt.len() == n ==> #[trigger] sum_terms(args, pt, dens(us), us.len()) == sum_terms(
            args,
            sent(to, pt),
            dens(ts),
            i as nat,
        )
}

spec fn dens(ts: Seq<(i64, VarData)>) -> Seq<(int, Var)> {
    ts.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den()))
}

/// A sum hangs on its first terms alone.
proof fn lemma_sum_prefix(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, n: nat)
    requires
        n <= a.len(),
        n <= b.len(),
        forall|i: int| 0 <= i < n ==> a[i] == b[i],
    ensures
        sum_terms(args, pt, a, n) == sum_terms(args, pt, b, n),
    decreases n,
{
    if n > 0 {
        lemma_sum_prefix(args, pt, a, b, (n - 1) as nat);
    }
}

/// `l` with its coordinates by `to`. Nothing where it has a stride, or the item in another form.
fn moved_linear(l: &LinearData, to: &Sent, n: Ghost<int>) -> (r: Option<LinearData>)
    requires
        names_below(to@, n@),
    ensures
        r matches Some(b) ==> b.stride_terms@.len() == 0 && linear_sent(*l, b, to@, n@),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut i: usize = 0;
    proof {
        assert forall|args: Args, pt: Point| pt.len() == n@ implies #[trigger] sum_terms(
            args,
            pt,
            dens(terms@),
            0,
        ) == sum_terms(args, sent(to@, pt), dens(l.terms@), 0) by {}
    }
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            names_below(to@, n@),
            terms_sent(l.terms@, i as int, terms@, to@, n@),
        decreases l.terms@.len() - i,
    {
        let (by, v) = (l.terms[i].0, &l.terms[i].1);
        let ghost was = terms@;
        match v {
            VarData::Dim(k) => {
                if *k >= to.len() as u64 {
                    return None;
                }
                if let Some(j) = to[*k as usize] {
                    terms.push((by, VarData::Dim(j)));
                    proof {
                        lemma_pushed(l.terms@, i as int, was, to@, n@, VarData::Dim(j));
                    }
                } else {
                    proof {
                        lemma_dropped(l.terms@, i as int, was, to@, n@);
                    }
                }
            },
            VarData::Param(p) => {
                terms.push((by, VarData::Param(*p)));
                proof {
                    lemma_pushed(l.terms@, i as int, was, to@, n@, VarData::Param(*p));
                }
            },
            _ => return None,
        }
        i += 1;
    }
    let b = LinearData { constant: l.constant, terms, stride_terms: Vec::new() };
    proof {
        reveal(linear_sent);
        assert(b.den().terms =~= dens(terms@) && l.den().terms =~= dens(l.terms@));
        assert forall|args: Args, pt: Point| pt.len() == n@ implies #[trigger] eval_linear(
            args,
            pt,
            b.den(),
        ) == eval_linear(args, sent(to@, pt), l.den()) by {
            assert(sum_terms(args, pt, dens(terms@), terms@.len()) == sum_terms(
                args,
                sent(to@, pt),
                dens(l.terms@),
                l.terms@.len(),
            ));
            assert(sum_strides(args, pt, b.den().stride_terms, 0) == Some(0int));
            assert(sum_strides(args, sent(to@, pt), l.den().stride_terms, 0) == Some(0int));
        }
    }
    Some(b)
}

/// One term more on both sides, with one value.
proof fn lemma_pushed(
    ts: Seq<(i64, VarData)>,
    i: int,
    us: Seq<(i64, VarData)>,
    to: Seq<Option<u64>>,
    n: int,
    v: VarData,
)
    requires
        0 <= i < ts.len(),
        names_below(to, n),
        terms_sent(ts, i, us, to, n),
        match (ts[i].1, v) {
            (VarData::Dim(k), VarData::Dim(j)) => k < to.len() && to[k as int] == Some(j),
            (VarData::Param(p), VarData::Param(q)) => p == q,
            _ => false,
        },
    ensures
        terms_sent(ts, i + 1, us.push((ts[i].0, v)), to, n),
{
    let vs = us.push((ts[i].0, v));
    assert forall|args: Args, pt: Point| pt.len() == n implies #[trigger] sum_terms(
        args,
        pt,
        dens(vs),
        vs.len(),
    ) == sum_terms(args, sent(to, pt), dens(ts), (i + 1) as nat) by {
        lemma_sum_prefix(args, pt, dens(us), dens(vs), us.len());
        assert(sum_terms(args, pt, dens(us), us.len()) == sum_terms(
            args,
            sent(to, pt),
            dens(ts),
            i as nat,
        ));
        assert(dens(vs)[us.len() as int] == (ts[i].0 as int, v.den()));
        assert(dens(ts)[i] == (ts[i].0 as int, ts[i].1.den()));
        assert(var_val(args, pt, v.den()) == var_val(args, sent(to, pt), ts[i].1.den()));
    }
}

/// A term of a coordinate that is 0.
proof fn lemma_dropped(
    ts: Seq<(i64, VarData)>,
    i: int,
    us: Seq<(i64, VarData)>,
    to: Seq<Option<u64>>,
    n: int,
)
    requires
        0 <= i < ts.len(),
        terms_sent(ts, i, us, to, n),
        ts[i].1 matches VarData::Dim(k) && k < to.len() && to[k as int] is None,
    ensures
        terms_sent(ts, i + 1, us, to, n),
{
    assert forall|args: Args, pt: Point| pt.len() == n implies #[trigger] sum_terms(
        args,
        pt,
        dens(us),
        us.len(),
    ) == sum_terms(args, sent(to, pt), dens(ts), (i + 1) as nat) by {
        assert(dens(ts)[i] == (ts[i].0 as int, ts[i].1.den()));
        assert(var_val(args, sent(to, pt), ts[i].1.den()) == Some(0int));
        assert(ts[i].0 as int * 0 == 0);
    }
}

/// `b` at `pt` is `a` at the point that `to` makes of `pt`, whatever the memory holds.
spec fn affine_sent(a: AffineData, b: AffineData, to: Seq<Option<u64>>, n: int) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        pt.len() == n ==> #[trigger] eval_affine(m, args, pt, b.den()) == eval_affine(
            m,
            args,
            sent(to, pt),
            a.den(),
        )
}

/// The word `y` at the point is `x` at the point sent.
#[verifier::opaque]
spec fn word_sent(x: WordData, y: WordData, to: Seq<Option<u64>>, n: int) -> bool {
    y.buffer == x.buffer && y.kind == x.kind && linear_sent(x.index, y.index, to, n)
}

/// `w` with its coordinates by `to`.
fn moved_word(w: &WordData, to: &Sent, n: Ghost<int>) -> (r: Option<WordData>)
    requires
        names_below(to@, n@),
    ensures
        r matches Some(y) ==> word_sent(*w, y, to@, n@),
{
    reveal(word_sent);
    match moved_linear(&w.index, to, n) {
        Some(index) => Some(WordData { buffer: w.buffer, index, kind: w.kind }),
        None => None,
    }
}

spec fn words_sent(
    ts: Seq<(i64, WordData)>,
    i: int,
    us: Seq<(i64, WordData)>,
    to: Seq<Option<u64>>,
    n: int,
) -> bool {
    &&& us.len() == i <= ts.len()
    &&& forall|k: int|
        0 <= k < i ==> (#[trigger] us[k]).0 == ts[k].0 && word_sent(ts[k].1, us[k].1, to, n)
}

proof fn lemma_words_sent(
    m: Mem,
    args: Args,
    pt: Point,
    a: AffineData,
    b: AffineData,
    to: Seq<Option<u64>>,
    n: nat,
)
    requires
        words_sent(a.words@, a.words@.len() as int, b.words@, to, pt.len() as int),
        n <= a.words@.len(),
    ensures
        sum_words(m, args, pt, b.den().words, n) == sum_words(
            m,
            args,
            sent(to, pt),
            a.den().words,
            n,
        ),
    decreases n,
{
    reveal(word_sent);
    reveal(linear_sent);
    if n > 0 {
        lemma_words_sent(m, args, pt, a, b, to, (n - 1) as nat);
        let (x, y) = (a.words@[n - 1], b.words@[n - 1]);
        assert(a.den().words[n - 1] == (x.0 as int, x.1.den()));
        assert(b.den().words[n - 1] == (y.0 as int, y.1.den()));
        assert(eval_linear(args, pt, y.1.index.den()) == eval_linear(
            args,
            sent(to, pt),
            x.1.index.den(),
        ));
    }
}

/// The words of `ws` with their coordinates by `to`.
fn moved_words(ws: &Vec<(i64, WordData)>, to: &Sent, n: Ghost<int>) -> (r: Option<
    Vec<(i64, WordData)>,
>)
    requires
        names_below(to@, n@),
    ensures
        r matches Some(us) ==> words_sent(ws@, ws@.len() as int, us@, to@, n@),
{
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let mut i: usize = 0;
    while i < ws.len()
        invariant
            i <= ws@.len(),
            names_below(to@, n@),
            words_sent(ws@, i as int, words@, to@, n@),
        decreases ws@.len() - i,
    {
        let Some(word) = moved_word(&ws[i].1, to, n) else {
            return None;
        };
        words.push((ws[i].0, word));
        i += 1;
    }
    Some(words)
}

/// `a` with its coordinates by `to`.
fn moved(a: &AffineData, to: &Sent, n: Ghost<int>) -> (r: Option<AffineData>)
    requires
        names_below(to@, n@),
    ensures
        r matches Some(b) ==> b.linear.stride_terms@.len() == 0 && affine_sent(*a, b, to@, n@),
{
    let (Some(linear), Some(words)) = (
        moved_linear(&a.linear, to, n),
        moved_words(&a.words, to, n),
    ) else {
        return None;
    };
    let b = AffineData { linear, words };
    proof {
        reveal(linear_sent);
        assert forall|m: Mem, args: Args, pt: Point| pt.len() == n@ implies #[trigger] eval_affine(
            m,
            args,
            pt,
            b.den(),
        ) == eval_affine(m, args, sent(to@, pt), a.den()) by {
            lemma_words_sent(m, args, pt, *a, b, to@, a.words@.len());
            assert(eval_linear(args, pt, b.linear.den()) == eval_linear(
                args,
                sent(to@, pt),
                a.linear.den(),
            ));
        }
    }
    Some(b)
}

// ---------------------------------------------------------------- One sum against others
/// `sum` less `b`.
fn less(sum: &mut AffineData, b: &AffineData) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            sum0(m, args, pt, *final(sum)) == sum0(m, args, pt, *old(sum)) - sum0(m, args, pt, *b),
{
    let ghost was = *sum;
    let Some(constant) = sum.linear.constant.checked_sub(b.linear.constant) else {
        return false;
    };
    sum.linear.constant = constant;
    let mut i: usize = 0;
    while i < b.linear.terms.len()
        invariant
            i <= b.linear.terms@.len(),
            sum.words == was.words,
            sum.linear.constant == was.linear.constant - b.linear.constant,
            forall|args: Args, pt: Point| #[trigger]
                terms0(args, pt, sum.linear.terms@) == terms0(args, pt, was.linear.terms@) - terms0(
                    args,
                    pt,
                    b.linear.terms@.take(i as int),
                ),
        decreases b.linear.terms@.len() - i,
    {
        let t = &b.linear.terms[i];
        let ghost before = sum.linear.terms@;
        let Some(by) = 0i64.checked_sub(t.0) else {
            return false;
        };
        if !add_term(&mut sum.linear.terms, by, &t.1) {
            return false;
        }
        proof {
            assert(b.linear.terms@.take(i + 1).drop_last() =~= b.linear.terms@.take(i as int));
            assert forall|args: Args, pt: Point| #[trigger]
                terms0(args, pt, sum.linear.terms@) == terms0(args, pt, was.linear.terms@) - terms0(
                    args,
                    pt,
                    b.linear.terms@.take(i + 1),
                ) by {
                let x = var0(args, pt, t.1);
                assert(terms0(args, pt, before) == terms0(args, pt, was.linear.terms@) - terms0(
                    args,
                    pt,
                    b.linear.terms@.take(i as int),
                ));
                lemma_mul_unary_negation(t.0 as int, x);
            }
        }
        i += 1;
    }
    assert(b.linear.terms@.take(i as int) =~= b.linear.terms@);
    let ghost linear = sum.linear;
    let mut k: usize = 0;
    while k < b.words.len()
        invariant
            k <= b.words@.len(),
            sum.linear == linear,
            forall|m: Mem, args: Args, pt: Point| #[trigger]
                words0(m, args, pt, sum.words@) == words0(m, args, pt, was.words@) - words0(
                    m,
                    args,
                    pt,
                    b.words@.take(k as int),
                ),
        decreases b.words@.len() - k,
    {
        let t = &b.words[k];
        let ghost before = sum.words@;
        let Some(by) = 0i64.checked_sub(t.0) else {
            return false;
        };
        if !add_word(&mut sum.words, by, &t.1) {
            return false;
        }
        proof {
            assert(b.words@.take(k + 1).drop_last() =~= b.words@.take(k as int));
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                words0(m, args, pt, sum.words@) == words0(m, args, pt, was.words@) - words0(
                    m,
                    args,
                    pt,
                    b.words@.take(k + 1),
                ) by {
                let x = word0(m, args, pt, t.1);
                assert(words0(m, args, pt, before) == words0(m, args, pt, was.words@) - words0(
                    m,
                    args,
                    pt,
                    b.words@.take(k as int),
                ));
                lemma_mul_unary_negation(t.0 as int, x);
            }
        }
        k += 1;
    }
    assert(b.words@.take(k as int) =~= b.words@);
    true
}

/// Nothing is left of `a` but its constant and, where `more`, coordinates that can only add to it.
fn check_only(a: &AffineData, more: bool) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point|
            (forall|j: int| 0 <= j < pt.len() ==> pt[j] >= 0) ==> if more {
                #[trigger] sum0(m, args, pt, *a) >= a.linear.constant
            } else {
                sum0(m, args, pt, *a) == a.linear.constant
            },
{
    let mut i: usize = 0;
    while i < a.linear.terms.len()
        invariant
            i <= a.linear.terms@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] a.linear.terms@[j]).0 == 0 || more
                    && a.linear.terms@[j].0 > 0 && a.linear.terms@[j].1 is Dim,
        decreases a.linear.terms@.len() - i,
    {
        let t = &a.linear.terms[i];
        let is_coordinate = match t.1 {
            VarData::Dim(_) => true,
            _ => false,
        };
        if t.0 != 0 && !(more && t.0 > 0 && is_coordinate) {
            return false;
        }
        i += 1;
    }
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|j: int| 0 <= j < k ==> (#[trigger] a.words@[j]).0 == 0,
        decreases a.words@.len() - k,
    {
        if a.words[k].0 != 0 {
            return false;
        }
        k += 1;
    }
    proof {
        assert forall|m: Mem, args: Args, pt: Point|
            (forall|j: int| 0 <= j < pt.len() ==> pt[j] >= 0) implies if more {
            #[trigger] sum0(m, args, pt, *a) >= a.linear.constant
        } else {
            sum0(m, args, pt, *a) == a.linear.constant
        } by {
            lemma_terms_only(args, pt, a.linear.terms@, more);
            lemma_words_gone(m, args, pt, a.words@);
        }
    }
    true
}

proof fn lemma_terms_only(args: Args, pt: Point, ts: Seq<(i64, VarData)>, more: bool)
    requires
        forall|j: int| 0 <= j < pt.len() ==> pt[j] >= 0,
        forall|j: int|
            0 <= j < ts.len() ==> (#[trigger] ts[j]).0 == 0 || more && ts[j].0 > 0
                && ts[j].1 is Dim,
    ensures
        terms0(args, pt, ts) >= 0,
        !more ==> terms0(args, pt, ts) == 0,
    decreases ts.len(),
{
    if ts.len() > 0 {
        let (us, t) = (ts.drop_last(), ts.last());
        assert forall|j: int| 0 <= j < us.len() implies (#[trigger] us[j]).0 == 0 || more && us[j].0
            > 0 && us[j].1 is Dim by {
            assert(us[j] == ts[j]);
        }
        lemma_terms_only(args, pt, us, more);
        assert(t == ts[ts.len() - 1]);
        let x = var0(args, pt, t.1);
        if t.0 != 0 {
            assert(x >= 0);
            lemma_mul_nonnegative(t.0 as int, x);
        }
    }
}

proof fn lemma_words_gone(m: Mem, args: Args, pt: Point, ts: Seq<(i64, WordData)>)
    requires
        forall|j: int| 0 <= j < ts.len() ==> (#[trigger] ts[j]).0 == 0,
    ensures
        words0(m, args, pt, ts) == 0,
    decreases ts.len(),
{
    if ts.len() > 0 {
        assert forall|j: int| 0 <= j < ts.drop_last().len() implies (#[trigger] ts.drop_last()[j]).0
            == 0 by {
            assert(ts.drop_last()[j] == ts[j]);
        }
        lemma_words_gone(m, args, pt, ts.drop_last());
        assert(ts.last() == ts[ts.len() - 1]);
        assert(0 * word0(m, args, pt, ts.last().1) == 0);
    }
}

// ---------------------------------------------------------------- One view in another
/// The words of `a` stand in `g` or in `h` too, and its variables are parameters of `ps` or
/// coordinates below `n`: `a` has a value where these have.
fn check_known(a: &AffineData, g: &AffineData, h: &AffineData, ps: &Vec<Ivl>, n: usize) -> (r: bool)
    requires
        a.linear.stride_terms@.len() == 0,
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point|
            args_in(args, ps@) && pt.len() == n && words_known(
                m,
                args,
                pt,
                *g,
                g.words@.len() as int,
            ) && words_known(m, args, pt, *h, h.words@.len() as int) ==> #[trigger] eval_affine(
                m,
                args,
                pt,
                a.den(),
            ) is Some,
{
    let mut i: usize = 0;
    while i < a.linear.terms.len()
        invariant
            i <= a.linear.terms@.len(),
            forall|j: int|
                0 <= j < i ==> match (#[trigger] a.linear.terms@[j]).1 {
                    VarData::Dim(k) => k < n,
                    VarData::Param(p) => p.0 < ps@.len(),
                    _ => false,
                },
        decreases a.linear.terms@.len() - i,
    {
        let ok = match &a.linear.terms[i].1 {
            VarData::Dim(k) => *k < n as u64,
            VarData::Param(p) => p.0 < ps.len() as u64,
            _ => false,
        };
        if !ok {
            return false;
        }
        i += 1;
    }
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|j: int|
                0 <= j < k ==> has_word(#[trigger] a.words@[j].1, *g) || has_word(
                    a.words@[j].1,
                    *h,
                ),
        decreases a.words@.len() - k,
    {
        if !check_has_word(&a.words[k].1, g) && !check_has_word(&a.words[k].1, h) {
            return false;
        }
        k += 1;
    }
    proof {
        assert forall|m: Mem, args: Args, pt: Point|
            args_in(args, ps@) && pt.len() == n && words_known(
                m,
                args,
                pt,
                *g,
                g.words@.len() as int,
            ) && words_known(m, args, pt, *h, h.words@.len() as int) implies #[trigger] eval_affine(
            m,
            args,
            pt,
            a.den(),
        ) is Some by {
            lemma_params_ints(args, ps@);
            lemma_affine0(m, args, pt, *a);
            assert forall|j: int| 0 <= j < a.linear.terms@.len() implies var_val(
                args,
                pt,
                (#[trigger] a.linear.terms@[j]).1.den(),
            ) is Some by {}
            assert forall|j: int| 0 <= j < a.words@.len() implies word_value(
                m,
                args,
                pt,
                (#[trigger] a.words@[j]).1.den(),
            ) is Some by {
                let w = a.words@[j].1;
                if has_word(w, *g) {
                    lemma_has_word(m, args, pt, w, *g);
                } else {
                    lemma_has_word(m, args, pt, w, *h);
                }
            }
        }
    }
    true
}

spec fn has_word(w: WordData, a: AffineData) -> bool {
    exists|x: int| 0 <= x < a.words@.len() && (#[trigger] a.words@[x]).1.den() == w.den()
}

/// A word that stands in `a` has a value where each word of `a` has.
proof fn lemma_has_word(m: Mem, args: Args, pt: Point, w: WordData, a: AffineData)
    requires
        has_word(w, a),
        words_known(m, args, pt, a, a.words@.len() as int),
    ensures
        word_value(m, args, pt, w.den()) is Some,
{
    let x = choose|x: int| 0 <= x < a.words@.len() && (#[trigger] a.words@[x]).1.den() == w.den();
    assert(word_value(m, args, pt, a.words@[x].1.den()) is Some);
}

fn check_has_word(w: &WordData, a: &AffineData) -> (r: bool)
    ensures
        r ==> has_word(*w, *a),
{
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
        decreases a.words@.len() - i,
    {
        if word_eq(&a.words[i].1, w) {
            return true;
        }
        i += 1;
    }
    false
}

/// A point with no coordinate below 0.
spec fn counts(pt: Point) -> bool {
    forall|j: int| 0 <= j < pt.len() ==> pt[j] >= 0
}

/// What `a` is at the point sent by `to`, against the sum of `g` and `h` at the point: no less
/// where `more`, else the same. Of a point that `own` sends to itself.
fn check_against(
    a: &AffineData,
    to: &Sent,
    g: &AffineData,
    h: &AffineData,
    own: &Sent,
    ps: &Vec<Ivl>,
    more: bool,
) -> (r: bool)
    requires
        names_below(to@, own@.len() as int),
        names_below(own@, own@.len() as int),
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point|
            args_in(args, ps@) && counts(pt) && sent(own@, pt) == pt && pt.len() == own@.len()
                && eval_affine(m, args, pt, g.den()) is Some && eval_affine(
                m,
                args,
                pt,
                h.den(),
            ) is Some ==> {
                let sum = eval_affine(m, args, pt, g.den())->0 + eval_affine(
                    m,
                    args,
                    pt,
                    h.den(),
                )->0;
                &&& #[trigger] eval_affine(m, args, sent(to@, pt), a.den()) matches Some(z)
                    && if more {
                    z >= sum
                } else {
                    z == sum
                }
            },
{
    let n = own.len();
    let ghost at = n as int;
    let (Some(mut sum), Some(x), Some(y)) = (
        moved(a, to, Ghost(at)),
        moved(g, own, Ghost(at)),
        moved(h, own, Ghost(at)),
    ) else {
        return false;
    };
    let ghost whole = sum;
    if !check_known(&sum, &x, &y, ps, n) || !less(&mut sum, &x) {
        return false;
    }
    let ghost once = sum;
    if !less(&mut sum, &y) || !check_only(&sum, more) || sum.linear.constant < 0 || (!more
        && sum.linear.constant != 0) {
        return false;
    }
    proof {
        assert forall|m: Mem, args: Args, pt: Point|
            args_in(args, ps@) && counts(pt) && sent(own@, pt) == pt && pt.len() == own@.len()
                && eval_affine(m, args, pt, g.den()) is Some && eval_affine(
                m,
                args,
                pt,
                h.den(),
            ) is Some implies {
            let sum = eval_affine(m, args, pt, g.den())->0 + eval_affine(m, args, pt, h.den())->0;
            &&& #[trigger] eval_affine(m, args, sent(to@, pt), a.den()) matches Some(z) && if more {
                z >= sum
            } else {
                z == sum
            }
        } by {
            assert(eval_affine(m, args, pt, x.den()) == eval_affine(m, args, pt, g.den()));
            assert(eval_affine(m, args, pt, y.den()) == eval_affine(m, args, pt, h.den()));
            assert(eval_affine(m, args, pt, whole.den()) == eval_affine(
                m,
                args,
                sent(to@, pt),
                a.den(),
            ));
            lemma_affine0(m, args, pt, x);
            lemma_affine0(m, args, pt, y);
            lemma_affine0(m, args, pt, whole);
            assert(sum0(m, args, pt, once) == sum0(m, args, pt, whole) - sum0(m, args, pt, x));
            assert(sum0(m, args, pt, sum) == sum0(m, args, pt, once) - sum0(m, args, pt, y));
        }
    }
    true
}

proof fn lemma_params_alike(args: Args, l: LinearData, p: Point, q: Point, n: nat)
    requires
        n <= l.terms@.len(),
        forall|i: int| 0 <= i < l.terms@.len() ==> (#[trigger] l.terms@[i]).1 is Param,
    ensures
        sum_terms(args, p, l.den().terms, n) == sum_terms(args, q, l.den().terms, n),
    decreases n,
{
    if n > 0 {
        lemma_params_alike(args, l, p, q, (n - 1) as nat);
        assert(l.terms@[n - 1].1 is Param);
        assert(l.den().terms[n - 1] == (l.terms@[n - 1].0 as int, l.terms@[n - 1].1.den()));
    }
}

/// The most that `l` gets, a sum of parameters in their ranges.
pub(super) fn top(l: &LinearData, ps: &Vec<Ivl>) -> (r: Option<i64>)
    ensures
        r matches Some(t) ==> forall|args: Args, pt: Point|
            args_in(args, ps@) ==> (#[trigger] eval_linear(args, pt, l.den()) matches Some(x) && x
                <= t),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] l.terms@[j]).1 is Param,
        decreases l.terms@.len() - i,
    {
        match l.terms[i].1 {
            VarData::Param(_) => {},
            _ => return None,
        }
        i += 1;
    }
    let none: Vec<Ivl> = Vec::new();
    let Some(s) = linear_range(l, ps, &none) else {
        return None;
    };
    proof {
        assert forall|args: Args, pt: Point| args_in(args, ps@) implies (#[trigger] eval_linear(
            args,
            pt,
            l.den(),
        ) matches Some(x) && x <= s.1) by {
            let e: Point = Seq::empty();
            reveal(in_ranges);
            assert(in_ranges(args, e, ps@, none@));
            assert(val_in(eval_linear(args, e, l.den()), s));
            lemma_params_alike(args, *l, pt, e, l.terms@.len());
            assert(sum_strides(args, pt, l.den().stride_terms, 0) == Some(0int));
            assert(sum_strides(args, e, l.den().stride_terms, 0) == Some(0int));
        }
    }
    Some(s.1)
}

/// `own` sends each point of the box to itself: it leaves a coordinate out only where it has one
/// place.
spec fn stays(own: Seq<Option<u64>>, bounds: Seq<LinearData>, ps: Seq<Ivl>) -> bool {
    &&& own.len() == bounds.len()
    &&& forall|k: int|
        0 <= k < own.len() ==> match #[trigger] own[k] {
            Some(j) => j == k,
            None => forall|args: Args, pt: Point|
                args_in(args, ps) ==> (#[trigger] eval_linear(
                    args,
                    pt,
                    bounds[k].den(),
                ) matches Some(x) && x <= 1),
        }
}

fn own_of(bounds: &Vec<LinearData>, ps: &Vec<Ivl>) -> (r: Sent)
    ensures
        stays(r@, bounds@, ps@),
{
    let mut own: Sent = Vec::new();
    let mut k: usize = 0;
    while k < bounds.len()
        invariant
            k <= bounds@.len(),
            own@.len() == k,
            stays(own@, bounds@.take(k as int), ps@),
        decreases bounds@.len() - k,
    {
        let one = match top(&bounds[k], ps) {
            Some(t) => t <= 1,
            None => false,
        };
        let ghost was = own@;
        own.push(
            if one {
                None
            } else {
                Some(k as u64)
            },
        );
        proof {
            assert forall|j: int| 0 <= j < own@.len() implies match #[trigger] own@[j] {
                Some(i) => i == j,
                None => forall|args: Args, pt: Point|
                    args_in(args, ps@) ==> (#[trigger] eval_linear(
                        args,
                        pt,
                        bounds@.take(k + 1)[j].den(),
                    ) matches Some(x) && x <= 1),
            } by {
                if j < k {
                    assert(own@[j] == was[j]);
                    assert(bounds@.take(k + 1)[j] == bounds@.take(k as int)[j]);
                }
            }
        }
        k += 1;
    }
    assert(bounds@.take(k as int) =~= bounds@);
    own
}

proof fn lemma_stays(own: Seq<Option<u64>>, v: ViewData, ps: Seq<Ivl>, args: Args, pt: Point)
    requires
        stays(own, v.bounds@, ps),
        args_in(args, ps),
        in_box(args, pt, v.rank as nat, linears_den(v.bounds@)),
    ensures
        pt.len() == own.len(),
        counts(pt),
        sent(own, pt) == pt,
{
    let bs = linears_den(v.bounds@);
    assert forall|k: int| 0 <= k < pt.len() implies pt[k] >= 0 && #[trigger] sent(own, pt)[k]
        == pt[k] by {
        assert(bs[k] == v.bounds@[k].den());
        assert(eval_linear(args, pt, bs[k]) is Some);
        assert(own[k] is None ==> pt[k] < 1);
    }
    assert(sent(own, pt) =~= pt);
}

/// The coordinates of `l`: those of the same number in the other view.
fn by_number(to: &mut Sent, l: &LinearData, own: &Sent)
    requires
        names_below(old(to)@, own@.len() as int),
        names_below(own@, own@.len() as int),
    ensures
        final(to)@.len() == old(to)@.len(),
        names_below(final(to)@, own@.len() as int),
{
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            to@.len() == old(to)@.len(),
            names_below(to@, own@.len() as int),
            names_below(own@, own@.len() as int),
        decreases l.terms@.len() - i,
    {
        if let VarData::Dim(k) = l.terms[i].1 {
            if k < to.len() as u64 && k < own.len() as u64 {
                to.set(k as usize, own[k as usize]);
            }
        }
        i += 1;
    }
}

/// The coordinates of `l`: those with the same factor in `m`.
fn by_factor(to: &mut Sent, l: &LinearData, m: &LinearData, own: &Sent)
    requires
        names_below(old(to)@, own@.len() as int),
        names_below(own@, own@.len() as int),
    ensures
        final(to)@.len() == old(to)@.len(),
        names_below(final(to)@, own@.len() as int),
{
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            to@.len() == old(to)@.len(),
            names_below(to@, own@.len() as int),
            names_below(own@, own@.len() as int),
        decreases l.terms@.len() - i,
    {
        if let VarData::Dim(k) = l.terms[i].1 {
            let mut same: Option<u64> = None;
            let mut j: usize = 0;
            while j < m.terms.len()
                invariant
                    i < l.terms@.len(),
                    j <= m.terms@.len(),
                    names_below(own@, own@.len() as int),
                    same matches Some(x) ==> x < own@.len(),
                decreases m.terms@.len() - j,
            {
                if let VarData::Dim(x) = m.terms[j].1 {
                    if m.terms[j].0 == l.terms[i].0 && x < own.len() as u64 && same.is_none() {
                        same = own[x as usize];
                    }
                }
                j += 1;
            }
            if k < to.len() as u64 {
                to.set(k as usize, same);
            }
        }
        i += 1;
    }
}

/// A map of the points of `v` to those of `w` that is worth a question. Nothing is claimed of it: a
/// coordinate that a condition names is that of `v` with the same number, one that a cell hangs on
/// is the one with the same factor there, and any other is 0.
fn propose(v: &ViewData, w: &ViewData, own: &Sent) -> (to: Sent)
    requires
        names_below(own@, own@.len() as int),
    ensures
        to@.len() == w.bounds@.len(),
        names_below(to@, own@.len() as int),
{
    let mut to: Sent = Vec::new();
    while to.len() < w.bounds.len()
        invariant
            to@.len() <= w.bounds@.len(),
            names_below(to@, own@.len() as int),
        decreases w.bounds@.len() - to@.len(),
    {
        to.push(None);
    }
    let mut g: usize = 0;
    while g < w.guards.len()
        invariant
            to@.len() == w.bounds@.len(),
            names_below(to@, own@.len() as int),
            names_below(own@, own@.len() as int),
        decreases w.guards@.len() - g,
    {
        by_number(&mut to, &w.guards[g].linear, own);
        let mut k: usize = 0;
        while k < w.guards[g].words.len()
            invariant
                g < w.guards@.len(),
                to@.len() == w.bounds@.len(),
                names_below(to@, own@.len() as int),
                names_below(own@, own@.len() as int),
            decreases w.guards@[g as int].words@.len() - k,
        {
            by_number(&mut to, &w.guards[g].words[k].1.index, own);
            k += 1;
        }
        g += 1;
    }
    let mut c: usize = 0;
    while c < w.cells.len() && c < v.cells.len()
        invariant
            to@.len() == w.bounds@.len(),
            names_below(to@, own@.len() as int),
            names_below(own@, own@.len() as int),
        decreases w.cells@.len() - c,
    {
        let (x, y) = (&w.cells[c].offset, &v.cells[c].offset);
        let mut k: usize = 0;
        while k < x.words.len() && k < y.words.len()
            invariant
                to@.len() == w.bounds@.len(),
                names_below(to@, own@.len() as int),
                names_below(own@, own@.len() as int),
            decreases x.words@.len() - k,
        {
            by_factor(&mut to, &x.words[k].1.index, &y.words[k].1.index, own);
            k += 1;
        }
        by_factor(&mut to, &x.linear, &y.linear, own);
        c += 1;
    }
    to
}

/// Nothing: a sum of no terms.
fn nothing() -> (a: AffineData)
    ensures
        forall|m: Mem, args: Args, pt: Point| #[trigger]
            eval_affine(m, args, pt, a.den()) == Some(0int),
{
    let a = AffineData {
        linear: LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    };
    proof {
        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
            eval_affine(m, args, pt, a.den()) == Some(0int) by {
            assert(sum_terms(args, pt, a.den().linear.terms, 0) == Some(0int));
            assert(sum_strides(args, pt, a.den().linear.stride_terms, 0) == Some(0int));
            assert(sum_words(m, args, pt, a.den().words, 0) == Some(0int));
        }
    }
    a
}

/// `pt` is a point at which the box and the conditions of `v` hold, for arguments in their ranges.
spec fn at_point(ps: Seq<Ivl>, v: ViewData, m: Mem, args: Args, pt: Point) -> bool {
    args_in(args, ps) && point_ok(m, args, v.den(), pt)
}

/// The condition `a` holds at the point sent: it follows from one or two conditions of `v`.
fn check_follows(a: &AffineData, to: &Sent, v: &ViewData, own: &Sent, ps: &Vec<Ivl>) -> (r: bool)
    requires
        names_below(to@, own@.len() as int),
        names_below(own@, own@.len() as int),
        stays(own@, v.bounds@, ps@),
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            at_point(ps@, *v, m, args, pt) ==> (eval_affine(
                m,
                args,
                sent(to@, pt),
                a.den(),
            ) matches Some(z) && z >= 0),
{
    let none = nothing();
    let mut i: usize = 0;
    while i < v.guards.len()
        invariant
            i <= v.guards@.len(),
            names_below(to@, own@.len() as int),
            names_below(own@, own@.len() as int),
            stays(own@, v.bounds@, ps@),
            forall|m: Mem, args: Args, pt: Point| #[trigger]
                eval_affine(m, args, pt, none.den()) == Some(0int),
        decreases v.guards@.len() - i,
    {
        if check_against(a, to, &v.guards[i], &none, own, ps, true) {
            proof {
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    at_point(ps@, *v, m, args, pt) implies (eval_affine(
                    m,
                    args,
                    sent(to@, pt),
                    a.den(),
                ) matches Some(z) && z >= 0) by {
                    lemma_guard_at(ps@, *v, m, args, pt, own@, i as int);
                    assert(eval_affine(m, args, pt, none.den()) == Some(0int));
                }
            }
            return true;
        }
        let mut j: usize = 0;
        while j < i
            invariant
                j <= i < v.guards@.len(),
                names_below(to@, own@.len() as int),
                names_below(own@, own@.len() as int),
                stays(own@, v.bounds@, ps@),
            decreases i - j,
        {
            if check_against(a, to, &v.guards[i], &v.guards[j], own, ps, true) {
                proof {
                    assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                        at_point(ps@, *v, m, args, pt) implies (eval_affine(
                        m,
                        args,
                        sent(to@, pt),
                        a.den(),
                    ) matches Some(z) && z >= 0) by {
                        lemma_guard_at(ps@, *v, m, args, pt, own@, i as int);
                        lemma_guard_at(ps@, *v, m, args, pt, own@, j as int);
                    }
                }
                return true;
            }
            j += 1;
        }
        i += 1;
    }
    false
}

/// Condition `i` at such a point, and what the point is like.
proof fn lemma_guard_at(
    ps: Seq<Ivl>,
    v: ViewData,
    m: Mem,
    args: Args,
    pt: Point,
    own: Seq<Option<u64>>,
    i: int,
)
    requires
        at_point(ps, v, m, args, pt),
        stays(own, v.bounds@, ps),
        0 <= i < v.guards@.len(),
    ensures
        eval_affine(m, args, pt, v.guards@[i].den()) matches Some(x) && x >= 0,
        pt.len() == own.len(),
        counts(pt),
        sent(own, pt) == pt,
{
    reveal(ViewData::den);
    lemma_stays(own, v, ps, args, pt);
    assert(affines_den(v.guards@)[i] == v.guards@[i].den());
}

/// Cell by cell, so all of them.
proof fn lemma_cells_in(
    ps: Seq<Ivl>,
    own: Seq<Option<u64>>,
    to: Seq<Option<u64>>,
    v: ViewData,
    w: ViewData,
    x: At,
)
    requires
        at_point(ps, v, x.m, x.args, x.pt),
        stays(own, v.bounds@, ps),
        v.cells@.len() == w.cells@.len(),
        forall|j: int|
            0 <= j < v.cells@.len() ==> cell_in(ps, own, to, #[trigger] v.cells@[j], w.cells@[j]),
    ensures
        cells_bytes(x.m, x.args, x.pt, v.den().cells).subset_of(
            cells_bytes(x.m, x.args, sent(to, x.pt), w.den().cells),
        ),
{
    let At { m, args, pt } = x;
    reveal(cell_in);
    reveal(ViewData::den);
    lemma_stays(own, v, ps, args, pt);
    let (a, b, q) = (v.den().cells, w.den().cells, sent(to, pt));
    assert forall|y: Addr| #[trigger] cells_bytes(m, args, pt, a).contains(y) implies cells_bytes(
        m,
        args,
        q,
        b,
    ).contains(y) by {
        let j = choose|j: int|
            0 <= j < a.len() && #[trigger] cell_bytes(m, args, pt, a[j]).contains(y);
        assert(a[j] == v.cells@[j].den() && b[j] == w.cells@[j].den());
        assert(cell_in(ps, own, to, v.cells@[j], w.cells@[j]));
        assert(cell_bytes(m, args, pt, v.cells@[j].den()).subset_of(
            cell_bytes(m, args, q, w.cells@[j].den()),
        ));
        assert(cell_bytes(m, args, q, b[j]).contains(y));
    }
}

/// One cell of `y`, from what is known of its place.
proof fn lemma_cell_in(
    ps: Seq<Ivl>,
    own: Seq<Option<u64>>,
    to: Seq<Option<u64>>,
    y: CellData,
    x: CellData,
)
    requires
        x.buffer.0 == y.buffer.0,
        x.width == y.width,
        forall|m: Mem, args: Args, pt: Point|
            args_in(args, ps) && counts(pt) && sent(own, pt) == pt && pt.len() == own.len()
                && eval_affine(m, args, pt, y.offset.den()) is Some ==> #[trigger] eval_affine(
                m,
                args,
                sent(to, pt),
                x.offset.den(),
            ) == eval_affine(m, args, pt, y.offset.den()),
    ensures
        cell_in(ps, own, to, y, x),
{
    reveal(cell_in);
    assert forall|m: Mem, args: Args, pt: Point|
        args_in(args, ps) && counts(pt) && sent(own, pt) == pt && pt.len()
            == own.len() implies #[trigger] cell_bytes(m, args, pt, y.den()).subset_of(
        cell_bytes(m, args, sent(to, pt), x.den()),
    ) by {
        if eval_affine(m, args, pt, y.offset.den()) is Some {
            assert(eval_affine(m, args, sent(to, pt), x.offset.den()) == eval_affine(
                m,
                args,
                pt,
                y.offset.den(),
            ));
        }
    }
}

/// Whether the bytes of cell `y` are among those of `x` at the point sent.
fn check_cell(
    y: &CellData,
    x: &CellData,
    to: &Sent,
    own: &Sent,
    ps: &Vec<Ivl>,
    none: &AffineData,
) -> (r: bool)
    requires
        names_below(to@, own@.len() as int),
        names_below(own@, own@.len() as int),
        forall|m: Mem, args: Args, pt: Point| #[trigger]
            eval_affine(m, args, pt, none.den()) == Some(0int),
    ensures
        r ==> cell_in(ps@, own@, to@, *y, *x),
{
    if x.buffer.0 != y.buffer.0 || x.width != y.width || !check_against(
        &x.offset,
        to,
        &y.offset,
        none,
        own,
        ps,
        false,
    ) {
        return false;
    }
    proof {
        assert forall|m: Mem, args: Args, pt: Point|
            args_in(args, ps@) && counts(pt) && sent(own@, pt) == pt && pt.len() == own@.len()
                && eval_affine(m, args, pt, y.offset.den()) is Some implies #[trigger] eval_affine(
            m,
            args,
            sent(to@, pt),
            x.offset.den(),
        ) == eval_affine(m, args, pt, y.offset.den()) by {
            assert(eval_affine(m, args, pt, none.den()) == Some(0int));
        }
        lemma_cell_in(ps@, own@, to@, *y, *x);
    }
    true
}

/// The cells of `v` at each of its points are those of `w` at the point sent.
fn check_cells(v: &ViewData, w: &ViewData, to: &Sent, own: &Sent, ps: &Vec<Ivl>) -> (r: bool)
    requires
        names_below(to@, own@.len() as int),
        names_below(own@, own@.len() as int),
    ensures
        r ==> v.cells@.len() == w.cells@.len() && forall|j: int|
            0 <= j < v.cells@.len() ==> cell_in(
                ps@,
                own@,
                to@,
                #[trigger] v.cells@[j],
                w.cells@[j],
            ),
{
    if v.cells.len() != w.cells.len() {
        return false;
    }
    let none = nothing();
    let mut k: usize = 0;
    while k < v.cells.len()
        invariant
            k <= v.cells@.len() == w.cells@.len(),
            names_below(to@, own@.len() as int),
            names_below(own@, own@.len() as int),
            forall|m: Mem, args: Args, pt: Point| #[trigger]
                eval_affine(m, args, pt, none.den()) == Some(0int),
            forall|j: int|
                0 <= j < k ==> cell_in(ps@, own@, to@, #[trigger] v.cells@[j], w.cells@[j]),
        decreases v.cells@.len() - k,
    {
        if !check_cell(&v.cells[k], &w.cells[k], to, own, ps, &none) {
            return false;
        }
        k += 1;
    }
    true
}

/// The bytes of cell `y` at a point are among those of `x` at the point sent.
#[verifier::opaque]
spec fn cell_in(
    ps: Seq<Ivl>,
    own: Seq<Option<u64>>,
    to: Seq<Option<u64>>,
    y: CellData,
    x: CellData,
) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        args_in(args, ps) && counts(pt) && sent(own, pt) == pt && pt.len() == own.len()
            ==> #[trigger] cell_bytes(m, args, pt, y.den()).subset_of(
            cell_bytes(m, args, sent(to, pt), x.den()),
        )
}

/// The bound `b` is a number, and the coordinate that comes from `from` stays below it: `one` place
/// of a coordinate that is 0, or as many as the bound there has.
#[verifier::opaque]
spec fn bound_in(b: LinearData, from: Option<u64>, bounds: Seq<LinearData>, ps: Seq<Ivl>) -> bool {
    &&& b.terms@.len() == 0 && b.stride_terms@.len() == 0
    &&& match from {
        Some(i) => i < bounds.len() && forall|args: Args, pt: Point|
            args_in(args, ps) ==> (#[trigger] eval_linear(
                args,
                pt,
                bounds[i as int].den(),
            ) matches Some(x) && x <= b.constant),
        None => 1 <= b.constant,
    }
}

fn check_bound(b: &LinearData, from: Option<u64>, bounds: &Vec<LinearData>, ps: &Vec<Ivl>) -> (r:
    bool)
    ensures
        r ==> bound_in(*b, from, bounds@, ps@),
{
    reveal(bound_in);
    if !b.terms.is_empty() || !b.stride_terms.is_empty() {
        return false;
    }
    match from {
        None => 1 <= b.constant,
        Some(i) => {
            if i >= bounds.len() as u64 {
                return false;
            }
            let at = i as usize;
            assert(at as int == i as int);
            match top(&bounds[at], ps) {
                Some(t) => t <= b.constant,
                None => false,
            }
        },
    }
}

/// A coordinate sent lies below its bound.
proof fn lemma_bound_in(
    b: LinearData,
    from: Option<u64>,
    v: ViewData,
    ps: Seq<Ivl>,
    args: Args,
    pt: Point,
    q: Point,
)
    requires
        bound_in(b, from, v.bounds@, ps),
        args_in(args, ps),
        in_box(args, pt, v.rank as nat, linears_den(v.bounds@)),
    ensures
        eval_linear(args, q, b.den()) matches Some(n) && 0 <= (match from {
            Some(i) => pt[i as int],
            None => 0,
        }) < n,
{
    reveal(bound_in);
    assert(sum_terms(args, q, b.den().terms, 0) == Some(0int));
    assert(sum_strides(args, q, b.den().stride_terms, 0) == Some(0int));
    if let Some(i) = from {
        assert(linears_den(v.bounds@)[i as int] == v.bounds@[i as int].den());
        assert(eval_linear(args, pt, linears_den(v.bounds@)[i as int]) is Some);
    }
}

/// The point sent lies in the box of `w`, whose bounds are numbers.
fn check_box(v: &ViewData, w: &ViewData, to: &Sent, ps: &Vec<Ivl>) -> (r: bool)
    requires
        to@.len() == w.bounds@.len(),
    ensures
        r ==> w.rank == w.bounds@.len() && forall|j: int|
            0 <= j < to@.len() ==> bound_in(#[trigger] w.bounds@[j], to@[j], v.bounds@, ps@),
{
    if w.rank != w.bounds.len() as u64 {
        return false;
    }
    let mut k: usize = 0;
    while k < w.bounds.len()
        invariant
            k <= w.bounds@.len() == to@.len(),
            forall|j: int| 0 <= j < k ==> bound_in(#[trigger] w.bounds@[j], to@[j], v.bounds@, ps@),
        decreases w.bounds@.len() - k,
    {
        if !check_bound(&w.bounds[k], to[k], &v.bounds, ps) {
            return false;
        }
        k += 1;
    }
    true
}

/// So the point sent lies in the box.
proof fn lemma_box_in(
    v: ViewData,
    w: ViewData,
    to: Seq<Option<u64>>,
    ps: Seq<Ivl>,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        at_point(ps, v, m, args, pt),
        w.rank == w.bounds@.len() == to.len(),
        forall|j: int|
            0 <= j < to.len() ==> bound_in(#[trigger] w.bounds@[j], to[j], v.bounds@, ps),
    ensures
        in_box(args, sent(to, pt), w.den().rank, w.den().bounds),
{
    reveal(ViewData::den);
    let q = sent(to, pt);
    let bs = w.den().bounds;
    assert forall|j: int|
        #![trigger eval_linear(args, q, bs[j])]
        0 <= j < w.den().rank implies match eval_linear(args, q, bs[j]) {
        Some(b) => 0 <= q[j] < b,
        None => false,
    } by {
        assert(bs[j] == w.bounds@[j].den());
        lemma_bound_in(w.bounds@[j], to[j], v, ps, args, pt, q);
    }
}

/// The point sent counts for `w`, and its cells have the bytes.
proof fn lemma_point_sent(
    ps: Seq<Ivl>,
    own: Seq<Option<u64>>,
    to: Seq<Option<u64>>,
    v: ViewData,
    w: ViewData,
    x: At,
)
    requires
        at_point(ps, v, x.m, x.args, x.pt),
        stays(own, v.bounds@, ps),
        v.cells@.len() == w.cells@.len(),
        forall|j: int|
            0 <= j < v.cells@.len() ==> cell_in(ps, own, to, #[trigger] v.cells@[j], w.cells@[j]),
        w.rank == w.bounds@.len() == to.len(),
        forall|j: int|
            0 <= j < to.len() ==> bound_in(#[trigger] w.bounds@[j], to[j], v.bounds@, ps),
        forall|j: int|
            0 <= j < w.guards@.len() ==> (eval_affine(
                x.m,
                x.args,
                sent(to, x.pt),
                (#[trigger] w.guards@[j]).den(),
            ) matches Some(z) && z >= 0),
    ensures
        point_ok(x.m, x.args, w.den(), sent(to, x.pt)),
        cells_bytes(x.m, x.args, x.pt, v.den().cells).subset_of(
            cells_bytes(x.m, x.args, sent(to, x.pt), w.den().cells),
        ),
{
    reveal(ViewData::den);
    let At { m, args, pt } = x;
    let (q, gs) = (sent(to, pt), w.den().guards);
    lemma_box_in(v, w, to, ps, m, args, pt);
    lemma_cells_in(ps, own, to, v, w, x);
    assert forall|j: int| #![trigger eval_affine(m, args, q, gs[j])] 0 <= j < gs.len() implies (
    eval_affine(m, args, q, gs[j]) matches Some(z) && z >= 0) by {
        assert(gs[j] == w.guards@[j].den());
    }
    assert(guards_hold(m, args, q, gs));
}

/// Whether each condition of `w` holds at the point sent.
fn check_guards(v: &ViewData, w: &ViewData, to: &Sent, own: &Sent, ps: &Vec<Ivl>) -> (r: bool)
    requires
        names_below(to@, own@.len() as int),
        names_below(own@, own@.len() as int),
        stays(own@, v.bounds@, ps@),
    ensures
        r ==> forall|j: int, m: Mem, args: Args, pt: Point|
            0 <= j < w.guards@.len() && #[trigger] at_point(ps@, *v, m, args, pt) ==> (eval_affine(
                m,
                args,
                sent(to@, pt),
                (#[trigger] w.guards@[j]).den(),
            ) matches Some(z) && z >= 0),
{
    let mut g: usize = 0;
    while g < w.guards.len()
        invariant
            g <= w.guards@.len(),
            names_below(to@, own@.len() as int),
            names_below(own@, own@.len() as int),
            stays(own@, v.bounds@, ps@),
            forall|j: int, m: Mem, args: Args, pt: Point|
                0 <= j < g && #[trigger] at_point(ps@, *v, m, args, pt) ==> (eval_affine(
                    m,
                    args,
                    sent(to@, pt),
                    (#[trigger] w.guards@[j]).den(),
                ) matches Some(z) && z >= 0),
        decreases w.guards@.len() - g,
    {
        if !check_follows(&w.guards[g], to, v, own, ps) {
            return false;
        }
        g += 1;
    }
    true
}

/// Whether each cell of `v` is shown to be one that a read by `w` loads.
fn check_lies_in(ps: &Vec<Ivl>, v: &ViewData, w: &ViewData) -> (r: bool)
    ensures
        r ==> lies_in(ps@, v.den(), w.den()),
{
    let own = own_of(&v.bounds, ps);
    proof {
        assert(names_below(own@, own@.len() as int));
    }
    let to = propose(v, w, &own);
    if !check_cells(v, w, &to, &own, ps) || !check_box(v, w, &to, ps) {
        return false;
    }
    if !check_guards(v, w, &to, &own, ps) {
        return false;
    }
    proof {
        assert forall|m: Mem, args: Args, pt: Point|
            args_in(args, ps@) && #[trigger] point_ok(m, args, v.den(), pt) implies exists|q: Point|
         #[trigger]
            point_ok(m, args, w.den(), q) && cells_bytes(m, args, pt, v.den().cells).subset_of(
                cells_bytes(m, args, q, w.den().cells),
            ) by {
            assert(at_point(ps@, *v, m, args, pt));
            lemma_point_sent(ps@, own@, to@, *v, *w, At { m, args, pt });
        }
    }
    true
}

/// Whether each masked cell of `x` is shown to be one that an event reads.
pub fn check_masked_read(x: &DeclaredKernel) -> (r: bool)
    ensures
        r ==> masked_read(*x),
{
    let mut i: usize = 0;
    while i < x.masked.len()
        invariant
            i <= x.masked@.len(),
            forall|j: int|
                0 <= j < i ==> is_read(x.params@, x.contract.events@, #[trigger] x.masked@[j]),
        decreases x.masked@.len() - i,
    {
        if !check_is_read(&x.params, &x.contract.events, &x.masked[i]) {
            return false;
        }
        i += 1;
    }
    true
}

fn check_is_read(ps: &Vec<Ivl>, es: &Vec<EventData>, v: &ViewData) -> (r: bool)
    ensures
        r ==> is_read(ps@, es@, *v),
{
    let mut e: usize = 0;
    while e < es.len()
        decreases es@.len() - e,
    {
        let mut k: usize = 0;
        while k < es[e].reads.len()
            invariant
                e < es@.len(),
            decreases es@[e as int].reads@.len() - k,
        {
            if check_lies_in(ps, v, &es[e].reads[k]) {
                return true;
            }
            k += 1;
        }
        e += 1;
    }
    false
}

} // verus!
