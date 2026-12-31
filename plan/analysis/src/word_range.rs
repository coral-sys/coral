//! An index word a view loads is not negative, wherever the event's integer facts hold
//! (`low_known`). A fact over the view's own box says it of the word; a fact over a table says it
//! of `b` entries from entry `c` of the buffer on, and the word's index less `c` stays below `b`
//! over the view's box, for every argument in the frame (`index_below`; both are linear in the
//! parameters). `c` is where the table starts when it shares a buffer with others. An unsigned word
//! is never negative. The upper end is `page_bound`.
//!
//! A table fact may have guards: `0 <= expert[b]` where `used - 1 - B * b >= 0`, for a table that
//! holds -1 from the first unused block on. It says something of a view's word only at points where
//! the view's own guards give the fact's guards at the word's entry (`guards_carried`), so a view
//! without that guard learns nothing from it.
//!
//! The view may bound its word itself, as it may at the upper end: a guard `w >= 0` holds at every
//! point where the view touches a cell (`low_guarded`). Where it fails the view says nothing, so
//! whoever needs a value there does not get it from this view.
#![allow(
    clippy::match_like_matches_macro,
    clippy::vec_init_then_push,
    clippy::manual_range_contains,
    reason = "the forms the proofs read"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::coverage::lemma_linear_prefix;
use crate::ranges::*;
use coral_plan_ir::facts::*;
use crate::room::*;
use crate::table_words::*;
use coral_plan_ir::terms::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// Every entry `x + c`, for `x` below `b` where the guards `gs` hold at `x`, of the table that `w`
/// reads is at least 0.
// verus-lint: allow(no-new-open-spec): a fact the checks build and compare field by field
pub open spec fn table_low(w: Word, c: int, b: Linear, gs: Seq<Affine>) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![b],
        guards: gs,
        conclusion: one_word(0, 1, entry_at(w, c)),
    }
}

/// Wherever `pt` is a point of `v`, its guards included, the guards `gs` hold at the one coordinate
/// that `l` gives there.
#[verifier::opaque]
pub open spec fn guards_carried(v: View, gs: Seq<Affine>, l: Linear) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        #![trigger point_ok(m, args, v, pt), eval_linear(args, pt, l)]
        point_ok(m, args, v, pt) && eval_linear(args, pt, l) is Some ==> guards_hold(
            m,
            args,
            seq![eval_linear(args, pt, l)->Some_0],
            gs,
        )
}

/// Over the box, `l` lies in `0..b`; `b` reads only parameters.
#[verifier::opaque]
pub open spec fn index_below(ps: Seq<Ivl>, l: Linear, b: Linear, bs: Seq<Linear>) -> bool {
    forall|args: Args, pt: Point, q: Point|
        #![trigger eval_linear(args, pt, l), at_box(args, pt, bs), eval_linear(args, q, b), params_in(args, ps)]
        params_in(args, ps) && at_box(args, pt, bs) ==> {
            &&& eval_linear(args, pt, l) is Some && 0 <= eval_linear(args, pt, l)->Some_0
            &&& eval_linear(args, q, b) is Some && eval_linear(args, pt, l)->Some_0 < eval_linear(
                args,
                q,
                b,
            )->Some_0
        }
}

/// One of the view's guards is `w >= 0`.
#[verifier::opaque]
pub open spec fn low_guarded(v: View, w: Word) -> bool {
    exists|g: int| 0 <= g < v.guards.len() && #[trigger] v.guards[g] == one_word(0, 1, w)
}

/// A fact, a guard of the view, or its kind, says word `w` is not negative at every point of the
/// view, where its guards hold.
#[verifier::opaque]
pub open spec fn low_known(ps: Seq<Ivl>, v: ViewData, pre: Seq<AssertData>, w: Word) -> bool {
    ||| w.kind is U32
    ||| has_fact(pre, box_fact(v.den(), one_word(0, 1, w)))
    ||| exists|c: int, b: Linear, gs: Seq<Affine>| #[trigger]
        has_fact(pre, table_low(w, c, b, gs)) && index_below(
            ps,
            less(w.index, c),
            b,
            linears_den(v.bounds@),
        ) && guards_carried(v.den(), gs, less(w.index, c))
    ||| low_guarded(v.den(), w)
}

// ---------------------------------------------------------------- Proofs
/// An unsigned 32-bit word is never negative.
proof fn lemma_u32_low(m: Mem, args: Args, pt: Point, w: Word)
    requires
        w.kind is U32,
        word_value(m, args, pt, w) is Some,
    ensures
        word_value(m, args, pt, w)->Some_0 >= 0,
{
    reveal(decode_word);
    reveal(read_bytes);
}

/// `h` is `g` with coordinate 0 read as the variable `x`; `g` reads no other coordinate, and its
/// words read none.
#[verifier::opaque]
spec fn at_entry(g: Affine, x: Var, h: Affine) -> bool {
    &&& g.linear.constant == h.linear.constant
    &&& g.linear.stride_terms.len() == 0 && h.linear.stride_terms.len() == 0
    &&& g.linear.terms.len() == h.linear.terms.len()
    &&& forall|t: int|
        0 <= t < g.linear.terms.len() ==> (#[trigger] g.linear.terms[t]).0 == h.linear.terms[t].0
            && match g.linear.terms[t].1 {
            Var::Dim(d) => d.0 == 0 && h.linear.terms[t].1 == x,
            Var::Param(p) => h.linear.terms[t].1 == Var::Param(p),
            _ => false,
        }
    &&& g.words == h.words
    &&& forall|t: int|
        0 <= t < g.words.len() ==> linear_dims_below((#[trigger] g.words[t]).1.index, 0)
}

/// Some guard of `v` is `g` with the variable `x` in place of coordinate 0.
#[verifier::opaque]
spec fn guard_among(v: View, g: Affine, x: Var) -> bool {
    exists|h: int| 0 <= h < v.guards.len() && at_entry(g, x, #[trigger] v.guards[h])
}

/// Lists of words that agree entry by entry denote one list.
proof fn lemma_words_den(
    a: Seq<(i64, WordData)>,
    b: Seq<(i64, WordData)>,
    ad: Seq<(int, Word)>,
    bd: Seq<(int, Word)>,
)
    requires
        a.len() == b.len() && ad.len() == a.len() && bd.len() == b.len(),
        forall|i: int|
            0 <= i < a.len() ==> (#[trigger] a[i]).0 == b[i].0 && a[i].1.den() == b[i].1.den(),
        forall|i: int| 0 <= i < a.len() ==> #[trigger] ad[i] == (a[i].0 as int, a[i].1.den()),
        forall|i: int| 0 <= i < b.len() ==> #[trigger] bd[i] == (b[i].0 as int, b[i].1.den()),
    ensures
        ad == bd,
{
    assert forall|i: int| 0 <= i < ad.len() implies ad[i] == bd[i] by {
        assert(a[i].0 == b[i].0);
    }
    assert(ad =~= bd);
}

/// The terms of `g` at `x`'s value are the terms of `h` at the point.
proof fn lemma_entry_terms(args: Args, pt: Point, g: Affine, x: Var, h: Affine, n: nat)
    requires
        at_entry(g, x, h),
        var_val(args, pt, x) is Some,
        n <= g.linear.terms.len(),
    ensures
        sum_terms(args, seq![var_val(args, pt, x)->Some_0], g.linear.terms, n) == sum_terms(
            args,
            pt,
            h.linear.terms,
            n,
        ),
    decreases n,
{
    reveal(at_entry);
    reveal(sum_terms);
    reveal(var_val);
    if n > 0 {
        lemma_entry_terms(args, pt, g, x, h, (n - 1) as nat);
        assert(g.linear.terms[n - 1].0 == h.linear.terms[n - 1].0);
    }
}

/// The words of `g` read no coordinate, so they are the same at both points.
proof fn lemma_entry_words(m: Mem, args: Args, p: Point, q: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        forall|t: int| 0 <= t < ws.len() ==> linear_dims_below((#[trigger] ws[t]).1.index, 0),
        n <= ws.len(),
    ensures
        sum_words(m, args, p, ws, n) == sum_words(m, args, q, ws, n),
    decreases n,
{
    reveal(sum_words);
    if n > 0 {
        lemma_entry_words(m, args, p, q, ws, (n - 1) as nat);
        lemma_linear_prefix(args, p, q, ws[n - 1].1.index, 0);
        reveal(word_value);
        reveal(word_addr);
    }
}

/// `g` at `x`'s value is `h` at the point.
proof fn lemma_at_entry(m: Mem, args: Args, pt: Point, g: Affine, x: Var, h: Affine)
    requires
        at_entry(g, x, h),
        var_val(args, pt, x) is Some,
    ensures
        eval_affine(m, args, seq![var_val(args, pt, x)->Some_0], g) == eval_affine(m, args, pt, h),
{
    let q = seq![var_val(args, pt, x)->Some_0];
    lemma_entry_terms(args, pt, g, x, h, g.linear.terms.len());
    reveal(at_entry);
    lemma_entry_words(m, args, q, pt, g.words, g.words.len());
    reveal(sum_strides);
}

/// A term that is one variable has that variable's value.
proof fn lemma_one_var(args: Args, pt: Point, l: Linear, x: Var)
    requires
        l == (Linear { constant: 0, terms: seq![(1int, x)], stride_terms: Seq::empty() }),
    ensures
        eval_linear(args, pt, l) == var_val(args, pt, x),
{
    reveal_with_fuel(sum_terms, 2);
    reveal(sum_strides);
    assert(l.terms[0] == (1int, x));
}

/// Guards that each stand among the view's, read at the entry, are carried.
proof fn lemma_carried(v: View, gs: Seq<Affine>, l: Linear, x: Var)
    requires
        l == (Linear { constant: 0, terms: seq![(1int, x)], stride_terms: Seq::empty() }),
        forall|i: int| 0 <= i < gs.len() ==> guard_among(v, #[trigger] gs[i], x),
    ensures
        guards_carried(v, gs, l),
{
    reveal(guards_carried);
    reveal(guards_hold);
    assert forall|m: Mem, args: Args, pt: Point|
        #![trigger point_ok(m, args, v, pt), eval_linear(args, pt, l)]
        point_ok(m, args, v, pt) && eval_linear(args, pt, l) is Some implies guards_hold(
        m,
        args,
        seq![eval_linear(args, pt, l)->Some_0],
        gs,
    ) by {
        lemma_one_var(args, pt, l, x);
        let q = seq![eval_linear(args, pt, l)->Some_0];
        assert forall|i: int|
            #![trigger eval_affine(m, args, q, gs[i])]
            0 <= i < gs.len() implies match eval_affine(m, args, q, gs[i]) {
            Some(y) => y >= 0,
            None => false,
        } by {
            assert(guard_among(v, gs[i], x));
            reveal(guard_among);
            let h = choose|h: int|
                0 <= h < v.guards.len() && at_entry(gs[i], x, #[trigger] v.guards[h]);
            lemma_at_entry(m, args, pt, gs[i], x, v.guards[h]);
            assert(eval_affine(m, args, pt, v.guards[h]) is Some);
        }
    }
}

/// **The word is not negative** at a point of the view where it has a value.
pub proof fn lemma_word_low(at: At, ps: Seq<Ivl>, v: ViewData, pre: Seq<AssertData>, w: Word)
    requires
        params_in(at.args, ps),
        v.rank == v.bounds@.len(),
        low_known(ps, v, pre, w),
        ints_hold(asserts_den(pre), at.m, at.args),
        point_ok(at.m, at.args, v.den(), at.pt),
        word_value(at.m, at.args, at.pt, w) is Some,
    ensures
        0 <= word_value(at.m, at.args, at.pt, w)->Some_0,
{
    reveal(has_fact);
    reveal(index_below);
    reveal(low_known);
    reveal(params_in);
    let At { m, args, pt } = at;
    reveal(ViewData::den);
    let bs = linears_den(v.bounds@);
    assert(at_box(args, pt, bs));
    if w.kind is U32 {
        lemma_u32_low(m, args, pt, w);
    } else if has_fact(pre, box_fact(v.den(), one_word(0, 1, w))) {
        lemma_fact_at(at, pre, v.den(), 0, 1, w);
    } else if low_guarded(v.den(), w) {
        reveal(low_guarded);
        reveal(guards_hold);
        let g = choose|g: int|
            0 <= g < v.den().guards.len() && #[trigger] v.den().guards[g] == one_word(0, 1, w);
        assert(eval_affine(m, args, pt, v.den().guards[g]) is Some);
        lemma_word_term(m, args, pt, 0, 1, w);
    } else {
        let (c, b, gs) = choose|c: int, b: Linear, gs: Seq<Affine>| #[trigger]
            has_fact(pre, table_low(w, c, b, gs)) && index_below(ps, less(w.index, c), b, bs)
                && guards_carried(v.den(), gs, less(w.index, c));
        let x = eval_linear(args, pt, less(w.index, c))->Some_0;
        let q = seq![x];
        assert(eval_linear(args, pt, less(w.index, c)) is Some && 0 <= x && eval_linear(
            args,
            q,
            b,
        ) is Some && x < eval_linear(args, q, b)->Some_0);
        lemma_listed_fact(m, args, pre, table_low(w, c, b, gs));
        assert(in_box(args, q, 1, seq![b])) by {
            reveal(in_box);
            assert(seq![b][0] == b);
        }
        assert(guards_hold(m, args, q, gs)) by {
            reveal(guards_carried);
        }
        lemma_all_hold(m, args, table_low(w, c, b, gs), q);
        lemma_word_term(m, args, q, 0, 1, entry_at(w, c));
        lemma_shifted_word(m, args, pt, w, c);
    }
}

// ---------------------------------------------------------------- Executable
/// `index_below`, soundly: the smallest `b - 1 - l` and the smallest `l` over the box are not
/// negative.
pub fn check_index_below(
    ps: &Vec<Ivl>,
    l: &LinearData,
    b: &LinearData,
    bs: &Vec<LinearData>,
) -> (ok: bool)
    ensures
        ok ==> index_below(ps@, l.den(), b.den(), linears_den(bs@)),
{
    proof {
        reveal(below);
        reveal(grown);
        reveal(index_below);
        reveal(params_in);
        reveal(room_in);
    }
    let mut hi = zero_room(ps.len());
    let ghost h0 = hi;
    if !add_linear(&mut hi, b, 1, ps) {
        return false;
    }
    let ghost h1 = hi;
    if !add_const(&mut hi, -1) {
        return false;
    }
    let ghost h2 = hi;
    if !sub_max(&mut hi, l, bs, 1, ps) {
        return false;
    }
    if !room_left(&hi, ps) {
        return false;
    }
    let mut lo = zero_room(ps.len());
    let ghost l0 = lo;
    if !sub_max(&mut lo, l, bs, -1, ps) || !room_left(&lo, ps) {
        return false;
    }
    proof {
        let (d, e, ds) = (l.den(), b.den(), linears_den(bs@));
        assert forall|args: Args, pt: Point, q: Point|
            #![trigger eval_linear(args, pt, d), at_box(args, pt, ds), eval_linear(args, q, e), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, ds) implies {
            &&& eval_linear(args, pt, d) is Some && 0 <= eval_linear(args, pt, d)->Some_0
            &&& eval_linear(args, q, e) is Some && eval_linear(args, pt, d)->Some_0 < eval_linear(
                args,
                q,
                e,
            )->Some_0
        } by {
            let (x, n) = (eval_linear(args, pt, d)->Some_0, eval_linear(args, q, e)->Some_0);
            assert(h1.val(args) == h0.val(args) + 1 * n);
            assert(h2.val(args) == h1.val(args) - 1);
            assert(hi.val(args) <= h2.val(args) - 1 * x);
            assert(lo.val(args) <= l0.val(args) - (-1) * x);
        }
    }
    true
}

/// `at_entry`, soundly.
fn check_reads_at_entry(g: &AffineData, x: &VarData, h: &AffineData) -> (ok: bool)
    ensures
        ok ==> at_entry(g.den(), x.den(), h.den()),
{
    if g.linear.constant != h.linear.constant || !g.linear.stride_terms.is_empty()
        || !h.linear.stride_terms.is_empty() || g.linear.terms.len() != h.linear.terms.len()
        || !words_eq(&g.words, &h.words) {
        return false;
    }
    let ghost (gd, hd) = (g.den(), h.den());
    let mut t: usize = 0;
    while t < g.linear.terms.len()
        invariant
            t <= g.linear.terms@.len() == h.linear.terms@.len(),
            gd == g.den() && hd == h.den(),
            forall|s: int|
                0 <= s < t ==> (#[trigger] gd.linear.terms[s]).0 == hd.linear.terms[s].0
                    && match gd.linear.terms[s].1 {
                    Var::Dim(d) => d.0 == 0 && hd.linear.terms[s].1 == x.den(),
                    Var::Param(p) => hd.linear.terms[s].1 == Var::Param(p),
                    _ => false,
                },
        decreases g.linear.terms@.len() - t,
    {
        let (a, b) = (&g.linear.terms[t], &h.linear.terms[t]);
        assert(gd.linear.terms[t as int] == (a.0 as int, a.1.den()) && hd.linear.terms[t as int]
            == (b.0 as int, b.1.den()));
        let same = match &a.1 {
            VarData::Dim(d) => *d == 0 && var_eq(&b.1, x),
            VarData::Param(_) => var_eq(&b.1, &a.1),
            _ => false,
        };
        if a.0 != b.0 || !same {
            return false;
        }
        t += 1;
    }
    let mut t: usize = 0;
    while t < g.words.len()
        invariant
            t <= g.words@.len(),
            gd == g.den(),
            forall|s: int| 0 <= s < t ==> linear_dims_below((#[trigger] gd.words[s]).1.index, 0),
        decreases g.words@.len() - t,
    {
        assert(gd.words[t as int].1 == g.words@[t as int].1.den());
        if !linear_below(&g.words[t].1.index, 0) {
            return false;
        }
        t += 1;
    }
    proof {
        reveal(at_entry);
        lemma_words_den(g.words@, h.words@, gd.words, hd.words);
    }
    true
}

/// The two lists hold the same words, each times the same number.
fn words_eq(a: &Vec<(i64, WordData)>, b: &Vec<(i64, WordData)>) -> (ok: bool)
    ensures
        ok ==> a@.len() == b@.len() && forall|i: int|
            0 <= i < a@.len() ==> (#[trigger] a@[i]).0 == b@[i].0 && a@[i].1.den() == b@[i].1.den(),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] a@[j]).0 == b@[j].0 && a@[j].1.den() == b@[j].1.den(),
        decreases a@.len() - i,
    {
        if a[i].0 != b[i].0 || !word_eq(&a[i].1, &b[i].1) {
            return false;
        }
        i += 1;
    }
    true
}

/// Some guard of the view is `g` with the variable `x` in place of coordinate 0.
fn check_guard_in_view(v: &ViewData, g: &AffineData, x: &VarData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> guard_among(v.den(), g.den(), x.den()),
{
    let mut h: usize = 0;
    while h < v.guards.len()
        invariant
            h <= v.guards@.len(),
        decreases v.guards@.len() - h,
    {
        *steps = steps.saturating_add(1);
        if check_reads_at_entry(g, x, &v.guards[h]) {
            proof {
                reveal(ViewData::den);
                reveal(guard_among);
                assert(v.den().guards[h as int] == v.guards@[h as int].den());
            }
            return true;
        }
        h += 1;
    }
    false
}

/// `guards_carried` for the word index `l` less `c`, soundly: the index is `c` plus one variable,
/// and every guard, with that variable in place of coordinate 0, is a guard of the view.
fn check_guards_carried(
    v: &ViewData,
    gs: &Vec<AffineData>,
    l: &LinearData,
    c: i64,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> guards_carried(v.den(), affines_den(gs@), less(l.den(), c as int)),
{
    if gs.is_empty() {
        proof {
            reveal(guards_carried);
            reveal(guards_hold);
        }
        return true;
    }
    if l.constant != c || l.terms.len() != 1 || l.terms[0].0 != 1 || !l.stride_terms.is_empty() {
        return false;
    }
    let x = &l.terms[0].1;
    let ghost (gd, vd) = (affines_den(gs@), v.den());
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            gd == affines_den(gs@) && vd == v.den(),
            forall|j: int| 0 <= j < i ==> guard_among(vd, #[trigger] gd[j], x.den()),
        decreases gs@.len() - i,
    {
        if !check_guard_in_view(v, &gs[i], x, steps) {
            return false;
        }
        i += 1;
    }
    proof {
        let d = less(l.den(), c as int);
        assert(d.terms =~= seq![(1int, x.den())]);
        assert(d.stride_terms =~= Seq::<(DimId, ParamId)>::empty());
        lemma_carried(vd, gd, d, x.den());
    }
    true
}

/// `a` is `table_low` for `w`'s table: its shift, its bound and its guards.
fn table_low_of<'a>(a: &'a AssertData, w: &WordData) -> (r: Option<
    (i64, &'a LinearData, &'a Vec<AffineData>),
>)
    ensures
        r matches Some((c, b, gs)) ==> a.den() == table_low(
            w.den(),
            c as int,
            b.den(),
            affines_den(gs@),
        ),
{
    match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            if *rank != 1 || bounds.len() != 1 || conclusion.words.len() != 1 {
                return None;
            }
            let e = &conclusion.words[0].1;
            let c = entry_shift(e, w)?;
            if !one_word_is(conclusion, 0, 1, e) {
                return None;
            }
            proof {
                reveal(AssertData::den);
                assert(linears_den(bounds@) =~= seq![bounds@[0].den()]);
            }
            Some((c, &bounds[0], guards))
        },
        _ => None,
    }
}

fn check_table_word_not_negative(
    ps: &Vec<Ivl>,
    v: &ViewData,
    pre: &Vec<AssertData>,
    w: &WordData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> low_known(ps@, *v, pre@, w.den()),
{
    proof {
        reveal(has_fact);
        reveal(low_known);
    }
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
        decreases pre@.len() - i,
    {
        proof {
            reveal(has_fact);
            reveal(low_known);
        }
        *steps = steps.saturating_add(1);
        if let Some((c, b, gs)) = table_low_of(&pre[i], w) {
            if check_shifted_index_below(ps, &w.index, c, b, &v.bounds) && check_guards_carried(
                v,
                gs,
                &w.index,
                c,
                steps,
            ) {
                assert(has_fact(pre@, table_low(w.den(), c as int, b.den(), affines_den(gs@)))) by {
                    assert(pre@[i as int].den() == table_low(
                        w.den(),
                        c as int,
                        b.den(),
                        affines_den(gs@),
                    ));
                }
                return true;
            }
        }
        i += 1;
    }
    false
}

/// `low_guarded`, soundly.
fn check_guarded_not_negative(v: &ViewData, w: &WordData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> low_guarded(v.den(), w.den()),
{
    let mut g: usize = 0;
    while g < v.guards.len()
        invariant
            g <= v.guards@.len(),
        decreases v.guards@.len() - g,
    {
        *steps = steps.saturating_add(1);
        let a = &v.guards[g];
        if one_word_is(a, 0, 1, w) {
            proof {
                reveal(ViewData::den);
                reveal(low_guarded);
                assert(v.den().guards[g as int] == a.den());
            }
            return true;
        }
        g += 1;
    }
    false
}

/// `low_known`, soundly. A guard of the view is asked last, only where neither the word's kind nor
/// a fact says it.
pub fn check_word_not_negative(
    ps: &Vec<Ivl>,
    v: &ViewData,
    pre: &Vec<AssertData>,
    w: &WordData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> low_known(ps@, *v, pre@, w.den()),
{
    proof {
        reveal(low_known);
    }
    match w.kind {
        WordKindData::U32 => true,
        _ => check_has_word_fact(pre, v, w, 0, 1, steps) || check_table_word_not_negative(
            ps,
            v,
            pre,
            w,
            steps,
        ) || check_guarded_not_negative(v, w, steps),
    }
}

} // verus!
