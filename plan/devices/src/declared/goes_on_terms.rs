//! **What the terms of `goes_on` are worth in a memory**: a term that is built word by word has the
//! sum of its words as its value, a box and a list of guards say what each of their members says,
//! and a fact says what it does at one point. `goes_on_step` reads the terms of a step with it.
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::lemma_up_to_reader_form;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_unary_negation};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The value of a built term
/// `a + k * b`, where both have a value.
pub(super) open spec fn plus(a: Option<int>, k: int, b: Option<int>) -> Option<int> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x + k * y),
        _ => None,
    }
}

/// Entry `x` of the table that `w` is a word of; the table begins at the constant of its index.
pub(super) open spec fn entry(m: Mem, args: Args, w: Word, x: int) -> Option<int> {
    word_value(m, args, Seq::empty(), Word { index: number(w.index.constant + x).linear, ..w })
}

pub(super) open spec fn or_zero(o: Option<int>) -> int {
    match o {
        Some(x) => x,
        None => 0,
    }
}

pub(super) proof fn lemma_terms_before(
    args: Args,
    pt: Point,
    ts: Seq<(int, Var)>,
    e: (int, Var),
    n: nat,
)
    requires
        n <= ts.len(),
    ensures
        sum_terms(args, pt, ts.push(e), n) == sum_terms(args, pt, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_before(args, pt, ts, e, (n - 1) as nat);
        assert(ts.push(e)[n - 1] == ts[n - 1]);
    }
}

pub(super) proof fn lemma_words_before(
    m: Mem,
    args: Args,
    pt: Point,
    ws: Seq<(int, Word)>,
    e: (int, Word),
    n: nat,
)
    requires
        n <= ws.len(),
    ensures
        sum_words(m, args, pt, ws.push(e), n) == sum_words(m, args, pt, ws, n),
    decreases n,
{
    if n > 0 {
        lemma_words_before(m, args, pt, ws, e, (n - 1) as nat);
        assert(ws.push(e)[n - 1] == ws[n - 1]);
    }
}

pub(super) broadcast proof fn lemma_number_linear(args: Args, pt: Point, c: int)
    ensures
        #[trigger] eval_linear(args, pt, number(c).linear) == Some(c),
{
}

pub(super) broadcast proof fn lemma_number(m: Mem, args: Args, pt: Point, c: int)
    ensures
        #[trigger] eval_affine(m, args, pt, number(c)) == Some(c),
{
    lemma_number_linear(args, pt, c);
}

pub(super) broadcast proof fn lemma_var_linear(args: Args, pt: Point, a: Affine, k: int, x: Var)
    ensures
        #[trigger] eval_linear(args, pt, and_var(a, k, x).linear) == plus(
            eval_linear(args, pt, a.linear),
            k,
            var_val(args, pt, x),
        ),
{
    let ts = a.linear.terms;
    lemma_terms_before(args, pt, ts, (k, x), ts.len());
    assert(ts.push((k, x))[ts.len() as int] == (k, x));
}

pub(super) broadcast proof fn lemma_var(m: Mem, args: Args, pt: Point, a: Affine, k: int, x: Var)
    ensures
        #[trigger] eval_affine(m, args, pt, and_var(a, k, x)) == plus(
            eval_affine(m, args, pt, a),
            k,
            var_val(args, pt, x),
        ),
{
    lemma_var_linear(args, pt, a, k, x);
}

pub(super) broadcast proof fn lemma_word(m: Mem, args: Args, pt: Point, a: Affine, k: int, w: Word)
    ensures
        #[trigger] eval_affine(m, args, pt, and_word(a, k, w)) == plus(
            eval_affine(m, args, pt, a),
            k,
            word_value(m, args, pt, w),
        ),
{
    let ws = a.words;
    lemma_words_before(m, args, pt, ws, (k, w), ws.len());
    assert(ws.push((k, w))[ws.len() as int] == (k, w));
}

/// A word whose index has the value of entry `x` is that entry.
pub(super) proof fn lemma_word_at(m: Mem, args: Args, pt: Point, v: Word, w: Word, x: int)
    requires
        v.buffer == w.buffer && v.kind == w.kind,
        eval_linear(args, pt, v.index) == Some(w.index.constant + x),
    ensures
        word_value(m, args, pt, v) == entry(m, args, w, x),
{
    lemma_number_linear(args, Seq::empty(), w.index.constant + x);
}

pub(super) broadcast proof fn lemma_entry(m: Mem, args: Args, pt: Point, w: Word, d: nat, more: int)
    requires
        d < pt.len(),
    ensures
        #[trigger] word_value(m, args, pt, entry_of(w, d, more)) == entry(
            m,
            args,
            w,
            pt[d as int] + more,
        ),
{
    let first = w.index.constant + more;
    lemma_number_linear(args, pt, first);
    lemma_var_linear(args, pt, number(first), 1, Var::Dim(DimId(d)));
    lemma_word_at(m, args, pt, entry_of(w, d, more), w, pt[d as int] + more);
}

pub(super) broadcast proof fn lemma_page(
    m: Mem,
    args: Args,
    pt: Point,
    w: Word,
    row: int,
    r: nat,
    p: nat,
)
    requires
        r < pt.len() && p < pt.len(),
    ensures
        #[trigger] word_value(m, args, pt, page_of(w, row, r, p)) == entry(
            m,
            args,
            w,
            pt[r as int] * row + pt[p as int],
        ),
{
    let first = number(w.index.constant);
    lemma_number_linear(args, pt, w.index.constant);
    lemma_var_linear(args, pt, first, row, Var::Dim(DimId(r)));
    lemma_var_linear(args, pt, and_dim(first, row, r), 1, Var::Dim(DimId(p)));
    lemma_mul_is_commutative(row, pt[r as int]);
    lemma_word_at(m, args, pt, page_of(w, row, r, p), w, pt[r as int] * row + pt[p as int]);
}

/// The value of term `a` at `pt`, closed: the lemmas below say what it is for a built term.
#[verifier::opaque]
pub(super) open spec fn val(m: Mem, args: Args, pt: Point, a: Affine) -> Option<int> {
    eval_affine(m, args, pt, a)
}

/// The same for a bound.
#[verifier::opaque]
pub(super) open spec fn bound(args: Args, pt: Point, l: Linear) -> Option<int> {
    eval_linear(args, pt, l)
}

pub(super) broadcast proof fn lemma_val_number(m: Mem, args: Args, pt: Point, c: int)
    ensures
        #[trigger] val(m, args, pt, number(c)) == Some(c),
{
    reveal(val);
    lemma_number(m, args, pt, c);
}

pub(super) broadcast proof fn lemma_val_var(
    m: Mem,
    args: Args,
    pt: Point,
    a: Affine,
    k: int,
    x: Var,
)
    ensures
        #[trigger] val(m, args, pt, and_var(a, k, x)) == plus(
            val(m, args, pt, a),
            k,
            var_val(args, pt, x),
        ),
{
    reveal(val);
    lemma_var(m, args, pt, a, k, x);
}

pub(super) broadcast proof fn lemma_val_entry(
    m: Mem,
    args: Args,
    pt: Point,
    a: Affine,
    k: int,
    w: Word,
    d: nat,
    more: int,
)
    requires
        d < pt.len(),
    ensures
        #[trigger] val(m, args, pt, and_word(a, k, entry_of(w, d, more))) == plus(
            val(m, args, pt, a),
            k,
            entry(m, args, w, pt[d as int] + more),
        ),
{
    reveal(val);
    lemma_word(m, args, pt, a, k, entry_of(w, d, more));
    lemma_entry(m, args, pt, w, d, more);
}

pub(super) broadcast proof fn lemma_val_page(
    m: Mem,
    args: Args,
    pt: Point,
    a: Affine,
    k: int,
    w: Word,
    row: int,
    r: nat,
    p: nat,
)
    requires
        r < pt.len() && p < pt.len(),
    ensures
        #[trigger] val(m, args, pt, and_word(a, k, page_of(w, row, r, p))) == plus(
            val(m, args, pt, a),
            k,
            entry(m, args, w, pt[r as int] * row + pt[p as int]),
        ),
{
    reveal(val);
    lemma_word(m, args, pt, a, k, page_of(w, row, r, p));
    lemma_page(m, args, pt, w, row, r, p);
}

pub(super) broadcast proof fn lemma_bound_number(args: Args, pt: Point, c: int)
    ensures
        #[trigger] bound(args, pt, number(c).linear) == Some(c),
{
    reveal(bound);
    lemma_number_linear(args, pt, c);
}

pub(super) broadcast proof fn lemma_bound_var(args: Args, pt: Point, k: int, x: Var)
    ensures
        #[trigger] bound(args, pt, and_var(number(0), k, x).linear) == plus(
            Some(0int),
            k,
            var_val(args, pt, x),
        ),
{
    reveal(bound);
    lemma_number_linear(args, pt, 0);
    lemma_var_linear(args, pt, number(0), k, x);
}

pub(super) broadcast group group_values {
    lemma_val_number,
    lemma_val_var,
    lemma_val_entry,
    lemma_val_page,
    lemma_bound_number,
    lemma_bound_var,
}

/// The next steps by name, for a term whose parts have values: cheaper than the lemmas above all at
/// once.
pub(super) proof fn lemma_dim_val(m: Mem, args: Args, pt: Point, a: Affine, k: int, d: nat, v: int)
    requires
        d < pt.len() && val(m, args, pt, a) == Some(v),
    ensures
        val(m, args, pt, and_dim(a, k, d)) == Some(v + k * pt[d as int]),
{
    lemma_val_var(m, args, pt, a, k, Var::Dim(DimId(d)));
}

/// The word is entry `x`, which has the value `y`. Its factor `k` is a parameter of its own: in a
/// pair it would be no number that the solver can multiply by.
pub(super) proof fn lemma_word_val(
    m: Mem,
    args: Args,
    pt: Point,
    a: Affine,
    k: int,
    (w, d, more): (Word, nat, int),
    (v, y): (int, int),
)
    requires
        d < pt.len() && val(m, args, pt, a) == Some(v),
        entry(m, args, w, pt[d as int] + more) == Some(y),
    ensures
        val(m, args, pt, and_word(a, k, entry_of(w, d, more))) == Some(v + k * y),
{
    lemma_val_entry(m, args, pt, a, k, w, d, more);
}

pub(super) proof fn lemma_page_val(
    m: Mem,
    args: Args,
    pt: Point,
    a: Affine,
    k: int,
    (w, row, r, p): (Word, int, nat, nat),
    (v, y): (int, int),
)
    requires
        r < pt.len() && p < pt.len() && val(m, args, pt, a) == Some(v),
        entry(m, args, w, pt[r as int] * row + pt[p as int]) == Some(y),
    ensures
        val(m, args, pt, and_word(a, k, page_of(w, row, r, p))) == Some(v + k * y),
{
    lemma_val_page(m, args, pt, a, k, w, row, r, p);
}

/// `coordinate a - page * coordinate b - coordinate c`, and the same the other way round.
pub(super) proof fn lemma_place_val(
    m: Mem,
    args: Args,
    pt: Point,
    page: int,
    a: nat,
    b: nat,
    c: nat,
)
    requires
        a < pt.len() && b < pt.len() && c < pt.len(),
    ensures
        ({
            let past = pt[a as int] - (page * pt[b as int] + pt[c as int]);
            &&& val(m, args, pt, and_dim(and_dim(and_dim(number(0), 1, a), -page, b), -1, c))
                == Some(past)
            &&& val(m, args, pt, and_dim(and_dim(and_dim(number(0), -1, a), page, b), 1, c))
                == Some(-past)
        }),
{
    let (x, y, z) = (pt[a as int], pt[b as int], pt[c as int]);
    lemma_mul_unary_negation(page, y);
    lemma_val_number(m, args, pt, 0);
    lemma_dim_val(m, args, pt, number(0), 1, a, 0);
    lemma_dim_val(m, args, pt, and_dim(number(0), 1, a), -page, b, x);
    lemma_dim_val(m, args, pt, and_dim(and_dim(number(0), 1, a), -page, b), -1, c, x - page * y);
    lemma_dim_val(m, args, pt, number(0), -1, a, 0);
    lemma_dim_val(m, args, pt, and_dim(number(0), -1, a), page, b, -x);
    lemma_dim_val(m, args, pt, and_dim(and_dim(number(0), -1, a), page, b), 1, c, page * y - x);
}

// ---------------------------------------------------------------- Boxes and guards, one by one
pub(super) open spec fn not_negative(o: Option<int>) -> bool {
    o matches Some(v) && v >= 0
}

/// Coordinate `x` lies below the bound `o`.
pub(super) open spec fn below(o: Option<int>, x: int) -> bool {
    o matches Some(b) && 0 <= x < b
}

pub(super) proof fn lemma_guards(m: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    ensures
        guards_hold(m, args, pt, gs) <==> forall|k: int|
            0 <= k < gs.len() ==> not_negative(#[trigger] val(m, args, pt, gs[k])),
{
    reveal(val);
    if guards_hold(m, args, pt, gs) {
        assert forall|k: int| 0 <= k < gs.len() implies not_negative(
            #[trigger] val(m, args, pt, gs[k]),
        ) by {
            assert(eval_affine(m, args, pt, gs[k]) is Some);
        }
    }
    if forall|k: int| 0 <= k < gs.len() ==> not_negative(#[trigger] val(m, args, pt, gs[k])) {
        assert forall|k: int|
            #![trigger eval_affine(m, args, pt, gs[k])]
            0 <= k < gs.len() implies (eval_affine(m, args, pt, gs[k]) matches Some(g) && g
            >= 0) by {
            assert(not_negative(val(m, args, pt, gs[k])));
        }
    }
}

pub(super) proof fn lemma_box(args: Args, pt: Point, bs: Seq<Linear>)
    ensures
        in_box(args, pt, bs.len(), bs) <==> pt.len() == bs.len() && forall|k: int|
            0 <= k < bs.len() ==> below(#[trigger] bound(args, pt, bs[k]), pt[k]),
{
    reveal(bound);
    if in_box(args, pt, bs.len(), bs) {
        assert forall|k: int| 0 <= k < bs.len() implies below(
            #[trigger] bound(args, pt, bs[k]),
            pt[k],
        ) by {
            assert(eval_linear(args, pt, bs[k]) is Some);
        }
    }
    if pt.len() == bs.len() && forall|k: int|
        0 <= k < bs.len() ==> below(#[trigger] bound(args, pt, bs[k]), pt[k]) {
        assert forall|k: int| #![trigger eval_linear(args, pt, bs[k])] 0 <= k < bs.len() implies (
        eval_linear(args, pt, bs[k]) matches Some(b) && 0 <= pt[k] < b) by {
            assert(below(bound(args, pt, bs[k]), pt[k]));
        }
    }
}

pub(super) proof fn lemma_one_guard(m: Mem, args: Args, pt: Point, a: Affine)
    ensures
        guards_hold(m, args, pt, seq![a]) <==> not_negative(val(m, args, pt, a)),
{
    let gs = seq![a];
    lemma_guards(m, args, pt, gs);
    assert(gs[0] == a);
}

pub(super) proof fn lemma_two_guards(m: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    requires
        gs.len() == 2,
    ensures
        guards_hold(m, args, pt, gs) <==> not_negative(val(m, args, pt, gs[0])) && not_negative(
            val(m, args, pt, gs[1]),
        ),
{
    lemma_guards(m, args, pt, gs);
    if not_negative(val(m, args, pt, gs[0])) && not_negative(val(m, args, pt, gs[1])) {
        assert forall|k: int| 0 <= k < gs.len() implies not_negative(
            #[trigger] val(m, args, pt, gs[k]),
        ) by {
            if k == 0 {
                assert(not_negative(val(m, args, pt, gs[0])));
            } else {
                assert(k == 1 && not_negative(val(m, args, pt, gs[1])));
            }
        }
    }
}

pub(super) proof fn lemma_three_guards(m: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    requires
        gs.len() == 3,
    ensures
        guards_hold(m, args, pt, gs) <==> not_negative(val(m, args, pt, gs[0])) && not_negative(
            val(m, args, pt, gs[1]),
        ) && not_negative(val(m, args, pt, gs[2])),
{
    lemma_guards(m, args, pt, gs);
    if not_negative(val(m, args, pt, gs[0])) && not_negative(val(m, args, pt, gs[1]))
        && not_negative(val(m, args, pt, gs[2])) {
        assert forall|k: int| 0 <= k < gs.len() implies not_negative(
            #[trigger] val(m, args, pt, gs[k]),
        ) by {
            if k == 0 {
                assert(not_negative(val(m, args, pt, gs[0])));
            } else if k == 1 {
                assert(not_negative(val(m, args, pt, gs[1])));
            } else {
                assert(k == 2 && not_negative(val(m, args, pt, gs[2])));
            }
        }
    }
}

pub(super) proof fn lemma_four_guards(m: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    requires
        gs.len() == 4,
    ensures
        guards_hold(m, args, pt, gs) <==> not_negative(val(m, args, pt, gs[0])) && not_negative(
            val(m, args, pt, gs[1]),
        ) && not_negative(val(m, args, pt, gs[2])) && not_negative(val(m, args, pt, gs[3])),
{
    lemma_guards(m, args, pt, gs);
    if not_negative(val(m, args, pt, gs[0])) && not_negative(val(m, args, pt, gs[1]))
        && not_negative(val(m, args, pt, gs[2])) && not_negative(val(m, args, pt, gs[3])) {
        assert forall|k: int| 0 <= k < gs.len() implies not_negative(
            #[trigger] val(m, args, pt, gs[k]),
        ) by {
            if k == 0 {
                assert(not_negative(val(m, args, pt, gs[0])));
            } else if k == 1 {
                assert(not_negative(val(m, args, pt, gs[1])));
            } else if k == 2 {
                assert(not_negative(val(m, args, pt, gs[2])));
            } else {
                assert(k == 3 && not_negative(val(m, args, pt, gs[3])));
            }
        }
    }
}

pub(super) proof fn lemma_five_guards(m: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    requires
        gs.len() == 5,
    ensures
        guards_hold(m, args, pt, gs) <==> not_negative(val(m, args, pt, gs[0])) && not_negative(
            val(m, args, pt, gs[1]),
        ) && not_negative(val(m, args, pt, gs[2])) && not_negative(val(m, args, pt, gs[3]))
            && not_negative(val(m, args, pt, gs[4])),
{
    lemma_guards(m, args, pt, gs);
    if not_negative(val(m, args, pt, gs[0])) && not_negative(val(m, args, pt, gs[1]))
        && not_negative(val(m, args, pt, gs[2])) && not_negative(val(m, args, pt, gs[3]))
        && not_negative(val(m, args, pt, gs[4])) {
        assert forall|k: int| 0 <= k < gs.len() implies not_negative(
            #[trigger] val(m, args, pt, gs[k]),
        ) by {
            if k == 0 {
                assert(not_negative(val(m, args, pt, gs[0])));
            } else if k == 1 {
                assert(not_negative(val(m, args, pt, gs[1])));
            } else if k == 2 {
                assert(not_negative(val(m, args, pt, gs[2])));
            } else if k == 3 {
                assert(not_negative(val(m, args, pt, gs[3])));
            } else {
                assert(k == 4 && not_negative(val(m, args, pt, gs[4])));
            }
        }
    }
}

/// Two lists of guards one behind the other hold where each does.
pub(super) proof fn lemma_guards_and(
    m: Mem,
    args: Args,
    pt: Point,
    gs: Seq<Affine>,
    hs: Seq<Affine>,
)
    ensures
        guards_hold(m, args, pt, gs + hs) <==> guards_hold(m, args, pt, gs) && guards_hold(
            m,
            args,
            pt,
            hs,
        ),
{
    let all = gs + hs;
    lemma_guards(m, args, pt, all);
    lemma_guards(m, args, pt, gs);
    lemma_guards(m, args, pt, hs);
    if guards_hold(m, args, pt, all) {
        assert forall|k: int| 0 <= k < gs.len() implies not_negative(
            #[trigger] val(m, args, pt, gs[k]),
        ) by {
            assert(all[k] == gs[k]);
        }
        assert forall|k: int| 0 <= k < hs.len() implies not_negative(
            #[trigger] val(m, args, pt, hs[k]),
        ) by {
            assert(all[gs.len() + k] == hs[k]);
        }
    }
    if guards_hold(m, args, pt, gs) && guards_hold(m, args, pt, hs) {
        assert forall|k: int| 0 <= k < all.len() implies not_negative(
            #[trigger] val(m, args, pt, all[k]),
        ) by {
            if k < gs.len() {
                assert(all[k] == gs[k]);
            } else {
                assert(all[k] == hs[k - gs.len()]);
            }
        }
    }
}

pub(super) proof fn lemma_box_of_two(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        bs.len() == 2,
    ensures
        in_box(args, pt, 2, bs) <==> pt.len() == 2 && below(bound(args, pt, bs[0]), pt[0]) && below(
            bound(args, pt, bs[1]),
            pt[1],
        ),
{
    lemma_box(args, pt, bs);
    if pt.len() == 2 && below(bound(args, pt, bs[0]), pt[0]) && below(
        bound(args, pt, bs[1]),
        pt[1],
    ) {
        assert forall|k: int| 0 <= k < bs.len() implies below(
            #[trigger] bound(args, pt, bs[k]),
            pt[k],
        ) by {
            if k == 0 {
                assert(below(bound(args, pt, bs[0]), pt[0]));
            } else {
                assert(k == 1 && below(bound(args, pt, bs[1]), pt[1]));
            }
        }
    }
}

pub(super) proof fn lemma_box_of_three(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        bs.len() == 3,
    ensures
        in_box(args, pt, 3, bs) <==> pt.len() == 3 && below(bound(args, pt, bs[0]), pt[0]) && below(
            bound(args, pt, bs[1]),
            pt[1],
        ) && below(bound(args, pt, bs[2]), pt[2]),
{
    lemma_box(args, pt, bs);
    if pt.len() == 3 && below(bound(args, pt, bs[0]), pt[0]) && below(bound(args, pt, bs[1]), pt[1])
        && below(bound(args, pt, bs[2]), pt[2]) {
        assert forall|k: int| 0 <= k < bs.len() implies below(
            #[trigger] bound(args, pt, bs[k]),
            pt[k],
        ) by {
            if k == 0 {
                assert(below(bound(args, pt, bs[0]), pt[0]));
            } else if k == 1 {
                assert(below(bound(args, pt, bs[1]), pt[1]));
            } else {
                assert(k == 2 && below(bound(args, pt, bs[2]), pt[2]));
            }
        }
    }
}

pub(super) proof fn lemma_box_of_four(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        bs.len() == 4,
    ensures
        in_box(args, pt, 4, bs) <==> pt.len() == 4 && below(bound(args, pt, bs[0]), pt[0]) && below(
            bound(args, pt, bs[1]),
            pt[1],
        ) && below(bound(args, pt, bs[2]), pt[2]) && below(bound(args, pt, bs[3]), pt[3]),
{
    lemma_box(args, pt, bs);
    if pt.len() == 4 && below(bound(args, pt, bs[0]), pt[0]) && below(bound(args, pt, bs[1]), pt[1])
        && below(bound(args, pt, bs[2]), pt[2]) && below(bound(args, pt, bs[3]), pt[3]) {
        assert forall|k: int| 0 <= k < bs.len() implies below(
            #[trigger] bound(args, pt, bs[k]),
            pt[k],
        ) by {
            if k == 0 {
                assert(below(bound(args, pt, bs[0]), pt[0]));
            } else if k == 1 {
                assert(below(bound(args, pt, bs[1]), pt[1]));
            } else if k == 2 {
                assert(below(bound(args, pt, bs[2]), pt[2]));
            } else {
                assert(k == 3 && below(bound(args, pt, bs[3]), pt[3]));
            }
        }
    }
}

pub(super) proof fn lemma_box_of_five(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        bs.len() == 5,
    ensures
        in_box(args, pt, 5, bs) <==> pt.len() == 5 && below(bound(args, pt, bs[0]), pt[0]) && below(
            bound(args, pt, bs[1]),
            pt[1],
        ) && below(bound(args, pt, bs[2]), pt[2]) && below(bound(args, pt, bs[3]), pt[3]) && below(
            bound(args, pt, bs[4]),
            pt[4],
        ),
{
    lemma_box(args, pt, bs);
    if pt.len() == 5 && below(bound(args, pt, bs[0]), pt[0]) && below(bound(args, pt, bs[1]), pt[1])
        && below(bound(args, pt, bs[2]), pt[2]) && below(bound(args, pt, bs[3]), pt[3]) && below(
        bound(args, pt, bs[4]),
        pt[4],
    ) {
        assert forall|k: int| 0 <= k < bs.len() implies below(
            #[trigger] bound(args, pt, bs[k]),
            pt[k],
        ) by {
            if k == 0 {
                assert(below(bound(args, pt, bs[0]), pt[0]));
            } else if k == 1 {
                assert(below(bound(args, pt, bs[1]), pt[1]));
            } else if k == 2 {
                assert(below(bound(args, pt, bs[2]), pt[2]));
            } else if k == 3 {
                assert(below(bound(args, pt, bs[3]), pt[3]));
            } else {
                assert(k == 4 && below(bound(args, pt, bs[4]), pt[4]));
            }
        }
    }
}

pub(super) proof fn lemma_box_of_six(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        bs.len() == 6,
    ensures
        in_box(args, pt, 6, bs) <==> pt.len() == 6 && below(bound(args, pt, bs[0]), pt[0]) && below(
            bound(args, pt, bs[1]),
            pt[1],
        ) && below(bound(args, pt, bs[2]), pt[2]) && below(bound(args, pt, bs[3]), pt[3]) && below(
            bound(args, pt, bs[4]),
            pt[4],
        ) && below(bound(args, pt, bs[5]), pt[5]),
{
    lemma_box(args, pt, bs);
    if pt.len() == 6 && below(bound(args, pt, bs[0]), pt[0]) && below(bound(args, pt, bs[1]), pt[1])
        && below(bound(args, pt, bs[2]), pt[2]) && below(bound(args, pt, bs[3]), pt[3]) && below(
        bound(args, pt, bs[4]),
        pt[4],
    ) && below(bound(args, pt, bs[5]), pt[5]) {
        assert forall|k: int| 0 <= k < bs.len() implies below(
            #[trigger] bound(args, pt, bs[k]),
            pt[k],
        ) by {
            if k == 0 {
                assert(below(bound(args, pt, bs[0]), pt[0]));
            } else if k == 1 {
                assert(below(bound(args, pt, bs[1]), pt[1]));
            } else if k == 2 {
                assert(below(bound(args, pt, bs[2]), pt[2]));
            } else if k == 3 {
                assert(below(bound(args, pt, bs[3]), pt[3]));
            } else if k == 4 {
                assert(below(bound(args, pt, bs[4]), pt[4]));
            } else {
                assert(k == 5 && below(bound(args, pt, bs[5]), pt[5]));
            }
        }
    }
}

// ---------------------------------------------------------------- What a fact says at a point
/// Fact `f` holds in the memory `m`.
#[verifier::opaque]
pub(super) open spec fn said(m: Mem, args: Args, f: MemAssert) -> bool {
    holds(no_codecs(), m, args, IMap::empty(), f, IMap::empty())
}

pub(super) proof fn lemma_told(
    m: Mem,
    args: Args,
    bounds: Seq<Linear>,
    guards: Seq<Affine>,
    c: Affine,
    pt: Point,
)
    requires
        said(m, args, all_hold(bounds, guards, c)),
        in_box(args, pt, bounds.len(), bounds),
    ensures
        guards_hold(m, args, pt, guards) ==> not_negative(val(m, args, pt, c)),
        forall|k: int| 0 <= k < guards.len() ==> #[trigger] val(m, args, pt, guards[k]) is Some,
{
    reveal(said);
    reveal(holds);
    reveal(val);
    let f = all_hold(bounds, guards, c);
    assert(f->AllHold_rank == bounds.len() && f->AllHold_bounds == bounds);
    assert(f->AllHold_guards == guards && f->AllHold_conclusion == c);
    assert(in_box(args, pt, f->AllHold_rank, f->AllHold_bounds));
    assert(guards_defined(m, args, pt, f->AllHold_guards));
    if guards_hold(m, args, pt, guards) {
        assert(guards_hold(m, args, pt, f->AllHold_guards));
        assert(eval_affine(m, args, pt, f->AllHold_conclusion) is Some);
    }
    assert forall|k: int| 0 <= k < guards.len() implies #[trigger] val(
        m,
        args,
        pt,
        guards[k],
    ) is Some by {
        assert(eval_affine(m, args, pt, guards[k]) is Some);
    }
}

/// A fact without guards at one point.
pub(super) proof fn lemma_plain(m: Mem, args: Args, bounds: Seq<Linear>, c: Affine, pt: Point)
    requires
        said(m, args, all_hold(bounds, Seq::empty(), c)),
        in_box(args, pt, bounds.len(), bounds),
    ensures
        not_negative(val(m, args, pt, c)),
{
    lemma_told(m, args, bounds, Seq::empty(), c, pt);
    lemma_guards(m, args, pt, Seq::empty());
}

pub(super) proof fn lemma_told_distinct(
    m: Mem,
    args: Args,
    b: Linear,
    g: Affine,
    v: Affine,
    t: int,
    u: int,
)
    requires
        said(m, args, MemAssert::Distinct { rank: 1, bounds: seq![b], guards: seq![g], value: v }),
        t != u && in_box(args, seq![t], 1, seq![b]) && in_box(args, seq![u], 1, seq![b]),
        guards_hold(m, args, seq![t], seq![g]) && guards_hold(m, args, seq![u], seq![g]),
    ensures
        val(m, args, seq![t], v) != val(m, args, seq![u], v),
{
    reveal(said);
    reveal(holds);
    reveal(val);
    let f = MemAssert::Distinct { rank: 1, bounds: seq![b], guards: seq![g], value: v };
    let (p1, p2) = (seq![t], seq![u]);
    assert(p1[0] != p2[0]);
    assert(f->Distinct_rank == 1 && f->Distinct_bounds == seq![b]);
    assert(f->Distinct_guards == seq![g] && f->Distinct_value == v);
    assert(in_box(args, p1, f->Distinct_rank, f->Distinct_bounds));
    assert(in_box(args, p2, f->Distinct_rank, f->Distinct_bounds));
    assert(guards_hold(m, args, p1, f->Distinct_guards));
    assert(guards_hold(m, args, p2, f->Distinct_guards));
    assert(eval_affine(m, args, p1, f->Distinct_value) != eval_affine(
        m,
        args,
        p2,
        f->Distinct_value,
    ));
}

pub(super) proof fn lemma_told_apart(m: Mem, args: Args, l: Family, r: Family, p1: Point, p2: Point)
    requires
        said(m, args, MemAssert::Apart { left: l, right: r }),
        in_box(args, p1, l.rank, l.bounds) && guards_hold(m, args, p1, l.guards),
        in_box(args, p2, r.rank, r.bounds) && guards_hold(m, args, p2, r.guards),
    ensures
        val(m, args, p1, l.value) != val(m, args, p2, r.value),
{
    reveal(said);
    reveal(holds);
    reveal(val);
}

// ---------------------------------------------------------------- Terms of an item with a pin
pub(super) proof fn lemma_pinned_number(c: int)
    ensures
        affine_pinned(number(c), 1),
{
}

pub(super) proof fn lemma_pinned_dim(a: Affine, k: int, d: nat)
    requires
        affine_pinned(a, 1),
        d == 0 || d == 3,
    ensures
        affine_pinned(and_dim(a, k, d), 1),
{
    let (old, new) = (a.linear.terms, and_dim(a, k, d).linear.terms);
    assert forall|t: int| 0 <= t < new.len() implies match (#[trigger] new[t]).1 {
        Var::Dim(e) => e.0 < 1 || e.0 == pin_dim(),
        _ => true,
    } by {
        if t < old.len() {
            assert(new[t] == old[t]);
        }
    }
}

pub(super) proof fn lemma_pinned_word(a: Affine, k: int, w: Word, d: nat, more: int)
    requires
        affine_pinned(a, 1),
        d == 0 || d == 3,
    ensures
        affine_pinned(and_word(a, k, entry_of(w, d, more)), 1),
{
    let first = w.index.constant + more;
    lemma_pinned_number(first);
    lemma_pinned_dim(number(first), 1, d);
    let (old, new) = (a.words, and_word(a, k, entry_of(w, d, more)).words);
    assert forall|t: int| 0 <= t < new.len() implies linear_pinned(
        (#[trigger] new[t]).1.index,
        1,
    ) by {
        if t < old.len() {
            assert(new[t] == old[t]);
        }
    }
}

/// The counts of a read by positions and of its rows from before the step, and the term of the last
/// item that made one.
pub(super) proof fn lemma_pinned_counts(x: Rows)
    ensures
        affine_pinned(members_of(x), 1) && affine_pinned(had_of(x), 1),
        affine_pinned(own_of(x).last, 1),
{
    lemma_pinned_number(1);
    lemma_pinned_number(0);
    lemma_pinned_number(-1);
    let b = number(0);
    if let Some(w) = x.had {
        lemma_pinned_word(b, 1, w, 3, 0);
        lemma_pinned_word(b, 1, w, 0, 0);
    } else {
        lemma_pinned_word(b, 1, x.len, 3, 0);
        lemma_pinned_word(and_word(b, 1, entry_of(x.len, 3, 0)), -1, x.first, 3, 1);
        lemma_pinned_word(and_behind(b, x, 3), 1, x.first, 3, 0);
        if let Some(s) = x.slid {
            lemma_pinned_word(and_before(b, x, 3), -1, s.low, 0, 0);
        }
    }
    if let Some(c) = x.blocks {
        lemma_pinned_word(b, 1, c.closed, 0, 0);
        let d = and_word(number(-1), 1, entry_of(x.first, 3, 1));
        lemma_pinned_word(number(-1), 1, x.first, 3, 1);
        lemma_pinned_word(d, -1, x.len, 3, 0);
        lemma_pinned_word(and_word(d, -1, entry_of(x.len, 3, 0)), c.every, c.closed, 0, 0);
    } else {
        lemma_up_to_reader_form();
        let a = and_dim(number(1), 1, 0);
        lemma_pinned_dim(number(1), 1, 0);
        lemma_pinned_word(a, 1, x.len, 3, 0);
        lemma_pinned_word(and_word(a, 1, entry_of(x.len, 3, 0)), -1, x.first, 3, 1);
        if let Some(s) = x.slid {
            lemma_pinned_word(and_behind(a, x, 3), -1, s.low, 0, 0);
        }
    }
}

} // verus!
