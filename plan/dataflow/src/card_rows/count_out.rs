//! **Taking the count out of a card's read, step by step** (`card_rows::lemma_counted_at`): what
//! the fact says at a point of the read, that the member is a closed one there, and what the wider
//! guard is worth. Each step under a quantifier has a lemma of its own, over plain numbers.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_scaled_least;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_distributive_add;
use vstd::prelude::*;

verus! {

/// The linear part of the wider guard: that of the fact's, and `by * (j + 1)`.
proof fn lemma_wider_linear(args: Args, pt: Point, e: Affine, at: int)
    requires
        0 <= at < e.words.len() && pt.len() > 1,
        eval_linear(args, pt, turned(e).linear) is Some,
    ensures
        eval_linear(args, pt, without_count(e, at).linear) == Some(
            eval_linear(args, pt, turned(e).linear)->Some_0 + e.words[at].0 * pt[1] + e.words[at].0,
        ),
{
    let (by, l, w) = (e.words[at].0, turned(e).linear, without_count(e, at).linear);
    let (ts, all) = (l.terms, w.terms);
    assert(all.len() == ts.len() + 1 && all[ts.len() as int] == (by, Var::Dim(DimId(1))));
    lemma_terms_prefix(args, pt, ts, all, ts.len());
    assert(sum_terms(args, pt, all, all.len()) == Some(
        sum_terms(args, pt, ts, ts.len())->Some_0 + by * pt[1],
    ));
}

/// The words of the wider guard: those of the fact's without the count.
proof fn lemma_words_taken(m: Mem, args: Args, pt: Point, e: Affine, at: int, s: int)
    requires
        0 <= at < e.words.len() && of_coordinates(e.words[at].1.index, 1),
        sum_words(m, args, pt, turned(e).words, turned(e).words.len()) == Some(s),
    ensures
        word_value(m, args, pt, e.words[at].1) is Some,
        sum_words(m, args, pt, without_count(e, at).words, without_count(e, at).words.len())
            == Some(s - e.words[at].0 * word_value(m, args, pt, e.words[at].1)->Some_0),
{
    let (ws, (by, w)) = (turned(e).words, e.words[at]);
    assert(turned_linear(w.index) == w.index) by {
        reveal(of_coordinates);
        assert(turned_linear(w.index).terms =~= w.index.terms);
    }
    assert(ws[at] == (by, w));
    lemma_word_out(m, args, pt, ws, at, ws.len());
}

/// The value of a term is that of its linear part and that of its words.
proof fn lemma_term_parts(m: Mem, args: Args, pt: Point, a: Affine, l: int, s: int)
    requires
        eval_linear(args, pt, a.linear) == Some(l),
        sum_words(m, args, pt, a.words, a.words.len()) == Some(s),
    ensures
        eval_affine(m, args, pt, a) == Some(l + s),
{
}

/// And a term that has a value has both.
proof fn lemma_parts_of_term(m: Mem, args: Args, pt: Point, a: Affine) -> (ls: (int, int))
    requires
        eval_affine(m, args, pt, a) is Some,
    ensures
        eval_linear(args, pt, a.linear) == Some(ls.0),
        sum_words(m, args, pt, a.words, a.words.len()) == Some(ls.1),
        eval_affine(m, args, pt, a) == Some(ls.0 + ls.1),
{
    (
        eval_linear(args, pt, a.linear)->Some_0,
        sum_words(m, args, pt, a.words, a.words.len())->Some_0,
    )
}

/// The wider guard is no smaller than what the fact says, where the member is a closed one.
proof fn lemma_without_count(m: Mem, args: Args, p: Point, pt: Point, e: Affine, at: int)
    requires
        point_of_fact(p, pt) && p.len() == 2 && affine_of_coordinates(e, 2),
        0 <= at < e.words.len() && e.words[at].0 < 0 && of_coordinates(e.words[at].1.index, 1),
        eval_affine(m, args, p, e) matches Some(y) && y >= 0,
        word_value(m, args, pt, e.words[at].1) matches Some(n) && pt[1] < n,
    ensures
        eval_affine(m, args, pt, without_count(e, at)) matches Some(y) && y >= 0,
{
    let (by, w) = e.words[at];
    let n = word_value(m, args, pt, w)->Some_0;
    lemma_turned(m, args, p, pt, e);
    let (l, s) = lemma_parts_of_term(m, args, pt, turned(e));
    lemma_words_taken(m, args, pt, e, at, s);
    lemma_wider_linear(args, pt, e, at);
    // `by * (j + 1) >= by * n`, for `by` is negative and `j + 1` at most `n`.
    lemma_scaled_least(by, pt[1] + 1, pt[1] + 1, n);
    lemma_mul_is_distributive_add(by, pt[1], 1);
    lemma_term_parts(m, args, pt, without_count(e, at), l + by * pt[1] + by, s - by * n);
}

/// One guard of such a fact holds there if it holds, in the coordinates of the read, at its point.
proof fn lemma_guard_turned(m: Mem, args: Args, g: Affine, p: Point, pt: Point)
    requires
        p.len() == 2 && point_of_fact(p, pt) && affine_of_coordinates(g, 2),
        eval_affine(m, args, pt, turned(g)) matches Some(y) && y >= 0,
    ensures
        eval_affine(m, args, p, g) matches Some(y) && y >= 0,
{
    lemma_turned(m, args, p, pt, g);
}

/// Two guards that hold, as a list.
proof fn lemma_two_hold(m: Mem, args: Args, p: Point, gs: Seq<Affine>)
    requires
        gs.len() == 2,
        eval_affine(m, args, p, gs[0]) matches Some(y) && y >= 0,
        eval_affine(m, args, p, gs[1]) matches Some(y) && y >= 0,
    ensures
        guards_hold(m, args, p, gs),
{
}

/// Two guards of such a fact hold there if they hold, in the coordinates of the read, at its point.
pub(super) proof fn lemma_fact_guards(m: Mem, args: Args, fg: Seq<Affine>, p: Point, pt: Point)
    requires
        fg.len() == 2 && p.len() == 2 && point_of_fact(p, pt),
        affine_of_coordinates(fg[0], 2) && affine_of_coordinates(fg[1], 2),
        eval_affine(m, args, pt, turned(fg[0])) matches Some(y) && y >= 0,
        eval_affine(m, args, pt, turned(fg[1])) matches Some(y) && y >= 0,
    ensures
        guards_hold(m, args, p, fg),
{
    lemma_guard_turned(m, args, fg[0], p, pt);
    lemma_guard_turned(m, args, fg[1], p, pt);
    lemma_two_hold(m, args, p, fg);
}

/// The three first guards of a read that hold.
proof fn lemma_first_three(m: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    requires
        gs.len() > 2 && guards_hold(m, args, pt, gs),
    ensures
        eval_affine(m, args, pt, gs[0]) matches Some(y) && y >= 0,
        eval_affine(m, args, pt, gs[1]) matches Some(y) && y >= 0,
        eval_affine(m, args, pt, gs[2]) matches Some(y) && y >= 0,
{
}

/// Where the count's guard holds, the member is a closed one.
proof fn lemma_closed_by(m: Mem, args: Args, pt: Point, g: Affine, w: Word)
    requires
        g == count_guard(w) && pt.len() > 1 && (eval_affine(m, args, pt, g) matches Some(y) && y
            >= 0),
    ensures
        word_value(m, args, pt, w) matches Some(n) && pt[1] < n,
{
    lemma_count_guard(m, args, pt, w);
}

/// What the fact says at the token and the request of a point where the card's guards hold.
proof fn lemma_said_there(
    m: Mem,
    args: Args,
    v: View,
    gs: Seq<Affine>,
    said: (MemAssert, MemAssert),
    at: int,
    pt: Point,
)
    requires
        counted_at(v, gs, said.0, said.1, at) && int_fact_holds(m, args, said.0),
        in_box(args, pt, v.rank, v.bounds),
        eval_affine(m, args, pt, v.guards[0]) matches Some(y) && y >= 0,
        eval_affine(m, args, pt, v.guards[1]) matches Some(y) && y >= 0,
    ensures
        eval_affine(m, args, seq![pt[0], pt[3]], said.0->AllHold_conclusion) matches Some(y) && y
            >= 0,
{
    reveal(counted_at);
    lemma_fact_at_read(m, args, v, said.0, pt);
}

/// The parts of `counted_at` that speak of the count's word.
proof fn lemma_counted_word(v: View, gs: Seq<Affine>, said: (MemAssert, MemAssert), at: int)
    requires
        counted_at(v, gs, said.0, said.1, at),
    ensures
        ({
            let e = said.0->AllHold_conclusion;
            &&& v.rank > 3 && v.guards.len() > 2 && affine_of_coordinates(e, 2)
            &&& 0 <= at < e.words.len() && e.words[at].0 < 0 && of_coordinates(
                e.words[at].1.index,
                1,
            )
            &&& v.guards[2] == count_guard(e.words[at].1)
        }),
{
    reveal(counted_at);
}

/// `lemma_without_count` at the token and the request of a point of the read.
proof fn lemma_without_count_there(m: Mem, args: Args, pt: Point, e: Affine, at: int, w: Word)
    requires
        pt.len() > 3 && affine_of_coordinates(e, 2) && 0 <= at < e.words.len() && e.words[at].1
            == w,
        e.words[at].0 < 0 && of_coordinates(w.index, 1),
        eval_affine(m, args, seq![pt[0], pt[3]], e) matches Some(y) && y >= 0,
        word_value(m, args, pt, w) matches Some(n) && pt[1] < n,
    ensures
        eval_affine(m, args, pt, without_count(e, at)) matches Some(y) && y >= 0,
{
    lemma_without_count(m, args, seq![pt[0], pt[3]], pt, e, at);
}

/// The wider guard holds where the card's guards do.
pub(super) proof fn lemma_wider_holds(
    m: Mem,
    args: Args,
    v: View,
    gs: Seq<Affine>,
    said: (MemAssert, MemAssert),
    at: int,
    pt: Point,
)
    requires
        counted_at(v, gs, said.0, said.1, at) && int_fact_holds(m, args, said.0),
        in_box(args, pt, v.rank, v.bounds) && guards_hold(m, args, pt, v.guards),
    ensures
        eval_affine(m, args, pt, without_count(said.0->AllHold_conclusion, at)) matches Some(y) && y
            >= 0,
{
    let e = said.0->AllHold_conclusion;
    let w = e.words[at].1;
    lemma_counted_word(v, gs, said, at);
    lemma_first_three(m, args, pt, v.guards);
    lemma_closed_by(m, args, pt, v.guards[2], w);
    lemma_said_there(m, args, v, gs, said, at, pt);
    lemma_without_count_there(m, args, pt, e, at, w);
}

} // verus!
