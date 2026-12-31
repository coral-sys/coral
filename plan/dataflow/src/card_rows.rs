//! **A card's read of kept rows, said as the step's.** Where several GPUs share the batch tokens of
//! a step, the unit of one GPU has tokens `c` to `c + own` of them, and names its token `t` as
//! `t + c`. The rules that find where a kept row comes from know the step's tokens alone, counted
//! from 0.
//!
//! So such a read is asked in two steps. First it is said as the step's: `t - c` stands for `t`,
//! and the box has all tokens of the step (`said_as_step`). That is word for word the read of a
//! plan in which one GPU has all tokens, and the rules take it as it is. Then: **the card's read is
//! a part of the step's.** The value at its own token `i` is the step's at token `i + c`, and a
//! part of a read that has its values has its values (`lemma_card_part`). It is a part because a
//! fact says that `c + own` tokens are tokens of the step (`rows_fact`).
//!
//! **A count that is the card's own is taken out first.** Of a value that is kept once for a block
//! of tokens, a unit reads the blocks that are closed, and a card counts them in a table of its
//! own, which no other unit has. Its guard `closed[t] - 1 - j >= 0` gives way to a wider one of the
//! step's tables: a fact `end - k * closed[t] >= 0` turns it into `end - k * (j + 1) >= 0`
//! (`counted`).
//!
//! The facts are carried to the reading unit as those of a piece are (`check_facts`), so each still
//! holds where the read is, though an earlier unit may have left it. Nothing here looks at what is
//! stored.
#[cfg(verus_keep_ghost)]
use crate::reach_values::*;
#[cfg(verus_keep_ghost)]
use crate::same_step_kv_read_proof::{lemma_stores_at, lemma_stores_defined};
#[cfg(verus_keep_ghost)]
pub use coral_plan_analysis::moved_tokens::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::is_const;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Env};
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use count_out::{lemma_fact_guards, lemma_wider_holds};

mod count_out;
pub mod facts;
pub mod found;
pub mod reads;
pub mod same_tables;
pub mod unit;

verus! {

// ---------------------------------------------------------------- One element
/// **The value at a card's token `i` is the step's at token `i + c`**: one element, by one name,
/// out of the same bytes.
proof fn lemma_value_moves(
    h: ReadContext,
    m: Mem,
    r: (View, TargetName),
    gs: Seq<Affine>,
    r2: (View, TargetName),
    x: CardTokens,
    pt: Point,
)
    requires
        said_as_step(r, gs, r2, x),
        pt.len() > 0,
        stores_at(h.cx, m, h.args, h.names, r2.0, r2.1, h.env, step_point(pt, x.c)),
    ensures
        stores_at(h.cx, m, h.args, h.names, r.0, r.1, h.env, pt),
{
    reveal(said_as_step);
    let ((v, t), (v2, t2), p2) = (r, r2, step_point(pt, x.c));
    lemma_moved_affine(m, h.args, pt, t.group, x.c);
    lemma_moved_affine(m, h.args, pt, t.index, x.c);
    lemma_moved_affine(m, h.args, pt, t.element, x.c);
    lemma_moved_linear(h.args, pt, v.lane, x.c);
    assert forall|k: int| 0 <= k < v.cells.len() implies #[trigger] cell_value(
        m,
        h.args,
        pt,
        v.cells[k],
    ) == cell_value(m, h.args, p2, v2.cells[k]) by {
        assert(affine_counts_plainly(v.cells[k].offset));
        assert(v2.cells[k] == moved_cell(v.cells[k], x.c));
        lemma_moved_affine(m, h.args, pt, v.cells[k].offset, x.c);
    }
    let of = |w: View, p: Point|
        Seq::new(w.cells.len(), |k: int| cell_value(m, h.args, p, w.cells[k]).unwrap());
    assert(of(v, pt) =~= of(v2, p2));
    if forall|k: int|
        0 <= k < v2.cells.len() ==> (#[trigger] cell_value(m, h.args, p2, v2.cells[k])) is Some {
        assert forall|k: int| 0 <= k < v.cells.len() implies (#[trigger] cell_value(
            m,
            h.args,
            pt,
            v.cells[k],
        )) is Some by {
            assert(cell_value(m, h.args, p2, v2.cells[k]) is Some);
        }
    }
    assert(view_scalar(h.cx, m, h.args, v2, p2) is Some ==> view_scalar(h.cx, m, h.args, v, pt)
        == view_scalar(h.cx, m, h.args, v2, p2));
}

/// At each point of the card's read, `gs` says enough of its guards: they have values where those
/// of `gs` do, and where they hold, those of `gs` hold.
#[verifier::opaque]
pub open spec fn guards_serve(m: Mem, args: Args, v: View, gs: Seq<Affine>) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) ==> (guards_defined(m, args, pt, gs) ==> guards_defined(
            m,
            args,
            pt,
            v.guards,
        )) && (guards_hold(m, args, pt, v.guards) ==> guards_hold(m, args, pt, gs))
}

/// **A part of a read that has its values has its values**: where the step's read holds, the card's
/// does.
pub proof fn lemma_card_part(
    h: ReadContext,
    m: Mem,
    r: (View, TargetName),
    gs: Seq<Affine>,
    r2: (View, TargetName),
    x: CardTokens,
    some: bool,
)
    requires
        said_as_step(r, gs, r2, x),
        int_fact_holds(m, h.args, rows_fact(x, some)),
        guards_serve(m, h.args, r.0, gs),
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: r2.0, target: r2.1 }, h.env),
    ensures
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: r.0, target: r.1 }, h.env),
{
    let (args, v, v2) = (h.args, r.0, r2.0);

    if args.ints.contains_key(x.own) && args.ints[x.own] > 0 {
        lemma_rows_say(m, args, x, some);
    }
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies guards_defined(
        m,
        args,
        pt,
        v.guards,
    ) && (guards_hold(m, args, pt, v.guards) ==> stores_at(
        h.cx,
        m,
        args,
        h.names,
        v,
        r.1,
        h.env,
        pt,
    )) by {
        lemma_point_in_step(args, r, gs, r2, x, pt);
        assert(v.rank > 0) by {
            reveal(said_as_step);
        }
        lemma_guards_move(m, args, r, gs, r2, x, pt);
        lemma_stores_defined(h, m, v2, r2.1, step_point(pt, x.c));
        reveal(guards_serve);
        if guards_hold(m, args, pt, v.guards) {
            lemma_stores_at(h, m, v2, r2.1, step_point(pt, x.c));
            lemma_value_moves(h, m, r, gs, r2, x, pt);
        }
    }
}

// ---------------------------------------------------------------- A count that is the card's own
/// The term speaks of the first `n` coordinates and of numbers of the plan invocation alone.
#[verifier::opaque]
pub open spec fn of_coordinates(l: Linear, n: nat) -> bool {
    &&& l.stride_terms.len() == 0
    &&& forall|k: int|
        0 <= k < l.terms.len() ==> match (#[trigger] l.terms[k]).1 {
            Var::Dim(d) => d.0 < n,
            Var::Param(_) => true,
            _ => false,
        }
}

#[verifier::opaque]
pub open spec fn affine_of_coordinates(a: Affine, n: nat) -> bool {
    of_coordinates(a.linear, n) && forall|k: int|
        0 <= k < a.words.len() ==> of_coordinates((#[trigger] a.words[k]).1.index, n)
}

/// A fact of a token and a request has the request second, a read has it fourth.
// verus-lint: allow(no-new-open-spec): one coordinate renamed
pub open spec fn request_fourth(v: (int, Var)) -> (int, Var) {
    if v.1 == Var::Dim(DimId(1)) {
        (v.0, Var::Dim(DimId(3)))
    } else {
        v
    }
}

// verus-lint: allow(no-new-open-spec): `request_fourth` of each term
pub open spec fn turned_linear(l: Linear) -> Linear {
    Linear { terms: Seq::new(l.terms.len(), |k: int| request_fourth(l.terms[k])), ..l }
}

/// A term of a fact, in the coordinates of a read.
// verus-lint: allow(no-new-open-spec): `turned_linear` of each part
pub open spec fn turned(a: Affine) -> Affine {
    Affine {
        linear: turned_linear(a.linear),
        words: Seq::new(
            a.words.len(),
            |k: int|
                (a.words[k].0, Word { index: turned_linear(a.words[k].1.index), ..a.words[k].1 }),
        ),
    }
}

/// `p` has the token, and as its second coordinate, if it has one, the request of `pt`.
// verus-lint: allow(no-new-open-spec): two equations between coordinates
pub open spec fn point_of_fact(p: Point, pt: Point) -> bool {
    &&& pt.len() > 3 && 1 <= p.len() <= 2 && p[0] == pt[0]
    &&& p.len() == 2 ==> p[1] == pt[3]
}

proof fn lemma_turned_terms(args: Args, p: Point, pt: Point, l: Linear, n: nat)
    requires
        point_of_fact(p, pt) && of_coordinates(l, p.len()) && n <= l.terms.len(),
    ensures
        sum_terms(args, pt, turned_linear(l).terms, n) == sum_terms(args, p, l.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_turned_terms(args, p, pt, l, (n - 1) as nat);
        reveal(of_coordinates);
        let x = l.terms[n - 1];
        assert(turned_linear(l).terms[n - 1] == request_fourth(x));
        assert(var_val(args, pt, request_fourth(x).1) == var_val(args, p, x.1));
    }
}

proof fn lemma_turned_linear(args: Args, p: Point, pt: Point, l: Linear)
    requires
        point_of_fact(p, pt) && of_coordinates(l, p.len()),
    ensures
        eval_linear(args, pt, turned_linear(l)) == eval_linear(args, p, l),
{
    lemma_turned_terms(args, p, pt, l, l.terms.len());
    assert(l.stride_terms.len() == 0) by {
        reveal(of_coordinates);
    }
    reveal_with_fuel(sum_strides, 1);
}

proof fn lemma_turned_words(m: Mem, args: Args, p: Point, pt: Point, a: Affine, n: nat)
    requires
        point_of_fact(p, pt) && affine_of_coordinates(a, p.len()) && n <= a.words.len(),
    ensures
        sum_words(m, args, pt, turned(a).words, n) == sum_words(m, args, p, a.words, n),
    decreases n,
{
    if n > 0 {
        lemma_turned_words(m, args, p, pt, a, (n - 1) as nat);
        reveal(affine_of_coordinates);
        let w = a.words[n - 1];
        assert(of_coordinates(w.1.index, p.len()));
        assert(turned(a).words[n - 1] == (w.0, Word { index: turned_linear(w.1.index), ..w.1 }));
        lemma_turned_linear(args, p, pt, w.1.index);
    }
}

proof fn lemma_turned(m: Mem, args: Args, p: Point, pt: Point, a: Affine)
    requires
        point_of_fact(p, pt) && affine_of_coordinates(a, p.len()),
    ensures
        eval_affine(m, args, pt, turned(a)) == eval_affine(m, args, p, a),
{
    assert(of_coordinates(a.linear, p.len())) by {
        reveal(affine_of_coordinates);
    }
    lemma_turned_linear(args, p, pt, a.linear);
    lemma_turned_words(m, args, p, pt, a, a.words.len());
}

/// `e`, which has the word `at` `by` times, with `by * (j + 1)` in the place of that word; `j` is
/// the member, the read's second coordinate.
// verus-lint: allow(no-new-open-spec): one word for one term
pub open spec fn without_count(e: Affine, at: int) -> Affine {
    let (a, by) = (turned(e), e.words[at].0);
    Affine {
        linear: Linear {
            constant: a.linear.constant + by,
            terms: a.linear.terms.push((by, Var::Dim(DimId(1)))),
            ..a.linear
        },
        words: a.words.remove(at),
    }
}

/// The guard `closed[t] - 1 - j`, where `w` is the word `closed[t]`.
// verus-lint: allow(no-new-open-spec): a term constructor
pub open spec fn count_guard(w: Word) -> Affine {
    Affine { linear: linear_sum(-1, seq![(-1, Var::Dim(DimId(1)))]), words: seq![(1, w)] }
}

/// **`gs` are the guards of `v` with the card's own count taken out.** Guard 2 is
/// `closed[t] - 1 - j`. The fact `f` says of each token `t` of the card and each request `s` for
/// which guards 0 and 1 hold that `end - k * closed[t] >= 0`, and `defined` that `closed[t]` has a
/// value for every token of the card.
#[verifier::opaque]
pub open spec fn counted(v: View, gs: Seq<Affine>, f: MemAssert, defined: MemAssert) -> bool {
    match f {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            &&& v.rank > 3 && v.bounds.len() == v.rank && v.guards.len() > 2
            &&& rank == 2 && bounds == seq![v.bounds[0], v.bounds[3]]
            &&& of_coordinates(v.bounds[0], 0) && of_coordinates(v.bounds[3], 0)
            &&& guards.len() == 2 && affine_of_coordinates(guards[0], 2) && affine_of_coordinates(
                guards[1],
                2,
            ) && affine_of_coordinates(conclusion, 2)
            &&& turned(guards[0]) == v.guards[0] && turned(guards[1]) == v.guards[1]
            &&& exists|at: int|
                #![trigger conclusion.words[at]]
                {
                    let (by, w) = conclusion.words[at];
                    &&& 0 <= at < conclusion.words.len() && by < 0 && of_coordinates(w.index, 1)
                    &&& v.guards[2] == count_guard(w) && gs == v.guards.update(
                        2,
                        without_count(conclusion, at),
                    )
                    &&& defined == MemAssert::AllHold {
                        rank: 1,
                        bounds: seq![v.bounds[0]],
                        guards: seq![],
                        conclusion: Affine { linear: linear_sum(0, seq![]), words: seq![(1, w)] },
                    }
                }
        },
        _ => false,
    }
}

/// A sum of words without one of them.
proof fn lemma_word_out(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, at: int, n: nat)
    requires
        0 <= at < ws.len() && n <= ws.len(),
        sum_words(m, args, pt, ws, n) is Some,
    ensures
        n <= at ==> sum_words(m, args, pt, ws.remove(at), n) == sum_words(m, args, pt, ws, n),
        n > at ==> word_value(m, args, pt, ws[at].1) is Some && sum_words(
            m,
            args,
            pt,
            ws.remove(at),
            (n - 1) as nat,
        ) == Some(
            sum_words(m, args, pt, ws, n)->Some_0 - ws[at].0 * word_value(
                m,
                args,
                pt,
                ws[at].1,
            )->Some_0,
        ),
    decreases n,
{
    if n > 0 {
        lemma_word_out(m, args, pt, ws, at, (n - 1) as nat);
        if n - 1 < at {
            assert(ws.remove(at)[n - 1] == ws[n - 1]);
        } else if n - 1 > at {
            assert(ws.remove(at)[n - 2] == ws[n - 1]);
        }
    }
}

/// A bound that speaks of no coordinate is one number at every point.
proof fn lemma_bound_anywhere(args: Args, p: Point, pt: Point, l: Linear, n: nat)
    requires
        of_coordinates(l, 0) && n <= l.terms.len(),
    ensures
        sum_terms(args, p, l.terms, n) == sum_terms(args, pt, l.terms, n),
        eval_linear(args, p, l) == eval_linear(args, pt, l) || n < l.terms.len(),
    decreases n,
{
    reveal(of_coordinates);
    if n > 0 {
        lemma_bound_anywhere(args, p, pt, l, (n - 1) as nat);
        assert(l.terms[n - 1].1 is Param);
    }
    reveal_with_fuel(sum_strides, 1);
}

/// `closed[t]` has a value at each point of the read.
proof fn lemma_count_defined(m: Mem, args: Args, v: View, w: Word, defined: MemAssert, pt: Point)
    requires
        v.rank > 3 && v.bounds.len() == v.rank && in_box(args, pt, v.rank, v.bounds),
        of_coordinates(v.bounds[0], 0) && of_coordinates(w.index, 1),
        defined == (MemAssert::AllHold {
            rank: 1,
            bounds: seq![v.bounds[0]],
            guards: seq![],
            conclusion: Affine { linear: linear_sum(0, seq![]), words: seq![(1, w)] },
        }),
        int_fact_holds(m, args, defined),
    ensures
        word_value(m, args, pt, w) is Some,
{
    let p: Point = seq![pt[0]];
    lemma_bound_anywhere(args, p, pt, v.bounds[0], v.bounds[0].terms.len());
    assert(eval_linear(args, pt, v.bounds[0]) is Some);
    let bs = seq![v.bounds[0]];
    assert(bs[0] == v.bounds[0]);
    assert(in_box(args, p, 1, bs));
    assert(guards_hold(m, args, p, seq![]));
    lemma_all_at(m, args, defined, p);
    let e = Affine { linear: linear_sum(0, seq![]), words: seq![(1int, w)] };
    assert(eval_affine(m, args, p, e) is Some);
    reveal_with_fuel(sum_words, 2);
    assert(e.words[0] == (1int, w));
    assert(word_value(m, args, p, w) is Some);
    lemma_turned_linear(args, p, pt, w.index);
    assert(turned_linear(w.index) == w.index) by {
        reveal(of_coordinates);
        assert(turned_linear(w.index).terms =~= w.index.terms);
    }
}

/// The value of the count's guard.
proof fn lemma_count_guard(m: Mem, args: Args, pt: Point, w: Word)
    requires
        pt.len() > 1,
    ensures
        eval_affine(m, args, pt, count_guard(w)) == match word_value(m, args, pt, w) {
            Some(n) => Some(n - 1 - pt[1]),
            None => None,
        },
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 2);
    let g = count_guard(w);
    assert(g.linear.terms[0] == (-1int, Var::Dim(DimId(1))) && g.words[0] == (1int, w));
}

/// The first terms of a longer sum.
proof fn lemma_terms_prefix(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, n: nat)
    requires
        n <= a.len() <= b.len(),
        forall|k: int| 0 <= k < a.len() ==> #[trigger] a[k] == b[k],
    ensures
        sum_terms(args, pt, a, n) == sum_terms(args, pt, b, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_prefix(args, pt, a, b, (n - 1) as nat);
        assert(a[n - 1] == b[n - 1]);
    }
}

/// Two lists of guards that differ in guard 2 alone: they have values together, and hold together,
/// as that one does.
proof fn lemma_one_guard(m: Mem, args: Args, pt: Point, was: Seq<Affine>, a: Affine)
    requires
        was.len() > 2,
    ensures
        guards_defined(m, args, pt, was.update(2, a)) && eval_affine(m, args, pt, was[2]) is Some
            ==> guards_defined(m, args, pt, was),
        guards_hold(m, args, pt, was) && (eval_affine(m, args, pt, a) matches Some(y) && y >= 0)
            ==> guards_hold(m, args, pt, was.update(2, a)),
{
    let gs = was.update(2, a);
    assert forall|k: int| 0 <= k < was.len() && k != 2 implies #[trigger] was[k] == gs[k] by {}
    if guards_defined(m, args, pt, gs) && eval_affine(m, args, pt, was[2]) is Some {
        assert forall|k: int| 0 <= k < was.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            was[k],
        )) is Some by {
            assert(eval_affine(m, args, pt, gs[k]) is Some);
        }
    }
    if guards_hold(m, args, pt, was) && (eval_affine(m, args, pt, a) matches Some(y) && y >= 0) {
        assert forall|k: int|
            #![trigger eval_affine(m, args, pt, gs[k])]
            0 <= k < gs.len() implies match eval_affine(m, args, pt, gs[k]) {
            Some(g) => g >= 0,
            None => false,
        } by {
            if k != 2 {
                assert(eval_affine(m, args, pt, was[k]) is Some);
            }
        }
    }
}

/// The token and the request of a point of the read lie in the box of a fact about each token and
/// request.
proof fn lemma_fact_box(args: Args, v: View, pt: Point)
    requires
        v.rank > 3 && v.bounds.len() == v.rank && in_box(args, pt, v.rank, v.bounds),
        of_coordinates(v.bounds[0], 0) && of_coordinates(v.bounds[3], 0),
    ensures
        in_box(args, seq![pt[0], pt[3]], 2, seq![v.bounds[0], v.bounds[3]]),
{
    let p: Point = seq![pt[0], pt[3]];
    let bs = seq![v.bounds[0], v.bounds[3]];
    assert(eval_linear(args, pt, v.bounds[0]) is Some);
    assert(eval_linear(args, pt, v.bounds[3]) is Some);
    lemma_bound_anywhere(args, p, pt, v.bounds[0], v.bounds[0].terms.len());
    lemma_bound_anywhere(args, p, pt, v.bounds[3], v.bounds[3].terms.len());
    assert(bs[0] == v.bounds[0] && bs[1] == v.bounds[3]);
}

/// What the fact about each token and request says at the token and the request of a point of the
/// read.
proof fn lemma_fact_at_read(m: Mem, args: Args, v: View, f: MemAssert, pt: Point)
    requires
        v.rank > 3 && v.bounds.len() == v.rank && in_box(args, pt, v.rank, v.bounds),
        of_coordinates(v.bounds[0], 0) && of_coordinates(v.bounds[3], 0),
        f matches MemAssert::AllHold { rank, bounds, guards, conclusion } && {
            &&& rank == 2 && bounds == seq![v.bounds[0], v.bounds[3]] && guards.len() == 2
            &&& affine_of_coordinates(guards[0], 2) && affine_of_coordinates(guards[1], 2)
            &&& eval_affine(m, args, pt, turned(guards[0])) matches Some(y) && y >= 0
            &&& eval_affine(m, args, pt, turned(guards[1])) matches Some(y) && y >= 0
        },
        int_fact_holds(m, args, f),
    ensures
        eval_affine(m, args, seq![pt[0], pt[3]], f->AllHold_conclusion) matches Some(y) && y >= 0,
{
    let p: Point = seq![pt[0], pt[3]];
    lemma_fact_box(args, v, pt);
    lemma_fact_guards(m, args, f->AllHold_guards, p, pt);
    lemma_all_at(m, args, f, p);
}

/// `counted`, with the place `at` of the count among the words of the fact.
#[verifier::opaque]
spec fn counted_at(v: View, gs: Seq<Affine>, f: MemAssert, defined: MemAssert, at: int) -> bool {
    let e = f->AllHold_conclusion;
    let (by, w) = e.words[at];
    &&& v.rank > 3 && v.bounds.len() == v.rank && v.guards.len() > 2
    &&& f is AllHold && f->AllHold_rank == 2 && f->AllHold_bounds == seq![v.bounds[0], v.bounds[3]]
    &&& of_coordinates(v.bounds[0], 0) && of_coordinates(v.bounds[3], 0)
    &&& f->AllHold_guards.len() == 2 && affine_of_coordinates(f->AllHold_guards[0], 2)
        && affine_of_coordinates(f->AllHold_guards[1], 2) && affine_of_coordinates(e, 2)
    &&& turned(f->AllHold_guards[0]) == v.guards[0] && turned(f->AllHold_guards[1]) == v.guards[1]
    &&& 0 <= at < e.words.len() && by < 0 && of_coordinates(w.index, 1)
    &&& v.guards[2] == count_guard(w) && gs == v.guards.update(2, without_count(e, at))
    &&& defined == MemAssert::AllHold {
        rank: 1,
        bounds: seq![v.bounds[0]],
        guards: seq![],
        conclusion: Affine { linear: linear_sum(0, seq![]), words: seq![(1, w)] },
    }
}

/// At one point of the read: the wider guards have values only where the card's have, and hold
/// where the card's do.
proof fn lemma_counted_at(
    m: Mem,
    args: Args,
    v: View,
    gs: Seq<Affine>,
    said: (MemAssert, MemAssert),
    at: int,
    pt: Point,
)
    requires
        counted_at(v, gs, said.0, said.1, at),
        int_fact_holds(m, args, said.0) && int_fact_holds(m, args, said.1),
        in_box(args, pt, v.rank, v.bounds),
    ensures
        guards_defined(m, args, pt, gs) ==> guards_defined(m, args, pt, v.guards),
        guards_hold(m, args, pt, v.guards) ==> guards_hold(m, args, pt, gs),
{
    reveal(counted_at);
    let (f, defined) = said;
    let e = f->AllHold_conclusion;
    let w = e.words[at].1;
    lemma_count_defined(m, args, v, w, defined, pt);
    lemma_count_guard(m, args, pt, w);
    lemma_one_guard(m, args, pt, v.guards, without_count(e, at));
    if guards_hold(m, args, pt, v.guards) {
        lemma_wider_holds(m, args, v, gs, said, at, pt);
    }
}

/// **Taking the count out leaves a read of which the card's is a part.**
pub proof fn lemma_counted(
    m: Mem,
    args: Args,
    v: View,
    gs: Seq<Affine>,
    f: MemAssert,
    defined: MemAssert,
)
    requires
        counted(v, gs, f, defined),
        int_fact_holds(m, args, f) && int_fact_holds(m, args, defined),
    ensures
        guards_serve(m, args, v, gs),
{
    let at = choose|at: int| counted_at(v, gs, f, defined, at);
    assert(counted_at(v, gs, f, defined, at)) by {
        reveal(counted);
        reveal(counted_at);
        let e = f->AllHold_conclusion;
        let i = choose|i: int|
            #![trigger e.words[i]]
            {
                let (by, w) = e.words[i];
                &&& 0 <= i < e.words.len() && by < 0 && of_coordinates(w.index, 1)
                &&& v.guards[2] == count_guard(w) && gs == v.guards.update(2, without_count(e, i))
                &&& defined == MemAssert::AllHold {
                    rank: 1,
                    bounds: seq![v.bounds[0]],
                    guards: seq![],
                    conclusion: Affine { linear: linear_sum(0, seq![]), words: seq![(1, w)] },
                }
            };
        assert(counted_at(v, gs, f, defined, i));
    }
    reveal(guards_serve);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies (guards_defined(
        m,
        args,
        pt,
        gs,
    ) ==> guards_defined(m, args, pt, v.guards)) && (guards_hold(m, args, pt, v.guards)
        ==> guards_hold(m, args, pt, gs)) by {
        lemma_counted_at(m, args, v, gs, (f, defined), at, pt);
    }
}

/// The guards of a read serve for themselves.
proof fn lemma_own_guards_serve(m: Mem, args: Args, v: View)
    ensures
        guards_serve(m, args, v, v.guards),
{
    reveal(guards_serve);
}

// ---------------------------------------------------------------- What the check decides
/// **The read `r2` is a card's read `r` said as the step's, by the facts `fs`**: that its tokens
/// are tokens of the step, and, where it counts by a table of its own, the two about that count.
#[verifier::opaque]
pub open spec fn card_read(
    r: (View, TargetName),
    r2: (View, TargetName),
    fs: Seq<MemAssert>,
) -> bool {
    exists|x: CardTokens, some: bool, gs: Seq<Affine>| #[trigger]
        said_as_step(r, gs, r2, x) && #[trigger] rows_fact(x, some) == fs[0] && (if fs.len() == 1 {
            gs == r.0.guards
        } else {
            fs.len() == 3 && counted(r.0, gs, fs[1], fs[2])
        })
}

/// **Where its facts are carried to the reading unit, the step's read gives the card's.**
pub proof fn lemma_card_steps(
    args: Args,
    r: (View, TargetName),
    r2: (View, TargetName),
    more: Seq<(MemAssert, IntFactSource)>,
    u: int,
)
    requires
        card_read(r, r2, crate::words_live::facts_of(more)),
        crate::words_live::all_live(more, u),
    ensures
        steps_to(
            args,
            MemAssert::Stores { view: r2.0, target: r2.1 },
            MemAssert::Stores { view: r.0, target: r.1 },
            more,
            u,
        ),
{
    reveal(card_read);
    reveal(steps_to);
    let fs = crate::words_live::facts_of(more);
    let (x, some, gs) = choose|x: CardTokens, some: bool, gs: Seq<Affine>| #[trigger]
        said_as_step(r, gs, r2, x) && #[trigger] rows_fact(x, some) == fs[0] && (if fs.len() == 1 {
            gs == r.0.guards
        } else {
            fs.len() == 3 && counted(r.0, gs, fs[1], fs[2])
        });
    let (a2, a) = (
        MemAssert::Stores { view: r2.0, target: r2.1 },
        MemAssert::Stores { view: r.0, target: r.1 },
    );
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, a2, env) && facts_live(
            more,
            u,
            m,
            args,
        ) ==> holds(cx, m, args, names, a, env)) by {
        if holds(cx, m, args, names, a2, env) && facts_live(more, u, m, args) {
            assert forall|k: int| 0 <= k < more.len() implies int_fact_holds(
                m,
                args,
                #[trigger] fs[k],
            ) by {
                reveal(facts_live);
                reveal(crate::words_live::all_live);
                assert(fact_live_at(more[k].1, u));
                assert(int_fact_holds(m, args, more[k].0));
            }
            assert(fs.len() == more.len());
            if fs.len() == 1 {
                lemma_own_guards_serve(m, args, r.0);
            } else {
                assert(int_fact_holds(m, args, fs[1]) && int_fact_holds(m, args, fs[2]));
                lemma_counted(m, args, r.0, gs, fs[1], fs[2]);
            }
            assert(int_fact_holds(m, args, fs[0]));
            lemma_card_part(ReadContext { cx, args, names, env }, m, r, gs, r2, x, some);
        }
    }
}

/// `a`, read before unit `c`, is a part of the read `a2` at every argument the frame admits, by
/// facts that are carried to the unit.
#[verifier::opaque]
pub open spec fn part_of_read(dd: Deployment, q: nat, c: int, a2: MemAssert, a: MemAssert) -> bool {
    exists|more: Seq<(MemAssert, IntFactSource)>| #[trigger]
        crate::words_live::all_live(more, c) && forall|args: Args| #[trigger]
            args_ok(dd, q, args) ==> facts_quiet(dd, q, args, c, more) && steps_to(
                args,
                a2,
                a,
                more,
                c,
            )
}

/// The facts of a card's read, carried to its unit, make it a part of the step's.
pub proof fn lemma_part_of_read(
    dd: Deployment,
    q: nat,
    c: int,
    r: (View, TargetName),
    r2: (View, TargetName),
    more: Seq<(MemAssert, IntFactSource)>,
)
    requires
        card_read(r, r2, crate::words_live::facts_of(more)),
        crate::words_live::all_live(more, c),
        forall|args: Args| #[trigger] args_ok(dd, q, args) ==> facts_quiet(dd, q, args, c, more),
    ensures
        part_of_read(
            dd,
            q,
            c,
            MemAssert::Stores { view: r2.0, target: r2.1 },
            MemAssert::Stores { view: r.0, target: r.1 },
        ),
{
    reveal(part_of_read);
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies steps_to(
        args,
        MemAssert::Stores { view: r2.0, target: r2.1 },
        MemAssert::Stores { view: r.0, target: r.1 },
        more,
        c,
    ) by {
        lemma_card_steps(args, r, r2, more, c);
    }
}

/// **A read that has its values in pieces gives them to each part of it.**
pub proof fn lemma_part_found(dd: Deployment, q: nat, c: int, a2: MemAssert, a: MemAssert)
    requires
        part_of_read(dd, q, c, a2, a),
        crate::values_pieces::pieces_found(dd, q, c, a2),
    ensures
        part_found(dd, q, c, a),
{
    reveal(part_of_read);
    reveal(part_found);
    let more = choose|more: Seq<(MemAssert, IntFactSource)>| #[trigger]
        crate::words_live::all_live(more, c) && forall|args: Args| #[trigger]
            args_ok(dd, q, args) ==> facts_quiet(dd, q, args, c, more) && steps_to(
                args,
                a2,
                a,
                more,
                c,
            );
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies exists|
        b: MemAssert,
        F: Seq<(MemAssert, IntFactSource)>,
    | #[trigger]
        part_ok(dd, q, args, c, (b, a), F) by {
        reveal(crate::values_pieces::pieces_found);
        assert(in_pieces(dd, q, args, c, a2)) by {
            reveal(in_pieces);
        }
        assert(part_ok(dd, q, args, c, (a2, a), more)) by {
            reveal(part_ok);
        }
    }
}

/// `a`, read before unit `c` of plan `q`, is a part of a read that has its values in pieces, at
/// every argument the frame admits.
#[verifier::opaque]
pub open spec fn part_found(dd: Deployment, q: nat, c: int, a: MemAssert) -> bool {
    forall|args: Args| #[trigger]
        args_ok(dd, q, args) ==> exists|b: MemAssert, F: Seq<(MemAssert, IntFactSource)>|
         #[trigger]
            part_ok(dd, q, args, c, (b, a), F)
}

/// The items of a unit that has all tokens of the step.
// verus-lint: allow(no-new-open-spec): a term constructor
pub open spec fn all_tokens(x: CardTokens) -> Affine {
    Affine { linear: parameter_plus(x.step, 0), words: seq![] }
}

/// **Unit `u` has the tokens `x` of the step, and they are tokens of the step**: its items are
/// batch tokens, as many as its own parameter says, its item `i` is token `i + c`, and that `c` and
/// its own number are together at most the step's is a fact that holds where the unit starts.
#[verifier::opaque]
pub open spec fn has_tokens(dd: Deployment, q: nat, u: int, x: CardTokens) -> bool {
    let (k, b) = (contract_of(dd, q, u), plan_unit(dd, q, u).binding);
    &&& x.c >= 0 && k.items == Affine { linear: parameter_plus(x.own, 0), words: seq![] }
    &&& is_const(b.item_group, -2) && b.item_index == Affine {
        linear: linear_sum(x.c, seq![(1, Var::Dim(DimId(0)))]),
        words: seq![],
    }
    &&& exists|more: Seq<(MemAssert, IntFactSource)>, some: bool| #[trigger]
        crate::words_live::all_live(more, u) && crate::words_live::facts_of(more) == seq![
            #[trigger] rows_fact(x, some),
        ] && forall|args: Args| #[trigger]
            args_ok(dd, q, args) ==> facts_quiet(dd, q, args, u, more)
}

} // verus!
