//! Rule::ReachingDefs, value half: **a port of one GPU that names its value by another GPU's
//! tables**, read in its own words.
//!
//! A value that every GPU of a step computes is named once: the name, the pin and the count of its
//! port are in the table words of the first GPU, and each GPU's launch loads the words of its own
//! tables, so its view has its places and its guards in those. The two tables hold the same words,
//! and the port says so itself: for each word of the name it has two guards, own word less the
//! other's and the reverse, both at least 0 (`word_gap`). At a point of the port the two words are
//! therefore equal, and where they are not equal there is no point.
//!
//! So the source of the port's value is looked for in its **own words**: the same box, bytes and
//! coordinates, without the pin's guards and without the equality guards, and named by its own
//! table. That is a read as any other. What is found of it, one source or pieces cut off one after
//! the other, is found of the port (`lemma_own_words`): the port reads the same bytes at fewer
//! points, and names the same value at each (`reads_less`). A cut adds the same guard to both, so
//! it changes nothing of that.
//!
//! **What this does not say**: that the port has a point for each element that its launch reads.
//! Where the two tables differ a point is missing, and nothing here refuses it. That there is none
//! missing is asked of the port's coverage (`coral-plan-units`), with the facts that the two tables
//! were filled alike.
//!
//! What it needs of the memory: every guard that the port has beside its own has a value at each
//! point of the box. A table that is shorter than the box, or not yet filled, has none, and
//! `reads_less` is then false. It is a premise of its own (`other_guards_have_values`), which a
//! carried fact about the words has to give.
#[cfg(verus_keep_ghost)]
use crate::reach_values::*;
#[cfg(verus_keep_ghost)]
use crate::values_in_window::{lemma_carry_more, lemma_live_both};
#[cfg(verus_keep_ghost)]
use crate::values_pieces::pieces_found;
#[cfg(verus_keep_ghost)]
use crate::values_src::read_found;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{View, *};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_unary_negation};
use vstd::prelude::*;

pub mod found;

verus! {

// ---------------------------------------------------------------- What the two reads have to do
// with each other
/// Two names are of one element of one value at point `pt`, if either is of any.
#[verifier::opaque]
pub open spec fn same_name_at(m: Mem, args: Args, pt: Point, t: TargetName, s: TargetName) -> bool {
    &&& s.node == t.node
    &&& eval_affine(m, args, pt, s.group) == eval_affine(m, args, pt, t.group)
    &&& eval_affine(m, args, pt, s.index) == eval_affine(m, args, pt, t.index)
    &&& eval_affine(m, args, pt, s.element) == eval_affine(m, args, pt, t.element)
}

/// **At memory `m` the read `a` is the read `own` at fewer points, or at the same**: they have one
/// box and read the same bytes at each point; wherever the guards of `own` have values, so have
/// those of `a`; and a point of `a` is one of `own`, where both name the same.
#[verifier::opaque]
pub open spec fn reads_less(m: Mem, args: Args, own: MemAssert, a: MemAssert) -> bool {
    match (own, a) {
        (MemAssert::Stores { view: v, target: t }, MemAssert::Stores { view: w, target: s }) => {
            &&& w.rank == v.rank && w.bounds == v.bounds && w.cells == v.cells && w.codec == v.codec
                && w.lane == v.lane
            &&& forall|pt: Point| #[trigger]
                in_box(args, pt, v.rank, v.bounds) && guards_defined(m, args, pt, v.guards) ==> {
                    &&& guards_defined(m, args, pt, w.guards)
                    &&& guards_hold(m, args, pt, w.guards) ==> guards_hold(m, args, pt, v.guards)
                        && same_name_at(m, args, pt, t, s)
                }
        },
        _ => false,
    }
}

/// The same at every memory in which the facts `more` hold that are live at unit `c`.
#[verifier::opaque]
pub open spec fn reads_less_by(
    args: Args,
    own: MemAssert,
    a: MemAssert,
    more: Seq<(MemAssert, IntFactSource)>,
    c: int,
) -> bool {
    &&& own is Stores && a is Stores
    &&& forall|m: Mem| #[trigger] facts_live(more, c, m, args) ==> reads_less(m, args, own, a)
}

// ---------------------------------------------------------------- At one memory
/// One guard more, behind the others.
proof fn lemma_one_more(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, g: Affine)
    ensures
        guards_defined(m, args, pt, gs.push(g)) == (guards_defined(m, args, pt, gs) && eval_affine(
            m,
            args,
            pt,
            g,
        ) is Some),
        guards_hold(m, args, pt, gs.push(g)) == (guards_hold(m, args, pt, gs) && (eval_affine(
            m,
            args,
            pt,
            g,
        ) matches Some(x) && x >= 0)),
{
    let all = gs.push(g);
    assert(all[gs.len() as int] == g);
    assert forall|k: int| 0 <= k < gs.len() implies all[k] == #[trigger] gs[k] by {}
    if guards_defined(m, args, pt, all) {
        assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            gs[k],
        )) is Some by {
            assert(eval_affine(m, args, pt, all[k]) is Some);
        }
        assert(eval_affine(m, args, pt, all[gs.len() as int]) is Some);
    }
    if guards_hold(m, args, pt, all) {
        assert forall|k: int|
            #![trigger eval_affine(m, args, pt, gs[k])]
            0 <= k < gs.len() implies match eval_affine(m, args, pt, gs[k]) {
            Some(x) => x >= 0,
            None => false,
        } by {
            assert(eval_affine(m, args, pt, all[k]) is Some);
        }
        assert(eval_affine(m, args, pt, all[gs.len() as int]) is Some);
    }
}

/// What the read in own words stores, the other stores too.
proof fn lemma_less_holds(h: ReadContext, m: Mem, own: MemAssert, a: MemAssert)
    requires
        reads_less(m, h.args, own, a),
        holds(h.cx, m, h.args, h.names, own, h.env),
    ensures
        holds(h.cx, m, h.args, h.names, a, h.env),
{
    reveal(reads_less);
    let (v, t) = (own->Stores_view, own->Stores_target);
    let (w, s) = (a->Stores_view, a->Stores_target);
    assert forall|pt: Point| #[trigger] in_box(h.args, pt, w.rank, w.bounds) implies guards_defined(
        m,
        h.args,
        pt,
        w.guards,
    ) && (guards_hold(m, h.args, pt, w.guards) ==> stores_at(
        h.cx,
        m,
        h.args,
        h.names,
        w,
        s,
        h.env,
        pt,
    )) by {
        lemma_stores_at_point(h, m, v, t, pt);
        assert(in_box(h.args, pt, v.rank, v.bounds));
        if guards_hold(m, h.args, pt, w.guards) {
            assert(target_id(m, h.args, h.names, s, pt) == target_id(m, h.args, h.names, t, pt))
                by {
                reveal(same_name_at);
            }
            assert(view_scalar(h.cx, m, h.args, w, pt) == view_scalar(h.cx, m, h.args, v, pt));
        }
    }
}

/// A cut adds the same guard to both.
proof fn lemma_less_cut(m: Mem, args: Args, own: MemAssert, a: MemAssert, g: Affine)
    requires
        reads_less(m, args, own, a),
    ensures
        reads_less(m, args, restrict(own, g), restrict(a, g)),
{
    reveal(reads_less);
    reveal(restrict);
    let (v, w) = (own->Stores_view, a->Stores_view);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && guards_defined(
            m,
            args,
            pt,
            v.guards.push(g),
        ) implies guards_defined(m, args, pt, w.guards.push(g)) && (guards_hold(
        m,
        args,
        pt,
        w.guards.push(g),
    ) ==> guards_hold(m, args, pt, v.guards.push(g)) && same_name_at(
        m,
        args,
        pt,
        own->Stores_target,
        a->Stores_target,
    )) by {
        lemma_one_more(m, args, pt, v.guards, g);
        lemma_one_more(m, args, pt, w.guards, g);
    }
}

// ---------------------------------------------------------------- With the carried facts
/// A cut keeps it wherever the facts hold.
proof fn lemma_less_by_cut(
    args: Args,
    own: MemAssert,
    a: MemAssert,
    more: Seq<(MemAssert, IntFactSource)>,
    c: int,
    g: Affine,
)
    requires
        reads_less_by(args, own, a, more, c),
    ensures
        reads_less_by(args, restrict(own, g), restrict(a, g), more, c),
{
    reveal(reads_less_by);
    assert(restrict(own, g) is Stores && restrict(a, g) is Stores) by {
        reveal(restrict);
    }
    assert forall|m: Mem| #[trigger] facts_live(more, c, m, args) implies reads_less(
        m,
        args,
        restrict(own, g),
        restrict(a, g),
    ) by {
        lemma_less_cut(m, args, own, a, g);
    }
}

/// A piece of the read in own words is one of the other, with the facts `more` beside its own.
proof fn lemma_less_piece(
    at: (Deployment, nat, Args, int),
    own: MemAssert,
    a: MemAssert,
    p: ValPiece,
    more: Seq<(MemAssert, IntFactSource)>,
)
    requires
        piece_ok(at.0, at.1, at.2, at.3, own, p),
        facts_quiet(at.0, at.1, at.2, at.3, more),
        reads_less_by(at.2, own, a, more, at.3),
    ensures
        piece_ok(at.0, at.1, at.2, at.3, a, (p.0, p.1 + more, p.2)),
{
    let (d, q, args, c) = at;
    reveal(piece_ok);
    lemma_carry_more(d, q, args, c, p, more);
    let all = p.1 + more;
    assert(trans_ok(args, p.2, a, all, c)) by {
        reveal(trans_ok);
        reveal(reads_less_by);
        assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
            holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, p.2, env) && facts_live(
                all,
                c,
                m,
                args,
            ) ==> holds(cx, m, args, names, a, env)) by {
            if holds(cx, m, args, names, p.2, env) && facts_live(all, c, m, args) {
                lemma_live_both(p.1, more, c, m, args);
                assert(holds(cx, m, args, names, own, env));
                lemma_less_holds(ReadContext { cx, args, names, env }, m, own, a);
            }
        }
    }
}

/// The same of a piece that is read through a name link.
proof fn lemma_less_named(
    at: (Deployment, nat, Args, int),
    own: MemAssert,
    a: MemAssert,
    p: ValPiece,
    more: Seq<(MemAssert, IntFactSource)>,
    l: NameLink,
)
    requires
        src_carry(at.0, at.1, at.2, at.3, p.2, p.0, p.1),
        trans_named_ok(at.2, p.2, own, p.1, at.3, l),
        facts_quiet(at.0, at.1, at.2, at.3, more),
        reads_less_by(at.2, own, a, more, at.3),
    ensures
        src_carry(at.0, at.1, at.2, at.3, p.2, p.0, p.1 + more),
        trans_named_ok(at.2, p.2, a, p.1 + more, at.3, l),
{
    let (d, q, args, c) = at;
    lemma_carry_more(d, q, args, c, p, more);
    let all = p.1 + more;
    reveal(trans_named_ok);
    reveal(reads_less_by);
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, p.2, env) && facts_live(
            all,
            c,
            m,
            args,
        ) && link_holds(l, m, args, names) ==> holds(cx, m, args, names, a, env)) by {
        if holds(cx, m, args, names, p.2, env) && facts_live(all, c, m, args) && link_holds(
            l,
            m,
            args,
            names,
        ) {
            lemma_live_both(p.1, more, c, m, args);
            assert(holds(cx, m, args, names, own, env));
            lemma_less_holds(ReadContext { cx, args, names, env }, m, own, a);
        }
    }
}

/// Pieces cut off one after the other: the same cuts, and each piece with the facts `more`.
proof fn lemma_less_parts(
    at: (Deployment, nat, Args, int),
    own: MemAssert,
    a: MemAssert,
    gs: Seq<Affine>,
    ps: Seq<ValPiece>,
    more: Seq<(MemAssert, IntFactSource)>,
) -> (r: Seq<ValPiece>)
    requires
        parts_found(at.0, at.1, at.2, at.3, own, gs, ps),
        facts_quiet(at.0, at.1, at.2, at.3, more),
        reads_less_by(at.2, own, a, more, at.3),
    ensures
        parts_found(at.0, at.1, at.2, at.3, a, gs, r),
    decreases gs.len(),
{
    let (d, q, args, c) = at;
    reveal(parts_found);
    assert(a is Stores) by {
        reveal(reads_less_by);
    }
    if gs.len() == 0 {
        let p: ValPiece = (ps[0].0, ps[0].1 + more, ps[0].2);
        lemma_less_piece(at, own, a, ps[0], more);
        lemma_whole_part(d, q, args, c, a, p);
        assert(gs =~= Seq::empty());
        seq![p]
    } else {
        let g = gs[0];
        let p: ValPiece = (ps[0].0, ps[0].1 + more, ps[0].2);
        lemma_less_by_cut(args, own, a, more, c, g);
        lemma_less_piece(at, restrict(own, g), restrict(a, g), ps[0], more);
        lemma_less_by_cut(args, own, a, more, c, neg1(g));
        let rest = lemma_less_parts(
            at,
            restrict(own, neg1(g)),
            restrict(a, neg1(g)),
            gs.skip(1),
            ps.skip(1),
            more,
        );
        lemma_cut_off(d, q, args, c, a, (g, p), (gs.skip(1), rest));
        assert(seq![g] + gs.skip(1) =~= gs);
        seq![p] + rest
    }
}

/// A verbatim source is one piece without a cut.
proof fn lemma_source_part(at: (Deployment, nat, Args, int), a: MemAssert)
    requires
        a is Stores,
        read_found(at.0, at.1, at.3, a),
        args_ok(at.0, at.1, at.2),
    ensures
        exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
            parts_found(at.0, at.1, at.2, at.3, a, gs, ps),
{
    let (d, q, args, c) = at;
    reveal(read_found);
    let s = choose|s: ValSrc| #[trigger]
        val_src_ok(d, q, c, a, s) && forall|x: Args| #[trigger]
            args_ok(d, q, x) ==> vals_quiet(d, q, x, src_lo(s), c, a);
    lemma_plain_carry(d, q, args, c, a, s);
    let p: ValPiece = (s, Seq::empty(), a);
    assert(piece_ok(d, q, args, c, a, p)) by {
        reveal(piece_ok);
        reveal(trans_ok);
    }
    lemma_whole_part(d, q, args, c, a, p);
}

/// **What is found of a port's read in own words is found of the port**: if the read `own` before
/// unit `c` has its source or its pieces, and wherever the facts `more` hold the read `a` is `own`
/// at fewer points, then `a` has its pieces. Each of `more` has its own source, and nothing writes
/// its words before unit `c`.
pub proof fn lemma_own_words(
    d: Deployment,
    q: nat,
    c: int,
    own: MemAssert,
    a: MemAssert,
    more: Seq<(MemAssert, IntFactSource)>,
)
    requires
        own is Stores,
        read_found(d, q, c, own) || pieces_found(d, q, c, own),
        forall|args: Args| #[trigger]
            args_ok(d, q, args) ==> facts_quiet(d, q, args, c, more) && reads_less_by(
                args,
                own,
                a,
                more,
                c,
            ),
    ensures
        pieces_found(d, q, c, a),
{
    reveal(pieces_found);
    assert forall|args: Args| #[trigger] args_ok(d, q, args) implies {
        ||| exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
            parts_found(d, q, args, c, a, gs, ps)
        ||| exists|gl: (Affine, NameLink), ps: (ValPiece, ValPiece)| #[trigger]
            two_named(d, q, args, c, a, gl, ps)
    } by {
        let at = (d, q, args, c);
        if read_found(d, q, c, own) {
            lemma_source_part(at, own);
        }
        if exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
            parts_found(d, q, args, c, own, gs, ps) {
            let (gs, ps) = choose|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
                parts_found(d, q, args, c, own, gs, ps);
            let r = lemma_less_parts(at, own, a, gs, ps, more);
            assert(parts_found(d, q, args, c, a, gs, r));
        } else {
            let (gl, ps) = choose|gl: (Affine, NameLink), ps: (ValPiece, ValPiece)| #[trigger]
                two_named(d, q, args, c, own, gl, ps);
            lemma_less_two(at, own, a, gl, ps, more);
        }
    }
}

/// Two pieces of which the second is read through a name link.
proof fn lemma_less_two(
    at: (Deployment, nat, Args, int),
    own: MemAssert,
    a: MemAssert,
    gl: (Affine, NameLink),
    ps: (ValPiece, ValPiece),
    more: Seq<(MemAssert, IntFactSource)>,
)
    requires
        two_named(at.0, at.1, at.2, at.3, own, gl, ps),
        facts_quiet(at.0, at.1, at.2, at.3, more),
        reads_less_by(at.2, own, a, more, at.3),
    ensures
        two_named(
            at.0,
            at.1,
            at.2,
            at.3,
            a,
            gl,
            ((ps.0.0, ps.0.1 + more, ps.0.2), (ps.1.0, ps.1.1 + more, ps.1.2)),
        ),
{
    let (g, l) = gl;
    reveal(two_named);
    assert(a is Stores) by {
        reveal(reads_less_by);
    }
    lemma_less_by_cut(at.2, own, a, more, at.3, g);
    lemma_less_piece(at, restrict(own, g), restrict(a, g), ps.0, more);
    lemma_less_by_cut(at.2, own, a, more, at.3, neg1(g));
    lemma_less_named(at, restrict(own, neg1(g)), restrict(a, neg1(g)), ps.1, more, l);
}

// ---------------------------------------------------------------- From the port's own guards
/// The guard `a - b >= 0` of two table words.
// verus-lint: allow(no-new-open-spec): one term, which a contract's guards are compared with
pub open spec fn word_gap(a: Word, b: Word) -> Affine {
    Affine {
        linear: Linear { constant: 0, terms: seq![], stride_terms: seq![] },
        words: seq![(1int, a), (-1int, b)],
    }
}

/// The guards `gs` say that two words are equal: each is at least the other.
// verus-lint: allow(no-new-open-spec): two memberships
pub open spec fn says_equal(gs: Seq<Affine>, a: Word, b: Word) -> bool {
    gs.contains(word_gap(a, b)) && gs.contains(word_gap(b, a))
}

/// The terms `x` and `y` are the same but for words that the guards `gs` say are equal.
#[verifier::opaque]
pub open spec fn same_but_words(gs: Seq<Affine>, x: Affine, y: Affine) -> bool {
    &&& x.linear == y.linear && x.words.len() == y.words.len()
    &&& forall|k: int|
        0 <= k < x.words.len() ==> (#[trigger] x.words[k]).0 == y.words[k].0 && (x.words[k].1
            == y.words[k].1 || says_equal(gs, x.words[k].1, y.words[k].1))
}

/// **The port `w`, `s` and its read in own words `v`, `t`**: one box, the same bytes, each guard of
/// the own read among the port's, and a name that differs in words alone that the port's guards say
/// are equal.
#[verifier::opaque]
pub open spec fn in_own_words(v: View, t: TargetName, w: View, s: TargetName) -> bool {
    &&& w.rank == v.rank && w.bounds == v.bounds && w.cells == v.cells && w.codec == v.codec
        && w.lane == v.lane
    &&& forall|j: int| 0 <= j < v.guards.len() ==> w.guards.contains(#[trigger] v.guards[j])
    &&& s.node == t.node && s.element == t.element
    &&& same_but_words(w.guards, t.group, s.group) && same_but_words(w.guards, t.index, s.index)
}

/// **Each guard that the port `w` has beside those of `v` has a value at every point of the box**,
/// whether it holds there or not. A guard without one would make the point no point without a word:
/// a stored read asks a value of every guard over the whole box (`memory::holds`).
#[verifier::opaque]
pub open spec fn other_guards_have_values(m: Mem, args: Args, v: View, w: View) -> bool {
    forall|pt: Point, k: int|
        #![trigger in_box(args, pt, w.rank, w.bounds), w.guards[k]]
        in_box(args, pt, w.rank, w.bounds) && 0 <= k < w.guards.len() && !v.guards.contains(
            w.guards[k],
        ) ==> eval_affine(m, args, pt, w.guards[k]) is Some
}

/// A guard among those that hold is at least 0.
proof fn lemma_guard_at(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, g: Affine)
    requires
        guards_hold(m, args, pt, gs),
        gs.contains(g),
    ensures
        eval_affine(m, args, pt, g) matches Some(x) && x >= 0,
{
    let k = gs.index_of(g);
    assert(eval_affine(m, args, pt, gs[k]) is Some);
}

/// Words that the guards say are equal are equal where the guards hold.
proof fn lemma_equal_words(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, a: Word, b: Word)
    requires
        guards_hold(m, args, pt, gs),
        says_equal(gs, a, b),
    ensures
        word_value(m, args, pt, a) is Some,
        word_value(m, args, pt, a) == word_value(m, args, pt, b),
{
    lemma_guard_at(m, args, pt, gs, word_gap(a, b));
    lemma_guard_at(m, args, pt, gs, word_gap(b, a));
    lemma_gap(m, args, pt, a, b);
    lemma_gap(m, args, pt, b, a);
}

/// What such a guard is worth.
proof fn lemma_gap(m: Mem, args: Args, pt: Point, a: Word, b: Word)
    ensures
        eval_affine(m, args, pt, word_gap(a, b)) == match (
            word_value(m, args, pt, a),
            word_value(m, args, pt, b),
        ) {
            (Some(x), Some(y)) => Some(x - y),
            _ => None,
        },
{
    reveal_with_fuel(sum_words, 3);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    let ws = word_gap(a, b).words;
    assert(ws[0] == (1int, a) && ws[1] == (-1int, b));
    let (x, y) = (word_value(m, args, pt, a), word_value(m, args, pt, b));
    if let Some(x) = x {
        lemma_mul_basics(x);
        assert(sum_words(m, args, pt, ws, 1) == Some(x));
        if let Some(y) = y {
            lemma_mul_basics(y);
            lemma_mul_unary_negation(1, y);
            assert(sum_words(m, args, pt, ws, 2) == Some(x - y));
        }
    }
}

/// Terms that are the same but for such words have one value where the guards hold.
proof fn lemma_same_term(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, x: Affine, y: Affine)
    requires
        guards_hold(m, args, pt, gs),
        same_but_words(gs, x, y),
    ensures
        eval_affine(m, args, pt, x) == eval_affine(m, args, pt, y),
{
    reveal(same_but_words);
    assert forall|k: int| 0 <= k < x.words.len() implies (#[trigger] x.words[k]).0 == y.words[k].0
        && word_value(m, args, pt, x.words[k].1) == word_value(m, args, pt, y.words[k].1) by {
        if x.words[k].1 != y.words[k].1 {
            lemma_equal_words(m, args, pt, gs, x.words[k].1, y.words[k].1);
        }
    }
    lemma_same_sum(m, args, pt, x.words, y.words, x.words.len());
}

/// Sums of the same coefficients and the same values are the same.
proof fn lemma_same_sum(
    m: Mem,
    args: Args,
    pt: Point,
    x: Seq<(int, Word)>,
    y: Seq<(int, Word)>,
    n: nat,
)
    requires
        n <= x.len() && x.len() == y.len(),
        forall|k: int|
            0 <= k < x.len() ==> (#[trigger] x[k]).0 == y[k].0 && word_value(m, args, pt, x[k].1)
                == word_value(m, args, pt, y[k].1),
    ensures
        sum_words(m, args, pt, x, n) == sum_words(m, args, pt, y, n),
    decreases n,
{
    if n > 0 {
        lemma_same_sum(m, args, pt, x, y, (n - 1) as nat);
        assert(x[n - 1].0 == y[n - 1].0);
    }
}

/// **The port reads less than its own words say, where its other guards have values**: at each
/// point of the box, a guard that is not the own read's has one.
pub proof fn lemma_in_own_words(
    m: Mem,
    args: Args,
    own: (View, TargetName),
    port: (View, TargetName),
)
    requires
        in_own_words(own.0, own.1, port.0, port.1),
        other_guards_have_values(m, args, own.0, port.0),
    ensures
        reads_less(
            m,
            args,
            MemAssert::Stores { view: own.0, target: own.1 },
            MemAssert::Stores { view: port.0, target: port.1 },
        ),
{
    reveal(reads_less);
    reveal(in_own_words);
    reveal(other_guards_have_values);
    let ((v, t), (w, s)) = (own, port);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && guards_defined(m, args, pt, v.guards) implies {
        &&& guards_defined(m, args, pt, w.guards)
        &&& guards_hold(m, args, pt, w.guards) ==> guards_hold(m, args, pt, v.guards)
            && same_name_at(m, args, pt, t, s)
    } by {
        assert(in_box(args, pt, w.rank, w.bounds));
        assert forall|k: int| 0 <= k < w.guards.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            w.guards[k],
        )) is Some by {
            if v.guards.contains(w.guards[k]) {
                let j = v.guards.index_of(w.guards[k]);
                assert(eval_affine(m, args, pt, v.guards[j]) is Some);
            }
        }
        if guards_hold(m, args, pt, w.guards) {
            assert forall|j: int|
                #![trigger eval_affine(m, args, pt, v.guards[j])]
                0 <= j < v.guards.len() implies match eval_affine(m, args, pt, v.guards[j]) {
                Some(x) => x >= 0,
                None => false,
            } by {
                assert(w.guards.contains(v.guards[j]));
                let k = w.guards.index_of(v.guards[j]);
                assert(eval_affine(m, args, pt, w.guards[k]) is Some);
            }
            lemma_same_term(m, args, pt, w.guards, t.group, s.group);
            lemma_same_term(m, args, pt, w.guards, t.index, s.index);
            reveal(same_name_at);
        }
    }
}

} // verus!
