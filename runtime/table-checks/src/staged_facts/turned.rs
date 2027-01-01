//! **A fact over two coordinates, checked with the two exchanged.** A fact such as "batch token `t`
//! of request `r` ends within its request" is written for each batch token and each request, though
//! a batch token belongs to one request. Its guards load where request `r` starts, so they do not
//! narrow the last coordinate (`last_room`), and every batch token would be checked against every
//! request. With the coordinates exchanged the request comes first, and only its own batch tokens
//! are visited.
//!
//! The exchanged fact is made anew each time that the fact is checked, which takes a few short
//! lists. It says the same: a point `(t, r)` of the one is the point `(r, t)` of the other
//! ([`lemma_turned`]). A fact that would gain nothing by it, or that names the item by a quotient
//! or a stride, is checked as it is.
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::fact_in,
    coral_plan_ir::data::{affines_den, linears_den},
    coral_spec::model::eval::{CodecEnv, Env},
    coral_spec::execution::memory::{
        eval_affine, eval_linear, guards_defined, guards_hold, holds, in_box, sum_strides,
        sum_terms, sum_words, var_val, word_addr, word_value, Affine, Args, DimId, Linear, Mem,
        MemAssert, Names, Point, Var, Word,
    },
};

verus! {

// ---------------------------------------------------------------- What it says
/// The point with its two coordinates exchanged.
spec fn flip(q: Point) -> Point {
    seq![q[1], q[0]]
}

/// `b` is the term `a` with coordinates 0 and 1 exchanged. Neither names any other coordinate, or
/// the item.
spec fn term_turned(a: (int, Var), b: (int, Var)) -> bool {
    a.0 == b.0 && match a.1 {
        Var::Dim(d) => (d.0 == 0 && b.1 == Var::Dim(DimId(1))) || (d.0 == 1 && b.1 == Var::Dim(
            DimId(0),
        )),
        Var::Param(_) => b.1 == a.1,
        _ => false,
    }
}

/// `b` is the sum `a` with coordinates 0 and 1 exchanged in each term.
spec fn linear_turned(a: Linear, b: Linear) -> bool {
    &&& a.constant == b.constant && a.terms.len() == b.terms.len() && a.stride_terms.len() == 0
        && b.stride_terms.len() == 0
    &&& forall|i: int| 0 <= i < a.terms.len() ==> term_turned(#[trigger] a.terms[i], b.terms[i])
}

/// `b` is the same word as `a`, with the coordinates of its index exchanged.
spec fn word_turned(a: (int, Word), b: (int, Word)) -> bool {
    a.0 == b.0 && a.1.buffer == b.1.buffer && a.1.kind == b.1.kind && linear_turned(
        a.1.index,
        b.1.index,
    )
}

/// `b` is the term `a` with the coordinates exchanged in its linear part and in each word.
spec fn affine_turned(a: Affine, b: Affine) -> bool {
    &&& linear_turned(a.linear, b.linear) && a.words.len() == b.words.len()
    &&& forall|i: int| 0 <= i < a.words.len() ==> word_turned(#[trigger] a.words[i], b.words[i])
}

/// **`b` is the fact `a` with its two coordinates exchanged.**
#[verifier::opaque]
pub(super) closed spec fn fact_turned(a: AssertData, b: AssertData) -> bool {
    match (a, b) {
        (
            AssertData::AllHold { rank: n, bounds: bs, guards: gs, conclusion: x },
            AssertData::AllHold { rank: m, bounds: cs, guards: hs, conclusion: y },
        ) => {
            &&& n == 2 && m == 2 && bs@.len() == 2 && cs@.len() == 2 && gs@.len() == hs@.len()
            &&& linear_turned(bs@[0].den(), cs@[1].den()) && linear_turned(
                bs@[1].den(),
                cs@[0].den(),
            )
            &&& forall|i: int|
                0 <= i < gs@.len() ==> affine_turned(#[trigger] gs@[i].den(), hs@[i].den())
            &&& affine_turned(x.den(), y.den())
        },
        _ => false,
    }
}

/// The first `n` terms have the same sum at the exchanged point.
proof fn lemma_terms_turned(args: Args, q: Point, ts: Seq<(int, Var)>, us: Seq<(int, Var)>, n: nat)
    requires
        q.len() == 2 && n <= ts.len() && ts.len() == us.len(),
        forall|i: int| 0 <= i < ts.len() ==> term_turned(#[trigger] ts[i], us[i]),
    ensures
        sum_terms(args, q, ts, n) == sum_terms(args, flip(q), us, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_turned(args, q, ts, us, (n - 1) as nat);
        assert(term_turned(ts[n - 1], us[n - 1]));
        assert(var_val(args, q, ts[n - 1].1) == var_val(args, flip(q), us[n - 1].1));
    }
}

/// A linear term has the same value at the exchanged point.
proof fn lemma_linear_turned(args: Args, q: Point, a: Linear, b: Linear)
    requires
        q.len() == 2 && linear_turned(a, b),
    ensures
        eval_linear(args, q, a) == eval_linear(args, flip(q), b),
{
    lemma_terms_turned(args, q, a.terms, b.terms, a.terms.len());
    assert(sum_strides(args, q, a.stride_terms, 0) == Some(0int) && sum_strides(
        args,
        flip(q),
        b.stride_terms,
        0,
    ) == Some(0int));
}

/// The first `n` words have the same sum at the exchanged point.
proof fn lemma_words_turned(
    m: Mem,
    args: Args,
    q: Point,
    vs: Seq<(int, Word)>,
    ws: Seq<(int, Word)>,
    n: nat,
)
    requires
        q.len() == 2 && n <= vs.len() && vs.len() == ws.len(),
        forall|i: int| 0 <= i < vs.len() ==> word_turned(#[trigger] vs[i], ws[i]),
    ensures
        sum_words(m, args, q, vs, n) == sum_words(m, args, flip(q), ws, n),
    decreases n,
{
    if n > 0 {
        lemma_words_turned(m, args, q, vs, ws, (n - 1) as nat);
        let (v, w) = (vs[n - 1], ws[n - 1]);
        assert(word_turned(v, w));
        lemma_linear_turned(args, q, v.1.index, w.1.index);
        assert(word_addr(args, q, v.1) == word_addr(args, flip(q), w.1));
        assert(word_value(m, args, q, v.1) == word_value(m, args, flip(q), w.1));
    }
}

/// A term with words has the same value at the exchanged point.
proof fn lemma_affine_turned(m: Mem, args: Args, q: Point, a: Affine, b: Affine)
    requires
        q.len() == 2 && affine_turned(a, b),
    ensures
        eval_affine(m, args, q, a) == eval_affine(m, args, flip(q), b),
{
    lemma_linear_turned(args, q, a.linear, b.linear);
    lemma_words_turned(m, args, q, a.words, b.words, a.words.len());
}

/// A point of the one box, exchanged, is a point of the other.
proof fn lemma_box_turned(args: Args, q: Point, bs: Seq<Linear>, cs: Seq<Linear>)
    requires
        bs.len() == 2 && cs.len() == 2 && linear_turned(bs[0], cs[1]) && linear_turned(
            bs[1],
            cs[0],
        ),
        in_box(args, q, 2, bs),
    ensures
        in_box(args, flip(q), 2, cs),
{
    let p = flip(q);
    lemma_linear_turned(args, q, bs[0], cs[1]);
    lemma_linear_turned(args, q, bs[1], cs[0]);
    assert(eval_linear(args, q, bs[0]) is Some && eval_linear(args, q, bs[1]) is Some);
    assert(p[0] == q[1] && p[1] == q[0]);
    assert forall|k: int|
        #![trigger eval_linear(args, p, cs[k])]
        0 <= k < 2 implies match eval_linear(args, p, cs[k]) {
        Some(b) => 0 <= p[k] < b,
        None => false,
    } by {
        assert(k == 0 || k == 1);
    }
}

/// The guards have the same values at the exchanged point.
proof fn lemma_guards_turned(m: Mem, args: Args, q: Point, gs: Seq<Affine>, hs: Seq<Affine>)
    requires
        q.len() == 2 && gs.len() == hs.len(),
        forall|i: int| 0 <= i < gs.len() ==> affine_turned(#[trigger] gs[i], hs[i]),
    ensures
        guards_defined(m, args, flip(q), hs) ==> guards_defined(m, args, q, gs),
        guards_hold(m, args, q, gs) ==> guards_hold(m, args, flip(q), hs),
{
    let p = flip(q);
    assert forall|i: int| 0 <= i < gs.len() implies eval_affine(m, args, q, #[trigger] gs[i])
        == eval_affine(m, args, p, hs[i]) by {
        lemma_affine_turned(m, args, q, gs[i], hs[i]);
    }
    if guards_defined(m, args, p, hs) {
        assert forall|i: int| 0 <= i < gs.len() implies (#[trigger] eval_affine(
            m,
            args,
            q,
            gs[i],
        )) is Some by {
            assert(eval_affine(m, args, p, hs[i]) is Some);
        }
    }
    if guards_hold(m, args, q, gs) {
        assert forall|i: int|
            #![trigger eval_affine(m, args, p, hs[i])]
            0 <= i < hs.len() implies match eval_affine(m, args, p, hs[i]) {
            Some(g) => g >= 0,
            None => false,
        } by {
            assert(eval_affine(m, args, q, gs[i]) == eval_affine(m, args, p, hs[i]));
        }
    }
}

/// What a fact over the box `x.0`, with the guards `x.1` and the conclusion `x.2`, says of one
/// point.
spec fn at_point(m: Mem, args: Args, q: Point, x: (Seq<Linear>, Seq<Affine>, Affine)) -> bool {
    in_box(args, q, 2, x.0) ==> guards_defined(m, args, q, x.1) && (guards_hold(m, args, q, x.1)
        ==> match eval_affine(m, args, q, x.2) {
        Some(c) => c >= 0,
        None => false,
    })
}

/// `b` is `a` with the two coordinates exchanged, part by part.
spec fn parts_turned(
    a: (Seq<Linear>, Seq<Affine>, Affine),
    b: (Seq<Linear>, Seq<Affine>, Affine),
) -> bool {
    &&& a.0.len() == 2 && b.0.len() == 2 && linear_turned(a.0[0], b.0[1]) && linear_turned(
        a.0[1],
        b.0[0],
    )
    &&& a.1.len() == b.1.len() && forall|i: int|
        0 <= i < a.1.len() ==> affine_turned(#[trigger] a.1[i], b.1[i])
    &&& affine_turned(a.2, b.2)
}

/// At one point: what the exchanged fact says of the exchanged point, the fact says of the point.
proof fn lemma_point_turned(
    m: Mem,
    args: Args,
    q: Point,
    a: (Seq<Linear>, Seq<Affine>, Affine),
    b: (Seq<Linear>, Seq<Affine>, Affine),
)
    requires
        parts_turned(a, b),
        at_point(m, args, flip(q), b),
    ensures
        at_point(m, args, q, a),
{
    if in_box(args, q, 2, a.0) {
        assert(q.len() == 2) by {
            reveal(in_box);
        }
        lemma_box_turned(args, q, a.0, b.0);
        lemma_guards_turned(m, args, q, a.1, b.1);
        lemma_affine_turned(m, args, q, a.2, b.2);
    }
}

/// At every point, so for the whole fact. `who`: the weights, the names and the environment, about
/// which such a fact says nothing.
proof fn lemma_all_turned(
    who: (CodecEnv, Names, Env),
    m: Mem,
    args: Args,
    a: (Seq<Linear>, Seq<Affine>, Affine),
    b: (Seq<Linear>, Seq<Affine>, Affine),
)
    requires
        parts_turned(a, b),
        holds(
            who.0,
            m,
            args,
            who.1,
            MemAssert::AllHold { rank: 2, bounds: b.0, guards: b.1, conclusion: b.2 },
            who.2,
        ),
    ensures
        holds(
            who.0,
            m,
            args,
            who.1,
            MemAssert::AllHold { rank: 2, bounds: a.0, guards: a.1, conclusion: a.2 },
            who.2,
        ),
{
    assert forall|q: Point| #[trigger] in_box(args, q, 2, a.0) implies guards_defined(
        m,
        args,
        q,
        a.1,
    ) && (guards_hold(m, args, q, a.1) ==> match eval_affine(m, args, q, a.2) {
        Some(c) => c >= 0,
        None => false,
    }) by {
        // Stated with the fact's own field names, as `holds` takes the fact apart.
        assert(at_point(m, args, flip(q), b)) by {
            match (MemAssert::AllHold { rank: 2, bounds: b.0, guards: b.1, conclusion: b.2 }) {
                MemAssert::AllHold { rank, bounds, guards, conclusion } => {
                    assert(rank == 2 && bounds == b.0 && guards == b.1 && conclusion == b.2);
                    if in_box(args, flip(q), rank, bounds) {
                        assert(guards_defined(m, args, flip(q), guards));
                    }
                },
                _ => {},
            }
        }
        lemma_point_turned(m, args, q, a, b);
    }
}

/// **A fact holds if its exchanged one does.**
pub(super) proof fn lemma_turned(a: AssertData, b: AssertData, m: Mem, args: Args)
    requires
        fact_turned(a, b),
        fact_in(m, args, b),
    ensures
        fact_in(m, args, a),
{
    hide(holds);
    reveal(fact_turned);
    reveal(fact_in);
    if let AssertData::AllHold { rank: n, bounds: bd, guards: gd, conclusion: x } = a {
        if let AssertData::AllHold { rank: k, bounds: cd, guards: hd, conclusion: y } = b {
            let (pa, pb) = (
                (linears_den(bd@), affines_den(gd@), x.den()),
                (linears_den(cd@), affines_den(hd@), y.den()),
            );
            assert(a.den() == MemAssert::AllHold {
                rank: 2,
                bounds: pa.0,
                guards: pa.1,
                conclusion: pa.2,
            }) by {
                reveal(AssertData::den);
            }
            assert(b.den() == MemAssert::AllHold {
                rank: 2,
                bounds: pb.0,
                guards: pb.1,
                conclusion: pb.2,
            }) by {
                reveal(AssertData::den);
            }
            assert(parts_turned(pa, pb)) by {
                assert(pa.0[0] == bd@[0].den() && pa.0[1] == bd@[1].den() && pb.0[0] == cd@[0].den()
                    && pb.0[1] == cd@[1].den());
                assert forall|i: int| 0 <= i < pa.1.len() implies affine_turned(
                    #[trigger] pa.1[i],
                    pb.1[i],
                ) by {
                    assert(affine_turned(gd@[i].den(), hd@[i].den()));
                }
            }
            assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
                holds(cx, m, args, names, a.den(), env) by {
                assert(holds(cx, m, args, names, b.den(), env));
                lemma_all_turned((cx, names, env), m, args, pa, pb);
            }
        }
    }
}

// ---------------------------------------------------------------- Which facts gain by it
/// Whether the term names coordinate `d`.
fn names_dim(l: &LinearData, d: u64) -> bool {
    let mut i: usize = 0;
    while i < l.terms.len()
        decreases l.terms@.len() - i,
    {
        if let VarData::Dim(x) = &l.terms[i].1 {
            if *x == d {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Whether guard `g` loads a word whose index names coordinate `d`.
fn loads_by(g: &AffineData, d: u64) -> bool {
    let mut j: usize = 0;
    while j < g.words.len()
        decreases g.words@.len() - j,
    {
        if names_dim(&g.words[j].1.index, d) {
            return true;
        }
        j += 1;
    }
    false
}

/// Whether some guard bounds coordinate `d` by words that go by the other one, `by`, alone.
fn bounds_by(gs: &[AffineData], d: u64, by: u64) -> bool {
    let mut i: usize = 0;
    while i < gs.len()
        decreases gs@.len() - i,
    {
        if names_dim(&gs[i].linear, d) && loads_by(&gs[i], by) && !loads_by(&gs[i], d) {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether exchanging the coordinates helps: a guard bounds the first coordinate by words that go
/// by the last one, none bounds the last one so, and no bound names a coordinate. Then the guards
/// narrow the first coordinate and not the last.
fn gains(bs: &[LinearData], gs: &[AffineData]) -> (r: bool)
    ensures
        r ==> bs@.len() == 2,
{
    bs.len() == 2 && bounds_by(gs, 0, 1) && !bounds_by(gs, 1, 0) && !names_dim(&bs[0], 0)
        && !names_dim(&bs[0], 1) && !names_dim(&bs[1], 0) && !names_dim(&bs[1], 1)
}

// ---------------------------------------------------------------- Making it
/// The term with its two coordinates exchanged, or `None` if it names any other coordinate, or the
/// item.
fn exchange_linear_coordinates(l: &LinearData) -> (r: Option<LinearData>)
    ensures
        r matches Some(x) ==> linear_turned(l.den(), x.den()),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut terms: Vec<(i64, VarData)> = Vec::with_capacity(l.terms.len());
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len() && terms@.len() == i,
            forall|k: int|
                0 <= k < i ==> term_turned(
                    (l.terms@[k].0 as int, l.terms@[k].1.den()),
                    (terms@[k].0 as int, (#[trigger] terms@[k]).1.den()),
                ),
        decreases l.terms@.len() - i,
    {
        let v = match &l.terms[i].1 {
            VarData::Dim(d) => if *d == 0 {
                VarData::Dim(1)
            } else if *d == 1 {
                VarData::Dim(0)
            } else {
                return None;
            },
            VarData::Param(p) => VarData::Param(*p),
            _ => return None,
        };
        terms.push((l.terms[i].0, v));
        i += 1;
    }
    let x = LinearData { constant: l.constant, terms, stride_terms: Vec::new() };
    proof {
        assert forall|k: int| 0 <= k < l.den().terms.len() implies term_turned(
            #[trigger] l.den().terms[k],
            x.den().terms[k],
        ) by {
            assert(x.terms@[k] == terms@[k]);
        }
    }
    Some(x)
}

/// The same for a term with words.
fn exchange_affine_coordinates(a: &AffineData) -> (r: Option<AffineData>)
    ensures
        r matches Some(x) ==> affine_turned(a.den(), x.den()),
{
    let linear = exchange_linear_coordinates(&a.linear)?;
    let mut words: Vec<(i64, WordData)> = Vec::with_capacity(a.words.len());
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len() && words@.len() == i,
            forall|k: int|
                0 <= k < i ==> word_turned(
                    (a.words@[k].0 as int, a.words@[k].1.den()),
                    (words@[k].0 as int, (#[trigger] words@[k]).1.den()),
                ),
        decreases a.words@.len() - i,
    {
        let w = &a.words[i].1;
        let index = exchange_linear_coordinates(&w.index)?;
        words.push((a.words[i].0, WordData { buffer: w.buffer, index, kind: w.kind }));
        i += 1;
    }
    let x = AffineData { linear, words };
    proof {
        assert forall|k: int| 0 <= k < a.den().words.len() implies word_turned(
            #[trigger] a.den().words[k],
            x.den().words[k],
        ) by {
            assert(x.words@[k] == words@[k]);
        }
    }
    Some(x)
}

/// **The fact with its two coordinates exchanged, if that saves points to visit**; otherwise
/// `None`.
pub(super) fn exchange_coordinates(fact: &AssertData) -> (r: Option<AssertData>)
    ensures
        r matches Some(x) ==> fact_turned(*fact, x),
{
    let (rank, bounds, guards, conclusion) = match fact {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return None,
    };
    if *rank != 2 || !gains(bounds.as_slice(), guards.as_slice()) {
        return None;
    }
    let (first, last) = (
        exchange_linear_coordinates(&bounds[1])?,
        exchange_linear_coordinates(&bounds[0])?,
    );
    let mut around: Vec<AffineData> = Vec::with_capacity(guards.len());
    let mut i: usize = 0;
    while i < guards.len()
        invariant
            i <= guards@.len() && around@.len() == i,
            forall|k: int|
                0 <= k < i ==> affine_turned(guards@[k].den(), (#[trigger] around@[k]).den()),
        decreases guards@.len() - i,
    {
        around.push(exchange_affine_coordinates(&guards[i])?);
        i += 1;
    }
    let x = AssertData::AllHold {
        rank: 2,
        bounds: vec![first, last],
        guards: around,
        conclusion: exchange_affine_coordinates(conclusion)?,
    };
    proof {
        reveal(fact_turned);
        assert forall|k: int| 0 <= k < guards@.len() implies affine_turned(
            #[trigger] guards@[k].den(),
            around@[k].den(),
        ) by {
            assert(around@[k] == around@[k]);
        }
    }
    Some(x)
}

} // verus!
#[cfg(test)]
mod tests;
