//! **A read may use what the plan has proved of its tables.** A piece carries integer facts
//! (`PieceData::facts`) and says at which of the read's coordinates each is read (`live`). A fact
//! that has no guard, and whose box holds those coordinates at every point of the read, holds at
//! each of them. So its conclusion may stand as one more guard of the read, and the certificate may
//! add it up with the others.
//!
//! So a read that counts its rows by one table is given by a source that counts them by another,
//! where a fact says that the first is no more than the second.
//!
//! The read of a value whose name is an index word (`values_word_coord`) takes its facts from here
//! too. For any other read the facts are asked only where the certificate without them is refused,
//! so a plan that passes without them is asked nothing more.
//!
//! [`collect_facts`] finds the facts and writes their conclusions at the read's coordinates;
//! `lemma_fact_there` says that they hold; `lemma_given_gives` takes the read with the added guards
//! back to the read.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::table_words::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::reach_lin::*;
use crate::reach_reindex::*;
use crate::reach_values::*;
use crate::reindex_words::*;
use crate::reindex_words_x::*;
use crate::values_pieces::*;
use crate::values_word_coord::*;
use crate::words_live::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- A term at other coordinates
/// The coordinates `js` of a point, as a map.
// verus-lint: allow(no-new-open-spec): one term a coordinate; the check compares it whole
pub open spec fn coords(js: Seq<nat>) -> Seq<Linear> {
    Seq::new(
        js.len(),
        |i: int|
            Linear {
                constant: 0,
                terms: seq![(1int, Var::Dim(DimId(js[i])))],
                stride_terms: Seq::empty(),
            },
    )
}

/// The point of the coordinates `js` of `p`.
// verus-lint: allow(no-new-open-spec): one lookup a coordinate
pub open spec fn point_at(p: Point, js: Seq<nat>) -> Point {
    Seq::new(js.len(), |i: int| p[js[i] as int])
}

/// Coordinate `d` of a term becomes coordinate `js[d]`.
// verus-lint: allow(no-new-open-spec): one case of a variable
pub open spec fn var_at(v: Var, js: Seq<nat>) -> Var {
    match v {
        Var::Dim(d) => if d.0 < js.len() {
            Var::Dim(DimId(js[d.0 as int]))
        } else {
            v
        },
        _ => v,
    }
}

/// `var_at` in each term.
// verus-lint: allow(no-new-open-spec): a term with its variables renamed, compared whole
pub open spec fn linear_moved(l: Linear, js: Seq<nat>) -> Linear {
    Linear {
        constant: l.constant,
        terms: Seq::new(l.terms.len(), |i: int| (l.terms[i].0, var_at(l.terms[i].1, js))),
        stride_terms: l.stride_terms,
    }
}

/// The word read at a renamed place.
// verus-lint: allow(no-new-open-spec): a word with its place renamed, compared whole
pub open spec fn word_moved(w: Word, js: Seq<nat>) -> Word {
    Word { buffer: w.buffer, index: linear_moved(w.index, js), kind: w.kind }
}

/// `var_at` in each term, its words' too.
// verus-lint: allow(no-new-open-spec): a term with its variables renamed, compared whole
pub open spec fn affine_moved(a: Affine, js: Seq<nat>) -> Affine {
    Affine {
        linear: linear_moved(a.linear, js),
        words: Seq::new(a.words.len(), |i: int| (a.words[i].0, word_moved(a.words[i].1, js))),
    }
}

/// `js` are coordinates of a point of rank `r`.
#[verifier::opaque]
pub open spec fn coords_below(js: Seq<nat>, r: nat) -> bool {
    forall|i: int| 0 <= i < js.len() ==> #[trigger] js[i] < r
}

/// A renamed term has at `p` the value that the term has at the coordinates `js` of `p`.
proof fn lemma_moved_linear(args: Args, p: Point, l: Linear, js: Seq<nat>, np: nat)
    requires
        vars_in(l, js.len(), np),
        coords_below(js, p.len()),
    ensures
        eval_linear(args, p, linear_moved(l, js)) == eval_linear(args, point_at(p, js), l),
{
    reveal(vars_in);
    lemma_moved_terms(args, p, l, js, np, l.terms.len());
    assert(sum_strides(args, p, l.stride_terms, 0) == Some(0int));
    assert(sum_strides(args, point_at(p, js), l.stride_terms, 0) == Some(0int));
}

/// The first `n` terms of it.
proof fn lemma_moved_terms(args: Args, p: Point, l: Linear, js: Seq<nat>, np: nat, n: nat)
    requires
        vars_in(l, js.len(), np),
        coords_below(js, p.len()),
        n <= l.terms.len(),
    ensures
        sum_terms(args, p, linear_moved(l, js).terms, n) == sum_terms(
            args,
            point_at(p, js),
            l.terms,
            n,
        ),
    decreases n,
{
    reveal(coords_below);
    reveal(vars_in);
    if n > 0 {
        lemma_moved_terms(args, p, l, js, np, (n - 1) as nat);
        let v = l.terms[n - 1].1;
        assert(var_val(args, p, var_at(v, js)) == var_val(args, point_at(p, js), v));
    }
}

/// The first `n` words of a renamed term.
proof fn lemma_moved_words(m: Mem, args: Args, p: Point, a: Affine, js: Seq<nat>, np: nat, n: nat)
    requires
        affine_in(a, js.len(), np),
        coords_below(js, p.len()),
        n <= a.words.len(),
    ensures
        sum_words(m, args, p, affine_moved(a, js).words, n) == sum_words(
            m,
            args,
            point_at(p, js),
            a.words,
            n,
        ),
    decreases n,
{
    if n > 0 {
        lemma_moved_words(m, args, p, a, js, np, (n - 1) as nat);
        reveal(affine_in);
        let w = a.words[n - 1].1;
        lemma_moved_linear(args, p, w.index, js, np);
        assert(word_value(m, args, p, affine_moved(a, js).words[n - 1].1) == word_value(
            m,
            args,
            point_at(p, js),
            w,
        ));
    }
}

/// A renamed term has at `p` the value that the term has at the coordinates `js` of `p`, with its
/// words.
proof fn lemma_moved_affine(m: Mem, args: Args, p: Point, a: Affine, js: Seq<nat>, np: nat)
    requires
        affine_in(a, js.len(), np),
        coords_below(js, p.len()),
    ensures
        eval_affine(m, args, p, affine_moved(a, js)) == eval_affine(m, args, point_at(p, js), a),
{
    lemma_moved_words(m, args, p, a, js, np, a.words.len());
    reveal(affine_in);
    lemma_moved_linear(args, p, a.linear, js, np);
}

/// The map `coords(js)` takes a point to its coordinates `js`.
proof fn lemma_coords_point(args: Args, p: Point, js: Seq<nat>)
    requires
        coords_below(js, p.len()),
    ensures
        sub_at(args, p, coords(js)) == point_at(p, js),
{
    reveal(coords_below);
    reveal(sub_at);
    let q = sub_at(args, p, coords(js));
    assert forall|i: int| 0 <= i < js.len() implies #[trigger] q[i] == p[js[i] as int] by {
        let l = coords(js)[i];
        assert(var_val(args, p, l.terms[0].1) == Some(p[js[i] as int]));
        assert(sum_terms(args, p, l.terms, 0) == Some(0int));
        assert(sum_terms(args, p, l.terms, 1) == Some(0 + 1 * p[js[i] as int]));
        assert(sum_strides(args, p, l.stride_terms, 0) == Some(0int));
    }
    assert(q =~= point_at(p, js));
}

// ---------------------------------------------------------------- The facts
/// A carried fact and the read's coordinates at which it is read.
pub type PlacedFact = (nat, Seq<nat>);

/// Fact `x.0` has no guard, reads its own coordinates and known parameters alone, and `x.1` are as
/// many coordinates of a point of rank `r`.
#[verifier::opaque]
pub open spec fn place_fits(fs: Seq<MemAssert>, x: PlacedFact, r: nat, np: nat) -> bool {
    &&& x.0 < fs.len() && bare_conclusion(fs[x.0 as int]) is Some
    &&& fact_box(fs[x.0 as int]).0 == x.1.len() && coords_below(x.1, r)
    &&& affine_in(bare_conclusion(fs[x.0 as int])->Some_0, x.1.len(), np)
}

/// The fact's conclusion at those coordinates.
// verus-lint: allow(no-new-open-spec): one term, which the certificate adds up
pub open spec fn said_at(fs: Seq<MemAssert>, x: PlacedFact) -> Affine {
    affine_moved(bare_conclusion(fs[x.0 as int])->Some_0, x.1)
}

/// **A fact that holds says the same at the read's coordinates**, at a point whose coordinates lie
/// in its box.
pub proof fn lemma_fact_there(
    m: Mem,
    args: Args,
    v: View,
    fs: Seq<MemAssert>,
    x: PlacedFact,
    np: nat,
    p: Point,
)
    requires
        facts_hold(m, args, fs),
        place_fits(fs, x, v.rank, np),
        entry_box(args, v, fs, (x.0, coords(x.1))),
        in_box(args, p, v.rank, v.bounds),
    ensures
        eval_affine(m, args, p, said_at(fs, x)) matches Some(y) && y >= 0,
{
    reveal(place_fits);
    let a = fs[x.0 as int];
    let q = point_at(p, x.1);
    assert(p.len() == v.rank);
    lemma_coords_point(args, p, x.1);
    assert(in_box(args, q, fact_box(a).0, fact_box(a).1)) by {
        reveal(entry_box);
    }
    assert(int_fact_holds(m, args, a)) by {
        reveal(facts_hold);
    }
    if let MemAssert::AllHold { rank, bounds, guards, conclusion } = a {
        assert(in_box(args, q, rank, bounds) && guards_hold(m, args, q, guards));
        lemma_moved_affine(m, args, p, conclusion, x.1, np);
    }
}

/// The view with the conclusions of the facts `xs` as further guards.
// verus-lint: allow(no-new-open-spec): a view with more guards, compared whole
pub open spec fn view_given(v: View, fs: Seq<MemAssert>, xs: Seq<PlacedFact>) -> View {
    View { guards: v.guards + Seq::new(xs.len(), |i: int| said_at(fs, xs[i])), ..v }
}

/// Each of the facts fits the read, and its box holds its coordinates at every point of the read.
#[verifier::opaque]
pub open spec fn places_given(
    args: Args,
    v: View,
    fs: Seq<MemAssert>,
    xs: Seq<PlacedFact>,
    np: nat,
) -> bool {
    forall|i: int|
        0 <= i < xs.len() ==> place_fits(fs, #[trigger] xs[i], v.rank, np) && entry_box(
            args,
            v,
            fs,
            (xs[i].0, coords(xs[i].1)),
        )
}

/// A point of the read is one of the read with the added guards.
proof fn lemma_point_given(
    m: Mem,
    args: Args,
    v: View,
    fs: Seq<MemAssert>,
    xs: Seq<PlacedFact>,
    np: nat,
    p: Point,
)
    requires
        facts_hold(m, args, fs) && places_given(args, v, fs, xs, np),
        in_box(args, p, v.rank, v.bounds),
        guards_defined(m, args, p, view_given(v, fs, xs).guards),
    ensures
        guards_defined(m, args, p, v.guards),
        guards_hold(m, args, p, v.guards) ==> guards_hold(m, args, p, view_given(v, fs, xs).guards),
{
    let gs = view_given(v, fs, xs).guards;
    let n = v.guards.len() as int;
    assert forall|i: int| 0 <= i < n implies #[trigger] v.guards[i] == gs[i] by {}
    if guards_hold(m, args, p, v.guards) {
        assert forall|i: int| 0 <= i < gs.len() implies (eval_affine(
            m,
            args,
            p,
            #[trigger] gs[i],
        ) matches Some(y) && y >= 0) by {
            if i < n {
                assert(gs[i] == v.guards[i]);
            } else {
                let x = xs[i - n];
                assert(gs[i] == said_at(fs, x));
                assert(place_fits(fs, x, v.rank, np) && entry_box(args, v, fs, (x.0, coords(x.1))))
                    by {
                    reveal(places_given);
                }
                lemma_fact_there(m, args, v, fs, x, np, p);
            }
        }
    }
}

/// **What gives the read with the added guards gives the read**, where the carried facts hold.
pub proof fn lemma_given_gives(
    args: Args,
    a: (View, TargetName),
    xs: Seq<PlacedFact>,
    np: nat,
    b: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
)
    requires
        places_given(args, a.0, facts_of(F), xs, np),
        all_live(F, c),
        trans_ok(
            args,
            b,
            MemAssert::Stores { view: view_given(a.0, facts_of(F), xs), target: a.1 },
            F,
            c,
        ),
    ensures
        trans_ok(args, b, MemAssert::Stores { view: a.0, target: a.1 }, F, c),
{
    reveal(trans_ok);
    let fs = facts_of(F);
    let v2 = view_given(a.0, fs, xs);
    let read = MemAssert::Stores { view: a.0, target: a.1 };
    let more = MemAssert::Stores { view: v2, target: a.1 };
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, read, env) || (holds(cx, m, args, names, b, env) && facts_live(
            F,
            c,
            m,
            args,
        ) ==> holds(cx, m, args, names, read, env)) by {
        if holds(cx, m, args, names, b, env) && facts_live(F, c, m, args) {
            assert(holds(cx, m, args, names, more, env));
            assert(facts_hold(m, args, fs)) by {
                reveal(facts_hold);
                reveal(facts_live);
                reveal(all_live);
                assert forall|k: int| 0 <= k < fs.len() implies #[trigger] int_fact_holds(
                    m,
                    args,
                    fs[k],
                ) by {
                    assert(fact_live_at(F[k].1, c));
                    assert(fs[k] == F[k].0);
                }
            }
            assert forall|p: Point| #[trigger]
                in_box(args, p, a.0.rank, a.0.bounds) implies guards_defined(m, args, p, a.0.guards)
                && (guards_hold(m, args, p, a.0.guards) ==> stores_at(
                cx,
                m,
                args,
                names,
                a.0,
                a.1,
                env,
                p,
            )) by {
                assert(in_box(args, p, v2.rank, v2.bounds));
                lemma_holds_at_point((cx, m, names, env), args, v2, a.1, p);
                lemma_point_given(m, args, a.0, fs, xs, np, p);
                assert(view_scalar(cx, m, args, a.0, p) == view_scalar(cx, m, args, v2, p));
            }
        }
    }
}

// ---------------------------------------------------------------- Computed
/// The coordinates that the map takes, if each of its terms is one coordinate.
fn find_coords(sig: &Vec<LinearData>) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(js) ==> js@.len() == sig@.len() && sig_den(sig@) == coords(nats_of(js@)),
{
    let mut js: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < sig.len()
        invariant
            i <= sig@.len() && js@.len() == i,
            forall|k: int|
                0 <= k < i ==> (#[trigger] sig@[k]).den() == (Linear {
                    constant: 0,
                    terms: seq![(1int, Var::Dim(DimId(js@[k] as nat)))],
                    stride_terms: Seq::empty(),
                }),
        decreases sig@.len() - i,
    {
        let l = &sig[i];
        if l.constant != 0 || l.stride_terms.len() != 0 || l.terms.len() != 1 || l.terms[0].0 != 1 {
            return None;
        }
        let VarData::Dim(x) = &l.terms[0].1 else {
            return None;
        };
        proof {
            assert(l.den().terms =~= seq![(1int, Var::Dim(DimId(*x as nat)))]);
            assert(l.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
        }
        js.push(*x);
        i += 1;
    }
    proof {
        reveal(sig_den);
        assert(sig_den(sig@) =~= coords(nats_of(js@)));
    }
    Some(js)
}

/// `js` are the first coordinates, in order.
fn are_first(js: &Vec<u64>) -> (r: bool)
    ensures
        r ==> coords_below(nats_of(js@), js@.len()),
{
    proof {
        reveal(coords_below);
    }
    let mut i: usize = 0;
    while i < js.len()
        invariant
            i <= js@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] js@[k] == k,
        decreases js@.len() - i,
    {
        if js[i] != i as u64 {
            return false;
        }
        i += 1;
    }
    true
}

/// The coordinates that the map takes, if it takes nothing else, and with `first` only if they are
/// the first ones, in order.
fn find_place(sig: &Vec<LinearData>, first: bool) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(js) ==> js@.len() == sig@.len() && sig_den(sig@) == coords(nats_of(js@)) && (
        first ==> coords_below(nats_of(js@), js@.len())),
{
    let js = find_coords(sig)?;
    if first && !are_first(&js) {
        return None;
    }
    Some(js)
}

/// The coordinates as numbers of the statements.
// verus-lint: allow(no-new-open-spec): one cast an entry
pub open spec fn nats_of(js: Seq<u64>) -> Seq<nat> {
    Seq::new(js.len(), |i: int| js[i] as nat)
}

/// `linear_moved`.
fn build_moved_linear(l: &LinearData, js: &Vec<u64>) -> (r: LinearData)
    ensures
        r.den() == linear_moved(l.den(), nats_of(js@)),
{
    let mut r = copy_linear(l);
    let ghost d = l.den();
    let ghost n = nats_of(js@);
    let mut i: usize = 0;
    while i < r.terms.len()
        invariant
            i <= r.terms@.len() == d.terms.len(),
            d == l.den() && n == nats_of(js@),
            r.den().constant == d.constant && r.den().stride_terms == d.stride_terms,
            forall|k: int|
                0 <= k < r.terms@.len() ==> (#[trigger] r.terms@[k]).0 as int == d.terms[k].0
                    && r.terms@[k].1.den() == if k < i {
                    var_at(d.terms[k].1, n)
                } else {
                    d.terms[k].1
                },
        decreases r.terms@.len() - i,
    {
        if let VarData::Dim(x) = &r.terms[i].1 {
            if *x < js.len() as u64 {
                let t = (r.terms[i].0, VarData::Dim(js[*x as usize]));
                r.terms.set(i, t);
            }
        }
        i += 1;
    }
    proof {
        assert(r.den().terms =~= linear_moved(d, n).terms);
    }
    r
}

/// `affine_moved`.
fn build_moved(a: &AffineData, js: &Vec<u64>) -> (r: AffineData)
    ensures
        r.den() == affine_moved(a.den(), nats_of(js@)),
{
    let ghost n = nats_of(js@);
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len() && words@.len() == i && n == nats_of(js@),
            forall|k: int|
                0 <= k < i ==> {
                    let (w, o) = (#[trigger] words@[k], a.words@[k]);
                    w.0 == o.0 && w.1.den() == word_moved(o.1.den(), n)
                },
        decreases a.words@.len() - i,
    {
        let (k, w) = (&a.words[i].0, &a.words[i].1);
        let moved = WordData {
            buffer: w.buffer,
            index: build_moved_linear(&w.index, js),
            kind: w.kind,
        };
        words.push((*k, moved));
        i += 1;
    }
    let r = AffineData { linear: build_moved_linear(&a.linear, js), words };
    proof {
        assert(r.den().words =~= affine_moved(a.den(), n).words);
    }
    r
}

/// The facts that a read is given: their conclusions at the read's coordinates, and (ghost) the
/// facts with their places.
pub struct GivenFacts {
    /// The conclusions.
    pub gs: Vec<AffineData>,
    /// The facts.
    pub xs: Ghost<Seq<PlacedFact>>,
}

/// What collected facts give for the view `v`: `gs` are the conclusions of `xs`, each fits the
/// view, and each is given (`places_given`) for all arguments of the frame.
#[verifier::opaque]
pub open spec fn collected_for(
    v: View,
    fs: Seq<MemAssert>,
    x: GivenFacts,
    np: nat,
    f: ArgFrame,
) -> bool {
    &&& x.gs@.len() == x.xs@.len()
    &&& forall|i: int| 0 <= i < x.gs@.len() ==> (#[trigger] x.gs@[i]).den() == said_at(fs, x.xs@[i])
    &&& forall|i: int| 0 <= i < x.xs@.len() ==> place_fits(fs, #[trigger] x.xs@[i], v.rank, np)
    &&& forall|args: Args| #[trigger] args_frame(args, f) ==> places_given(args, v, fs, x.xs@, np)
}

/// The carried facts without a guard that the entries `live` read at coordinates of the read `v`,
/// in their order. An entry of another kind adds none. `None`: an entry names no fact, or one of
/// this kind reads a coordinate or a parameter that it does not have, or its box is not shown to
/// hold the coordinates at every point of `v`. With `first`, only a fact at the read's first
/// coordinates is of this kind, and one that has more than `first` of them is refused.
pub fn collect_facts(
    v: &ViewData,
    live: &Vec<FactInstanceData>,
    facts: &Vec<AssertData>,
    f: &FrameData,
    first: Option<u64>,
) -> (o: Option<GivenFacts>)
    ensures
        o matches Some(x) ==> collected_for(
            v.den(),
            asserts_den(facts@),
            x,
            f.params@.len() as nat,
            f.den(),
        ) && (first matches Some(n) ==> forall|i: int|
            0 <= i < x.xs@.len() ==> coords_below((#[trigger] x.xs@[i]).1, n as nat)),
{
    let np = f.params.len() as u64;
    let ghost fs = asserts_den(facts@);
    let mut x = GivenFacts { gs: Vec::new(), xs: Ghost(Seq::empty()) };
    proof {
        reveal(collected_for);
        reveal(places_given);
    }
    let mut e: usize = 0;
    while e < live.len()
        invariant
            e <= live@.len() && np == f.params@.len() && fs == asserts_den(facts@),
            collected_for(v.den(), fs, x, np as nat, f.den()),
            first matches Some(n) ==> forall|i: int|
                0 <= i < x.xs@.len() ==> coords_below((#[trigger] x.xs@[i]).1, n as nat),
        decreases live@.len() - e,
    {
        let lv = &live[e];
        if lv.fact >= facts.len() as u64 {
            return None;
        }
        let fi = lv.fact as usize;
        if let AssertData::AllHold { rank, guards, conclusion, .. } = &facts[fi] {
            if guards.len() == 0 {
                if let Some(js) = find_place(&lv.map.sig, first.is_some()) {
                    if let Some(n) = first {
                        if js.len() as u64 > n {
                            return None;
                        }
                    }
                    if !check_entry(v, facts, lv, f) || !check_affine_in(conclusion, *rank, np) {
                        return None;
                    }
                    let g = build_moved(conclusion, &js);
                    let ghost x0 = x;
                    x.gs.push(g);
                    x.xs = Ghost(x.xs@.push((fi as nat, nats_of(js@))));
                    proof {
                        lemma_coords_below(lv.map.sig@, js@, v.rank as nat, np as nat);
                        assert(v.den().rank == v.rank) by {
                            reveal(ViewData::den);
                        }
                        if first is Some {
                            lemma_below_more(nats_of(js@), js@.len(), first->Some_0 as nat);
                        }
                        lemma_collect_one(
                            (v.den(), fs),
                            (x0, x),
                            np as nat,
                            f.den(),
                            (g, facts@[fi as int]),
                        );
                    }
                }
            }
        }
        e += 1;
    }
    Some(x)
}

/// Coordinates below `r` are below what is no less.
proof fn lemma_below_more(js: Seq<nat>, r: nat, s: nat)
    requires
        coords_below(js, r) && r <= s,
    ensures
        coords_below(js, s),
{
    reveal(coords_below);
}

/// Coordinates that a checked map takes are coordinates of the read.
proof fn lemma_coords_below(sig: Seq<LinearData>, js: Seq<u64>, r: nat, np: nat)
    requires
        js.len() == sig.len() && sig_den(sig) == coords(nats_of(js)),
        forall|k: int| 0 <= k < sig.len() ==> vars_in((#[trigger] sig[k]).den(), r, np),
    ensures
        coords_below(nats_of(js), r),
{
    reveal(coords_below);
    reveal(sig_den);
    reveal(vars_in);
    assert forall|i: int| 0 <= i < nats_of(js).len() implies #[trigger] nats_of(js)[i] < r by {
        let l = sig[i].den();
        assert(sig_den(sig)[i] == l && l == coords(nats_of(js))[i]);
        assert(l.terms[0].1 == Var::Dim(DimId(js[i] as nat)));
    }
}

/// One more collected fact.
proof fn lemma_collect_one(
    on: (View, Seq<MemAssert>),
    xs: (GivenFacts, GivenFacts),
    np: nat,
    f: ArgFrame,
    g: (AffineData, AssertData),
)
    requires
        collected_for(on.0, on.1, xs.0, np, f),
        xs.0.xs@.is_prefix_of(xs.1.xs@) && xs.1.xs@.len() == xs.0.xs@.len() + 1,
        xs.1.gs@ == xs.0.gs@.push(g.0),
        xs.1.xs@.last().0 < on.1.len() && on.1[xs.1.xs@.last().0 as int] == g.1.den(),
        g.1 matches AssertData::AllHold { rank, guards, conclusion, .. } && guards@.len() == 0
            && affine_in(conclusion.den(), rank as nat, np) && g.0.den() == affine_moved(
            conclusion.den(),
            xs.1.xs@.last().1,
        ),
        xs.1.xs@.last().1.len() == fact_box(g.1.den()).0 && coords_below(
            xs.1.xs@.last().1,
            on.0.rank,
        ),
        forall|args: Args| #[trigger]
            args_frame(args, f) ==> entry_box(
                args,
                on.0,
                on.1,
                (xs.1.xs@.last().0, coords(xs.1.xs@.last().1)),
            ),
    ensures
        collected_for(on.0, on.1, xs.1, np, f),
{
    reveal(collected_for);
    reveal(places_given);
    let (a, b, x) = (xs.0.xs@, xs.1.xs@, xs.1.xs@.last());
    assert(place_fits(on.1, x, on.0.rank, np)) by {
        reveal(place_fits);
        reveal(AssertData::den);
    }
    assert(g.0.den() == said_at(on.1, x)) by {
        reveal(AssertData::den);
    }
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] b[i] == if i < a.len() {
        a[i]
    } else {
        x
    } by {}
    assert forall|i: int| 0 <= i < xs.1.gs@.len() implies (#[trigger] xs.1.gs@[i]).den() == said_at(
        on.1,
        b[i],
    ) by {
        if i < a.len() {
            assert(xs.1.gs@[i] == xs.0.gs@[i]);
        }
    }
}

/// `view_given` of collected facts.
fn build_view_given(va: &ViewData, x: GivenFacts, fs: Ghost<Seq<MemAssert>>) -> (r: ViewData)
    requires
        x.gs@.len() == x.xs@.len(),
        forall|i: int|
            0 <= i < x.gs@.len() ==> (#[trigger] x.gs@[i]).den() == said_at(fs@, x.xs@[i]),
    ensures
        r.den() == view_given(va.den(), fs@, x.xs@),
{
    let ghost v2 = view_given(va.den(), fs@, x.xs@);
    let mut gs = x.gs;
    let ghost gs0 = gs@;
    let mut view = slice_view(va, None);
    let ghost v1 = view;
    view.guards.append(&mut gs);
    proof {
        reveal(ViewData::den);
        let n = v1.guards@.len() as int;
        assert(v1.den() == va.den() && va.den().guards.len() == n);
        assert forall|i: int| 0 <= i < view.guards@.len() implies #[trigger] view.guards@[i].den()
            == v2.guards[i] by {
            if i < n {
                assert(v1.den().guards[i] == v1.guards@[i].den());
            } else {
                assert(view.guards@[i] == gs0[i - n]);
            }
        }
        assert(view.den().guards =~= v2.guards);
    }
    view
}

/// What the certificate of the read with the added guards gives, at the arguments `args`.
proof fn lemma_given_words(
    args: Args,
    a: (View, TargetName),
    xs: Seq<PlacedFact>,
    np: nat,
    w: WordReindex,
    fs: Seq<(MemAssert, IntFactSource)>,
    c: int,
)
    requires
        words_wf(w) && w.facts == facts_of(fs) && all_live(fs, c),
        w.slice_view == view_given(a.0, facts_of(fs), xs) && w.slice_target == a.1,
        params_known(args, w.param_count) && atoms_bounded(args, w) && reindex_ok(
            args,
            MemAssert::Stores { view: w.primed_slice(), target: w.primed_slice_target() },
            MemAssert::Stores { view: w.primed_source(), target: w.primed_source_target() },
            w.primed_substitution(),
        ),
        guards_live_from(args, w.slice_view, facts_of(fs)),
        places_given(args, a.0, facts_of(fs), xs, np),
    ensures
        trans_ok(
            args,
            MemAssert::Stores { view: w.source_view, target: w.source_target },
            MemAssert::Stores { view: a.0, target: a.1 },
            fs,
            c,
        ),
{
    reveal(all_live);
    assert(w.facts.len() == fs.len());
    assert forall|k: int| 0 <= k < fs.len() implies w.facts[k] == fs[k].0
        && #[trigger] fact_live_at(fs[k].1, c) by {}
    lemma_guards_live(args, w.slice_view, fs, c);
    lemma_words_trans(args, w, fs, c);
    lemma_given_gives(
        args,
        a,
        xs,
        np,
        MemAssert::Stores { view: w.source_view, target: w.source_target },
        fs,
        c,
    );
}

/// **The read from its source with the facts that its piece is given**: the read with their
/// conclusions as further guards is the source under the piece's substitution
/// (`check_words_reindex`), and its guards have values where the facts hold (`check_guards_live`).
pub fn check_given_facts(
    q: &LiftAsk<'_>,
    fs: Ghost<Seq<(MemAssert, IntFactSource)>>,
    c: Ghost<int>,
) -> (r: bool)
    requires
        asserts_den(q.facts@) == facts_of(fs@),
        all_live(fs@, c@),
    ensures
        r ==> forall|args: Args| #[trigger]
            args_frame(args, q.frame.den()) ==> trans_ok(
                args,
                stores_den(*q.source.0, *q.source.1),
                stores_den(*q.read.0, *q.read.1),
                fs@,
                c@,
            ),
{
    hide(reindex_ok);
    hide(view_given);
    let (va, ta) = q.read;
    let Some(x) = collect_facts(va, &q.piece.live, q.facts, q.frame, None) else {
        return false;
    };
    if x.gs.len() == 0 {
        return false;
    }
    let ghost (fd, xs) = (facts_of(fs@), x.xs@);
    let ghost np = q.frame.params@.len() as nat;
    proof {
        assert(forall|args: Args| #[trigger]
            args_frame(args, q.frame.den()) ==> places_given(args, va.den(), fd, xs, np)) by {
            reveal(collected_for);
        }
        reveal(collected_for);
    }
    let view = build_view_given(va, x, Ghost(fd));
    let Ok(w) = check_words_reindex(
        &view,
        ta,
        q.source.0,
        q.source.1,
        &q.piece.reindex,
        q.frame,
        (q.facts, &q.piece.alias),
    ) else {
        return false;
    };
    if !check_guards_live(&view, q.facts, &q.piece.live, q.frame) {
        return false;
    }
    proof {
        reveal(stores_den);
        assert forall|args: Args| #[trigger] args_frame(args, q.frame.den()) implies trans_ok(
            args,
            stores_den(*q.source.0, *q.source.1),
            stores_den(*q.read.0, *q.read.1),
            fs@,
            c@,
        ) by {
            lemma_given_words(args, (va.den(), ta.den()), xs, np, w@, fs@, c@);
        }
    }
    true
}

} // verus!
