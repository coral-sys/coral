//! **A read whose source is found through a word of the read's name.** The exit fact of a carried
//! state names request `r`'s state by its last row: `(-2, starts[r + 1] - 1)`, at `(r, 0, e)`. The
//! kernel stored it row by row: `(-2, t)`, at `(t, 0, e, r)`. So the source's coordinate `t` is a
//! word of the read, less 1, and the source reads words too.
//!
//! The check **lifts** the read (`Lift`): the name's word becomes one more coordinate `D(R)`, and
//! two guards say that the coordinate is the word's value. Each carried fact that the piece lists
//! (`FactInstanceData`) at the read's own first coordinates becomes a guard (`given_facts`). The
//! lifted read's name has no word left, and a substitution may name `D(R)`: the reindex through
//! words (`reindex_words_x::check_words_reindex`) then gives the lifted read from the source, with
//! the source's box and guards added up from the lifted read's guards by the hint's multipliers.
//!
//! `lemma_lifted_gives` takes the lifted read back to the read. At the read's memory and a point of
//! the read there is one point of the lifted read above it, the one whose last coordinate is the
//! word's value: a word's value lies in the range of its kind, the two guards are 0 there, and the
//! other guards are facts that hold. Nothing but the name's index reads the last coordinate, and
//! the index has the same value at both.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::table_words::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::given_facts::*;
use crate::reach_lin::*;
use crate::reach_reindex::*;
use crate::reach_values::*;
use crate::reindex_alias_x::box_view;
use crate::reindex_words::*;
use crate::reindex_words_x::*;
use crate::values_pieces::*;
use crate::words_live::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The lifted read
/// Refused: the piece's substitution names the coordinate after the read's last, and the read
/// cannot be lifted.
pub const CAUSE_LIFT_FORM: &'static str =
    "a piece names the word of the read's name as a coordinate, and the name's index is not one word (u8, u32 or i32) once plus a term, or a fact listed at the read's own coordinates does not hold over its box";

/// The conclusion of an `AllHold` fact without guards.
// verus-lint: allow(no-new-open-spec): one field of a fact; the lift reads it for each guard it adds
pub open spec fn bare_conclusion(a: MemAssert) -> Option<Affine> {
    match a {
        MemAssert::AllHold { guards, conclusion, .. } => if guards.len() == 0 {
            Some(conclusion)
        } else {
            None
        },
        _ => None,
    }
}

/// Coordinate `r` is at least the word's shifted value.
// verus-lint: allow(no-new-open-spec): one guard of the lifted read; the check builds it whole
pub open spec fn coord_from(w: Word, r: nat) -> Affine {
    Affine {
        linear: Linear {
            constant: -kind_shift(w.kind),
            terms: seq![(1int, Var::Dim(DimId(r)))],
            stride_terms: Seq::empty(),
        },
        words: seq![(-1int, w)],
    }
}

/// Coordinate `r` is at most the word's shifted value.
// verus-lint: allow(no-new-open-spec): one guard of the lifted read; the check builds it whole
pub open spec fn coord_to(w: Word, r: nat) -> Affine {
    Affine {
        linear: Linear {
            constant: kind_shift(w.kind),
            terms: seq![(-1int, Var::Dim(DimId(r)))],
            stride_terms: Seq::empty(),
        },
        words: seq![(1int, w)],
    }
}

/// The term `l + w`, with coordinate `r` in the place of the word's shifted value.
// verus-lint: allow(no-new-open-spec): the lifted read's index; the check builds it whole
pub open spec fn index_at(l: Linear, w: Word, r: nat) -> Affine {
    Affine {
        linear: Linear {
            constant: l.constant - kind_shift(w.kind),
            terms: l.terms.push((1int, Var::Dim(DimId(r)))),
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// A read lifted by the word of its name: the read, the carried facts, and what the lift makes of
/// them.
pub struct Lift {
    /// The read's view.
    pub va: View,
    /// The read's target.
    pub ta: TargetName,
    /// The carried facts.
    pub fs: Seq<MemAssert>,
    /// The parameter count.
    pub np: nat,
    /// The lifted read's view.
    pub view: View,
    /// The lifted read's target.
    pub target: TargetName,
    /// The word that became the last coordinate.
    pub w: Word,
    /// The carried facts that became guards, in order, each with its place.
    pub gs: Seq<PlacedFact>,
}

/// Every word and the linear part of `a` read coordinates below `nd` and known parameters.
#[verifier::opaque]
pub open spec fn affine_in(a: Affine, nd: nat, np: nat) -> bool {
    vars_in(a.linear, nd, np) && forall|k: int|
        0 <= k < a.words.len() ==> vars_in((#[trigger] a.words[k]).1.index, nd, np)
}

/// The lifted read's guards: the read's, the coordinate's two, then the facts' conclusions.
// verus-lint: allow(no-new-open-spec): the lifted read's guards; the point lemma reads each part
pub open spec fn lift_guards(l: Lift) -> Seq<Affine> {
    l.va.guards + seq![coord_from(l.w, l.va.rank), coord_to(l.w, l.va.rank)] + Seq::new(
        l.gs.len(),
        |i: int| said_at(l.fs, l.gs[i]),
    )
}

/// **The lifted read is the read with its name's word as one more coordinate**, and the read's
/// terms name its own coordinates and known parameters.
#[verifier::opaque]
pub open spec fn lift_wf(l: Lift) -> bool {
    let (va, ta) = (l.va, l.ta);
    let (r, np) = (va.rank, l.np);
    &&& va.bounds.len() == r
    &&& forall|k: int| 0 <= k < r ==> vars_in(#[trigger] va.bounds[k], r, np)
    &&& forall|i: int| 0 <= i < va.guards.len() ==> affine_in(#[trigger] va.guards[i], r, np)
    &&& forall|i: int| 0 <= i < va.cells.len() ==> affine_in((#[trigger] va.cells[i]).offset, r, np)
    &&& vars_in(va.lane, r, np)
    &&& affine_in(ta.group, r, np) && affine_in(ta.element, r, np) && affine_in(ta.index, r, np)
    &&& ta.index.words == seq![(1int, l.w)] && kind_ok(l.w.kind)
    &&& forall|i: int| 0 <= i < l.gs.len() ==> place_fits(l.fs, #[trigger] l.gs[i], r, np)
    &&& l.view.rank == r + 1
    &&& l.view.bounds == va.bounds.push(
        Linear { constant: kind_span(l.w.kind), terms: Seq::empty(), stride_terms: Seq::empty() },
    )
    &&& l.view.guards == lift_guards(l)
    &&& l.view.cells == va.cells && l.view.lane == va.lane && l.view.codec == va.codec
    &&& l.target.node == ta.node && l.target.group == ta.group && l.target.element == ta.element
    &&& l.target.index == index_at(ta.index.linear, l.w, r)
}

/// Over the lifted read's box, the place of each fact that became a guard lies in the fact's box.
#[verifier::opaque]
pub open spec fn lift_boxes(args: Args, l: Lift) -> bool {
    forall|i: int|
        0 <= i < l.gs.len() ==> entry_box(
            args,
            l.view,
            l.fs,
            ((#[trigger] l.gs[i]).0, coords(l.gs[i].1)),
        )
}

// ---------------------------------------------------------------- Terms at two points
/// Words over coordinates below `nd` have one sum at two points that agree below `nd`.
proof fn lemma_words_agree(
    m: Mem,
    args: Args,
    ps: (Point, Point),
    a: Affine,
    ns: (nat, nat),
    n: nat,
)
    requires
        params_known(args, ns.1),
        affine_in(a, ns.0, ns.1),
        n <= a.words.len(),
        ns.0 <= ps.0.len(),
        ns.0 <= ps.1.len(),
        forall|k: int| 0 <= k < ns.0 ==> ps.0[k] == ps.1[k],
    ensures
        sum_words(m, args, ps.0, a.words, n) == sum_words(m, args, ps.1, a.words, n),
    decreases n,
{
    if n > 0 {
        lemma_words_agree(m, args, ps, a, ns, (n - 1) as nat);
        reveal(affine_in);
        let w = a.words[n - 1].1;
        lemma_linear_value_agrees(args, ps.0, ps.1, w.index, ns.0, ns.1);
        lemma_word_at(m, args, ps.0, ps.1, w, w);
    }
}

/// A term over coordinates below `nd` has one value at two points that agree below `nd`.
proof fn lemma_affine_agree(m: Mem, args: Args, ps: (Point, Point), a: Affine, ns: (nat, nat))
    requires
        params_known(args, ns.1),
        affine_in(a, ns.0, ns.1),
        ns.0 <= ps.0.len(),
        ns.0 <= ps.1.len(),
        forall|k: int| 0 <= k < ns.0 ==> ps.0[k] == ps.1[k],
    ensures
        eval_affine(m, args, ps.0, a) == eval_affine(m, args, ps.1, a),
{
    lemma_words_agree(m, args, ps, a, ns, a.words.len());
    reveal(affine_in);
    lemma_linear_value_agrees(args, ps.0, ps.1, a.linear, ns.0, ns.1);
}

/// The term `c + k * D(i)` has its value.
proof fn lemma_one_dim(args: Args, p: Point, c: int, k: int, i: nat)
    requires
        i < p.len(),
    ensures
        eval_linear(
            args,
            p,
            Linear {
                constant: c,
                terms: seq![(k, Var::Dim(DimId(i)))],
                stride_terms: Seq::empty(),
            },
        ) == Some(c + k * p[i as int]),
{
    let l = Linear {
        constant: c,
        terms: seq![(k, Var::Dim(DimId(i)))],
        stride_terms: Seq::<(DimId, ParamId)>::empty(),
    };
    assert(var_val(args, p, Var::Dim(DimId(i))) == Some(p[i as int]));
    assert(sum_terms(args, p, l.terms, 0) == Some(0int));
    assert(sum_terms(args, p, l.terms, 1) == Some(0 + k * p[i as int]));
    assert(sum_strides(args, p, l.stride_terms, 0) == Some(0int));
}

/// One word times `k` sums to `k` times its value.
proof fn lemma_one_word(m: Mem, args: Args, p: Point, k: int, w: Word)
    ensures
        sum_words(m, args, p, seq![(k, w)], 1) == (match word_value(m, args, p, w) {
            Some(v) => Some(k * v),
            None => None,
        }),
{
    let ws = seq![(k, w)];
    assert(sum_words(m, args, p, ws, 0) == Some(0int));
    assert(ws[0] == (k, w));
    reveal_with_fuel(sum_words, 2);
}

/// The two guards of the last coordinate: where the word has a value, one is the coordinate less
/// the word's shifted value and the other its opposite; where it has none, the first guard has none
/// either.
proof fn lemma_coord_guards(m: Mem, args: Args, p: Point, w: Word, r: nat)
    requires
        p.len() == r + 1,
    ensures
        match word_value(m, args, p, w) {
            Some(v) => {
                &&& eval_affine(m, args, p, coord_from(w, r)) == Some(
                    p[r as int] - kind_shift(w.kind) - v,
                )
                &&& eval_affine(m, args, p, coord_to(w, r)) == Some(
                    v + kind_shift(w.kind) - p[r as int],
                )
            },
            None => eval_affine(m, args, p, coord_from(w, r)) is None,
        },
{
    lemma_one_dim(args, p, -kind_shift(w.kind), 1, r);
    lemma_one_dim(args, p, kind_shift(w.kind), -1, r);
    lemma_one_word(m, args, p, -1, w);
    lemma_one_word(m, args, p, 1, w);
}

/// The name's index at the read's point is the lifted index above it, where the last coordinate is
/// the word's shifted value.
proof fn lemma_index_at(m: Mem, args: Args, p: Point, a: Affine, w: Word, np: nat)
    requires
        params_known(args, np),
        affine_in(a, p.len(), np),
        a.words == seq![(1int, w)],
        word_value(m, args, p, w) is Some,
    ensures
        eval_affine(
            m,
            args,
            p.push(word_value(m, args, p, w)->Some_0 + kind_shift(w.kind)),
            index_at(a.linear, w, p.len()),
        ) == eval_affine(m, args, p, a),
{
    reveal(affine_in);
    let r = p.len();
    let v = word_value(m, args, p, w)->Some_0;
    let q = p.push(v + kind_shift(w.kind));
    let b = index_at(a.linear, w, r);
    lemma_vars_eval(args, p, a.linear, r, np);
    lemma_one_word(m, args, p, 1, w);
    assert(vars_in(b.linear, r + 1, np)) by {
        reveal(vars_in);
        assert forall|i: int| 0 <= i < b.linear.terms.len() implies match (
        #[trigger] b.linear.terms[i]).1 {
            Var::Dim(d) => d.0 < r + 1,
            Var::Param(x) => x.0 < np,
            _ => false,
        } by {
            if i < a.linear.terms.len() {
                assert(b.linear.terms[i] == a.linear.terms[i]);
            }
        }
    }
    lemma_vars_eval(args, q, b.linear, r + 1, np);
    lemma_free_affine(m, args, q, b);
    let n = a.linear.terms.len();
    lemma_term_sum_prefix(args, q, a.linear.terms, b.linear.terms, n);
    assert(term_sum(args, p, a.linear.terms, n) == term_sum(args, q, a.linear.terms, n)) by {
        reveal(vars_in);
        lemma_term_sum_agree(args, p, q, a.linear.terms, n, r);
    }
    assert(b.linear.terms[n as int] == (1int, Var::Dim(DimId(r))));
    assert(var_val(args, q, Var::Dim(DimId(r))) == Some(q[r as int]));
    assert(term_sum(args, q, b.linear.terms, n + 1) == term_sum(args, q, b.linear.terms, n) + 1
        * q[r as int]);
}

// ---------------------------------------------------------------- One point of the read
/// A memory and what a `Stores` is read with.
type At = (CodecEnv, Mem, Names, Env);

/// A point of the read with any last coordinate of the word's range is in the lifted read's box.
proof fn lemma_above_box(args: Args, p: Point, u: int, l: Lift)
    requires
        lift_wf(l),
        params_known(args, l.np),
        in_box(args, p, l.va.rank, l.va.bounds),
        0 <= u < kind_span(l.w.kind),
    ensures
        in_box(args, p.push(u), l.view.rank, l.view.bounds),
{
    reveal(lift_wf);
    let (va, r) = (l.va, l.va.rank);
    let q = p.push(u);
    let bs = l.view.bounds;
    assert forall|k: int|
        #![trigger eval_linear(args, q, bs[k])]
        0 <= k < r + 1 implies match eval_linear(args, q, bs[k]) {
        Some(b) => 0 <= q[k] < b,
        None => false,
    } by {
        if k < r {
            assert(bs[k] == va.bounds[k]);
            lemma_linear_value_agrees(args, p, q, va.bounds[k], r, l.np);
            assert(eval_linear(args, p, va.bounds[k]) is Some);
        } else {
            let b = bs[k];
            assert(b.terms.len() == 0 && b.stride_terms.len() == 0 && b.constant == kind_span(
                l.w.kind,
            ));
            assert(sum_terms(args, q, b.terms, 0) == Some(0int));
            assert(sum_strides(args, q, b.stride_terms, 0) == Some(0int));
        }
    }
}

/// The lifted read's guards, one by one: the read's own, the coordinate's two, then the facts'
/// conclusions.
proof fn lemma_lift_guards(l: Lift)
    requires
        lift_wf(l),
    ensures
        l.view.guards.len() == l.va.guards.len() + 2 + l.gs.len(),
        forall|i: int| 0 <= i < l.va.guards.len() ==> #[trigger] l.view.guards[i] == l.va.guards[i],
        l.view.guards[l.va.guards.len() as int] == coord_from(l.w, l.va.rank),
        l.view.guards[l.va.guards.len() as int + 1] == coord_to(l.w, l.va.rank),
        forall|j: int|
            0 <= j < l.gs.len() ==> l.view.guards[l.va.guards.len() + 2 + j] == said_at(
                l.fs,
                #[trigger] l.gs[j],
            ),
{
    reveal(lift_wf);
}

/// The lifted word's kind has a range, and its index reads the read's own coordinates.
proof fn lemma_lift_word(l: Lift)
    requires
        lift_wf(l),
    ensures
        kind_ok(l.w.kind),
        vars_in(l.w.index, l.va.rank, l.np),
{
    reveal(lift_wf);
    reveal(affine_in);
    assert(l.ta.index.words[0].1 == l.w);
}

/// The word has one value at `p` and at every point above it.
proof fn lemma_word_above(m: Mem, args: Args, p: Point, u: int, l: Lift)
    requires
        lift_wf(l),
        params_known(args, l.np),
        p.len() == l.va.rank,
    ensures
        word_value(m, args, p.push(u), l.w) == word_value(m, args, p, l.w),
{
    lemma_lift_word(l);
    lemma_linear_value_agrees(args, p, p.push(u), l.w.index, l.va.rank, l.np);
    lemma_word_at(m, args, p.push(u), p, l.w, l.w);
}

/// **The word has a value** where a point above `p` has values for the lifted read's guards: one of
/// them reads it.
proof fn lemma_word_there(m: Mem, args: Args, p: Point, u: int, l: Lift)
    requires
        lift_wf(l),
        params_known(args, l.np),
        p.len() == l.va.rank,
        guards_defined(m, args, p.push(u), l.view.guards),
    ensures
        word_value(m, args, p, l.w) is Some,
{
    lemma_lift_guards(l);
    lemma_word_above(m, args, p, u, l);
    lemma_coord_guards(m, args, p.push(u), l.w, l.va.rank);
    assert(eval_affine(m, args, p.push(u), l.view.guards[l.va.guards.len() as int]) is Some);
}

/// At the point above `p` whose last coordinate is the word's shifted value, the coordinate's two
/// guards are 0.
proof fn lemma_above_coord(m: Mem, args: Args, p: Point, l: Lift)
    requires
        lift_wf(l),
        params_known(args, l.np),
        p.len() == l.va.rank,
        word_value(m, args, p, l.w) is Some,
    ensures
        eval_affine(m, args, p.push(word_coordinate(m, args, p, l.w)), coord_from(l.w, l.va.rank))
            == Some(0int),
        eval_affine(m, args, p.push(word_coordinate(m, args, p, l.w)), coord_to(l.w, l.va.rank))
            == Some(0int),
{
    let u = word_coordinate(m, args, p, l.w);
    lemma_word_above(m, args, p, u, l);
    lemma_coord_guards(m, args, p.push(u), l.w, l.va.rank);
}

/// The read's own guard `i` has one value at `p` and at every point above it.
proof fn lemma_above_own(m: Mem, args: Args, p: Point, u: int, l: Lift, i: int)
    requires
        lift_wf(l),
        params_known(args, l.np),
        p.len() == l.va.rank,
        0 <= i < l.va.guards.len(),
    ensures
        eval_affine(m, args, p.push(u), l.va.guards[i]) == eval_affine(m, args, p, l.va.guards[i]),
{
    assert(affine_in(l.va.guards[i], l.va.rank, l.np)) by {
        reveal(lift_wf);
    }
    lemma_affine_agree(m, args, (p.push(u), p), l.va.guards[i], (l.va.rank, l.np));
}

/// A carried fact that became a guard holds at a point of the lifted read's box.
proof fn lemma_above_fact(m: Mem, args: Args, q: Point, l: Lift, j: int)
    requires
        lift_wf(l),
        params_known(args, l.np),
        lift_boxes(args, l),
        facts_hold(m, args, l.fs),
        in_box(args, q, l.view.rank, l.view.bounds),
        0 <= j < l.gs.len(),
    ensures
        eval_affine(m, args, q, said_at(l.fs, l.gs[j])) is Some,
        eval_affine(m, args, q, said_at(l.fs, l.gs[j]))->Some_0 >= 0,
{
    let x = l.gs[j];
    assert(place_fits(l.fs, x, l.view.rank, l.np)) by {
        reveal(lift_wf);
        reveal(place_fits);
        reveal(coords_below);
        assert(place_fits(l.fs, x, l.va.rank, l.np));
    }
    assert(entry_box(args, l.view, l.fs, (x.0, coords(x.1)))) by {
        reveal(lift_boxes);
    }
    lemma_fact_there(m, args, l.view, l.fs, x, l.np, q);
}

/// Where the read's guards hold at `p`, the lifted read's hold at the point above it.
proof fn lemma_above_hold(m: Mem, args: Args, p: Point, l: Lift)
    requires
        lift_wf(l),
        params_known(args, l.np),
        lift_boxes(args, l),
        facts_hold(m, args, l.fs),
        p.len() == l.va.rank,
        word_value(m, args, p, l.w) is Some,
        in_box(args, p.push(word_coordinate(m, args, p, l.w)), l.view.rank, l.view.bounds),
        guards_hold(m, args, p, l.va.guards),
    ensures
        guards_hold(m, args, p.push(word_coordinate(m, args, p, l.w)), l.view.guards),
{
    // The terms' values only pass through here.
    hide(eval_affine);
    let n = l.va.guards.len() as int;
    let gs = l.view.guards;
    let u = word_coordinate(m, args, p, l.w);
    let q = p.push(u);
    lemma_lift_guards(l);
    lemma_above_coord(m, args, p, l);
    assert forall|i: int|
        #![trigger eval_affine(m, args, q, gs[i])]
        0 <= i < gs.len() implies match eval_affine(m, args, q, gs[i]) {
        Some(g) => g >= 0,
        None => false,
    } by {
        if i < n {
            assert(gs[i] == l.va.guards[i]);
            lemma_above_own(m, args, p, u, l, i);
            assert(match eval_affine(m, args, p, l.va.guards[i]) {
                Some(g) => g >= 0,
                None => false,
            });
        } else if i >= n + 2 {
            let j = i - n - 2;
            assert(gs[n + 2 + j] == said_at(l.fs, l.gs[j]));
            lemma_above_fact(m, args, q, l, j);
        }
    }
}

/// **The point above `p`**: the word has a value at `p`, and with that value as the last coordinate
/// the point is in the lifted read's box. The read's guards have values at `p`, and where they hold
/// the lifted read's hold at the point above.
proof fn lemma_above(m: Mem, args: Args, p: Point, l: Lift)
    requires
        lift_wf(l),
        params_known(args, l.np),
        lift_boxes(args, l),
        facts_hold(m, args, l.fs),
        in_box(args, p, l.va.rank, l.va.bounds),
        forall|q: Point| #[trigger]
            in_box(args, q, l.view.rank, l.view.bounds) ==> guards_defined(
                m,
                args,
                q,
                l.view.guards,
            ),
    ensures
        word_value(m, args, p, l.w) is Some,
        in_box(args, p.push(word_coordinate(m, args, p, l.w)), l.view.rank, l.view.bounds),
        guards_defined(m, args, p, l.va.guards),
        guards_hold(m, args, p, l.va.guards) ==> guards_hold(
            m,
            args,
            p.push(word_coordinate(m, args, p, l.w)),
            l.view.guards,
        ),
{
    lemma_lift_word(l);
    // Any last coordinate will do to see that the word has a value: 0.
    lemma_above_box(args, p, 0, l);
    lemma_word_there(m, args, p, 0, l);
    lemma_word_coordinate_range(m, args, p, l.w);
    lemma_above_box(args, p, word_coordinate(m, args, p, l.w), l);
    assert forall|i: int| 0 <= i < l.va.guards.len() implies (#[trigger] eval_affine(
        m,
        args,
        p,
        l.va.guards[i],
    )) is Some by {
        lemma_lift_guards(l);
        lemma_above_own(m, args, p, 0, l, i);
        assert(l.view.guards[i] == l.va.guards[i]);
        assert(eval_affine(m, args, p.push(0), l.view.guards[i]) is Some);
    }
    if guards_hold(m, args, p, l.va.guards) {
        lemma_above_hold(m, args, p, l);
    }
}

/// What the lifted read says at the point above `p` is what the read says at `p`.
proof fn lemma_lifted_point(at: At, args: Args, p: Point, l: Lift)
    requires
        lift_wf(l),
        params_known(args, l.np),
        p.len() == l.va.rank,
        word_value(at.1, args, p, l.w) is Some,
        stores_at(
            at.0,
            at.1,
            args,
            at.2,
            l.view,
            l.target,
            at.3,
            p.push(word_coordinate(at.1, args, p, l.w)),
        ),
    ensures
        stores_at(at.0, at.1, args, at.2, l.va, l.ta, at.3, p),
{
    reveal(lift_wf);
    let (cx, m, names, env) = at;
    let (va, ta) = (l.va, l.ta);
    let r = va.rank;
    let q = p.push(word_coordinate(m, args, p, l.w));
    lemma_affine_agree(m, args, (p, q), ta.group, (r, l.np));
    lemma_affine_agree(m, args, (p, q), ta.element, (r, l.np));
    lemma_index_at(m, args, p, ta.index, l.w, l.np);
    assert(target_id(m, args, names, l.target, q) == target_id(m, args, names, ta, p));
    lemma_linear_value_agrees(args, p, q, va.lane, r, l.np);
    assert forall|k: int| 0 <= k < va.cells.len() implies #[trigger] cell_value(
        m,
        args,
        p,
        va.cells[k],
    ) == cell_value(m, args, q, l.view.cells[k]) by {
        lemma_affine_agree(m, args, (p, q), va.cells[k].offset, (r, l.np));
    }
    let sp = Seq::new(va.cells.len(), |k: int| cell_value(m, args, p, va.cells[k]).unwrap());
    let sq = Seq::new(
        l.view.cells.len(),
        |k: int| cell_value(m, args, q, l.view.cells[k]).unwrap(),
    );
    assert(sp =~= sq);
    if view_scalar(cx, m, args, l.view, q) is Some {
        assert forall|k: int| 0 <= k < va.cells.len() implies (#[trigger] cell_value(
            m,
            args,
            p,
            va.cells[k],
        )) is Some by {
            assert(cell_value(m, args, q, l.view.cells[k]) is Some);
        }
        assert(view_scalar(cx, m, args, va, p) == view_scalar(cx, m, args, l.view, q));
    }
}

// ---------------------------------------------------------------- The read from the lifted read
/// **What gives the lifted read gives the read**: where the carried facts hold, each point of the
/// read has the one point of the lifted read above it.
pub proof fn lemma_lifted_gives(
    args: Args,
    l: Lift,
    b: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
)
    requires
        lift_wf(l),
        l.fs == facts_of(F),
        params_known(args, l.np),
        lift_boxes(args, l),
        all_live(F, c),
        guards_live(args, l.view, F, c),
        trans_ok(args, b, MemAssert::Stores { view: l.view, target: l.target }, F, c),
    ensures
        trans_ok(args, b, MemAssert::Stores { view: l.va, target: l.ta }, F, c),
{
    reveal(trans_ok);
    let a = MemAssert::Stores { view: l.va, target: l.ta };
    let a2 = MemAssert::Stores { view: l.view, target: l.target };
    let fs = facts_of(F);
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, b, env) && facts_live(
            F,
            c,
            m,
            args,
        ) ==> holds(cx, m, args, names, a, env)) by {
        if holds(cx, m, args, names, b, env) && facts_live(F, c, m, args) {
            assert(holds(cx, m, args, names, a2, env));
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
            reveal(guards_live);
            assert forall|p: Point| #[trigger]
                in_box(args, p, l.va.rank, l.va.bounds) implies guards_defined(
                m,
                args,
                p,
                l.va.guards,
            ) && (guards_hold(m, args, p, l.va.guards) ==> stores_at(
                cx,
                m,
                args,
                names,
                l.va,
                l.ta,
                env,
                p,
            )) by {
                lemma_above(m, args, p, l);
                if guards_hold(m, args, p, l.va.guards) {
                    lemma_holds_at_point(
                        (cx, m, names, env),
                        args,
                        l.view,
                        l.target,
                        p.push(word_coordinate(m, args, p, l.w)),
                    );
                    lemma_lifted_point((cx, m, names, env), args, p, l);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- The lift, computed
/// The lifted read as plan data.
pub struct LiftData {
    /// Its view.
    pub view: ViewData,
    /// Its target.
    pub target: TargetData,
    /// What it denotes.
    pub l: Ghost<Lift>,
}

/// A term of the substitution names coordinate `d`: a piece asks for the lift by naming the
/// coordinate after the read's last.
pub fn names_coord(sig: &Vec<LinearData>, d: u64) -> (r: bool) {
    let mut i: usize = 0;
    while i < sig.len()
        decreases sig@.len() - i,
    {
        let mut k: usize = 0;
        while k < sig[i].terms.len()
            invariant
                i < sig@.len(),
            decreases sig@[i as int].terms@.len() - k,
        {
            if let VarData::Dim(x) = &sig[i].terms[k].1 {
                if *x == d {
                    return true;
                }
            }
            k += 1;
        }
        i += 1;
    }
    false
}

/// The term reads coordinates below `nd` and known parameters, its words too.
pub(crate) fn check_affine_in(a: &AffineData, nd: u64, np: u64) -> (r: bool)
    ensures
        r ==> affine_in(a.den(), nd as nat, np as nat),
{
    if !check_vars_in(&a.linear, nd, np) || !check_words_in_frame(&a.words, nd, np) {
        return false;
    }
    proof {
        reveal(affine_in);
        assert forall|k: int| 0 <= k < a.den().words.len() implies vars_in(
            (#[trigger] a.den().words[k]).1.index,
            nd as nat,
            np as nat,
        ) by {
            assert(a.den().words[k] == (a.words@[k].0 as int, a.words@[k].1.den()));
        }
    }
    true
}

/// The read's own terms name its coordinates and known parameters.
fn check_read_in(va: &ViewData, ta: &TargetData, np: u64) -> (r: bool)
    ensures
        r ==> {
            let (v, t, n) = (va.den(), ta.den(), va.rank as nat);
            &&& v.bounds.len() == n
            &&& forall|k: int| 0 <= k < n ==> vars_in(#[trigger] v.bounds[k], n, np as nat)
            &&& forall|i: int|
                0 <= i < v.guards.len() ==> affine_in(#[trigger] v.guards[i], n, np as nat)
            &&& forall|i: int|
                0 <= i < v.cells.len() ==> affine_in((#[trigger] v.cells[i]).offset, n, np as nat)
            &&& vars_in(v.lane, n, np as nat)
            &&& affine_in(t.group, n, np as nat) && affine_in(t.element, n, np as nat) && affine_in(
                t.index,
                n,
                np as nat,
            )
        },
{
    let n = va.rank;
    if va.bounds.len() as u64 != n || !check_linears_in_frame(&va.bounds, n, np) || !check_vars_in(
        &va.lane,
        n,
        np,
    ) || !check_affine_in(&ta.group, n, np) || !check_affine_in(&ta.element, n, np)
        || !check_affine_in(&ta.index, n, np) {
        return false;
    }
    let mut i: usize = 0;
    while i < va.guards.len()
        invariant
            i <= va.guards@.len(),
            n == va.rank,
            forall|k: int|
                0 <= k < i ==> affine_in((#[trigger] va.guards@[k]).den(), n as nat, np as nat),
        decreases va.guards@.len() - i,
    {
        if !check_affine_in(&va.guards[i], n, np) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < va.cells.len()
        invariant
            i <= va.cells@.len(),
            n == va.rank,
            forall|k: int|
                0 <= k < i ==> affine_in(
                    (#[trigger] va.cells@[k]).offset.den(),
                    n as nat,
                    np as nat,
                ),
        decreases va.cells@.len() - i,
    {
        if !check_affine_in(&va.cells[i].offset, n, np) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(ViewData::den);
        let v = va.den();
        assert forall|k: int| 0 <= k < n as int implies vars_in(
            #[trigger] v.bounds[k],
            n as nat,
            np as nat,
        ) by {
            assert(v.bounds[k] == va.bounds@[k].den());
        }
        assert forall|k: int| 0 <= k < v.guards.len() implies affine_in(
            #[trigger] v.guards[k],
            n as nat,
            np as nat,
        ) by {
            assert(v.guards[k] == va.guards@[k].den());
        }
        assert forall|k: int| 0 <= k < v.cells.len() implies affine_in(
            (#[trigger] v.cells[k]).offset,
            n as nat,
            np as nat,
        ) by {
            assert(v.cells[k].offset == va.cells@[k].offset.den());
        }
    }
    true
}

/// The coordinate's guard `k * (D(r) - shift - w) >= 0`, for `k` 1 or -1.
fn coord_guard(w: &WordData, r: u64, from: bool) -> (g: AffineData)
    requires
        kind_ok(w.kind.den()),
    ensures
        g.den() == (if from {
            coord_from(w.den(), r as nat)
        } else {
            coord_to(w.den(), r as nat)
        }),
{
    let sh = compute_kind_shift(&w.kind);
    let (c, k): (i64, i64) = if from {
        (-sh, 1)
    } else {
        (sh, -1)
    };
    let g = AffineData {
        linear: LinearData {
            constant: c,
            terms: vec![(k, VarData::Dim(r))],
            stride_terms: Vec::new(),
        },
        words: vec![(-k, copy_word(w))],
    };
    proof {
        let s = if from {
            coord_from(w.den(), r as nat)
        } else {
            coord_to(w.den(), r as nat)
        };
        assert(g.den().linear.terms =~= s.linear.terms);
        assert(g.den().linear.stride_terms =~= s.linear.stride_terms);
        assert(g.den().words =~= s.words);
    }
    g
}

/// The lifted index (`index_at`), when its constant fits.
fn build_lifted_index(a: &AffineData, r: u64) -> (o: Option<AffineData>)
    requires
        a.words@.len() == 1,
        kind_ok(a.words@[0].1.kind.den()),
        a.linear.stride_terms@.len() == 0,
    ensures
        o matches Some(b) ==> b.den() == index_at(a.linear.den(), a.words@[0].1.den(), r as nat),
{
    let sh = compute_kind_shift(&a.words[0].1.kind);
    if a.linear.constant < i64::MIN + sh {
        return None;
    }
    let mut terms = copy_terms(&a.linear.terms);
    terms.push((1, VarData::Dim(r)));
    let b = AffineData {
        linear: LinearData { constant: a.linear.constant - sh, terms, stride_terms: Vec::new() },
        words: Vec::new(),
    };
    proof {
        let s = index_at(a.linear.den(), a.words@[0].1.den(), r as nat);
        assert(b.den().linear.terms =~= s.linear.terms);
        assert(b.den().linear.stride_terms =~= s.linear.stride_terms);
        assert(b.den().words =~= s.words);
    }
    Some(b)
}

/// The lifted view's box alone.
fn lift_bounds(va: &ViewData, w: &WordData) -> (bs: Vec<LinearData>)
    requires
        kind_ok(w.kind.den()),
    ensures
        linears_den(bs@) == va.den().bounds.push(
            Linear {
                constant: kind_span(w.kind.den()),
                terms: Seq::empty(),
                stride_terms: Seq::empty(),
            },
        ),
{
    let mut bs = copy_linears(&va.bounds);
    bs.push(
        LinearData {
            constant: compute_kind_span(&w.kind),
            terms: Vec::new(),
            stride_terms: Vec::new(),
        },
    );
    proof {
        reveal(ViewData::den);
        let s = Linear {
            constant: kind_span(w.kind.den()),
            terms: Seq::<(int, Var)>::empty(),
            stride_terms: Seq::<(DimId, ParamId)>::empty(),
        };
        let b = bs@[bs@.len() - 1].den();
        assert(b.terms =~= s.terms && b.stride_terms =~= s.stride_terms);
        assert(linears_den(bs@) =~= va.den().bounds.push(s));
    }
    bs
}

/// **The lifted read** (`lift_wf`), built from the read and the facts the piece lists. `None`: the
/// name has a pin, its index is not one word (u8, u32 or i32) once plus a term, the read's terms
/// name coordinates or parameters that it does not have, a listed fact does not fit
/// (`collect_facts`), or a number is too large.
pub fn build_lifted_read(
    va: &ViewData,
    ta: &TargetData,
    live: &Vec<FactInstanceData>,
    facts: &Vec<AssertData>,
    f: &FrameData,
) -> (o: Option<LiftData>)
    ensures
        o matches Some(x) ==> {
            &&& x.l@.view == x.view.den() && x.l@.target == x.target.den()
            &&& x.l@.va == va.den() && x.l@.ta == ta.den() && x.l@.fs == asserts_den(facts@)
                && x.l@.np == f.params@.len()
            &&& lift_wf(x.l@)
            &&& forall|args: Args| #[trigger] args_frame(args, f.den()) ==> lift_boxes(args, x.l@)
        },
{
    let r = va.rank;
    let np = f.params.len() as u64;
    if r > 0x1000_0000 || ta.pin.is_some() || ta.index.words.len() != 1 || ta.index.words[0].0 != 1
        || ta.index.linear.stride_terms.len() != 0 || !check_read_in(va, ta, np) {
        return None;
    }
    let w = &ta.index.words[0].1;
    if !check_word_kind_fits(&w.kind) {
        return None;
    }
    let index = build_lifted_index(&ta.index, r)?;
    let bounds = lift_bounds(va, w);
    let v0 = box_view(r + 1, &bounds);
    let mut fg = collect_facts(&v0, live, facts, f, Some(r))?;
    let ghost fg0 = fg;
    let mut guards = copy_affines(&va.guards);
    guards.push(coord_guard(w, r, true));
    guards.push(coord_guard(w, r, false));
    guards.append(&mut fg.gs);
    let view = ViewData {
        rank: r + 1,
        bounds,
        guards,
        cells: copy_cells(&va.cells),
        write_units: Vec::new(),
        codec: va.codec,
        lane: copy_linear(&va.lane),
    };
    let target = TargetData {
        node: NodeIdData { base: ta.node.base, sub: ta.node.sub },
        group: copy_affine(&ta.group),
        index,
        element: copy_affine(&ta.element),
        pin: None,
    };
    let ghost l = Lift {
        va: va.den(),
        ta: ta.den(),
        fs: asserts_den(facts@),
        np: np as nat,
        view: view.den(),
        target: target.den(),
        w: w.den(),
        gs: fg0.xs@,
    };
    proof {
        let fs = l.fs;
        reveal(collected_for);
        reveal(places_given);
        assert(v0.den().rank == r + 1) by {
            reveal(ViewData::den);
        }
        assert(ta.den().index.words =~= seq![(1int, l.w)]);
        assert(l.view.guards =~= lift_guards(l)) by {
            reveal(ViewData::den);
            let n = va.guards@.len() as int;
            assert forall|i: int|
                0 <= i < view.guards@.len() implies #[trigger] view.guards@[i].den() == lift_guards(
                l,
            )[i] by {
                if i < n {
                    assert(view.guards@[i].den() == va.guards@[i].den());
                } else if i >= n + 2 {
                    assert(view.guards@[i] == fg0.gs@[i - n - 2]);
                }
            }
        }
        assert(lift_wf(l)) by {
            reveal(lift_wf);
            reveal(ViewData::den);
            assert forall|i: int| 0 <= i < l.gs.len() implies place_fits(
                fs,
                #[trigger] l.gs[i],
                r as nat,
                np as nat,
            ) by {
                assert(place_fits(fs, fg0.xs@[i], (r + 1) as nat, np as nat));
                assert(coords_below(fg0.xs@[i].1, r as nat));
                reveal(place_fits);
            }
        }
        assert forall|args: Args| #[trigger] args_frame(args, f.den()) implies lift_boxes(
            args,
            l,
        ) by {
            reveal(lift_boxes);
            reveal(entry_box);
            reveal(ViewData::den);
            assert forall|i: int| 0 <= i < l.gs.len() implies entry_box(
                args,
                l.view,
                fs,
                ((#[trigger] l.gs[i]).0, coords(l.gs[i].1)),
            ) by {
                assert(entry_box(args, v0.den(), fs, (fg0.xs@[i].0, coords(fg0.xs@[i].1))));
            }
        }
    }
    Some(LiftData { view, target, l: Ghost(l) })
}

/// What the check of a lifted read is asked with: the read, the source, the piece, the frame and
/// the resolved facts.
pub struct LiftAsk<'a> {
    /// The read.
    pub read: (&'a ViewData, &'a TargetData),
    /// The source's `Stores`.
    pub source: (&'a ViewData, &'a TargetData),
    /// The piece, for its certificate, live entries and aliases.
    pub piece: &'a PieceData,
    /// The plan's frame.
    pub frame: &'a FrameData,
    /// The piece's carried facts.
    pub facts: &'a Vec<AssertData>,
}

/// **The read from its source through the word of its name**: the lifted read is the source under
/// the piece's substitution (`check_words_reindex`), its guards have values where the facts hold
/// (`check_guards_live`), so the source and the facts give the read.
pub fn check_word_coord(
    q: &LiftAsk<'_>,
    fs: Ghost<Seq<(MemAssert, IntFactSource)>>,
    c: Ghost<int>,
) -> (r: Result<(), &'static str>)
    requires
        asserts_den(q.facts@) == facts_of(fs@),
        all_live(fs@, c@),
    ensures
        r is Ok ==> forall|args: Args| #[trigger]
            args_frame(args, q.frame.den()) ==> trans_ok(
                args,
                stores_den(*q.source.0, *q.source.1),
                stores_den(*q.read.0, *q.read.1),
                fs@,
                c@,
            ),
{
    let x = match build_lifted_read(q.read.0, q.read.1, &q.piece.live, q.facts, q.frame) {
        Some(x) => x,
        None => return Err(CAUSE_LIFT_FORM),
    };
    let w = check_words_reindex(
        &x.view,
        &x.target,
        q.source.0,
        q.source.1,
        &q.piece.reindex,
        q.frame,
        (q.facts, &q.piece.alias),
    )?;
    if !check_guards_live(&x.view, q.facts, &q.piece.live, q.frame) {
        return Err(CAUSE_GUARDS_NOT_LIVE);
    }
    proof {
        let l = x.l@;
        reveal(stores_den);
        lemma_frame_known(*q.frame);
        assert forall|args: Args| #[trigger] args_frame(args, q.frame.den()) implies trans_ok(
            args,
            stores_den(*q.source.0, *q.source.1),
            stores_den(*q.read.0, *q.read.1),
            fs@,
            c@,
        ) by {
            assert(forall|k: int| 0 <= k < fs@.len() ==> #[trigger] fact_live_at(fs@[k].1, c@)) by {
                reveal(all_live);
            }
            assert(facts_of(fs@).len() == fs@.len());
            lemma_guards_live(args, l.view, fs@, c@);
            assert forall|k: int| 0 <= k < fs@.len() implies w@.facts[k] == fs@[k].0
                && #[trigger] fact_live_at(fs@[k].1, c@) by {}
            lemma_words_trans(args, w@, fs@, c@);
            lemma_lifted_gives(args, l, stores_den(*q.source.0, *q.source.1), fs@, c@);
        }
    }
    Ok(())
}

} // verus!
