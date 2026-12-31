//! **A GPU's token named from the step's first**, in the terms of a plan. Where several GPUs share
//! the batch tokens of a step, one has tokens `c` to `c + own` of them (`CardTokens`), and its
//! terms count its token `t` as `t + c`. With `t - c` for `t` each term is the step's own
//! (`moved_affine`), and it has at token `t + c` the value that the card's has at `t`
//! (`lemma_moved_affine`).
//!
//! So are said a read and its name (`said_as_step`), a fact (`fact_as_step`), and a port of a unit
//! (`port_as_step`). That the card's tokens are tokens of the step is a fact itself (`rows_fact`).
use coral_plan_ir::data::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

pub mod data;

verus! {

// ---------------------------------------------------------------- Two terms
// verus-lint: allow(no-new-open-spec): a term constructor of the served forms; the matcher builds the same term
pub open spec fn linear_sum(k: int, ts: Seq<(int, Var)>) -> Linear {
    Linear { constant: k, terms: ts, stride_terms: seq![] }
}

/// Parameter `p` alone, plus `k`.
// verus-lint: allow(no-new-open-spec): a term constructor of the served forms; the matcher builds the same term
pub open spec fn parameter_plus(p: ParamId, k: int) -> Linear {
    linear_sum(k, seq![(1, Var::Param(p))])
}

/// An `AllHold` fact that holds, at a point of its box: its guards evaluate, and where they hold
/// its conclusion is not negative.
pub proof fn lemma_all_at(m: Mem, args: Args, a: MemAssert, pt: Point)
    requires
        int_fact_holds(m, args, a),
        a is AllHold,
        in_box(args, pt, a->AllHold_rank, a->AllHold_bounds),
    ensures
        guards_defined(m, args, pt, a->AllHold_guards),
        guards_hold(m, args, pt, a->AllHold_guards) ==> (eval_affine(
            m,
            args,
            pt,
            a->AllHold_conclusion,
        ) matches Some(y) && y >= 0),
{
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert(in_box(args, pt, rank, bounds));
        },
        _ => {},
    }
}

// ---------------------------------------------------------------- A term, moved by `c` tokens
/// Point `pt` of a card's read, as the step counts its token.
// verus-lint: allow(no-new-open-spec): one coordinate moved
pub open spec fn step_point(pt: Point, c: int) -> Point {
    pt.update(0, pt[0] + c)
}

/// How often the first `n` terms count the token.
#[verifier::opaque]
pub open spec fn token_factor(ts: Seq<(int, Var)>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        token_factor(ts, (n - 1) as nat) + if ts[n - 1].1 == Var::Dim(DimId(0)) {
            ts[n - 1].0
        } else {
            0
        }
    }
}

/// The term counts the token by a number alone: no block of it, no rest of a division and no
/// stride.
#[verifier::opaque]
pub open spec fn counts_plainly(l: Linear) -> bool {
    &&& forall|k: int|
        0 <= k < l.terms.len() ==> !((#[trigger] l.terms[k]).1 is ItemDiv) && !(
        l.terms[k].1 is ItemMod)
    &&& forall|k: int|
        0 <= k < l.stride_terms.len() ==> (#[trigger] l.stride_terms[k]).0 != DimId(0)
}

/// `l` with `t - c` for the token `t`.
// verus-lint: allow(no-new-open-spec): one number of a term
pub open spec fn moved_linear(l: Linear, c: int) -> Linear {
    Linear { constant: l.constant - c * token_factor(l.terms, l.terms.len()), ..l }
}

// verus-lint: allow(no-new-open-spec): `moved_linear` of the word's index
pub open spec fn moved_word(w: (int, Word), c: int) -> (int, Word) {
    (w.0, Word { index: moved_linear(w.1.index, c), ..w.1 })
}

/// `a` with `t - c` for the token, in the places of its table words too.
// verus-lint: allow(no-new-open-spec): `moved_linear` of each part
pub open spec fn moved_affine(a: Affine, c: int) -> Affine {
    Affine {
        linear: moved_linear(a.linear, c),
        words: Seq::new(a.words.len(), |k: int| moved_word(a.words[k], c)),
    }
}

#[verifier::opaque]
pub open spec fn affine_counts_plainly(a: Affine) -> bool {
    counts_plainly(a.linear) && forall|k: int|
        0 <= k < a.words.len() ==> counts_plainly((#[trigger] a.words[k]).1.index)
}

// verus-lint: allow(no-new-open-spec): `moved_affine` of the cell's offset
pub open spec fn moved_cell(x: Cell, c: int) -> Cell {
    Cell { offset: moved_affine(x.offset, c), ..x }
}

proof fn lemma_moved_terms(args: Args, pt: Point, ts: Seq<(int, Var)>, c: int, n: nat)
    requires
        n <= ts.len() && pt.len() > 0,
        forall|k: int|
            0 <= k < ts.len() ==> !((#[trigger] ts[k]).1 is ItemDiv) && !(ts[k].1 is ItemMod),
    ensures
        sum_terms(args, pt, ts, n) is Some <==> sum_terms(args, step_point(pt, c), ts, n) is Some,
        sum_terms(args, pt, ts, n) is Some ==> sum_terms(args, step_point(pt, c), ts, n)->Some_0
            == sum_terms(args, pt, ts, n)->Some_0 + c * token_factor(ts, n),
    decreases n,
{
    reveal_with_fuel(token_factor, 2);
    if n > 0 {
        lemma_moved_terms(args, pt, ts, c, (n - 1) as nat);
        let (k, v) = ts[n - 1];
        let was = token_factor(ts, (n - 1) as nat);
        let p2 = step_point(pt, c);
        if v == Var::Dim(DimId(0)) {
            assert(var_val(args, p2, v) == Some(pt[0] + c) && var_val(args, pt, v) == Some(pt[0]));
            lemma_mul_is_distributive_add(k, pt[0], c);
            lemma_mul_is_distributive_add(c, was, k);
            lemma_mul_is_commutative(c, k);
        } else {
            assert(var_val(args, p2, v) == var_val(args, pt, v));
        }
    } else {
        lemma_mul_basics(c);
    }
}

proof fn lemma_moved_strides(args: Args, pt: Point, ss: Seq<(DimId, ParamId)>, c: int, n: nat)
    requires
        n <= ss.len() && pt.len() > 0,
        forall|k: int| 0 <= k < ss.len() ==> (#[trigger] ss[k]).0 != DimId(0),
    ensures
        sum_strides(args, step_point(pt, c), ss, n) == sum_strides(args, pt, ss, n),
    decreases n,
{
    if n > 0 {
        lemma_moved_strides(args, pt, ss, c, (n - 1) as nat);
        assert(ss[n - 1].0 != DimId(0));
    }
}

/// The moved term at the step's point is the term at the card's.
pub proof fn lemma_moved_linear(args: Args, pt: Point, l: Linear, c: int)
    requires
        counts_plainly(l) && pt.len() > 0,
    ensures
        eval_linear(args, step_point(pt, c), moved_linear(l, c)) == eval_linear(args, pt, l),
{
    reveal(counts_plainly);
    lemma_moved_terms(args, pt, l.terms, c, l.terms.len());
    lemma_moved_strides(args, pt, l.stride_terms, c, l.stride_terms.len());
}

proof fn lemma_moved_words(m: Mem, args: Args, pt: Point, a: Affine, c: int, n: nat)
    requires
        affine_counts_plainly(a) && n <= a.words.len() && pt.len() > 0,
    ensures
        sum_words(m, args, step_point(pt, c), moved_affine(a, c).words, n) == sum_words(
            m,
            args,
            pt,
            a.words,
            n,
        ),
    decreases n,
{
    if n > 0 {
        lemma_moved_words(m, args, pt, a, c, (n - 1) as nat);
        reveal(affine_counts_plainly);
        let w = a.words[n - 1];
        assert(counts_plainly(w.1.index));
        assert(moved_affine(a, c).words[n - 1] == moved_word(w, c));
        lemma_moved_linear(args, pt, w.1.index, c);
    }
}

/// The same of a term with table words, in one memory.
pub proof fn lemma_moved_affine(m: Mem, args: Args, pt: Point, a: Affine, c: int)
    requires
        affine_counts_plainly(a) && pt.len() > 0,
    ensures
        eval_affine(m, args, step_point(pt, c), moved_affine(a, c)) == eval_affine(m, args, pt, a),
{
    assert(counts_plainly(a.linear)) by {
        reveal(affine_counts_plainly);
    }
    lemma_moved_linear(args, pt, a.linear, c);
    lemma_moved_words(m, args, pt, a, c, a.words.len());
}

// ---------------------------------------------------------------- A card's read and the step's
/// Which tokens of the step a card has: from token `c` on, `args.ints[own]` of the
/// `args.ints[step]`.
pub ghost struct CardTokens {
    /// The first token.
    pub c: int,
    /// The parameter that says how many the card has.
    pub own: ParamId,
    /// The parameter that says how many the step has.
    pub step: ParamId,
}

/// The bound does not count the token.
// verus-lint: allow(no-new-open-spec): two facts of one term
pub open spec fn counts_no_token(l: Linear) -> bool {
    counts_plainly(l) && token_factor(l.terms, l.terms.len()) == 0
}

/// **The read `r2` is the read `r` of a card, said as the step's**: over all tokens of the step,
/// with `t - c` for the token everywhere. `gs` stands for the guards of `r`, a wider one in the
/// place of a count that is the card's own (`counted`).
#[verifier::opaque]
pub open spec fn said_as_step(
    r: (View, TargetName),
    gs: Seq<Affine>,
    r2: (View, TargetName),
    x: CardTokens,
) -> bool {
    let ((v, t), (v2, t2)) = (r, r2);
    &&& x.c >= 0 && 0 < v.rank && v.bounds.len() == v.rank && v2.rank == v.rank
    &&& v.bounds[0] == parameter_plus(x.own, 0) && v2.bounds == v.bounds.update(
        0,
        parameter_plus(x.step, 0),
    )
    &&& forall|k: int| 1 <= k < v.bounds.len() ==> counts_no_token(#[trigger] v.bounds[k])
    &&& gs.len() == v.guards.len() && v2.guards == Seq::new(
        gs.len(),
        |k: int| moved_affine(gs[k], x.c),
    )
    &&& forall|k: int| 0 <= k < gs.len() ==> affine_counts_plainly(#[trigger] gs[k])
    &&& v2.cells == Seq::new(v.cells.len(), |k: int| moved_cell(v.cells[k], x.c))
    &&& forall|k: int|
        0 <= k < v.cells.len() ==> affine_counts_plainly((#[trigger] v.cells[k]).offset)
    &&& v2.codec == v.codec && counts_plainly(v.lane) && v2.lane == moved_linear(v.lane, x.c)
    &&& t2.node == t.node && affine_counts_plainly(t.group) && affine_counts_plainly(t.index)
        && affine_counts_plainly(t.element)
    &&& t2.group == moved_affine(t.group, x.c) && t2.index == moved_affine(t.index, x.c)
        && t2.element == moved_affine(t.element, x.c)
}

/// `rows - c - own >= 0`, and where `some`, only if the card has a token: its tokens are tokens of
/// the step.
#[verifier::opaque]
pub open spec fn rows_fact(x: CardTokens, some: bool) -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: seq![],
        guards: if some {
            seq![Affine { linear: parameter_plus(x.own, -1), words: seq![] }]
        } else {
            seq![]
        },
        conclusion: Affine {
            linear: linear_sum(-x.c, seq![(1, Var::Param(x.step)), (-1, Var::Param(x.own))]),
            words: seq![],
        },
    }
}

/// What the fact says of the numbers of one plan invocation.
pub proof fn lemma_rows_say(m: Mem, args: Args, x: CardTokens, some: bool)
    requires
        int_fact_holds(m, args, rows_fact(x, some)),
        args.ints.contains_key(x.own) && args.ints[x.own] > 0,
    ensures
        args.ints.contains_key(x.step) && x.c + args.ints[x.own] <= args.ints[x.step],
{
    reveal(rows_fact);

    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    let pt: Point = Seq::empty();
    let f = rows_fact(x, some);
    assert(in_box(args, pt, 0, f->AllHold_bounds));
    let g = Affine { linear: parameter_plus(x.own, -1), words: seq![] };
    assert(g.linear.terms[0] == (1int, Var::Param(x.own)));
    assert(eval_affine(m, args, pt, g) == Some(args.ints[x.own] - 1));
    assert(guards_hold(m, args, pt, f->AllHold_guards));
    lemma_all_at(m, args, f, pt);
    let e = f->AllHold_conclusion;
    assert(e.linear.terms[0] == (1int, Var::Param(x.step)) && e.linear.terms[1] == (
        -1int,
        Var::Param(x.own),
    ));
    assert(eval_affine(m, args, pt, e) is Some);
}

/// The number of tokens as a bound.
pub proof fn lemma_token_bound(args: Args, pt: Point, p: ParamId)
    ensures
        eval_linear(args, pt, parameter_plus(p, 0)) == if args.ints.contains_key(p) {
            Some(args.ints[p])
        } else {
            None
        },
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(parameter_plus(p, 0).terms[0] == (1int, Var::Param(p)));
}

/// **A token of the card is one of the step**: a point of the card's box, moved, is one of the
/// step's.
pub proof fn lemma_point_in_step(
    args: Args,
    r: (View, TargetName),
    gs: Seq<Affine>,
    r2: (View, TargetName),
    x: CardTokens,
    pt: Point,
)
    requires
        said_as_step(r, gs, r2, x),
        in_box(args, pt, r.0.rank, r.0.bounds),
        args.ints.contains_key(x.own) && args.ints[x.own] > 0 ==> args.ints.contains_key(x.step)
            && x.c + args.ints[x.own] <= args.ints[x.step],
    ensures
        in_box(args, step_point(pt, x.c), r2.0.rank, r2.0.bounds),
{
    reveal(said_as_step);
    let (v, v2, p2) = (r.0, r2.0, step_point(pt, x.c));
    assert(eval_linear(args, pt, v.bounds[0]) is Some);
    lemma_token_bound(args, pt, x.own);
    lemma_token_bound(args, p2, x.step);
    assert forall|k: int|
        #![trigger eval_linear(args, p2, v2.bounds[k])]
        0 <= k < v2.rank implies match eval_linear(args, p2, v2.bounds[k]) {
        Some(b) => 0 <= p2[k] < b,
        None => false,
    } by {
        if k > 0 {
            let l = v.bounds[k];
            assert(counts_no_token(l) && v2.bounds[k] == l);
            assert(eval_linear(args, pt, l) is Some);
            lemma_mul_basics(x.c);
            assert(moved_linear(l, x.c) == l);
            lemma_moved_linear(args, pt, l, x.c);
        }
    }
}

/// The guards of the step's read have at the moved point the values that those of the card's have
/// at its own.
pub proof fn lemma_guards_move(
    m: Mem,
    args: Args,
    r: (View, TargetName),
    gs: Seq<Affine>,
    r2: (View, TargetName),
    x: CardTokens,
    pt: Point,
)
    requires
        said_as_step(r, gs, r2, x) && pt.len() > 0,
    ensures
        guards_defined(m, args, step_point(pt, x.c), r2.0.guards) == guards_defined(
            m,
            args,
            pt,
            gs,
        ),
        guards_hold(m, args, step_point(pt, x.c), r2.0.guards) == guards_hold(m, args, pt, gs),
{
    let (p2, g2) = (step_point(pt, x.c), r2.0.guards);
    assert(g2.len() == gs.len()) by {
        reveal(said_as_step);
    }
    assert forall|k: int| 0 <= k < gs.len() implies #[trigger] eval_affine(m, args, pt, gs[k])
        == eval_affine(m, args, p2, g2[k]) by {
        reveal(said_as_step);
        assert(affine_counts_plainly(gs[k]));
        lemma_moved_affine(m, args, pt, gs[k], x.c);
    }
    assert forall|k: int| 0 <= k < gs.len() implies eval_affine(m, args, pt, gs[k])
        == #[trigger] eval_affine(m, args, p2, g2[k]) by {
        assert(eval_affine(m, args, pt, gs[k]) == eval_affine(m, args, p2, g2[k]));
    }
}

// ---------------------------------------------------------------- A fact and a port
/// **The fact `f2` is the card's fact `f` said as the step's**: over all tokens of the step, with
/// `t - c` for the token everywhere.
#[verifier::opaque]
pub open spec fn fact_as_step(f: MemAssert, f2: MemAssert, x: CardTokens) -> bool {
    match (f, f2) {
        (
            MemAssert::AllHold { rank, bounds, guards, conclusion },
            MemAssert::AllHold { rank: rank2, bounds: bounds2, guards: guards2, conclusion: end2 },
        ) => {
            &&& x.c >= 0 && 0 < rank && bounds.len() == rank && rank2 == rank
            &&& bounds[0] == parameter_plus(x.own, 0) && bounds2 == bounds.update(
                0,
                parameter_plus(x.step, 0),
            )
            &&& forall|k: int| 1 <= k < bounds.len() ==> counts_no_token(#[trigger] bounds[k])
            &&& guards2 == Seq::new(guards.len(), |k: int| moved_affine(guards[k], x.c))
            &&& forall|k: int| 0 <= k < guards.len() ==> affine_counts_plainly(#[trigger] guards[k])
            &&& affine_counts_plainly(conclusion) && end2 == moved_affine(conclusion, x.c)
        },
        _ => false,
    }
}

/// `f` holds at the point `pt`: its guards have values there, and where they hold, its end is 0 or
/// more.
#[verifier::opaque]
pub open spec fn holds_at(m: Mem, args: Args, f: MemAssert, pt: Point) -> bool {
    match f {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => in_box(args, pt, rank, bounds)
            ==> guards_defined(m, args, pt, guards) && (guards_hold(m, args, pt, guards) ==> (
        eval_affine(m, args, pt, conclusion) matches Some(y) && y >= 0)),
        _ => false,
    }
}

/// `f` holds at each point whose token is one of the card's: token `c` to `c + own` of the step.
#[verifier::opaque]
pub open spec fn holds_on_card(m: Mem, args: Args, f: MemAssert, x: CardTokens) -> bool {
    args.ints.contains_key(x.own) && forall|pt: Point|
        pt.len() > 0 && x.c <= pt[0] < x.c + args.ints[x.own] ==> #[trigger] holds_at(
            m,
            args,
            f,
            pt,
        )
}

/// The pin `p` with `t - c` for the token; its count is the same.
#[verifier::opaque]
pub open spec fn pin_as_step(p: Option<PinData>, p2: Option<PinData>, x: CardTokens) -> bool {
    match (p, p2) {
        (None, None) => true,
        (Some(p), Some(p2)) => {
            &&& p2.count.den() == p.count.den() && p2.guards@.len() == p.guards@.len()
            &&& forall|k: int|
                0 <= k < p.guards@.len() ==> affine_counts_plainly(#[trigger] p.guards@[k].den())
                    && p2.guards@[k].den() == moved_affine(p.guards@[k].den(), x.c)
        },
        _ => false,
    }
}

/// The pin `p2` has the guards of `p`.
#[verifier::opaque]
pub open spec fn pin_stays(p: Option<PinData>, p2: Option<PinData>) -> bool {
    match (p, p2) {
        (None, None) => true,
        (Some(p), Some(p2)) => affines_den(p2.guards@) == affines_den(p.guards@),
        _ => false,
    }
}

/// **The port `n.0` with its name `n.1` is the port `o.0` with its name `o.1`, said as the
/// step's.** Its name counts from the step's token in every case. So does its view; or the view
/// stands as it is, and then the name, the pins and the count of members count no token, so they
/// are the same as well, and it is no view over all tokens of the step, which the unit has not. A
/// guard by a table of the card's own is moved like the others: that table has a place for each
/// token of the card alone.
#[verifier::opaque]
pub open spec fn is_port_as_step(
    o: (PortData, TargetData),
    n: (PortData, TargetData),
    x: CardTokens,
) -> bool {
    let ((p, t), (p2, t2)) = (o, n);
    let (v, v2) = (p.view.den(), p2.view.den());
    &&& affine_counts_plainly(p.members.den()) && p2.members.den() == moved_affine(
        p.members.den(),
        x.c,
    )
    &&& pin_as_step(p.pin, p2.pin, x) && pin_as_step(t.pin, t2.pin, x)
    &&& t2.node.den() == t.node.den() && affine_counts_plainly(t.group.den())
        && affine_counts_plainly(t.index.den()) && affine_counts_plainly(t.element.den())
    &&& t2.group.den() == moved_affine(t.group.den(), x.c) && t2.index.den() == moved_affine(
        t.index.den(),
        x.c,
    ) && t2.element.den() == moved_affine(t.element.den(), x.c)
    &&& said_as_step((v, t.den()), v.guards, (v2, t2.den()), x) || v2 == v && (v.bounds.len() == 0
        || v.bounds[0] != parameter_plus(x.step, 0)) && t2.group.den() == t.group.den()
        && t2.index.den() == t.index.den() && t2.element.den() == t.element.den()
        && p2.members.den() == p.members.den() && pin_stays(p.pin, p2.pin) && pin_stays(
        t.pin,
        t2.pin,
    )
    &&& affines_den(p2.zero@) == affines_den(p.zero@) && p2.mirror == p.mirror
}

/// Input `i` of a unit with its name, said as the step's (`is_port_as_step`).
#[verifier::opaque]
pub open spec fn port_as_step(
    kb: (ContractData, BindingData),
    kb2: (ContractData, BindingData),
    i: int,
    x: CardTokens,
) -> bool {
    is_port_as_step((kb.0.inputs@[i], kb.1.inputs@[i]), (kb2.0.inputs@[i], kb2.1.inputs@[i]), x)
}

} // verus!
