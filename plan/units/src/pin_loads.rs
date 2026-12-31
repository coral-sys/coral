//! **An event knows the words that a pin finds its coordinate by.** The core finds the pinned
//! coordinate of an item by the pin's guards, at every value that the coordinate may have. It asks
//! that some event of the unit declares each word that they load there: by a view that it reads, or
//! by a fact that it needs (`pin_bound`). A fact that says something of a word consults it, so a
//! write of the word between the fact's source and the unit would be seen.
//!
//! Here the first event's facts are asked: for each word of the pin's guards, a fact without guards
//! of its own that loads the same entry, at one of the pin's two coordinates, the item or the
//! value.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::collapsible_if,
    clippy::manual_map,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::gaps::*;
use crate::point_terms::*;
use crate::points_rule::*;
use coral_plan_analysis::premises::*;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// `x` is `[i, 0, 0, q]` for an item `i` and a value `q` of the pin, whether its guards hold there
/// or not.
// verus-lint: allow(no-new-open-spec): the point that each proof of this file reads
pub open spec fn pin_value(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    items: LinearData,
    p: PinData,
    x: At,
) -> bool {
    &&& given(ps, pre, x) && x.pt.len() == 4 && x.pt[1] == 0 && x.pt[2] == 0
    &&& eval_linear(x.args, x.pt, items.den()) matches Some(n) && 0 <= x.pt[0] < n
    &&& eval_linear(x.args, x.pt, p.count.den()) matches Some(n) && 0 <= x.pt[3] < n
}

/// Some fact of the list consults the byte.
#[verifier::opaque]
pub open spec fn facts_load(pre: Seq<AssertData>, x: At, z: Addr) -> bool {
    exists|f: int|
        0 <= f < pre.len() && #[trigger] footprint(x.m, x.args, asserts_den(pre)[f]).contains(z)
}

/// **Every word of the pin's guards is one that a fact consults**, at every item and every value of
/// the pin.
#[verifier::opaque]
pub open spec fn pin_loaded(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    items: LinearData,
    p: PinData,
) -> bool {
    forall|x: At, z: Addr| #[trigger]
        pin_value(ps, pre, items, p, x) && #[trigger] guards_reads(
            x.args,
            x.pt,
            affines_den(p.guards@),
        ).contains(z) ==> facts_load(pre, x, z)
}

/// `pin_loaded`, at one value of the pin and one word.
pub proof fn lemma_pin_loads(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    items: LinearData,
    p: PinData,
    x: At,
    z: Addr,
)
    requires
        pin_loaded(ps, pre, items, p) && pin_value(ps, pre, items, p, x),
        guards_reads(x.args, x.pt, affines_den(p.guards@)).contains(z),
    ensures
        facts_load(pre, x, z),
{
    reveal(pin_loaded);
}

/// A fact of the list consults word `w`, wherever the pin has a value.
spec fn word_loaded(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    items: LinearData,
    p: PinData,
    w: Word,
) -> bool {
    forall|x: At, z: Addr| #[trigger]
        pin_value(ps, pre, items, p, x) && #[trigger] word_bytes(x.args, x.pt, w).contains(z)
            ==> facts_load(pre, x, z)
}

// ---------------------------------------------------------------- Proofs
/// A fact without guards consults the words of its conclusion at every point of its box.
proof fn lemma_conclusion_consulted(m: Mem, args: Args, a: MemAssert, pt: Point, t: int, z: Addr)
    requires
        a is AllHold,
        a->AllHold_guards.len() == 0,
        in_box(args, pt, a->AllHold_rank, a->AllHold_bounds),
        0 <= t < a->AllHold_conclusion.words.len(),
        word_bytes(args, pt, a->AllHold_conclusion.words[t].1).contains(z),
    ensures
        footprint(m, args, a).contains(z),
{
    assert(affine_reads(args, pt, a->AllHold_conclusion).contains(z));
    assert(guards_hold(m, args, pt, a->AllHold_guards));
}

/// Two words of one buffer and kind at one entry are the same bytes.
proof fn lemma_same_word(args: Args, p: Point, v: Word, q: Point, w: Word)
    requires
        v.buffer == w.buffer && v.kind == w.kind,
        eval_linear(args, p, v.index) is Some && eval_linear(args, p, v.index) == eval_linear(
            args,
            q,
            w.index,
        ),
    ensures
        word_bytes(args, p, v) == word_bytes(args, q, w),
{
}

/// A fact of one coordinate consults at `[y]` the bytes that `w` loads at `x`, if a word of its
/// conclusion is the same entry.
proof fn lemma_fact_consulted(
    pre: Seq<AssertData>,
    n: int,
    fact: (LinearData, AffineData, int),
    w: WordData,
    x: At,
    y: int,
    z: Addr,
)
    requires
        0 <= n < pre.len(),
        pre[n] matches AssertData::AllHold { rank, bounds, guards, conclusion } && rank == 1
            && bounds@ == seq![fact.0] && guards@.len() == 0 && conclusion == fact.1,
        linear_dims_below(fact.0.den(), 0),
        eval_linear(x.args, x.pt, fact.0.den()) matches Some(v) && 0 <= y < v,
        0 <= fact.2 < fact.1.words@.len(),
        fact.1.words@[fact.2].1.buffer.0 == w.buffer.0 && fact.1.words@[fact.2].1.kind == w.kind,
        eval_linear(x.args, x.pt, w.index.den()) is Some,
        eval_linear(x.args, seq![y], fact.1.words@[fact.2].1.index.den()) == eval_linear(
            x.args,
            x.pt,
            w.index.den(),
        ),
        word_bytes(x.args, x.pt, w.den()).contains(z),
    ensures
        facts_load(pre, x, z),
{
    reveal(facts_load);
    let (a, q, v) = (pre[n].den(), seq![y], fact.1.words@[fact.2].1);
    reveal(AssertData::den);
    assert(a is AllHold && a->AllHold_rank == 1 && a->AllHold_guards.len() == 0
        && a->AllHold_conclusion == fact.1.den());
    assert(a->AllHold_bounds.len() == 1 && a->AllHold_bounds[0] == fact.0.den());
    lemma_same_word(x.args, q, v.den(), x.pt, w.den());
    assert(in_box(x.args, q, 1, a->AllHold_bounds)) by {
        coral_plan_analysis::coverage::lemma_linear_prefix(x.args, q, x.pt, fact.0.den(), 0);
    }
    assert(fact.1.den().words[fact.2].1 == v.den());
    lemma_conclusion_consulted(x.m, x.args, a, q, fact.2, z);
    assert(asserts_den(pre)[n] == a);
}

/// Two terms of which each is at most the other are equal.
proof fn lemma_gaps_equal(a: (AffineData, Seq<LinearData>), b: (AffineData, Seq<LinearData>), x: At)
    requires
        gap_at(a, b, 0, x) && gap_at(b, a, 0, x),
    ensures
        term_at(a.0, a.1, x) is Some && term_at(a.0, a.1, x) == term_at(b.0, b.1, x),
{
}

// ---------------------------------------------------------------- The check
/// Whether word `v` at `[x[d]]` is the entry that `w` loads at `x`, wherever the caller stands.
fn same_entry(e: &PointPremises, v: &WordData, d: u64, w: &WordData) -> (ok: bool)
    requires
        e.ok() && e.rank == 4 && d < 4,
    ensures
        ok ==> v.buffer.0 == w.buffer.0 && v.kind == w.kind && forall|x: At| #[trigger]
            (e.when@)(x) ==> eval_linear(x.args, x.pt, w.index.den()) is Some && eval_linear(
                x.args,
                seq![x.pt[d as int] + 0],
                v.index.den(),
            ) == eval_linear(x.args, x.pt, w.index.den()),
{
    proof {
        reveal(gap_holds);
    }
    if v.buffer.0 != w.buffer.0 || !kind_eq(&v.kind, &w.kind) {
        return false;
    }
    let (at, own) = (place_and(d, 0), own_places(4));
    let (entry, there) = (linear_term(&w.index), linear_term(&v.index));
    if !e.surely_gap((&entry, &own), (&there, &at), 0) || !e.surely_gap(
        (&there, &at),
        (&entry, &own),
        0,
    ) {
        return false;
    }
    proof {
        assert forall|x: At| #[trigger] (e.when@)(x) implies eval_linear(
            x.args,
            x.pt,
            w.index.den(),
        ) is Some && eval_linear(x.args, seq![x.pt[d as int] + 0], v.index.den()) == eval_linear(
            x.args,
            x.pt,
            w.index.den(),
        ) by {
            lemma_stands(*e, x);
            assert(gap_at((entry, own@), (there, at@), 0, x));
            assert(gap_at((there, at@), (entry, own@), 0, x));
            lemma_gaps_equal((entry, own@), (there, at@), x);
            assert(place_at(at@, x).pt == seq![x.pt[d as int] + 0]);
            assert(place_at(own@, x).pt == x.pt);
        }
    }
    true
}

/// Whether fact `n`, at coordinate `d` of the pin's point, consults `w`: by which word of its
/// conclusion.
fn fact_loads(
    e: &mut PointPremises,
    pre: &Vec<AssertData>,
    n: usize,
    d: u64,
    w: &WordData,
    Ghost(r): Ghost<(Seq<Ivl>, LinearData, PinData)>,
) -> (ok: bool)
    requires
        old(e).ok() && old(e).rank == 4 && d < 4 && n < pre@.len(),
        old(e).when@ == (|x: At| pin_value(r.0, pre@, r.1, r.2, x)),
    ensures
        final(e).ok() && old(e).grows(*final(e)),
        ok ==> word_loaded(r.0, pre@, r.1, r.2, w.den()),
{
    let fact = &pre[n];
    let (rank, bounds, guards, conclusion) = match fact {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return false,
    };
    if *rank != 1 || bounds.len() != 1 || !guards.is_empty() || !linear_below(&bounds[0], 0) {
        return false;
    }
    // Whether it speaks of the word at all costs little; whether the place is in its box may take
    // more facts and cases.

    let mut t: usize = 0;
    while t < conclusion.words.len() && !same_entry(e, &conclusion.words[t].1, d, w)
        invariant
            e.ok() && e.rank == 4 && d < 4,
        decreases conclusion.words@.len() - t,
    {
        t += 1;
    }
    if t >= conclusion.words.len() || !same_entry(e, &conclusion.words[t].1, d, w) {
        return false;
    }
    let inside = below_gaps(d, &bounds[0], 4);
    assert(all_known(inside@, 4, e.params as int));
    if !surely_all(e, pre, &inside) {
        return false;
    }
    proof {
        assert(bounds@ =~= seq![bounds@[0]]);
        assert forall|x: At, z: Addr| #[trigger]
            pin_value(r.0, pre@, r.1, r.2, x) && #[trigger] word_bytes(
                x.args,
                x.pt,
                w.den(),
            ).contains(z) implies facts_load(pre@, x, z) by {
            assert((e.when@)(x));
            assert(all_hold(inside@, x));
            lemma_fact_consulted(
                pre@,
                n as int,
                (bounds@[0], *conclusion, t as int),
                *w,
                x,
                x.pt[d as int] + 0,
                z,
            );
        }
    }
    true
}

/// A pin each of whose words is consulted by a fact.
proof fn lemma_all_loaded(ps: Seq<Ivl>, pre: Seq<AssertData>, items: LinearData, p: PinData)
    requires
        forall|h: int, t: int|
            #![trigger p.guards@[h].words@[t]]
            0 <= h < p.guards@.len() && 0 <= t < p.guards@[h].words@.len() ==> word_loaded(
                ps,
                pre,
                items,
                p,
                p.guards@[h].words@[t].1.den(),
            ),
    ensures
        pin_loaded(ps, pre, items, p),
{
    reveal(pin_loaded);
    assert forall|x: At, z: Addr| #[trigger]
        pin_value(ps, pre, items, p, x) && #[trigger] guards_reads(
            x.args,
            x.pt,
            affines_den(p.guards@),
        ).contains(z) implies facts_load(pre, x, z) by {
        let gs = affines_den(p.guards@);
        let h = choose|h: int|
            0 <= h < gs.len() && #[trigger] affine_reads(x.args, x.pt, gs[h]).contains(z);
        assert(gs[h] == p.guards@[h].den());
        let t = choose|t: int|
            0 <= t < gs[h].words.len() && #[trigger] word_bytes(
                x.args,
                x.pt,
                gs[h].words[t].1,
            ).contains(z);
        assert(gs[h].words[t].1 == p.guards@[h].words@[t].1.den());
    }
}

/// **Every word of the pin's guards is one that a fact consults**, or no answer.
pub fn check_pin_loaded(
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    items: &LinearData,
    p: &PinData,
) -> (ok: bool)
    ensures
        ok ==> pin_loaded(ps@, pre@, *items, *p),
{
    let mut e = match PointPremises::begin(
        4,
        ps,
        Ghost(|x: At| pin_value(ps@, pre@, *items, *p, x)),
    ) {
        Some(e) => e,
        None => return false,
    };
    let (is, vs) = (below_gaps(0, items, 4), below_gaps(3, &p.count, 4));
    proof {
        assert(all_known(is@, 4, e.params as int) && all_known(vs@, 4, e.params as int));
        assert forall|x: At| #[trigger] (e.when@)(x) implies all_hold(is@, x) && all_hold(
            vs@,
            x,
        ) by {}
    }
    hold_all(&mut e, &is);
    hold_all(&mut e, &vs);
    let mut g: usize = 0;
    while g < p.guards.len()
        invariant
            g <= p.guards@.len(),
            e.ok() && e.rank == 4 && e.when@ == (|x: At| pin_value(ps@, pre@, *items, *p, x)),
            forall|h: int, t: int|
                #![trigger p.guards@[h].words@[t]]
                0 <= h < g && 0 <= t < p.guards@[h].words@.len() ==> word_loaded(
                    ps@,
                    pre@,
                    *items,
                    *p,
                    p.guards@[h].words@[t].1.den(),
                ),
        decreases p.guards@.len() - g,
    {
        let mut t: usize = 0;
        while t < p.guards[g].words.len()
            invariant
                g < p.guards@.len() && t <= p.guards@[g as int].words@.len(),
                e.ok() && e.rank == 4 && e.when@ == (|x: At| pin_value(ps@, pre@, *items, *p, x)),
                forall|u: int|
                    0 <= u < t ==> word_loaded(
                        ps@,
                        pre@,
                        *items,
                        *p,
                        (#[trigger] p.guards@[g as int].words@[u]).1.den(),
                    ),
            decreases p.guards@[g as int].words@.len() - t,
        {
            let w = &p.guards[g].words[t].1;
            let mut found = false;
            let mut n: usize = 0;
            while n < pre.len() && !found
                invariant
                    e.ok() && e.rank == 4 && e.when@ == (|x: At|
                        pin_value(ps@, pre@, *items, *p, x)),
                    found ==> word_loaded(ps@, pre@, *items, *p, w.den()),
                decreases pre@.len() - n,
            {
                found = fact_loads(&mut e, pre, n, 3, w, Ghost((ps@, *items, *p)));
                if !found {
                    found = fact_loads(&mut e, pre, n, 0, w, Ghost((ps@, *items, *p)));
                }
                n += 1;
            }
            if !found {
                return false;
            }
            t += 1;
        }
        g += 1;
    }
    proof {
        lemma_all_loaded(ps@, pre@, *items, *p);
    }
    true
}

} // verus!
