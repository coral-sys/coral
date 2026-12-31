//! The words a view's guards load are initialized at **every** point of its box
//! (`execution::memory::view_defined` asks for the points where the guards fail too), from the
//! event's integer facts.
//!
//! A fact that holds has its own guards defined over its whole box, whatever they evaluate to. So a
//! word is initialized at a point of the view when some fact loads it in a guard, the fact's box is
//! the first coordinates of the view's box, and the word's index reads only those coordinates
//! (`word_guarded`). The conclusion of a fact with guards does not count: it speaks only where they
//! hold. The conclusion of a fact without guards does (`table_words`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::coverage::*;
use crate::defined::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use crate::ranges::*;
use crate::table_words::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- A word some fact initializes
/// Guards `gs` load the word `w`.
#[verifier::opaque]
pub open spec fn loads(gs: Seq<Affine>, w: Word) -> bool {
    exists|g: int, t: int|
        0 <= g < gs.len() && 0 <= t < gs[g].words.len() && #[trigger] gs[g].words[t].1 == w
}

/// The box `bs` of rank `r` is the first `r` coordinates of `v`'s box, and reads no later
/// coordinate.
#[verifier::opaque]
pub open spec fn box_prefix(v: View, r: nat, bs: Seq<Linear>) -> bool {
    &&& r <= v.rank && v.bounds.len() == v.rank && bs.len() == r
    &&& forall|k: int| 0 <= k < r ==> #[trigger] bs[k] == v.bounds[k] && linear_dims_below(bs[k], r)
}

/// Fact `a` initializes `w` at every point of `v`'s box.
// verus-lint: allow(no-new-open-spec): a short term or conjunction the checks read field by field
pub open spec fn word_guarded(v: View, a: MemAssert, w: Word) -> bool {
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion: _ } => box_prefix(v, rank, bounds)
            && linear_dims_below(w.index, rank) && loads(guards, w),
        MemAssert::Distinct { rank, bounds, guards, value: _ } => box_prefix(v, rank, bounds)
            && linear_dims_below(w.index, rank) && loads(guards, w),
        _ => false,
    }
}

/// Some fact of `pre` initializes `w` at every point of `v`'s box.
#[verifier::opaque]
pub open spec fn word_known(v: View, pre: Seq<MemAssert>, ps: Seq<Ivl>, w: Word) -> bool {
    ||| exists|i: int| 0 <= i < pre.len() && #[trigger] word_guarded(v, pre[i], w)
    ||| exists|i: int| 0 <= i < pre.len() && #[trigger] word_tabled(ps, v.bounds, pre[i], w)
}

/// Every guard of `v` is over known names, and some fact of `pre` initializes each word it loads.
#[verifier::opaque]
pub open spec fn guard_words_known(v: View, pre: Seq<MemAssert>, ps: Seq<Ivl>) -> bool {
    &&& forall|g: int|
        0 <= g < v.guards.len() ==> linear_known((#[trigger] v.guards[g]).linear, v.rank, ps.len())
    &&& forall|g: int, t: int|
        #![trigger v.guards[g].words[t]]
        0 <= g < v.guards.len() && 0 <= t < v.guards[g].words.len() ==> word_known(
            v,
            pre,
            ps,
            v.guards[g].words[t].1,
        )
}

/// The first `n` words of a sum that evaluates have values.
pub proof fn lemma_sum_has(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat, t: int)
    requires
        sum_words(m, args, pt, ws, n) is Some,
        0 <= t < n <= ws.len(),
    ensures
        word_value(m, args, pt, ws[t].1) is Some,
    decreases n,
{
    reveal(sum_words);
    if t < n - 1 {
        lemma_sum_has(m, args, pt, ws, (n - 1) as nat, t);
    }
}

/// A sum of words that all have values evaluates.
proof fn lemma_sum_some(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        n <= ws.len(),
        forall|t: int| 0 <= t < n ==> word_value(m, args, pt, (#[trigger] ws[t]).1) is Some,
    ensures
        sum_words(m, args, pt, ws, n) is Some,
    decreases n,
{
    reveal(sum_words);
    if n > 0 {
        lemma_sum_some(m, args, pt, ws, (n - 1) as nat);
        assert(word_value(m, args, pt, ws[n - 1].1) is Some);
    }
}

/// The first `r` coordinates of a point of `v`'s box are a point of the prefix box.
proof fn lemma_prefix_point(args: Args, v: View, r: nat, bs: Seq<Linear>, pt: Point)
    requires
        box_prefix(v, r, bs),
        in_box(args, pt, v.rank, v.bounds),
    ensures
        in_box(args, pt.take(r as int), r, bs),
{
    reveal(box_prefix);
    reveal(in_box);
    let q = pt.take(r as int);
    assert forall|k: int|
        #![trigger eval_linear(args, q, bs[k])]
        0 <= k < r implies match eval_linear(args, q, bs[k]) {
        Some(b) => 0 <= q[k] < b,
        None => false,
    } by {
        assert(bs[k] == v.bounds[k]);
        lemma_linear_prefix(args, pt, q, bs[k], r);
        assert(eval_linear(args, pt, v.bounds[k]) is Some);
    }
}

/// Guards defined at `q` that load `w`: `w` has a value at any point that agrees on the coordinates
/// its index reads.
proof fn lemma_loaded(m: Mem, args: Args, gs: Seq<Affine>, w: Word, r: nat, q: Point, pt: Point)
    requires
        loads(gs, w),
        guards_defined(m, args, q, gs),
        linear_dims_below(w.index, r),
        r == q.len() && r <= pt.len(),
        q == pt.take(r as int),
    ensures
        word_value(m, args, pt, w) is Some,
{
    reveal(loads);
    reveal(guards_defined);
    reveal(linear_dims_below);
    let (g, t) = choose|g: int, t: int|
        0 <= g < gs.len() && 0 <= t < gs[g].words.len() && #[trigger] gs[g].words[t].1 == w;
    assert(eval_affine(m, args, q, gs[g]) is Some);
    lemma_sum_has(m, args, q, gs[g].words, gs[g].words.len(), t);
    lemma_linear_prefix(args, pt, q, w.index, r);
}

/// A holding fact initializes the word at every point of the view's box.
proof fn lemma_word_guarded(m: Mem, args: Args, v: View, a: MemAssert, w: Word, pt: Point)
    requires
        word_guarded(v, a, w),
        holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty()),
        in_box(args, pt, v.rank, v.bounds),
    ensures
        word_value(m, args, pt, w) is Some,
{
    reveal(box_prefix);
    reveal(loads);
    reveal(guards_defined);
    reveal(holds);
    reveal(in_box);
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion: _ } => {
            lemma_prefix_point(args, v, rank, bounds, pt);
            assert(guards_defined(m, args, pt.take(rank as int), guards));
            lemma_loaded(m, args, guards, w, rank, pt.take(rank as int), pt);
        },
        MemAssert::Distinct { rank, bounds, guards, value: _ } => {
            lemma_prefix_point(args, v, rank, bounds, pt);
            assert(guards_defined(m, args, pt.take(rank as int), guards));
            lemma_loaded(m, args, guards, w, rank, pt.take(rank as int), pt);
        },
        _ => {},
    }
}

/// **The guards evaluate at every point of the box**, at a memory where the facts hold.
pub proof fn lemma_guard_words(
    m: Mem,
    args: Args,
    v: View,
    pre: Seq<MemAssert>,
    ps: Seq<Ivl>,
    pt: Point,
)
    requires
        guard_words_known(v, pre, ps),
        ints_hold(pre, m, args),
        params_in(args, ps),
        in_box(args, pt, v.rank, v.bounds),
    ensures
        guards_defined(m, args, pt, v.guards),
{
    reveal(guard_words_known);
    reveal(ints_in);
    reveal(linear_known);
    reveal(params_in);
    reveal(word_known);
    reveal(word_tabled);
    reveal(guards_defined);
    reveal(holds);
    reveal(in_box);
    lemma_params_ints(args, ps);
    assert forall|g: int| 0 <= g < v.guards.len() implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        v.guards[g],
    )) is Some by {
        let a = v.guards[g];
        lemma_linear_known(args, pt, a.linear, ps.len());
        assert forall|t: int| 0 <= t < a.words.len() implies word_value(
            m,
            args,
            pt,
            (#[trigger] a.words[t]).1,
        ) is Some by {
            let w = v.guards[g].words[t].1;
            assert(word_known(v, pre, ps, w));
            if exists|i: int| 0 <= i < pre.len() && #[trigger] word_guarded(v, pre[i], w) {
                let i = choose|i: int| 0 <= i < pre.len() && #[trigger] word_guarded(v, pre[i], w);
                assert(holds(no_codecs(), m, args, IMap::empty(), pre[i], IMap::empty())) by {
                    reveal(ints_hold);
                }
                lemma_word_guarded(m, args, v, pre[i], w, pt);
            } else {
                let i = choose|i: int|
                    0 <= i < pre.len() && #[trigger] word_tabled(ps, v.bounds, pre[i], w);
                assert(holds(no_codecs(), m, args, IMap::empty(), pre[i], IMap::empty())) by {
                    reveal(ints_hold);
                }
                lemma_word_tabled(m, args, ps, v.bounds, pre[i], w, pt);
            }
        }
        lemma_sum_some(m, args, pt, a.words, a.words.len());
    }
}

// ---------------------------------------------------------------- The checks
/// The term reads coordinates below `r` alone.
pub fn check_dims_below(l: &LinearData, r: u64) -> (ok: bool)
    ensures
        ok ==> linear_dims_below(l.den(), r as nat),
{
    proof {
        reveal(linear_dims_below);
    }
    let ghost d = l.den();
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            d == l.den(),
            forall|t: int|
                0 <= t < i ==> match (#[trigger] d.terms[t]).1 {
                    Var::Dim(x) => x.0 < r,
                    Var::Param(_) => true,
                    Var::ItemDiv(_) | Var::ItemMod(_) => 0 < r,
                },
        decreases l.terms@.len() - i,
    {
        proof {
            reveal(linear_dims_below);
        }
        assert(d.terms[i as int].1 == l.terms@[i as int].1.den());
        let ok = match &l.terms[i].1 {
            VarData::Dim(x) => *x < r,
            VarData::Param(_) => true,
            VarData::ItemDiv(_) | VarData::ItemMod(_) => 0 < r,
        };
        if !ok {
            return false;
        }
        i += 1;
    }
    let mut j: usize = 0;
    while j < l.stride_terms.len()
        invariant
            j <= l.stride_terms@.len(),
            d == l.den(),
            forall|t: int| 0 <= t < j ==> (#[trigger] d.stride_terms[t]).0.0 < r,
        decreases l.stride_terms@.len() - j,
    {
        proof {
            reveal(linear_dims_below);
        }
        assert(d.stride_terms[j as int].0 == DimId(l.stride_terms@[j as int].0 as nat));
        if l.stride_terms[j].0 >= r {
            return false;
        }
        j += 1;
    }
    assert(d.terms.len() == l.terms@.len() && d.stride_terms.len() == l.stride_terms@.len());
    true
}

fn check_box_prefix(v: &ViewData, r: u64, bs: &Vec<LinearData>) -> (ok: bool)
    ensures
        ok ==> box_prefix(v.den(), r as nat, linears_den(bs@)),
{
    proof {
        reveal(box_prefix);
    }
    proof {
        reveal(ViewData::den);
    }
    if r > v.rank || v.bounds.len() as u64 != v.rank || bs.len() as u64 != r {
        return false;
    }
    let mut k: usize = 0;
    while k < bs.len()
        invariant
            k <= bs@.len(),
            bs@.len() == r <= v.rank == v.bounds@.len(),
            forall|i: int|
                0 <= i < k ==> #[trigger] bs@[i].den() == v.bounds@[i].den() && linear_dims_below(
                    bs@[i].den(),
                    r as nat,
                ),
        decreases bs@.len() - k,
    {
        proof {
            reveal(box_prefix);
        }
        if !linear_eq(&bs[k], &v.bounds[k]) {
            return false;
        }
        if !check_dims_below(&bs[k], r) {
            return false;
        }
        k += 1;
    }
    proof {
        let (b, w) = (linears_den(bs@), v.den().bounds);
        assert forall|i: int| 0 <= i < r implies #[trigger] b[i] == w[i] && linear_dims_below(
            b[i],
            r as nat,
        ) by {
            assert(bs@[i].den() == v.bounds@[i].den());
        }
    }
    true
}

fn check_guards_load_word(gs: &Vec<AffineData>, w: &WordData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> loads(affines_den(gs@), w.den()),
{
    proof {
        reveal(loads);
    }
    let mut g: usize = 0;
    while g < gs.len()
        invariant
            g <= gs@.len(),
        decreases gs@.len() - g,
    {
        proof {
            reveal(loads);
        }
        let mut t: usize = 0;
        while t < gs[g].words.len()
            invariant
                g < gs@.len(),
                t <= gs@[g as int].words@.len(),
            decreases gs@[g as int].words@.len() - t,
        {
            proof {
                reveal(loads);
            }
            *steps = steps.saturating_add(1);
            if word_eq(&gs[g].words[t].1, w) {
                proof {
                    let d = affines_den(gs@);
                    assert(d[g as int] == gs@[g as int].den());
                    assert(d[g as int].words[t as int].1 == w.den());
                }
                return true;
            }
            t += 1;
        }
        g += 1;
    }
    false
}

fn check_word_known(
    v: &ViewData,
    ps: &Vec<Ivl>,
    pre: &Vec<AssertData>,
    w: &WordData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> word_known(v.den(), asserts_den(pre@), ps@, w.den()),
{
    proof {
        reveal(word_known);
        reveal(word_tabled);
    }
    proof {
        reveal(ViewData::den);
        reveal(AssertData::den);
    }
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
        decreases pre@.len() - i,
    {
        proof {
            reveal(word_known);
            reveal(word_tabled);
        }
        *steps = steps.saturating_add(1);
        let hit = match &pre[i] {
            AssertData::AllHold { rank, bounds, guards, conclusion: _ } => check_guards_load_word(
                guards,
                w,
                steps,
            ) && check_dims_below(&w.index, *rank) && check_box_prefix(v, *rank, bounds),
            AssertData::Distinct { rank, bounds, guards, value: _ } => check_guards_load_word(
                guards,
                w,
                steps,
            ) && check_dims_below(&w.index, *rank) && check_box_prefix(v, *rank, bounds),
            // An Apart fact bounds no index word: it only says two families of values differ.
            AssertData::Apart { .. } => false,
            AssertData::Stores { .. } => false,
        };
        if hit {
            proof {
                reveal(AssertData::den);
            }
            assert(asserts_den(pre@)[i as int] == pre@[i as int].den());
            assert(word_guarded(v.den(), asserts_den(pre@)[i as int], w.den()));
            return true;
        }
        if check_word_tabled(ps, &v.bounds, &pre[i], w, steps) {
            proof {
                reveal(ViewData::den);
            }
            assert(asserts_den(pre@)[i as int] == pre@[i as int].den());
            assert(word_tabled(ps@, v.den().bounds, asserts_den(pre@)[i as int], w.den()));
            return true;
        }
        i += 1;
    }
    false
}

/// `guard_words_known`, soundly.
pub fn check_guard_words_known(
    v: &ViewData,
    pre: &Vec<AssertData>,
    ps: &Vec<Ivl>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> guard_words_known(v.den(), asserts_den(pre@), ps@),
{
    proof {
        reveal(guard_words_known);
        reveal(linear_known);
        reveal(word_known);
    }
    proof {
        reveal(ViewData::den);
    }
    let ghost (vd, pd) = (v.den(), asserts_den(pre@));
    assert(vd.guards == affines_den(v.guards@));
    let mut g: usize = 0;
    while g < v.guards.len()
        invariant
            g <= v.guards@.len(),
            vd == v.den() && pd == asserts_den(pre@) && vd.guards == affines_den(v.guards@)
                && vd.rank == v.rank as nat,
            forall|h: int|
                0 <= h < g ==> linear_known((#[trigger] vd.guards[h]).linear, vd.rank, ps@.len()),
            forall|h: int, t: int|
                #![trigger vd.guards[h].words[t]]
                0 <= h < g && 0 <= t < vd.guards[h].words.len() ==> word_known(
                    vd,
                    pd,
                    ps@,
                    vd.guards[h].words[t].1,
                ),
        decreases v.guards@.len() - g,
    {
        proof {
            reveal(guard_words_known);
            reveal(linear_known);
            reveal(word_known);
        }
        let a = &v.guards[g];
        let ghost ad = a.den();
        assert(vd.guards[g as int] == ad);
        if !check_linear_known(&a.linear, v.rank, ps.len() as u64) {
            return false;
        }
        let mut t: usize = 0;
        while t < a.words.len()
            invariant
                t <= a.words@.len(),
                ad == a.den(),
                vd == v.den() && pd == asserts_den(pre@),
                forall|s: int| 0 <= s < t ==> word_known(vd, pd, ps@, (#[trigger] ad.words[s]).1),
            decreases a.words@.len() - t,
        {
            proof {
                reveal(guard_words_known);
                reveal(linear_known);
                reveal(word_known);
            }
            if !check_word_known(v, ps, pre, &a.words[t].1, steps) {
                return false;
            }
            assert(ad.words[t as int].1 == a.words@[t as int].1.den());
            t += 1;
        }
        assert(ad.words.len() == a.words@.len());
        g += 1;
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_spec::model::value::WordKindData;

    fn lin(c: i64, ts: &[(i64, u64)]) -> LinearData {
        LinearData {
            constant: c,
            terms: ts.iter().map(|t| (t.0, VarData::Dim(t.1))).collect(),
            stride_terms: vec![],
        }
    }
    /// The slot word of item `t`.
    fn sm() -> WordData {
        WordData {
            buffer: BufferIx(7),
            index: lin(0, &[(1, 0)]),
            kind: WordKindData::I64,
        }
    }
    fn on(l: LinearData, c: i64, w: WordData) -> AffineData {
        AffineData {
            linear: l,
            words: vec![(c, w)],
        }
    }
    /// The served paged KV write: five coordinates, the live guard and the two that pin page and
    /// cached position to the slot.
    fn kv_write() -> ViewData {
        let cell = || CellData {
            buffer: BufferIx(3),
            offset: AffineData {
                linear: lin(0, &[(1024, 3), (64, 4), (2, 2)]),
                words: vec![],
            },
            width: 2,
        };
        ViewData {
            rank: 5,
            bounds: [2, 1, 32, 8, 16].iter().map(|b| lin(*b, &[])).collect(),
            guards: vec![
                on(lin(0, &[]), 1, sm()),
                on(lin(0, &[(-16, 3), (-1, 4)]), 1, sm()),
                on(lin(0, &[(16, 3), (1, 4)]), -1, sm()),
            ],
            cells: vec![cell()],
            write_units: vec![cell()],
            codec: 0,
            lane: lin(0, &[]),
        }
    }
    fn fact(items: i64, guards: Vec<AffineData>) -> Vec<AssertData> {
        vec![AssertData::AllHold {
            rank: 1,
            bounds: vec![lin(items, &[])],
            guards,
            conclusion: on(lin(127, &[]), -1, sm()),
        }]
    }
    fn known(pre: Vec<AssertData>) -> bool {
        check_guard_words_known(&kv_write(), &pre, &vec![], &mut 0)
    }

    #[test]
    fn the_served_write_passes() {
        assert!(known(fact(2, vec![on(lin(0, &[]), 1, sm())])));
    }
    #[test]
    fn a_smaller_box_is_refused() {
        assert!(!known(fact(1, vec![on(lin(0, &[]), 1, sm())])));
    }
    #[test]
    fn a_word_in_the_conclusion_counts_only_without_guards() {
        // `127 - sm[t] >= 0` for every token says that the table is written; over fewer tokens, or
        // only where another word is not negative, it does not say it of every token.
        assert!(known(fact(2, vec![])));
        assert!(!known(fact(1, vec![])));
        assert!(!known(fact(
            2,
            vec![on(
                lin(0, &[]),
                1,
                WordData {
                    buffer: BufferIx(8),
                    ..sm()
                }
            )]
        )));
    }
    #[test]
    fn another_word_in_the_guard_is_refused() {
        assert!(!known(fact(
            2,
            vec![on(
                lin(0, &[]),
                1,
                WordData {
                    buffer: BufferIx(8),
                    ..sm()
                }
            )]
        )));
    }
}
