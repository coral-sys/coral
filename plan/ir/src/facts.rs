//! Small readers and builders that the paged checks share: a term or a word of one shape, the
//! listed integer facts of an event, and what such a fact gives at one point.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::place::*;
use crate::terms::*;
use crate::data::*;
use crate::ids::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Where a term, a word or a fact is read: the memory, the launch's arguments and the point.
pub ghost struct At {
    /// The memory.
    pub m: Mem,
    /// The launch's arguments.
    pub args: Args,
    /// The point.
    pub pt: Point,
}

/// `0`, as a term.
// verus-lint: allow(no-new-open-spec): a term the checks build and compare field by field
pub open spec fn lin_c(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// `1 * dim(r)`: the page dim of a rank-`r` view's facts.
// verus-lint: allow(no-new-open-spec): a term the checks build and compare field by field
pub open spec fn q_lin(r: nat) -> Linear {
    Linear { constant: 0, terms: seq![(1int, Var::Dim(DimId(r)))], stride_terms: Seq::empty() }
}

/// `c + k * w`.
// verus-lint: allow(no-new-open-spec): a term the checks build and compare field by field
pub open spec fn one_word(c: int, k: int, w: Word) -> Affine {
    Affine { linear: lin_c(c), words: seq![(k, w)] }
}

/// A fact over the view's box: `c >= 0` wherever the view's guards hold.
// verus-lint: allow(no-new-open-spec): a fact the checks build and compare field by field
pub open spec fn box_fact(v: View, c: Affine) -> MemAssert {
    MemAssert::AllHold { rank: v.rank, bounds: v.bounds, guards: v.guards, conclusion: c }
}

/// `l` is the constant `c`.
pub fn check_is_constant_linear(l: &LinearData, c: i128) -> (r: bool)
    ensures
        r ==> l.den() == lin_c(c as int),
{
    if l.constant as i128 == c && l.terms.is_empty() && l.stride_terms.is_empty() {
        proof {
            assert(l.den().terms =~= Seq::<(int, Var)>::empty());
            assert(l.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
        }
        true
    } else {
        false
    }
}

/// The two words denote the same core word.
pub fn word_eq(a: &WordData, b: &WordData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    a.buffer.0 == b.buffer.0 && linear_eq(&a.index, &b.index) && kind_eq(&a.kind, &b.kind)
}

/// `a` is `c + k * w`.
pub fn one_word_is(a: &AffineData, c: i128, k: i64, w: &WordData) -> (r: bool)
    ensures
        r ==> a.den() == one_word(c as int, k as int, w.den()),
{
    if check_is_constant_linear(&a.linear, c) && a.words.len() == 1 && a.words[0].0 == k && word_eq(
        &a.words[0].1,
        w,
    ) {
        proof {
            assert(a.den().words =~= one_word(c as int, k as int, w.den()).words);
        }
        true
    } else {
        false
    }
}

/// The first bounds and guards of the two lists are the view's: a prefix compare, so the lists may
/// be longer. For equality the caller compares the lengths too (`box_fact_is`).
pub fn bounds_guards_eq(bs: &Vec<LinearData>, gs: &Vec<AffineData>, v: &ViewData) -> (r: bool)
    ensures
        r ==> bs@.len() >= v.bounds@.len() && gs@.len() >= v.guards@.len() && (forall|k: int|
            0 <= k < v.bounds@.len() ==> #[trigger] linears_den(bs@)[k] == linears_den(
                v.bounds@,
            )[k]) && (forall|k: int|
            0 <= k < v.guards@.len() ==> #[trigger] affines_den(gs@)[k] == affines_den(
                v.guards@,
            )[k]),
{
    if bs.len() < v.bounds.len() || gs.len() < v.guards.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < v.bounds.len()
        invariant
            bs@.len() >= v.bounds@.len(),
            k <= v.bounds@.len(),
            forall|j: int|
                0 <= j < k ==> #[trigger] linears_den(bs@)[j] == linears_den(v.bounds@)[j],
        decreases v.bounds@.len() - k,
    {
        if !linear_eq(&bs[k], &v.bounds[k]) {
            return false;
        }
        k += 1;
    }
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            gs@.len() >= v.guards@.len(),
            k <= v.guards@.len(),
            forall|j: int|
                0 <= j < k ==> #[trigger] affines_den(gs@)[j] == affines_den(v.guards@)[j],
        decreases v.guards@.len() - k,
    {
        if !affine_eq(&gs[k], &v.guards[k]) {
            return false;
        }
        k += 1;
    }
    true
}

/// `f` is the box fact `c + k * pw >= 0` of view `v`.
pub fn box_fact_is(f: &AssertData, v: &ViewData, pw: &WordData, c: i128, k: i64) -> (r: bool)
    ensures
        r ==> f.den() == box_fact(v.den(), one_word(c as int, k as int, pw.den())),
{
    proof {
        reveal(AssertData::den);
        reveal(ViewData::den);
    }
    match f {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            if *rank != v.rank || bounds.len() != v.bounds.len() || guards.len() != v.guards.len() {
                return false;
            }
            if !bounds_guards_eq(bounds, guards, v) || !one_word_is(conclusion, c, k, pw) {
                return false;
            }
            proof {
                assert(linears_den(bounds@) =~= linears_den(v.bounds@));
                assert(affines_den(guards@) =~= affines_den(v.guards@));
            }
            true
        },
        _ => false,
    }
}

/// The integer fact `a` holds at memory `m`.
// verus-lint: allow(no-new-open-spec): a short name for the core's holds on an integer fact; callers read it as that
pub open spec fn fact_holds(m: Mem, args: Args, a: MemAssert) -> bool {
    holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty())
}

/// The unit's integer facts at its entry: what its first event assumes.
// verus-lint: allow(no-new-open-spec): a short name for the first event's facts
pub open spec fn entry_facts(es: Seq<EventData>) -> Seq<AssertData> {
    es[0].int_pre@
}

/// A fact of the list, at the memory where the list holds.
pub proof fn lemma_listed_fact(m: Mem, args: Args, pre: Seq<AssertData>, a: MemAssert)
    requires
        ints_hold(asserts_den(pre), m, args),
        has_fact(pre, a),
    ensures
        fact_holds(m, args, a),
{
    reveal(has_fact);
    reveal(ints_hold);
    let i = choose|i: int| 0 <= i < pre.len() && #[trigger] pre[i].den() == a;
    assert(asserts_den(pre)[i] == a);
}

/// The target's keys load no word.
// verus-lint: allow(no-new-open-spec): three field tests; callers read them
pub open spec fn target_free(t: TargetName) -> bool {
    t.group.words.len() == 0 && t.index.words.len() == 0 && t.element.words.len() == 0
}

/// Buffers `x` and `y` share no tile.
pub fn check_tiles_apart(f: &FrameData, x: u64, y: u64) -> (ok: bool)
    ensures
        ok ==> tiles_apart(f.den(), BufferId(x as nat), BufferId(y as nat)),
{
    proof {
        reveal(FrameData::den);
    }
    if x >= f.buffers.len() as u64 || y >= f.buffers.len() as u64 {
        return false;
    }
    let (a, c) = (&f.buffers[x as usize], &f.buffers[y as usize]);
    proof {
        assert(f.den().buffers[BufferId(x as nat)] == f.buffers@[x as int].den());
        assert(f.den().buffers[BufferId(y as nat)] == f.buffers@[y as int].den());
        assert(a.alloc != c.alloc ==> AllocId(a.alloc as nat) != AllocId(c.alloc as nat));
    }
    a.alloc != c.alloc || (a.first <= u64::MAX - a.count && a.first + a.count <= c.first) || (
    c.first <= u64::MAX - c.count && c.first + c.count <= a.first)
}

/// `pre` has the fact `a`.
#[verifier::opaque]
pub open spec fn has_fact(pre: Seq<AssertData>, a: MemAssert) -> bool {
    exists|i: int| 0 <= i < pre.len() && #[trigger] pre[i].den() == a
}

/// Some fact is `c + k * w >= 0` over the view's box.
pub fn check_has_word_fact(
    pre: &Vec<AssertData>,
    v: &ViewData,
    w: &WordData,
    c: i128,
    k: i64,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> has_fact(pre@, box_fact(v.den(), one_word(c as int, k as int, w.den()))),
{
    proof {
        reveal(has_fact);
    }
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
        decreases pre@.len() - i,
    {
        proof {
            reveal(has_fact);
        }
        *steps = steps.saturating_add(1);
        if box_fact_is(&pre[i], v, w, c, k) {
            assert(pre@[i as int].den() == box_fact(
                v.den(),
                one_word(c as int, k as int, w.den()),
            ));
            return true;
        }
        i += 1;
    }
    false
}

/// An `AllHold` fact, at a point of its box where its guards hold.
pub proof fn lemma_all_hold(m: Mem, args: Args, a: MemAssert, pt: Point)
    requires
        a is AllHold,
        holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty()),
        in_box(args, pt, a->AllHold_rank, a->AllHold_bounds),
        guards_hold(m, args, pt, a->AllHold_guards),
    ensures
        eval_affine(m, args, pt, a->AllHold_conclusion) is Some,
        eval_affine(m, args, pt, a->AllHold_conclusion)->Some_0 >= 0,
{
    reveal(guards_defined);
    reveal(guards_hold);
    reveal(holds);
    reveal(in_box);
    reveal(sum_words);
    match a {
        MemAssert::AllHold { rank: r, bounds: b, guards: g, conclusion: c } => {
            assert(in_box(args, pt, r, b));
        },
        _ => {},
    }
}

/// A fact of the event's `int_pre`, at a point of the view.
pub proof fn lemma_fact_at(at: At, pre: Seq<AssertData>, v: View, c: int, k: int, w: Word)
    requires
        ints_hold(asserts_den(pre), at.m, at.args),
        has_fact(pre, box_fact(v, one_word(c, k, w))),
        point_ok(at.m, at.args, v, at.pt),
    ensures
        word_value(at.m, at.args, at.pt, w) matches Some(y) && c + k * y >= 0,
{
    reveal(has_fact);
    let At { m, args, pt } = at;
    reveal(holds);
    reveal(ints_hold);
    let a = box_fact(v, one_word(c, k, w));
    let i = choose|i: int| 0 <= i < pre.len() && #[trigger] pre[i].den() == a;
    assert(asserts_den(pre)[i] == a);
    assert(holds(no_codecs(), m, args, IMap::empty(), asserts_den(pre)[i], IMap::empty()));
    assert(holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty()));
    lemma_all_hold(m, args, a, pt);
    lemma_word_term(m, args, pt, c, k, w);
}

/// `c + k * w` evaluates through the word.
pub proof fn lemma_word_term(m: Mem, args: Args, pt: Point, c: int, k: int, w: Word)
    ensures
        eval_affine(m, args, pt, one_word(c, k, w)) == match word_value(m, args, pt, w) {
            Some(y) => Some(c + k * y),
            None => None::<int>,
        },
{
    reveal(sum_strides);
    reveal(sum_terms);
    reveal(sum_words);
    let a = one_word(c, k, w);
    assert(sum_terms(args, pt, a.linear.terms, 0) == Some(0int));
    assert(sum_strides(args, pt, a.linear.stride_terms, 0) == Some(0int));
    reveal_with_fuel(sum_words, 2);
}

/// An event's parts, denoted one by one.
pub proof fn lemma_event_den(e: EventData)
    ensures
        e.den().launches.len() == e.launches@.len(),
        forall|i: int|
            0 <= i < e.launches@.len() ==> #[trigger] e.den().launches[i] == e.launches@[i].den(),
        e.den().reads == views_den(e.reads@),
        e.den().writes == views_den(e.writes@),
        e.den().int_pre == asserts_den(e.int_pre@),
        e.den().int_post == asserts_den(e.int_post@),
{
    reveal(EventData::den);
}

/// A launch's parts, denoted one by one.
pub proof fn lemma_launch_den(l: LaunchData)
    ensures
        l.den().device == DeviceId(l.device as nat),
        l.den().peer == (match l.peer {
            Some(p) => Some(DeviceId(p as nat)),
            None => None,
        }),
        l.den().digest == l.digest@,
{
    reveal(LaunchData::den);
}

/// The 32-bit word at index `d0` of buffer `b`, as the core reads it.
// verus-lint: allow(no-new-open-spec): the meaning of `words_equal`'s words; the fill kernel and the upload check unfold it
pub open spec fn word_d0_den(b: BufferIx) -> Word {
    Word {
        buffer: BufferId(b.0 as nat),
        index: Linear {
            constant: 0,
            terms: seq![(1int, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        kind: WordKind::I32,
    }
}

/// For each `d0` below `n`, word `d0` of buffer `x` less word `d0` of buffer `y` is at least 0, as
/// the core reads it.
// verus-lint: allow(no-new-open-spec): the meaning of `words_equal`'s facts; the fill kernel and the upload check unfold it
pub open spec fn pair_den(x: BufferIx, y: BufferIx, n: int) -> MemAssert {
    let conclusion = Affine {
        linear: const_linear(0),
        words: seq![(1int, word_d0_den(x)), (-1int, word_d0_den(y))],
    };
    MemAssert::AllHold { rank: 1, bounds: seq![const_linear(n)], guards: Seq::empty(), conclusion }
}

/// The constant `c`, as the core reads a linear form.
// verus-lint: allow(no-new-open-spec): names one record; `pair_den` unfolds through it
pub open spec fn const_linear(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

} // verus!
