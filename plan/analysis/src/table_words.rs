//! A fact without guards initializes every table entry its conclusion loads: `0 <= len[s] <= L` for
//! `s < S` says that `len[0..S]` is written, and `T[s] <= T[s + 1]` for `s < S` says it of
//! `T[0..=S]`.
//!
//! So an index word of a view is initialized when such a fact loads its table at entry `x + c`, `x`
//! below the fact's bound, and the word's index less `c` stays below that bound over the view's box
//! (`word_tabled`).
#![allow(
    clippy::question_mark,
    reason = "Verus reads the explicit match; `?` has no specification for Option here"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use crate::guard_words::lemma_sum_has;
use coral_plan_ir::ids::*;
use crate::ranges::*;
use crate::room::*;
use coral_plan_ir::terms::*;
use crate::word_range::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// Entry `dim(0) + c` of the table `w` reads.
// verus-lint: allow(no-new-open-spec): a short term or conjunction the checks read field by field
pub open spec fn entry_at(w: Word, c: int) -> Word {
    Word {
        buffer: w.buffer,
        index: Linear {
            constant: c,
            terms: seq![(1int, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        kind: w.kind,
    }
}

/// `l - c`.
// verus-lint: allow(no-new-open-spec): a short term or conjunction the checks read field by field
pub open spec fn less(l: Linear, c: int) -> Linear {
    Linear { constant: l.constant - c, terms: l.terms, stride_terms: l.stride_terms }
}

/// Fact `a` holds for every `x` below `b`, without guards, and its conclusion loads entry `x + c`
/// of `w`'s table.
#[verifier::opaque]
pub open spec fn table_loads(a: MemAssert, w: Word, c: int, b: Linear) -> bool {
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => rank == 1 && bounds == seq![b]
            && guards.len() == 0 && exists|t: int|
            0 <= t < conclusion.words.len() && (#[trigger] conclusion.words[t]).1 == entry_at(w, c),
        _ => false,
    }
}

/// Fact `a` initializes `w` at every point of the box `bs`.
#[verifier::opaque]
pub open spec fn word_tabled(ps: Seq<Ivl>, bs: Seq<Linear>, a: MemAssert, w: Word) -> bool {
    exists|c: int, b: Linear| #[trigger]
        table_loads(a, w, c, b) && index_below(ps, less(w.index, c), b, bs)
}

// ---------------------------------------------------------------- Proof
/// Entry `x + c`, read at the fact's point `x`.
pub proof fn lemma_entry_index(args: Args, x: int, c: int, w: Word)
    ensures
        eval_linear(args, seq![x], entry_at(w, c).index) == Some(c + x),
{
    reveal(sum_terms);
    reveal(sum_strides);
    reveal(var_val);
    reveal(eval_linear);
    reveal_with_fuel(sum_terms, 2);
    let l = entry_at(w, c).index;
    assert(l.terms[0] == (1int, Var::Dim(DimId(0))));
    assert(var_val(args, seq![x], l.terms[0].1) == Some(x));
    assert(sum_strides(args, seq![x], l.stride_terms, 0) == Some(0int));
}

/// Word `w` at `pt` is entry `x + c` of its table, for `x` the word's index less `c`.
pub proof fn lemma_shifted_word(m: Mem, args: Args, pt: Point, w: Word, c: int)
    requires
        eval_linear(args, pt, less(w.index, c)) is Some,
    ensures
        word_value(m, args, seq![eval_linear(args, pt, less(w.index, c))->Some_0], entry_at(w, c))
            == word_value(m, args, pt, w),
{
    let x = eval_linear(args, pt, less(w.index, c))->Some_0;
    assert(eval_linear(args, pt, w.index) == Some(x + c)) by {
        reveal(eval_linear);
    }
    lemma_entry_index(args, x, c, w);
    reveal(word_value);
    reveal(word_addr);
}

/// **The word has a value** at every point of the box, where the fact holds.
pub proof fn lemma_word_tabled(
    m: Mem,
    args: Args,
    ps: Seq<Ivl>,
    bs: Seq<Linear>,
    a: MemAssert,
    w: Word,
    pt: Point,
)
    requires
        word_tabled(ps, bs, a, w),
        holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty()),
        params_in(args, ps),
        at_box(args, pt, bs),
    ensures
        word_value(m, args, pt, w) is Some,
{
    reveal(index_below);
    reveal(params_in);
    reveal(table_loads);
    reveal(word_tabled);
    let (c, b) = choose|c: int, b: Linear| #[trigger]
        table_loads(a, w, c, b) && index_below(ps, less(w.index, c), b, bs);
    let x = eval_linear(args, pt, less(w.index, c))->Some_0;
    let q = seq![x];
    assert(eval_linear(args, pt, less(w.index, c)) is Some && 0 <= x && eval_linear(
        args,
        q,
        b,
    ) is Some && x < eval_linear(args, q, b)->Some_0);
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert(in_box(args, q, rank, bounds)) by {
                reveal(in_box);
                assert(bounds[0] == b);
            }
            assert(eval_affine(m, args, q, conclusion) is Some) by {
                reveal(holds);
                reveal(guards_hold);
            }
            let t = choose|t: int|
                0 <= t < conclusion.words.len() && (#[trigger] conclusion.words[t]).1 == entry_at(
                    w,
                    c,
                );
            assert(sum_words(m, args, q, conclusion.words, conclusion.words.len()) is Some) by {
                reveal(eval_affine);
            }
            lemma_sum_has(m, args, q, conclusion.words, conclusion.words.len(), t);
            lemma_shifted_word(m, args, pt, w, c);
        },
        _ => {},
    }
}

// ---------------------------------------------------------------- The check
/// A copy of the variable.
pub fn copy_var(v: &VarData) -> (r: VarData)
    ensures
        r.den() == v.den(),
{
    match v {
        VarData::Dim(x) => VarData::Dim(*x),
        VarData::Param(x) => VarData::Param(*x),
        VarData::ItemDiv(x) => VarData::ItemDiv(*x),
        VarData::ItemMod(x) => VarData::ItemMod(*x),
    }
}

/// A copy of the terms.
pub fn copy_terms(s: &Vec<(i64, VarData)>) -> (r: Vec<(i64, VarData)>)
    ensures
        r@.len() == s@.len(),
        forall|i: int|
            0 <= i < s@.len() ==> (#[trigger] r@[i]).0 == s@[i].0 && r@[i].1.den() == s@[i].1.den(),
{
    let mut r: Vec<(i64, VarData)> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            r@.len() == i,
            forall|k: int|
                0 <= k < i ==> (#[trigger] r@[k]).0 == s@[k].0 && r@[k].1.den() == s@[k].1.den(),
        decreases s@.len() - i,
    {
        r.push((s[i].0, copy_var(&s[i].1)));
        i += 1;
    }
    r
}

/// A copy of a term.
pub fn copy_linear(l: &LinearData) -> (r: LinearData)
    ensures
        r.den() == l.den(),
{
    let mut ss: Vec<(u64, u64)> = Vec::new();
    let mut i: usize = 0;
    while i < l.stride_terms.len()
        invariant
            i <= l.stride_terms@.len(),
            ss@ == l.stride_terms@.take(i as int),
        decreases l.stride_terms@.len() - i,
    {
        ss.push(l.stride_terms[i]);
        i += 1;
        assert(ss@ =~= l.stride_terms@.take(i as int));
    }
    assert(ss@ =~= l.stride_terms@);
    let r = LinearData { constant: l.constant, terms: copy_terms(&l.terms), stride_terms: ss };
    proof {
        assert(r.den().terms =~= l.den().terms) by {
            assert forall|x: int| 0 <= x < r.den().terms.len() implies r.den().terms[x]
                == l.den().terms[x] by {
                assert(r.terms@[x].0 == l.terms@[x].0 && r.terms@[x].1.den()
                    == l.terms@[x].1.den());
            }
        }
    }
    r
}

/// `l - c`, when it fits and `l` has no runtime stride.
fn subtract_constant(l: &LinearData, c: i64) -> (r: Option<LinearData>)
    ensures
        r matches Some(s) ==> s.den() == less(l.den(), c as int),
{
    let k = match l.constant.checked_sub(c) {
        Some(k) => k,
        None => return None,
    };
    if !l.stride_terms.is_empty() {
        return None;
    }
    let s = LinearData { constant: k, terms: copy_terms(&l.terms), stride_terms: Vec::new() };
    proof {
        let (a, b) = (s.den(), less(l.den(), c as int));
        assert(a.terms =~= b.terms) by {
            assert forall|i: int| 0 <= i < a.terms.len() implies a.terms[i] == b.terms[i] by {
                assert(s.terms@[i].0 == l.terms@[i].0 && s.terms@[i].1.den()
                    == l.terms@[i].1.den());
            }
        }
        assert(a.stride_terms =~= b.stride_terms);
    }
    Some(s)
}

/// `index_below` for `l - c`, soundly: a table that starts at entry `c` of its buffer.
pub fn check_shifted_index_below(
    ps: &Vec<Ivl>,
    l: &LinearData,
    c: i64,
    b: &LinearData,
    bs: &Vec<LinearData>,
) -> (ok: bool)
    ensures
        ok ==> index_below(ps@, less(l.den(), c as int), b.den(), linears_den(bs@)),
{
    if c == 0 {
        assert(less(l.den(), 0) == l.den());
        return check_index_below(ps, l, b, bs);
    }
    match subtract_constant(l, c) {
        Some(s) => check_index_below(ps, &s, b, bs),
        None => false,
    }
}

/// `e` is entry `dim(0) + c` of `w`'s table: its `c`.
pub fn entry_shift(e: &WordData, w: &WordData) -> (r: Option<i64>)
    ensures
        r matches Some(c) ==> e.den() == entry_at(w.den(), c as int),
{
    if e.buffer.0 != w.buffer.0 || !kind_eq(&e.kind, &w.kind) || e.index.terms.len() != 1
        || !e.index.stride_terms.is_empty() || e.index.terms[0].0 != 1 {
        return None;
    }
    let first = match &e.index.terms[0].1 {
        VarData::Dim(d) => *d == 0,
        _ => false,
    };
    if !first {
        return None;
    }
    proof {
        let (a, b) = (e.den().index, entry_at(w.den(), e.index.constant as int).index);
        assert(a.terms =~= b.terms);
        assert(a.stride_terms =~= b.stride_terms);
    }
    Some(e.index.constant)
}

/// `word_tabled`, soundly.
pub fn check_word_tabled(
    ps: &Vec<Ivl>,
    bs: &Vec<LinearData>,
    a: &AssertData,
    w: &WordData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> word_tabled(ps@, linears_den(bs@), a.den(), w.den()),
{
    proof {
        reveal(table_loads);
        reveal(word_tabled);
    }
    match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            if *rank != 1 || bounds.len() != 1 || !guards.is_empty() {
                return false;
            }
            let ghost cd = conclusion.den();
            let mut t: usize = 0;
            while t < conclusion.words.len()
                invariant
                    t <= conclusion.words@.len(),
                    cd == conclusion.den(),
                    *a == (AssertData::AllHold {
                        rank: *rank,
                        bounds: *bounds,
                        guards: *guards,
                        conclusion: *conclusion,
                    }),
                    *rank == 1 && bounds@.len() == 1 && guards@.len() == 0,
                decreases conclusion.words@.len() - t,
            {
                proof {
                    reveal(table_loads);
                    reveal(word_tabled);
                }
                *steps = steps.saturating_add(1);
                if let Some(c) = entry_shift(&conclusion.words[t].1, w) {
                    if check_shifted_index_below(ps, &w.index, c, &bounds[0], bs) {
                        proof {
                            reveal(AssertData::den);
                            let b = bounds@[0].den();
                            assert(linears_den(bounds@) =~= seq![b]);
                            assert(cd.words[t as int].1 == conclusion.words@[t as int].1.den());
                            assert(table_loads(a.den(), w.den(), c as int, b));
                        }
                        return true;
                    }
                }
                t += 1;
            }
            false
        },
        _ => false,
    }
}

} // verus!
