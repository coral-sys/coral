//! Rows of a store past the live requests.
//!
//! A launch finds the rows of a store by the words of a table: `each` words for each of `most`
//! requests. A kernel looks at the words of all of them, a contract speaks of the live ones alone.
//! So a contract is refused unless its facts say that the words past the live requests are 0: row 0
//! is nobody's.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// A table that names rows of a store: from word `from` on `each` words for each of `most`
/// requests, of which `live` counts the live ones.
pub(crate) struct RowTable {
    /// The table.
    pub buffer: BufferIx,
    /// The kind of its words.
    pub kind: WordKindData,
    /// Its first word.
    pub from: u64,
    /// The live requests.
    pub live: ParamIx,
    /// The words of a request.
    pub each: u64,
    /// The requests that a launch looks at.
    pub most: u64,
}

/// The index `Dim(0)`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn first_dim() -> Linear {
    Linear { constant: 0, terms: seq![(1int, Var::Dim(DimId(0)))], stride_terms: Seq::empty() }
}

/// Word `x` of the table, counted from its first.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn word_at(m: Mem, args: Args, t: RowTable, x: int) -> Option<int> {
    word_value(
        m,
        args,
        seq![t.from + x],
        Word { buffer: BufferId(t.buffer.0 as nat), index: first_dim(), kind: t.kind.den() },
    )
}

/// **Every word past the live requests is 0.**
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn zero_past_live(m: Mem, args: Args, t: RowTable) -> bool {
    let live = ParamId(t.live.0 as nat);
    args.ints.contains_key(live) ==> forall|x: int|
        0 <= x && t.each * args.ints[live] <= x < t.each * t.most ==> #[trigger] word_at(
            m,
            args,
            t,
            x,
        ) == Some(0int)
}

/// A linear term without strides.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn sum_of(constant: int, terms: Seq<(int, Var)>) -> Linear {
    Linear { constant, terms, stride_terms: Seq::empty() }
}

/// The value of a constant.
pub(crate) proof fn lemma_eval_none(args: Args, pt: Point, constant: int)
    ensures
        eval_linear(args, pt, sum_of(constant, Seq::empty())) == Some(constant),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// The value of a sum of one term.
pub(crate) proof fn lemma_eval_one(args: Args, pt: Point, constant: int, a: (int, Var))
    requires
        var_val(args, pt, a.1) is Some,
    ensures
        eval_linear(args, pt, sum_of(constant, seq![a])) == Some(
            constant + a.0 * var_val(args, pt, a.1)->0,
        ),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
}

/// The value of a sum of two terms.
pub(crate) proof fn lemma_eval_two(
    args: Args,
    pt: Point,
    constant: int,
    a: (int, Var),
    b: (int, Var),
)
    requires
        var_val(args, pt, a.1) is Some,
        var_val(args, pt, b.1) is Some,
    ensures
        eval_linear(args, pt, sum_of(constant, seq![a, b])) == Some(
            constant + a.0 * var_val(args, pt, a.1)->0 + b.0 * var_val(args, pt, b.1)->0,
        ),
{
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
}

/// Words alone, each so many times.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn words_alone(words: Seq<(int, Word)>) -> Affine {
    Affine { linear: sum_of(0, Seq::empty()), words }
}

/// The value of one word, so many times.
pub(crate) proof fn lemma_eval_word(m: Mem, args: Args, pt: Point, w: (int, Word))
    ensures
        eval_affine(m, args, pt, words_alone(seq![w])) == match word_value(m, args, pt, w.1) {
            Some(x) => Some(w.0 * x),
            None => None::<int>,
        },
{
    reveal_with_fuel(sum_words, 2);
    lemma_eval_none(args, pt, 0);
}

/// The value of two words, each so many times.
pub(crate) proof fn lemma_eval_words(m: Mem, args: Args, pt: Point, v: (int, Word), w: (int, Word))
    ensures
        eval_affine(m, args, pt, words_alone(seq![v, w])) == match (
            word_value(m, args, pt, v.1),
            word_value(m, args, pt, w.1),
        ) {
            (Some(x), Some(y)) => Some(v.0 * x + w.0 * y),
            _ => None::<int>,
        },
{
    hide(word_value);
    hide(eval_linear);
    lemma_eval_none(args, pt, 0);
    let ws = seq![v, w];
    assert(ws[0] == v && ws[1] == w);
    assert(sum_words(m, args, pt, ws, 0) == Some(0int));
    assert(sum_words(m, args, pt, ws, 1) == match word_value(m, args, pt, v.1) {
        Some(x) => Some(v.0 * x),
        None => None::<int>,
    });
}

/// What the fact `a`, which has no guard, says at a point of its box.
pub(crate) proof fn lemma_holds_at(m: Mem, args: Args, a: MemAssert, pt: Point)
    requires
        holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty()),
        a is AllHold,
        a->AllHold_guards == Seq::<Affine>::empty(),
        in_box(args, pt, a->AllHold_rank, a->AllHold_bounds),
    ensures
        eval_affine(m, args, pt, a->AllHold_conclusion) is Some,
        eval_affine(m, args, pt, a->AllHold_conclusion)->0 >= 0,
{
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert(in_box(args, pt, rank, bounds));
            assert(guards_hold(m, args, pt, guards)) by {
                reveal(guards_hold);
            }
            assert(eval_affine(m, args, pt, conclusion) is Some && eval_affine(
                m,
                args,
                pt,
                conclusion,
            )->0 >= 0) by {
                reveal(holds);
                reveal(guards_hold);
            }
        },
        _ => {},
    }
}

/// The box of the words past the live requests, counted from the first of them.
spec fn past_bound(t: RowTable) -> Linear {
    sum_of(t.each * t.most, seq![(-(t.each as int), Var::Param(ParamId(t.live.0 as nat)))])
}

/// The index of such a word.
spec fn past_index(t: RowTable) -> Linear {
    sum_of(
        t.from as int,
        seq![(1int, Var::Dim(DimId(0))), (t.each as int, Var::Param(ParamId(t.live.0 as nat)))],
    )
}

/// A word past the live requests.
spec fn past_word(t: RowTable) -> Word {
    Word { buffer: BufferId(t.buffer.0 as nat), index: past_index(t), kind: t.kind.den() }
}

/// The fact that `sign` times each word past the live requests is 0 or more.
spec fn past_fact(t: RowTable, sign: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![past_bound(t)],
        guards: Seq::empty(),
        conclusion: words_alone(seq![(sign, past_word(t))]),
    }
}

/// What such a fact says of word `x`.
proof fn lemma_past_fact(m: Mem, args: Args, t: RowTable, sign: int, x: int)
    requires
        holds(no_codecs(), m, args, IMap::empty(), past_fact(t, sign), IMap::empty()),
        args.ints.contains_key(ParamId(t.live.0 as nat)),
        t.each * args.ints[ParamId(t.live.0 as nat)] <= x < t.each * t.most,
    ensures
        word_at(m, args, t, x) is Some,
        sign * word_at(m, args, t, x)->0 >= 0,
{
    let param = Var::Param(ParamId(t.live.0 as nat));
    let live = args.ints[ParamId(t.live.0 as nat)];
    let pt: Point = seq![x - t.each * live];
    lemma_eval_one(args, pt, t.each * t.most, (-(t.each as int), param));
    lemma_mul_unary_negation(t.each as int, live);
    assert(in_box(args, pt, 1, seq![past_bound(t)]));
    lemma_eval_two(args, pt, t.from as int, (1int, Var::Dim(DimId(0))), (t.each as int, param));
    assert(first_dim() == sum_of(0, seq![(1int, Var::Dim(DimId(0)))]));
    lemma_eval_one(args, seq![t.from + x], 0, (1int, Var::Dim(DimId(0))));
    assert(eval_linear(args, pt, past_index(t)) == Some(t.from + x));
    assert(eval_linear(args, seq![t.from + x], first_dim()) == Some(t.from + x));
    assert(word_value(m, args, pt, past_word(t)) == word_at(m, args, t, x));
    lemma_eval_word(m, args, pt, (sign, past_word(t)));
    lemma_holds_at(m, args, past_fact(t, sign), pt);
}

/// The two facts together say that every word past the live requests is 0.
proof fn lemma_zero(m: Mem, args: Args, t: RowTable)
    requires
        holds(no_codecs(), m, args, IMap::empty(), past_fact(t, 1), IMap::empty()),
        holds(no_codecs(), m, args, IMap::empty(), past_fact(t, -1), IMap::empty()),
    ensures
        zero_past_live(m, args, t),
{
    reveal(zero_past_live);
    let live = ParamId(t.live.0 as nat);
    if args.ints.contains_key(live) {
        assert forall|x: int|
            0 <= x && t.each * args.ints[live] <= x < t.each * t.most implies #[trigger] word_at(
            m,
            args,
            t,
            x,
        ) == Some(0int) by {
            lemma_past_fact(m, args, t, 1, x);
            lemma_past_fact(m, args, t, -1, x);
        }
    }
}

/// What `terms` denote.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn terms_den(terms: Seq<(i64, VarData)>) -> Seq<(int, Var)> {
    Seq::new(terms.len(), |k: int| (terms[k].0 as int, terms[k].1.den()))
}

/// Whether `l` is `constant` and `terms`, and nothing else.
pub(crate) fn is_linear(l: &LinearData, constant: i64, terms: &[(i64, VarData)]) -> (r: bool)
    ensures
        r ==> l.den() == sum_of(constant as int, terms_den(terms@)),
{
    if l.constant != constant || !l.stride_terms.is_empty() || l.terms.len() != terms.len() {
        return false;
    }
    for i in 0..terms.len()
        invariant
            l.terms@.len() == terms@.len(),
            forall|k: int|
                #![trigger l.terms@[k]]
                0 <= k < i ==> l.terms@[k].0 == terms@[k].0 && l.terms@[k].1.den()
                    == terms@[k].1.den(),
    {
        if l.terms[i].0 != terms[i].0 || !same_var(&l.terms[i].1, &terms[i].1) {
            return false;
        }
    }
    proof {
        assert(l.den().terms =~= terms_den(terms@));
        assert(l.den().stride_terms =~= Seq::empty());
    }
    true
}

/// Whether both are one variable.
fn same_var(a: &VarData, b: &VarData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    match (a, b) {
        (VarData::Dim(a), VarData::Dim(b)) => *a == *b,
        (VarData::Param(a), VarData::Param(b)) => a.0 == b.0,
        (VarData::ItemDiv(a), VarData::ItemDiv(b)) => *a == *b,
        (VarData::ItemMod(a), VarData::ItemMod(b)) => *a == *b,
        _ => false,
    }
}

/// Whether both are one kind.
pub(crate) fn same_kind(a: &WordKindData, b: &WordKindData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    match (a, b) {
        (WordKindData::U8, WordKindData::U8)
        | (WordKindData::U32, WordKindData::U32)
        | (WordKindData::I32, WordKindData::I32)
        | (WordKindData::U64, WordKindData::U64)
        | (WordKindData::I64, WordKindData::I64) => true,
        _ => false,
    }
}

/// Whether `f` is [`past_fact`] of `t` with `sign`, 1 or -1.
fn is_past_fact(f: &AssertData, t: &RowTable, sign: i64) -> (r: bool)
    ensures
        r ==> f.den() == past_fact(*t, sign as int),
{
    let AssertData::AllHold { rank, bounds, guards, conclusion } = f else {
        return false;
    };
    let Some(all) = t.each.checked_mul(t.most) else {
        return false;
    };
    if t.from > 0x7fff_ffff_ffff_ffff || t.each > 0x7fff_ffff_ffff_ffff || all
        > 0x7fff_ffff_ffff_ffff {
        return false;
    }
    let each = t.each as i64;
    if *rank != 1 || bounds.len() != 1 || !guards.is_empty() || conclusion.words.len() != 1 {
        return false;
    }
    let (by, word) = &conclusion.words[0];
    let to = [(-each, VarData::Param(ParamIx(t.live.0)))];
    let at = [(1, VarData::Dim(0)), (each, VarData::Param(ParamIx(t.live.0)))];
    let r = is_linear(&bounds[0], all as i64, &to) && is_linear(&conclusion.linear, 0, &[]) && *by
        == sign && word.buffer.0 == t.buffer.0 && same_kind(&word.kind, &t.kind) && is_linear(
        &word.index,
        t.from as i64,
        &at,
    );
    proof {
        if r {
            reveal(AssertData::den);
            assert(terms_den(to@) =~= past_bound(*t).terms);
            assert(terms_den(at@) =~= past_index(*t).terms);
            assert(linears_den(bounds@) =~= seq![past_bound(*t)]);
            assert(affines_den(guards@) =~= Seq::empty());
            assert(word.den() == past_word(*t));
            assert(conclusion.den().words =~= seq![(sign as int, past_word(*t))]);
            assert(conclusion.den().linear.terms =~= Seq::empty());
        }
    }
    r
}

/// Whether the facts `all` say that every word of `t` past the live requests is 0.
pub(crate) fn says_zero_past_live(all: &Vec<AssertData>, t: &RowTable) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(asserts_den(all@), m, args) ==> zero_past_live(m, args, *t),
{
    let (mut above, mut below) = (None::<usize>, None::<usize>);
    for i in 0..all.len()
        invariant
            above matches Some(k) ==> k < all@.len() && all@[k as int].den() == past_fact(*t, 1),
            below matches Some(k) ==> k < all@.len() && all@[k as int].den() == past_fact(*t, -1),
    {
        if is_past_fact(&all[i], t, 1) {
            above = Some(i);
        }
        if is_past_fact(&all[i], t, -1) {
            below = Some(i);
        }
    }
    let (Some(a), Some(b)) = (above, below) else {
        return false;
    };
    proof {
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(asserts_den(all@), m, args) implies zero_past_live(m, args, *t) by {
            let of = asserts_den(all@);
            assert(of[a as int] == past_fact(*t, 1));
            assert(of[b as int] == past_fact(*t, -1));
            lemma_zero(m, args, *t);
        }
    }
    true
}

} // verus!
