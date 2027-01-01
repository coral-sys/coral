//! Sums in one form: like terms are one, in one order, and none is 0 for a known reason. That a sum
//! keeps its value is proved ([`gathered`]). That equal sums come out equal is not, and nothing
//! false can follow from it: two forms that differ are refused.
use super::view::Not;
use coral_plan_schema::data::{AffineWire, LinearWire, VarWire, WordKindWire, WordWire};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::sums::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::{Var, Word};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// The refusal of a sum that no word holds.
fn too_large() -> Not {
    "a number of more than 64 bits"
}

/// What a sum adds up, each with a factor.
pub(crate) trait Term: Sized {
    /// What it is to the core.
    type Is;

    /// The same.
    spec fn is(&self) -> Self::Is;

    /// `x` is 0 wherever the coordinates that `zero` names are.
    spec fn is_zero(x: Self::Is, zero: Seq<bool>) -> bool;

    /// The two are one term.
    fn same(&self, other: &Self) -> (r: bool)
        ensures
            r ==> self.is() == other.is(),
    ;

    /// It stands before the other in a list. Any order that is one will do.
    fn before(&self, other: &Self) -> bool;

    /// One more of it.
    fn copy(&self) -> (r: Self)
        ensures
            r.is() == self.is(),
    ;

    /// It adds nothing where the coordinates that `zero` names are 0.
    fn adds_nothing(&self, zero: &[bool]) -> (r: bool)
        ensures
            r ==> Self::is_zero(self.is(), zero@),
    ;
}

/// The terms as the core has them.
pub(crate) open spec fn terms_in<T: Term>(ts: Seq<(i64, T)>) -> Seq<(int, T::Is)> {
    ts.map_values(|t: (i64, T)| (t.0 as int, t.1.is()))
}

/// The values under which the terms that `zero` leaves out are 0.
#[verifier::opaque]
pub(crate) open spec fn fits_zero<T: Term>(
    zero: Seq<bool>,
    val: spec_fn(T::Is) -> Option<int>,
) -> bool {
    forall|x: T::Is| #[trigger] T::is_zero(x, zero) && val(x) is Some ==> val(x) == Some(0int)
}

/// **`out` is worth what `ts` is**: under each value of the terms that has the left-out ones 0, and
/// under which every term has one.
#[verifier::opaque]
pub(crate) open spec fn worth_the_same<T: Term>(
    ts: Seq<(int, T::Is)>,
    out: Seq<(int, T::Is)>,
    zero: Seq<bool>,
) -> bool {
    forall|val: spec_fn(T::Is) -> Option<int>| #[trigger]
        fits_zero::<T>(zero, val) && all_valued(ts, val) ==> all_valued(out, val) && total(out, val)
            == total(ts, val)
}

/// The list `now` is worth what `was` is, and `one` more: a factor and a term.
#[verifier::opaque]
spec fn worth_one_more<I>(was: Seq<(int, I)>, now: Seq<(int, I)>, one: (int, I)) -> bool {
    forall|val: spec_fn(I) -> Option<int>| #[trigger]
        all_valued(was, val) && val(one.1) is Some ==> all_valued(now, val) && total(now, val)
            == total(was, val) + one.0 * val(one.1)->0
}

/// Puts `n` times `x` into the list at its place, or adds it to the same term there.
fn put<T: Term>(out: &mut Vec<(i64, T)>, n: i64, x: T) -> (r: Result<(), Not>)
    ensures
        r is Ok ==> worth_one_more(terms_in(old(out)@), terms_in(final(out)@), (n as int, x.is())),
{
    let mut i = 0;
    while i < out.len() && !out[i].1.same(&x) && out[i].1.before(&x)
        invariant
            i <= out.len(),
            out@ == old(out)@,
        decreases out.len() - i,
    {
        i += 1;
    }
    let ghost was = terms_in(out@);
    let ghost one = (n as int, x.is());
    if i < out.len() && out[i].1.same(&x) {
        let Some(sum) = out[i].0.checked_add(n) else {
            return Err(too_large());
        };
        out.set(i, (sum, x));
        proof {
            assert(terms_in(out@) =~= was.update(i as int, (was[i as int].0 + n, was[i as int].1)));
            assert forall|val: spec_fn(T::Is) -> Option<int>| #[trigger]
                all_valued(was, val) && val(one.1) is Some implies all_valued(terms_in(out@), val)
                && total(terms_in(out@), val) == total(was, val) + one.0 * val(one.1)->0 by {
                lemma_like_terms(was, i as int, n as int, val);
            }
        }
    } else {
        out.insert(i, (n, x));
        proof {
            assert(terms_in(out@) =~= was.insert(i as int, one));
            assert forall|val: spec_fn(T::Is) -> Option<int>| #[trigger]
                all_valued(was, val) && val(one.1) is Some implies all_valued(terms_in(out@), val)
                && total(terms_in(out@), val) == total(was, val) + one.0 * val(one.1)->0 by {
                lemma_put_in(was, i as int, one, val);
            }
        }
    }
    proof {
        reveal(worth_one_more);
    }
    Ok(())
}

/// Like terms as one, in order, and none that is 0 at every point where the coordinates that `zero`
/// names are.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn gathered<T: Term>(terms: &Vec<(i64, T)>, zero: &[bool]) -> (r: Result<
    Vec<(i64, T)>,
    Not,
>)
    ensures
        r matches Ok(out) ==> worth_the_same::<T>(terms_in(terms@), terms_in(out@), zero@),
{
    let mut all: Vec<(i64, T)> = Vec::new();
    let mut i = 0;
    proof {
        reveal(worth_the_same);
        assert(terms_in(terms@).take(0) =~= Seq::empty());
        assert(terms_in(all@) =~= Seq::empty());
    }
    while i < terms.len()
        invariant
            i <= terms.len(),
            worth_the_same::<T>(terms_in(terms@).take(i as int), terms_in(all@), zero@),
        decreases terms.len() - i,
    {
        let ghost (whole, was) = (terms_in(terms@), terms_in(all@));
        let n = terms[i].0;
        let skipped = terms[i].1.adds_nothing(zero);
        if !skipped {
            let one = terms[i].1.copy();
            assert((n as int, one.is()) == whole[i as int]);
            put(&mut all, n, one)?;
            assert(worth_one_more(was, terms_in(all@), whole[i as int]));
        }
        proof {
            let (now, x) = (terms_in(all@), whole[i as int]);
            assert(whole.take(i + 1) =~= whole.take(i as int).push(x));
            reveal(worth_the_same);
            assert forall|val: spec_fn(T::Is) -> Option<int>| #[trigger]
                fits_zero::<T>(zero@, val) && all_valued(whole.take(i + 1), val) implies all_valued(
                now,
                val,
            ) && total(now, val) == total(whole.take(i + 1), val) by {
                lemma_one_more(whole.take(i as int), x, val);
                assert(all_valued(was, val) && total(was, val) == total(whole.take(i as int), val));
                if skipped {
                    reveal(fits_zero);
                    assert(val(x.1) == Some(0int));
                    lemma_mul_basics(x.0);
                } else {
                    reveal(worth_one_more);
                }
            }
        }
        i += 1;
    }
    assert(terms_in(terms@).take(i as int) =~= terms_in(terms@));
    without_zeros(all, Ghost(terms_in(terms@)), zero)
}

/// The list without the terms whose factor is 0.
fn without_zeros<T: Term>(all: Vec<(i64, T)>, of: Ghost<Seq<(int, T::Is)>>, zero: &[bool]) -> (r:
    Result<Vec<(i64, T)>, Not>)
    requires
        worth_the_same::<T>(of@, terms_in(all@), zero@),
    ensures
        r matches Ok(out) ==> worth_the_same::<T>(of@, terms_in(out@), zero@),
{
    let mut out: Vec<(i64, T)> = Vec::new();
    let mut i = 0;
    let ghost whole = terms_in(all@);
    proof {
        assert(whole.take(0) =~= Seq::empty());
        assert(terms_in(out@) =~= Seq::empty());
    }
    while i < all.len()
        invariant
            i <= all.len(),
            whole == terms_in(all@),
            forall|val: spec_fn(T::Is) -> Option<int>| #[trigger]
                all_valued(whole.take(i as int), val) ==> all_valued(terms_in(out@), val) && total(
                    terms_in(out@),
                    val,
                ) == total(whole.take(i as int), val),
        decreases all.len() - i,
    {
        let ghost was = terms_in(out@);
        let n = all[i].0;
        if n != 0 {
            out.push((n, all[i].1.copy()));
        }
        proof {
            let (now, x) = (terms_in(out@), whole[i as int]);
            assert(whole.take(i + 1) =~= whole.take(i as int).push(x));
            assert(n != 0 ==> now =~= was.push(x));
            assert forall|val: spec_fn(T::Is) -> Option<int>| #[trigger]
                all_valued(whole.take(i + 1), val) implies all_valued(now, val) && total(now, val)
                == total(whole.take(i + 1), val) by {
                lemma_one_more(whole.take(i as int), x, val);
                lemma_one_more(was, x, val);
            }
        }
        i += 1;
    }
    proof {
        assert(whole.take(i as int) =~= whole);
        reveal(worth_the_same);
    }
    Ok(out)
}

/// Where a variable stands: by its kind, then by its number.
fn in_the_list(v: &VarWire) -> (u8, u64) {
    match v {
        VarWire::Dim(n) => (0, *n),
        VarWire::Param(p) => (1, p.0),
        VarWire::ItemDiv(n) => (2, *n),
        VarWire::ItemMod(n) => (3, *n),
    }
}

impl Term for VarWire {
    type Is = Var;

    open spec fn is(&self) -> Var {
        read_var(*self)
    }

    open spec fn is_zero(x: Var, zero: Seq<bool>) -> bool {
        x matches Var::Dim(d) && d.0 < zero.len() && zero[d.0 as int]
    }

    fn same(&self, other: &Self) -> (r: bool) {
        match (self, other) {
            (VarWire::Dim(a), VarWire::Dim(b)) => *a == *b,
            (VarWire::Param(a), VarWire::Param(b)) => a.0 == b.0,
            (VarWire::ItemDiv(a), VarWire::ItemDiv(b)) => *a == *b,
            (VarWire::ItemMod(a), VarWire::ItemMod(b)) => *a == *b,
            _ => false,
        }
    }

    fn before(&self, other: &Self) -> bool {
        let (a, b) = (in_the_list(self), in_the_list(other));
        a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
    }

    fn copy(&self) -> (r: Self) {
        match self {
            VarWire::Dim(n) => VarWire::Dim(*n),
            VarWire::Param(p) => VarWire::Param(ParamIxWire(p.0)),
            VarWire::ItemDiv(n) => VarWire::ItemDiv(*n),
            VarWire::ItemMod(n) => VarWire::ItemMod(*n),
        }
    }

    fn adds_nothing(&self, zero: &[bool]) -> (r: bool) {
        match self {
            VarWire::Dim(d) => *d < zero.len() as u64 && zero[*d as usize],
            _ => false,
        }
    }
}

// ---------------------------------------------------------------- Sums of variables
/// At `pt` each coordinate that `zero` names is 0.
#[verifier::opaque]
pub(crate) open spec fn zeros_at(zero: Seq<bool>, pt: Point) -> bool {
    forall|d: int| 0 <= d < zero.len() && d < pt.len() && #[trigger] zero[d] ==> pt[d] == 0
}

/// **`f` has the value of `l`** at each point with those zeros, wherever `l` has one.
#[verifier::opaque]
pub(crate) open spec fn same_sum(l: Linear, f: Linear, zero: Seq<bool>) -> bool {
    forall|args: Args, pt: Point|
        zeros_at(zero, pt) && (#[trigger] eval_linear(args, pt, l)) is Some ==> eval_linear(
            args,
            pt,
            f,
        ) == eval_linear(args, pt, l)
}

/// `l` in the one form, where the coordinates that `zero` names are always 0.
pub(crate) fn linear_form(l: &LinearWire, zero: &[bool]) -> (r: Result<LinearWire, Not>)
    ensures
        r matches Ok(f) ==> same_sum(read_linear(*l), read_linear(f), zero@)
            && f.stride_terms@.len() == 0,
{
    if !l.stride_terms.is_empty() {
        return Err("an offset by strides that a table gives");
    }
    let terms = gathered(&l.terms, zero)?;
    let f = LinearWire { constant: l.constant, terms, stride_terms: Vec::new() };
    proof {
        let (from, to) = (read_linear(*l), read_linear(f));
        assert(from.terms =~= terms_in(l.terms@) && to.terms =~= terms_in(f.terms@));
        reveal(same_sum);
        assert forall|args: Args, pt: Point|
            zeros_at(zero@, pt) && (#[trigger] eval_linear(
                args,
                pt,
                from,
            )) is Some implies eval_linear(args, pt, to) == eval_linear(args, pt, from) by {
            let val = |v: Var| var_val(args, pt, v);
            lemma_sum_terms(args, pt, from.terms, from.terms.len());
            lemma_sum_terms(args, pt, to.terms, to.terms.len());
            assert(from.terms.take(from.terms.len() as int) =~= from.terms);
            assert(to.terms.take(to.terms.len() as int) =~= to.terms);
            reveal_with_fuel(sum_strides, 1);
            assert(fits_zero::<VarWire>(zero@, val)) by {
                reveal(fits_zero);
                reveal(zeros_at);
            }
            reveal(worth_the_same);
        }
    }
    Ok(f)
}

/// One more of a sum.
fn copy_sum(l: &LinearWire) -> (r: LinearWire)
    ensures
        read_linear(r) == read_linear(*l),
{
    let mut terms: Vec<(i64, VarWire)> = Vec::new();
    let mut i = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms.len(),
            terms_in(terms@) =~= terms_in(l.terms@).take(i as int),
        decreases l.terms.len() - i,
    {
        let ghost (whole, was) = (terms_in(l.terms@), terms_in(terms@));
        let n = l.terms[i].0;
        terms.push((n, l.terms[i].1.copy()));
        proof {
            assert(terms_in(terms@) =~= was.push(whole[i as int]));
            assert(whole.take(i + 1) =~= whole.take(i as int).push(whole[i as int]));
        }
        i += 1;
    }
    let mut stride_terms: Vec<(u64, u64)> = Vec::new();
    let mut i = 0;
    while i < l.stride_terms.len()
        invariant
            i <= l.stride_terms.len(),
            stride_terms@ =~= l.stride_terms@.take(i as int),
        decreases l.stride_terms.len() - i,
    {
        let one = l.stride_terms[i];
        stride_terms.push(one);
        i += 1;
    }
    let r = LinearWire { constant: l.constant, terms, stride_terms };
    proof {
        let (a, b) = (read_linear(r), read_linear(*l));
        assert(a.terms =~= terms_in(terms@) && b.terms =~= terms_in(l.terms@));
        assert(a.stride_terms =~= b.stride_terms);
        assert(a.terms =~= b.terms);
    }
    r
}

/// Two sums of the same terms in the same order.
pub(crate) fn equal_sums(a: &LinearWire, b: &LinearWire) -> (r: bool)
    ensures
        r ==> read_linear(*a) == read_linear(*b),
{
    let strides = a.stride_terms.is_empty() && b.stride_terms.is_empty();
    if a.constant != b.constant || !strides || a.terms.len() != b.terms.len() {
        return false;
    }
    let mut i = 0;
    while i < a.terms.len()
        invariant
            i <= a.terms.len(),
            a.terms.len() == b.terms.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] terms_in(a.terms@)[k] == terms_in(b.terms@)[k],
        decreases a.terms.len() - i,
    {
        if a.terms[i].0 != b.terms[i].0 || !a.terms[i].1.same(&b.terms[i].1) {
            return false;
        }
        i += 1;
    }
    proof {
        let (x, y) = (read_linear(*a), read_linear(*b));
        assert(x.terms =~= terms_in(a.terms@) && y.terms =~= terms_in(b.terms@));
        assert(x.terms =~= y.terms);
        assert(x.stride_terms =~= y.stride_terms);
    }
    true
}

/// Which of two sums stands first in a list; `None` where they are one.
fn first_sum(a: &LinearWire, b: &LinearWire) -> Option<bool> {
    if a.constant != b.constant {
        return Some(a.constant < b.constant);
    }
    let mut i = 0;
    while i < a.terms.len() && i < b.terms.len()
        decreases a.terms.len() - i,
    {
        if !a.terms[i].1.same(&b.terms[i].1) {
            return Some(a.terms[i].1.before(&b.terms[i].1));
        }
        if a.terms[i].0 != b.terms[i].0 {
            return Some(a.terms[i].0 < b.terms[i].0);
        }
        i += 1;
    }
    if a.terms.len() != b.terms.len() {
        Some(a.terms.len() < b.terms.len())
    } else {
        None
    }
}

// ---------------------------------------------------------------- Sums that read words
/// How a word is read, by a number.
pub(crate) fn kind_number(k: &WordKindWire) -> (r: u8)
    ensures
        r == match *k {
            WordKindWire::U8 => 0u8,
            WordKindWire::U32 => 1,
            WordKindWire::I32 => 2,
            WordKindWire::U64 => 3,
            WordKindWire::I64 => 4,
        },
{
    match k {
        WordKindWire::U8 => 0,
        WordKindWire::U32 => 1,
        WordKindWire::I32 => 2,
        WordKindWire::U64 => 3,
        WordKindWire::I64 => 4,
    }
}

/// One more of it.
pub(crate) fn copy_kind(k: &WordKindWire) -> (r: WordKindWire)
    ensures
        r == *k,
{
    match k {
        WordKindWire::U8 => WordKindWire::U8,
        WordKindWire::U32 => WordKindWire::U32,
        WordKindWire::I32 => WordKindWire::I32,
        WordKindWire::U64 => WordKindWire::U64,
        WordKindWire::I64 => WordKindWire::I64,
    }
}

impl Term for WordWire {
    type Is = Word;

    open spec fn is(&self) -> Word {
        read_word(*self)
    }

    open spec fn is_zero(x: Word, zero: Seq<bool>) -> bool {
        false
    }

    fn same(&self, other: &Self) -> (r: bool) {
        self.buffer.0 == other.buffer.0 && kind_number(&self.kind) == kind_number(&other.kind)
            && equal_sums(&self.index, &other.index)
    }

    fn before(&self, other: &Self) -> bool {
        if self.buffer.0 != other.buffer.0 {
            return self.buffer.0 < other.buffer.0;
        }
        match first_sum(&self.index, &other.index) {
            Some(r) => r,
            None => kind_number(&self.kind) < kind_number(&other.kind),
        }
    }

    fn copy(&self) -> (r: Self) {
        WordWire {
            buffer: BufferIxWire(self.buffer.0),
            index: copy_sum(&self.index),
            kind: copy_kind(&self.kind),
        }
    }

    fn adds_nothing(&self, zero: &[bool]) -> (r: bool) {
        false
    }
}

/// **`f` has the value of `a`** at each point with those zeros, wherever `a` has one.
#[verifier::opaque]
pub(crate) open spec fn same_affine(a: Affine, f: Affine, zero: Seq<bool>) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        zeros_at(zero, pt) && (#[trigger] eval_affine(m, args, pt, a)) is Some ==> eval_affine(
            m,
            args,
            pt,
            f,
        ) == eval_affine(m, args, pt, a)
}

/// The words `to` are the words `from`, each with its index in the one form.
#[verifier::opaque]
pub(crate) open spec fn words_in_form(
    from: Seq<(int, Word)>,
    to: Seq<(int, Word)>,
    zero: Seq<bool>,
) -> bool {
    from.len() == to.len() && forall|i: int|
        0 <= i < from.len() ==> {
            let (a, b) = (from[i], #[trigger] to[i]);
            &&& a.0 == b.0 && a.1.buffer == b.1.buffer && a.1.kind == b.1.kind
            &&& same_sum(a.1.index, b.1.index, zero)
        }
}

/// The words of a sum, each with its index in the one form.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn words_formed(words: &Vec<(i64, WordWire)>, zero: &[bool]) -> (r: Result<
    Vec<(i64, WordWire)>,
    Not,
>)
    ensures
        r matches Ok(out) ==> words_in_form(terms_in(words@), terms_in(out@), zero@),
{
    let mut out: Vec<(i64, WordWire)> = Vec::new();
    let mut i = 0;
    proof {
        reveal(words_in_form);
    }
    while i < words.len()
        invariant
            i <= words.len(),
            words_in_form(terms_in(words@).take(i as int), terms_in(out@), zero@),
        decreases words.len() - i,
    {
        let ghost was = terms_in(out@);
        let n = words[i].0;
        let w = &words[i].1;
        let index = linear_form(&w.index, zero)?;
        let one = WordWire { buffer: BufferIxWire(w.buffer.0), index, kind: copy_kind(&w.kind) };
        out.push((n, one));
        proof {
            reveal(words_in_form);
            let whole = terms_in(words@);
            let now = terms_in(out@);
            assert(now =~= was.push((n as int, read_word(one))));
            assert(whole.take(i + 1) =~= whole.take(i as int).push(whole[i as int]));
        }
        i += 1;
    }
    assert(terms_in(words@).take(i as int) =~= terms_in(words@));
    Ok(out)
}

/// The words in form have the values that the words had.
proof fn lemma_words_in_form(
    from: Seq<(int, Word)>,
    to: Seq<(int, Word)>,
    zero: Seq<bool>,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        words_in_form(from, to, zero),
        zeros_at(zero, pt),
        all_valued(from, |w: Word| word_value(m, args, pt, w)),
    ensures
        all_valued(to, |w: Word| word_value(m, args, pt, w)),
        total(to, |w: Word| word_value(m, args, pt, w)) == total(
            from,
            |w: Word| word_value(m, args, pt, w),
        ),
{
    let val = |w: Word| word_value(m, args, pt, w);
    reveal(words_in_form);
    assert forall|i: int| 0 <= i < from.len() implies (#[trigger] to[i]).0 == from[i].0 && (val(
        from[i].1,
    ) is Some ==> val(to[i].1) == val(from[i].1)) by {
        reveal(same_sum);
        assert(same_sum(from[i].1.index, to[i].1.index, zero));
        if val(from[i].1) is Some {
            assert(eval_linear(args, pt, from[i].1.index) is Some);
        }
    }
    lemma_term_by_term(from, to, val);
}

/// The one form of a sum that reads words.
pub(crate) fn sum_form(a: &AffineWire, zero: &[bool]) -> (r: Result<AffineWire, Not>)
    ensures
        r matches Ok(f) ==> same_affine(read_affine(*a), read_affine(f), zero@),
{
    let formed = words_formed(&a.words, zero)?;
    let none: Vec<bool> = Vec::new();
    let words = gathered(&formed, none.as_slice())?;
    let f = AffineWire { linear: linear_form(&a.linear, zero)?, words };
    proof {
        let (from, to) = (read_affine(*a), read_affine(f));
        assert(from.words =~= terms_in(a.words@) && to.words =~= terms_in(f.words@));
        reveal(same_affine);
        assert forall|m: Mem, args: Args, pt: Point|
            zeros_at(zero@, pt) && (#[trigger] eval_affine(
                m,
                args,
                pt,
                from,
            )) is Some implies eval_affine(m, args, pt, to) == eval_affine(m, args, pt, from) by {
            let val = |w: Word| word_value(m, args, pt, w);
            lemma_sum_words(m, args, pt, from.words, from.words.len());
            lemma_sum_words(m, args, pt, to.words, to.words.len());
            assert(from.words.take(from.words.len() as int) =~= from.words);
            assert(to.words.take(to.words.len() as int) =~= to.words);
            lemma_words_in_form(from.words, terms_in(formed@), zero@, m, args, pt);
            assert(fits_zero::<WordWire>(none@, val)) by {
                reveal(fits_zero);
            }
            reveal(worth_the_same);
            reveal(same_sum);
            assert(eval_linear(args, pt, from.linear) is Some);
        }
    }
    Ok(f)
}

} // verus!
