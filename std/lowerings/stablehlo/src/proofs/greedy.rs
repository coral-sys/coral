//! **A greedy token is the first of the largest logits** ([`crate::emit::dense`]'s `sample`): the
//! program's fold over a row, element by element, against the operator's `first_max`.
//!
//! The largest is a fold by the maximum. Then each place that has it gives its own number, every
//! other one the row's length, and the fold by the minimum over these is the first place that has
//! it. No order of the logits is needed for that, and no key.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Fold, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::same_numbers, indices::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{
    first_max, lemma_exact_is_greedy, lemma_first_max_is, lemma_first_max_range, Sample,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A fold along the rows of `[rows, n]`, at row `r`.
pub(crate) proof fn lemma_row_folded(
    f: Fold,
    x: HloMeaning,
    to: Ty,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
)
    requires
        x(w).ty.shape == seq![size.0, size.1],
        w.exact || !float_format(to.element),
    ensures
        (means::reduce(f, seq![1usize], x, to)(w).at)(at.0, seq![at.1]) == folded(
            f,
            to.element,
            |k: int| cell(x(w), at.0, at.1, k),
            size.1 as int,
        ),
{
    let (rows, n) = size;
    let (c, r) = at;
    let v = x(w);
    let sizes = lengths(v.ty.shape, seq![1usize]);
    lemma_length_of_line(rows, n);
    let g = |k: int| (v.at)(c, woven(v.ty.shape.len(), seq![1usize], unflat(sizes, k), seq![r]));
    let h = |k: int| cell(v, c, r, k);
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == h(k) by {
        lemma_along(n, k, r);
    }
    lemma_folded_same(f, to.element, g, h, n as int);
    reveal(reduce);
}

/// Folds of the same elements are the same.
pub(crate) proof fn lemma_folded_same(
    f: Fold,
    e: Element,
    g: spec_fn(int) -> HloNum,
    h: spec_fn(int) -> HloNum,
    n: int,
)
    requires
        forall|k: int| 0 <= k < n ==> #[trigger] g(k) == h(k),
    ensures
        folded(f, e, g, n) == folded(f, e, h, n),
    decreases n,
{
    if n > 0 {
        assert(g(n - 1) == h(n - 1));
        assert(g(0) == h(0));
        if n > 1 {
            lemma_folded_same(f, e, g, h, n - 1);
        }
    }
}

/// `t` is the first place of the largest of the first `n` numbers of `l`.
pub(crate) open spec fn is_first_largest(l: Tensor, n: int, t: int) -> bool {
    &&& 0 <= t < n <= l.len()
    &&& forall|k: int| 0 <= k < n ==> #[trigger] l[k] <= l[t]
    &&& forall|k: int| 0 <= k < t ==> #[trigger] l[k] < l[t]
}

/// **The fold by the maximum is the largest number**, which stands first at the place given here.
pub(crate) proof fn lemma_folded_largest(
    e: Element,
    g: spec_fn(int) -> HloNum,
    l: Tensor,
    n: int,
) -> (t: int)
    requires
        1 <= n <= l.len(),
        forall|k: int| 0 <= k < n ==> #[trigger] g(k) == HloNum::Real(l[k]),
    ensures
        is_first_largest(l, n, t),
        folded(Fold::Maximum, e, g, n) == HloNum::Real(l[t]),
    decreases n,
{
    if n == 1 {
        assert(g(0) == HloNum::Real(l[0]));
        0
    } else {
        let t = lemma_folded_largest(e, g, l, n - 1);
        assert(g(n - 1) == HloNum::Real(l[n - 1]));
        reveal(two);
        reveal(two_reals);
        if l[n - 1] > l[t] {
            n - 1
        } else {
            t
        }
    }
}

/// **The fold by the minimum is the first place**, where the places before it give `n` and those
/// behind it `n` or their own number.
pub(crate) proof fn lemma_folded_first(g: spec_fn(int) -> HloNum, t: int, n: int, m: int)
    requires
        0 <= t < n,
        1 <= m <= n,
        g(t) == HloNum::Int(t),
        forall|k: int| 0 <= k < t ==> #[trigger] g(k) == HloNum::Int(n),
        forall|k: int| t < k < n ==> #[trigger] g(k) == HloNum::Int(n) || g(k) == HloNum::Int(k),
    ensures
        folded(Fold::Minimum, Element::I32, g, m) == HloNum::Int(
            if m <= t {
                n
            } else {
                t
            },
        ),
    decreases m,
{
    if m > 1 {
        lemma_folded_first(g, t, n, m - 1);
        reveal(two);
        reveal(two_integers);
        let k = m - 1;
        assert(k < t ==> g(k) == HloNum::Int(n));
        assert(t < k ==> g(k) == HloNum::Int(n) || g(k) == HloNum::Int(k));
    } else {
        assert(0 < t ==> g(0) == HloNum::Int(n));
    }
}

/// **The fold by the maximum of truth values that are all false is false.**
pub(crate) proof fn lemma_folded_none(g: spec_fn(int) -> HloNum, n: int)
    requires
        0 <= n,
        forall|k: int| 0 <= k < n ==> #[trigger] g(k) == HloNum::Int(0),
    ensures
        folded(Fold::Maximum, Element::Bool, g, n) == HloNum::Int(0),
    decreases n,
{
    reveal(neutral);
    if n >= 1 {
        assert(g(n - 1) == HloNum::Int(0));
        if n > 1 {
            lemma_folded_none(g, n - 1);
            reveal(two);
            reveal(two_integers);
        }
    }
}

/// `out` has for each row of numbers of `x` the first place of its largest one.
#[verifier::opaque]
pub(crate) open spec fn finds_first(out: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && #[trigger] is_row(x(w), c, r) ==> (out(w).at)(c, seq![r]) == HloNum::Int(
            first_max(row_of(x(w), c, r), x(w).ty.shape[1] as nat) as int,
        )
}

/// The first largest number of a row is one.
pub(crate) proof fn lemma_first_max_first(l: Tensor, n: nat)
    requires
        1 <= n <= l.len(),
    ensures
        is_first_largest(l, n as int, first_max(l, n) as int),
{
    let g = |k: int| HloNum::Real(l[k]);
    let t = lemma_folded_largest(Element::F32, g, l, n as int);
    lemma_first_max_is(l, n, t as nat);
}

/// `out` has for each row of numbers of `x` the largest one.
#[verifier::opaque]
pub(crate) open spec fn has_largest(out: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && #[trigger] is_row(x(w), c, r) ==> (out(w).at)(c, seq![r]) == HloNum::Real(
            row_of(x(w), c, r)[first_max(row_of(x(w), c, r), x(w).ty.shape[1] as nat) as int],
        )
}

/// The fold by the maximum gives it.
pub(crate) proof fn lemma_has_largest(x: HloMeaning, rows: u64, n: u64)
    requires
        typed_as(x, Ty { element: Element::F32, shape: seq![rows, n] }),
        1 <= n,
    ensures
        has_largest(
            means::reduce(
                Fold::Maximum,
                seq![1usize],
                x,
                Ty { element: Element::F32, shape: seq![rows] },
            ),
            x,
        ),
{
    let short = Ty { element: Element::F32, shape: seq![rows] };
    let out = means::reduce(Fold::Maximum, seq![1usize], x, short);
    reveal(has_largest);
    assert forall|w: RunStart, c: int, r: int| w.exact && #[trigger] is_row(x(w), c, r) implies (
    out(w).at)(c, seq![r]) == HloNum::Real(
        row_of(x(w), c, r)[first_max(row_of(x(w), c, r), x(w).ty.shape[1] as nat) as int],
    ) by {
        reveal(typed_as);
        assert(x(w).ty == Ty { element: Element::F32, shape: seq![rows, n] });
        let l = row_of(x(w), c, r);
        let g = |k: int| cell(x(w), c, r, k);
        reveal(is_row);
        reveal(row_of);
        assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Real(l[k]) by {
            assert(is_known(Element::F32, cell(x(w), c, r, k)));
        }
        lemma_row_folded(Fold::Maximum, x, short, (rows, n), w, (c, r));
        let t = lemma_folded_largest(Element::F32, g, l, n as int);
        lemma_first_max_is(l, n as nat, t as nat);
    }
}

/// The calls of `first_of_largest`, for rows of f32.
pub(crate) open spec fn first_by(x: HloMeaning, rows: u64, n: u64) -> HloMeaning {
    let (of, ints) = (
        Ty { element: Element::F32, shape: seq![rows, n] },
        Ty { element: Element::I32, shape: seq![rows, n] },
    );
    let largest = means::reduce(
        Fold::Maximum,
        seq![1usize],
        x,
        Ty { element: Element::F32, shape: seq![rows] },
    );
    let is_largest = means::compare(
        crate::ir::Order::Eq,
        x,
        means::broadcast(seq![0usize], largest, of),
        Ty { element: Element::Bool, shape: seq![rows, n] },
    );
    let index = means::select(
        is_largest,
        means::iota(1, ints),
        means::constant(crate::ir::Number::Int(n as i64), ints),
        ints,
    );
    means::reduce(
        Fold::Minimum,
        seq![1usize],
        index,
        Ty { element: Element::I32, shape: seq![rows] },
    )
}

/// **They find it.**
pub(crate) proof fn lemma_finds_first(x: HloMeaning, rows: u64, n: u64)
    requires
        typed_as(x, Ty { element: Element::F32, shape: seq![rows, n] }),
        1 <= n <= i32::MAX,
    ensures
        finds_first(first_by(x, rows, n), x),
{
    reveal(finds_first);
    assert forall|w: RunStart, c: int, r: int| w.exact && #[trigger] is_row(x(w), c, r) implies (
    first_by(x, rows, n)(w).at)(c, seq![r]) == HloNum::Int(
        first_max(row_of(x(w), c, r), x(w).ty.shape[1] as nat) as int,
    ) by {
        reveal(typed_as);
        assert(x(w).ty == Ty { element: Element::F32, shape: seq![rows, n] });
        lemma_first_at(x, rows, n, w, c, r);
    }
}

/// One row.
proof fn lemma_first_at(x: HloMeaning, rows: u64, n: u64, w: RunStart, c: int, r: int)
    requires
        x(w).ty == (Ty { element: Element::F32, shape: seq![rows, n] }),
        1 <= n <= i32::MAX,
        w.exact,
        is_row(x(w), c, r),
    ensures
        (first_by(x, rows, n)(w).at)(c, seq![r]) == HloNum::Int(
            first_max(row_of(x(w), c, r), n as nat) as int,
        ),
{
    let (of, ints) = (
        Ty { element: Element::F32, shape: seq![rows, n] },
        Ty { element: Element::I32, shape: seq![rows, n] },
    );
    let short = Ty { element: Element::F32, shape: seq![rows] };
    let largest = means::reduce(Fold::Maximum, seq![1usize], x, short);
    let all = means::broadcast(seq![0usize], largest, of);
    let is_largest = means::compare(
        crate::ir::Order::Eq,
        x,
        all,
        Ty { element: Element::Bool, shape: seq![rows, n] },
    );
    let index = means::select(
        is_largest,
        means::iota(1, ints),
        means::constant(crate::ir::Number::Int(n as i64), ints),
        ints,
    );
    let l = row_of(x(w), c, r);
    let g = |k: int| cell(x(w), c, r, k);
    assert(l.len() == n && forall|k: int| 0 <= k < n ==> #[trigger] g(k) == HloNum::Real(l[k])) by {
        reveal(is_row);
        reveal(row_of);
        assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Real(l[k]) by {
            assert(is_known(Element::F32, cell(x(w), c, r, k)));
        }
    }
    lemma_row_folded(Fold::Maximum, x, short, (rows, n), w, (c, r));
    let t = lemma_folded_largest(Element::F32, g, l, n as int);
    lemma_first_max_is(l, n as nat, t as nat);
    let h = |k: int| cell(index(w), c, r, k);
    assert forall|k: int| 0 <= k < n implies #[trigger] h(k) == HloNum::Int(
        if l[k] == l[t] {
            k
        } else {
            n as int
        },
    ) by {
        assert(g(k) == HloNum::Real(l[k]));
        assert(Seq::new(1, |d: int| seq![r, k][seq![0usize][d] as int]) =~= seq![r]);
        assert(cell(all(w), c, r, k) == HloNum::Real(l[t]));
        reveal(compared);
        reveal(select);
        reveal(converted);
        reveal(number);
    }
    assert(h(t) == HloNum::Int(t));
    lemma_folded_first(h, t, n as int, n as int);
    assert(index(w).ty == ints) by {
        reveal(select);
    }
    lemma_row_folded(
        Fold::Minimum,
        index,
        Ty { element: Element::I32, shape: seq![rows] },
        (rows, n),
        w,
        (c, r),
    );
}

// ---------------------------------------------------------------- The sampler's lines
/// `out` is number `i` of each row of `settings`, in both readings.
#[verifier::opaque]
pub(crate) open spec fn is_setting(out: HloMeaning, settings: HloMeaning, i: int) -> bool {
    forall|w: RunStart, c: int, r: int|
        0 <= r < settings(w).ty.shape[0] ==> (#[trigger] (out(w).at)(c, seq![r])) == cell(
            settings(w),
            c,
            r,
            i,
        )
}

/// The slice of column `i`, read as one number a row, is it.
pub(crate) proof fn lemma_is_setting(settings: HloMeaning, rows: u64, i: u64)
    requires
        typed_as(settings, Ty { element: Element::U32, shape: seq![rows, 7] }),
        i < 7,
    ensures
        ({
            let one = means::slice(
                crate::builder::sliced_from(2, 1, i),
                settings,
                Ty { element: Element::U32, shape: seq![rows, 1] },
            );
            is_setting(
                means::reshape(one, Ty { element: Element::U32, shape: seq![rows] }),
                settings,
                i as int,
            )
        }),
{
    let from = crate::builder::sliced_from(2, 1, i);
    let one = means::slice(from, settings, Ty { element: Element::U32, shape: seq![rows, 1] });
    let out = means::reshape(one, Ty { element: Element::U32, shape: seq![rows] });
    reveal(is_setting);
    assert forall|w: RunStart, c: int, r: int| 0 <= r < settings(w).ty.shape[0] implies (
    #[trigger] (out(w).at)(c, seq![r])) == cell(settings(w), c, r, i as int) by {
        reveal(typed_as);
        assert(settings(w).ty.shape[0] == rows);
        lemma_two(rows, 1, r, 0);
        lemma_flat_one(rows, r);
        let at = seq![r, 0int];
        assert(Seq::new(at.len(), |d: int| at[d] + from[d]) =~= seq![r, i as int]);
    }
}

/// What is a number of the settings' bits in u32 is one of the settings, which are u32.
pub(crate) proof fn lemma_setting_of_bits(out: HloMeaning, settings: HloMeaning, rows: u64, i: int)
    requires
        typed_as(settings, Ty { element: Element::U32, shape: seq![rows, 7] }),
        is_setting(
            out,
            means::bits_as(settings, Ty { element: Element::U32, shape: seq![rows, 7] }),
            i,
        ),
    ensures
        is_setting(out, settings, i),
{
    let bits = means::bits_as(settings, Ty { element: Element::U32, shape: seq![rows, 7] });
    reveal(is_setting);
    assert forall|w: RunStart, c: int, r: int| 0 <= r < settings(w).ty.shape[0] implies (
    #[trigger] (out(w).at)(c, seq![r])) == cell(settings(w), c, r, i) by {
        reveal(typed_as);
        reveal(rebitten);
        assert(settings(w).ty.element is U32 && bits(w).ty.shape == settings(w).ty.shape);
        assert(cell(bits(w), c, r, i) == cell(settings(w), c, r, i));
    }
}

/// The place in an array of one dimension is its index.
pub(crate) proof fn lemma_flat_one(n: u64, r: int)
    requires
        0 <= r < n,
    ensures
        flat(seq![n], seq![r]) == r,
        unflat(seq![n], r) == seq![r],
{
    reveal_with_fuel(flat, 2);
    reveal_with_fuel(unflat, 2);
    assert(seq![n].drop_last() =~= Seq::<u64>::empty());
    assert(seq![r].drop_last() =~= Seq::<int>::empty());
    vstd::arithmetic::div_mod::lemma_small_mod(r as nat, n as nat);
    assert(unflat(seq![n], r) =~= seq![r]);
}

/// The settings ask for greedy decoding, by the integers of the first two words.
pub(crate) open spec fn asks_greedy(temperature: HloNum, top_k: HloNum) -> bool {
    temperature matches HloNum::Int(t) && top_k matches HloNum::Int(k) && (t == 0 || t
        >= 0x7F80_0000 || k == 1)
}

/// `out` is true for each row whose settings ask for it.
#[verifier::opaque]
pub(crate) open spec fn tells_greedy(
    out: HloMeaning,
    temperature: HloMeaning,
    top_k: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        asks_greedy((temperature(w).at)(c, i), (top_k(w).at)(c, i)) ==> (#[trigger] (out(w).at)(
            c,
            i,
        )) == HloNum::Int(1)
}

/// The same integer everywhere.
pub(crate) open spec fn all(n: int, to: Ty) -> HloMeaning {
    means::constant(crate::ir::Number::Int(n as i64), to)
}

/// The calls of `at_most_zero`.
pub(crate) open spec fn zero_by(bits: HloMeaning, of: Ty) -> HloMeaning {
    let to = Ty { element: Element::Bool, shape: of.shape };
    means::binary(
        crate::ir::BinaryOperation::Or,
        means::compare(crate::ir::Order::Eq, bits, all(0, of), to),
        means::compare(crate::ir::Order::Ge, bits, all(0x7F80_0000, of), to),
        to,
    )
}

/// They of the temperature, with the look for a top-k of 1, which is made of its bits in i32.
pub(crate) open spec fn greedy_by(
    temperature: HloMeaning,
    top_k: HloMeaning,
    of: Ty,
) -> HloMeaning {
    let to = Ty { element: Element::Bool, shape: of.shape };
    let signed = Ty { element: Element::I32, shape: of.shape };
    let one = means::compare(
        crate::ir::Order::Eq,
        means::bits_as(top_k, signed),
        all(1, signed),
        to,
    );
    means::binary(crate::ir::BinaryOperation::Or, zero_by(temperature, of), one, to)
}

/// One of two truth values.
proof fn lemma_one_of_two(a: bool, b: bool)
    ensures
        two(crate::ir::BinaryOperation::Or, Element::Bool, truth(a), truth(b)) == truth(a || b),
{
    assert(0u64 | 0u64 == 0u64 && 1u64 | 0u64 == 1u64 && 0u64 | 1u64 == 1u64 && 1u64 | 1u64 == 1u64)
        by (bit_vector);
    reveal(two);
    reveal(two_integers);
}

/// They tell it.
pub(crate) proof fn lemma_tells_greedy(temperature: HloMeaning, top_k: HloMeaning, of: Ty)
    requires
        of.element is U32,
        typed_as(top_k, of),
    ensures
        tells_greedy(greedy_by(temperature, top_k, of), temperature, top_k),
{
    let (to, signed) = (
        Ty { element: Element::Bool, shape: of.shape },
        Ty { element: Element::I32, shape: of.shape },
    );
    let (cold, bits) = (zero_by(temperature, of), means::bits_as(top_k, signed));
    let one = means::compare(crate::ir::Order::Eq, bits, all(1, signed), to);
    let out = greedy_by(temperature, top_k, of);
    reveal(tells_greedy);
    assert forall|w: RunStart, c: int, i: HloIndex|
        asks_greedy((temperature(w).at)(c, i), (top_k(w).at)(c, i)) implies (#[trigger] (out(w).at)(
        c,
        i,
    )) == HloNum::Int(1) by {
        let (t, k) = ((temperature(w).at)(c, i)->Int_0, (top_k(w).at)(c, i)->Int_0);
        assert((cold(w).at)(c, i) == truth(t == 0 || t >= 0x7F80_0000)) by {
            reveal(number);
            reveal(compared);
            lemma_one_of_two(t == 0, t >= 0x7F80_0000);
        }
        assert((bits(w).at)(c, i) is Int && (k == 1 ==> (bits(w).at)(c, i) == HloNum::Int(1))) by {
            assert(top_k(w).ty == of) by {
                reveal(typed_as);
            }
            reveal(rebitten);
        }
        assert((one(w).at)(c, i) == truth((bits(w).at)(c, i)->Int_0 == 1)) by {
            reveal(number);
            reveal(compared);
        }
        lemma_one_of_two(t == 0 || t >= 0x7F80_0000, (bits(w).at)(c, i)->Int_0 == 1);
    }
}

/// `out` is false for each row of `x` that is numbers.
#[verifier::opaque]
pub(crate) open spec fn tells_none(out: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && #[trigger] is_row(x(w), c, r) ==> (out(w).at)(c, seq![r]) == HloNum::Int(0)
}

/// Whether a row has a number whose bits are of none: the calls, for rows of f32.
pub(crate) open spec fn none_by(x: HloMeaning, rows: u64, n: u64) -> HloMeaning {
    let bits = means::bits_as(x, Ty { element: Element::U32, shape: seq![rows, n] });
    let each = means::is_none(bits, Ty { element: Element::Bool, shape: seq![rows, n] });
    means::reduce(
        Fold::Maximum,
        seq![1usize],
        each,
        Ty { element: Element::Bool, shape: seq![rows] },
    )
}

/// They tell it.
pub(crate) proof fn lemma_tells_none(x: HloMeaning, rows: u64, n: u64)
    requires
        typed_as(x, Ty { element: Element::F32, shape: seq![rows, n] }),
    ensures
        tells_none(none_by(x, rows, n), x),
{
    let bits = means::bits_as(x, Ty { element: Element::U32, shape: seq![rows, n] });
    let each = means::is_none(bits, Ty { element: Element::Bool, shape: seq![rows, n] });
    reveal(tells_none);
    assert forall|w: RunStart, c: int, r: int| w.exact && #[trigger] is_row(x(w), c, r) implies (
    none_by(x, rows, n)(w).at)(c, seq![r]) == HloNum::Int(0) by {
        reveal(typed_as);
        let short = Ty { element: Element::Bool, shape: seq![rows] };
        lemma_row_folded(Fold::Maximum, each, short, (rows, n), w, (c, r));
        let g = |k: int| cell(each(w), c, r, k);
        assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Int(0) by {
            reveal(is_row);
            assert(is_known(Element::F32, cell(x(w), c, r, k)));
            reveal(rebitten);
            reveal(none_in);
        }
        lemma_folded_none(g, n as int);
    }
}

/// The values of the sampler that its last lines take.
pub ghost struct LastValues {
    /// Whether a row is greedy.
    pub greedy: HloMeaning,
    /// The first of its largest logits.
    pub first: HloMeaning,
    /// The token that was drawn, or -1.
    pub drawn: HloMeaning,
    /// Whether one of its logits is no number.
    pub broken: HloMeaning,
    /// The number of the clamp.
    pub at: int,
}

/// The very last lines: a row with no number has -2, and each token goes into its range.
pub(crate) open spec fn given_lines(
    token: HloMeaning,
    broken: HloMeaning,
    at: int,
    rows: u64,
    vocab: u64,
) -> HloMeaning {
    let (ints, wide) = (
        Ty { element: Element::I32, shape: seq![rows] },
        Ty { element: Element::I64, shape: seq![rows] },
    );
    let token = means::select(broken, all(-2, ints), token, ints);
    let token = means::clamp(at, (-2, vocab - 1), token, ints);
    means::reshape(means::convert(token, wide), Ty { element: Element::I64, shape: seq![rows, 1] })
}

/// The last lines of the sampler: a greedy row's token is the first of its largest logits.
pub(crate) open spec fn token_by(v: LastValues, rows: u64, vocab: u64) -> HloMeaning {
    let ints = Ty { element: Element::I32, shape: seq![rows] };
    given_lines(means::select(v.greedy, v.first, v.drawn, ints), v.broken, v.at, rows, vocab)
}

/// The number of the clamp in such lines.
pub(crate) proof fn lemma_which_lines(
    r: HloMeaning,
    token: HloMeaning,
    broken: HloMeaning,
    rows: u64,
    vocab: u64,
) -> (at: int)
    requires
        exists|at: int| r == #[trigger] given_lines(token, broken, at, rows, vocab),
    ensures
        r == given_lines(token, broken, at, rows, vocab),
{
    choose|at: int| r == #[trigger] given_lines(token, broken, at, rows, vocab)
}

/// The same of the sampler's last lines: the values `v` with the number of the clamp that is there.
pub(crate) proof fn lemma_which_token(
    r: HloMeaning,
    greedy: HloMeaning,
    first: HloMeaning,
    drawn: HloMeaning,
    broken: HloMeaning,
    rows: u64,
    vocab: u64,
) -> (v: LastValues)
    requires
        exists|at: int|
            r == #[trigger] token_by(LastValues { greedy, first, drawn, broken, at }, rows, vocab),
    ensures
        v == (LastValues { greedy, first, drawn, broken, at: v.at }),
        r == token_by(v, rows, vocab),
{
    let at = choose|at: int|
        r == #[trigger] token_by(LastValues { greedy, first, drawn, broken, at }, rows, vocab);
    LastValues { greedy, first, drawn, broken, at }
}

/// **A token in the range stays as it is**, where the row is numbers.
pub(crate) proof fn lemma_given_lines(
    token: HloMeaning,
    broken: HloMeaning,
    clamp: int,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
    t: int,
)
    requires
        0 <= at.1 < size.0,
        0 <= t < size.1 <= i32::MAX,
        (broken(w).at)(at.0, seq![at.1]) == HloNum::Int(0),
        (token(w).at)(at.0, seq![at.1]) == HloNum::Int(t),
    ensures
        cell(given_lines(token, broken, clamp, size.0, size.1)(w), at.0, at.1, 0) == HloNum::Int(t),
{
    lemma_two(size.0, 1, at.1, 0);
    lemma_flat_one(size.0, at.1);
    reveal(select);
    reveal(pressed);
    reveal(converted);
}

/// **The token of a greedy row of numbers is the first of the largest.**
pub(crate) proof fn lemma_token_first(
    v: LastValues,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
    t: int,
)
    requires
        0 <= at.1 < size.0,
        0 <= t < size.1 <= i32::MAX,
        ((v.greedy)(w).at)(at.0, seq![at.1]) == HloNum::Int(1),
        ((v.broken)(w).at)(at.0, seq![at.1]) == HloNum::Int(0),
        ((v.first)(w).at)(at.0, seq![at.1]) == HloNum::Int(t),
    ensures
        cell(token_by(v, size.0, size.1)(w), at.0, at.1, 0) == HloNum::Int(t),
{
    let ints = Ty { element: Element::I32, shape: seq![size.0] };
    let token = means::select(v.greedy, v.first, v.drawn, ints);
    assert((token(w).at)(at.0, seq![at.1]) == HloNum::Int(t)) by {
        reveal(select);
    }
    lemma_given_lines(token, v.broken, v.at, size, w, at, t);
}

/// **So the sampler lowers the operator where that has one value**: in greedy decoding. Where it
/// has none this says nothing, and the operator leaves the token open.
pub(crate) proof fn lemma_greedy_lowers(
    given: (HloMeaning, HloMeaning, HloMeaning),
    of: Element,
    logits: HloMeaning,
    words: (HloMeaning, HloMeaning),
    v: LastValues,
    size: (u64, u64),
)
    requires
        1 <= size.1 <= i32::MAX,
        typed_as(given.0, Ty { element: of, shape: seq![size.0, size.1] }),
        float_format(of),
        typed_as(given.1, Ty { element: Element::U32, shape: seq![size.0, 7] }),
        same_numbers(logits, given.0),
        typed_as(logits, Ty { element: Element::F32, shape: seq![size.0, size.1] }),
        is_setting(words.0, given.1, 0),
        is_setting(words.1, given.1, 1),
        tells_greedy(v.greedy, words.0, words.1),
        finds_first(v.first, logits),
        tells_none(v.broken, logits),
    ensures
        lowers::<Sample>(
            seq![size.1 as nat],
            size.0 as int,
            seq![
                OperandMeaning::Rows(given.0),
                OperandMeaning::Rows(given.1),
                OperandMeaning::Rows(given.2),
            ],
            token_by(v, size.0, size.1),
        ),
{
    reveal(tensors_at);
    let (rows, vocab) = size;
    let xs = seq![
        OperandMeaning::Rows(given.0),
        OperandMeaning::Rows(given.1),
        OperandMeaning::Rows(given.2),
    ];
    let out = token_by(v, rows, vocab);
    reveal(lowers);
    assert forall|w: RunStart, c: int, r: int|
        w.exact && 0 <= c < w.chips && 0 <= r < rows implies #[trigger] lowers_at::<Sample>(
        seq![vocab as nat],
        xs,
        out,
        w,
        c,
        r,
    ) by {
        reveal(lowers_at);
        if all_known(xs, w, c, r) && Sample::exact(
            seq![vocab as nat],
            tensors_of(xs, w, c, r),
        ) is Some {
            assert(given.0(w).ty == (Ty { element: of, shape: seq![rows, vocab] }) && given.1(w).ty
                == (Ty { element: Element::U32, shape: seq![rows, 7] }) && logits(w).ty == (Ty {
                element: Element::F32,
                shape: seq![rows, vocab],
            })) by {
                reveal(typed_as);
            }
            lemma_greedy_row(given, logits, words, v, size, (w, c, r));
        }
    }
}

/// **What the operator reads of a row that is known**: its logits, which the program has in f32
/// with the same numbers, and its settings, which are integers.
pub(crate) proof fn lemma_row_read(
    given: (HloMeaning, HloMeaning, HloMeaning),
    logits: HloMeaning,
    size: (u64, u64),
    at: (RunStart, int, int),
)
    requires
        given.0(at.0).ty.shape == seq![size.0, size.1],
        float_format(given.0(at.0).ty.element),
        given.1(at.0).ty == (Ty { element: Element::U32, shape: seq![size.0, 7] }),
        same_numbers(logits, given.0),
        logits(at.0).ty == (Ty { element: Element::F32, shape: seq![size.0, size.1] }),
        at.0.exact,
        all_known(
            seq![
                OperandMeaning::Rows(given.0),
                OperandMeaning::Rows(given.1),
                OperandMeaning::Rows(given.2),
            ],
            at.0,
            at.1,
            at.2,
        ),
    ensures
        ({
            let (w, c, r) = at;
            let xs = seq![
                OperandMeaning::Rows(given.0),
                OperandMeaning::Rows(given.1),
                OperandMeaning::Rows(given.2),
            ];
            let (l, s) = (row_of(given.0(w), c, r), row_of(given.1(w), c, r));
            &&& tensors_of(xs, w, c, r) == seq![seq![l], seq![s], seq![row_of(given.2(w), c, r)]]
            &&& l.len() == size.1 && s.len() == 7
            &&& is_row(logits(w), c, r) && row_of(logits(w), c, r) == l
            &&& forall|j: int|
                0 <= j < 7 ==> (#[trigger] cell(given.1(w), c, r, j)) is Int && s[j] == real_of(
                    cell(given.1(w), c, r, j),
                )
        }),
{
    reveal(tensors_at);
    let ((rows, vocab), (w, c, r)) = (size, at);
    let xs = seq![
        OperandMeaning::Rows(given.0),
        OperandMeaning::Rows(given.1),
        OperandMeaning::Rows(given.2),
    ];
    assert(is_row(given.0(w), c, r) && is_row(given.1(w), c, r) && is_row(given.2(w), c, r)) by {
        reveal(all_known);
        reveal(tensor_of);
        assert(tensors_at(xs[0], w, c, r) is Some && tensors_at(xs[1], w, c, r) is Some
            && tensors_at(xs[2], w, c, r) is Some);
    }
    let (l, s, p) = (row_of(given.0(w), c, r), row_of(given.1(w), c, r), row_of(given.2(w), c, r));
    assert(tensors_of(xs, w, c, r) =~= seq![seq![l], seq![s], seq![p]]) by {
        reveal(tensor_of);
    }
    reveal(is_row);
    reveal(row_of);
    assert forall|k: int| 0 <= k < vocab implies #[trigger] cell(logits(w), c, r, k)
        == HloNum::Real(l[k]) by {
        reveal(same_numbers);
        assert(is_known(given.0(w).ty.element, cell(given.0(w), c, r, k)));
    }
    assert(row_of(logits(w), c, r) =~= l);
    assert forall|j: int| 0 <= j < 7 implies (#[trigger] cell(given.1(w), c, r, j)) is Int && s[j]
        == real_of(cell(given.1(w), c, r, j)) by {
        assert(is_known(Element::U32, cell(given.1(w), c, r, j)));
    }
}

/// One row of it.
proof fn lemma_greedy_row(
    given: (HloMeaning, HloMeaning, HloMeaning),
    logits: HloMeaning,
    words: (HloMeaning, HloMeaning),
    v: LastValues,
    size: (u64, u64),
    at: (RunStart, int, int),
)
    requires
        1 <= size.1 <= i32::MAX,
        given.0(at.0).ty.shape == seq![size.0, size.1],
        float_format(given.0(at.0).ty.element),
        given.1(at.0).ty == (Ty { element: Element::U32, shape: seq![size.0, 7] }),
        same_numbers(logits, given.0),
        logits(at.0).ty == (Ty { element: Element::F32, shape: seq![size.0, size.1] }),
        is_setting(words.0, given.1, 0),
        is_setting(words.1, given.1, 1),
        tells_greedy(v.greedy, words.0, words.1),
        finds_first(v.first, logits),
        tells_none(v.broken, logits),
        at.0.exact && 0 <= at.2 < size.0,
        ({
            let xs = seq![
                OperandMeaning::Rows(given.0),
                OperandMeaning::Rows(given.1),
                OperandMeaning::Rows(given.2),
            ];
            &&& all_known(xs, at.0, at.1, at.2)
            &&& Sample::exact(seq![size.1 as nat], tensors_of(xs, at.0, at.1, at.2)) is Some
        }),
    ensures
        ({
            let xs = seq![
                OperandMeaning::Rows(given.0),
                OperandMeaning::Rows(given.1),
                OperandMeaning::Rows(given.2),
            ];
            let out = token_by(v, size.0, size.1)(at.0);
            &&& is_row(out, at.1, at.2)
            &&& row_of(out, at.1, at.2) == Sample::exact(
                seq![size.1 as nat],
                tensors_of(xs, at.0, at.1, at.2),
            )->0
        }),
{
    reveal(tensors_at);
    let ((rows, vocab), (w, c, r)) = (size, at);
    let xs = seq![
        OperandMeaning::Rows(given.0),
        OperandMeaning::Rows(given.1),
        OperandMeaning::Rows(given.2),
    ];
    lemma_row_read(given, logits, size, at);
    let (l, s, p) = (row_of(given.0(w), c, r), row_of(given.1(w), c, r), row_of(given.2(w), c, r));
    lemma_exact_is_greedy(vocab as nat, l, s, p);
    lemma_first_max_range(l, vocab as nat);
    let (t, k) = (cell(given.1(w), c, r, 0), cell(given.1(w), c, r, 1));
    assert(t is Int && k is Int && s[0] == real_of(t) && s[1] == real_of(k));
    assert(((v.greedy)(w).at)(c, seq![r]) == HloNum::Int(1)) by {
        reveal(is_setting);
        reveal(tells_greedy);
        assert((words.0(w).at)(c, seq![r]) == t && (words.1(w).at)(c, seq![r]) == k);
    }
    assert(((v.broken)(w).at)(c, seq![r]) == HloNum::Int(0)) by {
        reveal(tells_none);
    }
    let first = first_max(l, vocab as nat) as int;
    assert(((v.first)(w).at)(c, seq![r]) == HloNum::Int(first)) by {
        reveal(finds_first);
    }
    lemma_token_first(v, size, w, (c, r), first);
    let out = token_by(v, rows, vocab)(w);
    assert(is_row(out, c, r) && row_of(out, c, r) =~= seq![first as real]) by {
        reveal(is_row);
        reveal(row_of);
    }
}

} // verus!
