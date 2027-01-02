//! **Sums**: what a fold over one dimension or several sees, and nothing more.
#[cfg(verus_keep_ghost)]
use crate::lines::*;
#[cfg(verus_keep_ghost)]
use crate::number::*;
#[cfg(verus_keep_ghost)]
use crate::value::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{Element, volume, inside, unflat};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_pos_is_pos, lemma_mod_bound, lemma_multiply_divide_lt};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_nonnegative, lemma_mul_nonzero};
use vstd::prelude::*;

verus! {

/// Equal terms have equal sums.
pub proof fn lemma_gathered(
    (by, e): (Reduction, Element),
    n: nat,
    f: spec_fn(int) -> ElementValue,
    g: spec_fn(int) -> ElementValue,
)
    requires
        forall|k: int| 0 <= k < n ==> #[trigger] f(k) == g(k),
    ensures
        gathered(by, e, n, f) == gathered(by, e, n, g),
    decreases n,
{
    reveal(gathered);
    if n > 0 {
        lemma_gathered((by, e), (n - 1) as nat, f, g);
    }
}

/// The same for all sums at once: a function that calls itself has its sum over a function that
/// nobody outside can name.
pub proof fn lemma_all_gathered((by, e): (Reduction, Element), n: nat)
    ensures
        forall|f: spec_fn(int) -> ElementValue, g: spec_fn(int) -> ElementValue|
            (forall|k: int| 0 <= k < n ==> #[trigger] f(k) == g(k)) ==> #[trigger] gathered(
                by,
                e,
                n,
                f,
            ) == #[trigger] gathered(by, e, n, g),
{
    assert forall|f: spec_fn(int) -> ElementValue, g: spec_fn(int) -> ElementValue|
        (forall|k: int| 0 <= k < n ==> #[trigger] f(k) == g(k)) implies #[trigger] gathered(
        by,
        e,
        n,
        f,
    ) == #[trigger] gathered(by, e, n, g) by {
        lemma_gathered((by, e), n, f, g);
    }
}

/// What a place inside a shape is.
pub proof fn lemma_inside(s: Seq<u64>, i: Seq<int>)
    ensures
        inside(s, i) == (i.len() == s.len() && forall|d: int|
            0 <= d < i.len() ==> 0 <= #[trigger] i[d] < s[d]),
{
    reveal(inside);
}

/// **A sum over several dimensions sees its terms inside their lengths alone.**
pub proof fn lemma_gathered_over(
    (by, e): (Reduction, Element),
    sizes: Seq<u64>,
    f: spec_fn(Seq<int>) -> ElementValue,
    g: spec_fn(Seq<int>) -> ElementValue,
)
    requires
        forall|k: Seq<int>| #[trigger] inside(sizes, k) ==> f(k) == g(k),
    ensures
        gathered_over(by, e, sizes, f) == gathered_over(by, e, sizes, g),
    decreases sizes.len(),
{
    reveal(gathered_over);
    reveal(inside);
    if sizes.len() == 0 {
        assert(inside(sizes, Seq::<int>::empty()));
    } else {
        let (n, rest) = (sizes[0] as nat, sizes.drop_first());
        let (x, y) = (
            |k: int| gathered_over(by, e, rest, |on: Seq<int>| f(seq![k] + on)),
            |k: int| gathered_over(by, e, rest, |on: Seq<int>| g(seq![k] + on)),
        );
        assert forall|k: int| 0 <= k < n implies #[trigger] x(k) == y(k) by {
            let (p, q) = (|on: Seq<int>| f(seq![k] + on), |on: Seq<int>| g(seq![k] + on));
            assert forall|on: Seq<int>| #[trigger] inside(rest, on) implies p(on) == q(on) by {
                let all = seq![k] + on;
                assert forall|d: int| 0 <= d < all.len() implies 0 <= #[trigger] all[d]
                    < sizes[d] by {
                    if d > 0 {
                        assert(all[d] == on[d - 1] && rest[d - 1] == sizes[d]);
                    }
                }
                assert(inside(sizes, all));
            }
            lemma_gathered_over((by, e), rest, p, q);
        }
        lemma_all_gathered((by, e), n);
        assert(gathered_over(by, e, sizes, f) == gathered(by, e, n, x));
        assert(gathered_over(by, e, sizes, g) == gathered(by, e, n, y));
    }
}

/// A shape has no negative number of elements.
pub proof fn lemma_volume(s: Seq<u64>)
    ensures
        0 <= volume(s),
    decreases s.len(),
{
    reveal(volume);
    if s.len() > 0 {
        lemma_volume(s.drop_last());
        lemma_mul_nonnegative(volume(s.drop_last()), s.last() as int);
    }
}

/// The index at a place below the volume lies in the shape.
pub proof fn lemma_unflat_inside(s: Seq<u64>, n: int)
    requires
        0 <= n < volume(s),
    ensures
        inside(s, unflat(s, n)),
    decreases s.len(),
{
    reveal(volume);
    reveal(unflat);
    reveal(inside);
    if s.len() > 0 {
        let (front, last) = (s.drop_last(), s.last() as int);
        let many = volume(front);
        lemma_volume(front);
        lemma_mul_nonzero(many, last);
        assert(0 < last && 0 < many);
        lemma_mod_bound(n, last);
        lemma_mul_is_commutative(many, last);
        lemma_multiply_divide_lt(n, last, many);
        lemma_div_pos_is_pos(n, last);
        lemma_unflat_inside(front, n / last);
        let (head, all) = (unflat(front, n / last), unflat(s, n));
        assert forall|d: int| 0 <= d < all.len() implies 0 <= #[trigger] all[d] < s[d] by {
            if d < head.len() {
                assert(all[d] == head[d] && front[d] == s[d]);
            }
        }
    }
}

/// A sum over one dimension is the plain one.
pub proof fn lemma_one_dimension(
    (by, e): (Reduction, Element),
    n: u64,
    f: spec_fn(Seq<int>) -> ElementValue,
)
    ensures
        gathered_over(by, e, seq![n], f) == gathered(by, e, n as nat, |k: int| f(seq![k])),
{
    reveal_with_fuel(gathered_over, 2);
    let (sizes, rest) = (seq![n], seq![n].drop_first());
    assert(rest =~= Seq::<u64>::empty());
    let (x, y) = (
        |k: int| gathered_over(by, e, rest, |on: Seq<int>| f(seq![k] + on)),
        |k: int| f(seq![k]),
    );
    assert forall|k: int| 0 <= k < n implies #[trigger] x(k) == y(k) by {
        assert(seq![k] + Seq::<int>::empty() =~= seq![k]);
    }
    lemma_all_gathered((by, e), n as nat);
    assert(gathered_over(by, e, sizes, f) == gathered(by, e, n as nat, x));
}

/// Sums over several dimensions are one where their terms are, for all sums at once.
pub proof fn lemma_sums_by_terms(by: Reduction, e: Element, sizes: Seq<u64>)
    ensures
        forall|f: spec_fn(Seq<int>) -> ElementValue, g: spec_fn(Seq<int>) -> ElementValue|
            (forall|k: Seq<int>| #[trigger] f(k) == g(k)) ==> #[trigger] gathered_over(
                by,
                e,
                sizes,
                f,
            ) == #[trigger] gathered_over(by, e, sizes, g),
{
    assert forall|f: spec_fn(Seq<int>) -> ElementValue, g: spec_fn(Seq<int>) -> ElementValue|
        (forall|k: Seq<int>| #[trigger] f(k) == g(k)) implies #[trigger] gathered_over(
        by,
        e,
        sizes,
        f,
    ) == #[trigger] gathered_over(by, e, sizes, g) by {
        assert(f =~= g);
    }
}

} // verus!
