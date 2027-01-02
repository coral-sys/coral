//! **A place as a sum of steps.** The first byte of the element that chip `c` has at place `y` is
//! its part times one step and each index times another (`lemma_stepped`). So nobody who works
//! with places has to divide.
#[cfg(verus_keep_ghost)]
use super::cell::*;
#[cfg(verus_keep_ghost)]
use super::places::*;
#[cfg(verus_keep_ghost)]
use super::products::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::flat;
use vstd::prelude::*;

verus! {

/// `y` up to dimension `n`, and zeros from there on.
spec fn up_to(y: Seq<int>, n: int) -> Seq<int> {
    Seq::new(
        y.len(),
        |g: int|
            if g < n {
                y[g]
            } else {
                0
            },
    )
}

/// **The first byte of an element, without a division.**
pub proof fn lemma_stepped(l: StretchLayout, c: int, y: Seq<int>)
    requires
        fits(l),
        y.len() == l.array@.len(),
    ensures
        wide(l) * cell_at(l, c, y) == share(l, c) * chip_step(l) + stepped(
            steps(l),
            y,
            y.len() as int,
        ),
{
    lemma_up_to(l, c, y, y.len() as int);
    assert(up_to(y, y.len() as int) =~= y);
}

proof fn lemma_up_to(l: StretchLayout, c: int, y: Seq<int>, n: int)
    requires
        fits(l),
        0 <= n <= y.len() == l.array@.len(),
    ensures
        wide(l) * cell_at(l, c, up_to(y, n)) == share(l, c) * chip_step(l) + stepped(
            steps(l),
            y,
            n,
        ),
    decreases n,
{
    reveal(cell_at);
    let (s, w, d) = (l.digits@, wide(l), digits_at(l, c, up_to(y, n)));
    if n == 0 {
        let zero = Seq::new(s.len(), |i: int| 0int);
        lemma_flat_zeros(s, zero);
        assert forall|i: int| 0 <= i < s.len() && !is_chip(l, i) implies d[i] == 0 by {
            reveal(fits);
            assert(placed(l, i));
            let g = choose|g: int| stands(l, g, i);
            assert(stands(l, g, i));
            lemma_digit(l, c, up_to(y, n), g, i);
        }
        reveal(fits);
        let (i, p) = (l.chip as int, share(l, c));
        assert(is_chip(l, i));
        assert(d =~= zero.update(i, p));
        lemma_flat_update(s, zero, i, p);
        let k = weight(s, i);
        lemma_reorder(w, p, k);
    } else {
        let (g, e) = (n - 1, digits_at(l, c, up_to(y, n - 1)));
        lemma_up_to(l, c, y, n - 1);
        match l.array@[g] {
            Some(i) => {
                let i = i as int;
                assert(stands(l, g, i));
                lemma_digit(l, c, up_to(y, n), g, i);
                lemma_digit(l, c, up_to(y, n - 1), g, i);
                assert(d =~= e.update(i, y[g])) by {
                    assert forall|k: int| 0 <= k < s.len() && k != i implies d[k] == e[k] by {
                        reveal(fits);
                        assert(placed(l, k));
                        if !is_chip(l, k) {
                            let h = choose|h: int| stands(l, h, k);
                            assert(stands(l, h, k));
                            lemma_digit(l, c, up_to(y, n), h, k);
                            lemma_digit(l, c, up_to(y, n - 1), h, k);
                            assert(h != g);
                        }
                    }
                }
                lemma_flat_update(s, e, i, y[g]);
                let (f, x, k) = (flat(s, e), y[g], weight(s, i));
                lemma_times_sum(w, f, x * k);
                lemma_reorder(w, x, k);
            },
            None => {
                assert(d =~= e) by {
                    assert forall|k: int| 0 <= k < s.len() implies d[k] == e[k] by {
                        reveal(fits);
                        assert(placed(l, k));
                        if !is_chip(l, k) {
                            let h = choose|h: int| stands(l, h, k);
                            assert(stands(l, h, k));
                            lemma_digit(l, c, up_to(y, n), h, k);
                            lemma_digit(l, c, up_to(y, n - 1), h, k);
                            assert(h != g);
                        }
                    }
                }
                assert(y[g] * 0 == 0);
            },
        }
    }
}

} // verus!
