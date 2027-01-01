//! **Two rows in one line of the array** (DeepSeek-V4's turned numbers, 2 x 64 in a line of 128):
//! the store that puts whole pairs of positions back ([`super::latent_store`]) is the store of rows
//! ([`super::row_store`]).
//!
//! There a position has a latent and a key; here one row of numbers fills it, whose first part is
//! given as the latent and whose rest as the key (`in_two`). So the other position of a pair keeps
//! what it had, or has another row's numbers if the step stores one there.
#[cfg(verus_keep_ghost)]
use super::{latent_pairs::*, latent_store::*, row_store::*, rows::cell, store::*};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::array_places::lemma_place_of;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::lemma_fundamental_div_mod, mul::lemma_mul_basics};
use vstd::prelude::*;

verus! {

/// The pool's positions are these pairs, and a row fills its position.
#[verifier::opaque]
pub open spec fn is_in_pairs(k: RowPool, s: PairSizes) -> bool {
    &&& k.fits() && k.block == 1 && k.first == 0 && k.many == k.wide
    &&& k.wide == s.wide && s.latent + s.key == s.wide && k.places == 2 * s.pairs
    &&& k.t.element == s.element && s.fit()
}

/// The first part of each row and the rest of it.
#[verifier::opaque]
pub open spec fn in_two(
    s: PairSizes,
    new: HloMeaning,
    (latents, keys): (HloMeaning, HloMeaning),
) -> bool {
    forall|w: RunStart, c: int, r: int, x: int|
        0 <= r < s.rows && 0 <= x < s.wide ==> #[trigger] cell(new(w), c, r, x) == if x < s.latent {
            cell(latents(w), c, r, x)
        } else {
            cell(keys(w), c, r, x - s.latent)
        }
}

/// The arrays have their types in run `w`.
// verus-lint: allow(no-new-open-spec): the premise of a lemma, which its callers show
pub open spec fn typed_pairs(
    (k, s): (RowPool, PairSizes),
    (a, p): (RowArrays, PairArrays),
    e: Element,
    w: RunStart,
) -> bool {
    &&& p.typed(s, w) && (a.pool)(w).ty == k.t
    &&& (a.slots)(w).ty == (Ty { element: e, shape: seq![s.rows] })
}

/// A row's place is its slot, or -1 for a negative one; so the places are as the pairs ask.
proof fn lemma_slots_are_places(
    (s, slots, e): (PairSizes, HloMeaning, Element),
    (w, c, live): (RunStart, int, int),
)
    requires
        s.fit() && slots(w).ty == (Ty { element: e, shape: seq![s.rows] }),
        slots_asked(slots(w), c, live, 2 * s.pairs),
    ensures
        placed_once(places_of(slots, e, s.rows)(w), c, s),
        forall|r: int|
            0 <= r < s.rows ==> {
                let n = slot_of(slots(w), c, r);
                &&& index_at(slots(w), c, r) == HloNum::Int(n)
                &&& #[trigger] index_at(places_of(slots, e, s.rows)(w), c, r) == HloNum::Int(
                    if n < 0 {
                        -1
                    } else {
                        n
                    },
                )
            },
{
    reveal(places_of);
    reveal(PairSizes::fit);
    let (places, at) = (2 * s.pairs as int, places_of(slots, e, s.rows)(w));
    lemma_all_slots(slots(w), c, live, places);
    reveal(slots_right);
    assert forall|r: int| 0 <= r < s.rows implies {
        let n = slot_of(slots(w), c, r);
        &&& index_at(slots(w), c, r) == HloNum::Int(n) && n < places
        &&& #[trigger] index_at(at, c, r) == HloNum::Int(
            if n < 0 {
                -1
            } else {
                n
            },
        )
    } by {
        assert(index_at(slots(w), c, r) is Int);
        lemma_place(slots, e, s.rows, places, w, c, r);
    }
    reveal(placed_once);
    assert forall|r: int, q: int|
        0 <= r < s.rows && 0 <= q < s.rows && r != q && #[trigger] index_at(at, c, r)
            == #[trigger] index_at(at, c, q) implies slot_of(at, c, r) == -1 by {
        if slot_of(slots(w), c, r) >= 0 {
            assert(index_at(slots(w), c, r) == index_at(slots(w), c, q));
        }
    }
}

/// Where number `x` of position `p` stands among the pairs.
proof fn lemma_in_pairs(s: PairSizes, (p, x): (int, int))
    requires
        0 <= p,
    ensures
        flat(s.flat().shape, seq![p / 2, p % 2, x]) == p * s.wide + x,
{
    let none = (Seq::<u64>::empty(), Seq::<int>::empty());
    let (h, l) = (p / 2, p % 2);
    lemma_flat_more(none.0, none.1, s.pairs, h);
    assert(none.0.push(s.pairs) =~= seq![s.pairs] && none.1.push(h) =~= seq![h]);
    lemma_flat_more(seq![s.pairs], seq![h], 2, l);
    assert(seq![s.pairs].push(2u64) =~= seq![s.pairs, 2u64] && seq![h].push(l) =~= seq![h, l]);
    lemma_flat_more(seq![s.pairs, 2u64], seq![h, l], s.wide, x);
    assert(seq![s.pairs, 2u64].push(s.wide) =~= s.flat().shape);
    assert(seq![h, l].push(x) =~= seq![h, l, x]);
    assert(flat(none.0, none.1) == 0);
    lemma_mul_basics(s.pairs as int);
    lemma_fundamental_div_mod(p, 2);
    assert((h * 2 + l) * s.wide == p * s.wide);
}

/// One number of the pool.
proof fn lemma_pair_left(
    (k, s): (RowPool, PairSizes),
    (a, b): (RowArrays, PairArrays),
    e: Element,
    (w, c, live): (RunStart, int, int),
    i: HloIndex,
)
    requires
        is_in_pairs(k, s) && typed_pairs((k, s), (a, b), e, w) && inside(k.t.shape, i),
        b.flat == means::reshape(a.pool, s.flat()) && b.at == places_of(a.slots, e, s.rows),
        in_two(s, a.new, (b.latents, b.keys)),
        k.asked((a.slots)(w), w.chips, (c, live)),
    ensures
        row_left_at(k, s.rows, a, means::reshape(left_by(s, b), k.t), (w, c), i),
{
    reveal(places_of);
    let slots = (a.slots)(w);
    let (p, x) = (k.place(i), k.number(i));
    let there = seq![p / 2, p % 2, x];
    let d = store_of(s, b, w, c);
    assert(k.fits() && s.fit() && k.block == 1 && k.first == 0 && k.many == s.wide && k.wide
        == s.wide && k.places == 2 * s.pairs && k.t.element == s.element && s.latent + s.key
        == s.wide) by {
        reveal(is_in_pairs);
    }
    lemma_place_in_pool(k, i);
    lemma_place_of(k.t.shape, i);
    lemma_in_pairs(s, (p, x));
    assert(inside(s.flat().shape, there)) by {
        reveal(inside);
        assert(there[0] < s.pairs && there[1] < 2 && there[2] < s.wide);
    }
    lemma_place_of(s.flat().shape, there);
    lemma_slots_are_places((s, a.slots, e), (w, c, live));
    assert forall|o: int| 0 <= o < w.chips implies #[trigger] placed_once((b.at)(w), o, s) by {
        reveal(slots_asked_everywhere);
        assert(some_live_asked(slots, o, k.places * k.block));
        reveal(some_live_asked);
        let n = choose|n: int| #[trigger] slots_asked(slots, o, n, k.places * k.block);
        lemma_slots_are_places((s, a.slots, e), (w, o, n));
    }
    lemma_pairs_left(s, b, w, c, p, x);
    reveal(PairSizes::fit);
    let out = means::reshape(left_by(s, b), k.t);
    assert((out(w).at)(c, i) == d.after(p, x)) by {
        assert(left_by(s, b)(w).ty == s.flat()) by {
            reveal(put_rows_all_differ);
        }
    }
    assert((d.was)(p, x) == ((a.pool)(w).at)(c, i));
    assert forall|r: int| 0 <= r < s.rows implies #[trigger] is_stored_at(k, slots, c, (r, p))
        == d.has(r, p) by {
        assert(index_at((b.at)(w), c, r) is Int);
    }
    reveal(row_left_at);
    if exists|r: int| 0 <= r < s.rows && #[trigger] is_stored_at(k, slots, c, (r, p)) {
        let r = choose|r: int| 0 <= r < s.rows && #[trigger] is_stored_at(k, slots, c, (r, p));
        assert(d.has(r, p));
        lemma_places_known(s, b, w, (c, r));
        lemma_whose(d, r, p);
        lemma_row_stored(s, b, w, (c, r), x);
        assert(cell((a.new)(w), c, r, x) == (d.new)(r, x)) by {
            reveal(in_two);
        }
        assert forall|q: int|
            0 <= q < s.rows && #[trigger] is_stored_at(k, slots, c, (q, p)) implies q == r by {
            assert(d.has(q, p));
            reveal(PairStore::apart);
        }
    } else {
        assert(!d.taken(p)) by {
            reveal(PairStore::taken);
            if d.taken(p) {
                let q = choose|q: int| #[trigger] d.has(q, p);
                assert(is_stored_at(k, slots, c, (q, p)));
            }
        }
    }
}

/// **The pool with its pairs put back is the pool with the rows stored.**
pub proof fn lemma_pairs_store_rows(
    (k, s): (RowPool, PairSizes),
    (a, b): (RowArrays, PairArrays),
    e: Element,
)
    requires
        is_in_pairs(k, s) && in_two(s, a.new, (b.latents, b.keys)),
        forall|w: RunStart| #[trigger] typed_pairs((k, s), (a, b), e, w),
        b.flat == means::reshape(a.pool, s.flat()) && b.at == places_of(a.slots, e, s.rows),
    ensures
        stores_rows(k, s.rows, a, means::reshape(left_by(s, b), k.t)),
{
    reveal(places_of);
    reveal(stores_rows);
    assert forall|w: RunStart, c: int, live: int, i: HloIndex| #[trigger]
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(
            k.t.shape,
            i,
        ) implies #[trigger] row_left_at(
        k,
        s.rows,
        a,
        means::reshape(left_by(s, b), k.t),
        (w, c),
        i,
    ) by {
        assert(typed_pairs((k, s), (a, b), e, w));
        lemma_pair_left((k, s), (a, b), e, (w, c, live), i);
    }
}

} // verus!
