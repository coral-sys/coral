//! **The rows before a place that are computed together with it** (`before`): the key of the place
//! before is one less, with the same number. What stands after a place: `next_key`.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::next_key::token_ranges_apart;
use super::*;
use vstd::prelude::*;

verus! {

/// **How many rows before this one are computed together with it**, by its key: those from the
/// first place of its value on, and none of a token of text.
pub closed spec fn before(vs: Seq<ValueLink>, x: nat) -> nat {
    if exists|k: int|
        0 <= k < vs.len() && (#[trigger] vs[k]).together && number_of(vs, x, k) is Some {
        let k = choose|k: int|
            0 <= k < vs.len() && (#[trigger] vs[k]).together && number_of(vs, x, k) is Some;
        (token_id_of(vs, x) - vs[k].first) as nat
    } else {
        0
    }
}

/// Key `x` is of place `p` of value number `n` of kind `k`, and of no other kind.
#[verifier::opaque]
pub open spec fn is_place(vs: Seq<ValueLink>, x: nat, k: int, n: nat, p: nat) -> bool {
    &&& 0 <= k < vs.len() && p < vs[k].tokens && token_id_of(vs, x) == vs[k].first + p
    &&& number_of(vs, x, k) == Some(n)
    &&& forall|j: int| j != k ==> #[trigger] number_of(vs, x, j) is None
}

/// A key with a number is of a place.
pub proof fn lemma_is_place(vs: Seq<ValueLink>, x: nat, k: int)
    requires
        token_ranges_apart(vs) && number_of(vs, x, k) is Some,
    ensures
        is_place(vs, x, k, number_of(vs, x, k)->0, (token_id_of(vs, x) - vs[k].first) as nat),
{
    reveal(is_place);
    let w = token_id_of(vs, x);
    assert(places(vs[k], w));
    assert forall|j: int| j != k implies #[trigger] number_of(vs, x, j) is None by {
        if 0 <= j < vs.len() {
            let (a, b) = if j < k {
                (j, k)
            } else {
                (k, j)
            };
            assert(vs[a].first + vs[a].tokens <= vs[b].first || vs[b].first + vs[b].tokens
                <= vs[a].first);
            assert(!places(vs[j], w));
        }
    }
}

/// **What its place says of the rows around it**: those before it and those after it, where the
/// kind's rows are computed together.
pub proof fn lemma_place_around(vs: Seq<ValueLink>, x: nat, k: int, n: nat, p: nat)
    requires
        is_place(vs, x, k, n, p),
    ensures
        before(vs, x) == if vs[k].together {
            p
        } else {
            0
        },
        input_tokens_computed_after(vs, x) == if vs[k].together {
            (vs[k].tokens - 1 - p) as nat
        } else {
            0
        },
        starts_whole(vs, x) == (!vs[k].together || p == 0),
{
    reveal(is_place);
    assert(vs[k].together ==> vs[k].together && number_of(vs, x, k) is Some);
}

/// The key that is a token of text has none around it.
pub proof fn lemma_plain_around(vs: Seq<ValueLink>, x: nat)
    requires
        forall|k: int| #[trigger] number_of(vs, x, k) is None,
    ensures
        before(vs, x) == 0 && input_tokens_computed_after(vs, x) == 0 && starts_whole(vs, x),
{
}

/// Key `x` is the key of its token and its number.
proof fn lemma_key_back(vs: Seq<ValueLink>, x: nat, k: int)
    requires
        number_of(vs, x, k) is Some,
    ensures
        x == key_of(vs, token_id_of(vs, x), number_of(vs, x, k)->0),
{
    let (lo, s) = (low(vs) as int, span(vs) as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x - lo, s);
    vstd::arithmetic::mul::lemma_mul_is_commutative(s, (x - lo) / s);
}

/// The key of another place of the same value lies as far after it as the place.
proof fn lemma_place_at(vs: Seq<ValueLink>, x: nat, k: int, n: nat, p: nat, y: nat, r: nat)
    requires
        token_ranges_apart(vs) && is_place(vs, x, k, n, p),
        r < vs[k].tokens && y - x == r - p,
    ensures
        is_place(vs, y, k, n, r),
{
    reveal(is_place);
    lemma_key_back(vs, x, k);
    let w = vs[k].first + r;
    assert(places(vs[k], w));
    lemma_bounds(vs, 0, high(vs), k);
    assert(y == key_of(vs, w, n));
    lemma_key_says(vs, w, n);
    lemma_is_place(vs, y, k);
}

/// **Before a row that is not the first of its group stands the place before.**
pub proof fn lemma_place_before(vs: Seq<ValueLink>, x: nat)
    requires
        token_ranges_apart(vs) && before(vs, x) > 0,
    ensures
        x > 0 && !starts_whole(vs, x),
        input_tokens_computed_after(vs, (x - 1) as nat) == input_tokens_computed_after(vs, x) + 1,
        before(vs, (x - 1) as nat) == before(vs, x) - 1,
{
    let k = choose|k: int|
        0 <= k < vs.len() && (#[trigger] vs[k]).together && number_of(vs, x, k) is Some;
    lemma_is_place(vs, x, k);
    let (n, p) = (number_of(vs, x, k)->0, (token_id_of(vs, x) - vs[k].first) as nat);
    lemma_place_around(vs, x, k, n, p);
    lemma_key_back(vs, x, k);
    vstd::arithmetic::mul::lemma_mul_nonnegative(n as int, span(vs) as int);
    assert(x >= token_id_of(vs, x) && token_id_of(vs, x) >= p);
    lemma_place_at(vs, x, k, n, p, (x - 1) as nat, (p - 1) as nat);
    lemma_place_around(vs, (x - 1) as nat, k, n, (p - 1) as nat);
}

/// A row with none before it in its group may begin a piece.
pub proof fn lemma_first_whole(vs: Seq<ValueLink>, x: nat)
    requires
        token_ranges_apart(vs),
    ensures
        starts_whole(vs, x) == (before(vs, x) == 0),
{
    if exists|k: int| #[trigger] number_of(vs, x, k) is Some {
        let k = choose|k: int| #[trigger] number_of(vs, x, k) is Some;
        lemma_is_place(vs, x, k);
        lemma_place_around(
            vs,
            x,
            k,
            number_of(vs, x, k)->0,
            (token_id_of(vs, x) - vs[k].first) as nat,
        );
    } else {
        lemma_plain_around(vs, x);
    }
}

} // verus!
