//! **What a key says, from the range of the place tokens**: the lowest and the highest place token,
//! found by one look at each kind, are `low` and `high`, and so the token and the number of a key
//! are what one division gives.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;

verus! {

/// `low_from` is a first token of a kind after `k`, or `top`; `high_from` is an end of one, or 0.
proof fn lemma_range_from(vs: Seq<ValueLink>, k: nat, top: nat)
    ensures
        low_from(vs, k, top) == top || exists|i: int|
            k <= i < vs.len() && (#[trigger] vs[i]).first == low_from(vs, k, top),
        high_from(vs, k) == 0 || exists|i: int|
            k <= i < vs.len() && (#[trigger] vs[i]).first + vs[i].tokens == high_from(vs, k),
        low_from(vs, k, top) <= top,
    decreases vs.len() - k,
{
    if k < vs.len() {
        lemma_range_from(vs, k + 1, top);
        assert(vs[k as int].first == vs[k as int].first);
    }
}

/// **The least first token and the greatest end of the kinds are the range of the place tokens.**
pub proof fn lemma_range_is(vs: Seq<ValueLink>, lo: nat, hi: nat, a: int, b: int)
    requires
        0 <= a < vs.len() && 0 <= b < vs.len(),
        vs[a].first == lo && vs[b].first + vs[b].tokens == hi,
        forall|i: int|
            0 <= i < vs.len() ==> (#[trigger] vs[i]).tokens > 0 && lo <= vs[i].first && vs[i].first
                + vs[i].tokens <= hi,
    ensures
        low(vs) == lo && span(vs) == hi - lo && lo < hi,
{
    lemma_bounds(vs, 0, high(vs), a);
    lemma_bounds(vs, 0, high(vs), b);
    lemma_range_from(vs, 0, high(vs));
    assert(vs[a].tokens > 0 && vs[b].tokens > 0);
}

/// **The token and the number of key `x`**, by one division.
pub proof fn lemma_key_split(vs: Seq<ValueLink>, x: nat, lo: nat, hi: nat)
    requires
        vs.len() > 0 && low(vs) == lo && span(vs) == hi - lo && lo < hi,
    ensures
        x < lo ==> forall|k: int| #[trigger] number_of(vs, x, k) is None,
        x >= lo ==> token_id_of(vs, x) == lo + (x - lo) % (hi - lo) && lo <= token_id_of(vs, x)
            < hi,
        x >= lo ==> forall|k: int| #[trigger]
            number_of(vs, x, k) == if 0 <= k < vs.len() && places(vs[k], token_id_of(vs, x)) {
                Some(((x - lo) / (hi - lo)) as nat)
            } else {
                None::<nat>
            },
{
    if x >= lo {
        vstd::arithmetic::div_mod::lemma_mod_bound(x - lo, hi - lo);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(x - lo, hi - lo);
    }
}

/// A key whose token is no place of kind `k` reads no value of it.
pub proof fn lemma_number_place(vs: Seq<ValueLink>, x: nat, k: int)
    ensures
        number_of(vs, x, k) is Some ==> 0 <= k < vs.len() && places(vs[k], token_id_of(vs, x)),
{
}

/// Without a kind no key has a number.
pub proof fn lemma_no_number(vs: Seq<ValueLink>, x: nat)
    requires
        vs.len() == 0,
    ensures
        forall|k: int| #[trigger] number_of(vs, x, k) is None,
{
}

/// A key that reads no value begins no group and has none after it.
pub proof fn lemma_plain_ends(vs: Seq<ValueLink>, x: nat)
    requires
        forall|k: int| #[trigger] number_of(vs, x, k) is None,
    ensures
        starts_whole(vs, x) && input_tokens_computed_after(vs, x) == 0,
{
}

/// **Where a key stands in its value**: row `p` of kind `k`, and of no other kind. The first place
/// may begin a piece, and after the last one there is none.
pub proof fn lemma_place_ends(vs: Seq<ValueLink>, x: nat, k: int, p: nat)
    requires
        0 <= k < vs.len() && number_of(vs, x, k) is Some && token_id_of(vs, x) == vs[k].first + p,
        forall|j: int| j != k ==> #[trigger] number_of(vs, x, j) is None,
    ensures
        !vs[k].together || p == 0 ==> starts_whole(vs, x),
        !vs[k].together || p + 1 == vs[k].tokens ==> input_tokens_computed_after(vs, x) == 0,
{
}

/// **The four bytes of a row are those of the token that they make up**, the least first.
pub proof fn lemma_row_bytes(row: Seq<u8>, x: u32)
    requires
        row.len() == 4 && x == row[0] + 256 * row[1] + 65536 * row[2] + 16777216 * row[3],
    ensures
        u32_bytes(x) == row,
{
    let (a, b, c, d) = (row[0], row[1], row[2], row[3]);
    let y = x / 256;
    assert(x % 256 == a && y == b + 256 * c + 65536 * d);
    assert(y % 256 == b && y / 256 == c + 256 * d);
    assert((y / 256) % 256 == c && y / 256 / 256 == d);
    assert(u32_bytes(x) =~= row);
}

/// **The integer of a row of one token is the token that its four bytes are of.**
pub proof fn lemma_row_key(x: TensorDataV, k: u32)
    requires
        one_token_id(x),
        x.bytes == u32_bytes(k),
    ensures
        token_id_in(x) == k,
{
    lemma_token_id(x);
    reveal(decode_word);
    lemma_u32_bytes(k);
}

} // verus!
