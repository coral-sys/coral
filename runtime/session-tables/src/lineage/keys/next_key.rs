//! **The key after a key**: a row that is computed together with rows after it is followed by the
//! next place of the same value, and that one is no beginning.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;

verus! {

/// No two kinds have a token in common.
// verus-lint: allow(no-new-open-spec): the premise that the graph's kinds and the rule's give
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn token_ranges_apart(vs: Seq<ValueLink>) -> bool {
    forall|a: int, b: int|
        0 <= a < b < vs.len() ==> (#[trigger] vs[a]).first + vs[a].tokens <= (
        #[trigger] vs[b]).first || vs[b].first + vs[b].tokens <= vs[a].first
}

/// A token of text is computed alone.
pub proof fn lemma_plain_alone(vs: Seq<ValueLink>, x: nat)
    requires
        !valued(vs, x),
    ensures
        input_tokens_computed_after(vs, x) == 0 && starts_whole(vs, x),
{
}

/// A place token is no token of text.
pub proof fn lemma_place_low(vs: Seq<ValueLink>, w: nat, k: int)
    requires
        0 <= k < vs.len() && places(vs[k], w),
    ensures
        low(vs) <= w,
{
    lemma_bounds(vs, 0, high(vs), k);
}

/// Only a place of a value reads one.
pub proof fn lemma_read_valued(vs: Seq<ValueLink>, x: nat, k: int)
    requires
        number_of(vs, x, k) is Some,
    ensures
        valued(vs, x),
{
}

/// Of a single kind whose rows are computed together, the beginning is the first place alone.
pub proof fn lemma_starts(vs: Seq<ValueLink>, x: nat, k: int)
    requires
        vs.len() == 1 && k == 0 && vs[k].together && number_of(vs, x, k) is Some,
    ensures
        starts_whole(vs, x) == (token_id_of(vs, x) == vs[k].first),
{
    assert(vs[k].together);
}

/// The key after one that is not the last place of its value has the next token and the same
/// number.
proof fn lemma_following_token_id(vs: Seq<ValueLink>, x: nat, k: int)
    requires
        0 <= k < vs.len(),
        number_of(vs, x, k) is Some,
        token_id_of(vs, x) + 1 < vs[k].first + vs[k].tokens,
    ensures
        valued(vs, x + 1) && token_id_of(vs, x + 1) == token_id_of(vs, x) + 1,
        number_of(vs, x + 1, k) == number_of(vs, x, k),
{
    let (lo, s) = (low(vs) as int, span(vs) as int);
    let y = x - lo;
    lemma_bounds(vs, 0, high(vs), k);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(y, s);
    vstd::arithmetic::div_mod::lemma_mod_bound(y, s);
    vstd::arithmetic::mul::lemma_mul_is_commutative(s, y / s);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(y + 1, s, y / s, y % s + 1);
}

/// **After a row that has others of its group after it stands no beginning, and it has one fewer.**
pub proof fn lemma_next_key(vs: Seq<ValueLink>, x: nat)
    requires
        token_ranges_apart(vs),
        input_tokens_computed_after(vs, x) > 0,
    ensures
        !starts_whole(vs, x + 1),
        input_tokens_computed_after(vs, x + 1) == input_tokens_computed_after(vs, x) - 1,
{
    let k = choose|k: int|
        0 <= k < vs.len() && (#[trigger] vs[k]).together && number_of(vs, x, k) is Some;
    lemma_following_token_id(vs, x, k);
    assert(vs[k].together && number_of(vs, x + 1, k) is Some && token_id_of(vs, x + 1)
        != vs[k].first);
    let k2 = choose|k2: int|
        0 <= k2 < vs.len() && (#[trigger] vs[k2]).together && number_of(vs, x + 1, k2) is Some;
    if k2 < k {
        assert(vs[k2].first + vs[k2].tokens <= vs[k].first || vs[k].first + vs[k].tokens
            <= vs[k2].first);
    } else if k < k2 {
        assert(vs[k].first + vs[k].tokens <= vs[k2].first || vs[k2].first + vs[k2].tokens
            <= vs[k].first);
    }
}

} // verus!
