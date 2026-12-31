//! **What a key says of the input token that it stands for**, once it is known what that is: a
//! place of a value of one kind (`lemma_key_of_place`) or a token of text (`lemma_key_of_text`). It
//! also says what a client's input token says of its token, whatever number format it came in
//! (`lemma_client_token_id`), and how an input token of four bytes is read and written.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::super::record::{input_token_at, input_tokens_of};
#[cfg(verus_keep_ghost)]
use super::super::schema_ok;
use super::super::StepSchema;
#[cfg(verus_keep_ghost)]
pub use super::next_key::token_ranges_apart;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::valued::{kind_apart, two_apart, value_edges_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, CodecId, Scalar};
use vstd::prelude::*;

verus! {

/// A token stands for a place of one kind at most.
pub proof fn lemma_one_kind(vs: Seq<ValueLink>, w: nat, a: int, b: int)
    requires
        token_ranges_apart(vs) && 0 <= a < vs.len() && 0 <= b < vs.len(),
        places(vs[a], w) && places(vs[b], w),
    ensures
        a == b,
{
    if a < b {
        assert(vs[a].first + vs[a].tokens <= vs[b].first || vs[b].first + vs[b].tokens
            <= vs[a].first);
    } else if b < a {
        assert(vs[b].first + vs[b].tokens <= vs[a].first || vs[a].first + vs[a].tokens
            <= vs[b].first);
    }
}

/// A place token is not below the lowest one.
pub proof fn lemma_place_above(vs: Seq<ValueLink>, k: int, w: nat)
    requires
        0 <= k < vs.len() && places(vs[k], w),
    ensures
        low(vs) <= w && span(vs) > 0,
{
    lemma_bounds(vs, 0, high(vs), k);
}

/// **The key of a place of a value**: it says the token, the number for its own kind and none for
/// another, how many places of the value are still to come, and whether it is the first.
pub proof fn lemma_key_of_place(vs: Seq<ValueLink>, k: int, w: nat, n: nat)
    requires
        token_ranges_apart(vs) && 0 <= k < vs.len() && places(vs[k], w),
    ensures
        token_id_of(vs, key_of(vs, w, n)) == w,
        forall|j: int|
            0 <= j < vs.len() ==> #[trigger] number_of(vs, key_of(vs, w, n), j) == if j == k {
                Some(n)
            } else {
                None::<nat>
            },
        input_tokens_computed_after(vs, key_of(vs, w, n)) == if vs[k].together {
            (vs[k].first + vs[k].tokens - 1 - w) as nat
        } else {
            0
        },
        !starts_whole(vs, key_of(vs, w, n)) ==> w != vs[k].first,
        key_of(vs, w + 1, n) == key_of(vs, w, n) + 1,
{
    let x = key_of(vs, w, n);
    lemma_place_above(vs, k, w);
    lemma_key_says(vs, w, n);
    assert forall|j: int| 0 <= j < vs.len() implies #[trigger] number_of(vs, x, j) == if j == k {
        Some(n)
    } else {
        None::<nat>
    } by {
        if places(vs[j], w) {
            lemma_one_kind(vs, w, j, k);
        }
    }
    if vs[k].together {
        assert(number_of(vs, x, k) is Some);
        let j = choose|j: int|
            0 <= j < vs.len() && (#[trigger] vs[j]).together && number_of(vs, x, j) is Some;
        assert(j == k);
    }
}

/// **The key of a token of text is the token**: it reads no value, and it is computed alone.
pub proof fn lemma_key_of_text(vs: Seq<ValueLink>, w: nat)
    requires
        w < low(vs),
    ensures
        token_id_of(vs, w) == w && !valued(vs, w) && input_tokens_computed_after(vs, w) == 0
            && starts_whole(vs, w),
        forall|j: int| #[trigger] number_of(vs, w, j) is None,
{
}

// ---------------------------------------------------------------- Rows of one token
/// Two input tokens of one integer that say the same token mean the same.
pub proof fn lemma_same_token_id(x: TensorDataV, y: TensorDataV, cx: CodecEnv)
    requires
        one_token_id(x) && one_token_id(y) && token_id_in(x) == token_id_in(y),
    ensures
        x.meaning(cx) == y.meaning(cx),
{
    lemma_token_id(x);
    lemma_token_id(y);
    assert(x.meaning(cx)->0 =~= y.meaning(cx)->0);
}

/// The token of an input token whose bytes are those of `k`.
pub proof fn lemma_token_id_read(x: TensorDataV, k: u32)
    requires
        one_token_id(x) && x.bytes == u32_bytes(k),
    ensures
        token_id_in(x) == k,
{
    lemma_token_id(x);
    lemma_u32_bytes(k);
}

/// **A client's input token that means what an input token of one integer means says that token**,
/// whatever number format it has: one that some table decodes means nothing where the table has no
/// number for it.
pub proof fn lemma_client_token_id(a: TensorDataV, b: TensorDataV)
    requires
        one_token_id(b),
        forall|cx: CodecEnv| #[trigger] a.meaning(cx) == b.meaning(cx),
    ensures
        a.words()[0] == token_id_in(b),
{
    lemma_token_id(b);
    let cx = CodecEnv {
        decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>| Scalar::NonFinite,
        float: ISet::empty(),
    };
    let (x, y) = (a.meaning(cx), b.meaning(cx));
    assert(y is Some && y->0.len() == 1 && y->0[0] == b.words()[0] as real);
    assert(x == y);
    match a.codec {
        TensorCodec::Int(_) => {
            assert(x->0.len() == a.count() && x->0[0] == a.words()[0] as real);
        },
        TensorCodec::Table(c) => {
            reveal(TensorDataV::table_meaning);
            if a.count() > 0 {
                let id = CodecId(c.0 as nat);
                assert(!((cx.decode)(id, 0, seq![a.cell(0)]) is Finite));
            }
        },
    }
}

// ---------------------------------------------------------------- Rows of four bytes
/// A schema whose input tokens are one number of four bytes each.
// verus-lint: allow(no-new-open-spec): three fields, which verified startup checks where the rule takes an auxiliary input
pub open spec fn token_id_form(g: StepSchema) -> bool {
    g.input_form.codec == TensorCodec::Int(WordKindData::U32) && g.input_form.shape@.len() == 0
        && g.input_form.width == 4
}

/// **What verified startup found of a schema with a kind of value.**
pub proof fn lemma_kinds_formed(g: StepSchema)
    requires
        schema_ok(g) && g.values@.len() > 0,
    ensures
        token_id_form(g) && token_ranges_apart(g.links()),
        forall|k: int| 0 <= k < g.links().len() ==> (#[trigger] g.links()[k]).tokens > 0,
{
    reveal(value_edges_ok);
    let vs = g.links();
    assert forall|a: int, b: int| 0 <= a < b < vs.len() implies (#[trigger] vs[a]).first
        + vs[a].tokens <= (#[trigger] vs[b]).first || vs[b].first + vs[b].tokens <= vs[a].first by {
        assert(two_apart(g.values@[a], g.values@[b]));
    }
    assert forall|k: int| 0 <= k < vs.len() implies (#[trigger] vs[k]).tokens > 0 by {
        assert(kind_apart(g, g.values@[k]));
    }
}

/// Input token `i` of the bytes `b` in such a schema.
pub proof fn lemma_token_id_at(g: StepSchema, b: Seq<u8>, i: int)
    requires
        token_id_form(g) && 0 <= i < b.len() / 4,
    ensures
        one_token_id(input_token_at(g, b, i)) && input_token_at(g, b, i).bytes == b.subrange(
            4 * i,
            4 * i + 4,
        ),
        input_tokens_of(g, b).len() == b.len() / 4 && input_tokens_of(g, b)[i] == input_token_at(
            g,
            b,
            i,
        ),
{
    let w = g.input_form.width as int;
    assert(i * w == 4 * i) by {
        vstd::arithmetic::mul::lemma_mul_is_commutative(i, w);
        vstd::arithmetic::mul::lemma_mul_inequality(w, 4, i);
        vstd::arithmetic::mul::lemma_mul_inequality(4, w, i);
    }
    assert(numel(input_token_at(g, b, i).shape) == 1) by {
        reveal_with_fuel(numel, 1);
    }
}

/// Writing the key of one input token leaves the others as they are.
pub proof fn lemma_key_put(g: StepSchema, b: Seq<u8>, b2: Seq<u8>, i: int, x: u32)
    requires
        token_id_form(g) && 0 <= i < b.len() / 4 && b2.len() == b.len(),
        b2.subrange(4 * i, 4 * i + 4) == u32_bytes(x),
        forall|j: int| 0 <= j < b.len() && !(4 * i <= j < 4 * i + 4) ==> #[trigger] b2[j] == b[j],
    ensures
        token_id_in(input_token_at(g, b2, i)) == x,
        forall|j: int|
            0 <= j < b.len() / 4 && j != i ==> #[trigger] input_token_at(g, b2, j)
                == input_token_at(g, b, j),
{
    lemma_token_id_at(g, b2, i);
    lemma_token_id_read(input_token_at(g, b2, i), x);
    assert forall|j: int| 0 <= j < b.len() / 4 && j != i implies #[trigger] input_token_at(g, b2, j)
        == input_token_at(g, b, j) by {
        lemma_token_id_at(g, b2, j);
        lemma_token_id_at(g, b, j);
        assert(b2.subrange(4 * j, 4 * j + 4) =~= b.subrange(4 * j, 4 * j + 4));
    }
}

} // verus!
