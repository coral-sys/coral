//! **The key of an input token**: one number that says which token it is and which value of its
//! request it reads. Two input tokens have one key if and only if they have one token and one
//! number (`lemma_one_key`), so code that compares keys has compared both, and nothing else reads
//! how a key is laid out.
//!
//! A token that stands for no value is its own key. Place `k` of a value, of a kind whose tokens
//! begin at `first`, has the token `first + k` and the key `first + k + number * span`: `span` is
//! as wide as the place tokens of all kinds together, and the number is that of the value's bytes
//! (`crate::numbers`). In a session without a kind of value the keys are the tokens themselves.
//!
//! A step's line keeps the key (`StepLine::row`). Its token is read off it where the run is
//! compared with the lines (`run_matches_log_inputs`), so the graph never sees a number.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::{lemma_u32_bytes, u32_bytes};
use super::AuxValueKind;
use crate::numbers::ValueNumbers;
use coral_spec::model::graph::{EdgeId, StageId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::decode_word;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{TensorCodec, WordKindData, numel};
use std::sync::Arc;
use vstd::prelude::*;

pub mod before;
pub mod next_key;
pub(super) mod read;
mod key_tokens;
pub mod stands;

verus! {

/// A kind of value whose tokens stand in a prompt, as the steps read it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct ValueLink {
    /// The edge over which an input token reads the step that holds its value.
    pub edge: EdgeId,
    /// The stage of that step.
    pub stage: StageId,
    /// The token at the value's first place.
    pub first: nat,
    /// How many input tokens a value has.
    pub tokens: nat,
    /// They are computed together.
    pub together: bool,
}

/// The kinds of the rule's links, in their order. A kind whose value is for the whole request has
/// no place: session creation refuses a rule with one (`ValuesRefused::WholeRequest`).
// verus-lint: allow(no-new-open-spec): what lineage reads of each kind
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn value_links(l: LinksV) -> Seq<ValueLink> {
    Seq::new(
        l.aux_input_kinds.len(),
        |k: int|
            {
                let b = l.aux_input_kinds[k];
                ValueLink {
                    edge: b.edge,
                    stage: b.stage,
                    first: if b.places is Some {
                        b.places->0.first
                    } else {
                        0
                    },
                    tokens: if b.places is Some {
                        b.places->0.tokens
                    } else {
                        0
                    },
                    together: b.places is Some && b.places->0.together,
                }
            },
    )
}

/// Token `w` stands for a place of a value of kind `v`.
// verus-lint: allow(no-new-open-spec): one range
pub open spec fn places(v: ValueLink, w: nat) -> bool {
    v.first <= w < v.first + v.tokens
}

/// The lowest place token of the kinds from `k` on; `top` where there is none.
pub closed spec fn low_from(vs: Seq<ValueLink>, k: nat, top: nat) -> nat
    decreases vs.len() - k,
{
    if k >= vs.len() {
        top
    } else {
        let r = low_from(vs, k + 1, top);
        if vs[k as int].first < r {
            vs[k as int].first
        } else {
            r
        }
    }
}

/// One past the highest place token of the kinds from `k` on.
pub closed spec fn high_from(vs: Seq<ValueLink>, k: nat) -> nat
    decreases vs.len() - k,
{
    if k >= vs.len() {
        0
    } else {
        let r = high_from(vs, k + 1);
        if vs[k as int].first + vs[k as int].tokens > r {
            vs[k as int].first + vs[k as int].tokens
        } else {
            r
        }
    }
}

/// One past the highest place token.
pub closed spec fn high(vs: Seq<ValueLink>) -> nat {
    high_from(vs, 0)
}

/// The lowest place token. With no kind it is 0, and `token_id_of` asks first whether there is one.
pub closed spec fn low(vs: Seq<ValueLink>) -> nat {
    low_from(vs, 0, high(vs))
}

/// How far apart the keys of one token are for two numbers that follow each other.
pub closed spec fn span(vs: Seq<ValueLink>) -> nat {
    (high(vs) - low(vs)) as nat
}

/// The lowest place token of the kinds, and the span: what `key_of` adds for each number.
pub(crate) fn range_of(values: &[AuxValueKind]) -> (r: (u32, u32))
    requires
        forall|k: int|
            0 <= k < values@.len() ==> (#[trigger] values@[k]).first + values@[k].tokens
                <= u32::MAX,
    ensures
        ({
            let vs = Seq::new(values@.len(), |k: int| values@[k].link());
            r.0 == low(vs) && r.1 == span(vs)
        }),
{
    let ghost vs = Seq::new(values@.len(), |k: int| values@[k].link());
    let mut top: u32 = 0;
    let mut k: usize = values.len();
    while k > 0
        invariant
            k <= values@.len() == vs.len() && top == high_from(vs, k as nat),
            forall|i: int| 0 <= i < values@.len() ==> #[trigger] vs[i] == values@[i].link(),
            forall|i: int|
                0 <= i < values@.len() ==> (#[trigger] values@[i]).first + values@[i].tokens
                    <= u32::MAX,
        decreases k,
    {
        k -= 1;
        assert(vs[k as int] == values@[k as int].link());
        let end = values[k].first + values[k].tokens;
        if end > top {
            top = end;
        }
    }
    let mut low: u32 = top;
    let mut k: usize = values.len();
    while k > 0
        invariant
            k <= values@.len() == vs.len() && top == high(vs) && low == low_from(
                vs,
                k as nat,
                high(vs),
            ) && low <= top,
            forall|i: int| 0 <= i < values@.len() ==> #[trigger] vs[i] == values@[i].link(),
        decreases k,
    {
        k -= 1;
        assert(vs[k as int] == values@[k as int].link());
        if values[k].first < low {
            low = values[k].first;
        }
    }
    (low, top - low)
}

/// **The ledger for the kinds `values`**: as many numbers as keys of 32 bits have room for. Without
/// a kind of value it never gives one. `kept`: how many values it remembers.
pub fn ledger_for_kinds(values: &[AuxValueKind], kept: usize) -> Arc<ValueNumbers> {
    let mut k: usize = 0;
    while k < values.len()
        invariant
            k <= values@.len() && forall|i: int|
                0 <= i < k ==> (#[trigger] values@[i]).first + values@[i].tokens <= u32::MAX,
        decreases values@.len() - k,
    {
        if values[k].first > u32::MAX - values[k].tokens {
            return Arc::new(ValueNumbers::new(0, 0));
        }
        k += 1;
    }
    let (low, span) = range_of(values);
    let most = match span {
        0 => 0,
        _ => (u32::MAX - low) / span,
    };
    Arc::new(ValueNumbers::new(most, kept))
}

/// Each place token lies between the lowest and the highest.
proof fn lemma_bounds(vs: Seq<ValueLink>, k: nat, top: nat, i: int)
    requires
        k <= i < vs.len(),
    ensures
        low_from(vs, k, top) <= vs[i].first && vs[i].first + vs[i].tokens <= high_from(vs, k),
    decreases vs.len() - k,
{
    if k < i {
        lemma_bounds(vs, k + 1, top, i);
    }
}

/// **The key of token `w` that reads value number `n`.** `n` is 0 for a token that reads none.
// verus-lint: allow(no-new-open-spec): the one place that says how a key is laid out; its callers read `lemma_one_key`
pub open spec fn key_of(vs: Seq<ValueLink>, w: nat, n: nat) -> nat {
    w + n * span(vs)
}

/// The key stands for a place of some value.
pub closed spec fn valued(vs: Seq<ValueLink>, x: nat) -> bool {
    vs.len() > 0 && span(vs) > 0 && low(vs) <= x
}

/// **The token of key `x`.**
pub closed spec fn token_id_of(vs: Seq<ValueLink>, x: nat) -> nat {
    if valued(vs, x) {
        (low(vs) + (x - low(vs)) as nat % span(vs)) as nat
    } else {
        x
    }
}

/// **The number of the value of kind `k` that an input token with key `x` reads.** `None`: it reads
/// none.
pub closed spec fn number_of(vs: Seq<ValueLink>, x: nat, k: int) -> Option<nat> {
    if valued(vs, x) && 0 <= k < vs.len() && places(vs[k], token_id_of(vs, x)) {
        Some((x - low(vs)) as nat / span(vs))
    } else {
        None
    }
}

/// The token is one that a prompt may have: below every place token, or a place token of a kind.
// verus-lint: allow(no-new-open-spec): asked of each token of a prompt
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn may_stand(vs: Seq<ValueLink>, w: nat) -> bool {
    vs.len() == 0 || w < low(vs) || exists|k: int| 0 <= k < vs.len() && places(#[trigger] vs[k], w)
}

/// **A key says its token and its number**: of a token that may stand, with a number where it is a
/// place and 0 where it is not.
pub proof fn lemma_key_says(vs: Seq<ValueLink>, w: nat, n: nat)
    requires
        may_stand(vs, w),
        (vs.len() == 0 || w < low(vs)) ==> n == 0,
    ensures
        token_id_of(vs, key_of(vs, w, n)) == w,
        forall|k: int|
            0 <= k < vs.len() ==> #[trigger] number_of(vs, key_of(vs, w, n), k) == if places(
                vs[k],
                w,
            ) {
                Some(n)
            } else {
                None::<nat>
            },
{
    let (lo, s) = (low(vs), span(vs));
    if vs.len() == 0 || w < lo {
        assert(key_of(vs, w, 0) == w) by {
            vstd::arithmetic::mul::lemma_mul_basics(s as int);
        }
        assert forall|k: int| 0 <= k < vs.len() implies !places(#[trigger] vs[k], w) by {
            lemma_bounds(vs, 0, high(vs), k);
        }
    } else {
        let i = choose|i: int| 0 <= i < vs.len() && places(#[trigger] vs[i], w);
        lemma_bounds(vs, 0, high(vs), i);
        let r = (w - lo) as nat;
        assert(r < s);
        vstd::arithmetic::mul::lemma_mul_nonnegative(n as int, s as int);
        assert(key_of(vs, w, n) - lo == n * s + r);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            (n * s + r) as int,
            s as int,
            n as int,
            r as int,
        );
    }
}

/// **Two input tokens have one key if and only if they have one token and one number.**
pub proof fn lemma_one_key(vs: Seq<ValueLink>, a: (nat, nat), b: (nat, nat))
    requires
        may_stand(vs, a.0) && may_stand(vs, b.0),
        (vs.len() == 0 || a.0 < low(vs)) ==> a.1 == 0,
        (vs.len() == 0 || b.0 < low(vs)) ==> b.1 == 0,
    ensures
        key_of(vs, a.0, a.1) == key_of(vs, b.0, b.1) <==> a == b,
{
    lemma_key_says(vs, a.0, a.1);
    lemma_key_says(vs, b.0, b.1);
    if key_of(vs, a.0, a.1) == key_of(vs, b.0, b.1) {
        assert(a.0 == b.0);
        if vs.len() > 0 && a.0 >= low(vs) {
            let i = choose|i: int| 0 <= i < vs.len() && places(#[trigger] vs[i], a.0);
            assert(number_of(vs, key_of(vs, a.0, a.1), i) == Some(a.1));
            assert(number_of(vs, key_of(vs, b.0, b.1), i) == Some(b.1));
        }
    }
}

/// **How many input tokens after this one are computed together with it**, by its key: those up to
/// the last place of its value, and none of a token of text.
pub closed spec fn input_tokens_computed_after(vs: Seq<ValueLink>, x: nat) -> nat {
    if exists|k: int|
        0 <= k < vs.len() && (#[trigger] vs[k]).together && number_of(vs, x, k) is Some {
        let k = choose|k: int|
            0 <= k < vs.len() && (#[trigger] vs[k]).together && number_of(vs, x, k) is Some;
        (vs[k].first + vs[k].tokens - 1 - token_id_of(vs, x)) as nat
    } else {
        0
    }
}

/// The input token is no place but the first of a value whose tokens are computed together: a
/// beginning, a piece or a resume may start with it.
pub closed spec fn starts_whole(vs: Seq<ValueLink>, x: nat) -> bool {
    forall|k: int|
        0 <= k < vs.len() && (#[trigger] vs[k]).together && number_of(vs, x, k) is Some
            ==> token_id_of(vs, x) == vs[k].first
}

/// **With no kind of value a key is its token**, reads nothing and stands alone.
pub proof fn lemma_no_kind(vs: Seq<ValueLink>, x: nat)
    requires
        vs.len() == 0,
    ensures
        token_id_of(vs, x) == x && input_tokens_computed_after(vs, x) == 0 && starts_whole(vs, x),
        forall|k: int| #[trigger] number_of(vs, x, k) is None,
{
}

/// The key of a token of text has no number, of any kind.
pub proof fn lemma_text_no_number(vs: Seq<ValueLink>, x: nat, k: int)
    requires
        !valued(vs, x),
    ensures
        number_of(vs, x, k) is None,
{
}

/// A token below every place token is no place of a value.
pub proof fn lemma_below_all(vs: Seq<ValueLink>, x: nat)
    requires
        forall|k: int| 0 <= k < vs.len() ==> x < (#[trigger] vs[k]).first,
    ensures
        !valued(vs, x),
{
    if vs.len() > 0 {
        lemma_low_below(vs, 0, high(vs), x);
        lemma_bounds(vs, 0, high(vs), 0);
    }
}

/// The lowest place token is above every number that all of them, and `top`, are above.
proof fn lemma_low_below(vs: Seq<ValueLink>, k: nat, top: nat, x: nat)
    requires
        forall|i: int| 0 <= i < vs.len() ==> x < (#[trigger] vs[i]).first,
    ensures
        low_from(vs, k, top) == top || x < low_from(vs, k, top),
    decreases vs.len() - k,
{
    if k < vs.len() {
        lemma_low_below(vs, k + 1, top, x);
        assert(x < vs[k as int].first);
    }
}

/// Without a kind of value, no key stands for a place of a value.
pub proof fn lemma_plain_none(vs: Seq<ValueLink>, x: nat)
    requires
        vs.len() == 0,
    ensures
        !valued(vs, x),
{
}

// ---------------------------------------------------------------- Keys as rows of bytes
/// The input token is one integer of four bytes.
// verus-lint: allow(no-new-open-spec): the form of a row that has a key
pub open spec fn one_token_id(x: TensorDataV) -> bool {
    x.codec == TensorCodec::Int(WordKindData::U32) && numel(x.shape) == 1 && x.bytes.len() == 4
}

/// The key of input token `i`, where each has four bytes.
pub fn key_at(b: &[u8], i: usize) -> (x: u32)
    requires
        4 * i + 4 <= b@.len(),
    ensures
        u32_bytes(x) == b@.subrange(4 * i, 4 * i + 4),
{
    assert(b.len() == b@.len());
    let at = 4 * i;
    let x = b[at] as u32 + 256 * (b[at + 1] as u32) + 65536 * (b[at + 2] as u32) + 16777216 * (b[at
        + 3] as u32);
    proof {
        read::lemma_row_bytes(b@.subrange(4 * i, 4 * i + 4), x);
    }
    x
}

/// Writes the key of input token `i`, in four bytes.
pub fn put_key(b: &mut Vec<u8>, i: usize, x: u32)
    requires
        4 * i + 4 <= old(b)@.len(),
    ensures
        final(b)@.len() == old(b)@.len() && final(b)@.subrange(4 * i, 4 * i + 4) == u32_bytes(x),
        forall|j: int|
            0 <= j < old(b)@.len() && !(4 * i <= j < 4 * i + 4) ==> #[trigger] final(b)@[j] == old(
                b,
            )@[j],
{
    assert(b.len() == b@.len());
    let at = 4 * i;
    b.set(at, (x % 256) as u8);
    b.set(at + 1, (x / 256 % 256) as u8);
    b.set(at + 2, (x / 256 / 256 % 256) as u8);
    b.set(at + 3, (x / 256 / 256 / 256) as u8);
    assert(b@.subrange(4 * i, 4 * i + 4) =~= u32_bytes(x));
}

/// The integer of an input token.
// verus-lint: allow(no-new-open-spec): the first token of a row
pub open spec fn token_id_in(x: TensorDataV) -> nat {
    x.words()[0] as nat
}

/// **The input token that the key `x` stands for.** Without a kind of value it is `x`, whatever its
/// form.
// verus-lint: allow(no-new-open-spec): what a run holds at a step whose line has the key `x`
pub open spec fn token_of_key(vs: Seq<ValueLink>, x: TensorDataV) -> TensorDataV {
    if valued(vs, token_id_in(x)) {
        TensorDataV { bytes: u32_bytes(token_id_of(vs, token_id_in(x)) as u32), ..x }
    } else {
        x
    }
}

/// Without a kind of value a key is the input token itself.
pub proof fn lemma_token_of_key_none(vs: Seq<ValueLink>, x: TensorDataV)
    requires
        vs.len() == 0,
    ensures
        token_of_key(vs, x) == x,
{
}

/// The integer of the input token that a key stands for is the key's token.
pub proof fn lemma_token_row(vs: Seq<ValueLink>, x: TensorDataV)
    requires
        one_token_id(x),
    ensures
        one_token_id(token_of_key(vs, x)),
        token_id_in(token_of_key(vs, x)) == token_id_of(vs, token_id_in(x)),
{
    if valued(vs, token_id_in(x)) {
        let (w, y) = (token_id_of(vs, token_id_in(x)), token_of_key(vs, x));
        lemma_token_id(x);
        vstd::arithmetic::div_mod::lemma_mod_decreases((token_id_in(x) - low(vs)) as nat, span(vs));
        assert(w <= token_id_in(x)) by {
            vstd::arithmetic::div_mod::lemma_mod_decreases(
                (token_id_in(x) - low(vs)) as nat,
                span(vs),
            );
        }
        lemma_u32_bytes(w as u32);
        lemma_token_id(y);
        assert(y.cell(0) =~= u32_bytes(w as u32));
    }
}

/// The integer of an input token of one integer is that of its four bytes, and fits 32 bits.
proof fn lemma_token_id(x: TensorDataV)
    requires
        one_token_id(x),
    ensures
        x.words().len() == 1 && x.words()[0] == decode_word(WordKindData::U32.den(), x.bytes) && 0
            <= x.words()[0] <= u32::MAX,
{
    reveal(decode_word);
    assert(x.cell_width() == 4);
    assert(x.cell(0) =~= x.bytes);
}

// ---------------------------------------------------------------- Controls
/// A place of another request's value has another key than the same place of one's own.
proof fn lemma_other_value_other_key(vs: Seq<ValueLink>, w: nat, n: nat, m: nat)
    requires
        vs.len() > 0 && low(vs) <= w && may_stand(vs, w),
        n != m,
    ensures
        key_of(vs, w, n) != key_of(vs, w, m),
{
    lemma_one_key(vs, (w, n), (w, m));
}

} // verus!
pub mod text_key;
