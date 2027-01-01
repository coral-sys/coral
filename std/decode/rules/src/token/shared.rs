//! **What the token rules share**: what a token is, the request's parameters, the feed rule, the
//! commit rule and the cut (stop tokens and budget). A token step's output is one token, and a
//! request's tokens are sent in step order.
//!
//! A request's parameters:
//! - `max_new`: one word, how many tokens it asks for
//! - `stop`: its stop tokens, any number of words; absent means none
//! - `sampling`: four words, temperature, top-k as i32, and top-p and min-p, with every number but
//!   top-k as f32 bits; a positive temperature or min-p below the smallest normal f32 is refused
//! - `seed`: two words, the low and high halves of the random stream's number; absent means that
//!   the number drawn by the engine is used
#[cfg(verus_keep_ghost)]
use crate::token::stream::chain_commit;
#[cfg(verus_keep_ghost)]
use crate::token::cut;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::{rows_of, Chunk, StepOutput, Request, TensorData, TensorRef};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqInput, input_tokens, input_tensor};
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::aux_inputs::place_for;
use coral_runtime_plugin::plugin::aux_inputs::stands_for;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{ints, lemma_row_word, tensors};
use vstd::array::array_as_slice;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Tokens and parameters
/// `t` is one integer in `0 .. vocab`: a token.
// verus-lint: allow(no-new-open-spec): what a token is; every token rule's valid set and its history read it
pub open spec fn token(t: TensorDataV, vocab: nat) -> bool {
    t.wf() && t.codec is Int && t.count() == 1 && 0 <= t.words()[0] < vocab
}

/// Two integer tensors hold the same words, so they mean the same to every codec environment.
// verus-lint: allow(no-new-open-spec): a two-clause comparison the commit rule and the history both unfold
pub open spec fn same_words(a: TensorDataV, b: TensorDataV) -> bool {
    a.codec is Int && b.codec is Int && a.words() == b.words()
}

/// `t` is a well-formed integer tensor with `n` words (any number when `n` is `None`), each at most
/// `u32::MAX`.
pub closed spec fn u32_words(t: TensorDataV, n: Option<nat>) -> bool {
    &&& t.wf() && t.codec is Int
    &&& n matches Some(k) ==> t.count() == k
    &&& forall|i: int| 0 <= i < t.count() ==> 0 <= #[trigger] t.words()[i] <= u32::MAX
}

/// The request has a prompt, its budget (one word), its sampling settings (four words, neither the
/// temperature nor min-p a positive subnormal) and, if it names them, well-formed stop tokens and a
/// well-formed seed (two words).
pub closed spec fn params_ok(q: ReqInput) -> bool {
    &&& has_nonempty_prompt(q)
    &&& q.param("max_new"@) matches Some(t) && u32_words(t, Some(1))
    &&& q.param("sampling"@) matches Some(t) && u32_words(t, Some(4)) && !subnormal(t.words()[0])
        && !subnormal(t.words()[3])
    &&& q.param("stop"@) matches Some(t) ==> u32_words(t, None)
    &&& q.param("seed"@) matches Some(t) ==> u32_words(t, Some(2))
}

/// The request has a prompt, its first input, of at least one row. Admission checks the inputs
/// after it against the links' kinds of auxiliary input (`aux_inputs_fit`), for every rule.
pub closed spec fn has_nonempty_prompt(q: ReqInput) -> bool {
    q.inputs.len() >= 1 && q.inputs[0].data.rows() >= 1
}

/// **The request's prompt is well formed, and every row of it is a token** of a vocabulary of
/// `vocab` tokens.
#[verifier::opaque]
pub open spec fn prompt_tokens(q: ReqInput, vocab: nat) -> bool {
    &&& input_tensor(q).wf()
    &&& forall|i: int|
        0 <= i < input_tokens(q).len() ==> token(#[trigger] input_tokens(q)[i], vocab)
}

/// **The prompt is well formed, and every row of it is a token or a placeholder**: a token of a
/// vocabulary of `vocab` tokens, or an integer that stands for a row of an auxiliary input of one
/// of `l`'s kinds.
#[verifier::opaque]
pub open spec fn prompt_tokens_or_placeholders(q: ReqInput, vocab: nat, l: LinksV) -> bool {
    &&& input_tensor(q).wf()
    &&& forall|i: int|
        0 <= i < input_tokens(q).len() ==> token_or_placeholder(
            #[trigger] input_tokens(q)[i],
            vocab,
            l,
        )
}

/// `t` is one integer: a token below `vocab`, or a placeholder of one of `l`'s kinds.
// verus-lint: allow(no-new-open-spec): what a row of a prompt is, which the rule's reader takes apart
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn token_or_placeholder(t: TensorDataV, vocab: nat, l: LinksV) -> bool {
    &&& t.wf() && t.codec is Int && t.count() == 1
    &&& token(t, vocab) || exists|k: int|
        0 <= k < l.aux_input_kinds.len() && place_for(
            #[trigger] l.aux_input_kinds[k],
            t.words()[0],
        ) is Some
}

/// The f32 bits `b` are a positive subnormal. `Sample` states min-p up to a relative band, which
/// does not cover a min-p that small. A temperature that small is refused since the devices do not
/// read it alike: the GPUs' sampler divides by it as it is, the TPU's by the smallest normal
/// number.
pub closed spec fn subnormal(b: int) -> bool {
    1 <= b < 0x80_0000
}

/// How many tokens the request asks for.
pub closed spec fn max_new(q: ReqInput) -> nat {
    q.param("max_new"@)->0.words()[0] as nat
}

/// The request's stop tokens.
pub closed spec fn stops(q: ReqInput) -> Seq<int> {
    match q.param("stop"@) {
        Some(t) => t.words(),
        None => Seq::empty(),
    }
}

/// The word of an integer tensor that has one; `None` for any other tensor.
pub fn one_word(t: &TensorRef<'_>) -> (w: Option<i128>)
    ensures
        w is Some <==> t@.wf() && t@.codec is Int && t@.count() == 1,
        w matches Some(x) ==> x == t@.words()[0],
{
    let w = t.words()?;
    if w.len() == 1 {
        w.word(0)
    } else {
        None
    }
}

/// A check that implies `u32_words`: with `any`, for any number of words, else for `n`.
fn u32_words_check(t: &TensorRef<'_>, n: usize, any: bool) -> (b: bool)
    ensures
        b ==> u32_words(
            t@,
            if any {
                None
            } else {
                Some(n as nat)
            },
        ),
{
    let Some(words) = t.words() else { return false };
    let count = words.len();
    if !any && count != n {
        return false;
    }
    let mut i: usize = 0;
    while i < count
        invariant
            words@ == t@.words(),
            count == t@.count(),
            i <= count,
            forall|k: int| 0 <= k < i ==> 0 <= #[trigger] t@.words()[k] <= u32::MAX,
        decreases count - i,
    {
        let Some(w) = words.word(i) else { return false };
        if w < 0 || w > u32::MAX as i128 {
            return false;
        }
        i += 1;
    }
    true
}

/// A check that implies `params_ok`.
#[allow(clippy::len_zero, reason = "Verus specifies len, which the proof reads")]
pub fn params_check(q: &Request) -> (b: bool)
    ensures
        b ==> params_ok(q.den()),
{
    let budget = match q.param("max_new") {
        Some(t) => u32_words_check(&t, 1, false),
        None => false,
    };
    let sampling = match q.param("sampling") {
        Some(t) => u32_words_check(&t, 4, false) && match t.words() {
            Some(w) => match (w.word(0), w.word(3)) {
                (Some(temperature), Some(min_p)) => (temperature == 0 || temperature >= 0x80_0000)
                    && (min_p == 0 || min_p >= 0x80_0000),
                _ => false,
            },
            None => false,
        },
        None => false,
    };
    let stop = match q.param("stop") {
        Some(t) => u32_words_check(&t, 0, true),
        None => true,
    };
    let seed = match q.param("seed") {
        Some(t) => u32_words_check(&t, 2, false),
        None => true,
    };
    let prompt = q.inputs.len() >= 1 && rows_of(&q.inputs[0].data) >= 1;
    prompt && budget && sampling && stop && seed
}

/// A check that implies `prompt_tokens`, in one pass over the prompt. A prompt that is not a list
/// of single integers is refused.
pub fn prompt_check(q: &Request, vocab: u64) -> (b: bool)
    requires
        params_ok(q.den()),
    ensures
        b ==> prompt_tokens(q.den(), vocab as nat),
{
    let t = q.inputs[0].data.as_ref();
    let Some(words) = t.words() else { return false };
    let count = words.len();
    if count as u64 != rows_of(&q.inputs[0].data) {
        return false;
    }
    let mut i: usize = 0;
    while i < count
        invariant
            words@ == t@.words(),
            count == t@.count(),
            i <= count,
            forall|k: int| 0 <= k < i ==> 0 <= #[trigger] t@.words()[k] < vocab,
        decreases count - i,
    {
        let Some(w) = words.word(i) else { return false };
        let past = w >= vocab as i128;
        if w < 0 || past {
            return false;
        }
        i += 1;
    }
    proof {
        assert(q.den().inputs[0].data == t@);
        lemma_prompt_tokens(q.den(), vocab as nat);
    }
    true
}

/// A check that implies `prompt_tokens_or_placeholders`, in one pass over the prompt.
pub fn prompt_tokens_or_placeholders_check(q: &Request, vocab: u64, l: &Links) -> (b: bool)
    requires
        params_ok(q.den()),
    ensures
        b ==> prompt_tokens_or_placeholders(q.den(), vocab as nat, l@),
{
    let t = q.inputs[0].data.as_ref();
    let Some(words) = t.words() else { return false };
    let count = words.len();
    if count as u64 != rows_of(&q.inputs[0].data) {
        return false;
    }
    let mut i: usize = 0;
    while i < count
        invariant
            words@ == t@.words(),
            count == t@.count() && t@.wf() && t@.codec is Int && t@.count() == t@.rows(),
            t@ == input_tensor(q.den()),
            i <= count,
            forall|k: int|
                0 <= k < i ==> token_or_placeholder(
                    #[trigger] input_tokens(q.den())[k],
                    vocab as nat,
                    l@,
                ),
        decreases count - i,
    {
        let Some(w) = words.word(i) else { return false };
        if (w < 0 || w >= vocab as i128) && !stands_for(l, w) {
            return false;
        }
        proof {
            lemma_row_word(t@, i as int);
            assert(input_tokens(q.den())[i as int] == t@.row(i as int));
        }
        i += 1;
    }
    proof {
        reveal(prompt_tokens_or_placeholders);
    }
    true
}

/// If a prompt has one integer a row, each at least 0 and below `vocab`, its rows are tokens.
proof fn lemma_prompt_tokens(q: ReqInput, vocab: nat)
    requires
        input_tensor(q).wf(),
        input_tensor(q).codec is Int,
        input_tensor(q).count() == input_tensor(q).rows(),
        forall|k: int|
            0 <= k < input_tensor(q).count() ==> 0 <= #[trigger] input_tensor(q).words()[k] < vocab,
    ensures
        prompt_tokens(q, vocab),
{
    reveal(prompt_tokens);
    let rows = input_tokens(q);
    assert forall|k: int| 0 <= k < rows.len() implies token(#[trigger] rows[k], vocab) by {
        lemma_row_word(input_tensor(q), k);
    }
}

/// **The most steps a token request's chain has**: its prompt's rows, then `max_new` outputs, the
/// first of which is computed at the last prompt row.
pub closed spec fn token_max_steps(q: ReqInput) -> nat {
    (q.inputs[0].data.rows() + max_new(q) - 1) as nat
}

/// `token_max_steps`, executable; `None` when it does not fit a `u64`.
pub fn token_max_steps_exec(q: &Request) -> (n: Option<u64>)
    requires
        params_ok(q.den()),
    ensures
        match n {
            Some(k) => k == token_max_steps(q.den()),
            None => token_max_steps(q.den()) > u64::MAX,
        },
{
    let rows = rows_of(&q.inputs[0].data);
    let budget = match q.param("max_new") {
        Some(t) => one_word(&t)? as u64,
        None => 0,
    };
    let n = rows as u128 + budget as u128 - 1;
    if n > u64::MAX as u128 {
        None
    } else {
        Some(n as u64)
    }
}

/// Either the cut stops at a stop token, or it sends every token there is, up to `budget`.
proof fn lemma_cut_full(ws: Seq<int>, stop: Seq<int>, budget: nat)
    ensures
        cut_stops(ws, stop, budget) || cut_len(ws, stop, budget) == if ws.len() < budget {
            ws.len()
        } else {
            budget
        },
    decreases ws.len(),
{
    if ws.len() > 0 && budget > 0 && !stop.contains(ws[0]) {
        lemma_cut_full(ws.drop_first(), stop, (budget - 1) as nat);
    }
}

/// **An accepted request's temperature is no positive subnormal**, for a reader outside this
/// module: its f32 bits are 0, or those of the smallest normal number or more.
pub proof fn lemma_no_tiny_temperature(q: ReqInput)
    requires
        params_ok(q),
    ensures
        !(1 <= q.param("sampling"@)->0.words()[0] < 0x80_0000),
{
}

/// What `params_ok` says of the sampling settings and the seed, for a reader outside this module.
pub proof fn lemma_params_words(q: ReqInput)
    requires
        params_ok(q),
    ensures
        q.param("sampling"@) matches Some(t) && t.wf() && t.codec is Int && t.count() == 4
            && forall|i: int| 0 <= i < 4 ==> 0 <= #[trigger] t.words()[i] <= u32::MAX,
        q.param("seed"@) matches Some(t) ==> t.wf() && t.codec is Int && t.count() == 2 && forall|
            i: int,
        |
            0 <= i < 2 ==> 0 <= #[trigger] t.words()[i] <= u32::MAX,
{
}

/// A request with its parameters has its sampling settings.
pub proof fn lemma_params_sampling(q: ReqInput)
    requires
        params_ok(q),
    ensures
        q.param("sampling"@) is Some,
{
}

// ---------------------------------------------------------------- Feeding
/// **The token feed rule**: a step that follows a step outside the record is fed the token of the
/// output committed there, in the input node's own format (an `i64` sample fed to an `i32` token
/// leaf, say), so the numbers agree, not the bytes. Integers, not shapes, are compared: a token row
/// is one integer. A step that follows a candidate may be fed any token of the vocabulary;
/// `token_commit_ok` keeps the step only if that token is the candidate's output. Every input is a
/// token of the vocabulary, a draft token too, because the model looks it up in its embedding
/// table.
pub closed spec fn token_feed_ok(
    last: Seq<Option<TensorDataV>>,
    up: Seq<Option<u32>>,
    fed: Seq<TensorDataV>,
    vocab: nat,
) -> bool {
    &&& last.len() == up.len()
    &&& fed.len() == up.len()
    &&& forall|j: int|
        0 <= j < up.len() ==> (up[j] is None ==> (#[trigger] last[j]) is Some && same_words(
            last[j]->0,
            fed[j],
        ))
    &&& forall|j: int| 0 <= j < fed.len() ==> token(#[trigger] fed[j], vocab)
}

/// What `token_feed_ok` says of a step `j` that follows no candidate, for a reader outside this
/// module.
pub proof fn lemma_token_feed(
    last: Seq<Option<TensorDataV>>,
    up: Seq<Option<u32>>,
    fed: Seq<TensorDataV>,
    vocab: nat,
    j: int,
)
    requires
        token_feed_ok(last, up, fed, vocab),
        0 <= j < up.len(),
        up[j] is None,
    ensures
        j < last.len() && j < fed.len(),
        last[j] is Some && same_words(last[j]->0, fed[j]),
{
}

/// Two well-formed integer tensors hold the same words: the same numbers, whatever their widths. A
/// malformed tensor is the same as no other.
pub fn words_same(a: &TensorRef<'_>, b: &TensorRef<'_>) -> (e: bool)
    ensures
        e == (a@.wf() && b@.wf() && same_words(a@, b@)),
{
    let (Some(x), Some(y)) = (a.words(), b.words()) else { return false };
    let n = x.len();
    if n != y.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < n
        invariant
            x@ == a@.words() && y@ == b@.words(),
            n == a@.count() && n == b@.count(),
            i <= n,
            forall|k: int| 0 <= k < i ==> a@.words()[k] == b@.words()[k],
        decreases n - i,
    {
        if x.word(i) != y.word(i) {
            assert(a@.words()[i as int] != b@.words()[i as int]);
            return false;
        }
        i += 1;
    }
    assert(a@.words() =~= b@.words());
    true
}

/// A check that implies `token`.
fn is_token(t: &TensorRef<'_>, vocab: u64) -> (b: bool)
    ensures
        b ==> token(t@, vocab as nat),
{
    match one_word(t) {
        Some(w) => 0 <= w && w < vocab as i128,
        None => false,
    }
}

/// A check that implies `token_feed_ok`.
pub fn token_feed_check(
    last: &[Option<TensorRef<'_>>],
    up: &[Option<u32>],
    fed: &[TensorRef<'_>],
    vocab: u64,
) -> (ok: bool)
    ensures
        ok ==> token_feed_ok(last_views(last@), up@, tensors(fed@), vocab as nat),
{
    if last.len() != up.len() || fed.len() != up.len() {
        return false;
    }
    let mut j: usize = 0;
    while j < up.len()
        invariant
            last@.len() == up@.len(),
            fed@.len() == up@.len(),
            j <= up@.len(),
            forall|i: int|
                0 <= i < j ==> (up@[i] is None ==> (#[trigger] last_views(last@)[i]) is Some
                    && same_words(last_views(last@)[i]->0, tensors(fed@)[i])),
            forall|i: int| 0 <= i < j ==> token(#[trigger] tensors(fed@)[i], vocab as nat),
        decreases up.len() - j,
    {
        if !is_token(&fed[j], vocab) {
            return false;
        }
        if up[j].is_none() {
            match &last[j] {
                Some(x) => {
                    if !words_same(x, &fed[j]) {
                        return false;
                    }
                },
                None => {
                    return false;
                },
            }
        }
        j += 1;
    }
    true
}

/// If the first step follows a step outside the record, the feed rule says that it was fed exactly
/// the output committed there.
pub proof fn lemma_token_feed_first(
    last: Seq<Option<TensorDataV>>,
    up: Seq<Option<u32>>,
    fed: Seq<TensorDataV>,
    vocab: nat,
)
    requires
        token_feed_ok(last, up, fed, vocab),
        up.len() >= 1,
        up[0] is None,
    ensures
        last.len() >= 1 && fed.len() >= 1 && last[0] is Some && same_words(last[0]->0, fed[0]),
{
    assert(last[0] is Some && same_words(last[0]->0, fed[0]));
}

// ---------------------------------------------------------------- Committing
/// **The token commit rule**: the kept steps are `0 .. n` with `n >= 1`, in one chain. The request
/// goes on from the last of them, and each kept step after the first follows the one before it and
/// was fed that step's output.
pub closed spec fn token_commit_ok(c: GhostCandidates, a: GhostAdvance) -> bool {
    &&& a.kept.len() >= 1
    &&& forall|i: int| 0 <= i < a.kept.len() ==> #[trigger] a.kept[i] == i
    &&& a.next.len() == 1
    &&& a.next[0].candidate == a.kept.len() - 1
    &&& forall|i: int|
        0 < i < a.kept.len() ==> #[trigger] c.up[i] == Some((i - 1) as u32) && (c.fed matches Some(
            f,
        ) && same_words(f[i], c.outs[i - 1]))
}

/// A commit that keeps the chain `0 .. n` (`n >= 1`), goes on from step `n - 1`, and whose kept
/// steps after the first each follow the one before and were fed its output, satisfies the token
/// commit rule.
pub proof fn lemma_chain_commit_ok(c: GhostCandidates, a: GhostAdvance)
    requires
        a.kept.len() >= 1,
        forall|i: int| 0 <= i < a.kept.len() ==> #[trigger] a.kept[i] == i,
        a.next.len() == 1,
        a.next[0].candidate == a.kept.len() - 1,
        forall|i: int|
            0 < i < a.kept.len() ==> #[trigger] c.up[i] == Some((i - 1) as u32) && (
            c.fed matches Some(f) && same_words(f[i], c.outs[i - 1])),
    ensures
        token_commit_ok(c, a),
{
}

/// What the token commit rule says of a commit's end: it keeps at least one step, and the request
/// goes on from the last one alone.
pub proof fn lemma_commit_ends(c: GhostCandidates, a: GhostAdvance)
    requires
        token_commit_ok(c, a),
    ensures
        a.kept.len() >= 1 && a.next.len() == 1,
        a.next[0].candidate == a.kept.len() - 1,
{
}

/// The token commit and feed rules together give what the history needs of a commit
/// (`chain_commit`).
pub proof fn lemma_token_chain(c: GhostCandidates, a: GhostAdvance, vocab: nat)
    requires
        c.wf(),
        c.len() >= 1,
        token_commit_ok(c, a),
        c.fed matches Some(f) ==> token_feed_ok(c.last, c.up, f, vocab),
    ensures
        chain_commit(c, a),
{
    reveal(chain_commit);
    reveal(GhostCandidates::wf);
    assert(c.up[0] is None) by {
        if c.up[0] is Some {
            assert(c.up[0]->0 < 0);
        }
    }
    if c.fed is Some {
        let f = c.fed->0;
        assert(c.last[0] is Some && same_words(c.last[0]->0, f[0]));
    }
}

// ---------------------------------------------------------------- Cutting
/// The tokens of outputs that are one token each.
pub closed spec fn tokens_of(outs: Seq<TensorDataV>) -> Seq<int> {
    Seq::new(outs.len(), |i: int| outs[i].words()[0])
}

/// **How many tokens a cut sends**: up to and including the first stop token, and at most `budget`.
pub closed spec fn cut_len(ws: Seq<int>, stop: Seq<int>, budget: nat) -> nat
    decreases ws.len(),
{
    if ws.len() == 0 || budget == 0 {
        0
    } else if stop.contains(ws[0]) {
        1
    } else {
        1 + cut_len(ws.drop_first(), stop, (budget - 1) as nat)
    }
}

/// **The cut ends at a stop token** within `budget`.
pub closed spec fn cut_stops(ws: Seq<int>, stop: Seq<int>, budget: nat) -> bool
    decreases ws.len(),
{
    if ws.len() == 0 || budget == 0 {
        false
    } else if stop.contains(ws[0]) {
        true
    } else {
        cut_stops(ws.drop_first(), stop, (budget - 1) as nat)
    }
}

/// **The token cut**: the kept tokens in step order from place `before`, up to and including the
/// first stop token and within the request's budget. The request is done at a stop token or when
/// the budget is spent. A commit after the budget is spent sends nothing and fails the request.
/// That cannot happen, because the request ended when its budget was spent; but if it did, the
/// client must not read the answer as finished.
pub closed spec fn token_cut_ok(c: GhostCommit, q: ReqInput, before: nat, x: GhostCut) -> bool {
    if before < max_new(q) {
        let ws = tokens_of(c.outs);
        let budget = (max_new(q) - before) as nat;
        let n = cut_len(ws, stops(q), budget);
        &&& x.ending == Ending::when(cut_stops(ws, stops(q), budget) || before + n == max_new(q))
        &&& if n == 0 {
            x.chunk is None
        } else {
            x.chunk matches Some(ch) && ch.at == before && ch.data.words() == ws.take(n as int)
                && ch.settled
        }
    } else {
        x.chunk is None && x.ending is Failed
    }
}

/// The cut sends no more tokens than there are, and no more than the budget.
proof fn lemma_cut_len_bound(ws: Seq<int>, stop: Seq<int>, b: nat)
    ensures
        cut_len(ws, stop, b) <= ws.len(),
        cut_len(ws, stop, b) <= b,
    decreases ws.len(),
{
    if ws.len() > 0 && b > 0 && !stop.contains(ws[0]) {
        lemma_cut_len_bound(ws.drop_first(), stop, (b - 1) as nat);
    }
}

/// A stop token inside the cut means the cut stopped there.
proof fn lemma_stop_in_cut(ws: Seq<int>, stop: Seq<int>, b: nat, k: int)
    requires
        0 <= k < cut_len(ws, stop, b),
        stop.contains(ws[k]),
    ensures
        cut_stops(ws, stop, b),
    decreases ws.len(),
{
    lemma_cut_len_bound(ws, stop, b);
    if !stop.contains(ws[0]) {
        lemma_cut_len_bound(ws.drop_first(), stop, (b - 1) as nat);
        assert(ws.drop_first()[k - 1] == ws[k]);
        lemma_stop_in_cut(ws.drop_first(), stop, (b - 1) as nat, k - 1);
    }
}

/// **A chunk holding a stop token ends its request.**
pub proof fn lemma_stop_ends(c: GhostCommit, q: ReqInput, before: nat, x: GhostCut, k: int)
    requires
        token_cut_ok(c, q, before, x),
        x.chunk matches Some(ch) && 0 <= k < ch.data.words().len() && stops(q).contains(
            ch.data.words()[k],
        ),
    ensures
        x.ending.ends(),
{
    let ws = tokens_of(c.outs);
    assert(before < max_new(q));
    let b = (max_new(q) - before) as nat;
    let n = cut_len(ws, stops(q), b);
    lemma_cut_len_bound(ws, stops(q), b);
    assert(x.chunk->0.data.words() == ws.take(n as int));
    assert(x.chunk->0.data.words()[k] == ws[k]);
    lemma_stop_in_cut(ws, stops(q), b, k);
}

/// A cut that stopped at a stop token sent it as its last token.
proof fn lemma_cut_stops_last(ws: Seq<int>, stop: Seq<int>, b: nat)
    requires
        cut_stops(ws, stop, b),
    ensures
        cut_len(ws, stop, b) >= 1,
        cut_len(ws, stop, b) <= ws.len(),
        stop.contains(ws[cut_len(ws, stop, b) - 1]),
    decreases ws.len(),
{
    lemma_cut_len_bound(ws, stop, b);
    if !stop.contains(ws[0]) {
        let t = ws.drop_first();
        lemma_cut_stops_last(t, stop, (b - 1) as nat);
        assert(t[cut_len(t, stop, (b - 1) as nat) - 1] == ws[cut_len(ws, stop, b) - 1]);
    }
}

/// **What a cut that did not end its request sent**: every kept token, with some of the budget
/// left.
pub proof fn lemma_cut_open(c: GhostCommit, q: ReqInput, before: nat, x: GhostCut)
    requires
        token_cut_ok(c, q, before, x),
        !x.ending.ends(),
        c.outs.len() >= 1,
    ensures
        before + c.outs.len() < max_new(q),
        x.chunk matches Some(ch) && ch.data.words().len() == c.outs.len(),
{
    let ws = tokens_of(c.outs);
    let b = (max_new(q) - before) as nat;
    lemma_cut_full(ws, stops(q), b);
    lemma_cut_len_bound(ws, stops(q), b);
}

/// **The tokens a cut sends are the kept outputs' tokens**, in step order.
pub proof fn lemma_cut_tokens(c: GhostCommit, q: ReqInput, before: nat, x: GhostCut, k: int)
    requires
        token_cut_ok(c, q, before, x),
        x.chunk matches Some(ch) && 0 <= k < ch.data.words().len(),
    ensures
        k < c.outs.len(),
        x.chunk->0.data.words()[k] == c.outs[k].words()[0],
{
    let ws = tokens_of(c.outs);
    let b = (max_new(q) - before) as nat;
    lemma_cut_len_bound(ws, stops(q), b);
    assert(x.chunk->0.data.words() == ws.take(cut_len(ws, stops(q), b) as int));
}

/// A stop token inside the cut is its last token.
proof fn lemma_stop_is_last(ws: Seq<int>, stop: Seq<int>, b: nat, k: int)
    requires
        0 <= k < cut_len(ws, stop, b),
        stop.contains(ws[k]),
    ensures
        k + 1 == cut_len(ws, stop, b),
    decreases ws.len(),
{
    lemma_cut_len_bound(ws, stop, b);
    if !stop.contains(ws[0]) {
        lemma_cut_len_bound(ws.drop_first(), stop, (b - 1) as nat);
        assert(ws.drop_first()[k - 1] == ws[k]);
        lemma_stop_is_last(ws.drop_first(), stop, (b - 1) as nat, k - 1);
    }
}

/// The names that the claim's cut spells out letter by letter (`cut::most`, `cut::stops`) give the
/// same budget and stop tokens as `max_new` and `stops`.
proof fn lemma_claim_names(q: ReqInput)
    requires
        params_ok(q),
    ensures
        cut::most(q) == max_new(q),
        forall|x: int| #[trigger] cut::stops(q, x) == stops(q).contains(x),
{
    reveal_strlit("max_new");
    reveal_strlit("stop");
    assert(cut::most_name() =~= "max_new"@);
    assert(cut::stop_name() =~= "stop"@);
    assert(q.param("max_new"@)->0.words()[0] >= 0);
}

/// A request with well-formed parameters does not ask for a negative number of tokens.
pub proof fn lemma_asks_for_some(q: ReqInput)
    requires
        params_ok(q),
    ensures
        cut::most(q) >= 0,
{
    lemma_claim_names(q);
}

/// **What a cut sends the client, in the terms of the claim**: the tokens of the first `n` outputs
/// from place `before` on, none of them a stop token except perhaps the last. The request is done
/// only at a stop token or when it got all it asked for. A request that goes on got every token
/// that was kept.
pub proof fn lemma_cut_output(c: GhostCommit, q: ReqInput, before: nat, x: GhostCut) -> (n: nat)
    requires
        token_cut_ok(c, q, before, x),
        c.outs.len() >= 1,
        params_ok(q),
    ensures
        x.chunk is None ==> n == 0 && x.ending is Failed,
        x.chunk matches Some(ch) ==> {
            &&& 1 <= n <= c.outs.len() && before + n <= cut::most(q) && !(x.ending is Failed)
            &&& ch.at == before && ch.settled && ch.data.words().len() == n
            &&& forall|k: int|
                0 <= k < n ==> (#[trigger] ch.data.words()[k]) == c.outs[k].words()[0]
            &&& forall|k: int| 0 <= k < n - 1 ==> !cut::stops(q, (#[trigger] c.outs[k]).words()[0])
            &&& x.ending.done() ==> before + n == cut::most(q) || cut::stops(
                q,
                c.outs[n - 1].words()[0],
            )
            &&& !x.ending.ends() ==> n == c.outs.len() && before + n < cut::most(q) && !cut::stops(
                q,
                c.outs[n - 1].words()[0],
            )
        },
{
    lemma_claim_names(q);
    if before < max_new(q) {
        let (ws, stop, b) = (tokens_of(c.outs), stops(q), (max_new(q) - before) as nat);
        let n = cut_len(ws, stop, b);
        lemma_cut_len_bound(ws, stop, b);
        lemma_cut_full(ws, stop, b);
        assert forall|k: int| 0 <= k < n - 1 implies !cut::stops(
            q,
            (#[trigger] c.outs[k]).words()[0],
        ) by {
            assert(ws[k] == c.outs[k].words()[0]);
            if stop.contains(ws[k]) {
                lemma_stop_is_last(ws, stop, b, k);
            }
        }
        if cut_stops(ws, stop, b) {
            lemma_cut_stops_last(ws, stop, b);
        } else if stop.contains(ws[n - 1]) {
            lemma_stop_in_cut(ws, stop, b, n - 1);
        }
        assert(ws[n - 1] == c.outs[n - 1].words()[0]);
        n
    } else {
        0
    }
}

/// **The cut of one token, from what it sends**: if the chunk is the token at its place, and the
/// request is done exactly when that token is a stop token or the last one asked for, the cut is
/// the token cut.
pub proof fn lemma_one_token_cut(c: GhostCommit, q: ReqInput, before: nat, x: GhostCut)
    requires
        params_ok(q),
        c.outs.len() == 1 && before < cut::most(q),
        x.chunk matches Some(ch) && ch.at == before && ch.settled && ch.data.words() == seq![
            c.outs[0].words()[0],
        ],
        x.ending == Ending::when(before + 1 == cut::most(q) || cut::stops(q, c.outs[0].words()[0])),
    ensures
        token_cut_ok(c, q, before, x),
{
    lemma_claim_names(q);
    let (ws, b) = (tokens_of(c.outs), (max_new(q) - before) as nat);
    reveal_with_fuel(cut_len, 2);
    reveal_with_fuel(cut_stops, 2);
    assert(ws.len() == 1 && ws[0] == c.outs[0].words()[0]);
    assert(ws.drop_first().len() == 0);
    assert(cut_len(ws, stops(q), b) == 1);
    assert(ws.take(1) =~= seq![c.outs[0].words()[0]]);
}

/// What the cut sends, and whether it stops at a stop token, after skipping `i` tokens that are not
/// stop tokens.
proof fn lemma_cut_skip(ws: Seq<int>, stop: Seq<int>, budget: nat, i: nat)
    requires
        i <= ws.len(),
        i <= budget,
        forall|k: int| 0 <= k < i ==> !stop.contains(#[trigger] ws[k]),
    ensures
        cut_len(ws, stop, budget) == i + cut_len(ws.skip(i as int), stop, (budget - i) as nat),
        cut_stops(ws, stop, budget) == cut_stops(ws.skip(i as int), stop, (budget - i) as nat),
    decreases i,
{
    if i > 0 {
        assert(!stop.contains(ws[0]));
        let t = ws.drop_first();
        assert forall|k: int| 0 <= k < i - 1 implies !stop.contains(#[trigger] t[k]) by {
            assert(t[k] == ws[k + 1]);
        }
        lemma_cut_skip(t, stop, (budget - 1) as nat, (i - 1) as nat);
        assert(t.skip(i - 1) =~= ws.skip(i as int));
    } else {
        assert(ws.skip(0) =~= ws);
    }
}

/// `w` is one of the words of `t`.
fn has(t: &TensorRef<'_>, w: u32) -> (b: bool)
    requires
        u32_words(t@, None),
    ensures
        b == t@.words().contains(w as int),
{
    let Some(words) = t.words() else { return false };
    let n = words.len();
    let mut i: usize = 0;
    while i < n
        invariant
            words@ == t@.words(),
            words@.len() == n,
            i <= n,
            forall|k: int| 0 <= k < i ==> t@.words()[k] != w as int,
        decreases n - i,
    {
        if words.word(i) == Some(w as i128) {
            assert(t@.words()[i as int] == w as int);
            return true;
        }
        i += 1;
    }
    false
}

/// `w` is one of the stop tokens in `stop`.
fn has_stop(stop: &Option<TensorRef<'_>>, w: u32) -> (b: bool)
    requires
        stop matches Some(t) ==> u32_words(t@, None),
    ensures
        b == stops_of(*stop).contains(w as int),
{
    match stop {
        Some(t) => has(t, w),
        None => false,
    }
}

/// The state in which the loop of `take_tokens` ends gives the cut: after `i` tokens, at a stop
/// token (`stopped`), at the end of the tokens, or at the budget.
proof fn lemma_cut_result(ws: Seq<int>, stop: Seq<int>, b: nat, i: nat, stopped: bool)
    requires
        i <= ws.len(),
        i <= b,
        stopped || i == ws.len() || i == b,
        !stopped ==> forall|k: int| 0 <= k < i ==> !stop.contains(#[trigger] ws[k]),
        stopped ==> i >= 1 && stop.contains(ws[i - 1]) && forall|k: int|
            0 <= k < i - 1 ==> !stop.contains(#[trigger] ws[k]),
    ensures
        cut_len(ws, stop, b) == i,
        cut_stops(ws, stop, b) == stopped,
{
    if stopped {
        lemma_cut_skip(ws, stop, b, (i - 1) as nat);
        assert(ws.skip(i - 1)[0] == ws[i - 1]);
    } else {
        lemma_cut_skip(ws, stop, b, i);
    }
}

/// Output `i`'s one token.
fn token_at(outs: &[TensorRef<'_>], i: usize) -> (t: u32)
    requires
        i < outs@.len(),
        forall|k: int| 0 <= k < outs@.len() ==> token(#[trigger] outs@[k]@, 0x8000_0000),
    ensures
        t as int == tokens_of(tensors(outs@))[i as int],
{
    assert(token(outs@[i as int]@, 0x8000_0000));
    let Some(w) = one_word(&outs[i]) else { return 0 };
    w as u32
}

/// Appending the next token keeps the tokens a prefix of `ws`.
proof fn lemma_ints_push(words: Seq<u32>, t: u32, ws: Seq<int>, i: int)
    requires
        0 <= i < ws.len(),
        words.len() == i,
        ints(words) == ws.take(i),
        t as int == ws[i],
    ensures
        ints(words.push(t)) == ws.take(i + 1),
        words.push(t).len() == i + 1,
{
    assert(ints(words.push(t)) =~= ws.take(i + 1));
}

/// `take_tokens` for one output, while the budget is not spent: its token, and whether that is a
/// stop token.
fn take_token(outs: &[TensorRef<'_>], stop: &Option<TensorRef<'_>>, budget: u64) -> (r: (
    [u32; 1],
    bool,
))
    requires
        outs@.len() == 1 && budget > 0,
        forall|k: int| 0 <= k < outs@.len() ==> token(#[trigger] outs@[k]@, 0x8000_0000),
        stop matches Some(t) ==> u32_words(t@, None),
    ensures
        ints(r.0@) == tokens_of(tensors(outs@)).take(
            cut_len(tokens_of(tensors(outs@)), stops_of(*stop), budget as nat) as int,
        ),
        r.1 == cut_stops(tokens_of(tensors(outs@)), stops_of(*stop), budget as nat),
        r.0@.len() == cut_len(tokens_of(tensors(outs@)), stops_of(*stop), budget as nat),
{
    let t = token_at(outs, 0);
    let stopped = has_stop(stop, t);
    let word = [t];
    proof {
        let ws = tokens_of(tensors(outs@));
        lemma_cut_result(ws, stops_of(*stop), budget as nat, 1, stopped);
        assert(ints(word@) =~= ws.take(1));
    }
    (word, stopped)
}

/// The tokens a cut sends, and whether it stopped at a stop token.
fn take_tokens(outs: &[TensorRef<'_>], stop: &Option<TensorRef<'_>>, budget: u64) -> (r: (
    Vec<u32>,
    bool,
))
    requires
        forall|k: int| 0 <= k < outs@.len() ==> token(#[trigger] outs@[k]@, 0x8000_0000),
        stop matches Some(t) ==> u32_words(t@, None),
    ensures
        ints(r.0@) == tokens_of(tensors(outs@)).take(
            cut_len(tokens_of(tensors(outs@)), stops_of(*stop), budget as nat) as int,
        ),
        r.1 == cut_stops(tokens_of(tensors(outs@)), stops_of(*stop), budget as nat),
        r.0@.len() == cut_len(tokens_of(tensors(outs@)), stops_of(*stop), budget as nat),
{
    let n = outs.len();
    let ghost ws = tokens_of(tensors(outs@));
    let ghost stop_ws = stops_of(*stop);
    let mut words: Vec<u32> = Vec::new();
    let mut stopped = false;
    let mut i: usize = 0;
    while i < n && (i as u64) < budget && !stopped
        invariant
            n == outs@.len(),
            forall|k: int| 0 <= k < outs@.len() ==> token(#[trigger] outs@[k]@, 0x8000_0000),
            stop matches Some(t) ==> u32_words(t@, None),
            ws == tokens_of(tensors(outs@)),
            stop_ws == stops_of(*stop),
            i <= n,
            i <= budget,
            words@.len() == i,
            ints(words@) == ws.take(i as int),
            !stopped ==> forall|k: int| 0 <= k < i ==> !stop_ws.contains(#[trigger] ws[k]),
            stopped ==> i >= 1 && stop_ws.contains(ws[i - 1]) && forall|k: int|
                0 <= k < i - 1 ==> !stop_ws.contains(#[trigger] ws[k]),
        decreases n - i,
    {
        let t = token_at(outs, i);
        let ghost before = words@;
        words.push(t);
        proof {
            lemma_ints_push(before, t, ws, i as int);
        }
        if has_stop(stop, t) {
            stopped = true;
        }
        i += 1;
    }
    proof {
        lemma_cut_result(ws, stop_ws, budget as nat, i as nat, stopped);
    }
    (words, stopped)
}

/// The stop tokens in an optional parameter.
pub closed spec fn stops_of(stop: Option<TensorRef<'_>>) -> Seq<int> {
    match stop {
        Some(t) => t@.words(),
        None => Seq::empty(),
    }
}

/// The tokens the request may still get after `before` delivered ones; `None` when its budget is
/// spent.
fn budget_left(q: &Request, before: u64) -> (r: Option<u64>)
    requires
        params_ok(q.den()),
    ensures
        r matches Some(b) ==> before < max_new(q.den()) && b == max_new(q.den()) - before,
        r is None ==> before >= max_new(q.den()),
{
    let budget_t = match q.param("max_new") {
        Some(t) => t,
        None => {
            return None;
        },
    };
    let max = one_word(&budget_t)? as u64;
    if before >= max {
        None
    } else {
        Some(max - before)
    }
}

/// The token cut, computed. Every output is a token of a vocabulary of `vocab` tokens, so it fits
/// 31 bits.
pub fn token_cut(c: &Commit<'_>, q: &Request, before: u64, vocab: Ghost<nat>) -> (x: CommitOutput)
    requires
        c@.outs.len() >= 1,
        vocab@ <= 0x8000_0000,
        forall|i: int| 0 <= i < c@.outs.len() ==> token(#[trigger] c@.outs[i], vocab@),
        params_ok(q.den()),
    ensures
        token_cut_ok(c@, q.den(), before as nat, x@),
{
    let outs = c.outputs();
    let budget = match budget_left(q, before) {
        Some(b) => b,
        None => {
            return CommitOutput { chunk: None, ending: Ending::Failed };
        },
    };
    let stop = q.param("stop");
    assert forall|k: int| 0 <= k < outs@.len() implies token(#[trigger] outs@[k]@, 0x8000_0000) by {
        assert(tensors(outs@)[k] == outs@[k]@);
        assert(token(c@.outs[k], vocab@));
    }
    assert(stops_of(stop) == stops(q.den()));
    // A commit of one token needs no list.
    if outs.len() == 1 {
        let (word, stopped) = take_token(outs, &stop, budget);
        return chunk_of(array_as_slice(&word), stopped, before, budget);
    }
    let (words, stopped) = take_tokens(outs, &stop, budget);
    chunk_of(words.as_slice(), stopped, before, budget)
}

/// `x` holds what a token rule reads of a request once: how many tokens it asks for, and its stop
/// tokens.
pub closed spec fn request_limits_match(q: ReqInput, x: AdmissionValues) -> bool {
    x.numbers@[0] == max_new(q) && ints(x.token_ids@) == stops(q)
}

/// Reads those numbers from the request.
pub fn read_params(q: &Request) -> (x: Option<AdmissionValues>)
    requires
        params_ok(q.den()),
    ensures
        x matches Some(x) ==> request_limits_match(q.den(), x),
{
    let max = one_word(&q.param("max_new")?)? as u64;
    let mut list: Vec<u32> = Vec::new();
    assert(ints(list@) =~= Seq::<int>::empty());
    if let Some(t) = q.param("stop") {
        let words = t.words()?;
        let n = words.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n == words@.len() && words@ == t@.words() && u32_words(t@, None),
                list@.len() == i && ints(list@) == t@.words().take(i as int),
            decreases n - i,
        {
            let w = words.word(i)? as u32;
            let ghost before = list@;
            list.push(w);
            proof {
                lemma_ints_push(before, w, t@.words(), i as int);
            }
            i += 1;
        }
        assert(t@.words().take(n as int) =~= t@.words());
    }
    let words = if list.len() == 1 {
        assert(list@ =~= seq![list@[0]]);
        Few::one(list[0])
    } else {
        Few::of(list)
    };
    Some(AdmissionValues { numbers: [max, 0, 0, 0], token_ids: words })
}

/// `w` is one of `l`.
fn listed(l: &[u32], w: u32) -> (b: bool)
    ensures
        b == ints(l@).contains(w as int),
{
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] ints(l@)[k] != w as int,
        decreases l@.len() - i,
    {
        if l[i] == w {
            assert(ints(l@)[i as int] == w as int);
            return true;
        }
        assert(ints(l@)[i as int] == l@[i as int] as int);
        i += 1;
    }
    false
}

/// [`token_cut`], with the numbers that were read when the request was admitted. A commit of
/// several tokens goes through `token_cut` itself.
pub fn token_cut_read(
    c: &Commit<'_>,
    q: &Request,
    read: &AdmissionValues,
    before: u64,
    vocab: Ghost<nat>,
) -> (x: CommitOutput)
    requires
        c@.outs.len() >= 1,
        vocab@ <= 0x8000_0000,
        forall|i: int| 0 <= i < c@.outs.len() ==> token(#[trigger] c@.outs[i], vocab@),
        params_ok(q.den()),
        request_limits_match(q.den(), *read),
    ensures
        token_cut_ok(c@, q.den(), before as nat, x@),
{
    let outs = c.outputs();
    if outs.len() != 1 {
        return token_cut(c, q, before, vocab);
    }
    let max = read.numbers[0];
    if before >= max {
        return CommitOutput { chunk: None, ending: Ending::Failed };
    }
    let budget = max - before;
    assert forall|k: int| 0 <= k < outs@.len() implies token(#[trigger] outs@[k]@, 0x8000_0000) by {
        assert(tensors(outs@)[k] == outs@[k]@);
        assert(token(c@.outs[k], vocab@));
    }
    let t = token_at(outs, 0);
    let stopped = listed(read.token_ids.as_slice(), t);
    let word = [t];
    proof {
        let ws = tokens_of(tensors(outs@));
        lemma_cut_result(ws, stops(q.den()), budget as nat, 1, stopped);
        assert(ints(word@) =~= ws.take(1));
    }
    chunk_of(array_as_slice(&word), stopped, before, budget)
}

/// The cut that sends the tokens `words` from place `before`: the request is done if they stopped
/// at a stop token or spent the `budget`, and there is a chunk unless there are no tokens.
fn chunk_of(words: &[u32], stopped: bool, before: u64, budget: u64) -> (x: CommitOutput)
    ensures
        x@.ending == Ending::when(stopped || words@.len() == budget),
        words@.len() == 0 ==> x@.chunk is None,
        words@.len() != 0 ==> (x@.chunk matches Some(ch) && ch.at == before && ch.data.words()
            == ints(words@) && ch.settled),
{
    let n = words.len();
    let ending = Ending::when_exec(stopped || n as u64 == budget);
    if n == 0 {
        CommitOutput { chunk: None, ending }
    } else {
        let data = StepOutput::of_u32s(words);
        CommitOutput { chunk: Some(Chunk { at: before, data, settled: true }), ending }
    }
}

// ---------------------------------------------------------------- Refused examples of the cut
// Each lemma names something that the token cut refuses: tokens past a stop token, tokens past the
// budget, a request that ends too early, and a wrong token. (Wrong sampling settings are refused by
// `leaves_ok` of the request map.)
/// The tokens of two outputs, `a` and `b`, as a list.
proof fn lemma_two_tokens(outs: Seq<TensorDataV>, a: int, b: int)
    requires
        outs.len() == 2,
        outs[0].words()[0] == a,
        outs[1].words()[0] == b,
    ensures
        tokens_of(outs) == seq![a, b],
{
    assert(tokens_of(outs) =~= seq![a, b]);
}

/// Refused: a chunk that goes on past a stop token (stop token 5, outputs 5 then 9, both sent).
pub proof fn lemma_refuses_tokens_past_stop(c: GhostCommit, q: ReqInput, x: GhostCut)
    requires
        c.outs.len() == 2 && c.outs[0].words()[0] == 5 && c.outs[1].words()[0] == 9,
        q.param("max_new"@) matches Some(t) && t.words()[0] == 10,
        q.param("stop"@) matches Some(t) && t.words() == seq![5int],
        x.chunk matches Some(ch) && ch.data.words() == seq![5int, 9int],
    ensures
        !token_cut_ok(c, q, 0, x),
{
    lemma_two_tokens(c.outs, 5, 9);
    let ws = seq![5int, 9int];
    assert(stops(q) == seq![5int]);
    assert(stops(q)[0] == 5);
    assert(stops(q).contains(5));
    reveal_with_fuel(cut_len, 2);
    assert(cut_len(ws, stops(q), 10) == 1);
    assert(ws.take(1) != ws);
}

/// Refused: a chunk longer than the budget (budget 1, outputs 1 then 2, both sent).
pub proof fn lemma_refuses_tokens_past_budget(c: GhostCommit, q: ReqInput, x: GhostCut)
    requires
        c.outs.len() == 2 && c.outs[0].words()[0] == 1 && c.outs[1].words()[0] == 2,
        q.param("max_new"@) matches Some(t) && t.words()[0] == 1,
        q.param("stop"@) is None,
        x.chunk matches Some(ch) && ch.data.words() == seq![1int, 2int],
    ensures
        !token_cut_ok(c, q, 0, x),
{
    lemma_two_tokens(c.outs, 1, 2);
    let ws = seq![1int, 2int];
    assert(stops(q) == Seq::<int>::empty());
    reveal_with_fuel(cut_len, 3);
    assert(!stops(q).contains(1));
    assert(ws.drop_first() =~= seq![2int]);
    assert(cut_len(ws, stops(q), 1) == 1);
    assert(ws.take(1) != ws);
}

/// Refused: a request ended early (no stop token, budget 10, outputs 1 then 2 sent, and the request
/// ends).
pub proof fn lemma_refuses_early_end(c: GhostCommit, q: ReqInput, x: GhostCut)
    requires
        c.outs.len() == 2 && c.outs[0].words()[0] == 1 && c.outs[1].words()[0] == 2,
        q.param("max_new"@) matches Some(t) && t.words()[0] == 10,
        q.param("stop"@) is None,
        x.ending.ends(),
    ensures
        !token_cut_ok(c, q, 0, x),
{
    lemma_two_tokens(c.outs, 1, 2);
    let ws = seq![1int, 2int];
    assert(stops(q) == Seq::<int>::empty());
    reveal_with_fuel(cut_len, 3);
    reveal_with_fuel(cut_stops, 3);
    assert(!stops(q).contains(1) && !stops(q).contains(2));
    assert(ws.drop_first() =~= seq![2int]);
    assert(ws.drop_first().drop_first() =~= Seq::<int>::empty());
    assert(cut_len(ws, stops(q), 10) == 2);
    assert(!cut_stops(ws, stops(q), 10));
}

/// Refused: a token that is not the output (output 1, token 7 sent).
pub proof fn lemma_refuses_wrong_token(c: GhostCommit, q: ReqInput, x: GhostCut)
    requires
        c.outs.len() == 1 && c.outs[0].words()[0] == 1,
        q.param("max_new"@) matches Some(t) && t.words()[0] == 10,
        x.chunk matches Some(ch) && ch.data.words() == seq![7int],
    ensures
        !token_cut_ok(c, q, 0, x),
{
    assert(tokens_of(c.outs) =~= seq![1int]);
    reveal_with_fuel(cut_len, 2);
    let n = cut_len(seq![1int], stops(q), 10);
    assert(n <= 1);
    if n == 1 {
        assert(seq![1int].take(1)[0] == 1);
        assert(seq![7int][0] == 7);
        assert(seq![1int].take(1) != seq![7int]);
    }
}

/// A request with one prompt, a budget and sampling settings with min-p 0 and a temperature that is
/// no positive subnormal, and neither stop tokens nor a seed, has well-formed parameters. For a
/// reader outside this module that shows this of a concrete request.
pub proof fn lemma_plain_params(q: ReqInput)
    requires
        q.inputs.len() == 1 && q.inputs[0].data.rows() >= 1,
        q.param("max_new"@) matches Some(t) && t.wf() && t.codec is Int && t.count() == 1 && 0
            <= t.words()[0] <= u32::MAX,
        q.param("sampling"@) matches Some(t) && t.wf() && t.codec is Int && t.count() == 4
            && forall|i: int| 0 <= i < 4 ==> 0 <= #[trigger] t.words()[i] <= u32::MAX,
        !(1 <= q.param("sampling"@)->0.words()[0] < 0x80_0000),
        q.param("sampling"@)->0.words()[3] == 0,
        q.param("stop"@) is None,
        q.param("seed"@) is None,
    ensures
        params_ok(q),
        max_new(q) == q.param("max_new"@)->0.words()[0],
        stops(q) == Seq::<int>::empty(),
{
}

/// A commit of one token that spends the request's budget is sent whole, and the request is done.
pub proof fn lemma_last_token_cut(c: GhostCommit, q: ReqInput, before: nat, x: GhostCut)
    requires
        c.outs.len() == 1,
        c.outs[0].count() == 1,
        before + 1 == max_new(q),
        x.ending == Ending::Done,
        x.chunk matches Some(ch) && ch.at == before && ch.data == c.outs[0] && ch.settled,
    ensures
        token_cut_ok(c, q, before, x),
{
    let ws = tokens_of(c.outs);
    reveal_with_fuel(cut_len, 2);
    assert(ws.drop_first().len() == 0);
    assert(cut_len(ws, stops(q), 1) == 1);
    assert(ws.take(1) =~= c.outs[0].words());
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_runtime_plugin::plugin::tensor::NamedTensor;
    use coral_spec::serving::request::ReqId;
    use coral_spec::model::value::RuleIx;

    /// The path for one token and the general one send the same, with and without a stop token, for
    /// a budget of one token or more.
    #[test]
    fn one_token_is_cut_as_the_general_arm_cuts_it() {
        let out = TensorData::of_u32s(&[5]);
        let outs = [out.as_ref()];
        let stops = [
            TensorData::of_u32s(&[]),
            TensorData::of_u32s(&[7, 5]),
            TensorData::of_u32s(&[7, 8]),
        ];
        for stop in [None]
            .into_iter()
            .chain(stops.iter().map(|t| Some(t.as_ref())))
        {
            for budget in [1, 2, u64::MAX] {
                let (word, stopped) = take_token(&outs, &stop, budget);
                let general = take_tokens(&outs, &stop, budget);
                assert_eq!((word.to_vec(), stopped), general);
                let ends = stop.is_some_and(|t| has(&t, 5));
                assert_eq!(general, (vec![5], ends));
            }
        }
    }

    /// With the numbers read at admission, tokens are cut as they are from the request itself: with
    /// no stop tokens, one or several, and before and after the budget is spent.
    #[test]
    fn what_was_read_once_cuts_as_the_request_does() {
        let named = |name: &str, words: &[u32]| NamedTensor {
            name: name.into(),
            data: TensorData::of_u32s(words),
        };
        for stops in [
            None,
            Some(&[][..]),
            Some(&[5][..]),
            Some(&[7, 5][..]),
            Some(&[7, 8, 9][..]),
        ] {
            for most in [1, 2, 9] {
                let mut params = vec![named("sampling", &[0; 4]), named("max_new", &[most])];
                params.extend(stops.map(|s| named("stop", s)));
                let q = Request {
                    inputs: vec![named("prompt", &[1, 2])],
                    params,
                    rule: RuleIx(0),
                };
                assert!(params_check(&q));
                let read = read_params(&q).expect("its numbers");
                assert_eq!(
                    (read.numbers[0], read.token_ids.as_slice()),
                    (u64::from(most), stops.unwrap_or(&[]))
                );
                for (word, before) in [5, 6, 9]
                    .into_iter()
                    .flat_map(|w| [0, 1, 2, 8, 9].map(|b| (w, b)))
                {
                    let out = TensorData::of_u32s(&[word]);
                    let c = Commit::first(ReqId(3), out.as_ref(), Ghost::assume_new());
                    let (x, y) = (
                        token_cut(&c, &q, before, Ghost::assume_new()),
                        token_cut_read(&c, &q, &read, before, Ghost::assume_new()),
                    );
                    let words = |c: &Chunk| {
                        let w = c.data.as_ref().words().expect("words");
                        (0..w.len()).map(|i| w.word(i)).collect::<Vec<_>>()
                    };
                    let told =
                        |x: &CommitOutput| x.chunk.as_ref().map(|c| (c.at, words(c), c.settled));
                    assert_eq!(
                        told(&x),
                        told(&y),
                        "token {word} behind {before} of {most}, stops {stops:?}"
                    );
                    assert!(std::mem::discriminant(&x.ending) == std::mem::discriminant(&y.ending));
                }
            }
        }
    }

    /// Two tokens go through the general path: up to the first stop token, and within the budget.
    #[test]
    fn two_tokens_are_cut_at_a_stop_token_and_at_the_budget() {
        let (a, b, stop) = (
            TensorData::of_u32s(&[5]),
            TensorData::of_u32s(&[9]),
            TensorData::of_u32s(&[5]),
        );
        let outs = [a.as_ref(), b.as_ref()];
        assert_eq!(take_tokens(&outs, &None, 2), (vec![5, 9], false));
        assert_eq!(take_tokens(&outs, &None, 1), (vec![5], false));
        assert_eq!(take_tokens(&outs, &Some(stop.as_ref()), 2), (vec![5], true));
    }
}
