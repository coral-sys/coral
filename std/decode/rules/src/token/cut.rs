//! **What the client of a token request gets of its outputs** (`cut_ok`): each output is one token,
//! and the client gets the tokens in order, at most `max_new` of them and none after a stop token.
//! The token rules' `ClaimRule::cut` in the release claim is made of the predicates of this module.
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    ClientOutput, comes_before, output_has_token, output_tokens_in_order, tokens_placed,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ChunkV, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// The name `max_new`, spelled out letter by letter: the view of a string literal would bring every
/// view of a string into the proof.
// verus-lint: allow(no-new-open-spec): a name spelled out, which the claim reads
pub open spec fn most_name() -> Seq<char> {
    seq!['m', 'a', 'x', '_', 'n', 'e', 'w']
}

/// The name `stop`, spelled out in the same way.
// verus-lint: allow(no-new-open-spec): a name spelled out, which the claim reads
pub open spec fn stop_name() -> Seq<char> {
    seq!['s', 't', 'o', 'p']
}

/// The most tokens that request `q` asks for. For a request without `max_new` this is an arbitrary
/// number, so a rule's `admits` has to require the parameter. The token rules do: it must be
/// exactly one word.
// verus-lint: allow(no-new-open-spec): one parameter of the request, which the claim reads
pub open spec fn most(q: ReqInput) -> int {
    TensorDataV::words(ReqInput::param(q, most_name())->0)[0]
}

/// Token `x` is a stop token of request `q`.
// verus-lint: allow(no-new-open-spec): one parameter of the request, which the claim reads
pub open spec fn stops(q: ReqInput, x: int) -> bool {
    ReqInput::param(q, stop_name()) matches Some(t) && TensorDataV::words(t).contains(x)
}

/// How many tokens the chunks before chunk `j` hold: the index in the answer of chunk `j`'s first
/// token.
// verus-lint: allow(no-new-open-spec): a sum over the chunks, which each proof of the cut unfolds step by step
pub open spec fn tokens_before(chunks: Seq<ChunkV>, j: nat) -> nat
    decreases j,
{
    if j == 0 {
        0
    } else {
        tokens_before(chunks, (j - 1) as nat) + TensorDataV::words(chunks[j - 1].data).len()
    }
}

/// **The chunks are the outputs' tokens, cut as the request asked**: joined end to end they are the
/// tokens of all of `outs`, at most as many as the request asked for, none after a stop token. A
/// request that is reported done got a stop token or all the tokens that it asked for.
///
/// This is for rules whose every output is one token and whose requests have `max_new`. A rule
/// whose output is a block needs a cut of its own.
#[verifier::opaque]
pub open spec fn cut_ok(q: ReqInput, x: ClientOutput, outs: Seq<TensorDataV>) -> bool {
    let n = outs.len();
    &&& tokens_before(x.chunks, x.chunks.len()) == n && n <= most(q)
    &&& forall|j: int, k: int|
        0 <= j < x.chunks.len() && 0 <= k < TensorDataV::words(x.chunks[j].data).len() ==> (
        #[trigger] TensorDataV::words(x.chunks[j].data)[k]) == TensorDataV::words(
            outs[tokens_before(x.chunks, j as nat) + k],
        )[0]
    &&& forall|j: int|
        0 <= j < x.chunks.len() ==> (#[trigger] x.chunks[j]).at == tokens_before(x.chunks, j as nat)
            && x.chunks[j].settled
    &&& forall|i: int| 0 <= i < n - 1 ==> !stops(q, TensorDataV::words(#[trigger] outs[i])[0])
    &&& x.done ==> n == most(q) || n > 0 && stops(q, TensorDataV::words(outs[n - 1])[0])
}

/// **The client is told that its answer is whole as soon as it is**: the request is reported done
/// exactly when the last token that it got is a stop token or the last one that it asked for. So no
/// client waits for more after a whole answer, and no client that got no token is told that its
/// answer is whole.
#[verifier::opaque]
pub open spec fn done_when_whole(q: ReqInput, x: ClientOutput) -> bool {
    let n = x.chunks.len();
    x.done == (n > 0 && (tokens_before(x.chunks, n) == most(q) || stops(
        q,
        TensorDataV::words(x.chunks[n - 1].data).last(),
    )))
}

/// **The client gets one token at a time**: each chunk is one token.
///
/// This holds for a rule that keeps one step at a time. A rule that keeps several sends their
/// tokens in one chunk.
#[verifier::opaque]
pub open spec fn one_by_one(x: ClientOutput) -> bool {
    forall|j: int|
        0 <= j < x.chunks.len() ==> TensorDataV::words((#[trigger] x.chunks[j]).data).len() == 1
}

/// The tokens before chunk `i` and those of chunk `i` itself all come before a later chunk `j`.
pub proof fn lemma_tokens_before(chunks: Seq<ChunkV>, i: nat, j: nat)
    requires
        i < j,
    ensures
        tokens_before(chunks, i) + TensorDataV::words(chunks[i as int].data).len() <= tokens_before(
            chunks,
            j,
        ),
    decreases j,
{
    if i + 1 < j {
        lemma_tokens_before(chunks, i, (j - 1) as nat);
    }
}

/// **A token rule's cut implies what the core asks of every rule's**: the tokens that `cut_ok`
/// allows are the outputs' tokens, in order and each once.
pub proof fn lemma_cut_words_in_order(q: ReqInput, x: ClientOutput, outs: Seq<TensorDataV>)
    requires
        cut_ok(q, x, outs),
        forall|i: int| 0 <= i < outs.len() ==> TensorDataV::words(#[trigger] outs[i]).len() == 1,
    ensures
        output_tokens_in_order(x, outs),
{
    reveal(cut_ok);
    reveal(output_tokens_in_order);
    let from = |a: (int, int)| (tokens_before(x.chunks, a.0 as nat) + a.1, 0int);
    assert(tokens_placed(x, outs, from)) by {
        reveal(tokens_placed);
        assert forall|a: (int, int)| #[trigger] output_has_token(x, a) implies 0 <= from(a).0
            < outs.len() && 0 <= from(a).1 < TensorDataV::words(outs[from(a).0]).len()
            && TensorDataV::words(x.chunks[a.0].data)[a.1] == TensorDataV::words(
            outs[from(a).0],
        )[from(a).1] by {
            lemma_tokens_before(x.chunks, a.0 as nat, x.chunks.len());
            assert(TensorDataV::words(outs[from(a).0]).len() == 1);
        }
        assert forall|a: (int, int), b: (int, int)| #[trigger]
            output_has_token(x, a) && #[trigger] output_has_token(x, b) && comes_before(
                a,
                b,
            ) implies comes_before(from(a), from(b)) by {
            if a.0 < b.0 {
                lemma_tokens_before(x.chunks, a.0 as nat, b.0 as nat);
            }
        }
    }
}

/// The cut refuses an output that no chunk delivers.
pub proof fn lemma_cut_refuses(q: ReqInput) -> (r: (ClientOutput, Seq<TensorDataV>))
    ensures
        !cut_ok(q, r.0, r.1),
{
    reveal(cut_ok);
    (ClientOutput { chunks: Seq::empty(), done: false }, seq![arbitrary()])
}

/// If each chunk is one token, there are as many tokens before a chunk as chunks before it.
pub proof fn lemma_tokens_one_by_one(x: ClientOutput, j: nat)
    requires
        one_by_one(x),
        j <= x.chunks.len(),
    ensures
        tokens_before(x.chunks, j) == j,
    decreases j,
{
    if j > 0 {
        lemma_tokens_one_by_one(x, (j - 1) as nat);
        reveal(one_by_one);
        assert(TensorDataV::words(x.chunks[j - 1].data).len() == 1);
    }
}

/// Control: a chunk of several tokens, or of none, is refused.
proof fn control_chunk_of_two_tokens(x: ClientOutput, j: int)
    requires
        0 <= j < x.chunks.len(),
        TensorDataV::words(x.chunks[j].data).len() != 1,
    ensures
        !one_by_one(x),
{
    reveal(one_by_one);
}

/// Control: a whole answer that is not reported done is refused.
proof fn control_whole_and_not_done(q: ReqInput, x: ClientOutput)
    requires
        x.chunks.len() > 0 && (tokens_before(x.chunks, x.chunks.len()) == most(q) || stops(
            q,
            TensorDataV::words(x.chunks.last().data).last(),
        )),
        !x.done,
    ensures
        !done_when_whole(q, x),
{
    reveal(done_when_whole);
}

/// Control: a request that got no token is not reported done, not even one that asked for none.
proof fn control_done_without_any_token(q: ReqInput, x: ClientOutput)
    requires
        x.chunks.len() == 0 && x.done,
    ensures
        !done_when_whole(q, x),
{
    reveal(done_when_whole);
}

/// Control: a request that asks for at least one token is not reported done before it has an
/// output.
proof fn control_done_without_a_token(q: ReqInput, x: ClientOutput)
    requires
        most(q) > 0,
        x.done,
    ensures
        !cut_ok(q, x, Seq::empty()),
{
    reveal(cut_ok);
}

/// Control: one output more than the request asked for is refused.
proof fn control_one_token_more(q: ReqInput, x: ClientOutput, outs: Seq<TensorDataV>)
    requires
        outs.len() == most(q) + 1,
    ensures
        !cut_ok(q, x, outs),
{
    reveal(cut_ok);
}

} // verus!
