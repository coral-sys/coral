//! **From the tokens of a prompt to the keys of its input tokens**, one after the other
//! (`tokens_keyed_below`): what a request's input tokens are once the first `i` of them have their
//! numbers. There is one lemma for each step of the loop that writes them: a value begins
//! (`lemma_keyed_begins`), a place of it gets its number (`lemma_keyed_place`), a token of text
//! stays (`lemma_keyed_text`). At the end the input tokens are what lineage and the claim ask of
//! them (`lemma_keyed_all`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::super::keys::stands::*;
use super::super::keys::*;
#[cfg(verus_keep_ghost)]
use super::super::record::{input_token_at, input_tokens_of};
#[cfg(verus_keep_ghost)]
use super::super::valued::one_named;
#[cfg(verus_keep_ghost)]
use super::super::{schema_links, schema_ok, lemma_link_kinds};
use super::super::StepSchema;
#[cfg(verus_keep_ghost)]
use super::map::aux_inputs_keyed;
use super::values::*;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::aux_inputs::{lists_aux_inputs, aux_input_placed_correctly};
#[cfg(verus_keep_ghost)]
use crate::numbers::named_by;
use crate::numbers::AuxiliaryInput;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    begun, aux_inputs_fit, in_placeholder_run, kind_fits, nth_named, place_at, run_whole, text_at,
    together_end, uses, prompt_token_at,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::u32_bytes;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::GhostNamedTensor;
use coral_spec::serving::links::LinksV;
use vstd::prelude::*;
use vstd::resource::map::*; // glob: a named import of a ghost item breaks plain cargo
use vstd::resource::Loc;

verus! {

// ---------------------------------------------------------------- One row
/// Input token `i` of the prompt reads a value of kind `k`, and number `n` names its bytes.
// verus-lint: allow(no-new-open-spec): the clause of key_right
pub open spec fn place_use(
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    i: int,
    k: int,
    n: nat,
) -> bool {
    &&& 0 <= k < l.aux_input_kinds.len() && place_at(l.aux_input_kinds[k], q, i) is Some
    &&& uses(l.aux_input_kinds[k], q, i) matches Some(j) && 0 < j < q.inputs.len()
        && q.inputs[j as int].name == l.aux_input_kinds[k].name && named.contains_key((k as nat, n))
        && named[(k as nat, n)] == q.inputs[j as int].data
}

/// Input token `i` is the first of its value, or its key `x` is one more than `before`, the key of
/// the input token before it.
// verus-lint: allow(no-new-open-spec): the clause of key_right
pub open spec fn next_key(l: LinksV, q: ReqInput, i: int, k: int, x: nat, before: nat) -> bool {
    place_at(l.aux_input_kinds[k], q, i) != Some(0nat) ==> i > 0 && x == before + 1
}

/// **`x` is the key of input token `i` of the prompt**: for a token of text, the token itself; for
/// a place of a value, the token combined with the number of the value that the claim says stands
/// there.
#[verifier::opaque]
pub open spec fn key_right(
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    i: int,
    x: nat,
    before: nat,
) -> bool {
    let vs = value_links(l);
    if text_at(l, q, i) {
        x == prompt_token_at(q, i) && x < low(vs)
    } else {
        exists|k: int, n: nat| #[trigger]
            place_use(l, q, named, i, k, n) && x == key_of(vs, prompt_token_at(q, i) as nat, n)
                && next_key(l, q, i, k, x, before)
    }
}

/// What the loop holds between two input tokens: the value whose places are still to come, of kind
/// `kind` and number `number`, how many of them (`left`), and what its number adds to each token.
pub ghost struct PendingValue {
    /// The kind's place in the rule's links.
    pub kind: int,
    /// The number that names the value's bytes.
    pub number: nat,
    /// How many of its places are still to come.
    pub left: nat,
    /// What its number adds to the token of each place.
    pub key_offset: nat,
}

/// Input token `i` goes on with the value of `d`, if places of it are still to come.
#[verifier::opaque]
pub open spec fn due_right(
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    i: int,
    d: PendingValue,
    before: nat,
) -> bool {
    let vs = value_links(l);
    d.left > 0 ==> {
        &&& place_use(l, q, named, i, d.kind, d.number) && d.key_offset == d.number * span(vs)
        &&& d.left + place_at(l.aux_input_kinds[d.kind], q, i)->0 == vs[d.kind].tokens
        &&& next_key(l, q, i, d.kind, key_of(vs, prompt_token_at(q, i) as nat, d.number), before)
    }
}

/// Each of the rule's kinds of value has places, at least one input token, and no token in common
/// with another kind, and the auxiliary inputs of the request fit its prompt.
// verus-lint: allow(no-new-open-spec): what the lemmas of this file ask
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn prompt_ok(l: LinksV, q: ReqInput) -> bool {
    &&& l.aux_input_kinds.len() > 0 && token_ranges_apart(value_links(l)) && aux_inputs_fit(l, q)
    &&& forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> (#[trigger] l.aux_input_kinds[k]).places is Some
}

/// Which place of a value of kind `k` an input token of the prompt is, by its token.
proof fn lemma_place(l: LinksV, q: ReqInput, i: int, k: int)
    requires
        prompt_ok(l, q) && 0 <= k < l.aux_input_kinds.len() && 0 <= i < input_tokens(q).len()
            && prompt_token_at(q, i) >= 0,
    ensures
        value_links(l).len() == l.aux_input_kinds.len(),
        place_at(l.aux_input_kinds[k], q, i) == if places(
            value_links(l)[k],
            prompt_token_at(q, i) as nat,
        ) {
            Some((prompt_token_at(q, i) - value_links(l)[k].first) as nat)
        } else {
            None::<nat>
        },
{
}

/// The places of a value stand together: after a place that is not the last one of its value comes
/// the next, of the same value.
proof fn lemma_run_on(l: LinksV, q: ReqInput, i: int, k: int)
    requires
        prompt_ok(l, q) && 0 <= k < l.aux_input_kinds.len() && place_at(
            l.aux_input_kinds[k],
            q,
            i,
        ) is Some,
    ensures
        i + 1 < input_tokens(q).len(),
        ({
            let (b, p) = (l.aux_input_kinds[k], place_at(l.aux_input_kinds[k], q, i)->0);
            &&& p < value_links(l)[k].tokens
            &&& p + 1 < value_links(l)[k].tokens ==> place_at(b, q, i + 1) == Some(p + 1) && uses(
                b,
                q,
                i + 1,
            ) == uses(b, q, i) && prompt_token_at(q, i + 1) == prompt_token_at(q, i) + 1
        }),
{
    reveal(aux_inputs_fit);
    let (b, p) = (l.aux_input_kinds[k], place_at(l.aux_input_kinds[k], q, i)->0);
    assert(kind_fits(l, b, q));
    assert(run_whole(l, b, q, i, p));
    if p + 1 < value_links(l)[k].tokens {
        assert(place_at(b, q, i + 1) == Some(p + 1));
        assert(begun(b, q, i + 1) == begun(b, q, i));
    }
}

/// The prompt has an input token after the last place of the value that input token `i` belongs to.
proof fn lemma_run_ends(l: LinksV, q: ReqInput, i: int, k: int)
    requires
        prompt_ok(l, q) && 0 <= k < l.aux_input_kinds.len() && place_at(
            l.aux_input_kinds[k],
            q,
            i,
        ) is Some,
    ensures
        i + (value_links(l)[k].tokens - 1 - place_at(l.aux_input_kinds[k], q, i)->0) + 1
            < input_tokens(q).len(),
    decreases value_links(l)[k].tokens - place_at(l.aux_input_kinds[k], q, i)->0,
{
    let p = place_at(l.aux_input_kinds[k], q, i)->0;
    lemma_run_on(l, q, i, k);
    if p + 1 < value_links(l)[k].tokens {
        lemma_run_ends(l, q, i + 1, k);
    }
}

/// The input that is found by its name has that name, and is not before `from`.
proof fn lemma_nth_named(s: Seq<GhostNamedTensor>, name: Seq<char>, r: nat, from: nat)
    ensures
        nth_named(s, name, r, from) matches Some(j) ==> from <= j < s.len() && s[j as int].name
            == name,
    decreases s.len() - from,
{
    if from < s.len() {
        if s[from as int].name != name {
            lemma_nth_named(s, name, r, from + 1);
        } else if r > 0 {
            lemma_nth_named(s, name, (r - 1) as nat, from + 1);
        }
    }
}

/// Where each number of a list names its bytes, the list's map has every value of the list.
proof fn lemma_named_has(vs: Seq<AuxiliaryInput>, known: Map<nat, TensorDataV>, x: int)
    requires
        0 <= x < vs.len(),
        forall|j: int| 0 <= j < vs.len() ==> one_named(#[trigger] vs[j], known),
    ensures
        named_by(vs).contains_key((vs[x].kind as nat, vs[x].value.value_number())),
        named_by(vs)[(vs[x].kind as nat, vs[x].value.value_number())] == vs[x].value.spec_data(),
    decreases vs.len(),
{
    let (rest, last) = (vs.drop_last(), vs.last());
    assert(one_named(vs[vs.len() - 1], known) && one_named(vs[x], known));
    if x < vs.len() - 1 {
        assert forall|j: int| 0 <= j < rest.len() implies one_named(#[trigger] rest[j], known) by {
            assert(one_named(vs[j], known));
        }
        lemma_named_has(rest, known, x);
        assert(rest[x] == vs[x]);
    }
}

/// **A value that begins at input token `i` is due there**, with all its places.
proof fn lemma_due_begins(
    l: LinksV,
    at: Loc,
    q: ReqInput,
    vs: Seq<AuxiliaryInput>,
    known: Map<nat, TensorDataV>,
    x: int,
    before: nat,
)
    requires
        prompt_ok(l, q) && lists_aux_inputs(l, at, q, vs) && 0 <= x < vs.len(),
        forall|j: int| 0 <= j < vs.len() ==> one_named(#[trigger] vs[j], known),
    ensures
        vs[x].kind < l.aux_input_kinds.len(),
        ({
            let (k, n) = (vs[x].kind as int, vs[x].value.value_number());
            due_right(
                l,
                q,
                named_by(vs),
                vs[x].token_index as int,
                PendingValue {
                    kind: k,
                    number: n,
                    left: value_links(l)[k].tokens,
                    key_offset: n * span(value_links(l)),
                },
                before,
            )
        }),
{
    reveal(lists_aux_inputs);
    reveal(due_right);
    let (v, i) = (vs[x], vs[x].token_index as int);
    let (k, n) = (v.kind as int, v.value.value_number());
    assert(aux_input_placed_correctly(l, q, v));
    lemma_named_has(vs, known, x);
    let b = l.aux_input_kinds[k];
    assert(b.places is Some);
    let r = (begun(b, q, i) - 1) as nat;
    lemma_nth_named(q.inputs, b.name, r, 1);
    assert(place_use(l, q, named_by(vs), i, k, n));
}

/// **The key of a place that is due**, and what is due after it.
proof fn lemma_due_key(
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    i: int,
    d: PendingValue,
    before: nat,
)
    requires
        prompt_ok(l, q) && due_right(l, q, named, i, d, before) && d.left > 0 && 0 <= i
            && prompt_token_at(q, i) >= 0,
    ensures
        ({
            let x = (prompt_token_at(q, i) + d.key_offset) as nat;
            key_right(l, q, named, i, x, before) && due_right(
                l,
                q,
                named,
                i + 1,
                PendingValue { left: (d.left - 1) as nat, ..d },
                x,
            )
        }),
{
    reveal(due_right);
    reveal(key_right);
    let vs = value_links(l);
    let (b, w) = (l.aux_input_kinds[d.kind], prompt_token_at(q, i) as nat);
    let x = (w + d.key_offset) as nat;
    assert(x == key_of(vs, w, d.number));
    assert(place_use(l, q, named, i, d.kind, d.number));
    assert(!text_at(l, q, i)) by {
        assert(place_at(l.aux_input_kinds[d.kind], q, i) is Some);
    }
    lemma_run_on(l, q, i, d.kind);
    if d.left > 1 {
        assert(place_use(l, q, named, i + 1, d.kind, d.number));
        assert(key_of(vs, w + 1, d.number) == x + 1);
    }
}

/// A token below every place token is a token of text, and is its own key.
proof fn lemma_text_key(
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    i: int,
    before: nat,
)
    requires
        prompt_ok(l, q) && 0 <= i < input_tokens(q).len() && 0 <= prompt_token_at(q, i) < low(
            value_links(l),
        ),
    ensures
        key_right(l, q, named, i, prompt_token_at(q, i) as nat, before),
{
    reveal(key_right);
    let vs = value_links(l);
    assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies place_at(
        #[trigger] l.aux_input_kinds[k],
        q,
        i,
    ) is None by {
        lemma_place(l, q, i, k);
        if places(vs[k], prompt_token_at(q, i) as nat) {
            lemma_place_above(vs, k, prompt_token_at(q, i) as nat);
        }
    }
}

/// **What the key of input token `i` says**, kind by kind.
proof fn lemma_key_right(
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    i: int,
    x: nat,
    before: nat,
)
    requires
        prompt_ok(l, q) && key_right(l, q, named, i, x, before) && 0 <= i < input_tokens(q).len()
            && prompt_token_at(q, i) >= 0,
    ensures
        token_id_of(value_links(l), x) == prompt_token_at(q, i),
        text_at(l, q, i) ==> !valued(value_links(l), x) && input_tokens_computed_after(
            value_links(l),
            x,
        ) == 0 && starts_whole(value_links(l), x),
        forall|k: int|
            0 <= k < l.aux_input_kinds.len() ==> match place_at(
                #[trigger] l.aux_input_kinds[k],
                q,
                i,
            ) {
                None => number_of(value_links(l), x, k) is None,
                Some(p) => {
                    &&& number_of(value_links(l), x, k) matches Some(n) && place_use(
                        l,
                        q,
                        named,
                        i,
                        k,
                        n,
                    )
                    &&& p > 0 ==> i > 0 && x == before + 1
                    &&& !starts_whole(value_links(l), x) ==> p > 0
                    &&& input_tokens_computed_after(value_links(l), x) == if value_links(
                        l,
                    )[k].together {
                        (value_links(l)[k].tokens - 1 - p) as nat
                    } else {
                        0
                    }
                },
            },
{
    reveal(key_right);
    let (vs, w) = (value_links(l), prompt_token_at(q, i) as nat);
    if text_at(l, q, i) {
        lemma_key_of_text(vs, w);
    } else {
        let (c, n) = choose|k: int, n: nat| #[trigger]
            place_use(l, q, named, i, k, n) && x == key_of(vs, w, n) && next_key(
                l,
                q,
                i,
                k,
                x,
                before,
            );
        lemma_place(l, q, i, c);
        lemma_key_of_place(vs, c, w, n);
        assert forall|k: int| 0 <= k < l.aux_input_kinds.len() && k != c implies place_at(
            #[trigger] l.aux_input_kinds[k],
            q,
            i,
        ) is None by {
            lemma_place(l, q, i, k);
            if places(vs[k], w) {
                lemma_one_kind(vs, w, k, c);
            }
        }
        assert(number_of(vs, x, c) == Some(n));
    }
}

/// Up to which input token the ones computed together with input token `i` go, by the kind that it
/// is a place of.
proof fn lemma_together(l: LinksV, q: ReqInput, i: int, k: int)
    requires
        prompt_ok(l, q) && 0 <= i < input_tokens(q).len() && prompt_token_at(q, i) >= 0,
        0 <= k < l.aux_input_kinds.len() && place_at(l.aux_input_kinds[k], q, i) is Some,
    ensures
        together_end(l, q, i) == i + if value_links(l)[k].together {
            value_links(l)[k].tokens - 1 - place_at(l.aux_input_kinds[k], q, i)->0
        } else {
            0
        },
{
    let (vs, w) = (value_links(l), prompt_token_at(q, i) as nat);
    lemma_place(l, q, i, k);
    assert forall|j: int| #[trigger] in_placeholder_run(l, q, i, j) implies j == k by {
        lemma_place(l, q, i, j);
        lemma_one_kind(vs, w, j, k);
    }
    if vs[k].together {
        assert(in_placeholder_run(l, q, i, k));
    }
}

// ---------------------------------------------------------------- All rows of a prompt
/// The key before input token `i` of the tokens `tokens`; 0 before the first.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn previous_key(tokens: Seq<TensorDataV>, i: int) -> nat {
    if i > 0 {
        token_id_in(tokens[i - 1])
    } else {
        0
    }
}

/// Entry `i` of `tokens` is the key of the prompt's input token `i`.
// verus-lint: allow(no-new-open-spec): one name for the clause that the loop keeps
pub open spec fn key_there(
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    tokens: Seq<TensorDataV>,
    i: int,
) -> bool {
    key_right(l, q, named, i, token_id_in(tokens[i]), previous_key(tokens, i))
}

/// The input tokens `token_ids` are the prompt's tokens, of four bytes each.
#[verifier::opaque]
pub open spec fn are_prompt_token_ids(q: ReqInput, token_ids: Seq<TensorDataV>) -> bool {
    &&& token_ids.len() == input_tokens(q).len()
    &&& forall|i: int|
        0 <= i < token_ids.len() ==> one_token_id(#[trigger] token_ids[i]) && prompt_token_at(q, i)
            == token_id_in(token_ids[i])
    &&& forall|i: int, cx: CodecEnv|
        0 <= i < token_ids.len() ==> #[trigger] input_tokens(q)[i].meaning(cx)
            == token_ids[i].meaning(cx)
}

/// Input tokens of four bytes each that mean what the prompt's do.
proof fn lemma_prompt_token_ids(q: ReqInput, token_ids: Seq<TensorDataV>)
    requires
        input_tokens_mean_same(input_tokens(q), token_ids),
        forall|i: int| 0 <= i < token_ids.len() ==> one_token_id(#[trigger] token_ids[i]),
    ensures
        are_prompt_token_ids(q, token_ids),
{
    reveal(input_tokens_mean_same);
    reveal(are_prompt_token_ids);
    assert forall|i: int| 0 <= i < token_ids.len() implies prompt_token_at(q, i) == token_id_in(
        #[trigger] token_ids[i],
    ) by {
        let a = input_tokens(q)[i];
        assert forall|cx: CodecEnv| #[trigger] a.meaning(cx) == token_ids[i].meaning(cx) by {}
        lemma_client_token_id(a, token_ids[i]);
    }
}

/// The keys stand for the prompt's tokens.
proof fn lemma_token_ids_mean(
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    token_ids: Seq<TensorDataV>,
    tokens: Seq<TensorDataV>,
)
    requires
        prompt_ok(l, q) && are_prompt_token_ids(q, token_ids) && tokens.len() == token_ids.len(),
        forall|i: int| 0 <= i < tokens.len() ==> one_token_id(#[trigger] tokens[i]),
        forall|i: int| 0 <= i < tokens.len() ==> #[trigger] key_there(l, q, named, tokens, i),
    ensures
        input_tokens_mean_same(input_tokens(q), tokens_of_keys(value_links(l), tokens)),
{
    reveal(input_tokens_mean_same);
    reveal(are_prompt_token_ids);
    let vs = value_links(l);
    let kept = tokens_of_keys(vs, tokens);
    assert forall|i: int, cx: CodecEnv| 0 <= i < tokens.len() implies #[trigger] input_tokens(
        q,
    )[i].meaning(cx) == #[trigger] kept[i].meaning(cx) by {
        assert(key_there(l, q, named, tokens, i) && one_token_id(tokens[i]) && one_token_id(
            token_ids[i],
        ));
        lemma_key_right(l, q, named, i, token_id_in(tokens[i]), previous_key(tokens, i));
        lemma_token_row(vs, tokens[i]);
        assert(kept[i] == token_of_key(vs, tokens[i]));
        lemma_same_token_id(kept[i], token_ids[i], cx);
    }
}

/// The keys `tokens` are whole values and tokens of text, and each number in them names a value of
/// the request.
proof fn lemma_rows_whole(
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    token_ids: Seq<TensorDataV>,
    tokens: Seq<TensorDataV>,
)
    requires
        prompt_ok(l, q) && are_prompt_token_ids(q, token_ids) && tokens.len() == token_ids.len(),
        forall|i: int| 0 <= i < tokens.len() ==> one_token_id(#[trigger] tokens[i]),
        forall|i: int| 0 <= i < tokens.len() ==> #[trigger] key_there(l, q, named, tokens, i),
    ensures
        input_tokens_whole(value_links(l), tokens),
        numbers_named(value_links(l), tokens, named),
{
    let vs = value_links(l);
    assert forall|i: int| 0 <= i < tokens.len() implies prompt_token_at(q, i) >= 0 by {
        reveal(are_prompt_token_ids);
        assert(prompt_token_at(q, i) == token_id_in(token_ids[i]));
    }
    assert(tokens.len() == input_tokens(q).len()) by {
        reveal(are_prompt_token_ids);
    }
    assert(input_tokens_whole(vs, tokens)) by {
        reveal(input_tokens_whole);
        assert forall|i: int|
            0 <= i < tokens.len() && input_tokens_computed_after(
                vs,
                token_id_in(#[trigger] tokens[i]),
            ) > 0 implies i + 1 < tokens.len() && token_id_in(tokens[i + 1]) == token_id_in(
            tokens[i],
        ) + 1 by {
            assert(key_there(l, q, named, tokens, i));
            lemma_key_right(l, q, named, i, token_id_in(tokens[i]), previous_key(tokens, i));
            let k = choose|k: int|
                0 <= k < l.aux_input_kinds.len() && place_at(
                    #[trigger] l.aux_input_kinds[k],
                    q,
                    i,
                ) is Some;
            lemma_run_on(l, q, i, k);
            assert(key_there(l, q, named, tokens, i + 1));
            lemma_key_right(
                l,
                q,
                named,
                i + 1,
                token_id_in(tokens[i + 1]),
                previous_key(tokens, i + 1),
            );
            assert(place_at(l.aux_input_kinds[k], q, i + 1) is Some);
        }
        assert forall|i: int|
            0 < i < tokens.len() && !starts_whole(
                vs,
                token_id_in(#[trigger] tokens[i]),
            ) implies token_id_in(tokens[i]) == token_id_in(tokens[i - 1]) + 1 by {
            assert(key_there(l, q, named, tokens, i));
            lemma_key_right(l, q, named, i, token_id_in(tokens[i]), previous_key(tokens, i));
            let k = choose|k: int|
                0 <= k < l.aux_input_kinds.len() && place_at(
                    #[trigger] l.aux_input_kinds[k],
                    q,
                    i,
                ) is Some;
            assert(place_at(l.aux_input_kinds[k], q, i) is Some);
        }
        if tokens.len() > 0 {
            let i = tokens.len() - 1;
            assert(key_there(l, q, named, tokens, i));
            lemma_key_right(l, q, named, i, token_id_in(tokens[i]), previous_key(tokens, i));
            assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies place_at(
                #[trigger] l.aux_input_kinds[k],
                q,
                i,
            ) is None by {
                if place_at(l.aux_input_kinds[k], q, i) is Some {
                    lemma_run_on(l, q, i, k);
                }
            }
        }
    }
    assert(numbers_named(vs, tokens, named)) by {
        reveal(numbers_named);
        assert forall|i: int, k: int| 0 <= i < tokens.len() && 0 <= k < vs.len() implies (
        #[trigger] number_of(vs, token_id_in(tokens[i]), k) matches Some(n) ==> named.contains_key(
            (k as nat, n),
        )) by {
            assert(key_there(l, q, named, tokens, i));
            lemma_key_right(l, q, named, i, token_id_in(tokens[i]), previous_key(tokens, i));
            assert(place_at(l.aux_input_kinds[k], q, i) is None || place_at(
                l.aux_input_kinds[k],
                q,
                i,
            ) is Some);
        }
    }
}

/// Input token `i` reads the same value of kind `k` by its key as by the claim.
proof fn lemma_uses_keyed(l: LinksV, rl: ReqLine, token_ids: Seq<TensorDataV>, i: int, k: int)
    requires
        prompt_ok(l, rl.input) && are_prompt_token_ids(rl.input, token_ids) && rl.tokens.len()
            == token_ids.len(),
        0 <= i < rl.tokens.len() && 0 <= k < l.aux_input_kinds.len() && key_there(
            l,
            rl.input,
            rl.aux_inputs,
            rl.tokens,
            i,
        ),
    ensures
        match uses(l.aux_input_kinds[k], rl.input, i) {
            None => number_of(value_links(l), token_id_in(rl.tokens[i]), k) is None,
            Some(j) => 0 < j < rl.input.inputs.len() && rl.input.inputs[j as int].name
                == l.aux_input_kinds[k].name && (number_of(
                value_links(l),
                token_id_in(rl.tokens[i]),
                k,
            ) matches Some(n) && rl.aux_inputs.contains_key((k as nat, n)) && rl.aux_inputs[(
                k as nat,
                n,
            )] == rl.input.inputs[j as int].data),
        },
{
    let q = rl.input;
    assert(prompt_token_at(q, i) >= 0 && i < input_tokens(q).len()) by {
        reveal(are_prompt_token_ids);
        assert(prompt_token_at(q, i) == token_id_in(token_ids[i]));
    }
    lemma_key_right(l, q, rl.aux_inputs, i, token_id_in(rl.tokens[i]), previous_key(rl.tokens, i));
    assert(l.aux_input_kinds[k].places is Some);
    if let Some(p) = place_at(l.aux_input_kinds[k], q, i) {
        let n = number_of(value_links(l), token_id_in(rl.tokens[i]), k)->0;
        assert(place_use(l, q, rl.aux_inputs, i, k, n));
    } else {
        assert(uses(l.aux_input_kinds[k], q, i) is None);
    }
}

/// The input tokens computed together with input token `i` end at the same one by its key as by the
/// claim.
proof fn lemma_together_keyed(l: LinksV, rl: ReqLine, token_ids: Seq<TensorDataV>, i: int)
    requires
        prompt_ok(l, rl.input) && are_prompt_token_ids(rl.input, token_ids) && rl.tokens.len()
            == token_ids.len(),
        0 <= i < rl.tokens.len() && key_there(l, rl.input, rl.aux_inputs, rl.tokens, i),
    ensures
        together_end(l, rl.input, i) == i + input_tokens_computed_after(
            value_links(l),
            token_id_in(rl.tokens[i]),
        ),
        together_end(l, rl.input, i) < rl.tokens.len(),
{
    let q = rl.input;
    assert(prompt_token_at(q, i) >= 0 && rl.tokens.len() == input_tokens(q).len()) by {
        reveal(are_prompt_token_ids);
        assert(prompt_token_at(q, i) == token_id_in(token_ids[i]));
    }
    lemma_key_right(l, q, rl.aux_inputs, i, token_id_in(rl.tokens[i]), previous_key(rl.tokens, i));
    if text_at(l, q, i) {
        assert forall|k: int| !#[trigger] in_placeholder_run(l, q, i, k) by {
            if 0 <= k < l.aux_input_kinds.len() {
                assert(place_at(l.aux_input_kinds[k], q, i) is None);
            }
        }
    } else {
        let k = choose|k: int|
            0 <= k < l.aux_input_kinds.len() && place_at(
                #[trigger] l.aux_input_kinds[k],
                q,
                i,
            ) is Some;
        lemma_together(l, q, i, k);
        lemma_run_ends(l, q, i, k);
        lemma_run_on(l, q, i, k);
    }
}

/// What the claim says of the input tokens and their auxiliary inputs is what the keys say.
proof fn lemma_aux_inputs_keyed(l: LinksV, rl: ReqLine, token_ids: Seq<TensorDataV>)
    requires
        prompt_ok(l, rl.input) && are_prompt_token_ids(rl.input, token_ids) && rl.tokens.len()
            == token_ids.len(),
        forall|i: int|
            0 <= i < rl.tokens.len() ==> #[trigger] key_there(
                l,
                rl.input,
                rl.aux_inputs,
                rl.tokens,
                i,
            ),
    ensures
        aux_inputs_keyed(l, rl),
{
    reveal(aux_inputs_keyed);
    let vs = value_links(l);
    assert(aux_inputs_fit(l, rl.input));
    assert forall|i: int, k: int|
        0 <= i < rl.tokens.len() && 0 <= k < l.aux_input_kinds.len() implies match #[trigger] uses(
        l.aux_input_kinds[k],
        rl.input,
        i,
    ) {
        None => number_of(vs, token_id_in(rl.tokens[i]), k) is None,
        Some(j) => 0 < j < rl.input.inputs.len() && rl.input.inputs[j as int].name
            == l.aux_input_kinds[k].name && (number_of(
            vs,
            token_id_in(rl.tokens[i]),
            k,
        ) matches Some(n) && rl.aux_inputs.contains_key((k as nat, n)) && rl.aux_inputs[(
            k as nat,
            n,
        )] == rl.input.inputs[j as int].data),
    } by {
        assert(key_there(l, rl.input, rl.aux_inputs, rl.tokens, i));
        lemma_uses_keyed(l, rl, token_ids, i, k);
    }
    assert forall|i: int| 0 <= i < rl.tokens.len() implies #[trigger] together_end(l, rl.input, i)
        == i + input_tokens_computed_after(vs, token_id_in(rl.tokens[i])) < rl.tokens.len() by {
        assert(key_there(l, rl.input, rl.aux_inputs, rl.tokens, i));
        lemma_together_keyed(l, rl, token_ids, i);
    }
}

// ---------------------------------------------------------------- The numbers
/// **One number names one value** in all of the auxiliary inputs of a request: every value has the
/// lasting fact of the ledger that gave its number.
#[allow(clippy::len_zero, reason = "Verus has no specification for a slice's is_empty")]
pub fn collect_number_facts(
    vs: &[AuxiliaryInput],
    Ghost(l): Ghost<LinksV>,
    Ghost(at): Ghost<Loc>,
    Ghost(q): Ghost<ReqInput>,
) -> (known: Ghost<Map<nat, TensorDataV>>)
    requires
        lists_aux_inputs(l, at, q, vs@),
    ensures
        forall|j: int| 0 <= j < vs@.len() ==> one_named(#[trigger] vs@[j], known@),
{
    proof {
        reveal(lists_aux_inputs);
    }
    if vs.len() == 0 {
        return Ghost(Map::empty());
    }
    let Tracked(first) = vs[0].value.fact();
    let tracked mut seen = first.submap();
    let mut i: usize = 1;
    while i < vs.len()
        invariant
            1 <= i <= vs@.len() && seen.id() == at,
            forall|j: int| 0 <= j < vs@.len() ==> (#[trigger] vs@[j]).value.ledger() == at,
            forall|j: int| 0 <= j < i ==> one_named(#[trigger] vs@[j], seen@),
        decreases vs@.len() - i,
    {
        let Tracked(more) = vs[i].value.fact();
        proof {
            let ghost was = seen@;
            seen.combine_points_to(more);
            assert forall|j: int| 0 <= j < i implies one_named(#[trigger] vs@[j], seen@) by {
                assert(one_named(vs@[j], was));
            }
        }
        i += 1;
    }
    Ghost(seen@)
}

// ---------------------------------------------------------------- The loop
/// **What the keys of a request's input tokens are made of**: the graph and the rule's links, the
/// request with what the numbers of its values name, and the tokens of its prompt as bytes.
pub ghost struct Keying {
    /// The graph.
    pub g: StepSchema,
    /// The rule's links.
    pub l: LinksV,
    /// The request.
    pub q: ReqInput,
    /// What a kind and a number name.
    pub named: Map<(nat, nat), TensorDataV>,
    /// The tokens of the prompt.
    pub token_ids: Seq<u8>,
}

/// How far the loop has come.
pub ghost struct KeyingProgress {
    /// The bytes at this point of the loop.
    pub b: Seq<u8>,
    /// The next input token.
    pub i: int,
    /// What is due there.
    pub d: PendingValue,
}

/// **The first `s.i` input tokens of the bytes `s.b` have their keys**, the others are still the
/// tokens of the prompt, and `s.d` is due at input token `s.i`.
#[verifier::opaque]
pub open spec fn tokens_keyed_below(k: Keying, s: KeyingProgress) -> bool {
    let (g, l, q, token_ids, b, i) = (k.g, k.l, k.q, k.token_ids, s.b, s.i);
    &&& token_id_form(g) && g.links() == value_links(l) && prompt_ok(l, q) && are_prompt_token_ids(
        q,
        input_tokens_of(g, token_ids),
    )
    &&& b.len() == token_ids.len() && 0 <= i <= b.len() / 4
    &&& forall|j: int|
        i <= j < b.len() / 4 ==> #[trigger] input_token_at(g, b, j) == input_token_at(
            g,
            token_ids,
            j,
        )
    &&& forall|j: int| 0 <= j < i ==> #[trigger] key_there(l, q, k.named, input_tokens_of(g, b), j)
    &&& due_right(l, q, k.named, i, s.d, previous_key(input_tokens_of(g, b), i))
}

/// **Before the first input token.**
pub proof fn lemma_keyed_none(k: Keying, at: Loc, vs: Seq<AuxiliaryInput>, d: PendingValue)
    requires
        schema_ok(k.g) && schema_links(k.g) == step_graph_links(k.l) && k.g.values@.len() > 0,
        input_tokens_mean_same(input_tokens(k.q), input_tokens_of(k.g, k.token_ids)),
        lists_aux_inputs(k.l, at, k.q, vs) && k.named == named_by(vs) && d.left == 0,
    ensures
        tokens_keyed_below(k, KeyingProgress { b: k.token_ids, i: 0, d }),
{
    let (g, l, q, token_ids) = (k.g, k.l, k.q, k.token_ids);
    lemma_step_graph_links(l);
    lemma_link_kinds(g);
    lemma_kinds_formed(g);
    let ks = value_links(l);
    assert(ks.len() == l.aux_input_kinds.len());
    assert(prompt_ok(l, q)) by {
        reveal(lists_aux_inputs);
        assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies (
        #[trigger] l.aux_input_kinds[k]).places is Some by {
            assert(ks[k].tokens > 0);
        }
    }
    let tokens = input_tokens_of(g, token_ids);
    assert forall|i: int| 0 <= i < tokens.len() implies one_token_id(#[trigger] tokens[i]) by {
        lemma_input_tokens_len(g, token_ids);
        lemma_token_id_at(g, token_ids, i);
    }
    lemma_prompt_token_ids(q, tokens);
    reveal(tokens_keyed_below);
    reveal(due_right);
}

/// Where an input token has four bytes, the bytes `b` have one input token for every four.
proof fn lemma_input_tokens_len(g: StepSchema, b: Seq<u8>)
    requires
        token_id_form(g),
    ensures
        input_tokens_of(g, b).len() == b.len() / 4,
{
}

/// **A value of the request, `vs[x]`, begins at the next input token**: all its places are due.
pub proof fn lemma_keyed_begins(
    k: Keying,
    at: Loc,
    vs: Seq<AuxiliaryInput>,
    known: Map<nat, TensorDataV>,
    s: KeyingProgress,
    x: int,
    d: PendingValue,
)
    requires
        tokens_keyed_below(k, s) && k.named == named_by(vs),
        lists_aux_inputs(k.l, at, k.q, vs) && 0 <= x < vs.len() && vs[x].token_index == s.i,
        forall|j: int| 0 <= j < vs.len() ==> one_named(#[trigger] vs[j], known),
        vs[x].kind < k.g.values@.len(),
        d == (PendingValue {
            kind: vs[x].kind as int,
            number: vs[x].value.value_number(),
            left: k.g.values@[vs[x].kind as int].tokens as nat,
            key_offset: vs[x].value.value_number() * span(k.g.links()),
        }),
    ensures
        tokens_keyed_below(k, KeyingProgress { d, ..s }),
{
    reveal(tokens_keyed_below);
    lemma_due_begins(k.l, at, k.q, vs, known, x, previous_key(input_tokens_of(k.g, s.b), s.i));
    assert(value_links(k.l)[d.kind] == k.g.values@[d.kind].link());
}

/// The next input token is still that of the prompt.
proof fn lemma_keyed_token(k: Keying, s: KeyingProgress, w: u32)
    requires
        tokens_keyed_below(k, s) && s.i < s.b.len() / 4,
        u32_bytes(w) == s.b.subrange(4 * s.i, 4 * s.i + 4),
    ensures
        prompt_token_at(k.q, s.i) == w && s.i < input_tokens(k.q).len() && token_id_in(
            input_token_at(k.g, s.b, s.i),
        ) == w,
{
    let (g, token_ids, b, i) = (k.g, k.token_ids, s.b, s.i);
    reveal(tokens_keyed_below);
    reveal(are_prompt_token_ids);
    lemma_token_id_at(g, b, i);
    lemma_token_id_at(g, token_ids, i);
    lemma_token_id_read(input_token_at(g, b, i), w);
    assert(input_tokens_of(g, token_ids)[i] == input_token_at(g, token_ids, i));
}

/// What is said of the first `i` keys stays true when those keys stay the same.
proof fn lemma_keys_stay(
    g: StepSchema,
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    b: Seq<u8>,
    b2: Seq<u8>,
    i: int,
)
    requires
        token_id_form(g) && 0 <= i <= b.len() / 4 && b2.len() == b.len(),
        forall|j: int|
            0 <= j < i ==> #[trigger] input_token_at(g, b2, j) == input_token_at(g, b, j),
        forall|j: int| 0 <= j < i ==> #[trigger] key_there(l, q, named, input_tokens_of(g, b), j),
    ensures
        forall|j: int| 0 <= j < i ==> #[trigger] key_there(l, q, named, input_tokens_of(g, b2), j),
        previous_key(input_tokens_of(g, b2), i) == previous_key(input_tokens_of(g, b), i),
{
    let (r, r2) = (input_tokens_of(g, b), input_tokens_of(g, b2));
    lemma_input_tokens_len(g, b);
    lemma_input_tokens_len(g, b2);
    assert forall|j: int| 0 <= j < i implies #[trigger] r2[j] == r[j] by {
        assert(input_token_at(g, b2, j) == input_token_at(g, b, j));
    }
    assert forall|j: int| 0 <= j < i implies #[trigger] key_there(l, q, named, r2, j) by {
        assert(key_there(l, q, named, r, j));
        assert(r2[j] == r[j]);
        if j > 0 {
            assert(r2[j - 1] == r[j - 1]);
        }
    }
    if i > 0 {
        assert(r2[i - 1] == r[i - 1]);
    }
}

/// **The next input token is a place of the value that is due**: the token `w` there becomes the
/// key `x`, and `b2` are the bytes with it.
pub proof fn lemma_keyed_place(k: Keying, s: KeyingProgress, b2: Seq<u8>, w: u32, x: u32)
    requires
        tokens_keyed_below(k, s) && s.i < s.b.len() / 4 && s.d.left > 0,
        u32_bytes(w) == s.b.subrange(4 * s.i, 4 * s.i + 4) && x == w + s.d.key_offset,
        b2.len() == s.b.len() && b2.subrange(4 * s.i, 4 * s.i + 4) == u32_bytes(x),
        forall|j: int|
            0 <= j < s.b.len() && !(4 * s.i <= j < 4 * s.i + 4) ==> #[trigger] b2[j] == s.b[j],
    ensures
        tokens_keyed_below(
            k,
            KeyingProgress {
                b: b2,
                i: s.i + 1,
                d: PendingValue { left: (s.d.left - 1) as nat, ..s.d },
            },
        ),
{
    let (g, l, q, named, token_ids) = (k.g, k.l, k.q, k.named, k.token_ids);
    let (b, i, d) = (s.b, s.i, s.d);
    lemma_keyed_token(k, s, w);
    reveal(tokens_keyed_below);
    lemma_key_put(g, b, b2, i, x);
    lemma_keys_stay(g, l, q, named, b, b2, i);
    let r2 = input_tokens_of(g, b2);
    lemma_token_id_at(g, b2, i);
    assert(r2[i] == input_token_at(g, b2, i) && token_id_in(r2[i]) == x);
    lemma_due_key(l, q, named, i, d, previous_key(input_tokens_of(g, b), i));
    assert(key_there(l, q, named, r2, i));
    assert(previous_key(r2, i + 1) == x);
    assert forall|j: int| 0 <= j < i + 1 implies #[trigger] key_there(l, q, named, r2, j) by {
        if j < i {
            assert(key_there(l, q, named, input_tokens_of(g, b), j));
        }
    }
    assert forall|j: int| i + 1 <= j < b2.len() / 4 implies #[trigger] input_token_at(g, b2, j)
        == input_token_at(g, token_ids, j) by {
        assert(input_token_at(g, b, j) == input_token_at(g, token_ids, j));
    }
}

/// **The next input token is a token of text**: it stays, and nothing is due after it.
pub proof fn lemma_keyed_text(k: Keying, s: KeyingProgress, w: u32)
    requires
        tokens_keyed_below(k, s) && s.i < s.b.len() / 4 && s.d.left == 0,
        u32_bytes(w) == s.b.subrange(4 * s.i, 4 * s.i + 4) && w < low(k.g.links()),
    ensures
        tokens_keyed_below(k, KeyingProgress { i: s.i + 1, ..s }),
{
    let (g, l, q, named, b, i) = (k.g, k.l, k.q, k.named, s.b, s.i);
    lemma_keyed_token(k, s, w);
    reveal(tokens_keyed_below);
    reveal(due_right);
    let r = input_tokens_of(g, b);
    lemma_token_id_at(g, b, i);
    lemma_text_key(l, q, named, i, previous_key(r, i));
    assert(key_there(l, q, named, r, i));
    assert forall|j: int| 0 <= j < i + 1 implies #[trigger] key_there(l, q, named, r, j) by {
        if j < i {
            assert(key_there(l, q, named, input_tokens_of(g, b), j));
        }
    }
}

/// **After the last input token** the bytes are the keys of the request's input tokens: what
/// lineage asks of them, and what the claim says of them.
pub proof fn lemma_keyed_all(k: Keying, b: Seq<u8>, d: PendingValue)
    requires
        tokens_keyed_below(k, KeyingProgress { b, i: (b.len() / 4) as int, d }),
    ensures
        input_tokens_keyed(k.g.links(), k.q, input_tokens_of(k.g, b), k.named),
        forall|rl: ReqLine|
            rl.input == k.q && rl.tokens == input_tokens_of(k.g, b) && rl.aux_inputs == k.named
                ==> #[trigger] aux_inputs_keyed(k.l, rl),
{
    let (g, l, q, named, token_ids) = (k.g, k.l, k.q, k.named, k.token_ids);
    reveal(tokens_keyed_below);
    let (tokens, old) = (input_tokens_of(g, b), input_tokens_of(g, token_ids));
    lemma_input_tokens_len(g, b);
    lemma_input_tokens_len(g, token_ids);
    assert forall|i: int| 0 <= i < tokens.len() implies one_token_id(#[trigger] tokens[i]) by {
        lemma_token_id_at(g, b, i);
    }
    lemma_token_ids_mean(l, q, named, old, tokens);
    lemma_rows_whole(l, q, named, old, tokens);
    assert forall|rl: ReqLine|
        rl.input == q && rl.tokens == tokens && rl.aux_inputs
            == named implies #[trigger] aux_inputs_keyed(l, rl) by {
        assert forall|i: int| 0 <= i < rl.tokens.len() implies #[trigger] key_there(
            l,
            rl.input,
            rl.aux_inputs,
            rl.tokens,
            i,
        ) by {
            assert(key_there(l, q, named, tokens, i));
        }
        lemma_aux_inputs_keyed(l, rl, old);
    }
}

// ---------------------------------------------------------------- Control
/// A key whose number names none of the request's own values is refused at a place of a value: so
/// no input token of a request has the key of another request's value.
proof fn lemma_strange_number_refused(
    l: LinksV,
    q: ReqInput,
    named: Map<(nat, nat), TensorDataV>,
    i: int,
    k: int,
    n: nat,
    before: nat,
)
    requires
        prompt_ok(l, q) && 0 <= i < input_tokens(q).len() && prompt_token_at(q, i) >= 0,
        0 <= k < l.aux_input_kinds.len() && place_at(l.aux_input_kinds[k], q, i) is Some
            && !named.contains_key((k as nat, n)),
    ensures
        !key_right(l, q, named, i, key_of(value_links(l), prompt_token_at(q, i) as nat, n), before),
{
    let (vs, w) = (value_links(l), prompt_token_at(q, i) as nat);
    let x = key_of(vs, w, n);
    if key_right(l, q, named, i, x, before) {
        lemma_key_right(l, q, named, i, x, before);
        lemma_place(l, q, i, k);
        lemma_key_of_place(vs, k, w, n);
        assert(number_of(vs, x, k) == Some(n));
        assert(place_at(l.aux_input_kinds[k], q, i) is Some);
    }
}

} // verus!
