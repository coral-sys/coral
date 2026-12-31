//! **What lineage keeps of the auxiliary inputs of requests**, beside their input tokens: which
//! value each input token reads, which step holds it, which input tokens are computed together, and
//! that a number names one value for good. All of it is read off the input tokens' keys (`keys`),
//! and without a kind of value all of it is trivially true (`lemma_no_values`).
//!
//! - V1. An input token that a client sent has, on the edge of each kind, the step that holds the
//!   value of the number in its key, and no step where its key has none; every other step has none
//!   there.
//! - V2. A step that holds a value is of its kind's stage and of no request, took in no input
//!   token, follows no step but the load step, and is computed alone; and every step of a kind's
//!   stage holds a value. That it does follow the load step is stated by `load_ok`.
//! - V3. The input tokens of one value that a client sent are computed together: each of them has
//!   the last one as the last step of its group, and is followed by the next. Every other step is
//!   alone. And a step that goes on with a value comes directly after the step that it goes on
//!   from, so no chain leaves a group halfway.
//! - V4. An input token that the engine fed, and that the host knows, is a token of text. So no
//!   page that another request generated is taken for a place of a value.
//! - V5. A request's input tokens are the keys of its input's tokens, with whole values one after
//!   the other, and each number in them names an auxiliary input that the request has. Which one is
//!   stated by `aux_inputs_keyed`, and admission shows it. The last input token is a token of text,
//!   so the step that gives the first output is computed alone.
//! - V6. One kind and one number always name the same bytes, both in a step that holds the value
//!   and in a request that has it as an auxiliary input.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::super::keys::*;
use super::*;
use vstd::prelude::*;

verus! {

/// The number of the value of kind `k` that the step with line `ln` reads: a client's input token
/// reads what its key says, and no other step reads any.
// verus-lint: allow(no-new-open-spec): which value a step reads, by its line; the request map reads it as stated
pub open spec fn number_at(vs: Seq<ValueLink>, ln: StepLine, k: int) -> Option<nat> {
    if ln.token is Some && !ln.fed {
        number_of(vs, token_id_in(ln.token->0), k)
    } else {
        None
    }
}

/// How many steps after the one with line `ln` are computed together with it.
// verus-lint: allow(no-new-open-spec): the group of a step, by its line
pub open spec fn group_steps_after(vs: Seq<ValueLink>, ln: StepLine) -> nat {
    if ln.token is Some && !ln.fed {
        input_tokens_computed_after(vs, token_id_in(ln.token->0))
    } else {
        0
    }
}

/// The input token that a run holds at a step with line `ln`: for a client's input token, the token
/// of its key; for a fed one, the token itself, which has no number.
// verus-lint: allow(no-new-open-spec): what the run is compared with
pub open spec fn held_step_input(vs: Seq<ValueLink>, ln: StepLine) -> TensorDataV {
    if ln.fed {
        ln.token->0
    } else {
        token_of_key(vs, ln.token->0)
    }
}

/// Step `e` holds the value of kind `k` and number `n`.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn step_holds_value(t: LineageLog, e: StepId, k: nat, n: nat) -> bool {
    e.0 < t.steps.len() && (line(t.steps, e).value matches Some(v) && v.kind == k && v.number == n)
}

/// V1 of step `s`, on the edge of kind `k`.
// verus-lint: allow(no-new-open-spec): the clause of values_linked, which the request map reads
pub open spec fn reads_right(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
    k: int,
) -> bool {
    match number_at(l.values, line(t.steps, s), k) {
        Some(n) => parent(d, s, l.values[k].edge) matches Some(e) && step_holds_value(
            t,
            e,
            k as nat,
            n,
        ),
        None => parent(d, s, l.values[k].edge) is None,
    }
}

/// V2 of step `s`, which holds the value `v`.
#[verifier::opaque]
pub open spec fn holds_alone(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
    v: HeldValue,
) -> bool {
    let ln = line(t.steps, s);
    &&& v.kind < l.values.len() && d.steps[s.0 as int].stage == l.values[v.kind as int].stage
    &&& ln.req is None && ln.token is None && !ln.fed && ln.took is None
    &&& forall|e: EdgeId| e != l.load_edge ==> #[trigger] parent(d, s, e) is None
    &&& parent(d, s, l.load_edge) matches Some(p) ==> is_load_step_in_log(d, l, t, p)
}

/// **V1 and V2 of every step.**
#[verifier::opaque]
pub open spec fn values_linked(d: StepGraph, l: StepGraphLinks, t: LineageLog) -> bool {
    &&& forall|s: StepId, k: int|
        s.0 < d.steps.len() && 0 <= k < l.values.len() ==> #[trigger] reads_right(d, l, t, s, k)
    &&& forall|s: StepId|
        s.0 < d.steps.len() ==> ((#[trigger] line(t.steps, s)).value matches Some(v)
            ==> holds_alone(d, l, t, s, v))
    &&& forall|s: StepId, k: int|
        s.0 < d.steps.len() && 0 <= k < l.values.len() && d.steps[s.0 as int].stage == (
        #[trigger] l.values[k]).stage ==> (#[trigger] line(t.steps, s)).value is Some
}

/// The step after `s` goes on with the same value: it follows `s`, is of the same request, and its
/// key is the next one.
// verus-lint: allow(no-new-open-spec): the clause of groups_right
pub open spec fn goes_with(d: StepGraph, l: StepGraphLinks, t: LineageLog, s: StepId) -> bool {
    let (n, a, b) = (StepId(s.0 + 1), line(t.steps, s), line(t.steps, StepId(s.0 + 1)));
    &&& n.0 < d.steps.len() && parent(d, n, l.input_edge) == Some(s) && b.req == a.req
        && b.token is Some && !b.fed
    &&& token_id_in(b.token->0) == token_id_in(a.token->0) + 1
}

/// The step with line `ln` holds an input token of a value, computed together with the others, that
/// is not the first one.
// verus-lint: allow(no-new-open-spec): the clause of groups_right
pub open spec fn continues_input_value(vs: Seq<ValueLink>, ln: StepLine) -> bool {
    ln.token is Some && !ln.fed && !starts_whole(vs, token_id_in(ln.token->0))
}

/// Step `s` follows, on the input edge, the step numbered just before it.
// verus-lint: allow(no-new-open-spec): the clause of groups_right
pub open spec fn follows_previous_step(d: StepGraph, l: StepGraphLinks, s: StepId) -> bool {
    s.0 > 0 && parent(d, s, l.input_edge) == Some(StepId((s.0 - 1) as nat))
}

/// **V3 of every step**, and the groups' edge is the input edge.
#[verifier::opaque]
pub open spec fn groups_right(d: StepGraph, l: StepGraphLinks, t: LineageLog) -> bool {
    &&& d.group == l.input_edge
    &&& forall|i: int|
        0 <= i < d.steps.len() ==> (#[trigger] d.steps[i]).last == StepId(
            (i + group_steps_after(l.values, t.steps[i])) as nat,
        )
    &&& forall|s: StepId|
        s.0 < d.steps.len() && group_steps_after(l.values, #[trigger] line(t.steps, s)) > 0
            ==> goes_with(d, l, t, s)
    &&& forall|s: StepId|
        s.0 < d.steps.len() && continues_input_value(l.values, #[trigger] line(t.steps, s))
            ==> follows_previous_step(d, l, s)
}

/// V4: a fed input token that the host knows is a token of text.
#[verifier::opaque]
pub open spec fn fed_plain(l: StepGraphLinks, t: LineageLog) -> bool {
    forall|s: StepId|
        s.0 < t.steps.len() && (#[trigger] line(t.steps, s)).fed && line(t.steps, s).took is Some
            && line(t.steps, s).token is Some ==> !valued(
            l.values,
            token_id_in(line(t.steps, s).token->0),
        )
}

/// **The input tokens `tokens` of a request are whole values and tokens of text**: an input token
/// that is not its value's last one is followed by the next one of the value, and the last input
/// token is a token of text. If the graph has a kind of value, each input token is one token ID.
#[verifier::opaque]
pub open spec fn input_tokens_whole(vs: Seq<ValueLink>, tokens: Seq<TensorDataV>) -> bool {
    &&& vs.len() > 0 ==> forall|i: int| 0 <= i < tokens.len() ==> one_token_id(#[trigger] tokens[i])
    &&& forall|i: int|
        0 <= i < tokens.len() && input_tokens_computed_after(vs, token_id_in(#[trigger] tokens[i]))
            > 0 ==> i + 1 < tokens.len() && token_id_in(tokens[i + 1]) == token_id_in(tokens[i]) + 1
    &&& forall|i: int|
        0 < i < tokens.len() && !starts_whole(vs, token_id_in(#[trigger] tokens[i]))
            ==> token_id_in(tokens[i]) == token_id_in(tokens[i - 1]) + 1
    &&& tokens.len() > 0 ==> !valued(vs, token_id_in(tokens.last()))
}

/// The tokens that the keys stand for.
// verus-lint: allow(no-new-open-spec): one map over the rows
pub open spec fn tokens_of_keys(vs: Seq<ValueLink>, tokens: Seq<TensorDataV>) -> Seq<TensorDataV> {
    tokens.map_values(|x: TensorDataV| token_of_key(vs, x))
}

/// Each number in the input tokens names an auxiliary input of the request.
#[verifier::opaque]
pub open spec fn numbers_named(
    vs: Seq<ValueLink>,
    tokens: Seq<TensorDataV>,
    aux_inputs: Map<(nat, nat), TensorDataV>,
) -> bool {
    forall|i: int, k: int|
        0 <= i < tokens.len() && 0 <= k < vs.len() ==> (#[trigger] number_of(
            vs,
            token_id_in(tokens[i]),
            k,
        ) matches Some(n) ==> aux_inputs.contains_key((k as nat, n)))
}

/// V5 of a request that asks for `input`, with the input tokens `tokens`.
// verus-lint: allow(no-new-open-spec): three named facts of a request's rows, which admission shows
pub open spec fn input_tokens_keyed(
    vs: Seq<ValueLink>,
    input: ReqInput,
    tokens: Seq<TensorDataV>,
    aux_inputs: Map<(nat, nat), TensorDataV>,
) -> bool {
    input_tokens_mean_same(input_tokens(input), tokens_of_keys(vs, tokens)) && input_tokens_whole(
        vs,
        tokens,
    ) && numbers_named(vs, tokens, aux_inputs)
}

/// **V5 of every registered request.**
#[verifier::opaque]
pub open spec fn reqs_keyed(vs: Seq<ValueLink>, t: LineageLog) -> bool {
    forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) ==> input_tokens_keyed(
            vs,
            t.reqs[q].input,
            t.reqs[q].tokens,
            t.reqs[q].aux_inputs,
        )
}

/// The bytes `data` of kind and number `at` are those of every request that has that number.
#[verifier::opaque]
pub open spec fn named_alike(t: LineageLog, at: (nat, nat), data: TensorDataV) -> bool {
    forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) && t.reqs[q].aux_inputs.contains_key(at) ==> t.reqs[q].aux_inputs[at]
            == data
}

/// The auxiliary inputs of a new request agree with every step that holds a value.
#[verifier::opaque]
pub open spec fn held_alike(t: LineageLog, aux_inputs: Map<(nat, nat), TensorDataV>) -> bool {
    forall|s: StepId|
        s.0 < t.steps.len() ==> ((#[trigger] line(t.steps, s)).value matches Some(v)
            ==> aux_inputs.contains_key((v.kind, v.number)) ==> aux_inputs[(v.kind, v.number)]
            == v.data)
}

/// **V6 of every step.**
#[verifier::opaque]
pub open spec fn equal_numbers_equal_bytes(t: LineageLog) -> bool {
    forall|s: StepId|
        s.0 < t.steps.len() ==> ((#[trigger] line(t.steps, s)).value matches Some(v)
            ==> named_alike(t, (v.kind, v.number), v.data))
}

/// **What lineage keeps of the values**: V1 to V6.
#[verifier::opaque]
pub open spec fn values_right(d: StepGraph, l: StepGraphLinks, t: LineageLog) -> bool {
    values_linked(d, l, t) && groups_right(d, l, t) && fed_plain(l, t) && reqs_keyed(l.values, t)
        && equal_numbers_equal_bytes(t)
}

// ---------------------------------------------------------------- No kind of value
/// No step holds a value: so of a session without a kind.
#[verifier::opaque]
pub open spec fn no_value_held(t: LineageLog) -> bool {
    forall|s: StepId| s.0 < t.steps.len() ==> (#[trigger] line(t.steps, s)).value is None
}

/// **Without a kind of value** `values_right` says only that each step is computed alone, that no
/// step holds a value and that a request's input tokens are those of its input.
pub proof fn lemma_no_values(d: StepGraph, l: StepGraphLinks, t: LineageLog)
    requires
        l.values.len() == 0 && no_value_held(t) && t.steps.len() == d.steps.len(),
        d.group == l.input_edge && steps_lone(d),
        forall|q: ReqId| #[trigger]
            t.reqs.contains_key(q) ==> input_tokens_mean_same(
                input_tokens(t.reqs[q].input),
                t.reqs[q].tokens,
            ),
    ensures
        values_right(d, l, t),
{
    let vs = l.values;
    reveal(values_right);
    reveal(no_value_held);
    assert(values_linked(d, l, t)) by {
        reveal(values_linked);
    }
    assert forall|x: nat|
        input_tokens_computed_after(vs, x) == 0 && starts_whole(vs, x) && !valued(vs, x) by {
        lemma_no_kind(vs, x);
        lemma_plain_none(vs, x);
    }
    assert(groups_right(d, l, t)) by {
        reveal(groups_right);
        reveal(steps_lone);
    }
    assert(fed_plain(l, t)) by {
        reveal(fed_plain);
    }
    assert(equal_numbers_equal_bytes(t)) by {
        reveal(equal_numbers_equal_bytes);
    }
    assert(reqs_keyed(vs, t)) by {
        reveal(reqs_keyed);
        assert forall|q: ReqId| #[trigger] t.reqs.contains_key(q) implies input_tokens_keyed(
            vs,
            t.reqs[q].input,
            t.reqs[q].tokens,
            t.reqs[q].aux_inputs,
        ) by {
            lemma_input_tokens_plain(vs, t.reqs[q].input, t.reqs[q].tokens, t.reqs[q].aux_inputs);
        }
    }
}

/// Without a kind the keys of a request's input tokens are its input's input tokens.
pub proof fn lemma_input_tokens_plain(
    vs: Seq<ValueLink>,
    input: ReqInput,
    tokens: Seq<TensorDataV>,
    aux_inputs: Map<(nat, nat), TensorDataV>,
)
    requires
        vs.len() == 0,
        input_tokens_mean_same(input_tokens(input), tokens),
    ensures
        input_tokens_keyed(vs, input, tokens, aux_inputs),
        tokens_of_keys(vs, tokens) == tokens,
{
    assert forall|x: TensorDataV| #[trigger]
        token_of_key(vs, x) == x && input_tokens_computed_after(vs, token_id_in(x)) == 0
            && starts_whole(vs, token_id_in(x)) by {
        lemma_token_of_key_none(vs, x);
        lemma_no_kind(vs, token_id_in(x));
    }
    assert(tokens_of_keys(vs, tokens) =~= tokens);
    lemma_plain_none(vs, token_id_in(tokens.last()));
    reveal(input_tokens_whole);
    reveal(numbers_named);
}

/// Without a kind each step of the run is computed alone, and holds no value.
pub proof fn lemma_lone_values(d: StepGraph, l: StepGraphLinks, t: LineageLog)
    requires
        l.values.len() == 0,
        values_right(d, l, t) && t.steps.len() == d.steps.len(),
    ensures
        d.group == l.input_edge && steps_lone(d) && no_value_held(t),
        forall|q: ReqId| #[trigger]
            t.reqs.contains_key(q) ==> input_tokens_mean_same(
                input_tokens(t.reqs[q].input),
                t.reqs[q].tokens,
            ),
{
    let vs = l.values;
    reveal(values_right);
    assert(steps_lone(d)) by {
        reveal(groups_right);
        reveal(steps_lone);
        assert forall|i: int| 0 <= i < d.steps.len() implies (#[trigger] d.steps[i]).last == StepId(
            i as nat,
        ) by {
            if let Some(x) = t.steps[i].token {
                lemma_no_kind(vs, token_id_in(x));
            }
        }
    }
    assert(d.group == l.input_edge) by {
        reveal(groups_right);
    }
    assert(no_value_held(t)) by {
        reveal(no_value_held);
        reveal(values_linked);
        reveal(holds_alone);
    }
    reveal(reqs_keyed);
    assert forall|q: ReqId| #[trigger] t.reqs.contains_key(q) implies input_tokens_mean_same(
        input_tokens(t.reqs[q].input),
        t.reqs[q].tokens,
    ) by {
        let tokens = t.reqs[q].tokens;
        assert forall|x: TensorDataV| #[trigger] token_of_key(vs, x) == x by {
            lemma_token_of_key_none(vs, x);
        }
        assert(tokens_of_keys(vs, tokens) =~= tokens);
    }
}

// ---------------------------------------------------------------- Registering
/// **Registering a new request keeps `values_right`**, if its input tokens are keyed right and its
/// numbers name what every step with that number holds.
pub proof fn lemma_register_values(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    q: ReqId,
    rl: ReqLine,
)
    requires
        values_right(d, l, t),
        !t.reqs.contains_key(q),
        t.steps.len() == d.steps.len(),
        input_tokens_keyed(l.values, rl.input, rl.tokens, rl.aux_inputs) && held_alike(
            t,
            rl.aux_inputs,
        ),
    ensures
        values_right(
            d,
            l,
            register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered),
        ),
{
    let t2 = register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered);
    reveal(values_right);
    assert(values_linked(d, l, t2)) by {
        reveal(values_linked);
        reveal(holds_alone);
        assert forall|s: StepId, k: int|
            s.0 < d.steps.len() && 0 <= k < l.values.len() implies #[trigger] reads_right(
            d,
            l,
            t2,
            s,
            k,
        ) by {
            assert(reads_right(d, l, t, s, k));
        }
        assert forall|s: StepId| s.0 < d.steps.len() implies ((#[trigger] line(
            t2.steps,
            s,
        )).value matches Some(v) ==> holds_alone(d, l, t2, s, v)) by {
            assert(line(t2.steps, s) == line(t.steps, s));
        }
    }
    assert(groups_right(d, l, t2)) by {
        reveal(groups_right);
        assert forall|s: StepId|
            s.0 < d.steps.len() && group_steps_after(l.values, #[trigger] line(t2.steps, s))
                > 0 implies goes_with(d, l, t2, s) by {
            assert(line(t2.steps, s) == line(t.steps, s));
            assert(goes_with(d, l, t, s));
        }
        assert forall|s: StepId|
            s.0 < d.steps.len() && continues_input_value(
                l.values,
                #[trigger] line(t2.steps, s),
            ) implies follows_previous_step(d, l, s) by {
            assert(line(t2.steps, s) == line(t.steps, s));
        }
    }
    assert(fed_plain(l, t2)) by {
        reveal(fed_plain);
        assert forall|s: StepId| line(t2.steps, s) == #[trigger] line(t.steps, s) by {}
    }
    assert(reqs_keyed(l.values, t2)) by {
        reveal(reqs_keyed);
    }
    reveal(equal_numbers_equal_bytes);
    reveal(named_alike);
    reveal(held_alike);
    assert forall|s: StepId| s.0 < t2.steps.len() implies ((#[trigger] line(
        t2.steps,
        s,
    )).value matches Some(v) ==> named_alike(t2, (v.kind, v.number), v.data)) by {
        assert(line(t2.steps, s) == line(t.steps, s));
    }
}

// ---------------------------------------------------------------- What the claim takes
/// **What the values give of a step `s`**: the last step of its group, and on the edge of each kind
/// the step that holds the value of the number in its key, or none. A step that holds a value is
/// computed alone.
pub proof fn lemma_values_at(d: StepGraph, l: StepGraphLinks, t: LineageLog, s: StepId)
    requires
        values_right(d, l, t) && s.0 < d.steps.len() && t.steps.len() == d.steps.len(),
    ensures
        d.group == l.input_edge && d.steps[s.0 as int].last == StepId(
            s.0 + group_steps_after(l.values, line(t.steps, s)),
        ),
        forall|k: int| 0 <= k < l.values.len() ==> #[trigger] reads_right(d, l, t, s, k),
        line(t.steps, s).value matches Some(v) ==> holds_alone(d, l, t, s, v)
            && d.steps[s.0 as int].last == s,
{
    reveal(values_right);
    reveal(values_linked);
    reveal(groups_right);
    assert(d.steps[s.0 as int].last == StepId(
        (s.0 + group_steps_after(l.values, t.steps[s.0 as int])) as nat,
    ));
    if let Some(v) = line(t.steps, s).value {
        assert(holds_alone(d, l, t, s, v));
        reveal(holds_alone);
    }
}

/// **A step reads no value of kind `k` if it holds no input token that a client sent, or if it is
/// the last input step of its request**: the last input token of a request is a token of text.
pub proof fn lemma_reads_no_kind(d: StepGraph, l: StepGraphLinks, t: LineageLog, s: StepId, k: int)
    requires
        values_right(d, l, t) && requests_ok(t, d, l.input_edge),
        s.0 < d.steps.len() && 0 <= k < l.values.len(),
        ({
            let ln = line(t.steps, s);
            ln.token is Some && !ln.fed ==> (ln.req matches Some(q) && t.reqs.contains_key(q)
                && t.reqs[q].last == Some(s))
        }),
    ensures
        parent(d, s, l.values[k].edge) is None,
{
    let ln = line(t.steps, s);
    assert(t.steps.len() == d.steps.len()) by {
        reveal(requests_ok);
    }
    lemma_values_at(d, l, t, s);
    assert(reads_right(d, l, t, s, k));
    if ln.token is Some && !ln.fed {
        let q = ln.req->0;
        let (c, tokens) = (edge_chain(d, l.input_edge, s), t.reqs[q].tokens);
        assert(held(t.steps, c, tokens)) by {
            reveal(requests_ok);
            assert(req_ok(t, q) && line_ok(t.steps, d, l.input_edge, s));
        }
        lemma_chain_rises(d, l.input_edge, s);
        assert(line(t.steps, c[c.len() - 1]).token == Some(tokens[c.len() - 1]));
        assert(tokens.last() == ln.token->0);
        assert(input_tokens_keyed(l.values, t.reqs[q].input, tokens, t.reqs[q].aux_inputs)) by {
            reveal(values_right);
            reveal(reqs_keyed);
        }
        reveal(input_tokens_whole);
        lemma_text_no_number(l.values, token_id_in(ln.token->0), k);
    }
}

} // verus!
