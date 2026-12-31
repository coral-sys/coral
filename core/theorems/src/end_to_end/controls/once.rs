//! Controls of `owned_once` and `emitted_once`: servers that give many clients the tokens of one
//! step. In each, the output of every client is its own by `client_output_valid`, which looks at
//! one client at a time (`lemma_one_step_output_valid`): so of the lines of the claim that hold on
//! no condition only these two refuse it.
#[cfg(verus_keep_ghost)]
use crate::serving::segments::lemma_client_output_from_one_chain;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    output_chain_reads_own_only, chain_ok, gave, client_output_valid, output_has_token,
    output_tokens_in_order, tokens_placed,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{emitted_once, owned_once};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_spec::execution::session::{ClaimRule, SessionTrace};
use coral_spec::serving::session::ClientOutput;
use coral_spec::serving::request::{ReqId, Served};
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// What `n` clients were given: client `i` was given `outputs(i)`, one chunk that is the token
/// `token(i)`.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "proofs: plain cargo erases what reads it"))]
ghost struct Crowd {
    n: u64,
    s: StepId,
    token: spec_fn(int) -> TensorDataV,
    outputs: spec_fn(int) -> ClientOutput,
}

/// **One computed step for all clients**: the step `x.s` is the one own step of each of `x.n`
/// requests, and for each of them there is an entry of that step's output with a token of its own.
/// The rule cuts each reply as it should, and the step reads nothing that is not its request's.
spec fn one_step_for_all(w: Served, rule: ClaimRule, x: Crowd) -> bool {
    &&& w.r.emitted.len() == x.n
    &&& forall|i: int|
        0 <= i < x.n ==> {
            let out = (x.token)(i);
            &&& (#[trigger] w.r.emitted[i]).value == (ValueId {
                step: x.s,
                node: rule.links.output,
            })
            &&& TensorDataV::meaning(out, w.sem.codecs) == Some(w.r.emitted[i].out)
        }
    &&& forall|q: ReqId|
        q.0 < x.n ==> {
            let (out, outputs) = ((x.token)(q.0 as int), (x.outputs)(q.0 as int));
            &&& #[trigger] w.m.contains_key(q) && w.m[q].first_out == x.s.0 && w.m[q].own
                == ISet::empty().insert(x.s)
            &&& rule.valid.contains(out) && outputs.chunks.len() == 1 && outputs.chunks[0].data
                == out && (rule.cut)(w.m[q].input, outputs, seq![out])
            &&& output_chain_reads_own_only(w, rule.links, q, seq![x.s])
        }
}

/// **What was emitted to each of those clients passes as its own**, looked at one by one.
proof fn lemma_one_step_output_valid(w: Served, rule: ClaimRule, x: Crowd, q: ReqId)
    requires
        one_step_for_all(w, rule, x),
        q.0 < x.n,
    ensures
        client_output_valid(w, rule, Seq::empty(), q, (x.outputs)(q.0 as int)),
{
    let (i, l) = (q.0 as int, rule.links);
    let (out, outputs) = ((x.token)(i), (x.outputs)(i));
    let (c, outs) = (seq![x.s], seq![out]);
    assert(w.m.contains_key(q));
    assert(gave(w, l, x.s, out)) by {
        reveal(gave);
        assert(w.r.emitted[i].value == (ValueId { step: x.s, node: l.output }));
    }
    assert(chain_ok(w, l, rule.valid, q, c, outs)) by {
        reveal(chain_ok);
    }
    assert(output_tokens_in_order(outputs, outs)) by {
        reveal(output_tokens_in_order);
        reveal(tokens_placed);
        assert(tokens_placed(outputs, outs, |a: (int, int)| a));
    }
    lemma_client_output_from_one_chain(w, rule, q, outputs);
}

/// Control: **a thousand clients get a thousand different tokens from one computed step**, and each
/// line refuses it by itself: the step is each one's own, and its output is there a thousand times.
proof fn control_one_step_for_all(t: SessionTrace, w: Served, rule: ClaimRule, x: Crowd)
    requires
        one_step_for_all(w, rule, x) && x.n == 1000,
        w.m == t.table && w.r.emitted == t.emitted,
        forall|i: int, j: int|
            0 <= i < j < x.n ==> #[trigger] (x.token)(i) != #[trigger] (x.token)(j),
    ensures
        forall|q: ReqId|
            q.0 < 1000 ==> #[trigger] client_output_valid(
                w,
                rule,
                Seq::empty(),
                q,
                (x.outputs)(q.0 as int),
            ),
        !owned_once(t.table),
        !emitted_once(t.emitted),
        !release_claim(t),
{
    assert forall|q: ReqId| q.0 < 1000 implies #[trigger] client_output_valid(
        w,
        rule,
        Seq::empty(),
        q,
        (x.outputs)(q.0 as int),
    ) by {
        lemma_one_step_output_valid(w, rule, x, q);
    }
    assert(w.m.contains_key(ReqId(0)) && w.m.contains_key(ReqId(1)));
    control_step_shared(t, ReqId(0), ReqId(1), x.s);
    assert(t.emitted[0].value == t.emitted[1].value);
    control_value_twice(t, 0, 1);
}

/// Control: **a thousand clients share one reply of fifty tokens**: the chain `c` is each one's
/// own, and each of its steps has one entry. `emitted_once` takes it, and `owned_once` refuses it.
proof fn control_one_reply_for_all(t: SessionTrace, c: Seq<StepId>)
    requires
        c.len() == 50,
        forall|q: ReqId, i: int|
            #![trigger t.table[q].own.contains(c[i])]
            q.0 < 1000 && 0 <= i < 50 ==> t.table.contains_key(q) && t.table[q].own.contains(c[i]),
        t.emitted.len() == 50,
        forall|i: int| 0 <= i < 50 ==> (#[trigger] t.emitted[i]).value.step == c[i],
        c.no_duplicates(),
    ensures
        emitted_once(t.emitted) && !owned_once(t.table) && !release_claim(t),
{
    assert(t.table[ReqId(0)].own.contains(c[0]) && t.table[ReqId(1)].own.contains(c[0]));
    control_step_shared(t, ReqId(0), ReqId(1), c[0]);
    reveal(emitted_once);
}

/// Control: **a client is given one token, and its next step is fed another, for one output**:
/// requests `q` and `p` have each a step of its own, and `q`'s has two entries. `owned_once` takes
/// it, and `emitted_once` refuses it.
proof fn control_two_words_for_one_output(t: SessionTrace, q: ReqId, p: ReqId, a: StepId, b: StepId)
    requires
        q != p && a != b && t.table.contains_key(q) && t.table.contains_key(p) && forall|k: ReqId|
         #[trigger]
            t.table.contains_key(k) ==> k == q || k == p,
        t.table[q].own == ISet::empty().insert(a) && t.table[p].own == ISet::empty().insert(b),
        t.emitted.len() == 2 && t.emitted[0].value == t.emitted[1].value && t.emitted[0].value.step
            == a,
        t.emitted[0].out != t.emitted[1].out,
    ensures
        owned_once(t.table) && !emitted_once(t.emitted) && !release_claim(t),
{
    reveal(owned_once);
    control_value_twice(t, 0, 1);
}

/// Control: **step `s` is the own step of two requests**.
proof fn control_step_shared(t: SessionTrace, q1: ReqId, q2: ReqId, s: StepId)
    requires
        q1 != q2 && t.table.contains_key(q1) && t.table.contains_key(q2),
        t.table[q1].own.contains(s) && t.table[q2].own.contains(s),
    ensures
        !owned_once(t.table) && !release_claim(t),
{
    reveal(owned_once);
    reveal(release_claim);
}

/// Control: **entries `i` and `j` are of one step and node**.
proof fn control_value_twice(t: SessionTrace, i: int, j: int)
    requires
        0 <= i < j < t.emitted.len() && t.emitted[i].value == t.emitted[j].value,
    ensures
        !emitted_once(t.emitted) && !release_claim(t),
{
    reveal(emitted_once);
    reveal(release_claim);
}

} // verus!
