//! **What was delivered to each client, as rows of the input** (`said_ok`): the outputs that its
//! request kept, one row each, in order. A request that is preempted continues in a later run,
//! which takes these rows in after its prompt.
//!
//! With them is stored the last step that the request kept, from which it continues. They are
//! stored where the commit is at hand, the very one that enters the history. If an output is not
//! one token of the input's form, the entry is dropped, and such a request cannot be preempted.
use coral_collections::by_number::NumberMap;
use coral_collections::short::ShortBytes;
use coral_runtime_session_tables::lineage::{StepInputForm, StepSchema};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{input_token_at, input_tokens_of, lemma_input_tokens_push};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_runtime_plugin::plugin::step_rule::{Commit, Deliveries, Delivered};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{lemma_none_kept, outputs_kept, steps_kept};
use coral_runtime_plugin::plugin::tensor::TensorRef;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::tensors;
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
use coral_spec::model::value::TensorCodec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;
use vstd::prelude::*;

use super::super::admission::encode_prompt_input_tokens;

verus! {

/// The tokens delivered to a client.
pub struct DeliveredTokens {
    /// One row of the input for each output that its request kept.
    pub input_tokens: Vec<u8>,
    /// The step that gave the last of them.
    pub step: usize,
}

/// **The bytes `b` are the outputs `outs` as input tokens of the schema `g`**: one input token per
/// output, in order, each with the meaning of its output.
// verus-lint: allow(no-new-open-spec): opaque: whoever gives a later run its rows reveals it
// verus-lint: allow(bytes): rows of the input as the host feeds them
#[verifier::opaque]
pub open spec fn input_tokens_mean(
    g: StepSchema,
    b: Seq<u8>,
    outs: Seq<TensorDataV>,
    cx: CodecEnv,
) -> bool {
    &&& b.len() == outs.len() * g.input_form.width && input_tokens_of(g, b).len() == outs.len()
    &&& forall|i: int|
        0 <= i < outs.len() ==> (#[trigger] input_tokens_of(g, b)[i]).meaning(cx)
            == outs[i].meaning(cx)
}

/// **`x` is all that request `q` kept**: its outputs as rows, one for each of its steps, and the
/// last of those steps.
// verus-lint: allow(no-new-open-spec): what a session is told of the entry of a client
pub open spec fn all_said<S>(
    x: DeliveredTokens,
    h: Deliveries<S>,
    q: ReqId,
    g: StepSchema,
    cx: CodecEnv,
) -> bool {
    &&& input_tokens_mean(g, x.input_tokens@, outputs_kept(h, q), cx)
    &&& steps_kept(h, q).len() == outputs_kept(h, q).len() > 0 && steps_kept(h, q).last() == StepId(
        x.step as nat,
    )
}

/// Every entry is all that its request kept.
#[verifier::opaque]
pub(crate) open spec fn said_ok<S>(
    said: Map<u64, DeliveredTokens>,
    h: Deliveries<S>,
    g: StepSchema,
    cx: CodecEnv,
) -> bool {
    forall|k: u64| #[trigger] said.contains_key(k) ==> all_said(said[k], h, ReqId(k), g, cx)
}

/// `said_ok` holds of an empty table.
pub(crate) proof fn lemma_said_none<S>(h: Deliveries<S>, g: StepSchema, cx: CodecEnv)
    ensures
        said_ok(Map::<u64, DeliveredTokens>::empty(), h, g, cx),
{
    reveal(said_ok);
}

/// Removing the entry of one request keeps `said_ok`.
pub(crate) proof fn lemma_said_less<S>(
    said: Map<u64, DeliveredTokens>,
    h: Deliveries<S>,
    g: StepSchema,
    cx: CodecEnv,
    q: u64,
)
    requires
        said_ok(said, h, g, cx),
    ensures
        said_ok(said.remove(q), h, g, cx),
{
    reveal(said_ok);
}

/// No rows stand for no outputs.
proof fn lemma_rows_none(g: StepSchema, cx: CodecEnv)
    requires
        g.input_form.width > 0,
    ensures
        input_tokens_mean(g, Seq::empty(), Seq::empty(), cx),
{
    reveal(input_tokens_mean);
    vstd::arithmetic::mul::lemma_mul_basics(g.input_form.width as int);
    vstd::arithmetic::div_mod::lemma_div_basics(g.input_form.width as int);
}

/// Appending one input token stands for appending one output.
proof fn lemma_input_tokens_more(
    g: StepSchema,
    b: Seq<u8>,
    outs: Seq<TensorDataV>,
    input_token: Seq<u8>,
    out: TensorDataV,
    cx: CodecEnv,
)
    requires
        input_tokens_mean(g, b, outs, cx) && g.input_form.width > 0 && input_token.len()
            == g.input_form.width,
        (TensorDataV {
            codec: g.input_form.codec,
            shape: nats(g.input_form.shape@),
            bytes: input_token,
        }).meaning(cx) == out.meaning(cx),
    ensures
        input_tokens_mean(g, b + input_token, outs.push(out), cx),
{
    reveal(input_tokens_mean);
    let (w, n, c) = (g.input_form.width as int, outs.len() as int, b + input_token);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, n, 1);
    vstd::arithmetic::mul::lemma_mul_basics(w);
    lemma_input_tokens_push(g, c, n);
    assert(c.subrange(0, (n + 1) * w) =~= c && c.subrange(0, n * w) =~= b && c.subrange(
        n * w,
        n * w + w,
    ) =~= input_token);
    assert(input_tokens_of(g, c) == input_tokens_of(g, b).push(input_token_at(g, c, n)));
    assert forall|i: int| 0 <= i < n + 1 implies (#[trigger] input_tokens_of(g, c)[i]).meaning(cx)
        == outs.push(out)[i].meaning(cx) by {
        if i < n {
            assert(input_tokens_of(g, c)[i] == input_tokens_of(g, b)[i]);
        }
    }
}

/// A new entry `s` adds its outputs to what `s.req` kept, and changes nothing for other requests.
proof fn lemma_kept_more<S>(h: Deliveries<S>, s: Delivered<S>, q: ReqId)
    ensures
        outputs_kept(h.push(s), q) == if s.req == q {
            outputs_kept(h, q) + s.commit.outs
        } else {
            outputs_kept(h, q)
        },
        steps_kept(h.push(s), q) == if s.req == q {
            steps_kept(h, q) + s.commit.steps
        } else {
            steps_kept(h, q)
        },
{
    assert(h.push(s).drop_last() =~= h);
}

/// **The output `out` as one row of the input**, if it is one token and the input's rows are
/// tokens. `None`: it is not, or the form cannot hold it.
fn one_row(form: &StepInputForm, out: &TensorRef<'_>, Ghost(cx): Ghost<CodecEnv>) -> (r: Option<
    ShortBytes,
>)
    ensures
        r matches Some(b) ==> form.width > 0 && b@.len() == form.width && (TensorDataV {
            codec: form.codec,
            shape: nats(form.shape@),
            bytes: b@,
        }).meaning(cx) == out@.meaning(cx),
{
    if form.width == 0 || !form.shape.is_empty() || out.shape.len() != 1 || out.shape[0] != 1 {
        return None;
    }
    match (&form.codec, &out.codec) {
        (TensorCodec::Int(_), TensorCodec::Int(_)) => {},
        _ => return None,
    }
    let t = TensorRef { codec: out.codec, shape: out.shape, bytes: out.bytes };
    let Ok(b) = encode_prompt_input_tokens(form, t) else { return None };
    if b.len() != form.width {
        return None;
    }
    proof {
        let (v, r) = (
            TensorDataV { codec: form.codec, shape: out@.shape, bytes: b@ },
            TensorDataV { codec: form.codec, shape: nats(form.shape@), bytes: b@ },
        );
        assert(t@ == out@);
        assert(out@.shape =~= seq![1nat] && nats(form.shape@) =~= Seq::<nat>::empty());
        assert(seq![1nat].drop_last() =~= Seq::<nat>::empty());
        assert(numel(Seq::<nat>::empty()) == 1);
        assert(numel(seq![1nat]) == numel(seq![1nat].drop_last()) * 1);
        assert(v.count() == 1 && r.count() == 1);
        assert(v.cell(0) == r.cell(0));
        assert(v.words() =~= r.words());
        assert(v.words() == out@.words());
        assert(r.meaning(cx)->0 =~= out@.meaning(cx)->0);
    }
    Some(b)
}

/// What a delivery means for the tokens kept for a request.
#[derive(Clone, Copy)]
pub(super) enum Goes {
    /// The request is over, or its rule allows no later run: the tokens kept for it are dropped.
    DropTokens,
    /// The request continues, and this is the first delivery that it kept.
    First,
    /// The request continues, and has earlier tokens.
    AppendTokens,
}

impl Goes {
    /// `on`: the request continues, under a rule that allows it to run again. `first`: this is the
    /// first delivery that it kept.
    pub(super) fn of(on: bool, first: bool) -> (g: Goes)
        ensures
            g is First ==> first,
    {
        match (on, first) {
            (false, _) => Goes::DropTokens,
            (true, true) => Goes::First,
            (true, false) => Goes::AppendTokens,
        }
    }
}

/// **Adds the outputs `x` of the entry `s` to what was delivered to the client of request `q`.**
/// `s` is appended to the history `h`. `step`: the last step that the entry kept, if it kept one.
pub(super) fn tell<S>(
    said: &mut NumberMap<DeliveredTokens>,
    q: u64,
    goes: Goes,
    step: Option<usize>,
    form: &StepInputForm,
    x: &Commit<'_>,
    Ghost(z): Ghost<(Deliveries<S>, Delivered<S>, StepSchema, CodecEnv)>,
)
    requires
        said_ok(old(said)@, z.0, z.2, z.3) && *form == z.2.input_form && z.1.req == ReqId(q)
            && z.1.commit == x@,
        z.1.commit.steps.len() == z.1.commit.outs.len() && (goes is First ==> step is Some),
        match step {
            Some(n) => z.1.commit.steps.len() > 0 && z.1.commit.steps.last() == StepId(n as nat),
            None => z.1.commit.steps.len() == 0,
        },
        goes is First ==> forall|i: int| 0 <= i < z.0.len() ==> (#[trigger] z.0[i]).req != ReqId(q),
    ensures
        said_ok(final(said)@, z.0.push(z.1), z.2, z.3),
{
    let ghost (h, s, g, cx) = z;
    let ghost before = said@;
    let was = said.remove(&q);
    proof {
        assert(said@ =~= before.remove(q));
        assert(said_ok(said@, h.push(s), g, cx)) by {
            reveal(said_ok);
            assert forall|k: u64| #[trigger] said@.contains_key(k) implies all_said(
                said@[k],
                h.push(s),
                ReqId(k),
                g,
                cx,
            ) by {
                assert(before.contains_key(k));
                lemma_kept_more(h, s, ReqId(k));
            }
        }
    }
    if form.width == 0 {
        return;
    }
    let (mut all, at): (Vec<u8>, usize) = match (goes, was) {
        (Goes::First, _) => {
            proof {
                lemma_none_kept(h, ReqId(q));
                lemma_rows_none(g, cx);
            }
            (Vec::new(), 0)
        },
        (Goes::AppendTokens, Some(v)) => (v.input_tokens, v.step),
        _ => return,
    };
    let at = match step {
        Some(n) => n,
        None => at,
    };
    let outs = x.outputs();
    let ghost kept = outputs_kept(h, ReqId(q));
    proof {
        reveal(said_ok);
        assert(input_tokens_mean(g, all@, kept, cx));
        assert(kept + tensors(outs@).take(0) =~= kept);
    }
    let mut i: usize = 0;
    while i < outs.len()
        invariant
            i <= outs@.len() && *form == g.input_form && form.width > 0,
            z == (h, s, g, cx) && said_ok(said@, h.push(s), g, cx),
            input_tokens_mean(g, all@, kept + tensors(outs@).take(i as int), cx),
        decreases outs@.len() - i,
    {
        let Some(input_token) = one_row(form, &outs[i], Ghost(cx)) else { return };
        proof {
            lemma_input_tokens_more(
                g,
                all@,
                kept + tensors(outs@).take(i as int),
                input_token@,
                outs@[i as int]@,
                cx,
            );
            assert((kept + tensors(outs@).take(i as int)).push(outs@[i as int]@) =~= kept + tensors(
                outs@,
            ).take(i + 1));
        }
        let ghost before = all@;
        all.extend_from_slice(input_token.as_slice());
        assert(all@ =~= before + input_token@);
        i += 1;
    }
    let ghost others = said@;
    said.insert(q, DeliveredTokens { input_tokens: all, step: at });
    proof {
        lemma_kept_more(h, s, ReqId(q));
        assert(tensors(outs@).take(i as int) =~= x@.outs);
        assert(steps_kept(h.push(s), ReqId(q)).last() == StepId(at as nat)) by {
            if step is None {
                assert(steps_kept(h, ReqId(q)) + s.commit.steps =~= steps_kept(h, ReqId(q)));
            }
        }
        assert(said_ok(said@, h.push(s), g, cx)) by {
            reveal(said_ok);
            assert forall|k: u64| #[trigger] said@.contains_key(k) implies all_said(
                said@[k],
                h.push(s),
                ReqId(k),
                g,
                cx,
            ) by {
                if k != q {
                    assert(others.contains_key(k));
                }
            }
        }
    }
}

} // verus!
