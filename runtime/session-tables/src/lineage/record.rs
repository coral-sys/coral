//! The session's request record ([`LineageLog`]) tied to its live steps: each live step's line
//! names its request, whether the engine fed its input token, and the input tokens that its chain
//! took in, read from its bytes in the form that the schema gives.
use super::requests::{PushedStep, LineageLog};
use super::{Lineage, StepSchema};
use coral_spec::model::graph::{EdgeId, StepGraph};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use super::requests::*;
#[cfg(verus_keep_ghost)]
use super::delivered_places::{lemma_owes_as_request_says_kept, owes_as_request_says};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqInput, input_tokens};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;

verus! {

/// Input token `i` of the bytes `b`, in the session's step input form.
// verus-lint: allow(no-new-open-spec): the record reads a row of bytes in the session's form with it
pub open spec fn input_token_at(g: StepSchema, b: Seq<u8>, i: int) -> TensorDataV {
    let w = g.input_form.width as int;
    TensorDataV {
        codec: g.input_form.codec,
        shape: nats(g.input_form.shape@),
        bytes: b.subrange(i * w, i * w + w),
    }
}

/// The whole input tokens of the bytes `b`, in the session's step input form.
// verus-lint: allow(no-new-open-spec): the record reads whole rows of bytes in the session's form with it
pub open spec fn input_tokens_of(g: StepSchema, b: Seq<u8>) -> Seq<TensorDataV> {
    Seq::new(
        ((b.len() as int) / (g.input_form.width as int)) as nat,
        |i: int| input_token_at(g, b, i),
    )
}

/// The first `n + 1` input tokens of the bytes `b` are the first `n`, then input token `n`.
pub proof fn lemma_input_tokens_push(g: StepSchema, b: Seq<u8>, n: int)
    requires
        g.input_form.width > 0,
        0 <= n,
        (n + 1) * g.input_form.width <= b.len(),
    ensures
        input_tokens_of(g, b.subrange(0, (n + 1) * g.input_form.width)) == input_tokens_of(
            g,
            b.subrange(0, n * g.input_form.width),
        ).push(input_token_at(g, b, n)),
        input_tokens_of(g, b.subrange(0, (n + 1) * g.input_form.width)).len() == n + 1,
{
    let w = g.input_form.width as int;
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, n, 1);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(n + 1, w);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(n, w);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n + 1, w);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n, w);
    let a = b.subrange(0, (n + 1) * w);
    let c = b.subrange(0, n * w);
    let ra = input_tokens_of(g, a);
    let rc = input_tokens_of(g, c).push(input_token_at(g, b, n));
    assert forall|i: int| 0 <= i < n + 1 implies ra[i] == rc[i] by {
        vstd::arithmetic::mul::lemma_mul_inequality(i, n, w);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, i, 1);
        vstd::arithmetic::mul::lemma_mul_is_commutative(i, w);
        vstd::arithmetic::mul::lemma_mul_is_commutative(i + 1, w);
        if i < n {
            vstd::arithmetic::mul::lemma_mul_inequality(i + 1, n, w);
            assert(a.subrange(i * w, i * w + w) =~= b.subrange(i * w, i * w + w));
            assert(c.subrange(i * w, i * w + w) =~= b.subrange(i * w, i * w + w));
        } else {
            assert(a.subrange(i * w, i * w + w) =~= b.subrange(i * w, i * w + w));
        }
    }
    assert(ra =~= rc);
}

/// If the bytes `a` are whole input tokens, the input tokens of `a` followed by `c` are those of
/// `a`, then those of `c`.
pub proof fn lemma_input_tokens_concat(g: StepSchema, a: Seq<u8>, c: Seq<u8>)
    requires
        g.input_form.width > 0,
        (a.len() as int) % (g.input_form.width as int) == 0,
    ensures
        input_tokens_of(g, a + c) == input_tokens_of(g, a) + input_tokens_of(g, c),
{
    let w = g.input_form.width as int;
    let k = (a.len() as int) / w;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a.len() as int, w);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k, w);
    vstd::arithmetic::div_mod::lemma_hoist_over_denominator(c.len() as int, k, w as nat);
    let x = input_tokens_of(g, a + c);
    let y = input_tokens_of(g, a) + input_tokens_of(g, c);
    assert(x.len() == y.len());
    assert forall|i: int| 0 <= i < x.len() implies x[i] == y[i] by {
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, i, 1);
        vstd::arithmetic::mul::lemma_mul_is_commutative(i, w);
        if i < k {
            vstd::arithmetic::mul::lemma_mul_inequality(i + 1, k, w);
            vstd::arithmetic::mul::lemma_mul_is_commutative(k, w);
            assert((a + c).subrange(i * w, i * w + w) =~= a.subrange(i * w, i * w + w));
        } else {
            let j = i - k;
            vstd::arithmetic::mul::lemma_mul_is_distributive_sub(w, i, k);
            vstd::arithmetic::mul::lemma_mul_is_commutative(k, w);
            vstd::arithmetic::mul::lemma_mul_is_commutative(j, w);
            assert(i * w == a.len() + j * w);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(c.len() as int, w);
            vstd::arithmetic::mul::lemma_mul_inequality(j + 1, (c.len() as int) / w, w);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, j, 1);
            vstd::arithmetic::mul::lemma_mul_is_commutative((c.len() as int) / w, w);
            assert(j * w + w <= c.len());
            assert((a + c).subrange(i * w, i * w + w) =~= c.subrange(j * w, j * w + w));
        }
    }
    assert(x =~= y);
}

/// If `a` and `b` are the bytes of whole input tokens and those of `a` are the first ones of `b`,
/// then `a` is the first bytes of `b`.
pub(super) proof fn lemma_front_input_tokens(g: StepSchema, a: Seq<u8>, b: Seq<u8>)
    requires
        g.input_form.width > 0,
        (a.len() as int) % (g.input_form.width as int) == 0 && (b.len() as int) % (
        g.input_form.width as int) == 0,
        input_tokens_of(g, a).len() <= input_tokens_of(g, b).len(),
        forall|i: int|
            0 <= i < input_tokens_of(g, a).len() ==> input_token_at(g, a, i)
                == #[trigger] input_token_at(g, b, i),
    ensures
        a.len() == input_tokens_of(g, a).len() * g.input_form.width && b.len() == input_tokens_of(
            g,
            b,
        ).len() * g.input_form.width,
        a.len() <= b.len() && a == b.subrange(0, a.len() as int),
{
    let w = g.input_form.width as int;
    let (m, n) = ((a.len() as int) / w, (b.len() as int) / w);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a.len() as int, w);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b.len() as int, w);
    vstd::arithmetic::mul::lemma_mul_is_commutative(m, w);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n, w);
    vstd::arithmetic::mul::lemma_mul_inequality(m, n, w);
    assert forall|x: int| 0 <= x < a.len() implies a[x] == b[x] by {
        let (i, j) = (x / w, x % w);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x, w);
        vstd::arithmetic::mul::lemma_mul_is_commutative(i, w);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(x, w);
        vstd::arithmetic::div_mod::lemma_multiply_divide_lt(x, w, m);
        vstd::arithmetic::mul::lemma_mul_inequality(i + 1, m, w);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, i, 1);
        assert(input_token_at(g, a, i) == input_token_at(g, b, i));
        assert(input_token_at(g, a, i).bytes[j] == a[x] && input_token_at(g, b, i).bytes[j]
            == b[x]);
    }
    assert(a =~= b.subrange(0, a.len() as int));
}

/// The first `n` input tokens of the bytes `b`, in the session's step input form.
// verus-lint: allow(no-new-open-spec): the first rows of bytes, for the record's proofs
pub open spec fn first_input_tokens(g: StepSchema, b: Seq<u8>, n: nat) -> Seq<TensorDataV> {
    Seq::new(n, |i: int| input_token_at(g, b, i))
}

/// The bytes of the first `n` input tokens of `b` hold exactly these `n` input tokens.
pub proof fn lemma_prefix_input_tokens(g: StepSchema, b: Seq<u8>, n: nat)
    requires
        g.input_form.width > 0,
        n * g.input_form.width <= b.len(),
    ensures
        input_tokens_of(g, b.subrange(0, n * g.input_form.width)) == first_input_tokens(g, b, n),
    decreases n,
{
    if n > 0 {
        let w = g.input_form.width as int;
        vstd::arithmetic::mul::lemma_mul_inequality((n - 1) as int, n as int, w);
        lemma_prefix_input_tokens(g, b, (n - 1) as nat);
        lemma_input_tokens_push(g, b, n - 1);
        assert(first_input_tokens(g, b, n) =~= first_input_tokens(g, b, (n - 1) as nat).push(
            input_token_at(g, b, n - 1),
        ));
    } else {
        assert(b.subrange(0, 0) =~= Seq::<u8>::empty());
        assert(input_tokens_of(g, b.subrange(0, 0)) =~= first_input_tokens(g, b, 0));
    }
}

/// The first `n` input tokens of the bytes `b`. Closed, so that a proof over token counts carries
/// no byte ranges.
pub closed spec fn first_input_tokens_closed(g: StepSchema, b: Seq<u8>, n: int) -> Seq<
    TensorDataV,
> {
    input_tokens_of(g, b.subrange(0, bytes_of(n, g.input_form.width as int)))
}

/// The bytes of `n` input tokens of `w` bytes. Closed, so that a proof over token counts carries no
/// products.
pub closed spec fn bytes_of(n: int, w: int) -> int {
    n * w
}

/// More input tokens are more bytes, and at least one input token is at least one byte.
pub proof fn lemma_bytes_mono(a: int, b: int, w: int)
    requires
        0 <= a <= b,
        w > 0,
    ensures
        0 <= bytes_of(a, w) <= bytes_of(b, w),
        a > 0 ==> bytes_of(a, w) > 0,
        bytes_of(0, w) == 0,
{
    vstd::arithmetic::mul::lemma_mul_inequality(a, b, w);
    vstd::arithmetic::mul::lemma_mul_inequality(0, a, w);
    if a > 0 {
        vstd::arithmetic::mul::lemma_mul_inequality(1, a, w);
    }
}

/// [`first_input_tokens_closed`] is the input tokens in the bytes of the first `n` input tokens.
proof fn lemma_first_input_tokens_closed_is(g: StepSchema, b: Seq<u8>, n: int)
    ensures
        first_input_tokens_closed(g, b, n) == input_tokens_of(
            g,
            b.subrange(0, bytes_of(n, g.input_form.width as int)),
        ),
{
}

/// The first `n + 1` input tokens are the first `n`, then input token `n`; and there are `n + 1` of
/// them.
pub proof fn lemma_first_input_tokens_closed_push(g: StepSchema, b: Seq<u8>, n: int)
    requires
        g.input_form.width > 0,
        0 <= n,
        bytes_of(n + 1, g.input_form.width as int) <= b.len(),
    ensures
        first_input_tokens_closed(g, b, n + 1) == first_input_tokens_closed(g, b, n).push(
            input_token_at(g, b, n),
        ),
        first_input_tokens_closed(g, b, n + 1).len() == n + 1,
{
    lemma_input_tokens_push(g, b, n);
}

/// New step `j` of an input link takes in input token `lo + j`, which is below `hi`.
pub proof fn lemma_input_count(g: StepSchema, l: StepsToLink, j: int)
    requires
        l.take is Input,
        l.take->Input_lo < l.take->Input_hi,
        0 <= j < new_steps(g, l),
    ensures
        j < l.take->Input_hi - l.take->Input_lo,
{
}

/// What a link pushes onto the record, as the per-step lemmas read it: the record and the step
/// graph before, the step graph after, the input edge, each new step's line, and the schema.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct Push {
    pub t: LineageLog,
    pub d: StepGraph,
    pub step_graph_after: StepGraph,
    pub e: EdgeId,
    pub news: Seq<PushedStep>,
    pub g: StepSchema,
}

/// [`news_ok`] for new step `j` of an input link, over plain values: its chain took in the input's
/// first `lo + j + 1` tokens; its parent on the input edge is the step before it inside the link,
/// or `input_parent_index` (the link's parent there) whose line took in the first `lo` tokens, or
/// none at `lo == 0`.
pub proof fn lemma_input_news(
    c: Push,
    j: int,
    input: Seq<u8>,
    lo: int,
    inside: bool,
    ip: Option<StepId>,
)
    requires
        c.g.input_form.width > 0,
        0 <= lo,
        0 <= j < c.news.len(),
        bytes_of(lo + j + 1, c.g.input_form.width as int) <= input.len(),
        c.news[j].took == Some(first_input_tokens_closed(c.g, input, lo + j + 1)),
        c.news[j].token == Some(input_token_at(c.g, input, lo + j)),
        inside ==> j > 0 && c.news[j - 1].took == Some(
            first_input_tokens_closed(c.g, input, lo + j),
        ) && parent(c.step_graph_after, StepId((c.d.steps.len() + j) as nat), c.e) == Some(
            StepId((c.d.steps.len() + j - 1) as nat),
        ),
        !inside ==> j == 0 && parent(c.step_graph_after, StepId((c.d.steps.len() + j) as nat), c.e)
            == ip,
        ip matches Some(p) ==> p.0 < c.d.steps.len() && line(c.t.steps, p).took == Some(
            first_input_tokens_closed(c.g, input, lo),
        ),
        ip is None ==> lo == 0,
    ensures
        news_ok(c.t, c.d, c.step_graph_after, c.e, c.news, j),
{
    reveal(news_ok);
    lemma_first_input_tokens_closed_push(c.g, input, lo + j);
    let h = first_input_tokens_closed(c.g, input, lo + j + 1);
    assert(h.drop_last() =~= first_input_tokens_closed(c.g, input, lo + j));
    if !inside {
        assert(lo + j == lo);
        if ip is None {
            assert(h.len() == 1);
        }
    }
}

/// [`news_ok`] for new step `j` of a fed link, over plain values: its chain took in the tokens of
/// `before` (whole tokens), then the first `j + 1` tokens of `bytes`; its parent on the input edge
/// is the step before it inside the link, or `input_parent_index` whose line took in the tokens of
/// `before`, or none when `before` is empty.
pub proof fn lemma_fed_news(
    c: Push,
    j: int,
    before: Seq<u8>,
    bytes: Seq<u8>,
    rows: int,
    inside: bool,
    ip: Option<StepId>,
)
    requires
        c.g.input_form.width > 0,
        (before.len() as int) % (c.g.input_form.width as int) == 0,
        0 <= j < rows,
        0 <= j < c.news.len(),
        bytes.len() == rows * c.g.input_form.width,
        c.news[j].took == Some(
            input_tokens_of(c.g, before + bytes.subrange(0, (j + 1) * c.g.input_form.width)),
        ),
        c.news[j].token == Some(input_token_at(c.g, bytes, j)),
        inside ==> j > 0 && c.news[j - 1].took == Some(
            input_tokens_of(c.g, before + bytes.subrange(0, j * c.g.input_form.width)),
        ) && parent(c.step_graph_after, StepId((c.d.steps.len() + j) as nat), c.e) == Some(
            StepId((c.d.steps.len() + j - 1) as nat),
        ),
        !inside ==> j == 0 && parent(c.step_graph_after, StepId((c.d.steps.len() + j) as nat), c.e)
            == ip,
        ip matches Some(p) ==> p.0 < c.d.steps.len() && line(c.t.steps, p).took == Some(
            input_tokens_of(c.g, before),
        ),
        ip is None ==> before.len() == 0,
    ensures
        news_ok(c.t, c.d, c.step_graph_after, c.e, c.news, j),
{
    reveal(news_ok);
    vstd::arithmetic::mul::lemma_mul_inequality(j + 1, rows, c.g.input_form.width as int);
    lemma_fed_rows(c.g, before, bytes, j);
    if !inside && ip is None {
        assert(before =~= Seq::<u8>::empty());
        assert(input_tokens_of(c.g, before) =~= Seq::<TensorDataV>::empty());
    }
}

/// A new live step agrees with its line, over plain values.
proof fn lemma_live_step_tied_core(r: LiveStep, t2: LineageLog, g: StepSchema, s: StepId)
    requires
        owes_as_request_says(r.req, r.chain.len(), r.owes, t2.reqs),
        r.step == Some(s),
        s.0 < t2.steps.len(),
        t2.steps[s.0 as int].req == Some(r.req),
        t2.steps[s.0 as int].fed == (r.fed is Some),
        t2.steps[s.0 as int].took == (match r.history {
            Some(h) => Some(input_tokens_of(g, h)),
            None => None,
        }),
        r.history matches Some(h) ==> (h.len() as int) % (g.input_form.width as int) == 0,
        r.input_done ==> ends_known(t2, r.req, s),
        r.fed matches Some(b) ==> t2.steps[s.0 as int].token == Some(input_token_at(g, b, 0))
            && b.len() == g.input_form.width,
    ensures
        live_step_tied(r, t2, g),
{
}

/// If a tensor is whole input tokens of the session's step input form along its first axis, its
/// rows are the input tokens of its bytes. So admission, which checks the form
/// ([`StepInputForm::holds`]), gives `register`'s `input_tokens(input) == input_tokens_of(..)`.
pub proof fn lemma_form_input_tokens(g: StepSchema, v: TensorDataV)
    requires
        g.input_form.width > 0,
        v.codec == g.input_form.codec,
        v.shape.len() >= 1,
        v.shape.subrange(1, v.shape.len() as int) == nats(g.input_form.shape@),
        v.bytes.len() == v.shape[0] * g.input_form.width,
    ensures
        Seq::new(v.rows(), |i: int| v.row(i)) == input_tokens_of(g, v.bytes),
{
    let w = g.input_form.width as int;
    let r = v.shape[0] as int;
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(r, w);
    vstd::arithmetic::mul::lemma_mul_is_commutative(r, w);
    if r > 0 {
        vstd::arithmetic::div_mod::lemma_div_multiples_vanish(w, r);
    }
    let x = Seq::new(v.rows(), |i: int| v.row(i));
    let y = input_tokens_of(g, v.bytes);
    assert(x.len() == y.len());
    assert forall|i: int| 0 <= i < x.len() implies x[i] == y[i] by {
        assert((v.bytes.len() as int) / (v.rows() as int) == w);
    }
    assert(x =~= y);
}

/// Step `s`, of request `q`, follows all of `q`'s input: `q` is registered and has its last input
/// step, which is `s` itself when `s` is a client step.
pub(super) open spec fn ends_known(t: LineageLog, q: ReqId, s: StepId) -> bool {
    t.reqs.contains_key(q) && (t.reqs[q].last matches Some(x) && (line(t.steps, s).is_client() ==> x
        == s))
}

/// A live step agrees with the record: a step's line names its request and whether the engine fed
/// its input token. If the live step has the tokens of its chain, the line has the same ones as
/// input tokens (the bytes read in the session's form), and the input token that the engine fed is
/// the line's. If it has none and the engine fed the step, the host may have read its token since,
/// so nothing is said of them ([`Lineage::learn`] gives them). A step that follows all of its
/// request's input knows the request's last input step ([`ends_known`]). A root's request is
/// registered with the input tokens of its input.
pub(super) open spec fn live_step_tied(r: LiveStep, t: LineageLog, g: StepSchema) -> bool {
    let w = g.input_form.width as int;
    owes_as_request_says(r.req, r.chain.len(), r.owes, t.reqs) && match r.step {
        Some(s) => {
            &&& s.0 < t.steps.len()
            &&& line(t.steps, s).req == Some(r.req)
            &&& line(t.steps, s).fed == (r.fed is Some)
            &&& r.history matches Some(h) ==> line(t.steps, s).took == Some(input_tokens_of(g, h))
                && (h.len() as int) % w == 0
            &&& r.fed is None ==> (line(t.steps, s).took is Some) == (r.history is Some)
            &&& r.input_done ==> ends_known(t, r.req, s)
            &&& r.fed matches Some(b) ==> b.len() == g.input_form.width && (r.history is Some
                ==> line(t.steps, s).token == Some(input_token_at(g, b, 0)))
        },
        None => {
            &&& t.reqs.contains_key(r.req)
            &&& t.reqs[r.req].tokens == input_tokens_of(g, r.input) && t.reqs[r.req].delivered
                == input_tokens_of(g, r.delivered)
            &&& (r.input.len() as int) % w == 0 && (r.delivered.len() as int) % w == 0
        },
    }
}

/// **The record is right for the step graph, and every live step agrees with it.**
#[verifier::opaque]
pub(super) open spec fn record_ok(
    slots: Seq<Slot>,
    t: LineageLog,
    d: StepGraph,
    g: StepSchema,
) -> bool {
    &&& requests_ok(t, d, input_edge(g)->Some_0)
    &&& forall|k: int|
        0 <= k < slots.len() ==> ((#[trigger] slots[k]).step matches Some(r) ==> live_step_tied(
            r,
            t,
            g,
        ))
}

/// What [`record_ok`] says.
pub(super) proof fn lemma_record_at(
    slots: Seq<Slot>,
    t: LineageLog,
    d: StepGraph,
    g: StepSchema,
    k: int,
)
    requires
        record_ok(slots, t, d, g),
        0 <= k < slots.len(),
    ensures
        requests_ok(t, d, input_edge(g)->Some_0),
        slots[k].step matches Some(r) ==> live_step_tied(r, t, g),
{
    reveal(record_ok);
}

/// [`record_ok`] stays true when a slot is emptied or set to a live step that agrees with the
/// record.
pub(super) proof fn lemma_record_set(
    slots: Seq<Slot>,
    t: LineageLog,
    d: StepGraph,
    g: StepSchema,
    k: int,
    s: Slot,
)
    requires
        record_ok(slots, t, d, g),
        0 <= k <= slots.len(),
        s.step matches Some(r) ==> live_step_tied(r, t, g),
    ensures
        k < slots.len() ==> record_ok(slots.update(k, s), t, d, g),
        k == slots.len() ==> record_ok(slots.push(s), t, d, g),
{
    reveal(record_ok);
    if k < slots.len() {
        let s2 = slots.update(k, s);
        assert forall|i: int| 0 <= i < s2.len() implies ((#[trigger] s2[i]).step matches Some(r)
            ==> live_step_tied(r, t, g)) by {
            if i != k {
                assert(s2[i] == slots[i]);
            }
        }
    } else {
        let s2 = slots.push(s);
        assert forall|i: int| 0 <= i < s2.len() implies ((#[trigger] s2[i]).step matches Some(r)
            ==> live_step_tied(r, t, g)) by {
            if i < slots.len() {
                assert(s2[i] == slots[i]);
            }
        }
    }
}

/// Slot `k` holds a request's root.
spec fn root_at(slots: Seq<Slot>, k: int) -> bool {
    slots[k].step matches Some(r) && r.root is Some
}

/// **Each live root's slot says whether its request has its last input step**, its request is
/// registered, and no two live roots are of one request. A link that would take in a request's last
/// input token reads its root's slot, so a second such link is refused.
pub(super) closed spec fn ends_ok(slots: Seq<Slot>, ended: Seq<bool>, t: LineageLog) -> bool {
    &&& ended.len() == slots.len()
    &&& forall|k: int|
        0 <= k < slots.len() && #[trigger] root_at(slots, k) ==> t.reqs.contains_key(
            slots[k].step->0.req,
        ) && ended[k] == (t.reqs[slots[k].step->0.req].last is Some)
    &&& forall|a: int, b: int|
        #![trigger root_at(slots, a), root_at(slots, b)]
        0 <= a < slots.len() && 0 <= b < slots.len() && root_at(slots, a) && root_at(slots, b)
            && slots[a].step->0.req == slots[b].step->0.req ==> a == b
}

/// A new session has no slot.
pub(super) proof fn lemma_ends_open(t: LineageLog)
    ensures
        ends_ok(Seq::empty(), Seq::empty(), t),
{
}

/// What [`ends_ok`] says of a live root's slot.
pub(super) proof fn lemma_ends_at(slots: Seq<Slot>, ended: Seq<bool>, t: LineageLog, k: int)
    requires
        ends_ok(slots, ended, t),
        0 <= k < slots.len(),
        slots[k].step matches Some(r) && r.root is Some,
    ensures
        ended.len() == slots.len(),
        ended[k] == (t.reqs[slots[k].step->0.req].last is Some),
{
    assert(root_at(slots, k));
}

/// A slot that is emptied, that gets a live step which is no root, or that gets the only root of
/// its request with its flag, keeps [`ends_ok`].
pub(super) proof fn lemma_ends_set(
    slots: Seq<Slot>,
    ended: Seq<bool>,
    t: LineageLog,
    k: int,
    s: Slot,
    b: bool,
)
    requires
        ends_ok(slots, ended, t),
        0 <= k <= slots.len(),
        s.step is Some && s.step->0.root is Some ==> t.reqs.contains_key(s.step->0.req) && b == (
        t.reqs[s.step->0.req].last is Some) && forall|i: int|
            0 <= i < slots.len() && i != k ==> ((#[trigger] slots[i]).step matches Some(r2)
                ==> r2.req != s.step->0.req),
    ensures
        ended.len() == slots.len(),
        k < slots.len() ==> ends_ok(slots.update(k, s), ended.update(k, b), t),
        k == slots.len() ==> ends_ok(slots.push(s), ended.push(b), t),
{
    let s2 = if k < slots.len() {
        slots.update(k, s)
    } else {
        slots.push(s)
    };
    let e2 = if k < slots.len() {
        ended.update(k, b)
    } else {
        ended.push(b)
    };
    assert forall|i: int| 0 <= i < s2.len() && i != k implies s2[i] == slots[i] && e2[i]
        == ended[i] by {}
    assert(s2[k] == s && e2[k] == b);
    assert forall|i: int|
        0 <= i < s2.len() && #[trigger] root_at(s2, i) implies t.reqs.contains_key(
        s2[i].step->0.req,
    ) && e2[i] == (t.reqs[s2[i].step->0.req].last is Some) by {
        if i != k {
            assert(root_at(slots, i));
        }
    }
    assert forall|a: int, c: int|
        #![trigger root_at(s2, a), root_at(s2, c)]
        0 <= a < s2.len() && 0 <= c < s2.len() && root_at(s2, a) && root_at(s2, c)
            && s2[a].step->0.req == s2[c].step->0.req implies a == c by {
        if a != k && c != k {
            assert(root_at(slots, a) && root_at(slots, c));
        } else if a == k && c != k {
            assert(slots[c].step is Some);
        } else if a != k && c == k {
            assert(slots[a].step is Some);
        }
    }
}

/// A slot emptied keeps [`ends_ok`], its flag as it was.
pub(super) proof fn lemma_ends_clear(
    slots: Seq<Slot>,
    ended: Seq<bool>,
    t: LineageLog,
    k: int,
    s: Slot,
)
    requires
        ends_ok(slots, ended, t),
        0 <= k < slots.len(),
        s.step is None,
    ensures
        ends_ok(slots.update(k, s), ended, t),
{
    lemma_ends_set(slots, ended, t, k, s, ended[k]);
    assert(ended.update(k, ended[k]) =~= ended);
}

/// Registering a request that no live step names keeps [`ends_ok`].
pub(super) proof fn lemma_ends_register(
    slots: Seq<Slot>,
    ended: Seq<bool>,
    t: LineageLog,
    q: ReqId,
    t2: LineageLog,
)
    requires
        ends_ok(slots, ended, t),
        forall|k: int|
            0 <= k < slots.len() ==> ((#[trigger] slots[k]).step matches Some(r) ==> r.req != q),
        t2.reqs == t.reqs.insert(q, t2.reqs[q]),
    ensures
        ends_ok(slots, ended, t2),
{
    assert forall|k: int|
        0 <= k < slots.len() && #[trigger] root_at(slots, k) implies t2.reqs.contains_key(
        slots[k].step->0.req,
    ) && ended[k] == (t2.reqs[slots[k].step->0.req].last is Some) by {
        assert(slots[k].step->0.req != q);
    }
}

/// [`ends_ok`] reads the requests of the record alone.
pub(super) proof fn lemma_ends_same(
    slots: Seq<Slot>,
    ended: Seq<bool>,
    t: LineageLog,
    t2: LineageLog,
)
    requires
        ends_ok(slots, ended, t),
        t2.reqs == t.reqs,
    ensures
        ends_ok(slots, ended, t2),
{
}

/// A record whose registered requests are those of `t`, each with a last input step exactly when it
/// had one in `t`, but request `q`, which has one now: [`ends_ok`] holds with the slot of `q`'s
/// root, `k`, saying so. With no such `k` (`k` out of range), `q` keeps whether it has one too.
pub(super) proof fn lemma_ends_after(
    slots: Seq<Slot>,
    ended: Seq<bool>,
    t: LineageLog,
    t2: LineageLog,
    q: ReqId,
    k: int,
)
    requires
        ends_ok(slots, ended, t),
        t2.reqs.dom() == t.reqs.dom(),
        forall|r: ReqId| #[trigger]
            t.reqs.contains_key(r) && r != q ==> (t2.reqs[r].last is Some) == (
            t.reqs[r].last is Some),
        0 <= k < slots.len() ==> (slots[k].step matches Some(r) && r.root is Some && r.req == q)
            && t2.reqs[q].last is Some,
        !(0 <= k < slots.len()) ==> (t.reqs.contains_key(q) ==> (t2.reqs[q].last is Some) == (
        t.reqs[q].last is Some)),
    ensures
        0 <= k < slots.len() ==> ends_ok(slots, ended.update(k, true), t2),
        !(0 <= k < slots.len()) ==> ends_ok(slots, ended, t2),
{
    let e2 = if 0 <= k < slots.len() {
        ended.update(k, true)
    } else {
        ended
    };
    assert forall|i: int|
        0 <= i < slots.len() && #[trigger] root_at(slots, i) implies t2.reqs.contains_key(
        slots[i].step->0.req,
    ) && e2[i] == (t2.reqs[slots[i].step->0.req].last is Some) by {
        let r = slots[i].step->0.req;
        assert(t.reqs.contains_key(r));
        if 0 <= k < slots.len() {
            assert(root_at(slots, k));
            if r == q {
                assert(i == k);
            }
        }
    }
}

/// The record of a new session: the load step's line, which holds no input token, and no request.
pub(super) open spec fn first_record() -> LineageLog {
    LineageLog {
        steps: seq![
            StepLine {
                req: None,
                token: None,
                fed: false,
                took: None,
                base: StepId(0),
                value: None,
            },
        ],
        reqs: Map::empty(),
    }
}

/// A new session's record is right for its step graph, the load step alone.
pub(super) proof fn lemma_record_open(g: StepSchema)
    ensures
        record_ok(Seq::empty(), first_record(), load_step_graph(g), g),
{
    reveal(record_ok);
    lemma_one_step(load_step_graph(g), input_edge(g)->Some_0, first_record().steps[0]);
    assert(first_record() == LineageLog {
        steps: seq![first_record().steps[0]],
        reqs: Map::<ReqId, ReqLine>::empty(),
    });
}

/// Registering a request that no live step names keeps [`record_ok`].
pub(super) proof fn lemma_record_register(
    slots: Seq<Slot>,
    t: LineageLog,
    d: StepGraph,
    g: StepSchema,
    q: ReqId,
    rl: ReqLine,
)
    requires
        record_ok(slots, t, d, g),
        forall|k: int|
            0 <= k < slots.len() ==> ((#[trigger] slots[k]).step matches Some(r) ==> r.req != q),
    ensures
        record_ok(
            slots,
            register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered),
            d,
            g,
        ),
{
    reveal(record_ok);
    let t2 = register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered);
    lemma_register(t, d, input_edge(g)->Some_0, q, rl);
    assert forall|k: int| 0 <= k < slots.len() implies ((#[trigger] slots[k]).step matches Some(r)
        ==> live_step_tied(r, t2, g)) by {
        if let Some(r) = slots[k].step {
            assert(live_step_tied(r, t, g));
            lemma_owes_as_request_says_kept(r.req, r.chain.len(), r.owes, t.reqs, t2.reqs);
        }
    }
}

/// The input tokens of the whole input tokens `b` followed by the first `j + 1` of `x`: there is at
/// least one, and the last is input token `j` of `x`. Without it they are those of `b` followed by
/// the first `j` of `x`, or those of `b` alone at `j == 0`.
pub proof fn lemma_fed_rows(g: StepSchema, b: Seq<u8>, x: Seq<u8>, j: int)
    requires
        g.input_form.width > 0,
        (b.len() as int) % (g.input_form.width as int) == 0,
        0 <= j,
        (j + 1) * g.input_form.width <= x.len(),
    ensures
        ({
            let w = g.input_form.width as int;
            let h = input_tokens_of(g, b + x.subrange(0, (j + 1) * w));
            &&& h.len() >= 1
            &&& h.last() == input_token_at(g, x, j)
            &&& h.drop_last() == input_tokens_of(g, b + x.subrange(0, j * w))
            &&& j == 0 ==> h.drop_last() == input_tokens_of(g, b) && h.len() == input_tokens_of(
                g,
                b,
            ).len() + 1
        }),
{
    let w = g.input_form.width as int;
    lemma_input_tokens_push(g, x, j);
    let a = x.subrange(0, (j + 1) * w);
    let c = x.subrange(0, j * w);
    lemma_input_tokens_concat(g, b, a);
    lemma_input_tokens_concat(g, b, c);
    assert(input_tokens_of(g, b + a).drop_last() =~= input_tokens_of(g, b) + input_tokens_of(g, c));
    if j == 0 {
        vstd::arithmetic::mul::lemma_mul_by_zero_is_zero(w);
        assert(c.len() == 0);
        assert(input_tokens_of(g, c) =~= Seq::<TensorDataV>::empty());
        assert(input_tokens_of(g, b) + input_tokens_of(g, c) =~= input_tokens_of(g, b));
    }
}

impl Lineage {
    /// What new step `j` of `l` takes in, for the record: its request, its input token (from the
    /// input, fed, or none), whether the engine fed it, and the input tokens that its chain took
    /// in.
    pub(super) open spec fn new_line(&self, l: StepsToLink, j: int) -> PushedStep {
        let g = self.schema();
        PushedStep {
            req: Some(self.from_req(l)),
            token: match l.take {
                LinkInputs::Input { root, lo, hi } => Some(
                    input_token_at(g, self.fact_of(*root).input, lo + j),
                ),
                LinkInputs::Fed { token_count: rows, token_id } => Some(
                    input_token_at(g, fed_bytes(g.filler(), token_id), j),
                ),
                LinkInputs::Delivered { root, lo, hi } => Some(
                    input_token_at(g, self.fact_of(*root).delivered, lo + j),
                ),
                LinkInputs::Parent => None,
            },
            fed: feeds_input_tokens(l),
            took: match self.consumed_token_bytes_after(l, j) {
                Some(w) => Some(input_tokens_of(g, w)),
                None => None,
            },
            value: None,
        }
    }

    /// The request the new steps of `l` work for: the root's for an input link, else the input-edge
    /// parent's.
    pub(super) open spec fn from_req(&self, l: StepsToLink) -> ReqId {
        match l.take {
            LinkInputs::Input { root, lo, hi } => self.fact_of(*root).req,
            _ => self.fact_of(l.parent(self.schema().input as int)).req,
        }
    }

    /// A new step's facts name the request and tokens its line names.
    pub(super) proof fn lemma_fact_line(&self, l: StepsToLink, j: int)
        ensures
            self.fact_after(l, j).req == self.from_req(l),
            self.fact_after(l, j).token_ids == self.consumed_token_bytes_after(l, j),
            (self.fact_after(l, j).fed is Some) == feeds_input_tokens(l),
    {
    }

    /// What the new steps of `l` take in, in order.
    pub(super) open spec fn news(&self, l: StepsToLink) -> Seq<PushedStep> {
        Seq::new(new_steps(self.schema(), l), |j: int| self.new_line(l, j))
    }

    /// The record after `l`.
    pub(super) open spec fn record_after(&self, l: StepsToLink) -> LineageLog {
        push_all(
            self.known_requests@,
            self.step_graph_after(l),
            input_edge(self.schema())->Some_0,
            self.news(l),
        )
    }

    /// The link's parent on the input edge agrees with the record: what the record says its chain
    /// took in are the input tokens of its bytes, which are whole input tokens. A root there has
    /// taken in none.
    pub(super) open spec fn ip_tied(&self, l: StepsToLink) -> bool {
        let f = self.fact_of(l.parent(self.schema().input as int));
        let w = self.schema().input_form.width as int;
        &&& f.step matches Some(p) ==> p.0 < self.known_requests@.steps.len() && (
        f.token_ids matches Some(x) ==> line(self.known_requests@.steps, p).took == Some(
            input_tokens_of(self.schema(), x),
        ))
        &&& f.token_ids matches Some(x) ==> (x.len() as int) % w == 0
        &&& f.step is None ==> f.token_ids == Some(Seq::<u8>::empty())
    }

    /// The link's parent on the input edge agrees with the record.
    proof fn lemma_ip_tied(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
        ensures
            self.ip_tied(l),
    {
        let t = l.parent(self.schema().input as int);
        Lineage::lemma_shape(self.schema(), l);
        assert(self.fact(t) is Some);
        let r = self.slots@[t.slot as int].step->0;
        assert(self.live_step_ok(r));
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            t.slot as int,
        );
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(
            0,
            self.schema().input_form.width as int,
        );
    }

    /// New step `j` of an input link, and the one before it, as the record reads them.
    proof fn lemma_input_lines(&self, l: StepsToLink, j: int)
        requires
            l.take is Input,
            0 <= j,
        ensures
            ({
                let input = self.fact_of(*l.take->Input_root).input;
                let lo = l.take->Input_lo as int;
                let w = self.schema().input_form.width as int;
                &&& self.news(l).len() == new_steps(self.schema(), l)
                &&& j < new_steps(self.schema(), l) ==> self.news(l)[j].token == Some(
                    input_token_at(self.schema(), input, lo + j),
                ) && self.news(l)[j].took == Some(
                    first_input_tokens_closed(self.schema(), input, lo + j + 1),
                )
                &&& 0 < j < new_steps(self.schema(), l) ==> self.news(l)[j - 1].took == Some(
                    first_input_tokens_closed(self.schema(), input, lo + j),
                )
            }),
    {
        let lo = l.take->Input_lo as int;
        let w = self.schema().input_form.width as int;
    }

    /// What an input link's checks give the record: its tokens lie in the input, a link takes in
    /// one token on an input edge that does not chain, and its input-edge parent's tokens are the
    /// first `lo` of the input.
    pub(super) proof fn lemma_input_token_ids(&self, l: StepsToLink)
        requires
            schema_ok(self.schema()),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            l.take is Input,
        ensures
            ({
                let input = self.fact_of(*l.take->Input_root).input;
                let lo = l.take->Input_lo as int;
                let hi = l.take->Input_hi as int;
                let w = self.schema().input_form.width as int;
                &&& lo < hi && bytes_of(hi, w) <= input.len()
                &&& !self.schema().edges@[self.schema().input as int].chains ==> hi == lo + 1
                &&& self.fact_of(l.parent(self.schema().input as int)).token_ids == Some(
                    input.subrange(0, bytes_of(lo, w)),
                )
            }),
    {
        Lineage::lemma_shape(self.schema(), l);
        Lineage::lemma_schema_parts(self.schema());
        if let LinkInputs::Input { root, lo, hi } = l.take {
            assert(lo < hi);
            assert(l.parents@.len() > 0);
        }
    }

    /// What a well-formed schema gives the record's lemmas.
    pub(super) proof fn lemma_schema_parts(g: StepSchema)
        requires
            schema_ok(g),
        ensures
            g.input_form.width > 0,
            load_apart(g),
            g.input < g.edges@.len(),
            input_edge(g) == Some(EdgeId(g.edges@[g.input as int].id as nat)),
    {
        lemma_input_edge(g);
    }

    /// New step `j` of an input link meets [`news_ok`].
    proof fn lemma_news_input(&self, l: StepsToLink, j: int)
        requires
            schema_ok(self.schema()),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.input_parent_ok(l),
            self.ip_tied(l),
            l.take is Input,
            0 <= j < new_steps(self.schema(), l),
        ensures
            news_ok(
                self.known_requests@,
                self.step_graph(),
                self.step_graph_after(l),
                input_edge(self.schema())->Some_0,
                self.news(l),
                j,
            ),
    {
        let g = self.schema();
        let w = g.input_form.width as int;
        let root = l.take->Input_root;
        let lo = l.take->Input_lo as int;
        let hi = l.take->Input_hi as int;
        let input = self.fact_of(*root).input;
        Lineage::lemma_schema_parts(g);
        self.lemma_input_token_ids(l);
        lemma_input_count(self.schema(), l, j);
        self.lemma_new_input_parent(l, j);
        self.lemma_input_lines(l, j);
        lemma_bytes_mono(lo + j + 1, hi, w);
        lemma_bytes_mono(0, lo, w);
        let f = self.fact_of(l.parent(g.input as int));
        lemma_first_input_tokens_closed_is(g, input, lo);
        if f.step is None {
            lemma_bytes_mono(lo, hi, w);
            assert(input.subrange(0, bytes_of(lo, w)).len() == 0);
            lemma_bytes_mono(lo, lo, w);
        }
        let inside = j > 0 && g.edges@[g.input as int].chains;
        lemma_input_news(
            Push {
                t: self.known_requests@,
                d: self.step_graph(),
                step_graph_after: self.step_graph_after(l),
                e: input_edge(g)->Some_0,
                news: self.news(l),
                g,
            },
            j,
            input,
            lo,
            inside,
            f.step,
        );
    }

    /// New step `j` of a link that feeds tokens, and the one before it, as the record reads them.
    proof fn lemma_fed_lines(&self, l: StepsToLink, j: int)
        requires
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            feeds_input_tokens(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            ({
                let f = self.fact_of(l.parent(self.schema().input as int));
                let w = self.schema().input_form.width as int;
                let bytes = self.fed_token_bytes(l);
                &&& self.news(l).len() == new_steps(self.schema(), l)
                &&& self.news(l)[j].token == Some(input_token_at(self.schema(), bytes, j))
                    && self.news(l)[j].took == (match f.token_ids {
                    Some(b) => if from_step(l) {
                        None
                    } else {
                        Some(input_tokens_of(self.schema(), b + bytes.subrange(0, (j + 1) * w)))
                    },
                    None => None,
                })
                &&& 0 < j ==> self.news(l)[j - 1].took == (match f.token_ids {
                    Some(b) => if from_step(l) {
                        None
                    } else {
                        Some(input_tokens_of(self.schema(), b + bytes.subrange(0, j * w)))
                    },
                    None => None,
                })
            }),
    {
        self.lemma_delivered_tokens(l, j);
        assert(self.news(l)[j] == self.new_line(l, j));
        if j > 0 {
            self.lemma_delivered_tokens(l, j - 1);
            assert(self.news(l)[j - 1] == self.new_line(l, j - 1));
        }
    }

    /// New step `j` of a link that feeds tokens meets [`news_ok`].
    proof fn lemma_news_fed(&self, l: StepsToLink, j: int)
        requires
            schema_ok(self.schema()),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.input_parent_ok(l),
            self.ip_tied(l),
            feeds_input_tokens(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            news_ok(
                self.known_requests@,
                self.step_graph(),
                self.step_graph_after(l),
                input_edge(self.schema())->Some_0,
                self.news(l),
                j,
            ),
    {
        if self.fact_of(l.parent(self.schema().input as int)).token_ids is None || from_step(l) {
            self.lemma_fed_lines(l, j);
            reveal(news_ok);
        } else {
            self.lemma_news_fed_tokens(l, j);
        }
    }

    /// [`lemma_news_fed`](Lineage::lemma_news_fed) when the link's parent on the input edge knows
    /// its tokens.
    proof fn lemma_news_fed_tokens(&self, l: StepsToLink, j: int)
        requires
            schema_ok(self.schema()),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.input_parent_ok(l),
            self.ip_tied(l),
            feeds_input_tokens(l),
            0 <= j < new_steps(self.schema(), l),
            self.fact_of(l.parent(self.schema().input as int)).token_ids is Some,
            !from_step(l),
        ensures
            news_ok(
                self.known_requests@,
                self.step_graph(),
                self.step_graph_after(l),
                input_edge(self.schema())->Some_0,
                self.news(l),
                j,
            ),
    {
        let g = self.schema();
        Lineage::lemma_schema_parts(g);
        self.lemma_new_input_parent(l, j);
        self.lemma_fed_lines(l, j);
        self.lemma_fed_tokens_parts(l);
        let f = self.fact_of(l.parent(g.input as int));
        let inside = j > 0 && g.edges@[g.input as int].chains;
        lemma_fed_news(
            Push {
                t: self.known_requests@,
                d: self.step_graph(),
                step_graph_after: self.step_graph_after(l),
                e: input_edge(g)->Some_0,
                news: self.news(l),
                g,
            },
            j,
            f.token_ids->Some_0,
            self.fed_token_bytes(l),
            new_steps(g, l) as int,
            inside,
            f.step,
        );
    }

    /// What the checks of a link that feeds tokens give the record: whole tokens of the session's
    /// width, and one token for a link on an input edge that does not chain.
    pub(super) proof fn lemma_fed_tokens_parts(&self, l: StepsToLink)
        requires
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            feeds_input_tokens(l),
        ensures
            self.fed_token_bytes(l).len() == new_steps(self.schema(), l)
                * self.schema().input_form.width,
            !self.schema().edges@[self.schema().input as int].chains ==> new_steps(self.schema(), l)
                == 1,
    {
        self.lemma_delivered_tokens(l, 0);
    }

    /// Every new step of `l` meets [`news_ok`].
    pub(super) proof fn lemma_news(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
        ensures
            forall|j: int|
                0 <= j < self.news(l).len() ==> #[trigger] news_ok(
                    self.known_requests@,
                    self.step_graph(),
                    self.step_graph_after(l),
                    input_edge(self.schema())->Some_0,
                    self.news(l),
                    j,
                ),
    {
        lemma_input_edge(self.schema());
        self.lemma_input_parent_ok(l);
        self.lemma_ip_tied(l);
        assert forall|j: int| 0 <= j < self.news(l).len() implies #[trigger] news_ok(
            self.known_requests@,
            self.step_graph(),
            self.step_graph_after(l),
            input_edge(self.schema())->Some_0,
            self.news(l),
            j,
        ) by {
            match l.take {
                LinkInputs::Input { root, lo, hi } => self.lemma_news_input(l, j),
                LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => self.lemma_news_fed(l, j),
                LinkInputs::Parent => {
                    assert(self.news(l)[j] == self.new_line(l, j));
                    reveal(news_ok);
                },
            }
        }
    }
}

impl Lineage {
    /// The record after `l` is right for the step graph after `l`, and every live step agrees with
    /// it.
    pub(super) proof fn lemma_record_after(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
        ensures
            record_ok(self.slots@, self.record_after(l), self.step_graph_after(l), self.schema()),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let d = self.step_graph();
        let d2 = self.step_graph_after(l);
        let news = self.news(l);
        lemma_input_edge(g);
        let e = input_edge(g)->Some_0;
        lemma_record_at(self.slots@, t, d, g, 0);
        self.lemma_step_graph_after(l);
        assert forall|i: int| 0 <= i < d.steps.len() implies d2.steps[i] == d.steps[i] by {
            self.lemma_step_graph_after_at(l, 0);
        }
        assert(d.steps.is_prefix_of(d2.steps));
        self.lemma_news(l);
        lemma_push_all(t, d, d2, e, news);
        assert(d2.steps.take((d.steps.len() + news.len()) as int) =~= d2.steps);
        assert(StepGraph { steps: d2.steps.take((d.steps.len() + news.len()) as int), ..d2 } == d2);
        lemma_push_all_lines(t, d2, e, news);
        reveal(record_ok);
        let t2 = self.record_after(l);
        assert forall|k: int| 0 <= k < self.slots@.len() implies ((
        #[trigger] self.slots@[k]).step matches Some(r) ==> live_step_tied(r, t2, g)) by {
            if let Some(r) = self.slots@[k].step {
                assert(live_step_tied(r, t, g));
                lemma_owes_as_request_says_kept(r.req, r.chain.len(), r.owes, t.reqs, t2.reqs);
                if let Some(s) = r.step {
                    assert(t2.steps[s.0 as int] == t.steps[s.0 as int]);
                    if r.input_done {
                        lemma_push_all_req(t, d2, e, news, r.req);
                    }
                }
            }
        }
    }

    /// Each new live step of `l` agrees with the record after `l`.
    pub(super) proof fn lemma_live_steps_tied(&self, l: StepsToLink, steps: Seq<LiveStep>)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            forall|x: int|
                0 <= x < steps.len() ==> self.made_live_step(
                    l,
                    self.marked(l, x),
                    #[trigger] steps[x],
                ) && 0 <= self.marked(l, x) < new_steps(self.schema(), l),
        ensures
            forall|x: int|
                0 <= x < steps.len() ==> live_step_tied(
                    #[trigger] steps[x],
                    self.record_after(l),
                    self.schema(),
                ),
    {
        let g = self.schema();
        let t = self.known_requests@;
        lemma_input_edge(g);
        let e = input_edge(g)->Some_0;
        let news = self.news(l);
        lemma_record_at(self.slots@, t, self.step_graph(), g, 0);
        lemma_ok_len(t, self.step_graph(), e);
        lemma_push_all_lines(t, self.step_graph_after(l), e, news);
        self.lemma_ip_tied(l);
        let t2 = self.record_after(l);
        assert forall|x: int| 0 <= x < steps.len() implies live_step_tied(
            #[trigger] steps[x],
            t2,
            g,
        ) by {
            let pos = self.marked(l, x);
            assert(news[pos] == self.new_line(l, pos));
            assert(t2.steps[t.steps.len() + pos] == t2.steps[self.step_graph().steps.len() + pos]);
            self.lemma_new_ends(l, pos);
            self.lemma_fact_line(l, pos);
            self.lemma_new_owes_as_request_says(l, pos);
            self.lemma_live_step_tied(l, steps[x], pos, t2);
        }
    }

    /// The live step `r` that new step `pos` of `l` becomes agrees with the record after `l`.
    proof fn lemma_live_step_tied(&self, l: StepsToLink, r: LiveStep, pos: int, t2: LineageLog)
        requires
            schema_ok(self.schema()),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.ip_tied(l),
            self.made_live_step(l, pos, r),
            0 <= pos < new_steps(self.schema(), l),
            t2.steps.len() > self.step_graph().steps.len() + pos,
            ({
                let ln = t2.steps[self.step_graph().steps.len() + pos];
                let n = self.new_line(l, pos);
                ln.req == n.req && ln.fed == n.fed && ln.took == n.took && ln.token == n.token
            }),
            r.input_done ==> ends_known(
                t2,
                r.req,
                StepId((self.step_graph().steps.len() + pos) as nat),
            ),
            owes_as_request_says(r.req, r.chain.len(), r.owes, t2.reqs),
        ensures
            live_step_tied(r, t2, self.schema()),
    {
        let g = self.schema();
        let w = g.input_form.width as int;
        let base = self.step_graph().steps.len();
        let s = StepId((base + pos) as nat);
        self.lemma_fact_line(l, pos);
        self.lemma_token_ids_aligned(l, pos);
        if feeds_input_tokens(l) {
            self.lemma_fed_input_token_at(l, pos);
        }
        lemma_live_step_tied_core(r, t2, g, s);
    }

    /// New step `pos` of a link that feeds tokens holds its token: the record's input token is the
    /// step's fed bytes, read in the form of an input token.
    proof fn lemma_fed_input_token_at(&self, l: StepsToLink, pos: int)
        requires
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            feeds_input_tokens(l),
            0 <= pos < new_steps(self.schema(), l),
        ensures
            self.fact_after(l, pos).fed matches Some(b) && self.new_line(l, pos).token == Some(
                input_token_at(self.schema(), b, 0),
            ) && b.len() == self.schema().input_form.width,
    {
        let g = self.schema();
        let w = g.input_form.width as int;
        let bytes = self.fed_token_bytes(l);
        self.lemma_fed_tokens_parts(l);
        self.lemma_delivered_tokens(l, pos);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, pos, 1);
        vstd::arithmetic::mul::lemma_mul_inequality(pos + 1, new_steps(g, l) as int, w);
        let b = bytes.subrange(pos * w, (pos + 1) * w);
        assert(b.subrange(0 * w, 0 * w + w) =~= bytes.subrange(pos * w, pos * w + w));
        assert(input_token_at(g, b, 0) == input_token_at(g, bytes, pos));
    }

    /// **What the record says of a live step**: its line names the step's request and whether the
    /// engine fed it; the line of a step that the host fed, and whose tokens are known, holds its
    /// fed bytes read in the session's form of an input token; and a step that follows all of its
    /// request's input has a request with a last input step.
    pub proof fn lemma_line_of(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some,
        ensures
            ({
                let f = self.fact(t)->0;
                let ln = line(self.requests().steps, f.step->Some_0);
                &&& f.step->Some_0.0 < self.requests().steps.len()
                &&& ln.req == Some(f.req)
                &&& ln.fed == (f.fed is Some)
                &&& f.fed matches Some(b) ==> b.len() == self.schema().input_form.width && (
                f.token_ids is Some && !self.learned().contains(f.step->0) ==> ln.token == Some(
                    input_token_at(self.schema(), b, 0),
                ))
                &&& f.input_done ==> self.requests().reqs.contains_key(f.req)
                    && self.requests().reqs[f.req].last is Some
            }),
    {
        self.lemma_given();
        assert(self.slots@[t.slot as int].step is Some);
        let r = self.slots@[t.slot as int].step->0;
        assert(self.live_step_ok(r));
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            t.slot as int,
        );
    }

    /// The tokens of new step `pos`'s chain are whole input tokens.
    proof fn lemma_token_ids_aligned(&self, l: StepsToLink, pos: int)
        requires
            schema_ok(self.schema()),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.ip_tied(l),
            0 <= pos < new_steps(self.schema(), l),
        ensures
            self.consumed_token_bytes_after(l, pos) matches Some(x) ==> (x.len() as int) % (
            self.schema().input_form.width as int) == 0,
    {
        let g = self.schema();
        let w = g.input_form.width as int;
        Lineage::lemma_schema_parts(g);
        match l.take {
            LinkInputs::Input { root, lo, hi } => {
                self.lemma_input_token_ids(l);
                lemma_input_count(self.schema(), l, pos);
                vstd::arithmetic::mul::lemma_mul_inequality(lo + pos + 1, hi as int, w);
                vstd::arithmetic::div_mod::lemma_mod_multiples_basic(lo + pos + 1, w);
            },
            LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => {
                self.lemma_fed_tokens_parts(l);
                self.lemma_delivered_tokens(l, pos);
                if let Some(before) = self.fact_of(l.parent(g.input as int)).token_ids {
                    let k = (before.len() as int) / w;
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(before.len() as int, w);
                    vstd::arithmetic::mul::lemma_mul_is_commutative(k, w);
                    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, k, pos + 1);
                    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(k + pos + 1, w);
                    vstd::arithmetic::mul::lemma_mul_inequality(pos + 1, new_steps(g, l) as int, w);
                }
            },
            LinkInputs::Parent => {},
        }
    }
}

/// A right record has one line per step of its step graph.
pub(super) proof fn lemma_record_len(slots: Seq<Slot>, t: LineageLog, d: StepGraph, g: StepSchema)
    requires
        record_ok(slots, t, d, g),
    ensures
        t.steps.len() == d.steps.len(),
{
    reveal(record_ok);
    lemma_ok_len(t, d, input_edge(g)->Some_0);
}

/// In a record that is right, what it says of the requests and of the steps is right
/// (`requests_ok`).
pub(super) proof fn lemma_record_reqs_ok(
    slots: Seq<Slot>,
    t: LineageLog,
    d: StepGraph,
    g: StepSchema,
)
    requires
        record_ok(slots, t, d, g),
    ensures
        requests_ok(t, d, input_edge(g)->Some_0),
{
    reveal(record_ok);
}

/// A registered request's last input step, if it has one, is a step of the record.
pub(super) proof fn lemma_record_last(
    slots: Seq<Slot>,
    t: LineageLog,
    d: StepGraph,
    g: StepSchema,
    q: ReqId,
)
    requires
        record_ok(slots, t, d, g),
        t.reqs.contains_key(q),
    ensures
        t.reqs[q].last matches Some(x) ==> x.0 < t.steps.len(),
{
    reveal(record_ok);
    reveal(requests_ok);
    assert(req_ok(t, q));
}

/// New step `i` of an input link that takes in input tokens `lo` to `hi` of `input`, over plain
/// values: its chain took in all of the input exactly when its input token ends where the input
/// does, and only that of the link's last step can.
proof fn lemma_input_ends_core(g: StepSchema, input: Seq<u8>, lo: int, hi: int, i: int)
    requires
        g.input_form.width > 0,
        0 <= lo,
        0 <= i,
        lo + i + 1 <= hi,
        bytes_of(hi, g.input_form.width as int) <= input.len(),
        (input.len() as int) % (g.input_form.width as int) == 0,
    ensures
        (first_input_tokens_closed(g, input, lo + i + 1) == input_tokens_of(g, input)) == ((lo + i
            + 1) * g.input_form.width == input.len()),
        (lo + i + 1) * g.input_form.width == input.len() ==> lo + i + 1 == hi,
{
    let w = g.input_form.width as int;
    let k = lo + i + 1;
    lemma_bytes_mono(k, hi, w);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(k, w);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k, w);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(input.len() as int, w);
    let n = (input.len() as int) / w;
    vstd::arithmetic::mul::lemma_mul_is_commutative(n, w);
    if k * w == input.len() {
        assert(input.subrange(0, k * w) =~= input);
    }
    if first_input_tokens_closed(g, input, k) == input_tokens_of(g, input) {
        assert(first_input_tokens_closed(g, input, k).len() == k);
        assert(k == n);
    }
    if k * w == input.len() && k < hi {
        vstd::arithmetic::mul::lemma_mul_strict_inequality(k, hi, w);
    }
}

impl Lineage {
    /// New step `i` of an input link completes its request's input exactly when it takes in the
    /// last input token, which only the link's last step can; and then the request has no last
    /// input step yet.
    pub(super) proof fn lemma_input_end(&self, l: StepsToLink, i: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            l.take is Input,
            0 <= i < new_steps(self.schema(), l),
        ensures
            ({
                let q = self.from_req(l);
                let t = self.known_requests@;
                &&& t.reqs.contains_key(q)
                &&& completes_request_input(self.news(l)[i], q, t.reqs[q].tokens)
                    == self.fact_after(l, i).input_done
                &&& self.fact_after(l, i).input_done ==> i == new_steps(self.schema(), l) - 1
                    && t.reqs[q].last is None
            }),
    {
        let g = self.schema();
        let root = l.take->Input_root;
        let lo = l.take->Input_lo as int;
        let hi = l.take->Input_hi as int;
        let input = self.fact_of(*root).input;
        Lineage::lemma_schema_parts(g);
        self.lemma_input_token_ids(l);
        lemma_input_count(g, l, i);
        self.lemma_input_lines(l, i);
        assert(self.fact(*root) is Some);
        let r = self.slots@[root.slot as int].step->0;
        assert(self.live_step_ok(r));
        lemma_record_at(self.slots@, self.known_requests@, self.step_graph@, g, root.slot as int);
        assert(self.news(l)[i] == self.new_line(l, i));
        lemma_input_ends_core(g, input, lo, hi, i);
    }

    /// The request of a fed or parent link has its last input step: a parent that is a step follows
    /// all of the input.
    pub(super) proof fn lemma_after_ends(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            !(l.take is Input),
        ensures
            self.known_requests@.reqs.contains_key(self.from_req(l)),
            self.known_requests@.reqs[self.from_req(l)].last is Some,
    {
        Lineage::lemma_shape(self.schema(), l);
        Lineage::lemma_schema_parts(self.schema());
        let k = choose|k: int|
            0 <= k < l.parents@.len() && self.fact_of(#[trigger] l.parent(k)).input_done;
        let p = l.parent(k);
        assert(self.fact(p) is Some);
        let r = self.slots@[p.slot as int].step->0;
        assert(self.live_step_ok(r));
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            p.slot as int,
        );
        assert(self.fact_of(l.parent(self.schema().input as int)).req == self.fact_of(
            l.parent(0),
        ).req);
    }

    /// New step `pos` of `l`, when it follows all of its request's input, knows the request's last
    /// input step in the record after `l` ([`ends_known`]).
    pub(super) proof fn lemma_new_ends(&self, l: StepsToLink, pos: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= pos < new_steps(self.schema(), l),
        ensures
            self.fact_after(l, pos).input_done ==> ends_known(
                self.record_after(l),
                self.from_req(l),
                StepId((self.step_graph().steps.len() + pos) as nat),
            ),
    {
        if self.fact_after(l, pos).input_done {
            if l.take is Input {
                self.lemma_new_ends_input(l, pos);
            } else {
                self.lemma_new_ends_after(l, pos);
            }
        }
    }

    /// [`lemma_new_ends`](Lineage::lemma_new_ends) for an input link: the step that takes in the
    /// last input token becomes the request's last input step.
    pub(super) proof fn lemma_new_ends_input(&self, l: StepsToLink, pos: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            l.take is Input,
            0 <= pos < new_steps(self.schema(), l),
            self.fact_after(l, pos).input_done,
        ensures
            ends_known(
                self.record_after(l),
                self.from_req(l),
                StepId((self.step_graph().steps.len() + pos) as nat),
            ),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let news = self.news(l);
        let d2 = self.step_graph_after(l);
        lemma_input_edge(g);
        let e = input_edge(g)->Some_0;
        let q = self.from_req(l);
        let n = new_steps(g, l);
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_push_all_lines(t, d2, e, news);
        self.lemma_input_end(l, pos);
        self.lemma_input_ends_once(l);
        lemma_push_all_end(t, d2, e, news, q);
    }

    /// In an input link that takes in its request's last input token, only the last new step
    /// completes the request's input.
    proof fn lemma_input_ends_once(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            l.take is Input,
            self.fact_after(l, new_steps(self.schema(), l) - 1).input_done,
        ensures
            ({
                let q = self.from_req(l);
                let t = self.known_requests@;
                let news = self.news(l);
                &&& forall|i: int|
                    0 <= i < news.len() - 1 ==> !completes_request_input(
                        #[trigger] news[i],
                        q,
                        t.reqs[q].tokens,
                    )
                &&& completes_request_input(news.last(), q, t.reqs[q].tokens)
            }),
    {
        let q = self.from_req(l);
        let t = self.known_requests@;
        let news = self.news(l);
        let n = new_steps(self.schema(), l);
        Lineage::lemma_shape(self.schema(), l);
        assert forall|i: int| 0 <= i < news.len() - 1 implies !completes_request_input(
            #[trigger] news[i],
            q,
            t.reqs[q].tokens,
        ) by {
            self.lemma_input_end(l, i);
        }
        self.lemma_input_end(l, n - 1);
    }

    /// [`lemma_new_ends`](Lineage::lemma_new_ends) for a fed or parent link: the request keeps its
    /// last input step, and the new step is no client step.
    proof fn lemma_new_ends_after(&self, l: StepsToLink, pos: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            !(l.take is Input),
            0 <= pos < new_steps(self.schema(), l),
        ensures
            ends_known(
                self.record_after(l),
                self.from_req(l),
                StepId((self.step_graph().steps.len() + pos) as nat),
            ),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let news = self.news(l);
        let d2 = self.step_graph_after(l);
        lemma_input_edge(g);
        let e = input_edge(g)->Some_0;
        let q = self.from_req(l);
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_push_all_lines(t, d2, e, news);
        self.lemma_after_ends(l);
        lemma_push_all_req(t, d2, e, news, q);
        assert(news[pos] == self.new_line(l, pos));
    }

    /// The slot of the root whose request's last input token `l` takes in; `-1` when it takes in
    /// none.
    #[verifier::opaque]
    pub(super) closed spec fn end_of(&self, l: StepsToLink) -> int {
        if l.take is Input && self.fact_after(l, new_steps(self.schema(), l) - 1).input_done {
            l.take->Input_root.slot as int
        } else {
            -1
        }
    }

    /// The flags of the root slots after `l`: the flag of the slot that [`end_of`](Lineage::end_of)
    /// names says that its request has its last input step.
    #[verifier::opaque]
    pub(super) closed spec fn input_complete_after(&self, l: StepsToLink) -> Seq<bool> {
        if 0 <= self.end_of(l) {
            self.input_complete@.update(self.end_of(l), true)
        } else {
            self.input_complete@
        }
    }

    /// What [`end_of`](Lineage::end_of) is.
    pub(super) proof fn lemma_end_of(&self, l: StepsToLink)
        ensures
            self.end_of(l) == (if l.take is Input && self.fact_after(
                l,
                new_steps(self.schema(), l) - 1,
            ).input_done {
                l.take->Input_root.slot as int
            } else {
                -1
            }),
    {
        reveal(Lineage::end_of);
    }

    /// What [`input_complete_after`](Lineage::ended_after) is, at slot `k` that
    /// [`end_of`](Lineage::end_of) names, or when it names none.
    pub(super) proof fn lemma_ended_after(&self, l: StepsToLink, k: Option<usize>)
        requires
            match k {
                Some(j) => j as int == self.end_of(l),
                None => self.end_of(l) < 0,
            },
        ensures
            match k {
                Some(j) => self.input_complete_after(l) == self.input_complete@.update(
                    j as int,
                    true,
                ),
                None => self.input_complete_after(l) == self.input_complete@,
            },
    {
        reveal(Lineage::input_complete_after);
    }

    /// The root slots after `l`: the slot of the root whose request's last input token `l` takes in
    /// ([`end_of`](Lineage::end_of)) says so, and every other keeps saying what it did.
    pub(super) proof fn lemma_ends_link(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
        ensures
            ends_ok(self.slots@, self.input_complete_after(l), self.record_after(l)),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let news = self.news(l);
        let d2 = self.step_graph_after(l);
        lemma_input_edge(g);
        let e = input_edge(g)->Some_0;
        let q = self.from_req(l);
        let n = new_steps(g, l);
        let t2 = self.record_after(l);
        self.lemma_end_of(l);
        reveal(Lineage::input_complete_after);
        let k = self.end_of(l);
        Lineage::lemma_shape(g, l);
        lemma_push_all_lines(t, d2, e, news);
        assert(t2.reqs.dom() =~= t.reqs.dom());
        assert forall|r: ReqId| #[trigger] t.reqs.contains_key(r) && r != q implies (
        t2.reqs[r].last is Some) == (t.reqs[r].last is Some) by {
            assert forall|i: int| 0 <= i < news.len() implies !completes_request_input(
                #[trigger] news[i],
                r,
                t.reqs[r].tokens,
            ) by {
                assert(news[i] == self.new_line(l, i));
            }
            lemma_push_all_req(t, d2, e, news, r);
        }
        if 0 <= k {
            let root = l.take->Input_root;
            assert(self.fact(*root) is Some);
            assert(self.live_step_ok(self.slots@[k].step->0));
            self.lemma_new_ends(l, n - 1);
        } else if t.reqs.contains_key(q) {
            assert forall|i: int| 0 <= i < news.len() implies !completes_request_input(
                #[trigger] news[i],
                q,
                t.reqs[q].tokens,
            ) by {
                assert(news[i] == self.new_line(l, i));
                if l.take is Input {
                    self.lemma_input_end(l, i);
                    self.lemma_input_end(l, n - 1);
                }
            }
            lemma_push_all_req(t, d2, e, news, q);
        }
        lemma_ends_after(
            self.slots@,
            self.input_complete@,
            t,
            t2,
            q,
            if 0 <= k {
                k
            } else {
                -1
            },
        );
    }
}

impl Lineage {
    /// A new step of `l` completes request `q`'s input only when `l` takes in `q`'s last input
    /// token.
    pub(super) proof fn lemma_ends_only_last(&self, l: StepsToLink, q: ReqId, i: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.known_requests@.reqs.contains_key(q),
            0 <= i < new_steps(self.schema(), l),
        ensures
            completes_request_input(self.news(l)[i], q, self.known_requests@.reqs[q].tokens)
                ==> self.completed_input_request(l) == Some(q),
    {
        assert(self.news(l)[i] == self.new_line(l, i));
        if l.take is Input && self.from_req(l) == q {
            Lineage::lemma_shape(self.schema(), l);
            self.lemma_input_end(l, i);
            self.lemma_fact_line(l, i);
        }
    }

    /// **Linking leaves alone the last input step of every request whose last input token the link
    /// does not take in.**
    pub proof fn lemma_last_kept(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        q: ReqId,
    )
        requires
            old.inv(),
            new.linked(old, l, o),
            shape_ok(old.schema(), l),
            old.live_ok(l),
            old.inputs_continue_request(l),
            old.parents_ok(l),
            old.requests().reqs.contains_key(q),
            old.completed_input_request(l) != Some(q),
        ensures
            new.requests().reqs.contains_key(q),
            new.requests().reqs[q].last == old.requests().reqs[q].last,
    {
        let g = old.schema();
        let t = old.known_requests@;
        let news = old.news(l);
        let d2 = old.step_graph_after(l);
        lemma_input_edge(g);
        lemma_push_all_lines(t, d2, input_edge(g)->Some_0, news);
        assert forall|i: int| 0 <= i < news.len() implies !completes_request_input(
            #[trigger] news[i],
            q,
            t.reqs[q].tokens,
        ) by {
            old.lemma_ends_only_last(l, q, i);
        }
        lemma_push_all_req(t, d2, input_edge(g)->Some_0, news, q);
    }
}

} // verus!
