//! **Admission for the session**: the one step that takes a client's request into the engine.
//!
//! `admit_request` checks the request's input against the session's row form and admits the request
//! with emit (`Emitter::admit`: the rule's admission, the deployment's places, room). It then
//! registers the input with the engine's lineage, under the id that emit made. A registration that
//! still refuses after both checks would be a fault of the session, not a refusal, and would end
//! the request as `Fault` at once. So emit never has an admitted request whose input is not in the
//! lineage. The serving thread calls it under the session's one lock. It makes no device call and
//! waits for nothing.
//!
//! The first input tensor is the prompt: the graph has one input node. The tensors after it are
//! auxiliary inputs, which the rule's links take (`coral_runtime_session_tables::aux_inputs`).
//! Whether they fit the prompt was judged when the request was received, and here the rows get
//! their numbers (`keyed_rows`). A session whose rule takes no auxiliary input refuses a request
//! with a second input.
use super::{EngineHandle, OpList, StepRule, StepHandle};
use coral_collections::short::ShortBytes;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData};
use coral_runtime_plugin::plugin::tensor::{TensorRef, Words};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, word_width};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::step_inputs_of_form;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_inequality, lemma_mul_is_distributive_add_other_way};
#[cfg(verus_keep_ghost)]
use words::holds_int;
use words::push_word;

pub mod answer;
pub mod keyed;
pub mod rows;
pub mod words;
#[cfg(verus_keep_ghost)]
use answer::{admits, input_fits, row_fits, terms_of};
#[cfg(verus_keep_ghost)]
pub use rows::one_word_input_tokens;
#[cfg(verus_keep_ghost)]
use rows::lemma_same_meaning;
use coral_runtime_output_streams::emit::Emitter;
use keyed::keyed_rows;
use coral_runtime_session_tables::numbers::AuxiliaryInput;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    aux_inputs::lists_aux_inputs,
    lineage::{step_graph_links, schema_links},
    numbers::named_by,
};
#[cfg(verus_keep_ghost)]
use crate::session::steps_took::reqs_aux_inputs_keyed;
#[cfg(verus_keep_ghost)]
use super::deliver::places::{each_placed, lemma_end_placed, lemma_new_placed, places_cover};
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::is_root_of;
use coral_runtime_session_tables::lineage::StepInputForm;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
use coral_runtime_output_streams::release::ReleasedItems;
use coral_runtime_plugin::plugin::serving::gate::Gate;
use coral_runtime_output_streams::stream::Stream;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_mod_multiples_basic;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{input_tokens, input_tensor};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    input_tokens_of, reqs_later, reqs_same, input_tokens_mean_same,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::LineageLog;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::AdmissionRecord;
use coral_runtime_session_tables::lineage::StepSchema;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StreamItem;
use coral_runtime_plugin::plugin::{End, Request, SubmitError};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
use coral_plan_ir::data::kind_width;

verus! {

/// Every request that the session registered was admitted, with the input and the seed that the
/// session keeps for it.
#[verifier::opaque]
pub open spec fn reqs_admitted(m: Map<ReqId, AdmissionRecord>, t: LineageLog) -> bool {
    forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) ==> m.contains_key(q) && m[q].input == t.reqs[q].input
            && m[q].resolved_seed == t.reqs[q].resolved_seed
}

/// `reqs_admitted` still holds after more requests are admitted and steps are linked.
pub proof fn lemma_reqs_admitted(
    m: Map<ReqId, AdmissionRecord>,
    m2: Map<ReqId, AdmissionRecord>,
    t: LineageLog,
    t2: LineageLog,
)
    requires
        reqs_admitted(m, t),
        reqs_same(t, t2),
        forall|q: ReqId| #[trigger] m.contains_key(q) ==> m2.contains_key(q) && m2[q] == m[q],
    ensures
        reqs_admitted(m2, t2),
{
    reveal(reqs_admitted);
    reveal(reqs_same);
    assert forall|q: ReqId| #[trigger] t2.reqs.contains_key(q) implies m2.contains_key(q)
        && m2[q].input == t2.reqs[q].input && m2[q].resolved_seed == t2.reqs[q].resolved_seed by {
        assert(t.reqs.contains_key(q));
        assert(m.contains_key(q));
    }
}

/// **The requests of `t2` are those of `t`, and possibly new ones that were admitted since**: each
/// is registered with what admission fixed for it, and its number is `next` or later. `m` and `m2`:
/// what admission had fixed before and after.
#[verifier::opaque]
pub open spec fn one_more_asked(
    m: Map<ReqId, AdmissionRecord>,
    m2: Map<ReqId, AdmissionRecord>,
    next: u64,
    t: LineageLog,
    t2: LineageLog,
) -> bool {
    &&& forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) ==> t2.reqs.contains_key(q) && t2.reqs[q] == t.reqs[q]
    &&& forall|q: ReqId| #[trigger]
        t2.reqs.contains_key(q) && !t.reqs.contains_key(q) ==> next <= q.0 && !m.contains_key(q)
            && m2.contains_key(q) && m2[q].input == t2.reqs[q].input && m2[q].resolved_seed
            == t2.reqs[q].resolved_seed && t2.reqs[q].delivered.len() == 0
    &&& forall|q: ReqId| #[trigger] m.contains_key(q) ==> m2.contains_key(q) && m2[q] == m[q]
}

/// So each earlier request keeps what it asked for, and its last input step.
pub proof fn lemma_more_later(
    m: Map<ReqId, AdmissionRecord>,
    m2: Map<ReqId, AdmissionRecord>,
    next: u64,
    t: LineageLog,
    t2: LineageLog,
)
    requires
        one_more_asked(m, m2, next, t, t2),
    ensures
        reqs_later(t, t2),
{
    reveal(one_more_asked);
    reveal(reqs_later);
}

/// `v` is whole rows of form `f` along its first axis: `step_inputs_of_form` for a tensor given by
/// its view.
// verus-lint: allow(no-new-open-spec): step_inputs_of_form over a view; the converted rows have no reference
pub open spec fn rows_of_view(f: StepInputForm, v: TensorDataV) -> bool {
    &&& v.codec == f.codec
    &&& v.shape.len() >= 1 && v.shape.subrange(1, v.shape.len() as int) == nats(f.shape@)
    &&& v.bytes.len() == v.shape[0] * f.width
}

/// For a borrowed tensor, `rows_of_view` and `step_inputs_of_form` say the same.
pub proof fn lemma_input_tokens_of_view(f: StepInputForm, t: TensorRef)
    ensures
        step_inputs_of_form(f, t) == rows_of_view(f, t@),
{
}

/// Root `t` of request `q` registered whole rows of form `input_form` that hold the integers of the
/// client's tensor `v`: the registered bytes, read in the form's number format with `v`'s shape. In
/// a session whose graph takes auxiliary inputs the rows are keys, and nothing is said here of
/// their integers (`LineageLog` says what they mean).
pub closed spec fn registered_rows(
    s: Lineage,
    t: StepHandle,
    q: ReqId,
    input_form: StepInputForm,
    v: TensorDataV,
) -> bool {
    exists|u: TensorDataV| #[trigger]
        is_root_of(s, t, q, u.bytes) && u.codec == input_form.codec && u.shape == v.shape
            && rows_of_view(input_form, u) && ((v.codec is Int && input_form.codec is Int
            && s.schema().values@.len() == 0) ==> u.words() == v.words())
}

/// The root of registered rows is live, belongs to its request, and stands for no step.
pub proof fn lemma_registered_root(
    s: Lineage,
    t: StepHandle,
    q: ReqId,
    input_form: StepInputForm,
    v: TensorDataV,
)
    requires
        registered_rows(s, t, q, input_form, v),
    ensures
        s.fact(t) matches Some(f) && f.req == q && f.step is None,
{
    let u = choose|u: TensorDataV| #[trigger]
        is_root_of(s, t, q, u.bytes) && u.codec == input_form.codec && u.shape == v.shape
            && rows_of_view(input_form, u) && ((v.codec is Int && input_form.codec is Int
            && s.schema().values@.len() == 0) ==> u.words() == v.words());
    assert(is_root_of(s, t, q, u.bytes));
}

/// **The client's prompt written in the session's row form.** A prompt that is already in the form
/// keeps its bytes. If the form is one integer per row, a prompt with one integer per row
/// is written integer by integer in the form's integer format. `Err(Some(p))`: that format cannot
/// hold integer `p`, counted from 0. `Err(None)`: neither case applies. `Ok(b)`: `b` is whole rows
/// of the form, and they hold the client's integers, row by row (as words if both are integer
/// formats). It gives `Ok` only for what `row_fits` allows.
#[allow(clippy::len_zero, reason = "Verus has no specification for a slice's is_empty")]
pub fn encode_prompt_input_tokens(input_form: &StepInputForm, t: TensorRef) -> (r: Result<
    ShortBytes,
    Option<u64>,
>)
    ensures
        r matches Ok(b) ==> {
            &&& rows_of_view(
                *input_form,
                TensorDataV { codec: input_form.codec, shape: t@.shape, bytes: b@ },
            )
            &&& (t@.codec is Int && input_form.codec is Int) ==> (TensorDataV {
                codec: input_form.codec,
                shape: t@.shape,
                bytes: b@,
            }).words() == t@.words()
            &&& (TensorDataV { codec: input_form.codec, shape: t@.shape, bytes: b@ }) == t@
                || one_word_input_tokens(*input_form, t@)
        },
        r is Ok ==> row_fits(*input_form, t@),
        r matches Err(Some(p)) ==> t@.codec is Int && t@.wf() && p < t@.count()
            && input_form.codec is Int && !holds_int(input_form.codec->Int_0, t@.words()[p as int]),
{
    proof {
        reveal(row_fits);
    }
    if input_form.holds(t) {
        let b = ShortBytes::of(t.bytes);
        proof {
            assert(TensorDataV { codec: input_form.codec, shape: t@.shape, bytes: b@ } == t@);
            lemma_input_tokens_of_view(*input_form, t);
        }
        return Ok(b);
    }
    let k = match input_form.codec {
        TensorCodec::Int(k) => k,
        TensorCodec::Table(_) => {
            return Err(None);
        },
    };
    if input_form.shape.len() != 0 || t.shape.len() != 1 || input_form.width as u64 != kind_width(
        &k,
    ) {
        return Err(None);
    }
    let Some(words) = t.words() else { return Err(None) };
    let out = match write_words(words, Ghost(t@), k) {
        Ok(out) => out,
        Err(i) => {
            return Err(Some(i));
        },
    };
    proof {
        lemma_words_as_input_tokens(*input_form, t@, k, out@);
    }
    Ok(out)
}

/// Writes every integer of `t` in format `k`. `Err(p)`: `k` cannot hold integer `p`, counted
/// from 0.
fn write_words(words: Words, t: Ghost<TensorDataV>, k: WordKindData) -> (r: Result<ShortBytes, u64>)
    requires
        words@ == t@.words(),
    ensures
        r matches Ok(out) ==> holds_words(
            k,
            t@,
            TensorDataV { codec: TensorCodec::Int(k), shape: t@.shape, bytes: out@ },
        ),
        r is Ok ==> forall|j: int| 0 <= j < t@.count() ==> holds_int(k, #[trigger] t@.words()[j]),
        r matches Err(p) ==> p < t@.count() && !holds_int(k, t@.words()[p as int]),
{
    let n = words.len();
    let ghost W = word_width(k.den()) as int;
    let mut out = ShortBytes::new();
    let mut i: usize = 0;
    while i < n
        invariant
            words@ == t@.words(),
            n == t@.count(),
            i <= n,
            W == word_width(k.den()),
            W >= 1,
            out@.len() == i * W,
            forall|j: int|
                0 <= j < i ==> decode_word(k.den(), #[trigger] out@.subrange(j * W, j * W + W))
                    == t@.words()[j],
            forall|j: int| 0 <= j < i ==> holds_int(k, #[trigger] t@.words()[j]),
        decreases n - i,
    {
        let Some(w) = words.word(i) else { return Err(i as u64) };
        let ghost before = out@;
        if !push_word(&mut out, k, w) {
            return Err(i as u64);
        }
        proof {
            lemma_one_more_word(k, t@.words(), before, out@, i as int, W);
        }
        i += 1;
    }
    proof {
        assert(holds_words(
            k,
            t@,
            TensorDataV { codec: TensorCodec::Int(k), shape: t@.shape, bytes: out@ },
        ));
    }
    Ok(out)
}

/// If `before` holds words `0..i` of `ws` in format `k`, one per `W` bytes, and `after` adds word
/// `i`, then `after` holds words `0..i + 1`.
proof fn lemma_one_more_word(
    k: WordKindData,
    ws: Seq<int>,
    before: Seq<u8>,
    after: Seq<u8>,
    i: int,
    W: int,
)
    requires
        0 <= i < ws.len(),
        W == word_width(k.den()),
        W >= 1,
        before.len() == i * W,
        after.len() == before.len() + W,
        after.subrange(0, before.len() as int) == before,
        decode_word(k.den(), after.subrange(before.len() as int, after.len() as int)) == ws[i],
        forall|j: int|
            0 <= j < i ==> decode_word(k.den(), #[trigger] before.subrange(j * W, j * W + W))
                == ws[j],
    ensures
        after.len() == (i + 1) * W,
        forall|j: int|
            0 <= j < i + 1 ==> decode_word(k.den(), #[trigger] after.subrange(j * W, j * W + W))
                == ws[j],
{
    lemma_mul_is_distributive_add_other_way(W, i, 1);
    assert forall|j: int| 0 <= j < i + 1 implies decode_word(
        k.den(),
        #[trigger] after.subrange(j * W, j * W + W),
    ) == ws[j] by {
        if j < i {
            lemma_mul_inequality(j + 1, i, W);
            lemma_mul_is_distributive_add_other_way(W, j, 1);
            assert(after.subrange(j * W, j * W + W) =~= before.subrange(j * W, j * W + W));
        }
    }
}

/// Tensor `u` holds the words of `t`, one after another, each written in format `k`.
spec fn holds_words(k: WordKindData, t: TensorDataV, u: TensorDataV) -> bool {
    let W = word_width(k.den()) as int;
    &&& u.bytes.len() == t.count() * W
    &&& forall|j: int|
        0 <= j < t.count() ==> decode_word(k.den(), #[trigger] u.bytes.subrange(j * W, j * W + W))
            == t.words()[j]
}

/// The input of request `r` as whole rows of form `g.input_form`: at least one row, and each row
/// means what the client's row does. Refused: a request without an input, an empty input, and what
/// `encode_prompt_input_tokens` refuses. So every input that it accepts fits (`input_fits`).
#[allow(clippy::len_zero, reason = "Verus has no specification for a vector's is_empty")]
pub(super) fn request_rows(
    input_form: &StepInputForm,
    r: &Request,
    Ghost(g): Ghost<StepSchema>,
) -> (res: Result<Vec<u8>, SubmitError>)
    requires
        *input_form == g.input_form,
        input_form.width > 0,
    ensures
        res is Ok ==> input_fits(*input_form, r.den()),
        match res {
            Ok(b) => {
                let v = r.inputs@[0].data@;
                &&& r.inputs@.len() > 0 && b@.len() > 0 && b@.len() % (input_form.width as nat) == 0
                &&& rows_of_view(
                    *input_form,
                    TensorDataV { codec: input_form.codec, shape: v.shape, bytes: b@ },
                )
                &&& (v.codec is Int && input_form.codec is Int) ==> (TensorDataV {
                    codec: input_form.codec,
                    shape: v.shape,
                    bytes: b@,
                }).words() == v.words()
                &&& input_tokens_mean_same(input_tokens(r.den()), input_tokens_of(g, b@))
            },
            Err(e) => {
                &&& !(e is Faulted) && !(e is Busy)
                &&& e matches SubmitError::OutOfRange { position } ==> {
                    let v = r.inputs@[0].data@;
                    &&& r.inputs@.len() > 0 && v.codec is Int && v.wf() && position < v.count()
                        && input_form.codec is Int
                    &&& !holds_int(input_form.codec->Int_0, v.words()[position as int])
                }
            },
        },
{
    if r.inputs.len() == 0 {
        return Err(SubmitError::Invalid);
    }
    assert(r.den().inputs[0].data == r.inputs@[0].data@);
    let words = match encode_prompt_input_tokens(input_form, r.inputs[0].data.as_ref()) {
        Ok(b) => b.into_vec(),
        Err(Some(position)) => {
            return Err(SubmitError::OutOfRange { position });
        },
        Err(None) => {
            return Err(SubmitError::Invalid);
        },
    };
    if words.len() == 0 {
        return Err(SubmitError::Invalid);
    }
    proof {
        let v = r.inputs@[0].data@;
        assert(words@.len() == v.shape[0] * (input_form.width as nat));
        lemma_mod_multiples_basic(v.shape[0] as int, input_form.width as int);
        assert(input_tensor(r.den()) == v);
        if v.shape[0] == 0 {
            vstd::arithmetic::mul::lemma_mul_basics(input_form.width as int);
        }
        lemma_same_meaning(g, r.den(), words@);
    }
    Ok(words)
}

/// If the words of a 1-D integer tensor are written in a form of one `k` word per input token, the
/// bytes are whole input tokens of the form and hold the same integers.
proof fn lemma_words_as_input_tokens(
    input_form: StepInputForm,
    t: TensorDataV,
    k: WordKindData,
    out: Seq<u8>,
)
    requires
        t.wf(),
        t.codec is Int,
        t.shape.len() == 1,
        input_form.shape@.len() == 0,
        input_form.codec == TensorCodec::Int(k),
        input_form.width as nat == word_width(k.den()),
        holds_words(k, t, TensorDataV { codec: input_form.codec, shape: t.shape, bytes: out }),
    ensures
        rows_of_view(
            input_form,
            TensorDataV { codec: input_form.codec, shape: t.shape, bytes: out },
        ),
        (TensorDataV { codec: input_form.codec, shape: t.shape, bytes: out }).words() == t.words(),
{
    let W = word_width(k.den()) as int;
    let v = TensorDataV { codec: input_form.codec, shape: t.shape, bytes: out };
    assert(t.shape.subrange(1, 1) =~= nats(input_form.shape@));
    assert(t.shape.drop_last() =~= Seq::<nat>::empty());
    reveal_with_fuel(coral_spec::model::value::numel, 2);
    assert(t.count() == t.shape[0]);
    assert(v.count() == t.count());
    assert(v.cell_width() == W);
    assert forall|j: int| 0 <= j < v.count() implies #[trigger] v.words()[j] == t.words()[j] by {
        assert(v.cell(j) == out.subrange(j * W, j * W + W));
    }
    assert(v.words() =~= t.words());
}

/// **Admits request `r`** into emit and the engine's lineage, as one step. Its input is written in
/// the session's row form (`encode_prompt_input_tokens`): the client's integers, in the input
/// leaf's format.
///
/// Refused, with the engine's handle and the admitted requests unchanged: a token that the leaf's
/// format cannot hold (`OutOfRange`, with its position), an input that is neither in the form nor
/// an integer prompt of one integer per row (`Invalid`), and whatever emit refuses (`Invalid`,
/// `TooLarge`, and `Busy`, only if it is full: `Emitter::cannot_admit`). Only a request that the
/// session's terms admit (`admits`) gets a stream, and the terms stay the same.
///
/// Emit keeps the client's own request. After these checks the lineage's registration cannot
/// refuse: the rows are whole and non-empty, and the id that emit made is at or above the lineage's
/// next one, which the session's state keeps (`emit.next_id() >= next_req`). The branch that would
/// end such a request as `Fault` is proved unreachable.
#[allow(clippy::len_zero, reason = "Verus has no specification for a vector's is_empty")]
pub(crate) fn admit_request<O: OpList, R: StepRule<O>, W>(
    emit: &mut Emitter<R::ReqState, W>,
    h: &mut EngineHandle<O, R>,
    r: Request,
    aux_inputs: Vec<AuxiliaryInput>,
    gate: &mut Gate,
) -> (res: Result<(ReqId, StepHandle, Stream<W>, Tracked<ReleasedItems>), SubmitError>)
    requires
        Gate::id(old(gate)) == old(emit).gate() && Gate::asked(old(gate)) == old(emit).submitted(),
        old(emit).inv(&old(h).rule()),
        old(h).inv(),
        old(emit).next_id() >= old(h).steps().next_req(),
        lists_aux_inputs(
            R::links(old(h).rule().words()),
            old(h).steps().ledger(),
            r.den(),
            aux_inputs@,
        ),
        schema_links(old(h).steps().schema()) == step_graph_links(R::links(old(h).rule().words())),
    ensures
        Gate::same_server(final(gate), old(gate)) && Gate::asked(final(gate))
            == final(emit).submitted(),
        forall|p: ReqId| #[trigger] Gate::given(final(gate), p) == Gate::given(old(gate), p),
        final(emit).inv(&final(h).rule()),
        final(h).inv(),
        final(emit).next_id() >= final(h).steps().next_req(),
        !(res matches Err(SubmitError::Faulted)),
        res matches Err(SubmitError::Busy) ==> old(emit).cannot_admit(),
        res is Ok ==> admits(terms_of(*old(emit), *old(h)), r.den()),
        terms_of(*final(emit), *final(h)) == terms_of(*old(emit), *old(h)),
        final(h).name() == old(h).name() && final(h).states_name() == old(h).states_name()
            && final(h).rule() == old(h).rule() && final(h).outputs() == old(h).outputs(),
        final(h).pages() == old(h).pages() && final(h).broken() == old(h).broken(),
        final(h).chain_stores() == old(h).chain_stores() && final(h).issuer() == old(h).issuer(),
        final(emit).extends(old(emit)),
        final(emit).history() == old(emit).history(),
        final(h).steps().same_steps(old(h).steps()) && final(h).steps().ledger() == old(
            h,
        ).steps().ledger(),
        reqs_aux_inputs_keyed(R::links(old(h).rule().words()), old(h).steps().requests())
            ==> reqs_aux_inputs_keyed(R::links(old(h).rule().words()), final(h).steps().requests()),
        // A live step stays live with the same facts, and so do the roots of the requests admitted
        // before.
        final(h).steps().all_steps_unchanged(old(h).steps()),
        // Every request that was registered before is unchanged, and the new one is registered as
        // admitted.
        one_more_asked(
            old(emit).admitted(),
            final(emit).admitted(),
            old(emit).next_id(),
            old(h).steps().requests(),
            final(h).steps().requests(),
        ),
        forall|m: Multiset<ReqId>| #[trigger]
            each_placed(*old(emit), m) ==> each_placed(*final(emit), m),
        forall|m: Multiset<ReqId>| #[trigger]
            places_cover(*old(emit), m) ==> places_cover(*final(emit), m),
        forall|p: ReqId| #[trigger]
            old(emit).request_is_served(p) ==> final(emit).request_is_served(p),
        forall|p: ReqId| #[trigger]
            final(emit).request_is_served(p) ==> old(emit).request_is_served(p) || !old(
                emit,
            ).admitted().contains_key(p),
        match res {
            Ok((q, t, s, d)) => {
                &&& s.gate() == final(emit).gate() && s.asks() == Gate::asks(old(gate)) && d@.id()
                    == final(emit).released_items_id(q) && d@@ == Seq::<StreamItem>::empty()
                &&& !old(emit).admitted().contains_key(q)
                &&& final(emit).admitted().dom() == old(emit).admitted().dom().insert(q)
                &&& final(emit).admitted()[q].input == r.den()
                &&& final(emit).request_is_served(q)
                &&& s.ident().session == final(emit).emitter_id()
                &&& s.req_of() == q && s.request_of() == r.den()
                &&& s.items() == Seq::<StreamItem>::empty() && !s.ended_of()
                &&& registered_rows(
                    final(h).steps(),
                    t,
                    q,
                    old(h).steps().schema().input_form,
                    r.inputs@[0].data@,
                )
                &&& final(h).steps().next_req() == q.0 + 1
            },
            Err(e) => {
                &&& *final(h) == *old(h)
                &&& final(emit).admitted() == old(emit).admitted() && final(emit).next_id() == old(
                    emit,
                ).next_id()
                &&& forall|p: ReqId| #[trigger]
                    final(emit).request_is_served(p) ==> old(emit).request_is_served(p)
                &&& e matches SubmitError::OutOfRange { position } ==> {
                    let v = r.inputs@[0].data@;
                    &&& r.inputs@.len() > 0 && v.codec is Int && v.wf()
                    &&& position < v.count() && old(h).steps().schema().input_form.codec is Int
                    &&& !holds_int(
                        old(h).steps().schema().input_form.codec->Int_0,
                        v.words()[position as int],
                    )
                }
            },
        },
{
    proof {
        reveal(one_more_asked);
        Emitter::lemma_extends_refl(&*emit);
        h.steps().lemma_keeps_self();
        h.lemma_schema();
        // Each auxiliary input is of the ledger that the session knows.
        reveal(lists_aux_inputs);
    }
    let ghost data_view = r.inputs@[0].data@;
    let ghost g = h.steps().schema();
    let words = request_rows(h.step_input_form(), &r, Ghost(g))?;
    let ghost l = R::links(h.rule().words());
    // The session's rows are keys. For a request with an auxiliary input, its tokens are kept
    // beside them.
    let said = if aux_inputs.is_empty() {
        Vec::new()
    } else {
        slice_to_vec(words.as_slice())
    };
    let words = keyed_rows(
        h.steps.step_schema(),
        words,
        &r,
        aux_inputs.as_slice(),
        Ghost(l),
        Ghost(h.steps().ledger()),
    )?;
    let ghost input = r.den();
    let ghost bytes = words@;
    let ghost e0 = *emit;
    let (q, stream, released_items) = match emit.admit(&h.rule, r, gate) {
        Ok(made) => made,
        Err(e) => {
            proof {
                Emitter::lemma_extends_admitted(&e0, &*emit);
                lemma_new_placed(e0, *emit);
            }
            return Err(e);
        },
    };
    proof {
        Emitter::lemma_extends_admitted(&e0, &*emit);
        lemma_new_placed(e0, *emit);
    }
    h.register_value_names(aux_inputs.as_slice());
    let ghost h1 = *h;
    let ghost keyed = named_by(aux_inputs@);
    match h.register_input(
        ReqId(q.0),
        words,
        Ghost(input),
        Ghost(emit.admitted()[q].resolved_seed),
        Ghost(keyed),
    ) {
        Ok(t) => {
            let ghost h2 = *h;
            h.keep_aux_inputs(ReqId(q.0), aux_inputs, said);
            proof {
                Lineage::lemma_keeps_through(old(h).steps(), h1.steps(), h2.steps());
                Lineage::lemma_keeps_through(old(h).steps(), h2.steps(), h.steps());
                h.steps().lemma_keeps_step(h2.steps(), t);
                assert(is_root_of(h.steps(), t, q, bytes));
                let u = TensorDataV { codec: g.input_form.codec, shape: data_view.shape, bytes };
                assert(rows_of_view(g.input_form, u));
                assert((data_view.codec is Int && g.input_form.codec is Int && g.values@.len() == 0)
                    ==> u.words() == data_view.words());
                assert(is_root_of(h.steps(), t, q, u.bytes));
                assert(registered_rows(h.steps(), t, q, g.input_form, data_view));
                assert(!e0.admitted().contains_key(q));
                old(h).steps().lemma_ids_below();
                assert forall|p: ReqId| #[trigger]
                    old(h).steps().requests().reqs.contains_key(
                        p,
                    ) implies h.steps().requests().reqs[p] == old(h).steps().requests().reqs[p] by {
                    assert(p.0 < q.0);
                }
                assert(emit.admitted()[q].input == input);
                assert(emit.request_is_served(q));
                assert(stream.req_of() == q);
                assert(h.steps().next_req() == q.0 + 1);
                Emitter::lemma_extends_admitted(&e0, &*emit);
                if reqs_aux_inputs_keyed(l, old(h).steps().requests()) {
                    assert(reqs_aux_inputs_keyed(l, h.steps().requests())) by {
                        reveal(reqs_aux_inputs_keyed);
                    }
                }
            }
            Ok((q, t, stream, released_items))
        },
        Err(_) => {
            proof {
                assert(false);
            }
            let ghost e1 = *emit;
            emit.end(&h.rule, &q, End::Fault);
            proof {
                lemma_end_placed(e1, *emit, q);
                Emitter::lemma_extends_trans(&e0, &e1, &*emit);
            }
            Err(SubmitError::Faulted)
        },
    }
}

/// **The most places that request `q` may hold**: the most steps that emit keeps for it
/// (`Emitter::max_steps_of`), plus the candidates that a record may run past them, one less than
/// the rule's width. Admission checked this count against the deployment's places, and a batcher
/// gives a request a slot by it. `None`: give this request no slot, since it is not served.
pub fn max_places<O: OpList, R: StepRule<O>, W>(
    emit: &Emitter<R::ReqState, W>,
    h: &EngineHandle<O, R>,
    q: &ReqId,
) -> (n: Option<u64>)
    requires
        emit.inv(&h.rule()),
    ensures
        n matches Some(n) ==> emit.request_is_served(*q) && n == h.rule().max_steps(
            emit.admitted()[*q].input,
        ) + h.rule().width() - 1 && n <= emit.limit(),
{
    let most = emit.max_steps_of::<O, R>(Ghost(h.rule), q)?;
    proof {
        emit.lemma_live_fits(&h.rule, *q);
    }
    Some(most + (h.rule.width_exec() - 1) as u64)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_spec::model::value::WordKindData;
    use coral_runtime_plugin::plugin::tensor::TensorData;

    /// The row form of an `i32` input leaf, one token a row.
    fn i32_token_form() -> StepInputForm {
        StepInputForm {
            codec: TensorCodec::Int(WordKindData::I32),
            shape: Vec::new(),
            width: 4,
        }
    }

    fn i32_prompt(w: &[i32]) -> TensorData {
        TensorData {
            codec: TensorCodec::Int(WordKindData::I32),
            shape: vec![w.len() as u64],
            bytes: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    /// A client's `u32` token ids reach an `i32` leaf as the same integers.
    #[test]
    fn a_u32_prompt_is_written_in_an_i32_leaf() {
        let p = TensorData::of_u32s(&[1, 2, 70_000]);
        let b = encode_prompt_input_tokens(&i32_token_form(), p.as_ref())
            .expect("converted")
            .into_vec();
        assert_eq!(b, i32_prompt(&[1, 2, 70_000]).bytes);
    }

    /// An id that an `i32` cannot hold is refused, with its position.
    #[test]
    fn an_id_above_i32_is_refused_at_its_position() {
        let p = TensorData::of_u32s(&[5, 6, 2_147_483_648, 7]);
        assert_eq!(
            encode_prompt_input_tokens(&i32_token_form(), p.as_ref()),
            Err(Some(2))
        );
    }

    /// A prompt already in the leaf's format keeps its bytes.
    #[test]
    fn an_i32_prompt_is_kept_unchanged() {
        let p = i32_prompt(&[-3, 9]);
        assert_eq!(
            encode_prompt_input_tokens(&i32_token_form(), p.as_ref())
                .expect("kept")
                .into_vec(),
            p.bytes
        );
    }

    /// A prompt of several words a row is not converted: it must come in the leaf's own format.
    #[test]
    fn a_wide_row_in_another_format_is_refused() {
        let input_forms = StepInputForm {
            codec: TensorCodec::Int(WordKindData::I32),
            shape: vec![2],
            width: 8,
        };
        let p = TensorData {
            codec: TensorCodec::Int(WordKindData::U32),
            shape: vec![1, 2],
            bytes: vec![0; 8],
        };
        assert_eq!(
            encode_prompt_input_tokens(&input_forms, p.as_ref()),
            Err(None)
        );
    }
}
