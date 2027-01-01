//! **What a submission checks before anything changes**: the names of its batched requests, their
//! fed tokens, the plan, the last step of each, the values that the steps take in, and the buffer
//! part. Every function here reads the session and changes nothing, so a refusal needs no turn.
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
use super::super::names::*;
#[cfg(verus_keep_ghost)]
use super::super::rows_ahead::asked;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::last_step_matches_link;
use super::super::*;
use super::parts::*;
use coral_runtime_execution::session::control::admission::encode_prompt_input_tokens;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::{one_word_input_tokens, rows_of_view};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{admission::reqs_admitted, lemma_one_rows, runs_one};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::request_inputs::{
    lemma_by_runs, lemma_stitched_row,
};
use coral_collections::{ragged::Ragged, short::ShortBytes};
use coral_runtime_execution::session::control::StepInputForm;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_value_rules;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::{
    emit::{emitted_from, emitted_right, outputs_right},
    lemma_output_waits,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::lemma_steps_agree;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{entry_agrees, map_agrees};
use coral_runtime_execution::session::control::rows::InvocationPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{lemma_next_first, link_ready, next_are};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{links_of, ready};
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::served::serves_at;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::Use;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{table_order, Lineage, StepsToLink, LinkInputs};
use coral_runtime_execution::session::control::{in_table_order, single, StepHandle, CallRefusal};
use coral_runtime_execution::session::readouts::collect::{ReadoutCalls, ReadyFeed};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup::step_facts::StepFacts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::collect::feed_matches_request;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::kind_has_no_batched_request;
use coral_runtime_table_checks::frame_names::kind::{has_no_batched_request, InvocationKind};
use coral_runtime_table_checks::staged_facts::record_keys::OneRequestEntry;
use coral_runtime_session_tables::refused::check_next_record;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{fed_bytes, keys::token_of_key, new_steps};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{emitted_at, StepRule as _};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::{lemma_u32s_words, u32s_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData, numel};
use coral_runtime_plugin::plugin::tensor::{TensorData, TensorRef};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, word_width};
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StageId;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::StageUses;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_div_multiples_vanish,
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_inequality_converse,
        lemma_mul_is_distributive_add_other_way, lemma_mul_is_distributive_sub_other_way,
        lemma_mul_nonnegative,
    },
};

verus! {

/// The buffer part of a record of one request, and what its keys name.
pub(in crate::execution_state) struct BufferPartEntry {
    pub(in crate::execution_state) buffer_part: u32,
    pub(in crate::execution_state) entry: OneRequestEntry,
}

/// **`token_ids` has the rows `lo..hi` of the output `out`**, in the form `f` of an input token, as
/// the same integers. A row of the output has the shape of an input token, and the output is not
/// empty.
// verus-lint: allow(bytes): the bytes of an output row as they are fed, which `TensorDataV` holds
#[verifier::opaque]
pub(in crate::execution_state) open spec fn token_ids_match(
    f: StepInputForm,
    token_ids: Seq<u8>,
    out: TensorDataV,
    lo: int,
    hi: int,
) -> bool {
    &&& 0 <= lo < hi <= out.rows() && token_ids.len() == (hi - lo) * f.width
    &&& out.shape.len() >= 1 && out.shape.subrange(1, out.shape.len() as int) == nats(f.shape@)
        && out.count() > 0
    &&& forall|j: int|
        0 <= j < hi - lo ==> (#[trigger] row_at(f, token_ids, j)).words() == out.row(lo + j).words()
}

/// The tokens `g`, as an output with one integer for each token.
spec fn proposed_token_outputs(g: Seq<u32>) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: seq![g.len()],
        bytes: u32s_bytes(g),
    }
}

/// **`token_ids` has the rows `lo..hi` of the output `out` and then the tokens `g`**, in the form
/// `f` of an input token.
// verus-lint: allow(bytes): the bytes of the rows as they are fed
#[verifier::opaque]
pub(in crate::execution_state) closed spec fn token_ids_then_proposed(
    f: StepInputForm,
    token_ids: Seq<u8>,
    out: TensorDataV,
    lo: int,
    hi: int,
    g: Seq<u32>,
) -> bool {
    let n = (hi - lo) * f.width;
    &&& f.width > 0 && 0 <= n <= token_ids.len() && token_ids_match(
        f,
        token_ids.take(n),
        out,
        lo,
        hi,
    )
    &&& if g.len() == 0 {
        token_ids.len() == n
    } else {
        token_ids_match(f, token_ids.skip(n), proposed_token_outputs(g), 0, g.len() as int)
    }
}

/// The marks name each of a batched request's first `n` steps, in order. A batched request that is
/// fed `n + 1` tokens has as many steps, and its last one always has its name. So each step that a
/// request may go on from has one.
// verus-lint: allow(no-new-open-spec): one condition on a row, which its callers read as stated
pub(in crate::execution_state) open spec fn each_marked(marks: Seq<u32>, n: nat) -> bool {
    marks.len() == n && forall|i: int| 0 <= i < n ==> #[trigger] marks[i] == i
}

/// The link marks each of its steps, if it is fed several tokens.
// verus-lint: allow(no-new-open-spec): one condition on a link, which `send` reads as stated
pub(in crate::execution_state) open spec fn fed_marked(l: StepsToLink) -> bool {
    l.take matches LinkInputs::Fed { token_count: tokens, .. } ==> tokens > 1 ==> each_marked(
        l.marks@,
        (tokens - 1) as nat,
    )
}

/// Decides `each_marked`, if there are any steps to mark.
fn marks_each(marks: &[u32], n: usize) -> (r: bool)
    ensures
        r == (n > 0 ==> each_marked(marks@, n as nat)),
{
    if n == 0 {
        return true;
    }
    if marks.len() != n {
        return false;
    }
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n == marks@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] marks@[j] == j,
        decreases n - i,
    {
        if marks[i] as usize != i {
            return false;
        }
        i += 1;
    }
    true
}

/// Proposed token `k`, as a row of its own.
proof fn lemma_proposed_token_output(g: Seq<u32>, k: int)
    requires
        0 <= k < g.len(),
    ensures
        proposed_token_outputs(g).row(k).words() == seq![g[k] as int],
        proposed_token_outputs(g).count() == g.len() && proposed_token_outputs(g).wf(),
{
    let t = proposed_token_outputs(g);
    lemma_u32s_words(t, g);
    assert(word_width(WordKindData::U32.den()) == 4);
    lemma_one_token_row(t, 4, k);
}

/// What the rows of `token_ids_then_proposed` hold, row by row.
pub(in crate::execution_state) proof fn lemma_token_ids_then_proposed(
    f: StepInputForm,
    token_ids: Seq<u8>,
    out: TensorDataV,
    lo: int,
    hi: int,
    g: Seq<u32>,
)
    requires
        token_ids_then_proposed(f, token_ids, out, lo, hi, g),
    ensures
        0 <= lo < hi <= out.rows() && token_ids.len() == (hi - lo + g.len()) * f.width,
        g.len() == 0 ==> token_ids_match(f, token_ids, out, lo, hi),
        forall|j: int|
            0 <= j < hi - lo ==> (#[trigger] row_at(f, token_ids, j)).words() == out.row(
                lo + j,
            ).words(),
        forall|k: int|
            0 <= k < g.len() ==> row_at(f, token_ids, hi - lo + k).words() == seq![
                (#[trigger] g[k]) as int,
            ],
{
    reveal(token_ids_then_proposed);
    reveal(token_ids_match);
    let (w, m) = (f.width as int, hi - lo);
    let n = m * w;
    lemma_mul_is_distributive_add_other_way(w, m, g.len() as int);
    if g.len() == 0 {
        lemma_mul_basics(w);
        assert(token_ids.take(n) =~= token_ids);
    }
    assert forall|j: int| 0 <= j < m implies (#[trigger] row_at(f, token_ids, j)).words()
        == out.row(lo + j).words() by {
        lemma_mul_nonnegative(j, w);
        lemma_mul_is_distributive_add_other_way(w, j, 1);
        lemma_mul_inequality(j + 1, m, w);
        assert(token_ids.take(n).subrange(j * w, j * w + w) =~= token_ids.subrange(
            j * w,
            j * w + w,
        ));
        assert(row_at(f, token_ids.take(n), j).words() == out.row(lo + j).words());
    }
    assert forall|k: int| 0 <= k < g.len() implies row_at(f, token_ids, m + k).words() == seq![
        (#[trigger] g[k]) as int,
    ] by {
        lemma_mul_nonnegative(k, w);
        lemma_mul_is_distributive_add_other_way(w, m, k);
        lemma_mul_is_distributive_add_other_way(w, k, 1);
        lemma_mul_inequality(k + 1, g.len() as int, w);
        assert(token_ids.skip(n).subrange(k * w, k * w + w) =~= token_ids.subrange(
            (m + k) * w,
            (m + k) * w + w,
        ));
        assert(row_at(f, token_ids.skip(n), k).words() == proposed_token_outputs(g).row(
            0 + k,
        ).words());
        lemma_proposed_token_output(g, k);
    }
}

/// **The values that the steps of link `l` take in at the input node**: one token for each step, or
/// none (`LinkInputs::Parent`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn taken_as(
    d: Lineage,
    l: StepsToLink,
    v: Seq<TensorDataV>,
) -> bool {
    match l.take {
        LinkInputs::Parent => v.len() == 0,
        LinkInputs::Input { root, lo, .. } => v.len() == new_steps(d.schema(), l) && d.fact(
            *root,
        ) is Some && forall|j: int|
            0 <= j < v.len() ==> #[trigger] v[j] == token_of_key(
                d.schema().links(),
                row_at(d.schema().input_form, d.fact(*root)->0.input, lo + j),
            ),
        LinkInputs::Delivered { root, lo, .. } => v.len() == new_steps(d.schema(), l) && d.fact(
            *root,
        ) is Some && forall|j: int|
            0 <= j < v.len() ==> #[trigger] v[j] == row_at(
                d.schema().input_form,
                d.fact(*root)->0.delivered,
                lo + j,
            ),
        LinkInputs::Fed { token_id, .. } => v.len() == new_steps(d.schema(), l) && forall|j: int|
            0 <= j < v.len() ==> #[trigger] v[j] == row_at(
                d.schema().input_form,
                fed_bytes(d.schema().filler(), token_id),
                j,
            ),
    }
}

/// **`encode_prompt_input_tokens`'s bytes, cut at rows `lo..hi`, are those rows of the output**, as
/// integers.
proof fn lemma_token_ids_match(f: StepInputForm, out: TensorDataV, all: Seq<u8>, lo: int, hi: int)
    requires
        f.width > 0 && f.codec is Int && 0 <= lo < hi && hi * f.width <= all.len() && out.count()
            > 0,
        rows_of_view(f, TensorDataV { codec: f.codec, shape: out.shape, bytes: all }),
        out.codec is Int ==> (TensorDataV { codec: f.codec, shape: out.shape, bytes: all }).words()
            == out.words(),
        (TensorDataV { codec: f.codec, shape: out.shape, bytes: all }) == out
            || one_word_input_tokens(f, out),
    ensures
        lo * f.width <= hi * f.width,
        token_ids_match(f, all.subrange(lo * f.width, hi * f.width), out, lo, hi),
{
    reveal(token_ids_match);
    let (w, v, n) = (
        f.width as int,
        TensorDataV { codec: f.codec, shape: out.shape, bytes: all },
        out.shape[0] as int,
    );
    let token_ids = all.subrange(lo * w, hi * w);
    lemma_mul_inequality(lo, hi, w);
    lemma_mul_is_distributive_sub_other_way(w, hi, lo);
    lemma_mul_inequality_converse(hi, n, w);
    assert forall|j: int| 0 <= j < hi - lo implies (#[trigger] row_at(f, token_ids, j)).words()
        == out.row(lo + j).words() by {
        let i = lo + j;
        lemma_mul_is_distributive_add_other_way(w, lo, j);
        // Row `j` lies in the bytes that were cut out, and row `i` in the whole.
        lemma_mul_nonnegative(j, w);
        lemma_mul_is_distributive_add_other_way(w, j, 1);
        lemma_mul_inequality(j + 1, hi - lo, w);
        lemma_mul_nonnegative(i, w);
        lemma_mul_is_distributive_add_other_way(w, i, 1);
        lemma_mul_inequality(i + 1, n, w);
        assert(token_ids.subrange(j * w, j * w + w) =~= all.subrange(i * w, i * w + w));
        lemma_row_token_ids(f, out, all, i);
    }
}

/// The bytes of row `i` give the integers of row `i` of the output.
proof fn lemma_row_token_ids(f: StepInputForm, out: TensorDataV, all: Seq<u8>, i: int)
    requires
        f.width > 0 && f.codec is Int && out.shape.len() >= 1 && 0 <= i < out.shape[0],
        rows_of_view(f, TensorDataV { codec: f.codec, shape: out.shape, bytes: all }),
        out.codec is Int ==> (TensorDataV { codec: f.codec, shape: out.shape, bytes: all }).words()
            == out.words(),
        (TensorDataV { codec: f.codec, shape: out.shape, bytes: all }) == out
            || one_word_input_tokens(f, out),
    ensures
        (TensorDataV {
            codec: f.codec,
            shape: nats(f.shape@),
            bytes: all.subrange(i * f.width, i * f.width + f.width),
        }).words() == out.row(i).words(),
{
    let (w, v, n) = (
        f.width as int,
        TensorDataV { codec: f.codec, shape: out.shape, bytes: all },
        out.shape[0] as int,
    );
    let r = TensorDataV {
        codec: f.codec,
        shape: nats(f.shape@),
        bytes: all.subrange(i * w, i * w + w),
    };
    if v == out {
        lemma_div_multiples_vanish(w, n);
        assert(out.row(i) == r);
    } else {
        // There is one integer in each row, in two formats that may differ. Each row has the one
        // element `i` of the whole.
        let e = Seq::<nat>::empty();
        assert(nats(f.shape@) =~= e && out.shape.subrange(1, 1) =~= e);
        lemma_one_token_row(v, w, i);
        lemma_one_token_row(out, word_width(out.codec->Int_0.den()) as int, i);
        assert(v.words()[i] == out.words()[i]);
        assert(v.row(i) == r);
    }
}

/// Row `i` of a list of integers, each `z` bytes wide, has the one element `i`.
proof fn lemma_one_token_row(t: TensorDataV, z: int, i: int)
    requires
        t.codec is Int && t.shape.len() == 1 && 0 <= i < t.shape[0],
        z == word_width(t.codec->Int_0.den()) && t.bytes.len() == t.shape[0] * z,
    ensures
        t.count() == t.shape[0],
        t.row(i).words() == seq![t.words()[i]],
        t.row(i).bytes == t.bytes.subrange(i * z, i * z + z),
{
    let (e, n) = (Seq::<nat>::empty(), t.shape[0] as int);
    reveal_with_fuel(numel, 2);
    assert(t.shape.drop_last() =~= e && t.shape.subrange(1, 1) =~= e && t.shape.last() == n);
    lemma_mul_inequality(numel(e) as int, 1, n);
    lemma_mul_inequality(1, numel(e) as int, n);
    lemma_mul_basics(n);
    assert(numel(t.shape) == numel(e) * t.shape.last() && t.count() == n);
    lemma_div_multiples_vanish(z, n);
    lemma_mul_nonnegative(i, z);
    lemma_mul_is_distributive_add_other_way(z, i, 1);
    lemma_mul_inequality(i + 1, n, z);
    let o = t.row(i);
    assert(o.bytes.subrange(0, z) =~= o.bytes);
    lemma_mul_basics(z);
    assert(o.count() == 1 && o.cell_width() == z);
    assert(o.cell(0) =~= o.bytes && t.cell(i) == o.bytes);
    let k = t.codec->Int_0.den();
    assert(t.count() == n && o.words().len() == 1);
    assert(t.words()[i] == decode_word(k, t.cell(i)) && o.words()[0] == decode_word(k, o.cell(0)));
    assert(o.words() =~= seq![t.words()[i]]);
}

/// The rows `lo..hi` of the output `out` in the form of input tokens. Refused: a token that the
/// form cannot hold, and rows that are not there.
fn cut_rows(form: &StepInputForm, out: TensorRef<'_>, lo: u32, hi: u32) -> (r: Result<
    ShortBytes,
    CallRefusal,
>)
    requires
        form.width > 0 && form.codec is Int && lo < hi && out@.count() > 0,
    ensures
        r matches Ok(b) ==> token_ids_match(*form, b@, out@, lo as int, hi as int),
        r matches Err(why) ==> why is TokensDiffer || why is OutOfRange,
{
    let all = match encode_prompt_input_tokens(form, out) {
        Ok(b) => b,
        Err(_) => return Err(CallRefusal::TokensDiffer),
    };
    let (a, b) = match (
        (lo as usize).checked_mul(form.width),
        (hi as usize).checked_mul(form.width),
    ) {
        (Some(a), Some(b)) if b <= all.len() => (a, b),
        _ => return Err(CallRefusal::OutOfRange),
    };
    proof {
        lemma_token_ids_match(*form, out@, all@, lo as int, hi as int);
    }
    // This is the whole output, as a step that feeds an output of one row takes it. Its bytes are
    // the tokens.
    if a == 0 && b == all.len() {
        assert(all@.subrange(a as int, b as int) =~= all@);
        return Ok(all);
    }
    let token_ids = ShortBytes::of(vstd::slice::slice_subrange(all.as_slice(), a, b));
    assert(token_ids@ =~= all@.subrange(a as int, b as int));
    Ok(token_ids)
}

/// How many batched requests a record of a plan may have. If its records run one request, it is
/// one. Otherwise it is the row count of its tables (`cells`), or the most that its batch parameter
/// (`top`) may say. A plan that says neither takes the `n` batched requests given, one after
/// another.
pub(in crate::execution_state) fn most_batched_requests(
    kind: InvocationKind,
    cells: Option<u32>,
    top: Option<i64>,
    n: usize,
) -> (m: usize)
    ensures
        !(kind is Tokens) ==> m == 1,
        kind is Tokens && cells is Some ==> m == cells->0,
{
    if !matches!(kind, InvocationKind::Tokens) {
        return 1;
    }
    match (cells, top) {
        (Some(c), _) => c as usize,
        (None, Some(t)) => if t > 0 && t <= u32::MAX as i64 {
            t as usize
        } else {
            0
        },
        (None, None) => n,
    }
}

/// Every batched request of the record has one of the first `most` batch indices.
pub(in crate::execution_state) fn batched_requests_below(
    requests: &[&NamedBatchedRequest],
    most: usize,
) -> (b: bool)
    ensures
        b == (forall|i: int|
            0 <= i < requests@.len() ==> (#[trigger] asked(requests@)[i]).batch_index < most),
{
    let mut i: usize = 0;
    while i < requests.len()
        invariant
            i <= requests@.len() && forall|j: int|
                0 <= j < i ==> (#[trigger] asked(requests@)[j]).batch_index < most,
        decreases requests@.len() - i,
    {
        let below = (requests[i].batch_index as usize) < most;
        assert(asked(requests@)[i as int] == *requests@[i as int]);
        if !below {
            return false;
        }
        i += 1;
    }
    true
}

/// A link whose last step is of stage `r.last`, and whose inner steps (if any) of `r.inner`,
/// has only new steps of stages that `p` serves for batch tokens, when both stages do.
proof fn lemma_row_serves(
    p: Seq<StageUses>,
    d: Lineage,
    l: StepsToLink,
    lk: LinksV,
    r: BatchedRequestEnds,
    n: int,
)
    requires
        stages_match_link(d, l, lk, r),
        n == new_steps(d.schema(), l),
        serves_at(p, StageId(stage_num(d.schema(), r.last) as nat), Use::BatchToken),
        n > 1 ==> serves_at(p, StageId(stage_num(d.schema(), r.inner) as nat), Use::BatchToken),
    ensures
        forall|j: int| 0 <= j < n ==> serves_at(p, #[trigger] d.stage_after(l, j), Use::BatchToken),
{
    reveal(stages_match_link);
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    // ------------------------------------------------------------ What the checks answer, for the
    // callers
    /// **The tokens `t` are what the batched request `x` names**: each is live, and a fed one has
    /// the token IDs of the output that it names.
    #[verifier::opaque]
    pub(in crate::execution_state) open(in crate::execution_state) spec fn tokens_right(
        &self,
        x: NamedBatchedRequest,
        t: ResolvedBatchedRequestInput,
    ) -> bool {
        let h = self.handle;
        &&& t.parents@.len() == x.parents@.len() && forall|k: int|
            0 <= k < x.parents@.len() ==> {
                let (a, b) = (#[trigger] t.parents@[k], x.parents@[k]);
                a.0 == b.0 && a.1.place() == (b.1.slot as nat, b.1.generation) && h.holds_step(a.1)
            }
        &&& match x.take {
            InputSource::Input { root, lo, hi } => t.take matches ResolvedInputSource::Input {
                root: r,
                lo: a,
                hi: b,
            } && r.place() == (root.slot as nat, root.generation) && h.holds_step(r) && a == lo && b
                == hi,
            InputSource::Delivered {
                root,
                lo,
                hi,
            } => t.take matches ResolvedInputSource::Delivered { root: r, lo: a, hi: b }
                && r.place() == (root.slot as nat, root.generation) && h.holds_step(r) && a == lo
                && b == hi,
            InputSource::Fed { readout, lo, hi } => h.steps().schema().chain < t.parents@.len()
                && self.fed_right(
                readout.number,
                (lo, hi),
                x.proposed_tokens@,
                t.parents@[h.steps().schema().chain as int].1,
                t.take,
            ) && self.no_unjudged_outputs(t.parents@[h.steps().schema().chain as int].1),
            InputSource::FromStep { parent } => t.take matches ResolvedInputSource::FromStep {
                number,
            } && self.step(parent) matches Some(f) && f.step == Some(StepId(number as nat)),
            InputSource::Parent => t.take is Parent,
        }
        &&& x.proposed_tokens@.len() > 0 ==> x.take is Fed
        &&& t.take matches ResolvedInputSource::Fed { token_count: tokens, .. } ==> tokens > 1
            ==> each_marked(x.marks@, (tokens - 1) as nat)
    }

    /// **`t` has rows `at.0..at.1` of the output of number `n`, and then the tokens `g`**, each a
    /// token of the decode rule. The output waits for its delivery and was given out, or it was
    /// delivered at the step `before`.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn fed_right(
        &self,
        n: u64,
        at: (u32, u32),
        g: Seq<u32>,
        before: StepHandle,
        t: ResolvedInputSource,
    ) -> bool {
        &&& g.len() > 0 ==> at.1 == at.0 + 1
        &&& self.valid_token_ids(g)
        &&& t matches ResolvedInputSource::Fed { token_count: tokens, token_ids, ready } && at.0
            < at.1 && tokens == at.1 - at.0 + g.len() && match self.reads.output(n) {
            Some(o) => self.reads.given(n) && ready == Some(n) && token_ids_then_proposed(
                self.handle.steps().schema().input_form,
                token_ids@,
                o.out@,
                at.0 as int,
                at.1 as int,
                g,
            ),
            None => ready is None && (self.handle.steps().fact(before) matches Some(f)
                && f.step matches Some(s) && self.gave_at(
                self.handle.outputs().client(f.req),
                n,
                s,
            )) && (self.handle.output(before) matches Some(o) && token_ids_then_proposed(
                self.handle.steps().schema().input_form,
                token_ids@,
                o,
                at.0 as int,
                at.1 as int,
                g,
            )),
        }
    }

    /// `f` is what the batched request `t` feeds before its delivery: the output, or only its
    /// request where the GPU alone has the token. One that feeds neither has no `f`.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn feed_of(
        &self,
        t: ResolvedBatchedRequestInput,
        f: Option<ReadyFeed<'_>>,
    ) -> bool {
        match t.take {
            ResolvedInputSource::Fed { ready: Some(n), .. } => f matches Some(x) && x.out is Some
                && self.reads.output(n) == Some(*x.out->0) && feed_matches_request(self.handle, x),
            ResolvedInputSource::FromStep { .. } => f matches Some(x) && x.out is None
                && feed_matches_request(self.handle, x),
            _ => f is None,
        }
    }

    /// **`s` is the buffer part of the record that runs link `l` alone**, and says what its keys
    /// name.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn buffer_part_right(
        &self,
        l: StepsToLink,
        q: ReqId,
        takes_input: bool,
        s: BufferPartEntry,
    ) -> bool {
        let e = s.entry.den();
        // The names of the record have a place for its output exactly when its link gives one.
        &&& (e.last is Some) == self.handle.steps().ends_in_output(l)
        &&& s.entry.wf() && s.entry.load@ == StepId(0) && last_step_matches_link(
            self.handle.steps(),
            l,
            e,
        ) && (e.last is None) == takes_input
        &&& s.entry.takes_input == takes_input
        &&& if takes_input {
            s.buffer_part < self.request_buffers.count() && forall|x: u32| #[trigger]
                self.request_buffers.has_buffer_part(q, x) ==> x == s.buffer_part
        } else {
            &&& self.request_buffers.has_buffer_part(q, s.buffer_part)
                && self.request_buffers.assignment(s.buffer_part as int)->0.input_tokens
                == e.input.len()
            &&& e.back matches Some(b) ==> self.request_buffers.assignment(
                s.buffer_part as int,
            )->0.step == Some(b.0 as usize)
        }
    }

    // ------------------------------------------------------------ What the invariant gives a check
    /// The emitter's own invariant.
    proof fn lemma_emitter(&self, w: Served)
        requires
            self.holds() && self.is_run(w),
        ensures
            self.delivery.emitter().inv(&self.handle.rule()),
    {
        reveal(ExecutionState::run_holds);
        reveal(delivery_right);
        self.delivery.lemma_emit(
            &self.handle.outputs(),
            &self.handle.rule(),
            self.handle.steps().schema(),
            self.stitched(w),
        );
    }

    /// **An output that a record of the run wrote down is not empty.**
    proof fn lemma_emitted_counts(&self, w: Served, k: nat, s: StepId, t: TensorDataV)
        requires
            self.holds() && self.is_run(w) && emitted_at(w.sem, w.r, k, s, self.links().output, t),
        ensures
            t.count() > 0,
    {
        reveal(ExecutionState::run_holds);
        reveal(ExecutionState::is_run);
        reveal(emitted_at);
        reveal(emitted_right);
        reveal(emitted_from);
        let i = choose|i: int|
            0 <= i < w.r.emitted.len() && t.meaning(w.sem.codecs) == Some(
                (#[trigger] w.r.emitted[i]).out,
            );
        assert(self.session().emitted[i] == w.r.emitted[i]);
        assert(w.r.emitted[i].out.len() > 0);
        reveal(TensorDataV::table_meaning);
    }

    /// An output that was delivered at the live step `t` is not empty.
    proof fn lemma_delivered_counts(&self, w: Served, t: StepHandle)
        requires
            self.holds() && self.is_run(w) && self.handle.output(t) is Some,
        ensures
            self.handle.output(t)->0.count() > 0,
    {
        self.lemma_engine_right();
        reveal(ExecutionState::run_holds);
        reveal(engine_right);
        reveal(delivery_right);
        let z = self.stitched(w);
        self.delivery.lemma_output_came(&self.handle, z, t);
        let p = self.handle.steps().fact(t)->0.step->0;
        let k = choose|k: nat| #[trigger]
            emitted_at(z.sem, z.r, k, p, self.links().output, self.handle.output(t)->0);
        // What came back is the run's, since the stitched run differs only in its graph.
        assert(emitted_at(w.sem, w.r, k, p, self.links().output, self.handle.output(t)->0)) by {
            reveal(emitted_at);
        }
        self.lemma_emitted_counts(w, k, p, self.handle.output(t)->0);
    }

    /// **An output that waits is well formed and not empty, and its request is one that the engine
    /// registered** with the input that it was admitted with.
    proof fn lemma_waits_registered(&self, w: Served, n: u64)
        requires
            self.holds() && self.is_run(w) && self.reads.output(n) is Some,
        ensures
            self.reads.output(n)->0.out@.wf() && self.reads.output(n)->0.out@.count() > 0,
            ({
                let (q, t) = (self.reads.output(n)->0.note.req, self.handle.steps().requests());
                t.reqs.contains_key(q) && self.delivery.emitter().admitted()[q].input
                    == t.reqs[q].input
            }),
    {
        let (x, s, l) = (self.reads.output(n)->0, self.handle.steps(), self.links());
        self.lemma_readouts_holds();
        self.lemma_requests_admitted();
        reveal(ExecutionState::run_holds);
        lemma_output_waits(self.reads, n);
        assert(x.out@.wf() && self.stitched(w).m.contains_key(x.note.req)) by {
            reveal(outputs_right);
            reveal(coral_runtime_execution::session::control::deliver::candidates::readout_proved);
        }
        lemma_stitched_row(w, l, self.later(), x.note.req);
        assert(emitted_at(
            w.sem,
            w.r,
            x.invocation.0 as nat,
            StepId(x.note.step as nat),
            l.output,
            x.out@,
        )) by {
            reveal(emitted_at);
            reveal(outputs_right);
            reveal(coral_runtime_execution::session::control::deliver::candidates::readout_proved);
        }
        self.lemma_emitted_counts(w, x.invocation.0 as nat, StepId(x.note.step as nat), x.out@);
        assert(s.requests().reqs.contains_key(x.note.req)) by {
            reveal(requests_right);
            lemma_steps_agree(
                s,
                w,
                l,
                leaf_value_rules::<L::Ops, R>(self.path.startup().step_rule()),
            );
            reveal(map_agrees);
            reveal(entry_agrees);
        }
        reveal(requests_admitted);
        reveal(reqs_admitted);
        lemma_by_runs(self.delivery.emitter().admitted(), self.later());
    }

    /// The parts of the invariant that the checks read.
    proof fn lemma_kept_parts(&self)
        requires
            self.holds(),
        ensures
            self.handle.inv() && self.handle.steps().inv()
                && self.handle.steps().schema().input_form.codec is Int,
            readouts_holds(self.reads) && self.request_buffers.inv(),
    {
        self.lemma_engine_right();
        self.lemma_readouts_holds();
        self.lemma_request_buffers_right();
        reveal(engine_right);
        reveal(request_buffers_right);
        self.handle.lemma_steps();
    }

    /// The number of an output that was delivered does not name an output that waits.
    proof fn lemma_gave_gone(&self, q: ReqId, n: u64, s: StepId)
        requires
            self.holds() && self.gave_at(q, n, s),
        ensures
            self.reads.output(n) is None,
    {
        self.lemma_gave_right();
        reveal(gave_right);
        let i = choose|i: int|
            0 <= i < self.gave@[q.0]@.len() && #[trigger] self.gave@[q.0]@[i] == (n, s.0 as usize);
        assert(self.gave@[q.0]@[i].0 == n);
    }

    /// **The buffer part `s` that was found is right** for the link `l` of request `q`: what the
    /// record's names say follows from the link alone.
    proof fn lemma_buffer_part_right(&self, l: StepsToLink, q: ReqId, s: BufferPartEntry)
        requires
            ({
                let e = s.entry;
                &&& runs_one(self.handle.steps(), l) && e.wf() && e.den()
                    == coral_runtime_execution::session::control::last_step_of_link(
                    self.handle.steps(),
                    l,
                ) && e.load@ == StepId(0)
                &&& e.takes_input ==> !self.handle.steps().schema().rule.input_first
                &&& if e.takes_input {
                    s.buffer_part < self.request_buffers.count() && forall|x: u32| #[trigger]
                        self.request_buffers.has_buffer_part(q, x) ==> x == s.buffer_part
                } else {
                    &&& self.request_buffers.has_buffer_part(q, s.buffer_part)
                        && self.request_buffers.assignment(s.buffer_part as int)->0.input_tokens
                        == e.input_tokens
                    &&& e.back is Some ==> self.request_buffers.assignment(
                        s.buffer_part as int,
                    )->0.step == e.back
                }
            }),
        ensures
            self.buffer_part_right(l, q, s.entry.takes_input, s),
    {
        reveal(OneRequestEntry::wf);
        lemma_one_rows(self.handle.steps(), l);
    }

    /// The plans of the path are those of verified startup: as many as the deployment has, and as
    /// verified startup worked them out.
    pub(in crate::execution_state) proof fn lemma_plans(&self)
        requires
            self.holds(),
        ensures
            ({
                let (o, n) = (self.path.startup(), self.path.view().opened.0.spec_plans().len());
                &&& self.path.view().opened.0 == o.spec_opened_plans() && n
                    == o.served().raw().plans@.len()
                &&& o.served().raw().den() == o.served().d() && n == o.served().d().plans.len()
            }),
    {
        self.lemma_raw_is_deployment();
        self.lemma_plans_right();
        reveal(plans_right);
        self.path.lemma_view_opened();
    }

    // ------------------------------------------------------------ The checks
    /// Whether some name in the batched request `x` is another session's (`names_another_session`).
    pub(in crate::execution_state) fn has_other(&self, x: &NamedBatchedRequest) -> (b: bool)
        ensures
            b == self.names_another_session(*x),
    {
        let me = self.session_num;
        let mut k: usize = 0;
        while k < x.parents.len()
            invariant
                me == self.session_num && k <= x.parents@.len(),
                forall|j: int| 0 <= j < k ==> (#[trigger] x.parents@[j]).1.session == me,
            decreases x.parents@.len() - k,
        {
            if x.parents[k].1.session != me {
                return true;
            }
            k += 1;
        }
        match &x.take {
            InputSource::Input { root, .. } | InputSource::Delivered { root, .. } => root.session
                != me,
            InputSource::Fed { readout, .. } => readout.session != me,
            InputSource::FromStep { parent } => parent.session != me,
            InputSource::Parent => false,
        }
    }

    /// The rows `lo..hi` of the output of number `n` and then the proposed tokens `g`, written as
    /// input tokens. The output waits for its delivery, or it was delivered at the step `before`,
    /// which its request may go on from. Refused: proposed tokens with more than one row
    /// (`BadBinding`), and a token that is not one of the decode rule or that the input's number
    /// format cannot hold (`TokensDiffer`).
    pub(in crate::execution_state) fn fed_token_ids(
        &self,
        n: u64,
        lo: u32,
        hi: u32,
        g: &[u32],
        before: &StepHandle,
    ) -> (r: Result<ResolvedInputSource, CallRefusal>)
        requires
            self.holds(),
        ensures
            r matches Ok(t) ==> self.fed_right(n, (lo, hi), g@, *before, t),
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            self.lemma_kept_parts();
        }
        let some = lo < hi;
        if !some {
            return Err(CallRefusal::OutOfRange);
        }
        if !g.is_empty() && (hi - lo != 1 || g.len() >= u32::MAX as usize) {
            return Err(CallRefusal::BadBinding);
        }
        if self.fitting(g) < g.len() {
            return Err(CallRefusal::TokensDiffer);
        }
        assert(self.valid_token_ids(g@));
        let (out, ready) = self.output_of(n, before)?;
        let form = self.handle.step_input_form();
        let mut token_ids = cut_rows(form, out, lo, hi)?;
        let ghost named = token_ids@;
        let more = if g.is_empty() {
            ShortBytes::new()
        } else {
            let t = TensorData::of_u32s(g);
            proof {
                assert(t@ == proposed_token_outputs(g@));
                lemma_proposed_token_output(g@, 0);
            }
            cut_rows(form, t.as_ref(), 0, g.len() as u32)?
        };
        token_ids.extend(more.as_slice());
        proof {
            let n = (hi - lo) * form.width;
            reveal(token_ids_then_proposed);
            assert(named.len() == n) by {
                reveal(token_ids_match);
            }
            assert(token_ids@.take(n) =~= named && token_ids@.skip(n) =~= more@);
        }
        Ok(ResolvedInputSource::Fed { token_count: hi - lo + g.len() as u32, token_ids, ready })
    }

    /// **Under a rule that judges several steps at once, the request of step `t` waits for no
    /// output**: none that is in flight, and none that came back and was not delivered. In the
    /// second case nothing of the request is in flight, and still nobody has judged its proposed
    /// tokens. Refused: `RecordInFlight`.
    fn no_unjudged(&self, t: &StepHandle) -> (r: Result<(), CallRefusal>)
        requires
            self.holds(),
        ensures
            r is Ok ==> self.no_unjudged_outputs(*t),
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            self.lemma_kept_parts();
        }
        let width = self.handle.max_candidate_steps();
        if width == 1 {
            return Ok(());
        }
        let Some(q) = self.handle.request_of(t) else {
            return Err(CallRefusal::NotLive);
        };
        let c = self.handle.client_of(&q);
        let waits = ReadoutCalls::waits_for(&self.reads, &c);
        check_next_record(
            width as usize,
            if waits {
                1
            } else {
                0
            },
        )
    }

    /// The output of number `n`, and `n` again if it waits for its delivery. Otherwise it is the
    /// one that was delivered at the step `before`.
    fn output_of(&self, n: u64, before: &StepHandle) -> (r: Result<
        (TensorRef<'_>, Option<u64>),
        CallRefusal,
    >)
        requires
            self.holds(),
        ensures
            r matches Ok(x) ==> x.0@.count() > 0 && match self.reads.output(n) {
                Some(o) => self.reads.given(n) && x.1 == Some(n) && x.0@ == o.out@,
                None => x.1 is None && (self.handle.steps().fact(*before) matches Some(f)
                    && f.step matches Some(s) && self.gave_at(
                    self.handle.outputs().client(f.req),
                    n,
                    s,
                )) && self.handle.output(*before) == Some(x.0@),
            },
            r matches Err(why) ==> why is NotLive,
    {
        proof {
            self.lemma_kept_parts();
        }
        let ghost w = self.lemma_a_run();
        if let Some(x) = self.reads.find(n) {
            proof {
                self.lemma_waits_registered(w, n);
            }
            return Ok((x.out.as_ref(), Some(n)));
        }
        let (q, s) = match (self.handle.request_of(before), self.handle.step_number(before)) {
            (Some(q), Some(s)) => (q, s),
            _ => return Err(CallRefusal::NotLive),
        };
        // A later run's outputs were delivered to its client.
        let q = self.handle.client_of(&q);
        let given = self.gave_it(q.0, n, s);
        if !given {
            return Err(CallRefusal::NotLive);
        }
        match self.handle.output_of_step(before) {
            Some(t) => {
                proof {
                    self.lemma_gave_gone(q, n, StepId(s as nat));
                    self.lemma_delivered_counts(w, *before);
                }
                Ok((t, None))
            },
            None => Err(CallRefusal::NotLive),
        }
    }

    /// Whether the last delivery to request `q` had the output of number `n` at step `s`
    /// (`gave_at`).
    pub(in crate::execution_state) fn gave_it(&self, q: u64, n: u64, s: usize) -> (b: bool)
        ensures
            b == self.gave_at(ReqId(q), n, StepId(s as nat)),
    {
        let of = match self.gave.get(&q) {
            Some(v) => v,
            None => return false,
        };
        let mut i: usize = 0;
        while i < of.len()
            invariant
                self.gave@.contains_key(q) && *of == self.gave@[q],
                i <= of@.len() && forall|j: int| 0 <= j < i ==> #[trigger] of@[j] != (n, s),
            decreases of@.len() - i,
        {
            if of[i].0 == n && of[i].1 == s {
                proof {
                    let (id, at) = (ReqId(q), StepId(s as nat));
                    assert(at.0 as usize == s);
                    assert(self.gave@[id.0]@[i as int] == (n, at.0 as usize));
                    assert(self.gave_at(id, n, at));
                }
                return true;
            }
            i += 1;
        }
        false
    }

    /// The names of the batched request `x` as tokens, with its fed token IDs. `parents`: its
    /// parents, looked up.
    pub(in crate::execution_state) fn tokens_of<'t>(
        &self,
        x: &'t NamedBatchedRequest,
        parents: &'t [(u64, StepHandle)],
    ) -> (r: Result<ResolvedBatchedRequestInput<'t>, CallRefusal>)
        requires
            self.holds(),
            self.parents_right(x.parents@, parents@),
        ensures
            r matches Ok(t) ==> self.tokens_right(*x, t) && t.parents@ == parents@,
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            reveal(ExecutionState::tokens_right);
            self.lemma_engine_inv();
        }
        // Proposed tokens follow a token of an output, and nothing else.
        let lone = !x.proposed_tokens.is_empty() && !matches!(&x.take, InputSource::Fed { .. });
        if lone {
            return Err(CallRefusal::BadBinding);
        }
        let take = match &x.take {
            InputSource::Input { root, lo, hi } => match self.token_of(*root) {
                Some(root) => ResolvedInputSource::Input { root, lo: *lo, hi: *hi },
                None => return Err(CallRefusal::NotLive),
            },
            InputSource::Delivered { root, lo, hi } => match self.token_of(*root) {
                Some(root) => ResolvedInputSource::Delivered { root, lo: *lo, hi: *hi },
                None => return Err(CallRefusal::NotLive),
            },
            InputSource::Fed { readout, lo, hi } => {
                let chain = self.handle.schema().chain;
                if chain >= parents.len() {
                    return Err(CallRefusal::BadBinding);
                }
                self.no_unjudged(&parents[chain].1)?;
                let take = self.fed_token_ids(
                    readout.number,
                    *lo,
                    *hi,
                    x.proposed_tokens.as_slice(),
                    &parents[chain].1,
                )?;
                let more = match &take {
                    ResolvedInputSource::Fed { token_count: tokens, .. } => *tokens as usize - 1,
                    _ => 0,
                };
                if !marks_each(x.marks.as_slice(), more) {
                    return Err(CallRefusal::BadBinding);
                }
                take
            },
            InputSource::FromStep { parent } => match self.token_of(*parent) {
                Some(p) => match self.handle.step_number(&p) {
                    Some(number) => {
                        proof {
                            self.lemma_step_of(*parent, p);
                        }
                        ResolvedInputSource::FromStep { number }
                    },
                    None => return Err(CallRefusal::BadBinding),
                },
                None => return Err(CallRefusal::NotLive),
            },
            InputSource::Parent => ResolvedInputSource::Parent,
        };
        Ok(ResolvedBatchedRequestInput { parents, take })
    }

    /// The steps `v` are those that a batched request names as its parents, one for each edge, and
    /// they are live.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn parents_right(
        &self,
        of: Seq<(u64, StepName)>,
        v: Seq<(u64, StepHandle)>,
    ) -> bool {
        v.len() == of.len() && forall|k: int|
            0 <= k < of.len() ==> {
                let (a, b) = (#[trigger] v[k], of[k]);
                a.0 == b.0 && a.1.place() == (b.1.slot as nat, b.1.generation)
                    && self.handle.holds_step(a.1)
            }
    }

    /// **The parents of every batched request**, in one list.
    pub(in crate::execution_state) fn parents_of_batched_requests(
        &self,
        requests: &[&NamedBatchedRequest],
    ) -> (r: Result<Ragged<(u64, StepHandle)>, CallRefusal>)
        requires
            self.holds(),
        ensures
            r matches Ok(v) ==> v@.len() == requests@.len() && forall|i: int|
                0 <= i < requests@.len() ==> self.parents_right(
                    requests@[i].parents@,
                    #[trigger] v@[i],
                ),
            r matches Err(why) ==> why is NotLive,
    {
        let mut out: Ragged<(u64, StepHandle)> = Ragged::with_capacity(
            requests.len(),
            requests.len(),
        );
        let mut i: usize = 0;
        while i < requests.len()
            invariant
                self.holds(),
                i <= requests@.len() && out@.len() == i,
                forall|j: int|
                    0 <= j < i ==> self.parents_right(requests@[j].parents@, #[trigger] out@[j]),
            decreases requests@.len() - i,
        {
            let ghost before = out@;
            self.parents_of(requests[i].parents.as_slice(), &mut out)?;
            assert forall|j: int| 0 <= j < i + 1 implies self.parents_right(
                requests@[j].parents@,
                #[trigger] out@[j],
            ) by {
                assert(j < i ==> out@[j] == before[j]);
            }
            i += 1;
        }
        Ok(out)
    }

    /// Adds to `out` one row with the steps that a batched request names as its parents, one for
    /// each edge.
    fn parents_of(&self, of: &[(u64, StepName)], out: &mut Ragged<(u64, StepHandle)>) -> (r: Result<
        (),
        CallRefusal,
    >)
        requires
            self.holds(),
        ensures
            r is Ok ==> final(out)@.len() == old(out)@.len() + 1 && self.parents_right(
                of@,
                final(out)@.last(),
            ) && forall|j: int|
                0 <= j < old(out)@.len() ==> #[trigger] final(out)@[j] == old(out)@[j],
            r matches Err(why) ==> why is NotLive,
    {
        let ghost was = out@;
        out.open_row();
        let mut k: usize = 0;
        while k < of.len()
            invariant
                self.holds(),
                k <= of@.len() && out@.len() == was.len() + 1 && out@.last().len() == k,
                forall|j: int| 0 <= j < was.len() ==> #[trigger] out@[j] == was[j],
                forall|j: int|
                    0 <= j < k ==> {
                        let (a, b) = (#[trigger] out@.last()[j], of@[j]);
                        a.0 == b.0 && a.1.place() == (b.1.slot as nat, b.1.generation)
                            && self.handle.holds_step(a.1)
                    },
            decreases of@.len() - k,
        {
            match self.token_of(of[k].1) {
                Some(t) => out.push_item((of[k].0, t)),
                None => return Err(CallRefusal::NotLive),
            }
            k += 1;
        }
        Ok(())
    }

    /// The request that the batched request `t` goes on, with the most steps that it may have, and
    /// no output. This is what `t` feeds when only the GPU has the token.
    fn next_feed(&self, t: &ResolvedBatchedRequestInput<'_>) -> (r: Result<
        ReadyFeed<'_>,
        CallRefusal,
    >)
        requires
            self.holds(),
        ensures
            r matches Ok(x) ==> x.out is None && feed_matches_request(self.handle, x),
            r matches Err(why) ==> !(why is Faulted),
    {
        let ghost w = self.lemma_a_run();
        proof {
            self.lemma_requests_admitted();
            self.lemma_emitter(w);
        }
        let chain = self.handle.schema().chain;
        if chain >= t.parents.len() {
            return Err(CallRefusal::BadBinding);
        }
        let Some(req) = self.handle.request_of(&t.parents[chain].1) else {
            return Err(CallRefusal::NotLive);
        };
        proof {
            self.lemma_engine_inv();
            self.handle.lemma_steps();
            self.handle.steps().lemma_live_known(t.parents@[chain as int].1);
            reveal(ExecutionState::run_holds);
            reveal(requests_admitted);
            reveal(reqs_admitted);
            self.lemma_whose_right();
        }
        match self.requests_by_run().most_steps_of::<L::Ops, R>(Ghost(self.handle.rule()), &req) {
            Some(most) => Ok(ReadyFeed { req: req.0, out: None, most }),
            None => Err(CallRefusal::NotLive),
        }
    }

    /// The outputs that batched requests feed before their delivery, one entry for each.
    pub(in crate::execution_state) fn ready_feeds(
        &self,
        requests: &[ResolvedBatchedRequestInput<'_>],
    ) -> (r: Result<Vec<Option<ReadyFeed<'_>>>, CallRefusal>)
        requires
            self.holds(),
        ensures
            r matches Ok(v) ==> v@.len() == requests@.len() && forall|i: int|
                0 <= i < requests@.len() ==> self.feed_of(requests@[i], #[trigger] v@[i]),
            r matches Err(why) ==> !(why is Faulted),
    {
        let ghost w = self.lemma_a_run();
        proof {
            self.lemma_readouts_holds();
            self.lemma_emitter(w);
        }
        let mut out: Vec<Option<ReadyFeed<'_>>> = Vec::with_capacity(requests.len());
        let mut i: usize = 0;
        while i < requests.len()
            invariant
                self.holds() && self.is_run(w) && readouts_holds(self.reads),
                self.delivery.emitter().inv(&self.handle.rule()),
                i <= requests@.len() && out@.len() == i,
                forall|j: int| 0 <= j < i ==> self.feed_of(requests@[j], #[trigger] out@[j]),
            decreases requests@.len() - i,
        {
            let one = match &requests[i].take {
                ResolvedInputSource::Fed { ready: Some(n), .. } => match self.reads.find(*n) {
                    Some(x) => {
                        // The request is that of the step from which the batched request goes on,
                        // and the output is under its client's number.
                        let f = self.next_feed(&requests[i])?;
                        let same = self.handle.client_of(&ReqId(f.req)).0 == x.note.req.0;
                        if !same {
                            return Err(CallRefusal::NotCompleted);
                        }
                        proof {
                            self.lemma_waits_registered(w, *n);
                        }
                        Some(ReadyFeed { out: Some(x), ..f })
                    },
                    None => return Err(CallRefusal::NotLive),
                },
                ResolvedInputSource::FromStep { .. } => Some(self.next_feed(&requests[i])?),
                _ => None,
            };
            out.push(one);
            i += 1;
        }
        Ok(out)
    }

    /// The buffer part of a record of one request. `takes_input`: the records of its plan take the
    /// input in.
    pub(in crate::execution_state) fn buffer_part_for(
        &self,
        p: &InvocationPart<'_>,
        req: &ReqId,
        takes_input: bool,
    ) -> (r: Result<BufferPartEntry, CallRefusal>)
        requires
            self.holds(),
            link_ready(self.handle.steps(), p.link),
            *req == self.handle.steps().taker(p.link),
        ensures
            r matches Ok(s) ==> self.buffer_part_right(p.link, *req, takes_input, s),
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            self.lemma_kept_parts();
        }
        let entry = single(self.handle.steps_ref(), &p.link)?;
        if entry.takes_input != takes_input {
            return Err(CallRefusal::BadBinding);
        }
        // A record that takes the input in names no step that gives an output. Where the last input
        // step is the first output step, it would have one.

        let silent = !self.handle.schema().rule.input_first;
        if takes_input && !silent {
            return Err(CallRefusal::Unsupported);
        }
        let buffer_part = if takes_input {
            match self.request_buffers.place_for(
                self.delivery.emit_ref(),
                ReadoutCalls::collected(&self.reads),
                req,
            ) {
                Some(s) => s,
                None => return Err(CallRefusal::NoFreeBufferPart),
            }
        } else {
            let (s, input_tokens) = self.request_buffers.place_of(req, entry.back)?;
            // The buffer part has the input tokens that the record's keys name: both are the
            // request's whole input. No state is known that this refuses, but the invariant does
            // not say that the two lengths are equal.
            let whole = input_tokens as usize == entry.input_tokens;
            if !whole {
                return Err(CallRefusal::NotStored);
            }
            s
        };
        let s = BufferPartEntry { buffer_part, entry };
        proof {
            self.lemma_buffer_part_right(p.link, *req, s);
        }
        Ok(s)
    }

    /// What the records of plan `plan` do. Refused: a plan that does not exist, and one whose
    /// records have no batched request.
    pub(in crate::execution_state) fn kind_of(&self, plan: u32) -> (r: Result<
        InvocationKind,
        CallRefusal,
    >)
        requires
            self.holds(),
        ensures
            ({
                let ps = self.path.view().opened.0.spec_plans();
                match r {
                    Ok(k) => plan < ps.len() && k == ps[plan as int].spec_plan_invocation_kind()
                        && !kind_has_no_batched_request(k),
                    Err(why) => why == if plan >= ps.len() {
                        CallRefusal::OutOfRange
                    } else {
                        CallRefusal::BadBinding
                    } && (plan < ps.len() ==> kind_has_no_batched_request(
                        ps[plan as int].spec_plan_invocation_kind(),
                    )),
                }
            }),
    {
        proof {
            self.lemma_plans();
            reveal(StepFacts::right);
        }
        let q = plan as usize;
        if q >= self.path.startup_ref().step_facts().plan_count() {
            return Err(CallRefusal::OutOfRange);
        }
        let kind = self.path.startup_ref().plans().plan(q).plan_invocation_kind();
        if has_no_batched_request(kind) {
            return Err(CallRefusal::BadBinding);
        }
        Ok(kind)
    }

    /// Whether plan `q` has a feed table, so that its records may say which batched request reads
    /// its token on the GPU.
    pub(in crate::execution_state) fn has_table(&self, q: usize) -> (b: bool)
        requires
            self.holds(),
            q < self.path.view().opened.0.spec_plans().len(),
        ensures
            b == (
            self.path.view().opened.0.spec_plans()[q as int].spec_table_places().feed is Some),
    {
        proof {
            self.lemma_plans();
        }
        self.path.startup_ref().plans().plan(q).table_places().feed.is_some()
    }

    /// How many batched requests a record of plan `q`, whose records are `kind`, may have; `n`
    /// batched requests are given.
    pub(in crate::execution_state) fn batched_requests_of_plan(
        &self,
        q: usize,
        kind: InvocationKind,
        n: usize,
    ) -> (m: usize)
        requires
            self.holds(),
            q < self.path.view().opened.0.spec_plans().len() && kind
                == self.path.view().opened.0.spec_plans()[q as int].spec_plan_invocation_kind(),
            !kind_has_no_batched_request(kind),
        ensures
    // A plan of batch tokens without cell tables says no number to a contract: the record
    // check refuses there.

            forall|r: u32| #[trigger]
                super::super::calls::batch_index_out_of_range(
                    self.path.view().opened.0.spec_plans()[q as int],
                    r,
                ) ==> r >= m,
    {
        proof {
            self.lemma_plans();
        }
        let places = self.path.startup_ref().plans().plan(q).table_places();
        let cells = if places.cells.is_empty() {
            None
        } else {
            Some(places.cells[0].at.requests)
        };
        let params = &self.path.startup_ref().deployment().data().plans[q].frame.params;
        let top = match places.requests_param {
            Some(p) if p < params.len() as u64 => Some(params[p as usize].1),
            _ => None,
        };
        most_batched_requests(kind, cells, top, n)
    }

    /// The steps that `x` gives each batched request are as many as its link adds (`ready`).
    proof fn lemma_steps_per_link(&self, parts: Seq<InvocationPart>, x: ResolvedBatchedRequests)
        requires
            ready(self.handle, parts, x),
        ensures
            x.requests@.len() == parts.len(),
            forall|k: int|
                0 <= k < parts.len() ==> #[trigger] x.requests@[k].steps.count == new_steps(
                    self.handle.steps().schema(),
                    parts[k].link,
                ),
    {
        let d = self.handle.steps();
        assert forall|k: int| 0 <= k < parts.len() implies #[trigger] x.requests@[k].steps.count
            == new_steps(d.schema(), parts[k].link) by {
            let (l, n) = (parts[k].link, x.requests@[k].steps);
            assert(link_ready(d, l) && next_are(d, l, n.first as int, n));
            lemma_next_first(d, l, n.first as int, n);
        }
    }

    /// **Refuses a batched request whose new steps are of a stage that plan `q` does not serve**
    /// (`stages_in_plan`): a round sent to a plan of prompts, or a prompt sent to a plan of
    /// rounds. `x`: the rows as they were looked up; `ends`: the stages of their steps.
    pub(in crate::execution_state) fn check_row_stages(
        &self,
        q: usize,
        parts: &[InvocationPart<'_>],
        x: &ResolvedBatchedRequests,
        ends: &[BatchedRequestEnds],
    ) -> (r: Result<(), CallRefusal>)
        requires
            self.holds() && ready(self.handle, parts@, *x),
            q < self.path.view().opened.0.spec_plans().len() && ends@.len() == parts@.len(),
            forall|i: int|
                0 <= i < parts@.len() ==> stages_match_link(
                    self.handle.steps(),
                    (#[trigger] parts@[i]).link,
                    self.links(),
                    ends@[i],
                ),
        ensures
            r is Ok ==> stages_in_plan(
                self.path.view().opened.1.keys.plans@[q as int].stages@,
                self.handle.steps(),
                links_of(parts@),
            ),
            r matches Err(why) ==> why is BadBinding,
    {
        proof {
            self.path.lemma_view_opened();
        }
        let ghost d = self.handle.steps();
        let ghost stages = self.path.view().opened.1.keys.plans@[q as int].stages@;
        let keys = self.path.startup_ref().deployment().key_forms();
        if q >= keys.plans.len() {
            return Err(CallRefusal::BadBinding);
        }
        let p = keys.plans[q].stages.as_slice();
        let g = self.handle.schema();
        proof {
            self.lemma_steps_per_link(parts@, *x);
        }
        let mut i: usize = 0;
        while i < ends.len()
            invariant
                i <= ends@.len() == parts@.len() == x.requests@.len() && *g == d.schema() && p@
                    == stages,
                forall|k: int|
                    0 <= k < parts@.len() ==> #[trigger] x.requests@[k].steps.count == new_steps(
                        d.schema(),
                        parts@[k].link,
                    ),
                forall|k: int|
                    0 <= k < parts@.len() ==> stages_match_link(
                        d,
                        (#[trigger] parts@[k]).link,
                        self.links(),
                        ends@[k],
                    ),
                forall|k: int, j: int|
                    0 <= k < i && 0 <= j < new_steps(d.schema(), parts@[k].link) ==> serves_at(
                        stages,
                        #[trigger] d.stage_after(parts@[k].link, j),
                        Use::BatchToken,
                    ),
            decreases ends@.len() - i,
        {
            let many = x.requests[i].steps.count > 1;
            if !serves_rows(p, stage_number(g, ends[i].last)) || many && !serves_rows(
                p,
                stage_number(g, ends[i].inner),
            ) {
                return Err(CallRefusal::BadBinding);
            }
            proof {
                lemma_row_serves(
                    stages,
                    d,
                    parts@[i as int].link,
                    self.links(),
                    ends@[i as int],
                    x.requests@[i as int].steps.count as int,
                );
            }
            i += 1;
        }
        proof {
            let links = links_of(parts@);
            assert(stages_in_plan(stages, d, links)) by {
                reveal(stages_in_plan);
                assert forall|k: int, j: int|
                    0 <= k < links.len() && 0 <= j < new_steps(
                        d.schema(),
                        links[k],
                    ) implies serves_at(
                    stages,
                    #[trigger] d.stage_after(links[k], j),
                    Use::BatchToken,
                ) by {
                    assert(links[k] == parts@[k].link);
                }
            }
        }
        Ok(())
    }

    /// Checks that plan `q`, whose records are `kind`, can run the batched requests: how many,
    /// their order, and their outputs.
    pub(in crate::execution_state) fn check_plan(
        &self,
        q: usize,
        kind: InvocationKind,
        parts: &[InvocationPart<'_>],
        ends: &[BatchedRequestEnds],
    ) -> (r: Result<(), CallRefusal>)
        requires
            self.holds(),
            q < self.path.view().opened.0.spec_plans().len() && ends@.len() == parts@.len(),
        ensures
            r is Ok ==> table_order(parts@) && (!(kind is Tokens) ==> parts@.len() == 1),
            // The host would wait in vain for an output that the plan never hands to it. So,
            // whatever the record's kind, no batched request gives an output where the plan has no
            // place for it, or reads nothing back.
            r is Ok && (
            self.path.view().opened.0.spec_plans()[q as int].spec_plan_host_reads().len() == 0
                || self.path.startup().spec_step_facts().spec_plan_outputs()[q as int].output is None)
                ==> forall|i: int| 0 <= i < ends@.len() ==> (#[trigger] ends@[i]).gives.count == 0,
            // If the steps of a batched request are judged one by one, the plan keeps the state
            // after each, in every store that it has, since the request may go on from any of them.
            r is Ok ==> forall|i: int, g: int|
                0 <= i < ends@.len() && 0 <= g < self.own.keeps(q as int).len() && (
                #[trigger] ends@[i]).gives.count > 1 ==> ((#[trigger] self.own.keeps(
                    q as int,
                )[g]) matches Some(k) ==> ends@[i].gives.count <= k),
            r matches Err(why) ==> why is BadBinding || why is StatesUnkept,
    {
        proof {
            self.lemma_plans();
            reveal(StepFacts::right);
        }
        let one = matches!(kind, InvocationKind::Tokens) || parts.len() == 1;
        if !one {
            return Err(CallRefusal::BadBinding);
        }
        if !in_table_order(parts) {
            return Err(CallRefusal::BadBinding);
        }
        let mut i: usize = 0;
        while i < ends.len()
            invariant
                i <= ends@.len(),
                forall|j: int, g: int|
                    0 <= j < i && 0 <= g < self.own.keeps(q as int).len() && (
                    #[trigger] ends@[j]).gives.count > 1 ==> ((#[trigger] self.own.keeps(
                        q as int,
                    )[g]) matches Some(k) ==> ends@[j].gives.count <= k),
            decreases ends@.len() - i,
        {
            let judged = ends[i].gives.count;
            if judged > 1 && !self.own.keeps_each(q, judged) {
                return Err(CallRefusal::StatesUnkept);
            }
            i += 1;
        }
        // The host would wait in vain for an output that the plan never hands to it. A plan with a
        // place for outputs has a read, so no state is known that the second test alone refuses.
        // Verified startup does not state this.
        let startup = self.path.startup_ref();
        if startup.step_facts().output(q).is_none() || startup.plans().plan(q).reads().is_empty() {
            let mut i: usize = 0;
            while i < ends.len()
                invariant
                    i <= ends@.len() && forall|j: int|
                        0 <= j < i ==> (#[trigger] ends@[j]).gives.count == 0,
                decreases ends@.len() - i,
            {
                let silent = ends[i].gives.count == 0;
                if !silent {
                    return Err(CallRefusal::BadBinding);
                }
                i += 1;
            }
        }
        Ok(())
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::super::rows_ahead::rows_named;
    use super::*;

    fn at(tokens: &[u32]) -> Vec<NamedBatchedRequest> {
        let request = |r: &u32| NamedBatchedRequest {
            batch_index: *r,
            parents: vec![],
            take: InputSource::Parent,
            proposed_tokens: vec![],
            marks: vec![],
        };
        tokens.iter().map(request).collect()
    }

    /// A plan of one request has one batched request, whatever else it says. A plan of batch tokens
    /// has as many as its tables have rows, or as its batch parameter says.
    #[test]
    fn a_row_past_the_plan_is_refused() {
        let fits = |kind, cells, top, tokens: &[u32]| {
            batched_requests_below(
                &rows_named(&at(tokens)),
                most_batched_requests(kind, cells, top, tokens.len()),
            )
        };
        for one in [InvocationKind::TakesInput, InvocationKind::RunsStep] {
            assert!(fits(one, None, None, &[0]));
            assert!(!fits(one, None, None, &[1]));
            assert!(!fits(one, Some(32), Some(32), &[1]));
        }
        assert!(fits(InvocationKind::Tokens, Some(4), None, &[0, 3]));
        assert!(!fits(InvocationKind::Tokens, Some(4), Some(9), &[0, 4]));
        assert!(!fits(InvocationKind::Tokens, Some(4), None, &[u32::MAX]));
        assert!(fits(InvocationKind::Tokens, None, Some(8), &[7]));
        assert!(!fits(InvocationKind::Tokens, None, Some(8), &[8]));
        assert!(!fits(InvocationKind::Tokens, None, Some(-1), &[0]));
        assert!(fits(InvocationKind::Tokens, None, None, &[0, 1]));
        assert!(!fits(InvocationKind::Tokens, None, None, &[100]));
    }
}
