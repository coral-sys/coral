//! **A token that the host read, as the input token of a step.** A step that took its token on the
//! device learns it once the host has read it (`EngineHandle::learn_token`). The session reads the
//! output of a step and hands on four bytes. [`EngineHandle::reads_as`] checks that these bytes, in
//! the form of an input token, mean what the output means. It asks the step rule, as a link that
//! feeds a token does (`StepRule::feed_check`).
#[cfg(verus_keep_ghost)]
use super::{fed_last, fed_rows, fed_up, FedToken, LinkInputs};
use super::{fed_lists, EngineHandle, OpList, StepInputForm, StepRule};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_runtime_plugin::plugin::tensor::TensorRef;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{input_token_at, StepSchema};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, le_u32};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{numel, TensorDataV};
use coral_spec::model::value::{TensorCodec, WordKindData};
use vstd::prelude::*;

verus! {

/// An input token is one word of four bytes.
// verus-lint: allow(no-new-open-spec): three equations on the form of an input token
pub open spec fn one_word(f: StepInputForm) -> bool {
    &&& f.codec == TensorCodec::Int(WordKindData::U32) || f.codec == TensorCodec::Int(
        WordKindData::I32,
    )
    &&& f.width == 4 && numel(nats(f.shape@)) == 1
}

/// `t` has the number format, the dimensions and as many bytes as an input token.
// verus-lint: allow(no-new-open-spec): three equations on one token
pub open spec fn formed_as_input(g: StepSchema, t: TensorDataV) -> bool {
    t.codec == g.input_form.codec && t.shape == nats(g.input_form.shape@) && t.bytes.len()
        == g.input_form.width
}

/// **The input token `t` means what the output `out` means.** An input token is then one word of
/// four bytes, and `t` has that form.
pub closed spec fn reads_as(g: StepSchema, t: TensorDataV, out: TensorDataV) -> bool {
    &&& one_word(g.input_form) && formed_as_input(g, t)
    &&& forall|cx: CodecEnv| #[trigger] t.meaning(cx) == out.meaning(cx)
}

/// What `reads_as` says, for one reading of the number formats.
pub proof fn lemma_reads_as(g: StepSchema, t: TensorDataV, out: TensorDataV, cx: CodecEnv)
    requires
        reads_as(g, t, out),
    ensures
        one_word(g.input_form) && formed_as_input(g, t),
        t.meaning(cx) == out.meaning(cx),
{
}

/// Four bytes, the lowest first, are told by the integer that they encode.
proof fn lemma_same_bytes(x: Seq<u8>, y: Seq<u8>)
    requires
        x.len() == 4 && y.len() == 4,
        le_u32(x) == le_u32(y),
    ensures
        x == y,
{
    let (a, b) = (
        x[1] as int + 256 * x[2] as int + 65536 * x[3] as int,
        y[1] as int + 256 * y[2] as int + 65536 * y[3] as int,
    );
    assert(le_u32(x) == 256 * a + x[0] as int && le_u32(y) == 256 * b + y[0] as int);
    assert(x[0] == y[0] && a == b);
    let (c, d) = (x[2] as int + 256 * x[3] as int, y[2] as int + 256 * y[3] as int);
    assert(a == 256 * c + x[1] as int && b == 256 * d + y[1] as int);
    assert(x[1] == y[1] && c == d);
    assert(x[2] == y[2] && x[3] == y[3]);
    assert(x =~= y);
}

/// An input token of one word means that word.
proof fn lemma_one_value(g: StepSchema, t: TensorDataV, cx: CodecEnv)
    requires
        one_word(g.input_form) && formed_as_input(g, t),
    ensures
        t.codec is Int && t.meaning(cx) is Some && t.meaning(cx)->0.len() == 1,
        t.meaning(cx)->0[0] == decode_word(t.codec->Int_0.den(), t.bytes) as real,
{
    assert(t.count() == 1 && t.cell_width() == 4);
    assert(t.cell(0) =~= t.bytes);
    assert(t.words()[0] == decode_word(t.codec->Int_0.den(), t.cell(0)));
    assert(t.meaning(cx) == Some(Seq::new(t.count(), |i: int| t.words()[i] as real)));
}

/// **Two input tokens of one word that mean the same are the same bytes.**
pub proof fn lemma_one_meaning(g: StepSchema, a: TensorDataV, b: TensorDataV, cx: CodecEnv)
    requires
        one_word(g.input_form),
        formed_as_input(g, a) && formed_as_input(g, b),
        a.meaning(cx) == b.meaning(cx),
    ensures
        a == b,
{
    hide(TensorDataV::meaning);
    lemma_one_value(g, a, cx);
    lemma_one_value(g, b, cx);
    let (x, y) = (a.bytes, b.bytes);
    assert(decode_word(a.codec->Int_0.den(), x) == decode_word(b.codec->Int_0.den(), y));
    assert(0 <= le_u32(x) < 4294967296 && 0 <= le_u32(y) < 4294967296);
    lemma_same_bytes(x, y);
}

/// Whether an input token is one word of four bytes.
fn is_one_word(f: &StepInputForm) -> (b: bool)
    ensures
        b ==> one_word(*f),
{
    let word = match f.codec {
        TensorCodec::Int(WordKindData::U32) | TensorCodec::Int(WordKindData::I32) => f.width == 4,
        _ => false,
    };
    let one = f.shape.is_empty() || f.shape.len() == 1 && f.shape[0] == 1;
    proof {
        reveal_with_fuel(numel, 2);
    }
    word && one
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// Whether the bytes `token_id`, as an input token, mean what the output `out` means. `false`
    /// says nothing.
    pub fn reads_as(&self, out: TensorRef<'_>, token_id: &[u8]) -> (b: bool)
        requires
            self.inv(),
        ensures
            b ==> reads_as(
                self.steps().schema(),
                input_token_at(self.steps().schema(), token_id@, 0),
                out@,
            ),
    {
        let form = &self.schema().input_form;
        if !is_one_word(form) || token_id.len() != form.width {
            return false;
        }
        let (last, up, fed) = fed_lists::one_fed(form, token_id, out);
        let ok = self.rule.feed_check(last.as_slice(), up.as_slice(), fed.as_slice());
        proof {
            let g = self.steps().schema();
            let rows = fed_rows(
                *form,
                LinkInputs::Fed { token_count: 1, token_id: FedToken::Known(token_id) },
            );
            assert(rows.len() == 1 && rows[0] == input_token_at(g, token_id@, 0));
            assert(formed_as_input(g, input_token_at(g, token_id@, 0)));
            if ok {
                assert(self.rule.feed_ok(fed_last(out@, 1), fed_up(1), rows));
                assert forall|cx: CodecEnv| #[trigger]
                    input_token_at(g, token_id@, 0).meaning(cx) == out@.meaning(cx) by {
                    self.rule.lemma_feed_meaning(fed_last(out@, 1), fed_up(1), rows, cx, 0);
                }
            }
        }
        ok
    }
}

} // verus!
